"""
评估Pipeline

负责：
1. ID数据性能评估
2. OOD数据性能评估
3. 持续学习指标计算（准确率、遗忘率等）
4. 按数据集分别报告性能
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from torch.utils.data import DataLoader
from collections import defaultdict

from .base_pipeline import BasePipeline, TaskContext, ModelState, StatsCache


class EvaluationPipeline(BasePipeline):
    """
    评估Pipeline
    
    在ID和OOD数据集上评估模型性能，计算持续学习指标
    """
    
    def __init__(self, config):
        """
        初始化评估Pipeline
        
        Args:
            config: 评估配置（EvaluationConfig）
        """
        super().__init__(config)
        self.device = getattr(config, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # 指标计算器
        self.metrics_calculator = ContinualLearningMetrics()
    
    def run(
        self,
        task_context: TaskContext,
        model_state: ModelState,
        stats_cache: Optional[StatsCache] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        执行评估
        
        Args:
            task_context: 任务上下文
            model_state: 当前模型状态
            stats_cache: 统计量缓存
            **kwargs: 额外参数
                - id_data_loaders: ID数据加载器列表 {dataset_name: data_loader}
                - ood_data_loaders: OOD数据加载器列表 {dataset_name: data_loader}
                - id_class_names: ID类别名称列表 {dataset_name: class_names}
                - ood_class_names: OOD类别名称列表 {dataset_name: class_names}
                - classifier_components: 分类器组件
                - indices: 数据集边界索引（用于区分多个数据集）
                - processor: CLIP processor（用于Zero-shot评估）
                
        Returns:
            {
                "results": 评估结果字典,
            }
        """
        id_data_loaders = kwargs.get('id_data_loaders', {})
        ood_data_loaders = kwargs.get('ood_data_loaders', {})
        id_class_names = kwargs.get('id_class_names', {})
        ood_class_names = kwargs.get('ood_class_names', {})
        classifier_components = kwargs.get('classifier_components', {})
        indices = kwargs.get('indices', None)
        processor = kwargs.get('processor', None)
        
        print(f"[EvaluationPipeline] Task {task_context.task_id}: Evaluating...")
        
        results = {
            "task_id": task_context.task_id,
            "id_results": {},
            "ood_results": {},
            "overall": {},
        }
        
        # 获取模型和processor
        model = model_state.model
        if model is None:
            raise ValueError("Model not provided in model_state")
        
        # 保存processor供后续使用
        self._processor = processor
        
        # 从StatsCache获取数据集到类别ID的映射（用于计算偏移）
        dataset_class_offsets = {}
        if stats_cache is not None:
            for dataset_name, class_ids in stats_cache.dataset_to_classes.items():
                if class_ids:
                    dataset_class_offsets[dataset_name] = min(class_ids)
            
            # 对于不在StatsCache中的数据集（如OOD），根据ID类别总数计算偏移
            id_total_classes = len(stats_cache.class_stats)
            for dataset_name in list(id_data_loaders.keys()) + list(ood_data_loaders.keys()):
                if dataset_name not in dataset_class_offsets:
                    # OOD数据集使用ID类别总数作为偏移
                    dataset_class_offsets[dataset_name] = id_total_classes
        
        # ===== 评估ID数据集 =====
        if id_data_loaders:
            print(f"[EvaluationPipeline] Evaluating on {len(id_data_loaders)} ID datasets...")
            results["id_results"] = self._evaluate_datasets(
                model=model,
                data_loaders=id_data_loaders,
                class_names=id_class_names,
                classifier_components=classifier_components,
                dataset_type='id',
                indices=indices,
                dataset_class_offsets=dataset_class_offsets
            )
        
        # ===== 评估OOD数据集 =====
        if ood_data_loaders:
            print(f"[EvaluationPipeline] Evaluating on {len(ood_data_loaders)} OOD datasets...")
            results["ood_results"] = self._evaluate_datasets(
                model=model,
                data_loaders=ood_data_loaders,
                class_names=ood_class_names,
                classifier_components=classifier_components,
                dataset_type='ood',
                indices=indices,
                dataset_class_offsets=dataset_class_offsets
            )
        
        # ===== 计算总体指标 =====
        results["overall"] = self._compute_overall_metrics(results)
        
        # ===== 计算持续学习指标 =====
        if task_context.task_id >= 0:
            self.metrics_calculator.add_task_result(
                task_id=task_context.task_id,
                results=results
            )
            
            cl_metrics = self.metrics_calculator.compute_metrics(task_context.task_id)
            results["continual_learning"] = cl_metrics
        
        # 打印摘要
        self._print_results_summary(results)
        
        return {
            "results": results,
        }
    
    def _evaluate_datasets(
        self,
        model: torch.nn.Module,
        data_loaders: Dict[str, DataLoader],
        class_names: Dict[str, List[str]],
        classifier_components: Dict[str, Any],
        dataset_type: str = 'id',
        indices: Optional[List[int]] = None,
        dataset_class_offsets: Optional[Dict[str, int]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        评估多个数据集
        
        Args:
            model: CLIP模型
            data_loaders: 数据加载器字典 {dataset_name: loader}
            class_names: 类别名称字典 {dataset_name: names}
            classifier_components: 分类器组件
            dataset_type: 数据集类型 ('id' 或 'ood')
            indices: 数据集边界索引
            dataset_class_offsets: 数据集类别偏移 {dataset_name: offset}
            
        Returns:
            每个数据集的评估结果 {dataset_name: metrics}
        """
        results = {}
        
        # 选择适当的分类器
        # 优先使用自适应分类器（包含ID和OOD类别的完整分类器）
        classifier = classifier_components.get('adaptive_classifier')
        print(f"  Selected classifier: {type(classifier).__name__ if classifier else None}")
        
        # 如果没有自适应分类器，回退到其他分类器
        if classifier is None:
            if dataset_type == 'id':
                classifier = classifier_components.get('ensemble_classifier')
            else:
                classifier = classifier_components.get('combined_zeroshot')
        
        # 如果没有分类器，使用Zero-shot fallback
        use_zeroshot_fallback = classifier is None
        
        for dataset_name, data_loader in data_loaders.items():
            print(f"  Evaluating {dataset_name}...")
            
            # 获取该数据集的类别偏移
            class_offset = dataset_class_offsets.get(dataset_name, 0) if dataset_class_offsets else 0
            print(f"    Class offset: {class_offset}")
            
            if use_zeroshot_fallback:
                # 使用零样本分类
                metrics = self._evaluate_with_zeroshot(
                    model=model,
                    data_loader=data_loader,
                    class_names=class_names.get(dataset_name, []),
                    processor=self._processor,
                    class_offset=class_offset
                )
            else:
                # 使用提供的分类器
                metrics = self._evaluate_with_classifier(
                    model=model,
                    data_loader=data_loader,
                    classifier=classifier,
                    class_offset=class_offset
                )
            
            results[dataset_name] = metrics
        
        return results
    
    def _evaluate_with_zeroshot(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        class_names: List[str],
        processor = None,
        class_offset: int = 0
    ) -> Dict[str, float]:
        """
        使用零样本分类评估
        
        为OOD数据集构建临时的Zero-shot分类器进行评估
        
        Args:
            model: CLIP模型
            data_loader: 数据加载器
            class_names: 类别名称列表
            processor: CLIP processor（可选）
            class_offset: 类别ID偏移
            
        Returns:
            评估指标字典
        """
        model.eval()
        
        all_preds = []
        all_labels = []
        
        # 如果没有processor，无法构建真正的zero-shot分类器
        if processor is None:
            print(f"    Warning: No processor provided for zero-shot evaluation")
            return {
                "accuracy": 0.0,
                "num_samples": len(data_loader.dataset) if hasattr(data_loader, 'dataset') else 0,
                "error": "no_processor"
            }
        
        # 构建zero-shot分类器权重
        print(f"    Building zero-shot classifier for {len(class_names)} classes...")
        templates = [lambda c: f"a photo of a {c}."]
        zeroshot_weights = []
        
        with torch.no_grad():
            for classname in class_names:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in templates]
                
                try:
                    text_inputs = processor(
                        text=texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    )
                    text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                    
                    text_features = model.get_text_features(**text_inputs)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    class_embedding = text_features.mean(dim=0)
                    class_embedding /= class_embedding.norm()
                    zeroshot_weights.append(class_embedding)
                except Exception as e:
                    print(f"    Error encoding {classname}: {e}")
                    # 使用随机特征作为回退
                    zeroshot_weights.append(torch.randn(512, device=self.device))
        
        if not zeroshot_weights:
            return {
                "accuracy": 0.0,
                "num_samples": 0,
                "error": "failed_to_build_classifier"
            }
        
        zeroshot_classifier = torch.stack(zeroshot_weights, dim=1).to(self.device)
        
        # 评估
        with torch.no_grad():
            for images, labels in data_loader:
                if len(images) == 0:
                    continue
                    
                images = images.to(self.device)
                
                # 提取图像特征
                image_features = model.get_image_features(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Zero-shot预测
                logits = torch.matmul(image_features, zeroshot_classifier)
                preds = logits.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                if isinstance(labels, torch.Tensor):
                    labels = labels.cpu().numpy()
                all_labels.extend(labels)
        
        # 计算指标
        if len(all_preds) == 0 or len(all_labels) == 0:
            return {
                "accuracy": 0.0,
                "num_samples": 0,
                "error": "no_samples"
            }
        
        # 应用类别偏移
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels) + class_offset
        accuracy = np.mean(all_preds == all_labels)
        
        return {
            "accuracy": accuracy,
            "num_samples": len(all_labels),
        }
    
    def _evaluate_with_classifier(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        classifier: Any,
        class_offset: int = 0
    ) -> Dict[str, float]:
        """
        使用指定分类器评估
        
        Args:
            model: CLIP模型
            data_loader: 数据加载器
            classifier: 分类器（可以是nn.Module或其他类型）
            class_offset: 类别ID偏移（用于多数据集场景）
            
        Returns:
            评估指标字典
        """
        model.eval()
        
        all_preds = []
        all_labels = []
        all_logits = []
        
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                
                # 提取特征
                features = model.get_image_features(images)
                features = features / features.norm(dim=-1, keepdim=True)
                
                # 使用分类器预测
                if hasattr(classifier, 'forward'):
                    # 检查是否是nn.Module
                    if isinstance(classifier, torch.nn.Module):
                        logits = classifier(features)
                    else:
                        # 可能是自定义类，尝试调用forward
                        logits = classifier.forward(features)
                    
                    if isinstance(logits, torch.Tensor):
                        preds = logits.argmax(dim=1)
                        all_logits.append(logits.cpu())
                        # 调试输出
                        if len(all_preds) == 0:  # 只打印第一批
                            print(f"    Debug forward: logits shape {logits.shape}, preds range {preds.min().item()}-{preds.max().item()}")
                            # 如果是AdaptiveClassifier，检查OOD检测
                            if hasattr(classifier, 'ood_detector'):
                                is_id = classifier.ood_detector.is_id(features)
                                print(f"    OOD detection: ID={is_id.sum().item()}/{len(is_id)}, OOD={(~is_id).sum().item()}/{len(is_id)}")
                    else:
                        preds = torch.tensor(logits).argmax(dim=1)
                    preds = classifier.predict(features)
                    if isinstance(preds, torch.Tensor):
                        preds = preds.cpu().numpy()
                    elif hasattr(preds, 'numpy'):
                        preds = preds.numpy()
                else:
                    # 如果分类器无法使用，返回空结果
                    return {"accuracy": 0.0, "error": "invalid_classifier"}
                
                # 确保preds和labels都是numpy数组
                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()
                if isinstance(labels, torch.Tensor):
                    labels = labels.cpu().numpy()
                
                all_preds.extend(preds)
                # 应用类别偏移（用于多数据集场景）
                all_labels.extend(labels + class_offset)
        
        # 计算指标
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # 调试输出
        if len(all_preds) > 0:
            print(f"    Debug: Preds range {all_preds.min()}-{all_preds.max()}, Labels range {all_labels.min()}-{all_labels.max()}")
        
        accuracy = np.mean(all_preds == all_labels)
        
        metrics = {
            "accuracy": accuracy,
            "num_samples": len(all_labels),
        }
        
        # 如果有logits，计算额外指标
        if all_logits:
            logits_tensor = torch.cat(all_logits)
            probs = F.softmax(logits_tensor, dim=1)
            max_probs = probs.max(dim=1)[0]
            metrics["avg_confidence"] = max_probs.mean().item()
        
        return metrics
    
    def _compute_overall_metrics(self, results: Dict[str, Any]) -> Dict[str, float]:
        """计算总体指标"""
        overall = {}
        
        # ID平均准确率
        if results["id_results"]:
            id_accs = [r["accuracy"] for r in results["id_results"].values()]
            overall["avg_id_accuracy"] = np.mean(id_accs)
        
        # OOD平均准确率
        if results["ood_results"]:
            ood_accs = [r["accuracy"] for r in results["ood_results"].values()]
            overall["avg_ood_accuracy"] = np.mean(ood_accs)
        
        return overall
    
    def _print_results_summary(self, results: Dict[str, Any]):
        """打印结果摘要"""
        print("\n" + "-" * 40)
        print("Evaluation Results Summary")
        print("-" * 40)
        
        # ID结果
        if results["id_results"]:
            print("\nID Datasets:")
            for dataset_name, metrics in results["id_results"].items():
                acc = metrics.get("accuracy", 0.0)
                n = metrics.get("num_samples", 0)
                print(f"  {dataset_name:20s}: {acc:.2%} ({n} samples)")
            
            avg_id = results["overall"].get("avg_id_accuracy", 0.0)
            print(f"  {'Average':20s}: {avg_id:.2%}")
        
        # OOD结果
        if results["ood_results"]:
            print("\nOOD Datasets:")
            for dataset_name, metrics in results["ood_results"].items():
                acc = metrics.get("accuracy", 0.0)
                n = metrics.get("num_samples", 0)
                print(f"  {dataset_name:20s}: {acc:.2%} ({n} samples)")
            
            avg_ood = results["overall"].get("avg_ood_accuracy", 0.0)
            print(f"  {'Average':20s}: {avg_ood:.2%}")
        
        # 持续学习指标
        if "continual_learning" in results:
            print("\nContinual Learning Metrics:")
            cl = results["continual_learning"]
            for metric_name, value in cl.items():
                print(f"  {metric_name:20s}: {value:.4f}")
        
        print("-" * 40)


class ContinualLearningMetrics:
    """
    持续学习指标计算器
    
    计算：
    - 平均准确率（Average Accuracy, AA）
    - 遗忘率（Forgetting Rate, FR）
    - 反向迁移（Backward Transfer, BWT）
    - 前向迁移（Forward Transfer, FWT）
    """
    
    def __init__(self):
        # task_results[task_id][dataset_name] = accuracy
        self.task_results: Dict[int, Dict[str, float]] = {}
        
        # 基准准确率（每个任务的初始准确率）
        self.baseline_accuracies: Dict[str, float] = {}
    
    def add_task_result(
        self,
        task_id: int,
        results: Dict[str, Any]
    ):
        """
        添加任务结果
        
        Args:
            task_id: 任务ID
            results: 评估结果字典
        """
        self.task_results[task_id] = {}
        
        # 收集ID和OOD数据集的准确率
        for dataset_name, metrics in results.get("id_results", {}).items():
            self.task_results[task_id][dataset_name] = metrics.get("accuracy", 0.0)
        
        for dataset_name, metrics in results.get("ood_results", {}).items():
            self.task_results[task_id][dataset_name] = metrics.get("accuracy", 0.0)
        
        # 如果是第一个任务，记录基准准确率
        if task_id == 0:
            for dataset_name, acc in self.task_results[0].items():
                self.baseline_accuracies[dataset_name] = acc
    
    def compute_metrics(self, current_task_id: int) -> Dict[str, float]:
        """
        计算持续学习指标
        
        Args:
            current_task_id: 当前任务ID
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # 平均准确率 (Average Accuracy)
        metrics["average_accuracy"] = self._compute_average_accuracy(current_task_id)
        
        # 遗忘率 (Forgetting Rate) - 只在多任务时计算
        if current_task_id > 0:
            metrics["forgetting_rate"] = self._compute_forgetting_rate(current_task_id)
            metrics["backward_transfer"] = self._compute_backward_transfer(current_task_id)
            metrics["forward_transfer"] = self._compute_forward_transfer(current_task_id)
        else:
            metrics["forgetting_rate"] = 0.0
            metrics["backward_transfer"] = 0.0
            metrics["forward_transfer"] = 0.0
        
        return metrics
    
    def _compute_average_accuracy(self, task_id: int) -> float:
        """
        计算平均准确率
        
        在所有已见任务上的平均准确率
        """
        if task_id not in self.task_results:
            return 0.0
        
        accuracies = self.task_results[task_id]
        if not accuracies:
            return 0.0
        
        return np.mean(list(accuracies.values()))
    
    def _compute_forgetting_rate(self, task_id: int) -> float:
        """
        计算遗忘率
        
        当前任务与之前任务在旧任务上的性能差距的平均值
        """
        if task_id <= 0:
            return 0.0
        
        forgetting_rates = []
        
        # 获取当前任务涉及的数据集
        current_datasets = set(self.task_results.get(task_id, {}).keys())
        
        for prev_task_id in range(task_id):
            prev_results = self.task_results.get(prev_task_id, {})
            curr_results = self.task_results.get(task_id, {})
            
            # 计算在prev_task_id任务数据集上的遗忘
            for dataset_name in prev_results:
                if dataset_name in curr_results:
                    prev_acc = prev_results[dataset_name]
                    curr_acc = curr_results[dataset_name]
                    forgetting = max(0, prev_acc - curr_acc)
                    forgetting_rates.append(forgetting)
        
        return np.mean(forgetting_rates) if forgetting_rates else 0.0
    
    def _compute_backward_transfer(self, task_id: int) -> float:
        """
        计算反向迁移 (BWT)
        
        学习新任务后，旧任务性能的变化
        正值表示正向迁移，负值表示遗忘
        """
        if task_id <= 0:
            return 0.0
        
        bwt_values = []
        
        for prev_task_id in range(task_id):
            prev_results = self.task_results.get(prev_task_id, {})
            curr_results = self.task_results.get(task_id, {})
            
            for dataset_name in prev_results:
                if dataset_name in curr_results:
                    acc_after = curr_results[dataset_name]
                    acc_before = prev_results[dataset_name]
                    bwt_values.append(acc_after - acc_before)
        
        return np.mean(bwt_values) if bwt_values else 0.0
    
    def _compute_forward_transfer(self, task_id: int) -> float:
        """
        计算前向迁移 (FWT)
        
        学习前一个任务对新任务的性能提升
        """
        if task_id <= 0:
            return 0.0
        
        fwt_values = []
        
        # 当前任务的数据集
        curr_results = self.task_results.get(task_id, {})
        
        for dataset_name in curr_results:
            # 当前任务在该数据集上的准确率
            curr_acc = curr_results[dataset_name]
            
            # 基准准确率（独立训练时的准确率）
            baseline_acc = self.baseline_accuracies.get(dataset_name, curr_acc)
            
            # 如果当前任务就是这个数据集的任务
            fwt = curr_acc - baseline_acc
            fwt_values.append(fwt)
        
        return np.mean(fwt_values) if fwt_values else 0.0
    
    def get_task_history(self) -> Dict[int, Dict[str, float]]:
        """获取任务历史"""
        return self.task_results.copy()


class SimpleEvaluationPipeline(EvaluationPipeline):
    """
    简化版评估Pipeline
    
    用于快速验证
    """
    
    def _evaluate_with_zeroshot(self, model, data_loader, class_names):
        """模拟零样本评估"""
        # 返回随机准确率用于测试
        return {
            "accuracy": float(torch.rand(1).item()),
            "num_samples": len(data_loader.dataset) if hasattr(data_loader, 'dataset') else 0,
        }
    
    def _evaluate_with_classifier(self, model, data_loader, classifier):
        """模拟分类器评估"""
        return {
            "accuracy": float(torch.rand(1).item()),
            "num_samples": len(data_loader.dataset) if hasattr(data_loader, 'dataset') else 0,
        }
