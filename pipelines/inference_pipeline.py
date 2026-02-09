"""
推理端Pipeline

负责：
1. 提取特征统计量
2. 构建/更新零样本分类器
3. 构建LR-RGDA分类器
4. 构建集成分类器、OOD检测器、自适应路由分类器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, List, Callable
from torch.utils.data import DataLoader

from .base_pipeline import BasePipeline, TaskContext, ModelState, StatsCache


class InferencePipeline(BasePipeline):
    """
    推理Pipeline
    
    在增量学习场景下，逐步构建分类器组件
    """
    
    def __init__(self, config):
        """
        初始化推理Pipeline
        
        Args:
            config: 推理配置（InferenceConfig）
        """
        super().__init__(config)
        self.device = getattr(config, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # 零样本分类器管理 {dataset_name: classifier_tensor}
        self.zeroshot_classifiers: Dict[str, torch.Tensor] = {}
        
        # 当前模型和processor（从model_state获取）
        self._model = None
        self._processor = None
        
        # 构建的分类器组件
        self.classifier_components: Dict[str, Any] = {}
    
    def run(
        self,
        task_context: TaskContext,
        model_state: ModelState,
        stats_cache: Optional[StatsCache] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        执行推理准备
        
        Args:
            task_context: 任务上下文
            model_state: 当前模型状态
            stats_cache: 统计量缓存
            **kwargs: 额外参数
                - data_loaders: 数据加载器列表（用于统计量收集）
                - class_names_list: 每个数据集的类别名称列表
                - processor: CLIP processor（用于零样本分类器）
                - ood_class_names_list: OOD数据集的类别名称列表（可选，用于构建完整自适应分类器）
                
        Returns:
            {
                "stats_cache": 更新后的统计量缓存,
                "zeroshot_classifiers": 零样本分类器字典,
                "classifier_components": 所有分类器组件,
            }
        """
        stats_cache = stats_cache or StatsCache()
        data_loaders = kwargs.get('data_loaders', [])
        class_names_list = kwargs.get('class_names_list', [])
        processor = kwargs.get('processor')
        ood_class_names_list = kwargs.get('ood_class_names_list', [])  # OOD类别列表
        
        print(f"[InferencePipeline] Task {task_context.task_id}: Building classifiers")
        
        # 从model_state获取模型
        if model_state.model is not None:
            self._model = model_state.model
            self._processor = processor
        else:
            raise ValueError("Model not provided in model_state")
        
        # 1. 收集当前任务的统计量
        print("[InferencePipeline] Step 1: Collecting statistics...")
        cumulative_offset = task_context.global_class_offset
        
        for i, dataset_name in enumerate(task_context.datasets):
            if i < len(data_loaders) and i < len(class_names_list):
                # 为每个数据集计算正确的偏移
                class_stats = self._collect_statistics(
                    model=self._model,
                    data_loader=data_loaders[i],
                    class_names=class_names_list[i],
                    global_offset=cumulative_offset
                )
                
                # 更新统计量缓存
                stats_cache.add_task_stats(
                    task_id=task_context.task_id,
                    dataset_name=dataset_name,
                    class_stats_list=class_stats
                )
                
                # 更新偏移量（为下一个数据集）
                cumulative_offset += len(class_names_list[i])
        
        # 2. 构建/更新零样本分类器（ID数据集）
        print("[InferencePipeline] Step 2: Building zero-shot classifiers for ID datasets...")
        for i, dataset_name in enumerate(task_context.datasets):
            if i < len(class_names_list):
                zeroshot = self._build_zeroshot_classifier(
                    model=self._model,
                    class_names=class_names_list[i]
                )
                self.zeroshot_classifiers[dataset_name] = zeroshot
        
        # 2b. 构建OOD数据集的zero-shot分类器（用于完整自适应分类器）
        if ood_class_names_list:
            print("[InferencePipeline] Step 2b: Building zero-shot classifiers for OOD datasets...")
            for ood_dataset_name, ood_class_names in ood_class_names_list:
                print(f"    Building ZS for {ood_dataset_name}: {len(ood_class_names)} classes")
                zeroshot = self._build_zeroshot_classifier(
                    model=self._model,
                    class_names=ood_class_names
                )
                self.zeroshot_classifiers[f"ood_{ood_dataset_name}"] = zeroshot
                print(f"    ZS shape: {zeroshot.shape}")
        
        # 3. 从缓存构建LR-RGDA分类器
        print("[InferencePipeline] Step 3: Building LR-RGDA classifier...")
        lr_rgda_classifier = self._build_lr_rgda_classifier(stats_cache)
        
        # 4. 构建集成分类器（Zero-shot全类别 + LR-RGDA仅ID类别）
        print("[InferencePipeline] Step 4: Building ensemble classifier...")
        id_combined_zeroshot = self._get_combined_zeroshot_id_only()
        full_combined_zeroshot = self._get_combined_zeroshot_all()
        print(f"    ID ZS: {id_combined_zeroshot.shape if id_combined_zeroshot is not None else None}")
        print(f"    Full ZS: {full_combined_zeroshot.shape if full_combined_zeroshot is not None else None}")
        print(f"    Zeroshot classifiers: {list(self.zeroshot_classifiers.keys())}")
        ensemble_classifier = self._build_ensemble_classifier(
            lr_rgda_classifier,
            id_combined_zeroshot,
            full_combined_zeroshot
        )
        
        # 5. 构建OOD检测器
        print("[InferencePipeline] Step 5: Building OOD detector...")
        ood_detector = self._build_ood_detector(lr_rgda_classifier)
        
        # 6. 构建自适应路由分类器（直接使用集成分类器，它已经包含全类别）
        print("[InferencePipeline] Step 6: Building adaptive classifier...")
        print(f"    ID ZS shape: {id_combined_zeroshot.shape if id_combined_zeroshot is not None else None}")
        print(f"    Full ZS shape: {full_combined_zeroshot.shape if full_combined_zeroshot is not None else None}")
        adaptive_classifier = self._build_adaptive_classifier(
            ensemble_classifier,
            ood_detector,
            full_combined_zeroshot
        )
        
        # 保存所有分类器组件
        self.classifier_components = {
            "lr_rgda_classifier": lr_rgda_classifier,
            "zeroshot_classifiers": self.zeroshot_classifiers.copy(),
            "id_combined_zeroshot": id_combined_zeroshot,
            "full_combined_zeroshot": full_combined_zeroshot,
            "ensemble_classifier": ensemble_classifier,
            "ood_detector": ood_detector,
            "adaptive_classifier": adaptive_classifier,
        }
        
        print(f"[InferencePipeline] All classifiers built successfully")
        print(f"  - Total classes in cache: {stats_cache.get_num_classes()}")
        print(f"  - Zero-shot classifiers: {len(self.zeroshot_classifiers)}")
        
        return {
            "stats_cache": stats_cache,
            "zeroshot_classifiers": self.zeroshot_classifiers.copy(),
            "classifier_components": self.classifier_components,
        }
    
    def _collect_statistics(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        class_names: List[str],
        global_offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        收集数据集的类别统计量
        
        Args:
            model: CLIP模型
            data_loader: 数据加载器
            class_names: 类别名称列表
            global_offset: 全局类别偏移
            
        Returns:
            每个类别的统计信息列表
        """
        # 提取特征
        features_dict = {i: [] for i in range(len(class_names))}
        
        model.eval()
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                features = model.get_image_features(images)
                features = features / features.norm(dim=-1, keepdim=True)
                
                for feat, label in zip(features.cpu(), labels):
                    local_label = label.item() if isinstance(label, torch.Tensor) else label
                    if local_label in features_dict:
                        features_dict[local_label].append(feat.numpy())
        
        # 计算统计量
        class_stats = []
        for local_class_id, feats in features_dict.items():
            if len(feats) > 0:
                feats_array = np.stack(feats)
                mean = np.mean(feats_array, axis=0)
                cov = np.cov(feats_array, rowvar=False)
                
                # 确保协方差矩阵是正定的
                if cov.ndim == 0:
                    # 单一样本情况
                    cov = np.eye(len(mean)) * 1e-4
                else:
                    cov = cov + np.eye(cov.shape[0]) * 1e-4
                
                class_stats.append({
                    "global_class_id": global_offset + local_class_id,
                    "mean": mean,
                    "cov": cov,
                    "n_samples": len(feats),
                    "class_name": class_names[local_class_id] if local_class_id < len(class_names) else f"class_{local_class_id}",
                })
        
        return class_stats
    
    def _build_zeroshot_classifier(
        self,
        model: nn.Module,
        class_names: List[str],
        templates: Optional[List[Callable]] = None
    ) -> torch.Tensor:
        """
        构建零样本分类器
        
        Args:
            model: CLIP模型
            class_names: 类别名称列表
            templates: 文本模板列表
            
        Returns:
            零样本分类器权重 [feature_dim, num_classes]
        """
        if templates is None:
            templates = [lambda c: f"a photo of a {c}."]
        
        if self._processor is None:
            raise ValueError("Processor not provided for building zero-shot classifier")
        
        model.eval()
        zeroshot_weights = []
        
        with torch.no_grad():
            for classname in class_names:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in templates]
                
                # 编码文本
                text_inputs = self._processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )
                text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                
                class_embeddings = model.get_text_features(**text_inputs)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)
        
        return torch.stack(zeroshot_weights, dim=1).to(self.device)
    
    def _build_lr_rgda_classifier(self, stats_cache: StatsCache) -> Optional[nn.Module]:
        """
        从缓存构建LR-RGDA分类器
        
        Args:
            stats_cache: 统计量缓存
            
        Returns:
            LR-RGDA分类器或None
        """
        from classifier.gaussian_classifier import LowRankGaussianDA
        from classifier.gaussian_statistics import GaussianStatistics
        
        all_stats = stats_cache.get_all_stats()
        if not all_stats:
            print("[InferencePipeline] Warning: No statistics in cache")
            return None
        
        print(f"[InferencePipeline] Building LR-RGDA with {len(all_stats)} classes")
        
        # 转换为GaussianStatistics格式
        stats_dict = {}
        for key, stat in all_stats.items():
            class_id = stat["global_class_id"]
            stats_dict[class_id] = GaussianStatistics(
                mean=torch.from_numpy(stat["mean"]).float(),
                cov=torch.from_numpy(stat["cov"]).float(),
                reg=1e-4
            )
        
        # 构建LR-RGDA分类器
        try:
            lr_rgda = LowRankGaussianDA(
                stats_dict=stats_dict,
                rank=self.config.lr_rgda.rank,
                qda_reg_alpha1=1.0,
                qda_reg_alpha2=1.0,
                qda_reg_alpha3=1e-4,
                device=self.device
            )
            return lr_rgda
        except Exception as e:
            print(f"[InferencePipeline] Error building LR-RGDA: {e}")
            return None
    
    def _build_ensemble_classifier(
        self,
        lr_rgda_classifier: Optional[nn.Module],
        id_zeroshot_classifier: Optional[torch.Tensor],
        full_zeroshot_classifier: Optional[torch.Tensor]
    ) -> Optional[nn.Module]:
        """
        构建集成分类器
        
        设计:
        1. Zero-shot分类器输出全类别(ID+OOD)的logits
        2. LR-RGDA只输出ID类别的logits
        3. 在ID类别上叠加两者，在OOD类别上只用Zero-shot
        
        Args:
            lr_rgda_classifier: LR-RGDA分类器（仅ID类别）
            id_zeroshot_classifier: ID类别的零样本分类器
            full_zeroshot_classifier: 全类别的零样本分类器（ID+OOD）
            
        Returns:
            集成分类器
        """
        if lr_rgda_classifier is None or full_zeroshot_classifier is None:
            print("[InferencePipeline] Warning: Cannot build ensemble, missing components")
            return None
        
        alpha = self.config.ensemble.alpha
        num_id_classes = id_zeroshot_classifier.shape[1] if id_zeroshot_classifier is not None else 0
        
        class EnsembleClassifier(nn.Module):
            def __init__(self, lr_rgda, full_zeroshot, num_id_classes, alpha, device):
                super().__init__()
                self.lr_rgda = lr_rgda
                self.full_zeroshot = full_zeroshot.to(device)
                self.num_id_classes = num_id_classes
                self.alpha = alpha
                self.device = device
            
            def forward(self, x):
                # Zero-shot logits: 全类别 (ID + OOD)
                zs_logits = F.linear(x, self.full_zeroshot.T)
                
                # LR-RGDA logits: 仅ID类别
                lr_logits_id = self.lr_rgda(x)
                
                # 将LR-RGDA logits扩展到全类别（OOD部分填0）
                batch_size = x.shape[0]
                total_classes = zs_logits.shape[1]
                lr_logits_full = torch.zeros(batch_size, total_classes, device=self.device)
                lr_logits_full[:, :self.num_id_classes] = lr_logits_id
                
                # 集成: ID类别叠加，OOD类别只用Zero-shot
                ensemble_logits = zs_logits + self.alpha * lr_logits_full
                
                return ensemble_logits
            
            def predict(self, x):
                return torch.argmax(self.forward(x), dim=1)
        
        return EnsembleClassifier(
            lr_rgda_classifier,
            full_zeroshot_classifier,
            num_id_classes,
            alpha,
            self.device
        )
    
    def _build_ood_detector(self, lr_rgda_classifier: Optional[nn.Module]) -> Optional[Any]:
        """
        构建OOD检测器
        
        基于LR-RGDA分类器的最大logits值进行判断
        
        Args:
            lr_rgda_classifier: LR-RGDA分类器
            
        Returns:
            OOD检测器
        """
        if lr_rgda_classifier is None:
            print("[InferencePipeline] Warning: Cannot build OOD detector, missing LR-RGDA")
            return None
        
        threshold = self.config.ood_detection.threshold
        
        class OODDetector:
            def __init__(self, classifier, threshold, device):
                self.classifier = classifier
                self.threshold = threshold
                self.device = device
            
            def is_id(self, x):
                """判断是否为ID样本"""
                with torch.no_grad():
                    logits = self.classifier(x)
                    max_logits = logits.max(dim=1)[0]
                    return max_logits > self.threshold
            
            def get_confidence(self, x):
                """获取置信度分数"""
                with torch.no_grad():
                    logits = self.classifier(x)
                    probs = F.softmax(logits, dim=1)
                    max_probs = probs.max(dim=1)[0]
                    return max_probs
        
        return OODDetector(lr_rgda_classifier, threshold, self.device)
    
    def _build_adaptive_classifier(
        self,
        ensemble_classifier: Optional[nn.Module],
        ood_detector: Optional[Any],
        zeroshot_classifier: Optional[torch.Tensor]
    ) -> Optional[Any]:
        """
        构建自适应路由分类器
        
        根据OOD检测结果动态选择分类器:
        - ID样本: 使用集成分类器（Zero-shot + LR-RGDA）
        - OOD样本: 只使用零样本分类器
        
        Args:
            ensemble_classifier: 集成分类器（输出全类别logits）
            ood_detector: OOD检测器
            zeroshot_classifier: 全类别的零样本分类器
            
        Returns:
            自适应分类器
        """
        if ood_detector is None or zeroshot_classifier is None:
            print("[InferencePipeline] Warning: Cannot build adaptive classifier, missing components")
            return None
        
        class AdaptiveClassifier:
            def __init__(self, ensemble, ood_detector, zeroshot, device):
                self.ensemble = ensemble
                self.ood_detector = ood_detector
                self.zeroshot = zeroshot.to(device)
                self.device = device
                print(f"    [AdaptiveClassifier] Zeroshot shape: {self.zeroshot.shape}")
            
            def forward(self, x):
                """前向传播，自动路由"""
                # 检测OOD
                is_id_mask = self.ood_detector.is_id(x)
                
                # 初始化输出
                batch_size = x.shape[0]
                num_classes = self.zeroshot.shape[1]
                output = torch.zeros(batch_size, num_classes, device=self.device)
                
                if is_id_mask.any():
                    # ID样本: 使用集成分类器（Zero-shot + LR-RGDA增强）
                    if self.ensemble is not None:
                        id_logits = self.ensemble(x[is_id_mask])
                    else:
                        # 如果没有ensemble，只用zero-shot
                        id_logits = torch.matmul(x[is_id_mask], self.zeroshot)
                    output[is_id_mask] = id_logits
                
                if (~is_id_mask).any():
                    # OOD样本: 只使用零样本分类器（只用Zero-shot，不用LR-RGDA）
                    ood_logits = torch.matmul(x[~is_id_mask], self.zeroshot)
                    output[~is_id_mask] = ood_logits
                
                return output
            
            def predict(self, x):
                return torch.argmax(self.forward(x), dim=1)
        
        return AdaptiveClassifier(
            ensemble_classifier,
            ood_detector,
            zeroshot_classifier,
            self.device
        )
    
    def _get_combined_zeroshot_id_only(self) -> Optional[torch.Tensor]:
        """获取ID数据集的零样本分类器（不含ood_前缀的）"""
        if not self.zeroshot_classifiers:
            return None
        
        # 只选择ID数据集的分类器（不包含ood_前缀）
        id_classifiers = {
            name: clf for name, clf in self.zeroshot_classifiers.items()
            if not name.startswith('ood_')
        }
        
        if not id_classifiers:
            return None
        
        # 按数据集名称排序后拼接
        sorted_names = sorted(id_classifiers.keys())
        classifiers = [id_classifiers[name] for name in sorted_names]
        
        return torch.cat(classifiers, dim=1)  # 在类别维度拼接
    
    def _get_combined_zeroshot_all(self) -> Optional[torch.Tensor]:
        """获取所有数据集（ID+OOD）的零样本分类器"""
        if not self.zeroshot_classifiers:
            return None
        
        # ID分类器在前，OOD分类器在后
        id_classifiers = {
            name: clf for name, clf in self.zeroshot_classifiers.items()
            if not name.startswith('ood_')
        }
        ood_classifiers = {
            name: clf for name, clf in self.zeroshot_classifiers.items()
            if name.startswith('ood_')
        }
        
        all_classifiers = []
        
        # 先添加ID分类器
        if id_classifiers:
            sorted_id_names = sorted(id_classifiers.keys())
            all_classifiers.extend([id_classifiers[name] for name in sorted_id_names])
        
        # 再添加OOD分类器
        if ood_classifiers:
            sorted_ood_names = sorted(ood_classifiers.keys())
            all_classifiers.extend([ood_classifiers[name] for name in sorted_ood_names])
        
        if not all_classifiers:
            return None
        
        return torch.cat(all_classifiers, dim=1)  # 在类别维度拼接


class SimpleInferencePipeline(InferencePipeline):
    """
    简化版推理Pipeline
    
    用于快速验证
    """
    
    def _collect_statistics(self, model, data_loader, class_names, global_offset=0):
        """模拟统计量收集"""
        print(f"[SimpleInferencePipeline] Mock collecting statistics for {len(class_names)} classes")
        
        # 返回模拟数据
        return [
            {
                "global_class_id": global_offset + i,
                "mean": np.zeros(512),
                "cov": np.eye(512),
                "n_samples": 16,
                "class_name": name,
            }
            for i, name in enumerate(class_names)
        ]
