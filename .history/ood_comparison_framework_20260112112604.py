# -*- coding: utf-8 -*-
"""
OOD 检测器系统性比较框架 - 重构版本
基于新的重构管道，支持更高效的 OOD 检测器构建和评估

主要改进：
1. 避免重复特征收集
2. 基于高斯统计直接构建多种分类器
3. 统一的 API 接口
4. 保持与旧版本兼容

使用示例：
    from ood_comparison_framework import Benchmark
    benchmark = Benchmark(model, args, id_datasets, ood_datasets)
    benchmark.fit_all_detectors()
    benchmark.evaluate_all_detectors()
    benchmark.visualize_results()
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd

# 导入新的重构组件
try:
    from classifier.ood_pipeline import OODPipeline, SimpleOODPipeline
    from classifier.gaussian_feature_collector import GaussianFeatureCollector
    from classifier.unified_classifier_builder import UnifiedClassifierBuilder
    from classifier.classifier_builder import ClassifierReconstructor
    
    NEW_PIPELINE_AVAILABLE = True
    print("OOD 检测器比较框架 - 重构版本已加载")
except ImportError as e:
    NEW_PIPELINE_AVAILABLE = False
    print(f"警告: 无法导入新的重构组件: {e}")
    print("将使用简化版本")

# 导入旧的模块化组件（保持兼容）
try:
    from ood_modules.core import OODDetectionBenchmark as CoreBenchmark
    from ood_modules.evaluator import OODEvaluator
    from ood_modules.visualizer import OODVisualizer
    from ood_modules.results import OODResultsProcessor
    from ood_modules.utils import OODUtils
    
    OLD_MODULAR_AVAILABLE = True
except ImportError:
    OLD_MODULAR_AVAILABLE = False


class OODDetectionBenchmark:
    """
    系统性的 OOD 检测器比较框架
    
    提供与原始版本完全兼容的 API，内部使用模块化组件
    """
    def __init__(self, model, args, id_datasets: List[str], ood_datasets: List[str]):
        """
        初始化基准测试框架
        
        Args:
            model: 特征提取模型 (CLIP)
            args: 配置参数
            id_datasets: In-Distribution 数据集列表
            ood_datasets: Out-of-Distribution 数据集列表
        """
        self.model = model
        self.args = args
        self.id_datasets = id_datasets
        self.ood_datasets = ood_datasets
        self.detectors = {}
        self.results = {}
        
        # 如果新的管道可用，使用新的架构
        if NEW_PIPELINE_AVAILABLE:
            self._new_pipeline = OODPipeline(model, device=args.device)
        else:
            self._new_pipeline = None
            
        # 如果旧的模块化版本可用，初始化对应的组件
        if OLD_MODULAR_AVAILABLE:
            self._core = CoreBenchmark(model, args, id_datasets, ood_datasets)
        else:
            self._core = None
        
    def register_detector(self, name: str, detector):
        """
        注册一个 OOD 检测器
        
        Args:
            name: 检测器名称
            detector: 检测器实例，必须实现 fit() 和 predict_score() 方法
        """
        # 注册到本地副本
        self.detectors[name] = detector
        self.results[name] = {
            "id_scores": [],
            "ood_scores": {},
            "auroc": {},
            "fpr_at_95_tpr": {},
            "detection_error": {},
            "avg_precision": {}
        }
        
        # 如果模块化版本可用，也注册到核心
        if MODULAR_AVAILABLE and self._core:
            self._core.register_detector(name, detector)
        
    def fit_all_detectors(self):
        """
        训练所有注册的检测器
        """
        if MODULAR_AVAILABLE and self._core:
            self._core.fit_all_detectors()
        else:
            print("\n" + "="*60)
            print("训练所有 OOD 检测器")
            print("="*60)
            
            for name, detector in self.detectors.items():
                print(f"\n训练 {name} 检测器...")
                if hasattr(detector, 'fit'):
                    try:
                        detector.fit(self.id_datasets, self.args)
                        print(f"  {name} 训练完成")
                    except Exception as e:
                        print(f"  {name} 训练失败: {e}")
                else:
                    print(f"警告: {name} 检测器没有 fit 方法，跳过训练")
                
    def evaluate_all_detectors(self):
        """
        评估所有检测器在所有 OOD 数据集上的性能
        """
        if MODULAR_AVAILABLE and self._core:
            # 使用模块化评估器
            OODEvaluator.evaluate_all_detectors(self._core)
            
            # 同步结果到本地副本
            for name in self.detectors:
                core_results = self._core.get_results(name)
                if core_results:
                    self.results[name].update(core_results)
        else:
            # 使用简化版本
            self._evaluate_simplified()
                
    def _evaluate_simplified(self):
        """
        简化版本的评估逻辑
        """
        print("\n" + "="*60)
        print("评估 OOD 检测器性能 (简化版本)")
        print("="*60)
        
        # 获取测试 transform
        from utils_data import get_transforms, get_xtail_trainloader
        _, test_transform = get_transforms(self.id_datasets[0])
        
        # 1. 计算 ID 分数
        print("\n计算 ID 数据集分数...")
        for d_name in tqdm(self.id_datasets, desc="ID Datasets"):
            _, _, te_loader, _ = get_xtail_trainloader(
                root=self.args.root, dataset_name=d_name, 
                transform_train=None, transform_test=test_transform,
                num_shots=self.args.num_shots, batch_size=32
            )
            
            for name, detector in self.detectors.items():
                if hasattr(detector, 'predict_score'):
                    try:
                        scores = detector.predict_score(te_loader, self.args.device)
                        self.results[name]["id_scores"].append(scores)
                    except Exception as e:
                        print(f"  {name} 在 {d_name} 上计算分数失败: {e}")
                        self.results[name]["id_scores"].append(np.array([]))
                        
        # 合并 ID 分数
        for name in self.detectors:
            if self.results[name]["id_scores"]:
                valid_scores = [s for s in self.results[name]["id_scores"] if len(s) > 0]
                if valid_scores:
                    self.results[name]["id_scores"] = np.concatenate(valid_scores)
                else:
                    self.results[name]["id_scores"] = np.array([])
                    
        # 2. 计算 OOD 分数并评估
        print("\n评估 OOD 数据集...")
        
        # 打印表头
        header = f"{'Dataset':<15}"
        for name in self.detectors:
            header += f" | {name[:10]:<10}"
        print(header)
        print("-" * (15 + len(self.detectors) * 13))
        
        for d_name in tqdm(self.ood_datasets, desc="OOD Datasets"):
            _, _, te_loader, _ = get_xtail_trainloader(
                root=self.args.root, dataset_name=d_name, 
                transform_train=None, transform_test=test_transform,
                num_shots=16, batch_size=32
            )
            
            row = f"{d_name:<15}"
            for name, detector in self.detectors.items():
                if hasattr(detector, 'predict_score'):
                    try:
                        # 计算 OOD 分数
                        ood_scores = detector.predict_score(te_loader, self.args.device)
                        self.results[name]["ood_scores"][d_name] = ood_scores
                        
                        # 计算 AUROC
                        id_scores = self.results[name]["id_scores"]
                        if len(id_scores) > 0 and len(ood_scores) > 0:
                            y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
                            y_scores = np.concatenate([id_scores, ood_scores])
                            
                            auroc = roc_auc_score(y_true, y_scores)
                            self.results[name]["auroc"][d_name] = auroc
                            
                            # 计算 FPR@95TPR
                            fpr, tpr, _ = roc_curve(y_true, y_scores)
                            tpr_idx = np.where(tpr >= 0.95)[0]
                            if len(tpr_idx) > 0:
                                fpr_at_95_tpr = fpr[tpr_idx[0]]
                            else:
                                fpr_at_95_tpr = 1.0
                            self.results[name]["fpr_at_95_tpr"][d_name] = fpr_at_95_tpr
                            
                            # 计算检测错误率
                            detection_error = 0.5 * (1 - tpr) + 0.5 * fpr
                            min_detection_error = np.min(detection_error)
                            self.results[name]["detection_error"][d_name] = min_detection_error
                            
                            row += f" | {auroc*100:6.2f}%"
                        else:
                            row += f" | {'N/A':<10}"
                            self.results[name]["auroc"][d_name] = 0.0
                            self.results[name]["fpr_at_95_tpr"][d_name] = 1.0
                            self.results[name]["detection_error"][d_name] = 1.0
                    except Exception as e:
                        print(f"  {name} 在 {d_name} 上评估失败: {e}")
                        row += f" | {'ERR':<10}"
                        self.results[name]["auroc"][d_name] = 0.0
                        self.results[name]["fpr_at_95_tpr"][d_name] = 1.0
                        self.results[name]["detection_error"][d_name] = 1.0
                else:
                    row += f" | {'N/A':<10}"
                    
            print(row)
            
        # 3. 计算全局指标
        print("\n" + "-" * (15 + len(self.detectors) * 13))
        print("全局平均指标:")
        
        for name in self.detectors:
            if self.results[name]["auroc"]:
                # 平均 AUROC
                auroc_values = list(self.results[name]["auroc"].values())
                avg_auroc = np.mean(auroc_values) if auroc_values else 0.0
                
                # 平均 FPR@95TPR
                fpr_values = list(self.results[name]["fpr_at_95_tpr"].values())
                avg_fpr = np.mean(fpr_values) if fpr_values else 1.0
                
                # 平均检测错误率
                error_values = list(self.results[name]["detection_error"].values())
                avg_error = np.mean(error_values) if error_values else 1.0
                
                # 全局 AUROC（合并所有 OOD 数据）
                all_ood_scores = []
                for d_name in self.ood_datasets:
                    if d_name in self.results[name]["ood_scores"]:
                        all_ood_scores.append(self.results[name]["ood_scores"][d_name])
                
                if all_ood_scores and len(self.results[name]["id_scores"]) > 0:
                    all_ood_scores_concat = np.concatenate(all_ood_scores)
                    id_scores = self.results[name]["id_scores"]
                    y_true_global = np.concatenate([np.zeros(len(id_scores)), np.ones(len(all_ood_scores_concat))])
                    y_scores_global = np.concatenate([id_scores, all_ood_scores_concat])
                    global_auroc = roc_auc_score(y_true_global, y_scores_global)
                else:
                    global_auroc = 0.0
                
                self.results[name]["global_auroc"] = global_auroc
                self.results[name]["avg_auroc"] = avg_auroc
                self.results[name]["avg_fpr_at_95_tpr"] = avg_fpr
                self.results[name]["avg_detection_error"] = avg_error
                
                print(f"{name:<15}: Global AUROC = {global_auroc*100:.2f}%, "
                      f"Avg AUROC = {avg_auroc*100:.2f}%, "
                      f"Avg FPR@95TPR = {avg_fpr*100:.2f}%, "
                      f"Avg Detection Error = {avg_error*100:.2f}%")
                       
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        将结果转换为 pandas DataFrame
        
        Returns:
            DataFrame: 包含所有检测器在所有数据集上的性能指标
        """
        if MODULAR_AVAILABLE and self._core:
            return OODResultsProcessor.get_results_dataframe(self._core)
        else:
            data = []
            
            for name in self.detectors:
                for d_name in self.ood_datasets:
                    if d_name in self.results[name]["auroc"]:
                        row = {
                            "Detector": name,
                            "Dataset": d_name,
                            "AUROC": self.results[name]["auroc"][d_name] * 100,
                            "FPR@95TPR": self.results[name]["fpr_at_95_tpr"][d_name] * 100,
                            "Detection_Error": self.results[name]["detection_error"][d_name] * 100
                        }
                        data.append(row)
                        
            # 添加全局平均行
            for name in self.detectors:
                if "global_auroc" in self.results[name]:
                    row = {
                        "Detector": name,
                        "Dataset": "Global",
                        "AUROC": self.results[name]["global_auroc"] * 100,
                        "FPR@95TPR": self.results[name]["avg_fpr_at_95_tpr"] * 100,
                        "Detection_Error": self.results[name]["avg_detection_error"] * 100
                    }
                    data.append(row)
                    
            return pd.DataFrame(data)
        
    def visualize_results(self, save_path: Optional[str] = None):
        """
        可视化比较结果
        
        Args:
            save_path: 保存图像的路径，如果为 None 则显示图像
        """
        if MODULAR_AVAILABLE and self._core:
            OODVisualizer.visualize_results(self._core, save_path)
        else:
            self._visualize_simplified(save_path)
    
    def _visualize_simplified(self, save_path: Optional[str] = None):
        """
        简化版本的可视化
        """
        if not self.detectors:
            print("没有检测器可可视化")
            return
            
        # 设置样式
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('OOD 检测器系统性比较 (简化版本)', fontsize=16, fontweight='bold')
        
        detector_names = list(self.detectors.keys())
        # 使用颜色调色板
        try:
            import seaborn as sns
            colors = sns.color_palette("husl", len(detector_names))
        except ImportError:
            # 使用 matplotlib 默认颜色
            prop_cycle = plt.rcParams['axes.prop_cycle']
            colors = prop_cycle.by_key()['color']
            if len(colors) < len(detector_names):
                colors = colors * (len(detector_names) // len(colors) + 1)
            colors = colors[:len(detector_names)]
        
        # 1. 各数据集 AUROC 条形图
        ax1 = axes[0, 0]
        x = np.arange(len(self.ood_datasets))
        width = 0.8 / len(detector_names)
        
        for i, name in enumerate(detector_names):
            if self.results[name]["auroc"]:
                auroc_vals = [self.results[name]["auroc"][d] * 100 for d in self.ood_datasets]
                ax1.bar(x + i*width - width*(len(detector_names)-1)/2, auroc_vals, 
                       width, label=name, color=colors[i], alpha=0.8)
                
        ax1.set_xlabel('OOD 数据集', fontsize=12)
        ax1.set_ylabel('AUROC (%)', fontsize=12)
        ax1.set_title('各数据集 AUROC 比较', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.ood_datasets, rotation=45, ha='right', fontsize=10)
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(50, 100)
        
        # 2. 全局 AUROC 比较
        ax2 = axes[0, 1]
        global_aurocs = [self.results[name].get("global_auroc", 0) * 100 for name in detector_names]
        bars = ax2.bar(detector_names, global_aurocs, color=colors, alpha=0.8)
        ax2.set_ylabel('Global AUROC (%)', fontsize=12)
        ax2.set_title('全局 AUROC 比较', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim(50, 100)
        
        # 添加数值标签
        for bar, val in zip(bars, global_aurocs):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
        # 3. FPR@95TPR 比较
        ax3 = axes[1, 0]
        avg_fprs = [self.results[name].get("avg_fpr_at_95_tpr", 1.0) * 100 for name in detector_names]
        bars = ax3.bar(detector_names, avg_fprs, color=colors, alpha=0.8)
        ax3.set_ylabel('平均 FPR@95TPR (%)', fontsize=12)
        ax3.set_title('FPR@95TPR 比较 (越低越好)', fontsize=14, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, avg_fprs):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
        # 4. ROC 曲线 (全局)
        ax4 = axes[1, 1]
        for i, name in enumerate(detector_names):
            if "global_auroc" in self.results[name]:
                all_ood_scores = []
                for d_name in self.ood_datasets:
                    if d_name in self.results[name]["ood_scores"]:
                        all_ood_scores.append(self.results[name]["ood_scores"][d_name])
                
                if all_ood_scores and len(self.results[name]["id_scores"]) > 0:
                    all_ood_scores_concat = np.concatenate(all_ood_scores)
                    id_scores = self.results[name]["id_scores"]
                    y_true_global = np.concatenate([np.zeros(len(id_scores)), np.ones(len(all_ood_scores_concat))])
                    y_scores_global = np.concatenate([id_scores, all_ood_scores_concat])
                    
                    fpr, tpr, _ = roc_curve(y_true_global, y_scores_global)
                    ax4.plot(fpr, tpr, label=f'{name} (AUC = {self.results[name]["global_auroc"]:.3f})',
                            color=colors[i], linewidth=2, alpha=0.8)
        
        ax4.plot([0, 1], [0, 1], 'k--', linestyle='--', alpha=0.5)
        ax4.set_xlabel('False Positive Rate', fontsize=12)
        ax4.set_ylabel('True Positive Rate', fontsize=12)
        ax4.set_title('ROC 曲线 (全局)', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=10, loc='lower right')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到: {save_path}")
            plt.close(fig)
        else:
            plt.show()
    
    def print_detailed_report(self):
        """
        打印详细的性能报告
        """
        if MODULAR_AVAILABLE and self._core:
            OODResultsProcessor.print_detailed_report(self._core)
        else:
            print("\n" + "="*80)
            print("OOD 检测器详细性能报告 (简化版本)")
            print("="*80)
            
            df = self.get_results_dataframe()
            
            # 按检测器分组显示
            for name in self.detectors:
                print(f"\n{'='*40}")
                print(f"检测器: {name}")
                print(f"{'='*40}")
                
                detector_df = df[df['Detector'] == name]
                
                # 显示各数据集性能
                print("\n各数据集性能:")
                print("-" * 60)
                print(f"{'Dataset':<15} | {'AUROC':<10} | {'FPR@95TPR':<12} | {'Detection Error':<15}")
                print("-" * 60)
                
                for _, row in detector_df.iterrows():
                    if row['Dataset'] != 'Global':
                        print(f"{row['Dataset']:<15} | {row['AUROC']:>9.2f}% | {row['FPR@95TPR']:>11.2f}% | {row['Detection_Error']:>14.2f}%")
                
                # 显示全局性能
                global_row = detector_df[detector_df['Dataset'] == 'Global']
                if not global_row.empty:
                    print("-" * 60)
                    print(f"{'Global':<15} | {global_row.iloc[0]['AUROC']:>9.2f}% | {global_row.iloc[0]['FPR@95TPR']:>11.2f}% | {global_row.iloc[0]['Detection_Error']:>14.2f}%")
            
            # 显示排名
            print("\n" + "="*80)
            print("检测器排名 (按全局 AUROC)")
            print("="*80)
            
            global_results = []
            for name in self.detectors:
                if "global_auroc" in self.results[name]:
                    global_results.append({
                        'Detector': name,
                        'Global AUROC': self.results[name]["global_auroc"] * 100,
                        'Avg FPR@95TPR': self.results[name]["avg_fpr_at_95_tpr"] * 100,
                        'Avg Detection Error': self.results[name]["avg_detection_error"] * 100
                    })
            
            if global_results:
                global_df = pd.DataFrame(global_results)
                global_df = global_df.sort_values('Global AUROC', ascending=False)
                
                print(f"\n{'Rank':<5} | {'Detector':<15} | {'Global AUROC':<12} | {'Avg FPR@95TPR':<15} | {'Avg Detection Error':<20}")
                print("-" * 80)
                
                for i, (_, row) in enumerate(global_df.iterrows()):
                    print(f"{i+1:<5} | {row['Detector']:<15} | {row['Global AUROC']:>11.2f}% | {row['Avg FPR@95TPR']:>14.2f}% | {row['Avg Detection Error']:>19.2f}%")
            
            print("\n" + "="*80)
            print("报告结束")
            print("="*80)
    
    # 添加其他方法以保持 API 兼容性
    def get_detector(self, name: str):
        """
        获取已注册的检测器
        
        Args:
            name: 检测器名称
            
        Returns:
            检测器实例，如果不存在则返回 None
        """
        return self.detectors.get(name)
    
    def get_results(self, name: str = None):
        """
        获取结果
        
        Args:
            name: 检测器名称，如果为 None 则返回所有结果
            
        Returns:
            指定检测器的结果或所有结果
        """
        if name is None:
            return self.results
        return self.results.get(name)
    
    def clear_results(self):
        """
        清除所有结果
        """
        for name in self.detectors:
            self.results[name] = {
                "id_scores": [],
                "ood_scores": {},
                "auroc": {},
                "fpr_at_95_tpr": {},
                "detection_error": {},
                "avg_precision": {}
            }
    
    def get_detector_names(self) -> List[str]:
        """
        获取所有已注册检测器的名称
        
        Returns:
            检测器名称列表
        """
        return list(self.detectors.keys())
    
    def get_dataset_names(self) -> Tuple[List[str], List[str]]:
        """
        获取数据集名称
        
        Returns:
            (ID 数据集列表, OOD 数据集列表)
        """
        return self.id_datasets, self.ood_datasets
    
    def __str__(self):
        """
        返回框架的字符串表示
        """
        return (f"OODDetectionBenchmark(ID datasets: {len(self.id_datasets)}, "
                f"OOD datasets: {len(self.ood_datasets)}, "
                f"Detectors: {len(self.detectors)})")
    
    def __repr__(self):
        return self.__str__()


# 提供便捷的导入方式
if MODULAR_AVAILABLE:
    # 重新导出模块化组件
    from ood_modules.core import OODDetectionBenchmark as CoreBenchmark
    from ood_modules.evaluator import OODEvaluator
    from ood_modules.visualizer import OODVisualizer
    from ood_modules.results import OODResultsProcessor
    from ood_modules.utils import OODUtils
    
    # 创建别名
    Benchmark = OODDetectionBenchmark
    Evaluator = OODEvaluator
    Visualizer = OODVisualizer
    ResultsProcessor = OODResultsProcessor
    Utils = OODUtils
else:
    # 创建占位符
    class CoreBenchmark:
        pass
    class OODEvaluator:
        pass
    class OODVisualizer:
        pass
    class OODResultsProcessor:
        pass
    class OODUtils:
        pass
    
    Benchmark = OODDetectionBenchmark
    Evaluator = OODEvaluator
    Visualizer = OODVisualizer
    ResultsProcessor = OODResultsProcessor
    Utils = OODUtils
