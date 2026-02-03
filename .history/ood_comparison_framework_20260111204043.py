# -*- coding: utf-8 -*-
"""
OOD 检测器系统性比较框架 - 模块化版本
基于 classifier 文件夹中的 LDA 和 lowrank_DA 分类器，构建多种 OOD 分类器并进行性能比较

此文件现在是模块化版本的入口点，向后兼容原始 API
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import pandas as pd

# 导入模块化组件
try:
    from ood_modules import (
        OODDetectionBenchmark as Benchmark,
        OODEvaluator as Evaluator,
        OODVisualizer as Visualizer,
        OODResultsProcessor as ResultsProcessor,
        OODUtils as Utils
    )
    MODULAR_AVAILABLE = True
except ImportError:
    MODULAR_AVAILABLE = False
    print("警告: 无法导入 ood_modules，使用旧版本代码")
    # 定义空类作为占位符
    class Benchmark:
        pass
    class Evaluator:
        pass
    class Visualizer:
        pass
    class ResultsProcessor:
        pass
    class Utils:
        pass


class OODDetectionBenchmark:
    """
    系统性的 OOD 检测器比较框架
    
    此版本是模块化版本的包装器，提供向后兼容的 API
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
        if MODULAR_AVAILABLE:
            # 使用模块化版本
            self._benchmark = Benchmark(model, args, id_datasets, ood_datasets)
            self._use_modular = True
        else:
            # 使用旧版本代码
            self._use_modular = False
            self.model = model
            self.args = args
            self.id_datasets = id_datasets
            self.ood_datasets = ood_datasets
            self.detectors = {}
            self.results = {}
        
    def register_detector(self, name: str, detector):
        """
        注册一个 OOD 检测器
        
        Args:
            name: 检测器名称
            detector: 检测器实例，必须实现 fit() 和 predict_score() 方法
        """
        if self._use_modular:
            self._benchmark.register_detector(name, detector)
        else:
            self.detectors[name] = detector
            self.results[name] = {
                "id_scores": [],
                "ood_scores": {},
                "auroc": {},
                "fpr_at_95_tpr": {},
                "detection_error": {},
                "avg_precision": {}
            }
        
    def fit_all_detectors(self):
        """
        训练所有注册的检测器
        """
        if self._use_modular:
            self._benchmark.fit_all_detectors()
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
        if self._use_modular:
            Evaluator.evaluate_all_detectors(self._benchmark)
        else:
            # 旧版本代码
            print("\n" + "="*60)
            print("评估 OOD 检测器性能")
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
        if self._use_modular:
            return ResultsProcessor.get_results_dataframe(self._benchmark)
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
        if self._use_modular:
            Visualizer.visualize_results(self._benchmark, save_path)
        else:
            if not self.detectors:
                print("没有检测器可可视化")
                return
                
            # 设置样式
            plt.style.use('seaborn-v0_8-darkgrid')
            
            # 创建图形
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('OOD 检测器系统性比较', fontsize=16, fontweight='bold')
            
            detector_names = list(self.detectors.keys())
            # 使用 seaborn 的颜色调色板
            colors = sns.color_palette("husl", len(detector_names))
            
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
            ax3 = axes[0, 2]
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
                
            # 4. 检测错误率比较
            ax4 = axes[1, 0]
            avg_errors = [self.results[name].get("avg_detection_error", 1.0) * 100 for name in detector_names]
            bars = ax4.bar(detector_names, avg_errors, color=colors, alpha=