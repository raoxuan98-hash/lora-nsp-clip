# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 评估器模块
包含评估逻辑，计算 AUROC、FPR@95TPR 等指标
"""

import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, auc
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .core import OODDetectionBenchmark


class OODEvaluator:
    """
    OOD 检测器评估器
    负责计算性能指标和评估检测器
    """
    
    @staticmethod
    def compute_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict:
        """
        计算 OOD 检测性能指标
        
        Args:
            id_scores: ID 数据集的分数 (越高表示越可能是 ID)
            ood_scores: OOD 数据集的分数 (越高表示越可能是 ID)
            
        Returns:
            包含各种指标的字典
        """
        if len(id_scores) == 0 or len(ood_scores) == 0:
            return {
                "auroc": 0.0,
                "fpr_at_95_tpr": 1.0,
                "detection_error": 1.0,
                "avg_precision": 0.0
            }
        
        # 合并标签和分数
        y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        y_scores = np.concatenate([id_scores, ood_scores])
        
        # 计算 AUROC
        auroc = float(roc_auc_score(y_true, y_scores))
        
        # 计算 ROC 曲线
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        # 计算 FPR@95TPR
        tpr_idx = np.where(tpr >= 0.95)[0]
        if len(tpr_idx) > 0:
            fpr_at_95_tpr = float(fpr[tpr_idx[0]])
        else:
            fpr_at_95_tpr = 1.0
        
        # 计算检测错误率
        detection_error = 0.5 * (1 - tpr) + 0.5 * fpr
        min_detection_error = float(np.min(detection_error))
        
        # 计算平均精度 (AP)
        # 注意：这里使用 AUC 作为 AP 的近似，实际 AP 需要 precision_recall_curve
        avg_precision = float(auc(fpr, tpr))  # 这只是近似值
        
        return {
            "auroc": auroc,
            "fpr_at_95_tpr": fpr_at_95_tpr,
            "detection_error": min_detection_error,
            "avg_precision": avg_precision,
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds
        }
    
    @staticmethod
    def evaluate_detector(benchmark: OODDetectionBenchmark, detector_name: str, 
                         id_scores: np.ndarray, ood_scores_dict: Dict[str, np.ndarray]) -> Dict:
        """
        评估单个检测器在所有 OOD 数据集上的性能
        
        Args:
            benchmark: 基准测试框架实例
            detector_name: 检测器名称
            id_scores: ID 数据集的分数
            ood_scores_dict: 各 OOD 数据集的分数字典
            
        Returns:
            更新后的结果字典
        """
        results = benchmark.get_results(detector_name)
        if results is None:
            return {}
        
        # 存储 ID 分数
        results["id_scores"] = id_scores
        
        # 评估每个 OOD 数据集
        for d_name, ood_scores in ood_scores_dict.items():
            if len(ood_scores) > 0:
                # 计算指标
                metrics = OODEvaluator.compute_metrics(id_scores, ood_scores)
                
                # 存储结果
                results["ood_scores"][d_name] = ood_scores
                results["auroc"][d_name] = metrics["auroc"]
                results["fpr_at_95_tpr"][d_name] = metrics["fpr_at_95_tpr"]
                results["detection_error"][d_name] = metrics["detection_error"]
                results["avg_precision"][d_name] = metrics["avg_precision"]
        
        return results
    
    @staticmethod
    def compute_global_metrics(benchmark: OODDetectionBenchmark, detector_name: str) -> Dict:
        """
        计算全局指标（合并所有 OOD 数据）
        
        Args:
            benchmark: 基准测试框架实例
            detector_name: 检测器名称
            
        Returns:
            全局指标字典
        """
        results = benchmark.get_results(detector_name)
        if results is None:
            return {}
        
        id_scores = results.get("id_scores", np.array([]))
        ood_scores_dict = results.get("ood_scores", {})
        
        if len(id_scores) == 0 or not ood_scores_dict:
            return {
                "global_auroc": 0.0,
                "avg_auroc": 0.0,
                "avg_fpr_at_95_tpr": 1.0,
                "avg_detection_error": 1.0
            }
        
        # 合并所有 OOD 分数
        all_ood_scores = []
        for scores in ood_scores_dict.values():
            if len(scores) > 0:
                all_ood_scores.append(scores)
        
        if not all_ood_scores:
            return {
                "global_auroc": 0.0,
                "avg_auroc": 0.0,
                "avg_fpr_at_95_tpr": 1.0,
                "avg_detection_error": 1.0
            }
        
        all_ood_scores_concat = np.concatenate(all_ood_scores)
        
        # 计算全局 AUROC
        y_true_global = np.concatenate([np.zeros(len(id_scores)), np.ones(len(all_ood_scores_concat))])
        y_scores_global = np.concatenate([id_scores, all_ood_scores_concat])
        global_auroc = float(roc_auc_score(y_true_global, y_scores_global))
        
        # 计算平均指标
        auroc_values = list(results.get("auroc", {}).values())
        avg_auroc = float(np.mean(auroc_values)) if auroc_values else 0.0
        
        fpr_values = list(results.get("fpr_at_95_tpr", {}).values())
        avg_fpr = float(np.mean(fpr_values)) if fpr_values else 1.0
        
        error_values = list(results.get("detection_error", {}).values())
        avg_error = float(np.mean(error_values)) if error_values else 1.0
        
        return {
            "global_auroc": global_auroc,
            "avg_auroc": avg_auroc,
            "avg_fpr_at_95_tpr": avg_fpr,
            "avg_detection_error": avg_error
        }
    
    @staticmethod
    def evaluate_all_detectors(benchmark: OODDetectionBenchmark):
        """
        评估所有检测器在所有 OOD 数据集上的性能
        这是主要的评估入口点
        
        Args:
            benchmark: 基准测试框架实例
        """
        print("\n" + "="*60)
        print("评估 OOD 检测器性能")
        print("="*60)
        
        # 获取测试 transform
        from utils_data import get_transforms, get_xtail_trainloader
        _, test_transform = get_transforms(benchmark.id_datasets[0])
        
        # 1. 计算 ID 分数
        print("\n计算 ID 数据集分数...")
        id_scores_dict = {}
        
        for d_name in tqdm(benchmark.id_datasets, desc="ID Datasets"):
            _, _, te_loader, _ = get_xtail_trainloader(
                root=benchmark.args.root, dataset_name=d_name, 
                transform_train=None, transform_test=test_transform,
                num_shots=benchmark.args.num_shots, batch_size=32
            )
            
            for name, detector in benchmark.detectors.items():
                if hasattr(detector, 'predict_score'):
                    try:
                        scores = detector.predict_score(te_loader, benchmark.args.device)
                        if name not in id_scores_dict:
                            id_scores_dict[name] = []
                        id_scores_dict[name].append(scores)
                    except Exception as e:
                        print(f"  {name} 在 {d_name} 上计算分数失败: {e}")
                        if name not in id_scores_dict:
                            id_scores_dict[name] = []
                        id_scores_dict[name].append(np.array([]))
        
        # 合并 ID 分数
        for name in benchmark.detectors:
            if name in id_scores_dict and id_scores_dict[name]:
                valid_scores = [s for s in id_scores_dict[name] if len(s) > 0]
                if valid_scores:
                    id_scores_dict[name] = np.concatenate(valid_scores)
                else:
                    id_scores_dict[name] = np.array([])
            else:
                id_scores_dict[name] = np.array([])
        
        # 2. 计算 OOD 分数并评估
        print("\n评估 OOD 数据集...")
        
        # 打印表头
        header = f"{'Dataset':<15}"
        for name in benchmark.detectors:
            header += f" | {name[:10]:<10}"
        print(header)
        print("-" * (15 + len(benchmark.detectors) * 13))
        
        for d_name in tqdm(benchmark.ood_datasets, desc="OOD Datasets"):
            _, _, te_loader, _ = get_xtail_trainloader(
                root=benchmark.args.root, dataset_name=d_name, 
                transform_train=None, transform_test=test_transform,
                num_shots=16, batch_size=32
            )
            
            row = f"{d_name:<15}"
            ood_scores_dict = {}
            
            for name, detector in benchmark.detectors.items():
                if hasattr(detector, 'predict_score'):
                    try:
                        # 计算 OOD 分数
                        ood_scores = detector.predict_score(te_loader, benchmark.args.device)
                        ood_scores_dict[name] = ood_scores
                        
                        # 评估并更新结果
                        OODEvaluator.evaluate_detector(
                            benchmark, name, 
                            id_scores_dict.get(name, np.array([])), 
                            {d_name: ood_scores}
                        )
                        
                        # 获取 AUROC 用于显示
                        results = benchmark.get_results(name)
                        if results and d_name in results.get("auroc", {}):
                            auroc = results["auroc"][d_name]
                            row += f" | {auroc*100:6.2f}%"
                        else:
                            row += f" | {'N/A':<10}"
                    except Exception as e:
                        print(f"  {name} 在 {d_name} 上评估失败: {e}")
                        row += f" | {'ERR':<10}"
                else:
                    row += f" | {'N/A':<10}"
            
            print(row)
            
        # 3. 计算全局指标
        print("\n" + "-" * (15 + len(benchmark.detectors) * 13))
        print("全局平均指标:")
        
        for name in benchmark.detectors:
            global_metrics = OODEvaluator.compute_global_metrics(benchmark, name)
            
            # 更新结果
            results = benchmark.get_results(name)
            if results:
                results.update(global_metrics)
            
            # 打印结果
            if global_metrics:
                print(f"{name:<15}: Global AUROC = {global_metrics['global_auroc']*100:.2f}%, "
                      f"Avg AUROC = {global_metrics['avg_auroc']*100:.2f}%, "
                      f"Avg FPR@95TPR = {global_metrics['avg_fpr_at_95_tpr']*100:.2f}%, "
                      f"Avg Detection Error = {global_metrics['avg_detection_error']*100:.2f}%")