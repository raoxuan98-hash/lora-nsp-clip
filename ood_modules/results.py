# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 结果模块
包含结果处理和报告生成功能
"""

import pandas as pd
from typing import Dict, List, Optional
import numpy as np

from .core import OODDetectionBenchmark


class OODResultsProcessor:
    """
    OOD 检测器结果处理器
    负责处理、分析和报告结果
    """
    
    @staticmethod
    def get_results_dataframe(benchmark: OODDetectionBenchmark) -> pd.DataFrame:
        """
        将结果转换为 pandas DataFrame
        
        Args:
            benchmark: 基准测试框架实例
            
        Returns:
            DataFrame: 包含所有检测器在所有数据集上的性能指标
        """
        data = []
        
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if not results:
                continue
                
            for d_name in benchmark.ood_datasets:
                if d_name in results.get("auroc", {}):
                    row = {
                        "Detector": name,
                        "Dataset": d_name,
                        "AUROC": results["auroc"][d_name] * 100,
                        "FPR@95TPR": results["fpr_at_95_tpr"][d_name] * 100,
                        "Detection_Error": results["detection_error"][d_name] * 100
                    }
                    data.append(row)
                    
        # 添加全局平均行
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if results and "global_auroc" in results:
                row = {
                    "Detector": name,
                    "Dataset": "Global",
                    "AUROC": results["global_auroc"] * 100,
                    "FPR@95TPR": results["avg_fpr_at_95_tpr"] * 100,
                    "Detection_Error": results["avg_detection_error"] * 100
                }
                data.append(row)
                
        return pd.DataFrame(data)
    
    @staticmethod
    def get_summary_dataframe(benchmark: OODDetectionBenchmark) -> pd.DataFrame:
        """
        获取摘要 DataFrame，包含每个检测器的全局指标
        
        Args:
            benchmark: 基准测试框架实例
            
        Returns:
            DataFrame: 包含每个检测器的全局指标
        """
        summary_data = []
        
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if not results:
                continue
                
            if "global_auroc" in results:
                row = {
                    "Detector": name,
                    "Global AUROC": results["global_auroc"] * 100,
                    "Avg AUROC": results.get("avg_auroc", 0) * 100,
                    "Avg FPR@95TPR": results.get("avg_fpr_at_95_tpr", 1.0) * 100,
                    "Avg Detection Error": results.get("avg_detection_error", 1.0) * 100,
                    "Num ID Samples": len(results.get("id_scores", [])),
                    "Num OOD Datasets": len(results.get("ood_scores", {}))
                }
                summary_data.append(row)
        
        return pd.DataFrame(summary_data)
    
    @staticmethod
    def print_detailed_report(benchmark: OODDetectionBenchmark):
        """
        打印详细的性能报告
        
        Args:
            benchmark: 基准测试框架实例
        """
        print("\n" + "="*80)
        print("OOD 检测器详细性能报告")
        print("="*80)
        
        df = OODResultsProcessor.get_results_dataframe(benchmark)
        
        # 按检测器分组显示
        for name in benchmark.detectors:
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
        OODResultsProcessor.print_ranking(benchmark)
        
        print("\n" + "="*80)
        print("报告结束")
        print("="*80)
    
    @staticmethod
    def print_ranking(benchmark: OODDetectionBenchmark, metric: str = "global_auroc"):
        """
        打印检测器排名
        
        Args:
            benchmark: 基准测试框架实例
            metric: 排名依据的指标 ('global_auroc', 'avg_fpr_at_95_tpr', 'avg_detection_error')
        """
        print("\n" + "="*80)
        
        metric_titles = {
            "global_auroc": "全局 AUROC",
            "avg_fpr_at_95_tpr": "平均 FPR@95TPR",
            "avg_detection_error": "平均检测错误率"
        }
        
        if metric not in metric_titles:
            print(f"未知指标: {metric}")
            return
            
        print(f"检测器排名 (按{metric_titles[metric]})")
        print("="*80)
        
        global_results = []
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if results and "global_auroc" in results:
                global_results.append({
                    'Detector': name,
                    'Global AUROC': results["global_auroc"] * 100,
                    'Avg FPR@95TPR': results.get("avg_fpr_at_95_tpr", 1.0) * 100,
                    'Avg Detection Error': results.get("avg_detection_error", 1.0) * 100
                })
        
        if not global_results:
            print("没有可用的全局结果")
            return
        
        global_df = pd.DataFrame(global_results)
        
        # 根据指标排序
        if metric == "global_auroc":
            global_df = global_df.sort_values('Global AUROC', ascending=False)
            metric_col = 'Global AUROC'
        elif metric == "avg_fpr_at_95_tpr":
            global_df = global_df.sort_values('Avg FPR@95TPR', ascending=True)
            metric_col = 'Avg FPR@95TPR'
        elif metric == "avg_detection_error":
            global_df = global_df.sort_values('Avg Detection Error', ascending=True)
            metric_col = 'Avg Detection Error'
        
        print(f"\n{'Rank':<5} | {'Detector':<15} | {'Global AUROC':<12} | {'Avg FPR@95TPR':<15} | {'Avg Detection Error':<20}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(global_df.iterrows()):
            print(f"{i+1:<5} | {row['Detector']:<15} | {row['Global AUROC']:>11.2f}% | {row['Avg FPR@95TPR']:>14.2f}% | {row['Avg Detection Error']:>19.2f}%")
    
    @staticmethod
    def save_results_to_csv(benchmark: OODDetectionBenchmark, filepath: str):
        """
        将结果保存到 CSV 文件
        
        Args:
            benchmark: 基准测试框架实例
            filepath: 保存路径
        """
        df = OODResultsProcessor.get_results_dataframe(benchmark)
        df.to_csv(filepath, index=False)
        print(f"结果已保存到: {filepath}")
    
    @staticmethod
    def save_summary_to_csv(benchmark: OODDetectionBenchmark, filepath: str):
        """
        将摘要保存到 CSV 文件
        
        Args:
            benchmark: 基准测试框架实例
            filepath: 保存路径
        """
        df = OODResultsProcessor.get_summary_dataframe(benchmark)
        df.to_csv(filepath, index=False)
        print(f"摘要已保存到: {filepath}")
    
    @staticmethod
    def get_best_detector(benchmark: OODDetectionBenchmark, metric: str = "global_auroc") -> Optional[str]:
        """
        获取最佳检测器
        
        Args:
            benchmark: 基准测试框架实例
            metric: 评估指标 ('global_auroc', 'avg_fpr_at_95_tpr', 'avg_detection_error')
            
        Returns:
            最佳检测器名称，如果没有结果则返回 None
        """
        best_name = None
        best_value = None
        
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if not results or "global_auroc" not in results:
                continue
                
            if metric == "global_auroc":
                value = results["global_auroc"]
                if best_value is None or value > best_value:
                    best_value = value
                    best_name = name
            elif metric == "avg_fpr_at_95_tpr":
                value = results.get("avg_fpr_at_95_tpr", 1.0)
                if best_value is None or value < best_value:
                    best_value = value
                    best_name = name
            elif metric == "avg_detection_error":
                value = results.get("avg_detection_error", 1.0)
                if best_value is None or value < best_value:
                    best_value = value
                    best_name = name
        
        return best_name
    
    @staticmethod
    def get_detector_statistics(benchmark: OODDetectionBenchmark, detector_name: str) -> Dict:
        """
        获取检测器的详细统计信息
        
        Args:
            benchmark: 基准测试框架实例
            detector_name: 检测器名称
            
        Returns:
            统计信息字典
        """
        results = benchmark.get_results(detector_name)
        if not results:
            return {}
        
        stats = {
            "detector_name": detector_name,
            "num_id_samples": len(results.get("id_scores", [])),
            "num_ood_datasets": len(results.get("ood_scores", {})),
            "total_ood_samples": 0,
            "id_score_stats": {},
            "ood_score_stats": {}
        }
        
        # ID 分数统计
        id_scores = results.get("id_scores", [])
        if len(id_scores) > 0:
            stats["id_score_stats"] = {
                "mean": float(np.mean(id_scores)),
                "std": float(np.std(id_scores)),
                "min": float(np.min(id_scores)),
                "max": float(np.max(id_scores)),
                "median": float(np.median(id_scores))
            }
        
        # OOD 分数统计
        ood_scores_dict = results.get("ood_scores", {})
        all_ood_scores = []
        for d_name, scores in ood_scores_dict.items():
            if len(scores) > 0:
                all_ood_scores.extend(scores)
                stats["total_ood_samples"] += len(scores)
        
        if all_ood_scores:
            all_ood_scores = np.array(all_ood_scores)
            stats["ood_score_stats"] = {
                "mean": float(np.mean(all_ood_scores)),
                "std": float(np.std(all_ood_scores)),
                "min": float(np.min(all_ood_scores)),
                "max": float(np.max(all_ood_scores)),
                "median": float(np.median(all_ood_scores))
            }
        
        # 性能指标
        if "global_auroc" in results:
            stats["performance"] = {
                "global_auroc": results["global_auroc"],
                "avg_auroc": results.get("avg_auroc", 0),
                "avg_fpr_at_95_tpr": results.get("avg_fpr_at_95_tpr", 1.0),
                "avg_detection_error": results.get("avg_detection_error", 1.0)
            }
        
        return stats
    
    @staticmethod
    def compare_detectors(benchmark: OODDetectionBenchmark, detector1: str, detector2: str) -> Dict:
        """
        比较两个检测器的性能
        
        Args:
            benchmark: 基准测试框架实例
            detector1: 第一个检测器名称
            detector2: 第二个检测器名称
            
        Returns:
            比较结果字典
        """
        results1 = benchmark.get_results(detector1)
        results2 = benchmark.get_results(detector2)
        
        if not results1 or not results2:
            return {"error": "一个或两个检测器没有结果"}
        
        comparison = {
            "detector1": detector1,
            "detector2": detector2,
            "global_auroc_diff": 0.0,
            "avg_fpr_diff": 0.0,
            "avg_error_diff": 0.0,
            "winner": None
        }
        
        if "global_auroc" in results1 and "global_auroc" in results2:
            comparison["global_auroc_diff"] = results1["global_auroc"] - results2["global_auroc"]
            comparison["avg_fpr_diff"] = results1.get("avg_fpr_at_95_tpr", 1.0) - results2.get("avg_fpr_at_95_tpr", 1.0)
            comparison["avg_error_diff"] = results1.get("avg_detection_error", 1.0) - results2.get("avg_detection_error", 1.0)
            
            # 确定胜者
            if results1["global_auroc"] > results2["global_auroc"]:
                comparison["winner"] = detector1
            elif results1["global_auroc"] < results2["global_auroc"]:
                comparison["winner"] = detector2
            else:
                comparison["winner"] = "平局"
        
        return comparison