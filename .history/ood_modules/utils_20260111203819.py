# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 工具模块
包含辅助函数和工具
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
import pickle
import json
import os


class OODUtils:
    """
    OOD 检测器工具类
    提供各种辅助功能
    """
    
    @staticmethod
    def save_benchmark(benchmark, filepath: str):
        """
        保存基准测试框架到文件
        
        Args:
            benchmark: OODDetectionBenchmark 实例
            filepath: 保存路径
        """
        # 注意：不能直接保存包含模型的对象，需要特殊处理
        save_data = {
            "id_datasets": benchmark.id_datasets,
            "ood_datasets": benchmark.ood_datasets,
            "detector_names": list(benchmark.detectors.keys()),
            "results": benchmark.results,
            "args": benchmark.args if hasattr(benchmark, 'args') else None
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"基准测试框架已保存到: {filepath}")
    
    @staticmethod
    def load_benchmark(filepath: str, model=None, args=None):
        """
        从文件加载基准测试框架
        
        Args:
            filepath: 加载路径
            model: 模型实例（可选）
            args: 参数（可选）
            
        Returns:
            部分恢复的基准测试框架
        """
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        # 创建基准测试框架
        from .core import OODDetectionBenchmark
        benchmark = OODDetectionBenchmark(
            model=model,
            args=args or save_data.get("args"),
            id_datasets=save_data["id_datasets"],
            ood_datasets=save_data["ood_datasets"]
        )
        
        # 恢复结果
        benchmark.results = save_data.get("results", {})
        
        # 注意：检测器需要重新注册
        print(f"基准测试框架已从 {filepath} 加载")
        print(f"需要重新注册检测器: {save_data.get('detector_names', [])}")
        
        return benchmark
    
    @staticmethod
    def export_results_json(benchmark, filepath: str):
        """
        将结果导出为 JSON 格式
        
        Args:
            benchmark: 基准测试框架实例
            filepath: 保存路径
        """
        export_data = {
            "id_datasets": benchmark.id_datasets,
            "ood_datasets": benchmark.ood_datasets,
            "detectors": {},
            "summary": {}
        }
        
        for name in benchmark.detectors:
            results = benchmark.get_results(name)
            if not results:
                continue
                
            # 转换 numpy 数组为列表
            detector_data = {}
            for key, value in results.items():
                if isinstance(value, np.ndarray):
                    detector_data[key] = value.tolist()
                elif isinstance(value, dict):
                    # 处理嵌套字典
                    converted_dict = {}
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, np.ndarray):
                            converted_dict[sub_key] = sub_value.tolist()
                        else:
                            converted_dict[sub_key] = sub_value
                    detector_data[key] = converted_dict
                else:
                    detector_data[key] = value
            
            export_data["detectors"][name] = detector_data
            
            # 添加摘要
            if "global_auroc" in results:
                export_data["summary"][name] = {
                    "global_auroc": results["global_auroc"],
                    "avg_auroc": results.get("avg_auroc", 0),
                    "avg_fpr_at_95_tpr": results.get("avg_fpr_at_95_tpr", 1.0),
                    "avg_detection_error": results.get("avg_detection_error", 1.0)
                }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        print(f"结果已导出到 JSON: {filepath}")
    
    @staticmethod
    def compute_statistical_significance(benchmark, detector1: str, detector2: str, 
                                        metric: str = "auroc", n_bootstrap: int = 1000) -> Dict:
        """
        计算两个检测器性能差异的统计显著性
        
        Args:
            benchmark: 基准测试框架实例
            detector1: 第一个检测器名称
            detector2: 第二个检测器名称
            metric: 评估指标 ('auroc', 'fpr_at_95_tpr', 'detection_error')
            n_bootstrap: 自助法重采样次数
            
        Returns:
            统计显著性结果
        """
        results1 = benchmark.get_results(detector1)
        results2 = benchmark.get_results(detector2)
        
        if not results1 or not results2:
            return {"error": "一个或两个检测器没有结果"}
        
        # 收集各数据集的指标值
        metric_values1 = []
        metric_values2 = []
        
        for d_name in benchmark.ood_datasets:
            if d_name in results1.get(metric, {}) and d_name in results2.get(metric, {}):
                metric_values1.append(results1[metric][d_name])
                metric_values2.append(results2[metric][d_name])
        
        if not metric_values1 or not metric_values2:
            return {"error": "没有足够的数据进行统计检验"}
        
        # 计算原始差异
        diff_original = np.mean(metric_values1) - np.mean(metric_values2)
        
        # 自助法计算置信区间
        n_datasets = len(metric_values1)
        bootstrap_diffs = []
        
        for _ in range(n_bootstrap):
            # 重采样数据集索引
            indices = np.random.choice(n_datasets, size=n_datasets, replace=True)
            
            # 计算重采样后的差异
            sample1 = [metric_values1[i] for i in indices]
            sample2 = [metric_values2[i] for i in indices]
            bootstrap_diffs.append(np.mean(sample1) - np.mean(sample2))
        
        # 计算置信区间
        ci_lower = np.percentile(bootstrap_diffs, 2.5)
        ci_upper = np.percentile(bootstrap_diffs, 97.5)
        
        # 计算 p 值（双侧检验）
        p_value = np.mean(np.abs(bootstrap_diffs) >= np.abs(diff_original))
        
        return {
            "detector1": detector1,
            "detector2": detector2,
            "metric": metric,
            "mean_diff": float(diff_original),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
            "p_value": float(p_value),
            "significant": p_value < 0.05,
            "n_datasets": n_datasets,
            "n_bootstrap": n_bootstrap
        }
    
    @staticmethod
    def normalize_scores(scores: np.ndarray, method: str = "minmax") -> np.ndarray:
        """
        标准化分数
        
        Args:
            scores: 原始分数数组
            method: 标准化方法 ('minmax', 'zscore', 'softmax')
            
        Returns:
            标准化后的分数
        """
        if len(scores) == 0:
            return scores
        
        if method == "minmax":
            min_val = np.min(scores)
            max_val = np.max(scores)
            if max_val - min_val > 0:
                return (scores - min_val) / (max_val - min_val)
            else:
                return np.zeros_like(scores)
        
        elif method == "zscore":
            mean_val = np.mean(scores)
            std_val = np.std(scores)
            if std_val > 0:
                return (scores - mean_val) / std_val
            else:
                return np.zeros_like(scores)
        
        elif method == "softmax":
            # 使用 softmax 将分数转换为概率
            exp_scores = np.exp(scores - np.max(scores))
            return exp_scores / np.sum(exp_scores)
        
        else:
            raise ValueError(f"未知的标准化方法: {method}")
    
    @staticmethod
    def combine_detectors(benchmark, detector_names: List[str], 
                         method: str = "average") -> np.ndarray:
        """
        组合多个检测器的分数
        
        Args:
            benchmark: 基准测试框架实例
            detector_names: 要组合的检测器名称列表
            method: 组合方法 ('average', 'max', 'min', 'product')
            
        Returns:
            组合后的分数（如果可能）
        """
        if not detector_names:
            return np.array([])
        
        all_scores = []
        for name in detector_names:
            results = benchmark.get_results(name)
            if results and "id_scores" in results:
                all_scores.append(results["id_scores"])
        
        if not all_scores:
            return np.array([])
        
        # 确保所有分数长度相同
        min_len = min(len(scores) for scores in all_scores)
        all_scores = [scores[:min_len] for scores in all_scores]
        
        # 组合分数
        if method == "average":
            combined = np.mean(all_scores, axis=0)
        elif method == "max":
            combined = np.max(all_scores, axis=0)
        elif method == "min":
            combined = np.min(all_scores, axis=0)
        elif method == "product":
            combined = np.prod(all_scores, axis=0)
        else:
            raise ValueError(f"未知的组合方法: {method}")
        
        return combined
    
    @staticmethod
    def create_detector_report(benchmark, output_dir: str):
        """
        创建完整的检测器报告
        
        Args:
            benchmark: 基准测试框架实例
            output_dir: 输出目录
        """
        import os
        from datetime import datetime
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 保存结果到 CSV
        from .results import OODResultsProcessor
        csv_path = os.path.join(output_dir, f"ood_results_{timestamp}.csv")
        OODResultsProcessor.save_results_to_csv(benchmark, csv_path)
        
        # 2. 保存摘要到 CSV
        summary_path = os.path.join(output_dir, f"ood_summary_{timestamp}.csv")
        OODResultsProcessor.save_summary_to_csv(benchmark, summary_path)
        
        # 3. 导出为 JSON
        json_path = os.path.join(output_dir, f"ood_results_{timestamp}.json")
        OODUtils.export_results_json(benchmark, json_path)
        
        # 4. 生成可视化图表
        from .visualizer import OODVisualizer
        vis_dir = os.path.join(output_dir, "visualizations")
        OODVisualizer.save_all_visualizations(benchmark, vis_dir)
        
        # 5. 生成文本报告
        report_path = os.path.join(output_dir, f"ood_report_{timestamp}.txt")
        with open(report_path, 'w') as f:
            import sys
            original_stdout = sys.stdout
            sys.stdout = f
            
            print("="*80)
            print("OOD 检测器比较报告")
            print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80)
            print()
            
            OODResultsProcessor.print_detailed_report(benchmark)
            
            sys.stdout = original_stdout
        
        print(f"完整报告已生成到: {output_dir}")
        print(f"- 结果 CSV: {csv_path}")
        print(f"- 摘要 CSV: {summary_path}")
        print(f"- JSON 数据: {json_path}")
        print(f"- 可视化图表: {vis_dir}")
        print(f"- 文本报告: {report_path}")