# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 可视化模块
包含所有可视化功能，生成图表和热力图
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import pandas as pd

from .core import OODDetectionBenchmark

# 尝试导入 seaborn，如果不可用则使用 matplotlib 默认颜色
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    print("警告: seaborn 不可用，使用 matplotlib 默认颜色")


class OODVisualizer:
    """
    OOD 检测器可视化器
    负责生成各种可视化图表
    """
    
    @staticmethod
    def create_comparison_figure(benchmark: OODDetectionBenchmark,
                                figsize: tuple = (18, 12),
                                style: str = 'seaborn-v0_8-darkgrid'):
        """
        创建完整的比较图表
        
        Args:
            benchmark: 基准测试框架实例
            figsize: 图形大小
            style: matplotlib 样式
            
        Returns:
            matplotlib Figure 对象
        """
        if not benchmark.detectors:
            print("没有检测器可可视化")
            return None
            
        # 设置样式
        plt.style.use(style)
        
        # 创建图形
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('OOD 检测器系统性比较', fontsize=16, fontweight='bold')
        
        detector_names = list(benchmark.detectors.keys())
        # 使用颜色调色板
        if SEABORN_AVAILABLE:
            colors = sns.color_palette("husl", len(detector_names))
        else:
            # 使用 matplotlib 的 tab20 颜色映射
            # 使用 matplotlib 的颜色循环
            prop_cycle = plt.rcParams['axes.prop_cycle']
            colors = prop_cycle.by_key()['color']
            # 如果颜色不够，重复使用
            if len(colors) < len(detector_names):
                colors = colors * (len(detector_names) // len(colors) + 1)
            colors = colors[:len(detector_names)]
        
        # 1. 各数据集 AUROC 条形图
        OODVisualizer._plot_dataset_auroc(axes[0, 0], benchmark, detector_names, colors)
        
        # 2. 全局 AUROC 比较
        OODVisualizer._plot_global_auroc(axes[0, 1], benchmark, detector_names, colors)
        
        # 3. FPR@95TPR 比较
        OODVisualizer._plot_fpr_comparison(axes[0, 2], benchmark, detector_names, colors)
        
        # 4. 检测错误率比较
        OODVisualizer._plot_detection_error(axes[1, 0], benchmark, detector_names, colors)
        
        # 5. ROC 曲线 (全局)
        OODVisualizer._plot_global_roc_curves(axes[1, 1], benchmark, detector_names, colors)
        
        # 6. 热力图：各检测器在各数据集上的 AUROC
        OODVisualizer._plot_auroc_heatmap(axes[1, 2], benchmark, detector_names)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def _plot_dataset_auroc(ax, benchmark: OODDetectionBenchmark, 
                           detector_names: List[str], colors: List):
        """
        绘制各数据集 AUROC 条形图
        """
        x = np.arange(len(benchmark.ood_datasets))
        width = 0.8 / len(detector_names)
        
        for i, name in enumerate(detector_names):
            results = benchmark.get_results(name)
            if results and results.get("auroc"):
                auroc_vals = [results["auroc"].get(d, 0) * 100 for d in benchmark.ood_datasets]
                ax.bar(x + i*width - width*(len(detector_names)-1)/2, auroc_vals, 
                       width, label=name, color=colors[i], alpha=0.8)
                
        ax.set_xlabel('OOD 数据集', fontsize=12)
        ax.set_ylabel('AUROC (%)', fontsize=12)
        ax.set_title('各数据集 AUROC 比较', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(benchmark.ood_datasets, rotation=45, ha='right', fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(50, 100)
    
    @staticmethod
    def _plot_global_auroc(ax, benchmark: OODDetectionBenchmark, 
                          detector_names: List[str], colors: List):
        """
        绘制全局 AUROC 比较条形图
        """
        global_aurocs = []
        for name in detector_names:
            results = benchmark.get_results(name)
            global_auroc = results.get("global_auroc", 0) * 100 if results else 0.0
            global_aurocs.append(global_auroc)
        
        bars = ax.bar(detector_names, global_aurocs, color=colors, alpha=0.8)
        ax.set_ylabel('Global AUROC (%)', fontsize=12)
        ax.set_title('全局 AUROC 比较', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(50, 100)
        
        # 添加数值标签
        for bar, val in zip(bars, global_aurocs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    @staticmethod
    def _plot_fpr_comparison(ax, benchmark: OODDetectionBenchmark, 
                            detector_names: List[str], colors: List):
        """
        绘制 FPR@95TPR 比较条形图
        """
        avg_fprs = []
        for name in detector_names:
            results = benchmark.get_results(name)
            avg_fpr = results.get("avg_fpr_at_95_tpr", 1.0) * 100 if results else 100.0
            avg_fprs.append(avg_fpr)
        
        bars = ax.bar(detector_names, avg_fprs, color=colors, alpha=0.8)
        ax.set_ylabel('平均 FPR@95TPR (%)', fontsize=12)
        ax.set_title('FPR@95TPR 比较 (越低越好)', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, avg_fprs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    @staticmethod
    def _plot_detection_error(ax, benchmark: OODDetectionBenchmark, 
                             detector_names: List[str], colors: List):
        """
        绘制检测错误率比较条形图
        """
        avg_errors = []
        for name in detector_names:
            results = benchmark.get_results(name)
            avg_error = results.get("avg_detection_error", 1.0) * 100 if results else 100.0
            avg_errors.append(avg_error)
        
        bars = ax.bar(detector_names, avg_errors, color=colors, alpha=0.8)
        ax.set_ylabel('平均检测错误率 (%)', fontsize=12)
        ax.set_title('检测错误率比较 (越低越好)', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, avg_errors):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    @staticmethod
    def _plot_global_roc_curves(ax, benchmark: OODDetectionBenchmark, 
                               detector_names: List[str], colors: List):
        """
        绘制全局 ROC 曲线
        """
        from sklearn.metrics import roc_curve
        
        for i, name in enumerate(detector_names):
            results = benchmark.get_results(name)
            if results and "global_auroc" in results:
                all_ood_scores = []
                for d_name in benchmark.ood_datasets:
                    if d_name in results.get("ood_scores", {}):
                        all_ood_scores.append(results["ood_scores"][d_name])
                
                if all_ood_scores and len(results.get("id_scores", [])) > 0:
                    all_ood_scores_concat = np.concatenate(all_ood_scores)
                    id_scores = results["id_scores"]
                    y_true_global = np.concatenate([np.zeros(len(id_scores)), np.ones(len(all_ood_scores_concat))])
                    y_scores_global = np.concatenate([id_scores, all_ood_scores_concat])
                    
                    fpr, tpr, _ = roc_curve(y_true_global, y_scores_global)
                    ax.plot(fpr, tpr, label=f'{name} (AUC = {results["global_auroc"]:.3f})',
                            color=colors[i], linewidth=2, alpha=0.8)
        
        ax.plot([0, 1], [0, 1], 'k--', linestyle='--', alpha=0.5)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC 曲线 (全局)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='lower right')
        ax.grid(True, alpha=0.3)
    
    @staticmethod
    def _plot_auroc_heatmap(ax, benchmark: OODDetectionBenchmark, detector_names: List[str]):
        """
        绘制 AUROC 热力图
        """
        heatmap_data = []
        for name in detector_names:
            results = benchmark.get_results(name)
            row = []
            for d_name in benchmark.ood_datasets:
                if results and d_name in results.get("auroc", {}):
                    row.append(results["auroc"][d_name] * 100)
                else:
                    row.append(0.0)
            heatmap_data.append(row)
        
        if heatmap_data:
            im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
            ax.set_xticks(np.arange(len(benchmark.ood_datasets)))
            ax.set_yticks(np.arange(len(detector_names)))
            ax.set_xticklabels(benchmark.ood_datasets, rotation=45, ha='right', fontsize=10)
            ax.set_yticklabels(detector_names, fontsize=10)
            ax.set_title('AUROC 热力图 (%)', fontsize=14, fontweight='bold')
            
            # 添加数值标签
            for i in range(len(detector_names)):
                for j in range(len(benchmark.ood_datasets)):
                    text = ax.text(j, i, f'{heatmap_data[i][j]:.1f}',
                                   ha="center", va="center", color="black", fontsize=9, fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='AUROC (%)')
    
    @staticmethod
    def visualize_results(benchmark: OODDetectionBenchmark, save_path: Optional[str] = None):
        """
        可视化比较结果
        
        Args:
            benchmark: 基准测试框架实例
            save_path: 保存图像的路径，如果为 None 则显示图像
        """
        fig = OODVisualizer.create_comparison_figure(benchmark)
        
        if fig is None:
            return
            
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到: {save_path}")
            plt.close(fig)
        else:
            plt.show()
    
    @staticmethod
    def plot_single_metric(benchmark: OODDetectionBenchmark, metric: str = "auroc", 
                          figsize: tuple = (10, 6)):
        """
        绘制单个指标的条形图
        
        Args:
            benchmark: 基准测试框架实例
            metric: 指标名称 ('auroc', 'fpr_at_95_tpr', 'detection_error')
            figsize: 图形大小
        """
        if not benchmark.detectors:
            print("没有检测器可可视化")
            return
        
        metric_titles = {
            "auroc": "AUROC (%)",
            "fpr_at_95_tpr": "FPR@95TPR (%)",
            "detection_error": "Detection Error (%)"
        }
        
        if metric not in metric_titles:
            print(f"未知指标: {metric}，可用指标: {list(metric_titles.keys())}")
            return
        
        plt.figure(figsize=figsize)
        
        detector_names = list(benchmark.detectors.keys())
        # 使用颜色调色板
        if SEABORN_AVAILABLE:
            colors = sns.color_palette("husl", len(detector_names))
        else:
            # 使用 matplotlib 的 tab20 颜色映射
            cmap = plt.cm.tab20
            colors = [cmap(i % 20) for i in range(len(detector_names))]
        
        x = np.arange(len(benchmark.ood_datasets))
        width = 0.8 / len(detector_names)
        
        for i, name in enumerate(detector_names):
            results = benchmark.get_results(name)
            if results and results.get(metric):
                metric_vals = [results[metric].get(d, 0) * 100 for d in benchmark.ood_datasets]
                plt.bar(x + i*width - width*(len(detector_names)-1)/2, metric_vals, 
                       width, label=name, color=colors[i], alpha=0.8)
        
        plt.xlabel('OOD 数据集', fontsize=12)
        plt.ylabel(metric_titles[metric], fontsize=12)
        plt.title(f'OOD 检测器 {metric_titles[metric]} 比较', fontsize=14, fontweight='bold')
        plt.xticks(x, benchmark.ood_datasets, rotation=45, ha='right', fontsize=10)
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def save_all_visualizations(benchmark: OODDetectionBenchmark, output_dir: str):
        """
        保存所有可视化图表
        
        Args:
            benchmark: 基准测试框架实例
            output_dir: 输出目录
        """
        import os
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 保存完整比较图
        fig = OODVisualizer.create_comparison_figure(benchmark)
        if fig:
            fig.savefig(os.path.join(output_dir, "ood_comparison_full.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"完整比较图已保存到: {os.path.join(output_dir, 'ood_comparison_full.png')}")
        
        # 2. 保存各指标单独图表
        metrics = ["auroc", "fpr_at_95_tpr", "detection_error"]
        for metric in metrics:
            plt.figure(figsize=(10, 6))
            OODVisualizer.plot_single_metric(benchmark, metric, figsize=(10, 6))
            plt.savefig(os.path.join(output_dir, f"ood_{metric}_comparison.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            print(f"{metric} 比较图已保存到: {os.path.join(output_dir, f'ood_{metric}_comparison.png')}")