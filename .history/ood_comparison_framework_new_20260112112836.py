# -*- coding: utf-8 -*-
"""
重构后的 OOD 检测器系统性比较框架 - 基于新管道架构

重构特点：
1. 避免重复特征收集：一次性收集特征并计算高斯统计
2. 基于高斯统计直接构建多种分类器：LDA, QDA, LowRank QDA, NCM, SGD
3. 统一的API接口：提供简洁易用的工作流
4. 保持与旧版本兼容：可以平滑迁移现有代码

使用示例：
    from ood_comparison_framework_new import OODBenchmark
    
    # 初始化基准测试框架
    benchmark = OODBenchmark(model, args, id_datasets, ood_datasets)
    
    # 收集高斯统计（一次性）
    benchmark.collect_gaussian_stats()
    
    # 构建多种分类器
    benchmark.build_classifiers(['lda', 'qda', 'lowrank_qda'])
    
    # 评估OOD性能
    benchmark.evaluate_ood_performance()
    
    # 可视化结果
    benchmark.visualize_results()
    
    # 获取DataFrame结果
    df = benchmark.get_results_dataframe()
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import pandas as pd
import logging
from typing import List, Dict, Optional, Tuple
import seaborn as sns

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class OODBenchmark:
    """
    基于新重构管道的 OOD 检测器系统性比较框架
    
    提供高效、简洁的API，避免重复特征收集，支持多种分类器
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
        
        # 导入新管道组件
        try:
            from classifier.ood_pipeline import OODPipeline
            self._pipeline = OODPipeline(model, device=args.device)
            logger.info("新管道架构已初始化")
        except ImportError as e:
            logger.error(f"无法导入新管道组件: {e}")
            raise
        
        # 存储结果
        self.results = {}
        self.classifiers = {}
        
    def collect_gaussian_stats(self, batch_mode: bool = False, batch_size: int = 256):
        """
        收集高斯统计（一次性特征收集）
        
        Args:
            batch_mode: 是否使用批处理模式
            batch_size: 批处理大小
        """
        logger.info(f"开始收集 {len(self.id_datasets)} 个ID数据集的高斯统计...")
        
        # 使用新管道收集高斯统计
        self._pipeline.collect_gaussian_stats(
            self.id_datasets, 
            self.args, 
            batch_mode=batch_mode,
            batch_size=batch_size
        )
        
        logger.info(f"高斯统计收集完成")
        
    def build_classifiers(self, classifier_types: List[str]):
        """
        基于高斯统计构建多种分类器
        
        Args:
            classifier_types: 分类器类型列表，支持 ['lda', 'qda', 'lowrank_qda', 'ncm', 'sgd']
        """
        logger.info(f"开始构建分类器: {classifier_types}")
        
        # 使用新管道构建分类器
        self.classifiers = self._pipeline.build_classifiers(classifier_types)
        
        logger.info(f"分类器构建完成: {list(self.classifiers.keys())}")
        
    def evaluate_ood_performance(self, classifier_names: Optional[List[str]] = None):
        """
        评估OOD性能
        
        Args:
            classifier_names: 要评估的分类器名称列表，None表示评估所有
        """
        if not self.classifiers:
            raise ValueError("请先构建分类器 (调用 build_classifiers)")
        
        if classifier_names is None:
            classifier_names = list(self.classifiers.keys())
        
        logger.info(f"开始评估 {len(classifier_names)} 个分类器在 {len(self.ood_datasets)} 个OOD数据集上的性能")
        
        # 使用新管道评估OOD性能
        self.results = self._pipeline.evaluate_ood_performance(
            self.ood_datasets, 
            self.args,
            classifier_names=classifier_names
        )
        
        logger.info("OOD性能评估完成")
        
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        将结果转换为pandas DataFrame
        
        Returns:
            包含所有评估结果的DataFrame
        """
        if not self.results:
            raise ValueError("请先评估OOD性能 (调用 evaluate_ood_performance)")
        
        return self._pipeline.get_results_dataframe()
    
    def visualize_results(self, save_path: Optional[str] = None):
        """
        可视化比较结果
        
        Args:
            save_path: 保存图像的路径，如果为 None 则显示图像
        """
        if not self.results:
            raise ValueError("请先评估OOD性能 (调用 evaluate_ood_performance)")
        
        # 创建可视化
        self._create_visualizations(save_path)
        
    def _create_visualizations(self, save_path: Optional[str] = None):
        """
        创建结果可视化
        """
        # 获取DataFrame结果
        df = self.get_results_dataframe()
        
        # 设置样式
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('OOD 检测器系统性比较 (重构版本)', fontsize=16, fontweight='bold')
        
        # 1. 各数据集 AUROC 条形图
        self._plot_dataset_auroc(axes[0, 0], df)
        
        # 2. 全局 AUROC 比较
        self._plot_global_auroc(axes[0, 1], df)
        
        # 3. FPR@95TPR 比较
        self._plot_fpr_comparison(axes[1, 0], df)
        
        # 4. ROC 曲线 (全局)
        self._plot_roc_curves(axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"可视化结果已保存到: {save_path}")
            plt.close(fig)
        else:
            plt.show()
    
    def _plot_dataset_auroc(self, ax, df):
        """
        绘制各数据集 AUROC 条形图
        """
        # 获取分类器列表
        classifiers = sorted(df['Classifier'].unique())
        
        # 获取数据集列表
        datasets = sorted([d for d in df['Dataset'].unique() if d != 'Global'])
        
        # 准备数据
        data = {}
        for cls in classifiers:
            data[cls] = []
            for ds in datasets:
                value = df[(df['Classifier'] == cls) & (df['Dataset'] == ds)]['AUROC'].values
                if len(value) > 0:
                    data[cls].append(value[0])
                else:
                    data[cls].append(0)
        
        # 绘制条形图
        x = np.arange(len(datasets))
        width = 0.8 / len(classifiers)
        
        for i, cls in enumerate(classifiers):
            ax.bar(x + i*width - width*(len(classifiers)-1)/2, 
                  data[cls], 
                  width, 
                  label=cls, 
                  alpha=0.8)
        
        ax.set_xlabel('OOD 数据集', fontsize=12)
        ax.set_ylabel('AUROC (%)', fontsize=12)
        ax.set_title('各数据集 AUROC 比较', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha='right', fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(50, 100)
    
    def _plot_global_auroc(self, ax, df):
        """
        绘制全局 AUROC 比较图
        """
        # 获取全局结果
        global_df = df[df['Dataset'] == 'Global']
        
        if global_df.empty:
            logger.warning("没有全局结果可供可视化")
            return
        
        classifiers = global_df['Classifier'].values
        auroc_values = global_df['AUROC'].values
        
        # 绘制条形图
        colors = sns.color_palette("husl", len(classifiers))
        bars = ax.bar(classifiers, auroc_values, color=colors, alpha=0.8)
        
        ax.set_ylabel('Global AUROC (%)', fontsize=12)
        ax.set_title('全局 AUROC 比较', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(50, 100)
        
        # 添加数值标签
        for bar, val in zip(bars, auroc_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{val:.1f}%', ha='center', va='bottom', 
                   fontsize=10, fontweight='bold')
    
    def _plot_fpr_comparison(self, ax, df):
        """
        绘制 FPR@95TPR 比较图
        """
        # 获取全局结果
        global_df = df[df['Dataset'] == 'Global']
        
        if global_df.empty:
            logger.warning("没有全局结果可供可视化")
            return
        
        classifiers = global_df['Classifier'].values
        fpr_values = global_df['FPR@95TPR'].values
        
        # 绘制条形图
        colors = sns.color_palette("husl", len(classifiers))
        bars = ax.bar(classifiers, fpr_values, color=colors, alpha=0.8)
        
        ax.set_ylabel('平均 FPR@95TPR (%)', fontsize=12)
        ax.set_title('FPR@95TPR 比较 (越低越好)', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, fpr_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{val:.1f}%', ha='center', va='bottom', 
                   fontsize=10, fontweight='bold')
    
    def _plot_roc_curves(self, ax):
        """
        绘制 ROC 曲线
        """
        # 这里需要实际的分数数据，暂时用空实现
        # 在实际使用中，可以从 self.results 中获取数据
        
        ax.plot([0, 1], [0, 1], 'k--', linestyle='--', alpha=0.5)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC 曲线 (全局)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        logger.info("注意: ROC曲线可视化需要实际的分数数据")
    
    def print_summary_report(self):
        """
        打印汇总报告
        """
        if not self.results:
            raise ValueError("请先评估OOD性能 (调用 evaluate_ood_performance)")
        
        print("\n" + "="*80)
        print("OOD 检测器详细性能报告 (重构版本)")
        print("="*80)
        
        df = self.get_results_dataframe()
        
        # 按分类器分组显示
        for name in sorted(df['Classifier'].unique()):
            print(f"\n{'='*40}")
            print(f"分类器: {name.upper()}")
            print(f"{'='*40}")
            
            classifier_df = df[df['Classifier'] == name]
            
            # 显示各数据集性能
            print("\n各数据集性能:")
            print("-" * 60)
            print(f"{'Dataset':<15} | {'AUROC':<10} | {'FPR@95TPR':<12} | {'Detection Error':<15}")
            print("-" * 60)
            
            for _, row in classifier_df.iterrows():
                if row['Dataset'] != 'Global':
                    print(f"{row['Dataset']:<15} | {row['AUROC']:>9.2f}% | {row['FPR@95TPR']:>11.2f}% | {row['Detection_Error']:>14.2f}%")
            
            # 显示全局性能
            global_row = classifier_df[classifier_df['Dataset'] == 'Global']
            if not global_row.empty:
                print("-" * 60)
                print(f"{'Global':<15} | {global_row.iloc[0]['AUROC']:>9.2f}% | {global_row.iloc[0]['FPR@95TPR']:>11.2f}% | {global_row.iloc[0]['Detection_Error']:>14.2f}%")
        
        print("\n" + "="*80)
        print("报告结束")
        print("="*80)
    
    def get_pipeline(self):
        """
        获取底层管道实例
        
        Returns:
            OODPipeline 实例
        """
        return self._pipeline
    
    def __str__(self):
        """
        返回框架的字符串表示
        """
        classifiers_info = f"分类器: {len(self.classifiers)} 个" if self.classifiers else "分类器: 未构建"
        results_info = f"结果: {len(self.results)} 个评估" if self.results else "结果: 未评估"
        
        return (f"OODBenchmark(ID数据集: {len(self.id_datasets)}, "
                f"OOD数据集: {len(self.ood_datasets)}, "
                f"{classifiers_info}, {results_info})")


# 便捷函数
def create_benchmark(model, args, id_datasets: List[str], ood_datasets: List[str]) -> OODBenchmark:
    """
    创建 OOD 基准测试框架的便捷函数
    
    Args:
        model: 特征提取模型
        args: 配置参数
        id_datasets: ID 数据集列表
        ood_datasets: OOD 数据集列表
        
    Returns:
        OODBenchmark 实例
    """
    return OODBenchmark(model, args, id_datasets, ood_datasets)


def run_full_evaluation(model, args, id_datasets: List[str], ood_datasets: List[str], 
                        classifier_types: List[str] = ['lda', 'qda', 'lowrank_qda']) -> pd.DataFrame:
    """
    运行完整评估的便捷函数
    
    Args:
        model: 特征提取模型
        args: 配置参数
        id_datasets: ID 数据集列表
        ood_datasets: OOD 数据集列表
        classifier_types: 分类器类型列表
        
    Returns:
        包含评估结果的 DataFrame
    """
    logger.info("开始完整 OOD 评估工作流...")
    
    # 创建基准测试框架
    benchmark = create_benchmark(model, args, id_datasets, ood_datasets)
    
    # 工作流
    benchmark.collect_gaussian_stats(batch_mode=True)
    benchmark.build_classifiers(classifier_types)
    benchmark.evaluate_ood_performance()
    
    # 打印报告
    benchmark.print_summary_report()
    
    # 返回结果
    return benchmark.get_results_dataframe()


# 导出主要类
__all__ = [
    'OODBenchmark',
    'create_benchmark',
    'run_full_evaluation'
]

if __name__ == "__main__":
    # 演示代码
    print("重构后的 OOD 检测器系统性比较框架")
    print("="*80)
    
    # 这里可以添加演示代码
    print("使用方法:")
    print("""
    from ood_comparison_framework_new import OODBenchmark
    
    # 初始化
    benchmark = OODBenchmark(model, args, id_datasets, ood_datasets)
    
    # 收集高斯统计
    benchmark.collect_gaussian_stats()
    
    # 构建分类器
    benchmark.build_classifiers(['lda', 'qda', 'lowrank_qda'])
    
    # 评估性能
    benchmark.evaluate_ood_performance()
    
    # 获取结果
    df = benchmark.get_results_dataframe()
    print(df.head())
    
    # 可视化
    benchmark.visualize_results()
    """)
