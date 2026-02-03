# -*- coding: utf-8 -*-
"""
新OOD检测管道演示

展示如何使用重构后的OOD检测管道：
1. 在ID数据集上微调CLIP
2. 收集高斯统计
3. 构建多种分类器
4. 评估OOD性能
"""

import torch
import random
import numpy as np
import os
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset
from models.trainer import Trainer
from classifier.ood_pipeline import SimpleOODPipeline
from classifier.gaussian_feature_collector import GaussianFeatureCollector

def fix_random_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    print(f"Setting fixed seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Args:
    """简化参数类"""
    def __init__(self):
        self.root = "/home/raoxuan/projects/data/X-TAIL/"
        self.num_shots = 16
        self.batch_size = 32
        self.max_num_per_test_dataset = 1000
        self.seed = 42
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.iterations = 800
        self.lr = 1e-4
        self.weight_decay = 3e-5
        self.lora_rank = 4
        self.lora_type = "lora_nsp"
        self.nsp_eps = 0.05
        self.nsp_weight = 0.02
        self.weight_temp = 1.0
        self.weight_kind = "log1p"
        self.weight_p = 1.0
        self.reference_dataset = "flickr8k"
        self.reference_batch_size = 32
        self.num_workers = 4
        self.fd_weight = 1.0
        self.cd_weight = 1.0


def demo_simple_pipeline():
    """
    演示简单的OOD管道使用
    """
    print("\n" + "="*80)
    print("OOD检测管道演示")
    print("="*80)
    
    # 设置随机种子
    fix_random_seed(42)
    
    # 定义数据集
    ID_DATASETS = ["caltech101", "flowers", "oxford_pets"]
    OOD_DATASETS = ["dtd", "eurosat", "mnist"]
    
    print(f"ID数据集: {ID_DATASETS}")
    print(f"OOD数据集: {OOD_DATASETS}")
    
    # 创建参数
    args = Args()
    
    # 创建简化管道
    print("\n1. 创建简化OOD管道...")
    simple_pipeline = SimpleOODPipeline(
        model=None,  # 这里需要实际的模型，暂时用None
        id_datasets=ID_DATASETS,
        ood_datasets=OOD_DATASETS,
        args=args
    )
    
    print("管道创建完成")
    
    # 由于我们没有实际模型，这里展示如何使用各个组件
    print("\n2. 演示各个组件的使用...")
    
    # 演示高斯特征收集器
    print("\n2.1 高斯特征收集器演示:")
    print("- 提供collect_features()方法收集特征并计算高斯统计")
    print("- 支持批处理模式处理大数据集")
    print("- 返回标准化的GaussianStatistics字典")
    
    # 演示统一分类器构建器
    print("\n2.2 统一分类器构建器演示:")
    print("- 支持lda, qda, lowrank_qda, ncm, sgd等多种分类器")
    print("- 基于高斯统计直接构建分类器，避免重复特征收集")
    print("- 提供build()方法构建单个或多个分类器")
    
    # 演示OODPipeline
    print("\n2.3 OODPipeline演示:")
    print("- collect_gaussian_stats(): 收集高斯统计")
    print("- build_classifiers(): 构建分类器") 
    print("- evaluate_ood_performance(): 评估OOD性能")
    print("- get_results_dataframe(): 获取结果DataFrame")
    print("- print_summary_report(): 打印汇总报告")
    
    # 展示API使用示例
    print("\n3. API使用示例:")
    
    print("""
# 完整工作流程示例:
# 1. 初始化管道
pipeline = OODPipeline(model, device='cuda')

# 2. 收集高斯统计
stats = pipeline.collect_gaussian_stats(id_datasets, args)

# 3. 构建分类器
classifiers = pipeline.build_classifiers(['lda', 'qda', 'lowrank_qda'])

# 4. 评估OOD性能
results = pipeline.evaluate_ood_performance(ood_datasets, args)

# 5. 获取结果
df = pipeline.get_results_dataframe()
pipeline.print_summary_report()
    """)
    
    print("\n" + "="*80)
    print("演示完成")
    print("="*80)
    
    return simple_pipeline


def demo_feature_collector():
    """
    演示高斯特征收集器的使用
    """
    print("\n" + "="*80)
    print("高斯特征收集器演示")
    print("="*80)
    
    # 创建模拟模型（实际使用时需要真实模型）
    class MockModel:
        def __init__(self, feature_dim=512):
            self.feature_dim = feature_dim
            # 模拟模型参数
            self.vision_model = type('obj', (object,), {
                'get_params': lambda: []
            })()
        
        def get_image_features(self, images):
            # 返回随机特征用于演示
            batch_size = images.shape[0]
            return torch.randn(batch_size, self.feature_dim)
        
        def eval(self):
            pass
    
    # 创建模拟模型
    mock_model = MockModel(feature_dim=512)
    
    # 创建特征收集器
    collector = GaussianFeatureCollector(mock_model, device='cpu')
    
    # 演示API
    print("\n主要方法:")
    print("1. collect_features(id_datasets, args) - 收集特征并计算统计")
    print("2. collect_features_batch(datasets, args, batch_size) - 批处理版本")
    print("3. compute_gaussian_statistics(features, labels) - 直接计算统计")
    
    print("\n使用示例:")
    print("""
# 收集特征
stats = collector.collect_features(['caltech101', 'flowers'], args)

# 批量收集特征  
stats_batch = collector.collect_features_batch(['caltech101', 'flowers'], args, batch_size=128)

# 直接计算统计
features = torch.randn(100, 512)  # 100个样本，512维特征
labels = torch.randint(0, 10, (100,))  # 10个类别
stats_direct = collector.compute_gaussian_statistics(features, labels)
    """)
    
    print("\n" + "="*80)
    print("演示完成")
    print("="*80)
    
    return collector


def demo_classifier_builder():
    """
    演示统一分类器构建器的使用
    """
    print("\n" + "="*80)
    print("统一分类器构建器演示")
    print("="*80)
    
    # 从classifier_builder.py导入
    from classifier.classifier_builder import ClassifierBuilder
    
    # 创建构建器
    builder = ClassifierBuilder(device='cpu')
    
    # 创建模拟高斯统计
    stats = {}
    for i in range(10):  # 10个类别
        mean = torch.randn(512)
        cov = torch.eye(512) * 0.1 + torch.randn(512, 512) * 0.01
        cov = 0.5 * (cov + cov.T)  # 确保对称
        
        # 需要GaussianStatistics对象
        from classifier.gaussian_statistics import GaussianStatistics
        stats[i] = GaussianStatistics(mean, cov)
    
    print("\n支持的分类器类型:")
    print("- lda: 线性判别分析")
    print("- qda: 二次判别分析 (正则化)")
    print("- lowrank_qda: 低秩二次判别分析")
    print("- ncm: 最近类均值分类器")
    print("- sgd: 随机梯度下降分类器")
    
    print("\n主要方法:")
    print("1. build(classifier_type, stats) - 构建分类器")
    print("2. build_all(stats) - 构建所有分类器")
    
    print("\n使用示例:")
    print("""
# 构建单个分类器
lda_classifier = builder.build('lda', stats)

# 构建多个分类器
classifiers = builder.build(['lda', 'qda', 'lowrank_qda'], stats)

# 构建所有分类器
all_classifiers = builder.build_all(stats)
    """)
    
    print("\n" + "="*80)
    print("演示完成")
    print("="*80)
    
    return builder


def main():
    """
    主演示函数
    """
    print("新OOD检测管道系统演示")
    print("="*80)
    
    # 演示各个组件
    print("\n演示1: 高斯特征收集器")
    collector = demo_feature_collector()
    
    print("\n演示2: 统一分类器构建器")
    builder = demo_classifier_builder()
    
    print("\n演示3: 完整OOD管道")
    pipeline = demo_simple_pipeline()
    
    print("\n" + "="*80)
    print("所有演示完成")
    print("="*80)
    
    print("\n总结:")
    print("1. 新的管道系统提供了更简洁的API")
    print("2. 避免了重复特征收集，提高了效率")
    print("3. 支持多种分类器类型")
    print("4. 保持了与旧版本的兼容性")
    
    return {
        'collector': collector,
        'builder': builder,
        'pipeline': pipeline
    }


if __name__ == "__main__":
    main()
