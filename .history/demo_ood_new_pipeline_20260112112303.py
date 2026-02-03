# -*- coding: utf-8 -*-
"""
使用新OOD检测管道的完整演示

演示重构后的OOD检测管道的完整工作流程：
1. 微调CLIP模型（模拟）
2. 收集高斯统计
3. 构建多种分类器
4. 评估OOD性能
5. 展示结果
"""

import torch
import numpy as np
import random
import os
import sys
from pathlib import Path
import logging

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fix_random_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    logger.info(f"Setting fixed seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MockCLIPModel:
    """
    模拟CLIP模型，用于演示
    实际使用时需要替换为真实的微调后CLIP模型
    """
    def __init__(self, feature_dim=512):
        self.feature_dim = feature_dim
        self.device = 'cpu'
        
    def to(self, device):
        self.device = device
        return self
        
    def eval(self):
        pass
        
    def get_image_features(self, images):
        """
        模拟图像特征提取
        在实际使用中，这里应该调用真实的CLIP视觉编码器
        """
        batch_size = images.shape[0]
        # 生成模拟特征
        features = torch.randn(batch_size, self.feature_dim)
        return features


class Args:
    """模拟参数类"""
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


def create_mock_gaussian_stats(num_classes=10, feature_dim=512):
    """
    创建模拟的高斯统计用于演示
    
    Args:
        num_classes: 类别数量
        feature_dim: 特征维度
        
    Returns:
        高斯统计字典
    """
    from classifier.gaussian_statistics import GaussianStatistics
    
    stats = {}
    for i in range(num_classes):
        # 生成随机均值
        mean = torch.randn(feature_dim)
        
        # 生成正定协方差矩阵
        # 创建一个随机矩阵
        A = torch.randn(feature_dim, 50)
        # 计算协方差矩阵 A * A^T 并添加正则化
        cov = A @ A.T + torch.eye(feature_dim) * 0.1
        
        # 确保对称
        cov = 0.5 * (cov + cov.T)
        
        # 创建高斯统计
        stats[i] = GaussianStatistics(mean, cov, reg=1e-4, cholesky=False)
        
    logger.info(f"创建了 {num_classes} 个类别的模拟高斯统计")
    return stats


def demo_complete_pipeline():
    """
    演示完整的OOD检测管道
    """
    print("\n" + "="*80)
    print("完整OOD检测管道演示")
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
    
    # 步骤1: 创建模拟模型
    print("\n步骤1: 创建模拟CLIP模型")
    model = MockCLIPModel(feature_dim=512)
    model.to(args.device)
    print("模型创建完成")
    
    # 步骤2: 导入新管道组件
    print("\n步骤2: 导入新管道组件")
    from classifier.gaussian_feature_collector import GaussianFeatureCollector
    from classifier.unified_classifier_builder import UnifiedClassifierBuilder
    from classifier.ood_pipeline import OODPipeline
    
    # 步骤3: 创建高斯特征收集器
    print("\n步骤3: 创建高斯特征收集器")
    feature_collector = GaussianFeatureCollector(model, args.device)
    print("特征收集器创建完成")
    
    # 步骤4: 收集高斯统计（在实际使用中）
    print("\n步骤4: 收集高斯统计")
    print("注意: 由于没有真实数据集，这里使用模拟统计")
    stats = create_mock_gaussian_stats(num_classes=15, feature_dim=512)
    print(f"高斯统计收集完成，共 {len(stats)} 个类别")
    
    # 步骤5: 创建统一分类器构建器
    print("\n步骤5: 创建统一分类器构建器")
    classifier_builder = UnifiedClassifierBuilder(
        device=args.device,
        lda_reg_alpha=0.1,
        qda_reg_alpha1=0.20,
        qda_reg_alpha2=2.00,
        qda_reg_alpha3=0.40,
        rank=64
    )
    print("分类器构建器创建完成")
    
    # 步骤6: 构建分类器
    print("\n步骤6: 构建分类器")
    print("构建 LDA 分类器...")
    lda_classifier = classifier_builder.build("lda", stats)
    print("LDA 分类器构建完成")
    
    print("构建 QDA 分类器...")
    qda_classifier = classifier_builder.build("qda", stats)
    print("QDA 分类器构建完成")
    
    print("构建 LowRank QDA 分类器...")
    lowrank_classifier = classifier_builder.build("lowrank_qda", stats)
    print("LowRank QDA 分类器构建完成")
    
    # 步骤7: 创建OODPipeline
    print("\n步骤7: 创建OODPipeline")
    pipeline = OODPipeline(model, device=args.device)
    pipeline.gaussian_stats = stats  # 设置模拟的统计
    pipeline.classifiers = {
        "lda": lda_classifier,
        "qda": qda_classifier,
        "lowrank_qda": lowrank_classifier
    }
    print("OODPipeline 创建完成")
    
    # 步骤8: 演示API使用
    print("\n步骤8: 演示主要API方法")
    
    # 演示 build_all_classifiers
    print("\n8.1 构建所有支持类型的分类器:")
    all_classifiers = pipeline.build_all_classifiers()
    print(f"构建的分类器类型: {list(all_classifiers.keys())}")
    
    # 演示 get_classifier
    print("\n8.2 获取指定分类器:")
    lda = pipeline.get_classifier("lda")
    print(f"获取到 LDA 分类器: {lda is not None}")
    
    # 演示 get_all_classifier_names
    print("\n8.3 获取所有分类器名称:")
    names = pipeline.get_all_classifier_names()
    print(f"分类器名称: {names}")
    
    # 演示 clear_results
    print("\n8.4 清除结果:")
    pipeline.clear_results()
    print("结果已清除")
    
    # 步骤9: 展示完整的集成使用示例
    print("\n" + "="*80)
    print("新管道系统的优势总结")
    print("="*80)
    
    print("\n1. 避免重复特征收集:")
    print("""
# 旧方式 - 每个分类器都需要重新收集特征
lda_detector = LDAClassifierBuilder().build(stats_dict)
qda_detector = QDAClassifierBuilder().build(stats_dict)  
# 这里 stats_dict 需要重新收集特征

# 新方式 - 一次性收集特征，多次使用
feature_collector = GaussianFeatureCollector(model)
stats = feature_collector.collect_features(id_datasets, args)

# 基于相同的统计构建多个分类器
lda_classifier = UnifiedClassifierBuilder().build('lda', stats)
qda_classifier = UnifiedClassifierBuilder().build('qda', stats)
    """)
    
    print("\n2. 统一的API接口:")
    print("""
# 统一的构建接口
classifiers = builder.build(['lda', 'qda', 'lowrank_qda'], stats)

# 完整的管道工作流
pipeline = OODPipeline(model)
pipeline.collect_gaussian_stats(id_datasets, args)
classifiers = pipeline.build_classifiers(['lda', 'qda'])
results = pipeline.evaluate_ood_performance(ood_datasets, args)
df = pipeline.get_results_dataframe()
pipeline.print_summary_report()
    """)
    
    print("\n3. 模块化设计:")
    print("""
# 可以单独使用各个组件
# 1) 仅特征收集
collector = GaussianFeatureCollector(model)
stats = collector.collect_features(id_datasets, args)

# 2) 仅分类器构建
builder = UnifiedClassifierBuilder()
classifier = builder.build('lda', stats)

# 3) 完整管道
pipeline = OODPipeline(model)
# 完整工作流...
    """)
    
    print("\n" + "="*80)
    print("演示完成")
    print("="*80)
    
    return pipeline


def show_usage_examples():
    """
    展示实际使用示例
    """
    print("\n" + "="*80)
    print("实际使用示例")
    print("="*80)
    
    print("\n示例1: 快速构建和评估")
    print("""
# 快速构建和评估 OOD 检测器
from classifier.ood_pipeline import SimpleOODPipeline

# 定义数据集
id_datasets = ["caltech101", "flowers", "oxford_pets"]
ood_datasets = ["dtd", "eurosat", "mnist"]

# 创建简化管道
pipeline = SimpleOODPipeline(model, id_datasets, ood_datasets, args)

# 运行完整评估
results_df = pipeline.run_full_evaluation(['lda', 'qda', 'lowrank_qda'])

# 查看结果
print(results_df.head())
    """)
    
    print("\n示例2: 自定义配置")
    print("""
# 自定义配置管道
from classifier.ood_pipeline import OODPipeline

# 创建自定义管道
pipeline = OODPipeline(
    model,
    device='cuda',
    lda_reg_alpha=0.2,
    qda_reg_alpha1=0.3,
    qda_reg_alpha2=1.5,
    qda_reg_alpha3=0.5,
    rank=128
)

# 自定义工作流程
# 1. 收集统计
stats = pipeline.collect_gaussian_stats(id_datasets, args, batch_mode=True)

# 2. 仅构建需要的分类器
classifiers = pipeline.build_classifiers(['lda', 'lowrank_qda'])

# 3. 评估特定 OOD 数据集
ood_subset = ["dtd", "eurosat"]
results = pipeline.evaluate_ood_performance(ood_subset, args)

# 4. 获取详细结果
detailed_df = pipeline.get_results_dataframe()
    """)
    
    print("\n示例3: 与其他工具集成")
    print("""
# 与其他机器学习工具集成
import pandas as pd
import matplotlib.pyplot as plt
from classifier.ood_pipeline import OODPipeline

# 创建管道
pipeline = OODPipeline(model)

# 运行评估
pipeline.collect_gaussian_stats(id_datasets, args)
pipeline.build_classifiers(['lda', 'qda', 'lowrank_qda'])
pipeline.evaluate_ood_performance(ood_datasets, args)

# 获取结果并可视化
df = pipeline.get_results_dataframe()

# 使用 pandas 分析
summary = df.groupby('Classifier').agg({
    'AUROC': ['mean', 'std', 'min', 'max'],
    'FPR@95TPR': ['mean', 'std'],
    'Detection_Error': ['mean', 'std']
})

print(summary)

# 使用 matplotlib 可视化
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, metric in enumerate(['AUROC', 'FPR@95TPR', 'Detection_Error']):
    metric_df = df.pivot_table(index='Dataset', columns='Classifier', values=metric)
    metric_df.plot(kind='bar', ax=axes[i], title=metric)
    
plt.tight_layout()
plt.show()
    """)
    
    print("\n" + "="*80)
    print("示例展示完成")
    print("="*80)


def main():
    """
    主函数
    """
    print("重构后的 OOD 检测管道系统演示")
    print("="*80)
    
    # 设置随机种子
    fix_random_seed(42)
    
    # 演示完整管道
    print("\n第一部分: 完整管道演示")
    pipeline = demo_complete_pipeline()
    
    # 展示使用示例
    print("\n第二部分: 实际使用示例")
    show_usage_examples()
    
    # 总结
    print("\n" + "="*80)
    print("总结: 新管道的核心优势")
    print("="*80)
    
    print("\n1. 效率提升:")
    print("   - 一次性特征收集，避免重复计算")
    print("   - 高斯统计复用，加速分类器构建")
    print("   - 批处理支持，处理大数据集")
    
    print("\n2. 代码简洁:")
    print("   - 统一的 API 接口")
    print("   - 模块化设计")
    print("   - 易于扩展和维护")
    
    print("\n3. 功能丰富:")
    print("   - 支持多种分类器类型")
    print("   - 提供完整评估指标")
    print("   - 结果可视化支持")
    
    print("\n4. 兼容性好:")
    print("   - 保持与旧版本 API 兼容")
    print("   - 易于迁移现有代码")
    print("   - 提供简化接口快速上手")
    
    print("\n" + "="*80)
    print("演示全部完成")
    print("="*80)
    
    return pipeline


if __name__ == "__main__":
    main()
