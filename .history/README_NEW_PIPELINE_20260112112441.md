# 重构后的 OOD 检测管道系统

## 概述

我们重构了 OOD 检测管道，使其更加简洁、高效和易于使用。新系统的主要改进包括：

1. **避免重复特征收集**：一次性收集特征并计算高斯统计，然后基于相同的统计构建多个分类器
2. **统一的API接口**：提供统一的分类器构建器和完整的OOD检测管道
3. **模块化设计**：各个组件可以单独使用，也可以组合成完整的工作流
4. **向后兼容**：保持与旧版本API的兼容性，便于迁移

## 主要组件

### 1. 高斯特征收集器 (GaussianFeatureCollector)

负责从ID数据集中收集视觉特征并计算每个类别的高斯统计。

```python
from classifier.gaussian_feature_collector import GaussianFeatureCollector

# 初始化
feature_collector = GaussianFeatureCollector(model, device='cuda')

# 收集高斯统计
stats = feature_collector.collect_features(id_datasets, args)

# 批量模式（适用于大数据集）
stats_batch = feature_collector.collect_features_batch(id_datasets, args, batch_size=256)
```

### 2. 统一分类器构建器 (UnifiedClassifierBuilder)

基于高斯统计直接构建多种分类器，支持以下类型：
- `lda`: 线性判别分析
- `qda`: 二次判别分析（正则化）
- `lowrank_qda`: 低秩二次判别分析
- `ncm`: 最近类均值分类器
- `sgd`: 随机梯度下降分类器

```python
from classifier.unified_classifier_builder import UnifiedClassifierBuilder

# 初始化
builder = UnifiedClassifierBuilder(
    device='cuda',
    lda_reg_alpha=0.1,
    qda_reg_alpha1=0.20,
    qda_reg_alpha2=2.00,
    qda_reg_alpha3=0.40,
    rank=64
)

# 构建单个分类器
lda_classifier = builder.build('lda', stats)

# 构建多个分类器
classifiers = builder.build(['lda', 'qda', 'lowrank_qda'], stats)

# 构建所有分类器
all_classifiers = builder.build_all(stats)
```

### 3. OOD检测管道 (OODPipeline)

提供从特征收集到性能评估的完整工作流。

```python
from classifier.ood_pipeline import OODPipeline

# 初始化
pipeline = OODPipeline(model, device='cuda')

# 完整工作流
# 1. 收集高斯统计
pipeline.collect_gaussian_stats(id_datasets, args)

# 2. 构建分类器
classifiers = pipeline.build_classifiers(['lda', 'qda'])

# 3. 评估OOD性能
results = pipeline.evaluate_ood_performance(ood_datasets, args)

# 4. 获取结果
df = pipeline.get_results_dataframe()
pipeline.print_summary_report()
```

### 4. 简化管道 (SimpleOODPipeline)

提供更简单的API用于快速评估。

```python
from classifier.ood_pipeline import SimpleOODPipeline

# 初始化
simple_pipeline = SimpleOODPipeline(
    model=model,
    id_datasets=["caltech101", "flowers", "oxford_pets"],
    ood_datasets=["dtd", "eurosat", "mnist"],
    args=args
)

# 运行完整评估
results_df = simple_pipeline.run_full_evaluation(['lda', 'qda', 'lowrank_qda'])
```

## 完整工作流程示例

### 方案1：使用完整管道

```python
from classifier.ood_pipeline import OODPipeline

# 1. 初始化
pipeline = OODPipeline(model, device='cuda')

# 2. 收集高斯统计（一次性）
stats = pipeline.collect_gaussian_stats(
    id_datasets=["caltech101", "flowers", "oxford_pets"],
    args=args,
    batch_mode=True  # 批处理模式，适用于大数据集
)

# 3. 基于相同的统计构建多种分类器
classifiers = pipeline.build_classifiers(['lda', 'qda', 'lowrank_qda', 'ncm'])

# 4. 评估OOD性能
results = pipeline.evaluate_ood_performance(
    ood_datasets=["dtd", "eurosat", "mnist"],
    args=args
)

# 5. 分析结果
df = pipeline.get_results_dataframe()
print(df.head())

# 6. 打印汇总报告
pipeline.print_summary_report()
```

### 方案2：使用简化管道

```python
from classifier.ood_pipeline import SimpleOODPipeline

# 初始化时指定所有参数
pipeline = SimpleOODPipeline(
    model=model,
    id_datasets=["caltech101", "flowers", "oxford_pets"],
    ood_datasets=["dtd", "eurosat", "mnist"],
    args=args
)

# 一键运行完整评估
results_df = pipeline.run_full_evaluation(
    classifier_types=['lda', 'qda', 'lowrank_qda']
)

# 查看结果
print(results_df)
```

### 方案3：手动组合各个组件

```python
from classifier.gaussian_feature_collector import GaussianFeatureCollector
from classifier.unified_classifier_builder import UnifiedClassifierBuilder

# 1. 特征收集
feature_collector = GaussianFeatureCollector(model)
stats = feature_collector.collect_features(id_datasets, args)

# 2. 构建分类器
builder = UnifiedClassifierBuilder()
lda_classifier = builder.build('lda', stats)
qda_classifier = builder.build('qda', stats)

# 3. 使用分类器进行预测
# ...（根据具体需求使用分类器）
```

## 与旧版本的对比

### 旧版本的问题

```python
# 每个分类器都需要重新收集特征
lda_detector = LDAClassifierBuilder().build(stats_dict)  # 需要特征收集
qda_detector = QDAClassifierBuilder().build(stats_dict)  # 再次需要特征收集
```

### 新版本的优势

```python
# 一次性收集特征，多次使用
feature_collector = GaussianFeatureCollector(model)
stats = feature_collector.collect_features(id_datasets, args)  # 一次性收集

# 基于相同的统计构建多个分类器
lda_classifier = builder.build('lda', stats)  # 复用统计
qda_classifier = builder.build('qda', stats)  # 复用统计
```

## 性能优化

### 批处理模式

对于大数据集，可以使用批处理模式来减少内存使用：

```python
# 使用批处理模式收集特征
stats = pipeline.collect_gaussian_stats(
    id_datasets,
    args,
    batch_mode=True,
    batch_size=128  # 根据GPU内存调整
)
```

### 内存优化

新系统通过以下方式优化内存使用：
1. 避免重复的特征存储
2. 使用高效的统计计算
3. 支持分批处理大型数据集

## 演示文件

我们提供了多个演示文件来展示新系统的使用：

1. `demo_new_pipeline.py`: 展示新管道的基本使用
2. `demo_ood_new_pipeline.py`: 展示完整的OOD检测工作流
3. `demo_feature_collector.py`: 展示高斯特征收集器的使用
4. `demo_classifier_builder.py`: 展示统一分类器构建器的使用

## 迁移指南

### 从旧版本迁移到新版本

#### 步骤1：更新导入语句

```python
# 旧版本
from classifier.classifier_builder import ClassifierReconstructor

# 新版本（保持兼容）
from classifier.classifier_builder import ClassifierReconstructor
# 或使用新的构建器
from classifier.unified_classifier_builder import UnifiedClassifierBuilder
```

#### 步骤2：重构特征收集逻辑

```python
# 旧版本：在每个分类器中重复收集特征
# 新版本：一次性收集特征，然后复用
feature_collector = GaussianFeatureCollector(model)
stats = feature_collector.collect_features(id_datasets, args)

# 基于相同的统计构建多个分类器
builder = UnifiedClassifierBuilder()
lda_classifier = builder.build('lda', stats)
qda_classifier = builder.build('qda', stats)
```

#### 步骤3：使用新的管道API

```python
# 旧版本：手动管理各个组件
# 新版本：使用管道统一管理
pipeline = OODPipeline(model)
pipeline.collect_gaussian_stats(id_datasets, args)
pipeline.build_classifiers(['lda', 'qda'])
results = pipeline.evaluate_ood_performance(ood_datasets, args)
```

## 注意事项

1. **模型要求**：需要微调后的CLIP模型，包含`get_image_features()`方法
2. **数据集格式**：需要符合`get_xtail_trainloader()`的输入格式
3. **内存管理**：对于大型数据集，建议使用批处理模式
4. **性能监控**：系统内置了性能监控和日志记录

## 总结

新的OOD检测管道系统提供了：
- **更高的效率**：避免重复特征收集
- **更好的代码组织**：模块化设计，易于维护
- **更丰富的功能**：支持多种分类器和评估指标
- **更好的兼容性**：保持与旧版本API兼容

通过使用新系统，您可以更高效地进行OOD检测研究，同时保持代码的简洁和可维护性。
