# 完整OOD检测Pipeline使用指南

本文档详细说明了如何运行完整的OOD（Out-of-Distribution）检测pipeline，包括模型微调和OOD评估两个阶段。

## 目录
1. [概述](#概述)
2. [环境准备](#环境准备)
3. [数据集配置](#数据集配置)
4. [模型微调阶段](#模型微调阶段)
5. [OOD评估阶段](#ood评估阶段)
6. [修复的问题](#修复的问题)
7. [常见问题](#常见问题)

## 概述

完整的OOD检测pipeline包含两个主要阶段：

1. **模型微调阶段**：使用LADA方法对CLIP模型进行少样本微调
2. **OOD评估阶段**：使用新管道系统评估模型的OOD检测性能

新管道系统已经修复了CLIP视觉编码器特征提取逻辑的问题，确保OOD检测时正确使用CLIP视觉特征。

## 环境准备

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 数据集准备
确保数据集已下载并放置在正确路径：
- 默认路径：`/home/raoxuan/projects/data/X-TAIL/`
- 支持的数据集：aircraft, caltech101, dtd, eurosat, flowers, food101, mnist, oxford_pets, stanford_cars, sun397

## 数据集配置

项目使用YAML配置文件管理数据集序列：

1. **ID数据集**：用于模型微调和高斯统计收集
2. **OOD数据集**：用于评估模型的OOD检测性能

配置文件位置：`configs/data/`

## 模型微调阶段

### 方法1：使用脚本文件（推荐）
```bash
# 16-shot微调
./scripts/run_TAIL_16shot.sh

# Zero-shot评估
./scripts/run_TAIL_zeroshot.sh
```

### 方法2：直接运行主程序
```bash
python main_lada.py --data TAIL --model clip_vit_b16 \
    num_shots 16 dataset caltech101 num_epochs 40 \
    output_dir my_output
```

### 参数说明
- `--data`：数据集配置（TAIL, TAIL_order2等）
- `--model`：模型配置（clip_vit_b16, zs_clip_vit_b16等）
- `num_shots`：少样本学习的shot数量
- `dataset`：当前训练的数据集名称
- `num_epochs`：训练轮数
- `output_dir`：输出目录

## OOD评估阶段

### 方法1：使用新管道系统（推荐）
```python
from ood_comparison_framework_new import OODBenchmark
import torch

# 定义数据集
id_datasets = ["caltech101", "flowers", "oxford_pets"]
ood_datasets = ["dtd", "eurosat", "mnist"]

# 准备参数
class Args:
    def __init__(self):
        self.root = "/home/raoxuan/projects/data/X-TAIL/"
        self.num_shots = 16
        self.batch_size = 32
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

args_config = Args()

# 加载微调后的模型
# model = load_your_finetuned_clip_model()

# 创建基准测试框架
benchmark = OODBenchmark(model, args_config, id_datasets, ood_datasets)

# 完整工作流
benchmark.collect_gaussian_stats(batch_mode=True, batch_size=256)
benchmark.build_classifiers(['lda', 'qda', 'lowrank_qda'])
benchmark.evaluate_ood_performance()
df = benchmark.get_results_dataframe()

# 查看结果
print(df.head())
benchmark.print_summary_report()
```

### 方法2：使用演示脚本
```bash
python demo_ood_new_pipeline.py
```

### 方法3：使用集成的启动器
```bash
python run_full_ood_pipeline.py \
    --id_datasets caltech101 flowers oxford_pets \
    --ood_datasets dtd eurosat mnist \
    --classifier_types lda qda lowrank_qda \
    --output_dir my_ood_results
```

## 修复的问题

### 原始问题
在新管道系统中，`SimpleOODDetector.predict_score()` 方法存在关键缺陷：

```python
if hasattr(self.classifier, 'encode_image'):
    features = self.classifier.encode_image(images)  # 期望但不存在
else:
    features = images  # ❌ 错误：直接传入图像而非特征
```

### 问题分析
1. 分类器没有 `encode_image` 方法
2. 代码错误地将原始图像当作特征输入
3. 分类器期望输入的是特征向量，而不是原始图像

### 修复内容
已修复以下文件：

1. **`classifier/unified_classifier_builder.py`**：
   - `SimpleOODDetector.__init__()`：添加 `model` 参数
   - `SimpleOODDetector.predict_score()`：使用 `model.get_image_features()` 提取特征

2. **`classifier/ood_pipeline.py`**：
   - 更新相关调用以传递正确的模型参数

### 修复效果
1. **特征提取一致性**：OOD检测时与训练阶段使用相同的特征提取逻辑
2. **性能保证**：避免重复特征收集，提高效率
3. **代码简洁**：统一了特征提取接口

## 核心组件

### 1. 高斯特征收集器（GaussianFeatureCollector）
```python
from classifier.gaussian_feature_collector import GaussianFeatureCollector

collector = GaussianFeatureCollector(model, device='cuda')
stats = collector.collect_features(id_datasets, args)
```

### 2. 统一分类器构建器（UnifiedClassifierBuilder）
```python
from classifier.unified_classifier_builder import UnifiedClassifierBuilder

builder = UnifiedClassifierBuilder(device='cuda')
classifiers = builder.build(['lda', 'qda', 'lowrank_qda'], stats)
```

### 3. OOD管道（OODPipeline）
```python
from classifier.ood_pipeline import OODPipeline

pipeline = OODPipeline(model, device='cuda')
# 完整工作流
pipeline.collect_gaussian_stats(id_datasets, args)
pipeline.build_classifiers(['lda', 'qda'])
results = pipeline.evaluate_ood_performance(ood_datasets, args)
```

### 4. 简化OOD检测器（SimpleOODDetector） - 已修复
```python
from classifier.unified_classifier_builder import SimpleOODDetector

# 需要传入模型参数
detector = SimpleOODDetector(classifier, model, device='cuda')
scores = detector.predict_score(data_loader)
```

## 常见问题

### Q1：如何跳过模型微调阶段？
A：使用预训练模型或设置 `--skip_training` 参数。

### Q2：如何只运行OOD评估？
A：使用以下命令：
```bash
python run_full_ood_pipeline.py --skip_training --use_pretrained /path/to/model
```

### Q3：特征提取失败怎么办？
A：确保：
1. 已正确加载微调后的CLIP模型
2. 模型有 `get_image_features()` 方法
3. 图像输入格式正确（[B, C, H, W]）

### Q4：如何添加新的分类器类型？
