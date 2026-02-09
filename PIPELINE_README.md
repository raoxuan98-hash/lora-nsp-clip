# CLIP持续学习Pipeline - 重构版

本项目重构了CLIP持续学习实验代码，实现了模块化的Pipeline架构。

## 📁 项目结构

```
LADA/
├── configs/                    # 配置管理
│   ├── config.py              # 配置类定义
│   ├── __init__.py
│   └── example.yaml           # 示例配置文件
│
├── pipelines/                  # Pipeline核心模块
│   ├── base_pipeline.py       # 基础抽象类、TaskContext、ModelState、StatsCache
│   ├── task_iterator.py       # 任务序列迭代器
│   ├── orchestrator.py        # Pipeline编排器
│   ├── training_pipeline.py   # 训练Pipeline（LoRA-NSP + 知识蒸馏）
│   ├── inference_pipeline.py  # 推理Pipeline（统计量收集 + 分类器构建）
│   ├── evaluation_pipeline.py # 评估Pipeline（ID/OOD评估 + 持续学习指标）
│   └── __init__.py
│
├── data/                       # 数据管理（重构自utils_data.py）
│   ├── transforms.py          # 图像变换
│   ├── datasets.py            # 数据集定义
│   ├── loaders.py             # 数据加载器
│   ├── reference_data.py      # 参考数据集处理
│   └── __init__.py
│
├── experiments/                # 实验脚本
│   ├── run_experiment.py      # 主实验脚本
│   ├── run_mode1.py           # 模式1测试
│   ├── test_complete_pipeline.py  # 完整流程测试
│   ├── test_training_pipeline.py  # 训练Pipeline测试
│   └── test_full_pipeline.py  # 全流程测试
│
└── plans/                      # 设计文档
    ├── complete_build_plan.md
    ├── pipeline_design_refined.md
    └── refactoring_plan.md
```

## 🚀 快速开始

### 1. 模式1：单任务联合训练

```bash
python experiments/run_experiment.py \
    --mode mode1 \
    --id_datasets caltech101 flowers oxford_pets stanford_cars food101 \
    --ood_datasets dtd eurosat mnist sun397 \
    --num_iterations 800 \
    --batch_size 32 \
    --lora_rank 4 \
    --enable_distillation \
    --output_dir ./outputs/mode1
```

### 2. 模式2：多任务增量学习

```bash
python experiments/run_experiment.py \
    --mode mode2 \
    --id_datasets aircraft caltech101 dtd eurosat flowers \
    --ood_datasets mnist sun397 \
    --num_iterations 800 \
    --batch_size 32 \
    --lora_rank 4 \
    --output_dir ./outputs/mode2
```

### 3. 使用配置文件

```bash
# 编辑配置文件
cp configs/example.yaml configs/my_experiment.yaml
vim configs/my_experiment.yaml

# 运行实验
python experiments/run_experiment.py --mode mode2 --config configs/my_experiment.yaml
```

## 🧪 运行测试

### 完整流程测试
```bash
python experiments/test_complete_pipeline.py
```

### 训练Pipeline测试
```bash
python experiments/test_training_pipeline.py
```

### 基础流程测试
```bash
python experiments/run_mode1.py
```

## 📊 核心功能

### 1. 配置管理
- 支持YAML配置文件
- 命令行参数覆盖
- 两种增量学习模式统一配置

### 2. 训练Pipeline
- **模型初始化**: Pipeline内部自动初始化CLIP模型（含LoRA）
- **LoRA-NSP**: 支持零空间参数化低秩适应
- **知识蒸馏**: 支持特征蒸馏（FD）和跨模态蒸馏（CD）
- **参考数据**: 自动准备Flickr8k参考数据集

### 3. 推理Pipeline
- **统计量收集**: 提取每个类别的均值和协方差
- **增量缓存**: StatsCache累积所有已见类别的统计量
- **分类器构建**:
  - 零样本分类器（Zero-shot）
  - LR-RGDA分类器
  - 集成分类器（Ensemble）
  - OOD检测器
  - 自适应路由分类器（Adaptive）

### 4. 评估Pipeline
- **ID/OOD评估**: 分别评估分布内和分布外数据
- **持续学习指标**:
  - 平均准确率 (Average Accuracy)
  - 遗忘率 (Forgetting Rate)
  - 反向迁移 (Backward Transfer)
  - 前向迁移 (Forward Transfer)

## 🔧 配置参数说明

### 训练参数
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `num_iterations` | 每任务训练迭代次数 | 800 |
| `batch_size` | 批次大小 | 32 |
| `learning_rate` | 学习率 | 1e-4 |
| `num_shots` | Few-shot样本数 | 16 |
| `lora_rank` | LoRA秩 | 4 |
| `lora_type` | LoRA类型 | lora_nsp |

### 蒸馏参数
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `enable_distillation` | 启用知识蒸馏 | False |
| `fd_weight` | 特征蒸馏权重 | 1.0 |
| `cd_weight` | 跨模态蒸馏权重 | 1.0 |
| `reference_dataset` | 参考数据集 | flickr8k |

### 推理参数
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `ensemble_alpha` | 集成分类器权重 | 0.5 |
| `ood_threshold` | OOD检测阈值 | 0.5 |
| `lr_rgda.rank` | LR-RGDA低秩 | 10 |

## 📝 示例配置文件

```yaml
name: "clip_continual_learning"
output_dir: "./outputs"
seed: 42
device: "cuda"

dataset_sequence:
  - ["aircraft"]
  - ["caltech101"]
  - ["dtd"]

id_datasets:
  - "aircraft"
  - "caltech101"
  - "dtd"

ood_datasets:
  - "eurosat"
  - "mnist"

training:
  num_iterations: 800
  learning_rate: 1e-4
  batch_size: 32
  
  lora:
    rank: 4
    type: "lora_nsp"
  
  distillation:
    enabled: true
    fd_weight: 1.0
    cd_weight: 1.0
    reference_dataset_root: "/data1/open_datasets/flickr8k/"

inference:
  ensemble:
    alpha: 0.5
  ood_detection:
    threshold: 0.5
  lr_rgda:
    rank: 10
```

## 🔬 核心设计

### 1. 两种增量学习模式统一
- **模式1**（单任务联合训练）: `dataset_sequence = [["a", "b", "c"]]`
- **模式2**（多任务增量学习）: `dataset_sequence = [["a"], ["b"], ["c"]]`

### 2. 增量统计量缓存
- 每任务学习后只提取当前任务的类别统计量
- 缓存追加到StatsCache，无需访问历史数据
- 支持从缓存动态构建LR-RGDA分类器

### 3. Pipeline编排
```python
Orchestrator.run()
├── for task_context in TaskSequenceIterator:
│   ├── TrainingPipeline.run()     # 训练
│   ├── InferencePipeline.run()    # 构建分类器
│   ├── EvaluationPipeline.run()   # 评估
│   └── Save Checkpoint            # 保存检查点
└── Aggregate Results
```

## 📈 输出结果

实验结果保存在 `output_dir` 目录下：
```
outputs/
└── mode2/
    ├── checkpoints/
    │   ├── task0_model.pth
    │   ├── task0_stats_cache.pkl
    │   ├── task0_results.json
    │   ├── task1_model.pth
    │   └── ...
    └── results_summary.json
```

## 🐛 调试技巧

### 使用简化版Pipeline
```python
from pipelines import SimpleTrainingPipeline, SimpleInferencePipeline

# 用于快速验证流程，不进行实际训练
pipeline = SimpleTrainingPipeline(config)
```

### 检查配置
```python
from configs import ExperimentConfig

config = ExperimentConfig.from_yaml("config.yaml")
print(config.to_dict())  # 查看完整配置
```

## 📚 相关文档

- `plans/complete_build_plan.md` - 完整构建计划
- `plans/pipeline_design_refined.md` - Pipeline设计细化
- `plans/refactoring_plan.md` - 代码重构计划

## 🎯 后续工作

1. **单元测试**: 为各模块添加完整单元测试
2. **性能优化**: 优化大数据集下的内存使用
3. **可视化**: 添加训练曲线和指标可视化
4. **文档**: 完善API文档和使用教程
