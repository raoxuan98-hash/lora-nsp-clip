# CLIP持续学习项目完整构建计划

## 项目概述

本计划旨在构建一个完整的CLIP持续学习Pipeline，整合训练端（LoRA-NSP微调、知识蒸馏）与推理端（集成分类器、自适应路由）的核心功能。

---

## 一、需求分析与设计目标

### 1.1 核心需求

**训练端需求：**
- 支持LoRA-NSP（零空间参数化低秩适应）微调
- 支持跨模态蒸馏与模态内特征蒸馏
- 支持增量学习模式1（单任务联合训练）和模式2（多任务增量学习）

**推理端需求：**
- 构建LR-RGDA（低秩分解正则高斯判别分析）分类器
- 构建零样本分类器
- 实现集成分类器（动态权重α）
- 实现OOD检测器
- 实现自适应路由分类器

### 1.2 两种增量学习模式

**模式1：单任务联合训练**
```yaml
dataset_sequence:
  - ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
```
所有ID数据集作为一个任务联合微调，在ID+OOD上评测。

**模式2：多任务增量学习**
```yaml
dataset_sequence:
  - ["aircraft"]
  - ["caltech101"]
  - ["dtd"]
  - ["eurosat"]
  # ... 更多数据集
```
每个数据集作为独立任务，依次学习，每学习一个新任务后在所有数据集上评测。

---

## 二、Pipeline架构设计

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Pipeline入口                             │
│              (读取配置，初始化组件)                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                 任务序列迭代器                               │
│         for task_datasets in dataset_sequence:            │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────┐  ┌──────────────────┐  ┌────────────────────┐
│  训练端Pipeline │  │   推理端Pipeline  │  │    评估Pipeline     │
│  (Training)    │  │   (Inference)    │  │    (Evaluation)    │
└──────────────┘  └──────────────────┘  └────────────────────┘
```

### 2.2 模块详细设计

#### 2.2.1 训练端Pipeline (`pipelines/training_pipeline.py`)

```python
class TrainingPipeline:
    """
    训练端Pipeline
    
    职责:
    1. 合并当前任务的所有数据集
    2. 执行LoRA-NSP微调
    3. 应用知识蒸馏损失
    
    输入:
        - model: CLIP模型 (带LoRA)
        - model_pretrain: 预训练CLIP模型 (frozen，用于蒸馏)
        - task_datasets: 当前任务的数据集列表
        - reference_loader: 参考数据加载器 (用于蒸馏)
        
    输出:
        - finetuned_model: 微调后的模型
        - training_history: 训练历史记录
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        
    def train_task(self, model, model_pretrain, task_datasets, reference_loader=None):
        """在单个任务上训练"""
        # 1. 合并task_datasets中的所有数据集
        # 2. 构建联合数据加载器
        # 3. 执行LoRA-NSP微调
        # 4. 应用知识蒸馏损失
        pass
```

#### 2.2.2 推理端Pipeline (`pipelines/inference_pipeline.py`)

```python
class InferencePipeline:
    """
    推理端Pipeline
    
    职责:
    1. 从ID数据集提取视觉特征
    2. 计算高斯统计（均值、协方差）
    3. 构建LR-RGDA分类器
    4. 构建零样本分类器
    5. 组合为集成分类器
    6. 构建OOD检测器
    7. 构建自适应路由分类器
    
    输入:
        - model: 微调后的CLIP模型
        - task_datasets: 已学习的所有任务的数据集
        - id_datasets: ID数据集列表
        
    输出:
        - ensemble_classifier: 集成分类器 (LR-RGDA + 零样本)
        - ood_detector: OOD检测器
        - adaptive_classifier: 自适应路由分类器
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        
    def build_classifiers(self, model, task_datasets):
        """构建分类器"""
        # 1. 特征收集: 从ID数据集提取视觉特征
        # 2. 计算高斯统计: 每个类别的均值和协方差
        # 3. 构建LR-RGDA分类器
        # 4. 构建零样本分类器
        # 5. 组合为集成分类器
        pass
        
    def build_ood_detector(self, model, id_datasets):
        """构建OOD检测器"""
        # 基于LR-RGDA的置信度阈值判断:
        # - ID样本: 输出正置信度
        # - OOD样本: 输出零置信度
        pass
        
    def build_adaptive_classifier(self, ensemble_classifier, ood_detector):
        """构建自适应路由分类器"""
        # 1. 使用OOD检测器判断样本类型
        # 2. ID样本 -> 集成分类器
        # 3. OOD样本 -> 零样本分类器
        pass
```

#### 2.2.3 评估Pipeline (`pipelines/evaluation_pipeline.py`)

```python
class EvaluationPipeline:
    """
    评估Pipeline
    
    职责: 在ID和OOD数据集上评估模型性能
    
    输入:
        - model: 微调后的CLIP模型
        - adaptive_classifier: 自适应路由分类器
        - test_loaders: 测试数据加载器
        
    输出:
        - evaluation_results: 包含ID和OOD性能的评估结果
    """
    
    def evaluate(self, model, adaptive_classifier, test_loaders):
        """
        执行评估
        
        评估指标:
        - ID数据: 准确率
        - OOD数据: 准确率 (保持零样本能力)
        - 综合: 平均准确率
        """
        pass
```

---

## 三、配置管理系统设计

### 3.1 配置层次结构

```yaml
# configs/pipeline_config.yaml

# ==================== 基础配置 ====================
base:
  seed: 42
  device: "cuda"
  output_dir: "./outputs"
  mode: "continual_learning"  # "continual_learning" 或 "joint_training"

# ==================== 数据配置 ====================
data:
  root: "/home/raoxuan/projects/data/X-TAIL/"
  num_shots: 16
  batch_size: 32
  max_num_per_test_dataset: 1000
  num_workers: 4
  
  # 数据集序列配置（关键：支持list:list结构）
  # 模式1示例: 单任务联合训练
  # dataset_sequence:
  #   - ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
  
  # 模式2示例: 多任务增量学习
  dataset_sequence:
    - ["aircraft"]
    - ["caltech101"]
    - ["dtd"]
    - ["eurosat"]
    - ["flowers"]
    - ["food101"]
    - ["mnist"]
    - ["oxford_pets"]
    - ["stanford_cars"]
    - ["sun397"]

# ==================== 训练配置 ====================
training:
  iterations: 800
  lr: 1e-4
  weight_decay: 3e-5
  
  # LoRA-NSP配置
  lora:
    rank: 4
    type: "lora_nsp"  # 或 "lora_sgp"
    nsp_eps: 0.05
    nsp_weight: 0.02
    weight_temp: 1.0
    weight_kind: "log1p"
    weight_p: 1.0
  
  # 知识蒸馏配置
  distillation:
    enabled: true
    reference_dataset: "flickr8k"
    reference_batch_size: 32
    fd_weight: 1.0  # 特征蒸馏权重
    cd_weight: 1.0  # 跨模态蒸馏权重

# ==================== 推理配置 ====================
inference:
  # 集成分类器配置
  ensemble:
    alpha: 0.5  # 集成权重，0=纯零样本，1=纯LR-RGDA
  
  # LR-RGDA分类器配置
  lr_rgda:
    rank: 10
    reg_alpha: 0.1
  
  # OOD检测器配置
  ood_detector:
    enabled: true
    recall_target: 0.95  # ID召回率目标
  
  # 自适应路由配置
  adaptive_routing:
    enabled: true
    # 当检测到OOD时，切换到零样本分类器
    # 当检测到ID时，使用集成分类器

# ==================== 评估配置 ====================
evaluation:
  metrics: ["accuracy", "forgetting_rate", "average_accuracy"]
  save_predictions: false
  visualize: true
```

### 3.2 配置类设计 (`configs/config.py`)

```python
from dataclasses import dataclass, field
from typing import List, Optional, Union
import yaml
from pathlib import Path

@dataclass
class BaseConfig:
    seed: int = 42
    device: str = "cuda"
    output_dir: str = "./outputs"
    mode: str = "continual_learning"  # "continual_learning" 或 "joint_training"

@dataclass
class DataConfig:
    root: str = "/home/raoxuan/projects/data/X-TAIL/"
    num_shots: int = 16
    batch_size: int = 32
    max_num_per_test_dataset: int = 1000
    num_workers: int = 4
    # 关键：支持list:list结构的数据集序列
    dataset_sequence: List[List[str]] = field(default_factory=lambda: [
        ["aircraft"],
        ["caltech101"],
        ["dtd"],
        # ... 更多数据集
    ])

@dataclass
class LoRAConfig:
    rank: int = 4
    type: str = "lora_nsp"  # 或 "lora_sgp"
    nsp_eps: float = 0.05
    nsp_weight: float = 0.02
    weight_temp: float = 1.0
    weight_kind: str = "log1p"
    weight_p: float = 1.0

@dataclass
class DistillationConfig:
    enabled: bool = True
    reference_dataset: str = "flickr8k"
    reference_batch_size: int = 32
    fd_weight: float = 1.0
    cd_weight: float = 1.0

@dataclass
class TrainingConfig:
    iterations: int = 800
    lr: float = 1e-4
    weight_decay: float = 3e-5
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)

@dataclass
class EnsembleConfig:
    alpha: float = 0.5

@dataclass
class LRRGDAConfig:
    rank: int = 10
    reg_alpha: float = 0.1

@dataclass
class OODDetectorConfig:
    enabled: bool = True
    recall_target: float = 0.95

@dataclass
class AdaptiveRoutingConfig:
    enabled: bool = True

@dataclass
class InferenceConfig:
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    lr_rgda: LRRGDAConfig = field(default_factory=LRRGDAConfig)
    ood_detector: OODDetectorConfig = field(default_factory=OODDetectorConfig)
    adaptive_routing: AdaptiveRoutingConfig = field(default_factory=AdaptiveRoutingConfig)

@dataclass
class EvaluationConfig:
