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
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "forgetting_rate", "average_accuracy"])
    save_predictions: bool = False
    visualize: bool = True

@dataclass
class PipelineConfig:
    """完整的Pipeline配置"""
    base: BaseConfig = field(default_factory=BaseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "PipelineConfig":
        """从YAML文件加载配置"""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        # 这里需要实现从字典到dataclass的转换逻辑
        # 可以使用dacite库或直接实现
        return cls._from_dict(config_dict)
    
    def to_yaml(self, yaml_path: Union[str, Path]):
        """保存配置到YAML文件"""
        config_dict = self._to_dict()
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def _to_dict(self) -> dict:
        """将配置转换为字典"""
        # 实现递归转换逻辑
        pass
    
    @classmethod
    def _from_dict(cls, config_dict: dict) -> "PipelineConfig":
        """从字典创建配置"""
        # 实现递归转换逻辑
        pass
```

---

## 四、代码重构计划

### 4.1 目录结构重构

```
LADA/
├── configs/                          # 配置管理
│   ├── __init__.py
│   ├── config.py                     # 配置类定义
│   ├── base_config.yaml              # 基础配置
│   └── experiment_configs/           # 实验特定配置
│       ├── mode1_joint_training.yaml
│       └── mode2_continual_learning.yaml
│
├── pipelines/                        # Pipeline核心
│   ├── __init__.py
│   ├── base_pipeline.py              # 基础Pipeline抽象类
│   ├── training_pipeline.py          # 训练端Pipeline
│   ├── inference_pipeline.py         # 推理端Pipeline
│   ├── evaluation_pipeline.py        # 评估Pipeline
│   └── orchestrator.py               # Pipeline编排器
│
├── models/                           # 模型相关
│   ├── __init__.py
│   ├── clip.py                       # CLIP模型封装
│   ├── lora_nsp.py                   # LoRA-NSP实现
│   ├── trainer.py                    # 训练器（当前main.py的核心逻辑）
│   └── utils.py                      # 模型工具函数
│
├── classifiers/                      # 分类器模块（已存在，需要整合）
│   ├── __init__.py
│   ├── base_classifier.py            # 基础分类器抽象类
│   ├── gaussian_classifier.py        # 高斯分类器（LR-RGDA）
│   ├── zeroshot_classifier.py        # 零样本分类器
│   ├── ensemble_classifier.py        # 集成分类器
│   ├── ood_detector.py               # OOD检测器
│   └── adaptive_classifier.py        # 自适应路由分类器
│
├── data/                             # 数据管理（当前utils_data.py的重构）
│   ├── __init__.py
│   ├── datasets.py                   # 数据集定义
│   ├── transforms.py                 # 数据变换
│   ├── loaders.py                    # 数据加载器
│   └── reference_data.py             # 参考数据（Flickr8k等）
│
├── utils/                            # 工具函数
│   ├── __init__.py
│   ├── logging_utils.py              # 日志工具
│   ├── metric_utils.py               # 评估指标
│   ├── visualization.py                # 可视化
│   └── checkpoint.py                 # 检查点管理
│
├── experiments/                      # 实验脚本
│   ├── run_mode1.py                  # 模式1实验
│   ├── run_mode2.py                  # 模式2实验
│   └── analysis.py                   # 结果分析
│
├── tests/                            # 单元测试
│   ├── test_pipelines.py
│   ├── test_classifiers.py
│   └── test_models.py
│
├── plans/                            # 设计文档（已存在）
│   └── pipeline_design.md
│
├── main.py                           # 主入口（当前，需要重构）
├── demo_classifier_integration.py    # 集成分类器demo（需要整合）
├── demo_adaptive_classifier.py       # 自适应分类器demo（需要整合）
├── demo_ood.py                       # OOD检测demo（需要整合）
└── requirements.txt
```

### 4.2 重构任务清单

#### Phase 1: 基础架构搭建（优先级：高）

- [ ] **1.1 配置管理系统**
  - 创建 `configs/config.py`，实现配置类
  - 支持从YAML加载和保存配置
  - 支持两种增量学习模式的配置
  
- [ ] **1.2 Pipeline基础架构**
  - 创建 `pipelines/base_pipeline.py`，定义抽象基类
  - 创建 `pipelines/orchestrator.py`，实现Pipeline编排器
  - 支持任务序列迭代
  
- [ ] **1.3 数据管理模块**
  - 重构 `utils_data.py` 到 `data/` 模块
  - 支持两种模式下的数据加载
  - 支持数据集合并和标签偏移处理

#### Phase 2: 训练端Pipeline实现（优先级：高）

- [ ] **2.1 TrainingPipeline实现**
  - 实现 `pipelines/training_pipeline.py`
  - 整合 `main.py` 的训练逻辑
  - 支持LoRA-NSP微调和知识蒸馏
  
- [ ] **2.2 多任务支持**
  - 实现模式1（单任务联合训练）的数据合并逻辑
  - 实现模式2（多任务增量学习）的迭代训练逻辑
  - 支持任务间的模型状态管理

#### Phase 3: 推理端Pipeline实现（优先级：