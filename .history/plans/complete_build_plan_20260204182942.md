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

#### 2.2.2 推理端Pipeline - 增量学习版本 (`pipelines/inference_pipeline.py`)

```python
class IncrementalStatsCache:
    """
    增量统计量缓存
    
    核心设计：在增量学习场景下，不能获取过去任务的数据集，
    只能缓存每个类别的统计信息。
    
    缓存结构:
    {
        "dataset_name_class_idx": {
            "mean": np.array([feature_dim]),      # 类别均值
            "cov": np.array([feature_dim, feature_dim]),  # 协方差矩阵
            "n_samples": int,                      # 样本数
            "dataset_name": str,                   # 所属数据集
            "class_idx": int,                      # 类别索引
            "class_name": str                      # 类别名称
        },
        ...
    }
    """
    
    def __init__(self, cache_path: Optional[str] = None):
        self.cache = {}
        self.cache_path = cache_path
        
    def add_task_stats(self, dataset_name: str, 
                       class_stats: List[Dict[str, Any]]):
        """
        添加新任务的类别统计量
        
        Args:
            dataset_name: 数据集名称（如"caltech101"）
            class_stats: 每个类别的统计信息列表
                [
                    {
                        "mean": np.array,      # 类别均值
                        "cov": np.array,       # 协方差矩阵
                        "n_samples": int,      # 样本数
                        "class_idx": int,      # 类别索引
                        "class_name": str      # 类别名称
                    },
                    ...
                ]
        """
        for stat in class_stats:
            key = f"{dataset_name}_class_{stat['class_idx']}"
            self.cache[key] = {
                "mean": stat["mean"],
                "cov": stat["cov"],
                "n_samples": stat["n_samples"],
                "dataset_name": dataset_name,
                "class_idx": stat["class_idx"],
                "class_name": stat.get("class_name", f"class_{stat['class_idx']}")
            }
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """获取所有缓存的统计量"""
        return self.cache.copy()
    
    def get_stats_by_dataset(self, dataset_name: str) -> Dict[str, Dict[str, Any]]:
        """获取指定数据集的统计量"""
        return {k: v for k, v in self.cache.items() 
                if v["dataset_name"] == dataset_name}
    
    def save(self, path: Optional[str] = None):
        """保存缓存到磁盘"""
        save_path = path or self.cache_path
        if save_path:
            # 使用pickle或numpy保存
            import pickle
            with open(save_path, 'wb') as f:
                pickle.dump(self.cache, f)
    
    def load(self, path: Optional[str] = None):
        """从磁盘加载缓存"""
        load_path = path or self.cache_path
        if load_path and os.path.exists(load_path):
            import pickle
            with open(load_path, 'rb') as f:
                self.cache = pickle.load(f)


class IncrementalClassifierBuilder:
    """
    增量分类器构建器
    
    在增量学习场景下，逐步构建分类器组件：
    1. 每个任务学习完成后，提取并缓存类别统计量
    2. 从缓存构建LR-RGDA分类器（无需访问历史数据）
    3. 管理零样本分类器（拼接方式）
    4. 构建集成分类器和OOD检测器
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.stats_cache = IncrementalStatsCache()
        self.zeroshot_manager = ZeroShotClassifierManager()
        
    def process_new_task(self, model, dataset_name: str, 
                        class_names: List[str], data_loader):
        """
        处理新任务：提取统计量并更新分类器
        
        Args:
            model: 微调后的CLIP模型
            dataset_name: 数据集名称
            class_names: 类别名称列表
            data_loader: 数据加载器
            
        Returns:
            updated_classifiers: 更新后的分类器组件
        """
        # 1. 提取新任务的类别统计量
        class_stats = self._extract_class_statistics(
            model, data_loader, class_names
        )
        
        # 2. 缓存新任务的统计量
        self.stats_cache.add_task_stats(dataset_name, class_stats)
        
        # 3. 构建/更新零样本分类器（只编码新类别）
        new_zeroshot = self._build_zeroshot_for_dataset(
            model, dataset_name, class_names
        )
        self.zeroshot_manager.add_zeroshot_classifier(
            dataset_name, new_zeroshot
        )
        
        # 4. 从缓存构建LR-RGDA分类器
        lr_rgda_classifier = self._build_lr_rgda_from_cache()
        
        # 5. 构建集成分类器
        ensemble_classifier = self._build_ensemble_classifier(
            lr_rgda_classifier, 
            self.zeroshot_manager.get_combined_zeroshot()
        )
        
        # 6. 构建OOD检测器
        ood_detector = self._build_ood_detector(lr_rgda_classifier)
        
        # 7. 构建自适应路由分类器
        adaptive_classifier = self._build_adaptive_classifier(
            ensemble_classifier, ood_detector
        )
        
        return {
            "stats_cache": self.stats_cache,
            "zeroshot_manager": self.zeroshot_manager,
            "lr_rgda_classifier": lr_rgda_classifier,
            "ensemble_classifier": ensemble_classifier,
            "ood_detector": ood_detector,
            "adaptive_classifier": adaptive_classifier
        }
    
    def _extract_class_statistics(self, model, data_loader, class_names):
        """
        从数据加载器中提取类别统计量
        
        返回每个类别的：
        - mean: 特征均值
        - cov: 协方差矩阵
        - n_samples: 样本数
        - class_idx: 类别索引
        - class_name: 类别名称
        """
        # 实现特征提取和统计量计算
        pass
    
    def _build_zeroshot_for_dataset(self, model, dataset_name, class_names):
        """
        为单个数据集构建零样本分类器
        
        只编码该类别的文本描述，不需要访问历史类别
        """
        # 实现零样本分类器构建
        pass
    
    def _build_lr_rgda_from_cache(self):
        """
        从缓存的统计量构建LR-RGDA分类器
        
        关键：无需访问原始数据，只使用缓存的均值和协方差
        """
        all_stats = self.stats_cache.get_all_stats()
        # 实现LR-RGDA分类器构建
        pass
    
    def _build_ensemble_classifier(self, lr_rgda_classifier, zeroshot_classifier):
        """构建集成分类器"""
        alpha = self.config.ensemble.alpha
        # 实现集成分类器
        pass
    
    def _build_ood_detector(self, lr_rgda_classifier):
        """构建OOD检测器"""
        # 基于LR-RGDA的置信度阈值判断
        pass
    
    def _build_adaptive_classifier(self, ensemble_classifier, ood_detector):
        """构建自适应路由分类器"""
        # 实现自适应路由逻辑
        pass


class ZeroShotClassifierManager:
    """
    零样本分类器管理器
    
    管理多个数据集的零样本分类器，支持动态添加和拼接
    """
    
    def __init__(self):
        self.zeroshot_classifiers = {}  # {dataset_name: classifier_tensor}
        
    def add_zeroshot_classifier(self, dataset_name: str, classifier):
        """添加新数据集的零样本分类器"""
        self.zeroshot_classifiers[dataset_name] = classifier
        
    def get_zeroshot_for_dataset(self, dataset_name: str):
        """获取指定数据集的零样本分类器"""
        return self.zeroshot_classifiers.get(dataset_name)
        
    def get_combined_zeroshot(self):
        """
        获取拼接后的零样本分类器
        
        将所有数据集的零样本分类器拼接在一起
        用于构建集成分类器
        """
        if not self.zeroshot_classifiers:
            return None
            
        # 按dataset_name排序后拼接
        sorted_classifiers = [
            self.zeroshot_classifiers[name] 
            for name in sorted(self.zeroshot_classifiers.keys())
        ]
        
        # 假设每个classifier是形状为 (num_classes, feature_dim) 的张量
        combined = torch.cat(sorted_classifiers, dim=0)
        return combined
        
    def get_num_classes_per_dataset(self) -> Dict[str, int]:
        """获取每个数据集的类别数"""
        return {
            name: classifier.shape[0] 
            for name, classifier in self.zeroshot_classifiers.items()
        }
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