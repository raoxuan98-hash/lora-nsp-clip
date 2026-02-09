# CLIP持续学习项目代码重构计划

## 1. 当前代码结构分析

### 1.1 现有文件结构

```
LADA/
├── main.py                           # 主训练脚本（需要重构）
├── demo_adaptive_classifier.py       # 自适应分类器演示（需要整合）
├── demo_classifier_integration.py    # 分类器集成演示（需要整合）
├── demo_ood.ipynb/py                 # OOD检测演示（需要整合）
├── utils_data.py                     # 数据加载工具（需要重构）
│
├── classifier/                       # 分类器模块（部分可用）
│   ├── base_classifier_builder.py
│   ├── classifier_builder.py
│   ├── da_classifier_builder.py
│   ├── gaussian_classifier.py
│   ├── gaussian_feature_collector.py
│   ├── gaussian_statistics.py
│   ├── ncm_classifier_builder.py
│   ├── ncm_classifier.py
│   ├── ood_pipeline.py
│   ├── sgd_classifier_builder.py
│   └── unified_classifier_builder.py
│
├── models/                           # 模型模块（可用）
│   ├── clip.py
│   ├── lora_sgp.py
│   ├── trainer.py
│   └── utils.py
│
├── clip/                             # CLIP实现（可用）
├── scenario_datasets/                # 数据集定义（可用）
├── utils/                            # 工具函数（可用）
└── configs/                          # 配置（可用）
```

### 1.2 现有代码问题分析

#### 问题1：职责不清
- `main.py` 包含了训练循环、数据加载、模型初始化等多个职责
- `demo_*.py` 文件是独立的演示脚本，无法与主流程集成

#### 问题2：增量学习支持不足
- 当前 `main.py` 的循环结构只能支持简单的序列训练
- 缺少对统计量缓存的管理
- 缺少分类器的动态构建

#### 问题3：配置管理混乱
- 配置分散在 `argparse` 和硬编码中
- 缺少统一的配置管理系统

#### 问题4：代码复用度低
- `demo_*.py` 文件有大量重复代码
- 缺少统一的接口抽象

---

## 2. 重构目标

### 2.1 核心目标

1. **建立清晰的模块边界**：每个模块有明确的职责，通过接口交互
2. **支持两种增量学习模式**：模式1（单任务联合训练）和模式2（多任务增量学习）
3. **整合现有代码**：将 `demo_*.py` 的功能整合到统一框架中
