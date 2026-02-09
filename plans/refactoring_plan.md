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
4. **统一配置管理**：使用 YAML 配置文件管理实验参数

### 2.2 非目标

- 不修改 `clip/`、`scenario_datasets/` 等稳定模块
- 不修改底层的 LoRA-NSP 实现
- 不修改分类器算法（只调整接口）

---

## 3. 重构方案

### 3.1 新目录结构

```
LADA/
├── configs/                          # 配置管理（增强）
│   ├── __init__.py
│   ├── config.py                     # 配置类定义
│   ├── experiment_config.yaml        # 实验配置示例
│   └── schema.py                     # 配置校验模式
│
├── pipelines/                        # Pipeline核心（新增）
│   ├── __init__.py
│   ├── base_pipeline.py              # 基础Pipeline抽象类
│   ├── orchestrator.py               # Pipeline编排器
│   ├── task_iterator.py              # 任务序列迭代器
│   ├── training_pipeline.py          # 训练端Pipeline
│   ├── inference_pipeline.py         # 推理端Pipeline
│   └── evaluation_pipeline.py        # 评估Pipeline
│
├── components/                       # 组件层（新增）
│   ├── __init__.py
│   ├── stats_cache.py                # 统计量缓存
│   ├── stats_collector.py            # 统计量收集器
│   ├── zeroshot_manager.py           # 零样本分类器管理器
│   └── classifier_factory.py         # 分类器工厂
│
├── data/                             # 数据管理（从utils_data.py重构）
│   ├── __init__.py
│   ├── datasets.py                   # 数据集定义
│   ├── transforms.py                 # 数据变换
│   ├── loaders.py                    # 数据加载器
│   └── reference_data.py             # 参考数据
│
├── models/                           # 模型模块（保留）
├── classifier/                       # 分类器模块（保留并增强接口）
├── clip/                             # CLIP实现（保留）
├── scenario_datasets/                # 数据集定义（保留）
├── utils/                            # 工具函数（保留）
│
├── experiments/                      # 实验脚本（新增）
│   ├── run_mode1.py                  # 模式1实验
│   ├── run_mode2.py                  # 模式2实验
│   └── analysis.py                   # 结果分析
│
├── tests/                            # 单元测试（新增）
│   ├── test_pipelines.py
│   ├── test_components.py
│   └── test_data.py
│
├── main.py                           # 主入口（重构）
├── demo_classifier_integration.py    # （整合后删除）
├── demo_adaptive_classifier.py       # （整合后删除）
├── demo_ood.ipynb/py                 # （整合后删除）
└── utils_data.py                     # （重构后删除）
```

### 3.2 重构步骤

#### Phase 1: 基础架构搭建（优先级：高）

**步骤1.1: 创建配置管理系统**
- [ ] 创建 `configs/config.py`，定义配置类
- [ ] 创建 `configs/schema.py`，定义配置校验模式
- [ ] 创建 `configs/experiment_config.yaml`，示例配置

**步骤1.2: 创建Pipeline基础架构**
- [ ] 创建 `pipelines/base_pipeline.py`，定义抽象基类
- [ ] 创建 `pipelines/orchestrator.py`，实现Pipeline编排器
- [ ] 创建 `pipelines/task_iterator.py`，实现任务序列迭代器

**步骤1.3: 重构数据管理模块**
- [ ] 创建 `data/` 目录
- [ ] 将 `utils_data.py` 的功能迁移到 `data/` 模块
- [ ] 更新 import 路径

#### Phase 1.5: 模式1快速验证（优先级：高）

**步骤1.5.1: 实现简化版TrainingPipeline**
- [ ] 实现 `pipelines/training_pipeline.py`
- [ ] 整合 `main.py` 的训练逻辑
- [ ] 支持模式1的数据合并逻辑

**步骤1.5.2: 实现简化版InferencePipeline**
- [ ] 实现 `pipelines/inference_pipeline.py`
- [ ] 实现 `components/stats_cache.py`
- [ ] 实现 `components/stats_collector.py`
- [ ] 支持从缓存构建LR-RGDA分类器

**步骤1.5.3: 实现简化版EvaluationPipeline**
- [ ] 实现 `pipelines/evaluation_pipeline.py`
- [ ] 支持ID和OOD数据的性能评估

**步骤1.5.4: 端到端验证**
- [ ] 编写 `experiments/run_mode1.py`
- [ ] 运行模式1实验，验证Pipeline正确性
- [ ] 调试并修复问题

#### Phase 2: 训练端Pipeline完整实现（优先级：高）

**步骤2.1: 完整TrainingPipeline**
- [ ] 支持LoRA-NSP微调和知识蒸馏
- [ ] 支持模式1和模式2的训练逻辑
- [ ] 支持任务间的模型状态管理

**步骤2.2: 整合测试**
- [ ] 运行模式2实验，验证多任务增量学习
- [ ] 验证模型状态的连续性

#### Phase 3: 推理端Pipeline完整实现（优先级：高）

**步骤3.1: 完整组件实现**
- [ ] 实现 `components/zeroshot_manager.py`
- [ ] 实现 `components/classifier_factory.py`
- [ ] 实现集成分类器、OOD检测器、自适应路由分类器

**步骤3.2: 完整InferencePipeline**
- [ ] 支持增量统计量缓存的更新
- [ ] 支持从零样本分类器的动态拼接
- [ ] 支持从缓存动态构建LR-RGDA分类器
- [ ] 支持自适应路由分类器的构建

**步骤3.3: 整合测试**
- [ ] 验证分类器构建的正确性
- [ ] 验证增量缓存的连续性
- [ ] 验证自适应路由的效果

#### Phase 4: 评估与优化（优先级：中）

**步骤4.1: 完整EvaluationPipeline**
- [ ] 支持ID和OOD数据的性能评估
- [ ] 支持持续学习指标（准确率、遗忘率等）

**步骤4.2: 实验脚本**
- [ ] 编写 `experiments/run_mode1.py`
- [ ] 编写 `experiments/run_mode2.py`
- [ ] 编写 `experiments/analysis.py`

**步骤4.3: 单元测试**
- [ ] 编写 `tests/test_pipelines.py`
- [ ] 编写 `tests/test_components.py`
- [ ] 编写 `tests/test_data.py`

**步骤4.4: 清理旧代码**
- [ ] 删除 `demo_classifier_integration.py`（功能已整合）
- [ ] 删除 `demo_adaptive_classifier.py`（功能已整合）
- [ ] 删除 `demo_ood.ipynb/py`（功能已整合）
- [ ] 删除 `utils_data.py`（功能已迁移到 `data/`）

---

## 4. 风险评估与缓解策略

### 4.1 主要风险

1. **重构范围过大**：可能导致项目长时间不可用
2. **接口设计不当**：可能导致后续修改困难
3. **与现有代码冲突**：可能导致功能退化

### 4.2 缓解策略

1. **增量重构**：采用Phase方式逐步重构，每个Phase都有可运行的版本
2. **早期验证**：Phase 1.5专门用于快速验证接口设计
3. **保持兼容性**：重构过程中保持 `main.py` 可用，新旧代码并行
4. **充分测试**：每个Phase都有明确的测试点

---

## 5. 下一步行动

### 5.1 需要确认的问题

在正式开始重构之前，请确认以下问题：

1. **重构范围**：是否同意上述重构范围和步骤？
2. **优先级**：是否同意先进行Phase 1和Phase 1.5的快速验证？
3. **接口设计**：上述Pipeline接口设计是否符合你的预期？
4. **时间规划**：你期望在多长的时间内完成重构？

### 5.2 立即开始的任务

如果你同意上述方案，我们可以立即开始以下任务：

1. **创建新的目录结构**：创建 `pipelines/`、`components/`、`data/` 目录
2. **编写配置管理系统**：创建 `configs/config.py` 和配置类
3. **编写Pipeline基础架构**：创建基础抽象类和编排器
4. **迁移数据管理模块**：将 `utils_data.py` 迁移到 `data/` 模块

请告诉我你对这个重构计划的意见，以及你希望从哪个部分开始？