# CLIP持续学习Pipeline设计细化文档

## 1. 核心设计决策确认

### 1.1 增量学习模式统一设计

**模式1（单任务联合训练）**:
```yaml
dataset_sequence:
  - ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
```

**模式2（多任务增量学习）**:
```yaml
dataset_sequence:
  - ["aircraft"]
  - ["caltech101"]
  - ["dtd"]
  - ["eurosat"]
```

**统一处理原则**：将模式1视为模式2的特殊情况（只有1个任务）

### 1.2 统计量收集策略

- **约束**：不能获取过去任务的数据集
- **策略**：每学习完一个任务后，**仅提取当前任务的类别统计量**，追加到缓存中
- **结果**：缓存中包含所有已见类别的统计量，可用于构建LR-RGDA分类器

### 1.3 缓存存储格式

- **格式**：`.pth` (PyTorch) 或 `.npz` (NumPy)
- **内容**：完整的 StatsCache 对象（包含类别统计量、映射关系等）
- **命名**：`{experiment_name}_task{task_id}_stats.pth`

### 1.4 协方差矩阵存储

- **策略**：存储完整的协方差矩阵（不使用低秩近似）
- **原因**：与LR-RGDA分类器的设计保持一致
- **内存估算**：512维特征 × 1000类别 × 4字节 ≈ 1GB

---

## 2. Pipeline模块职责边界

### 2.1 模块层次结构

```
PipelineOrchestrator (编排层)
    ├── TaskSequenceIterator (任务迭代层)
    ├── TrainingPipeline (训练端)
    │       └── 职责: LoRA-NSP微调、知识蒸馏
    ├── InferencePipeline (推理端)
    │       ├── StatsCollector (统计量收集)
    │       ├── StatsCacheManager (缓存管理)
    │       ├── ZeroShotManager (零样本管理)
    │       └── ClassifierFactory (分类器工厂)
    └── EvaluationPipeline (评估端)
            └── 职责: ID/OOD性能评估、指标计算
```

### 2.2 各模块详细职责

#### PipelineOrchestrator
- 加载配置并初始化所有组件
- 协调 TrainingPipeline、InferencePipeline、EvaluationPipeline 的执行
- 管理任务间的状态传递（model_state, stats_cache）
- 保存任务结果

#### TaskSequenceIterator
- 将 `dataset_sequence` 配置统一转换为任务序列
- 生成 TaskContext 对象供 Pipeline 使用
- 支持两种模式：单任务（模式1）和多任务（模式2）

#### TrainingPipeline
- 合并当前任务的所有数据集
- 执行 LoRA-NSP 微调
- 应用知识蒸馏损失
- 返回训练后的模型状态

#### InferencePipeline
- 从训练后的模型提取特征统计量
- 更新增量统计量缓存
- 构建/更新零样本分类器
- 从缓存构建 LR-RGDA 分类器
- 构建集成分类器、OOD检测器、自适应路由分类器

#### EvaluationPipeline
- 在 ID 和 OOD 数据集上评估模型性能
- 计算持续学习指标（准确率、遗忘率等）
- 返回评估结果

### 2.3 组件层详细职责

#### StatsCollector
- 从数据加载器收集特征
- 计算每个类别的均值和协方差
- 返回 ClassStats 列表

#### StatsCacheManager
- 管理统计量缓存的创建、加载、保存
- 支持按任务ID查找缓存
- 管理缓存目录

#### ZeroShotManager
- 管理多个数据集的零样本分类器
- 支持动态添加新的分类器
- 支持拼接所有分类器

#### ClassifierFactory
- 从统计量缓存构建 LR-RGDA 分类器
- 构建集成分类器
- 构建 OOD 检测器
- 构建自适应路由分类器

---

## 3. 数据流和状态传递

### 3.1 任务执行流程

```
Orchestrator.run()
    ├── for task_context in TaskSequenceIterator:
    │       ├── TrainingPipeline.run(task_context, model_state)
    │       │       └── 返回: new_model_state
    │       ├── InferencePipeline.run(task_context, new_model_state, stats_cache)
    │       │       └── 返回: new_stats_cache
    │       ├── EvaluationPipeline.run(task_context, new_model_state, new_stats_cache)
    │       │       └── 返回: results
    │       └── 保存结果
    └── 聚合所有任务的结果
```

### 3.2 状态对象定义

```python
@dataclass
class ModelState:
    """模型状态"""
    model_weights: Dict[str, torch.Tensor]  # 模型权重
    training_history: Dict                  # 训练历史
    task_id: int                            # 所属任务ID

@dataclass
class StatsCache:
    """统计量缓存"""
    class_stats: Dict[str, ClassStats]      # 类别统计量
    dataset_to_classes: Dict[str, List[str]] # 数据集到类别映射
    task_to_datasets: Dict[int, List[str]]   # 任务到数据集映射
    version: str                            # 版本
    created_at: str                         # 创建时间
    updated_at: str                         # 更新时间

@dataclass
class TaskContext:
    """任务上下文"""
    task_id: int                            # 任务ID
    datasets: List[str]                     # 数据集列表
    is_first_task: bool                     # 是否是第一个任务
    is_last_task: bool                      # 是否是最后一个任务
    total_tasks: int                        # 总任务数
```

---

## 4. 配置设计

### 4.1 配置文件结构

```yaml
# experiment.yaml
experiment:
  name: "clip_continual_learning"
  output_dir: "./outputs"
  seed: 42

dataset_sequence:
  # 模式1: 单任务联合训练
  # - ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
  
  # 模式2: 多任务增量学习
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

training:
  enabled: true
  num_iterations: 800
  learning_rate: 1e-4
  weight_decay: 3e-5
  
  lora:
    rank: 4
    type: "lora_nsp"
    nsp_eps: 0.05
    nsp_weight: 0.02
  
  distillation:
    enabled: true
    fd_weight: 1.0
    cd_weight: 1.0
    reference_dataset: "flickr8k"

inference:
  cache_dir: "./cache"
  
  ensemble:
    alpha: 0.5  # 0=纯零样本，1=纯LR-RGDA
  
  ood_detection:
    threshold: 0.5  # 需要通过交叉验证选择
    
  lr_rgda:
    rank: 10
    reg: 1e-4

evaluation:
  id_datasets: ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
  ood_datasets: ["dtd", "eurosat", "mnist", "sun397"]
  metrics: ["accuracy", "auc", "f1"]
```

---

## 5. 下一步行动建议

### 5.1 立即开始的任务

1. **定义数据序列配置格式**：明确 `dataset_sequence` 的 YAML 格式，以及如何从配置生成任务序列
2. **设计 StatsCache 的存储格式**：确定缓存的序列化格式（.pth或.npz），以及版本控制策略
3. **编写 Pipeline 的接口契约**：定义各个 Pipeline 组件的输入输出接口，可以先写 stub 代码

### 5.2 代码重构的优先级建议

**Phase 1**: 基础架构搭建（优先级：高）
- 创建配置管理系统
- 创建 Pipeline 基础架构
- 重构数据管理模块

**Phase 1.5**: 模式1快速验证（优先级：高）
- 在完整实现两种模式之前，先用模式1验证整个Pipeline的端到端流程
- 这样可以尽早发现接口设计问题

**Phase 2 & 3**: 训练端和推理端（可以并行）
- Phase 2 的训练端Pipeline可以先做简化版本
- Phase 3 的增量统计量缓存和分类器构建可以先在离线环境中验证

---

这份细化文档是否准确反映了你的设计意图？有哪些地方需要我进一步调整？