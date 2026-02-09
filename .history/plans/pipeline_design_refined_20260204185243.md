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
