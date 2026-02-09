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
