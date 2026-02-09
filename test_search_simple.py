#!/usr/bin/env python3
"""
简化版超参数搜索测试 - 验证核心逻辑
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)

print("=" * 60)
print("简化版超参数搜索测试")
print("=" * 60)
print()

# 模拟数据
feature_dim = 512
num_id_classes = 10
num_ood_classes = 5

# 模拟 ID 训练集
id_train_features = torch.randn(500, feature_dim)
id_train_labels = torch.randint(0, num_id_classes, (500,))

# 模拟 ID 验证集
id_val_features = torch.randn(200, feature_dim)
id_val_labels = torch.randint(0, num_id_classes, (200,))

# 模拟 OOD 验证集
ood_val_features = torch.randn(200, feature_dim)
ood_val_labels = torch.randint(0, num_ood_classes, (200,))

# 模拟零样本分类器
zeroshot_all = torch.randn(feature_dim, num_id_classes + num_ood_classes) * 0.1

print(f"数据形状:")
print(f"  ID 训练: {id_train_features.shape}")
print(f"  ID 验证: {id_val_features.shape}")
print(f"  OOD 验证: {ood_val_features.shape}")
print(f"  Zero-shot: {zeroshot_all.shape}")
print()

# 测试超参数组合
alpha_values = [0.0, 0.5, 1.0]
threshold_candidates = [0.90, 0.95, 0.99]

print("=" * 60)
print("超参数搜索")
print("=" * 60)
print()

results = []

for alpha in alpha_values:
    for threshold_pct in threshold_candidates:
        print(f"Testing: alpha={alpha}, threshold_percentile={threshold_pct}")

        # 模拟集成分类器
        id_logits = torch.matmul(id_val_features, zeroshot_all)
        ood_logits = torch.matmul(ood_val_features, zeroshot_all)

        # 计算 OOD 分数 = 1 - Max Posterior Probability
        id_probs = F.softmax(id_logits, dim=1)
        id_max_probs = id_probs.max(dim=1)[0]
        id_ood_scores = (1.0 - id_max_probs).numpy()

        ood_probs = F.softmax(ood_logits, dim=1)
        ood_max_probs = ood_probs.max(dim=1)[0]
        ood_ood_scores = (1.0 - ood_max_probs).numpy()

        # 基于 ID 数据百分位数校准阈值
        threshold = np.percentile(id_ood_scores, threshold_pct * 100)

        # 评估 OOD 检测性能
        y_true = np.concatenate([np.zeros(len(id_ood_scores)), np.ones(len(ood_ood_scores))])
        y_scores = np.concatenate([id_ood_scores, ood_ood_scores])

        auroc = roc_auc_score(y_true, y_scores)

        fpr, tpr, _ = roc_curve(y_true, y_scores)
        if np.any(tpr >= 0.95):
            fpr_at_95_tpr = fpr[np.where(tpr >= 0.95)[0][0]]
        else:
            fpr_at_95_tpr = 1.0

        detection_error = np.min(0.5 * (1 - tpr) + 0.5 * fpr)

        # 计算分类准确率
        id_preds = id_logits.argmax(dim=1)
        id_accuracy = (id_preds == id_val_labels).float().mean().item()

        ood_preds = ood_logits.argmax(dim=1)
        ood_accuracy = (ood_preds == ood_val_labels).float().mean().item()

        # 计算综合评分
        combined_score = (
            auroc * 0.3 +
            (1 - fpr_at_95_tpr) * 0.2 +
            (1 - detection_error) * 0.2 +
            id_accuracy * 0.15 +
            ood_accuracy * 0.15
        )

        result = {
            "alpha": alpha,
            "threshold": threshold,
            "threshold_percentile": threshold_pct,
            "id_accuracy": id_accuracy,
            "ood_accuracy": ood_accuracy,
            "auroc": auroc,
            "fpr_at_95_tpr": fpr_at_95_tpr,
            "detection_error": detection_error,
            "combined_score": combined_score
        }

        results.append(result)

        print(f"  AUROC: {auroc:.4f}, FPR@95TPR: {fpr_at_95_tpr:.4f}, Combined: {combined_score:.4f}")
        print()

# 结果排序
results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

print("=" * 60)
print("最佳结果 (Top 5)")
print("=" * 60)
print()
print(f"{'Rank':<6}{'Alpha':<10}{'Threshold%':<12}{'ID Acc':<10}{'OOD Acc':<10}{'AUROC':<10}{'Combined':<10}")
print("-" * 80)

for i, result in enumerate(results_sorted[:5]):
    print(f"{i+1:<6}{result['alpha']:<10.2f}{result['threshold_percentile']:<12.2f}"
          f"{result['id_accuracy']:<10.4f}{result['ood_accuracy']:<10.4f}"
          f"{result['auroc']:<10.4f}{result['combined_score']:<10.4f}")

print()
print("=" * 60)
print("测试完成!")
print("=" * 60)
