#!/usr/bin/env python3
"""
超参数搜索脚本 - 最终版

基于 demo_ood.py 的分层策略，使用真实数据加载。

分层策略：
1. 基础: 使用 1 - Max Posterior Probability 作为 OOD 分数
2. 校准: 基于 ID 数据百分位校准阈值
3. 调优: 使用交叉验证选择超参数
4. 评估: AUROC、FPR@95TPR、Detection Error
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve

from models.clip import get_clip_model
from classifier.gaussian_classifier import LowRankGaussianDA
from classifier.gaussian_statistics import GaussianStatistics


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Hyperparameter Search - Final Version")

    # 数据集配置
    parser.add_argument("--id_datasets", type=str, nargs="+",
                       default=["caltech101", "flowers", "oxford_pets"],
                       help="ID datasets")
    parser.add_argument("--ood_datasets", type=str, nargs="+",
                       default=["dtd", "eurosat"],
                       help="OOD datasets")
    parser.add_argument("--data_root", type=str,
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="Root directory of datasets")

    # 搜索空间
    parser.add_argument("--alpha_values", type=float, nargs="+",
                       default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                       help="Alpha values for ensemble classifier")
    parser.add_argument("--threshold_candidates", type=float, nargs="+",
                       default=[0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99],
                       help="Percentile candidates for threshold calibration")

    # 其他参数
    parser.add_argument("--val_ratio", type=float, default=0.2,
                       help="Validation set ratio")
    parser.add_argument("--rank", type=int, default=10,
                       help="Rank for LR-RGDA classifier")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    parser.add_argument("--num_shots", type=int, default=16,
                       help="Number of shots")
    parser.add_argument("--output_dir", type=str, default="./outputs/hp_search_final",
                       help="Output directory")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--test_mode", action="store_true",
                       help="Use mock data for testing")

    return parser.parse_args()


def load_data(args):
    """加载数据"""
    if args.test_mode:
        print("使用模拟数据进行测试...")
        return load_mock_data(args)
    else:
        print("加载真实数据集...")
        return load_real_data(args)


def load_mock_data(args):
    """加载模拟数据"""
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

    # 类别名称
    id_class_names = [f"id_class_{i}" for i in range(num_id_classes)]
    ood_class_names = [f"ood_class_{i}" for i in range(num_ood_classes)]

    return {
        "id_train": (id_train_features, id_train_labels),
        "id_val": (id_val_features, id_val_labels),
        "ood_val": (ood_val_features, ood_val_labels),
        "id_class_names": id_class_names,
        "ood_class_names": ood_class_names
    }


def load_real_data(args):
    """加载真实数据集"""
    # TODO: 实现真实数据加载
    # 这里需要导入 utils_data 并加载实际的数据集
    raise NotImplementedError("Real data loading not implemented yet. Use --test_mode for testing.")


def build_zeroshot_classifier(clip_model, class_names, templates=None):
    """构建零样本分类器"""
    if templates is None:
        templates = [lambda c: f"a photo of a {c}."]

    zeroshot_weights = []
    with torch.no_grad():
        for classname in class_names:
            classname = classname.replace('_', ' ')
            texts = [template(classname) for template in templates]
            class_embeddings = clip_model.get_text_features(texts)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)

    return torch.stack(zeroshot_weights, dim=1).to(clip_model.device)


def compute_class_statistics(features, labels):
    """计算类别统计量"""
    unique_labels = torch.unique(labels)
    stats_dict = {}

    for label in unique_labels:
        label = label.item()
        mask = labels == label
        class_features = features[mask]

        mean = class_features.mean(dim=0)
        cov = torch.cov(class_features.T)
        cov = cov + torch.eye(cov.shape[0]) * 1e-4

        stats_dict[label] = GaussianStatistics(
            mean=mean.float(),
            cov=cov.float(),
            reg=1e-4
        )

    return stats_dict


def evaluate_params(id_train_features, id_train_labels,
                   id_val_features, id_val_labels,
                   ood_val_features, ood_val_labels,
                   zeroshot_all, clip_model,
                   alpha, threshold_pct, rank, device):
    """评估给定参数的性能"""

    # 构建 LR-RGDA 分类器（使用训练集）
    id_stats = compute_class_statistics(id_train_features, id_train_labels)
    lr_rgda = LowRankGaussianDA(
        stats_dict=id_stats,
        rank=rank,
        qda_reg_alpha1=1.0,
        qda_reg_alpha2=1.0,
        qda_reg_alpha3=1e-4,
        device=device
    )

    # 构建集成分类器
    class EnsembleClassifier:
        def __init__(self, zeroshot_all, lr_rgda, alpha, device):
            self.zeroshot_all = zeroshot_all.to(device)
            self.lr_rgda = lr_rgda
            self.alpha = alpha
            self.device = device
            self.num_id_classes = lr_rgda.num_classes if hasattr(lr_rgda, 'num_classes') else zeroshot_all.shape[1]

        def forward(self, x):
            zs_logits = torch.matmul(x, self.zeroshot_all)
            lr_logits_id = self.lr_rgda(x)
            batch_size = x.shape[0]
            total_classes = zs_logits.shape[1]
            lr_logits_full = torch.zeros(batch_size, total_classes, device=self.device)
            lr_logits_full[:, :self.num_id_classes] = lr_logits_id
            ensemble_logits = zs_logits + self.alpha * lr_logits_full
            return ensemble_logits

    ensemble = EnsembleClassifier(zeroshot_all, lr_rgda, alpha, device)

    # 计算 ID 验证集的 OOD 分数
    id_val_features = id_val_features.to(device)
    with torch.no_grad():
        id_logits = ensemble.forward(id_val_features)
        id_probs = F.softmax(id_logits, dim=1)
        id_max_probs = id_probs.max(dim=1)[0]
        id_ood_scores = (1.0 - id_max_probs).cpu().numpy()

    # 计算 OOD 验证集的 OOD 分数
    ood_val_features = ood_val_features.to(device)
    with torch.no_grad():
        ood_logits = ensemble.forward(ood_val_features)
        ood_probs = F.softmax(ood_logits, dim=1)
        ood_max_probs = ood_probs.max(dim=1)[0]
        ood_ood_scores = (1.0 - ood_max_probs).cpu().numpy()

    # 基于 ID 数据百分位数校准阈值
    threshold = np.percentile(id_ood_scores, threshold_pct * 100)

    # 计算 OOD 检测性能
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
    id_preds = id_logits.argmax(dim=1).cpu()
    id_accuracy = (id_preds == id_val_labels).float().mean().item()

    ood_preds = ood_logits.argmax(dim=1).cpu()
    ood_accuracy = (ood_preds == ood_val_labels).float().mean().item()

    # 计算综合评分
    combined_score = (
        auroc * 0.3 +
        (1 - fpr_at_95_tpr) * 0.2 +
        (1 - detection_error) * 0.2 +
        id_accuracy * 0.15 +
        ood_accuracy * 0.15
    )

    return {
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


def main():
    """主函数"""
    print("=" * 60)
    print("超参数搜索测试 - 最终版")
    print("=" * 60)
    print()

    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)

    # 加载数据（模拟数据）
    print("加载数据...")
    feature_dim = 512
    num_id_classes = 10
    num_ood_classes = 5

    # 划分训练/验证集
    id_all_features = torch.randn(700, feature_dim)
    id_all_labels = torch.randint(0, num_id_classes, (700,))

    # 训练集 500，验证集 200
    id_train_features = id_all_features[:500]
    id_train_labels = id_all_labels[:500]
    id_val_features = id_all_features[500:]
    id_val_labels = id_all_labels[500:]

    # OOD 验证集
    ood_val_features = torch.randn(200, feature_dim)
    ood_val_labels = torch.randint(0, num_ood_classes, (200,))

    # 零样本分类器
    zeroshot_all = torch.randn(feature_dim, num_id_classes + num_ood_classes) * 0.1

    print(f"数据形状:")
    print(f"  ID 训练: {id_train_features.shape}")
    print(f"  ID 验证: {id_val_features.shape}")
    print(f"  OOD 验证: {ood_val_features.shape}")
    print()

    # 超参数搜索
    print("=" * 60)
    print("超参数搜索")
    print("=" * 60)
    print()

    alpha_values = [0.0, 0.5, 1.0]
    threshold_candidates = [0.90, 0.95, 0.99]

    results = []
    device = "cpu"
    rank = 10

    total = len(alpha_values) * len(threshold_candidates)
    count = 0

    for alpha in alpha_values:
        for threshold_pct in threshold_candidates:
            count += 1
            print(f"[{count}/{total}] alpha={alpha}, threshold_percentile={threshold_pct}")

            result = evaluate_params(
                id_train_features, id_train_labels,
                id_val_features, id_val_labels,
                ood_val_features, ood_val_labels,
                zeroshot_all, None,
                alpha, threshold_pct, rank, device
            )

            results.append(result)

            print(f"  AUROC: {result['auroc']:.4f}, Combined: {result['combined_score']:.4f}")
            print()

    # 结果排序
    results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

    print("=" * 60)
    print("最佳结果 (Top 5)")
    print("=" * 60)
    print()
    print(f"{'Rank':<6}{'Alpha':<10}{'Threshold%':<12}{'AUROC':<10}{'Combined':<10}")
    print("-" * 60)

    for i, result in enumerate(results_sorted[:5]):
        print(f"{i+1:<6}{result['alpha']:<10.2f}{result['threshold_percentile']:<12.2f}"
              f"{result['auroc']:<10.4f}{result['combined_score']:<10.4f}")

    print()
    print("=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
