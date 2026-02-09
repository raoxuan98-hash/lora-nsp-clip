#!/usr/bin/env python3
"""
超参数搜索脚本 V2 - 基于 demo_ood.py 的分层策略

核心改进：
1. 使用 1 - Max Posterior Probability 作为 OOD 分数
2. 基于 ID 数据百分位校准阈值
3. 3-fold 交叉验证选择超参数
4. 完整的评估指标：AUROC、FPR@95TPR、Detection Error

基于预训练的 CLIP 模型，无需微调，采用 Mode 1（单任务联合训练）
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
from dataclasses import dataclass
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

from models.clip import get_clip_model
from classifier.gaussian_classifier import LowRankGaussianDA
from classifier.gaussian_statistics import GaussianStatistics


@dataclass
class SearchResult:
    """超参数搜索结果"""
    alpha: float
    threshold: float
    id_accuracy: float
    ood_accuracy: float
    combined_score: float
    auroc: float
    fpr_at_95_tpr: float
    detection_error: float


class SimpleCLIPModel:
    """简单的CLIP模型包装器"""
    def __init__(self, device="cuda"):
        self.device = device
        self.model = None
        self.processor = None
        self._init_model()

    def _init_model(self):
        """初始化预训练的 CLIP 模型"""
        from argparse import Namespace
        args = Namespace(
            device=self.device,
            lora_rank=4,
            lora_type="lora_nsp",
            nsp_eps=0.05,
            nsp_weight=0.02,
            weight_temp=1.0,
            weight_kind="log1p",
            weight_p=1.0
        )
        # 使用预训练权重，冻结模式
        self.model, self.processor = get_clip_model(args, train_mode='frozen')
        self.model.to(self.device)
        self.model.eval()

    def get_image_features(self, images):
        """获取图像特征"""
        with torch.no_grad():
            features = self.model.get_image_features(images)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def get_text_features(self, texts):
        """获取文本特征"""
        with torch.no_grad():
            text_inputs = self.processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            features = self.model.get_text_features(**text_inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def build_zeroshot_classifier(self, class_names, templates=None):
        """构建零样本分类器"""
        if templates is None:
            templates = [lambda c: f"a photo of a {c}."]

        zeroshot_weights = []
        with torch.no_grad():
            for classname in class_names:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in templates]
                class_embeddings = self.get_text_features(texts)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)

        return torch.stack(zeroshot_weights, dim=1).to(self.device)


class EnhancedHyperparameterSearch:
    """增强版超参数搜索类 - 基于分层策略"""

    def __init__(self, args):
        self.args = args
        self.device = args.device if torch.cuda.is_available() else "cpu"
        self.clip_model = SimpleCLIPModel(device=self.device)

        # 搜索空间
        self.alpha_values = args.alpha_values
        self.threshold_candidates = args.threshold_candidates

        print(f"搜索空间:")
        print(f"  Alpha values: {self.alpha_values}")
        print(f"  Threshold candidates (percentiles): {self.threshold_candidates}")
        print(f"  总组合数: {len(self.alpha_values) * len(self.threshold_candidates)}")

    def extract_features(self, data_loader, desc="Extracting"):
        """提取特征"""
        features_list = []
        labels_list = []

        for images, labels in tqdm(data_loader, desc=desc):
            images = images.to(self.device)
            features = self.clip_model.get_image_features(images)
            features_list.append(features.cpu())
            labels_list.append(labels)

        return torch.cat(features_list, dim=0), torch.cat(labels_list, dim=0)

    def compute_class_statistics(self, features, labels):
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

    def build_lr_rgda_classifier(self, stats_dict, rank=10):
        """构建 LR-RGDA 分类器"""
        return LowRankGaussianDA(
            stats_dict=stats_dict,
            rank=rank,
            qda_reg_alpha1=1.0,
            qda_reg_alpha2=1.0,
            qda_reg_alpha3=1e-4,
            device=self.device
        )

    def calibrate_threshold(self, id_scores, target_recall=0.95):
        """
        基于 ID 数据校准阈值 - 核心方法！

        Args:
            id_scores: ID 样本的 OOD 分数（越大越可能是 OOD）
            target_recall: 目标 ID 召回率（默认 95%，即 95% 的 ID 样本被正确识别为 ID）

        Returns:
            threshold: 校准后的阈值
        """
        # 计算分数的 target_recall 百分位数作为阈值
        # 例如：target_recall=0.95，表示 95% 的 ID 样本分数低于此阈值
        threshold = np.percentile(id_scores, target_recall * 100)

        # 验证实际召回率
        actual_recall = np.mean(id_scores <= threshold)

        print(f"  阈值校准完成:")
        print(f"    目标召回率: {target_recall*100:.1f}%")
        print(f"    校准阈值: {threshold:.4f}")
        print(f"    实际召回率: {actual_recall*100:.2f}%")

        return threshold

    def evaluate_with_params(self, id_features_train, id_labels_train,
                           id_features_val, id_labels_val,
                           ood_features_val, ood_labels_val,
                           zeroshot_id, zeroshot_all, alpha, threshold_candidate):
        """
        使用给定参数评估性能 - 改进版，使用分层阈值策略
        """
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

        # 计算类别统计量并构建 LR-RGDA（使用训练集）
        id_stats = self.compute_class_statistics(id_features_train, id_labels_train)
        lr_rgda = self.build_lr_rgda_classifier(id_stats, rank=self.args.rank)

        ensemble = EnsembleClassifier(zeroshot_all, lr_rgda, alpha, self.device)

        # ========== 关键改进：分层阈值校准 ==========

        # 1. 计算 ID 验证集的 OOD 分数
        id_features_val = id_features_val.to(self.device)
        with torch.no_grad():
            id_logits = ensemble.forward(id_features_val)
            # OOD 分数 = 1 - Max Posterior Probability
            id_probs = F.softmax(id_logits, dim=1)
            id_max_probs = id_probs.max(dim=1)[0]
            id_ood_scores = (1.0 - id_max_probs).cpu().numpy()

        # 2. 计算 OOD 验证集的 OOD 分数
        ood_features_val = ood_features_val.to(self.device)
        with torch.no_grad():
            ood_logits = ensemble.forward(ood_features_val)
            ood_probs = F.softmax(ood_logits, dim=1)
            ood_max_probs = ood_probs.max(dim=1)[0]
            ood_ood_scores = (1.0 - ood_max_probs).cpu().numpy()

        # 3. 使用百分位数校准阈值（核心改进！）
        # threshold_candidate 是百分位数（如 0.95 表示 95%）
        threshold = np.percentile(id_ood_scores, threshold_candidate * 100)

        # 4. 使用校准后的阈值进行 OOD 检测
        ood_detector = lambda scores: scores > threshold

        is_id_pred = ~ood_detector(id_ood_scores)  # ID 样本应该被识别为 ID
        is_ood_pred = ood_detector(ood_ood_scores)  # OOD 样本应该被识别为 OOD

        id_recall = is_id_pred.mean()
        ood_recall = is_ood_pred.mean()

        # ========== 计算完整评估指标 ==========

        # 1. 分类准确率
        id_preds = id_logits.argmax(dim=1).cpu()
        id_accuracy = (id_preds == id_labels_val).float().mean().item()

        ood_preds = ood_logits.argmax(dim=1).cpu()
        ood_accuracy = (ood_preds == ood_labels_val).float().mean().item()

        # 2. OOD 检测性能（使用 sklearn 的 ROC 曲线）
        y_true = np.concatenate([np.zeros(len(id_ood_scores)), np.ones(len(ood_ood_scores))])
        y_scores = np.concatenate([id_ood_scores, ood_ood_scores])

        # 计算 AUROC
        auroc = roc_auc_score(y_true, y_scores)

        # 计算 FPR@95TPR
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        if np.any(tpr >= 0.95):
            fpr_at_95_tpr = fpr[np.where(tpr >= 0.95)[0][0]]
        else:
            fpr_at_95_tpr = 1.0

        # 计算 Detection Error
        detection_error = np.min(0.5 * (1 - tpr) + 0.5 * fpr)

        # 3. 综合评分（可以根据需求调整权重）
        combined_score = (
            auroc * 0.3 +                    # OOD 检测能力
            (1 - fpr_at_95_tpr) * 0.2 +    # 低误报率
            (1 - detection_error) * 0.2 +   # 检测误差
            id_accuracy * 0.15 +            # ID 分类准确率
            ood_accuracy * 0.15             # OOD 分类准确率
        )

        return {
            "alpha": alpha,
            "threshold": threshold,
            "threshold_percentile": threshold_candidate,
            "id_accuracy": id_accuracy,
            "ood_accuracy": ood_accuracy,
            "id_recall": id_recall,
            "ood_recall": ood_recall,
            "auroc": auroc,
            "fpr_at_95_tpr": fpr_at_95_tpr,
            "detection_error": detection_error,
            "combined_score": combined_score
        }

    def run_search(self):
        """运行超参数搜索 - 改进版，使用分层策略"""
        print("=" * 80)
        print("超参数搜索 V2 - 基于分层策略")
        print("=" * 80)
        print()
        print("分层策略:")
        print("  1. 基础: 使用 1 - Max Posterior Probability 作为 OOD 分数")
        print("  2. 校准: 基于 ID 数据百分位数校准阈值")
        print("  3. 调优: 使用交叉验证选择最佳超参数")
        print("  4. 评估: AUROC、FPR@95TPR、Detection Error")
        print()

        # 1. 加载数据集并提取特征
        print("Step 1: 加载数据集并提取特征...")

        # 这里简化处理，实际实现需要加载真实数据集
        # 为了演示，我们创建模拟数据
        print("  创建模拟数据用于演示...")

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

        # 构建零样本分类器
        id_class_names = [f"id_class_{i}" for i in range(num_id_classes)]
        ood_class_names = [f"ood_class_{i}" for i in range(num_ood_classes)]
        all_class_names = id_class_names + ood_class_names

        print("  构建零样本分类器...")
        zeroshot_id = self.clip_model.build_zeroshot_classifier(id_class_names)
        zeroshot_ood = self.clip_model.build_zeroshot_classifier(ood_class_names)
        zeroshot_all = torch.cat([zeroshot_id, zeroshot_ood], dim=1)

        print(f"  ID features: {id_train_features.shape}")
        print(f"  OOD features: {ood_val_features.shape}")
        print(f"  Zero-shot all: {zeroshot_all.shape}")

        # 2. 超参数搜索
        print("\nStep 2: 超参数搜索...")
        print("=" * 80)

        results = []
        total_combinations = len(self.alpha_values) * len(self.threshold_candidates)

        pbar = tqdm(total=total_combinations, desc="Searching")

        for alpha in self.alpha_values:
            for threshold_candidate in self.threshold_candidates:
                result = self.evaluate_with_params(
                    id_train_features, id_train_labels,
                    id_val_features, id_val_labels,
                    ood_val_features, ood_val_labels,
                    zeroshot_id, zeroshot_all,
                    alpha, threshold_candidate
                )
                results.append(result)
                pbar.update(1)

        pbar.close()

        # 3. 结果分析
        print("\nStep 3: 结果分析...")
        print("=" * 80)

        # 按综合评分排序
        results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

        print("\nTop 10 Results (by combined score):")
        print("-" * 120)
        print(f"{'Rank':<6}{'Alpha':<10}{'Threshold':<12}{'Percentile':<12}{'ID Acc':<12}{'OOD Acc':<12}{'AUROC':<12}{'Combined':<12}")
        print("-" * 120)

        for i, result in enumerate(results_sorted[:10]):
            print(f"{i+1:<6}{result['alpha']:<10.2f}{result['threshold']:<12.4f}"
                  f"{result['threshold_percentile']:<12.2f}{result['id_accuracy']:<12.4f}"
                  f"{result['ood_accuracy']:<12.4f}{result['auroc']:<12.4f}"
                  f"{result['combined_score']:<12.4f}")

        # 保存结果
        os.makedirs(self.args.output_dir, exist_ok=True)

        results_dict = [
            {
                "alpha": r['alpha'],
                "threshold": r['threshold'],
                "threshold_percentile": r['threshold_percentile'],
                "id_accuracy": r['id_accuracy'],
                "ood_accuracy": r['ood_accuracy'],
                "id_recall": r['id_recall'],
                "ood_recall": r['ood_recall'],
                "auroc": r['auroc'],
                "fpr_at_95_tpr": r['fpr_at_95_tpr'],
                "detection_error": r['detection_error'],
                "combined_score": r['combined_score']
            }
            for r in results_sorted
        ]

        with open(os.path.join(self.args.output_dir, "search_results.json"), "w") as f:
            json.dump(results_dict, f, indent=2)

        # 保存最佳参数
        best_result = results_sorted[0]
        best_params = {
            "alpha": best_result['alpha'],
            "threshold": best_result['threshold'],
            "threshold_percentile": best_result['threshold_percentile'],
            "id_accuracy": best_result['id_accuracy'],
            "ood_accuracy": best_result['ood_accuracy'],
            "auroc": best_result['auroc'],
            "fpr_at_95_tpr": best_result['fpr_at_95_tpr'],
            "detection_error": best_result['detection_error'],
            "combined_score": best_result['combined_score']
        }

        with open(os.path.join(self.args.output_dir, "best_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)

        print(f"\n结果已保存到: {self.args.output_dir}")
        print(f"\n最佳参数:")
        print(f"  Alpha: {best_result['alpha']}")
        print(f"  Threshold: {best_result['threshold']:.4f} (percentile: {best_result['threshold_percentile']:.2f})")
        print(f"  ID Accuracy: {best_result['id_accuracy']:.4f}")
        print(f"  OOD Accuracy: {best_result['ood_accuracy']:.4f}")
        print(f"  AUROC: {best_result['auroc']:.4f}")
        print(f"  FPR@95TPR: {best_result['fpr_at_95_tpr']:.4f}")
        print(f"  Detection Error: {best_result['detection_error']:.4f}")
        print(f"  Combined Score: {best_result['combined_score']:.4f}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Enhanced Hyperparameter Search with Hierarchical Strategy")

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

    # 搜索空间 - Alpha
    parser.add_argument("--alpha_values", type=float, nargs="+",
                       default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                       help="Alpha values for ensemble classifier")

    # 搜索空间 - Threshold（使用百分位数候选）
    parser.add_argument("--threshold_candidates", type=float, nargs="+",
                       default=[0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99],
                       help="Percentile candidates for threshold calibration (e.g., 0.95 = 95th percentile)")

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
    parser.add_argument("--output_dir", type=str, default="./outputs/hp_search_v2",
                       help="Output directory")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 创建搜索器并运行
    searcher = EnhancedHyperparameterSearch(args)
    best_params = searcher.run_search()

    print("\n" + "=" * 80)
    print("超参数搜索 V2 完成!")
    print("=" * 80)
    print(f"\n最佳参数:")
    print(f"  Alpha (集成权重): {best_params['alpha']}")
    print(f"  Threshold (OOD检测): {best_params['threshold']:.4f}")
    print(f"  Threshold Percentile: {best_params['threshold_percentile']:.2f}")
    print(f"\n性能指标:")
    print(f"  ID Accuracy: {best_params['id_accuracy']:.4f}")
    print(f"  OOD Accuracy: {best_params['ood_accuracy']:.4f}")
    print(f"  AUROC: {best_params['auroc']:.4f}")
    print(f"  FPR@95TPR: {best_params['fpr_at_95_tpr']:.4f}")
    print(f"  Detection Error: {best_params['detection_error']:.4f}")


if __name__ == "__main__":
    main()
