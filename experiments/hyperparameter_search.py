#!/usr/bin/env python3
"""
超参数搜索脚本 - 用于优化 OOD 检测阈值和集成分类器 alpha 值

基于预训练的 CLIP 模型，无需微调，直接进行超参数搜索。
采用 Mode 1（单任务联合训练），将数据集分为 ID 和 OOD，
从训练集中划分训练集和验证集进行交叉验证。

使用示例:
    python hyperparameter_search.py \
        --id_datasets caltech101 flowers oxford_pets \
        --ood_datasets dtd eurosat \
        --data_root /path/to/data \
        --output_dir ./outputs/hp_search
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
import itertools

from configs import ExperimentConfig, create_mode1_config
from pipelines import TaskContext, ModelState, StatsCache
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
    id_recall: float
    ood_recall: float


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
        # 使用预训练权重，不训练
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


class HyperparameterSearch:
    """超参数搜索类"""

    def __init__(self, args):
        self.args = args
        self.device = args.device if torch.cuda.is_available() else "cpu"

        # 初始化 CLIP 模型（预训练，不微调）
        print("Initializing CLIP model...")
        self.clip_model = SimpleCLIPModel(device=self.device)

        # 搜索空间
        self.alpha_values = np.arange(args.alpha_min, args.alpha_max + args.alpha_step, args.alpha_step)
        self.threshold_values = np.arange(args.threshold_min, args.threshold_max + args.threshold_step, args.threshold_step)

        print(f"Search space:")
        print(f"  Alpha values: {self.alpha_values}")
        print(f"  Threshold values: {self.threshold_values}")
        print(f"  Total combinations: {len(self.alpha_values) * len(self.threshold_values)}")

    def load_dataset(self, dataset_name, split="train"):
        """加载数据集"""
        from utils_data import get_xtail_trainloader, get_transforms, get_xtail_testloader

        data_root = self.args.data_root
        transform = get_transforms(split=split)

        if split == "train":
            # 使用训练集
            loader = get_xtail_trainloader(
                dataset_name=dataset_name,
                data_root=data_root,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers,
                num_shots=self.args.num_shots,
                transform=transform
            )
        else:
            # 使用测试集
            loader = get_xtail_testloader(
                dataset_name=dataset_name,
                data_root=data_root,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers,
                transform=transform,
                max_num_per_dataset=self.args.max_num_per_dataset
            )

        return loader

    def collect_features_and_labels(self, data_loader, desc="Collecting"):
        """收集特征和标签"""
        features_list = []
        labels_list = []

        for images, labels in tqdm(data_loader, desc=desc):
            images = images.to(self.device)
            features = self.clip_model.get_image_features(images)
            features_list.append(features.cpu())
            labels_list.append(labels)

        all_features = torch.cat(features_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)

        return all_features, all_labels

    def compute_class_statistics(self, features, labels, class_names):
        """计算类别统计量"""
        unique_labels = torch.unique(labels)
        stats_dict = {}

        for label in unique_labels:
            label = label.item()
            mask = labels == label
            class_features = features[mask]

            mean = class_features.mean(dim=0)
            cov = torch.cov(class_features.T)

            # 添加正则化确保协方差矩阵正定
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

    def evaluate_with_params(self, id_features, id_labels, ood_features, ood_labels,
                            zeroshot_id, zeroshot_all, lr_rgda, alpha, threshold):
        """使用给定参数评估性能"""
        # 构建集成分类器
        class EnsembleClassifier:
            def __init__(self, zeroshot_all, lr_rgda, alpha, device):
                self.zeroshot_all = zeroshot_all.to(device)
                self.lr_rgda = lr_rgda
                self.alpha = alpha
                self.device = device
                self.num_id_classes = lr_rgda.num_classes if hasattr(lr_rgda, 'num_classes') else zeroshot_all.shape[1]

            def forward(self, x):
                # Zero-shot logits: 全类别
                zs_logits = torch.matmul(x, self.zeroshot_all)

                # LR-RGDA logits: 仅ID类别
                lr_logits_id = self.lr_rgda(x)

                # 将LR-RGDA logits扩展到全类别
                batch_size = x.shape[0]
                total_classes = zs_logits.shape[1]
                lr_logits_full = torch.zeros(batch_size, total_classes, device=self.device)
                lr_logits_full[:, :self.num_id_classes] = lr_logits_id

                # 集成
                ensemble_logits = zs_logits + self.alpha * lr_logits_full
                return ensemble_logits

        ensemble = EnsembleClassifier(zeroshot_all, lr_rgda, alpha, self.device)

        # OOD 检测器
        class OODDetector:
            def __init__(self, classifier, threshold):
                self.classifier = classifier
                self.threshold = threshold

            def is_id(self, x):
                with torch.no_grad():
                    logits = self.classifier(x)
                    max_logits = logits.max(dim=1)[0]
                    return max_logits > self.threshold

        ood_detector = OODDetector(lr_rgda, threshold)

        # 评估 ID 性能
        id_features = id_features.to(self.device)
        with torch.no_grad():
            id_logits = ensemble.forward(id_features)
            id_preds = id_logits.argmax(dim=1)
            id_correct = (id_preds == id_labels.to(self.device)).sum().item()
            id_accuracy = id_correct / len(id_labels)

        # 评估 OOD 性能（使用零样本分类器）
        ood_features = ood_features.to(self.device)
        with torch.no_grad():
            # OOD 样本使用零样本分类器
            ood_zs_logits = torch.matmul(ood_features, zeroshot_all)
            ood_preds = ood_zs_logits.argmax(dim=1)
            ood_correct = (ood_preds == ood_labels.to(self.device)).sum().item()
            ood_accuracy = ood_correct / len(ood_labels)

        # 计算 ID 和 OOD 的召回率（用于评估 OOD 检测性能）
        with torch.no_grad():
            is_id_pred = ood_detector.is_id(id_features)
            id_recall = is_id_pred.float().mean().item()

            is_ood_pred = ~ood_detector.is_id(ood_features)
            ood_recall = is_ood_pred.float().mean().item()

        # 综合评分（可以自定义）
        combined_score = id_accuracy + ood_accuracy + id_recall + ood_recall

        return {
            "id_accuracy": id_accuracy,
            "ood_accuracy": ood_accuracy,
            "id_recall": id_recall,
            "ood_recall": ood_recall,
            "combined_score": combined_score
        }

    def run_search(self):
        """运行超参数搜索"""
        print("=" * 70)
        print("超参数搜索: OOD 检测阈值和集成分类器 Alpha")
        print("=" * 70)
        print()

        # 1. 加载数据集
        print("Step 1: 加载数据集...")
        id_loaders = []
        ood_loaders = []

        for dataset_name in self.args.id_datasets:
            loader = self.load_dataset(dataset_name, split="train")
            id_loaders.append(loader)
            print(f"  Loaded ID dataset: {dataset_name}")

        for dataset_name in self.args.ood_datasets:
            loader = self.load_dataset(dataset_name, split="train")
            ood_loaders.append(loader)
            print(f"  Loaded OOD dataset: {dataset_name}")

        # 2. 收集特征
        print("\nStep 2: 收集特征...")
        id_features_list = []
        id_labels_list = []
        id_class_names = []

        for i, loader in enumerate(id_loaders):
            features, labels = self.collect_features_and_labels(loader, desc=f"ID {i+1}/{len(id_loaders)}")
            id_features_list.append(features)
            id_labels_list.append(labels + len(id_class_names))  # 偏移标签
            id_class_names.extend([f"class_{len(id_class_names)+j}" for j in range(len(torch.unique(labels)))])

        id_features = torch.cat(id_features_list, dim=0)
        id_labels = torch.cat(id_labels_list, dim=0)

        ood_features_list = []
        ood_labels_list = []
        ood_class_names = []

        for i, loader in enumerate(ood_loaders):
            features, labels = self.collect_features_and_labels(loader, desc=f"OOD {i+1}/{len(ood_loaders)}")
            ood_features_list.append(features)
            ood_labels_list.append(labels + len(ood_class_names))  # 偏移标签
            ood_class_names.extend([f"ood_class_{len(ood_class_names)+j}" for j in range(len(torch.unique(labels)))])

        ood_features = torch.cat(ood_features_list, dim=0)
        ood_labels = torch.cat(ood_labels_list, dim=0)

        print(f"  ID features: {id_features.shape}, labels: {id_labels.shape}")
        print(f"  OOD features: {ood_features.shape}, labels: {ood_labels.shape}")

        # 3. 划分训练集和验证集
        print("\nStep 3: 划分训练集和验证集...")
        val_ratio = self.args.val_ratio

        # ID 数据集划分
        id_num_val = int(len(id_features) * val_ratio)
        id_indices = torch.randperm(len(id_features))
        id_train_indices = id_indices[id_num_val:]
        id_val_indices = id_indices[:id_num_val]

        id_features_train = id_features[id_train_indices]
        id_labels_train = id_labels[id_train_indices]
        id_features_val = id_features[id_val_indices]
        id_labels_val = id_labels[id_val_indices]

        # OOD 数据集划分
        ood_num_val = int(len(ood_features) * val_ratio)
        ood_indices = torch.randperm(len(ood_features))
        ood_train_indices = ood_indices[ood_num_val:]
        ood_val_indices = ood_indices[:ood_num_val]

        ood_features_train = ood_features[ood_train_indices]
        ood_labels_train = ood_labels[ood_train_indices]
        ood_features_val = ood_features[ood_val_indices]
        ood_labels_val = ood_labels[ood_val_indices]

        print(f"  ID train: {id_features_train.shape}, ID val: {id_features_val.shape}")
        print(f"  OOD train: {ood_features_train.shape}, OOD val: {ood_features_val.shape}")

        # 4. 构建零样本分类器
        print("\nStep 4: 构建零样本分类器...")
        zeroshot_id = self.clip_model.build_zeroshot_classifier(id_class_names)
        zeroshot_ood = self.clip_model.build_zeroshot_classifier(ood_class_names)
        zeroshot_all = torch.cat([zeroshot_id, zeroshot_ood], dim=1)

        print(f"  Zero-shot ID: {zeroshot_id.shape}")
        print(f"  Zero-shot OOD: {zeroshot_ood.shape}")
        print(f"  Zero-shot All: {zeroshot_all.shape}")

        # 5. 计算类别统计量并构建 LR-RGDA 分类器
        print("\nStep 5: 计算类别统计量并构建 LR-RGDA 分类器...")
        id_stats = self.compute_class_statistics(id_features_train, id_labels_train, id_class_names)
        lr_rgda = self.build_lr_rgda_classifier(id_stats, rank=self.args.rank)

        print(f"  ID class statistics: {len(id_stats)} classes")
        print(f"  LR-RGDA rank: {self.args.rank}")

        # 6. 超参数搜索
        print("\nStep 6: 开始超参数搜索...")
        results = []

        total_combinations = len(self.alpha_values) * len(self.threshold_values)
        pbar = tqdm(total=total_combinations, desc="Searching")

        for alpha in self.alpha_values:
            for threshold in self.threshold_values:
                result = self.evaluate_with_params(
                    id_features_val, id_labels_val,
                    ood_features_val, ood_labels_val,
                    zeroshot_id, zeroshot_all,
                    lr_rgda, alpha, threshold
                )
                results.append(result)
                pbar.update(1)

        pbar.close()

        # 7. 结果分析
        print("\nStep 7: 结果分析...")

        # 按综合评分排序
        results_sorted = sorted(results, key=lambda x: x.combined_score, reverse=True)

        print("\nTop 10 Results (by combined score):")
        print("-" * 100)
        print(f"{'Rank':<6}{'Alpha':<10}{'Threshold':<12}{'ID Acc':<12}{'OOD Acc':<12}{'Combined':<12}{'ID Recall':<12}{'OOD Recall':<12}")
        print("-" * 100)

        for i, result in enumerate(results_sorted[:10]):
            print(f"{i+1:<6}{result.alpha:<10.2f}{result.threshold:<12.2f}"
                  f"{result.id_accuracy:<12.4f}{result.ood_accuracy:<12.4f}"
                  f"{result.combined_score:<12.4f}{result.id_recall:<12.4f}"
                  f"{result.ood_recall:<12.4f}")

        # 保存结果
        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        results_dict = [
            {
                "alpha": r.alpha,
                "threshold": r.threshold,
                "id_accuracy": r.id_accuracy,
                "ood_accuracy": r.ood_accuracy,
                "combined_score": r.combined_score,
                "id_recall": r.id_recall,
                "ood_recall": r.ood_recall
            }
            for r in results
        ]

        with open(os.path.join(output_dir, "search_results.json"), "w") as f:
            json.dump(results_dict, f, indent=2)

        # 保存最佳参数
        best_result = results_sorted[0]
        best_params = {
            "alpha": best_result.alpha,
            "threshold": best_result.threshold,
            "id_accuracy": best_result.id_accuracy,
            "ood_accuracy": best_result.ood_accuracy,
            "combined_score": best_result.combined_score,
            "id_recall": best_result.id_recall,
            "ood_recall": best_result.ood_recall
        }

        with open(os.path.join(output_dir, "best_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)

        print(f"\nResults saved to: {output_dir}")
        print(f"\nBest parameters:")
        print(f"  Alpha: {best_result.alpha}")
        print(f"  Threshold: {best_result.threshold}")
        print(f"  ID Accuracy: {best_result.id_accuracy:.4f}")
        print(f"  OOD Accuracy: {best_result.ood_accuracy:.4f}")
        print(f"  Combined Score: {best_result.combined_score:.4f}")

        return best_params


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Hyperparameter Search for OOD Detection and Ensemble Classifier")

    # 数据集配置
    parser.add_argument("--id_datasets", type=str, nargs="+",
                       default=["caltech101", "flowers", "oxford_pets"],
                       help="ID datasets for training/evaluation")
    parser.add_argument("--ood_datasets", type=str, nargs="+",
                       default=["dtd", "eurosat"],
                       help="OOD datasets for evaluation only")
    parser.add_argument("--data_root", type=str,
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="Root directory of datasets")

    # 搜索空间
    parser.add_argument("--alpha_min", type=float, default=0.0,
                       help="Minimum alpha value for ensemble classifier")
    parser.add_argument("--alpha_max", type=float, default=1.0,
                       help="Maximum alpha value for ensemble classifier")
    parser.add_argument("--alpha_step", type=float, default=0.1,
                       help="Step size for alpha search")
    parser.add_argument("--threshold_min", type=float, default=0.0,
                       help="Minimum threshold value for OOD detection")
    parser.add_argument("--threshold_max", type=float, default=3.0,
                       help="Maximum threshold value for OOD detection")
    parser.add_argument("--threshold_step", type=float, default=0.1,
                       help="Step size for threshold search")

    # 其他参数
    parser.add_argument("--val_ratio", type=float, default=0.2,
                       help="Validation set ratio")
    parser.add_argument("--rank", type=int, default=10,
                       help="Rank for LR-RGDA classifier")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size for feature extraction")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    parser.add_argument("--num_shots", type=int, default=16,
                       help="Number of shots for few-shot learning")
    parser.add_argument("--max_num_per_dataset", type=int, default=1000,
                       help="Maximum number of samples per dataset for evaluation")
    parser.add_argument("--output_dir", type=str, default="./outputs/hp_search",
                       help="Output directory for search results")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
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
    searcher = HyperparameterSearch(args)
    best_params = searcher.run_search()

    print("\n" + "=" * 70)
    print("Hyperparameter Search Completed!")
    print("=" * 70)
    print(f"\nBest parameters found:")
    print(f"  Alpha (ensemble weight): {best_params['alpha']}")
    print(f"  Threshold (OOD detection): {best_params['threshold']}")
    print(f"\nPerformance:")
    print(f"  ID Accuracy: {best_params['id_accuracy']:.4f}")
    print(f"  OOD Accuracy: {best_params['ood_accuracy']:.4f}")
    print(f"  Combined Score: {best_params['combined_score']:.4f}")


if __name__ == "__main__":
    main()
