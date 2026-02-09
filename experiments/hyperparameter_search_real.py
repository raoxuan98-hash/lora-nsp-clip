#!/usr/bin/env python3
"""
超参数搜索脚本 - 使用真实数据

基于分层策略：
1. 基础: 使用 1 - Max Posterior Probability 作为 OOD 分数
2. 校准: 基于 ID 数据百分位校准阈值
3. 调优: 遍历超参数空间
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

import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, ConcatDataset

from models.clip import get_clip_model
from models.utils import feature_distillation_loss, cross_modal_distillation_loss
from classifier.gaussian_classifier import LowRankGaussianDA
from classifier.gaussian_statistics import GaussianStatistics
from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset, MergedReferenceDataset


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Hyperparameter Search with Real Data")

    # 数据集配置（与 demo_ood.ipynb 一致）
    parser.add_argument("--id_datasets", type=str, nargs="+",
                       default=["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"],
                       help="ID datasets")
    parser.add_argument("--ood_datasets", type=str, nargs="+",
                       default=["dtd", "eurosat", "mnist", "sun397"],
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
    parser.add_argument("--output_dir", type=str, default="./outputs/hp_search_real",
                       help="Output directory")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # 微调参数（与 demo_ood.ipynb 一致）
    parser.add_argument("--finetune", action="store_true",
                       help="是否进行 LoRA 微调")
    parser.add_argument("--iterations", type=int, default=500,
                       help="微调迭代次数")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="微调学习率")
    parser.add_argument("--weight_decay", type=float, default=3e-5,
                       help="权重衰减")
    parser.add_argument("--lora_rank", type=int, default=4,
                       help="LoRA rank")
    parser.add_argument("--lora_type", type=str, default="lora_nsp",
                       help="LoRA 类型")
    parser.add_argument("--nsp_eps", type=float, default=0.05,
                       help="NSP epsilon")
    parser.add_argument("--nsp_weight", type=float, default=0.02,
                       help="NSP weight")
    parser.add_argument("--fd_weight", type=float, default=1.0,
                       help="特征蒸馏权重")
    parser.add_argument("--cd_weight", type=float, default=1.0,
                       help="跨模态蒸馏权重")
    parser.add_argument("--reference_dataset", type=str, default="flickr8k",
                       help="参考数据集用于蒸馏 (None 表示不使用)")

    return parser.parse_args()


class SimpleCLIPModel:
    """CLIP模型包装器，支持微调和特征提取"""
    def __init__(self, device="cuda", args=None):
        self.device = device
        self.args = args
        self.model = None
        self.processor = None
        self.model_pretrain = None  # 用于蒸馏的预训练模型
        self._init_model()

    def _init_model(self):
        """初始化 CLIP 模型"""
        from argparse import Namespace
        
        if self.args is None:
            # 默认使用 frozen 模式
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
            train_mode = 'frozen'
        else:
            args = self.args
            train_mode = 'lora' if args.finetune else 'frozen'
        
        # 初始化主模型
        self.model, self.processor = get_clip_model(args, train_mode=train_mode)
        self.model.to(self.device)
        
        # 如果需要微调，初始化预训练模型用于蒸馏
        if self.args and self.args.finetune and (self.args.fd_weight > 0 or self.args.cd_weight > 0):
            self.model_pretrain, _ = get_clip_model(args, train_mode='frozen')
            self.model_pretrain.to(self.device)
            self.model_pretrain.eval()
        
        self.model.eval()
        print(f"CLIP model initialized on {self.device} (mode: {train_mode})")

    def get_image_features(self, images):
        """获取图像特征"""
        with torch.no_grad():
            features = self.model.get_image_features(images)
            features = features / features.norm(dim=-1, keepdim=True)
        return features
    
    def get_text_features(self, texts):
        """获取文本特征"""
        with torch.no_grad():
            text_inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            features = self.model.get_text_features(**text_inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return features
    
    def train_mode(self):
        """设置训练模式"""
        if self.args and self.args.finetune:
            self.model.train()
            # 确保 text encoder 等其他部分保持 eval
            if hasattr(self.model, 'text_model'):
                self.model.text_model.eval()
    
    def eval_mode(self):
        """设置评估模式"""
        self.model.eval()


class HyperparameterSearch:
    """超参数搜索类"""

    def __init__(self, args):
        self.args = args
        self.device = args.device if torch.cuda.is_available() else "cpu"
        self.clip_model = SimpleCLIPModel(device=self.device, args=args)

    def load_reference_data(self, transform):
        """加载参考数据集用于蒸馏"""
        if not self.args.reference_dataset or self.args.reference_dataset == "None":
            return None
        
        print(f"\n加载参考数据集: {self.args.reference_dataset}")
        try:
            if self.args.reference_dataset == "flickr8k":
                ref_dataset_obj = Flickr8kDataset(root="/data1/open_datasets/flickr8k/")
                raw_ref_loader = ref_dataset_obj.return_loader(
                    batch_size=self.args.batch_size, 
                    shuffle=False, 
                    num_workers=self.args.num_workers
                )
                
                # 缓存 Teacher 特征
                cached_imgs, cached_t_img_feats, cached_t_txt_feats = [], [], []
                with torch.no_grad():
                    for imgs, txts in tqdm(raw_ref_loader, desc="Caching Reference Data"):
                        imgs = imgs.to(self.device)
                        t_img_feat = self.clip_model.model_pretrain.get_image_features(imgs)
                        t_img_feat = t_img_feat / t_img_feat.norm(dim=-1, keepdim=True)
                        
                        text_inputs = self.clip_model.processor(text=txts, return_tensors="pt", padding=True, truncation=True)
                        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                        t_txt_feat = self.clip_model.model_pretrain.get_text_features(**text_inputs)
                        t_txt_feat = t_txt_feat / t_txt_feat.norm(dim=-1, keepdim=True)
                        
                        cached_imgs.append(imgs.cpu())
                        cached_t_img_feats.append(t_img_feat.cpu())
                        cached_t_txt_feats.append(t_txt_feat.cpu())
                
                ref_loader = MergedReferenceDataset(
                    torch.cat(cached_imgs),
                    torch.cat(cached_t_img_feats),
                    torch.cat(cached_t_txt_feats)
                ).return_loader(batch_size=self.args.batch_size, shuffle=True, num_workers=self.args.num_workers)
                
                print(f"参考数据集加载完成，共 {len(cached_imgs) * self.args.batch_size} 个样本")
                return ref_loader
            else:
                return None
        except Exception as e:
            print(f"加载参考数据集失败: {e}")
            return None

    def finetune_model(self):
        """使用 LoRA 微调 CLIP 模型"""
        if not self.args.finetune:
            print("\n跳过微调，使用预训练模型")
            return
        
        print("\n" + "=" * 60)
        print("Step 0: LoRA 微调 CLIP 模型")
        print("=" * 60)
        
        # 设置随机种子
        import random
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.args.seed)
        
        # 加载 ID 数据集
        transform, _ = get_transforms(self.args.id_datasets[0])
        
        # 合并所有 ID 数据集
        all_datasets = []
        for dataset_name in self.args.id_datasets:
            loader, _, _, class_names = get_xtail_trainloader(
                root=self.args.data_root,
                dataset_name=dataset_name,
                transform_train=transform,
                transform_test=None,
                num_shots=self.args.num_shots,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers
            )
            # 从 loader 获取 dataset
            all_datasets.append(loader.dataset)
        
        # 合并数据集
        merged_dataset = ConcatDataset(all_datasets)
        train_loader = DataLoader(
            merged_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=True, 
            num_workers=self.args.num_workers
        )
        
        # 加载参考数据集
        ref_loader = self.load_reference_data(transform)
        
        # 准备优化器
        params = self.clip_model.model.vision_model.get_params()
        optimizer = optim.AdamW(params, self.args.lr, weight_decay=self.args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.args.iterations, eta_min=self.args.lr/3)
        
        # 训练循环
        self.clip_model.train_mode()
        iteration = 0
        
        print(f"\n开始微调，共 {self.args.iterations} 次迭代...")
        
        while iteration < self.args.iterations:
            for imgs, _ in train_loader:
                if iteration >= self.args.iterations:
                    break
                
                imgs = imgs.to(self.device)
                
                # 前向传播 - 学生模型
                s_img_feat = self.clip_model.model.get_image_features(imgs)
                s_img_feat = s_img_feat / s_img_feat.norm(dim=-1, keepdim=True)
                
                # 计算对比损失（简化版本，使用监督信号）
                with torch.no_grad():
                    t_img_feat = self.clip_model.model_pretrain.get_image_features(imgs)
                    t_img_feat = t_img_feat / t_img_feat.norm(dim=-1, keepdim=True)
                
                # 特征蒸馏损失
                loss_fd = feature_distillation_loss(s_img_feat, t_img_feat)
                
                # 如果有参考数据集，计算跨模态蒸馏损失
                loss_cd = torch.tensor(0.0, device=self.device)
                if ref_loader is not None:
                    try:
                        ref_batch = next(iter(ref_loader))
                        ref_imgs, ref_t_img, ref_t_txt = ref_batch
                        ref_imgs = ref_imgs.to(self.device)
                        ref_t_img = ref_t_img.to(self.device)
                        ref_t_txt = ref_t_txt.to(self.device)
                        
                        s_img_feat_ref = self.clip_model.model.get_image_features(ref_imgs)
                        s_img_feat_ref = s_img_feat_ref / s_img_feat_ref.norm(dim=-1, keepdim=True)
                        
                        loss_cd = cross_modal_distillation_loss(
                            s_img_feat_ref, ref_t_img, ref_t_txt
                        )
                    except:
                        pass
                
                # 总损失
                loss = self.args.fd_weight * loss_fd + self.args.cd_weight * loss_cd
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                # 打印进度
                if (iteration + 1) % 100 == 0:
                    print(f"  Iteration {iteration + 1}/{self.args.iterations}, Loss: {loss.item():.4f}")
                
                iteration += 1
        
        self.clip_model.eval_mode()
        print("\n微调完成！")

    def load_data(self):
        """加载数据集"""
        print("\n" + "=" * 60)
        print("加载数据集")
        print("=" * 60)
        print()

        transform, _ = get_transforms(self.args.id_datasets[0])

        # 加载 ID 数据集
        id_all_features = []
        id_all_labels = []
        label_offset = 0

        for dataset_name in self.args.id_datasets:
            print(f"加载 ID 数据集: {dataset_name}")
            loader, _, _, class_names = get_xtail_trainloader(
                root=self.args.data_root,
                dataset_name=dataset_name,
                transform_train=transform,
                transform_test=None,
                num_shots=self.args.num_shots,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers
            )

            features_list = []
            labels_list = []

            for images, labels in tqdm(loader, desc=f"Extracting {dataset_name}"):
                images = images.to(self.device)
                features = self.clip_model.get_image_features(images)
                features_list.append(features.cpu())
                labels_list.append(labels + label_offset)

            dataset_features = torch.cat(features_list)
            dataset_labels = torch.cat(labels_list)

            id_all_features.append(dataset_features)
            id_all_labels.append(dataset_labels)

            label_offset += len(class_names)
            print(f"  样本数: {len(dataset_features)}, 类别数: {len(class_names)}")

        # 合并所有 ID 数据
        id_all_features = torch.cat(id_all_features)
        id_all_labels = torch.cat(id_all_labels)

        # 划分训练/验证集
        num_samples = len(id_all_features)
        num_val = int(num_samples * self.args.val_ratio)

        indices = torch.randperm(num_samples)
        train_indices = indices[num_val:]
        val_indices = indices[:num_val]

        id_train_features = id_all_features[train_indices]
        id_train_labels = id_all_labels[train_indices]
        id_val_features = id_all_features[val_indices]
        id_val_labels = id_all_labels[val_indices]

        print(f"\nID 数据集划分:")
        print(f"  训练集: {len(id_train_features)} 样本")
        print(f"  验证集: {len(id_val_features)} 样本")

        # 加载 OOD 数据集
        ood_val_features = []
        ood_val_labels = []
        label_offset = 0

        for dataset_name in self.args.ood_datasets:
            print(f"\n加载 OOD 数据集: {dataset_name}")
            loader, _, _, class_names = get_xtail_trainloader(
                root=self.args.data_root,
                dataset_name=dataset_name,
                transform_train=transform,
                transform_test=None,
                num_shots=self.args.num_shots,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers
            )

            features_list = []
            labels_list = []

            for images, labels in tqdm(loader, desc=f"Extracting {dataset_name}"):
                images = images.to(self.device)
                features = self.clip_model.get_image_features(images)
                features_list.append(features.cpu())
                labels_list.append(labels + label_offset)

            dataset_features = torch.cat(features_list)
            dataset_labels = torch.cat(labels_list)

            ood_val_features.append(dataset_features)
            ood_val_labels.append(dataset_labels)

            label_offset += len(class_names)
            print(f"  样本数: {len(dataset_features)}, 类别数: {len(class_names)}")

        # 合并所有 OOD 数据
        ood_val_features = torch.cat(ood_val_features)
        ood_val_labels = torch.cat(ood_val_labels)

        print(f"\nOOD 验证集: {len(ood_val_features)} 样本")

        return {
            "id_train": (id_train_features, id_train_labels),
            "id_val": (id_val_features, id_val_labels),
            "ood_val": (ood_val_features, ood_val_labels),
            "num_id_classes": label_offset
        }

    def build_zeroshot_classifier(self, class_names, templates=None):
        """构建零样本分类器"""
        if templates is None:
            templates = [lambda c: f"a photo of a {c}."]

        zeroshot_weights = []
        with torch.no_grad():
            for classname in class_names:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in templates]

                text_inputs = self.clip_model.processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )
                text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}

                class_embeddings = self.clip_model.model.get_text_features(**text_inputs)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)

        return torch.stack(zeroshot_weights, dim=1).to(self.device)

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

    def evaluate_params(self, data, zeroshot_all, alpha, threshold_pct):
        """评估给定参数的性能，支持根据OOD结果自适应调整分类器"""
        id_train_features, id_train_labels = data["id_train"]
        id_val_features, id_val_labels = data["id_val"]
        ood_val_features, ood_val_labels = data["ood_val"]

        # 构建 LR-RGDA 分类器
        id_stats = self.compute_class_statistics(id_train_features, id_train_labels)
        lr_rgda = LowRankGaussianDA(
            stats_dict=id_stats,
            rank=self.args.rank,
            qda_reg_alpha1=1.0,
            qda_reg_alpha2=1.0,
            qda_reg_alpha3=1e-4,
            device=self.device
        )

        # 集成分类器（用于 OOD 检测）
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

        ensemble = EnsembleClassifier(zeroshot_all, lr_rgda, alpha, self.device)

        # 计算 ID 验证集的 OOD 分数
        id_val_features = id_val_features.to(self.device)
        with torch.no_grad():
            id_logits = ensemble.forward(id_val_features)
            id_probs = F.softmax(id_logits, dim=1)
            id_max_probs = id_probs.max(dim=1)[0]
            id_ood_scores = (1.0 - id_max_probs).cpu().numpy()

        # 计算 OOD 验证集的 OOD 分数
        ood_val_features = ood_val_features.to(self.device)
        with torch.no_grad():
            ood_logits = ensemble.forward(ood_val_features)
            ood_probs = F.softmax(ood_logits, dim=1)
            ood_max_probs = ood_probs.max(dim=1)[0]
            ood_ood_scores = (1.0 - ood_max_probs).cpu().numpy()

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

        # ========== 自适应路由分类 ==========
        # ID样本 -> 使用微调模型（或集成分类器）
        # OOD样本 -> 回退到预训练模型（Zero-shot）
        
        # 生成 OOD 检测掩码
        id_is_ood = id_ood_scores > threshold  # True 表示被误判为 OOD
        ood_is_ood = ood_ood_scores > threshold  # True 表示正确检测为 OOD
        
        # ID 准确率：ID样本使用集成分类器
        id_preds = id_logits.argmax(dim=1).cpu()
        id_accuracy = (id_preds == id_val_labels).float().mean().item()
        
        # OOD 准确率：使用自适应路由
        # 对于被检测为 OOD 的样本，回退到预训练模型
        if self.args.finetune and hasattr(self.clip_model, 'model_pretrain'):
            # 使用预训练模型重新提取特征并分类
            with torch.no_grad():
                # 使用 zero-shot 分类器（基于预训练模型）
                ood_preds_adaptive = torch.zeros(len(ood_val_labels), dtype=torch.long)
                
                # 被检测为 OOD 的样本使用预训练模型
                ood_indices = np.where(ood_is_ood)[0]
                if len(ood_indices) > 0:
                    # 使用 zeroshot_all（基于预训练文本特征）直接分类
                    ood_feats_ood = ood_val_features[ood_indices]
                    zs_logits_ood = torch.matmul(ood_feats_ood, zeroshot_all)
                    ood_preds_adaptive[ood_indices] = zs_logits_ood.argmax(dim=1).cpu()
                
                # 被检测为 ID 的样本使用集成分类器
                id_indices = np.where(~ood_is_ood)[0]
                if len(id_indices) > 0:
                    ood_feats_id = ood_val_features[id_indices]
                    ensemble_logits_id = ensemble.forward(ood_feats_id)
                    ood_preds_adaptive[id_indices] = ensemble_logits_id.argmax(dim=1).cpu()
                
                ood_accuracy = (ood_preds_adaptive == ood_val_labels).float().mean().item()
        else:
            # 无微调时，直接使用集成分类器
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

    def run_search(self):
        """运行超参数搜索"""
        print("=" * 80)
        print("超参数搜索 - 使用真实数据")
        print("=" * 80)
        print()
        
        # Step 0: 微调模型（如果需要）
        self.finetune_model()

        # 加载数据
        print("\nStep 1: 加载数据集...")
        try:
            data = self.load_data()
        except Exception as e:
            print(f"加载真实数据失败: {e}")
            print("请确保数据集路径正确: {self.args.data_root}")
            print("使用 --test_mode 运行测试模式")
            return None

        # 构建零样本分类器
        print("\nStep 2: 构建零样本分类器...")
        # 获取实际的ID类别数量
        num_id_classes = len(torch.unique(data["id_train"][1]))
        num_ood_classes = len(torch.unique(data["ood_val"][1]))

        print(f"  ID类别数: {num_id_classes}, OOD类别数: {num_ood_classes}")

        # 分别为ID和OOD构建分类器
        id_class_names = [f"id_class_{i}" for i in range(num_id_classes)]
        ood_class_names = [f"ood_class_{i}" for i in range(num_ood_classes)]

        # 构建ID零样本分类器 (用于集成分类器)
        zeroshot_id = self.build_zeroshot_classifier(id_class_names)
        # 构建所有类别的零样本分类器
        all_class_names = id_class_names + ood_class_names
        zeroshot_all = self.build_zeroshot_classifier(all_class_names)

        print(f"  零样本分类器形状: {zeroshot_all.shape}")

        # 超参数搜索
        print("\nStep 3: 超参数搜索...")
        print("=" * 80)
        print()

        results = []
        total_combinations = len(self.args.alpha_values) * len(self.args.threshold_candidates)

        pbar = tqdm(total=total_combinations, desc="Searching")

        for alpha in self.args.alpha_values:
            for threshold_pct in self.args.threshold_candidates:
                result = self.evaluate_params(data, zeroshot_all, alpha, threshold_pct)
                results.append(result)
                pbar.update(1)

        pbar.close()

        # 结果分析
        print("\nStep 4: 结果分析...")
        print("=" * 80)
        print()

        # 按综合评分排序
        results_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

        print("Top 10 Results (by combined score):")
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
                "alpha": float(r['alpha']),
                "threshold": float(r['threshold']),
                "threshold_percentile": float(r['threshold_percentile']),
                "id_accuracy": float(r['id_accuracy']),
                "ood_accuracy": float(r['ood_accuracy']),
                "auroc": float(r['auroc']),
                "fpr_at_95_tpr": float(r['fpr_at_95_tpr']),
                "detection_error": float(r['detection_error']),
                "combined_score": float(r['combined_score'])
            }
            for r in results_sorted
        ]

        with open(os.path.join(self.args.output_dir, "search_results.json"), "w") as f:
            json.dump(results_dict, f, indent=2)

        # 保存最佳参数
        best_result = results_sorted[0]
        best_params = {
            "alpha": float(best_result['alpha']),
            "threshold": float(best_result['threshold']),
            "threshold_percentile": float(best_result['threshold_percentile']),
            "id_accuracy": float(best_result['id_accuracy']),
            "ood_accuracy": float(best_result['ood_accuracy']),
            "auroc": float(best_result['auroc']),
            "fpr_at_95_tpr": float(best_result['fpr_at_95_tpr']),
            "detection_error": float(best_result['detection_error']),
            "combined_score": float(best_result['combined_score'])
        }

        with open(os.path.join(self.args.output_dir, "best_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)

        print(f"\n结果已保存到: {self.args.output_dir}")
        print(f"\n最佳参数:")
        print(f"  Alpha: {best_result['alpha']}")
        print(f"  Threshold: {best_result['threshold']:.4f}")
        print(f"  Threshold Percentile: {best_result['threshold_percentile']:.2f}")
        print(f"  ID Accuracy: {best_result['id_accuracy']:.4f}")
        print(f"  OOD Accuracy: {best_result['ood_accuracy']:.4f}")
        print(f"  AUROC: {best_result['auroc']:.4f}")
        print(f"  Combined Score: {best_result['combined_score']:.4f}")

        return best_params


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

    if best_params is None:
        print("\n超参数搜索失败，请检查数据路径或尝试测试模式")
        return

    print("\n" + "=" * 80)
    print("超参数搜索完成!")
    print("=" * 80)
    print(f"\n最优参数:")
    print(f"  Alpha (集成权重): {best_params['alpha']}")
    print(f"  Threshold (OOD检测): {best_params['threshold']:.4f}")
    print(f"\n性能指标:")
    print(f"  ID Accuracy: {best_params['id_accuracy']:.4f}")
    print(f"  OOD Accuracy: {best_params['ood_accuracy']:.4f}")
    print(f"  AUROC: {best_params['auroc']:.4f}")
    print(f"  Combined Score: {best_params['combined_score']:.4f}")


if __name__ == "__main__":
    main()
