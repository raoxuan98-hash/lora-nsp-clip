# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
import random
import os
from typing import Dict, List, Optional
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

# 假设这些模块存在于你的项目中
from classifier.gaussian_feature_collector import GaussianFeatureCollector
from classifier.unified_classifier_builder import UnifiedClassifierBuilder, SimpleOODDetector
from classifier.gaussian_statistics import GaussianStatistics
from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset, get_xtail_testloader

logger = logging.getLogger(__name__)

# ==========================================
# 辅助类：平滑与损失计算
# ==========================================

class SimpleEMASmooth:
    """简单的指数移动平均，用于平滑 Loss 显示"""
    def __init__(self, alpha=0.95):
        self.alpha = alpha
        self.value = None
    
    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * self.value + (1 - self.alpha) * new_value
    
    def get(self):
        return self.value if self.value is not None else 0.0

class DistillationLosses:
    """从代码2移植的蒸馏损失计算逻辑"""
    
    @staticmethod
    def feature_distillation_loss(teacher_features, student_features):
        """计算特征层面的距离 (1 - Cosine Similarity)"""
        # 假设输入特征已经归一化
        return (1.0 - (teacher_features * student_features).sum(dim=-1)).mean()

    @staticmethod
    def cross_modal_distillation_loss(logit_scale, s_img_feats, t_txt_feats, t_img_feats, temp=2.0):
        """
        计算跨模态 KL 散度。
        目标：让 Student Image Embedding 产生的图文匹配分布，去逼近 Teacher 的图文匹配分布。
        """
        # Teacher 的分布 (Soft Targets)
        with torch.no_grad():
            t_logits = (logit_scale.exp() * (t_img_feats @ t_txt_feats.t())) / temp
            t_probs = F.softmax(t_logits, dim=-1)
        
        # Student 的分布
        s_logits = (logit_scale.exp() * (s_img_feats @ t_txt_feats.t())) / temp
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        
        # KL Divergence: sum(p * (log p - log q)) = -sum(p * log q) + const
        # 这里只计算 -sum(p * log q) 部分用于优化
        loss = -(t_probs * s_log_probs).sum(dim=-1).mean() * (temp ** 2)
        return loss

# ==========================================
# 主管道类：OODPipeline
# ==========================================

class OODPipeline:
    def __init__(self, device="cuda", enable_finetuning=True, finetune_kwargs=None, **kwargs):
        """
        初始化OOD管道
        **kwargs: 传递给 UnifiedClassifierBuilder 的参数 (如 lda_reg_alpha 等)
        """
        self.device = device
        self.enable_finetuning = enable_finetuning
        self.finetune_kwargs = finetune_kwargs or {}
        self.finetuned = False
        self.processor = None
        
        # 1. 初始化 Student 模型
        logger.info("初始化CLIP模型 (Student)...")
        self.model = self._create_clip_model(lora_rank=self.finetune_kwargs.get('lora_rank', 4), train_mode='lora')
        
        # 2. 延迟初始化组件
        self.feature_collector = None
        self.classifier_builder = None
        self.builder_kwargs = kwargs 
        
        # 3. 内部状态
        self.gaussian_stats = None
        self.classifiers = {}
        self.results = {}
        self.id_features_cache = None 
        self.ref_loader = None # 保存参考数据Loader引用
        
        logger.info(f"OOD管道初始化完成 | Device: {device} | Finetune: {enable_finetuning}")

    def _initialize_components(self):
        """利用当前模型状态初始化功能组件"""
        logger.info("正在初始化(或重新初始化) FeatureCollector 和 ClassifierBuilder...")
        self.feature_collector = GaussianFeatureCollector(self.model, self.device)
        self.classifier_builder = UnifiedClassifierBuilder(self.device, **self.builder_kwargs)

    def _create_clip_model(self, lora_rank=4, train_mode='lora'):
        """创建CLIP模型，支持 Student(LoRA) 或 Teacher(Frozen) 模式"""
        from models.clip import get_clip_model
        from argparse import Namespace
        
        train_args = Namespace(
            device=self.device,
            lora_rank=lora_rank,
            lora_type="lora_nsp",
            nsp_eps=0.05, nsp_weight=0.02,
            weight_temp=1.0, weight_kind="log1p", weight_p=1.0
        )
        
        # get_clip_model 需要支持 train_mode 参数
        model, processor = get_clip_model(train_args, train_mode=train_mode)
        model.to(self.device)
        
        # 如果是 Student，保存 processor
        if train_mode == 'lora':
            self.processor = processor
            
        return model

    def finetune_model(self, id_datasets: List[str], args):
        """
        模型微调主入口：联合微调 + 知识蒸馏
        """
        logger.info(f"启动模型微调... ID Datasets: {id_datasets}")
        
        cfg = self.finetune_kwargs.copy()
        self._set_seed(cfg.get('seed', 42))
        
        # 1. 准备 ID 训练数据
        train_loaders, dataset_class_names, dataset_classifiers = self._prepare_finetuning_data(id_datasets, args)
        
        # 2. 准备参考数据 (Flickr8k等)
        ref_path = cfg.get('ref_data_root')
        self._setup_distillation(ref_path) # 设置 self.ref_loader
        
        # 3. 初始化 Teacher 模型 (如果启用了蒸馏)
        teacher_model = None
        if self.ref_loader is not None:
            logger.info("正在加载 Teacher 模型 (Frozen) 用于蒸馏...")
            teacher_model = self._create_clip_model(train_mode='frozen')
            teacher_model.eval()
        else:
            logger.warning("未加载参考数据，蒸馏将被禁用。")

        # 4. 执行训练循环
        self._run_finetuning_loop(train_loaders, dataset_classifiers, id_datasets, teacher_model, cfg)
        
        # 5. 清理
        if teacher_model is not None:
            del teacher_model
            torch.cuda.empty_cache()

        self.model.eval()
        self.finetuned = True
        return self.model

    def _prepare_finetuning_data(self, id_datasets, args):
        train_loaders = []
        dataset_class_names = []
        train_transform, _ = get_transforms(id_datasets[0])
        
        for d_name in id_datasets:
            train_loader, _, _, c_names = get_xtail_trainloader(
                root=args.data_root, dataset_name=d_name,
                transform_train=train_transform, transform_test=None,
                num_shots=args.num_shots, batch_size=args.batch_size
            )
            train_loaders.append(train_loader)
            dataset_class_names.append(c_names)

        templates = [lambda x: f"a photo of a {x}."]
        dataset_classifiers = []

        # 预计算分类头 (Zero-shot weights)
        for c_names in dataset_class_names:
            w = self._zeroshot_classifier(self.model, c_names, templates)
            dataset_classifiers.append(w)
            
        return train_loaders, dataset_class_names, dataset_classifiers

    def _setup_distillation(self, root_path):
        """设置参考数据集 Loader"""
        try:
            if not root_path:
                raise ValueError("未提供参考数据路径")
            
            ref_dataset_obj = Flickr8kDataset(root=root_path)
            # 使用较小的batch size以避免OOM
            self.ref_loader = ref_dataset_obj.return_loader(batch_size=16, shuffle=True, num_workers=4)
            logger.info(f"知识蒸馏已启用，参考数据路径: {root_path}")
        except Exception as e:
            logger.warning(f"参考数据集加载失败或路径为空，将禁用蒸馏: {e}")
            self.ref_loader = None

    def _run_finetuning_loop(self, train_loaders, dataset_classifiers, id_datasets, teacher_model, cfg):
        """
        核心训练循环：ID Loss + Distillation Loss
        """
        iterations = cfg.get('iterations', 500)
        lr = cfg.get('lr', 5e-5)
        weight_decay = cfg.get('weight_decay', 3e-5)
        fd_weight = cfg.get('fd_weight', 1.0)
        cd_weight = cfg.get('cd_weight', 1.0)
        
        optimizer = torch.optim.AdamW(self.model.vision_model.get_params(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/10)
        scaler = GradScaler() # 混合精度

        # 初始化迭代器
        train_iters = [iter(l) for l in train_loaders]
        ref_iter = iter(self.ref_loader) if self.ref_loader else None
        
        logit_scale = self.model.logit_scale.detach()
        ema_loss = SimpleEMASmooth()
        ema_acc = SimpleEMASmooth()

        self.model.train()
        pbar = tqdm(range(iterations), desc="Finetuning")
        
        for i in pbar:
            optimizer.zero_grad()
            
            # --- 1. ID 数据采样与 Loss (Cross Entropy) ---
            ds_idx = np.random.randint(len(id_datasets))
            try:
                images, labels = next(train_iters[ds_idx])
            except StopIteration:
                train_iters[ds_idx] = iter(train_loaders[ds_idx])
                images, labels = next(train_iters[ds_idx])
            
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            classifier_head = dataset_classifiers[ds_idx]

            with autocast():
                # Student Forward (ID)
                img_feats = self._encode_image(self.model, images)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                logits = logit_scale.exp() * (img_feats @ classifier_head)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.1)

                # --- 2. 知识蒸馏 (Reference Data) ---
                if ref_iter is not None and teacher_model is not None:
                    try:
                        # 假设 loader 返回 (images, texts)
                        ref_batch = next(ref_iter)
                        ref_imgs = ref_batch[0].to(self.device, non_blocking=True)
                        ref_texts = ref_batch[1]
                    except StopIteration:
                        ref_iter = iter(self.ref_loader)
                        ref_batch = next(ref_iter)
                        ref_imgs = ref_batch[0].to(self.device, non_blocking=True)
                        ref_texts = ref_batch[1]
                    
                    # Teacher Forward (Frozen)
                    with torch.no_grad():
                        t_img_feats = self._encode_image(teacher_model, ref_imgs)
                        t_img_feats = t_img_feats / t_img_feats.norm(dim=-1, keepdim=True)
                        
                        t_txt_feats = self._encode_text(teacher_model, ref_texts)
                        t_txt_feats = t_txt_feats / t_txt_feats.norm(dim=-1, keepdim=True)
                    
                    # Student Forward (Reference)
                    s_ref_img_feats = self._encode_image(self.model, ref_imgs)
                    s_ref_img_feats = s_ref_img_feats / s_ref_img_feats.norm(dim=-1, keepdim=True)

                    # 计算蒸馏 Loss
                    l_fd = DistillationLosses.feature_distillation_loss(t_img_feats, s_ref_img_feats)
                    l_cd = DistillationLosses.cross_modal_distillation_loss(logit_scale, s_ref_img_feats, t_txt_feats, t_img_feats)
                    
                    loss += fd_weight * l_fd + cd_weight * l_cd

            # Backward
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Logging
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            ema_loss.update(loss.item())
            ema_acc.update(acc)
            
            if i % 10 == 0:
                pbar.set_postfix({"Loss": f"{ema_loss.get():.4f}", "Acc": f"{ema_acc.get():.4f}"})

    def collect_gaussian_stats(self, id_datasets, args, batch_size=256):
        """收集用于构建分类器的高斯统计信息 (均值和协方差)"""
        if self.feature_collector is None:
            logger.info("检测到组件未初始化，正在初始化...")
            self._initialize_components()
            
        logger.info(f"收集高斯统计: {id_datasets}")
        self.model.eval()
        
        with torch.no_grad():
            stats, all_features = self.feature_collector.collect_features_batch_with_cache(
                id_datasets, args, batch_size
            )
        
        self.gaussian_stats = stats
        self.id_features_cache = all_features.cpu() 
        logger.info(f"ID特征已缓存到CPU, Shape: {self.id_features_cache.shape}")
        return stats

    def evaluate_ood_performance(self, ood_datasets, args, classifier_names=None):
        """评估 OOD 检测性能"""
        if not self.classifiers:
            raise ValueError("请先构建分类器")
            
        classifier_names = classifier_names or list(self.classifiers.keys())
        _, test_transform = get_transforms(ood_datasets[0])
        
        logger.info("计算 ID 分数...")
        for name in classifier_names:
            clf = self.classifiers[name]
            id_scores_list = []
            
            batch_size = 512
            total_samples = self.id_features_cache.shape[0]
            with torch.no_grad():
                for i in range(0, total_samples, batch_size):
                    batch_feats = self.id_features_cache[i:i+batch_size].to(self.device)
                    probs = clf.predict_proba(batch_feats)
                    max_probs = torch.max(probs, dim=1)[0]
                    # Score = 1 - MaxProb (不确定性越高，分数越高，越可能是OOD)
                    id_scores_list.append((1.0 - max_probs).cpu())
            
            self.results.setdefault(name, {})
            self.results[name]["id_scores"] = torch.cat(id_scores_list).numpy()

        for d_name in ood_datasets:
            logger.info(f"评估 OOD 数据集: {d_name}")
            try:
                loader, _, _ = get_xtail_testloader(
                    root=args.data_root, dataset_sequence=[d_name], 
                    transform_test=test_transform, batch_size=100, 
                    max_num_per_dataset=args.max_test_samples
                )
            except (ImportError, AttributeError):
                # Fallback: 如果没有专门的test loader，尝试用 train loader
                _, _, loader, _ = get_xtail_trainloader(
                    root=args.data_root, dataset_name=d_name,
                    transform_train=None, transform_test=test_transform,
                    num_shots=16, batch_size=32
                )

            for name in classifier_names:
                clf = self.classifiers[name]
                detector = SimpleOODDetector(clf, self.model, self.device)
                ood_scores = detector.predict_score(loader).cpu().numpy()
                self._calculate_metrics(name, d_name, ood_scores)

        return self.results

    def _calculate_metrics(self, clf_name, dataset_name, ood_scores):
        id_scores = self.results[clf_name]["id_scores"]
        if len(id_scores) == 0 or len(ood_scores) == 0: return

        y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        y_scores = np.concatenate([id_scores, ood_scores])

        metrics = ["ood_scores", "auroc", "fpr_at_95_tpr", "detection_error"]
        for m in metrics:
            if m not in self.results[clf_name]: self.results[clf_name][m] = {}

        self.results[clf_name]["ood_scores"][dataset_name] = ood_scores
        self.results[clf_name]["auroc"][dataset_name] = roc_auc_score(y_true, y_scores)
        
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        if np.any(tpr >= 0.95):
            self.results[clf_name]["fpr_at_95_tpr"][dataset_name] = fpr[np.where(tpr >= 0.95)[0][0]]
        else:
            self.results[clf_name]["fpr_at_95_tpr"][dataset_name] = 1.0

        self.results[clf_name]["detection_error"][dataset_name] = np.min(0.5 * (1 - tpr) + 0.5 * fpr)

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _encode_image(self, model, img):
        return model.get_image_features(img)

    def _encode_text(self, model, text):
        inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
        return model.get_text_features(**{k: v.to(self.device) for k, v in inputs.items()})

    def _zeroshot_classifier(self, model, classnames, templates):
        """生成 Zero-shot 分类权重"""
        with torch.no_grad():
            weights = []
            for c in classnames:
                txts = [t(c.replace('_', ' ')) for t in templates]
                embs = self._encode_text(model, txts)
                embs = embs / embs.norm(dim=-1, keepdim=True)
                mean_emb = embs.mean(dim=0)
                weights.append(mean_emb / mean_emb.norm())
            return torch.stack(weights, dim=1).to(self.device)

    def print_summary_report(self):
        if not self.results: return
        print("\n" + "="*60)
        print(" OOD Performance Summary ")
        print("="*60)
        for clf, res in self.results.items():
            print(f"Classifier: {clf.upper()}")
            for ds, auroc in res.get("auroc", {}).items():
                print(f"  - {ds:<15}: AUROC={auroc*100:.2f}% | FPR95={res['fpr_at_95_tpr'][ds]*100:.2f}%")
        print("="*60 + "\n")

    def build_classifiers(self, classifier_types):
         if self.classifier_builder is None:
             logger.info("检测到组件未初始化，正在初始化...")
             self._initialize_components()

         if isinstance(classifier_types, str): classifier_types = [classifier_types]
         self.classifiers.update(self.classifier_builder.build(classifier_types, self.gaussian_stats))
         return self.classifiers

    def run_complete_workflow(self, id_datasets, ood_datasets, args, classifier_types=None, finetune=True):
        """
        运行完整工作流: 微调 -> 收集统计 -> 构建分类器 -> 评估
        """
        # 1. 微调 (Joint Finetuning + Distillation)
        if finetune and not self.finetuned:
            self.finetune_model(id_datasets, args)
        
        # 2. 初始化组件 (确保FeatureCollector使用微调后的模型)
        self._initialize_components()
        
        # 3. 后续流程
        self.collect_gaussian_stats(id_datasets, args)
        self.build_classifiers(classifier_types or ["lda", "qda"])
        self.evaluate_ood_performance(ood_datasets, args)
        self.print_summary_report()
        return self.results