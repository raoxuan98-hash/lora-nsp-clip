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
from torch.cuda.amp import autocast, GradScaler  # 混合精度训练

# 假设这些模块存在于项目中
from classifier.gaussian_feature_collector import GaussianFeatureCollector
from classifier.unified_classifier_builder import UnifiedClassifierBuilder, SimpleOODDetector
from classifier.gaussian_statistics import GaussianStatistics
from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset, get_xtail_testloader

logger = logging.getLogger(__name__)

class SimpleEMASmooth:
    """简单的指数移动平均"""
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

class OODPipeline:
    def __init__(self, device="cuda", enable_finetuning=True, finetune_kwargs=None, **kwargs):
        self.device = device
        self.enable_finetuning = enable_finetuning
        self.finetune_kwargs = finetune_kwargs or {}
        self.finetuned = False
        self.processor = None
        
        # 初始化模型
        logger.info("初始化CLIP模型...")
        self.model = self._create_clip_model(lora_rank=self.finetune_kwargs.get('lora_rank', 4))
        
        # 初始化组件
        self.feature_collector = GaussianFeatureCollector(self.model, device)
        self.classifier_builder = UnifiedClassifierBuilder(device, **kwargs)
        
        # 状态缓存
        self.gaussian_stats = None
        self.classifiers = {}
        self.results = {}
        self.id_features_cache = None # 优化：将存储在CPU
        
        logger.info(f"OOD管道初始化完成 | Device: {device} | Finetune: {enable_finetuning}")

    def _create_clip_model(self, lora_rank=4):
        try:
            from models.clip import get_clip_model
            # 模拟Args对象
            from argparse import Namespace
            train_args = Namespace(
                device=self.device,
                lora_rank=lora_rank,
                lora_type="lora_nsp",
                nsp_eps=0.05, nsp_weight=0.02,
                weight_temp=1.0, weight_kind="log1p", weight_p=1.0
            )
            model, processor = get_clip_model(train_args, train_mode='lora')
            model.to(self.device)
            self.processor = processor
            return model
        except ImportError as e:
            logger.error(f"无法导入 CLIP 模型模块: {e}")
            raise

    def finetune_model(self, id_datasets: List[str], args):
        """模型微调入口"""
        logger.info(f"启动模型微调... ID Datasets: {id_datasets}")
        
        # 1. 准备配置
        cfg = self.finetune_kwargs.copy()
        self._set_seed(cfg.get('seed', 42))
        
        # 2. 准备数据
        train_loaders, dataset_class_names, dataset_classifiers = self._prepare_finetuning_data(id_datasets, args)
        
        # 3. 准备参考数据（知识蒸馏）
        # 这里使用传入的 ref_data_root (默认为 /data1/open_datasets/flickr8k/)
        ref_iter = None
        ref_path = cfg.get('ref_data_root')
        if ref_path:
             ref_iter = self._setup_distillation(ref_path)

        # 4. 执行训练循环
        self._run_finetuning_loop(train_loaders, dataset_classifiers, id_datasets, ref_iter, cfg)
        
        # 5. 后处理
        self.model.eval()
        self.finetuned = True
        self._update_model_references()
        torch.cuda.empty_cache() 
        return self.model

    def _prepare_finetuning_data(self, id_datasets, args):
        """准备微调数据"""
        train_loaders = []
        dataset_class_names = []
        
        # 使用 args.data_root (/home/raoxuan/projects/data/X-TAIL/)
        train_transform, _ = get_transforms(id_datasets[0])
        
        for d_name in id_datasets:
            loader, _, _, c_names = get_xtail_trainloader(
                root=args.data_root, dataset_name=d_name,
                transform_train=train_transform, transform_test=None,
                num_shots=args.num_shots, batch_size=args.batch_size
            )
            train_loaders.append(loader)
            dataset_class_names.append(c_names)

        # 预计算分类头
        templates = [lambda x: f"a photo of a {x}."]
        dataset_classifiers = []
        for c_names in dataset_class_names:
            w = self._zeroshot_classifier(self.model, c_names, templates)
            dataset_classifiers.append(w)
            
        return train_loaders, dataset_class_names, dataset_classifiers

    def _setup_distillation(self, root_path):
        """设置知识蒸馏数据"""
        try:
            # 使用传入的路径 (原: /data1/open_datasets/flickr8k/)
            ref_dataset_obj = Flickr8kDataset(root=root_path)
            loader = ref_dataset_obj.return_loader(batch_size=16, shuffle=True, num_workers=4)
            iter(loader) # 测试迭代器
            logger.info(f"知识蒸馏已启用，参考数据路径: {root_path}")
            return iter(loader)
        except Exception as e:
            logger.warning(f"参考数据集加载失败 (Path: {root_path})，将禁用蒸馏: {e}")
            return None

    def _run_finetuning_loop(self, train_loaders, dataset_classifiers, id_datasets, ref_iter, cfg):
        """执行训练循环 (支持AMP)"""
        iterations = cfg.get('iterations', 500)
        lr = cfg.get('lr', 5e-5)
        use_amp = cfg.get('use_amp', True)
        
        optimizer = torch.optim.AdamW(
            self.model.vision_model.get_params(), 
            lr=lr, weight_decay=cfg.get('weight_decay', 3e-5)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/10)
        scaler = GradScaler(enabled=use_amp) 

        train_iters = [iter(l) for l in train_loaders]
        logit_scale = self.model.logit_scale.detach()
        
        ema_loss = SimpleEMASmooth()
        ema_acc = SimpleEMASmooth()

        self.model.train()
        pbar = tqdm(range(iterations), desc="Finetuning")
        
        for i in pbar:
            ds_idx = np.random.randint(len(id_datasets))
            
            try:
                images, labels = next(train_iters[ds_idx])
            except StopIteration:
                train_iters[ds_idx] = iter(train_loaders[ds_idx])
                images, labels = next(train_iters[ds_idx])
            
            images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
            classifier_head = dataset_classifiers[ds_idx]

            optimizer.zero_grad()

            # --- Forward Pass (Mixed Precision) ---
            with autocast(enabled=use_amp):
                img_feats = self._encode_image(self.model, images)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                logits = logit_scale.exp() * (img_feats @ classifier_head)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.1)

                # 知识蒸馏逻辑 placeholder
                if ref_iter:
                    pass 

            # --- Backward Pass ---
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Metrics
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            ema_loss.update(loss.item())
            ema_acc.update(acc)
            
            if i % 10 == 0:
                pbar.set_postfix({"Loss": f"{ema_loss.get():.4f}", "Acc": f"{ema_acc.get():.4f}"})

    def collect_gaussian_stats(self, id_datasets, args, batch_size=256):
        """收集统计信息"""
        logger.info(f"收集高斯统计: {id_datasets}")
        self.model.eval()
        
        with torch.no_grad():
            stats, all_features = self.feature_collector.collect_features_batch_with_cache(
                id_datasets, args, batch_size
            )
        
        self.gaussian_stats = stats
        # 优化：特征缓存到CPU
        self.id_features_cache = all_features.cpu() 
        logger.info(f"ID特征已缓存到CPU, Shape: {self.id_features_cache.shape}")
        return stats

    def evaluate_ood_performance(self, ood_datasets, args, classifier_names=None):
        """OOD 评估"""
        if not self.classifiers:
            raise ValueError("请先构建分类器")
            
        classifier_names = classifier_names or list(self.classifiers.keys())
        _, test_transform = get_transforms(ood_datasets[0])
        
        # 1. 计算 ID 分数 (Batch处理，从CPU加载)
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
                    id_scores_list.append((1.0 - max_probs).cpu())
            
            self.results.setdefault(name, {})
            self.results[name]["id_scores"] = torch.cat(id_scores_list).numpy()

        # 2. 评估 OOD 数据集
        for d_name in ood_datasets:
            logger.info(f"评估 OOD 数据集: {d_name}")
            # 使用 args.data_root
            try:
                loader, _, _ = get_xtail_testloader(
                    root=args.data_root, dataset_sequence=[d_name], 
                    transform_test=test_transform, batch_size=100, 
                    max_num_per_dataset=args.max_test_samples
                )
            except (ImportError, AttributeError):
                # 回退方案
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
        
        # AUROC
        self.results[clf_name]["auroc"][dataset_name] = roc_auc_score(y_true, y_scores)
        
        # FPR95
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        if np.any(tpr >= 0.95):
            self.results[clf_name]["fpr_at_95_tpr"][dataset_name] = fpr[np.where(tpr >= 0.95)[0][0]]
        else:
            self.results[clf_name]["fpr_at_95_tpr"][dataset_name] = 1.0

        # Detection Error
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
        with torch.no_grad():
            weights = []
            for c in classnames:
                txts = [t(c.replace('_', ' ')) for t in templates]
                embs = self._encode_text(model, txts)
                embs = embs / embs.norm(dim=-1, keepdim=True)
                mean_emb = embs.mean(dim=0)
                weights.append(mean_emb / mean_emb.norm())
            return torch.stack(weights, dim=1).to(self.device)

    def _update_model_references(self):
        if hasattr(self, 'feature_collector'): self.feature_collector.model = self.model
        if hasattr(self, 'classifier_builder'): self.classifier_builder.model = self.model
        self.id_features_cache = None
        self.gaussian_stats = None
        self.classifiers = {}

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
         if isinstance(classifier_types, str): classifier_types = [classifier_types]
         self.classifiers.update(self.classifier_builder.build(classifier_types, self.gaussian_stats))
         return self.classifiers

    def run_complete_workflow(self, id_datasets, ood_datasets, args, classifier_types=None, finetune=True):
        if finetune and not self.finetuned:
            self.finetune_model(id_datasets, args)
        
        self.collect_gaussian_stats(id_datasets, args)
        self.build_classifiers(classifier_types or ["lda", "qda"])
        self.evaluate_ood_performance(ood_datasets, args)
        self.print_summary_report()
        return self.results