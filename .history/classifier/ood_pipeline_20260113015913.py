# -*- coding: utf-8 -*-
"""
OOD检测管道 - 整合特征收集、分类器构建和OOD评估

主要功能：
1. 收集ID数据集的特征并计算高斯统计
2. 基于高斯统计构建多种分类器
3. 评估OOD检测性能
4. 提供简洁统一的API

支持模型微调功能，参考demo_ood.py中的联合微调方法
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
import random
import os
from typing import Dict, List, Union, Tuple, Optional
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, auc
from tqdm import tqdm

from classifier.gaussian_feature_collector import GaussianFeatureCollector
from classifier.unified_classifier_builder import UnifiedClassifierBuilder, SimpleOODDetector
from classifier.gaussian_statistics import GaussianStatistics
from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset

logger = logging.getLogger(__name__)


class OODPipeline:
    """
    OOD检测管道
    提供从特征收集到性能评估的完整流程，支持模型微调
    """
    def __init__(self, model=None, device="cuda", enable_finetuning=True, finetune_kwargs=None, **kwargs):
        """
        初始化OOD管道，支持可选模型微调
        
        Args:
            model: CLIP模型（可以是未训练或已训练），如果为None则创建新模型
            device: 计算设备
            enable_finetuning: 是否启用微调功能
            finetune_kwargs: 微调参数字典
            **kwargs: 配置参数传递给分类器构建器
        """
        self.device = device
        self.enable_finetuning = enable_finetuning
        self.finetune_kwargs = finetune_kwargs or {}
        self.finetuned = False  # 标记模型是否已微调
        self.processor = None  # 用于文本编码的processor
        
        # 如果未提供模型，需要创建CLIP模型
        if model is None:
            logger.info("未提供模型，将创建新的CLIP模型")
            model = self._create_clip_model()
        
        self.model = model
        
        # 初始化组件
        self.feature_collector = GaussianFeatureCollector(model, device)
        self.classifier_builder = UnifiedClassifierBuilder(device, **kwargs)
        
        # 存储状态
        self.gaussian_stats = None
        self.classifiers = {}
        self.results = {}
        self.id_features_cache = None  # 缓存ID数据集的特征 [N, D]
        self.reference_loader = None  # 参考数据加载器（用于知识蒸馏）
        
        logger.info(f"OOD管道初始化完成，设备: {device}, 微调功能: {'启用' if enable_finetuning else '禁用'}")
    
    def _create_clip_model(self):
        """
        创建CLIP模型（与demo_ood.py保持一致）
        """
        try:
            from models.clip import get_clip_model
            
            # 创建默认参数（与demo_ood.py一致）
            class Args:
                def __init__(self):
                    self.device = "cuda"
                    self.lora_rank = 4
                    self.lora_type = "lora_nsp"
                    self.nsp_eps = 0.05
                    self.nsp_weight = 0.02
                    self.weight_temp = 1.0
                    self.weight_kind = "log1p"
                    self.weight_p = 1.0
            
            train_args = Args()
            train_args.device = self.device
            
            model, processor = get_clip_model(train_args, train_mode='lora')
            model.to(self.device)
            
            # 保存processor用于文本编码
            self.processor = processor
            logger.info("CLIP模型和processor创建成功")
            return model
            
        except ImportError as e:
            logger.error(f"无法导入模型模块: {e}")
            raise
    
    def finetune_model(self, id_datasets, args, finetune_kwargs=None):
        logger.info(f"开始模型微调，ID数据集: {id_datasets}")
        
        # 合并参数
        kwargs = self.finetune_kwargs.copy()
        if finetune_kwargs:
            kwargs.update(finetune_kwargs)
        
        # 设置随机种子
        seed = kwargs.get('seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # 训练参数（与demo_ood.py保持一致）
        iterations = kwargs.get('iterations', 500)  # 默认500步
        lr = kwargs.get('lr', 1e-4)  # 与demo_ood.py一致
        weight_decay = kwargs.get('weight_decay', 3e-5)
        lora_rank = kwargs.get('lora_rank', 4)
        lora_type = kwargs.get('lora_type', 'lora_nsp')  # 使用LoRA微调
        reference_dataset = kwargs.get('reference_dataset', 'flickr8k')  # 默认使用flickr8k
        fd_weight = kwargs.get('fd_weight', 1.0)
        cd_weight = kwargs.get('cd_weight', 1.0)
        enable_distillation = kwargs.get('enable_distillation', True)  # 默认启用知识蒸馏
        
        logger.info(f"微调参数: iterations={iterations}, lr={lr}, weight_decay={weight_decay}")
        logger.info(f"知识蒸馏: {'启用' if enable_distillation else '禁用'}")
        
        # 导入 EMASmooth（与 demo_ood.py 一致）
        try:
            from models.utils import EMASmooth
            ema_acc = EMASmooth(alpha=0.95)
            ema_loss = EMASmooth(alpha=0.95)
            ema_fd_loss = EMASmooth(alpha=0.95)
            ema_cd_loss = EMASmooth(alpha=0.95)
            ema_cos = EMASmooth(alpha=0.95)
        except ImportError:
            # 简单的 EMASmooth 实现作为后备
            class SimpleEMASmooth:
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
            
            ema_acc = SimpleEMASmooth(alpha=0.95)
            ema_loss = SimpleEMASmooth(alpha=0.95)
            ema_fd_loss = SimpleEMASmooth(alpha=0.95)
            ema_cd_loss = SimpleEMASmooth(alpha=0.95)
            ema_cos = SimpleEMASmooth(alpha=0.95)
        
        # 准备所有数据集的Loader和Class Names
        train_loaders = []
        dataset_class_names = []
        
        # 获取通用的transform
        train_transform, _ = get_transforms(id_datasets[0])
        
        for d_name in id_datasets:
            tr_loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, 
                transform_train=train_transform, transform_test=None,
                num_shots=args.num_shots, batch_size=args.batch_size
            )
            train_loaders.append(tr_loader)
            dataset_class_names.append(c_names)
        
        # 转换为迭代器
        train_iters = [iter(l) for l in train_loaders]
        
        # 预计算分类器权重
        print("预计算分类器权重...")
        templates = [lambda x: f"a photo of a {x}."]
        dataset_classifiers = []
        for c_names in dataset_class_names:
            w = self._zeroshot_classifier(self.model, c_names, templates)
            dataset_classifiers.append(w)
        
        # 优化器
        optimizer = torch.optim.AdamW(
            self.model.vision_model.get_params(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=iterations, 
            eta_min=lr/10
        )
        
        logit_scale = self.model.logit_scale.detach()
        
        # 初始化参考数据迭代器（用于知识蒸馏）
        ref_iter = None
        if enable_distillation and reference_dataset is not None:
            self.reference_loader = self._initialize_reference_loader(
                reference_dataset_name=reference_dataset,
                batch_size=32
            )
            if self.reference_loader is not None:
                ref_iter = iter(self.reference_loader)
                logger.info(f"知识蒸馏已启用，使用参考数据集: {reference_dataset}")
        
        # 导入蒸馏损失函数
        try:
            from models.utils import feature_distillation_loss, cross_modal_distillation_loss
            DISTILLATION_AVAILABLE = True
        except ImportError:
            DISTILLATION_AVAILABLE = False
            if enable_distillation:
                logger.warning("无法导入蒸馏损失函数，将禁用知识蒸馏")
                enable_distillation = False
        
        # 训练循环
        self.model.train()
        for i in range(iterations):
            # 随机选择一个数据集
            ds_idx = np.random.randint(len(id_datasets))
            
            # 获取该数据集的一个Batch
            try:
                images, labels = next(train_iters[ds_idx])
            except StopIteration:
                train_iters[ds_idx] = iter(train_loaders[ds_idx])
                images, labels = next(train_iters[ds_idx])
            
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # 获取对应的分类器
            current_classifier = dataset_classifiers[ds_idx]
            
            # 前向传播
            img_feats = self._encode_image(self.model, images)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            
            logits = logit_scale.exp() * (img_feats @ current_classifier)
            ce_loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
            
            loss = ce_loss
            
            # 计算当前批次的准确度
            predictions = logits.argmax(dim=-1)
            batch_acc = (predictions == labels).float().mean().item()
            
            # 更新 EMA 平滑值
            ema_loss.update(ce_loss.item())
            ema_acc.update(batch_acc)
            
            # 知识蒸馏（可选）
            if enable_distillation and DISTILLATION_AVAILABLE and ref_iter is not None:
                try:
                    r_imgs, _, t_img_f, t_txt_f = next(ref_iter)
                except StopIteration:
                    ref_iter = iter(self.reference_loader)
                    r_imgs, _, t_img_f, t_txt_f = next(ref_iter)
                
                r_imgs = r_imgs.to(self.device, non_blocking=True)
                t_img_f = t_img_f.to(self.device, non_blocking=True)
                t_txt_f = t_txt_f.to(self.device, non_blocking=True)
                
                s_img_f = self._encode_image(self.model, r_imgs)
                s_img_f = s_img_f / s_img_f.norm(dim=-1, keepdim=True)
                
                # 特征蒸馏
                l_fd = feature_distillation_loss(t_img_f, s_img_f)
                # 跨模态蒸馏
                l_cd = cross_modal_distillation_loss(logit_scale, s_img_f, t_txt_f, t_img_f, t_txt_f, 2.0)
                
                loss += fd_weight * l_fd + cd_weight * l_cd
                
                # 计算余弦相似度
                cos = F.cosine_similarity(s_img_f, t_img_f, dim=-1).mean()

                # 更新 EMA 平滑值
                ema_fd_loss.update(l_fd.item())
                ema_cd_loss.update(l_cd.item())
                ema_cos.update(cos.item())
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # 每 10 次迭代输出日志（与 demo_ood.py 一致）
            if (i + 1) % 10 == 0:
                log_msg = f"Iter {i+1}/{iterations} | DS: {id_datasets[ds_idx]} | Train Loss: {ema_loss.get():.4f} | Train Acc: {ema_acc.get():.4f}"
                if enable_distillation and DISTILLATION_AVAILABLE and ref_iter is not None:
                    log_msg += f" | FD Loss: {ema_fd_loss.get():.4f} | CD Loss: {ema_cd_loss.get():.4f} | Image Cosine Sim: {ema_cos.get():.4f}"
                logger.info(log_msg)
        
        self.model.eval()
        self.finetuned = True
        logger.info("模型微调完成")
        
        # 更新所有子组件中的模型引用
        self._update_model_references()
        
        return self.model

    def _update_model_references(self):
        """
        更新所有子组件中的模型引用，确保使用微调后的模型
        
        注意：当模型微调后，需要更新feature_collector和classifier_builder中的模型引用
        同时需要清除缓存的特征，因为它们是基于旧模型的特征
        """
        logger.info("更新所有子组件中的模型引用...")
        
        # 更新feature_collector中的模型引用
        if hasattr(self, 'feature_collector') and self.feature_collector is not None:
            self.feature_collector.model = self.model
            self.feature_collector.model.eval()
            logger.info("已更新feature_collector中的模型引用")
        
        # 更新classifier_builder中的模型引用（如果需要）
        if hasattr(self.classifier_builder, 'model'):
            self.classifier_builder.model = self.model
            logger.info("已更新classifier_builder中的模型引用")
        
        # 清除缓存的特征，因为它们是基于旧模型的特征
        self.id_features_cache = None
        self.gaussian_stats = None
        self.classifiers = {}
        logger.info("已清除缓存的特征和分类器")
        
        return True

    def _encode_image(self, model, img):
        """
        编码图像特征
        """
        return model.get_image_features(img)
    
    def _encode_text(self, model, text):
        """
        编码文本特征（使用processor，参考Trainer.py的实现）
        """
        if self.processor is None:
            raise ValueError("Processor未初始化！请确保模型创建成功。")
        
        text_inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        text_features = model.get_text_features(**text_inputs)
        return text_features
    
    def _zeroshot_classifier(self, model, classnames, templates):
        """
        构建零样本分类器权重（参考Trainer.py的实现）
        """
        zeroshot_weights = []
        with torch.no_grad():
            for classname in classnames:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in templates]
                class_embeddings = self._encode_text(model, texts)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(self.device)
        return zeroshot_weights
    
    def _initialize_reference_loader(self, reference_dataset_name="flickr8k", batch_size=32):
        """
        初始化参考数据加载器（用于知识蒸馏）
        
        Args:
            reference_dataset_name: 参考数据集名称
            batch_size: 批处理大小
            
        Returns:
            参考数据加载器
        """
        try:
            if reference_dataset_name == "flickr8k":
                from utils_data import MergedReferenceDataset
                from torch.utils.data import DataLoader
                
                ref_dataset_obj = Flickr8kDataset(root="/data1/open_datasets/flickr8k/")
                raw_ref_loader = ref_dataset_obj.return_loader(batch_size=batch_size, shuffle=False, num_workers=4)
                
                # 缓存Teacher特征
                cached_imgs, cached_txts, cached_t_img_feats, cached_t_txt_feats = [], [], [], []
                
                # 创建frozen模型用于提取teacher特征
                from models.clip import get_clip_model
                class Args:
                    def __init__(self, device):
                        self.device = device
                        self.lora_rank = 4
                        self.lora_type = "lora_nsp"
                train_args = Args(self.device)
                
                model_pretrain, _ = get_clip_model(train_args, train_mode="frozen")
                model_pretrain.to(self.device)
                model_pretrain.eval()
                
                with torch.no_grad():
                    for imgs, txts in tqdm(raw_ref_loader, desc="Caching Reference Data"):
                        imgs = imgs.to(self.device)
                        t_img_feat = self._encode_image(model_pretrain, imgs)
                        t_img_feat = t_img_feat / t_img_feat.norm(dim=-1, keepdim=True)
                        t_txt_feat = self._encode_text(model_pretrain, txts)
                        t_txt_feat = t_txt_feat / t_txt_feat.norm(dim=-1, keepdim=True)
                        
                        cached_imgs.append(imgs.cpu())
                        cached_txts.extend(txts)
                        cached_t_img_feats.append(t_img_feat.cpu())
                        cached_t_txt_feats.append(t_txt_feat.cpu())
                
                merged_ref_dataset = MergedReferenceDataset(
                    torch.cat(cached_imgs), cached_txts, torch.cat(cached_t_img_feats), torch.cat(cached_t_txt_feats)
                )
                reference_loader = DataLoader(merged_ref_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
                logger.info("参考数据集加载和缓存完成")
                return reference_loader
            else:
                logger.warning(f"不支持的参考数据集: {reference_dataset_name}")
                return None
        except Exception as e:
            logger.warning(f"参考数据集加载失败 ({e})，将禁用知识蒸馏")
            return None
    
    def collect_gaussian_stats(self, id_datasets: List[str], args, 
                               batch_mode: bool = False, batch_size: int = 256,
                               finetune_first: bool = False) -> Dict[int, GaussianStatistics]:
        """
        收集高斯统计并缓存ID特征
        
        Args:
            id_datasets: ID数据集列表
            args: 配置参数
            batch_mode: 是否使用批处理模式
            batch_size: 批处理大小
            finetune_first: 是否先微调模型再收集特征
            
        Returns:
            高斯统计字典
        """
        # 如果需要先微调模型
        if finetune_first and not self.finetuned and self.enable_finetuning:
            logger.info("开始模型微调...")
            self.finetune_model(id_datasets, args)
        
        logger.info(f"开始收集 {len(id_datasets)} 个ID数据集的高斯统计...")
        
        if batch_mode:
            stats, all_features = self.feature_collector.collect_features_batch_with_cache(id_datasets, args, batch_size)
        else:
            stats, all_features = self.feature_collector.collect_features_with_cache(id_datasets, args)
        
        self.gaussian_stats = stats
        self.id_features_cache = all_features  # 缓存ID特征用于后续OOD评估
        logger.info(f"高斯统计收集完成，共 {len(stats)} 个类别")
        logger.info(f"ID特征已缓存，共 {len(all_features)} 个样本")
        
        return stats
    
    def run_complete_workflow(self, id_datasets, ood_datasets, args,
                             classifier_types=None, finetune=True):
        """
        运行完整工作流程（微调+OOD评估）
        
        Args:
            id_datasets: ID数据集列表
            ood_datasets: OOD数据集列表
            args: 训练参数
            classifier_types: 分类器类型列表，None表示使用默认
            finetune: 是否进行模型微调
            
        Returns:
            评估结果字典
        """
        logger.info("开始完整工作流程...")
        
        # 1. 微调模型（如果需要）
        if finetune and not self.finetuned and self.enable_finetuning:
            logger.info("步骤1: 模型微调")
            self.finetune_model(id_datasets, args)
        
        # 2. 收集高斯统计
        logger.info("步骤2: 收集高斯统计")
        stats = self.collect_gaussian_stats(id_datasets, args, batch_mode=True, batch_size=256)
        
        # 3. 构建分类器
        logger.info("步骤3: 构建分类器")
        if classifier_types is None:
            classifier_types = ["lda", "qda", "lowrank_qda"]
        
        classifiers = self.build_classifiers(classifier_types)
        
        # 4. 评估OOD性能
        logger.info("步骤4: 评估OOD性能")
        results = self.evaluate_ood_performance(ood_datasets, args)
        
        # 5. 打印报告
        logger.info("步骤5: 生成报告")
        self.print_summary_report()
        
        logger.info("完整工作流程完成")
        return results
    
    def build_classifiers(self, classifier_types: Union[str, List[str]]) -> Dict[str, nn.Module]:
        """
        构建分类器
        
        Args:
            classifier_types: 分类器类型或类型列表
            
        Returns:
            分类器字典
        """
        if self.gaussian_stats is None:
            raise ValueError("请先收集高斯统计 (调用 collect_gaussian_stats)")
        
        logger.info(f"开始构建分类器: {classifier_types}")
        
        if isinstance(classifier_types, str):
            classifier_types = [classifier_types]
        
        classifiers = self.classifier_builder.build(classifier_types, self.gaussian_stats)
        
        # 存储分类器
        if isinstance(classifiers, dict):
            self.classifiers.update(classifiers)
        else:
            # 单个分类器，使用类型作为键
            if len(classifier_types) == 1:
                self.classifiers[classifier_types[0]] = classifiers
        
        logger.info(f"分类器构建完成: {list(self.classifiers.keys())}")
        
        return self.classifiers
    
    def build_all_classifiers(self) -> Dict[str, nn.Module]:
        """
        构建所有支持类型的分类器
        
        Returns:
            所有分类器的字典
        """
        return self.build_classifiers(["lda", "qda", "lowrank_qda", "ncm", "sgd"])
    
    def evaluate_ood_performance(self, ood_datasets: List[str], args, 
                                classifier_names: Optional[List[str]] = None,
                                max_num_per_dataset: Optional[int] = None) -> Dict[str, Dict]:
        """
        评估OOD性能
        
        Args:
            ood_datasets: OOD数据集列表
            args: 配置参数
            classifier_names: 要评估的分类器名称列表，None表示评估所有
            max_num_per_dataset: 每个测试数据集的最大样本数量，None表示不限制
            
        Returns:
            评估结果字典
        """
        if not self.classifiers:
            raise ValueError("请先构建分类器 (调用 build_classifiers)")
        
        if classifier_names is None:
            classifier_names = list(self.classifiers.keys())
        
        logger.info(f"开始评估 {len(classifier_names)} 个分类器在 {len(ood_datasets)} 个OOD数据集上的性能")
        if max_num_per_dataset is not None:
            logger.info(f"每个测试数据集最大样本数: {max_num_per_dataset}")
        
        # 初始化结果存储
        self.results = {}
        for name in classifier_names:
            self.results[name] = {
                "id_scores": [],
                "ood_scores": {},
                "auroc": {},
                "fpr_at_95_tpr": {},
                "detection_error": {},
                "avg_precision": {}
            }
        
        # 获取测试transform
        _, test_transform = get_transforms(ood_datasets[0])
        
        # 计算ID分数（使用缓存的特征）
        if self.id_features_cache is None:
            raise ValueError("ID特征缓存为空，请先调用 collect_gaussian_stats")
        
        logger.info(f"使用缓存的ID特征计算分数，共 {len(self.id_features_cache)} 个样本")
        
        for name in classifier_names:
            classifier = self.classifiers[name]
            # 直接使用分类器预测缓存的ID特征
            with torch.no_grad():
                probs = classifier.predict_proba(self.id_features_cache.to(self.device))
                max_probs = torch.max(probs, dim=1)[0]
                id_scores = 1.0 - max_probs
                self.results[name]["id_scores"] = id_scores.cpu().numpy()
        
        logger.info("ID分数计算完成")
        
        # 计算OOD分数并评估
        for d_name in ood_datasets:
            logger.info(f"评估数据集: {d_name}")
            
            # 使用 get_xtail_testloader 而不是 get_xtail_trainloader
            # 这样可以控制测试样本数量
            try:
                from utils_data import get_xtail_testloader
                te_loader, _, _ = get_xtail_testloader(
                    root=args.root,
                    dataset_sequence=[d_name],  # 单个数据集
                    transform_test=test_transform,
                    batch_size=32,
                    max_num_per_dataset=max_num_per_dataset
                )
            except (ImportError, AttributeError) as e:
                # 回退到原来的方法
                logger.warning(f"无法导入 get_xtail_testloader，使用 get_xtail_trainloader: {e}")
                _, _, te_loader, _ = get_xtail_trainloader(
                    root=args.root,
                    dataset_name=d_name,
                    transform_train=None,
                    transform_test=test_transform,
                    num_shots=16,
                    batch_size=32
                )
            
            for name in classifier_names:
                classifier = self.classifiers[name]
                detector = SimpleOODDetector(classifier, self.model, self.device)
                
                try:
                    # 计算OOD分数
                    ood_scores = detector.predict_score(te_loader)
                    self.results[name]["ood_scores"][d_name] = ood_scores.cpu().numpy()
                    
                    # 计算评估指标
                    # 注意: 需要先计算ID分数
                    id_scores = self.results[name]["id_scores"]
                    if len(id_scores) > 0 and len(ood_scores) > 0:
                        y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
                        y_scores = np.concatenate([id_scores, ood_scores])
                        
                        # AUROC
                        auroc = roc_auc_score(y_true, y_scores)
                        self.results[name]["auroc"][d_name] = auroc
                        
                        # FPR@95TPR
                        fpr, tpr, _ = roc_curve(y_true, y_scores)
                        tpr_idx = np.where(tpr >= 0.95)[0]
                        if len(tpr_idx) > 0:
                            fpr_at_95_tpr = fpr[tpr_idx[0]]
                        else:
                            fpr_at_95_tpr = 1.0
                        self.results[name]["fpr_at_95_tpr"][d_name] = fpr_at_95_tpr
                        
                        # 检测错误率
                        detection_error = 0.5 * (1 - tpr) + 0.5 * fpr
                        min_detection_error = np.min(detection_error)
                        self.results[name]["detection_error"][d_name] = min_detection_error
                        
                    else:
                        self.results[name]["auroc"][d_name] = 0.0
                        self.results[name]["fpr_at_95_tpr"][d_name] = 1.0
                        self.results[name]["detection_error"][d_name] = 1.0
                        
                except Exception as e:
                    logger.error(f"评估 {name} 在 {d_name} 上失败: {e}")
                    self.results[name]["ood_scores"][d_name] = np.array([])
                    self.results[name]["auroc"][d_name] = 0.0
                    self.results[name]["fpr_at_95_tpr"][d_name] = 1.0
                    self.results[name]["detection_error"][d_name] = 1.0
        
        logger.info("OOD性能评估完成")
        return self.results
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        将结果转换为pandas DataFrame
        
        Returns:
            包含所有评估结果的DataFrame
        """
        if not self.results:
            raise ValueError("请先评估OOD性能 (调用 evaluate_ood_performance)")
        
        data = []
        
        for name in self.results:
            for dataset in self.results[name]["auroc"]:
                row = {
                    "Classifier": name,
                    "Dataset": dataset,
                    "AUROC": self.results[name]["auroc"][dataset] * 100,
                    "FPR@95TPR": self.results[name]["fpr_at_95_tpr"][dataset] * 100,
                    "Detection_Error": self.results[name]["detection_error"][dataset] * 100
                }
                data.append(row)
        
        df = pd.DataFrame(data)
        return df
    
    def print_summary_report(self):
        """
        打印汇总报告
        """
        if not self.results:
            raise ValueError("请先评估OOD性能 (调用 evaluate_ood_performance)")
        
        print("\n" + "="*80)
        print("OOD检测性能汇总报告")
        print("="*80)
        
        df = self.get_results_dataframe()
        
        # 按分类器分组显示
        for name in self.results:
            print(f"\n{'='*40}")
            print(f"分类器: {name.upper()}")
            print(f"{'='*40}")
            
            classifier_df = df[df['Classifier'] == name]
            
            # 显示各数据集性能
            print("\n各数据集性能:")
            print("-" * 60)
            print(f"{'Dataset':<15} | {'AUROC':<10} | {'FPR@95TPR':<12} | {'Detection Error':<15}")
            print("-" * 60)
            
            for _, row in classifier_df.iterrows():
                print(f"{row['Dataset']:<15} | {row['AUROC']:>9.2f}% | {row['FPR@95TPR']:>11.2f}% | {row['Detection_Error']:>14.2f}%")
            
            # 计算全局平均值
            if len(classifier_df) > 0:
                avg_auroc = classifier_df['AUROC'].mean()
                avg_fpr = classifier_df['FPR@95TPR'].mean()
                avg_error = classifier_df['Detection_Error'].mean()
                
                print("-" * 60)
                print(f"{'Global Avg':<15} | {avg_auroc:>9.2f}% | {avg_fpr:>11.2f}% | {avg_error:>14.2f}%")
        
        print("\n" + "="*80)
        print("报告结束")
        print("="*80)
    
    def get_classifier(self, name: str) -> Optional[nn.Module]:
        """
        获取指定名称的分类器
        
        Args:
            name: 分类器名称
            
        Returns:
            分类器实例，如果不存在则返回None
        """
        return self.classifiers.get(name)
    
    def get_all_classifier_names(self) -> List[str]:
        """
        获取所有分类器名称
        
        Returns:
            分类器名称列表
        """
        return list(self.classifiers.keys())
    
    def clear_results(self):
        """
        清除所有结果
        """
        self.results = {}
        logger.info("结果已清除")
    
    def __str__(self):
        """
        返回管道的字符串表示
        """
        stats_info = f"高斯统计: {len(self.gaussian_stats) if self.gaussian_stats else 0} 个类别" if self.gaussian_stats else "高斯统计: 未收集"
        classifiers_info = f"分类器: {len(self.classifiers)} 个" if self.classifiers else "分类器: 未构建"
        results_info = f"结果: {len(self.results)} 个评估" if self.results else "结果: 未评估"
        
        return f"OODPipeline(设备: {self.device}, {stats_info}, {classifiers_info}, {results_info})"


class SimpleOODPipeline:
    """
    简化的OOD管道
    提供更简单的API用于快速评估
    """
    
    def __init__(self, model, id_datasets: List[str], ood_datasets: List[str], args, enable_finetuning=False, finetune_kwargs=None, max_test_samples=None):
        """
        初始化简化管道
        
        Args:
            model: CLIP模型（可以是未训练或已训练）
            id_datasets: ID数据集列表
            ood_datasets: OOD数据集列表
            args: 配置参数
            enable_finetuning: 是否启用微调功能
            finetune_kwargs: 微调参数字典
            max_test_samples: 每个测试数据集的最大样本数量，None表示不限制
        """
        self.pipeline = OODPipeline(model, args.device, enable_finetuning, finetune_kwargs)
        self.id_datasets = id_datasets
        self.ood_datasets = ood_datasets
        self.args = args
        self.max_test_samples = max_test_samples
        
    def run_full_evaluation(self, classifier_types: Union[str, List[str]] = ["lda", "qda", "lowrank_qda"], finetune=True, max_test_samples=None) -> pd.DataFrame:
        """
        运行完整评估
        
        Args:
            classifier_types: 分类器类型列表
            finetune: 是否进行模型微调
            max_test_samples: 每个测试数据集的最大样本数量，None表示不限制
            
        Returns:
            评估结果的DataFrame
        """
        if max_test_samples is None:
            max_test_samples = self.max_test_samples
            
        print(f"\n开始完整OOD评估...")
        print(f"ID数据集: {self.id_datasets}")
        print(f"OOD数据集: {self.ood_datasets}")
        print(f"分类器类型: {classifier_types}")
        if max_test_samples is not None:
            print(f"每个测试数据集最大样本数: {max_test_samples}")
        
        # 1. 收集高斯统计
        stats = self.pipeline.collect_gaussian_stats(self.id_datasets, self.args, batch_mode=True, batch_size=256)
        
        # 2. 构建分类器
        classifiers = self.pipeline.build_classifiers(classifier_types)
        
        # 3. 评估OOD性能
        results = self.pipeline.evaluate_ood_performance(self.ood_datasets, self.args, max_num_per_dataset=max_test_samples)
        
        # 4. 获取DataFrame结果
        df = self.pipeline.get_results_dataframe()
        
        # 5. 打印报告
        self.pipeline.print_summary_report()
        
        return df
    
    def run_complete_workflow(self, classifier_types=None, finetune=True):
        """
        运行完整工作流程（微调+OOD评估）
        
        Args:
            classifier_types: 分类器类型列表，None表示使用默认
            finetune: 是否进行模型微调
            
        Returns:
            评估结果字典
        """
        return self.pipeline.run_complete_workflow(self.id_datasets, self.ood_datasets, self.args, classifier_types, finetune)
    
    def get_pipeline(self) -> OODPipeline:
        """
        获取底层管道实例
        
        Returns:
            OODPipeline实例
        """
        return self.pipeline
