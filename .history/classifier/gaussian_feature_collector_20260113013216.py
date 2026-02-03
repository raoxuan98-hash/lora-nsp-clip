# -*- coding: utf-8 -*-
"""
高斯特征收集器 - 负责从ID数据集中收集视觉特征并计算高斯统计

主要功能：
1. 使用微调后的CLIP模型提取特征
2. 计算每个类别的均值向量和协方差矩阵
3. 返回标准化的GaussianStatistics字典
"""

import torch
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple
import logging

from classifier.gaussian_statistics import GaussianStatistics
from utils_data import get_xtail_trainloader, get_transforms

logger = logging.getLogger(__name__)


class GaussianFeatureCollector:
    """
    高斯特征收集器
    负责从ID数据集中收集视觉特征并计算每个类别的高斯统计
    """
    
    def __init__(self, model, device="cuda"):
        """
        初始化特征收集器
        
        Args:
            model: 微调后的CLIP模型
            device: 计算设备
        """
        self.model = model
        self.device = device
        self.model.eval()
        
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        编码图像特征
        
        Args:
            images: 输入图像张量 [B, C, H, W]
            
        Returns:
            归一化的特征向量 [B, D]
        """
        with torch.no_grad():
            features = self.model.get_image_features(images.to(self.device))
            features = features / features.norm(dim=-1, keepdim=True)
        return features
    
    def collect_features_from_dataset(self, dataset_name: str, args) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从单个数据集中收集特征
        
        Args:
            dataset_name: 数据集名称
            args: 配置参数
            
        Returns:
            (features, labels): 特征矩阵和标签
        """
        transform, _ = get_transforms(dataset_name)
        
        train_loader, _, _, class_names = get_xtail_trainloader(
            root=args.root,
            dataset_name=dataset_name,
            transform_train=transform,
            transform_test=None,
            num_shots=args.num_shots,
            batch_size=32
        )
        
        all_features = []
        all_labels = []
        
        for images, labels in tqdm(train_loader, desc=f"收集特征: {dataset_name}", leave=False):
            features = self.encode_image(images)
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())
            
        features_tensor = torch.cat(all_features, dim=0)  # [N, D]
        labels_tensor = torch.cat(all_labels, dim=0)      # [N]
        
        return features_tensor, labels_tensor
    
    def collect_features(self, id_datasets: List[str], args) -> Dict[int, GaussianStatistics]:
        """
        从所有ID数据集中收集特征并计算高斯统计
        
        Args:
            id_datasets: ID数据集名称列表
            args: 配置参数
            
        Returns:
            stats_dict: 类别ID到GaussianStatistics的映射
        """
        stats_dict, _ = self.collect_features_with_cache(id_datasets, args)
        return stats_dict
    
    def collect_features_with_unified_transform(self, dataset_name: str, args, transform) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用统一的transform从单个数据集中收集特征
        
        Args:
            dataset_name: 数据集名称
            args: 配置参数
            transform: 统一的图像变换
            
        Returns:
            (features, labels): 特征矩阵和标签
        """
        train_loader, _, _, class_names = get_xtail_trainloader(
            root=args.root,
            dataset_name=dataset_name,
            transform_train=transform,
            transform_test=None,
            num_shots=args.num_shots,
            batch_size=32
        )
        
        all_features = []
        all_labels = []
        
        for images, labels in tqdm(train_loader, desc=f"收集特征: {dataset_name}", leave=False):
            features = self.encode_image(images)
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())
            
        features_tensor = torch.cat(all_features, dim=0)  # [N, D]
        labels_tensor = torch.cat(all_labels, dim=0)      # [N]
        
        return features_tensor, labels_tensor
    
    def collect_features_with_cache(self, id_datasets: List[str], args) -> Tuple[Dict[int, GaussianStatistics], torch.Tensor]:
        """
        从所有ID数据集中收集特征并计算高斯统计，同时返回所有特征
        
        Args:
            id_datasets: ID数据集名称列表
            args: 配置参数
            
        Returns:
            (stats_dict, all_features): 
                - stats_dict: 类别ID到GaussianStatistics的映射
                - all_features: 所有ID数据集的特征张量 [N_total, D]
        """
        logger.info(f"开始从 {len(id_datasets)} 个ID数据集中收集特征...")
        logger.info(f"ID数据集: {id_datasets}")
        
        # 获取统一的transform（与demo_ood.py保持一致）
        transform, _ = get_transforms(id_datasets[0])
        logger.info(f"使用统一的transform（来自{id_datasets[0]}）收集所有ID数据集的特征")
        
        # 收集所有数据集的特征
        all_features_list = []
        all_labels_list = []
        label_offset = 0
        
        for dataset_name in id_datasets:
            features, labels = self.collect_features_with_unified_transform(dataset_name, args, transform)
            # 调整标签以避免冲突
            labels_adjusted = labels + label_offset
            
            all_features_list.append(features)
            all_labels_list.append(labels_adjusted)
            
            # 获取类别数量以计算下一个偏移量
            _, _, _, class_names = get_xtail_trainloader(
                root=args.root,
                dataset_name=dataset_name,
                transform_train=transform,
                transform_test=None,
                num_shots=args.num_shots,
                batch_size=32
            )
            label_offset += len(class_names)
            
        # 合并所有特征和标签
        all_features = torch.cat(all_features_list, dim=0)  # [N_total, D]
        all_labels = torch.cat(all_labels_list, dim=0)      # [N_total]
        
        # 转换为numpy用于计算
        features_np = all_features.numpy()
        labels_np = all_labels.numpy()
        
        # 计算每个类别的统计量
        unique_classes = np.unique(labels_np)
        stats_dict = {}
        
        logger.info(f"计算 {len(unique_classes)} 个类别的高斯统计...")
        
        for class_id in tqdm(unique_classes, desc="计算高斯统计"):
            idx = (labels_np == class_id)
            class_features = features_np[idx]
            
            if len(class_features) < 2:
                logger.warning(f"类别 {class_id} 的样本数不足 ({len(class_features)})，使用伪统计")
                # 对于样本数不足的类别，使用伪统计
                mean = np.mean(class_features, axis=0) if len(class_features) > 0 else np.zeros(features_np.shape[1])
                cov = np.eye(features_np.shape[1]) * 0.1  # 小对角矩阵
            else:
                mean = np.mean(class_features, axis=0)
                cov = np.cov(class_features, rowvar=False)
                
                # 确保协方差矩阵是对称的
                cov = 0.5 * (cov + cov.T)
                
                # 添加正则化以保证正定性（与demo_ood.py保持一致）
                reg_epsilon = 1e-6 * np.eye(cov.shape[0])
                cov += reg_epsilon
                
                # 确保是正定的
                try:
                    np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    logger.warning(f"类别 {class_id} 的协方差矩阵不是正定的，添加更强的正则化")
                    cov += np.eye(cov.shape[0]) * 1e-3
            
            # 转换为torch tensor
            mean_tensor = torch.from_numpy(mean).float()
            cov_tensor = torch.from_numpy(cov).float()
            
            # 创建GaussianStatistics对象（正则化参数与demo_ood.py一致）
            stats = GaussianStatistics(mean_tensor, cov_tensor, reg=1e-6, cholesky=False)
            stats_dict[int(class_id)] = stats
            
        logger.info(f"特征收集完成，共收集 {len(all_labels)} 个样本，{len(unique_classes)} 个类别")
        
        return stats_dict, all_features
    
    def collect_features_batch(self, datasets: List[str], args, batch_size: int = 256) -> Dict[int, GaussianStatistics]:
        """
        批处理版本的特征收集，适用于大数据集
        
        Args:
            datasets: 数据集名称列表
            args: 配置参数
            batch_size: 批处理大小
            
        Returns:
            stats_dict: 类别ID到GaussianStatistics的映射
        """
        stats_dict, _ = self.collect_features_batch_with_cache(datasets, args, batch_size)
        return stats_dict
    
    def collect_features_batch_with_cache(self, datasets: List[str], args, batch_size: int = 256) -> Tuple[Dict[int, GaussianStatistics], torch.Tensor]:
        """
        批处理版本的特征收集，适用于大数据集，同时返回所有特征
        
        Args:
            datasets: 数据集名称列表
            args: 配置参数
            batch_size: 批处理大小
            
        Returns:
            (stats_dict, all_features):
                - stats_dict: 类别ID到GaussianStatistics的映射
                - all_features: 所有ID数据集的特征张量 [N_total, D]
        """
        logger.info(f"开始批处理特征收集，批大小: {batch_size}")
        
        # 获取统一的transform（与demo_ood.py保持一致）
        transform, _ = get_transforms(datasets[0])
        logger.info(f"使用统一的transform（来自{datasets[0]}）进行批处理特征收集")
        
        # 为每个类别预先分配存储
        class_features = {}
        all_features_list = []  # 用于存储所有特征
        all_labels_list = []    # 用于存储所有标签
        label_offset = 0
        
        for dataset_name in datasets:
            train_loader, _, _, class_names = get_xtail_trainloader(
                root=args.root,
                dataset_name=dataset_name,
                transform_train=transform,
                transform_test=None,
                num_shots=args.num_shots,
                batch_size=32
            )
            
            # 初始化类别存储
            for i in range(len(class_names)):
                class_id = i + label_offset
                class_features[class_id] = []
                
            # 处理数据
            for images, labels in tqdm(train_loader, desc=f"批处理: {dataset_name}"):
                labels_adjusted = labels + label_offset
                
                # 分批处理图像以避免内存溢出
                for i in range(0, len(images), batch_size):
                    batch_images = images[i:i+batch_size]
                    batch_labels = labels_adjusted[i:i+batch_size]
                    
                    features = self.encode_image(batch_images)
                    
                    # 按类别存储特征
                    for label, feature in zip(batch_labels, features):
                        class_id = int(label.item())
                        class_features[class_id].append(feature.cpu())
                    
                    # 收集所有特征和标签
                    all_features_list.append(features.cpu())
                    all_labels_list.append(batch_labels.cpu())
            
            label_offset += len(class_names)
        
        # 合并所有特征
        all_features = torch.cat(all_features_list, dim=0)  # [N_total, D]
        
        # 计算统计量
        stats_dict = {}
        
        for class_id, feature_list in tqdm(class_features.items(), desc="计算批处理统计"):
            if not feature_list:
                logger.warning(f"类别 {class_id} 没有特征，跳过")
                continue
                
            # 堆叠特征
            features = torch.stack(feature_list).numpy()
            
            if len(features) < 2:
                logger.warning(f"类别 {class_id} 样本不足，使用伪统计")
                mean = np.mean(features, axis=0) if len(features) > 0 else np.zeros(features.shape[1])
                cov = np.eye(features.shape[1]) * 0.1
            else:
                mean = np.mean(features, axis=0)
                cov = np.cov(features, rowvar=False)
                cov = 0.5 * (cov + cov.T)
                # 正则化参数与demo_ood.py保持一致
                cov += np.eye(cov.shape[0]) * 1e-6
                
            mean_tensor = torch.from_numpy(mean).float()
            cov_tensor = torch.from_numpy(cov).float()
            
            stats = GaussianStatistics(mean_tensor, cov_tensor, reg=1e-6, cholesky=False)
            stats_dict[class_id] = stats
            
        logger.info(f"批处理完成，共处理 {len(class_features)} 个类别")
        return stats_dict, all_features


def compute_gaussian_statistics(features: torch.Tensor, labels: torch.Tensor) -> Dict[int, GaussianStatistics]:
    """
    直接计算给定特征和标签的高斯统计
    
    Args:
        features: 特征张量 [N, D]
        labels: 标签张量 [N]
        
    Returns:
        stats_dict: 类别ID到GaussianStatistics的映射
    """
    features_np = features.numpy()
    labels_np = labels.numpy()
    
    unique_classes = np.unique(labels_np)
    stats_dict = {}
    
    for class_id in unique_classes:
        idx = (labels_np == class_id)
        class_features = features_np[idx]
        
        if len(class_features) < 2:
            mean = np.mean(class_features, axis=0) if len(class_features) > 0 else np.zeros(features_np.shape[1])
            cov = np.eye(features_np.shape[1]) * 0.1
        else:
            mean = np.mean(class_features, axis=0)
            cov = np.cov(class_features, rowvar=False)
            cov = 0.5 * (cov + cov.T)
            # 正则化参数与demo_ood.py保持一致
            cov += np.eye(cov.shape[0]) * 1e-6
            
        mean_tensor = torch.from_numpy(mean).float()
        cov_tensor = torch.from_numpy(cov).float()
        
        stats = GaussianStatistics(mean_tensor, cov_tensor, reg=1e-6, cholesky=False)
        stats_dict[int(class_id)] = stats
        
    return stats_dict
