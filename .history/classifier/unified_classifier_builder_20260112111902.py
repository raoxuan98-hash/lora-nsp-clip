# -*- coding: utf-8 -*-
"""
统一分类器构建器 - 基于高斯统计直接构建多种分类器

支持的分类器类型：
1. "lda": 线性判别分析
2. "qda": 二次判别分析 (正则化)
3. "lowrank_qda": 低秩二次判别分析
4. "ncm": 最近类均值分类器
5. "sgd": 随机梯度下降分类器
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, Union, List, Optional

from classifier.da_classifier_builder import (
    LDAClassifierBuilder, 
    RegularQDAClassifierBuilder, 
    LowRankQDAClassifierBuilder
)
from classifier.sgd_classifier_builder import SGDClassifierBuilder
from classifier.ncm_classifier_builder import NCMClassifierBuilder
from classifier.gaussian_statistics import GaussianStatistics

logger = logging.getLogger(__name__)


class UnifiedClassifierBuilder:
    """
    统一分类器构建器
    基于高斯统计直接构建多种分类器，避免重复特征收集
    """
    
    def __init__(self, device="cuda", **kwargs):
        """
        初始化统一分类器构建器
        
        Args:
            device: 计算设备
            **kwargs: 分类器特定参数
                - lda_reg_alpha: LDA正则化参数 (默认: 0.1)
                - qda_reg_alpha1: QDA正则化参数1 (默认: 0.20)
                - qda_reg_alpha2: QDA正则化参数2 (默认: 2.00)
                - qda_reg_alpha3: QDA正则化参数3 (默认: 0.40)
                - rank: 低秩QDA的秩 (默认: 64)
        """
        self.device = device
        self.kwargs = kwargs
        
        # 设置默认参数
        self.lda_reg_alpha = kwargs.get('lda_reg_alpha', 0.1)
        self.qda_reg_alpha1 = kwargs.get('qda_reg_alpha1', 0.20)
        self.qda_reg_alpha2 = kwargs.get('qda_reg_alpha2', 2.00)
        self.qda_reg_alpha3 = kwargs.get('qda_reg_alpha3', 0.40)
        self.rank = kwargs.get('rank', 64)
        
        logger.info(f"统一分类器构建器初始化完成，设备: {device}")
        
    def build(self, classifier_type: Union[str, List[str]], 
              stats: Dict[int, GaussianStatistics]) -> Union[nn.Module, Dict[str, nn.Module]]:
        """
        构建一个或多个分类器
        
        Args:
            classifier_type: 分类器类型字符串或列表
            stats: 高斯统计字典 {class_id: GaussianStatistics}
            
        Returns:
            单个分类器或分类器字典
        """
        if isinstance(classifier_type, str):
            return self._build_single(classifier_type, stats)
        else:
            return self._build_multiple(classifier_type, stats)
    
    def _build_single(self, classifier_type: str, stats: Dict[int, GaussianStatistics]) -> nn.Module:
        """
        构建单个分类器
        """
        builder = self._get_builder(classifier_type)
        if builder is None:
            raise ValueError(f"未知的分类器类型: {classifier_type}")
            
        classifier = builder.build(stats)
        logger.info(f"已构建 {classifier_type.upper()} 分类器")
        return classifier
    
    def _build_multiple(self, classifier_types: List[str], 
                        stats: Dict[int, GaussianStatistics]) -> Dict[str, nn.Module]:
        """
        构建多个分类器
        """
        classifiers = {}
        
        for cls_type in classifier_types:
            try:
                classifier = self._build_single(cls_type, stats)
                classifiers[cls_type] = classifier
            except Exception as e:
                logger.error(f"构建 {cls_type} 分类器失败: {e}")
                
        return classifiers
    
    def _get_builder(self, classifier_type: str):
        """
        获取特定类型的分类器构建器
        """
        if classifier_type == "lda":
            return LDAClassifierBuilder(
                reg_alpha=self.lda_reg_alpha,
                device=self.device
            )
            
        elif classifier_type == "qda":
            return RegularQDAClassifierBuilder(
                qda_reg_alpha1=self.qda_reg_alpha1,
                qda_reg_alpha2=self.qda_reg_alpha2,
                qda_reg_alpha3=self.qda_reg_alpha3,
                device=self.device
            )
            
        elif classifier_type == "lowrank_qda":
            return LowRankQDAClassifierBuilder(
                rank=self.rank,
                qda_reg_alpha1=self.qda_reg_alpha1,
                qda_reg_alpha2=self.qda_reg_alpha2,
                qda_reg_alpha3=self.qda_reg_alpha3,
                device=self.device
            )
            
        elif classifier_type == "ncm":
            return NCMClassifierBuilder(device=self.device)
            
        elif classifier_type == "sgd":
            return SGDClassifierBuilder(device=self.device)
            
        return None
    
    def build_all(self, stats: Dict[int, GaussianStatistics]) -> Dict[str, nn.Module]:
        """
        构建所有支持类型的分类器
        
        Args:
            stats: 高斯统计字典
            
        Returns:
            所有分类器的字典
        """
        all_types = ["lda", "qda", "lowrank_qda", "ncm", "sgd"]
        return self._build_multiple(all_types, stats)


class SimpleOODDetector:
    """
    简单的OOD检测器包装类
    将分类器包装为OOD检测器
    """
    
    def __init__(self, classifier: nn.Module, device="cuda"):
        """
        初始化OOD检测器
        
        Args:
            classifier: 已构建的分类器
            device: 计算设备
        """
        self.classifier = classifier
        self.device = device
        self.classifier.to(device)
        self.classifier.eval()
        
    def predict_score(self, loader) -> torch.Tensor:
        """
        预测OOD分数
        
        Args:
            loader: 数据加载器
            
        Returns:
            OOD分数张量
        """
        scores = []
        
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(self.device)
                
                # 直接使用分类器的 forward 方法
                # 注意：我们需要提取特征，但分类器期望输入特征
                # 实际上，分类器应该是包装了特征提取的分类器
                # 这里我们假设分类器已经有 encode_image 方法
                # 对于实际情况，需要根据具体分类器调整
                
                # 尝试获取特征
                if hasattr(self.classifier, 'encode_image'):
                    features = self.classifier.encode_image(images)
                else:
                    # 如果分类器没有 encode_image 方法，可能需要其他方式
                    # 这里我们假设分类器可以直接处理图像
                    features = images
                    
                if hasattr(self.classifier, 'normalize_features') and callable(getattr(self.classifier, 'normalize_features')):
                    features = self.classifier.normalize_features(features)
                else:
                    # 默认归一化
                    features = features / features.norm(dim=-1, keepdim=True)
                
                # 使用分类器的预测概率
                probs = self.classifier.predict_proba(features)
                max_probs = torch.max(probs, dim=1)[0]
                
                # OOD分数 = 1 - 最大概率
                batch_scores = 1.0 - max_probs
                scores.append(batch_scores)
                
        return torch.cat(scores, dim=0)
    
    def to(self, device):
        """
        移动模型到指定设备
        """
        self.device = device
        self.classifier.to(device)
        return self


# 兼容性别名
ClassifierBuilder = UnifiedClassifierBuilder
