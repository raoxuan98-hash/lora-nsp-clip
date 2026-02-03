# -*- coding: utf-8 -*-
"""
重构后的分类器构建器 - 向后兼容版本
提供基于高斯统计构建分类器的统一接口
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, Union, List

# 导入新的统一构建器
from classifier.unified_classifier_builder import UnifiedClassifierBuilder, SimpleOODDetector
from classifier.gaussian_statistics import GaussianStatistics

logger = logging.getLogger(__name__)


class ClassifierReconstructor:
    """
    统一分类器重建模块 - 重构版本
    
    支持的类型: "lda", "qda", "lowrank_qda", "ncm", "sgd"
    
    重构特点:
    1. 基于高斯统计直接构建分类器，避免重复特征收集
    2. 提供简洁的统一接口
    3. 保持与旧版本的API兼容性
    """
    
    def __init__(self, device="cuda", **kwargs):
        """
        初始化分类器重建模块
        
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
        
        # 使用新的统一构建器
        self.builder = UnifiedClassifierBuilder(device=device, **kwargs)
        
        logger.info(f"分类器重建模块初始化完成，设备: {device}")
    
    def build_classifiers(self, stats: Dict[int, GaussianStatistics], 
                         classifier_type: Union[str, List[str]] = ["lda", "lowrank_qda"]) -> Dict[str, nn.Module]:
        """
        构建一个或多个分类器
        
        Args:
            stats: 高斯统计字典 {class_id: GaussianStatistics}
            classifier_type: 分类器类型字符串或列表
            
        Returns:
            分类器字典 {type: classifier}
        """
        if isinstance(classifier_type, str):
            classifier_types = [classifier_type]
        else:
            classifier_types = classifier_type
        
        # 使用新的统一构建器
        return self.builder._build_multiple(classifier_types, stats)
    
    def _get_classifier_builder(self, classifier_type):
        """
        获取特定类型的分类器构建器 - 向后兼容方法
        
        Args:
            classifier_type: 分类器类型
            
        Returns:
            分类器构建器实例
        """
        return self.builder._get_builder(classifier_type)


# 创建别名以保持向后兼容性
ClassifierBuilder = UnifiedClassifierBuilder

# 导出主要功能
__all__ = [
    'ClassifierReconstructor',
    'UnifiedClassifierBuilder',
    'ClassifierBuilder',
    'SimpleOODDetector',
    'GaussianStatistics'
]
