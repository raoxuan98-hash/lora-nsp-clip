# -*- coding: utf-8 -*-
"""
NCM分类器构建器
构建最近类均值分类器
"""
import torch
import torch.nn as nn
import time
import logging
from typing import Dict

from classifier.base_classifier_builder import BaseClassifierBuilder
from classifier.ncm_classifier import NCMClassifier
from classifier.gaussian_statistics import GaussianStatistics


def log_time_usage(operation_name: str, start_time: float, end_time: float):
    """记录时间损耗情况"""
    elapsed_time = end_time - start_time
    logging.info(f"[Time] {operation_name}: {elapsed_time:.4f}s")


class NCMClassifierBuilder(BaseClassifierBuilder):
    """
    NCM分类器构建器
    基于余弦相似度的最近类均值分类器
    """
    
    def __init__(self, device="cuda"):
        """
        初始化NCM分类器构建器
        
        Args:
            device: 计算设备
        """
        self.device = device
    
    def build(self, stats_dict: Dict[int, GaussianStatistics]) -> nn.Module:
        """
        构建NCM分类器
        
        Args:
            stats_dict: 高斯统计字典
            
        Returns:
            NCM分类器实例
        """
        start_time = time.time()
        
        # 创建NCM分类器
        classifier = NCMClassifier(
            stats_dict=stats_dict,
            class_priors=None,  # 使用均匀先验
            device=self.device
        )
        
        end_time = time.time()
        log_time_usage("NCM Classifier build", start_time, end_time)
        
        return classifier
