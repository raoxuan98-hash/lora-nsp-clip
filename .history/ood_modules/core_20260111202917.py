# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 核心模块
包含 OODDetectionBenchmark 主类，负责注册检测器和管理结果
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
import pandas as pd


class OODDetectionBenchmark:
    """
    系统性的 OOD 检测器比较框架 - 核心类
    """
    def __init__(self, model, args, id_datasets: List[str], ood_datasets: List[str]):
        """
        初始化基准测试框架
        
        Args:
            model: 特征提取模型 (CLIP)
            args: 配置参数
            id_datasets: In-Distribution 数据集列表
            ood_datasets: Out-of-Distribution 数据集列表
        """
        self.model = model
        self.args = args
        self.id_datasets = id_datasets
        self.ood_datasets = ood_datasets
        self.detectors = {}
        self.results = {}
        
    def register_detector(self, name: str, detector):
        """
        注册一个 OOD 检测器
        
        Args:
            name: 检测器名称
            detector: 检测器实例，必须实现 fit() 和 predict_score() 方法
        """
        self.detectors[name] = detector
        self.results[name] = {
            "id_scores": [],
            "ood_scores": {},
            "auroc": {},
            "fpr_at_95_tpr": {},
            "detection_error": {},
            "avg_precision": {}
        }
        
    def fit_all_detectors(self):
        """
        训练所有注册的检测器
        """
        print("\n" + "="*60)
        print("训练所有 OOD 检测器")
        print("="*60)
        
        for name, detector in self.detectors.items():
            print(f"\n训练 {name} 检测器...")
            if hasattr(detector, 'fit'):
                try:
                    detector.fit(self.id_datasets, self.args)
                    print(f"  {name} 训练完成")
                except Exception as e:
                    print(f"  {name} 训练失败: {e}")
            else:
                print(f"警告: {name} 检测器没有 fit 方法，跳过训练")
                
    def get_detector(self, name: str):
        """
        获取已注册的检测器
        
        Args:
            name: 检测器名称
            
        Returns:
            检测器实例，如果不存在则返回 None
        """
        return self.detectors.get(name)
    
    def get_results(self, name: Optional[str] = None):
        """
        获取结果
        
        Args:
            name: 检测器名称，如果为 None 则返回所有结果
            
        Returns:
            指定检测器的结果或所有结果
        """
        if name is None:
            return self.results
        return self.results.get(name)
    
    def clear_results(self):
        """
        清除所有结果
        """
        for name in self.detectors:
            self.results[name] = {
                "id_scores": [],
                "ood_scores": {},
                "auroc": {},
                "fpr_at_95_tpr": {},
                "detection_error": {},
                "avg_precision": {}
            }
    
    def get_detector_names(self) -> List[str]:
        """
        获取所有已注册检测器的名称
        
        Returns:
            检测器名称列表
        """
        return list(self.detectors.keys())
    
    def get_dataset_names(self) -> Tuple[List[str], List[str]]:
        """
        获取数据集名称
        
        Returns:
            (ID 数据集列表, OOD 数据集列表)
        """
        return self.id_datasets, self.ood_datasets
    
    def __str__(self):
        """
        返回框架的字符串表示
        """
        return (f"OODDetectionBenchmark(ID datasets: {len(self.id_datasets)}, "
                f"OOD datasets: {len(self.ood_datasets)}, "
                f"Detectors: {len(self.detectors)})")
    
    def __repr__(self):
        return self.__str__()