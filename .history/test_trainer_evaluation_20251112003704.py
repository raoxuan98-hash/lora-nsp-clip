
#!/usr/bin/env python3
"""
测试修改后的 Trainer.evaluate 函数
验证数据集-wise 的准确度计算功能
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
import os

# 添加项目路径到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.trainer import Trainer

class MockArgs:
    """模拟参数类"""
    def __init__(self):
        self.device = "cpu"  # 使用CPU进行测试
        self.reference_batch_size = 32
        self.num_workers = 0

def create_test_data():
    """创建测试数据"""
    # 创建模拟数据：3个数据集，每个数据集有3个类别
    # 数据集0: 类别0-2, 数据集1: 类别3-5, 数据集2: 类别6-8
    num_samples_per_dataset = 100
    num_classes = 9
    
    # 生成随机图像数据 (batch_size, channels, height, width)
    images = torch.randn(num_samples_per_dataset * 3, 3, 32, 32)
    
    # 生成标签，确保每个数据集有对应的标签范围
    labels = []
    for dataset_id in range(3):
        start_class = dataset_id * 3
        for _ in range(num_samples_per_dataset):
            # 随机选择当前数据集的类别
            label = start_class + torch.randint(0, 3, (1,)).item()
            labels.append(label)
    
    labels = torch.tensor(labels)
    
    # 创建数据集和数据加载器
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    return dataloader

def test_evaluation():
    """测试评估函数"""
    print("创建测试数据...")
    test_loader = create_test_data()
    
    # 创建类别名称
