#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全面测试 max_num_per_dataset 功能
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils_data import get_transforms, get_xtail_testloader

def test_comprehensive_max_num():
    """全面测试 max_num_per_dataset 功能"""
    print("全面测试 max_num_per_dataset 功能...")
    
    # 设置参数
    root = "/home/raoxuan/projects/data/X-TAIL/"  # 根据实际路径调整
    dataset_sequence = ["food101", "dtd", "eurosat"]
    dataset_name = "aircraft"  # 用于获取变换
    transform_train, transform_test = get_transforms(dataset_name)
    
    # 测试不同的 max_num_per_dataset 值
    test_values = [None, 50, 200, 500, 1000]
    
    for max_num in test_values:
        print(f"\n测试 max_num_per_dataset = {max_num}:")
        test_loader, classnames, indices = get_xtail_testloader(
            root=root,
            dataset_sequence=dataset_sequence,
            transform_test=transform_test,
            batch_size=32,
            max_num_per_dataset=max_num
        )
        
        total_samples = len(test_loader.dataset)
        dataset_instances = test_loader.dataset.dataset_instances
        
        print(f"总样本数: {total_samples}")
        
        # 检查每个数据集的样本数
        for i, dataset_name in enumerate(dataset_sequence):
            dataset_size = len(dataset_instances[i])
            print(f"数据集 {dataset_name}: {dataset_size} 个样本")
            
            # 如果设置了限制，检查是否遵守限制
            if max_num is not None:
                if dataset_size <= max_num:
                    print(f"  ✓ 数据集 {dataset_name} 遵守了 {max_num} 的限制")
                else:
                    print(f"  ✗ 数据集 {dataset_name} 违反了 {max_num} 的限制")
    
    print("\n全面测试完成!")

if __name__ == "__main__":
    test_comprehensive_max_num()