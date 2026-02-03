#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 max_num_per_dataset 功能
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils_data import get_transforms, get_xtail_testloader

def test_max_num_per_dataset():
    """测试 max_num_per_dataset 功能是否正常工作"""
    print("测试 max_num_per_dataset 功能...")
    
    # 设置参数
    root = "/home/raoxuan/projects/data/X-TAIL/"  # 根据实际路径调整
    dataset_sequence = ["food101", "dtd", "eurosat"]
    dataset_name = "aircraft"  # 用于获取变换
    transform_train, transform_test = get_transforms(dataset_name)
    
    # 测试不限制样本数量的情况
    print("\n1. 测试不限制样本数量的情况:")
    test_loader, classnames, indices = get_xtail_testloader(
        root=root,
        dataset_sequence=dataset_sequence,
        transform_test=transform_test,
        batch_size=32,
        max_num_per_dataset=None
    )
    
    total_samples = len(test_loader.dataset)
    print(f"总样本数: {total_samples}")
    
    # 测试限制每个数据集样本数量的情况
    print("\n2. 测试限制每个数据集样本数量的情况 (每个数据集最多100个样本):")
    test_loader_limited, classnames_limited, indices_limited = get_xtail_testloader(
        root=root,
        dataset_sequence=dataset_sequence,
        transform_test=transform_test,
        batch_size=32,
        max_num_per_dataset=100
    )
    
    total_samples_limited = len(test_loader_limited.dataset)
    print(f"限制后总样本数: {total_samples_limited}")
    
    # 验证样本数是否正确减少
    expected_max_samples = 100 * len(dataset_sequence)
    if total_samples_limited <= expected_max_samples:
        print(f"✓ 样本数量限制功能正常工作 (实际: {total_samples_limited}, 预期最多: {expected_max_samples})")
    else:
        print(f"✗ 样本数量限制功能异常 (实际: {total_samples_limited}, 预期最多: {expected_max_samples})")
    
    # 测试每个数据集的样本数
    print("\n3. 验证每个数据集的样本数:")
    dataset_sizes = []
    for i, dataset_name in enumerate(dataset_sequence):
        # 计算当前数据集的样本数
        start_idx = indices_limited[i]
        end_idx = indices_limited[i+1] if i+1 < len(indices_limited) else total_samples_limited
        dataset_size = end_idx - start_idx
        dataset_sizes.append(dataset_size)
        print(f"数据集 {dataset_name}: {dataset_size} 个样本")
        
        # 检查是否超过了限制
        if dataset_size > 100:
            print(f"✗ 数据集 {dataset_name} 的样本数超过了限制")
        else:
            print(f"✓ 数据集 {dataset_name} 的样本数在限制范围内")
    
    print("\n测试完成!")

if __name__ == "__main__":
    test_max_num_per_dataset()