
#!/usr/bin/env python3
"""
测试demo_dataloader.py的功能（不需要实际数据集）
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scenario_datasets.build_functions import dataset_list


def test_dataset_list():
    """测试数据集列表"""
    print("=== 测试数据集列表 ===")
    print(f"支持的数据集数量: {len(dataset_list)}")
    print(f"支持的数据集: {list(dataset_list.keys())}")
    
    # 测试每个数据集类是否可以导入
    for name, cls in dataset_list.items():
        try:
            print(f"✓ {name}: {cls.__name__}")
        except Exception as e:
            print(f"✗ {name}: 导入失败 - {e}")
    
    print()


def test_transforms():
    """测试数据变换"""
    print("=== 测试数据变换 ===")
    try:
        from demo_dataloader import get_transforms
        transform_train, transform_test = get_transforms()
        print("✓ 训练变换创建成功")
        print("✓ 测试变换创建成功")
        print(f"训练变换: {transform_train}")
        print(f"测试变换: {transform_test}")
    except Exception as e:
        print(f"✗ 数据变换测试失败: {e}")
    
    print()


def test_imports():
    """测试必要的导入"""
    print("=== 测试导入 ===")
    try:
        import torch
