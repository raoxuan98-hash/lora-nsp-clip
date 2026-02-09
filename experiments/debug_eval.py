"""
调试评估流程
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
import numpy as np

# 加载检查点
cache_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_stats_cache.pkl'
with open(cache_path, 'rb') as f:
    cache_data = pickle.load(f)

print("StatsCache:")
print(f"  类别数: {len(cache_data['class_stats'])}")
print(f"  数据集: {list(cache_data['dataset_to_classes'].keys())}")

# 检查Flowers数据集
from data import DataLoaderManager, get_transforms
data_root = "/home/raoxuan/projects/data/X-TAIL/"
data_manager = DataLoaderManager(root=data_root, batch_size=32, num_workers=4, num_shots=16)

train_transform, test_transform = get_transforms("flowers")
_, _, test_loader, class_names = data_manager.get_train_loaders(
    dataset_name="flowers",
    transform_train=train_transform,
    transform_test=test_transform,
)

print(f"\nFlowers:")
print(f"  类别数: {len(class_names)}")
print(f"  测试样本: {len(test_loader.dataset)}")

# 检查标签
all_labels = []
for _, labels in test_loader:
    all_labels.extend(labels.numpy())

print(f"  标签范围: {min(all_labels)} - {max(all_labels)}")
print(f"  唯一标签: {len(set(all_labels))}")

# 期望的偏移
offset = 110
print(f"\n期望偏移后标签: {min(all_labels) + offset} - {max(all_labels) + offset}")

# 问题：评估时如果预测是186（偏移后），但标签+偏移也是186，应该匹配
# 如果准确率0%，说明预测可能是0-101（未偏移的Flowers类别），而标签+偏移是110-211

print("\n可能的问题:")
print("  - 预测输出范围: 可能是0-101（仅Flowers类别）")
print("  - 期望范围: 110-211（Flowers在全局类别中的位置）")
print("  - 解决方案: 需要给预测也加上偏移，或者确保分类器输出全局类别ID")
