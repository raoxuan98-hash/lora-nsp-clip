#!/usr/bin/env python
"""
验证在 demo_ood.py 中成功集成了 LDA 和 Low_rank QDA 分类器作为 OOD 检测器
不执行实际的训练
"""
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("验证集成: LDA 和 Low_rank QDA 分类器作为 OOD 检测器")
print("=" * 60)

# 1. 检查是否成功导入所有必要的类
print("\n1. 检查类导入...")
try:
    # 导入 demo_ood 中的类
    from demo_ood import (
        MahalanobisOODDetector,
        LDA_OODDetector,
        ClassifierBasedOODDetector
    )
    print("   ✓ 成功导入 MahalanobisOODDetector")
    print("   ✓ 成功导入 LDA_OODDetector (sklearn)")
    print("   ✓ 成功导入 ClassifierBasedOODDetector")
except ImportError as e:
    print(f"   ✗ 导入失败: {e}")
    sys.exit(1)

# 2. 检查 classifier 模块中的类
print("\n2. 检查 classifier 模块...")
try:
    from classifier.da_classifier_builder import (
        LDAClassifierBuilder,
        LowRankQDAClassifierBuilder,
        RegularQDAClassifierBuilder
    )
