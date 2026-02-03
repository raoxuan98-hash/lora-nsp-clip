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
    from classifier.gaussian_statistics import GaussianStatistics
    print("   ✓ 成功导入 LDAClassifierBuilder")
    print("   ✓ 成功导入 LowRankQDAClassifierBuilder")
    print("   ✓ 成功导入 RegularQDAClassifierBuilder")
    print("   ✓ 成功导入 GaussianStatistics")
except ImportError as e:
    print(f"   ✗ 导入失败: {e}")
    sys.exit(1)

# 3. 检查代码结构
print("\n3. 检查代码结构...")
demo_ood_content = None
with open('demo_ood.py', 'r', encoding='utf-8') as f:
    demo_ood_content = f.read()

# 检查是否定义了 ClassifierBasedOODDetector 类
if 'class ClassifierBasedOODDetector:' in demo_ood_content:
    print("   ✓ ClassifierBasedOODDetector 类已定义")
    
    # 检查是否支持 LDA
    if 'classifier_type == "lda"' in demo_ood_content:
        print("   ✓ 支持 LDA 分类器")
    
    # 检查是否支持 lowrank_qda
    if 'classifier_type == "lowrank_qda"' in demo_ood_content:
        print("   ✓ 支持 Low-rank QDA 分类器")
    
    # 检查是否支持 qda
    if 'classifier_type == "qda"' in demo_ood_content:
        print("   ✓ 支持 QDA 分类器")
else:
    print("   ✗ ClassifierBasedOODDetector 类未找到")

# 4. 检查是否在 demo_ood.py 的第20节中集成了四种检测器
print("\n4. 检查集成部分...")
# 检查第20节是否存在
