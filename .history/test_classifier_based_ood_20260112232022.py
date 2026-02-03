#!/usr/bin/env python
"""
测试ClassifierBasedOODDetector类的导入和基本功能
不进行实际的联合微调训练
"""
import torch
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入检测器类
try:
    from demo_ood import ClassifierBasedOODDetector
    print("✓ 成功导入 ClassifierBasedOODDetector 类")
    
    print("\n测试创建不同类型分类器的检测器:")
    
    # 创建一个模拟的CLIP模型
    class MockModel:
        def __init__(self):
            self.vision_model = MockVisionModel()
            self.logit_scale = torch.nn.Parameter(torch.tensor(4.6052))
            
        def get_image_features(self, img):
            return torch.randn(img.shape[0], 512)
            
        def eval(self):
            pass
            
    class MockVisionModel:
        def get_params(self):
            return []
    
    # 创建模型实例
    mock_model = MockModel()
    
    # 1. 测试 LDA 分类器检测器
    print("  ✓ 测试 LDA 分类器检测器...")
    lda_detector = ClassifierBasedOODDetector(
        mock_model, 
        classifier_type="lda",
        reg_alpha=0.3
    )
    print("    ✓ ClassifierBasedOODDetector (LDA) 创建成功")
    
    # 2. 测试 Low-rank QDA 分类器检测器
    print("  ✓ 测试 Low-rank QDA 分类器检测器...")
    lowrank_qda_detector = ClassifierBasedOODDetector(
        mock_model,
        classifier_type="lowrank_qda",
        qda_reg_alpha1=0.2,
        qda_reg_alpha2=0.2,
        qda_reg_alpha3=0.2,
        rank=64
    )
    print("    ✓ ClassifierBasedOODDetector (Low-rank QDA) 创建成功")
    
    # 3. 测试 QDA 分类器检测器
    print("  ✓ 测试 QDA 分类器检测器...")
    qda_detector = ClassifierBasedOODDetector(
        mock_model,
        classifier_type="qda",
        qda_reg_alpha1=0.2,
        qda_reg_alpha2=0.2,
        qda_reg_alpha3=0.2,
    )
    print("    ✓ ClassifierBasedOODDetector (QDA) 创建成功")
    
    print("\n✓ 所有检测器类导入和创建测试通过！")
    print("\n验证成功：")
    print("1. ClassifierBasedOODDetector 类已成功导入")
    print("2. LDA 分类器检测器可以正确创建")
    print("3. Low-rank QDA 分类器检测器可以正确创建")
    print("4. QDA 分类器检测器可以正确创建")
    print("5. 所有参数传递正确，无语法错误")
    
except ImportError as e:
    print(f"✗ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
except Exception as e:
    print(f"✗ 测试过程中出错: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n测试完成！")
