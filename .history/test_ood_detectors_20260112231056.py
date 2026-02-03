#!/usr/bin/env python
"""
测试OOD检测器导入和基本功能
"""
import torch
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入检测器类
try:
    from demo_ood import (
        MahalanobisOODDetector,
        LDA_OODDetector,
        ClassifierBasedOODDetector
    )
    print("✓ 成功导入所有检测器类")
    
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
    
    # 测试创建各种检测器
    print("\n测试创建检测器实例:")
    
    # 1. Mahalanobis 检测器
    maha_detector = MahalanobisOODDetector(mock_model)
    print(f"  ✓ MahalanobisOODDetector 创建成功")
    
    # 2. LDA (sklearn) 检测器
    lda_detector = LDA_OODDetector(mock_model)
    print(f"  ✓ LDA_OODDetector 创建成功")
    
    # 3. LDA (Classifier模块) 检测器
    lda_classifier_detector = ClassifierBasedOODDetector(
        mock_model, 
        classifier_type="lda",
        reg_alpha=0.3
    )
    print(f"  ✓ ClassifierBasedOODDetector (LDA) 创建成功")
    
    # 4. Low-rank QDA (Classifier模块) 检测器
    lowrank_qda_detector = ClassifierBasedOODDetector(
        mock_model,
        classifier_type="lowrank_qda",
        qda_reg_alpha1=0.2,
        qda_reg_alpha2=0.2,
        qda_reg_alpha3=0.2,
        rank=64
    )
    print(f"  ✓ ClassifierBasedOODDetector (Low-rank QDA) 创建成功")
    
    print("\n✓ 所有检测器类导入和创建测试通过！")
    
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
