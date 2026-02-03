#!/usr/bin/env python3
"""
测试OODPipeline中模型引用的更新功能
"""

import torch
import logging
from classifier.ood_pipeline import OODPipeline

# 设置日志
logging.basicConfig(level=logging.INFO)

def test_model_update():
    """
    测试模型微调后模型引用是否被正确更新
    """
    print("测试开始...")
    
    # 创建一个简单的模拟模型
    class MockModel:
        def __init__(self):
            self.vision_model = MockVisionModel()
            self.logit_scale = torch.nn.Parameter(torch.tensor(4.6052))
            
        def get_image_features(self, images):
            return torch.randn(images.shape[0], 512)
            
        def get_text_features(self, **kwargs):
            return torch.randn(kwargs['input_ids'].shape[0], 512)
            
        def eval(self):
            pass
            
        def train(self):
            pass
            
        def to(self, device):
            return self
    
    class MockVisionModel:
        def get_params(self):
            return [torch.nn.Parameter(torch.randn(10, 10))]
    
    # 创建测试参数
    class Args:
        def __init__(self):
            self.root = "test_root"
            self.num_shots = 16
            self.batch_size = 32
            self.device = "cpu"
    
    print("1. 创建OODPipeline实例...")
    mock_model = MockModel()
    pipeline = OODPipeline(model=mock_model, device="cpu", enable_finetuning=True)
    
    # 检查初始状态
    print(f"初始状态 - finetuned: {pipeline.finetuned}")
    print(f"feature_collector.model is mock_model: {pipeline.feature_collector.model is mock_model}")
    
    # 模拟微调过程
    print("\n2. 模拟模型微调...")
    # 创建一个新的模型实例作为"微调后"的模型
    finetuned_model = MockModel()
    pipeline.model = finetuned_model
    pipeline.finetuned = True
    
    # 手动调用更新方法
    print("\n3. 调用_update_model_references方法...")
    pipeline._update_model_references()
    
    # 检查更新后的状态
    print(f"\n4. 检查更新后的状态...")
    print(f"finetuned: {pipeline.finetuned}")
    print(f"feature_collector.model is finetuned_model: {pipeline.feature_collector.model is finetuned_model}")
    print(f"id_features_cache is None: {pipeline.id_features_cache is None}")
    print(f"gaussian_stats is None: {pipeline.gaussian_stats is None}")
    print(f"classifiers is empty: {len(pipeline.classifiers) == 0}")
    
    # 验证关键点
    if pipeline.feature_collector.model is finetuned_model:
        print("\n✅ 测试通过: feature_collector中的模型引用已正确更新")
        return True
    else:
        print("\n❌ 测试失败: feature_collector中的模型引用未正确更新")
        return False

def test_collect_gaussian_stats():
    """
    测试collect_gaussian_stats方法是否会调用模型更新
    """
    print("\n\n测试collect_gaussian_stats方法...")
    
    class MockModel:
        def __init__(self):
            self.vision_model = MockVisionModel()
            self.logit_scale = torch.nn.Parameter(torch.tensor(4.6052))
            
        def get_image_features(self, images):
            return torch.randn(images.shape[0], 512)
            
        def eval(self):
            pass
            
        def train(self):
            pass
    
    class MockVisionModel:
        def get_params(self):
            return [torch.nn.Parameter(torch.randn(10, 10))]
    
    class MockArgs:
        def __init__(self):
            self.root = "test_root"
            self.num_shots = 16
            self.batch_size = 32
            self.device = "cpu"
    
    # 创建测试实例
    mock_model = MockModel()
    pipeline = OODPipeline(model=mock_model, device="cpu", enable_finetuning=True)
    
    # 检查初始状态
    original_model = pipeline.feature_collector.model
    
    # 这里我们无法真正运行微调，因为需要实际数据和模型
