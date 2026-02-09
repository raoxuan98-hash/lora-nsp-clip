"""
调试MNIST评估问题
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
import numpy as np

from configs import ExperimentConfig
from data import DataLoaderManager, get_transforms
from pipelines import (
    PipelineOrchestrator, ModelState, StatsCache,
    TrainingPipeline, InferencePipeline
)


def debug_mode1():
    """调试Mode 1下的MNIST评估"""
    
    print("=" * 70)
    print("调试MNIST评估问题")
    print("=" * 70)
    
    # 1. 加载检查点
    cache_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_stats_cache.pkl'
    
    with open(cache_path, 'rb') as f:
        cache_data = pickle.load(f)
    
    print("\n[1] StatsCache分析:")
    print(f"  类别统计量数: {len(cache_data['class_stats'])}")
    print(f"  数据集到类别映射: {list(cache_data['dataset_to_classes'].keys())}")
    
    for dataset_name, class_ids in cache_data['dataset_to_classes'].items():
        print(f"    {dataset_name}: {len(class_ids)} classes, IDs: {min(class_ids)}-{max(class_ids)}")
    
    # 2. 加载数据并检查标签
    print("\n[2] 数据标签检查:")
    
    data_root = "/home/raoxuan/projects/data/X-TAIL/"
    data_manager = DataLoaderManager(
        root=data_root,
        batch_size=32,
        num_workers=4,
        num_shots=16,
    )
    
    # 加载MNIST数据
    train_transform, test_transform = get_transforms("mnist")
    train_loader, _, test_loader, class_names = data_manager.get_train_loaders(
        dataset_name="mnist",
        transform_train=train_transform,
        transform_test=test_transform,
    )
    
    print(f"  MNIST类别数: {len(class_names)}")
    print(f"  MNIST类别名: {class_names[:5]}...")
    
    # 检查数据加载器中的标签范围
    all_labels = []
    for _, labels in train_loader:
        all_labels.extend(labels.numpy())
    
    print(f"  训练集标签范围: {min(all_labels)} - {max(all_labels)}")
    print(f"  训练集唯一标签: {sorted(set(all_labels))}")
    
    # 3. 测试分类器
    print("\n[3] 分类器测试:")
    
    config = ExperimentConfig(
        name="debug",
        output_dir="./outputs/debug",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    
    # 创建Pipeline
    training_pipeline = TrainingPipeline(config.training)
    
    # 加载模型
    model_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_model.pth'
    model_dict = torch.load(model_path)
    
    print(f"  模型状态字典keys数: {len(model_dict)}")
    
    # 手动初始化模型
    training_pipeline._initialize_models()
    training_pipeline._model.load_state_dict(model_dict)
    model = training_pipeline._model
    processor = training_pipeline._processor
    
    # 构建zero-shot分类器
    inference_pipeline = InferencePipeline(config.inference)
    inference_pipeline._model = model
    inference_pipeline._processor = processor
    
    # 构建aircraft和mnist的zero-shot分类器
    aircraft_classes = [f"aircraft_{i}" for i in range(100)]
    mnist_classes = [f"mnist_{i}" for i in range(10)]
    
    print(f"\n  构建Zero-shot分类器...")
    aircraft_zs = inference_pipeline._build_zeroshot_classifier(model, aircraft_classes)
    mnist_zs = inference_pipeline._build_zeroshot_classifier(model, mnist_classes)
    
    print(f"    Aircraft ZS shape: {aircraft_zs.shape}")
    print(f"    MNIST ZS shape: {mnist_zs.shape}")
    
    # 拼接
    combined_zs = torch.cat([aircraft_zs, mnist_zs], dim=1)
    print(f"    Combined ZS shape: {combined_zs.shape}")
    
    # 4. 测试前向传播
    print("\n[4] 前向传播测试:")
    
    # 获取一批MNIST数据
    images, labels = next(iter(test_loader))
    images = images.to(config.device)
    labels = labels.to(config.device)
    
    print(f"  输入图像shape: {images.shape}")
    print(f"  标签: {labels.cpu().numpy()}")
    
    with torch.no_grad():
        # 提取特征
        features = model.get_image_features(images)
        features = features / features.norm(dim=-1, keepdim=True)
        print(f"  特征shape: {features.shape}")
        
        # Zero-shot预测
        logits = torch.matmul(features, combined_zs)
        print(f"  Logits shape: {logits.shape}")
        
        preds = logits.argmax(dim=1)
        print(f"  预测结果: {preds.cpu().numpy()}")
        print(f"  正确标签: {labels.cpu().numpy()}")
        
        # 检查预测值范围
        print(f"  预测值范围: {preds.min().item()} - {preds.max().item()}")
        print(f"  期望范围: 100-109 (MNIST的类别ID)")
        
        # 计算准确率（假设标签需要偏移）
        correct_shifted = (preds == labels + 100).float().mean()
        correct_original = (preds == labels).float().mean()
        
        print(f"\n  原始标签匹配准确率: {correct_original.item():.2%}")
        print(f"  偏移后标签匹配准确率: {correct_shifted.item():.2%}")
    
    print("\n" + "=" * 70)
    print("调试结论:")
    print("=" * 70)
    
    if correct_shifted > correct_original:
        print("✓ 发现问题: MNIST评估时标签需要加上100的偏移！")
        print("  建议: 在EvaluationPipeline中正确处理标签偏移")
    else:
        print("? 需要进一步调查")


if __name__ == "__main__":
    try:
        debug_mode1()
    except Exception as e:
        print(f"\n❌ 调试失败: {e}")
        import traceback
        traceback.print_exc()
