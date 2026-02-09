"""
完整Pipeline测试脚本

测试从训练到推理的完整流程
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, TensorDataset

from configs import ExperimentConfig
from pipelines import (
    PipelineOrchestrator, TaskContext, ModelState, StatsCache,
    TrainingPipeline, InferencePipeline, SimpleEvaluationPipeline
)


def create_mock_dataloader(num_samples=100, num_classes=10, batch_size=32):
    """创建mock数据加载器"""
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_full_pipeline():
    """测试完整的Training + Inference Pipeline"""
    print("=" * 60)
    print("Testing Full Pipeline (Training + Inference)")
    print("=" * 60)
    
    # 1. 创建配置
    config = ExperimentConfig(
        name="test_full_pipeline",
        output_dir="./outputs/test_full_pipeline",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    # 减少迭代次数用于测试
    config.training.num_iterations = 20
    config.training.batch_size = 32
    config.inference.lr_rgda.rank = 10  # 降低rank以节省显存
    
    print(f"\n[Config] Device: {config.device}")
    print(f"[Config] Training iterations: {config.training.num_iterations}")
    print(f"[Config] LR-RGDA rank: {config.inference.lr_rgda.rank}")
    
    # 2. 创建mock数据
    train_loader = create_mock_dataloader(num_samples=64, num_classes=5, batch_size=32)
    class_names = [f"class_{i}" for i in range(5)]
    
    # 3. 创建TaskContext
    task_context = TaskContext(
        task_id=0,
        datasets=["mock_dataset"],
        is_first_task=True,
        is_last_task=True,
        total_tasks=1,
        global_class_offset=0,
        num_classes_in_task=5,
    )
    
    # ========== Training Pipeline ==========
    print("\n" + "-" * 40)
    print("Step 1: Training Pipeline")
    print("-" * 40)
    
    training_pipeline = TrainingPipeline(config.training)
    
    train_results = training_pipeline.run(
        task_context=task_context,
        model_state=ModelState(),
        train_loader=train_loader,
        class_names=class_names,
    )
    
    print("\n[Training Results]")
    for key, value in train_results["training_history"].items():
        print(f"  {key}: {value}")
    
    # ========== Inference Pipeline ==========
    print("\n" + "-" * 40)
    print("Step 2: Inference Pipeline")
    print("-" * 40)
    
    # 获取训练后的模型
    model = train_results["model_state"].model
    processor = training_pipeline._processor
    
    inference_pipeline = InferencePipeline(config.inference)
    
    inference_results = inference_pipeline.run(
        task_context=task_context,
        model_state=train_results["model_state"],
        stats_cache=StatsCache(),
        data_loaders=[train_loader],
        class_names_list=[class_names],
        processor=processor,
    )
    
    print("\n[Inference Results]")
    print(f"  Total classes in cache: {inference_results['stats_cache'].get_num_classes()}")
    print(f"  Zero-shot classifiers: {len(inference_results['zeroshot_classifiers'])}")
    
    # 检查分类器组件
    components = inference_results["classifier_components"]
    print("\n  Classifier Components:")
    for name, component in components.items():
        status = "✓" if component is not None else "✗"
        print(f"    {status} {name}")
    
    # ========== Test Classifiers ==========
    print("\n" + "-" * 40)
    print("Step 3: Testing Classifiers")
    print("-" * 40)
    
    # 创建测试样本
    test_samples = torch.randn(4, 3, 224, 224).to(config.device)
    
    with torch.no_grad():
        # 提取特征
        features = model.get_image_features(test_samples)
        features = features / features.norm(dim=-1, keepdim=True)
        
        # 测试各个分类器
        if components["lr_rgda_classifier"] is not None:
            lr_logits = components["lr_rgda_classifier"](features)
            print(f"\n[LR-RGDA] Output shape: {lr_logits.shape}")
        
        if components["ensemble_classifier"] is not None:
            ensemble_logits = components["ensemble_classifier"](features)
            print(f"[Ensemble] Output shape: {ensemble_logits.shape}")
        
        if components["ood_detector"] is not None:
            is_id = components["ood_detector"].is_id(features)
            print(f"[OOD Detector] ID predictions: {is_id.cpu().numpy()}")
        
        if components["adaptive_classifier"] is not None:
            adaptive_logits = components["adaptive_classifier"].forward(features)
            print(f"[Adaptive] Output shape: {adaptive_logits.shape}")
    
    print("\n" + "=" * 60)
    print("✓ Full Pipeline Test PASSED")
    print("=" * 60)
    
    return True


def test_multi_task_pipeline():
    """测试多任务增量学习流程"""
    print("\n" + "=" * 60)
    print("Testing Multi-Task Pipeline")
    print("=" * 60)
    
    # 1. 创建配置
    config = ExperimentConfig(
        name="test_multi_task",
        output_dir="./outputs/test_multi_task",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    config.training.num_iterations = 10  # 每个任务10次迭代
    config.training.batch_size = 32
    
    # 2. 模拟3个任务
    tasks = [
        {"name": "task1", "classes": ["airplane", "car", "bird"]},
        {"name": "task2", "classes": ["cat", "deer", "dog"]},
        {"name": "task3", "classes": ["frog", "horse", "ship"]},
    ]
    
    # 3. 创建Orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    dataset_sequence = [[t["name"]] for t in tasks]
    
    # 设置类别数量映射
    num_classes_map = {t["name"]: len(t["classes"]) for t in tasks}
    orchestrator.setup_task_iterator(dataset_sequence, num_classes_map)
    
    # 注册Pipeline组件
    orchestrator.register_training_pipeline(
        TrainingPipeline(config.training)
    )
    orchestrator.register_inference_pipeline(
        InferencePipeline(config.inference)
    )
    orchestrator.register_evaluation_pipeline(
        SimpleEvaluationPipeline(config.evaluation)
    )
    
    # 4. 运行所有任务
    model_state = ModelState()
    stats_cache = StatsCache()
    
    for task_context in orchestrator.task_iterator:
        task_idx = task_context.task_id
        task_info = tasks[task_idx]
        
        print(f"\n{'-' * 40}")
        print(f"Task {task_idx}: {task_info['name']}")
        print(f"Classes: {task_info['classes']}")
        print(f"{'-' * 40}")
        
        # 创建mock数据
        train_loader = create_mock_dataloader(
            num_samples=32, 
            num_classes=len(task_info["classes"]), 
            batch_size=16
        )
        
        # Training
        train_results = orchestrator.training_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            train_loader=train_loader,
            class_names=task_info["classes"],
        )
        model_state = train_results["model_state"]
        
        # Inference
        processor = orchestrator.training_pipeline._processor
        inference_results = orchestrator.inference_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            stats_cache=stats_cache,
            data_loaders=[train_loader],
            class_names_list=[task_info["classes"]],
            processor=processor,
        )
        stats_cache = inference_results["stats_cache"]
        
        print(f"\n[Task {task_idx} Summary]")
        print(f"  Total classes in cache: {stats_cache.get_num_classes()}")
        print(f"  Expected: {(task_idx + 1) * 3}")
    
    print("\n" + "=" * 60)
    print("✓ Multi-Task Pipeline Test PASSED")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    print("Starting Full Pipeline Tests...\n")
    
    # 测试1：完整流程
    try:
        test_full_pipeline()
    except Exception as e:
        print(f"\n✗ Full Pipeline Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试2：多任务流程
    try:
        test_multi_task_pipeline()
    except Exception as e:
        print(f"\n✗ Multi-Task Pipeline Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All Pipeline Tests Completed!")
    print("=" * 60)
