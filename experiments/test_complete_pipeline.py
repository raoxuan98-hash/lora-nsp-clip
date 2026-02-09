"""
完整Pipeline测试脚本

测试从配置到评估的完整流程
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, TensorDataset

from configs import ExperimentConfig
from pipelines import (
    PipelineOrchestrator, TaskContext, ModelState, StatsCache,
    TrainingPipeline, InferencePipeline, EvaluationPipeline
)


def create_mock_dataloader(num_samples=100, num_classes=10, batch_size=32):
    """创建mock数据加载器"""
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_complete_pipeline():
    """测试完整的Pipeline流程"""
    print("=" * 70)
    print("Testing Complete Pipeline (Training + Inference + Evaluation)")
    print("=" * 70)
    
    # 1. 创建配置
    config = ExperimentConfig(
        name="test_complete",
        output_dir="./outputs/test_complete",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset_sequence=[["task1_data"], ["task2_data"]],
        id_datasets=["task1_data", "task2_data"],
        ood_datasets=[],
    )
    
    # 配置训练参数
    config.training.num_iterations = 20
    config.training.batch_size = 32
    config.training.distillation.enabled = False  # 简化测试
    
    # 配置推理参数
    config.inference.lr_rgda.rank = 5
    config.inference.ensemble.alpha = 0.5
    config.inference.ood_detection.threshold = 0.5
    
    print(f"\n[Config]")
    print(f"  Mode: {config.learning_mode}")
    print(f"  Tasks: {len(config.dataset_sequence)}")
    print(f"  Device: {config.device}")
    print(f"  Training Iterations: {config.training.num_iterations}")
    print(f"  LoRA Rank: {config.training.lora.rank}")
    
    # 2. 创建Orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    # 设置类别数量映射
    num_classes_map = {"task1_data": 5, "task2_data": 5}
    orchestrator.setup_task_iterator(config.dataset_sequence, num_classes_map)
    
    # 3. 注册Pipeline组件
    print("\n[Setup] Registering pipelines...")
    orchestrator.register_training_pipeline(
        TrainingPipeline(config.training)
    )
    orchestrator.register_inference_pipeline(
        InferencePipeline(config.inference)
    )
    orchestrator.register_evaluation_pipeline(
        EvaluationPipeline(config.evaluation)
    )
    
    # 4. 准备mock数据
    print("\n[Setup] Preparing mock data...")
    task1_loader = create_mock_dataloader(num_samples=64, num_classes=5, batch_size=32)
    task2_loader = create_mock_dataloader(num_samples=64, num_classes=5, batch_size=32)
    
    task_data = {
        "task1_data": (task1_loader, [f"task1_class_{i}" for i in range(5)]),
        "task2_data": (task2_loader, [f"task2_class_{i}" for i in range(5)]),
    }
    
    # 评估数据
    eval_loader1 = create_mock_dataloader(num_samples=32, num_classes=5, batch_size=16)
    eval_loader2 = create_mock_dataloader(num_samples=32, num_classes=5, batch_size=16)
    
    id_data_loaders = {
        "task1_data": eval_loader1,
        "task2_data": eval_loader2,
    }
    id_class_names = {
        "task1_data": [f"task1_class_{i}" for i in range(5)],
        "task2_data": [f"task2_class_{i}" for i in range(5)],
    }
    
    # 5. 运行所有任务
    print("\n" + "=" * 70)
    print("Running Tasks")
    print("=" * 70)
    
    model_state = ModelState()
    stats_cache = StatsCache()
    
    for task_context in orchestrator.task_iterator:
        task_id = task_context.task_id
        dataset_name = task_context.datasets[0]
        
        print(f"\n{'-'*50}")
        print(f"Task {task_id}: {dataset_name}")
        print(f"{'-'*50}")
        
        train_loader, class_names = task_data[dataset_name]
        
        # ===== Training =====
        print("\n[1/3] Training...")
        train_results = orchestrator.training_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            train_loader=train_loader,
            class_names=class_names,
        )
        model_state = train_results["model_state"]
        
        print(f"  Training completed:")
        print(f"    Final Loss: {train_results['training_history']['final_loss']:.4f}")
        print(f"    Final Acc: {train_results['training_history']['final_accuracy']:.2%}")
        
        # ===== Inference =====
        print("\n[2/3] Inference...")
        processor = orchestrator.training_pipeline._processor
        
        inference_results = orchestrator.inference_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            stats_cache=stats_cache,
            data_loaders=[train_loader],
            class_names_list=[class_names],
            processor=processor,
        )
        stats_cache = inference_results["stats_cache"]
        classifier_components = inference_results["classifier_components"]
        
        print(f"  Inference completed:")
        print(f"    Total classes in cache: {stats_cache.get_num_classes()}")
        print(f"    Classifier components: {len(classifier_components)}")
        
        # ===== Evaluation =====
        print("\n[3/3] Evaluation...")
        eval_results = orchestrator.evaluation_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            stats_cache=stats_cache,
            id_data_loaders=id_data_loaders,
            ood_data_loaders={},
            id_class_names=id_class_names,
            ood_class_names={},
            classifier_components=classifier_components,
        )
        
        # 保存结果
        orchestrator.all_results.append({
            "task_id": task_id,
            "datasets": task_context.datasets,
            "results": eval_results["results"],
        })
    
    # 6. 打印最终摘要
    print("\n" + "=" * 70)
    print("Final Summary")
    print("=" * 70)
    
    summary = orchestrator.get_results_summary()
    print(f"\nTotal tasks completed: {summary['total_tasks']}")
    print(f"Task IDs: {summary['completed_tasks']}")
    
    # 打印持续学习指标
    print("\nContinual Learning Metrics:")
    for task_result in orchestrator.all_results:
        task_id = task_result['task_id']
        cl_metrics = task_result['results'].get('continual_learning', {})
        
        print(f"\n  Task {task_id}:")
        for metric_name, value in cl_metrics.items():
            print(f"    {metric_name}: {value:.4f}")
    
    print("\n" + "=" * 70)
    print("✓ Complete Pipeline Test PASSED")
    print("=" * 70)
    
    return True


def test_config_save_load():
    """测试配置的保存和加载"""
    print("\n" + "=" * 70)
    print("Testing Config Save/Load")
    print("=" * 70)
    
    # 创建配置
    config = ExperimentConfig(
        name="test_config",
        output_dir="./outputs/test_config",
        dataset_sequence=[["dataset_a"], ["dataset_b"]],
        id_datasets=["dataset_a"],
        ood_datasets=["dataset_b"],
    )
    
    # 修改一些参数
    config.training.num_iterations = 100
    config.training.lora.rank = 8
    config.inference.ensemble.alpha = 0.7
    
    # 保存配置
    config_path = "/tmp/test_config.yaml"
    config.save_yaml(config_path)
    print(f"\nConfig saved to {config_path}")
    
    # 加载配置
    loaded_config = ExperimentConfig.from_yaml(config_path)
    print(f"Config loaded from {config_path}")
    
    # 验证
    print("\nVerifying loaded config:")
    assert loaded_config.name == config.name, "Name mismatch"
    assert loaded_config.training.num_iterations == config.training.num_iterations, "Iterations mismatch"
    assert loaded_config.training.lora.rank == config.training.lora.rank, "LoRA rank mismatch"
    assert loaded_config.inference.ensemble.alpha == config.inference.ensemble.alpha, "Alpha mismatch"
    
    print("  ✓ All fields match!")
    
    print("\n" + "=" * 70)
    print("✓ Config Save/Load Test PASSED")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    print("Starting Complete Pipeline Tests...\n")
    
    # 测试1：完整流程
    try:
        test_complete_pipeline()
    except Exception as e:
        print(f"\n✗ Complete Pipeline Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试2：配置保存/加载
    try:
        test_config_save_load()
    except Exception as e:
        print(f"\n✗ Config Save/Load Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("All Tests Completed!")
    print("=" * 70)
