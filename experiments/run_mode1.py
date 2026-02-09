"""
模式1（单任务联合训练）实验脚本

用于验证Pipeline的端到端流程
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from configs import ExperimentConfig, create_mode1_config
from pipelines import PipelineOrchestrator, TaskContext, ModelState, StatsCache
from pipelines.training_pipeline import SimpleTrainingPipeline
from pipelines.inference_pipeline import SimpleInferencePipeline
from pipelines.evaluation_pipeline import SimpleEvaluationPipeline


class MockCLIPModel(nn.Module):
    """Mock CLIP模型用于测试"""
    
    def __init__(self, feature_dim=512):
        super().__init__()
        self.feature_dim = feature_dim
        # 模拟一个简单的视觉编码器
        self.visual = nn.Sequential(
            nn.Linear(3 * 224 * 224, feature_dim),
            nn.ReLU(),
        )
    
    def get_image_features(self, images):
        """获取图像特征"""
        # 将图像flatten
        batch_size = images.shape[0]
        x = images.view(batch_size, -1)
        features = self.visual(x)
        return features
    
    def get_text_features(self, **kwargs):
        """获取文本特征（mock）"""
        # 返回随机特征
        batch_size = 1
        return torch.randn(batch_size, self.feature_dim)


def test_mode1_pipeline():
    """测试模式1 Pipeline"""
    print("=" * 60)
    print("Testing Mode 1: Joint Training Pipeline")
    print("=" * 60)
    
    # 1. 创建配置
    id_datasets = ["caltech101", "flowers", "oxford_pets"]
    ood_datasets = ["dtd", "eurosat"]
    
    config = create_mode1_config(
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
        output_dir="./outputs/test_mode1"
    )
    
    print(f"\n[Config] Learning Mode: {config.learning_mode}")
    print(f"[Config] Dataset Sequence: {config.dataset_sequence}")
    print(f"[Config] Num Tasks: {config.num_tasks}")
    
    # 2. 创建Orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    # 3. 设置任务迭代器（提供每个数据集的类别数量）
    num_classes_map = {
        "aircraft": 100,
        "caltech101": 101,
        "dtd": 47,
    }
    orchestrator.setup_task_iterator(config.dataset_sequence, num_classes_map)
    
    # 4. 注册Pipeline组件（使用简化版）
    orchestrator.register_training_pipeline(
        SimpleTrainingPipeline(config.training)
    )
    orchestrator.register_inference_pipeline(
        SimpleInferencePipeline(config.inference)
    )
    orchestrator.register_evaluation_pipeline(
        SimpleEvaluationPipeline(config.evaluation)
    )
    
    # 5. 运行Pipeline（使用mock数据）
    print("\n[Pipeline] Starting execution...")
    
    # 创建mock模型和状态
    mock_model = MockCLIPModel()
    initial_model_state = ModelState(model=mock_model)
    initial_stats_cache = StatsCache()
    
    # 运行（这里使用run_task方式，实际应该调用orchestrator.run()）
    # 简化版：手动执行每个步骤
    for task_context in orchestrator.task_iterator:
        print(f"\n{'-' * 40}")
        print(f"Task {task_context.task_id}: {task_context.datasets}")
        print(f"{'-' * 40}")
        
        # Mock数据加载器
        mock_train_loader = f"mock_train_loader_for_{task_context.datasets}"
        mock_class_names = [f"class_{i}" for i in range(10 * len(task_context.datasets))]
        
        # Training
        train_results = orchestrator.training_pipeline.run(
            task_context=task_context,
            model_state=initial_model_state,
            train_loader=mock_train_loader,
            class_names=mock_class_names
        )
        
        # Inference
        inference_results = orchestrator.inference_pipeline.run(
            task_context=task_context,
            model_state=train_results["model_state"],
            stats_cache=initial_stats_cache,
            data_loaders=[mock_train_loader],
            class_names_list=[mock_class_names]
        )
        
        # Evaluation
        eval_results = orchestrator.evaluation_pipeline.run(
            task_context=task_context,
            model_state=train_results["model_state"],
            stats_cache=inference_results["stats_cache"],
            id_datasets=id_datasets,
            ood_datasets=ood_datasets,
            classifiers=inference_results
        )
        
        # 更新状态
        initial_model_state = train_results["model_state"]
        initial_stats_cache = inference_results["stats_cache"]
        
        print(f"\n[Results] {eval_results['results']}")
    
    print(f"\n{'=' * 60}")
    print("Mode 1 Pipeline Test Completed!")
    print(f"{'=' * 60}")
    
    return True


def test_mode2_pipeline():
    """测试模式2 Pipeline"""
    print("\n" + "=" * 60)
    print("Testing Mode 2: Continual Learning Pipeline")
    print("=" * 60)
    
    # 1. 创建配置
    dataset_sequence = [
        ["aircraft"],
        ["caltech101"],
        ["dtd"],
    ]
    id_datasets = ["aircraft", "caltech101", "dtd"]
    ood_datasets = []
    
    config = ExperimentConfig(
        name="test_mode2",
        output_dir="./outputs/test_mode2",
        dataset_sequence=dataset_sequence,
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
    )
    
    print(f"\n[Config] Learning Mode: {config.learning_mode}")
    print(f"[Config] Dataset Sequence: {config.dataset_sequence}")
    print(f"[Config] Num Tasks: {config.num_tasks}")
    
    # 2. 创建Orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    # 3. 设置任务迭代器（提供每个数据集的类别数量）
    num_classes_map = {
        "aircraft": 100,
        "caltech101": 101,
        "dtd": 47,
    }
    orchestrator.setup_task_iterator(config.dataset_sequence, num_classes_map)
    
    # 4. 注册Pipeline组件
    orchestrator.register_training_pipeline(
        SimpleTrainingPipeline(config.training)
    )
    orchestrator.register_inference_pipeline(
        SimpleInferencePipeline(config.inference)
    )
    orchestrator.register_evaluation_pipeline(
        SimpleEvaluationPipeline(config.evaluation)
    )
    
    # 5. 运行Pipeline
    print("\n[Pipeline] Starting execution...")
    
    mock_model = MockCLIPModel()
    initial_model_state = ModelState(model=mock_model)
    initial_stats_cache = StatsCache()
    
    for task_context in orchestrator.task_iterator:
        print(f"\n{'-' * 40}")
        print(f"Task {task_context.task_id}: {task_context.datasets}")
        print(f"Global Offset: {task_context.global_class_offset}")
        print(f"{'-' * 40}")
        
        mock_train_loader = f"mock_train_loader_for_{task_context.datasets}"
        mock_class_names = [f"class_{i}" for i in range(10)]
        
        # Training
        train_results = orchestrator.training_pipeline.run(
            task_context=task_context,
            model_state=initial_model_state,
            train_loader=mock_train_loader,
            class_names=mock_class_names
        )
        
        # Inference
        inference_results = orchestrator.inference_pipeline.run(
            task_context=task_context,
            model_state=train_results["model_state"],
            stats_cache=initial_stats_cache,
            data_loaders=[mock_train_loader],
            class_names_list=[mock_class_names]
        )
        
        # Evaluation
        eval_results = orchestrator.evaluation_pipeline.run(
            task_context=task_context,
            model_state=train_results["model_state"],
            stats_cache=inference_results["stats_cache"],
            id_datasets=id_datasets,
            ood_datasets=ood_datasets,
            classifiers=inference_results
        )
        
        # 更新状态
        initial_model_state = train_results["model_state"]
        initial_stats_cache = inference_results["stats_cache"]
        
        # 验证统计量缓存
        print(f"[StatsCache] Total classes: {initial_stats_cache.get_num_classes()}")
        
        print(f"\n[Results] {eval_results['results']}")
    
    print(f"\n{'=' * 60}")
    print("Mode 2 Pipeline Test Completed!")
    print(f"{'=' * 60}")
    
    return True


if __name__ == "__main__":
    print("Starting Pipeline Tests...\n")
    
    # 测试模式1
    try:
        test_mode1_pipeline()
        print("\n✓ Mode 1 Test PASSED")
    except Exception as e:
        print(f"\n✗ Mode 1 Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试模式2
    try:
        test_mode2_pipeline()
        print("\n✓ Mode 2 Test PASSED")
    except Exception as e:
        print(f"\n✗ Mode 2 Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All Tests Completed!")
    print("=" * 60)
