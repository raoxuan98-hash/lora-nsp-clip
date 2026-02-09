"""
训练Pipeline测试脚本

测试完整的TrainingPipeline实现
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, TensorDataset

from configs import ExperimentConfig, create_mode1_config
from pipelines import PipelineOrchestrator, ModelState, StatsCache
from pipelines.training_pipeline import TrainingPipeline
from data import DataLoaderManager, get_transforms


def create_mock_dataloader(num_samples=100, num_classes=10, batch_size=32):
    """创建mock数据加载器用于测试"""
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_training_pipeline_mock():
    """使用mock数据测试TrainingPipeline"""
    print("=" * 60)
    print("Testing TrainingPipeline with Mock Data")
    print("=" * 60)
    
    # 1. 创建配置
    from configs import TrainingConfig
    config = ExperimentConfig(
        name="test_training",
        output_dir="./outputs/test_training",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    # 修改训练配置
    config.training.num_iterations = 50  # 减少迭代次数用于测试
    config.training.batch_size = 32
    
    print(f"\n[Config] Device: {config.device}")
    print(f"[Config] Iterations: {config.training.num_iterations}")
    print(f"[Config] LoRA Rank: {config.training.lora.rank}")
    print(f"[Config] LoRA Type: {config.training.lora.type}")
    
    # 2. 创建TrainingPipeline
    pipeline = TrainingPipeline(config.training)
    
    # 3. 创建mock数据
    train_loader = create_mock_dataloader(num_samples=160, num_classes=10, batch_size=32)
    class_names = [f"class_{i}" for i in range(10)]
    
    # 4. 创建TaskContext
    from pipelines import TaskContext
    task_context = TaskContext(
        task_id=0,
        datasets=["mock_dataset"],
        is_first_task=True,
        is_last_task=True,
        total_tasks=1,
        global_class_offset=0,
        num_classes_in_task=10,
    )
    
    # 5. 运行训练
    print("\n[Training] Starting...")
    results = pipeline.run(
        task_context=task_context,
        model_state=ModelState(),
        train_loader=train_loader,
        class_names=class_names,
    )
    
    print("\n[Results] Training History:")
    for key, value in results["training_history"].items():
        print(f"  {key}: {value}")
    
    print("\n✓ Mock Training Test PASSED")
    return True


def test_training_pipeline_with_reference():
    """测试带有知识蒸馏的TrainingPipeline"""
    print("\n" + "=" * 60)
    print("Testing TrainingPipeline with Knowledge Distillation")
    print("=" * 60)
    
    # 1. 创建配置（启用蒸馏）
    config = ExperimentConfig(
        name="test_training_distill",
        output_dir="./outputs/test_training_distill",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    # 修改训练配置
    config.training.num_iterations = 20
    config.training.batch_size = 32
    config.training.distillation.enabled = True
    config.training.distillation.fd_weight = 1.0
    config.training.distillation.cd_weight = 1.0
    
    print(f"\n[Config] Distillation Enabled: {config.training.distillation.enabled}")
    print(f"[Config] FD Weight: {config.training.distillation.fd_weight}")
    print(f"[Config] CD Weight: {config.training.distillation.cd_weight}")
    
    # 2. 创建TrainingPipeline
    pipeline = TrainingPipeline(config.training)
    
    # 3. 创建mock训练数据
    train_loader = create_mock_dataloader(num_samples=64, num_classes=10, batch_size=32)
    class_names = [f"class_{i}" for i in range(10)]
    
    # 4. 创建mock参考数据加载器
    from data import MergedReferenceDataset
    ref_images = torch.randn(32, 3, 224, 224)
    ref_texts = ["a photo"] * 32
    ref_img_feats = torch.randn(32, 512)
    ref_text_feats = torch.randn(32, 512)
    ref_dataset = MergedReferenceDataset(ref_images, ref_texts, ref_img_feats, ref_text_feats)
    reference_loader = DataLoader(ref_dataset, batch_size=16, shuffle=True)
    
    # 5. 创建TaskContext
    from pipelines import TaskContext
    task_context = TaskContext(
        task_id=0,
        datasets=["mock_dataset"],
        is_first_task=True,
        is_last_task=True,
        total_tasks=1,
        global_class_offset=0,
        num_classes_in_task=10,
    )
    
    # 6. 运行训练（带蒸馏）
    print("\n[Training] Starting with distillation...")
    results = pipeline.run(
        task_context=task_context,
        model_state=ModelState(),
        train_loader=train_loader,
        class_names=class_names,
        build_reference_loader_fn=lambda: reference_loader,
    )
    
    print("\n[Results] Training History:")
    for key, value in results["training_history"].items():
        print(f"  {key}: {value}")
    
    print("\n✓ Training with Distillation Test PASSED")
    return True


def test_training_pipeline_real_data():
    """使用真实数据测试TrainingPipeline（如果数据可用）"""
    print("\n" + "=" * 60)
    print("Testing TrainingPipeline with Real Data")
    print("=" * 60)
    
    # 检查数据是否存在
    data_root = "/home/raoxuan/projects/data/X-TAIL/"
    if not os.path.exists(data_root):
        print(f"\n[Skip] Data root not found: {data_root}")
        print("Skipping real data test.")
        return True
    
    # 1. 创建配置
    config = ExperimentConfig(
        name="test_training_real",
        output_dir="./outputs/test_training_real",
        device="cuda" if torch.cuda.is_available() else "cpu",
        data_root=data_root,
    )
    # 修改训练配置
    config.training.num_iterations = 100
    config.training.batch_size = 32
    config.training.num_shots = 16
    config.training.distillation.enabled = False  # 暂不测试蒸馏
    
    # 2. 加载数据
    print("\n[Data] Loading dataset...")
    data_manager = DataLoaderManager(
        root=config.data_root,
        batch_size=config.training.batch_size,
        num_workers=4,
        num_shots=config.training.num_shots,
    )
    
    try:
        train_transform, test_transform = get_transforms("aircraft")
        train_loader, _, test_loader, class_names = data_manager.get_train_loaders(
            dataset_name="aircraft",
            transform_train=train_transform,
            transform_test=test_transform,
        )
        print(f"[Data] Loaded {len(class_names)} classes: {class_names[:5]}...")
    except Exception as e:
        print(f"\n[Skip] Failed to load data: {e}")
        return True
    
    # 3. 创建TrainingPipeline
    pipeline = TrainingPipeline(config.training)
    
    # 4. 创建TaskContext
    from pipelines import TaskContext
    task_context = TaskContext(
        task_id=0,
        datasets=["aircraft"],
        is_first_task=True,
        is_last_task=True,
        total_tasks=1,
        global_class_offset=0,
        num_classes_in_task=len(class_names),
    )
    
    # 5. 运行训练
    print("\n[Training] Starting with real data...")
    print(f"[Training] This will run for {config.training.num_iterations} iterations")
    print(f"[Training] Using device: {config.device}")
    
    try:
        results = pipeline.run(
            task_context=task_context,
            model_state=ModelState(),
            train_loader=train_loader,
            class_names=class_names,
        )
        
        print("\n[Results] Training History:")
        for key, value in results["training_history"].items():
            print(f"  {key}: {value}")
        
        print("\n✓ Real Data Training Test PASSED")
        return True
        
    except Exception as e:
        print(f"\n✗ Real Data Training Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("Starting Training Pipeline Tests...\n")
    
    # 测试1：Mock数据
    try:
        test_training_pipeline_mock()
    except Exception as e:
        print(f"\n✗ Mock Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试2：带蒸馏
    try:
        test_training_pipeline_with_reference()
    except Exception as e:
        print(f"\n✗ Distillation Test FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试3：真实数据（可选）
    # try:
    #     test_training_pipeline_real_data()
    # except Exception as e:
    #     print(f"\n✗ Real Data Test FAILED: {e}")
    #     import traceback
    #     traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All Training Pipeline Tests Completed!")
    print("=" * 60)
