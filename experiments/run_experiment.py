"""
CLIP持续学习实验主脚本

支持两种增量学习模式：
- 模式1（单任务联合训练）: 所有ID数据集作为一个任务联合训练
- 模式2（多任务增量学习）: 每个数据集作为独立任务依次学习

使用示例:
    # 模式1: 单任务联合训练
    python run_experiment.py --mode mode1 --config configs/mode1.yaml
    
    # 模式2: 多任务增量学习
    python run_experiment.py --mode mode2 --config configs/mode2.yaml
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import torch
from datetime import datetime
from typing import Dict, List, Optional

from configs import ExperimentConfig, create_mode1_config, create_mode2_config
from pipelines import (
    PipelineOrchestrator, TaskContext, ModelState, StatsCache,
    TrainingPipeline, InferencePipeline, EvaluationPipeline
)
from data import DataLoaderManager, get_transforms


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="CLIP Continual Learning Experiment")
    
    # 实验模式
    parser.add_argument("--mode", type=str, required=True, 
                       choices=["mode1", "mode2"],
                       help="Experiment mode: mode1 (joint training) or mode2 (continual learning)")
    
    # 配置文件
    parser.add_argument("--config", type=str, default=None,
                       help="Path to config YAML file (optional)")
    
    # 数据集配置
    parser.add_argument("--data_root", type=str, 
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="Root directory of datasets")
    parser.add_argument("--id_datasets", type=str, nargs="+",
                       default=["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"],
                       help="ID datasets for training/evaluation")
    parser.add_argument("--ood_datasets", type=str, nargs="+",
                       default=["dtd", "eurosat", "mnist", "sun397"],
                       help="OOD datasets for evaluation only")
    
    # 训练参数
    parser.add_argument("--num_iterations", type=int, default=800,
                       help="Number of training iterations per task")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--num_shots", type=int, default=16,
                       help="Number of shots for few-shot learning")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    
    # LoRA参数
    parser.add_argument("--lora_rank", type=int, default=4,
                       help="LoRA rank")
    parser.add_argument("--lora_type", type=str, default="lora_nsp",
                       choices=["lora_nsp", "lora_sgp"],
                       help="LoRA type")
    
    # 蒸馏参数
    parser.add_argument("--enable_distillation", action="store_true",
                       help="Enable knowledge distillation")
    parser.add_argument("--fd_weight", type=float, default=1.0,
                       help="Feature distillation weight")
    parser.add_argument("--cd_weight", type=float, default=1.0,
                       help="Cross-modal distillation weight")
    parser.add_argument("--reference_dataset", type=str, default="flickr8k",
                       help="Reference dataset for distillation")
    parser.add_argument("--reference_dataset_root", type=str, 
                       default="/data1/open_datasets/flickr8k/",
                       help="Root directory of reference dataset")
    
    # 推理参数
    parser.add_argument("--ensemble_alpha", type=float, default=0.5,
                       help="Ensemble weight (0=pure zeroshot, 1=pure LR-RGDA)")
    parser.add_argument("--ood_threshold", type=float, default=0.5,
                       help="OOD detection threshold")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Output directory")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    
    return parser.parse_args()


def build_config_from_args(args) -> ExperimentConfig:
    """从参数构建配置"""
    
    if args.mode == "mode1":
        # 模式1: 所有ID数据集作为一个任务
        config = create_mode1_config(
            id_datasets=args.id_datasets,
            ood_datasets=args.ood_datasets,
            output_dir=os.path.join(args.output_dir, "mode1")
        )
    else:
        # 模式2: 每个数据集作为一个任务
        dataset_sequence = [[name] for name in args.id_datasets]
        config = create_mode2_config(
            dataset_sequence=dataset_sequence,
            id_datasets=args.id_datasets,
            ood_datasets=args.ood_datasets,
            output_dir=os.path.join(args.output_dir, "mode2")
        )
    
    # 覆盖配置参数
    config.data_root = args.data_root
    config.device = args.device if torch.cuda.is_available() else "cpu"
    config.seed = args.seed
    
    # 训练参数
    config.training.num_iterations = args.num_iterations
    config.training.batch_size = args.batch_size
    config.training.num_shots = args.num_shots
    config.training.learning_rate = args.learning_rate
    config.training.num_workers = args.num_workers
    
    # LoRA参数
    config.training.lora.rank = args.lora_rank
    config.training.lora.type = args.lora_type
    
    # 蒸馏参数
    config.training.distillation.enabled = args.enable_distillation
    config.training.distillation.fd_weight = args.fd_weight
    config.training.distillation.cd_weight = args.cd_weight
    config.training.distillation.reference_dataset = args.reference_dataset
    config.training.distillation.reference_dataset_root = args.reference_dataset_root
    
    # 推理参数
    config.inference.ensemble.alpha = args.ensemble_alpha
    config.inference.ood_detection.threshold = args.ood_threshold
    
    # 如果有配置文件，加载并覆盖
    if args.config and os.path.exists(args.config):
        print(f"Loading config from {args.config}")
        file_config = ExperimentConfig.from_yaml(args.config)
        # 合并配置（保留命令行参数）
        # ...
    
    return config


def run_experiment(config: ExperimentConfig):
    """
    运行实验
    
    Args:
        config: 实验配置
    """
    print("=" * 60)
    print(f"CLIP Continual Learning Experiment - {config.learning_mode.upper()}")
    print("=" * 60)
    
    # 设置随机种子
    import random
    import numpy as np
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    print(f"\n[Config]")
    print(f"  Mode: {config.learning_mode}")
    print(f"  Dataset Sequence: {config.dataset_sequence}")
    print(f"  ID Datasets: {config.id_datasets}")
    print(f"  OOD Datasets: {config.ood_datasets}")
    print(f"  Device: {config.device}")
    print(f"  Seed: {config.seed}")
    print(f"  Training Iterations: {config.training.num_iterations}")
    print(f"  LoRA Rank: {config.training.lora.rank}")
    print(f"  Distillation: {config.training.distillation.enabled}")
    print(f"  Ensemble Alpha: {config.inference.ensemble.alpha}")
    
    # 创建Orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    # 获取每个数据集的类别数量
    # 这里使用DataLoaderManager来动态获取
    data_manager = DataLoaderManager(
        root=config.data_root,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        num_shots=config.training.num_shots,
    )
    
    # 临时加载一个数据集来获取类别信息
    num_classes_map = {}
    for datasets in config.dataset_sequence:
        for dataset_name in datasets:
            try:
                train_transform, test_transform = get_transforms(dataset_name)
                _, _, _, class_names = data_manager.get_train_loaders(
                    dataset_name=dataset_name,
                    transform_train=train_transform,
                    transform_test=test_transform,
                )
                num_classes_map[dataset_name] = len(class_names)
            except Exception as e:
                print(f"Warning: Failed to get info for {dataset_name}: {e}")
                num_classes_map[dataset_name] = 0
    
    print(f"\nDataset Info:")
    for name, num_classes in num_classes_map.items():
        print(f"  {name}: {num_classes} classes")
    
    # 设置任务迭代器
    orchestrator.setup_task_iterator(config.dataset_sequence, num_classes_map)
    
    # 注册Pipeline组件
    print("\n[Setup] Initializing pipelines...")
    orchestrator.register_training_pipeline(
        TrainingPipeline(config.training)
    )
    orchestrator.register_inference_pipeline(
        InferencePipeline(config.inference)
    )
    orchestrator.register_evaluation_pipeline(
        EvaluationPipeline(config.evaluation)
    )
    
    # 准备评估数据集
    print("\n[Setup] Preparing evaluation datasets...")
    test_transform = get_transforms("aircraft")[1]  # 使用测试变换
    
    # ID数据加载器
    id_data_loaders = {}
    id_class_names = {}
    for dataset_name in config.id_datasets:
        try:
            _, test_loader, _, class_names = data_manager.get_train_loaders(
                dataset_name=dataset_name,
                transform_train=test_transform,
                transform_test=test_transform,
            )
            id_data_loaders[dataset_name] = test_loader
            id_class_names[dataset_name] = class_names
        except Exception as e:
            print(f"Warning: Failed to load {dataset_name}: {e}")
    
    # OOD数据加载器
    ood_data_loaders = {}
    ood_class_names = {}
    for dataset_name in config.ood_datasets:
        try:
            _, test_loader, _, class_names = data_manager.get_train_loaders(
                dataset_name=dataset_name,
                transform_train=test_transform,
                transform_test=test_transform,
            )
            ood_data_loaders[dataset_name] = test_loader
            ood_class_names[dataset_name] = class_names
        except Exception as e:
            print(f"Warning: Failed to load {dataset_name}: {e}")
    
    # 运行Pipeline
    print("\n" + "=" * 60)
    print("Starting Pipeline Execution")
    print("=" * 60)
    
    # 初始状态
    model_state = ModelState()
    stats_cache = StatsCache()
    
    # 遍历所有任务
    for task_context in orchestrator.task_iterator:
        print(f"\n{'='*60}")
        print(f"Task {task_context.task_id}/{task_context.total_tasks - 1}: {task_context.datasets}")
        print(f"{'='*60}")
        
        # 加载当前任务的数据
        task_data_loaders = []
        task_class_names_list = []
        
        for dataset_name in task_context.datasets:
            try:
                train_transform, test_transform = get_transforms(dataset_name)
                train_loader, _, _, class_names = data_manager.get_train_loaders(
                    dataset_name=dataset_name,
                    transform_train=train_transform,
                    transform_test=test_transform,
                )
                
                task_data_loaders.append(train_loader)
                task_class_names_list.append(class_names)
            except Exception as e:
                print(f"Error: Failed to load {dataset_name}: {e}")
                continue
        
        if not task_data_loaders:
            print(f"Warning: No data loaded for task {task_context.task_id}, skipping...")
            continue
        
        # ===== Training =====
        print("\n[Training] Starting...")
        
        # 构建参考数据加载器函数（如果需要蒸馏）
        build_ref_loader_fn = None
        if config.training.distillation.enabled:
            def build_ref_loader():
                from data import ReferenceDataManager
                ref_manager = ReferenceDataManager(
                    dataset_root=config.training.distillation.reference_dataset_root,
                    batch_size=config.training.distillation.reference_batch_size,
                    device=config.device
                )
                
                # 编码函数
                def encode_fn(images, texts):
                    model_pretrain = orchestrator.training_pipeline._model_pretrain
                    processor = orchestrator.training_pipeline._processor
                    
                    with torch.no_grad():
                        images = images.to(config.device)
                        img_feats = model_pretrain.get_image_features(images)
                        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                        
                        text_inputs = processor(
                            text=texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True
                        )
                        text_inputs = {k: v.to(config.device) for k, v in text_inputs.items()}
                        txt_feats = model_pretrain.get_text_features(**text_inputs)
                        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
                    
                    return img_feats, txt_feats
                
                return ref_manager.get_loader(
                    config.training.distillation.reference_dataset,
                    encode_fn
                )
            
            build_ref_loader_fn = build_ref_loader
        
        # 运行训练
        # Mode 1: 合并所有数据集的训练数据
        # Mode 2: 只有一个数据集
        if len(task_data_loaders) > 1:
            # Mode 1: 合并多个数据加载器
            from torch.utils.data import ConcatDataset
            combined_dataset = ConcatDataset([loader.dataset for loader in task_data_loaders])
            combined_loader = torch.utils.data.DataLoader(
                combined_dataset,
                batch_size=config.training.batch_size,
                shuffle=True,
                num_workers=config.training.num_workers,
                pin_memory=True
            )
            # 合并类别名称列表
            combined_class_names = []
            for names in task_class_names_list:
                combined_class_names.extend(names)
            
            print(f"  Mode 1 Joint Training: {len(task_data_loaders)} datasets")
            print(f"  Total training samples: {len(combined_dataset)}")
            print(f"  Total classes: {len(combined_class_names)}")
            
            train_loader = combined_loader
            class_names = combined_class_names
        else:
            # Mode 2: 单个数据集
            train_loader = task_data_loaders[0]
            class_names = task_class_names_list[0]
        
        train_results = orchestrator.training_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            train_loader=train_loader,
            class_names=class_names,
            build_reference_loader_fn=build_ref_loader_fn,
        )
        model_state = train_results["model_state"]
        
        # ===== Inference =====
        print("\n[Inference] Building classifiers...")
        processor = orchestrator.training_pipeline._processor
        
        # 准备OOD类别列表（用于构建完整的自适应分类器）
        ood_class_names_list = [
            (name, names) for name, names in ood_class_names.items()
        ]
        
        inference_results = orchestrator.inference_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            stats_cache=stats_cache,
            data_loaders=task_data_loaders,
            class_names_list=task_class_names_list,
            processor=processor,
            ood_class_names_list=ood_class_names_list,
        )
        stats_cache = inference_results["stats_cache"]
        classifier_components = inference_results["classifier_components"]
        
        # ===== Evaluation =====
        print("\n[Evaluation] Evaluating...")
        
        eval_results = orchestrator.evaluation_pipeline.run(
            task_context=task_context,
            model_state=model_state,
            stats_cache=stats_cache,
            id_data_loaders=id_data_loaders,
            ood_data_loaders=ood_data_loaders,
            id_class_names=id_class_names,
            ood_class_names=ood_class_names,
            classifier_components=classifier_components,
            processor=processor,
        )
        
        # 保存任务结果
        orchestrator.all_results.append({
            "task_id": task_context.task_id,
            "datasets": task_context.datasets,
            "timestamp": datetime.now().isoformat(),
            "results": eval_results["results"],
        })
        
        # 保存检查点
        orchestrator._save_checkpoint(
            task_id=task_context.task_id,
            model_state=model_state,
            stats_cache=stats_cache,
            results=eval_results["results"]
        )
    
    # 保存最终摘要
    orchestrator._save_results_summary()
    
    print("\n" + "=" * 60)
    print("Experiment Completed!")
    print(f"Results saved to: {config.output_dir}")
    print("=" * 60)
    
    return orchestrator.get_results_summary()


def main():
    """主函数"""
    args = parse_args()
    
    # 构建配置
    config = build_config_from_args(args)
    
    # 运行实验
    try:
        results = run_experiment(config)
        
        # 打印最终结果
        print("\n" + "=" * 60)
        print("Final Results Summary")
        print("=" * 60)
        print(json.dumps(results, indent=2))
        
    except Exception as e:
        print(f"\n[Error] Experiment failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
