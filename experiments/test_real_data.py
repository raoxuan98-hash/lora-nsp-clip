"""
使用真实X-TAIL数据集的快速验证脚本

验证整个Pipeline流程：Training → Inference → Evaluation
使用少量迭代快速验证功能正确性
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import random
import numpy as np

from configs import ExperimentConfig
from pipelines import (
    PipelineOrchestrator, TaskContext, ModelState, StatsCache,
    TrainingPipeline, InferencePipeline, EvaluationPipeline
)
from data import DataLoaderManager, get_transforms


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def test_real_data_pipeline():
    """使用真实数据测试完整Pipeline"""
    
    # 数据路径
    data_root = "/home/raoxuan/projects/data/X-TAIL/"
    
    # 检查数据是否存在
    if not os.path.exists(data_root):
        print(f"❌ 数据根目录不存在: {data_root}")
        print("请确认数据路径正确")
        return False
    
    print("=" * 70)
    print("CLIP持续学习Pipeline - 真实数据验证")
    print("=" * 70)
    print(f"\n数据根目录: {data_root}")
    
    # 1. 创建配置（使用少量迭代快速验证）
    config = ExperimentConfig(
        name="test_real_data",
        output_dir="./outputs/test_real_data",
        device="cuda" if torch.cuda.is_available() else "cpu",
        data_root=data_root,
        dataset_sequence=[["aircraft"]],  # 只用一个数据集
        id_datasets=["aircraft"],
        ood_datasets=["dtd"],  # 用一个OOD数据集
    )
    
    # 训练参数（少量迭代）
    config.training.num_iterations = 50  # 只训练50次迭代
    config.training.batch_size = 16
    config.training.num_shots = 16
    config.training.learning_rate = 1e-4
    config.training.distillation.enabled = False  # 暂不启用蒸馏，简化测试
    
    # 推理参数
    config.inference.lr_rgda.rank = 10
    config.inference.ensemble.alpha = 0.5
    config.inference.ood_detection.threshold = 0.5
    
    print(f"\n[配置信息]")
    print(f"  设备: {config.device}")
    print(f"  训练迭代: {config.training.num_iterations}")
    print(f"  批次大小: {config.training.batch_size}")
    print(f"  Few-shot: {config.training.num_shots}")
    print(f"  LoRA Rank: {config.training.lora.rank}")
    print(f"  LoRA类型: {config.training.lora.type}")
    
    set_seed(config.seed)
    
    # 2. 数据加载器管理器
    print("\n[数据加载] 初始化数据管理器...")
    data_manager = DataLoaderManager(
        root=config.data_root,
        batch_size=config.training.batch_size,
        num_workers=4,
        num_shots=config.training.num_shots,
    )
    
    # 3. 获取数据集信息
    print("\n[数据加载] 获取数据集信息...")
    try:
        train_transform, test_transform = get_transforms("aircraft")
        
        # 训练数据
        train_loader, _, test_loader, class_names = data_manager.get_train_loaders(
            dataset_name="aircraft",
            transform_train=train_transform,
            transform_test=test_transform,
        )
        print(f"  ✓ Aircraft: {len(class_names)} 个类别")
        print(f"  ✓ 训练样本: {len(train_loader.dataset) if hasattr(train_loader, 'dataset') else 'unknown'}")
        
        # OOD数据
        _, ood_test_loader, _, ood_class_names = data_manager.get_train_loaders(
            dataset_name="dtd",
            transform_train=test_transform,
            transform_test=test_transform,
        )
        print(f"  ✓ DTD (OOD): {len(ood_class_names)} 个类别")
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 4. 创建Orchestrator
    print("\n[Pipeline] 初始化Pipeline编排器...")
    orchestrator = PipelineOrchestrator(config)
    
    # 设置类别数量
    num_classes_map = {
        "aircraft": len(class_names),
        "dtd": len(ood_class_names),
    }
    orchestrator.setup_task_iterator(config.dataset_sequence, num_classes_map)
    
    # 5. 注册Pipeline组件
    print("[Pipeline] 注册Pipeline组件...")
    orchestrator.register_training_pipeline(TrainingPipeline(config.training))
    orchestrator.register_inference_pipeline(InferencePipeline(config.inference))
    orchestrator.register_evaluation_pipeline(EvaluationPipeline(config.evaluation))
    
    # 6. 运行任务
    print("\n" + "=" * 70)
    print("开始运行任务")
    print("=" * 70)
    
    model_state = ModelState()
    stats_cache = StatsCache()
    
    for task_context in orchestrator.task_iterator:
        dataset_name = task_context.datasets[0]
        
        print(f"\n{'-'*60}")
        print(f"任务 {task_context.task_id}: {dataset_name}")
        print(f"类别数: {len(class_names)}")
        print(f"全局偏移: {task_context.global_class_offset}")
        print(f"{'-'*60}")
        
        # ===== Training =====
        print("\n[1/3] 训练阶段...")
        print(f"      开始训练（{config.training.num_iterations} 次迭代）...")
        
        try:
            train_results = orchestrator.training_pipeline.run(
                task_context=task_context,
                model_state=model_state,
                train_loader=train_loader,
                class_names=class_names,
            )
            model_state = train_results["model_state"]
            
            print(f"\n      ✓ 训练完成")
            print(f"        最终Loss: {train_results['training_history']['final_loss']:.4f}")
            print(f"        最终Acc: {train_results['training_history']['final_accuracy']:.2%}")
            
        except Exception as e:
            print(f"\n      ❌ 训练失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # ===== Inference =====
        print("\n[2/3] 推理阶段...")
        print("      构建分类器组件...")
        
        try:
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
            
            print(f"\n      ✓ 分类器构建完成")
            print(f"        缓存类别数: {stats_cache.get_num_classes()}")
            print(f"        Zero-shot分类器: {len(inference_results['zeroshot_classifiers'])}")
            
            # 检查各组件
            for name, component in classifier_components.items():
                status = "✓" if component is not None else "✗"
                print(f"        {status} {name}")
            
        except Exception as e:
            print(f"\n      ❌ 推理阶段失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # ===== Evaluation =====
        print("\n[3/3] 评估阶段...")
        print("      在ID和OOD数据上评估...")
        
        try:
            eval_results = orchestrator.evaluation_pipeline.run(
                task_context=task_context,
                model_state=model_state,
                stats_cache=stats_cache,
                id_data_loaders={"aircraft": test_loader},
                ood_data_loaders={"dtd": ood_test_loader},
                id_class_names={"aircraft": class_names},
                ood_class_names={"dtd": ood_class_names},
                classifier_components=classifier_components,
            )
            
            print(f"\n      ✓ 评估完成")
            
            # 打印结果摘要
            results = eval_results["results"]
            
            if "id_results" in results and "aircraft" in results["id_results"]:
                id_acc = results["id_results"]["aircraft"]["accuracy"]
                print(f"        ID (Aircraft) Acc: {id_acc:.2%}")
            
            if "ood_results" in results and "dtd" in results["ood_results"]:
                ood_acc = results["ood_results"]["dtd"]["accuracy"]
                print(f"        OOD (DTD) Acc: {ood_acc:.2%}")
            
            # 持续学习指标
            if "continual_learning" in results:
                cl = results["continual_learning"]
                print(f"\n        持续学习指标:")
                print(f"          Average Accuracy: {cl.get('average_accuracy', 0):.4f}")
            
        except Exception as e:
            print(f"\n      ❌ 评估阶段失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # 保存结果
        orchestrator.all_results.append({
            "task_id": task_context.task_id,
            "datasets": task_context.datasets,
            "results": eval_results["results"],
        })
    
    # 7. 最终摘要
    print("\n" + "=" * 70)
    print("✅ 真实数据验证成功完成！")
    print("=" * 70)
    print(f"\n所有阶段均正常运行:")
    print(f"  ✓ Training Pipeline (LoRA-NSP微调)")
    print(f"  ✓ Inference Pipeline (LR-RGDA + 自适应分类器)")
    print(f"  ✓ Evaluation Pipeline (ID/OOD评估)")
    print(f"\n输出目录: {config.output_dir}")
    
    return True


if __name__ == "__main__":
    try:
        success = test_real_data_pipeline()
        if success:
            print("\n🎉 所有测试通过！")
            sys.exit(0)
        else:
            print("\n❌ 测试失败")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 未预期的错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
