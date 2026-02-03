#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整OOD检测pipeline启动脚本 - 支持模型微调

这个脚本展示了如何使用增强版的OODPipeline：
1. 可选的模型微调（参考demo_ood.py中的联合微调方法）
2. 使用新管道系统进行OOD检测
3. 评估和可视化结果
"""

import argparse
import os
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="完整OOD检测pipeline（支持模型微调）")
    
    # 数据集配置
    parser.add_argument("--data_root", type=str, 
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="数据集根目录路径")
    
    # ID/OOD数据集
    parser.add_argument("--id_datasets", type=str, nargs='+',
                       default=["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"],
                       help="In-Distribution数据集列表")
    parser.add_argument("--ood_datasets", type=str, nargs='+',
                       default=["dtd", "eurosat", "mnist", "sun397"],
                       help="Out-of-Distribution数据集列表")
    
    # 训练参数
    parser.add_argument("--num_shots", type=int, default=16,
                       help="少样本学习中的shot数量")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="批处理大小")
    
    # 微调参数
    parser.add_argument("--enable_finetuning", action="store_true", default=True,
                       help="是否启用模型微调功能 (默认: 启用，添加此参数保持启用)")
    parser.add_argument("--finetune_iterations", type=int, default=500,
                       help="微调迭代次数")
    parser.add_argument("--finetune_lr", type=float, default=5e-5,
                       help="微调学习率")
    parser.add_argument("--finetune_weight_decay", type=float, default=3e-5,
                       help="微调权重衰减")
    parser.add_argument("--finetune_lora_rank", type=int, default=4,
                       help="LoRA秩")
    
    # OOD评估参数
    parser.add_argument("--classifier_types", type=str, nargs='+',
                       default=["lda", "qda", "lowrank_qda"],
                       help="要评估的分类器类型")
    
    # 分类器超参数
    # LDA参数
    parser.add_argument("--lda_reg_alpha", type=float, default=0.3,
                       help="LDA正则化参数 (默认: 0.3)")
    
    # QDA参数
    parser.add_argument("--qda_reg_alpha1", type=float, default=0.20,
                       help="QDA正则化参数1 (默认: 0.20)")
    parser.add_argument("--qda_reg_alpha2", type=float, default=0.20,
                       help="QDA正则化参数2 (默认: 0.20)")
    parser.add_argument("--qda_reg_alpha3", type=float, default=0.20,
                       help="QDA正则化参数3 (默认: 0.20)")
    
    # Lowrank QDA参数
    parser.add_argument("--lowrank_qda_rank", type=int, default=64,
                       help="低秩QDA的秩 (默认: 64)")
    
    # SGD参数
    parser.add_argument("--sgd_max_steps", type=int, default=5000,
                       help="SGD最大训练步数 (默认: 5000)")
    parser.add_argument("--sgd_steps_per_class", type=int, default=5,
                       help="SGD每类额外步数 (默认: 5)")
    parser.add_argument("--sgd_lr", type=float, default=1e-3,
                       help="SGD学习率 (默认: 1e-3)")
    parser.add_argument("--sgd_linear", action="store_true", default=True,
                       help="SGD是否使用线性分类器 (默认: True)")
    parser.add_argument("--sgd_alpha1", type=float, default=1.0,
                       help="SGD正则化alpha1 (默认: 1.0)")
    parser.add_argument("--sgd_alpha2", type=float, default=0.0,
                       help="SGD正则化alpha2 (默认: 0.0)")
    parser.add_argument("--sgd_alpha3", type=float, default=0.0,
                       help="SGD正则化alpha3 (默认: 0.0)")
    
    parser.add_argument("--device", type=str, default="cuda",
                       help="计算设备")
    
    # 测试样本数量控制
    parser.add_argument("--max_test_samples", type=int, default=1000,
                       help="每个测试数据集的最大样本数量（None表示不限制）")
    
    return parser.parse_args()


def main(args):
    """主函数"""
    import logging
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    print("\n" + "="*80)
    print("完整OOD检测Pipeline - 支持模型微调")
    print("="*80)
    
    # 检查参数
    print("\n配置参数:")
    print(f"  数据根目录: {args.data_root}")
    print(f"  ID数据集: {args.id_datasets}")
    print(f"  OOD数据集: {args.ood_datasets}")
    print(f"  少样本数量: {args.num_shots}")
    print(f"  批处理大小: {args.batch_size}")
    print(f"  计算设备: {args.device}")
    print(f"  启用微调: {'是' if args.enable_finetuning else '否'}")
    print(f"  最大测试样本数: {args.max_test_samples if args.max_test_samples is not None else '无限制'}")
    
    if args.enable_finetuning:
        print(f"  微调参数:")
        print(f"    迭代次数: {args.finetune_iterations}")
        print(f"    学习率: {args.finetune_lr}")
        print(f"    权重衰减: {args.finetune_weight_decay}")
        print(f"    LoRA秩: {args.finetune_lora_rank}")
    
    print(f"  分类器类型: {args.classifier_types}")
    
    # 显示分类器超参数
    print(f"  分类器超参数:")
    if "lda" in args.classifier_types:
        print(f"    LDA正则化参数: {args.lda_reg_alpha}")
    if "qda" in args.classifier_types or "lowrank_qda" in args.classifier_types:
        print(f"    QDA正则化参数: α1={args.qda_reg_alpha1}, α2={args.qda_reg_alpha2}, α3={args.qda_reg_alpha3}")
    if "lowrank_qda" in args.classifier_types:
        print(f"    低秩QDA秩: {args.lowrank_qda_rank}")
    if "sgd" in args.classifier_types:
        print(f"    SGD参数: max_steps={args.sgd_max_steps}, steps_per_class={args.sgd_steps_per_class}, lr={args.sgd_lr}, linear={args.sgd_linear}, α1={args.sgd_alpha1}, α2={args.sgd_alpha2}, α3={args.sgd_alpha3}")
    
    print("="*80 + "\n")
    
    # 创建参数对象
    class Args:
        def __init__(self):
            self.root = args.data_root
            self.num_shots = args.num_shots
            self.batch_size = args.batch_size
            self.device = args.device
            self.max_test_samples = args.max_test_samples
    
    args_config = Args()
    
    # 导入必要的模块
    from classifier.ood_pipeline import OODPipeline, SimpleOODPipeline
    
    # 收集分类器超参数
    classifier_kwargs = {}
    
    # LDA参数
    if "lda" in args.classifier_types:
        classifier_kwargs['lda_reg_alpha'] = args.lda_reg_alpha
    
    # QDA参数 (QDA和Lowrank QDA共享)
    if "qda" in args.classifier_types or "lowrank_qda" in args.classifier_types:
        classifier_kwargs['qda_reg_alpha1'] = args.qda_reg_alpha1
        classifier_kwargs['qda_reg_alpha2'] = args.qda_reg_alpha2
        classifier_kwargs['qda_reg_alpha3'] = args.qda_reg_alpha3
    
    # Lowrank QDA参数
    if "lowrank_qda" in args.classifier_types:
        classifier_kwargs['rank'] = args.lowrank_qda_rank
    
    # SGD参数
    if "sgd" in args.classifier_types:
        classifier_kwargs['sgd_max_steps'] = args.sgd_max_steps
        classifier_kwargs['sgd_steps_per_class'] = args.sgd_steps_per_class
        classifier_kwargs['sgd_lr'] = args.sgd_lr
        classifier_kwargs['sgd_linear'] = args.sgd_linear
        classifier_kwargs['sgd_alpha1'] = args.sgd_alpha1
        classifier_kwargs['sgd_alpha2'] = args.sgd_alpha2
        classifier_kwargs['sgd_alpha3'] = args.sgd_alpha3
    
    # 方式1: 使用完整的OODPipeline（更灵活）
    print("\n" + "="*80)
    print("方式1: 使用完整的OODPipeline（更灵活）")
    print("="*80 + "\n")
    
    # 创建微调参数
    finetune_kwargs = {}
    if args.enable_finetuning:
        finetune_kwargs = {
            'iterations': args.finetune_iterations,
            'lr': args.finetune_lr,
            'weight_decay': args.finetune_weight_decay,
            'lora_rank': args.finetune_lora_rank,
            'seed': 42
        }
    
    # 创建管道实例（如果不提供模型，会自动创建）
    pipeline = OODPipeline(
        model=None,  # 让管道自动创建模型
        device=args.device,
        enable_finetuning=args.enable_finetuning,
        finetune_kwargs=finetune_kwargs,
        **classifier_kwargs
    )
    
    # 运行完整工作流程
    try:
        results = pipeline.run_complete_workflow(
            id_datasets=args.id_datasets,
            ood_datasets=args.ood_datasets,
            args=args_config,
            classifier_types=args.classifier_types,
            finetune=args.enable_finetuning
        )
        
        print("\n" + "="*80)
        print("工作流程完成！")
        print("="*80 + "\n")
        
    except Exception as e:
        logger.error(f"工作流程执行失败: {e}")
        raise
    
    # 获取微调后的模型，用于后续评估
    finetuned_model = pipeline.model
    
    # 方式2: 使用SimpleOODPipeline（更简单）
    print("\n" + "="*80)
    print("方式2: 使用SimpleOODPipeline（更简单）")
    print("="*80 + "\n")
    
    # 创建简化管道
    # 注意：直接传递微调后的模型，避免创建新的未微调模型
    simple_pipeline = SimpleOODPipeline(
        model=finetuned_model,  # 传递微调后的模型
        id_datasets=args.id_datasets,
        ood_datasets=args.ood_datasets,
        args=args_config,
        enable_finetuning=False,  # 模型已经微调，不需要再次微调
        finetune_kwargs=None,
        max_test_samples=args.max_test_samples
    )
    
    # 运行完整评估
    try:
        df = simple_pipeline.run_full_evaluation(
            classifier_types=args.classifier_types,
            finetune=False  # 不需要再次微调
        )
        
        print("\n" + "="*80)
        print("完整评估完成！")
        print("="*80 + "\n")
        
        # 显示DataFrame结果
        print("评估结果DataFrame:")
        print(df.head())
        
    except Exception as e:
        logger.error(f"评估执行失败: {e}")
        raise
    
    print("\n" + "="*80)
    print("完成!")
    print("="*80)
    
    print("\n使用说明:")
    print("1. 如需启用模型微调，添加 --enable_finetuning 参数")
    print("2. 可以调整微调参数以获得更好的性能")
    print("3. 可以指定不同的ID/OOD数据集进行实验")
    print("="*80)


if __name__ == "__main__":
    # 解析命令行参数
    command_line_args = parse_args()
    
    # 开始执行
    main(command_line_args)
