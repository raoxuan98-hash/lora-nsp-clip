#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整OOD检测pipeline启动脚本
保留了原始数据路径，同时包含AMP加速和代码结构优化
"""

import argparse
import logging
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

def parse_args():
    parser = argparse.ArgumentParser(description="完整OOD检测pipeline（支持模型微调）")
    
    # --- 路径配置 ---
    parser.add_argument("--data_root", type=str, 
                        default="/home/raoxuan/projects/data/X-TAIL/", 
                        help="主数据集根目录")
    
    # 参考数据集路径
    parser.add_argument("--ref_data_root", type=str, 
                        default="/data1/open_datasets/flickr8k/", 
                        help="参考数据集(Flickr8k)根目录")
    
    # --- ID/OOD 数据集配置 ---
    parser.add_argument("--id_datasets", type=str, nargs='+',
                        default=["caltech101", "flowers", "oxford_pets", "stanford_cars"],
                        help="In-Distribution数据集列表")
    parser.add_argument("--ood_datasets", type=str, nargs='+',
                        default=["dtd", "eurosat", "mnist", "food101"],
                        help="Out-of-Distribution数据集列表")
    
    # --- 训练/微调配置 ---
    parser.add_argument("--num_shots", type=int, default=16, help="Few-shot样本数")
    parser.add_argument("--batch_size", type=int, default=32, help="批处理大小")
    parser.add_argument("--enable_finetuning", action="store_true", default=True, help="是否启用微调")
    parser.add_argument("--finetune_iterations", type=int, default=500, help="微调迭代次数")
    parser.add_argument("--finetune_lr", type=float, default=5e-5, help="微调学习率")
    parser.add_argument("--finetune_weight_decay", type=float, default=3e-5, help="权重衰减")
    parser.add_argument("--finetune_lora_rank", type=int, default=4, help="LoRA秩")
    parser.add_argument("--use_amp", action="store_true", default=True, help="是否使用自动混合精度训练")
    
    # --- 分类器配置 ---
    parser.add_argument("--classifier_types", type=str, nargs='+',
                        default=["lda", "qda", "lowrank_qda"],
                        help="分类器类型")
    
    # LDA/QDA 参数
    parser.add_argument("--lda_reg_alpha", type=float, default=0.3, help="LDA正则化")
    parser.add_argument("--qda_reg_alpha1", type=float, default=0.20)
    parser.add_argument("--qda_reg_alpha2", type=float, default=0.20)
    parser.add_argument("--qda_reg_alpha3", type=float, default=0.20)
    parser.add_argument("--lowrank_qda_rank", type=int, default=64, help="低秩QDA的秩")
    
    # SGD 参数
    parser.add_argument("--sgd_max_steps", type=int, default=5000)
    parser.add_argument("--sgd_lr", type=float, default=1e-3)
    parser.add_argument("--sgd_linear", action="store_true", default=True)
    parser.add_argument("--sgd_alpha1", type=float, default=1.0)
    parser.add_argument("--sgd_alpha2", type=float, default=0.0)
    parser.add_argument("--sgd_alpha3", type=float, default=0.0)

    # --- 系统配置 ---
    parser.add_argument("--device", type=str, default="cuda", help="计算设备")
    parser.add_argument("--max_test_samples", type=int, default=1000, help="最大测试样本数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    return parser.parse_args()

def main(args):
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger("Main")
    
    logger.info("="*80)
    logger.info("启动OOD检测 Pipeline")
    logger.info(f"数据路径: {args.data_root}")
    logger.info(f"参考数据路径: {args.ref_data_root}")
    logger.info(f"设备: {args.device} | 微调: {args.enable_finetuning} | AMP加速: {args.use_amp}")
    logger.info("="*80)

    try:
        from classifier.ood_pipeline import OODPipeline
    except ImportError as e:
        logger.error(f"导入失败: {e}")
        sys.exit(1)

    # 准备分类器参数字典
    classifier_kwargs = {
        'lda_reg_alpha': args.lda_reg_alpha,
        'qda_reg_alpha1': args.qda_reg_alpha1,
        'qda_reg_alpha2': args.qda_reg_alpha2,
        'qda_reg_alpha3': args.qda_reg_alpha3,
        'rank': args.lowrank_qda_rank,
        'sgd_max_steps': args.sgd_max_steps,
        'sgd_lr': args.sgd_lr,
        'sgd_linear': args.sgd_linear,
        'sgd_alpha1': args.sgd_alpha1,
        'sgd_alpha2': args.sgd_alpha2,
        'sgd_alpha3': args.sgd_alpha3
    }

    # 准备微调参数
    finetune_kwargs = {}
    if args.enable_finetuning:
        finetune_kwargs = {
            'iterations': args.finetune_iterations,
            'lr': args.finetune_lr,
            'weight_decay': args.finetune_weight_decay,
            'lora_rank': args.finetune_lora_rank,
            'use_amp': args.use_amp,
            'ref_data_root': args.ref_data_root, # 传递路径
            'seed': args.seed
        }

    # 初始化 Pipeline
    pipeline = OODPipeline(
        device=args.device,
        enable_finetuning=args.enable_finetuning,
        finetune_kwargs=finetune_kwargs,
        **classifier_kwargs
    )

    try:
        # 运行工作流
        pipeline.run_complete_workflow(
            id_datasets=args.id_datasets,
            ood_datasets=args.ood_datasets,
            args=args, 
            classifier_types=args.classifier_types,
            finetune=args.enable_finetuning
        )
    except Exception as e:
        logger.exception("工作流程执行过程中发生错误")
        sys.exit(1)

if __name__ == "__main__":
    args = parse_args()
    main(args)