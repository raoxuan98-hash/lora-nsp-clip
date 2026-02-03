#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整OOD检测pipeline启动脚本

这个脚本展示了如何：
1. 微调CLIP模型（使用LADA方法）
2. 使用新管道系统进行OOD检测
3. 评估和可视化结果

注意：这需要配置正确数据集路径和适当的硬件资源
"""

import argparse
import os
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="完整OOD检测pipeline")
    
    # 数据集配置
    parser.add_argument("--data_config", type=str, default="TAIL",
                       help="数据集配置文件名称（在configs/data/目录下）")
    parser.add_argument("--model_config", type=str, default="clip_vit_b16",
                       help="模型配置文件名称（在configs/model/目录下）")
    parser.add_argument("--num_shots", type=int, default=16,
                       help="少样本学习中的shot数量")
    parser.add_argument("--root", type=str, 
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="数据集根目录路径")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=40,
                       help="训练轮数（对每个数据集）")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="批处理大小")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="学习率")
    parser.add_argument("--output_dir", type=str, default="ood_pipeline_output",
                       help="输出目录")
    
    # OOD评估参数
    parser.add_argument("--id_datasets", type=str, nargs='+',
                       default=["caltech101", "flowers", "oxford_pets"],
                       help="In-Distribution数据集列表")
    parser.add_argument("--ood_datasets", type=str, nargs='+',
                       default=["dtd", "eurosat", "mnist"],
                       help="Out-of-Distribution数据集列表")
    parser.add_argument("--classifier_types", type=str, nargs='+',
                       default=["lda", "qda", "lowrank_qda"],
                       help="要评估的分类器类型")
    
    # 运行模式
    parser.add_argument("--skip_training", action="store_true",
                       help="跳过模型微调阶段，直接进行OOD评估")
    parser.add_argument("--skip_ood_eval", action="store_true",
                       help="跳过OOD评估阶段，只进行模型微调")
    parser.add_argument("--use_pretrained", type=str, default=None,
                       help="使用预训练模型路径，跳过微调")
    
    return parser.parse_args()


def run_model_finetuning(args):
    """
    运行模型微调阶段
    
    注意：这需要实际的数据集和计算资源
    """
    print("\n" + "="*80)
    print("阶段1: CLIP模型LADA微调")
    print("="*80)
    
    # 构造命令行参数
    cmd_args = [
        "python", "main_lada.py",
        "--data", args.data_config,
        "--model", args.model_config,
        "num_shots", str(args.num_shots),
        "dataset", args.id_datasets[0],  # 使用第一个ID数据集作为示例
        "num_epochs", str(args.num_epochs),
        "output_dir", args.output_dir
    ]
    
    print("将执行的命令:")
    print(" ".join(cmd_args))
    
    print("\n在实际环境中，您需要：")
    print("1. 确保数据集已下载并放置在正确路径")
    print("2. 确保有足够的GPU内存")
    print("3. 根据实际需求调整超参数")
    
    # 在实际环境中，这里会执行：
    # import subprocess
    # subprocess.run(cmd_args)
    
    return args.output_dir


def run_ood_evaluation(args, model_path=None):
    """
    运行OOD检测评估阶段
    
    注意：这需要微调后的模型
    """
    print("\n" + "="*80)
    print("阶段2: OOD检测评估（使用新管道系统）")
    print("="*80)
    
    print(f"ID数据集: {args.id_datasets}")
    print(f"OOD数据集: {args.ood_datasets}")
    print(f"分类器类型: {args.classifier_types}")
    
    print("\n代码示例:")
    print("""
from ood_comparison_framework_new import OODBenchmark
import torch

# 1. 加载微调后的模型
# model = load_finetuned_clip_model(model_path)
# model.eval()

# 2. 准备参数
class Args:
    def __init__(self):
        self.root = args.root
        self.num_shots = args.num_shots
        self.batch_size = args.batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 其他参数...

args_config = Args()

# 3. 创建基准测试框架
benchmark = OODBenchmark(model, args_config, args.id_datasets, args.ood_datasets)

# 4. 收集高斯统计（一次性）
benchmark.collect_gaussian_stats(batch_mode=True, batch_size=256)

# 5. 构建分类器
benchmark.build_classifiers(args.classifier_types)

# 6. 评估OOD性能
benchmark.evaluate_ood_performance()

# 7. 获取和展示结果
df = benchmark.get_results_dataframe()
print(df.head())

benchmark.print_summary_report()
benchmark.visualize_results()
    """)
    
    print("\n要实际运行，请确保：")
    print("1. 已安装所有依赖包（torch, numpy, sklearn等）")
    print("2. 有微调后的CLIP模型")
    print("3. 数据集已正确配置")
    
    return None


def main():
    """主函数"""
    args = parse_args()
    
    print("完整OOD检测pipeline启动器")
    print("="*80)
    print("配置:")
    print(f"  数据配置: {args.data_config}")
    print(f"  模型配置: {args.model_config}")
    print(f"  ID数据集: {args.id_datasets}")
    print(f"  OOD数据集: {args.ood_datasets}")
    print(f"  输出目录: {args.output_dir}")
    print("="*80)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 阶段1: 模型微调
    model_output_dir = None
    if not args.skip_training:
        if args.use_pretrained:
            print(f"使用预训练模型: {args.use_pretrained}")
            model_output_dir = args.use_pretrained
        else:
            model_output_dir = run_model_finetuning(args)
    
    # 阶段2: OOD评估
    if not args.skip_ood_eval:
        run_ood_evaluation(args, model_output_dir)
    
    print("\n" + "="*80)
    print("完成!")
    print("="*80)
    
    print("\n下一步：")
    if not args.skip_training and not args.use_pretrained:
        print("1. 在实际环境中运行模型微调:")
        print(f"   python main_lada.py --data {args.data_config} --model {args.model_config} \\")
        print(f"        num_shots {args.num_shots} dataset {args.id_datasets[0]} \\")
        print(f"        num_epochs {args.num_epochs} output_dir {args.output_dir}")
    
    if not args.skip_ood_eval:
        print("\n2. 运行OOD评估:")
        print(f"   python demo_ood_new_pipeline.py")
        print("   或者使用修复后的SimpleOODDetector：")
        print("   from classifier.unified_classifier_builder import SimpleOODDetector")
        print("   # 确保使用修复后的版本（包含model参数）")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
