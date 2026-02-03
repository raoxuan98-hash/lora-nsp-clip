import os
import sys
import torch
import argparse
import logging
from models.trainer import Trainer
from utils_data import get_transforms, get_xtail_trainloader, get_xtail_testloader

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="测试Trainer类的train函数")
    # 数据集相关参数
    parser.add_argument("--dataset_sequence", type=list, default=["aircraft"], help="数据集名称")
    parser.add_argument("--root", type=str, default="/home/raoxuan/projects/data/X-TAIL/", help="数据集根目录")
    parser.add_argument("--num_shots", type=int, default=16, help="每个类别的样本数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    
    # 训练相关参数
    parser.add_argument("--iterations", type=int, default=200, help="训练迭代次数")
    parser.add_argument("--lr", type=float, default=0.0005, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="权重衰减")
    
    # LoRA相关参数
    parser.add_argument("--lora_rank", type=int, default=4, help="LoRA秩")
    parser.add_argument("--lora_type", type=str, default="lora_nsp", choices=["lora_sgp", "lora_nsp"], help="LoRA类型")
    parser.add_argument("--nsp_eps", type=float, default=0.1, help="NSP epsilon")
    parser.add_argument("--nsp_weight", type=float, default=1.0, help="NSP权重")
    parser.add_argument("--weight_temp", type=float, default=0.1, help="权重温度")
    parser.add_argument("--weight_kind", type=str, default="linear", choices=["linear", "quadratic"], help="权重类型")
    parser.add_argument("--weight_p", type=float, default=2.0, help="权重p参数")
    
    # 设备参数
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="计算设备")
    
    return parser.parse_args()

def main():
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # 解析参数
    args = parse_args()
    
    # 打印配置信息
    logging.info(f"数据集路径: {args.root}")
    logging.info(f"使用设备: {args.device}")
    logging.info(f"LoRA类型: {args.lora_type}, 秩: {args.lora_rank}")
    
    # 获取数据变换
    transform_train, transform_test = get_transforms(args.dataset_sequence[0])

    train_loader, train_loader4updating, _, classnames = get_xtail_trainloader(
        root=args.root, dataset_name=args.dataset_sequence[0], transform_train=transform_train,
        transform_test=transform_test, num_shots=args.num_shots, batch_size=args.batch_size, num_workers=4)

    test_loader, merged_classnames, test_indices = get_xtail_testloader(
        root=args.root, dataset_sequence=args.dataset_sequence, transform_test=transform_test,
        batch_size=args.batch_size, num_workers=4)
    
    trainer = Trainer(args)
    trainer.train(train_loader=train_loader, class_names=classnames)
    acc = trainer.evaluate(test_loader=test_loader, class_names=merged_classnames)
    print(acc)


if __name__ == "__main__":
    main()