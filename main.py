import os
import torch
import random
import argparse
import numpy as np
from utils.logger import setup_logger
from utils_data import get_xtail_trainloader, get_xtail_testloader, get_transforms, Flickr8kDataset
from models.trainer import Trainer
def parse_args():
    parser = argparse.ArgumentParser(description="LoRA-NSP Training")
    
    # 数据集相关参数
    parser.add_argument("--dataset_sequence", type=list, default=["aircraft", "caltech101", "dtd", "eurosat", "flowers", "food101", "mnist", "oxford_pets", "stanford_cars", "sun397"], help="Sequence of datasets to use.")
    parser.add_argument("--root", type=str, default="/home/raoxuan/projects/data/X-TAIL/", help="Root directory of the dataset.")
    parser.add_argument("--num_shots", type=int, default=16, help="Number of shots for few-shot learning.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training and testing.")
    parser.add_argument("--max_num_per_test_dataset", type=int, default=1000, help="Maximum number of samples per test dataset.")

    # 训练基础参数
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use for training.")
    parser.add_argument("--iterations", type=int, default=800, help="Number of training iterations.")
    
    # 优化器参数
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=3e-5, help="Weight decay for optimizer.")
    
    # LoRA相关参数
    parser.add_argument("--lora_rank", type=int, default=4, help="Rank for LoRA adaptation.")
    parser.add_argument("--lora_type", type=str, default="lora_nsp", choices=["lora_sgp", "lora_nsp"], help="Type of LoRA adaptation.")
    parser.add_argument("--nsp_eps", type=float, default=0.05, help="Epsilon parameter for NSP.")
    parser.add_argument("--nsp_weight", type=float, default=0.02, help="Weight parameter for NSP.")
    parser.add_argument("--weight_temp", type=float, default=1.0, help="Temperature parameter for weight.")
    parser.add_argument("--weight_kind", type=str, default="log1p")
    parser.add_argument("--weight_p", type=float, default=1.0, help="P parameter for weight function.")

    # 参考数据集参数
    parser.add_argument("--reference_dataset", type=str, default="flickr8k", help="Reference dataset for training.")
    parser.add_argument("--reference_batch_size", type=int, default=32, help="Batch size for reference dataset.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading.")
    
    # 损失函数权重参数
    parser.add_argument("--fd_weight", type=float, default=1.0, help="Weight for feature distillation loss.")
    parser.add_argument("--cd_weight", type=float, default=1.0, help="Weight for cross-modal distillation loss.")
    
    args = parser.parse_args()
    return args


def fix_random_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    print(f"Setting fixed seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main(args):
    """主训练函数"""
    # 设置随机种子
    if args.seed is not None:
        fix_random_seed(args.seed)

    # 初始化参考数据集
    if args.reference_dataset == "flickr8k":
        reference_dataset = Flickr8kDataset(root="/data1/open_datasets/flickr8k/")
    else:
        reference_dataset = None

    train_transform, test_transform = get_transforms("aircraft")
    cross_dataset_test_loader, cross_dataset_class_names, cross_dataset_indices = get_xtail_testloader(
        root=args.root,
        dataset_sequence=args.dataset_sequence,
        transform_test=test_transform,
        batch_size=args.batch_size,
        max_num_per_dataset=args.max_num_per_test_dataset)

    model_trainer = Trainer(args)

    dataset_accuracies = model_trainer.evaluate(
        cross_dataset_test_loader,
        cross_dataset_class_names,
        cross_dataset_indices)
    
    print(dataset_accuracies)

    # 创建训练器并初始化参考数据加载器
    reference_data_loader = model_trainer.initialize_reference_loader(
        reference_dataset=reference_dataset, 
        shuffle=True)

    # 遍历数据集序列进行训练
    for current_dataset in args.dataset_sequence:
        print(f"\n开始训练数据集: {current_dataset}")
        
        # 获取数据变换
        train_transform, test_transform = get_transforms(current_dataset)
        
        # 获取当前数据集的训练和测试加载器
        train_loader, train_loader_for_model_update, test_loader, class_names = get_xtail_trainloader(
            root=args.root,
            dataset_name=current_dataset,
            transform_train=train_transform,
            transform_test=test_transform,
            num_shots=args.num_shots,
            batch_size=args.batch_size)

        # 开始训练
        model_trainer.train(
            train_loader=train_loader,
            class_names=class_names,
            reference_loader=reference_data_loader)
        
        model_trainer.evaluate(
            cross_dataset_test_loader,
            cross_dataset_class_names,
            cross_dataset_indices)
        
        print(f"完成训练数据集: {current_dataset}")


if __name__ == "__main__":
    # 解析命令行参数
    command_line_args = parse_args()
    
    # 设置日志记录器
    setup_logger("output", command_line_args.dataset_sequence[0])
    
    # 开始训练
    main(command_line_args)



        



