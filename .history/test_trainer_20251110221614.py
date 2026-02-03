
import os
import sys
import torch
import argparse
import logging
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.trainer import Trainer
from models.clip import get_clip_model

def create_mock_data(num_samples=100, num_classes=10, image_size=224):
    """创建模拟数据用于测试"""
    # 创建随机图像数据 (batch_size, channels, height, width)
    images = torch.randn(num_samples, 3, image_size, image_size)
    # 创建随机标签 (0到num_classes-1)
    labels = torch.randint(0, num_classes, (num_samples,))
    
    # 创建数据集和数据加载器
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    return dataloader

def create_mock_classnames(num_classes=10):
    """创建模拟类别名称"""
    classnames = [f"class_{i}" for i in range(num_classes)]
    return classnames

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="测试Trainer类")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", 
                        help="使用的设备")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--iterations", type=int, default=100, help="训练迭代次数")
    parser.add_argument("--lora_rank", type=int, default=4, help="LoRA rank")
    parser.add_argument("--lora_type", type=str, default="lora_sgp", choices=["lora_sgp", "lora_nsp"], 
                        help="LoRA类型")
    parser.add_argument("--nsp_eps", type=float, default=0.1, help="NSP epsilon")
    parser.add_argument("--nsp_weight", type=float, default=1.0, help="NSP weight")
    parser.add_argument("--weight_temp", type=float, default=0.1, help="权重温度")
    parser.add_argument("--weight_kind", type=str, default="linear", choices=["linear", "quadratic"], 
                        help="权重类型")
    parser.add_argument("--weight_p", type=float, default=2.0, help="权重p参数")
    parser.add_argument("--log_level", type=str, default="INFO", help="日志级别")
    
    return parser.parse_args()

def main():
    # 解析参数
    args = parse_args()
    
    # 设置日志
    logging.basicConfig(level=getattr(logging, args.log_level),
                       format='%(asctime)s - %(levelname)s - %(message)s')
    
    logging.info(f"使用设备: {args.device}")
    logging.info(f"LoRA类型: {args.lora_type}, LoRA rank: {args.lora_rank}")
    
    try:
        # 创建Trainer实例
        trainer = Trainer(args)
        logging.info("Trainer实例创建成功")
        
        # 创建模拟数据
        train_loader = create_mock_data(num_samples=100, num_classes=10)
        class_names = create_mock_classnames(num_classes=10)
