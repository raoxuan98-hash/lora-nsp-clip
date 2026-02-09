"""
X-TAIL完整数据集实验脚本

使用全部10个数据集进行CLIP持续学习实验
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import ExperimentConfig
from data import DataLoaderManager, get_transforms


# X-TAIL全部数据集信息
XTAIL_DATASETS = {
    "aircraft": {
        "name": "Aircraft",
        "num_classes": 100,
        "description": "FGVC-Aircraft Dataset (飞机型号识别)",
        "type": "fine-grained"
    },
    "caltech101": {
        "name": "Caltech101",
        "num_classes": 101,
        "description": "Caltech 101 (物体分类)",
        "type": "object"
    },
    "dtd": {
        "name": "DTD",
        "num_classes": 47,
        "description": "Describable Textures Dataset (纹理描述)",
        "type": "texture"
    },
    "eurosat": {
        "name": "EuroSAT",
        "num_classes": 10,
        "description": "EuroSAT (卫星图像分类)",
        "type": "satellite"
    },
    "flowers": {
        "name": "Flowers",
        "num_classes": 102,
        "description": "Oxford 102 Flowers (花卉分类)",
        "type": "fine-grained"
    },
    "food101": {
        "name": "Food101",
        "num_classes": 101,
        "description": "Food-101 (食物分类)",
        "type": "object"
    },
    "mnist": {
        "name": "MNIST",
        "num_classes": 10,
        "description": "MNIST (手写数字)",
        "type": "digit"
    },
    "oxford_pets": {
        "name": "Oxford Pets",
        "num_classes": 37,
        "description": "Oxford-IIIT Pet Dataset (宠物分类)",
        "type": "fine-grained"
    },
    "stanford_cars": {
        "name": "Stanford Cars",
        "num_classes": 196,
        "description": "Stanford Cars Dataset (汽车型号识别)",
        "type": "fine-grained"
    },
    "sun397": {
        "name": "SUN397",
        "num_classes": 397,
        "description": "SUN397 (场景分类)",
        "type": "scene"
    },
}


def print_dataset_info():
    """打印X-TAIL数据集信息"""
    print("=" * 80)
    print("X-TAIL Benchmark - 完整数据集信息")
    print("=" * 80)
    print()
    
    total_classes = 0
    
    for i, (key, info) in enumerate(XTAIL_DATASETS.items(), 1):
        print(f"{i:2d}. {info['name']:15s} | Classes: {info['num_classes']:3d} | "
              f"Type: {info['type']:12s} | {info['description']}")
        total_classes += info['num_classes']
    
    print()
    print(f"总计: {len(XTAIL_DATASETS)} 个数据集, {total_classes} 个类别")
    print("=" * 80)
    print()


def verify_datasets(data_root: str) -> dict:
    """验证数据集是否存在并获取实际类别数"""
    print("验证数据集...")
    
    data_manager = DataLoaderManager(
        root=data_root,
        batch_size=32,
        num_workers=4,
        num_shots=16,
    )
    
    verified_datasets = {}
    missing_datasets = []
    
    for dataset_name in XTAIL_DATASETS.keys():
        try:
            train_transform, test_transform = get_transforms(dataset_name)
            _, _, _, class_names = data_manager.get_train_loaders(
                dataset_name=dataset_name,
                transform_train=train_transform,
                transform_test=test_transform,
            )
            
            num_classes = len(class_names)
            expected = XTAIL_DATASETS[dataset_name]["num_classes"]
            
            status = "✓" if num_classes == expected else "⚠"
            print(f"  {status} {dataset_name:15s}: {num_classes} classes "
                  f"(expected: {expected})")
            
            verified_datasets[dataset_name] = num_classes
            
        except Exception as e:
            print(f"  ✗ {dataset_name:15s}: 加载失败 - {str(e)[:50]}")
            missing_datasets.append(dataset_name)
    
    print()
    
    if missing_datasets:
        print(f"⚠ 警告: {len(missing_datasets)} 个数据集无法加载:")
        for name in missing_datasets:
            print(f"    - {name}")
    
    return verified_datasets


def create_mode1_config_all(data_root: str, output_dir: str = "./outputs/mode1_full") -> ExperimentConfig:
    """
    创建Mode 1配置: 所有数据集联合训练
    
    将10个数据集合并为一个任务进行联合微调
    """
    all_datasets = list(XTAIL_DATASETS.keys())
    
    config = ExperimentConfig(
        name="xtail_mode1_joint",
        output_dir=output_dir,
        data_root=data_root,
        dataset_sequence=[all_datasets],  # 所有数据集作为一个任务
        id_datasets=all_datasets,
        ood_datasets=[],  # Mode 1中没有OOD（全部用于训练）
    )
    
    return config


def create_mode2_config_all(
    data_root: str,
    id_datasets: list = None,
    output_dir: str = "./outputs/mode2_full"
) -> ExperimentConfig:
    """
    创建Mode 2配置: 每个数据集作为独立任务
    
    10个数据集依次学习，每个作为一个独立任务
    
    Args:
        id_datasets: 指定哪些作为ID（用于微调的），其余作为OOD
                    默认为全部
    """
    all_datasets = list(XTAIL_DATASETS.keys())
    
    # 默认全部作为ID
    if id_datasets is None:
        id_datasets = all_datasets
    
    # 其余作为OOD
    ood_datasets = [d for d in all_datasets if d not in id_datasets]
    
    # 每个数据集作为一个任务
    dataset_sequence = [[name] for name in all_datasets]
    
    config = ExperimentConfig(
        name="xtail_mode2_continual",
        output_dir=output_dir,
        data_root=data_root,
        dataset_sequence=dataset_sequence,
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
    )
    
    return config


def create_custom_group_config(data_root: str, output_dir: str = "./outputs/custom_group") -> ExperimentConfig:
    """
    创建自定义分组配置
    
    将相关数据集分组，每组作为一个任务
    """
    # 分组策略
    groups = [
        ["aircraft", "stanford_cars"],      # 交通工具
        ["flowers", "oxford_pets"],          # 自然生物
        ["food101", "caltech101"],           # 日常物体
        ["dtd", "eurosat"],                  # 纹理和卫星
        ["mnist", "sun397"],                 # 基础和场景
    ]
    
    # 展平获取所有数据集
    all_datasets = [d for group in groups for d in group]
    
    # ID/OOD划分
    id_datasets = ["aircraft", "stanford_cars", "flowers", "oxford_pets", "food101", "caltech101"]
    ood_datasets = ["dtd", "eurosat", "mnist", "sun397"]
    
    config = ExperimentConfig(
        name="xtail_custom_group",
        output_dir=output_dir,
        data_root=data_root,
        dataset_sequence=groups,
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
    )
    
    return config


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="X-TAIL Full Datasets Experiment")
    parser.add_argument("--mode", type=str, default="mode2",
                       choices=["mode1", "mode2", "custom", "info"],
                       help="Experiment mode")
    parser.add_argument("--data_root", type=str,
                       default="/home/raoxuan/projects/data/X-TAIL/",
                       help="Data root directory")
    parser.add_argument("--id_datasets", type=str, nargs="+",
                       default=None,
                       help="ID datasets for Mode 2 (default: all)")
    parser.add_argument("--num_iterations", type=int, default=800,
                       help="Training iterations per task")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default=None)
    
    args = parser.parse_args()
    
    # 打印数据集信息
    print_dataset_info()
    
    if args.mode == "info":
        # 仅查看信息
        verify_datasets(args.data_root)
        return
    
    # 验证数据集
    verified = verify_datasets(args.data_root)
    
    if len(verified) < len(XTAIL_DATASETS):
        print(f"\n⚠ 警告: 只有 {len(verified)}/{len(XTAIL_DATASETS)} 个数据集可用")
        response = input("是否继续? (y/n): ")
        if response.lower() != 'y':
            return
    
    # 创建配置
    if args.mode == "mode1":
        print("\n创建Mode 1配置: 联合训练所有数据集")
        config = create_mode1_config_all(
            args.data_root,
            args.output_dir or "./outputs/mode1_full"
        )
        print(f"  任务数: {config.num_tasks}")
        print(f"  数据集: {config.get_all_datasets()}")
        
    elif args.mode == "mode2":
        print("\n创建Mode 2配置: 增量学习")
        id_datasets = args.id_datasets or list(verified.keys())
        config = create_mode2_config_all(
            args.data_root,
            id_datasets=id_datasets,
            output_dir=args.output_dir or "./outputs/mode2_full"
        )
        print(f"  任务数: {config.num_tasks}")
        print(f"  ID数据集: {config.id_datasets}")
        print(f"  OOD数据集: {config.ood_datasets}")
        
    elif args.mode == "custom":
        print("\n创建自定义分组配置")
        config = create_custom_group_config(
            args.data_root,
            args.output_dir or "./outputs/custom_group"
        )
        print(f"  任务数: {config.num_tasks}")
        for i, task in enumerate(config.dataset_sequence):
            print(f"    任务{i}: {task}")
    
    # 设置训练参数
    config.training.num_iterations = args.num_iterations
    config.training.batch_size = args.batch_size
    
    print(f"\n配置完成!")
    print(f"  训练迭代: {config.training.num_iterations}")
    print(f"  批次大小: {config.training.batch_size}")
    print(f"  输出目录: {config.output_dir}")
    
    # 保存配置
    config_path = os.path.join(config.output_dir, "config.yaml")
    config.save_yaml(config_path)
    print(f"  配置保存: {config_path}")
    
    # 提示如何运行
    print(f"\n运行实验:")
    print(f"  python experiments/run_experiment.py \\")
    print(f"      --mode {args.mode} \\")
    print(f"      --config {config_path}")


if __name__ == "__main__":
    main()
