import os
import torch
import argparse
from torchvision import transforms

from scenario_datasets.build_functions import build_cur_task_data_loader, build_TAIL_testloader, dataset_list


def get_transforms(resolution=224):
    """获取图像变换"""
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(resolution),
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    return transform_train, transform_test


def demo_single_dataset(dataset_name, root, num_shots=16, batch_size=32, num_workers=4):
    """演示单个数据集的dataloader构建"""
    print(f"\n=== 单个数据集演示: {dataset_name} ===")
    
    # 检查数据集是否支持
    if dataset_name not in dataset_list:
        print(f"错误: 数据集 '{dataset_name}' 不支持")
        print(f"支持的数据集: {list(dataset_list.keys())}")
        return None
    
    # 获取数据变换
    transform_train, transform_test = get_transforms()
    
    # 构建dataloader
    try:
        train_loader, train_loader4updating, test_loader, classnames = build_cur_task_data_loader(
            root=root,
            dataset_name=dataset_name,
            transform_train=transform_train,
            transform_test=transform_test,
            num_shots=num_shots,
            batch_size=batch_size,
            num_workers=num_workers
        )
        
        print(f"数据集: {dataset_name}")
        print(f"类别数量: {len(classnames)}")
        print(f"训练样本数: {len(train_loader.dataset)}")
        print(f"测试样本数: {len(test_loader.dataset)}")
        print(f"训练批次数: {len(train_loader)}")
        print(f"测试批次数: {len(test_loader)}")
        print(f"前5个类别: {classnames[:5]}")
        
        # 获取一个批次的数据示例
        train_batch = next(iter(train_loader))
        print(f"训练批次形状: {train_batch[0].shape}, 标签形状: {train_batch[1].shape}")
        
        return train_loader, test_loader, classnames
        
    except Exception as e:
        print(f"构建dataloader时出错: {e}")
        return None


def demo_multiple_datasets(dataset_sequence, root, batch_size=32, num_workers=4, max_num_per_dataset=None):
    """演示多个数据集的dataloader构建"""
    print(f"\n=== 多数据集演示 (TAIL) ===")
    print(f"数据集序列: {dataset_sequence}")
    if max_num_per_dataset is not None:
        print(f"每个数据集最大样本数: {max_num_per_dataset}")
    
    # 获取数据变换
    _, transform_test = get_transforms()
    
    # 构建TAIL测试dataloader
    try:
        test_loader, merged_classnames, indices = build_TAIL_testloader(
            root=root,
            dataset_sequence=dataset_sequence,
            transform_test=transform_test,
            batch_size=batch_size,
            num_workers=num_workers,
            max_num_per_dataset=max_num_per_dataset
        )
        
        print(f"总类别数量: {len(merged_classnames)}")
        print(f"总测试样本数: {len(test_loader.dataset)}")
        print(f"测试批次数: {len(test_loader)}")
        print(f"数据集索引: {indices}")
        
        # 显示每个数据集的类别数
        start_idx = 0
        for i, dataset_name in enumerate(dataset_sequence):
            end_idx = indices[i] if i < len(indices) else len(merged_classnames)
            num_classes = end_idx - start_idx
            print(f"  {dataset_name}: {num_classes} 类别 (索引 {start_idx}-{end_idx-1})")
            start_idx = end_idx
        
        # 获取一个批次的数据示例
        test_batch = next(iter(test_loader))
        print(f"测试批次形状: {test_batch[0].shape}, 标签形状: {test_batch[1].shape}")
        
        return test_loader, merged_classnames
        
    except Exception as e:
        print(f"构建TAIL dataloader时出错: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="数据集dataloader演示")
    parser.add_argument("--dataset", "-d", type=str, default="caltech101", 
                        help="单个数据集名称")
    parser.add_argument("--root", "-r", type=str, default="/home/raoxuan/projects/data/X-TAIL/",
                        help="数据集根目录")
    parser.add_argument("--num_shots", "-n", type=int, default=16,
                        help="每个类别的样本数 (少样本学习)")
    parser.add_argument("--batch_size", "-b", type=int, default=32,
                        help="批次大小")
    parser.add_argument("--num_workers", "-w", type=int, default=4,
                        help="数据加载器工作进程数")
    parser.add_argument("--multi", "-m", action="store_true", default=True,
                        help="演示多数据集模式")
    parser.add_argument("--max_num_per_dataset", type=int, default=None,
                        help="每个数据集的最大样本数")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LADA 数据集 DataLoader 演示")
    print("=" * 60)
    
    # 显示支持的数据集
    print(f"支持的数据集: {list(dataset_list.keys())}")
    
    if args.multi:
        # 演示多数据集模式
        dataset_sequence = ["aircraft", "caltech101", "dtd", "flowers"]
        demo_multiple_datasets(
            dataset_sequence=dataset_sequence,
            root=args.root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_num_per_dataset=args.max_num_per_dataset
        )
    else:
        # 演示单个数据集模式
        demo_single_dataset(
            dataset_name=args.dataset,
            root=args.root,
            num_shots=args.num_shots,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
    
    print("\n演示完成!")


if __name__ == "__main__":
    main()