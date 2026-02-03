#!/bin/bash

# LADA 数据集 DataLoader 演示运行脚本

echo "=========================================="
echo "LADA 数据集 DataLoader 演示"
echo "=========================================="

# 设置数据集根目录（请根据实际情况修改）
DATASET_ROOT="Path/To/Dataset/Folder"

# 检查是否提供了数据集路径参数
if [ "$1" != "" ]; then
    DATASET_ROOT="$1"
fi

echo "使用数据集根目录: $DATASET_ROOT"
echo ""

# 演示1: 单个数据集
echo "演示1: 单个数据集 (Caltech101)"
echo "命令: python demo_dataloader.py --dataset caltech101 --root $DATASET_ROOT --num_shots 16"
python demo_dataloader.py --dataset caltech101 --root "$DATASET_ROOT" --num_shots 16

echo ""
echo "=========================================="
echo ""

# 演示2: 多数据集序列
echo "演示2: 多数据集序列 (TAIL)"
echo "命令: python demo_dataloader.py --multi --root $DATASET_ROOT"
python demo_dataloader.py --multi --root "$DATASET_ROOT"

echo ""
echo "=========================================="
echo "演示完成!"
echo ""
echo "提示:"
echo "1. 请确保数据集已下载并放置在正确的目录中"
echo "2. 如果遇到路径错误，请使用: ./run_demo.sh /your/dataset/path"
echo "3. 支持的数据集: aircraft, caltech101, dtd, eurosat, flowers, food101, mnist, oxford_pets, stanford_cars, sun397"