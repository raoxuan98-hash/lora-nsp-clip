"""
详细调试Adaptive Classifier
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
import numpy as np

from configs import ExperimentConfig
from data import DataLoaderManager, get_transforms
from pipelines import TrainingPipeline, InferencePipeline
from classifier.gaussian_statistics import GaussianStatistics
from classifier.gaussian_classifier import LowRankGaussianDA

# 配置
config = ExperimentConfig(name="debug", output_dir="./outputs/debug", device="cuda")

# 加载模型
cache_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_stats_cache.pkl'
model_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_model.pth'

with open(cache_path, 'rb') as f:
    cache_data = pickle.load(f)

training_pipeline = TrainingPipeline(config.training)
training_pipeline._initialize_models()
model = training_pipeline._model
processor = training_pipeline._processor
model_dict = torch.load(model_path)
model.load_state_dict(model_dict)
model.eval()

# 构建分类器
inference_pipeline = InferencePipeline(config.inference)
inference_pipeline._model = model
inference_pipeline._processor = processor

# ID类别
aircraft_names = [f"aircraft_{i}" for i in range(100)]
mnist_names = [f"mnist_{i}" for i in range(10)]
aircraft_zs = inference_pipeline._build_zeroshot_classifier(model, aircraft_names)
mnist_zs = inference_pipeline._build_zeroshot_classifier(model, mnist_names)

# OOD类别
from data import DataLoaderManager, get_transforms
data_manager = DataLoaderManager(root="/home/raoxuan/projects/data/X-TAIL/", batch_size=32, num_workers=4, num_shots=16)
train_transform, test_transform = get_transforms("flowers")
_, _, test_loader, flowers_names = data_manager.get_train_loaders("flowers", train_transform, test_transform)
flowers_zs = inference_pipeline._build_zeroshot_classifier(model, flowers_names)

# 拼接
id_zs = torch.cat([aircraft_zs, mnist_zs], dim=1)
full_zs = torch.cat([aircraft_zs, mnist_zs, flowers_zs], dim=1)

# LR-RGDA
stats_dict = {}
for key, stat in cache_data['class_stats'].items():
    class_id = stat["global_class_id"]
    stats_dict[class_id] = GaussianStatistics(
        mean=torch.from_numpy(stat["mean"]).float(),
        cov=torch.from_numpy(stat["cov"]).float(),
        reg=1e-4
    )

lr_rgda = LowRankGaussianDA(stats_dict=stats_dict, rank=10, device=config.device)

# 获取一批Flowers数据
images, labels = next(iter(test_loader))
images = images.to(config.device)
labels = labels.to(config.device)

with torch.no_grad():
    features = model.get_image_features(images)
    features = features / features.norm(dim=-1, keepdim=True)
    
    # Zero-shot logits (全类别)
    zs_logits = torch.matmul(features, full_zs)
    
    # LR-RGDA logits (仅ID)
    lr_logits_id = lr_rgda(features)
    lr_logits_full = torch.zeros(32, 212, device=config.device)
    lr_logits_full[:, :110] = lr_logits_id
    
    # Ensemble
    alpha = 0.5
    ensemble_logits = zs_logits + alpha * lr_logits_full
    
    # OOD检测
    threshold = 0.5
    max_logits = lr_logits_id.max(dim=1)[0]
    is_id = max_logits > threshold
    
    # Adaptive Classifier
    output_adaptive = torch.zeros(32, 212, device=config.device)
    if is_id.any():
        output_adaptive[is_id] = ensemble_logits[is_id]
    if (~is_id).any():
        output_adaptive[~is_id] = zs_logits[~is_id]  # 对OOD样本只用Zero-shot
    
    preds = output_adaptive.argmax(dim=1)

print("Flowers样本评估:")
print(f"  真实标签: {labels.cpu().numpy()}")
print(f"  偏移后期望: {labels.cpu().numpy() + 110}")
print(f"  Adaptive预测: {preds.cpu().numpy()}")
print(f"  预测范围: {preds.min().item()} - {preds.max().item()}")

# 检查匹配
correct = (preds == labels + 110).float().mean()
print(f"\n  准确率（偏移后）: {correct.item():.2%}")

# 检查Zero-shot单独的预测
zs_preds = zs_logits.argmax(dim=1)
print(f"\n  Zero-shot单独预测: {zs_preds.cpu().numpy()}")
print(f"  Zero-shot准确率: {(zs_preds == labels + 110).float().mean().item():.2%}")

# 检查预测分布
id_preds = (preds < 110).sum().item()
ood_preds = (preds >= 110).sum().item()
print(f"\n  Adaptive预测分布:")
print(f"    ID类别(0-109): {id_preds}")
print(f"    OOD类别(110-211): {ood_preds}")
