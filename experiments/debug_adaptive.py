"""
调试自适应分类器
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


def debug_adaptive():
    """调试自适应分类器"""
    
    print("=" * 70)
    print("调试自适应分类器")
    print("=" * 70)
    
    # 加载检查点
    cache_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_stats_cache.pkl'
    model_path = './outputs/mode1_aircraft_mnist/mode1/checkpoints/task0_model.pth'
    
    with open(cache_path, 'rb') as f:
        cache_data = pickle.load(f)
    
    print("\n[1] StatsCache分析:")
    print(f"  类别统计量数: {len(cache_data['class_stats'])}")
    for dataset_name, class_ids in cache_data['dataset_to_classes'].items():
        print(f"    {dataset_name}: {len(class_ids)} classes, IDs: {min(class_ids)}-{max(class_ids)}")
    
    # 加载数据
    print("\n[2] 加载Flowers数据...")
    data_root = "/home/raoxuan/projects/data/X-TAIL/"
    data_manager = DataLoaderManager(root=data_root, batch_size=32, num_workers=4, num_shots=16)
    
    train_transform, test_transform = get_transforms("flowers")
    _, _, test_loader, class_names = data_manager.get_train_loaders(
        dataset_name="flowers",
        transform_train=train_transform,
        transform_test=test_transform,
    )
    print(f"  Flowers类别数: {len(class_names)}")
    print(f"  测试样本数: {len(test_loader.dataset) if hasattr(test_loader, 'dataset') else 'unknown'}")
    
    # 加载模型
    print("\n[3] 加载模型和分类器...")
    config = ExperimentConfig(name="debug", output_dir="./outputs/debug", device="cuda")
    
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
    
    # OOD类别
    flowers_names = class_names
    
    print("\n[4] 构建Zero-shot分类器...")
    aircraft_zs = inference_pipeline._build_zeroshot_classifier(model, aircraft_names)
    mnist_zs = inference_pipeline._build_zeroshot_classifier(model, mnist_names)
    flowers_zs = inference_pipeline._build_zeroshot_classifier(model, flowers_names)
    
    print(f"  Aircraft ZS: {aircraft_zs.shape}")
    print(f"  MNIST ZS: {mnist_zs.shape}")
    print(f"  Flowers ZS: {flowers_zs.shape}")
    
    # 拼接
    id_zs = torch.cat([aircraft_zs, mnist_zs], dim=1)
    full_zs = torch.cat([aircraft_zs, mnist_zs, flowers_zs], dim=1)
    print(f"  ID ZS (combined): {id_zs.shape}")
    print(f"  Full ZS (ID+OOD): {full_zs.shape}")
    
    # 测试一批数据
    print("\n[5] 测试分类...")
    images, labels = next(iter(test_loader))
    images = images.to(config.device)
    labels = labels.to(config.device)
    
    with torch.no_grad():
        features = model.get_image_features(images)
        features = features / features.norm(dim=-1, keepdim=True)
        
        # Zero-shot预测（全类别）
        logits_zs = torch.matmul(features, full_zs)
        preds_zs = logits_zs.argmax(dim=1)
        
        print(f"  特征shape: {features.shape}")
        print(f"  全类别Zero-shot logits: {logits_zs.shape}")
        print(f"  预测类别: {preds_zs.cpu().numpy()}")
        print(f"  预测值范围: {preds_zs.min().item()} - {preds_zs.max().item()}")
        print(f"  ID类别范围: 0-109")
        print(f"  Flowers类别范围: 110-211")
        
        # 统计预测分布
        id_predictions = (preds_zs < 110).sum().item()
        ood_predictions = (preds_zs >= 110).sum().item()
        print(f"\n  预测分布:")
        print(f"    分到ID类别: {id_predictions}/{len(preds_zs)} ({id_predictions/len(preds_zs)*100:.1f}%)")
        print(f"    分到OOD类别: {ood_predictions}/{len(preds_zs)} ({ood_predictions/len(preds_zs)*100:.1f}%)")
        
        # 只看Flowers类别（110-211）的预测准确率
        flowers_mask = (preds_zs >= 110) & (preds_zs < 212)
        if flowers_mask.any():
            flowers_preds = preds_zs[flowers_mask] - 110  # 偏移到0-101
            flowers_labels = labels[flowers_mask]
            accuracy_flowers_only = (flowers_preds == flowers_labels).float().mean()
            print(f"\n  仅在Flowers类别中评估:")
            print(f"    样本数: {flowers_mask.sum().item()}")
            print(f"    准确率: {accuracy_flowers_only.item():.2%}")
        
        # 测试真实的Ensemble Classifier
        print("\n[6] 测试真实的Ensemble Classifier...")
        
        # 构建Stats和LR-RGDA
        from classifier.gaussian_statistics import GaussianStatistics
        from classifier.gaussian_classifier import LowRankGaussianDA
        
        stats_dict = {}
        for key, stat in cache_data['class_stats'].items():
            class_id = stat["global_class_id"]
            stats_dict[class_id] = GaussianStatistics(
                mean=torch.from_numpy(stat["mean"]).float(),
                cov=torch.from_numpy(stat["cov"]).float(),
                reg=1e-4
            )
        
        lr_rgda = LowRankGaussianDA(
            stats_dict=stats_dict,
            rank=10,
            device=config.device
        )
        
        # LR-RGDA输出（仅ID类别）
        with torch.no_grad():
            lr_logits_id = lr_rgda(features)
        
        print(f"  LR-RGDA logits shape: {lr_logits_id.shape}")
        print(f"  LR-RGDA ID预测: {lr_logits_id.argmax(dim=1).cpu().numpy()[:10]}...")
        
        # 扩展到全类别
        lr_logits_full = torch.zeros(32, 212, device=config.device)
        lr_logits_full[:, :110] = lr_logits_id
        
        # 集成: Zero-shot + alpha * LR-RGDA
        alpha = 0.5
        logits_ensemble = logits_zs + alpha * lr_logits_full
        preds_ensemble = logits_ensemble.argmax(dim=1)
        
        print(f"\n  Ensemble logits shape: {logits_ensemble.shape}")
        print(f"  Ensemble预测: {preds_ensemble.cpu().numpy()[:10]}...")
        
        id_pred_ensemble = (preds_ensemble < 110).sum().item()
        ood_pred_ensemble = (preds_ensemble >= 110).sum().item()
        print(f"\n  Ensemble预测分布:")
        print(f"    分到ID类别: {id_pred_ensemble}/{len(preds_ensemble)} ({id_pred_ensemble/len(preds_ensemble)*100:.1f}%)")
        print(f"    分到OOD类别: {ood_pred_ensemble}/{len(preds_ensemble)} ({ood_pred_ensemble/len(preds_ensemble)*100:.1f}%)")
        
        # 比较logits
        print(f"\n  Logits统计:")
        print(f"    Zero-shot ID类别平均: {logits_zs[:, :110].mean().item():.4f}")
        print(f"    Zero-shot OOD类别平均: {logits_zs[:, 110:].mean().item():.4f}")
        print(f"    LR-RGDA ID类别平均: {lr_logits_id.mean().item():.4f}")
        print(f"    LR-RGDA ID类别最大: {lr_logits_id.max().item():.4f}")
        print(f"    Ensemble ID类别平均: {logits_ensemble[:, :110].mean().item():.4f}")
        print(f"    Ensemble OOD类别平均: {logits_ensemble[:, 110:].mean().item():.4f}")
        
        # 测试OOD检测器
        print("\n[7] 测试OOD检测器...")
        threshold = 0.5
        max_logits = lr_logits_id.max(dim=1)[0]
        is_id = max_logits > threshold
        
        print(f"  LR-RGDA最大logits: {max_logits.cpu().numpy()[:10]}...")
        print(f"  阈值: {threshold}")
        print(f"  判定为ID: {is_id.sum().item()}/{len(is_id)} ({is_id.sum().item()/len(is_id)*100:.1f}%)")
        print(f"  判定为OOD: {(~is_id).sum().item()}/{len(is_id)} ({(~is_id).sum().item()/len(is_id)*100:.1f}%)")
        
        # 测试Adaptive Classifier
        print("\n[8] 测试Adaptive Classifier...")
        with torch.no_grad():
            # ID样本用Ensemble，OOD样本用Zero-shot
            output_adaptive = torch.zeros(32, 212, device=config.device)
            
            if is_id.any():
                output_adaptive[is_id] = logits_ensemble[is_id]
            
            if (~is_id).any():
                output_adaptive[~is_id] = logits_zs[~is_id]
            
            preds_adaptive = output_adaptive.argmax(dim=1)
        
        id_pred_adaptive = (preds_adaptive < 110).sum().item()
        ood_pred_adaptive = (preds_adaptive >= 110).sum().item()
        print(f"  Adaptive预测分布:")
        print(f"    分到ID类别: {id_pred_adaptive}/{len(preds_adaptive)} ({id_pred_adaptive/len(preds_adaptive)*100:.1f}%)")
        print(f"    分到OOD类别: {ood_pred_adaptive}/{len(preds_adaptive)} ({ood_pred_adaptive/len(preds_adaptive)*100:.1f}%)")
        
        # 检查类别偏移问题
        print("\n[9] 检查类别偏移...")
        print(f"  Flowers真实标签: {labels.cpu().numpy()[:10]}...")
        print(f"  Flowers预测标签: {preds_adaptive.cpu().numpy()[:10]}...")
        print(f"  期望: Flowers标签应该偏移110，即{labels[:10].cpu().numpy() + 110}")
        
        # 正确评估（考虑偏移）
        flowers_offset = 110
        correct_offset = (preds_adaptive == labels + flowers_offset).float().mean()
        correct_no_offset = (preds_adaptive == labels).float().mean()
        print(f"\n  准确率（考虑偏移）: {correct_offset.item():.2%}")
        print(f"  准确率（无偏移）: {correct_no_offset.item():.2%}")


if __name__ == "__main__":
    try:
        debug_adaptive()
    except Exception as e:
        print(f"\n❌ 调试失败: {e}")
        import traceback
        traceback.print_exc()
