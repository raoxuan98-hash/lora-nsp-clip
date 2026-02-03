#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# %% [markdown]
# # CLIP Fine-tuning & Integrated Classifier (GZSL Evaluation Framework)
# 
# **Logic Update:**
# 1.  **Unified Label Space**: Combined ID and OOD classes into a global list.
# 2.  **Ensemble Logic**: 
#     - ID Classes: Weighted sum of Zero-shot and QDA probabilities.
#     - OOD Classes: Zero-shot probabilities scaled by (1-alpha).
# 3.  **Evaluation**: Mixed evaluation on ID + OOD data to observe the trade-off controlled by `alpha`.

# %%
import os
import torch
import random
import numpy as np
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
import json

# --- 假设这些是项目中的现有模块 ---
# 请确保这些文件在你的 Python 路径下
from utils_data import get_xtail_trainloader, get_transforms
from models.clip import get_clip_model
from classifier.gaussian_classifier import LowRankGaussianDA
from classifier.da_classifier_builder import LowRankQDAClassifierBuilder
from classifier.gaussian_statistics import GaussianStatistics

# %% [markdown]
# ## 1. 配置与随机种子

# %%
def fix_random_seed(seed=42):
    print(f"Setting fixed seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

SEED = 42
fix_random_seed(SEED)

# --- 数据集配置 ---
ID_DATASETS = ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
OOD_DATASETS = ["dtd", "eurosat", "mnist", "sun397"]

print(f"ID Datasets (Training): {ID_DATASETS}")
print(f"OOD Datasets (Evaluation): {OOD_DATASETS}")

# 参数配置
ROOT = "/home/raoxuan/projects/data/X-TAIL/"  # 请修改为实际路径
NUM_SHOTS = 16
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ITERATIONS = 0  # 设为0以直接使用预训练模型演示逻辑，若需微调请修改
LR = 1e-4
WEIGHT_DECAY = 3e-5

class Args:
    def __init__(self):
        self.dataset_sequence = ID_DATASETS + OOD_DATASETS
        self.root = ROOT
        self.num_shots = NUM_SHOTS
        self.batch_size = BATCH_SIZE
        self.seed = SEED
        self.device = DEVICE
        self.iterations = ITERATIONS
        self.lr = LR
        self.weight_decay = WEIGHT_DECAY
        self.lora_rank = 4
        self.lora_type = "lora_nsp"
        self.reference_dataset = "flickr8k" # 仅作占位，ITERATIONS=0时不使用
        self.fd_weight = 1.0
        self.cd_weight = 1.0
        self.nsp_eps = 0.1
        self.nsp_weight = 1.0
        self.weight_temp = 0.1
        self.weight_kind = "linear"
        self.weight_p = 2.0

args = Args()

# %% [markdown]
# ## 2. 模型初始化与辅助函数

# %%
# 初始化 CLIP 模型
print("Loading CLIP model...")
model, processor = get_clip_model(args, train_mode='lora')
model.to(DEVICE)
model.eval()

def encode_text(model, text, processor, device):
    text_inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    return model.get_text_features(**text_inputs)

def encode_image(model, img):
    return model.get_image_features(img)

def build_zeroshot_classifier(model, classnames, templates, processor, device):
    """构建全局零样本分类器权重"""
    zeroshot_weights = []
    with torch.no_grad():
        for classname in tqdm(classnames, desc="Building Zero-shot Weights"):
            classname = classname.replace('_', ' ')
            texts = [template(classname) for template in templates]
            class_embeddings = encode_text(model, texts, processor, device)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
    zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)
    return zeroshot_weights

# %% [markdown]
# ## 3. 关键步骤：构建统一标签空间 (Unified Label Space)

# %%
def get_all_classes(dataset_names, args):
    """获取数据集列表中的所有类别名称，并保持扁平化列表"""
    all_classes_flat = []
    
    for d_name in dataset_names:
        # 使用 get_xtail_trainloader 只为了获取类别名
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        all_classes_flat.extend(c_names)
        
    return all_classes_flat

print("\n=== Building Unified Label Space ===")
# 1. 获取 ID 类别
id_classes_raw = get_all_classes(ID_DATASETS, args)
# 2. 获取 OOD 类别
ood_classes_raw = get_all_classes(OOD_DATASETS, args)

# 3. 创建全局类别列表 (去重并排序，处理潜在的 Domain Shift 重名情况)
global_class_list = sorted(list(set(id_classes_raw + ood_classes_raw)))
global_class_to_idx = {name: i for i, name in enumerate(global_class_list)}

print(f"Total Unique Classes (Global): {len(global_class_list)}")
print(f"ID Classes Count (Raw): {len(id_classes_raw)}")
print(f"OOD Classes Count (Raw): {len(ood_classes_raw)}")

# 识别 ID 类别的全局索引 (用于 QDA 映射)
id_global_indices_set = set()
for name in id_classes_raw:
    if name in global_class_to_idx:
        id_global_indices_set.add(global_class_to_idx[name])

id_global_indices = list(id_global_indices_set)
print(f"Mapped ID Global Indices: {len(id_global_indices)}")

# %% [markdown]
# ## 4. 特征提取与全局标签重映射

# %%
@torch.no_grad()
def extract_features_global(model, dataset_names, args, transform, global_class_to_idx, device, use_train=False):
    """
    提取特征，并将本地标签 (0,1,2...) 转换为全局索引 (Global Index)
    """
    model.eval()
    all_feats = []
    all_global_labels = []
    
    desc = f"Extracting {'Train' if use_train else 'Test'} Features"
    for d_name in tqdm(dataset_names, desc=desc):
        if use_train:
            # 训练集：用于 fit QDA
            loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=256
            )
        else:
            # 测试集：用于评估
            _, loader, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=None, transform_test=transform,
                num_shots=args.num_shots, batch_size=256
            )
            
        # 建立映射: Local Index -> Class Name -> Global Index
        local_to_global_map = {i: global_class_to_idx[name] for i, name in enumerate(c_names)}
        
        for imgs, local_lbls in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            
            # 转换标签
            global_lbls = [local_to_global_map[l.item()] for l in local_lbls]
            all_global_labels.append(torch.tensor(global_lbls))
    
    if len(all_feats) == 0:
        return torch.tensor([]), torch.tensor([])
        
    return torch.cat(all_feats), torch.cat(all_global_labels)

# 获取 Transform
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 1. 提取 ID 训练数据 (用于训练 QDA)
print("\n[Data] Extracting ID Training Data (for QDA fit)...")
train_id_feats, train_id_labels = extract_features_global(
    model, ID_DATASETS, args, train_transform, global_class_to_idx, DEVICE, use_train=True
)

# 2. 提取 ID 测试数据
print("\n[Data] Extracting ID Test Data...")
test_id_feats, test_id_labels = extract_features_global(
    model, ID_DATASETS, args, test_transform, global_class_to_idx, DEVICE, use_train=False
)

# 3. 提取 OOD 测试数据
print("\n[Data] Extracting OOD Test Data...")
test_ood_feats, test_ood_labels = extract_features_global(
    model, OOD_DATASETS, args, test_transform, global_class_to_idx, DEVICE, use_train=False
)

# 4. 混合测试集 (Simulate Generalized Scenario)
mixed_test_feats = torch.cat([test_id_feats, test_ood_feats])
mixed_test_labels = torch.cat([test_id_labels, test_ood_labels])

# 创建掩码 (False=ID, True=OOD)
is_ood_mask = torch.cat([
    torch.zeros(len(test_id_labels), dtype=torch.bool),
    torch.ones(len(test_ood_labels), dtype=torch.bool)
])

print(f"\n[Data Summary]")
print(f"Mixed Test Set Size: {len(mixed_test_labels)}")
print(f" - ID samples: {len(test_id_labels)}")
print(f" - OOD samples: {len(test_ood_labels)}")

# %% [markdown]
# ## 5. 分类器构建函数 (修正版)

# %%
class RobustEnsembleClassifier:
    """
    GZSL 风格的集成分类器
    核心逻辑：在全局标签空间下，将 ID QDA 的预测结果稀疏地映射回去。
    """
    def __init__(self, model, processor, device, global_class_list):
        self.model = model
        self.processor = processor
        self.device = device
        self.global_class_list = global_class_list
        
        # Zero-shot 组件 (预计算所有全局类别的 weights)
        self.zeroshot_weights = self._build_zs_weights()
        
        # QDA 组件
        self.raw_qda = None
        self.qda_global_indices_map = None # 存储 QDA 局部索引 -> Global 索引的映射
        
    def _build_zs_weights(self):
        templates = [lambda x: f"a photo of a {x}."]
        return build_zeroshot_classifier(
            self.model, self.global_class_list, templates, self.processor, self.device
        )
        
    def fit_qda(self, features, labels):
        """
        在 ID 数据上训练 QDA
        features: (N, D)
        labels: (N,) Global Indices
        """
        print("\n[Classifier] Fitting Low-Rank QDA on ID data...")
        features = features.numpy() if isinstance(features, torch.Tensor) else features
        labels = labels.numpy() if isinstance(labels, torch.Tensor) else labels
        
        # 找出训练数据中出现的 unique labels (即 ID 类别)
        unique_classes = np.unique(labels)
        self.qda_global_indices_map = torch.tensor(unique_classes, device=self.device)
        
        stats_dict = {}
        for c in unique_classes:
            idx = (labels == c)
            data_c = features[idx]
            
            # 鲁棒性：样本过少则跳过
            if data_c.shape[0] < 2: 
                continue 
            
            mu = torch.tensor(np.mean(data_c, axis=0)).float()
            cov = torch.tensor(np.cov(data_c, rowvar=False)).float()
            stats_dict[int(c)] = GaussianStatistics(mu, cov)
            
        builder = LowRankQDAClassifierBuilder(
            qda_reg_alpha1=0.2, qda_reg_alpha2=2.0, qda_reg_alpha3=0.4, rank=64, device=self.device
        )
        
        # 构建 QDA (只包含 ID 类别)
        self.raw_qda = builder.build(stats_dict)
        print(f"[Classifier] QDA fitted on {len(stats_dict)} ID classes.")
        
    @torch.no_grad()
    def predict_proba(self, features, alpha=0.5):
        """
        features: [B, D]
        alpha: 混合系数 (0=Pure ZS, 1=Pure QDA mapping)
        """
        features = features.to(self.device)
        B = features.shape[0]
        Total_C = len(self.global_class_list)
        
        # 1. 计算 Zero-shot Probabilities (针对所有 Total_C)
        logit_scale = self.model.logit_scale.exp()
        zs_logits = logit_scale * (features @ self.zeroshot_weights) # [B, Total_C]
        zs_probs = F.softmax(zs_logits, dim=-1)
        
        # 2. 计算 QDA Probabilities (仅针对 ID 类别)
        # raw_qda 输出 [B, N_ID_Classes]
        qda_probs_local = self.raw_qda.predict_proba(features) 
        
        # 3. 映射到全局空间 (Expanded QDA Probabilities)
        # 初始化全 0 矩阵
        qda_probs_global = torch.zeros(B, Total_C, device=self.device)
        
        # 将 ID 类别的概率填入对应列
        # qda_global_indices_map 对应 qda_probs_local 的列顺序
        # index_copy_(dim, index, source)
        qda_probs_global.index_copy_(1, self.qda_global_indices_map, qda_probs_local)
        
        # 4. 混合概率
        # OOD 类别的 qda_probs_global 为 0，所以混合后概率降低 (1-alpha)
        ensemble_probs = (1 - alpha) * zs_probs + alpha * qda_probs_global
        
        return ensemble_probs

# 初始化并训练分类器
ensemble_model = RobustEnsembleClassifier(model, processor, DEVICE, global_class_list)
ensemble_model.fit_qda(train_id_feats, train_id_labels)

# %% [markdown]
# ## 6. 评估与可视化 (Alpha Trade-off Analysis)

# %%
def evaluate_and_analyze(classifier, features, labels, is_ood_mask, alphas, batch_size=128):
    """
    评估并打印结果，使用批处理以减少内存使用
    """
    results = {
        'alpha': [],
        'acc_overall': [],
        'acc_id': [],
        'acc_ood': []
    }
    
    features = features.to(DEVICE)
    labels = labels.numpy()
    is_ood_mask = is_ood_mask.numpy()
    
    print(f"\n[Evaluation] Starting Alpha Analysis on {len(labels)} mixed samples...")
    print(f"{'Alpha':<10} | {'Overall':<10} | {'ID Acc':<10} | {'OOD Acc':<10}")
    print("-" * 50)
    
    for alpha in alphas:
        all_preds = []
        # 分批处理以减少内存使用
        for start_idx in range(0, len(features), batch_size):
            end_idx = min(start_idx + batch_size, len(features))
            batch_feats = features[start_idx:end_idx]
            batch_probs = classifier.predict_proba(batch_feats, alpha=alpha)
            batch_preds = torch.argmax(batch_probs, dim=1).cpu().numpy()
            all_preds.extend(batch_preds)
        
        # 整体准确率
        acc_all = accuracy_score(labels, all_preds)
        
        # ID 准确率 (Mask: False)
        id_mask = ~is_ood_mask
        acc_id = accuracy_score(labels[id_mask], np.array(all_preds)[id_mask])
        
        # OOD 准确率 (Mask: True)
        acc_ood = accuracy_score(labels[is_ood_mask], np.array(all_preds)[is_ood_mask])
        
        results['alpha'].append(alpha)
        results['acc_overall'].append(acc_all)
        results['acc_id'].append(acc_id)
        results['acc_ood'].append(acc_ood)
        
        print(f"{alpha:<10.2f} | {acc_all:<10.4f} | {acc_id:<10.4f} | {acc_ood:<10.4f}")
        
    return results

# 执行评估
alphas = np.linspace(0.0, 1.0, 11) # 0.0, 0.1, ..., 1.0
eval_results = evaluate_and_analyze(
    ensemble_model, mixed_test_feats, mixed_test_labels, is_ood_mask, alphas
)

# %% [markdown]
# ## 7. 结果绘图

# %%
plt.figure(figsize=(10, 6))

# 绘制曲线
plt.plot(eval_results['alpha'], eval_results['acc_id'], 'g-o', label='ID Accuracy', linewidth=2)
plt.plot(eval_results['alpha'], eval_results['acc_ood'], 'r-s', label='OOD Accuracy', linewidth=2)
plt.plot(eval_results['alpha'], eval_results['acc_overall'], 'b--', label='Overall Accuracy', alpha=0.6)

# 计算 Harmonic Mean (H-score) 寻找最佳平衡点
h_scores = []
for i_acc, o_acc in zip(eval_results['acc_id'], eval_results['acc_ood']):
    if i_acc + o_acc > 0:
        h_scores.append(2 * i_acc * o_acc / (i_acc + o_acc))
    else:
        h_scores.append(0)

plt.plot(eval_results['alpha'], h_scores, 'm-*', label='H-Score (Harmonic Mean)', linewidth=2)

# 计算最佳H-score位置
best_h_idx = np.argmax(h_scores)
best_alpha = eval_results['alpha'][best_h_idx]
best_h_score = h_scores[best_h_idx]

plt.scatter(best_alpha, best_h_score, color='black', zorder=5, label=f'Best H-Score: {best_h_score:.4f} (α={best_alpha:.1f})')

plt.title(f'ID vs. OOD Accuracy Trade-off\nBest H-Score at α={best_alpha:.1f}: {best_h_score:.4f}')
plt.xlabel('Alpha (QDA Weight)')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)
plt.xticks(alphas)
plt.show()

# 保存结果到文件
results_to_save = {
    'alpha': eval_results['alpha'],
    'acc_overall': eval_results['acc_overall'],
    'acc_id': eval_results['acc_id'],
    'acc_ood': eval_results['acc_ood'],
    'h_score': h_scores,
    'best_alpha': float(best_alpha),
    'best_h_score': float(best_h_score),
    'id_classes_count': len(id_global_indices),
    'ood_classes_count': len(global_class_list) - len(id_global_indices),
    'mixed_test_size': len(mixed_test_labels),
    'id_test_size': len(test_id_labels),
    'ood_test_size': len(test_ood_labels)
}

with open('robust_ensemble_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_to_save, f, ensure_ascii=False, indent=4)

print("\n结果已保存到 'robust_ensemble_results.json'")
