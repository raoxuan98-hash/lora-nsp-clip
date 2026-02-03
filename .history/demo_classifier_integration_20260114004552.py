# %% [markdown]
# # CLIP Fine-tuning & Integrated Classifier (GZSL Evaluation)
# 
# **Logic Update:**
# 1.  **Unified Label Space**: Combined ID and OOD classes into a global list.
# 2.  **Ensemble Logic**: 
#     - ID Classes: Weighted sum of Zero-shot and QDA logits.
#     - OOD Classes: Zero-shot logits only (QDA contribution is masked/negative infinity).
# 3.  **Evaluation**: Mixed evaluation on ID + OOD data to observe the trade-off controlled by `alpha`.

# %%
import os
import torch
import random
import numpy as np
from tqdm import tqdm
import sys
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import json

# 导入自定义模块 (假设这些模块在他的环境中可用)
from utils_data import get_xtail_trainloader, get_transforms
from models.clip import get_clip_model
from models.utils import feature_distillation_loss, EMASmooth, cross_modal_distillation_loss

# 导入分类器模块
from classifier.gaussian_statistics import GaussianStatistics
from classifier.da_classifier_builder import LowRankQDAClassifierBuilder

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
ROOT = "/home/raoxuan/projects/data/X-TAIL/" 
NUM_SHOTS = 16
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ITERATIONS = 0 # 设为0以直接使用预训练模型进行快速演示，若需微调请修改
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
        self.reference_dataset = "flickr8k"
        self.fd_weight = 1.0
        self.cd_weight = 1.0

args = Args()

# %% [markdown]
# ## 2. 模型初始化与辅助函数

# %%
# 初始化 CLIP 模型
model, processor = get_clip_model(args, train_mode='lora')
model.to(DEVICE)
model_pretrain, _ = get_clip_model(args, train_mode="frozen")
model_pretrain.to(DEVICE)

def encode_text(model, text, processor, device):
    text_inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    return model.get_text_features(**text_inputs)

def encode_image(model, img):
    return model.get_image_features(img)

def build_zeroshot_classifier(model, classnames, templates, processor, device):
    zeroshot_weights = []
    with torch.no_grad():
        for classname in classnames:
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
# ## 3. 微调 (简化版)

# %%
# 这里省略了复杂的联合微调代码，如果 iterations > 0 会执行，否则跳过
if args.iterations > 0:
    print("Executing Fine-tuning logic (Simulated)...")
    # ... (原有微调代码保持不变，此处为保持简洁省略) ...
else:
    print("Using Pre-trained Model (Zero-shot Baseline).")

# %% [markdown]
# ## 4. 关键：构建统一标签空间 (Unified Label Space)

# %%
def get_all_classes(dataset_names, args):
    """获取数据集列表中的所有类别名称，并保持顺序"""
    all_classes = []
    dataset_class_map = {} # {dataset_name: [class_list]}
    
    for d_name in dataset_names:
        # 使用 get_xtail_trainloader 获取类别名
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        dataset_class_map[d_name] = c_names
        all_classes.extend(c_names)
        
    return all_classes, dataset_class_map

print("Building Unified Label Space...")
# 1. 获取 ID 类别
id_classes_flat, id_dataset_map = get_all_classes(ID_DATASETS, args)
# 2. 获取 OOD 类别
ood_classes_flat, ood_dataset_map = get_all_classes(OOD_DATASETS, args)

# 3. 创建全局类别列表和映射
# 注意：如果有重名类别（Domain Shift），set()会合并它们。
# 如果是Pure OOD，它们是互斥的。为了通用性，我们这里假设可能重叠并去重。
global_class_list = sorted(list(set(id_classes_flat + ood_classes_flat)))
global_class_to_idx = {name: i for i, name in enumerate(global_class_list)}

print(f"Total Unique Classes: {len(global_class_list)}")
print(f"ID Classes Count (Raw): {len(id_classes_flat)}")
print(f"OOD Classes Count (Raw): {len(ood_classes_flat)}")

# 识别哪些全局索引属于 ID，哪些属于 OOD
id_global_indices = set()
for name in id_classes_flat:
    id_global_indices.add(global_class_to_idx[name])

ood_global_indices = set()
for name in ood_classes_flat:
    ood_global_indices.add(global_class_to_idx[name])

# 转换为 tensor 以便索引
id_indices_tensor = torch.tensor(list(id_global_indices), device=DEVICE)
print(f"ID Global Indices size: {len(id_indices_tensor)}")

# %% [markdown]
# ## 5. 特征提取与全局标签重映射

# %%
@torch.no_grad()
def extract_features_global(model, dataset_names, args, transform, global_class_to_idx, device, use_train=False):
    """
    提取特征，并将标签转换为全局索引 (Global Index)
    """
    model.eval()
    all_feats = []
    all_global_labels = []
    
    for d_name in tqdm(dataset_names, desc=f"Extracting {'Train' if use_train else 'Test'} Features"):
        if use_train:
            loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=256
            )
        else:
            _, loader, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=None, transform_test=transform,
                num_shots=args.num_shots, batch_size=256
            )
            
        # 本地类别索引 -> 类别名 -> 全局类别索引
        local_to_global_map = {i: global_class_to_idx[name] for i, name in enumerate(c_names)}
        
        for imgs, local_lbls in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            
            # 转换标签
            global_lbls = [local_to_global_map[l.item()] for l in local_lbls]
            all_global_labels.append(torch.tensor(global_lbls))
            
    return torch.cat(all_feats), torch.cat(all_global_labels)

# 获取 Transform
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 1. 提取 ID 训练数据 (用于训练 QDA)
print("\nExtracting ID Training Data (for QDA)...")
train_id_feats, train_id_labels = extract_features_global(
    model, ID_DATASETS, args, train_transform, global_class_to_idx, DEVICE, use_train=True
)

# 2. 提取 ID 测试数据 (用于评估)
print("\nExtracting ID Test Data...")
test_id_feats, test_id_labels = extract_features_global(
    model, ID_DATASETS, args, test_transform, global_class_to_idx, DEVICE, use_train=False
)

# 3. 提取 OOD 测试数据 (用于评估)
print("\nExtracting OOD Test Data...")
test_ood_feats, test_ood_labels = extract_features_global(
    model, OOD_DATASETS, args, test_transform, global_class_to_idx, DEVICE, use_train=False
)

# 4. 混合测试数据 (ID + OOD)
mixed_test_feats = torch.cat([test_id_feats, test_ood_feats])
mixed_test_labels = torch.cat([test_id_labels, test_ood_labels])
# 创建掩码标识来源 (0 for ID, 1 for OOD)
is_ood_mask = torch.cat([
    torch.zeros(len(test_id_labels), dtype=torch.bool),
    torch.ones(len(test_ood_labels), dtype=torch.bool)
])

print(f"\nMixed Test Set Size: {len(mixed_test_labels)}")
print(f" - ID samples: {len(test_id_labels)}")
print(f" - OOD samples: {len(test_ood_labels)}")

# %% [markdown]
# ## 6. 改进后的分类器构建

# %%
class RobustEnsembleClassifier:
    """
    GZSL 风格的集成分类器
    """
    def __init__(self, model, processor, device, global_class_list):
        self.model = model
        self.processor = processor
        self.device = device
        self.global_class_list = global_class_list
        
        # QDA 组件
        self.qda_classifier = None
        self.qda_class_indices = None # 记录 QDA 训练时用到的 Global Indices
        
        # Zero-shot 组件 (预计算所有全局类别的 text embedding)
        self.zeroshot_weights = self._build_zs_weights()
        
    def _build_zs_weights(self):
        print("Building Zero-shot weights for ALL classes...")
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
        print("Fitting QDA on ID data...")
        features = features.numpy() if isinstance(features, torch.Tensor) else features
        labels = labels.numpy() if isinstance(labels, torch.Tensor) else labels
        
        # 找出训练数据中出现的 unique labels (即 ID 类别)
        unique_classes = np.unique(labels)
        self.qda_class_indices = torch.tensor(unique_classes, device=self.device)
        
        stats_dict = {}
        for c in unique_classes:
            idx = (labels == c)
            data_c = features[idx]
            if data_c.shape[0] < 2: continue # 样本过少跳过
            
            mu = torch.tensor(np.mean(data_c, axis=0)).float()
            cov = torch.tensor(np.cov(data_c, rowvar=False)).float()
            stats_dict[int(c)] = GaussianStatistics(mu, cov) # Key 是 Global Index
            
        builder = LowRankQDAClassifierBuilder(
            qda_reg_alpha1=0.2, qda_reg_alpha2=2.0, qda_reg_alpha3=0.4, rank=64, device=self.device
        )
        
        # 内部的 predict_proba 返回的是关于 stats_dict.keys() 顺序的概率
        # 我们需要 wrap 一下，让它返回关于 unique_classes 顺序的概率
        self.raw_qda = builder.build(stats_dict)
        
        # 建立本地 QDA 输出索引到 Global 索引的映射
        # raw_qda 输出维度是 [B, len(unique_classes)]
        # 第 i 列对应 Global Index = unique_classes[i]
        
    @torch.no_grad()
    def predict(self, features, alpha=0.5):
        """
        混合预测
        features: [B, D]
        alpha: 0~1, 1 means full QDA dependence
        """
        features = features.to(self.device)
        B = features.shape[0]
        Total_C = len(self.global_class_list)
        
        # 1. 计算 Zero-shot Logits (针对所有 Total_C)
        logit_scale = self.model.logit_scale.exp()
        zs_logits = logit_scale * (features @ self.zeroshot_weights) # [B, Total_C]
        zs_probs = F.softmax(zs_logits, dim=-1)
        
        # 2. 计算 QDA Logits (仅针对 ID 类别)
        # raw_qda.predict_proba 返回的是 [B, N_ID]
        qda_probs_local = self.raw_qda.predict_proba(features) 
        
        # 3. 构建 Expanded QDA Probabilities/Logits
        # 我们在一个全零矩阵中，只填充 ID 对应的列
        qda_probs_global = torch.zeros(B, Total_C, device=self.device)
        
        # 填充 ID 列
        # self.qda_class_indices 存储了 ID 类别的全局索引，顺序对应 qda_probs_local 的列
        qda_probs_global.index_copy_(1, self.qda_class_indices, qda_probs_local)
        
        # 4. 混合
        # 策略：直接在概率空间混合，或者 Logit 空间混合
        # 既然 QDA 对 OOD 类别的概率是 0，那么 (1-a)*ZS + a*0 = (1-a)*ZS
        # 这意味着 Alpha 越大，OOD 类别的总概率值就被压得越低
        
        # 为了更明显的对比，我们在 Logit 空间操作会更符合直觉 (Softmax 之前的融合)
        # 但 QDA 输出的是概率，我们需要转回 Logit，或者直接混合概率
        # 这里采用混合概率 (Ensemble of Probabilities)，通常更稳定
        
        ensemble_probs = (1 - alpha) * zs_probs + alpha * qda_probs_global
        
        return ensemble_probs

# 初始化并训练
ensemble_model = RobustEnsembleClassifier(model, processor, DEVICE, global_class_list)
ensemble_model.fit_qda(train_id_feats, train_id_labels)

# %% [markdown]
# ## 7. 评估与可视化 (Trade-off Analysis)

# %%
def evaluate_mixed(classifier, features, labels, is_ood_mask, alphas):
    """
    评估混合数据集，并分解出 ID 和 OOD 的准确率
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
    
    print(f"\nEvaluating Alpha Sequence on {len(labels)} samples...")
    
    for alpha in alphas:
        probs = classifier.predict(features, alpha=alpha)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        
        # 整体准确率
        acc_all = accuracy_score(labels, preds)
        
        # ID 准确率 (Mask: not OOD)
        id_mask = ~is_ood_mask
        acc_id = accuracy_score(labels[id_mask], preds[id_mask])
        
        # OOD 准确率 (Mask: OOD)
        acc_ood = accuracy_score(labels[is_ood_mask], preds[is_ood_mask])
        
        results['alpha'].append(alpha)
        results['acc_overall'].append(acc_all)
        results['acc_id'].append(acc_id)
        results['acc_ood'].append(acc_ood)
        
        print(f"Alpha {alpha:.2f} | Overall: {acc_all:.4f} | ID: {acc_id:.4f} | OOD: {acc_ood:.4f}")
        
    return results

# 执行评估
alphas = np.linspace(0.0, 1.0, 21) # 0.0, 0.05, ..., 1.0
eval_results = evaluate_mixed(
    ensemble_model, mixed_test_feats, mixed_test_labels, is_ood_mask, alphas
)

# %% [markdown]
# ## 8. 结果绘图

# %%
plt.figure(figsize=(10, 6))

plt.plot(eval_results['alpha'], eval_results['acc_id'], 'g-o', label='ID Accuracy (In-Distribution)', linewidth=2)
plt.plot(eval_results['alpha'], eval_results['acc_ood'], 'r-s', label='OOD Accuracy (Out-of-Distribution)', linewidth=2)
plt.plot(eval_results['alpha'], eval_results['acc_overall'], 'b--', label='Overall Accuracy', alpha=0.6)

plt.title("Impact of QDA Ensemble Weight (Alpha) on ID vs OOD Performance", fontsize=14)
plt.xlabel("Alpha (Weight of QDA Classifier)", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)

# 添加标注：显示最佳平衡点 (Harmonic Mean 最大的点)
# Harmonic Mean (H-score) 常用于 GZSL 评估
h_scores = []
for i_acc, o_acc in zip(eval_results['acc_id'], eval_results['acc_ood']):
    if i_acc + o_acc > 0:
        h_scores.append(2 * i_acc * o_acc / (i_acc + o_acc))
    else:
        h_scores.append(0)

best_idx = np.argmax(h_scores)
best_alpha = eval_results['alpha'][best_idx]
best_h = h_scores[best_idx]

plt.axvline(best_alpha, color='orange', linestyle=':', label=f'Best H-Score Alpha ({best_alpha:.2f})')
plt.legend()

plt.tight_layout()
plt.show()

print(f"\nBest Balance found at Alpha = {best_alpha:.2f}")
print(f"ID Acc: {eval_results['acc_id'][best_idx]:.4f}")
print(f"OOD Acc: {eval_results['acc_ood'][best_idx]:.4f}")
print(f"H-Score: {best_h:.4f}")

# %%