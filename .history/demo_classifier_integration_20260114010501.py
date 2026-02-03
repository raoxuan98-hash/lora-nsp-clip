# %% [markdown]
# # CLIP Fine-tuning & Classifier Integration Framework (Fixed)
# 
# 1. **Fine-tuning**: Fine-tune CLIP's visual encoder on ID datasets.
# 2. **Feature Extraction**: Extract and cache features and labels from ID datasets.
# 3. **Classifier Building**: Build a low_rank_QDA classifier using predefined hyperparameters.
# 4. **Visualization**: Visualize probability distributions of zero-shot and QDA classifiers on ID datasets.
# 5. **Integration**: Design an ensemble classifier that interpolates between low_rank_QDA and zero-shot classifiers.

# %%
import os
import torch
import random
import numpy as np
from tqdm import tqdm
import sys
from pathlib import Path
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, ConcatDataset
import matplotlib.pyplot as plt
import json

# 导入自定义模块 (假设这些文件在您的工作目录中)
from utils_data import get_xtail_trainloader, get_transforms
from models.clip import get_clip_model
from models.utils import feature_distillation_loss, EMASmooth, cross_modal_distillation_loss

# 导入分类器模块
from classifier.gaussian_classifier import LinearLDAClassifier, LowRankGaussianDA
from classifier.da_classifier_builder import LDAClassifierBuilder, RegularQDAClassifierBuilder, LowRankQDAClassifierBuilder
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
MAX_NUM_PER_TEST_DATASET = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ITERATIONS = 0 # 设为 0 以跳过微调直接测试，设为 500+ 进行微调
LR = 1e-4
WEIGHT_DECAY = 3e-5

class Args:
    def __init__(self):
        self.dataset_sequence = ID_DATASETS + OOD_DATASETS
        self.root = ROOT
        self.num_shots = NUM_SHOTS
        self.batch_size = BATCH_SIZE
        self.max_num_per_test_dataset = MAX_NUM_PER_TEST_DATASET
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
# 初始化 CLIP 模型 (LoRA模式)
model, processor = get_clip_model(args, train_mode='lora')
model.to(DEVICE)

# 初始化预训练模型 (Frozen，用于零样本分类)
model_pretrain, _ = get_clip_model(args, train_mode="frozen")
model_pretrain.to(DEVICE)

print(f"Model loaded on {DEVICE}")

def encode_text(model, text, processor, device):
    text_inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    return model.get_text_features(**text_inputs)

def encode_image(model, img):
    return model.get_image_features(img)

def build_zeroshot_classifier(model, classnames, templates, processor, device):
    """构建零样本分类器权重"""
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

def get_optimizer(params, lr, weight_decay, iterations):
    optimizer = optim.AdamW(params, lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/3)
    return optimizer, scheduler

# %% [markdown]
# ## 3. 联合微调函数 (保持不变，略去参考数据集部分以简化)

# %%
def train_joint_model(model, model_pretrain, id_datasets_list, args, processor):
    print(f"\n=== Starting Joint Fine-tuning on {len(id_datasets_list)} datasets ===")
    
    train_loaders = []
    dataset_class_names = []
    train_transform, _ = get_transforms(id_datasets_list[0])
    
    for d_name in id_datasets_list:
        tr_loader, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=train_transform, transform_test=None,
            num_shots=args.num_shots, batch_size=args.batch_size
        )
        train_loaders.append(tr_loader)
        dataset_class_names.append(c_names)
    
    train_iters = [iter(l) for l in train_loaders]
    
    # Pre-compute classifiers
    templates = [lambda x: f"a photo of a {x}."]
    dataset_classifiers = []
    for c_names in dataset_class_names:
        w = build_zeroshot_classifier(model, c_names, templates, processor, args.device)
        dataset_classifiers.append(w)

    optimizer, scheduler = get_optimizer(model.vision_model.get_params(), args.lr, args.weight_decay, args.iterations)
    logit_scale = model.logit_scale.detach()
    ema_loss = EMASmooth(0.95)

    model.train()
    for i in range(args.iterations):
        ds_idx = np.random.randint(len(id_datasets_list))
        try:
            images, labels = next(train_iters[ds_idx])
        except StopIteration:
            train_iters[ds_idx] = iter(train_loaders[ds_idx])
            images, labels = next(train_iters[ds_idx])
            
        images = images.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        
        current_classifier = dataset_classifiers[ds_idx]
        img_feats = encode_image(model, images)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        
        logits = logit_scale.exp() * (img_feats @ current_classifier)
        loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        ema_loss.update(loss.item())
        if (i + 1) % 50 == 0:
            print(f"Iter {i+1}/{args.iterations} | Loss: {ema_loss.get():.4f}")
            
    return model

if args.iterations > 0:
    model = train_joint_model(model, model_pretrain, ID_DATASETS, args, processor)
    print("Joint Fine-tuning Completed.")
else:
    print("Skipping fine-tuning (ITERATIONS = 0). Using pre-trained model directly.")
    model.eval()

# %% [markdown]
# ## 4. 特征提取和缓存函数

# %%
@torch.no_grad()
def extract_and_cache_features(model, dataset_names, args, transform, device, batch_size=256, use_train=True):
    print(f"\n提取并缓存特征: {dataset_names}")
    model.eval()
    features_cache = {}
    labels_cache = {}
    
    for d_name in tqdm(dataset_names, desc="提取特征"):
        if use_train:
            loader, _, _, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=batch_size
            )
        else:
            _, loader, _, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, transform_train=None, transform_test=transform,
                num_shots=args.num_shots, batch_size=batch_size
            )
        
        all_feats, all_labels = [], []
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(lbls.cpu())
        
        features_cache[d_name] = torch.cat(all_feats)
        labels_cache[d_name] = torch.cat(all_labels)
    return features_cache, labels_cache

@torch.no_grad()
def extract_all_id_features_and_labels(model, dataset_names, args, transform, device):
    print("提取所有 ID 数据集的特征和标签(用于训练QDA)...")
    model.eval()
    all_feats, all_labels = [], []
    label_offset = 0
    
    for d_name in tqdm(dataset_names, desc="提取ID数据"):
        loader, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name, transform_train=transform, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(lbls.cpu() + label_offset)
        label_offset += len(c_names)
    
    return torch.cat(all_feats).numpy(), torch.cat(all_labels).numpy()

# %% [markdown]
# ## 5. 分类器构建函数 (核心修改)

# %%
class LowRankQDAClassifier:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.classifier = None
        self.fitted = False
    
    @torch.no_grad()
    def fit(self, all_features, all_labels):
        print(f"\n训练 Low-rank QDA 分类器...")
        all_feats = all_features if isinstance(all_features, np.ndarray) else all_features.numpy()
        all_labels = all_labels if isinstance(all_labels, np.ndarray) else all_labels.numpy()
        
        unique_classes = np.unique(all_labels)
        stats_dict = {}
        for c in unique_classes:
            idx = (all_labels == c)
            data_c = all_feats[idx]
            mu = torch.from_numpy(np.mean(data_c, axis=0)).float()
            cov = torch.from_numpy(np.cov(data_c, rowvar=False)).float()
            stats_dict[int(c)] = GaussianStatistics(mu, cov)
        
        builder = LowRankQDAClassifierBuilder(
            qda_reg_alpha1=0.2, qda_reg_alpha2=2.0, qda_reg_alpha3=0.4, rank=64, device=self.device
        )
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        print("Low-rank QDA 分类器训练完成。")
    
    @torch.no_grad()
    def predict_proba(self, features):
        if not self.fitted: raise ValueError("分类器尚未训练！")
        return self.classifier.predict_proba(features)

class ZeroShotClassifier:
    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device
        self.classifier_heads = {}
    
    @torch.no_grad()
    def get_classifier_head(self, class_names):
        key = tuple(class_names)
        if key not in self.classifier_heads:
            templates = [lambda x: f"a photo of a {x}."]
            self.classifier_heads[key] = build_zeroshot_classifier(
                self.model, class_names, templates, self.processor, self.device
            )
        return self.classifier_heads[key]
    
    @torch.no_grad()
    def predict_proba(self, features, class_names):
        classifier_head = self.get_classifier_head(class_names)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * (features @ classifier_head)
        return F.softmax(logits, dim=-1)

class LogitCache:
    def __init__(self, qda_classifier, zeroshot_classifier):
        self.qda_classifier = qda_classifier
        self.zeroshot_classifier = zeroshot_classifier
        self.qda_logits_cache = {}
        self.zeroshot_logits_cache = {}
    
    @torch.no_grad()
    def get_qda_logits(self, features, dataset_key):
        if dataset_key not in self.qda_logits_cache:
            probs = self.qda_classifier.predict_proba(features)
            logits = torch.log(probs + 1e-10)
            self.qda_logits_cache[dataset_key] = logits
        return self.qda_logits_cache[dataset_key]

class EnsembleClassifier:
    """
    集成分类器：low_rank_QDA + 零样本分类器
    **修正逻辑**：根据类别名称动态对齐 Logits。
    如果当前评估的类别在 ID 类别集中，则使用对应的 QDA Logits；
    如果不在（即 OOD 类别），则 QDA 贡献为 0 (Logit 设为 -100)。
    """
    def __init__(self, logit_cache, all_id_class_names, alpha=0.5):
        self.logit_cache = logit_cache
        self.alpha = alpha
        self.all_id_class_names = all_id_class_names
        # 建立 ID 类别名称到索引的映射，加速查找
        self.id_class_to_idx = {name: idx for idx, name in enumerate(all_id_class_names)}

    @torch.no_grad()
    def predict_proba(self, features, class_names, dataset_key):
        """
        预测概率，动态对齐 QDA 和 ZS 的 logits
        """
        # 1. 获取 Zero-shot Logits (B, N_current_classes)
        zeroshot_probs = self.logit_cache.zeroshot_classifier.predict_proba(features, class_names)
        zeroshot_logits = torch.log(zeroshot_probs + 1e-10)

        # 2. 获取 QDA Logits (B, N_all_id_classes)
        # 注意：这里从缓存获取的是基于所有 ID 类别的完整 Logits
        full_qda_logits = self.logit_cache.get_qda_logits(features, dataset_key)
        
        # 3. 对齐 logits
        # 初始化对齐后的 QDA Logits 为极小值 (-100.0)，表示在未命中时的贡献为 0
        qda_logits_aligned = torch.full_like(zeroshot_logits, -100.0)
        
        # 查找当前 class_names 中哪些属于 ID 类别
        found_indices_in_current = []
        found_indices_in_qda = []
        
        for i, name in enumerate(class_names):
            if name in self.id_class_to_idx:
                found_indices_in_current.append(i)
                found_indices_in_qda.append(self.id_class_to_idx[name])
        
        # 如果当前类别中有 ID 类别 (例如 ID 数据集评估)，填充对应的 Logits
        if found_indices_in_qda:
            extracted_logits = full_qda_logits[:, found_indices_in_qda]
            qda_logits_aligned[:, found_indices_in_current] = extracted_logits
        
        # 4. 混合 (现在 OOD 数据集也会走这里，但 qda_logits_aligned 全为 -100)
        ensemble_logits = (1 - self.alpha) * zeroshot_logits + self.alpha * qda_logits_aligned
        
        return F.softmax(ensemble_logits, dim=-1)

# %% [markdown]
# ## 6. 评估函数

# %%
from sklearn.metrics import accuracy_score

def evaluate_classifier(classifier, features_cache, labels_cache, args, class_names_map=None, is_ood=False):
    """
    class_names_map: 如果不为None，字典 {d_name: class_names}
    """
    all_preds = []
    all_labels = []
    
    # 计算标签偏移 (仅用于 ID 数据集统计准确率)
    dataset_label_offsets = {}
    label_offset = 0
    if not is_ood:
        for d_name in args.dataset_sequence:
            if d_name in ID_DATASETS:
                _, _, _, c_names = get_xtail_trainloader(args.root, d_name, None, None, args.num_shots, 32)
                dataset_label_offsets[d_name] = label_offset
                label_offset += len(c_names)

    for d_name in features_cache:
        feats = features_cache[d_name].to(args.device)
        lbls = labels_cache[d_name]
        
        # 获取当前数据集的类别列表
        _, _, _, c_names = get_xtail_trainloader(args.root, d_name, None, None, args.num_shots, 32)
        
        # 预测
        if isinstance(classifier, EnsembleClassifier):
            # 集成模型需要 dataset_key 来读取缓存
            probs = classifier.predict_proba(feats, c_names, d_name)
        elif isinstance(classifier, LowRankQDAClassifier):
            # QDA 只能在 ID 数据集上用，且预测的是全局 ID 类别
            if is_ood: continue 
            probs = classifier.predict_proba(feats)
        else:
            # Zero-shot
            probs = classifier.predict_proba(feats, c_names)
            
        preds = torch.argmax(probs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        
        if is_ood:
             all_labels.extend(lbls.numpy())
        else:
             # ID 数据集需要加上偏移量才能与全局 ID 标签对齐
             offset = dataset_label_offsets.get(d_name, 0)
             all_labels.extend((lbls + offset).numpy())
    
    if len(all_labels) == 0: return {'accuracy': 0.0}
    accuracy = accuracy_score(all_labels, all_preds)
    return {'accuracy': accuracy}

# %% [markdown]
# ## 7. 主流程执行

# %%
# 获取数据变换
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 1. 提取 ID 数据集特征 (用于评估集成的 ID 性能)
id_features_cache, id_labels_cache = extract_and_cache_features(
    model, ID_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# 2. 提取用于训练 QDA 的所有 ID 特征 (拼接在一起)
all_id_feats, all_id_labels = extract_all_id_features_and_labels(
    model, ID_DATASETS, args, test_transform, DEVICE
)

# 3. 提取 OOD 数据集特征
ood_features_cache, ood_labels_cache = extract_and_cache_features(
    model, OOD_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=False
)

# 4. 收集所有 ID 类别名称 (用于对齐)
all_id_class_names = []
for d_name in ID_DATASETS:
    _, _, _, c_names = get_xtail_trainloader(args.root, d_name, None, None, args.num_shots, 32)
    all_id_class_names.extend(c_names)

print(f"Total ID classes: {len(all_id_class_names)}")

# 5. 训练/构建基础分类器
qda_classifier = LowRankQDAClassifier(model, DEVICE)
qda_classifier.fit(all_id_feats, all_id_labels)

zeroshot_classifier = ZeroShotClassifier(model, processor, DEVICE)
logit_cache = LogitCache(qda_classifier, zeroshot_classifier)

# 6. 混合评估循环
alphas = np.linspace(0, 1, 11) # 0, 0.1, ... 1.0
results = {'alpha': [], 'id_acc': [], 'ood_acc': []}

print("\n=== 开始混合评估 ===")
for alpha in alphas:
    # 实例化集成模型 (关键：传入所有 ID 类别名称)
    ensemble_clf = EnsembleClassifier(logit_cache, all_id_class_names, alpha=alpha)
    
    # 评估 ID
    res_id = evaluate_classifier(ensemble_clf, id_features_cache, id_labels_cache, args, is_ood=False)
    
    # 评估 OOD (现在使用相同的 ensemble 逻辑)
    res_ood = evaluate_classifier(ensemble_clf, ood_features_cache, ood_labels_cache, args, is_ood=True)
    
    results['alpha'].append(alpha)
    results['id_acc'].append(res_id['accuracy'])
    results['ood_acc'].append(res_ood['accuracy'])
    
    print(f"Alpha: {alpha:.1f} | ID Acc: {res_id['accuracy']:.4f} | OOD Acc: {res_ood['accuracy']:.4f}")

# %% [markdown]
# ## 8. 结果可视化与保存

# %%
plt.figure(figsize=(10, 6))
plt.plot(results['alpha'], results['id_acc'], 'o-', label='ID Accuracy', color='blue')
plt.plot(results['alpha'], results['ood_acc'], 's-', label='OOD Accuracy', color='red')

plt.axhline(y=results['id_acc'][0], color='blue', linestyle='--', alpha=0.5, label='ZS Baseline (ID)')
plt.axhline(y=results['ood_acc'][0], color='red', linestyle='--', alpha=0.5, label='ZS Baseline (OOD)')

plt.xlabel('Alpha (Weight of QDA)')
plt.ylabel('Accuracy')
plt.title('Ensemble Performance: ID vs OOD')
plt.grid(True)
plt.legend()
plt.show()

# 寻找最佳平衡点 (ID + OOD 最大化)
# 或者使用你之前的逻辑：在保证 OOD 下降不多的情况下最大化 ID
best_score = -1
best_alpha = 0
for i, alpha in enumerate(results['alpha']):
    id_acc = results['id_acc'][i]
    ood_acc = results['ood_acc'][i]
    zs_ood = results['ood_acc'][0]
    
    # 策略: OOD 相对 ZS 下降不超过 5%，且 ID 尽可能高
    if ood_acc >= zs_ood * 0.95:
        if id_acc > best_score:
            best_score = id_acc
            best_alpha = alpha

print(f"\nRecommended Alpha: {best_alpha}")
print(f"Metrics at best alpha -> ID: {results['id_acc'][int(best_alpha*10)]:.4f}, OOD: {results['ood_acc'][int(best_alpha*10)]:.4f}")

# 保存结果
with open('ensemble_final_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=4)
print("Result saved.")