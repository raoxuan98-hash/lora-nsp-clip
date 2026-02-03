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
        img_feats = encode_image(model, images)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        
        logits = logit_scale.exp() * (img_feats @ current_classifier)
        ce_loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        
        loss = ce_loss
        
        # 初始化蒸馏相关变量
        fd_loss_value = 0.0
        cd_loss_value = 0.0
        cosine_sim_value = 0.0
        
        # 蒸馏 (可选)
        if ref_iter is not None:
            try:
                r_imgs, _, t_img_f, t_txt_f = next(ref_iter)
            except StopIteration:
                ref_iter = iter(ref_loader)
                r_imgs, _, t_img_f, t_txt_f = next(ref_iter)
            
            r_imgs = r_imgs.to(args.device)
            t_img_f = t_img_f.to(args.device)
            t_txt_f = t_txt_f.to(args.device)
            
            s_img_f = encode_image(model, r_imgs)
            s_img_f = s_img_f / s_img_f.norm(dim=-1, keepdim=True)
            
            # 计算余弦相似度
            cos_sim = F.cosine_similarity(t_img_f, s_img_f, dim=-1)
            cosine_sim_value = cos_sim.mean().item()
            
            l_fd = feature_distillation_loss(t_img_f, s_img_f)
            l_cd = cross_modal_distillation_loss(logit_scale, s_img_f, t_txt_f, t_img_f, t_txt_f, 2.0)
            
            fd_loss_value = l_fd.item()
            cd_loss_value = l_cd.item()
            
            loss += args.fd_weight * l_fd + args.cd_weight * l_cd

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        ema_loss.update(loss.item())
        
        history['iteration'].append(i + 1)
        history['total_loss'].append(loss.item())
        history['ce_loss'].append(ce_loss.item())
        history['fd_loss'].append(fd_loss_value)
        history['cd_loss'].append(cd_loss_value)
        history['cosine_sim'].append(cosine_sim_value)
        
        if (i + 1) % 50 == 0:
            print(f"Iter {i+1}/{args.iterations} | DS: {id_datasets_list[ds_idx]} | "
                  f"Loss: {ema_loss.get():.4f} | FD: {fd_loss_value:.4f} | "
                  f"CD: {cd_loss_value:.4f} | CosSim: {cosine_sim_value:.4f}")

    summary = {
        'final_total_loss': history['total_loss'][-1] if history['total_loss'] else 0.0,
        'final_ce_loss': history['ce_loss'][-1] if history['ce_loss'] else 0.0,
        'final_fd_loss': history['fd_loss'][-1] if history['fd_loss'] else 0.0,
        'final_cd_loss': history['cd_loss'][-1] if history['cd_loss'] else 0.0,
        'final_cosine_sim': history['cosine_sim'][-1] if history['cosine_sim'] else 0.0
    }
    
    print("\n=== Training Summary ===")
    print(f"Total iterations: {args.iterations}")
    print(f"Final total loss: {summary['final_total_loss']:.4f}")
    if ref_iter is not None:
        print(f"Final CE loss: {summary['final_ce_loss']:.4f}")
        print(f"Final FD loss: {summary['final_fd_loss']:.4f}")
        print(f"Final CD loss: {summary['final_cd_loss']:.4f}")
        print(f"Final cosine similarity: {summary['final_cosine_sim']:.4f}")
    
    return {
        'model': model,
        'history': history,
        'summary': summary
    }

if args.iterations > 0:
    training_result = train_joint_model(model, model_pretrain, ID_DATASETS, args, processor, reference_loader)
    model = training_result['model']
    training_history = training_result['history']
    training_summary = training_result['summary']
    
    print("Joint Fine-tuning Completed.")
    
    # 打印训练历史摘要
    print("\n=== Training History Summary ===")
    print(f"Total iterations: {len(training_history['iteration'])}")
    print(f"First 5 iterations total loss: {training_history['total_loss'][:5]}")
    if reference_loader is not None:
        print(f"First 5 iterations FD loss: {training_history['fd_loss'][:5]}")
        print(f"First 5 iterations CD loss: {training_history['cd_loss'][:5]}")
        print(f"First 5 iterations cosine similarity: {training_history['cosine_sim'][:5]}")
else:
    print("Skipping fine-tuning (ITERATIONS = 0). Using pre-trained model directly.")
    model.eval()

# %% [markdown]
# ## 4. 特征提取和缓存函数

# %%
@torch.no_grad()
def extract_and_cache_features(model, dataset_names, args, transform, device, batch_size=256, use_train=True):
    """
    提取并缓存数据集的特征和标签
    
    Args:
        model: CLIP模型
        dataset_names: 数据集名称列表
        args: 配置参数
        transform: 数据变换
        device: 设备
        batch_size: 批次大小
        use_train: True使用16-shot训练集，False使用完整测试集
    
    Returns:
        tuple: (features_cache, labels_cache)
    """
    print(f"\n提取并缓存特征: {dataset_names}")
    model.eval()
    
    features_cache = {}
    labels_cache = {}
    
    for d_name in tqdm(dataset_names, desc="提取特征"):
        if use_train:
            tr_loader, _, _, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=batch_size
            )
            loader = tr_loader
        else:
            _, te_loader, _, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=transform,
                num_shots=args.num_shots, batch_size=batch_size
            )
            loader = te_loader
        
        all_feats = []
        all_labels = []
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(lbls.cpu())
        
        features_cache[d_name] = torch.cat(all_feats)
        labels_cache[d_name] = torch.cat(all_labels)
        print(f"  {d_name}: {features_cache[d_name].shape[0]} samples, dim={features_cache[d_name].shape[1]}")
    
    return features_cache, labels_cache

@torch.no_grad()
def extract_all_id_features_and_labels(model, dataset_names, args, transform, device):
    """
    提取所有 ID 数据集的特征和标签，统一标签偏移
    
    Returns:
        tuple: (all_features, all_labels)
    """
    print("提取所有 ID 数据集的特征和标签...")
    model.eval()
    
    all_feats = []
    all_labels = []
    label_offset = 0
    
    for d_name in tqdm(dataset_names, desc="提取ID数据"):
        tr_loader, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=transform, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        
        for imgs, lbls in tr_loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(lbls.cpu() + label_offset)
        
        label_offset += len(c_names)
    
    return torch.cat(all_feats).numpy(), torch.cat(all_labels).numpy()

# %% [markdown]
# ## 5. 分类器构建函数

# %%
class LowRankQDAClassifier:
    """
    基于 LowRankGaussianDA 的分类器
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.classifier = None
        self.fitted = False
    
    @torch.no_grad()
    def fit(self, all_features, all_labels):
        """
        从预计算的特征训练分类器
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
        """
        print(f"\n训练 Low-rank QDA 分类器...")
        
        all_feats = all_features if isinstance(all_features, np.ndarray) else all_features.numpy()
        all_labels = all_labels if isinstance(all_labels, np.ndarray) else all_labels.numpy()
        
        unique_classes = np.unique(all_labels)
        stats_dict = {}
        
        for c in unique_classes:
            idx = (all_labels == c)
            data_c = all_feats[idx]
            mu = np.mean(data_c, axis=0)
            cov = np.cov(data_c, rowvar=False)
            
            mu_tensor = torch.from_numpy(mu).float()
            cov_tensor = torch.from_numpy(cov).float()
            
            stats_dict[int(c)] = GaussianStatistics(mu_tensor, cov_tensor)
        
        builder = LowRankQDAClassifierBuilder(
            qda_reg_alpha1=0.2,
            qda_reg_alpha2=2.0,
            qda_reg_alpha3=0.4,
            rank=64,
            device=self.device
        )
        
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        print("Low-rank QDA 分类器训练完成。")
    
    @torch.no_grad()
    def predict_proba(self, features):
        """
        预测概率
        
        Args:
            features: 特征张量 (B, D)
        
        Returns:
            torch.Tensor: 预测概率 (B, C)
        """
        if not self.fitted:
            raise ValueError("分类器尚未训练！")
            
        return self.classifier.predict_proba(features)

class ZeroShotClassifier:
    """
    零样本分类器
    """
    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device
        self.classifier_heads = {}
    
    @torch.no_grad()
    def get_classifier_head(self, class_names):
        """
        获取特定类别列表的分类头
        
        Args:
            class_names: 类别名称列表
        
        Returns:
            torch.Tensor: 分类头 (D, C)
        """
        key = tuple(class_names)
        if key not in self.classifier_heads:
            templates = [lambda x: f"a photo of a {x}."]
            self.classifier_heads[key] = build_zeroshot_classifier(
                self.model, class_names, templates, self.processor, self.device
            )
        
        return self.classifier_heads[key]
    
    @torch.no_grad()
    def predict_proba(self, features, class_names):
        """
        预测概率
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
        
        Returns:
            torch.Tensor: 预测概率 (B, C)
        """
        classifier_head = self.get_classifier_head(class_names)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * (features @ classifier_head)
        return F.softmax(logits, dim=-1)

class LogitCache:
    """
    缓存分类器的logit结果，避免重复计算
    
    Args:
        qda_classifier: LowRankQDAClassifier 实例
        zeroshot_classifier: ZeroShotClassifier 实例
    """
    def __init__(self, qda_classifier, zeroshot_classifier):
        self.qda_classifier = qda_classifier
        self.zeroshot_classifier = zeroshot_classifier
        self.qda_logits_cache = {}
        self.zeroshot_logits_cache = {}
    
    @torch.no_grad()
    def get_qda_logits(self, features, dataset_key):
        """
        获取QDA分类器的logits，使用缓存
        
        Args:
            features: 特征张量 (B, D)
            dataset_key: 数据集标识符，用于缓存
            
        Returns:
            torch.Tensor: QDA分类器的logits (B, C)
        """
        if dataset_key not in self.qda_logits_cache:
            # 计算QDA概率并转换为logits
            probs = self.qda_classifier.predict_proba(features)
            logits = torch.log(probs + 1e-10)  # 避免log(0)
            self.qda_logits_cache[dataset_key] = logits
        
        return self.qda_logits_cache[dataset_key]
    
    @torch.no_grad()
    def get_zeroshot_logits(self, features, class_names, dataset_key):
        """
        获取零样本分类器的logits，使用缓存
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
            dataset_key: 数据集标识符，用于缓存
            
        Returns:
            torch.Tensor: 零样本分类器的logits (B, C)
        """
        if dataset_key not in self.zeroshot_logits_cache:
            # 计算零样本概率并转换为logits
            probs = self.zeroshot_classifier.predict_proba(features, class_names)
            logits = torch.log(probs + 1e-10)  # 避免log(0)
            self.zeroshot_logits_cache[dataset_key] = logits
        
        return self.zeroshot_logits_cache[dataset_key]
    
    def clear_cache(self):
        """清空所有缓存"""
        self.qda_logits_cache.clear()
        self.zeroshot_logits_cache.clear()

class EnsembleClassifier:
    """
    集成分类器：low_rank_QDA + 零样本分类器
    
    Args:
        logit_cache: LogitCache 实例，提供logit缓存
        alpha: 插值参数，0 <= alpha <= 1
               alpha = 0: 仅使用零样本分类器
               alpha = 1: 仅使用 QDA 分类器
               0 < alpha < 1: 两者的加权平均
    """
    def __init__(self, logit_cache, alpha=0.5):
        self.logit_cache = logit_cache
        self.alpha = alpha
    
    @torch.no_grad()
    def predict_proba(self, features, class_names, dataset_key):
        """
        预测概率，使用缓存的logits
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
            dataset_key: 数据集标识符，用于缓存
            
        Returns:
            torch.Tensor: 预测概率 (B, C)
        """
        # 如果是OOD数据集，只使用零样本分类器，因为QDA分类器是在ID类别上训练的
        if dataset_key in OOD_DATASETS:
            return self.logit_cache.zeroshot_classifier.predict_proba(features, class_names)
        
        # 对于ID数据集，使用集成分类器
        try:
            qda_logits = self.logit_cache.get_qda_logits(features, dataset_key)
            zeroshot_logits = self.logit_cache.get_zeroshot_logits(features, class_names, dataset_key)
            
            # 插值logits
            ensemble_logits = (1 - self.alpha) * zeroshot_logits + self.alpha * qda_logits
            
            # 转换为概率
            ensemble_probs = F.softmax(ensemble_logits, dim=-1)
            
            return ensemble_probs
        except Exception as e:
            print(f"Error in ensemble prediction: {e}")
):
    """
    可视化零样本分类器和 QDA 分类器的概率分布
    
    Args:
        qda_classifier: LowRankQDAClassifier 实例
        zeroshot_classifier: ZeroShotClassifier 实例
        features_cache: 特征缓存
        labels_cache: 标签缓存
        args: 配置参数
        class_names: 所有类别的名称列表
    """
    print("\n绘制概率分布...")
    
    # 计算每个数据集的标签偏移（与训练时保持一致）
    dataset_label_offsets = {}
    label_offset = 0
    for d_name in args.dataset_sequence:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        dataset_label_offsets[d_name] = label_offset
        label_offset += len(c_names)
    
    # 合并所有 ID 数据集的特征和标签
    all_feats = []
    all_labels = []
    for d_name in features_cache:
        all_feats.append(features_cache[d_name])
        offset = dataset_label_offsets[d_name]
        all_labels.append(labels_cache[d_name] + offset)
    
    all_feats = torch.cat(all_feats).to(args.device)
    all_labels = torch.cat(all_labels).to(args.device)
    
    # 获取预测概率
    qda_probs = qda_classifier.predict_proba(all_feats)
    zeroshot_probs = zeroshot_classifier.predict_proba(all_feats, class_names)
    
    # 计算最大概率
    qda_max_probs, qda_preds = torch.max(qda_probs, dim=1)
    zeroshot_max_probs, zeroshot_preds = torch.max(zeroshot_probs, dim=1)
    
    # 计算正确预测的样本的最大概率
    qda_correct_probs = qda_max_probs[qda_preds == all_labels]
    qda_incorrect_probs = qda_max_probs[qda_preds != all_labels]
    zeroshot_correct_probs = zeroshot_max_probs[zeroshot_preds == all_labels]
    zeroshot_incorrect_probs = zeroshot_max_probs[zeroshot_preds != all_labels]
    
    # 绘制概率分布直方图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # QDA 分类器 - 正确预测
    axes[0, 0].hist(qda_correct_probs.cpu().numpy(), bins=30, alpha=0.7, color='green', label='Correct')
    axes[0, 0].hist(qda_incorrect_probs.cpu().numpy(), bins=30, alpha=0.7, color='red', label='Incorrect')
    axes[0, 0].set_title('QDA Classifier Probability Distribution')
    axes[0, 0].set_xlabel('Max Probability')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].legend()
    
    # 零样本分类器 - 正确预测
    axes[0, 1].hist(zeroshot_correct_probs.cpu().numpy(), bins=30, alpha=0.7, color='green', label='Correct')
    axes[0, 1].hist(zeroshot_incorrect_probs.cpu().numpy(), bins=30, alpha=0.7, color='red', label='Incorrect')
    axes[0, 1].set_title('Zero-shot Classifier Probability Distribution')
    axes[0, 1].set_xlabel('Max Probability')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].legend()
    
    # 比较正确预测的概率分布
    axes[1, 0].hist(qda_correct_probs.cpu().numpy(), bins=30, alpha=0.7, color='blue', label='QDA')
    axes[1, 0].hist(zeroshot_correct_probs.cpu().numpy(), bins=30, alpha=0.7, color='orange', label='Zero-shot')
    axes[1, 0].set_title('Probability Distribution of Correct Predictions')
    axes[1, 0].set_xlabel('Max Probability')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].legend()
    
    # 比较错误预测的概率分布
    axes[1, 1].hist(qda_incorrect_probs.cpu().numpy(), bins=30, alpha=0.7, color='blue', label='QDA')
    axes[1, 1].hist(zeroshot_incorrect_probs.cpu().numpy(), bins=30, alpha=0.7, color='orange', label='Zero-shot')
    axes[1, 1].set_title('Probability Distribution of Incorrect Predictions')
    axes[1, 1].set_xlabel('Max Probability')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 7. 评估函数

# %%
from sklearn.metrics import accuracy_score

def evaluate_classifier(classifier, features_cache, labels_cache, args, class_names, is_ood=False):
    """
    评估分类器在数据集上的性能
    
    Args:
        classifier: 要评估的分类器
        features_cache: 特征缓存
        labels_cache: 标签缓存
        args: 配置参数
        class_names: 所有类别的名称列表
        is_ood: 是否为OOD数据集评估（OOD数据集使用自身类别列表）
    
    Returns:
        dict: 包含评估结果的字典
    """
    print("\n评估分类器性能...")
    
    all_preds = []
    all_labels = []
    
    if is_ood:
        # OOD数据集评估：每个数据集有自己的类别列表
        for d_name in features_cache:
            feats = features_cache[d_name].to(args.device)
            lbls = labels_cache[d_name]
            
            # 获取该OOD数据集的类别列表
            _, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            
            # 评估
            if isinstance(classifier, LowRankQDAClassifier):
                # QDA分类器不适合OOD数据集评估，因为它是在ID类别上训练的
                continue
            elif isinstance(classifier, EnsembleClassifier):
                probs = classifier.predict_proba(feats, c_names, d_name)
            else:
                probs = classifier.predict_proba(feats, c_names)
                
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbls.numpy())
    else:
        # ID数据集评估：统一标签偏移
        dataset_label_offsets = {}
        label_offset = 0
        for d_name in args.dataset_sequence:
            if d_name in ID_DATASETS:
                _, _, _, c_names = get_xtail_trainloader(
                    root=args.root, dataset_name=d_name,
                    transform_train=None, transform_test=None,
                    num_shots=args.num_shots, batch_size=32
                )
                dataset_label_offsets[d_name] = label_offset
                label_offset += len(c_names)
        
        for d_name in features_cache:
            feats = features_cache[d_name].to(args.device)
            lbls = labels_cache[d_name]
            
            if isinstance(classifier, LowRankQDAClassifier):
                probs = classifier.predict_proba(feats)
            elif isinstance(classifier, EnsembleClassifier):
                probs = classifier.predict_proba(feats, class_names, d_name)
            else:
                probs = classifier.predict_proba(feats, class_names)
                
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            
            offset = dataset_label_offsets[d_name]
            all_labels.extend((lbls + offset).numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    
    print(f"Accuracy: {accuracy:.4f}")
    return {'accuracy': accuracy}

def evaluate_ensemble_alpha(
    logit_cache, features_cache, labels_cache, args, class_names, alphas, is_ood=False
):
    """
    评估不同 alpha 值对集成分类器性能的影响，使用缓存的logits
    
    Args:
        logit_cache: LogitCache 实例，提供logit缓存
        features_cache: 特征缓存
        labels_cache: 标签缓存
        args: 配置参数
        class_names: 所有类别的名称列表
        alphas: alpha 值列表
        is_ood: 是否为OOD数据集评估
    
    Returns:
        dict: 包含不同 alpha 值的评估结果
    """
    print("\n评估不同 alpha 值的集成分类器性能...")
    
    results = {}
    
    for alpha in alphas:
        print(f"Evaluating alpha = {alpha:.2f}")
        
        ensemble_classifier = EnsembleClassifier(logit_cache, alpha)
        result = evaluate_classifier(ensemble_classifier, features_cache, labels_cache, args, class_names, is_ood)
        results[alpha] = result
    
    return results

@torch.no_grad()
def extract_and_cache_ood_features_and_labels(model, dataset_names, args, transform, device):
    """
    提取并缓存OOD数据集的特征和标签
    
    Args:
        model: CLIP模型
        dataset_names: OOD数据集名称列表
        args: 配置参数
        transform: 数据变换
        device: 设备
    
    Returns:
        tuple: (features_cache, labels_cache)
    """
    print(f"\n提取并缓存OOD数据集特征: {dataset_names}")
    model.eval()
    
    features_cache = {}
    labels_cache = {}
    
    for d_name in tqdm(dataset_names, desc="提取OOD特征"):
        _, te_loader, _, _ = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=transform,
            num_shots=args.num_shots, batch_size=256
        )
        
        all_feats = []
        all_labels = []
        for imgs, lbls in te_loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(lbls.cpu())
        
        features_cache[d_name] = torch.cat(all_feats)
        labels_cache[d_name] = torch.cat(all_labels)
        print(f"  {d_name}: {features_cache[d_name].shape[0]} samples, dim={features_cache[d_name].shape[1]}")
    
    return features_cache, labels_cache

# %% [markdown]
# ## 8. 主流程执行

# %%
# 获取数据变换
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 提取并缓存所有 ID 数据集的特征和标签
id_features_cache, id_labels_cache = extract_and_cache_features(
    model, ID_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# 提取用于训练分类器的所有 ID 特征和标签（统一标签偏移）
all_id_feats, all_id_labels = extract_all_id_features_and_labels(
    model, ID_DATASETS, args, test_transform, DEVICE
)

# 提取并缓存所有 OOD 数据集的特征和标签
ood_features_cache, ood_labels_cache = extract_and_cache_ood_features_and_labels(
    model, OOD_DATASETS, args, test_transform, DEVICE
)

# 获取所有类别的名称
all_class_names = []
for d_name in ID_DATASETS:
    _, _, _, c_names = get_xtail_trainloader(
        root=args.root, dataset_name=d_name,
        transform_train=None, transform_test=None,
        num_shots=args.num_shots, batch_size=32
    )
    all_class_names.extend(c_names)

print(f"Total number of classes: {len(all_class_names)}")

# 构建分类器
qda_classifier = LowRankQDAClassifier(model, DEVICE)
qda_classifier.fit(all_id_feats, all_id_labels)

zeroshot_classifier = ZeroShotClassifier(model, processor, DEVICE)

# 创建logit缓存
logit_cache = LogitCache(qda_classifier, zeroshot_classifier)

# 可视化概率分布
plot_probability_distributions(
    qda_classifier, zeroshot_classifier, id_features_cache, id_labels_cache, args, all_class_names
)

# 评估单个分类器的性能
print("\n=== Evaluating QDA Classifier ===")
qda_result = evaluate_classifier(qda_classifier, id_features_cache, id_labels_cache, args, all_class_names)

print("\n=== Evaluating Zero-shot Classifier (ID) ===")
zeroshot_result_id = evaluate_classifier(zeroshot_classifier, id_features_cache, id_labels_cache, args, all_class_names)

print("\n=== Evaluating Zero-shot Classifier (OOD) ===")
zeroshot_result_ood = evaluate_classifier(zeroshot_classifier, ood_features_cache, ood_labels_cache, args, all_class_names, is_ood=True)

# 评估集成分类器的性能
alphas = np.linspace(0, 1, 11)  # 0, 0.1, 0.2, ..., 1.0
ensemble_results_id = evaluate_ensemble_alpha(
    logit_cache, id_features_cache, id_labels_cache, args, all_class_names, alphas
)

ensemble_results_ood = evaluate_ensemble_alpha(
    logit_cache, ood_features_cache, ood_labels_cache, args, all_class_names, alphas, is_ood=True
)

# 绘制集成分类器性能曲线
plt.figure(figsize=(12, 6))
id_accuracies = [ensemble_results_id[alpha]['accuracy'] for alpha in alphas]
ood_accuracies = [ensemble_results_ood[alpha]['accuracy'] for alpha in alphas]

plt.plot(alphas, id_accuracies, marker='o', label='ID Dataset Accuracy')
plt.plot(alphas, ood_accuracies, marker='s', label='OOD Dataset Accuracy')
plt.axhline(y=qda_result['accuracy'], color='r', linestyle='--', label='QDA Only (ID)')
plt.axhline(y=zeroshot_result_id['accuracy'], color='g', linestyle='--', label='Zero-shot Only (ID)')
plt.axhline(y=zeroshot_result_ood['accuracy'], color='b', linestyle='--', label='Zero-shot Only (OOD)')

plt.xlabel('Alpha (QDA Weight)')
plt.ylabel('Accuracy')
plt.title('Ensemble Classifier Performance vs. Alpha (ID vs. OOD)')
plt.legend()
plt.grid(True)
plt.show()

# 找到最佳 alpha 值：平衡ID和OOD分类性能
# 我们寻找在ID性能提升的同时，OOD性能下降最少的alpha值
best_alpha = 0.0
best_balance_score = 0.0

for alpha in alphas:
    id_acc = ensemble_results_id[alpha]['accuracy']
    ood_acc = ensemble_results_ood[alpha]['accuracy']
    
    # 计算平衡分数：ID性能提升的同时，OOD性能下降最少
    # 我们希望alpha在(0,1)范围内，使得ID性能 > 零样本性能，且OOD性能 > 零样本性能 * 0.95
    if alpha > 0 and alpha < 1:
        id_improvement = id_acc - zeroshot_result_id['accuracy']
        ood_drop = zeroshot_result_ood['accuracy'] - ood_acc
        
        if id_improvement > 0 and ood_drop < 0.05:
            balance_score = id_acc + ood_acc
            if balance_score > best_balance_score:
                best_balance_score = balance_score
                best_alpha = alpha

if best_alpha == 0.0:
    # 如果没有找到合适的alpha值，使用最佳ID性能的alpha
    best_alpha = max(ensemble_results_id, key=lambda x: ensemble_results_id[x]['accuracy'])

best_accuracy_id = ensemble_results_id[best_alpha]['accuracy']
best_accuracy_ood = ensemble_results_ood[best_alpha]['accuracy']

print(f"\nBest Alpha: {best_alpha:.2f}")
print(f"ID Accuracy: {best_accuracy_id:.4f}")
print(f"OOD Accuracy: {best_accuracy_ood:.4f}")

# 打印性能比较
print("\n=== 性能比较 ===")
print(f"QDA Classifier (ID): {qda_result['accuracy']:.4f}")
print(f"Zero-shot Classifier (ID): {zeroshot_result_id['accuracy']:.4f}")
print(f"Zero-shot Classifier (OOD): {zeroshot_result_ood['accuracy']:.4f}")
print(f"Ensemble Classifier (Best Alpha) - ID: {best_accuracy_id:.4f}")
print(f"Ensemble Classifier (Best Alpha) - OOD: {best_accuracy_ood:.4f}")

# 分析性能提升
if best_accuracy_id > zeroshot_result_id['accuracy'] and best_accuracy_ood > zeroshot_result_ood['accuracy'] * 0.95:
    print(f"\nSuccess! The ensemble classifier improves ID accuracy while maintaining OOD performance.")
    id_improvement = best_accuracy_id - zeroshot_result_id['accuracy']
    ood_drop = zeroshot_result_ood['accuracy'] - best_accuracy_ood
    print(f"ID Accuracy Improvement: {id_improvement:.4f}")
    print(f"OOD Accuracy Drop: {ood_drop:.4f}")
elif best_accuracy_id > zeroshot_result_id['accuracy']:
    print(f"\nThe ensemble classifier improves ID accuracy but OOD performance drops more than 5%.")
    id_improvement = best_accuracy_id - zeroshot_result_id['accuracy']
    ood_drop = zeroshot_result_ood['accuracy'] - best_accuracy_ood
    print(f"ID Accuracy Improvement: {id_improvement:.4f}")
    print(f"OOD Accuracy Drop: {ood_drop:.4f}")
else:
    print(f"\nThe ensemble classifier does not improve ID accuracy. Using zero-shot classifier is better.")

# %% [markdown]
# ## 9. 结果分析

# %%
# 分析 alpha 值对性能的影响（ID和OOD）
plt.figure(figsize=(12, 6))
plt.plot(alphas, [ensemble_results_id[alpha]['accuracy'] for alpha in alphas], marker='o', label='ID Ensemble')
plt.plot(alphas, [ensemble_results_ood[alpha]['accuracy'] for alpha in alphas], marker='s', label='OOD Ensemble')
plt.axhline(y=qda_result['accuracy'], color='r', linestyle='--', label='QDA Only (ID)')
plt.axhline(y=zeroshot_result_id['accuracy'], color='g', linestyle='--', label='Zero-shot Only (ID)')
plt.axhline(y=zeroshot_result_ood['accuracy'], color='b', linestyle='--', label='Zero-shot Only (OOD)')
plt.axvline(x=best_alpha, color='orange', linestyle=':', label=f'Best Alpha: {best_alpha:.2f}')

plt.xlabel('Alpha (QDA Weight)')
plt.ylabel('Accuracy')
plt.title('Ensemble Performance vs. Individual Classifiers (ID vs. OOD)')
plt.legend()
plt.grid(True)
plt.show()

# 保存结果到文件
import json
results_to_save = {
    'qda_result': qda_result,
    'zeroshot_result_id': zeroshot_result_id,
    'zeroshot_result_ood': zeroshot_result_ood,
    'best_alpha': float(best_alpha),
    'best_accuracy_id': float(best_accuracy_id),
    'best_accuracy_ood': float(best_accuracy_ood),
    'ensemble_results_id': {str(k): v for k, v in ensemble_results_id.items()},
    'ensemble_results_ood': {str(k): v for k, v in ensemble_results_ood.items()}
}

with open('ensemble_classifier_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_to_save, f, ensure_ascii=False, indent=4)

print("\n结果已保存到 'ensemble_classifier_results.json'")
