# %% [markdown]
# # CLIP Fine-tuning & Classifier Integration Framework
# 
# 1. **Fine-tuning**: Fine-tune CLIP's visual encoder on ID datasets.
# 2. **Feature Extraction**: Extract and cache features and labels from ID datasets.
# 3. **Classifier Building**: Build a low_rank_QDA classifier using predefined hyperparameters.
# 4. **Visualization**: Visualize probability distributions of zero-shot and QDA classifiers on ID datasets.
# 5. **Integration**: Design an ensemble classifier that interpolates between low_rank_QDA and zero-shot classifiers with a hyperparameter.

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

# 导入自定义模块
from utils_data import get_xtail_trainloader, get_transforms
from models.trainer import Trainer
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
# ID: 用于训练和分类 (In-Distribution)
# OOD: 用于评估零样本分类性能 (Out-of-Distribution)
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
ITERATIONS = 0
LR = 1e-4
WEIGHT_DECAY = 3e-5

# LoRA与蒸馏参数
LORA_RANK = 4
LORA_TYPE = "lora_nsp"
REFERENCE_DATASET = "flickr8k" # 用于蒸馏的参考数据集
FD_WEIGHT = 1.0
CD_WEIGHT = 1.0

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
        self.lora_rank = LORA_RANK
        self.lora_type = LORA_TYPE
        self.nsp_eps = 0.05
        self.nsp_weight = 0.02
        self.weight_temp = 1.0
        self.weight_kind = "log1p"
        self.weight_p = 1.0
        self.reference_dataset = REFERENCE_DATASET  # 使用蒸馏
        self.reference_batch_size = 32
        self.num_workers = 4
        self.fd_weight = FD_WEIGHT
        self.cd_weight = CD_WEIGHT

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
# ## 3. 参考数据集加载 (用于蒸馏)

# %%
from utils_data import MergedReferenceDataset
from utils_data import Flickr8kDataset

# 简化的参考数据加载逻辑
reference_loader = None
if args.iterations > 0 and args.reference_dataset == "flickr8k":
    try:
        # 尝试加载 Flickr8k，路径请根据实际情况调整
        ref_dataset_obj = Flickr8kDataset(root="/data1/open_datasets/flickr8k/") 
        raw_ref_loader = ref_dataset_obj.return_loader(batch_size=32, shuffle=False, num_workers=4)
        
        # 缓存 Teacher 特征
        cached_imgs, cached_txts, cached_t_img_feats, cached_t_txt_feats = [], [], [], []
        with torch.no_grad():
            for imgs, txts in tqdm(raw_ref_loader, desc="Caching Reference Data"):
                imgs = imgs.to(DEVICE)
                t_img_feat = encode_image(model_pretrain, imgs)
                t_img_feat = t_img_feat / t_img_feat.norm(dim=-1, keepdim=True)
                t_txt_feat = encode_text(model_pretrain, txts, processor, DEVICE)
                t_txt_feat = t_txt_feat / t_txt_feat.norm(dim=-1, keepdim=True)
                
                cached_imgs.append(imgs.cpu())
                cached_txts.extend(txts)
                cached_t_img_feats.append(t_img_feat.cpu())
                cached_t_txt_feats.append(t_txt_feat.cpu())
        
        merged_ref_dataset = MergedReferenceDataset(
            torch.cat(cached_imgs), cached_txts, torch.cat(cached_t_img_feats), torch.cat(cached_t_txt_feats)
        )
        reference_loader = DataLoader(merged_ref_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
        print("Reference dataset loaded and cached.")
        
    except Exception as e:
        print(f"Warning: Failed to load reference dataset ({e}). Distillation will be disabled.")
        reference_loader = None
elif args.iterations == 0:
    print("Skipping reference dataset loading (ITERATIONS = 0).")

# %% [markdown]
# ## 4. 联合微调函数

# %%
def train_joint_model(model, model_pretrain, id_datasets_list, args, processor, ref_loader):
    """
    在多个 ID 数据集上联合微调 CLIP 的视觉编码器，并使用知识蒸馏
    
    Returns:
        dict: 包含训练好的模型和训练历史的字典
    """
    print(f"\n=== Starting Joint Fine-tuning on {len(id_datasets_list)} datasets ===")
    
    history = {
        'iteration': [],
        'total_loss': [],
        'ce_loss': [],
        'fd_loss': [],
        'cd_loss': [],
        'cosine_sim': []
    }
    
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
    
    print("Pre-computing classifier weights...")
    templates = [lambda x: f"a photo of a {x}."]
    dataset_classifiers = []
    for c_names in dataset_class_names:
        w = build_zeroshot_classifier(model, c_names, templates, processor, args.device)
        dataset_classifiers.append(w)

    optimizer, scheduler = get_optimizer(
        model.vision_model.get_params(), args.lr, args.weight_decay, args.iterations
    )
    
    logit_scale = model.logit_scale.detach()
    ema_loss = EMASmooth(0.95)

    # 参考数据迭代器
    ref_iter = iter(ref_loader) if ref_loader else None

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
# ## 5. 辅助函数

# %%
def build_unified_class_names(id_datasets, ood_datasets, args):
    """
    构建统一的类别名称列表：ID类别 + OOD类别
    
    Returns:
        list: 统一的类别名称列表
    """
    unified_class_names = []
    
    # 先添加ID类别
    for d_name in id_datasets:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        unified_class_names.extend(c_names)
    
    # 再添加OOD类别
    for d_name in ood_datasets:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        unified_class_names.extend(c_names)
    
    print(f"Total ID classes: {sum(len(get_xtail_trainloader(root=args.root, dataset_name=d_name, transform_train=None, transform_test=None, num_shots=args.num_shots, batch_size=32)[3]) for d_name in id_datasets)}")
    print(f"Total OOD classes: {sum(len(get_xtail_trainloader(root=args.root, dataset_name=d_name, transform_train=None, transform_test=None, num_shots=args.num_shots, batch_size=32)[3]) for d_name in ood_datasets)}")
    print(f"Total unified classes: {len(unified_class_names)}")
    
    return unified_class_names

# %% [markdown]
# ## 6. 温度系数对齐函数

# %%
def align_softmax_probs(probs_src, probs_ref, target="max_prob"):
    """
    调整 src_probs 的尖锐程度，使其与 ref_probs 一致（通过调整 logits 的幅度）。
    
    参数:
    - probs_src: [N, num_classes]，需要调整的概率分布
    - probs_ref: [N, num_classes]，参考的概率分布（目标尖锐程度）
    - target: "max_prob" 或 "norm"，指定对齐的目标
    返回:
    - alpha: 调整系数（幅度因子）
    - adjusted_probs: [N, num_classes]，调整后的概率分布
    """
    # 1. 逆计算回 logits
    epsilon = 1e-7
    logits_src = torch.log(probs_src + epsilon)
    logits_ref = torch.log(probs_ref + epsilon)
    
    # 将logits转换为numpy进行优化
    logits_src_np = logits_src.detach().cpu().numpy()
    probs_ref_np = probs_ref.detach().cpu().numpy()
    
    # 2. 计算 logits 的幅度因子 (alpha)
    # 使用网格搜索和二分查找优化alpha，避免梯度问题
    def compute_loss_numpy(alpha_val, logits_array, ref_probs_array, target_type="max_prob"):
        """numpy版本的损失计算"""
        adjusted_logits = logits_array * alpha_val
        # 稳定的softmax实现
        adjusted_logits_exp = np.exp(adjusted_logits - np.max(adjusted_logits, axis=1, keepdims=True))
        adjusted_probs = adjusted_logits_exp / np.sum(adjusted_logits_exp, axis=1, keepdims=True)
        
        if target_type == "max_prob":
            # 对齐最大概率值
            return np.sum((adjusted_probs.max(axis=1) - ref_probs_array.max(axis=1)) ** 2)
        elif target_type == "norm":
            # 对齐 L2 范数
            return np.sum((np.linalg.norm(adjusted_probs, axis=1) - np.linalg.norm(ref_probs_array, axis=1)) ** 2)
    
    # 使用二分查找找到最优alpha
    # alpha > 1: 使分布更尖锐（增大logits）
    # alpha < 1: 使分布更平滑（减小logits）
    
    def search_optimal_alpha(logits_np, ref_probs_np, target_type="max_prob"):
        """搜索最优alpha值"""
        # 首先尝试一些离散值
        alpha_candidates = np.linspace(0.1, 50.0, 100)
        losses = np.array([compute_loss_numpy(a, logits_np, ref_probs_np, target_type) for a in alpha_candidates])
        best_idx = np.argmin(losses)
        best_alpha = float(alpha_candidates[best_idx])
        
        # 在最佳值附近进行精细搜索
        alpha_range = np.linspace(max(0.1, best_alpha - 0.5), best_alpha + 0.5, 50)
        losses_fine = np.array([compute_loss_numpy(a, logits_np, ref_probs_np, target_type) for a in alpha_range])
        best_idx_fine = np.argmin(losses_fine)
        optimal_alpha = float(alpha_range[best_idx_fine])
        
        return optimal_alpha
    
    optimal_alpha = search_optimal_alpha(logits_src_np, probs_ref_np, target)
    
    # 3. 使用最优的 alpha 调整 logits
    adjusted_logits = logits_src * optimal_alpha
    adjusted_probs = F.softmax(adjusted_logits, dim=1)
    
    return optimal_alpha, adjusted_probs

# %% [markdown]
# ## 7. 分类器构建函数

# %%
class LowRankQDAClassifier:
    """
    基于 LowRankGaussianDA 的分类器
    
    Args:
        model: CLIP模型
        device: 设备
        temperature: 温度系数，默认1.0
                     当temperature=1时，将自动使用align_softmax_probs推断温度值
    """
    def __init__(self, model, device, temperature=1.0):
        self.model = model
        self.device = device
        self.classifier = None
        self.fitted = False
        self.num_id_classes = 0  # ID类别数量
        self.temperature = temperature
        self.inferred_temperature = None  # 自动推断的温度值
    
    @torch.no_grad()
    def fit(self, all_features, all_labels, zeroshot_classifier=None, zeroshot_class_names=None):
        """
        从预计算的特征训练分类器
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
            zeroshot_classifier: 零样本分类器实例，用于温度推断（可选）
            zeroshot_class_names: 零样本分类器的类别名称列表，用于温度推断（可选）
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
            device=self.device,
            temperature=self.temperature
        )
        
        # 先使用初始temperature构建分类器
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        self.num_id_classes = len(unique_classes)
        print(f"Low-rank QDA 分类器训练完成。训练类别数: {self.num_id_classes}")
        print(f"初始温度系数: {self.temperature:.4f}")
        
        # 如果提供了零样本分类器，则自动推断温度值（无论temperature是否为1）
        if zeroshot_classifier is not None and zeroshot_class_names is not None:
            self._infer_temperature(all_features, zeroshot_classifier, zeroshot_class_names)
    
    @torch.no_grad()
    def predict_proba(self, features, total_classes=None, temperature=None):
        """
        预测概率
        
        Args:
            features: 特征张量 (B, D)
            total_classes: 总类别数（包括ID和OOD），如果为None则只返回ID类别概率
            temperature: 温度系数，如果为None则使用初始化时的temperature值或推断的温度值
        
        Returns:
            torch.Tensor: 预测概率 (B, C)
                - 如果total_classes为None：返回ID类别概率 (B, num_id_classes)
                - 如果total_classes指定：返回扩展概率 (B, total_classes)，OOD类别概率为0
        """
        if not self.fitted:
            raise ValueError("分类器尚未训练！")
        
        # 确定使用的温度值
        if temperature is not None:
            # 明确指定了温度，使用指定的值
            temp = temperature
            print(f"[QDA] 使用显式指定的温度值: {temp:.4f}")
        elif self.inferred_temperature is not None:
            # 如果有自动推断的温度值，使用推断的值
            temp = self.inferred_temperature
            print(f"[QDA] 使用自动推断的温度值: {temp:.4f}")
        else:
            # 使用初始化时设置的温度值
            temp = self.temperature
            print(f"[QDA] 使用初始化设置的温度值: {temp:.4f}")
        
        # 获取ID类别概率（将temperature传递给底层分类器）
        id_probs = self.classifier.predict_proba(features, temperature=temp)
        
        # 如果没有指定总类别数，直接返回ID类别概率
        if total_classes is None:
            return id_probs
        
        # 扩展到完整的标签空间
        batch_size = features.shape[0]
        num_ood_classes = total_classes - self.num_id_classes
        
        # 构建完整的概率矩阵：ID类别 + OOD类别（概率为0）
        if num_ood_classes > 0:
            zeros = torch.zeros(batch_size, num_ood_classes, device=self.device)
            extended_probs = torch.cat([id_probs, zeros], dim=1)
        else:
            extended_probs = id_probs
        
        return extended_probs
    
    def _infer_temperature(self, all_features, zeroshot_classifier, zeroshot_class_names):
        """
        使用align_softmax_probs自动推断温度值
        
        Args:
            all_features: 所有特征 numpy 数组
            zeroshot_classifier: 零样本分类器实例
            zeroshot_class_names: 零样本分类器的类别名称列表
        """
        print(f"\n自动推断 QDA 分类器的温度系数...")
        
        # 转换为torch张量并移到设备
        features_tensor = torch.from_numpy(all_features).float().to(self.device)
        
        # 获取QDA的概率分布（使用temperature=1）
        qda_probs = self.classifier.predict_proba(features_tensor, temperature=1.0)
        
        # 获取零样本的概率分布
        zeroshot_probs = zeroshot_classifier.predict_proba(features_tensor, zeroshot_class_names)
        
        # 只使用前num_id_classes个类别（因为QDA只训练了ID类别）
        zeroshot_probs_id = zeroshot_probs[:, :self.num_id_classes]
        
        # 使用align_softmax_probs对齐概率分布
        inferred_alpha, adjusted_probs = align_softmax_probs(
            qda_probs, zeroshot_probs_id, target="max_prob"
        )
        
        # 将alpha转换为温度系数（alpha是logits的缩放因子，temperature是其倒数）
        self.inferred_temperature = 1.0 / inferred_alpha
        
        print(f"推断的 alpha (logits缩放因子): {inferred_alpha:.4f}")
        print(f"推断的 temperature: {self.inferred_temperature:.4f}")
        print(f"QDA概率分布的尖锐程度已对齐到零样本分类器")

class ZeroShotClassifier:
    """
    零样本分类器
    
    Args:
        model: CLIP模型
        processor: 文本处理器
        device: 设备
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
        num_id_classes: ID类别数量，用于确定标签空间划分
    """
    def __init__(self, logit_cache, alpha=0.5, num_id_classes=None):
        self.logit_cache = logit_cache
        self.alpha = alpha
        self.num_id_classes = num_id_classes
    
    @torch.no_grad()
    def predict_proba(self, features, class_names, dataset_key):
        """
        预测概率，统一处理ID和OOD数据
        
        Args:
            features: 特征张量 (B, D)
            class_names: 统一的类别名称列表（ID + OOD）
            dataset_key: 数据集标识符，用于缓存
            
        Returns:
            torch.Tensor: 预测概率 (B, C)，其中C是总类别数（ID + OOD）
                - 对于ID类别（前num_id_classes）：prob = (1-alpha)*zeroshot + alpha*qda
                - 对于OOD类别（后num_ood_classes）：prob = zeroshot（qda贡献为0）
        """
        # 获取零样本分类器的概率（为所有类别生成概率）
        zeroshot_logits = self.logit_cache.get_zeroshot_logits(features, class_names, dataset_key)
        zeroshot_probs = F.softmax(zeroshot_logits, dim=-1)
        
        # 获取QDA分类器的概率（只对ID类别有概率，OOD类别为0）
        # 直接调用predict_proba，这样会自动使用推断的温度值进行调整
        if self.num_id_classes is not None and self.num_id_classes > 0:
            # 直接从QDA分类器获取概率（已应用温度缩放）
            qda_probs = self.logit_cache.qda_classifier.predict_proba(features, total_classes=len(class_names))
            
            # 分离ID和OOD类别
            id_zeroshot_probs = zeroshot_probs[:, :self.num_id_classes]
            ood_zeroshot_probs = zeroshot_probs[:, self.num_id_classes:]
            
            id_qda_probs = qda_probs[:, :self.num_id_classes]
            
            # ID类别：集成
            id_ensemble_probs = (1 - self.alpha) * id_zeroshot_probs + self.alpha * id_qda_probs
            
            # OOD类别：只使用零样本
            ood_ensemble_probs = ood_zeroshot_probs
            
            # 拼接
            ensemble_probs = torch.cat([id_ensemble_probs, ood_ensemble_probs], dim=1)
        else:
            # 如果没有ID类别，只使用零样本
            ensemble_probs = zeroshot_probs
        
        return ensemble_probs

# %% [markdown]
# ## 6. 可视化函数

# %%
def plot_probability_distributions(
    qda_classifier, zeroshot_classifier, features_cache, labels_cache, args, class_names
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

def evaluate_classifier(classifier, features_cache, labels_cache, args, class_names, dataset_type='id'):
    """
    评估分类器在数据集上的性能
    
    Args:
        classifier: 要评估的分类器
        features_cache: 特征缓存
        labels_cache: 标签缓存
        args: 配置参数
        class_names: 所有类别的名称列表
        dataset_type: 'id' 表示ID数据集，'ood' 表示OOD数据集，'mixed' 表示混合数据集
    
    Returns:
        dict: 包含评估结果的字典
    """
    print("\n评估分类器性能...")
    
    all_preds = []
    all_labels = []
    
    # 计算标签偏移
    dataset_label_offsets = {}
    label_offset = 0
    
    if dataset_type == 'id':
        # ID数据集评估：使用ID标签偏移
        for d_name in args.dataset_sequence:
            if d_name in ID_DATASETS:
                _, _, _, c_names = get_xtail_trainloader(
                    root=args.root, dataset_name=d_name,
                    transform_train=None, transform_test=None,
                    num_shots=args.num_shots, batch_size=32
                )
                dataset_label_offsets[d_name] = label_offset
                label_offset += len(c_names)
                
    elif dataset_type == 'ood':
        # OOD数据集评估：使用OOD标签偏移
        # 计算ID类别总数作为起点
        num_id_classes = 0
        for d_name in ID_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            num_id_classes += len(c_names)
        
        label_offset = num_id_classes
        for d_name in args.dataset_sequence:
            if d_name in OOD_DATASETS:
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
            # QDA分类器只处理ID数据
            if dataset_type != 'id':
                continue
            probs = classifier.predict_proba(feats)
        elif isinstance(classifier, EnsembleClassifier):
            probs = classifier.predict_proba(feats, class_names, d_name)
        else:
            probs = classifier.predict_proba(feats, class_names)
            
        preds = torch.argmax(probs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        
        offset = dataset_label_offsets.get(d_name, 0)
        all_labels.extend((lbls + offset).numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    
    print(f"Accuracy: {accuracy:.4f}")
    return {'accuracy': accuracy}

def evaluate_ensemble_alpha(
    logit_cache, features_cache, labels_cache, args, class_names, alphas, dataset_type='id', num_id_classes=None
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
        dataset_type: 'id' 或 'ood'，指定数据集类型
        num_id_classes: ID类别数量，用于确定标签空间划分
    
    Returns:
        dict: 包含不同 alpha 值的评估结果
    """
    print(f"\n评估不同 alpha 值的集成分类器性能 (dataset_type={dataset_type})...")
    
    results = {}
    
    for alpha in alphas:
        print(f"Evaluating alpha = {alpha:.2f}")
        
        # 修复：传入 num_id_classes 参数，确保集成逻辑正确执行
        ensemble_classifier = EnsembleClassifier(logit_cache, alpha, num_id_classes=num_id_classes)
        result = evaluate_classifier(ensemble_classifier, features_cache, labels_cache, args, class_names, dataset_type)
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

def evaluate_mixed_datasets(classifier, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, num_id_classes):
    """
    评估分类器在混合数据集（ID + OOD）上的性能，真正混合评估
    
    Args:
        classifier: 要评估的分类器
        id_features_cache: ID数据集特征缓存
        id_labels_cache: ID数据集标签缓存
        ood_features_cache: OOD数据集特征缓存
        ood_labels_cache: OOD数据集标签缓存
        args: 配置参数
        unified_class_names: 统一的类别名称列表（ID + OOD）
        num_id_classes: ID类别数量
    
    Returns:
        dict: 包含整体准确度、ID准确度和OOD准确度的结果
    """
    print("\n评估混合数据集性能...")
    
    # 计算ID数据集的标签偏移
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
    
    # 计算OOD数据集的标签偏移
    ood_label_offset = num_id_classes
    ood_dataset_label_offsets = {}
    for d_name in args.dataset_sequence:
        if d_name in OOD_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            ood_dataset_label_offsets[d_name] = ood_label_offset
            ood_label_offset += len(c_names)
    
    # 合并所有特征和标签
    all_features = []
    all_labels = []
    id_labels = []  # 用于计算ID准确度
    ood_labels = []  # 用于计算OOD准确度
    
    # ID数据
    for d_name in id_features_cache:
        feats = id_features_cache[d_name].to(args.device)
        lbls = id_labels_cache[d_name]
        all_features.append(feats)
        
        offset = dataset_label_offsets[d_name]
        adjusted_labels = lbls + offset
        all_labels.append(adjusted_labels)
        id_labels.append(adjusted_labels)
    
    # OOD数据
    for d_name in ood_features_cache:
        feats = ood_features_cache[d_name].to(args.device)
        lbls = ood_labels_cache[d_name]
        
        if isinstance(classifier, LowRankQDAClassifier):
            # QDA分类器不能处理OOD数据，跳过
            continue
        
        all_features.append(feats)
        
        offset = ood_dataset_label_offsets[d_name]
        adjusted_labels = lbls + offset
        all_labels.append(adjusted_labels)
        ood_labels.append(adjusted_labels)
    
    # 拼接所有特征
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # 预测
    if isinstance(classifier, LowRankQDAClassifier):
        probs = classifier.predict_proba(all_features)
    elif isinstance(classifier, EnsembleClassifier):
        # 确保EnsembleClassifier有正确的num_id_classes
        if hasattr(classifier, 'num_id_classes') and classifier.num_id_classes is None:
            classifier.num_id_classes = num_id_classes
        probs = classifier.predict_proba(all_features, unified_class_names, 'mixed')
    else:
        probs = classifier.predict_proba(all_features, unified_class_names)
    
    preds = torch.argmax(probs, dim=1)
    
    # 计算整体准确度
    overall_accuracy = accuracy_score(all_labels.numpy(), preds.cpu().numpy())
    
    # 计算ID准确度
    if id_labels:
        id_labels_tensor = torch.cat(id_labels, dim=0)
        # 对应的预测
        id_preds = preds[:id_labels_tensor.shape[0]]
        id_accuracy = accuracy_score(id_labels_tensor.numpy(), id_preds.cpu().numpy())
    else:
        id_accuracy = 0.0
    
    # 计算OOD准确度
    if ood_labels:
        ood_labels_tensor = torch.cat(ood_labels, dim=0)
        # 对应的预测（在ID标签之后）
        ood_preds = preds[id_labels_tensor.shape[0]:]
        ood_accuracy = accuracy_score(ood_labels_tensor.numpy(), ood_preds.cpu().numpy())
    else:
        ood_accuracy = 0.0
    
    print(f"Overall Accuracy: {overall_accuracy:.4f}")
    print(f"ID Accuracy: {id_accuracy:.4f}")
    print(f"OOD Accuracy: {ood_accuracy:.4f}")
    
    return {
        'overall_accuracy': overall_accuracy,
        'id_accuracy': id_accuracy,
        'ood_accuracy': ood_accuracy
    }

def evaluate_ensemble_alpha_mixed(
    logit_cache, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, num_id_classes, alphas
):
    """
    评估不同 alpha 值对集成分类器在混合数据集上的性能影响
    
    Args:
        logit_cache: LogitCache 实例，提供logit缓存
        id_features_cache: ID数据集特征缓存
        id_labels_cache: ID数据集标签缓存
        ood_features_cache: OOD数据集特征缓存
        ood_labels_cache: OOD数据集标签缓存
        args: 配置参数
        unified_class_names: 统一的类别名称列表（ID + OOD）
        num_id_classes: ID类别数量
        alphas: alpha 值列表
    
    Returns:
        dict: 包含不同 alpha 值的评估结果
    """
    print("\n评估不同 alpha 值的集成分类器在混合数据集上的性能...")
    
    results = {}
    
    for alpha in alphas:
        print(f"Evaluating alpha = {alpha:.2f}")
        
        ensemble_classifier = EnsembleClassifier(logit_cache, alpha, num_id_classes=num_id_classes)
        result = evaluate_mixed_datasets(
            ensemble_classifier, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, 
            args, unified_class_names, num_id_classes
        )
        results[alpha] = result
    
    return results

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

# 构建统一的类别名称列表（ID + OOD）
unified_class_names = build_unified_class_names(ID_DATASETS, OOD_DATASETS, args)

# 计算ID类别数量
num_id_classes = 0
for d_name in ID_DATASETS:
    _, _, _, c_names = get_xtail_trainloader(
        root=args.root, dataset_name=d_name,
        transform_train=None, transform_test=None,
        num_shots=args.num_shots, batch_size=32
    )
    num_id_classes += len(c_names)

print(f"Total number of ID classes: {num_id_classes}")
print(f"Total number of OOD classes: {len(unified_class_names) - num_id_classes}")

# 构建零样本分类器（需要在QDA之前创建，用于温度推断）
zeroshot_classifier = ZeroShotClassifier(model, processor, DEVICE)

# 构建QDA分类器并自动推断温度值
# 方式1: 使用temperature=1.0自动推断温度
# qda_classifier = LowRankQDAClassifier(model, DEVICE, temperature=1.0)
# qda_classifier.fit(all_id_feats, all_id_labels, 
#                  zeroshot_classifier=zeroshot_classifier,
#                  zeroshot_class_names=unified_class_names[:num_id_classes])

# 方式2: 指定初始温度，同时进行温度推断和覆盖
qda_classifier = LowRankQDAClassifier(model, DEVICE, temperature=0.035)
qda_classifier.fit(all_id_feats, all_id_labels)

# 创建logit缓存
logit_cache = LogitCache(qda_classifier, zeroshot_classifier)

# 可视化概率分布（使用ID类别名称）
plot_probability_distributions(
    qda_classifier, zeroshot_classifier, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes]
)

# 评估单个分类器的性能
print("\n=== Evaluating QDA Classifier (ID) ===")
qda_result = evaluate_classifier(qda_classifier, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], dataset_type='id')

print("\n=== Evaluating Zero-shot Classifier (ID) ===")
zeroshot_result_id = evaluate_classifier(zeroshot_classifier, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], dataset_type='id')

print("\n=== Evaluating Zero-shot Classifier (OOD) ===")
zeroshot_result_ood = evaluate_classifier(zeroshot_classifier, ood_features_cache, ood_labels_cache, args, unified_class_names, dataset_type='ood')

# 评估集成分类器的性能
alphas = np.linspace(0, 1, 11)  # 0, 0.1, 0.2, ..., 1.0

# 评估集成分类器在ID数据集上的性能
print("\n=== Evaluating Ensemble Classifier on ID Datasets ===")
ensemble_results_id = evaluate_ensemble_alpha(
    logit_cache, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], alphas, dataset_type='id', num_id_classes=num_id_classes
)

# 评估集成分类器在OOD数据集上的性能（使用统一标签空间）
print("\n=== Evaluating Ensemble Classifier on OOD Datasets ===")
ensemble_results_ood = evaluate_ensemble_alpha(
    logit_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, alphas, dataset_type='ood', num_id_classes=num_id_classes
)

# 评估混合数据集性能（真正混合ID和OOD）
print("\n=== Evaluating Ensemble Classifier on Mixed Datasets ===")
ensemble_results_mixed = evaluate_ensemble_alpha_mixed(
    logit_cache, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, num_id_classes, alphas
)

# 评估零样本分类器在混合数据集上的性能（作为基准）
print("\n=== Evaluating Zero-shot Classifier on Mixed Datasets ===")
zeroshot_result_mixed = evaluate_mixed_datasets(
    zeroshot_classifier, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, 
    args, unified_class_names, num_id_classes
)

# 绘制集成分类器性能曲线
plt.figure(figsize=(12, 6))
id_accuracies = [ensemble_results_id[alpha]['accuracy'] for alpha in alphas]
ood_accuracies = [ensemble_results_ood[alpha]['accuracy'] for alpha in alphas]
mixed_accuracies = [ensemble_results_mixed[alpha]['overall_accuracy'] for alpha in alphas]

plt.plot(alphas, id_accuracies, marker='o', label='ID Dataset Accuracy')
plt.plot(alphas, ood_accuracies, marker='s', label='OOD Dataset Accuracy')
plt.plot(alphas, mixed_accuracies, marker='^', label='Mixed Dataset Accuracy')
plt.axhline(y=qda_result['accuracy'], color='r', linestyle='--', label='QDA Only (ID)')
plt.axhline(y=zeroshot_result_id['accuracy'], color='g', linestyle='--', label='Zero-shot Only (ID)')
plt.axhline(y=zeroshot_result_ood['accuracy'], color='b', linestyle='--', label='Zero-shot Only (OOD)')

plt.xlabel('Alpha (QDA Weight)')
plt.ylabel('Accuracy')
plt.title('Ensemble Classifier Performance vs. Alpha (ID vs. OOD vs. Mixed)')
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
# 综合性能分析图：展示不同 Alpha 值下各数据集的性能表现
plt.figure(figsize=(16, 10))

# 绘制各数据集的准确率曲线
id_accuracies = [ensemble_results_id[alpha]['accuracy'] for alpha in alphas]
ood_accuracies = [ensemble_results_ood[alpha]['accuracy'] for alpha in alphas]
mixed_overall_accuracies = [ensemble_results_mixed[alpha]['overall_accuracy'] for alpha in alphas]

plt.plot(alphas, id_accuracies, marker='o', linewidth=2, markersize=8, 
         color='#1f77b4', label='ID Dataset Accuracy')
plt.plot(alphas, ood_accuracies, marker='s', linewidth=2, markersize=8, 
         color='#d62728', label='OOD Dataset Accuracy')
plt.plot(alphas, mixed_overall_accuracies, marker='^', linewidth=2, markersize=8, 
         color='#2ca02c', label='Mixed Dataset Accuracy (Overall)')

# 添加基准线
plt.axhline(y=float(qda_result['accuracy']), color='#1f77b4', linestyle='--', 
             linewidth=2, alpha=0.6, label=f'QDA Only (ID): {qda_result["accuracy"]:.4f}')
plt.axhline(y=float(zeroshot_result_id['accuracy']), color='#2ca02c', linestyle='--', 
             linewidth=2, alpha=0.6, label=f'Zero-shot Only (ID): {zeroshot_result_id["accuracy"]:.4f}')
plt.axhline(y=float(zeroshot_result_ood['accuracy']), color='#d62728', linestyle='--', 
             linewidth=2, alpha=0.6, label=f'Zero-shot Only (OOD): {zeroshot_result_ood["accuracy"]:.4f}')
plt.axhline(y=float(zeroshot_result_mixed['overall_accuracy']), color='#9467bd', linestyle='--', 
             linewidth=2, alpha=0.6, label=f'Zero-shot Only (Mixed): {zeroshot_result_mixed["overall_accuracy"]:.4f}')

# 标记最佳 Alpha
plt.axvline(x=best_alpha, color='#ff7f0e', linestyle=':', linewidth=2, alpha=0.8,
             label=f'Best Alpha: {best_alpha:.2f}')

# 计算并标注性能改进
best_id_acc = ensemble_results_id[best_alpha]['accuracy']
best_ood_acc = ensemble_results_ood[best_alpha]['accuracy']
id_improvement = (best_id_acc - zeroshot_result_id['accuracy']) / zeroshot_result_id['accuracy'] * 100
ood_drop = (zeroshot_result_ood['accuracy'] - best_ood_acc) / zeroshot_result_ood['accuracy'] * 100

# 在图表上添加性能标注
plt.annotate(
    f'Best Alpha: {best_alpha:.2f}\n'
    f'ID: {best_id_acc:.4f} ({id_improvement:+.1f}%)\n'
    f'OOD: {best_ood_acc:.4f} ({ood_drop:+.1f}%)',
    xy=(best_alpha, best_id_acc),
    xytext=(best_alpha + 0.1, best_id_acc),
    fontsize=11,
    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
)

# 设置图表属性
plt.xlabel('Alpha (QDA Weight)', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy', fontsize=14, fontweight='bold')
plt.title('Comprehensive Performance Analysis: Ensemble Classifier vs. Alpha', 
          fontsize=16, fontweight='bold', pad=20)
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=11, framealpha=0.9)
plt.grid(True, alpha=0.3, linestyle='--')
plt.xlim(-0.05, 1.05)
plt.ylim(min(min(id_accuracies), min(ood_accuracies)) - 0.02, 1.02)

# 添加文本说明
plt.text(0.02, 0.98, 
         f'Zero-shot Baselines:\n'
         f'  ID: {zeroshot_result_id["accuracy"]:.4f}\n'
         f'  OOD: {zeroshot_result_ood["accuracy"]:.4f}\n\n'
         f'QDA Only (ID): {qda_result["accuracy"]:.4f}\n\n'
         f'Best Alpha: {best_alpha:.2f}\n'
         f'  ID: {best_id_acc:.4f} ({id_improvement:+.1f}% vs Zero-shot)\n'
         f'  OOD: {best_ood_acc:.4f} ({ood_drop:+.1f}% vs Zero-shot)',
         transform=plt.gca().transAxes,
         fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.show()

# 保存结果到文件
import json
results_to_save = {
    'qda_result': qda_result,
    'zeroshot_result_id': zeroshot_result_id,
    'zeroshot_result_ood': zeroshot_result_ood,
    'zeroshot_result_mixed': zeroshot_result_mixed,
    'best_alpha': float(best_alpha),
    'best_accuracy_id': float(best_accuracy_id),
    'best_accuracy_ood': float(best_accuracy_ood),
    'ensemble_results_id': {str(k): v for k, v in ensemble_results_id.items()},
    'ensemble_results_ood': {str(k): v for k, v in ensemble_results_ood.items()},
    'ensemble_results_mixed': {str(k): {
        'overall_accuracy': float(v['overall_accuracy']),
        'id_accuracy': float(v['id_accuracy']),
        'ood_accuracy': float(v['ood_accuracy'])
    } for k, v in ensemble_results_mixed.items()}
}

with open('ensemble_classifier_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_to_save, f, ensure_ascii=False, indent=4)

print("\n结果已保存到 'ensemble_classifier_results.json'")

# %%
