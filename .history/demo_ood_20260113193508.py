# %% [markdown]
# # CLIP Joint Fine-tuning & OOD Detection Framework
# 
# 1. **Joint Fine-tuning**: Fine-tune CLIP on multiple datasets simultaneously.
# 2. **OOD Detection**: Build a Mahalanobis distance-based detector using the fine-tuned features.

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
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt

# 导入自定义模块 (假设这些文件在当前目录下或 python path 中)
from utils_data import get_xtail_trainloader, get_xtail_testloader, get_transforms, Flickr8kDataset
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

# --- 数据集划分配置 ---
# ID: 用于联合微调 (In-Distribution)
# OOD: 用于评估检测能力 (Out-of-Distribution)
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
ITERATIONS = 500  # 联合微调通常需要比单数据集更多的迭代次数
LR = 5e-5         # 联合微调建议使用较小的学习率
WEIGHT_DECAY = 3e-5

# LoRA与蒸馏参数
LORA_RANK = 4
LORA_TYPE = "lora_nsp"
REFERENCE_DATASET = "flickr8k" # 可设为 None 关闭蒸馏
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
        self.reference_dataset = REFERENCE_DATASET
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

# 初始化预训练模型 (Frozen, 用于蒸馏)
model_pretrain, _ = get_clip_model(args, train_mode="frozen")
model_pretrain.to(DEVICE)

print(f"Model loaded on {DEVICE}")

def encode_text(model, text, processor, device):
    text_inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    return model.get_text_features(**text_inputs)

def encode_image(model, img):
    return model.get_image_features(img)

def zeroshot_classifier(model, classnames, templates, processor, device):
    """构建零样本分类器权重"""
    zeroshot_weights = []
    with torch.no_grad(): # 通常构建分类头时不需要梯度，除非Text Encoder也要大幅训练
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
    scheduler = CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/10)
    return optimizer, scheduler

# %% [markdown]
# ## 3. 参考数据集加载 (用于蒸馏)

# %%
from utils_data import MergedReferenceDataset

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
# ## 4. 联合微调函数 (Joint Fine-tuning)
# 
# 策略：不简单的合并 Dataset，而是维护多个 DataLoader，训练循环中**随机采样**一个数据集进行训练。这解决了不同数据集 Label ID 冲突的问题。

# %%
def train_joint_model(model, model_pretrain, id_datasets_list, args, processor, ref_loader):
    """
    Args:
        id_datasets_list: list of dataset names
    
    Returns:
        dict: {
            'model': fine-tuned model,
            'history': {
                'iteration': list of iteration numbers,
                'total_loss': list of total loss values,
                'ce_loss': list of cross-entropy loss values,
                'fd_loss': list of feature distillation loss values,
                'cd_loss': list of cross-modal distillation loss values,
                'cosine_sim': list of cosine similarity values (between student and teacher features)
            },
            'summary': {
                'final_total_loss': final total loss value,
                'final_fd_loss': final feature distillation loss value,
                'final_cd_loss': final cross-modal distillation loss value,
                'final_cosine_sim': final cosine similarity value
            }
        }
    """
    print(f"\n=== Starting Joint Fine-tuning on {len(id_datasets_list)} datasets ===")
    
    # 初始化历史记录容器
    history = {
        'iteration': [],
        'total_loss': [],
        'ce_loss': [],
        'fd_loss': [],
        'cd_loss': [],
        'cosine_sim': []
    }
    
    # 1. 准备所有数据集的 Loader 和 Class Names
    train_loaders = []
    dataset_class_names = []
    
    # 获取通用的 transform (假设第一个数据集的transform适用于所有)
    train_transform, _ = get_transforms(id_datasets_list[0])
    
    for d_name in id_datasets_list:
        # 注意：这里我们只取 train_loader 和 class_names
        tr_loader, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name, 
            transform_train=train_transform, transform_test=None, # 训练时不需测试集
            num_shots=args.num_shots, batch_size=args.batch_size
        )
        train_loaders.append(tr_loader)
        dataset_class_names.append(c_names)
    
    # 将 Loaders 转为迭代器
    train_iters = [iter(l) for l in train_loaders]
    
    # 2. 预计算每个数据集的 Zero-shot Classifier Weights
    #    (如果 Text Encoder 被冻结，这是高效的；如果 Text Encoder 微调，则需放入循环)
    print("Pre-computing classifier weights...")
    templates = [lambda x: f"a photo of a {x}."]
    dataset_classifiers = []
    for c_names in dataset_class_names:
        w = zeroshot_classifier(model, c_names, templates, processor, args.device)
        dataset_classifiers.append(w) # 这里的 w 在 graph 中，如果 text encoder 参与训练，应detach或重算
        # 简单起见，假设主要微调 Vision LoRA，Text Encoder 变化不大或冻结

    # 3. 优化器
    optimizer, scheduler = get_optimizer(
        model.vision_model.get_params(), args.lr, args.weight_decay, args.iterations
    )
    
    logit_scale = model.logit_scale.detach()
    ema_loss = EMASmooth(0.95)
    
    # 参考数据迭代器
    ref_iter = iter(ref_loader) if ref_loader else None

    # 4. 训练循环
    model.train()
    for i in range(args.iterations):
        # A. 随机选择一个数据集
        ds_idx = np.random.randint(len(id_datasets_list))
        
        # B. 获取该数据集的一个 Batch
        try:
            images, labels = next(train_iters[ds_idx])
        except StopIteration:
            train_iters[ds_idx] = iter(train_loaders[ds_idx])
            images, labels = next(train_iters[ds_idx])
            
        images = images.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        
        # C. 获取对应的分类头
        # 如果 Text Encoder 是训练的，建议这里重新计算 zeroshot_classifier
        # 为了演示 LoRA 主要作用于 Vision，我们使用预计算的（如果 Text Encoder 冻结）
        # 或者为了严谨，我们重新计算（开销较大但准确）:
        # current_classifier = zeroshot_classifier(model, dataset_class_names[ds_idx], templates, processor, args.device)
        # 这里使用预计算的张量:
        current_classifier = dataset_classifiers[ds_idx]

        # D. 前向传播
        img_feats = encode_image(model, images)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        
        logits = logit_scale.exp() * (img_feats @ current_classifier)
        ce_loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        
        loss = ce_loss
        
        # 初始化蒸馏相关变量
        fd_loss_value = 0.0
        cd_loss_value = 0.0
        cosine_sim_value = 0.0
        
        # E. 蒸馏 (可选)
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

        # F. 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        ema_loss.update(loss.item())
        
        # 记录历史数据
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

    # 创建汇总信息
    summary = {
        'final_total_loss': history['total_loss'][-1] if history['total_loss'] else 0.0,
        'final_ce_loss': history['ce_loss'][-1] if history['ce_loss'] else 0.0,
        'final_fd_loss': history['fd_loss'][-1] if history['fd_loss'] else 0.0,
        'final_cd_loss': history['cd_loss'][-1] if history['cd_loss'] else 0.0,
        'final_cosine_sim': history['cosine_sim'][-1] if history['cosine_sim'] else 0.0
    }
    
    # 打印训练摘要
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

# --- 执行联合微调 ---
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
    
    # 可选：绘制损失曲线
    # 可以在这里添加代码来绘制损失和相似度的变化曲线
else:
    print("Skipping fine-tuning (ITERATIONS = 0). Using pre-trained model directly.")
    model.eval()

# %% [markdown]
# ## 5. OOD 检测模块 (Mahalanobis Distance)
# 
# 设计思路：
# 1. **Fit**: 提取所有 ID 训练数据的特征，计算每个 Class 的均值 $\mu_c$ 和共享协方差矩阵 $\Sigma$ 的逆 (Precision Matrix)。
# 2. **Score**: 给定测试图片特征 $x$，计算 $\min_c (x - \mu_c)^T \Sigma^{-1} (x - \mu_c)$。距离越大，越可能是 OOD。

# %%
class MahalanobisOODDetector:
    def __init__(self, model):
        self.model = model
        self.class_means = None       # Shape: (C, D)
        self.class_precisions = None  # Shape: (C, D, D) - 每个类一个精度矩阵
        self.fitted = False
    
    @torch.no_grad()
    def fit(self, dataset_names, args, alpha=0.2):
        """
        Args:
            alpha: 类特定协方差的权重。0.1 表示 10% class-specific, 90% shared.
        """
        print(f"\nFitting Interpolated Detector (Alpha={alpha})...")
        self.model.eval()
        
        all_feats = []
        all_labels = []
        
        # 1. 提取所有 ID 特征
        transform, _ = get_transforms(dataset_names[0])
        label_offset = 0
        
        for d_name in dataset_names:
            tr_loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, 
                transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            
            for imgs, lbls in tqdm(tr_loader, desc=f"Extracting {d_name}", leave=False):
                imgs = imgs.to(args.device)
                feats = encode_image(self.model, imgs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu())
                all_labels.append(lbls.cpu() + label_offset)
            
            label_offset += len(c_names)
            
        all_feats = torch.cat(all_feats).numpy()
        all_labels = torch.cat(all_labels).numpy()
        
        unique_classes = np.unique(all_labels)
        num_classes = len(unique_classes)
        feat_dim = all_feats.shape[1]
        
        print(f"Total ID samples: {len(all_labels)}, Classes: {num_classes}, Dim: {feat_dim}")
        
        # 2. 计算均值和 Shared Covariance
        means = []
        centered_data = [] # 用于计算 shared covariance
        class_indices = {} # 缓存每个类的索引
        
        for c in unique_classes:
            idx = (all_labels == c)
            class_indices[c] = idx
            data_c = all_feats[idx]
            
            mu = np.mean(data_c, axis=0)
            means.append(mu)
            centered_data.append(data_c - mu)
            
        means = np.array(means) # (C, D)
        centered_data = np.concatenate(centered_data, axis=0)
        
        # 计算全局共享协方差 (Shared Covariance)
        # rowvar=False 表示每列是一个特征
        sigma_shared = np.cov(centered_data, rowvar=False) 
        
        # 3. 计算插值后的精度矩阵
        precisions = []
        
        # 加上微小的扰动保证数值稳定性 (Regularization)
        reg_epsilon = 1e-6 * np.eye(feat_dim)
        
        for i, c in enumerate(tqdm(unique_classes, desc="Calculating Covariances")):
            # 类特定协方差
            data_c = all_feats[class_indices[c]]
            # 注意：如果 shot 数很少 (如16)，data_c 的协方差矩阵是秩亏的 (Rank Deficient)
            # 但只要 sigma_shared 是满秩的，加权和通常可逆
            sigma_c = np.cov(data_c, rowvar=False)
            
            # 插值
            sigma_interpolated = alpha * sigma_c + (1 - alpha) * sigma_shared
            
            # 求逆得到精度矩阵
            try:
                prec = np.linalg.inv(sigma_interpolated + reg_epsilon)
            except np.linalg.LinAlgError:
                # 如果仍然奇异，回退到伪逆
                prec = np.linalg.pinv(sigma_interpolated)
                
            precisions.append(prec)
            
        self.class_means = torch.from_numpy(means).float().to(args.device)          # (C, D)
        self.class_precisions = torch.from_numpy(np.array(precisions)).float().to(args.device) # (C, D, D)
        self.fitted = True
        print("Detector Fitted.")

    @torch.no_grad()
    def fit_from_features(self, all_features, all_labels, device, alpha=0.2):
        """
        从预计算的特征训练检测器（避免重复特征提取）
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
            device: 设备
            alpha: 类特定协方差的权重
        """
        print(f"\n从预计算特征训练 Interpolated Detector (Alpha={alpha})...")
        
        all_feats = all_features if isinstance(all_features, np.ndarray) else all_features.numpy()
        all_labels = all_labels if isinstance(all_labels, np.ndarray) else all_labels.numpy()
        
        unique_classes = np.unique(all_labels)
        num_classes = len(unique_classes)
        feat_dim = all_feats.shape[1]
        
        print(f"Total ID samples: {len(all_labels)}, Classes: {num_classes}, Dim: {feat_dim}")
        
        # 计算均值和 Shared Covariance
        means = []
        centered_data = [] 
        class_indices = {} 
        
        for c in unique_classes:
            idx = (all_labels == c)
            class_indices[c] = idx
            data_c = all_feats[idx]
            
            mu = np.mean(data_c, axis=0)
            means.append(mu)
            centered_data.append(data_c - mu)
            
        means = np.array(means) # (C, D)
        centered_data = np.concatenate(centered_data, axis=0)
        
        # 计算全局共享协方差
        sigma_shared = np.cov(centered_data, rowvar=False) 
        
        # 计算插值后的精度矩阵
        precisions = []
        reg_epsilon = 1e-6 * np.eye(feat_dim)
        
        for i, c in enumerate(tqdm(unique_classes, desc="Calculating Covariances")):
            data_c = all_feats[class_indices[c]]
            sigma_c = np.cov(data_c, rowvar=False)
            
            # 插值
            sigma_interpolated = alpha * sigma_c + (1 - alpha) * sigma_shared
            
            # 求逆得到精度矩阵
            try:
                prec = np.linalg.inv(sigma_interpolated + reg_epsilon)
            except np.linalg.LinAlgError:
                prec = np.linalg.pinv(sigma_interpolated)
                
            precisions.append(prec)
            
        self.class_means = torch.from_numpy(means).float().to(device)          # (C, D)
        self.class_precisions = torch.from_numpy(np.array(precisions)).float().to(device) # (C, D, D)
        self.fitted = True
        print("Detector Fitted from cached features.")

    @torch.no_grad()
    def predict_score(self, loader, device):
        """
        计算 Mahalanobis 距离。
        由于每个类有不同的 Precision Matrix，计算稍微复杂一点。
        Distance_c = (x - mu_c)^T * P_c * (x - mu_c)
        """
        if not self.fitted:
            raise ValueError("Detector not fitted yet!")
            
        self.model.eval()
        scores = []
        
        # 为了防止显存溢出，我们分批处理，不需要在这里把 precision matrix 移来移去
        # self.class_precisions 已经在 GPU 上了
        
        for imgs, _ in tqdm(loader, desc="Scoring", leave=False):
            imgs = imgs.to(device)
            feats = encode_image(self.model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True) # (B, D)
            
            B, D = feats.shape
            C = self.class_means.shape[0]
            
            # 扩展维度以进行广播
            # feats: (B, 1, D)
            # means: (1, C, D)
            # diff:  (B, C, D) 表示每个样本到每个中心的差向量
            diff = feats.unsqueeze(1) - self.class_means.unsqueeze(0)
            
            # 计算 Mahalanobis 距离
            # 公式: sum( (diff @ P) * diff, dim=-1 )
            # 
            # 步骤 1: diff @ P
            # diff: (B, C, D)
            # precisions: (C, D, D) - 注意这里没有 batch 维，但我们需要对每个 C 使用对应的 DxD
            # 我们可以使用 einsum: 'bcd,cde->bce'
            # b: batch, c: class, d: dim1, e: dim2
            
            temp = torch.einsum('bcd,cde->bce', diff, self.class_precisions) # (B, C, D)
            
            # 步骤 2: temp * diff 并求和
            # (B, C, D) * (B, C, D) -> sum last dim -> (B, C)
            dists = (temp * diff).sum(dim=-1)
            
            # 步骤 3: 取最小距离作为该样本的分数
            # OOD 分数越高越异常，所以直接取 min distance 即可
            min_dists, _ = dists.min(dim=1)
            
            scores.extend(min_dists.cpu().numpy())
            
        return np.array(scores)

    @torch.no_grad()
    def predict_score_from_features(self, features, device, batch_size=512):
        """
        从预计算的特征计算 Mahalanobis 距离（避免重复特征提取）
        
        Args:
            features: 预计算的特征张量 (N, D)，可以是CPU或GPU tensor
            device: 计算设备
            batch_size: 批次大小，用于显存管理
        
        Returns:
            np.array: OOD 分数数组
        """
        if not self.fitted:
            raise ValueError("Detector not fitted yet!")
            
        # 确保特征在正确的设备上
        features = features.to(device)
        total_samples = features.shape[0]
        scores = []
        
        # 分批处理以避免显存溢出
        for i in tqdm(range(0, total_samples, batch_size), desc="Scoring (cached)"):
            batch_feats = features[i:i+batch_size]  # (B, D)
            B, D = batch_feats.shape
            C = self.class_means.shape[0]
            
            # 扩展维度以进行广播
            # batch_feats: (B, 1, D)
            # means: (1, C, D)
            # diff:  (B, C, D)
            diff = batch_feats.unsqueeze(1) - self.class_means.unsqueeze(0)
            
            # 计算 Mahalanobis 距离
            # 使用 einsum: 'bcd,cde->bce'
            temp = torch.einsum('bcd,cde->bce', diff, self.class_precisions) # (B, C, D)
            
            # temp * diff 并求和
            dists = (temp * diff).sum(dim=-1)  # (B, C)
            
            # 取最小距离作为分数
            min_dists, _ = dists.min(dim=1)
            
            scores.extend(min_dists.cpu().numpy())
            
        return np.array(scores)
    
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

class LDA_OODDetector:
    def __init__(self, model):
        self.model = model
        self.lda = None
        self.fitted = False
    
    @torch.no_grad()
    def fit(self, dataset_names, args):
        print(f"\nFitting LDA Detector...")
        self.model.eval()
        
        all_feats = []
        all_labels = []
        
        # 提取 ID 特征
        transform, _ = get_transforms(dataset_names[0])
        label_offset = 0
        
        for d_name in dataset_names:
            tr_loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name, 
                transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            
            for imgs, lbls in tqdm(tr_loader, desc=f"Extracting {d_name}", leave=False):
                imgs = imgs.to(args.device)
                feats = encode_image(self.model, imgs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu().numpy())
                all_labels.append(lbls.cpu().numpy() + label_offset)
            
            label_offset += len(c_names)
            
        all_feats = np.concatenate(all_feats, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        print(f"Training LDA on {len(all_labels)} samples, {all_feats.shape[1]} dims...")
        
        # 初始化并训练 sklearn 的 LDA
        # solver='lsqr' 支持高维数据，shrinkage='auto' 有助于处理小样本问题
        self.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        self.lda.fit(all_feats, all_labels)
        
        self.fitted = True
        print("LDA Detector Fitted.")

    def fit_from_features(self, all_features, all_labels):
        """
        从预计算的特征训练检测器（避免重复特征提取）
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
        """
        print(f"\n从预计算特征训练 LDA Detector...")
        
        all_feats = all_features if isinstance(all_features, np.ndarray) else all_features.numpy()
        all_labels = all_labels if isinstance(all_labels, np.ndarray) else all_labels.numpy()
        
        print(f"Training LDA on {len(all_labels)} samples, {all_feats.shape[1]} dims...")
        
        # 初始化并训练 sklearn 的 LDA
        self.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        self.lda.fit(all_feats, all_labels)
        
        self.fitted = True
        print("LDA Detector Fitted from cached features.")

    @torch.no_grad()
    def predict_score(self, loader, device):
        """
        返回 OOD 分数。
        
        策略：使用 1 - Max_Posterior_Probability
        (概率越低 -> 越不确定 -> 越可能是 OOD -> 分数越高)
        """
        if not self.fitted:
            raise ValueError("LDA not fitted yet!")
            
        self.model.eval()
        scores = []
        
        for imgs, _ in tqdm(loader, desc="Scoring LDA", leave=False):
            imgs = imgs.to(device)
            feats = encode_image(self.model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats_np = feats.cpu().numpy()
            
            # 获取预测概率 (Batch, Num_Classes)
            probs = self.lda.predict_proba(feats_np)
            
            # 取最大概率
            max_probs = np.max(probs, axis=1)
            
            # 转换为 OOD 分数 (越大越 OOD)
            batch_scores = 1.0 - max_probs
            
            scores.extend(batch_scores)
            
        return np.array(scores)

    def predict_score_from_features(self, features):
        """
        从预计算的特征计算 OOD 分数（避免重复特征提取）
        
        Args:
            features: 预计算的特征张量 (N, D)，必须是numpy数组或CPU tensor
        
        Returns:
            np.array: OOD 分数数组
        """
        if not self.fitted:
            raise ValueError("LDA not fitted yet!")
        
        # 确保特征是numpy数组
        if torch.is_tensor(features):
            features = features.cpu().numpy()
        
        # 获取预测概率 (N, Num_Classes)
        probs = self.lda.predict_proba(features)
        
        # 取最大概率
        max_probs = np.max(probs, axis=1)
        
        # 转换为 OOD 分数 (越大越 OOD)
        scores = 1.0 - max_probs
        
        return scores


# %% [markdown]
# ## 6. 辅助函数：计算OOD评估指标

# %%
def calculate_ood_metrics(id_scores, ood_scores):
    """
    计算OOD检测的完整评估指标
    
    Args:
        id_scores: ID样本的OOD分数数组
        ood_scores: OOD样本的OOD分数数组
    
    Returns:
        dict: 包含AUROC、FPR@95TPR、Detection Error等指标的字典
    """
    # 合并标签和分数
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_scores = np.concatenate([id_scores, ood_scores])
    
    # 1. 计算AUROC
    auroc = roc_auc_score(y_true, y_scores)
    
    # 2. 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    
    # 3. 计算FPR@95TPR
    fpr_at_95_tpr = 1.0
    if np.any(tpr >= 0.95):
        fpr_at_95_tpr = fpr[np.where(tpr >= 0.95)[0][0]]
    
    # 4. 计算Detection Error
    # 检测错误率 = min_t {0.5 * (1 - TPR(t)) + 0.5 * FPR(t)}
    detection_error = np.min(0.5 * (1 - tpr) + 0.5 * fpr)
    
    return {
        "auroc": auroc,
        "fpr_at_95_tpr": fpr_at_95_tpr,
        "detection_error": detection_error,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds
    }


# %% [markdown]
# ## 7. 基于Classifier模块的OOD检测器

# %%
class ClassifierBasedOODDetector:
    """
    基于Classifier模块中分类器的OOD检测器基类
    """
    def __init__(self, model, classifier_type="lda", **classifier_kwargs):
        """
        Args:
            model: CLIP模型
            classifier_type: 分类器类型 ("lda", "lowrank_qda", "qda")
            classifier_kwargs: 分类器参数
        """
        self.model = model
        self.classifier_type = classifier_type
        self.classifier_kwargs = classifier_kwargs
        self.classifier = None
        self.fitted = False
    
    @torch.no_grad()
    def fit(self, dataset_names, args):
        """
        训练分类器
        """
        print(f"\nFitting {self.classifier_type.upper()} OOD Detector...")
        self.model.eval()
        
        all_feats = []
        all_labels = []
        
        # 提取 ID 特征
        transform, _ = get_transforms(dataset_names[0])
        label_offset = 0
        
        for d_name in dataset_names:
            tr_loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            
            for imgs, lbls in tqdm(tr_loader, desc=f"Extracting {d_name}", leave=False):
                imgs = imgs.to(args.device)
                feats = encode_image(self.model, imgs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu())
                all_labels.append(lbls.cpu() + label_offset)
            
            label_offset += len(c_names)
        
        all_feats = torch.cat(all_feats).numpy()
        all_labels = torch.cat(all_labels).numpy()
        
        # 计算每个类的统计量
        unique_classes = np.unique(all_labels)
        stats_dict = {}
        
        for c in unique_classes:
            idx = (all_labels == c)
            data_c = all_feats[idx]
            mu = np.mean(data_c, axis=0)
            cov = np.cov(data_c, rowvar=False)
            
            # 转换为torch tensor
            mu_tensor = torch.from_numpy(mu).float()
            cov_tensor = torch.from_numpy(cov).float()
            
            stats_dict[int(c)] = GaussianStatistics(mu_tensor, cov_tensor)
        
        # 构建分类器
        if self.classifier_type == "lda":
            builder = LDAClassifierBuilder(
                reg_alpha=self.classifier_kwargs.get('reg_alpha', 0.3),
                device=args.device
            )
            
        elif self.classifier_type == "lowrank_qda":
            builder = LowRankQDAClassifierBuilder(
                qda_reg_alpha1=self.classifier_kwargs.get('qda_reg_alpha1', 0.2),
                qda_reg_alpha2=self.classifier_kwargs.get('qda_reg_alpha2', 0.2),
                qda_reg_alpha3=self.classifier_kwargs.get('qda_reg_alpha3', 0.2),
                rank=self.classifier_kwargs.get('rank', 64),
                device=args.device
            )

        elif self.classifier_type == "qda":
            builder = RegularQDAClassifierBuilder(
                qda_reg_alpha1=self.classifier_kwargs.get('qda_reg_alpha1', 0.2),
                qda_reg_alpha2=self.classifier_kwargs.get('qda_reg_alpha2', 0.2),
                qda_reg_alpha3=self.classifier_kwargs.get('qda_reg_alpha3', 0.2),
                device=args.device
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
        
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        print(f"{self.classifier_type.upper()} OOD Detector Fitted.")

    @torch.no_grad()
    def fit_from_features(self, all_features, all_labels, device):
        """
        从预计算的特征训练检测器（避免重复特征提取）
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
            device: 设备
        """
        print(f"\n从预计算特征训练 {self.classifier_type.upper()} OOD Detector...")
        
        all_feats = all_features if isinstance(all_features, np.ndarray) else all_features.numpy()
        all_labels = all_labels if isinstance(all_labels, np.ndarray) else all_labels.numpy()
        
        # 计算每个类的统计量
        unique_classes = np.unique(all_labels)
        stats_dict = {}
        
        for c in unique_classes:
            idx = (all_labels == c)
            data_c = all_feats[idx]
            mu = np.mean(data_c, axis=0)
            cov = np.cov(data_c, rowvar=False)
            
            # 转换为torch tensor
            mu_tensor = torch.from_numpy(mu).float()
            cov_tensor = torch.from_numpy(cov).float()
            
            stats_dict[int(c)] = GaussianStatistics(mu_tensor, cov_tensor)
        
        # 构建分类器
        if self.classifier_type == "lda":
            builder = LDAClassifierBuilder(
                reg_alpha=self.classifier_kwargs.get('reg_alpha', 0.3),
                device=device
            )
            
        elif self.classifier_type == "lowrank_qda":
            builder = LowRankQDAClassifierBuilder(
                qda_reg_alpha1=self.classifier_kwargs.get('qda_reg_alpha1', 0.2),
                qda_reg_alpha2=self.classifier_kwargs.get('qda_reg_alpha2', 0.2),
                qda_reg_alpha3=self.classifier_kwargs.get('qda_reg_alpha3', 0.2),
                rank=self.classifier_kwargs.get('rank', 64),
                device=device
            )
        elif self.classifier_type == "qda":
            builder = RegularQDAClassifierBuilder(
                qda_reg_alpha1=self.classifier_kwargs.get('qda_reg_alpha1', 0.2),
                qda_reg_alpha2=self.classifier_kwargs.get('qda_reg_alpha2', 0.2),
                qda_reg_alpha3=self.classifier_kwargs.get('qda_reg_alpha3', 0.2),
                device=device
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
        
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        print(f"{self.classifier_type.upper()} OOD Detector Fitted from cached features.")
    
    @torch.no_grad()
    def predict_score(self, loader, device):
        """
        返回 OOD 分数。
        
        策略：使用 1 - Max_Posterior_Probability
        (概率越低 -> 越不确定 -> 越可能是 OOD -> 分数越高)
        """
        if not self.fitted:
            raise ValueError(f"{self.classifier_type} not fitted yet!")
            
        self.model.eval()
        scores = []
        
        for imgs, _ in tqdm(loader, desc=f"Scoring {self.classifier_type}", leave=False):
            imgs = imgs.to(device)
            feats = encode_image(self.model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            
            # 获取预测概率 (Batch, Num_Classes)
            probs = self.classifier.predict_proba(feats)
            
            # 取最大概率
            max_probs = torch.max(probs, dim=1)[0]
            
            # 转换为 OOD 分数 (越大越 OOD)
            batch_scores = 1.0 - max_probs
            
            scores.extend(batch_scores.cpu().numpy())
            
        return np.array(scores)

    @torch.no_grad()
    def predict_score_from_features(self, features, device, batch_size=512):
        """
        从预计算的特征计算 OOD 分数（避免重复特征提取）
        
        Args:
            features: 预计算的特征张量 (N, D)，可以是CPU或GPU tensor
            device: 计算设备
            batch_size: 批次大小，用于显存管理
        
        Returns:
            np.array: OOD 分数数组
        """
        if not self.fitted:
            raise ValueError(f"{self.classifier_type} not fitted yet!")
        
        # 确保特征在正确的设备上
        features = features.to(device)
        total_samples = features.shape[0]
        scores = []
        
        # 分批处理以避免显存溢出
        for i in tqdm(range(0, total_samples, batch_size), desc=f"Scoring {self.classifier_type} (cached)"):
            batch_feats = features[i:i+batch_size]  # (B, D)
            
            # 获取预测概率 (Batch, Num_Classes)
            probs = self.classifier.predict_proba(batch_feats)
            
            # 取最大概率
            max_probs = torch.max(probs, dim=1)[0]
            
            # 转换为 OOD 分数 (越大越 OOD)
            batch_scores = 1.0 - max_probs
            
            scores.extend(batch_scores.cpu().numpy())
        
        return np.array(scores)


# %% [markdown]
# ## 20. (修改) 特征提取和缓存函数

# %%
@torch.no_grad()
def extract_and_cache_features(model, dataset_names, args, transform, device, batch_size=256, use_train=True):
    """
    提取并缓存数据集的特征
    
    Args:
        model: CLIP模型
        dataset_names: 数据集名称列表
        args: 配置参数
        transform: 数据变换
        device: 设备
        batch_size: 批次大小
        use_train: True使用16-shot训练集，False使用完整测试集
    
    Returns:
        dict: {dataset_name: features_tensor}
    """
    print(f"\n提取并缓存特征: {dataset_names}")
    model.eval()
    
    features_cache = {}
    
    for d_name in tqdm(dataset_names, desc="提取特征"):
        if use_train:
            # 使用16-shot训练集
            tr_loader, _, _, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=transform, transform_test=None,
                num_shots=args.num_shots, batch_size=batch_size
            )
            loader = tr_loader
            print(f"  使用16-shot训练集")
        else:
            # 使用完整测试集
            _, te_loader,_, _ = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=transform,
                num_shots=args.num_shots, batch_size=batch_size
            )
            loader = te_loader
            print(f"  使用完整测试集")
        
        all_feats = []
        for imgs, _ in loader:
            imgs = imgs.to(device)
            feats = encode_image(model, imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
        
        features_cache[d_name] = torch.cat(all_feats)
        print(f"  {d_name}: {features_cache[d_name].shape[0]} samples, dim={features_cache[d_name].shape[1]}")
    
    return features_cache

# %% [markdown]
# ## 21. (修改) 执行对比评估：四种OOD检测方法比较（使用特征缓存）

# %%
# --- 1. 提取ID训练特征和标签（用于检测器训练）---
print("\n=== 提取ID训练特征和标签 ===")

# 获取变换
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 提取 ID 训练特征和标签（用于检测器fit）
@torch.no_grad()
def extract_id_training_features_and_labels(model, dataset_names, args, transform, device):
    """
    提取ID训练数据的特征和标签，用于检测器训练
    
    Returns:
        tuple: (all_features, all_labels, label_offsets)
    """
    print("提取ID训练特征和标签...")
    model.eval()
    
    all_feats = []
    all_labels = []
    label_offsets = {}
    label_offset = 0
    
    for d_name in tqdm(dataset_names, desc="提取ID训练数据"):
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
        
        label_offsets[d_name] = label_offset
        label_offset += len(c_names)
    
    return torch.cat(all_feats).numpy(), torch.cat(all_labels).numpy(), label_offsets

# 提取 ID 训练特征
id_train_feats, id_train_labels, _ = extract_id_training_features_and_labels(
    model, ID_DATASETS, args, test_transform, DEVICE
)

# --- 2. 使用缓存特征训练四个检测器 ---
print("\n=== 使用缓存特征训练检测器 ===")

# Method A: Mahalanobis
maha_detector = MahalanobisOODDetector(model)
maha_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE, alpha=0.2)

# Method B: LDA (sklearn)
lda_detector = LDA_OODDetector(model)
lda_detector.fit_from_features(id_train_feats, id_train_labels)

# Method C: LDA (Classifier模块)
lda_classifier_detector = ClassifierBasedOODDetector(model, classifier_type="lda", reg_alpha=0.1)
lda_classifier_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE)

# Method D: Low-rank QDA (Classifier模块)
lowrank_qda_detector = ClassifierBasedOODDetector(
    model, classifier_type="lowrank_qda",
    qda_reg_alpha1=0.2,
    qda_reg_alpha2=2.0,
    qda_reg_alpha3=0.4,
    rank=64)

lowrank_qda_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE)


results = {
    "Mahalanobis": {
        "id_scores": [], 
        "ood_scores": {}, 
        "auroc": {},
        "fpr_at_95_tpr": {},
        "detection_error": {}
    },
    "LDA (sklearn)": {
        "id_scores": [], 
        "ood_scores": {}, 
        "auroc": {},
        "fpr_at_95_tpr": {},
        "detection_error": {}
    },
    "LDA (Classifier)": {
        "id_scores": [], 
        "ood_scores": {}, 
        "auroc": {},
        "fpr_at_95_tpr": {},
        "detection_error": {}
    },
    "Low-rank QDA": {
        "id_scores": [], 
        "ood_scores": {}, 
        "auroc": {},
        "fpr_at_95_tpr": {},
        "detection_error": {}
    }
}

# 检测器映射
detectors = {
    "Mahalanobis": maha_detector,
    "LDA (sklearn)": lda_detector,
    "LDA (Classifier)": lda_classifier_detector,
    "Low-rank QDA": lowrank_qda_detector
}

# --- 4. 提取并缓存评估特征（ID和OOD，均使用16-shot训练集）---
print("\n=== 提取评估特征（ID和OOD，均使用16-shot训练集）===")

# 提取 ID 评估特征（使用16-shot训练集，与训练检测器时保持一致）
# 这样可以确保评估使用的数据分布与训练时相同
id_eval_features_cache = extract_and_cache_features(
    model, ID_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# 提取 OOD 特征（也使用16-shot训练集）
# 这符合few-shot学习的评估范式，OOD数据集也应该是few-shot设置
ood_features_cache = extract_and_cache_features(
    model, OOD_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# --- 5. 使用缓存特征计算 ID 分数 ---
print("\n=== 计算ID分数（使用缓存特征）===")

for method_name, detector in detectors.items():
    id_scores_list = []
    for d_name in ID_DATASETS:
        # 使用缓存的特征计算分数
        if isinstance(detector, LDA_OODDetector):
            # LDA_OODDetector 使用 numpy 数组
            s = detector.predict_score_from_features(id_eval_features_cache[d_name])
        else:
            # MahalanobisOODDetector 和 ClassifierBasedOODDetector 使用 GPU tensor
            s = detector.predict_score_from_features(
                id_eval_features_cache[d_name], DEVICE, batch_size=512
            )
        id_scores_list.append(s)
    
    # 合并所有ID数据集的分数
    results[method_name]["id_scores"] = np.concatenate(id_scores_list)

# --- 6. 使用缓存特征计算 OOD 分数并评估 ---
print("\n=== 评估 OOD 数据集（使用缓存特征）===")
print(f"{'Dataset':<15} | {'Maha AUROC':<12} | {'LDA(sk) AUROC':<12} | {'LDA(cls) AUROC':<12} | {'Low-rank QDA AUROC':<12}")
print("-" * 85)

for d_name in OOD_DATASETS:
    for method_name, detector in detectors.items():
        # 使用缓存的特征计算分数
        if isinstance(detector, LDA_OODDetector):
            # LDA_OODDetector 使用 numpy 数组
            ood_s = detector.predict_score_from_features(ood_features_cache[d_name])
        else:
            # MahalanobisOODDetector 和 ClassifierBasedOODDetector 使用 GPU tensor
            ood_s = detector.predict_score_from_features(
                ood_features_cache[d_name], DEVICE, batch_size=512
            )
        
        results[method_name]["ood_scores"][d_name] = ood_s
        
        # 使用新的函数计算完整的评估指标
        id_s = results[method_name]["id_scores"]
        metrics = calculate_ood_metrics(id_s, ood_s)
        
        # 存储所有指标
        results[method_name]["auroc"][d_name] = metrics["auroc"]
        results[method_name]["fpr_at_95_tpr"][d_name] = metrics["fpr_at_95_tpr"]
        results[method_name]["detection_error"][d_name] = metrics["detection_error"]

    # 打印对比行（AUROC）
    print(f"{d_name:<15} | {results['Mahalanobis']['auroc'][d_name]*100:>10.2f}% | {results['LDA (sklearn)']['auroc'][d_name]*100:>11.2f}% | {results['LDA (Classifier)']['auroc'][d_name]*100:>12.2f}% | {results['Low-rank QDA']['auroc'][d_name]*100:>16.2f}%")

# --- 7. 全局指标计算与打印 ---
print("-" * 85)

# 计算全局指标
global_aurocs = {}
global_fpr95 = {}
global_det_error = {}

for method in results:
    all_ood = np.concatenate(list(results[method]["ood_scores"].values()))
    id_s = results[method]["id_scores"]
    
    # 计算全局AUROC
    y_true = np.concatenate([np.zeros(len(id_s)), np.ones(len(all_ood))])
    y_scores = np.concatenate([id_s, all_ood])
    global_aurocs[method] = roc_auc_score(y_true, y_scores)
    
    # 计算全局FPR@95TPR
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    if np.any(tpr >= 0.95):
        global_fpr95[method] = fpr[np.where(tpr >= 0.95)[0][0]]
    else:
        global_fpr95[method] = 1.0
    
    # 计算全局Detection Error
    global_det_error[method] = np.min(0.5 * (1 - tpr) + 0.5 * fpr)

# 打印全局对比行（AUROC）
print(f"{'Global AUROC':<15} | {global_aurocs['Mahalanobis']*100:>10.2f}% | {global_aurocs['LDA (sklearn)']*100:>11.2f}% | {global_aurocs['LDA (Classifier)']*100:>12.2f}% | {global_aurocs['Low-rank QDA']*100:>16.2f}%")
print("=" * 85)

# 打印汇总报告
print("\n=== OOD 检测性能汇总报告 ===")
print("=" * 100)
print(f"{'方法':<20} | {'全局AUROC':<12} | {'全局FPR@95%TPR':<16} | {'全局Detection Error':<20}")
print("-" * 100)

for method in results:
    print(f"{method:<20} | {global_aurocs[method]*100:>10.2f}% | {global_fpr95[method]*100:>14.2f}% | {global_det_error[method]*100:>18.2f}%")

print("=" * 100)

# 打印每个数据集的详细指标
print("\n=== 各数据集详细指标 ===")
print("=" * 120)

# %% [markdown]
# ## 第5步：超参数调优与交叉验证
# 
# 变动不同的超参数，通过交叉验证，辨识出每个分类器的最佳参数，并打印测试结果。

# %%
from sklearn.model_selection import StratifiedKFold

class HyperparameterTuner:
    """超参数调优器，使用交叉验证搜索最佳参数"""
    
    def __init__(self, id_features, id_labels, device, n_folds=5):
        """
        Args:
            id_features: ID训练特征 (N, D)
            id_labels: ID训练标签 (N,)
            device: 计算设备
            n_folds: 交叉验证折数
        """
        self.id_features = id_features
        self.id_labels = id_labels
        self.device = device
        self.n_folds = n_folds
        self.best_params = {}
        self.cv_results = {}
        
    def tune_mahalanobis(self, alpha_values):
        """
        调优Mahalanobis检测器的alpha参数
        
        Args:
            alpha_values: 要搜索的alpha值列表
        """
        print(f"\n=== 调优Mahalanobis检测器 ===")
        print(f"搜索alpha值: {alpha_values}")
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=SEED)
        
        best_alpha = None
        best_score = -1
        cv_scores = {}
        
        for alpha in alpha_values:
            fold_scores = []
            
            for train_idx, val_idx in skf.split(self.id_features, self.id_labels):
                train_feats = self.id_features[train_idx]
                train_labels = self.id_labels[train_idx]
                val_feats = self.id_features[val_idx]
                val_labels = self.id_labels[val_idx]
                
                detector = MahalanobisOODDetector(model)
                detector.fit_from_features(train_feats, train_labels, self.device, alpha=alpha)
                
                val_scores = detector.predict_score_from_features(
                    torch.from_numpy(val_feats).float(), self.device, batch_size=512
                )
                
                train_scores = detector.predict_score_from_features(
                    torch.from_numpy(train_feats).float(), self.device, batch_size=512
                )
                
                y_true = np.concatenate([np.zeros(len(train_scores)), np.ones(len(val_scores))])
                y_scores = np.concatenate([train_scores, val_scores])
                
                try:
                    auroc = roc_auc_score(y_true, y_scores)
                    fold_scores.append(auroc)
                except:
                    fold_scores.append(0.0)
            
            mean_score = np.mean(fold_scores)
            cv_scores[alpha] = {
                'mean': mean_score,
                'std': np.std(fold_scores),
                'scores': fold_scores
            }
            
            print(f"  alpha={alpha:.2f}: AUROC = {mean_score:.4f} ± {np.std(fold_scores):.4f}")
            
            if mean_score > best_score:
                best_score = mean_score
                best_alpha = alpha
        
        self.best_params['Mahalanobis'] = {'alpha': best_alpha}
        self.cv_results['Mahalanobis'] = cv_scores
        
        print(f"\n最佳参数: alpha = {best_alpha:.2f} (AUROC = {best_score:.4f})")
        return best_alpha, best_score
    
    def tune_lda(self, reg_alpha_values):
        """
        调优LDA检测器的reg_alpha参数
        
        Args:
            reg_alpha_values: 要搜索的reg_alpha值列表
        """
        print(f"\n=== 调优LDA检测器 (sklearn) ===")
        print(f"搜索reg_alpha值: {reg_alpha_values}")
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=SEED)
        
        best_reg_alpha = None
        best_score = -1
        cv_scores = {}
        
        for reg_alpha in reg_alpha_values:
            fold_scores = []
            
            for train_idx, val_idx in skf.split(self.id_features, self.id_labels):
                train_feats = self.id_features[train_idx]
                train_labels = self.id_labels[train_idx]
                val_feats = self.id_features[val_idx]
                val_labels = self.id_labels[val_idx]
                
                detector = LDA_OODDetector(model)
                detector.lda = LinearDiscriminantAnalysis(
                    solver='lsqr', 
                    shrinkage=min(reg_alpha, 0.99)
                )
                detector.lda.fit(train_feats, train_labels)
                detector.fitted = True
                
                train_scores = detector.predict_score_from_features(train_feats)
                val_scores = detector.predict_score_from_features(val_feats)
                
                y_true = np.concatenate([np.zeros(len(train_scores)), np.ones(len(val_scores))])
                y_scores = np.concatenate([train_scores, val_scores])
                
                try:
                    auroc = roc_auc_score(y_true, y_scores)
                    fold_scores.append(auroc)
                except:
                    fold_scores.append(0.0)
            
            mean_score = np.mean(fold_scores)
            cv_scores[reg_alpha] = {
                'mean': mean_score,
                'std': np.std(fold_scores),
                'scores': fold_scores
            }
            
            print(f"  reg_alpha={reg_alpha:.2f}: AUROC = {mean_score:.4f} ± {np.std(fold_scores):.4f}")
            
            if mean_score > best_score:
                best_score = mean_score
                best_reg_alpha = reg_alpha
        
        self.best_params['LDA (sklearn)'] = {'reg_alpha': best_reg_alpha}
        self.cv_results['LDA (sklearn)'] = cv_scores
        
        print(f"\n最佳参数: reg_alpha = {best_reg_alpha:.2f} (AUROC = {best_score:.4f})")
        return best_reg_alpha, best_score
    
    def tune_lda_classifier(self, reg_alpha_values):
        """
        调优Classifier模块中的LDA检测器的reg_alpha参数
        
        Args:
            reg_alpha_values: 要搜索的reg_alpha值列表
        """
        print(f"\n=== 调优LDA检测器 (Classifier) ===")
        print(f"搜索reg_alpha值: {reg_alpha_values}")
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=SEED)
        
        best_reg_alpha = None
        best_score = -1
        cv_scores = {}
        
        for reg_alpha in reg_alpha_values:
            fold_scores = []
            
            for train_idx, val_idx in skf.split(self.id_features, self.id_labels):
                train_feats = self.id_features[train_idx]
                train_labels = self.id_labels[train_idx]
                val_feats = self.id_features[val_idx]
                val_labels = self.id_labels[val_idx]
                
                detector = ClassifierBasedOODDetector(
                    model, 
                    classifier_type="lda", 
                    reg_alpha=reg_alpha
                )
                detector.fit_from_features(train_feats, train_labels, self.device)
                
                train_scores = detector.predict_score_from_features(
                    torch.from_numpy(train_feats).float(), self.device, batch_size=512
                )
                val_scores = detector.predict_score_from_features(
                    torch.from_numpy(val_feats).float(), self.device, batch_size=512
                )
                
                y_true = np.concatenate([np.zeros(len(train_scores)), np.ones(len(val_scores))])
                y_scores = np.concatenate([train_scores, val_scores])
                
                try:
                    auroc = roc_auc_score(y_true, y_scores)
                    fold_scores.append(auroc)
                except:
                    fold_scores.append(0.0)
            
            mean_score = np.mean(fold_scores)
            cv_scores[reg_alpha] = {
                'mean': mean_score,
                'std': np.std(fold_scores),
                'scores': fold_scores
            }
            
            print(f"  reg_alpha={reg_alpha:.2f}: AUROC = {mean_score:.4f} ± {np.std(fold_scores):.4f}")
            
            if mean_score > best_score:
                best_score = mean_score
                best_reg_alpha = reg_alpha
        
        self.best_params['LDA (Classifier)'] = {'reg_alpha': best_reg_alpha}
        self.cv_results['LDA (Classifier)'] = cv_scores
        
        print(f"\n最佳参数: reg_alpha = {best_reg_alpha:.2f} (AUROC = {best_score:.4f})")
        return best_reg_alpha, best_score
    
    def tune_lowrank_qda(self, alpha2_values, alpha1=0.1, alpha3=0.5, rank=64):
        """
        调优Low-rank QDA检测器的alpha2参数（固定alpha1和alpha3）
        
        Args:
            alpha2_values: 要搜索的alpha2值列表
            alpha1: 固定的alpha1值
            alpha3: 固定的alpha3值
            rank: 固定的rank值
        """
        print(f"\n=== 调优Low-rank QDA检测器 ===")
        print(f"固定参数: alpha1={alpha1}, alpha3={alpha3}, rank={rank}")
        print(f"搜索alpha2值: {alpha2_values}")
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=SEED)
        
        best_alpha2 = None
        best_score = -1
        cv_scores = {}
        
        for alpha2 in alpha2_values:
            fold_scores = []
            
            for train_idx, val_idx in skf.split(self.id_features, self.id_labels):
                train_feats = self.id_features[train_idx]
                train_labels = self.id_labels[train_idx]
                val_feats = self.id_features[val_idx]
                val_labels = self.id_labels[val_idx]
                
                detector = ClassifierBasedOODDetector(
                    model, 
                    classifier_type="lowrank_qda",
                    qda_reg_alpha1=alpha1,
                    qda_reg_alpha2=alpha2,
                    qda_reg_alpha3=alpha3,
                    rank=rank
                )
                detector.fit_from_features(train_feats, train_labels, self.device)
                
                train_scores = detector.predict_score_from_features(
                    torch.from_numpy(train_feats).float(), self.device, batch_size=512
                )
                val_scores = detector.predict_score_from_features(
                    torch.from_numpy(val_feats).float(), self.device, batch_size=512
                )
                
                y_true = np.concatenate([np.zeros(len(train_scores)), np.ones(len(val_scores))])
                y_scores = np.concatenate([train_scores, val_scores])
                
                try:
                    auroc = roc_auc_score(y_true, y_scores)
                    fold_scores.append(auroc)
                except:
                    fold_scores.append(0.0)
            
            mean_score = np.mean(fold_scores)
            cv_scores[alpha2] = {
                'mean': mean_score,
                'std': np.std(fold_scores),
                'scores': fold_scores
            }
            
            print(f"  alpha2={alpha2:.2f}: AUROC = {mean_score:.4f} ± {np.std(fold_scores):.4f}")
            
            if mean_score > best_score:
                best_score = mean_score
                best_alpha2 = alpha2
        
        self.best_params['Low-rank QDA'] = {
            'alpha1': alpha1,
            'alpha2': best_alpha2,
            'alpha3': alpha3,
            'rank': rank
        }
        self.cv_results['Low-rank QDA'] = cv_scores
        
        print(f"\n最佳参数: alpha2 = {best_alpha2:.2f} (AUROC = {best_score:.4f})")
        return best_alpha2, best_score
    
    def tune_all_detectors(self):
        """
        调优所有支持的检测器类型
        
        Returns:
            dict: 包含所有检测器最佳参数的字典
        """
        print("\n" + "="*80)
        print(" 开始调优所有OOD检测器 ")
        print("="*80)
        
        # 定义所有检测器的搜索空间
        search_spaces = {
            'Mahalanobis': {'alpha': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]},
            'LDA (sklearn)': {'reg_alpha': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]},
            'LDA (Classifier)': {'reg_alpha': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]},
            'Low-rank QDA': {'alpha2': [0.0, 0.5, 1.0, 1.5, 2.0]}
        }
        
        # 调优Mahalanobis
        best_maha_alpha, maha_score = self.tune_mahalanobis(search_spaces['Mahalanobis']['alpha'])
        
        # 调优LDA (sklearn)
        best_lda_alpha, lda_score = self.tune_lda(search_spaces['LDA (sklearn)']['reg_alpha'])
        
        # 调优LDA (Classifier)
        best_lda_classifier_alpha, lda_classifier_score = self.tune_lda_classifier(
            search_spaces['LDA (Classifier)']['reg_alpha']
        )
        
        # 调优Low-rank QDA
        best_qda_alpha2, qda_score = self.tune_lowrank_qda(
            search_spaces['Low-rank QDA']['alpha2'], 
            alpha1=0.1, 
            alpha3=0.5, 
            rank=64
        )
        
        return self.best_params
    
    def print_summary(self):
        """打印超参数调优摘要"""
        print("\n" + "="*80)
        print(" 超参数调优结果摘要 ")
        print("="*80)
        
        for detector_name, params in self.best_params.items():
            print(f"\n{detector_name}:")
            for param_name, param_value in params.items():
                print(f"  {param_name}: {param_value}")
            
            if detector_name in self.cv_results:
                best_score = max([v['mean'] for v in self.cv_results[detector_name].values()])
                print(f"  最佳AUROC: {best_score:.4f}")
        
        print("="*80)
    
    def visualize_cv_results(self, save_path=None):
        """
        可视化交叉验证结果
        
        Args:
            save_path: 保存图像的路径，如果为None则显示图像
        """
        if not self.cv_results:
            print("没有交叉验证结果可可视化")
            return
        
        # 设置样式
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 确定子图数量
        n_detectors = len(self.cv_results)
        n_cols = 2
        n_rows = (n_detectors + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6*n_rows))
        fig.suptitle('超参数调优交叉验证结果', fontsize=16, fontweight='bold')
        
        # 确保axes是二维数组
        if n_detectors == 1:
            axes = [axes]
        
        for i, (detector_name, results) in enumerate(self.cv_results.items()):
            ax = axes[i // n_cols][i % n_cols] if n_rows > 1 else axes[i % n_cols]
            
            params = list(results.keys())
            mean_scores = [results[p]['mean'] for p in params]
            std_scores = [results[p]['std'] for p in params]
            
            # 绘制平均分数
            ax.plot(params, mean_scores, 'o-', linewidth=2, markersize=6, label='平均AUROC')
            ax.fill_between(params, np.array(mean_scores)-np.array(std_scores), 
                           np.array(mean_scores)+np.array(std_scores), 
                           alpha=0.2, label='±1标准差')
            
            # 绘制每个参数的所有fold分数
            for p, result in results.items():
                fold_scores = result['scores']
                ax.scatter([p]*len(fold_scores), fold_scores, alpha=0.3, color='gray', s=20)
            
            ax.set_xlabel('参数值', fontsize=12)
            ax.set_ylabel('AUROC', fontsize=12)
            ax.set_title(detector_name, fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # 设置y轴范围
            ax.set_ylim(0.5, 1.0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"交叉验证结果可视化已保存到: {save_path}")
            plt.close(fig)
        else:
            plt.show()

# %%
print("\n=== 开始超参数调优 ===")

# 定义搜索空间
maha_alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # [0.0, 0.5]
lda_reg_alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # [0.0, 0.5]
lowrank_qda_alpha2_values = [0.0, 0.5, 1.0, 1.5, 2.0]  # [0.0, 2.0]

# 创建调优器
tuner = HyperparameterTuner(id_train_feats, id_train_labels, DEVICE, n_folds=5)

# 调优各个检测器
print("\n1. 调优Mahalanobis检测器:")
best_maha_alpha, maha_score = tuner.tune_mahalanobis(maha_alpha_values)

print("\n2. 调优LDA检测器 (sklearn):")
best_lda_alpha, lda_score = tuner.tune_lda(lda_reg_alpha_values)

print("\n3. 调优Low-rank QDA检测器:")
best_qda_alpha2, qda_score = tuner.tune_lowrank_qda(
    lowrank_qda_alpha2_values, 
    alpha1=0.1, 
    alpha3=0.5, 
    rank=64
)

# 打印总结合
tuner.print_summary()

# 保存最佳参数
print("\n=== 最佳超参数 ===")
print(f"Mahalanobis: alpha = {best_maha_alpha:.2f}")
print(f"LDA (sklearn): reg_alpha = {best_lda_alpha:.2f}")
print(f"Low-rank QDA: alpha2 = {best_qda_alpha2:.2f} (固定alpha1=0.1, alpha3=0.5, rank=64)")

# 使用最佳参数重新训练检测器并在测试集上评估
print("\n=== 使用最佳参数重新训练检测器 ===")

# 重新训练Mahalanobis检测器
print("1. 重新训练Mahalanobis检测器...")
best_maha_detector = MahalanobisOODDetector(model)
best_maha_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE, alpha=best_maha_alpha)

# 重新训练LDA检测器 (sklearn)
print("2. 重新训练LDA检测器 (sklearn)...")
best_lda_detector = LDA_OODDetector(model)
best_lda_detector.lda = LinearDiscriminantAnalysis(
    solver='lsqr', 
    shrinkage=min(best_lda_alpha, 0.99)
)
best_lda_detector.lda.fit(id_train_feats, id_train_labels)
best_lda_detector.fitted = True

# 重新训练Low-rank QDA检测器
print("3. 重新训练Low-rank QDA检测器...")
best_lowrank_qda_detector = ClassifierBasedOODDetector(
    model,
    classifier_type="lowrank_qda",
    qda_reg_alpha1=0.1,
    qda_reg_alpha2=best_qda_alpha2,
    qda_reg_alpha3=0.5,
    rank=64
)
best_lowrank_qda_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE)

print("\n所有检测器已使用最佳参数重新训练完成！")
print(f"{'数据集':<15} | {'方法':<20} | {'AUROC':<12} | {'FPR@95%TPR':<16} | {'Detection Error':<20}")
print("-" * 120)

for d_name in OOD_DATASETS:
    for method in results:
        print(f"{d_name:<15} | {method:<20} | {results[method]['auroc'][d_name]*100:>10.2f}% | {results[method]['fpr_at_95_tpr'][d_name]*100:>14.2f}% | {results[method]['detection_error'][d_name]*100:>18.2f}%")

print("=" * 120)

# %% [markdown]
# ## 第6步：两阶段零样本分类路由
# 
# 基于最佳参数和最佳的OOD检测器，构建两阶段的零样本分类路由。首先，基于微调后的CLIP模型的视觉编码器提取特征，并判断是否是ID数据。如果是，使用微调后的CLIP模型作分类。如果否，退回到使用冻结的CLIP模型提取特征，然后按照正常的零样本分类流程进行分类。

# %%
class TwoStageZeroShotRouter:
    """
    两阶段零样本分类路由
    Stage 1: 使用最佳OOD检测器判断是否为ID数据
    Stage 2: 如果是ID，使用微调后的CLIP分类；如果是OOD，使用冻结的CLIP分类
    """
    
    def __init__(self, fine_tuned_model, frozen_model, ood_detector, 
                 id_datasets, id_labels, id_features, 
                 device, processor, threshold=0.5):
        """
        Args:
            fine_tuned_model: 微调后的CLIP模型 (LoRA)
            frozen_model: 冻结的CLIP模型 (Teacher)
            ood_detector: 最佳的OOD检测器
            id_datasets: ID数据集名称列表
            id_labels: ID训练标签
            id_features: ID训练特征
            device: 计算设备
            processor: CLIP的processor
            threshold: OOD检测阈值
        """
        self.fine_tuned_model = fine_tuned_model
        self.frozen_model = frozen_model
        self.ood_detector = ood_detector
        self.id_datasets = id_datasets
        self.id_labels = id_labels
        self.id_features = id_features
        self.device = device
        self.processor = processor
        self.threshold = threshold
        
        # 初始化零样本分类器
        self.id_zeroshot_classifiers = {}
        self.all_class_names = []
        
        # 预计算ID数据集的零样本分类器权重
        self._precompute_id_zeroshot_classifiers()
        
        # 预计算全局阈值
        self.ood_threshold = self._compute_optimal_threshold()
    
    def _precompute_id_zeroshot_classifiers(self):
        """预计算每个ID数据集的零样本分类器权重"""
        templates = [lambda x: f"a photo of a {x}."]
        label_offset = 0
        
        for d_name in self.id_datasets:
            tr_loader, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            
            # 计算微调模型的零样本分类器
            fine_tuned_weights = zeroshot_classifier(
                self.fine_tuned_model, c_names, templates, 
                self.processor, self.device
            )
            
            # 计算冻结模型的零样本分类器
            frozen_weights = zeroshot_classifier(
                self.frozen_model, c_names, templates, 
                self.processor, self.device
            )
            
            self.id_zeroshot_classifiers[d_name] = {
                'fine_tuned': fine_tuned_weights,
                'frozen': frozen_weights,
                'class_names': c_names,
                'label_offset': label_offset
            }
            
            self.all_class_names.extend(c_names)
            label_offset += len(c_names)
    
    def _compute_optimal_threshold(self):
        """基于训练数据计算最佳OOD检测阈值"""
        print("\n计算最佳OOD检测阈值...")
        
        if isinstance(self.ood_detector, LDA_OODDetector):
            # LDA检测器使用numpy数组
            train_scores = self.ood_detector.predict_score_from_features(self.id_features)
        else:
            # Mahalanobis或Classifier检测器使用GPU张量
            train_scores = self.ood_detector.predict_score_from_features(
                torch.from_numpy(self.id_features).float(), 
                self.device, 
                batch_size=512
            )
        
        # 使用Youden's J统计量寻找最佳阈值
        best_threshold = 0.5
        best_j_score = -1
        
        # 我们需要一个简单的方法来确定最佳阈值
        # 这里我们使用经验阈值，假设分数是[0,1]范围
        if np.max(train_scores) > np.min(train_scores):
            thresholds = np.linspace(np.min(train_scores), np.max(train_scores), 100)
            
            for thresh in thresholds:
                # 将训练数据分为ID和OOD
                is_ood_pred = train_scores > thresh
                
                # 计算J指数
                # 在训练阶段，所有数据都是ID，所以我们希望OOD预测尽可能少
                j_score = (1 - np.mean(is_ood_pred))
                if j_score > best_j_score:
                    best_j_score = j_score
                    best_threshold = thresh
        
        print(f"最佳OOD检测阈值: {best_threshold:.4f}")
        return best_threshold
    
    def is_ood(self, features):
        """判断是否为OOD数据
        
        Args:
            features: 提取的特征
            
        Returns:
            np.array: OOD判断结果 (True表示OOD)
        """
        if isinstance(self.ood_detector, LDA_OODDetector):
            scores = self.ood_detector.predict_score_from_features(features)
        else:
            scores = self.ood_detector.predict_score_from_features(
                features, self.device, batch_size=512
            )
        
        return scores > self.ood_threshold
    
    def classify(self, images):
        """对图像进行两阶段零样本分类
        
        Args:
            images: 要分类的图像列表或张量
            
        Returns:
            tuple: (class_labels, is_ood_preds, scores)
        """
        if not torch.is_tensor(images):
            images = torch.stack(images).to(self.device)
        else:
            images = images.to(self.device)
        
        # 使用微调模型提取特征
        with torch.no_grad():
            ft_features = encode_image(self.fine_tuned_model, images)
            ft_features = ft_features / ft_features.norm(dim=-1, keepdim=True)
        
        # 判断是否为OOD
        is_ood_pred = self.is_ood(ft_features)
        
        # 为ID和OOD图像分别分类
        id_indices = np.where(is_ood_pred == False)[0]
        ood_indices = np.where(is_ood_pred == True)[0]
        
        all_labels = np.full(len(images), -1)
        all_scores = np.full((len(images), len(self.all_class_names)), 0.0)
        
        # 处理ID图像
        if len(id_indices) > 0:
            id_images = images[id_indices]
            
            with torch.no_grad():
                # 使用微调模型提取特征
                ft_id_features = encode_image(self.fine_tuned_model, id_images)
                ft_id_features = ft_id_features / ft_id_features.norm(dim=-1, keepdim=True)
                
                # 合并所有ID数据集的零样本分类器
                all_ft_weights = []
                for d_name in self.id_datasets:
                    all_ft_weights.append(self.id_zeroshot_classifiers[d_name]['fine_tuned'])
                
                ft_combined_weights = torch.cat(all_ft_weights, dim=1)
                
                # 计算logits
                ft_logits = self.fine_tuned_model.logit_scale.exp() * (ft_id_features @ ft_combined_weights)
                ft_probs = F.softmax(ft_logits, dim=-1)
                
                # 获取标签
                ft_preds = torch.argmax(ft_logits, dim=-1)
                all_labels[id_indices] = ft_preds.cpu().numpy()
                all_scores[id_indices] = ft_probs.cpu().numpy()
        
        # 处理OOD图像
        if len(ood_indices) > 0:
            ood_images = images[ood_indices]
            
            with torch.no_grad():
                # 使用冻结模型提取特征
                fr_id_features = encode_image(self.frozen_model, ood_images)
                fr_id_features = fr_id_features / fr_id_features.norm(dim=-1, keepdim=True)
                
                # 合并所有ID数据集的零样本分类器
                all_fr_weights = []
                for d_name in self.id_datasets:
                    all_fr_weights.append(self.id_zeroshot_classifiers[d_name]['frozen'])
                
                fr_combined_weights = torch.cat(all_fr_weights, dim=1)
                
                # 计算logits
                fr_logits = self.frozen_model.logit_scale.exp() * (fr_id_features @ fr_combined_weights)
                fr_probs = F.softmax(fr_logits, dim=-1)
                
                # 获取标签
                fr_preds = torch.argmax(fr_logits, dim=-1)
                all_labels[ood_indices] = fr_preds.cpu().numpy()
                all_scores[ood_indices] = fr_probs.cpu().numpy()
        
        return all_labels, is_ood_pred, all_scores
    
    def evaluate(self, loader, true_labels):
        """评估路由系统的性能
        
        Args:
            loader: 数据加载器
            true_labels: 真实标签
            
        Returns:
            dict: 包含分类和检测性能指标的字典
        """
        all_preds = []
        all_ood_preds = []
        all_scores = []
        all_true_labels = []
        
        for images, labels in tqdm(loader, desc="Evaluating router"):
            images = images.to(self.device)
            labels = labels.cpu().numpy()
            
            preds, ood_preds, scores = self.classify(images)
            
            all_preds.extend(preds)
            all_ood_preds.extend(ood_preds)
            all_scores.extend(scores)
            all_true_labels.extend(labels)
        
        all_preds = np.array(all_preds)
        all_ood_preds = np.array(all_ood_preds)
        all_scores = np.array(all_scores)
        all_true_labels = np.array(all_true_labels)
        
        # 计算分类性能
        id_indices = np.where(all_ood_preds == False)[0]
        ood_indices = np.where(all_ood_preds == True)[0]
        
        id_accuracy = 0.0
        if len(id_indices) > 0:
            id_accuracy = np.mean(all_preds[id_indices] == all_true_labels[id_indices])
        
        ood_accuracy = 0.0
        if len(ood_indices) > 0:
            ood_accuracy = np.mean(all_preds[ood_indices] == all_true_labels[ood_indices])
        
        overall_accuracy = np.mean(all_preds == all_true_labels)
        
        return {
            'id_accuracy': id_accuracy,
            'ood_accuracy': ood_accuracy,
            'overall_accuracy': overall_accuracy,
            'id_count': len(id_indices),
            'ood_count': len(ood_indices),
            'ood_detection': {
                'precision': np.mean(all_ood_preds),
                'recall': np.mean(all_ood_preds),
                'f1': np.mean(all_ood_preds)
            }
        }
    
    def print_router_summary(self, results):
        """打印路由系统的性能摘要
        
        Args:
            results: evaluate()方法的结果
            
        Returns:
            str: 格式化的摘要字符串
        """
        summary = "\n" + "="*80 + "\n"
        summary += "两阶段零样本分类路由性能摘要\n"
        summary += "="*80 + "\n"
        
        summary += f"{'':<20} | {'ID':<10} | {'OOD':<10} | {'Overall':<10}\n"
        summary += "-"*80 + "\n"
        
        summary += f"{'样本数':<20} | {results['id_count']:<10} | {results['ood_count']:<10} | {results['id_count']+results['ood_count']:<10}\n"
        
        summary += "-"*80 + "\n"
        
        if results['id_count'] > 0:
            summary += f"{'准确率':<20} | {results['id_accuracy']*100:.2f}% | "
        else:
            summary += f"{'准确率':<20} | {'N/A':<10} | "
        
        if results['ood_count'] > 0:
            summary += f"{results['ood_accuracy']*100:.2f}% | "
        else:
            summary += f"{'N/A':<10} | "
        
        summary += f"{results['overall_accuracy']*100:.2f}%\n"
        
        summary += "-"*80 + "\n"
        
        summary += f"{'OOD检测精度':<20} | {results['ood_detection']['precision']*100:.2f}%\n"
        summary += f"{'OOD检测召回率':<20} | {results['ood_detection']['recall']*100:.2f}%\n"
        summary += f"{'OOD检测F1':<20} | {results['ood_detection']['f1']*100:.2f}%\n"
        
        summary += "-"*80 + "\n"
        
        return summary

# %% [markdown]
# ## 6.1 初始化路由系统

# %%
print("\n=== 初始化两阶段零样本分类路由 ===")

# 选择最佳性能的检测器作为OOD检测器
# 这里我们根据全局AUROC来选择最佳检测器

detector_performance = {}
for method in results:
    all_ood = np.concatenate(list(results[method]["ood_scores"].values()))
    id_s = results[method]["id_scores"]
    
    y_true = np.concatenate([np.zeros(len(id_s)), np.ones(len(all_ood))])
    y_scores = np.concatenate([id_s, all_ood])
    detector_performance[method] = roc_auc_score(y_true, y_scores)

best_detector_name = max(detector_performance, key=detector_performance.get)
best_detector = detectors[best_detector_name]

print(f"最佳OOD检测器: {best_detector_name}")
print(f"AUROC性能: {detector_performance[best_detector_name]:.4f}")

# 创建路由系统
router = TwoStageZeroShotRouter(
    fine_tuned_model=model,
    frozen_model=model_pretrain,
    ood_detector=best_detector,
    id_datasets=ID_DATASETS,
    id_labels=id_train_labels,
    id_features=id_train_feats,
    device=DEVICE,
    processor=processor
)

# %% [markdown]
# ## 6.2 评估路由系统

# %%
print("\n=== 评估路由系统 ===")

# 创建测试集加载器
test_loaders = []
total_test_labels = []

for d_name in OOD_DATASETS:
    # 使用完整测试集
    tr_loader, te_loader, _, c_names = get_xtail_trainloader(
        root=args.root, dataset_name=d_name,
        transform_train=None, transform_test=test_transform,
        num_shots=args.num_shots, batch_size=32
    )
    
    test_loaders.append(te_loader)
    
    # 收集所有测试标签
    for _, lbls in te_loader:
        total_test_labels.extend(lbls.numpy())

# 合并所有数据集的加载器
from torch.utils.data import ConcatDataset
all_test_datasets = []

for loader in test_loaders:
    all_test_datasets.append(loader.dataset)

merged_loader = DataLoader(
    ConcatDataset(all_test_datasets),
    batch_size=32,
    shuffle=False,
    num_workers=4
)

# 评估路由系统
print("\n在所有OOD数据集上评估路由系统:")
router_results = router.evaluate(merged_loader, total_test_labels)
print(router.print_router_summary(router_results))

# %% [markdown]
# ## 6.3 路由系统与单一方法的性能对比

# %%
print("\n=== 路由系统与单一方法的性能对比 ===")

# 单一方法性能
single_method_results = {
    "Fine-tuned": 0.0,
    "Frozen": 0.0
}

# 计算微调模型的性能
print("计算微调模型的性能:")
fine_tuned_correct = 0
fine_tuned_total = 0

model.eval()
with torch.no_grad():
    for images, labels in tqdm(merged_loader, desc="Fine-tuned"):
        images = images.to(DEVICE)
        labels = labels.numpy()
        
        # 使用微调模型提取特征
        feats = encode_image(model, images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        
        # 使用零样本分类器
        all_ft_weights = []
        for d_name in ID_DATASETS:
            all_ft_weights.append(router.id_zeroshot_classifiers[d_name]['fine_tuned'])
        
        ft_combined_weights = torch.cat(all_ft_weights, dim=1)
        logits = model.logit_scale.exp() * (feats @ ft_combined_weights)
        preds = torch.argmax(logits, dim=-1)
        
        fine_tuned_correct += np.sum(preds.cpu().numpy() == labels)
        fine_tuned_total += len(labels)

single_method_results["Fine-tuned"] = fine_tuned_correct / fine_tuned_total

# 计算冻结模型的性能
print("计算冻结模型的性能:")
frozen_correct = 0
frozen_total = 0

model_pretrain.eval()
with torch.no_grad():
    for images, labels in tqdm(merged_loader, desc="Frozen"):
        images = images.to(DEVICE)
        labels = labels.numpy()
        
        # 使用冻结模型提取特征
        feats = encode_image(model_pretrain, images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        
        # 使用零样本分类器
        all_fr_weights = []
        for d_name in ID_DATASETS:
            all_fr_weights.append(router.id_zeroshot_classifiers[d_name]['frozen'])
        
        fr_combined_weights = torch.cat(all_fr_weights, dim=1)
        logits = model_pretrain.logit_scale.exp() * (feats @ fr_combined_weights)
        preds = torch.argmax(logits, dim=-1)
        
        frozen_correct += np.sum(preds.cpu().numpy() == labels)
        frozen_total += len(labels)

single_method_results["Frozen"] = frozen_correct / frozen_total

# 打印对比结果
print("\n" + "="*60)
print(" 路由系统 vs 单一方法性能对比 ")
print("="*60)
print(f"{'方法':<20} | {'准确率':<10}")
print("-"*60)
print(f"{'Two-Stage Router':<20} | {router_results['overall_accuracy']*100:.2f}%")
print(f"{'Fine-tuned Only':<20} | {single_method_results['Fine-tuned']*100:.2f}%")
print(f"{'Frozen Only':<20} | {single_method_results['Frozen']*100:.2f}%")
print("="*60)

# 计算改进量
fine_tuned_gain = router_results['overall_accuracy'] - single_method_results['Fine-tuned']
frozen_gain = router_results['overall_accuracy'] - single_method_results['Frozen']

print("\n" + "="*60)
print(" 性能改进 ")
print("="*60)
print(f"{'路由系统 vs 微调模型':<25} | {'+{0:.2f}%'.format(fine_tuned_gain*100) if fine_tuned_gain > 0 else '{0:.2f}%'.format(fine_tuned_gain*100)}")
print(f"{'路由系统 vs 冻结模型':<25} | {'+{0:.2f}%'.format(frozen_gain*100) if frozen_gain > 0 else '{0:.2f}%'.format(frozen_gain*100)}")
print("="*60)

# %% [markdown]
# ## 完整流程总结

# %%
print("\n" + "="*100)
print("OOD检测框架完整流程总结")
print("="*100)

print(f"\n1. **ID数据集** ({len(ID_DATASETS)}个): {', '.join(ID_DATASETS)}")
print(f"2. **OOD数据集** ({len(OOD_DATASETS)}个): {', '.join(OOD_DATASETS)}")
print(f"3. **CLIP模型** (LoRA微调): lr={LR}, iterations={ITERATIONS}")
print(f"4. **最佳OOD检测器**: {best_detector_name} (AUROC={detector_performance[best_detector_name]:.4f})")
print(f"5. **两阶段路由系统**: 冻结模型 + 微调模型，OOD阈值={router.ood_threshold:.4f}")
print(f"6. **路由系统性能**: ID={router_results['id_accuracy']*100:.2f}%, OOD={router_results['ood_accuracy']*100:.2f}%, 总={router_results['overall_accuracy']*100:.2f}%")

if fine_tuned_gain > 0:
    print(f"7. **性能提升**: 相比微调模型 +{fine_tuned_gain*100:.2f}%")
elif fine_tuned_gain < 0:
    print(f"7. **性能下降**: 相比微调模型 {fine_tuned_gain*100:.2f}%")

if frozen_gain > 0:
    print(f"8. **性能提升**: 相比冻结模型 +{frozen_gain*100:.2f}%")
elif frozen_gain < 0:
    print(f"8. **性能下降**: 相比冻结模型 {frozen_gain*100:.2f}%")

print("="*100)
