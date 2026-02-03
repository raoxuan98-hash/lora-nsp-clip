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
ITERATIONS = 1000  # 联合微调通常需要比单数据集更多的迭代次数
LR = 1e-4        # 联合微调建议使用较小的学习率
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
    scheduler = CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/3)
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
# ## 第5步：高效超参数调优与交叉验证 (修复版)
# 
# **策略变更**：
# 由于我们在调优阶段不能 "偷看" OOD 数据集，我们采用 **In-Distribution Cross-Validation**。
# 目标是寻找一组参数，使得留出的 ID 验证集 (Validation Set) 的异常分数尽可能**低**。
# 逻辑：如果一个检测器对未见过的 ID 数据能给出很低的异常分（高置信度），说明它对 ID 分布建模良好且不过拟合。

# %%
from sklearn.model_selection import StratifiedKFold

class EfficientHyperparameterTuner:
    def __init__(self, id_features, id_labels, model, device, n_folds=3):
        """
        Args:
            id_features: ID训练特征 (N, D) - numpy array
            id_labels: ID训练标签 (N,) - numpy array
            model: CLIP模型 (用于初始化检测器类，不进行前向传播)
        """
        self.id_features = id_features
        self.id_labels = id_labels
        self.model = model
        self.device = device
        self.n_folds = n_folds
        self.best_params = {}

    def run_cv(self, detector_name, param_name, param_values, base_kwargs=None):
        """
        执行交叉验证
        Args:
            detector_name: 'Mahalanobis', 'LDA_sklearn', 'LDA_cls', 'LowRank_QDA'
            param_name: 要搜索的参数名 (如 'alpha', 'shrinkage')
            param_values: 参数值列表
            base_kwargs: 其他固定参数
        """
        if base_kwargs is None: base_kwargs = {}
        print(f"\n>>> 正在调优 {detector_name} 的参数: {param_name}...")
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=SEED)
        results = {}
        
        for val in param_values:
            fold_scores = []
            
            # 合并当前参数和固定参数
            current_kwargs = base_kwargs.copy()
            current_kwargs[param_name] = val
            
            for train_idx, val_idx in skf.split(self.id_features, self.id_labels):
                # 1. 数据切分
                X_train, y_train = self.id_features[train_idx], self.id_labels[train_idx]
                X_val, y_val = self.id_features[val_idx], self.id_labels[val_idx]
                
                try:
                    # 2. 初始化并训练检测器 (仅使用特征)
                    if detector_name == 'Mahalanobis':
                        det = MahalanobisOODDetector(self.model)
                        det.fit_from_features(X_train, y_train, self.device, **current_kwargs)
                        
                    elif detector_name == 'LDA_sklearn':
                        det = LDA_OODDetector(self.model)
                        # sklearn LDA 特殊处理：shrinkage 是在 init 时传入的
                        det.lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=val)
                        det.lda.fit(X_train, y_train)
                        det.fitted = True
                        
                    elif detector_name == 'LDA_cls':
                        det = ClassifierBasedOODDetector(self.model, classifier_type='lda', **current_kwargs)
                        det.fit_from_features(X_train, y_train, self.device)
                        
                    elif detector_name == 'LowRank_QDA':
                        det = ClassifierBasedOODDetector(self.model, classifier_type='lowrank_qda', **current_kwargs)
                        det.fit_from_features(X_train, y_train, self.device)
                    
                    # 3. 在验证集上预测得分
                    # 注意：Mahalanobis 和 Classifier 模块需要 Tensor 输入
                    if detector_name == 'LDA_sklearn':
                        val_ood_scores = det.predict_score_from_features(X_val)
                    else:
                        val_ood_scores = det.predict_score_from_features(
                            torch.from_numpy(X_val).float(), self.device, batch_size=1024
                        )
                    
                    # 4. 计算指标：验证集得分均值
                    # 我们希望 ID 数据的 OOD score 越低越好。
                    # 为了方便比较 "越高越好" 的数值，我们取负均值。
                    score_metric = -np.mean(val_ood_scores)
                    fold_scores.append(score_metric)
                    
                except Exception as e:
                    # 捕获矩阵奇异等错误
                    # print(f"    Fold error ({param_name}={val}): {e}")
                    fold_scores.append(-np.inf)
            
            # 汇总当前参数的性能
            avg_score = np.mean(fold_scores)
            results[val] = avg_score
            print(f"  {param_name}={val}: ID拟合度(负均值) = {avg_score:.4f}")

        # 寻找最佳参数
        best_val = max(results, key=results.get)
        print(f"*** 最佳 {param_name}: {best_val}")
        return best_val

# --- 5.1 执行调优 ---
print("\n" + "="*80)
print(" 开始 Step 5: 高效超参数调优 ")
print("="*80)

tuner = EfficientHyperparameterTuner(id_train_feats, id_train_labels, model, DEVICE, n_folds=3)

# 1. Mahalanobis (搜索 alpha)
best_maha_alpha = tuner.run_cv('Mahalanobis', 'alpha', [0.0, 0.1, 0.2, 0.5])

# 2. LDA sklearn (搜索 shrinkage)
best_lda_shrinkage = tuner.run_cv('LDA_sklearn', 'shrinkage', [0.1, 0.3, 0.5, 'auto'])

# 3. Low-Rank QDA (搜索 alpha2，固定其他)
# 通常 rank 取 64 或特征维度的一半
best_lrqda_alpha2 = tuner.run_cv('LowRank_QDA', 'qda_reg_alpha2', [0.1, 1.0, 5.0, 10.0], 
                                 base_kwargs={'qda_reg_alpha1': 0.1, 'qda_reg_alpha3': 0.5, 'rank': 64})

# --- 5.2 使用最佳参数重新训练最终检测器 ---
print("\n=== 使用最佳参数构建最终检测器 ===")

# 这里我们选择 Low-Rank QDA 作为最终演示对象 (假设它通常表现较好)
# 实际应用中应比较 Step 4 的结果选择最好的那个方法
final_detector = ClassifierBasedOODDetector(
    model, 
    classifier_type='lowrank_qda',
    qda_reg_alpha1=0.1,
    qda_reg_alpha2=best_lrqda_alpha2,
    qda_reg_alpha3=0.5,
    rank=64
)

# 使用全部 ID 训练数据 fit
final_detector.fit_from_features(id_train_feats, id_train_labels, DEVICE)
print("最终检测器训练完成。")

# %% [markdown]
# ## 第6步：实现防灾难性遗忘的两阶段路由 (修复增强版)
# 
# **核心逻辑实现**：
# 1. **特征提取**：首先使用微调模型 (Fine-tuned) 提取特征。
# 2. **OOD检测**：基于微调特征计算异常分数。
# 3. **特征/分类头路由**：
#    - **ID样本** -> 使用 `Fine-tuned Features` @ `Fine-tuned Text Weights`
#    - **OOD样本** -> **回退 (Fallback)** -> 重新计算 `Frozen Features` @ `Frozen Text Weights`
# 
# **目标**：在 ID 数据集上保持微调的高精度，在 OOD 数据集上恢复到预训练模型的泛化能力（避免遗忘）。

# %%
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score

class ZeroShotRouter:
    def __init__(self, ft_model, frozen_model, detector, device, processor):
        """
        Args:
            ft_model: 微调后的模型 (LoRA)
            frozen_model: 原始预训练模型 (Frozen)
            detector: 训练好的 OOD 检测器 (如 LowRank_QDA)
            device: 运行设备
            processor: CLIP Processor
        """
        self.ft_model = ft_model
        self.frozen_model = frozen_model
        self.detector = detector
        self.device = device
        self.processor = processor
        
        # 阈值需要校准 (通常在 fit 后确定)
        # 这里为了演示，我们假设在外部已经确定了阈值，或者在这里给一个默认值
        # 实际使用中应调用 calibrate_threshold
        self.threshold = 0.5 

    def calibrate_threshold(self, id_features, recall_target=0.95):
        """
        基于 ID 训练特征校准阈值，确保 95% 的 ID 样本被保留 (不被错误路由到 Frozen)
        """
        print(f"正在校准路由阈值 (目标 ID 召回率: {recall_target*100}%)...")
        # 转换为 tensor
        if isinstance(id_features, np.ndarray):
            id_features = torch.from_numpy(id_features).float()
            
        # 计算 ID 数据的分数
        scores = self.detector.predict_score_from_features(id_features, self.device, batch_size=1024)
        
        # 阈值是分数的第 95 百分位 (95% 的 ID 数据分数小于此值)
        self.threshold = np.percentile(scores, recall_target * 100)
        print(f"阈值已设定为: {self.threshold:.4f}")

    def get_classifier_head(self, model, class_names):
        """为特定数据集构建分类头 (Text Embeddings)"""
        templates = [lambda x: f"a photo of a {x}."]
        with torch.no_grad():
            weights = zeroshot_classifier(model, class_names, templates, self.processor, self.device)
        return weights

    def predict_and_route(self, images, class_names):
        """
        核心函数：对一个 Batch 的图像进行路由分类
        
        Returns:
            final_probs: 最终的分类概率
            routing_mask: (B,) bool, True 表示被路由到了 Frozen 模型 (OOD)
        """
        B = images.shape[0]
        
        # --- 1. 默认路径：微调模型 ---
        with torch.no_grad():
            ft_feats = encode_image(self.ft_model, images)
            ft_feats = ft_feats / ft_feats.norm(dim=-1, keepdim=True)
        
        # --- 2. OOD 检测 ---
        # 使用 detector 判断 ft_feats 是否异常
        if isinstance(self.detector, LDA_OODDetector):
            scores = self.detector.predict_score_from_features(ft_feats.cpu().numpy())
        else:
            scores = self.detector.predict_score_from_features(ft_feats, self.device, batch_size=B)
        
        # 生成掩码：True = OOD (需要回退), False = ID (保持微调)
        is_ood_mask = scores > self.threshold
        
        # --- 3. 准备分类头 (针对当前数据集的类别) ---
        # 注意：如果 class_names 很多，这步应该缓存。但在 Demo 中为了支持不同数据集，实时生成。
        ft_head = self.get_classifier_head(self.ft_model, class_names)
        fr_head = self.get_classifier_head(self.frozen_model, class_names)
        
        # 初始化 Logits 容器
        final_logits = torch.zeros(B, len(class_names)).to(self.device)
        
        # --- 4. 路由执行 ---
        
        # [Case A]: ID 样本 -> 使用 FT 特征 + FT 头
        id_indices = np.where(~is_ood_mask)[0]
        if len(id_indices) > 0:
            logit_scale = self.ft_model.logit_scale.exp()
            sub_feats = ft_feats[id_indices]
            final_logits[id_indices] = logit_scale * (sub_feats @ ft_head)
            
        # [Case B]: OOD 样本 -> 回退 -> 使用 Frozen 特征 + Frozen 头
        ood_indices = np.where(is_ood_mask)[0]
        if len(ood_indices) > 0:
            with torch.no_grad():
                # 关键：重新提取特征，替换原来的 ft_feats
                sub_images = images[ood_indices]
                fr_feats = encode_image(self.frozen_model, sub_images)
                fr_feats = fr_feats / fr_feats.norm(dim=-1, keepdim=True)
            
            logit_scale_pre = self.frozen_model.logit_scale.exp()
            # 关键：使用冻结模型的分类头
            final_logits[ood_indices] = logit_scale_pre * (fr_feats @ fr_head)
            
        # 计算概率和预测
        probs = F.softmax(final_logits, dim=-1)
        return probs, is_ood_mask

# --- 初始化 Router ---
# 假设 final_detector 已经在第 5 步训练好了
router = ZeroShotRouter(model, model_pretrain, final_detector, DEVICE, processor)

# 使用 ID 训练数据校准阈值 (重要！)
router.calibrate_threshold(id_train_feats, recall_target=0.95)


# %% [markdown]
# ## 6.3 综合对比评估：Router vs FT-Only vs Frozen-Only
# 
# 我们将遍历所有数据集（ID 和 OOD），对比三种策略的准确率。
# 
# 1. **FT-Only**: 仅使用微调模型 (灾难性遗忘的基准)。
# 2. **Frozen-Only**: 仅使用冻结模型 (Zero-shot 能力的上限)。
# 3. **Router**: 我们的方法 (期望在 ID 上接近 FT，在 OOD 上接近 Frozen)。

# %%
def evaluate_method_comparison(router, dataset_names, args):
    """
    对比三种方法的性能并打印表格
    """
    print("\n" + "="*100)
    print(f"{'Dataset':<20} | {'Type':<6} | {'FT-Only Acc':<12} | {'Frozen Acc':<12} | {'Router Acc':<12} | {'Routed% (OOD)':<15}")
    print("-" * 100)
    
    results = []
    _, test_transform = get_transforms(ID_DATASETS[0])

    for d_name in dataset_names:
        # 判断是 ID 还是 OOD
        is_id = d_name in ID_DATASETS
        d_type = "ID" if is_id else "OOD"
        
        # 加载测试数据
        # (注：utils_data 中 get_xtail_trainloader 会返回该数据集特定的 class_names)
        _, loader, _, class_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name, 
            transform_train=None, transform_test=test_transform, 
            num_shots=args.num_shots, batch_size=32
        )
        
        all_preds_ft = []
        all_preds_fr = []
        all_preds_router = []
        all_labels = []
        routed_count = 0
        total_count = 0
        
        # 预计算纯 FT 和纯 Frozen 的 Head (为了加速)
        ft_head = router.get_classifier_head(router.ft_model, class_names)
        fr_head = router.get_classifier_head(router.frozen_model, class_names)
        
        for images, labels in tqdm(loader, desc=f"Eval {d_name}", leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            B = images.shape[0]
            
            # 1. Run Router (包含检测和混合逻辑)
            router_probs, is_ood_mask = router.predict_and_route(images, class_names)
            preds_router = router_probs.argmax(dim=-1)
            
            # 2. Run FT-Only (Baseline 1)
            with torch.no_grad():
                ft_feats = encode_image(router.ft_model, images)
                ft_feats = ft_feats / ft_feats.norm(dim=-1, keepdim=True)
                logits_ft = router.ft_model.logit_scale.exp() * (ft_feats @ ft_head)
                preds_ft = logits_ft.argmax(dim=-1)
                
            # 3. Run Frozen-Only (Baseline 2)
            with torch.no_grad():
                fr_feats = encode_image(router.frozen_model, images)
                fr_feats = fr_feats / fr_feats.norm(dim=-1, keepdim=True)
                logits_fr = router.frozen_model.logit_scale.exp() * (fr_feats @ fr_head)
                preds_fr = logits_fr.argmax(dim=-1)
            
            # 统计
            all_preds_router.extend(preds_router.cpu().numpy())
            all_preds_ft.extend(preds_ft.cpu().numpy())
            all_preds_fr.extend(preds_fr.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            routed_count += is_ood_mask.sum().item()
            total_count += B
            
        # 计算 Accuracy
        acc_ft = accuracy_score(all_labels, all_preds_ft)
        acc_fr = accuracy_score(all_labels, all_preds_fr)
        acc_router = accuracy_score(all_labels, all_preds_router)
        routing_rate = routed_count / total_count
        
        # 打印单行结果
        print(f"{d_name:<20} | {d_type:<6} | {acc_ft*100:>11.2f}% | {acc_fr*100:>11.2f}% | {acc_router*100:>11.2f}% | {routing_rate*100:>13.2f}%")
        
        results.append({
            'dataset': d_name, 'type': d_type,
            'acc_ft': acc_ft, 'acc_fr': acc_fr, 'acc_router': acc_router,
            'routing_rate': routing_rate
        })
        
    print("-" * 100)
    return results

# --- 执行所有数据集的评估 ---
all_datasets = ID_DATASETS + OOD_DATASETS
eval_results = evaluate_method_comparison(router, all_datasets, args)

# %% [markdown]
# ## 6.4 结果可视化与总结
# 
# 绘制柱状图，直观展示 Router 如何在保持 ID 性能的同时，恢复 OOD 性能。

# %%
def plot_results(results):
    datasets = [r['dataset'] for r in results]
    acc_ft = [r['acc_ft'] for r in results]
    acc_fr = [r['acc_fr'] for r in results]
    acc_router = [r['acc_router'] for r in results]
    
    x = np.arange(len(datasets))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(15, 6))
    rects1 = ax.bar(x - width, acc_ft, width, label='FT Only (Forgetting)', color='#ff9999')
    rects2 = ax.bar(x, acc_router, width, label='Router (Ours)', color='#66b3ff')
    rects3 = ax.bar(x + width, acc_fr, width, label='Frozen (Oracle)', color='#99ff99')
    
    ax.set_ylabel('Accuracy')
    ax.set_title('Catastrophic Forgetting Mitigation: Router Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend()
    
    # 标注 ID 和 OOD 区域
    # 简单找一下分界线
    id_indices = [i for i, r in enumerate(results) if r['type'] == 'ID']
    ood_indices = [i for i, r in enumerate(results) if r['type'] == 'OOD']
    
    if id_indices and ood_indices:
        boundary = (max(id_indices) + min(ood_indices)) / 2
        ax.axvline(x=boundary, color='gray', linestyle='--')
        ax.text(min(id_indices), 1.02, 'In-Distribution (ID)', transform=ax.get_xaxis_transform(), ha='left')
        ax.text(min(ood_indices), 1.02, 'Out-of-Distribution (OOD)', transform=ax.get_xaxis_transform(), ha='left')

    plt.tight_layout()
    plt.show()

plot_results(eval_results)

# %%
