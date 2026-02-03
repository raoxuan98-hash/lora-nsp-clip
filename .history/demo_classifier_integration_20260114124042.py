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
# ## 6. 分类器构建函数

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
        self.num_id_classes = 0  # ID类别数量
    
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
        self.num_id_classes = len(unique_classes)
        print(f"Low-rank QDA 分类器训练完成。训练类别数: {self.num_id_classes}")
    
    @torch.no_grad()
    def predict_proba(self, features, total_classes=None):
        """
        预测概率
        
        Args:
            features: 特征张量 (B, D)
            total_classes: 总类别数（包括ID和OOD），如果为None则只返回ID类别概率
        
        Returns:
            torch.Tensor: 预测概率 (B, C)
                - 如果total_classes为None：返回ID类别概率 (B, num_id_classes)
                - 如果total_classes指定：返回扩展概率 (B, total_classes)，OOD类别概率为0
        """
        if not self.fitted:
            raise ValueError("分类器尚未训练！")
        
        # 获取ID类别概率
        id_probs = self.classifier.predict_proba(features)
        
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

class ZeroShotClassifier:
    """
    零样本分类器
    
    Args:
        model: CLIP模型
        processor: 文本处理器
        device: 设备
        temperature: 温度参数，用于缩放logits，使概率分布更平滑
                   temperature > 1.0: 概率分布更平滑
                   temperature = 5.0: 推荐默认值（匹配logit_scale.exp()约4-5）
                   temperature = 1.0: 无缩放
                   temperature < 1.0: 概率分布更尖锐
    """
    def __init__(self, model, processor, device, temperature=5.0):
        self.model = model
        self.processor = processor
        self.device = device
        self.temperature = temperature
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
        # 应用温度缩放：降低logits的尺度，使softmax输出更平滑
        return F.softmax(logits / self.temperature, dim=-1)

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
        self.zeroshot_raw_logits_cache = {}  # 存储原始logits（未应用温度缩放）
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
    
    @torch.no_grad()
    def get_zeroshot_raw_logits(self, features, class_names, dataset_key):
        """
        获取零样本分类器的原始logits（未应用温度缩放），使用缓存
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
            dataset_key: 数据集标识符，用于缓存
            
        Returns:
            torch.Tensor: 零样本分类器的原始logits (B, C)
        """
        if dataset_key not in self.zeroshot_raw_logits_cache:
            # 计算原始logits（未应用温度缩放）
            classifier_head = self.zeroshot_classifier.get_classifier_head(class_names)
            logit_scale = self.zeroshot_classifier.model.logit_scale.exp()
            raw_logits = logit_scale * (features @ classifier_head)
            self.zeroshot_raw_logits_cache[dataset_key] = raw_logits
        
        return self.zeroshot_raw_logits_cache[dataset_key]
    
    @torch.no_grad()
    def get_zeroshot_logits_with_temperature(self, features, class_names, dataset_key, temperature):
        """
        获取零样本分类器的logits，应用指定温度缩放
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
            dataset_key: 数据集标识符，用于缓存
            temperature: 温度参数
            
        Returns:
            torch.Tensor: 应用温度缩放后的logits (B, C)
        """
        # 获取原始logits并应用温度缩放
        raw_logits = self.get_zeroshot_raw_logits(features, class_names, dataset_key)
        return raw_logits / temperature
    
    def clear_cache(self):
        """清空所有缓存"""
        self.qda_logits_cache.clear()
        self.zeroshot_raw_logits_cache.clear()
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
        预测概率，使用缓存的logits，统一处理ID和OOD数据
        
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
        if self.num_id_classes is not None and self.num_id_classes > 0:
            # 获取扩展后的QDA概率（包括OOD类别，但为0）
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
    logit_cache, features_cache, labels_cache, args, class_names, alphas, dataset_type='id'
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
    
    Returns:
        dict: 包含不同 alpha 值的评估结果
    """
    print(f"\n评估不同 alpha 值的集成分类器性能 (dataset_type={dataset_type})...")
    
    results = {}
    
    for alpha in alphas:
        print(f"Evaluating alpha = {alpha:.2f}")
        
        ensemble_classifier = EnsembleClassifier(logit_cache, alpha)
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

def evaluate_temperature_scaling(
    model, processor, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, 
    args, unified_class_names, num_id_classes, temperatures, alphas=None
):
    """
    评估不同温度值对zero-shot分类器和集成分类器性能的影响
    
    Args:
        model: CLIP模型
        processor: 文本处理器
        id_features_cache: ID数据集特征缓存
        id_labels_cache: ID数据集标签缓存
        ood_features_cache: OOD数据集特征缓存
        ood_labels_cache: OOD数据集标签缓存
        args: 配置参数
        unified_class_names: 统一的类别名称列表（ID + OOD）
        num_id_classes: ID类别数量
        temperatures: 温度值列表
        alphas: 可选的alpha值列表，如果提供则同时评估集成分类器
    
    Returns:
        dict: 包含不同温度值的评估结果
    """
    print("\n=== 评估温度缩放对性能的影响 ===")
    
    results = {}
    
    for temp in temperatures:
        print(f"\n=== Temperature = {temp:.2f} ===")
        
        # 创建具有指定温度的zero-shot分类器
        zeroshot_classifier = ZeroShotClassifier(model, processor, args.device, temperature=temp)
        
        # 清空缓存（因为温度改变）
        logit_cache = LogitCache(None, zeroshot_classifier)
        
        # 评估zero-shot分类器
        print("\n评估 Zero-shot Classifier (ID)")
        zeroshot_id_result = evaluate_classifier(
            zeroshot_classifier, id_features_cache, id_labels_cache, 
            args, unified_class_names[:num_id_classes], dataset_type='id'
        )
        
        print("\n评估 Zero-shot Classifier (OOD)")
        zeroshot_ood_result = evaluate_classifier(
            zeroshot_classifier, ood_features_cache, ood_labels_cache, 
            args, unified_class_names, dataset_type='ood'
        )
        
        temp_result = {
            'zeroshot_id': zeroshot_id_result,
            'zeroshot_ood': zeroshot_ood_result
        }
        
        # 如果需要评估集成分类器
        if alphas is not None:
            # 重新构建QDA分类器和缓存
            all_id_feats, all_id_labels = extract_all_id_features_and_labels(
                model, ID_DATASETS, args, test_transform, args.device
            )
            qda_classifier = LowRankQDAClassifier(model, args.device)
            qda_classifier.fit(all_id_feats, all_id_labels)
            
            logit_cache = LogitCache(qda_classifier, zeroshot_classifier)
            
            # 评估集成分类器
            print("\n评估集成分类器在不同 alpha 值下的性能")
            ensemble_id_results = evaluate_ensemble_alpha(
                logit_cache, id_features_cache, id_labels_cache, args, 
                unified_class_names[:num_id_classes], alphas, dataset_type='id'
            )
            ensemble_ood_results = evaluate_ensemble_alpha(
                logit_cache, ood_features_cache, ood_labels_cache, args, 
                unified_class_names, alphas, dataset_type='ood'
            )
            
            temp_result['ensemble_id'] = ensemble_id_results
            temp_result['ensemble_ood'] = ensemble_ood_results
        
        results[temp] = temp_result
    
    return results

def find_best_temperature_and_alpha(temperature_results, alphas, baseline_zeroshot_id, baseline_zeroshot_ood):
    """
    寻找最佳的温度和alpha组合
    
    Args:
        temperature_results: 温度评估结果
        alphas: alpha值列表
        baseline_zeroshot_id: 基线zero-shot的ID准确度
        baseline_zeroshot_ood: 基线zero-shot的OOD准确度
    
    Returns:
        dict: 包含最佳参数和结果
    """
    print("\n=== 寻找最佳温度和alpha组合 ===")
    
    best_combination = None
    best_score = -1
    
    for temp, temp_results in temperature_results.items():
        for alpha in alphas:
            id_acc = temp_results['ensemble_id'][alpha]['accuracy']
            ood_acc = temp_results['ensemble_ood'][alpha]['accuracy']
            
            # 计算综合分数：ID性能提升 + OOD性能保持
            id_improvement = id_acc - baseline_zeroshot_id
            ood_drop = baseline_zeroshot_ood - ood_acc
            
            # 目标：ID性能提升 > 0，OOD性能下降 < 5%
            if id_improvement > 0 and ood_drop < 0.05:
                # 综合分数：ID准确度 + OOD准确度
                total_score = id_acc + ood_acc
                if total_score > best_score:
                    best_score = total_score
                    best_combination = {
                        'temperature': temp,
                        'alpha': alpha,
                        'id_accuracy': id_acc,
                        'ood_accuracy': ood_acc,
                        'id_improvement': id_improvement,
                        'ood_drop': ood_drop
                    }
    
    if best_combination is None:
        print("未找到满足条件的组合，使用ID性能最好的组合")
        best_score = -1
        for temp, temp_results in temperature_results.items():
            for alpha in alphas:
                id_acc = temp_results['ensemble_id'][alpha]['accuracy']
                ood_acc = temp_results['ensemble_ood'][alpha]['accuracy']
                
                if id_acc > best_score:
                    best_score = id_acc
                    best_combination = {
                        'temperature': temp,
                        'alpha': alpha,
                        'id_accuracy': id_acc,
                        'ood_accuracy': ood_acc,
                        'id_improvement': id_acc - baseline_zeroshot_id,
                        'ood_drop': baseline_zeroshot_ood - ood_acc
                    }
    
    return best_combination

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

# 构建分类器
qda_classifier = LowRankQDAClassifier(model, DEVICE)
qda_classifier.fit(all_id_feats, all_id_labels)

zeroshot_classifier = ZeroShotClassifier(model, processor, DEVICE)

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
    logit_cache, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], alphas, dataset_type='id'
)

# 评估集成分类器在OOD数据集上的性能（使用统一标签空间）
print("\n=== Evaluating Ensemble Classifier on OOD Datasets ===")
ensemble_results_ood = evaluate_ensemble_alpha(
    logit_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, alphas, dataset_type='ood'
)

# 评估混合数据集性能（真正混合ID和OOD）
print("\n=== Evaluating Ensemble Classifier on Mixed Datasets ===")
ensemble_results_mixed = evaluate_ensemble_alpha_mixed(
    logit_cache, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache, args, unified_class_names, num_id_classes, alphas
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
# ## 9. 温度缩放调优

# %%
# 定义温度搜索范围
# 由于logit_scale.exp()通常在4-5左右，我们尝试1.0-10.0的温度范围
temperatures = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
alphas_for_temp = np.linspace(0, 1, 11)  # 0, 0.1, 0.2, ..., 1.0

print(f"\n=== 开始温度缩放调优 ===")
print(f"温度范围: {temperatures}")
print(f"Alpha范围: {list(alphas_for_temp)}")

# 评估不同温度下的性能
temperature_results = evaluate_temperature_scaling(
    model, processor, id_features_cache, id_labels_cache, ood_features_cache, ood_labels_cache,
    args, unified_class_names, num_id_classes, temperatures, alphas_for_temp
)

# 寻找最佳温度和alpha组合
baseline_zeroshot_id = zeroshot_result_id['accuracy']
baseline_zeroshot_ood = zeroshot_result_ood['accuracy']

best_combination = find_best_temperature_and_alpha(
    temperature_results, alphas_for_temp, baseline_zeroshot_id, baseline_zeroshot_ood
)

# 打印最佳组合
print("\n=== 最佳温度和Alpha组合 ===")
print(f"最佳温度: {best_combination['temperature']:.2f}")
print(f"最佳Alpha: {best_combination['alpha']:.2f}")
print(f"ID准确度: {best_combination['id_accuracy']:.4f}")
print(f"OOD准确度: {best_combination['ood_accuracy']:.4f}")
print(f"ID准确度提升: {best_combination['id_improvement']:.4f}")
print(f"OOD准确度下降: {best_combination['ood_drop']:.4f}")

# 可视化温度对zero-shot分类器的影响
plt.figure(figsize=(15, 5))

# 子图1: 温度对ID准确度的影响
plt.subplot(1, 3, 1)
temps_list = list(temperature_results.keys())
zeroshot_id_accs = [temperature_results[t]['zeroshot_id']['accuracy'] for t in temps_list]
plt.plot(temps_list, zeroshot_id_accs, marker='o', color='blue', label='Zero-shot (ID)')
plt.axhline(y=baseline_zeroshot_id, color='g', linestyle='--', label='Baseline (No Temp)')
plt.axvline(x=best_combination['temperature'], color='r', linestyle=':', label=f'Best Temp: {best_combination["temperature"]:.2f}')
plt.xlabel('Temperature')
plt.ylabel('Accuracy')
plt.title('Temperature Impact on Zero-shot (ID)')
plt.legend()
plt.grid(True)

# 子图2: 温度对OOD准确度的影响
plt.subplot(1, 3, 2)
zeroshot_ood_accs = [temperature_results[t]['zeroshot_ood']['accuracy'] for t in temps_list]
plt.plot(temps_list, zeroshot_ood_accs, marker='s', color='orange', label='Zero-shot (OOD)')
plt.axhline(y=baseline_zeroshot_ood, color='g', linestyle='--', label='Baseline (No Temp)')
plt.axvline(x=best_combination['temperature'], color='r', linestyle=':', label=f'Best Temp: {best_combination["temperature"]:.2f}')
plt.xlabel('Temperature')
plt.ylabel('Accuracy')
plt.title('Temperature Impact on Zero-shot (OOD)')
plt.legend()
plt.grid(True)

# 子图3: 最佳温度下不同alpha的性能
plt.subplot(1, 3, 3)
best_temp = best_combination['temperature']
best_temp_id_accs = [temperature_results[best_temp]['ensemble_id'][a]['accuracy'] for a in alphas_for_temp]
best_temp_ood_accs = [temperature_results[best_temp]['ensemble_ood'][a]['accuracy'] for a in alphas_for_temp]
plt.plot(alphas_for_temp, best_temp_id_accs, marker='o', color='blue', label='ID (with Temp)')
plt.plot(alphas_for_temp, best_temp_ood_accs, marker='s', color='orange', label='OOD (with Temp)')
plt.axhline(y=baseline_zeroshot_id, color='g', linestyle='--', label='Baseline Zero-shot (ID)')
plt.axhline(y=baseline_zeroshot_ood, color='gray', linestyle='--', label='Baseline Zero-shot (OOD)')
plt.axvline(x=best_combination['alpha'], color='r', linestyle=':', label=f'Best Alpha: {best_combination["alpha"]:.2f}')
plt.xlabel('Alpha (QDA Weight)')
plt.ylabel('Accuracy')
plt.title(f'Ensemble Performance (Temp={best_temp:.2f})')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 比较无温度缩放和有温度缩放的性能
print("\n=== 性能对比：无温度缩放 vs 有温度缩放 ===")
print(f"\n无温度缩放 (Temperature=1.0, Alpha={best_alpha:.2f}):")
print(f"  ID准确度: {best_accuracy_id:.4f}")
print(f"  OOD准确度: {best_accuracy_ood:.4f}")

print(f"\n有温度缩放 (Temperature={best_combination['temperature']:.2f}, Alpha={best_combination['alpha']:.2f}):")
print(f"  ID准确度: {best_combination['id_accuracy']:.4f}")
print(f"  OOD准确度: {best_combination['ood_accuracy']:.4f}")

if best_combination['id_accuracy'] > best_accuracy_id:
    print(f"\n✓ 温度缩放成功！ID准确度提升了 {(best_combination['id_accuracy'] - best_accuracy_id):.4f}")
else:
    print(f"\n✗ 温度缩放未改善ID准确度")

# %% [markdown]
# ## 10. 结果分析

# %%
# 分析 alpha 值对性能的影响（ID和OOD）
plt.figure(figsize=(12, 6))
plt.plot(alphas, [ensemble_results_id[alpha]['accuracy'] for alpha in alphas], marker='o', label='ID Ensemble')
plt.plot(alphas, [ensemble_results_ood[alpha]['accuracy'] for alpha in alphas], marker='s', label='OOD Ensemble')
plt.axhline(y=float(qda_result['accuracy']), color='r', linestyle='--', label='QDA Only (ID)')
plt.axhline(y=float(zeroshot_result_id['accuracy']), color='g', linestyle='--', label='Zero-shot Only (ID)')
plt.axhline(y=float(zeroshot_result_ood['accuracy']), color='b', linestyle='--', label='Zero-shot Only (OOD)')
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
