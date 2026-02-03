# %% [markdown]
# # 自适应集成分类系统：基于OOD检测的动态路由
# 
# 结合 demo_classifier_integration.py 和 demo_ood.py 的优势：
# 1. **OOD检测**：使用 low-rank QDA 检测器判断样本是否为 OOD
# 2. **动态分类**：
#    - ID样本：使用集成分类器 (QDA + 零样本)
#    - OOD样本：回退到零样本分类器
# 
# 目标：在ID数据上提升准确度，在OOD数据上保持泛化能力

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
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt

# 导入自定义模块
from utils_data import get_xtail_trainloader, get_transforms, Flickr8kDataset, MergedReferenceDataset
from models.clip import get_clip_model
from models.utils import feature_distillation_loss, EMASmooth, cross_modal_distillation_loss

# 导入分类器模块
from classifier.gaussian_classifier import LinearLDAClassifier, LowRankGaussianDA
from classifier.da_classifier_builder import LDAClassifierBuilder, RegularQDAClassifierBuilder, LowRankQDAClassifierBuilder
from classifier.gaussian_statistics import GaussianStatistics

# 从 demo_classifier_integration.py 导入 LowRankQDAClassifier
# 这里我们直接在文件中定义，避免循环导入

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
ID_DATASETS = ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]
OOD_DATASETS = ["dtd", "eurosat", "mnist", "sun397"]

print(f"ID Datasets (Training): {ID_DATASETS}")
print(f"OOD Datasets (Evaluation): {OOD_DATASETS}")

# 参数配置
ROOT = "/home/raoxuan/projects/data/X-TAIL/"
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
REFERENCE_DATASET = "flickr8k"
FD_WEIGHT = 1.0
CD_WEIGHT = 1.0

# 自适应分类器参数
ENSEMBLE_ALPHA = 0.5  # 集成权重，0=纯零样本，1=纯QDA
RECALL_TARGET = 0.95  # ID召回率目标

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
# 初始化 CLIP 模型
model, processor = get_clip_model(args, train_mode='lora')
model.to(DEVICE)

# 初始化预训练模型 (Frozen)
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
reference_loader = None
if args.iterations > 0 and args.reference_dataset == "flickr8k":
    try:
        ref_dataset_obj = Flickr8kDataset(root="/data1/open_datasets/flickr8k/")
        raw_ref_loader = ref_dataset_obj.return_loader(batch_size=32, shuffle=False, num_workers=4)
        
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
        reference_loader = torch.utils.data.DataLoader(
            merged_ref_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True
        )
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
    """在多个 ID 数据集上联合微调 CLIP 的视觉编码器"""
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
        
        fd_loss_value = 0.0
        cd_loss_value = 0.0
        cosine_sim_value = 0.0
        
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
    print("Joint Fine-tuning Completed.")
else:
    print("Skipping fine-tuning (ITERATIONS = 0). Using pre-trained model directly.")
    model.eval()

# %% [markdown]
# ## 5. 特征提取函数

# %%
@torch.no_grad()
def extract_features(model, dataset_names, args, transform, device, batch_size=256, use_train=True):
    """提取并缓存数据集的特征"""
    print(f"\n提取特征: {dataset_names}")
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
    """提取所有 ID 数据集的特征和标签，统一标签偏移"""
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
# ## 6. Low-rank QDA OOD检测器

# %%
class LowRankQDA_OODDetector:
    """
    基于 Low-rank QDA 的 OOD 检测器
    
    使用 ClassifierBasedOODDetector 的逻辑，但专门为 Low-rank QDA 优化
    """
    def __init__(self, model, **classifier_kwargs):
        """
        Args:
            model: CLIP模型
            classifier_kwargs: 分类器参数 (qda_reg_alpha1, qda_reg_alpha2, qda_reg_alpha3, rank)
        """
        self.model = model
        self.classifier_kwargs = classifier_kwargs
        self.classifier = None
        self.fitted = False
        self.num_id_classes = 0
    
    @torch.no_grad()
    def fit(self, all_features, all_labels, device):
        """
        从预计算的特征训练检测器
        
        Args:
            all_features: 预计算的特征 numpy 数组 (N, D)
            all_labels: 对应的标签 numpy 数组 (N,)
            device: 设备
        """
        print(f"\n训练 Low-rank QDA OOD 检测器...")
        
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
            qda_reg_alpha1=self.classifier_kwargs.get('qda_reg_alpha1', 0.2),
            qda_reg_alpha2=self.classifier_kwargs.get('qda_reg_alpha2', 2.0),
            qda_reg_alpha3=self.classifier_kwargs.get('qda_reg_alpha3', 0.4),
            rank=self.classifier_kwargs.get('rank', 64),
            device=device,
            temperature=1.0
        )
        
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        self.num_id_classes = len(unique_classes)
        print(f"Low-rank QDA OOD 检测器训练完成。训练类别数: {self.num_id_classes}")
    
    @torch.no_grad()
    def predict_score(self, features, device, batch_size=512):
        """
        计算 OOD 分数 (1 - Max_Posterior_Probability)
        
        Args:
            features: 预计算的特征张量 (N, D)
            device: 计算设备
            batch_size: 批次大小
        
        Returns:
            np.array: OOD 分数数组，越大越可能是 OOD
        """
        if not self.fitted:
            raise ValueError("Detector not fitted yet!")
        
        features = features.to(device)
        total_samples = features.shape[0]
        scores = []
        
        for i in tqdm(range(0, total_samples, batch_size), desc="Scoring OOD"):
            batch_feats = features[i:i+batch_size]
            
            # 获取预测概率
            probs = self.classifier.predict_proba(batch_feats)
            
            # 取最大概率
            max_probs = torch.max(probs, dim=1)[0]
            
            # 转换为 OOD 分数 (越大越 OOD)
            batch_scores = 1.0 - max_probs
            
            scores.extend(batch_scores.cpu().numpy())
        
        return np.array(scores)

# %% [markdown]
# ## 7. 零样本分类器

# %%
class ZeroShotClassifier:
    """零样本分类器"""
    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device
        self.classifier_heads = {}
    
    @torch.no_grad()
    def get_classifier_head(self, class_names):
        """获取特定类别列表的分类头"""
        key = tuple(class_names)
        if key not in self.classifier_heads:
            templates = [lambda x: f"a photo of a {x}."]
            self.classifier_heads[key] = build_zeroshot_classifier(
                self.model, class_names, templates, self.processor, self.device
            )
        
        return self.classifier_heads[key]
    
    @torch.no_grad()
    def predict_proba(self, features, class_names):
        """预测概率"""
        classifier_head = self.get_classifier_head(class_names)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * (features @ classifier_head)
        return F.softmax(logits, dim=-1)

# %% [markdown]
# ## 8. 自适应集成分类器

# %%
class AdaptiveEnsembleClassifier:
    """
    自适应集成分类器：根据 OOD 检测结果动态路由
    
    - ID 样本：使用集成分类器 (α × QDA + (1-α) × 零样本)
    - OOD 样本：仅使用零样本分类器
    """
    def __init__(
        self,
        model,
        ood_detector,
        zeroshot_classifier,
        qda_classifier,
        device,
        ensemble_alpha=0.5,
        recall_target=0.95
    ):
        """
        Args:
            model: CLIP 模型
            ood_detector: LowRankQDA_OODDetector 实例
            zeroshot_classifier: ZeroShotClassifier 实例
            qda_classifier: LowRankQDAClassifier 实例（来自 demo_classifier_integration.py）
            device: 设备
            ensemble_alpha: 集成权重 (0=纯零样本, 1=纯QDA)
            recall_target: ID 召回率目标，用于校准阈值
        """
        self.model = model
        self.ood_detector = ood_detector
        self.zeroshot_classifier = zeroshot_classifier
        self.qda_classifier = qda_classifier
        self.device = device
        self.ensemble_alpha = ensemble_alpha
        self.recall_target = recall_target
        
        self.ood_threshold = None
        self.calibrated = False
    
    def calibrate_threshold(self, id_features):
        """
        校准 OOD 检测阈值
        
        Args:
            id_features: ID 训练特征，用于确定阈值
        """
        print(f"\n校准 OOD 检测阈值 (目标 ID 召回率: {self.recall_target*100}%)...")
        
        # 计算 ID 数据的分数
        id_scores = self.ood_detector.predict_score(
            id_features, self.device, batch_size=1024
        )
        
        # 阈值是分数的第 95 百分位 (95% 的 ID 数据分数小于此值)
        self.ood_threshold = np.percentile(id_scores, self.recall_target * 100)
        self.calibrated = True
        
        print(f"OOD 检测阈值已设定为: {self.ood_threshold:.4f}")
        print(f"预期 ID 召回率: {self.recall_target*100:.1f}%")
        
        # 验证实际的 ID 召回率
        actual_recall = np.mean(id_scores <= self.ood_threshold)
        print(f"实际 ID 召回率: {actual_recall*100:.1f}%")
    
    @torch.no_grad()
    def predict(self, features, class_names, return_routing_info=False):
        """
        自适应预测
        
        Args:
            features: 特征张量 (B, D)
            class_names: 类别名称列表
            return_routing_info: 是否返回路由信息
        
        Returns:
            probs: 预测概率 (B, C)
            routing_info (可选): dict 包含 is_ood_mask 和 ood_scores
        """
        if not self.calibrated:
            raise ValueError("Threshold not calibrated! Call calibrate_threshold() first.")
        
        batch_size = features.shape[0]
        
        # --- 1. OOD 检测 ---
        ood_scores = self.ood_detector.predict_score(
            features, self.device, batch_size=batch_size
        )
        is_ood_mask = ood_scores > self.ood_threshold  # True = OOD, False = ID
        
        # --- 2. 预测概率 ---
        
        # 初始化最终概率
        final_probs = torch.zeros(batch_size, len(class_names)).to(self.device)
        
        # 分离 ID 和 OOD 样本
        id_indices = np.where(~is_ood_mask)[0]
        ood_indices = np.where(is_ood_mask)[0]
        
        # --- ID 样本：使用集成分类器 ---
        if len(id_indices) > 0:
            id_features = features[id_indices]
            
            # 零样本概率
            zeroshot_probs = self.zeroshot_classifier.predict_proba(id_features, class_names)
            
            # QDA 概率 (只对 ID 类别有定义，OOD 类别概率为 0)
            qda_probs = self.qda_classifier.predict_proba(
                id_features, total_classes=len(class_names)
            )
            
            # 集成
            ensemble_probs = (1 - self.ensemble_alpha) * zeroshot_probs + self.ensemble_alpha * qda_probs
            final_probs[id_indices] = ensemble_probs
        
        # --- OOD 样本：仅使用零样本分类器 ---
        if len(ood_indices) > 0:
            ood_features = features[ood_indices]
            zeroshot_probs = self.zeroshot_classifier.predict_proba(ood_features, class_names)
            final_probs[ood_indices] = zeroshot_probs
        
        if return_routing_info:
            return final_probs, {
                'is_ood_mask': is_ood_mask,
                'ood_scores': ood_scores,
                'threshold': self.ood_threshold,
                'num_id_samples': len(id_indices),
                'num_ood_samples': len(ood_indices)
            }
        else:
            return final_probs

# %% [markdown]
# ## 9. 评估函数

# %%
def build_unified_class_names(id_datasets, ood_datasets, args):
    """构建统一的类别名称列表"""
    unified_class_names = []
    
    for d_name in id_datasets:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        unified_class_names.extend(c_names)
    
    for d_name in ood_datasets:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        unified_class_names.extend(c_names)
    
    num_id_classes = sum(len(get_xtail_trainloader(root=args.root, dataset_name=d_name, 
                                                  transform_train=None, transform_test=None, 
                                                  num_shots=args.num_shots, batch_size=32)[3]) 
                        for d_name in id_datasets)
    
    print(f"Total ID classes: {num_id_classes}")
    print(f"Total OOD classes: {len(unified_class_names) - num_id_classes}")
    print(f"Total unified classes: {len(unified_class_names)}")
    
    return unified_class_names, num_id_classes

def evaluate_adaptive_classifier(
    adaptive_classifier,
    features_cache,
    labels_cache,
    args,
    unified_class_names,
    num_id_classes,
    dataset_type='mixed'
):
    """
    评估自适应分类器的性能
    
    Args:
        adaptive_classifier: AdaptiveEnsembleClassifier 实例
        features_cache: 特征缓存
        labels_cache: 标签缓存
        args: 配置参数
        unified_class_names: 统一的类别名称列表
        num_id_classes: ID 类别数量
        dataset_type: 'id', 'ood', 或 'mixed'
    
    Returns:
        dict: 评估结果
    """
    print(f"\n评估自适应分类器性能 ({dataset_type})...")
    
    # 计算标签偏移
    dataset_label_offsets = {}
    label_offset = 0
    
    if dataset_type == 'id' or dataset_type == 'mixed':
        for d_name in ID_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            dataset_label_offsets[d_name] = label_offset
            label_offset += len(c_names)
    
    if dataset_type == 'ood' or dataset_type == 'mixed':
        ood_offset = num_id_classes
        for d_name in OOD_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(
                root=args.root, dataset_name=d_name,
                transform_train=None, transform_test=None,
                num_shots=args.num_shots, batch_size=32
            )
            dataset_label_offsets[d_name] = ood_offset
            ood_offset += len(c_names)
    
    # 合并特征和标签
    all_features = []
    all_labels = []
    
    datasets_to_eval = ID_DATASETS if dataset_type == 'id' else (OOD_DATASETS if dataset_type == 'ood' else ID_DATASETS + OOD_DATASETS)
    
    for d_name in datasets_to_eval:
        if d_name not in features_cache:
            continue
            
        feats = features_cache[d_name].to(args.device)
        lbls = labels_cache[d_name]
        
        all_features.append(feats)
        offset = dataset_label_offsets.get(d_name, 0)
        all_labels.append(lbls + offset)
    
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # 预测
    probs, routing_info = adaptive_classifier.predict(
        all_features, unified_class_names, return_routing_info=True
    )
    
    preds = torch.argmax(probs, dim=1)
    
    # 计算准确度
    accuracy = accuracy_score(all_labels.numpy(), preds.cpu().numpy())
    
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"Routing: ID={routing_info['num_id_samples']}, OOD={routing_info['num_ood_samples']}")
    print(f"OOD Ratio: {routing_info['num_ood_samples']/(routing_info['num_id_samples']+routing_info['num_ood_samples'])*100:.2f}%")
    
    return {
        'accuracy': accuracy,
        'routing_info': routing_info
    }

# %% [markdown]
# ## 10. 主流程执行

# %%
print("\n" + "="*80)
print("开始执行自适应集成分类系统")
print("="*80)

# 获取数据变换
train_transform, test_transform = get_transforms(ID_DATASETS[0])

# 提取 ID 特征（用于训练和校准）
print("\n=== 提取 ID 特征 ===")
id_features_cache, id_labels_cache = extract_features(
    model, ID_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# 提取用于训练的所有 ID 特征和标签（统一标签偏移）
all_id_feats, all_id_labels = extract_all_id_features_and_labels(
    model, ID_DATASETS, args, test_transform, DEVICE
)

# 提取 OOD 特征（用于评估）
print("\n=== 提取 OOD 特征 ===")
ood_features_cache, ood_labels_cache = extract_features(
    model, OOD_DATASETS, args, test_transform, DEVICE, batch_size=256, use_train=True
)

# 构建统一的类别名称列表
unified_class_names, num_id_classes = build_unified_class_names(ID_DATASETS, OOD_DATASETS, args)

# %% [markdown]
# ## 11. 训练 QDA 分类器和 OOD 检测器

# %%
print("\n=== 训练 QDA 分类器和 OOD 检测器 ===")

# 训练 Low-rank QDA 分类器（用于集成）
# 定义 LowRankQDAClassifier 类
class LowRankQDAClassifier:
    """
    基于 LowRankGaussianDA 的分类器
    """
    def __init__(self, model, device, temperature=1.0):
        self.model = model
        self.device = device
        self.classifier = None
        self.fitted = False
        self.num_id_classes = 0
        self.temperature = temperature
    
    @torch.no_grad()
    def fit(self, all_features, all_labels, zeroshot_classifier=None, zeroshot_class_names=None):
        """从预计算的特征训练分类器"""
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
        
        self.classifier = builder.build(stats_dict)
        self.fitted = True
        self.num_id_classes = len(unique_classes)
        print(f"Low-rank QDA 分类器训练完成。训练类别数: {self.num_id_classes}")
    
    @torch.no_grad()
    def predict_proba(self, features, total_classes=None, temperature=None):
        """预测概率"""
        if not self.fitted:
            raise ValueError("分类器尚未训练！")
        
        # 确定使用的温度值
        if temperature is not None:
            temp = temperature
        else:
            temp = self.temperature
        
        # 获取ID类别概率
        id_probs = self.classifier.predict_proba(features, temperature=temp)
        
        # 如果没有指定总类别数，直接返回ID类别概率
        if total_classes is None:
            return id_probs
        
        # 扩展到完整的标签空间
        batch_size = features.shape[0]
        num_ood_classes = total_classes - self.num_id_classes
        
        if num_ood_classes > 0:
            zeros = torch.zeros(batch_size, num_ood_classes, device=self.device)
            extended_probs = torch.cat([id_probs, zeros], dim=1)
        else:
            extended_probs = id_probs
        
        return extended_probs

qda_classifier = LowRankQDAClassifier(model, DEVICE, temperature=0.035)
qda_classifier.fit(all_id_feats, all_id_labels)

# 训练 Low-rank QDA OOD 检测器
ood_detector = LowRankQDA_OODDetector(
    model,
    qda_reg_alpha1=0.2,
    qda_reg_alpha2=2.0,
    qda_reg_alpha3=0.4,
    rank=64
)
ood_detector.fit(all_id_feats, all_id_labels, DEVICE)

# 构建零样本分类器
zeroshot_classifier = ZeroShotClassifier(model, processor, DEVICE)

print("\n分类器和检测器训练完成")

# %% [markdown]
# ## 12. 初始化自适应分类器并校准阈值

# %%
print("\n=== 初始化自适应分类器 ===")

adaptive_classifier = AdaptiveEnsembleClassifier(
    model=model,
    ood_detector=ood_detector,
    zeroshot_classifier=zeroshot_classifier,
    qda_classifier=qda_classifier,
    device=DEVICE,
    ensemble_alpha=ENSEMBLE_ALPHA,
    recall_target=RECALL_TARGET
)

# 使用 ID 训练特征校准阈值
id_train_feats_tensor = torch.from_numpy(all_id_feats).float()
adaptive_classifier.calibrate_threshold(id_train_feats_tensor)

# %% [markdown]
# ## 13. 评估自适应分类器

# %%
print("\n" + "="*80)
print("评估自适应分类器性能")
print("="*80)

# 合并特征缓存
all_features_cache = {**id_features_cache, **ood_features_cache}
all_labels_cache = {**id_labels_cache, **ood_labels_cache}

# 评估在混合数据集上的性能
mixed_result = evaluate_adaptive_classifier(
    adaptive_classifier,
    all_features_cache,
    all_labels_cache,
    args,
    unified_class_names,
    num_id_classes,
    dataset_type='mixed'
)

# 评估在 ID 数据集上的性能
id_result = evaluate_adaptive_classifier(
    adaptive_classifier,
    id_features_cache,
    id_labels_cache,
    args,
    unified_class_names[:num_id_classes],
    num_id_classes,
    dataset_type='id'
)

# 评估在 OOD 数据集上的性能
ood_result = evaluate_adaptive_classifier(
    adaptive_classifier,
    ood_features_cache,
    ood_labels_cache,
    args,
    unified_class_names,
    num_id_classes,
    dataset_type='ood'
)

# %% [markdown]
# ## 14. 对比评估

# %%
print("\n" + "="*80)
print("对比不同方法的性能")
print("="*80)

# 评估纯零样本分类器
def evaluate_zeroshot_only(zeroshot_classifier, features_cache, labels_cache, args, class_names, dataset_type):
    """评估纯零样本分类器"""
    print(f"\n评估零样本分类器 ({dataset_type})...")
    
    datasets_to_eval = ID_DATASETS if dataset_type == 'id' else (OOD_DATASETS if dataset_type == 'ood' else ID_DATASETS + OOD_DATASETS)
    
    all_preds = []
    all_labels = []
    
    # 计算标签偏移
    dataset_label_offsets = {}
    label_offset = 0
    
    if dataset_type == 'id' or dataset_type == 'mixed':
        for d_name in ID_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(root=args.root, dataset_name=d_name, 
                                                    transform_train=None, transform_test=None,
                                                    num_shots=args.num_shots, batch_size=32)
            dataset_label_offsets[d_name] = label_offset
            label_offset += len(c_names)
    
    if dataset_type == 'ood' or dataset_type == 'mixed':
        ood_offset = num_id_classes
        for d_name in OOD_DATASETS:
            _, _, _, c_names = get_xtail_trainloader(root=args.root, dataset_name=d_name,
                                                    transform_train=None, transform_test=None,
                                                    num_shots=args.num_shots, batch_size=32)
            dataset_label_offsets[d_name] = ood_offset
            ood_offset += len(c_names)
    
    for d_name in datasets_to_eval:
        if d_name not in features_cache:
            continue
            
        feats = features_cache[d_name].to(args.device)
        lbls = labels_cache[d_name]
        
        probs = zeroshot_classifier.predict_proba(feats, class_names)
        preds = torch.argmax(probs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        offset = dataset_label_offsets.get(d_name, 0)
        all_labels.extend((lbls + offset).numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Zero-shot Accuracy: {accuracy:.4f}")
    return accuracy

# 评估纯 QDA 分类器
def evaluate_qda_only(qda_classifier, features_cache, labels_cache, args, class_names, num_id_classes):
    """评估纯 QDA 分类器"""
    print("\n评估纯 QDA 分类器 (ID)...")
    
    # 计算标签偏移（与训练时保持一致）
    dataset_label_offsets = {}
    label_offset = 0
    for d_name in ID_DATASETS:
        _, _, _, c_names = get_xtail_trainloader(
            root=args.root, dataset_name=d_name,
            transform_train=None, transform_test=None,
            num_shots=args.num_shots, batch_size=32
        )
        dataset_label_offsets[d_name] = label_offset
        label_offset += len(c_names)
    
    all_preds = []
    all_labels = []
    
    for d_name in ID_DATASETS:
        if d_name not in features_cache:
            continue
            
        feats = features_cache[d_name].to(args.device)
        lbls = labels_cache[d_name]
        
        # QDA 使用的是统一标签空间，预测结果也是基于统一标签的
        probs = qda_classifier.predict_proba(feats)
        preds = torch.argmax(probs, dim=1)
        
        # 需要将局部标签加上偏移量，使其与预测结果处于同一标签空间
        offset = dataset_label_offsets.get(d_name, 0)
        adjusted_labels = lbls + offset
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(adjusted_labels.numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"QDA Accuracy (ID): {accuracy:.4f}")
    return accuracy

# 执行对比评估
zeroshot_mixed_acc = evaluate_zeroshot_only(
    zeroshot_classifier, all_features_cache, all_labels_cache, args, unified_class_names, 'mixed'
)
zeroshot_id_acc = evaluate_zeroshot_only(
    zeroshot_classifier, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], 'id'
)
zeroshot_ood_acc = evaluate_zeroshot_only(
    zeroshot_classifier, ood_features_cache, ood_labels_cache, args, unified_class_names, 'ood'
)

qda_id_acc = evaluate_qda_only(
    qda_classifier, id_features_cache, id_labels_cache, args, unified_class_names[:num_id_classes], num_id_classes
)

# 打印对比结果
print("\n" + "="*80)
print("性能对比汇总")
print("="*80)
print(f"{'方法':<20} | {'ID准确度':<12} | {'OOD准确度':<12} | {'混合准确度':<12}")
print("-" * 80)
print(f"{'Zero-shot':<20} | {zeroshot_id_acc*100:>11.2f}% | {zeroshot_ood_acc*100:>11.2f}% | {zeroshot_mixed_acc*100:>11.2f}%")
print(f"{'QDA Only':<20} | {qda_id_acc*100:>11.2f}% | {'N/A':<12} | {'N/A':<12}")
print(f"{'Adaptive (Ours)':<20} | {id_result['accuracy']*100:>11.2f}% | {ood_result['accuracy']*100:>11.2f}% | {mixed_result['accuracy']*100:>11.2f}%")
print("="*80)

# 计算性能提升
id_improvement = id_result['accuracy'] - zeroshot_id_acc
ood_improvement = ood_result['accuracy'] - zeroshot_ood_acc
mixed_improvement = mixed_result['accuracy'] - zeroshot_mixed_acc

print("\n相对 Zero-shot 的性能提升:")
print(f"ID 数据集: {id_improvement*100:+.2f}%")
print(f"OOD 数据集: {ood_improvement*100:+.2f}%")
print(f"混合数据集: {mixed_improvement*100:+.2f}%")

# %% [markdown]
# ## 15. 可视化结果

# %%
def plot_adaptive_performance_comparison():
    """可视化自适应分类器的性能对比"""
    methods = ['Zero-shot', 'QDA Only', 'Adaptive (Ours)']
    id_accs = [zeroshot_id_acc, qda_id_acc, id_result['accuracy']]
    ood_accs = [zeroshot_ood_acc, 0, ood_result['accuracy']]  # QDA 无 OOD 结果
    mixed_accs = [zeroshot_mixed_acc, 0, mixed_result['accuracy']]  # QDA 无混合结果
    
    x = np.arange(len(methods))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    rects1 = ax.bar(x - width, id_accs, width, label='ID Dataset', color='#1f77b4', alpha=0.8)
    rects2 = ax.bar(x, ood_accs, width, label='OOD Dataset', color='#d62728', alpha=0.8)
    rects3 = ax.bar(x + width, mixed_accs, width, label='Mixed Dataset', color='#2ca02c', alpha=0.8)
    
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Adaptive Ensemble Classifier Performance Comparison', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 1.0)
    
    # 添加数值标签
    def add_labels(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:  # 只为非零值添加标签
                ax.annotate(f'{height*100:.2f}%',
                           xy=(rect.get_x() + rect.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=9, fontweight='bold')
    
    add_labels(rects1)
    add_labels(rects2)
    add_labels(rects3)
    
    plt.tight_layout()
    plt.show()

plot_adaptive_performance_comparison()

# %% [markdown]
# ## 16. 保存结果

# %%
import json

results_to_save = {
    'configuration': {
        'ensemble_alpha': ENSEMBLE_ALPHA,
        'recall_target': RECALL_TARGET,
        'num_id_classes': num_id_classes,
        'num_ood_classes': len(unified_class_names) - num_id_classes
    },
    'threshold_calibration': {
        'ood_threshold': float(adaptive_classifier.ood_threshold),
        'recall_target': RECALL_TARGET
    },
    'performance_comparison': {
        'zeroshot': {
            'id_accuracy': float(zeroshot_id_acc),
            'ood_accuracy': float(zeroshot_ood_acc),
            'mixed_accuracy': float(zeroshot_mixed_acc)
        },
        'qda_only': {
            'id_accuracy': float(qda_id_acc)
        },
        'adaptive': {
            'id_accuracy': float(id_result['accuracy']),
            'ood_accuracy': float(ood_result['accuracy']),
            'mixed_accuracy': float(mixed_result['accuracy']),
            'routing_info': {
                'num_id_samples': int(mixed_result['routing_info']['num_id_samples']),
                'num_ood_samples': int(mixed_result['routing_info']['num_ood_samples']),
                'ood_ratio': float(mixed_result['routing_info']['num_ood_samples'] / 
                                 (mixed_result['routing_info']['num_id_samples'] + 
                                  mixed_result['routing_info']['num_ood_samples']))
            }
        }
    },
    'improvement_over_zeroshot': {
        'id': float(id_improvement * 100),
        'ood': float(ood_improvement * 100),
        'mixed': float(mixed_improvement * 100)
    }
}

with open('adaptive_classifier_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_to_save, f, ensure_ascii=False, indent=4)

print("\n结果已保存到 'adaptive_classifier_results.json'")

# %% [markdown]
# ## 总结

# %%
print("\n" + "="*80)
print("自适应集成分类系统执行完成")
print("="*80)
print(f"\n核心创新:")
print(f"1. 使用 Low-rank QDA 作为 OOD 检测器")
print(f"2. 根据检测结果动态路由:")
print(f"   - ID 样本 → 集成分类器 (QDA + 零样本)")
print(f"   - OOD 样本 → 纯零样本分类器")
print(f"3. 通过 ID 数据校准阈值，确保高召回率")
print(f"\n性能表现:")
print(f"- ID 准确度提升: {id_improvement*100:+.2f}%")
print(f"- OOD 准确度变化: {ood_improvement*100:+.2f}%")
print(f"- 混合数据集准确度提升: {mixed_improvement*100:+.2f}%")
print(f"\n路由统计 (混合数据集):")
print(f"- ID 样本数量: {mixed_result['routing_info']['num_id_samples']}")
print(f"- OOD 样本数量: {mixed_result['routing_info']['num_ood_samples']}")
print(f"- OOD 比例: {mixed_result['routing_info']['num_ood_samples'] / (mixed_result['routing_info']['num_id_samples'] + mixed_result['routing_info']['num_ood_samples']) * 100:.2f}%")
print("="*80)

# %%