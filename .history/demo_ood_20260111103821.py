# %% [markdown]
# # CLIP模型微调
# 
# 本notebook展示如何一次性对CLIP模型进行微调，而非增量微调。

# %% [markdown]
# ## 1. 导入必要的库

# %%
import os
import torch
import random
import numpy as np
from tqdm import tqdm
import sys
from pathlib import Path

# 导入自定义模块
from utils_data import get_xtail_trainloader, get_xtail_testloader, get_transforms, Flickr8kDataset
from models.trainer import Trainer
from models.clip import get_clip_model
from models.utils import feature_distillation_loss, EMASmooth, cross_modal_distillation_loss
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# %% [markdown]
# ## 2. 设置随机种子

# %%
def fix_random_seed(seed=42):
    """设置随机种子以确保结果可复现"""
    print(f"Setting fixed seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 设置随机种子
SEED = 42
fix_random_seed(SEED)

# %% [markdown]
# ## 3. 配置参数

# %%
# 数据集相关参数
DATASET_SEQUENCE = ["caltech101", "dtd", "eurosat", "flowers", "food101", "mnist", "oxford_pets", "stanford_cars", "sun397"]
ROOT = "/home/raoxuan/projects/data/X-TAIL/"  # 根据实际情况修改
NUM_SHOTS = 16
BATCH_SIZE = 32
MAX_NUM_PER_TEST_DATASET = 1000

# 训练基础参数
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ITERATIONS = 200

# 优化器参数
LR = 1e-4
WEIGHT_DECAY = 3e-5

# LoRA相关参数
LORA_RANK = 4
LORA_TYPE = "lora_nsp"  # 或 "lora_sgp"
NSP_EPS = 0.05
NSP_WEIGHT = 0.02
WEIGHT_TEMP = 1.0
WEIGHT_KIND = "log1p"
WEIGHT_P = 1.0

# 参考数据集参数
REFERENCE_DATASET = "flickr8k"
REFERENCE_BATCH_SIZE = 32
NUM_WORKERS = 4

# 损失函数权重参数
FD_WEIGHT = 1.0  # feature distillation loss weight
CD_WEIGHT = 1.0  # cross-modal distillation loss weight

print(f"Device: {DEVICE}")
print(f"Dataset sequence: {DATASET_SEQUENCE}")

# %% [markdown]
# ## 4. 定义参数类

# %%
class Args:
    def __init__(self):
        self.dataset_sequence = DATASET_SEQUENCE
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
        self.nsp_eps = NSP_EPS
        self.nsp_weight = NSP_WEIGHT
        self.weight_temp = WEIGHT_TEMP
        self.weight_kind = WEIGHT_KIND
        self.weight_p = WEIGHT_P
        self.reference_dataset = REFERENCE_DATASET
        self.reference_batch_size = REFERENCE_BATCH_SIZE
        self.num_workers = NUM_WORKERS
        self.fd_weight = FD_WEIGHT
        self.cd_weight = CD_WEIGHT

args = Args()

# %% [markdown]
# ## 5. 初始化参考数据集

# %%
if REFERENCE_DATASET == "flickr8k":
    reference_dataset = Flickr8kDataset(root="/data1/open_datasets/flickr8k/")  # 根据实际情况修改
else:
    reference_dataset = None
    print("No reference dataset specified")

# %% [markdown]
# ## 6. 初始化模型

# %%
# 初始化CLIP模型
model, processor = get_clip_model(args, train_mode='lora')
model.to(DEVICE)

# 初始化预训练模型（用于蒸馏）
model_pretrain, _ = get_clip_model(args, train_mode="frozen")
model_pretrain.to(DEVICE)

print(f"Model initialized on {DEVICE}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

# %% [markdown]
# ## 7. 定义辅助函数

# %%
def encode_text(model, text, processor, device):
    """编码文本"""
    text_inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    text_features = model.get_text_features(**text_inputs)
    return text_features

def encode_image(model, img):
    """编码图像"""
    return model.get_image_features(img)

def zeroshot_classifier(model, classnames, templates, processor, device):
    """构建零样本分类器"""
    zeroshot_weights = []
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
    """获取优化器和学习率调度器"""
    optimizer = optim.AdamW(params, lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr/3)
    return optimizer, scheduler

# %% [markdown]
# ## 8. 初始化参考数据加载器

# %%
from utils_data import MergedReferenceDataset

def initialize_reference_loader(reference_dataset, args):
    """初始化参考数据加载器"""
    reference_loader = reference_dataset.return_loader(
        batch_size=args.reference_batch_size,
        shuffle=False,
        num_workers=args.num_workers)
    
    cached_ref_images = []
    cached_ref_texts = []
    cached_ref_teacher_img_feats = []
    cached_ref_teacher_text_feats = []

    with torch.no_grad():
        for ref_images, ref_texts in tqdm(reference_loader, desc="Caching reference data..."):
            ref_images = ref_images.to(args.device, non_blocking=True)
            teacher_img_feats = encode_image(model_pretrain, ref_images)
            teacher_img_feats = teacher_img_feats / teacher_img_feats.norm(dim=-1, keepdim=True)

            teacher_text_feats = encode_text(model_pretrain, ref_texts, processor, args.device)
            teacher_text_feats = teacher_text_feats / teacher_text_feats.norm(dim=-1, keepdim=True)

            cached_ref_images.append(ref_images.cpu())
            cached_ref_texts = cached_ref_texts + ref_texts
            cached_ref_teacher_img_feats.append(teacher_img_feats.cpu())
            cached_ref_teacher_text_feats.append(teacher_text_feats.cpu())

    cached_ref_images = torch.cat(cached_ref_images, dim=0)
    cached_ref_teacher_img_feats = torch.cat(cached_ref_teacher_img_feats, dim=0)
    cached_ref_teacher_text_feats = torch.cat(cached_ref_teacher_text_feats, dim=0)
    merged_reference_dataset = MergedReferenceDataset(
        cached_ref_images, cached_ref_texts, cached_ref_teacher_img_feats, cached_ref_teacher_text_feats)
    
    merged_reference_loader = DataLoader(
        merged_reference_dataset,
        batch_size=args.reference_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True)
    
    return merged_reference_loader

# 初始化参考数据加载器
if reference_dataset is not None:
    reference_data_loader = initialize_reference_loader(reference_dataset, args)
    print(f"Reference data loader initialized")
else:
    reference_data_loader = None
    print("No reference data loader")

# %% [markdown]
# ## 9. 定义训练函数（一次性微调）

# %%
def train_model(model, model_pretrain, train_loader, class_names, reference_loader, args, processor):
    """一次性微调模型
    
    Args:
        model: 要训练的模型
        model_pretrain: 预训练模型（用于蒸馏）
        train_loader: 训练数据加载器
        class_names: 类别名称列表
        reference_loader: 参考数据加载器
        args: 参数配置
        processor: CLIP处理器
    """
    # 定义模板
    templates = [lambda x: f"a photo of a {x}."]
    
    # 构建零样本分类器权重
    zeroshot_weights = zeroshot_classifier(model, class_names, templates, processor, args.device)
    
    # 获取优化器
    optimizer, scheduler = get_optimizer(
        params=model.vision_model.get_params(), 
        lr=args.lr,
        weight_decay=args.weight_decay,
        iterations=args.iterations)
    
    logit_scale = model.logit_scale.detach()
    
    # 初始化EMA平滑
    ema_acc = EMASmooth(alpha=0.95)
    ema_loss = EMASmooth(alpha=0.95)
    ema_fd_loss = EMASmooth(alpha=0.95)
    ema_cd_loss = EMASmooth(alpha=0.95)
    ema_cos = EMASmooth(alpha=0.95)
    
    # 训练循环
    current_iteration = 0
    while current_iteration < args.iterations:
        for images, labels in train_loader:
            images = images.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)
            
            # 前向传播
            img_feats = encode_image(model, images)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            logits_per_image = logit_scale.exp() * (img_feats @ zeroshot_weights)
            ce_loss = F.cross_entropy(logits_per_image, labels, label_smoothing=0.1)
            
            # 计算蒸馏损失
            if reference_loader is not None:
                try:
                    ref_images, ref_texts, cached_teacher_img_feats, cached_teacher_text_feats = next(reference_loader)
                except:
                    reference_loader = iter(reference_loader)
                    ref_images, ref_texts, cached_teacher_img_feats, cached_teacher_text_feats = next(reference_loader)
                
                ref_images = ref_images.to(args.device, non_blocking=True)
                cached_teacher_img_feats = cached_teacher_img_feats.to(args.device, non_blocking=True)
                cached_teacher_text_feats = cached_teacher_text_feats.to(args.device, non_blocking=True)
                
                # 学生模型特征
                ref_student_img_feats = encode_image(model, ref_images)
                ref_student_img_feats = ref_student_img_feats / ref_student_img_feats.norm(dim=-1, keepdim=True)
                ref_student_text_feats = cached_teacher_text_feats
                
                # 教师模型特征（使用缓存的）
                ref_teacher_img_feats = cached_teacher_img_feats
                ref_teacher_text_feats = cached_teacher_text_feats
                
                # 特征蒸馏损失
                loss_fd = feature_distillation_loss(
                    teacher_feat=ref_teacher_img_feats,
                    student_feat=ref_student_img_feats)
                
                # 跨模态蒸馏损失
                loss_cd = cross_modal_distillation_loss(
                    logit_scale=logit_scale,
                    student_img_feat=ref_student_img_feats,
                    student_text_feat=ref_student_text_feats,
                    teacher_img_feat=ref_teacher_img_feats,
                    teacher_text_feat=ref_teacher_text_feats,
                    temperature=2.0)
                
                loss = ce_loss + args.fd_weight * loss_fd + args.cd_weight * loss_cd
            else:
                loss = ce_loss
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 更新统计信息
            current_iteration += 1
            ema_loss.update(ce_loss.item())
            ema_acc.update((logits_per_image.argmax(dim=-1) == labels).float().mean().item())
            
            if reference_loader is not None:
                cos = F.cosine_similarity(ref_student_img_feats, cached_teacher_img_feats.to(args.device, non_blocking=True), dim=-1).mean()
                ema_cos.update(cos.item())
                ema_fd_loss.update(loss_fd.item())
                ema_cd_loss.update(loss_cd.item())
            
            # 打印训练信息
            if current_iteration % 10 == 0:
                print(f"Iteration {current_iteration}, Train_loss: {ema_loss.get():.4f}, Train_acc: {ema_acc.get():.4f}, FD_loss: {ema_fd_loss.get():.4f}, CD_loss: {ema_cd_loss.get():.4f}, Image Cosine Sim: {ema_cos.get():.4f}")
            
            # 更新学习率
            scheduler.step()
            
            if current_iteration >= args.iterations:
                break
    
    print(f"Training completed after {current_iteration} iterations")
    return model

# %% [markdown]
# ## 10. 定义评估函数

# %%
@torch.no_grad()
def evaluate_model(model, test_loader, class_names, processor, device, indices=None):
    """评估模型
    
    Args:
        model: 要评估的模型
        test_loader: 测试数据加载器
        class_names: 类别名称列表
        processor: CLIP处理器
        device: 设备
        indices: 数据集索引（可选）
    """
    templates = [lambda x: f"a photo of a {x}."]
    zeroshot_weights = zeroshot_classifier(model, class_names, templates, processor, device)
    logit_scale = model.logit_scale.detach()

    total_samples = 0
    correct_predictions = 0
    
    # 如果提供了indices参数，则为每个数据集维护单独的计数器
    if indices is not None:
        num_datasets = len(indices)
        dataset_correct = [0] * num_datasets
        dataset_total = [0] * num_datasets

    for images, labels in tqdm(test_loader, desc="Evaluating..."):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        img_feats = encode_image(model, images)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        logits_per_image = logit_scale.exp() * (img_feats @ zeroshot_weights)
        predictions = logits_per_image.argmax(dim=-1)

        total_samples += labels.size(0)
        correct_predictions += (predictions == labels).sum().item()
        
        # 如果提供了indices参数，计算每个数据集的准确度
        if indices is not None:
            labels_cpu = labels.cpu().numpy()
            predictions_cpu = predictions.cpu().numpy()
            
            for i, (label, pred) in enumerate(zip(labels_cpu, predictions_cpu)):
                dataset_id = 0
                for j in range(len(indices) - 1):
                    if indices[j] <= label < indices[j + 1]:
                        dataset_id = j
                        break
                else:
                    dataset_id = len(indices) - 1
                
                dataset_total[dataset_id] += 1
                if label == pred:
                    dataset_correct[dataset_id] += 1

    # 计算全局准确度
    accuracy = correct_predictions / total_samples
    
    # 如果提供了indices参数，返回包含每个数据集准确度的字典
    if indices is not None:
        dataset_accuracies = {}
        for i in range(num_datasets):
            if dataset_total[i] > 0:
                dataset_accuracies[f"dataset_{i}"] = dataset_correct[i] / dataset_total[i]
            else:
                dataset_accuracies[f"dataset_{i}"] = 0.0
        
        dataset_accuracies["global"] = accuracy
        return dataset_accuracies
    
    return accuracy

# %% [markdown]
# ## 11. 一次性微调（针对单个数据集）

# %%
# 选择要微调的数据集
CURRENT_DATASET = "aircraft"  # 可以修改为其他数据集

print(f"\n开始微调数据集: {CURRENT_DATASET}")

# 获取数据变换
train_transform, test_transform = get_transforms(CURRENT_DATASET)

# 获取当前数据集的训练和测试加载器
train_loader, train_loader_for_model_update, test_loader, class_names = get_xtail_trainloader(
    root=args.root,
    dataset_name=CURRENT_DATASET,
    transform_train=train_transform,
    transform_test=test_transform,
    num_shots=args.num_shots,
    batch_size=args.batch_size)

print(f"训练集大小: {len(train_loader.dataset)}")
print(f"测试集大小: {len(test_loader.dataset)}")
print(f"类别数量: {len(class_names)}")

# %% [markdown]
# ## 12. 开始训练

# %%
# 开始微调
model = train_model(
    model=model,
    model_pretrain=model_pretrain,
    train_loader=train_loader,
    class_names=class_names,
    reference_loader=reference_data_loader,
    args=args,
    processor=processor)

print(f"完成微调数据集: {CURRENT_DATASET}")

# %% [markdown]
# ## 13. 评估微调后的模型

# %%
# 评估当前数据集
accuracy = evaluate_model(model, test_loader, class_names, processor, args.device)
print(f"\n{CURRENT_DATASET} 测试集准确率: {accuracy:.4f}")

# %% [markdown]
# ## 14. 跨数据集评估

# %%
# 获取跨数据集测试加载器
cross_dataset_test_loader, cross_dataset_class_names, cross_dataset_indices = get_xtail_testloader(
    root=args.root,
    dataset_sequence=args.dataset_sequence,
    transform_test=test_transform,
    batch_size=args.batch_size,
    max_num_per_dataset=args.max_num_per_test_dataset)

# 评估跨数据集性能
dataset_accuracies = evaluate_model(
    model, 
    cross_dataset_test_loader, 
    cross_dataset_class_names, 
    processor, 
    args.device, 
    indices=cross_dataset_indices)

print("\n跨数据集评估结果:")
for dataset_name, acc in zip(args.dataset_sequence, [dataset_accuracies[f"dataset_{i}"] for i in range(len(args.dataset_sequence))]):
    print(f"  {dataset_name}: {acc:.4f}")
print(f"  Global: {dataset_accuracies['global']:.4f}")

# %% [markdown]
# ## 15. 保存微调后的模型

# %%
# 创建保存目录
save_dir = "./checkpoints"
os.makedirs(save_dir, exist_ok=True)

# 保存模型
model_path = os.path.join(save_dir, f"clip_finetuned_{CURRENT_DATASET}.pt")
torch.save({
    'model_state_dict': model.state_dict(),
    'args': args.__dict__,
    'dataset': CURRENT_DATASET,
    'class_names': class_names
}, model_path)

print(f"模型已保存到: {model_path}")

# %% [markdown]
# ## 16. 加载微调后的模型

# %%
# 加载模型
checkpoint = torch.load(model_path)

# 重新初始化模型
loaded_model, loaded_processor = get_clip_model(args, train_mode='lora')
loaded_model.to(args.device)
loaded_model.load_state_dict(checkpoint['model_state_dict'])

print(f"模型已从 {model_path} 加载")
print(f"微调数据集: {checkpoint['dataset']}")


