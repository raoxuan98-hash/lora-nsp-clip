"""
训练端Pipeline

负责LoRA-NSP微调和知识蒸馏
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List, Iterable
from tqdm import tqdm

from .base_pipeline import BasePipeline, TaskContext, ModelState, StatsCache


class TrainingPipeline(BasePipeline):
    """
    训练Pipeline
    
    职责：
    1. 在Pipeline内部初始化CLIP模型（含LoRA）和预训练模型
    2. 合并当前任务的所有数据集
    3. 执行LoRA-NSP微调
    4. 应用知识蒸馏损失
    
    使用示例:
        pipeline = TrainingPipeline(config) 
        results = pipeline.run(
            task_context=task_context,
            model_state=model_state,  # 可以为空，Pipeline会自动初始化
            train_loader=train_loader,
            class_names=class_names,
        )
    """
    
    # 默认文本模板
    DEFAULT_TEMPLATES = {lambda x: f"a photo of a {x}."}
    
    def __init__(self, config):
        """
        初始化训练Pipeline
        
        Args:
            config: 训练配置（TrainingConfig）
        """
        super().__init__(config)
        self.device = getattr(config, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # 这些将在第一次运行时初始化
        self._model = None
        self._model_pretrain = None
        self._processor = None
        self._reference_loader = None
    
    def _initialize_models(self):
        """初始化CLIP模型（仅在第一次运行时调用）"""
        if self._model is not None:
            return
        
        print("[TrainingPipeline] Initializing CLIP models...")
        from models.clip import get_clip_model
        
        # 创建兼容的args对象
        args = self._create_model_args()
        
        # 初始化训练模型（带LoRA）
        self._model, self._processor = get_clip_model(args, train_mode='lora')
        self._model.to(self.device)
        
        # 初始化预训练模型（frozen，用于蒸馏）
        self._model_pretrain, _ = get_clip_model(args, train_mode="frozen")
        self._model_pretrain.to(self.device)
        
        print(f"[TrainingPipeline] Models initialized on {self.device}")
    
    def _create_model_args(self):
        """
        创建兼容get_clip_model的args对象
        
        get_clip_model期望的args属性：
        - lora_rank
        - lora_type
        - nsp_eps
        - nsp_weight
        - weight_temp
        - weight_kind
        - weight_p
        """
        class Args:
            pass
        
        args = Args()
        lora_config = self.config.lora
        
        # 设置LoRA相关参数
        args.lora_rank = lora_config.rank
        args.lora_type = lora_config.type
        args.nsp_eps = lora_config.nsp_eps
        args.nsp_weight = lora_config.nsp_weight
        args.weight_temp = lora_config.weight_temp
        args.weight_kind = lora_config.weight_kind
        args.weight_p = lora_config.weight_p
        
        return args
    
    def run(
        self,
        task_context: TaskContext,
        model_state: ModelState,
        stats_cache: Optional[StatsCache] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        执行训练
        
        Args:
            task_context: 任务上下文
            model_state: 当前模型状态（可以为空，Pipeline会自动初始化）
            stats_cache: 统计量缓存（训练阶段不使用）
            **kwargs: 额外参数
                - train_loader: 训练数据加载器
                - class_names: 类别名称列表
                - build_reference_loader_fn: 构建参考数据加载器的函数
                
        Returns:
            {
                "model_state": 更新后的模型状态,
                "training_history": 训练历史,
            }
        """
        # 获取参数
        train_loader = kwargs.get('train_loader')
        class_names = kwargs.get('class_names', [])
        build_reference_loader_fn = kwargs.get('build_reference_loader_fn')
        
        if train_loader is None:
            raise ValueError("train_loader is required for training")
        
        print(f"[TrainingPipeline] Task {task_context.task_id}: Training on {len(class_names)} classes")
        
        # 初始化模型（如果尚未初始化）
        self._initialize_models()
        
        # 如果是第一个任务，从头开始；否则从model_state加载
        if task_context.is_first_task:
            print("[TrainingPipeline] First task: training from scratch")
        else:
            # 从上一个任务的模型状态加载
            if model_state.model is not None:
                print("[TrainingPipeline] Loading model from previous task")
                self._model.load_state_dict(model_state.get_model_dict())
        
        # 准备参考数据加载器（用于蒸馏）
        reference_loader = None
        if self.config.distillation.enabled and build_reference_loader_fn:
            reference_loader = self._prepare_reference_loader(build_reference_loader_fn)
        
        # 执行微调
        training_history = self._train_model(
            train_loader=train_loader,
            class_names=class_names,
            reference_loader=reference_loader
        )
        
        # 更新模型状态
        model_state = ModelState(
            model=self._model,
            model_pretrain=self._model_pretrain,
            training_history=training_history,
            task_id=task_context.task_id
        )
        
        return {
            "model_state": model_state,
            "training_history": training_history,
        }
    
    def _prepare_reference_loader(self, build_fn) -> Optional[DataLoader]:
        """
        准备参考数据加载器
        
        Args:
            build_fn: 构建参考数据加载器的函数
            
        Returns:
            参考数据加载器或None
        """
        # 如果已经缓存，直接返回
        if self._reference_loader is not None:
            return self._reference_loader
        
        print("[TrainingPipeline] Preparing reference data loader...")
        
        try:
            # 使用传入的函数构建参考数据加载器
            reference_loader = build_fn()
            self._reference_loader = reference_loader
            return reference_loader
        except Exception as e:
            print(f"[TrainingPipeline] Warning: Failed to prepare reference loader: {e}")
            return None
    
    def _train_model(
        self,
        train_loader: DataLoader,
        class_names: List[str],
        reference_loader: Optional[DataLoader] = None
    ) -> Dict[str, Any]:
        """
        执行模型微调
        
        整合自 models.trainer.Trainer.train()
        
        Args:
            train_loader: 训练数据加载器
            class_names: 类别名称列表
            reference_loader: 参考数据加载器（用于蒸馏）
            
        Returns:
            训练历史
        """
        from models.utils import EMASmooth, feature_distillation_loss, cross_modal_distillation_loss
        
        # 构建零样本分类器
        zeroshot_weights = self._build_zeroshot_classifier(class_names)
        
        # 获取优化器
        optimizer, scheduler = self._get_optimizer()
        
        # 获取logit_scale
        logit_scale = self._model.logit_scale.detach()
        
        # 初始化EMA
        ema_acc = EMASmooth(alpha=0.95)
        ema_loss = EMASmooth(alpha=0.95)
        ema_fd_loss = EMASmooth(alpha=0.95)
        ema_cd_loss = EMASmooth(alpha=0.95)
        ema_cos = EMASmooth(alpha=0.95)
        
        # 训练循环
        num_iterations = self.config.num_iterations
        current_iteration = 0
        
        print(f"[TrainingPipeline] Starting training for {num_iterations} iterations...")
        
        # 将参考加载器转换为迭代器（如果存在）
        ref_iter = iter(reference_loader) if reference_loader is not None else None
        
        self._model.train()
        while current_iteration < num_iterations:
            for images, labels in train_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                # 前向传播
                img_feats = self._encode_image(self._model, images)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                
                # 计算分类损失
                logits_per_image = logit_scale.exp() * (img_feats @ zeroshot_weights)
                ce_loss = F.cross_entropy(logits_per_image, labels, label_smoothing=0.1)
                
                # 蒸馏损失
                if ref_iter is not None:
                    try:
                        ref_images, ref_texts, cached_teacher_img_feats, cached_teacher_text_feats = next(ref_iter)
                        
                    except StopIteration:
                        ref_iter = iter(reference_loader)
                        ref_images, ref_texts, cached_teacher_img_feats, cached_teacher_text_feats = next(ref_iter)
                    
                    ref_images = ref_images.to(self.device, non_blocking=True)
                    cached_teacher_img_feats = cached_teacher_img_feats.to(self.device, non_blocking=True)
                    cached_teacher_text_feats = cached_teacher_text_feats.to(self.device, non_blocking=True)
                    
                    # 学生模型特征
                    ref_student_img_feats = self._encode_image(self._model, ref_images)
                    ref_student_img_feats = ref_student_img_feats / ref_student_img_feats.norm(dim=-1, keepdim=True)
                    ref_student_text_feats = cached_teacher_text_feats
                    
                    # 教师模型特征（已缓存）
                    ref_teacher_img_feats = cached_teacher_img_feats
                    ref_teacher_text_feats = cached_teacher_text_feats
                    
                    # 特征蒸馏损失
                    loss_fd = feature_distillation_loss(
                        teacher_feat=ref_teacher_img_feats,
                        student_feat=ref_student_img_feats
                    )
                    
                    # 跨模态蒸馏损失
                    loss_cd = cross_modal_distillation_loss(
                        logit_scale=logit_scale,
                        student_img_feat=ref_student_img_feats,
                        student_text_feat=ref_student_text_feats,
                        teacher_img_feat=ref_teacher_img_feats,
                        teacher_text_feat=ref_teacher_text_feats,
                        temperature=2.0
                    )
                    
                    # 总损失
                    loss = ce_loss + self.config.distillation.fd_weight * loss_fd + \
                           self.config.distillation.cd_weight * loss_cd
                else:
                    loss = ce_loss
                    loss_fd = torch.tensor(0.0)
                    loss_cd = torch.tensor(0.0)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                current_iteration += 1
                
                # 更新EMA
                ema_loss.update(ce_loss.item())
                ema_acc.update((logits_per_image.argmax(dim=-1) == labels).float().mean().item())
                
                if ref_iter is not None:
                    cos = F.cosine_similarity(
                        ref_student_img_feats, 
                        cached_teacher_img_feats.to(self.device, non_blocking=True), 
                        dim=-1
                    ).mean()
                    ema_cos.update(cos.item())
                    ema_fd_loss.update(loss_fd.item())
                    ema_cd_loss.update(loss_cd.item())
                
                # 打印日志
                if current_iteration % 10 == 0:
                    print(f"[Training] Iter {current_iteration}/{num_iterations}, "
                          f"Loss: {ema_loss.get():.4f}, "
                          f"Acc: {ema_acc.get():.4f}, "
                          f"FD: {ema_fd_loss.get():.4f}, "
                          f"CD: {ema_cd_loss.get():.4f}, "
                          f"Cos: {ema_cos.get():.4f}")
                
                if current_iteration >= num_iterations:
                    break
                
                scheduler.step()
        
        print(f"[TrainingPipeline] Training completed: {num_iterations} iterations")
        
        return {
            "num_iterations": num_iterations,
            "final_loss": ema_loss.get(),
            "final_accuracy": ema_acc.get(),
            "final_fd_loss": ema_fd_loss.get(),
            "final_cd_loss": ema_cd_loss.get(),
            "distillation_enabled": ref_iter is not None,
        }
    
    def _get_optimizer(self):
        """获取优化器和学习率调度器"""
        from models.lora_sgp import LoRACLIPVisionTransformer
        
        # 获取可训练参数
        if hasattr(self._model.vision_model, 'get_params'):
            params = self._model.vision_model.get_params()
        else:
            # 备用方案：获取所有requires_grad的参数
            params = [p for p in self._model.parameters() if p.requires_grad]
        
        optimizer = optim.AdamW(
            params, 
            lr=self.config.learning_rate, 
            weight_decay=self.config.weight_decay
        )
        scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=self.config.num_iterations, 
            eta_min=self.config.learning_rate / 3
        )
        return optimizer, scheduler
    
    def _encode_image(self, model, images):
        """编码图像"""
        return model.get_image_features(images)
    
    def _encode_text(self, model, text):
        """编码文本"""
        text_inputs = self._processor(
            text=text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        )
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        return model.get_text_features(**text_inputs)
    
    def _build_zeroshot_classifier(self, classnames: Iterable[str]) -> torch.Tensor:
        """
        构建零样本分类器
        
        Args:
            classnames: 类别名称列表
            
        Returns:
            零样本分类器权重 [feature_dim, num_classes]
        """
        self._model.eval()
        zeroshot_weights = []
        
        with torch.no_grad():
            for classname in classnames:
                classname = classname.replace('_', ' ')
                texts = [template(classname) for template in self.DEFAULT_TEMPLATES]
                class_embeddings = self._encode_text(self._model, texts)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)
        
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(self.device)
        self._model.train()
        return zeroshot_weights


class SimpleTrainingPipeline(TrainingPipeline):
    """
    简化版训练Pipeline
    
    用于快速验证，不进行实际训练
    """
    
    def _train_model(
        self,
        train_loader: DataLoader,
        class_names: List[str],
        reference_loader: Optional[DataLoader] = None
    ) -> Dict[str, Any]:
        """模拟训练（不实际执行）"""
        print(f"[SimpleTrainingPipeline] Mock training on {len(class_names)} classes")
        
        return {
            "task_type": "mock_training",
            "num_classes": len(class_names),
            "num_iterations": self.config.num_iterations,
            "mock": True,
        }
