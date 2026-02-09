"""
配置验证模式 - 使用 Pydantic 定义配置结构

该模块定义了项目中所有配置的数据模型和验证逻辑。
支持 YAML 配置文件加载和验证。
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# =============================================================================
# 枚举类型定义
# =============================================================================

class CLIPVariant(str, Enum):
    """支持的 CLIP 模型变体"""
    VIT_B_16 = "CLIP-ViT-B/16"
    VIT_B_32 = "CLIP-ViT-B/32"
    VIT_L_14 = "CLIP-ViT-L/14"
    VIT_L_14_336 = "CLIP-ViT-L/14@336px"


class ClassifierType(str, Enum):
    """分类器类型"""
    LINEAR = "linear"
    GAUSSIAN = "gaussian"
    NCM = "ncm"  # Nearest Class Mean
    ADAPTIVE = "adaptive"


class LearningMode(str, Enum):
    """学习模式"""
    JOINT = "joint"      # 单任务联合训练
    INCREMENTAL = "incremental"  # 多任务增量学习


class LossType(str, Enum):
    """损失函数类型"""
    CE = "CE"           # Cross Entropy
    FOCAL = "focal"     # Focal Loss
    LABEL_SMOOTH = "label_smooth"


class PrecisionType(str, Enum):
    """训练精度类型"""
    FP16 = "fp16"
    FP32 = "fp32"
    AMP = "amp"         # Automatic Mixed Precision


class PEFTMethod(str, Enum):
    """参数高效微调方法"""
    NONE = "none"
    FULL = "full"       # 全参数微调
    LORA = "lora"       # LoRA
    ADAPTER = "adapter"
    PROMPT_TUNING = "prompt_tuning"
    PREFIX_TUNING = "prefix_tuning"


# =============================================================================
# 配置模型定义
# =============================================================================

class ModelConfig(BaseModel):
    """
    模型配置
    
    包含CLIP模型设置、分类器配置和PEFT参数。
    """
    # CLIP 模型设置
    clip_variant: CLIPVariant = Field(
        default=CLIPVariant.VIT_B_16,
        description="使用的 CLIP 模型变体"
    )
    resolution: int = Field(
        default=224,
        ge=1,
        description="输入图像分辨率"
    )
    
    # 分类器配置
    classifier_type: ClassifierType = Field(
        default=ClassifierType.LINEAR,
        description="分类器类型"
    )
    use_adaptive_classifier: bool = Field(
        default=False,
        description="是否使用自适应分类器"
    )
    
    # LoRA-NSP 参数
    lora_k: int = Field(
        default=16,
        ge=1,
        description="LoRA 秩参数（lambda_1 in paper）"
    )
    prototype_k: int = Field(
        default=1,
        ge=1,
        description="原型系数（lambda_2 in paper）"
    )
    image_prototypes_weight_coef: float = Field(
        default=1.0,
        description="图像原型权重系数"
    )
    
    # PEFT 方法配置
    peft_method: PEFTMethod = Field(
        default=PEFTMethod.NONE,
        description="使用的参数高效微调方法"
    )
    peft_dim: Optional[int] = Field(
        default=None,
        ge=1,
        description="PEFT 瓶颈维度（适配器/LoRA秩）"
    )
    
    # 微调选项
    tune_visual: bool = Field(
        default=True,
        description="是否微调视觉编码器"
    )
    tune_text: bool = Field(
        default=True,
        description="是否微调文本编码器"
    )
    
    @field_validator("peft_dim")
    @classmethod
    def validate_peft_dim(cls, v: Optional[int], info) -> Optional[int]:
        """验证 peft_dim 是否在使用 PEFT 方法时设置"""
        if info.data.get("peft_method") not in [PEFTMethod.NONE, PEFTMethod.FULL]:
            if v is None:
                raise ValueError(
                    f"peft_dim must be set when using {info.data.get('peft_method')}"
                )
        return v


class TrainingConfig(BaseModel):
    """
    训练配置
    
    包含优化器设置、学习率调度和训练循环参数。
    """
    # 基本训练参数
    num_epochs: int = Field(
        default=10,
        ge=1,
        description="训练轮数"
    )
    batch_size: int = Field(
        default=128,
        ge=1,
        description="批次大小"
    )
    
    # 优化器设置
    optimizer: Literal["sgd", "adam", "adamw"] = Field(
        default="sgd",
        description="优化器类型"
    )
    lr: float = Field(
        default=0.01,
        gt=0,
        description="学习率"
    )
    momentum: float = Field(
        default=0.9,
        ge=0,
        le=1,
        description="SGD动量"
    )
    weight_decay: float = Field(
        default=5e-4,
        ge=0,
        description="权重衰减"
    )
    
    # 学习率调度
    lr_scheduler: Optional[Literal["step", "cosine", "plateau", "none"]] = Field(
        default=None,
        description="学习率调度器类型"
    )
    lr_step_size: int = Field(
        default=30,
        ge=1,
        description="StepLR的步长"
    )
    lr_gamma: float = Field(
        default=0.1,
        gt=0,
        le=1,
        description="学习率衰减因子"
    )
    warmup_epochs: int = Field(
        default=0,
        ge=0,
        description="预热轮数"
    )
    
    # 损失函数
    loss_type: LossType = Field(
        default=LossType.CE,
        description="损失函数类型"
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="标签平滑系数"
    )
    
    # 训练选项
    grad_clip: Optional[float] = Field(
        default=None,
        ge=0,
        description="梯度裁剪阈值"
    )
    accumulate_grad_batches: int = Field(
        default=1,
        ge=1,
        description="梯度累积步数"
    )
    
    @model_validator(mode="after")
    def validate_scheduler(self) -> "TrainingConfig":
        """验证学习率调度器配置"""
        if self.lr_scheduler == "step" and self.lr_step_size <= 0:
            raise ValueError("lr_step_size must be positive when using step scheduler")
        return self


class DataConfig(BaseModel):
    """
    数据配置
    
    包含数据集路径、预处理和数据加载设置。
    """
    # 数据集配置
    dataset_sequence: List[List[str]] = Field(
        default_factory=list,
        description="数据集序列，支持两种模式："
                    "joint: [[\"dataset_a\", \"dataset_b\", ...]] "
                    "incremental: [[\"dataset_a\"], [\"dataset_b\"], ...]"
    )
    root: str = Field(
        default="",
        description="数据集根目录"
    )
    num_shots: int = Field(
        default=-1,
