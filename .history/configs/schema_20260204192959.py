"""
配置验证模式 - 使用 Pydantic 定义配置结构

该模块定义了项目中所有配置的数据模型和验证逻辑。
支持 YAML 配置文件加载和验证。

Example:
    >>> from configs.schema import ConfigSchema
    >>> config = ConfigSchema.from_yaml("config.yaml")
    >>> print(config.model.clip_variant)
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
    """模型配置 - 包含CLIP设置、分类器配置和PEFT参数"""
    
    clip_variant: CLIPVariant = Field(default=CLIPVariant.VIT_B_16)
    resolution: int = Field(default=224, ge=1)
    
    # 分类器配置
    classifier_type: ClassifierType = Field(default=ClassifierType.LINEAR)
    use_adaptive_classifier: bool = Field(default=False)
    
    # LoRA-NSP 参数
    lora_k: int = Field(default=16, ge=1, description="LoRA 秩参数（lambda_1 in paper）")
    prototype_k: int = Field(default=1, ge=1, description="原型系数（lambda_2 in paper）")
    image_prototypes_weight_coef: float = Field(default=1.0)
    
    # PEFT 方法配置
    peft_method: PEFTMethod = Field(default=PEFTMethod.NONE)
    peft_dim: Optional[int] = Field(default=None, ge=1)
    
    # 微调选项
    tune_visual: bool = Field(default=True)
    tune_text: bool = Field(default=True)
    
    @field_validator("peft_dim")
    @classmethod
    def validate_peft_dim(cls, v: Optional[int], info) -> Optional[int]:
        if info.data.get("peft_method") not in [PEFTMethod.NONE, PEFTMethod.FULL]:
            if v is None:
                raise ValueError(f"peft_dim must be set when using {info.data.get('peft_method')}")
        return v


class TrainingConfig(BaseModel):
    """训练配置 - 包含优化器、学习率调度和训练参数"""
    
    num_epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=128, ge=1)
    
    # 优化器设置
    optimizer: Literal["sgd", "adam", "adamw"] = Field(default="sgd")
    lr: float = Field(default=0.01, gt=0)
    momentum: float = Field(default=0.9, ge=0, le=1)
    weight_decay: float = Field(default=5e-4, ge=0)
    
    # 学习率调度
    lr_scheduler: Optional[Literal["step", "cosine", "plateau", "none"]] = Field(default=None)
    lr_step_size: int = Field(default=30, ge=1)
    lr_gamma: float = Field(default=0.1, gt=0, le=1)
    warmup_epochs: int = Field(default=0, ge=0)
    
    # 损失函数
    loss_type: LossType = Field(default=LossType.CE)
    label_smoothing: float = Field(default=0.0, ge=0, le=1)
    
    # 训练选项
    grad_clip: Optional[float] = Field(default=None, ge=0)
    accumulate_grad_batches: int = Field(default=1, ge=1)


class DataConfig(BaseModel):
    """数据配置 - 包含数据集路径、预处理和数据加载设置"""
    
    dataset_sequence: List[List[str]] = Field(default_factory=list)
    root: str = Field(default="")
    num_shots: int = Field(default=-1)
    
    # 数据增强
    augment: bool = Field(default=True)
    random_crop: bool = Field(default=True)
    random_horizontal_flip: bool = Field(default=True)
    normalize: bool = Field(default=True)
    
    # 数据加载
    num_workers: int = Field(default=8, ge=0)
    pin_memory: bool = Field(default=True)
    drop_last: bool = Field(default=False)
    
    @field_validator("dataset_sequence")
    @classmethod
    def validate_dataset_sequence(cls, v: List[List[str]]) -> List[List[str]]:
        if not v:
            return v
        if not all(isinstance(item, list) for item in v):
            raise ValueError("dataset_sequence must be a list of lists")
        for seq in v:
            for dataset_name in seq:
                if not isinstance(dataset_name, str):
                    raise ValueError(f"Dataset name must be a string, got {type(dataset_name)}")
        return v
    
    @property
    def learning_mode(self) -> LearningMode:
        if not self.dataset_sequence:
            return LearningMode.JOINT
        if len(self.dataset_sequence) == 1 and len(self.dataset_sequence[0]) > 1:
            return LearningMode.JOINT
        return LearningMode.INCREMENTAL
    
    @property
    def num_tasks(self) -> int:
        return len(self.dataset_sequence)
    
    @property
    def all_datasets(self) -> List[str]:
        return [dataset for seq in self.dataset_sequence for dataset in seq]


class PipelineConfig(BaseModel):
    """Pipeline 配置 - 包含执行模式、评估频率和实验设置"""
    
    mode: Literal["train", "eval", "train_eval", "demo"] = Field(default="train_eval")
    zero_shot: bool = Field(default=False)
    continue_train: bool = Field(default=False)
    continue_train_first: bool = Field(default=False)
    
    eval_frequency: int = Field(default=1, ge=1)
    save_best_only: bool = Field(default=True)
    save_frequency: int = Field(default=1, ge=1)
    
    output_dir: Optional[str] = Field(default=None)
    model_dir: Optional[str] = Field(default=None)
    log_dir: Optional[str] = Field(default=None)
    print_freq: int = Field(default=10, ge=1)
    
    seed: Optional[int] = Field(default=None)
    deterministic: bool = Field(default=False)
    gpu: Optional[int] = Field(default=None)
    prec: PrecisionType = Field(default=PrecisionType.AMP)
    
    @field_validator("output_dir", "model_dir", "log_dir")
    @classmethod
    def validate_path(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        return os.path.expanduser(v)
    
    @model_validator(mode="after")
    def setup_directories(self) -> "PipelineConfig":
        if self.output_dir and not self.model_dir:
            self.model_dir = os.path.join(self.output_dir, "checkpoints")
        if self.output_dir and not self.log_dir:
            self.log_dir = os.path.join(self.output_dir, "logs")
        return self


class ExperimentConfig(BaseModel):
    """实验配置 - 包含实验名称、描述和元数据"""
    
    name: str = Field(default="experiment")
    description: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    version: str = Field(default="1.0.0")


# =============================================================================
# 主配置类
# =============================================================================

class ConfigSchema(BaseModel):
    """
    配置模式 - 完整的配置结构
    
    这是配置系统的根模型，包含所有配置子模块。
    
    Example:
        >>> config = ConfigSchema.from_yaml("config.yaml")
        >>> print(config.model.clip_variant)
        >>> config.save_yaml("output.yaml")
    """
    
    model_config = {"extra": "forbid"}  # 禁止额外字段
    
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
        description="每类的样本数，-1表示使用全部数据"
    )
    
    # 数据增强
    augment: bool = Field(
        default=True,
        description="是否使用数据增强"
    )
    random_crop: bool = Field(
        default=True,
        description="是否使用随机裁剪"
    )
    random_horizontal_flip: bool = Field(
        default=True,
        description="是否使用随机水平翻转"
    )
    normalize: bool = Field(
        default=True,
        description="是否进行归一化"
    )
    
    # 数据加载
    num_workers: int = Field(
        default=8,
        ge=0,
        description="数据加载的工作进程数"
    )
    pin_memory: bool = Field(
        default=True,
        description="是否将数据固定在内存中"
    )
    drop_last: bool = Field(
        default=False,
        description="是否丢弃不完整的批次"
    )
    
    @field_validator("dataset_sequence")
    @classmethod
    def validate_dataset_sequence(cls, v: List[List[str]]) -> List[List[str]]:
        """验证数据集序列格式"""
        if not v:
            return v
        
        # 检查是否是有效的二维列表
        if not all(isinstance(item, list) for item in v):
            raise ValueError("dataset_sequence must be a list of lists")
        
        # 检查每个数据集名称是字符串
        for seq in v:
            for dataset_name in seq:
                if not isinstance(dataset_name, str):
                    raise ValueError(f"Dataset name must be a string, got {type(dataset_name)}")
        
        return v
    
    @property
    def learning_mode(self) -> LearningMode:
        """根据数据集序列推断学习模式"""
        if not self.dataset_sequence:
            return LearningMode.JOINT
        
        # 如果只有一个子列表，且包含多个数据集，则为联合训练
        if len(self.dataset_sequence) == 1 and len(self.dataset_sequence[0]) > 1:
            return LearningMode.JOINT
        
        # 如果有多个子列表，或者只有一个数据集，则为增量学习
        return LearningMode.INCREMENTAL
    
    @property
    def num_tasks(self) -> int:
        """返回任务数量（数据集序列的子列表数量）"""
        return len(self.dataset_sequence)
    
    @property
    def all_datasets(self) -> List[str]:
        """返回所有数据集名称的扁平列表"""
        return [dataset for seq in self.dataset_sequence for dataset in seq]


class PipelineConfig(BaseModel):
    """
    Pipeline 配置
    
    包含执行模式、评估频率和实验设置。
    """
    # 执行模式
    mode: Literal["train", "eval", "train_eval", "demo"] = Field(
        default="train_eval",
        description="执行模式: train(训练), eval(评估), train_eval(训练+评估), demo(演示)"
    )
    
    # 零样本学习
    zero_shot: bool = Field(
        default=False,
        description="是否执行零样本CLIP评估"
    )
    
    # 继续训练
    continue_train: bool = Field(
        default=False,
        description="是否从之前的检查点继续训练"
    )
    continue_train_first: bool = Field(
        default=False,
        description="是否只继续第一个任务的训练"
    )
    
    # 评估设置
    eval_frequency: int = Field(
        default=1,
        ge=1,
        description="评估频率（每多少个epoch评估一次）"
    )
    save_best_only: bool = Field(
        default=True,
        description="是否只保存最佳模型"
    )
    save_frequency: int = Field(
        default=1,
        ge=1,
        description="保存频率（每多少个epoch保存一次）"
    )
    
    # 输出设置
    output_dir: Optional[str] = Field(
        default=None,
        description="输出目录路径"
    )
    model_dir: Optional[str] = Field(
        default=None,
        description="模型保存目录"
    )
    log_dir: Optional[str] = Field(
        default=None,
        description="日志目录"
    )
    print_freq: int = Field(
        default=10,
        ge=1,
        description="打印频率（每多少个batch打印一次）"
    )
    
    # 系统设置
    seed: Optional[int] = Field(
        default=None,
        description="随机种子"
    )
    deterministic: bool = Field(
        default=False,
        description="是否使用确定性算法（可复现性）"
    )
    gpu: Optional[int] = Field(
        default=None,
        description="指定使用的GPU设备ID"
    )
    prec: PrecisionType = Field(
        default=PrecisionType.AMP,
        description="训练精度类型"
    )
    
    @field_validator("output_dir", "model_dir", "log_dir")
    @classmethod
    def validate_path(cls, v: Optional[str]) -> Optional[str]:
        """验证路径字符串"""
        if v is None:
            return v
        # 展开用户目录
        return os.path.expanduser(v)
    
    @model_validator(mode="after")
    def setup_directories(self) -> "PipelineConfig":
        """自动设置相关目录"""
        if self.output_dir and not self.model_dir:
            self.model_dir = os.path.join(self.output_dir, "checkpoints")
        if self.output_dir and not self.log_dir:
            self.log_dir = os.path.join(self.output_dir, "logs")
        return self


class ExperimentConfig(BaseModel):
    """
    实验配置
    
    包含实验名称、描述和元数据。
    """
    name: str = Field(
        default="experiment",
        description="实验名称"
    )
    description: Optional[str] = Field(
        default=None,
        description="实验描述"
    )
    tags: List[str] = Field(
        default_factory=list,
        description="实验标签"
    )
    version: str = Field(
        default="1.0.0",
        description="配置版本"
    )


# =============================================================================
# 主配置类
# =============================================================================

class ConfigSchema(BaseModel):
    """
    配置模式 - 完整的配置结构
    
    这是配置系统的根模型，包含所有配置子模块。
    
    Example:
        >>> config = ConfigSchema.from_yaml("config.yaml")
        >>> print(config.model.clip_variant)
        >>> config.save_yaml("output.yaml")
    """
    
    model_config = {"extra": "forbid"}  # 禁止额外字段
    
    # 子配置模块
    experiment: ExperimentConfig = Field(
        default_factory=ExperimentConfig,
        description="实验配置"
    )
    model: ModelConfig = Field(
        default_factory=ModelConfig,
        description="模型配置"
    )
    training: TrainingConfig = Field(
        default_factory=TrainingConfig,
        description="训练配置"
    )
    data: DataConfig = Field(
        default_factory=DataConfig,
        description="数据配置"
    )
    pipeline: PipelineConfig = Field(
        default_factory=PipelineConfig,
        description="Pipeline配置"
    )
    
    # 额外配置（用于向后兼容或特定功能）
    extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="额外配置项"
    )
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ConfigSchema":
        """
        从 YAML 文件加载配置
        
        Args:
            path: YAML 文件路径
            
        Returns:
            ConfigSchema 实例
            
        Raises:
            FileNotFoundError: 文件不存在
            ValueError: YAML 解析错误
        """
        import yaml
        
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        if data is None:
            data = {}
        
        return cls.model_validate(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConfigSchema":
        """
        从字典创建配置
        
        Args:
            data: 配置字典
            
        Returns:
            ConfigSchema 实例
        """
        return cls.model_validate(data)
    
    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> Optional[str]:
        """
        将配置
