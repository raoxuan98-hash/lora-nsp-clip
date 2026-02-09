"""
配置管理模块

该模块提供项目的完整配置管理功能：
- 配置模式定义 (schema.py)
- 配置管理器 (config.py)

Example:
    >>> from configs import ConfigManager, ConfigSchema
    >>> 
    >>> # 从 YAML 文件加载配置
    >>> config = ConfigManager.load("configs/default.yaml")
    >>> 
    >>> # 访问配置值
    >>> print(config["model.clip_variant"])
    >>> print(config.config.training.lr)
    >>> 
    >>> # 合并配置更新
    >>> config.merge_from_dict({"training": {"lr": 0.001}})
"""

from configs.schema import (
    ConfigSchema,
    ModelConfig,
    TrainingConfig,
    DataConfig,
    PipelineConfig,
    ExperimentConfig,
    CLIPVariant,
    ClassifierType,
    LearningMode,
    LossType,
    PrecisionType,
    PEFTMethod,
)

from configs.config import (
    ConfigManager,
    load_config,
    merge_configs,
    get_default_config,
    create_config_from_yacs,
)

# 向后兼容
Config = ConfigSchema

__all__ = [
    # 主配置类
    "ConfigSchema",
    "ConfigManager",
    "Config",  # 向后兼容
    
    # 子配置类
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "PipelineConfig",
    "ExperimentConfig",
    
    # 枚举类型
    "CLIPVariant",
    "ClassifierType",
    "LearningMode",
    "LossType",
    "PrecisionType",
    "PEFTMethod",
    
    # 工具函数
    "load_config",
    "merge_configs",
    "get_default_config",
    "create_config_from_yacs",
]
