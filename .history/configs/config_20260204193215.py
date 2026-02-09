"""
主配置类 - 配置管理系统的核心模块

该模块提供统一的配置管理接口，支持：
- 从 YAML 文件加载配置
- 命令行参数覆盖
- 配置验证和默认值管理
- 配置合并和更新

Example:
    >>> from configs.config import ConfigManager
    >>> config = ConfigManager.load("config.yaml")
    >>> config.merge_from_args(args)  # 从命令行参数覆盖
    >>> print(config.model.clip_variant)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# 导入配置模式
from configs.schema import (
    ConfigSchema,
    CLIPVariant,
    ClassifierType,
    LearningMode,
    LossType,
    PrecisionType,
    PEFTMethod,
)


class ConfigManager:
    """
    配置管理器 - 提供统一的配置加载、验证和管理接口
    
    Attributes:
        config (ConfigSchema): 内部配置对象
        
    Example:
        >>> manager = ConfigManager("config.yaml")
        >>> manager.merge_from_dict({"training": {"lr": 0.001}})
        >>> manager.save("output.yaml")
    """
    
    def __init__(self, config: Optional[Union[ConfigSchema, str, Path, Dict]] = None):
        """
        初始化配置管理器
        
        Args:
            config: 可以是以下类型之一：
                - None: 创建默认配置
                - ConfigSchema: 直接使用
                - str/Path: YAML 文件路径
                - Dict: 配置字典
        """
        if config is None:
            self._config = ConfigSchema()
        elif isinstance(config, ConfigSchema):
            self._config = config
        elif isinstance(config, (str, Path)):
            self._config = ConfigSchema.from_yaml(config)
        elif isinstance(config, dict):
            self._config = ConfigSchema.from_dict(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")
    
    @property
    def config(self) -> ConfigSchema:
        """获取内部配置对象"""
        return self._config
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "ConfigManager":
        """
        从 YAML 文件加载配置
        
        Args:
            path: YAML 文件路径
            
        Returns:
            ConfigManager 实例
        """
        return cls(path)
    
    def save(self, path: Union[str, Path]) -> None:
        """
        保存配置到 YAML 文件
        
        Args:
            path: 保存路径
        """
        self._config.to_yaml(path)
    
    def merge_from_dict(self, updates: Dict[str, Any]) -> "ConfigManager":
        """
        从字典合并配置更新
        
        Args:
            updates: 配置更新字典
            
        Returns:
            self（支持链式调用）
        """
        current = self._config.to_dict()
        
        def deep_merge(base: Dict, update: Dict) -> Dict:
            for key, value in update.items():
                if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                    base[key] = deep_merge(base[key], value)
                else:
                    base[key] = value
            return base
        
        merged = deep_merge(current, updates)
        self._config = ConfigSchema.model_validate(merged)
        return self
    
    def merge_from_args(self, args: argparse.Namespace) -> "ConfigManager":
        """
        从命令行参数合并配置
        
        Args:
            args: 解析后的命令行参数
            
        Returns:
            self（支持链式调用）
        """
        updates = {}
        
        # 映射命令行参数到配置键
        arg_mapping = {
            "clip_variant": ("model", "clip_variant"),
            "backbone": ("model", "clip_variant"),
            "resolution": ("model", "resolution"),
            "lora_k": ("model", "lora_k"),
            "prototype_k": ("model", "prototype_k"),
            "image_prototypes_weight_coef": ("model", "image_prototypes_weight_coef"),
            "num_epochs": ("training", "num_epochs"),
            "batch_size": ("training", "batch_size"),
            "lr": ("training", "lr"),
            "weight_decay": ("training", "weight_decay"),
            "loss_type": ("training", "loss_type"),
            "dataset_sequence": ("data", "dataset_sequence"),
            "root": ("data", "root"),
            "num_shots": ("data", "num_shots"),
            "num_workers": ("data", "num_workers"),
            "output_dir": ("pipeline", "output_dir"),
            "model_dir": ("pipeline", "model_dir"),
            "print_freq": ("pipeline", "print_freq"),
            "seed": ("pipeline", "seed"),
            "deterministic": ("pipeline", "deterministic"),
            "gpu": ("pipeline", "gpu"),
            "prec": ("pipeline", "prec"),
            "zero_shot": ("pipeline", "zero_shot"),
            "continue_train": ("pipeline", "continue_train"),
            "continue_train_first": ("pipeline", "continue_train_first"),
        }
        
        for arg_name, (section, key) in arg_mapping.items():
            if hasattr(args, arg_name):
                value = getattr(args, arg_name)
                if value is not None:
                    if section not in updates:
                        updates[section] = {}
                    updates[section][key] = value
        
        if updates:
            self.merge_from_dict(updates)
        
        return self
    
    def get(self, key: str, default: Any = None) -> Any:
        """通过点分隔键获取配置值"""
        return self._config.get(key, default)
    
    def __getitem__(self, key: str) -> Any:
        """支持字典风格的访问"""
        return self._config[key]
    
    def __contains__(self, key: str) -> bool:
        """支持 in 操作符"""
        return key in self._config
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return self._config.to_dict()
    
    def to_yaml(self) -> str:
        """将配置转换为 YAML 字符串"""
        return self._config.to_yaml()
    
    def __repr__(self) -> str:
        return f"ConfigManager(config={self._config})"
    
    def __str__(self) -> str:
        return self.to_yaml()


# =============================================================================
# 工具函数
# =============================================================================

def load_config(path: Union[str, Path]) -> ConfigManager:
    """
    从 YAML 文件加载配置
    
    Args:
        path: YAML 文件路径
        
    Returns:
        ConfigManager 实例
    """
    return ConfigManager.load(path)


def merge_configs(base: Union[ConfigManager, ConfigSchema, Dict], 
                  override: Dict[str, Any]) -> ConfigManager:
    """
    合并配置
    
    Args:
        base: 基础配置
        override: 覆盖配置
        
    Returns:
        新的 ConfigManager 实例
    """
    if isinstance(base, ConfigManager):
        manager = ConfigManager(base.config)
    elif isinstance(base, ConfigSchema):
        manager = ConfigManager(base)
    else:
        manager = ConfigManager(base)
    
    manager.merge_from_dict(override)
    return manager


def get_default_config() -> ConfigManager:
    """获取默认配置"""
    return ConfigManager()


# =============================================================================
# 向后兼容
# =============================================================================

# 为了向后兼容，保留旧的配置类名
def create_config_from_yacs(cfg_node) -> ConfigManager:
    """
    从 YACS CfgNode 创建新的配置管理器
    
    Args:
        cfg_node: YACS CfgNode 对象
        
    Returns:
        ConfigManager 实例
    """
    def cn_to_dict(cn):
        """递归转换 CfgNode 为字典"""
        result = {}
        for k, v in cn.items():
            if isinstance(v, type(cn)):
                result[k] = cn_to_dict(v)
            else:
                result[k] = v
        return result
    
    data = cn_to_dict(cfg_node)
    return ConfigManager(data)


# =============================================================================
# 使用示例
# =============================================================================

if __name__ == "__main__":
    # 示例 1: 创建默认配置
    print("=== 示例 1: 默认配置 ===")
    config = get_default_config()
    print(config.to_yaml())
    
    # 示例 2: 从字典创建配置
    print("\n=== 示例 2: 从字典创建 ===")
    config = ConfigManager({
        "model": {"clip_variant": "CLIP-ViT-B/16", "lora_k": 32},
        "data": {"dataset_sequence": [["aircraft", "caltech101"], ["dtd"]]},
        "training": {"num_epochs": 50, "lr": 0.001}
    })
    print(f"模型变体: {config['model.clip_variant']}")
    print(f"学习模式: {config.config.data.learning_mode}")
    print(f"任务数量: {config.config.data.num_tasks}")
    
    # 示例 3: 合并配置
    print("\n=== 示例 3: 合并配置 ===")
    base_config = ConfigManager()
    updated = merge_configs(base_config, {
        "training": {"lr": 0.0001, "batch_size": 256}
    })
    print(f"学习率: {updated['training.lr']}")
    print(f"批次大小: {updated['training.batch_size']}")
