"""
配置工具模块

该模块提供与旧版 YACS 配置的向后兼容，
并增加了向新 Pydantic 配置系统迁移的适配器。

推荐使用新配置系统:
    >>> from configs import ConfigManager
    >>> config = ConfigManager("config.yaml")

向后兼容 (旧代码):
    >>> from utils.config import _C
    >>> _C.merge_from_file("config.yaml")
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# 尝试导入 YACS，如果不存在则提供警告
try:
    from yacs.config import CfgNode as CN
    YACS_AVAILABLE = True
except ImportError:
    YACS_AVAILABLE = False
    # 创建一个假的 CfgNode 类以保持向后兼容
    class CN(dict):
        """模拟 YACS CfgNode 的简化版本"""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._frozen = False
        
        def merge_from_file(self, cfg_filename):
            raise ImportError("YACS is not installed. Use new config system: from configs import ConfigManager")
        
        def merge_from_list(self, cfg_list):
_C.t_ssf_attn = False
_C.t_ssf_mlp = False
_C.t_ssf_ln = False
_C.t_mask = False   # fine-tuning a specific proportion of all parameters
_C.t_partial = None  # fine-tuning (or parameter-efficient fine-tuning) partial block layers
_C.t_adapter_dim = None  # bottle dimension for adapter / adaptformer / lora.
_C.t_mask_ratio = None
_C.t_mask_seed = None
_C.alpha = 1.0
_C.beta = 1.0

_C.zero_shot = False  # zero-shot CLIP
_C.continue_train = False
_C.continue_train_first = False
