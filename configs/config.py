"""
配置管理系统

支持两种增量学习模式：
- 模式1（单任务联合训练）: dataset_sequence = [["dataset_a", "dataset_b"]]
- 模式2（多任务增量学习）: dataset_sequence = [["dataset_a"], ["dataset_b"]]
"""

import yaml
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from pathlib import Path


@dataclass
class LoRAConfig:
    """LoRA配置"""
    rank: int = 4
    type: str = "lora_nsp"  # "lora_sgp" or "lora_nsp"
    nsp_eps: float = 0.05
    nsp_weight: float = 0.02
    weight_temp: float = 1.0
    weight_kind: str = "log1p"
    weight_p: float = 1.0


@dataclass
class DistillationConfig:
    """知识蒸馏配置"""
    enabled: bool = True
    fd_weight: float = 1.0  # Feature Distillation weight
    cd_weight: float = 1.0  # Cross-modal Distillation weight
    reference_dataset: str = "flickr8k"
    reference_batch_size: int = 32
    reference_dataset_root: str = "/data1/open_datasets/flickr8k/"


@dataclass
class TrainingConfig:
    """训练配置"""
    enabled: bool = True
    num_iterations: int = 800
    learning_rate: float = 1e-4
    weight_decay: float = 3e-5
    batch_size: int = 32
    num_workers: int = 4
    num_shots: int = 16  # Few-shot learning shots
    
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)


@dataclass
class EnsembleConfig:
    """集成分类器配置"""
    alpha: float = 0.5  # 0=纯零样本, 1=纯LR-RGDA


@dataclass
class OODDetectionConfig:
    """OOD检测配置"""
    enabled: bool = True
    threshold: float = 0.5  # 需要通过交叉验证选择
    recall_target: float = 0.95  # ID召回率目标


@dataclass
class LRRGDAConfig:
    """LR-RGDA分类器配置"""
    rank: int = 10
    reg: float = 1e-4


@dataclass
class InferenceConfig:
    """推理端配置"""
    cache_dir: str = "./cache"
    max_num_per_test_dataset: int = 1000
    
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    ood_detection: OODDetectionConfig = field(default_factory=OODDetectionConfig)
    lr_rgda: LRRGDAConfig = field(default_factory=LRRGDAConfig)


@dataclass
class EvaluationConfig:
    """评估配置"""
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "auc", "f1"])
    save_predictions: bool = False


@dataclass
class ExperimentConfig:
    """
    实验配置主类
    
    使用示例:
        # 从YAML加载
        config = ExperimentConfig.from_yaml("config.yaml")
        
        # 创建默认配置
        config = ExperimentConfig()
        
        # 保存配置
        config.save_yaml("config.yaml")
    """
    # 实验基本信息
    name: str = "clip_continual_learning"
    output_dir: str = "./outputs"
    seed: int = 42
    device: str = "cuda"
    
    # 数据集配置
    # 模式1: [["caltech101", "flowers", "oxford_pets"]]  (单任务联合训练)
    # 模式2: [["aircraft"], ["caltech101"], ["dtd"]]    (多任务增量学习)
    dataset_sequence: List[List[str]] = field(default_factory=list)
    data_root: str = "/home/raoxuan/projects/data/X-TAIL/"
    
    # ID/OOD数据集划分（用于评估）
    id_datasets: List[str] = field(default_factory=list)
    ood_datasets: List[str] = field(default_factory=list)
    
    # 子模块配置
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def __post_init__(self):
        """配置验证和初始化"""
        # 确保dataset_sequence是list of list
        if self.dataset_sequence and not isinstance(self.dataset_sequence[0], list):
            raise ValueError("dataset_sequence must be a list of lists, e.g., [[\"dataset_a\"], [\"dataset_b\"]]")
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 创建缓存目录
        os.makedirs(self.inference.cache_dir, exist_ok=True)
    
    @property
    def num_tasks(self) -> int:
        """返回任务数量"""
        return len(self.dataset_sequence)
    
    @property
    def learning_mode(self) -> str:
        """
        判断学习模式
        - "joint": 模式1（单任务联合训练）
        - "continual": 模式2（多任务增量学习）
        """
        if self.num_tasks == 1 and len(self.dataset_sequence[0]) > 1:
            return "joint"
        return "continual"
    
    def get_task_datasets(self, task_id: int) -> List[str]:
        """获取指定任务的数据集列表"""
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError(f"Invalid task_id {task_id}, should be in [0, {self.num_tasks})")
        return self.dataset_sequence[task_id]
    
    def get_all_datasets(self) -> List[str]:
        """获取所有涉及的数据集（去重）"""
        all_datasets = []
        for task_datasets in self.dataset_sequence:
            all_datasets.extend(task_datasets)
        return list(dict.fromkeys(all_datasets))  # 保持顺序去重
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def save_yaml(self, path: str):
        """保存为YAML文件"""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """从YAML文件加载"""
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ExperimentConfig":
        """从字典创建配置"""
        # 处理嵌套配置
        training_dict = config_dict.pop('training', {})
        inference_dict = config_dict.pop('inference', {})
        evaluation_dict = config_dict.pop('evaluation', {})
        
        # 处理training嵌套
        lora_dict = training_dict.pop('lora', {})
        distillation_dict = training_dict.pop('distillation', {})
        
        # 处理inference嵌套
        ensemble_dict = inference_dict.pop('ensemble', {})
        ood_dict = inference_dict.pop('ood_detection', {})
        lr_rgda_dict = inference_dict.pop('lr_rgda', {})
        
        # 构建配置对象
        config = cls(**config_dict)
        
        config.training = TrainingConfig(**training_dict)
        config.training.lora = LoRAConfig(**lora_dict)
        config.training.distillation = DistillationConfig(**distillation_dict)
        
        config.inference = InferenceConfig(**inference_dict)
        config.inference.ensemble = EnsembleConfig(**ensemble_dict)
        config.inference.ood_detection = OODDetectionConfig(**ood_dict)
        config.inference.lr_rgda = LRRGDAConfig(**lr_rgda_dict)
        
        config.evaluation = EvaluationConfig(**evaluation_dict)
        
        return config


def create_mode1_config(
    id_datasets: List[str],
    ood_datasets: List[str],
    output_dir: str = "./outputs/mode1"
) -> ExperimentConfig:
    """
    创建模式1（单任务联合训练）配置
    
    Args:
        id_datasets: ID数据集列表（用于训练）
        ood_datasets: OOD数据集列表（仅用于评估）
        output_dir: 输出目录
    """
    config = ExperimentConfig(
        name="mode1_joint_training",
        output_dir=output_dir,
        dataset_sequence=[id_datasets],  # 所有ID数据集作为一个任务
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
    )
    return config


def create_mode2_config(
    dataset_sequence: List[List[str]],
    id_datasets: List[str],
    ood_datasets: List[str],
    output_dir: str = "./outputs/mode2"
) -> ExperimentConfig:
    """
    创建模式2（多任务增量学习）配置
    
    Args:
        dataset_sequence: 数据集序列，每个元素是一个任务
        id_datasets: ID数据集列表（用于评估ID性能）
        ood_datasets: OOD数据集列表（用于评估OOD性能）
        output_dir: 输出目录
    """
    config = ExperimentConfig(
        name="mode2_continual_learning",
        output_dir=output_dir,
        dataset_sequence=dataset_sequence,
        id_datasets=id_datasets,
        ood_datasets=ood_datasets,
    )
    return config


# 预定义配置模板
MODE1_DEFAULT_CONFIG = {
    "name": "mode1_joint_training",
    "dataset_sequence": [["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"]],
    "id_datasets": ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"],
    "ood_datasets": ["dtd", "eurosat", "mnist", "sun397"],
}

MODE2_DEFAULT_CONFIG = {
    "name": "mode2_continual_learning",
    "dataset_sequence": [
        ["aircraft"],
        ["caltech101"],
        ["dtd"],
        ["eurosat"],
        ["flowers"],
        ["food101"],
        ["mnist"],
        ["oxford_pets"],
        ["stanford_cars"],
        ["sun397"],
    ],
    "id_datasets": ["caltech101", "flowers", "oxford_pets", "stanford_cars", "food101"],
    "ood_datasets": ["dtd", "eurosat", "mnist", "sun397"],
}


if __name__ == "__main__":
    # 测试配置系统
    print("=== Testing Config System ===\n")
    
    # 测试模式1配置
    print("1. Mode 1 (Joint Training) Config:")
    config1 = create_mode1_config(
        id_datasets=["caltech101", "flowers", "oxford_pets"],
        ood_datasets=["dtd", "eurosat"],
        output_dir="./outputs/mode1_test"
    )
    print(f"   Learning Mode: {config1.learning_mode}")
    print(f"   Num Tasks: {config1.num_tasks}")
    print(f"   Task 0 Datasets: {config1.get_task_datasets(0)}")
    print(f"   All Datasets: {config1.get_all_datasets()}")
    
    # 测试模式2配置
    print("\n2. Mode 2 (Continual Learning) Config:")
    config2 = create_mode2_config(
        dataset_sequence=[["aircraft"], ["caltech101"], ["dtd"]],
        id_datasets=["caltech101"],
        ood_datasets=["dtd"],
        output_dir="./outputs/mode2_test"
    )
    print(f"   Learning Mode: {config2.learning_mode}")
    print(f"   Num Tasks: {config2.num_tasks}")
    for i in range(config2.num_tasks):
        print(f"   Task {i} Datasets: {config2.get_task_datasets(i)}")
    
    # 测试保存和加载
    print("\n3. Save and Load Test:")
    config1.save_yaml("/tmp/test_config.yaml")
    loaded_config = ExperimentConfig.from_yaml("/tmp/test_config.yaml")
    print(f"   Loaded config name: {loaded_config.name}")
    print(f"   Loaded learning mode: {loaded_config.learning_mode}")
    
    print("\n=== All Tests Passed ===")
