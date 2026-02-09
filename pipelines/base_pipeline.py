"""
Pipeline基础抽象类

定义所有Pipeline组件的通用接口
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List
import torch


@dataclass
class TaskContext:
    """
    任务上下文
    
    包含当前任务的所有相关信息
    """
    task_id: int                            # 任务ID（从0开始）
    datasets: List[str]                     # 当前任务涉及的数据集列表
    is_first_task: bool                     # 是否是第一个任务
    is_last_task: bool                      # 是否是最后一个任务
    total_tasks: int                        # 总任务数
    global_class_offset: int = 0            # 全局类别偏移量（用于标签映射）
    num_classes_in_task: int = 0            # 当前任务的类别数量
    
    def __post_init__(self):
        """计算派生属性"""
        if self.num_classes_in_task == 0:
            # 如果未指定，默认使用数据集数量（每个数据集可能有多个类别）
            pass


@dataclass
class ModelState:
    """
    模型状态
    
    封装模型在任务间的状态传递
    """
    model: Optional[torch.nn.Module] = None           # 微调后的模型
    model_pretrain: Optional[torch.nn.Module] = None  # 预训练模型（frozen，用于蒸馏）
    training_history: Dict = field(default_factory=dict)  # 训练历史
    task_id: int = -1                                 # 所属任务ID
    
    def get_model_dict(self) -> Dict[str, torch.Tensor]:
        """获取模型状态字典"""
        if self.model is None:
            return {}
        return self.model.state_dict()


@dataclass
class StatsCache:
    """
    统计量缓存
    
    在增量学习场景下，缓存每个类别的统计信息
    而不是原始数据
    """
    # 类别统计量: {global_class_id: ClassStats}
    class_stats: Dict[str, Any] = field(default_factory=dict)
    
    # 数据集到类别的映射: {dataset_name: [global_class_ids]}
    dataset_to_classes: Dict[str, List[int]] = field(default_factory=dict)
    
    # 任务到数据集的映射: {task_id: [dataset_names]}
    task_to_datasets: Dict[int, List[str]] = field(default_factory=dict)
    
    # 类别名称映射: {global_class_id: class_name}
    class_id_to_name: Dict[int, str] = field(default_factory=dict)
    
    version: str = "1.0"
    
    def add_task_stats(
        self, 
        task_id: int, 
        dataset_name: str,
        class_stats_list: List[Dict[str, Any]]
    ):
        """
        添加新任务的统计量
        
        Args:
            task_id: 任务ID
            dataset_name: 数据集名称
            class_stats_list: 每个类别的统计信息列表
                每个元素包含: {
                    "global_class_id": int,
                    "mean": np.array or torch.Tensor,
                    "cov": np.array or torch.Tensor,
                    "n_samples": int,
                    "class_name": str
                }
        """
        # 记录任务到数据集的映射
        if task_id not in self.task_to_datasets:
            self.task_to_datasets[task_id] = []
        if dataset_name not in self.task_to_datasets[task_id]:
            self.task_to_datasets[task_id].append(dataset_name)
        
        # 记录数据集到类别的映射
        if dataset_name not in self.dataset_to_classes:
            self.dataset_to_classes[dataset_name] = []
        
        # 添加类别统计量
        for stat in class_stats_list:
            global_class_id = stat["global_class_id"]
            key = f"class_{global_class_id}"
            
            self.class_stats[key] = {
                "mean": stat["mean"],
                "cov": stat["cov"],
                "n_samples": stat["n_samples"],
                "global_class_id": global_class_id,
                "dataset_name": dataset_name,
                "class_name": stat.get("class_name", f"class_{global_class_id}"),
                "task_id": task_id,
            }
            
            if global_class_id not in self.dataset_to_classes[dataset_name]:
                self.dataset_to_classes[dataset_name].append(global_class_id)
            
            self.class_id_to_name[global_class_id] = stat.get(
                "class_name", f"class_{global_class_id}"
            )
    
    def get_all_stats(self) -> Dict[str, Any]:
        """获取所有缓存的统计量"""
        return self.class_stats.copy()
    
    def get_stats_by_dataset(self, dataset_name: str) -> Dict[str, Any]:
        """获取指定数据集的统计量"""
        class_ids = self.dataset_to_classes.get(dataset_name, [])
        return {
            f"class_{cid}": self.class_stats[f"class_{cid}"]
            for cid in class_ids
            if f"class_{cid}" in self.class_stats
        }
    
    def get_stats_by_task(self, task_id: int) -> Dict[str, Any]:
        """获取指定任务的统计量"""
        datasets = self.task_to_datasets.get(task_id, [])
        result = {}
        for dataset_name in datasets:
            result.update(self.get_stats_by_dataset(dataset_name))
        return result
    
    def get_num_classes(self) -> int:
        """获取已缓存的总类别数"""
        return len(self.class_stats)
    
    def save(self, path: str):
        """保存缓存到磁盘"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                "class_stats": self.class_stats,
                "dataset_to_classes": self.dataset_to_classes,
                "task_to_datasets": self.task_to_datasets,
                "class_id_to_name": self.class_id_to_name,
                "version": self.version,
            }, f)
    
    @classmethod
    def load(cls, path: str) -> "StatsCache":
        """从磁盘加载缓存"""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        cache = cls()
        cache.class_stats = data.get("class_stats", {})
        cache.dataset_to_classes = data.get("dataset_to_classes", {})
        cache.task_to_datasets = data.get("task_to_datasets", {})
        cache.class_id_to_name = data.get("class_id_to_name", {})
        cache.version = data.get("version", "1.0")
        return cache


class BasePipeline(ABC):
    """
    Pipeline基类
    
    所有Pipeline组件（TrainingPipeline, InferencePipeline, EvaluationPipeline）
    都应继承此类并实现run方法
    """
    
    def __init__(self, config: Any):
        """
        初始化Pipeline
        
        Args:
            config: 配置对象（ExperimentConfig或其子集）
        """
        self.config = config
    
    @abstractmethod
    def run(
        self,
        task_context: TaskContext,
        model_state: ModelState,
        stats_cache: Optional[StatsCache] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        执行Pipeline
        
        Args:
            task_context: 任务上下文
            model_state: 当前模型状态
            stats_cache: 统计量缓存（可选）
            **kwargs: 额外的参数
            
        Returns:
            包含执行结果的字典，至少包含以下键：
            - "model_state": 更新后的模型状态
            - "stats_cache": 更新后的统计量缓存（如果适用）
            - "results": 执行结果（如评估指标）
        """
        pass
    
    def preprocess(self, task_context: TaskContext, **kwargs) -> None:
        """
        预处理钩子
        
        子类可以重写此方法以添加自定义预处理逻辑
        """
        pass
    
    def postprocess(self, results: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        后处理钩子
        
        子类可以重写此方法以添加自定义后处理逻辑
        
        Args:
            results: run方法返回的结果
            
        Returns:
            处理后结果
        """
        return results
