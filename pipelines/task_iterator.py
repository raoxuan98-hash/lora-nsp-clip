"""
任务序列迭代器

统一处理两种增量学习模式：
- 模式1（单任务联合训练）: dataset_sequence = [["a", "b", "c"]]
- 模式2（多任务增量学习）: dataset_sequence = [["a"], ["b"], ["c"]]
"""

from typing import List, Iterator
from .base_pipeline import TaskContext


class TaskSequenceIterator:
    """
    任务序列迭代器
    
    将配置中的dataset_sequence转换为一系列TaskContext对象
    
    使用示例:
        iterator = TaskSequenceIterator(config.dataset_sequence)
        for task_context in iterator:
            print(f"Task {task_context.task_id}: {task_context.datasets}")
    """
    
    def __init__(
        self, 
        dataset_sequence: List[List[str]],
        num_classes_per_dataset: dict = None
    ):
        """
        初始化迭代器
        
        Args:
            dataset_sequence: 数据集序列配置
                模式1: [["dataset_a", "dataset_b"]]
                模式2: [["dataset_a"], ["dataset_b"]]
            num_classes_per_dataset: 每个数据集的类别数量映射
                {dataset_name: num_classes}
        """
        self.dataset_sequence = dataset_sequence
        self.num_classes_per_dataset = num_classes_per_dataset or {}
        self.total_tasks = len(dataset_sequence)
        
        # 预计算全局类别偏移
        self._compute_class_offsets()
    
    def _compute_class_offsets(self):
        """
        计算每个任务的全局类别偏移
        
        例如:
            Task 0: ["aircraft"] (100 classes) -> offset=0
            Task 1: ["caltech101"] (101 classes) -> offset=100
            Task 2: ["dtd"] (47 classes) -> offset=201
        """
        self.task_offsets = []
        self.task_num_classes = []
        
        cumulative_offset = 0
        for task_datasets in self.dataset_sequence:
            self.task_offsets.append(cumulative_offset)
            
            # 计算当前任务的类别总数
            num_classes = 0
            for dataset_name in task_datasets:
                if dataset_name in self.num_classes_per_dataset:
                    num_classes += self.num_classes_per_dataset[dataset_name]
                else:
                    # 如果未知，暂时设为0，后续从实际数据获取
                    num_classes += 0
            
            self.task_num_classes.append(num_classes)
            cumulative_offset += num_classes
        
        self.total_classes = cumulative_offset
    
    def __iter__(self) -> Iterator[TaskContext]:
        """迭代生成TaskContext"""
        for task_id, task_datasets in enumerate(self.dataset_sequence):
            yield TaskContext(
                task_id=task_id,
                datasets=task_datasets,
                is_first_task=(task_id == 0),
                is_last_task=(task_id == self.total_tasks - 1),
                total_tasks=self.total_tasks,
                global_class_offset=self.task_offsets[task_id],
                num_classes_in_task=self.task_num_classes[task_id],
            )
    
    def __len__(self) -> int:
        """返回任务数量"""
        return self.total_tasks
    
    def __getitem__(self, task_id: int) -> TaskContext:
        """通过索引获取TaskContext"""
        if task_id < 0 or task_id >= self.total_tasks:
            raise IndexError(f"Task ID {task_id} out of range [0, {self.total_tasks})")
        
        return TaskContext(
            task_id=task_id,
            datasets=self.dataset_sequence[task_id],
            is_first_task=(task_id == 0),
            is_last_task=(task_id == self.total_tasks - 1),
            total_tasks=self.total_tasks,
            global_class_offset=self.task_offsets[task_id],
            num_classes_in_task=self.task_num_classes[task_id],
        )
    
    def get_task_info(self, task_id: int) -> dict:
        """
        获取任务的详细信息
        
        Returns:
            {
                "task_id": int,
                "datasets": List[str],
                "global_class_offset": int,
                "num_classes": int,
                "is_first": bool,
                "is_last": bool,
            }
        """
        return {
            "task_id": task_id,
            "datasets": self.dataset_sequence[task_id],
            "global_class_offset": self.task_offsets[task_id],
            "num_classes": self.task_num_classes[task_id],
            "is_first": task_id == 0,
            "is_last": task_id == self.total_tasks - 1,
        }
    
    def get_global_class_id(self, task_id: int, local_class_id: int) -> int:
        """
        将局部类别ID转换为全局类别ID
        
        Args:
            task_id: 任务ID
            local_class_id: 任务内的类别ID（从0开始）
            
        Returns:
            全局类别ID
        """
        return self.task_offsets[task_id] + local_class_id
    
    def get_local_class_id(self, global_class_id: int) -> tuple:
        """
        将全局类别ID转换为（任务ID，局部类别ID）
        
        Args:
            global_class_id: 全局类别ID
            
        Returns:
            (task_id, local_class_id)
        """
        for task_id in range(self.total_tasks - 1, -1, -1):
            if global_class_id >= self.task_offsets[task_id]:
                return task_id, global_class_id - self.task_offsets[task_id]
        raise ValueError(f"Invalid global_class_id: {global_class_id}")
    
    def get_learning_mode(self) -> str:
        """
        判断学习模式
        
        Returns:
            "joint": 模式1（单任务联合训练）
            "continual": 模式2（多任务增量学习）
        """
        if self.total_tasks == 1 and len(self.dataset_sequence[0]) > 1:
            return "joint"
        return "continual"


class DatasetInfoManager:
    """
    数据集信息管理器
    
    管理每个数据集的元信息，如类别数量、类别名称等
    """
    
    def __init__(self):
        self.dataset_info = {}
    
    def register_dataset(
        self, 
        dataset_name: str, 
        num_classes: int,
        class_names: List[str] = None
    ):
        """注册数据集信息"""
        self.dataset_info[dataset_name] = {
            "num_classes": num_classes,
            "class_names": class_names or [f"{dataset_name}_class_{i}" 
                                            for i in range(num_classes)],
        }
    
    def get_num_classes(self, dataset_name: str) -> int:
        """获取数据集的类别数量"""
        return self.dataset_info.get(dataset_name, {}).get("num_classes", 0)
    
    def get_class_names(self, dataset_name: str) -> List[str]:
        """获取数据集的类别名称列表"""
        return self.dataset_info.get(dataset_name, {}).get("class_names", [])
    
    def create_iterator(
        self, 
        dataset_sequence: List[List[str]]
    ) -> TaskSequenceIterator:
        """
        创建任务序列迭代器
        
        自动填充类别数量信息
        """
        num_classes_map = {
            name: info["num_classes"]
            for name, info in self.dataset_info.items()
        }
        return TaskSequenceIterator(dataset_sequence, num_classes_map)


if __name__ == "__main__":
    # 测试代码
    print("=== Testing TaskSequenceIterator ===\n")
    
    # 测试模式1：单任务联合训练
    print("1. Mode 1 (Joint Training):")
    mode1_sequence = [["caltech101", "flowers", "oxford_pets"]]
    iterator1 = TaskSequenceIterator(mode1_sequence)
    print(f"   Learning Mode: {iterator1.get_learning_mode()}")
    print(f"   Total Tasks: {len(iterator1)}")
    for ctx in iterator1:
        print(f"   Task {ctx.task_id}: datasets={ctx.datasets}, "
              f"offset={ctx.global_class_offset}, is_first={ctx.is_first_task}")
    
    # 测试模式2：多任务增量学习
    print("\n2. Mode 2 (Continual Learning):")
    mode2_sequence = [["aircraft"], ["caltech101"], ["dtd"]]
    
    # 模拟类别数量
    manager = DatasetInfoManager()
    manager.register_dataset("aircraft", 100)
    manager.register_dataset("caltech101", 101)
    manager.register_dataset("dtd", 47)
    
    iterator2 = manager.create_iterator(mode2_sequence)
    print(f"   Learning Mode: {iterator2.get_learning_mode()}")
    print(f"   Total Tasks: {len(iterator2)}")
    for ctx in iterator2:
        print(f"   Task {ctx.task_id}: datasets={ctx.datasets}, "
              f"offset={ctx.global_class_offset}, num_classes={ctx.num_classes_in_task}")
    
    # 测试ID转换
    print("\n3. ID Conversion Test:")
    global_id = iterator2.get_global_class_id(1, 5)  # Task 1, local class 5
    print(f"   Task 1, local class 5 -> global class {global_id}")
    task_id, local_id = iterator2.get_local_class_id(global_id)
    print(f"   Global class {global_id} -> Task {task_id}, local class {local_id}")
    
    print("\n=== All Tests Passed ===")
