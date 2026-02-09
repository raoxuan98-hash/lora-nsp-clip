"""
Pipeline模块

提供CLIP持续学习的完整Pipeline实现
"""

from .base_pipeline import (
    BasePipeline,
    TaskContext,
    ModelState,
    StatsCache,
)

from .task_iterator import (
    TaskSequenceIterator,
    DatasetInfoManager,
)

from .orchestrator import (
    PipelineOrchestrator,
    SimplePipelineRunner,
)

from .training_pipeline import (
    TrainingPipeline,
    SimpleTrainingPipeline,
)

from .inference_pipeline import (
    InferencePipeline,
    SimpleInferencePipeline,
)

from .evaluation_pipeline import (
    EvaluationPipeline,
    SimpleEvaluationPipeline,
)

__all__ = [
    # 基础类
    "BasePipeline",
    "TaskContext",
    "ModelState",
    "StatsCache",
    # 迭代器
    "TaskSequenceIterator",
    "DatasetInfoManager",
    # 编排器
    "PipelineOrchestrator",
    "SimplePipelineRunner",
    # Pipeline
    "TrainingPipeline",
    "SimpleTrainingPipeline",
    "InferencePipeline",
    "SimpleInferencePipeline",
    "EvaluationPipeline",
    "SimpleEvaluationPipeline",
]
