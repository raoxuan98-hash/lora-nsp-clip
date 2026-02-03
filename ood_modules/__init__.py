# -*- coding: utf-8 -*-
"""
OOD 检测器比较框架 - 模块化版本
"""

from .core import OODDetectionBenchmark
from .evaluator import OODEvaluator
from .visualizer import OODVisualizer
from .results import OODResultsProcessor
from .utils import OODUtils

__version__ = "1.0.0"
__all__ = [
    "OODDetectionBenchmark",
    "OODEvaluator",
    "OODVisualizer",
    "OODResultsProcessor",
    "OODUtils"
]

# 提供便捷的导入方式
Benchmark = OODDetectionBenchmark
Evaluator = OODEvaluator
Visualizer = OODVisualizer
ResultsProcessor = OODResultsProcessor
Utils = OODUtils