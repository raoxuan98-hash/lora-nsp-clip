# -*- coding: utf-8 -*-
"""
OOD 检测器系统性比较框架 - 模块化版本入口点
基于 classifier 文件夹中的 LDA 和 lowrank_DA 分类器，构建多种 OOD 分类器并进行性能比较

此文件是模块化版本的统一入口点，提供与原始版本完全兼容的 API
"""

# 直接重新导出模块化组件
from ood_modules import (
    OODDetectionBenchmark,
    OODEvaluator,
    OODVisualizer,
    OODResultsProcessor,
    OODUtils
)

# 提供便捷的别名
Benchmark = OODDetectionBenchmark
Evaluator = OODEvaluator
Visualizer = OODVisualizer
ResultsProcessor = OODResultsProcessor
Utils = OODUtils

# 导出所有公共接口
__all__ = [
    "OODDetectionBenchmark",
    "OODEvaluator",
    "OODVisualizer",
    "OODResultsProcessor",
    "OODUtils",
    "Benchmark",
    "Evaluator",
    "Visualizer",
    "ResultsProcessor",
    "Utils"
]

# 打印模块化状态信息
print("OOD 检测器比较框架 - 模块化版本已加载")
print("模块化组件位于: ood_modules/")
print("可用组件:")
print("  - OODDetectionBenchmark: 核心基准测试类")
print("  - OODEvaluator: 评估器模块")
print("  - OODVisualizer: 可视化模块")
print("  - OODResultsProcessor: 结果处理模块")
print("  - OODUtils: 工具模块")