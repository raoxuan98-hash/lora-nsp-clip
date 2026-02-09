"""
Pipeline编排器

协调TrainingPipeline、InferencePipeline和EvaluationPipeline的执行
管理任务间的状态传递
"""

import os
import json
import torch
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from .base_pipeline import BasePipeline, TaskContext, ModelState, StatsCache
from .task_iterator import TaskSequenceIterator


class PipelineOrchestrator:
    """
    Pipeline编排器
    
    负责：
    1. 加载配置并初始化所有Pipeline组件
    2. 协调各个Pipeline的执行顺序
    3. 管理任务间的状态传递（model_state, stats_cache）
    4. 保存和加载中间结果
    
    使用示例:
        orchestrator = PipelineOrchestrator(config)
        orchestrator.register_training_pipeline(training_pipeline)
        orchestrator.register_inference_pipeline(inference_pipeline)
        orchestrator.register_evaluation_pipeline(evaluation_pipeline)
        results = orchestrator.run()
    """
    
    def __init__(
        self,
        config: Any,
        output_dir: Optional[str] = None,
        resume_from: Optional[str] = None
    ):
        """
        初始化编排器
        
        Args:
            config: 实验配置（ExperimentConfig）
            output_dir: 输出目录（覆盖config中的设置）
            resume_from: 从指定检查点恢复（路径）
        """
        self.config = config
        self.output_dir = output_dir or config.output_dir
        self.resume_from = resume_from
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)
        
        # Pipeline组件
        self.training_pipeline: Optional[BasePipeline] = None
        self.inference_pipeline: Optional[BasePipeline] = None
        self.evaluation_pipeline: Optional[BasePipeline] = None
        
        # 任务迭代器
        self.task_iterator: Optional[TaskSequenceIterator] = None
        
        # 运行状态
        self.current_task_id = 0
        self.all_results: List[Dict[str, Any]] = []
        
        # 如果需要恢复，加载状态
        if resume_from:
            self._load_checkpoint(resume_from)
    
    def register_training_pipeline(self, pipeline: BasePipeline):
        """注册训练Pipeline"""
        self.training_pipeline = pipeline
    
    def register_inference_pipeline(self, pipeline: BasePipeline):
        """注册推理Pipeline"""
        self.inference_pipeline = pipeline
    
    def register_evaluation_pipeline(self, pipeline: BasePipeline):
        """注册评估Pipeline"""
        self.evaluation_pipeline = pipeline
    
    def setup_task_iterator(
        self, 
        dataset_sequence: List[List[str]],
        num_classes_per_dataset: Optional[Dict[str, int]] = None
    ):
        """
        设置任务迭代器
        
        Args:
            dataset_sequence: 数据集序列
            num_classes_per_dataset: 每个数据集的类别数量
        """
        self.task_iterator = TaskSequenceIterator(
            dataset_sequence, 
            num_classes_per_dataset
        )
    
    def run(
        self,
        initial_model_state: Optional[ModelState] = None,
        initial_stats_cache: Optional[StatsCache] = None
    ) -> Dict[str, Any]:
        """
        运行完整的Pipeline
        
        Args:
            initial_model_state: 初始模型状态
            initial_stats_cache: 初始统计量缓存
            
        Returns:
            包含所有任务结果的字典
        """
        if self.task_iterator is None:
            raise ValueError("Task iterator not set. Call setup_task_iterator() first.")
        
        # 初始化状态
        model_state = initial_model_state or ModelState()
        stats_cache = initial_stats_cache or StatsCache()
        
        # 遍历所有任务
        for task_context in self.task_iterator:
            # 如果恢复，跳过已完成的任务
            if task_context.task_id < self.current_task_id:
                print(f"Skipping Task {task_context.task_id} (already completed)")
                continue
            
            print(f"\n{'='*60}")
            print(f"Processing Task {task_context.task_id}/{task_context.total_tasks - 1}")
            print(f"Datasets: {task_context.datasets}")
            print(f"{'='*60}\n")
            
            # 1. Training Pipeline
            if self.training_pipeline and self.config.training.enabled:
                print("[Orchestrator] Running Training Pipeline...")
                train_results = self.training_pipeline.run(
                    task_context=task_context,
                    model_state=model_state,
                    stats_cache=stats_cache
                )
                model_state = train_results.get("model_state", model_state)
                print("[Orchestrator] Training completed.\n")
            
            # 2. Inference Pipeline
            if self.inference_pipeline:
                print("[Orchestrator] Running Inference Pipeline...")
                inference_results = self.inference_pipeline.run(
                    task_context=task_context,
                    model_state=model_state,
                    stats_cache=stats_cache
                )
                
                stats_cache = inference_results.get("stats_cache", stats_cache)
                print("[Orchestrator] Inference completed.\n")
            
            # 3. Evaluation Pipeline
            task_results = {}
            if self.evaluation_pipeline:
                print("[Orchestrator] Running Evaluation Pipeline...")
                eval_results = self.evaluation_pipeline.run(
                    task_context=task_context,
                    model_state=model_state,
                    stats_cache=stats_cache
                )
                task_results = eval_results.get("results", {})
                print("[Orchestrator] Evaluation completed.\n")
            
            # 保存任务结果
            task_result_entry = {
                "task_id": task_context.task_id,
                "datasets": task_context.datasets,
                "timestamp": datetime.now().isoformat(),
                "results": task_results,
            }
            self.all_results.append(task_result_entry)
            
            # 保存检查点
            self._save_checkpoint(
                task_id=task_context.task_id,
                model_state=model_state,
                stats_cache=stats_cache,
                results=task_results
            )
            
            # 保存结果摘要
            self._save_results_summary()
            
            # 更新当前任务ID
            self.current_task_id = task_context.task_id + 1
        
        print(f"\n{'='*60}")
        print("All tasks completed!")
        print(f"{'='*60}\n")
        
        return {
            "final_model_state": model_state,
            "final_stats_cache": stats_cache,
            "all_results": self.all_results,
        }
    
    def _save_checkpoint(
        self,
        task_id: int,
        model_state: ModelState,
        stats_cache: StatsCache,
        results: Dict[str, Any]
    ):
        """保存任务检查点"""
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        
        # 保存统计量缓存
        stats_path = os.path.join(checkpoint_dir, f"task{task_id}_stats_cache.pkl")
        stats_cache.save(stats_path)
        
        # 保存模型（可选，如果模型较大可以只保存最后几个任务）
        if model_state.model is not None:
            model_path = os.path.join(checkpoint_dir, f"task{task_id}_model.pth")
            torch.save(model_state.get_model_dict(), model_path)
        
        # 保存结果
        results_path = os.path.join(checkpoint_dir, f"task{task_id}_results.json")
        with open(results_path, 'w') as f:
            # 简单处理，可能需要自定义JSON编码
            json.dump(results, f, indent=2, default=str)
        
        print(f"[Orchestrator] Checkpoint saved for Task {task_id}")
    
    def _load_checkpoint(self, checkpoint_path: str):
        """从检查点恢复状态"""
        # TODO: 实现检查点加载逻辑
        pass
    
    def _save_results_summary(self):
        """保存结果摘要"""
        summary_path = os.path.join(self.output_dir, "results_summary.json")
        with open(summary_path, 'w') as f:
            json.dump({
                "config": self._config_to_dict(),
                "results": self.all_results,
                "timestamp": datetime.now().isoformat(),
            }, f, indent=2, default=str)
    
    def _config_to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        if hasattr(self.config, 'to_dict'):
            return self.config.to_dict()
        return {}
    
    def get_results_summary(self) -> Dict[str, Any]:
        """获取结果摘要"""
        return {
            "total_tasks": len(self.all_results),
            "completed_tasks": [r["task_id"] for r in self.all_results],
            "results": self.all_results,
        }


class SimplePipelineRunner:
    """
    简化版Pipeline运行器
    
    用于快速验证单个任务，不需要完整的编排器
    """
    
    def __init__(
        self,
        training_pipeline: Optional[BasePipeline] = None,
        inference_pipeline: Optional[BasePipeline] = None,
        evaluation_pipeline: Optional[BasePipeline] = None,
    ):
        self.training_pipeline = training_pipeline
        self.inference_pipeline = inference_pipeline
        self.evaluation_pipeline = evaluation_pipeline
    
    def run_task(
        self,
        task_context: TaskContext,
        model_state: Optional[ModelState] = None,
        stats_cache: Optional[StatsCache] = None
    ) -> Dict[str, Any]:
        """
        运行单个任务
        
        Returns:
            {
                "model_state": ModelState,
                "stats_cache": StatsCache,
                "results": Dict,
            }
        """
        model_state = model_state or ModelState()
        stats_cache = stats_cache or StatsCache()
        results = {}
        
        # Training
        if self.training_pipeline:
            train_results = self.training_pipeline.run(
                task_context, model_state, stats_cache
            )
            model_state = train_results.get("model_state", model_state)
        
        # Inference
        if self.inference_pipeline:
            inference_results = self.inference_pipeline.run(
                task_context, model_state, stats_cache
            )
            stats_cache = inference_results.get("stats_cache", stats_cache)
        
        # Evaluation
        if self.evaluation_pipeline:
            eval_results = self.evaluation_pipeline.run(
                task_context, model_state, stats_cache
            )
            results = eval_results.get("results", {})
        
        return {
            "model_state": model_state,
            "stats_cache": stats_cache,
            "results": results,
        }
