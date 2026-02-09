# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is **LADA** - a CLIP-based continual learning framework for visual recognition with Out-of-Distribution (OOD) detection. It implements a modular Pipeline architecture for training and evaluating CLIP models on incremental visual tasks.

Key technologies:
- PyTorch for deep learning
- CLIP (Contrastive Language-Image Pre-training)
- LoRA (Low-Rank Adaptation) for efficient fine-tuning
- Knowledge distillation for continual learning
- Gaussian classifiers with LR-RGDA (Low-Rank Ridge Gaussian Discriminant Analysis)

## Project Structure

```
LADA/
├── configs/              # Configuration management (YAML-based)
│   ├── config.py        # Configuration dataclasses
│   ├── schema.py        # Pydantic validation schemas
│   └── example.yaml     # Example configuration
├── pipelines/           # Core Pipeline architecture
│   ├── base_pipeline.py # Base classes (TaskContext, ModelState, StatsCache)
│   ├── orchestrator.py  # Pipeline orchestration
│   ├── training_pipeline.py
│   ├── inference_pipeline.py
│   └── evaluation_pipeline.py
├── data/                # Data loading and transforms
├── classifiers/         # Classifier implementations (Gaussian, NCM, etc.)
├── scenario_datasets/   # Dataset implementations
├── models_lada/        # LoRA and PEFT modules
├── clip/              # CLIP model implementation
├── experiments/        # Experiment scripts
└── utils/             # Utilities
```

## Common Commands

### Running Experiments

Mode 1 (Single-task joint training - all ID datasets as one task):
```bash
python experiments/run_experiment.py \
    --mode mode1 \
    --id_datasets caltech101 flowers oxford_pets stanford_cars food101 \
    --ood_datasets dtd eurosat mnist sun397 \
    --num_iterations 800 \
    --batch_size 32 \
    --lora_rank 4 \
    --output_dir ./outputs/mode1
```

Mode 2 (Multi-task incremental learning - each dataset as separate task):
```bash
python experiments/run_experiment.py \
    --mode mode2 \
    --id_datasets aircraft caltech101 dtd eurosat flowers \
    --ood_datasets mnist sun397 \
    --num_iterations 800 \
    --batch_size 32 \
    --lora_rank 4 \
    --output_dir ./outputs/mode2
```

Using a YAML configuration file:
```bash
python experiments/run_experiment.py --mode mode2 --config configs/example.yaml
```

### Running Tests

Full pipeline test:
```bash
python experiments/test_complete_pipeline.py
```

Training pipeline test:
```bash
python experiments/test_training_pipeline.py
```

Mode 1 quick test:
```bash
python experiments/run_mode1.py
```

### Configuration Management

Create and save a configuration:
```python
from configs import ExperimentConfig

config = ExperimentConfig(
    name="my_experiment",
    output_dir="./outputs",
    dataset_sequence=[["caltech101"], ["flowers"]],
    id_datasets=["caltech101", "flowers"],
    ood_datasets=["dtd"],
)
config.save_yaml("my_config.yaml")
```

Load a configuration:
```python
config = ExperimentConfig.from_yaml("my_config.yaml")
```

## Architecture Overview

### Two Learning Modes

The system supports two continual learning modes controlled by `dataset_sequence`:

1. **Mode 1 (Joint Training)**: `dataset_sequence = [["a", "b", "c"]]`
   - All ID datasets trained together as a single task
   - Suitable for multi-dataset joint training

2. **Mode 2 (Incremental Learning)**: `dataset_sequence = [["a"], ["b"], ["c"]]`
   - Each dataset trained as a separate task sequentially
   - Supports continual learning with forgetting mitigation

### Pipeline Architecture

The system uses a modular Pipeline architecture orchestrated by `PipelineOrchestrator`:

```
PipelineOrchestrator.run()
├── for task_context in TaskSequenceIterator:
│   ├── TrainingPipeline.run()      # Train on current task
│   │   ├── Initialize CLIP with LoRA
│   │   ├── Train with distillation
│   │   └── Return ModelState
│   ├── InferencePipeline.run()    # Build classifiers
│   │   ├── Extract statistics per class
│   │   ├── Build Gaussian classifiers
│   │   ├── Build OOD detector
│   │   └── Return classifier components
│   ├── EvaluationPipeline.run()   # Evaluate
│   │   ├── ID evaluation
│   │   ├── OOD evaluation
│   │   └── Continual learning metrics
│   └── Save Checkpoint
└── Aggregate Results
```

### Key Components

1. **TaskContext**: Contains information about the current task (task_id, datasets, etc.)
2. **ModelState**: Encapsulates the model, optimizers, and training state
3. **StatsCache**: Accumulates class statistics (mean, covariance) across tasks for building classifiers
4. **PipelineOrchestrator**: Manages the execution of pipelines across tasks

### Classifier Types

The system supports multiple classifier implementations in `classifiers/`:

- **GaussianClassifier**: Gaussian discriminant analysis with LR-RGDA
- **NCMClassifier**: Nearest Class Mean classifier
- **ZeroShotClassifier**: CLIP zero-shot classifier
- **EnsembleClassifier**: Combines zero-shot and LR-RGDA predictions

### Key Configuration Options

- `dataset_sequence`: Controls learning mode (joint vs incremental)
- `num_iterations`: Training iterations per task
- `lora_rank`: LoRA adaptation rank
- `enable_distillation`: Whether to use knowledge distillation
- `ensemble_alpha`: Balance between zero-shot and LR-RGDA (0=zero-shot, 1=LR-RGDA)

## Development Notes

- The `pipelines/` directory contains the core execution logic
- Use `SimpleTrainingPipeline` or `SimpleInferencePipeline` for quick testing without actual training
- The system automatically handles checkpointing and result aggregation
- Configuration is YAML-based with Pydantic validation
