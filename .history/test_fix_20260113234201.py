#!/usr/bin/env python3
"""
测试修复后的代码
只测试一个数据集，快速验证修复是否成功
"""
import sys
sys.path.append('.')
from demo_classifier_integration import (
    fix_random_seed, Args, get_clip_model, extract_and_cache_features,
    extract_all_id_features_and_labels, LowRankQDAClassifier, ZeroShotClassifier,
    plot_probability_distributions, evaluate_classifier, evaluate_ensemble_alpha
)
