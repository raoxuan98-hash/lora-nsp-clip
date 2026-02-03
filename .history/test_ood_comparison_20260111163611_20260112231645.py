# -*- coding: utf-8 -*-
"""
测试 OOD 检测器系统性比较框架
基于 classifier 文件夹中的 LDA 和 lowrank_DA 分类器，构建多种 OOD 分类器并进行性能比较
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from demo_ood import (
    MahalanobisOODDetector, 
    LDA_OODDetector, 
    ClassifierBasedOODDetector,
    ID_DATASETS, 
    OOD_DATASETS,
    Args,
    get_clip_model,
    train_joint_model
)
from ood_comparison_framework_20260111163453 import OODDetectionBenchmark

def main():
    print("="*80)
    print("OOD 检测器系统性比较测试")
    print("="*80)
    
    # 1. 初始化配置和模型
    print("\n1. 初始化配置和模型...")
    args = Args()
    
    # 初始化 CLIP 模型 (LoRA模式)
    model, processor = get_clip_model(args, train_mode='lora')
    model.to(args.device)
    
    # 初始化预训练模型 (Frozen, 用于蒸馏)
    model_pretrain, _ = get_clip_model(args, train_mode="frozen")
    model_pretrain.to(args.device)
    
    print(f"模型加载完成，设备: {args.device}")
    
    # 2. 联合微调模型（可选，如果已经训练过可以跳过）
    print("\n2. 执行联合微调...")
    try:
        # 这里为了演示，我们假设模型已经训练过
        # 在实际使用中，可以取消注释下面的代码进行训练
        # model = train_joint_model(model, model_pretrain, ID_DATASETS, args, processor, None)
        print("使用预训练模型（跳过联合微调）")
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        print("继续使用未微调的模型")
    
    # 3. 创建 OOD 检测器基准测试框架
    print("\n3. 创建 OOD 检测器基准测试框架...")
    benchmark = OODDetectionBenchmark(model, args, ID_DATASETS, OOD_DATASETS)
    
    # 4. 注册各种 OOD 检测器
    print("\n4. 注册 OOD 检测器...")
    
    # 4.1 Mahalanobis 距离检测器
    maha_detector = MahalanobisOODDetector(model)
    benchmark.register_detector("Mahalanobis", maha_detector)
    print("  - 注册 Mahalanobis 距离检测器")
    
    # 4.2 LDA 概率检测器 (sklearn)
    lda_detector = LDA_OODDetector(model)
    benchmark.register_detector("LDA (sklearn)", lda_detector)
    print("  - 注册 LDA 概率检测器 (sklearn)")
    
    # 4.3 基于 classifier 模块的 LDA 检测器
    lda_classifier_detector = ClassifierBasedOODDetector(
        model, 
        classifier_type="lda",
        reg_alpha=0.3
    )
    benchmark.register_detector("LDA (classifier)", lda_classifier_detector)
    print("  - 注册 LDA 检测器 (classifier 模块)")
    
    # 4.4 基于 classifier 模块的 LowRank QDA 检测器
    lowrank_qda_detector = ClassifierBasedOODDetector(
        model,
        classifier_type="lowrank_qda",
        qda_reg_alpha1=0.2,
        qda_reg_alpha2=0.2,
        qda_reg_alpha3=0.2,
        rank=64
    )
    benchmark.register_detector("LowRank QDA", lowrank_qda_detector)
    print("  - 注册 LowRank QDA 检测器")
    
    # 4.5 基于 classifier 模块的 Regularized QDA 检测器
    qda_detector = ClassifierBasedOODDetector(
        model,
        classifier_type="qda",
        qda_reg_alpha1=0.2,
        qda_reg_alpha2=0.2,
        qda_reg_alpha3=0.2
    )
    benchmark.register_detector("Regularized QDA", qda_detector)
    print("  - 注册 Regularized QDA 检测器")
    
    # 5. 训练所有检测器
    print("\n5. 训练所有 OOD 检测器...")
    benchmark.fit_all_detectors()
    
    # 6. 评估所有检测器
    print("\n6. 评估所有 OOD 检测器...")
    benchmark.evaluate_all_detectors()
    
    # 7. 可视化结果
    print("\n7. 可视化比较结果...")
    try:
        benchmark.visualize_results(save_path="ood_comparison_results.png")
        print("可视化结果已保存到: ood_comparison_results.png")
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")
        print("尝试显示结果...")
        benchmark.visualize_results()
    
    # 8. 打印详细报告
    print("\n8. 生成详细性能报告...")
    benchmark.print_detailed_report()
    
    # 9. 保存结果到 CSV 文件
    print("\n9. 保存结果到 CSV 文件...")
    try:
        df = benchmark.get_results_dataframe()
        df.to_csv("ood_detection_results.csv", index=False)
        print("结果已保存到: ood_detection_results.csv")
        
        # 显示数据框的前几行
        print("\n结果数据框预览:")
        print(df.head())
    except Exception as e:
        print(f"保存结果时出现错误: {e}")
    
    print("\n" + "="*80)
    print("测试完成!")
    print("="*80)
    
    # 10. 分析不同检测器的优缺点
    print("\n10. 检测器性能分析:")
    print("-" * 60)
    
    detectors_summary = []
    for name in benchmark.detectors:
        if "global_auroc" in benchmark.results[name]:
            detectors_summary.append({
                "Detector": name,
                "Global AUROC": benchmark.results[name]["global_auroc"] * 100,
                "Avg FPR@95TPR": benchmark.results[name]["avg_fpr_at_95_tpr"] * 100,
                "Avg Detection Error": benchmark.results[name]["avg_detection_error"] * 100
            })
    
    if detectors_summary:
        # 按 AUROC 排序
        detectors_summary.sort(key=lambda x: x["Global AUROC"], reverse=True)
        
        print(f"{'Rank':<5} | {'Detector':<20} | {'Global AUROC':<12} | {'Avg FPR@95TPR':<15} | {'Avg Detection Error':<20}")
        print("-" * 80)
        
        for i, detector in enumerate(detectors_summary):
            print(f"{i+1:<5} | {detector['Detector']:<20} | {detector['Global AUROC']:>11.2f}% | {detector['Avg FPR@95TPR']:>14.2f}% | {detector['Avg Detection Error']:>19.2f}%")
        
        # 分析最佳检测器
        best_detector = detectors_summary[0]
        print(f"\n最佳检测器: {best_detector['Detector']}")
        print(f"  - Global AUROC: {best_detector['Global AUROC']:.2f}%")
        print(f"  - Avg FPR@95TPR: {best_detector['Avg FPR@95TPR']:.2f}%")
        print(f"  - Avg Detection Error: {best_detector['Avg Detection Error']:.2f}%")
        
        # 分析不同检测器类型的表现
        print("\n检测器类型分析:")
        detector_types = {}
        for detector in detectors_summary:
            name = detector['Detector']
            if "Mahalanobis" in name:
                detector_types.setdefault("距离-based", []).append(detector)
            elif "LDA" in name:
                detector_types.setdefault("LDA-based", []).append(detector)
            elif "QDA" in name:
                detector_types.setdefault("QDA-based", []).append(detector)
        
        for dtype, detectors in detector_types.items():
            avg_auroc = np.mean([d["Global AUROC"] for d in detectors])
            avg_fpr = np.mean([d["Avg FPR@95TPR"] for d in detectors])
            avg_error = np.mean([d["Avg Detection Error"] for d in detectors])
            print(f"  {dtype:<15}: AUROC={avg_auroc:.2f}%, FPR@95TPR={avg_fpr:.2f}%, Detection Error={avg_error:.2f}%")

if __name__ == "__main__":
    main()