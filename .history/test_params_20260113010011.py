import sys
sys.path.insert(0, '.')

from run_ood_with_finetuning_example import parse_args

args = parse_args([])  # 使用空列表模拟无命令行参数

print("=== 默认参数 ===")
print(f"data_root: {args.data_root}")
print(f"id_datasets: {args.id_datasets}")
print(f"ood_datasets: {args.ood_datasets}")
print(f"num_shots: {args.num_shots}")
print(f"batch_size: {args.batch_size}")
print(f"max_test_samples: {args.max_test_samples}")
print(f"enable_finetuning: {args.enable_finetuning}")
print(f"finetune_lora_rank: {args.finetune_lora_rank}")
print(f"finetune_lr: {args.finetune_lr}")
print(f"finetune_weight_decay: {args.finetune_weight_decay}")
print(f"finetune_iterations: {args.finetune_iterations}")
print(f"classifier_types: {args.classifier_types}")
print(f"lda_reg_alpha: {args.lda_reg_alpha}")
print(f"qda_reg_alpha1: {args.qda_reg_alpha1}")
print(f"qda_reg_alpha2: {args.qda_reg_alpha2}")
print(f"qda_reg_alpha3: {args.qda_reg_alpha3}")
print(f"lowrank_qda_rank: {args.lowrank_qda_rank}")
