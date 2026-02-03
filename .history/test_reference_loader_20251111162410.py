def test_initialize_reference_loader():
    """
    测试Trainer中initialize_reference_loader的准确性，验证merged_reference_dataset中的元素是否对应正确
    """
    import torch
    import argparse
    import logging
    from models.trainer import Trainer
    from utils_data import get_transforms, get_xtail_trainloader
    from scenario_datasets.build_functions import build_cur_task_data_loader
    
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # 创建测试参数
    args = argparse.Namespace()
    args.dataset_sequence = ["aircraft"]
    args.root = "/home/raoxuan/projects/data/X-TAIL/"
    args.num_shots = 16
    args.batch_size = 32
    args.reference_batch_size = 16
    args.num_workers = 4
    args.iterations = 200
    args.lr = 0.0005
    args.weight_decay = 5e-4
    args.lora_rank = 4
    args.lora_type = "lora_sgp"
    args.nsp_eps = 0.1
    args.nsp_weight = 1.0
    args.weight_temp = 0.1
    args.weight_kind = "linear"
    args.weight_p = 2.0
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.fd_weight = 1.0
    args.cd_weight = 1.0
    
    # 获取数据变换
    transform_train, transform_test = get_transforms(args.dataset_sequence[0])
    
    # 准备参考数据集
    reference_dataset_name = args.dataset_sequence[0]
    from scenario_datasets.build_functions import dataset_list
    reference_dataset = dataset_list[reference_dataset_name](args.root, args.num_shots)
    reference_train_set = reference_dataset.train_x
    
    # 创建数据包装器
    from scenario_datasets.utils import DatasetWrapper
    reference_dataset_wrapper = DatasetWrapper(reference_train_set, transform=transform_test)
    
    # 初始化Trainer
    trainer = Trainer(args)
    
    # 测试initialize_reference_loader
    logging.info("开始测试initialize_reference_loader...")
    
    # 获取原始参考数据集的样本
    original_samples = []
    original_loader = torch.utils.data.DataLoader(
        reference_dataset_wrapper,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    for images, labels in original_loader:
        original_samples.append((images[0], labels[0]))
    
    logging.info(f"原始参考数据集样本数量: {len(original_samples)}")
    
    # 调用initialize_reference_loader
    merged_reference_loader = trainer.initialize_reference_loader(reference_dataset_wrapper)
    
    # 验证merged_reference_loader的长度
    assert len(merged_reference_loader.dataset) == len(original_samples), \
        f"合并后的数据集长度({len(merged_reference_loader.dataset)})与原始数据集长度({len(original_samples)})不匹配"
    
    logging.info("验证merged_reference_loader的长度: 通过")
    
    # 验证merged_reference_dataset中的元素对应关系
    merged_samples = []
    for batch in merged_reference_loader:
        ref_images, ref_texts, cached_img_feats, cached_text_feats = batch
        for i in range(len(ref_images)):
            merged_samples.append((ref_images[i], ref_texts[i], cached_img_feats[i], cached_text_feats[i]))
    
    # 验证样本数量
    assert len(merged_samples) == len(original_samples), \
        f"合并后的样本数量({len(merged_samples)})与原始样本数量({len(original_samples)})不匹配"
    
    logging.info("验证样本数量: 通过")
    
    # 验证图像特征维度
    img_feat_dim = merged_samples[0][2].shape[0]
    text_feat_dim = merged_samples[0][3].shape[0]
    
    assert img_feat_dim == 512, f"图像特征维度({img_feat_dim})不等于期望的512"
    assert text_feat_dim == 512, f"文本特征维度({text_feat_dim})不等于期望的512"
    
    logging.info("验证特征维度: 通过")
    
    # 验证特征是否已归一化
    for i, (img, text, img_feat, text_feat) in enumerate(merged_samples[:5]):  # 只检查前5个样本
        img_norm = torch.norm(img_feat).item()
        text_norm = torch.norm(text_feat).item()
        
        assert abs(img_norm - 1.0) < 1e-5, f"样本{i}的图像特征未正确归一化，范数为{img_norm}"
        assert abs(text_norm - 1.0) < 1e-5, f"样本{i}的文本特征未正确归一化，范数为{text_norm}"
    
    logging.info("验证特征归一化: 通过")
    
    # 验证特征是否与原始数据对应
    # 重新计算前几个样本的特征，与缓存的特征进行比较
    trainer.model_pretrain.eval()
    with torch.no_grad():
        for i in range(min(5, len(original_samples))):
            original_img, original_label = original_samples[i]
            original_img = original_img.unsqueeze(0).to(args.device)
            
            # 重新计算图像特征
            recalculated_img_feat = trainer.encode_image(trainer.model_pretrain, original_img)
            recalculated_img_feat = recalculated_img_feat / recalculated_img_feat.norm(dim=-1, keepdim=True)
            
            # 获取缓存的图像特征
            cached_img_feat = merged_samples[i][2].unsqueeze(0).to(args.device)
            
            # 比较特征
            feat_diff = torch.norm(recalculated_img_feat - cached_img_feat).item()
            assert feat_diff < 1e-5, f"样本{i}的缓存图像特征与重新计算的特征差异过大: {feat_diff}"
    
    logging.info("验证特征与原始数据对应: 通过")
    
    # 验证数据加载器的配置
    assert merged_reference_loader.batch_size == args.reference_batch_size, \
        f"数据加载器的batch_size({merged_reference_loader.batch_size})与期望的{args.reference_batch_size}不匹配"
    
    assert merged_reference_loader.shuffle == True, \
        "数据加载器的shuffle应为True"
    
    logging.info("验证数据加载器配置: 通过")
    
    logging.info("所有测试通过！initialize_reference_loader函数工作正常。")
    
    return True

if __name__ == "__main__":
    test_initialize_reference_loader()
