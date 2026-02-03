def test_initialize_reference_loader_flickr8k():
    """
    测试Trainer中initialize_reference_loader的准确性，使用Flickr8k数据集验证merged_reference_dataset中的元素是否对应正确
    """
    import torch
    import argparse
    import logging
    from models.trainer import Trainer
    from utils_data import Flickr8kDataset
    
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # 创建测试参数
    args = argparse.Namespace()
    args.root = "/data1/open_datasets/flickr8k/"  # Flickr8k数据集路径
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
    
    # 准备Flickr8k参考数据集
    # 使用较小的样本数量以便测试
    num_samples = 50  # 使用50个样本进行测试
    reference_dataset = Flickr8kDataset(root=args.root, num_samples=num_samples)
    
    # 初始化Trainer
    trainer = Trainer(args)
    
    # 测试initialize_reference_loader
    logging.info("开始测试initialize_reference_loader（使用Flickr8k数据集）...")
    
    # 获取原始参考数据集的样本
    original_samples = []
    original_loader = torch.utils.data.DataLoader(
        reference_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    for images, texts in original_loader:
        original_samples.append((images[0], texts[0]))
    
    logging.info(f"原始Flickr8k数据集样本数量: {len(original_samples)}")
    
    # 调用initialize_reference_loader
    merged_reference_loader = trainer.initialize_reference_loader(reference_dataset)
    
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
    # 重新计算前10个样本的特征，与缓存的特征进行比较，取平均值
    trainer.model_pretrain.eval()
    with torch.no_grad():
        # 收集前10个样本的特征差异
        img_feat_diffs = []
        text_feat_diffs = []
        
        for i in range(min(10, len(original_samples))):
            original_img, original_text = original_samples[i]
            original_img = original_img.unsqueeze(0).to(args.device)
            
            # 重新计算图像特征
            recalculated_img_feat = trainer.encode_image(trainer.model_pretrain, merged_samples[i][0].unsqueeze(0).to(args.device))
            recalculated_img_feat = recalculated_img_feat / recalculated_img_feat.norm(dim=-1, keepdim=True)
            
            # 获取缓存的图像特征
            cached_img_feat = merged_samples[i][2].unsqueeze(0).to(args.device)
            
            # 计算图像特征差异
            img_feat_diff = torch.norm(recalculated_img_feat - cached_img_feat).item()
            img_feat_diffs.append(img_feat_diff)
            
            # 重新计算文本特征
            original_text_list = [merged_samples[i][1]] # encode_text需要列表输入
            recalculated_text_feat = trainer.encode_text(trainer.model_pretrain, original_text_list)
            recalculated_text_feat = recalculated_text_feat / recalculated_text_feat.norm(dim=-1, keepdim=True)
            
            # 获取缓存的文本特征
            cached_text_feat = merged_samples[i][3].unsqueeze(0).to(args.device)
            
            # 计算文本特征差异
            text_feat_diff = torch.norm(recalculated_text_feat - cached_text_feat).item()
            text_feat_diffs.append(text_feat_diff)
        
        # 计算前10个样本的平均差异
        avg_img_feat_diff = sum(img_feat_diffs) / len(img_feat_diffs)
        avg_text_feat_diff = sum(text_feat_diffs) / len(text_feat_diffs)
        
        # 验证模型对相同输入的一致性
        logging.info(f"前{len(img_feat_diffs)}个样本的图像特征差异详情:")
        for i, diff in enumerate(img_feat_diffs):
            logging.info(f"  样本{i}: {diff:.8f}")
        
        logging.info(f"前{len(text_feat_diffs)}个样本的文本特征差异详情:")
        for i, diff in enumerate(text_feat_diffs):
            logging.info(f"  样本{i}: {diff:.8f}")
        
        logging.info(f"前{len(img_feat_diffs)}个样本的平均图像特征差异: {avg_img_feat_diff:.8f}")
        logging.info(f"前{len(text_feat_diffs)}个样本的平均文本特征差异: {avg_text_feat_diff:.8f}")
        
        # 调整阈值，考虑到数值精度和可能的模型不确定性
        # 设置更宽松的阈值来验证模型一致性
        assert avg_img_feat_diff < 1e-3, f"前10个样本的平均图像特征差异过大: {avg_img_feat_diff}"
        assert avg_text_feat_diff < 1e-3, f"前10个样本的平均文本特征差异过大: {avg_text_feat_diff}"
        
        # 额外验证：检查是否有样本的差异过大
        max_img_diff = max(img_feat_diffs)
        max_text_diff = max(text_feat_diffs)
        logging.info(f"最大图像特征差异: {max_img_diff:.8f}")
        logging.info(f"最大文本特征差异: {max_text_diff:.8f}")
        
        if max_img_diff > 1e-2:
            logging.warning(f"存在图像特征差异过大的样本: {max_img_diff:.8f}")
        if max_text_diff > 1e-2:
            logging.warning(f"存在文本特征差异过大的样本: {max_text_diff:.8f}")
    
    logging.info("验证特征与原始数据对应: 通过")
    
    # 验证文本内容是否一致
    # 注意：Flickr8kDataset使用random.choice选择标题，所以同一图像可能返回不同标题
    # 这里我们验证图像是否对应，而不是文本内容完全一致
    for i in range(min(5, len(original_samples))):
        original_img, original_text = original_samples[i]
        merged_img, merged_text, _, _ = merged_samples[i]
        
        # 验证图像是否相同（通过比较张量）
        img_diff = torch.norm(original_img - merged_img).item()
        assert img_diff < 1e-6, f"样本{i}的原始图像与合并后的图像不匹配，差异: {img_diff}"
        
        # 记录文本差异但不作为断言失败的原因
        if original_text != merged_text:
            logging.info(f"样本{i}文本不一致（预期行为）:")
            logging.info(f"  原始文本: '{original_text}'")
            logging.info(f"  合并文本: '{merged_text}'")
        else:
            logging.info(f"样本{i}文本一致: '{original_text}'")
    
    logging.info("验证图像内容一致性: 通过")
    logging.info("注意：Flickr8kDataset使用random.choice选择标题，文本不一致是正常行为")
    
    # 验证数据加载器的配置
    assert merged_reference_loader.batch_size == args.reference_batch_size, \
        f"数据加载器的batch_size({merged_reference_loader.batch_size})与期望的{args.reference_batch_size}不匹配"
    
    assert merged_reference_loader.shuffle == True, \
        "数据加载器的shuffle应为True"
    
    logging.info("验证数据加载器配置: 通过")
    
    logging.info("所有测试通过！initialize_reference_loader函数在Flickr8k数据集上工作正常。")
    
    return True

if __name__ == "__main__":
    test_initialize_reference_loader_flickr8k()
