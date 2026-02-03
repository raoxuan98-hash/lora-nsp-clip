"""
测试温度系数功能的简单脚本
"""
import torch
import numpy as np
import torch.nn.functional as F
from classifier.gaussian_classifier import LowRankGaussianDA
from classifier.gaussian_statistics import GaussianStatistics

def test_align_softmax_probs():
    """测试align_softmax_probs函数"""
    print("=== 测试 align_softmax_probs 函数 ===")
    
    # 创建测试数据
    num_samples = 100
    num_classes = 10
    
    # 创建两个不同的概率分布
    probs_src = F.softmax(torch.randn(num_samples, num_classes), dim=1)
    probs_ref = F.softmax(torch.randn(num_samples, num_classes) * 2, dim=1)  # 更尖锐
    
    # 导入align_softmax_probs函数
    from demo_classifier_integration import align_softmax_probs
    
    # 测试对齐
    alpha, adjusted_probs = align_softmax_probs(probs_src, probs_ref, target="max_prob")
    
    print(f"推断的 alpha: {alpha:.4f}")
    print(f"源分布最大概率均值: {probs_src.max(dim=1).values.mean():.4f}")
    print(f"参考分布最大概率均值: {probs_ref.max(dim=1).values.mean():.4f}")
    print(f"调整后最大概率均值: {adjusted_probs.max(dim=1).values.mean():.4f}")
    
    # 验证温度系数计算
    temperature = 1.0 / alpha
    print(f"推断的温度系数: {temperature:.4f}")
    
    print("✓ align_softmax_probs 函数测试通过\n")

def test_qda_temperature():
    """测试QDA分类器的温度系数支持"""
    print("=== 测试 QDA 分类器温度系数支持 ===")
    
    # 创建模拟的统计数据
    num_classes = 5
    feature_dim = 64
    stats_dict = {}
    
    np.random.seed(42)
    torch.manual_seed(42)
    
    for c in range(num_classes):
        n_samples = 50
        mean = np.random.randn(feature_dim)
        cov = np.random.randn(feature_dim, feature_dim)
        cov = cov @ cov.T + np.eye(feature_dim) * 0.1  # 确保正定
        
        mean_tensor = torch.from_numpy(mean).float()
        cov_tensor = torch.from_numpy(cov).float()
        
        stats_dict[c] = GaussianStatistics(mean_tensor, cov_tensor)
    
    # 测试不同的温度值
    temperatures = [0.5, 1.0, 2.0, 5.0]
    
    for temp in temperatures:
        classifier = LowRankGaussianDA(
            stats_dict=stats_dict,
            rank=32,
            temperature=temp,
            device='cpu'
        )
        
        # 创建测试特征
        test_features = torch.randn(10, feature_dim)
        
        # 预测概率
        probs = classifier.predict_proba(test_features)
        
        # 验证概率和为1
        prob_sums = probs.sum(dim=1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5), \
            f"概率和不等于1: {prob_sums}"
        
        print(f"温度={temp:.1f}: 概率和={prob_sums[0]:.6f}, 最大概率={probs.max(dim=1).values[0]:.4f}")
    
    print("✓ QDA 分类器温度系数支持测试通过\n")

def test_temperature_override():
    """测试温度系数覆盖功能"""
    print("=== 测试温度系数覆盖功能 ===")
    
    # 创建模拟的统计数据
    num_classes = 3
    feature_dim = 32
    stats_dict = {}
    
    np.random.seed(42)
    torch.manual_seed(42)
    
    for c in range(num_classes):
        n_samples = 30
        mean = np.random.randn(feature_dim)
        cov = np.random.randn(feature_dim, feature_dim)
        cov = cov @ cov.T + np.eye(feature_dim) * 0.1
        
        mean_tensor = torch.from_numpy(mean).float()
        cov_tensor = torch.from_numpy(cov).float()
        
        stats_dict[c] = GaussianStatistics(mean_tensor, cov_tensor)
    
    # 创建分类器（初始温度=1.0）
    classifier = LowRankGaussianDA(
        stats_dict=stats_dict,
        rank=16,
        temperature=1.0,
        device='cpu'
    )
    
    # 创建测试特征
    test_features = torch.randn(5, feature_dim)
    
    # 使用默认温度预测
    probs_default = classifier.predict_proba(test_features)
    
    # 使用覆盖温度预测
    probs_temp2 = classifier.predict_proba(test_features, temperature=2.0)
    probs_temp05 = classifier.predict_proba(test_features, temperature=0.5)
    
    # 验证温度系数影响
    default_max = probs_default.max(dim=1).values.mean().item()
    temp2_max = probs_temp2.max(dim=1).values.mean().item()
    temp05_max = probs_temp05.max(dim=1).values.mean().item()
    
    print(f"默认温度(1.0)最大概率均值: {default_max:.4f}")
    print(f"温度(2.0)最大概率均值: {temp2_max:.4f}")
    print(f"温度(0.5)最大概率均值: {temp05_max:.4f}")
    
    # 温度越大，概率分布越平滑，最大概率越小
    assert temp2_max < default_max, "温度2.0应该使概率分布更平滑"
    assert temp05_max > default_max, "温度0.5应该使概率分布更尖锐"
    
    print("✓ 温度系数覆盖功能测试通过\n")

if __name__ == "__main__":
    print("\n开始测试温度系数功能...\n")
    
    test_align_softmax_probs()
    test_qda_temperature()
    test_temperature_override()
    
    print("\n所有测试通过！✓\n")
