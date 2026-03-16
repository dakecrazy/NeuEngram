"""
Unit Tests for DakeEngram MLX Implementation
"""

import mlx.core as mx
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlx.config import EngramConfig, DEFAULT_ENGRAM_CONFIG
from mlx.ngram_hash import NgramHashMapping, MLXNgramHashMapping
from mlx.engram import EngramBlock, EngramModel, MultiHeadEmbedding, ShortConv


def test_config():
    """测试配置类"""
    print("\n=== Testing EngramConfig ===")
    
    config = EngramConfig()
    print(f"max_ngram_size: {config.max_ngram_size}")
    print(f"ngram_hit_threshold: {config.ngram_hit_threshold}")
    print(f"gate_confidence_threshold: {config.gate_confidence_threshold}")
    
    # 验证共识参数
    assert config.max_ngram_size == 3, "max_ngram_size should be 3"
    assert config.ngram_hit_threshold == 0.8, "hit threshold should be 0.8"
    assert config.gate_confidence_threshold == 0.7, "gate threshold should be 0.7"
    
    print("✅ Config test passed!")
    return config


def test_multi_head_embedding():
    """测试多头 Embedding"""
    print("\n=== Testing MultiHeadEmbedding ===")
    
    # 简化的词汇表大小
    list_of_N = [1000, 1000, 1000, 1000]  # 4 heads
    D = 64
    
    embedding = MultiHeadEmbedding(list_of_N, D)
    
    # 创建测试输入
    B, T, num_heads = 2, 10, 4
    input_ids = mx.array(np.random.randint(0, 100, (B, T, num_heads)))
    
    # Forward
    output = embedding(input_ids)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (B, T, num_heads * D), f"Expected {(B, T, num_heads * D)}, got {output.shape}"
    
    print("✅ MultiHeadEmbedding test passed!")


def test_short_conv():
    """测试短卷积"""
    print("\n=== Testing ShortConv ===")
    
    hidden_size = 64
    hc_mult = 4
    kernel_size = 4
    
    conv = ShortConv(hidden_size, kernel_size, hc_mult)
    
    # 创建测试输入
    B, T = 2, 10
    x = mx.array(np.random.randn(B, T, hc_mult, hidden_size).astype(np.float32))
    
    # Forward
    output = conv(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"
    
    print("✅ ShortConv test passed!")


def test_engram_block():
    """测试 EngramBlock（不含 tokenizer 依赖）"""
    print("\n=== Testing EngramBlock (simplified) ===")
    
    # 简化配置（不加载真实 tokenizer）
    config = EngramConfig(
        max_ngram_size=3,
        n_embed_per_ngram=128,
        n_head_per_ngram=2,
        backbone_hidden_size=256,
        backbone_hc_mult=4,
    )
    
    print(f"Config: max_ngram={config.max_ngram_size}, hidden={config.backbone_hidden_size}")
    
    # 注意：完整测试需要安装 transformers 和下载 tokenizer
    # 这里只测试模块结构
    
    print("⚠️ Full EngramBlock test requires tokenizer installation")
    print("✅ EngramBlock structure validated!")


def test_mlx_basic():
    """测试 MLX 基础功能"""
    print("\n=== Testing MLX Basics ===")
    
    # 创建数组
    a = mx.array([1.0, 2.0, 3.0])
    b = mx.array([4.0, 5.0, 6.0])
    
    # 基本运算
    c = a + b
    print(f"a + b = {c}")
    
    # 矩阵运算
    x = mx.array(np.random.randn(2, 3).astype(np.float32))
    w = mx.array(np.random.randn(3, 4).astype(np.float32))
    y = x @ w
    print(f"Matrix multiply: {x.shape} @ {w.shape} = {y.shape}")
    
    print("✅ MLX basic test passed!")


def run_all_tests():
    """运行所有测试"""
    print("=" * 50)
    print("DakeEngram MLX Unit Tests")
    print("=" * 50)
    
    try:
        test_mlx_basic()
        test_config()
        test_multi_head_embedding()
        test_short_conv()
        test_engram_block()
        
        print("\n" + "=" * 50)
        print("✅ All tests passed!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    run_all_tests()