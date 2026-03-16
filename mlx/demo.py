#!/usr/bin/env python3
"""
DakeEngram MLX Demo

演示如何使用 Engram 模块
"""

import mlx.core as mx
import numpy as np

# 导入 DakeEngram 模块
from mlx import (
    EngramConfig,
    EngramModel,
    create_engram_model,
)


def demo_basic():
    """基础演示：创建 Engram 模型"""
    print("=" * 50)
    print("DakeEngram MLX Demo")
    print("=" * 50)
    
    # 创建配置
    config = EngramConfig(
        max_ngram_size=3,
        n_embed_per_ngram=128,
        n_head_per_ngram=2,
        backbone_hidden_size=256,  # 简化演示
        backbone_hc_mult=2,
        layer_ids=[1],  # 只在第1层插入
    )
    
    print(f"\n✅ 配置创建成功:")
    print(f"   max_ngram_size: {config.max_ngram_size}")
    print(f"   ngram_hit_threshold: {config.ngram_hit_threshold}")
    print(f"   gate_confidence_threshold: {config.gate_confidence_threshold}")
    
    # 创建模型
    print(f"\n🔨 创建 EngramModel...")
    model = EngramModel(config)
    
    print(f"✅ 模型创建成功!")
    print(f"   EngramBlocks: {list(model.engram_blocks.keys())}")
    
    return config, model


def demo_forward(config, model):
    """演示 Forward Pass"""
    print("\n" + "=" * 50)
    print("Forward Pass Demo")
    print("=" * 50)
    
    # 创建随机输入（模拟）
    B, T = 2, 16  # Batch size, Sequence length
    
    # 注意：真实场景需要加载 tokenizer
    # 这里用随机 ID 模拟
    print(f"\n⚠️ 注意：完整测试需要 transformers 库和 tokenizer")
    print(f"   这里仅演示模型结构")
    
    # 模拟 hidden states
    hidden_states = mx.array(
        np.random.randn(B, T, config.backbone_hc_mult, config.backbone_hidden_size).astype(np.float32)
    )
    
    print(f"\n📊 输入形状:")
    print(f"   hidden_states: {hidden_states.shape}")
    print(f"   (Batch, Seq, hc_mult, Hidden)")
    
    print(f"\n💡 Engram 模块结构:")
    print(f"   - NgramHashMapping: 计算 n-gram hash 索引")
    print(f"   - MultiHeadEmbedding: 多头 embedding 检索")
    print(f"   - Gate Mechanism: 门控机制")
    print(f"   - ShortConv: 短卷积融合")
    
    return True


def demo_memory_estimate():
    """内存预估"""
    print("\n" + "=" * 50)
    print("Memory Estimate (M4 Pro 64GB)")
    print("=" * 50)
    
    estimates = {
        "GPT-OSS-20B (4-bit)": "~10GB",
        "Engram 模块": "~2-4GB",
        "推理 KV Cache": "~2-6GB",
        "总计": "~14-20GB",
        "M4 Pro 64GB": "✅ 充裕",
    }
    
    print("\n📊 内存预估:")
    for key, value in estimates.items():
        print(f"   {key}: {value}")
    
    print("\n📊 LoRA 微调预估:")
    lora_estimates = {
        "LoRA Adapter": "~20-200MB",
        "梯度 + 优化器": "~2-4GB",
        "总计": "~16-24GB",
        "M4 Pro 64GB": "✅ 安全",
    }
    for key, value in lora_estimates.items():
        print(f"   {key}: {value}")
    
    return True


def demo_config_parameters():
    """显示配置参数说明"""
    print("\n" + "=" * 50)
    print("Configuration Parameters (CONSENSUS.md)")
    print("=" * 50)
    
    params = [
        ("max_ngram_size", "3", "中文技能场景最优平衡"),
        ("ngram_hit_threshold", "0.8", "命中率阈值 80%"),
        ("gate_confidence_threshold", "0.7", "误判率比单一方案低 40%"),
    ]
    
    print("\n📋 核心参数:")
    for name, value, reason in params:
        print(f"   {name}: {value}")
        print(f"      → {reason}")
    
    routing_logic = """
    路由逻辑（双条件混合判断）:
    ┌─────────────────────────────────────┐
    │ if hit_rate >= 0.8 AND              │
    │    gate_confidence >= 0.7:          │
    │     → shallow_retrieval() 快速检索  │
    │ else:                               │
    │     → deep_reasoning() 深层推理     │
    └─────────────────────────────────────┘
    """
    print(routing_logic)
    
    return True


def main():
    """主函数"""
    try:
        # 基础演示
        config, model = demo_basic()
        
        # Forward 演示
        demo_forward(config, model)
        
        # 内存预估
        demo_memory_estimate()
        
        # 配置参数说明
        demo_config_parameters()
        
        print("\n" + "=" * 50)
        print("✅ Demo 完成!")
        print("=" * 50)
        print("\n📝 下一步:")
        print("   1. 安装 transformers: pip install transformers tokenizers")
        print("   2. 运行单元测试: python -m mlx.test_engram")
        print("   3. 集成 GPT-OSS-20B")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()