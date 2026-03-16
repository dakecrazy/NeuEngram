"""
Engram Configuration

基于 CONSENSUS.md 确定的技术参数：
- max_ngram_size = 3 (中文技能场景最优)
- ngram_hit_threshold = 0.8
- gate_confidence_threshold = 0.7
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EngramConfig:
    """Engram 模块配置"""
    
    # N-gram 配置
    max_ngram_size: int = 3  # 2-gram 和 3-gram
    
    # Embedding 配置
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    
    # 词汇表大小（基于 DeepSeek-V3 tokenizer）
    engram_vocab_size: List[int] = field(default_factory=lambda: [129280 * 5, 129280 * 5])
    
    # 层配置
    layer_ids: List[int] = field(default_factory=lambda: [1, 15])
    
    # Tokenizer
    tokenizer_name_or_path: str = "deepseek-ai/DeepSeek-V3"
    pad_id: int = 2
    
    # 随机种子
    seed: int = 0
    
    # 卷积配置
    kernel_size: int = 4
    
    # 训练配置
    warmup_steps: int = 0
    soft_constraint_steps: int = 0
    
    # 路由阈值（CONSENSUS.md 确认）
    ngram_hit_threshold: float = 0.8
    gate_confidence_threshold: float = 0.7
    
    # Backbone 配置
    backbone_hidden_size: int = 2880  # GPT-OSS-20B hidden size
    backbone_hc_mult: int = 4  # Hyper-connection multiplier
    
    def to_dict(self) -> dict:
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "EngramConfig":
        valid_keys = cls.__dataclass_fields__.keys()
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered_dict)


@dataclass
class BackboneConfig:
    """Backbone 模型配置（GPT-OSS-20B）"""
    
    hidden_size: int = 2880
    hc_mult: int = 4  # Hyper-connection multiplier
    vocab_size: int = 129280
    num_layers: int = 30


# 默认配置实例
DEFAULT_ENGRAM_CONFIG = EngramConfig()
DEFAULT_BACKBONE_CONFIG = BackboneConfig()