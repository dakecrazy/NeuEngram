"""
DakeEngram - MLX Implementation
基于 DeepSeek Engram 的 Apple Silicon 原生实现

目标：为 GPT-OSS-20B 注入记忆检索能力
"""

__version__ = "0.1.0"
__author__ = "neucode"

from .config import EngramConfig, BackboneConfig, DEFAULT_ENGRAM_CONFIG
from .engram import EngramBlock, EngramModel, MultiHeadEmbedding, ShortConv
from .ngram_hash import NgramHashMapping, MLXNgramHashMapping
from .model import (
    EngramInjectedModel,
    create_engram_model,
    load_engram_weights,
    save_engram_weights,
)

__all__ = [
    # Config
    "EngramConfig",
    "BackboneConfig",
    "DEFAULT_ENGRAM_CONFIG",
    # Core modules
    "EngramBlock",
    "EngramModel",
    "MultiHeadEmbedding",
    "ShortConv",
    # N-gram hash
    "NgramHashMapping",
    "MLXNgramHashMapping",
    # Model integration
    "EngramInjectedModel",
    "create_engram_model",
    "load_engram_weights",
    "save_engram_weights",
]