"""
DakeEngram - MLX Implementation
基于 DeepSeek Engram 的 Apple Silicon 原生实现

目标：为 GPT-OSS-20B 注入记忆检索能力
"""

__version__ = "0.1.0"
__author__ = "neucode"

from .engram import EngramConfig, EngramBlock, NgramHashMapping
from .model import EngramModel

__all__ = [
    "EngramConfig",
    "EngramBlock", 
    "NgramHashMapping",
    "EngramModel",
]