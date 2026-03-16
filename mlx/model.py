"""
Engram Model Integration - MLX Implementation

集成 Engram 到 Backbone 模型的工具
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .config import EngramConfig
from .engram import EngramBlock, EngramModel


class EngramInjectedModel(nn.Module):
    """
    注入 Engram 后的完整模型
    
    包含 backbone 和 Engram 模块
    """
    
    def __init__(
        self,
        backbone_model: nn.Module,
        engram_config: EngramConfig,
    ):
        super().__init__()
        self.backbone = backbone_model
        self.engram = EngramModel(engram_config)
        self.config = engram_config
    
    def __call__(
        self,
        input_ids: mx.array,
        global_step: int = 0,
    ) -> mx.array:
        """
        Forward pass
        
        Args:
            input_ids: (B, T) - 输入 token IDs
            global_step: 训练步数
        
        Returns:
            logits: (B, T, vocab_size) - 输出 logits
        """
        # 这个方法需要根据具体的 backbone 结构进行适配
        # 这里提供一个通用框架
        
        # 1. Embedding
        hidden = self.backbone.embed_tokens(input_ids)
        
        # 2. 扩展为 hyper-connection 格式
        B, T, D = hidden.shape
        hidden = hidden.unsqueeze(2).expand(-1, -1, self.config.backbone_hc_mult, -1)
        
        # 3. Transformer layers with Engram
        for layer_id, layer in enumerate(self.backbone.layers):
            # Backbone forward
            hidden = layer(hidden)
            
            # Engram injection
            if layer_id in self.config.layer_ids:
                hidden = self.engram(hidden, input_ids, layer_id, global_step)
        
        # 4. 取第一个 head 用于输出
        hidden = hidden[:, :, 0, :]
        
        # 5. LM head
        logits = self.backbone.lm_head(hidden)
        
        return logits
    
    def get_engram_parameters(self) -> Dict[str, mx.array]:
        """获取 Engram 模块的可训练参数"""
        return dict(self.engram.parameters())
    
    def freeze_backbone(self) -> None:
        """冻结 backbone 参数"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self) -> None:
        """解冻 backbone 参数"""
        for param in self.backbone.parameters():
            param.requires_grad = True


def create_engram_model(
    config: EngramConfig,
    backbone_model: Optional[nn.Module] = None,
) -> EngramModel:
    """
    创建 Engram 模型
    
    Args:
        config: Engram 配置
        backbone_model: 可选的 backbone 模型
    
    Returns:
        EngramModel 或 EngramInjectedModel
    """
    if backbone_model is not None:
        return EngramInjectedModel(backbone_model, config)
    return EngramModel(config)


def load_engram_weights(model: nn.Module, weights_path: str) -> None:
    """
    加载 Engram 权重
    
    Args:
        model: Engram 模型
        weights_path: 权重文件路径 (.safetensors)
    """
    try:
        import safetensors.mlx
        weights = safetensors.mlx.load_file(weights_path)
        model.load_weights(weights)
        print(f"✅ Loaded Engram weights from {weights_path}")
    except ImportError:
        print("⚠️ safetensors not installed, using numpy format")
        import numpy as np
        weights = np.load(weights_path, allow_pickle=True)
        model.load_weights(weights)


def save_engram_weights(model: nn.Module, weights_path: str) -> None:
    """
    保存 Engram 权重
    
    Args:
        model: Engram 模型
        weights_path: 权重文件路径
    """
    try:
        import safetensors.mlx
        weights = dict(model.parameters())
        safetensors.mlx.save_file(weights, weights_path)
        print(f"✅ Saved Engram weights to {weights_path}")
    except ImportError:
        print("⚠️ safetensors not installed, using numpy format")
        import numpy as np
        weights = dict(model.parameters())
        np.save(weights_path, weights)


# 导出
__all__ = [
    "EngramInjectedModel",
    "create_engram_model",
    "load_engram_weights",
    "save_engram_weights",
]