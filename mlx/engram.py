"""
Engram Block - MLX Implementation

核心记忆检索模块，包含：
1. Multi-head Embedding
2. Gate 机制
3. Short Conv 融合
"""

import mlx.core as mx
import mlx.nn as nn
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .config import EngramConfig
from .ngram_hash import MLXNgramHashMapping


class MultiHeadEmbedding(nn.Module):
    """
    多头 Embedding 层
    
    为每个 n-gram 头维护独立的 embedding table
    """
    
    def __init__(self, list_of_N: List[int], D: int):
        """
        Args:
            list_of_N: 每个头的词汇表大小列表
            D: embedding 维度
        """
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D
        
        # 计算偏移量
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        self.offsets = mx.array(offsets, dtype=mx.int64)
        
        # 总词汇表大小
        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D)
    
    def __call__(self, input_ids: mx.array) -> mx.array:
        """
        Args:
            input_ids: (B, T, num_heads) 每个头的 hash IDs
        
        Returns:
            (B, T, num_heads * D) 展平后的 embeddings
        """
        # 添加偏移量
        shifted_input_ids = input_ids + self.offsets
        
        # 查询 embeddings
        output = self.embedding(shifted_input_ids)  # (B, T, num_heads, D)
        
        # 展平最后两个维度
        return output.reshape(output.shape[0], output.shape[1], -1)


class ShortConv(nn.Module):
    """
    短卷积模块
    
    用于融合 engram 输出，保持局部时序信息
    """
    
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 4,
        hc_mult: int = 4,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        
        total_channels = hidden_size * hc_mult
        
        # MLX Conv1d
        self.conv = nn.Conv1d(
            in_channels=total_channels,
            out_channels=total_channels,
            kernel_size=kernel_size,
            groups=total_channels,  # Depthwise
            bias=False,
        )
        
        # 每个头的归一化
        self.norms = [
            nn.RMSNorm(hidden_size)
            for _ in range(hc_mult)
        ]
        
        self.act_fn = nn.SiLU()
    
    def __call__(self, x: mx.array) -> mx.array:
        """
        Args:
            x: (B, T, hc_mult, D)
        
        Returns:
            (B, T, hc_mult, D)
        """
        B, T, G, C = x.shape
        
        # 每个头单独归一化
        normed_chunks = []
        for i in range(G):
            chunk = x[:, :, i, :]  # (B, T, D)
            normed_chunks.append(self.norms[i](chunk))
        
        # 拼接并转置为 Conv1d 格式
        x_norm = mx.concatenate(normed_chunks, axis=-1)  # (B, T, G*D)
        x_bct = x_norm.transpose(0, 2, 1)  # (B, G*D, T)
        
        # 卷积
        y_bct = self.conv(x_bct)
        
        # 截断到原始长度（处理 padding）
        y_bct = y_bct[:, :, :T]
        
        # 激活
        y_bct = self.act_fn(y_bct)
        
        # 转回并 reshape
        y = y_bct.transpose(0, 2, 1).reshape(B, T, G, C)
        
        return y


class EngramBlock(nn.Module):
    """
    Engram 记忆检索模块
    
    核心功能：
    1. N-gram hash 索引
    2. 多头 embedding 检索
    3. Gate 门控机制
    4. Short conv 融合
    """
    
    def __init__(
        self,
        layer_id: int,
        config: EngramConfig,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        
        # N-gram hash mapper
        self.hash_mapping = MLXNgramHashMapping(config)
        
        # Multi-head embedding
        vocab_sizes = self.hash_mapping.vocab_size_across_layers[layer_id]
        # 展平为单列表
        flat_vocab_sizes = [x for y in vocab_sizes for x in y]
        head_dim = config.n_embed_per_ngram // config.n_head_per_ngram
        
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N=flat_vocab_sizes,
            D=head_dim,
        )
        
        # Short conv
        self.short_conv = ShortConv(
            hidden_size=config.backbone_hidden_size,
            kernel_size=config.kernel_size,
            hc_mult=config.backbone_hc_mult,
        )
        
        # Projection layers
        engram_hidden_size = (config.max_ngram_size - 1) * config.n_embed_per_ngram
        self.value_proj = nn.Linear(engram_hidden_size, config.backbone_hidden_size)
        
        # Key projections for each hyper-connection head
        self.key_projs = [
            nn.Linear(engram_hidden_size, config.backbone_hidden_size)
            for _ in range(config.backbone_hc_mult)
        ]
        
        # Normalization layers
        self.norm1 = [nn.RMSNorm(config.backbone_hidden_size) for _ in range(config.backbone_hc_mult)]
        self.norm2 = [nn.RMSNorm(config.backbone_hidden_size) for _ in range(config.backbone_hc_mult)]
    
    def _compute_gates(
        self,
        hidden_states: mx.array,
        embeddings: mx.array,
    ) -> mx.array:
        """
        计算门控值
        
        Args:
            hidden_states: (B, T, hc_mult, D)
            embeddings: (B, T, engram_hidden)
        
        Returns:
            gates: (B, T, hc_mult, 1)
        """
        gates = []
        
        for hc_idx in range(self.config.backbone_hc_mult):
            # Key projection
            key = self.key_projs[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            
            # Query from hidden states
            query = hidden_states[:, :, hc_idx, :]
            normed_query = self.norm2[hc_idx](query)
            
            # Scaled dot product
            gate = (normed_key * normed_query).sum(axis=-1) / math.sqrt(self.config.backbone_hidden_size)
            
            # Soft sigmoid gate
            gate = mx.abs(gate).clip(min=1e-6)
            gate = mx.sqrt(gate) * mx.sign(gate)
            gate = mx.sigmoid(gate).unsqueeze(-1)
            
            gates.append(gate)
        
        return mx.stack(gates, axis=2)  # (B, T, hc_mult, 1)
    
    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        global_step: int = 0,
    ) -> mx.array:
        """
        Forward pass
        
        Args:
            hidden_states: (B, T, hc_mult, D)
            input_ids: (B, T)
            global_step: 当前训练步数（用于 warmup）
        
        Returns:
            output: (B, T, hc_mult, D)
        """
        # 计算 n-gram hashes
        hash_ids = self.hash_mapping(input_ids)[self.layer_id]  # (B, T, num_heads_total)
        
        # 查询 embeddings
        embeddings = self.multi_head_embedding(hash_ids)  # (B, T, engram_hidden)
        
        # 计算门控
        gates = self._compute_gates(hidden_states, embeddings)
        
        # Warmup 逻辑
        if global_step < self.config.warmup_steps:
            gates = mx.ones_like(gates)
        elif global_step < self.config.warmup_steps + self.config.soft_constraint_steps:
            gates = gates.clip(min=0.1)
        
        # Value projection with gating
        value = gates * self.value_proj(embeddings).unsqueeze(2)  # (B, T, hc_mult, D)
        
        # Short conv fusion
        output = value + self.short_conv(value)
        
        return output


class EngramModel(nn.Module):
    """
    完整的 Engram 模型
    
    包含多个 EngramBlock，可插入到 backbone 的不同层
    """
    
    def __init__(self, config: EngramConfig):
        super().__init__()
        self.config = config
        
        # 为每个目标层创建 EngramBlock
        self.engram_blocks = {}
        for layer_id in config.layer_ids:
            self.engram_blocks[layer_id] = EngramBlock(
                layer_id=layer_id,
                config=config,
            )
    
    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        layer_id: int,
        global_step: int = 0,
    ) -> mx.array:
        """
        单层 forward
        
        Args:
            hidden_states: (B, T, hc_mult, D)
            input_ids: (B, T)
            layer_id: 当前层 ID
            global_step: 训练步数
        
        Returns:
            output: (B, T, hc_mult, D)
        """
        if layer_id in self.engram_blocks:
            return self.engram_blocks[layer_id](hidden_states, input_ids, global_step)
        return hidden_states
    
    def get_block(self, layer_id: int) -> Optional[EngramBlock]:
        """获取指定层的 EngramBlock"""
        return self.engram_blocks.get(layer_id)