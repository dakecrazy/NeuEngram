# engram_block_mlx.py
import mlx.core as mx
import mlx.nn as nn
from typing import Dict

class EngramBlockMLX(nn.Module):
    """DeepSeek Engram 在 MLX 上的完整实现（冷启动友好）"""
    def __init__(self, hidden_size: int = 2880, n_max: int = 3, 
                 num_heads: int = 8, table_size: int = 150000):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_max = n_max
        self.num_heads = num_heads
        self.table_size = table_size
        
        # 多头 N-gram lookup tables（可训练参数）
        self.memory_tables: Dict[str, mx.array] = {}
        for n in range(2, n_max + 1):
            for h in range(num_heads):
                key = f"n{n}_h{h}"
                shape = (table_size, hidden_size // num_heads)
                self.memory_tables[key] = mx.random.normal(shape, dtype=mx.bfloat16)
        
        self.gate_proj = nn.Linear(hidden_size, num_heads * (n_max - 1), bias=False)
        self.norm = nn.RMSNorm(hidden_size)
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=4,
            padding=2,
            groups=hidden_size,
            bias=False
        )
        self.silu = nn.SiLU()

    def __call__(self, hidden_states: mx.array, input_ids: mx.array) -> mx.array:
        residual = hidden_states
        B, L, D = hidden_states.shape
        
        # 简易 N-gram hash lookup（生产可换 rolling hash）
        gate_logits = self.gate_proj(hidden_states.mean(axis=1))  # (B, heads*(n-1))
        gate = mx.sigmoid(gate_logits)
        
        memory_out = mx.zeros_like(hidden_states)
        idx = 0
        for n in range(2, self.n_max + 1):
            for h in range(self.num_heads):
                table = self.memory_tables[f"n{n}_h{h}"]
                hash_idx = (input_ids % self.table_size).reshape(B, L, 1)
                looked = table[hash_idx].mean(axis=2)  # demo 简化
                g = gate[:, idx:idx+1].reshape(B, 1, 1)
                memory_out = memory_out + g * looked
                idx += 1
        
        # Conv fusion
        mem_norm = self.norm(memory_out.transpose(0, 2, 1))  # (B, D, L)
        conv_out = self.conv(mem_norm).transpose(0, 2, 1)
        fused = self.silu(conv_out)
        
        return residual + fused

    def parameters(self):
        params = dict(super().parameters())
        for k, v in self.memory_tables.items():
            params[f"memory_tables.{k}"] = v
        return params