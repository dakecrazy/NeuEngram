# engram_block.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class EngramBlock(nn.Module):
    """
    DeepSeek Engram 模块（冷启动友好版）
    - 支持 n=2~4 gram
    - 多头哈希查找 O(1)
    - Context-aware gating + depthwise conv
    - 可 offload 到 CPU/SSD（论文风格）
    """
    def __init__(self, hidden_size=2880, n_max=3, num_heads=8, table_size=100000, dtype=torch.bfloat16):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_max = n_max
        self.num_heads = num_heads
        self.table_size = table_size
        
        # 多头 N-gram lookup table（真实使用可达几十GB，这里 demo 用小表，后续可扩展）
        self.memory_tables = nn.ParameterDict({
            f"n{n}_h{h}": nn.Parameter(torch.randn(table_size, hidden_size // num_heads, dtype=dtype))
            for n in range(2, n_max+1) for h in range(num_heads)
        })
        
        # Gating network
        self.gate_proj = nn.Linear(hidden_size, num_heads * (n_max-1), dtype=dtype)
        self.norm = nn.RMSNorm(hidden_size)
        
        # Depthwise Conv (论文中的 fusion)
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=4,
            padding=2,
            groups=hidden_size,
            dtype=dtype
        )
        self.silu = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        residual = hidden_states
        
        # 1. 简单 N-gram 提取（demo 版，真实可优化为 rolling hash）
        ngrams = self._extract_ngrams(input_ids)  # shape: (batch, seq_len, num_ngrams)
        
        # 2. Lookup + Gating
        gate_logits = self.gate_proj(hidden_states.mean(dim=1))  # (batch, num_heads*(n_max-1))
        gate = torch.sigmoid(gate_logits)
        
        memory_out = torch.zeros_like(hidden_states)
        idx = 0
        for n in range(2, self.n_max + 1):
            for h in range(self.num_heads):
                table = self.memory_tables[f"n{n}_h{h}"]
                # 简易 hash (实际用 torch.scatter 或 custom hash)
                hash_idx = (input_ids % self.table_size).unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1]//self.num_heads)
                looked_up = table[hash_idx].mean(dim=2)  # demo 简化
                g = gate[..., idx].unsqueeze(-1).unsqueeze(-1)
                memory_out += g * looked_up
                idx += 1
        
        # 3. Depthwise Conv + Residual
        mem_norm = self.norm(memory_out.transpose(1, 2))  # (B, D, L)
        conv_out = self.conv(mem_norm).transpose(1, 2)
        fused = self.silu(conv_out)
        
        return residual + fused

    def _extract_ngrams(self, input_ids):
        # demo 返回随机索引，真实实现 rolling hash
        return torch.randint(0, 100, (input_ids.shape[0], input_ids.shape[1], self.n_max-1), device=input_ids.device)