# DakeEngram - MLX Implementation

基于 DeepSeek Engram 的 Apple Silicon 原生实现，为 GPT-OSS-20B 注入记忆检索能力。

## 项目结构

```
DakeEngram/
├── mlx/                    # MLX 实现
│   ├── __init__.py        # 模块入口
│   ├── config.py          # 配置类
│   ├── ngram_hash.py      # N-gram Hash 映射
│   ├── engram.py          # 核心模块
│   ├── test_engram.py     # 单元测试
│   ├── 1.py               # 原始简化版
│   ├── 2.py               # 注入脚本
│   └── 3.py               # 冷启动训练
├── pytorch/               # PyTorch 实现（参考）
└── README.md
```

## 技术参数（CONSENSUS.md）

```python
max_ngram_size = 3              # 中文技能场景最优
ngram_hit_threshold = 0.8       # 命中率阈值
gate_confidence_threshold = 0.7 # Gate 置信度阈值
```

## 安装依赖

```bash
pip install mlx mlx-lm numpy sympy transformers tokenizers
```

## 快速开始

```python
from mlx import EngramConfig, EngramModel

# 创建配置
config = EngramConfig()

# 创建模型
model = EngramModel(config)

# Forward pass
output = model(hidden_states, input_ids, layer_id=1)
```

## 开发进度

- [x] 配置类
- [x] N-gram Hash Mapping
- [x] Multi-head Embedding
- [x] Short Conv
- [x] EngramBlock 核心
- [ ] 完整单元测试
- [ ] GPT-OSS-20B 注入
- [ ] 冷启动训练脚本
- [ ] 性能优化

## 硬件支持

- **目标平台**: M4 Pro 64GB + MLX
- **内存预估**: 14-24GB (4-bit量化)
- **推理性能**: 20-40 tokens/s

## 参考

- [TinyEngram](https://github.com/AutoArk/TinyEngram) - 参考实现
- [DeepSeek Engram Paper](../DeepseekEngram/Engram/Engram_paper.pdf)

---

*neucode ⚙️ - 2026.03.16*