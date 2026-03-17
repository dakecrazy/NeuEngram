# DakeEngram - MLX Implementation

基于 DeepSeek Engram 的 Apple Silicon 原生实现，为 GPT-OSS-20B 注入记忆检索能力。

## 目标平台

- **硬件**: M4 Pro 64GB
- **框架**: MLX (Apple Silicon 原生)
- **模型**: GPT-OSS-20B + Engram

## 项目结构

```
DakeEngram/
├── mlx/                    # MLX 实现
│   ├── __init__.py        # 模块入口
│   ├── config.py          # 配置类
│   ├── ngram_hash.py      # N-gram Hash 映射
│   ├── engram.py          # 核心模块
│   ├── model.py           # 模型集成
│   ├── demo.py            # 演示脚本
│   ├── test_engram.py     # 单元测试
│   ├── 1.py               # 原始简化版
│   ├── 2.py               # 注入脚本
│   └── 3.py               # 冷启动训练
├── pytorch/               # PyTorch 实现（参考）
├── requirements.txt       # 依赖
└── README.md
```

## 技术参数（CONSENSUS.md）

```python
max_ngram_size = 3              # 中文技能场景最优
ngram_hit_threshold = 0.8       # 命中率阈值
gate_confidence_threshold = 0.7 # Gate 置信度阈值
```

### 路由逻辑

```python
# 双条件混合判断
if hit_rate >= 0.8 and gate_confidence >= 0.7:
    return shallow_retrieval()   # 浅层快速检索
else:
    return deep_reasoning()      # 深层推理分析
```

## 安装依赖

```bash
# 在 M4 Pro Mac 上运行
pip install mlx mlx-lm numpy sympy transformers tokenizers safetensors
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

## 运行演示

```bash
cd DakeEngram/mlx
python3 demo.py
```

## 运行测试

```bash
python3 -m pytest test_engram.py -v
```

## 内存预估

| 组件 | 内存占用 |
|:---|:---|
| GPT-OSS-20B (4-bit) | ~10GB |
| Engram 模块 | ~2-4GB |
| 推理 KV Cache | ~2-6GB |
| **总计** | **~14-20GB** |

M4 Pro 64GB 完全满足需求 ✅

## 开发进度

- [x] 配置类
- [x] N-gram Hash Mapping
- [x] Multi-head Embedding
- [x] Short Conv
- [x] EngramBlock 核心
- [x] EngramModel 容器
- [x] 单元测试扩展 (2026.03.17)
- [ ] GPT-OSS-20B 注入
- [ ] 冷启动训练脚本
- [ ] 性能优化

## 参考

- [TinyEngram](https://github.com/AutoArk/TinyEngram) - 参考实现
- [DeepSeek Engram Paper](../DeepseekEngram/Engram/Engram_paper.pdf)

---

*neucode ⚙️ - 2026.03.17*