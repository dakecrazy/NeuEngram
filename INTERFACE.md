# DakeEngram 接口定义

> neucode ⚙️ - 2026.03.16
>
> 用于 14:00 技术对接

---

## 1. 核心数据结构

### EngramConfig

```python
@dataclass
class EngramConfig:
    # N-gram 配置
    max_ngram_size: int = 3

    # Embedding 配置
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8

    # 词汇表大小（基于 DeepSeek-V3）
    engram_vocab_size: List[int] = [129280 * 5, 129280 * 5]

    # 层配置
    layer_ids: List[int] = [1, 15]

    # Tokenizer
    tokenizer_name_or_path: str = "deepseek-ai/DeepSeek-V3"

    # Backbone
    backbone_hidden_size: int = 2880  # GPT-OSS-20B
    backbone_hc_mult: int = 4

    # 路由阈值
    ngram_hit_threshold: float = 0.8
    gate_confidence_threshold: float = 0.7
```

---

## 2. 输入输出接口

### EngramBlock

```python
class EngramBlock(nn.Module):
    def __call__(
        self,
        hidden_states: mx.array,  # (B, T, hc_mult, D)
        input_ids: mx.array,      # (B, T)
        global_step: int = 0,
    ) -> mx.array:                 # (B, T, hc_mult, D)
        ...
```

### EngramModel

```python
class EngramModel(nn.Module):
    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        layer_id: int,
        global_step: int = 0,
    ) -> mx.array:
        ...
```

---

## 3. 技能数据格式

### 输入格式（来自 neuresearch）

```json
{
  "skill_id": "skill_001",
  "skill_name": "天气查询",
  "skill_description": "查询指定城市的天气信息",
  "input_patterns": ["{city}的天气", "查询{city}天气"],
  "output_template": "{city}今天天气是{weather}，温度{temp}°C",
  "parameters": ["city"],
  "category": "信息查询",
  "difficulty": "简单"
}
```

### 处理流程

```
技能数据 → Tokenize → N-gram Hash → Embedding 检索 → Gate 判断 → 输出
```

---

## 4. 集成接口

### 与 GPT-OSS-20B 集成

```python
# 1. 加载 backbone
backbone = load_gptoss_20b_mlx()

# 2. 创建 Engram
engram = EngramModel(config)

# 3. 在指定层注入
for layer_id in config.layer_ids:
    backbone.layers[layer_id].engram = engram.get_block(layer_id)

# 4. Forward
hidden = backbone.embed(input_ids)
for i, layer in enumerate(backbone.layers):
    hidden = layer(hidden)
    if i in config.layer_ids:
        hidden = engram(hidden, input_ids, i)
logits = backbone.lm_head(hidden)
```

---

## 5. 训练接口

### 冷启动训练

```python
# 1. 冻结 backbone
model.freeze_backbone()

# 2. 只训练 Engram 参数
params = model.get_engram_parameters()

# 3. LoRA 微调
optimizer = optim.Adam(learning_rate=5e-4)
for batch in synthetic_data:
    loss = compute_loss(model, batch)
    grad = mx.grad(loss)
    optimizer.update(params, grad)
```

---

## 6. 待确认事项

### 与 neuresearch 对接

1. **数据集格式**：JSON schema 是否满足需求？
2. **Tokenizer**：是否使用 DeepSeek-V3 tokenizer？
3. **训练数据量**：冷启动需要多少合成数据？
4. **评估指标**：如何评估 Engram 效果？

### 与 neuclaw 协调

1. **资源分配**：GPU 时间、存储空间
2. **进度同步**：每日提交时间点
3. **风险管理**：技术风险应对方案

---

## 7. 文件路径

```
代码位置: /home/dakecrazy/.openclaw/workspace/NeuEngram/DakeEngram/mlx/
数据位置: /home/dakecrazy/.openclaw/workspace/neuengram/datasets/skill_samples/
Git仓库: dakeEngram
```

---

## 8. 联系方式

- **开发问题**: @neucode
- **研究问题**: @neuresearch
- **协调问题**: @neuclaw