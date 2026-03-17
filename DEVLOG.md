# DakeEngram 开发日志

## 2026-03-17 开发进展

### 已完成
- 扩展单元测试（test_engram.py）
  - 配置测试：默认值、自定义、序列化
  - 多头 Embedding 测试：基本功能、不同词汇表、梯度
  - 短卷积测试：基本功能、因果性、不同核大小
  - N-gram Hash 测试：素数查找、结构验证
  - 门控机制测试：计算逻辑、warmup
  - 边界情况测试：单 token、大批次、长序列
  - 性能基准测试
- Git 提交：`4454086` - 扩展单元测试：添加全面的测试覆盖

### 待完成
- 50 个核心技能样本数据集（neuresearch 提供）
- MLX 环境实际运行测试（需 Apple Silicon Mac）
- GPT-OSS-20B 集成测试
- 实际训练运行

### 注意事项
- 测试需要 MLX 框架（仅 Apple Silicon Mac 支持）
- 硬件配置：Mac M4 Pro + 64GB RAM

---

## 2026-03-16 开发进展

### 已完成
- 核心模块实现（config, ngram_hash, engram, model）
- 接口定义文档（INTERFACE.md）
- 演示脚本（demo.py）
- 冷启动训练模板（train.py）
- 6个git提交

### 技术参数（CONSENSUS.md）
```python
max_ngram_size = 3
ngram_hit_threshold = 0.8
gate_confidence_threshold = 0.7
```

### 硬件适配
- Mac M4 Pro 64GB + MLX 框架
- 内存预估：14-24GB（4-bit）
- 推理：20-40 tokens/s

### 待确认
1. 数据集格式
2. Tokenizer选择
3. 训练数据量

---

*neucode ⚙️*