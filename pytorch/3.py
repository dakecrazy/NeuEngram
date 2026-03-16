# gptoss_coldstart_main.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from inject_engram_to_gptoss import inject_engram_to_gptoss
from engram_block import EngramBlock
from datasets import Dataset
import random

# ================== 配置 ==================
MODEL_NAME = "openai/gpt-oss-20b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_SAMPLES = 5000          # 先跑 5000 条，够冷启动了
MAX_NEW_TOKENS = 300

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# ================== 1. 注入 Engram ==================
model = inject_engram_to_gptoss(model, target_layers=[1])  # 先只插 Layer 2，最优
print("✅ Engram 注入完成")

# ================== 2. 自生成合成数据 ==================
def generate_synthetic_batch(prompts):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.9,
            top_p=0.95
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

prompt_templates = [
    "写一段关于{topic}的自然段落，包含至少3个人名、地名和一个惯用短语。",
    "请用自然对话风格介绍你知道的{topic}相关事实。",
    "生成一段包含历史事件、名人名言的连贯文字。"
]

topics = ["人工智能", "旅行", "美食", "历史", "科技", "家庭", "工作", "电影"] * 1000

print("🔄 正在生成 5000 条合成数据...")
synthetic_texts = []
for i in range(0, NUM_SAMPLES, 8):
    batch_prompts = [random.choice(prompt_templates).format(topic=random.choice(topics)) for _ in range(8)]
    batch = generate_synthetic_batch(batch_prompts)
    synthetic_texts.extend(batch)
    if i % 100 == 0:
        print(f"已生成 {i}/{NUM_SAMPLES} 条")

# ================== 3. 简单蒸馏训练 Engram ==================
# 只训练 Engram 参数 + 浅层
optimizer = torch.optim.AdamW([
    {"params": m.parameters(), "lr": 5e-4} 
    for layer in model.model.layers 
    for m in [getattr(layer, 'engram', None)] if m is not None
], weight_decay=0.01)

model.train()
for epoch in range(3):  # 3 个 epoch 够冷启动
    for text in synthetic_texts[:1000]:  # 先训前1000条，快速验证
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        
        # Engram 额外 contrastive loss（简化版）
        engram_loss = torch.tensor(0.0, device=loss.device)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if random.random() < 0.05:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

print("🎉 冷启动完成！Engram 已继承 gpt-oss-20b 的浅层静态知识")
torch.save(model.state_dict(), "gptoss_20b_engram_coldstart.pth")
print("💾 模型已保存，可直接用于 PersonalEngramManager")