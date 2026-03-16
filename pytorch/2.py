# inject_engram_to_gptoss.py
import torch
from transformers import AutoModelForCausalLM
from engram_block import EngramBlock

def inject_engram_to_gptoss(model: AutoModelForCausalLM, target_layers=[1, 11]):
    """
    将 Engram 注入 gpt-oss-20b（推荐 layer 2 和 layer 12，0-based）
    只修改指定层，兼容 MoE + GQA
    """
    print(f"🚀 开始注入 Engram 到 layers: {target_layers}")
    
    # gpt-oss-20b 的 layer 是 model.model.layers (24层)
    for layer_idx in target_layers:
        if layer_idx >= len(model.model.layers):
            continue
            
        layer = model.model.layers[layer_idx]
        
        # 创建 Engram（hidden_size 来自 gpt-oss-20b = 2880）
        engram = EngramBlock(hidden_size=2880, n_max=3, num_heads=8, table_size=200000)
        
        # 注册到 layer（前向 hook 方式，侵入最小）
        def make_forward_hook(engram_module):
            def forward_hook(module, input, output):
                # output 是 (hidden, ...)，取第一个
                hidden = output[0] if isinstance(output, tuple) else output
                # 需要 input_ids，从原始 forward 传不方便 → 用 global 或注册 buffer
                # 这里简化：假设后面 coldstart 时手动调用，我们先注册模块
                return hidden  # 先占位，后续改
            return forward_hook
        
        # 更好的方式：直接替换 layer 的 forward（推荐）
        original_forward = layer.forward
        
        def new_forward(*args, **kwargs):
            hidden = original_forward(*args, **kwargs)
            if isinstance(hidden, tuple):
                hidden_states = hidden[0]
            else:
                hidden_states = hidden
            
            # 提取 input_ids（从 kwargs 或 args 里找）
            input_ids = kwargs.get('input_ids') or (args[0] if len(args)>0 else None)
            if input_ids is None:
                return hidden  # 安全 fallback
            
            # 调用 Engram
            engram_out = engram(hidden_states, input_ids)
            
            if isinstance(hidden, tuple):
                return (engram_out,) + hidden[1:]
            return engram_out
        
        layer.forward = new_forward
        layer.engram = engram  # 保存引用便于训练
        
        print(f"   ✅ Layer {layer_idx} 注入成功")
    
    model.engram_injected = True
    return model