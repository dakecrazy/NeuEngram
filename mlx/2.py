# inject_engram_mlx.py
from mlx_lm.models import load
import mlx.core as mx
from engram_block_mlx import EngramBlockMLX

def inject_engram_to_gptoss_mlx(model_path: str = "./gptoss-20b-mlx", target_layers=[1]):
    """加载 MLX 模型并注入 Engram（推荐只插 Layer 2）"""
    print("🚀 加载 MLX 模型并注入 Engram...")
    model, tokenizer = load(model_path)
    
    # 给每层添加 engram（MLX 模型是 list of layers）
    for idx in target_layers:
        if idx >= len(model.model.layers):
            continue
        layer = model.model.layers[idx]
        engram = EngramBlockMLX(hidden_size=2880)
        layer.engram = engram  # 直接挂载
        
        # 替换 forward（MLX 是 __call__）
        original_call = layer.__call__
        def new_call(x, *args, **kwargs):
            hidden = original_call(x, *args, **kwargs)
            input_ids = kwargs.get("input_ids") or args[0] if args else None
            if input_ids is not None and hasattr(layer, "engram"):
                hidden = layer.engram(hidden, input_ids)
            return hidden
        layer.__call__ = new_call
        
        print(f"   ✅ Layer {idx} 注入 Engram 成功")
    
    model.engram_injected = True
    return model, tokenizer