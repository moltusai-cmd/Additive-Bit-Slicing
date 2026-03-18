import torch
import numpy as np
import os
import json
from transformers import AutoConfig

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    CUSTOM_ARCH = True
except ImportError:
    print("⚠️ Custom Qwen3_5 modeling script not found in venv. Standard Qwen2 fallback will fail.")
    CUSTOM_ARCH = False

def main():
    print("📦 Dumping PyTorch Reference for Layer 0 (Token 12162)...")
    model_path = "models/qwen3.5-0.8b-preprocessed"
    
    if CUSTOM_ARCH:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32, trust_remote_code=True)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32, trust_remote_code=True)
    
    layer = model.model.language_model.layers[0]
    attn = layer.linear_attn
    
    captured = {}
    def get_hook(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                captured[name] = output[0].detach()
            else:
                captured[name] = output.detach()
        return hook

    # Register hooks
    model.model.language_model.get_input_embeddings().register_forward_hook(get_hook('emb_raw'))
    layer.input_layernorm.register_forward_hook(get_hook('x_norm'))
    attn.in_proj_qkv.register_forward_hook(get_hook('qkv_raw'))
    attn.conv1d.register_forward_hook(get_hook('qkv_conv'))
    attn.in_proj_z.register_forward_hook(get_hook('gate_z'))
    attn.in_proj_a.register_forward_hook(get_hook('proj_a'))
    attn.in_proj_b.register_forward_hook(get_hook('proj_b'))
    attn.norm.register_forward_hook(get_hook('rnn_out_normed'))
    attn.register_forward_hook(get_hook('rnn_out_final'))

    input_ids = torch.tensor([[12162]]) 
    with torch.no_grad():
        model(input_ids, use_cache=True)

    os_dir = "parity_dumps"
    os.makedirs(os_dir, exist_ok=True)
    
    for key, tensor in captured.items():
        arr = tensor.cpu().numpy().astype(np.float32).flatten()
        arr.tofile(f"{os_dir}/pt_{key}.bin")
        print(f"✅ Dumped pt_{key}.bin (shape: {tensor.shape}, mean: {arr.mean():.6f}, std: {arr.std():.6f})")

    # Dump conv1d weights for comparison
    conv_w = attn.conv1d.weight.detach().cpu().numpy().astype(np.float32)
    conv_w.tofile(f"{os_dir}/pt_conv1d_w.bin")

if __name__ == "__main__":
    main()
