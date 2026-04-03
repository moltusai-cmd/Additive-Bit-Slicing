import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import os
import numpy as np

model_id = "models/qwen3.5-0.8b"
SOURCE_DIR = "qwen_hybrid_g8_blocks"

class BitNetLayerSim(nn.Module):
    def __init__(self, pt_path):
        super().__init__()
        data = torch.load(pt_path, map_location="cpu")
        self.ws = [w.float() for w in data['ws']]
        self.ss = [s.float() for s in data['ss']]
        self.bias = data['bias'].float() if data['bias'] is not None else None
        self.group_size = data['group_size']
    def forward(self, x):
        wf = sum(w * s.repeat_interleave(self.group_size, dim=1) for w, s in zip(self.ws, self.ss))
        return F.linear(x, wf, self.bias)

def main():
    print("📦 Dumping Full Model Parity Data (Token 1)...")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=True)
    
    n = 3
    layer3 = model.model.layers[n]
    layer3.self_attn.q_proj = BitNetLayerSim(f"{SOURCE_DIR}/B3_attn_q.pt")
    layer3.self_attn.k_proj = BitNetLayerSim(f"{SOURCE_DIR}/B3_attn_k.pt")
    layer3.self_attn.v_proj = BitNetLayerSim(f"{SOURCE_DIR}/B3_attn_v.pt")
    layer3.self_attn.o_proj = BitNetLayerSim(f"{SOURCE_DIR}/B3_attn_o.pt")

    input_ids = torch.tensor([[12162, 5028]]) 
    
    with torch.no_grad():
        outputs = model(input_ids[:, 0:1], use_cache=True)
        past_key_values = outputs.past_key_values
        
        captured = {}
        def get_hook(name):
            def hook(module, input, output):
                captured[name] = output
            return hook
            
        h1 = layer3.input_layernorm.register_forward_hook(get_hook('x_norm'))
        h2 = layer3.self_attn.q_proj.register_forward_hook(get_hook('q_raw'))
        h3 = layer3.self_attn.k_proj.register_forward_hook(get_hook('k_raw'))
        h4 = layer3.self_attn.q_norm.register_forward_hook(get_hook('q_normed'))
        h5 = layer3.self_attn.k_norm.register_forward_hook(get_hook('k_normed'))
        
        model(input_ids[:, 1:2], past_key_values=past_key_values)
        
        h1.remove(); h2.remove(); h3.remove(); h4.remove(); h5.remove()

        captured['x_norm'][0].detach().numpy().tofile("parity_attn_x_norm.bin")
        captured['q_raw'][0].detach().numpy().tofile("parity_attn_q_unnorm.bin")
        captured['k_raw'][0].detach().numpy().tofile("parity_attn_k_unnorm.bin")
        
        # Save first 2 heads of normed Q/K
        q_normed = captured['q_normed'][0, 0, :256]
        k_normed = captured['k_normed'][0, 0, :256]
        q_normed.detach().numpy().tofile("parity_attn_q_normed.bin")
        k_normed.detach().numpy().tofile("parity_attn_k_normed.bin")
        
        # Check first head norm manual
        q_head0 = captured['q_raw'][0, 0, :128].float()
        ss = q_head0.pow(2).mean()
        inv_std = torch.rsqrt(ss + 1e-5)
        print(f"Python Q Head 0: ss={ss.item()}, inv_std={inv_std.item()}")
        
        k_head0 = captured['k_raw'][0, 0, :128].float()
        ss_k = k_head0.pow(2).mean()
        inv_std_k = torch.rsqrt(ss_k + 1e-5)
        print(f"Python K Head 0: ss={ss_k.item()}, inv_std={inv_std_k.item()}")
        
        print("  ✅ All parity binaries saved.")

if __name__ == "__main__":
    main()
