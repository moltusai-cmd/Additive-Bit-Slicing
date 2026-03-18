import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
layer = model.model.layers[3].self_attn
norm = layer.q_norm
weight = norm.weight.float()

x = torch.randn(1, 1, 256)
with torch.no_grad():
    ref = norm(x)
    
    std1 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    std2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + weight)
    
    print(f"Diff Standard: {(ref - std1).abs().max().item()}")
    print(f"Diff 1.0+w: {(ref - std2).abs().max().item()}")
