import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
norm = model.model.layers[0].linear_attn.norm
weight = norm.weight.float()

x = torch.randn(1, 16, 128)
gate = torch.randn(1, 16, 128)
with torch.no_grad():
    ref = norm(x, gate=gate)
    
    std1 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    std1_gated = std1 * torch.nn.functional.silu(gate)
    print(f"Diff Standard: {(ref - std1_gated).abs().max().item()}")
    
    std2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + weight)
    std2_gated = std2 * torch.nn.functional.silu(gate)
    print(f"Diff 1.0+w: {(ref - std2_gated).abs().max().item()}")
