import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
# l2norm is a utility function in their modeling
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

x = torch.randn(1, 16, 128)
with torch.no_grad():
    ref = l2norm(x)
    
    # 1. Sum based (Standard L2)
    std1 = x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)
    
    # 2. Mean based
    std2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    
    print(f"Diff Sum: {(ref - std1).abs().max().item()}")
    print(f"Diff Mean: {(ref - std2).abs().max().item()}")
