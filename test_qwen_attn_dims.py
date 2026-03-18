import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import math

sd = load_file('models/qwen3.5-0.8b/model.safetensors-00001-of-00001.safetensors')
p = 'model.language_model.layers.3.self_attn'
q_proj = sd[p+'.q_proj.weight'].float()
k_proj = sd[p+'.k_proj.weight'].float()
v_proj = sd[p+'.v_proj.weight'].float()
o_proj = sd[p+'.o_proj.weight'].float()
q_norm_w = sd[p+'.q_norm.weight'].float()
k_norm_w = sd[p+'.k_norm.weight'].float()

x = torch.randn(1, 1, 1024)

# Projections
q_all = F.linear(x, q_proj)
q = q_all[..., :2048].view(1, 1, 8, 256)
gate = q_all[..., 2048:]

k = F.linear(x, k_proj).view(1, 1, 2, 256)
v = F.linear(x, v_proj).view(1, 1, 2, 256)

# Norms
q_normed = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * q_norm_w
k_normed = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * k_norm_w

print("Success! Dimensions match expected structure.")
