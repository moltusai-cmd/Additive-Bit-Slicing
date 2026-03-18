import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
layer = model.model.layers[0].linear_attn

print(f"in_proj_qkv: {layer.in_proj_qkv}")
print(f"in_proj_z:   {layer.in_proj_z}")
print(f"in_proj_a:   {layer.in_proj_a}")
print(f"in_proj_b:   {layer.in_proj_b}")
print(f"out_proj:    {layer.out_proj}")
