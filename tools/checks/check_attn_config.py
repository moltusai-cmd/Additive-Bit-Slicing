import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
sd = model.state_dict()
print(f"Q_proj weight: {sd['model.layers.3.self_attn.q_proj.weight'].shape}")
print(f"Q_norm weight: {sd['model.layers.3.self_attn.q_norm.weight'].shape}")
print(f"K_norm weight: {sd['model.layers.3.self_attn.k_norm.weight'].shape}")
