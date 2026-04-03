import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Patch config
config = AutoConfig.from_pretrained("models/qwen3.5-0.8b")
if hasattr(config, "text_config"):
    # C'est un modèle multimodal déguisé, on extrait la bonne config
    for k, v in config.text_config.items():
        setattr(config, k, v)

# On désactive la génération config pour éviter le crash
config.generation_config = None

model = AutoModelForCausalLM.from_config(config)
layer = model.model.layers[3].self_attn

print(f"Architecture loaded: {layer.__class__.__name__}")
print(f"q_proj out_features: {layer.q_proj.out_features}")
print(f"num_heads: {config.num_attention_heads}")
print(f"head_dim: {config.head_dim}")

