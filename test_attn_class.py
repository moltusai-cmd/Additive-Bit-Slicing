import json
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

with open('models/qwen3.5-0.8b/config.json') as f:
    conf_dict = json.load(f)

# Qwen2VL-style config?
if "text_config" in conf_dict:
    conf_dict = conf_dict["text_config"]

config = Qwen2Config(**conf_dict)
model = Qwen2Model(config)

layer = model.layers[3].self_attn
print(layer.__class__.__name__)
print(f"q_proj out: {layer.q_proj.out_features}")
print(f"num_heads: {layer.num_heads}")
print(f"head_dim: {layer.head_dim}")
print(f"Total Q dim expected: {layer.num_heads * layer.head_dim}")

