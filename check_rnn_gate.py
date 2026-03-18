import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", trust_remote_code=True)
layer = model.model.layers[0].linear_attn

x = torch.randn(1, 1, 1024)
with torch.no_grad():
    # Capture how it computes beta
    # We can't easily hook the scan, but we can check the code or try parity
    
    # In GatedDeltaNet paper and usually FLA:
    # beta is sigmoid(gate_b)
    # g is exp(-exp(a_log) * softplus(gate_a + dt_bias))
    
    print(f"A_log: {layer.A_log.float().mean().item()}")
    print(f"dt_bias: {layer.dt_bias.float().mean().item()}")
