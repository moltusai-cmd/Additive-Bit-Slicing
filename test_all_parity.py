import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import os
import numpy as np

def main():
    print("📦 Dumping Full Projections Reference (Token 0)...")
    model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", torch_dtype=torch.float32, trust_remote_code=True)
    layer = model.model.layers[0].linear_attn
    
    x_np = np.fromfile("parity_x_norm.bin", dtype=np.float32).reshape(1, 1, 1024)
    x = torch.from_numpy(x_np)
    
    with torch.no_grad():
        qkv = layer.in_proj_qkv(x)
        z = layer.in_proj_z(x)
        b = layer.in_proj_b(x)
        a = layer.in_proj_a(x)
        
        qkv[0, 0].numpy().tofile("parity_qkv.bin")
        z[0, 0].numpy().tofile("parity_z.bin")
        b[0, 0].numpy().tofile("parity_gate_b.bin")
        a[0, 0].numpy().tofile("parity_gate_a.bin")
        
        print(f"✅ Projections dumped. qkv[0]={qkv[0,0,0].item()}, z[0]={z[0,0,0].item()}, b[0]={b[0,0,0].item()}, a[0]={a[0,0,0].item()}")

if __name__ == "__main__":
    main()
