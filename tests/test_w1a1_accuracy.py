
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import numpy as np
import struct
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = "models/qwen3.5-0.8b"
nb_file = "qwen3.5-0.8b-w1a8-sweetspot.nb"
NUM_SLICES = 8
GROUP_SIZE = 16

def int8_quantize_a_pro(x):
    scale = x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8) / 127.0
    q = torch.round(x / scale).clamp(-128, 127)
    return q * scale

def main():
    print(f"⚔️ SWEET-SPOT (8x16) ACCURACY TEST ⚔️")
    
    weights_path = os.path.join(model_dir, "model.safetensors-00001-of-00001.safetensors")
    sd = load_file(weights_path)
    W_ref = sd["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].to(torch.float32).to(device)
    out_f, in_f = W_ref.shape
    
    with open(nb_file, "rb") as f:
        f.seek(256)
        M, K = struct.unpack('II', f.read(8))
        W_fused = torch.zeros((M, K), device=device)
        for i in range(NUM_SLICES):
            packed_len = (M * K) // 8
            packed_bytes = f.read(packed_len)
            scales = np.frombuffer(f.read(M * (K // GROUP_SIZE) * 2), dtype=np.float16)
            
            w_bits = np.unpackbits(np.frombuffer(packed_bytes, dtype=np.uint8))[:M*K]
            w_val = torch.from_numpy(w_bits.astype(np.float32)).to(device).view(M, K)
            w_val = torch.where(w_val > 0.5, 1.0, -1.0)
            
            s_val = torch.from_numpy(scales.astype(np.float32)).to(device).view(M, -1)
            W_fused += w_val * s_val.repeat_interleave(GROUP_SIZE, dim=1)

    X = torch.randn(2048, in_f, device=device)
    X_a8 = int8_quantize_a_pro(X)
    
    Y_w1a8 = F.linear(X_a8, W_fused)
    Y_ref = F.linear(X, W_ref)
    
    mse = F.mse_loss(Y_w1a8, Y_ref).item()
    print(f"\n📊 RESULTAT SWEET-SPOT (8x16) :")
    print(f"      MSE [FP32 vs Ninja-8x16] : {mse:.2e}")

if __name__ == "__main__":
    main()
