import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
import os
import struct
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = "models/qwen3.5-0.8b"
OUTPUT_FILE = "qwen3.5-0.8b-w1a8-ninja-full.nb"
NUM_SLICES = 8
GROUP_SIZE = 16

def forge_w1a8_ninja_block(W_target, cycles=100):
    out_f, in_f = W_target.shape
    W_blocks = W_target.view(out_f, -1, GROUP_SIZE)
    qs = [torch.where(torch.randn_like(W_blocks) >= 0, 1.0, -1.0) for _ in range(NUM_SLICES)]
    ss = [torch.zeros(out_f, W_blocks.shape[1], 1, device=device) for _ in range(NUM_SLICES)]
    for c in range(cycles):
        for i in range(NUM_SLICES):
            res = W_blocks.clone()
            for j in range(NUM_SLICES):
                if i != j: res -= qs[j] * ss[j]
            qs[i] = torch.where(res >= 0, 1.0, -1.0)
            ss[i] = (res * qs[i]).sum(dim=-1, keepdim=True) / (qs[i]**2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return qs, ss

def write_tiled_w1a8(f, W):
    out_f, in_f = W.shape
    num_groups = in_f // GROUP_SIZE
    qs, ss = forge_w1a8_ninja_block(W)
    f.write(struct.pack('II', out_f, in_f))
    Q = torch.stack([(q >= 0).to(torch.uint8) for q in qs])
    pweights = torch.zeros((out_f, num_groups, GROUP_SIZE), dtype=torch.uint8, device=device)
    for s in range(NUM_SLICES):
        pweights |= (Q[s] << s)
    S = torch.stack([s.squeeze(-1) for s in ss]).permute(1, 2, 0).to(torch.float16).contiguous()
    S_bytes = S.view(torch.uint8)
    golden_blocks = torch.cat([pweights, S_bytes], dim=-1)
    f.write(golden_blocks.cpu().numpy().tobytes())

def main():
    print(f"🚀 FINAL TURBO-FORGE V17.2 -> {OUTPUT_FILE} 🚀")
    weights_path = "models/qwen3.5-0.8b/model.safetensors-00001-of-00001.safetensors"
    sd = load_file(weights_path)
    
    with open(OUTPUT_FILE, "wb") as f:
        # Header V17
        header = bytearray(256)
        struct.pack_into('4s', header, 0, b"W1A8")
        struct.pack_into('I', header, 8, 17)
        struct.pack_into('I', header, 12, 1024)
        struct.pack_into('I', header, 16, 24)
        f.write(header)

        # 1. Embeddings
        print("⚡ Forging Embeddings...")
        emb_key = "model.language_model.embed_tokens.weight"
        emb = sd[emb_key].to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(emb)))
        f.write(emb)

        # 2. Layers
        for n in range(24):
            print(f"\n⚡ Layer {n}/24...")
            prefix = f"model.language_model.layers.{n}"
            
            for k in [f"{prefix}.input_layernorm.weight", f"{prefix}.post_attention_layernorm.weight"]:
                norm = sd[k].to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(norm)))
                f.write(norm)

            is_attn = (n % 4 == 3)
            f.write(struct.pack('I', 1 if is_attn else 0))

            if is_attn:
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                    print(f"   -> {proj}")
                    W = sd[f"{prefix}.self_attn.{proj}.weight"].to(device).float()
                    write_tiled_w1a8(f, W)
                    f.write(struct.pack('I', 0))
                
                for k in [f"{prefix}.self_attn.q_norm.weight", f"{prefix}.self_attn.k_norm.weight"]:
                    if k in sd:
                        data = sd[k].to(torch.float16).numpy().tobytes()
                        f.write(struct.pack('I', len(data)))
                        f.write(data)
                    else: f.write(struct.pack('I', 0))
            else:
                for proj in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]:
                    print(f"   -> {proj}")
                    W = sd[f"{prefix}.linear_attn.{proj}.weight"].to(device).float()
                    write_tiled_w1a8(f, W)
                    f.write(struct.pack('I', 0))
                for k in [f"{prefix}.linear_attn.conv1d.weight", f"{prefix}.linear_attn.conv1d.bias", 
                          f"{prefix}.linear_attn.dt_bias", f"{prefix}.linear_attn.norm.weight", 
                          f"{prefix}.linear_attn.A_log"]:
                    if k in sd:
                        data = sd[k].to(torch.float16).numpy().tobytes()
                        f.write(struct.pack('I', len(data)))
                        f.write(data)
                    else: f.write(struct.pack('I', 0))

            for proj in ["gate_proj", "up_proj", "down_proj"]:
                print(f"   -> {proj}")
                W = sd[f"{prefix}.mlp.{proj}.weight"].to(device).float()
                write_tiled_w1a8(f, W)
                f.write(struct.pack('I', 0))

        # 3. Final Norm
        print("\n⚡ Final Norm...")
        fn_key = "model.language_model.norm.weight"
        fnorm = sd[fn_key].to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(fnorm)))
        f.write(fnorm)

        # 4. Final LM_Head (tied to embeddings)
        print("⚡ Forging LM_Head (Tied)...")
        W_head = sd[emb_key].to(device).float() # On utilise les embeddings comme LM_Head
        write_tiled_w1a8(f, W_head)

    print(f"\n✅ EXPORTATION TOTALE RÉUSSIE : {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
