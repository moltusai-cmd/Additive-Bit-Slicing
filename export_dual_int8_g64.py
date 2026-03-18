import torch
import torch.nn as nn
from safetensors.torch import load_file
import struct
import os
import gc
from tqdm import tqdm

SOURCE_DIR = "models/qwen3.5-0.8b"
OUTPUT_FILE = "qwen3.5-0.8b-dual8.nb"
BLOCK_SIZE = 64

def dual_int8_g64_quantize(W):
    out_f, in_f = W.shape
    # Padding K if needed
    if in_f % BLOCK_SIZE != 0:
        pad = BLOCK_SIZE - (in_f % BLOCK_SIZE)
        W = torch.cat([W, torch.zeros(out_f, pad, device=W.device)], dim=1)
        in_f += pad
        
    W_reshaped = W.view(-1, BLOCK_SIZE)
    
    # Layer 1 (Base)
    s1 = W_reshaped.abs().max(dim=-1, keepdim=True).values / 127.0
    s1 = s1.clamp(min=1e-12)
    w1_int8 = torch.round(W_reshaped / s1).clamp(-128, 127).to(torch.int8)
    w1_dq = w1_int8.to(torch.float32) * s1
    
    # Layer 2 (Residue)
    residue = W_reshaped - w1_dq
    s2 = residue.abs().max(dim=-1, keepdim=True).values / 127.0
    s2 = s2.clamp(min=1e-12)
    w2_int8 = torch.round(residue / s2).clamp(-128, 127).to(torch.int8)
    
    return w1_int8.view(-1), s1.view(-1), w2_int8.view(-1), s2.view(-1), out_f, in_f

def main():
    print(f"🛠️ NINJA CONVERTER V13.0 (DUAL-INT8 G64) -> {OUTPUT_FILE} 🛠️")
    
    weights_path = os.path.join(SOURCE_DIR, "model.safetensors-00001-of-00001.safetensors")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(SOURCE_DIR, "model.safetensors")
    
    sd = load_file(weights_path)
    
    with open(OUTPUT_FILE, "wb") as f:
        # Header
        header = bytearray(256)
        struct.pack_into('5s', header, 0, b"NINJA")
        struct.pack_into('I', header, 8, 13) # Version 13
        struct.pack_into('I', header, 12, 1024) # hidden_size
        struct.pack_into('I', header, 16, 24) # num_layers
        struct.pack_into('I', header, 20, 248320) # vocab_size
        f.write(header)

        # 1. Embeddings (keep as FP16)
        emb = sd["model.language_model.embed_tokens.weight"].to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(emb)))
        f.write(emb)

        for n in tqdm(range(24), desc="Processing Layers"):
            prefix = f"model.language_model.layers.{n}"
            
            # Norms (FP16)
            for k in [f"{prefix}.input_layernorm.weight", f"{prefix}.post_attention_layernorm.weight"]:
                norm = sd[k].to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(norm)))
                f.write(norm)

            # Detect if Attention or RNN layer (Qwen 3.5 Hybrid)
            # Layers 3, 7, 11, 15, 19, 23 are standard Attention (n%4 == 3)
            is_attn = (n % 4 == 3)
            f.write(struct.pack('I', 1 if is_attn else 0))

            if is_attn:
                # ATTENTION BLOCKS (Q, K, V, O)
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                    w_key = f"{prefix}.self_attn.{proj}.weight"
                    b_key = f"{prefix}.self_attn.{proj}.bias"
                    W = sd[w_key].to(torch.float32)
                    w1, s1, w2, s2, M, K = dual_int8_g64_quantize(W)
                    
                    f.write(struct.pack('II', M, K))
                    f.write(w1.numpy().tobytes())
                    f.write(s1.to(torch.float16).numpy().tobytes())
                    f.write(w2.numpy().tobytes())
                    f.write(s2.to(torch.float16).numpy().tobytes())
                    
                    # Bias
                    if b_key in sd:
                        bias = sd[b_key].to(torch.float16).numpy().tobytes()
                        f.write(struct.pack('I', len(bias)))
                        f.write(bias)
                    else: f.write(struct.pack('I', 0))
            else:
                # RNN BLOCKS (QKV, Z, A, B, OUT + Conv1d)
                # (Standard RNN Qwen names)
                rnn_projs = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]
                for proj in rnn_projs:
                    w_key = f"{prefix}.linear_attn.{proj}.weight"
                    b_key = f"{prefix}.linear_attn.{proj}.bias"
                    W = sd[w_key].to(torch.float32)
                    w1, s1, w2, s2, M, K = dual_int8_g64_quantize(W)
                    f.write(struct.pack('II', M, K))
                    f.write(w1.numpy().tobytes())
                    f.write(s1.to(torch.float16).numpy().tobytes())
                    f.write(w2.numpy().tobytes())
                    f.write(s2.to(torch.float16).numpy().tobytes())
                    if b_key in sd:
                        bias = sd[b_key].to(torch.float16).numpy().tobytes()
                        f.write(struct.pack('I', len(bias)))
                        f.write(bias)
                    else: f.write(struct.pack('I', 0))
                
                # Conv1d & RNN Norms
                for k in [f"{prefix}.linear_attn.conv1d.weight", f"{prefix}.linear_attn.conv1d.bias", 
                          f"{prefix}.linear_attn.dt_bias", f"{prefix}.linear_attn.norm.weight", 
                          f"{prefix}.linear_attn.A_log"]:
                    if k in sd:
                        data = sd[k].to(torch.float16).numpy().tobytes()
                        f.write(struct.pack('I', len(data)))
                        f.write(data)
                    else: f.write(struct.pack('I', 0))

            # MLP BLOCKS (Gate, Up, Down)
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                w_key = f"{prefix}.mlp.{proj}.weight"
                W = sd[w_key].to(torch.float32)
                w1, s1, w2, s2, M, K = dual_int8_g64_quantize(W)
                f.write(struct.pack('II', M, K))
                f.write(w1.numpy().tobytes())
                f.write(s1.to(torch.float16).numpy().tobytes())
                f.write(w2.numpy().tobytes())
                f.write(s2.to(torch.float16).numpy().tobytes())
                f.write(struct.pack('I', 0)) # MLP usually has no bias

        # 3. Final Norm & LM Head
        ln_f = sd["model.language_model.norm.weight"].to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(ln_f)))
        f.write(ln_f)
        
        lm_head = sd["model.language_model.lm_head.weight"].to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(lm_head)))
        f.write(lm_head)

    print(f"\n✅ SUCCESS : {OUTPUT_FILE} (V13 Dual-INT8) generated.")

if __name__ == "__main__":
    main()
