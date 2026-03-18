import torch
import numpy as np
import os
import struct
import gc
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoConfig

SOURCE_DIR = "qwen_hybrid_g8_blocks"
OUTPUT_FILE = "qwen3.5-0.8b-ninja.nb"
model_id = "models/qwen3.5-0.8b"

NUM_LAYERS = 24
HIDDEN_SIZE = 1024

def pack_weights_2bit(ws):
    # ws: (M, K)
    M, K = ws.shape
    # Padding for 2-bit SIMD (multiple of 32 for AVX2)
    K_padded = ((K + 31) // 32) * 32
    pad_size = K_padded - K
    if pad_size > 0:
        ws = torch.cat([ws, torch.zeros(M, pad_size, device=ws.device)], dim=1)
    
    # Ternary {-1, 0, 1} -> {0, 1, 2}
    w_unsigned = (ws + 1).to(torch.uint8)
    
    # Pack 4 weights into 1 byte: [w3 w2 w1 w0]
    w_reshaped = w_unsigned.view(M, -1, 4)
    packed = (w_reshaped[:, :, 3] << 6) | \
             (w_reshaped[:, :, 2] << 4) | \
             (w_reshaped[:, :, 1] << 2) | \
             (w_reshaped[:, :, 0])
             
    return packed.to(torch.uint8).numpy().tobytes(), K_padded

def write_tensor(f, name, data_dict):
    ws_list = data_dict['ws']
    ss_list = data_dict['ss']
    bias = data_dict.get('bias')
    g_size = data_dict['group_size']
    f.write(struct.pack('I', len(ws_list))) 
    f.write(struct.pack('I', g_size))        
    for i in range(len(ws_list)):
        M, K = ws_list[i].shape
        packed_w, K_padded = pack_weights_2bit(ws_list[i])
        f.write(struct.pack('I', M))
        f.write(struct.pack('I', K_padded))
        f.write(struct.pack('I', len(packed_w)))
        f.write(packed_w)
        scales = ss_list[i].flatten().to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(scales)))
        f.write(scales)
    if bias is not None:
        b_bytes = bias.flatten().to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(b_bytes)))
        f.write(b_bytes)
    else: f.write(struct.pack('I', 0))

def main():
    print(f"🛠️ NINJA CONVERTER V4.0 (2-BIT PACKING) -> {OUTPUT_FILE} 🛠️")
    if not os.path.exists(SOURCE_DIR): return
    with open(OUTPUT_FILE, "wb") as f:
        header = bytearray(256)
        struct.pack_into('5s', header, 0, b"NINJA")
        struct.pack_into('I', header, 8, 4) # Version 4
        struct.pack_into('I', header, 12, HIDDEN_SIZE)
        struct.pack_into('I', header, 16, NUM_LAYERS)
        struct.pack_into('I', header, 20, 248320)
        f.write(header)

        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True, device_map="cpu")
        sd = model.state_dict()
        emb_weight = model.get_input_embeddings().weight.data.numpy().tobytes()
        f.write(struct.pack('I', len(emb_weight)))
        f.write(emb_weight)
        del model; gc.collect()

        for n in range(NUM_LAYERS):
            is_attn_layer = (n % 4 == 3)
            ln1 = sd.get(f"model.layers.{n}.input_layernorm.weight").to(torch.float16).numpy().tobytes()
            ln2 = sd.get(f"model.layers.{n}.post_attention_layernorm.weight").to(torch.float16).numpy().tobytes()
            f.write(struct.pack('I', len(ln1))); f.write(ln1)
            f.write(struct.pack('I', len(ln2))); f.write(ln2)

            if not is_attn_layer:
                sub_layers = ["attn_qkv", "attn_z", "attn_b", "attn_a", "attn_out_proj"]
                prefix = f"model.layers.{n}.linear_attn.conv1d"
                cw = sd.get(f"{prefix}.weight").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(cw))); f.write(cw)
                cb_tensor = sd.get(f"{prefix}.bias")
                cb = cb_tensor.to(torch.float16).numpy().tobytes() if cb_tensor is not None else b""
                f.write(struct.pack('I', len(cb))); f.write(cb)
                dt_bias = sd.get(f"model.layers.{n}.linear_attn.dt_bias")
                dtb = dt_bias.to(torch.float16).numpy().tobytes() if dt_bias is not None else b""
                f.write(struct.pack('I', len(dtb))); f.write(dtb)
                rnw = sd.get(f"model.layers.{n}.linear_attn.norm.weight").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(rnw))); f.write(rnw)
                alw = sd.get(f"model.layers.{n}.linear_attn.A_log").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(alw))); f.write(alw)
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
            else:
                sub_layers = ["attn_q", "attn_k", "attn_v", "attn_o"]
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
                f.write(struct.pack('I', 0))
                qn = sd.get(f"model.layers.{n}.self_attn.q_norm.weight").to(torch.float16).numpy().tobytes()
                kn = sd.get(f"model.layers.{n}.self_attn.k_norm.weight").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(qn))); f.write(qn)
                f.write(struct.pack('I', len(kn))); f.write(kn)
                
            for sub in sub_layers:
                path = f"{SOURCE_DIR}/B{n}_{sub}.pt"
                if os.path.exists(path):
                    data = torch.load(path, map_location="cpu")
                    write_tensor(f, f"B{n}_{sub}", data)
                else: f.write(struct.pack('I', 0))

            for sub in ["mlp_gate", "mlp_up", "mlp_down"]:
                path = f"{SOURCE_DIR}/B{n}_{sub}.pt"
                if os.path.exists(path):
                    data = torch.load(path, map_location="cpu")
                    write_tensor(f, f"B{n}_{sub}", data)
                else: f.write(struct.pack('I', 0))

        ln_f_weight = sd.get("model.norm.weight").to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(ln_f_weight))); f.write(ln_f_weight)
        lm_head_weight = sd.get("lm_head.weight").to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(lm_head_weight))); f.write(lm_head_weight)

    print(f"\n✅ SUCCESS : {OUTPUT_FILE} (V4 2-Bit) généré.")

if __name__ == "__main__":
    main()
