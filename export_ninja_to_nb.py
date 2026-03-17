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

def pack_weights_tl2(ws, group_size):
    out_f, in_f = ws.shape
    pad_size = (3 - (in_f % 3)) % 3
    if pad_size > 0:
        ws = torch.cat([ws, torch.zeros(out_f, pad_size, device=ws.device)], dim=1)
    w_unsigned = (ws + 1).to(torch.int8)
    w_reshaped = w_unsigned.view(out_f, -1, 3)
    indices = w_reshaped[:, :, 0] * 9 + w_reshaped[:, :, 1] * 3 + w_reshaped[:, :, 2]
    return indices.to(torch.uint8).numpy().tobytes()

def write_tensor(f, name, data_dict):
    ws_list = data_dict['ws']
    ss_list = data_dict['ss']
    bias = data_dict.get('bias')
    g_size = data_dict['group_size']
    f.write(struct.pack('I', len(ws_list)))
    f.write(struct.pack('I', g_size))
    for i in range(len(ws_list)):
        packed_w = pack_weights_tl2(ws_list[i], g_size)
        f.write(struct.pack('I', len(packed_w)))
        f.write(packed_w)
        scales = ss_list[i].flatten().to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(scales)))
        f.write(scales)
    if bias is not None:
        b_bytes = bias.flatten().to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(b_bytes)))
        f.write(b_bytes)
    else:
        f.write(struct.pack('I', 0))

def main():
    print(f"🛠️ NINJA CONVERTER : .pt -> {OUTPUT_FILE} 🛠️")
    if not os.path.exists(SOURCE_DIR): return

    with open(OUTPUT_FILE, "wb") as f:
        # 1. HEADER
        header = bytearray(256)
        struct.pack_into('5s', header, 0, b"NINJA")
        struct.pack_into('I', header, 8, 2)
        struct.pack_into('I', header, 12, HIDDEN_SIZE)
        struct.pack_into('I', header, 16, NUM_LAYERS)
        
        print(f"📦 Loading Model for Embeddings...")
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True, device_map="cpu")
        sd = model.state_dict()
        vocab_size = model.config.vocab_size if hasattr(model.config, 'vocab_size') else model.get_input_embeddings().weight.shape[0]
        struct.pack_into('I', header, 20, vocab_size)
        f.write(header)

        # 2. EMBEDDINGS
        print(f"📦 Extracting Embeddings ({vocab_size} tokens)...")
        emb_weight = model.get_input_embeddings().weight.data.numpy().tobytes()
        f.write(struct.pack('I', len(emb_weight)))
        f.write(emb_weight)
        del model; gc.collect()

        # 3. LAYERS
        for n in range(NUM_LAYERS):
            print(f"📦 Packing Layer {n}...")
            is_attn_layer = (n % 4 == 3)
            
            # Export les 2 RMSNorms
            ln1 = sd.get(f"model.layers.{n}.input_layernorm.weight").to(torch.float16).numpy().tobytes()
            ln2 = sd.get(f"model.layers.{n}.post_attention_layernorm.weight").to(torch.float16).numpy().tobytes()
            f.write(struct.pack('I', len(ln1))); f.write(ln1)
            f.write(struct.pack('I', len(ln2))); f.write(ln2)

            if not is_attn_layer:
                sub_layers = ["attn_qkv", "attn_z", "attn_a", "attn_b", "attn_out_proj"]
                prefix = f"model.layers.{n}.linear_attn.conv1d"
                cw = sd.get(f"{prefix}.weight").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(cw))); f.write(cw)
                cb_tensor = sd.get(f"{prefix}.bias")
                if cb_tensor is not None:
                    cb = cb_tensor.to(torch.float16).numpy().tobytes()
                    f.write(struct.pack('I', len(cb))); f.write(cb)
                else: f.write(struct.pack('I', 0))
                
                dt_bias = sd.get(f"model.layers.{n}.linear_attn.dt_bias")
                if dt_bias is not None:
                    dtb = dt_bias.to(torch.float16).numpy().tobytes()
                    f.write(struct.pack('I', len(dtb))); f.write(dtb)
                else: f.write(struct.pack('I', 0))

                rnn_norm_w = sd.get(f"model.layers.{n}.linear_attn.norm.weight")
                if rnn_norm_w is not None:
                    rnw = rnn_norm_w.to(torch.float16).numpy().tobytes()
                    f.write(struct.pack('I', len(rnw))); f.write(rnw)
                else: f.write(struct.pack('I', 0))

                a_log = sd.get(f"model.layers.{n}.linear_attn.A_log")
                if a_log is not None:
                    alw = a_log.to(torch.float16).numpy().tobytes()
                    f.write(struct.pack('I', len(alw))); f.write(alw)
                else: f.write(struct.pack('I', 0))
                
                # RNN blocks don't have q_norm/k_norm
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
            else:
                sub_layers = ["attn_q", "attn_k", "attn_v", "attn_o"]
                # Skip RNN fields
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
                f.write(struct.pack('I', 0)); f.write(struct.pack('I', 0))
                f.write(struct.pack('I', 0))
                
                # Attention head-wise norms
                qn = sd.get(f"model.layers.{n}.self_attn.q_norm.weight").to(torch.float16).numpy().tobytes()
                kn = sd.get(f"model.layers.{n}.self_attn.k_norm.weight").to(torch.float16).numpy().tobytes()
                f.write(struct.pack('I', len(qn))); f.write(qn)
                f.write(struct.pack('I', len(kn))); f.write(kn)
                
            for sub in sub_layers:
                path = f"{SOURCE_DIR}/B{n}_{sub}.pt"
                if os.path.exists(path):
                    data = torch.load(path, map_location="cpu")
                    write_tensor(f, f"B{n}_{sub}", data)
                else: print(f"  ⚠️ Missing: {path}")

            for sub in ["mlp_gate", "mlp_up", "mlp_down"]:
                path = f"{SOURCE_DIR}/B{n}_{sub}.pt"
                if os.path.exists(path):
                    data = torch.load(path, map_location="cpu")
                    write_tensor(f, f"B{n}_{sub}", data)

        # 4. FINAL NORM & LM HEAD
        print("📦 Exporting Final Norm & LM Head...")
        ln_f_weight = sd.get("model.norm.weight").to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(ln_f_weight))); f.write(ln_f_weight)
        lm_head_weight = sd.get("lm_head.weight").to(torch.float16).numpy().tobytes()
        f.write(struct.pack('I', len(lm_head_weight))); f.write(lm_head_weight)

    print(f"\n✅ SUCCESS : {OUTPUT_FILE} généré.")

if __name__ == "__main__":
    main()
