
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = "models/qwen3.5-0.8b"
BLOCK_SIZE = 64 

def int8_block_quantize(W, block_size):
    out_f, in_f = W.shape
    W_reshaped = W.view(-1, block_size)
    scales = W_reshaped.abs().max(dim=-1, keepdim=True).values / 127.0
    scales = scales.clamp(min=1e-12)
    W_int8 = torch.round(W_reshaped / scales).clamp(-128, 127).to(torch.int8)
    W_dequant = (W_int8.to(torch.float32) * scales).view(out_f, in_f)
    return W_int8, scales, W_dequant

def main():
    print(f"🚀 FINAL CHALLENGE : DUAL-INT8 G{BLOCK_SIZE} (Cache-Line Optimized) 🚀")
    
    weights_path = os.path.join(model_dir, "model.safetensors-00001-of-00001.safetensors")
    sd = load_file(weights_path)
    target_key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    W_orig = sd[target_key].to(torch.float32).to(device)
    
    # 1. Base INT8
    W1_int8, s1, W_base = int8_block_quantize(W_orig, BLOCK_SIZE)
    
    # 2. Residue INT8
    residue = W_orig - W_base
    W2_int8, s2, W_residue_quant = int8_block_quantize(residue, BLOCK_SIZE)
    
    # 3. Final
    W_final = W_base + W_residue_quant
    X = torch.randn(2048, W_orig.shape[1], device=device)
    Y_ref = F.linear(X, W_orig)
    Y_final = F.linear(X, W_final)
    mse_final = F.mse_loss(Y_final, Y_ref).item()

    print(f"\n📊 RESULTATS G64 :")
    print(f"      MSE Final          : {mse_final:.2e}")
    print(f"      Taille par poids   : 16 bits + 0.5 bit (scales) = 16.5 bits")
    
    if mse_final <= 1e-08:
        print(f"\n🏆 G64 EST LE GAGNANT : Précision {mse_final:.2e} ! C'est le format idéal.")
    else:
        print(f"\n💡 G64 est à {mse_final:.2e}. On est juste au dessus de la limite.")

if __name__ == "__main__":
    main()
