import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5Config, AutoModelForCausalLM
import os
import json
from safetensors.torch import load_file

# Configuration
model_id = "models/qwen3.5-0.8b"
SAVE_DIR = "qwen_hybrid_g8_blocks"
device = "cuda" if torch.cuda.is_available() else "cpu"

class PentaBitNetLinear(nn.Module):
    """ Implémentation PyTorch optimisée de l'inférence Penta-BitNet (5 couches) """
    def __init__(self, weight_name, orig_linear):
        super().__init__()
        self.weight_name = weight_name
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        
        path = os.path.join(SAVE_DIR, f"{weight_name}.pt")
        if os.path.exists(path):
            data = torch.load(path, map_location="cpu")
            # Stockage en Float16 pour économiser 2x la VRAM
            self.ws = nn.ParameterList([nn.Parameter(w.to(torch.float16), requires_grad=False) for w in data['ws']])
            self.ss = nn.ParameterList([nn.Parameter(s.to(torch.float16), requires_grad=False) for s in data['ss']])
            self.bias = nn.Parameter(data['bias'].to(torch.float16), requires_grad=False) if data['bias'] is not None else None
            self.is_penta = True
            print(f"  ✅ {weight_name} : Penta-BitNet chargé (FP16).")
        else:
            self.weight = nn.Parameter(orig_linear.weight.data.to(torch.float16), requires_grad=False)
            self.bias = nn.Parameter(orig_linear.bias.data.to(torch.float16), requires_grad=False) if orig_linear.bias is not None else None
            self.is_penta = False
            print(f"  ⏳ {weight_name} : Fallback FP16.")

    def forward(self, x):
        x = x.to(torch.float16)
        if self.is_penta:
            # Reconstitution ultra-rapide en FP16
            W = sum(w * s for w, s in zip(self.ws, self.ss))
            return F.linear(x, W.view(self.out_features, self.in_features), self.bias)
        else:
            return F.linear(x, self.weight, self.bias)

def patch_to_penta(model):
    """ Remplace récursivement les couches Linear par PentaBitNetLinear en mode Hybride """
    for n in range(model.config.num_hidden_layers):
        layer = model.model.layers[n]
        
        # 1. Gestion du RNN (GatedDeltaNet) - Si présent
        if hasattr(layer, "linear_attn"):
            prefix = f"B{n}_attn_"
            layer.linear_attn.in_proj_qkv = PentaBitNetLinear(f"{prefix}qkv", layer.linear_attn.in_proj_qkv)
            layer.linear_attn.in_proj_z = PentaBitNetLinear(f"{prefix}z", layer.linear_attn.in_proj_z)
            layer.linear_attn.out_proj = PentaBitNetLinear(f"{prefix}out", layer.linear_attn.out_proj)
        
        # 2. Gestion de la Self-Attention (Standard) - Si présente
        if hasattr(layer, "self_attn"):
            prefix = f"B{n}_attn_"
            layer.self_attn.q_proj = PentaBitNetLinear(f"{prefix}q", layer.self_attn.q_proj)
            layer.self_attn.k_proj = PentaBitNetLinear(f"{prefix}k", layer.self_attn.k_proj)
            layer.self_attn.v_proj = PentaBitNetLinear(f"{prefix}v", layer.self_attn.v_proj)
            layer.self_attn.o_proj = PentaBitNetLinear(f"{prefix}o", layer.self_attn.o_proj)
        
        # 3. Gestion du MLP (Toujours présent)
        prefix = f"B{n}_mlp_"
        layer.mlp.gate_proj = PentaBitNetLinear(f"{prefix}gate", layer.mlp.gate_proj)
        layer.mlp.up_proj = PentaBitNetLinear(f"{prefix}up", layer.mlp.up_proj)
        layer.mlp.down_proj = PentaBitNetLinear(f"{prefix}down", layer.mlp.down_proj)

def main():
    print(f"🥷 NINJA INFERENCE TEST (PyTorch Hybrid) 🥷")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # Chargement config et modèle (Hack remappage inclus)
    with open(os.path.join(model_id, "config.json"), "r") as f:
        cfg_data = json.load(f)
    config = Qwen3_5Config(**cfg_data.get("text_config", cfg_data))
    if not hasattr(config, "pad_token_id"): config.pad_token_id = config.eos_token_id
    
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    # Chargement et remappage manuel
    print("🚀 Chargement des poids originaux...")
    ckpt = load_file(os.path.join(model_id, "model.safetensors-00001-of-00001.safetensors"))
    new_sd = {k.replace("model.language_model.", "model."): v for k, v in ckpt.items()}
    model.load_state_dict(new_sd, strict=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    
    # Application du patch Penta
    print("💎 Application du Patch Penta-BitNet...")
    patch_to_penta(model)
    
    # On force tout le modèle en Float16 (Half) AVANT de l'envoyer sur le GPU
    model.half()
    model.to(device)
    model.eval()
    
    # Test de génération
    prompt = "The capital of france is"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    print(f"\n📝 GENERATION (Prompt: {prompt})")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n🤖 MODEL RESPONSE:\n{response}")

if __name__ == "__main__":
    main()
