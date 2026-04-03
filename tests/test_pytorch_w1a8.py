import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import os

# Configuration
model_id = "models/qwen3.5-0.8b"
device = "cuda" if torch.cuda.is_available() else "cpu"

class W1A8Linear(nn.Module):
    """ Simulation PyTorch d'une couche BitNet W1A8 """
    def __init__(self, weight, bias=None):
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.register_buffer('weight_orig', weight.detach())
        self.bias = nn.Parameter(bias.detach()) if bias is not None else None
        
    def forward(self, x):
        # 1. Quantification des activations (A8)
        # On simule le scaling dynamique par ligne (per-token)
        x_norm = x.abs().max(dim=-1, keepdim=True)[0] + 1e-8
        x_q = torch.round(x / x_norm * 127).clamp(-128, 127)
        x_dequant = x_q * x_norm / 127
        
        # 2. Quantification des poids (W1 - Ternaire)
        # On simule le scaling BitNet 1.58
        s = self.weight_orig.abs().mean()
        w_q = torch.round(self.weight_orig / (s + 1e-8)).clamp(-1, 1)
        w_dequant = w_q * s
        
        # 3. Calcul linéaire
        return F.linear(x_dequant, w_dequant, self.bias)

def patch_model_to_w1a8(model):
    """ Remplace récursivement toutes les couches Linear par W1A8Linear """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            # On ignore les couches cruciales comme l'embedding et le head final si besoin
            if "lm_head" in name: continue
            setattr(model, name, W1A8Linear(module.weight, module.bias))
        else:
            patch_model_to_w1a8(module)

import json
from transformers import Qwen3_5Config

from safetensors.torch import load_file

def main():
    print(f"🚀 Chargement du modèle {model_id} (Remapping des poids)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # HACK: Chargement manuel de la config
    with open(os.path.join(model_id, "config.json"), "r") as f:
        config_data = json.load(f)
    
    # On crée une config texte propre à partir de text_config
    text_cfg = config_data.get("text_config", config_data)
    if "pad_token_id" not in text_cfg:
        text_cfg["pad_token_id"] = text_cfg.get("eos_token_id", 0)
    config = Qwen3_5Config(**text_cfg)
    
    # Initialisation du modèle vide
    model_fp32 = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    # Chargement manuel des poids
    checkpoint_path = os.path.join(model_id, "model.safetensors-00001-of-00001.safetensors")
    state_dict = load_file(checkpoint_path)
    
    # Nettoyage des clés : model.language_model.layers -> model.layers
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("model.language_model.", "model.")
        new_state_dict[new_key] = v
        
    print(f"🔧 Remappage de {len(new_state_dict)} tenseurs...")
    expected_keys = set(model_fp32.state_dict().keys())
    remapped_keys = set(new_state_dict.keys())
    
    print(f"   - Exemples attendus : {list(expected_keys)[:5]}")
    print(f"   - Exemples remappés : {list(remapped_keys)[:5]}")
    
    res = model_fp32.load_state_dict(new_state_dict, strict=False)
    print(f"   - Missing keys     : {len(res.missing_keys)}")
    print(f"   - Unexpected keys  : {len(res.unexpected_keys)}")
    
    # Correction cruciale : Partager les poids pour le lm_head (Tied Embeddings)
    if "lm_head.weight" in res.missing_keys:
        print("   🔗 Tying lm_head.weight to embed_tokens.weight...")
        model_fp32.lm_head.weight = model_fp32.model.embed_tokens.weight
    
    model_fp32.to(device)
    model_fp32.eval()

    # On clone le modèle pour la version W1A8
    print("💎 Création du simulateur W1A8 (Poids Ternaires + Activations 8-bit)...")
    import copy
    model_w1a8 = copy.deepcopy(model_fp32)
    patch_model_to_w1a8(model_w1a8.model)
    model_w1a8.eval()

    # Test sur une phrase complexe (notre soupe)
    input_text = "The quick brown fox jumps over the lazy dog. def factorial(n): return 1 if n == 0 else n * factorial(n-1)"
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    with torch.no_grad():
        out_fp32 = model_fp32(**inputs).logits
        out_w1a8 = model_w1a8(**inputs).logits

    # Métriques
    mse = F.mse_loss(out_fp32, out_w1a8).item()
    cosine_sim = F.cosine_similarity(out_fp32.flatten(), out_w1a8.flatten(), dim=0).item()

    print(f"\n📊 RÉSULTATS DE SIMULATION :")
    print(f"   - MSE Loss (FP32 vs W1A8) : {mse:.6f}")
    print(f"   - Cosine Similarity       : {cosine_sim:.6f}")
    
    if cosine_sim > 0.95:
        print("\n✅ PRÉCISION EXCELLENTE : Le passage au W1A8 est quasi-transparent.")
    elif cosine_sim > 0.85:
        print("\n⚠️ PRÉCISION CORRECTE : On commence à voir du bruit de quantification.")
    else:
        print("\n❌ PRÉCISION FAIBLE : Le modèle W1A8 dévie trop du FP32.")

if __name__ == "__main__":
    main()
