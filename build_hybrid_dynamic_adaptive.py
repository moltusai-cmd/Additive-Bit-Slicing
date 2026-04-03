import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import gc
import json
from tqdm import tqdm
from safetensors.torch import load_file

# Configuration de l'allocateur
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

device = "cuda"
model_id = "models/qwen3.5-0.8b"
SAVE_DIR = "qwen_hybrid_g8_blocks" 
calibration_path = "calibration_data.pt"

@torch.no_grad()
def hyper_ninja_project_data_gpu(W_cpu, group_size, num_layers=5, cycles=30):
    W_gpu = W_cpu.to(device).float()
    out_f, in_f = W_gpu.shape
    num_groups = in_f // group_size
    W_blocks = W_gpu.detach().view(out_f, num_groups, group_size)
    W_qs = [torch.zeros_like(W_blocks) for _ in range(num_layers)]
    scales = [torch.zeros(out_f, num_groups, 1, device=device) for _ in range(num_layers)]
    
    # Vectorisation des facteurs
    factors = torch.linspace(0.4, 4.0, 40, device=device).view(1, 1, 1, 40)
    
    for cycle in range(cycles):
        for i in range(num_layers):
            residual_w = W_blocks.clone()
            for j in range(num_layers):
                if i != j: residual_w -= W_qs[j] * scales[j]
            
            m = residual_w.abs().mean(dim=-1, keepdim=True)
            s_candidates = m.unsqueeze(-1) * factors
            
            # Évaluation par blocs pour éviter l'OOM sur les très grosses couches
            q_candidates = torch.round(residual_w.unsqueeze(-1) / (s_candidates + 1e-8)).clamp(-1, 1)
            errs = ((residual_w.unsqueeze(-1) - s_candidates * q_candidates)**2).mean(dim=-2)
            
            best_idx = errs.argmin(dim=-1, keepdim=True)
            scales[i] = torch.gather(s_candidates.squeeze(-2), -1, best_idx)
            W_qs[i] = torch.round(residual_w / (scales[i] + 1e-8)).clamp(-1, 1)
            
    del W_gpu, W_blocks, factors, residual_w, s_candidates, q_candidates, errs
    torch.cuda.empty_cache()
    return W_qs, scales

def squash_layers_data_gpu(ws, ss, X_gpu, W_target_gpu, group_size):
    out_f, in_f = W_target_gpu.shape
    s_params = [nn.Parameter(s.to(device)) for s in ss]
    fixed_ws = [w.to(device) for w in ws]
    
    optimizer = torch.optim.Adam(s_params, lr=1e-3)
    
    # On calcule la cible d'activation une seule fois
    with torch.no_grad():
        target_act = F.linear(X_gpu, W_target_gpu)
    
    for _ in range(40):
        optimizer.zero_grad()
        # Calcul de la sortie cumulée
        W_sum = sum(w * s for w, s in zip(fixed_ws, s_params))
        current_act = F.linear(X_gpu, W_sum.view(out_f, in_f))
        loss = F.mse_loss(current_act, target_act)
        loss.backward()
        optimizer.step()
        
    res_ss = [s.detach().cpu() for s in s_params]
    res_ws = [w.cpu() for w in fixed_ws]
    
    del s_params, fixed_ws, target_act, current_act, loss, optimizer
    torch.cuda.empty_cache()
    return res_ws, res_ss

def forge_layer_ultra(W_cpu, X_cpu, group_size, num_layers):
    X_gpu = X_cpu.to(device).float()
    W_target_gpu = W_cpu.to(device).float()
    
    # Phase 1: GPU (Vectorized Analytical)
    ws_ninja, ss_ninja = hyper_ninja_project_data_gpu(W_cpu, group_size, num_layers)
    
    # Phase 2: GPU (Adam Squash)
    ws_final, ss_final = squash_layers_data_gpu(ws_ninja, ss_ninja, X_gpu, W_target_gpu, group_size)
    
    del X_gpu, W_target_gpu; torch.cuda.empty_cache()
    return ws_final, ss_final

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    print("💎 QWEN 3.5 G8-ULTRA FORGE (Penta-BitNet 5-Layers) 💎")
    
    with open(os.path.join(model_id, "config.json"), "r") as f:
        config_data = json.load(f)
    text_cfg = config_data.get("text_config", config_data)
    num_hidden_layers = text_cfg.get("num_hidden_layers", 24)
    
    print("🚀 Chargement des poids sur CPU...")
    checkpoint_path = os.path.join(model_id, "model.safetensors-00001-of-00001.safetensors")
    state_dict = load_file(checkpoint_path, device="cpu")
    sd = {k.replace("model.language_model.", "model."): v for k, v in state_dict.items()}
    del state_dict; gc.collect()

    print(f"📊 VRAM totale : {torch.cuda.get_device_properties(0).total_memory/1024**2:.0f} MB")
    print(f"📊 VRAM allouée : {torch.cuda.memory_allocated()/1024**2:.0f} MB")

    print("🥣 Préparation des activations...")
    tokens_raw = torch.load(calibration_path).cpu()
    emb_w = sd.get("model.embed_tokens.weight").to(device)
    with torch.no_grad():
        # Utilisation de 128 échantillons pour éviter l'explosion de VRAM sur les couches larges
        soup_val = F.embedding(tokens_raw[:128].to(device), emb_w).detach().cpu()
    del emb_w; torch.cuda.empty_cache(); gc.collect()

    forge_tasks = []
    for n in range(num_hidden_layers):
        prefix = f"model.layers.{n}."
        keys = [
            (f"B{n}_attn_qkv", f"{prefix}linear_attn.in_proj_qkv.weight"),
            (f"B{n}_attn_z", f"{prefix}linear_attn.in_proj_z.weight"),
            (f"B{n}_attn_out", f"{prefix}linear_attn.out_proj.weight"),
            (f"B{n}_attn_q", f"{prefix}self_attn.q_proj.weight"),
            (f"B{n}_attn_k", f"{prefix}self_attn.k_proj.weight"),
            (f"B{n}_attn_v", f"{prefix}self_attn.v_proj.weight"),
            (f"B{n}_attn_o", f"{prefix}self_attn.o_proj.weight"),
            (f"B{n}_mlp_gate", f"{prefix}mlp.gate_proj.weight"),
            (f"B{n}_mlp_up", f"{prefix}mlp.up_proj.weight"),
            (f"B{n}_mlp_down", f"{prefix}mlp.down_proj.weight"),
        ]
        forge_tasks.extend(keys)

    for save_name, weight_key in tqdm(forge_tasks, desc="Ultra-Forging"):
        save_path = f"{SAVE_DIR}/{save_name}.pt"
        if os.path.exists(save_path): continue
        
        W_orig = sd.get(weight_key)
        if W_orig is None: continue
        
        # On affiche la VRAM au début de chaque tâche pour debug
        if "B0" in save_name:
            print(f"   [Debug] VRAM avant {save_name} : {torch.cuda.memory_allocated()/1024**2:.0f} MB")
        
        g_size = 8 if "attn_qkv" in save_name else (16 if "attn_" in save_name else 32)
        in_f = W_orig.shape[1]
        X_task = soup_val if in_f == soup_val.shape[-1] else torch.randn(256, in_f).detach()
        ws, ss = forge_layer_ultra(W_orig, X_task, g_size, 5)
        
        bias = sd.get(weight_key.replace(".weight", ".bias"))
        torch.save({
            'ws': [w.to(torch.int8) for w in ws], 
            'ss': [s.to(torch.float16) for s in ss], 
            'bias': bias.half() if bias is not None else None,
            'group_size': g_size
        }, save_path)
        
        del W_orig, ws, ss; gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
