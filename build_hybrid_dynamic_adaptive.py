import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoConfig
import os
import gc
from tqdm import tqdm

# Configuration de l'allocateur
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

device = "cuda"
model_id = "models/qwen3.5-0.8b"
SAVE_DIR = "qwen_hybrid_g8_blocks" # Nouveau dossier pour cette architecture
calibration_path = "calibration_data.pt"

class TernarySTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.round(x.clamp(-1, 1))
    @staticmethod
    def backward(ctx, grad_output): return grad_output

def ternary_quant(x): return TernarySTE.apply(x)

def hyper_ninja_project_data(W, group_size, num_layers=5, cycles=30):
    """ Ninja Forge analytique assistée par les données """
    out_f, in_f = W.shape
    num_groups = in_f // group_size
    W_blocks = W.detach().view(out_f, num_groups, group_size)
    W_qs = [torch.zeros_like(W_blocks) for _ in range(num_layers)]
    scales = [torch.zeros(out_f, num_groups, 1, device=device) for _ in range(num_layers)]
    
    for cycle in range(cycles):
        for i in range(num_layers):
            residual_w = W_blocks.clone()
            for j in range(num_layers):
                if i != j: residual_w -= W_qs[j] * scales[j]
            
            m = residual_w.abs().mean(dim=-1, keepdim=True)
            best_s = m
            best_err = torch.full_like(m, float('inf'))
            for factor in torch.linspace(0.4, 3.2, 45, device=device):
                cur_s = m * factor
                cur_q = torch.round(residual_w / (cur_s + 1e-8)).clamp(-1, 1)
                err = ((residual_w - cur_s * cur_q)**2).mean(dim=-1, keepdim=True)
                mask = err < best_err
                best_s = torch.where(mask, cur_s, best_s); best_err = torch.where(mask, err, best_err)
            
            scales[i] = best_s
            W_qs[i] = torch.round(residual_w / (scales[i] + 1e-8)).clamp(-1, 1)
            num = (residual_w * W_qs[i]).sum(dim=-1, keepdim=True)
            den = (W_qs[i]**2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            scales[i] = num / den
            
    return [q.view(out_f, in_f).cpu() for q in W_qs], [s.view(out_f, -1).cpu() for s in scales]

def squash_layers_data(ws, ss, X, target_w, group_size):
    """ Squash I2_S avec polissage d'activation """
    out_f, in_f = ws[0].shape
    wf = sum(ternary_quant(w.to(device)) * s.to(device).repeat_interleave(group_size, dim=1) for w, s in zip(ws, ss))
    
    wf_blocks = wf.view(out_f, -1, group_size)
    m = wf_blocks.abs().mean(dim=-1, keepdim=True)
    best_s = m
    best_err = torch.full_like(m, float('inf'))
    for factor in torch.linspace(0.4, 3.5, 60, device=device):
        cur_s = m * factor
        cur_q = torch.round(wf_blocks / (cur_s + 1e-8)).clamp(-1, 1)
        err = ((wf_blocks - cur_s * cur_q)**2).mean(dim=-1, keepdim=True)
        mask = err < best_err
        best_s = torch.where(mask, cur_s, best_s); best_err = torch.where(mask, err, best_err)
    
    final_q = torch.round(wf_blocks / (best_s + 1e-8)).clamp(-1, 1)
    s_param = nn.Parameter(best_s.view(out_f, -1))
    opt = torch.optim.AdamW([s_param], lr=1e-3)
    target_act = F.linear(X, target_w).detach()
    for _ in range(80):
        opt.zero_grad()
        loss = F.mse_loss(F.linear(X, final_q.view(out_f, in_f) * s_param.repeat_interleave(group_size, dim=1)), target_act)
        loss.backward(); opt.step()
    return final_q.view(out_f, in_f).cpu(), s_param.detach().cpu()

def forge_layer_ultra(W_orig_cpu, bias_orig_cpu, X, group_size, max_layers=3, target_mse=1.5e-7):
    fixed_ws, fixed_ss = [], []
    W_gpu = W_orig_cpu.to(device)
    target_val = F.linear(X, W_gpu).detach()
    if bias_orig_cpu is not None: target_val += bias_orig_cpu.to(device)
    
    for i in range(1, max_layers + 1):
        W_fused_fixed = sum(fw.to(device) * fs.to(device).repeat_interleave(group_size, dim=1) for fw, fs in zip(fixed_ws, fixed_ss)) if i > 1 else 0
        W_residue = W_gpu - W_fused_fixed
        
        ws_ninja_cpu, ss_ninja_cpu = hyper_ninja_project_data(W_residue, group_size, num_layers=5, cycles=35)
        w_sq_cpu, s_sq_cpu = squash_layers_data(ws_ninja_cpu, ss_ninja_cpu, X, W_residue, group_size)
        fixed_ws.append(w_sq_cpu); fixed_ss.append(s_sq_cpu)
        
        ss_params = [nn.Parameter(s.to(device)) for s in fixed_ss]
        opt_global = torch.optim.AdamW(ss_params, lr=1e-3)
        for _ in range(150):
            opt_global.zero_grad()
            W_all = sum(fw.to(device) * fs.repeat_interleave(group_size, dim=1) for fw, fs in zip(fixed_ws, ss_params))
            loss = F.mse_loss(F.linear(X, W_all) + (bias_orig_cpu.to(device) if bias_orig_cpu is not None else 0), target_val)
            loss.backward(); opt_global.step()
        fixed_ss = [s.detach().cpu() for s in ss_params]
        
        with torch.no_grad():
            W_final = sum(fw.to(device) * fs.to(device).repeat_interleave(group_size, dim=1) for fw, fs in zip(fixed_ws, fixed_ss))
            mse = F.mse_loss(F.linear(X, W_final) + (bias_orig_cpu.to(device) if bias_orig_cpu is not None else 0), target_val).item()
        
        print(f"      Phase {i} | MSE: {mse:.2e}")
        if mse <= target_mse:
            print(f"      ✅ Cible atteinte.")
            break
        torch.cuda.empty_cache()
            
    return fixed_ws, fixed_ss

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    print("💎 QWEN 3.5 G8-ULTRA FORGE (3 Layers Optimized) 💎")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=True, device_map="cpu")
    tokens_raw = torch.load(calibration_path).cpu()
    with torch.no_grad():
        soup_512 = model.get_input_embeddings()(tokens_raw[:512]).to(device).detach()
    
    sd = model.state_dict()
    num_layers = model.config.num_hidden_layers
    del model; gc.collect()

    forge_tasks = []
    for n in range(num_layers):
        # RNN
        prefix = f"{n}.linear_attn."
        for sub in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]:
            forge_tasks.append((f"B{n}_attn_{sub.replace('in_proj_', '')}", f"{prefix}{sub}.weight"))
        # Attention
        prefix = f"{n}.self_attn."
        for sub in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            forge_tasks.append((f"B{n}_attn_{sub.split('_')[0]}", f"{prefix}{sub}.weight"))
        # MLP
        prefix = f"{n}.mlp."
        for sub in ["gate_proj", "up_proj", "down_proj"]:
            forge_tasks.append((f"B{n}_mlp_{sub.split('_')[0]}", f"{prefix}{sub}.weight"))

    def get_params(name):
        if any(x in name for x in ["attn_qkv", "attn_z", "attn_a", "attn_b", "attn_out"]): 
            return 8, 3, 1.5e-7 # RNN G8 (Fast & Precise)
        if "attn_" in name: 
            return 16, 3, 3e-7 # Attention G16
        return 32, 3, 5e-7 # MLP G32

    for save_name, weight_path in tqdm(forge_tasks, desc="Ultra-Forging"):
        save_path = f"{SAVE_DIR}/{save_name}.pt"
        if os.path.exists(save_path): continue
        
        W_orig = sd.get(f"model.layers.{weight_path}")
        B_orig = sd.get(f"model.layers.{weight_path.replace('.weight', '')}.bias")
        if W_orig is None: continue
        
        g_size, max_l, target_mse = get_params(save_name)
        print(f"\n🚀 FORGE : {save_name} (G={g_size}, MaxL={max_l})")
        
        in_f = W_orig.shape[1]
        X = soup_512 if in_f == 1024 else torch.randn(512, in_f, device=device).detach() * 0.02
        
        ws, ss = forge_layer_ultra(W_orig, B_orig, X, g_size, max_l, target_mse)
        
        torch.save({'ws': [w.to(torch.int8) for w in ws], 'ss': [s.to(torch.float16) for s in ss], 
                    'bias': B_orig.to(torch.float16) if B_orig is not None else None, 
                    'num_layers': len(ws), 'group_size': g_size}, save_path)
        
        del W_orig, B_orig, X; gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
