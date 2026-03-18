import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule, l2norm

def main():
    BS, H, SL, D = 1, 1, 1, 128
    q = torch.randn(BS, SL, H, D)
    k = torch.randn(BS, SL, H, D)
    v = torch.randn(BS, SL, H, D)
    g = torch.randn(BS, SL, H).exp() # already log scale in forward? no, g passed to kernel is log(g)
    beta = torch.randn(BS, SL, H).sigmoid()
    
    # Standard FLA Recurrent Rule
    # h_t = g * h_t-1 + beta * (k.T @ (v - k @ h_t-1))
    
    out, h_final = torch_recurrent_gated_delta_rule(
        q, k, v, g.log(), beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    
    # Let's verify manual update
    q_n = l2norm(q) * (D**-0.5)
    k_n = l2norm(k)
    # Token 0: h = beta * (k_n.T @ v)
    h_manual = beta[0, 0, 0] * (k_n[0, 0, 0].unsqueeze(-1) @ v[0, 0, 0].unsqueeze(-2))
    
    diff = (h_final[0, 0] - h_manual).abs().max().item()
    print(f"Diff Manual vs FLA: {diff}")

if __name__ == "__main__":
    main()
