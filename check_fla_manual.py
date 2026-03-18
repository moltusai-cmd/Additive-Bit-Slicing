import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule, l2norm

def main():
    q = torch.randn(1, 1, 1, 128)
    k = torch.randn(1, 1, 1, 128)
    v = torch.randn(1, 1, 1, 128)
    g = torch.zeros(1, 1, 1) # g=1
    beta = torch.ones(1, 1, 1) # beta=1
    
    out, h_final = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    
    q_n = l2norm(q) * (128.0**-0.5)
    k_n = l2norm(k)
    
    # FLA uses: last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    # where delta = (v_t - kv_mem) * beta
    # For token 0: h = k_n.T @ v
    h_ref = k_n[0,0,0].unsqueeze(-1) @ v[0,0,0].unsqueeze(-2)
    
    print(f"h_final shape: {h_final.shape}")
    print(f"h_ref shape: {h_ref.shape}")
    
    print(f"h_final[0,0,0,0]: {h_final[0,0,0,0].item()}")
    print(f"h_ref[0,0]:       {h_ref[0,0].item()}")
    
    # Output: core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    # sum over rows of h
    o_ref = (h_ref * q_n[0,0,0].unsqueeze(-1)).sum(dim=-2)
    print(f"out_fla[0,0,0,0]: {out[0,0,0,0].item()}")
    print(f"o_ref[0]:         {o_ref[0].item()}")

if __name__ == "__main__":
    main()
