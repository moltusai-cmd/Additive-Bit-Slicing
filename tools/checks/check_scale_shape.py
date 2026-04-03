import torch
data = torch.load('qwen_hybrid_g8_blocks/B0_attn_qkv.pt', map_location='cpu')
print(f"group_size: {data['group_size']}")
print(f"ws[0] shape: {data['ws'][0].shape}")
print(f"ss[0] shape: {data['ss'][0].shape}")
