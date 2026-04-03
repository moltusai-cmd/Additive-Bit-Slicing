import torch
import os
import numpy as np

SOURCE_DIR = 'qwen_hybrid_g8_blocks'
x_np = np.fromfile('parity_x_norm.bin', dtype=np.float32).reshape(1024)
x = torch.from_numpy(x_np)

for sub in ['attn_qkv', 'attn_z', 'attn_b', 'attn_a']:
    path = f'{SOURCE_DIR}/B0_{sub}.pt'
    data = torch.load(path, map_location='cpu')
    w0 = data['ws'][0].float()
    s0 = data['ss'][0].float()
    g = data['group_size']
    M, K = w0.shape
    K_padded = ((K + 95) // 96) * 96
    
    y_out = np.zeros(M, dtype=np.float32)
    for i in range(M):
        s_row = 0.0
        for j in range(K):
            s_row += x[j].item() * w0[i, j].item() * s0[i, j // g].item()
        y_out[i] = s_row
        
    y_out.tofile(f'parity_attn_{sub}.bin')
    print(f"Dumped {sub}. y[0]={y_out[0]}")
    if sub == 'attn_qkv':
        # Check first 3 weights of row 352
        w_trip = w0[352, :3]
        idx = (w_trip[0]+1)*9 + (w_trip[1]+1)*3 + (w_trip[2]+1)
        print(f"  Row 352, j=0: weights={w_trip.numpy()}, expected_idx={idx.item()}, scale={s0[352, 0].item()}")
