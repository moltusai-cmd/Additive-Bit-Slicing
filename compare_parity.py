import numpy as np
import os

def compare(pt_file, ninja_file):
    if not os.path.exists(pt_file) or not os.path.exists(ninja_file):
        return None
    
    pt = np.fromfile(pt_file, dtype=np.float32)
    ninja = np.fromfile(ninja_file, dtype=np.float32)
    
    if pt.size != ninja.size:
        if "qkv_conv" in pt_file:
            pt = pt.reshape(6144, 4)[:, 0]
        else:
            min_size = min(pt.size, ninja.size)
            pt = pt[:min_size]
            ninja = ninja[:min_size]

    mse = np.mean((pt - ninja)**2)
    max_err = np.max(np.abs(pt - ninja))
    cos_sim = np.dot(pt, ninja) / (np.linalg.norm(pt) * np.linalg.norm(ninja) + 1e-8)
    
    return {
        "mse": mse, "max_err": max_err, "cos_sim": cos_sim, "size": pt.size,
        "pt_mean": pt.mean(), "pt_std": pt.std(),
        "nj_mean": ninja.mean(), "nj_std": ninja.std()
    }

def main():
    header = f"{'Tensor Name':<16} | {'MSE':<8} | {'CosSim':<8} | {'PT Mean/Std':<18} | {'NJ Mean/Std':<18}"
    print(header)
    print("-" * len(header))
    
    tensors = [
        "emb_raw", "x_norm", "qkv_raw", "qkv_conv", "gate_z", "proj_a", "proj_b", 
        "rnn_out_normed", "rnn_out_final"
    ]
    
    for t in tensors:
        res = compare(f"parity_dumps/pt_{t}.bin", f"parity_dumps/ninja_{t}.bin")
        if res:
            print(f"{t:<16} | {res['mse']:<8.2e} | {res['cos_sim']:<8.4f} | {res['pt_mean']:>8.3f}/{res['pt_std']:<8.3f} | {res['nj_mean']:>8.3f}/{res['nj_std']:<8.3f}")
        else:
            print(f"{t:<16} | MISSING")

if __name__ == "__main__":
    main()
