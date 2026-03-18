import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

def main():
    x = torch.randn(1, 16, 128)
    ref = l2norm(x)
    
    # 1. Standard L2 (sum)
    std1 = x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)
    
    # 2. RMS-like (mean)
    std2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    
    print(f"Diff Sum:  {(ref - std1).abs().max().item()}")
    print(f"Diff Mean: {(ref - std2).abs().max().item()}")

if __name__ == "__main__":
    main()
