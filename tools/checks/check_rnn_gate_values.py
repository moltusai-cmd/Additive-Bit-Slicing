import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("models/qwen3.5-0.8b", torch_dtype=torch.float32, trust_remote_code=True)
layer = model.model.layers[0].linear_attn

x = torch.randn(1, 1, 1024)
with torch.no_grad():
    qkv = layer.in_proj_qkv(x)
    z = layer.in_proj_z(x)
    b = layer.in_proj_b(x)
    a = layer.in_proj_a(x)
    
    print(f"qkv[0,0,0]: {qkv[0,0,0].item()}")
    print(f"z[0,0,0]:   {z[0,0,0].item()}")
    print(f"b[0,0,0]:   {b[0,0,0].item()}")
    print(f"a[0,0,0]:   {a[0,0,0].item()}")
    
    # Let's see what model.linear_attn actually does
    # Use hooks
    captured = {}
    def hook(name):
        def h(m, i, o): captured[name] = o
        return h
    
    layer.in_proj_qkv.register_forward_hook(hook('qkv'))
    layer.in_proj_z.register_forward_hook(hook('z'))
    layer.in_proj_b.register_forward_hook(hook('b'))
    layer.in_proj_a.register_forward_hook(hook('a'))
    
    layer(x)
    
    print("\nVerified indices in forward:")
    print(f"  qkv matched: {torch.equal(captured['qkv'], qkv)}")
    print(f"  z matched:   {torch.equal(captured['z'], z)}")
    print(f"  b matched:   {torch.equal(captured['b'], b)}")
    print(f"  a matched:   {torch.equal(captured['a'], a)}")
