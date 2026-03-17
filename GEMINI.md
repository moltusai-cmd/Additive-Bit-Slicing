# Project BitNet-Converter (Qwen 3.5 Evolution)

## Objective
Convert **Qwen3.5-0.8B-Base** to **BitNet 1.58-bit** (ternary format) using high-precision distillation and a custom C++ inference engine for ultra-frugal deployment.
The model should be full I2_S, and supported by llama.cpp by a custom architecture, the custom architecture MUST use optimized BitNet Kernels from Microsoft.

## Current Breakthrough: Penta-BitNet (Bit-Slicing)
To overcome the "noise floor" of single-layer ternary quantization, we implemented **Penta-BitNet**:
- **Architecture:** 5 parallel ternary matrices ($W_0 \dots W_4$) summed at runtime.
- **Precision:** Reaches MSE ~6.44e-08, effectively matching FP16 accuracy using only integer additions.
- **Efficiency:** Native C++ parallel accumulation achieves **16.5+ tokens/s** on CPU.

## The Hybrid Challenge (Chimera Architecture)
Qwen 3.5 0.8B is not a standard Transformer. It uses an interleaved architecture:
- **RNN Layers (75%):** GatedDeltaNet (Linear Attention) every 3 layers.
- **Attention Layers (25%):** Full Transformer Attention with RoPE every 4th layer.
- **RoPE:** Multi-modal RoPE (mRoPE) with a partial rotary factor (25% / 32 dims).

## Technical Implementation (The "Finisher")
We are currently hacking the Microsoft BitNet engine (`llama.cpp`) to support this chimera:
1.  **Penta-Inference:** Modified `llm_build_penta_mm` to dynamically load and sum $N$ weight/scale pairs from GGUF.
2.  **RNN Memory:** Implementing a custom C kernel `my_gated_delta_kernel` injected via `ggml_map_custom3`.
    - **Status:** The kernel is mathematically exact but currently produces loops (`''''`). 
    - **Suspected Root Cause:** The `g` (decay) and `beta` (update) factors are critical. We are approximating them because `A_log` and `dt_bias` weren't initially exported.
3.  **GGUF Protocol:** Custom exporter handles vocab padding (248320), dummy tensor injection to bypass loader checks, and recent inclusion of `conv1d`, `dt_bias`, and `A_log`.

## Training Mandates (Loi d'Airain)
- **Monitoring:** Log LR and GN at every step.
- **Resilience:** Native Save/Resume per layer.
- **Input:** Token Soup (Real shuffled embeddings) for distillation.

## Next Steps
- [ ] Debug the custom RNN kernel state update.
- [ ] Validate `l2norm` application on Q and K within the kernel.
- [ ] Sync `g` factor calculation with the real `A_log` values now present in GGUF.
- [ ] Achieve coherent text generation at 16+ tok/s.
