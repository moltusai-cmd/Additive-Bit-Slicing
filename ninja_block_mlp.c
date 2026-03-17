#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

void ninja_block_mlp(const NinjaModel* model, int layer_idx, float* x, float* out) {
    int d_model = 1024;
    int inter_size = 3584; // Corrected for Qwen 3.5 0.8B
    
    NinjaBlock* b = &model->blocks[layer_idx];

    float gate[3584], up[3584];
    
    // 1. Projections (Fallback uses float* x)
    ninja_gemm_lut_avx2(inter_size, d_model, x, b->mlp[0], gate);
    ninja_gemm_lut_avx2(inter_size, d_model, x, b->mlp[1], up);

    // 2. SwiGLU: silu(gate) * up
    for (int i = 0; i < inter_size; i++) {
        gate[i] = silu(gate[i]) * up[i];
    }

    // 3. Down Projection
    ninja_gemm_lut_avx2(d_model, inter_size, gate, b->mlp[2], out);
}
