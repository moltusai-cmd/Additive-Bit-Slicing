#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static inline float get_scale_x(const float* x, int dim) {
    float max_val = 1e-5f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(x[i]);
        if (a > max_val) max_val = a;
    }
    return 127.0f / max_val;
}

void ninja_block_mlp(const NinjaModel* model, int layer_idx, float* x, float* out) {
    int d_model = 1024;
    int inter_size = 3584; // Corrected from 5632
    
    NinjaBlock* b = &model->blocks[layer_idx];
    float scale_x = get_scale_x(x, d_model);
    int8_t x_q[1024];
    for(int i=0; i<d_model; i++) x_q[i] = (int8_t)roundf(x[i] * scale_x);

    float gate[3584], up[3584];
    ninja_gemm_triple_avx2(inter_size, d_model, x_q, b->mlp[0], gate, scale_x);
    ninja_gemm_triple_avx2(inter_size, d_model, x_q, b->mlp[1], up, scale_x);

    // SwiGLU: silu(gate) * up
    for (int i = 0; i < inter_size; i++) {
        gate[i] = silu(gate[i]) * up[i];
    }

    float scale_mlp = get_scale_x(gate, inter_size);
    int8_t mlp_q[3584];
    for(int i=0; i<inter_size; i++) mlp_q[i] = (int8_t)roundf(gate[i] * scale_mlp);

    ninja_gemm_triple_avx2(d_model, inter_size, mlp_q, b->mlp[2], out, scale_mlp);
}
