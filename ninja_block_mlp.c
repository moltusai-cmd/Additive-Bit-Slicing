#include "ninja_engine.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

void ninja_block_mlp(const NinjaModel* model, int layer_idx, float* x, float* out) {
    NinjaBlock* b = &model->blocks[layer_idx];
    
    // Gate et Up peuvent être plus larges que d_model
    float* gate = malloc(b->mlp[0]->M * sizeof(float));
    float* up = malloc(b->mlp[1]->M * sizeof(float));

    ninja_gemm_w1a8_v17(b->mlp[0], x, gate);
    ninja_gemm_w1a8_v17(b->mlp[1], x, up);

    for (uint32_t i = 0; i < b->mlp[0]->M; i++) {
        gate[i] = silu(gate[i]) * up[i];
    }

    ninja_gemm_w1a8_v17(b->mlp[2], gate, out);

    free(gate);
    free(up);
}
