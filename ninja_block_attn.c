#include "ninja_engine.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

void ninja_block_attn(const NinjaModel* model, int layer_idx, float* x, NinjaState* state, float* out) {
    NinjaBlock* b = &model->blocks[layer_idx];
    
    float* q_all = (float*)malloc(b->rnn_attn[0]->M * sizeof(float)); // 4096
    float* k = (float*)malloc(b->rnn_attn[1]->M * sizeof(float)); // 512
    float* v = (float*)malloc(b->rnn_attn[2]->M * sizeof(float)); // 512

    ninja_gemm_w1a8_v17(b->rnn_attn[0], x, q_all);
    ninja_gemm_w1a8_v17(b->rnn_attn[1], x, k);
    ninja_gemm_w1a8_v17(b->rnn_attn[2], x, v);

    float* q = (float*)malloc(2048 * sizeof(float));
    float* gate = (float*)malloc(2048 * sizeof(float));

    // Correct Interleaved Split for Qwen 3.5 (8 heads * (256 Q + 256 Gate))
    for (int h = 0; h < 8; h++) {
        memcpy(q + h * 256, q_all + h * 512, 256 * sizeof(float));
        memcpy(gate + h * 256, q_all + h * 512 + 256, 256 * sizeof(float));
    }

    // 1. RMSNorm per head
    for (int h = 0; h < 8; h++) {
        ninja_rmsnorm(q + h * 256, b->q_norm_w, 256);
    }
    for (int h = 0; h < 2; h++) {
        ninja_rmsnorm(k + h * 256, b->k_norm_w, 256);
    }

    // 2. mRoPE (Rotary Position Embedding on first 64 dims per head)
    int pos = state->current_pos;
    if (pos >= 512) pos = 511; // Safety for cache limits
    
    float theta = 10000000.0f;
    for (int d = 0; d < 32; d++) {
        float freq = pos / powf(theta, (float)(d * 2) / 64.0f);
        float cos_val = cosf(freq);
        float sin_val = sinf(freq);
        
        // Q RoPE
        for (int h = 0; h < 8; h++) {
            float q0 = q[h * 256 + d];
            float q1 = q[h * 256 + d + 32];
            q[h * 256 + d]      = q0 * cos_val - q1 * sin_val;
            q[h * 256 + d + 32] = q0 * sin_val + q1 * cos_val;
        }
        // K RoPE
        for (int h = 0; h < 2; h++) {
            float k0 = k[h * 256 + d];
            float k1 = k[h * 256 + d + 32];
            k[h * 256 + d]      = k0 * cos_val - k1 * sin_val;
            k[h * 256 + d + 32] = k0 * sin_val + k1 * cos_val;
        }
    }

    // 3. Update KV Cache
    memcpy(state->k_cache[layer_idx] + pos * 512, k, 512 * sizeof(float));
    memcpy(state->v_cache[layer_idx] + pos * 512, v, 512 * sizeof(float));

    // 4. Scaled Dot-Product Attention (GQA)
    float* attn_out = (float*)calloc(2048, sizeof(float));
    float scale = 1.0f / sqrtf(256.0f);

    for (int h = 0; h < 8; h++) {
        int kv_h = h / 4; // 4 Q heads share 1 KV head
        float* q_h = q + h * 256;
        float* out_h = attn_out + h * 256;
        
        float* scores = (float*)malloc((pos + 1) * sizeof(float));
        float max_score = -1e9f;
        
        for (int t = 0; t <= pos; t++) {
            float* k_t = state->k_cache[layer_idx] + t * 512 + kv_h * 256;
            float sum = 0.0f;
            for (int d = 0; d < 256; d++) sum += q_h[d] * k_t[d];
            sum *= scale;
            scores[t] = sum;
            if (sum > max_score) max_score = sum;
        }
        
        float sum_exp = 0.0f;
        for (int t = 0; t <= pos; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        
        for (int t = 0; t <= pos; t++) {
            float s = scores[t] / sum_exp;
            float* v_t = state->v_cache[layer_idx] + t * 512 + kv_h * 256;
            for (int d = 0; d < 256; d++) out_h[d] += s * v_t[d];
        }
        free(scores);
    }

    // 5. Gating (SwiGLU-like)
    for (int i = 0; i < 2048; i++) {
        attn_out[i] *= silu(gate[i]);
    }

    // 6. Output Projection
    ninja_gemm_w1a8_v17(b->rnn_attn[3], attn_out, out);

    free(q_all); free(k); free(v); free(attn_out);
    free(q); free(gate);
}
