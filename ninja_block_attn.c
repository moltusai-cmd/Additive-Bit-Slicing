#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void apply_rope(float* vec, int num_heads, int head_dim, int rope_dim, int pos) {
    float theta_base = 10000000.0f; // Qwen 3.5 uses 10M
    int half_dim = rope_dim / 2;
    for (int h = 0; h < num_heads; h++) {
        float* head_vec = vec + h * head_dim;
        for (int i = 0; i < half_dim; i++) {
            float theta = powf(theta_base, -((float)(i * 2) / (float)rope_dim));
            float m_theta = (float)pos * theta;
            float cos_val = cosf(m_theta);
            float sin_val = sinf(m_theta);
            float x0 = head_vec[i];
            float x1 = head_vec[i + half_dim];
            head_vec[i]            = x0 * cos_val - x1 * sin_val;
            head_vec[i + half_dim] = x0 * sin_val + x1 * cos_val;
        }
    }
}

static void head_rmsnorm(float* x, int num_heads, int head_dim, const float16* weight) {
    for (int h = 0; h < num_heads; h++) {
        float* head_x = x + h * head_dim;
        float ss = 0.0f;
        for (int i = 0; i < head_dim; i++) ss += head_x[i] * head_x[i];
        float inv_std = 1.0f / sqrtf(ss / head_dim + 1e-6f);
        for (int i = 0; i < head_dim; i++) {
            float w = weight ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(weight[i]))) : 0.0f;
            head_x[i] = head_x[i] * inv_std * (1.0f + w);
        }
    }
}

void ninja_block_attn(const NinjaModel* model, int layer_idx, float* x, float* k_cache, float* v_cache, int pos, float* out) {
    int d_model = 1024;
    int n_heads = 8;
    int n_kv_heads = 2;
    int n_groups = n_heads / n_kv_heads; 
    
    NinjaBlock* b = &model->blocks[layer_idx];

    // Q_proj (4096) = 8 heads * (256 Q + 256 Gate)
    float q_gate_raw[4096], k_raw[512], v_raw[512];
    ninja_gemm_lut_avx2(4096, d_model, x, b->rnn_attn[0], q_gate_raw);
    ninja_gemm_lut_avx2(512,  d_model, x, b->rnn_attn[1], k_raw);
    ninja_gemm_lut_avx2(512,  d_model, x, b->rnn_attn[2], v_raw);

    float q[2048], gate[2048];
    for (int h = 0; h < 8; h++) {
        memcpy(q + h * 256, q_gate_raw + h * 512, 256 * sizeof(float));
        memcpy(gate + h * 256, q_gate_raw + h * 512 + 256, 256 * sizeof(float));
    }

    if (b->q_norm_w) head_rmsnorm(q, 8, 256, b->q_norm_w); 
    if (b->k_norm_w) head_rmsnorm(k_raw, 2, 256, b->k_norm_w);

    apply_rope(q, 8, 256, 64, pos); // partial_rotary_factor 0.25 * 256 = 64
    apply_rope(k_raw, 2, 256, 64, pos);

    memcpy(k_cache + pos * 512, k_raw, 512 * sizeof(float));
    memcpy(v_cache + pos * 512, v_raw, 512 * sizeof(float));

    float attn_acc[2048] = {0}; 
    float att_scale = 1.0f / sqrtf(256.0f);

    for (int h = 0; h < n_heads; h++) {
        int kv_h = h / n_groups;
        float scores[1024]; 
        float max_score = -1e10f;
        for (int t = 0; t <= pos; t++) {
            float sum = 0;
            float* k_past = k_cache + t * 512 + kv_h * 256;
            for (int d = 0; d < 256; d++) sum += q[h * 256 + d] * k_past[d];
            scores[t] = sum * att_scale;
            if (scores[t] > max_score) max_score = scores[t];
        }
        float sum_exp = 0;
        for (int t = 0; t <= pos; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        for (int t = 0; t <= pos; t++) {
            float s = scores[t] / sum_exp;
            float* v_past = v_cache + t * 512 + kv_h * 256;
            for (int d = 0; d < 256; d++) attn_acc[h * 256 + d] += s * v_past[d];
        }
    }

    // Apply Gate: O = O_proj(attn_acc * sigmoid(gate))
    float gated_attn[2048]; 
    for (int i = 0; i < 2048; i++) {
        gated_attn[i] = attn_acc[i] * sigmoid(gate[i]);
    }

    ninja_gemm_lut_avx2(1024, 2048, gated_attn, b->rnn_attn[3], out);
}
