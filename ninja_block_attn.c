#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline float get_scale_x(const float* x, int dim) {
    float max_val = 1e-5f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(x[i]);
        if (a > max_val) max_val = a;
    }
    return 127.0f / max_val;
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void apply_rope(float* vec, int num_heads, int head_dim, int rope_dim, int pos) {
    float theta_base = 10000000.0f;
    for (int h = 0; h < num_heads; h++) {
        float* head_vec = vec + h * head_dim;
        for (int i = 0; i < rope_dim; i += 2) {
            float theta = powf(theta_base, -((float)i / (float)head_dim));
            float m_theta = (float)pos * theta;
            float cos_val = cosf(m_theta);
            float sin_val = sinf(m_theta);
            float x0 = head_vec[i];
            float x1 = head_vec[i+1];
            head_vec[i]   = x0 * cos_val - x1 * sin_val;
            head_vec[i+1] = x0 * sin_val + x1 * cos_val;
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
    int d_head = 256;
    int n_groups = n_heads / n_kv_heads; // 4
    
    NinjaBlock* b = &model->blocks[layer_idx];
    float scale_x = get_scale_x(x, d_model);
    int8_t x_q[1024];
    for(int i=0; i<d_model; i++) x_q[i] = (int8_t)roundf(x[i] * scale_x);

    float qkv_gate_raw[4096], k_raw[512], v_raw[512];
    ninja_gemm_triple_avx2(4096, d_model, x_q, b->rnn_attn[0], qkv_gate_raw, scale_x);
    ninja_gemm_triple_avx2(512,  d_model, x_q, b->rnn_attn[1], k_raw, scale_x);
    ninja_gemm_triple_avx2(512,  d_model, x_q, b->rnn_attn[2], v_raw, scale_x);

    float q[2048], gate[2048];
    // Proper Interleave: Q, Gate chunked head-wise
    for (int h = 0; h < 8; h++) {
        memcpy(q + h * 256, qkv_gate_raw + h * 512, 256 * sizeof(float));
        memcpy(gate + h * 256, qkv_gate_raw + h * 512 + 256, 256 * sizeof(float));
    }

    // Q/K Norm (head-wise)
    head_rmsnorm(q, n_heads, d_head, b->q_norm_w);
    head_rmsnorm(k_raw, n_kv_heads, d_head, b->k_norm_w);

    apply_rope(q, n_heads, d_head, 64, pos);
    apply_rope(k_raw, n_kv_heads, d_head, 64, pos);

    // KV-Cache update
    memcpy(k_cache + pos * 512, k_raw, 512 * sizeof(float));
    memcpy(v_cache + pos * 512, v_raw, 512 * sizeof(float));

    float attn_acc[2048] = {0};
    float att_scale = 1.0f / sqrtf((float)d_head);

    for (int h = 0; h < n_heads; h++) {
        int kv_h = h / n_groups;
        float scores[1024]; 
        float max_score = -1e10f;

        for (int t = 0; t <= pos; t++) {
            float sum = 0;
            float* k_past = k_cache + t * 512 + kv_h * d_head;
            for (int d = 0; d < d_head; d++) {
                sum += q[h * d_head + d] * k_past[d];
            }
            scores[t] = sum * att_scale;
            if (scores[t] > max_score) max_score = scores[t];
        }

        float sum_exp = 0;
        for (int t = 0; t <= pos; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        for (int t = 0; t <= pos; t++) scores[t] /= sum_exp;

        for (int t = 0; t <= pos; t++) {
            float* v_past = v_cache + t * 512 + kv_h * d_head;
            for (int d = 0; d < d_head; d++) {
                attn_acc[h * d_head + d] += scores[t] * v_past[d];
            }
        }
    }

    // Apply Output Gate
    float gated_attn[2048];
    for (int i = 0; i < 2048; i++) {
        gated_attn[i] = attn_acc[i] * sigmoid(gate[i]);
    }

    float scale_attn = get_scale_x(gated_attn, 2048);
    int8_t attn_q[2048];
    for(int i=0; i<2048; i++) attn_q[i] = (int8_t)roundf(gated_attn[i] * scale_attn);
    ninja_gemm_triple_avx2(1024, 2048, attn_q, b->rnn_attn[3], out, scale_attn);
}
