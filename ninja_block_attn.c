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
    
    // Precompute cos/sin for this position (same for all heads)
    float cos_vals[128]; // Max half_dim
    float sin_vals[128];
    for (int i = 0; i < half_dim; i++) {
        float theta = powf(theta_base, -((float)(i * 2) / (float)rope_dim));
        float m_theta = (float)pos * theta;
        cos_vals[i] = cosf(m_theta);
        sin_vals[i] = sinf(m_theta);
    }

    for (int h = 0; h < num_heads; h++) {
        float* head_vec = vec + h * head_dim;
        for (int i = 0; i < half_dim; i++) {
            float x0 = head_vec[i];
            float x1 = head_vec[i + half_dim];
            head_vec[i]            = x0 * cos_vals[i] - x1 * sin_vals[i];
            head_vec[i + half_dim] = x0 * sin_vals[i] + x1 * cos_vals[i];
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
            float* k_past = k_cache + t * 512 + kv_h * 256;
            float* q_head = q + h * 256;
            
            __m256 v_sum = _mm256_setzero_ps();
            for (int d = 0; d < 256; d += 8) {
                __m256 v_q = _mm256_loadu_ps(&q_head[d]);
                __m256 v_k = _mm256_loadu_ps(&k_past[d]);
                v_sum = _mm256_fmadd_ps(v_q, v_k, v_sum);
            }
            float buffer[8];
            _mm256_storeu_ps(buffer, v_sum);
            float sum = buffer[0] + buffer[1] + buffer[2] + buffer[3] + 
                        buffer[4] + buffer[5] + buffer[6] + buffer[7];
            
            scores[t] = sum * att_scale;
            if (scores[t] > max_score) max_score = scores[t];
        }
        
        float sum_exp = 0;
        for (int t = 0; t <= pos; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        
        float* out_h = attn_acc + h * 256;
        for (int t = 0; t <= pos; t++) {
            float s = scores[t] / sum_exp;
            __m256 v_s = _mm256_set1_ps(s);
            float* v_past = v_cache + t * 512 + kv_h * 256;
            
            for (int d = 0; d < 256; d += 8) {
                __m256 v_v = _mm256_loadu_ps(&v_past[d]);
                __m256 v_out = _mm256_loadu_ps(&out_h[d]);
                _mm256_storeu_ps(&out_h[d], _mm256_fmadd_ps(v_s, v_v, v_out));
            }
        }
    }

    // Apply Gate: O = O_proj(attn_acc * sigmoid(gate))
    float gated_attn[2048]; 
    for (int i = 0; i < 2048; i++) {
        gated_attn[i] = attn_acc[i] * sigmoid(gate[i]);
    }

    ninja_gemm_lut_avx2(1024, 2048, gated_attn, b->rnn_attn[3], out);
}
