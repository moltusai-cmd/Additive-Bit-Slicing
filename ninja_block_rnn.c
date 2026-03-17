#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) { if (x > 20.0f) return x; return logf(1.0f + expf(x)); }

static void l2norm_sum(float* x, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv_std = 1.0f / sqrtf(ss + 1e-6f);
    for (int i = 0; i < dim; i++) x[i] *= inv_std;
}

void ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, float* h_states_flat, float* conv_states, float* out) {
    int d_model = 1024;
    int n_heads = 16;
    int d_head = 128;
    
    NinjaBlock* b = &model->blocks[layer_idx];

    // 1. Projections
    float qkv[6144], z[2048], gate_b[16], gate_a[16];
    ninja_gemm_lut_avx2(6144, d_model, x, b->rnn_attn[0], qkv);
    ninja_gemm_lut_avx2(2048, d_model, x, b->rnn_attn[1], z);
    ninja_gemm_lut_avx2(16,   d_model, x, b->rnn_attn[2], gate_b);
    ninja_gemm_lut_avx2(16,   d_model, x, b->rnn_attn[3], gate_a);

    // 2. Causal Conv1d (Shift history and apply weights)
    float qkv_conv[6144];
    for (int i = 0; i < 6144; i++) {
        float* hist = conv_states + i * 3;
        float cw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 0])));
        float cw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 1])));
        float cw2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 2])));
        float cw3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 3])));
        
        float conv_out = hist[0]*cw0 + hist[1]*cw1 + hist[2]*cw2 + qkv[i]*cw3;
        if (b->conv1d_b) conv_out += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_b[i])));
        
        qkv_conv[i] = silu(conv_out);
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = qkv[i];
    }

    // 3. RNN Gated Delta Scan
    float* q_p = qkv_conv; float* k_p = qkv_conv + 2048; float* v_p = qkv_conv + 4096;
    float out_recurrent[2048];
    float q_scale = 1.0f / sqrtf(128.0f);

    for (int h = 0; h < n_heads; h++) {
        float head_q[128], head_k[128], head_v[128];
        memcpy(head_q, q_p + h * d_head, 128 * sizeof(float));
        memcpy(head_k, k_p + h * d_head, 128 * sizeof(float));
        memcpy(head_v, v_p + h * d_head, 128 * sizeof(float));
        
        l2norm_sum(head_q, 128);
        l2norm_sum(head_k, 128);
        for(int i=0; i<128; i++) head_q[i] *= q_scale;

        float* head_h = h_states_flat + h * d_head * d_head;
        float a_l = b->a_log ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->a_log[h]))) : 0.0f;
        float dt_b = b->dt_bias ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->dt_bias[h]))) : 0.0f;
        
        float g_decay = expf(-expf(a_l) * softplus(gate_a[h] + dt_b));
        float beta = sigmoid(gate_b[h]);

        // --- Delta Rule Scan ---
        // 3.1 Decay: h = h * g
        for (int i = 0; i < 16384; i++) head_h[i] *= g_decay;

        // 3.2 Compute kv_mem = h^T * k
        float kv_mem[128] = {0};
        for (int c = 0; c < 128; c++) {
            float sum = 0;
            for (int r = 0; r < 128; r++) sum += head_k[r] * head_h[r * 128 + c];
            kv_mem[c] = sum;
        }

        // 3.3 Compute delta = (v - kv_mem) * beta
        float delta[128];
        for (int i = 0; i < 128; i++) delta[i] = (head_v[i] - kv_mem[i]) * beta;

        // 3.4 Update h = h + k * delta^T
        for (int r = 0; r < 128; r++) {
            float kr = head_k[r];
            for (int c = 0; c < 128; c++) {
                head_h[r * 128 + c] += kr * delta[c];
            }
        }

        // 3.5 Output = h^T * q
        float* h_out = out_recurrent + h * d_head;
        for (int c = 0; c < 128; c++) {
            float sum = 0;
            for (int r = 0; r < 128; r++) sum += head_q[r] * head_h[r * 128 + c];
            h_out[c] = sum;
        }
    }

    // 4. Gated Output Norm (RMSNorm with 1.0 + weight)
    float out_gated[2048];
    for (int h = 0; h < n_heads; h++){
        float* head_in = out_recurrent + h * d_head;
        float* head_out = out_gated + h * d_head;
        float ss = 0.0f;
        for(int i=0; i<128; i++) ss += head_in[i] * head_in[i];
        float inv_std = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        
        for(int i=0; i<128; i++){
            float w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i])));
            head_out[i] = (head_in[i] * inv_std * (1.0f + w)) * silu(z[h*128 + i]);
        }
    }

    // 5. Output Projection
    ninja_gemm_lut_avx2(1024, 2048, out_gated, b->rnn_attn[4], out);
}
