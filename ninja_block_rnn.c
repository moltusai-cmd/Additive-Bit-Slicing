#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) {
    if (x > 20.0f) return x;
    return logf(1.0f + expf(x));
}

static inline float get_scale_x(const float* x, int dim) {
    float max_val = 1e-5f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(x[i]);
        if (a > max_val) max_val = a;
    }
    return 127.0f / max_val;
}

static void l2norm_sum(float* x, int dim) {
    float ss = 1e-6f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv_std = 1.0f / sqrtf(ss);
    for (int i = 0; i < dim; i++) x[i] *= inv_std;
}

void ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, float* h_state, float* conv_state, float* out) {
    int d_model = 1024;
    int n_heads = 16;
    int d_head = 128;
    
    NinjaBlock* b = &model->blocks[layer_idx];
    
    // 1. Projections
    float scale_x = get_scale_x(x, d_model);
    int8_t x_q[1024];
    for(int i=0; i<d_model; i++) x_q[i] = (int8_t)roundf(x[i] * scale_x);

    float qkv[6144], z[2048], gate_a[16], gate_b[16];
    ninja_gemm_triple_avx2(6144, d_model, x_q, b->rnn_attn[0], qkv, scale_x);
    ninja_gemm_triple_avx2(2048, d_model, x_q, b->rnn_attn[1], z, scale_x);
    ninja_gemm_triple_avx2(16, d_model, x_q, b->rnn_attn[2], gate_a, scale_x);
    ninja_gemm_triple_avx2(16, d_model, x_q, b->rnn_attn[3], gate_b, scale_x);

    // 2. Causal Conv1d + SILU (6144 channels)
    for (int i = 0; i < 6144; i++) {
        float* hist = &conv_state[i * 3];
        float cw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 0])));
        float cw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 1])));
        float cw2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 2])));
        float cw3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_w[i*4 + 3])));
        float current_val = qkv[i];
        float conv_out = hist[0]*cw0 + hist[1]*cw1 + hist[2]*cw2 + current_val*cw3;
        if (b->conv1d_b) conv_out += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->conv1d_b[i])));
        qkv[i] = silu(conv_out);
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = current_val;
    }

    // 3. RNN Delta Scan
    float* q_proj = qkv; 
    float* k_proj = qkv + 2048; 
    float* v_proj = qkv + 4096;
    float out_recurrent[2048];
    float q_scale = 1.0f / sqrtf((float)d_head);

    for (int h = 0; h < n_heads; h++) {
        float* head_h = h_state + h * d_head * d_head;
        float head_q[128], head_k[128], head_v[128];
        memcpy(head_q, q_proj + h * d_head, 128 * sizeof(float));
        memcpy(head_k, k_proj + h * d_head, 128 * sizeof(float));
        memcpy(head_v, v_proj + h * d_head, 128 * sizeof(float));
        
        l2norm_sum(head_q, d_head);
        l2norm_sum(head_k, d_head);
        for (int i = 0; i < 128; i++) head_q[i] *= q_scale;

        float a_l = b->a_log ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->a_log[h]))) : 0.0f;
        float dt_b = b->dt_bias ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->dt_bias[h]))) : 0.0f;
        
        float g_decay_val = -expf(a_l) * softplus(gate_a[h] + dt_b);
        float g_decay = expf(g_decay_val);
        float beta = sigmoid(gate_b[h]);

        for (int i = 0; i < d_head * d_head; i++) head_h[i] *= g_decay;

        float kv_mem[128];
        for (int c = 0; c < d_head; c++) {
            float sum = 0;
            for (int r = 0; r < d_head; r++) sum += head_k[r] * head_h[r * d_head + c];
            kv_mem[c] = sum;
        }

        float delta[128];
        for (int i = 0; i < d_head; i++) delta[i] = (head_v[i] - kv_mem[i]) * beta;

        for (int r = 0; r < d_head; r++) {
            float kr = head_k[r];
            for (int c = 0; c < d_head; c++) head_h[r * d_head + c] += kr * delta[c];
        }

        float* h_out = out_recurrent + h * d_head;
        for (int c = 0; c < d_head; c++) {
            float sum = 0;
            for (int r = 0; r < d_head; r++) sum += head_q[r] * head_h[r * d_head + c];
            h_out[c] = sum;
        }
    }

    // 4. Gated Output Norm (FIXED EPSILON)
    float out_gated[2048];
    for (int h = 0; h < n_heads; h++){
        float* head_in = out_recurrent + h * d_head;
        float* head_out = out_gated + h * d_head;
        float ss = 0.0f;
        for(int i=0; i<128; i++) ss += head_in[i] * head_in[i];
        // PyTorch: rsqrt(mean(x^2) + eps)
        float inv_std = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        
        for(int i=0; i<128; i++){
            float w = b->rnn_norm_w ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i]))) : 1.0f;
            head_out[i] = (head_in[i] * inv_std * w) * silu(z[h*128 + i]);
        }
    }

    // 5. Output Projection
    float scale_rnn = get_scale_x(out_gated, 2048);
    int8_t rnn_q[2048];
    for(int i=0; i<2048; i++) rnn_q[i] = (int8_t)roundf(out_gated[i] * scale_rnn);
    ninja_gemm_triple_avx2(1024, 2048, rnn_q, b->rnn_attn[4], out, scale_rnn);
}
