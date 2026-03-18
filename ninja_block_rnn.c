#include "ninja_engine.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return logf(1.0f + expf(x));
}

static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fp16_to_fp32_local(float16 h) {
    uint32_t h32 = h;
    uint32_t sign = (h32 & 0x8000) << 16;
    uint32_t exp  = (h32 & 0x7C00) >> 10;
    uint32_t mant = (h32 & 0x03FF) << 13;
    if (exp == 0x1F) exp = 0xFF; else if (exp == 0) exp = 0; else exp += 127 - 15;
    uint32_t res = sign | (exp << 23) | mant;
    union { uint32_t u; float f; } u; u.u = res; return u.f;
}

static void l2norm(float* vec, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) sum += vec[i] * vec[i];
    float inv_norm = 1.0f / sqrtf(sum + 1e-6f);
    for (int i = 0; i < dim; i++) vec[i] *= inv_norm;
}

void ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, NinjaState* state, float* out) {
    NinjaBlock* b = &model->blocks[layer_idx];
    int d_model = (int)model->hidden_size;
    int d_rnn = 2048;
    
    // 2. Causal Conv1d (before Projections!)
    float* qkv = (float*)malloc(b->rnn_attn[0]->M * sizeof(float)); // 6144
    float* gate_z = (float*)malloc(b->rnn_attn[1]->M * sizeof(float));
    float* proj_a = (float*)malloc(b->rnn_attn[2]->M * sizeof(float));
    float* proj_b = (float*)malloc(b->rnn_attn[3]->M * sizeof(float));

    // First projection to get raw QKV
    ninja_gemm_w1a8_v17(b->rnn_attn[0], x, qkv);
    
    // Apply Conv1D on QKV
    float* qkv_conv = (float*)malloc(6144 * sizeof(float));
    float* conv_hist = state->conv_states[layer_idx]; // History of 6144 * 3
    
    for (int i = 0; i < 6144; i++) {
        float* hist = conv_hist + i * 3;
        float cw0 = fp16_to_fp32_local(b->conv1d_w[i*4 + 0]);
        float cw1 = fp16_to_fp32_local(b->conv1d_w[i*4 + 1]);
        float cw2 = fp16_to_fp32_local(b->conv1d_w[i*4 + 2]);
        float cw3 = fp16_to_fp32_local(b->conv1d_w[i*4 + 3]);
        
        float conv_out = hist[0]*cw0 + hist[1]*cw1 + hist[2]*cw2 + qkv[i]*cw3;
        if (b->conv1d_b) conv_out += fp16_to_fp32_local(b->conv1d_b[i]);
        
        qkv_conv[i] = silu(conv_out);
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = qkv[i];
    }
    
    // Use the convoluted output for the rest
    float* q = qkv_conv;
    float* k = qkv_conv + d_rnn;
    float* v = qkv_conv + 2 * d_rnn;

    // The other projections (Z, A, B) take the convoluted x as input ?
    // WAIT: in Qwen 3.5, the linear_attn structure usually applies conv1d to the output of in_proj_qkv!
    // The other projections take the original x.
    ninja_gemm_w1a8_v17(b->rnn_attn[1], x, gate_z);
    ninja_gemm_w1a8_v17(b->rnn_attn[2], x, proj_a);
    ninja_gemm_w1a8_v17(b->rnn_attn[3], x, proj_b);
    float* h = state->h_states[layer_idx];

    // L2 Norm applied per head for Q and K
    float q_scale = 1.0f / sqrtf(128.0f);
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        l2norm(q + h_idx * 128, 128);
        for(int i=0; i<128; i++) q[h_idx * 128 + i] *= q_scale;
        l2norm(k + h_idx * 128, 128);
    }

    for (int h_idx = 0; h_idx < 16; h_idx++) {
        float* q_h = q + (h_idx * 128);
        float* k_h = k + (h_idx * 128);
        float* v_h = v + (h_idx * 128);
        float* h_h = h + (h_idx * 128 * 128);

        float proj_a_val = proj_a[h_idx];
        float proj_b_val = proj_b[h_idx];
        float dt_bias_val = fp16_to_fp32_local(b->dt_bias[h_idx]);
        float a_log_val = fp16_to_fp32_local(b->a_log[h_idx]);
        
        float dt = dt_bias_val + proj_a_val;
        float decay = expf(-softplus(dt) * expf(a_log_val));
        float update = sigmoid(proj_b_val);
        
        // 0. Apply decay to H FIRST! (Crucial for Delta Rule)
        for (int i = 0; i < 16384; i++) {
            h_h[i] *= decay;
        }

        // 1. Calculate v_diff = V - (H * K)
        float v_diff[128];
        for (int c = 0; c < 128; c++) {
            float sum = 0.0f;
            for (int r = 0; r < 128; r++) {
                sum += h_h[r * 128 + c] * k_h[r];
            }
            v_diff[c] = v_h[c] - sum;
        }

        // 2. State Update: H = H + update * (K outer v_diff)
        for (int r = 0; r < 128; r++) {
            float k_val = k_h[r] * update;
            for (int c = 0; c < 128; c++) {
                h_h[r * 128 + c] += k_val * v_diff[c];
            }
        }
    }

    float* rnn_y = (float*)calloc(d_rnn, sizeof(float));
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        float* q_h = q + (h_idx * 128);
        float* h_h = h + (h_idx * 128 * 128);
        float* y_h = rnn_y + (h_idx * 128);
        
        // y = q * h
        for (int c = 0; c < 128; c++) {
            float sum = 0.0f;
            for (int r = 0; r < 128; r++) sum += q_h[r] * h_h[r * 128 + c];
            y_h[c] = sum;
        }
    }
    
    // Normalisation finale du RNN par tête
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        ninja_rmsnorm_multi(rnn_y + h_idx * 128, b->rnn_norm_w, 128);
    }

    // Gating with z AFTER norm
    for (int i = 0; i < d_rnn; i++) rnn_y[i] = rnn_y[i] * silu(gate_z[i]);

    ninja_gemm_w1a8_v17(b->rnn_attn[4], rnn_y, out);

    free(qkv); free(qkv_conv); free(gate_z); free(proj_a); free(proj_b); free(rnn_y);
}
