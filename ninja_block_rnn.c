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
    __m256 v_sum = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 v_x = _mm256_loadu_ps(&x[i]);
        v_sum = _mm256_fmadd_ps(v_x, v_x, v_sum);
    }
    float buffer[8];
    _mm256_storeu_ps(buffer, v_sum);
    for (int i = 0; i < 8; i++) ss += buffer[i];
    
    float inv_std = 1.0f / sqrtf(ss + 1e-6f);
    __m256 v_inv = _mm256_set1_ps(inv_std);
    for (int i = 0; i < dim; i += 8) {
        __m256 v_x = _mm256_loadu_ps(&x[i]);
        _mm256_storeu_ps(&x[i], _mm256_mul_ps(v_x, v_inv));
    }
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

    // 2. Causal Conv1d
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

    // 3. RNN Gated Delta Scan (AVX2 Optimized)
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
        
        __m256 v_qscale = _mm256_set1_ps(q_scale);
        for(int i=0; i<128; i+=8) {
            _mm256_storeu_ps(&head_q[i], _mm256_mul_ps(_mm256_loadu_ps(&head_q[i]), v_qscale));
        }

        float* head_h = h_states_flat + h * d_head * d_head;
        float a_l = b->a_log ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->a_log[h]))) : 0.0f;
        float dt_b = b->dt_bias ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->dt_bias[h]))) : 0.0f;
        
        float g_decay = expf(-expf(a_l) * softplus(gate_a[h] + dt_b));
        float beta = sigmoid(gate_b[h]);

        // 3.1 Decay State (AVX2)
        __m256 v_decay = _mm256_set1_ps(g_decay);
        for (int i = 0; i < 16384; i += 8) {
            _mm256_storeu_ps(&head_h[i], _mm256_mul_ps(_mm256_loadu_ps(&head_h[i]), v_decay));
        }

        // 3.2 Delta Rule Update
        // kv_mem = h^T * k (AVX2)
        float kv_mem[128] = {0};
        for (int r = 0; r < 128; r++) {
            __m256 v_kr = _mm256_set1_ps(head_k[r]);
            for (int c = 0; c < 128; c += 8) {
                __m256 v_h = _mm256_loadu_ps(&head_h[r * 128 + c]);
                __m256 v_m = _mm256_loadu_ps(&kv_mem[c]);
                _mm256_storeu_ps(&kv_mem[c], _mm256_fmadd_ps(v_kr, v_h, v_m));
            }
        }

        // delta = (v - kv_mem) * beta
        __m256 v_beta = _mm256_set1_ps(beta);
        float delta[128];
        for (int i = 0; i < 128; i += 8) {
            __m256 v_v = _mm256_loadu_ps(&head_v[i]);
            __m256 v_m = _mm256_loadu_ps(&kv_mem[i]);
            _mm256_storeu_ps(&delta[i], _mm256_mul_ps(_mm256_sub_ps(v_v, v_m), v_beta));
        }

        // h = h + k * delta^T (AVX2)
        for (int r = 0; r < 128; r++) {
            __m256 v_kr = _mm256_set1_ps(head_k[r]);
            for (int c = 0; c < 128; c += 8) {
                __m256 v_h = _mm256_loadu_ps(&head_h[r * 128 + c]);
                __m256 v_d = _mm256_loadu_ps(&delta[c]);
                _mm256_storeu_ps(&head_h[r * 128 + c], _mm256_fmadd_ps(v_kr, v_d, v_h));
            }
        }

        // 3.3 Recurrent Output = h^T * q (AVX2)
        float* h_out = out_recurrent + h * d_head;
        memset(h_out, 0, 128 * sizeof(float));
        for (int r = 0; r < 128; r++) {
            __m256 v_qr = _mm256_set1_ps(head_q[r]);
            for (int c = 0; c < 128; c += 8) {
                __m256 v_h = _mm256_loadu_ps(&head_h[r * 128 + c]);
                __m256 v_o = _mm256_loadu_ps(&h_out[c]);
                _mm256_storeu_ps(&h_out[c], _mm256_fmadd_ps(v_qr, v_h, v_o));
            }
        }
    }

    // 4. Gated Output Norm (AVX2)
    float out_gated[2048];
    for (int h = 0; h < n_heads; h++){
        float* head_in = out_recurrent + h * d_head;
        float* head_out = out_gated + h * d_head;
        float* head_z = z + h * d_head;
        
        float ss = 0.0f;
        __m256 v_ss = _mm256_setzero_ps();
        for(int i=0; i<128; i+=8) {
            __m256 v_in = _mm256_loadu_ps(&head_in[i]);
            v_ss = _mm256_fmadd_ps(v_in, v_in, v_ss);
        }
        float b_ss[8]; _mm256_storeu_ps(b_ss, v_ss);
        for(int i=0; i<8; i++) ss += b_ss[i];
        
        float inv_std = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        __m256 v_inv = _mm256_set1_ps(inv_std);
        __m256 v_one = _mm256_set1_ps(1.0f);

        for(int i=0; i<128; i+=8){
            __m256 v_w = _mm256_set_ps(
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+7]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+6]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+5]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+4]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+3]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+2]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+1]))),
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(b->rnn_norm_w[i+0])))
            );
            __m256 v_in = _mm256_loadu_ps(&head_in[i]);
            __m256 v_zi = _mm256_loadu_ps(&head_z[i]);
            
            // Standard SILU: x / (1 + exp(-x))
            // We'll keep it scalar for now inside the SIMD loop for simplicity or use a simple approx if needed.
            float b_z[8]; _mm256_storeu_ps(b_z, v_zi);
            float b_silu[8]; for(int k=0; k<8; k++) b_silu[k] = silu(b_z[k]);
            __m256 v_silu = _mm256_loadu_ps(b_silu);

            __m256 v_res = _mm256_mul_ps(_mm256_mul_ps(v_in, v_inv), _mm256_add_ps(v_one, v_w));
            _mm256_storeu_ps(&head_out[i], _mm256_mul_ps(v_res, v_silu));
        }
    }

    // 5. Output Projection
    ninja_gemm_lut_avx2(1024, 2048, out_gated, b->rnn_attn[4], out);
}
