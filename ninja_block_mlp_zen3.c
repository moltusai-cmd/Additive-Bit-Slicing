#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define VN 8

static const int8_t BASE3_DECODE[27][3] = {
    {-1,-1,-1}, {-1,-1, 0}, {-1,-1, 1}, {-1, 0,-1}, {-1, 0, 0}, {-1, 0, 1}, {-1, 1,-1}, {-1, 1, 0}, {-1, 1, 1},
    { 0,-1,-1}, { 0,-1, 0}, { 0,-1, 1}, { 0, 0,-1}, { 0, 0, 0}, { 0, 0, 1}, { 0, 1,-1}, { 0, 1, 0}, { 0, 1, 1},
    { 1,-1,-1}, { 1,-1, 0}, { 1,-1, 1}, { 1, 0,-1}, { 1, 0, 0}, { 1, 0, 1}, { 1, 1,-1}, { 1, 1, 0}, { 1, 1, 1}
};

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static inline float get_scale_x_avx2(const float* x, int dim) {
    __m256 max_vec = _mm256_set1_ps(0.0f);
    for (int i = 0; i < dim; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(&x[i]);
        __m256 abs_vec = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x_vec);
        max_vec = _mm256_max_ps(max_vec, abs_vec);
    }
    __m128 max_low = _mm256_castps256_ps128(max_vec);
    __m128 max_high = _mm256_extractf128_ps(max_vec, 1);
    __m128 max = _mm_max_ps(max_low, max_high);
    max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    max = _mm_max_ss(max, _mm_moveldup_ps(max));
    float max_val = _mm_cvtss_f32(max);
    return 127.0f / (max_val + 1e-8f);
}

static inline void swiglu_avx2_zen3(float* gate, float* up, int size) {
    for (int i = 0; i < size; i += 8) {
        float g_vals[8], u_vals[8], out_vals[8];
        memcpy(g_vals, &gate[i], 8 * sizeof(float));
        memcpy(u_vals, &up[i], 8 * sizeof(float));
        
        for (int j = 0; j < 8; j++) {
            out_vals[j] = silu(g_vals[j]) * u_vals[j];
        }
        
        _mm256_storeu_ps(&gate[i], _mm256_loadu_ps(out_vals));
    }
}

static inline void quantize_avx2(const float* x, int8_t* x_q, int dim, float scale) {
    __m256 scale_vec = _mm256_set1_ps(scale);
    for (int i = 0; i < dim; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(&x[i]);
        __m256 scaled = _mm256_mul_ps(x_vec, scale_vec);
        
        __m256 rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i rounded_i = _mm256_cvtps_epi32(rounded);
        
        int32_t vals[8];
        _mm256_storeu_si256((__m256i*)vals, rounded_i);
        
        x_q[i] = (int8_t)vals[0];
        x_q[i+1] = (int8_t)vals[1];
        x_q[i+2] = (int8_t)vals[2];
        x_q[i+3] = (int8_t)vals[3];
        x_q[i+4] = (int8_t)vals[4];
        x_q[i+5] = (int8_t)vals[5];
        x_q[i+6] = (int8_t)vals[6];
        x_q[i+7] = (int8_t)vals[7];
    }
}

#define VN 8

void ninja_gemm_1024x3584_zen3(const int8_t* x_quant, const NinjaLayer* layer, float* y_out, float scale_x) {
    const int M = 3584;
    const int K = 1024;
    const int g = layer->group_size;
    const int k_packed = (K + 2) / 3;
    const float inv_scale_x = 1.0f / (scale_x + 1e-8f);
    
    const int BM = 64;
    const int BK = 64;
    
    #pragma omp parallel for schedule(static)
    for (int m_block = 0; m_block < M; m_block += BM) {
        int m_end = (m_block + BM) > M ? M : (m_block + BM);
        
        for (int i = m_block; i < m_end; i += VN) {
            int i_end = (i + VN) > m_end ? m_end : (i + VN);
            
            __m256 acc0[VN] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 acc1[VN] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 acc2[VN] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            
            for (int k_block = 0; k_block < K; k_block += BK) {
                int k_end = (k_block + BK) > K ? K : (k_block + BK);
                
                for (int k = k_block; k < k_end; k++) {
                    int byte_idx = k / 3;
                    int pos = k % 3;
                    
                    for (int v = 0; v < (i_end - i); v++) {
                        int row = i + v;
                        uint8_t idx0 = layer->slices[0].packed_weights[row * k_packed + byte_idx];
                        uint8_t idx1 = layer->slices[1].packed_weights[row * k_packed + byte_idx];
                        uint8_t idx2 = layer->slices[2].packed_weights[row * k_packed + byte_idx];
                        
                        int8_t x_val = x_quant[k];
                        
                        acc0[v] = _mm256_add_ps(acc0[v], _mm256_set1_ps(x_val * BASE3_DECODE[idx0][pos]));
                        acc1[v] = _mm256_add_ps(acc1[v], _mm256_set1_ps(x_val * BASE3_DECODE[idx1][pos]));
                        acc2[v] = _mm256_add_ps(acc2[v], _mm256_set1_ps(x_val * BASE3_DECODE[idx2][pos]));
                    }
                }
                
                int g_idx = (k_block / g);
                if (g_idx * g + g <= k_end) {
                    float sc0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[0].scales[(i * (K / g)) + g_idx])));
                    float sc1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[1].scales[(i * (K / g)) + g_idx])));
                    float sc2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[2].scales[(i * (K / g)) + g_idx])));
                    
                    __m256 sc0_vec = _mm256_set1_ps(sc0);
                    __m256 sc1_vec = _mm256_set1_ps(sc1);
                    __m256 sc2_vec = _mm256_set1_ps(sc2);
                    __m256 inv_scale_x_vec = _mm256_set1_ps(inv_scale_x);
                    
                    for (int v = 0; v < (i_end - i); v++) {
                        __m256 combined = _mm256_add_ps(_mm256_mul_ps(acc0[v], sc0_vec),
                                          _mm256_add_ps(_mm256_mul_ps(acc1[v], sc1_vec),
                                          _mm256_mul_ps(acc2[v], sc2_vec)));
                        combined = _mm256_mul_ps(combined, inv_scale_x_vec);
                        
                        float result = 0.0f;
                        result += combined[0] + combined[1] + combined[2] + combined[3];
                        result += combined[4] + combined[5] + combined[6] + combined[7];
                        
                        y_out[i + v] = result;
                        acc0[v] = _mm256_setzero_ps();
                        acc1[v] = _mm256_setzero_ps();
                        acc2[v] = _mm256_setzero_ps();
                    }
                }
            }
            
            for (int v = 0; v < (i_end - i); v++) {
                if (layer->bias) {
                    y_out[i + v] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i + v])));
                }
            }
        }
    }
}

void ninja_gemm_3584x1024_zen3(const int8_t* x_quant, const NinjaLayer* layer, float* y_out, float scale_x) {
    const int M = 1024;
    const int K = 3584;
    const int g = layer->group_size;
    const int k_packed = (K + 2) / 3;
    const float inv_scale_x = 1.0f / (scale_x + 1e-8f);
    
    const int BM = 32;
    const int BK = 32;
    
    #pragma omp parallel for schedule(static)
    for (int m_block = 0; m_block < M; m_block += BM) {
        int m_end = (m_block + BM) > M ? M : (m_block + BM);
        
        for (int i = m_block; i < m_end; i++) {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            
            int scale_idx_base = (i * (K / g));
            
            for (int k_block = 0; k_block < K; k_block += BK) {
                int k_end = (k_block + BK) > K ? K : (k_block + BK);
                
                for (int k = k_block; k < k_end; k++) {
                    int byte_idx = k / 3;
                    int pos = k % 3;
                    
                    uint8_t idx0 = layer->slices[0].packed_weights[i * k_packed + byte_idx];
                    uint8_t idx1 = layer->slices[1].packed_weights[i * k_packed + byte_idx];
                    uint8_t idx2 = layer->slices[2].packed_weights[i * k_packed + byte_idx];
                    
                    int8_t x_val = x_quant[k];
                    
                    acc0 = _mm256_add_ps(acc0, _mm256_set1_ps(x_val * BASE3_DECODE[idx0][pos]));
                    acc1 = _mm256_add_ps(acc1, _mm256_set1_ps(x_val * BASE3_DECODE[idx1][pos]));
                    acc2 = _mm256_add_ps(acc2, _mm256_set1_ps(x_val * BASE3_DECODE[idx2][pos]));
                }
                
                int g_idx = (k_block / g);
                if (g_idx * g + g <= k_end && scale_idx_base + g_idx < (i * (K / g)) + (K / g)) {
                    float sc0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[0].scales[scale_idx_base + g_idx])));
                    float sc1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[1].scales[scale_idx_base + g_idx])));
                    float sc2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[2].scales[scale_idx_base + g_idx])));
                    
                    __m256 combined = _mm256_add_ps(_mm256_mul_ps(acc0, _mm256_set1_ps(sc0)),
                                      _mm256_add_ps(_mm256_mul_ps(acc1, _mm256_set1_ps(sc1)),
                                      _mm256_mul_ps(acc2, _mm256_set1_ps(sc2))));
                    combined = _mm256_mul_ps(combined, _mm256_set1_ps(inv_scale_x));
                    
                    float result = 0.0f;
                    result += combined[0] + combined[1] + combined[2] + combined[3];
                    result += combined[4] + combined[5] + combined[6] + combined[7];
                    
                    y_out[i] = result;
                    
                    acc0 = _mm256_setzero_ps();
                    acc1 = _mm256_setzero_ps();
                    acc2 = _mm256_setzero_ps();
                }
            }
            
            if (layer->bias) {
                y_out[i] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
            }
        }
    }
}

void ninja_block_mlp_zen3(const NinjaModel* model, int layer_idx, float* x, float* out) {
    const int d_model = 1024;
    const int inter_size = 3584;
    
    NinjaBlock* b = &model->blocks[layer_idx];
    
    float scale_x = get_scale_x_avx2(x, d_model);
    int8_t x_q[1024];
    quantize_avx2(x, x_q, d_model, scale_x);

    float gate[3584], up[3584];
    
    ninja_gemm_1024x3584_zen3(x_q, b->mlp[0], gate, scale_x);
    ninja_gemm_1024x3584_zen3(x_q, b->mlp[1], up, scale_x);

    swiglu_avx2_zen3(gate, up, inter_size);

    float scale_mlp = get_scale_x_avx2(gate, inter_size);
    int8_t mlp_q[3584];
    quantize_avx2(gate, mlp_q, inter_size, scale_mlp);

    ninja_gemm_3584x1024_zen3(mlp_q, b->mlp[2], out, scale_mlp);
}
