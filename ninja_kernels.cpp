#include "ninja_engine.h"
#include <immintrin.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// 2-bit Unpack Table: 1 byte (4 weights) -> 4 floats
static float unpack_2bit[256][4];
static int tbl_init = 0;

extern "C" void init_unpack_table() {
    if (tbl_init) return;
    for (int i = 0; i < 256; i++) {
        // [w3 w2 w1 w0] where each is 2 bits
        unpack_2bit[i][0] = (float)((i & 0x03) - 1);
        unpack_2bit[i][1] = (float)(((i >> 2) & 0x03) - 1);
        unpack_2bit[i][2] = (float)(((i >> 4) & 0x03) - 1);
        unpack_2bit[i][3] = (float)(((i >> 6) & 0x03) - 1);
    }
    tbl_init = 1;
}

void ninja_embedding_lookup(const NinjaModel* model, uint32_t token_id, float* out_hidden_state) {
    if (token_id >= model->vocab_size) return;
    const float16* emb_ptr = &model->embedding_table[token_id * model->hidden_size];
    for (uint32_t i = 0; i < model->hidden_size; i += 8) {
        __m128i vh = _mm_loadu_si128((const __m128i*)&emb_ptr[i]);
        __m256 vs = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(&out_hidden_state[i], vs);
    }
}

void ninja_gemm_lut_avx2(int M, int K, const float* x, const NinjaLayer* layer, float* y_out) {
    init_unpack_table();
    memset(y_out, 0, M * sizeof(float));
    if (layer->num_slices == 0) return;

    int g_size = layer->group_size;
    if (g_size == 0) g_size = 1;

    for (uint32_t s = 0; s < layer->num_slices; s++) {
        const uint8_t* packed = layer->slices[s].packed_weights;
        const float16* scales = layer->slices[s].scales;
        uint32_t k_padded = layer->slices[s].k_padded;
        uint32_t num_groups = layer->slices[s].scales_len / (2 * M); 

        #pragma omp parallel
        {
            alignas(32) float w_buf[8192];
            
            #pragma omp for schedule(dynamic, 8)
            for (int i = 0; i < M; i++) {
                const uint8_t* row_packed = packed + i * (k_padded / 4);
                const float16* row_scales_f16 = scales + i * num_groups;
                
                // 1. Unpack 4 weights per byte into L1 buffer (Very Fast)
                for (uint32_t p = 0; p < k_padded / 4; p++) {
                    uint8_t idx = row_packed[p];
                    float* target = &w_buf[p * 4];
                    float* source = unpack_2bit[idx];
                    // Using SSE for 4-float copy
                    _mm_storeu_ps(target, _mm_loadu_ps(source));
                }

                // 2. AVX2 Dot Product (FMA)
                __m256 v_sum = _mm256_setzero_ps();
                int j = 0;
                for (; j <= K - 8; j += 8) {
                    __m256 v_x = _mm256_loadu_ps(&x[j]);
                    __m256 v_w = _mm256_load_ps(&w_buf[j]);
                    
                    // Fetch scale per group
                    float s_val = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(row_scales_f16[j / g_size])));
                    __m256 v_s = _mm256_set1_ps(s_val);
                    
                    v_sum = _mm256_fmadd_ps(v_x, _mm256_mul_ps(v_w, v_s), v_sum);
                }
                
                float buffer[8];
                _mm256_storeu_ps(buffer, v_sum);
                float sum = buffer[0] + buffer[1] + buffer[2] + buffer[3] + 
                            buffer[4] + buffer[5] + buffer[6] + buffer[7];
                
                // Remainder
                for (; j < K; j++) {
                    float s_val = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(row_scales_f16[j / g_size])));
                    sum += x[j] * w_buf[j] * s_val;
                }
                y_out[i] += sum;
            }
        }
    }

    if (layer->bias) {
        for (int i = 0; i < M; i++) {
            y_out[i] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
        }
    }
}
