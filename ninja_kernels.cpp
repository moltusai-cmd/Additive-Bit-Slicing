#include "ninja_engine.h"
#include <immintrin.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float unpack_2bit[256][4];
static int tbl_init = 0;

extern "C" void init_unpack_table() {
    if (tbl_init) return;
    for (int i = 0; i < 256; i++) {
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

static inline float hsum_float_avx(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

void ninja_gemm_lut_avx2(int M, int K, const float* x, const NinjaLayer* layer, float* y_out) {
    init_unpack_table();
    memset(y_out, 0, M * sizeof(float));
    if (layer->num_slices == 0) return;

    int g_size = layer->group_size;
    if (g_size == 0) g_size = 8;

    for (uint32_t s = 0; s < layer->num_slices; s++) {
        const uint8_t* packed = layer->slices[s].packed_weights;
        const float16* scales = layer->slices[s].scales;
        uint32_t k_padded = layer->slices[s].k_padded;
        uint32_t num_groups = layer->slices[s].scales_len / (2 * layer->slices[s].M); 

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (M / 8) * 8; i += 8) {
            __m256 v_sum0 = _mm256_setzero_ps(); __m256 v_sum1 = _mm256_setzero_ps();
            __m256 v_sum2 = _mm256_setzero_ps(); __m256 v_sum3 = _mm256_setzero_ps();
            __m256 v_sum4 = _mm256_setzero_ps(); __m256 v_sum5 = _mm256_setzero_ps();
            __m256 v_sum6 = _mm256_setzero_ps(); __m256 v_sum7 = _mm256_setzero_ps();

            const uint8_t* p0 = packed + (i+0)*(k_padded/4); const uint8_t* p1 = packed + (i+1)*(k_padded/4);
            const uint8_t* p2 = packed + (i+2)*(k_padded/4); const uint8_t* p3 = packed + (i+3)*(k_padded/4);
            const uint8_t* p4 = packed + (i+4)*(k_padded/4); const uint8_t* p5 = packed + (i+5)*(k_padded/4);
            const uint8_t* p6 = packed + (i+6)*(k_padded/4); const uint8_t* p7 = packed + (i+7)*(k_padded/4);

            for (int j = 0; j < K; j += 8) {
                __m256 v_x = _mm256_loadu_ps(&x[j]);
                int gs = j / g_size;
                int j4 = j / 4;

                // Software Prefetch Weights
                _mm_prefetch((const char*)(p0 + j4 + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(p4 + j4 + 128), _MM_HINT_T0);

                #define DO_FMA_PREFETCH(p_ptr, v_sum, row_off) { \
                    __m256 v_w = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(unpack_2bit[p_ptr[j4]])), _mm_loadu_ps(unpack_2bit[p_ptr[j4+1]]), 1); \
                    float s_val = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[(i+row_off)*num_groups + gs]))); \
                    v_sum = _mm256_fmadd_ps(v_x, _mm256_mul_ps(v_w, _mm256_set1_ps(s_val)), v_sum); \
                }

                DO_FMA_PREFETCH(p0, v_sum0, 0); DO_FMA_PREFETCH(p1, v_sum1, 1);
                DO_FMA_PREFETCH(p2, v_sum2, 2); DO_FMA_PREFETCH(p3, v_sum3, 3);
                DO_FMA_PREFETCH(p4, v_sum4, 4); DO_FMA_PREFETCH(p5, v_sum5, 5);
                DO_FMA_PREFETCH(p6, v_sum6, 6); DO_FMA_PREFETCH(p7, v_sum7, 7);
            }

            y_out[i+0] += hsum_float_avx(v_sum0); y_out[i+1] += hsum_float_avx(v_sum1);
            y_out[i+2] += hsum_float_avx(v_sum2); y_out[i+3] += hsum_float_avx(v_sum3);
            y_out[i+4] += hsum_float_avx(v_sum4); y_out[i+5] += hsum_float_avx(v_sum5);
            y_out[i+6] += hsum_float_avx(v_sum6); y_out[i+7] += hsum_float_avx(v_sum7);
        }

        for (int i = (M / 8) * 8; i < M; i++) {
            __m256 v_sum = _mm256_setzero_ps();
            const uint8_t* p = packed + i * (k_padded / 4);
            for (int j = 0; j < K; j += 8) {
                __m256 v_x = _mm256_loadu_ps(&x[j]);
                __m256 v_w = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(unpack_2bit[p[j/4]])), _mm_loadu_ps(unpack_2bit[p[j/4+1]]), 1);
                float s_val = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[i * num_groups + j / g_size])));
                v_sum = _mm256_fmadd_ps(v_x, _mm256_mul_ps(v_w, _mm256_set1_ps(s_val)), v_sum);
            }
            y_out[i] += hsum_float_avx(v_sum);
        }
    }

    if (layer->bias) {
        for (int i = 0; i < M; i++) {
            y_out[i] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
        }
    }
}
