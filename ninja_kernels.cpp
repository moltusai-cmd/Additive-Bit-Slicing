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
    if (g_size == 0) g_size = 1;

    for (uint32_t s = 0; s < layer->num_slices; s++) {
        const uint8_t* packed = layer->slices[s].packed_weights;
        const float16* scales = layer->slices[s].scales;
        uint32_t k_padded = layer->slices[s].k_padded;
        uint32_t num_groups = layer->slices[s].scales_len / (2 * M); 

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < M; i += 8) {
            __m256 v_sum[8];
            for (int r = 0; r < 8; r++) v_sum[r] = _mm256_setzero_ps();

            const uint8_t* p[8];
            float s_local[8][1024]; 

            for (int r = 0; r < 8; r++) {
                int row = (i + r < M) ? (i + r) : (M - 1);
                p[r] = packed + row * (k_padded / 4);
                for (uint32_t g = 0; g < num_groups; g++) {
                    s_local[r][g] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[row * num_groups + g])));
                }
            }

            for (int j = 0; j < K; j += 8) {
                __m256 v_x = _mm256_loadu_ps(&x[j]);
                int gs = j / g_size;

                for (int r = 0; r < 8; r++) {
                    __m128 w_lo = _mm_loadu_ps(unpack_2bit[p[r][j/4]]);
                    __m128 w_hi = _mm_loadu_ps(unpack_2bit[p[r][j/4+1]]);
                    __m256 v_w = _mm256_insertf128_ps(_mm256_castps128_ps256(w_lo), w_hi, 1);
                    v_sum[r] = _mm256_fmadd_ps(v_x, _mm256_mul_ps(v_w, _mm256_set1_ps(s_local[r][gs])), v_sum[r]);
                }
            }

            for (int r = 0; r < 8; r++) {
                if (i + r < M) {
                    y_out[i + r] += hsum_float_avx(v_sum[r]);
                }
            }
        }
    }

    if (layer->bias) {
        for (int i = 0; i < M; i++) {
            y_out[i] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
        }
    }
}
