#include "ninja_engine.h"
#include <immintrin.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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
    memset(y_out, 0, M * sizeof(float));
    if (layer->num_slices == 0) return;

    int g_size = layer->group_size;
    if (g_size == 0) g_size = 1;

    for (uint32_t s = 0; s < layer->num_slices; s++) {
        uint8_t* packed = layer->slices[s].packed_weights;
        float16* scales = layer->slices[s].scales;
        uint32_t k_padded = layer->slices[s].k_padded;
        
        // IMPORTANT: The number of groups per row is based on the actual K,
        // which matches what the Python exporter produces.
        uint32_t num_groups = layer->slices[s].scales_len / (2 * M); 

        #pragma omp parallel for
        for (int i = 0; i < M; i++) {
            float sum = 0.0f;
            const uint8_t* row_packed = packed + i * (k_padded / 3);
            const float16* row_scales = scales + i * num_groups;

            for (int j = 0; j < K; j += 3) {
                int8_t idx = (int8_t)row_packed[j / 3];
                int w0 = (idx / 9) - 1;
                int w1 = (idx % 9) / 3 - 1;
                int w2 = (idx % 3) - 1;
                
                float s0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(row_scales[j / g_size])));
                float s1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(row_scales[(j+1) / g_size])));
                float s2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(row_scales[(j+2) / g_size])));

                sum += x[j] * (float)w0 * s0;
                if (j + 1 < K) sum += x[j+1] * (float)w1 * s1;
                if (j + 2 < K) sum += x[j+2] * (float)w2 * s2;
            }
            y_out[i] += sum;
        }
    }

    if (layer->bias) {
        for (int i = 0; i < M; i++) {
            y_out[i] += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
        }
    }
}
