#include "ninja_engine.h"
#include <immintrin.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>

void ninja_embedding_lookup(const NinjaModel* model, uint32_t token_id, float* out_hidden_state) {
    if (token_id >= model->vocab_size) return;
    const float16* emb_ptr = &model->embedding_table[token_id * model->hidden_size];
    for (uint32_t i = 0; i < model->hidden_size; i += 8) {
        __m128i vh = _mm_loadu_si128((const __m128i*)&emb_ptr[i]);
        __m256 vs = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(&out_hidden_state[i], vs);
    }
}

static const int8_t BASE3_DECODE[27][3] = {
    {-1,-1,-1}, {-1,-1, 0}, {-1,-1, 1}, {-1, 0,-1}, {-1, 0, 0}, {-1, 0, 1}, {-1, 1,-1}, {-1, 1, 0}, {-1, 1, 1},
    { 0,-1,-1}, { 0,-1, 0}, { 0,-1, 1}, { 0, 0,-1}, { 0, 0, 0}, { 0, 0, 1}, { 0, 1,-1}, { 0, 1, 0}, { 0, 1, 1},
    { 1,-1,-1}, { 1,-1, 0}, { 1,-1, 1}, { 1, 0,-1}, { 1, 0, 0}, { 1, 0, 1}, { 1, 1,-1}, { 1, 1, 0}, { 1, 1, 1}
};

void ninja_gemm_triple_avx2(int M, int K, const int8_t* x_quant, const NinjaLayer* layer, float* y_out, float scale_x) {
    int g = layer->group_size;
    int k_packed = (K + 2) / 3;
    float inv_scale_x = 1.0f / (scale_x + 1e-8f);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        double row_acc = 0.0;
        for (int j = 0; j < K; j += g) {
            float sum0 = 0, sum1 = 0, sum2 = 0;
            for (int sub_j = 0; sub_j < g; sub_j++) {
                int col = j + sub_j;
                if (col >= K) break;
                int byte_idx = col / 3;
                int pos = col % 3;
                uint8_t idx0 = layer->slices[0].packed_weights[i * k_packed + byte_idx];
                uint8_t idx1 = layer->slices[1].packed_weights[i * k_packed + byte_idx];
                uint8_t idx2 = layer->slices[2].packed_weights[i * k_packed + byte_idx];
                sum0 += (float)x_quant[col] * BASE3_DECODE[idx0][pos];
                sum1 += (float)x_quant[col] * BASE3_DECODE[idx1][pos];
                sum2 += (float)x_quant[col] * BASE3_DECODE[idx2][pos];
            }
            int scale_idx = (i * (K / g)) + (j / g);
            float sc0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[0].scales[scale_idx])));
            float sc1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[1].scales[scale_idx])));
            float sc2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->slices[2].scales[scale_idx])));
            row_acc += (double)(sum0 * sc0 + sum1 * sc1 + sum2 * sc2);
        }
        float row_final = (float)(row_acc * inv_scale_x);
        if (layer->bias) row_final += _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(layer->bias[i])));
        y_out[i] = row_final;
    }
}
