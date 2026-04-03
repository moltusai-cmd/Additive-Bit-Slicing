#include "ninja_engine.h"
#include <immintrin.h>
#include <cmath>
#include <algorithm>

static inline float fp16_to_fp32(float16 h) {
    uint32_t h32 = h;
    uint32_t sign = (h32 & 0x8000) << 16;
    uint32_t exp  = (h32 & 0x7C00) >> 10;
    uint32_t mant = (h32 & 0x03FF) << 13;
    if (exp == 0x1F) exp = 0xFF;
    else if (exp == 0) exp = 0;
    else exp += 127 - 15;
    uint32_t res = sign | (exp << 23) | mant;
    union { uint32_t u; float f; } u;
    u.u = res;
    return u.f;
}

extern "C" {

void ninja_gemm_w1a8_v17(const NinjaLayer* layer, const float* x, float* y_out) {
    const int M = (int)layer->M;
    const int K = (int)layer->K;
    const uint8_t* __restrict__ data = layer->golden_blocks;

    #pragma omp parallel for
    for (int i = 0; i < M; i++) {
        const uint8_t* __restrict__ row_ptr = data + (i * (K / 16) * 32);
        
        __m256 row_sum_vec = _mm256_setzero_ps();
        __m256i sign_bit = _mm256_set1_epi32(0x80000000);

        for (int j = 0; j < K; j += 16) {
            const uint8_t* __restrict__ block = row_ptr + (j / 16) * 32;
            const uint8_t* __restrict__ weights = block;
            const float16* __restrict__ scales = (const float16*)(block + 16);
            
            float sf[8];
            for (int s = 0; s < 8; s++) sf[s] = fp16_to_fp32(scales[s]);

            __m256 x1 = _mm256_loadu_ps(&x[j]);
            __m256 x2 = _mm256_loadu_ps(&x[j+8]);

            __m256i w32_1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)&weights[0]));
            __m256i w32_2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)&weights[8]));

            for (int s = 0; s < 8; s++) {
                __m256 scale = _mm256_set1_ps(sf[s]);

                __m256i shift = _mm256_set1_epi32(31 - s);
                __m256i bit_msb_1 = _mm256_sllv_epi32(w32_1, shift);
                __m256i bit_msb_2 = _mm256_sllv_epi32(w32_2, shift);

                // Flip sign bit of X if weight bit is 0 (branchless logic)
                __m256i flip_mask_1 = _mm256_andnot_si256(bit_msb_1, sign_bit);
                __m256i flip_mask_2 = _mm256_andnot_si256(bit_msb_2, sign_bit);

                __m256 x1_signed = _mm256_xor_ps(x1, _mm256_castsi256_ps(flip_mask_1));
                __m256 x2_signed = _mm256_xor_ps(x2, _mm256_castsi256_ps(flip_mask_2));

                __m256 combined = _mm256_add_ps(x1_signed, x2_signed);
                row_sum_vec = _mm256_fmadd_ps(combined, scale, row_sum_vec);
            }
        }
        
        float fs[8];
        _mm256_storeu_ps(fs, row_sum_vec);
        y_out[i] = fs[0] + fs[1] + fs[2] + fs[3] + fs[4] + fs[5] + fs[6] + fs[7];
    }
}

void ninja_rmsnorm(float* x, float16* weight, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / dim + 1e-6f);
    for (int i = 0; i < dim; i++) x[i] = x[i] * ss * (1.0f + fp16_to_fp32(weight[i]));
}

void ninja_rmsnorm_multi(float* x, float16* weight, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / dim + 1e-6f);
    for (int i = 0; i < dim; i++) x[i] = x[i] * ss * fp16_to_fp32(weight[i]);
}

void ninja_softmax(float* x, int n) {
    float max_val = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void ninja_embedding_lookup(const NinjaModel* model, uint32_t token_id, float* out_x) {
    if (token_id >= model->vocab_size) token_id = 0;
    float16* emb = model->embedding_table + (token_id * model->hidden_size);
    for (int i = 0; i < (int)model->hidden_size; i++) out_x[i] = fp16_to_fp32(emb[i]);
}

}
