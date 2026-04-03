#ifndef NINJA_LUT_KERNELS_H
#define NINJA_LUT_KERNELS_H

#include <string.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>

#define BK2 32
#define BATCH_SIZE 1

#if defined __AVX2__
inline void _mm256_merge_epi32(const __m256i v0, const __m256i v1, __m256i *vl, __m256i *vh) {
    __m256i va = _mm256_permute4x64_epi64(v0, _MM_SHUFFLE(3, 1, 2, 0));
    __m256i vb = _mm256_permute4x64_epi64(v1, _MM_SHUFFLE(3, 1, 2, 0));
    *vl = _mm256_unpacklo_epi32(va, vb);
    *vh = _mm256_unpackhi_epi32(va, vb);
}
inline void _mm256_merge_epi64(const __m256i v0, const __m256i v1, __m256i *vl, __m256i *vh) {
    __m256i va = _mm256_permute4x64_epi64(v0, _MM_SHUFFLE(3, 1, 2, 0));
    __m256i vb = _mm256_permute4x64_epi64(v1, _MM_SHUFFLE(3, 1, 2, 0));
    *vl = _mm256_unpacklo_epi64(va, vb);
    *vh = _mm256_unpackhi_epi64(va, vb);
}
inline void _mm256_merge_si128(const __m256i v0, const __m256i v1, __m256i *vl, __m256i *vh) {
    *vl = _mm256_permute2x128_si256(v0, v1, _MM_SHUFFLE(0, 2, 0, 0));
    *vh = _mm256_permute2x128_si256(v0, v1, _MM_SHUFFLE(0, 3, 0, 1));
}
inline void Transpose_8_8(__m256i *v0, __m256i *v1, __m256i *v2, __m256i *v3, __m256i *v4, __m256i *v5, __m256i *v6, __m256i *v7) {
    __m256i w0, w1, w2, w3, w4, w5, w6, w7;
    __m256i x0, x1, x2, x3, x4, x5, x6, x7;
    _mm256_merge_epi32(*v0, *v1, &w0, &w1);
    _mm256_merge_epi32(*v2, *v3, &w2, &w3);
    _mm256_merge_epi32(*v4, *v5, &w4, &w5);
    _mm256_merge_epi32(*v6, *v7, &w6, &w7);
    _mm256_merge_epi64(w0, w2, &x0, &x1);
    _mm256_merge_epi64(w1, w3, &x2, &x3);
    _mm256_merge_epi64(w4, w6, &x4, &x5);
    _mm256_merge_epi64(w5, w7, &x6, &x7);
    _mm256_merge_si128(x0, x4, v0, v1);
    _mm256_merge_si128(x1, x5, v2, v3);
    _mm256_merge_si128(x2, x6, v4, v5);
    _mm256_merge_si128(x3, x7, v6, v7);
}
#endif

inline int32_t per_tensor_quant(int k, float* lut_scale, float* b) {
#if defined __AVX2__
    __m256 max_vec = _mm256_set1_ps(0.f);
    const __m256 vec_sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < k / 8; i++) {
        __m256 vec_b = _mm256_loadu_ps(b + i * 8);
        __m256 vec_babs = _mm256_andnot_ps(vec_sign, vec_b);
        max_vec = _mm256_max_ps(vec_babs, max_vec);
    }
    __m128 max1 = _mm_max_ps(_mm256_extractf128_ps(max_vec, 1), _mm256_castps256_ps128(max_vec));
    max1 = _mm_max_ps(max1, _mm_movehl_ps(max1, max1));
    max1 = _mm_max_ss(max1, _mm_movehdup_ps(max1));
    float amax = _mm_cvtss_f32(max1);
    float scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *lut_scale = scale;
#endif
    return 0;
}

template<int K_TOTAL>
inline int32_t three_lut_ctor(int8_t* qlut, float* b, float* lut_scale) {
#if defined __AVX2__
    __m256i vec_lut[16];
    const __m256i vec_bi = _mm256_set_epi32(84, 72, 60, 48, 36, 24, 12, 0);
    float scale = *lut_scale;
    __m256i shuffle_mask = _mm256_set_epi8(0x0f,0x0d,0x0b,0x09,0x07,0x05,0x03,0x01,0x0e,0x0c,0x0a,0x08,0x06,0x04,0x02,0x00,0x0f,0x0d,0x0b,0x09,0x07,0x05,0x03,0x01,0x0e,0x0c,0x0a,0x08,0x06,0x04,0x02,0x00);
    
    for (int k = 0; k < K_TOTAL / 96; k++) { 
        __m256 vec_b0 = _mm256_i32gather_ps(b + k * 96 + 0, vec_bi, 1);
        __m256 vec_b1 = _mm256_i32gather_ps(b + k * 96 + 1, vec_bi, 1);
        __m256 vec_b2 = _mm256_i32gather_ps(b + k * 96 + 2, vec_bi, 1);
        
        __m256i v0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(vec_b0, _mm256_set1_ps(scale)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i v1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(vec_b1, _mm256_set1_ps(scale)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i v2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(vec_b2, _mm256_set1_ps(scale)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        
        vec_lut[15] = _mm256_setzero_si256();
        vec_lut[14] = _mm256_setzero_si256();
        vec_lut[13] = _mm256_add_epi32(_mm256_add_epi32(v0, v1), v2);
        vec_lut[12] = _mm256_add_epi32(v0, v1);
        vec_lut[11] = _mm256_sub_epi32(_mm256_add_epi32(v0, v1), v2);
        vec_lut[10] = _mm256_add_epi32(v0, v2);
        vec_lut[9] = v0;
        vec_lut[8] = _mm256_sub_epi32(v0, v2);
        vec_lut[7] = _mm256_add_epi32(_mm256_sub_epi32(v0, v1), v2);
        vec_lut[6] = _mm256_sub_epi32(v0, v1);
        vec_lut[5] = _mm256_sub_epi32(_mm256_sub_epi32(v0, v1), v2);
        vec_lut[4] = _mm256_add_epi32(v1, v2);
        vec_lut[3] = v1;
        vec_lut[2] = _mm256_sub_epi32(v1, v2);
        vec_lut[1] = v2;
        vec_lut[0] = _mm256_setzero_si256();
        __m256i ix[16];
        for (int g = 0; g < 16; ++g) ix[g] = vec_lut[g];
        Transpose_8_8(&ix[0], &ix[1], &ix[2], &ix[3], &ix[4], &ix[5], &ix[6], &ix[7]);
        Transpose_8_8(&ix[8], &ix[9], &ix[10], &ix[11], &ix[12], &ix[13], &ix[14], &ix[15]);
        
        for (int g = 0; g < 8; ++g) {
            ix[g] = _mm256_packs_epi32(ix[g], ix[g + 8]);
            ix[g] = _mm256_permute4x64_epi64(ix[g], 0xD8);
            ix[g] = _mm256_shuffle_epi8(ix[g], shuffle_mask);
            ix[g] = _mm256_permute4x64_epi64(ix[g], 0xD8);
            _mm256_storeu_si256((__m256i*)(qlut + k * 256 * 1 + g * 32), ix[g]);
        }
    }
#endif
    return 0;
}

inline void three_tbl_impl_6144_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 6144; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*6144), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*6144)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*6144), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*6144)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*6144), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*6144)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*6144), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*6144)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_6144_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 6144];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_6144_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 6144));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 6144; i++) {
            out_f[bs * 6144 + i] += (float)CBits[bs * 6144 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_2048_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 2048; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*2048), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*2048)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*2048), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*2048)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*2048), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*2048)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*2048), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*2048)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_2048_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 2048];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_2048_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 2048));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 2048; i++) {
            out_f[bs * 2048 + i] += (float)CBits[bs * 2048 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_4096_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 4096; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*4096), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*4096)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*4096), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*4096)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*4096), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*4096)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*4096), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*4096)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_4096_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 4096];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_4096_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 4096));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 4096; i++) {
            out_f[bs * 4096 + i] += (float)CBits[bs * 4096 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_1024_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 1024; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*1024)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_1024_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 1024];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_1024_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 1024));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 1024; i++) {
            out_f[bs * 1024 + i] += (float)CBits[bs * 1024 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_3584_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 3584; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*3584), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*3584)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*3584), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*3584)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*3584), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*3584)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*3584), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*3584)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_3584_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 3584];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_3584_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 3584));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 3584; i++) {
            out_f[bs * 3584 + i] += (float)CBits[bs * 3584 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_1024_3648(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 1024; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*1024)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*1024), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*1024)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_1024_3648(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 1024];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_1024_3648(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 1024));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 1024; i++) {
            out_f[bs * 1024 + i] += (float)CBits[bs * 1024 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_16_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 16; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*16), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*16)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*16), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*16)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*16), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*16)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*16), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*16)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_16_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 16];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_16_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 16));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 16; i++) {
            out_f[bs * 16 + i] += (float)CBits[bs * 16 + i] * s_final;
        }
    }
}

inline void three_tbl_impl_512_1056(int32_t* c, int8_t* lut, uint8_t* a) {
#ifdef __AVX2__
    const __m256i vec_mask = _mm256_set1_epi8(0x0f);
    const int KK = 96 / 3; 
    
    #pragma unroll
    for (int i = 0; i < 512; i += 32) {
        __m256i vec_as[16];
        #pragma unroll
        for (int ai = 0; ai < 16; ai++) vec_as[ai] = _mm256_loadu_si256((__m256i*)(a + i * 16 + ai * 32));

        for (int bs = 0; bs < BATCH_SIZE; bs++) {
            __m256i vec_c0 = _mm256_setzero_si256();
            __m256i vec_c1 = _mm256_setzero_si256();
            int8_t* lut_bs = lut + bs * 8192; // Max K approx

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int sub_k = 0; sub_k < 4; sub_k++) {
                    __m256i v_a = vec_as[k * 4 + sub_k];
                    __m128i k1 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 0));
                    __m128i k2 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 16));
                    __m128i k3 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 32));
                    __m128i k4 = _mm_loadu_si128((__m128i*)(lut_bs + (k*4+sub_k)*64 + 48));

                    __m256i v_top = _mm256_and_si256(_mm256_srli_epi16(v_a, 4), vec_mask);
                    __m256i v_top_f = _mm256_shuffle_epi8(_mm256_set_m128i(k1, k1), v_top);
                    __m256i v_top_s = _mm256_shuffle_epi8(_mm256_set_m128i(k2, k2), v_top);
                    __m256i v_bot = _mm256_and_si256(v_a, vec_mask);
                    __m256i v_bot_f = _mm256_shuffle_epi8(_mm256_set_m128i(k3, k3), v_bot);
                    __m256i v_bot_s = _mm256_shuffle_epi8(_mm256_set_m128i(k4, k4), v_bot);

                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_top_f, v_top_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_top_f, v_top_s));
                    vec_c0 = _mm256_add_epi16(vec_c0, _mm256_unpacklo_epi8(v_bot_f, v_bot_s));
                    vec_c1 = _mm256_add_epi16(vec_c1, _mm256_unpackhi_epi8(v_bot_f, v_bot_s));
                }
            }
            _mm256_storeu_si256((__m256i*)(c + i + bs*512), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + bs*512)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0))));
            _mm256_storeu_si256((__m256i*)(c + i + 8 + bs*512), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 8 + bs*512)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1))));
            _mm256_storeu_si256((__m256i*)(c + i + 16 + bs*512), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 16 + bs*512)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1))));
            _mm256_storeu_si256((__m256i*)(c + i + 24 + bs*512), _mm256_add_epi32(_mm256_loadu_si256((__m256i*)(c + i + 24 + bs*512)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1))));
        }
    }
#endif
}

void ninja_qgemm_lut_512_1056(void* A, void* qlut, void* Scales, void* LUT_Scales, void* C, int K_padded) {
    alignas(32) int32_t CBits[BATCH_SIZE * 512];
    memset(CBits, 0, sizeof(CBits));
    for (int k_outer = 0; k_outer < K_padded / 96; ++k_outer) {
        three_tbl_impl_512_1056(CBits, (int8_t*)qlut + k_outer * 256, (uint8_t*)A + k_outer * (96/3/2 * 512));
    }
    float* out_f = (float*)C;
    float* l_scales = (float*)LUT_Scales;
    float global_scale = ((float*)Scales)[0];
    for (int bs = 0; bs < BATCH_SIZE; bs++) {
        float s_final = global_scale / l_scales[bs];
        for (int i = 0; i < 512; i++) {
            out_f[bs * 512 + i] += (float)CBits[bs * 512 + i] * s_final;
        }
    }
}

#endif
