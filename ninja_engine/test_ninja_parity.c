#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <immintrin.h>

void compare(const char* name, float* c, const char* ref_file, int n) {
    float* ref = malloc(n * sizeof(float));
    FILE* f = fopen(ref_file, "rb");
    if (!f) { printf("  ⚠️ Skipping %s (no ref file)\n", name); free(ref); return; }
    fread(ref, sizeof(float), n, f);
    fclose(f);
    float max_diff = 0;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(c[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  %-15s | Max Diff: %e | %s\n", name, max_diff, max_diff < 1e-4 ? "✅" : "❌");
    if (max_diff >= 1e-4) {
        printf("    C[0]: %.10f | Ref[0]: %.10f\n", c[0], ref[0]);
    }
    free(ref);
}

void ninja_gemm_slice0_only(int M, int K, const float* x, const NinjaLayer* layer, float* y_out) {
    memset(y_out, 0, M * sizeof(float));
    if (layer->num_slices == 0) return;
    int g_size = layer->group_size;
    uint8_t* packed = layer->slices[0].packed_weights;
    float16* scales = layer->slices[0].scales;
    uint32_t k_padded = layer->slices[0].k_padded;
    for (int i = 0; i < M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < K; j += 3) {
            int8_t idx = (int8_t)packed[i * (k_padded / 3) + (j / 3)];
            int w0 = (idx / 9) - 1;
            int w1 = (idx % 9) / 3 - 1;
            int w2 = (idx % 3) - 1;
            float s0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[i * (k_padded / g_size) + (j/g_size)])));
            float s1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[i * (k_padded / g_size) + ((j+1)/g_size)])));
            float s2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(scales[i * (k_padded / g_size) + ((j+2)/g_size)])));
            if (i == 352 && j == 0 && M == 6144) {
                printf("  C Debug row 352: idx=%d, w=[%d,%d,%d], s=%.6f\n", idx, w0, w1, w2, s0);
            }
            sum += x[j] * (float)w0 * s0;
            if (j + 1 < K) sum += x[j+1] * (float)w1 * s1;
            if (j + 2 < K) sum += x[j+2] * (float)w2 * s2;
        }
        y_out[i] = sum;
    }
}

int main() {
    printf("🧪 GRANULAR RNN PARITY CHECK (LAYER 0, SLICE 0 ONLY) 🧪\n");
    NinjaModel* model = ninja_model_load("qwen3.5-0.8b-ninja.nb");
    float x_norm[1024];
    FILE* f = fopen("parity_x_norm.bin", "rb");
    if (f) { fread(x_norm, sizeof(float), 1024, f); fclose(f); }

    NinjaBlock* b = &model->blocks[0];
    
    float qkv[6144], z[2048], gate_b[16], gate_a[16];
    ninja_gemm_slice0_only(6144, 1024, x_norm, b->rnn_attn[0], qkv);
    ninja_gemm_slice0_only(2048, 1024, x_norm, b->rnn_attn[1], z);
    ninja_gemm_slice0_only(16,   1024, x_norm, b->rnn_attn[2], gate_b);
    ninja_gemm_slice0_only(16,   1024, x_norm, b->rnn_attn[3], gate_a);

    compare("qkv s0", qkv, "parity_attn_qkv.bin", 6144);
    compare("z s0", z, "parity_attn_z.bin", 2048);
    compare("gate_b s0", gate_b, "parity_attn_b.bin", 16);
    compare("gate_a s0", gate_a, "parity_attn_a.bin", 16);

    ninja_model_free(model);
    return 0;
}
