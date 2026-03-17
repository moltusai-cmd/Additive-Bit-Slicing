#include "ninja_engine.h"
#include <immintrin.h>
#include <math.h>

void ninja_rmsnorm(float* x, float16* weight, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv_std = 1.0f / sqrtf(ss / dim + 1e-6f);
    
    for (int i = 0; i < dim; i++) {
        float w = weight ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(weight[i]))) : 0.0f;
        x[i] = x[i] * inv_std * (1.0f + w);
    }
}

void ninja_softmax(float* x, int n) {
    float max_val = -1e10f;
    for (int i = 0; i < n; i++) if (x[i] > max_val) max_val = x[i];
    
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    
    for (int i = 0; i < n; i++) x[i] /= sum;
}
