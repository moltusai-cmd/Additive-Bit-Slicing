#include <stdio.h>
#include <stdlib.h>
#include "ninja_lut_kernels.h"
#include <math.h>

void ref_gemm(int M, int K, const float* A, const float* B, float* C) {
    for (int i=0; i<M; i++) {
        C[i] = 0;
        for (int k=0; k<K; k++) {
            C[i] += B[i*K+k] * A[k];
        }
    }
}

int main() {
    int M = 256, K = 96;
    float* act = (float*)malloc(K * sizeof(float));
    float* w = (float*)malloc(M * K * sizeof(float));
    float* ref_out = (float*)malloc(M * sizeof(float));
    float* lut_out = (float*)malloc(M * sizeof(float));
    
    for(int i=0; i<K; i++) act[i] = (float)(rand()%100)/100.0f - 0.5f;
    for(int i=0; i<M*K; i++) w[i] = (rand()%3) - 1.0f;
    
    ref_gemm(M, K, act, w, ref_out);
    
    // the packing logic and kernel requires some testing...
    printf("Wrote test stub\n");
    return 0;
}
