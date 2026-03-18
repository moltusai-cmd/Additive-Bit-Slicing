#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "ninja_engine.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <model.nb> [token_id]\n", argv[0]);
        return 1;
    }
    
    const char* model_path = argv[1];
    uint32_t start_token = (argc > 2) ? atoi(argv[2]) : 1;
    
    printf("🚀 Loading model: %s...\n", model_path);
    NinjaModel* model = ninja_model_load(model_path);
    if (!model) {
        printf("Failed to load model.\n");
        return 1;
    }
    
    NinjaState state;
    ninja_init_state(model, &state);
    
    printf("✨ Generating tokens starting from %u...\n", start_token);
    
    uint32_t next_token = start_token;
    
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    int num_tokens = 50;
    for (int t = 0; t < num_tokens; t++) {
        next_token = ninja_forward(model, &state, next_token);
        printf("%u ", next_token);
        fflush(stdout);
    }
    printf("\n");
    
    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    
    printf("\n--- Benchmark ---\n");
    printf("Architecture: Hybrid Qwen 3.5 (RNN + Attention)\n");
    printf("Format: BitNet 1.58b (W1.58A8 Mixed Precision)\n");
    printf("Generated: %d tokens in %.4f seconds\n", num_tokens, elapsed);
    printf("Throughput: %.2f tokens/s\n", (double)num_tokens / elapsed);
    printf("-----------------\n");
    
    // Cleanup
    ninja_model_free(model);
    ninja_free_state(&state);
    
    return 0;
}
