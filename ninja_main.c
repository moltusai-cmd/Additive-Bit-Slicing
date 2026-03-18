#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>
#include <immintrin.h>

uint32_t ninja_sample_greedy(const NinjaModel* model, float* x) {
    float global_max_logit = -1e20f;
    uint32_t best_token = 0;

    #pragma omp parallel
    {
        float local_max = -1e20f;
        uint32_t local_best = 0;
        
        #pragma omp for nowait
        for (uint32_t t = 0; t < model->vocab_size; t++) {
            const float16* weight_row = &model->lm_head_weight[t * model->hidden_size];
            __m256 v_logit = _mm256_setzero_ps();
            
            // Vectorized dot product for LM Head
            for (int j = 0; j < (int)model->hidden_size; j += 8) {
                __m256 vx = _mm256_loadu_ps(&x[j]);
                __m256 vw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)&weight_row[j]));
                v_logit = _mm256_fmadd_ps(vx, vw, v_logit);
            }
            
            // Horizontal sum
            float res[8];
            _mm256_storeu_ps(res, v_logit);
            float logit = res[0]+res[1]+res[2]+res[3]+res[4]+res[5]+res[6]+res[7];

            if (logit > local_max) { local_max = logit; local_best = t; }
        }
        #pragma omp critical
        { if (local_max > global_max_logit) { global_max_logit = local_max; best_token = local_best; } }
    }
    return best_token;
}

uint32_t ninja_forward(const NinjaModel* model, NinjaState* state, uint32_t token_id) {
    float x[1024];
    ninja_embedding_lookup(model, token_id, x);

    for (uint32_t i = 0; i < model->num_layers; i++) {
        NinjaBlock* b = &model->blocks[i];
        float residual[1024], normalized_x[1024], block_out[1024];
        memcpy(residual, x, 1024 * sizeof(float));
        memcpy(normalized_x, x, 1024 * sizeof(float));
        ninja_rmsnorm(normalized_x, b->ln1_w, 1024);

        if (b->is_rnn) {
            ninja_block_rnn(model, i, normalized_x, state->h_states[i], state->conv_states[i], block_out);
        } else {
            ninja_block_attn(model, i, normalized_x, state->k_cache[i], state->v_cache[i], state->current_pos, block_out);
        }
        for(int j=0; j<1024; j++) x[j] = residual[j] + block_out[j];

        memcpy(residual, x, 1024 * sizeof(float));
        memcpy(normalized_x, x, 1024 * sizeof(float));
        ninja_rmsnorm(normalized_x, b->ln2_w, 1024);
        ninja_block_mlp(model, i, normalized_x, block_out);
        for(int j=0; j<1024; j++) x[j] = residual[j] + block_out[j];
    }
    ninja_rmsnorm(x, model->ln_f_weight, 1024);
    state->current_pos++;
    return ninja_sample_greedy(model, x);
}

int main(int argc, char** argv) {
    int n_threads = 8;
    omp_set_num_threads(n_threads);
    printf("🥷 METAL-NINJA ENGINE v2.5 - Performance Benchmark (8 threads) 🥷\n");
    if (argc < 2) { printf("Usage: %s <model.nb>\n", argv[0]); return 1; }
    NinjaModel* model = ninja_model_load(argv[1]);
    if (!model) return 1;

    NinjaState state = {0};
    for(int i=0; i<24; i++) {
        state.h_states[i] = calloc(262144, sizeof(float));
        state.conv_states[i] = calloc(6144 * 3, sizeof(float));
        state.k_cache[i] = calloc(1024 * 512, sizeof(float));
        state.v_cache[i] = calloc(1024 * 512, sizeof(float));
    }
    state.current_pos = 0;

    uint32_t prompt[] = {12162, 5028, 264, 854}; // Once upon a time
    int prompt_len = 4;
    uint32_t current_token = 0;
    
    printf("\n🚀 Prefilling Prompt...\n");
    for (int i = 0; i < prompt_len; i++) {
        current_token = ninja_forward(model, &state, prompt[i]);
    }
    
    printf("\n🚀 Generating Text:\n");
    printf("Once upon a time");
    fflush(stdout);

    int gen_len = 100;

    double start_time = omp_get_wtime();
    for (int i = 0; i < gen_len; i++) { 
        current_token = ninja_forward(model, &state, current_token);
        if (model->vocab && model->vocab[current_token]) {
            printf("%s", model->vocab[current_token]);
            fflush(stdout);
        }
        if (current_token == 151643) break;
    }
    double end_time = omp_get_wtime();
    
    printf("\n\n📊 PERFORMANCE RESULTS 📊\n");
    printf("Total Generation Time: %.2f s\n", end_time - start_time);
    printf("Average Speed: %.2f tokens/s\n", (double)gen_len / (end_time - start_time));

    for(int i=0; i<24; i++) {
        free(state.h_states[i]); free(state.conv_states[i]); free(state.k_cache[i]); free(state.v_cache[i]);
    }
    ninja_model_free(model);
    return 0;
}
