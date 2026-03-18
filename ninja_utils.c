#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

void ninja_init_state(const NinjaModel* model, NinjaState* state) {
    state->current_pos = 0;
    for (int i = 0; i < (int)model->num_layers; i++) {
        state->h_states[i] = (float*)calloc(16 * 128 * 128, sizeof(float)); // RNN State (16 heads * 128*128)
        state->conv_states[i] = (float*)calloc(6144 * 3, sizeof(float)); // Conv Hist (3 tokens)
        state->k_cache[i] = (float*)calloc(512 * 512, sizeof(float)); // Attn K Cache
        state->v_cache[i] = (float*)calloc(512 * 512, sizeof(float)); // Attn V Cache
    }
}

void ninja_free_state(NinjaState* state) {
    for (int i = 0; i < 24; i++) {
        if (state->h_states[i]) free(state->h_states[i]);
        if (state->conv_states[i]) free(state->conv_states[i]);
        if (state->k_cache[i]) free(state->k_cache[i]);
        if (state->v_cache[i]) free(state->v_cache[i]);
    }
}

static uint32_t sample_argmax(const float* logits, int n) {
    int max_i = 0;
    float max_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_v) {
            max_v = logits[i];
            max_i = i;
        }
    }
    return (uint32_t)max_i;
}

uint32_t ninja_forward(const NinjaModel* model, NinjaState* state, uint32_t token_id) {
    float* x = (float*)malloc(model->hidden_size * sizeof(float));
    float* residual = (float*)malloc(model->hidden_size * sizeof(float));
    float* hidden = (float*)malloc(model->hidden_size * sizeof(float));
    
    // 1. Embedding Lookup
    ninja_embedding_lookup(model, token_id, x);
    
    // 2. Layers
    for (int i = 0; i < (int)model->num_layers; i++) {
        memcpy(residual, x, model->hidden_size * sizeof(float));
        
        // LN1
        ninja_rmsnorm(x, model->blocks[i].ln1_w, model->hidden_size);
        
        // Hybrid block (RNN or Attention)
        if (model->blocks[i].is_rnn) {
            ninja_block_rnn(model, i, x, state, hidden);
        } else {
            ninja_block_attn(model, i, x, state, hidden);
        }
        
        // Residual 1
        for (uint32_t j = 0; j < model->hidden_size; j++) x[j] = residual[j] + hidden[j];
        
        // LN2 + MLP
        memcpy(residual, x, model->hidden_size * sizeof(float));
        ninja_rmsnorm(x, model->blocks[i].ln2_w, model->hidden_size);
        ninja_block_mlp(model, i, x, hidden);
        
        // Residual 2
        for (uint32_t j = 0; j < model->hidden_size; j++) x[j] = residual[j] + hidden[j];
    }
    
    // 3. Final Norm
    ninja_rmsnorm(x, model->ln_f_weight, model->hidden_size);
    
    // 4. LM Head
    float* logits = (float*)malloc(model->vocab_size * sizeof(float));
    ninja_gemm_w1a8_v17(model->lm_head, x, logits);
    
    // 5. Sample
    uint32_t next_token = sample_argmax(logits, model->vocab_size);
    
    state->current_pos++;
    
    free(x); free(residual); free(hidden); free(logits);
    return next_token;
}

// Implement ninja_model_free here too to be safe
void ninja_model_free(NinjaModel* model) {
    if (!model) return;
    if (model->blocks) free(model->blocks);
    free(model);
}
