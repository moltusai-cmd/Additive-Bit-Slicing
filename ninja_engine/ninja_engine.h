#ifndef NINJA_ENGINE_H
#define NINJA_ENGINE_H

#include <stdint.h>
#include <stddef.h>

typedef uint16_t float16;

// Rôles des projections
typedef enum {
    PROJ_RNN_QKV = 0, PROJ_RNN_Z, PROJ_RNN_A, PROJ_RNN_B, PROJ_RNN_OUT,
    PROJ_ATTN_Q, PROJ_ATTN_K, PROJ_ATTN_V, PROJ_ATTN_O,
    PROJ_MLP_GATE, PROJ_MLP_UP, PROJ_MLP_DOWN,
    PROJ_COUNT
} NinjaProjRole;

// --- STRUCTURE V17 : GOLDEN-BLOCK ---
typedef struct {
    uint32_t M;
    uint32_t K;
    uint32_t num_slices; // Fixé à 8
    uint32_t group_size; // Fixé à 16
    uint8_t* golden_blocks; // 32 octets par bloc (16 octets poids entrelacés + 16 octets scales FP16)
    uint32_t data_len;
    float16* bias;
    uint32_t bias_len;
} NinjaLayer;

typedef struct {
    int is_rnn;
    NinjaLayer* rnn_attn[5]; 
    NinjaLayer* mlp[3];
    float16* conv1d_w;
    float16* conv1d_b;
    float16* dt_bias;
    float16* a_log;
    float16* rnn_norm_w;
    float16* q_norm_w;
    float16* k_norm_w;
    float16* ln1_w;
    float16* ln2_w;
} NinjaBlock;

typedef struct {
    char magic[4];
    uint32_t version;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t vocab_size;
    float16* embedding_table;
    uint32_t embedding_len;
    NinjaBlock* blocks;
    
    float16* ln_f_weight;
    NinjaLayer* lm_head; // LM Head est maintenant une couche NinjaLayer (V17)
    
    char** vocab;
} NinjaModel;

typedef struct {
    float* h_states[24];
    float* k_cache[24];
    float* v_cache[24];
    float* conv_states[24];
    uint32_t current_pos;
} NinjaState;

#ifdef __cplusplus
extern "C" {
#endif

NinjaModel* ninja_model_load(const char* filename);
void ninja_model_free(NinjaModel* model);

void ninja_init_state(const NinjaModel* model, NinjaState* state);
void ninja_free_state(NinjaState* state);

// LE NOUVEAU KERNEL V17 (Ultra-Fast)
void ninja_gemm_w1a8_v17(const NinjaLayer* layer, const float* x, float* y_out);

void ninja_rmsnorm(float* x, float16* weight, int dim);
void ninja_rmsnorm_multi(float* x, float16* weight, int dim);
void ninja_softmax(float* x, int n);
void ninja_embedding_lookup(const NinjaModel* model, uint32_t token_id, float* out_x);

void ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, NinjaState* state, float* out);
void ninja_block_attn(const NinjaModel* model, int layer_idx, float* x, NinjaState* state, float* out);
void ninja_block_mlp(const NinjaModel* model, int layer_idx, float* x, float* out);

uint32_t ninja_forward(const NinjaModel* model, NinjaState* state, uint32_t token_id);

#ifdef __cplusplus
}
#endif

#endif
