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

typedef struct {
    uint32_t num_slices;
    uint32_t group_size;
    struct {
        uint32_t M;
        uint32_t k_padded;
        uint8_t* packed_weights;
        uint32_t weights_len;
        float16* scales;
        uint32_t scales_len;
    } slices[5];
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
    float16* q_norm_w; // Attention head-wise norm Q
    float16* k_norm_w; // Attention head-wise norm K
    float16* ln1_w; // RMSNorm avant Attention/RNN
    float16* ln2_w; // RMSNorm avant MLP
} NinjaBlock;

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t vocab_size;
    float16* embedding_table;
    uint32_t embedding_len;
    NinjaBlock* blocks;
    NinjaLayer* raw_layers;
    
    float16* ln_f_weight; // Poids de la norm finale
    float16* lm_head_weight; // Poids de la LM Head (FP16 dans ce binaire)
    
    char** vocab; // Table des strings pour chaque token_id
} NinjaModel;

// État global d'inférence
typedef struct {
    float* h_states[24];     // États RNN : 16 heads * 128 * 128 = 262144 floats
    float* k_cache[24];      // KV-Cache Attention : 256 * seq_len (GQA 8:2)
    float* v_cache[24];
    float* conv_states[24];  // État Conv1d : 6144 * 3
    uint32_t current_pos;
} NinjaState;

// Functions
#ifdef __cplusplus
extern "C" {
#endif

NinjaModel* ninja_model_load(const char* filename);
void ninja_model_free(NinjaModel* model);
void ninja_embedding_lookup(const NinjaModel* model, uint32_t token_id, float* out_x);
void ninja_gemm_lut_avx2(int M, int K, const float* x, const NinjaLayer* layer, float* y_out);
void ninja_rmsnorm(float* x, float16* weight, int dim);
void ninja_softmax(float* x, int n);

// Block Forwards (Output is stored in 'out', does NOT add residual)
void ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, float* h_state, float* conv_state, float* out);
void ninja_block_attn(const NinjaModel* model, int layer_idx, float* x, float* k_cache, float* v_cache, int pos, float* out);
void ninja_block_mlp(const NinjaModel* model, int layer_idx, float* x, float* out);

// Main Forward
uint32_t ninja_forward(const NinjaModel* model, NinjaState* state, uint32_t token_id);

#ifdef __cplusplus
}
#endif

#endif
