#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

void dump_to_file(const char* name, float* arr, int size) {
    char path[256];
    sprintf(path, "parity_dumps/ninja_%s.bin", name);
    FILE* f = fopen(path, "wb");
    if (!f) {
        printf("Failed to open %s for writing\n", path);
        return;
    }
    fwrite(arr, sizeof(float), size, f);
    fclose(f);
    printf("✅ Dumped ninja_%s.bin (size: %d)\n", name, size);
}

static inline float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return logf(1.0f + expf(x));
}

static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fp16_to_fp32_local(float16 h) {
    uint32_t h32 = h;
    uint32_t sign = (h32 & 0x8000) << 16;
    uint32_t exp  = (h32 & 0x7C00) >> 10;
    uint32_t mant = (h32 & 0x03FF) << 13;
    if (exp == 0x1F) exp = 0xFF; else if (exp == 0) exp = 0; else exp += 127 - 15;
    uint32_t res = sign | (exp << 23) | mant;
    union { uint32_t u; float f; } u; u.u = res; return u.f;
}

static void l2norm(float* vec, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) sum += vec[i] * vec[i];
    float inv_norm = 1.0f / sqrtf(sum + 1e-6f);
    for (int i = 0; i < dim; i++) vec[i] *= inv_norm;
}

void dump_ninja_block_rnn(const NinjaModel* model, int layer_idx, float* x, NinjaState* state, float* out) {
    NinjaBlock* b = &model->blocks[layer_idx];
    int d_model = (int)model->hidden_size;
    int d_rnn = 2048;
    
    // Dump x_norm (input to the block)
    dump_to_file("x_norm", x, d_model);

    float* qkv = (float*)malloc(b->rnn_attn[0]->M * sizeof(float)); // 6144
    float* gate_z = (float*)malloc(b->rnn_attn[1]->M * sizeof(float));
    float* proj_a = (float*)malloc(b->rnn_attn[2]->M * sizeof(float));
    float* proj_b = (float*)malloc(b->rnn_attn[3]->M * sizeof(float));

    // First projection to get raw QKV
    ninja_gemm_w1a8_v17(b->rnn_attn[0], x, qkv);
    dump_to_file("qkv_raw", qkv, 6144);
    
    // Apply Conv1D on QKV
    float* qkv_conv = (float*)malloc(6144 * sizeof(float));
    float* conv_hist = state->conv_states[layer_idx]; 
    
    for (int i = 0; i < 6144; i++) {
        float* hist = conv_hist + i * 3;
        float cw0 = fp16_to_fp32_local(b->conv1d_w[i*4 + 0]);
        float cw1 = fp16_to_fp32_local(b->conv1d_w[i*4 + 1]);
        float cw2 = fp16_to_fp32_local(b->conv1d_w[i*4 + 2]);
        float cw3 = fp16_to_fp32_local(b->conv1d_w[i*4 + 3]);
        
        float conv_out = hist[0]*cw0 + hist[1]*cw1 + hist[2]*cw2 + qkv[i]*cw3;
        if (b->conv1d_b) conv_out += fp16_to_fp32_local(b->conv1d_b[i]);
        
        qkv_conv[i] = conv_out;
        // We DON'T update hist for parity if we want to match a single forward pass where hist was 0
        // hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = qkv[i];
    }
    dump_to_file("qkv_conv", qkv_conv, 6144);
    
    float* q = qkv_conv;
    float* k = qkv_conv + d_rnn;
    float* v = qkv_conv + 2 * d_rnn;

    ninja_gemm_w1a8_v17(b->rnn_attn[1], x, gate_z);
    dump_to_file("gate_z", gate_z, 2048);
    
    ninja_gemm_w1a8_v17(b->rnn_attn[2], x, proj_a);
    dump_to_file("proj_a", proj_a, 16);
    
    ninja_gemm_w1a8_v17(b->rnn_attn[3], x, proj_b);
    dump_to_file("proj_b", proj_b, 16);

    float* h = state->h_states[layer_idx];

    float q_scale = 1.0f / sqrtf(128.0f);
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        l2norm(q + h_idx * 128, 128);
        for(int i=0; i<128; i++) q[h_idx * 128 + i] *= q_scale;
        l2norm(k + h_idx * 128, 128);
    }

    for (int h_idx = 0; h_idx < 16; h_idx++) {
        float* q_h = q + (h_idx * 128);
        float* k_h = k + (h_idx * 128);
        float* v_h = v + (h_idx * 128);
        float* h_h = h + (h_idx * 128 * 128);

        float proj_a_val = proj_a[h_idx];
        float proj_b_val = proj_b[h_idx];
        float dt_bias_val = fp16_to_fp32_local(b->dt_bias[h_idx]);
        float a_log_val = fp16_to_fp32_local(b->a_log[h_idx]);
        
        float dt = dt_bias_val + proj_a_val;
        float decay = expf(-softplus(dt) * expf(a_log_val));
        float update = sigmoid(proj_b_val);
                
        for (int i = 0; i < 16384; i++) h_h[i] *= decay;

        float v_diff[128];
        for (int c = 0; c < 128; c++) {
            float sum = 0.0f;
            for (int r = 0; r < 128; r++) sum += h_h[r * 128 + c] * k_h[r];
            v_diff[c] = v_h[c] - sum;
        }

        for (int r = 0; r < 128; r++) {
            float k_val = k_h[r] * update;
            for (int c = 0; c < 128; c++) h_h[r * 128 + c] += k_val * v_diff[c];
        }
    }

    float* rnn_y = (float*)calloc(d_rnn, sizeof(float));
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        float* q_h = q + (h_idx * 128);
        float* h_h = h + (h_idx * 128 * 128);
        float* y_h = rnn_y + (h_idx * 128);
        for (int c = 0; c < 128; c++) {
            float sum = 0.0f;
            for (int r = 0; r < 128; r++) sum += q_h[r] * h_h[r * 128 + c];
            y_h[c] = sum;
        }
    }

    // Normalisation finale du RNN par tête
    for (int h_idx = 0; h_idx < 16; h_idx++) {
        ninja_rmsnorm_multi(rnn_y + h_idx * 128, b->rnn_norm_w, 128);
    }
    
    // Gating with z AFTER norm
    for (int i = 0; i < d_rnn; i++) rnn_y[i] = rnn_y[i] * silu(gate_z[i]);
    dump_to_file("rnn_out_normed", rnn_y, d_rnn);

    ninja_gemm_w1a8_v17(b->rnn_attn[4], rnn_y, out);
    dump_to_file("rnn_out_final", out, d_model);

    free(qkv); free(qkv_conv); free(gate_z); free(proj_a); free(proj_b); free(rnn_y);
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("Usage: %s <model.nb> <token>\n", argv[0]); return 1; }
    NinjaModel* model = ninja_model_load(argv[1]);
    if (!model) return 1;
    
    system("mkdir -p parity_dumps");

    NinjaState state = {0};
    for(int i=0; i<24; i++) {
        state.h_states[i] = (float*)calloc(16 * 128 * 128, sizeof(float));
        state.conv_states[i] = (float*)calloc(6144 * 3, sizeof(float));
    }

    uint32_t token_id = atoi(argv[2]);
    float* x = (float*)malloc(model->hidden_size * sizeof(float));
    float* block_out = (float*)malloc(model->hidden_size * sizeof(float));
    float* normalized_x = (float*)malloc(model->hidden_size * sizeof(float));
    
    ninja_embedding_lookup(model, token_id, x);
    dump_to_file("emb_raw", x, model->hidden_size);
    
    // We only care about layer 0
    int i = 0;

    // Dump conv weights and bias
    FILE* fcw = fopen("parity_dumps/ninja_conv1d_w.bin", "wb");
    fwrite(model->blocks[i].conv1d_w, sizeof(float16), 6144 * 4, fcw);
    fclose(fcw);
    if (model->blocks[i].conv1d_b) {
        FILE* fcb = fopen("parity_dumps/ninja_conv1d_b.bin", "wb");
        fwrite(model->blocks[i].conv1d_b, sizeof(float16), 6144, fcb);
        fclose(fcb);
    }
    memcpy(normalized_x, x, model->hidden_size * sizeof(float));
    // Dump ln1_w raw weights (fp16)
    FILE* fw = fopen("parity_dumps/ninja_ln1_w.bin", "wb");
    fwrite(model->blocks[i].ln1_w, sizeof(float16), model->hidden_size, fw);
    fclose(fw);
    
    ninja_rmsnorm(normalized_x, model->blocks[i].ln1_w, model->hidden_size);
    
    // Dump normalized_x which is the input to the RNN block
    dump_ninja_block_rnn(model, i, normalized_x, &state, block_out);
    
    printf("Layer 0 parity dump complete.\n");
    return 0;
}
