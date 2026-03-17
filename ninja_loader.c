#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

NinjaModel* ninja_model_load(const char* filename) {
    int fd = open(filename, O_RDONLY);
    if (fd < 0) { perror("Open"); return NULL; }

    struct stat st;
    fstat(fd, &st);
    size_t file_size = st.st_size;

    uint8_t* data = (uint8_t*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) { perror("Mmap"); close(fd); return NULL; }

    NinjaModel* model = (NinjaModel*)calloc(1, sizeof(NinjaModel));
    memcpy(model->magic, data, 5);
    model->version = *(uint32_t*)(data + 8);
    model->hidden_size = *(uint32_t*)(data + 12);
    model->num_layers = *(uint32_t*)(data + 16);
    model->vocab_size = *(uint32_t*)(data + 20);

    if (model->num_layers > 100 || model->hidden_size > 16384) {
        fprintf(stderr, "❌ ERROR: Header values are insane. File likely corrupted or wrong format.\n");
        return NULL;
    }

    uint8_t* ptr = data + 256; 

    uint32_t emb_len = *(uint32_t*)ptr; ptr += 4;
    model->embedding_len = emb_len;
    model->embedding_table = (float16*)ptr; ptr += emb_len;

    model->raw_layers = (NinjaLayer*)calloc(model->num_layers * 20, sizeof(NinjaLayer)); 
    model->blocks = (NinjaBlock*)calloc(model->num_layers, sizeof(NinjaBlock));
    int cur_raw = 0;

    for (uint32_t n = 0; n < model->num_layers; n++) {
        NinjaBlock* b = &model->blocks[n];
        uint32_t ln1_len = *(uint32_t*)ptr; ptr += 4;
        b->ln1_w = (float16*)ptr; ptr += ln1_len;
        uint32_t ln2_len = *(uint32_t*)ptr; ptr += 4;
        b->ln2_w = (float16*)ptr; ptr += ln2_len;

        b->is_rnn = (n % 4 != 3);
        if (b->is_rnn) {
            uint32_t cw_len = *(uint32_t*)ptr; ptr += 4;
            if (cw_len > 0) { b->conv1d_w = (float16*)ptr; ptr += cw_len; }
            uint32_t cb_len = *(uint32_t*)ptr; ptr += 4;
            if (cb_len > 0) { b->conv1d_b = (float16*)ptr; ptr += cb_len; }
            uint32_t dtb_len = *(uint32_t*)ptr; ptr += 4;
            if (dtb_len > 0) { b->dt_bias = (float16*)ptr; ptr += dtb_len; }
            uint32_t rnw_len = *(uint32_t*)ptr; ptr += 4;
            if (rnw_len > 0) { b->rnn_norm_w = (float16*)ptr; ptr += rnw_len; }
            uint32_t alw_len = *(uint32_t*)ptr; ptr += 4;
            if (alw_len > 0) { b->a_log = (float16*)ptr; ptr += alw_len; }
            ptr += 4; ptr += 4; // q_norm, k_norm zeros
        } else {
            ptr += 4; ptr += 4; ptr += 4; ptr += 4; ptr += 4; // Skip RNN fields
            uint32_t qn_len = *(uint32_t*)ptr; ptr += 4;
            if (qn_len > 0) { b->q_norm_w = (float16*)ptr; ptr += qn_len; }
            uint32_t kn_len = *(uint32_t*)ptr; ptr += 4;
            if (kn_len > 0) { b->k_norm_w = (float16*)ptr; ptr += kn_len; }
        }

        int n_projs[] = { (b->is_rnn ? 5 : 4), 3 };
        for (int p=0; p<2; p++) {
            for (int i=0; i<n_projs[p]; i++) {
                NinjaLayer* l = &model->raw_layers[cur_raw++];
                l->num_slices = *(uint32_t*)ptr; ptr += 4;
                if (l->num_slices == 0) {
                    if (p == 0) b->rnn_attn[i] = l; else b->mlp[i] = l;
                    continue;
                }
                if (l->num_slices > 5) {
                    fprintf(stderr, "❌ ERROR: Layer %u proj %d has %u slices! Max 5.\n", n, i, l->num_slices);
                    return NULL;
                }
                l->group_size = *(uint32_t*)ptr; ptr += 4;
                for (uint32_t s = 0; s < l->num_slices; s++) {
                    l->slices[s].M = *(uint32_t*)ptr; ptr += 4;
                    l->slices[s].k_padded = *(uint32_t*)ptr; ptr += 4;
                    l->slices[s].weights_len = *(uint32_t*)ptr; ptr += 4;
                    l->slices[s].packed_weights = ptr; ptr += l->slices[s].weights_len;
                    l->slices[s].scales_len = *(uint32_t*)ptr; ptr += 4;
                    l->slices[s].scales = (float16*)ptr; ptr += l->slices[s].scales_len;
                }
                l->bias_len = *(uint32_t*)ptr; ptr += 4;
                if (l->bias_len > 0) { l->bias = (float16*)ptr; ptr += l->bias_len; }
                if (p == 0) b->rnn_attn[i] = l; else b->mlp[i] = l;
            }
        }
    }

    uint32_t ln_f_len = *(uint32_t*)ptr; ptr += 4;
    model->ln_f_weight = (float16*)ptr; ptr += ln_f_len;
    uint32_t lm_head_len = *(uint32_t*)ptr; ptr += 4;
    model->lm_head_weight = (float16*)ptr; ptr += lm_head_len;

    FILE* fv = fopen("vocab.bin", "rb");
    if (fv) {
        model->vocab = (char**)calloc(model->vocab_size, sizeof(char*));
        for (uint32_t i = 0; i < model->vocab_size; i++) {
            uint32_t len;
            if (fread(&len, 4, 1, fv) != 1) break;
            model->vocab[i] = (char*)malloc(len + 1);
            if (fread(model->vocab[i], len, 1, fv) != 1) break;
            model->vocab[i][len] = '\0';
        }
        fclose(fv);
    }
    return model;
}

void ninja_model_free(NinjaModel* model) {
    if (!model) return;
    free(model->raw_layers);
    free(model->blocks);
    if (model->vocab) {
        for(uint32_t i=0; i < model->vocab_size; i++) {
            if (model->vocab[i]) free(model->vocab[i]);
        }
        free(model->vocab);
    }
    free(model);
}
