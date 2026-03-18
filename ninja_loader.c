#include "ninja_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static void* map_offset(int fd, size_t* offset, size_t len) {
    if (len == 0) return NULL;
    size_t page_size = sysconf(_SC_PAGESIZE);
    size_t mmap_offset = (*offset / page_size) * page_size;
    size_t mmap_diff = *offset - mmap_offset;
    void* ptr = mmap(NULL, len + mmap_diff, PROT_READ, MAP_PRIVATE, fd, mmap_offset);
    if (ptr == MAP_FAILED) { perror("mmap failed"); exit(1); }
    *offset += len;
    return (uint8_t*)ptr + mmap_diff;
}

static void read_bytes(int fd, size_t* offset, void* dst, size_t len) {
    lseek(fd, *offset, SEEK_SET);
    if (read(fd, dst, len) != (ssize_t)len) {
        printf("Read error at offset %zu, expected %zu bytes\n", *offset, len);
        perror("read failed"); exit(1);
    }
    *offset += len;
}

static NinjaLayer* load_layer_v17(int fd, size_t* offset) {
    NinjaLayer* layer = calloc(1, sizeof(NinjaLayer));
    read_bytes(fd, offset, &layer->M, 4);
    read_bytes(fd, offset, &layer->K, 4);
    layer->num_slices = 8;
    layer->group_size = 16;
    size_t num_blocks = (size_t)layer->M * (layer->K / 16);
    layer->data_len = num_blocks * 32;
    layer->golden_blocks = map_offset(fd, offset, layer->data_len);
    
    // Check if we can still read 4 bytes (for bias_len)
    off_t current = lseek(fd, 0, SEEK_CUR);
    off_t end = lseek(fd, 0, SEEK_END);
    lseek(fd, current, SEEK_SET);
    
    if (end - current >= 4) {
        uint32_t b_len;
        read_bytes(fd, offset, &b_len, 4);
        if (b_len > 0) {
            layer->bias = map_offset(fd, offset, b_len);
            layer->bias_len = b_len;
        }
    }
    return layer;
}

static float16* load_data_fp16(int fd, size_t* offset) {
    uint32_t len;
    read_bytes(fd, offset, &len, 4);
    if (len == 0) return NULL;
    return map_offset(fd, offset, len);
}

NinjaModel* ninja_model_load(const char* filename) {
    int fd = open(filename, O_RDONLY);
    if (fd < 0) { perror("open failed"); return NULL; }
    NinjaModel* model = calloc(1, sizeof(NinjaModel));
    size_t offset = 0;
    uint8_t header[256];
    read_bytes(fd, &offset, header, 256);
    memcpy(model->magic, header, 4);
    model->version = *(uint32_t*)(header + 8);
    model->hidden_size = *(uint32_t*)(header + 12);
    model->num_layers = *(uint32_t*)(header + 16);
    model->vocab_size = 248320;
    model->embedding_table = load_data_fp16(fd, &offset);
    model->blocks = calloc(model->num_layers, sizeof(NinjaBlock));
    for (int i = 0; i < (int)model->num_layers; i++) {
        NinjaBlock* b = &model->blocks[i];
        b->ln1_w = load_data_fp16(fd, &offset);
        b->ln2_w = load_data_fp16(fd, &offset);
        uint32_t is_attn;
        read_bytes(fd, &offset, &is_attn, 4);
        b->is_rnn = !is_attn;
        if (is_attn) {
            for (int j = 0; j < 4; j++) b->rnn_attn[j] = load_layer_v17(fd, &offset);
            b->q_norm_w = load_data_fp16(fd, &offset);
            b->k_norm_w = load_data_fp16(fd, &offset);
        } else {
            for (int j = 0; j < 5; j++) b->rnn_attn[j] = load_layer_v17(fd, &offset);
            b->conv1d_w = load_data_fp16(fd, &offset);
            b->conv1d_b = load_data_fp16(fd, &offset);
            b->dt_bias = load_data_fp16(fd, &offset);
            b->rnn_norm_w = load_data_fp16(fd, &offset);
            b->a_log = load_data_fp16(fd, &offset);
        }
        for (int j = 0; j < 3; j++) b->mlp[j] = load_layer_v17(fd, &offset);
    }
    model->ln_f_weight = load_data_fp16(fd, &offset);
    model->lm_head = load_layer_v17(fd, &offset);
    close(fd);
    return model;
}
