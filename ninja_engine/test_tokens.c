#include <stdio.h>
#include "ninja_engine.h"

int main(int argc, char** argv) {
    if (argc < 2) { printf("Usage: %s <model.nb>\n", argv[0]); return 1; }
    NinjaModel* model = ninja_model_load(argv[1]);
    if (!model) { printf("Failed to load model\n"); return 1; }
    
    printf("Model loaded successfully\n");
    printf("Vocab size: %u\n", model->vocab_size);
    
    if (model->vocab) {
        printf("First 10 vocab entries:\n");
        for (int i = 0; i < 10 && i < model->vocab_size; i++) {
            printf("  %d: '%s'\n", i, model->vocab[i] ? model->vocab[i] : "(null)");
        }
    } else {
        printf("Vocab is NULL\n");
    }
    
    ninja_model_free(model);
    return 0;
}
