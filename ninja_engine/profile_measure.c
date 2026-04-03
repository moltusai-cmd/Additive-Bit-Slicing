#include <stdio.h>
#include <time.h>
#include <string.h>

#define NUM_LAYERS 24

typedef struct {
    double gemm_time;
    double rnn_time;
    double attn_time;
    double mlp_time;
    double norm_time;
    int gemm_calls;
    int rnn_calls;
    int attn_calls;
    int mlp_calls;
    int norm_calls;
} ProfileStats;

ProfileStats stats = {0};

static inline void start_timer(struct timespec* t) {
    clock_gettime(CLOCK_MONOTONIC, t);
}

static inline double elapsed_ms(struct timespec* start, struct timespec* end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 + 
           (end->tv_nsec - start->tv_nsec) / 1e6;
}

void profile_gemm_start(struct timespec* t) {
    start_timer(t);
}

void profile_gemm_end(struct timespec* t, int M, int K) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    double ms = elapsed_ms(t, &end);
    stats.gemm_time += ms;
    stats.gemm_calls++;
}

void profile_rnn_start(struct timespec* t) {
    start_timer(t);
    stats.rnn_calls++;
}

void profile_rnn_end(struct timespec* t) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats.rnn_time += elapsed_ms(t, &end);
}

void profile_attn_start(struct timespec* t) {
    start_timer(t);
    stats.attn_calls++;
}

void profile_attn_end(struct timespec* t) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats.attn_time += elapsed_ms(t, &end);
}

void profile_mlp_start(struct timespec* t) {
    start_timer(t);
    stats.mlp_calls++;
}

void profile_mlp_end(struct timespec* t) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats.mlp_time += elapsed_ms(t, &end);
}

void profile_norm_start(struct timespec* t) {
    start_timer(t);
    stats.norm_calls++;
}

void profile_norm_end(struct timespec* t) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    stats.norm_time += elapsed_ms(t, &end);
}

void print_profile_stats() {
    double total = stats.gemm_time + stats.rnn_time + stats.attn_time + 
                   stats.mlp_time + stats.norm_time;
    
    printf("\n========== PERFORMANCE PROFILING ==========\n");
    printf("Total time: %.2f ms\n", total);
    printf("\nBreakdown:\n");
    printf("  GEMM:       %.2f ms (%.1f%%) - %d calls\n", 
           stats.gemm_time, 100.0 * stats.gemm_time / total, stats.gemm_calls);
    printf("  RNN Block:  %.2f ms (%.1f%%) - %d calls\n", 
           stats.rnn_time, 100.0 * stats.rnn_time / total, stats.rnn_calls);
    printf("  Attn Block: %.2f ms (%.1f%%) - %d calls\n", 
           stats.attn_time, 100.0 * stats.attn_time / total, stats.attn_calls);
    printf("  MLP Block:  %.2f ms (%.1f%%) - %d calls\n", 
           stats.mlp_time, 100.0 * stats.mlp_time / total, stats.mlp_calls);
    printf("  RMSNorm:    %.2f ms (%.1f%%) - %d calls\n", 
           stats.norm_time, 100.0 * stats.norm_time / total, stats.norm_calls);
    printf("===========================================\n");
}
