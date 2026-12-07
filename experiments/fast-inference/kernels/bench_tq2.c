// Idea 41 microbenchmark: TQ2_0 decode GEMV, ggml's vec_dot (one row at a time) vs
// anvil_tq2 (8 interleaved rows, shared pre-shuffled activations). Streaming from RAM.
// L=/tmp/k/llama.cpp; gcc -O3 -march=native -pthread -I$L/ggml/include bench_tq2.c anvil_tq2.c \
//   -L$L/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,$L/build/bin -lm -o /tmp/bench_tq2 && /tmp/bench_tq2 [threads]
#include "ggml.h"
#include "ggml-cpu.h"
#include "anvil_tq2.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

enum { N = 8192, K = 2048 };
typedef struct { int kind; const void * W; const void * yq; const int8_t * xr; const int32_t * yc; const float * dy; float * y; int64_t r0, r1; } job;
static const struct ggml_type_traits_cpu * tt;
static void * run(void * p) {
    job * j = p;
    if (j->kind == 0) {
        const size_t rb = ggml_row_size(GGML_TYPE_TQ2_0, K);
        for (int64_t r = j->r0; r < j->r1; r++) tt->vec_dot(K, j->y + r, 0, (const char *) j->W + r * rb, 0, j->yq, 0, 1);
    } else anvil_tq2_gemv(j->W, K, j->r0, j->r1, j->xr, j->yc, j->dy, j->y);
    return NULL;
}
static void gemv(job proto, int nth) {
    pthread_t th[64]; job jb[64];
    for (int t = 0; t < nth; t++) { jb[t] = proto; jb[t].r0 = (int64_t) N / 8 * t / nth * 8; jb[t].r1 = (int64_t) N / 8 * (t + 1) / nth * 8;
        if (t) pthread_create(&th[t], NULL, run, &jb[t]); }
    run(&jb[0]);
    for (int t = 1; t < nth; t++) pthread_join(th[t], NULL);
}
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 1;
    ggml_cpu_init();
    tt = ggml_get_type_traits_cpu(GGML_TYPE_TQ2_0);
    srand(1);
    float * W = malloc((size_t) N * K * 4), * x = malloc(K * 4);
    for (size_t i = 0; i < (size_t) N * K; i++) { int r = rand() % 3; W[i] = (r - 1) * 0.05f; }
    for (int i = 0; i < K; i++) x[i] = (rand() / (float) RAND_MAX) - 0.5f;
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ2_0, K) * N;
    void * Wq = malloc(bytes);
    ggml_quantize_chunk(GGML_TYPE_TQ2_0, W, Wq, 0, N, K, NULL);
    void * yq = malloc(ggml_row_size(GGML_TYPE_Q8_K, K));
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, yq, K);
    int8_t * xr = aligned_alloc(64, K); int32_t * yc = aligned_alloc(64, K / 256 * 64); float * dy = malloc(K / 256 * 4);
    anvil_tq2_prep(x, K, xr, yc, dy);
    float * y0 = malloc(N * 4), * y1 = malloc(N * 4);
    const int nc = getenv("CACHE") ? 1 : (int)(1500e6 / bytes) + 1;   // CACHE=1: weights stay in L3
    void ** A = malloc(nc * sizeof(void *)), ** B = malloc(nc * sizeof(void *));
    for (int c = 0; c < nc; c++) { A[c] = aligned_alloc(64, bytes); memcpy(A[c], Wq, bytes); B[c] = aligned_alloc(64, bytes); anvil_tq2_pack(Wq, B[c], N, K); }
    gemv((job){0, A[0], yq, 0, 0, 0, y0}, 1);
    gemv((job){1, B[0], 0, xr, yc, dy, y1}, 1);
    double md = 0, mx = 0; for (int i = 0; i < N; i++) { md = fmax(md, fabs(y0[i] - y1[i])); mx = fmax(mx, fabs(y0[i])); }
    printf("max |stock - anvil| = %.3g (max |y| %.3g)\n", md, mx);
    enum { R = 9 }; double t[2][R];
    for (int r = 0; r < R; r++) for (int k = 0; k < 2; k++) {
        double t0 = now();
        for (int c = 0; c < nc; c++) gemv(k ? (job){1, B[c], 0, xr, yc, dy, y1} : (job){0, A[c], yq, 0, 0, 0, y0}, nth);
        t[k][r] = (now() - t0) / nc;
    }
    for (int k = 0; k < 2; k++) for (int i = 0; i < R; i++) for (int j = i + 1; j < R; j++) if (t[k][j] < t[k][i]) { double s = t[k][i]; t[k][i] = t[k][j]; t[k][j] = s; }
    printf("%d threads: ggml TQ2_0 %.3f ms (%.1f GB/s)   anvil TQ2_0 %.3f ms (%.1f GB/s)   %.2fx\n", nth,
           t[0][R/2] * 1e3, bytes / t[0][R/2] / 1e9, t[1][R/2] * 1e3, bytes / t[1][R/2] / 1e9, t[0][R/2] / t[1][R/2]);
    return 0;
}
