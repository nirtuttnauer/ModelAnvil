// Microbenchmark + correctness: anvil Q4_0 / IQ4_NL GEMV vs ggml's (llama.cpp) kernels.
// usage: bench_b32 [q4_0|iq4_nl] [stream]
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
void ggml_gemv_q4_0_8x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_iq4_nl_8x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
typedef void (*gemv_fn)(int, float *, size_t, const void *, const void *, int, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

typedef struct { anvil_half d; uint8_t qs[16]; } blk_b32;  // block_q4_0 and block_iq4_nl
// Same algorithm as ggml's make_block_q4_0x8 / make_block_iq4_nlx8 with 8-byte interleave.
static void repack_4x8(const void * src, void * dst, int nrows, int n, uint64_t xor_mask) {
    const int nb = n / 32;
    const blk_b32 * in = src;
    anvil_block_4x8 * out = dst;
    for (int r = 0; r < nrows; r += 8)
        for (int b = 0; b < nb; b++) {
            anvil_block_4x8 * o = out + (size_t)(r / 8) * nb + b;
            for (int i = 0; i < 8; i++) o->d[i] = in[(size_t)(r + i) * nb + b].d;
            for (int i = 0; i < 16; i++) {
                uint64_t e; memcpy(&e, in[(size_t)(r + i % 8) * nb + b].qs + (i / 8) * 8, 8);
                e ^= xor_mask; memcpy(o->qs + i * 8, &e, 8);
            }
        }
}

static double time_kernel(gemv_fn f, int n, int nc, void ** W, int ncopies, const void * y, float * out, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = now();
        for (int c = 0; c < ncopies; c++) f(n, out, 0, W[c], y, 1, nc);
        double dt = (now() - t0) / ncopies;
        if (dt < best) best = dt;
    }
    return best;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    int iq = argc > 1 && strcmp(argv[1], "iq4_nl") == 0;
    int streaming = argc > 2 && strcmp(argv[2], "stream") == 0;
    enum ggml_type wt = iq ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q4_0;
    gemv_fn fg = iq ? ggml_gemv_iq4_nl_8x8_q8_0 : ggml_gemv_q4_0_8x8_q8_0;
    gemv_fn fa = iq ? anvil_gemv_iq4_nl_8x8_q8_0_avx512vnni : anvil_gemv_q4_0_8x8_q8_0_avx512vnni;
    gemv_fn fr = iq ? anvil_gemv_iq4_nl_8x8_q8_0_ref : anvil_gemv_q4_0_8x8_q8_0_ref;
    int shapes[][2] = { {576, 1536}, {1536, 576}, {896, 4864}, {4864, 896}, {2048, 2048}, {2048, 8192}, {8192, 2048}, {4096, 14336} };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    srand(1);
    printf("%s %s\n%-14s %10s %10s %10s %10s %8s %10s\n", iq ? "IQ4_NL" : "Q4_0", streaming ? "(from RAM)" : "(in cache)",
           "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "max relerr");
    for (int si = 0; si < nshapes; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        size_t qrow = ggml_row_size(wt, n);
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 97) / 50.0f);
        void * wq = malloc(qrow * nc);
        ggml_quantize_chunk(wt, wf, wq, 0, nc, n, NULL);
        size_t bytes = qrow * nc;
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        void ** W = malloc(sizeof(void *) * ncopies);
        for (int c = 0; c < ncopies; c++) { W[c] = aligned_alloc(64, bytes); repack_4x8(wq, W[c], nc, n, iq ? 0 : 0x8888888888888888ULL); }
        float * xf = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        void * yq = aligned_alloc(64, ggml_row_size(GGML_TYPE_Q8_0, n) + 64);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(xf, yq, n);
        float * o_ref = malloc(4 * nc), * o_g = malloc(4 * nc), * o_a = malloc(4 * nc);
        fr(n, o_ref, 0, W[0], yq, 1, nc);
        fg(n, o_g, 0, W[0], yq, 1, nc);
        fa(n, o_a, 0, W[0], yq, 1, nc);
        double err = 0, errg = 0;
        for (int i = 0; i < nc; i++) {
            double sc = fabs(o_ref[i]) + 1e-3;
            double e = fabs(o_a[i] - o_ref[i]) / sc, eg = fabs(o_g[i] - o_ref[i]) / sc;
            if (e > err) err = e;
            if (eg > errg) errg = eg;
        }
        int reps = streaming ? 5 : 300;
        double tg = time_kernel(fg, n, nc, W, ncopies, yq, o_g, reps);
        double ta = time_kernel(fa, n, nc, W, ncopies, yq, o_a, reps);
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-14s %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e (ggml %.1e)\n", nm, tg * 1e6, ta * 1e6, bytes / tg / 1e9, bytes / ta / 1e9, tg / ta, err, errg);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(wf); free(wq); free(xf); free(yq); free(o_ref); free(o_g); free(o_a);
    }
    return 0;
}
