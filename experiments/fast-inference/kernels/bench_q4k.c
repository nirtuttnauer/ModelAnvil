// Microbenchmark + correctness: anvil Q4_K GEMV vs ggml's (llama.cpp) kernel.
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
void ggml_gemv_q4_K_8x8_q8_K(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_repack_q4_K_8x8(const void * src, void * dst, int nrows, int n);
typedef void (*gemv_fn)(int, float *, size_t, const void *, const void *, int, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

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
    int shapes[][2] = { {2048, 2048}, {2048, 512}, {2048, 8192}, {8192, 2048}, {896, 4864}, {4864, 896}, {4096, 14336} };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    int streaming = argc > 1 && strcmp(argv[1], "stream") == 0;
    srand(1);
    printf("%-14s %10s %10s %10s %10s %8s %10s\n", "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "max relerr");
    for (int si = 0; si < nshapes; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        size_t qrow = ggml_row_size(GGML_TYPE_Q4_K, n);
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 97) / 50.0f);
        void * wq = malloc(qrow * nc);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, wf, wq, 0, nc, n, NULL);
        size_t bytes = qrow * nc;
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        void ** W = malloc(sizeof(void *) * ncopies);
        for (int c = 0; c < ncopies; c++) { W[c] = aligned_alloc(64, bytes); anvil_repack_q4_K_8x8(wq, W[c], nc, n); }
        float * xf = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        void * yq = aligned_alloc(64, ggml_row_size(GGML_TYPE_Q8_K, n) + 64);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(xf, yq, n);
        float * o_ref = malloc(4 * nc), * o_g = malloc(4 * nc), * o_a = malloc(4 * nc);
        anvil_gemv_q4_K_8x8_q8_K_ref(n, o_ref, 0, W[0], yq, 1, nc);
        ggml_gemv_q4_K_8x8_q8_K(n, o_g, 0, W[0], yq, 1, nc);
        anvil_gemv_q4_K_8x8_q8_K_avx512vnni(n, o_a, 0, W[0], yq, 1, nc);
        double err = 0, errg = 0;
        for (int i = 0; i < nc; i++) {
            double sc = fabs(o_ref[i]) + 1e-3;
            double e = fabs(o_a[i] - o_ref[i]) / sc, eg = fabs(o_g[i] - o_ref[i]) / sc;
            if (e > err) err = e;
            if (eg > errg) errg = eg;
        }
        int reps = streaming ? 5 : 200;
        double tg = time_kernel(ggml_gemv_q4_K_8x8_q8_K, n, nc, W, ncopies, yq, o_g, reps);
        double ta = time_kernel(anvil_gemv_q4_K_8x8_q8_K_avx512vnni, n, nc, W, ncopies, yq, o_a, reps);
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-14s %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e (ggml %.1e)\n", nm, tg * 1e6, ta * 1e6, bytes / tg / 1e9, bytes / ta / 1e9, tg / ta, err, errg);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(wf); free(wq); free(xf); free(yq); free(o_ref); free(o_g); free(o_a);
    }
    return 0;
}
