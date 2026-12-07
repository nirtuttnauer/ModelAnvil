// Microbenchmark + correctness: anvil Q6_K dot vs ggml (AVX2) and ggml generic reference.
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
typedef void (*dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void gemv(dot_fn f, int n, int nc, const char * W, size_t row, const void * y, float * out) {
    for (int r = 0; r < nc; r++) f(n, out + r, 0, W + r * row, 0, y, 0, 1);
}
int main(int argc, char ** argv) {
    ggml_cpu_init();
    int streaming = argc > 1 && strcmp(argv[1], "stream") == 0;
    int shapes[][2] = { {2048, 2048}, {2048, 512}, {8192, 2048}, {2048, 32000}, {4096, 14336} };
    printf("%-14s %10s %10s %8s %10s\n", "shape(k x n)", "ggml us", "anvil us", "speedup", "max relerr");
    for (int si = 0; si < 5; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        size_t row = ggml_row_size(GGML_TYPE_Q6_K, n), bytes = row * nc;
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 89) / 40.0f);
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        char ** W = malloc(sizeof(char *) * ncopies);
        for (int c = 0; c < ncopies; c++) { W[c] = aligned_alloc(64, bytes); ggml_quantize_chunk(GGML_TYPE_Q6_K, wf, W[c], 0, nc, n, NULL); }
        float * xf = malloc(4 * n);
        for (int i = 0; i < n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        void * yq = aligned_alloc(64, ggml_row_size(GGML_TYPE_Q8_K, n) + 64);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(xf, yq, n);
        float * o_r = malloc(4 * nc), * o_g = malloc(4 * nc), * o_a = malloc(4 * nc);
        gemv(ggml_vec_dot_q6_K_q8_K_generic, n, nc, W[0], row, yq, o_r);
        gemv(ggml_vec_dot_q6_K_q8_K, n, nc, W[0], row, yq, o_g);
        gemv(anvil_vec_dot_q6_K_q8_K_avx512, n, nc, W[0], row, yq, o_a);
        double err = 0;
        for (int i = 0; i < nc; i++) { double e = fabs(o_a[i] - o_r[i]) / (fabs(o_r[i]) + 1e-3); if (e > err) err = e; }
        int reps = streaming ? 5 : 50;
        double tg = 1e9, ta = 1e9;
        for (int r = 0; r < reps; r++) {
            double t0 = now(); for (int c = 0; c < ncopies; c++) gemv(ggml_vec_dot_q6_K_q8_K, n, nc, W[c], row, yq, o_g);
            double t1 = now(); for (int c = 0; c < ncopies; c++) gemv(anvil_vec_dot_q6_K_q8_K_avx512, n, nc, W[c], row, yq, o_a);
            double t2 = now();
            if ((t1 - t0) / ncopies < tg) tg = (t1 - t0) / ncopies;
            if ((t2 - t1) / ncopies < ta) ta = (t2 - t1) / ncopies;
        }
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-14s %10.1f %10.1f %7.2fx %10.2e\n", nm, tg * 1e6, ta * 1e6, tg / ta, err);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(wf); free(xf); free(yq); free(o_r); free(o_g); free(o_a);
    }
}
