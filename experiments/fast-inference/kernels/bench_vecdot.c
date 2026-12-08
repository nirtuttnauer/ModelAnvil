// Microbenchmark + correctness: anvil single-row dot kernels (Q8_0, Q5_0, Q5_K) vs ggml's,
// used as a GEMV (one call per weight row, like ggml's mul_mat for one token).
// usage: bench_vecdot [q8_0|q5_0|q5_K] [stream]
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
typedef void (*vd_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q8_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q5_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q5_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

static void gemv(vd_fn f, int n, int nc, const char * W, size_t qrow, const void * y, float * out) {
    for (int r = 0; r < nc; r++) f(n, out + r, 0, W + (size_t)r * qrow, 0, y, 0, 1);
}
static double time_kernel(vd_fn f, int n, int nc, char ** W, int ncopies, size_t qrow, const void * y, float * out, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = now();
        for (int c = 0; c < ncopies; c++) gemv(f, n, nc, W[c], qrow, y, out);
        double dt = (now() - t0) / ncopies;
        if (dt < best) best = dt;
    }
    return best;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    const char * t = argc > 1 ? argv[1] : "q8_0";
    int streaming = argc > 2 && strcmp(argv[2], "stream") == 0;
    enum ggml_type wt, at; vd_fn fg, fa, fr;
    if (!strcmp(t, "q5_0")) { wt = GGML_TYPE_Q5_0; at = GGML_TYPE_Q8_0; fg = ggml_vec_dot_q5_0_q8_0; fa = anvil_vec_dot_q5_0_q8_0_avx512vnni; fr = anvil_vec_dot_q5_0_q8_0_ref; }
    else if (!strcmp(t, "q5_K")) { wt = GGML_TYPE_Q5_K; at = GGML_TYPE_Q8_K; fg = ggml_vec_dot_q5_K_q8_K; fa = anvil_vec_dot_q5_K_q8_K_avx512vnni; fr = anvil_vec_dot_q5_K_q8_K_ref; }
    else { wt = GGML_TYPE_Q8_0; at = GGML_TYPE_Q8_0; fg = ggml_vec_dot_q8_0_q8_0; fa = anvil_vec_dot_q8_0_q8_0_avx512vnni; fr = anvil_vec_dot_q8_0_q8_0_ref; }
    int shapes[][2] = { {576, 1536}, {1536, 576}, {896, 4864}, {4864, 896}, {2048, 2048}, {2048, 8192}, {8192, 2048}, {4096, 14336} };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    srand(1);
    printf("%s %s\n%-14s %10s %10s %10s %10s %8s %10s\n", t, streaming ? "(from RAM)" : "(in cache)",
           "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "max relerr");
    for (int si = 0; si < nshapes; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        if (n % ggml_blck_size(wt)) continue;
        size_t qrow = ggml_row_size(wt, n);
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 97) / 50.0f);
        size_t bytes = qrow * nc;
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        char ** W = malloc(sizeof(char *) * ncopies);
        for (int c = 0; c < ncopies; c++) { W[c] = aligned_alloc(64, (bytes + 63) / 64 * 64); ggml_quantize_chunk(wt, wf, W[c], 0, nc, n, NULL); }
        float * xf = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        void * yq = aligned_alloc(64, ggml_row_size(at, n) + 64);
        ggml_get_type_traits_cpu(at)->from_float(xf, yq, n);
        float * o_ref = malloc(4 * nc), * o_g = malloc(4 * nc), * o_a = malloc(4 * nc);
        gemv(fr, n, nc, W[0], qrow, yq, o_ref);
        gemv(fg, n, nc, W[0], qrow, yq, o_g);
        gemv(fa, n, nc, W[0], qrow, yq, o_a);
        double err = 0, errg = 0;
        for (int i = 0; i < nc; i++) {
            double sc = fabs(o_ref[i]) + 1e-3;
            double e = fabs(o_a[i] - o_ref[i]) / sc, eg = fabs(o_g[i] - o_ref[i]) / sc;
            if (e > err) err = e;
            if (eg > errg) errg = eg;
        }
        int reps = streaming ? 5 : 300;
        double tg = time_kernel(fg, n, nc, W, ncopies, qrow, yq, o_g, reps);
        double ta = time_kernel(fa, n, nc, W, ncopies, qrow, yq, o_a, reps);
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-14s %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e (ggml %.1e)\n", nm, tg * 1e6, ta * 1e6, bytes / tg / 1e9, bytes / ta / 1e9, tg / ta, err, errg);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(wf); free(xf); free(yq); free(o_ref); free(o_g); free(o_a);
    }
    return 0;
}
