// Few-token Q4_K GEMM (idea 22): correctness vs the GEMV per row, and time for k tokens
// vs k GEMV calls. Weights streamed from RAM (copies > cache) unless argv[1] == "cache".
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
void anvil_repack_q4_K_8x8(const void * src, void * dst, int nrows, int n);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc, char ** argv) {
    ggml_cpu_init();
    const int cache = argc > 1 && strcmp(argv[1], "cache") == 0;
    int shapes[][2] = { {2048, 2048}, {2048, 8192}, {8192, 2048} };
    srand(1);
    for (int si = 0; si < 3; si++) {
        const int n = shapes[si][0], nc = shapes[si][1];
        const size_t qrow = ggml_row_size(GGML_TYPE_Q4_K, n), bytes = qrow * nc;
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        void * wq = malloc(bytes);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, wf, wq, 0, nc, n, NULL);
        const int ncopies = cache ? 1 : (int)(1500e6 / bytes) + 1;
        void ** W = malloc(sizeof(void *) * ncopies);
        for (int c = 0; c < ncopies; c++) { W[c] = aligned_alloc(64, bytes); anvil_repack_q4_K_8x8(wq, W[c], nc, n); }
        const size_t yrow = ggml_row_size(GGML_TYPE_Q8_K, n);
        char * Y = aligned_alloc(64, yrow * 8 + 64);
        float * xf = malloc(sizeof(float) * n);
        for (int t = 0; t < 8; t++) {
            for (int i = 0; i < n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(xf, Y + t * yrow, n);
        }
        float * o1 = malloc(4 * (size_t)nc * 8), * o2 = malloc(4 * (size_t)nc * 8);
        printf("%dx%d (%s)\n", n, nc, cache ? "in cache" : "from RAM");
        for (int k = 1; k <= 8; k++) {
            for (int t = 0; t < k; t++) anvil_gemv_q4_K_8x8_q8_K_avx512vnni(n, o1 + (size_t)t * nc, 0, W[0], Y + t * yrow, 1, nc);
            anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni(n, o2, nc, W[0], Y, k, nc);
            double err = 0;
            for (size_t i = 0; i < (size_t)k * nc; i++) { double e = fabs(o1[i] - o2[i]) / (fabs(o1[i]) + 1e-3); if (e > err) err = e; }
            double tg = 1e9, tf = 1e9;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
                for (int c = 0; c < ncopies; c++) for (int t = 0; t < k; t++) anvil_gemv_q4_K_8x8_q8_K_avx512vnni(n, o1 + (size_t)t * nc, 0, W[c], Y + t * yrow, 1, nc);
                double a = (now() - t0) / ncopies; if (a < tg) tg = a;
                t0 = now();
                for (int c = 0; c < ncopies; c++) anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni(n, o2, nc, W[c], Y, k, nc);
                a = (now() - t0) / ncopies; if (a < tf) tf = a;
            }
            printf("  k=%d  %d x gemv %8.1f us   few-token %8.1f us   speedup %5.2fx   cost vs 1 token %4.2fx   max relerr %.1e\n",
                   k, k, tg * 1e6, tf * 1e6, tg / tf, tf / (tg / k), err);
        }
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(wf); free(wq); free(Y); free(xf); free(o1); free(o2);
    }
    return 0;
}
