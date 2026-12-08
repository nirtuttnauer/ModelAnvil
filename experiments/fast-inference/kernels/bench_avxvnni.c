// Correctness + speed of the AVX-VNNI (256-bit) kernels vs the scalar references.
// Build without AVX-512 (laptop flags): see README.
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
typedef void (*gemv_fn)(int, float *, size_t, const void *, const void *, int, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct { anvil_half d; uint8_t qs[16]; } blk_b32;
static void repack_4x8(const void * src, void * dst, int nrows, int n, uint64_t xm) {
    const int nb = n / 32; const blk_b32 * in = src; anvil_block_4x8 * out = dst;
    for (int r = 0; r < nrows; r += 8) for (int b = 0; b < nb; b++) {
        anvil_block_4x8 * o = out + (size_t)(r / 8) * nb + b;
        for (int i = 0; i < 8; i++) o->d[i] = in[(size_t)(r + i) * nb + b].d;
        for (int i = 0; i < 16; i++) { uint64_t e; memcpy(&e, in[(size_t)(r + i % 8) * nb + b].qs + (i / 8) * 8, 8); e ^= xm; memcpy(o->qs + i * 8, &e, 8); }
    }
}
static double best(gemv_fn f, int n, int nc, void * W, const void * y, float * o) {
    double b = 1e9; for (int r = 0; r < 200; r++) { double t = now(); f(n, o, 0, W, y, 1, nc); t = now() - t; if (t < b) b = t; } return b;
}
int main(void) {
    ggml_cpu_init();
    const char * names[4] = {"Q4_0", "IQ4_NL", "Q8_0 x8", "Q5_0 x8"};
    enum ggml_type wts[4] = {GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0};
    gemv_fn fa[4] = {anvil_gemv_q4_0_8x8_q8_0_avxvnni, anvil_gemv_iq4_nl_8x8_q8_0_avxvnni, anvil_gemv_q8_0_x8_avxvnni, anvil_gemv_q5_0_x8_avxvnni};
    gemv_fn fr[4] = {anvil_gemv_q4_0_8x8_q8_0_ref, anvil_gemv_iq4_nl_8x8_q8_0_ref, anvil_gemv_q8_0_x8_ref, anvil_gemv_q5_0_x8_ref};
    gemv_fn fm[4] = {0, 0, anvil_gemm_q8_0_x8_avxvnni, anvil_gemm_q5_0_x8_avxvnni};
    int shapes[][2] = { {576, 1536}, {896, 4864}, {2048, 2048}, {8192, 2048} };
    srand(1);
    printf("%-8s %-12s %10s %10s %10s %10s\n", "format", "shape", "anvil us", "GB/s", "gemv err*", "gemm err*");
    for (int t = 0; t < 4; t++) for (int si = 0; si < 4; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        size_t qrow = ggml_row_size(wts[t], n), bytes = qrow * nc;
        float * wf = malloc(4 * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 97) / 50.0f);
        void * wq = malloc(bytes), * W = aligned_alloc(64, (bytes + 63) / 64 * 64);
        ggml_quantize_chunk(wts[t], wf, wq, 0, nc, n, NULL);
        if (t == 0) repack_4x8(wq, W, nc, n, 0x8888888888888888ULL);
        else if (t == 1) repack_4x8(wq, W, nc, n, 0);
        else if (t == 2) anvil_repack_q8_0_x8(wq, W, nc, n);
        else anvil_repack_q5_0_x8(wq, W, nc, n);
        float * xf = malloc(4 * 4 * n);
        for (int i = 0; i < 4 * n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        size_t arow = ggml_row_size(GGML_TYPE_Q8_0, n); char * yq = malloc(arow * 4), * y4 = malloc(arow * 4);
        for (int j = 0; j < 4; j++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(xf + j * n, yq + j * arow, n);
        for (int b = 0; b < n / 32; b++) {
            char * o = y4 + (size_t)b * 136;
            for (int j = 0; j < 4; j++) memcpy(o + 2 * j, yq + j * arow + b * 34, 2);
            for (int i = 0; i < 16; i++) memcpy(o + 8 + i * 8, yq + (i % 4) * arow + b * 34 + 2 + (i / 4) * 8, 8);
        }
        float * ref = malloc(4 * 4 * nc), * oa = malloc(4 * nc), * om = malloc(4 * 4 * nc);
        for (int j = 0; j < 4; j++) fr[t](n, ref + j * nc, 0, W, yq + j * arow, 1, nc);
        fa[t](n, oa, 0, W, yq, 1, nc);
        // error = max |out - ref| / rms(ref)
        double e = 0, em = 0, rms = 0;
        for (int i = 0; i < 4 * nc; i++) rms += ref[i] * ref[i];
        rms = sqrt(rms / (4 * nc));
        for (int i = 0; i < nc; i++) { double d = fabs(oa[i] - ref[i]) / rms; if (d > e) e = d; }
        if (fm[t]) { fm[t](n, om, nc, W, y4, 4, nc); for (int i = 0; i < 4 * nc; i++) { double d = fabs(om[i] - ref[i]) / rms; if (d > em) em = d; } }
        double ta = best(fa[t], n, nc, W, yq, oa);
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-8s %-12s %10.1f %10.1f %10.2e %10.2e\n", names[t], nm, ta * 1e6, bytes / ta / 1e9, e, em);
        free(wf); free(wq); free(W); free(xf); free(yq); free(y4); free(ref); free(oa); free(om);
    }
    printf("* max |out - scalar reference| / rms(reference)\n");
    return 0;
}
