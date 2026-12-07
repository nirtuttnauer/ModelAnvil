// Microbenchmark + correctness: anvil 8-row Q5_K GEMV and GEMM vs ggml's single-row path.
// usage: bench_q5k [stream]
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
typedef void (*vd_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
typedef void (*gemv_fn)(int, float *, size_t, const void *, const void *, int, int);
void ggml_vec_dot_q5_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static vd_fn G_VD; static size_t G_QROW;
static void ggml_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    for (int r = 0; r < nc; r++) G_VD(n, s + r, 0, (const char *)vx + (size_t)r * G_QROW, 0, vy, 0, 1);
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
    int streaming = argc > 1 && strcmp(argv[1], "stream") == 0;
    enum ggml_type wt = GGML_TYPE_Q5_K;
    G_VD = ggml_vec_dot_q5_K_q8_K;
    gemv_fn fa = anvil_gemv_q5_K_x8_avx512vnni, fr = anvil_gemv_q5_K_x8_ref, fm = anvil_gemm_q5_K_x8_avx512vnni;
    void (*rp)(const void *, void *, int, int) = anvil_repack_q5_K_x8;
    int shapes[][2] = { {1536, 576}, {4864, 896}, {2048, 2048}, {2048, 8192}, {8192, 2048}, {4096, 14336} };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    srand(1);
    printf("%s %s\n%-14s %10s %10s %10s %10s %8s %10s %10s\n", "Q5_K", streaming ? "(from RAM)" : "(in cache)",
           "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "gemv err", "gemm err");
    for (int si = 0; si < nshapes; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        size_t qrow = ggml_row_size(wt, n); G_QROW = qrow;
        float * wf = malloc(sizeof(float) * (size_t)n * nc);
        for (size_t i = 0; i < (size_t)n * nc; i++) wf[i] = ((rand() / (float)RAND_MAX) - 0.5f) * (1.0f + (i % 97) / 50.0f);
        size_t bytes = qrow * nc;
        void * wq = malloc(bytes);
        ggml_quantize_chunk(wt, wf, wq, 0, nc, n, NULL);
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        void ** W = malloc(sizeof(void *) * ncopies), ** WQ = malloc(sizeof(void *) * ncopies);
        for (int c = 0; c < ncopies; c++) {
            W[c] = aligned_alloc(64, (bytes + 63) / 64 * 64); rp(wq, W[c], nc, n);
            WQ[c] = aligned_alloc(64, (bytes + 63) / 64 * 64); memcpy(WQ[c], wq, bytes);
        }
        // 4 activation rows: row 0 used for gemv.
        float * xf = malloc(sizeof(float) * n * 4);
        for (int i = 0; i < 4 * n; i++) xf[i] = (rand() / (float)RAND_MAX) - 0.5f;
        size_t arow = ggml_row_size(GGML_TYPE_Q8_K, n);
        char * yq = aligned_alloc(64, arow * 4 + 64);
        for (int j = 0; j < 4; j++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(xf + j * n, yq + j * arow, n);
        // block_q8_Kx4 from the same 4 rows (layout of ggml_quantize_mat_q8_K_4x8)
        int nb = n / 256; char * y4 = aligned_alloc(64, arow * 16 + 64);
        for (int b = 0; b < nb; b++) {
            float * od = (float *)(y4 + (size_t)b * (16 + 1024 + 128)); int8_t * oq = (int8_t *)(od + 4); int16_t * ob = (int16_t *)(oq + 1024);
            for (int j = 0; j < 4; j++) {
                const anvil_block_q8_K * r = (const anvil_block_q8_K *)(yq + j * arow) + b;
                od[j] = r->d;
                for (int e = 0; e < 256; e++) oq[(e / 8) * 32 + j * 8 + e % 8] = r->qs[e];
                for (int g16 = 0; g16 < 16; g16++) ob[(g16 / 4) * 16 + j * 4 + g16 % 4] = r->bsums[g16];
            }
        }
        for (int c = 1; c < 4; c++) memcpy(y4 + arow * 4 * c, y4, arow * 4);  // groups 2-4 = same 4 rows (tests the 16-row path)
        float * o_ref = malloc(4 * nc * 4), * o_g = malloc(4 * nc), * o_a = malloc(4 * nc), * o_m = malloc(4 * nc * 16);
        for (int j = 0; j < 4; j++) fr(n, o_ref + j * nc, 0, W[0], yq + j * arow, 1, nc);
        fm(n, o_m, nc, W[0], y4, 16, nc);
        ggml_gemv(n, o_g, 0, WQ[0], yq, 1, nc);
        fa(n, o_a, 0, W[0], yq, 1, nc);
        double err = 0, errm = 0;
        for (int i = 0; i < nc; i++) {
            double sc = fabs(o_ref[i]) + 1e-3, e = fabs(o_a[i] - o_ref[i]) / sc;
            if (e > err) err = e;
            double eg = fabs(o_g[i] - o_ref[i]) / sc; if (eg > 1e-2) { printf("ggml mismatch %d\n", i); break; }
        }
        for (int i = 0; i < 16 * nc; i++) { double e = fabs(o_m[i] - o_ref[i % (4 * nc)]) / (fabs(o_ref[i]) + 1e-3); if (e > errm) errm = e; }
        int reps = streaming ? 5 : 300;
        double tg = time_kernel(ggml_gemv, n, nc, WQ, ncopies, yq, o_g, reps);
        double ta = time_kernel(fa, n, nc, W, ncopies, yq, o_a, reps);
        double tm = 1e9; for (int r = 0; r < reps; r++) { double t0 = now(); fm(n, o_m, nc, W[0], y4, 16, nc); t0 = now() - t0; if (t0 < tm) tm = t0; }
        printf("   gemm 16 rows: %.1f us (%.2fx the time of one gemv)\n", tm * 1e6, tm / ta);
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
        printf("%-14s %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e %10.2e\n", nm, tg * 1e6, ta * 1e6, bytes / tg / 1e9, bytes / ta / 1e9, tg / ta, err, errm);
        for (int c = 0; c < ncopies; c++) { free(W[c]); free(WQ[c]); }
        free(W); free(WQ); free(wf); free(wq); free(xf); free(yq); free(y4); free(o_ref); free(o_g); free(o_a); free(o_m);
    }
    return 0;
}
