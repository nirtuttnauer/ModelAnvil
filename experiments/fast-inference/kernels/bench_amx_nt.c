// Correctness + cost of the few-token AMX-layout kernels (anvil_amx_nt.c).
// Prints the cost of an nt-token call relative to one decode call (anvil gemv).
// gcc -O3 -march=native bench_amx_nt.c anvil_amx_nt.c anvil_amx_q4k.c anvil_amx_q6k.c -lm -o /tmp/bench_amx_nt
// /tmp/bench_amx_nt [q6] [stream]
#include "anvil_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rng = 7;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

int main(int argc, char ** argv) {
    int q6 = 0, streaming = 0;
    for (int a = 1; a < argc; a++) { if (!strcmp(argv[a], "q6")) q6 = 1; if (!strcmp(argv[a], "stream")) streaming = 1; }
    const int TS = q6 ? 3360 : 2368;
    void (*gemv)(int, const void *, const void *, float *, int) = q6 ? anvil_amx_gemv_q6_K_avx512 : anvil_amx_gemv_q4_K_avx512;
    void (*nt_ref)(int, const void *, size_t, const void *, float *, size_t, int, int) = q6 ? anvil_amx_gemm_q6_K_nt_ref : anvil_amx_gemm_q4_K_nt_ref;
    void (*nt_fn)(int, const void *, size_t, const void *, float *, size_t, int, int) = q6 ? anvil_amx_gemm_q6_K_nt_avx512 : anvil_amx_gemm_q4_K_nt_avx512;
    printf("%s few-token kernel: cost of nt tokens / cost of 1 token (anvil decode kernel)%s\n", q6 ? "Q6_K" : "Q4_K", streaming ? ", weights from RAM" : ", weights in cache");
    int shapes[][2] = { {2048, 2048}, {2048, 8192}, {8192, 2048}, {896, 4864} };
    int nts[] = {2, 3, 4, 6, 8};
    printf("%-12s %8s", "shape", "1tok us");
    for (int j = 0; j < 5; j++) printf("   nt=%d", nts[j]);
    printf("   max err\n");
    int fails = 0;
    for (int si = 0; si < 4; si++) {
        int K = shapes[si][0] / 256 * 256, N = shapes[si][1], KB = K / 256;
        if (K < 256) continue;
        size_t bytes = (size_t)(N / 16) * KB * TS;
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        char ** W = malloc(sizeof(char *) * ncopies);
        W[0] = aligned_alloc(64, (bytes + 63) / 64 * 64);
        for (size_t t = 0; t < (size_t)(N / 16) * KB; t++) {
            unsigned char * b = (unsigned char *)W[0] + t * TS;
            int qend = q6 ? 3072 : 2048, send = q6 ? 3328 : 2304;
            for (int j = 0; j < qend; j++) b[j] = rnd();
            for (int j = qend; j < send; j++) b[j] = q6 ? (uint8_t)(int8_t)((int)(rnd() % 255) - 127) : rnd() % 64;
            for (int j = send; j < TS; j += 2) { uint16_t h = 0x1c00 + rnd() % 0x800; memcpy(b + j, &h, 2); }
        }
        for (int c = 1; c < ncopies; c++) { W[c] = aligned_alloc(64, (bytes + 63) / 64 * 64); memcpy(W[c], W[0], bytes); }
        const size_t lda = sizeof(anvil_block_q8_K) * KB;
        anvil_block_q8_K * A = aligned_alloc(64, lda * 8);
        for (int i = 0; i < KB * 8; i++) {
            A[i].d = 0.01f + (rnd() % 100) * 1e-4f;
            for (int j = 0; j < 256; j++) A[i].qs[j] = (int8_t)((int)(rnd() % 255) - 127);
            for (int j = 0; j < 16; j++) { int s = 0; for (int k = 0; k < 16; k++) s += A[i].qs[16 * j + k]; A[i].bsums[j] = s; }
        }
        float * r = malloc(4 * N * 8), * o = malloc(4 * N * 8);
        double err = 0;
        for (int j = 0; j < 5; j++) {
            int nt = nts[j];
            for (int nb = 0; nb < N / 64; nb++) {
                nt_ref(KB, A, lda, W[0] + (size_t)nb * 4 * KB * TS, r + nb * 64, N, nt, 4);
                nt_fn(KB, A, lda, W[0] + (size_t)nb * 4 * KB * TS, o + nb * 64, N, nt, 4);
            }
            double mx = 1e-9;
            for (int i = 0; i < N * nt; i++) if (fabs(r[i]) > mx) mx = fabs(r[i]);
            for (int i = 0; i < N * nt; i++) if (fabs(o[i] - r[i]) / mx > err) err = fabs(o[i] - r[i]) / mx;
        }
        if (err > 1e-4) fails++;
        int reps = streaming ? 5 : 100;
        double t1 = 1e9, tn[5] = {1e9, 1e9, 1e9, 1e9, 1e9};
        for (int rep = 0; rep < reps; rep++) {
            double t0 = now();
            for (int c = 0; c < ncopies; c++) for (int nb = 0; nb < N / 64; nb++) gemv(KB, A, W[c] + (size_t)nb * 4 * KB * TS, o + nb * 64, 4);
            double dt = (now() - t0) / ncopies; if (dt < t1) t1 = dt;
            for (int j = 0; j < 5; j++) {
                t0 = now();
                for (int c = 0; c < ncopies; c++) for (int nb = 0; nb < N / 64; nb++) nt_fn(KB, A, lda, W[c] + (size_t)nb * 4 * KB * TS, o + nb * 64, N, nts[j], 4);
                dt = (now() - t0) / ncopies; if (dt < tn[j]) tn[j] = dt;
            }
        }
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", K, N);
        printf("%-12s %8.1f", nm, t1 * 1e6);
        for (int j = 0; j < 5; j++) printf("  %5.2fx", tn[j] / t1);
        printf("  %8.1e\n", err);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(A); free(r); free(o);
    }
    printf(fails ? "CORRECTNESS: FAIL\n" : "CORRECTNESS: OK\n");
    return fails;
}
