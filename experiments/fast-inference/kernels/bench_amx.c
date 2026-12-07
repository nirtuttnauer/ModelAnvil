// Microbenchmark + correctness for the AMX-layout decode kernels (Q4_K, Q6_K):
// anvil vs line-by-line C ports of ggml's tinygemm_kernel_vnni<q8_K, q4_K/q6_K> (amx/mmq.cpp).
// gcc -O3 -march=native bench_amx.c anvil_amx_q4k.c anvil_amx_q6k.c -lm -o /tmp/bench_amx
// /tmp/bench_amx [q4|q6] [stream]
#include "anvil_kernels.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static int TS = 2368;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rng = 7;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

// ggml's kernel (COLS tiles), ported from C++ templates.
static void ggml_amx_q4k(int KB, const void * vA, const void * vB, float * C, int COLS) {
    const anvil_block_q8_K * A = vA; const char * B = vB;
    __m512i va[8]; __m512i va_bsum = _mm512_setzero_si512(); __m512 vc[8]; __m512 vd1 = _mm512_setzero_ps();
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    for (int c = 0; c < COLS; c++) vc[c] = _mm512_setzero_ps();
    for (int i = 0; i < KB; i++) {
        for (int col = 0; col < COLS; col++) {
            if (col == 0) {
                for (int g = 0; g < 8; g++) va[g] = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(A[i].qs + g * 32)));
                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[i].bsums);
                va_bsum = _mm512_castsi128_si512(_mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1)));
                vd1 = _mm512_set1_ps(A[i].d);
            }
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + ((size_t)col * KB + i) * TS, * b_qs = b_ptr;
            for (int g = 0; g < 8; g++) {
                __m512i vsum = _mm512_setzero_si512();
                for (int k = 0; k < 8; k += 2) {
                    __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), va[g]);
                    __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k + 1), va[g]);
                    __m512i bytes = _mm512_loadu_si512(b_qs);
                    vsum = _mm512_dpbusd_epi32(vsum, _mm512_and_si512(bytes, lowMask), va0);
                    vsum = _mm512_dpbusd_epi32(vsum, _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask), va1);
                    b_qs += 64;
                }
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + 2048 + g * 16)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + 2304)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);
            __m512i acc_m = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i v = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), va_bsum);
                __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(b_ptr + 2176 + k * 32)));
                acc_m = _mm512_dpwssds_epi32(acc_m, v, vb);
            }
            const __m512 vdmin = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + 2336)));
            vc[col] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(acc_m), _mm512_mul_ps(vdmin, vd1), vc[col]);
        }
    }
    for (int c = 0; c < COLS; c++) _mm512_storeu_ps(C + c * 16, vc[c]);
}

static void ggml_amx_q6k(int KB, const void * vA, const void * vB, float * C, int COLS) {
    const anvil_block_q8_K * A = vA; const char * B = vB;
    __m512i va[4]; __m512 vc[8]; __m512 vd1 = _mm512_setzero_ps(); __m512i vcomp = _mm512_setzero_si512();
    const __m512i m32s = _mm512_set1_epi32(32), lowMask = _mm512_set1_epi8(0xF);
    for (int c = 0; c < COLS; c++) vc[c] = _mm512_setzero_ps();
    for (int i = 0; i < KB; i++) {
        for (int col = 0; col < COLS; col++) {
            if (col == 0) {
                for (int r = 0; r < 4; r++) va[r] = _mm512_loadu_si512(A[i].qs + 64 * r);
                vcomp = _mm512_mullo_epi32(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)A[i].bsums)), m32s);
                vd1 = _mm512_set1_ps(A[i].d);
            }
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + ((size_t)col * KB + i) * TS, * b_qs = b_ptr, * b_qh = b_ptr + 2048;
            int mask = 0;
            for (int g = 0; g < 16; ++g) {
                int r = g >> 2;
                __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                __m512i vsum = _mm512_setzero_si512(), hmask = _mm512_set1_epi8(0x3);
                __m512i bytes = _mm512_loadu_si512(b_qs), hbits = _mm512_loadu_si512(b_qh);
                __m512i vb0 = _mm512_and_si512(bytes, lowMask), vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                __m512i vh0 = _mm512_slli_epi16(_mm512_and_si512(hbits, hmask), 4);
                __m512i vh1 = _mm512_slli_epi16(_mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 2)), 2);
                vsum = _mm512_dpbusd_epi32(vsum, _mm512_add_epi8(vb0, vh0), va0);
                vsum = _mm512_dpbusd_epi32(vsum, _mm512_add_epi8(vb1, vh1), va1);
                b_qs += 64;
                va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                bytes = _mm512_loadu_si512(b_qs);
                vb0 = _mm512_and_si512(bytes, lowMask); vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                vh0 = _mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 4));
                vh1 = _mm512_srli_epi16(_mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 6)), 2);
                vsum = _mm512_dpbusd_epi32(vsum, _mm512_add_epi8(vb0, vh0), va0);
                vsum = _mm512_dpbusd_epi32(vsum, _mm512_add_epi8(vb1, vh1), va1);
                b_qs += 64; b_qh += 64;
                vsum = _mm512_sub_epi32(vsum, _mm512_permutexvar_epi32(_mm512_set1_epi32(g), vcomp));
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + 3072 + g * 16)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + 3328)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);
        }
    }
    for (int c = 0; c < COLS; c++) _mm512_storeu_ps(C + c * 16, vc[c]);
}

typedef void (*fn)(int, const void *, const void *, float *, int);
// Full GEMV over N columns in blocks of 4 tiles (as ggml's M==1 path does with kTilesN = 4).
static void run(fn f, int KB, const void * A, const char * B, float * C, int N) {
    for (int nb = 0; nb < N / 64; nb++) f(KB, A, B + (size_t)nb * 4 * KB * TS, C + nb * 64, 4);
}

int main(int argc, char ** argv) {
    int streaming = 0, q6 = 0;
    for (int a = 1; a < argc; a++) { if (!strcmp(argv[a], "stream")) streaming = 1; if (!strcmp(argv[a], "q6")) q6 = 1; }
    if (q6) TS = 3360;
    fn f_ref = q6 ? anvil_amx_gemv_q6_K_ref : anvil_amx_gemv_q4_K_ref;
    fn f_ggml = q6 ? ggml_amx_q6k : ggml_amx_q4k;
    fn f_anvil = q6 ? anvil_amx_gemv_q6_K_avx512 : anvil_amx_gemv_q4_K_avx512;
    printf("%s\n", q6 ? "Q6_K" : "Q4_K");
    int shapes[][2] = { {2048, 2048}, {2048, 512}, {2048, 8192}, {8192, 2048}, {4096, 14336} };
    printf("%-12s %9s %9s %9s %9s %8s %10s %10s\n", "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "anvil err", "ggml err");
    int fails = 0;
    for (int si = 0; si < 5; si++) {
        int K = shapes[si][0], N = shapes[si][1], KB = K / 256;
        size_t bytes = (size_t)(N / 16) * KB * TS;
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        char ** W = malloc(sizeof(char *) * ncopies);
        W[0] = aligned_alloc(64, bytes);
        for (size_t t = 0; t < (size_t)(N / 16) * KB; t++) {
            unsigned char * b = (unsigned char *)W[0] + t * TS;
            int qend = q6 ? 3072 : 2048, send = q6 ? 3328 : 2304;
            for (int j = 0; j < qend; j++) b[j] = rnd();
            for (int j = qend; j < send; j++) b[j] = q6 ? (uint8_t)(int8_t)((int)(rnd() % 255) - 127) : rnd() % 64;
            for (int j = send; j < TS; j += 2) { uint16_t h = 0x1c00 + rnd() % 0x800; memcpy(b + j, &h, 2); }
        }
        for (int c = 1; c < ncopies; c++) { W[c] = aligned_alloc(64, bytes); memcpy(W[c], W[0], bytes); }
        anvil_block_q8_K * A = aligned_alloc(64, sizeof(anvil_block_q8_K) * KB);
        for (int i = 0; i < KB; i++) {
            A[i].d = 0.01f + (rnd() % 100) * 1e-4f;
            for (int j = 0; j < 256; j++) A[i].qs[j] = (int8_t)((int)(rnd() % 255) - 127);
            for (int j = 0; j < 16; j++) { int s = 0; for (int k = 0; k < 16; k++) s += A[i].qs[16 * j + k]; A[i].bsums[j] = s; }
        }
        float * r = malloc(4 * N), * o1 = malloc(4 * N), * o2 = malloc(4 * N);
        run(f_ref, KB, A, W[0], r, N);
        run(f_ggml, KB, A, W[0], o1, N);
        run(f_anvil, KB, A, W[0], o2, N);
        // error relative to the largest output (per-element relative error is meaningless near zero)
        double e1 = 0, e2 = 0, mx = 1e-9;
        for (int i = 0; i < N; i++) if (fabs(r[i]) > mx) mx = fabs(r[i]);
        for (int i = 0; i < N; i++) {
            if (fabs(o1[i] - r[i]) / mx > e1) e1 = fabs(o1[i] - r[i]) / mx;
            if (fabs(o2[i] - r[i]) / mx > e2) e2 = fabs(o2[i] - r[i]) / mx;
        }
        if (e2 > 1e-4) fails++;
        double tb[2] = {1e9, 1e9}; fn fs[2] = { f_ggml, f_anvil };
        int reps = streaming ? 5 : 200;
        for (int rep = 0; rep < reps; rep++) for (int k = 0; k < 2; k++) {
            double t0 = now();
            for (int c = 0; c < ncopies; c++) run(fs[k], KB, A, W[c], k ? o2 : o1, N);
            double dt = (now() - t0) / ncopies; if (dt < tb[k]) tb[k] = dt;
        }
        char nm[32]; snprintf(nm, sizeof nm, "%dx%d", K, N);
        printf("%-12s %9.1f %9.1f %9.1f %9.1f %7.2fx %10.2e %10.2e\n", nm, tb[0] * 1e6, tb[1] * 1e6, bytes / tb[0] / 1e9, bytes / tb[1] / 1e9, tb[0] / tb[1], e2, e1);
        for (int c = 0; c < ncopies; c++) free(W[c]);
        free(W); free(A); free(r); free(o1); free(o2);
    }
    printf(fails ? "CORRECTNESS: FAIL\n" : "CORRECTNESS: OK\n");
    return fails;
}
