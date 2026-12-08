// Q4_K GEMV microbenchmark + correctness (ARM NEON kernels, or on x86 the 512-bit and
// 256-bit kernels): anvil vs scalar reference,
// and vs ggml's own NEON kernels when built with -DHAVE_GGML (links llama.cpp's ggml).
// Usage: bench_q4k_arm [stream]     (stream = weights larger than cache, read from RAM)
#include "anvil_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef HAVE_GGML
#include "ggml.h"
#include "ggml-cpu.h"
void ggml_gemv_q4_K_8x8_q8_K(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q4_K_8x4_q8_K(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
#if !defined(__aarch64__)
#define ggml_gemv_q4_K_8x4_q8_K NULL
#endif
#endif
void anvil_repack_q4_K_8xN(const void * src, void * dst, int nrows, int n, int bl);
typedef void (*gemv_fn)(int, float *, size_t, const void *, const void *, int, int);
typedef struct { anvil_half d, dmin; uint8_t scales[12]; uint8_t qs[128]; } blk_q4_K;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rng = 1;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static anvil_half small_half(void) { return (anvil_half)(0x1c00 + (rnd() % 0x0800)); } // ~0.004 .. 0.016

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

// Error relative to the largest output (per-element relative error is meaningless near zero).
static double max_relerr(const float * a, const float * ref, int nc) {
    double e = 0, mx = 1e-9;
    for (int i = 0; i < nc; i++) if (fabs(ref[i]) > mx) mx = fabs(ref[i]);
    for (int i = 0; i < nc; i++) {
        double v = fabs(a[i] - ref[i]) / mx;
        if (v > e) e = v;
    }
    return e;
}

// aligned_alloc on macOS returns NULL unless size is a multiple of the alignment.
static void * amalloc(size_t n) {
    void * p = NULL;
    if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) { fprintf(stderr, "out of memory\n"); exit(2); }
    return p;
}

int main(int argc, char ** argv) {
#ifdef HAVE_GGML
    ggml_cpu_init();
#endif
    int shapes[][2] = { {2048, 2048}, {2048, 512}, {2048, 8192}, {8192, 2048}, {896, 4864}, {4864, 896}, {4096, 14336} };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    int streaming = argc > 1 && strcmp(argv[1], "stream") == 0;
    int quick = argc > 1 && strcmp(argv[1], "quick") == 0; // correctness only (emulators)
#ifdef HAVE_GGML
#define GG(f) f
#else
#define GG(f) NULL
#endif
    struct { const char * name; int bl; gemv_fn ref, anvil, ggml; } K[] = {
#if defined(__aarch64__)
        { "8x8 A", 8, anvil_gemv_q4_K_8x8_q8_K_ref, anvil_gemv_q4_K_8x8_q8_K_neon, GG(ggml_gemv_q4_K_8x8_q8_K) },
        { "8x8 B", 8, anvil_gemv_q4_K_8x8_q8_K_ref, anvil_gemv_q4_K_8x8_q8_K_neon_b, GG(ggml_gemv_q4_K_8x8_q8_K) },
        { "8x4", 4, anvil_gemv_q4_K_8x4_q8_K_ref, anvil_gemv_q4_K_8x4_q8_K_neon, GG(ggml_gemv_q4_K_8x4_q8_K) },
#else
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
        { "zmm", 8, anvil_gemv_q4_K_8x8_q8_K_ref, anvil_gemv_q4_K_8x8_q8_K_avx512vnni, GG(ggml_gemv_q4_K_8x8_q8_K) },
#endif
        { "ymm", 8, anvil_gemv_q4_K_8x8_q8_K_ref, anvil_gemv_q4_K_8x8_q8_K_avx256, GG(ggml_gemv_q4_K_8x8_q8_K) },
#endif
    };
    int fails = 0;
#if !defined(__aarch64__)
    printf("ymm kernel ISA: %s\n", anvil_q4k_avx256_isa());
#endif
    printf("%-6s %-12s %9s %9s %9s %9s %8s %10s %10s\n", "kernel", "shape(k x n)", "ggml us", "anvil us", "ggml GB/s", "anvil GB/s", "speedup", "anvil err", "ggml err");
    for (int si = 0; si < nshapes; si++) {
        int n = shapes[si][0], nc = shapes[si][1];
        if (quick && (size_t)n * nc > 2048 * 2048) continue;
        int nb = n / ANVIL_QK_K;
        size_t bytes = sizeof(blk_q4_K) * (size_t)nb * nc;
        blk_q4_K * wq = malloc(bytes);
        for (size_t i = 0; i < (size_t)nb * nc; i++) {
            wq[i].d = small_half(); wq[i].dmin = small_half();
            for (int j = 0; j < 12; j++) wq[i].scales[j] = (uint8_t)rnd();
            for (int j = 0; j < 128; j++) wq[i].qs[j] = (uint8_t)rnd();
        }
        anvil_block_q8_K * y = amalloc(sizeof(anvil_block_q8_K) * nb);
        for (int b = 0; b < nb; b++) {
            y[b].d = 0.01f + (rnd() % 100) * 1e-4f;
            for (int j = 0; j < ANVIL_QK_K; j++) y[b].qs[j] = (int8_t)((int)(rnd() % 255) - 127);
            for (int j = 0; j < 16; j++) { int sum = 0; for (int k = 0; k < 16; k++) sum += y[b].qs[16 * j + k]; y[b].bsums[j] = (int16_t)sum; }
        }
        int ncopies = streaming ? (int)(1500e6 / bytes) + 1 : 1;
        float * o_ref = malloc(4 * nc), * o_a = malloc(4 * nc), * o_g = malloc(4 * nc);
        for (int ki = 0; ki < (int)(sizeof(K) / sizeof(K[0])); ki++) {
            void ** W = malloc(sizeof(void *) * ncopies);
            for (int c = 0; c < ncopies; c++) { W[c] = amalloc(bytes); anvil_repack_q4_K_8xN(wq, W[c], nc, n, K[ki].bl); }
            K[ki].ref(n, o_ref, 0, W[0], y, 1, nc);
            K[ki].anvil(n, o_a, 0, W[0], y, 1, nc);
            double ea = max_relerr(o_a, o_ref, nc), eg = -1;
            if (ea > 1e-4) fails++;
            double tg = 0, ta = 0;
            if (K[ki].ggml) { K[ki].ggml(n, o_g, 0, W[0], y, 1, nc); eg = max_relerr(o_g, o_ref, nc); }
            if (!quick) {
                int reps = streaming ? 5 : 200;
                ta = time_kernel(K[ki].anvil, n, nc, W, ncopies, y, o_a, reps);
                if (K[ki].ggml) tg = time_kernel(K[ki].ggml, n, nc, W, ncopies, y, o_g, reps);
            }
            char nm[32]; snprintf(nm, sizeof nm, "%dx%d", n, nc);
            printf("%-6s %-12s %9.1f %9.1f %9.1f %9.1f %7.2fx %10.2e %10.2e\n", K[ki].name, nm, tg * 1e6, ta * 1e6,
                   tg > 0 ? bytes / tg / 1e9 : 0, ta > 0 ? bytes / ta / 1e9 : 0, (tg > 0 && ta > 0) ? tg / ta : 0, ea, eg);
            for (int c = 0; c < ncopies; c++) free(W[c]);
            free(W);
        }
        free(wq); free(y); free(o_ref); free(o_a); free(o_g);
    }
    printf(fails ? "CORRECTNESS: FAIL (%d)\n" : "CORRECTNESS: OK\n", fails);
    return fails != 0;
}
