// Idea 39: 2:4 structured weight sparsity for decode GEMV (AVX-512 VBMI2).
// Every group of 4 consecutive inputs in a row keeps 2 weights. Storage per 64 inputs:
// the 32 kept values packed + a 64-bit position mask; decode expands them back with
// one vpexpandb (_mm512_maskz_expandloadu_epi8) and runs the usual VNNI dot product.
//
// Compared formats (all with one fp32 scale per 32 inputs, so overhead is equal):
//   d8   dense int8              72 B / 64 weights
//   d4   dense int4 (Q4_0 style) 40 B / 64
//   s8   2:4 int8 + mask         48 B / 64   (0.67x d8)
//   s4   2:4 int4 + mask         32 B / 64   (0.80x d4)
// Activations: one int8 quantization per token (amax), as ggml's Q8 paths.
//
// gcc -O3 -march=native -pthread bench_24.c -lm -o /tmp/bench_24 && /tmp/bench_24 [threads]
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct {
    int fmt;            // 0 d8, 1 d4, 2 s8, 3 s4
    int64_t N, K;
    uint8_t * q;        // packed weight bytes, row-major
    float * sc;         // N * K/32 scales
    float * corr;       // N: 128 * sum_b sc_b * sum(w_b)  (signed-weight formats)
    size_t row_bytes;
} mat;

static size_t row_bytes(int fmt, int64_t K) {
    switch (fmt) { case 0: return K; case 1: return K / 2; case 2: return K / 2 + K / 8; default: return K / 4 + K / 8; }
}

// reference weights: int8 in [-127,127] (d8/s8) or [-8,7] (d4/s4), with 2:4 pruning for s*
static void make(mat * m, int fmt, int64_t N, int64_t K, const float * W) {
    m->fmt = fmt; m->N = N; m->K = K; m->row_bytes = row_bytes(fmt, K);
    m->q = aligned_alloc(64, (N * m->row_bytes + 63) / 64 * 64);
    m->sc = aligned_alloc(64, (N * K / 32 * 4 + 63) / 64 * 64);
    m->corr = aligned_alloc(64, (N * 4 + 63) / 64 * 64);
    const int bits4 = fmt == 1 || fmt == 3, sparse = fmt >= 2;
    int8_t * w = malloc(K);
    for (int64_t r = 0; r < N; r++) {
        const float * src = W + r * K;
        float keep[K];
        memcpy(keep, src, K * 4);
        if (sparse) for (int64_t g = 0; g < K; g += 4) {   // zero the 2 smallest of 4
            for (int z = 0; z < 2; z++) { int mi = -1; for (int t = 0; t < 4; t++) if (keep[g+t] != 0 && (mi < 0 || fabsf(keep[g+t]) < fabsf(keep[g+mi]))) mi = t; keep[g+mi] = 0; }
        }
        double corr = 0;
        for (int64_t b = 0; b < K / 32; b++) {
            float amax = 0; for (int t = 0; t < 32; t++) amax = fmaxf(amax, fabsf(keep[b*32+t]));
            const float qmax = bits4 ? 7.f : 127.f;
            const float d = amax / qmax, id = d ? 1 / d : 0;
            int sw = 0;
            for (int t = 0; t < 32; t++) { int v = (int)lrintf(keep[b*32+t] * id); if (v > qmax) v = qmax; if (v < -qmax-1) v = -qmax-1; w[b*32+t] = v; sw += v; }
            m->sc[r * (K/32) + b] = d; corr += 128.0 * d * sw;
        }
        m->corr[r] = (float)corr;
        uint8_t * o = m->q + r * m->row_bytes;
        if (fmt == 0) memcpy(o, w, K);
        else if (fmt == 1) for (int64_t c = 0; c < K; c += 64) for (int i = 0; i < 32; i++)   // byte i: w[i] | w[i+32] << 4, offset 8
            o[c/2 + i] = (uint8_t)((w[c+i] + 8) | ((w[c+32+i] + 8) << 4));
        else for (int64_t c = 0; c < K; c += 64) {
            uint64_t mask = 0; int8_t kept[32]; int nk = 0;
            for (int i = 0; i < 64; i++) if (w[c+i] != 0 || ((keep[c+i] != 0) && 0)) { mask |= 1ull << i; kept[nk++] = w[c+i]; }
            // pad to exactly 32 kept per 64 (quantized-to-zero survivors still occupy a slot)
            for (int g = 0; g < 64 && nk < 32; g += 4) {
                int cnt = __builtin_popcountll((mask >> g) & 15);
                for (int t = 0; t < 4 && cnt < 2; t++) if (!((mask >> (g+t)) & 1)) { mask |= 1ull << (g+t); cnt++; nk++; }
            }
            // rebuild kept in position order
            nk = 0; for (int i = 0; i < 64; i++) if ((mask >> i) & 1) kept[nk++] = w[c+i];
            if (fmt == 2) { uint8_t * blk = o + (c/64) * 40; memcpy(blk, &mask, 8); memcpy(blk + 8, kept, 32); }
            else { uint8_t * blk = o + (c/64) * 24; memcpy(blk, &mask, 8);
                   for (int i = 0; i < 16; i++) blk[8 + i] = (uint8_t)((kept[i] & 15) | ((kept[i+16] & 15) << 4)); }
        }
    }
    free(w);
}

// x quantized once per token: xq int8, xs scale; xu = xq ^ 0x80 (= xq + 128 as u8); xsum per 32 block
typedef struct { int8_t * xq; uint8_t * xu; int32_t * xsum; float xs; } act;

static inline __m512 two_scales(const float * s) {
    return _mm512_insertf32x8(_mm512_set1_ps(s[0]), _mm256_set1_ps(s[1]), 1);
}

static inline __m512i chunk_dp(const mat * m, const act * a, const uint8_t * q, int64_t c,
                               __m512i m4, __m512i lut) {
    __m512i dp;
    if (m->fmt == 0) {
        const __m512i w = _mm512_loadu_si512(q + c * 64);
        dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(a->xu + c * 64), w);
    } else if (m->fmt == 1) {
        const __m256i raw = _mm256_loadu_si256((const __m256i *)(q + c * 32));
        const __m512i r2 = _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1);
        const __m512i w = _mm512_and_si512(r2, m4);                         // 0..15 (offset 8)
        dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, _mm512_loadu_si512(a->xq + c * 64));
        // subtract 8 * sum(x) per 32-block, spread over its 8 lanes (lanes 0-7 block 0, 8-15 block 1)
        const __m512i s8 = _mm512_inserti32x8(_mm512_set1_epi32(a->xsum[2*c]), _mm256_set1_epi32(a->xsum[2*c+1]), 1);
        dp = _mm512_sub_epi32(dp, s8);
    } else if (m->fmt == 2) {
        const uint8_t * blk = q + c * 40;
        uint64_t mask; memcpy(&mask, blk, 8);
        const __m512i w = _mm512_maskz_expand_epi8(mask, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(blk + 8))));
        dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(a->xu + c * 64), w);
    } else {
        const uint8_t * blk = q + c * 24;
        uint64_t mask; memcpy(&mask, blk, 8);
        const __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 8));
        const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1), _mm256_set1_epi8(15));
        const __m512i vals = _mm512_shuffle_epi8(lut, _mm512_castsi256_si512(nib));   // signed -8..7, 32 packed
        const __m512i w = _mm512_maskz_expand_epi8(mask, vals);
        dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(a->xu + c * 64), w);
    }
    return dp;
}

static void gemv_rows(const mat * m, const act * a, float * y, int64_t r0, int64_t r1) {
    const int64_t K = m->K, nb = K / 64;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,2,3,4,5,6,7,-8,-7,-6,-5,-4,-3,-2,-1));
    for (int64_t r = r0; r < r1; r++) {
        const uint8_t * q = m->q + r * m->row_bytes;
        const float * sc = m->sc + r * (K / 32);
        __m512 acc[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (int64_t c = 0; c < nb; c += 4)       // 4 independent chains (nb % 4 == 0)
            for (int u = 0; u < 4; u++)
                acc[u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(chunk_dp(m, a, q, c + u, m4, lut)), two_scales(sc + 2 * (c + u)), acc[u]);
        float v = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])));
        if (m->fmt != 1) v -= m->corr[r];
        y[r] = v * a->xs;
    }
}

typedef struct { const mat * m; const act * a; float * y; int64_t r0, r1; } job;
static void * run(void * p) { job * j = p; gemv_rows(j->m, j->a, j->y, j->r0, j->r1); return NULL; }
static void gemv(const mat * m, const act * a, float * y, int nth) {
    pthread_t th[64]; job jb[64];
    for (int t = 0; t < nth; t++) { jb[t] = (job){ m, a, y, m->N * t / nth, m->N * (t + 1) / nth }; if (t) pthread_create(&th[t], NULL, run, &jb[t]); }
    run(&jb[0]);
    for (int t = 1; t < nth; t++) pthread_join(th[t], NULL);
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 1;
    const int64_t N = 8192, K = 2048;            // ffn_gate/up shape of a 1B model
    srand(1);
    float * W = malloc(N * K * 4), * x = malloc(K * 4);
    for (int64_t i = 0; i < N * K; i++) W[i] = ((rand() / (float)RAND_MAX) - 0.5f);
    for (int64_t i = 0; i < K; i++) x[i] = ((rand() / (float)RAND_MAX) - 0.5f);
    act a = { aligned_alloc(64, K), aligned_alloc(64, K), aligned_alloc(64, K / 32 * 4), 0 };
    float amax = 0; for (int i = 0; i < K; i++) amax = fmaxf(amax, fabsf(x[i]));
    a.xs = amax / 127;
    for (int i = 0; i < K; i++) { a.xq[i] = (int8_t)lrintf(x[i] / a.xs); a.xu[i] = (uint8_t)(a.xq[i] ^ 0x80); }
    for (int b = 0; b < K / 32; b++) { int s = 0; for (int t = 0; t < 32; t++) s += a.xq[b*32+t]; a.xsum[b] = s; }
    const char * names[4] = { "d8 dense int8 ", "d4 dense int4 ", "s8 2:4 int8   ", "s4 2:4 int4   " };
    float * y = aligned_alloc(64, N * 4);
    mat * cp[4]; int ncp[4]; size_t fbytes[4];
    for (int fmt = 0; fmt < 4; fmt++) {
        mat proto; make(&proto, fmt, N, K, W);
        // correctness vs a scalar reference on the same quantized (and pruned) weights
        gemv(&proto, &a, y, 1);
        double err = 0, nrm = 0;
        for (int64_t r = 0; r < N; r++) {
            double s = 0; const float * sc = proto.sc + r * (K / 32);
            const uint8_t * q = proto.q + r * proto.row_bytes;
            for (int64_t c = 0; c < K; c++) {
                int v;
                if (fmt == 0) v = (int8_t)q[c];
                else if (fmt == 1) { int64_t blk = c / 64, i = c % 64; v = (i < 32 ? (q[blk*32 + i] & 15) : (q[blk*32 + i - 32] >> 4)) - 8; }
                else {
                    int64_t blk = c / 64, i = c % 64; const uint8_t * b = q + blk * (fmt == 2 ? 40 : 24);
                    uint64_t mask; memcpy(&mask, b, 8);
                    if (!((mask >> i) & 1)) v = 0;
                    else { int pos = __builtin_popcountll(mask & ((1ull << i) - 1));
                           if (fmt == 2) v = (int8_t)b[8 + pos];
                           else { int nb = pos < 16 ? (b[8 + pos] & 15) : (b[8 + pos - 16] >> 4); v = nb >= 8 ? nb - 16 : nb; } }
                }
                s += (double)v * sc[c / 32] * a.xq[c] * a.xs;
            }
            err += (s - y[r]) * (s - y[r]); nrm += s * s;
        }
        printf("%s check: rel.err %.1e\n", names[fmt], sqrt(err / nrm));
        // streaming: enough copies that the total is well past the 504 MB L3
        fbytes[fmt] = N * proto.row_bytes + N * K / 32 * 4;
        ncp[fmt] = (int)(1200e6 / fbytes[fmt]) + 1;
        cp[fmt] = malloc(sizeof(mat) * ncp[fmt]);
        for (int c = 0; c < ncp[fmt]; c++) { mat * m = &cp[fmt][c]; *m = proto;
            m->q = aligned_alloc(64, (N * proto.row_bytes + 63) / 64 * 64); memcpy(m->q, proto.q, N * proto.row_bytes);
            m->sc = aligned_alloc(64, (N * K / 32 * 4 + 63) / 64 * 64); memcpy(m->sc, proto.sc, N * K / 32 * 4); }
    }
    // alternate formats round by round (the VM is noisy), report medians
    enum { R = 9 };
    double t[4][R];
    for (int r = 0; r < R; r++) for (int fmt = 0; fmt < 4; fmt++) {
        double t0 = now();
        for (int c = 0; c < ncp[fmt]; c++) gemv(&cp[fmt][c], &a, y, nth);
        t[fmt][r] = (now() - t0) / ncp[fmt];
    }
    double med[4];
    for (int fmt = 0; fmt < 4; fmt++) {
        for (int i = 0; i < R; i++) for (int j = i + 1; j < R; j++) if (t[fmt][j] < t[fmt][i]) { double x = t[fmt][i]; t[fmt][i] = t[fmt][j]; t[fmt][j] = x; }
        med[fmt] = t[fmt][R / 2];
        printf("%s  %5.1f B/64w  median %7.3f ms  %5.1f GB/s\n", names[fmt], fbytes[fmt] * 64.0 / (N * K), med[fmt] * 1e3, fbytes[fmt] / med[fmt] / 1e9);
    }
    printf("2:4 int8 vs dense int8: %.2fx   2:4 int4 vs dense int4: %.2fx   (%d threads, %d rounds)\n", med[0] / med[2], med[1] / med[3], nth, R);
    return 0;
}
