#include "anvil_sieve.h"
#if ANVIL_SIEVE_SIMD
#include <immintrin.h>
#endif
#include <math.h>
#include <string.h>
#include <stdlib.h>

// Layout, for each super-block S (256 inputs): D[N] fp16, DMIN[N] fp16, then
// for each of its 8 blocks (32 inputs): SC[N] u8, M[N] u8, then 8 quads x (2N bytes).
// Inside a quad, per 32 outputs a 64-byte chunk: byte 4j+t = output j (low nibble)
// and j+16 (high nibble) for input 4*quad+t, unsigned 0..15 as in Q4_K.
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; } q4k_blk;

int anvil_sieve_supported(void) { return ANVIL_SIEVE_SIMD; }

static inline size_t blk_bytes(int64_t N) { return (size_t)N * 2 + 8 * (size_t)N * 2; }
static inline size_t sb_bytes(int64_t N) { return (size_t)N * 4 + 8 * blk_bytes(N); }
size_t anvil_sieve_q4k_size(int64_t N, int64_t K) { return (size_t)(K / 256) * sb_bytes(N); }

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void anvil_sieve_q4k_pack(const void * src, void * dst, int64_t N, int64_t K) {
    const q4k_blk * in = src;
    uint8_t * out = dst;
    const int64_t nsb = K / 256;
    memset(out, 0, anvil_sieve_q4k_size(N, K));
    for (int64_t S = 0; S < nsb; S++) {
        uint8_t * sb = out + S * sb_bytes(N);
        uint16_t * D = (uint16_t *)sb, * DM = D + N;
        for (int64_t o = 0; o < N; o++) {
            const q4k_blk * x = in + o * nsb + S;
            D[o] = x->d; DM[o] = x->dmin;
            for (int j = 0; j < 8; j++) {
                uint8_t * bb = sb + (size_t)N * 4 + j * blk_bytes(N);
                get_scale_min_k4(j, x->scales, &bb[o], &bb[N + o]);
                // Q4_K: block j uses qs[32*(j/2) + l], low nibble if j even else high
                for (int l = 0; l < 32; l++) {
                    const uint8_t byte = x->qs[32 * (j / 2) + l];
                    const int v = (j & 1) ? (byte >> 4) : (byte & 15);
                    const int quad = l / 4, t = l % 4, jj = (int)(o % 32);
                    uint8_t * p = bb + (size_t)N * 2 + (size_t)quad * N * 2 + (o / 32) * 64 + 4 * (jj % 16) + t;
                    *p = jj < 16 ? (uint8_t)((*p & 0xF0) | v) : (uint8_t)((*p & 0x0F) | (v << 4));
                }
            }
        }
    }
}

static inline float quad_max(const float * q) { return fmaxf(fmaxf(fabsf(q[0]), fabsf(q[1])), fmaxf(fabsf(q[2]), fabsf(q[3]))); }

static float kth_smallest(float * a, int64_t n, int64_t k) {
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const float p = a[(lo + hi) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
}

float anvil_sieve_threshold(const float * x, int64_t K, float density, float * scratch) {
    if (density >= 1.0f) return 0.0f;
    const int64_t nq = K / 4;
    for (int64_t i = 0; i < nq; i++) scratch[i] = quad_max(x + 4 * i);
    int64_t k = (int64_t)((1.0f - density) * nq);
    if (k <= 0) return 0.0f;
    if (k >= nq) k = nq - 1;
    return kth_smallest(scratch, nq, k);
}

#if ANVIL_SIEVE_SIMD
void anvil_sieve_q4k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y, int32_t * scratch) {
    const uint8_t * base = W;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (int64_t o = t0 * ANVIL_SIEVE_TILE; o < t1 * ANVIL_SIEVE_TILE; o += 16) _mm512_storeu_ps(y + o, _mm512_setzero_ps());
    for (int64_t S = 0; S < K / 256; S++) {
        // ---- activation side, once per super-block (shared by all tiles) ----
        const float * xs = x + S * 256;
        float amax = 0; uint8_t sel[8][8]; int ns[8]; int any = 0;
        for (int j = 0; j < 8; j++) {
            ns[j] = 0;
            for (int q = 0; q < 8; q++) {
                const float mx = quad_max(xs + 32 * j + 4 * q);
                if (mx >= thresh && mx > 0) { sel[j][ns[j]++] = (uint8_t)q; if (mx > amax) amax = mx; }
            }
            any |= ns[j];
        }
        if (!any) continue;
        const float ix = 127.0f / amax;
        __m512i xb[8][8];
        int32_t xsum[8];
        for (int j = 0; j < 8; j++) {
            xsum[j] = 0;
            for (int s2 = 0; s2 < ns[j]; s2++) {
                int8_t v[4];
                for (int t = 0; t < 4; t++) { const int iv = (int)lrintf(xs[32 * j + 4 * sel[j][s2] + t] * ix); v[t] = (int8_t)iv; xsum[j] += iv; }
                int32_t xv; memcpy(&xv, v, 4);
                xb[j][s2] = _mm512_set1_epi32(xv);
            }
        }
        const uint8_t * sb = base + S * sb_bytes(N);
        const uint16_t * D = (const uint16_t *)sb, * DM = D + N;
        const __m512 xsc = _mm512_set1_ps(amax / 127.0f);
        // ---- weights: tiles inner so each selected quad is streamed as one forward run ----
        // Block-major, tile-minor: at any time only the <=8 selected quads of one
        // block are being streamed (few concurrent prefetch streams, each a long
        // forward run). Integer partial sums for the super-block live in `acc`.
        int32_t * isum = scratch, * imin = scratch + N;
        int first = 1;
        for (int j = 0; j < 8; j++) {
            if (!ns[j]) continue;
            const uint8_t * bb = sb + (size_t)N * 4 + j * blk_bytes(N);
            const uint8_t * qp[8];
            for (int s2 = 0; s2 < ns[j]; s2++) qp[s2] = bb + (size_t)N * 2 + (size_t)sel[j][s2] * N * 2;
            const __m512i xsv = _mm512_set1_epi32(xsum[j]);
            for (int64_t o0 = t0 * ANVIL_SIEVE_TILE; o0 < t1 * ANVIL_SIEVE_TILE; o0 += 128) {
                __m512i a[8];
                for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_si512();
                for (int s2 = 0; s2 < ns[j]; s2++) {
                    const uint8_t * qq = qp[s2] + o0 * 2;
                    const __m512i xv = xb[j][s2];
                    for (int c = 0; c < 4; c++) {
                        const __m512i raw = _mm512_load_si512(qq + c * 64);
                        a[2*c]   = _mm512_dpbusd_epi32(a[2*c],   _mm512_and_si512(raw, m4), xv);
                        a[2*c+1] = _mm512_dpbusd_epi32(a[2*c+1], _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4), xv);
                    }
                }
                for (int k = 0; k < 8; k++) {
                    const int64_t o = o0 + 16 * k;
                    const __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bb + o)));
                    const __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bb + N + o)));
                    __m512i is = _mm512_mullo_epi32(a[k], sc), im = _mm512_mullo_epi32(mn, xsv);
                    if (!first) { is = _mm512_add_epi32(is, _mm512_load_si512(isum + o)); im = _mm512_add_epi32(im, _mm512_load_si512(imin + o)); }
                    _mm512_store_si512(isum + o, is);
                    _mm512_store_si512(imin + o, im);
                }
            }
            first = 0;
        }
        for (int64_t o = t0 * ANVIL_SIEVE_TILE; o < t1 * ANVIL_SIEVE_TILE; o += 16) {
            const __m512 d  = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(D  + o))), xsc);
            const __m512 dm = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(DM + o))), xsc);
            __m512 f = _mm512_loadu_ps(y + o);
            f = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_load_si512(isum + o)), f);
            f = _mm512_fnmadd_ps(dm, _mm512_cvtepi32_ps(_mm512_load_si512(imin + o)), f);
            _mm512_storeu_ps(y + o, f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Sieve-Q6K. Per super-block S: D[N] fp16, then 16 blocks of 16 inputs:
// SC[N] int8, then 4 quads, each N/32 chunks of 96 bytes:
//   64 B low nibbles (byte 4j+t: output j low / j+16 high nibble, input t)
//   32 B high 2-bit parts (byte j = output j, bits 2t..2t+1 = input t)
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } q6k_blk;
static inline size_t q6_blk_bytes(int64_t N) { return (size_t)N + 4 * (size_t)N * 3; }
static inline size_t q6_sb_bytes(int64_t N) { return (size_t)N * 2 + 16 * q6_blk_bytes(N); }
size_t anvil_sieve_q6k_size(int64_t N, int64_t K) { return (size_t)(K / 256) * q6_sb_bytes(N); }

static inline int q6_value(const q6k_blk * x, int e) {
    const int h = e / 128, r = e % 128, part = r / 32, l = r % 32;
    const uint8_t qh = x->qh[32 * h + l];
    const uint8_t ql = x->ql[64 * h + (part & 1) * 32 + l];
    const int lo = (part < 2) ? (ql & 15) : (ql >> 4);
    return lo | (((qh >> (2 * part)) & 3) << 4);
}

void anvil_sieve_q6k_pack(const void * src, void * dst, int64_t N, int64_t K) {
    const q6k_blk * in = src;
    uint8_t * out = dst;
    const int64_t nsb = K / 256;
    memset(out, 0, anvil_sieve_q6k_size(N, K));
    for (int64_t S = 0; S < nsb; S++) {
        uint8_t * sb = out + S * q6_sb_bytes(N);
        for (int64_t o = 0; o < N; o++) {
            const q6k_blk * x = in + o * nsb + S;
            ((uint16_t *)sb)[o] = x->d;
            for (int j = 0; j < 16; j++) {
                uint8_t * bb = sb + (size_t)N * 2 + j * q6_blk_bytes(N);
                bb[o] = (uint8_t)x->scales[j];
                for (int l = 0; l < 16; l++) {
                    const int v = q6_value(x, 16 * j + l);
                    const int quad = l / 4, t = l % 4, jj = (int)(o % 32);
                    uint8_t * chunk = bb + N + (size_t)quad * N * 3 + (o / 32) * 96;
                    uint8_t * p = chunk + 4 * (jj % 16) + t;
                    *p = jj < 16 ? (uint8_t)((*p & 0xF0) | (v & 15)) : (uint8_t)((*p & 0x0F) | ((v & 15) << 4));
                    chunk[64 + jj] |= (uint8_t)((v >> 4) << (2 * t));
                }
            }
        }
    }
}

#if ANVIL_SIEVE_SIMD
void anvil_sieve_q6k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y, int32_t * scratch) {
    const uint8_t * base = W;
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(3);
    // byte k of each dword picks bits 2k.. of that dword's low byte
    const __m512i msctl = _mm512_set1_epi64(0x2624222006040200LL);
    const int64_t ob = t0 * ANVIL_SIEVE_TILE, oe = t1 * ANVIL_SIEVE_TILE;
    for (int64_t o = ob; o < oe; o += 16) _mm512_storeu_ps(y + o, _mm512_setzero_ps());
    int32_t * isum = scratch;
    for (int64_t S = 0; S < K / 256; S++) {
        const float * xs = x + S * 256;
        float amax = 0; uint8_t sel[16][4]; int ns[16]; int any = 0;
        for (int j = 0; j < 16; j++) {
            ns[j] = 0;
            for (int q = 0; q < 4; q++) {
                const float mx = quad_max(xs + 16 * j + 4 * q);
                if (mx >= thresh && mx > 0) { sel[j][ns[j]++] = (uint8_t)q; if (mx > amax) amax = mx; }
            }
            any |= ns[j];
        }
        if (!any) continue;
        const float ix = 127.0f / amax;
        __m512i xb[16][4]; int32_t xsum[16];
        for (int j = 0; j < 16; j++) {
            xsum[j] = 0;
            for (int s2 = 0; s2 < ns[j]; s2++) {
                int8_t v[4];
                for (int t = 0; t < 4; t++) { const int iv = (int)lrintf(xs[16 * j + 4 * sel[j][s2] + t] * ix); v[t] = (int8_t)iv; xsum[j] += iv; }
                int32_t xv; memcpy(&xv, v, 4);
                xb[j][s2] = _mm512_set1_epi32(xv);
            }
        }
        const uint8_t * sb = base + S * q6_sb_bytes(N);
        int first = 1;
        for (int j = 0; j < 16; j++) {
            if (!ns[j]) continue;
            const uint8_t * bb = sb + (size_t)N * 2 + j * q6_blk_bytes(N);
            const uint8_t * qp[4];
            for (int s2 = 0; s2 < ns[j]; s2++) qp[s2] = bb + N + (size_t)sel[j][s2] * N * 3;
            const __m512i off = _mm512_set1_epi32(32 * xsum[j]);
            for (int64_t o0 = ob; o0 < oe; o0 += 128) {
                __m512i a[8];
                for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_si512();
                for (int s2 = 0; s2 < ns[j]; s2++) {
                    const uint8_t * qq = qp[s2] + (o0 / 32) * 96;
                    const __m512i xv = xb[j][s2];
                    for (int c = 0; c < 4; c++) {
                        const uint8_t * ch = qq + c * 96;
                        const __m512i lo = _mm512_loadu_si512(ch);
                        const __m512i ha = _mm512_slli_epi16(_mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ch + 64)))), m3), 4);
                        const __m512i hb = _mm512_slli_epi16(_mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ch + 80)))), m3), 4);
                        a[2*c]   = _mm512_dpbusd_epi32(a[2*c],   _mm512_or_si512(_mm512_and_si512(lo, m4), ha), xv);
                        a[2*c+1] = _mm512_dpbusd_epi32(a[2*c+1], _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo, 4), m4), hb), xv);
                    }
                }
                for (int k = 0; k < 8; k++) {
                    const int64_t o = o0 + 16 * k;
                    const __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(bb + o)));
                    __m512i is = _mm512_mullo_epi32(_mm512_sub_epi32(a[k], off), sc);
                    if (!first) is = _mm512_add_epi32(is, _mm512_load_si512(isum + o));
                    _mm512_store_si512(isum + o, is);
                }
            }
            first = 0;
        }
        const __m512 xsc = _mm512_set1_ps(amax / 127.0f);
        const uint16_t * D = (const uint16_t *)sb;
        for (int64_t o = ob; o < oe; o += 16) {
            const __m512 d = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(D + o))), xsc);
            _mm512_storeu_ps(y + o, _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_load_si512(isum + o)), _mm512_loadu_ps(y + o)));
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Batched dense kernels (prompt processing). Up to 4 tokens share every weight
// load; 64-output tiles keep 4 tokens x 4 accumulators in registers.
#if ANVIL_SIEVE_SIMD
static void quant_sb(const float * xs, int nblk, int bsz, int8_t * q, int32_t * bsum, float * scale) {
    float amax = 0;
    for (int i = 0; i < 256; i++) amax = fmaxf(amax, fabsf(xs[i]));
    const float ix = amax ? 127.0f / amax : 0;
    *scale = amax / 127.0f;
    for (int b = 0; b < nblk; b++) {
        int32_t s = 0;
        for (int i = 0; i < bsz; i++) { const int v = (int)lrintf(xs[b * bsz + i] * ix); q[b * bsz + i] = (int8_t)v; s += v; }
        bsum[b] = s;
    }
}

void anvil_sieve_q4k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch) {
    const uint8_t * base = W;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const int64_t ob = t0 * ANVIL_SIEVE_TILE, oe = t1 * ANVIL_SIEVE_TILE;
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nt = ncols - c0 < 4 ? ncols - c0 : 4;
        for (int t = 0; t < nt; t++) for (int64_t o = ob; o < oe; o += 16) _mm512_storeu_ps(Y + (c0 + t) * ldy + o, _mm512_setzero_ps());
        for (int64_t S = 0; S < K / 256; S++) {
            int8_t q[4][256] __attribute__((aligned(64))); int32_t bsum[4][8]; float xsc[4];
            for (int t = 0; t < nt; t++) quant_sb(X + (c0 + t) * ldx + S * 256, 8, 32, q[t], bsum[t], &xsc[t]);
            const uint8_t * sb = base + S * sb_bytes(N);
            for (int j = 0; j < 8; j++) {
                const uint8_t * bb = sb + (size_t)N * 4 + j * blk_bytes(N);
                for (int64_t o0 = ob; o0 < oe; o0 += 64) {
                    __m512i a[4][4];
                    for (int t = 0; t < 4; t++) for (int k = 0; k < 4; k++) a[t][k] = _mm512_setzero_si512();
                    for (int quad = 0; quad < 8; quad++) {
                        const uint8_t * qq = bb + (size_t)N * 2 + (size_t)quad * N * 2 + o0 * 2;
                        __m512i xv[4];
                        for (int t = 0; t < nt; t++) { int32_t v; memcpy(&v, q[t] + 32 * j + 4 * quad, 4); xv[t] = _mm512_set1_epi32(v); }
                        for (int c = 0; c < 2; c++) {
                            const __m512i raw = _mm512_load_si512(qq + c * 64);
                            const __m512i lo = _mm512_and_si512(raw, m4), hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
                            for (int t = 0; t < nt; t++) {
                                a[t][2*c]   = _mm512_dpbusd_epi32(a[t][2*c],   lo, xv[t]);
                                a[t][2*c+1] = _mm512_dpbusd_epi32(a[t][2*c+1], hi, xv[t]);
                            }
                        }
                    }
                    for (int k = 0; k < 4; k++) {
                        const int64_t o = o0 + 16 * k;
                        const __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bb + o)));
                        const __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bb + N + o)));
                        for (int t = 0; t < nt; t++) {
                            int32_t * isum = scratch + (size_t)t * 2 * N, * imin = isum + N;
                            __m512i is = _mm512_mullo_epi32(a[t][k], sc), im = _mm512_mullo_epi32(mn, _mm512_set1_epi32(bsum[t][j]));
                            if (j) { is = _mm512_add_epi32(is, _mm512_load_si512(isum + o)); im = _mm512_add_epi32(im, _mm512_load_si512(imin + o)); }
                            _mm512_store_si512(isum + o, is); _mm512_store_si512(imin + o, im);
                        }
                    }
                }
            }
            const uint16_t * D = (const uint16_t *)sb, * DM = D + N;
            for (int t = 0; t < nt; t++) {
                const int32_t * isum = scratch + (size_t)t * 2 * N, * imin = isum + N;
                const __m512 xs = _mm512_set1_ps(xsc[t]);
                float * y = Y + (c0 + t) * ldy;
                for (int64_t o = ob; o < oe; o += 16) {
                    const __m512 d  = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(D  + o))), xs);
                    const __m512 dm = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(DM + o))), xs);
                    __m512 f = _mm512_loadu_ps(y + o);
                    f = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_load_si512(isum + o)), f);
                    f = _mm512_fnmadd_ps(dm, _mm512_cvtepi32_ps(_mm512_load_si512(imin + o)), f);
                    _mm512_storeu_ps(y + o, f);
                }
            }
        }
    }
}

void anvil_sieve_q6k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch) {
    const uint8_t * base = W;
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(3);
    const __m512i msctl = _mm512_set1_epi64(0x2624222006040200LL);
    const int64_t ob = t0 * ANVIL_SIEVE_TILE, oe = t1 * ANVIL_SIEVE_TILE;
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nt = ncols - c0 < 4 ? ncols - c0 : 4;
        for (int t = 0; t < nt; t++) for (int64_t o = ob; o < oe; o += 16) _mm512_storeu_ps(Y + (c0 + t) * ldy + o, _mm512_setzero_ps());
        for (int64_t S = 0; S < K / 256; S++) {
            int8_t q[4][256] __attribute__((aligned(64))); int32_t bsum[4][16]; float xsc[4];
            for (int t = 0; t < nt; t++) quant_sb(X + (c0 + t) * ldx + S * 256, 16, 16, q[t], bsum[t], &xsc[t]);
            const uint8_t * sb = base + S * q6_sb_bytes(N);
            for (int j = 0; j < 16; j++) {
                const uint8_t * bb = sb + (size_t)N * 2 + j * q6_blk_bytes(N);
                for (int64_t o0 = ob; o0 < oe; o0 += 64) {
                    __m512i a[4][4];
                    for (int t = 0; t < 4; t++) for (int k = 0; k < 4; k++) a[t][k] = _mm512_setzero_si512();
                    for (int quad = 0; quad < 4; quad++) {
                        const uint8_t * qq = bb + N + (size_t)quad * N * 3 + (o0 / 32) * 96;
                        __m512i xv[4];
                        for (int t = 0; t < nt; t++) { int32_t v; memcpy(&v, q[t] + 16 * j + 4 * quad, 4); xv[t] = _mm512_set1_epi32(v); }
                        for (int c = 0; c < 2; c++) {
                            const uint8_t * ch = qq + c * 96;
                            const __m512i lo = _mm512_loadu_si512(ch);
                            const __m512i ha = _mm512_slli_epi16(_mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ch + 64)))), m3), 4);
                            const __m512i hb = _mm512_slli_epi16(_mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ch + 80)))), m3), 4);
                            const __m512i va = _mm512_or_si512(_mm512_and_si512(lo, m4), ha);
                            const __m512i vb = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo, 4), m4), hb);
                            for (int t = 0; t < nt; t++) {
                                a[t][2*c]   = _mm512_dpbusd_epi32(a[t][2*c],   va, xv[t]);
                                a[t][2*c+1] = _mm512_dpbusd_epi32(a[t][2*c+1], vb, xv[t]);
                            }
                        }
                    }
                    for (int k = 0; k < 4; k++) {
                        const int64_t o = o0 + 16 * k;
                        const __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(bb + o)));
                        for (int t = 0; t < nt; t++) {
                            int32_t * isum = scratch + (size_t)t * 2 * N;
                            __m512i is = _mm512_mullo_epi32(_mm512_sub_epi32(a[t][k], _mm512_set1_epi32(32 * bsum[t][j])), sc);
                            if (j) is = _mm512_add_epi32(is, _mm512_load_si512(isum + o));
                            _mm512_store_si512(isum + o, is);
                        }
                    }
                }
            }
            const uint16_t * D = (const uint16_t *)sb;
            for (int t = 0; t < nt; t++) {
                const int32_t * isum = scratch + (size_t)t * 2 * N;
                const __m512 xs = _mm512_set1_ps(xsc[t]);
                float * y = Y + (c0 + t) * ldy;
                for (int64_t o = ob; o < oe; o += 16) {
                    const __m512 d = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(D + o))), xs);
                    _mm512_storeu_ps(y + o, _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_load_si512(isum + o)), _mm512_loadu_ps(y + o)));
                }
            }
        }
    }
}
#else
// Built without AVX-512 (F/BW/VL/VNNI): Sieve is unavailable and
// anvil_sieve_supported() returns 0, so callers never reach these.
void anvil_sieve_q4k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y, int32_t * scratch) {
    (void)W; (void)N; (void)K; (void)t0; (void)t1; (void)x; (void)thresh; (void)y; (void)scratch; abort();
}
void anvil_sieve_q6k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y, int32_t * scratch) {
    (void)W; (void)N; (void)K; (void)t0; (void)t1; (void)x; (void)thresh; (void)y; (void)scratch; abort();
}
void anvil_sieve_q4k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch) {
    (void)W; (void)N; (void)K; (void)t0; (void)t1; (void)X; (void)ldx; (void)Y; (void)ldy; (void)ncols; (void)scratch; abort();
}
void anvil_sieve_q6k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch) {
    (void)W; (void)N; (void)K; (void)t0; (void)t1; (void)X; (void)ldx; (void)Y; (void)ldy; (void)ncols; (void)scratch; abort();
}
#endif // ANVIL_SIEVE_SIMD
