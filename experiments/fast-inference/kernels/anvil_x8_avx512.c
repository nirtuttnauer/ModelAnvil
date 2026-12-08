// Eight-row interleaved Q8_0 and Q5_0 weights with AVX-512 VNNI GEMV and GEMM.
//
// Stock ggml has no x86 repack for these formats, so a token's matrix-vector
// product runs one weight row at a time (ggml_vec_dot_*). Single-row kernels
// spend much of their time on per-block overhead: scale conversion, a
// horizontal sum per row and, for Q5_0, rebuilding the 5th bit. Interleaving
// eight rows (8 bytes at a time, like ggml's block_q4_0x8) lets one 64-byte
// load feed eight rows, makes the activation a single 64-bit broadcast, and
// keeps the eight row sums in one register for the whole row.
//
// Repacked layouts (same byte size as eight source blocks, so they fit ggml's
// repack buffer):
//   anvil_block_q8_0x8: d[8], qs[256]: byte i*8+k = row i%8, element (i/8)*8+k,
//                       stored as w ^ 0x80 (= w + 128, unsigned for VPDPBUSD).
//   anvil_block_q5_0x8: d[8], qs[128]: nibble layout of ggml's block_q4_0x8
//                       (no xor), then qh[32]: byte c*8+r = byte c of row r's qh,
//                       so each 8-byte group is the 64-bit 5th-bit mask of one
//                       64-byte register.
// The offset (128 or 16) is removed once per block with offset * sum(activation).
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

typedef struct { anvil_half d; int8_t qs[32]; } q8_0_t;
typedef struct { anvil_half d; uint8_t qh[4]; uint8_t qs[16]; } q5_0_t;

void anvil_repack_q8_0_x8(const void * src, void * dst, int nrows, int n) {
    const int nb = n / 32;
    const q8_0_t * in = src;
    anvil_block_q8_0x8 * out = dst;
    for (int r = 0; r < nrows; r += 8)
        for (int b = 0; b < nb; b++) {
            anvil_block_q8_0x8 * o = out + (size_t)(r / 8) * nb + b;
            for (int i = 0; i < 8; i++) o->d[i] = in[(size_t)(r + i) * nb + b].d;
            for (int i = 0; i < 32; i++)
                for (int k = 0; k < 8; k++)
                    o->qs[i * 8 + k] = (uint8_t)in[(size_t)(r + i % 8) * nb + b].qs[(i / 8) * 8 + k] ^ 0x80;
        }
}

void anvil_repack_q5_0_x8(const void * src, void * dst, int nrows, int n) {
    const int nb = n / 32;
    const q5_0_t * in = src;
    anvil_block_q5_0x8 * out = dst;
    for (int r = 0; r < nrows; r += 8)
        for (int b = 0; b < nb; b++) {
            anvil_block_q5_0x8 * o = out + (size_t)(r / 8) * nb + b;
            for (int i = 0; i < 8; i++) o->d[i] = in[(size_t)(r + i) * nb + b].d;
            for (int i = 0; i < 16; i++) memcpy(o->qs + i * 8, in[(size_t)(r + i % 8) * nb + b].qs + (i / 8) * 8, 8);
            for (int c = 0; c < 4; c++)
                for (int i = 0; i < 8; i++) o->qh[c * 8 + i] = in[(size_t)(r + i) * nb + b].qh[c];
        }
}

static float h2f(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

// Unsigned code of element e (0..31) of row r in a repacked block.
static int code_q8(const anvil_block_q8_0x8 * x, int r, int e) { return x->qs[((e / 8) * 8 + r) * 8 + e % 8]; }
static int code_q5(const anvil_block_q5_0x8 * x, int r, int e) {
    const int j = e % 16;                         // byte j of the row's qs
    const uint8_t byte = x->qs[((j / 8) * 8 + r) * 8 + j % 8];
    const int lo = e < 16 ? byte & 15 : byte >> 4;
    const int bit = (x->qh[(e / 8) * 8 + r] >> (e % 8)) & 1;
    return lo | (bit << 4);
}

// ---------------------------------------------------------------- reference
// Activations: one block_q8_0 row (gemv) or block_q8_0x4 groups of 4 rows (gemm).
void anvil_gemv_q8_0_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / 32;
    const anvil_block_q8_0x8 * X = vx;
    const q8_0_t * Y = vy;
    for (int g = 0; g < nc / 8; g++)
        for (int r = 0; r < 8; r++) {
            float acc = 0;
            for (int b = 0; b < nb; b++) {
                const anvil_block_q8_0x8 * x = X + (size_t)g * nb + b;
                int dot = 0;
                for (int e = 0; e < 32; e++) dot += (code_q8(x, r, e) - 128) * Y[b].qs[e];
                acc += h2f(x->d[r]) * h2f(Y[b].d) * (float)dot;
            }
            s[g * 8 + r] = acc;
        }
}

void anvil_gemv_q5_0_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / 32;
    const anvil_block_q5_0x8 * X = vx;
    const q8_0_t * Y = vy;
    for (int g = 0; g < nc / 8; g++)
        for (int r = 0; r < 8; r++) {
            float acc = 0;
            for (int b = 0; b < nb; b++) {
                const anvil_block_q5_0x8 * x = X + (size_t)g * nb + b;
                int dot = 0;
                for (int e = 0; e < 32; e++) dot += (code_q5(x, r, e) - 16) * Y[b].qs[e];
                acc += h2f(x->d[r]) * h2f(Y[b].d) * (float)dot;
            }
            s[g * 8 + r] = acc;
        }
}

// ---------------------------------------------------------------- AVX-512
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

typedef struct { anvil_half d[4]; int8_t qs[128]; } q8_0x4_t;  // ggml's block_q8_0x4, 8-byte interleave

#define ANVIL_MAX_NB 1024  // n up to 32768

// Load the four 64-byte registers of unsigned codes for elements 0-7, 8-15, 16-23, 24-31.
static inline __attribute__((always_inline)) void decode(int fmt, const void * blk, __m512i V[4]) {
    if (fmt == 8) {
        const anvil_block_q8_0x8 * x = blk;
        for (int l = 0; l < 4; l++) V[l] = _mm512_loadu_si512(x->qs + 64 * l);
    } else {
        const anvil_block_q5_0x8 * x = blk;
        const __m512i m4 = _mm512_set1_epi8(0x0F), bit4 = _mm512_set1_epi8(0x10);
        const __m512i raw0 = _mm512_loadu_si512(x->qs), raw1 = _mm512_loadu_si512(x->qs + 64);
        uint64_t h[4]; memcpy(h, x->qh, 32);
        V[0] = _mm512_mask_add_epi8(_mm512_and_si512(raw0, m4), h[0], _mm512_and_si512(raw0, m4), bit4);
        V[1] = _mm512_mask_add_epi8(_mm512_and_si512(raw1, m4), h[1], _mm512_and_si512(raw1, m4), bit4);
        const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4);
        const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4);
        V[2] = _mm512_mask_add_epi8(hi0, h[2], hi0, bit4);
        V[3] = _mm512_mask_add_epi8(hi1, h[3], hi1, bit4);
    }
}

static inline int32_t hsum_epi32_256(__m256i t) {
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
    return _mm_cvtsi128_si32(h);
}

static inline __attribute__((always_inline)) void gemv_x8(int fmt, int n, float * s, const void * vx, const void * vy, int nc) {
    const int nb = n / 32;
    const size_t bsz = fmt == 8 ? sizeof(anvil_block_q8_0x8) : sizeof(anvil_block_q5_0x8);
    const int off = fmt == 8 ? 128 : 16;
    const q8_0_t * Y = vy;
    int32_t offs[ANVIL_MAX_NB];
    float   da[ANVIL_MAX_NB];
    const __m256i ones = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; b++) {
        offs[b] = off * hsum_epi32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, _mm256_loadu_si256((const __m256i *)Y[b].qs)));
        da[b] = _cvtsh_ss(Y[b].d);
    }
    const __mmask16 even = 0x5555;
    const __m512i dup = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i pick = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 14, 12, 10, 8, 6, 4, 2, 0);
    for (int g = 0; g < nc / 8; g++) {
        const char * xg = (const char *)vx + (size_t)g * nb * bsz;
        __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const void * x = xg + (size_t)b * bsz;
            __m512i V[4]; decode(fmt, x, V);
            int64_t a[4]; memcpy(a, Y[b].qs, 32);
            __m512i i0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), V[0], _mm512_set1_epi64(a[0]));
            __m512i i1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), V[1], _mm512_set1_epi64(a[1]));
            i0 = _mm512_dpbusd_epi32(i0, V[2], _mm512_set1_epi64(a[2]));
            i1 = _mm512_dpbusd_epi32(i1, V[3], _mm512_set1_epi64(a[3]));
            __m512i isum = _mm512_add_epi32(i0, i1);
            isum = _mm512_mask_sub_epi32(isum, even, isum, _mm512_set1_epi32(offs[b]));
            const __m512 dv = _mm512_permutexvar_ps(dup, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x))));
            if (b & 1) f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dv, _mm512_set1_ps(da[b])), f1);
            else       f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dv, _mm512_set1_ps(da[b])), f0);
        }
        const __m512 f = _mm512_add_ps(f0, f1);
        const __m512 t = _mm512_add_ps(f, _mm512_permute_ps(f, 0xB1));
        _mm256_storeu_ps(s + g * 8, _mm512_castps512_ps256(_mm512_permutexvar_ps(pick, t)));
    }
}

// s[row * bs + col] for nr activation rows (nr % 4 == 0) and nc weight rows.
static inline __attribute__((always_inline)) void gemm_x8(int fmt, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / 32;
    const size_t bsz = fmt == 8 ? sizeof(anvil_block_q8_0x8) : sizeof(anvil_block_q5_0x8);
    const int off = fmt == 8 ? 128 : 16;
    const __mmask16 even = 0x5555;
    const __m512i dup = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i pick = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i ones = _mm512_set1_epi8(1);
    int32_t offs[ANVIL_MAX_NB][4];
    float   da[ANVIL_MAX_NB][4];
    // Cache blocking (see anvil_q5k_x8_avx512.c): activation tiles of up to 64 rows stay in L2
    // while the weights stream past in tiles of about 256 KB.
    int Ta = (int)((512 * 1024) / ((size_t)nb * 34)) & ~3;
    if (Ta < 4) Ta = 4;
    if (Ta > 64) Ta = 64;
    int T = (int)((256 * 1024) / ((size_t)nb * bsz)) * 8;  // rows (8 per block group)
    if (T < 8) T = 8;
    for (int y0 = 0; y0 < nr; y0 += Ta) {
    const int yend = (nr - y0 < Ta ? nr : y0 + Ta) / 4;
    for (int g0 = 0; g0 < nc; g0 += T) {
    const int gend = (nc - g0 < T ? nc : g0 + T) / 8;
    for (int y = y0 / 4; y < yend; y++) {
        const q8_0x4_t * A = (const q8_0x4_t *)vy + (size_t)y * nb;
        // Per activation row and block: offset * sum and scale.
        for (int b = 0; b < nb; b++) {
            // dword lanes 2i, 2i+1 of each 64-byte half hold chunk i: activation row i % 4.
            const __m512i t0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, _mm512_loadu_si512(A[b].qs));
            const __m512i t1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, _mm512_loadu_si512(A[b].qs + 64));
            int32_t l[16]; _mm512_storeu_si512(l, _mm512_add_epi32(t0, t1));
            for (int j = 0; j < 4; j++) {
                offs[b][j] = off * (l[2 * j] + l[2 * j + 1] + l[2 * j + 8] + l[2 * j + 9]);
                da[b][j] = _cvtsh_ss(A[b].d[j]);
            }
        }
        for (int g = g0 / 8; g < gend; g++) {
            const char * xg = (const char *)vx + (size_t)g * nb * bsz;
            __m512 f[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
            for (int b = 0; b < nb; b++) {
                const void * x = xg + (size_t)b * bsz;
                __m512i V[4]; decode(fmt, x, V);
                const __m512 dv = _mm512_permutexvar_ps(dup, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x))));
                const int64_t * aq = (const int64_t *)A[b].qs;  // chunk (l*4 + j): row j, elements 8l..8l+7
                for (int j = 0; j < 4; j++) {
                    __m512i i0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), V[0], _mm512_set1_epi64(aq[0 * 4 + j]));
                    __m512i i1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), V[1], _mm512_set1_epi64(aq[1 * 4 + j]));
                    i0 = _mm512_dpbusd_epi32(i0, V[2], _mm512_set1_epi64(aq[2 * 4 + j]));
                    i1 = _mm512_dpbusd_epi32(i1, V[3], _mm512_set1_epi64(aq[3 * 4 + j]));
                    __m512i isum = _mm512_add_epi32(i0, i1);
                    isum = _mm512_mask_sub_epi32(isum, even, isum, _mm512_set1_epi32(offs[b][j]));
                    f[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dv, _mm512_set1_ps(da[b][j])), f[j]);
                }
            }
            for (int j = 0; j < 4; j++) {
                const __m512 t = _mm512_add_ps(f[j], _mm512_permute_ps(f[j], 0xB1));
                _mm256_storeu_ps(s + (size_t)(y * 4 + j) * bs + g * 8, _mm512_castps512_ps256(_mm512_permutexvar_ps(pick, t)));
            }
        }
    }
    }
    }
}

void anvil_gemv_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_q8_0_x8_ref(n, s, bs, vx, vy, nr, nc); return; }
    gemv_x8(8, n, s, vx, vy, nc);
}
void anvil_gemv_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_q5_0_x8_ref(n, s, bs, vx, vy, nr, nc); return; }
    gemv_x8(5, n, s, vx, vy, nc);
}
void anvil_gemm_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    gemm_x8(8, n, s, bs, vx, vy, nr, nc);
}
void anvil_gemm_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    gemm_x8(5, n, s, bs, vx, vy, nr, nc);
}

#else
void anvil_gemv_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { anvil_gemv_q8_0_x8_ref(n, s, bs, vx, vy, nr, nc); }
void anvil_gemv_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { anvil_gemv_q5_0_x8_ref(n, s, bs, vx, vy, nr, nc); }
void anvil_gemm_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { (void)n; (void)s; (void)bs; (void)vx; (void)vy; (void)nr; (void)nc; }
void anvil_gemm_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { (void)n; (void)s; (void)bs; (void)vx; (void)vy; (void)nr; (void)nc; }
#endif

#include <stdlib.h>
// Row lengths the 8-row kernels handle (their per-call tables hold 1024 blocks).
int anvil_x8_supported(int n) { return n % 32 == 0 && n / 32 <= 1024; }

// MODELANVIL_EXPERIMENTAL_KERNELS=1 turns the experimental kernels on (read once).
int anvil_flag_on(void) {
    static int v = -1;
    if (v < 0) { const char * e = getenv("MODELANVIL_EXPERIMENTAL_KERNELS"); v = e != NULL && e[0] == '1'; }
    return v;
}
