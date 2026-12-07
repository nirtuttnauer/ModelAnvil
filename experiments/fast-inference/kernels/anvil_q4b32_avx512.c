// AVX-512 VNNI GEMV for ggml's interleaved 4-bit, 32-per-block formats
// (block_q4_0x8 and block_iq4_nlx8) x Q8_0 activations.
//
// Why it is faster than ggml's AVX2 path:
//  * Each 4-bit code goes through a 16-entry table (VPSHUFB) straight to an
//    unsigned byte u = value + offset, so VPDPBUSD multiplies it by the signed
//    activation directly. No sign trick, no blend/shuffle reordering.
//  * The offset is removed once per block and row: offset * sum(activation
//    block), where the activation sums are computed once per call and shared
//    by every row.
//  * The 8-byte interleave puts 8 bytes of each of the 8 rows in a 64-byte
//    load, so the activation is a single 64-bit broadcast per load.
//
// Q4_0: ggml's repack stores q ^ 8, so the table maps n -> n ^ 8 (= q, offset 8).
// IQ4_NL: the table maps n -> kvalues[n] + 128 (offset 128).
//
// Lane layout: int32 lanes 2r and 2r+1 belong to row r of the group.
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

static const int8_t anvil_kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static void lut_q4_0(uint8_t t[16])   { for (int i = 0; i < 16; i++) t[i] = (uint8_t)(i ^ 8); }
static void lut_iq4_nl(uint8_t t[16]) { for (int i = 0; i < 16; i++) t[i] = (uint8_t)(anvil_kvalues_iq4nl[i] + 128); }

// ---------------------------------------------------------------- reference
static float h2f(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

static void gemv_b32_ref(int n, float * s, const void * vx, const void * vy, int nc, const uint8_t lut[16], int off) {
    const int nb = n / 32;
    const anvil_block_4x8 * X = vx;
    const anvil_block_q8_0 * Y = vy;
    for (int g = 0; g < nc / 8; g++) {
        float acc[8] = {0};
        for (int b = 0; b < nb; b++) {
            const anvil_block_4x8 * x = X + (size_t)g * nb + b;
            const anvil_block_q8_0 * y = Y + b;
            for (int r = 0; r < 8; r++) {
                int32_t dot = 0;
                for (int j = 0; j < 16; j++) {
                    // row r's byte j sits in 8-byte chunk (j/8)*8 + r
                    uint8_t byte = x->qs[((j / 8) * 8 + r) * 8 + (j % 8)];
                    dot += ((int)lut[byte & 15] - off) * y->qs[j];
                    dot += ((int)lut[byte >> 4] - off) * y->qs[j + 16];
                }
                acc[r] += h2f(x->d[r]) * h2f(y->d) * (float)dot;
            }
        }
        for (int r = 0; r < 8; r++) s[g * 8 + r] = acc[r];
    }
}

void anvil_gemv_q4_0_8x8_q8_0_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr; uint8_t t[16]; lut_q4_0(t); gemv_b32_ref(n, s, vx, vy, nc, t, 8);
}
void anvil_gemv_iq4_nl_8x8_q8_0_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr; uint8_t t[16]; lut_iq4_nl(t); gemv_b32_ref(n, s, vx, vy, nc, t, 128);
}

// ---------------------------------------------------------------- AVX-512
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

static inline float f16c(anvil_half h) { return _cvtsh_ss(h); }
#define ANVIL_MAX_NB 1024  // n up to 32768

static inline void gemv_b32_avx512(int n, float * s, const void * vx, const void * vy, int nc, const uint8_t lut16[16], int off) {
    const int nb = n / 32;
    const anvil_block_4x8 * X = vx;
    const anvil_block_q8_0 * Y = vy;

    // Per-block activation offsets (off * sum(a)) and scales, shared by every row group.
    int32_t offs[ANVIL_MAX_NB];
    float   da[ANVIL_MAX_NB];
    const __m256i ones = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; b++) {
        const __m256i a = _mm256_loadu_si256((const __m256i *)Y[b].qs);
        const __m256i t = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, a);
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
        offs[b] = off * _mm_cvtsi128_si32(h);
        da[b] = f16c(Y[b].d);
    }

    __m128i l128; memcpy(&l128, lut16, 16);
    const __m512i lut = _mm512_broadcast_i32x4(l128);
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __mmask16 even = 0x5555;
    const __m512i dup = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i pick = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 14, 12, 10, 8, 6, 4, 2, 0);

#define ANVIL_B32_BLOCK(x, y, b, facc) do {                                                          \
        const __m512i raw0 = _mm512_loadu_si512((x)->qs);                                            \
        const __m512i raw1 = _mm512_loadu_si512((x)->qs + 64);                                       \
        int64_t a0, a1, a2, a3;                                                                      \
        memcpy(&a0, (y)->qs, 8); memcpy(&a1, (y)->qs + 8, 8);                                        \
        memcpy(&a2, (y)->qs + 16, 8); memcpy(&a3, (y)->qs + 24, 8);                                  \
        __m512i i0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),                                     \
                         _mm512_shuffle_epi8(lut, _mm512_and_si512(raw0, m4)), _mm512_set1_epi64(a0)); \
        __m512i i1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),                                     \
                         _mm512_shuffle_epi8(lut, _mm512_and_si512(raw1, m4)), _mm512_set1_epi64(a1)); \
        i0 = _mm512_dpbusd_epi32(i0, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4)), _mm512_set1_epi64(a2)); \
        i1 = _mm512_dpbusd_epi32(i1, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4)), _mm512_set1_epi64(a3)); \
        __m512i isum = _mm512_add_epi32(i0, i1);                                                     \
        isum = _mm512_mask_sub_epi32(isum, even, isum, _mm512_set1_epi32(offs[b]));                  \
        const __m512 dv = _mm512_permutexvar_ps(dup, _mm512_castps256_ps512(                         \
                         _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x)->d))));                \
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dv, _mm512_set1_ps(da[b])), facc); \
    } while (0)

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_4x8 * xg = X + (size_t)g * nb;
        __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            ANVIL_B32_BLOCK(xg + b, Y + b, b, f0);
            ANVIL_B32_BLOCK(xg + b + 1, Y + b + 1, b + 1, f1);
        }
        if (b < nb) ANVIL_B32_BLOCK(xg + b, Y + b, b, f0);
        const __m512 f = _mm512_add_ps(f0, f1);
        const __m512 t = _mm512_add_ps(f, _mm512_permute_ps(f, 0xB1)); // lane 2r += lane 2r+1
        _mm256_storeu_ps(s + g * 8, _mm512_castps512_ps256(_mm512_permutexvar_ps(pick, t)));
    }
#undef ANVIL_B32_BLOCK
}

void anvil_gemv_q4_0_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_q4_0_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc); return; }
    uint8_t t[16]; lut_q4_0(t); gemv_b32_avx512(n, s, vx, vy, nc, t, 8);
}
void anvil_gemv_iq4_nl_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_iq4_nl_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc); return; }
    uint8_t t[16]; lut_iq4_nl(t); gemv_b32_avx512(n, s, vx, vy, nc, t, 128);
}

#else
void anvil_gemv_q4_0_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_0_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc);
}
void anvil_gemv_iq4_nl_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_iq4_nl_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc);
}
#endif
