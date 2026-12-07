// AVX-VNNI (256-bit VEX) versions of the anvil 4-bit, Q8_0 and Q5_0 kernels, for
// Intel Core 12th gen and newer laptops and desktops, which have VPDPBUSD at 256
// bits but no AVX-512. Same layouts and the same unsigned-code trick as the
// AVX-512 files; each 64-byte register there is two 32-byte registers here
// (rows 0-3 and rows 4-7 of the group).
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

#if defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__)

#define ANVIL_MAX_NB 1024

typedef struct { anvil_half d; int8_t qs[32]; } q8_0_t;
typedef struct { anvil_half d[4]; int8_t qs[128]; } q8_0x4_t;

static const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline int32_t hsum_epi32(__m256i t) {
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
    return _mm_cvtsi128_si32(h);
}

// Expand 32 mask bits to 32 bytes of 0x10 (bit set) or 0.
static inline __m256i bits_to_0x10(uint32_t m) {
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)m), shuf);
    v = _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
    return _mm256_and_si256(v, _mm256_set1_epi8(0x10));
}

// Unsigned codes for one block: V[2*l + h] = elements 8l..8l+7 of rows 4h..4h+3.
enum { F_Q4 = 0, F_Q8 = 8, F_Q5 = 5 };
static inline __attribute__((always_inline)) void decode(int fmt, const void * blk, __m256i lut, __m256i V[8]) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    if (fmt == F_Q8) {
        const anvil_block_q8_0x8 * x = blk;
        for (int i = 0; i < 8; i++) V[i] = _mm256_loadu_si256((const __m256i *)(x->qs + 32 * i));
        return;
    }
    const uint8_t * qs = fmt == F_Q4 ? ((const anvil_block_4x8 *)blk)->qs : ((const anvil_block_q5_0x8 *)blk)->qs;
    for (int h = 0; h < 2; h++) {
        const __m256i r0 = _mm256_loadu_si256((const __m256i *)(qs + 32 * h));       // bytes 0-7
        const __m256i r1 = _mm256_loadu_si256((const __m256i *)(qs + 64 + 32 * h));  // bytes 8-15
        V[0 + h] = _mm256_and_si256(r0, m4);                              // elements 0-7
        V[2 + h] = _mm256_and_si256(r1, m4);                              // 8-15
        V[4 + h] = _mm256_and_si256(_mm256_srli_epi16(r0, 4), m4);        // 16-23
        V[6 + h] = _mm256_and_si256(_mm256_srli_epi16(r1, 4), m4);        // 24-31
    }
    if (fmt == F_Q4) {
        for (int i = 0; i < 8; i++) V[i] = _mm256_shuffle_epi8(lut, V[i]);
    } else {
        const anvil_block_q5_0x8 * x = blk;
        uint32_t h[8]; memcpy(h, x->qh, 32);  // h[2c + half]: element group c, rows 4*half..
        for (int c = 0; c < 4; c++)
            for (int hh = 0; hh < 2; hh++) V[2 * c + hh] = _mm256_or_si256(V[2 * c + hh], bits_to_0x10(h[2 * c + hh]));
    }
}

static inline __m256 fold_rows(__m256 f0, __m256 f1) {
    // f0: lanes 2r,2r+1 = row r (0-3); f1: rows 4-7. Return the 8 row sums.
    const __m256 t0 = _mm256_add_ps(f0, _mm256_permute_ps(f0, 0xB1));
    const __m256 t1 = _mm256_add_ps(f1, _mm256_permute_ps(f1, 0xB1));
    return _mm256_shuffle_ps(t0, t1, 0x88);  // rows 0 1 4 5 | 2 3 6 7; the caller's "order" permute fixes it
}

static inline __attribute__((always_inline)) void gemv_avxvnni(int fmt, int n, float * s, const void * vx, const void * vy, int nc, const uint8_t lut16[16], int off) {
    const int nb = n / 32;
    const size_t bsz = fmt == F_Q8 ? sizeof(anvil_block_q8_0x8) : fmt == F_Q5 ? sizeof(anvil_block_q5_0x8) : sizeof(anvil_block_4x8);
    const q8_0_t * Y = vy;
    int32_t offs[ANVIL_MAX_NB]; float da[ANVIL_MAX_NB];
    const __m256i ones = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; b++) {
        offs[b] = off * hsum_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, _mm256_loadu_si256((const __m256i *)Y[b].qs)));
        da[b] = _cvtsh_ss(Y[b].d);
    }
    __m128i l128; memcpy(&l128, lut16, 16);
    const __m256i lut = _mm256_broadcastsi128_si256(l128);
    const __m256i dlo = _mm256_set_epi32(3, 3, 2, 2, 1, 1, 0, 0), dhi = _mm256_set_epi32(7, 7, 6, 6, 5, 5, 4, 4);
    const __m256i order = _mm256_set_epi32(7, 6, 3, 2, 5, 4, 1, 0);
    for (int g = 0; g < nc / 8; g++) {
        const char * xg = (const char *)vx + (size_t)g * nb * bsz;
        __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const void * x = xg + (size_t)b * bsz;
            __m256i V[8]; decode(fmt, x, lut, V);
            int64_t a[4]; memcpy(a, Y[b].qs, 32);
            __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
            for (int l = 0; l < 4; l++) {
                const __m256i av = _mm256_set1_epi64x(a[l]);
                i0 = _mm256_dpbusd_avx_epi32(i0, V[2 * l], av);
                i1 = _mm256_dpbusd_avx_epi32(i1, V[2 * l + 1], av);
            }
            const __m256i ov = _mm256_blend_epi32(_mm256_setzero_si256(), _mm256_set1_epi32(offs[b]), 0x55);
            i0 = _mm256_sub_epi32(i0, ov); i1 = _mm256_sub_epi32(i1, ov);
            const __m256 dv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x)), _mm256_set1_ps(da[b]));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_permutevar8x32_ps(dv, dlo), f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_permutevar8x32_ps(dv, dhi), f1);
        }
        _mm256_storeu_ps(s + g * 8, _mm256_permutevar8x32_ps(fold_rows(f0, f1), order));
    }
}

// nr activation rows (nr % 4 == 0) in block_q8_0x4, 8-byte interleave.
static inline __attribute__((always_inline)) void gemm_avxvnni(int fmt, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, int off) {
    const int nb = n / 32;
    const size_t bsz = fmt == F_Q8 ? sizeof(anvil_block_q8_0x8) : sizeof(anvil_block_q5_0x8);
    const __m256i dlo = _mm256_set_epi32(3, 3, 2, 2, 1, 1, 0, 0), dhi = _mm256_set_epi32(7, 7, 6, 6, 5, 5, 4, 4);
    const __m256i order = _mm256_set_epi32(7, 6, 3, 2, 5, 4, 1, 0);
    const __m256i ones = _mm256_set1_epi8(1);
    static __thread int32_t offs[ANVIL_MAX_NB][4];
    static __thread float da[ANVIL_MAX_NB][4];
    for (int yg = 0; yg < nr / 4; yg++) {
        const q8_0x4_t * A = (const q8_0x4_t *)vy + (size_t)yg * nb;
        for (int b = 0; b < nb; b++) {
            int32_t l[8], acc[4] = {0, 0, 0, 0};
            for (int q = 0; q < 4; q++) {
                // 32 bytes = chunks 4q..4q+3: dword lanes 2i, 2i+1 = activation row i
                _mm256_storeu_si256((__m256i *)l, _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, _mm256_loadu_si256((const __m256i *)(A[b].qs + 32 * q))));
                for (int j = 0; j < 4; j++) acc[j] += l[2 * j] + l[2 * j + 1];
            }
            for (int j = 0; j < 4; j++) { offs[b][j] = off * acc[j]; da[b][j] = _cvtsh_ss(A[b].d[j]); }
        }
        for (int g = 0; g < nc / 8; g++) {
            const char * xg = (const char *)vx + (size_t)g * nb * bsz;
            __m256 f0[4], f1[4];
            for (int j = 0; j < 4; j++) { f0[j] = _mm256_setzero_ps(); f1[j] = _mm256_setzero_ps(); }
            for (int b = 0; b < nb; b++) {
                const void * x = xg + (size_t)b * bsz;
                __m256i V[8]; decode(fmt, x, _mm256_setzero_si256(), V);
                const __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x));
                const __m256 dv0 = _mm256_permutevar8x32_ps(dv, dlo), dv1 = _mm256_permutevar8x32_ps(dv, dhi);
                const int64_t * aq = (const int64_t *)A[b].qs;
                for (int j = 0; j < 4; j++) {
                    __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                    for (int l = 0; l < 4; l++) {
                        const __m256i av = _mm256_set1_epi64x(aq[l * 4 + j]);
                        i0 = _mm256_dpbusd_avx_epi32(i0, V[2 * l], av);
                        i1 = _mm256_dpbusd_avx_epi32(i1, V[2 * l + 1], av);
                    }
                    const __m256i ov = _mm256_blend_epi32(_mm256_setzero_si256(), _mm256_set1_epi32(offs[b][j]), 0x55);
                    const __m256 ad = _mm256_set1_ps(da[b][j]);
                    f0[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, ov)), _mm256_mul_ps(dv0, ad), f0[j]);
                    f1[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, ov)), _mm256_mul_ps(dv1, ad), f1[j]);
                }
            }
            for (int j = 0; j < 4; j++)
                _mm256_storeu_ps(s + (size_t)(yg * 4 + j) * bs + g * 8, _mm256_permutevar8x32_ps(fold_rows(f0[j], f1[j]), order));
        }
    }
}

void anvil_gemv_q4_0_8x8_q8_0_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_q4_0_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc); return; }
    uint8_t t[16]; for (int i = 0; i < 16; i++) t[i] = (uint8_t)(i ^ 8);
    gemv_avxvnni(F_Q4, n, s, vx, vy, nc, t, 8);
}
void anvil_gemv_iq4_nl_8x8_q8_0_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (n / 32 > ANVIL_MAX_NB) { anvil_gemv_iq4_nl_8x8_q8_0_ref(n, s, bs, vx, vy, nr, nc); return; }
    uint8_t t[16]; for (int i = 0; i < 16; i++) t[i] = (uint8_t)(kvalues_iq4nl[i] + 128);
    gemv_avxvnni(F_Q4, n, s, vx, vy, nc, t, 128);
}
static const uint8_t no_lut[16] = {0};
void anvil_gemv_q8_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { (void)bs; (void)nr; gemv_avxvnni(F_Q8, n, s, vx, vy, nc, no_lut, 128); }
void anvil_gemv_q5_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { (void)bs; (void)nr; gemv_avxvnni(F_Q5, n, s, vx, vy, nc, no_lut, 16); }
void anvil_gemm_q8_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { gemm_avxvnni(F_Q8, n, s, bs, vx, vy, nr, nc, 128); }
void anvil_gemm_q5_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { gemm_avxvnni(F_Q5, n, s, bs, vx, vy, nr, nc, 16); }
#endif
