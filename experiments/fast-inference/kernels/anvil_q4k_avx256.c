// 256-bit GEMV for ggml's interleaved Q4_K (block_q4_Kx8) x Q8_K.
//
// One source, three instruction sets (picked at compile time):
//  * AVX-512 VL + VNNI on ymm registers: Zen 4 executes 512-bit ops as two 256-bit
//    halves, so a ymm kernel can match the zmm one there while avoiding zmm costs.
//  * AVX-VNNI (Intel Core 12th gen and later laptops, no AVX-512).
//  * Plain AVX2 (VPMADDUBSW + VPMADDWD instead of VPDPBUSD), for everything else.
//
// Layout: a 32-byte load holds 8 bytes of each of 4 columns, so each column owns two
// int32 lanes. Per sub-block pair, low/high nibble partial sums are folded with one
// VPHADDD into [lo c, lo c+1, hi c, hi c+1] per 128-bit lane and scaled with VPMULLD.
// Float accumulators keep that duplicated layout; folding happens once per 8 columns.
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define ANVIL_DP(acc, u8, s8) _mm256_dpbusd_epi32((acc), (u8), (s8))
#define ANVIL_256_ISA "avx512vl-vnni"
#elif defined(__AVXVNNI__)
#define ANVIL_DP(acc, u8, s8) _mm256_dpbusd_avx_epi32((acc), (u8), (s8))
#define ANVIL_256_ISA "avx-vnni"
#else
static inline __m256i anvil_dp_avx2(__m256i acc, __m256i u8, __m256i s8) {
    // |u*s + u*s| <= 2*15*128: no VPMADDUBSW saturation for 4-bit weights
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1)));
}
#define ANVIL_DP(acc, u8, s8) anvil_dp_avx2((acc), (u8), (s8))
#define ANVIL_256_ISA "avx2"
#endif

const char * anvil_q4k_avx256_isa(void) { return ANVIL_256_ISA; }

static inline void decode_chunk(const uint8_t * p, uint64_t * sc, uint64_t * mn) {
    uint32_t sm[3];
    memcpy(sm, p, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    *sc = (uint64_t)(sm[0] & k1) | ((uint64_t)((sm[2] & k2) | (((sm[0] >> 6) & k3) << 4)) << 32);
    *mn = (uint64_t)(sm[1] & k1) | ((uint64_t)(((sm[2] >> 4) & k2) | (((sm[1] >> 6) & k3) << 4)) << 32);
}

void anvil_gemv_q4_K_8x8_q8_K_avx256(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    // bytes of [lo0..lo7 hi0..hi7] -> [lo c, lo c+1, hi c, hi c+1, lo c+2, lo c+3, hi c+2, hi c+3]
    const __m128i sel0 = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sel1 = _mm_setr_epi8(4, 5, 12, 13, 6, 7, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i dsel0 = _mm256_setr_epi32(0, 1, 0, 1, 2, 3, 2, 3);
    const __m256i dsel1 = _mm256_setr_epi32(4, 5, 4, 5, 6, 7, 6, 7);

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), accm = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const anvil_block_q8_K * y = Y + b;
            __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256(), im = _mm256_setzero_si256();
            const __m128i bs8 = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)y->bsums), _mm_loadu_si128((const __m128i *)(y->bsums + 8)));
            int16_t bsv[8];
            _mm_storeu_si128((__m128i *)bsv, bs8);
            for (int sb = 0; sb < 4; sb++) {
                uint64_t sclo, mnlo, schi, mnhi;
                decode_chunk(x->scales + sb * 24, &sclo, &mnlo);
                decode_chunk(x->scales + sb * 24 + 12, &schi, &mnhi);
                // mins: interleave (mlo_c, mhi_c) words, VPMADDWD with (bsum lo, bsum hi)
                const __m128i ml = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mnlo));
                const __m128i mh = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mnhi));
                const __m256i mi = _mm256_set_m128i(_mm_unpackhi_epi16(ml, mh), _mm_unpacklo_epi16(ml, mh));
                const int32_t bp = (int32_t)((uint32_t)(uint16_t)bsv[2 * sb] | ((uint32_t)(uint16_t)bsv[2 * sb + 1] << 16));
                im = _mm256_add_epi32(im, _mm256_madd_epi16(mi, _mm256_set1_epi32(bp)));

                const uint8_t * q = x->qs + sb * 256;
                const int8_t * a = y->qs + sb * 64;
                __m256i lo0 = _mm256_setzero_si256(), lo1 = _mm256_setzero_si256();
                __m256i hi0 = _mm256_setzero_si256(), hi1 = _mm256_setzero_si256();
                for (int gg = 0; gg < 4; gg++) {
                    int64_t al, ah;
                    memcpy(&al, a + gg * 8, 8);
                    memcpy(&ah, a + 32 + gg * 8, 8);
                    const __m256i vl = _mm256_set1_epi64x(al), vh = _mm256_set1_epi64x(ah);
                    const __m256i w0 = _mm256_loadu_si256((const __m256i *)(q + gg * 64));
                    const __m256i w1 = _mm256_loadu_si256((const __m256i *)(q + gg * 64 + 32));
                    lo0 = ANVIL_DP(lo0, _mm256_and_si256(w0, m4), vl);
                    lo1 = ANVIL_DP(lo1, _mm256_and_si256(w1, m4), vl);
                    hi0 = ANVIL_DP(hi0, _mm256_and_si256(_mm256_srli_epi16(w0, 4), m4), vh);
                    hi1 = ANVIL_DP(hi1, _mm256_and_si256(_mm256_srli_epi16(w1, 4), m4), vh);
                }
                const __m128i scb = _mm_set_epi64x((long long)schi, (long long)sclo);
                const __m256i s0 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scb, sel0));
                const __m256i s1 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scb, sel1));
                is0 = _mm256_add_epi32(is0, _mm256_mullo_epi32(_mm256_hadd_epi32(lo0, hi0), s0));
                is1 = _mm256_add_epi32(is1, _mm256_mullo_epi32(_mm256_hadd_epi32(lo1, hi1), s1));
            }
            const __m256 yd = _mm256_set1_ps(y->d);
            const __m256 dn = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->d)), yd);
            const __m256 mn = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->dmin)), yd);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_permutevar8x32_ps(dn, dsel0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_permutevar8x32_ps(dn, dsel1), acc1);
            accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(im), mn, accm);
        }
        // acc0 lanes: [c0 c1 c0 c1 | c2 c3 c2 c3] (lo/hi sub-block halves); fold and gather.
        const __m256 t0 = _mm256_add_ps(acc0, _mm256_permute_ps(acc0, 0x4E));
        const __m256 t1 = _mm256_add_ps(acc1, _mm256_permute_ps(acc1, 0x4E));
        const __m256 p0 = _mm256_permutevar8x32_ps(t0, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
        const __m256 p1 = _mm256_permutevar8x32_ps(t1, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
        _mm256_storeu_ps(s + g * 8, _mm256_sub_ps(_mm256_blend_ps(p0, p1, 0xF0), accm));
    }
}

#else
const char * anvil_q4k_avx256_isa(void) { return "scalar"; }
void anvil_gemv_q4_K_8x8_q8_K_avx256(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x8_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
#endif
