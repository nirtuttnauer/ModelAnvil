// AVX-512BW/VBMI dot product for ggml's Q6_K x Q8_K (one row).
// ggml's x86 path is AVX2 (32 bytes at a time). Here each step handles 64
// quants: the 2 high bits for both halves come from one broadcast of qh plus a
// per-half variable shift (VPSLLVW/VPSRLVW), so the 6-bit values come out in
// element order and line up with contiguous Q8_K loads. Scales are expanded
// with one VPERMW per 64 quants.
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

static inline float anvil_h2f(anvil_half h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

void anvil_vec_dot_q6_K_q8_K_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    (void)bs; (void)bx; (void)by; (void)nrc;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q6_K * x = vx;
    const anvil_block_q8_K * y = vy;

    const __m512i m15 = _mm512_set1_epi8(15);
    // lower 32 bytes / upper 32 bytes masks and shift counts
    const __m512i hmask_a = _mm512_inserti64x4(_mm512_set1_epi8(3),  _mm256_set1_epi8(12), 1);
    const __m512i hmask_b = _mm512_inserti64x4(_mm512_set1_epi8(48), _mm256_set1_epi8((char)192), 1);
    const __m512i shl_a   = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(2), 1);
    const __m512i shr_b   = _mm512_inserti64x4(_mm512_set1_epi16(0), _mm256_set1_epi16(2), 1);
    // word w of 64-quant chunk k uses scale 4k + w/8
    static const uint16_t sidx_tab[4][32] __attribute__((aligned(64))) = {
        {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3},
        {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5, 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7},
        {8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9, 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
        {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13, 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
    };
    __m512i sidx[4];
    for (int k = 0; k < 4; k++) sidx[k] = _mm512_load_si512(sidx_tab[k]);

    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * anvil_h2f(x[i].d);
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[i].scales));
        const __m512i sc = _mm512_castsi256_si512(sc16);
        // -32 offset: 32 * sum(scale * bsum)
        const __m256i bsub = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[i].bsums), sc16), 5);

        __m512i sumi = _mm512_castsi256_si512(_mm256_sub_epi32(_mm256_setzero_si256(), bsub));
        sumi = _mm512_inserti64x4(sumi, _mm256_setzero_si256(), 1);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t * q8 = y[i].qs;
        for (int j = 0; j < 2; j++) {
            const __m512i l = _mm512_loadu_si512(ql + 64 * j);
            const __m512i h = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(qh + 32 * j)));
            const __m512i qa = _mm512_or_si512(_mm512_and_si512(l, m15), _mm512_sllv_epi16(_mm512_and_si512(h, hmask_a), shl_a));
            const __m512i qb = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(l, 4), m15), _mm512_srlv_epi16(_mm512_and_si512(h, hmask_b), shr_b));
            const __m512i ya = _mm512_loadu_si512(q8 + 128 * j);
            const __m512i yb = _mm512_loadu_si512(q8 + 128 * j + 64);
            const __m512i pa = _mm512_madd_epi16(_mm512_maddubs_epi16(qa, ya), _mm512_permutexvar_epi16(sidx[2 * j], sc));
            const __m512i pb = _mm512_madd_epi16(_mm512_maddubs_epi16(qb, yb), _mm512_permutexvar_epi16(sidx[2 * j + 1], sc));
            sumi = _mm512_add_epi32(sumi, _mm512_add_epi32(pa, pb));
        }
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), acc);
    }
    *s = _mm512_reduce_add_ps(acc);
}
#endif
