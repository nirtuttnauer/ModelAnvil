// AVX-512 VNNI single-row dot products for formats ggml does not repack on x86:
// Q8_0 x Q8_0, Q5_0 x Q8_0 and Q5_K x Q8_K. Same signatures as ggml_vec_dot_*.
//
// Ideas shared by all three:
//  * Weights become unsigned bytes (Q8_0: w ^ 0x80 = w + 128; Q5: the 5-bit code
//    0..31 as stored), so VPDPBUSD multiplies them by the signed activation
//    with no sign trick. The offset (128 or 16) is removed with one extra
//    VPDPBUSD of the activation against ones, per 64 bytes.
//  * Two 32-element blocks (or one 64-element chunk) per 512-bit register.
//  * Q5 high bits come straight from qh as an AVX-512 byte mask (one masked OR).
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

static float h2f(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

// ---------------------------------------------------------------- references
void anvil_vec_dot_q8_0_q8_0_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    (void)bs; (void)bx; (void)by; (void)nrc;
    const anvil_block_q8_0 * x = vx, * y = vy;
    float sum = 0;
    for (int b = 0; b < n / 32; b++) {
        int d = 0;
        for (int j = 0; j < 32; j++) d += x[b].qs[j] * y[b].qs[j];
        sum += h2f(x[b].d) * h2f(y[b].d) * (float)d;
    }
    *s = sum;
}

void anvil_vec_dot_q5_0_q8_0_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    (void)bs; (void)bx; (void)by; (void)nrc;
    const anvil_block_q5_0 * x = vx;
    const anvil_block_q8_0 * y = vy;
    float sum = 0;
    for (int b = 0; b < n / 32; b++) {
        uint32_t qh; memcpy(&qh, x[b].qh, 4);
        int d = 0;
        for (int j = 0; j < 16; j++) {
            int lo = (x[b].qs[j] & 15) | (((qh >> j) & 1) << 4);
            int hi = (x[b].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            d += (lo - 16) * y[b].qs[j] + (hi - 16) * y[b].qs[j + 16];
        }
        sum += h2f(x[b].d) * h2f(y[b].d) * (float)d;
    }
    *s = sum;
}

static void q5k_scales(const uint8_t * q, uint8_t sc[8], uint8_t mn[8]) {
    for (int j = 0; j < 8; j++) {
        if (j < 4) { sc[j] = q[j] & 63; mn[j] = q[j + 4] & 63; }
        else {
            sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
}

void anvil_vec_dot_q5_K_q8_K_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    (void)bs; (void)bx; (void)by; (void)nrc;
    const anvil_block_q5_K * x = vx;
    const anvil_block_q8_K * y = vy;
    float sum = 0;
    for (int b = 0; b < n / ANVIL_QK_K; b++) {
        uint8_t sc[8], mn[8];
        q5k_scales(x[b].scales, sc, mn);
        int32_t isum = 0, imin = 0;
        for (int sub = 0; sub < 8; sub++) {
            const int j = sub / 2, hi = sub & 1;
            int32_t d = 0;
            for (int l = 0; l < 32; l++) {
                const uint8_t byte = x[b].qs[32 * j + l];
                int q = (hi ? byte >> 4 : byte & 15) | (((x[b].qh[l] >> sub) & 1) << 4);
                d += q * y[b].qs[32 * sub + l];
            }
            isum += d * sc[sub];
            imin += (y[b].bsums[2 * sub] + y[b].bsums[2 * sub + 1]) * mn[sub];
        }
        sum += y[b].d * (h2f(x[b].d) * (float)isum - h2f(x[b].dmin) * (float)imin);
    }
    *s = sum;
}

// ---------------------------------------------------------------- AVX-512
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

static inline float f16c(anvil_half h) { return _cvtsh_ss(h); }
static inline __m512i load2x256(const void * a, const void * b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a)), _mm256_loadu_si256((const __m256i *)b), 1);
}
static inline __m512 scale2(float a, float b) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a)), _mm256_set1_ps(b), 1);
}
static inline float hsum512(__m512 v) { return _mm512_reduce_add_ps(v); }

void anvil_vec_dot_q8_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    const anvil_block_q8_0 * x = vx, * y = vy;
    const int nb = n / 32;
    if (nb & 1) { anvil_vec_dot_q8_0_q8_0_ref(n, s, bs, vx, bx, vy, by, nrc); return; }
    const __m512i flip = _mm512_set1_epi8((char)0x80);
    const __m512i ones = _mm512_set1_epi8(1);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int b = 0;
#define Q8_PAIR(b, acc) do {                                                                       \
        const __m512i w = _mm512_xor_si512(load2x256(x[b].qs, x[(b) + 1].qs), flip);               \
        const __m512i a = load2x256(y[b].qs, y[(b) + 1].qs);                                       \
        const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);                     \
        const __m512i sa  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, a);                  \
        const __m512i d = _mm512_sub_epi32(dot, _mm512_slli_epi32(sa, 7));                         \
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d),                                               \
              scale2(f16c(x[b].d) * f16c(y[b].d), f16c(x[(b) + 1].d) * f16c(y[(b) + 1].d)), acc);      \
    } while (0)
    for (; b + 3 < nb; b += 4) { Q8_PAIR(b, acc0); Q8_PAIR(b + 2, acc1); }
    for (; b < nb; b += 2) Q8_PAIR(b, acc0);
#undef Q8_PAIR
    *s = hsum512(_mm512_add_ps(acc0, acc1));
}

void anvil_vec_dot_q5_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    const anvil_block_q5_0 * x = vx;
    const anvil_block_q8_0 * y = vy;
    const int nb = n / 32;
    if (nb & 1) { anvil_vec_dot_q5_0_q8_0_ref(n, s, bs, vx, bx, vy, by, nrc); return; }
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i bit4 = _mm512_set1_epi8(0x10);
    const __m512i ones = _mm512_set1_epi8(1);
    // 128-bit lanes [lo, hi, lo, hi]: shift odd lanes right by 4.
    const __m512i shifts = _mm512_set_epi64(4, 4, 0, 0, 4, 4, 0, 0);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int b = 0;
#define Q5_PAIR(b, acc) do {                                                                        \
        const __m128i q0 = _mm_loadu_si128((const __m128i *)x[b].qs);                                \
        const __m128i q1 = _mm_loadu_si128((const __m128i *)x[(b) + 1].qs);                          \
        __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(q0, q0)), _mm256_set_m128i(q1, q1), 1); \
        v = _mm512_and_si512(_mm512_srlv_epi64(v, shifts), m4);                                      \
        uint32_t h0, h1; memcpy(&h0, x[b].qh, 4); memcpy(&h1, x[(b) + 1].qh, 4);                     \
        v = _mm512_mask_add_epi8(v, ((uint64_t)h1 << 32) | h0, v, bit4); \
        const __m512i a = load2x256(y[b].qs, y[(b) + 1].qs);                                        \
        const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, a);                      \
        const __m512i sa  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, a);                   \
        const __m512i d = _mm512_sub_epi32(dot, _mm512_slli_epi32(sa, 4));                          \
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d),                                                \
              scale2(f16c(x[b].d) * f16c(y[b].d), f16c(x[(b) + 1].d) * f16c(y[(b) + 1].d)), acc);       \
    } while (0)
    for (; b + 3 < nb; b += 4) { Q5_PAIR(b, acc0); Q5_PAIR(b + 2, acc1); }
    for (; b < nb; b += 2) Q5_PAIR(b, acc0);
#undef Q5_PAIR
    *s = hsum512(_mm512_add_ps(acc0, acc1));
}

void anvil_vec_dot_q5_K_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    (void)bs; (void)bx; (void)by; (void)nrc;
    const anvil_block_q5_K * x = vx;
    const anvil_block_q8_K * y = vy;
    const int nb = n / ANVIL_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i bit4 = _mm512_set1_epi8(0x10);
    // packs_epi32(D_j, D_j+1) puts, in 128-bit lane k, 4 words of D_j (sub-block 2j + k/2)
    // then 4 words of D_j+1 (sub-block 2j+2 + k/2). Word index into the 8 scales:
    uint16_t ia[32], ib[32];
    for (int k = 0; k < 4; k++) for (int w = 0; w < 8; w++) {
        int sub = (w < 4 ? 0 : 2) + k / 2;
        ia[k * 8 + w] = (uint16_t)sub; ib[k * 8 + w] = (uint16_t)(sub + 4);
    }
    __m512i idx_a, idx_b; memcpy(&idx_a, ia, 64); memcpy(&idx_b, ib, 64);
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;

    __m256 acc = _mm256_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const anvil_block_q5_K * xb = x + b;
        const anvil_block_q8_K * yb = y + b;
        // 6-bit scales and mins -> 8 bytes each (ggml's get_scale_min_k4, vectorised).
        uint32_t u[4]; memcpy(u, xb->scales, 12);
        u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = u[1] & kmask1;
        u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
        u[2] = uaux;
        u[0] &= kmask1;
        // u[0..1] = scales, u[2..3] = mins
        const __m128i mins_scales = _mm_set_epi32((int)u[3], (int)u[2], (int)u[1], (int)u[0]);
        const __m512i sc16 = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(mins_scales)); // words 0..7 scales, 8..15 mins
        const __m512i sa = _mm512_permutexvar_epi16(idx_a, sc16);
        const __m512i sb = _mm512_permutexvar_epi16(idx_b, sc16);

        // mins: sum_sub mn[sub] * (bsums[2sub] + bsums[2sub+1])
        const __m256i bsums = _mm256_loadu_si256((const __m256i *)yb->bsums);
        const __m256i mins = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(mins_scales, mins_scales)); // m0 m0 m1 m1 ...
        const __m256i pm = _mm256_madd_epi16(bsums, mins);

        const __m256i qh = _mm256_loadu_si256((const __m256i *)xb->qh);
        __m512i D[4];
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(xb->qs + 32 * j));
            __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, m4)),
                                           _mm256_and_si256(_mm256_srli_epi16(q, 4), m4), 1);
            const uint64_t hm = (uint64_t)_mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1 << (2 * j))))
                              | ((uint64_t)_mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1 << (2 * j + 1)))) << 32);
            v = _mm512_mask_add_epi8(v, hm, v, bit4);
            D[j] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, _mm512_loadu_si512(yb->qs + 64 * j));
        }
        // |D lane| <= 4 * 31 * 128 < 32768: packs without saturation.
        __m512i isum = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_packs_epi32(D[0], D[1]), sa);
        isum = _mm512_dpwssd_epi32(isum, _mm512_packs_epi32(D[2], D[3]), sb);
        const __m256i is = _mm256_add_epi32(_mm512_castsi512_si256(isum), _mm512_extracti64x4_epi64(isum, 1));
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is), _mm256_set1_ps(f16c(xb->d) * yb->d), acc);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(f16c(xb->dmin) * yb->d), accm);
    }
    const __m256 r = _mm256_sub_ps(acc, accm);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps(r, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    *s = _mm_cvtss_f32(h);
}

#else
void anvil_vec_dot_q8_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    anvil_vec_dot_q8_0_q8_0_ref(n, s, bs, vx, bx, vy, by, nrc);
}
void anvil_vec_dot_q5_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    anvil_vec_dot_q5_0_q8_0_ref(n, s, bs, vx, bx, vy, by, nrc);
}
void anvil_vec_dot_q5_K_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    anvil_vec_dot_q5_K_q8_K_ref(n, s, bs, vx, bx, vy, by, nrc);
}
#endif
