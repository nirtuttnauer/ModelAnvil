// AVX-512 VNNI + VBMI GEMV for ggml's interleaved Q4_K (block_q4_Kx8) x Q8_K.
//
// Why it is faster than ggml's AVX2 path:
//  * Q4 nibbles are unsigned (0..15) and Q8_K is signed, which is exactly what
//    VPDPBUSD wants: no sign tricks, one instruction per 64 multiply-adds.
//  * The 8-byte interleave means a 64-byte load holds 8 bytes of each of the
//    8 rows, so the activation is a single 64-bit broadcast per load.
//  * Per-sub-block partial sums fit in int16, so both sub-blocks of a pair
//    are scaled and accumulated with one VPACKSSDW + one VPDPWSSD.
//  * All 6-bit scales/mins of a super-block are unpacked at once with VPERMB.
//
// Lane layout ("layout B"): int32 lane 4m+j belongs to column 2m + (j & 1).
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>
#include <stdlib.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)

// Byte-permutation tables, built once.
static __m512i idx_u, idx_v, idx_u2, idx_v2, idx_sc[4], idx_mn[2];
static int tables_ready = 0;

static void build_tables(void) {
    uint8_t u[64], v[64], u2[64], v2[64];
    for (int k = 0; k < 8; k++) {
        for (int c = 0; c < 8; c++) {
            int i = k * 8 + c;
            u[i]  = (uint8_t)(c < 4 ? 12 * k + c     : 12 * k + 8 + (c - 4));
            v[i]  = (uint8_t)(c < 4 ? 12 * k         : 12 * k + (c - 4));
            u2[i] = (uint8_t)(c < 4 ? 12 * k + 4 + c : 12 * k + 8 + (c - 4));
            v2[i] = (uint8_t)(c < 4 ? 12 * k         : 12 * k + 4 + (c - 4));
        }
    }
    memcpy(&idx_u, u, 64); memcpy(&idx_v, v, 64); memcpy(&idx_u2, u2, 64); memcpy(&idx_v2, v2, 64);
    // Scale words for sub-block pair sb: in 128-bit lane m, words
    // [s(2sb,2m) s(2sb,2m) s(2sb,2m+1) s(2sb,2m+1) s(2sb+1,2m) x2 s(2sb+1,2m+1) x2]
    // Byte index into S (= sub*8 + col) goes in the low byte; high byte is zeroed by mask.
    for (int sb = 0; sb < 4; sb++) {
        uint8_t t[64] = {0};
        for (int m = 0; m < 4; m++) {
            int cols[8] = {2*m, 2*m, 2*m+1, 2*m+1, 2*m, 2*m, 2*m+1, 2*m+1};
            for (int w = 0; w < 8; w++) {
                int sub = 2 * sb + (w >= 4);
                t[m * 16 + 2 * w] = (uint8_t)(sub * 8 + cols[w]);
            }
        }
        memcpy(&idx_sc[sb], t, 64);
    }
    // Min words: lane 4m+j holds (mn[sa][col], mn[sb][col]), col = 2m+(j&1),
    // (sa,sb) = j<2 ? (base,base+1) : (base+2,base+3), base = 0 or 4.
    for (int h = 0; h < 2; h++) {
        uint8_t t[64] = {0};
        for (int m = 0; m < 4; m++) {
            for (int j = 0; j < 4; j++) {
                int col = 2 * m + (j & 1), sa = 4 * h + (j < 2 ? 0 : 2);
                t[m * 16 + j * 4 + 0] = (uint8_t)(sa * 8 + col);
                t[m * 16 + j * 4 + 2] = (uint8_t)((sa + 1) * 8 + col);
            }
        }
        memcpy(&idx_mn[h], t, 64);
    }
    __atomic_store_n(&tables_ready, 1, __ATOMIC_RELEASE);
}

void anvil_gemv_q4_K_8x8_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    if (!__atomic_load_n(&tables_ready, __ATOMIC_ACQUIRE)) build_tables();
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m63 = _mm512_set1_epi8(63);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __mmask64 lo4 = 0x0F0F0F0F0F0F0F0FULL;  // byte c<4 within each 8-byte group
    const __mmask64 even = 0x5555555555555555ULL; // low byte of each word
    const __m512i dperm = _mm512_set_epi32(7, 6, 7, 6, 5, 4, 5, 4, 3, 2, 3, 2, 1, 0, 1, 0);
    const __m512i fold = _mm512_set_epi32(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        __m512 acc = _mm512_setzero_ps();
        __m512 accm = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const anvil_block_q8_K * y = Y + b;
#ifndef ANVIL_PF_DIST
#define ANVIL_PF_DIST 4
#endif
            // Software prefetch ANVIL_PF_DIST super-blocks ahead (19 cache lines each).
            const char * pf = (const char *)(x + ANVIL_PF_DIST);
            // --- unpack all 6-bit scales (S) and mins (M): byte sub*8+col ---
            const __m512i r0 = _mm512_loadu_si512(x->scales);                         // bytes 0..63
            const __m512i r1 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(x->scales + 64))); // 64..95
            const __m512i U  = _mm512_permutex2var_epi8(r0, idx_u,  r1);
            const __m512i V  = _mm512_permutex2var_epi8(r0, idx_v,  r1);
            const __m512i U2 = _mm512_permutex2var_epi8(r0, idx_u2, r1);
            const __m512i V2 = _mm512_permutex2var_epi8(r0, idx_v2, r1);
            const __m512i Shi = _mm512_or_si512(_mm512_and_si512(U, m4), _mm512_and_si512(_mm512_srli_epi16(V, 2), m30));
            const __m512i S = _mm512_mask_blend_epi8(lo4, Shi, _mm512_and_si512(U, m63));
            const __m512i Mhi = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(U2, 4), m4), _mm512_and_si512(_mm512_srli_epi16(V2, 2), m30));
            const __m512i M = _mm512_mask_blend_epi8(lo4, Mhi, _mm512_and_si512(U2, m63));

            // --- mins: sum over sub-blocks of mn * (bsum pair) ---
            const __m256i bsv = _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m128i bs8 = _mm256_cvtepi32_epi16(_mm256_madd_epi16(bsv, _mm256_set1_epi16(1))); // 8 x int16
            // lhs word pattern per 128-bit lane: [b0 b1 b0 b1 b2 b3 b2 b3] (h=0) and +4 (h=1)
            const __m128i pat0 = _mm_shuffle_epi32(bs8, 0x50); // dwords 0,0,1,1
            const __m128i pat1 = _mm_shuffle_epi32(bs8, 0xFA); // dwords 2,2,3,3
            __m512i imin = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_maskz_permutexvar_epi8(even, idx_mn[0], M), _mm512_broadcast_i32x4(pat0));
            imin = _mm512_dpwssd_epi32(imin, _mm512_maskz_permutexvar_epi8(even, idx_mn[1], M), _mm512_broadcast_i32x4(pat1));

            // --- main dot products ---
            __m512i isum = _mm512_setzero_si512();
            for (int sb = 0; sb < 4; sb++) {
                if (b + ANVIL_PF_DIST < nb) {
                    for (int l = 0; l < 5; l++) _mm_prefetch(pf + (sb * 5 + l) * 64, _MM_HINT_T0);
                }
                const uint8_t * q = x->qs + sb * 256;
                const int8_t * a = y->qs + sb * 64;
                __m512i alo = _mm512_setzero_si512(), ahi = _mm512_setzero_si512();
                __m512i alo2 = _mm512_setzero_si512(), ahi2 = _mm512_setzero_si512();
                for (int gg = 0; gg < 4; gg += 2) {
                    const __m512i raw0 = _mm512_loadu_si512(q + gg * 64);
                    const __m512i raw1 = _mm512_loadu_si512(q + gg * 64 + 64);
                    int64_t l0, h0, l1, h1;
                    memcpy(&l0, a + gg * 8, 8);      memcpy(&h0, a + 32 + gg * 8, 8);
                    memcpy(&l1, a + gg * 8 + 8, 8);  memcpy(&h1, a + 32 + gg * 8 + 8, 8);
                    alo  = _mm512_dpbusd_epi32(alo,  _mm512_and_si512(raw0, m4), _mm512_set1_epi64(l0));
                    ahi  = _mm512_dpbusd_epi32(ahi,  _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4), _mm512_set1_epi64(h0));
                    alo2 = _mm512_dpbusd_epi32(alo2, _mm512_and_si512(raw1, m4), _mm512_set1_epi64(l1));
                    ahi2 = _mm512_dpbusd_epi32(ahi2, _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4), _mm512_set1_epi64(h1));
                }
                alo = _mm512_add_epi32(alo, alo2);
                ahi = _mm512_add_epi32(ahi, ahi2);
                // |partial| <= 16 * 15 * 128 = 30720: fits int16 without saturation.
                const __m512i packed = _mm512_packs_epi32(alo, ahi);
                const __m512i sc16 = _mm512_maskz_permutexvar_epi8(even, idx_sc[sb], S);
                isum = _mm512_dpwssd_epi32(isum, packed, sc16);
            }

            const __m512 yd = _mm512_set1_ps(y->d);
            const __m512 dv = _mm512_permutexvar_ps(dperm, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->d))));
            const __m512 mv = _mm512_permutexvar_ps(dperm, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->dmin))));
            acc  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dv, yd), acc);
            accm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(imin), _mm512_mul_ps(mv, yd), accm);
        }
        // Fold lanes: column 2m <- lanes 4m, 4m+2 ; column 2m+1 <- lanes 4m+1, 4m+3
        const __m512 r = _mm512_sub_ps(acc, accm);
        const __m512 t = _mm512_add_ps(r, _mm512_permute_ps(r, 0x4E)); // swap 64-bit halves in 128-lane
        // now lanes 4m+0 = col 2m, 4m+1 = col 2m+1 (also duplicated in 4m+2, 4m+3)
        const __m512 p = _mm512_permutexvar_ps(_mm512_set_epi32(0,0,0,0,0,0,0,0, 13, 12, 9, 8, 5, 4, 1, 0), t);
        _mm256_storeu_ps(s + g * 8, _mm512_castps512_ps256(p));
        (void)fold;
    }
}


// ---------------------------------------------------------------------------
// Few-token GEMM (idea 22): up to 8 activation rows share every weight load, so
// verifying a handful of draft tokens costs about one decode step. Same math per
// row as the GEMV above. vy = nr consecutive rows of Q8_K (n/256 blocks each);
// row t of the output goes to s + t*bs.
static inline __attribute__((always_inline)) void q4k_nt_kernel(const int NT, int n, float * s, size_t bs,
                                                               const void * vx, const void * vy, int nc) {
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m63 = _mm512_set1_epi8(63);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __mmask64 lo4 = 0x0F0F0F0F0F0F0F0FULL;
    const __mmask64 even = 0x5555555555555555ULL;
    const __m512i dperm = _mm512_set_epi32(7, 6, 7, 6, 5, 4, 5, 4, 3, 2, 3, 2, 1, 0, 1, 0);
    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        __m512 acc[8];
        for (int t = 0; t < NT; t++) acc[t] = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const char * pf = (const char *)(x + ANVIL_PF_DIST);
            const __m512i r0 = _mm512_loadu_si512(x->scales);
            const __m512i r1 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(x->scales + 64)));
            const __m512i U  = _mm512_permutex2var_epi8(r0, idx_u,  r1);
            const __m512i V  = _mm512_permutex2var_epi8(r0, idx_v,  r1);
            const __m512i U2 = _mm512_permutex2var_epi8(r0, idx_u2, r1);
            const __m512i V2 = _mm512_permutex2var_epi8(r0, idx_v2, r1);
            const __m512i Shi = _mm512_or_si512(_mm512_and_si512(U, m4), _mm512_and_si512(_mm512_srli_epi16(V, 2), m30));
            const __m512i S = _mm512_mask_blend_epi8(lo4, Shi, _mm512_and_si512(U, m63));
            const __m512i Mhi = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(U2, 4), m4), _mm512_and_si512(_mm512_srli_epi16(V2, 2), m30));
            const __m512i M = _mm512_mask_blend_epi8(lo4, Mhi, _mm512_and_si512(U2, m63));
            const __m512i mn0 = _mm512_maskz_permutexvar_epi8(even, idx_mn[0], M);
            const __m512i mn1 = _mm512_maskz_permutexvar_epi8(even, idx_mn[1], M);
            __m512i isum[8];
            for (int t = 0; t < NT; t++) isum[t] = _mm512_setzero_si512();
            for (int sb = 0; sb < 4; sb++) {
                if (b + ANVIL_PF_DIST < nb) {
                    for (int l = 0; l < 5; l++) _mm_prefetch(pf + (sb * 5 + l) * 64, _MM_HINT_T0);
                }
                const uint8_t * q = x->qs + sb * 256;
                __m512i alo[8], ahi[8];
                for (int t = 0; t < NT; t++) { alo[t] = _mm512_setzero_si512(); ahi[t] = _mm512_setzero_si512(); }
                for (int gg = 0; gg < 4; gg++) {
                    const __m512i raw = _mm512_loadu_si512(q + gg * 64);
                    const __m512i wl = _mm512_and_si512(raw, m4);
                    const __m512i wh = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
                    for (int t = 0; t < NT; t++) {
                        const int8_t * a = Y[(size_t)t * nb + b].qs + sb * 64;
                        int64_t l0, h0;
                        memcpy(&l0, a + gg * 8, 8); memcpy(&h0, a + 32 + gg * 8, 8);
                        alo[t] = _mm512_dpbusd_epi32(alo[t], wl, _mm512_set1_epi64(l0));
                        ahi[t] = _mm512_dpbusd_epi32(ahi[t], wh, _mm512_set1_epi64(h0));
                    }
                }
                const __m512i sc16 = _mm512_maskz_permutexvar_epi8(even, idx_sc[sb], S);
                for (int t = 0; t < NT; t++) isum[t] = _mm512_dpwssd_epi32(isum[t], _mm512_packs_epi32(alo[t], ahi[t]), sc16);
            }
            const __m512 dv = _mm512_permutexvar_ps(dperm, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->d))));
            const __m512 mv = _mm512_permutexvar_ps(dperm, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x->dmin))));
            for (int t = 0; t < NT; t++) {
                const anvil_block_q8_K * y = Y + (size_t)t * nb + b;
                const __m256i bsv = _mm256_loadu_si256((const __m256i *)y->bsums);
                const __m128i bs8 = _mm256_cvtepi32_epi16(_mm256_madd_epi16(bsv, _mm256_set1_epi16(1)));
                __m512i imin = _mm512_dpwssd_epi32(_mm512_setzero_si512(), mn0, _mm512_broadcast_i32x4(_mm_shuffle_epi32(bs8, 0x50)));
                imin = _mm512_dpwssd_epi32(imin, mn1, _mm512_broadcast_i32x4(_mm_shuffle_epi32(bs8, 0xFA)));
                const __m512 yd = _mm512_set1_ps(y->d);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum[t]), _mm512_mul_ps(dv, yd), acc[t]);
                acc[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(imin), _mm512_mul_ps(mv, yd), acc[t]);
            }
        }
        for (int t = 0; t < NT; t++) {
            const __m512 r = acc[t];
            const __m512 tt = _mm512_add_ps(r, _mm512_permute_ps(r, 0x4E));
            const __m512 p = _mm512_permutexvar_ps(_mm512_set_epi32(0,0,0,0,0,0,0,0, 13, 12, 9, 8, 5, 4, 1, 0), tt);
            _mm256_storeu_ps(s + (size_t)t * bs + g * 8, _mm512_castps512_ps256(p));
        }
    }
}

void anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (!__atomic_load_n(&tables_ready, __ATOMIC_ACQUIRE)) build_tables();
    const size_t row = (size_t)(n / ANVIL_QK_K) * sizeof(anvil_block_q8_K);
    while (nr > 0) {
        const int k = nr > 8 ? 8 : nr;
        switch (k) {
            case 1: q4k_nt_kernel(1, n, s, bs, vx, vy, nc); break;
            case 2: q4k_nt_kernel(2, n, s, bs, vx, vy, nc); break;
            case 3: q4k_nt_kernel(3, n, s, bs, vx, vy, nc); break;
            case 4: q4k_nt_kernel(4, n, s, bs, vx, vy, nc); break;
            case 5: q4k_nt_kernel(5, n, s, bs, vx, vy, nc); break;
            case 6: q4k_nt_kernel(6, n, s, bs, vx, vy, nc); break;
            case 7: q4k_nt_kernel(7, n, s, bs, vx, vy, nc); break;
            default: q4k_nt_kernel(8, n, s, bs, vx, vy, nc); break;
        }
        nr -= k; s += (size_t)k * bs; vy = (const char *)vy + k * row;
    }
}

// ---------------------------------------------------------------------------
// Few-token Q6_K x Q8_K on ggml's plain Q6_K rows (idea 22). Each 6-bit weight is
// decoded once and used for up to 8 activation rows. Unsigned 0..63 weights go
// straight into VPDPBUSD; the -32 offset is removed with Q8_K's 16-element sums.
// vx: nrows rows of Q6_K (stride bx bytes); vy: nt rows of Q8_K (stride by bytes);
// s[t*bs + r] = row r . activation t.
static inline float ANVIL_FP16_TO_FP32(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
static __m512i q6_idx_a, q6_idx_b;
static int q6_ready = 0;
static void q6_tables(void) {
    uint16_t a[32], b[32];
    for (int m = 0; m < 4; m++) for (int w = 0; w < 8; w++) {
        a[m * 8 + w] = (uint16_t)((w < 4 ? 0 : 1) * 4 + m);
        b[m * 8 + w] = (uint16_t)((w < 4 ? 2 : 3) * 4 + m);
    }
    memcpy(&q6_idx_a, a, 64); memcpy(&q6_idx_b, b, 64);
    __atomic_store_n(&q6_ready, 1, __ATOMIC_RELEASE);
}
static inline __attribute__((always_inline)) void q6k_nt_kernel(const int NT, int n, float * s, size_t bs,
        const void * vx, size_t bx, const void * vy, size_t by, int nrows) {
    const int nb = n / ANVIL_QK_K;
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(3);
    for (int r = 0; r < nrows; r++) {
        const anvil_block_q6_K * x = (const anvil_block_q6_K *)((const char *)vx + (size_t)r * bx);
        __m512 acc[8]; __m256 cor[8];
        for (int t = 0; t < NT; t++) { acc[t] = _mm512_setzero_ps(); cor[t] = _mm256_setzero_ps(); }
        for (int b = 0; b < nb; b++) {
            const anvil_block_q6_K * xb = x + b;
            if (b + 2 < nb) { const char * pf = (const char *)(xb + 2); for (int l = 0; l < 4; l++) _mm_prefetch(pf + l * 64, _MM_HINT_T0); }
            __m512i w[4];
            for (int h = 0; h < 2; h++) {
                const __m512i A = _mm512_loadu_si512(xb->ql + h * 64);
                const __m256i B = _mm256_loadu_si256((const __m256i *)(xb->qh + h * 32));
                const __m512i B01 = _mm512_inserti64x4(_mm512_castsi256_si512(B), _mm256_srli_epi16(B, 2), 1);
                const __m512i B23 = _mm512_srli_epi16(B01, 4);
                w[2 * h]     = _mm512_or_si512(_mm512_and_si512(A, m4), _mm512_slli_epi16(_mm512_and_si512(B01, m3), 4));
                w[2 * h + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(A, 4), m4), _mm512_slli_epi16(_mm512_and_si512(B23, m3), 4));
            }
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)xb->scales));
            const __m512i sc512 = _mm512_castsi256_si512(sc16);
            const __m512i scA = _mm512_permutexvar_epi16(q6_idx_a, sc512);
            const __m512i scB = _mm512_permutexvar_epi16(q6_idx_b, sc512);
            const float d = ANVIL_FP16_TO_FP32(xb->d);
            for (int t = 0; t < NT; t++) {
                const anvil_block_q8_K * y = (const anvil_block_q8_K *)((const char *)vy + (size_t)t * by) + b;
                __m512i p[4];
                for (int c = 0; c < 4; c++) p[c] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[c], _mm512_loadu_si512(y->qs + c * 64));
                __m512i isum = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_packs_epi32(p[0], p[1]), scA);
                isum = _mm512_dpwssd_epi32(isum, _mm512_packs_epi32(p[2], p[3]), scB);
                const __m256i c8 = _mm256_madd_epi16(sc16, _mm256_loadu_si256((const __m256i *)y->bsums));
                const float dy = d * y->d;
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_set1_ps(dy), acc[t]);
                cor[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c8), _mm256_set1_ps(32.0f * dy), cor[t]);
            }
        }
        for (int t = 0; t < NT; t++) s[(size_t)t * bs + r] = _mm512_reduce_add_ps(acc[t]) - _mm512_reduce_add_ps(_mm512_insertf32x8(_mm512_setzero_ps(), cor[t], 0));
    }
}
void anvil_q6_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nt, int nrows) {
    if (!__atomic_load_n(&q6_ready, __ATOMIC_ACQUIRE)) q6_tables();
    while (nt > 0) {
        const int k = nt > 8 ? 8 : nt;
        switch (k) {
            case 1: q6k_nt_kernel(1, n, s, bs, vx, bx, vy, by, nrows); break;
            case 2: q6k_nt_kernel(2, n, s, bs, vx, bx, vy, by, nrows); break;
            case 3: q6k_nt_kernel(3, n, s, bs, vx, bx, vy, by, nrows); break;
            case 4: q6k_nt_kernel(4, n, s, bs, vx, bx, vy, by, nrows); break;
            case 5: q6k_nt_kernel(5, n, s, bs, vx, bx, vy, by, nrows); break;
            case 6: q6k_nt_kernel(6, n, s, bs, vx, bx, vy, by, nrows); break;
            case 7: q6k_nt_kernel(7, n, s, bs, vx, bx, vy, by, nrows); break;
            default: q6k_nt_kernel(8, n, s, bs, vx, bx, vy, by, nrows); break;
        }
        nt -= k; s += (size_t)k * bs; vy = (const char *)vy + (size_t)k * by;
    }
}
#else
void anvil_gemv_q4_K_8x8_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x8_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
void anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const size_t row = (size_t)(n / ANVIL_QK_K) * sizeof(anvil_block_q8_K);
    for (int t = 0; t < nr; t++) anvil_gemv_q4_K_8x8_q8_K_ref(n, s + (size_t)t * bs, bs, vx, (const char *)vy + t * row, 1, nc);
}
void anvil_q6_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nt, int nrows) {
    (void)n; (void)s; (void)bs; (void)vx; (void)bx; (void)vy; (void)by; (void)nt; (void)nrows; abort();  // callers check for AVX-512 first
}
#endif
