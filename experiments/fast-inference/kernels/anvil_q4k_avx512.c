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

#else
void anvil_gemv_q4_K_8x8_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x8_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
#endif
