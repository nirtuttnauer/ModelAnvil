// Few-token (2 to 8 tokens) kernels for Q4_K / Q6_K weights in ggml's AMX layout.
//
// Speculative decoding verifies a handful of draft tokens at once. ggml sends any
// batch with more than one token to its AMX tile path, which works on 16-row tiles
// and costs about 2.4x a decode step for 4 tokens. These kernels keep the decode
// kernels' layout handling (see anvil_amx_q4k.c / anvil_amx_q6k.c) but decode each
// weight group once and reuse it for every token, so 2 to 8 tokens cost little more
// than one: weights are read once, and the extra work per token is only the dot
// products. One column tile (16 columns) at a time over all of K keeps register use
// at about 8 weight registers + 2 accumulators per token.
//
// A: nt rows of KB Q8_K blocks, row r at (char *)A + r * lda.
// C: row r, column tile t, column c at C[r * ldc + t * 16 + c].
#include "anvil_kernels.h"
#include <stdlib.h>
#include <string.h>

#define AMX4_TS 2368
#define AMX6_TS_ 3360

void anvil_amx_gemm_q4_K_nt_ref(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    float * tmp = malloc(sizeof(float) * 16 * ntiles);
    for (int r = 0; r < nt; r++) {
        anvil_amx_gemv_q4_K_ref(KB, (const char *)A + r * lda, B, tmp, ntiles);
        memcpy(C + r * ldc, tmp, sizeof(float) * 16 * ntiles);
    }
    free(tmp);
}

void anvil_amx_gemm_q6_K_nt_ref(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    float * tmp = malloc(sizeof(float) * 16 * ntiles);
    for (int r = 0; r < nt; r++) {
        anvil_amx_gemv_q6_K_ref(KB, (const char *)A + r * lda, B, tmp, ntiles);
        memcpy(C + r * ldc, tmp, sizeof(float) * 16 * ntiles);
    }
    free(tmp);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#include <immintrin.h>

#ifndef ANVIL_AMX_PF
#define ANVIL_AMX_PF 1
#endif

static inline __attribute__((always_inline)) void q4k_nt_tile(int KB, const char * A, size_t lda, const char * B, float * C, size_t ldc, const int NT) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i sidx = _mm512_set_epi32(0x000f000f, 0x000e000e, 0x000d000d, 0x000c000c, 0x000b000b, 0x000a000a, 0x00090009, 0x00080008,
                                          0x00070007, 0x00060006, 0x00050005, 0x00040004, 0x00030003, 0x00020002, 0x00010001, 0x00000000);
    const __mmask64 evenb = 0x5555555555555555ULL;
    __m512 vc[8];
    for (int r = 0; r < NT; r++) vc[r] = _mm512_setzero_ps();
    for (int i = 0; i < KB; i++) {
        const char * b = B + (size_t)i * AMX4_TS;
        if (ANVIL_AMX_PF > 0 && i + ANVIL_AMX_PF < KB) {
            const char * p = b + ANVIL_AMX_PF * AMX4_TS;
            for (int l = 0; l < AMX4_TS; l += 64) _mm_prefetch(p + l, _MM_HINT_T0);
        }
        __m512i acc[8];
        for (int r = 0; r < NT; r++) acc[r] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const char * q = b + g * 256;
            __m512i wl[4], wh[4];
            for (int k = 0; k < 4; k++) {
                const __m512i bytes = _mm512_loadu_si512(q + k * 64);
                wl[k] = _mm512_and_si512(bytes, m4);
                wh[k] = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), m4);
            }
            const __m512i sc = _mm512_maskz_permutexvar_epi8(evenb, sidx, _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(b + 2048 + g * 16))));
            for (int r = 0; r < NT; r++) {
                const int32_t * a32 = (const int32_t *)((const anvil_block_q8_K *)(A + r * lda) + i)->qs + g * 8;
                __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
                for (int k = 0; k < 4; k++) {
                    lo = _mm512_dpbusd_epi32(lo, wl[k], _mm512_set1_epi32(a32[2 * k]));
                    hi = _mm512_dpbusd_epi32(hi, wh[k], _mm512_set1_epi32(a32[2 * k + 1]));
                }
                const __m512i packed = _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, _mm512_slli_epi32(hi, 16));
                acc[r] = _mm512_dpwssd_epi32(acc[r], packed, sc);
            }
        }
        __m512i vb[4];
        for (int kk = 0; kk < 4; kk++) vb[kk] = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(b + 2176 + kk * 32)));
        const __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 2304)));
        const __m512 dm = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 2336)));
        for (int r = 0; r < NT; r++) {
            const anvil_block_q8_K * a = (const anvil_block_q8_K *)(A + r * lda) + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)a->bsums);
            int32_t gs[4];
            _mm_storeu_si128((__m128i *)gs, _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
            __m512i am = _mm512_setzero_si512();
            for (int kk = 0; kk < 4; kk++) am = _mm512_dpwssd_epi32(am, _mm512_set1_epi32(gs[kk]), vb[kk]);
            const __m512 vd1 = _mm512_set1_ps(a->d);
            vc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r]), _mm512_mul_ps(d0, vd1), vc[r]);
            vc[r] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(am), _mm512_mul_ps(dm, vd1), vc[r]);
        }
    }
    for (int r = 0; r < NT; r++) _mm512_storeu_ps(C + r * ldc, vc[r]);
}

static inline __attribute__((always_inline)) void q6k_nt_tile(int KB, const char * A, size_t lda, const char * B, float * C, size_t ldc, const int NT) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(0x03);
    __m512 vc[8];
    for (int r = 0; r < NT; r++) vc[r] = _mm512_setzero_ps();
    for (int i = 0; i < KB; i++) {
        const char * b = B + (size_t)i * AMX6_TS_;
        if (ANVIL_AMX_PF > 0 && i + ANVIL_AMX_PF < KB) {
            const char * p = b + ANVIL_AMX_PF * AMX6_TS_;
            for (int l = 0; l < AMX6_TS_; l += 64) _mm_prefetch(p + l, _MM_HINT_T0);
        }
        __m512i acc[8];
        for (int r = 0; r < NT; r++) acc[r] = _mm512_setzero_si512();
        for (int g = 0; g < 16; g++) {
            const __m512i q0 = _mm512_loadu_si512(b + g * 128);
            const __m512i q1 = _mm512_loadu_si512(b + g * 128 + 64);
            const __m512i hb = _mm512_loadu_si512(b + 2048 + g * 64);
            const __m512i b0 = _mm512_or_si512(_mm512_and_si512(q0, m4), _mm512_slli_epi16(_mm512_and_si512(hb, m3), 4));
            const __m512i b1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q0, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 2), m3), 4));
            const __m512i b2 = _mm512_or_si512(_mm512_and_si512(q1, m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 4), m3), 4));
            const __m512i b3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q1, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 6), m3), 4));
            const __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b + 3072 + g * 16)));
            for (int r = 0; r < NT; r++) {
                const anvil_block_q8_K * a = (const anvil_block_q8_K *)(A + r * lda) + i;
                const int32_t * a32 = (const int32_t *)a->qs + 4 * g;
                __m512i s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), b0, _mm512_set1_epi32(a32[0]));
                __m512i s2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), b1, _mm512_set1_epi32(a32[1]));
                s = _mm512_dpbusd_epi32(s, b2, _mm512_set1_epi32(a32[2]));
                s2 = _mm512_dpbusd_epi32(s2, b3, _mm512_set1_epi32(a32[3]));
                s = _mm512_sub_epi32(_mm512_add_epi32(s, s2), _mm512_set1_epi32(32 * (int32_t)a->bsums[g]));
                acc[r] = _mm512_add_epi32(acc[r], _mm512_mullo_epi32(s, sc));
            }
        }
        const __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 3328)));
        for (int r = 0; r < NT; r++) {
            const anvil_block_q8_K * a = (const anvil_block_q8_K *)(A + r * lda) + i;
            vc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r]), _mm512_mul_ps(d0, _mm512_set1_ps(a->d)), vc[r]);
        }
    }
    for (int r = 0; r < NT; r++) _mm512_storeu_ps(C + r * ldc, vc[r]);
}

#define NT_DISPATCH(FN, TS)                                                                      \
    for (int t = 0; t < ntiles; t++) {                                                           \
        const char * bt = (const char *)B + (size_t)t * KB * TS;                                 \
        float * ct = C + t * 16;                                                                 \
        switch (nt) {                                                                            \
            case 2: FN(KB, A, lda, bt, ct, ldc, 2); break;                                       \
            case 3: FN(KB, A, lda, bt, ct, ldc, 3); break;                                       \
            case 4: FN(KB, A, lda, bt, ct, ldc, 4); break;                                       \
            case 5: FN(KB, A, lda, bt, ct, ldc, 5); break;                                       \
            case 6: FN(KB, A, lda, bt, ct, ldc, 6); break;                                       \
            case 7: FN(KB, A, lda, bt, ct, ldc, 7); break;                                       \
            case 8: FN(KB, A, lda, bt, ct, ldc, 8); break;                                       \
            default: for (int r = 0; r < nt; r++) FN(KB, A + r * lda, lda, bt, ct + r * ldc, ldc, 1); \
        }                                                                                        \
    }

void anvil_amx_gemm_q4_K_nt_avx512(int KB, const void * vA, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    const char * A = vA;
    NT_DISPATCH(q4k_nt_tile, AMX4_TS)
}

void anvil_amx_gemm_q6_K_nt_avx512(int KB, const void * vA, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    const char * A = vA;
    NT_DISPATCH(q6k_nt_tile, AMX6_TS_)
}
#else
void anvil_amx_gemm_q4_K_nt_avx512(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    anvil_amx_gemm_q4_K_nt_ref(KB, A, lda, B, C, ldc, nt, ntiles);
}
void anvil_amx_gemm_q6_K_nt_avx512(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles) {
    anvil_amx_gemm_q6_K_nt_ref(KB, A, lda, B, C, ldc, nt, ntiles);
}
#endif
