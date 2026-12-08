// Decode (one token) kernel for Q6_K weights in ggml's AMX layout (see anvil_amx_q4k.c).
// Q6_K is the other quarter of a Q4_K_M model (attn_v, ffn_down halves, lm_head).
//
// Packed tile (16 columns x one super-block, 3360 bytes):
//   qs     [0, 2048)    16 groups x 2 chunks x 64 bytes; byte c*4+j of chunk (g, h):
//                       low nibble = element 16g + 8h + j, high = element 16g + 8h + 4 + j
//   qh     [2048, 3072) 16 groups x 64 bytes; bits 2(2h+n)..+1 = high 2 bits for chunk h, nibble n
//   scales [3072, 3328) int8, g*16 + c;   d [3328, 3360) fp16 x 16
// Value = (nibble | high2 << 4) - 32.
//
// Changes vs ggml: activation broadcasts and the -32 compensation are computed once
// per super-block and shared by every column tile (ggml repeats 5 VPERMD per group
// per tile), plus software prefetch one super-block ahead.
#include "anvil_kernels.h"
#include <string.h>

#define AMX6_TS 3360

static float h2f6(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

void anvil_amx_gemv_q6_K_ref(int KB, const void * vA, const void * vB, float * C, int ntiles) {
    const anvil_block_q8_K * A = vA;
    const uint8_t * B = vB;
    for (int t = 0; t < ntiles; t++) {
        for (int c = 0; c < 16; c++) {
            float acc = 0;
            for (int i = 0; i < KB; i++) {
                const uint8_t * b = B + ((size_t)t * KB + i) * AMX6_TS;
                const anvil_block_q8_K * a = A + i;
                int32_t isum = 0;
                for (int g = 0; g < 16; g++) {
                    int32_t dot = 0;
                    for (int h = 0; h < 2; h++) {
                        for (int j = 0; j < 4; j++) {
                            uint8_t byte = b[(g * 2 + h) * 64 + c * 4 + j];
                            uint8_t hb = b[2048 + g * 64 + c * 4 + j];
                            int q0 = (byte & 15) | (((hb >> (4 * h)) & 3) << 4);
                            int q1 = (byte >> 4) | (((hb >> (4 * h + 2)) & 3) << 4);
                            dot += (q0 - 32) * a->qs[16 * g + 8 * h + j];
                            dot += (q1 - 32) * a->qs[16 * g + 8 * h + 4 + j];
                        }
                    }
                    isum += dot * (int8_t)b[3072 + g * 16 + c];
                }
                anvil_half d;
                memcpy(&d, b + 3328 + 2 * c, 2);
                acc += a->d * h2f6(d) * isum;
            }
            C[t * 16 + c] = acc;
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#include <immintrin.h>

#ifndef ANVIL_AMX_PF
#define ANVIL_AMX_PF 1
#endif

static inline __attribute__((always_inline)) void amx_q6k_tiles(int KB, const anvil_block_q8_K * A, const char * B, float * C, const int T) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(0x03);
    __m512 vc[8];
    for (int t = 0; t < T; t++) vc[t] = _mm512_setzero_ps();
    for (int i = 0; i < KB; i++) {
        const anvil_block_q8_K * a = A + i;
        const int32_t * a32 = (const int32_t *)a->qs;
        if (ANVIL_AMX_PF > 0 && i + ANVIL_AMX_PF < KB) {
            for (int t = 0; t < T; t++) {
                const char * p = B + ((size_t)t * KB + i + ANVIL_AMX_PF) * AMX6_TS;
                for (int l = 0; l < AMX6_TS; l += 64) _mm_prefetch(p + l, _MM_HINT_T0);
            }
        }
        __m512i acc[8];
        for (int t = 0; t < T; t++) acc[t] = _mm512_setzero_si512();
        for (int g = 0; g < 16; g++) {
            const __m512i va0 = _mm512_set1_epi32(a32[4 * g + 0]), va1 = _mm512_set1_epi32(a32[4 * g + 1]);
            const __m512i va2 = _mm512_set1_epi32(a32[4 * g + 2]), va3 = _mm512_set1_epi32(a32[4 * g + 3]);
            const __m512i comp = _mm512_set1_epi32(32 * (int32_t)a->bsums[g]);
            for (int t = 0; t < T; t++) {
                const char * b = B + ((size_t)t * KB + i) * AMX6_TS;
                const __m512i q0 = _mm512_loadu_si512(b + g * 128);
                const __m512i q1 = _mm512_loadu_si512(b + g * 128 + 64);
                const __m512i hb = _mm512_loadu_si512(b + 2048 + g * 64);
                const __m512i b0 = _mm512_or_si512(_mm512_and_si512(q0, m4), _mm512_slli_epi16(_mm512_and_si512(hb, m3), 4));
                const __m512i b1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q0, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 2), m3), 4));
                const __m512i b2 = _mm512_or_si512(_mm512_and_si512(q1, m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 4), m3), 4));
                const __m512i b3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q1, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 6), m3), 4));
                __m512i s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), b0, va0);
                __m512i s2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), b1, va1);
                s = _mm512_dpbusd_epi32(s, b2, va2);
                s2 = _mm512_dpbusd_epi32(s2, b3, va3);
                s = _mm512_sub_epi32(_mm512_add_epi32(s, s2), comp);
                const __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b + 3072 + g * 16)));
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(s, sc));
            }
        }
        const __m512 vd1 = _mm512_set1_ps(a->d);
        for (int t = 0; t < T; t++) {
            const char * b = B + ((size_t)t * KB + i) * AMX6_TS;
            const __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 3328)));
            vc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), _mm512_mul_ps(d0, vd1), vc[t]);
        }
    }
    for (int t = 0; t < T; t++) _mm512_storeu_ps(C + t * 16, vc[t]);
}

void anvil_amx_gemv_q6_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles) {
    switch (ntiles) {
        case 8: amx_q6k_tiles(KB, A, B, C, 8); break;
        case 6: amx_q6k_tiles(KB, A, B, C, 6); break;
        case 4: amx_q6k_tiles(KB, A, B, C, 4); break;
        case 2: amx_q6k_tiles(KB, A, B, C, 2); break;
        default:
            for (int t = 0; t < ntiles; t++)
                amx_q6k_tiles(KB, A, (const char *)B + (size_t)t * KB * AMX6_TS, C + t * 16, 1);
    }
}
#else
void anvil_amx_gemv_q6_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles) {
    anvil_amx_gemv_q6_K_ref(KB, A, B, C, ntiles);
}
#endif
