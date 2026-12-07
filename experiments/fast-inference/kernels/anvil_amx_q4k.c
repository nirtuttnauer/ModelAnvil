// Decode (one token) kernel for Q4_K weights stored in ggml's AMX layout.
//
// On Intel CPUs with AMX, ggml packs Q4_K weights into AMX tiles and uses AMX
// for prompt processing (fast), but for single-token decode it falls back to an
// AVX-512 VNNI kernel on the same packed layout. That decode kernel is slower
// than our repacked-layout kernel, so the "hybrid" idea is: keep the AMX layout
// (AMX speed for prompts) and replace only its decode kernel.
//
// Packed tile (16 columns x one 256-element super-block, 2368 bytes):
//   qs     [0, 2048)    8 groups x 4 chunks x 64 bytes. Byte c*4+j of chunk (g, k):
//                       low nibble = element g*32 + 8k + j, high = element g*32 + 8k + 4 + j.
//   scales [2048, 2176) int8, group g, column c at g*16 + c
//   mins   [2176, 2304) int8, pair kk (groups 2kk, 2kk+1): byte kk*32 + c*2 + t
//   d      [2304, 2336) fp16 x 16;  dmin [2336, 2368) fp16 x 16
// Tile (t, i) for column tile t and super-block i lives at B + (t*KB + i)*2368.
//
// Changes vs ggml's kernel:
//  * Activation 4-byte groups are broadcast once per super-block and shared by
//    all column tiles (ggml re-permutes them for every tile: 64 VPERMD per tile).
//  * Low- and high-nibble partial sums (16 elements each, |x| <= 30720) are packed
//    into int16 pairs and scaled with one VPDPWSSD, instead of VPMULLD + VPADDD.
//  * The int8 scales are expanded to the word layout with one VPERMB.
#include "anvil_kernels.h"
#include <string.h>

#define AMX_TS 2368

// Scalar reference.
static float h2f_(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

void anvil_amx_gemv_q4_K_ref(int KB, const void * vA, const void * vB, float * C, int ntiles) {
    const anvil_block_q8_K * A = vA;
    const uint8_t * B = vB;
    for (int t = 0; t < ntiles; t++) {
        for (int c = 0; c < 16; c++) {
            float acc = 0;
            for (int i = 0; i < KB; i++) {
                const uint8_t * b = B + ((size_t)t * KB + i) * AMX_TS;
                const anvil_block_q8_K * a = A + i;
                int32_t isum = 0, imin = 0;
                for (int g = 0; g < 8; g++) {
                    int32_t dot = 0, gsum = 0;
                    for (int k = 0; k < 4; k++) {
                        for (int j = 0; j < 4; j++) {
                            uint8_t byte = b[(g * 4 + k) * 64 + c * 4 + j];
                            dot += (byte & 15) * a->qs[g * 32 + 8 * k + j];
                            dot += (byte >> 4) * a->qs[g * 32 + 8 * k + 4 + j];
                        }
                    }
                    for (int e = 0; e < 32; e++) gsum += a->qs[g * 32 + e];
                    isum += dot * (int8_t)b[2048 + g * 16 + c];
                    imin += gsum * (int8_t)b[2176 + (g / 2) * 32 + c * 2 + (g & 1)];
                }
                anvil_half d, dm;
                memcpy(&d, b + 2304 + 2 * c, 2);
                memcpy(&dm, b + 2336 + 2 * c, 2);
                acc += a->d * (h2f_(d) * isum - h2f_(dm) * imin);
            }
            C[t * 16 + c] = acc;
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#include <immintrin.h>

static inline __attribute__((always_inline)) void amx_q4k_tiles(int KB, const anvil_block_q8_K * A, const char * B, float * C, const int T) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    // bytes 4c and 4c+2 <- scale byte c (words [s_c, s_c] per dword); other bytes zeroed by mask
    const __m512i sidx = _mm512_set_epi32(0x000f000f, 0x000e000e, 0x000d000d, 0x000c000c, 0x000b000b, 0x000a000a, 0x00090009, 0x00080008,
                                          0x00070007, 0x00060006, 0x00050005, 0x00040004, 0x00030003, 0x00020002, 0x00010001, 0x00000000);
    const __mmask64 evenb = 0x5555555555555555ULL;
    __m512 vc[8];
    for (int t = 0; t < T; t++) vc[t] = _mm512_setzero_ps();

    for (int i = 0; i < KB; i++) {
        const anvil_block_q8_K * a = A + i;
        const int32_t * a32 = (const int32_t *)a->qs;
        __m512i acc[8];
        for (int t = 0; t < T; t++) acc[t] = _mm512_setzero_si512();
#ifndef ANVIL_AMX_PF
#define ANVIL_AMX_PF 1
#endif
        if (ANVIL_AMX_PF > 0 && i + ANVIL_AMX_PF < KB) {
            // software prefetch of the same tiles ANVIL_AMX_PF super-blocks ahead (37 lines each)
            for (int t = 0; t < T; t++) {
                const char * p = B + ((size_t)t * KB + i + ANVIL_AMX_PF) * AMX_TS;
                for (int l = 0; l < AMX_TS; l += 64) _mm_prefetch(p + l, _MM_HINT_T0);
            }
        }
        for (int g = 0; g < 8; g++) {
            __m512i va[8];
            for (int k = 0; k < 8; k++) va[k] = _mm512_set1_epi32(a32[g * 8 + k]);
            for (int t = 0; t < T; t++) {
                const char * b = B + ((size_t)t * KB + i) * AMX_TS;
                const char * q = b + g * 256;
                __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
                for (int k = 0; k < 4; k++) {
                    const __m512i bytes = _mm512_loadu_si512(q + k * 64);
                    lo = _mm512_dpbusd_epi32(lo, _mm512_and_si512(bytes, m4), va[2 * k]);
                    hi = _mm512_dpbusd_epi32(hi, _mm512_and_si512(_mm512_srli_epi16(bytes, 4), m4), va[2 * k + 1]);
                }
                const __m512i packed = _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, _mm512_slli_epi32(hi, 16));
                const __m512i sc = _mm512_maskz_permutexvar_epi8(evenb, sidx, _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(b + 2048 + g * 16))));
                acc[t] = _mm512_dpwssd_epi32(acc[t], packed, sc);
            }
        }
        // mins: group sums from bsums (pairs of 16-element sums)
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)a->bsums);
        int32_t gs[4]; // dword kk = (sum of group 2kk, sum of group 2kk+1) as int16 pair
        _mm_storeu_si128((__m128i *)gs, _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
        const __m512 vd1 = _mm512_set1_ps(a->d);
        for (int t = 0; t < T; t++) {
            const char * b = B + ((size_t)t * KB + i) * AMX_TS;
            __m512i am = _mm512_setzero_si512();
            for (int kk = 0; kk < 4; kk++) {
                const __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(b + 2176 + kk * 32)));
                am = _mm512_dpwssd_epi32(am, _mm512_set1_epi32(gs[kk]), vb);
            }
            const __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 2304)));
            const __m512 dm = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + 2336)));
            vc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), _mm512_mul_ps(d0, vd1), vc[t]);
            vc[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(am), _mm512_mul_ps(dm, vd1), vc[t]);
        }
    }
    for (int t = 0; t < T; t++) _mm512_storeu_ps(C + t * 16, vc[t]);
}

void anvil_amx_gemv_q4_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles) {
    switch (ntiles) {
        case 8: amx_q4k_tiles(KB, A, B, C, 8); break;
        case 6: amx_q4k_tiles(KB, A, B, C, 6); break;
        case 4: amx_q4k_tiles(KB, A, B, C, 4); break;
        case 2: amx_q4k_tiles(KB, A, B, C, 2); break;
        default:
            for (int t = 0; t < ntiles; t++)
                amx_q4k_tiles(KB, A, (const char *)B + (size_t)t * KB * AMX_TS, C + t * 16, 1);
    }
}
#else
void anvil_amx_gemv_q4_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles) {
    anvil_amx_gemv_q4_K_ref(KB, A, B, C, ntiles);
}
#endif
