#include "anvil_tq2.h"
#include <string.h>
#include <math.h>
#if ANVIL_TQ2_SIMD
#include <immintrin.h>
#endif

#define BLK 66            // ggml block_tq2_0: 64 bytes of 2-bit values + fp16 d
#define TILE_BYTES (ANVIL_TQ2_ROWS * BLK)

int anvil_tq2_supported(void) { return ANVIL_TQ2_SIMD; }

size_t anvil_tq2_size(int64_t N, int64_t K) { return (size_t)N * (K / 256) * BLK; }

// layout: for each 8-row tile, for each block: 8 x 64 bytes qs, then 8 x fp16 d
void anvil_tq2_pack(const void * src, void * dst, int64_t N, int64_t K) {
    const uint8_t * s = src; uint8_t * d = dst;
    const int64_t nb = K / 256;
    for (int64_t t = 0; t < N / ANVIL_TQ2_ROWS; t++)
        for (int64_t b = 0; b < nb; b++) {
            uint8_t * o = d + (t * nb + b) * TILE_BYTES;
            for (int i = 0; i < ANVIL_TQ2_ROWS; i++) {
                const uint8_t * blk = s + ((t * ANVIL_TQ2_ROWS + i) * nb + b) * BLK;
                memcpy(o + i * 64, blk, 64);
                memcpy(o + ANVIL_TQ2_ROWS * 64 + i * 2, blk + 64, 2);
            }
        }
}

static inline int nearest_int(float f) { return (int)lrintf(f); }

void anvil_tq2_prep(const float * x, int64_t K, int8_t * xr, int32_t * ycorr, float * dy) {
    for (int64_t b = 0; b < K / 256; b++) {
        const float * xb = x + b * 256;
        // same as ggml quantize_row_q8_K_ref
        float max = 0, amax = 0;
        for (int j = 0; j < 256; j++) { const float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
        int8_t q[256];
        if (!amax) { memset(q, 0, 256); dy[b] = 0; }
        else {
            const float iscale = -127.f / max;
            for (int j = 0; j < 256; j++) { int v = nearest_int(iscale * xb[j]); q[j] = (int8_t)(v > 127 ? 127 : v); }
            dy[b] = 1 / iscale;
        }
        int8_t * o = xr + b * 256;
        for (int l = 0; l < 4; l++)
            for (int byte = 0; byte < 64; byte++)
                o[l * 64 + byte] = q[128 * (byte / 32) + 32 * l + byte % 32];
        for (int lane = 0; lane < 16; lane++) {
            int s = 0;
            for (int l = 0; l < 4; l++) for (int t = 0; t < 4; t++) s += o[l * 64 + 4 * lane + t];
            ycorr[b * 16 + lane] = s;          // weights are stored as q+1 in {0,1,2}
        }
    }
}

#if ANVIL_TQ2_SIMD
void anvil_tq2_gemv(const void * W, int64_t K, int64_t r0, int64_t r1,
                    const int8_t * xr, const int32_t * ycorr, const float * dy, float * y) {
    const int64_t nb = K / 256;
    const __m512i m3 = _mm512_set1_epi8(3);
    for (int64_t r = r0; r < r1; r += ANVIL_TQ2_ROWS) {
        const uint8_t * tile = (const uint8_t *) W + (r / ANVIL_TQ2_ROWS) * nb * TILE_BYTES;
        __m512 acc[ANVIL_TQ2_ROWS];
        for (int i = 0; i < ANVIL_TQ2_ROWS; i++) acc[i] = _mm512_setzero_ps();
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t * blk = tile + b * TILE_BYTES;
            const __m512i x0 = _mm512_loadu_si512(xr + b * 256),       x1 = _mm512_loadu_si512(xr + b * 256 + 64);
            const __m512i x2 = _mm512_loadu_si512(xr + b * 256 + 128), x3 = _mm512_loadu_si512(xr + b * 256 + 192);
            const __m512i yc = _mm512_loadu_si512(ycorr + b * 16);
            float ds[ANVIL_TQ2_ROWS];
            _mm256_storeu_ps(ds, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(blk + ANVIL_TQ2_ROWS * 64))), _mm256_set1_ps(dy[b])));
            for (int i = 0; i < ANVIL_TQ2_ROWS; i++) {
                const __m512i raw = _mm512_loadu_si512(blk + i * 64);
                __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(raw, m3), x0);
                dp = _mm512_dpbusd_epi32(dp, _mm512_and_si512(_mm512_srli_epi16(raw, 2), m3), x1);
                dp = _mm512_dpbusd_epi32(dp, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m3), x2);
                dp = _mm512_dpbusd_epi32(dp, _mm512_and_si512(_mm512_srli_epi16(raw, 6), m3), x3);
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dp, yc)), _mm512_set1_ps(ds[i]), acc[i]);
            }
        }
        for (int i = 0; i < ANVIL_TQ2_ROWS; i++) y[r + i] = _mm512_reduce_add_ps(acc[i]);
    }
}
#else
#include <stdlib.h>
void anvil_tq2_gemv(const void * W, int64_t K, int64_t r0, int64_t r1,
                    const int8_t * xr, const int32_t * ycorr, const float * dy, float * y) {
    (void)W; (void)K; (void)r0; (void)r1; (void)xr; (void)ycorr; (void)dy; (void)y; abort();
}
#endif
