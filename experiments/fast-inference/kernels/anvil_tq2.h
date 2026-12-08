// Idea 41: ternary (TQ2_0, 2.06 bits per weight) decode for AVX-512 VNNI.
// ggml's TQ2_0 dot product works one row at a time and reloads the 8-bit activations
// for every row (4x the weight bytes), so it is compute bound and no faster than Q4_0.
// Here 8 rows are interleaved block-major (lossless, same byte size) and the activations,
// pre-shuffled once per token into the weights' bit-plane order, are shared by all 8.
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define ANVIL_TQ2_SIMD 1
#else
#define ANVIL_TQ2_SIMD 0
#endif
#define ANVIL_TQ2_ROWS 8
int anvil_tq2_supported(void);
size_t anvil_tq2_size(int64_t N, int64_t K);             // == N * K/256 * 66 (ggml TQ2_0)
void anvil_tq2_pack(const void * src, void * dst, int64_t N, int64_t K);  // src: ggml block_tq2_0 rows
// Quantize one activation row like ggml's Q8_K and lay it out for the kernel.
// xr: K bytes, ycorr: K/256*16 int32, dy: K/256 floats.
void anvil_tq2_prep(const float * x, int64_t K, int8_t * xr, int32_t * ycorr, float * dy);
// y[r] for rows [r0, r1) (multiples of 8)
void anvil_tq2_gemv(const void * W, int64_t K, int64_t r0, int64_t r1,
                    const int8_t * xr, const int32_t * ycorr, const float * dy, float * y);
#ifdef __cplusplus
}
#endif
