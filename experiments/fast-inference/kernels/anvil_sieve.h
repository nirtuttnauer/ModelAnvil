// Sieve-K: Q4_K weights stored column-quad-major so decode can skip reading
// the weights of near-zero inputs. Lossless re-layout of ggml's Q4_K
// (the per-(row, 32-input) 6-bit scale/min are kept as bytes).
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define ANVIL_SIEVE_TILE 128
// The gemv/gemm kernels need AVX-512 F/BW/VL/VNNI at compile time. Without it
// they are abort() stubs and anvil_sieve_supported() returns 0.
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#define ANVIL_SIEVE_SIMD 1
#else
#define ANVIL_SIEVE_SIMD 0
#endif
int anvil_sieve_supported(void);
// bytes needed for an N x K Q4_K matrix in Sieve-K layout (N % 128 == 0, K % 256 == 0)
size_t anvil_sieve_q4k_size(int64_t N, int64_t K);
// src: N rows of K/256 block_q4_K (ggml layout). dst: anvil_sieve_q4k_size bytes.
void anvil_sieve_q4k_pack(const void * src, void * dst, int64_t N, int64_t K);
// Selection threshold so that about `density` of the K/4 input quads are read.
float anvil_sieve_threshold(const float * x, int64_t K, float density, float * scratch /* K/4 floats */);
// y[t*128 .. t1*128) = W x for output tiles [t0, t1), reading only quads with max|x| >= thresh.
void anvil_sieve_q4k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y,
                          int32_t * scratch /* 2*N int32, 64-byte aligned */);
// Same for Q6_K (6-bit, 16-input int8 scales). Byte size equals ggml's Q6_K.
size_t anvil_sieve_q6k_size(int64_t N, int64_t K);
void anvil_sieve_q6k_pack(const void * src, void * dst, int64_t N, int64_t K);
void anvil_sieve_q6k_gemv(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * x, float thresh, float * y, int32_t * scratch /* N int32 */);
// Dense batched versions for prompts: each weight is read once per group of up to
// 4 tokens. X: ncols columns of K floats (stride ldx floats); Y: stride ldy floats.
// scratch: 4 * 2 * N int32 (64-byte aligned).
void anvil_sieve_q4k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch);
void anvil_sieve_q6k_gemm(const void * W, int64_t N, int64_t K, int64_t t0, int64_t t1,
                          const float * X, int64_t ldx, float * Y, int64_t ldy, int ncols, int32_t * scratch);
#ifdef __cplusplus
}
#endif
