// Sieve: column-blocked 4-bit weights for activation-sparse decode GEMV.
//
// W is N outputs x K inputs. Inputs are grouped in "quads" of 4 columns and
// blocks of 32 inputs (8 quads) share one fp16 scale per output, like Q4_0.
// Storage, for each block b:
//   scales: N fp16 (d[o])
//   for each quad in the block: N*2 bytes; per 32 outputs a 64-byte chunk where
//   byte 4*j+t (j=0..15, t=0..3) holds output j (low nibble) and output j+16
//   (high nibble) for input 4*quad+t, as unsigned (q+8).
// Skipping a quad skips N*2 contiguous bytes; skipping a block also skips its scales.
#pragma once
#include <stdint.h>
#include <stddef.h>
typedef struct { int N, K; uint8_t * data; } sieve_matrix;
size_t sieve_bytes(int N, int K);
void sieve_quantize(const float * W /* N x K row-major */, int N, int K, sieve_matrix * out);
// y[N] = W x, reading only quads whose max |x| >= thresh (thresh=0 -> dense).
// Returns the number of quads read.
int sieve_gemv(const sieve_matrix * m, const float * x, float thresh, float * y, int32_t * scratch /* N ints */);
void sieve_gemv_ref(const sieve_matrix * m, const float * x, float thresh, float * y);
