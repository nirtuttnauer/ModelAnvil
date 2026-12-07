// ModelAnvil experimental CPU kernels (hand-tuned SIMD).
// Block layouts match ggml (llama.cpp) so kernels drop into its CPU backend.
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ANVIL_QK_K 256
typedef uint16_t anvil_half;

typedef struct {
    float   d;
    int8_t  qs[ANVIL_QK_K];
    int16_t bsums[ANVIL_QK_K / 16];
} anvil_block_q8_K;

// Eight Q4_K rows interleaved 8 bytes at a time (ggml's block_q4_Kx8).
typedef struct {
    anvil_half d[8];
    anvil_half dmin[8];
    uint8_t    scales[96];
    uint8_t    qs[1024];
} anvil_block_q4_Kx8;

// s[c] = dot(row c of vx, vy) for nc columns (nc % 8 == 0), n % 256 == 0.
// Same signature as ggml_gemv_q4_K_8x8_q8_K (nr must be 1).
void anvil_gemv_q4_K_8x8_q8_K_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// 256-bit variant (AVX-512VL VNNI, AVX-VNNI or AVX2, chosen at compile time): see anvil_q4k_avx256.c
void anvil_gemv_q4_K_8x8_q8_K_avx256(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
const char * anvil_q4k_avx256_isa(void);
void anvil_gemv_q4_K_8x8_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// ARM NEON dotprod. 8x8 = ggml's layout on CPUs with i8mm (Apple M2+, Graviton 3/4),
// 8x4 = its layout on dotprod-only CPUs (Apple M1). Same signature as ggml's kernels.
void anvil_gemv_q4_K_8x4_q8_K_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q4_K_8x8_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q4_K_8x8_q8_K_neon_b(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q4_K_8x4_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// ggml's block_q6_K: 6-bit quants, 16 sub-blocks of 16 with int8 scales.
typedef struct {
    uint8_t    ql[ANVIL_QK_K / 2];
    uint8_t    qh[ANVIL_QK_K / 4];
    int8_t     scales[ANVIL_QK_K / 16];
    anvil_half d;
} anvil_block_q6_K;

// *s = dot(vx row, vy). Same signature as ggml_vec_dot_q6_K_q8_K (nrc must be 1).
void anvil_vec_dot_q6_K_q8_K_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

// Decode GEMV on ggml's AMX-packed Q4_K layout (see anvil_amx_q4k.c): A = KB blocks of Q8_K,
// B = ntiles x KB packed tiles, C = ntiles*16 outputs.
void anvil_amx_gemv_q4_K_ref(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q4_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q6_K_ref(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q6_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles);

#ifdef __cplusplus
}
#endif
