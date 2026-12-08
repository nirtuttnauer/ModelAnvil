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
// Few-token version: nr (any count) rows of Q8_K in vy, read the weights once per 8 rows; row t -> s + t*bs.
void anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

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
// Few-token Q6_K on plain rows: s[t*bs + r] = row r (stride bx) . Q8_K row t (stride by), t < nt, r < nrows.
void anvil_q6_K_nt_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nt, int nrows);
void anvil_vec_dot_q6_K_q8_K_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);


// ggml's block_q8_0 (activations for 32-per-block formats).
typedef struct { anvil_half d; int8_t qs[32]; } anvil_block_q8_0;

// Eight 4-bit, 32-per-block rows interleaved 8 bytes at a time
// (ggml's block_q4_0x8 and block_iq4_nlx8 share this layout).
typedef struct { anvil_half d[8]; uint8_t qs[128]; } anvil_block_4x8;

// Same signature as ggml_gemv_q4_0_8x8_q8_0 / ggml_gemv_iq4_nl_8x8_q8_0 (nr must be 1).
void anvil_gemv_q4_0_8x8_q8_0_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q4_0_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_iq4_nl_8x8_q8_0_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_iq4_nl_8x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// ggml's block_q5_0 and block_q5_K.
typedef struct { anvil_half d; uint8_t qh[4]; uint8_t qs[16]; } anvil_block_q5_0;
typedef struct { anvil_half d, dmin; uint8_t scales[12]; uint8_t qh[ANVIL_QK_K / 8]; uint8_t qs[ANVIL_QK_K / 2]; } anvil_block_q5_K;

// Single-row dot products. Same signatures as ggml_vec_dot_* (nrc must be 1).
void anvil_vec_dot_q8_0_q8_0_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void anvil_vec_dot_q8_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void anvil_vec_dot_q5_0_q8_0_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void anvil_vec_dot_q5_0_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void anvil_vec_dot_q5_K_q8_K_ref(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void anvil_vec_dot_q5_K_q8_K_avx512vnni(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

// Eight-row interleaved Q8_0 / Q5_0 (see anvil_x8_avx512.c for the layouts).
typedef struct { anvil_half d[8]; uint8_t qs[256]; } anvil_block_q8_0x8;
typedef struct { anvil_half d[8]; uint8_t qs[128]; uint8_t qh[32]; } anvil_block_q5_0x8;
void anvil_repack_q8_0_x8(const void * src, void * dst, int nrows, int n);
void anvil_repack_q5_0_x8(const void * src, void * dst, int nrows, int n);
int  anvil_x8_supported(int n);
int  anvil_flag_on(void);  // MODELANVIL_EXPERIMENTAL_KERNELS=1
// gemv: one block_q8_0 activation row (nr = 1). gemm: nr rows (nr % 4 == 0) in ggml's block_q8_0x4 (8-byte interleave).
void anvil_gemv_q8_0_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q5_0_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemm_q8_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemm_q5_0_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// Eight-row interleaved Q5_K (see anvil_q5k_x8_avx512.c for the layout).
typedef struct { anvil_half d[8], dmin[8]; uint8_t sc[96]; uint8_t qs[1024]; uint8_t qh[256]; } anvil_block_q5_Kx8;
void anvil_repack_q5_K_x8(const void * src, void * dst, int nrows, int n);
// gemv: one block_q8_K row (nr = 1). gemm: nr rows (nr % 4 == 0) in ggml's block_q8_Kx4.
void anvil_gemv_q5_K_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemm_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// AVX-VNNI (256-bit) versions for CPUs without AVX-512 (Intel Core 12th gen+). Same layouts and signatures.
void anvil_gemv_q4_0_8x8_q8_0_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_iq4_nl_8x8_q8_0_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q8_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemv_q5_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemm_q8_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void anvil_gemm_q5_0_x8_avxvnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// Decode GEMV on ggml's AMX-packed Q4_K layout (see anvil_amx_q4k.c): A = KB blocks of Q8_K,
// B = ntiles x KB packed tiles, C = ntiles*16 outputs.
void anvil_amx_gemv_q4_K_ref(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q4_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q6_K_ref(int KB, const void * A, const void * B, float * C, int ntiles);
void anvil_amx_gemv_q6_K_avx512(int KB, const void * A, const void * B, float * C, int ntiles);
// Few-token (nt = 2..8) versions on the same layouts (anvil_amx_nt.c): A row r at (char *)A + r*lda,
// C row r at C + r*ldc (ntiles*16 columns). Weights are decoded once and reused for every token.
void anvil_amx_gemm_q4_K_nt_ref(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles);
void anvil_amx_gemm_q4_K_nt_avx512(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles);
void anvil_amx_gemm_q6_K_nt_ref(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles);
void anvil_amx_gemm_q6_K_nt_avx512(int KB, const void * A, size_t lda, const void * B, float * C, size_t ldc, int nt, int ntiles);

#ifdef __cplusplus
}
#endif
