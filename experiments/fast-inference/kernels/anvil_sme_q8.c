// Idea 57: SME (Apple M4/M5) int8 outer-product GEMM for prompt processing.
//
// SME is a matrix engine: SMOPA multiplies a column of 4-byte groups of activations by
// a row of 4-byte groups of weights and accumulates a whole int32 tile in the ZA array
// (16 x 16 int32 at the 512-bit streaming vector length Apple uses). That suits prompts
// (many tokens at once), like AMX on Intel; single-token decode stays on NEON.
//
// This is a Q8_0 x Q8_0 tile kernel (32-element blocks, one fp16 scale per block):
//   for each block: ZA = sum over 8 groups of SMOPA(A group, W group)   (exact int32)
//                   acc[token] += float(ZA row) * scale_w[16] * scale_a[token]
// Packed layouts (what a repack step would produce):
//   A: [K/32 blocks][8 groups][SVL/32 tokens][4 bytes], scales [K/32][tokens]
//   W: [K/32 blocks][8 groups][SVL/32 rows][4 bytes],   scales [K/32][rows]
// Correctness is checked under qemu (-cpu max has SME1). Speed needs real M4/M5 hardware.
#include <stdint.h>
#include <string.h>

// Scalar reference over the same packed layout. T tokens x R rows, nb blocks of 32.
void anvil_sme_q8_ref(int nb, int T, int R, const int8_t * A, const float * sa, const int8_t * W, const float * sw, float * C) {
    for (int t = 0; t < T; t++) {
        for (int r = 0; r < R; r++) {
            float acc = 0;
            for (int b = 0; b < nb; b++) {
                int32_t dot = 0;
                for (int g = 0; g < 8; g++)
                    for (int k = 0; k < 4; k++)
                        dot += A[((size_t)(b * 8 + g) * T + t) * 4 + k] * W[((size_t)(b * 8 + g) * R + r) * 4 + k];
                acc += (float)dot * sa[b * T + t] * sw[b * R + r];
            }
            C[t * R + r] = acc;
        }
    }
}

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>

// One tile: T = R = svcntw() (16 at SVL 512). C is T x R row-major.
__arm_new("za") __arm_locally_streaming
void anvil_sme_q8_tile(int nb, const int8_t * A, const float * sa, const int8_t * W, const float * sw, float * C) {
    const int n = (int)svcntw();          // tokens = rows per tile
    const svbool_t pb = svptrue_b8(), pw = svptrue_b32();
    for (int i = 0; i < n; i++) svst1_f32(pw, C + i * n, svdup_f32(0.0f));
    for (int b = 0; b < nb; b++) {
        svzero_za();
        for (int g = 0; g < 8; g++) {
            const svint8_t za = svld1_s8(pb, A + (size_t)(b * 8 + g) * n * 4);
            const svint8_t zw = svld1_s8(pb, W + (size_t)(b * 8 + g) * n * 4);
            svmopa_za32_s8_m(0, pb, pb, za, zw);
        }
        const svfloat32_t vsw = svld1_f32(pw, sw + b * n);
        for (int i = 0; i < n; i++) {
            const svint32_t row = svread_hor_za32_s32_m(svdup_s32(0), pw, 0, i);
            const svfloat32_t f = svmul_n_f32_x(pw, vsw, sa[b * n + i]);
            svst1_f32(pw, C + i * n, svmla_f32_x(pw, svld1_f32(pw, C + i * n), svcvt_f32_s32_x(pw, row), f));
        }
    }
}

int anvil_sme_tile_dim(void) { return (int)svcntsw(); }
#else
void anvil_sme_q8_tile(int nb, const int8_t * A, const float * sa, const int8_t * W, const float * sw, float * C) {
    anvil_sme_q8_ref(nb, 16, 16, A, sa, W, sw, C);
}
int anvil_sme_tile_dim(void) { return 16; }
#endif
