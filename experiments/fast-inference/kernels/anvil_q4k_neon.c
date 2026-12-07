// ARM NEON (dotprod) GEMV for ggml's interleaved Q4_K (block_q4_Kx8) x Q8_K.
//
// ggml picks the 8x8 interleave on CPUs with i8mm (Apple M2 and later,
// Graviton 3/4, Cobalt, Snapdragon X) and the 8x4 interleave on dotprod-only
// CPUs (Apple M1). Both kernels here keep the same data layout as ggml so they
// drop into its CPU backend.
//
// What changes compared to ggml's NEON kernels:
//  * Integer accumulation across the whole super-block. ggml converts each
//    sub-block's partial sums to float and does a float FMA (16 int->float
//    conversions + 16 FMAs per super-block per 8 columns). Here partial sums
//    are scaled with an integer multiply-accumulate and converted once per
//    super-block (2 conversions + 4 FMAs). |sum| <= 8 * 32*15*128 * 63 < 2^25.
//  * "B" variant (8x8): scales are expanded straight into the lane layout of
//    the dot products with one TBL each, so the pairwise adds that fold the
//    two lanes of each column run once per super-block, not once per sub-block.
//  * Software prefetch of the next super-blocks (ANVIL_PF_DIST).
#include "anvil_kernels.h"
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>

// Software prefetch distance in super-blocks (0 = off). First Neoverse N2 runs
// with distance 2 and a streaming hint halved bandwidth from RAM, so it is off by default.
#ifndef ANVIL_PF_DIST
#define ANVIL_PF_DIST 0
#endif

// Decode one 12-byte chunk: 6-bit scales and mins of 8 columns for one sub-block.
static inline void decode_chunk(const uint8_t * p, uint8x8_t * sc, uint8x8_t * mn) {
    uint32_t sm[3];
    memcpy(sm, p, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    uint32x2_t s = { sm[0] & k1, (sm[2] & k2) | (((sm[0] >> 6) & k3) << 4) };
    uint32x2_t m = { sm[1] & k1, ((sm[2] >> 4) & k2) | (((sm[1] >> 6) & k3) << 4) };
    *sc = vreinterpret_u8_u32(s);
    *mn = vreinterpret_u8_u32(m);
}

static inline int8x16_t dup8(const int8_t * p) {
    return vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)p));
}

// ---------------------------------------------------------------- 8x8, variant A
void anvil_gemv_q4_K_8x8_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const anvil_block_q8_K * y = Y + b;
            if (ANVIL_PF_DIST > 0 && b + ANVIL_PF_DIST < nb) {
                const char * pf = (const char *)(x + ANVIL_PF_DIST);
                for (int l = 0; l < (int)sizeof(*x); l += 64) __builtin_prefetch(pf + l, 0, 3);
            }
            int16_t bsum[8];
            vst1q_s16(bsum, vpaddq_s16(vld1q_s16(y->bsums), vld1q_s16(y->bsums + 8)));

            int32x4_t is0 = vdupq_n_s32(0), is1 = vdupq_n_s32(0);
            int32x4_t im0 = vdupq_n_s32(0), im1 = vdupq_n_s32(0);
            for (int sb = 0; sb < 4; sb++) {
                uint8x8_t sclo, mnlo, schi, mnhi;
                decode_chunk(x->scales + sb * 24, &sclo, &mnlo);
                decode_chunk(x->scales + sb * 24 + 12, &schi, &mnhi);
                const int16x8_t mlo = vreinterpretq_s16_u16(vmovl_u8(mnlo));
                const int16x8_t mhi = vreinterpretq_s16_u16(vmovl_u8(mnhi));
                im0 = vmlal_n_s16(im0, vget_low_s16(mlo), bsum[2 * sb]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mlo), bsum[2 * sb]);
                im0 = vmlal_n_s16(im0, vget_low_s16(mhi), bsum[2 * sb + 1]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mhi), bsum[2 * sb + 1]);

                const int8_t * a = y->qs + sb * 64;
                const int8x16_t a0 = dup8(a), a1 = dup8(a + 8), a2 = dup8(a + 16), a3 = dup8(a + 24);
                const int8x16_t a4 = dup8(a + 32), a5 = dup8(a + 40), a6 = dup8(a + 48), a7 = dup8(a + 56);
                const uint8_t * q = x->qs + sb * 256;
                int32x4_t lo[4], hi[4];
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w0 = vld1q_u8(q + 16 * cp);
                    const uint8x16_t w1 = vld1q_u8(q + 16 * cp + 64);
                    const uint8x16_t w2 = vld1q_u8(q + 16 * cp + 128);
                    const uint8x16_t w3 = vld1q_u8(q + 16 * cp + 192);
                    int32x4_t l = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(w0, m4)), a0);
                    int32x4_t h = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), a4);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w1, m4)), a1);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), a5);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w2, m4)), a2);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w2, 4)), a6);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w3, m4)), a3);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w3, 4)), a7);
                    lo[cp] = l; hi[cp] = h;
                }
                const int16x8_t slo = vreinterpretq_s16_u16(vmovl_u8(sclo));
                const int16x8_t shi = vreinterpretq_s16_u16(vmovl_u8(schi));
                is0 = vmlaq_s32(is0, vpaddq_s32(lo[0], lo[1]), vmovl_s16(vget_low_s16(slo)));
                is1 = vmlaq_s32(is1, vpaddq_s32(lo[2], lo[3]), vmovl_high_s16(slo));
                is0 = vmlaq_s32(is0, vpaddq_s32(hi[0], hi[1]), vmovl_s16(vget_low_s16(shi)));
                is1 = vmlaq_s32(is1, vpaddq_s32(hi[2], hi[3]), vmovl_high_s16(shi));
            }
            const float32x4_t yd = vdupq_n_f32(y->d);
            const float16x8_t d16 = vreinterpretq_f16_u16(vld1q_u16(x->d));
            const float16x8_t m16 = vreinterpretq_f16_u16(vld1q_u16(x->dmin));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(is0), vmulq_f32(vcvt_f32_f16(vget_low_f16(d16)), yd));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(is1), vmulq_f32(vcvt_high_f32_f16(d16), yd));
            acc0 = vfmsq_f32(acc0, vcvtq_f32_s32(im0), vmulq_f32(vcvt_f32_f16(vget_low_f16(m16)), yd));
            acc1 = vfmsq_f32(acc1, vcvtq_f32_s32(im1), vmulq_f32(vcvt_high_f32_f16(m16), yd));
        }
        vst1q_f32(s + g * 8, acc0);
        vst1q_f32(s + g * 8 + 4, acc1);
    }
}

// ---------------------------------------------------------------- 8x8, variant B
// Lane layout of a dot-product vector for column pair cp: [2cp, 2cp, 2cp+1, 2cp+1].
// TBL index tables turn 16 scale bytes (8 lo-sub, 8 hi-sub) into int32 lanes in that layout.
static const uint8_t tbl_b[8][16] = {
#define L4(c) (c), 0xff, 0xff, 0xff
    { L4(0), L4(0), L4(1), L4(1) }, { L4(2), L4(2), L4(3), L4(3) },
    { L4(4), L4(4), L4(5), L4(5) }, { L4(6), L4(6), L4(7), L4(7) },
    { L4(8), L4(8), L4(9), L4(9) }, { L4(10), L4(10), L4(11), L4(11) },
    { L4(12), L4(12), L4(13), L4(13) }, { L4(14), L4(14), L4(15), L4(15) },
#undef L4
};

void anvil_gemv_q4_K_8x8_q8_K_neon_b(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    uint8x16_t T[8];
    for (int i = 0; i < 8; i++) T[i] = vld1q_u8(tbl_b[i]);

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const anvil_block_q8_K * y = Y + b;
            if (ANVIL_PF_DIST > 0 && b + ANVIL_PF_DIST < nb) {
                const char * pf = (const char *)(x + ANVIL_PF_DIST);
                for (int l = 0; l < (int)sizeof(*x); l += 64) __builtin_prefetch(pf + l, 0, 3);
            }
            int16_t bsum[8];
            vst1q_s16(bsum, vpaddq_s16(vld1q_s16(y->bsums), vld1q_s16(y->bsums + 8)));

            int32x4_t is[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
            int32x4_t im0 = vdupq_n_s32(0), im1 = vdupq_n_s32(0);
            for (int sb = 0; sb < 4; sb++) {
                uint8x8_t sclo, mnlo, schi, mnhi;
                decode_chunk(x->scales + sb * 24, &sclo, &mnlo);
                decode_chunk(x->scales + sb * 24 + 12, &schi, &mnhi);
                const int16x8_t mlo = vreinterpretq_s16_u16(vmovl_u8(mnlo));
                const int16x8_t mhi = vreinterpretq_s16_u16(vmovl_u8(mnhi));
                im0 = vmlal_n_s16(im0, vget_low_s16(mlo), bsum[2 * sb]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mlo), bsum[2 * sb]);
                im0 = vmlal_n_s16(im0, vget_low_s16(mhi), bsum[2 * sb + 1]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mhi), bsum[2 * sb + 1]);
                const uint8x16_t sc = vcombine_u8(sclo, schi);

                const int8_t * a = y->qs + sb * 64;
                const int8x16_t a0 = dup8(a), a1 = dup8(a + 8), a2 = dup8(a + 16), a3 = dup8(a + 24);
                const int8x16_t a4 = dup8(a + 32), a5 = dup8(a + 40), a6 = dup8(a + 48), a7 = dup8(a + 56);
                const uint8_t * q = x->qs + sb * 256;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w0 = vld1q_u8(q + 16 * cp);
                    const uint8x16_t w1 = vld1q_u8(q + 16 * cp + 64);
                    const uint8x16_t w2 = vld1q_u8(q + 16 * cp + 128);
                    const uint8x16_t w3 = vld1q_u8(q + 16 * cp + 192);
                    int32x4_t l = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(w0, m4)), a0);
                    int32x4_t h = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), a4);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w1, m4)), a1);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), a5);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w2, m4)), a2);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w2, 4)), a6);
                    l = vdotq_s32(l, vreinterpretq_s8_u8(vandq_u8(w3, m4)), a3);
                    h = vdotq_s32(h, vreinterpretq_s8_u8(vshrq_n_u8(w3, 4)), a7);
                    is[cp] = vmlaq_s32(is[cp], l, vreinterpretq_s32_u8(vqtbl1q_u8(sc, T[cp])));
                    is[cp] = vmlaq_s32(is[cp], h, vreinterpretq_s32_u8(vqtbl1q_u8(sc, T[cp + 4])));
                }
            }
            const int32x4_t is0 = vpaddq_s32(is[0], is[1]), is1 = vpaddq_s32(is[2], is[3]);
            const float32x4_t yd = vdupq_n_f32(y->d);
            const float16x8_t d16 = vreinterpretq_f16_u16(vld1q_u16(x->d));
            const float16x8_t m16 = vreinterpretq_f16_u16(vld1q_u16(x->dmin));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(is0), vmulq_f32(vcvt_f32_f16(vget_low_f16(d16)), yd));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(is1), vmulq_f32(vcvt_high_f32_f16(d16), yd));
            acc0 = vfmsq_f32(acc0, vcvtq_f32_s32(im0), vmulq_f32(vcvt_f32_f16(vget_low_f16(m16)), yd));
            acc1 = vfmsq_f32(acc1, vcvtq_f32_s32(im1), vmulq_f32(vcvt_high_f32_f16(m16), yd));
        }
        vst1q_f32(s + g * 8, acc0);
        vst1q_f32(s + g * 8 + 4, acc1);
    }
}

// ---------------------------------------------------------------- 8x4 (Apple M1 class)
// 16-byte load = 4 bytes of each of 4 columns, so every int32 lane is one column
// and no folding is needed at all.
void anvil_gemv_q4_K_8x4_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);

    for (int g = 0; g < nc / 8; g++) {
        const anvil_block_q4_Kx8 * xg = X + (size_t)g * nb;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = xg + b;
            const anvil_block_q8_K * y = Y + b;
            if (ANVIL_PF_DIST > 0 && b + ANVIL_PF_DIST < nb) {
                const char * pf = (const char *)(x + ANVIL_PF_DIST);
                for (int l = 0; l < (int)sizeof(*x); l += 64) __builtin_prefetch(pf + l, 0, 3);
            }
            int16_t bsum[8];
            vst1q_s16(bsum, vpaddq_s16(vld1q_s16(y->bsums), vld1q_s16(y->bsums + 8)));
            int32x4_t is0 = vdupq_n_s32(0), is1 = vdupq_n_s32(0);
            int32x4_t im0 = vdupq_n_s32(0), im1 = vdupq_n_s32(0);
            for (int sb = 0; sb < 4; sb++) {
                uint8x8_t sclo, mnlo, schi, mnhi;
                decode_chunk(x->scales + sb * 24, &sclo, &mnlo);
                decode_chunk(x->scales + sb * 24 + 12, &schi, &mnhi);
                const int16x8_t mlo = vreinterpretq_s16_u16(vmovl_u8(mnlo));
                const int16x8_t mhi = vreinterpretq_s16_u16(vmovl_u8(mnhi));
                im0 = vmlal_n_s16(im0, vget_low_s16(mlo), bsum[2 * sb]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mlo), bsum[2 * sb]);
                im0 = vmlal_n_s16(im0, vget_low_s16(mhi), bsum[2 * sb + 1]);
                im1 = vmlal_n_s16(im1, vget_high_s16(mhi), bsum[2 * sb + 1]);

                const int8_t * a = y->qs + sb * 64;
                const int8x16_t alo0 = vld1q_s8(a), alo1 = vld1q_s8(a + 16);
                const int8x16_t ahi0 = vld1q_s8(a + 32), ahi1 = vld1q_s8(a + 48);
                const uint8_t * q = x->qs + sb * 256;
                // 8 independent accumulator chains (even/odd chunk) so SDOT latency is hidden:
                // with 4 chains of 8 dependent SDOTs this was 0.89x of ggml on Neoverse N2.
                int32x4_t l0[2], l1[2], h0[2], h1[2];
                for (int e = 0; e < 2; e++) l0[e] = l1[e] = h0[e] = h1[e] = vdupq_n_s32(0);
#define STEP(j, AL, AH, LANE)                                                                              \
                {                                                                                          \
                    const uint8x16_t w0 = vld1q_u8(q + 32 * (j)), w1 = vld1q_u8(q + 32 * (j) + 16);        \
                    const int8x16_t al = vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(AL), LANE)); \
                    const int8x16_t ah = vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(AH), LANE)); \
                    l0[(j) & 1] = vdotq_s32(l0[(j) & 1], vreinterpretq_s8_u8(vandq_u8(w0, m4)), al);        \
                    l1[(j) & 1] = vdotq_s32(l1[(j) & 1], vreinterpretq_s8_u8(vandq_u8(w1, m4)), al);        \
                    h0[(j) & 1] = vdotq_s32(h0[(j) & 1], vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), ah);       \
                    h1[(j) & 1] = vdotq_s32(h1[(j) & 1], vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), ah);       \
                }
                STEP(0, alo0, ahi0, 0) STEP(1, alo0, ahi0, 1) STEP(2, alo0, ahi0, 2) STEP(3, alo0, ahi0, 3)
                STEP(4, alo1, ahi1, 0) STEP(5, alo1, ahi1, 1) STEP(6, alo1, ahi1, 2) STEP(7, alo1, ahi1, 3)
#undef STEP
                const int16x8_t slo = vreinterpretq_s16_u16(vmovl_u8(sclo));
                const int16x8_t shi = vreinterpretq_s16_u16(vmovl_u8(schi));
                is0 = vmlaq_s32(is0, vaddq_s32(l0[0], l0[1]), vmovl_s16(vget_low_s16(slo)));
                is1 = vmlaq_s32(is1, vaddq_s32(l1[0], l1[1]), vmovl_high_s16(slo));
                is0 = vmlaq_s32(is0, vaddq_s32(h0[0], h0[1]), vmovl_s16(vget_low_s16(shi)));
                is1 = vmlaq_s32(is1, vaddq_s32(h1[0], h1[1]), vmovl_high_s16(shi));
            }
            const float32x4_t yd = vdupq_n_f32(y->d);
            const float16x8_t d16 = vreinterpretq_f16_u16(vld1q_u16(x->d));
            const float16x8_t m16 = vreinterpretq_f16_u16(vld1q_u16(x->dmin));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(is0), vmulq_f32(vcvt_f32_f16(vget_low_f16(d16)), yd));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(is1), vmulq_f32(vcvt_high_f32_f16(d16), yd));
            acc0 = vfmsq_f32(acc0, vcvtq_f32_s32(im0), vmulq_f32(vcvt_f32_f16(vget_low_f16(m16)), yd));
            acc1 = vfmsq_f32(acc1, vcvtq_f32_s32(im1), vmulq_f32(vcvt_high_f32_f16(m16), yd));
        }
        vst1q_f32(s + g * 8, acc0);
        vst1q_f32(s + g * 8 + 4, acc1);
    }
}

#else
void anvil_gemv_q4_K_8x8_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x8_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
void anvil_gemv_q4_K_8x8_q8_K_neon_b(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x8_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
void anvil_gemv_q4_K_8x4_q8_K_neon(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    anvil_gemv_q4_K_8x4_q8_K_ref(n, s, bs, vx, vy, nr, nc);
}
#endif
