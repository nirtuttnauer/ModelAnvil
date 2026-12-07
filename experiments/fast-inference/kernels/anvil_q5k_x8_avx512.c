// Eight-row interleaved Q5_K with AVX-512 VNNI GEMV and GEMM.
//
// Stock ggml has no x86 repack for Q5_K, so decode runs one weight row at a time.
// This layout feeds eight rows per 64-byte load (see anvil_x8_avx512.c for the idea).
//
// anvil_block_q5_Kx8 (1408 bytes = eight block_q5_K):
//   d[8], dmin[8]          fp16 super-block scales of the 8 rows
//   sc[96]                 6-bit sub-block scales S and mins M, k = sub*8 + row:
//                          sc[i]      (i < 64) = S[i] & 15 | (M[i] & 15) << 4
//                          sc[64 + i] (i < 32) = S[i] >> 4 | S[i+32] >> 4 << 2 | M[i] >> 4 << 4 | M[i+32] >> 4 << 6
//   qs[1024]               for pair p (sub-blocks 2p, 2p+1) and register l (0..3):
//                          byte p*256 + l*64 + r*8 + k: low nibble = element 64p + 8l + k of row r,
//                          high nibble = element 64p + 32 + 8l + k
//   qh[256]                64-bit masks, (p*4 + l)*2 + h: bit r*8 + k = 5th bit of that element
//                          (h = 0 low nibbles, h = 1 high nibbles)
#include "anvil_kernels.h"
#include <immintrin.h>
#include <string.h>

typedef struct { anvil_half d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } q5_K_t;

static void q5k_scale_min(const uint8_t * q, int j, uint8_t * sc, uint8_t * mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void anvil_repack_q5_K_x8(const void * src, void * dst, int nrows, int n) {
    const int nb = n / ANVIL_QK_K;
    const q5_K_t * in = src;
    anvil_block_q5_Kx8 * out = dst;
    for (int r0 = 0; r0 < nrows; r0 += 8)
        for (int b = 0; b < nb; b++) {
            anvil_block_q5_Kx8 * o = out + (size_t)(r0 / 8) * nb + b;
            memset(o, 0, sizeof(*o));
            uint8_t S[64], M[64];
            for (int r = 0; r < 8; r++) {
                const q5_K_t * x = in + (size_t)(r0 + r) * nb + b;
                o->d[r] = x->d; o->dmin[r] = x->dmin;
                for (int sub = 0; sub < 8; sub++) q5k_scale_min(x->scales, sub, &S[sub * 8 + r], &M[sub * 8 + r]);
                for (int e = 0; e < 256; e++) {
                    const int p = e / 64, h = (e % 64) / 32, l = (e % 32) / 8, k = e % 8;
                    const int q = (h ? x->qs[32 * p + (e % 32)] >> 4 : x->qs[32 * p + (e % 32)] & 15);
                    const int hb = (x->qh[e % 32] >> (2 * p + h)) & 1;
                    uint8_t * byte = &o->qs[p * 256 + l * 64 + r * 8 + k];
                    *byte |= (uint8_t)(h ? q << 4 : q);
                    if (hb) o->qh[((p * 4 + l) * 2 + h) * 8 + r] |= (uint8_t)(1 << k);
                }
            }
            for (int i = 0; i < 64; i++) o->sc[i] = (uint8_t)((S[i] & 15) | ((M[i] & 15) << 4));
            for (int i = 0; i < 32; i++)
                o->sc[64 + i] = (uint8_t)((S[i] >> 4) | ((S[i + 32] >> 4) << 2) | ((M[i] >> 4) << 4) | ((M[i + 32] >> 4) << 6));
        }
}

static float h2f(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

// Reference over the repacked layout (activation: one block_q8_K row).
void anvil_gemv_q5_K_x8_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q5_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    for (int g = 0; g < nc / 8; g++)
        for (int r = 0; r < 8; r++) {
            float acc = 0;
            for (int b = 0; b < nb; b++) {
                const anvil_block_q5_Kx8 * x = X + (size_t)g * nb + b;
                int32_t isum = 0, imin = 0;
                for (int sub = 0; sub < 8; sub++) {
                    const int i = sub * 8 + r;
                    const int S = (x->sc[i] & 15) | (i < 32 ? (x->sc[64 + i] & 3) : ((x->sc[64 + i - 32] >> 2) & 3)) << 4;
                    const int M = (x->sc[i] >> 4) | (i < 32 ? ((x->sc[64 + i] >> 4) & 3) : ((x->sc[64 + i - 32] >> 6) & 3)) << 4;
                    int32_t d = 0;
                    for (int e = sub * 32; e < sub * 32 + 32; e++) {
                        const int p = e / 64, h = (e % 64) / 32, l = (e % 32) / 8, k = e % 8;
                        const uint8_t byte = x->qs[p * 256 + l * 64 + r * 8 + k];
                        const int q = (h ? byte >> 4 : byte & 15) | (((x->qh[((p * 4 + l) * 2 + h) * 8 + r] >> k) & 1) << 4);
                        d += q * Y[b].qs[e];
                    }
                    isum += d * S;
                    imin += (Y[b].bsums[2 * sub] + Y[b].bsums[2 * sub + 1]) * M;
                }
                acc += Y[b].d * (h2f(x->d[r]) * (float)isum - h2f(x->dmin[r]) * (float)imin);
            }
            s[g * 8 + r] = acc;
        }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)

typedef struct { float d[4]; int8_t qs[ANVIL_QK_K * 4]; int16_t bsums[ANVIL_QK_K / 4]; } q8_Kx4_t;  // ggml's block_q8_Kx4

static __m512i idx_sc[8], idx_ma, idx_mb;
static int tables_ready = 0;
static void build_tables(void) {
    // idx_sc[sub]: dword lane l <- byte sub*8 + l/2 (scale of row l/2), other bytes zeroed by mask.
    for (int sub = 0; sub < 8; sub++) {
        uint8_t t[64] = {0};
        for (int l = 0; l < 16; l++) t[4 * l] = (uint8_t)(sub * 8 + l / 2);
        memcpy(&idx_sc[sub], t, 64);
    }
    // Min words: lane 2r+j holds (M[2j][r], M[2j+1][r]) (a) and (M[4+2j][r], M[5+2j][r]) (b).
    uint8_t a[64] = {0}, bb[64] = {0};
    for (int l = 0; l < 16; l++) {
        const int r = l / 2, j = l & 1;
        a[4 * l] = (uint8_t)((2 * j) * 8 + r);      a[4 * l + 2] = (uint8_t)((2 * j + 1) * 8 + r);
        bb[4 * l] = (uint8_t)((4 + 2 * j) * 8 + r); bb[4 * l + 2] = (uint8_t)((5 + 2 * j) * 8 + r);
    }
    memcpy(&idx_ma, a, 64); memcpy(&idx_mb, bb, 64);
    __atomic_store_n(&tables_ready, 1, __ATOMIC_RELEASE);
}

static inline __attribute__((always_inline)) void unpack_sm(const anvil_block_q5_Kx8 * x, __m512i * S, __m512i * M) {
    const __m512i nib = _mm512_loadu_si512(x->sc);
    const __m512i H = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x->sc + 64)));
    const __m512i m4 = _mm512_set1_epi8(0x0F), m30 = _mm512_set1_epi8(0x30);
    const __m512i shl = _mm512_set_epi64(2, 2, 2, 2, 4, 4, 4, 4), shr = _mm512_set_epi64(2, 2, 2, 2, 0, 0, 0, 0);
    *S = _mm512_or_si512(_mm512_and_si512(nib, m4), _mm512_and_si512(_mm512_sllv_epi64(H, shl), m30));
    *M = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(nib, 4), m4), _mm512_and_si512(_mm512_srlv_epi64(H, shr), m30));
}

// Unsigned 5-bit codes for pair p, register l: lo (sub-block 2p), hi (2p+1).
static inline __attribute__((always_inline)) void decode(const anvil_block_q5_Kx8 * x, int p, int l, __m512i * lo, __m512i * hi) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), bit4 = _mm512_set1_epi8(0x10);
    const __m512i raw = _mm512_loadu_si512(x->qs + p * 256 + l * 64);
    uint64_t h[2]; memcpy(h, x->qh + (p * 4 + l) * 16, 16);
    const __m512i a = _mm512_and_si512(raw, m4), b = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
    *lo = _mm512_mask_add_epi8(a, h[0], a, bit4);
    *hi = _mm512_mask_add_epi8(b, h[1], b, bit4);
}

static inline __m512 dup8(const anvil_half * h) {
    const __m512i dup = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    return _mm512_permutexvar_ps(dup, _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)h))));
}
static inline void store_rows(float * s, __m512 f) {
    const __m512i pick = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512 t = _mm512_add_ps(f, _mm512_permute_ps(f, 0xB1));
    _mm256_storeu_ps(s, _mm512_castps512_ps256(_mm512_permutexvar_ps(pick, t)));
}

void anvil_gemv_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    if (!__atomic_load_n(&tables_ready, __ATOMIC_ACQUIRE)) build_tables();
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q5_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    const __mmask64 dmask = 0x1111111111111111ULL, wmask = 0x5555555555555555ULL;
    for (int g = 0; g < nc / 8; g++) {
        __m512 acc = _mm512_setzero_ps(), accm = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const anvil_block_q5_Kx8 * x = X + (size_t)g * nb + b;
            const anvil_block_q8_K * y = Y + b;
            __m512i S, M; unpack_sm(x, &S, &M);
            // mins
            const __m256i bsv = _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m128i bs8 = _mm256_cvtepi32_epi16(_mm256_madd_epi16(bsv, _mm256_set1_epi16(1)));
            __m512i imin = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_maskz_permutexvar_epi8(wmask, idx_ma, M), _mm512_set1_epi64(_mm_cvtsi128_si64(bs8)));
            imin = _mm512_dpwssd_epi32(imin, _mm512_maskz_permutexvar_epi8(wmask, idx_mb, M), _mm512_set1_epi64(_mm_extract_epi64(bs8, 1)));
            // main
            __m512i isum = _mm512_setzero_si512();
            for (int p = 0; p < 4; p++) {
                __m512i dlo = _mm512_setzero_si512(), dhi = _mm512_setzero_si512();
                for (int l = 0; l < 4; l++) {
                    __m512i lo, hi; decode(x, p, l, &lo, &hi);
                    int64_t alo, ahi;
                    memcpy(&alo, y->qs + 64 * p + 8 * l, 8); memcpy(&ahi, y->qs + 64 * p + 32 + 8 * l, 8);
                    dlo = _mm512_dpbusd_epi32(dlo, lo, _mm512_set1_epi64(alo));
                    dhi = _mm512_dpbusd_epi32(dhi, hi, _mm512_set1_epi64(ahi));
                }
                isum = _mm512_add_epi32(isum, _mm512_mullo_epi32(dlo, _mm512_maskz_permutexvar_epi8(dmask, idx_sc[2 * p], S)));
                isum = _mm512_add_epi32(isum, _mm512_mullo_epi32(dhi, _mm512_maskz_permutexvar_epi8(dmask, idx_sc[2 * p + 1], S)));
            }
            const __m512 yd = _mm512_set1_ps(y->d);
            acc  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(dup8(x->d), yd), acc);
            accm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(imin), _mm512_mul_ps(dup8(x->dmin), yd), accm);
        }
        store_rows(s + g * 8, _mm512_sub_ps(acc, accm));
    }
}

// R activation rows (R = 4, 8 or 16: 1, 2 or 4 block_q8_Kx4 groups) per pass over a weight group,
// so each decoded weight register feeds R rows.
static inline __attribute__((always_inline)) void gemm_rows(int R, int nb, float * s, size_t bs, const anvil_block_q5_Kx8 * X,
                                                              const q8_Kx4_t * A0, int nc) {
    const __mmask64 dmask = 0x1111111111111111ULL, wmask = 0x5555555555555555ULL;
    for (int g = 0; g < nc / 8; g++) {
        __m512 acc[16];
        for (int j = 0; j < R; j++) acc[j] = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const anvil_block_q5_Kx8 * x = X + (size_t)g * nb + b;
            const q8_Kx4_t * ab[4] = { A0 + b, A0 + nb + b, A0 + 2 * nb + b, A0 + 3 * nb + b };
            __m512i S, M; unpack_sm(x, &S, &M);
            const __m512 dv = dup8(x->d), mv = dup8(x->dmin);
            __m512 fsum[16];
            // mins first: fsum = -sum_sub M * bsum(sub) * dmin  (in units of the activation scale)
            {
                const __m512i Ma = _mm512_maskz_permutexvar_epi8(wmask, idx_ma, M);
                const __m512i Mb = _mm512_maskz_permutexvar_epi8(wmask, idx_mb, M);
                for (int j = 0; j < R; j++) {
                    const int16_t * bsm = ab[j >> 2]->bsums + (j & 3) * 4;
                    const __m128i g0 = _mm_loadl_epi64((const __m128i *)(bsm + 0));
                    const __m128i g1 = _mm_loadl_epi64((const __m128i *)(bsm + 16));
                    const __m128i g2 = _mm_loadl_epi64((const __m128i *)(bsm + 32));
                    const __m128i g3 = _mm_loadl_epi64((const __m128i *)(bsm + 48));
                    // 16-element groups g16 sit at bsums[(g16/4)*16 + row*4 + g16%4]; VPHADDW pairs them into sub-blocks 0..7.
                    const __m128i b8 = _mm_hadd_epi16(_mm_unpacklo_epi64(g0, g1), _mm_unpacklo_epi64(g2, g3));
                    __m512i imin = _mm512_dpwssd_epi32(_mm512_setzero_si512(), Ma, _mm512_set1_epi64(_mm_cvtsi128_si64(b8)));
                    imin = _mm512_dpwssd_epi32(imin, Mb, _mm512_set1_epi64(_mm_extract_epi64(b8, 1)));
                    fsum[j] = _mm512_mul_ps(_mm512_cvtepi32_ps(imin), _mm512_sub_ps(_mm512_setzero_ps(), mv));
                }
            }
            for (int p = 0; p < 4; p++) {
                // Float sub-block scales times the rows' super-block scale.
                const __m512 Wlo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(dmask, idx_sc[2 * p], S)), dv);
                const __m512 Whi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(dmask, idx_sc[2 * p + 1], S)), dv);
                __m512i lo[4], hi[4];
                for (int l = 0; l < 4; l++) decode(x, p, l, &lo[l], &hi[l]);
                for (int j = 0; j < R; j++) {
                    const int64_t * aq = (const int64_t *)ab[j >> 2]->qs;  // chunk (e/8)*4 + row: elements e..e+7
                    const int r = j & 3;
                    __m512i dlo = _mm512_setzero_si512(), dhi = _mm512_setzero_si512();
                    for (int l = 0; l < 4; l++) {
                        dlo = _mm512_dpbusd_epi32(dlo, lo[l], _mm512_set1_epi64(aq[(8 * p + l) * 4 + r]));
                        dhi = _mm512_dpbusd_epi32(dhi, hi[l], _mm512_set1_epi64(aq[(8 * p + 4 + l) * 4 + r]));
                    }
                    fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dlo), Wlo, fsum[j]);
                    fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dhi), Whi, fsum[j]);
                }
            }
            for (int j = 0; j < R; j++) acc[j] = _mm512_fmadd_ps(fsum[j], _mm512_set1_ps(ab[j >> 2]->d[j & 3]), acc[j]);
        }
        for (int j = 0; j < R; j++) store_rows(s + (size_t)j * bs + g * 8, acc[j]);
    }
}

void anvil_gemm_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (!__atomic_load_n(&tables_ready, __ATOMIC_ACQUIRE)) build_tables();
    const int nb = n / ANVIL_QK_K;
    const q8_Kx4_t * A = vy;
    const anvil_block_q5_Kx8 * X = vx;
    // Cache blocking: an activation tile (up to 64 rows, about 512 KB) stays in L2 while the
    // weights stream past in tiles of about 256 KB; each weight tile is reused by every row of the
    // activation tile, so weights are read nr / 64 times instead of nr / 16 times.
    const size_t arow = sizeof(q8_Kx4_t) * nb / 4;
    int Ta = (int)((512 * 1024) / arow) & ~15;
    if (Ta < 16) Ta = 16;
    if (Ta > 64) Ta = 64;
    int T = (int)((256 * 1024) / ((size_t)nb * sizeof(anvil_block_q5_Kx8))) * 8;  // rows (8 per block group)
    if (T < 8) T = 8;
    for (int y0 = 0; y0 < nr; y0 += Ta) {
        const int yend = nr - y0 < Ta ? nr : y0 + Ta;
        for (int g0 = 0; g0 < nc; g0 += T) {
            const int tn = nc - g0 < T ? nc - g0 : T;
            const anvil_block_q5_Kx8 * Xt = X + (size_t)(g0 / 8) * nb;
            int y = y0;
            for (; y + 16 <= yend; y += 16) gemm_rows(16, nb, s + (size_t)y * bs + g0, bs, Xt, A + (size_t)(y / 4) * nb, tn);
            for (; y + 8 <= yend; y += 8)   gemm_rows(8,  nb, s + (size_t)y * bs + g0, bs, Xt, A + (size_t)(y / 4) * nb, tn);
            for (; y + 4 <= yend; y += 4)   gemm_rows(4,  nb, s + (size_t)y * bs + g0, bs, Xt, A + (size_t)(y / 4) * nb, tn);
        }
    }
}
#else
void anvil_gemv_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { anvil_gemv_q5_K_x8_ref(n, s, bs, vx, vy, nr, nc); }
void anvil_gemm_q5_K_x8_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) { (void)n; (void)s; (void)bs; (void)vx; (void)vy; (void)nr; (void)nc; }
#endif
