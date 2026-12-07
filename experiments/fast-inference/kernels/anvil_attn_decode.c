// ModelAnvil experimental: grouped-query flash-decoding attention for one query
// token, F16 K/V cache, AVX-512F. Opt-in via MODELANVIL_EXPERIMENTAL_KERNELS=1.
//
// Stock ggml walks the KV cache once per query head with a scalar online
// softmax (one expf and one branch per key). With grouped-query attention
// (e.g. 32 query heads over 8 KV heads) that reads every K and V row G times.
// This kernel processes all G query heads that share a KV head together:
//   1. 16 keys at a time, each K row is loaded once and dotted with G queries,
//   2. scores are reduced to one vector per head and the softmax runs 16 keys
//      wide with a vector exp (one rescale per block, not per key),
//   3. each V row is loaded once and accumulated into G outputs.
// The kernel resumes from the partials already in out (start them at
// M=-inf, S=0, acc=0 with anvil_attn_partials_init), so a caller can walk the
// KV cache in short position blocks across all KV heads: llama.cpp interleaves
// heads within a position, so this keeps memory access sequential.
// It writes unnormalized partials [M, S, acc[D]] per head, so ggml's split-KV
// reduction (threads own KV chunks, flash-decoding) combines them unchanged.
#include "anvil_attn.h"
#include <math.h>
#include <string.h>

#if defined(__AVX512F__)
#include <immintrin.h>

// exp(x) for x <= 0 (softmax inputs after subtracting the max); exact 0 below -87.
static inline __m512 anvil_exp_neg(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(1.44269504089f);
    const __mmask16 tiny = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.0f), _CMP_LT_OQ);
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 t = _mm512_mul_ps(x, log2e);
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n); // [-0.5, 0.5]
    // 2^f, degree-6 minimax-ish (Taylor of e^(f ln2)), rel err ~2e-7 on [-0.5, 0.5]
    __m512 p = _mm512_set1_ps(1.5403530e-4f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.3333558e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504109e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022651e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_maskz_scalef_ps(~tiny, p, n);
}

// lane i of the result = horizontal sum of v[i] (16 vectors in, 1 out).
// Each level halves the partials per source and doubles the sources per vector.
static const int32_t anvil_r16_idx[4][2][16] __attribute__((aligned(64))) = {
    {{0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23}, {8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31}},
    {{0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27}, {4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31}},
    {{0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29}, {2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31}},
    {{0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30}, {1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31}}
};
static inline __m512 anvil_reduce16(__m512 v[16]) {
    int nvec = 16;
    for (int l = 0; l < 4; l++) {
        const __m512i ilo = _mm512_load_si512(anvil_r16_idx[l][0]), ihi = _mm512_load_si512(anvil_r16_idx[l][1]);
        for (int i = 0; i < nvec / 2; i++)
            v[i] = _mm512_add_ps(_mm512_permutex2var_ps(v[2 * i], ilo, v[2 * i + 1]),
                                 _mm512_permutex2var_ps(v[2 * i], ihi, v[2 * i + 1]));
        nvec /= 2;
    }
    return v[0];
}

void anvil_attn_partials_init(int G, int D, float * out, size_t out_stride) {
    for (int g = 0; g < G; g++) {
        float * o = out + g * out_stride;
        o[0] = -INFINITY; o[1] = 0.0f;
        memset(o + 2, 0, D * sizeof(float));
    }
}

int anvil_attn_decode_f16_supported(int G, int D) {
    return G >= 1 && G <= ANVIL_ATTN_MAX_G && D % 16 == 0 && D <= ANVIL_ATTN_MAX_D;
}

// Core, inlined per (G, DB) so accumulators stay in registers.
// 16 values of a K/V row as f32: F16 rows, or Q8_0 rows (blocks of fp16 d + 32 int8).
static inline __attribute__((always_inline)) __m512 anvil_load16(const void * row, int d, const int q8) {
    if (!q8) return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const uint16_t *)row + d * 16)));
    const char * blk = (const char *)row + (d >> 1) * 34;
    uint16_t hd; memcpy(&hd, blk, 2);
    const __m512 x = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(blk + 2 + (d & 1) * 16))));
    return _mm512_mul_ps(x, _mm512_set1_ps(_cvtsh_ss(hd)));
}

#ifndef ANVIL_ATTN_PF
#define ANVIL_ATTN_PF 16 // rows ahead to prefetch (both cache lines of a head's row)
#endif

static inline __attribute__((always_inline)) void anvil_attn_core(const int G, const int DB, const int q8,
        const float * q, size_t q_stride, const void * k, size_t k_stride,
        const void * v, size_t v_stride, const uint16_t * mask, int64_t ic0, int64_t ic1,
        float scale, float * out, size_t out_stride) {
    __m512 Q[ANVIL_ATTN_MAX_G][ANVIL_ATTN_MAX_D / 16];
    for (int g = 0; g < G; g++)
        for (int d = 0; d < DB; d++)
            Q[g][d] = _mm512_mul_ps(_mm512_loadu_ps(q + g * q_stride + d * 16), _mm512_set1_ps(scale));
    __m512 acc[ANVIL_ATTN_MAX_G][ANVIL_ATTN_MAX_D / 16];
    float M[ANVIL_ATTN_MAX_G], S[ANVIL_ATTN_MAX_G];
    for (int g = 0; g < G; g++) { // resume from the running partials in out
        const float * o = out + g * out_stride;
        M[g] = o[0]; S[g] = o[1];
        for (int d = 0; d < DB; d++) acc[g][d] = _mm512_loadu_ps(o + 2 + d * 16);
    }
    const size_t row_bytes = q8 ? (size_t)DB / 2 * 34 : (size_t)DB * 32;
    float Kf[16][ANVIL_ATTN_MAX_D] __attribute__((aligned(64)));
    float P[ANVIL_ATTN_MAX_G][16] __attribute__((aligned(64)));
    for (int64_t c0 = ic0; c0 < ic1; c0 += 16) {
        const int nk = (int)(ic1 - c0 < 16 ? ic1 - c0 : 16);
        const __mmask16 live = (__mmask16)((1u << nk) - 1);
        __m512 mv = _mm512_setzero_ps();
        if (mask) {
            mv = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(live, mask + c0));
            const __mmask16 ok = _mm512_mask_cmp_ps_mask(live, mv, _mm512_set1_ps(-INFINITY), _CMP_NEQ_OQ);
            if (!ok) continue; // fully masked block (padding past the current position)
        }
        // K block to f32 once (L1 scratch), prefetch the next block
        for (int j = 0; j < 16; j++) {
            if (j < nk) {
                const char * kr = (const char *)k + (size_t)(c0 + j) * k_stride;
                const char * kp = kr + ANVIL_ATTN_PF * k_stride;
                _mm_prefetch(kp, _MM_HINT_T0); _mm_prefetch(kp + row_bytes - 1, _MM_HINT_T0);
                for (int d = 0; d < DB; d++) _mm512_store_ps(&Kf[j][d * 16], anvil_load16(kr, d, q8));
            } else {
                for (int d = 0; d < DB; d++) _mm512_store_ps(&Kf[j][d * 16], _mm512_setzero_ps());
            }
        }
        for (int g = 0; g < G; g++) {
            __m512 part[16];
            for (int j = 0; j < 16; j++) {
                __m512 t = _mm512_mul_ps(Q[g][0], _mm512_load_ps(&Kf[j][0]));
                for (int d = 1; d < DB; d++) t = _mm512_fmadd_ps(Q[g][d], _mm512_load_ps(&Kf[j][d * 16]), t);
                part[j] = t;
            }
            __m512 s = _mm512_add_ps(anvil_reduce16(part), mv);
            s = _mm512_mask_blend_ps(live, _mm512_set1_ps(-INFINITY), s);
            const float bmax = _mm512_reduce_max_ps(s);
            if (bmax > M[g]) {
                const float ms = expf(M[g] - bmax); // 0 when M was -inf
                const __m512 msv = _mm512_set1_ps(ms);
                for (int d = 0; d < DB; d++) acc[g][d] = _mm512_mul_ps(acc[g][d], msv);
                S[g] *= ms;
                M[g] = bmax;
            }
            const __m512 p = anvil_exp_neg(_mm512_sub_ps(s, _mm512_set1_ps(M[g])));
            S[g] += _mm512_reduce_add_ps(p);
            _mm512_store_ps(P[g], p);
        }
        // values: each V row once, into G register accumulators
        for (int j = 0; j < nk; j++) {
            const char * vr = (const char *)v + (size_t)(c0 + j) * v_stride;
            const char * vp = vr + ANVIL_ATTN_PF * v_stride;
            _mm_prefetch(vp, _MM_HINT_T0); _mm_prefetch(vp + row_bytes - 1, _MM_HINT_T0);
            __m512 V[ANVIL_ATTN_MAX_D / 16];
            for (int d = 0; d < DB; d++) V[d] = anvil_load16(vr, d, q8);
            for (int g = 0; g < G; g++) {
                const __m512 pw = _mm512_set1_ps(P[g][j]);
                for (int d = 0; d < DB; d++) acc[g][d] = _mm512_fmadd_ps(pw, V[d], acc[g][d]);
            }
        }
    }
    for (int g = 0; g < G; g++) {
        float * o = out + g * out_stride;
        o[0] = M[g]; o[1] = S[g];
        for (int d = 0; d < DB; d++) _mm512_storeu_ps(o + 2 + d * 16, acc[g][d]);
    }
}

typedef void (*anvil_attn_fn)(const float *, size_t, const void *, size_t, const void *, size_t,
                              const uint16_t *, int64_t, int64_t, float, float *, size_t);
#define ANVIL_ATTN_SPEC(G_, DB_, Q8_) \
    static void anvil_attn_g##G_##_d##DB_##_q##Q8_(const float * q, size_t qs, const void * k, size_t ks, \
        const void * v, size_t vs, const uint16_t * m, int64_t a, int64_t b, float sc, float * o, size_t os) { \
        anvil_attn_core(G_, DB_, Q8_, q, qs, k, ks, v, vs, m, a, b, sc, o, os); }
#define ANVIL_ATTN_SPEC_ALL(Q8_) \
    ANVIL_ATTN_SPEC(1, 4, Q8_) ANVIL_ATTN_SPEC(2, 4, Q8_) ANVIL_ATTN_SPEC(4, 4, Q8_) ANVIL_ATTN_SPEC(8, 4, Q8_) \
    ANVIL_ATTN_SPEC(1, 8, Q8_) ANVIL_ATTN_SPEC(2, 8, Q8_) ANVIL_ATTN_SPEC(4, 8, Q8_) ANVIL_ATTN_SPEC(8, 8, Q8_)
ANVIL_ATTN_SPEC_ALL(0) ANVIL_ATTN_SPEC_ALL(1)
#define ANVIL_PICK(Q8_) \
    (D == 64  ? (G == 1 ? anvil_attn_g1_d4_q##Q8_ : G == 2 ? anvil_attn_g2_d4_q##Q8_ : G == 4 ? anvil_attn_g4_d4_q##Q8_ : G == 8 ? anvil_attn_g8_d4_q##Q8_ : 0) : \
     D == 128 ? (G == 1 ? anvil_attn_g1_d8_q##Q8_ : G == 2 ? anvil_attn_g2_d8_q##Q8_ : G == 4 ? anvil_attn_g4_d8_q##Q8_ : G == 8 ? anvil_attn_g8_d8_q##Q8_ : 0) : 0)

void anvil_attn_decode(int kv_type, int G, int D,
                       const float * q, size_t q_stride,
                       const void * k, size_t k_stride,
                       const void * v, size_t v_stride,
                       const uint16_t * mask, int64_t ic0, int64_t ic1, float scale,
                       float * out, size_t out_stride) {
    anvil_attn_fn f = kv_type == ANVIL_KV_Q8_0 ? ANVIL_PICK(1) : ANVIL_PICK(0);
    if (f) { f(q, q_stride, k, k_stride, v, v_stride, mask, ic0, ic1, scale, out, out_stride); return; }
    if (kv_type == ANVIL_KV_Q8_0) anvil_attn_core(G, D / 16, 1, q, q_stride, k, k_stride, v, v_stride, mask, ic0, ic1, scale, out, out_stride);
    else                          anvil_attn_core(G, D / 16, 0, q, q_stride, k, k_stride, v, v_stride, mask, ic0, ic1, scale, out, out_stride);
}

void anvil_attn_decode_f16(int G, int D, const float * q, size_t q_stride, const uint16_t * k, size_t k_stride,
                           const uint16_t * v, size_t v_stride, const uint16_t * mask, int64_t ic0, int64_t ic1,
                           float scale, float * out, size_t out_stride) {
    anvil_attn_decode(ANVIL_KV_F16, G, D, q, q_stride, k, k_stride, v, v_stride, mask, ic0, ic1, scale, out, out_stride);
}
#else
int anvil_attn_decode_f16_supported(int G, int D) { (void)G; (void)D; return 0; }
void anvil_attn_partials_init(int G, int D, float * out, size_t out_stride) { (void)G; (void)D; (void)out; (void)out_stride; }
void anvil_attn_decode(int kv_type, int G, int D, const float * q, size_t q_stride, const void * k, size_t k_stride,
                       const void * v, size_t v_stride, const uint16_t * mask, int64_t ic0, int64_t ic1,
                       float scale, float * out, size_t out_stride) {
    (void)kv_type; (void)G; (void)D; (void)q; (void)q_stride; (void)k; (void)k_stride; (void)v; (void)v_stride;
    (void)mask; (void)ic0; (void)ic1; (void)scale; (void)out; (void)out_stride;
}
void anvil_attn_decode_f16(int G, int D, const float * q, size_t q_stride, const uint16_t * k, size_t k_stride,
                           const uint16_t * v, size_t v_stride, const uint16_t * mask, int64_t ic0, int64_t ic1,
                           float scale, float * out, size_t out_stride) {
    (void)G; (void)D; (void)q; (void)q_stride; (void)k; (void)k_stride; (void)v; (void)v_stride;
    (void)mask; (void)ic0; (void)ic1; (void)scale; (void)out; (void)out_stride;
}
#endif
