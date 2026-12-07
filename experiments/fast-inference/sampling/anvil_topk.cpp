// Fused top-k over raw logits: one streaming pass with an AVX-512 "anything above the current k-th best?"
// test per 16 logits; the rare hits go into a k-entry min-heap. Replaces writing n_vocab 12-byte candidates
// and partially sorting them, which is what llama.cpp's CPU sampler does for every generated token.
#include "anvil_topk.h"
#include <algorithm>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
struct heap {
    float v[256]; int32_t id[256]; int n = 0, k = 0;
    // min-heap on (value); the root is the k-th best so far
    void sift_down(int i) {
        for (;;) {
            int l = 2 * i + 1, r = l + 1, m = i;
            if (l < n && v[l] < v[m]) m = l;
            if (r < n && v[r] < v[m]) m = r;
            if (m == i) return;
            std::swap(v[i], v[m]); std::swap(id[i], id[m]); i = m;
        }
    }
    void push(float x, int32_t t) {
        int i = n++; v[i] = x; id[i] = t;
        while (i > 0) { int p = (i - 1) / 2; if (v[p] <= v[i]) break; std::swap(v[p], v[i]); std::swap(id[p], id[i]); i = p; }
    }
    void offer(float x, int32_t t) {
        if (n < k) { push(x, t); return; }
        if (x > v[0]) { v[0] = x; id[0] = t; sift_down(0); }
    }
};
}

size_t anvil_topk_logits(const float * logits, size_t n, int k, llama_token_data * out) {
    if (k <= 0 || n == 0) return 0;
    if ((size_t) k > n) k = (int) n;
    if (k > 256) k = 256;
    heap h; h.k = k;
    size_t i = 0;
    for (; i < (size_t) k; ++i) h.offer(logits[i], (int32_t) i);
#if defined(__AVX512F__)
    // align to the next multiple of 16 with scalar offers
    for (; i < n && (i & 15); ++i) h.offer(logits[i], (int32_t) i);
    __m512 thr = _mm512_set1_ps(h.v[0]);
    for (; i + 64 <= n; i += 64) {
        __m512 a = _mm512_loadu_ps(logits + i), b = _mm512_loadu_ps(logits + i + 16);
        __m512 c = _mm512_loadu_ps(logits + i + 32), d = _mm512_loadu_ps(logits + i + 48);
        __mmask16 ma = _mm512_cmp_ps_mask(a, thr, _CMP_GT_OQ), mb = _mm512_cmp_ps_mask(b, thr, _CMP_GT_OQ);
        __mmask16 mc = _mm512_cmp_ps_mask(c, thr, _CMP_GT_OQ), md = _mm512_cmp_ps_mask(d, thr, _CMP_GT_OQ);
        if (__builtin_expect((ma | mb | mc | md) != 0, 0)) {
            uint64_t m = (uint64_t) ma | ((uint64_t) mb << 16) | ((uint64_t) mc << 32) | ((uint64_t) md << 48);
            while (m) {
                int j = __builtin_ctzll(m); m &= m - 1;
                h.offer(logits[i + j], (int32_t) (i + j));   // in index order, as the scalar loop would
            }
            thr = _mm512_set1_ps(h.v[0]);
        }
    }
#endif
    for (; i < n; ++i) h.offer(logits[i], (int32_t) i);
    // heap -> descending order; equal logits ordered by token id
    int m = h.n;
    for (int j = 0; j < m; ++j) out[j] = llama_token_data{h.id[j], h.v[j], 0.0f};
    std::sort(out, out + m, [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    return (size_t) m;
}
