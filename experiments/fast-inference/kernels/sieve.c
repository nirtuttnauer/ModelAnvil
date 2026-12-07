// Sieve v3: quad-major layout (each quad column = one contiguous N*2-byte run,
// so a skipped quad is a whole skipped page-sized region the hardware
// prefetcher never touches) + register accumulation per 128-output tile.
// Layout per block b of 32 inputs: N fp16 scales, then 8 quads x (N*2 bytes);
// inside a quad, per 32 outputs a 64-byte chunk: byte 4j+t = output j (low
// nibble) / j+16 (high nibble) for input 4*quad+t, stored as q+8.
#include "sieve.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline size_t block_bytes(int N) { return (size_t)N * 2 * 9; }
size_t sieve_bytes(int N, int K) { return (size_t)(K / 32) * block_bytes(N); }
static uint16_t f2h(float f) { return (uint16_t)_cvtss_sh(f, 0); }
static float h2f(uint16_t h) { return _cvtsh_ss(h); }
static inline float quad_max(const float * xq) { return fmaxf(fmaxf(fabsf(xq[0]), fabsf(xq[1])), fmaxf(fabsf(xq[2]), fabsf(xq[3]))); }

void sieve_quantize(const float * W, int N, int K, sieve_matrix * out) {
    out->N = N; out->K = K;
    out->data = aligned_alloc(64, sieve_bytes(N, K));
    memset(out->data, 0, sieve_bytes(N, K));
    for (int b = 0; b < K / 32; b++) {
        uint8_t * blk = out->data + (size_t)b * block_bytes(N);
        for (int o = 0; o < N; o++) {
            const float * w = W + (size_t)o * K + b * 32;
            float amax = 0, mx = 0;
            for (int i = 0; i < 32; i++) if (fabsf(w[i]) > amax) { amax = fabsf(w[i]); mx = w[i]; }
            const float dd = mx / -8.0f, id = dd ? 1.0f / dd : 0;
            ((uint16_t *)blk)[o] = f2h(dd);
            for (int i = 0; i < 32; i++) {
                int v = (int)(w[i] * id + 8.5f); v = v < 0 ? 0 : v > 15 ? 15 : v;
                const int j = o % 32;
                uint8_t * p = blk + (size_t)N * 2 * (1 + i / 4) + (o / 32) * 64 + 4 * (j % 16) + (i % 4);
                *p = j < 16 ? (uint8_t)((*p & 0xF0) | v) : (uint8_t)((*p & 0x0F) | (v << 4));
            }
        }
    }
}

void sieve_gemv_ref(const sieve_matrix * m, const float * x, float thresh, float * y) {
    const int N = m->N;
    for (int o = 0; o < N; o++) {
        double s = 0;
        for (int b = 0; b < m->K / 32; b++) {
            const uint8_t * blk = m->data + (size_t)b * block_bytes(N);
            const float d = h2f(((const uint16_t *)blk)[o]);
            const int j = o % 32;
            for (int i = 0; i < 32; i++) {
                if (quad_max(x + b * 32 + (i / 4) * 4) < thresh) continue;
                uint8_t byte = blk[(size_t)N * 2 * (1 + i / 4) + (o / 32) * 64 + 4 * (j % 16) + (i % 4)];
                s += d * ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * x[b * 32 + i];
            }
        }
        y[o] = (float)s;
    }
}

int sieve_gemv(const sieve_matrix * m, const float * x, float thresh, float * y, int32_t * scratch) {
    (void)scratch;
    const int N = m->N, K = m->K, NB = K / 32;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    int nread = 0;
    for (int o = 0; o < N; o += 16) _mm512_storeu_ps(y + o, _mm512_setzero_ps());
    for (int b = 0; b < NB; b++) {
        const float * xb = x + b * 32;
        int sel[8], ns = 0; float amax = 0;
        for (int q = 0; q < 8; q++) { float mx = quad_max(xb + 4 * q); if (mx >= thresh && mx > 0) { sel[ns++] = q; if (mx > amax) amax = mx; } }
        if (!ns) continue;
        nread += ns;
        const float ix = amax ? 127.0f / amax : 0;
        int32_t xv[8], sum = 0;
        for (int s = 0; s < ns; s++) {
            int8_t v[4];
            for (int t = 0; t < 4; t++) { int iv = (int)lrintf(xb[sel[s] * 4 + t] * ix); v[t] = (int8_t)iv; sum += iv; }
            memcpy(&xv[s], v, 4);
        }
        const uint8_t * blk = m->data + (size_t)b * block_bytes(N);
        const uint16_t * d = (const uint16_t *)blk;
        const uint8_t * qp[8];
        __m512i xb4[8];
        for (int s = 0; s < ns; s++) { qp[s] = blk + (size_t)N * 2 * (1 + sel[s]); xb4[s] = _mm512_set1_epi32(xv[s]); }
        const __m512i ov = _mm512_set1_epi32(8 * sum);
        const __m512 sv = _mm512_set1_ps(amax / 127.0f);
        for (int T = 0; T < N; T += 128) {
            __m512i a[8];
            for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_si512();
            for (int s = 0; s < ns; s++) {
                const uint8_t * qq = qp[s] + T * 2;
                for (int c = 0; c < 4; c++) {
                    const __m512i raw = _mm512_load_si512(qq + c * 64);
                    a[2*c]   = _mm512_dpbusd_epi32(a[2*c],   _mm512_and_si512(raw, m4), xb4[s]);
                    a[2*c+1] = _mm512_dpbusd_epi32(a[2*c+1], _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4), xb4[s]);
                }
            }
            for (int k = 0; k < 8; k++) {
                const __m512 dv = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(d + T + 16 * k))), sv);
                _mm512_storeu_ps(y + T + 16 * k, _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(_mm512_sub_epi32(a[k], ov)), _mm512_loadu_ps(y + T + 16 * k)));
            }
        }
    }
    return nread;
}
