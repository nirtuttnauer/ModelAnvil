// Portable scalar reference: the ground truth for correctness tests.
#include "anvil_kernels.h"
#include <string.h>

static float h2f(anvil_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (man << 13); }
    else { f = sign | ((exp + 112) << 23) | (man << 13); }
    float out; memcpy(&out, &f, 4); return out;
}

// Decode the 12-byte chunk for one sub-block: 6-bit scales and mins of 8 columns.
static void decode_chunk(const uint8_t * b, uint8_t sc[8], uint8_t mn[8]) {
    for (int j = 0; j < 4; j++) {
        sc[j] = b[j] & 63;
        mn[j] = b[4 + j] & 63;
        sc[4 + j] = (b[8 + j] & 15) | ((b[j] >> 6) << 4);
        mn[4 + j] = (b[8 + j] >> 4) | ((b[4 + j] >> 6) << 4);
    }
}

static void gemv_q4_K_ref(int bl, int n, float * s, const void * vx, const void * vy, int nc) {
    const int nb = n / ANVIL_QK_K;
    const anvil_block_q4_Kx8 * X = vx;
    const anvil_block_q8_K * Y = vy;
    for (int g = 0; g < nc / 8; g++) {
        float acc[8] = {0};
        for (int b = 0; b < nb; b++) {
            const anvil_block_q4_Kx8 * x = X + (size_t)g * nb + b;
            const anvil_block_q8_K * y = Y + b;
            int32_t isum[8] = {0}, imin[8] = {0};
            for (int sub = 0; sub < 8; sub++) {
                uint8_t sc[8], mn[8];
                decode_chunk(x->scales + 12 * sub, sc, mn);
                const int sb = sub / 2, hi = sub % 2;
                for (int c = 0; c < 8; c++) {
                    int32_t dot = 0;
                    for (int k = 0; k < 32; k++) {
                        // byte for element k of sub-block: group k/bl, column c, offset k%bl (bl = interleave 8 or 4)
                        uint8_t byte = x->qs[sb * 256 + (k / bl) * 8 * bl + c * bl + (k % bl)];
                        int q = hi ? (byte >> 4) : (byte & 15);
                        dot += q * y->qs[sub * 32 + k];
                    }
                    isum[c] += dot * sc[c];
                    imin[c] += (y->bsums[2 * sub] + y->bsums[2 * sub + 1]) * mn[c];
                }
            }
            for (int c = 0; c < 8; c++) {
                acc[c] += y->d * (h2f(x->d[c]) * isum[c] - h2f(x->dmin[c]) * imin[c]);
            }
        }
        for (int c = 0; c < 8; c++) s[g * 8 + c] = acc[c];
    }
}

void anvil_gemv_q4_K_8x8_q8_K_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    gemv_q4_K_ref(8, n, s, vx, vy, nc);
}

void anvil_gemv_q4_K_8x4_q8_K_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (void)bs; (void)nr;
    gemv_q4_K_ref(4, n, s, vx, vy, nc);
}
