// Repack 8 Q4_K rows into block_q4_Kx8 (same algorithm as ggml repack.cpp).
#include "anvil_kernels.h"
#include <string.h>
typedef struct { anvil_half d, dmin; uint8_t scales[12]; uint8_t qs[128]; } blk_q4_K;
void anvil_repack_q4_K_8xN(const void * src, void * dst, int nrows, int n, int bl) {
    const int nb = n / ANVIL_QK_K;
    const blk_q4_K * in = src;
    anvil_block_q4_Kx8 * out = dst;
    for (int r = 0; r < nrows; r += 8) {
        for (int b = 0; b < nb; b++) {
            const blk_q4_K * x[8];
            for (int i = 0; i < 8; i++) x[i] = in + (size_t)(r + i) * nb + b;
            anvil_block_q4_Kx8 * o = out + (size_t)(r / 8) * nb + b;
            for (int i = 0; i < 8; i++) { o->d[i] = x[i]->d; o->dmin[i] = x[i]->dmin; }
            for (int i = 0; i < 1024 / bl; i++) memcpy(o->qs + i * bl, x[i % 8]->qs + (i / 8) * bl, bl);
            uint8_t s[8], m[8];
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 8; j++) { s[j] = x[j]->scales[i] & 63; m[j] = x[j]->scales[i + 4] & 63; }
                for (int j = 0; j < 4; j++) {
                    o->scales[i*12 + j]     = (s[j] & 63) + ((s[j+4] & 48) << 2);
                    o->scales[i*12 + 4 + j] = (m[j] & 63) + ((m[j+4] & 48) << 2);
                    o->scales[i*12 + 8 + j] = (s[j+4] & 15) + ((m[j+4] & 15) << 4);
                }
            }
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 8; j++) {
                    s[j] = ((x[j]->scales[i] & 192) >> 2) | (x[j]->scales[i+8] & 15);
                    m[j] = ((x[j]->scales[i+4] & 192) >> 2) | ((x[j]->scales[i+8] & 240) >> 4);
                }
                for (int j = 0; j < 4; j++) {
                    o->scales[48 + i*12 + j]     = (s[j] & 63) + ((s[j+4] & 48) << 2);
                    o->scales[48 + i*12 + 4 + j] = (m[j] & 63) + ((m[j+4] & 48) << 2);
                    o->scales[48 + i*12 + 8 + j] = (s[j+4] & 15) + ((m[j+4] & 15) << 4);
                }
            }
        }
    }
}
void anvil_repack_q4_K_8x8(const void * src, void * dst, int nrows, int n) { anvil_repack_q4_K_8xN(src, dst, nrows, n, 8); }
