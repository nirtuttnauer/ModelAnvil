// ModelAnvil experimental attention kernels (memory and attention group).
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ANVIL_ATTN_MAX_G 8    // query heads per KV head
#define ANVIL_ATTN_MAX_D 128  // head size

// Grouped-query decode attention over KV positions [ic0, ic1) for the G query
// heads that share one F16 KV head. q: G rows of D floats (stride q_stride
// floats). k, v: F16 rows (stride in bytes). mask: F16 additive mask indexed by
// KV position (may be NULL). Writes per head [M, S, acc[D]] (unnormalized
// flash-attention partials) at out + g*out_stride, continuing from the
// partials already there (call anvil_attn_partials_init first).
int  anvil_attn_decode_f16_supported(int G, int D);
void anvil_attn_partials_init(int G, int D, float * out, size_t out_stride);
void anvil_attn_decode_f16(int G, int D,
                           const float * q, size_t q_stride,
                           const uint16_t * k, size_t k_stride,
                           const uint16_t * v, size_t v_stride,
                           const uint16_t * mask, int64_t ic0, int64_t ic1, float scale,
                           float * out, size_t out_stride);

// Same, with the KV cache in F16 (ANVIL_KV_F16) or Q8_0 (ANVIL_KV_Q8_0: per 32
// values one fp16 scale and 32 int8, the ggml block_q8_0 layout).
#define ANVIL_KV_F16  0
#define ANVIL_KV_Q8_0 1
void anvil_attn_decode(int kv_type, int G, int D,
                       const float * q, size_t q_stride,
                       const void * k, size_t k_stride,
                       const void * v, size_t v_stride,
                       const uint16_t * mask, int64_t ic0, int64_t ic1, float scale,
                       float * out, size_t out_stride);

#ifdef __cplusplus
}
#endif
