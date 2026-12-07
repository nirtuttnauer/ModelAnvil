// Fused top-k selection over raw logits (idea 43). Fills out[0..k) with the k largest logits, sorted in
// descending order, as llama.cpp's set_logits copy + top-k partial sort would. Exact float ties at the k-th
// place may keep a different (equal-logit) token than std::partial_sort, which leaves ties unordered.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif
// Returns the number of entries written (min(k, n)). k must be <= 256.
size_t anvil_topk_logits(const float * logits, size_t n, int k, llama_token_data * out);
#ifdef __cplusplus
}
#endif
