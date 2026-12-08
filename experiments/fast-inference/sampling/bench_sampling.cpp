// Per-token CPU sampling cost: llama.cpp's path (copy n_vocab candidates + default sampler chain) vs the fused
// top-k selection feeding the same chain. Checks that both pick the same token for every step.
// usage: bench_sampling VOCAB TEMP [STEPS]
#include "anvil_topk.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static llama_sampler * chain(int n_vocab, float temp, uint32_t seed) {
    auto * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
    // common_params_sampling defaults, in common's order (DRY is a no-op at multiplier 0 and needs a vocab)
    llama_sampler_chain_add(c, llama_sampler_init_penalties(n_vocab, 64, 1.0f, 0.0f, 0.0f));
    llama_sampler_chain_add(c, llama_sampler_init_top_n_sigma(-1.0f));
    llama_sampler_chain_add(c, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(c, llama_sampler_init_typical(1.0f, 0));
    llama_sampler_chain_add(c, llama_sampler_init_top_p(0.95f, 0));
    llama_sampler_chain_add(c, llama_sampler_init_min_p(0.05f, 0));
    llama_sampler_chain_add(c, llama_sampler_init_xtc(0.0f, 0.1f, 0, seed));
    llama_sampler_chain_add(c, llama_sampler_init_temp_ext(temp, 0.0f, 1.0f));
    llama_sampler_chain_add(c, temp == 0.0f ? llama_sampler_init_greedy() : llama_sampler_init_dist(seed));
    return c;
}

int main(int argc, char ** argv) {
    int n_vocab = argc > 1 ? atoi(argv[1]) : 49152;
    float temp = argc > 2 ? atof(argv[2]) : 0.8f;
    int steps = argc > 3 ? atoi(argv[3]) : 2000;
    std::mt19937 rng(1);
    // logits: Gaussian background plus a shifting peaked head, like an LM's (a few likely tokens)
    std::normal_distribution<float> g(0.0f, 2.5f);
    std::vector<std::vector<float>> L(16, std::vector<float>(n_vocab));
    for (int s = 0; s < 16; ++s) {
        for (auto & x : L[s]) x = g(rng);
        for (int j = 0; j < 8; ++j) L[s][rng() % n_vocab] += 8.0f + 2.0f * j;
    }
    auto * a = chain(n_vocab, temp, 7), * b = chain(n_vocab, temp, 7);
    std::vector<llama_token_data> cur(n_vocab), top(256);
    double ta = 0, tb = 0; int diff = 0;
    for (int it = 0; it < steps; ++it) {
        const float * lg = L[it % 16].data();
        auto t0 = std::chrono::steady_clock::now();
        cur.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) cur[i] = llama_token_data{i, lg[i], 0.0f};
        llama_token_data_array pa{cur.data(), cur.size(), -1, false};
        llama_sampler_apply(a, &pa);
        llama_token ida = pa.data[pa.selected].id;
        auto t1 = std::chrono::steady_clock::now();
        size_t m = anvil_topk_logits(lg, n_vocab, 40, top.data());
        llama_token_data_array pb{top.data(), m, -1, true};
        llama_sampler_apply(b, &pb);
        llama_token idb = pb.data[pb.selected].id;
        auto t2 = std::chrono::steady_clock::now();
        ta += std::chrono::duration<double, std::micro>(t1 - t0).count();
        tb += std::chrono::duration<double, std::micro>(t2 - t1).count();
        diff += ida != idb;
    }
    printf("vocab %6d temp %.2f: llama.cpp %7.1f us/token  fused %6.1f us/token  (%.1fx)  token mismatches %d/%d\n",
           n_vocab, temp, ta / steps, tb / steps, ta / tb, diff, steps);
}
