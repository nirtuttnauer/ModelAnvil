// End-to-end decode loop with llama.cpp's common sampler (what llama-server runs per token): alternates
// MODELANVIL_FUSED_SAMPLING=0/1 in one process, so model load and page cache are shared.
// usage: decode_loop MODEL THREADS TEMP [ROUNDS] [N_GEN]   (run with MODELANVIL_EXPERIMENTAL_KERNELS=1)
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    const char * path = argv[1];
    int threads = atoi(argv[2]);
    float temp = atof(argv[3]);
    int rounds = argc > 4 ? atoi(argv[4]) : 6, n_gen = argc > 5 ? atoi(argv[5]) : 128;
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads; cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<double> t[2]; std::vector<std::vector<llama_token>> out[2];
    for (int r = 0; r < rounds; ++r) for (int e = 0; e < 2; ++e) {
        setenv("MODELANVIL_FUSED_SAMPLING", e ? "1" : "0", 1);
        common_params_sampling sp; sp.temp = temp; sp.seed = 1234;
        common_sampler * smpl = common_sampler_init(model, sp);
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> prompt(32);
        for (int i = 0; i < 32; ++i) prompt[i] = (i * 97 + 13) % n_vocab;
        llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size()));
        std::vector<llama_token> gen;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_gen; ++i) {
            llama_token id = common_sampler_sample(smpl, ctx, -1);
            common_sampler_accept(smpl, id, true);
            gen.push_back(id);
            llama_decode(ctx, llama_batch_get_one(&gen.back(), 1));
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t[e].push_back(n_gen / s); out[e].push_back(gen);
        common_sampler_free(smpl);
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    int same = 0; for (int r = 0; r < rounds; ++r) same += out[0][r] == out[1][r];
    printf("vocab %d threads %d temp %.2f: off %.2f t/s  on %.2f t/s  speedup %.3fx  identical outputs %d/%d\n",
           n_vocab, threads, temp, med(t[0]), med(t[1]), med(t[1]) / med(t[0]), same, rounds);
}
