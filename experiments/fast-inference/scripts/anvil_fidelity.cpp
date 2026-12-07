// Feeds a fixed pseudo-random prompt of token ids (no tokenizer needed, so it works on the
// synthetic benchmark models), greedily decodes, and writes every decode step's logits.
// Run it once stock and once with an experiment's env vars, then compare with fidelity.py.
// build: g++ -O2 -std=c++17 anvil_fidelity.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//        -Wno-deprecated-declarations -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o anvil_fidelity
// usage: anvil_fidelity model.gguf n_prompt n_gen out.bin [threads] [max_id]
//
// Idea 52 (adaptive Sieve density), with Sieve on (MODELANVIL_SIEVE_DENSITY set):
//   ANVIL_ADAPT_P=0.5   decode the next token dense whenever the last token's top-1
//                       probability was below 0.5, sparse otherwise
//   ANVIL_DENSE_EVERY=k force every k-th token dense (to measure switching cost)
#include "llama.h"
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model n_prompt n_gen out.bin [threads] [max_id]\n", argv[0]); return 1; }
    const int n_prompt = atoi(argv[2]), n_gen = atoi(argv[3]);
    const int threads = argc > 5 ? atoi(argv[5]) : 4;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int max_id = argc > 6 ? atoi(argv[6]) : n_vocab;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prompt + n_gen + 16; cp.n_batch = 2048; cp.n_threads = cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> toks(n_prompt);
    unsigned s = 1234;
    for (auto & t : toks) { s = s * 1103515245u + 12345u; t = (s >> 8) % max_id; }
    FILE * f = fopen(argv[4], "wb");
    for (int i = 0; i < n_prompt; i += 2048) {
        int n = n_prompt - i < 2048 ? n_prompt - i : 2048;
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    auto set_density = (void (*)(float)) dlsym(RTLD_DEFAULT, "ggml_anvil_sieve_set_density");
    const char * adapt_env = getenv("ANVIL_ADAPT_P"), * every_env = getenv("ANVIL_DENSE_EVERY");
    const float adapt_p = adapt_env ? atof(adapt_env) : 0.0f;
    const int every = every_env ? atoi(every_env) : 0;
    int n_dense = 0;
    double secs = 0;
    for (int g = 0; g < n_gen; g++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        fwrite(lg, sizeof(float), n_vocab, f);
        llama_token best = 0;
        for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v;
        printf("%d ", best);
        bool dense = false;
        if (adapt_p > 0) {
            double z = 0;
            for (int v = 0; v < n_vocab; v++) z += std::exp((double) lg[v] - lg[best]);
            dense = 1.0 / z < adapt_p;
        }
        if (every > 0 && g % every == 0) dense = true;
        if (set_density && (adapt_p > 0 || every > 0)) set_density(dense ? 1.0f : 0.0f);
        n_dense += dense;
        auto t0 = std::chrono::steady_clock::now();
        if (llama_decode(ctx, llama_batch_get_one(&best, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
        secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    printf("\n");
    fprintf(stderr, "decode %.1f t/s, dense steps %d/%d, density hook %s\n", n_gen / secs, n_dense, n_gen,
            set_density ? "found" : "missing");
    fclose(f);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
