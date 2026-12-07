// Minimal decode/prompt benchmark that builds for WebAssembly (llama-bench is not
// built under Emscripten). Same measurements as llama-bench -p N -n M, one run each.
// Native:  c++ -O2 wasm_bench.cpp -I.../include -I.../ggml/include -L... -lllama -lggml -lggml-base
// Wasm:    see experiments/fast-inference/wasm/build.sh
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

#if defined(__EMSCRIPTEN__)
// Older Emscripten (3.1.x, as packaged by Debian/Ubuntu) with clang 15+ looks for `main`,
// but clang names main(argc, argv) `__main_argc_argv` on wasm; keep the old name.
int main(int argc, char ** argv) __asm__("main");
#endif
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [n_prompt=64] [n_gen=32] [threads=1]\n", argv[0]); return 1; }
    const int np = argc > 2 ? atoi(argv[2]) : 64, ng = argc > 3 ? atoi(argv[3]) : 32, nt = argc > 4 ? atoi(argv[4]) : 1;
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; // plain reads: no mmap in the browser
    double t0 = now();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    double tload = now() - t0;
    auto cp = llama_context_default_params();
    cp.n_ctx = np + ng + 8; cp.n_batch = np; cp.n_ubatch = np; cp.n_threads = nt; cp.n_threads_batch = nt;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> toks(np);
    for (int i = 0; i < np; i++) toks[i] = (i * 7919 + 13) % nv;
    t0 = now();
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), np))) { fprintf(stderr, "prompt failed\n"); return 1; }
    double tp = now() - t0;
    llama_token t = 1;
    t0 = now();
    for (int i = 0; i < ng; i++) {
        if (llama_decode(ctx, llama_batch_get_one(&t, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
        t = (t * 31 + 7) % nv;
    }
    double tg = now() - t0;
    printf("load %.2f s  pp%d %.2f t/s  tg%d %.2f t/s  threads %d\n", tload, np, np / tp, ng, ng / tg, nt);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
