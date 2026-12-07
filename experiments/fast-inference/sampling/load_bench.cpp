// Cold-start breakdown (ideas 44, 45, 48): model load, context creation, first token, with the file's pages
// evicted from the page cache first (posix_fadvise DONTNEED) or warm.
// usage: load_bench MODEL THREADS cold|warm auto|mmap|none|direct [ROUNDS] [norepack]
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    const char * path = argv[1];
    int threads = atoi(argv[2]);
    bool cold = !strcmp(argv[3], "cold");
    const char * mode = argv[4];
    bool repack = !(argc > 6 && !strcmp(argv[6], "norepack"));
    int rounds = argc > 5 ? atoi(argv[5]) : 5;
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    std::vector<double> L, C, F;
    uint64_t fingerprint = 0;
    for (int r = 0; r < rounds; ++r) {
        if (cold) { int fd = open(path, O_RDONLY); fdatasync(fd); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
        double t0 = now();
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = repack;
        mp.load_mode = !strcmp(mode, "mmap") ? LLAMA_LOAD_MODE_MMAP : !strcmp(mode, "none") ? LLAMA_LOAD_MODE_NONE :
                       !strcmp(mode, "direct") ? LLAMA_LOAD_MODE_DIRECT_IO : LLAMA_LOAD_MODE_AUTO;
        llama_model * model = llama_model_load_from_file(path, mp);
        double t1 = now();
        auto cp = llama_context_default_params();
        cp.n_ctx = 2048; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads; cp.no_perf = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        double t2 = now();
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<llama_token> prompt(16);
        for (int i = 0; i < 16; ++i) prompt[i] = (i * 97 + 13) % n_vocab;
        llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size()));
        llama_token next = 5;
        llama_decode(ctx, llama_batch_get_one(&next, 1));
        double t3 = now();
        if (r == 0) {   // fingerprint of the logits: equal fingerprints mean byte-identical weights in practice
            const float * lg = llama_get_logits_ith(ctx, -1);
            uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < n_vocab; ++i) { uint32_t b; memcpy(&b, lg + i, 4); h = (h ^ b) * 1099511628211ull; }
            fingerprint = h;
        }
        L.push_back(t1 - t0); C.push_back(t2 - t1); F.push_back(t3 - t2);
        llama_free(ctx); llama_model_free(model);
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2] * 1000; };
    printf("%s %s %s%s: load %.0f ms  context %.0f ms  first 16+1 tokens %.0f ms  total %.0f ms  logits %016llx\n", path, argv[3], mode, repack ? "" : " norepack",
           med(L), med(C), med(F), med(L) + med(C) + med(F), (unsigned long long) fingerprint);
}
