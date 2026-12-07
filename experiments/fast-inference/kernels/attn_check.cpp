// Long-context decode check: prefill N tokens, decode 32 one at a time, dump logits.
// usage: attn_check model.gguf out.bin n_prompt fa(0|1) [ctk]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char ** argv) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    const int np = atoi(argv[3]);
    auto cp = llama_context_default_params();
    cp.n_ctx = np + 64; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.flash_attn_type = atoi(argv[4]) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (argc > 5 && !strcmp(argv[5], "q8_0")) { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> toks(np);
    for (int i = 0; i < np; i++) toks[i] = (i * 7919 + 13) % nv;
    for (int i = 0; i < np; i += 512) {
        int n = np - i < 512 ? np - i : 512;
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "prefill failed\n"); return 1; }
    }
    FILE * out = fopen(argv[2], "wb");
    for (int i = 0; i < 32; i++) {
        llama_token t = (i * 104729 + 7) % nv;
        if (llama_decode(ctx, llama_batch_get_one(&t, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
        fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), nv, out);
    }
    fclose(out); llama_free(ctx); llama_model_free(model);
    return 0;
}
