// Prompt (batched, GEMM path) then decode (GEMV path); write all checked logits.
// usage: logits_check_batch model.gguf out.bin
#include "llama.h"
#include <cstdio>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    auto cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[2], "wb");
    std::vector<llama_token> prompt(150);
    for (int i = 0; i < 150; i++) prompt[i] = (i * 7919 + 13) % nv;
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), (int)prompt.size()))) return 1;
    fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), nv, out);
    for (int i = 0; i < 16; i++) {
        llama_token t = (i * 104729 + 7) % nv;
        if (llama_decode(ctx, llama_batch_get_one(&t, 1))) return 1;
        fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), nv, out);
    }
    fclose(out);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
