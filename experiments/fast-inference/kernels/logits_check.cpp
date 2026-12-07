// Decode a fixed token sequence and print a digest of the final logits.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
int main(int argc, char ** argv) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[2], "wb");
    // prompt of 16 tokens processed one at a time (decode path), 32 steps
    for (int i = 0; i < 32; i++) {
        llama_token t = (i * 7919 + 13) % nv;
        llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        fwrite(lg, sizeof(float), nv, out);
    }
    fclose(out);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
