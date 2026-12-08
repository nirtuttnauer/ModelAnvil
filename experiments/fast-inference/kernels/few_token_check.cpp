// Decode a fixed token sequence in groups of k tokens (as speculative-decoding
// verification does) and write every token's logits.
// usage: few_token_check model.gguf k out.bin [threads]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    const int k = atoi(argv[2]), nt = argc > 4 ? atoi(argv[4]) : 4;
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    auto cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_threads = nt; cp.n_threads_batch = nt;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(k, 0, 1);
    for (int p = 0; p + k <= 48; p += k) {
        b.n_tokens = k;
        for (int i = 0; i < k; i++) {
            b.token[i] = ((p + i) * 7919 + 13) % nv; b.pos[i] = p + i;
            b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < k; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, out);
    }
    fclose(out);
    llama_batch_free(b); llama_free(ctx); llama_model_free(model);
    return 0;
}
