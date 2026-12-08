// Op-level check of GGML_OP_FLASH_ATTN_EXT decode (1 query token) on the CPU backend.
// Writes q, k, v, mask, out so cmp_fa.py can compare with a float64 reference.
// usage: fa_op_check out.bin n_kv n_used n_head n_head_kv head_dim threads [q8]
// With q8 the K/V cache is quantized to Q8_0; the file keeps the F16 originals.
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char ** argv) {
    int N = atoi(argv[2]), U = atoi(argv[3]), H = atoi(argv[4]), HK = atoi(argv[5]), D = atoi(argv[6]), T = atoi(argv[7]);
    struct ggml_init_params ip = { (size_t)1 << 30, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, H, 1);
    const int q8 = argc > 8;
    struct ggml_tensor * k16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, N, HK, 1);
    struct ggml_tensor * v16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, N, HK, 1);
    struct ggml_tensor * k = q8 ? ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, N, HK, 1) : k16;
    struct ggml_tensor * v = q8 ? ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, N, HK, 1) : v16;
    struct ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N, 1, 1, 1);
    srand(7);
    float * qd = q->data; for (int i = 0; i < D * H; i++) qd[i] = (rand() / (float)RAND_MAX - .5f) * 6;
    ggml_fp16_t * kd = k16->data, * vd = v16->data, * md = m->data;
    for (long i = 0; i < (long)D * N * HK; i++) { kd[i] = ggml_fp32_to_fp16((rand() / (float)RAND_MAX - .5f) * 2); vd[i] = ggml_fp32_to_fp16(rand() / (float)RAND_MAX - .5f); }
    if (q8) {
        long n = (long)D * N * HK; float * tmp = malloc(n * 4);
        for (long i = 0; i < n; i++) tmp[i] = ggml_fp16_to_fp32(kd[i]);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp, k->data, 0, n / D, D, NULL);
        for (long i = 0; i < n; i++) tmp[i] = ggml_fp16_to_fp32(vd[i]);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp, v->data, 0, n / D, D, NULL);
        free(tmp);
    }
    for (int i = 0; i < N; i++) md[i] = ggml_fp32_to_fp16(i < U ? 0.0f : -INFINITY);
    struct ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf(D), 0.0f, 0.0f);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_graph_compute_with_ctx(ctx, gf, T);
    FILE * f = fopen(argv[1], "wb");
    fwrite(qd, 4, D * H, f); fwrite(kd, 2, (long)D * N * HK, f); fwrite(vd, 2, (long)D * N * HK, f); fwrite(md, 2, N, f);
    fwrite(o->data, 4, ggml_nelements(o), f); fclose(f);
    return 0;
}
