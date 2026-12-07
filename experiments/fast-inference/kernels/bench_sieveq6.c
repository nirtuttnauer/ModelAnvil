#include "anvil_sieve.h"
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
void anvil_repack_q4_K_8x8(const void * src, void * dst, int nrows, int n);
void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float gauss(void){ float u=(rand()+1.0f)/(RAND_MAX+2.0f), v=(rand()+1.0f)/(RAND_MAX+2.0f); return sqrtf(-2*logf(u))*cosf(6.2831853f*v); }
int main(void) {
    ggml_cpu_init();
    int shapes[][2] = { {2048, 8192}, {8192, 2048}, {2048, 2048} };
    for (int si = 0; si < 3; si++) {
        int N = shapes[si][0], K = shapes[si][1];
        float * W = malloc(4 * (size_t)N * K); for (size_t i = 0; i < (size_t)N * K; i++) W[i] = gauss() * 0.02f;
        size_t qrow = ggml_row_size(GGML_TYPE_Q6_K, K), qb = qrow * N;
        char * wq = malloc(qb); ggml_quantize_chunk(GGML_TYPE_Q6_K, W, wq, 0, N, K, NULL);
        size_t sb = anvil_sieve_q6k_size(N, K);
        int nc = (int)(1500e6 / sb) + 1;
        void ** S = malloc(sizeof(void*) * nc), ** Q = malloc(sizeof(void*) * nc);
        for (int c = 0; c < nc; c++) { S[c] = aligned_alloc(64, (sb + 63) & ~63UL); anvil_sieve_q6k_pack(wq, S[c], N, K); Q[c] = aligned_alloc(64, qb); anvil_repack_q4_K_8x8(wq, Q[c], N, K); }
        float * x = malloc(4 * K); for (int i = 0; i < K; i++) x[i] = gauss();
        void * yq = aligned_alloc(64, ggml_row_size(GGML_TYPE_Q8_K, K) + 64);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, yq, K);
        int32_t * acc = aligned_alloc(64, 8 * N); float * yr = malloc(4 * N), * y = aligned_alloc(64, 4 * N), * scr = malloc(4 * K);
        for (int o = 0; o < N; o++) ggml_vec_dot_q6_K_q8_K(K, &yr[o], 0, wq + o * qrow, 0, yq, 0, 1);
        double tq = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); for (int c = 0; c < nc; c++) for (int o = 0; o < N; o++) ggml_vec_dot_q6_K_q8_K(K, &y[o], 0, (char*)Q[c] + o * qrow, 0, yq, 0, 1); double dt=(now()-t0)/nc; if (dt<tq) tq=dt; }
        printf("N=%d K=%d bytes Q4_K %.2f MB, Sieve-Q6K %.2f MB; dense ggml Q6_K %.0f us\n", N, K, qb/1e6, sb/1e6, tq*1e6);
        float dens[] = {1.0f, 0.7f, 0.5f, 0.3f};
        for (int di = 0; di < 4; di++) {
            float th = anvil_sieve_threshold(x, K, dens[di], scr);
            anvil_sieve_q6k_gemv(S[0], N, K, 0, N / 128, x, th, y, acc);
            double e = 0, n2 = 0; for (int o = 0; o < N; o++) { e += (y[o]-yr[o])*(y[o]-yr[o]); n2 += yr[o]*yr[o]; }
            double ts = 1e9;
            for (int r = 0; r < 5; r++) { double t0 = now(); for (int c = 0; c < nc; c++) { float t2 = anvil_sieve_threshold(x, K, dens[di], scr); anvil_sieve_q6k_gemv(S[c], N, K, 0, N/128, x, t2, y, acc);} double dt=(now()-t0)/nc; if (dt<ts) ts=dt; }
            printf("  density %3.0f%%: %6.0f us  %.2fx vs dense ggml Q6_K | rel diff vs ggml Q4_K dense %.4f\n", dens[di]*100, ts*1e6, tq/ts, sqrt(e/n2));
        }
    }
}
