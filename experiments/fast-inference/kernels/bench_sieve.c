#include "sieve.h"
#include "anvil_kernels.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
void anvil_repack_q4_K_8x8(const void * src, void * dst, int nrows, int n);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmpf(const void*a,const void*b){float x=*(float*)a,y=*(float*)b;return (x>y)-(x<y);}
static float gauss(void){ float u=(rand()+1.0f)/(RAND_MAX+2.0f), v=(rand()+1.0f)/(RAND_MAX+2.0f); return sqrtf(-2*logf(u))*cosf(6.2831853f*v); }
int main(void) {
    ggml_cpu_init();
    int shapes[][2] = { {2048, 8192}, {8192, 2048} }; // N x K
    for (int si = 0; si < 2; si++) {
        int N = shapes[si][0], K = shapes[si][1];
        float * W = malloc(sizeof(float) * (size_t)N * K);
        for (size_t i = 0; i < (size_t)N * K; i++) W[i] = gauss() * 0.02f;
        size_t sb = sieve_bytes(N, K);
        int nc = (int)(1500e6 / sb) + 1;
        sieve_matrix * S = malloc(sizeof(sieve_matrix) * nc);
        for (int c = 0; c < nc; c++) sieve_quantize(W, N, K, &S[c]);
        // dense Q4_K copies for comparison (W as N rows of K)
        size_t qrow = ggml_row_size(GGML_TYPE_Q4_K, K), qb = qrow * N;
        void * wq = malloc(qb); ggml_quantize_chunk(GGML_TYPE_Q4_K, W, wq, 0, N, K, NULL);
        int nq = (int)(1500e6 / qb) + 1;
        void ** Q = malloc(sizeof(void*) * nq);
        for (int c = 0; c < nq; c++) { Q[c] = aligned_alloc(64, qb); anvil_repack_q4_K_8x8(wq, Q[c], N, K); }
        float * x = malloc(4 * K); for (int i = 0; i < K; i++) x[i] = gauss();
        void * yq = aligned_alloc(64, ggml_row_size(GGML_TYPE_Q8_K, K) + 64);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, yq, K);
        float * y = aligned_alloc(64, 4 * N), * yr = malloc(4 * N), * yd = malloc(4 * N);
        int32_t * acc = aligned_alloc(64, 4 * N);
        // exact dense float reference
        for (int o = 0; o < N; o++) { double s = 0; for (int i = 0; i < K; i++) s += (double)W[(size_t)o*K+i] * x[i]; yd[o] = (float)s; }
        double tq = 1e9;
        for (int r = 0; r < 5; r++) { double t0 = now(); for (int c = 0; c < nq; c++) anvil_gemv_q4_K_8x8_q8_K_avx512vnni(K, y, 0, Q[c], yq, 1, N); double dt = (now()-t0)/nq; if (dt < tq) tq = dt; }
        printf("N=%d K=%d  dense Q4_K (anvil): %.0f us  (%.2f MB)   sieve dense bytes %.2f MB\n", N, K, tq*1e6, qb/1e6, sb/1e6);
        float * qm = malloc(4 * (K / 4));
        for (int i = 0; i < K / 4; i++) { float m = 0; for (int t = 0; t < 4; t++) m = fmaxf(m, fabsf(x[4*i+t])); qm[i] = m; }
        qsort(qm, K / 4, 4, cmpf);
        double dens[] = {1.0, 0.7, 0.5, 0.3};
        for (int di = 0; di < 4; di++) {
            float th = dens[di] >= 1.0 ? 0 : qm[(int)((1 - dens[di]) * (K / 4))];
            int nr = sieve_gemv(&S[0], x, th, y, acc);
            sieve_gemv_ref(&S[0], x, th, yr);
            double e = 0, nrm = 0, ed = 0;
            for (int o = 0; o < N; o++) { e += (y[o]-yr[o])*(y[o]-yr[o]); nrm += yr[o]*yr[o]; ed += (y[o]-yd[o])*(y[o]-yd[o]); }
            double nd = 0; for (int o = 0; o < N; o++) nd += yd[o]*yd[o];
            double ts = 1e9;
            for (int r = 0; r < 5; r++) { double t0 = now(); for (int c = 0; c < nc; c++) sieve_gemv(&S[c], x, th, y, acc); double dt = (now()-t0)/nc; if (dt < ts) ts = dt; }
            printf("  density %.0f%% (read %d/%d quads): %.0f us  speedup vs dense Q4_K %.2fx | kernel vs ref rel %.1e | vs exact float rel %.3f\n",
                   dens[di]*100, nr, K/4, ts*1e6, tq/ts, sqrt(e/nrm), sqrt(ed/nd));
        }
    }
}
