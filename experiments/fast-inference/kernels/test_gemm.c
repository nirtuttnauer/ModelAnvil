#include "anvil_sieve.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){ ggml_cpu_init(); int N=2048,K=2048,C=7;
 for (int ty=0; ty<2; ty++){ enum ggml_type T = ty?GGML_TYPE_Q6_K:GGML_TYPE_Q4_K;
  float*W=malloc(4L*N*K); for(long i=0;i<(long)N*K;i++) W[i]=((rand()/(float)RAND_MAX)-.5f)*.04f;
  void*wq=malloc(ggml_row_size(T,K)*N); ggml_quantize_chunk(T,W,wq,0,N,K,NULL);
  size_t sz= ty?anvil_sieve_q6k_size(N,K):anvil_sieve_q4k_size(N,K); void*S=aligned_alloc(64,(sz+63)&~63UL);
  if(ty) anvil_sieve_q6k_pack(wq,S,N,K); else anvil_sieve_q4k_pack(wq,S,N,K);
  float*X=malloc(4L*K*C),*Y1=malloc(4L*N*C),*Y2=malloc(4L*N*C); for(long i=0;i<(long)K*C;i++) X[i]=(rand()/(float)RAND_MAX)-.5f;
  int32_t*scr=aligned_alloc(64,32L*N);
  double t0=now(); for(int c=0;c<C;c++){ if(ty) anvil_sieve_q6k_gemv(S,N,K,0,N/128,X+c*K,0,Y1+c*N,scr); else anvil_sieve_q4k_gemv(S,N,K,0,N/128,X+c*K,0,Y1+c*N,scr);} double t1=now();
  if(ty) anvil_sieve_q6k_gemm(S,N,K,0,N/128,X,K,Y2,N,C,scr); else anvil_sieve_q4k_gemm(S,N,K,0,N/128,X,K,Y2,N,C,scr); double t2=now();
  double e=0,n=0; for(long i=0;i<(long)N*C;i++){e+=(Y1[i]-Y2[i])*(Y1[i]-Y2[i]); n+=Y1[i]*Y1[i];}
  printf("%s: gemm vs gemv rel diff %.2e; %d tokens gemv %.0f us, gemm %.0f us (%.2fx)\n", ty?"Q6_K":"Q4_K", sqrt(e/n), C,(t1-t0)*1e6,(t2-t1)*1e6,(t1-t0)/(t2-t1)); } }
