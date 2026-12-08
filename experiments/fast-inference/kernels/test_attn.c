// Correctness + speed check of anvil_attn_decode_f16 against a scalar reference
// (per head online softmax in double, like ggml's one_chunk path).
#include "anvil_attn.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint16_t h(float f){return _cvtss_sh(f,0);} static float f(uint16_t x){return _cvtsh_ss(x);}
int main(int argc,char**argv){
  int G=argc>1?atoi(argv[1]):4, D=argc>2?atoi(argv[2]):64, N=argc>3?atoi(argv[3]):4096, used=argc>4?atoi(argv[4]):N-37;
  float*q=malloc(sizeof(float)*G*D); uint16_t*k=malloc(2*(size_t)N*D),*v=malloc(2*(size_t)N*D),*m=malloc(2*N);
  srand(1); for(int i=0;i<G*D;i++)q[i]=(rand()/(float)RAND_MAX-.5f)*4;
  for(size_t i=0;i<(size_t)N*D;i++){k[i]=h((rand()/(float)RAND_MAX-.5f)*2);v[i]=h(rand()/(float)RAND_MAX-.5f);}
  for(int i=0;i<N;i++)m[i]=h(i<used?0.f:-INFINITY);
  float sc=1.f/sqrtf(D); float*out=malloc(sizeof(float)*G*(D+2)); double maxerr=0;
  anvil_attn_partials_init(G,D,out,D+2); anvil_attn_decode_f16(G,D,q,D,k,2*D,v,2*D,m,0,N/3,sc,out,D+2); anvil_attn_decode_f16(G,D,q,D,k,2*D,v,2*D,m,N/3,N,sc,out,D+2);
  for(int g=0;g<G;g++){double M=-INFINITY,S=0,*acc=calloc(D,8);
    for(int c=0;c<N;c++){if(c>=used)continue;double s=0;for(int d=0;d<D;d++)s+=q[g*D+d]*sc*f(k[(size_t)c*D+d]);
      if(s>M){double ms=exp(M-s);for(int d=0;d<D;d++)acc[d]*=ms;S*=ms;M=s;} double p=exp(s-M);S+=p;for(int d=0;d<D;d++)acc[d]+=p*f(v[(size_t)c*D+d]);}
    const float*o=out+g*(D+2); double r=o[1]/S; // rescale for differing M
    for(int d=0;d<D;d++){double a=acc[d]/S,b=o[2+d]/o[1];double e=fabs(a-b);if(e>maxerr)maxerr=e;} (void)r; free(acc);}
  printf("G=%d D=%d N=%d used=%d  max abs err of normalized output %.2e\n",G,D,N,used,maxerr);
  int it=2000; double t0=now(); for(int i=0;i<it;i++)anvil_attn_partials_init(G,D,out,D+2),anvil_attn_decode_f16(G,D,q,D,k,2*D,v,2*D,m,0,N,sc,out,D+2);
  double dt=(now()-t0)/it; printf("  %.1f us per call, %.1f GB/s of KV\n",dt*1e6,(4.0*N*D)/dt/1e9);
  return maxerr<2e-3?0:1;}
