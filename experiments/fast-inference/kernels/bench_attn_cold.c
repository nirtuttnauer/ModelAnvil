// Cold-cache decode attention bench, llama.cpp KV layout (heads interleaved per position).
// usage: bench_attn_cold 0 [q8]   (first arg: position block size, 0 = whole range)
#include "anvil_attn.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){int G=4,D=64,N=1024,HK=8,blk=atoi(argv[1]),q8=argc>2; size_t hrow=q8?68:128, row=hrow*HK;
 size_t per=(size_t)N*row; char*k=malloc(per),*v=malloc(per);
 for(size_t i=0;i<per/2;i++){((uint16_t*)k)[i]=q8?(rand()&0x3f3f):_cvtss_sh((rand()%100)/100.f,0);((uint16_t*)v)[i]=q8?(rand()&0x3f3f):_cvtss_sh((rand()%100)/100.f,0);}
 float q[8*256],out[8*4*66]; for(int i=0;i<8*256;i++)q[i]=.01f*(i%256); uint16_t*m=calloc(N,2);
 size_t FB=1u<<30; char*fl=malloc(FB); memset(fl,1,FB);
 double tk=0; int it=20; for(int r=0;r<it;r++){ volatile long sum=0; for(size_t i=0;i<FB;i+=64)sum+=fl[i];
   double t0=now(); for(int h=0;h<HK;h++)anvil_attn_partials_init(G,D,out+h*4*66,66);
   int b=blk?blk:N; for(int b0=0;b0<N;b0+=b) for(int h=0;h<HK;h++) anvil_attn_decode(q8,G,D,q+h*4*64,D,k+h*hrow,row,v+h*hrow,row,m,b0,b0+b<N?b0+b:N,.125f,out+h*4*66,66); tk+=now()-t0;}
 printf("%s blk=%d: %.1f us for 8 heads x %d keys (cold)\n",q8?"q8":"f16",blk,tk/it*1e6,N);}
