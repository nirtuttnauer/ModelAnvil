// Probe for the emulator bug seen with qemu 8.2: which ZA cells one 4-way SMOPA writes.
// Expected (Arm spec): weight bytes 4j..4j+3 feed column j. qemu 8.2.2 drops odd columns.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <arm_sme.h>
__arm_new("za") __arm_locally_streaming void probe(const int8_t *a, const int8_t *w, int32_t *out) {
  svbool_t pb = svptrue_b8(), pw = svptrue_b32();
  svzero_za();
  svmopa_za32_s8_m(0, pb, pb, svld1_s8(pb, a), svld1_s8(pb, w));
  int n = svcntw();
  for (int i = 0; i < n; i++) svst1_s32(pw, out + i*n, svread_hor_za32_s32_m(svdup_s32(0), pw, 0, i));
}
void __arm_tpidr2_save(void) {}
int main(){
  int8_t a[64], w[64]; int32_t o[256];
  for (int p=0;p<16;p++){
    memset(w,0,64); memset(a,0,64); a[0]=1; a[1]=2; a[2]=4; a[3]=8; /* row 0 only, weights 1,2,4,8 */
    w[p]=1; probe(a,w,o);
    printf("w byte %2d -> row0:", p); for(int j=0;j<4;j++) printf(" %d", o[j]); printf("\n");
  }
}
