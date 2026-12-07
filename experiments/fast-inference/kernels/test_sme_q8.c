// Correctness test for the SME Q8_0 tile kernel (run under qemu-aarch64 -cpu max,sme512=on).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
void anvil_sme_q8_ref(int nb, int T, int R, const int8_t * A, const float * sa, const int8_t * W, const float * sw, float * C);
void anvil_sme_q8_tile(int nb, const int8_t * A, const float * sa, const int8_t * W, const float * sw, float * C);
int anvil_sme_tile_dim(void);
int main(void) {
    const int n = anvil_sme_tile_dim(), nb = 16;
    printf("SME tile %d x %d int32\n", n, n);
    int8_t * A = malloc((size_t)nb * 32 * n), * W = malloc((size_t)nb * 32 * n);
    float * sa = malloc(sizeof(float) * nb * n), * sw = malloc(sizeof(float) * nb * n);
    float * c1 = malloc(sizeof(float) * n * n), * c2 = malloc(sizeof(float) * n * n);
    srand(3);
    for (int i = 0; i < nb * 32 * n; i++) { A[i] = (int8_t)(rand() % 255 - 127); W[i] = (int8_t)(rand() % 255 - 127); }
    for (int i = 0; i < nb * n; i++) { sa[i] = 0.001f * (1 + rand() % 50); sw[i] = 0.001f * (1 + rand() % 50); }
    anvil_sme_q8_ref(nb, n, n, A, sa, W, sw, c1);
    anvil_sme_q8_tile(nb, A, sa, W, sw, c2);
    double mx = 1e-9, err = 0;
    for (int i = 0; i < n * n; i++) if (fabs(c1[i]) > mx) mx = fabs(c1[i]);
    for (int i = 0; i < n * n; i++) if (fabs(c1[i] - c2[i]) / mx > err) err = fabs(c1[i] - c2[i]) / mx;
    printf("c[0..3] ref %g %g %g %g sme %g %g %g %g\n", c1[0], c1[1], c1[2], c1[3], c2[0], c2[1], c2[2], c2[3]);
    printf("max err (rel to max) %.2e -> %s\n", err, err < 1e-5 ? "CORRECTNESS: OK" : "CORRECTNESS: FAIL");
    return err >= 1e-5;
}

// Test-only shims for the SME ABI support routines (normally in compiler-rt or libgcc 14+,
// which the cross toolchain here lacks). Nothing in this program holds lazy ZA state, so
// saving is a no-op when TPIDR2_EL0 is zero, which is all this test needs.
#if defined(__aarch64__)
void __arm_tpidr2_save(void) {
    unsigned long t;
    __asm__ volatile("mrs %0, tpidr2_el0" : "=r"(t));
    if (t) abort();
}
#endif
