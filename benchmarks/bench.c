#include "gdft.h"
#include "test_blas.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(void) {
    Blas bl = test_blas();
    const int64_t n = 128;
    double *S = calloc((size_t)(n * n), sizeof(double));
    double *F = calloc((size_t)(n * n), sizeof(double));
    double *X = calloc((size_t)(n * n), sizeof(double));
    double *C = calloc((size_t)(n * n), sizeof(double));
    double *E = calloc((size_t)n, sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        S[i * n + i] = 1.0;
        F[i * n + i] = -1.0 + 0.02 * (double)i;
        if (i + 1 < n) {
            S[i * n + i + 1] = S[(i + 1) * n + i] = 0.1;
            F[i * n + i + 1] = F[(i + 1) * n + i] = -0.05;
        }
    }

    double t0 = now_sec();
    int64_t m = gdft_scf_orth_d(&bl, n, S, 1e-8, X);
    double t1 = now_sec();
    for (int it = 0; it < 20; it++)
        gdft_scf_diag_d(&bl, 1, n, m, F, X, C, E);
    double t2 = now_sec();

    printf("libgdft C benchmark (n=%lld, m=%lld)\n", (long long)n, (long long)m);
    printf("  orthogonalizer_d : %.4f ms\n", (t1 - t0) * 1e3);
    printf("  20x diagonalize_d: %.4f ms (%.4f ms/iter)\n", (t2 - t1) * 1e3, (t2 - t1) * 1e3 / 20.0);

    free(S); free(F); free(X); free(C); free(E);
    return 0;
}
