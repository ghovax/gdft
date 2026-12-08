/* Placeholder link stub for gdft_h2_ulv_apply_inv until src/scf/pcm.c removes h2_precond. */
#include "../../include/gdft/gdft_la.h"

int gdft_h2_ulv_apply_inv(const gdft_h2_ulv *H, int64_t nrhs, const double *restrict X,
    double *restrict Y, int nthreads) {
    (void)H; (void)nrhs; (void)X; (void)Y; (void)nthreads;
    return -1;
}
