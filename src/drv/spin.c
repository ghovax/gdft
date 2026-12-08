/* Spin expectation of an unrestricted determinant. */
#include "priv.h"
#include "gdft_arena.h"
#include <stdlib.h>

int gdft_spin_sqr(const gdft_blas *bl, const double *ovlp, int64_t n, int64_t nmo, const double *ca, const double *cb,
    int64_t na, int64_t nb, double *s2, double *s2a) {
    const double sz = 0.5 * (double)(na - nb), low = sz * (sz + 1.0), next_s = (sz + 1.0) * (sz + 2.0);
    *s2 = *s2a = low;
    if (!nb)
        return 0;
    const gdft_mark smk = gdft_arena_mark();
    double *half = gdft_take((size_t)(n * nb) * sizeof(double));
    double *mix = gdft_take((size_t)(na * nb) * sizeof(double));
    int status = !half || !mix ? -1 : 0;
    if (!status) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0, ovlp, n, cb, nmo, 0.0, half, nb);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, n, 1.0, ca, nmo, half, nb, 0.0, mix, nb);
        double tr_psps = 0.0;
        const int64_t nab = na * nb;
        for (int64_t i = 0; i < nab; i++)
            tr_psps += mix[i] * mix[i];
        const double delta = (double)nb - tr_psps > 0.0 ? (double)nb - tr_psps : 0.0;
        *s2 = low + delta;
        const double s2_hi = (sz + 2.0) * (sz + 3.0);
        const double frac = (next_s > low) ? delta / (next_s - low) : 0.0;
        const double w2 = (nb > 1 && frac > 0.0) ? 0.5 * frac * frac : 0.0;
        const double w0 = 1.0 - frac + w2 > 0.0 ? 1.0 - frac + w2 : 0.0;
        const double c0 = (low - next_s) * (low - next_s);
        const double c2 = (s2_hi - next_s) * (s2_hi - next_s);
        const double den = w0 * c0 + w2 * c2;
        *s2a = den > 0.0 ? (w0 * c0 * low + w2 * c2 * s2_hi) / den : low;
    }
    gdft_arena_free(smk);
    return status;
}
