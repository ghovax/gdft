/* Spin expectation of an unrestricted determinant. */
#include "gdft_linalg.h"
#include "priv.h"

/* The corresponding orbitals of the two spins pair up with overlaps l. Each pair couples to zero spin with weight
 * (1 + l^2) / 2 and to one with (1 - l^2) / 2; adding the pairs to the unpaired alpha electrons by Clebsch-Gordan
 * coefficients gives the weight of every total spin S, at fixed projection sz. */
static void spin_weights(const double *ovl2, int64_t nb, double sz, double *wts, double *next) {
    memset(wts, 0, (size_t)(nb + 1) * sizeof(double));
    wts[0] = 1.0;
    for (int64_t i = 0; i < nb; i++) {
        const double trip = 0.5 * (1.0 - ovl2[i]);
        for (int64_t k = 0; k <= i + 1; k++)
            next[k] = k <= i ? (1.0 - trip) * wts[k] : 0.0;
        for (int64_t k = 0; k <= i; k++) {
            const double j = sz + (double)k, part = trip * wts[k];
            next[k + 1] += part * (j - sz + 1.0) * (j + sz + 1.0) / ((2.0 * j + 1.0) * (j + 1.0));
            if (j > 0.0)
                next[k] += part * sz * sz / (j * (j + 1.0));
            if (k)
                next[k - 1] += part * (j - sz) * (j + sz) / (j * (2.0 * j + 1.0));
        }
        memcpy(wts, next, (size_t)(i + 2) * sizeof(double));
    }
}

int gdft_spin_sqr(const gdft_blas *bl, const double *ovlp, int64_t n, int64_t nmo, const double *ca, const double *cb,
    int64_t na, int64_t nb, double *s2, double *s2a) {
    const double sz = 0.5 * (double)(na - nb), low = sz * (sz + 1.0), next_s = (sz + 1.0) * (sz + 2.0);
    *s2 = *s2a = (double)low;
    if (!nb)
        return 0;
    double *half = malloc((size_t)(n * nb) * sizeof(double)), *mix = malloc((size_t)(na * nb) * sizeof(double));
    double *gram = malloc((size_t)(nb * nb) * sizeof(double)), *val = malloc((size_t)nb * sizeof(double));
    double *wts = malloc((size_t)(2 * (nb + 1)) * sizeof(double));
    int status = !half || !mix || !gram || !val || !wts ? -1 : 0;
    if (!status) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0, ovlp, n, cb, nmo, 0.0, half, nb);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, n, 1.0, ca, nmo, half, nb, 0.0, mix, nb);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, nb, na, 1.0, mix, nb, mix, nb, 0.0, gram, nb);
        status = gdft_eigh(bl, nb, gram, val) ? -1 : 0;
    }
    if (!status) {
        for (int64_t i = 0; i < nb; i++)
            val[i] = val[i] < 0.0 ? 0.0 : val[i] > 1.0 ? 1.0
                                                          : val[i];
        spin_weights(val, nb, sz, wts, wts + nb + 1);
        double sum = 0.0, num = 0.0, den = 0.0;
        for (int64_t k = 0; k <= nb; k++) {
            const double s = sz + (double)k, sqr = s * (s + 1.0), left = (sqr - next_s) * (sqr - next_s);
            sum += wts[k] * sqr, num += wts[k] * left * sqr, den += wts[k] * left;
        }
        *s2 = (double)sum, *s2a = den > 0.0 ? (double)(num / den) : (double)sum;
    }
    free(half), free(mix), free(gram), free(val), free(wts);
    return status;
}
