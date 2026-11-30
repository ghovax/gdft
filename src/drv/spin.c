/* Spin expectation of an unrestricted determinant. */
#include "gdft_linalg.h"
#include "priv.h"

/* The corresponding orbitals of the two spins pair up with overlaps l. Each pair couples to zero spin with weight
 * (1 + l^2) / 2 and to one with (1 - l^2) / 2; adding the pairs to the unpaired alpha electrons by Clebsch-Gordan
 * coefficients gives the weight of every total spin S, at fixed projection sz. */
static void spin_weights(const float *ovl2, int64_t nb, float sz, float *wts, float *next) {
    memset(wts, 0, (size_t)(nb + 1) * sizeof(float));
    wts[0] = 1.0f;
    for (int64_t i = 0; i < nb; i++) {
        const float trip = 0.5f * (1.0f - ovl2[i]);
        for (int64_t k = 0; k <= i + 1; k++)
            next[k] = k <= i ? (1.0f - trip) * wts[k] : 0.0f;
        for (int64_t k = 0; k <= i; k++) {
            const float j = sz + (float)k, part = trip * wts[k];
            next[k + 1] += part * (j - sz + 1.0f) * (j + sz + 1.0f) / ((2.0f * j + 1.0f) * (j + 1.0f));
            if (j > 0.0f)
                next[k] += part * sz * sz / (j * (j + 1.0f));
            if (k)
                next[k - 1] += part * (j - sz) * (j + sz) / (j * (2.0f * j + 1.0f));
        }
        memcpy(wts, next, (size_t)(i + 2) * sizeof(float));
    }
}

int gdft_spin_sqr(const gdft_blas *bl, const float *ovlp, int64_t n, int64_t nmo, const float *ca, const float *cb,
    int64_t na, int64_t nb, double *s2, double *s2a) {
    const float sz = 0.5f * (float)(na - nb), low = sz * (sz + 1.0f), next_s = (sz + 1.0f) * (sz + 2.0f);
    *s2 = *s2a = (double)low;
    if (!nb)
        return 0;
    float *half = malloc((size_t)(n * nb) * sizeof(float)), *mix = malloc((size_t)(na * nb) * sizeof(float));
    float *gram = malloc((size_t)(nb * nb) * sizeof(float)), *val = malloc((size_t)nb * sizeof(float));
    float *wts = malloc((size_t)(2 * (nb + 1)) * sizeof(float));
    int status = !half || !mix || !gram || !val || !wts ? -1 : 0;
    if (!status) {
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0f, ovlp, n, cb, nmo, 0.0f, half, nb);
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, n, 1.0f, ca, nmo, half, nb, 0.0f, mix, nb);
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, nb, na, 1.0f, mix, nb, mix, nb, 0.0f, gram, nb);
        status = gdft_eigh_f32(bl, nb, gram, val) ? -1 : 0;
    }
    if (!status) {
        for (int64_t i = 0; i < nb; i++)
            val[i] = val[i] < 0.0f ? 0.0f : val[i] > 1.0f ? 1.0f
                                                          : val[i];
        spin_weights(val, nb, sz, wts, wts + nb + 1);
        float sum = 0.0f, num = 0.0f, den = 0.0f;
        for (int64_t k = 0; k <= nb; k++) {
            const float s = sz + (float)k, sqr = s * (s + 1.0f), left = (sqr - next_s) * (sqr - next_s);
            sum += wts[k] * sqr, num += wts[k] * left * sqr, den += wts[k] * left;
        }
        *s2 = (double)sum, *s2a = den > 0.0f ? (double)(num / den) : (double)sum;
    }
    free(half), free(mix), free(gram), free(val), free(wts);
    return status;
}
