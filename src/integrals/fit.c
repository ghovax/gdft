/* density-fitting drivers: the setup and the nuclear gradient, composed from the integral and contraction kernels */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gdft.h"
#include "gdft_blas.h"

/* libcint atm and bas row layout */
enum { _ATOM_OF = 0, _BAS_SLOTS = 8 };

int64_t gdft_df_make(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3,
                     const int64_t *offs, int64_t norb, const double *schwarz, double tol, double met_tol, int *atm,
                     int64_t natm, int *bas, int64_t nbas, double *env, int64_t pack, gdft_metfac *mf, float **store,
                     int64_t nthreads) {
    *store = NULL;
    *mf = (gdft_metfac){0};
    const int64_t n = offs[norb], naux = offs[nbas] - n, stride = n * (n + 1) / 2, aux_sh[2] = {norb, nbas};
    const int64_t npairs = norb * (norb + 1) / 2;
    double *met = calloc((size_t)(naux * naux), sizeof(double));
    int64_t *sh0 = malloc((size_t)npairs * sizeof(int64_t)), *sh1 = malloc((size_t)npairs * sizeof(int64_t));
    float *pair_q = malloc((size_t)npairs * sizeof(float)), *aux_q = malloc((size_t)(nbas - norb) * sizeof(float));
    float *raw = gdft_big_alloc((size_t)(naux * stride) * sizeof(float));
    int64_t kept = 0;
    if (met && sh0 && sh1 && pair_q && aux_q && raw) {
        gdft_int_mat(fn2, 0, w2, met, offs, aux_sh, aux_sh, 1, 1, naux, naux, atm, natm, bas, nbas, env, nthreads);
        gdft_shell_pairs(0, norb, sh0, sh1);
        for (int64_t p = 0; p < npairs; p++) pair_q[p] = (float)schwarz[sh0[p] * norb + sh1[p]];
        for (int64_t s = norb; s < nbas; s++) {
            double peak = 0.0;
            for (int64_t f = offs[s] - n; f < offs[s + 1] - n; f++)
                if (met[f * naux + f] > peak) peak = met[f * naux + f];
            aux_q[s - norb] = (float)sqrt(peak);
        }
        gdft_3c_pack(fn3, opt3, w3, raw, offs, sh0, sh1, npairs, aux_sh, stride, pair_q, aux_q, tol, atm, natm, bas, nbas,
                     env, nthreads);
        kept = gdft_metfac_init(blas, met, naux, met_tol, mf, nthreads);
        if (kept > 0 && pack) {
            /* without exchange the raw integrals are all the contractions need */
            *store = raw, raw = NULL;
        } else if (kept > 0) {
            *store = gdft_big_alloc((size_t)(kept * n * n) * sizeof(float));
            if (!*store || gdft_metfac_facs(blas, mf, raw, n, *store, nthreads)) {
                gdft_big_free(*store), *store = NULL;
                gdft_metfac_free(mf), kept = 0;
            }
        }
    }
    free(met), free(sh0), free(sh1), free(pair_q), free(aux_q);
    gdft_big_free(raw);
    return kept;
}

int gdft_df_grad(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2, const float *store,
                 const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb, const double *schwarz,
                 const double *dens, const float *occ, int64_t no, double hyb_x, double tol, int *atm, int64_t natm,
                 int *bas, int64_t nbas, double *env, double *grad, int64_t nthreads) {
    const int64_t n = offs[norb], naux = offs[nbas] - n, nn = n * n, nax = nbas - norb;
    /* packed storage carries no exchange factors */
    if (pack && hyb_x != 0.0) return 1;
    const int64_t ao_sh[2] = {0, norb}, aux_sh[2] = {norb, nbas};
    float *dm = malloc((size_t)nn * sizeof(float)), *coeff = malloc((size_t)naux * sizeof(float));
    /* the three-index weights are only needed when exchange couples the products */
    float *wts = hyb_x != 0.0 ? gdft_big_alloc((size_t)(naux * nn) * sizeof(float)) : NULL;
    float *schw = malloc((size_t)(norb * norb) * sizeof(float));
    float *orb = calloc((size_t)(3 * norb), sizeof(float)), *aux = calloc((size_t)(3 * nax), sizeof(float));
    double *met = malloc((size_t)(naux * naux) * sizeof(double));
    double *der = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int bad = !dm || !coeff || (hyb_x != 0.0 && !wts) || !schw || !orb || !aux || !met || !der || !rows;
    if (!bad) {
        for (int64_t e = 0; e < nn; e++) dm[e] = (float)dens[e];
        for (int64_t e = 0; e < norb * norb; e++) schw[e] = (float)schwarz[e];
        if (pack) {
            /* c = V^-1 (P|D) from the raw integrals, M = c c^T */
            gdft_df_coul(blas, store, mf, n, 1, dens, 1, rows, NULL, nthreads);
            for (int64_t p = 0; p < naux; p++) coeff[p] = (float)rows[p];
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++) met[p * naux + q] = (double)(coeff[p] * coeff[q]);
        } else {
            bad = gdft_df_gwts(blas, store, mf, n, dm, occ, no, (float)hyb_x, coeff, wts, met, nthreads);
        }
    }
    if (!bad) {
        gdft_3c_grad(fn3, opt3, w3, offs, ao_sh, aux_sh, wts, coeff, dm, n, schw, tol, orb, aux, atm, natm, bas, nbas, env,
                     nthreads);
        gdft_int_mat(fn2, 0, w2, der, offs, aux_sh, aux_sh, 0, 3, naux, naux, atm, natm, bas, nbas, env, nthreads);
        gdft_metric_grad(der, met, naux, rows, nthreads);
        for (int64_t s = 0; s < nbas; s++) {
            const int64_t a = bas[s * _BAS_SLOTS + _ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < norb) {
                    grad[3 * a + k] -= 2.0 * (double)orb[3 * s + k];
                    continue;
                }
                grad[3 * a + k] -= (double)aux[3 * (s - norb) + k];
                for (int64_t p = offs[s] - n; p < offs[s + 1] - n; p++) grad[3 * a + k] += rows[3 * p + k];
            }
        }
    }
    gdft_big_free(wts);
    free(dm), free(coeff), free(schw), free(orb), free(aux), free(met), free(der), free(rows);
    return bad;
}
