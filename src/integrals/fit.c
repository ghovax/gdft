/* density-fitting drivers: the setup and the nuclear gradient, composed from the integral and contraction kernels */
#include "../../include/gdft/gdft_trc.h"
#include "gdft.h"
#include "gdft/gdft_arena.h"
#include "gdft_blas.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* libcint atm and bas row layout */
enum { _ATOM_OF = 0,
    _PTR_COORD = 1,
    _ATM_SLOTS = 6,
    _BAS_SLOTS = 8,
    _H2_LEAF_SZ = 32,
    _H2_MIN_LEAVES = 32 };

int64_t gdft_df_make(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol, int *atm,
    int64_t natm, int *bas, int64_t nbas, double *env, int64_t pack, gdft_metfac *mf, double **store,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nbas", nbas);
    GDFT_SPAN_N("natm", natm);
    *store = NULL;
    *mf = (gdft_metfac) { 0 };
    const int64_t n = offs[norb], naux = offs[nbas] - n, stride = n * (n + 1) / 2, aux_sh[2] = { norb, nbas };
    const int64_t npairs = norb * (norb + 1) / 2;
    const gdft_mark mark = gdft_arena_mark();
    double *metric = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    double *pair_q = gdft_take((size_t)npairs * sizeof(double));
    double *aux_q = gdft_take((size_t)(nbas - norb) * sizeof(double));
    /* with exchange the integrals stay in double until the metric solve has run */
    const int64_t raw_cap = pack ? (naux * stride) : (naux * n * n);
    double *raw = gdft_big_alloc((size_t)raw_cap * sizeof(double));
    int64_t kept = 0;
    if (metric && sh0 && sh1 && pair_q && aux_q && raw) {
        gdft_int_mat(fn2, 0, w2, metric, offs, aux_sh, aux_sh, 1, 1, naux, naux, atm, natm, bas, nbas, env, nthreads);
        gdft_sh_pairs(0, norb, sh0, sh1);
        for (int64_t p = 0; p < npairs; p++)
            pair_q[p] = (double)schwarz[sh0[p] * norb + sh1[p]];
        for (int64_t s = norb; s < nbas; s++) {
            double peak = 0.0;
            for (int64_t f = offs[s] - n; f < offs[s + 1] - n; f++)
                if (metric[f * naux + f] > peak)
                    peak = metric[f * naux + f];
            aux_q[s - norb] = (double)sqrt(peak);
        }
        if (pack)
            gdft_3c_pack(fn3, opt3, w3, raw, offs, sh0, sh1, npairs, aux_sh, stride, pair_q, aux_q, tol, atm, natm, bas, nbas,
                env, nthreads);
        else
            gdft_3c_pack_d(fn3, opt3, w3, raw, offs, sh0, sh1, npairs, aux_sh, stride, pair_q, aux_q, tol, atm, natm, bas, nbas,
                env, nthreads);

        const char *env_h2 = getenv("GDFT_METRIC_H2");
        const int force_h2 = (env_h2 && env_h2[0] == '1');
        const int disable_h2 = (env_h2 && env_h2[0] == '0');
        const double chol_flops = (1.0 / 3.0) * (double)naux * (double)naux * (double)naux;
        const double h2_flops = 8.0 * (double)naux * 24.0 * 24.0 * log2((double)(naux > _H2_LEAF_SZ ? naux / _H2_LEAF_SZ : 2));
        const int want_h2 = !disable_h2 && (force_h2 || (pack && naux >= _H2_LEAF_SZ * _H2_MIN_LEAVES && h2_flops < chol_flops));
        if (want_h2) {
            double *aux_xyz = gdft_take((size_t)(3 * naux) * sizeof(double));
            if (aux_xyz) {
                for (int64_t s = norb; s < nbas; s++) {
                    const int a = bas[s * _BAS_SLOTS + _ATOM_OF];
                    const int co = atm[a * _ATM_SLOTS + _PTR_COORD];
                    for (int64_t f = offs[s] - n; f < offs[s + 1] - n; f++) {
                        aux_xyz[3 * f + 0] = env[co + 0];
                        aux_xyz[3 * f + 1] = env[co + 1];
                        aux_xyz[3 * f + 2] = env[co + 2];
                    }
                }
                kept = gdft_metfac_init_h2(metric, aux_xyz, naux, metric_tol, mf, nthreads);
            }
        }
        if (kept <= 0)
            kept = gdft_metfac_init(blas, metric, naux, metric_tol, mf, nthreads);
        if (kept > 0 && pack) {
            /* without exchange the raw integrals are all the contractions need */
            *store = raw, raw = NULL;
        } else if (kept > 0) {
            if (mf->low && kept == naux) {
                /* Reuse raw buffer in-place as *store (cuts Peak RSS by 33-50% bit-identically). */
                if (gdft_metfac_facs_d(blas, mf, raw, n, raw, nthreads)) {
                    gdft_metfac_free(mf), kept = 0;
                } else {
                    *store = raw, raw = NULL;
                }
            } else {
                *store = gdft_big_alloc((size_t)(kept * n * n) * sizeof(double));
                if (!*store || gdft_metfac_facs_d(blas, mf, raw, n, *store, nthreads)) {
                    gdft_big_free(*store), *store = NULL;
                    gdft_metfac_free(mf), kept = 0;
                }
            }
        }
    }
    gdft_arena_free(mark);
    gdft_big_free(raw);
    return kept;
}

int gdft_df_grad(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2, const double *store,
    const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int64_t nset, double hyb_x,
    double tol, int *atm, int64_t natm,
    int *bas, int64_t nbas, double *env, double *grad, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nbas", nbas);
    GDFT_SPAN_N("natm", natm);
    const int64_t n = offs[norb], naux = offs[nbas] - n, nn = n * n, nax = nbas - norb;
    /* packed storage carries no exchange factors */
    if (pack && hyb_x != 0.0)
        return 1;
    const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, nbas };
    const gdft_mark mark = gdft_arena_mark();
    double *dens_f = gdft_take((size_t)nn * sizeof(double));
    double *coeff = gdft_take((size_t)naux * sizeof(double));
    /* the three-index weights are only needed when exchange couples the products */
    double *wts = hyb_x != 0.0 ? gdft_big_alloc((size_t)(naux * nn) * sizeof(double)) : NULL;
    double *schw = gdft_take((size_t)(norb * norb) * sizeof(double));
    double *orb = gdft_take_zeros((size_t)(3 * norb) * sizeof(double));
    double *aux = gdft_take_zeros((size_t)(3 * nax) * sizeof(double));
    double *metric = gdft_take((size_t)(naux * naux) * sizeof(double));
    double *deriv = gdft_take_zeros((size_t)(3 * naux * naux) * sizeof(double));
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    int bad = !dens_f || !coeff || (hyb_x != 0.0 && !wts) || !schw || !orb || !aux || !metric || !deriv || !rows;
    if (!bad) {
        for (int64_t e = 0; e < nn; e++)
            dens_f[e] = (double)dens[e];
        for (int64_t e = 0; e < norb * norb; e++)
            schw[e] = (double)schwarz[e];
        if (pack) {
            /* c = V^-1 (P|D) from the raw integrals, M = c c^T */
            gdft_df_coul(blas, store, mf, n, 1, dens, 1, rows, NULL, nthreads);
            for (int64_t p = 0; p < naux; p++)
                coeff[p] = (double)rows[p];
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] = (double)(coeff[p] * coeff[q]);
        } else {
            bad = gdft_df_gwts(blas, store, mf, n, dens_f, occ, no, nset, (double)hyb_x, coeff, wts, metric, nthreads);
        }
    }
    if (!bad) {
        gdft_3c_grad(fn3, opt3, w3, offs, ao_sh, aux_sh, wts, coeff, dens_f, n, schw, tol, orb, aux, atm, natm, bas, nbas, env,
            nthreads);
        gdft_int_mat(fn2, 0, w2, deriv, offs, aux_sh, aux_sh, 0, 3, naux, naux, atm, natm, bas, nbas, env, nthreads);
        gdft_metric_grad(deriv, metric, naux, rows, nthreads);
        for (int64_t s = 0; s < nbas; s++) {
            const int64_t a = bas[s * _BAS_SLOTS + _ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < norb) {
                    grad[3 * a + k] -= 2.0 * (double)orb[3 * s + k];
                    continue;
                }
                grad[3 * a + k] -= (double)aux[3 * (s - norb) + k];
                for (int64_t p = offs[s] - n; p < offs[s + 1] - n; p++)
                    grad[3 * a + k] += rows[3 * p + k];
            }
        }
    }
    gdft_big_free(wts);
    gdft_arena_free(mark);
    return bad;
}
