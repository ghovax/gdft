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
    _NPRIM_OF = 2,
    _NCTR_OF = 3,
    _PTR_EXP = 5,
    _PTR_COEFF = 6,
    _ATM_SLOTS = 6,
    _BAS_SLOTS = 8,
    _PTR_ENV_START = 20 };

void *gdft_3c_stream_new(int64_t fn3, int64_t w3, const int64_t *offs, int64_t norb,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, const double *qpair,
    const double *qaux, double tol, const int *atm, int64_t natm, const int *bas,
    int64_t nbas, const double *env, int64_t env_len);
void gdft_3c_stream_free(void *stream);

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
    /* pack == 2 streams Direct-RI-J on the fly with O(N_aux + N_pairs) memory (zero 3c tensor). */
    const int is_stream = (pack == 2);
    const int64_t raw_cap = is_stream ? 0 : (pack ? (naux * stride) : (naux * n * n));
    double *raw = is_stream ? NULL : gdft_big_alloc((size_t)raw_cap * sizeof(double));
    int64_t kept = 0;
    if (metric && sh0 && sh1 && pair_q && aux_q && (is_stream || raw)) {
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
        if (!is_stream) {
            if (pack)
                gdft_3c_pack(fn3, opt3, w3, raw, offs, sh0, sh1, npairs, aux_sh, stride, pair_q, aux_q, tol, atm, natm, bas, nbas,
                    env, nthreads);
            else
                gdft_3c_pack_d(fn3, opt3, w3, raw, offs, sh0, sh1, npairs, aux_sh, stride, pair_q, aux_q, tol, atm, natm, bas, nbas,
                    env, nthreads);
        }

        kept = gdft_metfac_init(blas, metric, naux, metric_tol, mf, nthreads);
        if (kept > 0 && is_stream) {
            int64_t env_len = _PTR_ENV_START;
            for (int64_t a = 0; a < natm; a++) {
                const int64_t c_end = atm[a * _ATM_SLOTS + _PTR_COORD] + 3;
                const int64_t z_end = atm[a * _ATM_SLOTS + 3] + 1;
                if (c_end > env_len)
                    env_len = c_end;
                if (z_end > env_len)
                    env_len = z_end;
            }
            for (int64_t s = 0; s < nbas; s++) {
                const int *b = bas + s * _BAS_SLOTS;
                const int64_t e_end = b[_PTR_EXP] + b[_NPRIM_OF];
                const int64_t c_end = b[_PTR_COEFF] + b[_NPRIM_OF] * b[_NCTR_OF];
                if (e_end > env_len)
                    env_len = e_end;
                if (c_end > env_len)
                    env_len = c_end;
            }
            void *st = gdft_3c_stream_new(fn3, w3, offs, norb, sh0, sh1, npairs, pair_q, aux_q, tol,
                atm, natm, bas, nbas, env, env_len);
            if (!st) {
                gdft_metfac_free(mf), kept = 0;
            } else {
                *store = (double *)st;
            }
        } else if (kept > 0 && pack) {
            /* without exchange the raw integrals are all the contractions need */
            *store = raw, raw = NULL;
        } else if (kept > 0) {
            if (mf->low && kept <= naux) {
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
    double *coeff = gdft_take((size_t)naux * sizeof(double));
    /* the three-index weights are only needed when exchange couples the products */
    double *wts = hyb_x != 0.0 ? gdft_big_alloc((size_t)(naux * nn) * sizeof(double)) : NULL;
    double *orb = gdft_take_zeros((size_t)(3 * norb) * sizeof(double));
    double *aux = gdft_take_zeros((size_t)(3 * nax) * sizeof(double));
    double *metric = gdft_take((size_t)(naux * naux) * sizeof(double));
    double *deriv = gdft_take_zeros((size_t)(3 * naux * naux) * sizeof(double));
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    int bad = !coeff || (hyb_x != 0.0 && !wts) || !orb || !aux || !metric || !deriv || !rows;
    if (!bad) {
        if (pack) {
            /* c = V^-1 (P|D) from the raw or streamed integrals, M = c c^T */
            gdft_df_coul(blas, store, mf, n, pack, dens, 1, coeff, NULL, nthreads);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] = coeff[p] * coeff[q];
        } else {
            bad = gdft_df_gwts(blas, store, mf, n, dens, occ, no, nset, hyb_x, coeff, wts, metric, nthreads);
        }
    }
    if (!bad) {
        gdft_3c_grad(fn3, opt3, w3, offs, ao_sh, aux_sh, wts, coeff, dens, n, schwarz, tol, orb, aux, atm, natm, bas, nbas, env,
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
