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
int gdft_metfac_facs_pk(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t nsig,
    double **out_ptr, int64_t nthreads);

#define GDFT_DF_PK_MAGIC 0x7FF8474446545033ULL

typedef struct gdft_df_pk {
    uint64_t magic;
    int64_t nfit;
    int64_t n;
    int64_t nsig;
    int32_t *pair_i;
    int32_t *pair_j;
    double *data;
} gdft_df_pk;

int gdft_df_is_pk(const double *store) {
    if (!store)
        return 0;
    uint64_t tag = 0;
    memcpy(&tag, store, sizeof(tag));
    return tag == GDFT_DF_PK_MAGIC;
}

void gdft_df_pk_free(void *store) {
    if (!store)
        return;
    gdft_df_pk *pk = (gdft_df_pk *)store;
    gdft_big_free(pk->data);
    free(pk->pair_i);
    free(pk->pair_j);
    free(pk);
}

size_t gdft_df_pk_bytes(const double *store) {
    if (!gdft_df_is_pk(store))
        return 0;
    const gdft_df_pk *pk = (const gdft_df_pk *)store;
    return sizeof(*pk) + (size_t)pk->nsig * 2u * sizeof(int32_t)
        + (size_t)(pk->nfit * pk->nsig) * sizeof(double);
}

void gdft_df_pk_unpack_one(const double *store, int64_t p, double *restrict full) {
    const gdft_df_pk *pk = (const gdft_df_pk *)store;
    const int64_t n = pk->n, nsig = pk->nsig;
    const int32_t *restrict pi = pk->pair_i;
    const int32_t *restrict pj = pk->pair_j;
    const double *restrict src = pk->data + p * nsig;
    if (nsig < n * (n + 1) / 2)
        memset(full, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t s = 0; s < nsig; s++) {
        const int64_t i = pi[s], j = pj[s];
        const double v = src[s];
        full[i * n + j] = v;
        full[j * n + i] = v;
    }
}

const double *gdft_df_slice_ptr(const double *store, int64_t p, int64_t n, double *restrict tmp) {
    if (gdft_df_is_pk(store)) {
        gdft_df_pk_unpack_one(store, p, tmp);
        return tmp;
    }
    return store + p * n * n;
}

static int64_t df_make_pk(const void *blas, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const int64_t *sh0, const int64_t *sh1, int64_t npairs,
    const double *pair_q, const double *aux_q, double *metric, double tol, double metric_tol,
    int *atm, int64_t natm, int *bas, int64_t nbas, double *env, gdft_metfac *mf, double **store,
    int64_t nthreads) {
    const int64_t n = offs[norb], naux = offs[nbas] - n, stride = n * (n + 1) / 2;
    double max_aq = 0.0;
    for (int64_t s = 0; s < nbas - norb; s++)
        if (aux_q[s] > max_aq)
            max_aq = aux_q[s];
    int64_t nsig = 0;
    for (int64_t p = 0; p < npairs; p++) {
        if (pair_q[p] * max_aq < tol)
            continue;
        int64_t s0 = sh0[p], s1 = sh1[p];
        const int64_t n0 = offs[s0 + 1] - offs[s0], n1 = offs[s1 + 1] - offs[s1];
        nsig += (s0 == s1) ? (n0 * (n0 + 1) / 2) : (n0 * n1);
    }
    const gdft_mark smk = gdft_arena_mark();
    gdft_df_pk *pk = calloc(1, sizeof(*pk));
    const size_t nsig_alloc = nsig > 0 ? (size_t)nsig : 1u;
    int32_t *pi = malloc(nsig_alloc * sizeof(int32_t));
    int32_t *pj = malloc(nsig_alloc * sizeof(int32_t));
    int64_t *sig_tri = gdft_take(nsig_alloc * sizeof(int64_t));
    double *raw = gdft_big_alloc((size_t)(naux * (nsig > 0 ? nsig : 1)) * sizeof(double));
    if (!pk || !pi || !pj || !sig_tri || !raw) {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        free(pk);
        gdft_arena_free(smk);
        return 0;
    }
    int64_t idx = 0;
    for (int64_t p = 0; p < npairs; p++) {
        if (pair_q[p] * max_aq < tol)
            continue;
        int64_t s0 = sh0[p], s1 = sh1[p];
        if (offs[s0] < offs[s1]) {
            const int64_t tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        const int64_t i0 = offs[s0], ni = offs[s0 + 1] - i0;
        const int64_t j0 = offs[s1], nj = offs[s1 + 1] - j0;
        if (s0 == s1) {
            for (int64_t di = 0; di < ni; di++) {
                const int64_t mu = i0 + di, base = mu * (mu + 1) / 2;
                for (int64_t dj = 0; dj <= di; dj++) {
                    const int64_t nu = j0 + dj;
                    pi[idx] = (int32_t)mu;
                    pj[idx] = (int32_t)nu;
                    sig_tri[idx] = base + nu;
                    idx++;
                }
            }
        } else {
            for (int64_t di = 0; di < ni; di++) {
                const int64_t mu = i0 + di, base = mu * (mu + 1) / 2;
                for (int64_t dj = 0; dj < nj; dj++) {
                    const int64_t nu = j0 + dj;
                    pi[idx] = (int32_t)mu;
                    pj[idx] = (int32_t)nu;
                    sig_tri[idx] = base + nu;
                    idx++;
                }
            }
        }
    }
    int64_t slab_cap = 64;
    for (int64_t s = norb; s < nbas; s++) {
        const int64_t nk = offs[s + 1] - offs[s];
        if (nk > slab_cap)
            slab_cap = nk;
    }
    if (slab_cap > naux)
        slab_cap = naux;
    double *slab = gdft_big_alloc((size_t)(slab_cap * (stride > 0 ? stride : 1)) * sizeof(double));
    if (!slab) {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        free(pk);
        gdft_arena_free(smk);
        return 0;
    }
    const int nth = nthreads > 1 ? (int)nthreads : 1;
    (void)nth;
    for (int64_t as0 = norb; as0 < nbas;) {
        int64_t as1 = as0 + 1;
        while (as1 < nbas && (offs[as1 + 1] - offs[as0]) <= slab_cap)
            as1++;
        const int64_t slab_aux[2] = { as0, as1 };
        const int64_t slab_n = offs[as1] - offs[as0];
        const int64_t p_off = offs[as0] - n;
        gdft_3c_pack_d(fn3, opt3, w3, slab, offs, sh0, sh1, npairs, slab_aux, stride, pair_q,
            aux_q + (as0 - norb), tol, atm, natm, bas, nbas, env, nthreads);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t k = 0; k < slab_n; k++) {
            const double *restrict src = slab + k * stride;
            double *restrict dst = raw + (p_off + k) * nsig;
            for (int64_t s = 0; s < nsig; s++)
                dst[s] = src[sig_tri[s]];
        }
        as0 = as1;
    }
    gdft_big_free(slab);
    const int64_t kept = gdft_metfac_init(blas, metric, naux, metric_tol, mf, nthreads);
    double *out_data = NULL;
    if (kept > 0 && gdft_metfac_facs_pk((const gdft_blas *)blas, mf, raw, nsig, &out_data, nthreads) == 0) {
        if (out_data != raw)
            gdft_big_free(raw);
        pk->magic = GDFT_DF_PK_MAGIC;
        pk->nfit = kept;
        pk->n = n;
        pk->nsig = nsig;
        pk->pair_i = pi;
        pk->pair_j = pj;
        pk->data = out_data;
        *store = (double *)pk;
    } else {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        free(pk);
        gdft_metfac_free(mf);
        gdft_arena_free(smk);
        return 0;
    }
    gdft_arena_free(smk);
    return kept;
}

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
    /* pack == 2 streams Direct-RI-J on the fly; pack == 3 stores Schwarz-compressed orthogonalized factors. */
    const int is_stream = (pack == 2);
    const int is_pk = (pack == 3);
    const int64_t raw_cap = (is_stream || is_pk) ? 0 : (pack ? (naux * stride) : (naux * n * n));
    double *raw = (is_stream || is_pk) ? NULL : gdft_big_alloc((size_t)raw_cap * sizeof(double));
    int64_t kept = 0;
    if (metric && sh0 && sh1 && pair_q && aux_q && (is_stream || is_pk || raw)) {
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
        if (is_pk) {
            kept = df_make_pk(blas, fn3, opt3, w3, offs, norb, sh0, sh1, npairs, pair_q, aux_q, metric,
                tol, metric_tol, atm, natm, bas, nbas, env, mf, store, nthreads);
        } else {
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
