/* density-fitting drivers: the setup and the nuclear gradient, composed from the integral and contraction kernels */
#include "../../include/gdft/gdft_trc.h"
#include "gdft.h"
#include "gdft/gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_parallel.h"
#include "gdft_scratch.h"
#include "shells.h"
#include <math.h>
#include <stdatomic.h>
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

#include "df_pk.h"

typedef struct gdft_df_pk_lazy {
    gdft_df_pk base;
    _Atomic int state;
    const void *blas;
    int64_t fn3, w3, norb, natm, nbas, nthreads;
    double tol;
    int *atm, *bas;
    double *env;
    int64_t *offs;
    double *schwarz, *aux_q;
    gdft_metfac mf;
    void (*opt_new)(void **opt, int *atm, int natm, int *bas, int nbas, double *env);
    void (*opt_del)(void **opt);
} gdft_df_pk_lazy;

void gdft_df_coul_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, int64_t pack, const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads);
int gdft_df_gwts_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, const double *dens, const double *const *occ, const int64_t *restrict no, int64_t nset,
    double hyb_x, double *coeff, double *wts, double *metric, int64_t nthreads);

static int df_pk_materialize(gdft_df_pk_lazy *lz);

const gdft_df_pk *gdft_df_store_pk_ptr(const gdft_df_store *s) {
    if (!s)
        return NULL;
    if (s->kind == GDFT_DF_STORE_PK)
        return s->u.pk;
    if (s->kind == GDFT_DF_STORE_PK_LAZY && s->u.pk_lazy)
        return &s->u.pk_lazy->base;
    return NULL;
}

const double *gdft_df_lazy_aux_q(const gdft_df_store *s) {
    if (!s || s->kind != GDFT_DF_STORE_PK_LAZY || !s->u.pk_lazy)
        return NULL;
    return s->u.pk_lazy->aux_q;
}

int gdft_df_store_ensure(const gdft_df_store *s) {
    if (!s || s->kind != GDFT_DF_STORE_PK_LAZY || !s->u.pk_lazy)
        return 0;
    gdft_df_pk_lazy *lz = s->u.pk_lazy;
    if (atomic_load_explicit(&lz->state, memory_order_acquire) == 2)
        return lz->base.data ? 0 : -1;
    int exp = 0;
    if (atomic_compare_exchange_strong_explicit(&lz->state, &exp, 1, memory_order_acq_rel, memory_order_acquire)) {
        const int rc = df_pk_materialize(lz);
        atomic_store_explicit(&lz->state, 2, memory_order_release);
        return rc;
    }
    while (atomic_load_explicit(&lz->state, memory_order_acquire) != 2) {
    }
    return lz->base.data ? 0 : -1;
}

void gdft_df_store_free_raw(gdft_df_store *s) {
    if (!s)
        return;
    switch (s->kind) {
    case GDFT_DF_STORE_DENSE:
        gdft_big_free(s->u.dense);
        break;
    case GDFT_DF_STORE_STREAM:
        gdft_3c_stream_free(s->u.stream);
        break;
    case GDFT_DF_STORE_PK:
        if (s->u.pk) {
            gdft_big_free(s->u.pk->data);
            free(s->u.pk->pair_i);
            free(s->u.pk->pair_j);
            free(s->u.pk);
        }
        break;
    case GDFT_DF_STORE_PK_LAZY:
        if (s->u.pk_lazy) {
            gdft_df_pk_lazy *lz = s->u.pk_lazy;
            gdft_big_free(lz->base.data);
            free(lz->base.pair_i);
            free(lz->base.pair_j);
            free(lz->atm);
            free(lz->bas);
            free(lz->env);
            free(lz->offs);
            free(lz->schwarz);
            free(lz->aux_q);
            free(lz);
        }
        break;
    case GDFT_DF_STORE_NONE:
    default:
        break;
    }
    memset(s, 0, sizeof(*s));
}

size_t gdft_df_store_bytes(const gdft_df_store *s) {
    const gdft_df_pk *pk = gdft_df_store_pk_ptr(s);
    if (!pk)
        return 0;
    if (!pk->data)
        return sizeof(gdft_df_pk_lazy);
    return sizeof(*pk) + (size_t)pk->nsig * 2u * sizeof(int32_t)
        + (size_t)(pk->nfit * pk->nsig) * sizeof(double);
}

void gdft_df_pk_unpack_nz(const gdft_df_store *s, int64_t p, double *restrict full) {
    if (gdft_df_store_is_lazy_pk(s) && gdft_df_store_ensure(s) != 0)
        return;
    const gdft_df_pk *pk = gdft_df_store_pk_ptr(s);
    if (!pk || !pk->data)
        return;
    const int64_t n = pk->n, nsig = pk->nsig;
    const int32_t *restrict pi = pk->pair_i;
    const int32_t *restrict pj = pk->pair_j;
    const double *restrict src = pk->data + p * nsig;
    for (int64_t k = 0; k < nsig; k++) {
        const int64_t i = pi[k], j = pj[k];
        const double v = src[k];
        full[i * n + j] = v;
        full[j * n + i] = v;
    }
}

void gdft_df_pk_unpack_one(const gdft_df_store *s, int64_t p, double *restrict full) {
    if (gdft_df_store_is_lazy_pk(s) && gdft_df_store_ensure(s) != 0)
        return;
    const gdft_df_pk *pk = gdft_df_store_pk_ptr(s);
    if (!pk || !pk->data)
        return;
    const int64_t n = pk->n, nsig = pk->nsig;
    if (nsig < n * (n + 1) / 2)
        memset(full, 0, (size_t)(n * n) * sizeof(double));
    gdft_df_pk_unpack_nz(s, p, full);
}

const double *gdft_df_slice_ptr(const gdft_df_store *s, int64_t p, int64_t n, double *restrict tmp) {
    if (gdft_df_store_is_pk(s)) {
        gdft_df_pk_unpack_one(s, p, tmp);
        return tmp;
    }
    return s->u.dense + p * n * n;
}

typedef struct {
    double q;
    int64_t pk_off;
    int32_t i, j, i0, j0, ni, nj;
} pk_pair_t;

typedef struct {
    double w;
    int32_t sh;
} pk_aux_t;

static int cmp_pk_pair(const void *a, const void *b) {
    const pk_pair_t *x = (const pk_pair_t *)a, *y = (const pk_pair_t *)b;
    if (x->q != y->q)
        return x->q > y->q ? -1 : 1;
    if (x->i0 != y->i0)
        return x->i0 < y->i0 ? -1 : 1;
    return x->j0 < y->j0 ? -1 : (x->j0 > y->j0 ? 1 : 0);
}

static int cmp_pk_aux(const void *a, const void *b) {
    const double wa = ((const pk_aux_t *)a)->w, wb = ((const pk_aux_t *)b)->w;
    return wa > wb ? -1 : (wa < wb ? 1 : 0);
}

static void df_pk_fill_3c(int64_t fn3, int64_t opt3, int64_t w3, double *raw, const int64_t *offs,
    int64_t norb, const pk_pair_t *ord, int64_t nact, int64_t nsig, double max_qp, const double *aux_q,
    double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int nth) {
    (void)nth;
    GDFT_SPAN_STAGE(sp_3c, "ints", "df_pk_fill_3c");
    const int64_t n = offs[norb], naxsh = nbas - norb, msh = max_sh(offs, nbas);
    const gdft_mark amk = gdft_arena_mark();
    pk_aux_t *aord = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(pk_aux_t));
    if (!aord) {
        gdft_arena_free(amk);
        return;
    }
    for (int64_t a = 0; a < naxsh; a++) {
        const int64_t sh = norb + a;
        const int64_t nk = offs[sh + 1] - offs[sh];
        const int64_t nprim = bas[sh * _BAS_SLOTS + _NPRIM_OF] > 0 ? bas[sh * _BAS_SLOTS + _NPRIM_OF] : 1;
        aord[a] = (pk_aux_t) { (double)(nk * nprim) * aux_q[a], (int32_t)sh };
    }
    qsort(aord, (size_t)naxsh, sizeof(pk_aux_t), cmp_pk_aux);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = gdft_scr(4, (size_t)(msh * msh * msh) * sizeof(double));
        double *work = gdft_scr(5, (size_t)(w3 > 0 ? w3 : 1) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const int64_t k = aord[ak].sh;
            const int64_t k0 = offs[k] - n, nk = offs[k + 1] - offs[k];
            const double qk = aux_q[k - norb];
            double *restrict kbase = raw + (size_t)k0 * (size_t)nsig;
            memset(kbase, 0, (size_t)(nk * nsig) * sizeof(double));
            if (!blk || !work || nact == 0 || max_qp * qk < tol)
                continue;
            for (int64_t r = 0; r < nact; r++) {
                if (ord[r].q * qk < tol)
                    break;
                const int64_t i = ord[r].i, j = ord[r].j;
                const int64_t ni = ord[r].ni, nj = ord[r].nj, poff = ord[r].pk_off;
                int shs[3] = { (int)j, (int)i, (int)k };
                if (!INTG(fn3, blk, shs, env, opt3, work))
                    continue;
                if (i != j) {
                    const int64_t nij = ni * nj;
                    for (int64_t c = 0; c < nk; c++) {
                        double *restrict dst = kbase + (size_t)c * (size_t)nsig + (size_t)poff;
                        const double *restrict cblk = blk + c * nij;
                        memcpy(dst, cblk, (size_t)nij * sizeof(double));
                    }
                } else {
                    const int64_t nii = ni * ni;
                    for (int64_t c = 0; c < nk; c++) {
                        double *restrict dst = kbase + (size_t)c * (size_t)nsig + (size_t)poff;
                        const double *restrict cblk = blk + c * nii;
                        int64_t off = 0;
                        for (int64_t a = 0; a < ni; a++) {
                            for (int64_t b = 0; b <= a; b++)
                                dst[off++] = cblk[a * ni + b];
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(amk);
}

/* In-place triangular metric orthogonalization X = L^-1 (S * raw) via L2-tiled OpenMP dtrsm. */
int gdft_df_ortho_chol(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t nsig, int nth) {
    GDFT_SPAN_STAGE(sp_tr, "ints", "df_pk_ortho_chol");
    const int64_t naux = mf->naux;
    if (naux <= 0 || nsig <= 0)
        return 0;
    const int pthr = nth > 1 ? nth : 1;
    (void)pthr;
    const double *restrict scl = mf->scl;
    enum { _OR_CT = 64 };
    const int64_t nc = (nsig + _OR_CT - 1) / _OR_CT;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    _Atomic int oom = 0;
#pragma omp parallel num_threads(pthr)
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *tile = gdft_take((size_t)(naux * _OR_CT) * sizeof(double));
        if (!tile)
            atomic_store_explicit(&oom, 1, memory_order_relaxed);
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < nc; c++) {
            if (!tile)
                continue;
            const int64_t c0 = c * _OR_CT;
            const int64_t cw = nsig - c0 < _OR_CT ? nsig - c0 : _OR_CT;
            for (int64_t p = 0; p < naux; p++) {
                const double sp = scl[p];
                const double *restrict src = raw + (size_t)p * (size_t)nsig + (size_t)c0;
                double *restrict dst = tile + (size_t)p * (size_t)cw;
                for (int64_t j = 0; j < cw; j++)
                    dst[j] = src[j] * sp;
            }
            blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, cw, 1.0, mf->low, naux, tile, cw);
            for (int64_t p = 0; p < naux; p++) {
                memcpy(raw + (size_t)p * (size_t)nsig + (size_t)c0, tile + (size_t)p * (size_t)cw,
                    (size_t)cw * sizeof(double));
            }
        }
        gdft_arena_free(tmk);
        if (gdft_arena.cur == 0 && gdft_arena.used == 0)
            gdft_arena_release();
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    return oom ? 1 : 0;
}

static int64_t df_make_pk(const void *blas, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const int64_t *sh0, const int64_t *sh1, int64_t npairs,
    const double *pair_q, const double *aux_q, double *metric, double tol, double metric_tol,
    int *atm, int64_t natm, int *bas, int64_t nbas, double *env,
    gdft_metfac *mf, gdft_df_pk **out_pk, int64_t nthreads) {
    const int64_t n = offs[norb], naux = offs[nbas] - n;
    double max_aq = 0.0;
    for (int64_t s = 0; s < nbas - norb; s++)
        if (aux_q[s] > max_aq)
            max_aq = aux_q[s];
    const gdft_mark smk = gdft_arena_mark();
    pk_pair_t *ord = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(pk_pair_t));
    if (!ord) {
        gdft_arena_free(smk);
        return 0;
    }
    int64_t nact = 0;
    double max_qp = 0.0;
    for (int64_t p = 0; p < npairs; p++) {
        const double qp = pair_q[p];
        if (qp * max_aq < tol)
            continue;
        if (qp > max_qp)
            max_qp = qp;
        int64_t s0 = sh0[p], s1 = sh1[p];
        if (offs[s0] < offs[s1]) {
            const int64_t tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        const int64_t i0 = offs[s0], j0 = offs[s1];
        ord[nact++] = (pk_pair_t) {
            qp, 0, (int32_t)s0, (int32_t)s1, (int32_t)i0, (int32_t)j0,
            (int32_t)(offs[s0 + 1] - i0), (int32_t)(offs[s1 + 1] - j0)
        };
    }
    qsort(ord, (size_t)nact, sizeof(pk_pair_t), cmp_pk_pair);
    int64_t nsig = 0;
    for (int64_t r = 0; r < nact; r++) {
        ord[r].pk_off = nsig;
        nsig += (ord[r].i == ord[r].j) ? (ord[r].ni * (ord[r].ni + 1) / 2) : (ord[r].ni * ord[r].nj);
    }
    gdft_df_pk *pk = calloc(1, sizeof(*pk));
    const size_t nsig_alloc = nsig > 0 ? (size_t)nsig : 1u;
    int32_t *pi = malloc(nsig_alloc * sizeof(int32_t));
    int32_t *pj = malloc(nsig_alloc * sizeof(int32_t));
    double *raw = gdft_big_alloc((size_t)(naux * (nsig > 0 ? nsig : 1)) * sizeof(double));
    if (!pk || !pi || !pj || !raw) {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        free(pk);
        gdft_arena_free(smk);
        return 0;
    }
    int64_t idx = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int64_t i0 = ord[r].i0, j0 = ord[r].j0, ni = ord[r].ni, nj = ord[r].nj;
        if (ord[r].i == ord[r].j) {
            for (int64_t di = 0; di < ni; di++)
                for (int64_t dj = 0; dj <= di; dj++) {
                    pi[idx] = (int32_t)(i0 + di);
                    pj[idx] = (int32_t)(j0 + dj);
                    idx++;
                }
        } else {
            for (int64_t di = 0; di < ni; di++)
                for (int64_t dj = 0; dj < nj; dj++) {
                    pi[idx] = (int32_t)(i0 + di);
                    pj[idx] = (int32_t)(j0 + dj);
                    idx++;
                }
        }
    }
    const int nth = nthreads > 1 ? (int)nthreads : 1;
    df_pk_fill_3c(fn3, opt3, w3, raw, offs, norb, ord, nact, nsig, max_qp, aux_q, tol,
        atm, natm, bas, nbas, env, nth);
    const int64_t kept = gdft_metfac_init(blas, metric, naux, metric_tol, mf, nthreads);
    double *out_data = NULL;
    int ortho_rc = 1;
    if (kept > 0) {
        if (mf->low) {
            ortho_rc = gdft_df_ortho_chol((const gdft_blas *)blas, mf, raw, nsig, nth);
            out_data = raw;
        } else {
            ortho_rc = gdft_metfac_facs_pk((const gdft_blas *)blas, mf, raw, nsig, &out_data, nthreads);
        }
    }
    if (kept > 0 && ortho_rc == 0) {
        if (out_data != raw)
            gdft_big_free(raw);
        pk->nfit = kept;
        pk->n = n;
        pk->nsig = nsig;
        pk->pair_i = pi;
        pk->pair_j = pj;
        pk->data = out_data;
        *out_pk = pk;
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

static int df_pk_materialize(gdft_df_pk_lazy *lz) {
    const int64_t norb = lz->norb, nbas = lz->nbas, n = lz->offs[norb], naux = lz->offs[nbas] - n;
    const int64_t npairs = norb * (norb + 1) / 2;
    const gdft_mark smk = gdft_arena_mark();
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    pk_pair_t *ord = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(pk_pair_t));
    if (!sh0 || !sh1 || !ord) {
        gdft_arena_free(smk);
        return -1;
    }
    gdft_sh_pairs(0, norb, sh0, sh1);
    double max_aq = 0.0;
    for (int64_t s = 0; s < nbas - norb; s++)
        if (lz->aux_q[s] > max_aq)
            max_aq = lz->aux_q[s];
    int64_t nact = 0;
    double max_qp = 0.0;
    for (int64_t p = 0; p < npairs; p++) {
        const double q = lz->schwarz[sh0[p] * norb + sh1[p]];
        if (q * max_aq < lz->tol)
            continue;
        if (q > max_qp)
            max_qp = q;
        const int64_t i = sh0[p], j = sh1[p];
        ord[nact++] = (pk_pair_t) {
            q, 0, (int32_t)i, (int32_t)j, (int32_t)lz->offs[i], (int32_t)lz->offs[j],
            (int32_t)(lz->offs[i + 1] - lz->offs[i]), (int32_t)(lz->offs[j + 1] - lz->offs[j])
        };
    }
    qsort(ord, (size_t)nact, sizeof(pk_pair_t), cmp_pk_pair);
    int64_t nsig = 0;
    for (int64_t r = 0; r < nact; r++) {
        ord[r].pk_off = nsig;
        nsig += (ord[r].i == ord[r].j) ? (ord[r].ni * (ord[r].ni + 1) / 2) : (ord[r].ni * ord[r].nj);
    }
    const size_t nsig_alloc = nsig > 0 ? (size_t)nsig : 1u;
    int32_t *pi = malloc(nsig_alloc * sizeof(int32_t));
    int32_t *pj = malloc(nsig_alloc * sizeof(int32_t));
    double *raw = gdft_big_alloc((size_t)(naux * (nsig > 0 ? nsig : 1)) * sizeof(double));
    if (!pi || !pj || !raw) {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        gdft_arena_free(smk);
        return -1;
    }
    int64_t idx = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int64_t i0 = ord[r].i0, j0 = ord[r].j0, ni = ord[r].ni, nj = ord[r].nj;
        if (ord[r].i == ord[r].j) {
            for (int64_t di = 0; di < ni; di++)
                for (int64_t dj = 0; dj <= di; dj++) {
                    pi[idx] = (int32_t)(i0 + di);
                    pj[idx] = (int32_t)(j0 + dj);
                    idx++;
                }
        } else {
            for (int64_t di = 0; di < ni; di++)
                for (int64_t dj = 0; dj < nj; dj++) {
                    pi[idx] = (int32_t)(i0 + di);
                    pj[idx] = (int32_t)(j0 + dj);
                    idx++;
                }
        }
    }
    void *opt = NULL;
    if (lz->opt_new)
        lz->opt_new(&opt, lz->atm, (int)lz->natm, lz->bas, (int)nbas, lz->env);
    const int nth = lz->nthreads > 1 ? (int)lz->nthreads : 1;
    df_pk_fill_3c(lz->fn3, (int64_t)(uintptr_t)opt, lz->w3, raw, lz->offs, norb, ord, nact, nsig, max_qp,
        lz->aux_q, lz->tol, lz->atm, lz->natm, lz->bas, nbas, lz->env, nth);
    if (lz->opt_del)
        lz->opt_del(&opt);
    double *out_data = NULL;
    int ortho_rc = 1;
    if (lz->mf.low) {
        ortho_rc = gdft_df_ortho_chol((const gdft_blas *)lz->blas, &lz->mf, raw, nsig, nth);
        out_data = raw;
    } else {
        ortho_rc = gdft_metfac_facs_pk((const gdft_blas *)lz->blas, &lz->mf, raw, nsig, &out_data, lz->nthreads);
    }
    gdft_arena_free(smk);
    if (ortho_rc != 0) {
        gdft_big_free(raw);
        free(pi);
        free(pj);
        return -1;
    }
    if (out_data != raw)
        gdft_big_free(raw);
    lz->base.nsig = nsig;
    lz->base.pair_i = pi;
    lz->base.pair_j = pj;
    lz->base.data = out_data;
    return 0;
}

int64_t gdft_df_make_lazy_store(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t w3,
    void (*opt_new)(void **, int *, int, int *, int, double *), void (*opt_del)(void **),
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol,
    int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t env_len,
    gdft_metfac *mf, gdft_df_store *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    memset(out, 0, sizeof(*out));
    *mf = (gdft_metfac) { 0 };
    const int64_t n = offs[norb], naux = offs[nbas] - n, aux_sh[2] = { norb, nbas };
    const gdft_mark mark = gdft_arena_mark();
    double *metric = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    if (!metric) {
        gdft_arena_free(mark);
        return 0;
    }
    gdft_int_mat(fn2, 0, w2, metric, offs, aux_sh, aux_sh, 1, 1, naux, naux, atm, natm, bas, nbas, env, nthreads);
    const int64_t naxsh = nbas - norb;
    double *aux_q = malloc((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(double));
    if (aux_q) {
        for (int64_t s = norb; s < nbas; s++) {
            double peak = 0.0;
            for (int64_t f = offs[s] - n; f < offs[s + 1] - n; f++)
                if (metric[f * naux + f] > peak)
                    peak = metric[f * naux + f];
            aux_q[s - norb] = sqrt(peak);
        }
    }
    const int64_t kept = aux_q ? gdft_metfac_init(blas, metric, naux, metric_tol, mf, nthreads) : 0;
    gdft_arena_free(mark);
    if (gdft_arena.cur == 0 && gdft_arena.used == 0)
        gdft_arena_release();
    if (kept <= 0) {
        free(aux_q);
        return 0;
    }
    gdft_df_pk_lazy *lz = calloc(1, sizeof(*lz));
    int *atm_cp = malloc((size_t)(natm * _ATM_SLOTS) * sizeof(int));
    int *bas_cp = malloc((size_t)(nbas * _BAS_SLOTS) * sizeof(int));
    double *env_cp = malloc((size_t)env_len * sizeof(double));
    int64_t *offs_cp = malloc((size_t)(nbas + 1) * sizeof(int64_t));
    double *schw_cp = malloc((size_t)(norb * norb) * sizeof(double));
    if (!lz || !atm_cp || !bas_cp || !env_cp || !offs_cp || !schw_cp) {
        free(lz);
        free(atm_cp);
        free(bas_cp);
        free(env_cp);
        free(offs_cp);
        free(schw_cp);
        free(aux_q);
        gdft_metfac_free(mf);
        return 0;
    }
    memcpy(atm_cp, atm, (size_t)(natm * _ATM_SLOTS) * sizeof(int));
    memcpy(bas_cp, bas, (size_t)(nbas * _BAS_SLOTS) * sizeof(int));
    memcpy(env_cp, env, (size_t)env_len * sizeof(double));
    memcpy(offs_cp, offs, (size_t)(nbas + 1) * sizeof(int64_t));
    memcpy(schw_cp, schwarz, (size_t)(norb * norb) * sizeof(double));
    lz->base.nfit = kept;
    lz->base.n = n;
    atomic_init(&lz->state, 0);
    lz->blas = blas;
    lz->fn3 = fn3;
    lz->w3 = w3;
    lz->norb = norb;
    lz->natm = natm;
    lz->nbas = nbas;
    lz->nthreads = nthreads;
    lz->tol = tol;
    lz->atm = atm_cp;
    lz->bas = bas_cp;
    lz->env = env_cp;
    lz->offs = offs_cp;
    lz->schwarz = schw_cp;
    lz->aux_q = aux_q;
    lz->mf = *mf;
    lz->opt_new = opt_new;
    lz->opt_del = opt_del;
    out->kind = GDFT_DF_STORE_PK_LAZY;
    out->u.pk_lazy = lz;
    return kept;
}

int64_t gdft_df_make_store(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol, int *atm,
    int64_t natm, int *bas, int64_t nbas, double *env, gdft_df_store_kind req_kind, int pack_dense,
    gdft_metfac *mf, gdft_df_store *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nbas", nbas);
    GDFT_SPAN_N("natm", natm);
    memset(out, 0, sizeof(*out));
    *mf = (gdft_metfac) { 0 };
    const int64_t n = offs[norb], naux = offs[nbas] - n, stride = n * (n + 1) / 2, aux_sh[2] = { norb, nbas };
    const int64_t npairs = norb * (norb + 1) / 2;
    const gdft_mark mark = gdft_arena_mark();
    double *metric = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    double *pair_q = gdft_take((size_t)npairs * sizeof(double));
    double *aux_q = gdft_take((size_t)(nbas - norb) * sizeof(double));
    const int is_stream = (req_kind == GDFT_DF_STORE_STREAM);
    const int is_pk = (req_kind == GDFT_DF_STORE_PK);
    const int64_t raw_cap = (is_stream || is_pk) ? 0 : (pack_dense ? (naux * stride) : (naux * n * n));
    double *raw = (is_stream || is_pk) ? NULL : gdft_big_alloc((size_t)raw_cap * sizeof(double));
    int64_t kept = 0;
    if (metric && sh0 && sh1 && pair_q && aux_q && (is_stream || is_pk || raw)) {
        gdft_int_mat(fn2, 0, w2, metric, offs, aux_sh, aux_sh, 1, 1, naux, naux, atm, natm, bas, nbas, env, nthreads);
        gdft_sh_pairs(0, norb, sh0, sh1);
        for (int64_t p = 0; p < npairs; p++)
            pair_q[p] = schwarz[sh0[p] * norb + sh1[p]];
        for (int64_t s = norb; s < nbas; s++) {
            double peak = 0.0;
            for (int64_t f = offs[s] - n; f < offs[s + 1] - n; f++)
                if (metric[f * naux + f] > peak)
                    peak = metric[f * naux + f];
            aux_q[s - norb] = (double)sqrt(peak);
        }
        if (is_pk) {
            gdft_df_pk *pk = NULL;
            kept = df_make_pk(blas, fn3, opt3, w3, offs, norb, sh0, sh1, npairs, pair_q, aux_q, metric,
                tol, metric_tol, atm, natm, bas, nbas, env, mf, &pk, nthreads);
            if (kept > 0 && pk) {
                out->kind = GDFT_DF_STORE_PK;
                out->u.pk = pk;
            }
        } else {
            if (!is_stream) {
                if (pack_dense)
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
                    out->kind = GDFT_DF_STORE_STREAM;
                    out->u.stream = st;
                }
            } else if (kept > 0 && pack_dense) {
                out->kind = GDFT_DF_STORE_DENSE;
                out->u.dense = raw;
                raw = NULL;
            } else if (kept > 0) {
                if (mf->low && kept <= naux) {
                    if (gdft_metfac_facs_d(blas, mf, raw, n, raw, nthreads)) {
                        gdft_metfac_free(mf), kept = 0;
                    } else {
                        out->kind = GDFT_DF_STORE_DENSE;
                        out->u.dense = raw;
                        raw = NULL;
                    }
                } else {
                    double *facs = gdft_big_alloc((size_t)(kept * n * n) * sizeof(double));
                    if (!facs || gdft_metfac_facs_d(blas, mf, raw, n, facs, nthreads)) {
                        gdft_big_free(facs);
                        gdft_metfac_free(mf), kept = 0;
                    } else {
                        out->kind = GDFT_DF_STORE_DENSE;
                        out->u.dense = facs;
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
    if (gdft_arena.cur == 0 && gdft_arena.used == 0)
        gdft_arena_release();
    gdft_big_free(raw);
    return kept;
}

int64_t gdft_df_make(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol, int *atm,
    int64_t natm, int *bas, int64_t nbas, double *env, int64_t pack, gdft_metfac *mf, double **store,
    int64_t nthreads) {
    gdft_df_store s = { 0 };
    const gdft_df_store_kind kind = (pack == 2) ? GDFT_DF_STORE_STREAM : GDFT_DF_STORE_DENSE;
    const int64_t kept = gdft_df_make_store(blas, fn2, w2, fn3, opt3, w3, offs, norb, schwarz, tol, metric_tol,
        atm, natm, bas, nbas, env, kind, pack == 1, mf, &s, nthreads);
    *store = (s.kind == GDFT_DF_STORE_STREAM) ? (double *)s.u.stream : s.u.dense;
    return kept;
}
int gdft_df_grad_store(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2,
    const gdft_df_store *store, const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb,
    const double *schwarz, const double *dens, const double *const *occ, const int64_t *no, int64_t nset,
    double hyb_x, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, double *grad,
    int64_t nthreads) {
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
            gdft_df_coul_store((const gdft_blas *)blas, store, mf, n, pack, dens, 1, coeff, NULL, nthreads);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] = coeff[p] * coeff[q];
        } else {
            bad = gdft_df_gwts_store((const gdft_blas *)blas, store, mf, n, dens, occ, no, nset, hyb_x, coeff, wts, metric, nthreads);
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

int gdft_df_grad(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2, const double *store,
    const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int64_t nset, double hyb_x,
    double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, double *grad, int64_t nthreads) {
    gdft_df_store s = { 0 };
    if (store) {
        if (pack == 2) {
            s.kind = GDFT_DF_STORE_STREAM;
            s.u.stream = (void *)store;
        } else {
            s.kind = GDFT_DF_STORE_DENSE;
            s.u.dense = (double *)store;
        }
    }
    return gdft_df_grad_store(blas, fn3, opt3, w3, fn2, w2, &s, mf, pack, offs, norb, schwarz, dens, occ, no,
        nset, hyb_x, tol, atm, natm, bas, nbas, env, grad, nthreads);
}
