#include "priv.h"

int gdft_df_is_pk(const double *store);
void gdft_df_pk_unpack_one(const double *store, int64_t p, double *restrict full);
int gdft_df_is_lazy_pk(const double *store);
int gdft_df_pk_ensure(const double *store);
const double *gdft_df_lazy_aux_q(const double *store);
int gdft_df_ortho_chol(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t nsig, int nth);
int gdft_metfac_facs_pk(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t nsig,
    double **out_ptr, int64_t nthreads);
#include "../../../include/gdft/gdft_boys.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_posthf.h"
#include "../../../include/gdft/gdft_gpu.h"
#include "../../../include/gdft/gdft_scratch.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

int build_bov_slice(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o_tot,
    int64_t i0, int64_t ni, int64_t v, const double *store, const double *C, double *b_ov, int nthreads) {
    if (ni <= 0 || v <= 0)
        return 0;
    const gdft_mark amark = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * ni) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    if (!co || !cv) {
        gdft_arena_free(amark);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < ni; i++)
            co[mu * ni + i] = C[mu * nmo + core + i0 + i];
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o_tot + a];
    }
    const int pthr = nthreads > 1 ? nthreads : 1;
    const int saved = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads)
        bl->set_threads(1);
    const size_t per_p = (size_t)(n * ni + ni * v) * sizeof(double);
    const size_t pb_cap = (size_t)8 << 20;
    int64_t pb = (per_p > 0 && per_p < pb_cap) ? (int64_t)(pb_cap / per_p) : 1;
    if (pb > 16)
        pb = 16;
    if (pb < 1)
        pb = 1;
    if (pb > nfit)
        pb = nfit;
    const int is_pk = gdft_df_is_pk(store);
    const int64_t nn = n * n;
    int oom = 0;
#pragma omp parallel num_threads(pthr) reduction(| : oom)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tp = gdft_take((size_t)(pb * n * ni) * sizeof(double));
        double *bv = gdft_take((size_t)(pb * ni * v) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        const int ok = (tp != NULL && bv != NULL && (!is_pk || bfull != NULL));
        if (!ok)
            oom = 1;
#pragma omp for schedule(static)
        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
            if (!ok)
                continue;
            const int64_t pn = (nfit - p0) < pb ? (nfit - p0) : pb;
            if (is_pk) {
                for (int64_t q = 0; q < pn; q++) {
                    gdft_df_pk_unpack_one(store, p0 + q, bfull);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ni, n, 1.0, bfull, n, co, ni, 0.0, tp, ni);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0, tp, ni, cv, v, 0.0, bv, v);
                    for (int64_t i = 0; i < ni; i++)
                        memcpy(b_ov + (i * nfit + p0 + q) * v, bv + i * v, (size_t)v * sizeof(double));
                }
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, ni, n, 1.0, store + p0 * nn, n, co, ni, 0.0, tp, ni);
                for (int64_t q = 0; q < pn; q++) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0,
                        tp + q * n * ni, ni, cv, v, 0.0, bv + q * ni * v, v);
                    for (int64_t i = 0; i < ni; i++)
                        memcpy(b_ov + (i * nfit + p0 + q) * v, bv + (q * ni + i) * v, (size_t)v * sizeof(double));
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (pthr > 1 && bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(amark);
    return oom ? -1 : 0;
}

typedef int (*mp2_cint_fn)(double *out, int *dims, int *shls, int *atm, int natm,
    int *bas, int nbas, double *env, void *opt, double *cache);

typedef struct {
    int s0, s1;
    double q;
} mp2_sp;

static int mp2_sp_cmp(const void *pa, const void *pb) {
    const double qa = ((const mp2_sp *)pa)->q, qb = ((const mp2_sp *)pb)->q;
    return (qb > qa) - (qb < qa);
}

/* 8-fold symmetric Schwarz-screened packed AO ERI builder + BLAS-3 half-transform.
 * Computes Schwarz bounds on the fly if w->schwarz is NULL, evaluates each unique shell quartet
 * (s0>=s1) >= (s2>=s3) once (mathematically race-free), then transforms into H[tri(mu,nu), o*v]. */
static int mp2_half_transform(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *co_a, const double *cv_a, int64_t oa, int64_t va, double *h_a,
    const double *co_b, const double *cv_b, int64_t ob, int64_t vb, double *h_b) {
    GDFT_SPAN_FN("mp2");
    if (!job->ci || !job->ci->eri)
        return -1;
    const mp2_cint_fn fn_eri = (mp2_cint_fn)(intptr_t)job->ci->eri;
    const gdft_blas *bl = job->bl;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = w->n, n2 = n * n;
    const int64_t np_ao = n * (n + 1) / 2;
    const int64_t ova = oa * va, ovb = ob * vb;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    (void)nth;
    const double tol = 1e-11;

    const gdft_mark am = gdft_arena_mark();
    void *opt = NULL;
    if (job->ci->opt_eri)
        job->ci->opt_eri(&opt, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    int64_t wsize = gdft_query_work(job->ci->eri, 4, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    if (wsize < 4096) wsize = 4096;
    int64_t max_sh = 1;
    for (int s0 = 0; s0 < nbas; s0++) {
        const int64_t d0 = m->ao_offs[s0 + 1] - m->ao_offs[s0];
        if (d0 > max_sh) max_sh = d0;
    }
    const int64_t buf_len = max_sh * max_sh * max_sh * max_sh;
    const int64_t max_sp = (int64_t)nbas * (nbas + 1) / 2;

    /* Compute Schwarz matrix on the fly if w->schwarz is not populated */
    const double *sch = w->schwarz;
    double *sch_loc = NULL;
    if (!sch) {
        sch_loc = gdft_take((size_t)((int64_t)nbas * nbas) * sizeof(double));
        if (!sch_loc) {
            if (opt && job->ci->opt_del) job->ci->opt_del(&opt);
            gdft_arena_free(am);
            return -1;
        }
        memset(sch_loc, 0, (size_t)((int64_t)nbas * nbas) * sizeof(double));
#pragma omp parallel num_threads(nth)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *buf = gdft_take((size_t)buf_len * sizeof(double));
            double *cache = gdft_take((size_t)wsize * sizeof(double));
#pragma omp for schedule(dynamic, 4)
            for (int64_t kp = 0; kp < max_sp; kp++) {
                int s0 = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)kp) - 1.0));
                while ((int64_t)s0 * (s0 + 1) / 2 > kp) s0--;
                while ((int64_t)(s0 + 1) * (s0 + 2) / 2 <= kp) s0++;
                const int s1 = (int)(kp - (int64_t)s0 * (s0 + 1) / 2);
                int shls[4] = { s0, s1, s0, s1 };
                double mx = 0.0;
                if (fn_eri(buf, NULL, shls, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env, opt, cache)) {
                    const int64_t d0 = m->ao_offs[s0 + 1] - m->ao_offs[s0];
                    const int64_t d1 = m->ao_offs[s1 + 1] - m->ao_offs[s1];
                    const int64_t d01 = d0 * d1;
                    for (int64_t ij = 0; ij < d01; ij++) {
                        const double v = fabs(buf[ij * d01 + ij]);
                        if (v > mx) mx = v;
                    }
                }
                const double q = sqrt(mx);
                sch_loc[(int64_t)s0 * nbas + s1] = q;
                sch_loc[(int64_t)s1 * nbas + s0] = q;
            }
            gdft_arena_free(tm);
        }
        sch = sch_loc;
    }

    mp2_sp *sps = gdft_take((size_t)max_sp * sizeof(mp2_sp));
    double *eri_pk = gdft_big_alloc((size_t)(np_ao * np_ao) * sizeof(double));
    if (!sps || !eri_pk) {
        gdft_big_free(eri_pk);
        if (opt && job->ci->opt_del) job->ci->opt_del(&opt);
        gdft_arena_free(am);
        return -1;
    }
    int64_t nsp = 0;
    for (int s0 = 0; s0 < nbas; s0++)
        for (int s1 = 0; s1 <= s0; s1++) {
            const double q01 = sch[(int64_t)s0 * nbas + s1];
            if (q01 < tol) continue;
            sps[nsp++] = (mp2_sp){ s0, s1, q01 };
        }
    qsort(sps, (size_t)nsp, sizeof(mp2_sp), mp2_sp_cmp);
    memset(eri_pk, 0, (size_t)(np_ao * np_ao) * sizeof(double));

    /* 8-fold symmetric shell-quartet evaluation into packed eri_pk[np_ao, np_ao] */
#pragma omp parallel num_threads(nth)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *buf = gdft_take((size_t)buf_len * sizeof(double));
        double *cache = gdft_take((size_t)wsize * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t kp = 0; kp < nsp; kp++) {
            const int s0 = sps[kp].s0, s1 = sps[kp].s1;
            const double q01 = sps[kp].q;
            const int64_t o0 = m->ao_offs[s0], o1 = m->ao_offs[s1];
            const int d0 = (int)(m->ao_offs[s0 + 1] - o0);
            const int d1 = (int)(m->ao_offs[s1 + 1] - o1);
            const int64_t d01 = (int64_t)d0 * d1;
            for (int64_t lq = kp; lq < nsp; lq++) {
                if (q01 * sps[lq].q < tol) break;
                const int s2 = sps[lq].s0, s3 = sps[lq].s1;
                int shls[4] = { s0, s1, s2, s3 };
                if (!fn_eri(buf, NULL, shls, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env, opt, cache))
                    continue;
                const int64_t o2 = m->ao_offs[s2], o3 = m->ao_offs[s3];
                const int d2 = (int)(m->ao_offs[s2 + 1] - o2);
                const int d3 = (int)(m->ao_offs[s3 + 1] - o3);
                const int eq_sp = (kp == lq);
                for (int i3 = 0; i3 < d3; i3++) {
                    const int64_t si = o3 + i3;
                    for (int i2 = 0; i2 < d2; i2++) {
                        const int64_t la = o2 + i2;
                        if (s2 == s3 && la < si) continue;
                        const int64_t rs = la * (la + 1) / 2 + si;
                        const double *bptr = buf + (i3 * d2 + i2) * d01;
                        for (int i1 = 0; i1 < d1; i1++) {
                            const int64_t nu = o1 + i1;
                            const double *brow = bptr + i1 * d0;
                            for (int i0 = 0; i0 < d0; i0++) {
                                const int64_t mu = o0 + i0;
                                if (s0 == s1 && mu < nu) continue;
                                const int64_t pq = mu * (mu + 1) / 2 + nu;
                                const double val = brow[i0];
                                eri_pk[pq * np_ao + rs] = val;
                                if (!eq_sp) eri_pk[rs * np_ao + pq] = val;
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (opt && job->ci->opt_del) job->ci->opt_del(&opt);

    /* Tiled BLAS-3 first-half transform: eri_pk[np_ao, np_ao] -> H[np_ao, o*v] */
    enum { TILE = 8 };
    const int64_t ntiles = (np_ao + TILE - 1) / TILE;
    const int64_t o_max = oa > ob ? oa : ob;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *amat = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tmat = gdft_take((size_t)(TILE * n * o_max) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < ntiles; ti++) {
            const int64_t p0 = ti * TILE;
            const int64_t nb = (np_ao - p0 < TILE) ? (np_ao - p0) : TILE;
            for (int64_t t = 0; t < nb; t++) {
                const double *src = eri_pk + (p0 + t) * np_ao;
                double *ap = amat + t * n2;
                for (int64_t la = 0; la < n; la++) {
                    const double *srow = src + la * (la + 1) / 2;
                    double *drow = ap + la * n;
                    for (int64_t si = 0; si <= la; si++) {
                        const double val = srow[si];
                        drow[si] = val;
                        ap[si * n + la] = val;
                    }
                }
            }
            if (h_a && oa > 0 && va > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, oa, n, 1.0, amat, n, co_a, oa, 0.0, tmat, oa);
                for (int64_t t = 0; t < nb; t++)
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oa, va, n, 1.0, tmat + t * n * oa, oa, cv_a, va, 0.0,
                        h_a + (p0 + t) * ova, va);
            }
            if (h_b && ob > 0 && vb > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, ob, n, 1.0, amat, n, co_b, ob, 0.0, tmat, ob);
                for (int64_t t = 0; t < nb; t++)
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ob, vb, n, 1.0, tmat + t * n * ob, ob, cv_b, vb, 0.0,
                        h_b + (p0 + t) * ovb, vb);
            }
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    gdft_big_free(eri_pk);
    gdft_arena_free(am);
    return 0;
}

/* Second-half transform: H[tri(mu,nu), ov1] -> iajb[ov1, ov2] via tiled batched BLAS-3 DGEMM. */
static int mp2_second_half(const gdft_blas *bl, int64_t n, int64_t ov1, int64_t o2, int64_t v2,
    const double *h, const double *co2, const double *cv2, double *iajb, int nth) {
    GDFT_SPAN_FN("mp2");
    (void)nth;
    if (ov1 <= 0 || o2 <= 0 || v2 <= 0) return 0;
    const int64_t n2 = n * n, ov2 = o2 * v2;
    enum { TILE = 8 };
    const int64_t ntiles = (ov1 + TILE - 1) / TILE;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *mbuf = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tbuf = gdft_take((size_t)(TILE * n * o2) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < ntiles; ti++) {
            const int64_t k0 = ti * TILE;
            const int64_t nb = (ov1 - k0 < TILE) ? (ov1 - k0) : TILE;
            for (int64_t mu = 0; mu < n; mu++) {
                const int64_t row_base = mu * (mu + 1) / 2;
                for (int64_t nu = 0; nu <= mu; nu++) {
                    const double *src = h + (row_base + nu) * ov1 + k0;
                    const int64_t o_mn = mu * n + nu, o_nm = nu * n + mu;
                    for (int64_t t = 0; t < nb; t++) {
                        const double val = src[t];
                        double *mt = mbuf + t * n2;
                        mt[o_mn] = val;
                        mt[o_nm] = val;
                    }
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o2, n, 1.0, mbuf, n, co2, o2, 0.0, tbuf, o2);
            for (int64_t t = 0; t < nb; t++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, n, 1.0, tbuf + t * n * o2, o2, cv2, v2, 0.0,
                    iajb + (k0 + t) * ov2, v2);
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    return 0;
}

static int mp2_exact_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core, double *e_corr) {
    GDFT_SPAN_FN("mp2");
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, np_ao = n * (n + 1) / 2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    if (m->nspin == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0) {
            gdft_arena_free(am);
            return *e_corr = 0.0, 0;
        }
        const int64_t ov = o * v;
        double *co = gdft_take((size_t)(n * o) * sizeof(double));
        double *cv = gdft_take((size_t)(n * v) * sizeof(double));
        double *h_ov = gdft_big_alloc((size_t)(np_ao * ov) * sizeof(double));
        double *iajb = gdft_big_alloc((size_t)(ov * ov) * sizeof(double));
        if (!co || !cv || !h_ov || !iajb) {
            gdft_big_free(h_ov); gdft_big_free(iajb); gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < o; i++) co[mu * o + i] = w->C_f[mu * nmo + core + i];
            for (int64_t a = 0; a < v; a++) cv[mu * v + a] = w->C_f[mu * nmo + core + o + a];
        }
        int st = mp2_half_transform(w, job, m, co, cv, o, v, h_ov, NULL, NULL, 0, 0, NULL);
        if (st == 0) st = mp2_second_half(bl, n, ov, o, v, h_ov, co, cv, iajb, nth);
        gdft_big_free(h_ov);
        if (st != 0) {
            gdft_big_free(iajb); gdft_arena_free(am);
            return -1;
        }
        double ec = 0.0;
        const double *eps_o = w->eps + core, *eps_v = w->eps + core + o;
#pragma omp parallel for reduction(+:ec) num_threads(nth) schedule(dynamic, 1)
        for (int64_t i = 0; i < o; i++) {
            double ei = 0.0;
            for (int64_t j = i; j < o; j++) {
                const double eij = eps_o[i] + eps_o[j];
                const double wt = (i == j) ? 1.0 : 2.0;
                double pij = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - eps_v[a];
                    const double *ria = iajb + (i * v + a) * ov + j * v;
                    const double *rja = iajb + (j * v + a) * ov + i * v;
#pragma omp simd reduction(+:pij)
                    for (int64_t b = 0; b < v; b++) {
                        const double g1 = ria[b], g2 = rja[b];
                        pij += g1 * (2.0 * g1 - g2) / (eija - eps_v[b]);
                    }
                }
                ei += wt * pij;
            }
            ec += ei;
        }
        *e_corr = ec;
        gdft_big_free(iajb);
        gdft_arena_free(am);
        return 0;
    } else {
        const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
        const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
        const int64_t ova = oa * va, ovb = ob * vb;
        double *ca_o = oa > 0 ? gdft_take((size_t)(n * oa) * sizeof(double)) : NULL;
        double *ca_v = va > 0 ? gdft_take((size_t)(n * va) * sizeof(double)) : NULL;
        double *cb_o = ob > 0 ? gdft_take((size_t)(n * ob) * sizeof(double)) : NULL;
        double *cb_v = vb > 0 ? gdft_take((size_t)(n * vb) * sizeof(double)) : NULL;
        const double *Ca = w->C_f, *Cb = w->C_f + n * nmo;
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < oa; i++) ca_o[mu * oa + i] = Ca[mu * nmo + core + i];
            for (int64_t a = 0; a < va; a++) ca_v[mu * va + a] = Ca[mu * nmo + core + oa + a];
            for (int64_t i = 0; i < ob; i++) cb_o[mu * ob + i] = Cb[mu * nmo + core + i];
            for (int64_t a = 0; a < vb; a++) cb_v[mu * vb + a] = Cb[mu * nmo + core + ob + a];
        }
        double *h_a = (oa > 0 && va > 0) ? gdft_big_alloc((size_t)(np_ao * ova) * sizeof(double)) : NULL;
        double *h_b = (ob > 0 && vb > 0) ? gdft_big_alloc((size_t)(np_ao * ovb) * sizeof(double)) : NULL;
        if ((oa > 0 && va > 0 && !h_a) || (ob > 0 && vb > 0 && !h_b)) {
            gdft_big_free(h_a); gdft_big_free(h_b); gdft_arena_free(am);
            return -1;
        }
        if (mp2_half_transform(w, job, m, ca_o, ca_v, oa, va, h_a, cb_o, cb_v, ob, vb, h_b) != 0) {
            gdft_big_free(h_a); gdft_big_free(h_b); gdft_arena_free(am);
            return -1;
        }
        const double *ea = w->eps, *eb = w->eps + nmo;
        double ec = 0.0;
        if (oa >= 2 && va >= 1) {
            double *iajb = gdft_big_alloc((size_t)(ova * ova) * sizeof(double));
            if (!iajb || mp2_second_half(bl, n, ova, oa, va, h_a, ca_o, ca_v, iajb, nth) != 0) {
                gdft_big_free(iajb); gdft_big_free(h_a); gdft_big_free(h_b); gdft_arena_free(am);
                return -1;
            }
            double e_aa = 0.0;
#pragma omp parallel for reduction(+:e_aa) num_threads(nth) schedule(dynamic, 1)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = i + 1; j < oa; j++) {
                    const double eij = ea[core + i] + ea[core + j];
                    for (int64_t a = 0; a < va; a++) {
                        const double eija = eij - ea[core + oa + a];
                        const double *ria = iajb + (i * va + a) * ova + j * va;
                        const double *rja = iajb + (j * va + a) * ova + i * va;
#pragma omp simd reduction(+:e_aa)
                        for (int64_t b = a + 1; b < va; b++) {
                            const double diff = ria[b] - rja[b];
                            e_aa += diff * diff / (eija - ea[core + oa + b]);
                        }
                    }
                }
            ec += e_aa;
            gdft_big_free(iajb);
        }
        if (ob >= 2 && vb >= 1) {
            double *iajb = gdft_big_alloc((size_t)(ovb * ovb) * sizeof(double));
            if (!iajb || mp2_second_half(bl, n, ovb, ob, vb, h_b, cb_o, cb_v, iajb, nth) != 0) {
                gdft_big_free(iajb); gdft_big_free(h_a); gdft_big_free(h_b); gdft_arena_free(am);
                return -1;
            }
            double e_bb = 0.0;
#pragma omp parallel for reduction(+:e_bb) num_threads(nth) schedule(dynamic, 1)
            for (int64_t i = 0; i < ob; i++)
                for (int64_t j = i + 1; j < ob; j++) {
                    const double eij = eb[core + i] + eb[core + j];
                    for (int64_t a = 0; a < vb; a++) {
                        const double eija = eij - eb[core + ob + a];
                        const double *ria = iajb + (i * vb + a) * ovb + j * vb;
                        const double *rja = iajb + (j * vb + a) * ovb + i * vb;
#pragma omp simd reduction(+:e_bb)
                        for (int64_t b = a + 1; b < vb; b++) {
                            const double diff = ria[b] - rja[b];
                            e_bb += diff * diff / (eija - eb[core + ob + b]);
                        }
                    }
                }
            ec += e_bb;
            gdft_big_free(iajb);
        }
        if (oa >= 1 && va >= 1 && ob >= 1 && vb >= 1) {
            double *iajb = gdft_big_alloc((size_t)(ova * ovb) * sizeof(double));
            if (!iajb || mp2_second_half(bl, n, ova, ob, vb, h_a, cb_o, cb_v, iajb, nth) != 0) {
                gdft_big_free(iajb); gdft_big_free(h_a); gdft_big_free(h_b); gdft_arena_free(am);
                return -1;
            }
            double e_ab = 0.0;
#pragma omp parallel for collapse(2) reduction(+:e_ab) num_threads(nth)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < ob; j++) {
                    const double eij = ea[core + i] + eb[core + j];
                    for (int64_t a = 0; a < va; a++) {
                        const double *ria = iajb + (i * va + a) * ovb + j * vb;
                        const double eija = eij - ea[core + oa + a];
#pragma omp simd reduction(+:e_ab)
                        for (int64_t b = 0; b < vb; b++)
                            e_ab += ria[b] * ria[b] / (eija - eb[core + ob + b]);
                    }
                }
            ec += e_ab;
            gdft_big_free(iajb);
        }
        *e_corr = ec;
        gdft_big_free(h_a);
        gdft_big_free(h_b);
        gdft_arena_free(am);
        return 0;
    }
}

int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const double *store, const double *C, double *b_ov, int nthreads) {
    return build_bov_slice(bl, nfit, n, nmo, core, o, 0, o, v, store, C, b_ov, nthreads);
}

static void mp2_reclaim_arenas(int nth) {
    const int pthr = nth > 1 ? nth : 1;
    (void)pthr;
#pragma omp parallel num_threads(pthr)
    {
        if (gdft_arena.cur == 0 && gdft_arena.used == 0)
            gdft_arena_release();
    }
}

static int mp2_build_bov_ovp(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core,
    int64_t o_tot, int64_t i0, int64_t ni, int64_t v, const double *store, const double *C, double *b_ov,
    int nthreads) {
    GDFT_SPAN_STAGE(sp_bov, "mp2", "bov");
    if (ni <= 0 || v <= 0 || nfit <= 0)
        return 0;
    if (gdft_df_is_lazy_pk(store) && gdft_df_pk_ensure(store) != 0)
        return -1;
    const int is_pk = gdft_df_is_pk(store);
    const gdft_mark amark = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * ni) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    if (!co || !cv) {
        gdft_arena_free(amark);
        return -1;
    }
    if (is_pk) {
        for (int64_t i = 0; i < ni; i++)
            for (int64_t mu = 0; mu < n; mu++)
                co[i * n + mu] = C[mu * nmo + core + i0 + i];
    } else {
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t i = 0; i < ni; i++)
                co[mu * ni + i] = C[mu * nmo + core + i0 + i];
    }
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o_tot + a];
    const int pthr = nthreads > 1 ? nthreads : 1;
    const int saved = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads)
        bl->set_threads(1);
    enum { MP2_PB_MAX = 8 };
    const size_t per_p = (size_t)(n * ni + ni * v) * sizeof(double);
    const size_t pb_cap = (size_t)4 << 20;
    int64_t pb = (per_p > 0 && per_p < pb_cap) ? (int64_t)(pb_cap / per_p) : 1;
    if (pb > MP2_PB_MAX)
        pb = MP2_PB_MAX;
    if (pb < 1)
        pb = 1;
    if (pb > nfit)
        pb = nfit;
    const int64_t nn = n * n;
    int oom = 0;
#pragma omp parallel num_threads(pthr) reduction(| : oom)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tp = gdft_take((size_t)(pb * n * ni) * sizeof(double));
        double *bv = gdft_take((size_t)(pb * ni * v) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        const int ok = (tp != NULL && bv != NULL && (!is_pk || bfull != NULL));
        if (!ok)
            oom = 1;
#pragma omp for schedule(static)
        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
            if (!ok)
                continue;
            const int64_t pn = (nfit - p0) < pb ? (nfit - p0) : pb;
            if (is_pk) {
                for (int64_t q = 0; q < pn; q++) {
                    gdft_df_pk_unpack_one(store, p0 + q, bfull);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ni, n, n, 1.0, co, n, bfull, n, 0.0,
                        tp + q * ni * n, n);
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * ni, v, n, 1.0, tp, n, cv, v, 0.0, bv, v);
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, ni, n, 1.0,
                    store + p0 * nn, n, co, ni, 0.0, tp, ni);
                for (int64_t q = 0; q < pn; q++) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0,
                        tp + q * n * ni, ni, cv, v, 0.0, bv + q * ni * v, v);
                }
            }
            for (int64_t i = 0; i < ni; i++) {
                double *restrict bi = b_ov + i * v * nfit + p0;
                for (int64_t a0 = 0; a0 < v; a0 += 8) {
                    const int64_t na = (v - a0) < 8 ? (v - a0) : 8;
                    double tr[8 * 8];
                    for (int64_t qi = 0; qi < pn; qi++) {
                        const double *restrict src = bv + (qi * ni + i) * v + a0;
                        for (int64_t ai = 0; ai < na; ai++)
                            tr[ai * 8 + qi] = src[ai];
                    }
                    for (int64_t ai = 0; ai < na; ai++)
                        memcpy(bi + (a0 + ai) * nfit, tr + ai * 8, (size_t)pn * sizeof(double));
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (pthr > 1 && bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(amark);
    return oom ? -1 : 0;
}

static inline double mp2_rmp2_row_diag(int64_t n, const double *restrict ka, const double *restrict ktr,
    const double *restrict evb, double eija) {
    double s = 0.0;
    int64_t b = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t ve = vdupq_n_f64(eija);
    const float64x2_t v2 = vdupq_n_f64(2.0);
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    for (; b + 4 <= n; b += 4) {
        const float64x2_t a0 = vld1q_f64(ka + b), t0 = vld1q_f64(ktr + b), d0 = vsubq_f64(ve, vld1q_f64(evb + b));
        const float64x2_t a1 = vld1q_f64(ka + b + 2), t1 = vld1q_f64(ktr + b + 2), d1 = vsubq_f64(ve, vld1q_f64(evb + b + 2));
        acc0 = vaddq_f64(acc0, vdivq_f64(vmulq_f64(a0, vfmsq_f64(t0, v2, a0)), d0));
        acc1 = vaddq_f64(acc1, vdivq_f64(vmulq_f64(a1, vfmsq_f64(t1, v2, a1)), d1));
    }
    const float64x2_t sum = vaddq_f64(acc0, acc1);
    s = -(vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d ve = _mm256_set1_pd(eija);
    const __m256d v2 = _mm256_set1_pd(2.0);
    __m256d acc = _mm256_setzero_pd();
    for (; b + 4 <= n; b += 4) {
        const __m256d a0 = _mm256_loadu_pd(ka + b);
        const __m256d t0 = _mm256_loadu_pd(ktr + b);
        const __m256d d0 = _mm256_sub_pd(ve, _mm256_loadu_pd(evb + b));
        acc = _mm256_add_pd(acc, _mm256_div_pd(_mm256_mul_pd(a0, _mm256_fmsub_pd(v2, a0, t0)), d0));
    }
    const __m128d lo = _mm256_castpd256_pd128(acc);
    const __m128d hi = _mm256_extractf128_pd(acc, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    s = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; b < n; b++) {
        const double kab = ka[b], kba = ktr[b];
        s += kab * (2.0 * kab - kba) / (eija - evb[b]);
    }
    return s;
}

static inline double mp2_rmp2_row_off(int64_t n, const double *restrict ka, const double *restrict ktr,
    const double *restrict evb, double eija) {
    double s = 0.0;
    int64_t b = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t ve = vdupq_n_f64(eija);
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    for (; b + 4 <= n; b += 4) {
        const float64x2_t a0 = vld1q_f64(ka + b), t0 = vld1q_f64(ktr + b), d0 = vsubq_f64(ve, vld1q_f64(evb + b));
        const float64x2_t a1 = vld1q_f64(ka + b + 2), t1 = vld1q_f64(ktr + b + 2), d1 = vsubq_f64(ve, vld1q_f64(evb + b + 2));
        const float64x2_t num0 = vfmaq_f64(vmulq_f64(t0, t0), a0, vsubq_f64(a0, t0));
        const float64x2_t num1 = vfmaq_f64(vmulq_f64(t1, t1), a1, vsubq_f64(a1, t1));
        acc0 = vaddq_f64(acc0, vdivq_f64(num0, d0));
        acc1 = vaddq_f64(acc1, vdivq_f64(num1, d1));
    }
    const float64x2_t sum = vaddq_f64(acc0, acc1);
    s = 2.0 * (vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d ve = _mm256_set1_pd(eija);
    __m256d acc = _mm256_setzero_pd();
    for (; b + 4 <= n; b += 4) {
        const __m256d a0 = _mm256_loadu_pd(ka + b);
        const __m256d t0 = _mm256_loadu_pd(ktr + b);
        const __m256d d0 = _mm256_sub_pd(ve, _mm256_loadu_pd(evb + b));
        const __m256d num = _mm256_fmadd_pd(a0, _mm256_sub_pd(a0, t0), _mm256_mul_pd(t0, t0));
        acc = _mm256_add_pd(acc, _mm256_div_pd(num, d0));
    }
    const __m128d lo = _mm256_castpd256_pd128(acc);
    const __m128d hi = _mm256_extractf128_pd(acc, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    s = 2.0 * _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; b < n; b++) {
        const double kab = ka[b], kba = ktr[b];
        s += 2.0 * (kab * (kab - kba) + kba * kba) / (eija - evb[b]);
    }
    return s;
}

static inline double mp2_sq_row(int64_t n, const double *restrict ka, const double *restrict evb, double eija) {
    double s = 0.0;
    int64_t b = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t ve = vdupq_n_f64(eija);
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    for (; b + 4 <= n; b += 4) {
        const float64x2_t a0 = vld1q_f64(ka + b), d0 = vsubq_f64(ve, vld1q_f64(evb + b));
        const float64x2_t a1 = vld1q_f64(ka + b + 2), d1 = vsubq_f64(ve, vld1q_f64(evb + b + 2));
        acc0 = vaddq_f64(acc0, vdivq_f64(vmulq_f64(a0, a0), d0));
        acc1 = vaddq_f64(acc1, vdivq_f64(vmulq_f64(a1, a1), d1));
    }
    const float64x2_t sum = vaddq_f64(acc0, acc1);
    s = vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d ve = _mm256_set1_pd(eija);
    __m256d acc = _mm256_setzero_pd();
    for (; b + 4 <= n; b += 4) {
        const __m256d a0 = _mm256_loadu_pd(ka + b);
        const __m256d d0 = _mm256_sub_pd(ve, _mm256_loadu_pd(evb + b));
        acc = _mm256_add_pd(acc, _mm256_div_pd(_mm256_mul_pd(a0, a0), d0));
    }
    const __m128d lo = _mm256_castpd256_pd128(acc);
    const __m128d hi = _mm256_extractf128_pd(acc, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    s = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; b < n; b++) {
        const double kab = ka[b];
        s += (kab * kab) / (eija - evb[b]);
    }
    return s;
}

static inline double mp2_diff_sq_row(int64_t n, const double *restrict ka, const double *restrict ktr,
    const double *restrict evb, double eija) {
    double s = 0.0;
    int64_t b = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t ve = vdupq_n_f64(eija);
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    for (; b + 4 <= n; b += 4) {
        const float64x2_t df0 = vsubq_f64(vld1q_f64(ka + b), vld1q_f64(ktr + b));
        const float64x2_t df1 = vsubq_f64(vld1q_f64(ka + b + 2), vld1q_f64(ktr + b + 2));
        const float64x2_t d0 = vsubq_f64(ve, vld1q_f64(evb + b));
        const float64x2_t d1 = vsubq_f64(ve, vld1q_f64(evb + b + 2));
        acc0 = vaddq_f64(acc0, vdivq_f64(vmulq_f64(df0, df0), d0));
        acc1 = vaddq_f64(acc1, vdivq_f64(vmulq_f64(df1, df1), d1));
    }
    const float64x2_t sum = vaddq_f64(acc0, acc1);
    s = vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d ve = _mm256_set1_pd(eija);
    __m256d acc = _mm256_setzero_pd();
    for (; b + 4 <= n; b += 4) {
        const __m256d df0 = _mm256_sub_pd(_mm256_loadu_pd(ka + b), _mm256_loadu_pd(ktr + b));
        const __m256d d0 = _mm256_sub_pd(ve, _mm256_loadu_pd(evb + b));
        acc = _mm256_add_pd(acc, _mm256_div_pd(_mm256_mul_pd(df0, df0), d0));
    }
    const __m128d lo = _mm256_castpd256_pd128(acc);
    const __m128d hi = _mm256_extractf128_pd(acc, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    s = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; b < n; b++) {
        const double diff = ka[b] - ktr[b];
        s += (diff * diff) / (eija - evb[b]);
    }
    return s;
}

static inline double mp2_rmp2_diag_pair_e(int64_t v, const double *restrict k_ii, int64_t ldk, double eii,
    const double *restrict ev) {
    double pair_e = 0.0;
    for (int64_t a = 0; a < v; a++) {
        const double eiia = eii - ev[a];
        const double *restrict row = k_ii + a * ldk;
        const double kaa = row[a];
        pair_e += (kaa * kaa) / (eiia - ev[a]) + 2.0 * mp2_sq_row(a, row, ev, eiia);
    }
    return pair_e;
}

static inline double mp2_rmp2_pair_e(int64_t v, const double *restrict k_ij, int64_t ldk, double eij,
    const double *restrict ev) {
    double pair_e = 0.0;
    enum { MP2_TILE = 16 };
    double kt[MP2_TILE * MP2_TILE];
    for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
        const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
        for (int64_t bi_t = 0; bi_t < na; bi_t++) {
            const double *restrict kb = k_ij + (a0 + bi_t) * ldk + a0;
            for (int64_t ai = 0; ai < na; ai++)
                kt[ai * MP2_TILE + bi_t] = kb[ai];
        }
        for (int64_t ai = 0; ai < na; ai++)
            pair_e += mp2_rmp2_row_diag(na, k_ij + (a0 + ai) * ldk + a0, kt + ai * MP2_TILE, ev + a0, eij - ev[a0 + ai]);
        for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
            const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
            for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                const double *restrict kb = k_ij + (b0 + bi_t) * ldk + a0;
                for (int64_t ai = 0; ai < na; ai++)
                    kt[ai * MP2_TILE + bi_t] = kb[ai];
            }
            for (int64_t ai = 0; ai < na; ai++)
                pair_e += mp2_rmp2_row_off(nb, k_ij + (a0 + ai) * ldk + b0, kt + ai * MP2_TILE, ev + b0, eij - ev[a0 + ai]);
        }
    }
    return pair_e;
}

static inline double mp2_ump2_ss_pair_e(int64_t v, const double *restrict k_ij, int64_t ldk, double eij,
    const double *restrict ev) {
    double pair_e = 0.0;
    enum { MP2_TILE = 16 };
    double kt[MP2_TILE * MP2_TILE];
    for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
        const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
        for (int64_t bi_t = 0; bi_t < na; bi_t++) {
            const double *restrict kb = k_ij + (a0 + bi_t) * ldk + a0;
            for (int64_t ai = 0; ai < na; ai++)
                kt[ai * MP2_TILE + bi_t] = kb[ai];
        }
        for (int64_t ai = 0; ai < na; ai++) {
            const int64_t rem = na - (ai + 1);
            if (rem > 0)
                pair_e += mp2_diff_sq_row(rem, k_ij + (a0 + ai) * ldk + a0 + ai + 1,
                    kt + ai * MP2_TILE + ai + 1, ev + a0 + ai + 1, eij - ev[a0 + ai]);
        }
        for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
            const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
            for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                const double *restrict kb = k_ij + (b0 + bi_t) * ldk + a0;
                for (int64_t ai = 0; ai < na; ai++)
                    kt[ai * MP2_TILE + bi_t] = kb[ai];
            }
            for (int64_t ai = 0; ai < na; ai++)
                pair_e += mp2_diff_sq_row(nb, k_ij + (a0 + ai) * ldk + b0, kt + ai * MP2_TILE, ev + b0, eij - ev[a0 + ai]);
        }
    }
    return pair_e;
}

static inline double mp2_ump2_ab_pair_e(int64_t va, int64_t vb, const double *restrict k_ij, int64_t ldk, double eij,
    const double *restrict eva, const double *restrict evb) {
    double pair_e = 0.0;
    for (int64_t a = 0; a < va; a++)
        pair_e += mp2_sq_row(vb, k_ij + a * ldk, evb, eij - eva[a]);
    return pair_e;
}

static int64_t mp2_occ_batch(int64_t o, int64_t v, int64_t nfit, size_t batch_bytes) {
    const size_t one_o_bytes = (size_t)(nfit * v) * sizeof(double);
    if (one_o_bytes == 0 || (size_t)o * one_o_bytes <= batch_bytes)
        return o;
    const size_t half_bytes = batch_bytes / 2;
    int64_t ob = (half_bytes >= one_o_bytes) ? (int64_t)(half_bytes / one_o_bytes) : 1;
    if (ob < 1)
        ob = 1;
    if (ob > o)
        ob = o;
    return ob;
}

static int64_t mp2_occ_tile(int64_t v1, int64_t v2, int64_t ob_lim, int nth) {
    enum { MP2_TILE_MAX = 8 };
    const size_t tile_bytes = 8ULL << 20;
    const size_t pair_bytes = (size_t)(v1 * v2) * sizeof(double);
    int64_t nb = 1;
    if (pair_bytes > 0 && pair_bytes < tile_bytes) {
        nb = (int64_t)sqrt((double)(tile_bytes / pair_bytes));
        if (nb > MP2_TILE_MAX)
            nb = MP2_TILE_MAX;
        if (nb < 1)
            nb = 1;
    }
    while (nb > 1) {
        const int64_t nblk = (ob_lim + nb - 1) / nb;
        if (nblk * (nblk + 1) / 2 >= (int64_t)nth * 2)
            break;
        nb--;
    }
    if (nb > ob_lim)
        nb = ob_lim;
    return nb > 0 ? nb : 1;
}

static inline double mp2_tile_eval(const gdft_blas *bl, gdft_gpu_dev *gpu, int64_t nfit, int64_t v, int64_t mb,
    int64_t nb, int64_t i_off, int64_t j_off, int diag_blk, int rmp2_mode, const double *bi_blk,
    const double *bj_blk, const double *eo, const double *ev, double *k_blk) {
    const int64_t ldk = nb * v;
    if (diag_blk) {
        if (!gpu || gdft_gpu_dsyrk_ozaki_try(gpu, 1, 0, mb * v, nfit, 1.0, bi_blk, nfit, 0.0, k_blk, ldk, NULL) != GDFT_GPU_OK)
            gdft_runtime_dsyrk(bl, LOWER, NO_TRANS, mb * v, nfit, 1.0, bi_blk, nfit, 0.0, k_blk, ldk);
    } else {
        if (!gpu || gdft_gpu_ozaki_dgemm_try(gpu, 0, 1, mb * v, nb * v, nfit, 1.0, bi_blk, nfit, bj_blk, nfit, 0.0, k_blk, ldk, NULL) != GDFT_GPU_OK)
            gdft_runtime_dgemm(bl, NO_TRANS, TRANS, mb * v, nb * v, nfit, 1.0, bi_blk, nfit, bj_blk, nfit, 0.0,
                k_blk, ldk);
    }
    double local_e = 0.0;
    if (diag_blk) {
        for (int64_t il = 0; il < mb; il++) {
            const double ei = eo[i_off + il];
            const int64_t jl_end = rmp2_mode ? (il + 1) : il;
            for (int64_t jl = 0; jl < jl_end; jl++) {
                const double eij = ei + eo[j_off + jl];
                const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                if (rmp2_mode) {
                    local_e += (il == jl) ? mp2_rmp2_diag_pair_e(v, k_ij, ldk, eij, ev)
                                          : 2.0 * mp2_rmp2_pair_e(v, k_ij, ldk, eij, ev);
                } else {
                    local_e += mp2_ump2_ss_pair_e(v, k_ij, ldk, eij, ev);
                }
            }
        }
    } else {
        for (int64_t il = 0; il < mb; il++) {
            const double ei = eo[i_off + il];
            for (int64_t jl = 0; jl < nb; jl++) {
                const double eij = ei + eo[j_off + jl];
                const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                local_e += rmp2_mode ? (2.0 * mp2_rmp2_pair_e(v, k_ij, ldk, eij, ev))
                                     : mp2_ump2_ss_pair_e(v, k_ij, ldk, eij, ev);
            }
        }
    }
    return local_e;
}

static int mp2_sym_spin_run(const gdft_blas *bl, gdft_gpu_dev *gpu, int64_t nfit, int64_t n, int64_t nmo,
    int64_t core, int64_t o, int64_t v, const double *dfb_ri, const double *C, const double *es, int rmp2_mode,
    size_t batch_bytes, int nthreads, double *ec_out) {
    if ((rmp2_mode && o <= 0) || (!rmp2_mode && o < 2) || v <= 0)
        return 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    const int64_t ob = mp2_occ_batch(o, v, nfit, batch_bytes);
    double *bi_buf = gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double));
    double *bj_buf = (ob < o) ? gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double)) : bi_buf;
    if (!bi_buf || !bj_buf) {
        if (bj_buf && bj_buf != bi_buf)
            gdft_big_free(bj_buf);
        gdft_big_free(bi_buf);
        return -1;
    }
    const int64_t nb_occ = mp2_occ_tile(v, v, ob, nth);
    const gdft_mark rmark = gdft_arena_mark();
    double *ev = gdft_take((size_t)v * sizeof(double));
    double *eo = gdft_take((size_t)o * sizeof(double));
    if (!ev || !eo) {
        gdft_arena_free(rmark);
        if (bj_buf != bi_buf)
            gdft_big_free(bj_buf);
        gdft_big_free(bi_buf);
        return -1;
    }
    for (int64_t a = 0; a < v; a++)
        ev[a] = es[core + o + a];
    for (int64_t i = 0; i < o; i++)
        eo[i] = es[core + i];
    double ec = 0.0;
    int oom = 0;
    const int64_t nblk_o = (o + ob - 1) / ob;
    int bi_loaded = 0;
    for (int64_t ib = 0; ib < nblk_o && !oom; ib++) {
        const int64_t i0 = ib * ob;
        const int64_t ni = o - i0 < ob ? o - i0 : ob;
        if (!bi_loaded) {
            if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, o, i0, ni, v, dfb_ri, C, bi_buf, nthreads) != 0) {
                oom = 1;
                break;
            }
            bi_loaded = 1;
        }
        int next_bi_ready = 0;
        for (int64_t step = 0; step < (nblk_o - ib) && !oom; step++) {
            const int64_t jb = (step == 0) ? ib : (nblk_o - step);
            const int64_t j0 = jb * ob;
            const int64_t nj = o - j0 < ob ? o - j0 : ob;
            const double *bj_use = (jb == ib) ? bi_buf : bj_buf;
            if (jb != ib) {
                if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, o, j0, nj, v, dfb_ri, C, bj_buf, nthreads) != 0) {
                    oom = 1;
                    break;
                }
                if (jb == ib + 1)
                    next_bi_ready = 1;
            }
            const int64_t nbi = (ni + nb_occ - 1) / nb_occ;
            const int64_t nbj = (nj + nb_occ - 1) / nb_occ;
            const int64_t ntiles = (jb == ib) ? (nbi * (nbi + 1) / 2) : (nbi * nbj);
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
            {
                GDFT_SPAN_STAGE(sp_c, "mp2", "contract");
#pragma omp parallel num_threads(nth) reduction(| : oom) reduction(+ : ec)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    double *k_blk = gdft_take((size_t)(nb_occ * v) * (size_t)(nb_occ * v) * sizeof(double));
                    if (!k_blk)
                        oom = 1;
#pragma omp for schedule(dynamic, 1)
                    for (int64_t tidx = 0; tidx < ntiles; tidx++) {
                        if (!k_blk)
                            continue;
                        int64_t bi_id, bj_id;
                        if (jb == ib) {
                            bi_id = (int64_t)((sqrt(8.0 * (double)tidx + 1.0) - 1.0) * 0.5);
                            while ((bi_id + 1) * (bi_id + 2) / 2 <= tidx)
                                bi_id++;
                            while (bi_id * (bi_id + 1) / 2 > tidx)
                                bi_id--;
                            bj_id = tidx - bi_id * (bi_id + 1) / 2;
                        } else {
                            bi_id = tidx / nbj;
                            bj_id = tidx % nbj;
                        }
                        const int64_t il0 = bi_id * nb_occ, jl0 = bj_id * nb_occ;
                        const int64_t mb = (ni - il0) < nb_occ ? (ni - il0) : nb_occ;
                        const int64_t nb = (nj - jl0) < nb_occ ? (nj - jl0) : nb_occ;
                        const int diag_blk = (jb == ib && bi_id == bj_id);
                        if (diag_blk && !rmp2_mode && mb < 2)
                            continue;
                        ec += mp2_tile_eval(bl, gpu, nfit, v, mb, nb, i0 + il0, j0 + jl0, diag_blk, rmp2_mode,
                            bi_buf + il0 * v * nfit, bj_use + jl0 * v * nfit, eo, ev, k_blk);
                    }
                    gdft_arena_free(tmark);
                }
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
        }
        if (next_bi_ready && bj_buf != bi_buf) {
            double *tmp = bi_buf;
            bi_buf = bj_buf;
            bj_buf = tmp;
            bi_loaded = 1;
        } else {
            bi_loaded = 0;
        }
    }
    gdft_arena_free(rmark);
    if (bj_buf != bi_buf)
        gdft_big_free(bj_buf);
    gdft_big_free(bi_buf);
    if (oom)
        return -1;
    *ec_out += ec;
    return 0;
}

static int mp2_ump2_ab_run(const gdft_blas *bl, gdft_gpu_dev *gpu, int64_t nfit, int64_t n, int64_t nmo,
    int64_t core, int64_t oa, int64_t va, int64_t ob, int64_t vb, const double *dfb_ri, const double *ca,
    const double *cb, const double *ea, const double *eb, size_t batch_bytes, int nthreads, double *ec_out) {
    if (oa <= 0 || va <= 0 || ob <= 0 || vb <= 0)
        return 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    const size_t half_bytes = batch_bytes / 2;
    const size_t one_a = (size_t)(nfit * va) * sizeof(double);
    const size_t one_b = (size_t)(nfit * vb) * sizeof(double);
    int64_t oba = (one_a > 0 && half_bytes >= one_a) ? (int64_t)(half_bytes / one_a) : 1;
    int64_t obb = (one_b > 0 && half_bytes >= one_b) ? (int64_t)(half_bytes / one_b) : 1;
    if (oba > oa)
        oba = oa;
    if (obb > ob)
        obb = ob;
    double *ba_buf = gdft_big_alloc((size_t)(oba * nfit * va) * sizeof(double));
    double *bb_buf = gdft_big_alloc((size_t)(obb * nfit * vb) * sizeof(double));
    if (!ba_buf || !bb_buf) {
        gdft_big_free(bb_buf);
        gdft_big_free(ba_buf);
        return -1;
    }
    const int64_t nb_ab = mp2_occ_tile(va, vb, oba < obb ? oba : obb, nth);
    const gdft_mark rmark = gdft_arena_mark();
    double *eva = gdft_take((size_t)va * sizeof(double));
    double *evb = gdft_take((size_t)vb * sizeof(double));
    if (!eva || !evb) {
        gdft_arena_free(rmark);
        gdft_big_free(bb_buf);
        gdft_big_free(ba_buf);
        return -1;
    }
    for (int64_t a = 0; a < va; a++)
        eva[a] = ea[core + oa + a];
    for (int64_t b = 0; b < vb; b++)
        evb[b] = eb[core + ob + b];
    double ec = 0.0;
    int oom = 0;
    for (int64_t ia0 = 0; ia0 < oa && !oom; ia0 += oba) {
        const int64_t nia = oa - ia0 < oba ? oa - ia0 : oba;
        if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, oa, ia0, nia, va, dfb_ri, ca, ba_buf, nthreads) != 0) {
            oom = 1;
            break;
        }
        for (int64_t jb0 = 0; jb0 < ob && !oom; jb0 += obb) {
            const int64_t njb = ob - jb0 < obb ? ob - jb0 : obb;
            if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, ob, jb0, njb, vb, dfb_ri, cb, bb_buf, nthreads) != 0) {
                oom = 1;
                break;
            }
            const int64_t nbi = (nia + nb_ab - 1) / nb_ab;
            const int64_t nbj = (njb + nb_ab - 1) / nb_ab;
            const int64_t ntiles = nbi * nbj;
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(| : oom) reduction(+ : ec)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *k_blk = gdft_take((size_t)(nb_ab * va) * (size_t)(nb_ab * vb) * sizeof(double));
                if (!k_blk)
                    oom = 1;
#pragma omp for schedule(dynamic, 1)
                for (int64_t tidx = 0; tidx < ntiles; tidx++) {
                    if (!k_blk)
                        continue;
                    const int64_t bi_id = tidx / nbj, bj_id = tidx % nbj;
                    const int64_t il0 = bi_id * nb_ab, jl0 = bj_id * nb_ab;
                    const int64_t mb = (nia - il0) < nb_ab ? (nia - il0) : nb_ab;
                    const int64_t nb = (njb - jl0) < nb_ab ? (njb - jl0) : nb_ab;
                    const int64_t ldk = nb * vb;
                    if (!gpu || gdft_gpu_ozaki_dgemm_try(gpu, 0, 1, mb * va, nb * vb, nfit, 1.0,
                            ba_buf + il0 * va * nfit, nfit, bb_buf + jl0 * vb * nfit, nfit, 0.0, k_blk, ldk, NULL) != GDFT_GPU_OK)
                        gdft_runtime_dgemm(bl, NO_TRANS, TRANS, mb * va, nb * vb, nfit, 1.0,
                            ba_buf + il0 * va * nfit, nfit, bb_buf + jl0 * vb * nfit, nfit, 0.0, k_blk, ldk);
                    for (int64_t il = 0; il < mb; il++) {
                        const double ei = ea[core + ia0 + il0 + il];
                        for (int64_t jl = 0; jl < nb; jl++) {
                            const double eij = ei + eb[core + jb0 + jl0 + jl];
                            const double *k_ij = k_blk + (il * va) * ldk + jl * vb;
                            ec += mp2_ump2_ab_pair_e(va, vb, k_ij, ldk, eij, eva, evb);
                        }
                    }
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
        }
    }
    gdft_arena_free(rmark);
    gdft_big_free(bb_buf);
    gdft_big_free(ba_buf);
    if (oom)
        return -1;
    *ec_out += ec;
    return 0;
}

typedef struct {
    double q;
    int32_t i, j, i0, j0, ni, nj;
} mp2_sh_pair_t;

typedef struct {
    double w;
    int32_t sh;
} mp2_aux_ord_t;

static int mp2_sh_pair_cmp(const void *a, const void *b) {
    const mp2_sh_pair_t *x = (const mp2_sh_pair_t *)a, *y = (const mp2_sh_pair_t *)b;
    return x->q > y->q ? -1 : (x->q < y->q ? 1 : 0);
}

static int mp2_aux_ord_cmp(const void *a, const void *b) {
    const mp2_aux_ord_t *x = (const mp2_aux_ord_t *)a, *y = (const mp2_aux_ord_t *)b;
    return x->w > y->w ? -1 : (x->w < y->w ? 1 : 0);
}

/* Stream 3-center RI integrals directly into MO basis B(nfit, o*v) without materializing AO-pair DF tensor. */
static double *mp2_build_bov_direct(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dfit *df_ri, int64_t core, int64_t o, int64_t v, const double *C, int nthreads) {
    GDFT_SPAN_STAGE(sp_bov, "mp2", "bov_direct");
    const int64_t n = w->n, nmo = w->nmo, naux = df_ri->naux, nfit = df_ri->nfit, ov = o * v;
    if (o <= 0 || v <= 0 || naux <= 0 || nfit <= 0)
        return NULL;
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const int64_t norb = m->nbas, nbas = df_ri->nsh, naxsh = nbas - norb;
    const int64_t *offs = df_ri->offs;
    const double tol = job->dfit_tol > 0.0 ? job->dfit_tol : 1e-11;
    const double *aux_q = gdft_df_lazy_aux_q(df_ri->store);
    const int64_t npairs = norb * (norb + 1) / 2;
    const gdft_mark amk = gdft_arena_mark();
    double *co_t = gdft_take((size_t)(o * n) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    mp2_sh_pair_t *pairs = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(mp2_sh_pair_t));
    mp2_aux_ord_t *aord = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(mp2_aux_ord_t));
    double *jbuf = gdft_big_alloc((size_t)(naux * ov) * sizeof(double));
    if (!co_t || !cv || !pairs || !aord || !jbuf || !aux_q) {
        gdft_big_free(jbuf);
        gdft_arena_free(amk);
        return NULL;
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t mu = 0; mu < n; mu++)
            co_t[i * n + mu] = C[mu * nmo + core + i];
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o + a];
    double max_aq = 0.0;
    int64_t max_nk = 1, max_ao = 1;
    for (int64_t s = 0; s < norb; s++) {
        const int64_t ns = offs[s + 1] - offs[s];
        if (ns > max_ao)
            max_ao = ns;
    }
    for (int64_t a = 0; a < naxsh; a++) {
        const int64_t sh = norb + a;
        const int64_t nk = offs[sh + 1] - offs[sh];
        const int64_t nprim = df_ri->bas[sh * BAS_SLOTS + NPRIM_OF] > 0 ? df_ri->bas[sh * BAS_SLOTS + NPRIM_OF] : 1;
        if (nk > max_nk)
            max_nk = nk;
        if (aux_q[a] > max_aq)
            max_aq = aux_q[a];
        aord[a] = (mp2_aux_ord_t) { (double)(nk * nprim) * aux_q[a], (int32_t)sh };
    }
    qsort(aord, (size_t)naxsh, sizeof(mp2_aux_ord_t), mp2_aux_ord_cmp);
    int64_t nact = 0;
    double max_qp = 0.0;
    for (int64_t i = 0; i < norb; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double q = w->schwarz[i * norb + j];
            if (q * max_aq < tol)
                continue;
            if (q > max_qp)
                max_qp = q;
            pairs[nact++] = (mp2_sh_pair_t) {
                q, (int32_t)i, (int32_t)j, (int32_t)offs[i], (int32_t)offs[j],
                (int32_t)(offs[i + 1] - offs[i]), (int32_t)(offs[j + 1] - offs[j])
            };
        }
    }
    qsort(pairs, (size_t)nact, sizeof(mp2_sh_pair_t), mp2_sh_pair_cmp);
    void *opt = NULL;
    ci->opt_eri3c(&opt, (int *)m->atm, m->natm, df_ri->bas, (int)nbas, df_ri->env);
    const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, df_ri->bas, (int)nbas, df_ri->env);
    const mp2_cint_fn fn3 = (mp2_cint_fn)(uintptr_t)ci->eri3c;
    const int pthr = nthreads > 1 ? nthreads : 1;
    const int saved = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads)
        bl->set_threads(1);
    const int64_t nn = n * n;
    int oom = 0;
#pragma omp parallel num_threads(pthr) reduction(| : oom)
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *bfull = gdft_take((size_t)(max_nk * nn) * sizeof(double));
        double *tp = gdft_take((size_t)(max_nk * o * n) * sizeof(double));
        double *blk = gdft_take((size_t)(max_ao * max_ao * max_nk) * sizeof(double));
        double *work = gdft_take((size_t)(w3 > 0 ? w3 : 1) * sizeof(double));
        if (!bfull || !tp || !blk || !work)
            oom = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            if (!bfull || !tp || !blk || !work)
                continue;
            const int64_t k = aord[ak].sh;
            const int64_t k0 = offs[k] - n, nk = offs[k + 1] - offs[k];
            const double qk = aux_q[k - norb];
            double *restrict jdst = jbuf + (size_t)k0 * (size_t)ov;
            if (nact == 0 || max_qp * qk < tol) {
                memset(jdst, 0, (size_t)(nk * ov) * sizeof(double));
                continue;
            }
            memset(bfull, 0, (size_t)(nk * nn) * sizeof(double));
            for (int64_t r = 0; r < nact; r++) {
                if (pairs[r].q * qk < tol)
                    break;
                const int64_t i = pairs[r].i, j = pairs[r].j;
                const int64_t i0 = pairs[r].i0, j0 = pairs[r].j0, ni = pairs[r].ni, nj = pairs[r].nj;
                int shs[3] = { (int)j, (int)i, (int)k };
                if (!fn3(blk, NULL, shs, (int *)m->atm, m->natm, df_ri->bas, (int)nbas, df_ri->env, opt, work))
                    continue;
                const int64_t nij = ni * nj;
                if (i != j) {
                    for (int64_t c = 0; c < nk; c++) {
                        double *restrict fm = bfull + (size_t)c * (size_t)nn;
                        const double *restrict cb = blk + c * nij;
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t ia = i0 + a;
                            memcpy(fm + ia * n + j0, cb + a * nj, (size_t)nj * sizeof(double));
                            for (int64_t b = 0; b < nj; b++)
                                fm[(j0 + b) * n + ia] = cb[a * nj + b];
                        }
                    }
                } else {
                    for (int64_t c = 0; c < nk; c++) {
                        double *restrict fm = bfull + (size_t)c * (size_t)nn;
                        const double *restrict cb = blk + c * nij;
                        for (int64_t a = 0; a < ni; a++)
                            memcpy(fm + (i0 + a) * n + i0, cb + a * ni, (size_t)ni * sizeof(double));
                    }
                }
            }
            for (int64_t c = 0; c < nk; c++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, n, n, 1.0, co_t, n,
                    bfull + (size_t)c * (size_t)nn, n, 0.0, tp + (size_t)c * (size_t)(o * n), n);
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nk * o, v, n, 1.0, tp, n, cv, v, 0.0, jdst, v);
        }
        gdft_arena_free(tmk);
    }
    if (pthr > 1 && bl->set_threads && saved > 0)
        bl->set_threads(saved);
    ci->opt_del(&opt);
    gdft_arena_free(amk);
    mp2_reclaim_arenas(pthr);
    if (oom) {
        gdft_big_free(jbuf);
        return NULL;
    }
    double *bout = NULL;
    int ortho_rc = 1;
    if (df_ri->mf.low) {
        ortho_rc = gdft_df_ortho_chol(bl, &df_ri->mf, jbuf, ov, pthr);
        bout = jbuf;
    } else {
        ortho_rc = gdft_metfac_facs_pk(bl, &df_ri->mf, jbuf, ov, &bout, nthreads);
    }
    if (ortho_rc != 0) {
        gdft_big_free(jbuf);
        return NULL;
    }
    if (bout != jbuf)
        gdft_big_free(jbuf);
    return bout;
}

static int mp2_sym_contract_pov(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t o, int64_t v,
    const double *b_pov, const double *es, int rmp2_mode, int nthreads, double *ec_out) {
    GDFT_SPAN_STAGE(sp_c, "mp2", "contract");
    if ((rmp2_mode && o <= 0) || (!rmp2_mode && o < 2) || v <= 0)
        return 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    const int64_t ov = o * v;
    const int64_t nb_occ = mp2_occ_tile(v, v, o, nth);
    const int64_t nblk = (o + nb_occ - 1) / nb_occ;
    const int64_t ntiles = nblk * (nblk + 1) / 2;
    const gdft_mark rmark = gdft_arena_mark();
    double *ev = gdft_take((size_t)v * sizeof(double));
    double *eo = gdft_take((size_t)o * sizeof(double));
    if (!ev || !eo) {
        gdft_arena_free(rmark);
        return -1;
    }
    for (int64_t a = 0; a < v; a++)
        ev[a] = es[core + o + a];
    for (int64_t i = 0; i < o; i++)
        eo[i] = es[core + i];
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
    double ec = 0.0;
    int oom = 0;
#pragma omp parallel num_threads(nth) reduction(| : oom) reduction(+ : ec)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *k_blk = gdft_take((size_t)(nb_occ * v) * (size_t)(nb_occ * v) * sizeof(double));
        if (!k_blk)
            oom = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t tidx = 0; tidx < ntiles; tidx++) {
            if (!k_blk)
                continue;
            int64_t bi_id = (int64_t)((sqrt(8.0 * (double)tidx + 1.0) - 1.0) * 0.5);
            while ((bi_id + 1) * (bi_id + 2) / 2 <= tidx)
                bi_id++;
            while (bi_id * (bi_id + 1) / 2 > tidx)
                bi_id--;
            const int64_t bj_id = tidx - bi_id * (bi_id + 1) / 2;
            const int64_t i0 = bi_id * nb_occ, j0 = bj_id * nb_occ;
            const int64_t mb = (o - i0) < nb_occ ? (o - i0) : nb_occ;
            const int64_t nb = (o - j0) < nb_occ ? (o - j0) : nb_occ;
            const int64_t ldk = nb * v;
            const double *bi = b_pov + i0 * v;
            const double *bj = b_pov + j0 * v;
            if (bi_id == bj_id) {
                bl->dsyrk(ROW_MAJOR, LOWER, TRANS, mb * v, nfit, 1.0, bi, ov, 0.0, k_blk, ldk);
                for (int64_t il = 0; il < mb; il++) {
                    const double ei = eo[i0 + il];
                    const int64_t jl_end = rmp2_mode ? (il + 1) : il;
                    for (int64_t jl = 0; jl < jl_end; jl++) {
                        const double eij = ei + eo[j0 + jl];
                        const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                        if (rmp2_mode) {
                            ec += (il == jl) ? mp2_rmp2_diag_pair_e(v, k_ij, ldk, eij, ev)
                                             : 2.0 * mp2_rmp2_pair_e(v, k_ij, ldk, eij, ev);
                        } else {
                            ec += mp2_ump2_ss_pair_e(v, k_ij, ldk, eij, ev);
                        }
                    }
                }
            } else {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb * v, nb * v, nfit, 1.0, bi, ov, bj, ov, 0.0, k_blk, ldk);
                for (int64_t il = 0; il < mb; il++) {
                    const double ei = eo[i0 + il];
                    for (int64_t jl = 0; jl < nb; jl++) {
                        const double eij = ei + eo[j0 + jl];
                        const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                        ec += rmp2_mode ? (2.0 * mp2_rmp2_pair_e(v, k_ij, ldk, eij, ev))
                                        : mp2_ump2_ss_pair_e(v, k_ij, ldk, eij, ev);
                    }
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(rmark);
    if (oom)
        return -1;
    *ec_out += ec;
    return 0;
}

static int mp2_ab_contract_pov(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oa, int64_t va,
    int64_t ob, int64_t vb, const double *ba_pov, const double *bb_pov, const double *ea, const double *eb,
    int nthreads, double *ec_out) {
    GDFT_SPAN_STAGE(sp_c, "mp2", "contract");
    if (oa <= 0 || ob <= 0 || va <= 0 || vb <= 0)
        return 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    const int64_t ova = oa * va, ovb = ob * vb;
    const int64_t nb_ab = mp2_occ_tile(va, vb, oa < ob ? oa : ob, nth);
    const int64_t nbi = (oa + nb_ab - 1) / nb_ab;
    const int64_t nbj = (ob + nb_ab - 1) / nb_ab;
    const int64_t ntiles = nbi * nbj;
    const gdft_mark rmark = gdft_arena_mark();
    double *eva = gdft_take((size_t)va * sizeof(double));
    double *evb = gdft_take((size_t)vb * sizeof(double));
    if (!eva || !evb) {
        gdft_arena_free(rmark);
        return -1;
    }
    for (int64_t a = 0; a < va; a++)
        eva[a] = ea[core + oa + a];
    for (int64_t b = 0; b < vb; b++)
        evb[b] = eb[core + ob + b];
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
    double ec = 0.0;
    int oom = 0;
#pragma omp parallel num_threads(nth) reduction(| : oom) reduction(+ : ec)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *k_blk = gdft_take((size_t)(nb_ab * va) * (size_t)(nb_ab * vb) * sizeof(double));
        if (!k_blk)
            oom = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t tidx = 0; tidx < ntiles; tidx++) {
            if (!k_blk)
                continue;
            const int64_t bi_id = tidx / nbj, bj_id = tidx % nbj;
            const int64_t i0 = bi_id * nb_ab, j0 = bj_id * nb_ab;
            const int64_t mb = (oa - i0) < nb_ab ? (oa - i0) : nb_ab;
            const int64_t nb = (ob - j0) < nb_ab ? (ob - j0) : nb_ab;
            const int64_t ldk = nb * vb;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb * va, nb * vb, nfit, 1.0,
                ba_pov + i0 * va, ova, bb_pov + j0 * vb, ovb, 0.0, k_blk, ldk);
            for (int64_t il = 0; il < mb; il++) {
                const double ei = ea[core + i0 + il];
                for (int64_t jl = 0; jl < nb; jl++) {
                    const double eij = ei + eb[core + j0 + jl];
                    const double *k_ij = k_blk + (il * va) * ldk + jl * vb;
                    ec += mp2_ump2_ab_pair_e(va, vb, k_ij, ldk, eij, eva, evb);
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(rmark);
    if (oom)
        return -1;
    *ec_out += ec;
    return 0;
}

int gdft_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_corr) {
    GDFT_SPAN_FN("mp2");
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;
    if ((!w->dfb && !w->df_ri.store) || w->df.pack) {
        if ((ns == 1 || ns == 2) && job->ci && job->ci->eri)
            return mp2_exact_run(w, job, m, core, e_corr);
        return -1;
    }
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const double *dfb_ri = df_ri->store;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_ri->nfit;
    int rc = 0;
    double ec = 0.0;
    if (gdft_df_is_lazy_pk(dfb_ri) && job->ci && job->ci->eri3c && df_ri->bas && df_ri->env && df_ri->offs) {
        if (ns == 1) {
            const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
            double *b_pov = mp2_build_bov_direct(w, job, m, df_ri, core, o, v, w->C_f, nthreads);
            rc = (o > 0 && v > 0 && !b_pov) ? -1
                                            : mp2_sym_contract_pov(bl, nfit, core, o, v, b_pov, w->eps, 1, nthreads, &ec);
            gdft_big_free(b_pov);
        } else {
            const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
            const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
            double *ba = (oa > 0 && va > 0) ? mp2_build_bov_direct(w, job, m, df_ri, core, oa, va, w->C_f, nthreads) : NULL;
            double *bb = (ob > 0 && vb > 0) ? mp2_build_bov_direct(w, job, m, df_ri, core, ob, vb, w->C_f + n * nmo, nthreads) : NULL;
            if ((oa > 0 && va > 0 && !ba) || (ob > 0 && vb > 0 && !bb)) {
                rc = -1;
            } else {
                rc = mp2_sym_contract_pov(bl, nfit, core, oa, va, ba, w->eps, 0, nthreads, &ec);
                if (rc == 0)
                    rc = mp2_sym_contract_pov(bl, nfit, core, ob, vb, bb, w->eps + n, 0, nthreads, &ec);
                if (rc == 0)
                    rc = mp2_ab_contract_pov(bl, nfit, core, oa, va, ob, vb, ba, bb, w->eps, w->eps + n, nthreads, &ec);
            }
            gdft_big_free(bb);
            gdft_big_free(ba);
        }
    } else {
        const size_t batch_bytes = 128ULL << 20;
        gdft_gpu_dev *owned_gpu = NULL;
        gdft_gpu_dev *gpu = gdft_gpu_default_dev();
        if (!gpu && gdft_gpu_init_hw(0, &owned_gpu) == GDFT_GPU_OK)
            gpu = owned_gpu;
        if (ns == 1) {
            const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
            rc = mp2_sym_spin_run(bl, gpu, nfit, n, nmo, core, o, v, dfb_ri, w->C_f, w->eps, 1, batch_bytes, nthreads, &ec);
        } else {
            const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
            const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
            rc = mp2_sym_spin_run(bl, gpu, nfit, n, nmo, core, oa, va, dfb_ri, w->C_f, w->eps, 0, batch_bytes, nthreads, &ec);
            if (rc == 0)
                rc = mp2_sym_spin_run(bl, gpu, nfit, n, nmo, core, ob, vb, dfb_ri, w->C_f + n * nmo, w->eps + n, 0, batch_bytes, nthreads, &ec);
            if (rc == 0)
                rc = mp2_ump2_ab_run(bl, gpu, nfit, n, nmo, core, oa, va, ob, vb, dfb_ri, w->C_f, w->C_f + n * nmo,
                    w->eps, w->eps + n, batch_bytes, nthreads, &ec);
        }
        if (owned_gpu)
            gdft_gpu_shutdown(owned_gpu);
    }
    mp2_reclaim_arenas(nthreads);
    if (rc != 0)
        return -1;
    *e_corr = ec;
    return 0;
}

/* Compute Fock response potential V[P] = J(P_tot) - cx_s * K(P_s) + V_xc(P) for one or two spin channels. */
/* Compute K[P] = sum_q B_q P B_q for symmetric P via spectral split P = L_p L_p^T - L_n L_n^T
 * and BLAS-3 dgemm + dsyrk (2x faster even at full rank, 5x-15x faster on low-rank MP2/Z-vector densities). */
static int mp2_df_k_sym(const gdft_blas *bl, int64_t nfit, int64_t n, const double *dfb,
    const double *p_ao, int nthreads, double *k_out) {
    const int64_t nn = n * n;
    memset(k_out, 0, (size_t)nn * sizeof(double));
    if (nfit <= 0 || n <= 0)
        return 0;
    const gdft_mark km = gdft_arena_mark();
    double *p_sym = gdft_take((size_t)nn * sizeof(double));
    double *evals = gdft_take((size_t)n * sizeof(double));
    if (!p_sym || !evals) {
        gdft_arena_free(km);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        p_sym[i * n + i] = p_ao[i * n + i];
        for (int64_t j = i + 1; j < n; j++) {
            const double avg = 0.5 * (p_ao[i * n + j] + p_ao[j * n + i]);
            p_sym[i * n + j] = avg;
            p_sym[j * n + i] = avg;
        }
    }
    if (gdft_eigh(bl, n, p_sym, evals) != 0) {
        gdft_arena_free(km);
        return -1;
    }
    int64_t rp = 0, rn = 0;
    for (int64_t k = 0; k < n; k++) {
        if (evals[k] > 1e-12) rp++;
        else if (evals[k] < -1e-12) rn++;
    }
    if (rp == 0 && rn == 0) {
        gdft_arena_free(km);
        return 0;
    }
    double *lp = rp > 0 ? gdft_take((size_t)(n * rp) * sizeof(double)) : NULL;
    double *ln = rn > 0 ? gdft_take((size_t)(n * rn) * sizeof(double)) : NULL;
    if ((rp > 0 && !lp) || (rn > 0 && !ln)) {
        gdft_arena_free(km);
        return -1;
    }
    /* gdft_eigh stores eigenvectors as rows of p_sym: v_k[mu] = p_sym[k * n + mu] */
    int64_t ip = 0, in = 0;
    for (int64_t k = 0; k < n; k++) {
        if (evals[k] > 1e-12) {
            const double sc = sqrt(evals[k]);
            const double *vk = p_sym + k * n;
            for (int64_t mu = 0; mu < n; mu++) lp[mu * rp + ip] = sc * vk[mu];
            ip++;
        } else if (evals[k] < -1e-12) {
            const double sc = sqrt(-evals[k]);
            const double *vk = p_sym + k * n;
            for (int64_t mu = 0; mu < n; mu++) ln[mu * rn + in] = sc * vk[mu];
            in++;
        }
    }
    const int nth_k = (nthreads > 1 && nfit > 1) ? nthreads : 1;
    const size_t k_stride = ((size_t)nn + 15u) & ~(size_t)15u;
    double *k_parts = (nth_k > 1) ? gdft_take_zeros((size_t)nth_k * k_stride * sizeof(double)) : NULL;
    if (nth_k > 1 && !k_parts) {
        gdft_arena_free(km);
        return -1;
    }
    const int sv = (nth_k > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth_k > 1 && bl->set_threads)
        bl->set_threads(1);
    const int is_pk = gdft_df_is_pk(dfb);
#pragma omp parallel num_threads(nth_k)
    {
        const gdft_mark tm = gdft_arena_mark();
        const int64_t rmax = rp > rn ? rp : rn;
        double *tmp = gdft_take((size_t)(n * rmax) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        double *loc = k_parts ? (k_parts + (size_t)gdft_tid() * k_stride) : k_out;
        if (tmp && (!is_pk || bfull)) {
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < nfit; p++) {
                const double *bp = dfb + p * nn;
                if (is_pk) {
                    gdft_df_pk_unpack_one(dfb, p, bfull);
                    bp = bfull;
                }
                if (rp > 0) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, rp, n, 1.0, bp, n, lp, rp, 0.0, tmp, rp);
                    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, rp, 1.0, tmp, rp, 1.0, loc, n);
                }
                if (rn > 0) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, rn, n, 1.0, bp, n, ln, rn, 0.0, tmp, rn);
                    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, rn, -1.0, tmp, rn, 1.0, loc, n);
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (nth_k > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
    if (k_parts) {
        for (int t = 0; t < nth_k; t++) {
            const double *loc = k_parts + (size_t)t * k_stride;
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i; j < n; j++)
                    k_out[i * n + j] += loc[i * n + j];
        }
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            k_out[j * n + i] = k_out[i * n + j];
    gdft_arena_free(km);
    return 0;
}

int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *p_ao, const double *xc_map, double *const *v_out) {
    if (!p_ao || !p_ao[0] || !v_out || !v_out[0] || (m->nspin == 2 && (!p_ao[1] || !v_out[1])))
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const double hyb = (double)job->func->hyb_x;
    const double kx = ns == 1 ? 0.5 * hyb : hyb;

    const gdft_mark fmark = gdft_arena_mark();
    double *p_tot = gdft_take((size_t)nn * sizeof(double));
    double *coul = gdft_take((size_t)nn * sizeof(double));
    if (!p_tot || !coul)
        return gdft_arena_free(fmark), -1;
    for (int64_t e = 0; e < nn; e++)
        p_tot[e] = (double)p_ao[0][e] + (ns == 2 ? (double)p_ao[1][e] : 0.0);
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, p_tot, 1, NULL, coul, nthreads);
    for (int s = 0; s < ns; s++)
        for (int64_t e = 0; e < nn; e++)
            v_out[s][e] = (double)coul[e];
    gdft_arena_free(fmark);

    if (hyb != 0.0) {
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        for (int s = 0; s < ns; s++) {
            const gdft_mark kmark = gdft_arena_mark();
            double *k_mat = gdft_take_zeros((size_t)nn * sizeof(double));
            if (!k_mat || mp2_df_k_sym(bl, nfit, n, w->dfb, p_ao[s], nthreads, k_mat) != 0)
                return gdft_arena_free(kmark), -1;
            for (int64_t e = 0; e < nn; e++)
                v_out[s][e] -= kx * k_mat[e];
            gdft_arena_free(kmark);
            (void)saved;
        }
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        const gdft_mark xmark = gdft_arena_mark();
        double *p_all = gdft_take((size_t)(ns * nn) * sizeof(double));
        double *f_in = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *f_out = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *vxc = gdft_take((size_t)(ns * nn) * sizeof(double));
        if (!p_all || !f_in || !f_out || !vxc)
            return gdft_arena_free(xmark), -1;
        for (int s = 0; s < ns; s++)
            memcpy(p_all + s * nn, p_ao[s], (size_t)nn * sizeof(double));
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, p_all, nthreads, f_in);
        if (!status) {
            if (ns == 1) {
                const double *from[4];
                double *to[4];
                for (int64_t a = 0; a < nc; a++)
                    from[a] = f_in + a * np, to[a] = f_out + a * np;
                gdft_xc_map(nc, np, xc_map, np, from, to);
                /* p_ao[0] is spin-summed (2 * P_alpha), whereas td_kern_map(ns=1) maps d(rho_alpha) -> d(v_alpha). */
                for (int64_t e = 0; e < nc * np; e++)
                    f_out[e] *= 0.5;
                memset(f_out + nc * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
            } else {
                const double *from[8];
                double *to[8];
                for (int s = 0; s < 2; s++)
                    for (int64_t a = 0; a < nc; a++)
                        from[s * nc + a] = f_in + (s * 5 + a) * np, to[s * nc + a] = f_out + (s * 5 + a) * np;
                gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                for (int s = 0; s < 2; s++)
                    memset(f_out + (s * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int s = 0; s < ns; s++)
                for (int64_t e = 0; e < nn; e++)
                    v_out[s][e] += vxc[s * nn + e];
        gdft_arena_free(xmark);
        if (status)
            return -1;
    }
    return 0;
}

/* Batched Fock response potential V[P_x] = J(P_tot_x) - cx_s * K(P_x,s) + V_xc(P_x) for nx matrices.
 * p_all_xs and v_out_xs have shape (nx, ns, nn). */
int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nx, const double *p_all_xs, const double *xc_map, double *v_out_xs) {
    if (nx <= 0)
        return 0;
    if (!p_all_xs || !v_out_xs)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const double hyb = (double)job->func->hyb_x;
    const double kx = ns == 1 ? 0.5 * hyb : hyb;

    const gdft_mark bmark = gdft_arena_mark();
    double *p_tot = gdft_take((size_t)(nx * nn) * sizeof(double));
    double *coul = gdft_take((size_t)(nx * nn) * sizeof(double));
    if (!p_tot || !coul)
        return gdft_arena_free(bmark), -1;
    for (int64_t x = 0; x < nx; x++) {
        const double *p0 = p_all_xs + (x * ns) * nn;
        const double *p1 = ns == 2 ? p_all_xs + (x * ns + 1) * nn : NULL;
        double *dst = p_tot + x * nn;
        if (p1) {
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)p0[e] + (double)p1[e];
        } else {
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)p0[e];
        }
    }
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, p_tot, nx, NULL, coul, nthreads);
    for (int64_t x = 0; x < nx; x++)
        for (int s = 0; s < ns; s++) {
            double *dst = v_out_xs + (x * ns + s) * nn;
            const double *src = coul + x * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)src[e];
        }
    gdft_arena_free(bmark);

    if (hyb != 0.0) {
        const int64_t nxs = nx * ns;
        if (nthreads > 1 && nxs >= (int64_t)nthreads) {
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *loc = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t xs = 0; xs < nxs; xs++) {
                    if (!loc) continue;
                    if (mp2_df_k_sym(bl, nfit, n, w->dfb, p_all_xs + xs * nn, 1, loc) == 0) {
                        double *vx = v_out_xs + xs * nn;
#pragma omp simd
                        for (int64_t e = 0; e < nn; e++)
                            vx[e] -= kx * loc[e];
                    }
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
        } else {
            const gdft_mark kmark = gdft_arena_mark();
            double *loc = gdft_take((size_t)nn * sizeof(double));
            if (!loc)
                return gdft_arena_free(kmark), -1;
            for (int64_t xs = 0; xs < nxs; xs++) {
                if (mp2_df_k_sym(bl, nfit, n, w->dfb, p_all_xs + xs * nn, nthreads, loc) != 0)
                    return gdft_arena_free(kmark), -1;
                double *vx = v_out_xs + xs * nn;
#pragma omp simd
                for (int64_t e = 0; e < nn; e++)
                    vx[e] -= kx * loc[e];
            }
            gdft_arena_free(kmark);
        }
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        const int64_t nmat = nx * ns;
        const gdft_mark xmark = gdft_arena_mark();
        double *f_in = gdft_take((size_t)(nmat * 5 * np) * sizeof(double));
        double *f_out = gdft_take((size_t)(nmat * 5 * np) * sizeof(double));
        double *vxc = gdft_take((size_t)(nmat * nn) * sizeof(double));
        if (!f_in || !f_out || !vxc)
            return gdft_arena_free(xmark), -1;
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, p_all_xs, nthreads, f_in);
        if (!status) {
            for (int64_t x = 0; x < nx; x++) {
                if (ns == 1) {
                    const double *from[4];
                    double *to[4];
                    for (int64_t a = 0; a < nc; a++)
                        from[a] = f_in + (x * 5 + a) * np, to[a] = f_out + (x * 5 + a) * np;
                    gdft_xc_map(nc, np, xc_map, np, from, to);
                    for (int64_t e = 0; e < nc * np; e++)
                        f_out[x * 5 * np + e] *= 0.5;
                    memset(f_out + (x * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
                } else {
                    const double *from[8];
                    double *to[8];
                    for (int t = 0; t < 2; t++)
                        for (int64_t a = 0; a < nc; a++)
                            from[t * nc + a] = f_in + ((x * 2 + t) * 5 + a) * np,
                                          to[t * nc + a] = f_out + ((x * 2 + t) * 5 + a) * np;
                    gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                    for (int t = 0; t < 2; t++)
                        memset(f_out + ((x * 2 + t) * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
                }
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int64_t e = 0; e < nmat * nn; e++)
                v_out_xs[e] += vxc[e];
        gdft_arena_free(xmark);
        if (status)
            return -1;
    }
    return 0;
}

/* Transform M_fit (nfit, nfit) -> scale * R M_fit R^T (naux, naux) into metric (double). */
int mp2_metric_aux(const gdft_blas *bl, const gdft_metfac *mf, const double *m_fit, double scale,
    double *metric, int nthreads) {
    const int64_t naux = mf->naux, nfit = mf->nfit;
    const gdft_mark mmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(naux * naux + 1) * sizeof(double));
    double *tmp2 = gdft_take_zeros((size_t)(naux * naux + 1) * sizeof(double));
    if (!tmp || !tmp2)
        return gdft_arena_free(mmark), -1;
    if (mf->low) {
        double *dt = gdft_take((size_t)(naux * naux) * sizeof(double));
        double *dt2 = gdft_take((size_t)(naux * naux) * sizeof(double));
        if (dt && dt2) {
            for (int64_t e = 0; e < naux * naux; e++)
                dt[e] = (double)m_fit[e];
            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, mf->low, naux, dt, naux);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    dt2[p * naux + q] = mf->scl[q] * dt[q * naux + p];
            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, mf->low, naux, dt2, naux);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] += scale * 0.5 * (mf->scl[p] * dt2[p * naux + q] + mf->scl[q] * dt2[q * naux + p]);
        }
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nfit, nfit, 1.0, mf->rm12, nfit, m_fit, nfit, 0.0, tmp, nfit);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0, tmp, nfit, mf->rm12, nfit, 0.0, tmp2, naux);
        for (int64_t p = 0; p < naux; p++)
            for (int64_t q = 0; q < naux; q++)
                metric[p * naux + q] += scale * 0.5 * (double)(tmp2[p * naux + q] + tmp2[q * naux + p]);
    }
    gdft_arena_free(mmark);
    (void)nthreads;
    return 0;
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for restricted MP2. */
int mp2_pdm_rmp2_scs(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double c_os, double c_ss, double *p_oo, double *p_vv, double *gamma, int nthreads) {
    const double c_d = c_os + c_ss, c_x = c_ss;
    const int64_t vv2 = vv * vv;
    const int nth_p = nthreads > 1 ? nthreads : 1;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    const size_t full_bytes = (size_t)oo * (size_t)oo * (size_t)vv2 * sizeof(double);
    const size_t full_cap = (nthreads > 8 ? ((size_t)6u << 30) : ((size_t)512u << 20));
    /* Triangular (i >= j) fast path: 2x fewer bi^T @ bj GEMMs and full 48-core saturation across pairs & gamma. */
    if (oo >= 2 && full_bytes <= full_cap && full_cap > 0) {
        double *t_all = gdft_big_alloc(full_bytes);
        double *tt_all = t_all ? gdft_big_alloc(full_bytes) : NULL;
        if (t_all && tt_all) {
            const int64_t npair = oo * (oo + 1) / 2;
            const size_t pv_stride = ((size_t)vv2 + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            int64_t *pi_arr = gdft_take((size_t)npair * sizeof(int64_t));
            int64_t *pj_arr = gdft_take((size_t)npair * sizeof(int64_t));
            double *pv_parts = gdft_take_zeros((size_t)nth_p * pv_stride * sizeof(double));
            double *ev_shared = gdft_take((size_t)vv * sizeof(double));
            for (int64_t a = 0; a < vv; a++) ev_shared[a] = (double)eps[core + oo + a];
            for (int64_t i = 0, pidx = 0; i < oo; i++)
                for (int64_t j = 0; j <= i; j++, pidx++)
                    pi_arr[pidx] = i, pj_arr[pidx] = j;
            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth_p)
            {
                double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
#pragma omp for schedule(dynamic, 1)
                for (int64_t pidx = 0; pidx < npair; pidx++) {
                    const int64_t i = pi_arr[pidx], j = pj_arr[pidx];
                    const double *bi = b_ov + i * nfit * vv, *bj = b_ov + j * nfit * vv;
                    /* Store in (j, i, vv2) layout so p_oo[i, k] = -2 * sum_j TT(j, i) @ T(j, k)^T is contiguous! */
                    double *tji = t_all + (j * oo + i) * vv2;
                    double *ttji = tt_all + (j * oo + i) * vv2;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bi, vv, bj, vv, 0.0, tji, vv);
                    const double eij = (double)eps[core + i] + (double)eps[core + j];
                    for (int64_t a = 0; a < vv; a++) {
                        const double eija = eij - ev_shared[a];
                        double *restrict tar = tji + a * vv;
#pragma omp simd
                        for (int64_t b = 0; b < vv; b++)
                            tar[b] /= (eija - ev_shared[b]);
                    }
                    for (int64_t a = 0; a < vv; a++) {
                        const double *restrict tar = tji + a * vv;
                        double *restrict ttr = ttji + a * vv;
                        for (int64_t b = 0; b < vv; b++)
                            ttr[b] = c_d * tar[b] - c_x * tji[b * vv + a];
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, ttji, vv, tji, vv, 1.0, pv_loc, vv);
                    if (i > j) {
                        double *tij = t_all + (i * oo + j) * vv2;
                        double *ttij = tt_all + (i * oo + j) * vv2;
                        for (int64_t a = 0; a < vv; a++)
                            for (int64_t b = 0; b < vv; b++) {
                                tij[b * vv + a] = tji[a * vv + b];
                                ttij[b * vv + a] = ttji[a * vv + b];
                            }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, ttij, vv, tij, vv, 1.0, pv_loc, vv);
                    }
                }
            }
            /* Lock-free parallel gamma accumulation over (i, q-block) -> 48/48 cores! */
            const int64_t qb_g = 128;
            const int64_t nqb = (nfit + qb_g - 1) / qb_g;
#pragma omp parallel for collapse(2) num_threads(nth_p) schedule(static)
            for (int64_t i = 0; i < oo; i++) {
                for (int64_t qb = 0; qb < nqb; qb++) {
                    const int64_t q0 = qb * qb_g;
                    const int64_t qn = (nfit - q0) < qb_g ? (nfit - q0) : qb_g;
                    double *gi = gamma + (i * nfit + q0) * vv;
                    for (int64_t j = 0; j < oo; j++) {
                        const double *bj = b_ov + (j * nfit + q0) * vv;
                        const double *ttji = tt_all + (j * oo + i) * vv2;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, qn, vv, vv, 1.0, bj, vv, ttji, vv, 1.0, gi, vv);
                    }
                }
            }
            /* Parallel p_vv reduction */
#pragma omp parallel for num_threads(nth_p) schedule(static)
            for (int64_t e = 0; e < vv2; e++) {
                double acc = 0.0;
                for (int t = 0; t < nth_p; t++) acc += pv_parts[(size_t)t * pv_stride + e];
                p_vv[e] += acc;
            }
            if (bl->set_threads) bl->set_threads(saved > 0 ? saved : nthreads);
            for (int64_t j = 0; j < oo; j++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0, tt_all + j * oo * vv2, vv2,
                    t_all + j * oo * vv2, vv2, 1.0, p_oo, oo);
            gdft_arena_free(pmark);
            gdft_big_free(t_all), gdft_big_free(tt_all);
            return 0;
        }
        gdft_big_free(t_all), gdft_big_free(tt_all);
    }
    double *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    double *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    if (!t_buf || !tt_buf)
        return gdft_big_free(t_buf), gdft_big_free(tt_buf), -1;
    /* Reuse pv_parts across all j (eliminates oo redundant zeroings & reductions) and use dynamic scheduling. */
    const size_t pv_stride = ((size_t)vv2 + 15u) & ~(size_t)15u;
    const gdft_mark pmark = gdft_arena_mark();
    double *pv_parts = gdft_take_zeros((size_t)nth_p * pv_stride * sizeof(double));
    double *ev_shared = gdft_take((size_t)vv * sizeof(double));
    for (int64_t a = 0; a < vv; a++)
        ev_shared[a] = (double)eps[core + oo + a];
    for (int64_t j = 0; j < oo; j++) {
        const double *bj = b_ov + j * nfit * vv;
        const double ej = (double)eps[core + j];
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nth_p)
        {
            double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < oo; i++) {
                const double *bi = b_ov + i * nfit * vv;
                double *ti = t_buf + i * vv2, *tti = tt_buf + i * vv2;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bi, vv, bj, vv, 0.0, ti, vv);
                const double eij = (double)eps[core + i] + ej;
                for (int64_t a = 0; a < vv; a++) {
                    const double eija = eij - ev_shared[a];
                    double *restrict tar = ti + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tar[b] /= (eija - ev_shared[b]);
                }
                for (int64_t a = 0; a < vv; a++) {
                    const double *restrict tar = ti + a * vv;
                    double *restrict ttr = tti + a * vv;
for (int64_t b = 0; b < vv; b++)
                        ttr[b] = c_d * tar[b] - c_x * ti[b * vv + a];
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, tti, vv, ti, vv, 1.0, pv_loc, vv);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0, bj, vv, tti, vv, 1.0,
                    gamma + i * nfit * vv, vv);
            }
        }
        if (bl->set_threads)
            bl->set_threads(saved > 0 ? saved : nthreads);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0, tt_buf, vv2, t_buf, vv2, 1.0, p_oo, oo);
    }
    for (int t = 0; t < nth_p; t++) {
        const double *pv_loc = pv_parts + (size_t)t * pv_stride;
        for (int64_t e = 0; e < vv2; e++)
            p_vv[e] += pv_loc[e];
    }
    gdft_arena_free(pmark);
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    return 0;
}

int mp2_pdm_rmp2(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double *p_oo, double *p_vv, double *gamma, int nthreads) {
    return mp2_pdm_rmp2_scs(bl, nfit, core, oo, vv, eps, b_ov, 1.0, 1.0, p_oo, p_vv, gamma, nthreads);
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for unrestricted MP2. */
int mp2_pdm_ump2(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o, const int64_t *v,
    const double *eps, const double *const *b_ov, double *const *p_oo, double *const *p_vv, double *const *gamma,
    int nthreads) {
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    for (int s = 0; s < 2; s++) {
        const int64_t os = o[s], vs = v[s], vs2 = vs * vs;
        if (os < 2 || vs <= 0)
            continue;
        double *t_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        if (!t_buf)
            return -1;
        const double *es = eps + s * n;
        for (int64_t j = 0; j < os; j++) {
            const double *bj = b_ov[s] + j * nfit * vs;
            const double ej = (double)es[core + j];
            if (bl->set_threads)
                bl->set_threads(1);
            const int nth_s = nthreads > 1 ? nthreads : 1;
            const size_t pv_stride = ((size_t)vs2 + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            double *pv_parts = gdft_take_zeros((size_t)nth_s * pv_stride * sizeof(double));
#pragma omp parallel num_threads(nth_s)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
                double *k_loc = gdft_take((size_t)vs2 * sizeof(double));
                double *ev = gdft_take((size_t)vs * sizeof(double));
                for (int64_t a = 0; a < vs; a++)
                    ev[a] = (double)es[core + os + a];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < os; i++) {
                    double *ti = t_buf + i * vs2;
                    if (i == j) {
                        memset(ti, 0, (size_t)vs2 * sizeof(double));
                        continue;
                    }
                    const double *bi = b_ov[s] + i * nfit * vs;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0, bi, vs, bj, vs, 0.0, k_loc, vs);
                    const double eij = (double)es[core + i] + ej;
                    for (int64_t a = 0; a < vs; a++) {
                        const double eija = eij - ev[a];
                        const double *restrict ka = k_loc + a * vs;
                        double *restrict tar = ti + a * vs;
                        for (int64_t b = 0; b < vs; b++)
                            tar[b] = (ka[b] - k_loc[b * vs + a]) / (eija - ev[b]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vs, vs, vs, 0.5, ti, vs, ti, vs, 1.0, pv_loc, vs);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vs, vs, 0.5, bj, vs, ti, vs, 1.0,
                        gamma[s] + i * nfit * vs, vs);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_s; t++) {
                const double *pv_loc = pv_parts + (size_t)t * pv_stride;
                for (int64_t e = 0; e < vs2; e++)
                    p_vv[s][e] += pv_loc[e];
            }
            gdft_arena_free(pmark);
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -0.5, t_buf, vs2, t_buf, vs2, 1.0, p_oo[s], os);
        }
        gdft_big_free(t_buf);
    }
    if (o[0] > 0 && o[1] > 0 && v[0] > 0 && v[1] > 0) {
        const int64_t oa = o[0], ob = o[1], va = v[0], vb = v[1], vab = va * vb;
        double *t_buf = gdft_big_alloc((size_t)((oa > ob ? oa : ob) * vab) * sizeof(double));
        if (!t_buf)
            return -1;
        for (int64_t j = 0; j < ob; j++) {
            const double *bj = b_ov[1] + j * nfit * vb;
            const double ej = (double)eps[n + core + j];
            if (bl->set_threads)
                bl->set_threads(1);
            const int nth_ab = nthreads > 1 ? nthreads : 1;
            const size_t pva_stride = ((size_t)(va * va) + 15u) & ~(size_t)15u;
            const size_t pvb_stride = ((size_t)(vb * vb) + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            double *pva_parts = gdft_take_zeros((size_t)nth_ab * pva_stride * sizeof(double));
            double *pvb_parts = gdft_take_zeros((size_t)nth_ab * pvb_stride * sizeof(double));
#pragma omp parallel num_threads(nth_ab)
            {
                const int tid = gdft_tid();
                const gdft_mark tmark = gdft_arena_mark();
                double *pva_loc = pva_parts + (size_t)tid * pva_stride;
                double *pvb_loc = pvb_parts + (size_t)tid * pvb_stride;
                double *evb = gdft_take((size_t)vb * sizeof(double));
                for (int64_t b = 0; b < vb; b++)
                    evb[b] = (double)eps[n + core + ob + b];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < oa; i++) {
                    const double *bi = b_ov[0] + i * nfit * va;
                    double *ti = t_buf + i * vab;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, bj, vb, 0.0, ti, vb);
                    const double eij = (double)eps[core + i] + ej;
                    for (int64_t a = 0; a < va; a++) {
                        const double eija = eij - (double)eps[core + oa + a];
                        double *restrict tar = ti + a * vb;
#pragma omp simd
                        for (int64_t b = 0; b < vb; b++)
                            tar[b] /= (eija - evb[b]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0, ti, vb, ti, vb, 1.0, pva_loc, va);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, va, 1.0, ti, vb, ti, vb, 1.0, pvb_loc, vb);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5, bj, vb, ti, vb, 1.0,
                        gamma[0] + i * nfit * va, va);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_ab; t++) {
                const double *pva_loc = pva_parts + (size_t)t * pva_stride;
                const double *pvb_loc = pvb_parts + (size_t)t * pvb_stride;
                for (int64_t e = 0; e < va * va; e++)
                    p_vv[0][e] += pva_loc[e];
                for (int64_t e = 0; e < vb * vb; e++)
                    p_vv[1][e] += pvb_loc[e];
            }
            gdft_arena_free(pmark);
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0, t_buf, vab, t_buf, vab, 1.0, p_oo[0], oa);
        }
        for (int64_t i = 0; i < oa; i++) {
            const double *bi = b_ov[0] + i * nfit * va;
            const double ei = (double)eps[core + i];
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *eva = gdft_take((size_t)va * sizeof(double));
                for (int64_t a = 0; a < va; a++)
                    eva[a] = (double)eps[core + oa + a];
#pragma omp for schedule(static)
                for (int64_t j = 0; j < ob; j++) {
                    const double *bj = b_ov[1] + j * nfit * vb;
                    double *tj = t_buf + j * vab;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, va, nfit, 1.0, bj, vb, bi, va, 0.0, tj, va);
                    const double eij = ei + (double)eps[n + core + j];
                    for (int64_t b = 0; b < vb; b++) {
                        const double eijb = eij - (double)eps[n + core + ob + b];
                        double *restrict tbr = tj + b * va;
#pragma omp simd
                        for (int64_t a = 0; a < va; a++)
                            tbr[a] /= (eijb - eva[a]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vb, va, 0.5, bi, va, tj, va, 1.0,
                        gamma[1] + j * nfit * vb, vb);
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0, t_buf, vab, t_buf, vab, 1.0, p_oo[1], ob);
        }
        gdft_big_free(t_buf);
    }
    return 0;
}

/* Compute Y_pi, Y_pa, orbital Lagrangian L_ov, core-active multipliers, and unrelaxed AO density P_unrel. */
int mp2_xc_setup(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    double **xc_map_out, double **xc_ground_out) {
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level ? 4 : 1;
    double *rho = malloc((size_t)(8 * np) * sizeof(double));
    double *xc_map = malloc((size_t)(ns * nc * ns * nc * np + 1) * sizeof(double));
    double *xc_ground = calloc((size_t)(ns * 5 * np + 1), sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !xc_map || !xc_ground || td_xc_ground(w, job, m, grid, rho, rho + 2 * np, &k);
    if (!status) {
        status = td_kern_map(&k, rho + 2 * np, np, nc, ns, 1.0, job->nthreads, xc_map);
        const double *grd = rho + 2 * np;
        if (ns == 1) {
            for (int64_t p_i = 0; p_i < np; p_i++)
                xc_ground[p_i] = k.v0[p_i];
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++)
                    xc_ground[(1 + x) * np + p_i] = (2.0 * k.h0[p_i] + k.h0[np + p_i]) * grd[x * np + p_i];
        } else {
            for (int64_t p_i = 0; p_i < np; p_i++) {
                xc_ground[p_i] = k.v0[p_i];
                xc_ground[5 * np + p_i] = k.v0[np + p_i];
            }
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++) {
                    xc_ground[(1 + x) * np + p_i] = 2.0 * k.h0[p_i] * grd[x * np + p_i] + k.h0[np + p_i] * grd[(3 + x) * np + p_i];
                    xc_ground[(6 + x) * np + p_i] = 2.0 * k.h0[2 * np + p_i] * grd[(3 + x) * np + p_i] + k.h0[np + p_i] * grd[x * np + p_i];
                }
        }
    }
    td_kern_free(&k);
    free(rho);
    if (status) {
        free(xc_map), free(xc_ground);
        return -1;
    }
    *xc_map_out = xc_map, *xc_ground_out = xc_ground;
    return 0;
}

/* Assemble MP2 energy-weighted density matrix W_MP2 (n, n) in AO basis. */

int mp2_select_aux_roles(const gdft_wfn *w, const gdft_dfit **df_jk, const gdft_dfit **df_ri) {
    if (!w)
        return -1;
    if (df_jk)
        *df_jk = &w->df;
    if (df_ri)
        *df_ri = (w->df_ri.store && !w->df_ri.pack) ? &w->df_ri : &w->df;
    return 0;
}


typedef struct {
    int64_t i, j;
    int64_t m_ij;
    int64_t npno;
    int64_t *dom_ij;
    double *d_ij;  /* (m_ij, npno) PNO coefficients in pair PAO domain */
    double *e_pno; /* (npno,) canonical PNO energies */
    double *k_pno; /* (npno, npno) exchange integrals K_ab^(ij) in PNO basis */
    double *t_pno; /* (npno, npno) amplitudes T_ab^(ij) in PNO basis */
    double *t_new; /* (npno, npno) next-iteration amplitudes */
    double e_pno_corr;
} dlpno_pair;

/* Open-shell UHF SparseMap DLPNO-MP2 (Saitow et al. 2017): alpha-alpha, beta-beta, and alpha-beta PNO pairs. */
static int dlpno_mp2_uhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dlpno_mp2_opts *opts, double *e_corr, gdft_dlpno_mp2_stats *stats) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o_s[2] = { m->nel[0] - core, m->nel[1] - core };
    const int64_t v_s[2] = { nmo - m->nel[0], nmo - m->nel[1] };
    if (o_s[0] <= 0 && o_s[1] <= 0) {
        *e_corr = 0.0;
        if (stats)
            memset(stats, 0, sizeof(*stats));
        return 0;
    }

    const double t_cut_pno = (opts && opts->t_cut_pno >= 0.0) ? opts->t_cut_pno : 3.33e-7;
    const double t_cut_pairs = (opts && opts->t_cut_pairs >= 0.0) ? opts->t_cut_pairs : 1.0e-4;
    const double t_cut_do = (opts && opts->t_cut_do >= 0.0) ? opts->t_cut_do : 1.0e-2;
    const double t_cut_mkn = (opts && opts->t_cut_mkn >= 0.0) ? opts->t_cut_mkn : 1.0e-3;
    const int max_boys = 200;

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nthreads);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark top = gdft_arena_mark();
    int *ao_atm = gdft_take((size_t)n * sizeof(int));
    for (int64_t s = 0; s < m->nbas; s++) {
        const int a = (int)m->sh_atm[s];
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
            ao_atm[mu] = a;
    }

    double *l_occ[2] = { NULL, NULL }, *f_oo[2] = { NULL, NULL };
    double *pao_ao[2] = { NULL, NULL }, *s_pao[2] = { NULL, NULL }, *f_pao[2] = { NULL, NULL };
    int *pao_atm[2] = { NULL, NULL };
    int64_t npao[2] = { 0, 0 };
    gdft_smap sm[2];
    memset(sm, 0, sizeof(sm));
    int sm_ok[2] = { 0, 0 };
    int boys_iters = 0;

    for (int sp = 0; sp < 2; sp++) {
        const int64_t o = o_s[sp], v = v_s[sp];
        if (o <= 0 || v <= 0)
            continue;
        const double *c_spin = w->C_f + (size_t)sp * (size_t)(n * nmo);
        const double *eps_spin = w->eps + (size_t)sp * (size_t)nmo;
        double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
        double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(c_occ + mu * o, c_spin + mu * nmo + core, (size_t)o * sizeof(double));
            memcpy(c_vir + mu * v, c_spin + mu * nmo + core + o, (size_t)v * sizeof(double));
        }
        l_occ[sp] = gdft_take((size_t)(n * o) * sizeof(double));
        double *u_occ = gdft_take((size_t)(o * o) * sizeof(double));
        if (o == 1) {
            memcpy(l_occ[sp], c_occ, (size_t)n * sizeof(double));
            u_occ[0] = 1.0;
        } else {
            double spr = 0.0;
            int bit = 0;
            if (gdft_boys_localize(bl, n, o, c_occ, dip, max_boys, 1.0e-8, l_occ[sp], u_occ, &spr, &bit) < 0) {
                if (sm_ok[0]) gdft_smap_free(&sm[0], job);
                gdft_arena_free(top);
                free(dip), free(ovlp);
                return -1;
            }
            boys_iters += bit;
        }
        f_oo[sp] = gdft_take_zeros((size_t)(o * o) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                double s = 0.0;
                for (int64_t p = 0; p < o; p++)
                    s += u_occ[p * o + i] * eps_spin[core + p] * u_occ[p * o + j];
                f_oo[sp][i * o + j] = s;
            }

        double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
        int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
        double *pao_invn = gdft_take((size_t)n * sizeof(double));
        pao_atm[sp] = gdft_take((size_t)n * sizeof(int));
        int64_t np = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            double n2 = 0.0;
            for (int64_t a = 0; a < v; a++) {
                const double x = v_raw[a * n + mu];
                n2 += x * x;
            }
            if (n2 > 1.0e-12) {
                pao_atm[sp][np] = ao_atm[mu];
                pao_src[np] = mu;
                pao_invn[np] = 1.0 / sqrt(n2);
                np++;
            }
        }
        npao[sp] = np;
        double *v_pao = gdft_take((size_t)(v * np) * sizeof(double));
        for (int64_t a = 0; a < v; a++)
            for (int64_t p = 0; p < np; p++)
                v_pao[a * np + p] = v_raw[a * n + pao_src[p]] * pao_invn[p];
        pao_ao[sp] = gdft_take((size_t)(n * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, v, 1.0, c_vir, v, v_pao, np, 0.0, pao_ao[sp], np);
        s_pao[sp] = gdft_take_zeros((size_t)(np * np) * sizeof(double));
        bl->dsyrk(ROW_MAJOR, UPPER, TRANS, np, v, 1.0, v_pao, np, 0.0, s_pao[sp], np);
        for (int64_t p = 0; p < np; p++)
            for (int64_t q = p + 1; q < np; q++)
                s_pao[sp][q * np + p] = s_pao[sp][p * np + q];
        double *ev_v = gdft_take((size_t)(v * np) * sizeof(double));
        for (int64_t a = 0; a < v; a++)
            for (int64_t p = 0; p < np; p++)
                ev_v[a * np + p] = eps_spin[core + o + a] * v_pao[a * np + p];
        f_pao[sp] = gdft_take((size_t)(np * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, v_pao, np, ev_v, np, 0.0, f_pao[sp], np);

        const double do_use = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_do;
        const double mkn_use = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_mkn;
        if (gdft_smap_init(&sm[sp], w, job, m, l_occ[sp], pao_ao[sp], pao_atm[sp], ovlp, o, np, do_use, mkn_use) != 0) {
            if (sp == 1 && sm_ok[0]) gdft_smap_free(&sm[0], job);
            gdft_arena_free(top);
            free(dip), free(ovlp);
            return -1;
        }
        sm_ok[sp] = 1;
    }

    double e_tot = 0.0, e_pno_corr = 0.0;
    int n_strong = 0, n_weak = 0, n_pairs_tot = 0;

    for (int sp = 0; sp < 2; sp++) {
        const int64_t o = o_s[sp], np = npao[sp];
        if (o < 2 || np <= 0 || !sm_ok[sp])
            continue;
        const int64_t nss = o * o;
        int64_t *mc_ss = gdft_take_zeros((size_t)nss * sizeof(int64_t));
        double **k_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **t_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **tn_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **e_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **c_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **sc_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        int *ss_strong = gdft_take_zeros((size_t)nss * sizeof(int));
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i + 1; j < o; j++) {
                n_pairs_tot++;
                const gdft_mark pm = gdft_arena_mark();
                uint8_t *use_p = gdft_take_zeros((size_t)np);
                for (int64_t k = sm[sp].pao_off[i]; k < sm[sp].pao_off[i + 1]; k++)
                    use_p[sm[sp].pao_idx[k]] = 1;
                for (int64_t k = sm[sp].pao_off[j]; k < sm[sp].pao_off[j + 1]; k++)
                    use_p[sm[sp].pao_idx[k]] = 1;
                int64_t *dom = gdft_take((size_t)np * sizeof(int64_t));
                int64_t m_ij = 0;
                for (int64_t p = 0; p < np; p++)
                    if (use_p[p])
                        dom[m_ij++] = p;
                if (m_ij <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *sl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *fl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *ws = gdft_take((size_t)m_ij * sizeof(double));
                for (int64_t r = 0; r < m_ij; r++)
                    for (int64_t c = 0; c < m_ij; c++) {
                        sl[r * m_ij + c] = s_pao[sp][dom[r] * np + dom[c]];
                        fl[r * m_ij + c] = f_pao[sp][dom[r] * np + dom[c]];
                    }
                if (gdft_eigh(bl, m_ij, sl, ws) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                int64_t mc = 0;
                for (int64_t k = 0; k < m_ij; k++)
                    if (ws[k] >= 1.0e-6)
                        mc++;
                if (mc <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *xm = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                int64_t col = 0;
                for (int64_t k = 0; k < m_ij; k++) {
                    if (ws[k] < 1.0e-6) continue;
                    const double invs = 1.0 / sqrt(ws[k]);
                    for (int64_t r = 0; r < m_ij; r++)
                        xm[r * mc + col] = sl[k * m_ij + r] * invs;
                    col++;
                }
                double *tf = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
                double *ec = gdft_take((size_t)mc * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, mc, m_ij, 1.0, fl, m_ij, xm, mc, 0.0, tf, mc);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, m_ij, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
                for (int64_t r = 0; r < mc; r++)
                    for (int64_t c = r + 1; c < mc; c++)
                        fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                if (gdft_eigh(bl, mc, fc, ec) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *uij = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, mc, mc, 1.0, xm, mc, fc, mc, 0.0, uij, mc);
                double *pao_sub = gdft_take((size_t)(n * m_ij) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t r = 0; r < m_ij; r++)
                        pao_sub[mu * m_ij + r] = pao_ao[sp][mu * np + dom[r]];
                double *c_can_ao = gdft_take((size_t)(n * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, m_ij, 1.0, pao_sub, m_ij, uij, mc, 0.0, c_can_ao, mc);

                double *li = gdft_take((size_t)n * sizeof(double));
                double *lj = gdft_take((size_t)n * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    li[mu] = l_occ[sp][mu * o + i];
                    lj[mu] = l_occ[sp][mu * o + j];
                }
                int64_t nfit_ij = 0, n_aux_sh = 0, n_aux_fn = 0;
                gdft_smap_pair_b_ov(&sm[sp], w, job, m, i, j, li, lj, c_can_ao, mc,
                    &nfit_ij, NULL, NULL, NULL, &n_aux_sh, NULL, &n_aux_fn);
                int64_t *aux_sh = gdft_take((size_t)(n_aux_sh > 0 ? n_aux_sh : 1) * sizeof(int64_t));
                double *rm12 = gdft_take((size_t)(n_aux_fn * n_aux_fn) * sizeof(double));
                double *bi = gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
                double *bj = gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
                if (gdft_smap_pair_b_ov(&sm[sp], w, job, m, i, j, li, lj, c_can_ao, mc,
                        &nfit_ij, bi, bj, aux_sh, &n_aux_sh, rm12, &n_aux_fn) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *k_can = gdft_take((size_t)(mc * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, nfit_ij, 1.0, bi, mc, bj, mc, 0.0, k_can, mc);

                const double fij = f_oo[sp][i * o + i] + f_oo[sp][j * o + j];
                double *t_as = gdft_take((size_t)(mc * mc) * sizeof(double));
                double ep_full = 0.0;
                for (int64_t a = 0; a < mc; a++) {
                    for (int64_t b = 0; b < mc; b++) {
                        const double kab = k_can[a * mc + b] - k_can[b * mc + a];
                        const double tab = -kab / (ec[a] + ec[b] - fij);
                        t_as[a * mc + b] = tab;
                        ep_full += 0.5 * tab * kab;
                    }
                }
                if (fabs(ep_full) < t_cut_pairs && fabs(f_oo[sp][i * o + j]) < 1.0e-4) {
                    e_tot += ep_full;
                    n_weak++;
                    gdft_arena_free(pm);
                    continue;
                }
                n_strong++;
                double *dmat = gdft_take((size_t)(mc * mc) * sizeof(double));
                double *occ = gdft_take((size_t)mc * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, mc, mc, 1.0, t_as, mc, t_as, mc, 0.0, dmat, mc);
                for (int64_t r = 0; r < mc; r++)
                    for (int64_t c = r + 1; c < mc; c++)
                        dmat[r * mc + c] = dmat[c * mc + r] = 0.5 * (dmat[r * mc + c] + dmat[c * mc + r]);
                if (gdft_eigh(bl, mc, dmat, occ) == 0 && t_cut_pno > 0.0) {
                    int64_t npno = 0;
                    for (int64_t k = 0; k < mc; k++)
                        if (occ[k] >= t_cut_pno)
                            npno++;
                    if (npno < 1) npno = 1;
                    double *dp = gdft_take((size_t)(mc * npno) * sizeof(double));
                    for (int64_t c = 0; c < npno; c++)
                        for (int64_t r = 0; r < mc; r++)
                            dp[r * npno + c] = dmat[(mc - 1 - c) * mc + r];
                    double *tmp1 = gdft_take((size_t)(mc * npno) * sizeof(double));
                    double *kp = gdft_take((size_t)(npno * npno) * sizeof(double));
                    double *fp = gdft_take((size_t)(npno * npno) * sizeof(double));
                    double *ep_ev = gdft_take((size_t)npno * sizeof(double));
                    for (int64_t r = 0; r < mc; r++)
                        for (int64_t c = 0; c < npno; c++)
                            tmp1[r * npno + c] = ec[r] * dp[r * npno + c];
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, mc, 1.0, dp, npno, tmp1, npno, 0.0, fp, npno);
                    for (int64_t r = 0; r < npno; r++)
                        for (int64_t c = r + 1; c < npno; c++)
                            fp[r * npno + c] = fp[c * npno + r] = 0.5 * (fp[r * npno + c] + fp[c * npno + r]);
                    if (gdft_eigh(bl, npno, fp, ep_ev) == 0) {
                        double *d_sc = gdft_take((size_t)(mc * npno) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, npno, npno, 1.0, dp, npno, fp, npno, 0.0, d_sc, npno);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mc, npno, mc, 1.0, k_can, mc, d_sc, npno, 0.0, tmp1, npno);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, mc, 1.0, d_sc, npno, tmp1, npno, 0.0, kp, npno);
                        double ep_pno = 0.0;
                        for (int64_t a = 0; a < npno; a++)
                            for (int64_t b = 0; b < npno; b++) {
                                const double kab = kp[a * npno + b] - kp[b * npno + a];
                                ep_pno -= 0.5 * kab * kab / (ep_ev[a] + ep_ev[b] - fij);
                            }
                        e_pno_corr += (ep_full - ep_pno);
                        const int64_t pidx = i * o + j;
                        ss_strong[pidx] = 1;
                        mc_ss[pidx] = npno;
                        double *s_k = gdft_scr(0, (size_t)(npno * npno) * sizeof(double));
                        double *s_t = gdft_scr(1, (size_t)(npno * npno) * sizeof(double));
                        double *s_e = gdft_scr(2, (size_t)npno * sizeof(double));
                        double *s_c = gdft_scr(3, (size_t)(n * npno) * sizeof(double));
                        double *s_sc = gdft_scr(4, (size_t)(n * npno) * sizeof(double));
                        for (int64_t a = 0; a < npno; a++)
                            for (int64_t b = 0; b < npno; b++) {
                                const double kab = kp[a * npno + b] - kp[b * npno + a];
                                s_k[a * npno + b] = kab;
                                s_t[a * npno + b] = -kab / (ep_ev[a] + ep_ev[b] - fij);
                            }
                        memcpy(s_e, ep_ev, (size_t)npno * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npno, mc, 1.0, c_can_ao, mc, d_sc, npno, 0.0, s_c, npno);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npno, n, 1.0, ovlp, n, s_c, npno, 0.0, s_sc, npno);
                        gdft_arena_free(pm);
                        k_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        t_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        tn_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        e_ss[pidx] = gdft_take((size_t)npno * sizeof(double));
                        c_ss[pidx] = gdft_take((size_t)(n * npno) * sizeof(double));
                        sc_ss[pidx] = gdft_take((size_t)(n * npno) * sizeof(double));
                        memcpy(k_ss[pidx], s_k, (size_t)(npno * npno) * sizeof(double));
                        memcpy(t_ss[pidx], s_t, (size_t)(npno * npno) * sizeof(double));
                        memcpy(e_ss[pidx], s_e, (size_t)npno * sizeof(double));
                        memcpy(c_ss[pidx], s_c, (size_t)(n * npno) * sizeof(double));
                        memcpy(sc_ss[pidx], s_sc, (size_t)(n * npno) * sizeof(double));
                        continue;
                    } else {
                        e_tot += ep_full;
                    }
                } else {
                    const int64_t pidx = i * o + j;
                    ss_strong[pidx] = 1;
                    mc_ss[pidx] = mc;
                    double *s_k = gdft_scr(0, (size_t)(mc * mc) * sizeof(double));
                    double *s_t = gdft_scr(1, (size_t)(mc * mc) * sizeof(double));
                    double *s_e = gdft_scr(2, (size_t)mc * sizeof(double));
                    double *s_c = gdft_scr(3, (size_t)(n * mc) * sizeof(double));
                    double *s_sc = gdft_scr(4, (size_t)(n * mc) * sizeof(double));
                    for (int64_t a = 0; a < mc; a++)
                        for (int64_t b = 0; b < mc; b++) {
                            const double kab = k_can[a * mc + b] - k_can[b * mc + a];
                            s_k[a * mc + b] = kab;
                            s_t[a * mc + b] = -kab / (ec[a] + ec[b] - fij);
                        }
                    memcpy(s_e, ec, (size_t)mc * sizeof(double));
                    memcpy(s_c, c_can_ao, (size_t)(n * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, ovlp, n, s_c, mc, 0.0, s_sc, mc);
                    gdft_arena_free(pm);
                    k_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    t_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    tn_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    e_ss[pidx] = gdft_take((size_t)mc * sizeof(double));
                    c_ss[pidx] = gdft_take((size_t)(n * mc) * sizeof(double));
                    sc_ss[pidx] = gdft_take((size_t)(n * mc) * sizeof(double));
                    memcpy(k_ss[pidx], s_k, (size_t)(mc * mc) * sizeof(double));
                    memcpy(t_ss[pidx], s_t, (size_t)(mc * mc) * sizeof(double));
                    memcpy(e_ss[pidx], s_e, (size_t)mc * sizeof(double));
                    memcpy(c_ss[pidx], s_c, (size_t)(n * mc) * sizeof(double));
                    memcpy(sc_ss[pidx], s_sc, (size_t)(n * mc) * sizeof(double));
                    continue;
                }
                gdft_arena_free(pm);
            }
        }
        /* Exact local LMP2 off-diagonal F_oo coupling iterations for same-spin pairs */
        for (int it = 0; it < 30; it++) {
            double max_d = 0.0;
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = i + 1; j < o; j++) {
                    const int64_t pidx = i * o + j;
                    if (!ss_strong[pidx]) continue;
                    const int64_t np_i = mc_ss[pidx];
                    const double fij = f_oo[sp][i * o + i] + f_oo[sp][j * o + j];
                    const gdft_mark im = gdft_arena_mark();
                    double *res = gdft_take((size_t)(np_i * np_i) * sizeof(double));
                    memcpy(res, k_ss[pidx], (size_t)(np_i * np_i) * sizeof(double));
                    for (int64_t k = 0; k < o; k++) {
                        if (k != i && k != j && fabs(f_oo[sp][i * o + k]) > 1e-12) {
                            const int64_t a0 = k < j ? k : j, b0 = k < j ? j : k;
                            const double sgn = k < j ? 1.0 : -1.0;
                            const int64_t qidx = a0 * o + b0;
                            if (ss_strong[qidx]) {
                                const int64_t nq = mc_ss[qidx];
                                double *s_pq = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                double *tmp = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np_i, nq, n, 1.0, c_ss[pidx], np_i, sc_ss[qidx], nq, 0.0, s_pq, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_i, nq, nq, 1.0, s_pq, nq, t_ss[qidx], nq, 0.0, tmp, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_i, np_i, nq, -sgn * f_oo[sp][i * o + k], tmp, nq, s_pq, nq, 1.0, res, np_i);
                            }
                        }
                        if (k != j && k != i && fabs(f_oo[sp][j * o + k]) > 1e-12) {
                            const int64_t a0 = i < k ? i : k, b0 = i < k ? k : i;
                            const double sgn = i < k ? 1.0 : -1.0;
                            const int64_t qidx = a0 * o + b0;
                            if (ss_strong[qidx]) {
                                const int64_t nq = mc_ss[qidx];
                                double *s_pq = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                double *tmp = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np_i, nq, n, 1.0, c_ss[pidx], np_i, sc_ss[qidx], nq, 0.0, s_pq, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_i, nq, nq, 1.0, s_pq, nq, t_ss[qidx], nq, 0.0, tmp, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_i, np_i, nq, -sgn * f_oo[sp][j * o + k], tmp, nq, s_pq, nq, 1.0, res, np_i);
                            }
                        }
                    }
                    for (int64_t a = 0; a < np_i; a++)
                        for (int64_t b = 0; b < np_i; b++) {
                            const double nv = -res[a * np_i + b] / (e_ss[pidx][a] + e_ss[pidx][b] - fij);
                            const double d = fabs(nv - t_ss[pidx][a * np_i + b]);
                            if (d > max_d) max_d = d;
                            tn_ss[pidx][a * np_i + b] = nv;
                        }
                    gdft_arena_free(im);
                }
            }
            for (int64_t p = 0; p < nss; p++)
                if (ss_strong[p])
                    memcpy(t_ss[p], tn_ss[p], (size_t)(mc_ss[p] * mc_ss[p]) * sizeof(double));
            if (max_d < 1e-10) break;
        }
        for (int64_t p = 0; p < nss; p++) {
            if (!ss_strong[p]) continue;
            const int64_t sz = mc_ss[p] * mc_ss[p];
            for (int64_t e = 0; e < sz; e++)
                e_tot += 0.5 * t_ss[p][e] * k_ss[p][e];
        }
    }

    if (o_s[0] > 0 && o_s[1] > 0 && npao[0] > 0 && npao[1] > 0 && sm_ok[0] && sm_ok[1]) {
        const int64_t oa = o_s[0], ob = o_s[1];
        const int64_t npa = npao[0], npb = npao[1];
        const int64_t nab = oa * ob;
        int64_t *mca_p = gdft_take_zeros((size_t)nab * sizeof(int64_t));
        int64_t *mcb_p = gdft_take_zeros((size_t)nab * sizeof(int64_t));
        double **ka_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ta_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **tn_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ea_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **eb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ca_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **cb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **sca_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **scb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        int *ab_strong = gdft_take_zeros((size_t)nab * sizeof(int));
        for (int64_t i = 0; i < oa; i++) {
            for (int64_t j = 0; j < ob; j++) {
                n_pairs_tot++;
                const gdft_mark pm = gdft_arena_mark();
                uint8_t *ua = gdft_take_zeros((size_t)npa);
                uint8_t *ub = gdft_take_zeros((size_t)npb);
                for (int64_t k = sm[0].pao_off[i]; k < sm[0].pao_off[i + 1]; k++) ua[sm[0].pao_idx[k]] = 1;
                for (int64_t k = sm[1].pao_off[j]; k < sm[1].pao_off[j + 1]; k++) ub[sm[1].pao_idx[k]] = 1;
                for (int64_t k = sm[1].atm_off[j]; k < sm[1].atm_off[j + 1]; k++) {
                    const int at = (int)sm[1].atm_idx[k];
                    for (int64_t p = 0; p < npa; p++) if (pao_atm[0][p] == at) ua[p] = 1;
                }
                for (int64_t k = sm[0].atm_off[i]; k < sm[0].atm_off[i + 1]; k++) {
                    const int at = (int)sm[0].atm_idx[k];
                    for (int64_t p = 0; p < npb; p++) if (pao_atm[1][p] == at) ub[p] = 1;
                }
                int64_t *dom_a = gdft_take((size_t)npa * sizeof(int64_t));
                int64_t *dom_b = gdft_take((size_t)npb * sizeof(int64_t));
                int64_t ma = 0, mb = 0;
                for (int64_t p = 0; p < npa; p++) if (ua[p]) dom_a[ma++] = p;
                for (int64_t p = 0; p < npb; p++) if (ub[p]) dom_b[mb++] = p;
                if (ma <= 0 || mb <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *c_can_a = NULL, *c_can_b = NULL, *ec_a = NULL, *ec_b = NULL;
                int64_t mca = 0, mcb = 0;
                for (int side = 0; side < 2; side++) {
                    const int64_t mm = side == 0 ? ma : mb;
                    const int64_t np_s = npao[side];
                    const int64_t *dm = side == 0 ? dom_a : dom_b;
                    double *sl = gdft_take((size_t)(mm * mm) * sizeof(double));
                    double *fl = gdft_take((size_t)(mm * mm) * sizeof(double));
                    double *ws = gdft_take((size_t)mm * sizeof(double));
                    for (int64_t r = 0; r < mm; r++)
                        for (int64_t c = 0; c < mm; c++) {
                            sl[r * mm + c] = s_pao[side][dm[r] * np_s + dm[c]];
                            fl[r * mm + c] = f_pao[side][dm[r] * np_s + dm[c]];
                        }
                    if (gdft_eigh(bl, mm, sl, ws) != 0) break;
                    int64_t mc = 0;
                    for (int64_t k = 0; k < mm; k++) if (ws[k] >= 1.0e-6) mc++;
                    if (mc <= 0) break;
                    double *xm = gdft_take((size_t)(mm * mc) * sizeof(double));
                    int64_t col = 0;
                    for (int64_t k = 0; k < mm; k++) {
                        if (ws[k] < 1.0e-6) continue;
                        const double invs = 1.0 / sqrt(ws[k]);
                        for (int64_t r = 0; r < mm; r++) xm[r * mc + col] = sl[k * mm + r] * invs;
                        col++;
                    }
                    double *tf = gdft_take((size_t)(mm * mc) * sizeof(double));
                    double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
                    double *ec = gdft_take((size_t)mc * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mm, mc, mm, 1.0, fl, mm, xm, mc, 0.0, tf, mc);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mm, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
                    for (int64_t r = 0; r < mc; r++)
                        for (int64_t c = r + 1; c < mc; c++)
                            fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                    if (gdft_eigh(bl, mc, fc, ec) != 0) break;
                    double *u = gdft_take((size_t)(mm * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mm, mc, mc, 1.0, xm, mc, fc, mc, 0.0, u, mc);
                    double *psub = gdft_take((size_t)(n * mm) * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t r = 0; r < mm; r++)
                            psub[mu * mm + r] = pao_ao[side][mu * np_s + dm[r]];
                    double *cc = gdft_take((size_t)(n * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, mm, 1.0, psub, mm, u, mc, 0.0, cc, mc);
                    if (side == 0) { c_can_a = cc; ec_a = ec; mca = mc; }
                    else { c_can_b = cc; ec_b = ec; mcb = mc; }
                }
                if (mca <= 0 || mcb <= 0 || !c_can_a || !c_can_b) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *li = gdft_take((size_t)n * sizeof(double));
                double *lj = gdft_take((size_t)n * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    li[mu] = l_occ[0][mu * oa + i];
                    lj[mu] = l_occ[1][mu * ob + j];
                }
                const int64_t nfit_g = w->df.nfit;
                double *bi = gdft_take((size_t)(nfit_g * mca) * sizeof(double));
                double *bj = gdft_take((size_t)(nfit_g * mcb) * sizeof(double));
                const int is_pk_g = gdft_df_is_pk(w->dfb);
                double *bfull_g = is_pk_g ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
                double *tmp_i = gdft_take((size_t)n * sizeof(double));
                double *tmp_j = gdft_take((size_t)n * sizeof(double));
                for (int64_t p = 0; p < nfit_g; p++) {
                    const double *bp = w->dfb + p * n * n;
                    if (is_pk_g && bfull_g) {
                        gdft_df_pk_unpack_one(w->dfb, p, bfull_g);
                        bp = bfull_g;
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bp, n, li, 1, 0.0, tmp_i, 1);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mca, 1, n, 1.0, c_can_a, mca, tmp_i, 1, 0.0, bi + p * mca, 1);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bp, n, lj, 1, 0.0, tmp_j, 1);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mcb, 1, n, 1.0, c_can_b, mcb, tmp_j, 1, 0.0, bj + p * mcb, 1);
                }
                double *k_ab = gdft_take((size_t)(mca * mcb) * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mca, mcb, nfit_g, 1.0, bi, mca, bj, mcb, 0.0, k_ab, mcb);
                const double fij = f_oo[0][i * oa + i] + f_oo[1][j * ob + j];
                double ep_full = 0.0;
                for (int64_t a = 0; a < mca; a++)
                    for (int64_t b = 0; b < mcb; b++) {
                        const double kab = k_ab[a * mcb + b];
                        ep_full -= (kab * kab) / (ec_a[a] + ec_b[b] - fij);
                    }
                if (fabs(ep_full) < t_cut_pairs) {
                    e_tot += ep_full;
                    n_weak++;
                } else {
                    n_strong++;
                    /* Store pair for exact LMP2 off-diagonal F_oo iteration */
                    const int64_t pidx = i * ob + j;
                    ab_strong[pidx] = 1;
                    mca_p[pidx] = mca;
                    mcb_p[pidx] = mcb;
                    double *s_k = gdft_scr(0, (size_t)(mca * mcb) * sizeof(double));
                    double *s_t = gdft_scr(1, (size_t)(mca * mcb) * sizeof(double));
                    double *s_ea = gdft_scr(2, (size_t)mca * sizeof(double));
                    double *s_eb = gdft_scr(3, (size_t)mcb * sizeof(double));
                    double *s_ca = gdft_scr(4, (size_t)(n * mca) * sizeof(double));
                    double *s_cb = gdft_scr(5, (size_t)(n * mcb) * sizeof(double));
                    double *s_sca = gdft_scr(6, (size_t)(n * mca) * sizeof(double));
                    double *s_scb = gdft_scr(7, (size_t)(n * mcb) * sizeof(double));
                    memcpy(s_k, k_ab, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(s_ea, ec_a, (size_t)mca * sizeof(double));
                    memcpy(s_eb, ec_b, (size_t)mcb * sizeof(double));
                    memcpy(s_ca, c_can_a, (size_t)(n * mca) * sizeof(double));
                    memcpy(s_cb, c_can_b, (size_t)(n * mcb) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mca, n, 1.0, ovlp, n, s_ca, mca, 0.0, s_sca, mca);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mcb, n, 1.0, ovlp, n, s_cb, mcb, 0.0, s_scb, mcb);
                    for (int64_t a = 0; a < mca; a++)
                        for (int64_t b = 0; b < mcb; b++)
                            s_t[a * mcb + b] = -k_ab[a * mcb + b] / (ec_a[a] + ec_b[b] - fij);
                    gdft_arena_free(pm);
                    ka_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    ta_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    tn_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    ea_p[pidx] = gdft_take((size_t)mca * sizeof(double));
                    eb_p[pidx] = gdft_take((size_t)mcb * sizeof(double));
                    ca_p[pidx] = gdft_take((size_t)(n * mca) * sizeof(double));
                    cb_p[pidx] = gdft_take((size_t)(n * mcb) * sizeof(double));
                    sca_p[pidx] = gdft_take((size_t)(n * mca) * sizeof(double));
                    scb_p[pidx] = gdft_take((size_t)(n * mcb) * sizeof(double));
                    memcpy(ka_p[pidx], s_k, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(ta_p[pidx], s_t, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(ea_p[pidx], s_ea, (size_t)mca * sizeof(double));
                    memcpy(eb_p[pidx], s_eb, (size_t)mcb * sizeof(double));
                    memcpy(ca_p[pidx], s_ca, (size_t)(n * mca) * sizeof(double));
                    memcpy(cb_p[pidx], s_cb, (size_t)(n * mcb) * sizeof(double));
                    memcpy(sca_p[pidx], s_sca, (size_t)(n * mca) * sizeof(double));
                    memcpy(scb_p[pidx], s_scb, (size_t)(n * mcb) * sizeof(double));
                    continue;
                }
                gdft_arena_free(pm);
            }
        }
        for (int it = 0; it < 30; it++) {
            double max_d = 0.0;
            for (int64_t i = 0; i < oa; i++) {
                for (int64_t j = 0; j < ob; j++) {
                    const int64_t pidx = i * ob + j;
                    if (!ab_strong[pidx]) continue;
                    const int64_t ma = mca_p[pidx], mb = mcb_p[pidx];
                    const double fij = f_oo[0][i * oa + i] + f_oo[1][j * ob + j];
                    const gdft_mark im = gdft_arena_mark();
                    double *res = gdft_take((size_t)(ma * mb) * sizeof(double));
                    memcpy(res, ka_p[pidx], (size_t)(ma * mb) * sizeof(double));
                    for (int64_t k = 0; k < oa; k++) {
                        if (k == i || fabs(f_oo[0][i * oa + k]) < 1e-12) continue;
                        const int64_t qidx = k * ob + j;
                        if (!ab_strong[qidx]) continue;
                        const int64_t qa = mca_p[qidx], qb = mcb_p[qidx];
                        double *sa = gdft_take((size_t)(ma * qa) * sizeof(double));
                        double *sb = gdft_take((size_t)(mb * qb) * sizeof(double));
                        double *tmp = gdft_take((size_t)(ma * qb) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ma, qa, n, 1.0, ca_p[pidx], ma, sca_p[qidx], qa, 0.0, sa, qa);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, qb, n, 1.0, cb_p[pidx], mb, scb_p[qidx], qb, 0.0, sb, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ma, qb, qa, 1.0, sa, qa, ta_p[qidx], qb, 0.0, tmp, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ma, mb, qb, -f_oo[0][i * oa + k], tmp, qb, sb, qb, 1.0, res, mb);
                    }
                    for (int64_t k = 0; k < ob; k++) {
                        if (k == j || fabs(f_oo[1][j * ob + k]) < 1e-12) continue;
                        const int64_t qidx = i * ob + k;
                        if (!ab_strong[qidx]) continue;
                        const int64_t qa = mca_p[qidx], qb = mcb_p[qidx];
                        double *sa = gdft_take((size_t)(ma * qa) * sizeof(double));
                        double *sb = gdft_take((size_t)(mb * qb) * sizeof(double));
                        double *tmp = gdft_take((size_t)(ma * qb) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ma, qa, n, 1.0, ca_p[pidx], ma, sca_p[qidx], qa, 0.0, sa, qa);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, qb, n, 1.0, cb_p[pidx], mb, scb_p[qidx], qb, 0.0, sb, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ma, qb, qa, 1.0, sa, qa, ta_p[qidx], qb, 0.0, tmp, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ma, mb, qb, -f_oo[1][j * ob + k], tmp, qb, sb, qb, 1.0, res, mb);
                    }
                    for (int64_t a = 0; a < ma; a++)
                        for (int64_t b = 0; b < mb; b++) {
                            const double nv = -res[a * mb + b] / (ea_p[pidx][a] + eb_p[pidx][b] - fij);
                            const double d = fabs(nv - ta_p[pidx][a * mb + b]);
                            if (d > max_d) max_d = d;
                            tn_p[pidx][a * mb + b] = nv;
                        }
                    gdft_arena_free(im);
                }
            }
            for (int64_t p = 0; p < nab; p++)
                if (ab_strong[p])
                    memcpy(ta_p[p], tn_p[p], (size_t)(mca_p[p] * mcb_p[p]) * sizeof(double));
            if (max_d < 1e-10) break;
        }
        for (int64_t p = 0; p < nab; p++) {
            if (!ab_strong[p]) continue;
            const int64_t sz = mca_p[p] * mcb_p[p];
            for (int64_t e = 0; e < sz; e++)
                e_tot += ta_p[p][e] * ka_p[p][e];
        }
    }

    if (sm_ok[0]) gdft_smap_free(&sm[0], job);
    if (sm_ok[1]) gdft_smap_free(&sm[1], job);
    gdft_arena_free(top);
    free(dip), free(ovlp);
    *e_corr = e_tot + e_pno_corr;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->e_corr = *e_corr;
        stats->e_strong = e_tot;
        stats->e_pno_corr = e_pno_corr;
        stats->n_pairs_tot = n_pairs_tot;
        stats->n_pairs_strong = n_strong;
        stats->n_pairs_weak = n_weak;
        stats->boys_iters = boys_iters;
    }
    return 0;
}

/* Local Pair Natural Orbital DF-MP2 (DLPNO-MP2) for RHF and UHF with true O(N) SparseMap local 3c integrals. */
typedef struct {
    int64_t m_ij;
    int64_t m_can;
    int64_t *dom_pao;
    double *e_can;
    double *u_ij;
} dlpno_udom;

typedef struct {
    double *chunks[64];
    size_t cap;
    size_t pos;
    int nchunks;
} dlpno_slab_pool;

static double *dlpno_slab_alloc(dlpno_slab_pool *sp, size_t need) {
    double *ptr = NULL;
#pragma omp critical(dlpno_slab_lock)
    {
        if (sp->nchunks == 0 || sp->pos + need > sp->cap) {
            if (sp->nchunks < 64) {
                size_t csz = need > (size_t)(1 << 20) ? need : (size_t)(1 << 20);
                double *blk = gdft_big_alloc(csz * sizeof(double));
                if (blk) {
                    sp->chunks[sp->nchunks++] = blk;
                    sp->cap = csz;
                    sp->pos = 0;
                }
            }
        }
        if (sp->nchunks > 0 && sp->pos + need <= sp->cap) {
            ptr = sp->chunks[sp->nchunks - 1] + sp->pos;
            sp->pos += need;
        }
    }
    return ptr;
}

static void dlpno_slab_free(dlpno_slab_pool *sp) {
    for (int c = 0; c < sp->nchunks; c++)
        gdft_big_free(sp->chunks[c]);
    memset(sp, 0, sizeof(*sp));
}

static int dlpno_build_b_lmo_pao(const gdft_blas *bl, int nthreads, int64_t n, int64_t o, int64_t npao,
    int64_t nfit, const double *dfb, const double *l_occ, const double *pao_ao, double *b_lmo_pao) {
    GDFT_SPAN_STAGE(_sp_blp, "dlpno", "b_lmo_pao");
    const int64_t nn = n * n, PB = 32;
    const int64_t nblk = (nfit + PB - 1) / PB;
    int err = 0;
    const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads) reduction(| : err)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tmp_on = gdft_take((size_t)(o * n) * sizeof(double));
        double *tmp_op = gdft_take((size_t)(PB * o * npao) * sizeof(double));
        if (!tmp_on || !tmp_op) {
            err = 1;
        } else {
#pragma omp for schedule(dynamic, 1)
            for (int64_t bi = 0; bi < nblk; bi++) {
                const int64_t p0 = bi * PB;
                const int64_t pb = (p0 + PB <= nfit) ? PB : (nfit - p0);
                const int is_pk_d = gdft_df_is_pk(dfb);
                double *bfull_d = is_pk_d ? gdft_take((size_t)nn * sizeof(double)) : NULL;
                for (int64_t dp = 0; dp < pb; dp++) {
                    const int64_t p = p0 + dp;
                    const double *bp_d = dfb + p * nn;
                    if (is_pk_d && bfull_d) {
                        gdft_df_pk_unpack_one(dfb, p, bfull_d);
                        bp_d = bfull_d;
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, l_occ, o, bp_d, n, 0.0, tmp_on, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, npao, n, 1.0, tmp_on, n, pao_ao, npao, 0.0,
                        tmp_op + dp * (o * npao), npao);
                }
                for (int64_t i = 0; i < o; i++) {
                    double *bi_base = b_lmo_pao + i * (npao * nfit);
                    for (int64_t q = 0; q < npao; q++) {
                        double *dst = bi_base + q * nfit + p0;
                        for (int64_t dp = 0; dp < pb; dp++)
                            dst[dp] = tmp_op[(dp * o + i) * npao + q];
                    }
                }
            }
        }
        gdft_arena_free(tmark);
    }
    mp2_blas_restore(bl, saved);
    return err ? -1 : 0;
}

static int dlpno_canon_unique_domains(const gdft_blas *bl, int nthreads, int natm, int64_t npao,
    int64_t n_cand, const int64_t *strong_i, const int64_t *strong_j, const uint8_t *dom_atm,
    const int64_t *pao_atm, const double *s_pao, const double *f_pao,
    dlpno_udom *udoms, int64_t *n_udom_out, int64_t *pair_ud, dlpno_slab_pool *ud_pool) {
    GDFT_SPAN_STAGE(_sp_ud, "dlpno", "canon_domains");
    const gdft_mark mk = gdft_arena_mark();
    uint8_t *masks = gdft_take((size_t)(n_cand * natm + 1));
    uint64_t *hashes = gdft_take((size_t)(n_cand + 1) * sizeof(uint64_t));
    uint8_t *cur = gdft_take((size_t)natm + 1);
    if (!masks || !hashes || !cur)
        return gdft_arena_free(mk), -1;

    int64_t n_ud = 0;
    for (int64_t idx = 0; idx < n_cand; idx++) {
        const uint8_t *di = dom_atm + strong_i[idx] * natm;
        const uint8_t *dj = dom_atm + strong_j[idx] * natm;
        uint64_t h = 14695981039346656037ULL;
        for (int a = 0; a < natm; a++) {
            const uint8_t b = (uint8_t)(di[a] | dj[a]);
            cur[a] = b;
            h = (h ^ (uint64_t)b) * 1099511628211ULL;
        }
        int64_t found = -1;
        for (int64_t u = 0; u < n_ud; u++) {
            if (hashes[u] == h && memcmp(masks + u * natm, cur, (size_t)natm) == 0) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found = n_ud++;
            hashes[found] = h;
            memcpy(masks + found * natm, cur, (size_t)natm);
        }
        pair_ud[idx] = found;
    }

    const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t u = 0; u < n_ud; u++) {
        const gdft_mark umk = gdft_arena_mark();
        const uint8_t *mu = masks + u * natm;
        int64_t *db = gdft_take((size_t)npao * sizeof(int64_t));
        int64_t m_ij = 0;
        for (int64_t p = 0; p < npao; p++)
            if (mu[pao_atm[p]])
                db[m_ij++] = p;
        if (m_ij <= 0) {
            gdft_arena_free(umk);
            continue;
        }
        double *s_loc = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
        double *f_loc = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
        double *ws = gdft_take((size_t)m_ij * sizeof(double));
        for (int64_t r = 0; r < m_ij; r++) {
            const int64_t pr = db[r];
            for (int64_t c = 0; c < m_ij; c++) {
                const int64_t pc = db[c];
                s_loc[r * m_ij + c] = s_pao[pr * npao + pc];
                f_loc[r * m_ij + c] = f_pao[pr * npao + pc];
            }
        }
        if (gdft_eigh(bl, m_ij, s_loc, ws) != 0) {
            gdft_arena_free(umk);
            continue;
        }
        int64_t m_can = 0;
        for (int64_t k = 0; k < m_ij; k++)
            if (ws[k] >= 1.0e-6)
                m_can++;
        if (m_can <= 0) {
            gdft_arena_free(umk);
            continue;
        }
        double *x_mat = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
        int64_t col = 0;
        for (int64_t k = 0; k < m_ij; k++) {
            if (ws[k] < 1.0e-6)
                continue;
            const double invs = 1.0 / sqrt(ws[k]);
            for (int64_t r = 0; r < m_ij; r++)
                x_mat[r * m_can + col] = s_loc[k * m_ij + r] * invs;
            col++;
        }
        double *tmp_f = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
        double *f_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
        double *e_can_t = gdft_take((size_t)m_can * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, m_can, m_ij, 1.0, f_loc, m_ij, x_mat, m_can, 0.0, tmp_f, m_can);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, m_ij, 1.0, x_mat, m_can, tmp_f, m_can, 0.0, f_can, m_can);
        for (int64_t r = 0; r < m_can; r++)
            for (int64_t c = r + 1; c < m_can; c++) {
                const double avg = 0.5 * (f_can[r * m_can + c] + f_can[c * m_can + r]);
                f_can[r * m_can + c] = f_can[c * m_can + r] = avg;
            }
        if (gdft_eigh(bl, m_can, f_can, e_can_t) == 0) {
            const size_t need = (size_t)m_ij + (size_t)m_can + (size_t)(m_ij * m_can);
            double *blk = dlpno_slab_alloc(ud_pool, need);
            if (blk) {
                double *e_dst = blk;
                double *u_dst = e_dst + m_can;
                int64_t *d_dst = (int64_t *)(u_dst + m_ij * m_can);
                memcpy(e_dst, e_can_t, (size_t)m_can * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, m_can, m_can, 1.0, x_mat, m_can, f_can, m_can, 0.0, u_dst, m_can);
                memcpy(d_dst, db, (size_t)m_ij * sizeof(int64_t));
                udoms[u] = (dlpno_udom){ m_ij, m_can, d_dst, e_dst, u_dst };
            }
        }
        gdft_arena_free(umk);
    }
    mp2_blas_restore(bl, saved);
    gdft_arena_free(mk);
    *n_udom_out = n_ud;
    return 0;
}

static void dlpno_build_pair_pnos(const gdft_blas *bl, int nthreads, int64_t o, int64_t npao, int64_t nfit,
    int64_t n_cand, const int64_t *strong_i, const int64_t *strong_j, const int64_t *pair_ud,
    const dlpno_udom *udoms, const double *f_oo, const double *b_lmo_pao,
    double t_cut_pairs, double t_cut_pno, dlpno_pair *pairs, uint8_t *pair_keep,
    double *pair_weak_e, dlpno_slab_pool *pair_pool) {
    GDFT_SPAN_STAGE(_sp_pno, "dlpno", "pair_pnos");
    const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads)
    {
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < n_cand; idx++) {
            const int64_t i = strong_i[idx], j = strong_j[idx];
            const dlpno_udom *ud = &udoms[pair_ud[idx]];
            const int64_t m_ij = ud->m_ij, m_can = ud->m_can;
            if (m_ij <= 0 || m_can <= 0 || !ud->u_ij)
                continue;
            const double sym_wt = (i == j) ? 1.0 : 2.0;
            const gdft_mark pmark = gdft_arena_mark();
            const double *bi_full = b_lmo_pao + i * (npao * nfit);
            const double *bj_full = b_lmo_pao + j * (npao * nfit);
            const double *bi_sub = bi_full;
            const double *bj_sub = bj_full;
            if (m_ij < npao) {
                double *bi_tmp = gdft_take((size_t)(m_ij * nfit) * sizeof(double));
                for (int64_t r = 0; r < m_ij; r++)
                    memcpy(bi_tmp + r * nfit, bi_full + ud->dom_pao[r] * nfit, (size_t)nfit * sizeof(double));
                bi_sub = bi_tmp;
                if (i == j) {
                    bj_sub = bi_tmp;
                } else {
                    double *bj_tmp = gdft_take((size_t)(m_ij * nfit) * sizeof(double));
                    for (int64_t r = 0; r < m_ij; r++)
                        memcpy(bj_tmp + r * nfit, bj_full + ud->dom_pao[r] * nfit, (size_t)nfit * sizeof(double));
                    bj_sub = bj_tmp;
                }
            }
            double *k_pao = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
            if (i == j) {
                bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, m_ij, nfit, 1.0, bi_sub, nfit, 0.0, k_pao, m_ij);
                for (int64_t r = 0; r < m_ij; r++)
                    for (int64_t c = r + 1; c < m_ij; c++)
                        k_pao[c * m_ij + r] = k_pao[r * m_ij + c];
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, m_ij, nfit, 1.0, bi_sub, nfit, bj_sub, nfit, 0.0, k_pao, m_ij);
            }
            double *ku = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
            double *k_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, m_can, m_ij, 1.0, k_pao, m_ij, ud->u_ij, m_can, 0.0, ku, m_can);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, m_ij, 1.0, ud->u_ij, m_can, ku, m_can, 0.0, k_can, m_can);

            const double fij = f_oo[i * o + i] + f_oo[j * o + j];
            const double *e_can = ud->e_can;
            double *t_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
            double *tt_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
            for (int64_t a = 0; a < m_can; a++) {
                const double da = e_can[a] - fij;
                for (int64_t b = 0; b < m_can; b++)
                    t_can[a * m_can + b] = -k_can[a * m_can + b] / (da + e_can[b]);
            }
            double e_pao_sc = 0.0;
            for (int64_t a = 0; a < m_can; a++) {
                for (int64_t b = 0; b < m_can; b++) {
                    const double tt = 2.0 * t_can[a * m_can + b] - t_can[b * m_can + a];
                    tt_can[a * m_can + b] = tt;
                    e_pao_sc += tt * k_can[a * m_can + b];
                }
            }
            if (i != j && fabs(sym_wt * e_pao_sc) < t_cut_pairs && fabs(f_oo[i * o + j]) < 1.0e-4) {
                pair_weak_e[idx] = sym_wt * e_pao_sc;
                gdft_arena_free(pmark);
                continue;
            }

            const double d_fac = (i == j) ? 1.0 : 2.0;
            double *d_mat = gdft_take((size_t)(m_can * m_can) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_can, m_can, m_can, d_fac, tt_can, m_can, t_can, m_can, 0.0, d_mat, m_can);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, m_can, d_fac, tt_can, m_can, t_can, m_can, 1.0, d_mat, m_can);
            for (int64_t a = 0; a < m_can; a++)
                for (int64_t b = a + 1; b < m_can; b++) {
                    const double avg = 0.5 * (d_mat[a * m_can + b] + d_mat[b * m_can + a]);
                    d_mat[a * m_can + b] = d_mat[b * m_can + a] = avg;
                }
            double *occ_pno = gdft_take((size_t)m_can * sizeof(double));
            if (gdft_eigh(bl, m_can, d_mat, occ_pno) != 0) {
                gdft_arena_free(pmark);
                continue;
            }
            int64_t npno = 0;
            for (int64_t k = 0; k < m_can; k++)
                if (occ_pno[k] >= t_cut_pno)
                    npno++;
            if (npno == 0)
                npno = 1;

            double *q_pno = gdft_take((size_t)(m_can * npno) * sizeof(double));
            for (int64_t c = 0; c < npno; c++) {
                const int64_t k = m_can - 1 - c;
                for (int64_t r = 0; r < m_can; r++)
                    q_pno[r * npno + c] = d_mat[k * m_can + r];
            }
            double *eq = gdft_take((size_t)(m_can * npno) * sizeof(double));
            for (int64_t r = 0; r < m_can; r++) {
                const double er = e_can[r];
                for (int64_t c = 0; c < npno; c++)
                    eq[r * npno + c] = er * q_pno[r * npno + c];
            }
            double *f_pno = gdft_take((size_t)(npno * npno) * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, m_can, 1.0, q_pno, npno, eq, npno, 0.0, f_pno, npno);
            for (int64_t r = 0; r < npno; r++)
                for (int64_t c = r + 1; c < npno; c++) {
                    const double avg = 0.5 * (f_pno[r * npno + c] + f_pno[c * npno + r]);
                    f_pno[r * npno + c] = f_pno[c * npno + r] = avg;
                }
            double *e_pno_tmp = gdft_take((size_t)npno * sizeof(double));
            if (!e_pno_tmp || gdft_eigh(bl, npno, f_pno, e_pno_tmp) != 0) {
                gdft_arena_free(pmark);
                continue;
            }
            double *w_pno = gdft_take((size_t)(m_can * npno) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_can, npno, npno, 1.0, q_pno, npno, f_pno, npno, 0.0, w_pno, npno);
            double *kw = gdft_take((size_t)(m_can * npno) * sizeof(double));
            const size_t n_e = (size_t)npno, n_kt = (size_t)(npno * npno), n_d = (size_t)(m_ij * npno);
            double *blk = dlpno_slab_alloc(pair_pool, n_e + 3 * n_kt + n_d);
            if (!blk) {
                gdft_arena_free(pmark);
                continue;
            }
            double *e_pno = blk;
            double *k_pno = e_pno + n_e;
            double *t_pno = k_pno + n_kt;
            double *t_new = t_pno + n_kt;
            double *d_ij = t_new + n_kt;
            memcpy(e_pno, e_pno_tmp, n_e * sizeof(double));
            memset(t_new, 0, n_kt * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_can, npno, m_can, 1.0, k_can, m_can, w_pno, npno, 0.0, kw, npno);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, m_can, 1.0, w_pno, npno, kw, npno, 0.0, k_pno, npno);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, npno, m_can, 1.0, ud->u_ij, m_can, w_pno, npno, 0.0, d_ij, npno);

            double e_pno_sc = 0.0;
            for (int64_t a = 0; a < npno; a++) {
                const double da = e_pno[a] - fij;
                for (int64_t b = 0; b < npno; b++)
                    t_pno[a * npno + b] = -k_pno[a * npno + b] / (da + e_pno[b]);
            }
            for (int64_t a = 0; a < npno; a++)
                for (int64_t b = 0; b < npno; b++)
                    e_pno_sc += (2.0 * t_pno[a * npno + b] - t_pno[b * npno + a]) * k_pno[a * npno + b];

            pairs[idx] = (dlpno_pair){ i, j, m_ij, npno, ud->dom_pao, d_ij, e_pno, k_pno, t_pno, t_new,
                sym_wt * (e_pao_sc - e_pno_sc) };
            pair_keep[idx] = 1;
            gdft_arena_free(pmark);
        }
    }
    mp2_blas_restore(bl, saved);
}

static int dlpno_solve_lmp2(const gdft_blas *bl, int nthreads, int64_t o, int64_t v, int64_t npao,
    int64_t n_strong, dlpno_pair *pairs, const int64_t *pair_map, const double *f_oo,
    const double *v_pao, int max_iter, double conv, double *e_strong_io, int *it_out) {
    GDFT_SPAN_STAGE(_sp_iter, "dlpno", "lmp2_iter");
    typedef struct {
        int64_t pk;
        double f_val;
        int trans;
        int64_t sov_off;
    } dlpno_edge;
    const gdft_mark smk = gdft_arena_mark();
    int64_t *edge_off = gdft_take_zeros((size_t)(n_strong + 1) * sizeof(int64_t));
    int64_t n_edges = 0, sov_tot = 0;
    for (int64_t p = 0; p < n_strong; p++) {
        edge_off[p] = n_edges;
        const int64_t i = pairs[p].i, j = pairs[p].j, na = pairs[p].npno;
        for (int64_t k = 0; k < o; k++) {
            if (k != i && fabs(f_oo[i * o + k]) >= 1.0e-5 && pair_map[k * o + j] >= 0) {
                sov_tot += na * pairs[pair_map[k * o + j]].npno;
                n_edges++;
            }
            if (k != j && fabs(f_oo[j * o + k]) >= 1.0e-5 && pair_map[i * o + k] >= 0) {
                sov_tot += na * pairs[pair_map[i * o + k]].npno;
                n_edges++;
            }
        }
    }
    edge_off[n_strong] = n_edges;
    dlpno_edge *edges = gdft_take((size_t)(n_edges > 0 ? n_edges : 1) * sizeof(dlpno_edge));
    double *sov_pool = gdft_big_alloc((size_t)(sov_tot > 0 ? sov_tot : 1) * sizeof(double));
    if (!edge_off || !edges || !sov_pool) {
        gdft_big_free(sov_pool);
        gdft_arena_free(smk);
        return -1;
    }
    int64_t e_idx = 0, s_off = 0;
    for (int64_t p = 0; p < n_strong; p++) {
        const int64_t i = pairs[p].i, j = pairs[p].j, na = pairs[p].npno;
        for (int64_t k = 0; k < o; k++) {
            if (k != i && fabs(f_oo[i * o + k]) >= 1.0e-5 && pair_map[k * o + j] >= 0) {
                const int64_t pkj = pair_map[k * o + j];
                edges[e_idx++] = (dlpno_edge){ pkj, f_oo[i * o + k], k > j, s_off };
                s_off += na * pairs[pkj].npno;
            }
            if (k != j && fabs(f_oo[j * o + k]) >= 1.0e-5 && pair_map[i * o + k] >= 0) {
                const int64_t pik = pair_map[i * o + k];
                edges[e_idx++] = (dlpno_edge){ pik, f_oo[j * o + k], i > k, s_off };
                s_off += na * pairs[pik].npno;
            }
        }
    }

    int it = 0;
    double e_strong = *e_strong_io;
    int64_t *vpno_off = gdft_take((size_t)(n_strong + 1) * sizeof(int64_t));
    int64_t vpno_tot = 0;
    for (int64_t p = 0; p < n_strong; p++) {
        vpno_off[p] = vpno_tot;
        vpno_tot += v * pairs[p].npno;
    }
    vpno_off[n_strong] = vpno_tot;
    double *vpno_pool = gdft_big_alloc((size_t)(vpno_tot > 0 ? vpno_tot : 1) * sizeof(double));
    if (!vpno_pool) {
        gdft_big_free(sov_pool);
        gdft_arena_free(smk);
        return -1;
    }

    const int saved = mp2_blas_single(bl, nthreads > 1);
    {
        GDFT_SPAN_STAGE(_sp_sov, "dlpno", "pno_ovlp");
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int64_t p = 0; p < n_strong; p++) {
            const dlpno_pair *pr = &pairs[p];
            const int64_t m_p = pr->m_ij, np = pr->npno;
            double *vp_dst = vpno_pool + vpno_off[p];
            if (m_p == npao) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, npao, 1.0, v_pao, npao, pr->d_ij, np, 0.0, vp_dst, np);
            } else {
                const gdft_mark pm = gdft_arena_mark();
                double *v_sub = gdft_take((size_t)(v * m_p) * sizeof(double));
                for (int64_t a = 0; a < v; a++) {
                    const double *sr = v_pao + a * npao;
                    double *dr = v_sub + a * m_p;
                    for (int64_t r = 0; r < m_p; r++)
                        dr[r] = sr[pr->dom_ij[r]];
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, m_p, 1.0, v_sub, m_p, pr->d_ij, np, 0.0, vp_dst, np);
                gdft_arena_free(pm);
            }
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int64_t p = 0; p < n_strong; p++) {
            const int64_t na = pairs[p].npno;
            const double *vp = vpno_pool + vpno_off[p];
            for (int64_t e = edge_off[p]; e < edge_off[p + 1]; e++) {
                const int64_t q = edges[e].pk;
                const int64_t nb = pairs[q].npno;
                const double *vq = vpno_pool + vpno_off[q];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, v, 1.0, vp, na, vq, nb, 0.0, sov_pool + edges[e].sov_off, nb);
            }
        }
    }
    gdft_big_free(vpno_pool);
    enum { _LMP2_DIIS_MAX = 5 };
    int64_t *t_off = gdft_take((size_t)(n_strong + 1) * sizeof(int64_t));
    int64_t t_tot = 0;
    for (int64_t p = 0; p < n_strong; p++) {
        t_off[p] = t_tot;
        t_tot += pairs[p].npno * pairs[p].npno;
    }
    t_off[n_strong] = t_tot;
    double *diis_t = t_tot > 0 ? gdft_big_alloc((size_t)(_LMP2_DIIS_MAX * t_tot) * sizeof(double)) : NULL;
    double *diis_e = t_tot > 0 ? gdft_big_alloc((size_t)(_LMP2_DIIS_MAX * t_tot) * sizeof(double)) : NULL;
    double diis_b[(_LMP2_DIIS_MAX + 1) * (_LMP2_DIIS_MAX + 1)];
    memset(diis_b, 0, sizeof(diis_b));
    int diis_n = 0, diis_head = 0;

    for (it = 0; it < max_iter; it++) {
        double e_next = 0.0;
        const gdft_mark rmark = gdft_arena_mark();
        double *tid_e = gdft_take_zeros((size_t)(nthreads * 8) * sizeof(double));
        const int slot = diis_head;
        double *dt_slot = diis_t ? (diis_t + (size_t)slot * (size_t)t_tot) : NULL;
        double *de_slot = diis_e ? (diis_e + (size_t)slot * (size_t)t_tot) : NULL;
#pragma omp parallel num_threads(nthreads)
        {
            double loc_e = 0.0;
#pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < n_strong; p++) {
                const dlpno_pair *pr = &pairs[p];
                const int64_t i = pr->i, j = pr->j, na = pr->npno;
                const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                const gdft_mark pmark = gdft_arena_mark();
                double *res = gdft_take((size_t)(na * na) * sizeof(double));
                for (int64_t a = 0; a < na; a++) {
                    const double da = pr->e_pno[a] - fij;
                    for (int64_t b = 0; b < na; b++)
                        res[a * na + b] = pr->k_pno[a * na + b] + (da + pr->e_pno[b]) * pr->t_pno[a * na + b];
                }
                for (int64_t e = edge_off[p]; e < edge_off[p + 1]; e++) {
                    const dlpno_edge *ed = &edges[e];
                    const dlpno_pair *pk = &pairs[ed->pk];
                    const int64_t nb = pk->npno;
                    const double *sov = sov_pool + ed->sov_off;
                    const gdft_mark kmark = gdft_arena_mark();
                    double *st = gdft_take((size_t)(na * nb) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, ed->trans ? TRANS : NO_TRANS, na, nb, nb, 1.0, sov, nb,
                        pk->t_pno, nb, 0.0, st, nb);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, nb, -ed->f_val, st, nb, sov, nb, 1.0, res, na);
                    gdft_arena_free(kmark);
                }
                for (int64_t a = 0; a < na; a++) {
                    const double da = pr->e_pno[a] - fij;
                    for (int64_t b = 0; b < na; b++) {
                        const double step_ab = -res[a * na + b] / (da + pr->e_pno[b]);
                        pr->t_new[a * na + b] = pr->t_pno[a * na + b] + step_ab;
                    }
                }
                if (i == j) {
                    for (int64_t a = 0; a < na; a++)
                        for (int64_t b = a + 1; b < na; b++) {
                            const double avg = 0.5 * (pr->t_new[a * na + b] + pr->t_new[b * na + a]);
                            pr->t_new[a * na + b] = pr->t_new[b * na + a] = avg;
                        }
                }
                if (dt_slot && de_slot) {
                    const int64_t off = t_off[p], nn = na * na;
                    for (int64_t idx = 0; idx < nn; idx++) {
                        dt_slot[off + idx] = pr->t_new[idx];
                        de_slot[off + idx] = pr->t_new[idx] - pr->t_pno[idx];
                    }
                }
                const double sym_wt = (i == j) ? 1.0 : 2.0;
                double pe = 0.0;
                for (int64_t a = 0; a < na; a++)
                    for (int64_t b = 0; b < na; b++)
                        pe += (2.0 * pr->t_new[a * na + b] - pr->t_new[b * na + a]) * pr->k_pno[a * na + b];
                loc_e += sym_wt * pe;
                gdft_arena_free(pmark);
            }
            tid_e[gdft_tid() * 8] = loc_e;
        }
        for (int t = 0; t < nthreads; t++)
            e_next += tid_e[t * 8];
        gdft_arena_free(rmark);
        for (int64_t p = 0; p < n_strong; p++) {
            double *sw = pairs[p].t_pno;
            pairs[p].t_pno = pairs[p].t_new;
            pairs[p].t_new = sw;
        }
        const double de = fabs(e_next - e_strong);
        e_strong = e_next;
        if (de < conv) {
            it++;
            break;
        }
        /* Pulay DIIS extrapolation over last _LMP2_DIIS_MAX amplitude vectors. */
        if (diis_t && diis_e) {
            if (diis_n < _LMP2_DIIS_MAX)
                diis_n++;
            for (int k = 0; k < diis_n; k++) {
                const double *ek = diis_e + (size_t)k * (size_t)t_tot;
                double dot = 0.0;
                for (int64_t idx = 0; idx < t_tot; idx++)
                    dot += de_slot[idx] * ek[idx];
                diis_b[slot * _LMP2_DIIS_MAX + k] = dot;
                diis_b[k * _LMP2_DIIS_MAX + slot] = dot;
            }
            diis_head = (diis_head + 1) % _LMP2_DIIS_MAX;
            if (diis_n >= 2) {
                const int m = diis_n + 1;
                double a[(_LMP2_DIIS_MAX + 1) * (_LMP2_DIIS_MAX + 1)];
                double rhs[_LMP2_DIIS_MAX + 1];
                for (int r = 0; r < diis_n; r++) {
                    for (int c = 0; c < diis_n; c++)
                        a[r * m + c] = diis_b[r * _LMP2_DIIS_MAX + c];
                    a[r * m + diis_n] = -1.0;
                    a[diis_n * m + r] = -1.0;
                    rhs[r] = 0.0;
                }
                a[diis_n * m + diis_n] = 0.0;
                rhs[diis_n] = -1.0;
                /* Tiny Gaussian elimination with partial pivoting (m <= 6). */
                int ok = 1;
                for (int k = 0; k < m && ok; k++) {
                    int piv = k;
                    double best = fabs(a[k * m + k]);
                    for (int r = k + 1; r < m; r++) {
                        if (fabs(a[r * m + k]) > best) { best = fabs(a[r * m + k]); piv = r; }
                    }
                    if (best < 1e-18) { ok = 0; break; }
                    if (piv != k) {
                        for (int c = k; c < m; c++) { double tmp = a[k * m + c]; a[k * m + c] = a[piv * m + c]; a[piv * m + c] = tmp; }
                        double tmp = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tmp;
                    }
                    for (int r = k + 1; r < m; r++) {
                        const double f = a[r * m + k] / a[k * m + k];
                        for (int c = k + 1; c < m; c++) a[r * m + c] -= f * a[k * m + c];
                        rhs[r] -= f * rhs[k];
                    }
                }
                if (ok) {
                    for (int k = m - 1; k >= 0; k--) {
                        double acc = rhs[k];
                        for (int c = k + 1; c < m; c++) acc -= a[k * m + c] * rhs[c];
                        rhs[k] = acc / a[k * m + k];
                    }
#pragma omp parallel for schedule(static) num_threads(nthreads)
                    for (int64_t p = 0; p < n_strong; p++) {
                        const int64_t off = t_off[p], nn = pairs[p].npno * pairs[p].npno;
                        double *dst = pairs[p].t_pno;
                        memset(dst, 0, (size_t)nn * sizeof(double));
                        for (int k = 0; k < diis_n; k++) {
                            const double ck = rhs[k];
                            const double *tk = diis_t + (size_t)k * (size_t)t_tot + off;
                            for (int64_t idx = 0; idx < nn; idx++)
                                dst[idx] += ck * tk[idx];
                        }
                    }
                }
            }
        }
    }
    gdft_big_free(diis_t);
    gdft_big_free(diis_e);
    mp2_blas_restore(bl, saved);
    gdft_big_free(sov_pool);
    gdft_arena_free(smk);
    *e_strong_io = e_strong;
    *it_out = it;
    return 0;
}

int gdft_dlpno_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dlpno_mp2_opts *opts, double *e_corr, gdft_dlpno_mp2_stats *stats) {
    GDFT_SPAN_STAGE(_sp_dlpno, "dlpno", "mp2_run");
    if (!w || !job || !m || !e_corr || !w->dfb || w->df.pack || !job->bl || !job->ci || !job->ci->r || !job->ci->ovlp)
        return -1;
    if (m->nspin == 2)
        return dlpno_mp2_uhf_run(w, job, m, opts, e_corr, stats);
    if (m->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo;
    const int natm = m->natm;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = m->nel[0] - core;
    const int64_t v = nmo - m->nel[0];
    if (o <= 0 || v <= 0) {
        *e_corr = 0.0;
        if (stats)
            memset(stats, 0, sizeof(*stats));
        return 0;
    }

    const double t_cut_pairs = (opts && opts->t_cut_pairs > 0.0) ? opts->t_cut_pairs : 1.0e-4;
    const double t_cut_pno_in = (opts && opts->t_cut_pno > 0.0) ? opts->t_cut_pno : 3.33e-7;
    const double t_cut_pno = 0.1 * t_cut_pno_in;
    const double def_do = (t_cut_pno_in <= 1.0e-9) ? 0.0
        : (t_cut_pno_in <= 1.0e-8) ? 1.0e-3
        : (t_cut_pno_in <= 1.5e-7) ? 5.0e-3 : 1.0e-2;
    const double def_mkn = (t_cut_pno_in <= 1.0e-9) ? 0.0
        : (t_cut_pno_in <= 1.0e-8) ? 1.0e-4
        : (t_cut_pno_in <= 1.5e-7) ? 5.0e-4 : 1.0e-3;
    const double t_cut_do = (opts && opts->t_cut_do > 0.0) ? opts->t_cut_do : def_do;
    const double t_cut_mkn = (opts && opts->t_cut_mkn > 0.0) ? opts->t_cut_mkn : def_mkn;
    const int max_iter = (opts && opts->max_iter > 0) ? opts->max_iter : 40;
    const double conv = (opts && opts->conv > 0.0) ? opts->conv : 1.0e-8;

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nthreads);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark top_mark = gdft_arena_mark();
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t mu = 0; mu < n; mu++)
        ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];

    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C_f[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++)
            c_vir[mu * v + a] = w->C_f[mu * nmo + core + o + a];
    }

    double *l_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)(o * o) * sizeof(double));
    int boys_iters = 0;
    gdft_boys_localize(bl, n, o, c_occ, dip, 500, 1.0e-8, l_occ, u_occ, NULL, &boys_iters);

    double *f_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                s += u_occ[k * o + i] * w->eps[core + k] * u_occ[k * o + j];
            f_oo[i * o + j] = f_oo[j * o + i] = s;
        }
    }

    double *lmo_r = gdft_take((size_t)(o * 3) * sizeof(double));
    gdft_boys_centers(bl, n, o, l_occ, dip, lmo_r);

    double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
    int64_t *pao_atm = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
    double *pao_invn = gdft_take((size_t)n * sizeof(double));
    int64_t npao = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        for (int64_t a = 0; a < v; a++) {
            const double x = v_raw[a * n + mu];
            n2 += x * x;
        }
        if (n2 > 1.0e-12) {
            pao_atm[npao] = ao_atm[mu];
            pao_src[npao] = mu;
            pao_invn[npao] = 1.0 / sqrt(n2);
            npao++;
        }
    }
    if (npao == 0) {
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        *e_corr = 0.0;
        return 0;
    }

    double *v_pao = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++) {
        const double *sr = v_raw + a * n;
        double *dr = v_pao + a * npao;
        for (int64_t p = 0; p < npao; p++)
            dr[p] = sr[pao_src[p]] * pao_invn[p];
    }
    double *pao_ao = gdft_take((size_t)(n * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, v, 1.0, c_vir, v, v_pao, npao, 0.0, pao_ao, npao);

    double *s_pao = gdft_take_zeros((size_t)(npao * npao) * sizeof(double));
    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, npao, v, 1.0, v_pao, npao, 0.0, s_pao, npao);
    for (int64_t p = 0; p < npao; p++)
        for (int64_t q = p + 1; q < npao; q++)
            s_pao[q * npao + p] = s_pao[p * npao + q];

    double *ev_v = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++) {
        const double ea = w->eps[core + o + a];
        const double *sr = v_pao + a * npao;
        double *dr = ev_v + a * npao;
        for (int64_t p = 0; p < npao; p++)
            dr[p] = ea * sr[p];
    }
    double *f_pao = gdft_take((size_t)(npao * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npao, npao, v, 1.0, v_pao, npao, ev_v, npao, 0.0, f_pao, npao);

    const gdft_dfit *df_use = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri
        : ((w->dfb && !w->df.pack && w->df.nfit > 0) ? &w->df : NULL);
    const double *dfb_use = df_use ? (df_use->store ? df_use->store : w->dfb) : NULL;
    const int64_t nfit_use = df_use ? df_use->nfit : 0;

    int *pao_atm_i = gdft_take((size_t)npao * sizeof(int));
    for (int64_t p = 0; p < npao; p++)
        pao_atm_i[p] = (int)pao_atm[p];
    gdft_smap smap;
    const double sm_do = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_do;
    const double sm_mkn = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_mkn;
    if (gdft_smap_init(&smap, w, job, m, l_occ, NULL, pao_atm_i, ovlp, o, npao, sm_do, sm_mkn) != 0) {
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }

    uint8_t *dom_atm = gdft_take_zeros((size_t)(o * natm));
    int64_t *dom_cnt = gdft_take_zeros((size_t)o * sizeof(int64_t));
    int64_t *dom_pao = gdft_take((size_t)(o * npao) * sizeof(int64_t));
    for (int64_t i = 0; i < o; i++) {
        for (int64_t k = smap.atm_off[i]; k < smap.atm_off[i + 1]; k++)
            dom_atm[i * natm + smap.atm_idx[k]] = 1;
        int64_t cnt = 0;
        for (int64_t p = 0; p < npao; p++)
            if (dom_atm[i * natm + pao_atm[p]])
                dom_pao[i * npao + cnt++] = p;
        dom_cnt[i] = cnt;
    }
    gdft_smap_free(&smap, job);

    /* Dipole-dipole distant-pair prescreening */
    const int64_t npairs_tot = o * (o + 1) / 2;
    int64_t *strong_i = gdft_take((size_t)npairs_tot * sizeof(int64_t));
    int64_t *strong_j = gdft_take((size_t)npairs_tot * sizeof(int64_t));
    int64_t n_cand = 0, n_weak = 0;
    double e_weak = 0.0;
    {
        int64_t *loc_ncan = gdft_take_zeros((size_t)o * sizeof(int64_t));
        double **loc_eval = gdft_take_zeros((size_t)o * sizeof(double *));
        double **loc_dip = gdft_take_zeros((size_t)o * sizeof(double *));
        size_t loc_tot = 0;
        for (int64_t i = 0; i < o; i++) loc_tot += (size_t)dom_cnt[i];
        double *loc_eval_pool = gdft_take((loc_tot > 0 ? loc_tot : 1) * sizeof(double));
        double *loc_dip_pool = gdft_take((loc_tot > 0 ? loc_tot * 3 : 3) * sizeof(double));
        size_t loc_pos = 0;
        const gdft_mark dmark = gdft_arena_mark();
        double *r_lmo_pao = gdft_take((size_t)(3 * o * npao) * sizeof(double));
        double *tmp_r = gdft_take((size_t)(n * npao) * sizeof(double));
        for (int ax = 0; ax < 3; ax++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, n, 1.0, dip + (size_t)ax * (size_t)(n * n), n,
                pao_ao, npao, 0.0, tmp_r, npao);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, npao, n, 1.0, l_occ, o, tmp_r, npao, 0.0,
                r_lmo_pao + (size_t)ax * (size_t)(o * npao), npao);
        }
        for (int64_t i = 0; i < o; i++) {
            const int64_t mi = dom_cnt[i];
            if (mi <= 0) continue;
            const int64_t *di = dom_pao + i * npao;
            const gdft_mark lmark = gdft_arena_mark();
            double *sl = gdft_take((size_t)(mi * mi) * sizeof(double));
            double *fl = gdft_take((size_t)(mi * mi) * sizeof(double));
            double *ws = gdft_take((size_t)mi * sizeof(double));
            for (int64_t r = 0; r < mi; r++)
                for (int64_t c = 0; c < mi; c++) {
                    sl[r * mi + c] = s_pao[di[r] * npao + di[c]];
                    fl[r * mi + c] = f_pao[di[r] * npao + di[c]];
                }
            if (gdft_eigh(bl, mi, sl, ws) != 0) { gdft_arena_free(lmark); continue; }
            int64_t mc = 0;
            for (int64_t k = 0; k < mi; k++) if (ws[k] >= 1.0e-6) mc++;
            if (mc <= 0) { gdft_arena_free(lmark); continue; }
            double *xm = gdft_take((size_t)(mi * mc) * sizeof(double));
            int64_t col = 0;
            for (int64_t k = 0; k < mi; k++) {
                if (ws[k] < 1.0e-6) continue;
                const double invs = 1.0 / sqrt(ws[k]);
                for (int64_t r = 0; r < mi; r++) xm[r * mc + col] = sl[k * mi + r] * invs;
                col++;
            }
            double *tf = gdft_take((size_t)(mi * mc) * sizeof(double));
            double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mi, mc, mi, 1.0, fl, mi, xm, mc, 0.0, tf, mc);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mi, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
            for (int64_t r = 0; r < mc; r++)
                for (int64_t c = r + 1; c < mc; c++) {
                    const double avg = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                    fc[r * mc + c] = fc[c * mc + r] = avg;
                }
            double *ev = gdft_scr(0, (size_t)mc * sizeof(double));
            double *dp = gdft_scr(1, (size_t)(mc * 3) * sizeof(double));
            memset(dp, 0, (size_t)(mc * 3) * sizeof(double));
            int ok_eigh = (ev && dp && gdft_eigh(bl, mc, fc, ev) == 0);
            if (ok_eigh) {
                double *um = gdft_take((size_t)(mi * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mi, mc, mc, 1.0, xm, mc, fc, mc, 0.0, um, mc);
                for (int ax = 0; ax < 3; ax++) {
                    const double *rrow = r_lmo_pao + ((size_t)ax * (size_t)o + (size_t)i) * (size_t)npao;
                    for (int64_t c = 0; c < mc; c++) {
                        double s = 0.0;
                        for (int64_t r = 0; r < mi; r++) s += rrow[di[r]] * um[r * mc + c];
                        dp[c * 3 + ax] = s;
                    }
                }
            }
            gdft_arena_free(lmark);
            if (ok_eigh) {
                loc_ncan[i] = mc;
                loc_eval[i] = loc_eval_pool + loc_pos;
                loc_dip[i] = loc_dip_pool + loc_pos * 3;
                loc_pos += (size_t)mc;
                memcpy(loc_eval[i], ev, (size_t)mc * sizeof(double));
                memcpy(loc_dip[i], dp, (size_t)(mc * 3) * sizeof(double));
            }
        }
        gdft_arena_free(dmark);
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i; j < o; j++) {
                if (i == j) { strong_i[n_cand] = i; strong_j[n_cand++] = j; continue; }
                int has_ovlp = 0;
                for (int a = 0; a < natm; a++)
                    if (dom_atm[i * natm + a] && dom_atm[j * natm + a]) { has_ovlp = 1; break; }
                const double dx = lmo_r[i * 3 + 0] - lmo_r[j * 3 + 0];
                const double dy = lmo_r[i * 3 + 1] - lmo_r[j * 3 + 1];
                const double dz = lmo_r[i * 3 + 2] - lmo_r[j * 3 + 2];
                const double r2 = dx * dx + dy * dy + dz * dz, rij = sqrt(r2);
                if (!has_ovlp && rij > 6.0 && fabs(f_oo[i * o + j]) < 1.0e-4 && loc_ncan[i] > 0 && loc_ncan[j] > 0) {
                    const double inv_r3 = 1.0 / (r2 * rij);
                    const double ux = dx / rij, uy = dy / rij, uz = dz / rij;
                    const int64_t mi = loc_ncan[i], mj = loc_ncan[j];
                    const double *ei = loc_eval[i], *ej = loc_eval[j];
                    const double *di = loc_dip[i], *dj = loc_dip[j];
                    const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                    double edip = 0.0;
                    for (int64_t a = 0; a < mi; a++) {
                        const double ax = di[a * 3 + 0], ay = di[a * 3 + 1], az = di[a * 3 + 2];
                        const double au = ax * ux + ay * uy + az * uz, ea = ei[a] - fij;
                        for (int64_t b = 0; b < mj; b++) {
                            const double bx = dj[b * 3 + 0], by = dj[b * 3 + 1], bz = dj[b * 3 + 2];
                            const double bu = bx * ux + by * uy + bz * uz;
                            const double k_dip = (ax * bx + ay * by + az * bz - 3.0 * au * bu) * inv_r3;
                            edip -= 4.0 * (k_dip * k_dip) / (ea + ej[b]);
                        }
                    }
                    if (fabs(edip) < t_cut_pairs) { e_weak += edip; n_weak++; continue; }
                }
                strong_i[n_cand] = i;
                strong_j[n_cand++] = j;
            }
        }
    }

    double *b_lmo_pao = (dfb_use && nfit_use > 0) ? gdft_big_alloc((size_t)(o * npao * nfit_use) * sizeof(double)) : NULL;
    if (!b_lmo_pao || dlpno_build_b_lmo_pao(bl, nthreads, n, o, npao, nfit_use, dfb_use, l_occ, pao_ao, b_lmo_pao) != 0) {
        gdft_big_free(b_lmo_pao);
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }

    dlpno_udom *udoms = gdft_take_zeros((size_t)(n_cand > 0 ? n_cand : 1) * sizeof(dlpno_udom));
    int64_t *pair_ud = gdft_take((size_t)(n_cand > 0 ? n_cand : 1) * sizeof(int64_t));
    dlpno_slab_pool ud_pool = { 0 }, pair_pool = { 0 };
    int64_t n_udom = 0;
    if (dlpno_canon_unique_domains(bl, nthreads, natm, npao, n_cand, strong_i, strong_j, dom_atm, pao_atm,
            s_pao, f_pao, udoms, &n_udom, pair_ud, &ud_pool) != 0) {
        dlpno_slab_free(&ud_pool);
        gdft_big_free(b_lmo_pao);
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }

    dlpno_pair *pairs = gdft_take_zeros((size_t)(n_cand > 0 ? n_cand : 1) * sizeof(dlpno_pair));
    uint8_t *pair_keep = gdft_take_zeros((size_t)(n_cand > 0 ? n_cand : 1) * sizeof(uint8_t));
    double *pair_weak_e = gdft_take_zeros((size_t)(n_cand > 0 ? n_cand : 1) * sizeof(double));
    dlpno_build_pair_pnos(bl, nthreads, o, npao, nfit_use, n_cand, strong_i, strong_j, pair_ud, udoms,
        f_oo, b_lmo_pao, t_cut_pairs, t_cut_pno, pairs, pair_keep, pair_weak_e, &pair_pool);
    gdft_big_free(b_lmo_pao);
    b_lmo_pao = NULL;

    int64_t *pair_map = gdft_take((size_t)(o * o) * sizeof(int64_t));
    for (int64_t e = 0; e < o * o; e++)
        pair_map[e] = -1;
    int64_t n_strong = 0;
    double e_pno_corr = 0.0, sum_pao = 0.0, sum_pno = 0.0;
    for (int64_t idx = 0; idx < n_cand; idx++) {
        if (!pair_keep[idx]) {
            if (pair_weak_e[idx] != 0.0) { e_weak += pair_weak_e[idx]; n_weak++; }
            continue;
        }
        if (n_strong != idx)
            pairs[n_strong] = pairs[idx];
        const int64_t i = pairs[n_strong].i, j = pairs[n_strong].j;
        pair_map[i * o + j] = pair_map[j * o + i] = n_strong;
        e_pno_corr += pairs[n_strong].e_pno_corr;
        sum_pao += (double)pairs[n_strong].m_ij;
        sum_pno += (double)pairs[n_strong].npno;
        n_strong++;
    }

    double e_strong = 0.0;
    for (int64_t p = 0; p < n_strong; p++) {
        const dlpno_pair *pr = &pairs[p];
        const double sym_wt = (pr->i == pr->j) ? 1.0 : 2.0;
        double pe = 0.0;
        for (int64_t a = 0; a < pr->npno; a++)
            for (int64_t b = 0; b < pr->npno; b++)
                pe += (2.0 * pr->t_pno[a * pr->npno + b] - pr->t_pno[b * pr->npno + a]) * pr->k_pno[a * pr->npno + b];
        e_strong += sym_wt * pe;
    }

    int it = 0;
    const int rc_lmp2 = dlpno_solve_lmp2(bl, nthreads, o, v, npao, n_strong, pairs, pair_map, f_oo, v_pao,
        max_iter, conv, &e_strong, &it);
    dlpno_slab_free(&pair_pool);
    dlpno_slab_free(&ud_pool);
    gdft_arena_free(top_mark);
    free(dip), free(ovlp);
    if (rc_lmp2 != 0)
        return -1;

    const double e_tot = e_strong + e_pno_corr + e_weak;
    *e_corr = e_tot;
    if (stats) {
        stats->e_corr = e_tot;
        stats->e_strong = e_strong;
        stats->e_pno_corr = e_pno_corr;
        stats->e_weak = e_weak;
        stats->n_pairs_tot = (int)npairs_tot;
        stats->n_pairs_strong = (int)n_strong;
        stats->n_pairs_weak = (int)n_weak;
        stats->avg_pao = n_strong > 0 ? sum_pao / (double)n_strong : 0.0;
        stats->avg_pno = n_strong > 0 ? sum_pno / (double)n_strong : 0.0;
        stats->lmp2_iters = it;
        stats->boys_iters = boys_iters;
    }
    return 0;
}

/* AO-Laplace-MP2 (Doser-Lambrecht-Kussmann-Ochsenfeld 2009) using minimax Laplace pseudo-densities
 * P_occ(tau) = C_occ exp((eps_o - mu) tau) C_occ^T and P_vir(tau) = C_vir exp(-(eps_v - mu) tau) C_vir^T
 * contracted directly in AO basis for both opposite-spin (OS) and same-spin (SS) correlation energy. */


