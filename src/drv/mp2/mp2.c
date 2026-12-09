#include "priv.h"
#include "../../../include/gdft/gdft_boys.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_posthf.h"
#include "../../../include/gdft/gdft_scratch.h"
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
    const int64_t nn = n * n;
    int oom = 0;
#pragma omp parallel num_threads(pthr) reduction(| : oom) if (pthr > 1)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tp = gdft_take((size_t)(pb * n * ni) * sizeof(double));
        double *bv = gdft_take((size_t)(pb * ni * v) * sizeof(double));
        const int ok = (tp != NULL && bv != NULL);
        if (!ok)
            oom = 1;
#pragma omp for schedule(static)
        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
            if (!ok)
                continue;
            const int64_t pn = (nfit - p0) < pb ? (nfit - p0) : pb;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, ni, n, 1.0, store + p0 * nn, n, co, ni, 0.0, tp, ni);
            for (int64_t q = 0; q < pn; q++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0,
                    tp + q * n * ni, ni, cv, v, 0.0, bv + q * ni * v, v);
                for (int64_t i = 0; i < ni; i++)
                    memcpy(b_ov + (i * nfit + p0 + q) * v, bv + (q * ni + i) * v, (size_t)v * sizeof(double));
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
#pragma omp parallel num_threads(nth) if (nth > 1 && max_sp >= 8)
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
#pragma omp parallel num_threads(nth) if (nth > 1 && nsp >= 2)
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
#pragma omp parallel num_threads(nth) if (nth > 1 && ntiles >= 2)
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
    if (ov1 <= 0 || o2 <= 0 || v2 <= 0) return 0;
    const int64_t n2 = n * n, ov2 = o2 * v2;
    enum { TILE = 8 };
    const int64_t ntiles = (ov1 + TILE - 1) / TILE;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && ntiles >= 2)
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
#pragma omp parallel for reduction(+:ec) num_threads(nth) schedule(dynamic, 1) if (nth > 1 && o >= 2)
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
#pragma omp parallel for reduction(+:e_aa) num_threads(nth) schedule(dynamic, 1) if (nth > 1 && oa >= 2)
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
#pragma omp parallel for reduction(+:e_bb) num_threads(nth) schedule(dynamic, 1) if (nth > 1 && ob >= 2)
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
#pragma omp parallel for collapse(2) reduction(+:e_ab) num_threads(nth) if (nth > 1 && oa * ob >= 4)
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

static int mp2_build_bov_ovp(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core,
    int64_t o_tot, int64_t i0, int64_t ni, int64_t v, const double *store, const double *C, double *b_ov,
    int nthreads) {
    if (ni <= 0 || v <= 0 || nfit <= 0)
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
    const int64_t nn = n * n;
    int oom = 0;
#pragma omp parallel num_threads(pthr) reduction(| : oom) if (pthr > 1)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tp = gdft_take((size_t)(pb * n * ni) * sizeof(double));
        double *bv = gdft_take((size_t)(pb * ni * v) * sizeof(double));
        const int ok = (tp != NULL && bv != NULL);
        if (!ok)
            oom = 1;
#pragma omp for schedule(static)
        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
            if (!ok)
                continue;
            const int64_t pn = (nfit - p0) < pb ? (nfit - p0) : pb;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, ni, n, 1.0,
                store + p0 * nn, n, co, ni, 0.0, tp, ni);
            for (int64_t q = 0; q < pn; q++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0,
                    tp + q * n * ni, ni, cv, v, 0.0, bv + q * ni * v, v);
            }
            for (int64_t i = 0; i < ni; i++) {
                for (int64_t q0 = 0; q0 < pn; q0 += 8) {
                    const int64_t nq = (pn - q0) < 8 ? (pn - q0) : 8;
                    double *restrict bi = b_ov + i * v * nfit + p0 + q0;
                    for (int64_t a0 = 0; a0 < v; a0 += 8) {
                        const int64_t na = (v - a0) < 8 ? (v - a0) : 8;
                        double tr[8 * 8];
                        for (int64_t qi = 0; qi < nq; qi++) {
                            const double *restrict src = bv + ((q0 + qi) * ni + i) * v + a0;
                            for (int64_t ai = 0; ai < na; ai++)
                                tr[ai * 8 + qi] = src[ai];
                        }
                        for (int64_t ai = 0; ai < na; ai++)
                            memcpy(bi + (a0 + ai) * nfit, tr + ai * 8, (size_t)nq * sizeof(double));
                    }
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
        double diag_e = 0.0;
        for (int64_t ai = 0; ai < na; ai++) {
            const double eija = eij - ev[a0 + ai];
            const double *restrict ka = k_ij + (a0 + ai) * ldk + a0;
            const double *restrict ktr = kt + ai * MP2_TILE;
            const double *restrict evb = ev + a0;
            double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
            for (int64_t bi_t = 0; bi_t < na; bi_t++) {
                const double kab = ka[bi_t], kba = ktr[bi_t];
                row_e += kab * (2.0 * kab - kba) / (eija - evb[bi_t]);
            }
            diag_e += row_e;
        }
        pair_e += diag_e;
        for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
            const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
            for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                const double *restrict kb = k_ij + (b0 + bi_t) * ldk + a0;
                for (int64_t ai = 0; ai < na; ai++)
                    kt[ai * MP2_TILE + bi_t] = kb[ai];
            }
            double off_e = 0.0;
            for (int64_t ai = 0; ai < na; ai++) {
                const double eija = eij - ev[a0 + ai];
                const double *restrict ka = k_ij + (a0 + ai) * ldk + b0;
                const double *restrict ktr = kt + ai * MP2_TILE;
                const double *restrict evb = ev + b0;
                double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                    const double kab = ka[bi_t], kba = ktr[bi_t];
                    row_e += 2.0 * (kab * kab + kba * kba - kab * kba) / (eija - evb[bi_t]);
                }
                off_e += row_e;
            }
            pair_e += off_e;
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
        double diag_e = 0.0;
        for (int64_t ai = 0; ai < na; ai++) {
            const double eija = eij - ev[a0 + ai];
            const double *restrict ka = k_ij + (a0 + ai) * ldk + a0;
            const double *restrict ktr = kt + ai * MP2_TILE;
            const double *restrict evb = ev + a0;
            double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
            for (int64_t bi_t = ai + 1; bi_t < na; bi_t++) {
                const double diff = ka[bi_t] - ktr[bi_t];
                row_e += diff * diff / (eija - evb[bi_t]);
            }
            diag_e += row_e;
        }
        pair_e += diag_e;
        for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
            const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
            for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                const double *restrict kb = k_ij + (b0 + bi_t) * ldk + a0;
                for (int64_t ai = 0; ai < na; ai++)
                    kt[ai * MP2_TILE + bi_t] = kb[ai];
            }
            double tile_e = 0.0;
            for (int64_t ai = 0; ai < na; ai++) {
                const double eija = eij - ev[a0 + ai];
                const double *restrict ka = k_ij + (a0 + ai) * ldk + b0;
                const double *restrict ktr = kt + ai * MP2_TILE;
                const double *restrict evb = ev + b0;
                double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                    const double diff = ka[bi_t] - ktr[bi_t];
                    row_e += diff * diff / (eija - evb[bi_t]);
                }
                tile_e += row_e;
            }
            pair_e += tile_e;
        }
    }
    return pair_e;
}

static inline double mp2_ump2_ab_pair_e(int64_t va, int64_t vb, const double *restrict k_ij, int64_t ldk, double eij,
    const double *restrict eva, const double *restrict evb) {
    double pair_e = 0.0;
    for (int64_t a = 0; a < va; a++) {
        const double eija = eij - eva[a];
        const double *restrict ka = k_ij + a * ldk;
        double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
        for (int64_t b = 0; b < vb; b++)
            row_e += ka[b] * ka[b] / (eija - evb[b]);
        pair_e += row_e;
    }
    return pair_e;
}

static const size_t _MP2_OCC_TILE_CAP = (size_t)8 << 20;
static const int64_t _MP2_OCC_TILE_MAX = 8;
static const size_t _MP2_BATCH_BYTES = (size_t)128 << 20;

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
    const size_t pair_bytes = (size_t)(v1 * v2) * sizeof(double);
    int64_t nb = 1;
    if (pair_bytes > 0 && pair_bytes < _MP2_OCC_TILE_CAP) {
        nb = (int64_t)sqrt((double)(_MP2_OCC_TILE_CAP / pair_bytes));
        if (nb > _MP2_OCC_TILE_MAX)
            nb = _MP2_OCC_TILE_MAX;
        if (nb < 1)
            nb = 1;
    }
    /* Ensure enough block pairs to keep all OpenMP threads saturated. */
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

static int mp2_ump2_ss_run(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core,
    int64_t o, int64_t v, const double *dfb_ri, const double *C, const double *es,
    size_t batch_bytes, int nthreads, int nth_mp2, double *ec_out) {
    if (o < 2 || v <= 0)
        return 0;
    const int64_t ob = mp2_occ_batch(o, v, nfit, batch_bytes);
    double *bi_buf = gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double));
    double *bj_buf = (ob < o) ? gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double)) : bi_buf;
    if (!bi_buf || !bj_buf) {
        if (bj_buf && bj_buf != bi_buf)
            gdft_big_free(bj_buf);
        gdft_big_free(bi_buf);
        return -1;
    }
    const int64_t nb_occ = mp2_occ_tile(v, v, ob, nth_mp2);
    const gdft_mark rmark = gdft_arena_mark();
    double *ev = gdft_take((size_t)v * sizeof(double));
    double *tid_ss = gdft_take((size_t)(nth_mp2 * 8) * sizeof(double));
    if (!ev || !tid_ss) {
        gdft_arena_free(rmark);
        if (bj_buf != bi_buf)
            gdft_big_free(bj_buf);
        gdft_big_free(bi_buf);
        return -1;
    }
    for (int64_t a = 0; a < v; a++)
        ev[a] = (double)es[core + o + a];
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
            memset(tid_ss, 0, (size_t)(nth_mp2 * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_mp2) reduction(| : oom)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *k_blk = gdft_take((size_t)(nb_occ * v * nb_occ * v) * sizeof(double));
                double local_e = 0.0;
                if (!k_blk)
                    oom = 1;
#pragma omp for schedule(dynamic, 1)
                for (int64_t tidx = 0; tidx < ntiles; tidx++) {
                    if (!k_blk)
                        continue;
                    int64_t bi_id, bj_id;
                    if (jb == ib) {
                        bi_id = (int64_t)(0.5 * (double)(2 * nbi + 1 - sqrt((double)(2 * nbi + 1) * (2 * nbi + 1) - 8.0 * (double)tidx)));
                        while (bi_id * (2 * nbi - bi_id + 1) / 2 > tidx)
                            bi_id--;
                        while ((bi_id + 1) * (2 * nbi - bi_id) / 2 <= tidx)
                            bi_id++;
                        bj_id = bi_id + (tidx - bi_id * (2 * nbi - bi_id + 1) / 2);
                    } else {
                        bi_id = tidx / nbj;
                        bj_id = tidx % nbj;
                    }
                    const int64_t il0 = bi_id * nb_occ, jl0 = bj_id * nb_occ;
                    const int64_t mb = (ni - il0) < nb_occ ? (ni - il0) : nb_occ;
                    const int64_t nb = (nj - jl0) < nb_occ ? (nj - jl0) : nb_occ;
                    const int diag_blk = (jb == ib && bi_id == bj_id);
                    if (diag_blk && mb < 2)
                        continue;
                    const double *bi_blk = bi_buf + il0 * v * nfit;
                    const double *bj_blk = bj_use + jl0 * v * nfit;
                    const int64_t ldk = nb * v;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mb * v, nb * v, nfit, 1.0,
                        bi_blk, nfit, bj_blk, nfit, 0.0, k_blk, ldk);
                    for (int64_t il = 0; il < mb; il++) {
                        const int64_t jl_start = diag_blk ? (il + 1) : 0;
                        const int64_t i = i0 + il0 + il;
                        const double ei = (double)es[core + i];
                        for (int64_t jl = jl_start; jl < nb; jl++) {
                            const int64_t j = j0 + jl0 + jl;
                            const double eij = ei + (double)es[core + j];
                            const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                            local_e += mp2_ump2_ss_pair_e(v, k_ij, ldk, eij, ev);
                        }
                    }
                }
                tid_ss[gdft_tid() * 8] = local_e;
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_mp2; t++)
                ec += tid_ss[t * 8];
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

static int mp2_ump2_ab_run(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core,
    int64_t oa, int64_t va, int64_t ob, int64_t vb, const double *dfb_ri, const double *ca, const double *cb,
    const double *ea, const double *eb, size_t batch_bytes, int nthreads, int nth_mp2, double *ec_out) {
    if (oa <= 0 || va <= 0 || ob <= 0 || vb <= 0)
        return 0;
    const size_t half_bytes = batch_bytes / 2;
    const size_t one_a = (size_t)(nfit * va) * sizeof(double);
    const size_t one_b = (size_t)(nfit * vb) * sizeof(double);
    int64_t oba = (one_a > 0 && half_bytes >= one_a) ? (int64_t)(half_bytes / one_a) : 1;
    int64_t obb = (one_b > 0 && half_bytes >= one_b) ? (int64_t)(half_bytes / one_b) : 1;
    if (oba > oa) oba = oa;
    if (obb > ob) obb = ob;
    double *ba_buf = gdft_big_alloc((size_t)(oba * nfit * va) * sizeof(double));
    double *bb_buf = gdft_big_alloc((size_t)(obb * nfit * vb) * sizeof(double));
    if (!ba_buf || !bb_buf) {
        gdft_big_free(ba_buf);
        gdft_big_free(bb_buf);
        return -1;
    }
    const int64_t nb_occ = mp2_occ_tile(va, vb, oba > obb ? oba : obb, nth_mp2);
    const gdft_mark rmark = gdft_arena_mark();
    double *eva = gdft_take((size_t)va * sizeof(double));
    double *evb = gdft_take((size_t)vb * sizeof(double));
    double *tid_ab = gdft_take((size_t)(nth_mp2 * 8) * sizeof(double));
    if (!eva || !evb || !tid_ab) {
        gdft_arena_free(rmark);
        gdft_big_free(ba_buf);
        gdft_big_free(bb_buf);
        return -1;
    }
    for (int64_t a = 0; a < va; a++)
        eva[a] = (double)ea[core + oa + a];
    for (int64_t b = 0; b < vb; b++)
        evb[b] = (double)eb[core + ob + b];
    double ec = 0.0;
    int oom = 0;
    const int64_t nblk_a = (oa + oba - 1) / oba;
    const int64_t nblk_b = (ob + obb - 1) / obb;
    int64_t bb_loaded_jb = -1;
    for (int64_t ib = 0; ib < nblk_a && !oom; ib++) {
        const int64_t i0 = ib * oba;
        const int64_t ni = oa - i0 < oba ? oa - i0 : oba;
        if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, oa, i0, ni, va, dfb_ri, ca, ba_buf, nthreads) != 0) {
            oom = 1;
            break;
        }
        for (int64_t jb = 0; jb < nblk_b && !oom; jb++) {
            const int64_t j0 = jb * obb;
            const int64_t nj = ob - j0 < obb ? ob - j0 : obb;
            if (bb_loaded_jb != jb) {
                if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, ob, j0, nj, vb, dfb_ri, cb, bb_buf, nthreads) != 0) {
                    oom = 1;
                    break;
                }
                bb_loaded_jb = jb;
            }
            const int64_t nbi = (ni + nb_occ - 1) / nb_occ;
            const int64_t nbj = (nj + nb_occ - 1) / nb_occ;
            const int64_t ntiles = nbi * nbj;
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
            memset(tid_ab, 0, (size_t)(nth_mp2 * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_mp2) reduction(| : oom)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *k_blk = gdft_take((size_t)(nb_occ * va * nb_occ * vb) * sizeof(double));
                double local_e = 0.0;
                if (!k_blk)
                    oom = 1;
#pragma omp for schedule(dynamic, 1)
                for (int64_t tidx = 0; tidx < ntiles; tidx++) {
                    if (!k_blk)
                        continue;
                    const int64_t bi_id = tidx / nbj, bj_id = tidx % nbj;
                    const int64_t il0 = bi_id * nb_occ, jl0 = bj_id * nb_occ;
                    const int64_t mb = (ni - il0) < nb_occ ? (ni - il0) : nb_occ;
                    const int64_t nb = (nj - jl0) < nb_occ ? (nj - jl0) : nb_occ;
                    const double *bi_blk = ba_buf + il0 * va * nfit;
                    const double *bj_blk = bb_buf + jl0 * vb * nfit;
                    const int64_t ldk = nb * vb;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mb * va, nb * vb, nfit, 1.0,
                        bi_blk, nfit, bj_blk, nfit, 0.0, k_blk, ldk);
                    for (int64_t il = 0; il < mb; il++) {
                        const int64_t i = i0 + il0 + il;
                        const double ei = (double)ea[core + i];
                        for (int64_t jl = 0; jl < nb; jl++) {
                            const int64_t j = j0 + jl0 + jl;
                            const double eij = ei + (double)eb[core + j];
                            const double *k_ij = k_blk + (il * va) * ldk + jl * vb;
                            local_e += mp2_ump2_ab_pair_e(va, vb, k_ij, ldk, eij, eva, evb);
                        }
                    }
                }
                tid_ab[gdft_tid() * 8] = local_e;
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_mp2; t++)
                ec += tid_ab[t * 8];
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
        }
    }
    gdft_arena_free(rmark);
    gdft_big_free(ba_buf);
    gdft_big_free(bb_buf);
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
    const int nth_mp2 = nthreads > 1 ? nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_ri->nfit;

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0)
            return *e_corr = 0.0, 0;
        const size_t batch_bytes = (job && job->mp2_batch_bytes > 0) ? (size_t)job->mp2_batch_bytes : _MP2_BATCH_BYTES;
        const int64_t ob = mp2_occ_batch(o, v, nfit, batch_bytes);
        double *bi_buf = gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double));
        double *bj_buf = (ob < o) ? gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double)) : bi_buf;
        if (!bi_buf || !bj_buf) {
            if (bj_buf && bj_buf != bi_buf)
                gdft_big_free(bj_buf);
            gdft_big_free(bi_buf);
            return -1;
        }
        const int64_t nb_occ = mp2_occ_tile(v, v, ob, nth_mp2);
        const gdft_mark rmark = gdft_arena_mark();
        double *ev = gdft_take((size_t)v * sizeof(double));
        double *tid_e = gdft_take((size_t)(nth_mp2 * 8) * sizeof(double));
        if (!ev || !tid_e) {
            gdft_arena_free(rmark);
            if (bj_buf != bi_buf)
                gdft_big_free(bj_buf);
            gdft_big_free(bi_buf);
            return -1;
        }
        for (int64_t a = 0; a < v; a++)
            ev[a] = (double)w->eps[core + o + a];
        double ec = 0.0;
        int oom = 0;
        const int64_t nblk_o = (o + ob - 1) / ob;
        int bi_loaded = 0;
        for (int64_t ib = 0; ib < nblk_o && !oom; ib++) {
            const int64_t i0 = ib * ob;
            const int64_t ni = o - i0 < ob ? o - i0 : ob;
            if (!bi_loaded) {
                if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, o, i0, ni, v, dfb_ri, w->C_f, bi_buf, nthreads) != 0) {
                    oom = 1;
                    break;
                }
                bi_loaded = 1;
            }
            /* Sweep j blocks: diagonal first, then descending so j == ib + 1 finishes last in bj_buf for swap reuse. */
            int next_bi_ready = 0;
            for (int64_t step = 0; step < (nblk_o - ib) && !oom; step++) {
                const int64_t jb = (step == 0) ? ib : (nblk_o - step);
                const int64_t j0 = jb * ob;
                const int64_t nj = o - j0 < ob ? o - j0 : ob;
                const double *bj_use = (jb == ib) ? bi_buf : bj_buf;
                if (jb != ib) {
                    if (mp2_build_bov_ovp(bl, nfit, n, nmo, core, o, j0, nj, v, dfb_ri, w->C_f, bj_buf, nthreads) != 0) {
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
                memset(tid_e, 0, (size_t)(nth_mp2 * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_mp2) reduction(| : oom)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    double *k_blk = gdft_take((size_t)(nb_occ * v * nb_occ * v) * sizeof(double));
                    double local_e = 0.0;
                    if (!k_blk)
                        oom = 1;
#pragma omp for schedule(dynamic, 1)
                    for (int64_t tidx = 0; tidx < ntiles; tidx++) {
                        if (!k_blk)
                            continue;
                        int64_t bi_id, bj_id;
                        if (jb == ib) {
                            bi_id = (int64_t)(0.5 * (double)(2 * nbi + 1 - sqrt((double)(2 * nbi + 1) * (2 * nbi + 1) - 8.0 * (double)tidx)));
                            while (bi_id * (2 * nbi - bi_id + 1) / 2 > tidx)
                                bi_id--;
                            while ((bi_id + 1) * (2 * nbi - bi_id) / 2 <= tidx)
                                bi_id++;
                            bj_id = bi_id + (tidx - bi_id * (2 * nbi - bi_id + 1) / 2);
                        } else {
                            bi_id = tidx / nbj;
                            bj_id = tidx % nbj;
                        }
                        const int64_t il0 = bi_id * nb_occ, jl0 = bj_id * nb_occ;
                        const int64_t mb = (ni - il0) < nb_occ ? (ni - il0) : nb_occ;
                        const int64_t nb = (nj - jl0) < nb_occ ? (nj - jl0) : nb_occ;
                        const double *bi_blk = bi_buf + il0 * v * nfit;
                        const double *bj_blk = bj_use + jl0 * v * nfit;
                        const int64_t ldk = nb * v;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mb * v, nb * v, nfit, 1.0,
                            bi_blk, nfit, bj_blk, nfit, 0.0, k_blk, ldk);
                        const int diag_blk = (jb == ib && bi_id == bj_id);
                        for (int64_t il = 0; il < mb; il++) {
                            const int64_t jl_start = diag_blk ? il : 0;
                            const int64_t i = i0 + il0 + il;
                            const double ei = (double)w->eps[core + i];
                            for (int64_t jl = jl_start; jl < nb; jl++) {
                                const int64_t j = j0 + jl0 + jl;
                                const double eij = ei + (double)w->eps[core + j];
                                const double sym_wt = (i == j) ? 1.0 : 2.0;
                                const double *k_ij = k_blk + (il * v) * ldk + jl * v;
                                local_e += sym_wt * mp2_rmp2_pair_e(v, k_ij, ldk, eij, ev);
                            }
                        }
                    }
                    tid_e[gdft_tid() * 8] = local_e;
                    gdft_arena_free(tmark);
                }
                for (int t = 0; t < nth_mp2; t++)
                    ec += tid_e[t * 8];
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
        *e_corr = ec;
        return 0;
    }

    /* Unrestricted UMP2: tiled alpha-alpha, beta-beta, and alpha-beta under batch_bytes */
    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    const size_t batch_bytes = (job && job->mp2_batch_bytes > 0) ? (size_t)job->mp2_batch_bytes : _MP2_BATCH_BYTES;
    double ec = 0.0;
    if (mp2_ump2_ss_run(bl, nfit, n, nmo, core, oa, va, dfb_ri, w->C_f, w->eps, batch_bytes, nthreads, nth_mp2, &ec) != 0)
        return -1;
    if (mp2_ump2_ss_run(bl, nfit, n, nmo, core, ob, vb, dfb_ri, w->C_f + n * nmo, w->eps + n, batch_bytes, nthreads, nth_mp2, &ec) != 0)
        return -1;
    if (mp2_ump2_ab_run(bl, nfit, n, nmo, core, oa, va, ob, vb, dfb_ri, w->C_f, w->C_f + n * nmo,
            w->eps, w->eps + n, batch_bytes, nthreads, nth_mp2, &ec) != 0)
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
#pragma omp parallel num_threads(nth_k) if (nth_k > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        const int64_t rmax = rp > rn ? rp : rn;
        double *tmp = gdft_take((size_t)(n * rmax) * sizeof(double));
        double *loc = k_parts ? (k_parts + (size_t)gdft_tid() * k_stride) : k_out;
        if (tmp) {
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < nfit; p++) {
                const double *bp = dfb + p * nn;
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
#pragma omp parallel num_threads(nth_p) if (nth_p > 1)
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
#pragma omp parallel for collapse(2) num_threads(nth_p) schedule(static) if (nth_p > 1)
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
#pragma omp parallel for num_threads(nth_p) schedule(static) if (nth_p > 1 && vv2 >= 4096)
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

/* Takatsuka-Ten-no-Hackbusch / Braess-Hackbusch minimax Laplace quadrature tables for 1/x on [1, R]. */
typedef struct { int ntau; double r_max; double err; double t[10]; double w[10]; } mp2_laplace_rule;
static const mp2_laplace_rule _mp2_laplace_tbl[] = {
    { 5, 2.0, 1.438e-07, { 1.1064469859453999e-01, 6.0428933300404375e-01, 1.5933839889607124e+00, 3.3237744175236195e+00, 6.4480881963794641e+00 }, { 2.8626540175939313e-01, 7.1643863346109926e-01, 1.2996703395562532e+00, 2.2548039620358367e+00, 4.3324986685320042e+00 } },
    { 5, 5.0, 5.714e-07, { 9.2621677398318711e-02, 5.0962406068364330e-01, 1.3638963127420176e+00, 2.9121528743669698e+00, 5.8242811475252134e+00 }, { 2.4002878600735850e-01, 6.0973946601091511e-01, 1.1385131818076237e+00, 2.0549785308584370e+00, 4.1081949476950266e+00 } },
    { 5, 10.0, 4.243e-06, { 6.4797316419817591e-02, 3.6329424039941466e-01, 1.0098085006604185e+00, 2.2813077185127582e+00, 4.8771539528581114e+00 }, { 1.6861003355919191e-01, 4.4474622323770524e-01, 8.9143002255291015e-01, 1.7540776686946322e+00, 3.7773593672256878e+00 } },
    { 5, 20.0, 2.521e-05, { 3.9791036501249537e-02, 2.3131332861665740e-01, 6.8992456895443299e-01, 1.7098435290657272e+00, 4.0149225904104888e+00 }, { 1.0434198719695224e-01, 2.9555857441737571e-01, 6.6783134786319043e-01, 1.4788816629677053e+00, 3.4728708687889482e+00 } },
    { 5, 50.0, 1.110e-04, { 2.0598517093252191e-02, 1.2946507209809319e-01, 4.3979723907709789e-01, 1.2499372806200564e+00, 3.2997722644641239e+00 }, { 5.4928968895575539e-02, 1.7972260859086156e-01, 4.8760926583231867e-01, 1.2421875618806182e+00, 3.2030368079812996e+00 } },
    { 5, 100.0, 2.274e-04, { 1.2552727536831157e-02, 8.6549394558227299e-02, 3.3100124203852449e-01, 1.0393832386594770e+00, 2.9584699501685736e+00 }, { 3.4210303380017640e-02, 1.3026229561606992e-01, 4.0415841464826241e-01, 1.1232181650128574e+00, 3.0638169795648982e+00 } },
    { 5, 200.0, 3.707e-04, { 7.7919807712194733e-03, 6.1030289438755499e-02, 2.6354518732353138e-01, 9.0230600211026768e-01, 2.7287537123744721e+00 }, { 2.1992413708795733e-02, 1.0020642630961082e-01, 3.4896375315476375e-01, 1.0398863304753587e+00, 2.9648212290459042e+00 } },
    { 5, 500.0, 5.517e-04, { 4.4700911659448749e-03, 4.3042234245514462e-02, 2.1332569958333736e-01, 7.9513224459464038e-01, 2.5436793092443599e+00 }, { 1.3537187431097093e-02, 7.8245171834653043e-02, 3.0503984646548221e-01, 9.7044130102940529e-01, 2.8813614434010972e+00 } },
    { 5, 1000.0, 6.385e-04, { 3.4004606033229039e-03, 3.7149816425555156e-02, 1.9603210902156046e-01, 7.5684840380919705e-01, 2.4761709045689719e+00 }, { 1.0838273202312136e-02, 7.0764496433001686e-02, 2.8913821273797269e-01, 9.4454176195250605e-01, 2.8500006248912984e+00 } },
    { 5, 5000.0, 6.428e-04, { 3.3529126997221968e-03, 3.6885531723650625e-02, 1.9524291322999751e-01, 7.5508135252556208e-01, 2.4730353400025593e+00 }, { 1.0718604644264341e-02, 7.0423945910272151e-02, 2.8840122743345425e-01, 9.4333104682125990e-01, 2.8485313810063304e+00 } },
    { 6, 2.0, 7.387e-10, { 1.7926329382167777e-01, 9.6620678314529840e-01, 2.4822595739353979e+00, 4.9657786958760228e+00, 9.0686712302016002e+00, 3.7631696175594172e+01 }, { 4.6242642652344851e-01, 1.1270371122028051e+00, 1.9417065847165276e+00, 3.1171912002792195e+00, 5.4463962289580676e+00, 1.1760365567930585e+03 } },
    { 6, 5.0, 5.871e-07, { 4.8324687184111766e-02, 2.6681893727150507e-01, 7.1847580881223272e-01, 1.5417147959652728e+00, 3.0340782415750716e+00, 5.8934578940968132e+00 }, { 1.2533164991460527e-01, 3.2055510964065509e-01, 6.0466010829785399e-01, 1.0886952352989905e+00, 1.9978420857308374e+00, 4.0606478247103608e+00 } },
    { 6, 10.0, 5.871e-07, { 4.8324687184111766e-02, 2.6681893727150507e-01, 7.1847580881223272e-01, 1.5417147959652728e+00, 3.0340782415750716e+00, 5.8934578940968132e+00 }, { 1.2533164991460527e-01, 3.2055510964065509e-01, 6.0466010829785399e-01, 1.0886952352989905e+00, 1.9978420857308374e+00, 4.0606478247103608e+00 } },
    { 6, 20.0, 4.474e-06, { 2.9083884326833741e-02, 1.6474654459577961e-01, 4.6708400065647177e-01, 1.0801562723673512e+00, 2.3134157874743764e+00, 4.8790615411634093e+00 }, { 7.5847675592358360e-02, 2.0417393659996694e-01, 4.2335990682568375e-01, 8.5168301303376037e-01, 1.7193091443587420e+00, 3.7512907634947332e+00 } },
    { 6, 50.0, 1.872e-05, { 1.6893837549934888e-02, 9.9609177716212791e-02, 3.0476523685518886e-01, 7.7531837456028574e-01, 1.8222505433879712e+00, 4.1681458249190602e+00 }, { 4.4433418225754549e-02, 1.2933083469899942e-01, 3.0367117481717276e-01, 6.8639852879894780e-01, 1.5138503005031179e+00, 3.5185424127187113e+00 } },
    { 6, 100.0, 4.760e-05, { 1.0105361422280117e-02, 6.3047379822386451e-02, 2.1176070251244145e-01, 5.9366012535875545e-01, 1.5164074771082012e+00, 3.7104671534910802e+00 }, { 2.6903750551817034e-02, 8.6888404268499725e-02, 2.3221984824613109e-01, 5.7977447289159423e-01, 1.3735366714140840e+00, 3.3571561633259597e+00 } },
    { 6, 200.0, 9.217e-05, { 6.0745565761483357e-03, 4.1165691674025680e-02, 1.5431500327984277e-01, 4.7583402436525130e-01, 1.3088413248332671e+00, 3.3901113747130167e+00 }, { 1.6484632587571463e-02, 6.1106764953041959e-02, 1.8555599260685279e-01, 5.0474577175000213e-01, 1.2702003730064340e+00, 3.2370283079901205e+00 } },
    { 6, 500.0, 1.649e-04, { 3.1893814777126757e-03, 2.5338999812642718e-02, 1.1066043310029150e-01, 3.8089514199003682e-01, 1.1335878750189030e+00, 3.1114724550008486e+00 }, { 9.0407516445183897e-03, 4.1953026815172136e-02, 1.4748815582352701e-01, 4.3914352552698621e-01, 1.1761879356110980e+00, 3.1267420200642708e+00 } },
    { 6, 1000.0, 2.177e-04, { 2.0618552651207774e-03, 1.9057394570167037e-02, 9.2269168581934569e-02, 3.3863901087684734e-01, 1.0524587605271769e+00, 2.9793845842442623e+00 }, { 6.1493502624016313e-03, 3.4049127402299720e-02, 1.3031750379262630e-01, 4.0794815874830992e-01, 1.1301170669911493e+00, 3.0723153026182515e+00 } },
    { 6, 5000.0, 2.646e-04, { 1.3802019852442841e-03, 1.5183614612494834e-02, 8.0361512578381200e-02, 3.1025561035890686e-01, 9.9661148965404389e-01, 2.8871396595536445e+00 }, { 4.4122354544891690e-03, 2.8989220629524904e-02, 1.1867791210738879e-01, 3.8613951386571643e-01, 1.0973265631704385e+00, 3.0334106135786039e+00 } },
    { 7, 2.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 5.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 10.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 20.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 50.0, 4.259e-06, { 1.2653528513222812e-02, 7.2588448086970639e-02, 2.1094308143033072e-01, 5.0361013038308611e-01, 1.1090253315532397e+00, 2.3405539065501544e+00, 4.9089591653129654e+00 }, { 3.3088056224031263e-02, 9.1319914237420391e-02, 1.9747869816076258e-01, 4.1323044513427865e-01, 8.4701757563945956e-01, 1.7201912984968584e+00, 3.7556212686533610e+00 } },
    { 7, 100.0, 9.841e-06, { 8.4890821687807552e-03, 5.0116642260064334e-02, 1.5366998380088087e-01, 3.9160355601283697e-01, 9.1783365314356746e-01, 2.0447798747301076e+00, 4.4889127661082382e+00 }, { 2.2333642646796322e-02, 6.5162011102596923e-02, 1.5346948562214982e-01, 3.4692296475923429e-01, 7.5471794165547867e-01, 1.6044221379657984e+00, 3.6234684973415630e+00 } },
    { 7, 200.0, 2.261e-05, { 5.0213411655004158e-03, 3.1254640742120393e-02, 1.0459702439579267e-01, 2.9205226581325222e-01, 7.4075045561119068e-01, 1.7609744018964997e+00, 4.0759036532473445e+00 }, { 1.3361554671661561e-02, 4.2972845994739377e-02, 1.1430293581982934e-01, 2.8388811558112381e-01, 6.6223227180412270e-01, 1.4847175263544365e+00, 3.4859753451418034e+00 } },
    { 7, 500.0, 4.842e-05, { 2.5357979392006836e-03, 1.7578759470360885e-02, 6.7613168808427548e-02, 2.1262834145388568e-01, 5.9156022930441166e-01, 1.5113889388481019e+00, 3.7022956568579941e+00 }, { 6.9203050313900944e-03, 2.6567898433073171e-02, 8.2863746779195724e-02, 2.2897941388792190e-01, 5.7693244162912372e-01, 1.3704988309581232e+00, 3.3539045664292728e+00 } },
    { 7, 1000.0, 7.153e-05, { 1.5465907910035043e-03, 1.2056643623913763e-02, 5.1852490236906967e-02, 1.7661795084819940e-01, 5.2036351295531447e-01, 1.3877091500594898e+00, 3.5126937929108331e+00 }, { 4.3590322938192559e-03, 1.9739938244586159e-02, 6.8465312496213029e-02, 2.0200683042936954e-01, 5.3305669855948101e-01, 1.3100924272873626e+00, 3.2836589172291282e+00 } },
    { 7, 5000.0, 1.146e-04, { 6.3081380332461780e-04, 6.8171412282651243e-03, 3.5791608983451656e-02, 1.3754098918370727e-01, 4.3942934173722475e-01, 1.2424397100333948e+00, 3.2854539013393151e+00 }, { 2.0013113316594507e-03, 1.2937891533456532e-02, 5.2652473625883378e-02, 1.7061649878720547e-01, 4.8000668973016830e-01, 1.2353112730182347e+00, 3.1962532250615130e+00 } },
    { 8, 2.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 5.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 10.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 20.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 50.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 100.0, 2.016e-06, { 7.3303678781379920e-03, 4.1899841851872309e-02, 1.2090283024081863e-01, 2.8592429094377519e-01, 6.2290281233352685e-01, 1.2950331291742094e+00, 2.6150915212418400e+00, 5.2886811813258117e+00 }, { 1.9153697183202499e-02, 5.2487499002791760e-02, 1.1214831729314229e-01, 2.3171781896145568e-01, 4.6839273692602379e-01, 9.2519886788651129e-01, 1.8180761388612705e+00, 3.8678537710761556e+00 } },
    { 8, 200.0, 5.498e-06, { 4.2923691360661088e-03, 2.5415423032459434e-02, 7.8339338411348880e-02, 2.0079260618672429e-01, 4.7263952677264082e-01, 1.0517208515493157e+00, 2.2505781716288107e+00, 4.7811047547999266e+00 }, { 1.1299708302793207e-02, 3.3153846815374075e-02, 7.8696578487719826e-02, 1.7896365647410239e-01, 3.8991138362371863e-01, 8.1749215485226145e-01, 1.6846079137462260e+00, 3.7155370461553328e+00 } },
    { 8, 500.0, 1.407e-05, { 2.1229535257917564e-03, 1.3506419875836184e-02, 4.6673718612285510e-02, 1.3425396212992705e-01, 3.4855875603737746e-01, 8.4062440499571589e-01, 1.9217275878072118e+00, 4.3108989392586841e+00 }, { 5.6765954575589798e-03, 1.8968428468606108e-02, 5.2510258573554250e-02, 1.3408946289751919e-01, 3.1848365494413972e-01, 7.1459675140456036e-01, 1.5533459934120633e+00, 3.5650469290736555e+00 } },
    { 8, 1000.0, 2.321e-05, { 1.2593275615688715e-03, 8.6978510900659785e-03, 3.3318201224576016e-02, 1.0444134369547345e-01, 2.8970594712576986e-01, 7.3570669524420029e-01, 1.7524189959809322e+00, 4.0631526568413499e+00 }, { 3.4335762523191849e-03, 1.3108058884607773e-02, 4.0711378725103241e-02, 1.1217167474901070e-01, 2.8153044732503496e-01, 6.5914139226741719e-01, 1.4808120059944649e+00, 3.4815320915865504e+00 } },
    { 8, 5000.0, 4.596e-05, { 4.1969920118481804e-04, 3.9154583765672966e-03, 1.9060102514310503e-02, 7.0154875514158443e-02, 2.1780047897784960e-01, 6.0141110824768329e-01, 1.5281833797612210e+00, 3.7277729873241139e+00 }, { 1.2560129417254296e-03, 7.0239053182836759e-03, 2.6995379227771496e-02, 8.4632340196201070e-02, 2.3255735298016494e-01, 5.8275904572291393e-01, 1.3784658674108945e+00, 3.3631586588982985e+00 } },
    { 9, 2.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 5.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 10.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 20.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 50.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 100.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 200.0, 1.327e-06, { 3.7535060199138806e-03, 2.1551821486364288e-02, 6.2736314046507660e-02, 1.5006278080420582e-01, 3.3060550236511893e-01, 6.9340501997989712e-01, 1.4030304026810891e+00, 2.7716771143485666e+00, 5.5024334789641749e+00 }, { 9.8170283446990698e-03, 2.7141832265904147e-02, 5.8855543230646075e-02, 1.2336869769532406e-01, 2.5203342880102669e-01, 4.9995642503392207e-01, 9.6854026045584229e-01, 1.8714190930131043e+00, 3.9288431285052541e+00 } },
    { 9, 500.0, 4.061e-06, { 1.8316193303489453e-03, 1.1048247634979838e-02, 3.5164887633539657e-02, 9.3342518242064035e-02, 2.2661138051738547e-01, 5.1696999680007216e-01, 1.1237641472551536e+00, 2.3595016845629213e+00, 4.9339326591041379e+00 }, { 4.8408422934610208e-03, 1.4706549583695638e-02, 3.6569178023167379e-02, 8.6321959700274106e-02, 1.9331293965203031e-01, 4.1285607643719530e-01, 8.4998689304993325e-01, 1.7254635321305454e+00, 3.7623131952959343e+00 } },
    { 9, 1000.0, 7.468e-06, { 1.0697132699605835e-03, 6.8276991739800660e-03, 2.3702137693277021e-02, 6.8457029810045783e-02, 1.7828533013525485e-01, 4.3064914120566794e-01, 9.8118117888199885e-01, 2.1420504838959018e+00, 4.6272998706001829e+00 }, { 2.8624090244301734e-03, 9.6180996793003067e-03, 2.6772709917619254e-02, 6.8621355394769670e-02, 1.6335267598568393e-01, 3.6616153617853830e-01, 7.8406018534028477e-01, 1.6424763492906655e+00, 3.6673469951412123e+00 } },
    { 9, 5000.0, 1.804e-05, { 3.2544046637704227e-04, 2.6180516804545696e-03, 1.1545178108613168e-02, 3.9976413337588237e-02, 1.1906407915862746e-01, 3.1875342071251522e-01, 7.8790447446325906e-01, 1.8371950129050412e+00, 4.1877311476320669e+00 }, { 9.2606287775876916e-04, 4.3656642177021879e-03, 1.5476138317690770e-02, 4.6256430697834278e-02, 1.2294950476340535e-01, 3.0000629498221393e-01, 6.8711658744950832e-01, 1.5175870290280635e+00, 3.5239143470042071e+00 } },
};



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
                double *tmp_i = gdft_take((size_t)n * sizeof(double));
                double *tmp_j = gdft_take((size_t)n * sizeof(double));
                for (int64_t p = 0; p < nfit_g; p++) {
                    const double *bp = w->dfb + p * n * n;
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
                for (int64_t dp = 0; dp < pb; dp++) {
                    const int64_t p = p0 + dp;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, l_occ, o, dfb + p * nn, n, 0.0, tmp_on, n);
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


