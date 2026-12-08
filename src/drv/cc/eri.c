#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int (*cc_cint_fn)(double *out, int *dims, int *shls, int *atm, int natm,
    int *bas, int nbas, double *env, void *opt, double *cache);

typedef struct {
    int s0, s1;
    double q;
} cc_sp;

static int cc_sp_cmp(const void *pa, const void *pb) {
    const double qa = ((const cc_sp *)pa)->q, qb = ((const cc_sp *)pb)->q;
    return (qb > qa) - (qb < qa);
}

int cc_eri_build_packed(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *eri_pk) {
    GDFT_SPAN_FN("cc");
    if (!job->ci || !job->ci->eri)
        return -1;
    const cc_cint_fn fn_eri = (cc_cint_fn)(intptr_t)job->ci->eri;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = w->n, np_ao = n * (n + 1) / 2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const double tol = job->cc_schwarz_tol > 0.0 ? job->cc_schwarz_tol : 1e-12;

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
#pragma omp parallel num_threads(nth) if (nth > 1)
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

    cc_sp *sps = gdft_take((size_t)max_sp * sizeof(cc_sp));
    if (!sps) {
        if (opt && job->ci->opt_del) job->ci->opt_del(&opt);
        gdft_arena_free(am);
        return -1;
    }
    int64_t nsp = 0;
    for (int s0 = 0; s0 < nbas; s0++)
        for (int s1 = 0; s1 <= s0; s1++) {
            const double q01 = sch[(int64_t)s0 * nbas + s1];
            if (q01 < tol) continue;
            sps[nsp++] = (cc_sp){ s0, s1, q01 };
        }
    qsort(sps, (size_t)nsp, sizeof(cc_sp), cc_sp_cmp);
    memset(eri_pk, 0, (size_t)(np_ao * np_ao) * sizeof(double));

#pragma omp parallel num_threads(nth) if (nth > 1)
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
    gdft_arena_free(am);
    return 0;
}

/* 2-stage symmetric BLAS-3 AO->MO transform: eri_pk[np_ao, np_ao] -> mo_pk[mp, mp] where mp = m*(m+1)/2. */
int cc_eri_ao2mo_sym(const gdft_blas *bl, int64_t n, int64_t m, const double *eri_pk, const double *cmo,
    double *mo_pk, int nth) {
    GDFT_SPAN_FN("cc");
    if (m <= 0) return 0;
    const int64_t n2 = n * n, m2 = m * m;
    const int64_t np_ao = n * (n + 1) / 2, mp = m * (m + 1) / 2;
    double *half = gdft_big_alloc((size_t)(np_ao * mp) * sizeof(double));
    if (!half) return -1;
    enum { TILE = 8 };
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);

    /* Transform right pair index from AO to MO: eri_pk[pq_ao, rs_ao] to half[pq_ao, rs_mo] */
    const int64_t nt1 = (np_ao + TILE - 1) / TILE;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *amat = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tmat = gdft_take((size_t)(TILE * n * m) * sizeof(double));
        double *mmat = gdft_take((size_t)m2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt1; ti++) {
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
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, m, n, 1.0, amat, n, cmo, m, 0.0, tmat, m);
            for (int64_t t = 0; t < nb; t++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, cmo, m, tmat + t * n * m, m, 0.0, mmat, m);
                double *dst = half + (p0 + t) * mp;
                for (int64_t r = 0; r < m; r++)
                    memcpy(dst + r * (r + 1) / 2, mmat + r * m, (size_t)(r + 1) * sizeof(double));
            }
        }
        gdft_arena_free(tm);
    }

    /* Transform left pair index from AO to MO: half[pq_ao, rs_mo] to mo_pk[pq_mo, rs_mo] */
    const int64_t nt2 = (mp + TILE - 1) / TILE;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *amat = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tmat = gdft_take((size_t)(TILE * n * m) * sizeof(double));
        double *mmat = gdft_take((size_t)m2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt2; ti++) {
            const int64_t r0 = ti * TILE;
            const int64_t nb = (mp - r0 < TILE) ? (mp - r0) : TILE;
            for (int64_t mu = 0; mu < n; mu++) {
                const int64_t rb = mu * (mu + 1) / 2;
                for (int64_t nu = 0; nu <= mu; nu++) {
                    const double *src = half + (rb + nu) * mp + r0;
                    const int64_t o_mn = mu * n + nu, o_nm = nu * n + mu;
                    for (int64_t t = 0; t < nb; t++) {
                        const double val = src[t];
                        double *ap = amat + t * n2;
                        ap[o_mn] = val;
                        ap[o_nm] = val;
                    }
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, m, n, 1.0, amat, n, cmo, m, 0.0, tmat, m);
            for (int64_t t = 0; t < nb; t++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, cmo, m, tmat + t * n * m, m, 0.0, mmat, m);
                double *dst = mo_pk + (r0 + t) * mp;
                for (int64_t p = 0; p < m; p++)
                    memcpy(dst + p * (p + 1) / 2, mmat + p * m, (size_t)(p + 1) * sizeof(double));
            }
        }
        gdft_arena_free(tm);
    }

    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    gdft_big_free(half);
    return 0;
}

/* Cross-spin transform: eri_pk[np_ao, np_ao] -> mo_ab[mp_a, mp_b] = (p_a q_a | r_b s_b). */
int cc_eri_ao2mo_cross(const gdft_blas *bl, int64_t n, int64_t ma, int64_t mb, const double *eri_pk,
    const double *ca, const double *cb, double *mo_ab, int nth) {
    GDFT_SPAN_FN("cc");
    if (ma <= 0 || mb <= 0) return 0;
    const int64_t n2 = n * n, ma2 = ma * ma, mb2 = mb * mb;
    const int64_t np_ao = n * (n + 1) / 2, mpa = ma * (ma + 1) / 2, mpb = mb * (mb + 1) / 2;
    double *half_b = gdft_big_alloc((size_t)(np_ao * mpb) * sizeof(double));
    if (!half_b) return -1;
    enum { TILE = 8 };
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);

    const int64_t nt1 = (np_ao + TILE - 1) / TILE;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *amat = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tmat = gdft_take((size_t)(TILE * n * mb) * sizeof(double));
        double *mmat = gdft_take((size_t)mb2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt1; ti++) {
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
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, mb, n, 1.0, amat, n, cb, mb, 0.0, tmat, mb);
            for (int64_t t = 0; t < nb; t++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, mb, n, 1.0, cb, mb, tmat + t * n * mb, mb, 0.0, mmat, mb);
                double *dst = half_b + (p0 + t) * mpb;
                for (int64_t r = 0; r < mb; r++)
                    memcpy(dst + r * (r + 1) / 2, mmat + r * mb, (size_t)(r + 1) * sizeof(double));
            }
        }
        gdft_arena_free(tm);
    }

    const int64_t nt2 = (mpb + TILE - 1) / TILE;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *amat = gdft_take((size_t)(TILE * n2) * sizeof(double));
        double *tmat = gdft_take((size_t)(TILE * n * ma) * sizeof(double));
        double *mmat = gdft_take((size_t)ma2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt2; ti++) {
            const int64_t r0 = ti * TILE;
            const int64_t nb = (mpb - r0 < TILE) ? (mpb - r0) : TILE;
            for (int64_t mu = 0; mu < n; mu++) {
                const int64_t rb = mu * (mu + 1) / 2;
                for (int64_t nu = 0; nu <= mu; nu++) {
                    const double *src = half_b + (rb + nu) * mpb + r0;
                    const int64_t o_mn = mu * n + nu, o_nm = nu * n + mu;
                    for (int64_t t = 0; t < nb; t++) {
                        const double val = src[t];
                        double *ap = amat + t * n2;
                        ap[o_mn] = val;
                        ap[o_nm] = val;
                    }
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, ma, n, 1.0, amat, n, ca, ma, 0.0, tmat, ma);
            for (int64_t t = 0; t < nb; t++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ma, ma, n, 1.0, ca, ma, tmat + t * n * ma, ma, 0.0, mmat, ma);
                const int64_t rs = r0 + t;
                for (int64_t p = 0; p < ma; p++) {
                    const int64_t pb = p * (p + 1) / 2;
                    for (int64_t q = 0; q <= p; q++)
                        mo_ab[(pb + q) * mpb + rs] = mmat[p * ma + q];
                }
            }
        }
        gdft_arena_free(tm);
    }

    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    gdft_big_free(half_b);
    return 0;
}
