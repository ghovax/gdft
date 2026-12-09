#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int64_t cc_tri(int64_t p, int64_t q) {
    return p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
}

void cc_diis(int cnt, int64_t n, double *const *restrict xs, double *const *restrict es, double *restrict out) {
    if (cnt > CC_DIIS_CAP) cnt = CC_DIIS_CAP;
    const int d = cnt + 1;
    double a[(CC_DIIS_CAP + 1) * (CC_DIIS_CAP + 1)], b[CC_DIIS_CAP + 1];
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    {
        const int64_t blk = 4096;
        const int64_t nblk = (n + blk - 1) / blk;
#pragma omp parallel
        {
            double loc[(CC_DIIS_CAP + 1) * (CC_DIIS_CAP + 1)];
            memset(loc, 0, sizeof(loc));
#pragma omp for schedule(static)
            for (int64_t b0 = 0; b0 < nblk; b0++) {
                const int64_t k0 = b0 * blk;
                const int64_t len = (n - k0 < blk) ? (n - k0) : blk;
                for (int i = 0; i < cnt; i++) {
                    const double *restrict ei = es[i] + k0;
                    for (int j = i; j < cnt; j++) {
                        const double *restrict ej = es[j] + k0;
                        double s = 0.0;
#pragma omp simd reduction(+ : s)
                        for (int64_t k = 0; k < len; k++)
                            s += ei[k] * ej[k];
                        loc[i * d + j] += s;
                    }
                }
            }
#pragma omp critical
            {
                for (int i = 0; i < cnt; i++)
                    for (int j = i; j < cnt; j++)
                        a[i * d + j] += loc[i * d + j];
            }
        }
        for (int i = 0; i < cnt; i++) {
            for (int j = i + 1; j < cnt; j++)
                a[j * d + i] = a[i * d + j];
            a[i * d + cnt] = a[cnt * d + i] = -1.0;
        }
    }
    b[cnt] = -1.0;
    for (int i = 0; i < cnt; i++)
        a[i * d + i] *= (1.0 + 1e-12);
    for (int k = 0; k < d; k++) {
        int piv = k;
        double mx = fabs(a[k * d + k]);
        for (int i = k + 1; i < d; i++) {
            const double v = fabs(a[i * d + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-18) {
            memcpy(out, xs[cnt - 1], (size_t)n * sizeof(double));
            return;
        }
        if (piv != k) {
            for (int j = k; j < d; j++) {
                const double t = a[k * d + j]; a[k * d + j] = a[piv * d + j]; a[piv * d + j] = t;
            }
            const double t = b[k]; b[k] = b[piv]; b[piv] = t;
        }
        const double inv = 1.0 / a[k * d + k];
        for (int i = k + 1; i < d; i++) {
            const double f = a[i * d + k] * inv;
            for (int j = k + 1; j < d; j++)
                a[i * d + j] -= f * a[k * d + j];
            b[i] -= f * b[k];
        }
    }
    double c[9] = { 0 };
    for (int i = d - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < d; j++) s -= a[i * d + j] * c[j];
        c[i] = s / a[i * d + i];
    }
    for (int i = 0; i < cnt; i++) {
        if (!isfinite(c[i]) || fabs(c[i]) > 1e3) {
            memcpy(out, xs[cnt - 1], (size_t)n * sizeof(double));
            return;
        }
    }
    {
        const int64_t blk = 4096;
        const int64_t nblk = (n + blk - 1) / blk;
#pragma omp parallel for schedule(static)
        for (int64_t b0 = 0; b0 < nblk; b0++) {
            const int64_t k0 = b0 * blk;
            const int64_t len = (n - k0 < blk) ? (n - k0) : blk;
            double *restrict op = out + k0;
            const double c0 = c[0];
            const double *restrict x0 = xs[0] + k0;
#pragma omp simd
            for (int64_t k = 0; k < len; k++)
                op[k] = c0 * x0[k];
            for (int i = 1; i < cnt; i++) {
                const double ci = c[i];
                const double *restrict xi = xs[i] + k0;
#pragma omp simd
                for (int64_t k = 0; k < len; k++)
                    op[k] += ci * xi[k];
            }
        }
    }
}

static void cc_slice_bpq(int nth, int64_t nfit, int64_t o, int64_t v, const double *bpq,
    double *b_oo, double *b_ov, double *b_vv) {
    (void)nth;
    const int64_t m = o + v, m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t p = 0; p < nfit; p++) {
        const double *sp = bpq + p * m2;
        double *doo = b_oo + p * o2, *dov = b_ov + p * ov, *dvv = b_vv + p * v2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(doo + i * o, sp + i * m, (size_t)o * sizeof(double));
            memcpy(dov + i * v, sp + i * m + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(dvv + a * v, sp + (o + a) * m + o, (size_t)v * sizeof(double));
    }
}

int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    double tol, double *e_corr, double **out_t1, double **out_t2, double **out_eri) {
    GDFT_SPAN_FN("cc");
    if (mol->nspin != 1)
        return -1;
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    const gdft_mark bm = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(am);
        return -1;
    }

    if (gdft_df_bpq(bl, job, nfit, n, nmo, core, m, dfb_cc, w->C_f, bpq) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo, b_ov, b_vv);
    if (!out_eri) {
        gdft_arena_free(bm);
        bpq = NULL;
    }

    const int st = cc_rhf_solve(bl, job, nth, o, v, nfit, b_oo, b_ov, b_vv,
        NULL, NULL, NULL, NULL, NULL, NULL,
        w->eps + core, w->eps + core + o, kind, maxit_cap, job->cc_diis_max > 0 ? job->cc_diis_max : CC_DIIS, tol, e_corr, out_t1, out_t2);
    if (st != 0) {
        gdft_arena_free(am);
        return st;
    }

    if (out_eri) {
        double *eri_out = malloc((size_t)(m2 * m2) * sizeof(double));
        if (!eri_out) {
            if (out_t1 && *out_t1) { free(*out_t1); *out_t1 = NULL; }
            if (out_t2 && *out_t2) { free(*out_t2); *out_t2 = NULL; }
            gdft_arena_free(am);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m2, nfit, 1.0, bpq, m2, bpq, m2, 0.0, eri_out, m2);
        *out_eri = eri_out;
    }

    gdft_arena_free(am);
    return 0;
}

static int cc_exact_rhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind,
    int maxit, double tol, double *e_corr) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, np_ao = n * (n + 1) / 2;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t mp = m * (m + 1) / 2, o2 = o * o, v2 = v * v, ov = o * v;
    const gdft_mark am = gdft_arena_mark();

    double *eri_pk = gdft_big_alloc((size_t)(np_ao * np_ao) * sizeof(double));
    double *cmo = gdft_take((size_t)(n * m) * sizeof(double));
    double *mo_pk = gdft_big_alloc((size_t)(mp * mp) * sizeof(double));
    double *ex_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *ex_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *ex_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *ex_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *ex_vvov = gdft_big_alloc((size_t)(v2 * ov) * sizeof(double));
    double *ex_vvvv = gdft_big_alloc((size_t)(v2 * v2) * sizeof(double));
    if (!eri_pk || !cmo || !mo_pk || !ex_oooo || !ex_ooov || !ex_ovov || !ex_oovv || !ex_vvov || !ex_vvvv) {
        gdft_big_free(eri_pk); gdft_big_free(mo_pk); gdft_big_free(ex_vvov); gdft_big_free(ex_vvvv);
        gdft_arena_free(am);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < m; p++)
            cmo[mu * m + p] = w->C_f[mu * nmo + core + p];

    int st = cc_eri_build_packed(w, job, mol, eri_pk);
    if (st == 0) st = cc_eri_ao2mo_sym(bl, n, m, eri_pk, cmo, mo_pk, nth);
    gdft_big_free(eri_pk);

    if (st == 0) {
        #define MO(p, q, r, s) mo_pk[cc_tri(p, q) * mp + cc_tri(r, s)]
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                for (int64_t k = 0; k < o; k++) {
                    for (int64_t l = 0; l < o; l++)
                        ex_oooo[(i * o + j) * o2 + k * o + l] = MO(i, j, k, l);
                    for (int64_t a = 0; a < v; a++)
                        ex_ooov[(i * o + j) * ov + k * v + a] = MO(i, j, k, o + a);
                }
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        ex_oovv[(i * o + j) * v2 + a * v + b] = MO(i, j, o + a, o + b);
            }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t b = 0; b < v; b++)
                        ex_ovov[(i * v + a) * ov + j * v + b] = MO(i, o + a, j, o + b);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++) {
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        ex_vvov[(a * v + b) * ov + k * v + c] = MO(o + a, o + b, k, o + c);
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++)
                        ex_vvvv[(a * v + b) * v2 + c * v + d] = MO(o + a, o + c, o + b, o + d);
            }
        #undef MO
        gdft_big_free(mo_pk);
        mo_pk = NULL;

        st = cc_rhf_solve(bl, job, nth, o, v, 0, NULL, NULL, NULL,
            ex_oooo, ex_ooov, ex_ovov, ex_oovv, ex_vvov, ex_vvvv,
            w->eps + core, w->eps + core + o, kind, maxit, job->cc_diis_max > 0 ? job->cc_diis_max : CC_DIIS, tol, e_corr, NULL, NULL);
    }

    gdft_big_free(mo_pk);
    gdft_big_free(ex_vvov);
    gdft_big_free(ex_vvvv);
    gdft_arena_free(am);
    return st;
}

int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr) {
    return gdft_posthf_cc(w, job, mol, triples ? 1 : 0, e_corr);
}

int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr) {
    GDFT_SPAN_FN("cc");
    if (!w || !job || !mol || !e_corr)
        return -1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    if (job->cc_dlpno != 0 && mol->nspin == 1 && (kind == 0 || kind == 1)) {
        gdft_dlpno_cc_opts opts = { 0 };
        if (job->cc_pno_preset == 1) {
            opts.t_cut_pno = 1e-6;
            opts.t_cut_pairs = 1e-3;
        } else if (job->cc_pno_preset == 2) {
            opts.t_cut_pno = 1e-7;
            opts.t_cut_pairs = 1e-5;
        } else if (job->cc_pno_preset == 3) {
            opts.t_cut_pno = 1e-8;
            opts.t_cut_pairs = 1e-6;
        }
        return gdft_dlpno_cc_run(w, job, mol, kind == 1, &opts, e_corr, NULL);
    }
    const int has_df = (w->dfb != NULL && !w->df.pack);
    if (mol->nspin == 2) {
        if (kind != 0 && kind != 1)
            return -1;
        return has_df ? cc_uhf_df_run(w, job, mol, kind == 1, maxit, tol, e_corr)
                      : cc_uhf_exact_run(w, job, mol, kind == 1, maxit, tol, e_corr);
    }
    if (has_df)
        return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, NULL, NULL, NULL);
    return cc_exact_rhf_run(w, job, mol, kind, maxit, tol, e_corr);
}

/* Forward DLPNO-CC entry point to canonical CC. */
int gdft_cc_dlpno_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    const gdft_dlpno_opts *opts, double *e_corr, gdft_dlpno_stats *stats) {
    (void)opts;
    if (stats) memset(stats, 0, sizeof(*stats));
    return gdft_cc_run(w, job, mol, triples, e_corr);
}
