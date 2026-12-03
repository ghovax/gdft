/* Density-fitted MP2 (RMP2 and UMP2) correlation energy and analytic nuclear gradient in float32. */
#include "../../include/gdft/gdft_fit.h"
#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft/gdft_pg.h"
#include <stdio.h>
#include <stdlib.h>
#include "gdft_arena.h"
#include "hess.h"
#include "priv.h"

static inline int mp2_blas_single(const gdft_blas *bl, int active) {
    const int saved = (active && bl->get_threads) ? bl->get_threads() : 0;
    if (active && bl->set_threads)
        bl->set_threads(1);
    return saved;
}

static inline void mp2_blas_restore(const gdft_blas *bl, int saved) {
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
}
#ifdef _OPENMP
#include <omp.h>

#endif

static const double _MP2_GRAD_TOL = 1e-10;

/* Transform DF store (nfit, n, n) into B_ia (o, nfit, v) for one spin channel, transforming by C_occ first. */
static int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const float *store, const float *C, float *b_ov, int nthreads) {
    if (o <= 0 || v <= 0)
        return 0;
    const gdft_mark amark = gdft_arena_mark();
    float *co = gdft_take((size_t)(n * o) * sizeof(float));
    float *cv = gdft_take((size_t)(n * v) * sizeof(float));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            co[mu * o + i] = C[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o + a];
    }
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark tmark = gdft_arena_mark();
        float *tmp = gdft_take((size_t)(o * n) * sizeof(float));
        float *bv = gdft_take((size_t)(o * v) * sizeof(float));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            const float *bp = store + p * n * n;
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0f, co, o, bp, n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0f, tmp, n, cv, v, 0.0f, bv, v);
            for (int64_t i = 0; i < o; i++)
                memcpy(b_ov + (i * nfit + p) * v, bv + i * v, (size_t)v * sizeof(float));
        }
        gdft_arena_free(tmark);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(amark);
    return 0;
}

int gdft_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_corr) {
    GDFT_SPAN_FN("drv");
    if (!w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0)
            return *e_corr = 0.0, 0;
        float *b_ov = gdft_big_alloc((size_t)(o * nfit * v) * sizeof(float));
        if (!b_ov)
            return -1;
        build_bov(bl, nfit, n, nmo, core, o, v, w->dfb, w->C_f, b_ov, nthreads);
        const int64_t npairs = o * (o + 1) / 2;
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads)
            bl->set_threads(1);
        double ec = 0.0;
#pragma omp parallel num_threads(nthreads) reduction(+ : ec)
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *k_ab = gdft_take((size_t)(v * v) * sizeof(float));
            float *ev = gdft_take((size_t)v * sizeof(float));
            for (int64_t a = 0; a < v; a++)
                ev[a] = (float)w->eps[core + o + a];
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < npairs; idx++) {
                int64_t i = (int64_t)(0.5 * (double)(2 * o + 1 - sqrt((double)(2 * o + 1) * (2 * o + 1) - 8.0 * (double)idx)));
                while (i * (2 * o - i + 1) / 2 > idx)
                    i--;
                while ((i + 1) * (2 * o - i) / 2 <= idx)
                    i++;
                const int64_t j = i + (idx - i * (2 * o - i + 1) / 2);
                const float *bi = b_ov + i * nfit * v, *bj = b_ov + j * nfit * v;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0f, bi, v, bj, v, 0.0f, k_ab, v);
                const float eij = (float)w->eps[core + i] + (float)w->eps[core + j];
                const double sym_wt = i == j ? 1.0 : 2.0;
                double pair_e = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const float eija = eij - ev[a];
                    const float *restrict ka = k_ab + a * v;
                    double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                    for (int64_t b = 0; b < v; b++) {
                        const float kab = ka[b], kba = k_ab[b * v + a];
                        row_e += (double)(kab * (2.0f * kab - kba) / (eija - ev[b]));
                    }
                    pair_e += row_e;
                }
                ec += sym_wt * pair_e;
            }
            gdft_arena_free(tmark);
        }
        if (bl->set_threads && saved > 0)
            bl->set_threads(saved);
        *e_corr = ec;
        gdft_big_free(b_ov);
        return 0;
    }

    /* Unrestricted UMP2: alpha-alpha, beta-beta, and alpha-beta */
    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    float *ba = oa > 0 && va > 0 ? gdft_big_alloc((size_t)(oa * nfit * va) * sizeof(float)) : NULL;
    float *bb = ob > 0 && vb > 0 ? gdft_big_alloc((size_t)(ob * nfit * vb) * sizeof(float)) : NULL;
    if ((oa > 0 && va > 0 && !ba) || (ob > 0 && vb > 0 && !bb))
        return gdft_big_free(ba), gdft_big_free(bb), -1;
    if (ba)
        build_bov(bl, nfit, n, nmo, core, oa, va, w->dfb, w->C_f, ba, nthreads);
    if (bb)
        build_bov(bl, nfit, n, nmo, core, ob, vb, w->dfb, w->C_f + n * nmo, bb, nthreads);

    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
    double ec = 0.0;
    for (int s = 0; s < 2; s++) {
        const int64_t o = s == 0 ? oa : ob, v = s == 0 ? va : vb;
        const float *bs = s == 0 ? ba : bb;
        const double *es = w->eps + s * n;
        if (!bs || o < 2)
            continue;
        const int64_t npairs = o * (o - 1) / 2;
        double ss_e = 0.0;
        const int sv_ss = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads) reduction(+ : ss_e)
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *k_ab = gdft_take((size_t)(v * v) * sizeof(float));
            float *ev = gdft_take((size_t)v * sizeof(float));
            for (int64_t a = 0; a < v; a++)
                ev[a] = (float)es[core + o + a];
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < npairs; idx++) {
                int64_t i = (int64_t)(0.5 * (double)(2 * o - 1 - sqrt((double)(2 * o - 1) * (2 * o - 1) - 8.0 * (double)idx)));
                while (i * (2 * o - i - 1) / 2 > idx)
                    i--;
                while ((i + 1) * (2 * o - i - 2) / 2 <= idx)
                    i++;
                const int64_t j = i + 1 + (idx - i * (2 * o - i - 1) / 2);
                const float *bi = bs + i * nfit * v, *bj = bs + j * nfit * v;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0f, bi, v, bj, v, 0.0f, k_ab, v);
                const float eij = (float)es[core + i] + (float)es[core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const float eija = eij - ev[a];
                    const float *restrict ka = k_ab + a * v;
                    double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                    for (int64_t b = a + 1; b < v; b++) {
                        const float diff = ka[b] - k_ab[b * v + a];
                        row_e += (double)(diff * diff / (eija - ev[b]));
                    }
                    pair_e += row_e;
                }
                ss_e += pair_e;
            }
            gdft_arena_free(tmark);
        }
        mp2_blas_restore(bl, sv_ss);
        ec += ss_e;
    }
    if (ba && bb) {
        const int64_t npairs = oa * ob;
        double ab_e = 0.0;
        const int sv_ab = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads) reduction(+ : ab_e)
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *k_ab = gdft_take((size_t)(va * vb) * sizeof(float));
            float *evb = gdft_take((size_t)vb * sizeof(float));
            for (int64_t b = 0; b < vb; b++)
                evb[b] = (float)w->eps[n + core + ob + b];
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < npairs; idx++) {
                const int64_t i = idx / ob, j = idx % ob;
                const float *bi = ba + i * nfit * va, *bj = bb + j * nfit * vb;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, bj, vb, 0.0f, k_ab, vb);
                const float eij = (float)w->eps[core + i] + (float)w->eps[n + core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < va; a++) {
                    const float eija = eij - (float)w->eps[core + oa + a];
                    const float *restrict ka = k_ab + a * vb;
                    double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                    for (int64_t b = 0; b < vb; b++)
                        row_e += (double)(ka[b] * ka[b] / (eija - evb[b]));
                    pair_e += row_e;
                }
                ab_e += pair_e;
            }
            gdft_arena_free(tmark);
        }
        mp2_blas_restore(bl, sv_ab);
        ec += ab_e;
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    *e_corr = ec;
    gdft_big_free(ba), gdft_big_free(bb);
    return 0;
}

/* Compute Fock response potential V[P] = J(P_tot) - cx_s * K(P_s) + V_xc(P) for one or two spin channels. */
static int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const float *const *p_ao, const float *xc_map, float *const *v_out) {
    if (!p_ao || !p_ao[0] || !v_out || !v_out[0] || (m->nspin == 2 && (!p_ao[1] || !v_out[1])))
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const float hyb = (float)job->func->hyb_x;
    const float kx = ns == 1 ? 0.5f * hyb : hyb;

    double *p_tot = malloc((size_t)nn * sizeof(double));
    double *coul = malloc((size_t)nn * sizeof(double));
    if (!p_tot || !coul)
        return free(p_tot), free(coul), -1;
    for (int64_t e = 0; e < nn; e++)
        p_tot[e] = (double)p_ao[0][e] + (ns == 2 ? (double)p_ao[1][e] : 0.0);
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, p_tot, 1, NULL, coul, nthreads);
    for (int s = 0; s < ns; s++)
        for (int64_t e = 0; e < nn; e++)
            v_out[s][e] = (float)coul[e];
    free(p_tot), free(coul);

    if (hyb != 0.0f) {
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        for (int s = 0; s < ns; s++) {
            float *k_mat = calloc((size_t)nn, sizeof(float));
            if (!k_mat)
                return -1;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *tmp = gdft_take((size_t)nn * sizeof(float));
                float *loc = gdft_take_zeros((size_t)nn * sizeof(float));
#pragma omp for schedule(static) nowait
                for (int64_t p = 0; p < nfit; p++) {
                    const float *bp = w->dfb + p * nn;
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, bp, n, p_ao[s], n, 0.0f, tmp, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, tmp, n, bp, n, 1.0f, loc, n);
                }
#pragma omp critical
                {
                    for (int64_t e = 0; e < nn; e++)
                        k_mat[e] += loc[e];
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            for (int64_t e = 0; e < nn; e++)
                v_out[s][e] -= kx * k_mat[e];
            free(k_mat);
        }
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        float *p_all = malloc((size_t)(ns * nn) * sizeof(float));
        float *f_in = malloc((size_t)(ns * 5 * np) * sizeof(float));
        float *f_out = malloc((size_t)(ns * 5 * np) * sizeof(float));
        float *vxc = malloc((size_t)(ns * nn) * sizeof(float));
        if (!p_all || !f_in || !f_out || !vxc)
            return free(p_all), free(f_in), free(f_out), free(vxc), -1;
        for (int s = 0; s < ns; s++)
            memcpy(p_all + s * nn, p_ao[s], (size_t)nn * sizeof(float));
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, p_all, nthreads, f_in);
        if (!status) {
            if (ns == 1) {
                const float *from[4];
                float *to[4];
                for (int64_t a = 0; a < nc; a++)
                    from[a] = f_in + a * np, to[a] = f_out + a * np;
                gdft_xc_map(nc, np, xc_map, np, from, to);
                memset(f_out + nc * np, 0, (size_t)((5 - nc) * np) * sizeof(float));
            } else {
                const float *from[8];
                float *to[8];
                for (int s = 0; s < 2; s++)
                    for (int64_t a = 0; a < nc; a++)
                        from[s * nc + a] = f_in + (s * 5 + a) * np, to[s * nc + a] = f_out + (s * 5 + a) * np;
                gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                for (int s = 0; s < 2; s++)
                    memset(f_out + (s * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(float));
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int s = 0; s < ns; s++)
                for (int64_t e = 0; e < nn; e++)
                    v_out[s][e] += vxc[s * nn + e];
        free(p_all), free(f_in), free(f_out), free(vxc);
        if (status)
            return -1;
    }
    return 0;
}

/* Batched Fock response potential V[P_x] = J(P_tot_x) - cx_s * K(P_x,s) + V_xc(P_x) for nx matrices.
 * p_all_xs and v_out_xs have shape (nx, ns, nn). */
static int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nx, const float *p_all_xs, const float *xc_map, float *v_out_xs) {
    if (nx <= 0)
        return 0;
    if (!p_all_xs || !v_out_xs)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const float hyb = (float)job->func->hyb_x;
    const float kx = ns == 1 ? 0.5f * hyb : hyb;

    double *p_tot = malloc((size_t)(nx * nn) * sizeof(double));
    double *coul = malloc((size_t)(nx * nn) * sizeof(double));
    if (!p_tot || !coul)
        return free(p_tot), free(coul), -1;
    for (int64_t x = 0; x < nx; x++) {
        const float *p0 = p_all_xs + (x * ns) * nn;
        const float *p1 = ns == 2 ? p_all_xs + (x * ns + 1) * nn : NULL;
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
            float *dst = v_out_xs + (x * ns + s) * nn;
            const double *src = coul + x * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (float)src[e];
        }
    free(p_tot), free(coul);

    if (hyb != 0.0f) {
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *tmp = gdft_take((size_t)nn * sizeof(float));
            float *loc = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(dynamic)
            for (int64_t xs = 0; xs < nx * ns; xs++) {
                const float *px = p_all_xs + xs * nn;
                float *vx = v_out_xs + xs * nn;
                memset(loc, 0, (size_t)nn * sizeof(float));
                for (int64_t p = 0; p < nfit; p++) {
                    const float *bp = w->dfb + p * nn;
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, bp, n, px, n, 0.0f, tmp, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, tmp, n, bp, n, 1.0f, loc, n);
                }
#pragma omp simd
                for (int64_t e = 0; e < nn; e++)
                    vx[e] -= kx * loc[e];
            }
            gdft_arena_free(tmark);
        }
        if (bl->set_threads && saved > 0)
            bl->set_threads(saved);
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        const int64_t nmat = nx * ns;
        float *f_in = malloc((size_t)(nmat * 5 * np) * sizeof(float));
        float *f_out = malloc((size_t)(nmat * 5 * np) * sizeof(float));
        float *vxc = malloc((size_t)(nmat * nn) * sizeof(float));
        if (!f_in || !f_out || !vxc)
            return free(f_in), free(f_out), free(vxc), -1;
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, p_all_xs, nthreads, f_in);
        if (!status) {
            for (int64_t x = 0; x < nx; x++) {
                if (ns == 1) {
                    const float *from[4];
                    float *to[4];
                    for (int64_t a = 0; a < nc; a++)
                        from[a] = f_in + (x * 5 + a) * np, to[a] = f_out + (x * 5 + a) * np;
                    gdft_xc_map(nc, np, xc_map, np, from, to);
                    memset(f_out + (x * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(float));
                } else {
                    const float *from[8];
                    float *to[8];
                    for (int t = 0; t < 2; t++)
                        for (int64_t a = 0; a < nc; a++)
                            from[t * nc + a] = f_in + ((x * 2 + t) * 5 + a) * np,
                            to[t * nc + a] = f_out + ((x * 2 + t) * 5 + a) * np;
                    gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                    for (int t = 0; t < 2; t++)
                        memset(f_out + ((x * 2 + t) * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(float));
                }
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int64_t e = 0; e < nmat * nn; e++)
                v_out_xs[e] += vxc[e];
        free(f_in), free(f_out), free(vxc);
        if (status)
            return -1;
    }
    return 0;
}

/* Transform M_fit (nfit, nfit) -> scale * R M_fit R^T (naux, naux) into metric (double). */
static int mp2_metric_to_aux(const gdft_blas *bl, const gdft_metfac *mf, const float *m_fit, double scale,
    double *metric, int nthreads) {
    const int64_t naux = mf->naux, nfit = mf->nfit;
    float *tmp = malloc((size_t)(naux * naux + 1) * sizeof(float));
    float *tmp2 = calloc((size_t)(naux * naux + 1), sizeof(float));
    if (!tmp || !tmp2)
        return free(tmp), free(tmp2), -1;
    if (mf->low) {
        double *dt = malloc((size_t)(naux * naux) * sizeof(double));
        double *dt2 = malloc((size_t)(naux * naux) * sizeof(double));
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
        free(dt), free(dt2);
    } else {
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nfit, nfit, 1.0f, mf->rm12, nfit, m_fit, nfit, 0.0f, tmp, nfit);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, tmp, nfit, mf->rm12, nfit, 0.0f, tmp2, naux);
        for (int64_t p = 0; p < naux; p++)
            for (int64_t q = 0; q < naux; q++)
                metric[p * naux + q] += scale * 0.5 * (double)(tmp2[p * naux + q] + tmp2[q * naux + p]);
    }
    free(tmp), free(tmp2);
    return 0;
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for restricted MP2. */
static int mp2_pdm_rmp2(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const float *b_ov, float *p_oo, float *p_vv, float *gamma, int nthreads) {
    const int64_t vv2 = vv * vv;
    float *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    float *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    if (!t_buf || !tt_buf)
        return gdft_big_free(t_buf), gdft_big_free(tt_buf), -1;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    for (int64_t j = 0; j < oo; j++) {
        const float *bj = b_ov + j * nfit * vv;
        const float ej = (float)eps[core + j];
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *pv_loc = gdft_take_zeros((size_t)vv2 * sizeof(float));
            float *ev = gdft_take((size_t)vv * sizeof(float));
            for (int64_t a = 0; a < vv; a++)
                ev[a] = (float)eps[core + oo + a];
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < oo; i++) {
                const float *bi = b_ov + i * nfit * vv;
                float *ti = t_buf + i * vv2, *tti = tt_buf + i * vv2;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0f, bi, vv, bj, vv, 0.0f, ti, vv);
                const float eij = (float)eps[core + i] + ej;
                for (int64_t a = 0; a < vv; a++) {
                    const float eija = eij - ev[a];
                    float *restrict tar = ti + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tar[b] /= (eija - ev[b]);
                }
                for (int64_t a = 0; a < vv; a++) {
                    const float *restrict tar = ti + a * vv;
                    float *restrict ttr = tti + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        ttr[b] = 2.0f * tar[b] - ti[b * vv + a];
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0f, tti, vv, ti, vv, 1.0f, pv_loc, vv);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0f, bj, vv, tti, vv, 1.0f,
                    gamma + i * nfit * vv, vv);
            }
#pragma omp critical
            {
                for (int64_t e = 0; e < vv2; e++)
                    p_vv[e] += pv_loc[e];
            }
            gdft_arena_free(tmark);
        }
        if (bl->set_threads)
            bl->set_threads(saved > 0 ? saved : nthreads);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0f, tt_buf, vv2, t_buf, vv2, 1.0f, p_oo, oo);
    }
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    return 0;
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for unrestricted MP2. */
static int mp2_pdm_ump2(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o, const int64_t *v,
    const double *eps, const float *const *b_ov, float *const *p_oo, float *const *p_vv, float *const *gamma,
    int nthreads) {
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    for (int s = 0; s < 2; s++) {
        const int64_t os = o[s], vs = v[s], vs2 = vs * vs;
        if (os < 2 || vs <= 0)
            continue;
        float *t_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(float));
        if (!t_buf)
            return -1;
        const double *es = eps + s * n;
        for (int64_t j = 0; j < os; j++) {
            const float *bj = b_ov[s] + j * nfit * vs;
            const float ej = (float)es[core + j];
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *pv_loc = gdft_take_zeros((size_t)vs2 * sizeof(float));
                float *k_loc = gdft_take((size_t)vs2 * sizeof(float));
                float *ev = gdft_take((size_t)vs * sizeof(float));
                for (int64_t a = 0; a < vs; a++)
                    ev[a] = (float)es[core + os + a];
#pragma omp for schedule(dynamic, 1)
                for (int64_t i = 0; i < os; i++) {
                    float *ti = t_buf + i * vs2;
                    if (i == j) {
                        memset(ti, 0, (size_t)vs2 * sizeof(float));
                        continue;
                    }
                    const float *bi = b_ov[s] + i * nfit * vs;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0f, bi, vs, bj, vs, 0.0f, k_loc, vs);
                    const float eij = (float)es[core + i] + ej;
                    for (int64_t a = 0; a < vs; a++) {
                        const float eija = eij - ev[a];
                        const float *restrict ka = k_loc + a * vs;
                        float *restrict tar = ti + a * vs;
#pragma omp simd
                        for (int64_t b = 0; b < vs; b++)
                            tar[b] = (ka[b] - k_loc[b * vs + a]) / (eija - ev[b]);
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, vs, vs, vs, 0.5f, ti, vs, ti, vs, 1.0f, pv_loc, vs);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vs, vs, 0.5f, bj, vs, ti, vs, 1.0f,
                        gamma[s] + i * nfit * vs, vs);
                }
#pragma omp critical
                {
                    for (int64_t e = 0; e < vs2; e++)
                        p_vv[s][e] += pv_loc[e];
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -0.5f, t_buf, vs2, t_buf, vs2, 1.0f, p_oo[s], os);
        }
        gdft_big_free(t_buf);
    }
    if (o[0] > 0 && o[1] > 0 && v[0] > 0 && v[1] > 0) {
        const int64_t oa = o[0], ob = o[1], va = v[0], vb = v[1], vab = va * vb;
        float *t_buf = gdft_big_alloc((size_t)((oa > ob ? oa : ob) * vab) * sizeof(float));
        if (!t_buf)
            return -1;
        for (int64_t j = 0; j < ob; j++) {
            const float *bj = b_ov[1] + j * nfit * vb;
            const float ej = (float)eps[n + core + j];
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *pva_loc = gdft_take_zeros((size_t)(va * va) * sizeof(float));
                float *pvb_loc = gdft_take_zeros((size_t)(vb * vb) * sizeof(float));
                float *evb = gdft_take((size_t)vb * sizeof(float));
                for (int64_t b = 0; b < vb; b++)
                    evb[b] = (float)eps[n + core + ob + b];
#pragma omp for schedule(dynamic, 1)
                for (int64_t i = 0; i < oa; i++) {
                    const float *bi = b_ov[0] + i * nfit * va;
                    float *ti = t_buf + i * vab;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, bj, vb, 0.0f, ti, vb);
                    const float eij = (float)eps[core + i] + ej;
                    for (int64_t a = 0; a < va; a++) {
                        const float eija = eij - (float)eps[core + oa + a];
                        float *restrict tar = ti + a * vb;
#pragma omp simd
                        for (int64_t b = 0; b < vb; b++)
                            tar[b] /= (eija - evb[b]);
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0f, ti, vb, ti, vb, 1.0f, pva_loc, va);
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, va, 1.0f, ti, vb, ti, vb, 1.0f, pvb_loc, vb);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5f, bj, vb, ti, vb, 1.0f,
                        gamma[0] + i * nfit * va, va);
                }
#pragma omp critical
                {
                    for (int64_t e = 0; e < va * va; e++)
                        p_vv[0][e] += pva_loc[e];
                    for (int64_t e = 0; e < vb * vb; e++)
                        p_vv[1][e] += pvb_loc[e];
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0f, t_buf, vab, t_buf, vab, 1.0f, p_oo[0], oa);
        }
        for (int64_t i = 0; i < oa; i++) {
            const float *bi = b_ov[0] + i * nfit * va;
            const float ei = (float)eps[core + i];
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *eva = gdft_take((size_t)va * sizeof(float));
                for (int64_t a = 0; a < va; a++)
                    eva[a] = (float)eps[core + oa + a];
#pragma omp for schedule(dynamic, 1)
                for (int64_t j = 0; j < ob; j++) {
                    const float *bj = b_ov[1] + j * nfit * vb;
                    float *tj = t_buf + j * vab;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, va, nfit, 1.0f, bj, vb, bi, va, 0.0f, tj, va);
                    const float eij = ei + (float)eps[n + core + j];
                    for (int64_t b = 0; b < vb; b++) {
                        const float eijb = eij - (float)eps[n + core + ob + b];
                        float *restrict tbr = tj + b * va;
#pragma omp simd
                        for (int64_t a = 0; a < va; a++)
                            tbr[a] /= (eijb - eva[a]);
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vb, va, 0.5f, bi, va, tj, va, 1.0f,
                        gamma[1] + j * nfit * vb, vb);
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0f, t_buf, vab, t_buf, vab, 1.0f, p_oo[1], ob);
        }
        gdft_big_free(t_buf);
    }
    return 0;
}

/* Compute Y_pi, Y_pa, orbital Lagrangian L_ov, core-active multipliers, and unrelaxed AO density P_unrel. */
static int mp2_lagrangian(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, float *const *p_oo, float *const *p_vv,
    float *const *gamma, float **y_pi, float **y_pa, float *l_ov, float *const *p_oo_full,
    float *const *p_unrel) {
    enum { K_BLK = 64 };
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int nthreads = job->nthreads;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    int status = 0;

    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const float *Cs = w->C_f + s * n * nmo;
        y_pi[s] = calloc((size_t)(nmo * os), sizeof(float));
        y_pa[s] = calloc((size_t)(nmo * vs), sizeof(float));
        float *co = malloc((size_t)(n * os) * sizeof(float));
        float *cv = malloc((size_t)(n * vs) * sizeof(float));
        float *x_occ = calloc((size_t)(n * os), sizeof(float));
        float *x_vrt = calloc((size_t)(n * vs), sizeof(float));
        float *bk_occ = malloc((size_t)(K_BLK * n * os) * sizeof(float));
        float *g_blk = malloc((size_t)(K_BLK * os * vs) * sizeof(float));
        if (!y_pi[s] || !y_pa[s] || !co || !cv || !x_occ || !x_vrt || !bk_occ || !g_blk)
            status = -1;
        if (!status) {
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            for (int64_t k0 = 0; k0 < nfit; k0 += K_BLK) {
                const int64_t kb = nfit - k0 < K_BLK ? nfit - k0 : K_BLK;
                if (bl->set_threads)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    float *gv = gdft_take((size_t)(os * vs) * sizeof(float));
                    float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                    float *xo_loc = gdft_take_zeros((size_t)(n * os) * sizeof(float));
#pragma omp for schedule(static)
                    for (int64_t kk = 0; kk < kb; kk++) {
                        const int64_t p = k0 + kk;
                        const float *bp = w->dfb + p * nn;
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, bp, n, co, os, 0.0f,
                            bk_occ + kk * n * os, os);
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv, vs, cv, vs, 0.0f, gn, n);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0f, bp, n, gn, n, 1.0f, xo_loc, os);
                        memcpy(g_blk + kk * os * vs, gv, (size_t)(os * vs) * sizeof(float));
                    }
#pragma omp critical
                    {
                        for (int64_t e = 0; e < n * os; e++)
                            x_occ[e] += xo_loc[e];
                    }
                    gdft_arena_free(tmark);
                }
                if (bl->set_threads)
                    bl->set_threads(saved > 0 ? saved : nthreads);
                for (int64_t kk = 0; kk < kb; kk++)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, bk_occ + kk * n * os, os,
                        g_blk + kk * os * vs, vs, 1.0f, x_vrt, vs);
            }
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0f, Cs, nmo, x_occ, os, 0.0f, y_pi[s], os);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0f, Cs, nmo, x_vrt, vs, 0.0f, y_pa[s], vs);
            for (int64_t m_idx = 0; m_idx < core; m_idx++) {
                const float em = (float)w->eps[s * n + m_idx];
                for (int64_t a = 0; a < vs; a++)
                    l_ov[off[s] + m_idx * vs + a] = -y_pa[s][m_idx * vs + a];
                for (int64_t i = 0; i < os; i++) {
                    const float pmi = y_pi[s][m_idx * os + i] / (2.0f * ((float)w->eps[s * n + core + i] - em));
                    p_oo_full[s][m_idx * Os + core + i] = pmi;
                    p_oo_full[s][(core + i) * Os + m_idx] = pmi;
                }
            }
            for (int64_t i = 0; i < os; i++) {
                for (int64_t j = 0; j < os; j++)
                    p_oo_full[s][(core + i) * Os + core + j] = p_oo[s][i * os + j];
                for (int64_t a = 0; a < vs; a++)
                    l_ov[off[s] + (core + i) * vs + a] = y_pi[s][(Os + a) * os + i] - y_pa[s][(core + i) * vs + a];
            }
            float *c_full_o = malloc((size_t)(n * Os) * sizeof(float));
            float *tmp_no = malloc((size_t)(n * Os) * sizeof(float));
            float *tmp_nv = malloc((size_t)(n * vs) * sizeof(float));
            if (!c_full_o || !tmp_no || !tmp_nv)
                status = -1;
            else {
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(c_full_o + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, c_full_o, Os, p_oo_full[s], Os, 0.0f, tmp_no, Os);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp_no, Os, c_full_o, Os, 0.0f, p_unrel[s], n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, p_vv[s], vs, 0.0f, tmp_nv, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp_nv, vs, cv, vs, 1.0f, p_unrel[s], n);
            }
            free(c_full_o), free(tmp_no), free(tmp_nv);
        }
        free(co), free(cv), free(x_occ), free(x_vrt), free(bk_occ), free(g_blk);
    }
    return status;
}

/* Build XC response kernel map and ground-state potential fields for double-hybrid DFT. */
static int mp2_xc_setup(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    float **xc_map_out, float **xc_ground_out) {
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level ? 4 : 1;
    float *rho = malloc((size_t)(8 * np) * sizeof(float));
    float *xc_map = malloc((size_t)(ns * nc * ns * nc * np + 1) * sizeof(float));
    float *xc_ground = calloc((size_t)(ns * 5 * np + 1), sizeof(float));
    td_kern k = { 0 };
    int status = !rho || !xc_map || !xc_ground || td_xc_ground(w, job, m, grid, rho, rho + 2 * np, &k);
    if (!status) {
        status = td_kern_map(&k, rho + 2 * np, np, nc, ns, 1.0f, job->nthreads, xc_map);
        const float *grd = rho + 2 * np;
        if (ns == 1) {
            for (int64_t p_i = 0; p_i < np; p_i++)
                xc_ground[p_i] = k.v0[p_i];
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++)
                    xc_ground[(1 + x) * np + p_i] = (2.0f * k.h0[p_i] + k.h0[np + p_i]) * grd[x * np + p_i];
        } else {
            for (int64_t p_i = 0; p_i < np; p_i++) {
                xc_ground[p_i] = k.v0[p_i];
                xc_ground[5 * np + p_i] = k.v0[np + p_i];
            }
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++) {
                    xc_ground[(1 + x) * np + p_i] = 2.0f * k.h0[p_i] * grd[x * np + p_i] + k.h0[np + p_i] * grd[(3 + x) * np + p_i];
                    xc_ground[(6 + x) * np + p_i] = 2.0f * k.h0[2 * np + p_i] * grd[(3 + x) * np + p_i] + k.h0[np + p_i] * grd[x * np + p_i];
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
static int mp2_weighted_dens(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, float *const *p_oo_full, float *const *p_vv,
    float *const *y_pi, float *const *y_pa, const float *z_sol, float *const *v_tot, float *w_mp2) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const float occ_s = ns == 1 ? 2.0f : 1.0f;
    int status = 0;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t Os = O[s], os = o[s], vs = v[s];
        const float *Cs = w->C_f + s * n * nmo;
        const double *es = w->eps + s * n;
        float *co = malloc((size_t)(n * Os) * sizeof(float)), *cv = malloc((size_t)(n * vs + 1) * sizeof(float));
        float *goo = calloc((size_t)(Os * Os), sizeof(float));
        float *woo = calloc((size_t)(Os * Os), sizeof(float)), *wvv = calloc((size_t)(vs * vs + 1), sizeof(float));
        float *wov = calloc((size_t)(Os * vs + 1), sizeof(float)), *ov_ao = malloc((size_t)nn * sizeof(float));
        float *tmp = malloc((size_t)(n * nmo) * sizeof(float));
        if (!co || !cv || !goo || !woo || !wvv || !wov || !ov_ao || !tmp)
            status = -1;
        if (!status) {
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
            }
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_tot[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, co, Os, 0.0f, goo, Os);
            for (int64_t i = 0; i < Os; i++)
                for (int64_t j = 0; j < Os; j++) {
                    float yij = 0.0f;
                    if (y_pi[s]) {
                        if (j >= core)
                            yij += y_pi[s][i * os + (j - core)];
                        if (i >= core)
                            yij += y_pi[s][j * os + (i - core)];
                    }
                    woo[i * Os + j] = 0.25f * yij + 0.5f * occ_s * (goo[i * Os + j] + goo[j * Os + i])
                        + 0.5f * (float)(es[i] + es[j]) * p_oo_full[s][i * Os + j];
                }
            for (int64_t a = 0; a < vs; a++)
                for (int64_t b = 0; b < vs; b++) {
                    const float yab = y_pa[s] ? (y_pa[s][(Os + a) * vs + b] + y_pa[s][(Os + b) * vs + a]) : 0.0f;
                    const float pv = p_vv[s] ? p_vv[s][a * vs + b] : 0.0f;
                    wvv[a * vs + b] = 0.25f * yab + 0.5f * (float)(es[Os + a] + es[Os + b]) * pv;
                }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const float yia = y_pa[s] ? y_pa[s][i * vs + a] : 0.0f;
                    wov[i * vs + a] = 0.5f * yia + (float)es[i] * z_sol[off[s] + i * vs + a];
                }
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, co, Os, woo, Os, 0.0f, tmp, Os);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, co, Os, 1.0f, w_mp2, n);
            if (vs > 0) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, wvv, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, w_mp2, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, wov, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        w_mp2[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
        }
        free(co), free(cv), free(goo), free(woo), free(wvv), free(wov), free(ov_ao), free(tmp);
    }
    return status;
}

/* Two-electron DF gradient of MP2 2-PDM + cross Coulomb + cross HF exchange. */
static int mp2_grad_2e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ns, int64_t core,
    const int64_t *O, const int64_t *o, const int64_t *v, float *const *gamma, const float *m_fit,
    float *const *p_tot, const float *p_tot_sum, float *part) {
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const gdft_dfit *d = &w->df;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = d->nfit, naux = d->mf.naux;
    const int64_t norb = m->nbas, nax = d->nsh - norb;
    const int saved = bl->get_threads ? bl->get_threads() : 0;

    float *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
    float *wts = naux == nfit ? wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
    float *schw = malloc((size_t)(norb * norb) * sizeof(float));
    float *orb = calloc((size_t)(3 * norb), sizeof(float)), *aux = calloc((size_t)(3 * nax), sizeof(float));
    float *coeff_zero = calloc((size_t)naux, sizeof(float));
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int bad = !wts_fit || !wts || !schw || !orb || !aux || !coeff_zero || !metric || !deriv || !rows;

    if (!bad) {
        memset(wts_fit, 0, (size_t)(nfit * nn) * sizeof(float));
        for (int s = 0; s < ns && !bad; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const float *Cs = w->C_f + s * n * nmo;
            float *co = malloc((size_t)(n * os) * sizeof(float)), *cv = malloc((size_t)(n * vs) * sizeof(float));
            if (!co || !cv) {
                free(co), free(cv);
                bad = 1;
                break;
            }
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *gv = gdft_take((size_t)(os * vs) * sizeof(float));
                float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                float *ao = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv, vs, cv, vs, 0.0f, gn, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                    float *dst = wts_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            free(co), free(cv);
        }
        const float hyb = (float)job->func->hyb_x;
        if (!bad && hyb != 0.0f) {
            float *m_x = calloc((size_t)(nfit * nfit), sizeof(float));
            if (!m_x)
                bad = 1;
            for (int s = 0; s < ns && !bad; s++) {
                const int64_t Os = O[s];
                if (Os <= 0)
                    continue;
                const float *Cs = w->C_f + s * n * nmo;
                float *co = malloc((size_t)(n * Os) * sizeof(float));
                float *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                float *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                if (!co || !xk || !yk) {
                    free(co), gdft_big_free(xk), gdft_big_free(yk);
                    bad = 1;
                    break;
                }
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                if (bl->set_threads)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    float *ao = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nfit; p++) {
                        float *xp = xk + p * n * Os, *yp = yk + p * n * Os;
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp, Os, 0.0f, yp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp, Os, co, Os, 0.0f, ao, n);
                        float *dst = wts_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= hyb * (ao[a * n + b] + ao[b * n + a]);
                    }
                    gdft_arena_free(tmark);
                }
                if (bl->set_threads)
                    bl->set_threads(saved > 0 ? saved : nthreads);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0f, xk, n * Os, yk, n * Os, 1.0f, m_x, nfit);
                free(co), gdft_big_free(xk), gdft_big_free(yk);
            }
            if (!bad)
                bad |= mp2_metric_to_aux(bl, &d->mf, m_x, -2.0 * (double)hyb, metric, nthreads) != 0;
            free(m_x);
        }
        if (!bad) {
            if (d->mf.low)
                gdft_metfac_rx(bl, &d->mf, nn, wts_fit, nthreads);
            else
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, wts_fit, nn, 0.0f, wts, nn);
            bad |= mp2_metric_to_aux(bl, &d->mf, m_fit, 4.0, metric, nthreads) != 0;
        }
        if (!bad) {
            double *dens_in = malloc((size_t)(2 * nn) * sizeof(double));
            double *c_out = malloc((size_t)(2 * naux) * sizeof(double));
            if (!dens_in || !c_out)
                bad = 1;
            else {
                for (int64_t e = 0; e < nn; e++)
                    dens_in[e] = (double)p_tot_sum[e], dens_in[nn + e] = w->D[e];
                gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dens_in, 2, c_out, NULL, nthreads);
                const double *cmp2 = c_out, *cscf = c_out + naux;
#pragma omp parallel num_threads(nthreads)
                {
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < naux; p++) {
                        const float cm = (float)cmp2[p], cs = (float)cscf[p];
                        float *restrict wp = wts + p * nn;
                        for (int64_t e = 0; e < nn; e++)
                            wp[e] += cm * w->D_f[e] + cs * p_tot_sum[e];
                    }
                }
                for (int64_t p = 0; p < naux; p++)
                    for (int64_t q = 0; q < naux; q++)
                        metric[p * naux + q] += cmp2[p] * cscf[q] + cscf[p] * cmp2[q];
            }
            free(dens_in), free(c_out);
        }
        if (!bad) {
            for (int64_t e = 0; e < norb * norb; e++)
                schw[e] = (float)w->schwarz[e];
            const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
            void *opt = NULL;
            ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, coeff_zero, p_tot_sum, n,
                schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            ci->opt_del(&opt);
            gdft_int_mat(ci->iperi2c, 0, w2, deriv, d->offs, aux_sh, aux_sh, 0, 3, naux, naux, (int *)m->atm, m->natm,
                d->bas, d->nsh, d->env, nthreads);
            gdft_metric_grad(deriv, metric, naux, rows, nthreads);
            for (int64_t s = 0; s < d->nsh; s++) {
                const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        part[3 * a + k] -= 2.0f * orb[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux[3 * (s - norb) + k];
                    for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                        tot += rows[3 * p + k];
                    part[3 * a + k] += (float)tot;
                }
            }
        }
    }
    gdft_big_free(wts_fit);
    if (wts != wts_fit)
        gdft_big_free(wts);
    free(schw), free(orb), free(aux), free(coeff_zero), free(metric), free(deriv), free(rows);
    return bad ? -1 : 0;
}

/* Double-hybrid XC grid derivative: tr(P_tot * V_xc^x[D_SCF]). */
static int mp2_grad_xc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    float *const *p_tot, const float *xc_map, const float *xc_ground, float *part) {
    const gdft_blas *bl = job->bl;
    if (!job->func->is_dft || !grid || !xc_map || !xc_ground)
        return !job->func->is_dft || !grid ? 0 : -1;
    const int64_t n = w->n, nn = n * n, np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int64_t nc = job->func->level > 0 ? 4 : 1;
    const int nthreads = job->nthreads;
    float *p_all = malloc((size_t)(ns * nn) * sizeof(float));
    float *f_in = malloc((size_t)(ns * 5 * np) * sizeof(float));
    float *f_out = calloc((size_t)(ns * 5 * np), sizeof(float));
    float *rows = calloc((size_t)(3 * n), sizeof(float));
    float *dens2 = malloc((size_t)(2 * nn) * sizeof(float));
    float *fld2 = malloc((size_t)(10 * np) * sizeof(float));
    int status = !p_all || !f_in || !f_out || !rows || !dens2 || !fld2;
    if (!status) {
        for (int s = 0; s < ns; s++)
            memcpy(p_all + s * nn, p_tot[s], (size_t)nn * sizeof(float));
        status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, p_all, nthreads, f_in);
    }
    if (!status) {
        if (ns == 1) {
            const float *from[4];
            float *to[4];
            for (int64_t a = 0; a < nc; a++)
                from[a] = f_in + a * np, to[a] = f_out + a * np;
            gdft_xc_map(nc, np, xc_map, np, from, to);
            for (int64_t e = 0; e < 5 * np; e++)
                f_out[e] *= 0.5f;
            memcpy(dens2, p_tot[0], (size_t)nn * sizeof(float));
            memcpy(dens2 + nn, w->D_f, (size_t)nn * sizeof(float));
            memcpy(fld2, xc_ground, (size_t)(5 * np) * sizeof(float));
            memcpy(fld2 + 5 * np, f_out, (size_t)(5 * np) * sizeof(float));
            status = gdft_xc_gfld(&m->xc_basis, &grid->xc_grid, bl, 2, job->func->level, dens2, fld2, nthreads, rows);
            for (int64_t mu = 0; mu < n && !status; mu++) {
                const int64_t a = m->sh_atm[m->ao_sh[mu]];
                for (int k = 0; k < 3; k++)
                    part[3 * a + k] -= 2.0f * rows[3 * mu + k];
            }
        } else {
            const float *from[8];
            float *to[8];
            for (int s = 0; s < 2; s++)
                for (int64_t a = 0; a < nc; a++)
                    from[s * nc + a] = f_in + (s * 5 + a) * np, to[s * nc + a] = f_out + (s * 5 + a) * np;
            gdft_xc_map(2 * nc, np, xc_map, np, from, to);
            for (int s = 0; s < 2 && !status; s++) {
                memset(rows, 0, (size_t)(3 * n) * sizeof(float));
                memcpy(dens2, p_tot[s], (size_t)nn * sizeof(float));
                memcpy(dens2 + nn, w->Ds_f + s * nn, (size_t)nn * sizeof(float));
                memcpy(fld2, xc_ground + s * 5 * np, (size_t)(5 * np) * sizeof(float));
                memcpy(fld2 + 5 * np, f_out + s * 5 * np, (size_t)(5 * np) * sizeof(float));
                status = gdft_xc_gfld(&m->xc_basis, &grid->xc_grid, bl, 2, job->func->level, dens2, fld2, nthreads, rows);
                for (int64_t mu = 0; mu < n && !status; mu++) {
                    const int64_t a = m->sh_atm[m->ao_sh[mu]];
                    for (int k = 0; k < 3; k++)
                        part[3 * a + k] -= 2.0f * rows[3 * mu + k];
                }
            }
        }
    }
    free(p_all), free(f_in), free(f_out), free(rows), free(dens2), free(fld2);
    return status;
}

int gdft_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double wt, double *grad) {
    GDFT_SPAN_FN("drv");
    if (!w->dfb || w->df.pack || wt == 0.0)
        return w->dfb && !w->df.pack ? 0 : -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;

    int64_t O[2] = { 0, 0 }, o[2] = { 0, 0 }, v[2] = { 0, 0 }, off[3] = { 0, 0, 0 };
    for (int s = 0; s < ns; s++) {
        O[s] = m->nel[s], o[s] = O[s] - core, v[s] = nmo - O[s];
        off[s + 1] = off[s] + O[s] * v[s];
    }
    if ((ns == 1 && (o[0] <= 0 || v[0] <= 0)) || (ns == 2 && (o[0] <= 0 || v[0] <= 0) && (o[1] <= 0 || v[1] <= 0)))
        return 0;
    const int64_t dim = off[ns];

    float *b_ov[2] = { NULL, NULL }, *gamma[2] = { NULL, NULL };
    float *p_oo[2] = { NULL, NULL }, *p_vv[2] = { NULL, NULL };
    float *y_pi[2] = { NULL, NULL }, *y_pa[2] = { NULL, NULL };
    float *p_oo_full[2] = { NULL, NULL }, *p_unrel[2] = { NULL, NULL }, *v_unrel[2] = { NULL, NULL };
    float *p_tot[2] = { NULL, NULL }, *v_tot[2] = { NULL, NULL };
    float *m_fit = calloc((size_t)(nfit * nfit + 1), sizeof(float));
    float *rhs = calloc((size_t)(dim + 1), sizeof(float)), *z_sol = calloc((size_t)(dim + 1), sizeof(float));
    float *l_ov = calloc((size_t)(dim + 1), sizeof(float));
    float *p_tot_sum = calloc((size_t)nn, sizeof(float)), *w_mp2 = calloc((size_t)nn, sizeof(float));
    float *part = calloc((size_t)(3 * m->natm), sizeof(float));
    float *xc_map = NULL, *xc_ground = NULL;
    int status = !m_fit || !rhs || !z_sol || !l_ov || !p_tot_sum || !w_mp2 || !part;

    for (int s = 0; s < ns && !status; s++) {
        p_oo_full[s] = calloc((size_t)(O[s] * O[s] + 1), sizeof(float));
        p_unrel[s] = calloc((size_t)nn, sizeof(float));
        v_unrel[s] = calloc((size_t)nn, sizeof(float));
        p_tot[s] = calloc((size_t)nn, sizeof(float));
        v_tot[s] = calloc((size_t)nn, sizeof(float));
        status |= !p_oo_full[s] || !p_unrel[s] || !v_unrel[s] || !p_tot[s] || !v_tot[s];
        if (!status && o[s] > 0 && v[s] > 0) {
            b_ov[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(float));
            gamma[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(float));
            p_oo[s] = calloc((size_t)(o[s] * o[s]), sizeof(float));
            p_vv[s] = calloc((size_t)(v[s] * v[s]), sizeof(float));
            if (!b_ov[s] || !gamma[s] || !p_oo[s] || !p_vv[s])
                status = -1;
            else {
                memset(gamma[s], 0, (size_t)(o[s] * nfit * v[s]) * sizeof(float));
                build_bov(bl, nfit, n, nmo, core, o[s], v[s], w->dfb, w->C_f + s * n * nmo, b_ov[s], nthreads);
            }
        }
    }

    if (!status)
        status = ns == 1
            ? mp2_pdm_rmp2(bl, nfit, core, o[0], v[0], w->eps, b_ov[0], p_oo[0], p_vv[0], gamma[0], nthreads)
            : mp2_pdm_ump2(bl, n, nfit, core, o, v, w->eps, (const float *const *)b_ov, p_oo, p_vv, gamma, nthreads);

    for (int s = 0; s < ns && !status; s++)
        for (int64_t i = 0; i < o[s]; i++)
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v[s], 1.0f, gamma[s] + i * nfit * v[s], v[s],
                b_ov[s] + i * nfit * v[s], v[s], 1.0f, m_fit, nfit);
    for (int64_t p = 0; p < nfit && !status; p++)
        for (int64_t q = p + 1; q < nfit; q++) {
            const float avg = 0.5f * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
            m_fit[p * nfit + q] = avg, m_fit[q * nfit + p] = avg;
        }

    if (!status)
        status = mp2_lagrangian(w, job, ns, core, O, o, v, off, p_oo, p_vv, gamma, y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    if (!status && job->func->is_dft && grid)
        status = mp2_xc_setup(w, job, m, grid, ns, &xc_map, &xc_ground);
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const float *const *)p_unrel, xc_map, v_unrel);

    for (int s = 0; s < ns && !status; s++) {
        if (!O[s] || !v[s])
            continue;
        const int64_t Os = O[s], vs = v[s];
        const float *Cs = w->C_f + s * n * nmo;
        float *co = malloc((size_t)(n * Os) * sizeof(float)), *cv = malloc((size_t)(n * vs) * sizeof(float));
        float *tmp = malloc((size_t)(n * Os) * sizeof(float)), *gov = malloc((size_t)(Os * vs) * sizeof(float));
        if (!co || !cv || !tmp || !gov)
            status = -1;
        else {
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
            }
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_unrel[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 0.0f, gov, vs);
            for (int64_t e = 0; e < Os * vs; e++)
                rhs[off[s] + e] = -0.5f * l_ov[off[s] + e] - (ns == 1 ? 1.0f : 0.5f) * gov[e];
        }
        free(co), free(cv), free(tmp), free(gov);
    }
    if (!status && dim > 0)
        status = gdft_cphf_zvec(w, job, m, grid, rhs, z_sol);

    for (int s = 0; s < ns && !status; s++) {
        memcpy(p_tot[s], p_unrel[s], (size_t)nn * sizeof(float));
        if (O[s] > 0 && v[s] > 0) {
            const int64_t Os = O[s], vs = v[s];
            const float *Cs = w->C_f + s * n * nmo;
            float *co = malloc((size_t)(n * Os) * sizeof(float)), *cv = malloc((size_t)(n * vs) * sizeof(float));
            float *tmp = malloc((size_t)(n * vs) * sizeof(float)), *resp = malloc((size_t)nn * sizeof(float));
            if (!co || !cv || !tmp || !resp)
                status = -1;
            else {
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, z_sol + off[s], vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, resp, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_tot[s][a * n + b] += resp[a * n + b] + resp[b * n + a];
            }
            free(co), free(cv), free(tmp), free(resp);
        }
        for (int64_t e = 0; e < nn; e++)
            p_tot_sum[e] += p_tot[s][e];
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const float *const *)p_tot, xc_map, v_tot);
    if (!status)
        status = mp2_weighted_dens(w, job, ns, core, O, o, v, off, p_oo_full, p_vv, y_pi, y_pa, z_sol, v_tot, w_mp2);
    if (!status)
        status = gdft_grad_1e(job, m, p_tot_sum, w_mp2, nthreads, part);
    if (!status)
        status = mp2_grad_2e(w, job, m, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    if (!status && job->func->is_dft && grid)
        status = mp2_grad_xc(w, job, m, grid, ns, p_tot, xc_map, xc_ground, part);
    if (!status)
        for (int e = 0; e < 3 * m->natm; e++)
            grad[e] += wt * (double)part[e];

    for (int s = 0; s < 2; s++) {
        gdft_big_free(b_ov[s]), gdft_big_free(gamma[s]);
        free(p_oo[s]), free(p_vv[s]), free(y_pi[s]), free(y_pa[s]);
        free(p_oo_full[s]), free(p_unrel[s]), free(v_unrel[s]), free(p_tot[s]), free(v_tot[s]);
    }
    free(m_fit), free(rhs), free(z_sol), free(l_ov), free(xc_map), free(xc_ground), free(p_tot_sum), free(w_mp2), free(part);
    return status ? -1 : 0;
}

enum { _MP2_PTR_RINV = 4 };

/* Batched 1st-order response of RMP2 1-PDM and 3-index 2-PDM for all nx perturbations.
 * Computes unperturbed t_buf/tt_buf ONCE per occupied i and parallelizes over x = 0..nx-1. */
static int mp2_pdm_rmp2_deriv_batch(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv,
    int64_t nx, int64_t nmo, const double *eps, const float *eps_d_all, const float *b_ov, const float *b_ov_x_all,
    const float *a_oo_all, const float *a_vv_all, float *p_oo_x_all, float *p_vv_x_all, float *gamma_x_all, int nthreads) {
    if (oo <= 0 || vv <= 0 || nx <= 0)
        return 0;
    const int64_t vv2 = vv * vv, oovv = oo * nfit * vv;
    float *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    float *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    if (!t_buf || !tt_buf) {
        gdft_big_free(t_buf), gdft_big_free(tt_buf);
        return -1;
    }

    const int saved = mp2_blas_single(bl, nthreads > 1);
#ifdef _OPENMP
    omp_lock_t *xlocks = malloc((size_t)nx * sizeof(*xlocks));
    if (xlocks) {
        for (int64_t x = 0; x < nx; x++)
            omp_init_lock(&xlocks[x]);
    }
#endif
    for (int64_t i = 0; i < oo; i++) {
        const float *bi = b_ov + i * nfit * vv;
        const float ei = (float)eps[core + i];
#pragma omp parallel num_threads(nthreads)
        {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < oo; j++) {
                const float *bj = b_ov + j * nfit * vv;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0f, bj, vv, bi, vv, 0.0f, t_buf + j * vv2, vv);
                const float eij = ei + (float)eps[core + j];
                float *restrict tj = t_buf + j * vv2;
                for (int64_t a = 0; a < vv; a++) {
                    const float eija = eij - (float)eps[core + oo + a];
                    float *restrict tja = tj + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tja[b] /= (eija - (float)eps[core + oo + b]);
                }
                float *restrict ttj = tt_buf + j * vv2;
                for (int64_t a = 0; a < vv; a++) {
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        ttj[a * vv + b] = 2.0f * tj[a * vv + b] - tj[b * vv + a];
                }
            }
            const gdft_mark tm = gdft_arena_mark();
            float *txj = gdft_take((size_t)vv2 * sizeof(float));
            float *ttxj = gdft_take((size_t)vv2 * sizeof(float));
            float *poo_row = gdft_take((size_t)oo * sizeof(float));
            float *pvv_loc = gdft_take_zeros((size_t)vv2 * sizeof(float));
            float *poo_loc = gdft_take_zeros((size_t)(oo * oo) * sizeof(float));
            float *gam_loc = gdft_take_zeros((size_t)(nfit * vv) * sizeof(float));
            int64_t cur_x = -1;
            int dirty = 0;
#pragma omp for collapse(2) schedule(static)
            for (int64_t x = 0; x < nx; x++) {
                for (int64_t j = 0; j < oo; j++) {
                    if (x != cur_x) {
                        if (dirty && cur_x >= 0) {
#ifdef _OPENMP
                            if (xlocks) omp_set_lock(&xlocks[cur_x]);
#endif
                            float *dst_pvv = p_vv_x_all + cur_x * vv2;
                            float *dst_poo = p_oo_x_all + cur_x * oo * oo;
                            float *dst_gam = gamma_x_all + cur_x * oovv + i * nfit * vv;
                            for (int64_t e = 0; e < vv2; e++) dst_pvv[e] += pvv_loc[e];
                            for (int64_t e = 0; e < oo * oo; e++) dst_poo[e] += poo_loc[e];
                            for (int64_t e = 0; e < nfit * vv; e++) dst_gam[e] += gam_loc[e];
#ifdef _OPENMP
                            if (xlocks) omp_unset_lock(&xlocks[cur_x]);
#endif
                            memset(pvv_loc, 0, (size_t)vv2 * sizeof(float));
                            memset(poo_loc, 0, (size_t)(oo * oo) * sizeof(float));
                            memset(gam_loc, 0, (size_t)(nfit * vv) * sizeof(float));
                        }
                        cur_x = x;
                    }
                    const float *eps_d = eps_d_all + x * nmo;
                    const float *b_ov_x = b_ov_x_all + x * oovv;
                    const float *bix = b_ov_x + i * nfit * vv;
                    const float eix = eps_d[core + i];
                    const float *bj = b_ov + j * nfit * vv;
                    const float *bjx = b_ov_x + j * nfit * vv;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0f, bjx, vv, bi, vv, 0.0f, txj, vv);
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0f, bj, vv, bix, vv, 1.0f, txj, vv);
                    const float eij = ei + (float)eps[core + j];
                    const float eijx = eix + eps_d[core + j];
                    const float *restrict tj = t_buf + j * vv2;
                    for (int64_t a = 0; a < vv; a++) {
                        const float eija = eij - (float)eps[core + oo + a];
                        const float eijax = eijx - eps_d[core + oo + a];
                        float *restrict txja = txj + a * vv;
                        const float *restrict tja = tj + a * vv;
#pragma omp simd
                        for (int64_t b = 0; b < vv; b++) {
                            const float den = eija - (float)eps[core + oo + b];
                            const float denx = eijax - eps_d[core + oo + b];
                            float offd = 0.0f;
                            if (a_oo_all || a_vv_all) {
                                const float *aoo = a_oo_all ? a_oo_all + x * oo * oo : NULL;
                                const float *avv = a_vv_all ? a_vv_all + x * vv * vv : NULL;
                                if (aoo) {
                                    for (int64_t k = 0; k < oo; k++) {
                                        if (k != j && aoo[j * oo + k] != 0.0f)
                                            offd += aoo[j * oo + k] * t_buf[k * vv2 + a * vv + b];
                                        if (k != i && aoo[i * oo + k] != 0.0f) {
                                            const float *bk = b_ov + k * nfit * vv;
                                            const float *bj_p = b_ov + j * nfit * vv;
                                            float dot = 0.0f;
                                            for (int64_t p = 0; p < nfit; p++)
                                                dot += bj_p[p * vv + a] * bk[p * vv + b];
                                            offd += aoo[i * oo + k] * (dot / den);
                                        }
                                    }
                                }
                                if (avv) {
                                    for (int64_t c = 0; c < vv; c++) {
                                        if (c != a && avv[a * vv + c] != 0.0f)
                                            offd -= avv[a * vv + c] * t_buf[j * vv2 + c * vv + b];
                                        if (c != b && avv[b * vv + c] != 0.0f)
                                            offd -= avv[b * vv + c] * t_buf[j * vv2 + a * vv + c];
                                    }
                                }
                            }
                            txja[b] = (txja[b] - tja[b] * denx - offd) / den;
                        }
                    }
                    for (int64_t a = 0; a < vv; a++) {
#pragma omp simd
                        for (int64_t b = 0; b < vv; b++)
                            ttxj[a * vv + b] = 2.0f * txj[a * vv + b] - txj[b * vv + a];
                    }
                    const float *ttj = tt_buf + j * vv2;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, vv, 2.0f, txj, vv, ttj, vv, 1.0f, pvv_loc, vv);
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, vv, 2.0f, tj, vv, ttxj, vv, 1.0f, pvv_loc, vv);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, oo, 1, vv2, -2.0f, tt_buf, vv2, txj, 1, 1.0f, poo_loc + j, oo);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, oo, 1, vv2, -2.0f, t_buf, vv2, ttxj, 1, 0.0f, poo_row, 1);
                    for (int64_t k = 0; k < oo; k++)
                        poo_loc[k * oo + j] += poo_row[k];
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0f, bjx, vv, ttj, vv, 1.0f, gam_loc, vv);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0f, bj, vv, ttxj, vv, 1.0f, gam_loc, vv);
                    dirty = 1;
                }
            }
            if (dirty && cur_x >= 0) {
#ifdef _OPENMP
                if (xlocks) omp_set_lock(&xlocks[cur_x]);
#endif
                float *dst_pvv = p_vv_x_all + cur_x * vv2;
                float *dst_poo = p_oo_x_all + cur_x * oo * oo;
                float *dst_gam = gamma_x_all + cur_x * oovv + i * nfit * vv;
                for (int64_t e = 0; e < vv2; e++) dst_pvv[e] += pvv_loc[e];
                for (int64_t e = 0; e < oo * oo; e++) dst_poo[e] += poo_loc[e];
                for (int64_t e = 0; e < nfit * vv; e++) dst_gam[e] += gam_loc[e];
#ifdef _OPENMP
                if (xlocks) omp_unset_lock(&xlocks[cur_x]);
#endif
            }
            gdft_arena_free(tm);
        }
    }
#ifdef _OPENMP
    if (xlocks) {
        for (int64_t x = 0; x < nx; x++)
            omp_destroy_lock(&xlocks[x]);
        free(xlocks);
    }
#endif
    mp2_blas_restore(bl, saved);
    for (int64_t x = 0; x < nx; x++) {
        float *p_oo_x = p_oo_x_all + x * oo * oo;
        float *p_vv_x = p_vv_x_all + x * vv2;
        for (int64_t i = 0; i < oo; i++)
            for (int64_t j = i + 1; j < oo; j++) {
                const float avg = 0.5f * (p_oo_x[i * oo + j] + p_oo_x[j * oo + i]);
                p_oo_x[i * oo + j] = avg, p_oo_x[j * oo + i] = avg;
            }
        for (int64_t a = 0; a < vv; a++)
            for (int64_t b = a + 1; b < vv; b++) {
                const float avg = 0.5f * (p_vv_x[a * vv + b] + p_vv_x[b * vv + a]);
                p_vv_x[a * vv + b] = avg, p_vv_x[b * vv + a] = avg;
            }
    }
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    return 0;
}

/* 1st-order response of UMP2 1-PDM and 3-index 2-PDM for one nuclear coordinate. */
static int mp2_pdm_ump2_deriv(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o,
    const int64_t *v, const double *eps, const float *const *eps_d, const float *const *b_ov, const float *const *b_ov_x,
    float *const *p_oo_x, float *const *p_vv_x, float *const *gamma_x, int nthreads) {
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    /* Same-spin channels */
    for (int s = 0; s < 2; s++) {
        const int64_t os = o[s], vs = v[s], vs2 = vs * vs;
        if (os <= 0 || vs <= 0)
            continue;
        const double *es = eps + s * n;
        const float *esd = eps_d[s];
        float *t_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(float));
        float *tx_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(float));
        float *tt_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(float));
        float *ttx_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(float));
        if (!t_buf || !tx_buf || !tt_buf || !ttx_buf) {
            gdft_big_free(t_buf), gdft_big_free(tx_buf), gdft_big_free(tt_buf), gdft_big_free(ttx_buf);
            return -1;
        }
        for (int64_t i = 0; i < os; i++) {
            const float *bi = b_ov[s] + i * nfit * vs, *bix = b_ov_x[s] + i * nfit * vs;
            const float ei = (float)es[core + i], eix = esd[core + i];
            for (int64_t j = 0; j < os; j++) {
                const float *bj = b_ov[s] + j * nfit * vs, *bjx = b_ov_x[s] + j * nfit * vs;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0f, bj, vs, bi, vs, 0.0f, t_buf + j * vs2, vs);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0f, bjx, vs, bi, vs, 0.0f, tx_buf + j * vs2, vs);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0f, bj, vs, bix, vs, 1.0f, tx_buf + j * vs2, vs);
            }
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
#pragma omp for schedule(static)
                for (int64_t j = 0; j < os; j++) {
                    const float eij = ei + (float)es[core + j], eijx = eix + esd[core + j];
                    float *restrict tj = t_buf + j * vs2, *restrict txj = tx_buf + j * vs2;
                    for (int64_t a = 0; a < vs; a++) {
                        const float eija = eij - (float)es[core + os + a], eijax = eijx - esd[core + os + a];
                        float *restrict tja = tj + a * vs, *restrict txja = txj + a * vs;
#pragma omp simd
                        for (int64_t b = 0; b < vs; b++) {
                            const float den = eija - (float)es[core + os + b];
                            const float denx = eijax - esd[core + os + b];
                            const float t = tja[b] / den;
                            tja[b] = t;
                            txja[b] = (txja[b] - t * denx) / den;
                        }
                    }
                    float *restrict ttj = tt_buf + j * vs2, *restrict ttxj = ttx_buf + j * vs2;
                    for (int64_t a = 0; a < vs; a++) {
#pragma omp simd
                        for (int64_t b = 0; b < vs; b++) {
                            ttj[a * vs + b] = tj[a * vs + b] - tj[b * vs + a];
                            ttxj[a * vs + b] = txj[a * vs + b] - txj[b * vs + a];
                        }
                    }
                }
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, os * vs, 1.0f, tx_buf, vs, tt_buf, vs, 1.0f, p_vv_x[s], vs);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, os * vs, 1.0f, t_buf, vs, ttx_buf, vs, 1.0f, p_vv_x[s], vs);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -1.0f, tx_buf, vs2, tt_buf, vs2, 1.0f, p_oo_x[s], os);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -1.0f, t_buf, vs2, ttx_buf, vs2, 1.0f, p_oo_x[s], os);
            for (int64_t j = 0; j < os; j++) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, vs, 0.5f, b_ov_x[s] + j * nfit * vs, vs,
                    tt_buf + j * vs2, vs, 1.0f, gamma_x[s] + i * nfit * vs, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, vs, 0.5f, b_ov[s] + j * nfit * vs, vs,
                    ttx_buf + j * vs2, vs, 1.0f, gamma_x[s] + i * nfit * vs, vs);
            }
        }
        gdft_big_free(t_buf), gdft_big_free(tx_buf), gdft_big_free(tt_buf), gdft_big_free(ttx_buf);
    }
    /* Opposite-spin channel */
    if (o[0] > 0 && v[0] > 0 && o[1] > 0 && v[1] > 0) {
        const int64_t oa = o[0], va = v[0], ob = o[1], vb = v[1], vab = va * vb;
        const double *ea = eps, *eb = eps + n;
        const float *ead = eps_d[0], *ebd = eps_d[1];
        float *t_buf = gdft_big_alloc((size_t)(ob * vab) * sizeof(float));
        float *tx_buf = gdft_big_alloc((size_t)(ob * vab) * sizeof(float));
        if (!t_buf || !tx_buf) {
            gdft_big_free(t_buf), gdft_big_free(tx_buf);
            return -1;
        }
        for (int64_t i = 0; i < oa; i++) {
            const float *bi = b_ov[0] + i * nfit * va, *bix = b_ov_x[0] + i * nfit * va;
            const float ei = (float)ea[core + i], eix = ead[core + i];
            for (int64_t j = 0; j < ob; j++) {
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, b_ov[1] + j * nfit * vb, vb, 0.0f,
                    t_buf + j * vab, vb);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bix, va, b_ov[1] + j * nfit * vb, vb, 0.0f,
                    tx_buf + j * vab, vb);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, b_ov_x[1] + j * nfit * vb, vb, 1.0f,
                    tx_buf + j * vab, vb);
            }
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
#pragma omp for schedule(static)
                for (int64_t j = 0; j < ob; j++) {
                    const float eij = ei + (float)eb[core + j], eijx = eix + ebd[core + j];
                    float *restrict tj = t_buf + j * vab, *restrict txj = tx_buf + j * vab;
                    for (int64_t a = 0; a < va; a++) {
                        const float eija = eij - (float)ea[core + oa + a], eijax = eijx - ead[core + oa + a];
                        float *restrict tja = tj + a * vb, *restrict txja = txj + a * vb;
#pragma omp simd
                        for (int64_t b = 0; b < vb; b++) {
                            const float den = eija - (float)eb[core + ob + b];
                            const float denx = eijax - ebd[core + ob + b];
                            const float t = tja[b] / den;
                            tja[b] = t;
                            txja[b] = (txja[b] - t * denx) / den;
                        }
                    }
                }
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, ob * va, 1.0f, tx_buf, vb, t_buf, vb, 1.0f, p_vv_x[1], vb);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, ob * va, 1.0f, t_buf, vb, tx_buf, vb, 1.0f, p_vv_x[1], vb);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0f, tx_buf, vab, t_buf, vab, 1.0f, p_oo_x[1], ob);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0f, t_buf, vab, tx_buf, vab, 1.0f, p_oo_x[1], ob);
            for (int64_t j = 0; j < ob; j++) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0f, tx_buf + j * vab, vb, t_buf + j * vab, vb,
                    1.0f, p_vv_x[0], va);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0f, t_buf + j * vab, vb, tx_buf + j * vab, vb,
                    1.0f, p_vv_x[0], va);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5f, b_ov_x[1] + j * nfit * vb, vb,
                    t_buf + j * vab, vb, 1.0f, gamma_x[0] + i * nfit * va, va);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5f, b_ov[1] + j * nfit * vb, vb,
                    tx_buf + j * vab, vb, 1.0f, gamma_x[0] + i * nfit * va, va);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vb, va, 0.5f, bix, va, t_buf + j * vab, vb, 1.0f,
                    gamma_x[1] + j * nfit * vb, vb);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vb, va, 0.5f, bi, va, tx_buf + j * vab, vb, 1.0f,
                    gamma_x[1] + j * nfit * vb, vb);
            }
        }
        gdft_big_free(t_buf), gdft_big_free(tx_buf);
        float *ta = gdft_big_alloc((size_t)(oa * vab) * sizeof(float));
        float *txa = gdft_big_alloc((size_t)(oa * vab) * sizeof(float));
        if (!ta || !txa) {
            gdft_big_free(ta), gdft_big_free(txa);
            return -1;
        }
        for (int64_t j = 0; j < ob; j++) {
            const float *bj = b_ov[1] + j * nfit * vb, *bjx = b_ov_x[1] + j * nfit * vb;
            const float ej = (float)eb[core + j], ejx = ebd[core + j];
            for (int64_t i = 0; i < oa; i++) {
                const float *bi = b_ov[0] + i * nfit * va, *bix = b_ov_x[0] + i * nfit * va;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, bj, vb, 0.0f, ta + i * vab, vb);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bix, va, bj, vb, 0.0f, txa + i * vab, vb);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, bjx, vb, 1.0f, txa + i * vab, vb);
            }
            for (int64_t i = 0; i < oa; i++) {
                const float eij = (float)ea[core + i] + ej, eijx = ead[core + i] + ejx;
                float *restrict ti = ta + i * vab, *restrict txi = txa + i * vab;
                for (int64_t a = 0; a < va; a++) {
                    const float eija = eij - (float)ea[core + oa + a], eijax = eijx - ead[core + oa + a];
                    float *restrict tia = ti + a * vb, *restrict txia = txi + a * vb;
                    for (int64_t b = 0; b < vb; b++) {
                        const float den = eija - (float)eb[core + ob + b];
                        const float denx = eijax - ebd[core + ob + b];
                        const float t = tia[b] / den;
                        tia[b] = t;
                        txia[b] = (txia[b] - t * denx) / den;
                    }
                }
            }
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0f, txa, vab, ta, vab, 1.0f, p_oo_x[0], oa);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0f, ta, vab, txa, vab, 1.0f, p_oo_x[0], oa);
        }
        gdft_big_free(ta), gdft_big_free(txa);
    }
    for (int s = 0; s < 2; s++) {
        for (int64_t i = 0; i < o[s]; i++)
            for (int64_t j = i + 1; j < o[s]; j++) {
                const float avg = 0.5f * (p_oo_x[s][i * o[s] + j] + p_oo_x[s][j * o[s] + i]);
                p_oo_x[s][i * o[s] + j] = avg, p_oo_x[s][j * o[s] + i] = avg;
            }
        for (int64_t a = 0; a < v[s]; a++)
            for (int64_t b = a + 1; b < v[s]; b++) {
                const float avg = 0.5f * (p_vv_x[s][a * v[s] + b] + p_vv_x[s][b * v[s] + a]);
                p_vv_x[s][a * v[s] + b] = avg, p_vv_x[s][b * v[s] + a] = avg;
            }
    }
    return 0;
}

/* Analytic DF-MP2 Hessian (RMP2, UMP2, and double-hybrid MP2 part) added to hess (nx, nx) and dipd (nx, 3). */
/* Symmetrize, enforce acoustic sum rule, and accumulate weighted MP2 Hessian. */
static void mp2_hess_finalize(int natm, int64_t nx, double wt, double *h_mp2, double *hess) {
    for (int64_t x = 0; x < nx; x++)
        for (int64_t y = x + 1; y < nx; y++) {
            const double avg = 0.5 * (h_mp2[x * nx + y] + h_mp2[y * nx + x]);
            h_mp2[x * nx + y] = avg, h_mp2[y * nx + x] = avg;
        }
    for (int A = 0; A < natm; A++) {
        double block[9];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double sum = 0.0;
                for (int B = 0; B < natm; B++)
                    if (B != A)
                        sum += h_mp2[(3 * A + a) * nx + 3 * B + b];
                block[3 * a + b] = -sum;
            }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                h_mp2[(3 * A + a) * nx + 3 * A + b] = 0.5 * (block[3 * a + b] + block[3 * b + a]);
    }
    for (int64_t x = 0; x < nx; x++)
        for (int64_t y = 0; y < nx; y++)
            hess[x * nx + y] += wt * h_mp2[x * nx + y];
}

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    const gdft_cphf_nuc *nuc;
    const gdft_blas *bl;
    const gdft_cint *ci;
    const gdft_dfit *d;
    int nthreads, ns, natm;
    int64_t n, nmo, nn, nfit, naux, nx, core, dim;
    int64_t O[2], o[2], v[2], off[3];
    int64_t o_max, v_max, oa_max;
    int64_t nu, nx_u;
    int nabel;
    int *u_map, *rep_atm, *atm_orbit, *atm_g, *perm;
    float *r_mat;
    double *h_u;

    float *b_ov[2], *gamma[2], *p_oo[2], *p_vv[2], *y_pi[2], *y_pa[2];
    float *p_oo_full[2], *p_unrel[2], *v_unrel[2], *p_tot[2], *v_tot[2];
    float *m_fit, *l_ov, *rhs, *z_sol, *p_tot_sum, *w_mp2, *xc_map, *xc_ground;
    float *wts_fit, *wts, *metric_f, *g_aux[2];
    double *metric_d, *c_mp2, *c_scf;

    double *h_mp2;
    float *h_d, *v2_d, *b_ov_exp[2], *x_occ_exp[2], *x_vrt_exp[2];
    int64_t *aux_atm;

    float *rhs_z, *z_d, *p_tot_x_sum, *p_tot_x_s, *w_mp2_x, *gamma_x_all[2];
    float *m_fit_x_all, *c_mp2_x_all, *c_scf_x_all, *d_scf_x_all;
    float *p_unrel_x_all, *cx_all, *p_oo_full_x_all, *p_vv_x_all, *y_pi_x_all, *y_pa_x_all;
    float *vtot_exp_all, *vresp0_exp_all, *vxc_exp_d, *fxc_ptot_exp, *a_oo_all, *a_vv_all;
} mp2_hess_ctx;

static void mp2_hess_ctx_free(mp2_hess_ctx *ctx) {
    for (int s = 0; s < 2; s++) {
        gdft_big_free(ctx->b_ov[s]);
        gdft_big_free(ctx->gamma[s]);
        gdft_big_free(ctx->b_ov_exp[s]);
        gdft_big_free(ctx->gamma_x_all[s]);
        gdft_big_free(ctx->g_aux[s]);
        free(ctx->p_oo[s]), free(ctx->p_vv[s]), free(ctx->y_pi[s]), free(ctx->y_pa[s]);
        free(ctx->p_oo_full[s]), free(ctx->p_unrel[s]), free(ctx->v_unrel[s]);
        free(ctx->p_tot[s]), free(ctx->v_tot[s]);
        free(ctx->x_occ_exp[s]), free(ctx->x_vrt_exp[s]);
    }
    gdft_big_free(ctx->wts_fit);
    if (ctx->wts != ctx->wts_fit)
        gdft_big_free(ctx->wts);
    free(ctx->m_fit), free(ctx->l_ov), free(ctx->rhs), free(ctx->z_sol);
    free(ctx->p_tot_sum), free(ctx->w_mp2), free(ctx->xc_map), free(ctx->xc_ground);
    free(ctx->h_mp2), free(ctx->h_d), free(ctx->metric_d), free(ctx->metric_f);
    free(ctx->v2_d), free(ctx->aux_atm), free(ctx->c_mp2), free(ctx->c_scf);
    free(ctx->rhs_z), free(ctx->z_d), free(ctx->p_tot_x_sum), free(ctx->p_tot_x_s);
    free(ctx->w_mp2_x), free(ctx->m_fit_x_all), free(ctx->c_mp2_x_all);
    free(ctx->c_scf_x_all), free(ctx->d_scf_x_all);
    free(ctx->p_unrel_x_all), free(ctx->cx_all), free(ctx->p_oo_full_x_all);
    free(ctx->p_vv_x_all), free(ctx->y_pi_x_all), free(ctx->y_pa_x_all);
    free(ctx->vtot_exp_all), free(ctx->vresp0_exp_all), free(ctx->vxc_exp_d), free(ctx->fxc_ptot_exp);
    free(ctx->a_oo_all), free(ctx->a_vv_all);
    free(ctx->u_map), free(ctx->rep_atm), free(ctx->atm_orbit), free(ctx->atm_g), free(ctx->perm);
    free(ctx->r_mat), free(ctx->h_u);
}

static int mp2_hess_unrel(mp2_hess_ctx *ctx) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off;
    /* 1. Unperturbed MP2 relaxed state (same quantities as gdft_mp2_grad). */
    float *b_ov[2] = { NULL, NULL }, *gamma[2] = { NULL, NULL };
    float *p_oo[2] = { NULL, NULL }, *p_vv[2] = { NULL, NULL };
    float *y_pi[2] = { NULL, NULL }, *y_pa[2] = { NULL, NULL };
    float *p_oo_full[2] = { NULL, NULL }, *p_unrel[2] = { NULL, NULL }, *v_unrel[2] = { NULL, NULL };
    float *p_tot[2] = { NULL, NULL }, *v_tot[2] = { NULL, NULL };
    float *m_fit = calloc((size_t)(nfit * nfit), sizeof(float));
    float *l_ov = calloc((size_t)(dim + 1), sizeof(float)), *rhs = calloc((size_t)(dim + 1), sizeof(float));
    float *z_sol = calloc((size_t)(dim + 1), sizeof(float)), *p_tot_sum = calloc((size_t)nn, sizeof(float));
    float *w_mp2 = calloc((size_t)nn, sizeof(float));
    float *xc_map = NULL, *xc_ground = NULL;
    int status = !m_fit || !l_ov || !rhs || !z_sol || !p_tot_sum || !w_mp2;
    for (int s = 0; s < ns && !status; s++) {
        p_oo[s] = calloc((size_t)(o[s] * o[s] + 1), sizeof(float));
        p_vv[s] = calloc((size_t)(v[s] * v[s] + 1), sizeof(float));
        p_oo_full[s] = calloc((size_t)(O[s] * O[s] + 1), sizeof(float));
        p_unrel[s] = calloc((size_t)nn, sizeof(float));
        v_unrel[s] = calloc((size_t)nn, sizeof(float));
        p_tot[s] = calloc((size_t)nn, sizeof(float));
        v_tot[s] = calloc((size_t)nn, sizeof(float));
        status = !p_oo[s] || !p_vv[s] || !p_oo_full[s] || !p_unrel[s] || !v_unrel[s] || !p_tot[s] || !v_tot[s];
        if (!status && o[s] > 0 && v[s] > 0) {
            b_ov[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(float));
            gamma[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(float));
            if (!b_ov[s] || !gamma[s])
                status = -1;
            else {
                memset(gamma[s], 0, (size_t)(o[s] * nfit * v[s]) * sizeof(float));
                build_bov(bl, nfit, n, nmo, core, o[s], v[s], w->dfb, w->C_f + s * n * nmo, b_ov[s], nthreads);
            }
        }
    }
    if (!status)
        status = ns == 1
            ? mp2_pdm_rmp2(bl, nfit, core, o[0], v[0], w->eps, b_ov[0], p_oo[0], p_vv[0], gamma[0], nthreads)
            : mp2_pdm_ump2(bl, n, nfit, core, o, v, w->eps, (const float *const *)b_ov, p_oo, p_vv, gamma, nthreads);
    for (int s = 0; s < ns && !status; s++)
        for (int64_t i = 0; i < o[s]; i++)
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v[s], 1.0f, gamma[s] + i * nfit * v[s], v[s],
                b_ov[s] + i * nfit * v[s], v[s], 1.0f, m_fit, nfit);
    for (int64_t p = 0; p < nfit && !status; p++)
        for (int64_t q = p + 1; q < nfit; q++) {
            const float avg = 0.5f * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
            m_fit[p * nfit + q] = avg, m_fit[q * nfit + p] = avg;
        }
    if (!status)
        status = mp2_lagrangian(w, job, ns, core, O, o, v, off, p_oo, p_vv, gamma, y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    if (!status && job->func->is_dft && grid)
        status = mp2_xc_setup(w, job, m, grid, ns, &xc_map, &xc_ground);
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const float *const *)p_unrel, xc_map, v_unrel);
    for (int s = 0; s < ns && !status; s++) {
        if (!O[s] || !v[s])
            continue;
        const int64_t Os = O[s], vs = v[s];
        const float *Cs = w->C_f + s * n * nmo;
        const gdft_mark am = gdft_arena_mark();
        float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
        float *tmp = gdft_take((size_t)(n * Os) * sizeof(float)), *gov = gdft_take((size_t)(Os * vs) * sizeof(float));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
            memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
        }
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_unrel[s], n, 0.0f, tmp, n);
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 0.0f, gov, vs);
        for (int64_t e = 0; e < Os * vs; e++)
            rhs[off[s] + e] = -0.5f * l_ov[off[s] + e] - (ns == 1 ? 1.0f : 0.5f) * gov[e];
        gdft_arena_free(am);
    }
    if (!status && dim > 0)
        status = gdft_cphf_zvec(w, job, m, grid, rhs, z_sol);
    for (int s = 0; s < ns && !status; s++) {
        memcpy(p_tot[s], p_unrel[s], (size_t)nn * sizeof(float));
        if (O[s] > 0 && v[s] > 0) {
            const int64_t Os = O[s], vs = v[s];
            const float *Cs = w->C_f + s * n * nmo;
            const gdft_mark am = gdft_arena_mark();
            float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
            float *tmp = gdft_take((size_t)(n * vs) * sizeof(float)), *resp = gdft_take((size_t)nn * sizeof(float));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
            }
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, z_sol + off[s], vs, 0.0f, tmp, vs);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, resp, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[s][a * n + b] += resp[a * n + b] + resp[b * n + a];
            gdft_arena_free(am);
        }
        for (int64_t e = 0; e < nn; e++)
            p_tot_sum[e] += p_tot[s][e];
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const float *const *)p_tot, xc_map, v_tot);
    if (!status)
        status = mp2_weighted_dens(w, job, ns, core, O, o, v, off, p_oo_full, p_vv, y_pi, y_pa, z_sol, v_tot, w_mp2);

    /* 2. Build unperturbed 2e weights wts (naux, nn) and metric (naux, naux), plus SCF/MP2 Coulomb coeffs. */
    float *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
    float *wts = naux == nfit ? wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
    double *metric_d = calloc((size_t)(naux * naux), sizeof(double));
    float *metric_f = malloc((size_t)(naux * naux) * sizeof(float));
    double *c_mp2 = calloc((size_t)naux, sizeof(double)), *c_scf = calloc((size_t)naux, sizeof(double));
    status |= !wts_fit || !wts || !metric_d || !metric_f || !c_mp2 || !c_scf;
    if (!status) {
        memset(wts_fit, 0, (size_t)(nfit * nn) * sizeof(float));
        for (int s = 0; s < ns; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const float *Cs = w->C_f + s * n * nmo;
            const gdft_mark am = gdft_arena_mark();
            float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tm = gdft_arena_mark();
                float *gv = gdft_take((size_t)(os * vs) * sizeof(float));
                float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                float *ao = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv, vs, cv, vs, 0.0f, gn, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                    float *dst = wts_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                }
                gdft_arena_free(tm);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            gdft_arena_free(am);
        }
        const float hyb = (float)job->func->hyb_x;
        if (hyb != 0.0f) {
            float *m_x = calloc((size_t)(nfit * nfit), sizeof(float));
            if (!m_x)
                status = -1;
            for (int s = 0; s < ns && !status; s++) {
                const int64_t Os = O[s];
                if (Os <= 0)
                    continue;
                const float *Cs = w->C_f + s * n * nmo;
                float *co = malloc((size_t)(n * Os) * sizeof(float));
                float *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                float *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                if (!co || !xk || !yk) {
                    free(co), gdft_big_free(xk), gdft_big_free(yk);
                    status = -1;
                    break;
                }
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                const int saved = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark tm = gdft_arena_mark();
                    float *ao = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nfit; p++) {
                        float *xp = xk + p * n * Os, *yp = yk + p * n * Os;
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp, Os, 0.0f, yp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp, Os, co, Os, 0.0f, ao, n);
                        float *dst = wts_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= hyb * (ao[a * n + b] + ao[b * n + a]);
                    }
                    gdft_arena_free(tm);
                }
                if (bl->set_threads && saved > 0)
                    bl->set_threads(saved);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0f, xk, n * Os, yk, n * Os, 1.0f, m_x, nfit);
                free(co), gdft_big_free(xk), gdft_big_free(yk);
            }
            if (!status)
                status |= mp2_metric_to_aux(bl, &d->mf, m_x, -2.0 * (double)hyb, metric_d, nthreads) != 0;
            free(m_x);
        }
        if (!status) {
            if (d->mf.low)
                gdft_metfac_rx(bl, &d->mf, nn, wts_fit, nthreads);
            else
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, wts_fit, nn, 0.0f, wts, nn);
            status |= mp2_metric_to_aux(bl, &d->mf, m_fit, 4.0, metric_d, nthreads) != 0;
        }
        if (!status) {
            double *dens_in = malloc((size_t)(2 * nn) * sizeof(double));
            double *c_out = malloc((size_t)(2 * naux) * sizeof(double));
            if (!dens_in || !c_out)
                status = -1;
            else {
                for (int64_t e = 0; e < nn; e++)
                    dens_in[e] = (double)p_tot_sum[e], dens_in[nn + e] = w->D[e];
                gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dens_in, 2, c_out, NULL, nthreads);
                memcpy(c_mp2, c_out, (size_t)naux * sizeof(double));
                memcpy(c_scf, c_out + naux, (size_t)naux * sizeof(double));
#pragma omp parallel for num_threads(nthreads) schedule(static)
                for (int64_t p = 0; p < naux; p++) {
                    const float cm = (float)c_mp2[p], cs = (float)c_scf[p];
                    float *restrict wp = wts + p * nn;
                    for (int64_t e = 0; e < nn; e++)
                        wp[e] += cm * w->D_f[e] + cs * p_tot_sum[e];
                }
                for (int64_t p = 0; p < naux; p++)
                    for (int64_t q = 0; q < naux; q++)
                        metric_d[p * naux + q] += c_mp2[p] * c_scf[q] + c_scf[p] * c_mp2[q];
            }
            free(dens_in), free(c_out);
        }
        for (int64_t e = 0; e < naux * naux; e++)
            metric_f[e] = (float)metric_d[e];
    }


    if (!status) {
        for (int s = 0; s < 2; s++) {
            ctx->b_ov[s] = b_ov[s], ctx->gamma[s] = gamma[s];
            ctx->p_oo[s] = p_oo[s], ctx->p_vv[s] = p_vv[s];
            ctx->y_pi[s] = y_pi[s], ctx->y_pa[s] = y_pa[s];
            ctx->p_oo_full[s] = p_oo_full[s], ctx->p_unrel[s] = p_unrel[s], ctx->v_unrel[s] = v_unrel[s];
            ctx->p_tot[s] = p_tot[s], ctx->v_tot[s] = v_tot[s];
        }
        ctx->m_fit = m_fit, ctx->l_ov = l_ov, ctx->rhs = rhs, ctx->z_sol = z_sol;
        ctx->p_tot_sum = p_tot_sum, ctx->w_mp2 = w_mp2, ctx->xc_map = xc_map, ctx->xc_ground = xc_ground;
        ctx->wts_fit = wts_fit, ctx->wts = wts, ctx->metric_f = metric_f;
        ctx->metric_d = metric_d, ctx->c_mp2 = c_mp2, ctx->c_scf = c_scf;
        return 0;
    }
    for (int s = 0; s < 2; s++) {
        gdft_big_free(b_ov[s]), gdft_big_free(gamma[s]);
        free(p_oo[s]), free(p_vv[s]), free(y_pi[s]), free(y_pa[s]);
        free(p_oo_full[s]), free(p_unrel[s]), free(v_unrel[s]), free(p_tot[s]), free(v_tot[s]);
    }
    gdft_big_free(wts_fit);
    if (wts != wts_fit) gdft_big_free(wts);
    free(m_fit), free(l_ov), free(rhs), free(z_sol), free(p_tot_sum), free(w_mp2), free(xc_map), free(xc_ground);
    free(metric_d), free(metric_f), free(c_mp2), free(c_scf);
    return -1;
}


static int mp2_hess_xc_nuc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const int64_t *fn_atm, int ns, const float *dens_s, float *hess_out, float *vpot_out) {
    const int64_t n = w->n, nn = n * n, np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int natm = m->natm, level = job->func->level, nc = level == 2 ? 5 : (level ? 4 : 1);
    const gdft_mark xam = gdft_arena_mark();
    float *rho = gdft_take((size_t)(8 * np) * sizeof(float)), *grad = rho ? rho + 2 * np : NULL;
    float *pot = gdft_take((size_t)(ns * nc * np) * sizeof(float));
    float *map = gdft_take((size_t)(ns * nc * ns * nc * np) * sizeof(float));
    float *dsum = ns == 1 ? NULL : gdft_take_zeros((size_t)nn * sizeof(float));
    gdft_wfn wp = *w;
    wp.Ds_f = (float *)dens_s;
    if (ns == 1)
        wp.D_f = (float *)dens_s;
    else if (dsum) {
        for (int s = 0; s < 2; s++)
            for (int64_t e = 0; e < nn; e++)
                dsum[e] += dens_s[s * nn + e];
        wp.D_f = dsum;
    }
    td_kern k = { 0 };
    int status = !rho || !pot || !map || (ns != 1 && !dsum) || td_xc_ground(&wp, job, m, grid, rho, grad, &k);
    if (!status)
        status = td_kern_map(&k, grad, np, nc, ns, 1.0f, job->nthreads, map);
    if (!status) {
        for (int s = 0; s < ns; s++) {
            float *out = pot + s * nc * np;
            memcpy(out, k.v0 + s * np, (size_t)np * sizeof(float));
            for (int x = 0; x < 3 && level; x++) {
                const float *restrict own = k.h0 + 2 * s * np, *restrict mix = k.h0 + np;
                const float *restrict a = grad + (s * 3 + x) * np, *restrict b = grad + ((1 - s) * 3 + x) * np;
                float *restrict v = out + (1 + x) * np;
#pragma omp simd
                for (int64_t p = 0; p < np; p++)
                    v[p] = 2.0f * own[p] * a[p] + mix[p] * b[p];
            }
            if (level == 2)
                memcpy(out + 4 * np, k.t0 + s * np, (size_t)np * sizeof(float));
        }
        status = gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm, dens_s, pot, map,
            job->nthreads, hess_out, vpot_out);
    }
    td_kern_free(&k);
    gdft_arena_free(xam);
    return status ? -1 : 0;
}

static int mp2_hess_explicit(mp2_hess_ctx *ctx) {
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off;
    float *const *b_ov = ctx->b_ov, *const *gamma = ctx->gamma;
    float *const *p_tot = ctx->p_tot;
    const float *p_tot_sum = ctx->p_tot_sum, *w_mp2 = ctx->w_mp2;
    const float *wts = ctx->wts, *metric_f = ctx->metric_f;
    double *metric_d = ctx->metric_d;
    (void)b_ov; (void)gamma; (void)p_tot; (void)metric_d;
    double *h_mp2 = calloc((size_t)(nx * nx), sizeof(double));
    float *h_d = calloc((size_t)(nx * nn), sizeof(float));
    float *v2_d = calloc((size_t)(nx * naux * naux), sizeof(float));
    int64_t *aux_atm = malloc((size_t)naux * sizeof(int64_t));
    float *b_ov_exp[2] = { NULL, NULL };
    int status = !h_mp2 || !h_d || !v2_d || !aux_atm;
    if (!status) {
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            const int64_t a = d->bas[sh * BAS_SLOTS + ATOM_OF];
            for (int64_t p = d->offs[sh] - n; p < d->offs[sh + 1] - n; p++)
                aux_atm[p] = a;
        }
    }
    for (int s = 0; s < ns && !status; s++)
        if (o[s] > 0 && v[s] > 0) {
            b_ov_exp[s] = gdft_big_alloc((size_t)(nxu * o[s] * nfit * v[s]) * sizeof(float));
            if (!b_ov_exp[s])
                status = -1;
            else
                memset(b_ov_exp[s], 0, (size_t)(nxu * o[s] * nfit * v[s]) * sizeof(float));
        }
    /* 3. Explicit 1e 2nd derivatives + 1e 1st derivatives h_d (nx, nn). */
    if (!status) {
        double *part1 = calloc((size_t)(9 * natm * natm), sizeof(double));
        double *env = malloc((size_t)m->env_len * sizeof(double));
        status = !part1 || !env;
        if (!status) {
            memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
            float *kk = gdft_vec_ints(ci->ipkinip, m, env, 9, nthreads);
            float *vv = gdft_vec_ints(ci->ipnucip, m, env, 9, nthreads);
            float *pp = gdft_vec_ints(ci->ipovlpip, m, env, 9, nthreads);
            float *dk = gdft_vec_ints(ci->ipkin, m, env, 3, nthreads);
            float *dv = gdft_vec_ints(ci->ipnuc, m, env, 3, nthreads);
            status = !kk || !vv || !pp || !dk || !dv;
            if (!status) {
                for (int c = 0; c < 9; c++)
                    for (int64_t i = 0; i < n; i++) {
                        const float *restrict tk = kk + c * nn + i * n, *restrict tv = vv + c * nn + i * n;
                        const float *restrict to = pp + c * nn + i * n;
                        const float *restrict pd = p_tot_sum + i * n, *restrict wd = w_mp2 + i * n;
                        for (int64_t first = 0, end; first < n; first = end) {
                            for (end = first + 1; end < n && nuc->fn_atm[end] == nuc->fn_atm[first]; end++) {
                            }
                            float sum = 0.0f;
                            for (int64_t j = first; j < end; j++)
                                sum += (tk[j] + tv[j]) * pd[j] - to[j] * wd[j];
                            part1[((nuc->fn_atm[i] * natm + nuc->fn_atm[first]) * 3 + c / 3) * 3 + c % 3] += 2.0 * (double)sum;
                        }
                    }
                for (int64_t e = 0; e < 3 * nn; e++)
                    dk[e] += dv[e];
                for (int A = 0; A < natm; A++)
                    for (int x = 0; x < 3; x++) {
                        float *out_m = h_d + (3 * A + x) * nn;
                        const float *src = dk + x * nn;
                        for (int64_t mu = 0; mu < n; mu++)
                            if (nuc->fn_atm[mu] == A)
                                for (int64_t nu = 0; nu < n; nu++) {
                                    out_m[mu * n + nu] -= src[mu * n + nu];
                                    out_m[nu * n + mu] -= src[mu * n + nu];
                                }
                    }
            }
            free(kk), free(vv), free(pp), free(dk), free(dv);
            for (int A = 0; A < natm && !status; A++) {
                for (int a = 0; a < 3; a++)
                    env[_MP2_PTR_RINV + a] = m->xyz_d[3 * A + a];
                float *first = gdft_vec_ints(ci->iprinv, m, env, 3, nthreads);
                float *bra = gdft_vec_ints(ci->ipiprinv, m, env, 9, nthreads);
                float *ket = gdft_vec_ints(ci->iprinvip, m, env, 9, nthreads);
                status = !first || !bra || !ket;
                if (!status) {
                    const float z = (float)m->zval[A];
                    for (int x = 0; x < 3; x++)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                h_d[(3 * A + x) * nn + i * n + j] -= z * (first[x * nn + i * n + j] + first[x * nn + j * n + i]);
                    for (int c = 0; c < 9; c++)
                        for (int64_t i = 0; i < n; i++) {
                            float sum = 0.0f;
                            const float *restrict a = bra + c * nn + i * n, *restrict b = ket + c * nn + i * n;
                            const float *restrict pd = p_tot_sum + i * n;
#pragma omp simd reduction(+ : sum)
                            for (int64_t j = 0; j < n; j++)
                                sum += (a[j] + b[j]) * pd[j];
                            const double val = 2.0 * (double)z * (double)sum;
                            part1[((nuc->fn_atm[i] * natm + A) * 3 + c / 3) * 3 + c % 3] += val;
                            part1[((A * natm + nuc->fn_atm[i]) * 3 + c % 3) * 3 + c / 3] += val;
                        }
                }
                free(first), free(bra), free(ket);
            }
            if (!status)
                for (int64_t x = 0; x < nx; x++)
                    for (int64_t y = 0; y < nx; y++)
                        h_mp2[x * nx + y] += part1[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
        }
        free(part1), free(env);
    }

    float *g_aux[2] = { NULL, NULL }, *x_occ_exp[2] = { NULL, NULL }, *x_vrt_exp[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++)
        if (o[s] > 0 && v[s] > 0) {
            const int64_t os = o[s], vs = v[s];
            g_aux[s] = gdft_big_alloc((size_t)(naux * os * vs) * sizeof(float));
            x_occ_exp[s] = calloc((size_t)(nxu * n * os), sizeof(float));
            x_vrt_exp[s] = calloc((size_t)(nxu * n * vs), sizeof(float));
            if (!g_aux[s] || !x_occ_exp[s] || !x_vrt_exp[s])
                status = -1;
            else {
                /* g_aux[s] (naux, os*vs) = R * gamma_reordered (nfit, os*vs) */
                float *gf = gdft_big_alloc((size_t)(nfit * os * vs) * sizeof(float));
                if (!gf)
                    status = -1;
                else {
                    for (int64_t p = 0; p < nfit; p++)
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gf + (p * os + i) * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    if (!d->mf.low)
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, os * vs, nfit, 1.0f, d->mf.rm12, nfit, gf,
                            os * vs, 0.0f, g_aux[s], os * vs);
                    else {
                        memcpy(g_aux[s], gf, (size_t)(naux * os * vs) * sizeof(float));
                        gdft_metfac_rx(bl, &d->mf, os * vs, g_aux[s], nthreads);
                    }
                    gdft_big_free(gf);
                }
            }
        }
    /* 4. Explicit 2c & 3c 2nd derivatives + 1st-order B^{Q,(x)}_{ia} and V^{(x)}. */
    if (!status) {
        double *dd = calloc((size_t)(9 * naux * naux), sizeof(double));
        float *ds = malloc((size_t)(18 * naux * naux) * sizeof(float));
        double *part2 = calloc((size_t)(9 * natm * natm), sizeof(double));
        const int64_t fns[2] = { ci->eri2c_ipip, ci->eri2c_ipvip }, shs[2] = { m->nbas, d->nsh };
        status = !dd || !ds || !part2;
        for (int t = 0; t < 2 && !status; t++) {
            memset(dd, 0, (size_t)(9 * naux * naux) * sizeof(double));
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, d->bas, d->nsh, d->env), dd, d->offs,
                shs, shs, 0, 9, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            for (int64_t e = 0; e < 9 * naux * naux; e++)
                ds[t * 9 * naux * naux + e] = (float)dd[e];
        }
        if (!status) {
            status = gdft_df_mhess(naux, natm, nthreads, aux_atm, ds, ds + 9 * naux * naux, metric_f, part2);
            for (int64_t x = 0; x < nx; x++)
                for (int64_t y = 0; y < nx; y++)
                    h_mp2[x * nx + y] += part2[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
        }
        /* 1st-order metric derivative V^(x) */
        double *deriv2 = calloc((size_t)(3 * naux * naux), sizeof(double));
        if (!deriv2)
            status = -1;
        if (!status) {
            gdft_int_mat(ci->iperi2c, 0, gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                deriv2, d->offs, shs, shs, 0, 3, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            for (int64_t p = 0; p < naux; p++) {
                const int64_t A = aux_atm[p];
                for (int k = 0; k < 3; k++) {
                    const int64_t x = 3 * A + k;
                    for (int64_t q = 0; q < naux; q++) {
                        const float v = -(float)deriv2[(k * naux + p) * naux + q];
                        v2_d[(x * naux + p) * naux + q] += v;
                        v2_d[(x * naux + q) * naux + p] += v;
                    }
                }
            }
        }
        free(dd), free(ds), free(part2), free(deriv2);
    }

    /* 3c 2nd derivatives + 3c 1st derivatives -> B^{Q,(x)}_{ia} (before metric correction). */
    if (!status) {
        const int64_t limit = (16 * 1024 * 1024) / (9 * nn * (int64_t)sizeof(float));
        const int64_t blk_lim = limit > 0 ? limit : 1;
        int64_t *cut = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
        status = !cut;
        if (!status) {
            cut[0] = m->nbas;
            for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > blk_lim)
                    cut[++ncut] = sh;
            for (int64_t b = 0; b < ncut; b++) {
                const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
                if (nb > widest)
                    widest = nb;
            }
        }
        float *first = status ? NULL : malloc((size_t)(3 * nn * widest) * sizeof(float));
        float *same = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(float));
        float *cross = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(float));
        float *wts_b = status ? NULL : malloc((size_t)(nn * widest) * sizeof(float));
        float *keep = status ? NULL : malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(float));
        int64_t *range = status ? NULL : malloc((size_t)(3 * (naux + 1)) * sizeof(int64_t));
        double *part3 = status ? NULL : calloc((size_t)(9 * natm * natm), sizeof(double));
        float *vtot_exp_all = status ? NULL : calloc((size_t)(nxu * ns * nn), sizeof(float));
        float *j_rhs_c = status ? NULL : calloc((size_t)(nxu * naux), sizeof(float));
        float *vresp0_exp_all = !status ? calloc((size_t)(nxu * ns * nn), sizeof(float)) : NULL;
        float *j_rhs_r = !status ? calloc((size_t)(nxu * naux), sizeof(float)) : NULL;
        float *p_resp0_s[2] = { !status ? malloc((size_t)nn * sizeof(float)) : NULL,
            (ns == 2 && !status) ? malloc((size_t)nn * sizeof(float)) : NULL };
        float *p_resp0_sum = !status ? calloc((size_t)nn, sizeof(float)) : NULL;
        double *c_resp0 = !status ? calloc((size_t)naux, sizeof(double)) : NULL;
        const float hyb_ve = (float)ctx->job->func->hyb_x;
        float *pb_aux[2] = { NULL, NULL };
        float *pb_fit[2] = { NULL, NULL };
        float *pb_r_aux[2] = { NULL, NULL }, *pb_r_fit[2] = { NULL, NULL };
        if (!vtot_exp_all || !j_rhs_c || !vresp0_exp_all || !j_rhs_r || !p_resp0_s[0] || !p_resp0_sum || !c_resp0
            || (ns == 2 && !p_resp0_s[1]))
            status = -1;
        if (!status) {
            double *dp = malloc((size_t)nn * sizeof(double));
            if (!dp) status = -1;
            else {
                for (int ss = 0; ss < ns; ss++)
                    for (int64_t e = 0; e < nn; e++) {
                        const float v_e = ctx->p_tot[ss][e] - ctx->p_unrel[ss][e];
                        p_resp0_s[ss][e] = v_e;
                        p_resp0_sum[e] += v_e;
                    }
                for (int64_t e = 0; e < nn; e++) dp[e] = (double)p_resp0_sum[e];
                gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dp, 1, c_resp0, NULL, nthreads);
                free(dp);
            }
        }
        if (!status && hyb_ve != 0.0f) {
            for (int ss = 0; ss < ns; ss++) {
                pb_fit[ss] = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
                pb_aux[ss] = gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
                if (!pb_fit[ss] || !pb_aux[ss]) { status = -1; break; }
                for (int64_t q = 0; q < nfit; q++)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, ctx->p_tot[ss], n, w->dfb + q * nn, n, 0.0f, pb_fit[ss] + q * nn, n);
                if (!d->mf.low) {
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, pb_fit[ss], nn, 0.0f, pb_aux[ss], nn);
                } else {
                    memcpy(pb_aux[ss], pb_fit[ss], (size_t)(nfit * nn) * sizeof(float));
                    gdft_metfac_rx(bl, &d->mf, nn, pb_aux[ss], nthreads);
                }
            }
            for (int ss = 0; ss < ns && !status; ss++) {
                pb_r_fit[ss] = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
                pb_r_aux[ss] = gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
                if (!pb_r_fit[ss] || !pb_r_aux[ss]) { status = -1; break; }
                for (int64_t q = 0; q < nfit; q++)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, p_resp0_s[ss], n, w->dfb + q * nn, n, 0.0f, pb_r_fit[ss] + q * nn, n);
                if (!d->mf.low)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, pb_r_fit[ss], nn, 0.0f, pb_r_aux[ss], nn);
                else {
                    memcpy(pb_r_aux[ss], pb_r_fit[ss], (size_t)(nfit * nn) * sizeof(float));
                    gdft_metfac_rx(bl, &d->mf, nn, pb_r_aux[ss], nthreads);
                }
            }
        }
        float *b_aux_exp[2] = { NULL, NULL };
        for (int s = 0; s < ns && !status; s++)
            if (o[s] > 0 && v[s] > 0) {
                b_aux_exp[s] = gdft_big_alloc((size_t)(nxu * o[s] * naux * v[s]) * sizeof(float));
                if (!b_aux_exp[s])
                    status = -1;
                else
                    memset(b_aux_exp[s], 0, (size_t)(nxu * o[s] * naux * v[s]) * sizeof(float));
            }
        status |= !first || !same || !cross || !wts_b || !keep || !range || !part3;
        void *opt = NULL;
        if (!status) {
            for (int64_t e = 0; e < m->nbas * m->nbas + d->nsh; e++)
                keep[e] = 1.0f;
            ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        }
        for (int64_t b = 0; b < ncut && !status; b++) {
            const int64_t k0 = cut[b], k1 = cut[b + 1];
            const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
            const int64_t *own = aux_atm + b0;
            const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
            const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w2 = gdft_query_work(ci->eri3c_ipip, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w3 = gdft_query_work(ci->eri3c_ipvip, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            memset(first, 0, (size_t)(3 * nn * nb) * sizeof(float));
            gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep, keep, 0.0,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
            memset(same, 0, (size_t)(9 * nn * nb) * sizeof(float));
            gdft_3c_deriv(ci->eri3c_ipip, 0, w2, same, d->offs, ao, aux, 9, n, nb, 0, keep, keep, 0.0,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 1);
            memset(cross, 0, (size_t)(9 * nn * nb) * sizeof(float));
            gdft_3c_deriv(ci->eri3c_ipvip, 0, w3, cross, d->offs, ao, aux, 9, n, nb, 0, keep, keep, 0.0,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 2);
            for (int64_t p = 0; p < nb; p++)
                for (int64_t e = 0; e < nn; e++)
                    wts_b[e * nb + p] = wts[(b0 + p) * nn + e];
            int64_t nr = 0;
            for (int64_t p = 0; p < nb; p++)
                if (!p || own[p] != own[p - 1]) {
                    range[3 * nr] = own[p], range[3 * nr + 1] = p, range[3 * nr + 2] = nb;
                    if (nr)
                        range[3 * nr - 1] = p;
                    nr++;
                }
            const gdft_mark lm = gdft_arena_mark();
            int64_t *lo = gdft_take((size_t)(3 * nr + 1) * sizeof(int64_t));
            if (!lo)
                status = -1;
            else {
                for (int64_t r = 0; r < nr; r++)
                    lo[r] = range[3 * r], lo[nr + r] = range[3 * r + 1], lo[2 * nr + r] = range[3 * r + 2];
                status = gdft_df_hess2(n, nb, natm, nr, nthreads, nuc->fn_atm, lo, lo + nr, lo + 2 * nr, wts_b, same,
                    cross, NULL, NULL, part3);
            }
            gdft_arena_free(lm);
            /* Accumulate J^{(x)}[P_tot_sum] and (if hyb) K^{(x)}[P_tot,s] into vtot_exp_all for block [b0, b0+nb). */
            if (!status) {
                const float hyb = (float)ctx->job->func->hyb_x;
                const float kx_fac = (ns == 1 ? 0.5f : 1.0f) * hyb;
                const int saved_ve = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
                {
                    const gdft_mark tam = gdft_arena_mark();
                    float *mat = gdft_take((size_t)nn * sizeof(float));
                    float *loc_v = gdft_take_zeros((size_t)(nxu * ns * nn) * sizeof(float));
                    float *loc_r = gdft_take_zeros((size_t)(nxu * naux) * sizeof(float));
                    float *loc_vr = vresp0_exp_all ? gdft_take_zeros((size_t)(nxu * ns * nn) * sizeof(float)) : NULL;
                    float *loc_rr = j_rhs_r ? gdft_take_zeros((size_t)(nxu * naux) * sizeof(float)) : NULL;
                    float *t1 = hyb != 0.0f ? gdft_take((size_t)nn * sizeof(float)) : NULL;
                    float *t2 = hyb != 0.0f ? gdft_take((size_t)nn * sizeof(float)) : NULL;
                    float *b0p = hyb != 0.0f ? gdft_take((size_t)(n * n) * sizeof(float)) : NULL;
#pragma omp for schedule(dynamic, 1)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t gp = b0 + p, A_p = own[p];
                        /* Reconstruct (mu nu | gp) in AO for K^{(x)} if hyb != 0 (via R^{-T} B? No, only if !d->mf.low we can use R) */
                        for (int k = 0; k < 3; k++) {
                            const float *h0k = first + k * nn * nb;
                            for (int64_t u = 0; u < ctx->nu; u++) {
                                const int A = ctx->rep_atm[u];
                                float dot_p = 0.0f;
                                const float *restrict pts = ctx->p_tot_sum;
                                for (int64_t mu = 0; mu < n; mu++) {
                                    const int am = nuc->fn_atm[mu] == A;
                                    const int ap = A_p == A;
                                    for (int64_t nu = 0; nu < n; nu++) {
                                        const float val = h0k[(mu * n + nu) * nb + p];
                                        const float val_t = h0k[(nu * n + mu) * nb + p];
                                        float acc = 0.0f;
                                        if (am) acc -= val;
                                        if (nuc->fn_atm[nu] == A) acc -= val_t;
                                        if (ap) acc += val + val_t;
                                        mat[mu * n + nu] = acc;
                                        dot_p += acc * pts[mu * n + nu];
                                    }
                                }
                                const int64_t x = 3 * u + k;
                                loc_r[x * naux + gp] += (float)dot_p;
                                const float cm = (float)ctx->c_mp2[gp];
                                for (int s = 0; s < ns; s++) {
                                    float *dst = loc_v + (x * ns + s) * nn;
                                    for (int64_t e = 0; e < nn; e++)
                                        dst[e] += cm * mat[e];
                                    if (hyb_ve != 0.0f && pb_aux[s]) {
                                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -kx_fac, mat, n, pb_aux[s] + gp * nn, n, 0.0f, t1, n);
                                        for (int64_t a = 0; a < n; a++)
                                            for (int64_t b = 0; b < n; b++)
                                                dst[a * n + b] += t1[a * n + b] + t1[b * n + a];
                                    }
                                }
                                if (loc_vr && loc_rr) {
                                    float dot_r = 0.0f;
                                    const float *restrict m_r = mat, *restrict pr_r = p_resp0_sum;
#pragma omp simd reduction(+ : dot_r)
                                    for (int64_t e = 0; e < nn; e++) dot_r += m_r[e] * pr_r[e];
                                    loc_rr[x * naux + gp] += dot_r;
                                    const float cr = (float)c_resp0[gp];
                                    for (int ss = 0; ss < ns; ss++) {
                                        float *dvr = loc_vr + (x * ns + ss) * nn;
                                        for (int64_t e = 0; e < nn; e++) dvr[e] += cr * mat[e];
                                        if (hyb_ve != 0.0f && pb_r_aux[ss]) {
                                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -kx_fac, mat, n, pb_r_aux[ss] + gp * nn, n, 0.0f, t1, n);
                                            for (int64_t a = 0; a < n; a++)
                                                for (int64_t b = 0; b < n; b++)
                                                    dvr[a * n + b] += t1[a * n + b] + t1[b * n + a];
                                        }
                                    }
                                }
                            }
                        }
                    }
#pragma omp critical
                    {
                        for (int64_t e = 0; e < nxu * ns * nn; e++) vtot_exp_all[e] += loc_v[e];
                        for (int64_t e = 0; e < nxu * naux; e++) j_rhs_c[e] += loc_r[e];
                        if (loc_vr && loc_rr) {
                            for (int64_t e = 0; e < nxu * ns * nn; e++) vresp0_exp_all[e] += loc_vr[e];
                            for (int64_t e = 0; e < nxu * naux; e++) j_rhs_r[e] += loc_rr[e];
                        }
                    }
                    (void)t1; (void)t2; (void)b0p;
                    gdft_arena_free(tam);
                }
                if (bl->set_threads && saved_ve > 0) bl->set_threads(saved_ve);
                (void)kx_fac;
            }
            /* Accumulate (ia | P)^(x) in MO basis for this block [b0, b0 + nb). */
            for (int s = 0; s < ns && !status; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const float *Cs = w->C_f + s * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                float *mat = gdft_take((size_t)nn * sizeof(float)), *tmp = gdft_take((size_t)(os * n) * sizeof(float));
                float *mov = gdft_take((size_t)(os * vs) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        co[mu * os + i] = Cs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                }
                for (int64_t p = 0; p < nb; p++) {
                    const int64_t gp = b0 + p, A_p = own[p];
                    for (int k = 0; k < 3; k++) {
                        const float *h0k = first + k * nn * nb;
                        /* Accumulate by unique atom rep_atm[u] using translational invariance */
                        for (int64_t u = 0; u < ctx->nu; u++) {
                            const int A = ctx->rep_atm[u];
                            int any = (A == A_p);
                            for (int64_t mu = 0; mu < n && !any; mu++)
                                if (nuc->fn_atm[mu] == A)
                                    any = 1;
                            if (!any)
                                continue;
                            memset(mat, 0, (size_t)nn * sizeof(float));
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++) {
                                    const float val = h0k[(mu * n + nu) * nb + p];
                                    const float val_t = h0k[(nu * n + mu) * nb + p];
                                    float acc = 0.0f;
                                    if (nuc->fn_atm[mu] == A)
                                        acc -= val;
                                    if (nuc->fn_atm[nu] == A)
                                        acc -= val_t;
                                    if (A_p == A)
                                        acc += val + val_t;
                                    mat[mu * n + nu] = acc;
                                }
                            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0f, co, os, mat, n, 0.0f, tmp, n);
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0f, tmp, n, cv, vs, 0.0f, mov, vs);
                            const int64_t x = 3 * u + k;
                            for (int64_t i = 0; i < os; i++)
                                memcpy(b_aux_exp[s] + ((x * os + i) * naux + gp) * vs, mov + i * vs,
                                    (size_t)vs * sizeof(float));
                            {
                                float *gn_e = gdft_take((size_t)(os * n) * sizeof(float));
                                float *gv_e = g_aux[s] + gp * os * vs;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv_e, vs, cv, vs, 0.0f, gn_e, n);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0f, mat, n, gn_e, n, 1.0f,
                                    x_occ_exp[s] + x * n * os, os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, mat, n, co, os, 0.0f, tmp, os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, tmp, os, gv_e, vs, 1.0f,
                                    x_vrt_exp[s] + x * n * vs, vs);
                            }
                        }
                    }
                }
                gdft_arena_free(am);
            }
        }
        if (opt)
            ci->opt_del(&opt);
        if (!status) {
            for (int64_t x = 0; x < nx; x++)
                for (int64_t y = 0; y < nx; y++)
                    h_mp2[x * nx + y] += part3[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
            const int sv_he = mp2_blas_single(bl, nthreads > 1);
                /* Transform b_aux_exp -> b_ov_exp and subtract 0.5 * (V^{-1/2} V^(x) V^{-1/2}) * B */
            float *m_x_fit_all = malloc((size_t)(nxu * nfit * naux + 1) * sizeof(float));
            if (!m_x_fit_all)
                status = -1;
            else {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
                for (int64_t x = 0; x < nxu; x++) {
                    const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                    float *m_x_fit = m_x_fit_all + x * nfit * naux;
                    const gdft_mark xam = gdft_arena_mark();
                    if (!d->mf.low) {
                        float *tmp_m = gdft_take((size_t)(naux * nfit + 1) * sizeof(float));
                        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0f, d->mf.rm12, nfit, vx, naux, 0.0f,
                            tmp_m, naux);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5f, tmp_m, naux, d->mf.rm12, nfit,
                            0.0f, m_x_fit, nfit);
                    } else {
                        double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                        for (int64_t p = 0; p < naux; p++) {
                            const double sp = d->mf.scl[p];
                            for (int64_t q = 0; q < naux; q++)
                                dmx[p * naux + q] = -0.5 * sp * (double)vx[p * naux + q] * d->mf.scl[q];
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, naux, 1.0, d->mf.low, naux, dmx, naux);
                        bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, d->mf.low, naux, dmx, naux);
                        for (int64_t e = 0; e < nfit * naux; e++)
                            m_x_fit[e] = (float)dmx[e];
                    }
                    gdft_arena_free(xam);
                }
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s];
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu * os > 1)
                    for (int64_t x = 0; x < nxu; x++) {
                        for (int64_t i = 0; i < os; i++) {
                            const float *m_x_fit = m_x_fit_all + x * nfit * naux;
                            const float *src = b_aux_exp[s] + (x * os + i) * naux * vs;
                            float *dst = b_ov_exp[s] + (x * os + i) * nfit * vs;
                            if (!d->mf.low) {
                                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, vs, naux, 1.0f, d->mf.rm12, nfit, src, vs,
                                    0.0f, dst, vs);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0f, m_x_fit, nfit,
                                    b_ov[s] + i * nfit * vs, vs, 1.0f, dst, vs);
                            } else {
                                const gdft_mark sam = gdft_arena_mark();
                                double *ddst = gdft_take((size_t)(naux * vs) * sizeof(double));
                                for (int64_t p = 0; p < naux; p++)
                                    for (int64_t a = 0; a < vs; a++)
                                        ddst[p * vs + a] = d->mf.scl[p] * (double)src[p * vs + a];
                                bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, vs, 1.0, d->mf.low,
                                    naux, ddst, vs);
                                for (int64_t e = 0; e < nfit * vs; e++)
                                    dst[e] = (float)ddst[e];
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0f, m_x_fit, nfit,
                                    b_ov[s] + i * nfit * vs, vs, 1.0f, dst, vs);
                                gdft_arena_free(sam);
                            }
                        }
                    }
                }
                free(m_x_fit_all);
            }
            /* R^x contribution to x_occ_exp and x_vrt_exp: precompute B^Q * C_o (nfit, n, os) once */
            float *bco_all[2] = { NULL, NULL };
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s];
                const float *Cs = w->C_f + s * n * nmo;
                bco_all[s] = gdft_big_alloc((size_t)(nfit * n * os) * sizeof(float));
                if (bco_all[s]) {
                    float *co0 = malloc((size_t)(n * os) * sizeof(float));
                    if (co0) {
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int64_t i = 0; i < os; i++)
                                co0[mu * os + i] = Cs[mu * nmo + core + i];
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                        for (int64_t p = 0; p < nfit; p++)
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, w->dfb + p * nn, n,
                                co0, os, 0.0f, bco_all[s] + p * n * os, os);
                        free(co0);
                    }
                }
            }
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s], Os = O[s], ov = os * vs;
                    const float *Cs = w->C_f + s * n * nmo;
                    const gdft_mark sam = gdft_arena_mark();
                    float *vg = gdft_take((size_t)(naux * ov) * sizeof(float));
                    float *vgf = gdft_take((size_t)((d->mf.low ? naux : nfit) * ov) * sizeof(float));
                    float *co = gdft_take((size_t)(n * os) * sizeof(float));
                    float *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                    float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                    float *tmp = gdft_take((size_t)(n * os) * sizeof(float));
                    if (vg && vgf) {
                        for (int64_t mu = 0; mu < n; mu++) {
                            for (int64_t i = 0; i < os; i++)
                                co[mu * os + i] = Cs[mu * nmo + core + i];
                            for (int64_t a = 0; a < vs; a++)
                                cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                        }
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ov, naux, -0.5f, vx, naux, g_aux[s], ov, 0.0f,
                            vg, ov);
                        if (!d->mf.low) {
                            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, ov, naux, 1.0f, d->mf.rm12, nfit, vg, ov, 0.0f,
                                vgf, ov);
                        } else {
                            const gdft_mark dam = gdft_arena_mark();
                            const int64_t nb = ov < 512 ? ov : 512;
                            double *dv = gdft_take((size_t)(naux * nb) * sizeof(double));
                            if (dv) {
                                for (int64_t h0 = 0; h0 < ov; h0 += nb) {
                                    const int64_t wid = ov - h0 < nb ? ov - h0 : nb;
                                    for (int64_t p = 0; p < naux; p++) {
                                        const double sc = d->mf.scl[p];
                                        const float *restrict vp = vg + p * ov + h0;
                                        double *restrict dp = dv + p * wid;
                                        for (int64_t e = 0; e < wid; e++)
                                            dp[e] = sc * (double)vp[e];
                                    }
                                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, wid, 1.0,
                                        d->mf.low, naux, dv, wid);
                                    for (int64_t p = 0; p < nfit; p++) {
                                        float *restrict fp = vgf + p * ov + h0;
                                        const double *restrict dp = dv + p * wid;
                                        for (int64_t e = 0; e < wid; e++)
                                            fp[e] = (float)dp[e];
                                    }
                                }
                            }
                            gdft_arena_free(dam);
                        }
                        for (int64_t p = 0; p < nfit; p++) {
                            const float *bp = w->dfb + p * nn;
                            const float *bco_p = bco_all[s] ? bco_all[s] + p * n * os : NULL;
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, vgf + p * ov, vs, cv, vs, 0.0f,
                                gn, n);
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0f, bp, n, gn, n, 1.0f,
                                x_occ_exp[s] + x * n * os, os);
                            if (!bco_p) {
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, bp, n, co, os, 0.0f, tmp, os);
                                bco_p = tmp;
                            }
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, bco_p, os, vgf + p * ov, vs, 1.0f,
                                x_vrt_exp[s] + x * n * vs, vs);
                        }
                    }

                    gdft_arena_free(sam);
                }
            }
            mp2_blas_restore(bl, sv_he);
            for (int s = 0; s < 2; s++)
                gdft_big_free(bco_all[s]);
        }
        for (int s = 0; s < 2; s++)
            gdft_big_free(b_aux_exp[s]);
        if (!status) {
            /* Add sum_P (mu nu | P) [V^-1 (j_rhs_c - V^x c_mp2)]_P = sum_q B^q (R^T (j_rhs_c - V^x c_mp2))_q */
            float *c_mp2_f = malloc((size_t)naux * sizeof(float));
            float *rhs_fit = calloc((size_t)(nxu * naux), sizeof(float));
            float *add_j = malloc((size_t)nn * sizeof(float));
            if (c_mp2_f && rhs_fit && add_j) {
                for (int64_t p = 0; p < naux; p++) c_mp2_f[p] = (float)ctx->c_mp2[p];
                for (int64_t x = 0; x < nxu; x++) {
                    const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                    float *rx = j_rhs_c + x * naux;
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, naux, -1.0f, vx, naux, c_mp2_f, 1, 1.0f, rx, 1);
                }
                if (!d->mf.low) {
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nfit, naux, 1.0f, j_rhs_c, naux, d->mf.rm12, nfit, 0.0f, rhs_fit, naux);
                } else {
                    /* R^T = L^{-1} D (matching w->dfb = R^T (mu nu | P)) */
                    double *dr = malloc((size_t)(naux * nxu) * sizeof(double));
                    if (dr) {
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                dr[p * nxu + x] = d->mf.scl[p] * (double)j_rhs_c[x * naux + p];
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, nxu, 1.0, d->mf.low, naux, dr, nxu);
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                rhs_fit[p * nxu + x] = (float)dr[p * nxu + x];
                        free(dr);
                    }
                }
                for (int64_t x = 0; x < nxu; x++) {
                    memset(add_j, 0, (size_t)nn * sizeof(float));
                    if (!d->mf.low) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, nn, nfit, 1.0f, rhs_fit + x * naux, nfit, w->dfb, nn, 0.0f, add_j, nn);
                    } else {
                        for (int64_t p = 0; p < nfit; p++) {
                            const float cf = rhs_fit[p * nxu + x];
                            const float *bp = w->dfb + p * nn;
                            for (int64_t e = 0; e < nn; e++) add_j[e] += cf * bp[e];
                        }
                    }
                    for (int s = 0; s < ns; s++) {
                        float *dst = vtot_exp_all + (x * ns + s) * nn;
                        for (int64_t e = 0; e < nn; e++) dst[e] += add_j[e];
                    }
                }
            }
            free(c_mp2_f), free(rhs_fit), free(add_j);
        }
        if (!status && hyb_ve != 0.0f) {
            const float kx_fac = (ns == 1 ? 0.5f : 1.0f) * hyb_ve;
            const int saved_hv = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nthreads > 1 && nxu > 1) bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nxu > 1)
            {
            const int64_t q_blk = nfit < 16 ? nfit : 16;
            const gdft_mark ham = gdft_arena_mark();
            float *m_x_fit = gdft_take((size_t)(nfit * nfit) * sizeof(float));
            float *m_pb_blk = gdft_take((size_t)(q_blk * nn) * sizeof(float));
            float *t1 = gdft_take((size_t)nn * sizeof(float));
            if (m_x_fit && m_pb_blk && t1) {
#pragma omp for schedule(dynamic, 1)
                for (int64_t x = 0; x < nxu; x++) {
                    const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                    if (!d->mf.low) {
                        const gdft_mark vam = gdft_arena_mark();
                        float *tmp_v = gdft_take((size_t)(naux * nfit) * sizeof(float));
                        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0f, d->mf.rm12, nfit, vx, naux, 0.0f, tmp_v, naux);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5f, tmp_v, naux, d->mf.rm12, nfit, 0.0f, m_x_fit, nfit);
                        gdft_arena_free(vam);
                    } else {
                        const gdft_mark vam = gdft_arena_mark();
                        double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                        for (int64_t p = 0; p < naux; p++) {
                            const double sp = d->mf.scl[p];
                            for (int64_t q = 0; q < naux; q++)
                                dmx[p * naux + q] = -0.5 * sp * (double)vx[p * naux + q] * d->mf.scl[q];
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, naux, 1.0, d->mf.low, naux, dmx, naux);
                        bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, d->mf.low, naux, dmx, naux);
                        for (int64_t e = 0; e < nfit * nfit; e++)
                            m_x_fit[e] = (float)dmx[e];
                        gdft_arena_free(vam);
                    }
                    for (int ss = 0; ss < ns; ss++) {
                        if (!pb_fit[ss] || !pb_aux[ss]) continue;
                        float *dst = vtot_exp_all + (x * ns + ss) * nn;
                        for (int64_t q0 = 0; q0 < nfit; q0 += q_blk) {
                            const int64_t qw = nfit - q0 < q_blk ? nfit - q0 : q_blk;
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qw, nn, nfit, 1.0f, m_x_fit + q0 * nfit, nfit, pb_fit[ss], nn, 0.0f, m_pb_blk, nn);
                            for (int64_t qq = 0; qq < qw; qq++) {
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -kx_fac, w->dfb + (q0 + qq) * nn, n, m_pb_blk + qq * nn, n, 0.0f, t1, n);
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] += t1[a * n + b] + t1[b * n + a];
                            }
                        }
                    }
                }
            }
            gdft_arena_free(ham);
            }
            if (bl->set_threads && saved_hv > 0 && nthreads > 1 && nxu > 1) bl->set_threads(saved_hv);
        }
        if (!status && vresp0_exp_all) {
            float *c_r_f = malloc((size_t)naux * sizeof(float));
            float *rhs_fit = calloc((size_t)(nxu * naux), sizeof(float));
            float *add_j = malloc((size_t)nn * sizeof(float));
            if (c_r_f && rhs_fit && add_j) {
                for (int64_t p = 0; p < naux; p++) c_r_f[p] = (float)c_resp0[p];
                for (int64_t x = 0; x < nxu; x++)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, naux, -1.0f, v2_d + ctx->u_map[x] * naux * naux, naux, c_r_f, 1, 1.0f, j_rhs_r + x * naux, 1);
                if (!d->mf.low)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nfit, naux, 1.0f, j_rhs_r, naux, d->mf.rm12, nfit, 0.0f, rhs_fit, naux);
                else {
                    double *dr = malloc((size_t)(naux * nxu) * sizeof(double));
                    if (dr) {
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                dr[p * nxu + x] = d->mf.scl[p] * (double)j_rhs_r[x * naux + p];
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, nxu, 1.0, d->mf.low, naux, dr, nxu);
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                rhs_fit[p * nxu + x] = (float)dr[p * nxu + x];
                        free(dr);
                    }
                }
                for (int64_t x = 0; x < nxu; x++) {
                    memset(add_j, 0, (size_t)nn * sizeof(float));
                    if (!d->mf.low)
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, nn, nfit, 1.0f, rhs_fit + x * naux, nfit, w->dfb, nn, 0.0f, add_j, nn);
                    else
                        for (int64_t p = 0; p < nfit; p++) {
                            const float cf = rhs_fit[p * nxu + x];
                            const float *bp = w->dfb + p * nn;
                            for (int64_t e = 0; e < nn; e++) add_j[e] += cf * bp[e];
                        }
                    for (int ss = 0; ss < ns; ss++) {
                        float *dst = vresp0_exp_all + (x * ns + ss) * nn;
                        for (int64_t e = 0; e < nn; e++) dst[e] += add_j[e];
                    }
                }
            }
            free(c_r_f), free(rhs_fit), free(add_j);
            if (hyb_ve != 0.0f && pb_r_fit[0] && pb_r_aux[0]) {
                const float kx_fac = (ns == 1 ? 0.5f : 1.0f) * hyb_ve;
                float *m_x_fit = malloc((size_t)(nfit * nfit) * sizeof(float));
                float *tmp_v = malloc((size_t)(naux * nfit) * sizeof(float));
                float *m_pb = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
                float *t1 = malloc((size_t)nn * sizeof(float));
                if (m_x_fit && tmp_v && m_pb && t1) {
                    for (int64_t x = 0; x < nxu; x++) {
                        const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                        for (int ss = 0; ss < ns; ss++) {
                            if (!d->mf.low) {
                                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0f, d->mf.rm12, nfit, vx, naux, 0.0f, tmp_v, naux);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5f, tmp_v, naux, d->mf.rm12, nfit, 0.0f, m_x_fit, nfit);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nn, nfit, 1.0f, m_x_fit, nfit, pb_r_fit[ss], nn, 0.0f, m_pb, nn);
                            } else {
                                const gdft_mark dam = gdft_arena_mark();
                                double *dm = gdft_take((size_t)(naux * nn) * sizeof(double));
                                double *dvx = gdft_take((size_t)(naux * naux) * sizeof(double));
                                double *dpb = gdft_take((size_t)(naux * nn) * sizeof(double));
                                if (dm && dvx && dpb) {
                                    for (int64_t e = 0; e < naux * naux; e++) dvx[e] = (double)vx[e];
                                    for (int64_t e = 0; e < naux * nn; e++) dpb[e] = (double)pb_r_aux[ss][e];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, naux, -0.5, dvx, naux, dpb, nn, 0.0, dm, nn);
                                    for (int64_t p = 0; p < naux; p++)
                                        for (int64_t e = 0; e < nn; e++) dm[p * nn + e] *= d->mf.scl[p];
                                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, nn, 1.0, d->mf.low, naux, dm, nn);
                                    for (int64_t e = 0; e < nfit * nn; e++) m_pb[e] = (float)dm[e];
                                }
                                gdft_arena_free(dam);
                            }
                            float *dst = vresp0_exp_all + (x * ns + ss) * nn;
                            for (int64_t q = 0; q < nfit; q++) {
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -kx_fac, w->dfb + q * nn, n, m_pb + q * nn, n, 0.0f, t1, n);
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] += t1[a * n + b] + t1[b * n + a];
                            }
                        }
                    }
                }
                free(m_x_fit), free(tmp_v), gdft_big_free(m_pb), free(t1);
            }
        }
        for (int ss = 0; ss < 2; ss++) { gdft_big_free(pb_fit[ss]); gdft_big_free(pb_aux[ss]); gdft_big_free(pb_r_fit[ss]); gdft_big_free(pb_r_aux[ss]); }
        if (!status && ctx->job->func->is_dft && ctx->grid) {
            const float eps_xc = 1e-2f, inv2e = 0.5f / eps_xc;
            float *d_p = malloc((size_t)(ns * nn) * sizeof(float));
            float *d_m = malloc((size_t)(ns * nn) * sizeof(float));
            float *h_0 = malloc((size_t)(9 * natm * natm) * sizeof(float));
            float *h_p = malloc((size_t)(9 * natm * natm) * sizeof(float));
            float *h_m = malloc((size_t)(9 * natm * natm) * sizeof(float));
            float *v_0 = malloc((size_t)(ns * nx * nn) * sizeof(float));
            float *v_p = malloc((size_t)(ns * nx * nn) * sizeof(float));
            float *v_m = malloc((size_t)(ns * nx * nn) * sizeof(float));
            float *fxc_p = calloc((size_t)(ns * nx * nn), sizeof(float));
            if (!d_p || !d_m || !h_0 || !h_p || !h_m || !v_0 || !v_p || !v_m || !fxc_p)
                status = -1;
            else {
                const float *dscf = ns == 1 ? w->D_f : w->Ds_f;
                status = mp2_hess_xc_nuc(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, dscf, h_0, v_0);
                for (int s = 0; s < ns && !status; s++)
                    for (int64_t e = 0; e < nn; e++) {
                        d_p[s * nn + e] = dscf[s * nn + e] + eps_xc * ctx->p_tot[s][e];
                        d_m[s * nn + e] = dscf[s * nn + e] - eps_xc * ctx->p_tot[s][e];
                    }
                if (!status) status = mp2_hess_xc_nuc(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, d_p, h_p, v_p);
                if (!status) status = mp2_hess_xc_nuc(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, d_m, h_m, v_m);
                if (!status) {
                    for (int64_t x = 0; x < nx; x++)
                        for (int64_t y = 0; y < nx; y++) {
                            const int64_t idx = (((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3;
                            h_mp2[x * nx + y] += (double)inv2e * ((double)h_p[idx] - (double)h_m[idx]);
                        }
                    for (int64_t e = 0; e < ns * nx * nn; e++)
                        fxc_p[e] = inv2e * (v_p[e] - v_m[e]);
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        const int64_t y = ctx->u_map[xu];
                        for (int s = 0; s < ns; s++) {
                            float *dst = vtot_exp_all + (xu * ns + s) * nn;
                            const float *src = fxc_p + (s * nx + y) * nn;
                            for (int64_t e = 0; e < nn; e++) dst[e] += src[e];
                        }
                    }
                    ctx->vxc_exp_d = v_0;
                    ctx->fxc_ptot_exp = fxc_p;
                    v_0 = NULL; fxc_p = NULL;
                }
                if (!status && vresp0_exp_all) {
                    for (int s = 0; s < ns; s++)
                        for (int64_t e = 0; e < nn; e++) {
                            d_p[s * nn + e] = dscf[s * nn + e] + eps_xc * p_resp0_s[s][e];
                            d_m[s * nn + e] = dscf[s * nn + e] - eps_xc * p_resp0_s[s][e];
                        }
                    status = mp2_hess_xc_nuc(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, d_p, h_p, v_p);
                    if (!status) status = mp2_hess_xc_nuc(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, d_m, h_m, v_m);
                    if (!status) {
                        for (int64_t xu = 0; xu < nxu; xu++) {
                            const int64_t y = ctx->u_map[xu];
                            for (int s = 0; s < ns; s++) {
                                float *dst = vresp0_exp_all + (xu * ns + s) * nn;
                                const float *vp = v_p + (s * nx + y) * nn, *vm = v_m + (s * nx + y) * nn;
                                for (int64_t e = 0; e < nn; e++) dst[e] += inv2e * (vp[e] - vm[e]);
                            }
                        }
                    }
                }
            }
            free(d_p), free(d_m), free(h_0), free(h_p), free(h_m), free(v_0), free(v_p), free(v_m), free(fxc_p);
        }
        ctx->vtot_exp_all = vtot_exp_all;
        ctx->vresp0_exp_all = vresp0_exp_all;
        free(j_rhs_c), free(j_rhs_r), free(p_resp0_s[0]), free(p_resp0_s[1]), free(p_resp0_sum), free(c_resp0);
        free(first), free(same), free(cross), free(wts_b), free(keep), free(range), free(part3), free(cut);
    }


    if (!status) {
        ctx->h_mp2 = h_mp2, ctx->h_d = h_d, ctx->v2_d = v2_d, ctx->aux_atm = aux_atm;
        for (int s = 0; s < 2; s++)
            ctx->g_aux[s] = g_aux[s], ctx->b_ov_exp[s] = b_ov_exp[s], ctx->x_occ_exp[s] = x_occ_exp[s], ctx->x_vrt_exp[s] = x_vrt_exp[s];
        return 0;
    }
    free(h_mp2), free(h_d), free(v2_d), free(aux_atm);
    for (int s = 0; s < 2; s++)
        gdft_big_free(g_aux[s]), gdft_big_free(b_ov_exp[s]), free(x_occ_exp[s]), free(x_vrt_exp[s]);
    return -1;
}

static int mp2_hess_resp(mp2_hess_ctx *ctx) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off;
    float *const *b_ov = ctx->b_ov, *const *gamma = ctx->gamma;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi;
    float *const *p_unrel = ctx->p_unrel, *const *v_unrel = ctx->v_unrel, *const *p_tot = ctx->p_tot;
    float *const *b_ov_exp = ctx->b_ov_exp, *const *x_occ_exp = ctx->x_occ_exp, *const *x_vrt_exp = ctx->x_vrt_exp;
    const float *z_sol = ctx->z_sol, *xc_map = ctx->xc_map;
    int status = 0;
    /* 5. Loop over x in [0, nx): compute B^{Q,x}_{ia}, gamma_x, p_oo_x, p_vv_x, p_unrel_x, and Z-vector RHS_Z^x. */
    float *rhs_z = calloc((size_t)(nxu * dim + 1), sizeof(float));
    float *z_d = calloc((size_t)(nxu * dim + 1), sizeof(float));
    float *p_tot_x_sum = calloc((size_t)(nxu * nn), sizeof(float)), *p_tot_x_s = calloc((size_t)(nxu * ns * nn), sizeof(float));
    float *w_mp2_x = calloc((size_t)(nxu * nn), sizeof(float));
    float *gamma_x_all[2] = { NULL, NULL };
    float *m_fit_x_all = calloc((size_t)(nxu * nfit * nfit), sizeof(float));
    float *c_mp2_x_all = calloc((size_t)(nxu * naux), sizeof(float));
    float *c_scf_x_all = calloc((size_t)(nxu * naux), sizeof(float));
    float *d_scf_x_all = calloc((size_t)(nxu * nn), sizeof(float));
    status |= !rhs_z || !z_d || !p_tot_x_sum || !p_tot_x_s || !w_mp2_x || !m_fit_x_all || !c_mp2_x_all || !c_scf_x_all || !d_scf_x_all;
    for (int s = 0; s < ns && !status; s++)
        if (o[s] > 0 && v[s] > 0) {
            gamma_x_all[s] = gdft_big_alloc((size_t)(nxu * o[s] * nfit * v[s]) * sizeof(float));
            if (!gamma_x_all[s])
                status = -1;
            else
                memset(gamma_x_all[s], 0, (size_t)(nxu * o[s] * nfit * v[s]) * sizeof(float));
        }

    /* Per-x storage for p_unrel_x, p_oo_full_x, p_vv_x, y_pi_x, y_pa_x, cx_all */
    float *p_unrel_x_all = status ? NULL : calloc((size_t)(nxu * ns * nn), sizeof(float));
    float *cx_all = status ? NULL : malloc((size_t)(nxu * ns * n * nmo) * sizeof(float));
    float *p_oo_full_x_all = status ? NULL : calloc((size_t)(nxu * ns * O[0] * O[0] + 1), sizeof(float));
    float *p_vv_x_all = status ? NULL : calloc((size_t)(nxu * ns * (v[0] > v[1] ? v[0] : v[1]) * (v[0] > v[1] ? v[0] : v[1]) + 1), sizeof(float));
    float *y_pi_x_all = status ? NULL : calloc((size_t)(nxu * ns * nmo * (o[0] > o[1] ? o[0] : o[1]) + 1), sizeof(float));
    float *y_pa_x_all = status ? NULL : calloc((size_t)(nxu * ns * nmo * (v[0] > v[1] ? v[0] : v[1]) + 1), sizeof(float));
    const int64_t o_max = O[0] > O[1] ? O[0] : O[1], v_max = v[0] > v[1] ? v[0] : v[1], oa_max = o[0] > o[1] ? o[0] : o[1];
    status |= !p_unrel_x_all || !cx_all || !p_oo_full_x_all || !p_vv_x_all || !y_pi_x_all || !y_pa_x_all;

    const int sv_hr = mp2_blas_single(bl, nthreads > 1);
    /* Precompute AO density derivative d_scf_x_all for all x */
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        for (int s = 0; s < ns; s++) {
            const float *Cs = w->C_f + s * n * nmo;
            const float *ux = nuc->u_mo + (s * nx + ctx->u_map[x]) * nmo * nmo;
            float *Cxs = cx_all + (x * ns + s) * n * nmo;
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0f, Cs, nmo, ux, nmo, 0.0f, Cxs, nmo);
            if (O[s] > 0) {
                const gdft_mark am = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * O[s]) * sizeof(float));
                float *cxo = gdft_take((size_t)(n * O[s]) * sizeof(float));
                float *ds = gdft_take((size_t)nn * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * O[s], Cs + mu * nmo, (size_t)O[s] * sizeof(float));
                    memcpy(cxo + mu * O[s], Cxs + mu * nmo, (size_t)O[s] * sizeof(float));
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O[s], 1.0f, cxo, O[s], co, O[s], 0.0f, ds, n);
                const float fac = ns == 1 ? 2.0f : 1.0f;
                float *dst = d_scf_x_all + x * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] += fac * (ds[a * n + b] + ds[b * n + a]);
                gdft_arena_free(am);
            }
        }
    }

    /* Unperturbed CPHF response density P_resp(Z) in AO basis for A^x Z */
    float *p_resp0[2] = { NULL, NULL }, *v_resp0[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++) {
        p_resp0[s] = calloc((size_t)nn, sizeof(float));
        v_resp0[s] = calloc((size_t)nn, sizeof(float));
        if (!p_resp0[s] || !v_resp0[s])
            status = -1;
        else
            for (int64_t e = 0; e < nn; e++)
                p_resp0[s][e] = p_tot[s][e] - p_unrel[s][e];
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const float *const *)p_resp0, xc_map, v_resp0);

    float *poox_all = status ? NULL : calloc((size_t)(nxu * ns * oa_max * oa_max + 1), sizeof(float));
    float *vunrx_all = status ? NULL : calloc((size_t)(nxu * ns * nn), sizeof(float));
    float *lx_all = status ? NULL : calloc((size_t)(nxu * (dim + 1)), sizeof(float));
    status |= !poox_all || !vunrx_all || !lx_all;

    /* 5a. Add MO-response contribution into b_ov_exp[s] in-place so b_ov_exp[s] holds full B^{Q,x}_{ia}. */
    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const float *Cs = w->C_f + s * n * nmo;
        const gdft_mark am5 = gdft_arena_mark();
        float *co_0 = gdft_take((size_t)(n * os) * sizeof(float)), *cv_0 = gdft_take((size_t)(n * vs) * sizeof(float));
        float *cxo_all = gdft_take((size_t)(nxu * n * os) * sizeof(float));
        float *cxv_all = gdft_take((size_t)(nxu * n * vs) * sizeof(float));
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < os; i++)
                co_0[mu * os + i] = Cs[mu * nmo + core + i];
            for (int64_t a = 0; a < vs; a++)
                cv_0[mu * vs + a] = Cs[mu * nmo + Os + a];
        }
        for (int64_t x = 0; x < nxu; x++) {
            const float *Cxs = cx_all + (x * ns + s) * n * nmo;
            float *cxo = cxo_all + x * n * os, *cxv = cxv_all + x * n * vs;
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
            }
        }
        const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tm = gdft_arena_mark();
            float *bp_cv = gdft_take((size_t)(n * vs) * sizeof(float));
            float *co_bp = gdft_take((size_t)(os * n) * sizeof(float));
            float *bv = gdft_take((size_t)(os * vs) * sizeof(float));
#pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < nfit; p++) {
                const float *bp = w->dfb + p * nn;
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, n, 1.0f, bp, n, cv_0, vs, 0.0f, bp_cv, vs);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0f, co_0, os, bp, n, 0.0f, co_bp, n);
                for (int64_t x = 0; x < nxu; x++) {
                    const float *cxo = cxo_all + x * n * os;
                    const float *cxv = cxv_all + x * n * vs;
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, os, vs, n, 1.0f, cxo, os, bp_cv, vs, 0.0f, bv, vs);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0f, co_bp, n, cxv, vs, 1.0f, bv, vs);
                    float *dst = b_ov_exp[s] + x * os * nfit * vs + p * vs;
                    for (int64_t i = 0; i < os; i++) {
                        float *restrict d_row = dst + i * nfit * vs;
                        const float *restrict b_row = bv + i * vs;
#pragma omp simd
                        for (int64_t a = 0; a < vs; a++)
                            d_row[a] += b_row[a];
                    }
                }
            }
            gdft_arena_free(tm);
        }
        mp2_blas_restore(bl, saved);
        gdft_arena_free(am5);
    }

    /* 5b. Batched MP2 1-PDM & 3-index 2-PDM response. */
    if (!status && ns == 1 && o[0] > 0 && v[0] > 0) {
        float *a_oo_all = calloc((size_t)(nxu * o[0] * o[0] + 1), sizeof(float));
        float *a_vv_all = calloc((size_t)(nxu * v[0] * v[0] + 1), sizeof(float));
        const float *Cs = w->C_f;
        int has_deg = 0;
        for (int64_t p = core; p < O[0]; p++)
            for (int64_t q = p + 1; q < O[0]; q++)
                if (fabs(w->eps[p] - w->eps[q]) < 1e-3) has_deg = 1;
        for (int64_t p = O[0]; p < nmo; p++)
            for (int64_t q = p + 1; q < nmo; q++)
                if (fabs(w->eps[p] - w->eps[q]) < 1e-3) has_deg = 1;
        if (has_deg && a_oo_all && a_vv_all) {
            for (int64_t x = 0; x < nxu; x++) {
                float *tmp_m = malloc((size_t)(nmo * n) * sizeof(float));
                float *fmo = malloc((size_t)(nmo * nmo) * sizeof(float));
                float *smo = malloc((size_t)(nmo * nmo) * sizeof(float));
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0f, Cs, nmo, nuc->fock_d + ctx->u_map[x] * nn, n, 0.0f, tmp_m, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0f, tmp_m, n, Cs, nmo, 0.0f, fmo, nmo);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0f, Cs, nmo, nuc->ovlp_d + ctx->u_map[x] * nn, n, 0.0f, tmp_m, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0f, tmp_m, n, Cs, nmo, 0.0f, smo, nmo);
                for (int64_t i = 0; i < o[0]; i++)
                    for (int64_t k = 0; k < o[0]; k++)
                        if (i != k && fabs(w->eps[core + i] - w->eps[core + k]) < 1e-3)
                            a_oo_all[(x * o[0] + i) * o[0] + k] = 0.5f * (fmo[(core+i)*nmo+(core+k)] + fmo[(core+k)*nmo+(core+i)])
                                - 0.5f * (float)(w->eps[core+i] + w->eps[core+k]) * 0.5f * (smo[(core+i)*nmo+(core+k)] + smo[(core+k)*nmo+(core+i)]);
                for (int64_t a = 0; a < v[0]; a++)
                    for (int64_t c = 0; c < v[0]; c++)
                        if (a != c && fabs(w->eps[O[0] + a] - w->eps[O[0] + c]) < 1e-3)
                            a_vv_all[(x * v[0] + a) * v[0] + c] = 0.5f * (fmo[(O[0]+a)*nmo+(O[0]+c)] + fmo[(O[0]+c)*nmo+(O[0]+a)])
                                - 0.5f * (float)(w->eps[O[0]+a] + w->eps[O[0]+c]) * 0.5f * (smo[(O[0]+a)*nmo+(O[0]+c)] + smo[(O[0]+c)*nmo+(O[0]+a)]);
                free(tmp_m), free(fmo), free(smo);
            }
        }
        float *eps_d_u = malloc((size_t)(nxu * nmo) * sizeof(float));
        if (!eps_d_u) status = -1;
        else {
            for (int64_t xu = 0; xu < nxu; xu++)
                memcpy(eps_d_u + xu * nmo, nuc->eps_d + ctx->u_map[xu] * nmo, (size_t)nmo * sizeof(float));
            status = mp2_pdm_rmp2_deriv_batch(bl, nfit, core, o[0], v[0], nxu, nmo, w->eps, eps_d_u,
                b_ov[0], b_ov_exp[0], has_deg ? a_oo_all : NULL, has_deg ? a_vv_all : NULL, poox_all, p_vv_x_all, gamma_x_all[0], nthreads);
            free(eps_d_u);
        }
        if (has_deg) { ctx->a_oo_all = a_oo_all; ctx->a_vv_all = a_vv_all; }
        else { free(a_oo_all), free(a_vv_all); }
    }

    if (!status && ns == 2) {
        int par_err = 0;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) reduction(| : par_err) if (nthreads > 1 && nxu > 1)
        for (int64_t x = 0; x < nxu; x++) {
            const float *b_ov_x[2] = {
                (o[0] > 0 && v[0] > 0) ? b_ov_exp[0] + x * o[0] * nfit * v[0] : NULL,
                (o[1] > 0 && v[1] > 0) ? b_ov_exp[1] + x * o[1] * nfit * v[1] : NULL
            };
            float *gx[2] = {
                (o[0] > 0 && v[0] > 0) ? gamma_x_all[0] + x * o[0] * nfit * v[0] : NULL,
                (o[1] > 0 && v[1] > 0) ? gamma_x_all[1] + x * o[1] * nfit * v[1] : NULL
            };
            float *poox[2] = { poox_all + (x * ns) * oa_max * oa_max, poox_all + (x * ns + 1) * oa_max * oa_max };
            float *pvvx[2] = { p_vv_x_all + (x * ns) * v_max * v_max, p_vv_x_all + (x * ns + 1) * v_max * v_max };
            const float *eps_x[2] = { nuc->eps_d + ctx->u_map[x] * nmo, nuc->eps_d + (nx + ctx->u_map[x]) * nmo };
            if (mp2_pdm_ump2_deriv(bl, n, nfit, core, o, v, w->eps, eps_x,
                    (const float *const *)b_ov, b_ov_x, poox, pvvx, gx, nxu > 1 ? 1 : nthreads))
                par_err = 1;
        }
        if (par_err)
            status = -1;
    }

    if (!status) {
        const int64_t m_tiles = (nthreads > nxu && nxu > 0) ? (nthreads + nxu - 1) / nxu : 1;
        const int64_t r_tile = (nfit + m_tiles - 1) / m_tiles;
        const int64_t nr_blk = r_tile > 0 ? (nfit + r_tile - 1) / r_tile : 1;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu * nr_blk > 1)
        for (int64_t x = 0; x < nxu; x++) {
            for (int64_t br = 0; br < nr_blk; br++) {
                const int64_t r0 = br * r_tile;
                const int64_t nr = nfit - r0 < r_tile ? nfit - r0 : r_tile;
                if (nr <= 0)
                    continue;
                float *mfx = m_fit_x_all + x * nfit * nfit;
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const float *b_ov_xs = b_ov_exp[s] + x * o[s] * nfit * v[s];
                    const float *gxs = gamma_x_all[s] + x * o[s] * nfit * v[s];
                    for (int64_t i = 0; i < o[s]; i++) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0f,
                            gxs + i * nfit * v[s] + r0 * v[s], v[s],
                            b_ov[s] + i * nfit * v[s], v[s], 1.0f, mfx + r0 * nfit, nfit);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0f,
                            gamma[s] + i * nfit * v[s] + r0 * v[s], v[s],
                            b_ov_xs + i * nfit * v[s], v[s], 1.0f, mfx + r0 * nfit, nfit);
                    }
                }
            }
        }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
        for (int64_t x = 0; x < nxu; x++) {
            float *mfx = m_fit_x_all + x * nfit * nfit;
            for (int64_t p = 0; p < nfit; p++)
                for (int64_t q = p + 1; q < nfit; q++) {
                    const float avg = 0.5f * (mfx[p * nfit + q] + mfx[q * nfit + p]);
                    mfx[p * nfit + q] = avg, mfx[q * nfit + p] = avg;
                }
        }
    }

    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const float *Cs = w->C_f + s * n * nmo;
        float *co = malloc((size_t)(n * os) * sizeof(float));
        float *cv = malloc((size_t)(n * vs) * sizeof(float));
        float *cxo_all = malloc((size_t)(nxu * n * os) * sizeof(float));
        float *cxv_all = malloc((size_t)(nxu * n * vs) * sizeof(float));
        float *xo_0 = calloc((size_t)(n * os), sizeof(float));
        float *xv_0 = calloc((size_t)(n * vs), sizeof(float));
        float *bko_all = gdft_big_alloc((size_t)(nfit * n * os) * sizeof(float));
        const int64_t p_tiles_raw = (nthreads > nxu && nxu > 0) ? (nthreads + nxu - 1) / nxu : 1;
        const int64_t p_tiles = p_tiles_raw > 4 ? 4 : p_tiles_raw;
        float *xo_x_all = calloc((size_t)(nxu * n * os), sizeof(float));
        float *xv_x_all = calloc((size_t)(nxu * n * vs), sizeof(float));
        float *xo_x_tmp = p_tiles > 1 ? calloc((size_t)(p_tiles * nxu * n * os), sizeof(float)) : xo_x_all;
        float *xv_x_tmp = p_tiles > 1 ? calloc((size_t)(p_tiles * nxu * n * vs), sizeof(float)) : xv_x_all;
        if (!co || !cv || !cxo_all || !cxv_all || !xo_0 || !xv_0 || !bko_all || !xo_x_all || !xv_x_all || !xo_x_tmp || !xv_x_tmp) {
            status = -1;
        } else {
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            for (int64_t x = 0; x < nxu; x++) {
                const float *Cxs = cx_all + (x * ns + s) * n * nmo;
                float *cxo = cxo_all + x * n * os, *cxv = cxv_all + x * n * vs;
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                }
            }
            /* Precompute bko_all, xo_0, xv_0 once across all nthreads (single pass over w->dfb). */
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tm = gdft_arena_mark();
                float *gv0 = gdft_take((size_t)(os * vs) * sizeof(float));
                float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                float *xo_loc = gdft_take_zeros((size_t)(n * os) * sizeof(float));
                float *xv_loc = gdft_take_zeros((size_t)(n * vs) * sizeof(float));
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < nfit; p++) {
                    const float *bp = w->dfb + p * nn;
                    float *bko = bko_all + p * n * os;
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv0, vs, cv, vs, 0.0f, gn, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0f, bp, n, gn, n, 1.0f, xo_loc, os);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, bp, n, co, os, 0.0f, bko, os);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, bko, os, gv0, vs, 1.0f, xv_loc, vs);
                }
#pragma omp critical
                {
                    for (int64_t e = 0; e < n * os; e++)
                        xo_0[e] += xo_loc[e];
                    for (int64_t e = 0; e < n * vs; e++)
                        xv_0[e] += xv_loc[e];
                }
                gdft_arena_free(tm);
            }
            /* Compute xo_x_all and xv_x_all in parallel over (x, p_tile) saturating all nthreads. */
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu * p_tiles > 1)
            for (int64_t x = 0; x < nxu; x++) {
                for (int64_t pt = 0; pt < p_tiles; pt++) {
                    const int64_t p0 = (nfit * pt) / p_tiles;
                    const int64_t p1 = (nfit * (pt + 1)) / p_tiles;
                    if (p1 <= p0)
                        continue;
                    const gdft_mark tm = gdft_arena_mark();
                    float *gv0 = gdft_take((size_t)(os * vs) * sizeof(float));
                    float *gvx = gdft_take((size_t)(os * vs) * sizeof(float));
                    float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                    float *bkxo = gdft_take((size_t)(n * os) * sizeof(float));
                    const float *cxo = cxo_all + x * n * os;
                    const float *cxv = cxv_all + x * n * vs;
                    const float *gx_s = gamma_x_all[s] + x * os * nfit * vs;
                    float *xo_x = xo_x_tmp + (pt * nxu + x) * n * os;
                    float *xv_x = xv_x_tmp + (pt * nxu + x) * n * vs;
                    for (int64_t p = p0; p < p1; p++) {
                        const float *bp = w->dfb + p * nn;
                        const float *bko = bko_all + p * n * os;
                        for (int64_t i = 0; i < os; i++) {
                            memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                            memcpy(gvx + i * vs, gx_s + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                        }
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gvx, vs, cv, vs, 0.0f, gn, n);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv0, vs, cxv, vs, 1.0f, gn, n);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0f, bp, n, gn, n, 1.0f, xo_x, os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0f, bp, n, cxo, os, 0.0f, bkxo, os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, bkxo, os, gv0, vs, 1.0f, xv_x, vs);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0f, bko, os, gvx, vs, 1.0f, xv_x, vs);
                    }
                    gdft_arena_free(tm);
                }
            }
            if (p_tiles > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                for (int64_t x = 0; x < nxu; x++) {
                    float *xo_x = xo_x_all + x * n * os;
                    float *xv_x = xv_x_all + x * n * vs;
                    for (int64_t pt = 0; pt < p_tiles; pt++) {
                        const float *xo_t = xo_x_tmp + (pt * nxu + x) * n * os;
                        const float *xv_t = xv_x_tmp + (pt * nxu + x) * n * vs;
                        for (int64_t e = 0; e < n * os; e++)
                            xo_x[e] += xo_t[e];
                        for (int64_t e = 0; e < n * vs; e++)
                            xv_x[e] += xv_t[e];
                    }
                }
            }
            /* Transform to MO Lagrangian and backtransform P_unrel^x. */
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const float *Cxs = cx_all + (x * ns + s) * n * nmo;
                const float *xo_x = xo_x_all + x * n * os;
                const float *xv_x = xv_x_all + x * n * vs;
                const float *cxv = cxv_all + x * n * vs;
                float *poox = poox_all + (x * ns + s) * oa_max * oa_max;
                float *pvvx = p_vv_x_all + (x * ns + s) * v_max * v_max;
                float *ypix = y_pi_x_all + (x * ns + s) * nmo * oa_max;
                float *ypax = y_pa_x_all + (x * ns + s) * nmo * v_max;
                float *poofx = p_oo_full_x_all + (x * ns + s) * o_max * o_max;
                float *punrx = p_unrel_x_all + (x * ns + s) * nn;
                float *lx = lx_all + x * (dim + 1);
                const float *eps_x = nuc->eps_d + (s * nx + ctx->u_map[x]) * nmo;
                const gdft_mark am = gdft_arena_mark();
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0f, Cs, nmo, xo_x, os, 0.0f, ypix, os);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0f, Cs, nmo, x_occ_exp[s] + x * n * os, os, 1.0f,
                    ypix, os);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0f, Cxs, nmo, xo_0, os, 1.0f, ypix, os);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0f, Cs, nmo, xv_x, vs, 0.0f, ypax, vs);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0f, Cs, nmo, x_vrt_exp[s] + x * n * vs, vs, 1.0f,
                    ypax, vs);
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0f, Cxs, nmo, xv_0, vs, 1.0f, ypax, vs);
                for (int64_t m_idx = 0; m_idx < core; m_idx++) {
                    const float em = (float)w->eps[s * n + m_idx], emx = eps_x[m_idx];
                    for (int64_t a = 0; a < vs; a++)
                        lx[off[s] + m_idx * vs + a] = -ypax[m_idx * vs + a];
                    for (int64_t i = 0; i < os; i++) {
                        const float den = 2.0f * ((float)w->eps[s * n + core + i] - em);
                        const float denx = 2.0f * (eps_x[core + i] - emx);
                        const float p0 = y_pi[s][m_idx * os + i] / den;
                        const float px = (ypix[m_idx * os + i] - p0 * denx) / den;
                        poofx[m_idx * Os + (core + i)] = px;
                        poofx[(core + i) * Os + m_idx] = px;
                    }
                }
                for (int64_t i = 0; i < os; i++) {
                    for (int64_t j = 0; j < os; j++)
                        poofx[(core + i) * Os + (core + j)] = poox[i * os + j];
                    for (int64_t a = 0; a < vs; a++)
                        lx[off[s] + (core + i) * vs + a] = ypix[(Os + a) * os + i] - ypax[(core + i) * vs + a];
                }
                float *co_f = gdft_take((size_t)(n * Os) * sizeof(float));
                float *cxo_f = gdft_take((size_t)(n * Os) * sizeof(float));
                float *tmp = gdft_take((size_t)(n * nmo) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co_f + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cxo_f + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, co_f, Os, poofx, Os, 0.0f, tmp, Os);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, co_f, Os, 0.0f, punrx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, cxo_f, Os, p_oo_full[s], Os, 0.0f, tmp, Os);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, co_f, Os, 1.0f, punrx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, co_f, Os, p_oo_full[s], Os, 0.0f, tmp, Os);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, cxo_f, Os, 1.0f, punrx, n);

                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, pvvx, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, punrx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cxv, vs, p_vv[s], vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, punrx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, p_vv[s], vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cxv, vs, 1.0f, punrx, n);
                if (Os > 0 && vs > 0) {
                    float *resp = gdft_take((size_t)nn * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, cxo_f, Os, z_sol + off[s], vs, 0.0f, tmp, vs);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, resp, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co_f, Os, z_sol + off[s], vs, 0.0f, tmp, vs);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cxv, vs, 1.0f, resp, n);
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            punrx[a * n + b] += resp[a * n + b] + resp[b * n + a];
                }
                gdft_arena_free(am);
            }
        }
        if (p_tiles > 1) {
            free(xo_x_tmp);
            free(xv_x_tmp);
        }
        free(xo_x_all);
        free(xv_x_all);
        gdft_big_free(bko_all);
        free(xo_0);
        free(xv_0);
        free(co);
        free(cv);
        free(cxo_all);
        free(cxv_all);
    }
    /* Fused Fock response: p_unrel_x_all already holds P_unrel^x + P_resp0^x, and for ns==1
     * A^x Z needs 2*F[P_resp0^x], so add a second copy of P_resp0^x into p_fock_in for one batch. */
    if (!status) {
        float *p_fock_in = ns == 1 ? malloc((size_t)(nxu * ns * nn) * sizeof(float)) : NULL;
        if (ns == 1 && !p_fock_in)
            status = -1;
        else if (ns == 1) {
            memcpy(p_fock_in, p_unrel_x_all, (size_t)(nxu * nn) * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const int64_t Os = O[0], vs = v[0];
                if (Os <= 0 || vs <= 0)
                    continue;
                const float *Cs = w->C_f, *Cxs = cx_all + x * n * nmo;
                const gdft_mark tm = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * Os) * sizeof(float));
                float *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                float *cxo = gdft_take((size_t)(n * Os) * sizeof(float));
                float *cxv = gdft_take((size_t)(n * vs) * sizeof(float));
                float *tmp = gdft_take((size_t)(n * vs) * sizeof(float));
                float *resp = gdft_take_zeros((size_t)nn * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
                    memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(float));
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, cxo, Os, z_sol, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, resp, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, z_sol, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cxv, vs, 1.0f, resp, n);
                float *dst = p_fock_in + x * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] += resp[a * n + b] + resp[b * n + a];
                gdft_arena_free(tm);
            }
        }
        if (!status)
            status = mp2_fock_resp_batch(w, job, m, grid, nxu, p_fock_in ? p_fock_in : p_unrel_x_all, xc_map, vunrx_all);
        free(p_fock_in);
    }
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        const float *lx = lx_all + x * (dim + 1);
        const float *vunrx[2] = { vunrx_all + (x * ns) * nn, ns == 2 ? vunrx_all + (x * ns + 1) * nn : NULL };
        const float *eps_x[2] = { nuc->eps_d + ctx->u_map[x] * nmo, ns == 2 ? nuc->eps_d + (nx + ctx->u_map[x]) * nmo : NULL };
        for (int s = 0; s < ns; s++) {
            if (!O[s] || !v[s])
                continue;
            const int64_t Os = O[s], vs = v[s];
            const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
            const float occ_fac = ns == 1 ? 1.0f : 0.5f;
            const gdft_mark am = gdft_arena_mark();
            float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
            float *cxo = gdft_take((size_t)(n * Os) * sizeof(float)), *cxv = gdft_take((size_t)(n * vs) * sizeof(float));
            float *tmp = gdft_take((size_t)(n * Os) * sizeof(float)), *gov = gdft_take((size_t)(Os * vs) * sizeof(float));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(float));
            }
            /* g_ov^x[P_unrel] */
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, vunrx[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 0.0f, gov, vs);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, cxo, Os, v_unrel[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 1.0f, gov, vs);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_unrel[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cxv, vs, 1.0f, gov, vs);
            if (ctx->vtot_exp_all) {
                const float *vex = ctx->vtot_exp_all + (x * ns + s) * nn;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, vex, n, 0.0f, tmp, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 1.0f, gov, vs);
            }
            /* -A^x Z: orbital energy derivative term -(eps_a^x - eps_i^x) Z_{ia} + g_ov^x[P_resp0] */
            const float a_fac = ns == 1 ? 2.0f : 1.0f;
            float *gres = gdft_take((size_t)(Os * vs) * sizeof(float));
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, a_fac, cxo, Os, v_resp0[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 0.0f, gres, vs);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, a_fac, co, Os, v_resp0[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cxv, vs, 1.0f, gres, vs);
            if (ctx->vresp0_exp_all) {
                const float *vrx = ctx->vresp0_exp_all + (x * ns + s) * nn;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, vrx, n, 0.0f, tmp, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0f, tmp, n, cv, vs, 1.0f, gres, vs);
            }

            const float *aoo_x = (s == 0 && ctx->a_oo_all) ? ctx->a_oo_all + x * o[s] * o[s] : NULL;
            const float *avv_x = (s == 0 && ctx->a_vv_all) ? ctx->a_vv_all + x * vs * vs : NULL;
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const int64_t idx = off[s] + i * vs + a;
                    float de_z = (eps_x[s][Os + a] - eps_x[s][i]) * z_sol[idx];
                    if (avv_x)
                        for (int64_t c = 0; c < vs; c++)
                            if (c != a && avv_x[a * vs + c] != 0.0f)
                                de_z += avv_x[a * vs + c] * z_sol[off[s] + i * vs + c];
                    if (aoo_x && i >= core)
                        for (int64_t k = 0; k < o[s]; k++)
                            if (k != (i - core) && aoo_x[(i - core) * o[s] + k] != 0.0f)
                                de_z -= aoo_x[(i - core) * o[s] + k] * z_sol[off[s] + (core + k) * vs + a];
                    const float axz = de_z + occ_fac * gres[i * vs + a];
                    rhs_z[x * dim + idx] = -0.5f * lx[idx] - occ_fac * gov[i * vs + a] - axz;
                }
            gdft_arena_free(am);
        }
    }
    free(poox_all), free(vunrx_all), free(lx_all);
    for (int s = 0; s < ns; s++)
        free(p_resp0[s]), free(v_resp0[s]);

    mp2_blas_restore(bl, sv_hr);
    /* 6. Batched Z-vector solve for all nx perturbations. */
    if (!status && dim > 0)
        status = gdft_cphf_zvec_batch(w, job, m, grid, nxu, rhs_z, z_d);


    if (!status) {
        ctx->o_max = o_max, ctx->v_max = v_max, ctx->oa_max = oa_max;
        ctx->rhs_z = rhs_z, ctx->z_d = z_d, ctx->p_tot_x_sum = p_tot_x_sum, ctx->p_tot_x_s = p_tot_x_s;
        ctx->w_mp2_x = w_mp2_x, ctx->m_fit_x_all = m_fit_x_all;
        ctx->c_mp2_x_all = c_mp2_x_all, ctx->c_scf_x_all = c_scf_x_all, ctx->d_scf_x_all = d_scf_x_all;
        ctx->p_unrel_x_all = p_unrel_x_all, ctx->cx_all = cx_all;
        ctx->p_oo_full_x_all = p_oo_full_x_all, ctx->p_vv_x_all = p_vv_x_all;
        ctx->y_pi_x_all = y_pi_x_all, ctx->y_pa_x_all = y_pa_x_all;
        for (int s = 0; s < 2; s++)
            ctx->gamma_x_all[s] = gamma_x_all[s];
        return 0;
    }
    for (int s = 0; s < 2; s++)
        gdft_big_free(gamma_x_all[s]);
    free(rhs_z), free(z_d), free(p_tot_x_sum), free(p_tot_x_s), free(w_mp2_x);
    free(m_fit_x_all), free(c_mp2_x_all), free(c_scf_x_all), free(d_scf_x_all);
    free(p_unrel_x_all), free(cx_all), free(p_oo_full_x_all), free(p_vv_x_all);
    free(y_pi_x_all), free(y_pa_x_all);
    return -1;
}

static int mp2_hess_ptotx_wmp2x(mp2_hess_ctx *ctx) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
    int status = 0;
    /* 7. Assemble p_tot_x_sum, w_mp2_x, c_mp2_x, c_scf_x, and contract with 1st-order integral derivatives. */
    float *vtotx_all = status ? NULL : calloc((size_t)(nxu * ns * nn), sizeof(float));
    status |= !vtotx_all;
    const int sv_hr2 = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        for (int s = 0; s < ns; s++) {
            float *ptotx = p_tot_x_s + (x * ns + s) * nn;
            memcpy(ptotx, p_unrel_x_all + (x * ns + s) * nn, (size_t)nn * sizeof(float));
            if (O[s] > 0 && v[s] > 0) {
                const int64_t Os = O[s], vs = v[s];
                const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                float *cxo = gdft_take((size_t)(n * Os) * sizeof(float)), *cxv = gdft_take((size_t)(n * vs) * sizeof(float));
                float *tmp = gdft_take((size_t)(n * vs) * sizeof(float)), *resp = gdft_take((size_t)nn * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
                    memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                    memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(float));
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, z_d + x * dim + off[s], vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, resp, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        ptotx[a * n + b] += resp[a * n + b] + resp[b * n + a];
                gdft_arena_free(am);
            }
            float *psum = p_tot_x_sum + x * nn;
#pragma omp simd
            for (int64_t e = 0; e < nn; e++)
                psum[e] += ptotx[e];
        }
    }
    if (!status)
        status = mp2_fock_resp_batch(w, job, m, grid, nxu, p_tot_x_s, xc_map, vtotx_all);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        const gdft_mark xam = gdft_arena_mark();
        const float *vtotx[2] = { vtotx_all + (x * ns) * nn, ns == 2 ? vtotx_all + (x * ns + 1) * nn : NULL };
        /* Assemble w_mp2_x[x] */
        for (int s = 0; s < ns && !status; s++) {
            const int64_t Os = O[s], os = o[s], vs = v[s];
            const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
            const double *es = w->eps + s * n;
            const float *esx = nuc->eps_d + (s * nx + ctx->u_map[x]) * nmo;
            const float *ypix = y_pi_x_all + (x * ns + s) * nmo * oa_max;
            const float *ypax = y_pa_x_all + (x * ns + s) * nmo * v_max;
            const float *poofx = p_oo_full_x_all + (x * ns + s) * o_max * o_max;
            const float *pvvx = p_vv_x_all + (x * ns + s) * v_max * v_max;
            const float occ_s = ns == 1 ? 2.0f : 1.0f;
            const gdft_mark am = gdft_arena_mark();
            float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs + 1) * sizeof(float));
            float *cxo = gdft_take((size_t)(n * Os) * sizeof(float)), *cxv = gdft_take((size_t)(n * vs + 1) * sizeof(float));
            float *goo = gdft_take_zeros((size_t)(Os * Os) * sizeof(float));
            float *goox = gdft_take_zeros((size_t)(Os * Os) * sizeof(float));
            float *woo = gdft_take_zeros((size_t)(Os * Os) * sizeof(float));
            float *woox = gdft_take_zeros((size_t)(Os * Os) * sizeof(float));
            float *wvv = gdft_take_zeros((size_t)(vs * vs + 1) * sizeof(float));
            float *wvvx = gdft_take_zeros((size_t)(vs * vs + 1) * sizeof(float));
            float *wov = gdft_take_zeros((size_t)(Os * vs + 1) * sizeof(float));
            float *wovx = gdft_take_zeros((size_t)(Os * vs + 1) * sizeof(float));
            float *ov_ao = gdft_take((size_t)nn * sizeof(float)), *tmp = gdft_take((size_t)(n * nmo) * sizeof(float));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(float));
                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(float));
            }
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_tot[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, co, Os, 0.0f, goo, Os);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, vtotx[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, co, Os, 0.0f, goox, Os);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, cxo, Os, v_tot[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, co, Os, 1.0f, goox, Os);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, v_tot[s], n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, cxo, Os, 1.0f, goox, Os);
            if (ctx->vtot_exp_all) {
                const float *vex = ctx->vtot_exp_all + (x * ns + s) * nn;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0f, co, Os, vex, n, 0.0f, tmp, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0f, tmp, n, co, Os, 1.0f, goox, Os);
            }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t j = 0; j < Os; j++) {
                    float yij = 0.0f, yijx = 0.0f;
                    if (y_pi[s]) {
                        if (j >= core)
                            yij += y_pi[s][i * os + (j - core)], yijx += ypix[i * os + (j - core)];
                        if (i >= core)
                            yij += y_pi[s][j * os + (i - core)], yijx += ypix[j * os + (i - core)];
                    }
                    woo[i * Os + j] = 0.25f * yij + 0.5f * occ_s * (goo[i * Os + j] + goo[j * Os + i])
                        + 0.5f * (float)(es[i] + es[j]) * p_oo_full[s][i * Os + j];
                    float off_oo = 0.0f;
                    if (s == 0 && ctx->a_oo_all) {
                        const float *aoo_x = ctx->a_oo_all + x * os * os;
                        if (i >= core)
                            for (int64_t k = 0; k < os; k++)
                                if (k != (i - core) && aoo_x[(i - core) * os + k] != 0.0f)
                                    off_oo += aoo_x[(i - core) * os + k] * p_oo_full[s][(core + k) * Os + j];
                        if (j >= core)
                            for (int64_t k = 0; k < os; k++)
                                if (k != (j - core) && aoo_x[(j - core) * os + k] != 0.0f)
                                    off_oo += p_oo_full[s][i * Os + (core + k)] * aoo_x[(j - core) * os + k];
                    }
                    woox[i * Os + j] = 0.25f * yijx + 0.5f * occ_s * (goox[i * Os + j] + goox[j * Os + i])
                        + 0.5f * (float)(es[i] + es[j]) * poofx[i * Os + j]
                        + 0.5f * (esx[i] + esx[j]) * p_oo_full[s][i * Os + j] + 0.5f * off_oo;
                }
            for (int64_t a = 0; a < vs; a++)
                for (int64_t b = 0; b < vs; b++) {
                    const float yab = y_pa[s] ? (y_pa[s][(Os + a) * vs + b] + y_pa[s][(Os + b) * vs + a]) : 0.0f;
                    const float yabx = y_pa[s] ? (ypax[(Os + a) * vs + b] + ypax[(Os + b) * vs + a]) : 0.0f;
                    const float pv = p_vv[s] ? p_vv[s][a * vs + b] : 0.0f;
                    float off_vv = 0.0f;
                    if (s == 0 && ctx->a_vv_all && p_vv[s]) {
                        const float *avv_x = ctx->a_vv_all + x * vs * vs;
                        for (int64_t c = 0; c < vs; c++) {
                            if (c != a && avv_x[a * vs + c] != 0.0f)
                                off_vv += avv_x[a * vs + c] * p_vv[s][c * vs + b];
                            if (c != b && avv_x[b * vs + c] != 0.0f)
                                off_vv += p_vv[s][a * vs + c] * avv_x[b * vs + c];
                        }
                    }
                    wvv[a * vs + b] = 0.25f * yab + 0.5f * (float)(es[Os + a] + es[Os + b]) * pv;
                    wvvx[a * vs + b] = 0.25f * yabx + 0.5f * (float)(es[Os + a] + es[Os + b]) * pvvx[a * vs + b]
                        + 0.5f * (esx[Os + a] + esx[Os + b]) * pv + 0.5f * off_vv;
                }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const float yia = y_pa[s] ? y_pa[s][i * vs + a] : 0.0f;
                    const float yiax = y_pa[s] ? ypax[i * vs + a] : 0.0f;
                    float off_ov = 0.0f;
                    if (s == 0 && ctx->a_oo_all && i >= core) {
                        const float *aoo_x = ctx->a_oo_all + x * os * os;
                        for (int64_t k = 0; k < os; k++)
                            if (k != (i - core) && aoo_x[(i - core) * os + k] != 0.0f)
                                off_ov += aoo_x[(i - core) * os + k] * z_sol[off[s] + (core + k) * vs + a];
                    }
                    wov[i * vs + a] = 0.5f * yia + (float)es[i] * z_sol[off[s] + i * vs + a];
                    wovx[i * vs + a] = 0.5f * yiax + (float)es[i] * z_d[x * dim + off[s] + i * vs + a]
                        + esx[i] * z_sol[off[s] + i * vs + a] + off_ov;
                }
            float *wx = w_mp2_x + x * nn;
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, co, Os, woox, Os, 0.0f, tmp, Os);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, co, Os, 1.0f, wx, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, cxo, Os, woo, Os, 0.0f, tmp, Os);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, co, Os, 1.0f, wx, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0f, co, Os, woo, Os, 0.0f, tmp, Os);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, tmp, Os, cxo, Os, 1.0f, wx, n);
            if (vs > 0) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, wvvx, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, wx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cxv, vs, wvv, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, wx, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0f, cv, vs, wvv, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cxv, vs, 1.0f, wx, n);

                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, wovx, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 0.0f, ov_ao, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, cxo, Os, wov, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cv, vs, 1.0f, ov_ao, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0f, co, Os, wov, vs, 0.0f, tmp, vs);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0f, tmp, vs, cxv, vs, 1.0f, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        wx[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
            gdft_arena_free(am);
        }
        gdft_arena_free(xam);
    }
    mp2_blas_restore(bl, sv_hr2);
    free(vtotx_all);
    /* Contract 1e and overlap response terms. */
    if (!status) {
        float *over = calloc((size_t)(nxu * nx), sizeof(float));
        if (!over)
            status = -1;
        else {
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, 1.0f, p_tot_x_sum, nn, h_d, nn, 0.0f, over, nx);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, -1.0f, w_mp2_x, nn, nuc->ovlp_d, nn, 1.0f, over, nx);
            if (ctx->vxc_exp_d && ctx->fxc_ptot_exp) {
                for (int s = 0; s < ns; s++) {
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        const float *px = p_tot_x_s + (xu * ns + s) * nn;
                        for (int64_t y = 0; y < nx; y++) {
                            const float *vy = ctx->vxc_exp_d + (s * nx + y) * nn;
                            float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
                            for (int64_t e = 0; e < nn; e++) acc += px[e] * vy[e];
                            over[xu * nx + y] += acc;
                        }
                    }
                }
                /* Add Tr[D_SCF^x * f_xc^(y)[P_tot]] (for ns==1 d_scf_x_all is total density; for ns==2 recompute per spin or sum) */
                if (ns == 1) {
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, 1.0f, ctx->d_scf_x_all, nn,
                        ctx->fxc_ptot_exp, nn, 1.0f, over, nx);
                } else {
                    for (int s = 0; s < ns; s++) {
                        const float *Cs = w->C_f + s * n * nmo;
                        for (int64_t xu = 0; xu < nxu; xu++) {
                            const float *Cxs = cx_all + (xu * ns + s) * n * nmo;
                            const gdft_mark am = gdft_arena_mark();
                            float *co = gdft_take((size_t)(n * O[s]) * sizeof(float));
                            float *cxo = gdft_take((size_t)(n * O[s]) * sizeof(float));
                            float *ds = gdft_take((size_t)nn * sizeof(float));
                            if (O[s] > 0) {
                                for (int64_t mu = 0; mu < n; mu++) {
                                    memcpy(co + mu * O[s], Cs + mu * nmo, (size_t)O[s] * sizeof(float));
                                    memcpy(cxo + mu * O[s], Cxs + mu * nmo, (size_t)O[s] * sizeof(float));
                                }
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O[s], 1.0f, cxo, O[s], co, O[s], 0.0f, ds, n);
                                for (int64_t y = 0; y < nx; y++) {
                                    const float *fy = ctx->fxc_ptot_exp + (s * nx + y) * nn;
                                    float acc = 0.0f;
                                    for (int64_t a = 0; a < n; a++)
                                        for (int64_t b = 0; b < n; b++)
                                            acc += (ds[a * n + b] + ds[b * n + a]) * fy[a * n + b];
                                    over[xu * nx + y] += acc;
                                }
                            }
                            gdft_arena_free(am);
                        }
                    }
                }
            }
            for (int64_t e = 0; e < nxu * nx; e++)
                h_resp[e] += (double)over[e];
            free(over);
        }
    }
    return status;
}

static int mp2_hess_df_resp_c(const mp2_hess_ctx *ctx, double *c_out) {
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
    double *dens_in = malloc((size_t)(2 * nxu * nn) * sizeof(double));
    if (!dens_in)
        return -1;
    for (int64_t e = 0; e < nxu * nn; e++)
        dens_in[e] = (double)p_tot_x_sum[e], dens_in[nxu * nn + e] = (double)d_scf_x_all[e];
    gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dens_in, 2 * nxu, c_out, NULL, nthreads);
    free(dens_in);
            /* Complete c_mp2_x and c_scf_x with explicit integral derivatives: V^-1 ( (P|D)^(x) - V^(x) c ) */
            {
                const int64_t limit_c = (16 * 1024 * 1024) / (3 * nn * (int64_t)sizeof(float));
                const int64_t blk_c = limit_c > 0 ? limit_c : 1;
                int64_t *cut_c = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut_c = 0, widest_c = 0;
                cut_c[0] = m->nbas;
                for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                    if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut_c[ncut_c]] > blk_c)
                        cut_c[++ncut_c] = sh;
                for (int64_t b = 0; b < ncut_c; b++) {
                    const int64_t nb = d->offs[cut_c[b + 1]] - d->offs[cut_c[b]];
                    if (nb > widest_c)
                        widest_c = nb;
                }
                float *first_c = malloc((size_t)(3 * nn * widest_c) * sizeof(float));
                float *keep_c = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(float));
                double *rhs_c = calloc((size_t)(2 * nxu * naux), sizeof(double));
                void *opt_c = NULL;
                if (d->mf.low && rhs_c) {
                    typedef int (*cint_fn_t)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
                    cint_fn_t fn3 = (cint_fn_t)(intptr_t)ci->iperi3c;
                    ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    int64_t max_ao = 1, max_ax = 1;
                    for (int64_t sh = 0; sh < m->nbas; sh++)
                        if (d->offs[sh + 1] - d->offs[sh] > max_ao) max_ao = d->offs[sh + 1] - d->offs[sh];
                    for (int64_t sh = m->nbas; sh < d->nsh; sh++)
                        if (d->offs[sh + 1] - d->offs[sh] > max_ax) max_ax = d->offs[sh + 1] - d->offs[sh];
                    const int64_t blk_len = 3 * max_ao * max_ao * max_ax;
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
                    {
                        double *blk = malloc((size_t)blk_len * sizeof(double));
                        double *work = malloc((size_t)(w1 > 0 ? w1 : 1) * sizeof(double));
                        double *loc_r = calloc((size_t)(2 * nxu * naux), sizeof(double));
                        if (blk && work && loc_r) {
#pragma omp for schedule(dynamic, 1)
                            for (int64_t ksh = m->nbas; ksh < d->nsh; ksh++) {
                                const int64_t k0 = d->offs[ksh] - n, nk = d->offs[ksh + 1] - d->offs[ksh];
                                const int64_t Ak = d->bas[ksh * BAS_SLOTS + ATOM_OF];
                                const int uk = ctx->atm_orbit[Ak];
                                const int is_uk = (ctx->rep_atm[uk] == Ak);
                                for (int64_t ish = 0; ish < m->nbas; ish++) {
                                    const int64_t i0 = d->offs[ish], ni = d->offs[ish + 1] - i0;
                                    const int64_t Ai = d->bas[ish * BAS_SLOTS + ATOM_OF];
                                    for (int64_t jsh = 0; jsh < m->nbas; jsh++) {
                                        if (w->schwarz && w->schwarz[ish * m->nbas + jsh] < 1e-12)
                                            continue;
                                        const int64_t j0 = d->offs[jsh], nj = d->offs[jsh + 1] - j0;
                                        const int64_t Aj = d->bas[jsh * BAS_SLOTS + ATOM_OF];
                                        if (Ai == Aj && Ai == Ak)
                                            continue;
                                        int shs[3] = { (int)ish, (int)jsh, (int)ksh };
                                        if (!fn3(blk, NULL, shs, m->atm, m->natm, d->bas, (int)d->nsh, d->env, opt_c, work))
                                            continue;
                                        const int64_t nji = nj * ni;
                                        const int ui = ctx->atm_orbit[Ai], uj = ctx->atm_orbit[Aj];
                                        const int is_ui = (ctx->rep_atm[ui] == Ai), is_uj = (ctx->rep_atm[uj] == Aj);
                                        if (!is_ui && !is_uj && !is_uk)
                                            continue;
                                        for (int k = 0; k < 3; k++) {
                                            for (int64_t z = 0; z < nk; z++) {
                                                const double *cb = blk + (k * nk + z) * nji;
                                                double acc_p = 0.0, acc_d = 0.0;
                                                for (int64_t a = 0; a < ni; a++)
                                                    for (int64_t b = 0; b < nj; b++) {
                                                        const double v = cb[b * ni + a];
                                                        acc_p += v * (double)p_tot_sum[(i0 + a) * n + (j0 + b)];
                                                        acc_d += v * w->D[(i0 + a) * n + (j0 + b)];
                                                    }
                                                const int64_t gp = k0 + z;
                                                if (is_ui) {
                                                    loc_r[(3 * ui + k) * naux + gp] -= 2.0 * acc_p;
                                                    loc_r[(nxu + 3 * ui + k) * naux + gp] -= 2.0 * acc_d;
                                                }
                                                if (is_uk) {
                                                    loc_r[(3 * uk + k) * naux + gp] += 2.0 * acc_p;
                                                    loc_r[(nxu + 3 * uk + k) * naux + gp] += 2.0 * acc_d;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
#pragma omp critical
                            for (int64_t e = 0; e < 2 * nxu * naux; e++)
                                rhs_c[e] += loc_r[e];
                        }
                        free(blk), free(work), free(loc_r);
                    }
                    if (opt_c) { ci->opt_del(&opt_c); opt_c = NULL; }
                    double *deriv2_c = calloc((size_t)(3 * naux * naux), sizeof(double));
                    double *v2_dbl = calloc((size_t)(nxu * naux * naux), sizeof(double));
                    if (deriv2_c && v2_dbl) {
                        const int64_t shs_c[2] = { m->nbas, d->nsh };
                        gdft_int_mat(ci->iperi2c, 0, gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                            deriv2_c, d->offs, shs_c, shs_c, 0, 3, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
                        for (int64_t p = 0; p < naux; p++) {
                            const int64_t A = aux_atm[p];
                            const int u = ctx->atm_orbit[A];
                            if (ctx->rep_atm[u] != A)
                                continue;
                            for (int k = 0; k < 3; k++) {
                                const int64_t xu = 3 * u + k;
                                for (int64_t q = 0; q < naux; q++) {
                                    const double v = -deriv2_c[(k * naux + p) * naux + q];
                                    v2_dbl[(xu * naux + p) * naux + q] += v;
                                    v2_dbl[(xu * naux + q) * naux + p] += v;
                                }
                            }
                        }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                        for (int64_t x = 0; x < nxu; x++) {
                            const double *vx = v2_dbl + x * naux * naux;
                            for (int64_t p = 0; p < naux; p++) {
                                double a1 = 0.0, a2 = 0.0;
                                for (int64_t q = 0; q < naux; q++) {
                                    a1 += vx[p * naux + q] * c_mp2[q];
                                    a2 += vx[p * naux + q] * c_scf[q];
                                }
                                rhs_c[x * naux + p] -= a1;
                                rhs_c[(nxu + x) * naux + p] -= a2;
                            }
                        }
                    }
                    free(deriv2_c), free(v2_dbl);
                    gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
                    for (int64_t e = 0; e < 2 * nxu * naux; e++)
                        c_out[e] += rhs_c[e];
                } else if (first_c && keep_c && rhs_c) {
                    for (int64_t e = 0; e < m->nbas * m->nbas + d->nsh; e++)
                        keep_c[e] = 1.0f;
                    ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
                    for (int64_t b = 0; b < ncut_c; b++) {
                        const int64_t k0 = cut_c[b], k1 = cut_c[b + 1];
                        const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                        const int64_t *own = aux_atm + b0;
                        const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        memset(first_c, 0, (size_t)(3 * nn * nb) * sizeof(float));
                        gdft_3c_deriv(ci->iperi3c, (int64_t)opt_c, w1, first_c, d->offs, ao, aux, 3, n, nb, 0,
                            keep_c, keep_c, 0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nb > 1)
                        for (int64_t p = 0; p < nb; p++) {
                            const int64_t gp = b0 + p, A_p = own[p];
                            for (int k = 0; k < 3; k++) {
                                const float *h0k = first_c + k * nn * nb;
                                for (int64_t u = 0; u < ctx->nu; u++) {
                                    const int A = ctx->rep_atm[u];
                                    double s_mp2 = 0.0, s_scf = 0.0;
                                    for (int64_t mu = 0; mu < n; mu++)
                                        for (int64_t nu = 0; nu < n; nu++) {
                                            const float val = h0k[(mu * n + nu) * nb + p];
                                            const float val_t = h0k[(nu * n + mu) * nb + p];
                                            float acc = 0.0f;
                                            if (nuc->fn_atm[mu] == A)
                                                acc -= val;
                                            if (nuc->fn_atm[nu] == A)
                                                acc -= val_t;
                                            if (A_p == A)
                                                acc += val + val_t;
                                            if (acc != 0.0f) {
                                                s_mp2 += (double)acc * (double)p_tot_sum[mu * n + nu];
                                                s_scf += (double)acc * w->D[mu * n + nu];
                                            }
                                        }
                                    const int64_t x = 3 * u + k;
                                    rhs_c[x * naux + gp] += s_mp2;
                                    rhs_c[(nxu + x) * naux + gp] += s_scf;
                                }
                            }
                        }
                    }
                    if (opt_c)
                        ci->opt_del(&opt_c);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nx > 1)
                    for (int64_t x = 0; x < nxu; x++) {
                        const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                        for (int64_t p = 0; p < naux; p++) {
                            double a1 = 0.0, a2 = 0.0;
                            for (int64_t q = 0; q < naux; q++) {
                                a1 += (double)vx[p * naux + q] * c_mp2[q];
                                a2 += (double)vx[p * naux + q] * c_scf[q];
                            }
                            rhs_c[x * naux + p] -= a1;
                            rhs_c[(nxu + x) * naux + p] -= a2;
                        }
                    }
                    if (d->mf.low)
                        gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
                    else {
                        float *vi_f = malloc((size_t)(naux * naux) * sizeof(float));
                        double *vi_d = malloc((size_t)(naux * naux) * sizeof(double));
                        double *tmp_r = malloc((size_t)(2 * nxu * naux) * sizeof(double));
                        if (vi_f && vi_d && tmp_r) {
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit,
                                d->mf.rm12, nfit, 0.0f, vi_f, naux);
                            for (int64_t e = 0; e < naux * naux; e++)
                                vi_d[e] = (double)vi_f[e];
                            memcpy(tmp_r, rhs_c, (size_t)(2 * nxu * naux) * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 2 * nxu, naux, naux, 1.0, tmp_r, naux, vi_d,
                                naux, 0.0, rhs_c, naux);
                        }
                        free(vi_f), free(vi_d), free(tmp_r);
                    }
                    for (int64_t e = 0; e < 2 * nxu * naux; e++)
                        c_out[e] += rhs_c[e];
                }
                free(cut_c), free(first_c), free(keep_c), free(rhs_c);
            }

    return 0;
}

static void mp2_hess_wts0_fit(const mp2_hess_ctx *ctx, float *wts_0_fit, float *wts_0_aux) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
            /* Build wts_0_fit = 4 * gamma * C_o C_v^T (sym) for R^x contribution */
            memset(wts_0_fit, 0, (size_t)(nfit * nn) * sizeof(float));
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const float *Cs = w->C_f + s * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        co[mu * os + i] = Cs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                }
                const int saved_w0 = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                for (int64_t p = 0; p < nfit; p++) {
                    const gdft_mark pam = gdft_arena_mark();
                    float *gv = gdft_take((size_t)(os * vs) * sizeof(float));
                    float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                    float *ao = gdft_take((size_t)nn * sizeof(float));
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv, vs, cv, vs, 0.0f, gn, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                    float *dst = wts_0_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                    gdft_arena_free(pam);
                }
                if (bl->set_threads && saved_w0 > 0) bl->set_threads(saved_w0);
                gdft_arena_free(am);
            }
            if ((float)job->func->hyb_x != 0.0f) {
                const float hyb0 = (ns == 1 ? 1.0f : 0.5f) * (float)job->func->hyb_x;
                for (int s = 0; s < ns; s++) {
                    const int64_t Os = O[s];
                    if (Os <= 0)
                        continue;
                    const float *Cs = w->C_f + s * n * nmo;
                    const gdft_mark am = gdft_arena_mark();
                    float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *xp = gdft_take((size_t)(n * Os) * sizeof(float));
                    float *yp = gdft_take((size_t)(n * Os) * sizeof(float)), *ao = gdft_take((size_t)nn * sizeof(float));
                    for (int64_t mu = 0; mu < n; mu++)
                        memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    for (int64_t p = 0; p < nfit; p++) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp, Os, 0.0f, yp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp, Os, co, Os, 0.0f, ao, n);
                        float *dst = wts_0_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= hyb0 * (ao[a * n + b] + ao[b * n + a]);
                    }
                    gdft_arena_free(am);
                }
            }
            if (!d->mf.low)
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, wts_0_fit, nn, 0.0f,
                    wts_0_aux, nn);
            else {
                if (wts_0_aux != wts_0_fit)
                    memcpy(wts_0_aux, wts_0_fit, (size_t)(naux * nn) * sizeof(float));
                gdft_metfac_rx(bl, &d->mf, nn, wts_0_aux, nthreads);
            }

}

static int mp2_hess_df_3c_resp(const mp2_hess_ctx *ctx, const double *c_out, const float *wts_0_aux,
    float *wts_x_fit, float *wts_x_aux) {
    int status = 0;
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
            /* Precompute (mu nu | P)^(y) in AO basis per fitting block and contract with wts_x */
            const int64_t limit = (16 * 1024 * 1024) / (3 * nn * (int64_t)sizeof(float));
            const int64_t blk_lim = limit > 0 ? limit : 1;
            int64_t *cut = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
            cut[0] = m->nbas;
            for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > blk_lim)
                    cut[++ncut] = sh;
            for (int64_t b = 0; b < ncut; b++) {
                const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
                if (nb > widest)
                    widest = nb;
            }
            float *first = malloc((size_t)(3 * nn * widest) * sizeof(float));
            float *keep = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(float));
            float *d3_ao = malloc((size_t)(nx * (widest > 0 ? widest : 1) * nn) * sizeof(float));
            float *wts_x_all = malloc((size_t)(nxu * naux * nn) * sizeof(float));
            void *opt = NULL;
            if (!first || !keep || !d3_ao || !wts_x_all)
                status = -1;
            else {
                for (int64_t e = 0; e < m->nbas * m->nbas + d->nsh; e++)
                    keep[e] = 1.0f;
                ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
                /* Precompute B^(x) * C_o (nx, nfit, n, O[s]) when hyb != 0 */
                const float hyb_f = (float)job->func->hyb_x;
                float *xk_exp[2] = { NULL, NULL };
                if (hyb_f != 0.0f) {
                    float *xk_aux[2] = { NULL, NULL };
                    for (int s = 0; s < ns; s++)
                        if (O[s] > 0) {
                            xk_aux[s] = gdft_big_alloc((size_t)(nxu * naux * n * O[s]) * sizeof(float));
                            xk_exp[s] = gdft_big_alloc((size_t)(nxu * nfit * n * O[s]) * sizeof(float));
                            if (xk_aux[s])
                                memset(xk_aux[s], 0, (size_t)(nxu * naux * n * O[s]) * sizeof(float));
                        }
                    for (int64_t b = 0; b < ncut; b++) {
                        const int64_t k0 = cut[b], k1 = cut[b + 1];
                        const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                        const int64_t *own = aux_atm + b0;
                        const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        memset(first, 0, (size_t)(3 * nn * nb) * sizeof(float));
                        gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep,
                            keep, 0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
                        for (int s = 0; s < ns; s++) {
                            if (O[s] <= 0 || !xk_aux[s])
                                continue;
                            const int64_t Os = O[s];
                            const float *Cs = w->C_f + s * n * nmo;
                            const gdft_mark am = gdft_arena_mark();
                            float *co = gdft_take((size_t)(n * Os) * sizeof(float));
                            for (int64_t mu = 0; mu < n; mu++)
                                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                            const int saved_xk = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
                            {
                                const gdft_mark tam = gdft_arena_mark();
                                float *mat = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(dynamic, 1)
                                for (int64_t p = 0; p < nb; p++) {
                                    const int64_t gp = b0 + p, A_p = own[p];
                                    for (int k = 0; k < 3; k++) {
                                        const float *h0k = first + k * nn * nb;
                                        for (int64_t u = 0; u < ctx->nu; u++) {
                                            const int A = ctx->rep_atm[u];
                                            for (int64_t mu = 0; mu < n; mu++)
                                                for (int64_t nu = 0; nu < n; nu++) {
                                                    const float val = h0k[(mu * n + nu) * nb + p];
                                                    const float val_t = h0k[(nu * n + mu) * nb + p];
                                                    float acc = 0.0f;
                                                    if (nuc->fn_atm[mu] == A)
                                                        acc -= val;
                                                    if (nuc->fn_atm[nu] == A)
                                                        acc -= val_t;
                                                    if (A_p == A)
                                                        acc += val + val_t;
                                                    mat[mu * n + nu] = acc;
                                                }
                                            const int64_t x = 3 * u + k;
                                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, mat, n, co, Os,
                                                0.0f, xk_aux[s] + ((x * naux + gp) * n * Os), Os);
                                        }
                                    }
                                }
                                gdft_arena_free(tam);
                            }
                            if (bl->set_threads && saved_xk > 0) bl->set_threads(saved_xk);
                            gdft_arena_free(am);
                        }
                    }
                    for (int s = 0; s < ns; s++) {
                        if (O[s] <= 0 || !xk_aux[s] || !xk_exp[s])
                            continue;
                        const int64_t Os = O[s], nOs = n * Os;
                        const float *Cs = w->C_f + s * n * nmo;
                        float *co = malloc((size_t)nOs * sizeof(float));
                        float *xk0 = gdft_big_alloc((size_t)(nfit * nOs) * sizeof(float));
                        float *vbx = gdft_big_alloc((size_t)(naux * nOs) * sizeof(float));
                        float *vx_vbx = gdft_big_alloc((size_t)(naux * nOs) * sizeof(float));
                        for (int64_t mu = 0; mu < n; mu++)
                            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                        for (int64_t p = 0; p < nfit; p++)
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os,
                                0.0f, xk0 + p * nOs, Os);
                        const int64_t nb_col = nOs < 512 ? nOs : 512;
                        const int64_t nblk_col = (nOs + nb_col - 1) / nb_col;
                        float *mx_all = malloc((size_t)(nxu * nfit * naux + 1) * sizeof(float));
                        const int sv_3c = mp2_blas_single(bl, nthreads > 1);
                        if (mx_all) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
                            for (int64_t x = 0; x < nxu; x++) {
                                const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                                float *mx = mx_all + x * nfit * naux;
                                const gdft_mark xam = gdft_arena_mark();
                                if (!d->mf.low) {
                                    float *tm = gdft_take((size_t)(naux * nfit) * sizeof(float));
                                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0f, d->mf.rm12, nfit,
                                        vx, naux, 0.0f, tm, naux);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5f, tm, naux,
                                        d->mf.rm12, nfit, 0.0f, mx, nfit);
                                } else {
                                    double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                                    for (int64_t p = 0; p < naux; p++) {
                                        const double sp = d->mf.scl[p];
                                        const float *restrict vp = vx + p * naux;
                                        double *restrict mp = dmx + p * naux;
                                        for (int64_t q = 0; q < naux; q++)
                                            mp[q] = -0.5 * sp * (double)vp[q] * d->mf.scl[q];
                                    }
                                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, naux, 1.0,
                                        d->mf.low, naux, dmx, naux);
                                    bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0,
                                        d->mf.low, naux, dmx, naux);
                                    for (int64_t e = 0; e < nfit * naux; e++)
                                        mx[e] = (float)dmx[e];
                                }
                                gdft_arena_free(xam);
                            }
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu * nblk_col > 1)
                            for (int64_t x = 0; x < nxu; x++) {
                                for (int64_t hb = 0; hb < nblk_col; hb++) {
                                    const int64_t h0 = hb * nb_col;
                                    const int64_t wid = nOs - h0 < nb_col ? nOs - h0 : nb_col;
                                    const float *src = xk_aux[s] + x * naux * nOs + h0;
                                    float *dst = xk_exp[s] + x * nfit * nOs + h0;
                                    const float *mx = mx_all + x * nfit * naux;
                                    if (!d->mf.low) {
                                        /* Tiled 3-index transform + -0.5 * R^T Vx R xk0 for column slice [h0, h0+wid) */
                                        const gdft_mark xam = gdft_arena_mark();
                                        float *s_blk = gdft_take((size_t)(naux * wid) * sizeof(float));
                                        float *k_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        float *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        for (int64_t p = 0; p < naux; p++)
                                            memcpy(s_blk + p * wid, src + p * nOs, (size_t)wid * sizeof(float));
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(float));
                                        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, wid, naux, 1.0f, d->mf.rm12, nfit,
                                            s_blk, wid, 0.0f, d_blk, wid);
                                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, nfit, 1.0f, mx, nfit,
                                            k_blk, wid, 1.0f, d_blk, wid);
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(float));
                                        gdft_arena_free(xam);
                                    } else {
                                        const gdft_mark xam = gdft_arena_mark();
                                        double *dblk = gdft_take((size_t)(naux * wid) * sizeof(double));
                                        float *k_blk = gdft_take((size_t)(naux * wid) * sizeof(float));
                                        float *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        for (int64_t p = 0; p < naux; p++) {
                                            const double sc = d->mf.scl[p];
                                            const float *restrict sp = src + p * nOs;
                                            double *restrict bp = dblk + p * wid;
                                            for (int64_t e = 0; e < wid; e++)
                                                bp[e] = sc * (double)sp[e];
                                        }
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, wid, 1.0,
                                            d->mf.low, naux, dblk, wid);
                                        for (int64_t p = 0; p < nfit; p++) {
                                            float *restrict dp = d_blk + p * wid;
                                            const double *restrict bp = dblk + p * wid;
                                            for (int64_t e = 0; e < wid; e++)
                                                dp[e] = (float)bp[e];
                                        }
                                        for (int64_t p = 0; p < naux; p++)
                                            memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(float));
                                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, naux, 1.0f, mx, naux,
                                            k_blk, wid, 1.0f, d_blk, wid);
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(float));
                                        gdft_arena_free(xam);
                                    }
                                }
                            }
                            free(mx_all);
                        }
                        mp2_blas_restore(bl, sv_3c);
                        free(co), gdft_big_free(xk0), gdft_big_free(vbx), gdft_big_free(vx_vbx);
                    }
                    for (int s = 0; s < 2; s++)
                        gdft_big_free(xk_aux[s]);
                }
                /* Precompute gn0[s] (nfit, os, n) = gamma0[s] * C_v^T once before the x loop */
                float *gn0_all[2] = { NULL, NULL };
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s], Os = O[s];
                    const float *Cs = w->C_f + s * n * nmo;
                    gn0_all[s] = gdft_big_alloc((size_t)(nfit * os * n) * sizeof(float));
                    if (gn0_all[s]) {
                        float *cv0 = malloc((size_t)(n * vs) * sizeof(float));
                        const int sv_gn = mp2_blas_single(bl, nthreads > 1);
                        float *gn0_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(float));
                        if (cv0 && gn0_t) {
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t a = 0; a < vs; a++)
                                    cv0[mu * vs + a] = Cs[mu * nmo + Os + a];
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os * nfit, n, vs, 1.0f, gamma[s], vs, cv0, vs, 0.0f, gn0_t, n);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                float *dst_p = gn0_all[s] + p * os * n;
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(dst_p + i * n, gn0_t + (i * nfit + p) * n, (size_t)n * sizeof(float));
                            }
                        }
                        mp2_blas_restore(bl, sv_gn);
                        gdft_big_free(gn0_t);
                        free(cv0);
                    }
                }
                /* Assemble wts_x_all (nx, naux, nn) */
                double *vm_d = calloc((size_t)(naux * nn), sizeof(double));
                for (int64_t x = 0; x < nxu; x++) {
                    memset(wts_x_fit, 0, (size_t)(nfit * nn) * sizeof(float));
                    for (int s = 0; s < ns; s++) {
                        if (o[s] <= 0 || v[s] <= 0)
                            continue;
                        const int64_t os = o[s], vs = v[s], Os = O[s];
                        const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                        const float *gx_s = gamma_x_all[s] + x * os * nfit * vs;
                        const gdft_mark am = gdft_arena_mark();
                        float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                        float *cxo = gdft_take((size_t)(n * os) * sizeof(float)), *cxv = gdft_take((size_t)(n * vs) * sizeof(float));
                        for (int64_t mu = 0; mu < n; mu++) {
                            for (int64_t i = 0; i < os; i++)
                                co[mu * os + i] = Cs[mu * nmo + core + i], cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                            for (int64_t a = 0; a < vs; a++)
                                cv[mu * vs + a] = Cs[mu * nmo + Os + a], cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                        }
                        float *gn_x_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(float));
                        if (gn_x_t) {
                            const int64_t gn_rows = os * nfit;
                            const int64_t gn_tile = 256;
                            const int64_t gn_nblk = (gn_rows + gn_tile - 1) / gn_tile;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && gn_nblk > 1)
                            for (int64_t br = 0; br < gn_nblk; br++) {
                                const int64_t r0 = br * gn_tile;
                                const int64_t nr = gn_rows - r0 < gn_tile ? gn_rows - r0 : gn_tile;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0f, gx_s + r0 * vs, vs, cv, vs,
                                    0.0f, gn_x_t + r0 * n, n);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0f, gamma[s] + r0 * vs, vs, cxv,
                                    vs, 1.0f, gn_x_t + r0 * n, n);
                            }
                            const int saved_3c = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                const gdft_mark pam = gdft_arena_mark();
                                float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                                float *ao = gdft_take((size_t)nn * sizeof(float));
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(gn + i * n, gn_x_t + (i * nfit + p) * n, (size_t)n * sizeof(float));
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                                if (gn0_all[s]) {
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, cxo, os, gn0_all[s] + p * os * n, n, 1.0f, ao, n);
                                } else {
                                    float *gv0 = gdft_take((size_t)(os * vs) * sizeof(float));
                                    for (int64_t i = 0; i < os; i++)
                                        memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv0, vs, cv, vs, 0.0f, gn, n);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, cxo, os, gn, n, 1.0f, ao, n);
                                }
                                float *dst = wts_x_fit + p * nn;
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                                gdft_arena_free(pam);
                            }
                            if (bl->set_threads && saved_3c > 0) bl->set_threads(saved_3c);
                            gdft_big_free(gn_x_t);
                        }
                        gdft_arena_free(am);
                    }
                    const float hyb = (float)job->func->hyb_x, hyb_s = hyb;
                    float *m_x_d = hyb != 0.0f ? calloc((size_t)(nfit * nfit), sizeof(float)) : NULL;
                    float *m_x_0 = hyb != 0.0f ? calloc((size_t)(nfit * nfit), sizeof(float)) : NULL;
                    if (hyb != 0.0f && m_x_d && m_x_0) {
                        for (int s = 0; s < ns; s++) {
                            const int64_t Os = O[s];
                            if (Os <= 0)
                                continue;
                            const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                            const float *pxs = p_tot_x_s + (x * ns + s) * nn;
                            const gdft_mark am = gdft_arena_mark();
                            float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cxo = gdft_take((size_t)(n * Os) * sizeof(float));
                            float *xk0 = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *yk0 = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *xkx = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *ykx = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            for (int64_t mu = 0; mu < n; mu++) {
                                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                            }
                            const int saved_hyb = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                const gdft_mark pam = gdft_arena_mark();
                                float *ao = gdft_take((size_t)nn * sizeof(float));
                                const float *bp = w->dfb + p * nn;
                                float *xp0 = xk0 + p * n * Os, *yp0 = yk0 + p * n * Os;
                                float *xpx = xkx + p * n * Os, *ypx = ykx + p * n * Os;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, bp, n, co, Os, 0.0f, xp0, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, bp, n, cxo, Os, 0.0f, xpx, Os);
                                if (xk_exp[s]) {
                                    const float *xke = xk_exp[s] + (x * nfit + p) * n * Os;
                                    for (int64_t e = 0; e < n * Os; e++)
                                        xpx[e] += xke[e];
                                }
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp0, Os, 0.0f, yp0, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, pxs, n, xp0, Os, 0.0f, ypx, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xpx, Os, 1.0f, ypx, Os);
                                /* ao = ypx * co^T + yp0 * cxo^T */
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, ypx, Os, co, Os, 0.0f, ao, n);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp0, Os, cxo, Os, 1.0f, ao, n);
                                float *dst = wts_x_fit + p * nn;
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] -= hyb_s * (ao[a * n + b] + ao[b * n + a]);
                                gdft_arena_free(pam);
                            }
                            if (bl->set_threads && saved_hyb > 0) bl->set_threads(saved_hyb);
                            const int64_t mf_tile = 128;
                            const int64_t mf_nblk = (nfit + mf_tile - 1) / mf_tile;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && mf_nblk > 1)
                            for (int64_t bp = 0; bp < mf_nblk; bp++) {
                                for (int64_t bq = 0; bq < mf_nblk; bq++) {
                                    const int64_t p0 = bp * mf_tile, q0 = bq * mf_tile;
                                    const int64_t np_b = nfit - p0 < mf_tile ? nfit - p0 : mf_tile;
                                    const int64_t nq_b = nfit - q0 < mf_tile ? nfit - q0 : mf_tile;
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0f,
                                        xkx + p0 * n * Os, n * Os, yk0 + q0 * n * Os, n * Os, 1.0f,
                                        m_x_d + p0 * nfit + q0, nfit);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0f,
                                        xk0 + p0 * n * Os, n * Os, ykx + q0 * n * Os, n * Os, 1.0f,
                                        m_x_d + p0 * nfit + q0, nfit);
                                }
                            }
                            gdft_big_free(xk0), gdft_big_free(yk0), gdft_big_free(xkx), gdft_big_free(ykx);
                            gdft_arena_free(am);
                        }
                    }
                    if (hyb != 0.0f && m_x_d) {
                        float *mfx = m_fit_x_all + x * nfit * nfit;
                        for (int64_t e = 0; e < nfit * nfit; e++)
                            mfx[e] -= 0.5f * hyb_s * m_x_d[e];
                    }
                    free(m_x_d), free(m_x_0);
                    const int64_t e_tile = 1024;
                    const int64_t e_nblk = (nn + e_tile - 1) / e_tile;
                    if (!d->mf.low) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                        for (int64_t be = 0; be < e_nblk; be++) {
                            const int64_t e0 = be * e_tile;
                            const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, nfit, 1.0f, d->mf.rm12, nfit,
                                wts_x_fit + e0, nn, 0.0f, wts_x_aux + e0, nn);
                        }
                    } else {
                        if (wts_x_aux != wts_x_fit)
                            memcpy(wts_x_aux, wts_x_fit, (size_t)(naux * nn) * sizeof(float));
                        gdft_metfac_rx(bl, &d->mf, nn, wts_x_aux, nthreads);
                    }
                    /* R^x * wts_0_fit = -0.5 * V^-1 * V^x * wts_0_aux (and V^-1 is applied by gdft_metfac_solve on transpose!) */
                    if (vm_d) {
                        const float *vxf = v2_d + ctx->u_map[x] * naux * naux;
                        const gdft_mark am = gdft_arena_mark();
                        float *vx_w0 = gdft_take((size_t)(naux * nn) * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                        for (int64_t be = 0; be < e_nblk; be++) {
                            const int64_t e0 = be * e_tile;
                            const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, naux, 1.0f, vxf, naux,
                                wts_0_aux + e0, nn, 0.0f, vx_w0 + e0, nn);
                        }
                        if (d->mf.low) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                            for (int64_t be = 0; be < e_nblk; be++) {
                                const int64_t e0 = be * e_tile;
                                const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                                double *vm_blk = vm_d + e0 * naux;
                                for (int64_t p = 0; p < naux; p++)
                                    for (int64_t e = 0; e < ne; e++)
                                        vm_blk[e * naux + p] = (double)vx_w0[p * nn + e0 + e];
                                gdft_metfac_solve(bl, &d->mf, vm_blk, ne);
                            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                            for (int64_t p = 0; p < naux; p++) {
                                float *restrict dst = wts_x_aux + p * nn;
                                for (int64_t e = 0; e < nn; e++)
                                    dst[e] -= 0.5f * (float)vm_d[e * naux + p];
                            }
                        } else {
                            float *tmp_v = gdft_take((size_t)(naux * naux) * sizeof(float));
                            float *vx_v = gdft_take((size_t)(naux * nn) * sizeof(float));
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit, d->mf.rm12,
                                nfit, 0.0f, tmp_v, naux);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                            for (int64_t be = 0; be < e_nblk; be++) {
                                const int64_t e0 = be * e_tile;
                                const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, naux, 1.0f, tmp_v, naux,
                                    vx_w0 + e0, nn, 0.0f, vx_v + e0, nn);
                            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                            for (int64_t p = 0; p < naux; p++) {
                                float *restrict dst = wts_x_aux + p * nn;
                                const float *restrict src_v = vx_v + p * nn;
                                for (int64_t e = 0; e < nn; e++)
                                    dst[e] -= 0.5f * src_v[e];
                            }
                        }
                        gdft_arena_free(am);
                    }
                    const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                    const float *px = p_tot_x_sum + x * nn, *dx = d_scf_x_all + x * nn;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                    for (int64_t p = 0; p < naux; p++) {
                        const float cm = (float)c_mp2[p], cs = (float)c_scf[p];
                        const float cmx = (float)cmp2x[p], csx = (float)cscfx[p];
                        float *restrict dst = wts_x_all + (x * naux + p) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] = wts_x_aux[p * nn + e] + cmx * w->D_f[e] + cm * dx[e] + csx * p_tot_sum[e]
                                + cs * px[e];
                    }
                }
                for (int s = 0; s < 2; s++)
                    gdft_big_free(xk_exp[s]), gdft_big_free(gn0_all[s]);
                free(vm_d);

                /* Block over fitting shells to contract wts_x_all with (mu nu | P)^(y) */
                for (int64_t b = 0; b < ncut; b++) {
                    const int64_t k0 = cut[b], k1 = cut[b + 1];
                    const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                    const int64_t *own = aux_atm + b0;
                    const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    memset(first, 0, (size_t)(3 * nn * nb) * sizeof(float));
                    gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep, keep,
                        0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
                    memset(d3_ao, 0, (size_t)(nx * nb * nn) * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nb > 1)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t A_p = own[p];
                        for (int k = 0; k < 3; k++) {
                            const float *h0k = first + k * nn * nb;
                            for (int A = 0; A < natm; A++) {
                                float *dst = d3_ao + ((3 * A + k) * nb + p) * nn;
                                for (int64_t mu = 0; mu < n; mu++)
                                    for (int64_t nu = 0; nu < n; nu++) {
                                        const float val = h0k[(mu * n + nu) * nb + p];
                                        const float val_t = h0k[(nu * n + mu) * nb + p];
                                        float acc = 0.0f;
                                        if (nuc->fn_atm[mu] == A)
                                            acc -= val;
                                        if (nuc->fn_atm[nu] == A)
                                            acc -= val_t;
                                        if (A_p == A)
                                            acc += val + val_t;
                                        dst[mu * n + nu] = acc;
                                    }
                            }
                        }
                    }
                    {
                        const gdft_mark hm = gdft_arena_mark();
                        const int n_chunks = nthreads > 1 ? nthreads : 1;
                        const int64_t k_tot = nb * nn;
                        float *h_loc = gdft_take_zeros((size_t)(n_chunks * nxu * nx) * sizeof(float));
                        if (h_loc) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
                            for (int t = 0; t < n_chunks; t++) {
                                const int64_t k0 = (k_tot * t) / n_chunks;
                                const int64_t k1 = (k_tot * (t + 1)) / n_chunks;
                                if (k1 > k0)
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, k1 - k0, 1.0f,
                                        wts_x_all + b0 * nn + k0, naux * nn, d3_ao + k0, nb * nn, 0.0f,
                                        h_loc + (int64_t)t * nxu * nx, nx);
                            }
                            for (int t = 0; t < n_chunks; t++) {
                                const float *hl = h_loc + (int64_t)t * nxu * nx;
                                for (int64_t e = 0; e < nxu * nx; e++)
                                    h_resp[e] += (double)hl[e];
                            }
                        }
                        gdft_arena_free(hm);
                    }
                }
            }
            if (opt)
                ci->opt_del(&opt);
            free(cut), free(first), free(keep), free(d3_ao), free(wts_x_all);
            return status;
}

static int mp2_hess_df_2c_resp(const mp2_hess_ctx *ctx, const double *c_out, double wt, double *hess, double *dipd) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
    int status = 0;
            /* Metric 2c response: -sum_{PQ} M_aux^x[PQ] * V^(y)[PQ] */
            double *m_aux_x = calloc((size_t)(naux * naux), sizeof(double));
            double *m_aux_0 = calloc((size_t)(naux * naux), sizeof(double));
            double *vx_d = malloc((size_t)(naux * naux) * sizeof(double));
            double *vm_d = malloc((size_t)(naux * naux) * sizeof(double));
            if (m_aux_x && m_aux_0 && vx_d && vm_d) {
                mp2_metric_to_aux(bl, &d->mf, m_fit, 4.0, m_aux_0, nthreads);
                if ((float)job->func->hyb_x != 0.0f) {
                    const float hyb0 = (ns == 1 ? 1.0f : 0.5f) * (float)job->func->hyb_x;
                    float *mx0 = calloc((size_t)(nfit * nfit), sizeof(float));
                    if (mx0) {
                        for (int s = 0; s < ns; s++) {
                            const int64_t Os = O[s];
                            if (Os <= 0)
                                continue;
                            const float *Cs = w->C_f + s * n * nmo;
                            float *co = malloc((size_t)(n * Os) * sizeof(float));
                            float *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            if (co && xk && yk) {
                                const int sv_mx = mp2_blas_single(bl, nthreads > 1);
                                for (int64_t mu = 0; mu < n; mu++)
                                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                                for (int64_t p = 0; p < nfit; p++) {
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xk + p * n * Os, Os);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xk + p * n * Os, Os, 0.0f, yk + p * n * Os, Os);
                                }
                                mp2_blas_restore(bl, sv_mx);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0f, xk, n * Os, yk, n * Os, 1.0f, mx0, nfit);
                            }
                            free(co), gdft_big_free(xk), gdft_big_free(yk);
                        }
                        mp2_metric_to_aux(bl, &d->mf, mx0, -2.0 * (double)hyb0, m_aux_0, nthreads);
                        free(mx0);
                    }
                }
                double *v_inv_shared = NULL;
                if (!d->mf.low) {
                    v_inv_shared = malloc((size_t)(naux * naux) * sizeof(double));
                    float *vi_f = malloc((size_t)(naux * naux) * sizeof(float));
                    if (v_inv_shared && vi_f) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit,
                            d->mf.rm12, nfit, 0.0f, vi_f, naux);
                        for (int64_t e = 0; e < naux * naux; e++)
                            v_inv_shared[e] = (double)vi_f[e];
                    }
                    free(vi_f);
                }
                const int saved_2c = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark tam = gdft_arena_mark();
                    double *mx = gdft_take((size_t)(naux * naux) * sizeof(double));
                    double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                    double *vm = gdft_take((size_t)(naux * naux) * sizeof(double));
                    double *mv = v_inv_shared ? gdft_take((size_t)(naux * naux) * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic)
                    for (int64_t x = 0; x < nxu; x++) {
                        if (!mx || !vx || !vm || (v_inv_shared && !mv))
                            continue;
                        memset(mx, 0, (size_t)(naux * naux) * sizeof(double));
                        mp2_metric_to_aux(bl, &d->mf, m_fit_x_all + x * nfit * nfit, 4.0, mx, 1);
                        const float *vxf = v2_d + ctx->u_map[x] * naux * naux;
                        for (int64_t e = 0; e < naux * naux; e++)
                            vx[e] = (double)vxf[e];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0, m_aux_0, naux, vx, naux, 0.0,
                            vm, naux);
                        if (d->mf.low)
                            gdft_metfac_solve(bl, &d->mf, vm, naux);
                        else if (v_inv_shared && mv) {
                            memcpy(mv, vm, (size_t)(naux * naux) * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0, mv, naux, v_inv_shared, naux,
                                0.0, vm, naux);
                        }
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t q = 0; q < naux; q++)
                                mx[p * naux + q] -= 0.5 * (vm[p * naux + q] + vm[q * naux + p]);
                        const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t q = 0; q < naux; q++)
                                mx[p * naux + q] += cmp2x[p] * c_scf[q] + c_scf[p] * cmp2x[q]
                                    + c_mp2[p] * cscfx[q] + cscfx[p] * c_mp2[q];
                        const int64_t nn2 = naux * naux;
                        const int64_t tile = 32768;
                        double acc_y[8];
                        for (int64_t y0 = 0; y0 < nx; y0 += 8) {
                            const int64_t yb = y0 + 8 < nx ? 8 : nx - y0;
                            for (int64_t k = 0; k < yb; k++) acc_y[k] = 0.0;
                            for (int64_t e0 = 0; e0 < nn2; e0 += tile) {
                                const int64_t e1 = e0 + tile < nn2 ? e0 + tile : nn2;
                                const double *restrict mx_t = mx + e0;
                                for (int64_t k = 0; k < yb; k++) {
                                    const float *restrict vy = v2_d + (y0 + k) * nn2 + e0;
                                    double a = 0.0;
#pragma omp simd reduction(+ : a)
                                    for (int64_t e = 0; e < e1 - e0; e++)
                                        a += mx_t[e] * (double)vy[e];
                                    acc_y[k] += a;
                                }
                            }
                            for (int64_t k = 0; k < yb; k++)
                                h_resp[x * nx + y0 + k] -= 0.5 * acc_y[k];
                        }
                    }
                    gdft_arena_free(tam);
                }
                if (bl->set_threads && saved_2c > 0)
                    bl->set_threads(saved_2c);
                free(v_inv_shared);
            } else
                status = -1;
            free(m_aux_x), free(m_aux_0), free(vx_d), free(vm_d);
        if (ctx->h_u) {
            const float *rmat = ctx->r_mat;
            for (int A = 0; A < natm; A++) {
                const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
                const float *R = rmat + g * 9;
                for (int B = 0; B < natm; B++) {
                    int Bp = 0;
                    for (int t = 0; t < natm; t++)
                        if (ctx->perm[g * natm + t] == B) { Bp = t; break; }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double sum = 0.0;
                            for (int c = 0; c < 3; c++)
                                for (int d2 = 0; d2 < 3; d2++)
                                    sum += (double)R[a * 3 + c] * ctx->h_u[(3 * u + c) * nx + 3 * Bp + d2] * (double)R[b * 3 + d2];
                            h_mp2[(3 * A + a) * nx + 3 * B + b] += sum;
                        }
                }
            }
        }
        mp2_hess_finalize(natm, nx, wt, h_mp2, hess);
        if (dipd) {
            float *dip = gdft_vec_ints(ci->r, m, m->env, 3, nthreads);
            float *irp = gdft_vec_ints(ci->irp, m, m->env, 9, nthreads);
            if (dip && irp) {
                float *dp = malloc((size_t)(3 * nxu) * sizeof(float));
                if (dp) {
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, nn, 1.0f, p_tot_x_sum, nn, dip, nn, 0.0f, dp, 3);
                    for (int A = 0; A < natm; A++) {
                        const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
                        const float *R = ctx->r_mat + g * 9;
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) {
                                double sum = 0.0;
                                for (int c = 0; c < 3; c++)
                                    for (int d2 = 0; d2 < 3; d2++)
                                        sum += (double)R[a * 3 + c] * (double)dp[(3 * u + c) * 3 + d2] * (double)R[b * 3 + d2];
                                dipd[3 * (3 * A + a) + b] -= wt * sum;
                            }
                    }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            for (int64_t mu = 0; mu < n; mu++) {
                                float s = 0.0f;
                                for (int64_t nu = 0; nu < n; nu++)
                                    s += p_tot_sum[mu * n + nu] * irp[(3 * b + a) * nn + nu * n + mu];
                                dipd[3 * (3 * nuc->fn_atm[mu] + a) + b] += wt * 2.0 * (double)s;
                            }
                        }
                    free(dp);
                }
            }
            free(dip), free(irp);
        }
    return status ? -1 : 0;
}

static int mp2_hess_contract(mp2_hess_ctx *ctx, double wt, double *hess, double *dipd) {
    const int64_t nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux, nxu = ctx->nx_u;
    int status = mp2_hess_ptotx_wmp2x(ctx);
    if (!status) {
        double *c_out = malloc((size_t)(2 * nxu * naux) * sizeof(double));
        float *wts_0_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
        float *wts_0_aux = naux == nfit ? wts_0_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
        float *wts_x_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
        float *wts_x_aux = naux == nfit ? wts_x_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
        if (!c_out || !wts_0_fit || !wts_0_aux || !wts_x_fit || !wts_x_aux)
            status = -1;
        else {
            status = mp2_hess_df_resp_c(ctx, c_out);
            if (!status) {
                mp2_hess_wts0_fit(ctx, wts_0_fit, wts_0_aux);
                status = mp2_hess_df_3c_resp(ctx, c_out, wts_0_aux, wts_x_fit, wts_x_aux);
                if (!status)
                    status = mp2_hess_df_2c_resp(ctx, c_out, wt, hess, dipd);
            }
        }
        gdft_big_free(wts_0_fit);
        if (wts_0_aux != wts_0_fit)
            gdft_big_free(wts_0_aux);
        gdft_big_free(wts_x_fit);
        if (wts_x_aux != wts_x_fit)
            gdft_big_free(wts_x_aux);
        free(c_out);
    }
    return status ? -1 : 0;
}
int gdft_mp2_hess(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, double wt, double *hess, double *dipd) {
    GDFT_SPAN_FN("drv");
    if (!w->dfb || w->df.pack || !nuc || !hess)
        return -1;
    mp2_hess_ctx ctx = {
        .w = w, .job = job, .m = m, .grid = grid, .nuc = nuc,
        .bl = job->bl, .ci = job->ci, .d = &w->df,
        .nthreads = job->nthreads, .ns = m->nspin, .natm = m->natm,
        .n = w->n, .nmo = w->nmo, .nn = w->n * w->n,
        .nfit = w->df.nfit, .naux = w->df.mf.naux, .nx = 3 * (int64_t)m->natm,
    };
    {
        gdft_pg_orb pgo;
        if (gdft_pg_orbits(m->natm, m->z, m->xyz_f, job->bl, GDFT_PG_TOL, &pgo) != 0)
            return -1;
        double *h_u = pgo.nu < m->natm ? calloc((size_t)(pgo.nx_u * 3 * m->natm), sizeof(double)) : NULL;
        if (pgo.nu < m->natm && !h_u) {
            gdft_pg_orbits_free(&pgo);
            return -1;
        }
        ctx.nu = pgo.nu, ctx.nx_u = pgo.nx_u, ctx.nabel = pgo.nabel;
        ctx.u_map = pgo.u_map, ctx.rep_atm = pgo.rep_atm, ctx.atm_orbit = pgo.atm_orbit;
        ctx.atm_g = pgo.atm_g, ctx.perm = pgo.perm, ctx.r_mat = pgo.r_mat, ctx.h_u = h_u;
    }
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    ctx.core = frz > nzc ? frz : nzc;
    for (int s = 0; s < ctx.ns; s++) {
        ctx.O[s] = m->nel[s];
        ctx.o[s] = ctx.O[s] - ctx.core;
        ctx.v[s] = ctx.nmo - ctx.O[s];
        ctx.off[s + 1] = ctx.off[s] + ctx.O[s] * ctx.v[s];
    }
    ctx.dim = ctx.off[ctx.ns];
    if (ctx.o[0] <= 0 && ctx.o[1] <= 0) {
        mp2_hess_ctx_free(&ctx);
        return 0;
    }

    const int saved_mp2_bl = mp2_blas_single(ctx.bl, ctx.nthreads > 1);
    int status = mp2_hess_unrel(&ctx);
    if (!status)
        status = mp2_hess_explicit(&ctx);
    if (!status)
        status = mp2_hess_resp(&ctx);
    if (!status)
        status = mp2_hess_contract(&ctx, wt, hess, dipd);
    mp2_blas_restore(ctx.bl, saved_mp2_bl);
    mp2_hess_ctx_free(&ctx);
    return status ? -1 : 0;
}

/* Raw 2e DF gradient from AO fitting weights wts_fit (nfit, n, n) and metric m_fit (nfit, nfit) with scale_m. */
int gdft_df_grad_2e_raw(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const float *wts_fit,
    const float *m_fit, double scale_m, double *grad) {
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const gdft_dfit *d = &w->df;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nn = n * n, nfit = d->nfit, naux = d->mf.naux;
    const int64_t norb = m->nbas, nax = d->nsh - norb;
    float *wts = naux == nfit ? (float *)wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
    float *schw = malloc((size_t)(norb * norb) * sizeof(float));
    float *orb = calloc((size_t)(3 * norb), sizeof(float)), *aux = calloc((size_t)(3 * nax), sizeof(float));
    float *coeff_zero = calloc((size_t)naux, sizeof(float));
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int bad = !wts || !schw || !orb || !aux || !coeff_zero || !metric || !deriv || !rows;
    if (!bad) {
        if (!d->mf.low)
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, wts_fit, nn, 0.0f, wts, nn);
        else {
            if (wts != wts_fit)
                memcpy(wts, wts_fit, (size_t)(naux * nn) * sizeof(float));
            gdft_metfac_rx(bl, &d->mf, nn, wts, nthreads);
        }
        mp2_metric_to_aux(bl, &d->mf, m_fit, scale_m, metric, nthreads);
        for (int64_t e = 0; e < norb * norb; e++)
            schw[e] = (float)w->schwarz[e];
        void *opt = NULL;
        ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
        if (opt && w1 > 0 && w2 > 0) {
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w1, d->offs, ao_sh, aux_sh, wts, coeff_zero, w->D_f, n,
                schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            ci->opt_del(&opt);
            gdft_int_mat(ci->iperi2c, 0, w2, deriv, d->offs, aux_sh, aux_sh, 0, 3, naux, naux, (int *)m->atm, m->natm,
                d->bas, d->nsh, d->env, nthreads);
            gdft_metric_grad(deriv, metric, naux, rows, nthreads);
            for (int64_t s = 0; s < d->nsh; s++) {
                const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        grad[3 * a + k] -= 2.0 * (double)orb[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux[3 * (s - norb) + k];
                    for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                        tot += rows[3 * p + k];
                    grad[3 * a + k] += tot;
                }
            }
        } else {
            if (opt)
                ci->opt_del(&opt);
            bad = 1;
        }
    }
    if (wts != wts_fit)
        gdft_big_free(wts);
    free(schw), free(orb), free(aux), free(coeff_zero), free(metric), free(deriv), free(rows);
    return bad ? -1 : 0;
}

/* General DF post-HF analytic gradient from restricted MO active-space 1-PDM (p_oo, p_vv, optional p_ov)
 * and 4-index 2-PDM gamma_mo (nact^4) normalized so E_2e_corr = 0.5 * sum_{pqrs} gamma_mo[p,q,r,s] (pq|rs). */
int gdft_posthf_grad_from_rdm(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core, int64_t oo,
    int64_t vv, const float *p_oo, const float *p_vv, const float *p_ov, const float *gamma_mo, double *grad) {
    if (!w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0)
        return 0;

    float *b_act = gdft_big_alloc((size_t)(nfit * na2) * sizeof(float));
    float *g_act = gdft_big_alloc((size_t)(nfit * na2) * sizeof(float));
    float *b_full = gdft_big_alloc((size_t)(nfit * nmo * nact) * sizeof(float));
    float *m_fit = calloc((size_t)(nfit * nfit), sizeof(float));
    float *y_pq = calloc((size_t)(nmo * nact), sizeof(float));
    float *p_oo_full = calloc((size_t)(O * O + 1), sizeof(float));
    float *p_unrel = calloc((size_t)nn, sizeof(float)), *v_unrel = calloc((size_t)nn, sizeof(float));
    float *p_tot = calloc((size_t)nn, sizeof(float)), *v_tot = calloc((size_t)nn, sizeof(float));
    float *rhs = calloc((size_t)(dim + 1), sizeof(float)), *z_sol = calloc((size_t)(dim + 1), sizeof(float));
    float *w_mo = calloc((size_t)(nmo * nmo), sizeof(float)), *w_ao = calloc((size_t)nn, sizeof(float));
    float *part = calloc((size_t)(3 * m->natm), sizeof(float));
    int status = !b_act || !g_act || !b_full || !m_fit || !y_pq || !p_oo_full || !p_unrel || !v_unrel || !p_tot
        || !v_tot || !rhs || !z_sol || !w_mo || !w_ao || !part;

    if (!status) {
        gdft_df_bpq(bl, nfit, n, nmo, core, nact, w->dfb, w->C_f, b_act);
        /* b_full[P, p, q] for p in [0, nmo), q in [core, core+nact) */
        const gdft_mark am = gdft_arena_mark();
        float *c_act = gdft_take((size_t)(n * nact) * sizeof(float));
        float *tmp = gdft_take((size_t)(nmo * n) * sizeof(float));
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(float));
        for (int64_t P = 0; P < nfit; P++) {
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0f, w->C_f, nmo, w->dfb + P * nn, n, 0.0f, tmp, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0f, tmp, n, c_act, nact, 0.0f,
                b_full + P * nmo * nact, nact);
        }
        gdft_arena_free(am);

        /* g_act[P, pq] = 0.25 * sum_{rs} b_act[P, rs] * gamma_mo[rs, pq] so E_2e = 2 * sum g_act * b_act */
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, na2, na2, 0.25f, b_act, na2, gamma_mo, na2, 0.0f, g_act, na2);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0f, g_act, na2, b_act, na2, 0.0f, m_fit, nfit);
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = P + 1; Q < nfit; Q++) {
                const float avg = 0.5f * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
                m_fit[P * nfit + Q] = avg, m_fit[Q * nfit + P] = avg;
            }
        /* y_pq[p, q] = 2 * sum_{P, r} b_full[P, p, r] * g_act[P, q, r] (for p in [0, nmo), q in [0, nact)) */
        for (int64_t P = 0; P < nfit; P++)
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 2.0f, b_full + P * nmo * nact, nact,
                g_act + P * na2, nact, 1.0f, y_pq, nact);

        /* Core-active p_oo and Z-vector RHS */
        for (int64_t m_idx = 0; m_idx < core; m_idx++) {
            const float em = (float)w->eps[m_idx];
            for (int64_t a = 0; a < vv; a++)
                rhs[m_idx * vv + a] = 0.5f * y_pq[m_idx * nact + oo + a];
            for (int64_t i = 0; i < oo; i++) {
                const float val = y_pq[m_idx * nact + i] / (2.0f * ((float)w->eps[core + i] - em));
                p_oo_full[m_idx * O + (core + i)] = val;
                p_oo_full[(core + i) * O + m_idx] = val;
            }
        }
        for (int64_t i = 0; i < oo; i++) {
            for (int64_t j = 0; j < oo; j++)
                p_oo_full[(core + i) * O + (core + j)] = p_oo[i * oo + j];
            for (int64_t a = 0; a < vv; a++) {
                const float lia = y_pq[(O + a) * nact + i] - y_pq[(core + i) * nact + oo + a];
                rhs[(core + i) * vv + a] = -0.5f * lia;
            }
        }

        /* Backtransform p_unrel (p_oo_full + p_vv + optional p_ov) */
        const gdft_mark am2 = gdft_arena_mark();
        float *co = gdft_take((size_t)(n * O) * sizeof(float)), *cv = gdft_take((size_t)(n * vv + 1) * sizeof(float));
        float *tmo = gdft_take((size_t)(n * nmo) * sizeof(float)), *ov_ao = gdft_take((size_t)nn * sizeof(float));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * O, w->C_f + mu * nmo, (size_t)O * sizeof(float));
            memcpy(cv + mu * vv, w->C_f + mu * nmo + O, (size_t)vv * sizeof(float));
        }
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, O, 1.0f, co, O, p_oo_full, O, 0.0f, tmo, O);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0f, tmo, O, co, O, 0.0f, p_unrel, n);
        if (vv > 0) {
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, vv, 1.0f, cv, vv, p_vv, vv, 0.0f, tmo, vv);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0f, tmo, vv, cv, vv, 1.0f, p_unrel, n);
            if (p_ov) {
                float *cao = gdft_take((size_t)(n * oo) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(cao + mu * oo, w->C_f + mu * nmo + core, (size_t)oo * sizeof(float));
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, oo, 1.0f, cao, oo, p_ov, vv, 0.0f, tmo, vv);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0f, tmo, vv, cv, vv, 0.0f, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_unrel[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
        }
        status = mp2_fock_resp(w, job, m, NULL, (const float *const *)&p_unrel, NULL, &v_unrel);
        if (!status && O > 0 && vv > 0) {
            float *gov = gdft_take((size_t)(O * vv) * sizeof(float));
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0f, co, O, v_unrel, n, 0.0f, tmo, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, vv, n, 1.0f, tmo, n, cv, vv, 0.0f, gov, vv);
            for (int64_t e = 0; e < O * vv; e++)
                rhs[e] -= gov[e];
        }
        if (!status && dim > 0)
            status = gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol);
        if (!status) {
            memcpy(p_tot, p_unrel, (size_t)nn * sizeof(float));
            if (O > 0 && vv > 0) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, O, 1.0f, co, O, z_sol, vv, 0.0f, tmo, vv);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0f, tmo, vv, cv, vv, 0.0f, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_tot[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
            status = mp2_fock_resp(w, job, m, NULL, (const float *const *)&p_tot, NULL, &v_tot);
        }
        if (!status) {
            float *goo = gdft_take((size_t)(O * O) * sizeof(float));
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0f, co, O, v_tot, n, 0.0f, tmo, n);
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0f, tmo, n, co, O, 0.0f, goo, O);
            for (int64_t i = 0; i < O; i++)
                for (int64_t j = 0; j < O; j++) {
                    float yij = 0.0f;
                    if (j >= core) yij += y_pq[i * nact + (j - core)];
                    if (i >= core) yij += y_pq[j * nact + (i - core)];
                    w_mo[i * nmo + j] = 0.25f * yij + (goo[i * O + j] + goo[j * O + i])
                        + 0.5f * (float)(w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
                }
            for (int64_t a = 0; a < vv; a++)
                for (int64_t b = 0; b < vv; b++) {
                    const float yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                    w_mo[(O + a) * nmo + (O + b)] = 0.25f * yab
                        + 0.5f * (float)(w->eps[O + a] + w->eps[O + b]) * p_vv[a * vv + b];
                }
            for (int64_t i = 0; i < O; i++)
                for (int64_t a = 0; a < vv; a++) {
                    const float yia = i >= core ? y_pq[(O + a) * nact + (i - core)] : y_pq[i * nact + oo + a];
                    const float pov = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0f;
                    const float wia = 0.5f * yia + (float)w->eps[i] * z_sol[i * vv + a]
                        + 0.5f * (float)(w->eps[i] + w->eps[O + a]) * pov;
                    w_mo[i * nmo + (O + a)] = wia;
                    w_mo[(O + a) * nmo + i] = wia;
                }
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0f, w->C_f, nmo, w_mo, nmo, 0.0f, tmo, nmo);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0f, tmo, nmo, w->C_f, nmo, 0.0f, w_ao, n);
        }
        gdft_arena_free(am2);
    }

    if (!status)
        status = gdft_grad_1e(job, m, p_tot, w_ao, nthreads, part);
    if (!status) {
        /* 2e gradient: transform g_act (with 2*(ao + ao^T)) to wts_fit, plus HF-exchange cross term via mp2_grad_2e */
        float *g_ov_dummy = calloc((size_t)(oo * nfit * vv + 1), sizeof(float));
        /* Use mp2_grad_2e by passing g_act? Wait: mp2_grad_2e expects gamma[o, nfit, v] (ov only).
         * For general pqrs, build wts_fit directly from g_act + Coulomb + HF exchange! */
        float *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
        if (!wts_fit || !g_ov_dummy)
            status = -1;
        else {
            const gdft_mark am3 = gdft_arena_mark();
            float *c_act = gdft_take((size_t)(n * nact) * sizeof(float));
            float *gn = gdft_take((size_t)(nact * n) * sizeof(float));
            float *ao = gdft_take((size_t)nn * sizeof(float));
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(float));
            for (int64_t P = 0; P < nfit; P++) {
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0f, g_act + P * na2, nact, c_act, nact, 0.0f, gn, n);
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0f, c_act, nact, gn, n, 0.0f, ao, n);
                float *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] = 2.0f * (ao[a * n + b] + ao[b * n + a]);
            }
            /* Add HF Coulomb (c_corr * D_HF + c_scf * p_tot) and HF exchange (-1.0 * K cross term) */
            double *d_in = gdft_take((size_t)(2 * nn) * sizeof(double));
            double *c_out = gdft_take((size_t)(2 * w->df.mf.naux) * sizeof(double));
            for (int64_t e = 0; e < nn; e++)
                d_in[e] = (double)p_tot[e], d_in[nn + e] = w->D[e];
            gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, d_in, 2, c_out, NULL, nthreads);
            const int64_t naux = w->df.mf.naux;
            float *wts = naux == nfit ? wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
            if (!wts)
                status = -1;
            else {
                /* Add exchange cross-term: -2 * C_o^T B^P p_tot C_o to m_fit and -1.0 * sym(C_o (B^P C_o)^T p_tot) to wts_fit? */
                /* Actually, build exchange in fit space BEFORE metfac_rx! */
                float *co_f = gdft_take((size_t)(n * O) * sizeof(float));
                float *xk = gdft_big_alloc((size_t)(nfit * n * O) * sizeof(float));
                float *yk = gdft_big_alloc((size_t)(nfit * n * O) * sizeof(float));
                if (co_f && xk && yk && O > 0) {
                    for (int64_t mu = 0; mu < n; mu++)
                        memcpy(co_f + mu * O, w->C_f + mu * nmo, (size_t)O * sizeof(float));
                    for (int64_t P = 0; P < nfit; P++) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0f, w->dfb + P * nn, n, co_f, O, 0.0f, xk + P * n * O, O);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0f, p_tot, n, xk + P * n * O, O, 0.0f, yk + P * n * O, O);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0f, yk + P * n * O, O, co_f, O, 0.0f, ao, n);
                        float *dst = wts_fit + P * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -0.5f, xk, n * O, yk, n * O, 1.0f, m_fit, nfit);
                }
                gdft_big_free(xk), gdft_big_free(yk);
                if (!w->df.mf.low)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, w->df.mf.rm12, nfit, wts_fit, nn, 0.0f, wts, nn);
                else {
                    if (wts != wts_fit)
                        memcpy(wts, wts_fit, (size_t)(naux * nn) * sizeof(float));
                    gdft_metfac_rx(bl, &w->df.mf, nn, wts, nthreads);
                }
                for (int64_t P = 0; P < naux; P++) {
                    const float cm = (float)c_out[P], cs = (float)c_out[naux + P];
                    float *dst = wts + P * nn;
                    for (int64_t e = 0; e < nn; e++)
                        dst[e] += cm * w->D_f[e] + cs * p_tot[e];
                }
                /* Now run 3c + 2c gradient with pre-transformed wts and metric (including c_out * c_scf^T) */
                double *metric = calloc((size_t)(naux * naux), sizeof(double));
                float *schw = malloc((size_t)(m->nbas * m->nbas) * sizeof(float));
                float *orb = calloc((size_t)(3 * m->nbas), sizeof(float));
                float *aux = calloc((size_t)(3 * (w->df.nsh - m->nbas)), sizeof(float));
                float *cz = calloc((size_t)naux, sizeof(float));
                double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double));
                double *rows = malloc((size_t)(3 * naux) * sizeof(double));
                if (!metric || !schw || !orb || !aux || !cz || !deriv || !rows)
                    status = -1;
                else {
                    mp2_metric_to_aux(bl, &w->df.mf, m_fit, 4.0, metric, nthreads);
                    for (int64_t e = 0; e < m->nbas * m->nbas; e++)
                        schw[e] = (float)w->schwarz[e];
                    for (int64_t P = 0; P < naux; P++)
                        for (int64_t Q = 0; Q < naux; Q++)
                            metric[P * naux + Q] += c_out[P] * c_out[naux + Q] + c_out[naux + P] * c_out[Q];
                    void *opt = NULL;
                    job->ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t w1 = gdft_query_work(job->ci->iperi3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t w2 = gdft_query_work(job->ci->iperi2c, 2, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t ao_sh[2] = { 0, m->nbas }, aux_sh[2] = { m->nbas, w->df.nsh };
                    gdft_3c_grad(job->ci->iperi3c, (int64_t)opt, w1, w->df.offs, ao_sh, aux_sh, wts, cz, w->D_f, n,
                        schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env, nthreads);
                    job->ci->opt_del(&opt);
                    gdft_int_mat(job->ci->iperi2c, 0, w2, deriv, w->df.offs, aux_sh, aux_sh, 0, 3, naux, naux,
                        (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env, nthreads);
                    gdft_metric_grad(deriv, metric, naux, rows, nthreads);
                    for (int64_t s = 0; s < w->df.nsh; s++) {
                        const int a = w->df.bas[s * BAS_SLOTS + ATOM_OF];
                        for (int k = 0; k < 3; k++) {
                            if (s < m->nbas) {
                                part[3 * a + k] -= 2.0f * orb[3 * s + k];
                                continue;
                            }
                            double tot = -(double)aux[3 * (s - m->nbas) + k];
                            for (int64_t p = w->df.offs[s] - n; p < w->df.offs[s + 1] - n; p++)
                                tot += rows[3 * p + k];
                            part[3 * a + k] += (float)tot;
                        }
                    }
                }
                free(metric), free(schw), free(orb), free(aux), free(cz), free(deriv), free(rows);
            }
            if (wts != wts_fit)
                gdft_big_free(wts);
            gdft_arena_free(am3);
        }
        gdft_big_free(wts_fit), free(g_ov_dummy);
    }

    if (!status)
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += (double)part[i];

    gdft_big_free(b_act), gdft_big_free(g_act), gdft_big_free(b_full);
    free(m_fit), free(y_pq), free(p_oo_full), free(p_unrel), free(v_unrel), free(p_tot), free(v_tot);
    free(rhs), free(z_sol), free(w_mo), free(w_ao), free(part);
    return status;
}
