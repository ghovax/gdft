#include "priv.h"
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

int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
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
#pragma omp for schedule(static)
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
                enum { MP2_TILE = 16 };
                float kt[MP2_TILE * MP2_TILE];
                for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
                    const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
                    /* Diagonal tile [a0..a0+na) x [a0..a0+na) */
                    for (int64_t bi = 0; bi < na; bi++) {
                        const float *restrict kb = k_ab + (a0 + bi) * v + a0;
                        for (int64_t ai = 0; ai < na; ai++)
                            kt[ai * MP2_TILE + bi] = kb[ai];
                    }
                    float diag_e = 0.0f;
                    for (int64_t ai = 0; ai < na; ai++) {
                        const float eija = eij - ev[a0 + ai];
                        const float *restrict ka = k_ab + (a0 + ai) * v + a0;
                        const float *restrict ktr = kt + ai * MP2_TILE;
                        const float *restrict evb = ev + a0;
                        float row_e = 0.0f;
#pragma omp simd reduction(+ : row_e)
                        for (int64_t bi = 0; bi < na; bi++) {
                            const float kab = ka[bi], kba = ktr[bi];
                            row_e += kab * (2.0f * kab - kba) / (eija - evb[bi]);
                        }
                        diag_e += row_e;
                    }
                    pair_e += (double)diag_e;
                    /* Off-diagonal tiles: combine (a,b) and (b,a) with shared denominator */
                    for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
                        const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
                        for (int64_t bi = 0; bi < nb; bi++) {
                            const float *restrict kb = k_ab + (b0 + bi) * v + a0;
                            for (int64_t ai = 0; ai < na; ai++)
                                kt[ai * MP2_TILE + bi] = kb[ai];
                        }
                        float tile_e = 0.0f;
                        for (int64_t ai = 0; ai < na; ai++) {
                            const float eija = eij - ev[a0 + ai];
                            const float *restrict ka = k_ab + (a0 + ai) * v + b0;
                            const float *restrict ktr = kt + ai * MP2_TILE;
                            const float *restrict evb = ev + b0;
                            float row_e = 0.0f;
#pragma omp simd reduction(+ : row_e)
                            for (int64_t bi = 0; bi < nb; bi++) {
                                const float kab = ka[bi], kba = ktr[bi];
                                row_e += 2.0f * (kab * kab + kba * kba - kab * kba) / (eija - evb[bi]);
                            }
                            tile_e += row_e;
                        }
                        pair_e += (double)tile_e;
                    }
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
#pragma omp for schedule(static)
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
                enum { MP2_TILE = 16 };
                float kt[MP2_TILE * MP2_TILE];
                for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
                    const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
                    for (int64_t bi = 0; bi < na; bi++) {
                        const float *restrict kb = k_ab + (a0 + bi) * v + a0;
                        for (int64_t ai = 0; ai < na; ai++)
                            kt[ai * MP2_TILE + bi] = kb[ai];
                    }
                    float diag_e = 0.0f;
                    for (int64_t ai = 0; ai < na; ai++) {
                        const float eija = eij - ev[a0 + ai];
                        const float *restrict ka = k_ab + (a0 + ai) * v + a0;
                        const float *restrict ktr = kt + ai * MP2_TILE;
                        const float *restrict evb = ev + a0;
                        float row_e = 0.0f;
#pragma omp simd reduction(+ : row_e)
                        for (int64_t bi = ai + 1; bi < na; bi++) {
                            const float diff = ka[bi] - ktr[bi];
                            row_e += diff * diff / (eija - evb[bi]);
                        }
                        diag_e += row_e;
                    }
                    pair_e += (double)diag_e;
                    for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
                        const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
                        for (int64_t bi = 0; bi < nb; bi++) {
                            const float *restrict kb = k_ab + (b0 + bi) * v + a0;
                            for (int64_t ai = 0; ai < na; ai++)
                                kt[ai * MP2_TILE + bi] = kb[ai];
                        }
                        float tile_e = 0.0f;
                        for (int64_t ai = 0; ai < na; ai++) {
                            const float eija = eij - ev[a0 + ai];
                            const float *restrict ka = k_ab + (a0 + ai) * v + b0;
                            const float *restrict ktr = kt + ai * MP2_TILE;
                            const float *restrict evb = ev + b0;
                            float row_e = 0.0f;
#pragma omp simd reduction(+ : row_e)
                            for (int64_t bi = 0; bi < nb; bi++) {
                                const float diff = ka[bi] - ktr[bi];
                                row_e += diff * diff / (eija - evb[bi]);
                            }
                            tile_e += row_e;
                        }
                        pair_e += (double)tile_e;
                    }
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
#pragma omp for schedule(static)
            for (int64_t idx = 0; idx < npairs; idx++) {
                const int64_t i = idx / ob, j = idx % ob;
                const float *bi = ba + i * nfit * va, *bj = bb + j * nfit * vb;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, bi, va, bj, vb, 0.0f, k_ab, vb);
                const float eij = (float)w->eps[core + i] + (float)w->eps[n + core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < va; a++) {
                    const float eija = eij - (float)w->eps[core + oa + a];
                    const float *restrict ka = k_ab + a * vb;
                    float row_e = 0.0f;
#pragma omp simd reduction(+ : row_e)
                    for (int64_t b = 0; b < vb; b++)
                        row_e += ka[b] * ka[b] / (eija - evb[b]);
                    pair_e += (double)row_e;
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
int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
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
            const int nth_k = nthreads > 1 ? nthreads : 1;
            const size_t k_stride = ((size_t)nn + 15u) & ~(size_t)15u;
            const gdft_mark kmark = gdft_arena_mark();
            float *k_parts = gdft_take_zeros((size_t)nth_k * k_stride * sizeof(float));
#pragma omp parallel num_threads(nth_k)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *tmp = gdft_take((size_t)nn * sizeof(float));
                float *loc = k_parts + (size_t)gdft_tid() * k_stride;
#pragma omp for schedule(static) nowait
                for (int64_t p = 0; p < nfit; p++) {
                    const float *bp = w->dfb + p * nn;
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, bp, n, p_ao[s], n, 0.0f, tmp, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, tmp, n, bp, n, 1.0f, loc, n);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_k; t++) {
                const float *loc = k_parts + (size_t)t * k_stride;
                for (int64_t e = 0; e < nn; e++)
                    k_mat[e] += loc[e];
            }
            gdft_arena_free(kmark);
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
                /* p_ao[0] is spin-summed (2 * P_alpha), whereas td_kern_map(ns=1) maps d(rho_alpha) -> d(v_alpha). */
                for (int64_t e = 0; e < nc * np; e++)
                    f_out[e] *= 0.5f;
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
int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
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
#pragma omp for schedule(static)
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
                    for (int64_t e = 0; e < nc * np; e++)
                        f_out[x * 5 * np + e] *= 0.5f;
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
int mp2_metric_to_aux(const gdft_blas *bl, const gdft_metfac *mf, const float *m_fit, double scale,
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
int mp2_pdm_rmp2(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const float *b_ov, float *p_oo, float *p_vv, float *gamma, int nthreads) {
    const int64_t vv2 = vv * vv;
    float *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    float *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(float));
    if (!t_buf || !tt_buf)
        return gdft_big_free(t_buf), gdft_big_free(tt_buf), -1;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    /* Reuse pv_parts across all j (eliminates oo redundant zeroings & reductions) and use dynamic scheduling. */
    const int nth_p = nthreads > 1 ? nthreads : 1;
    const size_t pv_stride = ((size_t)vv2 + 15u) & ~(size_t)15u;
    const gdft_mark pmark = gdft_arena_mark();
    float *pv_parts = gdft_take_zeros((size_t)nth_p * pv_stride * sizeof(float));
    float *ev_shared = gdft_take((size_t)vv * sizeof(float));
    for (int64_t a = 0; a < vv; a++)
        ev_shared[a] = (float)eps[core + oo + a];
    for (int64_t j = 0; j < oo; j++) {
        const float *bj = b_ov + j * nfit * vv;
        const float ej = (float)eps[core + j];
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nth_p)
        {
            float *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < oo; i++) {
                const float *bi = b_ov + i * nfit * vv;
                float *ti = t_buf + i * vv2, *tti = tt_buf + i * vv2;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0f, bi, vv, bj, vv, 0.0f, ti, vv);
                const float eij = (float)eps[core + i] + ej;
                for (int64_t a = 0; a < vv; a++) {
                    const float eija = eij - ev_shared[a];
                    float *restrict tar = ti + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tar[b] /= (eija - ev_shared[b]);
                }
                for (int64_t a = 0; a < vv; a++) {
                    const float *restrict tar = ti + a * vv;
                    float *restrict ttr = tti + a * vv;
for (int64_t b = 0; b < vv; b++)
                        ttr[b] = 2.0f * tar[b] - ti[b * vv + a];
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0f, tti, vv, ti, vv, 1.0f, pv_loc, vv);
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0f, bj, vv, tti, vv, 1.0f,
                    gamma + i * nfit * vv, vv);
            }
        }
        if (bl->set_threads)
            bl->set_threads(saved > 0 ? saved : nthreads);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0f, tt_buf, vv2, t_buf, vv2, 1.0f, p_oo, oo);
    }
    for (int t = 0; t < nth_p; t++) {
        const float *pv_loc = pv_parts + (size_t)t * pv_stride;
        for (int64_t e = 0; e < vv2; e++)
            p_vv[e] += pv_loc[e];
    }
    gdft_arena_free(pmark);
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    return 0;
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for unrestricted MP2. */
int mp2_pdm_ump2(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o, const int64_t *v,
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
            const int nth_s = nthreads > 1 ? nthreads : 1;
            const size_t pv_stride = ((size_t)vs2 + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            float *pv_parts = gdft_take_zeros((size_t)nth_s * pv_stride * sizeof(float));
#pragma omp parallel num_threads(nth_s)
            {
                const gdft_mark tmark = gdft_arena_mark();
                float *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
                float *k_loc = gdft_take((size_t)vs2 * sizeof(float));
                float *ev = gdft_take((size_t)vs * sizeof(float));
                for (int64_t a = 0; a < vs; a++)
                    ev[a] = (float)es[core + os + a];
#pragma omp for schedule(static)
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
                        for (int64_t b = 0; b < vs; b++)
                            tar[b] = (ka[b] - k_loc[b * vs + a]) / (eija - ev[b]);
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, vs, vs, vs, 0.5f, ti, vs, ti, vs, 1.0f, pv_loc, vs);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vs, vs, 0.5f, bj, vs, ti, vs, 1.0f,
                        gamma[s] + i * nfit * vs, vs);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_s; t++) {
                const float *pv_loc = pv_parts + (size_t)t * pv_stride;
                for (int64_t e = 0; e < vs2; e++)
                    p_vv[s][e] += pv_loc[e];
            }
            gdft_arena_free(pmark);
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
            const int nth_ab = nthreads > 1 ? nthreads : 1;
            const size_t pva_stride = ((size_t)(va * va) + 15u) & ~(size_t)15u;
            const size_t pvb_stride = ((size_t)(vb * vb) + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            float *pva_parts = gdft_take_zeros((size_t)nth_ab * pva_stride * sizeof(float));
            float *pvb_parts = gdft_take_zeros((size_t)nth_ab * pvb_stride * sizeof(float));
#pragma omp parallel num_threads(nth_ab)
            {
                const int tid = gdft_tid();
                const gdft_mark tmark = gdft_arena_mark();
                float *pva_loc = pva_parts + (size_t)tid * pva_stride;
                float *pvb_loc = pvb_parts + (size_t)tid * pvb_stride;
                float *evb = gdft_take((size_t)vb * sizeof(float));
                for (int64_t b = 0; b < vb; b++)
                    evb[b] = (float)eps[n + core + ob + b];
#pragma omp for schedule(static)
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
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_ab; t++) {
                const float *pva_loc = pva_parts + (size_t)t * pva_stride;
                const float *pvb_loc = pvb_parts + (size_t)t * pvb_stride;
                for (int64_t e = 0; e < va * va; e++)
                    p_vv[0][e] += pva_loc[e];
                for (int64_t e = 0; e < vb * vb; e++)
                    p_vv[1][e] += pvb_loc[e];
            }
            gdft_arena_free(pmark);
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
#pragma omp for schedule(static)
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
int mp2_xc_setup(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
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
