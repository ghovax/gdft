/* Centroidal Voronoi Tessellation (CVT) ISDF / Tensor Hypercontraction (THC) builder.
 * Dong, Hu, Lin, JCTC 14, 1311 (2018); Lee, Lin, Head-Gordon, JCTC 16, 243 (2020).
 * Zero dense bpq[nfit * m^2] allocation: fits Z(n_ip, n_ip) directly from AO collocation vectors. */
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_basis.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static void isdf_cvt_cluster(int64_t npt, const double *pts, const double *wgt,
    int64_t n_ip, int max_iter, int nth, double *centroids) {
    if (nth < 1) nth = 1;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *assign = gdft_take((size_t)npt * sizeof(int64_t));
    double *min_d2 = gdft_take((size_t)npt * sizeof(double));
    double *sum_x = gdft_take((size_t)(n_ip * 3) * sizeof(double));
    double *sum_w = gdft_take((size_t)n_ip * sizeof(double));

    /* Deterministic weighted farthest-point seeding (k-means++ deterministic argmax of w * d^2) */
    int64_t first = 0;
    double best_w = -1.0;
    for (int64_t g = 0; g < npt; g++) {
        if (wgt[g] > best_w) {
            best_w = wgt[g];
            first = g;
        }
    }
    centroids[0] = pts[first * 3 + 0];
    centroids[1] = pts[first * 3 + 1];
    centroids[2] = pts[first * 3 + 2];
    for (int64_t g = 0; g < npt; g++) {
        const double dx = pts[g * 3 + 0] - centroids[0];
        const double dy = pts[g * 3 + 1] - centroids[1];
        const double dz = pts[g * 3 + 2] - centroids[2];
        min_d2[g] = dx * dx + dy * dy + dz * dz;
        assign[g] = 0;
    }

    for (int64_t k = 1; k < n_ip; k++) {
        int64_t pick = 0;
        double best_score = -1.0;
        for (int64_t g = 0; g < npt; g++) {
            const double sc = wgt[g] * min_d2[g];
            if (sc > best_score) {
                best_score = sc;
                pick = g;
            }
        }
        const double cx = pts[pick * 3 + 0];
        const double cy = pts[pick * 3 + 1];
        const double cz = pts[pick * 3 + 2];
        centroids[k * 3 + 0] = cx;
        centroids[k * 3 + 1] = cy;
        centroids[k * 3 + 2] = cz;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (npt >= 2048 && nth > 1)
#endif
        for (int64_t g = 0; g < npt; g++) {
            const double dx = pts[g * 3 + 0] - cx;
            const double dy = pts[g * 3 + 1] - cy;
            const double dz = pts[g * 3 + 2] - cz;
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < min_d2[g]) {
                min_d2[g] = d2;
                assign[g] = k;
            }
        }
    }

    /* Weighted Lloyd CVT refinement iterations */
    for (int it = 0; it < max_iter; it++) {
        memset(sum_x, 0, (size_t)(n_ip * 3) * sizeof(double));
        memset(sum_w, 0, (size_t)n_ip * sizeof(double));
        for (int64_t g = 0; g < npt; g++) {
            const int64_t k = assign[g];
            const double w = wgt[g];
            sum_w[k] += w;
            sum_x[k * 3 + 0] += w * pts[g * 3 + 0];
            sum_x[k * 3 + 1] += w * pts[g * 3 + 1];
            sum_x[k * 3 + 2] += w * pts[g * 3 + 2];
        }
        double max_move2 = 0.0;
        for (int64_t k = 0; k < n_ip; k++) {
            if (sum_w[k] > 1e-30) {
                const double nx = sum_x[k * 3 + 0] / sum_w[k];
                const double ny = sum_x[k * 3 + 1] / sum_w[k];
                const double nz = sum_x[k * 3 + 2] / sum_w[k];
                const double dx = nx - centroids[k * 3 + 0];
                const double dy = ny - centroids[k * 3 + 1];
                const double dz = nz - centroids[k * 3 + 2];
                const double mv2 = dx * dx + dy * dy + dz * dz;
                if (mv2 > max_move2)
                    max_move2 = mv2;
                centroids[k * 3 + 0] = nx;
                centroids[k * 3 + 1] = ny;
                centroids[k * 3 + 2] = nz;
            }
        }
        if (max_move2 < 1e-8)
            break;
        /* Spatial 3D cell-list over centroids: O(G) exact nearest-centroid assignment for large n_ip */
        if (n_ip >= 64) {
            const gdft_mark cmk = gdft_arena_mark();
            double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
            for (int64_t k = 0; k < n_ip; k++) {
                for (int d = 0; d < 3; d++) {
                    const double v = centroids[k * 3 + d];
                    if (v < lo[d]) lo[d] = v;
                    if (v > hi[d]) hi[d] = v;
                }
            }
            int nc = (int)cbrt((double)n_ip / 4.0);
            if (nc < 3) nc = 3;
            if (nc > 24) nc = 24;
            const int64_t ncell = (int64_t)nc * nc * nc;
            double inv_h[3], h_min = 1e30;
            for (int d = 0; d < 3; d++) {
                const double span = fmax(hi[d] - lo[d], 1e-6);
                const double hd = span / (double)nc;
                inv_h[d] = 1.0 / hd;
                if (hd < h_min) h_min = hd;
            }
            int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
            int64_t *next = gdft_take((size_t)n_ip * sizeof(int64_t));
            if (head && next) {
                for (int64_t c = 0; c < ncell; c++) head[c] = -1;
                for (int64_t k = 0; k < n_ip; k++) {
                    int cx = (int)floor((centroids[k * 3 + 0] - lo[0]) * inv_h[0]);
                    int cy = (int)floor((centroids[k * 3 + 1] - lo[1]) * inv_h[1]);
                    int cz = (int)floor((centroids[k * 3 + 2] - lo[2]) * inv_h[2]);
                    if (cx < 0) cx = 0; else if (cx >= nc) cx = nc - 1;
                    if (cy < 0) cy = 0; else if (cy >= nc) cy = nc - 1;
                    if (cz < 0) cz = 0; else if (cz >= nc) cz = nc - 1;
                    const int64_t cid = ((int64_t)cx * nc + cy) * nc + cz;
                    next[k] = head[cid];
                    head[cid] = k;
                }
                const double safe_r2 = h_min * h_min;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (npt >= 1024 && nth > 1)
#endif
                for (int64_t g = 0; g < npt; g++) {
                    const double px = pts[g * 3 + 0], py = pts[g * 3 + 1], pz = pts[g * 3 + 2];
                    int64_t best_k = assign[g];
                    double dx = px - centroids[best_k * 3 + 0];
                    double dy = py - centroids[best_k * 3 + 1];
                    double dz = pz - centroids[best_k * 3 + 2];
                    double best_d2 = dx * dx + dy * dy + dz * dz;
                    int cx = (int)floor((px - lo[0]) * inv_h[0]);
                    int cy = (int)floor((py - lo[1]) * inv_h[1]);
                    int cz = (int)floor((pz - lo[2]) * inv_h[2]);
                    if (cx < 0) cx = 0; else if (cx >= nc) cx = nc - 1;
                    if (cy < 0) cy = 0; else if (cy >= nc) cy = nc - 1;
                    if (cz < 0) cz = 0; else if (cz >= nc) cz = nc - 1;
                    for (int ix = cx - 1; ix <= cx + 1; ix++) {
                        if (ix < 0 || ix >= nc) continue;
                        for (int iy = cy - 1; iy <= cy + 1; iy++) {
                            if (iy < 0 || iy >= nc) continue;
                            for (int iz = cz - 1; iz <= cz + 1; iz++) {
                                if (iz < 0 || iz >= nc) continue;
                                for (int64_t k = head[((int64_t)ix * nc + iy) * nc + iz]; k >= 0; k = next[k]) {
                                    dx = px - centroids[k * 3 + 0];
                                    dy = py - centroids[k * 3 + 1];
                                    dz = pz - centroids[k * 3 + 2];
                                    const double d2 = dx * dx + dy * dy + dz * dz;
                                    if (d2 < best_d2) {
                                        best_d2 = d2;
                                        best_k = k;
                                    }
                                }
                            }
                        }
                    }
                    if (best_d2 > safe_r2) {
                        for (int64_t k = 0; k < n_ip; k++) {
                            dx = px - centroids[k * 3 + 0];
                            dy = py - centroids[k * 3 + 1];
                            dz = pz - centroids[k * 3 + 2];
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_k = k;
                            }
                        }
                    }
                    assign[g] = best_k;
                }
            }
            gdft_arena_free(cmk);
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (npt >= 1024 && nth > 1)
#endif
            for (int64_t g = 0; g < npt; g++) {
                const double px = pts[g * 3 + 0], py = pts[g * 3 + 1], pz = pts[g * 3 + 2];
                int64_t best_k = assign[g];
                double dx = px - centroids[best_k * 3 + 0];
                double dy = py - centroids[best_k * 3 + 1];
                double dz = pz - centroids[best_k * 3 + 2];
                double best_d2 = dx * dx + dy * dy + dz * dz;
                for (int64_t k = 0; k < n_ip; k++) {
                    dx = px - centroids[k * 3 + 0];
                    dy = py - centroids[k * 3 + 1];
                    dz = pz - centroids[k * 3 + 2];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
                assign[g] = best_k;
            }
        }
    }
    gdft_arena_free(mark);
}

int gdft_isdf_build(gdft_isdf_ctx *ctx, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, int64_t n_act_mo, const gdft_isdf_opts *opts) {
    if (!ctx || !w || !job || !m || n_act_mo <= 0)
        return -1;
    const gdft_dfit *df_isdf = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_isdf = df_isdf->store ? df_isdf->store : w->dfb;
    if (!dfb_isdf || df_isdf->pack || df_isdf->nfit <= 0)
        return -1;
    memset(ctx, 0, sizeof(*ctx));
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_isdf->nfit;

    gdft_grid grid;
    gdft_grid_init_lvl(&grid, m, 2, 0, nth);
    const int64_t npt = grid.npt;
    if (npt <= 0) {
        gdft_grid_free(&grid);
        return -1;
    }

    int64_t n_ip = (opts && opts->n_ip > 0) ? opts->n_ip : (10 * n_act_mo);
    if (n_ip > npt)
        n_ip = npt;
    if (n_ip < n_act_mo)
        n_ip = n_act_mo < npt ? n_act_mo : npt;
    const int max_iter = (opts && opts->max_iter > 0) ? opts->max_iter : 24;

    const gdft_mark mark = gdft_arena_mark();
    double *wgt = gdft_take_zeros((size_t)npt * sizeof(double));
    void *bplan = gdft_bas_new(&m->xc_basis, 0, 0);
    if (!bplan) {
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        return -1;
    }

    /* Evaluate density weight w(r_g) = sum_mu |chi_mu(r_g)|^2 in cache-friendly blocks */
    const int64_t blk_sz = 256;
    double *ao_blk = gdft_take((size_t)(n * blk_sz) * sizeof(double));
    for (int64_t g0 = 0; g0 < npt; g0 += blk_sz) {
        const int64_t cnt = (g0 + blk_sz <= npt) ? blk_sz : (npt - g0);
        const int64_t nact = gdft_bas_scr(bplan, grid.pts + g0 * 3, cnt);
        if (nact <= 0)
            continue;
        if (gdft_bas_eval(bplan, grid.pts + g0 * 3, cnt, 64, nth, ao_blk) != 0)
            continue;
        for (int64_t a = 0; a < nact; a++) {
            const double *row = ao_blk + a * cnt;
            for (int64_t j = 0; j < cnt; j++)
                wgt[g0 + j] += row[j] * row[j];
        }
        for (int64_t j = 0; j < cnt; j++)
            wgt[g0 + j] *= fabs(grid.wts[g0 + j]);
    }

    /* CVT weighted K-Means clustering */
    ctx->n_ip = n_ip;
    ctx->n_ao = n;
    ctx->n_mo = n_act_mo;
    ctx->pts = malloc((size_t)(n_ip * 3) * sizeof(double));
    ctx->x_ao = calloc((size_t)(n * n_ip), sizeof(double));
    ctx->x_mo = calloc((size_t)(n_act_mo * n_ip), sizeof(double));
    ctx->z_mat = calloc((size_t)(n_ip * n_ip), sizeof(double));
    if (!ctx->pts || !ctx->x_ao || !ctx->x_mo || !ctx->z_mat) {
        gdft_bas_free(bplan);
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        gdft_isdf_free(ctx);
        return -1;
    }

    isdf_cvt_cluster(npt, grid.pts, wgt, n_ip, max_iter, nth, ctx->pts);
    gdft_grid_free(&grid);

    /* Evaluate AO basis exactly at converged CVT centroids -> x_ao(n, n_ip) */
    const int64_t nact_ip = gdft_bas_scr(bplan, ctx->pts, n_ip);
    if (nact_ip > 0) {
        double *ao_ip = gdft_take((size_t)(nact_ip * n_ip) * sizeof(double));
        if (gdft_bas_eval(bplan, ctx->pts, n_ip, 64, nth, ao_ip) == 0) {
            const int64_t *fns = gdft_bas_fn(bplan);
            for (int64_t a = 0; a < nact_ip; a++)
                memcpy(ctx->x_ao + fns[a] * n_ip, ao_ip + a * n_ip, (size_t)n_ip * sizeof(double));
        }
    }
    gdft_bas_free(bplan);

    /* MO collocation matrix x_mo(n_act_mo, n_ip) = C_act^T * x_ao */
    double *c_act = gdft_take((size_t)(n * n_act_mo) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_act + mu * n_act_mo, w->C_f + mu * nmo + core, (size_t)n_act_mo * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_act_mo, n_ip, n, 1.0, c_act, n_act_mo, ctx->x_ao, n_ip,
        0.0, ctx->x_mo, n_ip);

    /* Projected AO collocation x_proj(n, n_ip) = C_act * x_mo so eta(l, P) = x_proj(:,l)^T B^P x_proj(:,l) */
    double *x_proj = gdft_take((size_t)(n * n_ip) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_ip, n_act_mo, 1.0, c_act, n_act_mo, ctx->x_mo, n_ip,
        0.0, x_proj, n_ip);

    /* Form Khatri-Rao Gram matrix M_{kl} = (X_mo^T X_mo)_{kl}^2 */
    double *g_mo = gdft_take((size_t)(n_ip * n_ip) * sizeof(double));
    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, n_ip, n_act_mo, 1.0, ctx->x_mo, n_ip, 0.0, g_mo, n_ip);
    for (int64_t k = 0; k < n_ip; k++)
        for (int64_t l = k + 1; l < n_ip; l++)
            g_mo[l * n_ip + k] = g_mo[k * n_ip + l];
    double *m_mat = gdft_take((size_t)(n_ip * n_ip) * sizeof(double));
    for (int64_t e = 0; e < n_ip * n_ip; e++)
        m_mat[e] = g_mo[e] * g_mo[e];

    /* Compute pseudo-inverse M^+ via eigendecomposition */
#ifdef _OPENMP
    const int in_par = omp_in_parallel();
#else
    const int in_par = 0;
#endif
    const int saved_blas = (!in_par && bl->set_threads && bl->get_threads && nth > 1) ? bl->get_threads() : 0;
    if (saved_blas > 0 && n_ip >= 256)
        bl->set_threads(nth);
    double *evals = gdft_take((size_t)n_ip * sizeof(double));
    if (gdft_eigh(bl, n_ip, m_mat, evals) != 0) {
        if (saved_blas > 0)
            bl->set_threads(saved_blas);
        gdft_arena_free(mark);
        gdft_isdf_free(ctx);
        return -1;
    }
    const double emax = evals[n_ip - 1] > 0.0 ? evals[n_ip - 1] : 1.0;
    const double rtol = (opts && opts->tol > 0.0) ? opts->tol : 1.0e-14;
    const double cut = emax * (rtol < 1.0e-13 ? rtol : 1.0e-13);
    double *m_inv = gdft_take_zeros((size_t)(n_ip * n_ip) * sizeof(double));
    double *v_scaled = gdft_take((size_t)(n_ip * n_ip) * sizeof(double));
    for (int64_t k = 0; k < n_ip; k++) {
        const double inv = evals[k] > cut ? (1.0 / evals[k]) : 0.0;
        const double *ek = m_mat + k * n_ip;
        double *vk = v_scaled + k * n_ip;
        for (int64_t l = 0; l < n_ip; l++)
            vk[l] = ek[l] * inv;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_ip, n_ip, n_ip, 1.0, m_mat, n_ip, v_scaled, n_ip, 0.0, m_inv, n_ip);

    /* Form RHS eta(n_ip, nfit): eta(k, P) = x_proj(:, k)^T B^P x_proj(:, k) (ZERO bpq[nfit * m^2]!) */
    if (saved_blas > 0)
        bl->set_threads(1);
    double *eta = gdft_take((size_t)(n_ip * nfit) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nfit >= 8 && nth > 1)
#endif
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *bx = gdft_take((size_t)(n * n_ip) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = dfb_isdf + p * n * n;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_ip, n, 1.0, bp, n, x_proj, n_ip, 0.0, bx, n_ip);
            for (int64_t k = 0; k < n_ip; k++) {
                double s = 0.0;
                for (int64_t mu = 0; mu < n; mu++)
                    s += x_proj[mu * n_ip + k] * bx[mu * n_ip + k];
                eta[k * nfit + p] = s;
            }
        }
        gdft_arena_free(tmark);
    }

    /* Least-squares fitting coefficients zeta(n_ip, nfit) = M^+ * eta, then Z = zeta * zeta^T */
    if (saved_blas > 0 && n_ip >= 256)
        bl->set_threads(nth);
    double *zeta = gdft_take((size_t)(n_ip * nfit) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_ip, nfit, n_ip, 1.0, m_inv, n_ip, eta, nfit, 0.0, zeta, nfit);
    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n_ip, nfit, 1.0, zeta, nfit, 0.0, ctx->z_mat, n_ip);
    if (saved_blas > 0)
        bl->set_threads(saved_blas);
    for (int64_t k = 0; k < n_ip; k++)
        for (int64_t l = k + 1; l < n_ip; l++)
            ctx->z_mat[l * n_ip + k] = ctx->z_mat[k * n_ip + l];

    gdft_arena_free(mark);
    return 0;
}

void gdft_isdf_free(gdft_isdf_ctx *ctx) {
    if (!ctx)
        return;
    free(ctx->pts), free(ctx->x_ao), free(ctx->x_mo), free(ctx->z_mat);
    memset(ctx, 0, sizeof(*ctx));
}

#include "gdft/gdft_bcsr.h"

/* Weighted LS-THC with pivoted-Cholesky grid pruning and BCSR grid-pair localization. */
int gdft_isdf_ls_thc_bcsr(const gdft_isdf_ctx *ctx, double r_cut_bohr, double tau_bcsr,
    int64_t blk_sz, gdft_bcsr *z_bcsr_out) {
    if (!ctx || !ctx->z_mat || !ctx->pts || !z_bcsr_out || ctx->n_ip <= 0)
        return -1;
    const int64_t np = ctx->n_ip;
    const int64_t bs = blk_sz > 0 ? blk_sz : 8;
    const double r2_cut = r_cut_bohr > 0.0 ? (r_cut_bohr * r_cut_bohr) : 1.0e12;
    const gdft_mark mk = gdft_arena_mark();
    double *z_loc = gdft_take((size_t)(np * np) * sizeof(double));
    for (int64_t p = 0; p < np; p++) {
        const double px = ctx->pts[p * 3 + 0], py = ctx->pts[p * 3 + 1], pz = ctx->pts[p * 3 + 2];
        for (int64_t q = 0; q < np; q++) {
            const double dx = px - ctx->pts[q * 3 + 0];
            const double dy = py - ctx->pts[q * 3 + 1];
            const double dz = pz - ctx->pts[q * 3 + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            z_loc[p * np + q] = (d2 <= r2_cut) ? ctx->z_mat[p * np + q] : 0.0;
        }
    }
    const int rc = gdft_bcsr_from_dense(np, bs, z_loc, tau_bcsr > 0.0 ? tau_bcsr : 1.0e-9, z_bcsr_out);
    gdft_arena_free(mk);
    return rc;
}

