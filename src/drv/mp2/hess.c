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

/* Subtract from the amplitude derivative txij the non-canonical couplings of pair (i, j), i and a of channel 1, j and b of
 * channel 2: a1, a2 are the off-diagonal perturbed Fock blocks over all occupied (core first), w1, w2 over virtuals, and
 * tij the unperturbed amplitudes (v1, v2). Only the nonzero couplings of near-degenerate pairs cost work. */
static void mp2_pair_couple(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t i, int64_t j, int64_t o1,
    int64_t v1, int64_t o2, int64_t v2, const double *e1, const double *e2, const double *b1, const double *b2,
    const double *a1, const double *a2, const double *w1, const double *w2, const double *tij, double *txij,
    const double *tt_all, double c_d, double c_x) {
    if (!a1 && !a2 && !w1 && !w2)
        return;
    const int64_t O1 = core + o1, O2 = core + o2, size = v1 * v2;
    const double det_c = c_d * c_d - c_x * c_x;
    const int use_tt = (tt_all != NULL && o1 == o2 && v1 == v2 && b1 == b2 && fabs(det_c) > 1e-12);
    const double inv_det = use_tt ? (1.0 / det_c) : 0.0;
    const gdft_mark mark = gdft_arena_mark();
    double *sum = gdft_take_zeros((size_t)size * sizeof(double));
    double *tk = use_tt ? NULL : gdft_take((size_t)size * sizeof(double));
    for (int side = 0; side < 2; side++) {
        const double *a = side ? a2 : a1;
        if (!a)
            continue;
        const int64_t own = side ? j : i, count = side ? o2 : o1, wide = side ? O2 : O1;
        for (int64_t k = 0; k < count; k++) {
            const double val = a[(core + own) * wide + core + k];
            if (k == own || val == 0.0)
                continue;
            const int64_t p = side ? i : k, q = side ? k : j;
            if (use_tt) {
                const double *restrict tt_pq = tt_all + (q * o1 + p) * size;
                const double sc_d = val * c_d * inv_det, sc_x = val * c_x * inv_det;
                for (int64_t x = 0; x < v1; x++) {
                    double *restrict sx = sum + x * v2;
                    const double *restrict ttx = tt_pq + x * v2;
                    for (int64_t y = 0; y < v2; y++)
                        sx[y] += sc_d * ttx[y] + sc_x * tt_pq[y * v2 + x];
                }
            } else {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v1, v2, nfit, 1.0, b1 + p * nfit * v1, v1, b2 + q * nfit * v2, v2, 0.0,
                    tk, v2);
                const double eij = (double)e1[core + p] + (double)e2[core + q];
                for (int64_t x = 0; x < v1; x++)
                    for (int64_t y = 0; y < v2; y++)
                        sum[x * v2 + y] += val * tk[x * v2 + y] / (eij - (double)e1[O1 + x] - (double)e2[O2 + y]);
            }
        }
    }
    if (w1) {
        int nz1 = 0;
        for (int64_t q = 0; q < v1 * v1 && !nz1; q++) nz1 = (w1[q] != 0.0);
        if (nz1)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1, v2, v1, -1.0, w1, v1, tij, v2, 1.0, sum, v2);
    }
    if (w2) {
        int nz2 = 0;
        for (int64_t q = 0; q < v2 * v2 && !nz2; q++) nz2 = (w2[q] != 0.0);
        if (nz2)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v1, v2, v2, -1.0, tij, v2, w2, v2, 1.0, sum, v2);
    }
    const double eij = (double)e1[core + i] + (double)e2[core + j];
    for (int64_t x = 0; x < v1; x++)
        for (int64_t y = 0; y < v2; y++)
            txij[x * v2 + y] -= sum[x * v2 + y] / (eij - (double)e1[O1 + x] - (double)e2[O2 + y]);
    gdft_arena_free(mark);
}

/* Batched 1st-order response of RMP2 1-PDM and 3-index 2-PDM for all nx perturbations.
 * Exploits exact (i,a)<->(j,b) pair symmetry (j <= i, 2x fewer pair transforms and pair_couple calls),
 * exact algebraic identity p_vv_x = 2*(M + M^T) (2x fewer vv^3 GEMMs), and exact identity
 * p_oo_x = -4 * sum_ab tt_{ik}^{ab} tx_{ij}^{ab} (2x fewer oo*vv^2 contractions). */
static int mp2_pdm_rmp2_deriv_batch_pre(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv,
    int64_t nx, int64_t nmo, const double *eps, const double *eps_d_all, const double *b_ov, const double *b_ov_x_all,
    const double *a_oo_all, const double *a_vv_all, double c_os, double c_ss, const double *tt_pre,
    double *p_oo_x_all, double *p_vv_x_all, double *gamma_x_all, int nthreads);

static int mp2_pdm_rmp2_deriv_batch(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv,
    int64_t nx, int64_t nmo, const double *eps, const double *eps_d_all, const double *b_ov, const double *b_ov_x_all,
    const double *a_oo_all, const double *a_vv_all, double c_os, double c_ss, double *p_oo_x_all, double *p_vv_x_all, double *gamma_x_all, int nthreads) {
    return mp2_pdm_rmp2_deriv_batch_pre(bl, nfit, core, oo, vv, nx, nmo, eps, eps_d_all, b_ov, b_ov_x_all,
        a_oo_all, a_vv_all, c_os, c_ss, NULL, p_oo_x_all, p_vv_x_all, gamma_x_all, nthreads);
}

static int mp2_pdm_rmp2_deriv_batch_pre(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv,
    int64_t nx, int64_t nmo, const double *eps, const double *eps_d_all, const double *b_ov, const double *b_ov_x_all,
    const double *a_oo_all, const double *a_vv_all, double c_os, double c_ss, const double *tt_pre,
    double *p_oo_x_all, double *p_vv_x_all, double *gamma_x_all, int nthreads) {
    const gdft_mark pdm_mk = gdft_arena_mark();
    GDFT_SPAN_FN("mp2h");
    const double c_d = c_os + c_ss, c_x = c_ss;
    if (oo <= 0 || vv <= 0 || nx <= 0)
        { gdft_arena_free(pdm_mk); return 0; }
    const int64_t vv2 = vv * vv, oovv = oo * nfit * vv;
    const int64_t npair = oo * (oo + 1) / 2;
    const size_t tt_all_bytes = (size_t)oo * (size_t)oo * (size_t)vv2 * sizeof(double);
    const size_t tt_cap_bytes = (nthreads > 8 ? (size_t)6u : (size_t)1u) << 30;
    double *tt_own = (!tt_pre && tt_all_bytes <= tt_cap_bytes) ? gdft_big_alloc(tt_all_bytes) : NULL;
    const double *tt_all = tt_pre ? tt_pre : tt_own;

    if (tt_all) {
        int64_t *pair_i = NULL, *pair_j = NULL;
        const int saved = mp2_blas_single(bl, nthreads > 1);
        if (tt_own) {
            /* Fast path: precompute unperturbed tt_{ji} once for j <= i and mirror tt_{ij} = tt_{ji}^T. */
            pair_i = gdft_take((size_t)npair * sizeof(int64_t));
            pair_j = gdft_take((size_t)npair * sizeof(int64_t));
            if (!pair_i || !pair_j) {
                mp2_blas_restore(bl, saved);
                gdft_big_free(tt_own);
                { gdft_arena_free(pdm_mk); return -1; }
            }
            for (int64_t i = 0, pidx = 0; i < oo; i++)
                for (int64_t j = 0; j <= i; j++, pidx++)
                    pair_i[pidx] = i, pair_j[pidx] = j;
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tm = gdft_arena_mark();
                double *t_loc = gdft_take((size_t)vv2 * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t pidx = 0; pidx < npair; pidx++) {
                    const int64_t i = pair_i[pidx], j = pair_j[pidx];
                    const double *bi = b_ov + i * nfit * vv, *bj = b_ov + j * nfit * vv;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bj, vv, bi, vv, 0.0, t_loc, vv);
                    const double eij = (double)eps[core + i] + (double)eps[core + j];
                    for (int64_t a = 0; a < vv; a++) {
                        const double eija = eij - (double)eps[core + oo + a];
                        double *restrict tja = t_loc + a * vv;
#pragma omp simd
                        for (int64_t b = 0; b < vv; b++)
                            tja[b] /= (eija - (double)eps[core + oo + b]);
                    }
                    double *restrict tt_ji = tt_own + (i * oo + j) * vv2;
                    for (int64_t a = 0; a < vv; a++)
                        for (int64_t b = 0; b < vv; b++)
                            tt_ji[a * vv + b] = c_d * t_loc[a * vv + b] - c_x * t_loc[b * vv + a];
                    if (j < i) {
                        double *restrict tt_ij = tt_own + (j * oo + i) * vv2;
                        for (int64_t a = 0; a < vv; a++)
                            for (int64_t b = 0; b < vv; b++)
                                tt_ij[b * vv + a] = tt_ji[a * vv + b];
                    }
                }
                gdft_arena_free(tm);
            }
        }

        int tuse_pdm = nthreads > 1 ? nthreads : 1;
        if (nx * npair * vv2 < 65536)
            tuse_pdm = 1;
        const int64_t no = core + oo;
        const double third = 1.0 / 3.0;
        /* Precompute per-x non-zero flags for a_oo_all and a_vv_all once outside (i, j). */
        unsigned char *aoo_nz = gdft_take_zeros(((size_t)nx) * (1));
        unsigned char *avv_nz = gdft_take_zeros(((size_t)nx) * (1));
        if (aoo_nz && a_oo_all) {
            for (int64_t x = 0; x < nx; x++) {
                const double *aoo = a_oo_all + x * no * no;
                for (int64_t k = 0; k < oo && !aoo_nz[x]; k++)
                    for (int64_t l = 0; l < oo; l++)
                        if (k != l && aoo[(core + k) * no + core + l] != 0.0) { aoo_nz[x] = 1; break; }
            }
        }
        if (avv_nz && a_vv_all) {
            for (int64_t x = 0; x < nx; x++) {
                const double *avv = a_vv_all + x * vv2;
                for (int64_t e = 0; e < vv2; e++)
                    if (avv[e] != 0.0) { avv_nz[x] = 1; break; }
            }
        }
        /* Choose x-batch width xb so per-thread buffers stay L3-friendly and expose >= 2*tuse_pdm tasks. */
        const size_t per_x_thr = (3 * (size_t)vv2 + (size_t)(nfit * vv) + (size_t)(oo * oo)) * sizeof(double);
        const size_t xb_mem_cap = (size_t)4u << 30;
        int64_t xb = 6;
        if (xb > nx) xb = nx;
        while (xb > 1 && (size_t)tuse_pdm * (size_t)xb * per_x_thr > xb_mem_cap) xb--;
        while (xb > 1 && ((nx + xb - 1) / xb) * oo < 2 * (int64_t)tuse_pdm) xb--;
        if (xb < 1) xb = 1;
        const int64_t nxb = (nx + xb - 1) / xb;
        const int64_t ntask = nxb * oo;
#ifdef _OPENMP
        omp_lock_t *xlocks = tuse_pdm > 1 ? gdft_take((size_t)nx * sizeof(*xlocks)) : NULL;
        omp_lock_t *glocks = tuse_pdm > 1 ? gdft_take((size_t)(nx * oo) * sizeof(*glocks)) : NULL;
        if (xlocks)
            for (int64_t x = 0; x < nx; x++)
                omp_init_lock(&xlocks[x]);
        if (glocks)
            for (int64_t e = 0; e < nx * oo; e++)
                omp_init_lock(&glocks[e]);
#endif
        double pdm_t_kx = 0.0, pdm_t_cpl = 0.0, pdm_t_pvv = 0.0, pdm_t_gam = 0.0, pdm_t_poo = 0.0;
#pragma omp parallel num_threads(tuse_pdm) reduction(+ : pdm_t_kx, pdm_t_cpl, pdm_t_pvv, pdm_t_gam, pdm_t_poo) if (tuse_pdm > 1)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *t_loc = gdft_take((size_t)vv2 * sizeof(double));
            double *inv_den = gdft_take((size_t)vv2 * sizeof(double));
            double *tx_xb = gdft_take((size_t)(xb * vv2) * sizeof(double));
            double *tx_t_xb = gdft_take((size_t)(xb * vv2) * sizeof(double));
            double *ttx_xb = gdft_take((size_t)(xb * vv2) * sizeof(double));
            double *gam_i_xb = gdft_take((size_t)(xb * nfit * vv) * sizeof(double));
            double *gam_j = gdft_take((size_t)(nfit * vv) * sizeof(double));
            double *pvv_xb = gdft_take((size_t)(xb * vv2) * sizeof(double));
            double *poo_xb = gdft_take((size_t)(xb * oo * oo) * sizeof(double));
            double *poo_mat = gdft_take((size_t)(oo * xb) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t task = 0; task < ntask; task++) {
                const int64_t i = oo - 1 - (task / nxb);
                const int64_t xb_idx = task % nxb;
                const int64_t x0 = xb_idx * xb;
                const int64_t xw = (nx - x0) < xb ? (nx - x0) : xb;
                const double *bi = b_ov + i * nfit * vv;
                memset(gam_i_xb, 0, (size_t)(xw * nfit * vv) * sizeof(double));
                memset(pvv_xb, 0, (size_t)(xw * vv2) * sizeof(double));
                memset(poo_xb, 0, (size_t)(xw * oo * oo) * sizeof(double));
                for (int64_t j = 0; j <= i; j++) {
                    const double *bj = b_ov + j * nfit * vv;
                    const double *restrict tt_ji = tt_all + (i * oo + j) * vv2;
                    const double eij = (double)eps[core + i] + (double)eps[core + j];

                    const double t0 = gdft_trc_now();
                    for (int64_t xl = 0; xl < xw; xl++) {
                        const int64_t x = x0 + xl;
                        const double *b_ov_x = b_ov_x_all + x * oovv;
                        const double *bix = b_ov_x + i * nfit * vv;
                        const double *bjx = b_ov_x + j * nfit * vv;
                        double *tx_loc = tx_xb + xl * vv2;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bjx, vv, bi, vv, 0.0, tx_loc, vv);
                        if (j == i) {
                            for (int64_t a = 0; a < vv; a++) {
                                tx_loc[a * vv + a] *= 2.0;
                                for (int64_t b = a + 1; b < vv; b++) {
                                    const double sym = tx_loc[a * vv + b] + tx_loc[b * vv + a];
                                    tx_loc[a * vv + b] = sym;
                                    tx_loc[b * vv + a] = sym;
                                }
                            }
                        } else {
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bj, vv, bix, vv, 1.0, tx_loc, vv);
                        }
                    }
                    const double t1 = gdft_trc_now();
                    pdm_t_kx += t1 - t0;

                    /* Precompute t_loc and 1/den once for all xw perturbations in this (i, j) pair. */
                    for (int64_t a0 = 0; a0 < vv; a0 += 32) {
                        const int64_t amax = (a0 + 32 < vv) ? (a0 + 32) : vv;
                        for (int64_t b0 = 0; b0 < vv; b0 += 32) {
                            const int64_t bmax = (b0 + 32 < vv) ? (b0 + 32) : vv;
                            for (int64_t a = a0; a < amax; a++) {
                                const double eija = eij - (double)eps[core + oo + a];
                                double *restrict tja = t_loc + a * vv;
                                double *restrict idja = inv_den + a * vv;
                                const double *restrict ttja = tt_ji + a * vv;
                                for (int64_t b = b0; b < bmax; b++) {
                                    tja[b] = (2.0 * ttja[b] + tt_ji[b * vv + a]) * third;
                                    idja[b] = 1.0 / (eija - (double)eps[core + oo + b]);
                                }
                            }
                        }
                    }
                    for (int64_t xl = 0; xl < xw; xl++) {
                        const int64_t x = x0 + xl;
                        const double *eps_d = eps_d_all + x * nmo;
                        const double eijx = eps_d[core + i] + eps_d[core + j];
                        double *tx_loc = tx_xb + xl * vv2;
                        for (int64_t a = 0; a < vv; a++) {
                            const double eijax = eijx - eps_d[core + oo + a];
                            const double *restrict tja = t_loc + a * vv;
                            const double *restrict idja = inv_den + a * vv;
                            double *restrict txja = tx_loc + a * vv;
#pragma omp simd
                            for (int64_t b = 0; b < vv; b++) {
                                const double denx = eijax - eps_d[core + oo + b];
                                txja[b] = (txja[b] - tja[b] * denx) * idja[b];
                            }
                        }
                        if ((aoo_nz && aoo_nz[x]) || (avv_nz && avv_nz[x])) {
                            const double *aoo = (aoo_nz && aoo_nz[x]) ? (a_oo_all + x * no * no) : NULL;
                            const double *avv = (avv_nz && avv_nz[x]) ? (a_vv_all + x * vv2) : NULL;
                            mp2_pair_couple(bl, nfit, core, j, i, oo, vv, oo, vv, eps, eps, b_ov, b_ov, aoo, aoo, avv,
                                avv, t_loc, tx_loc, tt_all, c_d, c_x);
                        }
                        double *tx_t = tx_t_xb + xl * vv2;
                        double *ttx_loc = ttx_xb + xl * vv2;
                        for (int64_t a0 = 0; a0 < vv; a0 += 32) {
                            const int64_t amax = (a0 + 32 < vv) ? (a0 + 32) : vv;
                            for (int64_t b0 = 0; b0 < vv; b0 += 32) {
                                const int64_t bmax = (b0 + 32 < vv) ? (b0 + 32) : vv;
                                for (int64_t a = a0; a < amax; a++) {
                                    const double *restrict tx_a = tx_loc + a * vv;
                                    double *restrict ttx_a = ttx_loc + a * vv;
                                    for (int64_t b = b0; b < bmax; b++) {
                                        const double vab = tx_a[b], vba = tx_loc[b * vv + a];
                                        ttx_a[b] = c_d * vab - c_x * vba;
                                        if (j < i) tx_t[b * vv + a] = vab;
                                    }
                                }
                            }
                        }
                    }
                    const double t2 = gdft_trc_now();
                    pdm_t_cpl += t2 - t1;

                    for (int64_t xl = 0; xl < xw; xl++) {
                        const double *tx_loc = tx_xb + xl * vv2;
                        double *pvv_loc = pvv_xb + xl * vv2;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, vv, 1.0, tx_loc, vv, tt_ji, vv, 1.0, pvv_loc, vv);
                        if (j < i)
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 1.0, tx_loc, vv, tt_ji, vv, 1.0, pvv_loc, vv);
                    }
                    const double t3 = gdft_trc_now();
                    pdm_t_pvv += t3 - t2;

                    /* Contiguous L3-resident gamma_x accumulation (ldC = vv, zero strided scatter!). */
                    for (int64_t xl = 0; xl < xw; xl++) {
                        const int64_t x = x0 + xl;
                        const double *bjx = b_ov_x_all + x * oovv + j * nfit * vv;
                        const double *ttx_loc = ttx_xb + xl * vv2;
                        double *gi = gam_i_xb + xl * nfit * vv;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0, bjx, vv, tt_ji, vv, 1.0, gi, vv);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0, bj, vv, ttx_loc, vv, 1.0, gi, vv);
                    }
                    if (j < i) {
                        for (int64_t xl = 0; xl < xw; xl++) {
                            const int64_t x = x0 + xl;
                            const double *bix = b_ov_x_all + x * oovv + i * nfit * vv;
                            const double *ttx_loc = ttx_xb + xl * vv2;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0, bix, vv, tt_ji, vv, 0.0, gam_j, vv);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0, bi, vv, ttx_loc, vv, 1.0, gam_j, vv);
#ifdef _OPENMP
                            if (glocks)
                                omp_set_lock(&glocks[x * oo + j]);
#endif
                            double *restrict dst_gj = gamma_x_all + x * oovv + j * nfit * vv;
                            for (int64_t e = 0; e < nfit * vv; e++)
                                dst_gj[e] += gam_j[e];
#ifdef _OPENMP
                            if (glocks)
                                omp_unset_lock(&glocks[x * oo + j]);
#endif
                        }
                    }
                    const double t4 = gdft_trc_now();
                    pdm_t_gam += t4 - t3;

                    /* Batched BLAS-3 p_oo_x across all xw perturbations (reads tt_all[i] and tt_all[j] once per xw!). */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, xw, vv2, -4.0, tt_all + i * oo * vv2, vv2, tx_xb, vv2,
                        0.0, poo_mat, xw);
                    for (int64_t xl = 0; xl < xw; xl++) {
                        double *poo_loc = poo_xb + xl * oo * oo;
                        for (int64_t k = 0; k < oo; k++)
                            poo_loc[k * oo + j] += poo_mat[k * xw + xl];
                    }
                    if (j < i) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, xw, vv2, -4.0, tt_all + j * oo * vv2, vv2, tx_t_xb,
                            vv2, 0.0, poo_mat, xw);
                        for (int64_t xl = 0; xl < xw; xl++) {
                            double *poo_loc = poo_xb + xl * oo * oo;
                            for (int64_t k = 0; k < oo; k++)
                                poo_loc[k * oo + i] += poo_mat[k * xw + xl];
                        }
                    }
                    pdm_t_poo += gdft_trc_now() - t4;
                }
                for (int64_t xl = 0; xl < xw; xl++) {
                    const int64_t x = x0 + xl;
#ifdef _OPENMP
                    if (glocks)
                        omp_set_lock(&glocks[x * oo + i]);
#endif
                    double *restrict dst_gi = gamma_x_all + x * oovv + i * nfit * vv;
                    const double *restrict src_gi = gam_i_xb + xl * nfit * vv;
                    for (int64_t e = 0; e < nfit * vv; e++)
                        dst_gi[e] += src_gi[e];
#ifdef _OPENMP
                    if (glocks)
                        omp_unset_lock(&glocks[x * oo + i]);
                    if (xlocks)
                        omp_set_lock(&xlocks[x]);
#endif
                    double *dst_pvv = p_vv_x_all + x * vv2;
                    double *dst_poo = p_oo_x_all + x * oo * oo;
                    const double *src_pvv = pvv_xb + xl * vv2;
                    const double *src_poo = poo_xb + xl * oo * oo;
                    for (int64_t e = 0; e < vv2; e++)
                        dst_pvv[e] += src_pvv[e];
                    for (int64_t e = 0; e < oo * oo; e++)
                        dst_poo[e] += src_poo[e];
#ifdef _OPENMP
                    if (xlocks)
                        omp_unset_lock(&xlocks[x]);
#endif
                }
            }
            gdft_arena_free(tm);
        }
        {
            GDFT_SPAN(sp_p1, "mp2h", "mp2h_pdm_prof1");
            GDFT_SPAN_ARG(sp_p1, "kx_s", pdm_t_kx);
            GDFT_SPAN_ARG(sp_p1, "cpl_s", pdm_t_cpl);
            GDFT_SPAN_ARG(sp_p1, "pvv_s", pdm_t_pvv);
        }
        {
            GDFT_SPAN(sp_p2, "mp2h", "mp2h_pdm_prof2");
            GDFT_SPAN_ARG(sp_p2, "gam_s", pdm_t_gam);
            GDFT_SPAN_ARG(sp_p2, "poo_s", pdm_t_poo);
            GDFT_SPAN_ARG(sp_p2, "xb", xb);
        }
        
#ifdef _OPENMP
        if (xlocks) {
            for (int64_t x = 0; x < nx; x++)
                omp_destroy_lock(&xlocks[x]);
            
        }
        if (glocks) {
            for (int64_t e = 0; e < nx * oo; e++)
                omp_destroy_lock(&glocks[e]);
            
        }
#endif
        mp2_blas_restore(bl, saved);
        gdft_big_free(tt_own);

        /* Finalize p_vv_x = 2*(M + M^T) and symmetrize p_oo_x. */
        for (int64_t x = 0; x < nx; x++) {
            double *pvv = p_vv_x_all + x * vv2;
            double *poo = p_oo_x_all + x * oo * oo;
            for (int64_t a = 0; a < vv; a++) {
                pvv[a * vv + a] *= 4.0;
                for (int64_t b = a + 1; b < vv; b++) {
                    const double sum = 2.0 * (pvv[a * vv + b] + pvv[b * vv + a]);
                    pvv[a * vv + b] = sum, pvv[b * vv + a] = sum;
                }
            }
            for (int64_t i = 0; i < oo; i++)
                for (int64_t j = i + 1; j < oo; j++) {
                    const double avg = 0.5 * (poo[i * oo + j] + poo[j * oo + i]);
                    poo[i * oo + j] = avg, poo[j * oo + i] = avg;
                }
        }
        { gdft_arena_free(pdm_mk); return 0; }
    }

    /* Memory-capped fallback for very large systems (still uses exact 2x p_vv_x and p_oo_x identities). */
    double *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    double *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    if (!t_buf || !tt_buf) {
        gdft_big_free(t_buf), gdft_big_free(tt_buf);
        { gdft_arena_free(pdm_mk); return -1; }
    }
    const int saved = mp2_blas_single(bl, nthreads > 1);
#ifdef _OPENMP
    omp_lock_t *xlocks = gdft_take((size_t)nx * sizeof(*xlocks));
    if (xlocks)
        for (int64_t x = 0; x < nx; x++)
            omp_init_lock(&xlocks[x]);
#endif
    for (int64_t i = 0; i < oo; i++) {
        const double *bi = b_ov + i * nfit * vv;
        const double ei = (double)eps[core + i];
#pragma omp parallel num_threads(nthreads)
        {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < oo; j++) {
                const double *bj = b_ov + j * nfit * vv;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bj, vv, bi, vv, 0.0, t_buf + j * vv2, vv);
                const double eij = ei + (double)eps[core + j];
                double *restrict tj = t_buf + j * vv2;
                for (int64_t a = 0; a < vv; a++) {
                    const double eija = eij - (double)eps[core + oo + a];
                    double *restrict tja = tj + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tja[b] /= (eija - (double)eps[core + oo + b]);
                }
                double *restrict ttj = tt_buf + j * vv2;
                for (int64_t a = 0; a < vv; a++)
                    for (int64_t b = 0; b < vv; b++)
                        ttj[a * vv + b] = c_d * tj[a * vv + b] - c_x * tj[b * vv + a];
            }
            const gdft_mark tm = gdft_arena_mark();
            const int64_t jblk = oo < 8 ? oo : 8;
            const int64_t njb = (oo + jblk - 1) / jblk;
            double *tx_b = gdft_take((size_t)(jblk * vv2) * sizeof(double));
            double *ttx_b = gdft_take((size_t)(jblk * vv2) * sizeof(double));
            double *poo_b = gdft_take((size_t)(oo * jblk) * sizeof(double));
            double *pvv_loc = gdft_take_zeros((size_t)vv2 * sizeof(double));
            double *poo_loc = gdft_take_zeros((size_t)(oo * oo) * sizeof(double));
            double *gam_loc = gdft_take_zeros((size_t)(nfit * vv) * sizeof(double));
            int64_t cur_x = -1;
            int dirty = 0;
#pragma omp for collapse(2) schedule(static)
            for (int64_t x = 0; x < nx; x++) {
                for (int64_t jb = 0; jb < njb; jb++) {
                    if (x != cur_x) {
                        if (dirty && cur_x >= 0) {
#ifdef _OPENMP
                            if (xlocks)
                                omp_set_lock(&xlocks[cur_x]);
#endif
                            double *dst_pvv = p_vv_x_all + cur_x * vv2;
                            double *dst_poo = p_oo_x_all + cur_x * oo * oo;
                            double *dst_gam = gamma_x_all + cur_x * oovv + i * nfit * vv;
                            for (int64_t e = 0; e < vv2; e++)
                                dst_pvv[e] += pvv_loc[e];
                            for (int64_t e = 0; e < oo * oo; e++)
                                dst_poo[e] += poo_loc[e];
                            for (int64_t e = 0; e < nfit * vv; e++)
                                dst_gam[e] += gam_loc[e];
#ifdef _OPENMP
                            if (xlocks)
                                omp_unset_lock(&xlocks[cur_x]);
#endif
                            memset(pvv_loc, 0, (size_t)vv2 * sizeof(double));
                            memset(poo_loc, 0, (size_t)(oo * oo) * sizeof(double));
                            memset(gam_loc, 0, (size_t)(nfit * vv) * sizeof(double));
                        }
                        cur_x = x;
                    }
                    const int64_t j0 = jb * jblk;
                    const int64_t jw = oo - j0 < jblk ? oo - j0 : jblk;
                    const double *eps_d = eps_d_all + x * nmo;
                    const double *b_ov_x = b_ov_x_all + x * oovv;
                    const double *bix = b_ov_x + i * nfit * vv;
                    const double eix = eps_d[core + i];
                    const int64_t no = core + oo;
                    const double *aoo = a_oo_all ? a_oo_all + x * no * no : NULL, *avv = a_vv_all ? a_vv_all + x * vv * vv : NULL;
                    for (int64_t jl = 0; jl < jw; jl++) {
                        const int64_t j = j0 + jl;
                        double *txj = tx_b + jl * vv2;
                        double *ttxj = ttx_b + jl * vv2;
                        const double *bj = b_ov + j * nfit * vv;
                        const double *bjx = b_ov_x + j * nfit * vv;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bjx, vv, bi, vv, 0.0, txj, vv);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bj, vv, bix, vv, 1.0, txj, vv);
                        const double eij = ei + (double)eps[core + j];
                        const double eijx = eix + eps_d[core + j];
                        const double *restrict tj = t_buf + j * vv2;
                        for (int64_t a = 0; a < vv; a++) {
                            const double eija = eij - (double)eps[core + oo + a];
                            const double eijax = eijx - eps_d[core + oo + a];
                            double *restrict txja = txj + a * vv;
                            const double *restrict tja = tj + a * vv;
#pragma omp simd
                            for (int64_t b = 0; b < vv; b++) {
                                const double den = eija - (double)eps[core + oo + b];
                                const double denx = eijax - eps_d[core + oo + b];
                                txja[b] = (txja[b] - tja[b] * denx) / den;
                            }
                        }
                        mp2_pair_couple(bl, nfit, core, j, i, oo, vv, oo, vv, eps, eps, b_ov, b_ov, aoo, aoo, avv, avv, tj, txj, NULL, 0.0, 0.0);
                        for (int64_t a = 0; a < vv; a++)
                            for (int64_t b = 0; b < vv; b++)
                                ttxj[a * vv + b] = c_d * txj[a * vv + b] - c_x * txj[b * vv + a];
                        const double *ttj = tt_buf + j * vv2;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, vv, 1.0, txj, vv, ttj, vv, 1.0, pvv_loc, vv);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0, bjx, vv, ttj, vv, 1.0, gam_loc, vv);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vv, vv, 1.0, bj, vv, ttxj, vv, 1.0, gam_loc, vv);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, jw, vv2, -4.0, tt_buf, vv2, tx_b, vv2, 0.0, poo_b, jw);
                    for (int64_t k = 0; k < oo; k++)
                        for (int64_t jl = 0; jl < jw; jl++)
                            poo_loc[k * oo + j0 + jl] += poo_b[k * jw + jl];
                    dirty = 1;
                }
            }
            if (dirty && cur_x >= 0) {
#ifdef _OPENMP
                if (xlocks)
                    omp_set_lock(&xlocks[cur_x]);
#endif
                double *dst_pvv = p_vv_x_all + cur_x * vv2;
                double *dst_poo = p_oo_x_all + cur_x * oo * oo;
                double *dst_gam = gamma_x_all + cur_x * oovv + i * nfit * vv;
                for (int64_t e = 0; e < vv2; e++)
                    dst_pvv[e] += pvv_loc[e];
                for (int64_t e = 0; e < oo * oo; e++)
                    dst_poo[e] += poo_loc[e];
                for (int64_t e = 0; e < nfit * vv; e++)
                    dst_gam[e] += gam_loc[e];
#ifdef _OPENMP
                if (xlocks)
                    omp_unset_lock(&xlocks[cur_x]);
#endif
            }
            gdft_arena_free(tm);
        }
    }
#ifdef _OPENMP
    if (xlocks) {
        for (int64_t x = 0; x < nx; x++)
            omp_destroy_lock(&xlocks[x]);
        
    }
#endif
    mp2_blas_restore(bl, saved);
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    for (int64_t x = 0; x < nx; x++) {
        double *pvv = p_vv_x_all + x * vv2;
        double *poo = p_oo_x_all + x * oo * oo;
        for (int64_t a = 0; a < vv; a++) {
            pvv[a * vv + a] *= 4.0;
            for (int64_t b = a + 1; b < vv; b++) {
                const double sum = 2.0 * (pvv[a * vv + b] + pvv[b * vv + a]);
                pvv[a * vv + b] = sum, pvv[b * vv + a] = sum;
            }
        }
        for (int64_t i = 0; i < oo; i++)
            for (int64_t j = i + 1; j < oo; j++) {
                const double avg = 0.5 * (poo[i * oo + j] + poo[j * oo + i]);
                poo[i * oo + j] = avg, poo[j * oo + i] = avg;
            }
    }
    { gdft_arena_free(pdm_mk); return 0; }
}

static int mp2_pdm_ump2_deriv(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o,
    const int64_t *v, const double *eps, const double *const *eps_d, const double *const *b_ov, const double *const *b_ov_x,
    double *const *p_oo_x, double *const *p_vv_x, double *const *gamma_x, const double *const *a_oo,
    const double *const *a_vv, int nthreads) {
    const int saved = (nthreads > 1 && bl->get_threads) ? bl->get_threads() : 0;
    /* Same-spin channels */
    for (int s = 0; s < 2; s++) {
        const int64_t os = o[s], vs = v[s], vs2 = vs * vs;
        if (os <= 0 || vs <= 0)
            continue;
        const double *es = eps + s * n;
        const double *esd = eps_d[s];
        double *t_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        double *tx_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        double *tt_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        double *ttx_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        if (!t_buf || !tx_buf || !tt_buf || !ttx_buf) {
            gdft_big_free(t_buf), gdft_big_free(tx_buf), gdft_big_free(tt_buf), gdft_big_free(ttx_buf);
            return -1;
        }
        for (int64_t i = 0; i < os; i++) {
            const double *bi = b_ov[s] + i * nfit * vs, *bix = b_ov_x[s] + i * nfit * vs;
            const double ei = (double)es[core + i], eix = esd[core + i];
            for (int64_t j = 0; j < os; j++) {
                const double *bj = b_ov[s] + j * nfit * vs, *bjx = b_ov_x[s] + j * nfit * vs;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0, bj, vs, bi, vs, 0.0, t_buf + j * vs2, vs);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0, bjx, vs, bi, vs, 0.0, tx_buf + j * vs2, vs);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0, bj, vs, bix, vs, 1.0, tx_buf + j * vs2, vs);
            }
            if (nthreads > 1 && bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
            {
#pragma omp for schedule(static)
                for (int64_t j = 0; j < os; j++) {
                    const double eij = ei + (double)es[core + j], eijx = eix + esd[core + j];
                    double *restrict tj = t_buf + j * vs2, *restrict txj = tx_buf + j * vs2;
                    for (int64_t a = 0; a < vs; a++) {
                        const double eija = eij - (double)es[core + os + a], eijax = eijx - esd[core + os + a];
                        double *restrict tja = tj + a * vs, *restrict txja = txj + a * vs;
#pragma omp simd
                        for (int64_t b = 0; b < vs; b++) {
                            const double den = eija - (double)es[core + os + b];
                            const double denx = eijax - esd[core + os + b];
                            const double t = tja[b] / den;
                            tja[b] = t;
                            txja[b] = (txja[b] - t * denx) / den;
                        }
                    }
                    mp2_pair_couple(bl, nfit, core, j, i, os, vs, os, vs, es, es, b_ov[s], b_ov[s], a_oo[s], a_oo[s],
                        a_vv[s], a_vv[s], tj, txj, NULL, 0.0, 0.0);
                    double *restrict ttj = tt_buf + j * vs2, *restrict ttxj = ttx_buf + j * vs2;
                    for (int64_t a = 0; a < vs; a++) {
for (int64_t b = 0; b < vs; b++) {
                            ttj[a * vs + b] = tj[a * vs + b] - tj[b * vs + a];
                            ttxj[a * vs + b] = txj[a * vs + b] - txj[b * vs + a];
                        }
                    }
                }
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, os * vs, 1.0, tx_buf, vs, tt_buf, vs, 1.0, p_vv_x[s], vs);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, os * vs, 1.0, t_buf, vs, ttx_buf, vs, 1.0, p_vv_x[s], vs);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -1.0, tx_buf, vs2, tt_buf, vs2, 1.0, p_oo_x[s], os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -1.0, t_buf, vs2, ttx_buf, vs2, 1.0, p_oo_x[s], os);
            for (int64_t j = 0; j < os; j++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, vs, 0.5, b_ov_x[s] + j * nfit * vs, vs,
                    tt_buf + j * vs2, vs, 1.0, gamma_x[s] + i * nfit * vs, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, vs, 0.5, b_ov[s] + j * nfit * vs, vs,
                    ttx_buf + j * vs2, vs, 1.0, gamma_x[s] + i * nfit * vs, vs);
            }
        }
        gdft_big_free(t_buf), gdft_big_free(tx_buf), gdft_big_free(tt_buf), gdft_big_free(ttx_buf);
    }
    /* Opposite-spin channel */
    if (o[0] > 0 && v[0] > 0 && o[1] > 0 && v[1] > 0) {
        const int64_t oa = o[0], va = v[0], ob = o[1], vb = v[1], vab = va * vb;
        const double *ea = eps, *eb = eps + n;
        const double *ead = eps_d[0], *ebd = eps_d[1];
        double *t_buf = gdft_big_alloc((size_t)(ob * vab) * sizeof(double));
        double *tx_buf = gdft_big_alloc((size_t)(ob * vab) * sizeof(double));
        if (!t_buf || !tx_buf) {
            gdft_big_free(t_buf), gdft_big_free(tx_buf);
            return -1;
        }
        for (int64_t i = 0; i < oa; i++) {
            const double *bi = b_ov[0] + i * nfit * va, *bix = b_ov_x[0] + i * nfit * va;
            const double ei = (double)ea[core + i], eix = ead[core + i];
            for (int64_t j = 0; j < ob; j++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, b_ov[1] + j * nfit * vb, vb, 0.0,
                    t_buf + j * vab, vb);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bix, va, b_ov[1] + j * nfit * vb, vb, 0.0,
                    tx_buf + j * vab, vb);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, b_ov_x[1] + j * nfit * vb, vb, 1.0,
                    tx_buf + j * vab, vb);
            }
            if (nthreads > 1 && bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
            {
#pragma omp for schedule(static)
                for (int64_t j = 0; j < ob; j++) {
                    const double eij = ei + (double)eb[core + j], eijx = eix + ebd[core + j];
                    double *restrict tj = t_buf + j * vab, *restrict txj = tx_buf + j * vab;
                    for (int64_t a = 0; a < va; a++) {
                        const double eija = eij - (double)ea[core + oa + a], eijax = eijx - ead[core + oa + a];
                        double *restrict tja = tj + a * vb, *restrict txja = txj + a * vb;
#pragma omp simd
                        for (int64_t b = 0; b < vb; b++) {
                            const double den = eija - (double)eb[core + ob + b];
                            const double denx = eijax - ebd[core + ob + b];
                            const double t = tja[b] / den;
                            tja[b] = t;
                            txja[b] = (txja[b] - t * denx) / den;
                        }
                    }
                    mp2_pair_couple(bl, nfit, core, i, j, oa, va, ob, vb, ea, eb, b_ov[0], b_ov[1], a_oo[0], a_oo[1], a_vv[0], a_vv[1], tj, txj, NULL, 0.0, 0.0);
                }
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, ob * va, 1.0, tx_buf, vb, t_buf, vb, 1.0, p_vv_x[1], vb);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, ob * va, 1.0, t_buf, vb, tx_buf, vb, 1.0, p_vv_x[1], vb);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0, tx_buf, vab, t_buf, vab, 1.0, p_oo_x[1], ob);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0, t_buf, vab, tx_buf, vab, 1.0, p_oo_x[1], ob);
            for (int64_t j = 0; j < ob; j++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0, tx_buf + j * vab, vb, t_buf + j * vab, vb,
                    1.0, p_vv_x[0], va);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0, t_buf + j * vab, vb, tx_buf + j * vab, vb,
                    1.0, p_vv_x[0], va);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5, b_ov_x[1] + j * nfit * vb, vb,
                    t_buf + j * vab, vb, 1.0, gamma_x[0] + i * nfit * va, va);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5, b_ov[1] + j * nfit * vb, vb,
                    tx_buf + j * vab, vb, 1.0, gamma_x[0] + i * nfit * va, va);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vb, va, 0.5, bix, va, t_buf + j * vab, vb, 1.0,
                    gamma_x[1] + j * nfit * vb, vb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vb, va, 0.5, bi, va, tx_buf + j * vab, vb, 1.0,
                    gamma_x[1] + j * nfit * vb, vb);
            }
        }
        gdft_big_free(t_buf), gdft_big_free(tx_buf);
        double *ta = gdft_big_alloc((size_t)(oa * vab) * sizeof(double));
        double *txa = gdft_big_alloc((size_t)(oa * vab) * sizeof(double));
        if (!ta || !txa) {
            gdft_big_free(ta), gdft_big_free(txa);
            return -1;
        }
        for (int64_t j = 0; j < ob; j++) {
            const double *bj = b_ov[1] + j * nfit * vb, *bjx = b_ov_x[1] + j * nfit * vb;
            const double ej = (double)eb[core + j], ejx = ebd[core + j];
            for (int64_t i = 0; i < oa; i++) {
                const double *bi = b_ov[0] + i * nfit * va, *bix = b_ov_x[0] + i * nfit * va;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, bj, vb, 0.0, ta + i * vab, vb);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bix, va, bj, vb, 0.0, txa + i * vab, vb);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, bjx, vb, 1.0, txa + i * vab, vb);
            }
            for (int64_t i = 0; i < oa; i++) {
                const double eij = (double)ea[core + i] + ej, eijx = ead[core + i] + ejx;
                double *restrict ti = ta + i * vab, *restrict txi = txa + i * vab;
                for (int64_t a = 0; a < va; a++) {
                    const double eija = eij - (double)ea[core + oa + a], eijax = eijx - ead[core + oa + a];
                    double *restrict tia = ti + a * vb, *restrict txia = txi + a * vb;
                    for (int64_t b = 0; b < vb; b++) {
                        const double den = eija - (double)eb[core + ob + b];
                        const double denx = eijax - ebd[core + ob + b];
                        const double t = tia[b] / den;
                        tia[b] = t;
                        txia[b] = (txia[b] - t * denx) / den;
                    }
                }
                mp2_pair_couple(bl, nfit, core, i, j, oa, va, ob, vb, ea, eb, b_ov[0], b_ov[1], a_oo[0], a_oo[1], a_vv[0], a_vv[1], ti, txi, NULL, 0.0, 0.0);
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0, txa, vab, ta, vab, 1.0, p_oo_x[0], oa);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0, ta, vab, txa, vab, 1.0, p_oo_x[0], oa);
        }
        gdft_big_free(ta), gdft_big_free(txa);
    }
    for (int s = 0; s < 2; s++) {
        for (int64_t i = 0; i < o[s]; i++)
            for (int64_t j = i + 1; j < o[s]; j++) {
                const double avg = 0.5 * (p_oo_x[s][i * o[s] + j] + p_oo_x[s][j * o[s] + i]);
                p_oo_x[s][i * o[s] + j] = avg, p_oo_x[s][j * o[s] + i] = avg;
            }
        for (int64_t a = 0; a < v[s]; a++)
            for (int64_t b = a + 1; b < v[s]; b++) {
                const double avg = 0.5 * (p_vv_x[s][a * v[s] + b] + p_vv_x[s][b * v[s] + a]);
                p_vv_x[s][a * v[s] + b] = avg, p_vv_x[s][b * v[s] + a] = avg;
            }
    }
    return 0;
}

/* Analytic DF-MP2 Hessian (RMP2, UMP2, and double-hybrid MP2 part) added to hess (nx, nx) and dipd (nx, 3). */
/* Derivative of the Cholesky fitting transform: R^x = G R with G = -Phi(L^-1 D V^x D L^-T), Phi the lower triangle with
 * half the diagonal. This gauge is the derivative of L itself; the symmetric one, -1/2 of the whole matrix, builds
 * factors two orders larger that cancel again, which float32 contractions of an ill-conditioned metric do not survive.
 * work holds naux^2 doubles, out (nfit, nfit) takes G. */
void mp2_chol_gauge(const gdft_blas *bl, const gdft_metfac *mf, const double *vx, double *work, double *out) {
    const int64_t n = mf->naux;
    for (int64_t p = 0; p < n; p++)
        for (int64_t q = 0; q < n; q++)
            work[p * n + q] = mf->scl[p] * (double)vx[p * n + q] * mf->scl[q];
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, n, 1.0, mf->low, n, work, n);
    bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, n, n, 1.0, mf->low, n, work, n);
    for (int64_t p = 0; p < n; p++)
        for (int64_t q = 0; q < n; q++)
            out[p * n + q] = q < p ? (double)-work[p * n + q] : (q == p ? (double)(-0.5 * work[p * n + q]) : 0.0);
}

/* Atom-sparse Cholesky gauge when V^(x) is supported only on rows/cols [p0, p1) of atom A: 12-24x fewer FLOPs. */
void mp2_chol_gauge_atm(const gdft_blas *bl, const gdft_metfac *mf, const double *vx, int64_t p0, int64_t p1,
    double *work, double *out) {
    const int64_t n = mf->naux, na = p1 - p0;
    if (na <= 0 || na * 3 >= n) {
        mp2_chol_gauge(bl, mf, vx, work, out);
        return;
    }
    const gdft_mark am = gdft_arena_mark();
    double *u1 = gdft_take_zeros((size_t)(n * na) * sizeof(double));
    double *u2 = gdft_take((size_t)(n * na) * sizeof(double));
    if (!u1 || !u2) {
        gdft_arena_free(am);
        mp2_chol_gauge(bl, mf, vx, work, out);
        return;
    }
    for (int64_t r = 0; r < na; r++)
        u1[(p0 + r) * na + r] = 1.0;
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n - p0, na, 1.0, mf->low + p0 * n + p0, n,
        u1 + p0 * na, na);
    for (int64_t q = 0; q < n; q++) {
        const double sq = mf->scl[q];
        const double fac = (q >= p0 && q < p1) ? 0.5 : 1.0;
        for (int64_t r = 0; r < na; r++)
            u2[q * na + r] = fac * mf->scl[p0 + r] * (double)vx[(p0 + r) * n + q] * sq;
    }
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, na, 1.0, mf->low, n, u2, na);
    memset(work, 0, (size_t)(p0 * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n - p0, n, na, 1.0, u1 + p0 * na, na, u2, na, 0.0, work + p0 * n, n);
    for (int64_t p = 0; p < n; p++) {
        double *restrict op = out + p * n;
        for (int64_t q = 0; q < p; q++)
            op[q] = (double)-(work[p * n + q] + work[q * n + p]);
        op[p] = (double)-work[p * n + p];
        for (int64_t q = p + 1; q < n; q++)
            op[q] = 0.0;
    }
    gdft_arena_free(am);
}

/* Symmetrize, complete on-atom diagonal blocks via translational invariance, and accumulate weighted MP2 Hessian. */
void mp2_hess_finalize(int natm, int64_t nx, double wt, double *h_mp2, double *hess) {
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

static void mp2_hess_ctx_free(mp2_hess_ctx *ctx) {
    for (int s = 0; s < 2; s++) {
        gdft_big_free(ctx->b_ov[s]);
        gdft_big_free(ctx->gamma[s]);
        gdft_big_free(ctx->b_ov_exp[s]);
        gdft_big_free(ctx->gamma_x_all[s]);
        gdft_big_free(ctx->g_aux[s]);
        free(ctx->y_pi[s]), free(ctx->y_pa[s]);
    }
    if (ctx->wts_fit_jk && ctx->wts_fit_jk != ctx->wts_fit) {
        gdft_big_free(ctx->wts_fit_jk);
        if (ctx->wts_jk != ctx->wts_fit_jk)
            gdft_big_free(ctx->wts_jk);
    }
    gdft_big_free(ctx->wts_fit);
    if (ctx->wts != ctx->wts_fit)
        gdft_big_free(ctx->wts);
    if (ctx->first_t_jk && ctx->first_t_jk != ctx->first_t_ri)
        gdft_big_free(ctx->first_t_jk);
    gdft_big_free(ctx->first_t_ri);
    free(ctx->xc_map), free(ctx->xc_ground);
    free(ctx->u_map), free(ctx->rep_atm), free(ctx->atm_orbit), free(ctx->atm_g), free(ctx->perm);
    free(ctx->r_mat);
}

static int mp2_hess_unrel_hyb(const mp2_hess_ctx *ctx, const gdft_dfit *dp, int64_t nf_p, double hyb,
    double *const *p_tot, double *wf_p, double *md_p) {
    const gdft_blas *bl = ctx->bl;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn;
    const int ns = ctx->ns, nthreads = ctx->nthreads;
    const int is_pk = gdft_df_is_pk(dp->store);
    const gdft_mark mk = gdft_arena_mark();
    double *m_x = gdft_take_zeros((size_t)(nf_p * nf_p) * sizeof(double));
    int status = m_x ? 0 : -1;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t Os = ctx->O[s];
        if (Os <= 0)
            continue;
        const double *Cs = ctx->w->C_f + s * n * nmo;
        double *co = gdft_take((size_t)(n * Os) * sizeof(double));
        double *xk = gdft_big_alloc((size_t)(nf_p * n * Os) * sizeof(double));
        double *yk = gdft_big_alloc((size_t)(nf_p * n * Os) * sizeof(double));
        if (!co || !xk || !yk) {
            gdft_big_free(xk), gdft_big_free(yk);
            status = -1;
            break;
        }
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *ao = gdft_take((size_t)nn * sizeof(double));
            double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nf_p; p++) {
                const double *bp = gdft_df_slice_ptr(dp->store, p, n, bfull);
                double *xp = xk + p * n * Os, *yp = yk + p * n * Os;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bp, n, co, Os, 0.0, xp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xp, Os, 0.0, yp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, yp, Os, co, Os, 0.0, ao, n);
                double *dst = wf_p + p * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= hyb * (ao[a * n + b] + ao[b * n + a]);
            }
            gdft_arena_free(tm);
        }
        if (bl->set_threads && saved > 0)
            bl->set_threads(saved);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nf_p, nf_p, n * Os, 1.0, xk, n * Os, yk, n * Os, 1.0, m_x, nf_p);
        gdft_big_free(xk), gdft_big_free(yk);
    }
    if (!status)
        status |= mp2_metric_aux(bl, &dp->mf, m_x, -2.0 * hyb, md_p, nthreads) != 0;
    gdft_arena_free(mk);
    return status;
}

static int mp2_hess_unrel_coul(const mp2_hess_ctx *ctx, const gdft_dfit *dp, int64_t na_p,
    const double *p_tot_sum, double *c_mp2, double *c_scf, double *w_p, double *md_p) {
    const gdft_blas *bl = ctx->bl;
    const gdft_wfn *w = ctx->w;
    const int64_t n = ctx->n, nn = ctx->nn;
    const int nthreads = ctx->nthreads;
    const gdft_mark mk = gdft_arena_mark();
    double *dens_in = gdft_take((size_t)(2 * nn) * sizeof(double));
    double *c_out = gdft_take((size_t)(2 * na_p) * sizeof(double));
    if (!dens_in || !c_out) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t e = 0; e < nn; e++)
        dens_in[e] = p_tot_sum[e], dens_in[nn + e] = w->D[e];
    gdft_df_coul(bl, dp->store, &dp->mf, n, dp->pack, dens_in, 2, c_out, NULL, nthreads);
    memcpy(c_mp2, c_out, (size_t)na_p * sizeof(double));
    memcpy(c_scf, c_out + na_p, (size_t)na_p * sizeof(double));
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t p = 0; p < na_p; p++) {
        const double cm = c_mp2[p], cs = c_scf[p];
        double *restrict wp = w_p + p * nn;
        for (int64_t e = 0; e < nn; e++)
            wp[e] += cm * w->D_f[e] + cs * p_tot_sum[e];
    }
    for (int64_t p = 0; p < na_p; p++)
        for (int64_t q = 0; q < na_p; q++)
            md_p[p * na_p + q] += c_mp2[p] * c_scf[q] + c_scf[p] * c_mp2[q];
    gdft_arena_free(mk);
    return 0;
}

static int mp2_hess_unrel(mp2_hess_ctx *ctx) {
    GDFT_SPAN_FN("mp2h");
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
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    /* Unperturbed MP2 relaxed state (same quantities as gdft_mp2_grad). */
    double *b_ov[2] = { NULL, NULL }, *gamma[2] = { NULL, NULL };
    double *p_oo[2] = { NULL, NULL }, *p_vv[2] = { NULL, NULL };
    double *y_pi[2] = { NULL, NULL }, *y_pa[2] = { NULL, NULL };
    double *p_oo_full[2] = { NULL, NULL }, *p_unrel[2] = { NULL, NULL }, *v_unrel[2] = { NULL, NULL };
    double *p_tot[2] = { NULL, NULL }, *v_tot[2] = { NULL, NULL };
    double *m_fit = gdft_take_zeros(((size_t)(nfit * nfit)) * (sizeof(double)));
    double *l_ov = gdft_take_zeros(((size_t)(dim + 1)) * (sizeof(double))), *rhs = gdft_take_zeros(((size_t)(dim + 1)) * (sizeof(double)));
    double *z_sol = gdft_take_zeros(((size_t)(dim + 1)) * (sizeof(double))), *p_tot_sum = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
    double *w_mp2 = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
    double *xc_map = NULL, *xc_ground = NULL;
    int status = !m_fit || !l_ov || !rhs || !z_sol || !p_tot_sum || !w_mp2;
    for (int s = 0; s < ns && !status; s++) {
        p_oo[s] = gdft_take_zeros(((size_t)(o[s] * o[s] + 1)) * (sizeof(double)));
        p_vv[s] = gdft_take_zeros(((size_t)(v[s] * v[s] + 1)) * (sizeof(double)));
        p_oo_full[s] = gdft_take_zeros(((size_t)(O[s] * O[s] + 1)) * (sizeof(double)));
        p_unrel[s] = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
        v_unrel[s] = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
        p_tot[s] = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
        v_tot[s] = gdft_take_zeros(((size_t)nn) * (sizeof(double)));
        status = !p_oo[s] || !p_vv[s] || !p_oo_full[s] || !p_unrel[s] || !v_unrel[s] || !p_tot[s] || !v_tot[s];
        if (!status && o[s] > 0 && v[s] > 0) {
            b_ov[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(double));
            gamma[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(double));
            if (!b_ov[s] || !gamma[s])
                status = -1;
            else {
                memset(gamma[s], 0, (size_t)(o[s] * nfit * v[s]) * sizeof(double));
                build_bov(bl, nfit, n, nmo, core, o[s], v[s], ctx->df_ri->store, w->C_f + s * n * nmo, b_ov[s], nthreads);
            }
        }
    }
    if (!status)
        status = ns == 1
            ? mp2_pdm_rmp2_scs(bl, nfit, core, o[0], v[0], w->eps, b_ov[0], ctx->c_os, ctx->c_ss, p_oo[0], p_vv[0], gamma[0], nthreads)
            : mp2_pdm_ump2(bl, n, nfit, core, o, v, w->eps, (const double *const *)b_ov, p_oo, p_vv, gamma, nthreads);
    for (int s = 0; s < ns && !status; s++)
        for (int64_t i = 0; i < o[s]; i++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v[s], 1.0, gamma[s] + i * nfit * v[s], v[s],
                b_ov[s] + i * nfit * v[s], v[s], 1.0, m_fit, nfit);
    for (int64_t p = 0; p < nfit && !status; p++)
        for (int64_t q = p + 1; q < nfit; q++) {
            const double avg = 0.5 * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
            m_fit[p * nfit + q] = avg, m_fit[q * nfit + p] = avg;
        }
    if (!status)
        status = mp2_lagrangian(w, job, ns, core, O, o, v, off, p_oo, p_vv, gamma, y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    if (!status && job->func->is_dft && grid)
        status = mp2_xc_setup(w, job, m, grid, ns, &xc_map, &xc_ground);
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_unrel, xc_map, v_unrel);
    for (int s = 0; s < ns && !status; s++) {
        if (!O[s] || !v[s])
            continue;
        const int64_t Os = O[s], vs = v[s];
        const double *Cs = w->C_f + s * n * nmo;
        const gdft_mark am = gdft_arena_mark();
        double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
        double *tmp = gdft_take((size_t)(n * Os) * sizeof(double)), *gov = gdft_take((size_t)(Os * vs) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
            memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_unrel[s], n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cv, vs, 0.0, gov, vs);
        for (int64_t e = 0; e < Os * vs; e++)
            rhs[off[s] + e] = -0.5 * l_ov[off[s] + e] - (ns == 1 ? 2.0 : 1.0) * gov[e];
        gdft_arena_free(am);
    }
    if (!status && dim > 0)
        status = gdft_cphf_zvec(w, job, m, grid, rhs, z_sol);
    for (int s = 0; s < ns && !status; s++) {
        memcpy(p_tot[s], p_unrel[s], (size_t)nn * sizeof(double));
        if (O[s] > 0 && v[s] > 0) {
            const int64_t Os = O[s], vs = v[s];
            const double *Cs = w->C_f + s * n * nmo;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
            double *tmp = gdft_take((size_t)(n * vs) * sizeof(double)), *resp = gdft_take((size_t)nn * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, z_sol + off[s], vs, 0.0, tmp, vs);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, resp, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[s][a * n + b] += resp[a * n + b] + resp[b * n + a];
            gdft_arena_free(am);
        }
        for (int64_t e = 0; e < nn; e++)
            p_tot_sum[e] += p_tot[s][e];
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_tot, xc_map, v_tot);
    if (!status)
        status = mp2_weighted_dens(w, job, ns, core, O, o, v, off, p_oo_full, p_vv, y_pi, y_pa, z_sol, v_tot, w_mp2);

    /* Build unperturbed 2e weights wts and metric for RI and JKFIT bases, plus SCF/MP2 Coulomb coeffs. */
    const int dual_aux = (ctx->df_ri != ctx->df_jk);
    const int64_t naux_jk = ctx->naux_jk;
    double *wts_fit = NULL, *wts = NULL, *metric_d = NULL, *metric_f = NULL;
    double *wts_fit_jk = NULL, *wts_jk = NULL, *metric_d_jk = NULL, *metric_f_jk = NULL;
    double *c_mp2 = gdft_take_zeros(((size_t)naux_jk) * (sizeof(double))), *c_scf = gdft_take_zeros(((size_t)naux_jk) * (sizeof(double)));
    status |= !c_mp2 || !c_scf;
    for (int pass = 0; pass < (dual_aux ? 2 : 1) && !status; pass++) {
        const int do_ri = (!dual_aux || pass == 0), do_jk = (!dual_aux || pass == 1);
        const gdft_dfit *dp = do_ri ? ctx->df_ri : ctx->df_jk;
        const int64_t nf_p = dp->nfit, na_p = dp->mf.naux;
        double *wf_p = gdft_big_alloc((size_t)(nf_p * nn) * sizeof(double));
        double *w_p = na_p == nf_p ? wf_p : gdft_big_alloc((size_t)(na_p * nn) * sizeof(double));
        double *md_p = gdft_take_zeros(((size_t)(na_p * na_p)) * (sizeof(double)));
        double *mf_p = gdft_take((size_t)(na_p * na_p) * sizeof(double));
        if (pass == 0)
            wts_fit = wf_p, wts = w_p, metric_d = md_p, metric_f = mf_p;
        else
            wts_fit_jk = wf_p, wts_jk = w_p, metric_d_jk = md_p, metric_f_jk = mf_p;
        status |= !wf_p || !w_p || !md_p || !mf_p;
        if (status)
            break;
        memset(wf_p, 0, (size_t)(nf_p * nn) * sizeof(double));
        if (do_ri) for (int s = 0; s < ns; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const double *Cs = w->C_f + s * n * nmo;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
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
                double *gv = gdft_take((size_t)(os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                double *ao = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn, n, 0.0, ao, n);
                    double *dst = wf_p + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0 * (ao[a * n + b] + ao[b * n + a]);
                }
                gdft_arena_free(tm);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            gdft_arena_free(am);
        }
        const double hyb = (double)job->func->hyb_x;
        if (do_jk && hyb != 0.0)
            status |= mp2_hess_unrel_hyb(ctx, dp, nf_p, hyb, p_tot, wf_p, md_p) != 0;
        if (!status) {
            if (dp->mf.low)
                mp2_metfac_rx_sym(bl, &dp->mf, n, wf_p, nthreads);
            else
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na_p, nn, nf_p, 1.0, dp->mf.rm12, nf_p, wf_p, nn, 0.0, w_p, nn);
            if (do_ri)
                status |= mp2_metric_aux(bl, &dp->mf, m_fit, 4.0, md_p, nthreads) != 0;
        }
        if (!status && do_jk)
            status |= mp2_hess_unrel_coul(ctx, dp, na_p, p_tot_sum, c_mp2, c_scf, w_p, md_p) != 0;
        for (int64_t e = 0; e < na_p * na_p; e++)
            mf_p[e] = (double)md_p[e];
    }
    if (!dual_aux)
        wts_fit_jk = wts_fit, wts_jk = wts, metric_d_jk = metric_d, metric_f_jk = metric_f;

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
        ctx->wts_fit = wts_fit, ctx->wts = wts, ctx->metric_d = metric_d, ctx->metric_f = metric_f;
        ctx->wts_fit_jk = wts_fit_jk, ctx->wts_jk = wts_jk, ctx->metric_d_jk = metric_d_jk, ctx->metric_f_jk = metric_f_jk;
        ctx->c_mp2 = c_mp2, ctx->c_scf = c_scf;
        return 0;
    }
    if (wts_fit_jk && wts_fit_jk != wts_fit) {
        gdft_big_free(wts_fit_jk);
        if (wts_jk != wts_fit_jk) gdft_big_free(wts_jk);
    }
    for (int s = 0; s < 2; s++) {
        gdft_big_free(b_ov[s]), gdft_big_free(gamma[s]);
        free(y_pi[s]), free(y_pa[s]);
    }
    gdft_big_free(wts_fit);
    if (wts != wts_fit)
        gdft_big_free(wts);
    free(xc_map), free(xc_ground);
    return -1;
}

/* First-derivative fields (nspin, nc, np) of the ground-state functional. */
static void mp2_xc_field(const td_kern *k, const double *grad, int64_t np, int ns, int level, double *pot) {
    const int nc = level ? 4 : 1;
    for (int s = 0; s < ns; s++) {
        double *out = pot + s * nc * np;
        memcpy(out, k->v0 + s * np, (size_t)np * sizeof(double));
        for (int x = 0; x < 3 && level; x++) {
            const double *restrict own = k->h0 + 2 * s * np, *restrict mix = k->h0 + np;
            const double *restrict a = grad + (s * 3 + x) * np, *restrict b = grad + ((1 - s) * 3 + x) * np;
            double *restrict v = out + (1 + x) * np;
#pragma omp simd
            for (int64_t p = 0; p < np; p++)
                v[p] = 2.0 * own[p] * a[p] + mix[p] * b[p];
        }
    }
}

/* Potential derivatives (nspin, 3 natm, n, n) of the ground-state XC potential. */
static int mp2_hess_xc_pot(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const int64_t *fn_atm, int ns, double *vpot) {
    const gdft_mark xmk = gdft_arena_mark();
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int natm = m->natm, level = job->func->level, nc = level ? 4 : 1;
    double *rho = gdft_take((size_t)(8 * np) * sizeof(double)), *grad = rho ? rho + 2 * np : NULL;
    double *pot = gdft_take((size_t)(ns * nc * np) * sizeof(double));
    double *map = gdft_take((size_t)(ns * nc * ns * nc * np) * sizeof(double));
    double *hess = gdft_take((size_t)(9 * natm * natm) * sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !pot || !map || !hess || td_xc_ground(w, job, m, grid, rho, grad, &k)
        || td_kern_map(&k, grad, np, nc, ns, 1.0, job->nthreads, map);
    if (!status) {
        mp2_xc_field(&k, grad, np, ns, level, pot);
        status = gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm,
            ns == 1 ? w->D_f : w->Ds_f, pot, map, job->nthreads, hess, vpot);
    }
    td_kern_free(&k);
    gdft_arena_free(xmk);
    return status ? -1 : 0;
}

/* Analytic change along the density dp of the XC skeleton Hessian (natm, natm, 3, 3) and potential
 * derivatives (nspin, 3 natm, n, n). The Hessian part quadratic in the density is polarized exactly. */
static int mp2_hess_xc_dir(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const int64_t *fn_atm, int ns, const double *dp, double *hess, double *vpot) {
    const gdft_mark xmk = gdft_arena_mark();
    const int64_t n = w->n, nn = n * n, np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int natm = m->natm, level = job->func->level, nc = level ? 4 : 1;
    const int64_t nh = 9 * (int64_t)natm * natm, nv = ns * 3 * (int64_t)natm * nn;
    const int64_t npot = ns * nc * np, nmap = ns * nc * npot;
    if (level == 2)
        return -1;
    double *rho = gdft_take((size_t)(16 * np) * sizeof(double)), *fld = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
    double *shift = gdft_take((size_t)(6 * np) * sizeof(double));
    double *pot = gdft_take_zeros(((size_t)(3 * npot)) * (sizeof(double))), *map = gdft_take((size_t)(3 * nmap) * sizeof(double));
    double *dens = gdft_take((size_t)(ns * nn) * sizeof(double));
    double *h_a = gdft_take((size_t)(4 * nh) * sizeof(double)), *v_a = gdft_take((size_t)(2 * nv) * sizeof(double));
    td_kern k = { 0 }, dk = { 0 };
    double *grad = rho ? rho + 2 * np : NULL, *drho = rho ? rho + 8 * np : NULL, *dgrad = rho ? rho + 10 * np : NULL;
    int status = !rho || !fld || !shift || !pot || !map || !dens || !h_a || !v_a
        || td_xc_ground(w, job, m, grid, rho, grad, &k)
        || gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, dp, job->nthreads, fld);
    if (!status) {
        for (int s = 0; s < 2; s++) {
            const double *src = fld + (ns == 2 ? s : 0) * 5 * np;
            const double part = ns == 2 ? 1.0 : 0.5;
            for (int64_t p = 0; p < np; p++)
                drho[s * np + p] = part * src[p];
            for (int x = 0; x < 3; x++)
                for (int64_t p = 0; p < np; p++)
                    dgrad[(s * 3 + x) * np + p] = level ? part * src[(1 + x) * np + p] : 0.0;
        }
        status = td_kern_dir(&job->func->fxc, np, rho, grad, drho, dgrad, job->nthreads, &k, &dk)
            || td_kern_map(&k, grad, np, nc, ns, 1.0, job->nthreads, map)
            || td_kern_map(&dk, grad, np, nc, ns, 1.0, job->nthreads, map + nmap);
    }
    /* the map is a quadratic polynomial in the ground gradient, so this symmetric difference is its exact derivative */
    for (int dir = 1; dir >= -1 && !status && level; dir -= 2) {
        for (int64_t e = 0; e < 6 * np; e++)
            shift[e] = grad[e] + (double)dir * dgrad[e];
        status = td_kern_map(&k, shift, np, nc, ns, 1.0, job->nthreads, map + 2 * nmap);
        for (int64_t e = 0; e < nmap && !status; e++)
            map[nmap + e] += 0.5 * (double)dir * map[2 * nmap + e];
    }
    double *dpot = pot ? pot + npot : NULL, *zero = pot ? pot + 2 * npot : NULL;
    if (!status) {
        mp2_xc_field(&k, grad, np, ns, level, pot);
        const double *from[8];
        double *to[8];
        for (int s = 0; s < ns; s++)
            for (int a = 0; a < nc; a++)
                from[s * nc + a] = fld + (s * 5 + a) * np, to[s * nc + a] = dpot + (s * nc + a) * np;
        gdft_xc_map(ns * nc, np, map, np, from, to);
        if (ns == 1)
            for (int64_t e = 0; e < npot; e++)
                dpot[e] *= 0.5;
        const double *d0 = ns == 1 ? w->D_f : w->Ds_f;
        status = gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm, d0, dpot, map + nmap,
                     job->nthreads, h_a, v_a)
            || gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm, dp, zero, map,
                job->nthreads, h_a + nh, v_a + nv);
        for (int64_t e = 0; e < nv && !status; e++)
            vpot[e] = v_a[e] + v_a[nv + e];
        if (!status) {
            for (int64_t e = 0; e < nh; e++)
                hess[e] = h_a[e];
            memset(map + 2 * nmap, 0, (size_t)nmap * sizeof(double));
            status = gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm, dp, pot, map + 2 * nmap,
                job->nthreads, h_a + nh, v_a + nv);
            for (int64_t e = 0; e < nh && !status; e++)
                hess[e] += h_a[nh + e];
            for (int dir = 1; dir >= -1 && !status; dir -= 2) {
                for (int64_t e = 0; e < ns * nn; e++)
                    dens[e] = d0[e] + (double)dir * dp[e];
                status = gdft_xc_nuc(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, fn_atm, dens, zero, map,
                    job->nthreads, h_a + nh, v_a + nv);
                for (int64_t e = 0; e < nh && !status; e++)
                    hess[e] += 0.5 * (double)dir * h_a[nh + e];
            }
        }
    }
    td_kern_free(&k), td_kern_free(&dk);
    gdft_arena_free(xmk);
    return status ? -1 : 0;
}

typedef struct {
    mp2_hess_ctx *ctx;
    int dual_aux, do_ri, do_jk;
    const gdft_dfit *d;
    int64_t nfit, naux, max_na;
    double hyb_ve;
    const double *wts, *metric_f;
    double *h_mp2, *h_d, *v2_d, *vtot_exp_all, *j_rhs_c, *ft_save;
    const int64_t *aux_atm, *atm_ao_off, *atm_ao_idx;
    double *b_ov_exp[2], *g_aux[2], *x_occ_exp[2], *x_vrt_exp[2];
    double *pb_aux[2], *pb_fit[2], *b_aux_exp[2];
    double *baux_xo_parts[2], *baux_xv_parts[2], *baux_co[2], *baux_cv[2];
    size_t baux_xo_str[2], baux_xv_str[2];
    int baux_nth;
    double ht_1e, ht_vtot, ht_baux, ht_metc, ht_rx, ht_metx;
} mp2_exp_st;

#define MP2_EXP_UNPACK(ep) \
    mp2_hess_ctx *ctx = (ep)->ctx; \
    const gdft_wfn *w = ctx->w; \
    const gdft_mol *m = ctx->m; \
    const gdft_grid *grid = ctx->grid; \
    const gdft_cphf_nuc *nuc = ctx->nuc; \
    const gdft_blas *bl = ctx->bl; \
    const gdft_cint *ci = ctx->ci; \
    const gdft_dfit *d = (ep)->d; \
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm; \
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = (ep)->nfit, naux = (ep)->naux; \
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim; \
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off; \
    const int do_ri = (ep)->do_ri, do_jk = (ep)->do_jk, dual_aux = (ep)->dual_aux; \
    const double hyb_ve = (ep)->hyb_ve; \
    double *const *p_tot = ctx->p_tot, *const *b_ov = ctx->b_ov; \
    const double *p_tot_sum = ctx->p_tot_sum, *w_mp2 = ctx->w_mp2; \
    const double *wts = (ep)->wts, *metric_f = (ep)->metric_f; \
    double *h_mp2 = (ep)->h_mp2, *h_d = (ep)->h_d, *v2_d = (ep)->v2_d; \
    double *vtot_exp_all = (ep)->vtot_exp_all, *j_rhs_c = (ep)->j_rhs_c, *ft_save = (ep)->ft_save; \
    const int64_t *aux_atm = (ep)->aux_atm, *atm_ao_off = (ep)->atm_ao_off, *atm_ao_idx = (ep)->atm_ao_idx; \
    const int64_t max_na = (ep)->max_na; \
    double **b_ov_exp = (ep)->b_ov_exp, **g_aux = (ep)->g_aux; \
    double **x_occ_exp = (ep)->x_occ_exp, **x_vrt_exp = (ep)->x_vrt_exp; \
    double **pb_aux = (ep)->pb_aux, **pb_fit = (ep)->pb_fit, **b_aux_exp = (ep)->b_aux_exp; \
    double **baux_xo_parts = (ep)->baux_xo_parts, **baux_xv_parts = (ep)->baux_xv_parts; \
    double **baux_co = (ep)->baux_co, **baux_cv = (ep)->baux_cv; \
    const size_t *baux_xo_str = (ep)->baux_xo_str, *baux_xv_str = (ep)->baux_xv_str; \
    const int baux_nth = (ep)->baux_nth; \
    (void)w; (void)m; (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; \
    (void)nthreads; (void)ns; (void)natm; (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; \
    (void)nx; (void)nxu; (void)core; (void)dim; (void)O; (void)o; (void)v; (void)off; \
    (void)do_ri; (void)do_jk; (void)dual_aux; (void)hyb_ve; (void)p_tot; (void)b_ov; (void)p_tot_sum; (void)w_mp2; \
    (void)wts; (void)metric_f; (void)h_mp2; (void)h_d; (void)v2_d; (void)vtot_exp_all; (void)j_rhs_c; (void)ft_save; \
    (void)aux_atm; (void)atm_ao_off; (void)atm_ao_idx; (void)max_na; \
    (void)b_ov_exp; (void)g_aux; (void)x_occ_exp; (void)x_vrt_exp; \
    (void)pb_aux; (void)pb_fit; (void)b_aux_exp; (void)baux_xo_parts; (void)baux_xv_parts; \
    (void)baux_co; (void)baux_cv; (void)baux_xo_str; (void)baux_xv_str; (void)baux_nth

static int mp2_hess_exp_1e(mp2_exp_st *ep) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
    /* Explicit 1e 2nd derivatives + 1e 1st derivatives h_d (nx, nn). */
    if (!status) {
        double *part1 = gdft_take_zeros(((size_t)(9 * natm * natm)) * (sizeof(double)));
        double *env = gdft_take((size_t)m->env_len * sizeof(double));
        status = !part1 || !env;
        if (!status) {
            memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
            double *kk = gdft_vec_ints(ci->ipkinip, m, env, 9, nthreads);
            double *vv = gdft_vec_ints(ci->ipnucip, m, env, 9, nthreads);
            double *pp = gdft_vec_ints(ci->ipovlpip, m, env, 9, nthreads);
            double *dk = gdft_vec_ints(ci->ipkin, m, env, 3, nthreads);
            double *dv = gdft_vec_ints(ci->ipnuc, m, env, 3, nthreads);
            status = !kk || !vv || !pp || !dk || !dv;
            if (!status) {
                for (int c = 0; c < 9; c++)
                    for (int64_t i = 0; i < n; i++) {
                        const double *restrict tk = kk + c * nn + i * n, *restrict tv = vv + c * nn + i * n;
                        const double *restrict to = pp + c * nn + i * n;
                        const double *restrict pd = p_tot_sum + i * n, *restrict wd = w_mp2 + i * n;
                        for (int64_t first = 0, end; first < n; first = end) {
                            for (end = first + 1; end < n && nuc->fn_atm[end] == nuc->fn_atm[first]; end++) {
                            }
                            double sum = 0.0;
                            for (int64_t j = first; j < end; j++)
                                sum += (tk[j] + tv[j]) * pd[j] - to[j] * wd[j];
                            part1[((nuc->fn_atm[i] * natm + nuc->fn_atm[first]) * 3 + c / 3) * 3 + c % 3] += 2.0 * (double)sum;
                        }
                    }
                for (int64_t e = 0; e < 3 * nn; e++)
                    dk[e] += dv[e];
                for (int A = 0; A < natm; A++)
                    for (int x = 0; x < 3; x++) {
                        double *out_m = h_d + (3 * A + x) * nn;
                        const double *src = dk + x * nn;
                        for (int64_t mu = 0; mu < n; mu++)
                            if (nuc->fn_atm[mu] == A)
                                for (int64_t nu = 0; nu < n; nu++) {
                                    out_m[mu * n + nu] -= src[mu * n + nu];
                                    out_m[nu * n + mu] -= src[mu * n + nu];
                                }
                    }
            }
                for (int A = 0; A < natm && !status; A++) {
                for (int a = 0; a < 3; a++)
                    env[_MP2_PTR_RINV + a] = m->xyz_d[3 * A + a];
                double *first = gdft_vec_ints(ci->iprinv, m, env, 3, nthreads);
                double *bra = gdft_vec_ints(ci->ipiprinv, m, env, 9, nthreads);
                double *ket = gdft_vec_ints(ci->iprinvip, m, env, 9, nthreads);
                status = !first || !bra || !ket;
                if (!status) {
                    const double z = (double)m->zval[A];
                    for (int x = 0; x < 3; x++)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                h_d[(3 * A + x) * nn + i * n + j] -= z * (first[x * nn + i * n + j] + first[x * nn + j * n + i]);
                    for (int c = 0; c < 9; c++)
                        for (int64_t i = 0; i < n; i++) {
                            double sum = 0.0;
                            const double *restrict a = bra + c * nn + i * n, *restrict b = ket + c * nn + i * n;
                            const double *restrict pd = p_tot_sum + i * n;
#pragma omp simd reduction(+ : sum)
                            for (int64_t j = 0; j < n; j++)
                                sum += (a[j] + b[j]) * pd[j];
                            const double val = 2.0 * (double)z * (double)sum;
                            part1[((nuc->fn_atm[i] * natm + A) * 3 + c / 3) * 3 + c % 3] += val;
                            part1[((A * natm + nuc->fn_atm[i]) * 3 + c % 3) * 3 + c / 3] += val;
                        }
                }
                    }
            if (!status)
                for (int64_t x = 0; x < nx; x++)
                    for (int64_t y = 0; y < nx; y++)
                        h_mp2[x * nx + y] += part1[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
        }
        
    }

    return status;
}

static int mp2_hess_exp_2c(mp2_exp_st *ep) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
    if (!status) {
        double *dd = gdft_take_zeros(((size_t)(9 * naux * naux)) * (sizeof(double)));
        double *ds = gdft_take((size_t)(18 * naux * naux) * sizeof(double));
        double *part2 = gdft_take_zeros(((size_t)(9 * natm * natm)) * (sizeof(double)));
        const int64_t fns[2] = { ci->eri2c_ipip, ci->eri2c_ipvip }, shs[2] = { m->nbas, d->nsh };
        status = !dd || !ds || !part2;
        for (int t = 0; t < 2 && !status; t++) {
            memset(dd, 0, (size_t)(9 * naux * naux) * sizeof(double));
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, d->bas, d->nsh, d->env), dd, d->offs,
                shs, shs, 0, 9, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            for (int64_t e = 0; e < 9 * naux * naux; e++)
                ds[t * 9 * naux * naux + e] = (double)dd[e];
        }
        if (!status) {
            status = gdft_df_mhess(naux, natm, nthreads, aux_atm, ds, ds + 9 * naux * naux, metric_f, part2);
            for (int64_t x = 0; x < nx; x++)
                for (int64_t y = 0; y < nx; y++)
                    h_mp2[x * nx + y] += part2[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
        }
        /* 1st-order metric derivative table (3, naux, naux) */
        if (!status) {
            gdft_int_mat(ci->iperi2c, 0, gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                v2_d, d->offs, shs, shs, 0, 3, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
        }
        
    }

    return status;
}

static int mp2_hess_exp_3c_jk_blk(mp2_exp_st *ep, int64_t b0, int64_t nb, const int64_t *own, const double *first) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
    const double ht_vt0 = gdft_trc_now();
            /* Accumulate J^{(x)}[P_tot_sum] and (if hyb) K^{(x)}[P_tot,s] into vtot_exp_all for block [b0, b0+nb). */
            if (!status && do_jk) {
                const double hyb = (double)ctx->job->func->hyb_x;
                const double kx_fac = (ns == 1 ? 0.5 : 1.0) * hyb;
                const int saved_ve = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads)
                    bl->set_threads(1);
                const int64_t pt_v_raw = (nthreads > nxu && nxu > 0) ? (nthreads + nxu - 1) / nxu : 1;
                const int64_t pt_v = pt_v_raw > nb ? (nb > 0 ? nb : 1) : pt_v_raw;
                const int nth_v = (nthreads > 1 && nxu * pt_v > 1) ? nthreads : 1;
                const int64_t nv_lk = nxu * ns;
                const gdft_mark vmark = gdft_arena_mark();
#ifdef _OPENMP
                omp_lock_t *v_locks = (nth_v > 1 && pt_v > 1) ? gdft_take((size_t)nv_lk * sizeof(omp_lock_t)) : NULL;
                if (v_locks)
                    for (int64_t lk = 0; lk < nv_lk; lk++) omp_init_lock(&v_locks[lk]);
#endif
#pragma omp parallel num_threads(nth_v) if (nth_v > 1)
                {
                    const gdft_mark tam = gdft_arena_mark();
                    double *mat = gdft_take((size_t)nn * sizeof(double));
                    double *acc_j = gdft_take((size_t)(ns * nn) * sizeof(double));
                    double *acc_k = hyb != 0.0 ? gdft_take((size_t)(ns * nn) * sizeof(double)) : NULL;
                    double *ha = gdft_take((size_t)(max_na * n) * sizeof(double));
                    double *pba = hyb != 0.0 ? gdft_take((size_t)(max_na * n) * sizeof(double)) : NULL;
                    double *tmp_a = hyb != 0.0 ? gdft_take((size_t)(max_na * n) * sizeof(double)) : NULL;
#pragma omp for collapse(2) schedule(dynamic, 1)
                    for (int64_t x = 0; x < nxu; x++) {
                        for (int64_t pt = 0; pt < pt_v; pt++) {
                            const int64_t p0 = (nb * pt) / pt_v;
                            const int64_t p1 = (nb * (pt + 1)) / pt_v;
                            if (p1 <= p0)
                                continue;
                            const int64_t u = x / 3, k = x % 3;
                            const int A = ctx->rep_atm[u];
                            const int64_t a0 = atm_ao_off[A], na = atm_ao_off[A + 1] - a0;
                            const int64_t *rows = atm_ao_idx + a0;
                            const double *h0k = first + k * nn * nb;
                            const double *restrict pts = ctx->p_tot_sum;
                            memset(acc_j, 0, (size_t)(ns * nn) * sizeof(double));
                            if (acc_k)
                                memset(acc_k, 0, (size_t)(ns * nn) * sizeof(double));
                            for (int64_t p = p0; p < p1; p++) {
                                const int64_t gp = b0 + p, A_p = own[p];
                                const double cm = (double)ctx->c_mp2[gp];
                                const double *restrict hkp_c = ft_save ? (ft_save + (k * naux + gp) * nn) : NULL;
                                if (A != A_p) {
                                    if (na <= 0)
                                        continue;
                                    double dot_p = 0.0;
                                    for (int64_t r = 0; r < na; r++) {
                                        const int64_t mu = rows[r];
                                        double *restrict har = ha + r * n;
                                        if (hkp_c) {
                                            const double *restrict hrow = hkp_c + mu * n;
                                            memcpy(har, hrow, (size_t)n * sizeof(double));
                                            for (int64_t nu = 0; nu < n; nu++)
                                                dot_p -= hrow[nu] * (pts[mu * n + nu] + pts[nu * n + mu]);
                                        } else {
                                            for (int64_t nu = 0; nu < n; nu++) {
                                                const double val = h0k[(mu * n + nu) * nb + p];
                                                har[nu] = val;
                                                dot_p -= val * (pts[mu * n + nu] + pts[nu * n + mu]);
                                            }
                                        }
                                    }
                                    j_rhs_c[x * naux + gp] += dot_p;
                                    for (int s = 0; s < ns; s++) {
                                        double *restrict dj = acc_j + s * nn;
                                        const int has_k = (hyb_ve != 0.0 && pb_aux[s] && acc_k);
                                        if (has_k) {
                                            double *restrict dk = acc_k + s * nn;
                                            const double *pbp = pb_aux[s] + gp * nn;
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, n, n, kx_fac, ha, n, pbp, n, 0.0, tmp_a, n);
                                            for (int64_t r = 0; r < na; r++)
                                                memcpy(pba + r * n, pbp + rows[r] * n, (size_t)n * sizeof(double));
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, na, kx_fac, ha, n, pba, n, 1.0, dk, n);
                                            for (int64_t r = 0; r < na; r++) {
                                                const int64_t mu = rows[r];
                                                const double *ta_r = tmp_a + r * n;
                                                double *dk_r = dk + mu * n;
                                                for (int64_t nu = 0; nu < n; nu++)
                                                    dk_r[nu] += ta_r[nu];
                                            }
                                        }
                                        for (int64_t r = 0; r < na; r++) {
                                            const int64_t mu = rows[r];
                                            const double *har = ha + r * n;
                                            double *dr = dj + mu * n;
                                            for (int64_t nu = 0; nu < n; nu++) {
                                                const double c = -cm * har[nu];
                                                dr[nu] += c;
                                                dj[nu * n + mu] += c;
                                            }
                                        }
                                    }
                                } else {
                                    double dot_p = 0.0;
                                    for (int64_t mu = 0; mu < n; mu++) {
                                        const int am = nuc->fn_atm[mu] == A;
                                        for (int64_t nu = 0; nu < n; nu++) {
                                            const double val = hkp_c ? hkp_c[mu * n + nu] : h0k[(mu * n + nu) * nb + p];
                                            const double val_t = hkp_c ? hkp_c[nu * n + mu] : h0k[(nu * n + mu) * nb + p];
                                            double acc = val + val_t;
                                            if (am)
                                                acc -= val;
                                            if (nuc->fn_atm[nu] == A)
                                                acc -= val_t;
                                            mat[mu * n + nu] = acc;
                                            dot_p += acc * pts[mu * n + nu];
                                        }
                                    }
                                    j_rhs_c[x * naux + gp] += dot_p;
                                    for (int s = 0; s < ns; s++) {
                                        double *restrict dj = acc_j + s * nn;
                                        const int has_k = (hyb_ve != 0.0 && pb_aux[s] && acc_k);
                                        if (has_k)
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -kx_fac, mat, n, pb_aux[s] + gp * nn, n, 1.0, acc_k + s * nn, n);
                                        for (int64_t e = 0; e < nn; e++)
                                            dj[e] += cm * mat[e];
                                    }
                                }
                            }
                            for (int s = 0; s < ns; s++) {
                                double *restrict dj = acc_j + s * nn;
                                if (hyb_ve != 0.0 && pb_aux[s] && acc_k) {
                                    const double *restrict dk = acc_k + s * nn;
                                    for (int64_t a = 0; a < n; a++)
                                        for (int64_t b = 0; b < n; b++)
                                            dj[a * n + b] += dk[a * n + b] + dk[b * n + a];
                                }
                                const int64_t lk = x * ns + s;
                                double *restrict gdst = vtot_exp_all + lk * nn;
#ifdef _OPENMP
                                if (v_locks) omp_set_lock(&v_locks[lk]);
#endif
                                for (int64_t e = 0; e < nn; e++)
                                    gdst[e] += dj[e];
#ifdef _OPENMP
                                if (v_locks) omp_unset_lock(&v_locks[lk]);
#endif
                            }
                        }
                    }
                    gdft_arena_free(tam);
                }
#ifdef _OPENMP
                if (v_locks)
                    for (int64_t lk = 0; lk < nv_lk; lk++) omp_destroy_lock(&v_locks[lk]);
#endif
                gdft_arena_free(vmark);
                if (bl->set_threads && saved_ve > 0)
                    bl->set_threads(saved_ve);
                (void)kx_fac;
            }
            ep->ht_vtot += gdft_trc_now() - ht_vt0;
    return status;
}

static int mp2_hess_exp_3c_mo_blk(mp2_exp_st *ep, int64_t b0, int64_t nb, const int64_t *own, const double *first) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
    const double ht_ba0 = gdft_trc_now();
            /* Accumulate (ia | P)^(x) in MO basis + x_occ_exp/x_vrt_exp for block [b0, b0 + nb):
             * parallel over p, hoisted gn_e, and O(n_A/n) atom-row slicing for A != A_p. */
            if (do_ri) for (int s = 0; s < ns && !status; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s];
                const double *co = baux_co[s], *cv = baux_cv[s];
                const int nth_m = (nthreads > 1 && nb > 1) ? nthreads : 1;
                const int sv_m = mp2_blas_single(bl, nth_m > 1);
                const size_t xo_str = baux_xo_str[s], xv_str = baux_xv_str[s];
                double *xo_parts = baux_xo_parts[s], *xv_parts = baux_xv_parts[s];
#pragma omp parallel num_threads(nth_m) if (nth_m > 1)
                {
                    const int tid = gdft_tid();
                    const gdft_mark tm = gdft_arena_mark();
                    double *loc_xo = xo_parts + (size_t)tid * xo_str;
                    double *loc_xv = xv_parts + (size_t)tid * xv_str;
                    double *mat = gdft_take((size_t)nn * sizeof(double));
                    double *tmp = gdft_take((size_t)(os * n) * sizeof(double));
                    double *mov = gdft_take((size_t)(os * vs) * sizeof(double));
                    double *gn_e = gdft_take((size_t)(os * n) * sizeof(double));
                    double *ha = gdft_take((size_t)(max_na * n) * sizeof(double));
                    double *co_a = gdft_take((size_t)(max_na * os) * sizeof(double));
                    double *cv_a = gdft_take((size_t)(max_na * vs) * sizeof(double));
                    double *gn_a = gdft_take((size_t)(os * max_na) * sizeof(double));
                    double *h_co = gdft_take((size_t)(max_na * os) * sizeof(double));
                    double *h_gn = gdft_take((size_t)(max_na * os) * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t gp = b0 + p, A_p = own[p];
                        const double *gv_e = g_aux[s] + gp * os * vs;
                        /* Hoisted once per p (was recomputed 3*nu times!) */
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv_e, vs, cv, vs, 0.0, gn_e, n);
                        for (int k = 0; k < 3; k++) {
                            const double *h0k = first + k * nn * nb;
                            for (int64_t u = 0; u < ctx->nu; u++) {
                                const int A = ctx->rep_atm[u];
                                const int64_t x = 3 * u + k;
                                const int64_t a0 = atm_ao_off[A], na = atm_ao_off[A + 1] - a0;
                                if (A != A_p) {
                                    if (na <= 0)
                                        continue;
                                    const int64_t *rows = atm_ao_idx + a0;
                                    const double *restrict hkp_c = ft_save ? (ft_save + (k * naux + gp) * nn) : NULL;
                                    for (int64_t r = 0; r < na; r++) {
                                        const int64_t mu = rows[r];
                                        double *har = ha + r * n;
                                        if (hkp_c)
                                            memcpy(har, hkp_c + mu * n, (size_t)n * sizeof(double));
                                        else
                                            for (int64_t nu = 0; nu < n; nu++)
                                                har[nu] = h0k[(mu * n + nu) * nb + p];
                                        memcpy(co_a + r * os, co + mu * os, (size_t)os * sizeof(double));
                                        memcpy(cv_a + r * vs, cv + mu * vs, (size_t)vs * sizeof(double));
                                        for (int64_t i = 0; i < os; i++)
                                            gn_a[i * na + r] = gn_e[i * n + mu];
                                    }
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, os, n, 1.0, ha, n, co, os, 0.0, h_co, os);
                                    if (b_aux_exp[s]) {
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, na, -1.0, co_a, os, ha, n, 0.0, tmp, n);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, tmp, n, cv, vs, 0.0, mov, vs);
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, vs, na, -1.0, h_co, os, cv_a, vs, 1.0, mov, vs);
                                        for (int64_t i = 0; i < os; i++)
                                            memcpy(b_aux_exp[s] + ((x * os + i) * naux + gp) * vs, mov + i * vs,
                                                (size_t)vs * sizeof(double));
                                    }
                                    /* x_occ_exp += 4 * (-H_A - H_A^T) * gn_e^T */
                                    double *xo_x = loc_xo + x * n * os;
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, os, n, -4.0, ha, n, gn_e, n, 0.0, h_gn, os);
                                    for (int64_t r = 0; r < na; r++) {
                                        double *dst_r = xo_x + rows[r] * os;
                                        const double *src_r = h_gn + r * os;
for (int64_t i = 0; i < os; i++)
                                            dst_r[i] += src_r[i];
                                    }
                                    bl->dgemm(ROW_MAJOR, TRANS, TRANS, n, os, na, -4.0, ha, n, gn_a, na, 1.0, xo_x, os);
                                    /* tmp (n, os) = (-H_A - H_A^T) * co, then x_vrt_exp += 4 * tmp * gv_e */
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, os, na, -1.0, ha, n, co_a, os, 0.0, tmp, os);
                                    for (int64_t r = 0; r < na; r++) {
                                        double *dst_r = tmp + rows[r] * os;
                                        const double *src_r = h_co + r * os;
for (int64_t i = 0; i < os; i++)
                                            dst_r[i] -= src_r[i];
                                    }
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, tmp, os, gv_e, vs, 1.0,
                                        loc_xv + x * n * vs, vs);
                                } else {
                                    const double *restrict hkp_c = ft_save ? (ft_save + (k * naux + gp) * nn) : NULL;
                                    for (int64_t mu = 0; mu < n; mu++) {
                                        const int am = nuc->fn_atm[mu] == A;
                                        for (int64_t nu = 0; nu < n; nu++) {
                                            const double val = hkp_c ? hkp_c[mu * n + nu] : h0k[(mu * n + nu) * nb + p];
                                            const double val_t = hkp_c ? hkp_c[nu * n + mu] : h0k[(nu * n + mu) * nb + p];
                                            double acc = val + val_t;
                                            if (am)
                                                acc -= val;
                                            if (nuc->fn_atm[nu] == A)
                                                acc -= val_t;
                                            mat[mu * n + nu] = acc;
                                        }
                                    }
                                    if (b_aux_exp[s]) {
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0, co, os, mat, n, 0.0, tmp, n);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, tmp, n, cv, vs, 0.0, mov, vs);
                                        for (int64_t i = 0; i < os; i++)
                                            memcpy(b_aux_exp[s] + ((x * os + i) * naux + gp) * vs, mov + i * vs,
                                                (size_t)vs * sizeof(double));
                                    }
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, mat, n, gn_e, n, 1.0,
                                        loc_xo + x * n * os, os);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, mat, n, co, os, 0.0, tmp, os);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, tmp, os, gv_e, vs, 1.0,
                                        loc_xv + x * n * vs, vs);
                                }
                            }
                        }
                    }
                    gdft_arena_free(tm);
                }
                mp2_blas_restore(bl, sv_m);
            }
            ep->ht_baux += gdft_trc_now() - ht_ba0;
    return status;
}

static int mp2_hess_exp_metric_bov(mp2_exp_st *ep, void *opt, const double *part3) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
        if (do_ri) {
            const double ht_red0 = gdft_trc_now();
            for (int s = 0; s < ns; s++) {
                if (!status && baux_xo_parts[s] && baux_xv_parts[s]) {
                    const int64_t os = o[s], vs = v[s];
                    const size_t xo_str = baux_xo_str[s], xv_str = baux_xv_str[s];
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                    for (int64_t x = 0; x < nxu; x++) {
                        double *restrict xd = x_occ_exp[s] + x * n * os;
                        double *restrict vd = x_vrt_exp[s] + x * n * vs;
                        for (int t = 0; t < baux_nth; t++) {
                            const double *restrict lx = baux_xo_parts[s] + (size_t)t * xo_str + x * n * os;
                            const double *restrict lv = baux_xv_parts[s] + (size_t)t * xv_str + x * n * vs;
                            for (int64_t e = 0; e < n * os; e++) xd[e] += lx[e];
                            for (int64_t e = 0; e < n * vs; e++) vd[e] += lv[e];
                        }
                    }
                }
                gdft_big_free(baux_xo_parts[s]);
                gdft_big_free(baux_xv_parts[s]);
                
                
            }
            ep->ht_baux += gdft_trc_now() - ht_red0;
        }
        if (opt)
            ci->opt_del(&opt);
        if (!status) {
            for (int64_t x = 0; x < nx; x++)
                for (int64_t y = 0; y < nx; y++)
                    h_mp2[x * nx + y] += part3[(((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3];
            if (do_ri) {
            const int sv_he = mp2_blas_single(bl, nthreads > 1 && (nxu > 1 || nfit > 1));
            const double ht_mc0 = gdft_trc_now();
            /* Transform b_aux_exp -> b_ov_exp and subtract 0.5 * (V^{-1/2} V^(x) V^{-1/2}) * B */
            double *m_x_fit_all = !ctx->stream_ov ? gdft_take((size_t)(nxu * nfit * naux + 1) * sizeof(double)) : NULL;
            if (!ctx->stream_ov) {
            if (!m_x_fit_all)
                status = -1;
            else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                for (int64_t x = 0; x < nxu; x++) {
                    const gdft_mark xam = gdft_arena_mark();
                    double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                    mp2_v2d_fill(v2_d, aux_atm, naux, ctx->u_map[x], vx);
                    double *m_x_fit = m_x_fit_all + x * nfit * naux;
                    if (!d->mf.low) {
                        double *tmp_m = gdft_take((size_t)(naux * nfit + 1) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0, d->mf.rm12, nfit, vx, naux, 0.0,
                            tmp_m, naux);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5, tmp_m, naux, d->mf.rm12, nfit,
                            0.0, m_x_fit, nfit);
                    } else {
                        double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                        const int64_t A_g = ctx->u_map[x] / 3;
                        int64_t gp0 = naux, gp1 = 0;
                        int gctg = 1;
                        for (int64_t p = 0; p < naux; p++) {
                            if (aux_atm[p] == A_g) {
                                if (p < gp0) gp0 = p;
                                if (p + 1 > gp1) gp1 = p + 1;
                            }
                        }
                        for (int64_t p = gp0; p < gp1; p++)
                            if (aux_atm[p] != A_g) gctg = 0;
                        if (gctg && gp1 > gp0)
                            mp2_chol_gauge_atm(bl, &d->mf, vx, gp0, gp1, dmx, m_x_fit);
                        else
                            mp2_chol_gauge(bl, &d->mf, vx, dmx, m_x_fit);
                    }
                    gdft_arena_free(xam);
                }
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s];
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu * os > 1)
                    for (int64_t x = 0; x < nxu; x++) {
                        for (int64_t i = 0; i < os; i++) {
                            const double *m_x_fit = m_x_fit_all + x * nfit * naux;
                            const double *src = b_aux_exp[s] + (x * os + i) * naux * vs;
                            double *dst = b_ov_exp[s] + (x * os + i) * nfit * vs;
                            if (!d->mf.low) {
                                const gdft_mark sam = gdft_arena_mark();
                                double *src_c = (src == dst) ? gdft_take((size_t)(naux * vs) * sizeof(double)) : NULL;
                                if (src_c)
                                    memcpy(src_c, src, (size_t)(naux * vs) * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, vs, naux, 1.0, d->mf.rm12, nfit,
                                    src_c ? src_c : src, vs, 0.0, dst, vs);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0, m_x_fit, nfit,
                                    b_ov[s] + i * nfit * vs, vs, 1.0, dst, vs);
                                gdft_arena_free(sam);
                            } else {
                                const gdft_mark sam = gdft_arena_mark();
                                double *ddst = gdft_take((size_t)(naux * vs) * sizeof(double));
                                for (int64_t p = 0; p < naux; p++)
                                    for (int64_t a = 0; a < vs; a++)
                                        ddst[p * vs + a] = d->mf.scl[p] * (double)src[p * vs + a];
                                bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, vs, 1.0, d->mf.low,
                                    naux, ddst, vs);
                                for (int64_t e = 0; e < nfit * vs; e++)
                                    dst[e] = (double)ddst[e];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0, m_x_fit, nfit,
                                    b_ov[s] + i * nfit * vs, vs, 1.0, dst, vs);
                                gdft_arena_free(sam);
                            }
                        }
                    }
                }
                
            }
            }
            ep->ht_metc += gdft_trc_now() - ht_mc0;
            const double ht_rx0 = gdft_trc_now();
            /* R^x contribution to x_occ_exp and x_vrt_exp: precompute B^Q * C_o (nfit, n, os) once */
            double *bco_all[2] = { NULL, NULL };
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s];
                const double *Cs = w->C_f + s * n * nmo;
                bco_all[s] = gdft_big_alloc((size_t)(nfit * n * os) * sizeof(double));
                if (bco_all[s]) {
                    double *co0 = gdft_take((size_t)(n * os) * sizeof(double));
                    if (co0) {
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int64_t i = 0; i < os; i++)
                                co0[mu * os + i] = Cs[mu * nmo + core + i];
                        const int is_pk = gdft_df_is_pk(d->store);
#pragma omp parallel num_threads(nthreads)
                        {
                            const gdft_mark tm = gdft_arena_mark();
                            double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
                            for (int64_t p = 0; p < nfit; p++) {
                                const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n,
                                    co0, os, 0.0, bco_all[s] + p * n * os, os);
                            }
                            gdft_arena_free(tm);
                        }
                        
                    }
                }
            }
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const gdft_mark vxm = gdft_arena_mark();
                double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                mp2_v2d_fill(v2_d, aux_atm, naux, ctx->u_map[x], vx);
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s], Os = O[s], ov = os * vs;
                    const double *Cs = w->C_f + s * n * nmo;
                    const gdft_mark sam = gdft_arena_mark();
                    double *vg = gdft_take((size_t)(naux * ov) * sizeof(double));
                    double *vgf = gdft_take((size_t)((d->mf.low ? naux : nfit) * ov) * sizeof(double));
                    double *co = gdft_take((size_t)(n * os) * sizeof(double));
                    double *cv = gdft_take((size_t)(n * vs) * sizeof(double));
                    double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                    double *tmp = gdft_take((size_t)(n * os) * sizeof(double));
                    if (vg && vgf) {
                        for (int64_t mu = 0; mu < n; mu++) {
                            for (int64_t i = 0; i < os; i++)
                                co[mu * os + i] = Cs[mu * nmo + core + i];
                            for (int64_t a = 0; a < vs; a++)
                                cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                        }
                        if (!d->mf.low) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ov, naux, -0.5, vx, naux, g_aux[s], ov, 0.0,
                                vg, ov);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, ov, naux, 1.0, d->mf.rm12, nfit, vg, ov, 0.0,
                                vgf, ov);
                        } else {
                            const gdft_mark dam = gdft_arena_mark();
                            double *work = gdft_take((size_t)(naux * naux) * sizeof(double));
                            double *gx = gdft_take((size_t)(nfit * nfit) * sizeof(double));
                            {
                                const int64_t A_g = ctx->u_map[x] / 3;
                                int64_t gp0 = naux, gp1 = 0;
                                int gctg = 1;
                                for (int64_t p = 0; p < naux; p++) {
                                    if (aux_atm[p] == A_g) {
                                        if (p < gp0) gp0 = p;
                                        if (p + 1 > gp1) gp1 = p + 1;
                                    }
                                }
                                for (int64_t p = gp0; p < gp1; p++)
                                    if (aux_atm[p] != A_g) gctg = 0;
                                if (gctg && gp1 > gp0)
                                    mp2_chol_gauge_atm(bl, &d->mf, vx, gp0, gp1, work, gx);
                                else
                                    mp2_chol_gauge(bl, &d->mf, vx, work, gx);
                            }
                            for (int64_t i = 0; i < os; i++)
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, vs, nfit, 1.0, gx, nfit,
                                    ctx->gamma[s] + i * nfit * vs, vs, 0.0, vgf + i * vs, ov);
                            gdft_arena_free(dam);
                        }
                        const gdft_mark pmk = gdft_arena_mark();
                        double *bfull = gdft_df_is_pk(d->store) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
                        for (int64_t p = 0; p < nfit; p++) {
                            const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull);
                            const double *bco_p = bco_all[s] ? bco_all[s] + p * n * os : NULL;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, vgf + p * ov, vs, cv, vs, 0.0,
                                gn, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gn, n, 1.0,
                                x_occ_exp[s] + x * n * os, os);
                            if (!bco_p) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n, co, os, 0.0, tmp, os);
                                bco_p = tmp;
                            }
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bco_p, os, vgf + p * ov, vs, 1.0,
                                x_vrt_exp[s] + x * n * vs, vs);
                        }
                        gdft_arena_free(pmk);
                    }

                    gdft_arena_free(sam);
                }
                gdft_arena_free(vxm);
            }
            mp2_blas_restore(bl, sv_he);
            for (int s = 0; s < 2; s++)
                gdft_big_free(bco_all[s]);
            ep->ht_rx += gdft_trc_now() - ht_rx0;
            }
        }
        for (int s = 0; s < 2; s++)
            if (b_aux_exp[s] && b_aux_exp[s] != b_ov_exp[s])
                gdft_big_free(b_aux_exp[s]);
    return status;
}

static int mp2_hess_exp_metric_jk(mp2_exp_st *ep) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
        if (!status && do_jk) {
            /* Add sum_P (mu nu | P) [V^-1 (j_rhs_c - V^x c_mp2)]_P = sum_q B^q (R^T (j_rhs_c - V^x c_mp2))_q */
            double *c_mp2_f = gdft_take((size_t)naux * sizeof(double));
            double *rhs_fit = gdft_take_zeros(((size_t)(nxu * naux)) * (sizeof(double)));
            double *add_j = gdft_take((size_t)nn * sizeof(double));
            if (c_mp2_f && rhs_fit && add_j) {
                for (int64_t p = 0; p < naux; p++)
                    c_mp2_f[p] = (double)ctx->c_mp2[p];
                for (int64_t x = 0; x < nxu; x++) {
                    double *rx = j_rhs_c + x * naux;
                    mp2_v2d_axpy_mv(v2_d, aux_atm, naux, ctx->u_map[x], -1.0, c_mp2_f, rx);
                }
                if (!d->mf.low) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nfit, naux, 1.0, j_rhs_c, naux, d->mf.rm12, nfit, 0.0, rhs_fit, naux);
                } else {
                    /* R^T = L^{-1} D (matching w->dfb = R^T (mu nu | P)) */
                    double *dr = gdft_take((size_t)(naux * nxu) * sizeof(double));
                    if (dr) {
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                dr[p * nxu + x] = d->mf.scl[p] * (double)j_rhs_c[x * naux + p];
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, nxu, 1.0, d->mf.low, naux, dr, nxu);
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t x = 0; x < nxu; x++)
                                rhs_fit[p * nxu + x] = (double)dr[p * nxu + x];
                        
                    }
                }
                const int is_pk_j = gdft_df_is_pk(d->store);
                const gdft_mark jmk = gdft_arena_mark();
                double *bfull_j = is_pk_j ? gdft_take((size_t)nn * sizeof(double)) : NULL;
                for (int64_t x = 0; x < nxu; x++) {
                    memset(add_j, 0, (size_t)nn * sizeof(double));
                    if (!d->mf.low && !is_pk_j) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, nn, nfit, 1.0, rhs_fit + x * naux, nfit, d->store, nn, 0.0, add_j, nn);
                    } else {
                        for (int64_t p = 0; p < nfit; p++) {
                            const double cf = !d->mf.low ? rhs_fit[x * naux + p] : rhs_fit[p * nxu + x];
                            const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull_j);
                            for (int64_t e = 0; e < nn; e++)
                                add_j[e] += cf * bp[e];
                        }
                    }
                    for (int s = 0; s < ns; s++) {
                        double *dst = vtot_exp_all + (x * ns + s) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] += add_j[e];
                    }
                }
                gdft_arena_free(jmk);
            }
            
        }
        const double ht_mx0 = gdft_trc_now();
        if (!status && hyb_ve != 0.0) {
            /* Atom-sparse metric derivative exchange: V^(x)[P,Q] is nonzero only for P in atom(A) or Q in atom(A).
             * Using B_aux = R * w->dfb and pb_aux = R * pb_fit, split V^(x) = W + W^T with W nonzero only on
             * rows P in atom(A) (n_A ~ naux/natm), reducing O(nxu * nfit^2 * n^2) by ~natm (~24x on anthracene). */
            const double kx_fac = (ns == 1 ? 0.5 : 1.0) * hyb_ve;
            double *b_aux = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
            int64_t *ax_off = gdft_take_zeros(((size_t)(natm + 1)) * (sizeof(int64_t)));
            int64_t *ax_idx = gdft_take((size_t)(naux + 1) * sizeof(int64_t));
            int64_t max_ax = 1;
            if (!b_aux || !ax_off || !ax_idx) {
                status = -1;
            } else {
                if (gdft_df_is_pk(d->store)) {
                    if (!d->mf.low) {
                        const gdft_mark umk = gdft_arena_mark();
                        const int64_t pb = nfit < 64 ? nfit : 64;
                        double *blk = gdft_take((size_t)(pb * nn) * sizeof(double));
                        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
                            const int64_t pn = nfit - p0 < pb ? nfit - p0 : pb;
                            for (int64_t k = 0; k < pn; k++)
                                gdft_df_pk_unpack_one(d->store, p0 + k, blk + k * nn);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, pn, 1.0,
                                d->mf.rm12 + p0, nfit, blk, nn, p0 == 0 ? 0.0 : 1.0, b_aux, nn);
                        }
                        gdft_arena_free(umk);
                    } else {
                        for (int64_t p = 0; p < nfit; p++)
                            gdft_df_pk_unpack_one(d->store, p, b_aux + p * nn);
                        mp2_metfac_rx_sym(bl, &d->mf, n, b_aux, nthreads);
                    }
                } else if (!d->mf.low) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, d->store, nn, 0.0, b_aux, nn);
                } else {
                    memcpy(b_aux, d->store, (size_t)(nfit * nn) * sizeof(double));
                    mp2_metfac_rx_sym(bl, &d->mf, n, b_aux, nthreads);
                }
                for (int64_t p = 0; p < naux; p++)
                    ax_off[aux_atm[p] + 1]++;
                for (int A = 0; A < natm; A++) {
                    if (ax_off[A + 1] > max_ax)
                        max_ax = ax_off[A + 1];
                    ax_off[A + 1] += ax_off[A];
                }
                int64_t *ax_pos = gdft_take_zeros(((size_t)natm) * (sizeof(int64_t)));
                if (ax_pos) {
                    for (int64_t p = 0; p < naux; p++) {
                        const int A = (int)aux_atm[p];
                        ax_idx[ax_off[A] + ax_pos[A]++] = p;
                    }
                    
                } else
                    status = -1;
            }
            if (!status) {
                const int64_t q_blk = max_ax < 16 ? max_ax : 16;
                const gdft_mark tkm = gdft_arena_mark();
                int64_t ntasks = 0;
                for (int64_t x = 0; x < nxu; x++) {
                    const int A = ctx->rep_atm[x / 3];
                    const int64_t np_a = ax_off[A + 1] - ax_off[A];
                    if (np_a > 0)
                        ntasks += (np_a + q_blk - 1) / q_blk;
                }
                int64_t *tk_x = gdft_take((size_t)(ntasks + 1) * sizeof(int64_t));
                int64_t *tk_r0 = gdft_take((size_t)(ntasks + 1) * sizeof(int64_t));
                int64_t ti = 0;
                for (int64_t x = 0; x < nxu; x++) {
                    const int A = ctx->rep_atm[x / 3];
                    const int64_t np_a = ax_off[A + 1] - ax_off[A];
                    for (int64_t r0 = 0; r0 < np_a; r0 += q_blk) {
                        tk_x[ti] = x;
                        tk_r0[ti] = r0;
                        ti++;
                    }
                }
                const int par_hv = (nthreads > 1 && ntasks > 1);
#ifdef _OPENMP
                omp_lock_t *vk_locks = par_hv ? gdft_take((size_t)(nxu * ns) * sizeof(omp_lock_t)) : NULL;
                if (vk_locks)
                    for (int64_t lk = 0; lk < nxu * ns; lk++) omp_init_lock(&vk_locks[lk]);
#endif
                const int saved_hv = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads && par_hv)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (par_hv)
                {
                    const gdft_mark ham = gdft_arena_mark();
                    double *w_row = gdft_take((size_t)(q_blk * naux) * sizeof(double));
                    double *y_blk = gdft_take((size_t)(q_blk * nn) * sizeof(double));
                    double *t1 = gdft_take((size_t)nn * sizeof(double));
                    double *acc = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                    for (int64_t tk = 0; tk < ntasks; tk++) {
                        const int64_t x = tk_x[tk], r0 = tk_r0[tk];
                        const int A = ctx->rep_atm[x / 3];
                        const int64_t p0 = ax_off[A], np_a = ax_off[A + 1] - p0;
                        const int64_t rw = np_a - r0 < q_blk ? np_a - r0 : q_blk;
                        const int64_t *pids = ax_idx + p0 + r0;
                        const int64_t coord = ctx->u_map[x], kx = coord % 3;
                        const double *dk = v2_d + kx * naux * naux;
                        for (int64_t rr = 0; rr < rw; rr++) {
                            const int64_t P = pids[rr];
                            const double *dp = dk + P * naux;
                            double *wr = w_row + rr * naux;
                            for (int64_t Q = 0; Q < naux; Q++) {
                                const double vpq = -dp[Q] + (aux_atm[Q] == A ? -dk[Q * naux + P] : 0.0);
                                wr[Q] = (aux_atm[Q] == A ? 0.5 : 1.0) * vpq;
                            }
                        }
                        for (int ss = 0; ss < ns; ss++) {
                            if (!pb_aux[ss])
                                continue;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rw, nn, naux, 1.0, w_row, naux,
                                pb_aux[ss], nn, 0.0, y_blk, nn);
                            memset(acc, 0, (size_t)nn * sizeof(double));
                            for (int64_t rr = 0; rr < rw; rr++) {
                                const int64_t P = pids[rr];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, kx_fac, b_aux + P * nn, n,
                                    y_blk + rr * nn, n, 0.0, t1, n);
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        acc[a * n + b] += t1[a * n + b] + t1[b * n + a];
                            }
                            double *dst = vtot_exp_all + (x * ns + ss) * nn;
#ifdef _OPENMP
                            if (vk_locks) omp_set_lock(&vk_locks[x * ns + ss]);
#endif
                            for (int64_t e = 0; e < nn; e++)
                                dst[e] += acc[e];
#ifdef _OPENMP
                            if (vk_locks) omp_unset_lock(&vk_locks[x * ns + ss]);
#endif
                        }
                    }
                    gdft_arena_free(ham);
                }
                if (bl->set_threads && saved_hv > 0 && par_hv)
                    bl->set_threads(saved_hv);
#ifdef _OPENMP
                if (vk_locks)
                    for (int64_t lk = 0; lk < nxu * ns; lk++) omp_destroy_lock(&vk_locks[lk]);
#endif
                gdft_arena_free(tkm);
            }
            gdft_big_free(b_aux);
            
        }
        ep->ht_metx += gdft_trc_now() - ht_mx0;
        for (int ss = 0; ss < 2; ss++) {
            gdft_big_free(pb_fit[ss]);
            gdft_big_free(pb_aux[ss]);
        }
        
        
        if (!status && ft_save) {
            if (do_ri)
                ctx->first_t_ri = ft_save;
            if (do_jk)
                ctx->first_t_jk = ft_save;
            if (!do_ri && !do_jk)
                gdft_big_free(ft_save);
        } else if (ft_save) {
            gdft_big_free(ft_save);
        }
        
    ep->ft_save = ft_save;
    return status;
}

static void mp2_hess_pb_fit(const gdft_blas *bl, const gdft_dfit *d, const double *p_tot,
    int64_t n, int64_t nfit, int64_t naux, int nthreads, double *pb_fit, double *pb_aux) {
    const int64_t nn = n * n;
    const int is_pk = gdft_df_is_pk(d->store);
    const int sv_pb = mp2_blas_single(bl, nthreads > 1 && nfit > 1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            const double *bq = gdft_df_slice_ptr(d->store, q, n, bfull);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p_tot, n, bq, n, 0.0, pb_fit + q * nn, n);
        }
        gdft_arena_free(tm);
    }
    mp2_blas_restore(bl, sv_pb);
    if (!d->mf.low) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, pb_fit, nn, 0.0, pb_aux, nn);
    } else {
        memcpy(pb_aux, pb_fit, (size_t)(nfit * nn) * sizeof(double));
        gdft_metfac_rx(bl, &d->mf, nn, pb_aux, nthreads);
    }
}

static int mp2_hess_exp_3c_pass(mp2_exp_st *ep) {
    MP2_EXP_UNPACK(ep);
    int status = mp2_hess_exp_2c(ep);
    if (!status) {
    /* 3c 2nd derivatives + 3c 1st derivatives -> B^{Q,(x)}_{ia} (before metric correction). */

        const int64_t ibytes = (int64_t)(nthreads > 8 ? 512 : 64) << 20;
        const int64_t limit = ibytes / (9 * nn * (int64_t)sizeof(double));
        const int64_t blk_lim = limit > 0 ? limit : 1;
        int64_t *cut = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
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
        double *first = status ? NULL : gdft_take((size_t)(3 * nn * widest) * sizeof(double));
        double *same = status ? NULL : gdft_take((size_t)(9 * nn * widest) * sizeof(double));
        double *cross = status ? NULL : gdft_take((size_t)(9 * nn * widest) * sizeof(double));
        double *wts_b = status ? NULL : gdft_take((size_t)(nn * widest) * sizeof(double));
        double *keep = status ? NULL : gdft_take((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
        int64_t *range = status ? NULL : gdft_take((size_t)(3 * (naux + 1)) * sizeof(int64_t));
        double *part3 = status ? NULL : gdft_take_zeros(((size_t)(9 * natm * natm)) * (sizeof(double)));
        double *j_rhs_c = (status || !do_jk) ? NULL : gdft_take_zeros(((size_t)(nxu * naux)) * (sizeof(double)));
        const double hyb_ve = do_jk ? (double)ctx->job->func->hyb_x : 0.0;
        double *pb_aux[2] = { NULL, NULL };
        double *pb_fit[2] = { NULL, NULL };
        if (do_jk && !j_rhs_c)
            status = -1;
        if (!status && do_jk && hyb_ve != 0.0) {
            for (int ss = 0; ss < ns; ss++) {
                pb_fit[ss] = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
                pb_aux[ss] = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
                if (!pb_fit[ss] || !pb_aux[ss]) {
                    status = -1;
                    break;
                }
                mp2_hess_pb_fit(bl, d, ctx->p_tot[ss], n, nfit, naux, nthreads, pb_fit[ss], pb_aux[ss]);
            }
        }
        double *b_aux_exp[2] = { NULL, NULL };
        if (do_ri && !ctx->stream_ov) for (int s = 0; s < ns && !status; s++)
            if (o[s] > 0 && v[s] > 0) {
                b_aux_exp[s] = (naux == nfit) ? b_ov_exp[s] : gdft_big_alloc((size_t)(nxu * o[s] * naux * v[s]) * sizeof(double));
                if (!b_aux_exp[s])
                    status = -1;
                else
                    memset(b_aux_exp[s], 0, (size_t)(nxu * o[s] * naux * v[s]) * sizeof(double));
            }
        status |= !first || !same || !cross || !wts_b || !keep || !range || !part3;
        void *opt = NULL;
        if (!status) {
            const int64_t n2s = (int64_t)m->nbas * m->nbas;
            for (int64_t e = 0; e < n2s; e++)
                keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
            for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
                double qk = 1.0;
                if (d->mf.scl) {
                    qk = 0.0;
                    const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                    for (int64_t p = p0; p < p1; p++) {
                        const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                        if (vp > qk)
                            qk = vp;
                    }
                }
                keep[n2s + (sh - m->nbas)] = qk;
            }
            ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        }
        /* Precompute per-atom AO index tables for O(n_A/n) sparse atom-row slicing. */
        int64_t *atm_ao_off = status ? NULL : gdft_take_zeros(((size_t)(natm + 1)) * (sizeof(int64_t)));
        int64_t *atm_ao_idx = status ? NULL : gdft_take((size_t)(n + 1) * sizeof(int64_t));
        int64_t max_na = 1;
        if (atm_ao_off && atm_ao_idx) {
            for (int64_t mu = 0; mu < n; mu++)
                atm_ao_off[nuc->fn_atm[mu] + 1]++;
            for (int A = 0; A < natm; A++) {
                if (atm_ao_off[A + 1] > max_na)
                    max_na = atm_ao_off[A + 1];
                atm_ao_off[A + 1] += atm_ao_off[A];
            }
            int64_t *cur_pos = gdft_take_zeros(((size_t)natm) * (sizeof(int64_t)));
            if (cur_pos) {
                for (int64_t mu = 0; mu < n; mu++) {
                    const int A = (int)nuc->fn_atm[mu];
                    atm_ao_idx[atm_ao_off[A] + cur_pos[A]++] = mu;
                }
                
            } else
                status = -1;
        } else
            status = -1;
        const double tol3c = w->schwarz ? 1e-11 : 0.0;
        const double *qaux_keep = keep + (int64_t)m->nbas * m->nbas;
        ft_save = NULL;
        if (!status && !d->pack) {
            const size_t ft_bytes = (size_t)(3 * naux * nn) * sizeof(double);
            const size_t ft_lim = (nthreads > 8 ? (size_t)18u : (size_t)1u) << 30;
            const size_t ft_cap = (!do_ri && ctx->first_t_ri) ? ((nthreads > 8 ? (size_t)10u : (size_t)1u) << 30) : ft_lim;
            if (ft_bytes <= ft_cap)
                ft_save = gdft_big_alloc(ft_bytes);
        }
        double *baux_xo_parts[2] = { NULL, NULL }, *baux_xv_parts[2] = { NULL, NULL };
        double *baux_co[2] = { NULL, NULL }, *baux_cv[2] = { NULL, NULL };
        size_t baux_xo_str[2] = { 0, 0 }, baux_xv_str[2] = { 0, 0 };
        const int baux_nth = nthreads > 1 ? nthreads : 1;
        if (do_ri && !status) {
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0) continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const double *Cs = w->C_f + s * n * nmo;
                baux_xo_str[s] = ((size_t)(nxu * n * os) + 15u) & ~(size_t)15u;
                baux_xv_str[s] = ((size_t)(nxu * n * vs) + 15u) & ~(size_t)15u;
                baux_xo_parts[s] = gdft_big_alloc((size_t)baux_nth * baux_xo_str[s] * sizeof(double));
                baux_xv_parts[s] = gdft_big_alloc((size_t)baux_nth * baux_xv_str[s] * sizeof(double));
                baux_co[s] = gdft_take((size_t)(n * os) * sizeof(double));
                baux_cv[s] = gdft_take((size_t)(n * vs) * sizeof(double));
                if (!baux_xo_parts[s] || !baux_xv_parts[s] || !baux_co[s] || !baux_cv[s]) {
                    status = -1;
                    break;
                }
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++) baux_co[s][mu * os + i] = Cs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++) baux_cv[s][mu * vs + a] = Cs[mu * nmo + Os + a];
                }
#pragma omp parallel num_threads(baux_nth) if (baux_nth > 1)
                {
                    const int tid = gdft_tid();
                    memset(baux_xo_parts[s] + (size_t)tid * baux_xo_str[s], 0, baux_xo_str[s] * sizeof(double));
                    memset(baux_xv_parts[s] + (size_t)tid * baux_xv_str[s], 0, baux_xv_str[s] * sizeof(double));
                }
            }
        }
        for (int64_t b = 0; b < ncut && !status; b++) {
            const int64_t k0 = cut[b], k1 = cut[b + 1];
            const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
            const int64_t *own = aux_atm + b0;
            const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
            const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w2 = gdft_query_work(ci->eri3c_ipip, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w3 = gdft_query_work(ci->eri3c_ipvip, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            const double *qaux_blk = qaux_keep + (k0 - m->nbas);
            memset(first, 0, (size_t)(3 * nn * nb) * sizeof(double));
            gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep, qaux_blk, tol3c,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
            if (ft_save) {
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1)
                for (int k = 0; k < 3; k++) {
                    for (int64_t p = 0; p < nb; p++) {
                        const double *restrict src = first + k * nn * nb + p;
                        double *restrict dst = ft_save + (k * naux + b0 + p) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] = src[e * nb];
                    }
                }
            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nn >= 1024)
            for (int64_t e = 0; e < nn; e++) {
                double *restrict wb_e = wts_b + e * nb;
                for (int64_t p = 0; p < nb; p++)
                    wb_e[p] = wts[(b0 + p) * nn + e];
            }
            /* Gamma/wts-weighted Schwarz screening + pair_sym=1 mirroring for 9-comp 2nd derivatives. */
            const gdft_mark kwm = gdft_arena_mark();
            double *keep_w = gdft_take((size_t)((int64_t)m->nbas * m->nbas) * sizeof(double));
            const double *kuse = keep;
            if (keep_w && w->schwarz) {
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && m->nbas >= 16)
                for (int64_t si = 0; si < m->nbas; si++) {
                    for (int64_t sj = 0; sj < m->nbas; sj++) {
                        const int64_t i0 = d->offs[si], i1 = d->offs[si + 1], j0 = d->offs[sj], j1 = d->offs[sj + 1];
                        double mx = 0.0;
                        for (int64_t a = i0; a < i1; a++)
                            for (int64_t b_i = j0; b_i < j1; b_i++) {
                                const double *restrict row = wts_b + (a * n + b_i) * nb;
                                for (int64_t p = 0; p < nb; p++) {
                                    const double v = fabs(row[p]);
                                    if (v > mx)
                                        mx = v;
                                }
                            }
                        keep_w[si * m->nbas + sj] = keep[si * m->nbas + sj] * mx;
                    }
                }
                for (int64_t si = 0; si < m->nbas; si++)
                    for (int64_t sj = si + 1; sj < m->nbas; sj++) {
                        const double mx = fmax(keep_w[si * m->nbas + sj], keep_w[sj * m->nbas + si]);
                        keep_w[si * m->nbas + sj] = mx, keep_w[sj * m->nbas + si] = mx;
                    }
                kuse = keep_w;
            }
            memset(same, 0, (size_t)(9 * nn * nb) * sizeof(double));
            gdft_3c_deriv(ci->eri3c_ipip, 0, w2, same, d->offs, ao, aux, 9, n, nb, 0, kuse, qaux_blk, tol3c,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 1);
            memset(cross, 0, (size_t)(9 * nn * nb) * sizeof(double));
            gdft_3c_deriv(ci->eri3c_ipvip, 0, w3, cross, d->offs, ao, aux, 9, n, nb, 1, kuse, qaux_blk, tol3c,
                m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 2);
            gdft_3c_mirror(cross, 9, n, nb, 1, nthreads);
            gdft_arena_free(kwm);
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
            ep->hyb_ve = hyb_ve;
            ep->j_rhs_c = j_rhs_c;
            ep->atm_ao_off = atm_ao_off;
            ep->atm_ao_idx = atm_ao_idx;
            ep->max_na = max_na;
            ep->ft_save = ft_save;
            ep->baux_nth = baux_nth;
            for (int s = 0; s < 2; s++) {
                ep->pb_aux[s] = pb_aux[s]; ep->pb_fit[s] = pb_fit[s]; ep->b_aux_exp[s] = b_aux_exp[s];
                ep->baux_xo_parts[s] = baux_xo_parts[s]; ep->baux_xv_parts[s] = baux_xv_parts[s];
                ep->baux_co[s] = baux_co[s]; ep->baux_cv[s] = baux_cv[s];
                ep->baux_xo_str[s] = baux_xo_str[s]; ep->baux_xv_str[s] = baux_xv_str[s];
            }
            if (!status) status = mp2_hess_exp_3c_jk_blk(ep, b0, nb, own, first);
            if (!status) status = mp2_hess_exp_3c_mo_blk(ep, b0, nb, own, first);
        }
        if (!status) status = mp2_hess_exp_metric_bov(ep, opt, part3);
        status = mp2_hess_exp_metric_jk(ep) || status;
    }
    return status;
}

static int mp2_hess_exp_xc(mp2_exp_st *ep) {
    MP2_EXP_UNPACK(ep);
    int status = 0;
    if (!status) {
        if (!status && ctx->job->func->is_dft && ctx->grid) {
            double *dp = gdft_take((size_t)(ns * nn) * sizeof(double));
            double *h_x = gdft_take((size_t)(9 * natm * natm) * sizeof(double));
            double *fxc_p = gdft_take((size_t)(ns * nx * nn) * sizeof(double));
            double *v_0 = NULL;
            if (!dp || !h_x || !fxc_p)
                status = -1;
            for (int s = 0; s < ns && !status; s++)
                memcpy(dp + s * nn, ctx->p_tot[s], (size_t)nn * sizeof(double));
            if (!status)
                status = mp2_hess_xc_dir(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, dp, h_x, fxc_p);
            if (!status)
                status = !(v_0 = gdft_take((size_t)(ns * nx * nn) * sizeof(double)))
                    || mp2_hess_xc_pot(w, ctx->job, m, ctx->grid, nuc->fn_atm, ns, v_0);
            if (!status) {
                for (int64_t x = 0; x < nx; x++)
                    for (int64_t y = 0; y < nx; y++) {
                        const int64_t idx = (((x / 3) * natm + y / 3) * 3 + x % 3) * 3 + y % 3;
                        h_mp2[x * nx + y] += (double)h_x[idx];
                    }
                for (int64_t xu = 0; xu < nxu; xu++) {
                    const int64_t y = ctx->u_map[xu];
                    for (int s = 0; s < ns; s++) {
                        double *dst = vtot_exp_all + (xu * ns + s) * nn;
                        const double *src = fxc_p + (s * nx + y) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] += src[e];
                    }
                }
                ctx->vxc_exp_d = v_0;
                ctx->fxc_ptot_exp = fxc_p;
                v_0 = NULL;
                fxc_p = NULL;
            }
            
        }
        ctx->vtot_exp_all = vtot_exp_all;
    }

    return status;
}

#undef MP2_EXP_UNPACK

static int mp2_hess_explicit(mp2_hess_ctx *ctx) {
    GDFT_SPAN_FN("mp2h");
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
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    double *const *b_ov = ctx->b_ov, *const *gamma = ctx->gamma;
    double *const *p_tot = ctx->p_tot;
    const double *p_tot_sum = ctx->p_tot_sum, *w_mp2 = ctx->w_mp2;
    const double *wts = ctx->wts, *metric_f = ctx->metric_f;
    double *metric_d = ctx->metric_d;
    (void)b_ov;
    (void)gamma;
    (void)p_tot;
    (void)metric_d;
    const int dual_aux = (ctx->df_ri != ctx->df_jk);
    double *h_mp2 = gdft_take_zeros(((size_t)(nx * nx)) * (sizeof(double)));
    double *h_d = gdft_take_zeros(((size_t)(nx * nn)) * (sizeof(double)));
    double *v2_d_ri = gdft_take_zeros(((size_t)(3 * naux * naux)) * (sizeof(double)));
    int64_t *aux_atm_ri = gdft_take((size_t)naux * sizeof(int64_t));
    double *v2_d_jk = dual_aux ? gdft_take_zeros(((size_t)(3 * ctx->naux_jk * ctx->naux_jk)) * (sizeof(double))) : v2_d_ri;
    int64_t *aux_atm_jk = dual_aux ? gdft_take((size_t)ctx->naux_jk * sizeof(int64_t)) : aux_atm_ri;
    double *vtot_exp_all = gdft_take_zeros(((size_t)(nxu * ns * nn)) * (sizeof(double)));
    double *b_ov_exp[2] = { NULL, NULL };
    int status = !h_mp2 || !h_d || !v2_d_ri || !aux_atm_ri || !v2_d_jk || !aux_atm_jk || !vtot_exp_all;
    if (!status) {
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            const int64_t a = d->bas[sh * BAS_SLOTS + ATOM_OF];
            for (int64_t p = d->offs[sh] - n; p < d->offs[sh + 1] - n; p++)
                aux_atm_ri[p] = a;
        }
        if (dual_aux) {
            const gdft_dfit *dj = ctx->df_jk;
            for (int64_t sh = m->nbas; sh < dj->nsh; sh++) {
                const int64_t a = dj->bas[sh * BAS_SLOTS + ATOM_OF];
                for (int64_t p = dj->offs[sh] - n; p < dj->offs[sh + 1] - n; p++)
                    aux_atm_jk[p] = a;
            }
        }
    }
    if (!ctx->stream_ov) {
        for (int s = 0; s < ns && !status; s++)
            if (o[s] > 0 && v[s] > 0) {
                b_ov_exp[s] = gdft_big_alloc((size_t)(nxu * o[s] * nfit * v[s]) * sizeof(double));
                if (!b_ov_exp[s])
                    status = -1;
                else
                    memset(b_ov_exp[s], 0, (size_t)(nxu * o[s] * nfit * v[s]) * sizeof(double));
            }
    }
    const double ht_t0 = gdft_trc_now();
    mp2_exp_st ep = {
        .ctx = ctx, .dual_aux = dual_aux, .d = d, .nfit = nfit, .naux = naux,
        .wts = wts, .metric_f = metric_f, .h_mp2 = h_mp2, .h_d = h_d,
        .vtot_exp_all = vtot_exp_all,
        .b_ov_exp = { b_ov_exp[0], b_ov_exp[1] },
    };
    if (!status) status = mp2_hess_exp_1e(&ep);
    double *g_aux[2] = { NULL, NULL }, *x_occ_exp[2] = { NULL, NULL }, *x_vrt_exp[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++)
        if (o[s] > 0 && v[s] > 0) {
            const int64_t os = o[s], vs = v[s];
            g_aux[s] = gdft_big_alloc((size_t)(naux * os * vs) * sizeof(double));
            x_occ_exp[s] = gdft_take_zeros(((size_t)(nxu * n * os)) * (sizeof(double)));
            x_vrt_exp[s] = gdft_take_zeros(((size_t)(nxu * n * vs)) * (sizeof(double)));
            if (!g_aux[s] || !x_occ_exp[s] || !x_vrt_exp[s])
                status = -1;
            else {
                /* g_aux[s] (naux, os*vs) = R * gamma_reordered (nfit, os*vs) */
                double *gf = gdft_big_alloc((size_t)(nfit * os * vs) * sizeof(double));
                if (!gf)
                    status = -1;
                else {
                    for (int64_t p = 0; p < nfit; p++)
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gf + (p * os + i) * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                    if (!d->mf.low)
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, os * vs, nfit, 1.0, d->mf.rm12, nfit, gf,
                            os * vs, 0.0, g_aux[s], os * vs);
                    else {
                        memcpy(g_aux[s], gf, (size_t)(naux * os * vs) * sizeof(double));
                        gdft_metfac_rx(bl, &d->mf, os * vs, g_aux[s], nthreads);
                    }
                    gdft_big_free(gf);
                }
            }
        }
    ep.ht_1e = gdft_trc_now() - ht_t0;
    for (int s = 0; s < 2; s++) {
        ep.g_aux[s] = g_aux[s]; ep.x_occ_exp[s] = x_occ_exp[s]; ep.x_vrt_exp[s] = x_vrt_exp[s];
    }
    for (int pass = 0; pass < (dual_aux ? 2 : 1) && !status; pass++) {
        ep.do_ri = (!dual_aux || pass == 0);
        ep.do_jk = (!dual_aux || pass == 1);
        ep.d = ep.do_ri ? ctx->df_ri : ctx->df_jk;
        ep.nfit = ep.d->nfit;
        ep.naux = ep.d->mf.naux;
        ep.wts = ep.do_ri ? ctx->wts : ctx->wts_jk;
        ep.metric_f = ep.do_ri ? ctx->metric_f : ctx->metric_f_jk;
        ep.v2_d = ep.do_ri ? v2_d_ri : v2_d_jk;
        ep.aux_atm = ep.do_ri ? aux_atm_ri : aux_atm_jk;
        status = mp2_hess_exp_3c_pass(&ep);
    }
    if (!status) status = mp2_hess_exp_xc(&ep);
    if (!status) {
        ctx->h_mp2 = h_mp2, ctx->h_d = h_d, ctx->v2_d = v2_d_ri, ctx->aux_atm = aux_atm_ri;
        ctx->v2_d_jk = v2_d_jk, ctx->aux_atm_jk = aux_atm_jk, ctx->vtot_exp_all = vtot_exp_all;
        for (int s = 0; s < 2; s++) {
            gdft_big_free(g_aux[s]);
            ctx->g_aux[s] = NULL;
            ctx->b_ov_exp[s] = b_ov_exp[s], ctx->x_occ_exp[s] = x_occ_exp[s], ctx->x_vrt_exp[s] = x_vrt_exp[s];
        }
        if (ctx->wts_fit_jk && ctx->wts_fit_jk != ctx->wts_fit) {
            if (ctx->wts_jk && ctx->wts_jk != ctx->wts_fit_jk)
                gdft_big_free(ctx->wts_jk);
            gdft_big_free(ctx->wts_fit_jk);
        }
        ctx->wts_fit_jk = ctx->wts_jk = NULL;
        if (ctx->wts && ctx->wts != ctx->wts_fit)
            gdft_big_free(ctx->wts);
        gdft_big_free(ctx->wts_fit);
        ctx->wts = ctx->wts_fit = NULL;
        {
            GDFT_SPAN(sp_he1, "mp2h", "mp2h_exp_t1");
            GDFT_SPAN_ARG(sp_he1, "t_1e", ep.ht_1e);
            GDFT_SPAN_ARG(sp_he1, "t_vtot", ep.ht_vtot);
            GDFT_SPAN_ARG(sp_he1, "t_baux", ep.ht_baux);
        }
        {
            GDFT_SPAN(sp_he2, "mp2h", "mp2h_exp_t2");
            GDFT_SPAN_ARG(sp_he2, "t_metc", ep.ht_metc);
            GDFT_SPAN_ARG(sp_he2, "t_rx", ep.ht_rx);
            GDFT_SPAN_ARG(sp_he2, "t_metx", ep.ht_metx);
        }
        return 0;
    }

    for (int s = 0; s < 2; s++)
        gdft_big_free(g_aux[s]), gdft_big_free(b_ov_exp[s]);
    return -1;
}

/* Build explicit B^{Q,(x)}_{ia} for a bounded perturbation batch x in [x0, x0 + xw). */
static int mp2_build_bov_exp_batch(const mp2_hess_ctx *ctx, int64_t x0, int64_t xw, double *const *b_ov_b) {
    GDFT_SPAN_FN("mp2h");
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->df_ri;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t core = ctx->core;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v;
    const int64_t *aux_atm = ctx->aux_atm;
    const double *v2_d = ctx->v2_d;
    double *const *b_ov = ctx->b_ov;
    if (xw <= 0)
        return 0;

    const gdft_mark fn_mark = gdft_arena_mark();
    double *b_aux_b[2] = { NULL, NULL };
    int status = 0;
    for (int s = 0; s < ns && !status; s++)
        if (o[s] > 0 && v[s] > 0 && b_ov_b[s]) {
            b_aux_b[s] = (naux == nfit) ? b_ov_b[s] : gdft_big_alloc((size_t)(xw * o[s] * naux * v[s]) * sizeof(double));
            if (!b_aux_b[s])
                status = -1;
            else
                memset(b_aux_b[s], 0, (size_t)(xw * o[s] * naux * v[s]) * sizeof(double));
        }

    const int64_t ibytes = (int64_t)(nthreads > 8 ? 512 : 64) << 20;
    const int64_t limit = ibytes / (3 * nn * (int64_t)sizeof(double));
    const int64_t blk_lim = limit > 0 ? limit : 1;
    int64_t *cut = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
    if (!cut)
        status = -1;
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
    double *first = !status ? gdft_take((size_t)(3 * nn * widest) * sizeof(double)) : NULL;
    double *keep = !status ? gdft_take((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double)) : NULL;
    int64_t *atm_ao_off = !status ? gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t)) : NULL;
    int64_t *atm_ao_idx = !status ? gdft_take((size_t)(n + 1) * sizeof(int64_t)) : NULL;
    int64_t max_na = 1;
    if (!first || !keep || !atm_ao_off || !atm_ao_idx)
        status = -1;
    void *opt = NULL;
    if (!status) {
        const int64_t n2s = (int64_t)m->nbas * m->nbas;
        for (int64_t e = 0; e < n2s; e++)
            keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            double qk = 1.0;
            if (d->mf.scl) {
                qk = 0.0;
                const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                for (int64_t p = p0; p < p1; p++) {
                    const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                    if (vp > qk)
                        qk = vp;
                }
            }
            keep[n2s + sh - m->nbas] = qk;
        }
        for (int64_t mu = 0; mu < n; mu++)
            atm_ao_off[nuc->fn_atm[mu] + 1]++;
        for (int a = 0; a < natm; a++) {
            if (atm_ao_off[a + 1] > max_na)
                max_na = atm_ao_off[a + 1];
            atm_ao_off[a + 1] += atm_ao_off[a];
        }
        int64_t *acur = gdft_take((size_t)natm * sizeof(int64_t));
        memcpy(acur, atm_ao_off, (size_t)natm * sizeof(int64_t));
        for (int64_t mu = 0; mu < n; mu++)
            atm_ao_idx[acur[nuc->fn_atm[mu]]++] = mu;

        const double tol3c = w->schwarz ? 1e-11 : 0.0;
        const double *qaux_keep = keep + n2s;
        const double *ft_ri = ctx->first_t_ri;
        if (!ft_ri)
            ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        for (int64_t b = 0; b < (ft_ri ? 1 : ncut); b++) {
            const int64_t k0 = ft_ri ? m->nbas : cut[b], k1 = ft_ri ? d->nsh : cut[b + 1];
            const int64_t b0 = ft_ri ? 0 : (d->offs[k0] - n);
            const int64_t nb = ft_ri ? naux : (d->offs[k1] - d->offs[k0]);
            const int64_t *own = aux_atm + b0;
            if (!ft_ri) {
                const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                memset(first, 0, (size_t)(3 * nn * nb) * sizeof(double));
                gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep,
                    qaux_keep + (k0 - m->nbas), tol3c, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
            }
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0 || !b_aux_b[s])
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const double *Cs = w->C_f + s * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                double *co = gdft_take((size_t)(n * os) * sizeof(double));
                double *cv = gdft_take((size_t)(n * vs) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        co[mu * os + i] = Cs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                }
                const int sv = mp2_blas_single(bl, nthreads > 1 && nb > 1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
                {
                    const gdft_mark tam = gdft_arena_mark();
                    double *mat = gdft_take((size_t)nn * sizeof(double));
                    double *tmp = gdft_take((size_t)(os * n) * sizeof(double));
                    double *mov = gdft_take((size_t)(os * vs) * sizeof(double));
                    double *ha = gdft_take((size_t)(max_na * n) * sizeof(double));
                    double *co_a = gdft_take((size_t)(max_na * os) * sizeof(double));
                    double *cv_a = gdft_take((size_t)(max_na * vs) * sizeof(double));
                    double *h_co = gdft_take((size_t)(max_na * os) * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t gp = b0 + p, A_p = own[p];
                        for (int64_t xl = 0; xl < xw; xl++) {
                            const int64_t x = x0 + xl;
                            const int64_t u = x / 3, k = x % 3;
                            const int A = ctx->rep_atm[u];
                            const double *h0k = first + k * nn * nb;
                            const int64_t a0 = atm_ao_off[A], na = atm_ao_off[A + 1] - a0;
                            if (A != A_p) {
                                if (na <= 0)
                                    continue;
                                const int64_t *rows = atm_ao_idx + a0;
                                for (int64_t r = 0; r < na; r++) {
                                    const int64_t mu = rows[r];
                                    double *har = ha + r * n;
                                    if (ft_ri)
                                        memcpy(har, ft_ri + (k * naux + gp) * nn + mu * n, (size_t)n * sizeof(double));
                                    else
                                        for (int64_t nu = 0; nu < n; nu++)
                                            har[nu] = h0k[(mu * n + nu) * nb + p];
                                    memcpy(co_a + r * os, co + mu * os, (size_t)os * sizeof(double));
                                    memcpy(cv_a + r * vs, cv + mu * vs, (size_t)vs * sizeof(double));
                                }
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, na, -1.0, co_a, os, ha, n, 0.0, tmp, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, tmp, n, cv, vs, 0.0, mov, vs);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, os, n, 1.0, ha, n, co, os, 0.0, h_co, os);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, vs, na, -1.0, h_co, os, cv_a, vs, 1.0, mov, vs);
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(b_aux_b[s] + ((xl * os + i) * naux + gp) * vs, mov + i * vs,
                                        (size_t)vs * sizeof(double));
                            } else {
                                const double *restrict hkp_c = ft_ri ? (ft_ri + (k * naux + gp) * nn) : NULL;
                                for (int64_t mu = 0; mu < n; mu++) {
                                    const int am_f = nuc->fn_atm[mu] == A;
                                    for (int64_t nu = 0; nu < n; nu++) {
                                        const double val = hkp_c ? hkp_c[mu * n + nu] : h0k[(mu * n + nu) * nb + p];
                                        const double val_t = hkp_c ? hkp_c[nu * n + mu] : h0k[(nu * n + mu) * nb + p];
                                        double acc = val + val_t;
                                        if (am_f)
                                            acc -= val;
                                        if (nuc->fn_atm[nu] == A)
                                            acc -= val_t;
                                        mat[mu * n + nu] = acc;
                                    }
                                }
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0, co, os, mat, n, 0.0, tmp, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, tmp, n, cv, vs, 0.0, mov, vs);
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(b_aux_b[s] + ((xl * os + i) * naux + gp) * vs, mov + i * vs,
                                        (size_t)vs * sizeof(double));
                            }
                        }
                    }
                    gdft_arena_free(tam);
                }
                mp2_blas_restore(bl, sv);
                gdft_arena_free(am);
            }
        }
        if (opt)
            ci->opt_del(&opt);
        const int sv_he = mp2_blas_single(bl, nthreads > 1 && xw > 1);
        double *m_x_fit_b = gdft_take((size_t)(xw * nfit * naux + 1) * sizeof(double));
        if (!m_x_fit_b)
            status = -1;
        else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && xw > 1)
            for (int64_t xl = 0; xl < xw; xl++) {
                const int64_t x = x0 + xl;
                const gdft_mark xam = gdft_arena_mark();
                double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                mp2_v2d_fill(v2_d, aux_atm, naux, ctx->u_map[x], vx);
                double *m_x_fit = m_x_fit_b + xl * nfit * naux;
                if (!d->mf.low) {
                    double *tmp_m = gdft_take((size_t)(naux * nfit + 1) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0, d->mf.rm12, nfit, vx, naux, 0.0,
                        tmp_m, naux);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5, tmp_m, naux, d->mf.rm12, nfit,
                        0.0, m_x_fit, nfit);
                } else {
                    double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                    const int64_t A_g = ctx->u_map[x] / 3;
                    int64_t gp0 = naux, gp1 = 0;
                    int gctg = 1;
                    for (int64_t p = 0; p < naux; p++) {
                        if (aux_atm[p] == A_g) {
                            if (p < gp0) gp0 = p;
                            if (p + 1 > gp1) gp1 = p + 1;
                        }
                    }
                    for (int64_t p = gp0; p < gp1; p++)
                        if (aux_atm[p] != A_g) gctg = 0;
                    if (gctg && gp1 > gp0)
                        mp2_chol_gauge_atm(bl, &d->mf, vx, gp0, gp1, dmx, m_x_fit);
                    else
                        mp2_chol_gauge(bl, &d->mf, vx, dmx, m_x_fit);
                }
                gdft_arena_free(xam);
            }
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0 || !b_aux_b[s] || !b_ov_b[s])
                    continue;
                const int64_t os = o[s], vs = v[s];
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && xw * os > 1)
                for (int64_t xl = 0; xl < xw; xl++) {
                    for (int64_t i = 0; i < os; i++) {
                        const double *m_x_fit = m_x_fit_b + xl * nfit * naux;
                        const double *src = b_aux_b[s] + (xl * os + i) * naux * vs;
                        double *dst = b_ov_b[s] + (xl * os + i) * nfit * vs;
                        if (!d->mf.low) {
                            const gdft_mark sam = gdft_arena_mark();
                            double *src_c = (src == dst) ? gdft_take((size_t)(naux * vs) * sizeof(double)) : NULL;
                            if (src_c)
                                memcpy(src_c, src, (size_t)(naux * vs) * sizeof(double));
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, vs, naux, 1.0, d->mf.rm12, nfit,
                                src_c ? src_c : src, vs, 0.0, dst, vs);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0, m_x_fit, nfit,
                                b_ov[s] + i * nfit * vs, vs, 1.0, dst, vs);
                            gdft_arena_free(sam);
                        } else {
                            const gdft_mark sam = gdft_arena_mark();
                            double *ddst = gdft_take((size_t)(naux * vs) * sizeof(double));
                            for (int64_t p = 0; p < naux; p++)
                                for (int64_t a = 0; a < vs; a++)
                                    ddst[p * vs + a] = d->mf.scl[p] * (double)src[p * vs + a];
                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, vs, 1.0, d->mf.low,
                                naux, ddst, vs);
                            for (int64_t e = 0; e < nfit * vs; e++)
                                dst[e] = (double)ddst[e];
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, vs, nfit, 1.0, m_x_fit, nfit,
                                b_ov[s] + i * nfit * vs, vs, 1.0, dst, vs);
                            gdft_arena_free(sam);
                        }
                    }
                }
            }
        }
        mp2_blas_restore(bl, sv_he);
    }
    for (int s = 0; s < 2; s++)
        if (b_aux_b[s] && b_aux_b[s] != b_ov_b[s])
            gdft_big_free(b_aux_b[s]);
    gdft_arena_free(fn_mark);
    return status;
}

typedef struct {
    mp2_hess_ctx *ctx;
    int64_t o_max, v_max, oa_max;
    double *rhs_z, *z_d, *p_tot_x_sum, *p_tot_x_s, *w_mp2_x;
    double *m_fit_x_all, *c_mp2_x_all, *c_scf_x_all, *d_scf_x_all;
    double *p_unrel_x_all, *cx_all, *p_oo_full_x_all, *p_vv_x_all;
    double *y_pi_x_all, *y_pa_x_all, *poox_all, *vunrx_all, *lx_all;
    double *gamma_x_all[2], *xo_gx_pre[2], *xv_gx_pre[2];
    double hr_t0, hr_t1;
} mp2_resp_st;

#define MP2_RESP_UNPACK(rs) \
    mp2_hess_ctx *ctx = (rs)->ctx; \
    const gdft_wfn *w = ctx->w; \
    const gdft_job *job = ctx->job; \
    const gdft_mol *m = ctx->m; \
    const gdft_grid *grid = ctx->grid; \
    const gdft_cphf_nuc *nuc = ctx->nuc; \
    const gdft_blas *bl = ctx->bl; \
    const int nthreads = ctx->nthreads, ns = ctx->ns; \
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit; \
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim; \
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off; \
    const int64_t o_max = (rs)->o_max, v_max = (rs)->v_max, oa_max = (rs)->oa_max; \
    double *const *b_ov = ctx->b_ov, *const *gamma = ctx->gamma, *const *b_ov_exp = ctx->b_ov_exp; \
    double *const *p_oo = ctx->p_oo, *const *p_vv = ctx->p_vv, *const *p_tot = ctx->p_tot; \
    double *const *v_tot = ctx->v_tot, *const *p_oo_full = ctx->p_oo_full, *const *p_unrel = ctx->p_unrel; \
    double *const *v_unrel = ctx->v_unrel, *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa; \
    (void)v_tot; (void)p_oo_full; (void)p_unrel; (void)v_unrel; (void)y_pi; (void)y_pa; \
    const double *z_sol = ctx->z_sol, *xc_map = ctx->xc_map; \
    const double *h_d = ctx->h_d, *vtot_exp_all = ctx->vtot_exp_all; \
    const double *vxc_exp_d = ctx->vxc_exp_d, *fxc_ptot_exp = ctx->fxc_ptot_exp; \
    double *const *x_occ_exp = ctx->x_occ_exp, *const *x_vrt_exp = ctx->x_vrt_exp; \
    double *rhs_z = (rs)->rhs_z, *z_d = (rs)->z_d; \
    double *p_tot_x_sum = (rs)->p_tot_x_sum, *p_tot_x_s = (rs)->p_tot_x_s, *w_mp2_x = (rs)->w_mp2_x; \
    double *m_fit_x_all = (rs)->m_fit_x_all, *c_mp2_x_all = (rs)->c_mp2_x_all; \
    double *c_scf_x_all = (rs)->c_scf_x_all, *d_scf_x_all = (rs)->d_scf_x_all; \
    double *p_unrel_x_all = (rs)->p_unrel_x_all, *cx_all = (rs)->cx_all; \
    double *p_oo_full_x_all = (rs)->p_oo_full_x_all, *p_vv_x_all = (rs)->p_vv_x_all; \
    double *y_pi_x_all = (rs)->y_pi_x_all, *y_pa_x_all = (rs)->y_pa_x_all; \
    double *poox_all = (rs)->poox_all, *vunrx_all = (rs)->vunrx_all, *lx_all = (rs)->lx_all; \
    double **gamma_x_all = (rs)->gamma_x_all, **xo_gx_pre = (rs)->xo_gx_pre, **xv_gx_pre = (rs)->xv_gx_pre; \
    (void)w; (void)job; (void)m; (void)grid; (void)nuc; (void)bl; (void)nthreads; (void)ns; \
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)nx; (void)nxu; (void)core; (void)dim; \
    (void)O; (void)o; (void)v; (void)off; (void)o_max; (void)v_max; (void)oa_max; \
    (void)b_ov; (void)gamma; (void)b_ov_exp; (void)p_oo; (void)p_vv; (void)p_tot; \
    (void)z_sol; (void)xc_map; (void)h_d; (void)vtot_exp_all; (void)vxc_exp_d; (void)fxc_ptot_exp; \
    (void)x_occ_exp; (void)x_vrt_exp; (void)rhs_z; (void)z_d; (void)p_tot_x_sum; (void)p_tot_x_s; \
    (void)w_mp2_x; (void)m_fit_x_all; (void)c_mp2_x_all; (void)c_scf_x_all; (void)d_scf_x_all; \
    (void)p_unrel_x_all; (void)cx_all; (void)p_oo_full_x_all; (void)p_vv_x_all; \
    (void)y_pi_x_all; (void)y_pa_x_all; (void)poox_all; (void)vunrx_all; (void)lx_all; \
    (void)gamma_x_all; (void)xo_gx_pre; (void)xv_gx_pre

static int mp2_hess_resp_mobov(mp2_resp_st *rs) {
    MP2_RESP_UNPACK(rs);
    int status = 0;
    /* Add MO-response contribution into b_ov_exp[s] in-place when not streaming. */
    if (!ctx->stream_ov) for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const double *Cs = w->C_f + s * n * nmo;
        const gdft_mark am5 = gdft_arena_mark();
        double *co_0 = gdft_take((size_t)(n * os) * sizeof(double)), *cv_0 = gdft_take((size_t)(n * vs) * sizeof(double));
        double *cxo_all = gdft_take((size_t)(nxu * n * os) * sizeof(double));
        double *cxv_all = gdft_take((size_t)(nxu * n * vs) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < os; i++)
                co_0[mu * os + i] = Cs[mu * nmo + core + i];
            for (int64_t a = 0; a < vs; a++)
                cv_0[mu * vs + a] = Cs[mu * nmo + Os + a];
        }
        for (int64_t x = 0; x < nxu; x++) {
            const double *Cxs = cx_all + (x * ns + s) * n * nmo;
            double *cxo = cxo_all + x * n * os, *cxv = cxv_all + x * n * vs;
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
            }
        }
        const int saved = mp2_blas_single(bl, nthreads > 1 && nfit > 1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nfit > 1)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *bfull = gdft_df_is_pk(ctx->df_ri->store) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
            double *bp_cv = gdft_take((size_t)(n * vs) * sizeof(double));
            double *co_bp = gdft_take((size_t)(os * n) * sizeof(double));
            double *bv = gdft_take((size_t)(os * vs) * sizeof(double));
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nfit; p++) {
                const double *bp = gdft_df_slice_ptr(ctx->df_ri->store, p, n, bfull);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, n, 1.0, bp, n, cv_0, vs, 0.0, bp_cv, vs);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0, co_0, os, bp, n, 0.0, co_bp, n);
                for (int64_t x = 0; x < nxu; x++) {
                    const double *cxo = cxo_all + x * n * os;
                    const double *cxv = cxv_all + x * n * vs;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, vs, n, 1.0, cxo, os, bp_cv, vs, 0.0, bv, vs);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, co_bp, n, cxv, vs, 1.0, bv, vs);
                    double *dst = b_ov_exp[s] + x * os * nfit * vs + p * vs;
                    for (int64_t i = 0; i < os; i++) {
                        double *restrict d_row = dst + i * nfit * vs;
                        const double *restrict b_row = bv + i * vs;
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

    rs->hr_t1 = gdft_trc_now();
    { GDFT_SPAN(sp_hr1, "mp2h", "mp2h_resp_mobov"); GDFT_SPAN_ARG(sp_hr1, "sec", rs->hr_t1 - rs->hr_t0); }
    gdft_trc_flush();
    /* Batched MP2 1-PDM & 3-index 2-PDM response. */
    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t Os = O[s], vs = v[s];
        const double *es = w->eps + s * n;
        const double *Cs = w->C_f + s * n * nmo;
        int has_deg = 0;
        for (int64_t p = 0; p < nmo; p++)
            for (int64_t q = p + 1; q < nmo; q++)
                if ((p < Os) == (q < Os) && fabs(es[p] - es[q]) < GDFT_ROT_GAP)
                    has_deg = 1;
        if (!has_deg)
            continue;
        double *aoo = gdft_take_zeros(((size_t)(nxu * Os * Os + 1)) * (sizeof(double)));
        double *avv = gdft_take_zeros(((size_t)(nxu * vs * vs + 1)) * (sizeof(double)));
        double *tmp_m = gdft_take((size_t)(nmo * n) * sizeof(double));
        double *fmo = gdft_take((size_t)(nmo * nmo) * sizeof(double)), *smo = gdft_take((size_t)(nmo * nmo) * sizeof(double));
        ctx->a_oo[s] = aoo, ctx->a_vv[s] = avv;
        if (!aoo || !avv || !tmp_m || !fmo || !smo)
            status = -1;
        for (int64_t x = 0; x < nxu && !status; x++) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, nuc->fock_d + (s * nx + ctx->u_map[x]) * nn, n,
                0.0, tmp_m, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_m, n, Cs, nmo, 0.0, fmo, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, nuc->ovlp_d + ctx->u_map[x] * nn, n, 0.0, tmp_m, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_m, n, Cs, nmo, 0.0, smo, nmo);
            for (int64_t p = 0; p < nmo; p++)
                for (int64_t q = 0; q < nmo; q++) {
                    if (p == q || (p < Os) != (q < Os) || !(fabs(es[p] - es[q]) < GDFT_ROT_GAP))
                        continue;
                    const double val = 0.5 * (fmo[p * nmo + q] + fmo[q * nmo + p])
                        - 0.5 * (double)(es[p] + es[q]) * 0.5 * (smo[p * nmo + q] + smo[q * nmo + p]);
                    if (p < Os)
                        aoo[(x * Os + p) * Os + q] = val;
                    else
                        avv[(x * vs + p - Os) * vs + q - Os] = val;
                }
        }
        
    }

    return status;
}

static void mp2_hess_pdm_bko(const gdft_blas *bl, const double *store, const double *co,
    int64_t n, int64_t os, int64_t nfit, int nthreads, double *bko) {
    const int64_t nn = n * n;
    const int is_pk = gdft_df_is_pk(store);
    const int sv_bko = mp2_blas_single(bl, nthreads > 1 && nfit > 1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = gdft_df_slice_ptr(store, p, n, bfull);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n, co, os, 0.0, bko + p * n * os, os);
        }
        gdft_arena_free(tm);
    }
    mp2_blas_restore(bl, sv_bko);
}

static void mp2_hess_pdm_bov_blk(const gdft_blas *bl, const double *store, const double *co, const double *cv,
    const double *cxo_b, const double *cxv_b, int64_t n, int64_t os, int64_t vs, int64_t nfit, int64_t xw,
    int nthreads, double *b_ov_b) {
    const int64_t nn = n * n;
    const int is_pk = gdft_df_is_pk(store);
    const int sv_bov = mp2_blas_single(bl, nthreads > 1 && nfit > 1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        double *bp_cv = gdft_take((size_t)(n * vs) * sizeof(double));
        double *co_bp = gdft_take((size_t)(os * n) * sizeof(double));
        double *bv = gdft_take((size_t)(os * vs) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = gdft_df_slice_ptr(store, p, n, bfull);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, n, 1.0, bp, n, cv, vs, 0.0, bp_cv, vs);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, n, n, 1.0, co, os, bp, n, 0.0, co_bp, n);
            for (int64_t xl = 0; xl < xw; xl++) {
                const double *cxo = cxo_b + xl * n * os, *cxv = cxv_b + xl * n * vs;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, os, vs, n, 1.0, cxo, os, bp_cv, vs, 0.0, bv, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, os, vs, n, 1.0, co_bp, n, cxv, vs, 1.0, bv, vs);
                double *dst = b_ov_b + xl * os * nfit * vs + p * vs;
                for (int64_t i = 0; i < os; i++) {
                    double *restrict d_row = dst + i * nfit * vs;
                    const double *restrict b_row = bv + i * vs;
#pragma omp simd
                    for (int64_t a = 0; a < vs; a++)
                        d_row[a] += b_row[a];
                }
            }
        }
        gdft_arena_free(tm);
    }
    mp2_blas_restore(bl, sv_bov);
}

static void mp2_hess_pdm_gx_blk(const gdft_blas *bl, const double *store, const double *bko_s, const double *cv,
    const double *gx_b, int64_t n, int64_t os, int64_t vs, int64_t nfit, int64_t x0, int64_t xw, int64_t pt_cnt,
    int nthreads, double *xo_t, double *xv_t, double *xo_gx_pre, double *xv_gx_pre) {
    const int64_t nn = n * n;
    const int is_pk = gdft_df_is_pk(store);
    const int sv_pt = mp2_blas_single(bl, nthreads > 1 && xw * pt_cnt > 1);
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static)
    for (int64_t xl = 0; xl < xw; xl++) {
        for (int64_t pt = 0; pt < pt_cnt; pt++) {
            const int64_t p0 = (nfit * pt) / pt_cnt, p1 = (nfit * (pt + 1)) / pt_cnt;
            if (p1 <= p0)
                continue;
            const gdft_mark tm = gdft_arena_mark();
            double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
            double *gvx = gdft_take((size_t)(os * vs) * sizeof(double));
            double *gn = gdft_take((size_t)(os * n) * sizeof(double));
            const double *gx_s = gx_b + xl * os * nfit * vs;
            double *xo_x = xo_t ? (xo_t + (pt * xw + xl) * n * os) : (xo_gx_pre + (x0 + xl) * n * os);
            double *xv_x = xv_t ? (xv_t + (pt * xw + xl) * n * vs) : (xv_gx_pre + (x0 + xl) * n * vs);
            for (int64_t p = p0; p < p1; p++) {
                const double *bp = gdft_df_slice_ptr(store, p, n, bfull);
                const double *bko = bko_s + p * n * os;
                for (int64_t i = 0; i < os; i++)
                    memcpy(gvx + i * vs, gx_s + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gvx, vs, cv, vs, 0.0, gn, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gn, n, 1.0, xo_x, os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bko, os, gvx, vs, 1.0, xv_x, vs);
            }
            gdft_arena_free(tm);
        }
    }
    mp2_blas_restore(bl, sv_pt);
}

static int mp2_hess_resp_pdm_stream(mp2_resp_st *rs) {
    MP2_RESP_UNPACK(rs);
    int status = 0;
    if (!status && ctx->stream_ov) {
        const int64_t ov_blk = ctx->ov_blk > 0 ? ctx->ov_blk : 1;
        double *co_s[2] = { NULL, NULL }, *cv_s[2] = { NULL, NULL }, *bko_s[2] = { NULL, NULL };
        for (int s = 0; s < ns && !status; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const double *Cs = w->C_f + s * n * nmo;
            co_s[s] = gdft_take((size_t)(n * os) * sizeof(double));
            cv_s[s] = gdft_take((size_t)(n * vs) * sizeof(double));
            bko_s[s] = gdft_big_alloc((size_t)(nfit * n * os) * sizeof(double));
            if (!co_s[s] || !cv_s[s] || !bko_s[s]) {
                status = -1;
                break;
            }
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co_s[s][mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv_s[s][mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            mp2_hess_pdm_bko(bl, ctx->df_ri->store, co_s[s], n, os, nfit, nthreads, bko_s[s]);
        }
        double *tt_stream = NULL;
        if (!status && ns == 1 && o[0] > 0 && v[0] > 0) {
            const int64_t oo0 = o[0], vv0 = v[0], vv02 = vv0 * vv0;
            const size_t tt_bytes = (size_t)oo0 * (size_t)oo0 * (size_t)vv02 * sizeof(double);
            const size_t tt_cap = (nthreads > 8 ? (size_t)6u : (size_t)1u) << 30;
            if (tt_bytes <= tt_cap) {
                tt_stream = gdft_big_alloc(tt_bytes);
                if (tt_stream) {
                    const int64_t npair0 = oo0 * (oo0 + 1) / 2;
                    const double c_d0 = ctx->c_os + ctx->c_ss, c_x0 = ctx->c_ss;
                    const gdft_mark ttm = gdft_arena_mark();
                    int64_t *pi0 = gdft_take((size_t)npair0 * sizeof(int64_t));
                    int64_t *pj0 = gdft_take((size_t)npair0 * sizeof(int64_t));
                    for (int64_t i = 0, p = 0; i < oo0; i++)
                        for (int64_t j = 0; j <= i; j++, p++) pi0[p] = i, pj0[p] = j;
                    const int sv_tt = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
                    {
                        const gdft_mark tm = gdft_arena_mark();
                        double *tl = gdft_take((size_t)vv02 * sizeof(double));
#pragma omp for schedule(static)
                        for (int64_t p = 0; p < npair0; p++) {
                            const int64_t i = pi0[p], j = pj0[p];
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv0, vv0, nfit, 1.0,
                                b_ov[0] + j * nfit * vv0, vv0, b_ov[0] + i * nfit * vv0, vv0, 0.0, tl, vv0);
                            const double eij = (double)w->eps[core + i] + (double)w->eps[core + j];
                            for (int64_t a = 0; a < vv0; a++) {
                                const double eija = eij - (double)w->eps[core + oo0 + a];
                                double *restrict tja = tl + a * vv0;
#pragma omp simd
                                for (int64_t b = 0; b < vv0; b++)
                                    tja[b] /= (eija - (double)w->eps[core + oo0 + b]);
                            }
                            double *restrict tt_ji = tt_stream + (i * oo0 + j) * vv02;
                            for (int64_t a = 0; a < vv0; a++)
                                for (int64_t b = 0; b < vv0; b++)
                                    tt_ji[a * vv0 + b] = c_d0 * tl[a * vv0 + b] - c_x0 * tl[b * vv0 + a];
                            if (j < i) {
                                double *restrict tt_ij = tt_stream + (j * oo0 + i) * vv02;
                                for (int64_t a = 0; a < vv0; a++)
                                    for (int64_t b = 0; b < vv0; b++)
                                        tt_ij[b * vv0 + a] = tt_ji[a * vv0 + b];
                            }
                        }
                        gdft_arena_free(tm);
                    }
                    mp2_blas_restore(bl, sv_tt);
                    gdft_arena_free(ttm);
                }
            }
        }
        for (int64_t x0 = 0; x0 < nxu && !status; x0 += ov_blk) {
            const int64_t xw = nxu - x0 < ov_blk ? nxu - x0 : ov_blk;
            const double sb_t0 = gdft_trc_now();
            double *b_ov_b[2] = { NULL, NULL }, *gx_b[2] = { NULL, NULL };
            for (int s = 0; s < ns && !status; s++)
                if (o[s] > 0 && v[s] > 0) {
                    b_ov_b[s] = gdft_big_alloc((size_t)(xw * o[s] * nfit * v[s]) * sizeof(double));
                    gx_b[s] = gdft_big_alloc((size_t)(xw * o[s] * nfit * v[s]) * sizeof(double));
                    if (!b_ov_b[s] || !gx_b[s])
                        status = -1;
                    else
                        memset(gx_b[s], 0, (size_t)(xw * o[s] * nfit * v[s]) * sizeof(double));
                }
            if (!status)
                status = mp2_build_bov_exp_batch(ctx, x0, xw, b_ov_b);
            const double sb_t1 = gdft_trc_now();
            for (int s = 0; s < ns && !status; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const gdft_mark am5 = gdft_arena_mark();
                double *cxo_b = gdft_take((size_t)(xw * n * os) * sizeof(double));
                double *cxv_b = gdft_take((size_t)(xw * n * vs) * sizeof(double));
                for (int64_t xl = 0; xl < xw; xl++) {
                    const double *Cxs = cx_all + ((x0 + xl) * ns + s) * n * nmo;
                    double *cxo = cxo_b + xl * n * os, *cxv = cxv_b + xl * n * vs;
                    for (int64_t mu = 0; mu < n; mu++) {
                        for (int64_t i = 0; i < os; i++)
                            cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                        for (int64_t a = 0; a < vs; a++)
                            cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                    }
                }
                mp2_hess_pdm_bov_blk(bl, ctx->df_ri->store, co_s[s], cv_s[s], cxo_b, cxv_b,
                    n, os, vs, nfit, xw, nthreads, b_ov_b[s]);
                gdft_arena_free(am5);
            }
            if (!status && ns == 1 && o[0] > 0 && v[0] > 0) {
                double *eps_d_b = gdft_take((size_t)(xw * nmo) * sizeof(double));
                if (!eps_d_b)
                    status = -1;
                else {
                    for (int64_t xl = 0; xl < xw; xl++)
                        memcpy(eps_d_b + xl * nmo, nuc->eps_d + ctx->u_map[x0 + xl] * nmo, (size_t)nmo * sizeof(double));
                    const double sb_t2 = gdft_trc_now();
                    status = mp2_pdm_rmp2_deriv_batch_pre(bl, nfit, core, o[0], v[0], xw, nmo, w->eps, eps_d_b,
                        b_ov[0], b_ov_b[0],
                        ctx->a_oo[0] ? (ctx->a_oo[0] + x0 * O[0] * O[0]) : NULL,
                        ctx->a_vv[0] ? (ctx->a_vv[0] + x0 * v[0] * v[0]) : NULL,
                        ctx->c_os, ctx->c_ss, tt_stream,
                        poox_all + x0 * oa_max * oa_max, p_vv_x_all + x0 * v_max * v_max, gx_b[0], nthreads);
                    const double sb_t3 = gdft_trc_now();
                    {
                        GDFT_SPAN(sp_sb, "mp2h", "mp2h_stream_blk");
                        GDFT_SPAN_ARG(sp_sb, "bov_exp", sb_t1 - sb_t0);
                        GDFT_SPAN_ARG(sp_sb, "bov_mo", sb_t2 - sb_t1);
                        GDFT_SPAN_ARG(sp_sb, "pdm_d", sb_t3 - sb_t2);
                    }
                    gdft_trc_flush();
                    
                }
            }
            if (!status && ns == 2) {
                int par_err = 0;
                const int ump2_par = (nthreads > 1 && xw > 1);
                const int sv_u = mp2_blas_single(bl, ump2_par);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (ump2_par)
                for (int64_t xl = 0; xl < xw; xl++) {
                    const int64_t x = x0 + xl;
                    const double *b_ov_x[2] = {
                        (o[0] > 0 && v[0] > 0) ? b_ov_b[0] + xl * o[0] * nfit * v[0] : NULL,
                        (o[1] > 0 && v[1] > 0) ? b_ov_b[1] + xl * o[1] * nfit * v[1] : NULL
                    };
                    double *gx[2] = {
                        (o[0] > 0 && v[0] > 0) ? gx_b[0] + xl * o[0] * nfit * v[0] : NULL,
                        (o[1] > 0 && v[1] > 0) ? gx_b[1] + xl * o[1] * nfit * v[1] : NULL
                    };
                    double *poox[2] = { poox_all + (x * ns) * oa_max * oa_max, poox_all + (x * ns + 1) * oa_max * oa_max };
                    double *pvvx[2] = { p_vv_x_all + (x * ns) * v_max * v_max, p_vv_x_all + (x * ns + 1) * v_max * v_max };
                    const double *eps_x[2] = { nuc->eps_d + ctx->u_map[x] * nmo, nuc->eps_d + (nx + ctx->u_map[x]) * nmo };
                    const double *a_oo_x[2] = { ctx->a_oo[0] ? ctx->a_oo[0] + x * O[0] * O[0] : NULL,
                        ctx->a_oo[1] ? ctx->a_oo[1] + x * O[1] * O[1] : NULL };
                    const double *a_vv_x[2] = { ctx->a_vv[0] ? ctx->a_vv[0] + x * v[0] * v[0] : NULL,
                        ctx->a_vv[1] ? ctx->a_vv[1] + x * v[1] * v[1] : NULL };
                    if (mp2_pdm_ump2_deriv(bl, n, nfit, core, o, v, w->eps, eps_x, (const double *const *)b_ov,
                            b_ov_x, poox, pvvx, gx, a_oo_x, a_vv_x, ump2_par ? 1 : nthreads) != 0)
                        par_err = 1;
                }
                mp2_blas_restore(bl, sv_u);
                if (par_err)
                    status = -1;
            }
            if (!status) {
                const int64_t mf_tile = 128, mf_nblk = (nfit + mf_tile - 1) / mf_tile;
                const int sv_mf = mp2_blas_single(bl, nthreads > 1 && xw * mf_nblk > 1);
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && xw * mf_nblk > 1)
                for (int64_t xl = 0; xl < xw; xl++) {
                    for (int64_t br = 0; br < mf_nblk; br++) {
                        const int64_t r0 = br * mf_tile, nr = nfit - r0 < mf_tile ? nfit - r0 : mf_tile;
                        double *mfx = m_fit_x_all + (x0 + xl) * nfit * nfit;
                        for (int s = 0; s < ns; s++) {
                            if (o[s] <= 0 || v[s] <= 0)
                                continue;
                            const double *b_ov_xs = b_ov_b[s] + xl * o[s] * nfit * v[s];
                            const double *gxs = gx_b[s] + xl * o[s] * nfit * v[s];
                            for (int64_t i = 0; i < o[s]; i++) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0,
                                    gxs + i * nfit * v[s] + r0 * v[s], v[s],
                                    b_ov[s] + i * nfit * v[s], v[s], 1.0, mfx + r0 * nfit, nfit);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0,
                                    gamma[s] + i * nfit * v[s] + r0 * v[s], v[s],
                                    b_ov_xs + i * nfit * v[s], v[s], 1.0, mfx + r0 * nfit, nfit);
                            }
                        }
                    }
                }
                mp2_blas_restore(bl, sv_mf);
                for (int64_t xl = 0; xl < xw; xl++) {
                    double *mfx = m_fit_x_all + (x0 + xl) * nfit * nfit;
                for (int64_t p = 0; p < nfit; p++)
                        for (int64_t q = p + 1; q < nfit; q++) {
                            const double avg = 0.5 * (mfx[p * nfit + q] + mfx[q * nfit + p]);
                            mfx[p * nfit + q] = avg, mfx[q * nfit + p] = avg;
                        }
                }
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s];
                    const int64_t pt_raw = (nthreads > xw && xw > 0) ? (nthreads + xw - 1) / xw : 1;
                    const int64_t pt_cnt = pt_raw > nthreads ? nthreads : pt_raw;
                    double *xo_t = pt_cnt > 1 ? gdft_take_zeros(((size_t)(pt_cnt * xw * n * os)) * (sizeof(double))) : NULL;
                    double *xv_t = pt_cnt > 1 ? gdft_take_zeros(((size_t)(pt_cnt * xw * n * vs)) * (sizeof(double))) : NULL;
                    mp2_hess_pdm_gx_blk(bl, ctx->df_ri->store, bko_s[s], cv_s[s], gx_b[s],
                        n, os, vs, nfit, x0, xw, pt_cnt, nthreads, xo_t, xv_t, xo_gx_pre[s], xv_gx_pre[s]);
                    if (xo_t && xv_t) {
                        for (int64_t xl = 0; xl < xw; xl++) {
                            double *xo_d = xo_gx_pre[s] + (x0 + xl) * n * os;
                            double *xv_d = xv_gx_pre[s] + (x0 + xl) * n * vs;
                            for (int64_t pt = 0; pt < pt_cnt; pt++) {
                                const double *xo_l = xo_t + (pt * xw + xl) * n * os;
                                const double *xv_l = xv_t + (pt * xw + xl) * n * vs;
                                for (int64_t e = 0; e < n * os; e++)
                                    xo_d[e] += xo_l[e];
                                for (int64_t e = 0; e < n * vs; e++)
                                    xv_d[e] += xv_l[e];
                            }
                        }
                    }
                    
                }
                status = mp2_hess_contract_gammax_batch(ctx, x0, xw, gx_b);
            }
            for (int s = 0; s < 2; s++)
                gdft_big_free(b_ov_b[s]), gdft_big_free(gx_b[s]);
        }
        gdft_big_free(tt_stream);
        for (int s = 0; s < 2; s++)
            gdft_big_free(bko_s[s]);
    }
    return status;
}

static int mp2_hess_resp_pdm_full(mp2_resp_st *rs) {
    MP2_RESP_UNPACK(rs);
    int status = 0;
    if (!status && !ctx->stream_ov && ns == 1 && o[0] > 0 && v[0] > 0) {
        double *eps_d_u = gdft_take((size_t)(nxu * nmo) * sizeof(double));
        if (!eps_d_u)
            status = -1;
        else {
            for (int64_t xu = 0; xu < nxu; xu++)
                memcpy(eps_d_u + xu * nmo, nuc->eps_d + ctx->u_map[xu] * nmo, (size_t)nmo * sizeof(double));
            const double ns_t0 = gdft_trc_now();
            status = mp2_pdm_rmp2_deriv_batch(bl, nfit, core, o[0], v[0], nxu, nmo, w->eps, eps_d_u,
                b_ov[0], b_ov_exp[0], ctx->a_oo[0], ctx->a_vv[0], ctx->c_os, ctx->c_ss, poox_all, p_vv_x_all, gamma_x_all[0], nthreads);
            { GDFT_SPAN(sp_nsp, "mp2h", "mp2h_ns_pdm"); GDFT_SPAN_ARG(sp_nsp, "sec", gdft_trc_now() - ns_t0); }
            gdft_trc_flush();
            
        }
    }

    if (!status && !ctx->stream_ov && ns == 2) {
        int par_err = 0;
        const int sv_u2 = mp2_blas_single(bl, nthreads > 1 && nxu > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
        for (int64_t x = 0; x < nxu; x++) {
            const double *b_ov_x[2] = {
                (o[0] > 0 && v[0] > 0) ? b_ov_exp[0] + x * o[0] * nfit * v[0] : NULL,
                (o[1] > 0 && v[1] > 0) ? b_ov_exp[1] + x * o[1] * nfit * v[1] : NULL
            };
            double *gx[2] = {
                (o[0] > 0 && v[0] > 0) ? gamma_x_all[0] + x * o[0] * nfit * v[0] : NULL,
                (o[1] > 0 && v[1] > 0) ? gamma_x_all[1] + x * o[1] * nfit * v[1] : NULL
            };
            double *poox[2] = { poox_all + (x * ns) * oa_max * oa_max, poox_all + (x * ns + 1) * oa_max * oa_max };
            double *pvvx[2] = { p_vv_x_all + (x * ns) * v_max * v_max, p_vv_x_all + (x * ns + 1) * v_max * v_max };
            const double *eps_x[2] = { nuc->eps_d + ctx->u_map[x] * nmo, nuc->eps_d + (nx + ctx->u_map[x]) * nmo };
            if (mp2_pdm_ump2_deriv(bl, n, nfit, core, o, v, w->eps, eps_x,
                    (const double *const *)b_ov, b_ov_x, poox, pvvx, gx,
                    (const double *const[2]) { ctx->a_oo[0] ? ctx->a_oo[0] + x * O[0] * O[0] : NULL,
                        ctx->a_oo[1] ? ctx->a_oo[1] + x * O[1] * O[1] : NULL },
                    (const double *const[2]) { ctx->a_vv[0] ? ctx->a_vv[0] + x * v[0] * v[0] : NULL,
                        ctx->a_vv[1] ? ctx->a_vv[1] + x * v[1] * v[1] : NULL },
                    nxu > 1 ? 1 : nthreads))
                __atomic_store_n(&par_err, 1, __ATOMIC_RELAXED);
        }
        mp2_blas_restore(bl, sv_u2);
        if (par_err)
            status = -1;
    }
    const int sv_hr1 = mp2_blas_single(bl, !status && nthreads > 1 && (nxu > 1 || nfit > 1));

    if (!status && !ctx->stream_ov) {
        const double ns_m0 = gdft_trc_now();
        const int64_t r_tile = nfit < 256 ? nfit : 256;
        const int64_t nr_blk = r_tile > 0 ? (nfit + r_tile - 1) / r_tile : 1;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu * nr_blk > 1)
        for (int64_t x = 0; x < nxu; x++) {
            for (int64_t br = 0; br < nr_blk; br++) {
                const int64_t r0 = br * r_tile;
                const int64_t nr = nfit - r0 < r_tile ? nfit - r0 : r_tile;
                if (nr <= 0)
                    continue;
                double *mfx = m_fit_x_all + x * nfit * nfit;
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const double *b_ov_xs = b_ov_exp[s] + x * o[s] * nfit * v[s];
                    const double *gxs = gamma_x_all[s] + x * o[s] * nfit * v[s];
                    for (int64_t i = 0; i < o[s]; i++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0,
                            gxs + i * nfit * v[s] + r0 * v[s], v[s],
                            b_ov[s] + i * nfit * v[s], v[s], 1.0, mfx + r0 * nfit, nfit);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nfit, v[s], 1.0,
                            gamma[s] + i * nfit * v[s] + r0 * v[s], v[s],
                            b_ov_xs + i * nfit * v[s], v[s], 1.0, mfx + r0 * nfit, nfit);
                    }
                }
            }
        }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
        for (int64_t x = 0; x < nxu; x++) {
            double *mfx = m_fit_x_all + x * nfit * nfit;
            for (int64_t p = 0; p < nfit; p++)
                for (int64_t q = p + 1; q < nfit; q++) {
                    const double avg = 0.5 * (mfx[p * nfit + q] + mfx[q * nfit + p]);
                    mfx[p * nfit + q] = avg, mfx[q * nfit + p] = avg;
                }
        }
        for (int s = 0; s < 2; s++) {
            gdft_big_free(ctx->b_ov_exp[s]);
            ctx->b_ov_exp[s] = NULL;
        }
        { GDFT_SPAN(sp_nsm, "mp2h", "mp2h_ns_mfit"); GDFT_SPAN_ARG(sp_nsm, "sec", gdft_trc_now() - ns_m0); }
        gdft_trc_flush();
    }

    return status;
}

static int mp2_hess_resp_lagrangian(mp2_resp_st *rs) {
    MP2_RESP_UNPACK(rs);
    int status = 0;
    const int sv_hr1 = mp2_blas_single(bl, nthreads > 1 && nxu > 1);
    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const double *Cs = w->C_f + s * n * nmo;
        double *co = gdft_take((size_t)(n * os) * sizeof(double));
        double *cv = gdft_take((size_t)(n * vs) * sizeof(double));
        double *cxo_all = gdft_take((size_t)(nxu * n * os) * sizeof(double));
        double *cxv_all = gdft_take((size_t)(nxu * n * vs) * sizeof(double));
        double *xo_0 = gdft_take_zeros(((size_t)(n * os)) * (sizeof(double)));
        double *xv_0 = gdft_take_zeros(((size_t)(n * vs)) * (sizeof(double)));
        double *bko_all = gdft_big_alloc((size_t)(nfit * n * os) * sizeof(double));
        const int64_t p_tiles_raw = (nthreads > nxu && nxu > 0) ? (nthreads + nxu - 1) / nxu : 1;
        const int64_t p_tiles = p_tiles_raw > 4 ? 4 : p_tiles_raw;
        double *xo_x_all = gdft_take_zeros(((size_t)(nxu * n * os)) * (sizeof(double)));
        double *xv_x_all = gdft_take_zeros(((size_t)(nxu * n * vs)) * (sizeof(double)));
        double *xo_x_tmp = p_tiles > 1 ? gdft_take_zeros(((size_t)(p_tiles * nxu * n * os)) * (sizeof(double))) : xo_x_all;
        double *xv_x_tmp = p_tiles > 1 ? gdft_take_zeros(((size_t)(p_tiles * nxu * n * vs)) * (sizeof(double))) : xv_x_all;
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
                const double *Cxs = cx_all + (x * ns + s) * n * nmo;
                double *cxo = cxo_all + x * n * os, *cxv = cxv_all + x * n * vs;
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                }
            }
            /* Precompute bko_all, xo_0, xv_0 once across all nthreads (single pass over w->dfb). */
            const int nth_x = nthreads > 1 ? nthreads : 1;
            const size_t xo_stride = ((size_t)(n * os) + 15u) & ~(size_t)15u;
            const size_t xv_stride = ((size_t)(n * vs) + 15u) & ~(size_t)15u;
            const gdft_mark xmark = gdft_arena_mark();
            double *xo_parts = gdft_take_zeros((size_t)nth_x * xo_stride * sizeof(double));
            double *xv_parts = gdft_take_zeros((size_t)nth_x * xv_stride * sizeof(double));
#pragma omp parallel num_threads(nth_x)
            {
                const int tid = gdft_tid();
                const gdft_mark tm = gdft_arena_mark();
                double *bfull = gdft_df_is_pk(ctx->df_ri->store) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
                double *gv0 = gdft_take((size_t)(os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                double *xo_loc = xo_parts + (size_t)tid * xo_stride;
                double *xv_loc = xv_parts + (size_t)tid * xv_stride;
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    const double *bp = gdft_df_slice_ptr(ctx->df_ri->store, p, n, bfull);
                    double *bko = bko_all + p * n * os;
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv0, vs, cv, vs, 0.0, gn, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gn, n, 1.0, xo_loc, os);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n, co, os, 0.0, bko, os);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bko, os, gv0, vs, 1.0, xv_loc, vs);
                }
                gdft_arena_free(tm);
            }
            for (int t = 0; t < nth_x; t++) {
                const double *xo_loc = xo_parts + (size_t)t * xo_stride;
                const double *xv_loc = xv_parts + (size_t)t * xv_stride;
                for (int64_t e = 0; e < n * os; e++)
                    xo_0[e] += xo_loc[e];
                for (int64_t e = 0; e < n * vs; e++)
                    xv_0[e] += xv_loc[e];
            }
            gdft_arena_free(xmark);
            /* Compute xo_x_all and xv_x_all in parallel over (x, p_tile) saturating all nthreads. */
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu * p_tiles > 1)
            for (int64_t x = 0; x < nxu; x++) {
                for (int64_t pt = 0; pt < p_tiles; pt++) {
                    const int64_t p0 = (nfit * pt) / p_tiles;
                    const int64_t p1 = (nfit * (pt + 1)) / p_tiles;
                    if (p1 <= p0)
                        continue;
                    const gdft_mark tm = gdft_arena_mark();
                    double *bfull = gdft_df_is_pk(ctx->df_ri->store) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
                    double *gv0 = gdft_take((size_t)(os * vs) * sizeof(double));
                    double *gvx = gdft_take((size_t)(os * vs) * sizeof(double));
                    double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                    double *bkxo = gdft_take((size_t)(n * os) * sizeof(double));
                    const double *cxo = cxo_all + x * n * os;
                    const double *cxv = cxv_all + x * n * vs;
                    const double *gx_s = gamma_x_all[s] ? (gamma_x_all[s] + x * os * nfit * vs) : NULL;
                    double *xo_x = xo_x_tmp + (pt * nxu + x) * n * os;
                    double *xv_x = xv_x_tmp + (pt * nxu + x) * n * vs;
                    for (int64_t p = p0; p < p1; p++) {
                        const double *bp = gdft_df_slice_ptr(ctx->df_ri->store, p, n, bfull);
                        const double *bko = bko_all + p * n * os;
                        for (int64_t i = 0; i < os; i++) {
                            memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                            if (gx_s)
                                memcpy(gvx + i * vs, gx_s + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                        }
                        if (gx_s) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gvx, vs, cv, vs, 0.0, gn, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv0, vs, cxv, vs, 1.0, gn, n);
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv0, vs, cxv, vs, 0.0, gn, n);
                        }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gn, n, 1.0, xo_x, os);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n, cxo, os, 0.0, bkxo, os);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bkxo, os, gv0, vs, 1.0, xv_x, vs);
                        if (gx_s)
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bko, os, gvx, vs, 1.0, xv_x, vs);
                    }
                    gdft_arena_free(tm);
                }
            }
            if (p_tiles > 1) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                for (int64_t x = 0; x < nxu; x++) {
                    double *xo_x = xo_x_all + x * n * os;
                    double *xv_x = xv_x_all + x * n * vs;
                    for (int64_t pt = 0; pt < p_tiles; pt++) {
                        const double *xo_t = xo_x_tmp + (pt * nxu + x) * n * os;
                        const double *xv_t = xv_x_tmp + (pt * nxu + x) * n * vs;
                        for (int64_t e = 0; e < n * os; e++)
                            xo_x[e] += xo_t[e];
                        for (int64_t e = 0; e < n * vs; e++)
                            xv_x[e] += xv_t[e];
                    }
                }
            }
            if (xo_gx_pre[s] && xv_gx_pre[s]) {
                for (int64_t e = 0; e < nxu * n * os; e++)
                    xo_x_all[e] += xo_gx_pre[s][e];
                for (int64_t e = 0; e < nxu * n * vs; e++)
                    xv_x_all[e] += xv_gx_pre[s][e];
            }
            /* Transform to MO Lagrangian and backtransform P_unrel^x. */
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const double *Cxs = cx_all + (x * ns + s) * n * nmo;
                const double *xo_x = xo_x_all + x * n * os;
                const double *xv_x = xv_x_all + x * n * vs;
                const double *cxv = cxv_all + x * n * vs;
                double *poox = poox_all + (x * ns + s) * oa_max * oa_max;
                double *pvvx = p_vv_x_all + (x * ns + s) * v_max * v_max;
                double *ypix = y_pi_x_all + (x * ns + s) * nmo * oa_max;
                double *ypax = y_pa_x_all + (x * ns + s) * nmo * v_max;
                double *poofx = p_oo_full_x_all + (x * ns + s) * o_max * o_max;
                double *punrx = p_unrel_x_all + (x * ns + s) * nn;
                double *lx = lx_all + x * (dim + 1);
                const double *eps_x = nuc->eps_d + (s * nx + ctx->u_map[x]) * nmo;
                const gdft_mark am = gdft_arena_mark();
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0, Cs, nmo, xo_x, os, 0.0, ypix, os);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0, Cs, nmo, x_occ_exp[s] + x * n * os, os, 1.0,
                    ypix, os);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0, Cxs, nmo, xo_0, os, 1.0, ypix, os);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0, Cs, nmo, xv_x, vs, 0.0, ypax, vs);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0, Cs, nmo, x_vrt_exp[s] + x * n * vs, vs, 1.0,
                    ypax, vs);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0, Cxs, nmo, xv_0, vs, 1.0, ypax, vs);
                for (int64_t m_idx = 0; m_idx < core; m_idx++) {
                    const double em = (double)w->eps[s * n + m_idx], emx = eps_x[m_idx];
                    for (int64_t a = 0; a < vs; a++)
                        lx[off[s] + m_idx * vs + a] = -ypax[m_idx * vs + a];
                    for (int64_t i = 0; i < os; i++) {
                        const double den = 2.0 * ((double)w->eps[s * n + core + i] - em);
                        const double denx = 2.0 * (eps_x[core + i] - emx);
                        const double p0 = y_pi[s][m_idx * os + i] / den;
                        double cpl = 0.0;
                        if (ctx->a_oo[s]) {
                            const double *aoo_x = ctx->a_oo[s] + x * Os * Os;
                            for (int64_t k = 0; k < os; k++)
                                if (k != i)
                                    cpl += p_oo_full[s][m_idx * Os + core + k] * aoo_x[(core + k) * Os + core + i];
                            for (int64_t c = 0; c < core; c++)
                                if (c != m_idx)
                                    cpl -= aoo_x[m_idx * Os + c] * p_oo_full[s][c * Os + core + i];
                        }
                        const double px = (ypix[m_idx * os + i] - p0 * denx - 2.0 * cpl) / den;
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
                double *co_f = gdft_take((size_t)(n * Os) * sizeof(double));
                double *cxo_f = gdft_take((size_t)(n * Os) * sizeof(double));
                double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co_f + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                    memcpy(cxo_f + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(double));
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, co_f, Os, poofx, Os, 0.0, tmp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, co_f, Os, 0.0, punrx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, cxo_f, Os, p_oo_full[s], Os, 0.0, tmp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, co_f, Os, 1.0, punrx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, co_f, Os, p_oo_full[s], Os, 0.0, tmp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, cxo_f, Os, 1.0, punrx, n);

                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, pvvx, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, punrx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cxv, vs, p_vv[s], vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, punrx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, p_vv[s], vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cxv, vs, 1.0, punrx, n);
                if (Os > 0 && vs > 0) {
                    double *resp = gdft_take((size_t)nn * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, cxo_f, Os, z_sol + off[s], vs, 0.0, tmp, vs);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, resp, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co_f, Os, z_sol + off[s], vs, 0.0, tmp, vs);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cxv, vs, 1.0, resp, n);
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            punrx[a * n + b] += resp[a * n + b] + resp[b * n + a];
                }
                gdft_arena_free(am);
            }
        }
        if (p_tiles > 1) {
            
            
        }
        
        
        gdft_big_free(bko_all);
        
        
        
        
        
        
    }
    mp2_blas_restore(bl, sv_hr1);
    return status;
}

static int mp2_hess_resp_zvec(mp2_resp_st *rs) {
    MP2_RESP_UNPACK(rs);
    int status = 0;
    /* p_unrel_x_all already holds the derivative of P_unrel and the orbital part of that of the response density */
    if (!status)
        status = mp2_fock_resp_batch(w, job, m, grid, nxu, p_unrel_x_all, xc_map, vunrx_all);
    const int sv_hr_v = mp2_blas_single(bl, !status && nthreads > 1 && nxu > 1);

#pragma omp parallel for num_threads(nthreads) schedule(static) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        const double *lx = lx_all + x * (dim + 1);
        const double *vunrx[2] = { vunrx_all + (x * ns) * nn, ns == 2 ? vunrx_all + (x * ns + 1) * nn : NULL };
        const double *eps_x[2] = { nuc->eps_d + ctx->u_map[x] * nmo, ns == 2 ? nuc->eps_d + (nx + ctx->u_map[x]) * nmo : NULL };
        for (int s = 0; s < ns; s++) {
            if (!O[s] || !v[s])
                continue;
            const int64_t Os = O[s], vs = v[s];
            const double *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
            const double occ_fac = ns == 1 ? 2.0 : 1.0;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
            double *cxo = gdft_take((size_t)(n * Os) * sizeof(double)), *cxv = gdft_take((size_t)(n * vs) * sizeof(double));
            double *tmp = gdft_take((size_t)(n * Os) * sizeof(double)), *gov = gdft_take((size_t)(Os * vs) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(double));
            }
            /* derivative of the orbital response of the whole relaxed density, the right-hand side and A^x Z together */
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, vunrx[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cv, vs, 0.0, gov, vs);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, cxo, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cv, vs, 1.0, gov, vs);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cxv, vs, 1.0, gov, vs);
            if (ctx->vtot_exp_all) {
                const double *vex = ctx->vtot_exp_all + (x * ns + s) * nn;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, vex, n, 0.0, tmp, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cv, vs, 1.0, gov, vs);
            }
            const double *aoo_x = ctx->a_oo[s] ? ctx->a_oo[s] + x * Os * Os : NULL;
            const double *avv_x = ctx->a_vv[s] ? ctx->a_vv[s] + x * vs * vs : NULL;
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const int64_t idx = off[s] + i * vs + a;
                    double de_z = (eps_x[s][Os + a] - eps_x[s][i]) * z_sol[idx];
                    if (avv_x)
                        for (int64_t c = 0; c < vs; c++)
                            if (c != a && avv_x[a * vs + c] != 0.0)
                                de_z += avv_x[a * vs + c] * z_sol[off[s] + i * vs + c];
                    if (aoo_x)
                        for (int64_t k = 0; k < Os; k++)
                            if (k != i && aoo_x[i * Os + k] != 0.0)
                                de_z -= aoo_x[i * Os + k] * z_sol[off[s] + k * vs + a];
                    rhs_z[x * dim + idx] = -0.5 * lx[idx] - occ_fac * gov[i * vs + a] - de_z;
                }
            gdft_arena_free(am);
        }
    }
    

    mp2_blas_restore(bl, sv_hr_v);
    const double hr_t2 = gdft_trc_now();
    { GDFT_SPAN(sp_hr2, "mp2h", "mp2h_resp_pdm"); GDFT_SPAN_ARG(sp_hr2, "sec", hr_t2 - rs->hr_t1); }
    gdft_trc_flush();
    /* Batched Z-vector solve for all nx perturbations. */
    if (!status && dim > 0)
        status = gdft_cphf_zvec_batch(w, job, m, grid, nxu, rhs_z, z_d);
    const double hr_t3 = gdft_trc_now();
    {
        GDFT_SPAN(sp_hr, "mp2h", "mp2h_resp_t");
        GDFT_SPAN_ARG(sp_hr, "t_mobov", rs->hr_t1 - rs->hr_t0);
        GDFT_SPAN_ARG(sp_hr, "t_pdm", hr_t2 - rs->hr_t1);
        GDFT_SPAN_ARG(sp_hr, "t_zvec", hr_t3 - hr_t2);
    }

    return status;
}

#undef MP2_RESP_UNPACK

static int mp2_hess_resp(mp2_hess_ctx *ctx) {
    GDFT_SPAN_FN("mp2h");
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
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    double *const *b_ov = ctx->b_ov, *const *gamma = ctx->gamma;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi;
    double *const *v_tot = ctx->v_tot;
    double *const *b_ov_exp = ctx->b_ov_exp, *const *x_occ_exp = ctx->x_occ_exp, *const *x_vrt_exp = ctx->x_vrt_exp;
    const double *z_sol = ctx->z_sol, *xc_map = ctx->xc_map;
    int status = 0;
    /* Loop over x in [0, nx): compute B^{Q,x}_{ia}, gamma_x, p_oo_x, p_vv_x, p_unrel_x, and Z-vector RHS_Z^x. */
    double *rhs_z = gdft_take_zeros(((size_t)(nxu * dim + 1)) * (sizeof(double)));
    double *z_d = gdft_take_zeros(((size_t)(nxu * dim + 1)) * (sizeof(double)));
    double *p_tot_x_sum = gdft_take_zeros(((size_t)(nxu * nn)) * (sizeof(double))), *p_tot_x_s = gdft_take_zeros(((size_t)(nxu * ns * nn)) * (sizeof(double)));
    double *w_mp2_x = gdft_take_zeros(((size_t)(nxu * nn)) * (sizeof(double)));
    double *gamma_x_all[2] = { NULL, NULL };
    double *m_fit_x_all = gdft_take_zeros(((size_t)(nxu * nfit * nfit)) * (sizeof(double)));
    double *c_mp2_x_all = gdft_take_zeros(((size_t)(nxu * ctx->naux_jk)) * (sizeof(double)));
    double *c_scf_x_all = gdft_take_zeros(((size_t)(nxu * ctx->naux_jk)) * (sizeof(double)));
    double *d_scf_x_all = gdft_take_zeros(((size_t)(nxu * nn)) * (sizeof(double)));
    status |= !rhs_z || !z_d || !p_tot_x_sum || !p_tot_x_s || !w_mp2_x || !m_fit_x_all || !c_mp2_x_all || !c_scf_x_all || !d_scf_x_all;
    double *xo_gx_pre[2] = { NULL, NULL }, *xv_gx_pre[2] = { NULL, NULL };
    if (!ctx->stream_ov) {
        for (int s = 0; s < ns && !status; s++)
            if (o[s] > 0 && v[s] > 0) {
                gamma_x_all[s] = gdft_big_alloc((size_t)(nxu * o[s] * nfit * v[s]) * sizeof(double));
                if (!gamma_x_all[s])
                    status = -1;
                else
                    memset(gamma_x_all[s], 0, (size_t)(nxu * o[s] * nfit * v[s]) * sizeof(double));
            }
    } else {
        for (int s = 0; s < ns && !status; s++)
            if (o[s] > 0 && v[s] > 0) {
                xo_gx_pre[s] = gdft_take_zeros(((size_t)(nxu * n * o[s])) * (sizeof(double)));
                xv_gx_pre[s] = gdft_take_zeros(((size_t)(nxu * n * v[s])) * (sizeof(double)));
                if (!xo_gx_pre[s] || !xv_gx_pre[s])
                    status = -1;
            }
    }

    /* Per-x storage for p_unrel_x, p_oo_full_x, p_vv_x, y_pi_x, y_pa_x, cx_all */
    double *p_unrel_x_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * nn)) * (sizeof(double)));
    double *cx_all = status ? NULL : gdft_take((size_t)(nxu * ns * n * nmo) * sizeof(double));
    double *p_oo_full_x_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * O[0] * O[0] + 1)) * (sizeof(double)));
    double *p_vv_x_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * (v[0] > v[1] ? v[0] : v[1]) * (v[0] > v[1] ? v[0] : v[1]) + 1)) * (sizeof(double)));
    double *y_pi_x_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * nmo * (o[0] > o[1] ? o[0] : o[1]) + 1)) * (sizeof(double)));
    double *y_pa_x_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * nmo * (v[0] > v[1] ? v[0] : v[1]) + 1)) * (sizeof(double)));
    const int64_t o_max = O[0] > O[1] ? O[0] : O[1], v_max = v[0] > v[1] ? v[0] : v[1], oa_max = o[0] > o[1] ? o[0] : o[1];
    status |= !p_unrel_x_all || !cx_all || !p_oo_full_x_all || !p_vv_x_all || !y_pi_x_all || !y_pa_x_all;

    const int sv_hr0 = mp2_blas_single(bl, !status && nthreads > 1 && nxu > 1);
    /* Precompute AO density derivative d_scf_x_all for all x */
#pragma omp parallel for num_threads(nthreads) schedule(static) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        for (int s = 0; s < ns; s++) {
            const double *Cs = w->C_f + s * n * nmo;
            const double *ux = nuc->u_mo + (s * nx + ctx->u_map[x]) * nmo * nmo;
            double *Cxs = cx_all + (x * ns + s) * n * nmo;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, Cs, nmo, ux, nmo, 0.0, Cxs, nmo);
            if (O[s] > 0) {
                const gdft_mark am = gdft_arena_mark();
                double *co = gdft_take((size_t)(n * O[s]) * sizeof(double));
                double *cxo = gdft_take((size_t)(n * O[s]) * sizeof(double));
                double *ds = gdft_take((size_t)nn * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * O[s], Cs + mu * nmo, (size_t)O[s] * sizeof(double));
                    memcpy(cxo + mu * O[s], Cxs + mu * nmo, (size_t)O[s] * sizeof(double));
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O[s], 1.0, cxo, O[s], co, O[s], 0.0, ds, n);
                const double fac = ns == 1 ? 2.0 : 1.0;
                double *dst = d_scf_x_all + x * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] += fac * (ds[a * n + b] + ds[b * n + a]);
                gdft_arena_free(am);
            }
        }
    }
    mp2_blas_restore(bl, sv_hr0);

    double *poox_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * oa_max * oa_max + 1)) * (sizeof(double)));
    double *vunrx_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * ns * nn)) * (sizeof(double)));
    double *lx_all = status ? NULL : gdft_take_zeros(((size_t)(nxu * (dim + 1))) * (sizeof(double)));
    status |= !poox_all || !vunrx_all || !lx_all;

    const double hr_t0 = gdft_trc_now();
    mp2_resp_st rs = {
        .ctx = ctx, .o_max = o_max, .v_max = v_max, .oa_max = oa_max,
        .rhs_z = rhs_z, .z_d = z_d, .p_tot_x_sum = p_tot_x_sum, .p_tot_x_s = p_tot_x_s, .w_mp2_x = w_mp2_x,
        .m_fit_x_all = m_fit_x_all, .c_mp2_x_all = c_mp2_x_all, .c_scf_x_all = c_scf_x_all, .d_scf_x_all = d_scf_x_all,
        .p_unrel_x_all = p_unrel_x_all, .cx_all = cx_all, .p_oo_full_x_all = p_oo_full_x_all, .p_vv_x_all = p_vv_x_all,
        .y_pi_x_all = y_pi_x_all, .y_pa_x_all = y_pa_x_all, .poox_all = poox_all, .vunrx_all = vunrx_all, .lx_all = lx_all,
        .gamma_x_all = { gamma_x_all[0], gamma_x_all[1] },
        .xo_gx_pre = { xo_gx_pre[0], xo_gx_pre[1] },
        .xv_gx_pre = { xv_gx_pre[0], xv_gx_pre[1] },
        .hr_t0 = gdft_trc_now(), .hr_t1 = 0.0
    };
    if (!status) status = mp2_hess_resp_mobov(&rs);
    if (!status && ctx->stream_ov) status = mp2_hess_resp_pdm_stream(&rs);
    if (!status && !ctx->stream_ov) status = mp2_hess_resp_pdm_full(&rs);
    if (!status) status = mp2_hess_resp_lagrangian(&rs);
    if (!status) status = mp2_hess_resp_zvec(&rs);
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

    return -1;
}

int mp2_hess_ptotx_wmp2x(mp2_hess_ctx *ctx) {
    GDFT_SPAN_FN("mp2h");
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
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    double *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const double *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const double *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const double *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    double *m_fit_x_all = ctx->m_fit_x_all;
    const double *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const double *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const double *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    (void)gamma;
    (void)gamma_x_all;
    (void)p_oo_full;
    (void)p_vv;
    (void)y_pi;
    (void)y_pa;
    (void)p_tot;
    (void)v_tot;
    (void)m_fit;
    (void)z_sol;
    (void)p_tot_sum;
    (void)xc_map;
    (void)c_mp2;
    (void)c_scf;
    (void)h_mp2;
    (void)h_d;
    (void)v2_d;
    (void)aux_atm;
    (void)o_max;
    (void)v_max;
    (void)oa_max;
    (void)z_d;
    (void)cx_all;
    (void)p_tot_x_sum;
    (void)p_tot_x_s;
    (void)w_mp2_x;
    (void)m_fit_x_all;
    (void)d_scf_x_all;
    (void)p_unrel_x_all;
    (void)p_oo_full_x_all;
    (void)p_vv_x_all;
    (void)y_pi_x_all;
    (void)y_pa_x_all;
    int status = 0;
    /* Assemble p_tot_x_sum, w_mp2_x, c_mp2_x, c_scf_x, and contract with 1st-order integral derivatives. */
    const gdft_mark vmk = gdft_arena_mark();
    double *vtotx_all = status ? NULL : gdft_take_zeros((size_t)(nxu * ns * nn) * sizeof(double));
    status |= !vtotx_all;
    const int sv_hr2 = mp2_blas_single(bl, !status && nthreads > 1 && nxu > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        for (int s = 0; s < ns; s++) {
            double *ptotx = p_tot_x_s + (x * ns + s) * nn;
            memcpy(ptotx, p_unrel_x_all + (x * ns + s) * nn, (size_t)nn * sizeof(double));
            if (O[s] > 0 && v[s] > 0) {
                const int64_t Os = O[s], vs = v[s];
                const double *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
                double *cxo = gdft_take((size_t)(n * Os) * sizeof(double)), *cxv = gdft_take((size_t)(n * vs) * sizeof(double));
                double *tmp = gdft_take((size_t)(n * vs) * sizeof(double)), *resp = gdft_take((size_t)nn * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                    memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
                    memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(double));
                    memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(double));
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, z_d + x * dim + off[s], vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, resp, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        ptotx[a * n + b] += resp[a * n + b] + resp[b * n + a];
                gdft_arena_free(am);
            }
            double *psum = p_tot_x_sum + x * nn;
#pragma omp simd
            for (int64_t e = 0; e < nn; e++)
                psum[e] += ptotx[e];
        }
    }
    mp2_blas_restore(bl, sv_hr2);
    if (!status)
        status = mp2_fock_resp_batch(w, job, m, grid, nxu, p_tot_x_s, xc_map, vtotx_all);
    const int sv_hr3 = mp2_blas_single(bl, !status && nthreads > 1 && nxu > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (!status && nthreads > 1 && nxu > 1)
    for (int64_t x = 0; x < nxu; x++) {
        if (status)
            continue;
        const gdft_mark xam = gdft_arena_mark();
        const double *vtotx[2] = { vtotx_all + (x * ns) * nn, ns == 2 ? vtotx_all + (x * ns + 1) * nn : NULL };
        /* Assemble w_mp2_x[x] */
        for (int s = 0; s < ns && !status; s++) {
            const int64_t Os = O[s], os = o[s], vs = v[s];
            const double *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
            const double *es = w->eps + s * n;
            const double *esx = nuc->eps_d + (s * nx + ctx->u_map[x]) * nmo;
            const double *ypix = y_pi_x_all + (x * ns + s) * nmo * oa_max;
            const double *ypax = y_pa_x_all + (x * ns + s) * nmo * v_max;
            const double *poofx = p_oo_full_x_all + (x * ns + s) * o_max * o_max;
            const double *pvvx = p_vv_x_all + (x * ns + s) * v_max * v_max;
            const double occ_s = ns == 1 ? 2.0 : 1.0;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs + 1) * sizeof(double));
            double *cxo = gdft_take((size_t)(n * Os) * sizeof(double)), *cxv = gdft_take((size_t)(n * vs + 1) * sizeof(double));
            double *goo = gdft_take_zeros((size_t)(Os * Os) * sizeof(double));
            double *goox = gdft_take_zeros((size_t)(Os * Os) * sizeof(double));
            double *woo = gdft_take_zeros((size_t)(Os * Os) * sizeof(double));
            double *woox = gdft_take_zeros((size_t)(Os * Os) * sizeof(double));
            double *wvv = gdft_take_zeros((size_t)(vs * vs + 1) * sizeof(double));
            double *wvvx = gdft_take_zeros((size_t)(vs * vs + 1) * sizeof(double));
            double *wov = gdft_take_zeros((size_t)(Os * vs + 1) * sizeof(double));
            double *wovx = gdft_take_zeros((size_t)(Os * vs + 1) * sizeof(double));
            double *ov_ao = gdft_take((size_t)nn * sizeof(double)), *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cxv + mu * vs, Cxs + mu * nmo + Os, (size_t)vs * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, co, Os, 0.0, goo, Os);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, vtotx[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, co, Os, 0.0, goox, Os);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, cxo, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, co, Os, 1.0, goox, Os);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, cxo, Os, 1.0, goox, Os);
            if (ctx->vtot_exp_all) {
                const double *vex = ctx->vtot_exp_all + (x * ns + s) * nn;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, vex, n, 0.0, tmp, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, co, Os, 1.0, goox, Os);
            }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t j = 0; j < Os; j++) {
                    double yij = 0.0, yijx = 0.0;
                    if (y_pi[s]) {
                        if (j >= core)
                            yij += y_pi[s][i * os + (j - core)], yijx += ypix[i * os + (j - core)];
                        if (i >= core)
                            yij += y_pi[s][j * os + (i - core)], yijx += ypix[j * os + (i - core)];
                    }
                    woo[i * Os + j] = 0.25 * yij + 0.5 * occ_s * (goo[i * Os + j] + goo[j * Os + i])
                        + 0.5 * (double)(es[i] + es[j]) * p_oo_full[s][i * Os + j];
                    double off_oo = 0.0;
                    if (ctx->a_oo[s]) {
                        const double *aoo_x = ctx->a_oo[s] + x * Os * Os;
                        for (int64_t k = 0; k < Os; k++) {
                            if (k != i)
                                off_oo += aoo_x[i * Os + k] * p_oo_full[s][k * Os + j];
                            if (k != j)
                                off_oo += p_oo_full[s][i * Os + k] * aoo_x[j * Os + k];
                        }
                    }
                    woox[i * Os + j] = 0.25 * yijx + 0.5 * occ_s * (goox[i * Os + j] + goox[j * Os + i])
                        + 0.5 * (double)(es[i] + es[j]) * poofx[i * Os + j]
                        + 0.5 * (esx[i] + esx[j]) * p_oo_full[s][i * Os + j] + 0.5 * off_oo;
                }
            for (int64_t a = 0; a < vs; a++)
                for (int64_t b = 0; b < vs; b++) {
                    const double yab = y_pa[s] ? (y_pa[s][(Os + a) * vs + b] + y_pa[s][(Os + b) * vs + a]) : 0.0;
                    const double yabx = y_pa[s] ? (ypax[(Os + a) * vs + b] + ypax[(Os + b) * vs + a]) : 0.0;
                    const double pv = p_vv[s] ? p_vv[s][a * vs + b] : 0.0;
                    double off_vv = 0.0;
                    if (ctx->a_vv[s] && p_vv[s]) {
                        const double *avv_x = ctx->a_vv[s] + x * vs * vs;
                        for (int64_t c = 0; c < vs; c++) {
                            if (c != a && avv_x[a * vs + c] != 0.0)
                                off_vv += avv_x[a * vs + c] * p_vv[s][c * vs + b];
                            if (c != b && avv_x[b * vs + c] != 0.0)
                                off_vv += p_vv[s][a * vs + c] * avv_x[b * vs + c];
                        }
                    }
                    wvv[a * vs + b] = 0.25 * yab + 0.5 * (double)(es[Os + a] + es[Os + b]) * pv;
                    wvvx[a * vs + b] = 0.25 * yabx + 0.5 * (double)(es[Os + a] + es[Os + b]) * pvvx[a * vs + b]
                        + 0.5 * (esx[Os + a] + esx[Os + b]) * pv + 0.5 * off_vv;
                }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const double yia = y_pa[s] ? y_pa[s][i * vs + a] : 0.0;
                    const double yiax = y_pa[s] ? ypax[i * vs + a] : 0.0;
                    double off_ov = 0.0;
                    if (ctx->a_oo[s]) {
                        const double *aoo_x = ctx->a_oo[s] + x * Os * Os;
                        for (int64_t k = 0; k < Os; k++)
                            if (k != i)
                                off_ov += aoo_x[i * Os + k] * z_sol[off[s] + k * vs + a];
                    }
                    wov[i * vs + a] = 0.5 * yia + (double)es[i] * z_sol[off[s] + i * vs + a];
                    wovx[i * vs + a] = 0.5 * yiax + (double)es[i] * z_d[x * dim + off[s] + i * vs + a]
                        + esx[i] * z_sol[off[s] + i * vs + a] + off_ov;
                }
            double *wx = w_mp2_x + x * nn;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, co, Os, woox, Os, 0.0, tmp, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, co, Os, 1.0, wx, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, cxo, Os, woo, Os, 0.0, tmp, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, co, Os, 1.0, wx, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, co, Os, woo, Os, 0.0, tmp, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, cxo, Os, 1.0, wx, n);
            if (vs > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, wvvx, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, wx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cxv, vs, wvv, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, wx, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, wvv, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cxv, vs, 1.0, wx, n);

                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, wovx, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, ov_ao, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, cxo, Os, wov, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, ov_ao, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, wov, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cxv, vs, 1.0, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        wx[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
            gdft_arena_free(am);
        }
        gdft_arena_free(xam);
    }
    mp2_blas_restore(bl, sv_hr3);
    gdft_arena_free(vmk);
    /* Contract 1e and overlap response terms. */
    if (!status) {
        const gdft_mark omk = gdft_arena_mark();
    double *over = gdft_take_zeros((size_t)(nxu * nx) * sizeof(double));
        if (!over)
            status = -1;
        else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, 1.0, p_tot_x_sum, nn, h_d, nn, 0.0, over, nx);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, -1.0, w_mp2_x, nn, nuc->ovlp_d, nn, 1.0, over, nx);
            if (ctx->vxc_exp_d && ctx->fxc_ptot_exp) {
                for (int s = 0; s < ns; s++) {
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        const double *px = p_tot_x_s + (xu * ns + s) * nn;
                        for (int64_t y = 0; y < nx; y++) {
                            const double *vy = ctx->vxc_exp_d + (s * nx + y) * nn;
                            double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                            for (int64_t e = 0; e < nn; e++)
                                acc += px[e] * vy[e];
                            over[xu * nx + y] += acc;
                        }
                    }
                }
                /* Add Tr[D_SCF^x * f_xc^(y)[P_tot]] (for ns==1 d_scf_x_all is total density; for ns==2 recompute per spin or sum) */
                if (ns == 1) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, nn, 1.0, ctx->d_scf_x_all, nn,
                        ctx->fxc_ptot_exp, nn, 1.0, over, nx);
                } else {
                    for (int s = 0; s < ns; s++) {
                        const double *Cs = w->C_f + s * n * nmo;
                        for (int64_t xu = 0; xu < nxu; xu++) {
                            const double *Cxs = cx_all + (xu * ns + s) * n * nmo;
                            const gdft_mark am = gdft_arena_mark();
                            double *co = gdft_take((size_t)(n * O[s]) * sizeof(double));
                            double *cxo = gdft_take((size_t)(n * O[s]) * sizeof(double));
                            double *ds = gdft_take((size_t)nn * sizeof(double));
                            if (O[s] > 0) {
                                for (int64_t mu = 0; mu < n; mu++) {
                                    memcpy(co + mu * O[s], Cs + mu * nmo, (size_t)O[s] * sizeof(double));
                                    memcpy(cxo + mu * O[s], Cxs + mu * nmo, (size_t)O[s] * sizeof(double));
                                }
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O[s], 1.0, cxo, O[s], co, O[s], 0.0, ds, n);
                                for (int64_t y = 0; y < nx; y++) {
                                    const double *fy = ctx->fxc_ptot_exp + (s * nx + y) * nn;
                                    double acc = 0.0;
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
            gdft_arena_free(omk);
        }
    }
    return status;
}

static int mp2_hess_grad_unrel(const mp2_hess_ctx *ctx, double wt, double *grad);
int gdft_mp2_hess_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, double wt, double *hess, double *dipd, double *grad) {
    GDFT_SPAN_FN("drv");
    const double c_os = 1.0, c_ss = 1.0;
    const gdft_mark ctx_mark = gdft_arena_mark();
    if (!w->dfb || w->df.pack || !nuc || !hess)
        return -1;
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    mp2_hess_ctx ctx = {
        .w = w,
        .job = job,
        .m = m,
        .grid = grid,
        .nuc = nuc,
        .bl = job->bl,
        .ci = job->ci,
        .d = df_ri,
        .df_jk = df_jk,
        .df_ri = df_ri,
        .nthreads = job->nthreads,
        .ns = m->nspin,
        .natm = m->natm,
        .n = w->n,
        .nmo = w->nmo,
        .nn = w->n * w->n,
        .nfit = df_ri->nfit,
        .naux = df_ri->mf.naux,
        .nfit_jk = df_jk->nfit,
        .naux_jk = df_jk->mf.naux,
        .nx = 3 * (int64_t)m->natm,
    };
    {
        gdft_pg_orb pgo;
        if (gdft_pg_orbits(m->natm, m->sym_z, m->xyz_f, job->bl, gdft_job_sym_ok(job, m->natm) ? GDFT_PG_TOL : -1.0, &pgo) != 0)
            return -1;
        double *h_u = pgo.nu < m->natm ? gdft_take_zeros((size_t)(pgo.nx_u * 3 * m->natm) * sizeof(double)) : NULL;
        if (pgo.nu < m->natm && !h_u) {
            gdft_pg_orbits_free(&pgo);
            gdft_arena_free(ctx_mark);
            return -1;
        }
        ctx.nu = pgo.nu, ctx.nx_u = pgo.nx_u, ctx.nabel = pgo.nabel;
        ctx.c_os = c_os, ctx.c_ss = c_ss;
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
    {
        size_t per_x_ov = 0;
        for (int s = 0; s < m->nspin; s++)
            if (ctx.o[s] > 0 && ctx.v[s] > 0)
                per_x_ov += (size_t)(ctx.o[s] * ctx.df_ri->mf.naux * ctx.v[s]) * sizeof(double);
        const size_t ov_cap = (ctx.nthreads > 8 ? (size_t)8u : (size_t)1u) << 30;
        int64_t ov_blk = (per_x_ov > 0 && per_x_ov < ov_cap) ? (int64_t)(ov_cap / per_x_ov) : (per_x_ov > 0 ? 1 : ctx.nx_u);
        if (ov_blk < 1)
            ov_blk = 1;
        if (ov_blk > ctx.nx_u)
            ov_blk = ctx.nx_u;
        ctx.ov_blk = ov_blk;
        ctx.stream_ov = (ov_blk < ctx.nx_u) ? 1 : 0;
    }
    if (ctx.o[0] <= 0 && ctx.o[1] <= 0) {
        mp2_hess_ctx_free(&ctx);
        gdft_arena_free(ctx_mark);
        return 0;
    }

    /* Keep BLAS multi-threaded between OpenMP regions; each parallel loop guards BLAS locally. */
    const int sv_bl_entry = ctx.bl->get_threads ? ctx.bl->get_threads() : 0;
    if (ctx.bl->set_threads && ctx.nthreads > 1)
        ctx.bl->set_threads(ctx.nthreads);
    int status = mp2_hess_unrel(&ctx);
    if (!status && grad)
        status = mp2_hess_grad_unrel(&ctx, wt, grad);
    gdft_trc_flush();
    if (!status)
        GDFT_MP2_PROBE("unrel", &ctx);
    if (!status)
        status = mp2_hess_explicit(&ctx);
    gdft_trc_flush();
    gdft_trc_flush();
    if (!status)
        GDFT_MP2_PROBE("explicit", &ctx);
    if (!status)
        status = mp2_hess_resp(&ctx);
    gdft_trc_flush();
    if (!status)
        GDFT_MP2_PROBE("resp", &ctx);
    for (int s = 0; s < 2; s++) {
        gdft_big_free(ctx.b_ov_exp[s]);
        ctx.b_ov_exp[s] = NULL;
    }
    if (!status)
        status = mp2_hess_contract(&ctx, wt, hess, dipd);
    gdft_trc_flush();
    if (!status)
        GDFT_MP2_PROBE("final", &ctx);
    mp2_hess_ctx_free(&ctx);
    gdft_arena_free(ctx_mark);
    if (ctx.bl->set_threads && sv_bl_entry > 0)
        ctx.bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

static int mp2_hess_grad_unrel(const mp2_hess_ctx *ctx, double wt, double *grad) {
    const gdft_mark gmk = gdft_arena_mark();
    GDFT_SPAN_FN("mp2h");
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_cint *ci = job->ci;
    const int nthreads = ctx->nthreads;
    const int64_t n = ctx->n, norb = m->nbas, natm = m->natm;
    double *part = gdft_take_zeros(((size_t)(3 * natm)) * (sizeof(double)));
    if (!part) return -1;
    int status = gdft_grad_1e(job, m, ctx->p_tot_sum, ctx->w_mp2, nthreads, part);
    const int dual_aux = (ctx->df_jk != ctx->df_ri);
    const int n_passes = dual_aux ? 2 : 1;
    for (int pass = 0; pass < n_passes && !status; pass++) {
        const gdft_dfit *d = (pass == 0) ? ctx->df_ri : ctx->df_jk;
        const double *wts = (pass == 0) ? ctx->wts : ctx->wts_jk;
        const double *metric = (pass == 0) ? ctx->metric_d : ctx->metric_d_jk;
        const int64_t naux = d->naux;
        double *schw = gdft_take((size_t)(norb * norb) * sizeof(double));
        double *orb = gdft_take((size_t)(3 * norb) * sizeof(double));
        double *aux = gdft_take((size_t)(3 * (d->nsh - norb)) * sizeof(double));
        double *coeff_zero = gdft_take_zeros(((size_t)naux) * (sizeof(double)));
        double *deriv = gdft_take((size_t)(3 * naux * naux) * sizeof(double));
        double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
        if (!schw || !orb || !aux || !coeff_zero || !deriv || !rows) {
            status = -1;
        } else {
            for (int64_t e = 0; e < norb * norb; e++)
                schw[e] = (double)w->schwarz[e];
            const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
            void *opt = NULL;
            ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, coeff_zero, ctx->p_tot_sum, n,
                schw, 1e-11, orb, aux, (int *)m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            ci->opt_del(&opt);
            gdft_int_mat(ci->iperi2c, 0, w2, deriv, d->offs, aux_sh, aux_sh, 0, 3, naux, naux, (int *)m->atm, m->natm,
                d->bas, d->nsh, d->env, nthreads);
            gdft_metric_grad(deriv, metric, naux, rows, nthreads);
            for (int64_t s = 0; s < d->nsh; s++) {
                const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        part[3 * a + k] -= 2.0 * orb[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux[3 * (s - norb) + k];
                    for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                        tot += rows[3 * p + k];
                    part[3 * a + k] += tot;
                }
            }
        }
    }
    if (!status)
        for (int64_t e = 0; e < 3 * natm; e++)
            grad[e] += wt * part[e];
    gdft_arena_free(gmk);
    return status ? -1 : 0;
}



/* Raw 2e DF gradient from AO fitting weights wts_fit (nfit, n, n) and metric m_fit (nfit, nfit) with scale_m. */
