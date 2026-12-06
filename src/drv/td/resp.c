/* Linear response of a converged closed-shell wave function: the XC kernel on the grid, and the Coulomb, exchange and
 * XC products that excited states and their gradients share. */
#include "gdft_arena.h"
#include "td.h"

enum { XC_CHUNK = 4096,
    RESP_BATCH = 4,
    TK_BATCH = 32 };
/* densities below this carry no weight in the quadrature, and their derivatives overflow single precision */
static const double KERN_CUT = 1e-8;
static const double _TD_COSX_WORK_MIN = 3.0e7;
static const double _TD_RIS_THETA = 0.2;
static const double _TD_RIS_TOL = 1e-11;
static const double _TD_RIS_METRIC_TOL = 1e-10;

/* Pyykko single-bond covalent radii in Angstrom for Z = 1..54 (fallback 1.20 A). */
static double td_ris_cov_bohr(int z) {
    static const double COV_ANG[55] = {
        1.20,
        0.32, 0.46,
        1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,
        1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96,
        1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18,
        1.24, 1.21, 1.21, 1.16, 1.14, 1.17,
        2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28, 1.36,
        1.42, 1.40, 1.40, 1.36, 1.33, 1.31
    };
    const double ang = (z >= 1 && z <= 54) ? COV_ANG[z] : 1.20;
    return ang * BOHR_ANG;
}

void td_kern_free(td_kern *k) {
    free(k->h0);
    memset(k, 0, sizeof(*k));
}

/* one libxc chunk: spin-resolved derivatives summed over the components, point-major in libxc, array-major here */
static int kern_chunk(const gdft_xcfxc *f, int c, int64_t np, const double *rho, const double *sigma, const double *tau,
    double *work, int64_t h0, td_kern *k) {
    double *vpot = work, *vgrad = vpot + 2 * XC_CHUNK, *rr = vgrad + 3 * XC_CHUNK, *rs = rr + 3 * XC_CHUNK;
    double *ss = rs + 6 * XC_CHUNK, *vtau = ss + 6 * XC_CHUNK, *rt = vtau + 2 * XC_CHUNK;
    double *st = rt + 4 * XC_CHUNK, *tt = st + 6 * XC_CHUNK;
    const int mgga = f->kind[c] == GDFT_XC_MGGA;
    const int gga = f->kind[c] == GDFT_XC_GGA || mgga;
    memset(work, 0, (size_t)(35 * XC_CHUNK) * sizeof(double));
    if (mgga) {
        if (gdft_xc_mgga_kernel(f->handle[c], np, rho, sigma, tau, f->vxc[c], f->fxc[c], vpot, vgrad, vtau, rr, rs,
                rt, ss, st, tt))
            return -1;
    } else if (gdft_xc_kernel(f->handle[c], gga, np, rho, gga ? sigma : NULL, f->vxc[c], f->fxc[c], vpot, vgrad, rr,
                   rs, ss))
        return -1;
    const double wt = f->wt[c];
    const struct {
        const double *src;
        double *dst;
        int wide;
    } part[9] = {
        { vgrad, k->h0, 3 },
        { rr, k->rr, 3 },
        { rs, k->rs, 6 },
        { ss, k->ss, 6 },
        { vpot, k->v0, 2 },
        { vtau, k->t0, 2 },
        { rt, k->rt, 4 },
        { st, k->st, 6 },
        { tt, k->tt, 3 },
    };
    for (int t = 0; t < (mgga ? 9 : 5); t++) {
        if (!gga && t != 1 && t != 4)
            continue;
        for (int a = 0; a < part[t].wide; a++) {
            const double *restrict src = part[t].src + a;
            double *restrict dst = part[t].dst + a * k->np + h0;
            const int wide = part[t].wide;
#pragma omp simd
            for (int64_t p = 0; p < np; p++) {
                const double val = src[p * wide];
                const int keep = fabs(val) <= 3.4e38 && rho[2 * p] + rho[2 * p + 1] >= KERN_CUT;
                dst[p] += keep ? wt * val : 0.0;
            }
        }
    }
    return 0;
}

/* kernel at spin densities rho (2, np) and gradients grad (2, 3, np) */
int td_kern_make(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, int nthreads, td_kern *k) {
    return td_kern_make_mgga(f, np, rho, grad, NULL, nthreads, k);
}

int td_kern_make_mgga(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, const double *tau,
    int nthreads, td_kern *k) {
    if (!k->h0) {
        k->h0 = malloc((size_t)(35 * np) * sizeof(double));
        if (!k->h0)
            return -1;
        k->rr = k->h0 + 3 * np, k->rs = k->rr + 3 * np, k->ss = k->rs + 6 * np, k->v0 = k->ss + 6 * np;
        k->t0 = k->v0 + 2 * np, k->rt = k->t0 + 2 * np, k->st = k->rt + 4 * np, k->tt = k->st + 6 * np;
        k->np = np;
    }
    memset(k->h0, 0, (size_t)(35 * np) * sizeof(double));
    const gdft_mark dmark = gdft_arena_mark();
    double *dens = gdft_take((size_t)(5 * np) * sizeof(double));
    int status = !dens;
    double *sigma = status ? NULL : dens + 2 * np;
    if (!status) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && np >= 4096)
        for (int64_t e = 0; e < 2 * np; e++)
            dens[e] = rho[e] > 0.0 ? rho[e] : 0.0;
        static const int SPIN[3][2] = { { 0, 0 }, { 0, 1 }, { 1, 1 } };
        for (int pair = 0; pair < 3; pair++) {
            double *restrict out = sigma + pair * np;
            const double *restrict a0 = grad + (SPIN[pair][0] * 3 + 0) * np;
            const double *restrict b0 = grad + (SPIN[pair][1] * 3 + 0) * np;
            const double *restrict a1 = grad + (SPIN[pair][0] * 3 + 1) * np;
            const double *restrict b1 = grad + (SPIN[pair][1] * 3 + 1) * np;
            const double *restrict a2 = grad + (SPIN[pair][0] * 3 + 2) * np;
            const double *restrict b2 = grad + (SPIN[pair][1] * 3 + 2) * np;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && np >= 4096)
            for (int64_t p = 0; p < np; p++)
                out[p] = a0[p] * b0[p] + a1[p] * b1[p] + a2[p] * b2[p];
        }
    }
    for (int c = 0; c < f->cnt && !status; c++) {
        if (f->kind[c] != GDFT_XC_LDA && f->kind[c] != GDFT_XC_GGA && f->kind[c] != GDFT_XC_MGGA) {
            status = gdft_xc_fxc(f->kind[c], f->wt[c], np, dens, sigma, np, k->v0, k->h0, k->rr, k->rs, k->ss, nthreads);
            continue;
        }
        int c_err = 0;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && np > XC_CHUNK)
        for (int64_t h0 = 0; h0 < np; h0 += XC_CHUNK) {
            const gdft_mark wmark = gdft_arena_mark();
            double *work = gdft_take((size_t)(42 * XC_CHUNK) * sizeof(double));
            if (!work) {
                __atomic_store_n(&c_err, 1, __ATOMIC_RELAXED);
            } else {
                double *pair = work + 35 * XC_CHUNK, *inv = pair + 2 * XC_CHUNK, *tau_c = inv + 3 * XC_CHUNK;
                const int64_t len = np - h0 < XC_CHUNK ? np - h0 : XC_CHUNK;
                for (int64_t p = 0; p < len; p++) {
                    for (int s = 0; s < 2; s++) {
                        pair[2 * p + s] = dens[s * np + h0 + p];
                        tau_c[2 * p + s] = tau ? tau[s * np + h0 + p] : 0.0;
                    }
                    for (int s = 0; s < 3; s++)
                        inv[3 * p + s] = sigma[s * np + h0 + p];
                }
                if (kern_chunk(f, c, len, pair, inv, tau ? tau_c : NULL, work, h0, k) != 0)
                    __atomic_store_n(&c_err, 1, __ATOMIC_RELAXED);
            }
            gdft_arena_free(wmark);
        }
        status = c_err;
    }
    gdft_arena_free(dmark);
    return status ? -1 : 0;
}

int td_kern_dir(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, const double *drho,
    const double *dgrad, int nthreads, const td_kern *k, td_kern *dk) {
    for (int c = 0; c < f->cnt; c++) {
        if (f->kind[c] == GDFT_XC_MGGA)
            return -1;
        const int has_kxc = f->kxc && f->kxc[c];
        const int has_fxc = f->fxc && f->fxc[c];
        if (!has_kxc && !has_fxc)
            return -1;
    }
    dk->h0 = calloc((size_t)(35 * np), sizeof(double));
    if (!dk->h0)
        return -1;
    dk->rr = dk->h0 + 3 * np, dk->rs = dk->rr + 3 * np, dk->ss = dk->rs + 6 * np, dk->v0 = dk->ss + 6 * np;
    dk->t0 = dk->v0 + 2 * np, dk->rt = dk->t0 + 2 * np, dk->st = dk->rt + 4 * np, dk->tt = dk->st + 6 * np;
    dk->np = np;
    static const int SPIN[3][2] = { { 0, 0 }, { 0, 1 }, { 1, 1 } };
    static const int SYM[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
    int status = 0;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int64_t h0 = 0; h0 < np; h0 += XC_CHUNK) {
        const int64_t len = np - h0 < XC_CHUNK ? np - h0 : XC_CHUNK;
        const gdft_mark mark = gdft_arena_mark();
        double *r = gdft_take((size_t)(25 * XC_CHUNK) * sizeof(double)), *dr = r + 2 * XC_CHUNK, *sg = dr + 2 * XC_CHUNK;
        double *ds = sg + 3 * XC_CHUNK, *rr = ds + 3 * XC_CHUNK, *rs = rr + 3 * XC_CHUNK, *ss = rs + 6 * XC_CHUNK;
        for (int64_t p = 0; p < len; p++) {
            const int64_t at = h0 + p;
            for (int s = 0; s < 2; s++) {
                const double val = rho[s * np + at];
                r[2 * p + s] = val > 0.0 ? val : 0.0;
                dr[2 * p + s] = drho[s * np + at];
            }
            for (int q = 0; q < 3; q++) {
                double val = 0.0, dval = 0.0;
                for (int x = 0; x < 3; x++) {
                    const int64_t a = (SPIN[q][0] * 3 + x) * np + at, b = (SPIN[q][1] * 3 + x) * np + at;
                    val += grad[a] * grad[b];
                    dval += dgrad[a] * grad[b] + grad[a] * dgrad[b];
                }
                sg[3 * p + q] = val, ds[3 * p + q] = dval;
            }
        }
        for (int c = 0; c < f->cnt; c++) {
            const int gga = f->kind[c] != GDFT_XC_LDA;
            memset(rs, 0, (size_t)(6 * len) * sizeof(double));
            memset(ss, 0, (size_t)(6 * len) * sizeof(double));
            const int kst = (f->kxc && f->kxc[c])
                ? gdft_xc_kxc_dir(f->handle[c], gga, len, r, sg, dr, ds, f->kxc[c], rr, rs, ss)
                : gdft_xc_kxc_dir_fd(f->handle[c], gga, len, r, sg, dr, ds, f->fxc[c], rr, rs, ss);
            if (kst) {
                __atomic_store_n(&status, 1, __ATOMIC_RELAXED);
                break;
            }
            const struct {
                const double *src;
                double *dst;
                int wide;
            } part[3] = { { rr, dk->rr, 3 }, { rs, dk->rs, 6 }, { ss, dk->ss, 6 } };
            for (int t = 0; t < (gga ? 3 : 1); t++)
                for (int a = 0; a < part[t].wide; a++)
                    for (int64_t p = 0; p < len; p++) {
                        const double val = part[t].src[p * part[t].wide + a];
                        const int keep = fabs(val) <= 3.4e38 && r[2 * p] + r[2 * p + 1] >= KERN_CUT;
                        part[t].dst[a * np + h0 + p] += keep ? f->wt[c] * val : 0.0;
                    }
        }
        for (int64_t p = 0; p < len; p++) {
            const int64_t at = h0 + p;
            if (!(r[2 * p] + r[2 * p + 1] >= KERN_CUT))
                continue;
            for (int s = 0; s < 3; s++) {
                double val = k->rs[s * np + at] * dr[2 * p] + k->rs[(3 + s) * np + at] * dr[2 * p + 1];
                for (int t = 0; t < 3; t++)
                    val += k->ss[SYM[s][t] * np + at] * ds[3 * p + t];
                dk->h0[s * np + at] = val;
            }
        }
        gdft_arena_free(mark);
    }
    return status ? -1 : 0;
}

/* map (nin nc, nin nc, np) from a change of (density, gradient) of every spin to (potential, vector), read off unit
 * changes; one spin (nin 1) changes beta = sign * alpha */
int td_kern_map(const td_kern *k, const double *ground, int64_t np, int64_t nc, int nin, double sign, int nthreads,
    double *map) {
    const int64_t dim = nin * nc;
    if (nc == 1) {
        for (int64_t p = 0; p < np && nin == 1; p++)
            map[p] = k->rr[p] + sign * k->rr[np + p];
        for (int s = 0; s < 2 && nin == 2; s++)
            for (int t = 0; t < 2; t++)
                memcpy(map + (s * 2 + t) * np, k->rr + (s + t) * np, (size_t)np * sizeof(double));
        return 0;
    }
    const gdft_mark umark = gdft_arena_mark();
    double *unit = gdft_take_zeros((size_t)(8 * nin * dim * np) * sizeof(double));
    if (!unit) {
        gdft_arena_free(umark);
        return -1;
    }
    double *rho = unit, *grad = rho + nin * dim * np, *vpot = grad + 3 * nin * dim * np, *vec = vpot + nin * dim * np;
    for (int64_t j = 0; j < dim; j++) {
        const int64_t t = j / nc, q = j % nc;
        if (q < 4) {
            double *one = q ? grad + ((t * dim + j) * 3 + q - 1) * np : rho + (t * dim + j) * np;
            for (int64_t p = 0; p < np; p++)
                one[p] = 1.0;
        }
    }
    gdft_xc_rvec(k->h0, k->rr, k->rs, k->ss, ground, nin, dim, np, sign, rho, grad, nthreads, vpot, vec);
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && np >= 4096)
    for (int64_t u = 0; u < dim; u++)
        for (int64_t j = 0; j < dim; j++) {
            const int64_t uc = u % nc, jc = j % nc, s = u / nc, t = j / nc;
            double *dst = map + (u * dim + j) * np;
            if (uc < 4 && jc < 4) {
                const int64_t at = s * dim + j;
                const double *src = uc ? vec + (at * 3 + uc - 1) * np : vpot + at * np;
                memcpy(dst, src, (size_t)np * sizeof(double));
            } else if (nc == 5) {
                memset(dst, 0, (size_t)np * sizeof(double));
                const double bfac = nin == 1 ? sign : 0.0;
                if (uc == 4 && jc == 4) {
                    const double *t_st = k->tt + (s + t) * np;
                    const double *t_sb = bfac != 0.0 ? k->tt + (s + 1) * np : NULL;
                    for (int64_t p = 0; p < np; p++)
                        dst[p] = t_st[p] + (t_sb ? bfac * t_sb[p] : 0.0);
                } else if (uc == 4 && jc == 0) {
                    const double *r_ts = k->rt + (t * 2 + s) * np;
                    const double *r_bs = bfac != 0.0 ? k->rt + (1 * 2 + s) * np : NULL;
                    for (int64_t p = 0; p < np; p++)
                        dst[p] = r_ts[p] + (r_bs ? bfac * r_bs[p] : 0.0);
                } else if (uc == 0 && jc == 4) {
                    const double *r_st = k->rt + (s * 2 + t) * np;
                    const double *r_sb = bfac != 0.0 ? k->rt + (s * 2 + 1) * np : NULL;
                    for (int64_t p = 0; p < np; p++)
                        dst[p] = r_st[p] + (r_sb ? bfac * r_sb[p] : 0.0);
                } else if (uc == 4 && jc >= 1 && jc <= 3) {
                    const int x = (int)(jc - 1);
                    const double *ga = ground + (t * 3 + x) * np, *gb = ground + ((1 - t) * 3 + x) * np;
                    const double *st_ss = k->st + ((2 * t) * 2 + s) * np;
                    const double *st_ab = k->st + (1 * 2 + s) * np;
                    if (bfac == 0.0) {
                        for (int64_t p = 0; p < np; p++)
                            dst[p] = 2.0 * st_ss[p] * ga[p] + st_ab[p] * gb[p];
                    } else {
                        const double *st_bb = k->st + (2 * 2 + s) * np;
                        for (int64_t p = 0; p < np; p++)
                            dst[p] = (2.0 * st_ss[p] + bfac * st_ab[p]) * ga[p]
                                + (st_ab[p] + bfac * 2.0 * st_bb[p]) * gb[p];
                    }
                } else if (uc >= 1 && uc <= 3 && jc == 4) {
                    const int x = (int)(uc - 1);
                    const double *ga = ground + (s * 3 + x) * np, *gb = ground + ((1 - s) * 3 + x) * np;
                    const double *st_ss = k->st + ((2 * s) * 2 + t) * np;
                    const double *st_ab = k->st + (1 * 2 + t) * np;
                    if (bfac == 0.0) {
                        for (int64_t p = 0; p < np; p++)
                            dst[p] = 2.0 * st_ss[p] * ga[p] + st_ab[p] * gb[p];
                    } else {
                        const double *st_sb = k->st + ((2 * s) * 2 + 1) * np;
                        const double *st_abb = k->st + (1 * 2 + 1) * np;
                        for (int64_t p = 0; p < np; p++)
                            dst[p] = 2.0 * (st_ss[p] + bfac * st_sb[p]) * ga[p]
                                + (st_ab[p] + bfac * st_abb[p]) * gb[p];
                    }
                }
            }
        }
    gdft_arena_free(umark);
    return 0;
}

static int kernel_setup(td_op *op) {
    const int64_t np = op->grid->xc_grid.blks[op->grid->xc_grid.nblk];
    op->np = np, op->nc = op->job->func->level == 2 ? 5 : (op->job->func->level ? 4 : 1);
    const gdft_mark kmark = gdft_arena_mark();
    double *fields = gdft_take((size_t)(5 * np) * sizeof(double));
    op->tau = op->job->func->level == 2 ? calloc((size_t)(2 * np), sizeof(double)) : NULL;
    op->ground = calloc((size_t)(6 * np), sizeof(double));
    op->rho = calloc((size_t)(2 * np), sizeof(double));
    op->map[0] = malloc((size_t)(np * op->nc * op->nc) * sizeof(double));
    op->map[1] = malloc((size_t)(np * op->nc * op->nc) * sizeof(double));
    int status = !fields || (op->job->func->level == 2 && !op->tau) || !op->ground || !op->rho || !op->map[0] || !op->map[1];
    if (!status)
        status = gdft_xc_dens(&op->m->xc_basis, &op->grid->xc_grid, op->job->bl, 1, op->job->func->level, op->w->D_f,
            op->nthreads, fields);
    if (!status) {
        for (int s = 0; s < 2; s++)
            for (int64_t p = 0; p < np; p++) {
                op->rho[s * np + p] = 0.5 * fields[p];
                if (op->tau)
                    op->tau[s * np + p] = 0.5 * fields[4 * np + p];
                for (int x = 0; x < 3 && op->nc > 1; x++)
                    op->ground[(s * 3 + x) * np + p] = 0.5 * fields[(1 + x) * np + p];
            }
        status = td_kern_make_mgga(&op->job->func->fxc, np, op->rho, op->ground, op->tau, op->nthreads, &op->kern);
    }
    for (int t = 0; t < 2 && !status; t++)
        status = td_kern_map(&op->kern, op->ground, np, op->nc, 1, t ? -1.0 : 1.0, op->nthreads, op->map[t]);
    gdft_arena_free(kmark);
    return status ? -1 : 0;
}

void td_op_free(td_op *op) {
    td_sym_free(&op->sym_blk);
    if (op->use_cosx) {
        gdft_cosx_free(&op->cosx);
        gdft_grid_free(&op->cosx_grid);
    }
    td_kern_free(&op->kern);
    free(op->ground), free(op->rho), free(op->tau), free(op->map[0]), free(op->map[1]);
    free(op->occ), free(op->virt), free(op->gaps), free(op->left), free(op->right), free(op->sym), free(op->coul);
    free(op->ex), free(op->tmp), free(op->xcout), free(op->mo);
    gdft_big_free(op->b_oo), gdft_big_free(op->b_ov);
    gdft_big_free(op->ris_boo), gdft_big_free(op->ris_bov), gdft_big_free(op->ris_bvv);
    memset(op, 0, sizeof(*op));
}

int td_op_init_ris(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t cap, int64_t nfrozen) {
    GDFT_SPAN_FN("excited");
    memset(op, 0, sizeof(*op));
    op->w = w, op->job = job, op->m = m, op->nthreads = job->nthreads, op->cap = cap, op->is_ris = 1;
    const int64_t n = w->n, o = m->nocc - nfrozen, v = w->nmo - m->nocc, dim = o * v;
    op->n = n, op->o = o, op->v = v, op->hyb = (double)job->func->hyb_x, op->hyb_lr = (double)job->func->hyb_lr;
    if (o <= 0 || v <= 0 || !job->ci || !job->ci->eri2c || !job->ci->eri3c || !w->schwarz)
        return -1;
    op->occ = malloc((size_t)(n * o) * sizeof(double));
    op->virt = malloc((size_t)(n * v) * sizeof(double));
    op->gaps = malloc((size_t)dim * sizeof(double));
    if (!op->occ || !op->virt || !op->gaps)
        return -1;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t i = 0; i < o; i++)
            op->occ[r * o + i] = w->C_f[r * w->nmo + nfrozen + i];
        for (int64_t a = 0; a < v; a++)
            op->virt[r * v + a] = w->C_f[r * w->nmo + m->nocc + a];
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            op->gaps[i * v + a] = (double)(w->eps[m->nocc + a] - w->eps[nfrozen + i]);
    td_sym_setup(op, nfrozen, job->root == 0, &op->sym_blk);
    /* Build minimal 1 s-Gaussian per atom auxiliary basis with alpha_A = theta / R_A^2. */
    int64_t env_len = PTR_ENV_START;
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len)
            env_len = end;
    }
    const int64_t nsh = m->nbas + m->natm;
    const gdft_mark rismark = gdft_arena_mark();
    double *env = gdft_take_zeros((size_t)(env_len + 2 * m->natm) * sizeof(double));
    int *bas = gdft_take_zeros((size_t)(nsh * BAS_SLOTS) * sizeof(int));
    int64_t *offs = gdft_take_zeros((size_t)(nsh + 1) * sizeof(int64_t));
    if (!env || !bas || !offs) {
        gdft_arena_free(rismark);
        return -1;
    }
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    for (int a = 0; a < m->natm; a++) {
        const int64_t sh = m->nbas + a;
        const double r_bohr = td_ris_cov_bohr(m->z[a]);
        const double alpha = _TD_RIS_THETA / (r_bohr * r_bohr);
        int *b = bas + sh * BAS_SLOTS;
        b[ATOM_OF] = a;
        b[ANG_OF] = 0;
        b[NPRIM_OF] = 1;
        b[NCTR_OF] = 1;
        b[PTR_EXP] = (int)env_len;
        env[env_len++] = alpha;
        b[PTR_COEFF] = (int)env_len;
        env[env_len++] = 1.0;
        offs[sh + 1] = offs[sh] + 1;
    }
    const gdft_cint *ci = job->ci;
    void *opt = NULL;
    ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, nsh, env);
    gdft_metfac mf = { 0 };
    double *store = NULL;
    const int64_t kept = gdft_df_make(job->bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
        w->schwarz, _TD_RIS_TOL, _TD_RIS_METRIC_TOL, (int *)m->atm, m->natm, bas, nsh, env, 0, &mf, &store, op->nthreads);
    ci->opt_del(&opt);
    gdft_arena_free(rismark);
    gdft_metfac_free(&mf);
    if (kept <= 0 || !store) {
        gdft_big_free(store);
        return -1;
    }
    op->ris_nfit = kept;
    op->ris_bov = gdft_big_alloc((size_t)(kept * o * v) * sizeof(double));
    if (op->hyb != 0.0) {
        op->ris_boo = gdft_big_alloc((size_t)(kept * o * o) * sizeof(double));
        op->ris_bvv = gdft_big_alloc((size_t)(kept * v * v) * sizeof(double));
    }
    int status = !op->ris_bov || (op->hyb != 0.0 && (!op->ris_boo || !op->ris_bvv));
    if (!status)
        status = gdft_mo_facs(job->bl, kept, n, o, v, op->nthreads, store, op->occ, op->virt,
            op->ris_boo, op->ris_bov, op->ris_bvv);
    gdft_big_free(store);
    return status ? -1 : 0;
}

int td_op_init_window(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t cap, int64_t occ_lo, int64_t occ_hi) {
    GDFT_SPAN_FN("excited");
    memset(op, 0, sizeof(*op));
    if (occ_lo < 0 || occ_hi > m->nocc || occ_hi <= occ_lo)
        return -1;
    op->w = w, op->job = job, op->m = m, op->grid = grid, op->nthreads = job->nthreads, op->cap = cap;
    op->noneq = job->td_noneq;
    op->core = occ_lo;
    const int64_t n = w->n, o = occ_hi - occ_lo, v = w->nmo - m->nocc, nn = n * n, dim = o * v;
    op->n = n, op->o = o, op->v = v, op->hyb = (double)job->func->hyb_x, op->hyb_lr = (double)job->func->hyb_lr;
    op->occ = malloc((size_t)(n * o) * sizeof(double));
    op->virt = malloc((size_t)(n * v) * sizeof(double));
    op->gaps = malloc((size_t)dim * sizeof(double));
    op->left = malloc((size_t)(cap * o * n) * sizeof(double));
    op->right = malloc((size_t)(cap * n * o) * sizeof(double));
    op->sym = malloc((size_t)(cap * nn) * sizeof(double));
    op->coul = malloc((size_t)(cap * nn) * sizeof(double));
    op->ex = malloc((size_t)(2 * cap * nn) * sizeof(double));
    op->tmp = malloc((size_t)(2 * nn) * sizeof(double));
    op->xcout = malloc((size_t)(cap * o * n) * sizeof(double));
    op->mo = malloc((size_t)(4 * cap * dim) * sizeof(double));
    if (!op->occ || !op->virt || !op->gaps || !op->left || !op->right || !op->sym || !op->coul || !op->ex || !op->tmp || !op->xcout || !op->mo)
        return -1;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t i = 0; i < o; i++)
            op->occ[r * o + i] = w->C_f[r * w->nmo + occ_lo + i];
        for (int64_t a = 0; a < v; a++)
            op->virt[r * v + a] = w->C_f[r * w->nmo + m->nocc + a];
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            op->gaps[i * v + a] = (double)(w->eps[m->nocc + a] - w->eps[occ_lo + i]);
    if (occ_hi == m->nocc)
        td_sym_setup(op, occ_lo, job->root == 0, &op->sym_blk);
    const int64_t nfit = w->dfb ? w->df.mf.nfit : 0;
    const char *cosx_env = getenv("GDFT_TD_COSX");
    const int env_cosx = cosx_env && cosx_env[0] == '1';
    const int env_nocosx = cosx_env && cosx_env[0] == '0';
    const double dfk_work = (double)n * (double)n * (double)(o > 0 ? o : 1);
    const int want_cosx = !env_nocosx && !job->ref && w->dfb && !w->df.pack && op->hyb != 0.0 && op->hyb_lr == 0.0
        && w->schwarz && job->ci && job->ci->ovlp && (env_cosx || dfk_work >= _TD_COSX_WORK_MIN);
    const size_t bov_bytes = (size_t)nfit * (size_t)o * (size_t)v * sizeof(double);
    const size_t bov_cap = want_cosx ? (size_t)1024u * 1024u * 1024u : (size_t)512u * 1024u * 1024u;
    if (want_cosx && nfit > 0 && o > 0 && v > 0 && bov_bytes <= bov_cap) {
        double *ovlp_d = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, op->nthreads);
        if (ovlp_d) {
            gdft_grid_cosx_init(&op->cosx_grid, m, op->nthreads);
            if (gdft_cosx_init(&op->cosx, job->bl, job->ci, &m->xc_basis, &op->cosx_grid.xc_grid,
                    m->atm, m->natm, m->bas, m->nbas, m->env, m->ao_offs, w->schwarz, ovlp_d,
                    op->nthreads, gdft_cosx_pair_tol(job)) == 0) {
                op->use_cosx = 1;
            } else {
                gdft_grid_free(&op->cosx_grid);
            }
            free(ovlp_d);
        }
    }
    if (op->hyb != 0.0 && nfit > 0 && o > 0 && v > 0 && !w->df.pack && bov_bytes <= bov_cap) {
        op->b_oo = op->use_cosx ? NULL : gdft_big_alloc((size_t)nfit * (size_t)o * (size_t)o * sizeof(double));
        op->b_ov = gdft_big_alloc(bov_bytes);
        if ((op->use_cosx || op->b_oo) && op->b_ov) {
            const gdft_blas *bl = job->bl;
            const int nth = op->nthreads;
            const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
            if (nth > 1 && bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit > 1)
            {
                const gdft_mark pm = gdft_arena_mark();
                double *half = gdft_take((size_t)(n * o) * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t q = 0; q < nfit; q++) {
                    bl->dgemm(101, 111, 111, n, o, n, 1.0, w->dfb + q * nn, n, op->occ, o, 0.0, half, o);
                    if (op->b_oo)
                        bl->dgemm(101, 112, 111, o, o, n, 1.0, op->occ, o, half, o, 0.0, op->b_oo + q * o * o, o);
                    bl->dgemm(101, 112, 111, o, v, n, 1.0, half, o, op->virt, v, 0.0, op->b_ov + q * o * v, v);
                }
                gdft_arena_free(pm);
            }
            if (nth > 1 && bl->set_threads && sv > 0)
                bl->set_threads(sv);
        } else {
            gdft_big_free(op->b_oo), gdft_big_free(op->b_ov);
            op->b_oo = NULL, op->b_ov = NULL;
            if (op->use_cosx) {
                gdft_cosx_free(&op->cosx);
                gdft_grid_free(&op->cosx_grid);
                op->use_cosx = 0;
            }
        }
    }
    return job->func->is_dft ? kernel_setup(op) : 0;
}

int td_op_init(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t cap, int64_t nfrozen) {
    return td_op_init_window(op, w, job, m, grid, cap, nfrozen, m->nocc);
}

/* MO-hybrid DF exchange response for TD-DFT/TDA: computes dir = hyb * C_o^T K[D] C_v and
 * (when paired) tr = hyb * C_o^T K[D]^T C_v directly using precomputed b_oo and b_ov. */
static int td_ex_mo(const td_op *op, int64_t len, const double *x, int paired, double *dir, double *tr) {
    const gdft_blas *bl = op->job->bl;
    const gdft_wfn *w = op->w;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v;
    const int64_t nfit = w->df.mf.nfit, lo = len * o, lon = lo * n, lod = len * dim;
    const int nth = op->nthreads > 1 ? op->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *v_parts = gdft_take_zeros((size_t)nth * (size_t)lon * sizeof(double));
    double *t2_parts = paired ? gdft_take_zeros((size_t)nth * (size_t)lod * sizeof(double)) : NULL;
    if (!v_parts || (paired && !t2_parts)) {
        gdft_arena_free(am);
        return -1;
    }
    const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit > 1)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *w_blk = gdft_take((size_t)lon * sizeof(double));
        double *m_blk = paired ? gdft_take((size_t)(o * lo) * sizeof(double)) : NULL;
        double *v_loc = v_parts + (size_t)tid * (size_t)lon;
        double *t2_loc = paired ? t2_parts + (size_t)tid * (size_t)lod : NULL;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            const double *boo_q = op->b_oo + q * o * o;
            for (int64_t c = 0; c < len; c++)
                bl->dgemm(101, 111, 111, o, n, o, 1.0, boo_q, o, op->left + c * o * n, n, 0.0, w_blk + c * o * n, n);
            bl->dgemm(101, 111, 111, lo, n, n, 1.0, w_blk, n, w->dfb + q * nn, n, 1.0, v_loc, n);
            if (paired) {
                const double *bov_q = op->b_ov + q * o * v;
                bl->dgemm(101, 111, 112, o, lo, v, 1.0, bov_q, v, x, v, 0.0, m_blk, lo);
                for (int64_t c = 0; c < len; c++)
                    bl->dgemm(101, 111, 111, o, v, o, 1.0, m_blk + c * o, lo, bov_q, v, 1.0, t2_loc + c * dim, v);
            }
        }
        gdft_arena_free(tm);
    }
    if (nth > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && lon >= 4096)
    for (int64_t e = 0; e < lon; e++) {
        double acc = v_parts[e];
        for (int t_i = 1; t_i < nth; t_i++)
            acc += v_parts[(size_t)t_i * (size_t)lon + e];
        v_parts[e] = acc;
    }
    bl->dgemm(101, 111, 111, lo, v, n, op->hyb, v_parts, n, op->virt, v, 1.0, dir, v);
    if (paired) {
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && lod >= 4096)
        for (int64_t e = 0; e < lod; e++) {
            double acc = t2_parts[e];
            for (int t_i = 1; t_i < nth; t_i++)
                acc += t2_parts[(size_t)t_i * (size_t)lod + e];
            tr[e] += op->hyb * acc;
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Transposed MO-basis exchange tr = hyb * C_o^T K[P]^T C_v in O(nfit * len * o^2 * v) using op->b_ov. */
static int td_ex_tr_mo(const td_op *op, int64_t len, const double *x, double *tr) {
    const gdft_blas *bl = op->job->bl;
    const int64_t o = op->o, v = op->v, dim = o * v;
    const int64_t nfit = op->w->df.mf.nfit, lo = len * o, lod = len * dim;
    const int nth = op->nthreads > 1 ? op->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *t2_parts = gdft_take_zeros((size_t)nth * (size_t)lod * sizeof(double));
    if (!t2_parts) {
        gdft_arena_free(am);
        return -1;
    }
    const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit > 1)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *m_blk = gdft_take((size_t)(o * lo) * sizeof(double));
        double *t2_loc = t2_parts + (size_t)tid * (size_t)lod;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            const double *bov_q = op->b_ov + q * o * v;
            bl->dgemm(101, 111, 112, o, lo, v, 1.0, bov_q, v, x, v, 0.0, m_blk, lo);
            for (int64_t c = 0; c < len; c++)
                bl->dgemm(101, 111, 111, o, v, o, 1.0, m_blk + c * o, lo, bov_q, v, 1.0, t2_loc + c * dim, v);
        }
        gdft_arena_free(tm);
    }
    if (nth > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && lod >= 4096)
    for (int64_t e = 0; e < lod; e++) {
        double acc = t2_parts[e];
        for (int t_i = 1; t_i < nth; t_i++)
            acc += t2_parts[(size_t)t_i * (size_t)lod + e];
        tr[e] = op->hyb * acc;
    }
    gdft_arena_free(am);
    return 0;
}

/* out (o, v) = C_o^T M C_v, or with the transpose of M, for a double AO matrix */
static void ao_to_mo(const td_op *op, const double *mat, int trans, double *out) {
    const gdft_blas *bl = op->job->bl;
    const int64_t n = op->n, o = op->o, v = op->v;
    double *wide = op->tmp, *half = op->tmp + n * n;
    for (int64_t e = 0; e < n * n; e++)
        wide[e] = (double)mat[e];
    bl->dgemm(101, trans ? 112 : 111, 111, n, v, n, 1.0, wide, n, op->virt, v, 0.0, half, v);
    bl->dgemm(101, 112, 111, o, v, n, 1.0, op->occ, o, half, v, 0.0, out, v);
}

/* J of the symmetric parts into op->coul and K of the products (left = C_occ, right) into op->ex */
static int two_elec(td_op *op, int64_t cnt, int with_j, int with_k) {
    const gdft_wfn *w = op->w;
    const gdft_blas *bl = op->job->bl;
    const int64_t n = op->n, o = op->o, nn = n * n;
    if (!w->dfb) {
        /* the reference backend takes the products themselves: J(sym), K(tr), K(tr^T) */
        const gdft_mark refmark = gdft_arena_mark();
        double *jk = gdft_take((size_t)(3 * cnt * nn) * sizeof(double));
        double *tr = gdft_take((size_t)(2 * cnt * nn) * sizeof(double));
        if (!jk || !tr) {
            gdft_arena_free(refmark);
            return -1;
        }
        for (int64_t c = 0; c < cnt; c++) {
            bl->dgemm(101, 111, 111, n, n, o, 1.0, op->occ, o, op->left + c * o * n, n, 0.0, op->tmp, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    tr[c * nn + i * n + j] = tr[(cnt + c) * nn + j * n + i] = op->tmp[i * n + j];
        }
        op->job->ref->resp(w->ref, op->sym, tr, tr + cnt * nn, cnt, with_k, jk);
        memcpy(op->coul, jk, (size_t)(cnt * nn) * sizeof(double));
        if (with_k)
            for (int64_t e = 0; e < cnt * nn; e++)
                op->ex[e] = (double)op->hyb * jk[cnt * nn + e];
        gdft_arena_free(refmark);
        return 0;
    }
    if (with_j)
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, op->sym, cnt, NULL, op->coul, op->nthreads);
    if (with_j && w->solv && gdft_solv_resp(w->solv, op->m, cnt, op->sym, op->coul, op->noneq && !op->static_resp))
        return -1;
    if (with_k) {
        const int has_lr = op->hyb_lr != 0.0 && w->df_lr.store != NULL;
        const int use_cosx_k = op->use_cosx && op->hyb != 0.0;
        const int use_mo_k = !use_cosx_k && op->hyb != 0.0 && op->b_oo != NULL && op->b_ov != NULL;
        if (use_cosx_k) {
            if (gdft_cosx_tk_batch(&op->cosx, bl, op->job->ci, &op->cosx_grid.xc_grid, op->m->atm, op->m->natm,
                    op->m->bas, op->m->nbas, op->m->env, op->m->env_len, op->sym, cnt, 1, op->nthreads, op->ex))
                return -1;
            for (int64_t e = 0; e < cnt * nn; e++)
                op->ex[e] *= op->hyb;
        } else if (op->hyb != 0.0 && !use_mo_k) {
            if (gdft_df_tk(bl, w->dfb, w->df.nfit, n, op->occ, o, op->right, cnt, TK_BATCH, op->ex, op->nthreads))
                return -1;
            for (int64_t e = 0; e < cnt * nn; e++)
                op->ex[e] *= (double)op->hyb;
        } else if (has_lr) {
            memset(op->ex, 0, (size_t)(cnt * nn) * sizeof(double));
        }
        if (has_lr) {
            const gdft_mark lrm = gdft_arena_mark();
            double *ex_lr = gdft_take((size_t)(cnt * nn) * sizeof(double));
            if (!ex_lr || gdft_df_tk(bl, w->df_lr.store, w->df_lr.nfit, n, op->occ, o, op->right, cnt, TK_BATCH, ex_lr, op->nthreads)) {
                gdft_arena_free(lrm);
                return -1;
            }
            for (int64_t e = 0; e < cnt * nn; e++)
                op->ex[e] += (double)op->hyb_lr * ex_lr[e];
            gdft_arena_free(lrm);
        }
    }
    return 0;
}

/* sigma vectors of cnt trial vectors: sum = (A+B) x and diff = (A-B) x for the paired problem, sum = A x otherwise */
int td_apply(td_op *op, int64_t cnt, const double *vecs, int triplet, int paired, double *sum, double *diff) {
    if (op->is_ris)
        return gdft_ris_apply(op->job->bl, op->ris_nfit, op->o, op->v, cnt, triplet, paired,
            op->nthreads, op->hyb, op->gaps, op->ris_boo, op->ris_bov, op->ris_bvv, vecs, sum, diff);
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("count", cnt);
    const gdft_blas *bl = op->job->bl;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v;
    const int with_j = !triplet, with_k = op->hyb != 0.0 || (op->hyb_lr != 0.0 && op->w->df_lr.store != NULL), with_xc = op->job->func->is_dft;
    double *coul = op->mo, *dir = coul + op->cap * dim, *tr = dir + op->cap * dim, *xc = tr + op->cap * dim;
    for (int64_t first = 0; first < cnt; first += op->cap) {
        const int64_t len = cnt - first < op->cap ? cnt - first : op->cap;
        const double *x = vecs + first * dim;
        /* left = X C_virt^T (o, n) and right = left^T (n, o) — avoids len redundant n*o*v sgemms! */
        bl->dgemm(101, 111, 112, len * o, n, v, 1.0, x, v, op->virt, v, 0.0, op->left, n);
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && len > 1)
        for (int64_t c = 0; c < len; c++) {
            const double *restrict lc = op->left + c * o * n;
            double *restrict rc = op->right + c * n * o;
            for (int64_t r = 0; r < n; r++)
                for (int64_t i = 0; i < o; i++)
                    rc[r * o + i] = lc[i * n + r];
        }
        if (with_j || (with_k && op->use_cosx) || !op->w->dfb) {
            const int par_c = op->nthreads > 1 && len > 1;
            const int sv_c = (par_c && bl->get_threads) ? bl->get_threads() : 0;
            if (par_c && bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (par_c)
            for (int64_t c = 0; c < len; c++) {
                const gdft_mark cm = gdft_arena_mark();
                double *tmp_c = gdft_take((size_t)nn * sizeof(double));
                bl->dgemm(101, 111, 111, n, n, o, 1.0, op->occ, o, op->left + c * o * n, n, 0.0, tmp_c, n);
                double *restrict sc = op->sym + c * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        sc[a * n + b] = 0.5 * ((double)tmp_c[a * n + b] + (double)tmp_c[b * n + a]);
                gdft_arena_free(cm);
            }
            if (par_c && bl->set_threads && sv_c > 0)
                bl->set_threads(sv_c);
        }
        if ((with_j || with_k) && two_elec(op, len, with_j, with_k))
            return -1;
        const int ao_xc = with_xc && with_j && !triplet;
        if (with_xc && !ao_xc) {
            const double *occ[1] = { op->occ }, *left[1] = { op->left };
            double *out[1] = { op->xcout };
            const int64_t no[1] = { o };
            if (gdft_xc_resp(&op->m->xc_basis, &op->grid->xc_grid, bl, op->job->func->level, 1, occ, no, len, left,
                    op->map[triplet], op->nthreads, RESP_BATCH, out))
                return -1;
            bl->dgemm(101, 111, 111, len * o, v, n, 1.0, op->xcout, n, op->virt, v, 0.0, xc, v);
        } else if (ao_xc) {
            const gdft_mark tmark = gdft_arena_mark();
            double *xcao = gdft_take((size_t)(len * nn) * sizeof(double));
            if (gdft_xc_resp_ao(&op->m->xc_basis, &op->grid->xc_grid, bl, op->job->func->level, 1, len, op->sym,
                    op->map[triplet], op->nthreads, RESP_BATCH, xcao)) {
                gdft_arena_free(tmark);
                return -1;
            }
            for (int64_t e = 0; e < len * nn; e++)
                op->coul[e] += 0.5 * xcao[e];
            gdft_arena_free(tmark);
        }
        const int use_cosx_k = with_k && op->use_cosx && op->hyb != 0.0;
        const int use_mo_k = with_k && !use_cosx_k && op->w->dfb && op->hyb != 0.0 && op->b_oo != NULL && op->b_ov != NULL;
        const int has_lr_k = with_k && op->w->dfb && op->hyb_lr != 0.0 && op->w->df_lr.store != NULL;
        const int has_ao_k = with_k && !use_cosx_k && (!use_mo_k || has_lr_k);
        for (int64_t c = 0; c < len; c++) {
            if (with_j)
                ao_to_mo(op, op->coul + c * nn, 0, coul + c * dim);
            if (use_cosx_k) {
                ao_to_mo(op, op->ex + c * nn, 0, dir + c * dim);
            } else if (has_ao_k) {
                ao_to_mo(op, op->ex + c * nn, 0, dir + c * dim);
                if (paired)
                    ao_to_mo(op, op->ex + c * nn, 1, tr + c * dim);
            } else if (use_mo_k) {
                memset(dir + c * dim, 0, (size_t)dim * sizeof(double));
                if (paired)
                    memset(tr + c * dim, 0, (size_t)dim * sizeof(double));
            }
        }
        if (use_cosx_k) {
            if (paired && !diff) {
                memcpy(tr, dir, (size_t)(len * dim) * sizeof(double));
            } else {
                if (td_ex_tr_mo(op, len, x, tr))
                    return -1;
                const int64_t tot = len * dim;
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && tot >= 4096)
                for (int64_t e = 0; e < tot; e++)
                    dir[e] = 2.0 * dir[e] - tr[e];
            }
        } else if (use_mo_k && td_ex_mo(op, len, x, paired, dir, tr))
            return -1;
        const double cx = with_k ? 1.0 : 0.0, *j = with_j ? coul : NULL, *k = with_k ? dir : NULL, *kt = with_k ? tr : NULL;
        const double *f = (with_xc && !ao_xc) ? xc : NULL;
        if (!paired) {
            gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 2.0, j, -cx, k, 0.0, NULL, 1.0, f, sum + first * dim);
        } else {
            gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 4.0, j, -cx, k, -cx, kt, 2.0, f, sum + first * dim);
            if (diff)
                gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 0.0, NULL, -cx, k, cx, kt, 0.0, NULL,
                    diff + first * dim);
        }
    }
    return 0;
}
