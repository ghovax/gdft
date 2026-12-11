#include "shells.h"
#include "gdft_parallel.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include "gdft/gdft_fmm.h"
#include "gdft/gdft_fit.h"
#include "cint3c_tbl.h"
#include <math.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include "../../include/gdft/gdft_trc.h"

/* Helpers of the point-grid and Gaussian-charge potential drivers (int1e_grids family). The libcint grid blocks
 * are laid out with the grid index fastest, so every contraction is vectorized over points. */
#ifndef GDFT_GRIDS_H
#define GDFT_GRIDS_H

/* Workspace of a grid integral over the widest point range, over diagonal shell pairs. */
static inline int64_t grid_work(int64_t fn, int64_t pts, double *params, TABLES) {
    (void)env;
    int64_t max = 1;
    for (int64_t s = 0; s < nbas; s++) {
        int shs[4] = { (int)s, (int)s, 0, (int)pts };
        const int64_t required = INTG(fn, NULL, shs, params, 0, NULL);
        if (required > max)
            max = required;
    }
    return max;
}

/* Widest point range of blocks (count, 3) rows of (start, stop, group). */
static inline int64_t maxblk(const int64_t *blks, int64_t nblk) {
    int64_t widest = 1;
    for (int64_t b = 0; b < nblk; b++)
        if (blks[3 * b + 1] - blks[3 * b] > widest)
            widest = blks[3 * b + 1] - blks[3 * b];
    return widest;
}

#endif

/* First and second nuclear derivatives of surface-charge potentials. */

/* electronic (atoms, 3, total_points) and operators (atoms, 3, n, n) */
void gdft_q_deriv1(int64_t fn, int64_t opt, double *elec, double *ops,
    const int64_t *offs, const int64_t *sh_atm, const int64_t *own_at,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs,
    const int64_t *blks, int64_t nblk, double *grp, int64_t len,
    const double *dens, const double *chgs, int64_t n, int64_t npt,
    int64_t atoms, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), widest = maxblk(blks, nblk);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t wid1 = atoms * 3 * npt, nop = atoms * 3 * n * n;
    const int64_t wid = wid1 + nop;
    double *parts = dscr_zero(0, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *h0 = parts + THREAD_ID() * wid, *operator = h0 + wid1;
        double *vals = scr(1, 3 * widest * max * max), *work = scr(2, wsize);
#pragma omp for schedule(guided) collapse(2)
        for (int64_t b = 0; b < nblk; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], pts = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                const int64_t *restrict own = own_at + start;
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j)
                        continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    const int64_t atom = sh_atm[i];
                    int shs[4] = { (int)i, (int)j, (int)start, (int)blks[3 * b + 1] };
                    if (!INTG(fn, vals, shs, grp + blks[3 * b + 2] * len, opt,
                            work))
                        continue;
                    const int64_t size = ni * nj * pts;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a, col = j0 + c;
                            const double wt = 2.0 * dens[row * n + col];
                            for (int axis = 0; axis < 3; axis++) {
                                const double *restrict v = vals + axis * size + (c * ni + a) * pts;
                                double bra_tot = 0.0;
                                for (int64_t p = 0; p < pts; p++) {
                                    const double intg = v[p];
                                    const int64_t owner = own[p], pt = start + p;
                                    if (owner != atom) {
                                        h0[(atom * 3 + axis) * npt + pt] -= wt * intg;
                                        h0[(owner * 3 + axis) * npt + pt] += wt * intg;
                                    }
                                    const double wtd = q[p] * intg;
                                    bra_tot += wtd;
                                    operator[((owner * 3 + axis) * n + row) * n + col] -= wtd;
                                    operator[((owner * 3 + axis) * n + col) * n + row] -= wtd;
                                }
                                operator[((atom * 3 + axis) * n + row) * n + col] += bra_tot;
                                operator[((atom * 3 + axis) * n + col) * n + row] += bra_tot;
                            }
                        }
                }
            }
    }
    double *tot = scr(3, wid);
    reduce(tot, parts, wid, nthreads);
    memcpy(elec, tot, (size_t)wid1 * sizeof(double));
    memcpy(ops, tot + wid1, (size_t)nop * sizeof(double));
}

/* hessian (atoms, atoms, 3, 3) of the density- and charge-contracted Gaussian-charge potentials */
void gdft_chg_hess(int64_t same_fn, int64_t cross_fn, double *hess, const int64_t *offs,
    const int64_t *sh_atm, const int64_t *own_at, const int64_t *sh0,
    const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk,
    double *grp, int64_t len, const double *dens, const double *chgs,
    int64_t n, int64_t atoms, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), widest = maxblk(blks, nblk);
    int64_t wsize = grid_work(same_fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t other = grid_work(cross_fn, widest, grp, atm, natm, bas, nbas, env);
    if (other > wsize)
        wsize = other;
    const int64_t wid = atoms * atoms * 9;
    double *parts = dscr_zero(4, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + THREAD_ID() * wid;
        double *same = scr(5, 9 * widest * max * max), *cross = scr(6, 9 * widest * max * max);
        double *work = scr(7, wsize);
#define H(a, b) mine[(((a) * atoms + (b)) * 9) + comp]
#pragma omp for schedule(guided) collapse(2)
        for (int64_t b = 0; b < nblk; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], pts = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                const int64_t *restrict own = own_at + start;
                double *params = grp + blks[3 * b + 2] * len;
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j)
                        continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    const int64_t bra = sh_atm[i], ket = sh_atm[j];
                    int shs[4] = { (int)i, (int)j, (int)start, (int)blks[3 * b + 1] };
                    const int has_same = INTG(same_fn, same, shs, params, 0, work);
                    const int xon = INTG(cross_fn, cross, shs, params, 0, work);
                    if (!has_same && !xon)
                        continue;
                    const int64_t size = ni * nj * pts;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double wt = 2.0 * dens[(i0 + a) * n + j0 + c];
                            for (int comp = 0; comp < 9; comp++) {
                                const int64_t base = comp * size + (c * ni + a) * pts;
                                double same_tot = 0.0, xtot = 0.0;
                                for (int64_t p = 0; p < pts; p++) {
                                    const int64_t owner = own[p];
                                    const double scl = wt * q[p];
                                    if (has_same && bra != owner) {
                                        const double term = scl * same[base + p];
                                        same_tot += term;
                                        H(owner, owner) += term;
                                        H(bra, owner) -= term;
                                        H(owner, bra) -= term;
                                    }
                                    if (xon && owner != bra && owner != ket) {
                                        const double term = scl * cross[base + p];
                                        xtot += term;
                                        H(owner, owner) += term;
                                        H(bra, owner) -= term;
                                        H(owner, ket) -= term;
                                    }
                                }
                                H(bra, bra) += same_tot;
                                H(bra, ket) += xtot;
                            }
                        }
                }
            }
#undef H
    }
    reduce(hess, parts, wid, nthreads);
}

/* Gaussian surface-charge potentials and their gradient. */

/* output (rows, columns): potentials of shell pairs, pair rows by block point columns. The rows are stored single
 * precision, so the libcint block is narrowed on the store, once per element, in the copy it already makes. */
void gdft_chg_vpot(int64_t fn, int64_t opt, double *out, int64_t cbeg, int64_t cols,
    const int64_t *row_off, const int64_t *offs, const int64_t *sh0,
    const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk,
    double *grp, int64_t len, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    const int64_t max = max_sh(offs, nbas), widest = maxblk(blks, nblk);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *vals = scr(0, widest * max * max), *work = scr(1, wsize);
#pragma omp for schedule(guided) collapse(2)
        for (int64_t pair = 0; pair < npairs; pair++)
            for (int64_t b = 0; b < nblk; b++) {
                const int64_t i = sh0[pair], j = sh1[pair];
                const int64_t cnt = (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
                const int64_t start = blks[3 * b], pts = blks[3 * b + 1] - start;
                int shs[4] = { (int)i, (int)j, (int)start, (int)blks[3 * b + 1] };
                if (!INTG(fn, vals, shs, grp + blks[3 * b + 2] * len, opt,
                        work))
                    memset(vals, 0, (size_t)(cnt * pts) * sizeof(double));
                for (int64_t loc = 0; loc < cnt; loc++) {
                    const double *restrict from = vals + loc * pts;
                    double *restrict to = out + (row_off[pair] + loc) * cols + start - cbeg;
#pragma omp simd
                    for (int64_t p = 0; p < pts; p++)
                        to[p] = (double)from[p];
                }
            }
    }
}

/* function_rows (n, 3) and pt_rows (points_total, 3) of bra-derivative charge potentials with a density */
void gdft_chg_grad(int64_t fn, int64_t opt, double *fn_rows, double *prow,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *blks, int64_t nblk, double *grp,
    int64_t len, const double *dens, const double *chgs, int64_t n,
    int64_t npt, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), widest = maxblk(blks, nblk);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t wid = 3 * (n + npt);
    double *parts = dscr_zero(2, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *rows = parts + THREAD_ID() * wid, *pt = rows + 3 * n;
        double *vals = scr(3, 3 * widest * max * max), *work = scr(4, wsize);
        double *loc = scr(5, 3 * widest);
#pragma omp for schedule(guided) collapse(2)
        for (int64_t b = 0; b < nblk; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], pts = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                memset(loc, 0, (size_t)(3 * pts) * sizeof(double));
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j)
                        continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    int shs[4] = { (int)i, (int)j, (int)start, (int)blks[3 * b + 1] };
                    if (!INTG(fn, vals, shs, grp + blks[3 * b + 2] * len, opt,
                            work))
                        continue;
                    const int64_t size = ni * nj * pts;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double wt = dens[(i0 + a) * n + j0 + c];
                            for (int axis = 0; axis < 3; axis++) {
                                const double *restrict v = vals + axis * size + (c * ni + a) * pts;
                                double *restrict to = loc + axis * pts;
                                double tot = 0.0;
#pragma omp simd reduction(+ : tot)
                                for (int64_t p = 0; p < pts; p++) {
                                    const double val = wt * v[p];
                                    tot += val * q[p];
                                    to[p] += val;
                                }
                                rows[3 * (i0 + a) + axis] += tot;
                            }
                        }
                }
                for (int64_t p = 0; p < pts; p++)
                    for (int axis = 0; axis < 3; axis++)
                        pt[3 * (start + p) + axis] += loc[axis * pts + p];
            }
    }
    double *tot = scr(6, wid);
    reduce(tot, parts, wid, nthreads);
    memcpy(fn_rows, tot, (size_t)(3 * n) * sizeof(double));
    memcpy(prow, tot + 3 * n, (size_t)(3 * npt) * sizeof(double));
}

typedef struct {
    double q;
    int32_t i, j;
} braket_t;

static int cmp_braket(const void *a, const void *b) {
    const braket_t *x = a, *y = b;
    if (x->q != y->q)
        return x->q < y->q ? 1 : -1;
    return x->i != y->i ? x->i - y->i : x->j - y->j;
}

/* total = sum over the spin densities */
void gdft_sum_mats(const double *mats, int64_t cnt, int64_t n, double *tot) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    memcpy(tot, mats, (size_t)(n * n) * sizeof(double));
    for (int64_t m = 1; m < cnt; m++) {
        const double *restrict mat = mats + m * n * n;
#pragma omp simd
        for (int64_t t = 0; t < n * n; t++)
            tot[t] += mat[t];
    }
}

/* T_c = L R_c^T with left (n, k) and right (count, n, k), plus its transpose. */
void gdft_trans_dens(const double *left, const double *right, int64_t cnt, int64_t n, int64_t k,
    double *tden, double *trans, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t c = 0; c < cnt; c++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    const double val = dot(left + i * k, right + (c * n + j) * k, k);
                    tden[(c * n + i) * n + j] = val;
                    trans[(c * n + j) * n + i] = val;
                }
    }
}

/* Derivatives of the Coulomb and exchange matrices at fixed densities. */

/* Point potentials of shell pairs and their contractions. */

/* output (n, n, points) */
void gdft_grid_vpot(int64_t fn, int64_t opt, double *out, const int64_t *offs,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t n,
    int64_t pts, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas);
    const int64_t wsize = grid_work(fn, pts, env, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(0, pts * max * max), *work = scr(1, wsize);
#pragma omp for schedule(guided)
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            int shs[4] = { (int)i, (int)j, 0, (int)pts };
            if (!INTG(fn, blk, shs, env, opt, work))
                memset(blk, 0, (size_t)(pts * ni * nj) * sizeof(double));
            for (int64_t b = 0; b < nj; b++)
                for (int64_t a = 0; a < ni; a++) {
                    const double *src = blk + (b * ni + a) * pts;
                    memcpy(out + ((i0 + a) * n + j0 + b) * pts, src, (size_t)pts * sizeof(double));
                    memcpy(out + ((j0 + b) * n + i0 + a) * pts, src, (size_t)pts * sizeof(double));
                }
        }
    }
}

/* output (items, n, points) = sum_nu A_mu_nu(g) vectors_item_nu(g) */
void gdft_grid_ctr(int64_t fn, int64_t opt, double *out, const int64_t *offs,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs,
    const double *vecs, int64_t items, int64_t n, int64_t pts, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), wid = items * n * pts;
    const int64_t wsize = grid_work(fn, pts, env, atm, natm, bas, nbas, env);
    double *parts = dscr_zero(2, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + THREAD_ID() * wid;
        double *blk = scr(3, pts * max * max), *work = scr(4, wsize);
#pragma omp for schedule(guided)
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            int shs[4] = { (int)i, (int)j, 0, (int)pts };
            if (!INTG(fn, blk, shs, env, opt, work))
                continue;
            for (int64_t b = 0; b < nj; b++)
                for (int64_t a = 0; a < ni; a++) {
                    const double *restrict vals = blk + (b * ni + a) * pts;
                    for (int64_t item = 0; item < items; item++) {
                        const double *restrict col = vecs + (item * n + j0 + b) * pts;
                        double *restrict row_out = mine + (item * n + i0 + a) * pts;
#pragma omp simd
                        for (int64_t p = 0; p < pts; p++)
                            row_out[p] += vals[p] * col[p];
                        if (i == j)
                            continue;
                        const double *restrict row = vecs + (item * n + i0 + a) * pts;
                        double *restrict col_out = mine + (item * n + j0 + b) * pts;
#pragma omp simd
                        for (int64_t p = 0; p < pts; p++)
                            col_out[p] += vals[p] * row[p];
                    }
                }
        }
    }
    reduce(out, parts, wid, nthreads);
}

/* output (orbital shells, 3): screened bra-derivative potentials with w (L_nu R_mu + R_nu L_mu) */
void gdft_grid_grad(int64_t fn, int64_t opt, double *out, const int64_t *offs,
    const int64_t *ao_sh, const double *left, const double *right, const double *wts,
    const int8_t *mask, int64_t pts, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    const int64_t max = max_sh(offs, nbas), origin = ao_sh[0];
    const int64_t cnt = ao_sh[1] - origin;
    const int64_t wsize = grid_work(fn, pts, env, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(5, 3 * pts * max * max), *work = scr(6, wsize), *pair = scr(7, pts);
#pragma omp for schedule(guided)
        for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++) {
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0;
            double tot[3] = { 0.0, 0.0, 0.0 };
            for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                if (!mask[(i - origin) * cnt + j - origin])
                    continue;
                const int64_t j0 = offs[j], nj = offs[j + 1] - j0;
                int shs[4] = { (int)i, (int)j, 0, (int)pts };
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                const int64_t size = ni * nj * pts;
                for (int64_t b = 0; b < nj; b++)
                    for (int64_t a = 0; a < ni; a++) {
                        const double *restrict lr = left + (i0 + a) * pts, *restrict rc = right + (j0 + b) * pts;
                        const double *restrict rr = right + (i0 + a) * pts, *restrict lc = left + (j0 + b) * pts;
#pragma omp simd
                        for (int64_t p = 0; p < pts; p++)
                            pair[p] = wts[p] * (lr[p] * rc[p] + rr[p] * lc[p]);
                        for (int axis = 0; axis < 3; axis++)
                            tot[axis] += dot(blk + axis * size + (b * ni + a) * pts, pair, pts);
                    }
            }
            for (int axis = 0; axis < 3; axis++)
                out[3 * (i - origin) + axis] = tot[axis];
        }
    }
}

/* Two-index integral matrices. */

/* output (components, bra functions, ket functions) */
void gdft_int_mat(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
    const int64_t *brash, const int64_t *ketsh, int64_t herm, int64_t comp,
    int64_t rows, int64_t cols, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t max = max_sh(offs, nbas);
    const int64_t bra0 = offs[brash[0]], ket0 = offs[ketsh[0]];
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
    const int sym1 = herm && comp == 1 && rows == cols;
if (sym1) {
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = scr(0, max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = brash[1] - 1; i >= brash[0]; i--) {
                const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i] - bra0;
                const int64_t stop = ketsh[0] + i - brash[0] + 1;
                for (int64_t j = ketsh[0]; j < stop; j++) {
                    const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j] - ket0;
                    int shs[2] = { (int)j, (int)i };
                    if (!INTG(fn, blk, shs, env, opt, work)) {
                        for (int64_t a = 0; a < ni; a++)
                            memset(out + (i0 + a) * cols + j0, 0, (size_t)nj * sizeof(double));
                        continue;
                    }
                    for (int64_t a = 0; a < ni; a++) {
                        double *restrict dst = out + (i0 + a) * cols + j0;
                        const double *restrict src = blk + a * nj;
                        for (int64_t b = 0; b < nj; b++)
                            dst[b] = src[b];
                    }
                }
            }
            enum { MAT_TILE = 32 };
            const int64_t ntb = (rows + MAT_TILE - 1) / MAT_TILE;
#pragma omp for schedule(guided) nowait
            for (int64_t bi = 0; bi < ntb; bi++) {
                const int64_t r0 = bi * MAT_TILE;
                const int64_t r1 = r0 + MAT_TILE < rows ? r0 + MAT_TILE : rows;
                for (int64_t c0 = 0; c0 <= r0; c0 += MAT_TILE) {
                    const int64_t c1 = c0 + MAT_TILE < rows ? c0 + MAT_TILE : rows;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t clim = c1 < r ? c1 : r;
                        const double *restrict src = out + r * cols;
                        for (int64_t c = c0; c < clim; c++)
                            out[c * cols + r] = src[c];
                    }
                }
            }
        }
    } else {
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = scr(0, comp * max * max), *work = scr(1, wsize);
#pragma omp for schedule(guided)
            for (int64_t i = brash[1] - 1; i >= brash[0]; i--) {
                const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i] - bra0;
                const int64_t stop = herm ? ketsh[0] + i - brash[0] + 1 : ketsh[1];
                for (int64_t j = ketsh[0]; j < stop; j++) {
                    const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j] - ket0;
                    int shs[2] = { (int)i, (int)j };
                    if (!INTG(fn, blk, shs, env, opt, work)) {
                        for (int64_t c = 0; c < comp; c++)
                            for (int64_t a = 0; a < ni; a++) {
                                memset(out + (c * rows + i0 + a) * cols + j0, 0, (size_t)nj * sizeof(double));
                                if (herm)
                                    for (int64_t b = 0; b < nj; b++)
                                        out[(c * rows + j0 + b) * cols + i0 + a] = 0.0;
                            }
                        continue;
                    }
                    for (int64_t c = 0; c < comp; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            double *restrict dst = out + (c * rows + i0 + a) * cols + j0;
                            const double *restrict cblk = blk + c * ni * nj + a;
                            for (int64_t b = 0; b < nj; b++) {
                                const double val = cblk[b * ni];
                                dst[b] = val;
                                if (herm)
                                    out[(c * rows + j0 + b) * cols + i0 + a] = val;
                            }
                        }
                }
            }
        }
    }
}

/* output (naux, 3): sum_Q derivative[axis][P][Q] c_P c_Q, the metric weights of one coefficient vector. */
void gdft_metric_gcoeff(const double *deriv, const double *coeff, int64_t naux,
    double *out, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t p = 0; p < naux; p++)
            for (int64_t axis = 0; axis < 3; axis++) {
                const double *row = deriv + (axis * naux + p) * naux;
                double tot = 0.0;
                for (int64_t q = 0; q < naux; q++)
                    tot += row[q] * coeff[q];
                out[3 * p + axis] = coeff[p] * tot;
            }
    }
}

/* output (naux, 3): sum_Q derivative[axis][P][Q] weights[P][Q] */
void gdft_metric_grad(const double *deriv, const double *wts, int64_t naux, double *out,
    int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t p = 0; p < naux; p++)
            for (int axis = 0; axis < 3; axis++)
                out[3 * p + axis] = dot(deriv + (axis * naux + p) * naux, wts + p * naux, naux);
    }
}

/* Operator-derivative nuclear-attraction gradient. */

/* output (atoms, 3): -2 Z_A <d mu| 1/|r - R_A| |nu> D_mu_nu, all double precision; the libcint block stays double
 * because that is libcint's ABI; the per-thread row accumulators stay double so the reduction keeps its digits. */
void gdft_nuc_grad(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
    const double *dens, const int64_t *ao_sh, int64_t n, int64_t npar, TABLES,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), origin = offs[ao_sh[0]];
    double *parts = dscr_zero(0, nthreads * natm * 3);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + THREAD_ID() * natm * 3;
        double *blk = scr(1, 3 * max * max), *work = scr(2, wsize), *loc = scr(3, npar);
        memcpy(loc, env, (size_t)npar * sizeof(double));
#pragma omp for schedule(guided) collapse(2)
        for (int64_t atom = 0; atom < natm; atom++)
            for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++) {
                const int64_t slot = atm[atom * 6 + 1];
                for (int axis = 0; axis < 3; axis++)
                    loc[4 + axis] = env[slot + axis];
                const int64_t i0 = offs[i] - origin, ni = offs[i + 1] - offs[i];
                for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                    const int64_t j0 = offs[j] - origin, nj = offs[j + 1] - offs[j];
                    int shs[2] = { (int)i, (int)j };
                    if (!INTG(fn, blk, shs, loc, opt, work))
                        continue;
                    for (int c = 0; c < 3; c++) {
                        double tot = 0.0;
                        for (int64_t b = 0; b < nj; b++)
                            for (int64_t a = 0; a < ni; a++)
                                tot += blk[(c * nj + b) * ni + a] * (double)dens[(i0 + a) * n + j0 + b];
                        mine[3 * atom + c] += tot;
                    }
                }
            }
    }
    for (int64_t t = 0; t < natm * 3; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < nthreads; thr++)
            tot += parts[(size_t)thr * (size_t)(natm * 3) + t];
        out[t] = (double)tot;
    }
    for (int64_t atom = 0; atom < natm; atom++)
        for (int c = 0; c < 3; c++)
            out[3 * atom + c] *= -2.0 * (double)atm[atom * 6];
}

int gdft_int_mat_grids(int64_t fn, int64_t opt, int64_t wsize, double *out, const double *grids, int64_t ngrids,
    const int64_t *offs, int64_t nao, int *atm, int64_t natm, int *bas, int64_t nbas, const double *env,
    int64_t env_len, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    if (ngrids == 0)
        return 0;
    if (!out || !grids || ngrids < 0 || !offs || nao <= 0 || nbas <= 0 || !env || env_len < 7)
        return -1;
    const int64_t max = max_sh(offs, nbas);
    const int64_t nn = nao * nao;
    int64_t nth = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
    if (nthreads <= 0)
        nth = omp_get_max_threads();
#endif
    if (nth < 1)
        nth = 1;
    (void)nth;
    int alloc_err = 0;
#pragma omp parallel num_threads(nth) reduction(| : alloc_err)
    {
        GDFT_SPAN_WORK("ints");
        const gdft_mark tmk = gdft_arena_mark();
        double *env_loc = gdft_take((size_t)env_len * sizeof(double));
        double *blk = scr(0, max * max), *work = scr(1, wsize);
        if (!env_loc)
            alloc_err = 1;
        else
            memcpy(env_loc, env, (size_t)env_len * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t g = 0; g < ngrids; g++) {
            if (!env_loc)
                continue;
            env_loc[4] = grids[3 * g + 0];
            env_loc[5] = grids[3 * g + 1];
            env_loc[6] = grids[3 * g + 2];
            double *out_g = out + g * nn;
            for (int64_t i = nbas - 1; i >= 0; i--) {
                const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i];
                for (int64_t j = 0; j <= i; j++) {
                    const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j];
                    int shs[2] = { (int)j, (int)i };
                    if (!INTG(fn, blk, shs, env_loc, opt, work)) {
                        for (int64_t a = 0; a < ni; a++)
                            memset(out_g + (i0 + a) * nao + j0, 0, (size_t)nj * sizeof(double));
                        if (i != j) {
                            for (int64_t b = 0; b < nj; b++)
                                memset(out_g + (j0 + b) * nao + i0, 0, (size_t)ni * sizeof(double));
                        }
                        continue;
                    }
                    for (int64_t a = 0; a < ni; a++) {
                        double *restrict dst = out_g + (i0 + a) * nao + j0;
                        const double *restrict src = blk + a * nj;
                        for (int64_t b = 0; b < nj; b++)
                            dst[b] = src[b];
                    }
                    if (i != j) {
                        for (int64_t b = 0; b < nj; b++) {
                            double *restrict dst = out_g + (j0 + b) * nao + i0;
                            for (int64_t a = 0; a < ni; a++)
                                dst[a] = blk[a * nj + b];
                        }
                    }
                }
            }
        }
        gdft_arena_free(tmk);
    }
    return alloc_err ? -1 : 0;
}

/* Four-center derivative integrals contracted with densities. */

/* Schwarz factors and the dense four-center repulsion tensor. */

void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t nshell, TABLES,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nshell", nshell);
    const int64_t max = max_sh(offs, nbas);
    const int64_t nth = (nthreads > 1 && npairs >= 64) ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(0, max * max * max * max), *work = scr(1, wsize);
#pragma omp for schedule(guided)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t size = (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
            int shs[4] = { (int)i, (int)j, (int)i, (int)j };
            double peak = 0.0;
            if (INTG(fn, blk, shs, env, opt, work))
                for (int64_t t = 0; t < size * size; t++) {
                    const double v = fabs(blk[t]);
                    peak = v > peak ? v : peak;
                }
            out[i * nshell + j] = out[j * nshell + i] = sqrt(peak);
        }
    }
}

/* Shell index lists, block offsets, and per-exponent parameter buffers prepared for the shell loops. */

/* Canonical pairs i >= j of shells [start, stop) in row-major triangular order. */
void gdft_sh_pairs(int64_t start, int64_t stop, int64_t *h0, int64_t *h1) {
    GDFT_SPAN_FN("ints");
    int64_t pair = 0;
    for (int64_t i = start; i < stop; i++)
        for (int64_t j = start; j <= i; j++, pair++) {
            h0[pair] = i;
            h1[pair] = j;
        }
}

/* Offsets of consecutive shell-triple blocks in a flat buffer; returns the total length. */
int64_t gdft_blk_starts(const int64_t *offs, const int64_t *h0, const int64_t *h1, const int64_t *h2,
    int64_t cnt, int64_t *starts) {
    GDFT_SPAN_FN("ints");
    int64_t tot = 0;
    for (int64_t t = 0; t < cnt; t++) {
        starts[t] = tot;
        tot += (offs[h0[t] + 1] - offs[h0[t]]) * (offs[h1[t] + 1] - offs[h1[t]]) * (offs[h2[t] + 1] - offs[h2[t]]);
    }
    return tot;
}

/* output (groups, length + 3 points): one libcint parameter buffer per exponent group, each listing every point. */
void gdft_chg_params(const double *base, int64_t len, const double *pts, int64_t npt,
    const double *expn, int64_t grps, int64_t cnt_slot, int64_t iptr,
    int64_t iexp, double *out) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npoints", npt);
    const int64_t wid = len + 3 * npt;
    for (int64_t g = 0; g < grps; g++) {
        double *row = out + g * wid;
        memcpy(row, base, (size_t)len * sizeof(double));
        memcpy(row + len, pts, (size_t)(3 * npt) * sizeof(double));
        row[cnt_slot] = (double)npt;
        row[iptr] = (double)len;
        row[iexp] = expn[g] * expn[g];
    }
}

/* Screened shell pairs of the surface-charge integrals and their contractions with matrices and charges. */

/* Pairs i >= j of the first nshell shells whose most diffuse primitives overlap above threshold:
 * exp(-a b R^2 / (a + b)) >= threshold. Outputs hold up to nshell (nshell + 1) / 2 entries; returns the pair count. */
int64_t gdft_scr_pairs(const int64_t *offs, int64_t shs, double tol, int64_t *h0, int64_t *h1,
    int64_t *row_off, TABLES) {
    GDFT_SPAN_FN("ints");
    (void)natm;
    (void)nbas;
    double *diff = scr(0, shs);
    for (int64_t s = 0; s < shs; s++) {
        double min_val = INFINITY;
        for (int p = 0; p < bas[8 * s + 2]; p++)
            if (env[bas[8 * s + 5] + p] < min_val)
                min_val = env[bas[8 * s + 5] + p];
        diff[s] = min_val;
    }
    int64_t cnt = 0;
    row_off[0] = 0;
    for (int64_t i = 0; i < shs; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double *a = env + atm[6 * bas[8 * i] + 1], *b = env + atm[6 * bas[8 * j] + 1];
            double sep = 0.0;
            for (int axis = 0; axis < 3; axis++)
                sep += (a[axis] - b[axis]) * (a[axis] - b[axis]);
            if (!(exp(-diff[i] * diff[j] / (diff[i] + diff[j]) * sep) >= tol))
                continue;
            h0[cnt] = i;
            h1[cnt] = j;
            row_off[cnt + 1] = row_off[cnt] + (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
            cnt++;
        }
    return cnt;
}

/* Function indices of every packed row (first shell's function fastest) and one for rows of distinct shells. */
void gdft_row_fns(const int64_t *offs, const int64_t *h0, const int64_t *h1, int64_t npairs,
    int64_t *ao0, int64_t *ao1, double *off_diag) {
    GDFT_SPAN_FN("ints");
    int64_t row = 0;
    for (int64_t pair = 0; pair < npairs; pair++) {
        const int64_t i = h0[pair], j = h1[pair];
        for (int64_t b = offs[j]; b < offs[j + 1]; b++)
            for (int64_t a = offs[i]; a < offs[i + 1]; a++, row++) {
                ao0[row] = a;
                ao1[row] = b;
                off_diag[row] = i != j ? 1.0 : 0.0;
            }
    }
}

/* Keep the pairs whose density block peak reaches threshold; returns the kept count. */
int64_t gdft_act_pairs(const double *dens, const int64_t *offs, int64_t n, const int64_t *h0,
    const int64_t *h1, int64_t npairs, double tol, int64_t *keep1,
    int64_t *keep2, int64_t *row_off, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t cnt = npairs;
    double *peaks = fscr(1, cnt);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t pair = 0; pair < cnt; pair++) {
            const int64_t i = h0[pair], j = h1[pair];
            double peak = 0.0;
            for (int64_t a = offs[i]; a < offs[i + 1]; a++) {
                const double *restrict row = dens + a * n;
                GDFT_SIMD_GCC(omp simd reduction(max : peak))
                for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                    const double v = fabs(row[b]);
                    peak = v > peak ? v : peak;
                }
            }
            peaks[pair] = peak;
        }
    }
    int64_t kept = 0;
    row_off[0] = 0;
    for (int64_t pair = 0; pair < cnt; pair++) {
        const int64_t i = h0[pair], j = h1[pair];
        if (!(peaks[pair] >= tol))
            continue;
        keep1[kept] = i;
        keep2[kept] = j;
        row_off[kept + 1] = row_off[kept] + (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
        kept++;
    }
    return kept;
}

/* packed (count, rows) = X[mu nu] + off_diagonal X[nu mu] */
void gdft_pack_rows(const double *mats, int64_t cnt, int64_t n, const int64_t *ao0,
    const int64_t *ao1, const double *off_diag, int64_t rows, double *pack,
    int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t m = 0; m < cnt; m++) {
            const double *restrict mat = mats + m * n * n;
            double *restrict out = pack + m * rows;
            for (int64_t r = 0; r < rows; r++) {
                const int64_t a = ao0[r], b = ao1[r];
                out[r] = mat[a * n + b] + off_diag[r] * mat[b * n + a];
            }
        }
    }
}

/* output[m][start + g] = sum_r packed[m][r] integrals[r][g] */
void gdft_surf_vpot(const gdft_blas *blas, const double *pack, int64_t cnt, const double *ints,
    int64_t rows, int64_t pts, int64_t start, int64_t tot, double *out) {
    GDFT_SPAN_FN("ints");
    if (cnt && rows && pts)
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, pts, rows, 1.0, pack, rows, ints, pts, 0.0,
            out + start, tot);
}

/* packed[m][r] (= or +=) sum_g weights[m][start + g] integrals[r][g] */
void gdft_surf_rows(const gdft_blas *blas, const double *wts, int64_t cnt, int64_t tot, int64_t start,
    const double *ints, int64_t rows, int64_t pts, int64_t acc, double *pack) {
    GDFT_SPAN_FN("ints");
    if (!acc)
        memset(pack, 0, (size_t)(cnt * rows) * sizeof(double));
    if (cnt && rows && pts)
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, rows, pts, 1.0, wts + start, tot, ints, pts,
            1.0, pack, rows);
}

/* Symmetric matrices (count, n, n) from packed rows; elements of screened pairs are zero. */
void gdft_scatter_rows(const double *pack, int64_t cnt, int64_t rows, const int64_t *ao0,
    const int64_t *ao1, int64_t n, double *out, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t m = 0; m < cnt; m++) {
            double *restrict mat = out + m * n * n;
            memset(mat, 0, (size_t)(n * n) * sizeof(double));
            const double *restrict row = pack + m * rows;
            for (int64_t r = 0; r < rows; r++) {
                const int64_t a = ao0[r], b = ao1[r];
                mat[a * n + b] = mat[b * n + a] = row[r];
            }
        }
    }
}

/* Three-center integrals of selected triples and their contractions. */

/* Selected triples into a flat buffer in libcint layout. */
void gdft_3c_blks(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *blk0, const int64_t *bnds, int64_t ngrp,
    const int64_t *sh0, const int64_t *sh1,
    const int64_t *aux_sh, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *work = scr(0, wsize);
#pragma omp for schedule(guided)
        for (int64_t grp = 0; grp < ngrp; grp++)
            for (int64_t t = bnds[grp]; t < bnds[grp + 1]; t++) {
                int shs[3] = { (int)sh0[t], (int)sh1[t], (int)aux_sh[t] };
                INTG(fn, out + blk0[t], shs, env, opt, work);
            }
    }
}

/* output (triples, 3) = f sum (d mu nu|P) c_P D_mu_nu */
void gdft_3c_blk_grad(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *bnds, int64_t ngrp, const int64_t *sh0,
    const int64_t *sh1, const int64_t *aux_sh,
    const int64_t *offs, int64_t axao, const double *coeff,
    const double *dens, int64_t n, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(1, 3 * max * max * max), *work = scr(2, wsize);
#pragma omp for schedule(guided)
        for (int64_t grp = 0; grp < ngrp; grp++)
            for (int64_t t = bnds[grp]; t < bnds[grp + 1]; t++) {
                const int64_t i = sh0[t], j = sh1[t], k = aux_sh[t];
                int shs[3] = { (int)i, (int)j, (int)k };
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                const int64_t k0 = offs[k] - axao, nk = offs[k + 1] - offs[k];
                const double mult = i == j ? 1.0 : 2.0;
                for (int axis = 0; axis < 3; axis++) {
                    double tot = 0.0;
                    for (int64_t c = 0; c < nk; c++)
                        for (int64_t b = 0; b < nj; b++) {
                            const double *restrict vals = blk + ((axis * nk + c) * nj + b) * ni;
                            const double *restrict row = dens + (j0 + b) * n + i0;
                            double partial = 0.0;
#pragma omp simd reduction(+ : partial)
                            for (int64_t a = 0; a < ni; a++)
                                partial += vals[a] * row[a];
                            tot += coeff[k0 + c] * partial;
                        }
                    out[3 * t + axis] = mult * tot;
                }
            }
    }
}

/* output (n, n) = sum_P (mu nu|P) w_P */
void gdft_3c_wts(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, const double *wts, int64_t n,
    TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t max = max_sh(offs, nbas), origin = offs[aux_sh[0]];
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(3, max * max * max), *work = scr(4, wsize);
        double *tot = scr(5, max * max);
#pragma omp for schedule(guided)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            memset(tot, 0, (size_t)(ni * nj) * sizeof(double));
            for (int64_t k = aux_sh[0]; k < aux_sh[1]; k++) {
                int shs[3] = { (int)i, (int)j, (int)k };
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                for (int64_t c = 0; c < offs[k + 1] - offs[k]; c++) {
                    const double wt = wts[offs[k] - origin + c];
                    const double *restrict vals = blk + c * nj * ni;
#pragma omp simd
                    for (int64_t t = 0; t < ni * nj; t++)
                        tot[t] += wt * vals[t];
                }
            }
            for (int64_t b = 0; b < nj; b++)
                for (int64_t a = 0; a < ni; a++)
                    out[(i0 + a) * n + j0 + b] = out[(j0 + b) * n + i0 + a] = tot[b * ni + a];
        }
    }
}

/* Dense three-center integrals and their derivatives. */

/* output (components, n, n, auxiliary), symmetric in the orbital pair */
void gdft_3c_full(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
    const int64_t *sh0, const int64_t *sh1, const int64_t *aux_sh,
    int64_t npairs, int64_t comp, int64_t n, int64_t naux, TABLES, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int64_t max = max_sh(offs, nbas), origin = offs[aux_sh[0]];
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(0, comp * max * max * max), *work = scr(1, wsize);
#pragma omp for schedule(guided)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            for (int64_t k = aux_sh[0]; k < aux_sh[1]; k++) {
                const int64_t k0 = offs[k] - origin, nk = offs[k + 1] - offs[k];
                int shs[3] = { (int)i, (int)j, (int)k };
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                /* The auxiliary function is the fastest axis of the output and the first of the libcint block, so the
                 * copy runs an output-contiguous run of nk per (component, row, column) instead of the strided store an
                 * a-innermost loop forces. */
                for (int64_t c = 0; c < comp; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double *restrict src = blk + (c * nk * nj + b) * ni + a;
                            double *restrict upper = out + ((c * n + i0 + a) * n + j0 + b) * naux + k0;
                            double *restrict lower = out + ((c * n + j0 + b) * n + i0 + a) * naux + k0;
#pragma omp simd
                            for (int64_t z = 0; z < nk; z++) {
                                const double val = (double)src[z * nj * ni];
                                upper[z] = val;
                                lower[z] = val;
                            }
                        }
            }
        }
    }
}

/* output (components, n, n, auxiliary) over ordered orbital shell pairs, screened by Schwarz bounds. */
/* ipmode selects the comp-9 kernel: 1 = (ip,ip) fast path, else libcint. */
void gdft_3c_deriv(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *ao_sh,
    const int64_t *aux_sh, int64_t comp, int64_t n, int64_t naux,
    int64_t psym, const double *schwarz, const double *qaux,
    double tol, TABLES, int64_t nthreads, int64_t ipmode) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int64_t max = max_sh(offs, nbas);
    const int64_t orb0 = ao_sh[0], norb = ao_sh[1] - orb0;
    const int64_t ax0 = aux_sh[0], naxsh = aux_sh[1] - ax0;
    const int64_t origin = offs[orb0], axao = offs[ax0];
    double max_aux = 0.0;
    for (int64_t k = 0; k < naxsh; k++)
        if (qaux[k] > max_aux)
            max_aux = qaux[k];
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(2, comp * max * max * (max < 4 ? 4 : max)), *work = scr(3, wsize);
/* The inner bound is loop invariant so the pair can be collapsed: an inner start of ``i`` is not a canonical form and
 * makes the whole translation unit fail to compile with OpenMP, which silently serializes every kernel of this library. */
#pragma omp for schedule(guided) collapse(2)
        for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++)
            for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                if (psym && j < i)
                    continue;
                const double qij = schwarz[(i - orb0) * norb + (j - orb0)];
                if ((double)qij * (double)max_aux < tol)
                    continue;
                const int64_t i0 = offs[i] - origin, ni = offs[i + 1] - offs[i];
                const int64_t j0 = offs[j] - origin, nj = offs[j + 1] - offs[j];
                (void)ipmode;
                const int64_t ax1 = aux_sh[1];
                for (int64_t k = ax0; k < ax1; k++) {
                    if (tol > 0.0 && qaux[k - ax0] * qij < tol)
                        continue;
                    const int64_t k0 = offs[k] - axao, nk = offs[k + 1] - offs[k];
                    int shs[3] = { (int)i, (int)j, (int)k };
                    const int nz_int = INTG(fn, blk, shs, env, opt, work);
                    if (!nz_int)
                        continue;
                    const int64_t nji = nj * ni;
                    if (nk == 1) {
                        for (int64_t c = 0; c < comp; c++) {
                            double *restrict c_out = out + ((c * n + i0) * n + j0) * naux + k0;
                            const double *restrict c_blk = blk + c * nji;
                            for (int64_t a = 0; a < ni; a++)
                                for (int64_t b = 0; b < nj; b++)
                                    c_out[(a * n + b) * naux] = (double)c_blk[b * ni + a];
                        }
                    } else {
                        for (int64_t c = 0; c < comp; c++) {
                            double *restrict c_out = out + ((c * n + i0) * n + j0) * naux + k0;
                            const double *restrict c_blk = blk + c * nk * nji;
                            for (int64_t a = 0; a < ni; a++)
                                for (int64_t b = 0; b < nj; b++) {
                                    double *restrict dst = c_out + (a * n + b) * naux;
                                    const double *restrict src = c_blk + b * ni + a;
#pragma omp simd
                                    for (int64_t z = 0; z < nk; z++)
                                        dst[z] = (double)src[z * nji];
                                }
                        }
                    }
                }
            }
    }
}

/* output (components, n, n, naux): mirror the upper orbital-pair triangle onto the lower one, block by block. With
 * transpose_axes the nine components are (a, b) pairs and block (a, b) mirrors onto block (b, a), as the
 * one-derivative-per-center integrals require. */
void gdft_3c_mirror(double *out, int64_t comp, int64_t n, int64_t naux, int64_t taxis,
    int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int64_t blks = taxis ? 9 : comp;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t c = 0; c < blks; c++)
            for (int64_t i = 0; i < n; i++) {
                const int64_t tgt = taxis ? (c % 3) * 3 + c / 3 : c;
                for (int64_t j = i + 1; j < n; j++)
                    memcpy(out + ((tgt * n + j) * n + i) * naux, out + ((c * n + i) * n + j) * naux,
                        (size_t)naux * sizeof(double));
            }
    }
}

/* output[auxiliary][row (row + 1) / 2 + column] for the lower triangle of the orbital pair. Every entry is a float64
 * because the fitting factors are stored in double precision; the library block stays double because libcint writes it.
 * The Schwarz product pair_bounds[pair] * auxiliary_bounds[k - aux_first] bounds every integral of a shell triple, so a
 * triple below threshold keeps its zeroed entries instead of being evaluated. Auxiliary shells are the outer loop: a
 * thread writes the few contiguous rows of one shell, which stay in its cache. */
typedef struct {
    double q;
    int64_t row_off;
    int32_t i, j, i0, j0, ni, nj;
} pair3c_t;

static int cmp_pair3c(const void *a, const void *b) {
    const double qa = ((const pair3c_t *)a)->q, qb = ((const pair3c_t *)b)->q;
    return (qb > qa) - (qb < qa);
}

static int cmp_pair3c_off(const void *a, const void *b) {
    const int64_t oa = ((const pair3c_t *)a)->row_off, ob = ((const pair3c_t *)b)->row_off;
    return (oa > ob) - (oa < ob);
}

/* Evaluate three-center integrals (i j | k) into packed lower-triangular double storage out(naux, stride).
 * Active orbital shell pairs are pre-filtered by max(qaux) and sorted by ascending output offset
 * (cmp_pair3c_off) for sequential cache-friendly writes, skipping sub-threshold pairs with continue;
 * auxiliary shells are sorted by descending nk * nprim * qaux for balanced dynamic scheduling across 8-48 cores. */
static void pack_3c(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t max = max_sh(offs, nbas), ax0 = aux_sh[0], ax1 = aux_sh[1];
    const int64_t naxsh = ax1 - ax0, origin = offs[ax0];
    double max_qk = 0.0;
    const gdft_mark pmk = gdft_arena_mark();
    braket_t *aux_ord = gdft_take((size_t)naxsh * sizeof(braket_t));
    for (int64_t a = 0; a < naxsh; a++) {
        const double qk = qaux[a];
        if (qk > max_qk)
            max_qk = qk;
        const int64_t sh = ax0 + a;
        const int64_t nk = offs[sh + 1] - offs[sh];
        const int64_t nprim = bas[sh * 8 + 2] > 0 ? bas[sh * 8 + 2] : 1;
        aux_ord[a] = (braket_t) { (double)(nk * nprim) * qk, (int32_t)sh, 0 };
    }
    qsort(aux_ord, (size_t)naxsh, sizeof(braket_t), cmp_braket);
    pair3c_t *ord = gdft_take((size_t)npairs * sizeof(pair3c_t));
    int64_t nact = 0;
    double max_qp = 0.0;
    for (int64_t p = 0; p < npairs; p++) {
        const double qp = qpair[p];
        if (qp * max_qk < tol)
            continue;
        if (qp > max_qp)
            max_qp = qp;
        int64_t i = sh0[p], j = sh1[p];
        if (offs[i] < offs[j]) {
            const int64_t tmp = i;
            i = j;
            j = tmp;
        }
        const int64_t i0 = offs[i], j0 = offs[j];
        ord[nact++] = (pair3c_t) {
            qp, i0 * (i0 + 1) / 2 + j0, (int32_t)i, (int32_t)j, (int32_t)i0, (int32_t)j0,
            (int32_t)(offs[i + 1] - i0), (int32_t)(offs[j + 1] - j0)
        };
    }
    qsort(ord, (size_t)nact, sizeof(pair3c_t), cmp_pair3c_off);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const int64_t k = aux_ord[ak].i;
            const int64_t k0 = offs[k] - origin, nk = offs[k + 1] - offs[k];
            const double qk = qaux[k - ax0];
            /* Owner thread zeroes its auxiliary rows for parallel NUMA first-touch and exact skipped zeros. */
            memset(out + (size_t)(k0 * stride), 0, (size_t)(nk * stride) * sizeof(double));
            if (nact == 0 || max_qp * qk < tol)
                continue;
            double *restrict kbase = out + (size_t)(k0 * stride);
            for (int64_t r = 0; r < nact; r++) {
                if (ord[r].q * qk < tol)
                    continue;
                const int64_t i = ord[r].i, j = ord[r].j;
                const int64_t i0 = ord[r].i0, ni = ord[r].ni, nj = ord[r].nj;
                const int64_t roff = ord[r].row_off;
                if (i != j) {
                    int shs[3] = { (int)j, (int)i, (int)k };
                    if (!INTG(fn, blk, shs, env, opt, work))
                        continue;
                    if (ni == 1 && nj == 1) {
                        for (int64_t c = 0; c < nk; c++)
                            kbase[(size_t)c * (size_t)stride + (size_t)roff] = blk[c];
                    } else {
                        const int64_t nij = ni * nj;
                        for (int64_t c = 0; c < nk; c++) {
                            double *restrict base = kbase + (size_t)c * (size_t)stride + (size_t)roff;
                            const double *restrict cblk = blk + c * nij;
                            int64_t off = 0;
                            for (int64_t a = 0; a < ni; a++) {
                                double *restrict dst = base + off;
                                const double *restrict src = cblk + a * nj;
                                for (int64_t b = 0; b < nj; b++)
                                    dst[b] = src[b];
                                off += i0 + a + 1;
                            }
                        }
                    }
                } else {
                    int shs[3] = { (int)i, (int)i, (int)k };
                    if (!INTG(fn, blk, shs, env, opt, work))
                        continue;
                    if (ni == 1) {
                        for (int64_t c = 0; c < nk; c++)
                            kbase[(size_t)c * (size_t)stride + (size_t)roff] = blk[c];
                    } else {
                        const int64_t nii = ni * ni;
                        for (int64_t c = 0; c < nk; c++) {
                            double *restrict base = kbase + (size_t)c * (size_t)stride + (size_t)roff;
                            const double *restrict cblk = blk + c * nii;
                            int64_t off = 0;
                            for (int64_t a = 0; a < ni; a++) {
                                double *restrict dst = base + off;
                                const double *restrict src = cblk + a * ni;
                                for (int64_t b = 0; b <= a; b++)
                                    dst[b] = src[b];
                                off += i0 + a + 1;
                            }
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(pmk);
}

void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    pack_3c(fn, opt, wsize, out, offs, sh0, sh1, npairs, aux_sh, stride, qpair, qaux, tol, atm, natm, bas, nbas, env, nthreads);
}

/* Identical double-precision packed three-center entry point used by the metric solve path. */
void gdft_3c_pack_d(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    pack_3c(fn, opt, wsize, out, offs, sh0, sh1, npairs, aux_sh, stride, qpair, qaux, tol, atm, natm, bas, nbas, env, nthreads);
}

/* Streaming Direct-RI-J descriptor with unified hierarchical solid-harmonic CFMM/MARIJ far-field,
 * direct Obara-Saika / Head-Gordon-Pople 3c2e near-field kernels, and Schwarz/QQR density-screened
 * streaming. */

void *gdft_big_alloc(size_t bytes);
void gdft_big_free(void *mem);

enum {
    _MARIJ_LP = 8,
    _MARIJ_LAUX_MAX = 4,
    _MARIJ_LLOC = _MARIJ_LP,
    _MARIJ_LMAX = _MARIJ_LP + _MARIJ_LLOC,
    _MARIJ_NCOMP = (_MARIJ_LP + 1) * (_MARIJ_LP + 1),
    _MARIJ_MAX_ACOMP = (_MARIJ_LAUX_MAX + 1) * (_MARIJ_LAUX_MAX + 1),
    _MARIJ_NBINS = 8,
    _MARIJ_MAX_TERMS = 1024
};

static const double _MARIJ_PBIN_EDGE[_MARIJ_NBINS] = { 1.6, 2.3, 3.1, 4.0, 5.1, 6.5, 8.5, 12.0 };
static const double _MARIJ_SP_EDGE[2] = { 1.2, 4.5 };
static const double _MARIJ_D_EDGE[2] = { 1.1, 4.5 };
static const double _MARIJ_PI = 3.14159265358979323846;

static const int _MARIJ_CART_N[5] = { 1, 3, 6, 10, 15 };
static const int _MARIJ_CART_POW[5][15][3] = {
    { { 0, 0, 0 } },
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 1 }, { 0, 2, 0 }, { 0, 1, 1 }, { 0, 0, 2 } },
    { { 3, 0, 0 }, { 2, 1, 0 }, { 2, 0, 1 }, { 1, 2, 0 }, { 1, 1, 1 }, { 1, 0, 2 },
      { 0, 3, 0 }, { 0, 2, 1 }, { 0, 1, 2 }, { 0, 0, 3 } },
    { { 4, 0, 0 }, { 3, 1, 0 }, { 3, 0, 1 }, { 2, 2, 0 }, { 2, 1, 1 }, { 2, 0, 2 },
      { 1, 3, 0 }, { 1, 2, 1 }, { 1, 1, 2 }, { 1, 0, 3 }, { 0, 4, 0 }, { 0, 3, 1 },
      { 0, 2, 2 }, { 0, 1, 3 }, { 0, 0, 4 } }
};

typedef struct {
    uint8_t t, u, v, dst;
    double c;
} marij_term_t;

typedef struct {
    int64_t key;
    int32_t pair_idx;
} marij_cell_key_t;

typedef struct {
    double cx, cy, cz, rad, max_rp, max_sh, max_iz, max_ia, max_ce;
    int32_t parent, child[8], nchild, leaf0, leaf1, max_la;
    uint8_t bin_mask;
} marij_node_t;

typedef struct {
    int32_t p_node, a_node;
} marij_tpair_t;

typedef struct {
    int32_t cell, atm;
    uint64_t mask;
} marij_lpair_t;

typedef struct {
    double qk, mp_q, x, y, z, ext;
    int32_t sh, k0, nk, c_row, l, atm, bin;
    int64_t mp_off;
} stream_aux_t;

typedef struct {
    double px, py, pz, ext;
    int32_t atm, bin; /* atm holds spatial cell index in [0..marij_ncells), bin in [0.._MARIJ_NBINS] */
    int64_t mp_off;
} stream_pair_geo_t;

typedef struct {
    int64_t fn3, w3, norb, nbas, natm, n, naux, max_sh, nact, naxsh, tot_nij;
    double tol, max_qp, max_qk_stream;
    gdft_stream_cfg cfg;
    int *atm, *bas;
    double *env;
    int64_t *offs;
    pair3c_t *pairs;         /* row_off stores compact offset into [0..tot_nij) */
    stream_pair_geo_t *pgeo; /* QQR centroid, extent, and MARIJ spatial cell + bin per active pair */
    stream_aux_t *aux;
    int marij_ready, marij_laux, marij_nacomp;
    int64_t marij_ncells, marij_np_mp, marij_na_mp;
    double *marij_cxyz;      /* (marij_ncells, 3) spatial cell centers */
    uint64_t *marij_far;     /* (marij_ncells, natm) bitmask: bit (bp * _MARIJ_NBINS + ba) */
    uint8_t *marij_far_at;   /* (natm * _MARIJ_NBINS, marij_ncells) L1 bitmask over bp for proj */
    double *marij_pmoms;     /* (marij_np_mp, _MARIJ_NCOMP) */
    double *marij_amoms;     /* (marij_na_mp, marij_nacomp) */
    int64_t *marij_cp_bnds;  /* (marij_ncells + 1) CSR offsets of MARIJ pairs per cell */
    int32_t *marij_cp_idx;   /* MARIJ pair indices grouped by cell */
    int64_t marij_p_nnodes, marij_a_nnodes, marij_n_tm2l, marij_n_lm2l;
    marij_node_t *marij_p_nodes, *marij_a_nodes;
    int32_t *marij_p_ord, *marij_a_ord;
    uint8_t *marij_p_bmask, *marij_a_bmask;
    int64_t *marij_tm2l_a_bnds, *marij_tm2l_p_bnds;
    int32_t *marij_tm2l_pa, *marij_tm2l_ap;
    int64_t *marij_lm2l_a_bnds, *marij_lm2l_p_bnds;
    marij_lpair_t *marij_lm2l_by_a, *marij_lm2l_by_p;
    int os_ready, os_is_sph;
    double *boys_tbl;        /* ((_OS_BOYS_N + 1) * _OS_BOYS_STRIDE) precomputed Boys table */
    uint16_t *md_p1;         /* (286) parent-1 index for MD recurrence */
    uint16_t *md_p2;         /* (286) parent-2 index for MD recurrence */
    double *md_c2;           /* (286) parent-2 coefficient for MD recurrence */
    uint16_t *md_add;        /* (84 * 35) Hermite index addition table */
    uint16_t *md_add_t;      /* (35 * 84) transposed Hermite addition table */
    int32_t *os_p_bnds;      /* (nact + 1) primitive-pair CSR */
    uint8_t *os_p_type;      /* (nact) pair angular type in [0..15], or 255 if ineligible */
    double *os_pp;           /* (npp * 12) precomputed primitive pairs */
    double *os_pp_q;         /* (npp) conservative Schwarz bound per primitive pair */
    double *os_pp_rad;       /* (npp) Gaussian extent per primitive pair */
    int32_t *os_a_bnds;      /* (naxsh + 1) aux-primitive CSR */
    uint8_t *os_a_type;      /* (naxsh) lk in [0..4], or 255 if ineligible */
    double *os_ap;           /* (nap * 3) precomputed aux primitives (alpha, inv_a, fac) */
    int64_t md_nap;          /* total atom-grouped MD aux primitives */
    int64_t md_ncint;        /* count of ineligible aux shells (libcint fallback) */
    int32_t *md_atm_lc_bnds; /* (natm * 5 + 1) CSR offsets into md_ap */
    int32_t *md_atm_ord;     /* (natm) atoms sorted by descending aux prim count */
    double *md_atm_max_qk;   /* (natm) max qk per atom */
    double *md_atm_max_mpq;  /* (natm) max mp_q per atom */
    double *md_atm_max_ext;  /* (natm) max extent per atom */
    uint8_t *md_atm_bmask;   /* (natm) bitmask of MARIJ bins on atom */
    double *md_lc_max_qk;    /* (natm * 5) max qk per (atom, lc) */
    int32_t *md_cint_ak;     /* (md_ncint) ineligible aux shell indices */
    int32_t *md_c_off;       /* (naxsh) compact Cartesian offset per aux shell */
    int64_t md_c_tot;        /* total compact Cartesian aux components */
    int32_t md_nlc_max;      /* max active aux angular momentum + 1 (<= _MD_NLC) */
    void *md_ap;             /* (md_nap) stream_md_ap_t array */
    void *opt;
    void (*opt_del)(void **);
} gdft_df_stream;

typedef struct {
    double qd, q, px, py, pz, ext;
    int64_t d_off;
    int32_t i, j, nij, atm, bin, r_idx;
} stream_proj_pair_t;

typedef struct {
    double qc, qk, mp_c, x, y, z, ext;
    int32_t sh, k0, nk, l, atm, bin, ak_idx;
} stream_acc_aux_t;

enum {
    _OS_BOYS_N = 1024,
    _OS_BOYS_NF = 18,
    _OS_BOYS_STRIDE = 19,
    _MD_NLC = 7
};
static const int _MD_OFF[14] = { 0, 1, 4, 10, 20, 35, 56, 84, 120, 165, 220, 286, 364, 455 };
static const int _MD_CART_N[7] = { 1, 3, 6, 10, 15, 21, 28 };
static const double _MD_C2S_5[21][11] = {
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.52946651195696937e-01, 0.0, -4.89238299435250379e-01, 0.0, 6.56382056840170147e-01 },
    { 3.28191028420085074e+00, 0.0, -1.46771489830575108e+00, 0.0, 4.52946651195696937e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 1.75425483680135397e+00, 0.0, -2.39676839248666207e+00, 0.0, 2.07566231488104114e+00, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.05893302391393873e-01, 0.0, 9.78476598870500758e-01, 0.0, -6.56382056840170058e+00 },
    { 0.0, 8.30264925952416455e+00, 0.0, -4.79353678497332414e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.43535981434836302e+00, 0.0, 3.91390639548200303e+00, 0.0, 0.0 },
    { -6.56382056840170058e+00, 0.0, -9.78476598870500758e-01, 0.0, 9.05893302391393873e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 3.50850967360270793e+00, 0.0, 0.0, 0.0, -1.24539738892862477e+01, 0.0 },
    { 0.0, 0.0, 1.17417191864460086e+01, 0.0, -5.43535981434836302e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, -4.67801289813694421e+00, 0.0, 4.79353678497332414e+00, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.52946651195696937e-01, 0.0, 1.46771489830575108e+00, 0.0, 3.28191028420085074e+00 },
    { 0.0, -8.30264925952416455e+00, 0.0, -4.79353678497332414e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.43535981434836302e+00, 0.0, -1.17417191864460086e+01, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 9.58707356994664828e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.62357320956557549e+00, 0.0, 0.0, 0.0, 0.0 },
    { 6.56382056840170147e-01, 0.0, 4.89238299435250379e-01, 0.0, 4.52946651195696937e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 1.75425483680135397e+00, 0.0, 2.39676839248666207e+00, 0.0, 2.07566231488104114e+00, 0.0 },
    { 0.0, 0.0, -3.91390639548200303e+00, 0.0, -5.43535981434836302e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, -4.67801289813694421e+00, 0.0, -4.79353678497332414e+00, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 3.62357320956557549e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 9.35602579627388797e-01, 0.0, 0.0, 0.0, 0.0, 0.0 }
};
static const double _MD_C2S_6[28][13] = {
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.17846011338142109e-01, 0.0, 4.60602629757461801e-01, 0.0, -5.04564900728724064e-01, 0.0, 6.83184105191914415e-01 },
    { 4.09910463115148627e+00, 0.0, -2.01825960291489626e+00, 0.0, 9.21205259514923602e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.91310681259365678e+00, 0.0, -2.76361577854477058e+00, 0.0, 2.36661916223175250e+00, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.53538034014426383e-01, 0.0, 4.60602629757461801e-01, 0.0, 2.52282450364362010e+00, 0.0, -1.02477615778787161e+01 },
    { 0.0, 1.18330958111587634e+01, 0.0, -8.29084733563431087e+00, 0.0, 2.91310681259365678e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.72122820408655830e+00, 0.0, -7.36964207611938882e+00, 0.0, 5.04564900728724197e+00, 0.0, 0.0 },
    { -1.36636821038382887e+01, 0.0, 0.0, 0.0, 1.84241051902984720e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.82621362518731356e+00, 0.0, 5.52723155708954117e+00, 0.0, -2.36661916223175268e+01, 0.0 },
    { 0.0, 0.0, 2.01825960291489679e+01, 0.0, -1.47392841522387776e+01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.16524272503746271e+01, 0.0, 7.36964207611938882e+00, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.53538034014426383e-01, 0.0, -4.60602629757461801e-01, 0.0, 2.52282450364362010e+00, 0.0, 1.02477615778787161e+01 },
    { 0.0, -2.36661916223175268e+01, 0.0, -5.52723155708954117e+00, 0.0, 5.82621362518731356e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.14424564081731166e+01, 0.0, 0.0, 0.0, -3.02738940437234518e+01, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 2.21089262283581647e+01, 0.0, -1.16524272503746271e+01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -7.62830427211541107e+00, 0.0, 7.36964207611938882e+00, 0.0, 0.0, 0.0, 0.0 },
    { 4.09910463115148627e+00, 0.0, 2.01825960291489626e+00, 0.0, 9.21205259514923602e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.91310681259365678e+00, 0.0, 8.29084733563431087e+00, 0.0, 1.18330958111587634e+01, 0.0 },
    { 0.0, 0.0, -2.01825960291489679e+01, 0.0, -1.47392841522387776e+01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.16524272503746271e+01, 0.0, -2.21089262283581647e+01, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 1.47392841522387776e+01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.66097090014985049e+00, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.17846011338142109e-01, 0.0, -4.60602629757461801e-01, 0.0, -5.04564900728724064e-01, 0.0, -6.83184105191914415e-01 },
    { 0.0, 2.36661916223175250e+00, 0.0, 2.76361577854477058e+00, 0.0, 2.91310681259365678e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.72122820408655830e+00, 0.0, 7.36964207611938882e+00, 0.0, 5.04564900728724197e+00, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, -7.36964207611938882e+00, 0.0, -1.16524272503746271e+01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -7.62830427211541107e+00, 0.0, -7.36964207611938882e+00, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 4.66097090014985049e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.01710723628205479e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }
};
typedef struct {
    double al, fac_md, fac_as, qk, mp_q, ext;
    int32_t ak, bin;
} stream_md_ap_t;
static const double _OS_BOYS_TMAX = 36.0;
static const double _OS_BOYS_DT = 36.0 / 1024.0;
static const double _OS_BOYS_INV_DT = 1024.0 / 36.0;

static const int _OS_OFF[8] = { 0, 1, 4, 10, 20, 35, 56, 84 };
static const uint8_t _OS_PT_LA[16] = { 0, 0, 1, 1, 0, 2, 1, 2, 2, 0, 3, 1, 3, 2, 3, 3 };
static const uint8_t _OS_PT_LB[16] = { 0, 1, 0, 1, 2, 0, 2, 1, 2, 3, 0, 3, 1, 3, 2, 3 };
static const uint8_t _OS_AX[84] = { 0, 0, 1, 2, 0, 0, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2 };
static const uint8_t _OS_D1[84] = { 0, 0, 0, 0, 1, 2, 3, 2, 3, 3, 4, 5, 6, 7, 8, 9, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 16, 17, 18, 19, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 30, 31, 32, 33, 34, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 50, 51, 52, 53, 54, 55, 55 };
static const uint8_t _OS_UP[56][3] = { {1,2,3}, {4,5,6}, {5,7,8}, {6,8,9}, {10,11,12}, {11,13,14}, {12,14,15}, {13,16,17}, {14,17,18}, {15,18,19}, {20,21,22}, {21,23,24}, {22,24,25}, {23,26,27}, {24,27,28}, {25,28,29}, {26,30,31}, {27,31,32}, {28,32,33}, {29,33,34}, {35,36,37}, {36,38,39}, {37,39,40}, {38,41,42}, {39,42,43}, {40,43,44}, {41,45,46}, {42,46,47}, {43,47,48}, {44,48,49}, {45,50,51}, {46,51,52}, {47,52,53}, {48,53,54}, {49,54,55}, {56,57,58}, {57,59,60}, {58,60,61}, {59,62,63}, {60,63,64}, {61,64,65}, {62,66,67}, {63,67,68}, {64,68,69}, {65,69,70}, {66,71,72}, {67,72,73}, {68,73,74}, {69,74,75}, {70,75,76}, {71,77,78}, {72,78,79}, {73,79,80}, {74,80,81}, {75,81,82}, {76,82,83} };
static const uint8_t _OS_POW[84][3] = { {0,0,0}, {1,0,0}, {0,1,0}, {0,0,1}, {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2}, {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2}, {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}, {4,0,0}, {3,1,0}, {3,0,1}, {2,2,0}, {2,1,1}, {2,0,2}, {1,3,0}, {1,2,1}, {1,1,2}, {1,0,3}, {0,4,0}, {0,3,1}, {0,2,2}, {0,1,3}, {0,0,4}, {5,0,0}, {4,1,0}, {4,0,1}, {3,2,0}, {3,1,1}, {3,0,2}, {2,3,0}, {2,2,1}, {2,1,2}, {2,0,3}, {1,4,0}, {1,3,1}, {1,2,2}, {1,1,3}, {1,0,4}, {0,5,0}, {0,4,1}, {0,3,2}, {0,2,3}, {0,1,4}, {0,0,5}, {6,0,0}, {5,1,0}, {5,0,1}, {4,2,0}, {4,1,1}, {4,0,2}, {3,3,0}, {3,2,1}, {3,1,2}, {3,0,3}, {2,4,0}, {2,3,1}, {2,2,2}, {2,1,3}, {2,0,4}, {1,5,0}, {1,4,1}, {1,3,2}, {1,2,3}, {1,1,4}, {1,0,5}, {0,6,0}, {0,5,1}, {0,4,2}, {0,3,3}, {0,2,4}, {0,1,5}, {0,0,6} };

static const double _OS_INV_ODD[14] = {
    1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0, 1.0 / 13.0,
    1.0 / 15.0, 1.0 / 17.0, 1.0 / 19.0, 1.0 / 21.0, 1.0 / 23.0, 1.0 / 25.0, 1.0 / 27.0
};

static void os_boys_init_tbl(double *tbl) {
    for (int i = 0; i <= _OS_BOYS_N; i++) {
        const double t = (double)i * _OS_BOYS_DT;
        double *row = tbl + i * _OS_BOYS_STRIDE;
        const double et = exp(-t);
        if (t < 1e-8) {
            for (int m = 0; m < _OS_BOYS_NF; m++)
                row[m] = 1.0 / (double)(2 * m + 1) - t / (double)(2 * m + 3) + 0.5 * t * t / (double)(2 * m + 5);
        } else {
            const double st = sqrt(t);
            const double f0 = 0.5 * sqrt(_MARIJ_PI) * erf(st) / st;
            if (t >= 15.0) {
                row[0] = f0;
                const double inv_2t = 0.5 / t;
                for (int m = 1; m < _OS_BOYS_NF; m++)
                    row[m] = ((double)(2 * m - 1) * row[m - 1] - et) * inv_2t;
            } else {
                double f = 0.0;
                const double two_t = 2.0 * t;
                for (int m = 48; m >= 0; m--) {
                    f = (two_t * f + et) / (double)(2 * m + 1);
                    if (m < _OS_BOYS_NF)
                        row[m] = f;
                }
                row[0] = f0;
            }
        }
        row[_OS_BOYS_NF] = et;
    }
}

static inline void os_boys_eval(const double *restrict tbl, int mmax, double t, double *restrict f) {
    if (t < _OS_BOYS_TMAX) {
        const int idx = (int)(t * _OS_BOYS_INV_DT + 0.5);
        const double h = t - (double)idx * _OS_BOYS_DT;
        const double *restrict row = tbl + idx * _OS_BOYS_STRIDE;
        const double h2 = 0.5 * h * h;
        const double h3 = -(1.0 / 3.0) * h2 * h;
        const double h4 = -0.25 * h3 * h;
        const double h5 = -0.2 * h4 * h;
        const double *restrict rm = row + mmax;
        double fm = rm[0] - h * rm[1] + h2 * rm[2] + h3 * rm[3] + h4 * rm[4] + h5 * rm[5];
        f[mmax] = fm;
        if (mmax > 0) {
            const double h6 = -(1.0 / 6.0) * h5 * h;
            const double et = row[_OS_BOYS_NF] * (1.0 - h + h2 + h3 + h4 + h5 + h6);
            const double two_t = 2.0 * t;
            for (int m = mmax - 1; m >= 0; m--) {
                fm = (two_t * fm + et) * _OS_INV_ODD[m];
                f[m] = fm;
            }
        }
    } else {
        const double inv_t = 1.0 / t;
        double fm = 0.5 * sqrt(_MARIJ_PI * inv_t);
        f[0] = fm;
        for (int m = 1; m <= mmax; m++) {
            fm *= ((double)(2 * m - 1) * 0.5) * inv_t;
            f[m] = fm;
        }
    }
}

static inline void os_c2s_2_1d(const double *restrict c, double *restrict s) {
    s[0] = 1.09254843059207918e+00 * c[1];
    s[1] = 1.09254843059207918e+00 * c[4];
    s[2] = -3.15391565252519990e-01 * (c[0] + c[3]) + 6.30783130505039979e-01 * c[5];
    s[3] = 1.09254843059207918e+00 * c[2];
    s[4] = 5.46274215296039589e-01 * (c[0] - c[3]);
}

static inline void os_c2s_k_blk(const double *restrict cur, int lc, int nij, double *restrict blk) {
    if (lc == 2) {
        const double *restrict c0 = cur + 0 * nij, *restrict c1 = cur + 1 * nij, *restrict c2 = cur + 2 * nij;
        const double *restrict c3 = cur + 3 * nij, *restrict c4 = cur + 4 * nij, *restrict c5 = cur + 5 * nij;
        double *restrict s0 = blk + 0 * nij, *restrict s1 = blk + 1 * nij, *restrict s2 = blk + 2 * nij;
        double *restrict s3 = blk + 3 * nij, *restrict s4 = blk + 4 * nij;
        for (int t = 0; t < nij; t++) {
            s0[t] = 1.09254843059207918e+00 * c1[t];
            s1[t] = 1.09254843059207918e+00 * c4[t];
            s2[t] = -3.15391565252519990e-01 * (c0[t] + c3[t]) + 6.30783130505039979e-01 * c5[t];
            s3[t] = 1.09254843059207918e+00 * c2[t];
            s4[t] = 5.46274215296039589e-01 * (c0[t] - c3[t]);
        }
    } else if (lc == 3) {
        const double *restrict c0 = cur + 0 * nij, *restrict c1 = cur + 1 * nij, *restrict c2 = cur + 2 * nij;
        const double *restrict c3 = cur + 3 * nij, *restrict c4 = cur + 4 * nij, *restrict c5 = cur + 5 * nij;
        const double *restrict c6 = cur + 6 * nij, *restrict c7 = cur + 7 * nij, *restrict c8 = cur + 8 * nij;
        const double *restrict c9 = cur + 9 * nij;
        double *restrict s0 = blk + 0 * nij, *restrict s1 = blk + 1 * nij, *restrict s2 = blk + 2 * nij;
        double *restrict s3 = blk + 3 * nij, *restrict s4 = blk + 4 * nij, *restrict s5 = blk + 5 * nij;
        double *restrict s6 = blk + 6 * nij;
        for (int t = 0; t < nij; t++) {
            s0[t] = 1.77013076977993045e+00 * c1[t] - 5.90043589926643519e-01 * c6[t];
            s1[t] = 2.89061144264055425e+00 * c4[t];
            s2[t] = -4.57045799464465718e-01 * (c1[t] + c6[t]) + 1.82818319785786287e+00 * c8[t];
            s3[t] = -1.11952899777034620e+00 * (c2[t] + c7[t]) + 7.46352665180230801e-01 * c9[t];
            s4[t] = -4.57045799464465718e-01 * (c0[t] + c3[t]) + 1.82818319785786287e+00 * c5[t];
            s5[t] = 1.44530572132027713e+00 * (c2[t] - c7[t]);
            s6[t] = 5.90043589926643519e-01 * c0[t] - 1.77013076977993045e+00 * c3[t];
        }
    } else {
        const double *restrict tk = (lc == 4) ? &_C2S_4[0][0]
            : (lc == 5) ? &_MD_C2S_5[0][0] : &_MD_C2S_6[0][0];
        const int nsk = 2 * lc + 1, nck = _MD_CART_N[lc];
        for (int sk = 0; sk < nsk; sk++) {
            double *restrict dk = blk + sk * nij;
            memset(dk, 0, (size_t)nij * sizeof(double));
            for (int ck = 0; ck < nck; ck++) {
                const double w = tk[ck * nsk + sk];
                if (w == 0.0)
                    continue;
                const double *restrict sc = cur + ck * nij;
                for (int t = 0; t < nij; t++)
                    dk[t] += w * sc[t];
            }
        }
    }
}

static void stream_os_hrr_c2s(const double *restrict ec, int la, int lb, int lc, int swapped,
    int is_sph, const double ab[3], double *restrict blk) {
    const int lhi = swapped ? lb : la, llo = swapped ? la : lb;
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[la + lb + 1] - e_start;
    const int na_c = _MARIJ_CART_N[lhi], nb_c = _MARIJ_CART_N[llo], nc_c = _MARIJ_CART_N[lc];
    const int ni_c = _MARIJ_CART_N[la], nj_c = _MARIJ_CART_N[lb];
    const int ni_s = (is_sph && la >= 2) ? (2 * la + 1) : ni_c;
    const int nj_s = (is_sph && lb >= 2) ? (2 * lb + 1) : nj_c;
    double ab_c[15 * 10 * 10];
    if (llo == 0) {
        memcpy(ab_c, ec, (size_t)(nc_c * na_c) * sizeof(double));
    } else if (llo == 1) {
        for (int c = 0; c < nc_c; c++) {
            const double *restrict ecc = ec + c * n_e;
            double *restrict dst = ab_c + c * na_c * 3;
            for (int a = 0; a < na_c; a++) {
                const int e = e_start + a;
                const double base = ecc[a];
                dst[a * 3 + 0] = ecc[_OS_UP[e][0] - e_start] + ab[0] * base;
                dst[a * 3 + 1] = ecc[_OS_UP[e][1] - e_start] + ab[1] * base;
                dst[a * 3 + 2] = ecc[_OS_UP[e][2] - e_start] + ab[2] * base;
            }
        }
    } else if (llo == 2) {
        double ep[25 * 3];
        const int n_ep = _OS_OFF[lhi + 2] - e_start;
        for (int c = 0; c < nc_c; c++) {
            const double *restrict ecc = ec + c * n_e;
            for (int er = 0; er < n_ep; er++) {
                const int e = e_start + er;
                const double base = ecc[er];
                ep[er * 3 + 0] = ecc[_OS_UP[e][0] - e_start] + ab[0] * base;
                ep[er * 3 + 1] = ecc[_OS_UP[e][1] - e_start] + ab[1] * base;
                ep[er * 3 + 2] = ecc[_OS_UP[e][2] - e_start] + ab[2] * base;
            }
            double *restrict dst = ab_c + c * na_c * 6;
            for (int a = 0; a < na_c; a++) {
                const int e = e_start + a;
                for (int b = 0; b < 6; b++) {
                    const int ax = _OS_AX[4 + b], b1 = _OS_D1[4 + b] - 1;
                    dst[a * 6 + b] = ep[(_OS_UP[e][ax] - e_start) * 3 + b1] + ab[ax] * ep[a * 3 + b1];
                }
            }
        }
    } else {
        double ep1[46 * 3], ep2[25 * 6];
        const int n_ep1 = _OS_OFF[lhi + 3] - e_start;
        const int n_ep2 = _OS_OFF[lhi + 2] - e_start;
        for (int c = 0; c < nc_c; c++) {
            const double *restrict ecc = ec + c * n_e;
            for (int er = 0; er < n_ep1; er++) {
                const int e = e_start + er;
                const double base = ecc[er];
                ep1[er * 3 + 0] = ecc[_OS_UP[e][0] - e_start] + ab[0] * base;
                ep1[er * 3 + 1] = ecc[_OS_UP[e][1] - e_start] + ab[1] * base;
                ep1[er * 3 + 2] = ecc[_OS_UP[e][2] - e_start] + ab[2] * base;
            }
            for (int er = 0; er < n_ep2; er++) {
                const int e = e_start + er;
                for (int b = 0; b < 6; b++) {
                    const int ax = _OS_AX[4 + b], b1 = _OS_D1[4 + b] - 1;
                    ep2[er * 6 + b] = ep1[(_OS_UP[e][ax] - e_start) * 3 + b1] + ab[ax] * ep1[er * 3 + b1];
                }
            }
            double *restrict dst = ab_c + c * na_c * 10;
            for (int a = 0; a < na_c; a++) {
                const int e = e_start + a;
                for (int b = 0; b < 10; b++) {
                    const int ax = _OS_AX[10 + b], b2 = _OS_D1[10 + b] - 4;
                    dst[a * 10 + b] = ep2[(_OS_UP[e][ax] - e_start) * 6 + b2] + ab[ax] * ep2[a * 6 + b2];
                }
            }
        }
    }
    double ij_c[15 * 10 * 10];
    const double *src = ab_c;
    if (swapped && na_c > 1 && nb_c > 1) {
        for (int c = 0; c < nc_c; c++) {
            const double *restrict sc = ab_c + c * na_c * nb_c;
            double *restrict dc = ij_c + c * ni_c * nj_c;
            for (int b = 0; b < nb_c; b++)
                for (int a = 0; a < na_c; a++)
                    dc[b * na_c + a] = sc[a * nb_c + b];
        }
        src = ij_c;
    }
    if (!is_sph || (la < 2 && lb < 2 && lc < 2)) {
        memcpy(blk, src, (size_t)(nc_c * ni_c * nj_c) * sizeof(double));
        return;
    }
    double tmp1[15 * 10 * 10], tmp2[15 * 10 * 10];
    const double *cur = src;
    if (lb >= 2) {
        const int rows = nc_c * ni_c;
        if (lb == 2) {
            for (int r = 0; r < rows; r++)
                os_c2s_2_1d(cur + r * 6, tmp1 + r * 5);
        } else {
            const double *restrict tk = &_C2S_3[0][0];
            for (int r = 0; r < rows; r++) {
                const double *restrict sc = cur + r * 10;
                double *restrict ds = tmp1 + r * 7;
                for (int sj = 0; sj < 7; sj++) {
                    double sum = 0.0;
                    for (int cj = 0; cj < 10; cj++)
                        sum += tk[cj * 7 + sj] * sc[cj];
                    ds[sj] = sum;
                }
            }
        }
        cur = tmp1;
    }
    if (la >= 2) {
        double *dst = (cur == tmp1) ? tmp2 : tmp1;
        if (la == 2) {
            for (int c = 0; c < nc_c; c++) {
                const double *restrict sc = cur + c * 6 * nj_s;
                double *restrict dc = dst + c * 5 * nj_s;
                for (int sj = 0; sj < nj_s; sj++) {
                    const double c0 = sc[0 * nj_s + sj], c1 = sc[1 * nj_s + sj], c2 = sc[2 * nj_s + sj];
                    const double c3 = sc[3 * nj_s + sj], c4 = sc[4 * nj_s + sj], c5 = sc[5 * nj_s + sj];
                    dc[0 * nj_s + sj] = 1.09254843059207918e+00 * c1;
                    dc[1 * nj_s + sj] = 1.09254843059207918e+00 * c4;
                    dc[2 * nj_s + sj] = -3.15391565252519990e-01 * (c0 + c3) + 6.30783130505039979e-01 * c5;
                    dc[3 * nj_s + sj] = 1.09254843059207918e+00 * c2;
                    dc[4 * nj_s + sj] = 5.46274215296039589e-01 * (c0 - c3);
                }
            }
        } else {
            const double *restrict tk = &_C2S_3[0][0];
            for (int c = 0; c < nc_c; c++) {
                const double *restrict sc = cur + c * 10 * nj_s;
                double *restrict dc = dst + c * 7 * nj_s;
                for (int si = 0; si < 7; si++) {
                    for (int sj = 0; sj < nj_s; sj++) {
                        double sum = 0.0;
                        for (int ci = 0; ci < 10; ci++)
                            sum += tk[ci * 7 + si] * sc[ci * nj_s + sj];
                        dc[si * nj_s + sj] = sum;
                    }
                }
            }
        }
        cur = dst;
    }
    const int nij_s = ni_s * nj_s;
    if (lc >= 2)
        os_c2s_k_blk(cur, lc, nij_s, blk);
    else
        memcpy(blk, cur, (size_t)(nc_c * nij_s) * sizeof(double));
}

static inline void os_s2c_2_1d(const double *restrict s, double *restrict c) {
    c[0] = -3.15391565252519990e-01 * s[2] + 5.46274215296039589e-01 * s[4];
    c[1] = 1.09254843059207918e+00 * s[0];
    c[2] = 1.09254843059207918e+00 * s[3];
    c[3] = -3.15391565252519990e-01 * s[2] - 5.46274215296039589e-01 * s[4];
    c[4] = 1.09254843059207918e+00 * s[1];
    c[5] = 6.30783130505039979e-01 * s[2];
}

static inline void os_s2c_k(const double *restrict s, int lc, int is_sph, double *restrict c) {
    const int nc = _MD_CART_N[lc];
    if (!is_sph || lc < 2) {
        memcpy(c, s, (size_t)nc * sizeof(double));
        return;
    }
    if (lc == 2) {
        os_s2c_2_1d(s, c);
        return;
    }
    const double *restrict tk = (lc == 3) ? &_C2S_3[0][0]
        : (lc == 4) ? &_C2S_4[0][0]
        : (lc == 5) ? &_MD_C2S_5[0][0] : &_MD_C2S_6[0][0];
    const int nsk = 2 * lc + 1;
    for (int ck = 0; ck < nc; ck++) {
        double sum = 0.0;
        for (int sk = 0; sk < nsk; sk++)
            sum += tk[ck * nsk + sk] * s[sk];
        c[ck] = sum;
    }
}

static void stream_os_d2e(const double *restrict dp, int la, int lb, int swapped, int is_sph,
    const double ab[3], double *restrict de) {
    const int lhi = swapped ? lb : la, llo = swapped ? la : lb;
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[la + lb + 1] - e_start;
    const int na_c = _MARIJ_CART_N[lhi], nb_c = _MARIJ_CART_N[llo];
    const int ni_c = _MARIJ_CART_N[la], nj_c = _MARIJ_CART_N[lb];
    const int nj_s = (is_sph && lb >= 2) ? (2 * lb + 1) : nj_c;
    double tmp1[100], tmp2[100], d_ab[100];
    const double *cur = dp;
    if (is_sph && la >= 2) {
        if (la == 2) {
            for (int sj = 0; sj < nj_s; sj++) {
                double col_s[5], col_c[6];
                for (int si = 0; si < 5; si++)
                    col_s[si] = cur[si * nj_s + sj];
                os_s2c_2_1d(col_s, col_c);
                for (int ci = 0; ci < 6; ci++)
                    tmp1[ci * nj_s + sj] = col_c[ci];
            }
        } else {
            const double *restrict tk = &_C2S_3[0][0];
            for (int sj = 0; sj < nj_s; sj++) {
                for (int ci = 0; ci < 10; ci++) {
                    double sum = 0.0;
                    for (int si = 0; si < 7; si++)
                        sum += tk[ci * 7 + si] * cur[si * nj_s + sj];
                    tmp1[ci * nj_s + sj] = sum;
                }
            }
        }
        cur = tmp1;
    }
    if (is_sph && lb >= 2) {
        if (lb == 2) {
            for (int ci = 0; ci < ni_c; ci++)
                os_s2c_2_1d(cur + ci * 5, tmp2 + ci * 6);
        } else {
            const double *restrict tk = &_C2S_3[0][0];
            for (int ci = 0; ci < ni_c; ci++) {
                const double *restrict sr = cur + ci * 7;
                double *restrict dr = tmp2 + ci * 10;
                for (int cj = 0; cj < 10; cj++) {
                    double sum = 0.0;
                    for (int sj = 0; sj < 7; sj++)
                        sum += tk[cj * 7 + sj] * sr[sj];
                    dr[cj] = sum;
                }
            }
        }
        cur = tmp2;
    }
    const double *src = cur;
    if (swapped && na_c > 1 && nb_c > 1) {
        for (int b = 0; b < nb_c; b++)
            for (int a = 0; a < na_c; a++)
                d_ab[a * nb_c + b] = cur[b * na_c + a];
        src = d_ab;
    }
    memset(de, 0, (size_t)n_e * sizeof(double));
    if (llo == 0) {
        memcpy(de, src, (size_t)na_c * sizeof(double));
    } else if (llo == 1) {
        for (int a = 0; a < na_c; a++) {
            const int e = e_start + a;
            for (int ax = 0; ax < 3; ax++) {
                const double v = src[a * 3 + ax];
                de[_OS_UP[e][ax] - e_start] += v;
                de[a] += ab[ax] * v;
            }
        }
    } else if (llo == 2) {
        double dep[25 * 3];
        const int n_ep = _OS_OFF[lhi + 2] - e_start;
        memset(dep, 0, (size_t)(n_ep * 3) * sizeof(double));
        for (int a = 0; a < na_c; a++) {
            const int e = e_start + a;
            for (int b = 0; b < 6; b++) {
                const double v = src[a * 6 + b];
                const int ax = _OS_AX[4 + b], b1 = _OS_D1[4 + b] - 1;
                dep[(_OS_UP[e][ax] - e_start) * 3 + b1] += v;
                dep[a * 3 + b1] += ab[ax] * v;
            }
        }
        for (int er = 0; er < n_ep; er++) {
            const int e = e_start + er;
            for (int ax = 0; ax < 3; ax++) {
                const double v = dep[er * 3 + ax];
                de[_OS_UP[e][ax] - e_start] += v;
                de[er] += ab[ax] * v;
            }
        }
    } else {
        double dep2[25 * 6], dep1[46 * 3];
        const int n_ep2 = _OS_OFF[lhi + 2] - e_start;
        const int n_ep1 = _OS_OFF[lhi + 3] - e_start;
        memset(dep2, 0, (size_t)(n_ep2 * 6) * sizeof(double));
        memset(dep1, 0, (size_t)(n_ep1 * 3) * sizeof(double));
        for (int a = 0; a < na_c; a++) {
            const int e = e_start + a;
            for (int b = 0; b < 10; b++) {
                const double v = src[a * 10 + b];
                const int ax = _OS_AX[10 + b], b2 = _OS_D1[10 + b] - 4;
                dep2[(_OS_UP[e][ax] - e_start) * 6 + b2] += v;
                dep2[a * 6 + b2] += ab[ax] * v;
            }
        }
        for (int er = 0; er < n_ep2; er++) {
            const int e = e_start + er;
            for (int b = 0; b < 6; b++) {
                const double v = dep2[er * 6 + b];
                const int ax = _OS_AX[4 + b], b1 = _OS_D1[4 + b] - 1;
                dep1[(_OS_UP[e][ax] - e_start) * 3 + b1] += v;
                dep1[er * 3 + b1] += ab[ax] * v;
            }
        }
        for (int er = 0; er < n_ep1; er++) {
            const int e = e_start + er;
            for (int ax = 0; ax < 3; ax++) {
                const double v = dep1[er * 3 + ax];
                de[_OS_UP[e][ax] - e_start] += v;
                de[er] += ab[ax] * v;
            }
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON)
typedef float64x2_t os_v2_t;
static inline os_v2_t os_v2_set1(double x) { return vdupq_n_f64(x); }
static inline os_v2_t os_v2_set2(double a, double b) { return vsetq_lane_f64(b, vdupq_n_f64(a), 1); }
static inline os_v2_t os_v2_add(os_v2_t a, os_v2_t b) { return vaddq_f64(a, b); }
static inline os_v2_t os_v2_sub(os_v2_t a, os_v2_t b) { return vsubq_f64(a, b); }
static inline os_v2_t os_v2_mul(os_v2_t a, os_v2_t b) { return vmulq_f64(a, b); }
static inline os_v2_t os_v2_div(os_v2_t a, os_v2_t b) { return vdivq_f64(a, b); }
static inline os_v2_t os_v2_sqrt(os_v2_t a) { return vsqrtq_f64(a); }
static inline os_v2_t os_v2_fma(os_v2_t acc, os_v2_t a, os_v2_t b) { return vfmaq_f64(acc, a, b); }
static inline double os_v2_hsum(os_v2_t v) { return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1); }
static inline double os_v2_lane0(os_v2_t v) { return vgetq_lane_f64(v, 0); }
static inline double os_v2_lane1(os_v2_t v) { return vgetq_lane_f64(v, 1); }

typedef struct { float64x2_t lo, hi; } os_v4_t;
static inline os_v4_t os_v4_set1(double x) { float64x2_t v = vdupq_n_f64(x); return (os_v4_t) { v, v }; }
static inline os_v4_t os_v4_set4(double a, double b, double c, double d) {
    return (os_v4_t) { vsetq_lane_f64(b, vdupq_n_f64(a), 1), vsetq_lane_f64(d, vdupq_n_f64(c), 1) };
}
static inline os_v4_t os_v4_load(const double *p) { return (os_v4_t) { vld1q_f64(p), vld1q_f64(p + 2) }; }
static inline os_v4_t os_v4_add(os_v4_t a, os_v4_t b) { return (os_v4_t) { vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi) }; }
static inline os_v4_t os_v4_sub(os_v4_t a, os_v4_t b) { return (os_v4_t) { vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi) }; }
static inline os_v4_t os_v4_mul(os_v4_t a, os_v4_t b) { return (os_v4_t) { vmulq_f64(a.lo, b.lo), vmulq_f64(a.hi, b.hi) }; }
static inline os_v4_t os_v4_div(os_v4_t a, os_v4_t b) { return (os_v4_t) { vdivq_f64(a.lo, b.lo), vdivq_f64(a.hi, b.hi) }; }
static inline os_v4_t os_v4_sqrt(os_v4_t a) { return (os_v4_t) { vsqrtq_f64(a.lo), vsqrtq_f64(a.hi) }; }
static inline os_v4_t os_v4_fma(os_v4_t acc, os_v4_t a, os_v4_t b) { return (os_v4_t) { vfmaq_f64(acc.lo, a.lo, b.lo), vfmaq_f64(acc.hi, a.hi, b.hi) }; }
static inline double os_v4_hsum(os_v4_t v) {
    float64x2_t s = vaddq_f64(v.lo, v.hi);
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}
static inline double os_v4_lane0(os_v4_t v) { return vgetq_lane_f64(v.lo, 0); }
static inline double os_v4_lane1(os_v4_t v) { return vgetq_lane_f64(v.lo, 1); }
static inline double os_v4_lane2(os_v4_t v) { return vgetq_lane_f64(v.hi, 0); }
static inline double os_v4_lane3(os_v4_t v) { return vgetq_lane_f64(v.hi, 1); }
#elif defined(__AVX2__) && defined(__FMA__)
typedef __m128d os_v2_t;
static inline os_v2_t os_v2_set1(double x) { return _mm_set1_pd(x); }
static inline os_v2_t os_v2_set2(double a, double b) { return _mm_set_pd(b, a); }
static inline os_v2_t os_v2_add(os_v2_t a, os_v2_t b) { return _mm_add_pd(a, b); }
static inline os_v2_t os_v2_sub(os_v2_t a, os_v2_t b) { return _mm_sub_pd(a, b); }
static inline os_v2_t os_v2_mul(os_v2_t a, os_v2_t b) { return _mm_mul_pd(a, b); }
static inline os_v2_t os_v2_div(os_v2_t a, os_v2_t b) { return _mm_div_pd(a, b); }
static inline os_v2_t os_v2_sqrt(os_v2_t a) { return _mm_sqrt_pd(a); }
static inline os_v2_t os_v2_fma(os_v2_t acc, os_v2_t a, os_v2_t b) { return _mm_fmadd_pd(a, b, acc); }
static inline double os_v2_hsum(os_v2_t v) { return _mm_cvtsd_f64(v) + _mm_cvtsd_f64(_mm_unpackhi_pd(v, v)); }
static inline double os_v2_lane0(os_v2_t v) { return _mm_cvtsd_f64(v); }
static inline double os_v2_lane1(os_v2_t v) { return _mm_cvtsd_f64(_mm_unpackhi_pd(v, v)); }

typedef __m256d os_v4_t;
static inline os_v4_t os_v4_set1(double x) { return _mm256_set1_pd(x); }
static inline os_v4_t os_v4_set4(double a, double b, double c, double d) { return _mm256_set_pd(d, c, b, a); }
static inline os_v4_t os_v4_load(const double *p) { return _mm256_loadu_pd(p); }
static inline os_v4_t os_v4_add(os_v4_t a, os_v4_t b) { return _mm256_add_pd(a, b); }
static inline os_v4_t os_v4_sub(os_v4_t a, os_v4_t b) { return _mm256_sub_pd(a, b); }
static inline os_v4_t os_v4_mul(os_v4_t a, os_v4_t b) { return _mm256_mul_pd(a, b); }
static inline os_v4_t os_v4_div(os_v4_t a, os_v4_t b) { return _mm256_div_pd(a, b); }
static inline os_v4_t os_v4_sqrt(os_v4_t a) { return _mm256_sqrt_pd(a); }
static inline os_v4_t os_v4_fma(os_v4_t acc, os_v4_t a, os_v4_t b) { return _mm256_fmadd_pd(a, b, acc); }
static inline double os_v4_hsum(os_v4_t v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
}
static inline double os_v4_lane0(os_v4_t v) { return _mm_cvtsd_f64(_mm256_castpd256_pd128(v)); }
static inline double os_v4_lane1(os_v4_t v) { __m128d lo = _mm256_castpd256_pd128(v); return _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)); }
static inline double os_v4_lane2(os_v4_t v) { return _mm_cvtsd_f64(_mm256_extractf128_pd(v, 1)); }
static inline double os_v4_lane3(os_v4_t v) { __m128d hi = _mm256_extractf128_pd(v, 1); return _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi)); }
#else
typedef struct { double lo, hi; } os_v2_t;
static inline os_v2_t os_v2_set1(double x) { return (os_v2_t) { x, x }; }
static inline os_v2_t os_v2_set2(double a, double b) { return (os_v2_t) { a, b }; }
static inline os_v2_t os_v2_add(os_v2_t a, os_v2_t b) { return (os_v2_t) { a.lo + b.lo, a.hi + b.hi }; }
static inline os_v2_t os_v2_sub(os_v2_t a, os_v2_t b) { return (os_v2_t) { a.lo - b.lo, a.hi - b.hi }; }
static inline os_v2_t os_v2_mul(os_v2_t a, os_v2_t b) { return (os_v2_t) { a.lo * b.lo, a.hi * b.hi }; }
static inline os_v2_t os_v2_div(os_v2_t a, os_v2_t b) { return (os_v2_t) { a.lo / b.lo, a.hi / b.hi }; }
static inline os_v2_t os_v2_sqrt(os_v2_t a) { return (os_v2_t) { sqrt(a.lo), sqrt(a.hi) }; }
static inline os_v2_t os_v2_fma(os_v2_t acc, os_v2_t a, os_v2_t b) { return (os_v2_t) { acc.lo + a.lo * b.lo, acc.hi + a.hi * b.hi }; }
static inline double os_v2_hsum(os_v2_t v) { return v.lo + v.hi; }
static inline double os_v2_lane0(os_v2_t v) { return v.lo; }
static inline double os_v2_lane1(os_v2_t v) { return v.hi; }

typedef struct { double v[4]; } os_v4_t;
static inline os_v4_t os_v4_set1(double x) { return (os_v4_t) { { x, x, x, x } }; }
static inline os_v4_t os_v4_set4(double a, double b, double c, double d) { return (os_v4_t) { { a, b, c, d } }; }
static inline os_v4_t os_v4_load(const double *p) { return (os_v4_t) { { p[0], p[1], p[2], p[3] } }; }
static inline os_v4_t os_v4_add(os_v4_t a, os_v4_t b) { return (os_v4_t) { { a.v[0]+b.v[0], a.v[1]+b.v[1], a.v[2]+b.v[2], a.v[3]+b.v[3] } }; }
static inline os_v4_t os_v4_sub(os_v4_t a, os_v4_t b) { return (os_v4_t) { { a.v[0]-b.v[0], a.v[1]-b.v[1], a.v[2]-b.v[2], a.v[3]-b.v[3] } }; }
static inline os_v4_t os_v4_mul(os_v4_t a, os_v4_t b) { return (os_v4_t) { { a.v[0]*b.v[0], a.v[1]*b.v[1], a.v[2]*b.v[2], a.v[3]*b.v[3] } }; }
static inline os_v4_t os_v4_div(os_v4_t a, os_v4_t b) { return (os_v4_t) { { a.v[0]/b.v[0], a.v[1]/b.v[1], a.v[2]/b.v[2], a.v[3]/b.v[3] } }; }
static inline os_v4_t os_v4_sqrt(os_v4_t a) { return (os_v4_t) { { sqrt(a.v[0]), sqrt(a.v[1]), sqrt(a.v[2]), sqrt(a.v[3]) } }; }
static inline os_v4_t os_v4_fma(os_v4_t acc, os_v4_t a, os_v4_t b) {
    return (os_v4_t) { { acc.v[0]+a.v[0]*b.v[0], acc.v[1]+a.v[1]*b.v[1], acc.v[2]+a.v[2]*b.v[2], acc.v[3]+a.v[3]*b.v[3] } };
}
static inline double os_v4_hsum(os_v4_t v) { return (v.v[0] + v.v[1]) + (v.v[2] + v.v[3]); }
static inline double os_v4_lane0(os_v4_t v) { return v.v[0]; }
static inline double os_v4_lane1(os_v4_t v) { return v.v[1]; }
static inline double os_v4_lane2(os_v4_t v) { return v.v[2]; }
static inline double os_v4_lane3(os_v4_t v) { return v.v[3]; }
#endif

static int stream_md_init_tbls(gdft_df_stream *s) {
    uint16_t *p1 = calloc(455, sizeof(uint16_t));
    uint16_t *p2 = calloc(455, sizeof(uint16_t));
    double *c2 = calloc(455, sizeof(double));
    uint16_t *add = malloc((size_t)(84 * 84) * sizeof(uint16_t));
    uint16_t *add_t = malloc((size_t)(84 * 84) * sizeof(uint16_t));
    if (!p1 || !p2 || !c2 || !add || !add_t) {
        free(p1); free(p2); free(c2); free(add); free(add_t);
        return 0;
    }
    int idx_map[13][13][13];
    int pow_t[455], pow_u[455], pow_v[455];
    int pos = 0;
    for (int l = 0; l <= 12; l++) {
        for (int t = l; t >= 0; t--) {
            for (int u = l - t; u >= 0; u--) {
                const int v = l - t - u;
                idx_map[t][u][v] = pos;
                pow_t[pos] = t;
                pow_u[pos] = u;
                pow_v[pos] = v;
                pos++;
            }
        }
    }
    for (int i = 1; i < 455; i++) {
        const int t = pow_t[i], u = pow_u[i], v = pow_v[i];
        if (t > 0) {
            p1[i] = (uint16_t)idx_map[t - 1][u][v];
            if (t >= 2) { p2[i] = (uint16_t)idx_map[t - 2][u][v]; c2[i] = (double)(t - 1); }
        } else if (u > 0) {
            p1[i] = (uint16_t)idx_map[0][u - 1][v];
            if (u >= 2) { p2[i] = (uint16_t)idx_map[0][u - 2][v]; c2[i] = (double)(u - 1); }
        } else {
            p1[i] = (uint16_t)idx_map[0][0][v - 1];
            if (v >= 2) { p2[i] = (uint16_t)idx_map[0][0][v - 2]; c2[i] = (double)(v - 1); }
        }
    }
    for (int e = 0; e < 84; e++) {
        for (int c = 0; c < 84; c++) {
            const uint16_t v = (uint16_t)idx_map[pow_t[e] + pow_t[c]][pow_u[e] + pow_u[c]][pow_v[e] + pow_v[c]];
            add[e * 84 + c] = v;
            add_t[c * 84 + e] = v;
        }
    }
    s->md_p1 = p1;
    s->md_p2 = p2;
    s->md_c2 = c2;
    s->md_add = add;
    s->md_add_t = add_t;
    return 1;
}

static inline void md_e1d(int le, double pa, double h_iz, double e1[7][7]) {
    e1[0][0] = 1.0;
    for (int n = 0; n < le; n++) {
        e1[n + 1][0] = pa * e1[n][0] + (n >= 1 ? e1[n][1] : 0.0);
        for (int t = 1; t <= n; t++)
            e1[n + 1][t] = h_iz * e1[n][t - 1] + pa * e1[n][t] + (t < n ? (double)(t + 1) * e1[n][t + 1] : 0.0);
        e1[n + 1][n + 1] = h_iz * e1[n][n];
    }
}

static inline void md_de2dh(int lhi, int le, double pax, double pay, double paz,
    double h_iz, double fab, const double *restrict de, double *restrict dh) {
    if (le == 0) {
        dh[0] = fab * de[0];
        return;
    }
    double ex[7][7], ey[7][7], ez[7][7];
    md_e1d(le, pax, h_iz, ex);
    md_e1d(le, pay, h_iz, ey);
    md_e1d(le, paz, h_iz, ez);
    double d3[7][7][7], tz[7][7][7], ty[7][7][7];
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[le + 1] - e_start;
    for (int a = 0; a <= le; a++)
        for (int b = 0; b <= le - a; b++)
            for (int c = 0; c <= le - a - b; c++)
                d3[a][b][c] = 0.0;
    for (int e = 0; e < n_e; e++)
        d3[_OS_POW[e_start + e][0]][_OS_POW[e_start + e][1]][_OS_POW[e_start + e][2]] = de[e];
    for (int a = 0; a <= le; a++) {
        for (int b = 0; b <= le - a; b++) {
            const int cmax = le - a - b;
            for (int v = 0; v <= cmax; v++) {
                double s = 0.0;
                for (int c = v; c <= cmax; c++)
                    s += d3[a][b][c] * ez[c][v];
                tz[a][b][v] = s;
            }
        }
    }
    for (int a = 0; a <= le; a++) {
        for (int v = 0; v <= le - a; v++) {
            const int bmax = le - a - v;
            for (int u = 0; u <= bmax; u++) {
                double s = 0.0;
                for (int b = u; b <= bmax; b++)
                    s += tz[a][b][v] * ey[b][u];
                ty[a][u][v] = s;
            }
        }
    }
    int pos = 0;
    for (int l = 0; l <= le; l++) {
        for (int t = l; t >= 0; t--) {
            for (int u = l - t; u >= 0; u--) {
                const int v = l - t - u;
                const int amax = le - u - v;
                double s = 0.0;
                for (int a = t; a <= amax; a++)
                    s += ty[a][u][v] * ex[a][t];
                dh[pos++] = fab * s;
            }
        }
    }
}

static inline void md_jh2je_add(int lhi, int le, double pax, double pay, double paz,
    double h_iz, double fab, const double *restrict jh, double *restrict je) {
    if (le == 0) {
        je[0] += fab * jh[0];
        return;
    }
    double ex[7][7], ey[7][7], ez[7][7];
    md_e1d(le, pax, h_iz, ex);
    md_e1d(le, pay, h_iz, ey);
    md_e1d(le, paz, h_iz, ez);
    double h3[7][7][7], tx[7][7][7], ty[7][7][7];
    int pos = 0;
    for (int l = 0; l <= le; l++)
        for (int t = l; t >= 0; t--)
            for (int u = l - t; u >= 0; u--)
                h3[t][u][l - t - u] = jh[pos++];
    for (int a = 0; a <= le; a++) {
        for (int u = 0; u <= le - a; u++) {
            for (int v = 0; v <= le - a - u; v++) {
                double s = 0.0;
                for (int t = 0; t <= a; t++)
                    s += ex[a][t] * h3[t][u][v];
                tx[a][u][v] = s;
            }
        }
    }
    for (int a = 0; a <= le; a++) {
        for (int b = 0; b <= le - a; b++) {
            for (int v = 0; v <= le - a - b; v++) {
                double s = 0.0;
                for (int u = 0; u <= b; u++)
                    s += ey[b][u] * tx[a][u][v];
                ty[a][b][v] = s;
            }
        }
    }
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[le + 1] - e_start;
    for (int e = 0; e < n_e; e++) {
        const int a = _OS_POW[e_start + e][0], b = _OS_POW[e_start + e][1], c = _OS_POW[e_start + e][2];
        double s = 0.0;
        for (int v = 0; v <= c; v++)
            s += ez[c][v] * ty[a][b][v];
        je[e] += fab * s;
    }
}

static inline void md_boys_eval_w1(const double *restrict tbl, int mmax, double z, double r2,
    double al, double fac, double *restrict b) {
    const double iza = 1.0 / (z + al);
    const double rho = (z * al) * iza;
    const double t = rho * r2;
    const double w = fac * sqrt(iza);
    const double sc = -2.0 * rho;
    double f[14];
    os_boys_eval(tbl, mmax, t, f);
    double cur = w;
    b[0] = cur * f[0];
    for (int m = 1; m <= mmax; m++) {
        cur *= sc;
        b[m] = cur * f[m];
    }
}

static inline void md_r_eval_w1(const gdft_df_stream *s, int ltot, int lmin,
    double pcx, double pcy, double pcz, const double *restrict b, double *restrict r) {
    if (ltot == 0) { r[0] = b[0]; return; }
    if (ltot == 1) {
        r[0] = b[0]; r[1] = pcx * b[1]; r[2] = pcy * b[1]; r[3] = pcz * b[1];
        return;
    }
    if (ltot == 2) {
        const double b1 = b[1], b2 = b[2];
        const double x2 = pcx * b2, y2 = pcy * b2, z2 = pcz * b2;
        r[0] = b[0]; r[1] = pcx * b1; r[2] = pcy * b1; r[3] = pcz * b1;
        r[4] = b1 + pcx * x2; r[5] = pcx * y2; r[6] = pcx * z2;
        r[7] = b1 + pcy * y2; r[8] = pcy * z2; r[9] = b1 + pcz * z2;
        return;
    }
    if (ltot == 3) {
        const double b1 = b[1], b2 = b[2], b3 = b[3];
        const double x3 = pcx * b3, y3 = pcy * b3, z3 = pcz * b3;
        const double xx2 = b2 + pcx * x3, yy2 = b2 + pcy * y3, yz2 = pcy * z3, zz2 = b2 + pcz * z3;
        const double x2 = pcx * b2, y2 = pcy * b2, z2 = pcz * b2;
        r[0] = b[0]; r[1] = pcx * b1; r[2] = pcy * b1; r[3] = pcz * b1;
        r[4] = b1 + pcx * x2; r[5] = pcx * y2; r[6] = pcx * z2;
        r[7] = b1 + pcy * y2; r[8] = pcy * z2; r[9] = b1 + pcz * z2;
        r[10] = pcx * xx2 + 2.0 * x2; r[11] = pcy * xx2; r[12] = pcz * xx2;
        r[13] = pcx * yy2; r[14] = pcx * yz2; r[15] = pcx * zz2;
        r[16] = pcy * yy2 + 2.0 * y2; r[17] = pcz * yy2; r[18] = pcy * zz2;
        r[19] = pcz * zz2 + 2.0 * z2;
        return;
    }
    if (ltot == 4) {
        const double b2 = b[2], b3 = b[3], b4 = b[4];
        const double x2 = pcx * pcx, y2 = pcy * pcy, z2 = pcz * pcz;
        const double xy = pcx * pcy, xz = pcx * pcz, yz = pcy * pcz;
        const double x2b4 = x2 * b4, y2b4 = y2 * b4, z2b4 = z2 * b4;
        const double b3_3 = 3.0 * b3;
        r[20] = (x2 * x2b4) + 6.0 * x2 * b3 + 3.0 * b2;
        r[21] = xy * (x2b4 + b3_3);
        r[22] = xz * (x2b4 + b3_3);
        r[23] = x2 * y2b4 + (x2 + y2) * b3 + b2;
        r[24] = yz * (x2b4 + b3);
        r[25] = x2 * z2b4 + (x2 + z2) * b3 + b2;
        r[26] = xy * (y2b4 + b3_3);
        r[27] = xz * (y2b4 + b3);
        r[28] = xy * (z2b4 + b3);
        r[29] = xz * (z2b4 + b3_3);
        r[30] = (y2 * y2b4) + 6.0 * y2 * b3 + 3.0 * b2;
        r[31] = yz * (y2b4 + b3_3);
        r[32] = y2 * z2b4 + (y2 + z2) * b3 + b2;
        r[33] = yz * (z2b4 + b3_3);
        r[34] = (z2 * z2b4) + 6.0 * z2 * b3 + 3.0 * b2;
        if (lmin >= 4) return;
        const double x3 = pcx * b3, y3 = pcy * b3, z3 = pcz * b3;
        const double xx2 = b2 + pcx * x3, yy2 = b2 + pcy * y3, zz2 = b2 + pcz * z3, yz2 = pcy * z3;
        const double x2_2 = pcx * b2, y2_2 = pcy * b2, z2_2 = pcz * b2;
        r[10] = pcx * xx2 + 2.0 * x2_2; r[11] = pcy * xx2; r[12] = pcz * xx2;
        r[13] = pcx * yy2; r[14] = pcx * yz2; r[15] = pcx * zz2;
        r[16] = pcy * yy2 + 2.0 * y2_2; r[17] = pcz * yy2; r[18] = pcy * zz2;
        r[19] = pcz * zz2 + 2.0 * z2_2;
        if (lmin >= 3) return;
        const double b1 = b[1];
        r[4] = b1 + pcx * x2_2; r[5] = pcx * y2_2; r[6] = pcx * z2_2;
        r[7] = b1 + pcy * y2_2; r[8] = pcy * z2_2; r[9] = b1 + pcz * z2_2;
        if (lmin >= 2) return;
        r[0] = b[0]; r[1] = pcx * b1; r[2] = pcy * b1; r[3] = pcz * b1;
        return;
    }
    const uint16_t *restrict p1 = s->md_p1;
    const uint16_t *restrict p2 = s->md_p2;
    const double *restrict c2 = s->md_c2;
    r[0] = b[ltot];
    for (int step = 1; step <= ltot; step++) {
        const int l_lo = (step == ltot && lmin > 1) ? lmin : 1;
        for (int l = step; l >= l_lo; l--) {
            const int o = _MD_OFF[l];
            const int nx2 = (l - 1) * l / 2, nx = l * (l + 1) / 2, nxy = nx + l;
            for (int idx = o; idx < o + nx2; idx++)
                r[idx] = pcx * r[p1[idx]] + c2[idx] * r[p2[idx]];
            for (int idx = o + nx2; idx < o + nx; idx++)
                r[idx] = pcx * r[p1[idx]];
            for (int idx = o + nx; idx < o + nxy - 1; idx++)
                r[idx] = pcy * r[p1[idx]] + c2[idx] * r[p2[idx]];
            r[o + nxy - 1] = pcy * r[p1[o + nxy - 1]];
            if (l >= 2)
                r[o + nxy] = pcz * r[p1[o + nxy]] + c2[o + nxy] * r[p2[o + nxy]];
            else
                r[o + nxy] = pcz * r[p1[o + nxy]];
        }
        r[0] = b[ltot - step];
    }
}

/* Single-pass O(ltot^3) Cartesian derivatives of scale / r using Leibniz + Laplace (t >= 2). */
static inline void md_r_eval_asym(int ltot, double pcx, double pcy, double pcz,
    double inv_r2, double r0_val, double *restrict r) {
    r[0] = r0_val;
    if (ltot == 0) return;
    const double nx = -pcx * inv_r2, ny = -pcy * inv_r2, nz = -pcz * inv_r2;
    const double mr2 = -inv_r2;
    r[1] = nx * r0_val;
    r[2] = ny * r0_val;
    r[3] = nz * r0_val;
    for (int l = 2; l <= ltot; l++) {
        const int o = _MD_OFF[l], om1 = _MD_OFF[l - 1], om2 = _MD_OFF[l - 2];
        /* t = 0: u = 0..l (v = l - u), stored at o + l*(l+1)/2 + (l - u) */
        const int t0_base = o + (l * (l + 1)) / 2;
        const int t0_m1 = om1 + ((l - 1) * l) / 2;
        const int t0_m2 = om2 + ((l - 2) * (l - 1)) / 2;
        r[t0_base + l] = (double)(2 * l - 1) * nz * r[t0_m1 + (l - 1)]
            + (double)((l - 1) * (l - 1)) * mr2 * r[t0_m2 + (l - 2)];
        for (int u = 1; u <= l; u++) {
            const int v = l - u;
            double val = (double)(2 * u - 1) * ny * r[t0_m1 + v];
            if (u >= 2) val += (double)((u - 1) * (u - 1)) * mr2 * r[t0_m2 + v];
            if (v >= 1) val += (double)(2 * v) * nz * r[t0_m1 + (v - 1)];
            if (v >= 2) val += (double)(v * (v - 1)) * mr2 * r[t0_m2 + (v - 2)];
            r[t0_base + v] = val;
        }
        /* t = 1: u = 0..l-1 (v = l - 1 - u), stored at o + (l-1)*l/2 + v */
        const int t1_base = o + ((l - 1) * l) / 2;
        const int t1_m1 = om1 + ((l - 2) * (l - 1)) / 2;
        const int t1_m2 = (l >= 3) ? (om2 + ((l - 3) * (l - 2)) / 2) : 0;
        for (int u = 0; u <= l - 1; u++) {
            const int v = l - 1 - u;
            double val = nx * r[t0_m1 + v];
            if (u >= 1) val += (double)(2 * u) * ny * r[t1_m1 + v];
            if (u >= 2) val += (double)(u * (u - 1)) * mr2 * r[t1_m2 + v];
            if (v >= 1) val += (double)(2 * v) * nz * r[t1_m1 + (v - 1)];
            if (v >= 2) val += (double)(v * (v - 1)) * mr2 * r[t1_m2 + (v - 2)];
            r[t1_base + v] = val;
        }
        /* t >= 2: Laplace's equation D[t,u,v] = -(D[t-2,u+2,v] + D[t-2,u,v+2]) */
        for (int t = 2; t <= l; t++) {
            const int k = l - t;
            const int tb = o + (k * (k + 1)) / 2;
            const int tm2 = o + ((k + 2) * (k + 3)) / 2;
            for (int v = 0; v <= k; v++)
                r[tb + v] = -(r[tm2 + v] + r[tm2 + v + 2]);
        }
    }
}

static inline void md_boys_eval_w2(const double *restrict tbl, int mmax, double z, double r2,
    os_v2_t val, os_v2_t vfac, os_v2_t *restrict b) {
    const os_v2_t vz = os_v2_set1(z);
    const os_v2_t viza = os_v2_div(os_v2_set1(1.0), os_v2_add(vz, val));
    const os_v2_t vrho = os_v2_mul(os_v2_mul(vz, val), viza);
    const os_v2_t vt = os_v2_mul(vrho, os_v2_set1(r2));
    const os_v2_t vw = os_v2_mul(vfac, os_v2_sqrt(viza));
    const os_v2_t vsc = os_v2_mul(os_v2_set1(-2.0), vrho);
    const double t0 = os_v2_lane0(vt), t1 = os_v2_lane1(vt);
    os_v2_t f[14];
    if (t0 >= _OS_BOYS_TMAX && t1 >= _OS_BOYS_TMAX) {
        const os_v2_t vit = os_v2_div(os_v2_set1(1.0), vt);
        os_v2_t fm = os_v2_mul(os_v2_set1(0.5), os_v2_sqrt(os_v2_mul(os_v2_set1(_MARIJ_PI), vit)));
        f[0] = fm;
        for (int m = 1; m <= mmax; m++) {
            fm = os_v2_mul(fm, os_v2_mul(os_v2_set1((double)(2 * m - 1) * 0.5), vit));
            f[m] = fm;
        }
    } else if (t0 < _OS_BOYS_TMAX && t1 < _OS_BOYS_TMAX) {
        const int i0 = (int)(t0 * _OS_BOYS_INV_DT + 0.5);
        const int i1 = (int)(t1 * _OS_BOYS_INV_DT + 0.5);
        const os_v2_t vh = os_v2_sub(vt, os_v2_mul(os_v2_set2((double)i0, (double)i1), os_v2_set1(_OS_BOYS_DT)));
        const os_v2_t vh2 = os_v2_mul(os_v2_set1(0.5), os_v2_mul(vh, vh));
        const os_v2_t vh3 = os_v2_mul(os_v2_set1(-1.0 / 3.0), os_v2_mul(vh2, vh));
        const os_v2_t vh4 = os_v2_mul(os_v2_set1(-0.25), os_v2_mul(vh3, vh));
        const os_v2_t vh5 = os_v2_mul(os_v2_set1(-0.2), os_v2_mul(vh4, vh));
        const double *restrict r0 = tbl + i0 * _OS_BOYS_STRIDE;
        const double *restrict r1 = tbl + i1 * _OS_BOYS_STRIDE;
        const double *restrict m0 = r0 + mmax, *restrict m1 = r1 + mmax;
        os_v2_t fm = os_v2_sub(os_v2_set2(m0[0], m1[0]), os_v2_mul(vh, os_v2_set2(m0[1], m1[1])));
        fm = os_v2_fma(fm, vh2, os_v2_set2(m0[2], m1[2]));
        fm = os_v2_fma(fm, vh3, os_v2_set2(m0[3], m1[3]));
        fm = os_v2_fma(fm, vh4, os_v2_set2(m0[4], m1[4]));
        fm = os_v2_fma(fm, vh5, os_v2_set2(m0[5], m1[5]));
        f[mmax] = fm;
        if (mmax > 0) {
            const os_v2_t vh6 = os_v2_mul(os_v2_set1(-1.0 / 6.0), os_v2_mul(vh5, vh));
            const os_v2_t vep = os_v2_add(os_v2_add(os_v2_sub(os_v2_set1(1.0), vh), os_v2_add(vh2, vh3)), os_v2_add(os_v2_add(vh4, vh5), vh6));
            const os_v2_t vet = os_v2_mul(os_v2_set2(r0[_OS_BOYS_NF], r1[_OS_BOYS_NF]), vep);
            const os_v2_t v2t = os_v2_add(vt, vt);
            for (int m = mmax - 1; m >= 0; m--) {
                fm = os_v2_mul(os_v2_fma(vet, v2t, fm), os_v2_set1(_OS_INV_ODD[m]));
                f[m] = fm;
            }
        }
    } else {
        double f0[14], f1[14];
        os_boys_eval(tbl, mmax, t0, f0);
        os_boys_eval(tbl, mmax, t1, f1);
        for (int m = 0; m <= mmax; m++)
            f[m] = os_v2_set2(f0[m], f1[m]);
    }
    os_v2_t cur = vw;
    b[0] = os_v2_mul(cur, f[0]);
    for (int m = 1; m <= mmax; m++) {
        cur = os_v2_mul(cur, vsc);
        b[m] = os_v2_mul(cur, f[m]);
    }
}

static inline void md_boys_eval_w4(const double *restrict tbl, int mmax, double z, double r2,
    os_v4_t val, os_v4_t vfac, os_v4_t *restrict b) {
    const os_v4_t vz = os_v4_set1(z);
    const os_v4_t viza = os_v4_div(os_v4_set1(1.0), os_v4_add(vz, val));
    const os_v4_t vrho = os_v4_mul(os_v4_mul(vz, val), viza);
    const os_v4_t vt = os_v4_mul(vrho, os_v4_set1(r2));
    const os_v4_t vw = os_v4_mul(vfac, os_v4_sqrt(viza));
    const os_v4_t vsc = os_v4_mul(os_v4_set1(-2.0), vrho);
    const double t0 = os_v4_lane0(vt), t1 = os_v4_lane1(vt), t2 = os_v4_lane2(vt), t3 = os_v4_lane3(vt);
    os_v4_t f[14];
    if (t0 >= _OS_BOYS_TMAX && t1 >= _OS_BOYS_TMAX && t2 >= _OS_BOYS_TMAX && t3 >= _OS_BOYS_TMAX) {
        const os_v4_t vit = os_v4_div(os_v4_set1(1.0), vt);
        os_v4_t fm = os_v4_mul(os_v4_set1(0.5), os_v4_sqrt(os_v4_mul(os_v4_set1(_MARIJ_PI), vit)));
        f[0] = fm;
        for (int m = 1; m <= mmax; m++) {
            fm = os_v4_mul(fm, os_v4_mul(os_v4_set1((double)(2 * m - 1) * 0.5), vit));
            f[m] = fm;
        }
    } else if (t0 < _OS_BOYS_TMAX && t1 < _OS_BOYS_TMAX && t2 < _OS_BOYS_TMAX && t3 < _OS_BOYS_TMAX) {
        const int i0 = (int)(t0 * _OS_BOYS_INV_DT + 0.5);
        const int i1 = (int)(t1 * _OS_BOYS_INV_DT + 0.5);
        const int i2 = (int)(t2 * _OS_BOYS_INV_DT + 0.5);
        const int i3 = (int)(t3 * _OS_BOYS_INV_DT + 0.5);
        const os_v4_t vh = os_v4_sub(vt, os_v4_mul(os_v4_set4((double)i0, (double)i1, (double)i2, (double)i3), os_v4_set1(_OS_BOYS_DT)));
        const os_v4_t vh2 = os_v4_mul(os_v4_set1(0.5), os_v4_mul(vh, vh));
        const os_v4_t vh3 = os_v4_mul(os_v4_set1(-1.0 / 3.0), os_v4_mul(vh2, vh));
        const os_v4_t vh4 = os_v4_mul(os_v4_set1(-0.25), os_v4_mul(vh3, vh));
        const os_v4_t vh5 = os_v4_mul(os_v4_set1(-0.2), os_v4_mul(vh4, vh));
        const double *restrict r0 = tbl + i0 * _OS_BOYS_STRIDE;
        const double *restrict r1 = tbl + i1 * _OS_BOYS_STRIDE;
        const double *restrict r2p = tbl + i2 * _OS_BOYS_STRIDE;
        const double *restrict r3 = tbl + i3 * _OS_BOYS_STRIDE;
        const double *restrict m0 = r0 + mmax, *restrict m1 = r1 + mmax;
        const double *restrict m2 = r2p + mmax, *restrict m3 = r3 + mmax;
        os_v4_t fm = os_v4_sub(os_v4_set4(m0[0], m1[0], m2[0], m3[0]), os_v4_mul(vh, os_v4_set4(m0[1], m1[1], m2[1], m3[1])));
        fm = os_v4_fma(fm, vh2, os_v4_set4(m0[2], m1[2], m2[2], m3[2]));
        fm = os_v4_fma(fm, vh3, os_v4_set4(m0[3], m1[3], m2[3], m3[3]));
        fm = os_v4_fma(fm, vh4, os_v4_set4(m0[4], m1[4], m2[4], m3[4]));
        fm = os_v4_fma(fm, vh5, os_v4_set4(m0[5], m1[5], m2[5], m3[5]));
        f[mmax] = fm;
        if (mmax > 0) {
            const os_v4_t vh6 = os_v4_mul(os_v4_set1(-1.0 / 6.0), os_v4_mul(vh5, vh));
            const os_v4_t vep = os_v4_add(os_v4_add(os_v4_sub(os_v4_set1(1.0), vh), os_v4_add(vh2, vh3)), os_v4_add(os_v4_add(vh4, vh5), vh6));
            const os_v4_t vet = os_v4_mul(os_v4_set4(r0[_OS_BOYS_NF], r1[_OS_BOYS_NF], r2p[_OS_BOYS_NF], r3[_OS_BOYS_NF]), vep);
            const os_v4_t v2t = os_v4_add(vt, vt);
            for (int m = mmax - 1; m >= 0; m--) {
                fm = os_v4_mul(os_v4_fma(vet, v2t, fm), os_v4_set1(_OS_INV_ODD[m]));
                f[m] = fm;
            }
        }
    } else {
        double fl[4][14];
        os_boys_eval(tbl, mmax, t0, fl[0]);
        os_boys_eval(tbl, mmax, t1, fl[1]);
        os_boys_eval(tbl, mmax, t2, fl[2]);
        os_boys_eval(tbl, mmax, t3, fl[3]);
        for (int m = 0; m <= mmax; m++)
            f[m] = os_v4_set4(fl[0][m], fl[1][m], fl[2][m], fl[3][m]);
    }
    os_v4_t cur = vw;
    b[0] = os_v4_mul(cur, f[0]);
    for (int m = 1; m <= mmax; m++) {
        cur = os_v4_mul(cur, vsc);
        b[m] = os_v4_mul(cur, f[m]);
    }
}


static inline void md_r_eval_w2(const gdft_df_stream *s, int ltot, int lmin,
    os_v2_t vpcx, os_v2_t vpcy, os_v2_t vpcz, const os_v2_t *restrict b, os_v2_t *restrict r) {
    if (ltot == 0) { r[0] = b[0]; return; }
    if (ltot == 1) {
        r[0] = b[0];
        r[1] = os_v2_mul(vpcx, b[1]);
        r[2] = os_v2_mul(vpcy, b[1]);
        r[3] = os_v2_mul(vpcz, b[1]);
        return;
    }
    if (ltot == 2) {
        const os_v2_t b1 = b[1], b2 = b[2];
        const os_v2_t x2 = os_v2_mul(vpcx, b2), y2 = os_v2_mul(vpcy, b2), z2 = os_v2_mul(vpcz, b2);
        r[0] = b[0];
        r[1] = os_v2_mul(vpcx, b1);
        r[2] = os_v2_mul(vpcy, b1);
        r[3] = os_v2_mul(vpcz, b1);
        r[4] = os_v2_fma(b1, vpcx, x2);
        r[5] = os_v2_mul(vpcx, y2);
        r[6] = os_v2_mul(vpcx, z2);
        r[7] = os_v2_fma(b1, vpcy, y2);
        r[8] = os_v2_mul(vpcy, z2);
        r[9] = os_v2_fma(b1, vpcz, z2);
        return;
    }
    if (ltot == 3) {
        const os_v2_t b1 = b[1], b2 = b[2], b3 = b[3];
        const os_v2_t x3 = os_v2_mul(vpcx, b3), y3 = os_v2_mul(vpcy, b3), z3 = os_v2_mul(vpcz, b3);
        const os_v2_t xx2 = os_v2_fma(b2, vpcx, x3);
        const os_v2_t yy2 = os_v2_fma(b2, vpcy, y3), yz2 = os_v2_mul(vpcy, z3), zz2 = os_v2_fma(b2, vpcz, z3);
        const os_v2_t x2 = os_v2_mul(vpcx, b2), y2 = os_v2_mul(vpcy, b2), z2 = os_v2_mul(vpcz, b2);
        const os_v2_t two = os_v2_set1(2.0);
        r[0] = b[0];
        r[1] = os_v2_mul(vpcx, b1);
        r[2] = os_v2_mul(vpcy, b1);
        r[3] = os_v2_mul(vpcz, b1);
        r[4] = os_v2_fma(b1, vpcx, x2);
        r[5] = os_v2_mul(vpcx, y2);
        r[6] = os_v2_mul(vpcx, z2);
        r[7] = os_v2_fma(b1, vpcy, y2);
        r[8] = os_v2_mul(vpcy, z2);
        r[9] = os_v2_fma(b1, vpcz, z2);
        r[10] = os_v2_fma(os_v2_mul(vpcx, xx2), two, x2);
        r[11] = os_v2_mul(vpcy, xx2);
        r[12] = os_v2_mul(vpcz, xx2);
        r[13] = os_v2_mul(vpcx, yy2);
        r[14] = os_v2_mul(vpcx, yz2);
        r[15] = os_v2_mul(vpcx, zz2);
        r[16] = os_v2_fma(os_v2_mul(vpcy, yy2), two, y2);
        r[17] = os_v2_mul(vpcz, yy2);
        r[18] = os_v2_mul(vpcy, zz2);
        r[19] = os_v2_fma(os_v2_mul(vpcz, zz2), two, z2);
        return;
    }
    if (ltot == 4) {
        const os_v2_t b2 = b[2], b3 = b[3], b4 = b[4];
        const os_v2_t x2 = os_v2_mul(vpcx, vpcx), y2 = os_v2_mul(vpcy, vpcy), z2 = os_v2_mul(vpcz, vpcz);
        const os_v2_t xy = os_v2_mul(vpcx, vpcy), xz = os_v2_mul(vpcx, vpcz), yz = os_v2_mul(vpcy, vpcz);
        const os_v2_t c3 = os_v2_set1(3.0), c6 = os_v2_set1(6.0);
        const os_v2_t x2b4 = os_v2_mul(x2, b4), y2b4 = os_v2_mul(y2, b4), z2b4 = os_v2_mul(z2, b4);
        const os_v2_t b3_3 = os_v2_mul(c3, b3);
        const os_v2_t ax = os_v2_add(x2b4, b3_3), ay = os_v2_add(y2b4, b3_3), az = os_v2_add(z2b4, b3_3);
        const os_v2_t bx = os_v2_add(x2b4, b3), by = os_v2_add(y2b4, b3), bz = os_v2_add(z2b4, b3);
        r[20] = os_v2_fma(os_v2_fma(os_v2_mul(c3, b2), c6, os_v2_mul(x2, b3)), x2, x2b4);
        r[21] = os_v2_mul(xy, ax);
        r[22] = os_v2_mul(xz, ax);
        r[23] = os_v2_fma(os_v2_fma(b2, os_v2_add(x2, y2), b3), x2, y2b4);
        r[24] = os_v2_mul(yz, bx);
        r[25] = os_v2_fma(os_v2_fma(b2, os_v2_add(x2, z2), b3), x2, z2b4);
        r[26] = os_v2_mul(xy, ay);
        r[27] = os_v2_mul(xz, by);
        r[28] = os_v2_mul(xy, bz);
        r[29] = os_v2_mul(xz, az);
        r[30] = os_v2_fma(os_v2_fma(os_v2_mul(c3, b2), c6, os_v2_mul(y2, b3)), y2, y2b4);
        r[31] = os_v2_mul(yz, ay);
        r[32] = os_v2_fma(os_v2_fma(b2, os_v2_add(y2, z2), b3), y2, z2b4);
        r[33] = os_v2_mul(yz, az);
        r[34] = os_v2_fma(os_v2_fma(os_v2_mul(c3, b2), c6, os_v2_mul(z2, b3)), z2, z2b4);
        if (lmin >= 4) return;
        const os_v2_t b1 = b[1], two = os_v2_set1(2.0);
        const os_v2_t x3 = os_v2_mul(vpcx, b3), y3 = os_v2_mul(vpcy, b3), z3 = os_v2_mul(vpcz, b3);
        const os_v2_t xx2 = os_v2_fma(b2, vpcx, x3), yy2 = os_v2_fma(b2, vpcy, y3), zz2 = os_v2_fma(b2, vpcz, z3);
        const os_v2_t yz2 = os_v2_mul(vpcy, z3);
        const os_v2_t x2_2 = os_v2_mul(vpcx, b2), y2_2 = os_v2_mul(vpcy, b2), z2_2 = os_v2_mul(vpcz, b2);
        r[10] = os_v2_fma(os_v2_mul(vpcx, xx2), two, x2_2);
        r[11] = os_v2_mul(vpcy, xx2);
        r[12] = os_v2_mul(vpcz, xx2);
        r[13] = os_v2_mul(vpcx, yy2);
        r[14] = os_v2_mul(vpcx, yz2);
        r[15] = os_v2_mul(vpcx, zz2);
        r[16] = os_v2_fma(os_v2_mul(vpcy, yy2), two, y2_2);
        r[17] = os_v2_mul(vpcz, yy2);
        r[18] = os_v2_mul(vpcy, zz2);
        r[19] = os_v2_fma(os_v2_mul(vpcz, zz2), two, z2_2);
        if (lmin >= 3) return;
        r[4] = os_v2_fma(b1, vpcx, x2_2);
        r[5] = os_v2_mul(vpcx, y2_2);
        r[6] = os_v2_mul(vpcx, z2_2);
        r[7] = os_v2_fma(b1, vpcy, y2_2);
        r[8] = os_v2_mul(vpcy, z2_2);
        r[9] = os_v2_fma(b1, vpcz, z2_2);
        if (lmin >= 2) return;
        r[0] = b[0];
        r[1] = os_v2_mul(vpcx, b1);
        r[2] = os_v2_mul(vpcy, b1);
        r[3] = os_v2_mul(vpcz, b1);
        return;
    }
    const uint16_t *restrict p1 = s->md_p1;
    const uint16_t *restrict p2 = s->md_p2;
    const double *restrict c2 = s->md_c2;
    r[0] = b[ltot];
    for (int step = 1; step <= ltot; step++) {
        const int l_lo = (step == ltot && lmin > 1) ? lmin : 1;
        for (int l = step; l >= l_lo; l--) {
            const int o = _MD_OFF[l];
            const int nx2 = (l - 1) * l / 2;
            const int nx = l * (l + 1) / 2;
            const int nxy = nx + l;
            for (int idx = o; idx < o + nx2; idx++)
                r[idx] = os_v2_fma(os_v2_mul(vpcx, r[p1[idx]]), os_v2_set1(c2[idx]), r[p2[idx]]);
            for (int idx = o + nx2; idx < o + nx; idx++)
                r[idx] = os_v2_mul(vpcx, r[p1[idx]]);
            for (int idx = o + nx; idx < o + nxy - 1; idx++)
                r[idx] = os_v2_fma(os_v2_mul(vpcy, r[p1[idx]]), os_v2_set1(c2[idx]), r[p2[idx]]);
            r[o + nxy - 1] = os_v2_mul(vpcy, r[p1[o + nxy - 1]]);
            if (l >= 2)
                r[o + nxy] = os_v2_fma(os_v2_mul(vpcz, r[p1[o + nxy]]), os_v2_set1(c2[o + nxy]), r[p2[o + nxy]]);
            else
                r[o + nxy] = os_v2_mul(vpcz, r[p1[o + nxy]]);
        }
        r[0] = b[ltot - step];
    }
}

static inline void md_r_eval_w4(const gdft_df_stream *s, int ltot, int lmin,
    os_v4_t vpcx, os_v4_t vpcy, os_v4_t vpcz, const os_v4_t *restrict b, os_v4_t *restrict r) {
    if (ltot == 0) { r[0] = b[0]; return; }
    if (ltot == 1) {
        r[0] = b[0];
        r[1] = os_v4_mul(vpcx, b[1]);
        r[2] = os_v4_mul(vpcy, b[1]);
        r[3] = os_v4_mul(vpcz, b[1]);
        return;
    }
    if (ltot == 2) {
        const os_v4_t b1 = b[1], b2 = b[2];
        const os_v4_t x2 = os_v4_mul(vpcx, b2), y2 = os_v4_mul(vpcy, b2), z2 = os_v4_mul(vpcz, b2);
        r[0] = b[0];
        r[1] = os_v4_mul(vpcx, b1);
        r[2] = os_v4_mul(vpcy, b1);
        r[3] = os_v4_mul(vpcz, b1);
        r[4] = os_v4_fma(b1, vpcx, x2);
        r[5] = os_v4_mul(vpcx, y2);
        r[6] = os_v4_mul(vpcx, z2);
        r[7] = os_v4_fma(b1, vpcy, y2);
        r[8] = os_v4_mul(vpcy, z2);
        r[9] = os_v4_fma(b1, vpcz, z2);
        return;
    }
    if (ltot == 3) {
        const os_v4_t b1 = b[1], b2 = b[2], b3 = b[3];
        const os_v4_t x3 = os_v4_mul(vpcx, b3), y3 = os_v4_mul(vpcy, b3), z3 = os_v4_mul(vpcz, b3);
        const os_v4_t xx2 = os_v4_fma(b2, vpcx, x3);
        const os_v4_t yy2 = os_v4_fma(b2, vpcy, y3), yz2 = os_v4_mul(vpcy, z3), zz2 = os_v4_fma(b2, vpcz, z3);
        const os_v4_t x2 = os_v4_mul(vpcx, b2), y2 = os_v4_mul(vpcy, b2), z2 = os_v4_mul(vpcz, b2);
        const os_v4_t two = os_v4_set1(2.0);
        r[0] = b[0];
        r[1] = os_v4_mul(vpcx, b1);
        r[2] = os_v4_mul(vpcy, b1);
        r[3] = os_v4_mul(vpcz, b1);
        r[4] = os_v4_fma(b1, vpcx, x2);
        r[5] = os_v4_mul(vpcx, y2);
        r[6] = os_v4_mul(vpcx, z2);
        r[7] = os_v4_fma(b1, vpcy, y2);
        r[8] = os_v4_mul(vpcy, z2);
        r[9] = os_v4_fma(b1, vpcz, z2);
        r[10] = os_v4_fma(os_v4_mul(vpcx, xx2), two, x2);
        r[11] = os_v4_mul(vpcy, xx2);
        r[12] = os_v4_mul(vpcz, xx2);
        r[13] = os_v4_mul(vpcx, yy2);
        r[14] = os_v4_mul(vpcx, yz2);
        r[15] = os_v4_mul(vpcx, zz2);
        r[16] = os_v4_fma(os_v4_mul(vpcy, yy2), two, y2);
        r[17] = os_v4_mul(vpcz, yy2);
        r[18] = os_v4_mul(vpcy, zz2);
        r[19] = os_v4_fma(os_v4_mul(vpcz, zz2), two, z2);
        return;
    }
    if (ltot == 4) {
        const os_v4_t b2 = b[2], b3 = b[3], b4 = b[4];
        const os_v4_t x2 = os_v4_mul(vpcx, vpcx), y2 = os_v4_mul(vpcy, vpcy), z2 = os_v4_mul(vpcz, vpcz);
        const os_v4_t xy = os_v4_mul(vpcx, vpcy), xz = os_v4_mul(vpcx, vpcz), yz = os_v4_mul(vpcy, vpcz);
        const os_v4_t c3 = os_v4_set1(3.0), c6 = os_v4_set1(6.0);
        const os_v4_t x2b4 = os_v4_mul(x2, b4), y2b4 = os_v4_mul(y2, b4), z2b4 = os_v4_mul(z2, b4);
        const os_v4_t b3_3 = os_v4_mul(c3, b3);
        const os_v4_t ax = os_v4_add(x2b4, b3_3), ay = os_v4_add(y2b4, b3_3), az = os_v4_add(z2b4, b3_3);
        const os_v4_t bx = os_v4_add(x2b4, b3), by = os_v4_add(y2b4, b3), bz = os_v4_add(z2b4, b3);
        r[20] = os_v4_fma(os_v4_fma(os_v4_mul(c3, b2), c6, os_v4_mul(x2, b3)), x2, x2b4);
        r[21] = os_v4_mul(xy, ax);
        r[22] = os_v4_mul(xz, ax);
        r[23] = os_v4_fma(os_v4_fma(b2, os_v4_add(x2, y2), b3), x2, y2b4);
        r[24] = os_v4_mul(yz, bx);
        r[25] = os_v4_fma(os_v4_fma(b2, os_v4_add(x2, z2), b3), x2, z2b4);
        r[26] = os_v4_mul(xy, ay);
        r[27] = os_v4_mul(xz, by);
        r[28] = os_v4_mul(xy, bz);
        r[29] = os_v4_mul(xz, az);
        r[30] = os_v4_fma(os_v4_fma(os_v4_mul(c3, b2), c6, os_v4_mul(y2, b3)), y2, y2b4);
        r[31] = os_v4_mul(yz, ay);
        r[32] = os_v4_fma(os_v4_fma(b2, os_v4_add(y2, z2), b3), y2, z2b4);
        r[33] = os_v4_mul(yz, az);
        r[34] = os_v4_fma(os_v4_fma(os_v4_mul(c3, b2), c6, os_v4_mul(z2, b3)), z2, z2b4);
        if (lmin >= 4) return;
        const os_v4_t b1 = b[1], two = os_v4_set1(2.0);
        const os_v4_t x3 = os_v4_mul(vpcx, b3), y3 = os_v4_mul(vpcy, b3), z3 = os_v4_mul(vpcz, b3);
        const os_v4_t xx2 = os_v4_fma(b2, vpcx, x3), yy2 = os_v4_fma(b2, vpcy, y3), zz2 = os_v4_fma(b2, vpcz, z3);
        const os_v4_t yz2 = os_v4_mul(vpcy, z3);
        const os_v4_t x2_2 = os_v4_mul(vpcx, b2), y2_2 = os_v4_mul(vpcy, b2), z2_2 = os_v4_mul(vpcz, b2);
        r[10] = os_v4_fma(os_v4_mul(vpcx, xx2), two, x2_2);
        r[11] = os_v4_mul(vpcy, xx2);
        r[12] = os_v4_mul(vpcz, xx2);
        r[13] = os_v4_mul(vpcx, yy2);
        r[14] = os_v4_mul(vpcx, yz2);
        r[15] = os_v4_mul(vpcx, zz2);
        r[16] = os_v4_fma(os_v4_mul(vpcy, yy2), two, y2_2);
        r[17] = os_v4_mul(vpcz, yy2);
        r[18] = os_v4_mul(vpcy, zz2);
        r[19] = os_v4_fma(os_v4_mul(vpcz, zz2), two, z2_2);
        if (lmin >= 3) return;
        r[4] = os_v4_fma(b1, vpcx, x2_2);
        r[5] = os_v4_mul(vpcx, y2_2);
        r[6] = os_v4_mul(vpcx, z2_2);
        r[7] = os_v4_fma(b1, vpcy, y2_2);
        r[8] = os_v4_mul(vpcy, z2_2);
        r[9] = os_v4_fma(b1, vpcz, z2_2);
        if (lmin >= 2) return;
        r[0] = b[0];
        r[1] = os_v4_mul(vpcx, b1);
        r[2] = os_v4_mul(vpcy, b1);
        r[3] = os_v4_mul(vpcz, b1);
        return;
    }
    const uint16_t *restrict p1 = s->md_p1;
    const uint16_t *restrict p2 = s->md_p2;
    const double *restrict c2 = s->md_c2;
    r[0] = b[ltot];
    for (int step = 1; step <= ltot; step++) {
        const int l_lo = (step == ltot && lmin > 1) ? lmin : 1;
        for (int l = step; l >= l_lo; l--) {
            const int o = _MD_OFF[l];
            const int nx2 = (l - 1) * l / 2;
            const int nx = l * (l + 1) / 2;
            const int nxy = nx + l;
            for (int idx = o; idx < o + nx2; idx++)
                r[idx] = os_v4_fma(os_v4_mul(vpcx, r[p1[idx]]), os_v4_set1(c2[idx]), r[p2[idx]]);
            for (int idx = o + nx2; idx < o + nx; idx++)
                r[idx] = os_v4_mul(vpcx, r[p1[idx]]);
            for (int idx = o + nx; idx < o + nxy - 1; idx++)
                r[idx] = os_v4_fma(os_v4_mul(vpcy, r[p1[idx]]), os_v4_set1(c2[idx]), r[p2[idx]]);
            r[o + nxy - 1] = os_v4_mul(vpcy, r[p1[o + nxy - 1]]);
            if (l >= 2)
                r[o + nxy] = os_v4_fma(os_v4_mul(vpcz, r[p1[o + nxy]]), os_v4_set1(c2[o + nxy]), r[p2[o + nxy]]);
            else
                r[o + nxy] = os_v4_mul(vpcz, r[p1[o + nxy]]);
        }
        r[0] = b[ltot - step];
    }
}

typedef struct {
    int32_t atm, cnt;
} md_atm_cnt_t;

static int cmp_md_atm_cnt(const void *a, const void *b) {
    const md_atm_cnt_t *x = (const md_atm_cnt_t *)a, *y = (const md_atm_cnt_t *)b;
    return (y->cnt > x->cnt) - (y->cnt < x->cnt);
}

static int cmp_md_ap_al(const void *a, const void *b) {
    const stream_md_ap_t *x = (const stream_md_ap_t *)a, *y = (const stream_md_ap_t *)b;
    return (y->al > x->al) - (y->al < x->al);
}

static int stream_md_init_aux(gdft_df_stream *s) {
    const int64_t natm = s->natm, naxsh = s->naxsh;
    int32_t *bnds = calloc((size_t)(natm * _MD_NLC + 1), sizeof(int32_t));
    int32_t *ord = malloc((size_t)(natm > 0 ? natm : 1) * sizeof(int32_t));
    double *atm_mq = calloc((size_t)(natm > 0 ? natm : 1), sizeof(double));
    double *atm_mmp = calloc((size_t)(natm > 0 ? natm : 1), sizeof(double));
    double *atm_mext = calloc((size_t)(natm > 0 ? natm : 1), sizeof(double));
    uint8_t *atm_bm = calloc((size_t)(natm > 0 ? natm : 1), sizeof(uint8_t));
    double *lc_mq = calloc((size_t)(natm * _MD_NLC > 0 ? natm * _MD_NLC : 1), sizeof(double));
    if (!bnds || !ord || !atm_mq || !atm_mmp || !atm_mext || !atm_bm || !lc_mq) {
        free(bnds); free(ord); free(atm_mq); free(atm_mmp); free(atm_mext); free(atm_bm); free(lc_mq);
        return 0;
    }
    int64_t ncint = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const uint8_t at = s->os_a_type[ak];
        if (at < _MD_NLC) {
            const int32_t a = s->aux[ak].atm;
            const int32_t npr = s->os_a_bnds[ak + 1] - s->os_a_bnds[ak];
            bnds[a * _MD_NLC + at + 1] += npr;
            const double qk = s->aux[ak].qk;
            if (qk > atm_mq[a]) atm_mq[a] = qk;
            if (s->aux[ak].mp_q > atm_mmp[a]) atm_mmp[a] = s->aux[ak].mp_q;
            if (s->aux[ak].ext > atm_mext[a]) atm_mext[a] = s->aux[ak].ext;
            if (s->aux[ak].bin < _MARIJ_NBINS)
                atm_bm[a] |= (uint8_t)(1u << s->aux[ak].bin);
            if (qk > lc_mq[a * _MD_NLC + at]) lc_mq[a * _MD_NLC + at] = qk;
        } else {
            ncint++;
        }
    }
    for (int64_t i = 0; i < natm * _MD_NLC; i++)
        bnds[i + 1] += bnds[i];
    const int64_t nap = bnds[natm * _MD_NLC];
    stream_md_ap_t *ap = malloc((size_t)(nap > 0 ? nap : 1) * sizeof(stream_md_ap_t));
    int32_t *cint_ak = malloc((size_t)(ncint > 0 ? ncint : 1) * sizeof(int32_t));
    int32_t *cur = malloc((size_t)(natm * _MD_NLC > 0 ? natm * _MD_NLC : 1) * sizeof(int32_t));
    md_atm_cnt_t *ac = malloc((size_t)(natm > 0 ? natm : 1) * sizeof(md_atm_cnt_t));
    if (!ap || !cint_ak || !cur || !ac) {
        free(bnds); free(ord); free(atm_mq); free(atm_mmp); free(atm_mext); free(atm_bm); free(lc_mq);
        free(ap); free(cint_ak); free(cur); free(ac);
        return 0;
    }
    memcpy(cur, bnds, (size_t)(natm * _MD_NLC) * sizeof(int32_t));
    int64_t ci = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const uint8_t at = s->os_a_type[ak];
        if (at < _MD_NLC) {
            const stream_aux_t ax = s->aux[ak];
            const int32_t slot = ax.atm * _MD_NLC + at;
            const int32_t a0 = s->os_a_bnds[ak], a1 = s->os_a_bnds[ak + 1];
            for (int32_t p = a0; p < a1; p++) {
                const double al = s->os_ap[p * 3 + 0];
                const double fac = s->os_ap[p * 3 + 2];
                double sc = 1.0;
                for (int l = 0; l < (int)at; l++)
                    sc *= -0.5 / al;
                const double fmd = fac * sc;
                ap[cur[slot]++] = (stream_md_ap_t) {
                    al, fmd, fmd / sqrt(al), ax.qk, ax.mp_q, ax.ext, (int32_t)ak, ax.bin
                };
            }
        } else {
            cint_ak[ci++] = (int32_t)ak;
        }
    }
    for (int64_t slot = 0; slot < natm * _MD_NLC; slot++) {
        const int32_t b0 = bnds[slot], b1 = bnds[slot + 1];
        if (b1 - b0 > 1)
            qsort(ap + b0, (size_t)(b1 - b0), sizeof(stream_md_ap_t), cmp_md_ap_al);
    }
    int32_t *c_off = calloc((size_t)(naxsh > 0 ? naxsh : 1), sizeof(int32_t));
    if (!c_off) {
        free(bnds); free(ord); free(atm_mq); free(atm_mmp); free(atm_mext); free(atm_bm); free(lc_mq);
        free(ap); free(cint_ak); free(cur); free(ac);
        return 0;
    }
    int64_t c_tot = 0;
    int32_t nlc_max = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const uint8_t at = s->os_a_type[ak];
        if (at < _MD_NLC) {
            c_off[ak] = (int32_t)c_tot;
            c_tot += _MD_CART_N[at];
            if ((int32_t)at + 1 > nlc_max) nlc_max = (int32_t)at + 1;
        }
    }
    for (int64_t a = 0; a < natm; a++)
        ac[a] = (md_atm_cnt_t) { (int32_t)a, bnds[(a + 1) * _MD_NLC] - bnds[a * _MD_NLC] };
    if (natm > 1)
        qsort(ac, (size_t)natm, sizeof(md_atm_cnt_t), cmp_md_atm_cnt);
    for (int64_t a = 0; a < natm; a++)
        ord[a] = ac[a].atm;
    free(cur);
    free(ac);
    s->md_nap = nap;
    s->md_ncint = ncint;
    s->md_atm_lc_bnds = bnds;
    s->md_atm_ord = ord;
    s->md_atm_max_qk = atm_mq;
    s->md_atm_max_mpq = atm_mmp;
    s->md_atm_max_ext = atm_mext;
    s->md_atm_bmask = atm_bm;
    s->md_lc_max_qk = lc_mq;
    s->md_cint_ak = cint_ak;
    s->md_c_off = c_off;
    s->md_c_tot = c_tot;
    s->md_nlc_max = nlc_max;
    s->md_ap = ap;
    return 1;
}

static void stream_md_clear(gdft_df_stream *s) {
    free(s->boys_tbl); s->boys_tbl = NULL;
    free(s->md_p1); s->md_p1 = NULL;
    free(s->md_p2); s->md_p2 = NULL;
    free(s->md_c2); s->md_c2 = NULL;
    free(s->md_add); s->md_add = NULL;
    free(s->md_add_t); s->md_add_t = NULL;
    free(s->os_p_bnds); s->os_p_bnds = NULL;
    free(s->os_p_type); s->os_p_type = NULL;
    free(s->os_pp); s->os_pp = NULL;
    free(s->os_pp_q); s->os_pp_q = NULL;
    free(s->os_pp_rad); s->os_pp_rad = NULL;
    free(s->os_a_bnds); s->os_a_bnds = NULL;
    free(s->os_a_type); s->os_a_type = NULL;
    free(s->os_ap); s->os_ap = NULL;
    free(s->md_atm_lc_bnds); s->md_atm_lc_bnds = NULL;
    free(s->md_atm_ord); s->md_atm_ord = NULL;
    free(s->md_atm_max_qk); s->md_atm_max_qk = NULL;
    free(s->md_atm_max_mpq); s->md_atm_max_mpq = NULL;
    free(s->md_atm_max_ext); s->md_atm_max_ext = NULL;
    free(s->md_atm_bmask); s->md_atm_bmask = NULL;
    free(s->md_lc_max_qk); s->md_lc_max_qk = NULL;
    free(s->md_cint_ak); s->md_cint_ak = NULL;
    free(s->md_c_off); s->md_c_off = NULL;
    free(s->md_ap); s->md_ap = NULL;
}

static int stream_os_detect_sph(const gdft_df_stream *s) {
    for (int64_t sh = 0; sh < s->nbas; sh++) {
        const int l = s->bas[sh * 8 + 1];
        const int nctr = s->bas[sh * 8 + 3];
        if (l >= 2 && nctr > 0) {
            const int64_t nf = (s->offs[sh + 1] - s->offs[sh]) / nctr;
            if (nf != 2 * l + 1)
                return 0;
        }
    }
    return 1;
}

static void stream_os_fill_pp(const gdft_df_stream *s, const uint8_t *p_type,
    double fac_s, double fac_p, double two_pi52, double prim_log_cut, double max_qk_all, double stat_cut,
    int32_t *p_bnds, double *os_pp, double *os_pp_q, double *os_pp_rad) {
    const int64_t nact = s->nact;
    int64_t pos_p = 0;
    for (int64_t r = 0; r < nact; r++) {
        p_bnds[r] = (int32_t)pos_p;
        if (p_type[r] == 255)
            continue;
        const int *bi = s->bas + (int64_t)s->pairs[r].i * 8;
        const int *bj = s->bas + (int64_t)s->pairs[r].j * 8;
        const int la = bi[1], lb = bj[1];
        const double *ri = s->env + s->atm[bi[0] * 6 + 1], *rj = s->env + s->atm[bj[0] * 6 + 1];
        const double *ei = s->env + bi[5], *ci = s->env + bi[6];
        const double *ej = s->env + bj[5], *cj = s->env + bj[6];
        const double r2ij = (ri[0] - rj[0]) * (ri[0] - rj[0]) + (ri[1] - rj[1]) * (ri[1] - rj[1]) + (ri[2] - rj[2]) * (ri[2] - rj[2]);
        const double ni_f = (la == 0) ? fac_s : ((la == 1) ? fac_p : 1.0);
        const double nj_f = (lb == 0) ? fac_s : ((lb == 1) ? fac_p : 1.0);
        const double nij_fac = ni_f * nj_f * two_pi52;
        for (int p = 0; p < bi[2]; p++) {
            if (ci[p] == 0.0)
                continue;
            for (int q = 0; q < bj[2]; q++) {
                if (cj[q] == 0.0)
                    continue;
                const double z = ei[p] + ej[q], iz = 1.0 / z;
                const double arg = ei[p] * ej[q] * iz * r2ij;
                if (arg > prim_log_cut)
                    continue;
                const double fab = ci[p] * cj[q] * nij_fac * iz * exp(-arg);
                const double px = (ei[p] * ri[0] + ej[q] * rj[0]) * iz;
                const double py = (ei[p] * ri[1] + ej[q] * rj[1]) * iz;
                const double pz = (ei[p] * ri[2] + ej[q] * rj[2]) * iz;
                const double pax = px - ri[0], pay = py - ri[1], paz = pz - ri[2];
                const double pbx = px - rj[0], pby = py - rj[1], pbz = pz - rj[2];
                double sa = 1.0, sb = 1.0;
                if (la > 0) {
                    const double b = sqrt(pax * pax + pay * pay + paz * paz) + sqrt((double)la * iz);
                    for (int l = 0; l < la; l++) sa *= b;
                }
                if (lb > 0) {
                    const double b = sqrt(pbx * pbx + pby * pby + pbz * pbz) + sqrt((double)lb * iz);
                    for (int l = 0; l < lb; l++) sb *= b;
                }
                const double qp = 0.35 * fabs(fab) * sqrt(sqrt(iz)) * sa * sb;
                if (max_qk_all > 0.0 && qp * max_qk_all < stat_cut)
                    continue;
                double *dst = os_pp + pos_p * 12;
                dst[0] = z; dst[1] = iz;
                dst[2] = px; dst[3] = py; dst[4] = pz;
                dst[5] = pax; dst[6] = pay; dst[7] = paz;
                dst[8] = pbx; dst[9] = pby; dst[10] = pbz;
                dst[11] = fab;
                os_pp_q[pos_p] = qp;
                os_pp_rad[pos_p] = sqrt(prim_log_cut * iz);
                pos_p++;
            }
        }
    }
    p_bnds[nact] = (int32_t)pos_p;
}

static void stream_os_init(gdft_df_stream *s) {
    /* Range-separated operators (env[8] != 0) use libcint directly. */
    if (!s || s->nact == 0 || s->naxsh == 0 || s->env[8] != 0.0)
        return;
    /* Probe spherical vs Cartesian normalization on the first (s,s|s) triple. */
    int32_t probe_r = -1, probe_ak = -1;
    for (int64_t r = 0; r < s->nact && probe_r < 0; r++) {
        const int *bi = s->bas + (int64_t)s->pairs[r].i * 8;
        const int *bj = s->bas + (int64_t)s->pairs[r].j * 8;
        if (bi[1] == 0 && bj[1] == 0 && bi[3] == 1 && bj[3] == 1)
            probe_r = (int32_t)r;
    }
    for (int64_t ak = 0; ak < s->naxsh && probe_ak < 0; ak++) {
        const int *bk = s->bas + (int64_t)s->aux[ak].sh * 8;
        if (bk[1] == 0 && bk[3] == 1)
            probe_ak = (int32_t)ak;
    }
    if (probe_r < 0 || probe_ak < 0)
        return;

    double *tbl = malloc((size_t)((_OS_BOYS_N + 1) * _OS_BOYS_STRIDE) * sizeof(double));
    if (!tbl)
        return;
    os_boys_init_tbl(tbl);

    /* Compute raw unnormalized (s,s|s) on probe triple and compare against INTG(fn3). */
    double ref_val = 0.0;
    {
        const gdft_mark mk = gdft_arena_mark();
        double *work = gdft_take((size_t)(s->w3 > 0 ? s->w3 : 1) * sizeof(double));
        int shs[3] = { s->pairs[probe_r].j, s->pairs[probe_r].i, s->aux[probe_ak].sh };
        int *atm = s->atm, *bas = s->bas;
        const int64_t natm = s->natm, nbas = s->nbas;
        if (!INTG(s->fn3, &ref_val, shs, s->env, (int64_t)s->opt, work) || fabs(ref_val) < 1e-12) {
            gdft_arena_free(mk);
            free(tbl);
            return;
        }
        gdft_arena_free(mk);
    }
    const double two_pi52 = 2.0 * _MARIJ_PI * _MARIJ_PI * sqrt(_MARIJ_PI);
    const double prim_log_cut = s->tol > 0.0 ? (-1.5 * log(s->tol)) : 36.0;
    double raw_val = 0.0;
    {
        const pair3c_t pr = s->pairs[probe_r];
        const int *bi = s->bas + (int64_t)pr.i * 8, *bj = s->bas + (int64_t)pr.j * 8;
        const int *bk = s->bas + (int64_t)s->aux[probe_ak].sh * 8;
        const double *ri = s->env + s->atm[bi[0] * 6 + 1], *rj = s->env + s->atm[bj[0] * 6 + 1];
        const double *rk = s->env + s->atm[bk[0] * 6 + 1];
        const double *ei = s->env + bi[5], *ci = s->env + bi[6];
        const double *ej = s->env + bj[5], *cj = s->env + bj[6];
        const double *ek = s->env + bk[5], *ck = s->env + bk[6];
        const double r2ij = (ri[0] - rj[0]) * (ri[0] - rj[0]) + (ri[1] - rj[1]) * (ri[1] - rj[1]) + (ri[2] - rj[2]) * (ri[2] - rj[2]);
        for (int p = 0; p < bi[2]; p++) {
            for (int q = 0; q < bj[2]; q++) {
                const double z = ei[p] + ej[q], iz = 1.0 / z, arg = ei[p] * ej[q] * iz * r2ij;
                if (arg > prim_log_cut)
                    continue;
                const double px = (ei[p] * ri[0] + ej[q] * rj[0]) * iz - rk[0];
                const double py = (ei[p] * ri[1] + ej[q] * rj[1]) * iz - rk[1];
                const double pz = (ei[p] * ri[2] + ej[q] * rj[2]) * iz - rk[2];
                const double r2 = px * px + py * py + pz * pz;
                const double fab = ci[p] * cj[q] * two_pi52 * iz * exp(-arg);
                for (int a = 0; a < bk[2]; a++) {
                    const double al = ek[a], iza = 1.0 / (z + al);
                    double f[1];
                    os_boys_eval(tbl, 0, z * al * iza * r2, f);
                    raw_val += fab * (ck[a] / al) * sqrt(iza) * f[0];
                }
            }
        }
    }
    const double fac_s_sph = 1.0 / sqrt(4.0 * _MARIJ_PI);
    const double fac_p_sph = sqrt(3.0 / (4.0 * _MARIJ_PI));
    const double sph_ratio = fac_s_sph * fac_s_sph * fac_s_sph;
    const double got_ratio = raw_val != 0.0 ? (ref_val / raw_val) : 0.0;
    double fac_s = 0.0, fac_p = 0.0;
    if (fabs(got_ratio - sph_ratio) <= 1e-10 * sph_ratio) {
        fac_s = fac_s_sph;
        fac_p = fac_p_sph;
    } else if (fabs(got_ratio - 1.0) <= 1e-10) {
        fac_s = 1.0;
        fac_p = 1.0;
    } else {
        free(tbl);
        return;
    }
    const int is_sph_basis = stream_os_detect_sph(s);

    const int64_t nact = s->nact, naxsh = s->naxsh;
    int32_t *p_bnds = calloc((size_t)(nact + 1), sizeof(int32_t));
    uint8_t *p_type = malloc((size_t)nact * sizeof(uint8_t));
    int32_t *a_bnds = calloc((size_t)(naxsh + 1), sizeof(int32_t));
    uint8_t *a_type = malloc((size_t)naxsh * sizeof(uint8_t));
    if (!p_bnds || !p_type || !a_bnds || !a_type) {
        free(tbl);
        free(p_bnds);
        free(p_type);
        free(a_bnds);
        free(a_type);
        return;
    }
    int64_t tot_pp = 0;
    for (int64_t r = 0; r < nact; r++) {
        p_bnds[r] = (int32_t)tot_pp;
        const int *bi = s->bas + (int64_t)s->pairs[r].i * 8;
        const int *bj = s->bas + (int64_t)s->pairs[r].j * 8;
        if (bi[3] == 1 && bj[3] == 1 && (is_sph_basis ? (bi[1] <= 3 && bj[1] <= 3) : (bi[1] <= 1 && bj[1] <= 1))) {
            static const uint8_t pt_map[4][4] = { { 0, 1, 4, 9 }, { 2, 3, 6, 11 }, { 5, 7, 8, 13 }, { 10, 12, 14, 15 } };
            p_type[r] = pt_map[bi[1]][bj[1]];
            const double *ri = s->env + s->atm[bi[0] * 6 + 1], *rj = s->env + s->atm[bj[0] * 6 + 1];
            const double *ei = s->env + bi[5], *ci = s->env + bi[6];
            const double *ej = s->env + bj[5], *cj = s->env + bj[6];
            const double r2ij = (ri[0] - rj[0]) * (ri[0] - rj[0]) + (ri[1] - rj[1]) * (ri[1] - rj[1]) + (ri[2] - rj[2]) * (ri[2] - rj[2]);
            for (int p = 0; p < bi[2]; p++) {
                if (ci[p] == 0.0)
                    continue;
                for (int q = 0; q < bj[2]; q++) {
                    if (cj[q] == 0.0)
                        continue;
                    const double iz = 1.0 / (ei[p] + ej[q]);
                    if (ei[p] * ej[q] * iz * r2ij <= prim_log_cut)
                        tot_pp++;
                }
            }
        } else {
            p_type[r] = 255;
        }
    }
    p_bnds[nact] = (int32_t)tot_pp;

    int64_t tot_ap = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        a_bnds[ak] = (int32_t)tot_ap;
        const int *bk = s->bas + (int64_t)s->aux[ak].sh * 8;
        if (bk[3] == 1 && (is_sph_basis ? (bk[1] < _MD_NLC) : (bk[1] <= 1))) {
            a_type[ak] = (uint8_t)bk[1];
            tot_ap += bk[2];
        } else {
            a_type[ak] = 255;
        }
    }
    a_bnds[naxsh] = (int32_t)tot_ap;

    double *os_pp = calloc((size_t)(tot_pp > 0 ? tot_pp : 1) * 12, sizeof(double));
    double *os_pp_q = calloc((size_t)(tot_pp > 0 ? tot_pp : 1), sizeof(double));
    double *os_pp_rad = calloc((size_t)(tot_pp > 0 ? tot_pp : 1), sizeof(double));
    double *os_ap = malloc((size_t)(tot_ap > 0 ? tot_ap : 1) * 3 * sizeof(double));
    if (!os_pp || !os_pp_q || !os_pp_rad || !os_ap) {
        free(tbl);
        free(p_bnds);
        free(p_type);
        free(a_bnds);
        free(a_type);
        free(os_pp);
        free(os_pp_q);
        free(os_pp_rad);
        free(os_ap);
        return;
    }

    double max_qk_all = 0.0;
    for (int64_t ak = 0; ak < naxsh; ak++)
        if (s->aux[ak].qk > max_qk_all) max_qk_all = s->aux[ak].qk;
    const double stat_cut = (s->tol > 0.0 ? s->tol : 1e-10) * 0.1;

    stream_os_fill_pp(s, p_type, fac_s, fac_p, two_pi52, prim_log_cut, max_qk_all, stat_cut, p_bnds, os_pp, os_pp_q, os_pp_rad);

    int64_t pos_a = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        if (a_type[ak] == 255)
            continue;
        const int *bk = s->bas + (int64_t)s->aux[ak].sh * 8;
        const double *ek = s->env + bk[5], *ck = s->env + bk[6];
        const double nk_fac = (bk[1] == 0) ? fac_s : ((bk[1] == 1) ? fac_p : 1.0);
        for (int a = 0; a < bk[2]; a++) {
            double *dst = os_ap + pos_a * 3;
            dst[0] = ek[a];
            dst[1] = 1.0 / ek[a];
            dst[2] = ck[a] * nk_fac / ek[a];
            pos_a++;
        }
    }

    s->boys_tbl = tbl;
    s->os_p_bnds = p_bnds;
    s->os_p_type = p_type;
    s->os_pp = os_pp;
    s->os_pp_q = os_pp_q;
    s->os_pp_rad = os_pp_rad;
    s->os_a_bnds = a_bnds;
    s->os_a_type = a_type;
    s->os_ap = os_ap;
    s->os_is_sph = is_sph_basis;
    if (!stream_md_init_tbls(s) || !stream_md_init_aux(s)) {
        stream_md_clear(s);
        return;
    }
    s->os_ready = 1;
}

/* Exact multipole QQR constants for spherical auxiliary shells of angular momentum l <= 5. */
static const double _STREAM_QQR_DFACT[6] = { 2.0, 6.0, 30.0, 210.0, 1890.0, 20790.0 };

static inline double stream_sh_amin(const int *bas, const double *env, int64_t sh) {
    const int nprim = bas[sh * 8 + 2];
    const double *e = env + bas[sh * 8 + 5];
    double amin = e[0];
    for (int p = 1; p < nprim; p++)
        if (e[p] < amin)
            amin = e[p];
    return amin > 0.0 ? amin : 1.0;
}

static inline int stream_qqr_skip_d(double q_val, double mp_val, int l,
    double d_dist, double ext_sum, double tol) {
    if (mp_val <= 0.0 || d_dist <= ext_sum + 1.0)
        return 0;
    const double d = d_dist - ext_sum;
    double dp = d;
    for (int k = 0; k < l; k++)
        dp *= d;
    return q_val * mp_val < tol * dp;
}

static inline int stream_qqr_skip(double q_val, double mp_val, int l,
    double dx, double dy, double dz, double r_sum, double d_tol) {
    if (l < 0 || l > 5)
        return 0;
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r_thr = r_sum + 1.0;
    if (r2 <= r_thr * r_thr)
        return 0;
    if (l == 0) {
        const double d_lim = q_val * mp_val / d_tol;
        const double r_lim = r_sum + (d_lim > 1.0 ? d_lim : 1.0);
        return (r2 > r_lim * r_lim);
    }
    const double d = sqrt(r2) - r_sum;
    const double inv_d = 1.0 / d;
    double dec = inv_d;
    for (int ll = 0; ll < l; ll++)
        dec *= inv_d;
    return (q_val * mp_val * dec < d_tol);
}

static inline int32_t marij_extent_bin(double r, const double *edges) {
    for (int32_t b = 0; b < _MARIJ_NBINS; b++)
        if (r <= edges[b])
            return b;
    return _MARIJ_NBINS;
}

static int cmp_marij_cell_key(const void *a, const void *b) {
    const int64_t ka = ((const marij_cell_key_t *)a)->key;
    const int64_t kb = ((const marij_cell_key_t *)b)->key;
    return (ka > kb) - (ka < kb);
}

static int marij_build_opoly(int lmax, marij_term_t *terms) {
    enum { D = _MARIJ_LP + 1 };
    const gdft_mark mk = gdft_arena_mark();
    const size_t n4 = (size_t)D * (size_t)D * (size_t)D * (size_t)D;
    double *ore = gdft_take_zeros(n4 * sizeof(double));
    double *oim = gdft_take_zeros(n4 * sizeof(double));
    ore[0] = 1.0;
    for (int l = 0; l < lmax; l++) {
        const double f = -0.5 / (double)(l + 1);
        for (int t = 0; t <= l; t++) {
            for (int u = 0; u <= l - t; u++) {
                const size_t src = (((size_t)l * D + (size_t)l) * D + (size_t)t) * D + (size_t)u;
                const double re = ore[src], im = oim[src];
                if (re == 0.0 && im == 0.0)
                    continue;
                const size_t d1 = (((size_t)(l + 1) * D + (size_t)(l + 1)) * D + (size_t)(t + 1)) * D + (size_t)u;
                const size_t d2 = (((size_t)(l + 1) * D + (size_t)(l + 1)) * D + (size_t)t) * D + (size_t)(u + 1);
                ore[d1] += f * re;
                oim[d1] += f * im;
                ore[d2] -= f * im;
                oim[d2] += f * re;
            }
        }
        for (int m = 0; m <= l; m++) {
            const double inv_den = 1.0 / (double)((l + 1) * (l + 1) - m * m);
            const double c1 = (double)(2 * l + 1) * inv_den;
            for (int t = 0; t <= l; t++) {
                for (int u = 0; u <= l - t; u++) {
                    const size_t src = (((size_t)l * D + (size_t)m) * D + (size_t)t) * D + (size_t)u;
                    const double re = ore[src], im = oim[src];
                    if (re != 0.0 || im != 0.0) {
                        const size_t dst = (((size_t)(l + 1) * D + (size_t)m) * D + (size_t)t) * D + (size_t)u;
                        ore[dst] += c1 * re;
                        oim[dst] += c1 * im;
                    }
                }
            }
            if (l > 0 && m <= l - 1) {
                for (int t = 0; t <= l - 1; t++) {
                    for (int u = 0; u <= l - 1 - t; u++) {
                        const size_t src = (((size_t)(l - 1) * D + (size_t)m) * D + (size_t)t) * D + (size_t)u;
                        const double re = ore[src], im = oim[src];
                        if (re != 0.0 || im != 0.0) {
                            const size_t dx = (((size_t)(l + 1) * D + (size_t)m) * D + (size_t)(t + 2)) * D + (size_t)u;
                            const size_t dy = (((size_t)(l + 1) * D + (size_t)m) * D + (size_t)t) * D + (size_t)(u + 2);
                            const size_t dz = (((size_t)(l + 1) * D + (size_t)m) * D + (size_t)t) * D + (size_t)u;
                            ore[dx] -= inv_den * re;
                            oim[dx] -= inv_den * im;
                            ore[dy] -= inv_den * re;
                            oim[dy] -= inv_den * im;
                            ore[dz] -= inv_den * re;
                            oim[dz] -= inv_den * im;
                        }
                    }
                }
            }
        }
    }
    int nterms = 0;
    for (int l = 0; l <= lmax; l++) {
        for (int m = 0; m <= l; m++) {
            for (int t = 0; t <= l; t++) {
                for (int u = 0; u <= l - t; u++) {
                    const int v = l - t - u;
                    const size_t idx = (((size_t)l * D + (size_t)m) * D + (size_t)t) * D + (size_t)u;
                    const double re = ore[idx], im = oim[idx];
                    if (fabs(re) > 1e-18 && nterms < _MARIJ_MAX_TERMS) {
                        const uint8_t dst = (uint8_t)(m == 0 ? (l * l) : (l * l + 2 * m - 1));
                        terms[nterms++] = (marij_term_t) { (uint8_t)t, (uint8_t)u, (uint8_t)v, dst, re };
                    }
                    if (m > 0 && fabs(im) > 1e-18 && nterms < _MARIJ_MAX_TERMS) {
                        const uint8_t dst = (uint8_t)(l * l + 2 * m);
                        terms[nterms++] = (marij_term_t) { (uint8_t)t, (uint8_t)u, (uint8_t)v, dst, im };
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
    return nterms;
}

static inline void marij_eval_irr(int lmax, double x, double y, double z, double *restrict mre, double *restrict mim) {
    const double r2 = x * x + y * y + z * z;
    const double ir2 = 1.0 / r2;
    const double ir = sqrt(ir2);
    mre[0] = ir;
    mim[0] = 0.0;
    for (int l = 0; l < lmax; l++) {
        const int idx_ll = l * l + 2 * l;
        const double f = -(double)(2 * l + 1) * ir2;
        const int ip_ll = (l + 1) * (l + 1) + 2 * (l + 1);
        mre[ip_ll] = f * (x * mre[idx_ll] - y * mim[idx_ll]);
        mim[ip_ll] = f * (x * mim[idx_ll] + y * mre[idx_ll]);
        for (int m = 0; m <= l; m++) {
            const int idx1 = l * l + l + m;
            double re = (double)(2 * l + 1) * z * mre[idx1];
            double im = (double)(2 * l + 1) * z * mim[idx1];
            if (l > 0 && m <= l - 1) {
                const int idx2 = (l - 1) * (l - 1) + (l - 1) + m;
                const double c2 = (double)(l * l - m * m);
                re -= c2 * mre[idx2];
                im -= c2 * mim[idx2];
            }
            const int ip = (l + 1) * (l + 1) + (l + 1) + m;
            mre[ip] = re * ir2;
            mim[ip] = im * ir2;
        }
        for (int m = 1; m <= l + 1; m++) {
            const double sgn = (m & 1) ? -1.0 : 1.0;
            const int ip = (l + 1) * (l + 1) + (l + 1) + m;
            const int in_ = (l + 1) * (l + 1) + (l + 1) - m;
            mre[in_] = sgn * mre[ip];
            mim[in_] = -sgn * mim[ip];
        }
    }
}

static inline const double *marij_c2s_ptr(int l) {
    if (l == 0) return &_C2S_0[0][0];
    if (l == 1) return &_C2S_1[0][0];
    if (l == 2) return &_C2S_2[0][0];
    if (l == 3) return &_C2S_3[0][0];
    return &_C2S_4[0][0];
}

static void marij_pair_moments(const gdft_df_stream *s, int64_t r, const marij_term_t *terms, int nterms,
    const double *rc, double *restrict cart_m, double *restrict tmp_m, double *restrict out) {
    const pair3c_t pr = s->pairs[r];
    const int64_t si = pr.i, sj = pr.j;
    const int *bi = s->bas + si * 8, *bj = s->bas + sj * 8;
    const int li = bi[1], lj = bj[1];
    const int npi = bi[2], npj = bj[2];
    const int nctri = bi[3], nctrj = bj[3];
    const int nci = _MARIJ_CART_N[li], ncj = _MARIJ_CART_N[lj];
    const int nfi = (int)pr.ni / nctri, nfj = (int)pr.nj / nctrj;
    const int is_sphi = (li < 2 || nfi == 2 * li + 1);
    const int is_sphj = (lj < 2 || nfj == 2 * lj + 1);
    const double *ri = s->env + s->atm[bi[0] * 6 + 1];
    const double *rj = s->env + s->atm[bj[0] * 6 + 1];
    const double *ei = s->env + bi[5], *ej = s->env + bj[5];
    const double *ci = s->env + bi[6], *cj = s->env + bj[6];

    const int rstr = lj + 1;
    const int mstr = (li + 1) * rstr;
    const int ax_sz = (_MARIJ_LP + 1) * mstr;
    double tbls[3 * (_MARIJ_LP + 1) * 5 * 5];
    const double *ti = is_sphi ? marij_c2s_ptr(li) : NULL;
    const double *tj = is_sphj ? marij_c2s_ptr(lj) : NULL;

    for (int ui = 0; ui < nctri; ui++) {
        for (int uj = 0; uj < nctrj; uj++) {
            memset(cart_m, 0, (size_t)(nci * ncj * _MARIJ_NCOMP) * sizeof(double));
            for (int p = 0; p < npi; p++) {
                const double wpi = ci[ui * npi + p];
                if (wpi == 0.0)
                    continue;
                for (int q = 0; q < npj; q++) {
                    const double wpq = wpi * cj[uj * npj + q];
                    if (wpq == 0.0)
                        continue;
                    gdft_axis_tbls(ri, rj, rc, ei[p], ej[q], li, lj, _MARIJ_LP, tbls);
                    for (int ia = 0; ia < nci; ia++) {
                        const int ix = _MARIJ_CART_POW[li][ia][0];
                        const int iy = _MARIJ_CART_POW[li][ia][1];
                        const int iz = _MARIJ_CART_POW[li][ia][2];
                        for (int jb = 0; jb < ncj; jb++) {
                            const int jx = _MARIJ_CART_POW[lj][jb][0];
                            const int jy = _MARIJ_CART_POW[lj][jb][1];
                            const int jz = _MARIJ_CART_POW[lj][jb][2];
                            double tx[_MARIJ_LP + 1], ty[_MARIJ_LP + 1], tz[_MARIJ_LP + 1];
                            for (int m = 0; m <= _MARIJ_LP; m++) {
                                tx[m] = tbls[0 * ax_sz + m * mstr + ix * rstr + jx];
                                ty[m] = tbls[1 * ax_sz + m * mstr + iy * rstr + jy];
                                tz[m] = tbls[2 * ax_sz + m * mstr + iz * rstr + jz];
                            }
                            double *restrict dst = cart_m + (ia * ncj + jb) * _MARIJ_NCOMP;
                            for (int k = 0; k < nterms; k++) {
                                const marij_term_t tm = terms[k];
                                dst[tm.dst] += wpq * tm.c * tx[tm.t] * ty[tm.u] * tz[tm.v];
                            }
                        }
                    }
                }
            }
            if (is_sphj) {
                memset(tmp_m, 0, (size_t)(nci * nfj * _MARIJ_NCOMP) * sizeof(double));
                for (int ia = 0; ia < nci; ia++) {
                    for (int jb = 0; jb < ncj; jb++) {
                        const double *restrict src_m = cart_m + (ia * ncj + jb) * _MARIJ_NCOMP;
                        for (int fb = 0; fb < nfj; fb++) {
                            const double w = tj[jb * nfj + fb];
                            if (w == 0.0)
                                continue;
                            double *restrict dst_m = tmp_m + (ia * nfj + fb) * _MARIJ_NCOMP;
                            for (int c = 0; c < _MARIJ_NCOMP; c++)
                                dst_m[c] += w * src_m[c];
                        }
                    }
                }
            } else {
                memcpy(tmp_m, cart_m, (size_t)(nci * nfj * _MARIJ_NCOMP) * sizeof(double));
            }
            for (int fa = 0; fa < nfi; fa++) {
                const int a_idx = ui * nfi + fa;
                for (int fb = 0; fb < nfj; fb++) {
                    const int b_idx = uj * nfj + fb;
                    double *restrict dst_m = out + (int64_t)(a_idx * pr.nj + b_idx) * _MARIJ_NCOMP;
                    if (is_sphi) {
                        memset(dst_m, 0, (size_t)_MARIJ_NCOMP * sizeof(double));
                        for (int ia = 0; ia < nci; ia++) {
                            const double w = ti[ia * nfi + fa];
                            if (w == 0.0)
                                continue;
                            const double *restrict src_m = tmp_m + (ia * nfj + fb) * _MARIJ_NCOMP;
                            for (int c = 0; c < _MARIJ_NCOMP; c++)
                                dst_m[c] += w * src_m[c];
                        }
                    } else {
                        memcpy(dst_m, tmp_m + (fa * nfj + fb) * _MARIJ_NCOMP, (size_t)_MARIJ_NCOMP * sizeof(double));
                    }
                }
            }
        }
    }
}

static void marij_aux_moments(const gdft_df_stream *s, int64_t ak, const marij_term_t *terms, int nterms,
    int nacomp, double *restrict out) {
    const stream_aux_t ax = s->aux[ak];
    const int *bk = s->bas + (int64_t)ax.sh * 8;
    const int lk = bk[1], npk = bk[2], nctrk = bk[3];
    const int nck = _MARIJ_CART_N[lk];
    const int nfk = (int)ax.nk / nctrk;
    const int is_sph = (lk < 2 || nfk == 2 * lk + 1);
    const double *ek = s->env + bk[5], *ck = s->env + bk[6];
    const double zero3[3] = { 0.0, 0.0, 0.0 };
    const int mstr = lk + 1;
    const int ax_sz = (lk + 1) * mstr;
    double tbls[3 * (_MARIJ_LAUX_MAX + 1) * 5] = { 0 };
    double cart_m[15 * _MARIJ_MAX_ACOMP];
    const double *tk = is_sph ? marij_c2s_ptr(lk) : NULL;

    for (int uk = 0; uk < nctrk; uk++) {
        memset(cart_m, 0, (size_t)(nck * nacomp) * sizeof(double));
        for (int p = 0; p < npk; p++) {
            const double w = ck[uk * npk + p];
            if (w == 0.0)
                continue;
            gdft_axis_tbls(zero3, zero3, zero3, ek[p], 0.0, lk, 0, lk, tbls);
            for (int ic = 0; ic < nck; ic++) {
                const int kx = _MARIJ_CART_POW[lk][ic][0];
                const int ky = _MARIJ_CART_POW[lk][ic][1];
                const int kz = _MARIJ_CART_POW[lk][ic][2];
                double *restrict dst = cart_m + ic * nacomp;
                for (int k = 0; k < nterms; k++) {
                    const marij_term_t tm = terms[k];
                    if ((int)tm.t + (int)tm.u + (int)tm.v > lk)
                        continue;
                    const double vx = tbls[0 * ax_sz + (int)tm.t * mstr + kx];
                    const double vy = tbls[1 * ax_sz + (int)tm.u * mstr + ky];
                    const double vz = tbls[2 * ax_sz + (int)tm.v * mstr + kz];
                    dst[tm.dst] += w * tm.c * vx * vy * vz;
                }
            }
        }
        for (int f = 0; f < nfk; f++) {
            double *restrict dst = out + (uk * nfk + f) * nacomp;
            memset(dst, 0, (size_t)nacomp * sizeof(double));
            if (is_sph) {
                for (int ic = 0; ic < nck; ic++) {
                    const double w = tk[ic * nfk + f];
                    if (w == 0.0)
                        continue;
                    const double *restrict src_m = cart_m + ic * nacomp;
                    for (int c = 0; c < nacomp; c++)
                        dst[c] += w * src_m[c];
                }
            } else {
                memcpy(dst, cart_m + f * nacomp, (size_t)nacomp * sizeof(double));
            }
            for (int j = 1; j <= lk; j++) {
                for (int m = 1; m <= j; m++) {
                    dst[j * j + 2 * m - 1] *= 2.0;
                    dst[j * j + 2 * m] *= -2.0;
                }
            }
        }
    }
}

static void marij_m2l_proj_one(const double *restrict q, const double *restrict mre, const double *restrict mim,
    int laux, double *restrict v) {
    for (int j = 0; j <= laux; j++) {
        const double sgn = (j & 1) ? -1.0 : 1.0;
        for (int k = 0; k <= j; k++) {
            double v_re = 0.0, v_im = 0.0;
            for (int l = 0; l <= _MARIJ_LP; l++) {
                const int L = l + j;
                const int base = L * L + L;
                const double q0 = q[l * l];
                v_re += mre[base + k] * q0;
                if (k > 0)
                    v_im -= mim[base + k] * q0;
                for (int m = 1; m <= l; m++) {
                    const double qr = q[l * l + 2 * m - 1];
                    const double qi = q[l * l + 2 * m];
                    const double sm = (m & 1) ? -1.0 : 1.0;
                    const double mp_re = mre[base + k + m];
                    const double mp_im = -mim[base + k + m];
                    const double mm_re = sm * mre[base + k - m];
                    const double mm_im = -sm * mim[base + k - m];
                    v_re += (mp_re + mm_re) * qr + (mm_im - mp_im) * qi;
                    if (k > 0)
                        v_im += (mp_im + mm_im) * qr + (mp_re - mm_re) * qi;
                }
            }
            if (k == 0) {
                v[j * j] = sgn * v_re;
            } else {
                v[j * j + 2 * k - 1] = sgn * v_re;
                v[j * j + 2 * k] = sgn * v_im;
            }
        }
    }
}

static void marij_m2l_acc_one(const double *restrict c_in, const double *restrict mre, const double *restrict mim,
    int laux, double *restrict w) {
    for (int j = 0; j <= laux; j++) {
        const double sgn = (j & 1) ? -1.0 : 1.0;
        for (int k = 0; k <= j; k++) {
            const double cr = sgn * (k == 0 ? c_in[j * j] : c_in[j * j + 2 * k - 1]);
            const double ci = (k == 0) ? 0.0 : (sgn * c_in[j * j + 2 * k]);
            for (int l = 0; l <= _MARIJ_LP; l++) {
                const int L = l + j;
                const int base = L * L + L;
                w[l * l] += mre[base + k] * cr - mim[base + k] * ci;
                for (int m = 1; m <= l; m++) {
                    const double sm = (m & 1) ? -1.0 : 1.0;
                    const double mp_re = mre[base + k + m];
                    const double mp_im = -mim[base + k + m];
                    const double mm_re = sm * mre[base + k - m];
                    const double mm_im = -sm * mim[base + k - m];
                    w[l * l + 2 * m - 1] += (mp_re + mm_re) * cr + (mp_im + mm_im) * ci;
                    w[l * l + 2 * m] += (mm_im - mp_im) * cr + (mp_re - mm_re) * ci;
                }
            }
        }
    }
}


static inline void marij_eval_reg(int lmax, double x, double y, double z, double *restrict ore, double *restrict oim) {
    const double r2 = x * x + y * y + z * z;
    ore[0] = 1.0;
    oim[0] = 0.0;
    for (int l = 0; l < lmax; l++) {
        const int idx_ll = l * l + 2 * l;
        const double f = -0.5 / (double)(l + 1);
        const int ip_ll = (l + 1) * (l + 1) + 2 * (l + 1);
        ore[ip_ll] = f * (x * ore[idx_ll] - y * oim[idx_ll]);
        oim[ip_ll] = f * (x * oim[idx_ll] + y * ore[idx_ll]);
        for (int m = 0; m <= l; m++) {
            const int idx1 = l * l + l + m;
            double re = (double)(2 * l + 1) * z * ore[idx1];
            double im = (double)(2 * l + 1) * z * oim[idx1];
            if (l > 0 && m <= l - 1) {
                const int idx2 = (l - 1) * (l - 1) + (l - 1) + m;
                re -= r2 * ore[idx2];
                im -= r2 * oim[idx2];
            }
            const double inv_den = 1.0 / (double)((l + 1) * (l + 1) - m * m);
            const int ip = (l + 1) * (l + 1) + (l + 1) + m;
            ore[ip] = re * inv_den;
            oim[ip] = im * inv_den;
        }
        for (int m = 1; m <= l + 1; m++) {
            const double sgn = (m & 1) ? -1.0 : 1.0;
            const int ip = (l + 1) * (l + 1) + (l + 1) + m;
            const int in_ = (l + 1) * (l + 1) + (l + 1) - m;
            ore[in_] = sgn * ore[ip];
            oim[in_] = -sgn * oim[ip];
        }
    }
}

static void marij_m2m_add(const double *restrict q_in, int l_in, int l_out,
    const double *restrict ore, const double *restrict oim, double *restrict q_out) {
    double qre[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], qim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
    for (int l = 0; l <= l_in; l++) {
        const int b = l * l + l;
        qre[b] = q_in[l * l];
        qim[b] = 0.0;
        for (int m = 1; m <= l; m++) {
            const double qr = q_in[l * l + 2 * m - 1], qi = q_in[l * l + 2 * m];
            const double sm = (m & 1) ? -1.0 : 1.0;
            qre[b + m] = qr;
            qim[b + m] = qi;
            qre[b - m] = sm * qr;
            qim[b - m] = -sm * qi;
        }
    }
    for (int L = 0; L <= l_out; L++) {
        for (int M = 0; M <= L; M++) {
            double sr = 0.0, si = 0.0;
            const int l_hi = L < l_in ? L : l_in;
            for (int l = 0; l <= l_hi; l++) {
                const int dl = L - l, ob = dl * dl + dl, qb = l * l + l;
                const int m_lo = (-l > M - dl) ? -l : (M - dl);
                const int m_hi = (l < M + dl) ? l : (M + dl);
                for (int m = m_lo; m <= m_hi; m++) {
                    const int oi = ob + (M - m), qi_ = qb + m;
                    sr += ore[oi] * qre[qi_] - oim[oi] * qim[qi_];
                    if (M > 0)
                        si += ore[oi] * qim[qi_] + oim[oi] * qre[qi_];
                }
            }
            if (M == 0) {
                q_out[L * L] += sr;
            } else {
                q_out[L * L + 2 * M - 1] += sr;
                q_out[L * L + 2 * M] += si;
            }
        }
    }
}

static void marij_l2l_add(const double *restrict v_in, int l_in, int l_out,
    const double *restrict ore, const double *restrict oim, double *restrict v_out) {
    double vre[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], vim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
    for (int J = 0; J <= l_in; J++) {
        const int b = J * J + J;
        vre[b] = v_in[J * J];
        vim[b] = 0.0;
        for (int K = 1; K <= J; K++) {
            const double vr = v_in[J * J + 2 * K - 1], vi = v_in[J * J + 2 * K];
            const double sk = (K & 1) ? -1.0 : 1.0;
            vre[b + K] = vr;
            vim[b + K] = vi;
            vre[b - K] = sk * vr;
            vim[b - K] = -sk * vi;
        }
    }
    for (int j = 0; j <= l_out; j++) {
        for (int k = 0; k <= j; k++) {
            double sr = 0.0, si = 0.0;
            for (int J = j; J <= l_in; J++) {
                const int dj = J - j, ob = dj * dj + dj, vb = J * J + J;
                const int K_lo = (-J > k - dj) ? -J : (k - dj);
                const int K_hi = (J < k + dj) ? J : (k + dj);
                for (int K = K_lo; K <= K_hi; K++) {
                    const int oi = ob + (K - k), vi_ = vb + K;
                    sr += ore[oi] * vre[vi_] - oim[oi] * vim[vi_];
                    if (k > 0)
                        si += ore[oi] * vim[vi_] + oim[oi] * vre[vi_];
                }
            }
            if (k == 0) {
                v_out[j * j] += sr;
            } else {
                v_out[j * j + 2 * k - 1] += sr;
                v_out[j * j + 2 * k] += si;
            }
        }
    }
}


static void marij_l2l_adj_add(const double *restrict a_in, int l_in, int l_out,
    const double *restrict ore, const double *restrict oim, double *restrict a_out) {
    double vre[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], vim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
    memset(vre, 0, sizeof(vre));
    memset(vim, 0, sizeof(vim));
    for (int j = 0; j <= l_in; j++) {
        for (int k = 0; k <= j; k++) {
            const double ar = (k == 0) ? a_in[j * j] : a_in[j * j + 2 * k - 1];
            const double ai = (k == 0) ? 0.0 : a_in[j * j + 2 * k];
            if (ar == 0.0 && ai == 0.0)
                continue;
            for (int J = j; J <= l_out; J++) {
                const int dj = J - j, ob = dj * dj + dj, vb = J * J + J;
                const int K_lo = (-J > k - dj) ? -J : (k - dj);
                const int K_hi = (J < k + dj) ? J : (k + dj);
                for (int K = K_lo; K <= K_hi; K++) {
                    const int oi = ob + (K - k), vi_ = vb + K;
                    vre[vi_] += ore[oi] * ar + oim[oi] * ai;
                    vim[vi_] += -oim[oi] * ar + ore[oi] * ai;
                }
            }
        }
    }
    for (int J = 0; J <= l_out; J++) {
        const int b = J * J + J;
        a_out[J * J] += vre[b];
        for (int K = 1; K <= J; K++) {
            const double sk = (K & 1) ? -1.0 : 1.0;
            a_out[J * J + 2 * K - 1] += vre[b + K] + sk * vre[b - K];
            a_out[J * J + 2 * K] += vim[b + K] - sk * vim[b - K];
        }
    }
}

static void marij_m2m_adj_add(const double *restrict w_in, int l_in, int l_out,
    const double *restrict ore, const double *restrict oim, double *restrict w_out) {
    double qre[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], qim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
    memset(qre, 0, sizeof(qre));
    memset(qim, 0, sizeof(qim));
    for (int L = 0; L <= l_in; L++) {
        for (int M = 0; M <= L; M++) {
            const double wr = (M == 0) ? w_in[L * L] : w_in[L * L + 2 * M - 1];
            const double wi = (M == 0) ? 0.0 : w_in[L * L + 2 * M];
            if (wr == 0.0 && wi == 0.0)
                continue;
            const int l_hi = L < l_out ? L : l_out;
            for (int l = 0; l <= l_hi; l++) {
                const int dl = L - l, ob = dl * dl + dl, qb = l * l + l;
                const int m_lo = (-l > M - dl) ? -l : (M - dl);
                const int m_hi = (l < M + dl) ? l : (M + dl);
                for (int m = m_lo; m <= m_hi; m++) {
                    const int oi = ob + (M - m), qi_ = qb + m;
                    qre[qi_] += ore[oi] * wr + oim[oi] * wi;
                    qim[qi_] += -oim[oi] * wr + ore[oi] * wi;
                }
            }
        }
    }
    for (int l = 0; l <= l_out; l++) {
        const int b = l * l + l;
        w_out[l * l] += qre[b];
        for (int m = 1; m <= l; m++) {
            const double sm = (m & 1) ? -1.0 : 1.0;
            w_out[l * l + 2 * m - 1] += qre[b + m] + sm * qre[b - m];
            w_out[l * l + 2 * m] += qim[b + m] - sm * qim[b - m];
        }
    }
}

typedef struct {
    marij_node_t *nodes;
    int64_t n, cap;
    int32_t *ord, *tmp;
    const double *xyz;
} marij_tbuild_t;

static int32_t marij_tree_rec(marij_tbuild_t *tb, int32_t l0, int32_t l1, int32_t parent, int depth) {
    if (tb->n >= tb->cap) {
        const int64_t ncap = tb->cap ? tb->cap * 2 : 64;
        marij_node_t *nn = realloc(tb->nodes, (size_t)ncap * sizeof(marij_node_t));
        if (!nn)
            return -1;
        tb->nodes = nn;
        tb->cap = ncap;
    }
    const int32_t id = (int32_t)tb->n++;
    double bmin[3] = { 1e30, 1e30, 1e30 }, bmax[3] = { -1e30, -1e30, -1e30 };
    double cx = 0.0, cy = 0.0, cz = 0.0;
    const int32_t cnt = l1 - l0;
    for (int32_t i = l0; i < l1; i++) {
        const double *r = tb->xyz + 3 * (int64_t)tb->ord[i];
        cx += r[0]; cy += r[1]; cz += r[2];
        for (int d = 0; d < 3; d++) {
            if (r[d] < bmin[d]) bmin[d] = r[d];
            if (r[d] > bmax[d]) bmax[d] = r[d];
        }
    }
    const double inv_cnt = cnt > 0 ? (1.0 / (double)cnt) : 0.0;
    cx *= inv_cnt; cy *= inv_cnt; cz *= inv_cnt;
    double rad2 = 0.0;
    for (int32_t i = l0; i < l1; i++) {
        const double *r = tb->xyz + 3 * (int64_t)tb->ord[i];
        const double dx = r[0] - cx, dy = r[1] - cy, dz = r[2] - cz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > rad2) rad2 = d2;
    }
    tb->nodes[id] = (marij_node_t) {
        cx, cy, cz, sqrt(rad2), 0.0, 0.0, 0.0, 0.0, 0.0, parent, { -1, -1, -1, -1, -1, -1, -1, -1 }, 0, l0, l1, 0, 0
    };
    if (cnt <= 8 || depth >= 12 || rad2 < 1e-8)
        return id;
    const double mx = 0.5 * (bmin[0] + bmax[0]);
    const double my = 0.5 * (bmin[1] + bmax[1]);
    const double mz = 0.5 * (bmin[2] + bmax[2]);
    int32_t oct_cnt[8] = { 0 }, oct_off[8] = { 0 };
    for (int32_t i = l0; i < l1; i++) {
        const double *r = tb->xyz + 3 * (int64_t)tb->ord[i];
        const int o = (r[0] >= mx ? 1 : 0) | (r[1] >= my ? 2 : 0) | (r[2] >= mz ? 4 : 0);
        oct_cnt[o]++;
    }
    int n_nonempty = 0;
    for (int o = 0; o < 8; o++)
        if (oct_cnt[o] > 0) n_nonempty++;
    if (n_nonempty <= 1)
        return id;
    int32_t cur = l0;
    for (int o = 0; o < 8; o++) {
        oct_off[o] = cur;
        cur += oct_cnt[o];
    }
    int32_t oct_pos[8];
    memcpy(oct_pos, oct_off, sizeof(oct_pos));
    for (int32_t i = l0; i < l1; i++) {
        const double *r = tb->xyz + 3 * (int64_t)tb->ord[i];
        const int o = (r[0] >= mx ? 1 : 0) | (r[1] >= my ? 2 : 0) | (r[2] >= mz ? 4 : 0);
        tb->tmp[oct_pos[o]++] = tb->ord[i];
    }
    memcpy(tb->ord + l0, tb->tmp + l0, (size_t)cnt * sizeof(int32_t));
    int nch = 0;
    for (int o = 0; o < 8; o++) {
        if (oct_cnt[o] == 0)
            continue;
        const int32_t ch = marij_tree_rec(tb, oct_off[o], oct_off[o] + oct_cnt[o], id, depth + 1);
        if (ch < 0)
            return -1;
        tb->nodes[id].child[nch++] = ch;
    }
    tb->nodes[id].nchild = nch;
    return id;
}

typedef struct {
    const gdft_df_stream *s;
    const marij_node_t *p_nodes, *a_nodes;
    const int32_t *p_ord, *a_ord;
    const double *cxyz, *max_iz, *max_sh_p, *max_ce, *max_ia;
    const uint8_t *max_la;
    const uint8_t *has_p, *has_a;
    uint64_t *far;
    uint8_t *far_at, *p_used, *a_used;
    marij_tpair_t *tm2l;
    int64_t n_tm2l, cap_tm2l;
    marij_lpair_t *lm2l;
    int64_t n_lm2l, cap_lm2l;
    int64_t nfar_bits;
} marij_trav_t;

static void marij_dual_trav(marij_trav_t *tv, int32_t up, int32_t ua, int *oom) {
    if (*oom)
        return;
    const marij_node_t pn = tv->p_nodes[up], an = tv->a_nodes[ua];
    if (!pn.bin_mask || !an.bin_mask)
        return;
    const int64_t natm = tv->s->natm, ncells = tv->s->marij_ncells;
    const double dx = an.cx - pn.cx, dy = an.cy - pn.cy, dz = an.cz - pn.cz;
    const double dist = sqrt(dx * dx + dy * dy + dz * dz);
    const int can_cluster = ((pn.leaf1 - pn.leaf0) > 1 || (an.leaf1 - an.leaf0) > 1);
    if (can_cluster && (pn.rad + an.rad) < 0.25 * dist
        && dist > tv->s->cfg.marij_ws[an.max_la] * (pn.rad + pn.max_rp + an.rad)
        && dist > pn.rad + an.rad + pn.max_sh + pn.max_ce * sqrt(pn.max_iz + an.max_ia)) {
        if (tv->n_tm2l >= tv->cap_tm2l) {
            const int64_t nc = tv->cap_tm2l ? tv->cap_tm2l * 2 : 256;
            marij_tpair_t *nt = realloc(tv->tm2l, (size_t)nc * sizeof(marij_tpair_t));
            if (!nt) {
                *oom = 1;
                return;
            }
            tv->tm2l = nt;
            tv->cap_tm2l = nc;
        }
        tv->tm2l[tv->n_tm2l++] = (marij_tpair_t) { up, ua };
        for (int32_t ip = pn.leaf0; ip < pn.leaf1; ip++) {
            const int64_t c = tv->p_ord[ip];
            for (int32_t ia = an.leaf0; ia < an.leaf1; ia++) {
                const int64_t b = tv->a_ord[ia];
                uint64_t mask = 0;
                for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                    const int64_t pidx = c * _MARIJ_NBINS + bp;
                    if (!tv->has_p[pidx])
                        continue;
                    for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                        const int64_t aidx = b * _MARIJ_NBINS + ba;
                        if (!tv->has_a[aidx])
                            continue;
                        mask |= (1ULL << (bp * _MARIJ_NBINS + ba));
                        tv->far_at[(b * _MARIJ_NBINS + ba) * ncells + c] |= (uint8_t)(1u << bp);
                        tv->p_used[pidx] = 1;
                        tv->a_used[aidx] = 1;
                        tv->nfar_bits++;
                    }
                }
                tv->far[c * natm + b] |= mask;
            }
        }
        return;
    }
    if (pn.nchild == 0 && an.nchild == 0) {
        for (int32_t ip = pn.leaf0; ip < pn.leaf1; ip++) {
            const int64_t c = tv->p_ord[ip];
            const double *rc = tv->cxyz + 3 * c;
            for (int32_t ia = an.leaf0; ia < an.leaf1; ia++) {
                const int64_t b = tv->a_ord[ia];
                const double *rb = tv->s->env + tv->s->atm[b * 6 + 1];
                const double ldx = rb[0] - rc[0], ldy = rb[1] - rc[1], ldz = rb[2] - rc[2];
                const double ldist = sqrt(ldx * ldx + ldy * ldy + ldz * ldz);
                uint64_t mask = 0;
                for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                    const int64_t pidx = c * _MARIJ_NBINS + bp;
                    if (!tv->has_p[pidx])
                        continue;
                    const double iz = tv->max_iz[pidx], sh = tv->max_sh_p[pidx], ce = tv->max_ce[pidx];
                    const double r_p = sh + tv->s->cfg.marij_mp_fac * sqrt(iz);
                    for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                        const int64_t aidx = b * _MARIJ_NBINS + ba;
                        if (!tv->has_a[aidx])
                            continue;
                        if (ldist > tv->s->cfg.marij_ws[tv->max_la[aidx]] * r_p
                            && ldist > sh + ce * sqrt(iz + tv->max_ia[aidx])) {
                            mask |= (1ULL << (bp * _MARIJ_NBINS + ba));
                            tv->far_at[(b * _MARIJ_NBINS + ba) * ncells + c] |= (uint8_t)(1u << bp);
                            tv->p_used[pidx] = 1;
                            tv->a_used[aidx] = 1;
                            tv->nfar_bits++;
                        }
                    }
                }
                if (mask) {
                    tv->far[c * natm + b] |= mask;
                    if (tv->n_lm2l >= tv->cap_lm2l) {
                        const int64_t nc = tv->cap_lm2l ? tv->cap_lm2l * 2 : 512;
                        marij_lpair_t *nl = realloc(tv->lm2l, (size_t)nc * sizeof(marij_lpair_t));
                        if (!nl) {
                            *oom = 1;
                            return;
                        }
                        tv->lm2l = nl;
                        tv->cap_lm2l = nc;
                    }
                    tv->lm2l[tv->n_lm2l++] = (marij_lpair_t) { (int32_t)c, (int32_t)b, mask };
                }
            }
        }
        return;
    }
    if (pn.nchild > 0 && (an.nchild == 0 || pn.rad >= an.rad)) {
        for (int i = 0; i < pn.nchild && !*oom; i++)
            marij_dual_trav(tv, pn.child[i], ua, oom);
    } else {
        for (int j = 0; j < an.nchild && !*oom; j++)
            marij_dual_trav(tv, up, an.child[j], oom);
    }
}

static int64_t marij_build_cells(gdft_df_stream *s, double **out_cxyz) {
    const int64_t natm = s->natm, nact = s->nact;
    const gdft_mark mk = gdft_arena_mark();
    double pmin[3] = { s->pgeo[0].px, s->pgeo[0].py, s->pgeo[0].pz };
    for (int64_t r = 1; r < nact; r++) {
        if (s->pgeo[r].px < pmin[0]) pmin[0] = s->pgeo[r].px;
        if (s->pgeo[r].py < pmin[1]) pmin[1] = s->pgeo[r].py;
        if (s->pgeo[r].pz < pmin[2]) pmin[2] = s->pgeo[r].pz;
    }
    const double inv_h = 1.0 / s->cfg.marij_cell_h;
    marij_cell_key_t *ckeys = gdft_take((size_t)nact * sizeof(marij_cell_key_t));
    int64_t ninter = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int32_t ai = s->bas[(int64_t)s->pairs[r].i * 8 + 0];
        const int32_t aj = s->bas[(int64_t)s->pairs[r].j * 8 + 0];
        if (ai == aj) {
            s->pgeo[r].atm = ai;
        } else {
            const int64_t gx = (int64_t)floor((s->pgeo[r].px - pmin[0]) * inv_h);
            const int64_t gy = (int64_t)floor((s->pgeo[r].py - pmin[1]) * inv_h);
            const int64_t gz = (int64_t)floor((s->pgeo[r].pz - pmin[2]) * inv_h);
            const int64_t key = ((gx & 0xFFFFFLL) << 40) | ((gy & 0xFFFFFLL) << 20) | (gz & 0xFFFFFLL);
            ckeys[ninter++] = (marij_cell_key_t) { key, (int32_t)r };
        }
    }
    if (ninter > 1)
        qsort(ckeys, (size_t)ninter, sizeof(marij_cell_key_t), cmp_marij_cell_key);

    int64_t ncells = natm;
    for (int64_t i = 0; i < ninter; ) {
        int64_t j = i + 1;
        while (j < ninter && ckeys[j].key == ckeys[i].key)
            j++;
        for (int64_t t = i; t < j; t++)
            s->pgeo[ckeys[t].pair_idx].atm = (int32_t)ncells;
        ncells++;
        i = j;
    }
    double *cxyz = malloc((size_t)(ncells * 3) * sizeof(double));
    if (!cxyz) {
        gdft_arena_free(mk);
        return 0;
    }
    for (int64_t a = 0; a < natm; a++) {
        const double *ra = s->env + s->atm[a * 6 + 1];
        cxyz[3 * a + 0] = ra[0];
        cxyz[3 * a + 1] = ra[1];
        cxyz[3 * a + 2] = ra[2];
    }
    int64_t cid = natm;
    for (int64_t i = 0; i < ninter; ) {
        int64_t j = i + 1;
        while (j < ninter && ckeys[j].key == ckeys[i].key)
            j++;
        const stream_pair_geo_t g0 = s->pgeo[ckeys[i].pair_idx];
        double lo[3] = { g0.px, g0.py, g0.pz };
        double hi[3] = { g0.px, g0.py, g0.pz };
        for (int64_t t = i + 1; t < j; t++) {
            const stream_pair_geo_t g = s->pgeo[ckeys[t].pair_idx];
            if (g.px < lo[0]) lo[0] = g.px;
            if (g.px > hi[0]) hi[0] = g.px;
            if (g.py < lo[1]) lo[1] = g.py;
            if (g.py > hi[1]) hi[1] = g.py;
            if (g.pz < lo[2]) lo[2] = g.pz;
            if (g.pz > hi[2]) hi[2] = g.pz;
        }
        cxyz[3 * cid + 0] = 0.5 * (lo[0] + hi[0]);
        cxyz[3 * cid + 1] = 0.5 * (lo[1] + hi[1]);
        cxyz[3 * cid + 2] = 0.5 * (lo[2] + hi[2]);
        cid++;
        i = j;
    }
    gdft_arena_free(mk);
    *out_cxyz = cxyz;
    return ncells;
}

static int marij_assign_bins(gdft_df_stream *s, const double *cxyz, double *max_iz, double *max_sh_p,
    double *max_ce, double *max_ia, uint8_t *has_p, uint8_t *has_a, uint8_t *max_la) {
    const int64_t nact = s->nact, naxsh = s->naxsh;
    double max_qk_all = 0.0;
    for (int64_t ak = 0; ak < naxsh; ak++)
        if (s->aux[ak].qk > max_qk_all)
            max_qk_all = s->aux[ak].qk;
    const double ovlp_tol = s->tol > 0.0 ? s->tol : 1e-10;
    const double prim_log_cut = s->tol > 0.0 ? (-1.5 * log(s->tol)) : 36.0;
    const double prim_wcut = s->tol > 0.0 ? s->tol : 1e-10;
    const double ovlp_max = s->cfg.marij_ovlp_max, c_min = 0.75 * ovlp_max;

    for (int64_t r = 0; r < nact; r++) {
        const pair3c_t pr = s->pairs[r];
        const int *bi = s->bas + (int64_t)pr.i * 8, *bj = s->bas + (int64_t)pr.j * 8;
        const int li = bi[1], lj = bj[1];
        const int32_t cid = s->pgeo[r].atm;
        const double *rc = cxyz + 3 * (int64_t)cid;
        const double *ri = s->env + s->atm[bi[0] * 6 + 1];
        const double *rj = s->env + s->atm[bj[0] * 6 + 1];
        int32_t bin = _MARIJ_NBINS;
        if (li <= _MARIJ_LAUX_MAX && lj <= _MARIJ_LAUX_MAX) {
            const double q_prod = pr.q * max_qk_all;
            double c_eff = c_min;
            if (q_prod > ovlp_tol) {
                const double c_est = sqrt(log(q_prod / ovlp_tol));
                c_eff = c_est < c_min ? c_min : (c_est > ovlp_max ? ovlp_max : c_est);
            }
            const int npi = bi[2], npj = bj[2], nci = bi[3], ncj = bj[3];
            const double *ei = s->env + bi[5], *ej = s->env + bj[5];
            const double *ci = s->env + bi[6], *cj = s->env + bj[6];
            const double dxij = ri[0] - rj[0], dyij = ri[1] - rj[1], dzij = ri[2] - rj[2];
            const double r2_ij = dxij * dxij + dyij * dyij + dzij * dzij;
            double r_key = 0.0, shift = 0.0, inv_z = 0.0;
            int found = 0;
            for (int p = 0; p < npi; p++) {
                const double ep = ei[p];
                double cp = 0.0;
                for (int ui = 0; ui < nci; ui++) {
                    const double v = fabs(ci[ui * npi + p]);
                    if (v > cp) cp = v;
                }
                if (cp == 0.0)
                    continue;
                for (int q = 0; q < npj; q++) {
                    const double eq = ej[q];
                    const double iz = 1.0 / (ep + eq);
                    const double arg = ep * eq * iz * r2_ij;
                    if (arg > prim_log_cut)
                        continue;
                    double cq = 0.0;
                    for (int uj = 0; uj < ncj; uj++) {
                        const double v = fabs(cj[uj * npj + q]);
                        if (v > cq) cq = v;
                    }
                    const double pi_iz = _MARIJ_PI * iz;
                    const double w = cp * cq * pi_iz * sqrt(pi_iz) * exp(-arg);
                    if (w < prim_wcut)
                        continue;
                    const double px = (ep * ri[0] + eq * rj[0]) * iz - rc[0];
                    const double py = (ep * ri[1] + eq * rj[1]) * iz - rc[1];
                    const double pz = (ep * ri[2] + eq * rj[2]) * iz - rc[2];
                    const double sh_pq = sqrt(px * px + py * py + pz * pz);
                    const double v_key = sh_pq + c_eff * sqrt(iz);
                    if (!found || v_key > r_key) r_key = v_key;
                    if (!found || sh_pq > shift) shift = sh_pq;
                    if (!found || iz > inv_z) inv_z = iz;
                    found = 1;
                }
            }
            if (!found) {
                const double ai = stream_sh_amin(s->bas, s->env, pr.i);
                const double aj = stream_sh_amin(s->bas, s->env, pr.j);
                inv_z = 1.0 / (ai + aj);
                const double px = (ai * ri[0] + aj * rj[0]) * inv_z - rc[0];
                const double py = (ai * ri[1] + aj * rj[1]) * inv_z - rc[1];
                const double pz = (ai * ri[2] + aj * rj[2]) * inv_z - rc[2];
                shift = sqrt(px * px + py * py + pz * pz);
                r_key = shift + c_eff * sqrt(inv_z);
            }
            bin = marij_extent_bin(r_key, _MARIJ_PBIN_EDGE);
            if (bin < _MARIJ_NBINS) {
                const int64_t idx = (int64_t)cid * _MARIJ_NBINS + bin;
                has_p[idx] = 1;
                if (inv_z > max_iz[idx]) max_iz[idx] = inv_z;
                if (shift > max_sh_p[idx]) max_sh_p[idx] = shift;
                if (c_eff > max_ce[idx]) max_ce[idx] = c_eff;
            }
        }
        s->pgeo[r].bin = bin;
        s->pgeo[r].mp_off = -1;
    }

    int laux_max = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const int64_t sh = s->aux[ak].sh;
        const int *bk = s->bas + sh * 8;
        const int lk = bk[1];
        const int32_t a_aux = bk[0];
        int32_t bin = _MARIJ_NBINS;
        if (lk <= _MARIJ_LAUX_MAX) {
            const double inv_a = 1.0 / stream_sh_amin(s->bas, s->env, sh);
            const double s_ia = sqrt(inv_a);
            if (s_ia <= _MARIJ_SP_EDGE[1]) {
                if (lk == 0)
                    bin = (s_ia <= _MARIJ_SP_EDGE[0]) ? 0 : 1;
                else if (lk == 1)
                    bin = (s_ia <= _MARIJ_SP_EDGE[0]) ? 2 : 3;
                else if (lk == 2)
                    bin = (s_ia <= _MARIJ_D_EDGE[0]) ? 4 : 5;
                else if (lk == 3)
                    bin = 6;
                else if (lk == 4)
                    bin = 7;
            }
            if (bin < _MARIJ_NBINS) {
                const int64_t idx = (int64_t)a_aux * _MARIJ_NBINS + bin;
                has_a[idx] = 1;
                if (inv_a > max_ia[idx]) max_ia[idx] = inv_a;
                if ((uint8_t)lk > max_la[idx]) max_la[idx] = (uint8_t)lk;
                if (lk > laux_max) laux_max = lk;
            }
        }
        s->aux[ak].atm = a_aux;
        s->aux[ak].bin = bin;
        s->aux[ak].mp_off = -1;
    }
    return laux_max;
}

static int marij_pack_csr(gdft_df_stream *s, const marij_trav_t *tv, int64_t pnn, int64_t ann) {
    const int64_t natm = s->natm, ncells = s->marij_ncells, ntm = tv->n_tm2l, nlm = tv->n_lm2l;
    const gdft_mark mk = gdft_arena_mark();
    int64_t *tm_a_bnds = calloc((size_t)(ann + 1), sizeof(int64_t));
    int64_t *tm_p_bnds = calloc((size_t)(pnn + 1), sizeof(int64_t));
    int32_t *tm_pa = malloc((size_t)(ntm > 0 ? ntm : 1) * sizeof(int32_t));
    int32_t *tm_ap = malloc((size_t)(ntm > 0 ? ntm : 1) * sizeof(int32_t));
    int64_t *lm_a_bnds = calloc((size_t)(natm + 1), sizeof(int64_t));
    int64_t *lm_p_bnds = calloc((size_t)(ncells + 1), sizeof(int64_t));
    marij_lpair_t *lm_by_a = malloc((size_t)(nlm > 0 ? nlm : 1) * sizeof(marij_lpair_t));
    marij_lpair_t *lm_by_p = malloc((size_t)(nlm > 0 ? nlm : 1) * sizeof(marij_lpair_t));
    if (!tm_a_bnds || !tm_p_bnds || !tm_pa || !tm_ap
        || !lm_a_bnds || !lm_p_bnds || !lm_by_a || !lm_by_p) {
        free(tm_a_bnds); free(tm_p_bnds); free(tm_pa); free(tm_ap);
        free(lm_a_bnds); free(lm_p_bnds); free(lm_by_a); free(lm_by_p);
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < ntm; i++) {
        tm_a_bnds[tv->tm2l[i].a_node + 1]++;
        tm_p_bnds[tv->tm2l[i].p_node + 1]++;
    }
    for (int64_t i = 0; i < ann; i++) tm_a_bnds[i + 1] += tm_a_bnds[i];
    for (int64_t i = 0; i < pnn; i++) tm_p_bnds[i + 1] += tm_p_bnds[i];
    int64_t *cur_a = gdft_take((size_t)ann * sizeof(int64_t));
    int64_t *cur_p = gdft_take((size_t)pnn * sizeof(int64_t));
    memcpy(cur_a, tm_a_bnds, (size_t)ann * sizeof(int64_t));
    memcpy(cur_p, tm_p_bnds, (size_t)pnn * sizeof(int64_t));
    for (int64_t i = 0; i < ntm; i++) {
        tm_pa[cur_a[tv->tm2l[i].a_node]++] = tv->tm2l[i].p_node;
        tm_ap[cur_p[tv->tm2l[i].p_node]++] = tv->tm2l[i].a_node;
    }
    for (int64_t i = 0; i < nlm; i++) {
        lm_a_bnds[tv->lm2l[i].atm + 1]++;
        lm_p_bnds[tv->lm2l[i].cell + 1]++;
    }
    for (int64_t i = 0; i < natm; i++) lm_a_bnds[i + 1] += lm_a_bnds[i];
    for (int64_t i = 0; i < ncells; i++) lm_p_bnds[i + 1] += lm_p_bnds[i];
    int64_t *lcur_a = gdft_take((size_t)natm * sizeof(int64_t));
    int64_t *lcur_p = gdft_take((size_t)ncells * sizeof(int64_t));
    memcpy(lcur_a, lm_a_bnds, (size_t)natm * sizeof(int64_t));
    memcpy(lcur_p, lm_p_bnds, (size_t)ncells * sizeof(int64_t));
    for (int64_t i = 0; i < nlm; i++) {
        lm_by_a[lcur_a[tv->lm2l[i].atm]++] = tv->lm2l[i];
        lm_by_p[lcur_p[tv->lm2l[i].cell]++] = tv->lm2l[i];
    }
    s->marij_p_nnodes = pnn;
    s->marij_a_nnodes = ann;
    s->marij_n_tm2l = ntm;
    s->marij_n_lm2l = nlm;
    s->marij_tm2l_a_bnds = tm_a_bnds;
    s->marij_tm2l_p_bnds = tm_p_bnds;
    s->marij_tm2l_pa = tm_pa;
    s->marij_tm2l_ap = tm_ap;
    s->marij_lm2l_a_bnds = lm_a_bnds;
    s->marij_lm2l_p_bnds = lm_p_bnds;
    s->marij_lm2l_by_a = lm_by_a;
    s->marij_lm2l_by_p = lm_by_p;
    gdft_arena_free(mk);
    return 0;
}

static void marij_init(gdft_df_stream *s, int64_t nthreads) {
    const int64_t natm = s->natm, nact = s->nact, naxsh = s->naxsh;
    if (natm <= 1 || nact == 0 || naxsh == 0)
        return;
    double *cxyz = NULL;
    const int64_t ncells = marij_build_cells(s, &cxyz);
    if (ncells <= 0 || !cxyz)
        return;

    const gdft_mark mk = gdft_arena_mark();
    double *max_iz = gdft_take_zeros((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_sh_p = gdft_take_zeros((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_ce = gdft_take_zeros((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_ia = gdft_take_zeros((size_t)(natm * _MARIJ_NBINS) * sizeof(double));
    uint8_t *has_p = gdft_take_zeros((size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    uint8_t *has_a = gdft_take_zeros((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    uint8_t *max_la = gdft_take_zeros((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    const int laux_max = marij_assign_bins(s, cxyz, max_iz, max_sh_p, max_ce, max_ia, has_p, has_a, max_la);

    uint64_t *far = calloc((size_t)(ncells * natm), sizeof(uint64_t));
    uint8_t *far_at = calloc((size_t)(natm * _MARIJ_NBINS * ncells), sizeof(uint8_t));
    uint8_t *p_used = gdft_take_zeros((size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    uint8_t *a_used = gdft_take_zeros((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    if (!far || !far_at) {
        free(cxyz);
        free(far);
        free(far_at);
        gdft_arena_free(mk);
        return;
    }

    double *axyz = gdft_take((size_t)(natm * 3) * sizeof(double));
    for (int64_t b = 0; b < natm; b++) {
        const double *rb = s->env + s->atm[b * 6 + 1];
        axyz[3 * b + 0] = rb[0]; axyz[3 * b + 1] = rb[1]; axyz[3 * b + 2] = rb[2];
    }
    int32_t *p_ord = malloc((size_t)ncells * sizeof(int32_t));
    int32_t *a_ord = malloc((size_t)natm * sizeof(int32_t));
    int32_t *p_tmp = gdft_take((size_t)ncells * sizeof(int32_t));
    int32_t *a_tmp = gdft_take((size_t)natm * sizeof(int32_t));
    uint8_t *p_bmask = calloc((size_t)ncells, 1);
    uint8_t *a_bmask = calloc((size_t)natm, 1);
    if (!p_ord || !a_ord || !p_tmp || !a_tmp || !p_bmask || !a_bmask) {
        free(cxyz); free(far); free(far_at); free(p_ord); free(a_ord); free(p_bmask); free(a_bmask);
        gdft_arena_free(mk);
        return;
    }
    for (int64_t c = 0; c < ncells; c++) {
        p_ord[c] = (int32_t)c;
        for (int bp = 0; bp < _MARIJ_NBINS; bp++)
            if (has_p[c * _MARIJ_NBINS + bp]) p_bmask[c] |= (uint8_t)(1u << bp);
    }
    for (int64_t b = 0; b < natm; b++) {
        a_ord[b] = (int32_t)b;
        for (int ba = 0; ba < _MARIJ_NBINS; ba++)
            if (has_a[b * _MARIJ_NBINS + ba]) a_bmask[b] |= (uint8_t)(1u << ba);
    }
    marij_tbuild_t ptb = { NULL, 0, 0, p_ord, p_tmp, cxyz };
    marij_tbuild_t atb = { NULL, 0, 0, a_ord, a_tmp, axyz };
    if (marij_tree_rec(&ptb, 0, (int32_t)ncells, -1, 0) < 0 || marij_tree_rec(&atb, 0, (int32_t)natm, -1, 0) < 0) {
        free(cxyz); free(far); free(far_at); free(p_ord); free(a_ord); free(p_bmask); free(a_bmask);
        free(ptb.nodes); free(atb.nodes);
        gdft_arena_free(mk);
        return;
    }
    for (int64_t u = ptb.n - 1; u >= 0; u--) {
        marij_node_t *nd = ptb.nodes + u;
        for (int32_t i = nd->leaf0; i < nd->leaf1; i++) {
            const int64_t c = p_ord[i];
            nd->bin_mask |= p_bmask[c];
            for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                const int64_t pidx = c * _MARIJ_NBINS + bp;
                if (!has_p[pidx]) continue;
                const double rp = max_sh_p[pidx] + s->cfg.marij_mp_fac * sqrt(max_iz[pidx]);
                if (rp > nd->max_rp) nd->max_rp = rp;
                if (max_sh_p[pidx] > nd->max_sh) nd->max_sh = max_sh_p[pidx];
                if (max_iz[pidx] > nd->max_iz) nd->max_iz = max_iz[pidx];
                if (max_ce[pidx] > nd->max_ce) nd->max_ce = max_ce[pidx];
            }
        }
    }
    for (int64_t u = atb.n - 1; u >= 0; u--) {
        marij_node_t *nd = atb.nodes + u;
        for (int32_t i = nd->leaf0; i < nd->leaf1; i++) {
            const int64_t b = a_ord[i];
            nd->bin_mask |= a_bmask[b];
            for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                const int64_t aidx = b * _MARIJ_NBINS + ba;
                if (!has_a[aidx]) continue;
                if (max_ia[aidx] > nd->max_ia) nd->max_ia = max_ia[aidx];
                if (max_la[aidx] > nd->max_la) nd->max_la = max_la[aidx];
            }
        }
    }
    s->marij_ncells = ncells;
    marij_trav_t tv = { s, ptb.nodes, atb.nodes, p_ord, a_ord, cxyz, max_iz, max_sh_p, max_ce, max_ia,
        max_la, has_p, has_a, far, far_at, p_used, a_used, NULL, 0, 0, NULL, 0, 0, 0 };
    int trav_oom = 0;
    marij_dual_trav(&tv, 0, 0, &trav_oom);
    if (trav_oom || tv.nfar_bits == 0) {
        free(cxyz); free(far); free(far_at); free(p_ord); free(a_ord); free(p_bmask); free(a_bmask);
        free(ptb.nodes); free(atb.nodes); free(tv.tm2l); free(tv.lm2l);
        s->marij_ncells = 0;
        gdft_arena_free(mk);
        return;
    }
    const int csr_rc = marij_pack_csr(s, &tv, ptb.n, atb.n);
    free(tv.tm2l);
    free(tv.lm2l);
    if (csr_rc != 0) {
        free(cxyz); free(far); free(far_at); free(p_ord); free(a_ord); free(p_bmask); free(a_bmask);
        free(ptb.nodes); free(atb.nodes);
        s->marij_ncells = 0;
        gdft_arena_free(mk);
        return;
    }

    int64_t np_mp = 0, np_pairs_used = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int32_t c = s->pgeo[r].atm, bp = s->pgeo[r].bin;
        if (bp < _MARIJ_NBINS && p_used[(int64_t)c * _MARIJ_NBINS + bp]) {
            s->pgeo[r].mp_off = np_mp;
            np_mp += (int64_t)s->pairs[r].ni * (int64_t)s->pairs[r].nj;
            np_pairs_used++;
        }
    }
    int64_t na_mp = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const int32_t b = s->aux[ak].atm, ba = s->aux[ak].bin;
        if (ba < _MARIJ_NBINS && a_used[(int64_t)b * _MARIJ_NBINS + ba]) {
            s->aux[ak].mp_off = na_mp;
            na_mp += s->aux[ak].nk;
        }
    }

    const int nacomp = (laux_max + 1) * (laux_max + 1);
    double *pmoms = gdft_big_alloc((size_t)(np_mp > 0 ? np_mp : 1) * (size_t)_MARIJ_NCOMP * sizeof(double));
    double *amoms = malloc((size_t)(na_mp > 0 ? na_mp : 1) * (size_t)nacomp * sizeof(double));
    int64_t *cp_bnds = calloc((size_t)(ncells + 1), sizeof(int64_t));
    int32_t *cp_idx = malloc((size_t)(np_pairs_used > 0 ? np_pairs_used : 1) * sizeof(int32_t));
    if (!pmoms || !amoms || !cp_bnds || !cp_idx) {
        free(cxyz);
        free(far);
        free(far_at);
        gdft_big_free(pmoms);
        free(amoms);
        free(cp_bnds);
        free(cp_idx);
        free(p_ord); free(a_ord); free(p_bmask); free(a_bmask);
        free(ptb.nodes); free(atb.nodes);
        free(s->marij_tm2l_a_bnds); free(s->marij_tm2l_p_bnds);
        free(s->marij_tm2l_pa); free(s->marij_tm2l_ap);
        free(s->marij_lm2l_a_bnds); free(s->marij_lm2l_p_bnds);
        free(s->marij_lm2l_by_a); free(s->marij_lm2l_by_p);
        s->marij_tm2l_a_bnds = NULL; s->marij_tm2l_p_bnds = NULL;
        s->marij_tm2l_pa = NULL; s->marij_tm2l_ap = NULL;
        s->marij_lm2l_a_bnds = NULL; s->marij_lm2l_p_bnds = NULL;
        s->marij_lm2l_by_a = NULL; s->marij_lm2l_by_p = NULL;
        s->marij_ncells = 0;
        gdft_arena_free(mk);
        return;
    }

    for (int64_t r = 0; r < nact; r++)
        if (s->pgeo[r].mp_off >= 0)
            cp_bnds[s->pgeo[r].atm + 1]++;
    for (int64_t c = 0; c < ncells; c++)
        cp_bnds[c + 1] += cp_bnds[c];
    int64_t *cp_cur = gdft_take((size_t)ncells * sizeof(int64_t));
    memcpy(cp_cur, cp_bnds, (size_t)ncells * sizeof(int64_t));
    for (int64_t r = 0; r < nact; r++)
        if (s->pgeo[r].mp_off >= 0)
            cp_idx[cp_cur[s->pgeo[r].atm]++] = (int32_t)r;

    marij_term_t *terms = gdft_take((size_t)_MARIJ_MAX_TERMS * sizeof(marij_term_t));
    const int nterms = marij_build_opoly(_MARIJ_LP, terms);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *cart_m = scr(4, 15 * 15 * _MARIJ_NCOMP);
        double *tmp_m = scr(5, 15 * 15 * _MARIJ_NCOMP);
#pragma omp for schedule(dynamic, 16)
        for (int64_t r = 0; r < nact; r++) {
            const int64_t moff = s->pgeo[r].mp_off;
            if (moff < 0)
                continue;
            const double *rc = cxyz + 3 * (int64_t)s->pgeo[r].atm;
            marij_pair_moments(s, r, terms, nterms, rc, cart_m, tmp_m, pmoms + moff * _MARIJ_NCOMP);
        }
#pragma omp for schedule(dynamic, 4)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const int64_t moff = s->aux[ak].mp_off;
            if (moff < 0)
                continue;
            marij_aux_moments(s, ak, terms, nterms, nacomp, amoms + moff * nacomp);
        }
    }

    s->marij_ready = 1;
    s->marij_laux = laux_max;
    s->marij_nacomp = nacomp;
    s->marij_ncells = ncells;
    s->marij_np_mp = np_mp;
    s->marij_na_mp = na_mp;
    s->marij_cxyz = cxyz;
    s->marij_far = far;
    s->marij_far_at = far_at;
    s->marij_pmoms = pmoms;
    s->marij_amoms = amoms;
    s->marij_cp_bnds = cp_bnds;
    s->marij_cp_idx = cp_idx;
    s->marij_p_nodes = ptb.nodes;
    s->marij_a_nodes = atb.nodes;
    s->marij_p_ord = p_ord;
    s->marij_a_ord = a_ord;
    s->marij_p_bmask = p_bmask;
    s->marij_a_bmask = a_bmask;
    gdft_arena_free(mk);
}

static int cmp_stream_proj_pair(const void *a, const void *b) {
    const double qa = ((const stream_proj_pair_t *)a)->qd, qb = ((const stream_proj_pair_t *)b)->qd;
    return (qb > qa) - (qb < qa);
}

static int cmp_stream_acc_aux(const void *a, const void *b) {
    const double qa = ((const stream_acc_aux_t *)a)->qc, qb = ((const stream_acc_aux_t *)b)->qc;
    return (qb > qa) - (qb < qa);
}

static int cmp_stream_pair_work(const void *a, const void *b) {
    const pair3c_t *pa = (const pair3c_t *)a, *pb = (const pair3c_t *)b;
    const double wa = (double)(pa->ni * pa->nj) * pa->q;
    const double wb = (double)(pb->ni * pb->nj) * pb->q;
    return (wb > wa) - (wb < wa);
}

void gdft_3c_stream_free(void *stream) {
    gdft_df_stream *s = (gdft_df_stream *)stream;
    if (!s)
        return;
    if (s->opt && s->opt_del)
        s->opt_del(&s->opt);
    gdft_big_free(s->marij_pmoms);
    free(s->marij_amoms);
    free(s->marij_cxyz);
    free(s->marij_far);
    free(s->marij_far_at);
    free(s->marij_cp_bnds);
    free(s->marij_cp_idx);
    free(s->marij_p_nodes);
    free(s->marij_a_nodes);
    free(s->marij_p_ord);
    free(s->marij_a_ord);
    free(s->marij_p_bmask);
    free(s->marij_a_bmask);
    free(s->marij_tm2l_a_bnds);
    free(s->marij_tm2l_p_bnds);
    free(s->marij_tm2l_pa);
    free(s->marij_tm2l_ap);
    free(s->marij_lm2l_a_bnds);
    free(s->marij_lm2l_p_bnds);
    free(s->marij_lm2l_by_a);
    free(s->marij_lm2l_by_p);
    free(s->boys_tbl);
    free(s->md_p1);
    free(s->md_p2);
    free(s->md_c2);
    free(s->md_add);
    free(s->md_add_t);
    free(s->os_p_bnds);
    free(s->os_p_type);
    free(s->os_pp);
    free(s->os_a_bnds);
    free(s->os_a_type);
    free(s->os_ap);
    free(s->md_atm_lc_bnds);
    free(s->md_atm_ord);
    free(s->md_atm_max_qk);
    free(s->md_lc_max_qk);
    free(s->md_cint_ak);
    free(s->md_ap);
    free(s->atm);
    free(s->bas);
    free(s->env);
    free(s->offs);
    free(s->pairs);
    free(s->pgeo);
    free(s->aux);
    free(s);
}

void gdft_stream_cfg_init(gdft_stream_cfg *cfg) {
    if (!cfg)
        return;
    cfg->qqr_ext_fac = 2.0;
    cfg->dtol_fac = 1e-1;
    cfg->marij_cell_h = 2.0;
    cfg->marij_ovlp_max = 4.8;
    cfg->marij_mp_fac = 1.45;
    cfg->marij_ws[0] = 2.50;
    cfg->marij_ws[1] = 3.10;
    cfg->marij_ws[2] = 3.65;
    cfg->marij_ws[3] = 4.20;
    cfg->marij_ws[4] = 4.75;
}

void gdft_3c_stream_set_cfg(void *stream, const gdft_stream_cfg *cfg) {
    gdft_df_stream *s = (gdft_df_stream *)stream;
    if (!s || !cfg)
        return;
    gdft_stream_cfg next;
    gdft_stream_cfg_init(&next);
    if (cfg->qqr_ext_fac > 0.0)
        next.qqr_ext_fac = cfg->qqr_ext_fac;
    if (cfg->dtol_fac > 0.0)
        next.dtol_fac = cfg->dtol_fac;
    if (cfg->marij_cell_h > 0.0)
        next.marij_cell_h = cfg->marij_cell_h;
    if (cfg->marij_ovlp_max > 0.0)
        next.marij_ovlp_max = cfg->marij_ovlp_max;
    if (cfg->marij_mp_fac > 0.0)
        next.marij_mp_fac = cfg->marij_mp_fac;
    for (int l = 0; l < 5; l++)
        if (cfg->marij_ws[l] > 0.0)
            next.marij_ws[l] = cfg->marij_ws[l];
    if (next.qqr_ext_fac != s->cfg.qqr_ext_fac) {
        const double ef = next.qqr_ext_fac;
        for (int64_t a = 0; a < s->naxsh; a++) {
            const double amin = stream_sh_amin(s->bas, s->env, s->aux[a].sh);
            s->aux[a].ext = ef / sqrt(amin);
        }
        for (int64_t r = 0; r < s->nact; r++) {
            const int64_t si = s->pairs[r].i, sj = s->pairs[r].j;
            const double *ri = s->env + s->atm[s->bas[si * 8 + 0] * 6 + 1];
            const double *rj = s->env + s->atm[s->bas[sj * 8 + 0] * 6 + 1];
            const double ai = stream_sh_amin(s->bas, s->env, si), aj = stream_sh_amin(s->bas, s->env, sj);
            const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
            s->pgeo[r].ext = ef * sqrt(1.0 / (ai + aj)) + 0.5 * sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    s->cfg = next;
}

void gdft_3c_stream_set_opt(void *stream, void *opt, void (*opt_del)(void **)) {
    gdft_df_stream *s = (gdft_df_stream *)stream;
    if (!s)
        return;
    if (s->opt && s->opt_del)
        s->opt_del(&s->opt);
    s->opt = opt;
    s->opt_del = opt_del;
}

size_t gdft_3c_stream_cache_bytes(const void *stream) {
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    if (!s)
        return 0;
    size_t bytes = 0;
    if (s->marij_pmoms)
        bytes += (size_t)s->marij_np_mp * (size_t)_MARIJ_NCOMP * sizeof(double);
    return bytes;
}

void gdft_3c_stream_fill_cache(void *stream, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    gdft_df_stream *s = (gdft_df_stream *)stream;
    if (!s || s->tot_nij <= 0)
        return;
    if (!s->marij_ready)
        marij_init(s, nthreads);
    if (!s->os_ready)
        stream_os_init(s);
}

void *gdft_3c_stream_new(int64_t fn3, int64_t w3, const int64_t *offs, int64_t norb,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, const double *qpair,
    const double *qaux, double tol, const int *atm, int64_t natm, const int *bas,
    int64_t nbas, const double *env, int64_t env_len) {
    gdft_df_stream *s = calloc(1, sizeof(gdft_df_stream));
    if (!s)
        return NULL;
    s->fn3 = fn3;
    s->w3 = w3;
    s->norb = norb;
    s->nbas = nbas;
    s->natm = natm;
    s->n = offs[norb];
    s->naux = offs[nbas] - s->n;
    s->max_sh = max_sh(offs, nbas);
    s->naxsh = nbas - norb;
    s->tol = tol;
    gdft_stream_cfg_init(&s->cfg);

    s->atm = malloc((size_t)(natm * 6) * sizeof(int));
    s->bas = malloc((size_t)(nbas * 8) * sizeof(int));
    s->env = malloc((size_t)env_len * sizeof(double));
    s->offs = malloc((size_t)(nbas + 1) * sizeof(int64_t));
    s->aux = malloc((size_t)(s->naxsh > 0 ? s->naxsh : 1) * sizeof(stream_aux_t));
    if (!s->atm || !s->bas || !s->env || !s->offs || !s->aux) {
        gdft_3c_stream_free(s);
        return NULL;
    }
    memcpy(s->atm, atm, (size_t)(natm * 6) * sizeof(int));
    memcpy(s->bas, bas, (size_t)(nbas * 8) * sizeof(int));
    memcpy(s->env, env, (size_t)env_len * sizeof(double));
    memcpy(s->offs, offs, (size_t)(nbas + 1) * sizeof(int64_t));

    const int64_t n = s->n, naxsh = s->naxsh;
    const gdft_mark mk = gdft_arena_mark();
    braket_t *aux_ord = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(braket_t));
    double max_qk = 0.0;
    for (int64_t a = 0; a < naxsh; a++) {
        const double qk = qaux[a];
        if (qk > max_qk)
            max_qk = qk;
        const int64_t sh = norb + a;
        const int64_t l = bas[sh * 8 + 1];
        const int64_t nprim = bas[sh * 8 + 2] > 0 ? bas[sh * 8 + 2] : 1;
        const double cost_per_fn = (double)(nprim * (l + 1) * (l + 2)) + 1e-6 * qk;
        aux_ord[a] = (braket_t) { cost_per_fn, (int32_t)sh, 0 };
    }
    qsort(aux_ord, (size_t)naxsh, sizeof(braket_t), cmp_braket);
    for (int64_t a = 0; a < naxsh; a++) {
        const int64_t sh = aux_ord[a].i;
        const int l = bas[sh * 8 + 1];
        const int nctr = bas[sh * 8 + 3];
        const int32_t nk = (int32_t)(offs[sh + 1] - offs[sh]);
        const int l_eff = (l >= 2 && nk != nctr * (2 * l + 1)) ? (l & 1) : l;
        const int32_t atm_k = bas[sh * 8 + 0];
        const double *rk = env + atm[atm_k * 6 + 1];
        const double amin = stream_sh_amin(bas, env, sh);
        const double qk = qaux[sh - norb];
        const double mp_q = (l_eff >= 0 && l_eff <= 5) ? (qk * _STREAM_QQR_DFACT[l_eff] * pow(amin, -(0.5 * (double)l_eff + 0.25))) : qk;
        s->aux[a] = (stream_aux_t) {
            qk, mp_q, rk[0], rk[1], rk[2], s->cfg.qqr_ext_fac / sqrt(amin),
            (int32_t)sh, (int32_t)(offs[sh] - n), nk, -1, (int32_t)l_eff, atm_k, _MARIJ_NBINS, -1
        };
    }
    gdft_arena_free(mk);

    int64_t nact = 0;
    for (int64_t p = 0; p < npairs; p++)
        if (qpair[p] * max_qk >= tol)
            nact++;
    s->pairs = malloc((size_t)(nact > 0 ? nact : 1) * sizeof(pair3c_t));
    if (!s->pairs) {
        gdft_3c_stream_free(s);
        return NULL;
    }
    double max_qp = 0.0;
    int64_t idx = 0;
    for (int64_t p = 0; p < npairs; p++) {
        const double qp = qpair[p];
        if (qp * max_qk < tol)
            continue;
        if (qp > max_qp)
            max_qp = qp;
        int64_t i = sh0[p], j = sh1[p];
        if (offs[i] < offs[j]) {
            const int64_t tmp = i;
            i = j;
            j = tmp;
        }
        const int64_t i0 = offs[i], j0 = offs[j];
        s->pairs[idx++] = (pair3c_t) {
            qp, 0, (int32_t)i, (int32_t)j, (int32_t)i0, (int32_t)j0,
            (int32_t)(offs[i + 1] - i0), (int32_t)(offs[j + 1] - j0)
        };
    }
    s->nact = idx;
    s->max_qp = max_qp;
    qsort(s->pairs, (size_t)idx, sizeof(pair3c_t), cmp_stream_pair_work);
    s->pgeo = malloc((size_t)(idx > 0 ? idx : 1) * sizeof(stream_pair_geo_t));
    if (!s->pgeo) {
        gdft_3c_stream_free(s);
        return NULL;
    }
    int64_t tot_nij = 0;
    for (int64_t r = 0; r < idx; r++) {
        s->pairs[r].row_off = tot_nij;
        tot_nij += (int64_t)s->pairs[r].ni * (int64_t)s->pairs[r].nj;
        const int64_t si = s->pairs[r].i, sj = s->pairs[r].j;
        const double *ri = env + atm[bas[si * 8 + 0] * 6 + 1];
        const double *rj = env + atm[bas[sj * 8 + 0] * 6 + 1];
        const double ai = stream_sh_amin(bas, env, si), aj = stream_sh_amin(bas, env, sj);
        const double inv_z = 1.0 / (ai + aj);
        const double px = (ai * ri[0] + aj * rj[0]) * inv_z;
        const double py = (ai * ri[1] + aj * rj[1]) * inv_z;
        const double pz = (ai * ri[2] + aj * rj[2]) * inv_z;
        const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
        const double rab = sqrt(dx * dx + dy * dy + dz * dz);
        s->pgeo[r] = (stream_pair_geo_t) {
            px, py, pz, s->cfg.qqr_ext_fac * sqrt(inv_z) + 0.5 * rab,
            bas[si * 8 + 0], _MARIJ_NBINS, -1
        };
    }
    s->tot_nij = tot_nij;
    s->max_qk_stream = max_qk;
    return s;
}

static void marij_stream_proj(const gdft_df_stream *s, const double *dpack_full, int64_t cnt,
    double *proj, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t natm = s->natm, ncells = s->marij_ncells, naux = s->naux, tot_nij = s->tot_nij;
    const int64_t naxsh = s->naxsh, pnn = s->marij_p_nnodes, ann = s->marij_a_nnodes;
    const int laux = s->marij_laux, nacomp = s->marij_nacomp;
    const int64_t nb_p = ncells * _MARIJ_NBINS, nb_a = natm * _MARIJ_NBINS;
    const gdft_mark mk = gdft_arena_mark();
    double *q_all = gdft_take_zeros((size_t)(cnt * nb_p * _MARIJ_NCOMP) * sizeof(double));
    double *v_all = gdft_take_zeros((size_t)(cnt * nb_a * nacomp) * sizeof(double));
    double *p_moms = s->marij_n_tm2l > 0 ? gdft_take_zeros((size_t)(cnt * pnn * _MARIJ_NCOMP) * sizeof(double)) : NULL;
    double *a_locs = s->marij_n_tm2l > 0 ? gdft_take_zeros((size_t)(cnt * ann * _MARIJ_NCOMP) * sizeof(double)) : NULL;
    uint8_t *p_act = s->marij_n_tm2l > 0 ? gdft_take_zeros((size_t)pnn) : NULL;
    uint8_t *c_act = gdft_take_zeros((size_t)ncells);

    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < ncells; c++) {
            const int64_t p0 = s->marij_cp_bnds[c], p1 = s->marij_cp_bnds[c + 1];
            uint8_t nz = 0;
            for (int64_t idx = p0; idx < p1; idx++) {
                const int64_t r = s->marij_cp_idx[idx];
                const pair3c_t pr = s->pairs[r];
                const int64_t nij = (int64_t)pr.ni * (int64_t)pr.nj;
                const int64_t poff = pr.row_off, moff = s->pgeo[r].mp_off;
                const int64_t bkt = c * _MARIJ_NBINS + s->pgeo[r].bin;
                const double *restrict pm = s->marij_pmoms + moff * _MARIJ_NCOMP;
                for (int64_t m = 0; m < cnt; m++) {
                    const double *restrict dp = dpack_full + m * tot_nij + poff;
                    double *restrict qb = q_all + (m * nb_p + bkt) * _MARIJ_NCOMP;
                    for (int64_t t = 0; t < nij; t++) {
                        const double dv = dp[t];
                        if (dv == 0.0)
                            continue;
                        nz = 1;
                        const double *restrict pmt = pm + t * _MARIJ_NCOMP;
#pragma omp simd
                        for (int k = 0; k < _MARIJ_NCOMP; k++)
                            qb[k] += dv * pmt[k];
                    }
                }
            }
            c_act[c] = nz;
        }
    }

    if (s->marij_n_tm2l > 0) {
        double ore[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], oim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
        double q_cell[_MARIJ_NCOMP];
        for (int64_t u = pnn - 1; u >= 0; u--) {
            const marij_node_t nd = s->marij_p_nodes[u];
            if (nd.nchild == 0) {
                for (int32_t i = nd.leaf0; i < nd.leaf1; i++) {
                    const int64_t c = s->marij_p_ord[i];
                    if (!c_act[c] || !s->marij_p_bmask[c])
                        continue;
                    p_act[u] = 1;
                    const double *rc = s->marij_cxyz + 3 * c;
                    marij_eval_reg(_MARIJ_LP, rc[0] - nd.cx, rc[1] - nd.cy, rc[2] - nd.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(q_cell, 0, sizeof(q_cell));
                        for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                            if (!((s->marij_p_bmask[c] >> bp) & 1u))
                                continue;
                            const double *restrict qb = q_all + (m * nb_p + c * _MARIJ_NBINS + bp) * _MARIJ_NCOMP;
                            for (int k = 0; k < _MARIJ_NCOMP; k++)
                                q_cell[k] += qb[k];
                        }
                        marij_m2m_add(q_cell, _MARIJ_LP, _MARIJ_LP, ore, oim, p_moms + (m * pnn + u) * _MARIJ_NCOMP);
                    }
                }
            } else {
                for (int ch_i = 0; ch_i < nd.nchild; ch_i++) {
                    const int32_t ch = nd.child[ch_i];
                    if (!p_act[ch])
                        continue;
                    p_act[u] = 1;
                    const marij_node_t cn = s->marij_p_nodes[ch];
                    marij_eval_reg(_MARIJ_LP, cn.cx - nd.cx, cn.cy - nd.cy, cn.cz - nd.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++)
                        marij_m2m_add(p_moms + (m * pnn + ch) * _MARIJ_NCOMP, _MARIJ_LP, _MARIJ_LP,
                            ore, oim, p_moms + (m * pnn + u) * _MARIJ_NCOMP);
                }
            }
        }
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double v_tmp[_MARIJ_NCOMP];
#pragma omp for schedule(dynamic, 1)
            for (int64_t ua = 0; ua < ann; ua++) {
                const int64_t i0 = s->marij_tm2l_a_bnds[ua], i1 = s->marij_tm2l_a_bnds[ua + 1];
                if (i0 >= i1)
                    continue;
                const marij_node_t an = s->marij_a_nodes[ua];
                for (int64_t idx = i0; idx < i1; idx++) {
                    const int32_t up = s->marij_tm2l_pa[idx];
                    if (!p_act[up])
                        continue;
                    const marij_node_t pn = s->marij_p_nodes[up];
                    marij_eval_irr(_MARIJ_LP + _MARIJ_LLOC, an.cx - pn.cx, an.cy - pn.cy, an.cz - pn.cz, mre, mim);
                    for (int64_t m = 0; m < cnt; m++) {
                        marij_m2l_proj_one(p_moms + (m * pnn + up) * _MARIJ_NCOMP, mre, mim, _MARIJ_LLOC, v_tmp);
                        double *restrict dst = a_locs + (m * ann + ua) * _MARIJ_NCOMP;
#pragma omp simd
                        for (int k = 0; k < _MARIJ_NCOMP; k++)
                            dst[k] += v_tmp[k];
                    }
                }
            }
        }
        double v_at[_MARIJ_MAX_ACOMP];
        for (int64_t ua = 0; ua < ann; ua++) {
            const marij_node_t an = s->marij_a_nodes[ua];
            if (an.nchild > 0) {
                for (int ch_i = 0; ch_i < an.nchild; ch_i++) {
                    const int32_t ch = an.child[ch_i];
                    const marij_node_t cn = s->marij_a_nodes[ch];
                    marij_eval_reg(_MARIJ_LLOC, cn.cx - an.cx, cn.cy - an.cy, cn.cz - an.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++)
                        marij_l2l_add(a_locs + (m * ann + ua) * _MARIJ_NCOMP, _MARIJ_LLOC, _MARIJ_LLOC,
                            ore, oim, a_locs + (m * ann + ch) * _MARIJ_NCOMP);
                }
            } else {
                for (int32_t i = an.leaf0; i < an.leaf1; i++) {
                    const int64_t b = s->marij_a_ord[i];
                    if (!s->marij_a_bmask[b])
                        continue;
                    const double *rb = s->env + s->atm[b * 6 + 1];
                    marij_eval_reg(_MARIJ_LLOC, rb[0] - an.cx, rb[1] - an.cy, rb[2] - an.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(v_at, 0, (size_t)nacomp * sizeof(double));
                        marij_l2l_add(a_locs + (m * ann + ua) * _MARIJ_NCOMP, _MARIJ_LLOC, laux, ore, oim, v_at);
                        for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                            if (!((s->marij_a_bmask[b] >> ba) & 1u))
                                continue;
                            double *restrict vb = v_all + (m * nb_a + b * _MARIJ_NBINS + ba) * nacomp;
                            for (int u = 0; u < nacomp; u++)
                                vb[u] += v_at[u];
                        }
                    }
                }
            }
        }
    }

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < natm; b++) {
            const int64_t i0 = s->marij_lm2l_a_bnds[b], i1 = s->marij_lm2l_a_bnds[b + 1];
            if (i0 >= i1)
                continue;
            const double *rb = s->env + s->atm[b * 6 + 1];
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double q_sum[_MARIJ_NCOMP];
            double v_tmp[_MARIJ_MAX_ACOMP];
            for (int64_t idx = i0; idx < i1; idx++) {
                const marij_lpair_t lp = s->marij_lm2l_by_a[idx];
                const int64_t c = lp.cell;
                if (!c_act[c])
                    continue;
                const uint64_t mask = lp.mask;
                const double *rc = s->marij_cxyz + 3 * c;
                marij_eval_irr(_MARIJ_LP + laux, rb[0] - rc[0], rb[1] - rc[1], rb[2] - rc[2], mre, mim);
                uint8_t done = 0;
                for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                    if (done & (uint8_t)(1u << bp))
                        continue;
                    const uint64_t ba_mask = (mask >> (bp * _MARIJ_NBINS)) & 0xFFULL;
                    if (!ba_mask)
                        continue;
                    uint8_t grp = (uint8_t)(1u << bp);
                    for (int bp2 = bp + 1; bp2 < _MARIJ_NBINS; bp2++) {
                        if (!(done & (uint8_t)(1u << bp2))
                            && (((mask >> (bp2 * _MARIJ_NBINS)) & 0xFFULL) == ba_mask))
                            grp |= (uint8_t)(1u << bp2);
                    }
                    done |= grp;
                    for (int64_t m = 0; m < cnt; m++) {
                        const double *restrict q_src = q_all + (m * nb_p + c * _MARIJ_NBINS + bp) * _MARIJ_NCOMP;
                        if (grp == (uint8_t)(1u << bp)) {
                            marij_m2l_proj_one(q_src, mre, mim, laux, v_tmp);
                        } else {
                            memcpy(q_sum, q_src, (size_t)_MARIJ_NCOMP * sizeof(double));
                            for (int bp2 = bp + 1; bp2 < _MARIJ_NBINS; bp2++) {
                                if (!(grp & (uint8_t)(1u << bp2)))
                                    continue;
                                const double *restrict q2 = q_all + (m * nb_p + c * _MARIJ_NBINS + bp2) * _MARIJ_NCOMP;
#pragma omp simd
                                for (int k = 0; k < _MARIJ_NCOMP; k++)
                                    q_sum[k] += q2[k];
                            }
                            marij_m2l_proj_one(q_sum, mre, mim, laux, v_tmp);
                        }
                        for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                            if (!((ba_mask >> ba) & 1ULL))
                                continue;
                            double *restrict vb = v_all + (m * nb_a + b * _MARIJ_NBINS + ba) * nacomp;
                            for (int u = 0; u < nacomp; u++)
                                vb[u] += v_tmp[u];
                        }
                    }
                }
            }
        }
#pragma omp for schedule(dynamic, 4)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const stream_aux_t ax = s->aux[ak];
            if (ax.mp_off < 0)
                continue;
            const int64_t bkt_b = (int64_t)ax.atm * _MARIJ_NBINS + ax.bin;
            const double *restrict am = s->marij_amoms + ax.mp_off * nacomp;
            for (int64_t m = 0; m < cnt; m++) {
                const double *restrict vb = v_all + (m * nb_a + bkt_b) * nacomp;
                double *restrict outk = proj + m * naux + ax.k0;
                for (int64_t c = 0; c < ax.nk; c++) {
                    const double *restrict amc = am + c * nacomp;
                    double sum = 0.0;
                    for (int u = 0; u < nacomp; u++)
                        sum += amc[u] * vb[u];
                    outk[c] += sum;
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void marij_stream_acc(const gdft_df_stream *s, const double *proj, int64_t cnt,
    double *w_all, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t natm = s->natm, ncells = s->marij_ncells, naux = s->naux, naxsh = s->naxsh;
    const int64_t pnn = s->marij_p_nnodes, ann = s->marij_a_nnodes;
    const int laux = s->marij_laux, nacomp = s->marij_nacomp;
    const int64_t nb_p = ncells * _MARIJ_NBINS, nb_a = natm * _MARIJ_NBINS;
    const gdft_mark mk = gdft_arena_mark();
    double *c_all = gdft_take_zeros((size_t)(cnt * nb_a * nacomp) * sizeof(double));
    uint8_t *b_act = gdft_take_zeros((size_t)natm);
    memset(w_all, 0, (size_t)(cnt * nb_p * _MARIJ_NCOMP) * sizeof(double));

    for (int64_t ak = 0; ak < naxsh; ak++) {
        const stream_aux_t ax = s->aux[ak];
        if (ax.mp_off < 0)
            continue;
        const int64_t bkt_b = (int64_t)ax.atm * _MARIJ_NBINS + ax.bin;
        const double *restrict am = s->marij_amoms + ax.mp_off * nacomp;
        for (int64_t m = 0; m < cnt; m++) {
            const double *restrict pm = proj + m * naux + ax.k0;
            double *restrict cb = c_all + (m * nb_a + bkt_b) * nacomp;
            for (int64_t c = 0; c < ax.nk; c++) {
                const double pv = pm[c];
                if (pv == 0.0)
                    continue;
                b_act[ax.atm] = 1;
                const double *restrict amc = am + c * nacomp;
                for (int u = 0; u < nacomp; u++)
                    cb[u] += pv * amc[u];
            }
        }
    }

    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;

    if (s->marij_n_tm2l > 0) {
        double *a_moms = gdft_take_zeros((size_t)(cnt * ann * _MARIJ_NCOMP) * sizeof(double));
        double *p_locs = gdft_take_zeros((size_t)(cnt * pnn * _MARIJ_NCOMP) * sizeof(double));
        uint8_t *a_act = gdft_take_zeros((size_t)ann);
        double ore[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)], oim[(_MARIJ_LP + 1) * (_MARIJ_LP + 1)];
        double c_at[_MARIJ_MAX_ACOMP];
        for (int64_t ua = ann - 1; ua >= 0; ua--) {
            const marij_node_t an = s->marij_a_nodes[ua];
            if (an.nchild == 0) {
                for (int32_t i = an.leaf0; i < an.leaf1; i++) {
                    const int64_t b = s->marij_a_ord[i];
                    if (!b_act[b] || !s->marij_a_bmask[b])
                        continue;
                    a_act[ua] = 1;
                    const double *rb = s->env + s->atm[b * 6 + 1];
                    marij_eval_reg(_MARIJ_LLOC, rb[0] - an.cx, rb[1] - an.cy, rb[2] - an.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(c_at, 0, (size_t)nacomp * sizeof(double));
                        for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                            if (!((s->marij_a_bmask[b] >> ba) & 1u))
                                continue;
                            const double *restrict cb = c_all + (m * nb_a + b * _MARIJ_NBINS + ba) * nacomp;
                            for (int u = 0; u < nacomp; u++)
                                c_at[u] += cb[u];
                        }
                        marij_l2l_adj_add(c_at, laux, _MARIJ_LLOC, ore, oim, a_moms + (m * ann + ua) * _MARIJ_NCOMP);
                    }
                }
            } else {
                for (int ch_i = 0; ch_i < an.nchild; ch_i++) {
                    const int32_t ch = an.child[ch_i];
                    if (!a_act[ch])
                        continue;
                    a_act[ua] = 1;
                    const marij_node_t cn = s->marij_a_nodes[ch];
                    marij_eval_reg(_MARIJ_LLOC, cn.cx - an.cx, cn.cy - an.cy, cn.cz - an.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++)
                        marij_l2l_adj_add(a_moms + (m * ann + ch) * _MARIJ_NCOMP, _MARIJ_LLOC, _MARIJ_LLOC,
                            ore, oim, a_moms + (m * ann + ua) * _MARIJ_NCOMP);
                }
            }
        }
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
#pragma omp for schedule(dynamic, 1)
            for (int64_t up = 0; up < pnn; up++) {
                const int64_t i0 = s->marij_tm2l_p_bnds[up], i1 = s->marij_tm2l_p_bnds[up + 1];
                if (i0 >= i1)
                    continue;
                const marij_node_t pn = s->marij_p_nodes[up];
                for (int64_t idx = i0; idx < i1; idx++) {
                    const int32_t ua = s->marij_tm2l_ap[idx];
                    if (!a_act[ua])
                        continue;
                    const marij_node_t an = s->marij_a_nodes[ua];
                    marij_eval_irr(_MARIJ_LP + _MARIJ_LLOC, an.cx - pn.cx, an.cy - pn.cy, an.cz - pn.cz, mre, mim);
                    for (int64_t m = 0; m < cnt; m++)
                        marij_m2l_acc_one(a_moms + (m * ann + ua) * _MARIJ_NCOMP, mre, mim, _MARIJ_LLOC,
                            p_locs + (m * pnn + up) * _MARIJ_NCOMP);
                }
            }
        }
        double w_cell[_MARIJ_NCOMP];
        for (int64_t up = 0; up < pnn; up++) {
            const marij_node_t pn = s->marij_p_nodes[up];
            if (pn.nchild > 0) {
                for (int ch_i = 0; ch_i < pn.nchild; ch_i++) {
                    const int32_t ch = pn.child[ch_i];
                    const marij_node_t cn = s->marij_p_nodes[ch];
                    marij_eval_reg(_MARIJ_LP, cn.cx - pn.cx, cn.cy - pn.cy, cn.cz - pn.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++)
                        marij_m2m_adj_add(p_locs + (m * pnn + up) * _MARIJ_NCOMP, _MARIJ_LP, _MARIJ_LP,
                            ore, oim, p_locs + (m * pnn + ch) * _MARIJ_NCOMP);
                }
            } else {
                for (int32_t i = pn.leaf0; i < pn.leaf1; i++) {
                    const int64_t c = s->marij_p_ord[i];
                    if (!s->marij_p_bmask[c])
                        continue;
                    const double *rc = s->marij_cxyz + 3 * c;
                    marij_eval_reg(_MARIJ_LP, rc[0] - pn.cx, rc[1] - pn.cy, rc[2] - pn.cz, ore, oim);
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(w_cell, 0, sizeof(w_cell));
                        marij_m2m_adj_add(p_locs + (m * pnn + up) * _MARIJ_NCOMP, _MARIJ_LP, _MARIJ_LP, ore, oim, w_cell);
                        for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                            if (!((s->marij_p_bmask[c] >> bp) & 1u))
                                continue;
                            double *restrict wc = w_all + (m * nb_p + c * _MARIJ_NBINS + bp) * _MARIJ_NCOMP;
#pragma omp simd
                            for (int k = 0; k < _MARIJ_NCOMP; k++)
                                wc[k] += w_cell[k];
                        }
                    }
                }
            }
        }
    }

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < ncells; c++) {
            const int64_t i0 = s->marij_lm2l_p_bnds[c], i1 = s->marij_lm2l_p_bnds[c + 1];
            if (i0 >= i1)
                continue;
            const double *rc = s->marij_cxyz + 3 * c;
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double c_sum[_MARIJ_MAX_ACOMP];
            double w_tmp[_MARIJ_NCOMP];
            for (int64_t idx = i0; idx < i1; idx++) {
                const marij_lpair_t lp = s->marij_lm2l_by_p[idx];
                const int64_t b = lp.atm;
                if (!b_act[b])
                    continue;
                const uint64_t mask = lp.mask;
                const double *rb = s->env + s->atm[b * 6 + 1];
                marij_eval_irr(_MARIJ_LP + laux, rb[0] - rc[0], rb[1] - rc[1], rb[2] - rc[2], mre, mim);
                uint8_t done = 0;
                for (int bp = 0; bp < _MARIJ_NBINS; bp++) {
                    if (done & (uint8_t)(1u << bp))
                        continue;
                    const uint64_t ba_mask = (mask >> (bp * _MARIJ_NBINS)) & 0xFFULL;
                    if (!ba_mask)
                        continue;
                    uint8_t grp = (uint8_t)(1u << bp);
                    for (int bp2 = bp + 1; bp2 < _MARIJ_NBINS; bp2++) {
                        if (!(done & (uint8_t)(1u << bp2))
                            && (((mask >> (bp2 * _MARIJ_NBINS)) & 0xFFULL) == ba_mask))
                            grp |= (uint8_t)(1u << bp2);
                    }
                    done |= grp;
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(c_sum, 0, (size_t)nacomp * sizeof(double));
                        for (int ba = 0; ba < _MARIJ_NBINS; ba++) {
                            if (!((ba_mask >> ba) & 1ULL))
                                continue;
                            const double *restrict cb = c_all + (m * nb_a + b * _MARIJ_NBINS + ba) * nacomp;
                            for (int u = 0; u < nacomp; u++)
                                c_sum[u] += cb[u];
                        }
                        if (grp == (uint8_t)(1u << bp)) {
                            double *restrict wc = w_all + (m * nb_p + c * _MARIJ_NBINS + bp) * _MARIJ_NCOMP;
                            marij_m2l_acc_one(c_sum, mre, mim, laux, wc);
                        } else {
                            memset(w_tmp, 0, sizeof(w_tmp));
                            marij_m2l_acc_one(c_sum, mre, mim, laux, w_tmp);
                            for (int bp2 = bp; bp2 < _MARIJ_NBINS; bp2++) {
                                if (!(grp & (uint8_t)(1u << bp2)))
                                    continue;
                                double *restrict wc = w_all + (m * nb_p + c * _MARIJ_NBINS + bp2) * _MARIJ_NCOMP;
#pragma omp simd
                                for (int k = 0; k < _MARIJ_NCOMP; k++)
                                    wc[k] += w_tmp[k];
                            }
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void stream_md_prep_dh(const gdft_df_stream *s, const stream_proj_pair_t *pord, int64_t np,
    const double *dpack_full, int64_t tot_nij, int64_t cnt, int64_t *dh_off, double *dh_pack, int64_t nth) {
    (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int64_t r = 0; r < np; r++) {
        double de[74];
        const int32_t ri = pord[r].r_idx;
        const uint8_t pt = s->os_p_type[ri];
        if (pt > 15)
            continue;
        const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], swapped = (la < lb);
        const int lhi = swapped ? lb : la, le = la + lb;
        const int nh = _MD_OFF[le + 1];
        const int p_off = swapped ? 8 : 5;
        const int32_t p0 = s->os_p_bnds[ri], p1 = s->os_p_bnds[ri + 1];
        double ab[3] = { 0.0, 0.0, 0.0 };
        if (p0 < p1) {
            const double *pp0 = s->os_pp + (int64_t)p0 * 12;
            const double sgn = swapped ? -1.0 : 1.0;
            ab[0] = sgn * (pp0[8] - pp0[5]);
            ab[1] = sgn * (pp0[9] - pp0[6]);
            ab[2] = sgn * (pp0[10] - pp0[7]);
        }
        const int64_t base = dh_off[r];
        const int64_t npr = (int64_t)(p1 - p0);
        for (int64_t m = 0; m < cnt; m++) {
            stream_os_d2e(dpack_full + m * tot_nij + pord[r].d_off, la, lb, swapped, s->os_is_sph, ab, de);
            for (int32_t p = p0; p < p1; p++) {
                const double *pp = s->os_pp + (int64_t)p * 12;
                double *dst = dh_pack + base + (m * npr + (p - p0)) * nh;
                md_de2dh(lhi, le, pp[p_off], pp[p_off + 1], pp[p_off + 2], 0.5 * pp[1], pp[11], de, dst);
            }
        }
    }
}

static inline void md_proj_sp_w(const gdft_df_stream *s, int le, int has_s, int has_p,
    double pcx, double pcy, double pcz, const double *restrict dh,
    double ws[8], double wpx[8], double wpy[8], double wpz[8]) {
    if (le == 0) {
        const double d0 = dh[0];
        ws[0] = d0;
        wpx[0] = 0.0; wpx[1] = pcx * d0;
        wpy[0] = 0.0; wpy[1] = pcy * d0;
        wpz[0] = 0.0; wpz[1] = pcz * d0;
        return;
    }
    if (le == 1) {
        const double d0 = dh[0], dx = dh[1], dy = dh[2], dz = dh[3];
        const double dot1 = pcx * dx + pcy * dy + pcz * dz;
        ws[0] = d0; ws[1] = dot1;
        wpx[0] = 0.0; wpx[1] = pcx * d0 + dx; wpx[2] = pcx * dot1;
        wpy[0] = 0.0; wpy[1] = pcy * d0 + dy; wpy[2] = pcy * dot1;
        wpz[0] = 0.0; wpz[1] = pcz * d0 + dz; wpz[2] = pcz * dot1;
        return;
    }
    if (le == 2) {
        const double d0 = dh[0], dx = dh[1], dy = dh[2], dz = dh[3];
        const double dxx = dh[4], dxy = dh[5], dxz = dh[6], dyy = dh[7], dyz = dh[8], dzz = dh[9];
        const double dot1 = pcx * dx + pcy * dy + pcz * dz;
        const double tr2 = dxx + dyy + dzz;
        const double s1 = dot1 + tr2;
        const double dot2 = pcx * (pcx * dxx + pcy * dxy + pcz * dxz)
            + pcy * (pcy * dyy + pcz * dyz) + pcz * pcz * dzz;
        ws[0] = d0; ws[1] = s1; ws[2] = dot2;
        wpx[0] = 0.0; wpx[1] = pcx * d0 + dx; wpx[2] = pcx * s1 + 2.0 * pcx * dxx + pcy * dxy + pcz * dxz; wpx[3] = pcx * dot2;
        wpy[0] = 0.0; wpy[1] = pcy * d0 + dy; wpy[2] = pcy * s1 + pcx * dxy + 2.0 * pcy * dyy + pcz * dyz; wpy[3] = pcy * dot2;
        wpz[0] = 0.0; wpz[1] = pcz * d0 + dz; wpz[2] = pcz * s1 + pcx * dxz + pcy * dyz + 2.0 * pcz * dzz; wpz[3] = pcz * dot2;
        return;
    }
    const int nh = _MD_OFF[le + 1], l_sp = has_p ? (le + 1) : le;
    const uint16_t *restrict md_add = s->md_add;
    const uint16_t *restrict p1 = s->md_p1;
    const uint16_t *restrict p2 = s->md_p2;
    const double *restrict c2 = s->md_c2;
    const os_v4_t vpcx = os_v4_set1(pcx), vpcy = os_v4_set1(pcy), vpcz = os_v4_set1(pcz);
    os_v4_t wa[120], wb[120];
    memset(wa, 0, (size_t)_MD_OFF[l_sp + 1] * sizeof(os_v4_t));
    if (has_p) {
        for (int e = 0; e < nh; e++) {
            const double d = dh[e];
            const uint16_t *restrict row = md_add + e * 84;
            if (has_s)
                wa[e] = os_v4_add(wa[e], os_v4_set4(d, 0.0, 0.0, 0.0));
            wa[row[1]] = os_v4_add(wa[row[1]], os_v4_set4(0.0, d, 0.0, 0.0));
            wa[row[2]] = os_v4_add(wa[row[2]], os_v4_set4(0.0, 0.0, d, 0.0));
            wa[row[3]] = os_v4_add(wa[row[3]], os_v4_set4(0.0, 0.0, 0.0, d));
        }
    } else {
        for (int e = 0; e < nh; e++)
            wa[e] = os_v4_set4(dh[e], 0.0, 0.0, 0.0);
    }
    os_v4_t *cur = wa, *nxt = wb;
    for (int m = 0; m < l_sp; m++) {
        ws[m] = os_v4_lane0(cur[0]); wpx[m] = os_v4_lane1(cur[0]);
        wpy[m] = os_v4_lane2(cur[0]); wpz[m] = os_v4_lane3(cur[0]);
        const int lcur = l_sp - m;
        memset(nxt, 0, (size_t)_MD_OFF[lcur] * sizeof(os_v4_t));
        for (int l = 1; l <= lcur; l++) {
            const int o = _MD_OFF[l];
            const int nx2 = (l - 1) * l / 2, nx = l * (l + 1) / 2, nxy = nx + l;
            for (int idx = o; idx < o + nx2; idx++) {
                const os_v4_t w = cur[idx];
                nxt[p1[idx]] = os_v4_fma(nxt[p1[idx]], vpcx, w);
                nxt[p2[idx]] = os_v4_fma(nxt[p2[idx]], os_v4_set1(c2[idx]), w);
            }
            for (int idx = o + nx2; idx < o + nx; idx++)
                nxt[p1[idx]] = os_v4_fma(nxt[p1[idx]], vpcx, cur[idx]);
            for (int idx = o + nx; idx < o + nxy - 1; idx++) {
                const os_v4_t w = cur[idx];
                nxt[p1[idx]] = os_v4_fma(nxt[p1[idx]], vpcy, w);
                nxt[p2[idx]] = os_v4_fma(nxt[p2[idx]], os_v4_set1(c2[idx]), w);
            }
            nxt[p1[o + nxy - 1]] = os_v4_fma(nxt[p1[o + nxy - 1]], vpcy, cur[o + nxy - 1]);
            const int idx = o + nxy;
            const os_v4_t w = cur[idx];
            nxt[p1[idx]] = os_v4_fma(nxt[p1[idx]], vpcz, w);
            if (l >= 2)
                nxt[p2[idx]] = os_v4_fma(nxt[p2[idx]], os_v4_set1(c2[idx]), w);
        }
        os_v4_t *tmp = cur; cur = nxt; nxt = tmp;
    }
    ws[l_sp] = os_v4_lane0(cur[0]); wpx[l_sp] = os_v4_lane1(cur[0]);
    wpy[l_sp] = os_v4_lane2(cur[0]); wpz[l_sp] = os_v4_lane3(cur[0]);
}

static inline void md_proj_sp_prim(const gdft_df_stream *s, int le,
    double z, double pcx, double pcy, double pcz, double r2, const double *restrict dh,
    const double *restrict s0_al, const double *restrict s0_fc, const double *restrict s0_fas, const int32_t *restrict s0_loc, int ns0, int kas0,
    const double *restrict s1_al, const double *restrict s1_fc, const double *restrict s1_fas, const int32_t *restrict s1_loc, int ns1, int kas1,
    const double *restrict b_as, double *restrict acc0, double *restrict acc1) {
    const double *restrict btbl = s->boys_tbl;
    double ws[8], wpx[8], wpy[8], wpz[8];
    md_proj_sp_w(s, le, ns0 > 0, ns1 > 0, pcx, pcy, pcz, dh, ws, wpx, wpy, wpz);
    if (kas0 > 0) {
        double phi = ws[0] * b_as[0];
        for (int m = 1; m <= le; m++) phi += ws[m] * b_as[m];
        for (int k = 0; k < kas0; k++) acc0[s0_loc[k]] += s0_fas[k] * phi;
    }
    if (kas1 > 0) {
        double px = wpx[1] * b_as[1], py = wpy[1] * b_as[1], pz = wpz[1] * b_as[1];
        for (int m = 2; m <= le + 1; m++) {
            const double bm = b_as[m];
            px += wpx[m] * bm; py += wpy[m] * bm; pz += wpz[m] * bm;
        }
        for (int k = 0; k < kas1; k++) {
            const double w = s1_fas[k];
            const int l = s1_loc[k] * 3;
            acc1[l + 0] += w * px; acc1[l + 1] += w * py; acc1[l + 2] += w * pz;
        }
    }
    int k0 = kas0, k1 = kas1;
    os_v4_t bbuf[8];
    for (; k0 + 4 <= ns0; k0 += 4) {
        md_boys_eval_w4(btbl, le, z, r2, os_v4_load(s0_al + k0), os_v4_load(s0_fc + k0), bbuf);
        os_v4_t acc = os_v4_mul(bbuf[0], os_v4_set1(ws[0]));
        for (int m = 1; m <= le; m++)
            acc = os_v4_fma(acc, bbuf[m], os_v4_set1(ws[m]));
        acc0[s0_loc[k0 + 0]] += os_v4_lane0(acc);
        acc0[s0_loc[k0 + 1]] += os_v4_lane1(acc);
        acc0[s0_loc[k0 + 2]] += os_v4_lane2(acc);
        acc0[s0_loc[k0 + 3]] += os_v4_lane3(acc);
    }
    for (; k1 + 4 <= ns1; k1 += 4) {
        md_boys_eval_w4(btbl, le + 1, z, r2, os_v4_load(s1_al + k1), os_v4_load(s1_fc + k1), bbuf);
        os_v4_t ax = os_v4_mul(bbuf[1], os_v4_set1(wpx[1]));
        os_v4_t ay = os_v4_mul(bbuf[1], os_v4_set1(wpy[1]));
        os_v4_t az = os_v4_mul(bbuf[1], os_v4_set1(wpz[1]));
        for (int m = 2; m <= le + 1; m++) {
            ax = os_v4_fma(ax, bbuf[m], os_v4_set1(wpx[m]));
            ay = os_v4_fma(ay, bbuf[m], os_v4_set1(wpy[m]));
            az = os_v4_fma(az, bbuf[m], os_v4_set1(wpz[m]));
        }
        acc1[s1_loc[k1 + 0] * 3 + 0] += os_v4_lane0(ax); acc1[s1_loc[k1 + 0] * 3 + 1] += os_v4_lane0(ay); acc1[s1_loc[k1 + 0] * 3 + 2] += os_v4_lane0(az);
        acc1[s1_loc[k1 + 1] * 3 + 0] += os_v4_lane1(ax); acc1[s1_loc[k1 + 1] * 3 + 1] += os_v4_lane1(ay); acc1[s1_loc[k1 + 1] * 3 + 2] += os_v4_lane1(az);
        acc1[s1_loc[k1 + 2] * 3 + 0] += os_v4_lane2(ax); acc1[s1_loc[k1 + 2] * 3 + 1] += os_v4_lane2(ay); acc1[s1_loc[k1 + 2] * 3 + 2] += os_v4_lane2(az);
        acc1[s1_loc[k1 + 3] * 3 + 0] += os_v4_lane3(ax); acc1[s1_loc[k1 + 3] * 3 + 1] += os_v4_lane3(ay); acc1[s1_loc[k1 + 3] * 3 + 2] += os_v4_lane3(az);
    }
    const int rem0 = ns0 - k0, rem1 = ns1 - k1;
    if (rem0 > 0 && rem1 > 0 && rem0 + rem1 <= 4) {
        double al4[4] = { s0_al[k0], s0_al[k0], s1_al[k1], s1_al[k1] };
        double fc4[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < rem0; i++) { al4[i] = s0_al[k0 + i]; fc4[i] = s0_fc[k0 + i]; }
        for (int i = 0; i < rem1; i++) { al4[rem0 + i] = s1_al[k1 + i]; fc4[rem0 + i] = s1_fc[k1 + i]; }
        md_boys_eval_w4(btbl, le + 1, z, r2, os_v4_load(al4), os_v4_load(fc4), bbuf);
        os_v4_t as = os_v4_mul(bbuf[0], os_v4_set1(ws[0]));
        for (int m = 1; m <= le; m++) as = os_v4_fma(as, bbuf[m], os_v4_set1(ws[m]));
        os_v4_t ax = os_v4_mul(bbuf[1], os_v4_set1(wpx[1]));
        os_v4_t ay = os_v4_mul(bbuf[1], os_v4_set1(wpy[1]));
        os_v4_t az = os_v4_mul(bbuf[1], os_v4_set1(wpz[1]));
        for (int m = 2; m <= le + 1; m++) {
            ax = os_v4_fma(ax, bbuf[m], os_v4_set1(wpx[m]));
            ay = os_v4_fma(ay, bbuf[m], os_v4_set1(wpy[m]));
            az = os_v4_fma(az, bbuf[m], os_v4_set1(wpz[m]));
        }
        const double sv[4] = { os_v4_lane0(as), os_v4_lane1(as), os_v4_lane2(as), os_v4_lane3(as) };
        const double xv[4] = { os_v4_lane0(ax), os_v4_lane1(ax), os_v4_lane2(ax), os_v4_lane3(ax) };
        const double yv[4] = { os_v4_lane0(ay), os_v4_lane1(ay), os_v4_lane2(ay), os_v4_lane3(ay) };
        const double zv[4] = { os_v4_lane0(az), os_v4_lane1(az), os_v4_lane2(az), os_v4_lane3(az) };
        for (int i = 0; i < rem0; i++) acc0[s0_loc[k0 + i]] += sv[i];
        for (int i = 0; i < rem1; i++) {
            const int l = s1_loc[k1 + i] * 3;
            acc1[l + 0] += xv[rem0 + i]; acc1[l + 1] += yv[rem0 + i]; acc1[l + 2] += zv[rem0 + i];
        }
        return;
    }
    if (k0 < ns0) {
        os_v2_t b2[8];
        for (; k0 < ns0; k0 += 2) {
            const int nb = (ns0 - k0 >= 2) ? 2 : 1;
            md_boys_eval_w2(btbl, le, z, r2,
                os_v2_set2(s0_al[k0], nb == 2 ? s0_al[k0 + 1] : s0_al[k0]),
                os_v2_set2(s0_fc[k0], nb == 2 ? s0_fc[k0 + 1] : 0.0), b2);
            os_v2_t acc = os_v2_mul(b2[0], os_v2_set1(ws[0]));
            for (int m = 1; m <= le; m++) acc = os_v2_fma(acc, b2[m], os_v2_set1(ws[m]));
            acc0[s0_loc[k0]] += os_v2_lane0(acc);
            if (nb == 2) acc0[s0_loc[k0 + 1]] += os_v2_lane1(acc);
        }
    }
    if (k1 < ns1) {
        os_v2_t b2[8];
        for (; k1 < ns1; k1 += 2) {
            const int nb = (ns1 - k1 >= 2) ? 2 : 1;
            md_boys_eval_w2(btbl, le + 1, z, r2,
                os_v2_set2(s1_al[k1], nb == 2 ? s1_al[k1 + 1] : s1_al[k1]),
                os_v2_set2(s1_fc[k1], nb == 2 ? s1_fc[k1 + 1] : 0.0), b2);
            os_v2_t ax = os_v2_mul(b2[1], os_v2_set1(wpx[1]));
            os_v2_t ay = os_v2_mul(b2[1], os_v2_set1(wpy[1]));
            os_v2_t az = os_v2_mul(b2[1], os_v2_set1(wpz[1]));
            for (int m = 2; m <= le + 1; m++) {
                ax = os_v2_fma(ax, b2[m], os_v2_set1(wpx[m]));
                ay = os_v2_fma(ay, b2[m], os_v2_set1(wpy[m]));
                az = os_v2_fma(az, b2[m], os_v2_set1(wpz[m]));
            }
            acc1[s1_loc[k1] * 3 + 0] += os_v2_lane0(ax); acc1[s1_loc[k1] * 3 + 1] += os_v2_lane0(ay); acc1[s1_loc[k1] * 3 + 2] += os_v2_lane0(az);
            if (nb == 2) {
                acc1[s1_loc[k1 + 1] * 3 + 0] += os_v2_lane1(ax); acc1[s1_loc[k1 + 1] * 3 + 1] += os_v2_lane1(ay); acc1[s1_loc[k1 + 1] * 3 + 2] += os_v2_lane1(az);
            }
        }
    }
}

static inline void md_proj_d_w(int le, double x, double y, double z, const double *restrict dh, double wd[6][5]) {
    const double x2 = x * x, y2 = y * y, z2 = z * z, xy = x * y, xz = x * z, yz = y * z;
    const double d0 = dh[0];
    if (le == 0) {
        wd[0][1] = d0;  wd[0][2] = x2 * d0;
        wd[1][1] = 0.0; wd[1][2] = xy * d0;
        wd[2][1] = 0.0; wd[2][2] = xz * d0;
        wd[3][1] = d0;  wd[3][2] = y2 * d0;
        wd[4][1] = 0.0; wd[4][2] = yz * d0;
        wd[5][1] = d0;  wd[5][2] = z2 * d0;
        return;
    }
    const double dx = dh[1], dy = dh[2], dz = dh[3];
    const double dot1 = x * dx + y * dy + z * dz;
    if (le == 1) {
        wd[0][1] = d0;  wd[0][2] = x2 * d0 + 2.0 * x * dx + dot1; wd[0][3] = x2 * dot1;
        wd[1][1] = 0.0; wd[1][2] = xy * d0 + y * dx + x * dy;     wd[1][3] = xy * dot1;
        wd[2][1] = 0.0; wd[2][2] = xz * d0 + z * dx + x * dz;     wd[2][3] = xz * dot1;
        wd[3][1] = d0;  wd[3][2] = y2 * d0 + 2.0 * y * dy + dot1; wd[3][3] = y2 * dot1;
        wd[4][1] = 0.0; wd[4][2] = yz * d0 + z * dy + y * dz;     wd[4][3] = yz * dot1;
        wd[5][1] = d0;  wd[5][2] = z2 * d0 + 2.0 * z * dz + dot1; wd[5][3] = z2 * dot1;
        return;
    }
    const double dxx = dh[4], dxy = dh[5], dxz = dh[6], dyy = dh[7], dyz = dh[8], dzz = dh[9];
    const double tr2 = dxx + dyy + dzz, s1 = dot1 + tr2;
    const double dot2 = x2 * dxx + xy * dxy + xz * dxz + y2 * dyy + yz * dyz + z2 * dzz;
    wd[0][1] = d0;  wd[0][2] = x2 * d0 + 2.0 * x * dx + dot1 + 2.0 * dxx + tr2;
    wd[0][3] = x2 * s1 + 4.0 * x2 * dxx + 2.0 * xy * dxy + 2.0 * xz * dxz + dot2; wd[0][4] = x2 * dot2;
    wd[1][1] = 0.0; wd[1][2] = xy * d0 + y * dx + x * dy + dxy;
    wd[1][3] = xy * s1 + 2.0 * xy * (dxx + dyy) + (x2 + y2) * dxy + yz * dxz + xz * dyz; wd[1][4] = xy * dot2;
    wd[2][1] = 0.0; wd[2][2] = xz * d0 + z * dx + x * dz + dxz;
    wd[2][3] = xz * s1 + 2.0 * xz * (dxx + dzz) + (x2 + z2) * dxz + yz * dxy + xy * dyz; wd[2][4] = xz * dot2;
    wd[3][1] = d0;  wd[3][2] = y2 * d0 + 2.0 * y * dy + dot1 + 2.0 * dyy + tr2;
    wd[3][3] = y2 * s1 + 2.0 * xy * dxy + 4.0 * y2 * dyy + 2.0 * yz * dyz + dot2; wd[3][4] = y2 * dot2;
    wd[4][1] = 0.0; wd[4][2] = yz * d0 + z * dy + y * dz + dyz;
    wd[4][3] = yz * s1 + 2.0 * yz * (dyy + dzz) + (y2 + z2) * dyz + xz * dxy + xy * dxz; wd[4][4] = yz * dot2;
    wd[5][1] = d0;  wd[5][2] = z2 * d0 + 2.0 * z * dz + dot1 + 2.0 * dzz + tr2;
    wd[5][3] = z2 * s1 + 2.0 * xz * dxz + 2.0 * yz * dyz + 4.0 * z2 * dzz + dot2; wd[5][4] = z2 * dot2;
}

static inline void md_proj_d_prim(const gdft_df_stream *s, int le,
    double z, double pcx, double pcy, double pcz, double r2,
    const double *restrict dh, const double *restrict s_al, const double *restrict s_fac,
    const double *restrict s_fas, const int32_t *restrict s_loc, int ns, int kas,
    const double *restrict b_as, double *restrict acc_sh) {
    const double *restrict btbl = s->boys_tbl;
    const int ltot = le + 2;
    double wd[6][5];
    md_proj_d_w(le, pcx, pcy, pcz, dh, wd);
    if (kas > 0) {
        double phi[6];
        for (int c = 0; c < 6; c++) {
            double v = wd[c][2] * b_as[2] + wd[c][1] * b_as[1];
            for (int m = 3; m <= ltot; m++) v += wd[c][m] * b_as[m];
            phi[c] = v;
        }
        for (int k = 0; k < kas; k++) {
            const double w = s_fas[k];
            double *restrict d = acc_sh + s_loc[k] * 6;
            for (int c = 0; c < 6; c++) d[c] += w * phi[c];
        }
    }
    int k = kas;
    if (ns - k >= 4) {
        os_v4_t bbuf[6];
        for (; k + 4 <= ns; k += 4) {
            md_boys_eval_w4(btbl, ltot, z, r2, os_v4_load(s_al + k), os_v4_load(s_fac + k), bbuf);
            for (int c = 0; c < 6; c++) {
                os_v4_t v = os_v4_mul(bbuf[2], os_v4_set1(wd[c][2]));
                if (wd[c][1] != 0.0) v = os_v4_fma(v, bbuf[1], os_v4_set1(wd[c][1]));
                for (int m = 3; m <= ltot; m++) v = os_v4_fma(v, bbuf[m], os_v4_set1(wd[c][m]));
                acc_sh[s_loc[k + 0] * 6 + c] += os_v4_lane0(v);
                acc_sh[s_loc[k + 1] * 6 + c] += os_v4_lane1(v);
                acc_sh[s_loc[k + 2] * 6 + c] += os_v4_lane2(v);
                acc_sh[s_loc[k + 3] * 6 + c] += os_v4_lane3(v);
            }
        }
    }
    if (k < ns) {
        os_v2_t b2[6];
        for (; k < ns; k += 2) {
            const int nb = (ns - k >= 2) ? 2 : 1;
            md_boys_eval_w2(btbl, ltot, z, r2,
                os_v2_set2(s_al[k], nb == 2 ? s_al[k + 1] : s_al[k]),
                os_v2_set2(s_fac[k], nb == 2 ? s_fac[k + 1] : 0.0), b2);
            for (int c = 0; c < 6; c++) {
                os_v2_t v = os_v2_mul(b2[2], os_v2_set1(wd[c][2]));
                if (wd[c][1] != 0.0) v = os_v2_fma(v, b2[1], os_v2_set1(wd[c][1]));
                for (int m = 3; m <= ltot; m++) v = os_v2_fma(v, b2[m], os_v2_set1(wd[c][m]));
                acc_sh[s_loc[k] * 6 + c] += os_v2_lane0(v);
                if (nb == 2) acc_sh[s_loc[k + 1] * 6 + c] += os_v2_lane1(v);
            }
        }
    }
}


static inline void md_proj_lc_prim(const gdft_df_stream *s, int le, int lc,
    double z, double pcx, double pcy, double pcz, double r2,
    const double *restrict dh, const double *restrict s_al, const double *restrict s_fac,
    const int32_t *restrict s_loc, int ns, double *restrict acc_sh) {
    const int nh = _MD_OFF[le + 1], ltot = le + lc;
    const int nc_c = _MD_CART_N[lc], c_start = _OS_OFF[lc];
    const uint16_t *restrict add_t = s->md_add_t;
    const double *restrict btbl = s->boys_tbl;
    if (ns == 1) {
        double rbuf[455], bbuf[14];
        md_boys_eval_w1(btbl, ltot, z, r2, s_al[0], s_fac[0], bbuf);
        md_r_eval_w1(s, ltot, lc, pcx, pcy, pcz, bbuf, rbuf);
        double *restrict dst = acc_sh + s_loc[0] * nc_c;
        for (int c = 0; c < nc_c; c++) {
            const uint16_t *restrict row = add_t + (c_start + c) * 84;
            double sum = dh[0] * rbuf[row[0]];
            for (int e = 1; e < nh; e++) sum += dh[e] * rbuf[row[e]];
            dst[c] += sum;
        }
        return;
    }
    int k = 0;
    if (ns >= 4) {
        const os_v4_t vpcx = os_v4_set1(pcx), vpcy = os_v4_set1(pcy), vpcz = os_v4_set1(pcz);
        os_v4_t rbuf[455], bbuf[14];
        for (; k + 4 <= ns; k += 4) {
            md_boys_eval_w4(btbl, ltot, z, r2, os_v4_load(s_al + k), os_v4_load(s_fac + k), bbuf);
            md_r_eval_w4(s, ltot, lc, vpcx, vpcy, vpcz, bbuf, rbuf);
            for (int c = 0; c < nc_c; c++) {
                const uint16_t *restrict row = add_t + (c_start + c) * 84;
                os_v4_t vacc = os_v4_mul(os_v4_set1(dh[0]), rbuf[row[0]]);
                for (int e = 1; e < nh; e++)
                    vacc = os_v4_fma(vacc, os_v4_set1(dh[e]), rbuf[row[e]]);
                acc_sh[s_loc[k + 0] * nc_c + c] += os_v4_lane0(vacc);
                acc_sh[s_loc[k + 1] * nc_c + c] += os_v4_lane1(vacc);
                acc_sh[s_loc[k + 2] * nc_c + c] += os_v4_lane2(vacc);
                acc_sh[s_loc[k + 3] * nc_c + c] += os_v4_lane3(vacc);
            }
        }
    }
    if (k < ns) {
        if (ns - k == 1) {
            double rbuf[455], bbuf[14];
            md_boys_eval_w1(btbl, ltot, z, r2, s_al[k], s_fac[k], bbuf);
            md_r_eval_w1(s, ltot, lc, pcx, pcy, pcz, bbuf, rbuf);
            double *restrict dst = acc_sh + s_loc[k] * nc_c;
            for (int c = 0; c < nc_c; c++) {
                const uint16_t *restrict row = add_t + (c_start + c) * 84;
                double sum = dh[0] * rbuf[row[0]];
                for (int e = 1; e < nh; e++) sum += dh[e] * rbuf[row[e]];
                dst[c] += sum;
            }
            return;
        }
        const os_v2_t vpcx = os_v2_set1(pcx), vpcy = os_v2_set1(pcy), vpcz = os_v2_set1(pcz);
        os_v2_t rbuf[455], bbuf[14];
        for (; k < ns; k += 2) {
            const int nb = (ns - k >= 2) ? 2 : 1;
            const os_v2_t val = os_v2_set2(s_al[k], nb == 2 ? s_al[k + 1] : s_al[k]);
            const os_v2_t vfc = os_v2_set2(s_fac[k], nb == 2 ? s_fac[k + 1] : 0.0);
            md_boys_eval_w2(btbl, ltot, z, r2, val, vfc, bbuf);
            md_r_eval_w2(s, ltot, lc, vpcx, vpcy, vpcz, bbuf, rbuf);
            for (int c = 0; c < nc_c; c++) {
                const uint16_t *restrict row = add_t + (c_start + c) * 84;
                os_v2_t vacc = os_v2_mul(os_v2_set1(dh[0]), rbuf[row[0]]);
                for (int e = 1; e < nh; e++)
                    vacc = os_v2_fma(vacc, os_v2_set1(dh[e]), rbuf[row[e]]);
                acc_sh[s_loc[k] * nc_c + c] += os_v2_lane0(vacc);
                if (nb == 2)
                    acc_sh[s_loc[k + 1] * nc_c + c] += os_v2_lane1(vacc);
            }
        }
    }
}

static inline void md_proj_asym_hi(const gdft_df_stream *s, int le, int lc_min, int lc_max,
    double pcx, double pcy, double pcz, const double *restrict b_as, const double *restrict dh,
    const int k_as[_MD_NLC], double *const *restrict s_fas, int32_t *const *restrict s_loc,
    const int32_t acc_off[_MD_NLC], double *restrict acc_buf) {
    const int nh = _MD_OFF[le + 1], ltot = le + lc_max;
    double r_as[455];
    const double inv_r2 = 1.0 / (pcx * pcx + pcy * pcy + pcz * pcz);
    md_r_eval_asym(ltot, pcx, pcy, pcz, inv_r2, b_as[0], r_as);
    const uint16_t *restrict add_t = s->md_add_t;
    for (int lc = lc_min; lc <= lc_max; lc++) {
        const int ka = k_as[lc];
        if (ka == 0) continue;
        const int nc_c = _MD_CART_N[lc], c_start = _OS_OFF[lc];
        double *restrict dst_lc = acc_buf + acc_off[lc];
        double phi[28];
        if (le == 0) {
            const double d0 = dh[0];
            for (int c = 0; c < nc_c; c++) phi[c] = d0 * r_as[c_start + c];
        } else {
            for (int c = 0; c < nc_c; c++) {
                const uint16_t *restrict row = add_t + (c_start + c) * 84;
                double sum = dh[0] * r_as[row[0]];
                for (int e = 1; e < nh; e++) sum += dh[e] * r_as[row[e]];
                phi[c] = sum;
            }
        }
        const double *restrict fas = s_fas[lc];
        const int32_t *restrict loc = s_loc[lc];
        for (int k = 0; k < ka; k++) {
            const double w = fas[k];
            double *restrict d = dst_lc + loc[k] * nc_c;
            for (int c = 0; c < nc_c; c++) d[c] += w * phi[c];
        }
    }
}

typedef struct {
    int32_t *sh_ak[_MD_NLC], *ap_loc[_MD_NLC], acc_off[_MD_NLC];
    double *ap_al[_MD_NLC], *ap_fac[_MD_NLC], *ap_fas[_MD_NLC];
    double min_qk[_MD_NLC], min_mp[_MD_NLC], max_mp[_MD_NLC], min_ext[_MD_NLC], max_ext[_MD_NLC];
    uint8_t bmask[_MD_NLC];
    int ap_n[_MD_NLC], nsh[_MD_NLC];
    int32_t tot_acc, tot_ap;
    int32_t *i_buf;
    double *d_buf;
} md_proj_atm_t;

static int stream_md_proj_prep_atm(const stream_md_ap_t *ap_all, const int32_t *bnds, int nlc, md_proj_atm_t *a) {
    memset(a, 0, sizeof(*a));
    int32_t tot_ap = 0;
    for (int lc = 0; lc < nlc; lc++)
        if (bnds[lc + 1] > bnds[lc]) tot_ap += bnds[lc + 1] - bnds[lc];
    if (tot_ap <= 0) return 0;
    a->i_buf = malloc((size_t)(2 * tot_ap) * sizeof(int32_t));
    a->d_buf = malloc((size_t)(3 * tot_ap) * sizeof(double));
    if (!a->i_buf || !a->d_buf) {
        free(a->i_buf); free(a->d_buf);
        a->i_buf = NULL; a->d_buf = NULL;
        return -1;
    }
    a->tot_ap = tot_ap;
    int32_t off = 0, tot_acc = 0;
    for (int lc = 0; lc < nlc; lc++) {
        const int32_t ab0 = bnds[lc], ab1 = bnds[lc + 1];
        const int32_t na = ab1 > ab0 ? (ab1 - ab0) : 0;
        a->sh_ak[lc] = a->i_buf + off;
        a->ap_loc[lc] = a->i_buf + tot_ap + off;
        a->ap_al[lc] = a->d_buf + off;
        a->ap_fac[lc] = a->d_buf + tot_ap + off;
        a->ap_fas[lc] = a->d_buf + 2 * tot_ap + off;
        off += na;
        double mq_min = 1e300, mp_min = 1e300, mp_max = 0.0, ex_min = 1e300, ex_max = 0.0;
        uint8_t bm = 0;
        for (int32_t i = 0; i < na; i++) {
            const stream_md_ap_t ap = ap_all[ab0 + i];
            int found = -1;
            for (int u = 0; u < a->nsh[lc]; u++)
                if (a->sh_ak[lc][u] == ap.ak) { found = u; break; }
            if (found < 0) { found = a->nsh[lc]; a->sh_ak[lc][a->nsh[lc]++] = ap.ak; }
            a->ap_loc[lc][i] = found;
            a->ap_al[lc][i] = ap.al;
            a->ap_fac[lc][i] = ap.fac_md;
            a->ap_fas[lc][i] = ap.fac_as;
            if (ap.qk < mq_min) mq_min = ap.qk;
            if (ap.mp_q < mp_min) mp_min = ap.mp_q;
            if (ap.mp_q > mp_max) mp_max = ap.mp_q;
            if (ap.ext < ex_min) ex_min = ap.ext;
            if (ap.ext > ex_max) ex_max = ap.ext;
            if (ap.bin < _MARIJ_NBINS) bm |= (uint8_t)(1u << ap.bin);
        }
        a->ap_n[lc] = (int)na;
        a->min_qk[lc] = na ? mq_min : 0.0;
        a->min_mp[lc] = na ? mp_min : 0.0;
        a->max_mp[lc] = mp_max;
        a->min_ext[lc] = na ? ex_min : 0.0;
        a->max_ext[lc] = ex_max;
        a->bmask[lc] = bm;
        a->acc_off[lc] = tot_acc;
        tot_acc += a->nsh[lc] * _MD_CART_N[lc];
    }
    a->tot_acc = tot_acc;
    return 0;
}

static void stream_md_proj_atom(const gdft_df_stream *s, int32_t atm_id,
    const stream_proj_pair_t *pord, int64_t np, const int64_t *dh_off, const double *dh_pack,
    int64_t cnt, double max_qd, double d_tol, double *proj) {
    const double max_qk = s->md_atm_max_qk[atm_id];
    if (np == 0 || max_qd * max_qk < d_tol || s->max_qp * max_qk < s->tol)
        return;
    const double *rc = s->env + s->atm[atm_id * 6 + 1];
    const double kx = rc[0], ky = rc[1], kz = rc[2];
    const stream_md_ap_t *ap_all = (const stream_md_ap_t *)s->md_ap;
    const int32_t *bnds = s->md_atm_lc_bnds + atm_id * _MD_NLC;
    if (bnds[0] >= bnds[_MD_NLC])
        return;
    const double tol = s->tol;
    const uint8_t *far_base = s->marij_ready
        ? (s->marij_far_at + (int64_t)atm_id * _MARIJ_NBINS * s->marij_ncells) : NULL;
    const int64_t ncells = s->marij_ncells;
    const double *lc_mq = s->md_lc_max_qk + atm_id * _MD_NLC;
    const double *pp_q = s->os_pp_q, *pp_rad = s->os_pp_rad;
    const int nlc = s->md_nlc_max;

    md_proj_atm_t at;
    if (stream_md_proj_prep_atm(ap_all, bnds, nlc, &at) != 0 || at.tot_acc <= 0 || at.tot_ap <= 0) {
        free(at.i_buf); free(at.d_buf);
        return;
    }
    const int32_t tot_acc = at.tot_acc, tot_ap = at.tot_ap;
    double *acc_buf = malloc((size_t)(tot_acc + 3 * tot_ap) * sizeof(double));
    int32_t *s_loc_buf = malloc((size_t)tot_ap * sizeof(int32_t));
    if (!acc_buf || !s_loc_buf) {
        free(acc_buf); free(s_loc_buf); free(at.i_buf); free(at.d_buf);
        return;
    }
    double *s_al[_MD_NLC], *s_fac[_MD_NLC], *s_fas[_MD_NLC];
    int32_t *s_loc[_MD_NLC];
    for (int lc = 0, off = 0; lc < nlc; lc++) {
        s_al[lc] = acc_buf + tot_acc + off;
        s_fac[lc] = acc_buf + tot_acc + tot_ap + off;
        s_fas[lc] = acc_buf + tot_acc + 2 * tot_ap + off;
        s_loc[lc] = s_loc_buf + off;
        off += at.ap_n[lc];
    }
    for (int64_t m = 0; m < cnt; m++) {
        memset(acc_buf, 0, (size_t)tot_acc * sizeof(double));
        for (int64_t r = 0; r < np; r++) {
            const double qd = pord[r].qd;
            if (qd * max_qk < d_tol)
                break;
            const int32_t ri = pord[r].r_idx;
            const uint8_t pt = s->os_p_type[ri];
            if (pt > 15)
                continue;
            const double pq = pord[r].q;
            const double dmax_r = pq > 0.0 ? (qd / pq) : 0.0;
            const double dxq = pord[r].px - kx, dyq = pord[r].py - ky, dzq = pord[r].pz - kz;
            const double d2q = dxq * dxq + dyq * dyq + dzq * dzq;
            double dq = -1.0;
            const double pext = pord[r].ext;
            const int32_t patm = pord[r].atm, pbin = pord[r].bin;
            if (far_base && pbin < _MARIJ_NBINS && s->md_atm_bmask) {
                uint8_t bm = s->md_atm_bmask[atm_id];
                if (bm) {
                    int all_far = 1;
                    for (int kb = 0; kb < _MARIJ_NBINS; kb++) {
                        if ((bm & (uint8_t)(1u << kb)) && !((far_base[(int64_t)kb * ncells + patm] >> pbin) & 1u)) {
                            all_far = 0;
                            break;
                        }
                    }
                    if (all_far)
                        continue;
                }
            }
            if (s->md_atm_max_mpq && s->md_atm_max_ext) {
                const double ext_sum = pext + s->md_atm_max_ext[atm_id];
                if (d2q > ext_sum * ext_sum) {
                    dq = sqrt(d2q);
                    if (stream_qqr_skip_d(qd, s->md_atm_max_mpq[atm_id], 0, dq, ext_sum, d_tol))
                        continue;
                }
            }
            double lc_mp[_MD_NLC] = { 0 }, lc_rad[_MD_NLC] = { 0 };
            int ns[_MD_NLC] = { 0 }, any = 0;
            for (int lc = 0; lc < nlc; lc++) {
                const int32_t ab0 = bnds[lc], ab1 = bnds[lc + 1];
                const int na_lc = at.ap_n[lc];
                if (na_lc == 0 || qd * lc_mq[lc] < d_tol || pq * lc_mq[lc] < tol)
                    continue;
                int any_far = 0;
                if (far_base && pbin < _MARIJ_NBINS && at.bmask[lc]) {
                    for (int kb = 0; kb < _MARIJ_NBINS; kb++) {
                        if ((at.bmask[lc] & (uint8_t)(1u << kb)) && ((far_base[(int64_t)kb * ncells + patm] >> pbin) & 1u)) {
                            any_far = 1;
                            break;
                        }
                    }
                }
                if (!any_far && qd * at.min_qk[lc] >= d_tol && pq * at.min_qk[lc] >= tol) {
                    const double ex_s = pext + at.min_ext[lc];
                    int all_pass = (d2q <= ex_s * ex_s);
                    if (!all_pass) {
                        if (dq < 0.0) dq = sqrt(d2q);
                        all_pass = !stream_qqr_skip_d(qd, at.min_mp[lc], lc, dq, ex_s, d_tol);
                    }
                    if (all_pass) {
                        memcpy(s_al[lc], at.ap_al[lc], (size_t)na_lc * sizeof(double));
                        memcpy(s_fac[lc], at.ap_fac[lc], (size_t)na_lc * sizeof(double));
                        memcpy(s_fas[lc], at.ap_fas[lc], (size_t)na_lc * sizeof(double));
                        memcpy(s_loc[lc], at.ap_loc[lc], (size_t)na_lc * sizeof(int32_t));
                        ns[lc] = na_lc;
                        lc_mp[lc] = at.max_mp[lc];
                        lc_rad[lc] = at.max_ext[lc];
                        any |= na_lc;
                        continue;
                    }
                }
                int n = 0;
                double mmp = 0.0, mext = 0.0;
                for (int32_t a = 0; a < ab1 - ab0 && a < 128; a++) {
                    const stream_md_ap_t ap = ap_all[ab0 + a];
                    if (qd * ap.qk < d_tol || pq * ap.qk < tol) continue;
                    if (any_far && ap.bin < _MARIJ_NBINS && pbin < _MARIJ_NBINS
                        && ((far_base[(int64_t)ap.bin * ncells + patm] >> pbin) & 1u))
                        continue;
                    if (dq < 0.0) dq = sqrt(d2q);
                    if (stream_qqr_skip_d(qd, ap.mp_q, lc, dq, pext + ap.ext, d_tol))
                        continue;
                    s_al[lc][n] = ap.al;
                    s_fac[lc][n] = ap.fac_md;
                    s_fas[lc][n] = ap.fac_as;
                    s_loc[lc][n] = at.ap_loc[lc][a];
                    if (ap.mp_q > mmp) mmp = ap.mp_q;
                    if (ap.ext > mext) mext = ap.ext;
                    n++;
                }
                ns[lc] = n;
                lc_mp[lc] = mmp;
                lc_rad[lc] = mext;
                any |= n;
            }
            if (!any)
                continue;
            const int le = (int)_OS_PT_LA[pt] + (int)_OS_PT_LB[pt];
            const int nh = _MD_OFF[le + 1];
            const int32_t p0 = s->os_p_bnds[ri], p1 = s->os_p_bnds[ri + 1];
            const int64_t npr = (int64_t)(p1 - p0);
            const double *dh_base = dh_pack + dh_off[r] + (m * npr) * nh;
            int32_t act_p[64];
            int nact_p = 0;
            for (int32_t p = p0; p < p1; p++) {
                const double qp = pp_q[p];
                if (qp * dmax_r * max_qk < d_tol || qp * max_qk < tol)
                    continue;
                if (nact_p < 64) act_p[nact_p++] = p;
                else {
                    const double *restrict pp = s->os_pp + (int64_t)p * 12;
                    const double pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
                    const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    const double *restrict dh = dh_base + (int64_t)(p - p0) * nh;
                    if (ns[0] > 0 || ns[1] > 0)
                        md_proj_sp_prim(s, le, pp[0], pcx, pcy, pcz, r2, dh, s_al[0], s_fac[0], s_fas[0], s_loc[0], ns[0], 0, s_al[1], s_fac[1], s_fas[1], s_loc[1], ns[1], 0, NULL, acc_buf + at.acc_off[0], acc_buf + at.acc_off[1]);
                    if (ns[2] > 0) {
                        if (le <= 2) md_proj_d_prim(s, le, pp[0], pcx, pcy, pcz, r2, dh, s_al[2], s_fac[2], s_fas[2], s_loc[2], ns[2], 0, NULL, acc_buf + at.acc_off[2]);
                        else md_proj_lc_prim(s, le, 2, pp[0], pcx, pcy, pcz, r2, dh, s_al[2], s_fac[2], s_loc[2], ns[2], acc_buf + at.acc_off[2]);
                    }
                    for (int lc = 3; lc < _MD_NLC; lc++)
                        if (ns[lc] > 0) md_proj_lc_prim(s, le, lc, pp[0], pcx, pcy, pcz, r2, dh, s_al[lc], s_fac[lc], s_loc[lc], ns[lc], acc_buf + at.acc_off[lc]);
                }
            }
            for (int idx = 0; idx < nact_p; idx++) {
                const int32_t p = act_p[idx];
                const double *restrict pp = s->os_pp + (int64_t)p * 12;
                const double z = pp[0];
                const double pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
                const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
                const double *restrict dh = dh_base + (int64_t)(p - p0) * nh;
                const double pqd = pp_q[p] * dmax_r, pex = pp_rad[p];
                int ok_lc[_MD_NLC], k_as[_MD_NLC] = { 0 };
                int lc_as_max = -1, hi_min = _MD_NLC, hi_max = -1;
                const int do_as = (z * r2 > _OS_BOYS_TMAX);
                const double al_cut = do_as ? ((_OS_BOYS_TMAX * z) / (z * r2 - _OS_BOYS_TMAX)) : 1e300;
                const int hi_start = (le <= 2) ? 3 : 2;
                for (int lc = 0; lc < nlc; lc++) {
                    const int n = ns[lc];
                    if (n == 0 || pqd * lc_mq[lc] < d_tol || stream_qqr_skip_d(pqd, lc_mp[lc], lc, dq, pex + lc_rad[lc], d_tol)) {
                        ok_lc[lc] = 0;
                        continue;
                    }
                    ok_lc[lc] = 1;
                    if (do_as && s_al[lc][0] >= al_cut) {
                        int ka = 0;
                        while (ka < n && s_al[lc][ka] >= al_cut) ka++;
                        k_as[lc] = ka;
                        lc_as_max = lc;
                        if (lc >= hi_start) {
                            if (lc < hi_min) hi_min = lc;
                            hi_max = lc;
                        }
                    }
                }
                double b_as[14];
                if (lc_as_max >= 0) {
                    const int ltot = le + lc_as_max;
                    const double inv_r = 1.0 / sqrt(r2), inv_r2 = inv_r * inv_r;
                    double bm = 0.5 * sqrt(_MARIJ_PI) * inv_r / sqrt(z);
                    b_as[0] = bm;
                    for (int m = 1; m <= ltot; m++) {
                        bm *= -(double)(2 * m - 1) * inv_r2;
                        b_as[m] = bm;
                    }
                }
                const int n0 = ok_lc[0] ? ns[0] : 0, n1 = ok_lc[1] ? ns[1] : 0;
                if (n0 > 0 || n1 > 0)
                    md_proj_sp_prim(s, le, z, pcx, pcy, pcz, r2, dh,
                        s_al[0], s_fac[0], s_fas[0], s_loc[0], n0, k_as[0],
                        s_al[1], s_fac[1], s_fas[1], s_loc[1], n1, k_as[1],
                        b_as, acc_buf + at.acc_off[0], acc_buf + at.acc_off[1]);
                if (le <= 2 && ok_lc[2])
                    md_proj_d_prim(s, le, z, pcx, pcy, pcz, r2, dh,
                        s_al[2], s_fac[2], s_fas[2], s_loc[2], ns[2], k_as[2],
                        b_as, acc_buf + at.acc_off[2]);
                if (hi_max >= hi_start)
                    md_proj_asym_hi(s, le, hi_min, hi_max, pcx, pcy, pcz, b_as, dh, k_as, s_fas, s_loc, at.acc_off, acc_buf);
                for (int lc = hi_start; lc < nlc; lc++) {
                    if (!ok_lc[lc]) continue;
                    const int rem = ns[lc] - k_as[lc];
                    if (rem > 0)
                        md_proj_lc_prim(s, le, lc, z, pcx, pcy, pcz, r2, dh,
                            s_al[lc] + k_as[lc], s_fac[lc] + k_as[lc], s_loc[lc] + k_as[lc], rem, acc_buf + at.acc_off[lc]);
                }
            }
        }
        for (int lc = 0; lc < nlc; lc++) {
            const int nc_c = _MD_CART_N[lc];
            for (int u = 0; u < at.nsh[lc]; u++) {
                const stream_aux_t ax = s->aux[at.sh_ak[lc][u]];
                double *restrict outk = proj + m * s->naux + ax.k0;
                const double *restrict src = acc_buf + at.acc_off[lc] + u * nc_c;
                if (s->os_is_sph && lc >= 2) {
                    double spk[13];
                    os_c2s_k_blk(src, lc, 1, spk);
                    for (int64_t c = 0; c < ax.nk; c++) outk[c] += spk[c];
                } else {
                    for (int64_t c = 0; c < ax.nk; c++) outk[c] += src[c];
                }
            }
        }
    }
    free(acc_buf); free(s_loc_buf); free(at.i_buf); free(at.d_buf);
}
void gdft_3c_stream_proj(const gdft_blas *blas, const void *stream, const double *dens, int64_t cnt, double *proj, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    (void)blas;
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const int64_t tot_nij = s->tot_nij, natm = s->natm;
    int *atm = s->atm, *bas = s->bas;
    double *env = s->env;
    const int64_t nbas = s->nbas;
    const double tol = s->tol, d_tol = tol * s->cfg.dtol_fac, max_qk_st = s->max_qk_stream;

    memset(proj, 0, (size_t)(cnt * naux) * sizeof(double));
    const gdft_mark mk = gdft_arena_mark();
    double *dpack_full = gdft_take((size_t)(cnt * tot_nij) * sizeof(double));
    stream_proj_pair_t *pord = gdft_take((size_t)nact * sizeof(stream_proj_pair_t));
    int64_t np = 0;

    for (int64_t r = 0; r < nact; r++) {
        const pair3c_t p = s->pairs[r];
        const int64_t i = p.i, j = p.j, i0 = p.i0, j0 = p.j0, ni = p.ni, nj = p.nj, nij = ni * nj;
        const int64_t poff = p.row_off;
        double dmax = 0.0;
        if (i != j) {
            for (int64_t m = 0; m < cnt; m++) {
                const double *dm = dens + m * nn;
                double *dmb = dpack_full + m * tot_nij + poff;
                for (int64_t a = 0; a < ni; a++) {
                    const double *row = dm + (i0 + a) * n + j0;
                    for (int64_t b = 0; b < nj; b++) {
                        const double v = row[b] + dm[(j0 + b) * n + (i0 + a)];
                        dmb[a * nj + b] = v;
                        const double av = fabs(v);
                        if (av > dmax) dmax = av;
                    }
                }
            }
        } else {
            for (int64_t m = 0; m < cnt; m++) {
                const double *dm = dens + m * nn;
                double *dmb = dpack_full + m * tot_nij + poff;
                for (int64_t a = 0; a < ni; a++) {
                    const double *row = dm + (i0 + a) * n + i0;
                    for (int64_t b = 0; b < ni; b++) {
                        const double v = row[b];
                        dmb[a * ni + b] = v;
                        const double av = fabs(v);
                        if (av > dmax) dmax = av;
                    }
                }
            }
        }
        const double qd = p.q * dmax;
        if (dmax > 0.0 && qd * max_qk_st >= d_tol) {
            const stream_pair_geo_t g = s->pgeo[r];
            pord[np++] = (stream_proj_pair_t) {
                qd, p.q, g.px, g.py, g.pz, g.ext, poff, (int32_t)i, (int32_t)j, (int32_t)nij, g.atm, g.bin, (int32_t)r
            };
        } else {
            for (int64_t m = 0; m < cnt; m++)
                memset(dpack_full + m * tot_nij + poff, 0, (size_t)nij * sizeof(double));
        }
    }

    if (s->marij_ready)
        marij_stream_proj(s, dpack_full, cnt, proj, nthreads);

    if (np > 1)
        qsort(pord, (size_t)np, sizeof(stream_proj_pair_t), cmp_stream_proj_pair);
    const double max_qd = np > 0 ? pord[0].qd : 0.0;
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;

    if (s->os_ready && np > 0) {
        int64_t *dh_off = gdft_take((size_t)(np + 1) * sizeof(int64_t));
        int64_t tot_dh = 0;
        int has_cint_pair = 0;
        for (int64_t r = 0; r < np; r++) {
            const int32_t ri = pord[r].r_idx;
            const uint8_t pt = s->os_p_type[ri];
            if (pt <= 15) {
                const int le = (int)_OS_PT_LA[pt] + (int)_OS_PT_LB[pt];
                const int64_t npr = (int64_t)(s->os_p_bnds[ri + 1] - s->os_p_bnds[ri]);
                dh_off[r] = tot_dh;
                tot_dh += cnt * npr * _MD_OFF[le + 1];
            } else {
                dh_off[r] = tot_dh;
                has_cint_pair = 1;
            }
        }
        dh_off[np] = tot_dh;
        double *dh_pack = gdft_take((size_t)(tot_dh > 0 ? tot_dh : 1) * sizeof(double));
        stream_md_prep_dh(s, pord, np, dpack_full, tot_nij, cnt, dh_off, dh_pack, nth);

#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
            for (int64_t ia = 0; ia < natm; ia++)
                stream_md_proj_atom(s, s->md_atm_ord[ia], pord, np, dh_off, dh_pack, cnt, max_qd, d_tol, proj);
        }

        if (s->md_ncint > 0 || has_cint_pair) {
            const int64_t ntodo = has_cint_pair ? naxsh : s->md_ncint;
#pragma omp parallel num_threads(nth)
            {
                GDFT_SPAN_WORK("ints");
                double *blk = scr(4, max * max * max), *work = scr(5, wsize);
                double *acc = scr(6, cnt * max);
#pragma omp for schedule(dynamic, 1)
                for (int64_t idx = 0; idx < ntodo; idx++) {
                    const int64_t ak = has_cint_pair ? idx : (int64_t)s->md_cint_ak[idx];
                    const stream_aux_t ax = s->aux[ak];
                    const double qk = ax.qk;
                    if (max_qd * qk < d_tol || s->max_qp * qk < tol)
                        continue;
                    const int skip_md_pairs = (s->os_a_type[ak] < _MD_NLC);
                    const uint8_t *far_c = (s->marij_ready && ax.bin < _MARIJ_NBINS)
                        ? (s->marij_far_at + ((int64_t)ax.atm * _MARIJ_NBINS + ax.bin) * s->marij_ncells) : NULL;
                    memset(acc, 0, (size_t)(cnt * ax.nk) * sizeof(double));
                    for (int64_t r = 0; r < np; r++) {
                        if (pord[r].qd * qk < d_tol) break;
                        if (pord[r].q * qk < tol) continue;
                        if (skip_md_pairs && s->os_p_type[pord[r].r_idx] <= 15) continue;
                        if (far_c && pord[r].bin < _MARIJ_NBINS && ((far_c[pord[r].atm] >> pord[r].bin) & 1u)) continue;
                        if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                                pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                            continue;
                        int shs[3] = { pord[r].j, pord[r].i, (int)ax.sh };
                        if (!INTG(fn3, blk, shs, env, opt, work)) continue;
                        const int64_t nij = pord[r].nij;
                        for (int64_t m = 0; m < cnt; m++) {
                            const double *restrict dp = dpack_full + m * tot_nij + pord[r].d_off;
                            double *restrict am = acc + m * ax.nk;
                            for (int64_t c = 0; c < ax.nk; c++) {
                                const double *restrict cb = blk + c * nij;
                                double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                                for (int64_t t = 0; t < nij; t++) sum += cb[t] * dp[t];
                                am[c] += sum;
                            }
                        }
                    }
                    for (int64_t m = 0; m < cnt; m++) {
                        double *restrict outk = proj + m * naux + ax.k0;
                        const double *restrict am = acc + m * ax.nk;
                        for (int64_t c = 0; c < ax.nk; c++) outk[c] += am[c];
                    }
                }
            }
        }
    } else if (np > 0) {
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = scr(4, max * max * max), *work = scr(5, wsize);
            double *acc = scr(6, cnt * max);
#pragma omp for schedule(dynamic, 1)
            for (int64_t ak = 0; ak < naxsh; ak++) {
                const stream_aux_t ax = s->aux[ak];
                const double qk = ax.qk;
                if (max_qd * qk < d_tol || s->max_qp * qk < tol) continue;
                const uint8_t *far_c = (s->marij_ready && ax.bin < _MARIJ_NBINS)
                    ? (s->marij_far_at + ((int64_t)ax.atm * _MARIJ_NBINS + ax.bin) * s->marij_ncells) : NULL;
                memset(acc, 0, (size_t)(cnt * ax.nk) * sizeof(double));
                for (int64_t r = 0; r < np; r++) {
                    if (pord[r].qd * qk < d_tol) break;
                    if (pord[r].q * qk < tol) continue;
                    if (far_c && pord[r].bin < _MARIJ_NBINS && ((far_c[pord[r].atm] >> pord[r].bin) & 1u)) continue;
                    if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                            pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                        continue;
                    int shs[3] = { pord[r].j, pord[r].i, (int)ax.sh };
                    if (!INTG(fn3, blk, shs, env, opt, work)) continue;
                    const int64_t nij = pord[r].nij;
                    for (int64_t m = 0; m < cnt; m++) {
                        const double *restrict dp = dpack_full + m * tot_nij + pord[r].d_off;
                        double *restrict am = acc + m * ax.nk;
                        for (int64_t c = 0; c < ax.nk; c++) {
                            const double *restrict cb = blk + c * nij;
                            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                            for (int64_t t = 0; t < nij; t++) sum += cb[t] * dp[t];
                            am[c] += sum;
                        }
                    }
                }
                for (int64_t m = 0; m < cnt; m++) {
                    double *restrict outk = proj + m * naux + ax.k0;
                    const double *restrict am = acc + m * ax.nk;
                    for (int64_t c = 0; c < ax.nk; c++) outk[c] += am[c];
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void stream_acc_hrr_add(const gdft_df_stream *s, uint8_t pt, int32_t p0, int32_t p1,
    const double *je_buf, int64_t cnt, int64_t nij, double *tot) {
    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], swapped = (la < lb);
    const int lhi = swapped ? lb : la;
    const int n_e = _OS_OFF[la + lb + 1] - _OS_OFF[lhi];
    double ab[3] = { 0.0, 0.0, 0.0 };
    if (p0 < p1) {
        const double *pp0 = s->os_pp + (int64_t)p0 * 12;
        const double sgn = swapped ? -1.0 : 1.0;
        ab[0] = sgn * (pp0[8] - pp0[5]);
        ab[1] = sgn * (pp0[9] - pp0[6]);
        ab[2] = sgn * (pp0[10] - pp0[7]);
    }
    double tmp_ab[100];
    for (int64_t m = 0; m < cnt; m++) {
        stream_os_hrr_c2s(je_buf + m * n_e, la, lb, 0, swapped, s->os_is_sph, ab, tmp_ab);
        double *restrict tm = tot + m * nij;
        for (int64_t t = 0; t < nij; t++)
            tm[t] += tmp_ab[t];
    }
}


static inline void md_acc_dfg_prim(const gdft_df_stream *s, int le, int lc,
    double z, double pcx, double pcy, double pcz, double r2,
    const double *restrict s_al, const double *restrict s_fc, const int32_t *restrict s_coff,
    int ns, const double *restrict cc_m, double *restrict jh) {
    const int nh = _MD_OFF[le + 1], nc_c = _MD_CART_N[lc], c_start = _OS_OFF[lc], ltot = le + lc;
    const uint16_t *restrict md_add = s->md_add;
    const double *restrict btbl = s->boys_tbl;
    if (ns == 1) {
        double rbuf[455], bbuf[14];
        md_boys_eval_w1(btbl, ltot, z, r2, s_al[0], s_fc[0], bbuf);
        md_r_eval_w1(s, ltot, lc, pcx, pcy, pcz, bbuf, rbuf);
        const double *restrict ck = cc_m + s_coff[0];
        for (int e = 0; e < nh; e++) {
            const uint16_t *restrict row = md_add + e * 84 + c_start;
            double sum = ck[0] * rbuf[row[0]];
            for (int c = 1; c < nc_c; c++) sum += ck[c] * rbuf[row[c]];
            jh[e] += sum;
        }
        return;
    }
    int k = 0;
    if (ns >= 4) {
        const os_v4_t vpcx = os_v4_set1(pcx), vpcy = os_v4_set1(pcy), vpcz = os_v4_set1(pcz);
        os_v4_t rbuf[455], bbuf[14], vc[28], vjh[84];
        for (int e = 0; e < nh; e++) vjh[e] = os_v4_set1(0.0);
        for (; k + 4 <= ns; k += 4) {
            md_boys_eval_w4(btbl, ltot, z, r2, os_v4_load(s_al + k), os_v4_load(s_fc + k), bbuf);
            md_r_eval_w4(s, ltot, lc, vpcx, vpcy, vpcz, bbuf, rbuf);
            const double *c0 = cc_m + s_coff[k], *c1 = cc_m + s_coff[k + 1];
            const double *c2 = cc_m + s_coff[k + 2], *c3 = cc_m + s_coff[k + 3];
            for (int c = 0; c < nc_c; c++)
                vc[c] = os_v4_set4(c0[c], c1[c], c2[c], c3[c]);
            for (int e = 0; e < nh; e++) {
                const uint16_t *restrict row = md_add + e * 84 + c_start;
                os_v4_t vacc = os_v4_mul(vc[0], rbuf[row[0]]);
                for (int c = 1; c < nc_c; c++)
                    vacc = os_v4_fma(vacc, vc[c], rbuf[row[c]]);
                vjh[e] = os_v4_add(vjh[e], vacc);
            }
        }
        for (int e = 0; e < nh; e++) jh[e] += os_v4_hsum(vjh[e]);
    }
    if (k < ns) {
        if (ns - k == 1) {
            double rbuf[455], bbuf[14];
            md_boys_eval_w1(btbl, ltot, z, r2, s_al[k], s_fc[k], bbuf);
            md_r_eval_w1(s, ltot, lc, pcx, pcy, pcz, bbuf, rbuf);
            const double *restrict ck = cc_m + s_coff[k];
            for (int e = 0; e < nh; e++) {
                const uint16_t *restrict row = md_add + e * 84 + c_start;
                double sum = ck[0] * rbuf[row[0]];
                for (int c = 1; c < nc_c; c++) sum += ck[c] * rbuf[row[c]];
                jh[e] += sum;
            }
            return;
        }
        const os_v2_t vpcx = os_v2_set1(pcx), vpcy = os_v2_set1(pcy), vpcz = os_v2_set1(pcz);
        os_v2_t rbuf[455], bbuf[14], vc[28], vjh[84];
        for (int e = 0; e < nh; e++) vjh[e] = os_v2_set1(0.0);
        for (; k < ns; k += 2) {
            const int nb = (ns - k >= 2) ? 2 : 1;
            const os_v2_t val = os_v2_set2(s_al[k], nb == 2 ? s_al[k + 1] : s_al[k]);
            const os_v2_t vfc = os_v2_set2(s_fc[k], nb == 2 ? s_fc[k + 1] : 0.0);
            md_boys_eval_w2(btbl, ltot, z, r2, val, vfc, bbuf);
            md_r_eval_w2(s, ltot, lc, vpcx, vpcy, vpcz, bbuf, rbuf);
            const double *c0 = cc_m + s_coff[k];
            const double *c1 = (nb == 2) ? (cc_m + s_coff[k + 1]) : c0;
            for (int c = 0; c < nc_c; c++)
                vc[c] = os_v2_set2(c0[c], nb == 2 ? c1[c] : 0.0);
            for (int e = 0; e < nh; e++) {
                const uint16_t *restrict row = md_add + e * 84 + c_start;
                os_v2_t vacc = os_v2_mul(vc[0], rbuf[row[0]]);
                for (int c = 1; c < nc_c; c++)
                    vacc = os_v2_fma(vacc, vc[c], rbuf[row[c]]);
                vjh[e] = os_v2_add(vjh[e], vacc);
            }
        }
        for (int e = 0; e < nh; e++) jh[e] += os_v2_hsum(vjh[e]);
    }
}

static inline void md_acc_d_prim(const gdft_df_stream *s, int le,
    double z, double x, double y, double pz, double r2,
    const double *restrict s_al, const double *restrict s_fc, const double *restrict s_fas,
    const int32_t *restrict s_coff, int ns, int kas, const double *restrict b_as,
    const double *restrict cc_m, double *restrict jh) {
    const double *restrict btbl = s->boys_tbl;
    const int ltot = le + 2;
    double bd[6][5] = { { 0 } };
    if (kas > 0) {
        double cs[6] = { 0 };
        for (int k = 0; k < kas; k++) {
            const double w = s_fas[k];
            const double *restrict ck = cc_m + s_coff[k];
            for (int c = 0; c < 6; c++) cs[c] += w * ck[c];
        }
        for (int c = 0; c < 6; c++)
            for (int m = 1; m <= ltot; m++) bd[c][m] = cs[c] * b_as[m];
    }
    int k = kas;
    if (ns - k >= 4) {
        os_v4_t bbuf[6], vbd[6][5];
        for (int c = 0; c < 6; c++)
            for (int m = 1; m <= ltot; m++) vbd[c][m] = os_v4_set1(0.0);
        for (; k + 4 <= ns; k += 4) {
            md_boys_eval_w4(btbl, ltot, z, r2, os_v4_load(s_al + k), os_v4_load(s_fc + k), bbuf);
            const double *c0 = cc_m + s_coff[k], *c1 = cc_m + s_coff[k + 1];
            const double *c2 = cc_m + s_coff[k + 2], *c3 = cc_m + s_coff[k + 3];
            for (int c = 0; c < 6; c++) {
                const os_v4_t vc = os_v4_set4(c0[c], c1[c], c2[c], c3[c]);
                for (int m = 1; m <= ltot; m++)
                    vbd[c][m] = os_v4_fma(vbd[c][m], bbuf[m], vc);
            }
        }
        for (int c = 0; c < 6; c++)
            for (int m = 1; m <= ltot; m++) bd[c][m] += os_v4_hsum(vbd[c][m]);
    }
    if (k < ns) {
        os_v2_t b2[6];
        for (; k < ns; k += 2) {
            const int nb = (ns - k >= 2) ? 2 : 1;
            md_boys_eval_w2(btbl, ltot, z, r2,
                os_v2_set2(s_al[k], nb == 2 ? s_al[k + 1] : s_al[k]),
                os_v2_set2(s_fc[k], nb == 2 ? s_fc[k + 1] : 0.0), b2);
            const double *c0 = cc_m + s_coff[k];
            const double *c1 = (nb == 2) ? (cc_m + s_coff[k + 1]) : c0;
            for (int c = 0; c < 6; c++) {
                const os_v2_t vc = os_v2_set2(c0[c], nb == 2 ? c1[c] : 0.0);
                for (int m = 1; m <= ltot; m++)
                    bd[c][m] += os_v2_hsum(os_v2_mul(b2[m], vc));
            }
        }
    }
    const double x2 = x * x, y2 = y * y, z2 = pz * pz, xy = x * y, xz = x * pz, yz = y * pz;
    jh[0] += (bd[0][1] + bd[3][1] + bd[5][1])
           + x2 * bd[0][2] + xy * bd[1][2] + xz * bd[2][2] + y2 * bd[3][2] + yz * bd[4][2] + z2 * bd[5][2];
    if (le == 0) return;
    const double s_b3 = x2 * bd[0][3] + xy * bd[1][3] + xz * bd[2][3] + y2 * bd[3][3] + yz * bd[4][3] + z2 * bd[5][3];
    const double tr2 = bd[0][2] + bd[3][2] + bd[5][2];
    jh[1] += x * (tr2 + 2.0 * bd[0][2] + s_b3) + y * bd[1][2] + pz * bd[2][2];
    jh[2] += y * (tr2 + 2.0 * bd[3][2] + s_b3) + x * bd[1][2] + pz * bd[4][2];
    jh[3] += pz * (tr2 + 2.0 * bd[5][2] + s_b3) + x * bd[2][2] + y * bd[4][2];
    if (le == 1) return;
    const double s_b4 = x2 * bd[0][4] + xy * bd[1][4] + xz * bd[2][4] + y2 * bd[3][4] + yz * bd[4][4] + z2 * bd[5][4];
    jh[4] += tr2 + 2.0 * bd[0][2] + s_b3 + 5.0 * x2 * bd[0][3] + 2.0 * xy * bd[1][3] + 2.0 * xz * bd[2][3] + x2 * (bd[3][3] + bd[5][3] + s_b4);
    jh[5] += bd[1][2] + 3.0 * xy * (bd[0][3] + bd[3][3]) + (x2 + y2) * bd[1][3] + yz * bd[2][3] + xz * bd[4][3] + xy * (bd[5][3] + s_b4);
    jh[6] += bd[2][2] + 3.0 * xz * (bd[0][3] + bd[5][3]) + yz * bd[1][3] + (x2 + z2) * bd[2][3] + xz * (bd[3][3] + s_b4) + xy * bd[4][3];
    jh[7] += tr2 + 2.0 * bd[3][2] + s_b3 + y2 * (bd[0][3] + bd[5][3] + s_b4) + 2.0 * xy * bd[1][3] + 5.0 * y2 * bd[3][3] + 2.0 * yz * bd[4][3];
    jh[8] += bd[4][2] + yz * (bd[0][3] + s_b4) + xz * bd[1][3] + xy * bd[2][3] + 3.0 * yz * (bd[3][3] + bd[5][3]) + (y2 + z2) * bd[4][3];
    jh[9] += tr2 + 2.0 * bd[5][2] + s_b3 + z2 * (bd[0][3] + bd[3][3] + s_b4) + 2.0 * xz * bd[2][3] + 2.0 * yz * bd[4][3] + 5.0 * z2 * bd[5][3];
}
static inline void md_acc_sp_prim(const gdft_df_stream *s, int le,
    double z, double pcx, double pcy, double pcz, double r2,
    const double *restrict s0_al, const double *restrict s0_fc, const double *restrict s0_fas, int ns0, int kas0,
    const double *restrict s1_al, const double *restrict s1_fc, const double *restrict s1_fas,
    const double *restrict s1_cx, const double *restrict s1_cy, const double *restrict s1_cz, int ns1, int kas1,
    const double *restrict b_as, double *restrict jh) {
    const int nh = _MD_OFF[le + 1];
    const double *restrict btbl = s->boys_tbl;
    const uint16_t *restrict md_add = s->md_add;
    double bs[8] = { 0 }, bpx[8] = { 0 }, bpy[8] = { 0 }, bpz[8] = { 0 };
    if (kas0 > 0) {
        double s0 = 0.0;
        for (int k = 0; k < kas0; k++) s0 += s0_fas[k];
        for (int mm = 0; mm <= le; mm++) bs[mm] = s0 * b_as[mm];
    }
    if (kas1 > 0) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (int k = 0; k < kas1; k++) {
            const double w = s1_fas[k];
            sx += w * s1_cx[k]; sy += w * s1_cy[k]; sz += w * s1_cz[k];
        }
        for (int mm = 1; mm <= le + 1; mm++) {
            const double bm = b_as[mm];
            bpx[mm] = sx * bm; bpy[mm] = sy * bm; bpz[mm] = sz * bm;
        }
    }
    os_v4_t bbuf[8];
    int k0 = kas0, k1 = kas1;
    if (ns0 - k0 >= 4) {
        os_v4_t vbs[8];
        for (int mm = 0; mm <= le; mm++) vbs[mm] = os_v4_set1(0.0);
        for (; k0 + 4 <= ns0; k0 += 4) {
            md_boys_eval_w4(btbl, le, z, r2, os_v4_load(s0_al + k0), os_v4_load(s0_fc + k0), bbuf);
            for (int mm = 0; mm <= le; mm++) vbs[mm] = os_v4_add(vbs[mm], bbuf[mm]);
        }
        for (int mm = 0; mm <= le; mm++) bs[mm] += os_v4_hsum(vbs[mm]);
    }
    if (ns1 - k1 >= 4) {
        os_v4_t vx[8], vy[8], vzv[8];
        for (int mm = 1; mm <= le + 1; mm++) { vx[mm] = os_v4_set1(0.0); vy[mm] = os_v4_set1(0.0); vzv[mm] = os_v4_set1(0.0); }
        for (; k1 + 4 <= ns1; k1 += 4) {
            const os_v4_t vcx = os_v4_load(s1_cx + k1), vcy = os_v4_load(s1_cy + k1), vcz = os_v4_load(s1_cz + k1);
            md_boys_eval_w4(btbl, le + 1, z, r2, os_v4_load(s1_al + k1), os_v4_load(s1_fc + k1), bbuf);
            for (int mm = 1; mm <= le + 1; mm++) {
                vx[mm] = os_v4_fma(vx[mm], bbuf[mm], vcx);
                vy[mm] = os_v4_fma(vy[mm], bbuf[mm], vcy);
                vzv[mm] = os_v4_fma(vzv[mm], bbuf[mm], vcz);
            }
        }
        for (int mm = 1; mm <= le + 1; mm++) {
            bpx[mm] += os_v4_hsum(vx[mm]); bpy[mm] += os_v4_hsum(vy[mm]); bpz[mm] += os_v4_hsum(vzv[mm]);
        }
    }
    const int rem0 = ns0 - k0, rem1 = ns1 - k1;
    if (rem0 > 0 && rem1 > 0 && rem0 + rem1 <= 4) {
        double al4[4] = { s0_al[k0], s0_al[k0], s1_al[k1], s1_al[k1] };
        double fc4[4] = { 0.0, 0.0, 0.0, 0.0 };
        double ms[4] = { 0.0, 0.0, 0.0, 0.0 }, cx4[4] = { 0.0, 0.0, 0.0, 0.0 };
        double cy4[4] = { 0.0, 0.0, 0.0, 0.0 }, cz4[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < rem0; i++) { al4[i] = s0_al[k0 + i]; fc4[i] = s0_fc[k0 + i]; ms[i] = 1.0; }
        for (int i = 0; i < rem1; i++) {
            al4[rem0 + i] = s1_al[k1 + i]; fc4[rem0 + i] = s1_fc[k1 + i];
            cx4[rem0 + i] = s1_cx[k1 + i]; cy4[rem0 + i] = s1_cy[k1 + i]; cz4[rem0 + i] = s1_cz[k1 + i];
        }
        const os_v4_t vms = os_v4_load(ms), vcx = os_v4_load(cx4), vcy = os_v4_load(cy4), vcz = os_v4_load(cz4);
        md_boys_eval_w4(btbl, le + 1, z, r2, os_v4_load(al4), os_v4_load(fc4), bbuf);
        for (int mm = 0; mm <= le; mm++) bs[mm] += os_v4_hsum(os_v4_mul(bbuf[mm], vms));
        for (int mm = 1; mm <= le + 1; mm++) {
            bpx[mm] += os_v4_hsum(os_v4_mul(bbuf[mm], vcx));
            bpy[mm] += os_v4_hsum(os_v4_mul(bbuf[mm], vcy));
            bpz[mm] += os_v4_hsum(os_v4_mul(bbuf[mm], vcz));
        }
        k0 = ns0; k1 = ns1;
    }
    if (k0 < ns0) {
        os_v2_t b2[8];
        for (; k0 < ns0; k0 += 2) {
            const int nb = (ns0 - k0 >= 2) ? 2 : 1;
            md_boys_eval_w2(btbl, le, z, r2,
                os_v2_set2(s0_al[k0], nb == 2 ? s0_al[k0 + 1] : s0_al[k0]),
                os_v2_set2(s0_fc[k0], nb == 2 ? s0_fc[k0 + 1] : 0.0), b2);
            for (int mm = 0; mm <= le; mm++) bs[mm] += os_v2_hsum(b2[mm]);
        }
    }
    if (k1 < ns1) {
        os_v2_t b2[8];
        for (; k1 < ns1; k1 += 2) {
            const int nb = (ns1 - k1 >= 2) ? 2 : 1;
            const os_v2_t vcx = os_v2_set2(s1_cx[k1], nb == 2 ? s1_cx[k1 + 1] : 0.0);
            const os_v2_t vcy = os_v2_set2(s1_cy[k1], nb == 2 ? s1_cy[k1 + 1] : 0.0);
            const os_v2_t vcz = os_v2_set2(s1_cz[k1], nb == 2 ? s1_cz[k1 + 1] : 0.0);
            md_boys_eval_w2(btbl, le + 1, z, r2,
                os_v2_set2(s1_al[k1], nb == 2 ? s1_al[k1 + 1] : s1_al[k1]),
                os_v2_set2(s1_fc[k1], nb == 2 ? s1_fc[k1 + 1] : 0.0), b2);
            for (int mm = 1; mm <= le + 1; mm++) {
                bpx[mm] += os_v2_hsum(os_v2_mul(b2[mm], vcx));
                bpy[mm] += os_v2_hsum(os_v2_mul(b2[mm], vcy));
                bpz[mm] += os_v2_hsum(os_v2_mul(b2[mm], vcz));
            }
        }
    }
    if (le <= 2) {
        const double p1 = pcx * bpx[1] + pcy * bpy[1] + pcz * bpz[1];
        jh[0] += bs[0] + p1;
        if (le == 0) return;
        const double p2 = pcx * bpx[2] + pcy * bpy[2] + pcz * bpz[2];
        const double t1 = bs[1] + p2;
        jh[1] += pcx * t1 + bpx[1];
        jh[2] += pcy * t1 + bpy[1];
        jh[3] += pcz * t1 + bpz[1];
        if (le == 1) return;
        const double p3 = pcx * bpx[3] + pcy * bpy[3] + pcz * bpz[3];
        const double t2 = bs[2] + p3;
        jh[4] += t1 + pcx * (pcx * t2 + 2.0 * bpx[2]);
        jh[5] += pcx * pcy * t2 + pcy * bpx[2] + pcx * bpy[2];
        jh[6] += pcx * pcz * t2 + pcz * bpx[2] + pcx * bpz[2];
        jh[7] += t1 + pcy * (pcy * t2 + 2.0 * bpy[2]);
        jh[8] += pcy * pcz * t2 + pcz * bpy[2] + pcy * bpz[2];
        jh[9] += t1 + pcz * (pcz * t2 + 2.0 * bpz[2]);
        return;
    }
    if (ns1 > 0) {
        const int l_sp = le + 1;
        os_v4_t rbuf[120];
        for (int mm = 0; mm <= l_sp; mm++)
            bbuf[mm] = os_v4_set4(bs[mm], bpx[mm], bpy[mm], bpz[mm]);
        md_r_eval_w4(s, l_sp, 0, os_v4_set1(pcx), os_v4_set1(pcy), os_v4_set1(pcz), bbuf, rbuf);
        for (int e = 0; e < nh; e++) {
            const uint16_t *restrict row = md_add + e * 84;
            jh[e] += os_v4_lane0(rbuf[e]) + os_v4_lane1(rbuf[row[1]])
                   + os_v4_lane2(rbuf[row[2]]) + os_v4_lane3(rbuf[row[3]]);
        }
    } else {
        os_v2_t b2[8], r2b[84];
        for (int mm = 0; mm <= le; mm++)
            b2[mm] = os_v2_set2(bs[mm], 0.0);
        md_r_eval_w2(s, le, 0, os_v2_set1(pcx), os_v2_set1(pcy), os_v2_set1(pcz), b2, r2b);
        for (int e = 0; e < nh; e++)
            jh[e] += os_v2_lane0(r2b[e]);
    }
}

static inline void md_acc_asym_hi(const gdft_df_stream *s, int le, int lc_min, int lc_max,
    double pcx, double pcy, double pcz, const double *restrict b_as,
    const int k_as[_MD_NLC], double (*restrict sd_fas)[128], int32_t (*restrict sd_coff)[128],
    const double *restrict cc_m, double *restrict jh) {
    const int nh = _MD_OFF[le + 1], ltot = le + lc_max;
    double r_as[455];
    const double inv_r2 = 1.0 / (pcx * pcx + pcy * pcy + pcz * pcz);
    md_r_eval_asym(ltot, pcx, pcy, pcz, inv_r2, b_as[0], r_as);
    const uint16_t *restrict md_add = s->md_add;
    for (int lc = lc_min; lc <= lc_max; lc++) {
        const int ka = k_as[lc];
        if (ka == 0) continue;
        const int nc_c = _MD_CART_N[lc], c_start = _OS_OFF[lc];
        double cas[28];
        const double *restrict fas = sd_fas[lc - 2];
        const int32_t *restrict coff = sd_coff[lc - 2];
        const double w0 = fas[0];
        const double *restrict ck0 = cc_m + coff[0];
        for (int c = 0; c < nc_c; c++) cas[c] = w0 * ck0[c];
        for (int k = 1; k < ka; k++) {
            const double w = fas[k];
            const double *restrict ck = cc_m + coff[k];
            for (int c = 0; c < nc_c; c++) cas[c] += w * ck[c];
        }
        if (le == 0) {
            double sum = cas[0] * r_as[c_start];
            for (int c = 1; c < nc_c; c++) sum += cas[c] * r_as[c_start + c];
            jh[0] += sum;
        } else {
            for (int e = 0; e < nh; e++) {
                const uint16_t *restrict row = md_add + e * 84 + c_start;
                double sum = cas[0] * r_as[row[0]];
                for (int c = 1; c < nc_c; c++) sum += cas[c] * r_as[row[c]];
                jh[e] += sum;
            }
        }
    }
}

static void stream_md_acc_pair(const gdft_df_stream *s, int64_t r, uint8_t pt,
    const double *c_cart_ak, const double *ak_qc, const double *ak_mpc,
    const double *atm_max_qc, const double *lc_max_qc,
    int64_t cnt, double d_tol, double *je_buf) {
    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], swapped = (la < lb);
    const int lhi = swapped ? lb : la, le = la + lb;
    const int nh = _MD_OFF[le + 1], n_e = _OS_OFF[le + 1] - _OS_OFF[lhi];
    const int p_off = swapped ? 8 : 5;
    const int32_t p0 = s->os_p_bnds[r], p1 = s->os_p_bnds[r + 1];
    const double qp = s->pairs[r].q, tol = s->tol;
    const stream_pair_geo_t pg = s->pgeo[r];
    const int64_t natm = s->natm;
    const uint64_t *far_row = (s->marij_ready && pg.bin < _MARIJ_NBINS)
        ? (s->marij_far + (int64_t)pg.atm * natm) : NULL;
    const int bp_sh = pg.bin * _MARIJ_NBINS;
    const stream_md_ap_t *ap_all = (const stream_md_ap_t *)s->md_ap;
    const int32_t *c_off = s->md_c_off;
    const double *pp_q = s->os_pp_q, *pp_rad = s->os_pp_rad;
    const int nlc = s->md_nlc_max;

    for (int64_t m = 0; m < cnt; m++) {
        const double *cc_m = c_cart_ak + m * s->md_c_tot;
        for (int32_t pb = p0; pb < p1; pb += 32) {
            const int32_t pe = (pb + 32 < p1) ? (pb + 32) : p1;
            const int32_t npb = pe - pb;
            double jh_blk[32 * 84];
            memset(jh_blk, 0, (size_t)(npb * nh) * sizeof(double));
            for (int64_t atm_id = 0; atm_id < natm; atm_id++) {
                const double amq = atm_max_qc[atm_id];
                if (qp * amq < d_tol)
                    continue;
                const double *rc = s->env + s->atm[atm_id * 6 + 1];
                const double kx = rc[0], ky = rc[1], kz = rc[2];
                const double dxq = pg.px - kx, dyq = pg.py - ky, dzq = pg.pz - kz;
                const double d2q = dxq * dxq + dyq * dyq + dzq * dzq;
                double dq = -1.0;
                const uint64_t fmask = far_row ? far_row[atm_id] : 0ULL;
                if (far_row && s->md_atm_bmask) {
                    const uint8_t bm = s->md_atm_bmask[atm_id];
                    if (bm && (((uint8_t)(fmask >> bp_sh) & bm) == bm))
                        continue;
                }
                const int32_t *bnds = s->md_atm_lc_bnds + atm_id * _MD_NLC;
                const double *lmq = lc_max_qc + atm_id * _MD_NLC;

                double s0_al[128], s0_fc[128], s0_fas[128];
                double s1_al[128], s1_fc[128], s1_fas[128], s1_cx[128], s1_cy[128], s1_cz[128];
                double lc_mp[_MD_NLC] = { 0 }, lc_rad[_MD_NLC] = { 0 };
                int ns0 = 0, ns1 = 0;
                if (bnds[0] < bnds[1] && qp * lmq[0] >= d_tol) {
                    for (int32_t a = bnds[0]; a < bnds[1] && ns0 < 128; a++) {
                        const stream_md_ap_t ap = ap_all[a];
                        if (qp * ak_qc[ap.ak] < d_tol || qp * ap.qk < tol) continue;
                        if (far_row && ap.bin < _MARIJ_NBINS && ((fmask >> (bp_sh + ap.bin)) & 1ULL)) continue;
                        if (dq < 0.0) dq = sqrt(d2q);
                        if (stream_qqr_skip_d(qp, ak_mpc[ap.ak], 0, dq, pg.ext + ap.ext, d_tol)) continue;
                        const double c0v = cc_m[c_off[ap.ak]];
                        s0_al[ns0] = ap.al;
                        s0_fc[ns0] = ap.fac_md * c0v;
                        s0_fas[ns0] = ap.fac_as * c0v;
                        if (ak_mpc[ap.ak] > lc_mp[0]) lc_mp[0] = ak_mpc[ap.ak];
                        if (ap.ext > lc_rad[0]) lc_rad[0] = ap.ext;
                        ns0++;
                    }
                }
                if (bnds[1] < bnds[2] && qp * lmq[1] >= d_tol) {
                    for (int32_t a = bnds[1]; a < bnds[2] && ns1 < 128; a++) {
                        const stream_md_ap_t ap = ap_all[a];
                        if (qp * ak_qc[ap.ak] < d_tol || qp * ap.qk < tol) continue;
                        if (far_row && ap.bin < _MARIJ_NBINS && ((fmask >> (bp_sh + ap.bin)) & 1ULL)) continue;
                        if (dq < 0.0) dq = sqrt(d2q);
                        if (stream_qqr_skip_d(qp, ak_mpc[ap.ak], 1, dq, pg.ext + ap.ext, d_tol)) continue;
                        const double *cc = cc_m + c_off[ap.ak];
                        s1_al[ns1] = ap.al; s1_fc[ns1] = ap.fac_md; s1_fas[ns1] = ap.fac_as;
                        s1_cx[ns1] = cc[0]; s1_cy[ns1] = cc[1]; s1_cz[ns1] = cc[2];
                        if (ak_mpc[ap.ak] > lc_mp[1]) lc_mp[1] = ak_mpc[ap.ak];
                        if (ap.ext > lc_rad[1]) lc_rad[1] = ap.ext;
                        ns1++;
                    }
                }
                double sd_al[_MD_NLC - 2][128], sd_fc[_MD_NLC - 2][128], sd_fas[_MD_NLC - 2][128];
                int32_t sd_coff[_MD_NLC - 2][128];
                int nsd[_MD_NLC - 2] = { 0 }, any = ns0 | ns1;
                for (int lc = 2; lc < nlc; lc++) {
                    if (bnds[lc] >= bnds[lc + 1] || qp * lmq[lc] < d_tol) continue;
                    int n = 0;
                    double mmp = 0.0, mext = 0.0;
                    for (int32_t a = bnds[lc]; a < bnds[lc + 1] && n < 128; a++) {
                        const stream_md_ap_t ap = ap_all[a];
                        if (qp * ak_qc[ap.ak] < d_tol || qp * ap.qk < tol) continue;
                        if (far_row && ap.bin < _MARIJ_NBINS && ((fmask >> (bp_sh + ap.bin)) & 1ULL)) continue;
                        if (dq < 0.0) dq = sqrt(d2q);
                        if (stream_qqr_skip_d(qp, ak_mpc[ap.ak], lc, dq, pg.ext + ap.ext, d_tol)) continue;
                        sd_al[lc - 2][n] = ap.al;
                        sd_fc[lc - 2][n] = ap.fac_md;
                        sd_fas[lc - 2][n] = ap.fac_as;
                        sd_coff[lc - 2][n] = c_off[ap.ak];
                        if (ak_mpc[ap.ak] > mmp) mmp = ak_mpc[ap.ak];
                        if (ap.ext > mext) mext = ap.ext;
                        n++;
                    }
                    nsd[lc - 2] = n;
                    lc_mp[lc] = mmp;
                    lc_rad[lc] = mext;
                    any |= n;
                }
                if (!any)
                    continue;
                int32_t act_p[32];
                int nact_p = 0;
                for (int32_t p = pb; p < pe; p++)
                    if (pp_q[p] * amq >= d_tol) act_p[nact_p++] = p;
                if (nact_p == 0)
                    continue;
                for (int idx = 0; idx < nact_p; idx++) {
                    const int32_t p = act_p[idx];
                    const double *restrict pp = s->os_pp + (int64_t)p * 12;
                    const double z = pp[0];
                    const double pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
                    const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    double *restrict jh = jh_blk + (int64_t)(p - pb) * nh;
                    const double pqv = pp_q[p], pex = pp_rad[p];
                    int ok_lc[_MD_NLC], k_as[_MD_NLC] = { 0 };
                    int lc_as_max = -1, hi_min = _MD_NLC, hi_max = -1;
                    const int do_as = (z * r2 > _OS_BOYS_TMAX);
                    const double al_cut = do_as ? ((_OS_BOYS_TMAX * z) / (z * r2 - _OS_BOYS_TMAX)) : 1e300;
                    const int hi_start = (le <= 2) ? 3 : 2;
                    ok_lc[0] = (ns0 > 0 && pqv * lmq[0] >= d_tol && !stream_qqr_skip_d(pqv, lc_mp[0], 0, dq, pex + lc_rad[0], d_tol));
                    if (ok_lc[0] && do_as && s0_al[0] >= al_cut) {
                        int ka = 0; while (ka < ns0 && s0_al[ka] >= al_cut) ka++;
                        k_as[0] = ka; lc_as_max = 0;
                    }
                    ok_lc[1] = (ns1 > 0 && pqv * lmq[1] >= d_tol && !stream_qqr_skip_d(pqv, lc_mp[1], 1, dq, pex + lc_rad[1], d_tol));
                    if (ok_lc[1] && do_as && s1_al[0] >= al_cut) {
                        int ka = 0; while (ka < ns1 && s1_al[ka] >= al_cut) ka++;
                        k_as[1] = ka; lc_as_max = 1;
                    }
                    for (int lc = 2; lc < nlc; lc++) {
                        const int n = nsd[lc - 2];
                        if (n == 0 || pqv * lmq[lc] < d_tol || stream_qqr_skip_d(pqv, lc_mp[lc], lc, dq, pex + lc_rad[lc], d_tol)) {
                            ok_lc[lc] = 0;
                            continue;
                        }
                        ok_lc[lc] = 1;
                        if (do_as && sd_al[lc - 2][0] >= al_cut) {
                            int ka = 0; while (ka < n && sd_al[lc - 2][ka] >= al_cut) ka++;
                            k_as[lc] = ka; lc_as_max = lc;
                            if (lc >= hi_start) {
                                if (lc < hi_min) hi_min = lc;
                                hi_max = lc;
                            }
                        }
                    }
                    double b_as[14];
                    if (lc_as_max >= 0) {
                        const int ltot = le + lc_as_max;
                        const double inv_r = 1.0 / sqrt(r2), inv_r2 = inv_r * inv_r;
                        double bm = 0.5 * sqrt(_MARIJ_PI) * inv_r / sqrt(z);
                        b_as[0] = bm;
                        for (int m = 1; m <= ltot; m++) {
                            bm *= -(double)(2 * m - 1) * inv_r2;
                            b_as[m] = bm;
                        }
                    }
                    const int n0 = ok_lc[0] ? ns0 : 0, n1 = ok_lc[1] ? ns1 : 0;
                    if (n0 > 0 || n1 > 0)
                        md_acc_sp_prim(s, le, z, pcx, pcy, pcz, r2,
                            s0_al, s0_fc, s0_fas, n0, k_as[0],
                            s1_al, s1_fc, s1_fas, s1_cx, s1_cy, s1_cz, n1, k_as[1], b_as, jh);
                    if (le <= 2 && ok_lc[2])
                        md_acc_d_prim(s, le, z, pcx, pcy, pcz, r2,
                            sd_al[0], sd_fc[0], sd_fas[0], sd_coff[0], nsd[0], k_as[2], b_as, cc_m, jh);
                    if (hi_max >= hi_start)
                        md_acc_asym_hi(s, le, hi_min, hi_max, pcx, pcy, pcz, b_as, k_as, sd_fas, sd_coff, cc_m, jh);
                    for (int lc = hi_start; lc < nlc; lc++) {
                        if (!ok_lc[lc]) continue;
                        const int rem = nsd[lc - 2] - k_as[lc];
                        if (rem > 0)
                            md_acc_dfg_prim(s, le, lc, z, pcx, pcy, pcz, r2,
                                sd_al[lc - 2] + k_as[lc], sd_fc[lc - 2] + k_as[lc], sd_coff[lc - 2] + k_as[lc], rem, cc_m, jh);
                    }
                }
            }
            for (int32_t p = pb; p < pe; p++) {
                const double *restrict pp = s->os_pp + (int64_t)p * 12;
                md_jh2je_add(lhi, le, pp[p_off], pp[p_off + 1], pp[p_off + 2], 0.5 * pp[1], pp[11],
                    jh_blk + (int64_t)(p - pb) * nh, je_buf + m * n_e);
            }
        }
    }
}
void gdft_3c_stream_acc(const gdft_blas *blas, const void *stream, const double *proj, int64_t cnt, double *coul, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    (void)blas;
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const int64_t natm = s->natm;
    int *atm = s->atm, *bas = s->bas;
    double *env = s->env;
    const int64_t nbas = s->nbas;
    const double tol = s->tol, d_tol = tol * s->cfg.dtol_fac, max_qp = s->max_qp;

    memset(coul, 0, (size_t)(cnt * nn) * sizeof(double));
    const gdft_mark mk = gdft_arena_mark();
    double *w_all = NULL;
    if (s->marij_ready) {
        const int64_t nb_tot = s->marij_ncells * _MARIJ_NBINS;
        w_all = gdft_take((size_t)(cnt * nb_tot * _MARIJ_NCOMP) * sizeof(double));
        marij_stream_acc(s, proj, cnt, w_all, nthreads);
    }

    stream_acc_aux_t *aord = gdft_take((size_t)naxsh * sizeof(stream_acc_aux_t));
    double *ak_qc = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(double));
    double *ak_mpc = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(double));
    double *atm_max_qc = gdft_take((size_t)(natm > 0 ? natm : 1) * sizeof(double));
    double *lc_max_qc = gdft_take((size_t)(natm * _MD_NLC > 0 ? natm * _MD_NLC : 1) * sizeof(double));
    if (!aord || !ak_qc || !ak_mpc || !atm_max_qc || !lc_max_qc) {
        gdft_arena_free(mk);
        return;
    }
    memset(ak_qc, 0, (size_t)(naxsh > 0 ? naxsh : 1) * sizeof(double));
    memset(ak_mpc, 0, (size_t)(naxsh > 0 ? naxsh : 1) * sizeof(double));
    memset(atm_max_qc, 0, (size_t)(natm > 0 ? natm : 1) * sizeof(double));
    memset(lc_max_qc, 0, (size_t)(natm * _MD_NLC > 0 ? natm * _MD_NLC : 1) * sizeof(double));

    int64_t na = 0;
    for (int64_t ak = 0; ak < naxsh; ak++) {
        const stream_aux_t ax = s->aux[ak];
        double cmax = 0.0;
        for (int64_t m = 0; m < cnt; m++) {
            const double *pv = proj + m * naux + ax.k0;
            for (int64_t c = 0; c < ax.nk; c++) {
                const double av = fabs(pv[c]);
                if (av > cmax) cmax = av;
            }
        }
        const double qc = ax.qk * cmax;
        ak_qc[ak] = qc;
        ak_mpc[ak] = ax.mp_q * cmax;
        if (s->os_ready && s->os_a_type[ak] < _MD_NLC) {
            const int32_t at = s->os_a_type[ak];
            if (qc > atm_max_qc[ax.atm]) atm_max_qc[ax.atm] = qc;
            if (qc > lc_max_qc[ax.atm * _MD_NLC + at]) lc_max_qc[ax.atm * _MD_NLC + at] = qc;
        }
        if (cmax > 0.0 && max_qp * qc >= d_tol && max_qp * ax.qk >= tol) {
            aord[na++] = (stream_acc_aux_t) {
                qc, ax.qk, ax.mp_q * cmax, ax.x, ax.y, ax.z, ax.ext, ax.sh, ax.k0, ax.nk, ax.l, ax.atm, ax.bin, (int32_t)ak
            };
        }
    }
    if (na > 1)
        qsort(aord, (size_t)na, sizeof(stream_acc_aux_t), cmp_stream_acc_aux);
    const double max_qc = na > 0 ? aord[0].qc : 0.0;
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;

    double *c_cart_ak = NULL;
    if (s->os_ready && na > 0) {
        const int64_t ctot = s->md_c_tot > 0 ? s->md_c_tot : 1;
        c_cart_ak = gdft_take((size_t)(cnt * ctot) * sizeof(double));
        if (!c_cart_ak) {
            gdft_arena_free(mk);
            return;
        }
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const uint8_t at = s->os_a_type[ak];
            if (at >= _MD_NLC) continue;
            const int32_t coff = s->md_c_off[ak];
            for (int64_t m = 0; m < cnt; m++)
                os_s2c_k(proj + m * naux + s->aux[ak].k0, (int)at, s->os_is_sph, c_cart_ak + m * ctot + coff);
        }
    }

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
        double *tot = scr(6, cnt * max * max);
        double *je_buf = scr(7, cnt * 74);
#pragma omp for schedule(dynamic, 16)
        for (int64_t r = 0; r < nact; r++) {
            const pair3c_t p = s->pairs[r];
            const double qp = p.q;
            const stream_pair_geo_t pg = s->pgeo[r];
            const int do_marij = (w_all != NULL && pg.mp_off >= 0);
            const int do_stream = (na > 0 && qp * max_qc >= d_tol && qp * s->max_qk_stream >= tol);
            if (!do_marij && !do_stream)
                continue;
            const int64_t i = p.i, j = p.j, i0 = p.i0, j0 = p.j0, ni = p.ni, nj = p.nj, nij = ni * nj;
            memset(tot, 0, (size_t)(cnt * nij) * sizeof(double));

            if (do_marij) {
                const double *restrict pm = s->marij_pmoms + pg.mp_off * _MARIJ_NCOMP;
                const int64_t cidx = (int64_t)pg.atm * _MARIJ_NBINS + pg.bin;
                const int64_t nb_tot = s->marij_ncells * _MARIJ_NBINS;
                for (int64_t m = 0; m < cnt; m++) {
                    const double *restrict wm = w_all + (m * nb_tot + cidx) * _MARIJ_NCOMP;
                    double *restrict tm = tot + m * nij;
                    for (int64_t t = 0; t < nij; t++) {
                        const double *restrict pmt = pm + t * _MARIJ_NCOMP;
                        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                        for (int c = 0; c < _MARIJ_NCOMP; c++) sum += pmt[c] * wm[c];
                        tm[t] += sum;
                    }
                }
            }

            if (do_stream) {
                const uint64_t *far_row = (s->marij_ready && pg.bin < _MARIJ_NBINS)
                    ? (s->marij_far + (int64_t)pg.atm * natm) : NULL;
                const int bp_sh = pg.bin * _MARIJ_NBINS;
                const uint8_t pt = s->os_ready ? s->os_p_type[r] : 255;
                if (pt <= 15) {
                    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt];
                    const int lhi = (la < lb) ? lb : la;
                    const int n_e = _OS_OFF[la + lb + 1] - _OS_OFF[lhi];
                    memset(je_buf, 0, (size_t)(cnt * n_e) * sizeof(double));
                    stream_md_acc_pair(s, r, pt, c_cart_ak, ak_qc, ak_mpc, atm_max_qc, lc_max_qc, cnt, d_tol, je_buf);
                    stream_acc_hrr_add(s, pt, s->os_p_bnds[r], s->os_p_bnds[r + 1], je_buf, cnt, nij, tot);
                    if (s->md_ncint > 0) {
                        for (int64_t idx = 0; idx < s->md_ncint; idx++) {
                            const int32_t aki = s->md_cint_ak[idx];
                            const stream_aux_t ax = s->aux[aki];
                            if (qp * ak_qc[aki] < d_tol || qp * ax.qk < tol) continue;
                            if (far_row && ax.bin < _MARIJ_NBINS
                                && ((far_row[ax.atm] >> (bp_sh + ax.bin)) & 1ULL)) continue;
                            if (stream_qqr_skip(qp, ak_mpc[aki], ax.l,
                                    pg.px - ax.x, pg.py - ax.y, pg.pz - ax.z, pg.ext + ax.ext, d_tol))
                                continue;
                            int shs[3] = { (int)j, (int)i, (int)ax.sh };
                            if (!INTG(fn3, blk, shs, env, opt, work)) continue;
                            for (int64_t m = 0; m < cnt; m++) {
                                const double *restrict pv = proj + m * naux + ax.k0;
                                double *restrict tm = tot + m * nij;
                                for (int64_t c = 0; c < ax.nk; c++) {
                                    const double pc = pv[c];
                                    const double *restrict cb = blk + c * nij;
#pragma omp simd
                                    for (int64_t t = 0; t < nij; t++) tm[t] += cb[t] * pc;
                                }
                            }
                        }
                    }
                } else {
                    for (int64_t a = 0; a < na; a++) {
                        if (qp * aord[a].qc < d_tol) break;
                        if (qp * aord[a].qk < tol) continue;
                        if (far_row && aord[a].bin < _MARIJ_NBINS
                            && ((far_row[aord[a].atm] >> (bp_sh + aord[a].bin)) & 1ULL)) continue;
                        if (stream_qqr_skip(qp, aord[a].mp_c, aord[a].l,
                                pg.px - aord[a].x, pg.py - aord[a].y, pg.pz - aord[a].z, pg.ext + aord[a].ext, d_tol))
                            continue;
                        int shs[3] = { (int)j, (int)i, aord[a].sh };
                        if (!INTG(fn3, blk, shs, env, opt, work)) continue;
                        const int64_t nk = aord[a].nk, k0 = aord[a].k0;
                        for (int64_t m = 0; m < cnt; m++) {
                            const double *restrict pv = proj + m * naux + k0;
                            double *restrict tm = tot + m * nij;
                            for (int64_t c = 0; c < nk; c++) {
                                const double pc = pv[c];
                                const double *restrict cb = blk + c * nij;
#pragma omp simd
                                for (int64_t t = 0; t < nij; t++) tm[t] += cb[t] * pc;
                            }
                        }
                    }
                }
            }

            for (int64_t m = 0; m < cnt; m++) {
                double *cm = coul + m * nn;
                const double *tm = tot + m * nij;
                if (i != j) {
                    for (int64_t a = 0; a < ni; a++) {
                        for (int64_t b = 0; b < nj; b++) {
                            const double v = tm[a * nj + b];
                            cm[(i0 + a) * n + (j0 + b)] = v;
                            cm[(j0 + b) * n + (i0 + a)] = v;
                        }
                    }
                } else {
                    for (int64_t a = 0; a < ni; a++)
                        for (int64_t b = 0; b < ni; b++)
                            cm[(i0 + a) * n + (i0 + b)] = tm[a * ni + b];
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void dens_pair_max(const double *dens, const int64_t *offs, int64_t nshell, int64_t n, double *out,
    int64_t nthreads) {
    (void)nthreads;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t i = 0; i < nshell; i++)
            for (int64_t j = 0; j < nshell; j++) {
                double peak = 0.0;
                for (int64_t a = offs[i]; a < offs[i + 1]; a++) {
                    const double *restrict row = dens + a * n;
                    GDFT_SIMD_GCC(omp simd reduction(max : peak))
                    for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                        const double v = fabs(row[b]);
                        peak = v > peak ? v : peak;
                    }
                }
                out[i * nshell + j] = peak;
            }
    }
}

static inline void grad_3c_dot(const double *restrict blk, const double *restrict loc, int64_t size,
    double *restrict orb, double *restrict aux_acc) {
    const double *restrict v0 = blk;
    const double *restrict v1 = blk + size;
    const double *restrict v2 = blk + 2 * size;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
#pragma omp simd reduction(+ : t0, t1, t2)
    for (int64_t t = 0; t < size; t++) {
        const double lv = loc[t];
        t0 += v0[t] * lv;
        t1 += v1[t] * lv;
        t2 += v2[t] * lv;
    }
    orb[0] += t0;
    orb[1] += t1;
    orb[2] += t2;
    aux_acc[0] -= 2.0 * t0;
    aux_acc[1] -= 2.0 * t1;
    aux_acc[2] -= 2.0 * t2;
}

/* Dense symmetric weight contraction wts[P][mu][nu]: per-auxiliary-shell sequential lower-triangle
 * weight scan eliminates global strided wt_qpair and shares one wts gather across (i, j) and (j, i). */
static void grad_3c_wts(int64_t fn, int64_t opt, int64_t wsize, const int64_t *offs,
    int64_t h0, int64_t norb, int64_t ax0, int64_t naxsh, int64_t axao,
    const double *wts, int64_t nao, const double *schwarz, double tol,
    double *parts, int64_t wid_pad, double *aux_rows, int64_t max, TABLES, int64_t nthreads) {
    const int64_t nn = nao * nao, npairs = norb * (norb + 1) / 2;
    double max_schw = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double s = schwarz[i * norb + j];
            if (s > max_schw)
                max_schw = s;
        }
    const gdft_mark gmk = gdft_arena_mark();
    braket_t *aux_ord = gdft_take((size_t)naxsh * sizeof(braket_t));
    for (int64_t k = 0; k < naxsh; k++)
        aux_ord[k] = (braket_t) { (double)(offs[ax0 + k + 1] - offs[ax0 + k]), (int32_t)k, 0 };
    qsort(aux_ord, (size_t)naxsh, sizeof(braket_t), cmp_braket);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + (size_t)THREAD_ID() * (size_t)wid_pad;
        double *blk = scr(1, 3 * max * max * max);
        double *loc_ji = scr(2, max * max * max);
        double *loc_ij = scr(7, max * max * max);
        double *work = scr(3, wsize);
        double *wmax = scr(8, npairs);
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const int64_t k = aux_ord[ak].i;
            const int64_t sk = ax0 + k;
            const int64_t k0 = offs[sk] - axao;
            const int64_t nk = offs[sk + 1] - offs[sk];
            memset(wmax, 0, (size_t)npairs * sizeof(double));
            /* Sequential lower-triangle scan of wts[k0..k0+nk] into L1-resident wmax[tri(i, j)]. */
            for (int64_t c = 0; c < nk; c++) {
                const double *restrict wc = wts + (k0 + c) * nn;
                for (int64_t i = 0; i < norb; i++) {
                    const int64_t i0 = offs[h0 + i], i1 = offs[h0 + i + 1];
                    double *restrict wrow = wmax + i * (i + 1) / 2;
                    for (int64_t a = i0; a < i1; a++) {
                        const double *restrict row = wc + a * nao;
                        for (int64_t j = 0; j <= i; j++) {
                            const int64_t j0 = offs[h0 + j], j1 = offs[h0 + j + 1];
                            double pk = wrow[j];
                            GDFT_SIMD_GCC(omp simd reduction(max : pk))
                            for (int64_t b = j0; b < j1; b++) {
                                const double av = fabs(row[b]);
                                pk = av > pk ? av : pk;
                            }
                            wrow[j] = pk;
                        }
                    }
                }
            }
            double k_peak = 0.0;
            for (int64_t p = 0; p < npairs; p++)
                if (wmax[p] > k_peak)
                    k_peak = wmax[p];
            double aux_acc[3] = { 0.0, 0.0, 0.0 };
            if (k_peak * max_schw < tol) {
                for (int axis = 0; axis < 3; axis++)
                    aux_rows[3 * k + axis] = 0.0;
                continue;
            }
            for (int64_t i = 0; i < norb; i++) {
                const int64_t i0 = offs[h0 + i], ni = offs[h0 + i + 1] - i0;
                const double *restrict wrow = wmax + i * (i + 1) / 2;
                const double *restrict srow = schwarz + i * norb;
                for (int64_t j = 0; j <= i; j++) {
                    if (srow[j] * wrow[j] < tol)
                        continue;
                    const int64_t j0 = offs[h0 + j], nj = offs[h0 + j + 1] - j0;
                    const int64_t nij = ni * nj, size = nij * nk;
                    if (i == j) {
                        int shs[3] = { (int)(h0 + i), (int)(h0 + i), (int)sk };
                        if (INTG(fn, blk, shs, env, opt, work)) {
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict wc = wts + (k0 + c) * nn;
                                double *restrict dst_c = loc_ji + c * nij;
                                for (int64_t a = 0; a < ni; a++) {
                                    const double *restrict src = wc + (i0 + a) * nao + i0;
                                    double *restrict dst = dst_c + a * ni;
                                    for (int64_t b = 0; b < ni; b++)
                                        dst[b] = src[b];
                                }
                            }
                            grad_3c_dot(blk, loc_ji, size, mine + 3 * i, aux_acc);
                        }
                    } else {
                        int gathered = 0;
                        int shs_ji[3] = { (int)(h0 + j), (int)(h0 + i), (int)sk };
                        if (INTG(fn, blk, shs_ji, env, opt, work)) {
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict wc = wts + (k0 + c) * nn;
                                double *restrict dst_c = loc_ji + c * nij;
                                for (int64_t a = 0; a < ni; a++) {
                                    const double *restrict src = wc + (i0 + a) * nao + j0;
                                    double *restrict dst = dst_c + a * nj;
                                    for (int64_t b = 0; b < nj; b++)
                                        dst[b] = src[b];
                                }
                            }
                            gathered = 1;
                            grad_3c_dot(blk, loc_ji, size, mine + 3 * j, aux_acc);
                        }
                        int shs_ij[3] = { (int)(h0 + i), (int)(h0 + j), (int)sk };
                        if (INTG(fn, blk, shs_ij, env, opt, work)) {
                            const double *use_ij = loc_ij;
                            if (gathered) {
                                if (ni == 1 || nj == 1) {
                                    use_ij = loc_ji;
                                } else {
                                    for (int64_t c = 0; c < nk; c++) {
                                        const double *restrict src_c = loc_ji + c * nij;
                                        double *restrict dst_c = loc_ij + c * nij;
                                        for (int64_t a = 0; a < ni; a++)
                                            for (int64_t b = 0; b < nj; b++)
                                                dst_c[b * ni + a] = src_c[a * nj + b];
                                    }
                                }
                            } else {
                                for (int64_t c = 0; c < nk; c++) {
                                    const double *restrict wc = wts + (k0 + c) * nn;
                                    double *restrict dst_c = loc_ij + c * nij;
                                    for (int64_t b = 0; b < nj; b++) {
                                        const double *restrict src = wc + (j0 + b) * nao + i0;
                                        double *restrict dst = dst_c + b * ni;
                                        for (int64_t a = 0; a < ni; a++)
                                            dst[a] = src[a];
                                    }
                                }
                            }
                            grad_3c_dot(blk, use_ij, size, mine + 3 * i, aux_acc);
                        }
                    }
                }
            }
            for (int axis = 0; axis < 3; axis++)
                aux_rows[3 * k + axis] = aux_acc[axis];
        }
    }
    gdft_arena_free(gmk);
}

/* Separable weight contraction coeff[P] * dens[mu][nu] with Schwarz * max|D_ij| * max|coeff_P| screening. */
static void grad_3c_sep(int64_t fn, int64_t opt, int64_t wsize, const int64_t *offs,
    int64_t h0, int64_t norb, int64_t ax0, int64_t naxsh, int64_t axao,
    const double *coeff, const double *dens, int64_t nao, const double *schwarz, double tol,
    double *parts, int64_t wid_pad, double *aux_rows, int64_t max, TABLES, int64_t nthreads) {
    const gdft_mark smk = gdft_arena_mark();
    double *maxs = gdft_take((size_t)(norb * norb) * sizeof(double));
    double *qaux = gdft_take((size_t)naxsh * sizeof(double));
    braket_t *aux_ord = gdft_take((size_t)naxsh * sizeof(braket_t));
    dens_pair_max(dens, offs + h0, norb, nao, maxs, nthreads);
    double max_aux = 0.0;
    for (int64_t k = 0; k < naxsh; k++) {
        double bound = 0.0;
        for (int64_t c = offs[ax0 + k]; c < offs[ax0 + k + 1]; c++) {
            const double v = fabs(coeff[c - axao]);
            bound = v > bound ? v : bound;
        }
        qaux[k] = bound;
        if (bound > max_aux)
            max_aux = bound;
        aux_ord[k] = (braket_t) { (double)(offs[ax0 + k + 1] - offs[ax0 + k]) * bound, (int32_t)k, 0 };
    }
    qsort(aux_ord, (size_t)naxsh, sizeof(braket_t), cmp_braket);
    pair3c_t *ord = gdft_take((size_t)(norb * norb) * sizeof(pair3c_t));
    int64_t nact = 0, dpack_len = 0;
    for (int64_t i = 0; i < norb; i++) {
        const int64_t i0 = offs[h0 + i], ni = offs[h0 + i + 1] - i0;
        for (int64_t j = 0; j < norb; j++) {
            const double a = maxs[i * norb + j], b = maxs[j * norb + i];
            const double q = schwarz[i * norb + j] * (a > b ? a : b);
            if (q * max_aux >= tol) {
                const int64_t j0 = offs[h0 + j], nj = offs[h0 + j + 1] - j0;
                ord[nact++] = (pair3c_t) { q, 0, (int32_t)i, (int32_t)j, (int32_t)i0, (int32_t)j0, (int32_t)ni, (int32_t)nj };
                dpack_len += ni * nj;
            }
        }
    }
    qsort(ord, (size_t)nact, sizeof(pair3c_t), cmp_pair3c);
    double *dpack = gdft_take((size_t)(dpack_len > 0 ? dpack_len : 1) * sizeof(double));
    int64_t doff = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int64_t i0 = ord[r].i0, j0 = ord[r].j0, ni = ord[r].ni, nj = ord[r].nj;
        ord[r].row_off = doff;
        double *restrict dst = dpack + doff;
        for (int64_t b = 0; b < nj; b++) {
            const double *restrict src = dens + (j0 + b) * nao + i0;
            for (int64_t a = 0; a < ni; a++)
                dst[b * ni + a] = src[a];
        }
        doff += ni * nj;
    }
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + (size_t)THREAD_ID() * (size_t)wid_pad;
        double *blk = scr(1, 3 * max * max * max);
        double *work = scr(3, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const int64_t k = aux_ord[ak].i;
            const double qk = qaux[k];
            const int64_t sk = ax0 + k;
            const int64_t k0 = offs[sk] - axao;
            const int64_t nk = offs[sk + 1] - offs[sk];
            double aux_acc[3] = { 0.0, 0.0, 0.0 };
            int shs[3] = { 0, 0, (int)sk };
            for (int64_t r = 0; r < nact; r++) {
                if (ord[r].q * qk < tol)
                    break;
                const int64_t i = ord[r].i, j = ord[r].j;
                const int64_t nij = (int64_t)ord[r].ni * (int64_t)ord[r].nj;
                shs[0] = (int)(h0 + i), shs[1] = (int)(h0 + j);
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                const double *restrict dblk = dpack + ord[r].row_off;
                const int64_t size = nij * nk;
                const double *restrict v0 = blk, *restrict v1 = blk + size, *restrict v2 = blk + 2 * size;
                double t0 = 0.0, t1 = 0.0, t2 = 0.0;
                for (int64_t c = 0; c < nk; c++) {
                    const double scl = coeff[k0 + c];
                    if (scl == 0.0)
                        continue;
                    const double *restrict p0 = v0 + c * nij;
                    const double *restrict p1 = v1 + c * nij;
                    const double *restrict p2 = v2 + c * nij;
                    double c0 = 0.0, c1 = 0.0, c2 = 0.0;
#pragma omp simd reduction(+ : c0, c1, c2)
                    for (int64_t t = 0; t < nij; t++) {
                        const double dv = dblk[t];
                        c0 += p0[t] * dv;
                        c1 += p1[t] * dv;
                        c2 += p2[t] * dv;
                    }
                    t0 += scl * c0;
                    t1 += scl * c1;
                    t2 += scl * c2;
                }
                mine[3 * i + 0] += t0;
                mine[3 * i + 1] += t1;
                mine[3 * i + 2] += t2;
                aux_acc[0] -= 2.0 * t0;
                aux_acc[1] -= 2.0 * t1;
                aux_acc[2] -= 2.0 * t2;
            }
            for (int axis = 0; axis < 3; axis++)
                aux_rows[3 * k + axis] = aux_acc[axis];
        }
    }
    gdft_arena_free(smk);
}

/* Contract derivative three-center integrals (d mu nu|P) over orbital shell pairs.
 *
 * Weights are either dense, weights[P][mu][nu] symmetric in mu nu, or separable, coefficients[P] density[mu][nu].
 * The auxiliary derivative follows from translational invariance, (mu nu|dP) = -(d mu nu|P) - (mu d nu|P), so one
 * pass over int3c2e_ip1 yields both the orbital rows and the auxiliary rows.
 * orbital_rows: (orbital shells, 3); auxiliary_rows: (auxiliary shells, 3). */
void gdft_3c_grad(int64_t fn, int64_t opt, int64_t wsize, const int64_t *offs,
    const int64_t *ao_sh, const int64_t *aux_sh, const double *wts,
    const double *coeff, const double *dens, int64_t nao, const double *schwarz,
    double tol, double *orb_rows, double *aux_rows, TABLES,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nao", nao);
    const int64_t max = max_sh(offs, nbas);
    const int64_t h0 = ao_sh[0], norb = ao_sh[1] - h0;
    const int64_t ax0 = aux_sh[0], naxsh = aux_sh[1] - ax0;
    const int64_t axao = offs[ax0];
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
    const int64_t wid = 3 * norb, wid_pad = gdft_pad_dbl(wid);
    double *parts = dscr_zero(0, nth * wid_pad);
    if (wts)
        grad_3c_wts(fn, opt, wsize, offs, h0, norb, ax0, naxsh, axao, wts, nao, schwarz, tol,
            parts, wid_pad, aux_rows, max, atm, natm, bas, nbas, env, nth);
    else
        grad_3c_sep(fn, opt, wsize, offs, h0, norb, ax0, naxsh, axao, coeff, dens, nao, schwarz, tol,
            parts, wid_pad, aux_rows, max, atm, natm, bas, nbas, env, nth);
    for (int64_t t = 0; t < wid; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < nth; thr++)
            tot += parts[(size_t)thr * (size_t)wid_pad + t];
        orb_rows[t] = tot;
    }
}

int64_t gdft_query_work(int64_t fn, int64_t ctrs, TABLES) {
    int64_t max = 0;
    for (int64_t s = 0; s < nbas; s++) {
        int shs[4] = { 0, 0, 0, 0 };
        for (int64_t c = 0; c < ctrs; c++)
            shs[c] = (int)s;
        const int64_t required = INTG(fn, NULL, shs, env, 0, NULL);
        if (required > max)
            max = required;
    }
    return max;
}

/* Maurer-Lambrecht-Flaig-Ochsenfeld (JCP 136, 144107, 2012) shell-pair centroids and QQR extents. */
void gdft_shell_extents(const int *atm, int64_t natm, const int *bas, int64_t nbas, const double *env,
    double tol, double *ctr, double *ext) {
    (void)natm;
    const double log_inv = tol > 0.0 && tol < 1.0 ? -log(tol) : 23.025850929940457;
    for (int64_t i = 0; i < nbas; i++) {
        const int *bi = bas + i * 8;
        const double *ri = env + atm[bi[0] * 6 + 1];
        const int npi = bi[2];
        const double *ei = env + bi[5];
        double amin_i = ei[0];
        for (int p = 1; p < npi; p++)
            if (ei[p] < amin_i)
                amin_i = ei[p];
        for (int64_t j = 0; j < nbas; j++) {
            const int *bj = bas + j * 8;
            const double *rj = env + atm[bj[0] * 6 + 1];
            const int npj = bj[2];
            const double *ej = env + bj[5];
            double amin_j = ej[0];
            for (int q = 1; q < npj; q++)
                if (ej[q] < amin_j)
                    amin_j = ej[q];
            const double zeta = amin_i + amin_j;
            const double inv_z = zeta > 0.0 ? 1.0 / zeta : 0.0;
            const int64_t idx = i * nbas + j;
            if (ctr) {
                ctr[3 * idx + 0] = (amin_i * ri[0] + amin_j * rj[0]) * inv_z;
                ctr[3 * idx + 1] = (amin_i * ri[1] + amin_j * rj[1]) * inv_z;
                ctr[3 * idx + 2] = (amin_i * ri[2] + amin_j * rj[2]) * inv_z;
            }
            if (ext) {
                const double r2 = 2.0 * log_inv * inv_z;
                ext[idx] = r2 > 0.0 ? sqrt(r2) : 0.0;
            }
        }
    }
}

int gdft_eri_df_reconstruct(const void *blas, const double *facs, int64_t nfit, int64_t nao, int64_t i0, int64_t ni,
    int64_t j0, int64_t nj, int64_t k0, int64_t nk, int64_t l0, int64_t nl, double *out) {
    GDFT_SPAN_FN("ints");
    if (!blas || !facs || !out || nfit < 0 || nao <= 0)
        return -1;
    if (i0 < 0 || ni < 0 || i0 + ni > nao || j0 < 0 || nj < 0 || j0 + nj > nao
        || k0 < 0 || nk < 0 || k0 + nk > nao || l0 < 0 || nl < 0 || l0 + nl > nao)
        return -1;
    const int64_t m_ij = ni * nj;
    const int64_t n_kl = nk * nl;
    if (m_ij == 0 || n_kl == 0)
        return 0;
    if (nfit == 0) {
        memset(out, 0, (size_t)m_ij * (size_t)n_kl * sizeof(double));
        return 0;
    }
    const gdft_blas *bl = (const gdft_blas *)blas;
    if (!bl->dgemm)
        return -1;
    const int64_t nn = nao * nao;
    if (i0 == 0 && ni == nao && j0 == 0 && nj == nao && k0 == 0 && nk == nao && l0 == 0 && nl == nao) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nn, nn, nfit, 1.0, facs, nn, facs, nn, 0.0, out, nn);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *a = gdft_take((size_t)nfit * (size_t)m_ij * sizeof(double));
    double *b = gdft_take((size_t)nfit * (size_t)n_kl * sizeof(double));
    if (!a || !b) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t p = 0; p < nfit; p++) {
        const double *fp = facs + (size_t)p * (size_t)nn;
        double *ap = a + (size_t)p * (size_t)m_ij;
        for (int64_t i = 0; i < ni; i++)
            memcpy(ap + (size_t)i * (size_t)nj, fp + (size_t)(i0 + i) * (size_t)nao + (size_t)j0,
                (size_t)nj * sizeof(double));
        double *bp = b + (size_t)p * (size_t)n_kl;
        for (int64_t k = 0; k < nk; k++)
            memcpy(bp + (size_t)k * (size_t)nl, fp + (size_t)(k0 + k) * (size_t)nao + (size_t)l0,
                (size_t)nl * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_ij, n_kl, nfit, 1.0, a, m_ij, b, n_kl, 0.0, out, n_kl);
    gdft_arena_free(mk);
    return 0;
}
