#include "shells.h"
#include "gdft_parallel.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include "gdft/gdft_fmm.h"
#include "cint3c_tbl.h"
#include <math.h>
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
    const int sym1 = herm && comp == 1 && rows == cols;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(0, comp * max * max), *work = scr(1, wsize);
        if (sym1) {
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
        } else {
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

/* Four-center derivative integrals contracted with densities. */

/* Schwarz factors and the dense four-center repulsion tensor. */

void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t nshell, TABLES,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nshell", nshell);
    const int64_t max = max_sh(offs, nbas);
    const int64_t nth = (nthreads > 1 && npairs >= 64) ? nthreads : 1;
#pragma omp parallel num_threads(nth) if (nth > 1)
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
#pragma omp parallel num_threads(nth) if (nth > 1)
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

/* Streaming Direct-RI-J descriptor with bounded sparse-pair high-L cache + on-the-fly streaming.
 * Active orbital shell pairs are packed into a compact O(N) basis-pair vector of length tot_nij.
 * The highest-cost auxiliary shells (sorted by nprim*(l+1)*(l+2)) are cached up to _STREAM_CACHE_BYTES
 * (256 MiB) for BLAS dgemm contraction; all remaining (cheap s/p) shells stream on the fly with
 * Schwarz + density/coefficient early-exit screening. Memory stays strictly O(N_aux + N_pairs) + 256 MiB. */
enum { _STREAM_CACHE_BYTES = 256u << 20 };

void *gdft_big_alloc(size_t bytes);
void gdft_big_free(void *mem);

enum {
    _MARIJ_LP = 8,
    _MARIJ_LAUX_MAX = 4,
    _MARIJ_LMAX = _MARIJ_LP + _MARIJ_LAUX_MAX,
    _MARIJ_NCOMP = (_MARIJ_LP + 1) * (_MARIJ_LP + 1),
    _MARIJ_MAX_ACOMP = (_MARIJ_LAUX_MAX + 1) * (_MARIJ_LAUX_MAX + 1),
    _MARIJ_NBINS = 8,
    _MARIJ_MAX_TERMS = 512
};

static const double _MARIJ_CELL_H = 2.5;
static const double _MARIJ_PBIN_EDGE[_MARIJ_NBINS - 1] = { 2.0, 3.0, 4.1, 5.4, 7.0, 9.2, 13.0 };
/* Aux bins: 0..2 = s/p (by sqrt(inv_a)), 3..4 = d, 5 = f, 6 = g, 7 = always near. */
static const double _MARIJ_SP_EDGE[3] = { 0.9, 1.8, 4.5 };
static const double _MARIJ_D_EDGE[2] = { 1.1, 4.5 };
/* Binomial-scaled multipole separation factor ws(l_k) = 2.2 * C(LP + l_k, l_k)^(1/(LP+1)) for LP = 8. */
static const double _MARIJ_WS_L[5] = { 2.50, 3.10, 3.65, 4.20, 4.75 };
static const double _MARIJ_OVLP_MAX = 4.8;
static const double _MARIJ_MP_FAC = 1.45;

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
    double qk, mp_q, x, y, z, ext;
    int32_t sh, k0, nk, c_row, l, atm, bin;
    int64_t mp_off;
} stream_aux_t;

typedef struct {
    double px, py, pz, ext;
    int32_t atm, bin; /* atm holds spatial cell index in [0..marij_ncells) once initialized */
    int64_t mp_off;
} stream_pair_geo_t;

typedef struct {
    int64_t fn3, w3, norb, nbas, natm, n, naux, max_sh, nact, naxsh, tot_nij;
    int64_t nax_cache, naux_cache;
    double tol, max_qp, max_qk_stream;
    int *atm, *bas;
    double *env;
    int64_t *offs;
    pair3c_t *pairs; /* row_off stores compact offset into [0..tot_nij) */
    stream_pair_geo_t *pgeo; /* QQR centroid, extent, and MARIJ spatial cell + bin per active pair */
    stream_aux_t *aux; /* [0..nax_cache-1] cached, [nax_cache..naxsh-1] streamed */
    double *cache; /* (naux_cache, tot_nij) sparse-pair 3c cache, or NULL */
    int marij_ready, marij_laux, marij_nacomp;
    int64_t marij_ncells, marij_np_mp, marij_na_mp;
    double *marij_cxyz;       /* (marij_ncells, 3) spatial cell centers */
    uint64_t *marij_far;      /* (marij_ncells, natm) bitmask: bit (bp * _MARIJ_NBINS + ba) */
    double *marij_pmoms;      /* (marij_np_mp, _MARIJ_NCOMP) */
    double *marij_amoms;      /* (marij_na_mp, marij_nacomp) */
    int64_t *marij_cp_bnds;   /* (marij_ncells + 1) CSR offsets of active pairs per cell */
    int32_t *marij_cp_idx;    /* active pair indices grouped by cell */
    void *opt;
    void (*opt_del)(void **);
} gdft_df_stream;

typedef struct {
    double qd, q, px, py, pz, ext;
    int64_t d_off;
    int32_t i, j, nij, atm, bin;
} stream_proj_pair_t;

typedef struct {
    double qc, qk, mp_c, x, y, z, ext;
    int32_t sh, k0, nk, l, atm, bin;
} stream_acc_aux_t;

static const double _STREAM_QQR_DFACT[6] = { 2.0, 6.0, 30.0, 210.0, 1890.0, 20790.0 };
static const double _STREAM_QQR_EXT_FAC = 2.0;
static const double _STREAM_DTOL_FAC = 1e-2;

static inline double stream_sh_amin(const int *bas, const double *env, int64_t sh) {
    const int *b = bas + sh * 8;
    const int nprim = b[2];
    const double *e = env + b[5];
    double amin = e[0];
    for (int p = 1; p < nprim; p++)
        if (e[p] < amin)
            amin = e[p];
    return amin > 0.0 ? amin : 1.0;
}

static inline double stream_sh_amax(const int *bas, const double *env, int64_t sh) {
    const int *b = bas + sh * 8;
    const int nprim = b[2];
    const double *e = env + b[5];
    double amax = e[0];
    for (int p = 1; p < nprim; p++)
        if (e[p] > amax)
            amax = e[p];
    return amax > 0.0 ? amax : 1.0;
}

static inline int stream_qqr_skip(double q_val, double mp_val, int l,
    double dx, double dy, double dz, double r_sum, double d_tol) {
    if (l < 0 || l > 5)
        return 0;
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r_thr = r_sum + 1.0;
    if (r2 <= r_thr * r_thr)
        return 0;
    const double d = sqrt(r2) - r_sum;
    const double inv_d = 1.0 / d;
    double dec = inv_d;
    for (int ll = 0; ll < l; ll++)
        dec *= inv_d;
    return (q_val * mp_val * dec < d_tol);
}

static inline int marij_is_far(const gdft_df_stream *s, int32_t c_pair, int32_t bp, int32_t a_aux, int32_t ba) {
    if (!s->marij_ready)
        return 0;
    const uint64_t m = s->marij_far[(int64_t)c_pair * s->natm + (int64_t)a_aux];
    return (int)((m >> (bp * _MARIJ_NBINS + ba)) & 1ULL);
}

static inline int32_t marij_extent_bin(double r, const double *edges) {
    for (int32_t b = 0; b < _MARIJ_NBINS - 1; b++)
        if (r <= edges[b])
            return b;
    return _MARIJ_NBINS - 1;
}

static int cmp_marij_cell_key(const void *a, const void *b) {
    const int64_t ka = ((const marij_cell_key_t *)a)->key;
    const int64_t kb = ((const marij_cell_key_t *)b)->key;
    return (ka > kb) - (ka < kb);
}

static int marij_build_opoly(int lmax, marij_term_t *terms) {
    enum { D = _MARIJ_LP + 1 };
    double ore[D][D][D][D];
    double oim[D][D][D][D];
    memset(ore, 0, sizeof(ore));
    memset(oim, 0, sizeof(oim));
    ore[0][0][0][0] = 1.0;
    for (int l = 0; l < lmax; l++) {
        const double f = -0.5 / (double)(l + 1);
        for (int t = 0; t <= l; t++) {
            for (int u = 0; u <= l - t; u++) {
                const double re = ore[l][l][t][u];
                const double im = oim[l][l][t][u];
                if (re == 0.0 && im == 0.0)
                    continue;
                ore[l + 1][l + 1][t + 1][u] += f * re;
                oim[l + 1][l + 1][t + 1][u] += f * im;
                ore[l + 1][l + 1][t][u + 1] -= f * im;
                oim[l + 1][l + 1][t][u + 1] += f * re;
            }
        }
        for (int m = 0; m <= l; m++) {
            const double inv_den = 1.0 / (double)((l + 1) * (l + 1) - m * m);
            const double c1 = (double)(2 * l + 1) * inv_den;
            for (int t = 0; t <= l; t++) {
                for (int u = 0; u <= l - t; u++) {
                    const double re = ore[l][m][t][u];
                    const double im = oim[l][m][t][u];
                    if (re != 0.0 || im != 0.0) {
                        ore[l + 1][m][t][u] += c1 * re;
                        oim[l + 1][m][t][u] += c1 * im;
                    }
                }
            }
            if (l > 0 && m <= l - 1) {
                for (int t = 0; t <= l - 1; t++) {
                    for (int u = 0; u <= l - 1 - t; u++) {
                        const double re = ore[l - 1][m][t][u];
                        const double im = oim[l - 1][m][t][u];
                        if (re != 0.0 || im != 0.0) {
                            ore[l + 1][m][t + 2][u] -= inv_den * re;
                            oim[l + 1][m][t + 2][u] -= inv_den * im;
                            ore[l + 1][m][t][u + 2] -= inv_den * re;
                            oim[l + 1][m][t][u + 2] -= inv_den * im;
                            ore[l + 1][m][t][u] -= inv_den * re;
                            oim[l + 1][m][t][u] -= inv_den * im;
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
                    const double re = ore[l][m][t][u];
                    const double im = oim[l][m][t][u];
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
                    double *restrict dst_m = out + (a_idx * pr.nj + b_idx) * _MARIJ_NCOMP;
                    memset(dst_m, 0, (size_t)_MARIJ_NCOMP * sizeof(double));
                    if (is_sphi) {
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
    double tbls[3 * (_MARIJ_LAUX_MAX + 1) * 5];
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

static void marij_init(gdft_df_stream *s, int64_t nthreads) {
    const int64_t natm = s->natm, nact = s->nact, nax_c = s->nax_cache, naxsh = s->naxsh;
    if (natm <= 1 || nact == 0 || nax_c >= naxsh)
        return;

    const gdft_mark mk = gdft_arena_mark();
    /* Expansion centers [0..natm-1] are exact atom centers (zero shift for intra-atom pairs);
     * centers [natm..ncells-1] are 3D spatial cells for inter-atom pairs. */
    double pmin[3] = { s->pgeo[0].px, s->pgeo[0].py, s->pgeo[0].pz };
    for (int64_t r = 1; r < nact; r++) {
        if (s->pgeo[r].px < pmin[0]) pmin[0] = s->pgeo[r].px;
        if (s->pgeo[r].py < pmin[1]) pmin[1] = s->pgeo[r].py;
        if (s->pgeo[r].pz < pmin[2]) pmin[2] = s->pgeo[r].pz;
    }
    const double inv_h = 1.0 / _MARIJ_CELL_H;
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
        return;
    }
    for (int64_t a = 0; a < natm; a++) {
        const double *ra = s->env + s->atm[a * 6 + 1];
        cxyz[3 * a + 0] = ra[0];
        cxyz[3 * a + 1] = ra[1];
        cxyz[3 * a + 2] = ra[2];
    }
    {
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
    }

    double *max_iz = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_sh_p = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_ce = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_rmp = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    double *max_ia = gdft_take((size_t)(natm * _MARIJ_NBINS) * sizeof(double));
    uint8_t *has_p = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    uint8_t *has_a = gdft_take((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    memset(max_iz, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    memset(max_sh_p, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    memset(max_ce, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    memset(max_rmp, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(double));
    memset(max_ia, 0, (size_t)(natm * _MARIJ_NBINS) * sizeof(double));
    memset(has_p, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    memset(has_a, 0, (size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));

    for (int64_t r = 0; r < nact; r++) {
        const pair3c_t pr = s->pairs[r];
        const int *bi = s->bas + (int64_t)pr.i * 8, *bj = s->bas + (int64_t)pr.j * 8;
        const int li = bi[1], lj = bj[1];
        const int32_t cid = s->pgeo[r].atm;
        const double *rc = cxyz + 3 * (int64_t)cid;
        const double *ri = s->env + s->atm[bi[0] * 6 + 1];
        const double *rj = s->env + s->atm[bj[0] * 6 + 1];
        const double ai_min = stream_sh_amin(s->bas, s->env, pr.i), aj_min = stream_sh_amin(s->bas, s->env, pr.j);
        const double ai_max = stream_sh_amax(s->bas, s->env, pr.i), aj_max = stream_sh_amax(s->bas, s->env, pr.j);
        /* Exact maximum shift from cell center over all primitive product centers P_pq in [R_i, R_j]. */
        const double f1 = ai_min / (ai_min + aj_max), f2 = ai_max / (ai_max + aj_min);
        const double p1x = f1 * ri[0] + (1.0 - f1) * rj[0] - rc[0];
        const double p1y = f1 * ri[1] + (1.0 - f1) * rj[1] - rc[1];
        const double p1z = f1 * ri[2] + (1.0 - f1) * rj[2] - rc[2];
        const double p2x = f2 * ri[0] + (1.0 - f2) * rj[0] - rc[0];
        const double p2y = f2 * ri[1] + (1.0 - f2) * rj[1] - rc[1];
        const double p2z = f2 * ri[2] + (1.0 - f2) * rj[2] - rc[2];
        const double d1 = p1x * p1x + p1y * p1y + p1z * p1z;
        const double d2 = p2x * p2x + p2y * p2y + p2z * p2z;
        const double shift = sqrt(d1 > d2 ? d1 : d2);
        int32_t bin = _MARIJ_NBINS - 1;
        if (li <= _MARIJ_LAUX_MAX && lj <= _MARIJ_LAUX_MAX) {
            const double inv_z = 1.0 / (ai_min + aj_min);
            const double s_iz = sqrt(inv_z);
            const double c_eff = _MARIJ_OVLP_MAX;
            const double r_mp = shift + _MARIJ_MP_FAC * s_iz;
            const double r_key = shift + c_eff * s_iz;
            bin = marij_extent_bin(r_key, _MARIJ_PBIN_EDGE);
            if (bin < _MARIJ_NBINS - 1) {
                const int64_t idx = (int64_t)cid * _MARIJ_NBINS + bin;
                has_p[idx] = 1;
                if (inv_z > max_iz[idx]) max_iz[idx] = inv_z;
                if (shift > max_sh_p[idx]) max_sh_p[idx] = shift;
                if (c_eff > max_ce[idx]) max_ce[idx] = c_eff;
                if (r_mp > max_rmp[idx]) max_rmp[idx] = r_mp;
            }
        }
        s->pgeo[r].bin = bin;
        s->pgeo[r].mp_off = -1;
    }

    uint8_t *max_la = gdft_take((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    memset(max_la, 0, (size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    int laux_max = 0;
    for (int64_t ak = nax_c; ak < naxsh; ak++) {
        const int64_t sh = s->aux[ak].sh;
        const int *bk = s->bas + sh * 8;
        const int lk = bk[1];
        const int32_t a_aux = bk[0];
        int32_t bin = _MARIJ_NBINS - 1;
        if (lk <= _MARIJ_LAUX_MAX) {
            const double inv_a = 1.0 / stream_sh_amin(s->bas, s->env, sh);
            const double s_ia = sqrt(inv_a);
            if (lk <= 1) {
                for (int32_t k = 0; k < 3; k++) {
                    if (s_ia <= _MARIJ_SP_EDGE[k]) {
                        bin = k;
                        break;
                    }
                }
            } else if (lk == 2) {
                for (int32_t k = 0; k < 2; k++) {
                    if (s_ia <= _MARIJ_D_EDGE[k]) {
                        bin = 3 + k;
                        break;
                    }
                }
            } else if (lk == 3 && s_ia <= 4.5) {
                bin = 5;
            } else if (lk == 4 && s_ia <= 4.5) {
                bin = 6;
            }
            if (bin < _MARIJ_NBINS - 1) {
                const int64_t idx = (int64_t)a_aux * _MARIJ_NBINS + bin;
                has_a[idx] = 1;
                if (inv_a > max_ia[idx])
                    max_ia[idx] = inv_a;
                if ((uint8_t)lk > max_la[idx])
                    max_la[idx] = (uint8_t)lk;
                if (lk > laux_max)
                    laux_max = lk;
            }
        }
        s->aux[ak].atm = a_aux;
        s->aux[ak].bin = bin;
        s->aux[ak].mp_off = -1;
    }

    uint64_t *far = calloc((size_t)(ncells * natm), sizeof(uint64_t));
    uint8_t *p_used = gdft_take((size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    uint8_t *a_used = gdft_take((size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));
    if (!far) {
        free(cxyz);
        gdft_arena_free(mk);
        return;
    }
    memset(p_used, 0, (size_t)(ncells * _MARIJ_NBINS) * sizeof(uint8_t));
    memset(a_used, 0, (size_t)(natm * _MARIJ_NBINS) * sizeof(uint8_t));

    int64_t nfar_bits = 0;
    for (int64_t c = 0; c < ncells; c++) {
        const double *rc = cxyz + 3 * c;
        for (int64_t b = 0; b < natm; b++) {
            const double *rb = s->env + s->atm[b * 6 + 1];
            const double dx = rb[0] - rc[0], dy = rb[1] - rc[1], dz = rb[2] - rc[2];
            const double dist = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < 1e-6)
                continue;
            uint64_t mask = 0;
            for (int bp = 0; bp < _MARIJ_NBINS - 1; bp++) {
                const int64_t pidx = c * _MARIJ_NBINS + bp;
                if (!has_p[pidx])
                    continue;
                const double iz = max_iz[pidx], sh = max_sh_p[pidx], ce = max_ce[pidx], rmp0 = max_rmp[pidx];
                if (dist <= _MARIJ_WS_L[0] * rmp0)
                    continue;
                for (int ba = 0; ba < _MARIJ_NBINS - 1; ba++) {
                    const int64_t aidx = b * _MARIJ_NBINS + ba;
                    if (!has_a[aidx])
                        continue;
                    if (dist > _MARIJ_WS_L[max_la[aidx]] * rmp0 && dist > sh + ce * sqrt(iz + max_ia[aidx])) {
                        mask |= (1ULL << (bp * _MARIJ_NBINS + ba));
                        p_used[pidx] = 1;
                        a_used[aidx] = 1;
                        nfar_bits++;
                    }
                }
            }
            far[c * natm + b] = mask;
        }
    }
    if (nfar_bits == 0) {
        free(cxyz);
        free(far);
        gdft_arena_free(mk);
        return;
    }

    int64_t np_mp = 0, np_pairs_used = 0;
    for (int64_t r = 0; r < nact; r++) {
        const int32_t c = s->pgeo[r].atm, bp = s->pgeo[r].bin;
        if (bp < _MARIJ_NBINS - 1 && p_used[(int64_t)c * _MARIJ_NBINS + bp]) {
            s->pgeo[r].mp_off = np_mp;
            np_mp += (int64_t)s->pairs[r].ni * (int64_t)s->pairs[r].nj;
            np_pairs_used++;
        }
    }
    int64_t na_mp = 0;
    for (int64_t ak = nax_c; ak < naxsh; ak++) {
        const int32_t b = s->aux[ak].atm, ba = s->aux[ak].bin;
        if (ba < _MARIJ_NBINS - 1 && a_used[(int64_t)b * _MARIJ_NBINS + ba]) {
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
        gdft_big_free(pmoms);
        free(amoms);
        free(cp_bnds);
        free(cp_idx);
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

    marij_term_t terms[_MARIJ_MAX_TERMS];
    const int nterms = marij_build_opoly(_MARIJ_LP, terms);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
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
        for (int64_t ak = nax_c; ak < naxsh; ak++) {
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
    s->marij_pmoms = pmoms;
    s->marij_amoms = amoms;
    s->marij_cp_bnds = cp_bnds;
    s->marij_cp_idx = cp_idx;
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
    gdft_big_free(s->cache);
    gdft_big_free(s->marij_pmoms);
    free(s->marij_amoms);
    free(s->marij_cxyz);
    free(s->marij_far);
    free(s->marij_cp_bnds);
    free(s->marij_cp_idx);
    free(s->atm);
    free(s->bas);
    free(s->env);
    free(s->offs);
    free(s->pairs);
    free(s->pgeo);
    free(s->aux);
    free(s);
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
    if (s->cache)
        bytes += (size_t)s->naux_cache * (size_t)s->tot_nij * sizeof(double);
    if (s->marij_pmoms)
        bytes += (size_t)s->marij_np_mp * (size_t)_MARIJ_NCOMP * sizeof(double);
    return bytes;
}

void gdft_3c_stream_fill_cache(void *stream, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    gdft_df_stream *s = (gdft_df_stream *)stream;
    if (!s || s->tot_nij <= 0)
        return;
    if (s->nax_cache > 0 && !s->cache) {
        const size_t bytes = (size_t)s->naux_cache * (size_t)s->tot_nij * sizeof(double);
        s->cache = gdft_big_alloc(bytes);
        if (!s->cache) {
            s->nax_cache = 0;
            s->naux_cache = 0;
            double max_qk_st = 0.0;
            for (int64_t a = 0; a < s->naxsh; a++)
                if (s->aux[a].qk > max_qk_st)
                    max_qk_st = s->aux[a].qk;
            s->max_qk_stream = max_qk_st;
        } else {
            const int64_t nax_c = s->nax_cache, nact = s->nact, tot_nij = s->tot_nij;
            const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
            const double tol = s->tol, max_qp = s->max_qp;
            int *atm = s->atm, *bas = s->bas;
            const int64_t natm = s->natm, nbas = s->nbas;
            double *env = s->env;
            const int64_t nth = nthreads > 1 ? nthreads : 1;

#pragma omp parallel num_threads(nth)
            {
                GDFT_SPAN_WORK("ints");
                double *blk = scr(4, max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(dynamic, 1)
                for (int64_t ak = 0; ak < nax_c; ak++) {
                    const stream_aux_t ax = s->aux[ak];
                    double *restrict kbase = s->cache + (size_t)ax.c_row * (size_t)tot_nij;
                    memset(kbase, 0, (size_t)ax.nk * (size_t)tot_nij * sizeof(double));
                    if (nact == 0 || max_qp * ax.qk < tol)
                        continue;
                    const int k = (int)ax.sh;
                    const int64_t nk = ax.nk;
                    for (int64_t r = 0; r < nact; r++) {
                        const pair3c_t p = s->pairs[r];
                        if (p.q * ax.qk < tol)
                            continue;
                        int shs[3] = { p.j, p.i, k };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                        const int64_t nij = (int64_t)p.ni * (int64_t)p.nj;
                        const int64_t poff = p.row_off;
                        if (nij == 1) {
                            for (int64_t c = 0; c < nk; c++)
                                kbase[(size_t)c * (size_t)tot_nij + (size_t)poff] = blk[c];
                        } else {
                            for (int64_t c = 0; c < nk; c++)
                                memcpy(kbase + (size_t)c * (size_t)tot_nij + (size_t)poff,
                                    blk + c * nij, (size_t)nij * sizeof(double));
                        }
                    }
                }
            }
        }
    }
    if (!s->marij_ready && s->nax_cache < s->naxsh)
        marij_init(s, nthreads);
}

void *gdft_3c_stream_new(int64_t fn3, int64_t w3, const int64_t *offs, int64_t norb,
    const int64_t *sh0, const int64_t *sh1, int64_t npairs, const double *qpair,
    const double *qaux, double tol, const int *atm, int64_t natm, const int *bas,
    int64_t nbas, const double *env, int64_t env_len) {
    gdft_df_stream *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    const int64_t n = offs[norb], naux = offs[nbas] - n, naxsh = nbas - norb;
    s->fn3 = fn3;
    s->w3 = w3;
    s->norb = norb;
    s->nbas = nbas;
    s->natm = natm;
    s->n = n;
    s->naux = naux;
    s->naxsh = naxsh;
    s->tol = tol;
    s->max_sh = max_sh(offs, nbas);
    s->atm = malloc((size_t)(natm * 6) * sizeof(int));
    s->bas = malloc((size_t)(nbas * 8) * sizeof(int));
    s->env = malloc((size_t)env_len * sizeof(double));
    s->offs = malloc((size_t)(nbas + 1) * sizeof(int64_t));
    s->aux = malloc((size_t)naxsh * sizeof(stream_aux_t));
    if (!s->atm || !s->bas || !s->env || !s->offs || !s->aux) {
        gdft_3c_stream_free(s);
        return NULL;
    }
    memcpy(s->atm, atm, (size_t)(natm * 6) * sizeof(int));
    memcpy(s->bas, bas, (size_t)(nbas * 8) * sizeof(int));
    memcpy(s->env, env, (size_t)env_len * sizeof(double));
    memcpy(s->offs, offs, (size_t)(nbas + 1) * sizeof(int64_t));

    /* Sort auxiliary shells by descending cost per basis function: nprim * (l+1) * (l+2),
     * so high-angular-momentum (g/f/d) shells fill the bounded sparse cache first. */
    const gdft_mark mk = gdft_arena_mark();
    braket_t *aux_ord = gdft_take((size_t)naxsh * sizeof(braket_t));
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
            qk, mp_q, rk[0], rk[1], rk[2], _STREAM_QQR_EXT_FAC / sqrt(amin),
            (int32_t)sh, (int32_t)(offs[sh] - n), nk, -1, (int32_t)l_eff, atm_k, _MARIJ_NBINS - 1, -1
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
            px, py, pz, _STREAM_QQR_EXT_FAC * sqrt(inv_z) + 0.5 * rab,
            bas[si * 8 + 0], _MARIJ_NBINS - 1, -1
        };
    }
    s->tot_nij = tot_nij;

    /* Partition auxiliary shells into cached prefix (<= _STREAM_CACHE_BYTES) and streamed suffix. */
    int64_t nax_c = 0, naux_c = 0;
    if (tot_nij > 0) {
        const int64_t max_rows = (int64_t)((size_t)_STREAM_CACHE_BYTES / ((size_t)tot_nij * sizeof(double)));
        for (int64_t a = 0; a < naxsh; a++) {
            if (naux_c + s->aux[a].nk > max_rows)
                break;
            s->aux[a].c_row = (int32_t)naux_c;
            naux_c += s->aux[a].nk;
            nax_c++;
        }
    }
    s->nax_cache = nax_c;
    s->naux_cache = naux_c;
    double max_qk_st = 0.0;
    for (int64_t a = nax_c; a < naxsh; a++)
        if (s->aux[a].qk > max_qk_st)
            max_qk_st = s->aux[a].qk;
    s->max_qk_stream = max_qk_st;
    return s;
}

static void marij_stream_proj(const gdft_df_stream *s, const double *dpack_full, int64_t cnt,
    double *proj, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t natm = s->natm, ncells = s->marij_ncells, naux = s->naux, tot_nij = s->tot_nij;
    const int64_t nax_c = s->cache ? s->nax_cache : 0, naxsh = s->naxsh;
    const int laux = s->marij_laux, nacomp = s->marij_nacomp;
    const int64_t nb_p = ncells * _MARIJ_NBINS, nb_a = natm * _MARIJ_NBINS;
    const gdft_mark mk = gdft_arena_mark();
    double *q_all = gdft_take((size_t)(cnt * nb_p * _MARIJ_NCOMP) * sizeof(double));
    double *v_all = gdft_take((size_t)(cnt * nb_a * nacomp) * sizeof(double));
    memset(q_all, 0, (size_t)(cnt * nb_p * _MARIJ_NCOMP) * sizeof(double));
    memset(v_all, 0, (size_t)(cnt * nb_a * nacomp) * sizeof(double));

    const int64_t nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < ncells; c++) {
            const int64_t p0 = s->marij_cp_bnds[c], p1 = s->marij_cp_bnds[c + 1];
            for (int64_t idx = p0; idx < p1; idx++) {
                const int64_t r = s->marij_cp_idx[idx];
                const pair3c_t pr = s->pairs[r];
                const int64_t nij = (int64_t)pr.ni * (int64_t)pr.nj;
                const int64_t poff = pr.row_off;
                const int64_t moff = s->pgeo[r].mp_off;
                const int64_t bkt = c * _MARIJ_NBINS + s->pgeo[r].bin;
                const double *restrict pm = s->marij_pmoms + moff * _MARIJ_NCOMP;
                for (int64_t m = 0; m < cnt; m++) {
                    const double *restrict dp = dpack_full + m * tot_nij + poff;
                    double *restrict qb = q_all + (m * nb_p + bkt) * _MARIJ_NCOMP;
                    for (int64_t t = 0; t < nij; t++) {
                        const double dv = dp[t];
                        if (dv == 0.0)
                            continue;
                        const double *restrict pmt = pm + t * _MARIJ_NCOMP;
#pragma omp simd
                        for (int k = 0; k < _MARIJ_NCOMP; k++)
                            qb[k] += dv * pmt[k];
                    }
                }
            }
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < natm; b++) {
            const double *rb = s->env + s->atm[b * 6 + 1];
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double v_tmp[_MARIJ_MAX_ACOMP];
            for (int64_t c = 0; c < ncells; c++) {
                const uint64_t mask = s->marij_far[c * natm + b];
                if (!mask)
                    continue;
                const double *rc = s->marij_cxyz + 3 * c;
                marij_eval_irr(_MARIJ_LP + laux, rb[0] - rc[0], rb[1] - rc[1], rb[2] - rc[2], mre, mim);
                for (int bp = 0; bp < _MARIJ_NBINS - 1; bp++) {
                    const uint64_t ba_mask = (mask >> (bp * _MARIJ_NBINS)) & ((1ULL << _MARIJ_NBINS) - 1ULL);
                    if (!ba_mask)
                        continue;
                    const int64_t bkt_c = c * _MARIJ_NBINS + bp;
                    for (int64_t m = 0; m < cnt; m++) {
                        const double *restrict qc = q_all + (m * nb_p + bkt_c) * _MARIJ_NCOMP;
                        marij_m2l_proj_one(qc, mre, mim, laux, v_tmp);
                        for (int ba = 0; ba < _MARIJ_NBINS - 1; ba++) {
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
#pragma omp for schedule(static)
        for (int64_t ak = nax_c; ak < naxsh; ak++) {
            const stream_aux_t ax = s->aux[ak];
            if (ax.mp_off < 0)
                continue;
            const int64_t bkt_b = (int64_t)ax.atm * _MARIJ_NBINS + ax.bin;
            const double *restrict am = s->marij_amoms + ax.mp_off * nacomp;
            for (int64_t m = 0; m < cnt; m++) {
                const double *restrict vb = v_all + (m * nb_a + bkt_b) * nacomp;
                double *restrict pm = proj + m * naux + ax.k0;
                for (int64_t c = 0; c < ax.nk; c++) {
                    const double *restrict amc = am + c * nacomp;
                    double sum = 0.0;
                    for (int u = 0; u < nacomp; u++)
                        sum += amc[u] * vb[u];
                    pm[c] += sum;
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void marij_stream_acc(const gdft_df_stream *s, const double *proj, int64_t cnt,
    double *w_all, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t natm = s->natm, ncells = s->marij_ncells, naux = s->naux;
    const int64_t nax_c = s->cache ? s->nax_cache : 0, naxsh = s->naxsh;
    const int laux = s->marij_laux, nacomp = s->marij_nacomp;
    const int64_t nb_p = ncells * _MARIJ_NBINS, nb_a = natm * _MARIJ_NBINS;
    const gdft_mark mk = gdft_arena_mark();
    double *c_all = gdft_take((size_t)(cnt * nb_a * nacomp) * sizeof(double));
    memset(c_all, 0, (size_t)(cnt * nb_a * nacomp) * sizeof(double));
    memset(w_all, 0, (size_t)(cnt * nb_p * _MARIJ_NCOMP) * sizeof(double));

    for (int64_t ak = nax_c; ak < naxsh; ak++) {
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
                const double *restrict amc = am + c * nacomp;
                for (int u = 0; u < nacomp; u++)
                    cb[u] += pv * amc[u];
            }
        }
    }

    const int64_t nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < ncells; c++) {
            const double *rc = s->marij_cxyz + 3 * c;
            double mre[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double mim[(_MARIJ_LMAX + 1) * (_MARIJ_LMAX + 1)];
            double c_sum[_MARIJ_MAX_ACOMP];
            for (int64_t b = 0; b < natm; b++) {
                const uint64_t mask = s->marij_far[c * natm + b];
                if (!mask)
                    continue;
                const double *rb = s->env + s->atm[b * 6 + 1];
                marij_eval_irr(_MARIJ_LP + laux, rb[0] - rc[0], rb[1] - rc[1], rb[2] - rc[2], mre, mim);
                for (int bp = 0; bp < _MARIJ_NBINS - 1; bp++) {
                    const uint64_t ba_mask = (mask >> (bp * _MARIJ_NBINS)) & ((1ULL << _MARIJ_NBINS) - 1ULL);
                    if (!ba_mask)
                        continue;
                    const int64_t bkt_c = c * _MARIJ_NBINS + bp;
                    for (int64_t m = 0; m < cnt; m++) {
                        memset(c_sum, 0, (size_t)nacomp * sizeof(double));
                        for (int ba = 0; ba < _MARIJ_NBINS - 1; ba++) {
                            if (!((ba_mask >> ba) & 1ULL))
                                continue;
                            const double *restrict cb = c_all + (m * nb_a + b * _MARIJ_NBINS + ba) * nacomp;
                            for (int u = 0; u < nacomp; u++)
                                c_sum[u] += cb[u];
                        }
                        double *restrict wc = w_all + (m * nb_p + bkt_c) * _MARIJ_NCOMP;
                        marij_m2l_acc_one(c_sum, mre, mim, laux, wc);
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
}

void gdft_3c_stream_proj(const gdft_blas *blas, const void *stream, const double *dens, int64_t cnt, double *proj, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t tot_nij = s->tot_nij, nax_c = s->cache ? s->nax_cache : 0, naux_c = s->cache ? s->naux_cache : 0;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const double tol = s->tol, d_tol = tol * _STREAM_DTOL_FAC, max_qk_st = s->max_qk_stream;
    int *atm = s->atm, *bas = s->bas;
    const int64_t natm = s->natm, nbas = s->nbas;
    double *env = s->env;
    memset(proj, 0, (size_t)(cnt * naux) * sizeof(double));
    if (nact == 0 || naxsh == 0 || cnt <= 0)
        return;

    const gdft_mark mk = gdft_arena_mark();
    double *dpack_full = gdft_take((size_t)(cnt * tot_nij) * sizeof(double));
    const int need_stream = (nax_c < naxsh);
    stream_proj_pair_t *pord = need_stream ? gdft_take((size_t)nact * sizeof(stream_proj_pair_t)) : NULL;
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
                        if (av > dmax)
                            dmax = av;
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
                        if (av > dmax)
                            dmax = av;
                    }
                }
            }
        }
        if (need_stream && dmax > 0.0 && p.q * dmax * max_qk_st >= d_tol) {
            const stream_pair_geo_t g = s->pgeo[r];
            pord[np++] = (stream_proj_pair_t) {
                p.q * dmax, p.q, g.px, g.py, g.pz, g.ext, poff, (int32_t)i, (int32_t)j, (int32_t)nij, g.atm, g.bin
            };
        }
    }

    if (naux_c > 0) {
        double *proj_c = gdft_take((size_t)(cnt * naux_c) * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, naux_c, tot_nij, 1.0,
            dpack_full, tot_nij, s->cache, tot_nij, 0.0, proj_c, naux_c);
        for (int64_t m = 0; m < cnt; m++) {
            const double *pm = proj_c + m * naux_c;
            double *outm = proj + m * naux;
            for (int64_t ak = 0; ak < nax_c; ak++) {
                const stream_aux_t ax = s->aux[ak];
                memcpy(outm + ax.k0, pm + ax.c_row, (size_t)ax.nk * sizeof(double));
            }
        }
    }

    if (need_stream && s->marij_ready)
        marij_stream_proj(s, dpack_full, cnt, proj, nthreads);

    if (need_stream && np > 0) {
        qsort(pord, (size_t)np, sizeof(stream_proj_pair_t), cmp_stream_proj_pair);
        const double max_qd = pord[0].qd;
        const int64_t nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel num_threads(nth)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = scr(4, max * max * max), *work = scr(5, wsize);
            double *acc = scr(6, cnt * max);
#pragma omp for schedule(dynamic, 1)
            for (int64_t ak = nax_c; ak < naxsh; ak++) {
                const stream_aux_t ax = s->aux[ak];
                const double qk = ax.qk;
                if (max_qd * qk < d_tol || s->max_qp * qk < tol)
                    continue;
                const int64_t k = ax.sh, k0 = ax.k0, nk = ax.nk;
                memset(acc, 0, (size_t)(cnt * nk) * sizeof(double));
                if (cnt == 1) {
                    for (int64_t r = 0; r < np; r++) {
                        if (pord[r].qd * qk < d_tol)
                            break;
                        if (pord[r].q * qk < tol)
                            continue;
                        if (marij_is_far(s, pord[r].atm, pord[r].bin, ax.atm, ax.bin))
                            continue;
                        if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                                pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                            continue;
                        int shs[3] = { pord[r].j, pord[r].i, (int)k };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                        const double *restrict dp = dpack_full + pord[r].d_off;
                        const int64_t nij = pord[r].nij;
                        if (nij == 1) {
                            const double dv = dp[0];
                            for (int64_t c = 0; c < nk; c++)
                                acc[c] += blk[c] * dv;
                        } else {
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict cb = blk + c * nij;
                                double sum = 0.0;
                                for (int64_t t = 0; t < nij; t++)
                                    sum += cb[t] * dp[t];
                                acc[c] += sum;
                            }
                        }
                    }
                    double *restrict outk = proj + k0;
                    for (int64_t c = 0; c < nk; c++)
                        outk[c] += acc[c];
                } else {
                    for (int64_t r = 0; r < np; r++) {
                        if (pord[r].qd * qk < d_tol)
                            break;
                        if (pord[r].q * qk < tol)
                            continue;
                        if (marij_is_far(s, pord[r].atm, pord[r].bin, ax.atm, ax.bin))
                            continue;
                        if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                                pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                            continue;
                        int shs[3] = { pord[r].j, pord[r].i, (int)k };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                        const int64_t nij = pord[r].nij;
                        const int64_t poff = pord[r].d_off;
                        for (int64_t m = 0; m < cnt; m++) {
                            const double *restrict dpm = dpack_full + m * tot_nij + poff;
                            double *restrict accm = acc + m * nk;
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict cb = blk + c * nij;
                                double sum = 0.0;
                                for (int64_t t = 0; t < nij; t++)
                                    sum += cb[t] * dpm[t];
                                accm[c] += sum;
                            }
                        }
                    }
                    for (int64_t m = 0; m < cnt; m++) {
                        double *restrict outk = proj + m * naux + k0;
                        const double *restrict accm = acc + m * nk;
                        for (int64_t c = 0; c < nk; c++)
                            outk[c] += accm[c];
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
}

void gdft_3c_stream_acc(const gdft_blas *blas, const void *stream, const double *proj, int64_t cnt, double *coul, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t tot_nij = s->tot_nij, nax_c = s->cache ? s->nax_cache : 0, naux_c = s->cache ? s->naux_cache : 0;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const double tol = s->tol, d_tol = tol * _STREAM_DTOL_FAC, max_qp = s->max_qp;
    int *atm = s->atm, *bas = s->bas;
    const int64_t natm = s->natm, nbas = s->nbas;
    double *env = s->env;
    memset(coul, 0, (size_t)(cnt * nn) * sizeof(double));
    if (nact == 0 || naxsh == 0 || cnt <= 0)
        return;

    const gdft_mark mk = gdft_arena_mark();
    double *jpack_full = NULL;
    if (naux_c > 0) {
        double *proj_c = gdft_take((size_t)(cnt * naux_c) * sizeof(double));
        for (int64_t m = 0; m < cnt; m++) {
            const double *pm = proj + m * naux;
            double *pcm = proj_c + m * naux_c;
            for (int64_t ak = 0; ak < nax_c; ak++) {
                const stream_aux_t ax = s->aux[ak];
                memcpy(pcm + ax.c_row, pm + ax.k0, (size_t)ax.nk * sizeof(double));
            }
        }
        jpack_full = gdft_take((size_t)(cnt * tot_nij) * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, tot_nij, naux_c, 1.0,
            proj_c, naux_c, s->cache, tot_nij, 0.0, jpack_full, tot_nij);
    }

    const int64_t nb_tot = s->marij_ncells * _MARIJ_NBINS;
    double *w_all = NULL;
    if (nax_c < naxsh && s->marij_ready) {
        w_all = gdft_take((size_t)(cnt * nb_tot * _MARIJ_NCOMP) * sizeof(double));
        marij_stream_acc(s, proj, cnt, w_all, nthreads);
    }

    stream_acc_aux_t *aord = (nax_c < naxsh) ? gdft_take((size_t)(naxsh - nax_c) * sizeof(stream_acc_aux_t)) : NULL;
    int64_t na = 0;
    for (int64_t a = nax_c; a < naxsh; a++) {
        const stream_aux_t ax = s->aux[a];
        double cmax = 0.0;
        for (int64_t m = 0; m < cnt; m++) {
            const double *pm = proj + m * naux + ax.k0;
            for (int64_t c = 0; c < ax.nk; c++) {
                const double av = fabs(pm[c]);
                if (av > cmax)
                    cmax = av;
            }
        }
        if (cmax == 0.0 || max_qp * ax.qk * cmax < d_tol)
            continue;
        aord[na++] = (stream_acc_aux_t) {
            ax.qk * cmax, ax.qk, ax.mp_q * cmax, ax.x, ax.y, ax.z, ax.ext, ax.sh, ax.k0, ax.nk, ax.l, ax.atm, ax.bin
        };
    }
    if (na > 0)
        qsort(aord, (size_t)na, sizeof(stream_acc_aux_t), cmp_stream_acc_aux);
    const double max_qc = na > 0 ? aord[0].qc : 0.0;
    const int64_t nth = nthreads > 1 ? nthreads : 1;

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
        double *tot = scr(6, cnt * max * max);
#pragma omp for schedule(dynamic, 8)
        for (int64_t r = 0; r < nact; r++) {
            const pair3c_t p = s->pairs[r];
            const stream_pair_geo_t pg = s->pgeo[r];
            const double qp = p.q;
            const int64_t i = p.i, j = p.j, i0 = p.i0, j0 = p.j0, ni = p.ni, nj = p.nj, nij = ni * nj;
            const int64_t poff = p.row_off;
            const int do_stream = (na > 0 && qp * max_qc >= d_tol);
            const int do_marij = (w_all != NULL && pg.mp_off >= 0);
            if (!jpack_full && !do_stream && !do_marij)
                continue;
            if (jpack_full) {
                for (int64_t m = 0; m < cnt; m++)
                    memcpy(tot + m * nij, jpack_full + m * tot_nij + poff, (size_t)nij * sizeof(double));
            } else {
                memset(tot, 0, (size_t)(cnt * nij) * sizeof(double));
            }
            if (do_marij) {
                const int64_t bkt = (int64_t)pg.atm * _MARIJ_NBINS + pg.bin;
                const double *restrict pm = s->marij_pmoms + pg.mp_off * _MARIJ_NCOMP;
                for (int64_t m = 0; m < cnt; m++) {
                    const double *restrict wm = w_all + (m * nb_tot + bkt) * _MARIJ_NCOMP;
                    double *restrict tm = tot + m * nij;
                    for (int64_t t = 0; t < nij; t++) {
                        const double *restrict pmt = pm + t * _MARIJ_NCOMP;
                        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                        for (int c = 0; c < _MARIJ_NCOMP; c++)
                            sum += pmt[c] * wm[c];
                        tm[t] += sum;
                    }
                }
            }
            if (do_stream) {
                if (cnt == 1) {
                    for (int64_t a = 0; a < na; a++) {
                        if (qp * aord[a].qc < d_tol)
                            break;
                        if (qp * aord[a].qk < tol)
                            continue;
                        if (marij_is_far(s, pg.atm, pg.bin, aord[a].atm, aord[a].bin))
                            continue;
                        if (stream_qqr_skip(qp, aord[a].mp_c, aord[a].l,
                                pg.px - aord[a].x, pg.py - aord[a].y, pg.pz - aord[a].z, pg.ext + aord[a].ext, d_tol))
                            continue;
                        int shs[3] = { (int)j, (int)i, aord[a].sh };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                        const double *restrict pv = proj + aord[a].k0;
                        const int64_t nk = aord[a].nk;
                        if (nij == 1) {
                            double sum = 0.0;
                            for (int64_t c = 0; c < nk; c++)
                                sum += blk[c] * pv[c];
                            tot[0] += sum;
                        } else {
                            for (int64_t c = 0; c < nk; c++) {
                                const double pc = pv[c];
                                const double *restrict cb = blk + c * nij;
                                for (int64_t t = 0; t < nij; t++)
                                    tot[t] += cb[t] * pc;
                            }
                        }
                    }
                } else {
                    for (int64_t a = 0; a < na; a++) {
                        if (qp * aord[a].qc < d_tol)
                            break;
                        if (qp * aord[a].qk < tol)
                            continue;
                        if (marij_is_far(s, pg.atm, pg.bin, aord[a].atm, aord[a].bin))
                            continue;
                        if (stream_qqr_skip(qp, aord[a].mp_c, aord[a].l,
                                pg.px - aord[a].x, pg.py - aord[a].y, pg.pz - aord[a].z, pg.ext + aord[a].ext, d_tol))
                            continue;
                        int shs[3] = { (int)j, (int)i, aord[a].sh };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                        const int64_t nk = aord[a].nk, k0 = aord[a].k0;
                        for (int64_t m = 0; m < cnt; m++) {
                            const double *restrict pv = proj + m * naux + k0;
                            double *restrict tm = tot + m * nij;
                            for (int64_t c = 0; c < nk; c++) {
                                const double pc = pv[c];
                                const double *restrict cb = blk + c * nij;
                                for (int64_t t = 0; t < nij; t++)
                                    tm[t] += cb[t] * pc;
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
                        double *restrict row = cm + (i0 + a) * n + j0;
                        const double *restrict ta = tm + a * nj;
                        for (int64_t b = 0; b < nj; b++) {
                            const double v = ta[b];
                            row[b] = v;
                            cm[(j0 + b) * n + (i0 + a)] = v;
                        }
                    }
                } else {
                    for (int64_t a = 0; a < ni; a++) {
                        double *restrict row = cm + (i0 + a) * n + i0;
                        const double *restrict ta = tm + a * ni;
                        for (int64_t b = 0; b < ni; b++)
                            row[b] = ta[b];
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
}

/* Derivative three-center integrals contracted with fitted weights. */

/* Largest |density| over every shell block of the orbital range, double precision. */
static void dens_pair_max(const double *dens, const int64_t *offs, int64_t nshell, int64_t n, double *out,
    int64_t nthreads) {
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
#pragma omp parallel num_threads(nth) if (nth > 1)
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
#pragma omp parallel num_threads(nth) if (nth > 1)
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
