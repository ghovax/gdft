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
    double *rys_tbl;         /* precomputed Chebyshev Rys roots/weights for Nr = 2..5 */
    int32_t *os_p_bnds;      /* (nact + 1) primitive-pair CSR for (s/p, s/p) pairs */
    uint8_t *os_p_type;      /* (nact) (li << 1) | lj, or 255 if ineligible */
    double *os_pp;           /* (npp * 12) precomputed primitive pairs */
    int32_t *os_a_bnds;      /* (naxsh + 1) aux-primitive CSR for s/p aux shells */
    uint8_t *os_a_type;      /* (naxsh) lk in {0,1}, or 255 if ineligible */
    double *os_ap;           /* (nap * 3) precomputed aux primitives (alpha, inv_a, fac) */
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
    _OS_BOYS_STRIDE = 14
};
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

static void os_boys_init_tbl(double *tbl) {
    for (int i = 0; i <= _OS_BOYS_N; i++) {
        const double t = (double)i * _OS_BOYS_DT;
        double *row = tbl + i * _OS_BOYS_STRIDE;
        if (t < 1e-8) {
            for (int m = 0; m < _OS_BOYS_STRIDE; m++)
                row[m] = 1.0 / (double)(2 * m + 1) - t / (double)(2 * m + 3) + 0.5 * t * t / (double)(2 * m + 5);
        } else {
            const double et = exp(-t);
            const double st = sqrt(t);
            const double f0 = 0.5 * sqrt(_MARIJ_PI) * erf(st) / st;
            if (t >= 15.0) {
                row[0] = f0;
                const double inv_2t = 0.5 / t;
                for (int m = 1; m < _OS_BOYS_STRIDE; m++)
                    row[m] = ((double)(2 * m - 1) * row[m - 1] - et) * inv_2t;
            } else {
                double f = 0.0;
                const double two_t = 2.0 * t;
                for (int m = 48; m >= 0; m--) {
                    f = (two_t * f + et) / (double)(2 * m + 1);
                    if (m < _OS_BOYS_STRIDE)
                        row[m] = f;
                }
                row[0] = f0;
            }
        }
    }
}

static inline void os_boys_eval(const double *restrict tbl, int mmax, double t, double *restrict f) {
    if (t < _OS_BOYS_TMAX) {
        const int idx = (int)(t * _OS_BOYS_INV_DT + 0.5);
        const double h = t - (double)idx * _OS_BOYS_DT;
        const double *restrict row = tbl + idx * _OS_BOYS_STRIDE;
        const double h2 = 0.5 * h * h;
        const double h3 = -(1.0 / 6.0) * h * h * h;
        const double h4 = (1.0 / 24.0) * h * h * h * h;
        const double h5 = -(1.0 / 120.0) * h * h * h * h * h;
        for (int m = 0; m <= mmax; m++)
            f[m] = row[m] - h * row[m + 1] + h2 * row[m + 2] + h3 * row[m + 3] + h4 * row[m + 4] + h5 * row[m + 5];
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

static inline double os_boys_single(const double *restrict tbl, int m, double t) {
    if (t < _OS_BOYS_TMAX) {
        const int idx = (int)(t * _OS_BOYS_INV_DT + 0.5);
        const double h = t - (double)idx * _OS_BOYS_DT;
        const double *restrict row = tbl + idx * _OS_BOYS_STRIDE + m;
        return (((( (-1.0 / 120.0) * row[5] * h + (1.0 / 24.0) * row[4]) * h
            - (1.0 / 6.0) * row[3]) * h + 0.5 * row[2]) * h - row[1]) * h + row[0];
    }
    const double inv_t = 1.0 / t;
    double fm = 0.5 * sqrt(_MARIJ_PI * inv_t);
    for (int k = 1; k <= m; k++)
        fm *= ((double)(2 * k - 1) * 0.5) * inv_t;
    return fm;
}

static inline void stream_os_3c_d(const gdft_df_stream *s, int32_t p0, int32_t p1, int32_t a0, int32_t a1,
    uint8_t pt, double kx, double ky, double kz, double *restrict blk) {
    const double *restrict tbl = s->boys_tbl;
    const double fac_d_sph = sqrt(15.0 / (4.0 * _MARIJ_PI));
    { /* (s/p, s/p | d_sph) */
        const double is3 = 0.57735026918962576451;
        const double h_is3 = 0.5 * is3;
        if (pt == 0) { /* (s,s|d_sph) -> blk[5] */
            double out[5] = { 0 };
            for (int32_t p = p0; p < p1; p++) {
                const double *restrict pp = s->os_pp + (int64_t)p * 12;
                const double z = pp[0], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz, fab = pp[11];
                const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
                for (int32_t a = a0; a < a1; a++) {
                    const double *restrict ap = s->os_ap + (int64_t)a * 3;
                    const double al = ap[0], fac_a = ap[2] * fac_d_sph;
                    const double iza = 1.0 / (z + al);
                    const double z_iza = z * iza;
                    const double f2 = os_boys_single(tbl, 2, z_iza * al * r2);
                    const double w = fab * fac_a * sqrt(iza) * z_iza * z_iza * f2;
                    out[0] += pcx * pcy * w;
                    out[1] += pcy * pcz * w;
                    out[2] += (2.0 * pcz * pcz - pcx * pcx - pcy * pcy) * h_is3 * w;
                    out[3] += pcx * pcz * w;
                    out[4] += 0.5 * (pcx * pcx - pcy * pcy) * w;
                }
            }
            memcpy(blk, out, sizeof(out));
            return;
        }
        if (pt == 1 || pt == 2) { /* (s,p|d_sph) or (p,s|d_sph) -> blk[m*3 + a] */
            const int off = (pt == 2) ? 5 : 8;
            double out[15] = { 0 };
            for (int32_t p = p0; p < p1; p++) {
                const double *restrict pp = s->os_pp + (int64_t)p * 12;
                const double z = pp[0], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
                const double da[3] = { pp[off], pp[off + 1], pp[off + 2] };
                const double fab = pp[11];
                const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
                for (int32_t a = a0; a < a1; a++) {
                    const double *restrict ap = s->os_ap + (int64_t)a * 3;
                    const double al = ap[0], fac_a = ap[2] * fac_d_sph;
                    const double iza = 1.0 / (z + al);
                    const double z_iza = z * iza, al_iza = -al * iza;
                    double f[4];
                    os_boys_eval(tbl, 3, z_iza * al * r2, f);
                    const double pref = fab * fac_a * sqrt(iza);
                    const double f2 = pref * f[2], f3 = pref * f[3];
                    const double wx = z_iza * pcx, wy = z_iza * pcy, wz = z_iza * pcz;
                    const double y[5] = {
                        wx * wy, wy * wz, (2.0 * wz * wz - wx * wx - wy * wy) * h_is3, wx * wz, 0.5 * (wx * wx - wy * wy)
                    };
                    const double c0 = da[0] * f2 + al_iza * pcx * f3;
                    const double c1 = da[1] * f2 + al_iza * pcy * f3;
                    const double c2 = da[2] * f2 + al_iza * pcz * f3;
                    const double h_f2 = 0.5 * iza * f2;
                    for (int m = 0; m < 5; m++) {
                        const double ym = y[m];
                        out[m * 3 + 0] += c0 * ym;
                        out[m * 3 + 1] += c1 * ym;
                        out[m * 3 + 2] += c2 * ym;
                    }
                    out[0 * 3 + 0] += h_f2 * wy;
                    out[0 * 3 + 1] += h_f2 * wx;
                    out[1 * 3 + 1] += h_f2 * wz;
                    out[1 * 3 + 2] += h_f2 * wy;
                    out[2 * 3 + 0] -= h_f2 * is3 * wx;
                    out[2 * 3 + 1] -= h_f2 * is3 * wy;
                    out[2 * 3 + 2] += h_f2 * 2.0 * is3 * wz;
                    out[3 * 3 + 0] += h_f2 * wz;
                    out[3 * 3 + 2] += h_f2 * wx;
                    out[4 * 3 + 0] += h_f2 * wx;
                    out[4 * 3 + 1] -= h_f2 * wy;
                }
            }
            memcpy(blk, out, sizeof(out));
            return;
        }
        /* pt == 3: (p,p|d_sph) -> blk[m*9 + a*3 + b] */
        double out[45] = { 0 };
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], iz = pp[1], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
            const double pa[3] = { pp[5], pp[6], pp[7] };
            const double pb[3] = { pp[8], pp[9], pp[10] };
            const double fab = pp[11];
            const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2] * fac_d_sph;
                const double iza = 1.0 / (z + al);
                const double z_iza = z * iza, al_iza = -al * iza;
                double f[5];
                os_boys_eval(tbl, 4, z_iza * al * r2, f);
                const double pref = fab * fac_a * sqrt(iza);
                const double f2 = pref * f[2], f3 = pref * f[3], f4 = pref * f[4];
                const double wp[3] = { al_iza * pcx, al_iza * pcy, al_iza * pcz };
                const double wx = z_iza * pcx, wy = z_iza * pcy, wz = z_iza * pcz;
                const double y[5] = {
                    wx * wy, wy * wz, (2.0 * wz * wz - wx * wx - wy * wy) * h_is3, wx * wz, 0.5 * (wx * wx - wy * wy)
                };
                const double dy[3][5] = {
                    { wy, 0.0, -is3 * wx, wz, wx },
                    { wx, wz, -is3 * wy, 0.0, -wy },
                    { 0.0, wy, 2.0 * is3 * wz, wx, 0.0 }
                };
                const double v10[3] = { pa[0] * f2 + wp[0] * f3, pa[1] * f2 + wp[1] * f3, pa[2] * f2 + wp[2] * f3 };
                const double v01[3] = { pb[0] * f2 + wp[0] * f3, pb[1] * f2 + wp[1] * f3, pb[2] * f2 + wp[2] * f3 };
                const double v02[3] = { pb[0] * f3 + wp[0] * f4, pb[1] * f3 + wp[1] * f4, pb[2] * f3 + wp[2] * f4 };
                const double d_ab = 0.5 * iz * (f2 - al * iza * f3);
                const double h_iza = 0.5 * iza;
                const double q_f2 = 0.25 * iza * iza * f2;
                for (int ia = 0; ia < 3; ia++) {
                    for (int ib = 0; ib < 3; ib++) {
                        const double v11 = pa[ia] * v01[ib] + wp[ia] * v02[ib] + (ia == ib ? d_ab : 0.0);
                        const double t_a = h_iza * v01[ib], t_b = h_iza * v10[ia];
                        const int ab = ia * 3 + ib;
                        for (int m = 0; m < 5; m++)
                            out[m * 9 + ab] += v11 * y[m] + t_a * dy[ia][m] + t_b * dy[ib][m];
                    }
                }
                out[0 * 9 + 0 * 3 + 1] += q_f2;
                out[0 * 9 + 1 * 3 + 0] += q_f2;
                out[1 * 9 + 1 * 3 + 2] += q_f2;
                out[1 * 9 + 2 * 3 + 1] += q_f2;
                out[2 * 9 + 0 * 3 + 0] -= q_f2 * is3;
                out[2 * 9 + 1 * 3 + 1] -= q_f2 * is3;
                out[2 * 9 + 2 * 3 + 2] += q_f2 * 2.0 * is3;
                out[3 * 9 + 0 * 3 + 2] += q_f2;
                out[3 * 9 + 2 * 3 + 0] += q_f2;
                out[4 * 9 + 0 * 3 + 0] += q_f2;
                out[4 * 9 + 1 * 3 + 1] -= q_f2;
            }
        }
        memcpy(blk, out, sizeof(out));
        return;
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
        const double *restrict tk = &_C2S_4[0][0];
        for (int sk = 0; sk < 9; sk++) {
            double *restrict dk = blk + sk * nij;
            memset(dk, 0, (size_t)nij * sizeof(double));
            for (int ck = 0; ck < 15; ck++) {
                const double w = tk[ck * 9 + sk];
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

enum {
    _OS_RYS_NSEG = 36,
    _OS_RYS_DEG = 8,
    _OS_RYS_NN = _OS_RYS_DEG + 1,
    _OS_RYS_TOT_R = 20 /* 2 + 3 + 4 + 5 + 6 roots */
};
static const int _OS_RYS_OFF[7] = { 0, 0, 0, 2, 5, 9, 14 };
static const double _OS_GH_X2[20] = {
    0.275255128608411, 2.7247448713915885,
    0.19016350919348812, 1.7844927485432518, 5.525343742263261,
    0.14530352150331713, 1.3390972881263614, 3.9269635013582875, 8.588635689012035,
    0.11758132021177813, 1.074562012436904, 3.0859374437175497, 6.41472973366203, 11.807189489971735,
    0.0987470140684812, 0.8983028345696176, 2.552589802668171, 5.196152530054465, 9.124248037531178, 15.12995978110809
};
static const double _OS_GH_W[20] = {
    0.8049140900055127, 0.08131283544724524,
    0.7246295952243924, 0.15706732032285647, 0.00453000990550884,
    0.6611470125582414, 0.20780232581489183, 0.01707798300741347, 0.00019960407221137,
    0.6108626337353258, 0.2401386110823147, 0.03387439445548111, 0.00134364574678123, 7.64043285523e-06,
    0.5701352362624795, 0.2604923102641611, 0.05160798561588399, 0.00390539058462906, 8.573687043587868e-05, 2.658551684356299e-07
};

static void os_boys_exact(int mmax, double t, double *f) {
    if (t < 1e-8) {
        for (int m = 0; m <= mmax; m++)
            f[m] = 1.0 / (double)(2 * m + 1) - t / (double)(2 * m + 3) + 0.5 * t * t / (double)(2 * m + 5);
        return;
    }
    const double et = exp(-t), st = sqrt(t);
    const double f0 = 0.5 * sqrt(_MARIJ_PI) * erf(st) / st;
    if (t >= 15.0) {
        f[0] = f0;
        const double inv_2t = 0.5 / t;
        for (int m = 1; m <= mmax; m++)
            f[m] = ((double)(2 * m - 1) * f[m - 1] - et) * inv_2t;
    } else {
        double val = 0.0;
        const double two_t = 2.0 * t;
        for (int m = 56; m >= 0; m--) {
            val = (two_t * val + et) / (double)(2 * m + 1);
            if (m <= mmax)
                f[m] = val;
        }
        f[0] = f0;
    }
}

static void os_rys_gw(int nr, double t, double *xr, double *wr) {
    double m[12], sig[7][12], a[6], b[6], mat[6][6], vec[6][6];
    os_boys_exact(2 * nr - 1, t, m);
    memset(sig, 0, sizeof(sig));
    for (int l = 0; l < 2 * nr; l++)
        sig[1][l] = m[l];
    a[0] = m[1] / m[0];
    b[0] = 0.0;
    for (int k = 1; k < nr; k++) {
        for (int l = k; l < 2 * nr - k; l++)
            sig[k + 1][l] = sig[k][l + 1] - a[k - 1] * sig[k][l] - b[k - 1] * sig[k - 1][l];
        a[k] = sig[k + 1][k + 1] / sig[k + 1][k] - sig[k][k] / sig[k][k - 1];
        b[k] = sig[k + 1][k] / sig[k][k - 1];
    }
    memset(mat, 0, sizeof(mat));
    memset(vec, 0, sizeof(vec));
    for (int i = 0; i < nr; i++) {
        mat[i][i] = a[i];
        vec[i][i] = 1.0;
        if (i > 0) {
            const double sb = b[i] > 0.0 ? sqrt(b[i]) : 0.0;
            mat[i][i - 1] = sb;
            mat[i - 1][i] = sb;
        }
    }
    for (int sw = 0; sw < 40; sw++) {
        double off = 0.0;
        for (int p = 0; p < nr; p++) {
            for (int q = p + 1; q < nr; q++) {
                const double apq = mat[p][q];
                off += fabs(apq);
                if (fabs(apq) < 1e-16)
                    continue;
                const double tau = (mat[q][q] - mat[p][p]) / (2.0 * apq);
                const double tv = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                               : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double cs = 1.0 / sqrt(1.0 + tv * tv), sn = tv * cs;
                const double app = mat[p][p], aqq = mat[q][q];
                mat[p][p] = cs * cs * app - 2.0 * sn * cs * apq + sn * sn * aqq;
                mat[q][q] = sn * sn * app + 2.0 * sn * cs * apq + cs * cs * aqq;
                mat[p][q] = 0.0;
                mat[q][p] = 0.0;
                for (int k = 0; k < nr; k++) {
                    if (k != p && k != q) {
                        const double akp = mat[k][p], akq = mat[k][q];
                        mat[k][p] = mat[p][k] = cs * akp - sn * akq;
                        mat[k][q] = mat[q][k] = sn * akp + cs * akq;
                    }
                    const double vkp = vec[k][p], vkq = vec[k][q];
                    vec[k][p] = cs * vkp - sn * vkq;
                    vec[k][q] = sn * vkp + cs * vkq;
                }
            }
        }
        if (off < 1e-15)
            break;
    }
    for (int i = 0; i < nr; i++) {
        xr[i] = mat[i][i];
        wr[i] = m[0] * vec[0][i] * vec[0][i];
    }
    for (int i = 0; i < nr; i++) {
        for (int j = i + 1; j < nr; j++) {
            if (xr[j] < xr[i]) {
                const double tx = xr[i], tw = wr[i];
                xr[i] = xr[j]; wr[i] = wr[j];
                xr[j] = tx; wr[j] = tw;
            }
        }
    }
}

static void os_rys_init_tbl(double *tbl) {
    /* Layout: tbl[seg * _OS_RYS_TOT_R * 2 * _OS_RYS_NN + (off + r) * 2 * _OS_RYS_NN + (0:x,1:w) * _OS_RYS_NN + j] */
    double nodes[_OS_RYS_NN], cmat[_OS_RYS_NN][_OS_RYS_NN];
    for (int k = 0; k < _OS_RYS_NN; k++) {
        const double ang = (double)(2 * k + 1) * _MARIJ_PI / (double)(2 * _OS_RYS_NN);
        nodes[k] = cos(ang);
        for (int j = 0; j < _OS_RYS_NN; j++)
            cmat[j][k] = ((j == 0) ? 1.0 : 2.0) / (double)_OS_RYS_NN * cos((double)j * ang);
    }
    for (int seg = 0; seg < _OS_RYS_NSEG; seg++) {
        const double t0 = (double)seg;
        double *base = tbl + (size_t)seg * (_OS_RYS_TOT_R * 2 * _OS_RYS_NN);
        for (int nr = 2; nr <= 6; nr++) {
            double xs[_OS_RYS_NN][6], ws[_OS_RYS_NN][6];
            for (int k = 0; k < _OS_RYS_NN; k++)
                os_rys_gw(nr, t0 + 0.5 + 0.5 * nodes[k], xs[k], ws[k]);
            const int roff = _OS_RYS_OFF[nr];
            for (int r = 0; r < nr; r++) {
                double *cxw = base + (size_t)(roff + r) * (2 * _OS_RYS_NN);
                for (int j = 0; j < _OS_RYS_NN; j++) {
                    double sx = 0.0, sw = 0.0;
                    for (int k = 0; k < _OS_RYS_NN; k++) {
                        sx += cmat[j][k] * xs[k][r];
                        sw += cmat[j][k] * ws[k][r];
                    }
                    cxw[2 * j + 0] = sx;
                    cxw[2 * j + 1] = sw;
                }
            }
        }
    }
}

static inline void os_rys_eval(const double *restrict tbl, int nr, double t, double *restrict xr, double *restrict wr) {
    const int roff = _OS_RYS_OFF[nr];
    if (t < 36.0) {
        const int seg = (int)t;
        const double u = 2.0 * (t - (double)seg) - 1.0;
        const double u2 = 2.0 * u;
        const double *restrict base = tbl + (size_t)seg * (_OS_RYS_TOT_R * 2 * _OS_RYS_NN)
            + (size_t)roff * (2 * _OS_RYS_NN);
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float64x2_t vu = vdupq_n_f64(u), vu2 = vdupq_n_f64(u2);
        for (int r = 0; r < nr; r++) {
            const double *restrict cxw = base + (size_t)r * (2 * _OS_RYS_NN);
            float64x2_t b1 = vdupq_n_f64(0.0), b2 = vdupq_n_f64(0.0);
            for (int j = _OS_RYS_DEG; j >= 1; j--) {
                const float64x2_t b0 = vfmaq_f64(vsubq_f64(vld1q_f64(cxw + 2 * j), b2), vu2, b1);
                b2 = b1; b1 = b0;
            }
            const float64x2_t res = vfmaq_f64(vsubq_f64(vld1q_f64(cxw), b2), vu, b1);
            xr[r] = vgetq_lane_f64(res, 0);
            wr[r] = vgetq_lane_f64(res, 1);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128d vu = _mm_set1_pd(u), vu2 = _mm_set1_pd(u2);
        for (int r = 0; r < nr; r++) {
            const double *restrict cxw = base + (size_t)r * (2 * _OS_RYS_NN);
            __m128d b1 = _mm_setzero_pd(), b2 = _mm_setzero_pd();
            for (int j = _OS_RYS_DEG; j >= 1; j--) {
                const __m128d b0 = _mm_fmadd_pd(vu2, b1, _mm_sub_pd(_mm_loadu_pd(cxw + 2 * j), b2));
                b2 = b1; b1 = b0;
            }
            const __m128d res = _mm_fmadd_pd(vu, b1, _mm_sub_pd(_mm_loadu_pd(cxw), b2));
            xr[r] = _mm_cvtsd_f64(res);
            wr[r] = _mm_cvtsd_f64(_mm_unpackhi_pd(res, res));
        }
#else
        for (int r = 0; r < nr; r++) {
            const double *restrict cxw = base + (size_t)r * (2 * _OS_RYS_NN);
            double b1x = 0.0, b2x = 0.0, b1w = 0.0, b2w = 0.0;
            for (int j = _OS_RYS_DEG; j >= 1; j--) {
                const double b0x = u2 * b1x - b2x + cxw[2 * j + 0];
                b2x = b1x; b1x = b0x;
                const double b0w = u2 * b1w - b2w + cxw[2 * j + 1];
                b2w = b1w; b1w = b0w;
            }
            xr[r] = u * b1x - b2x + cxw[0];
            wr[r] = u * b1w - b2w + cxw[1];
        }
#endif
    } else {
        const double inv_t = 1.0 / t, inv_st = sqrt(inv_t);
        const double *restrict hx2 = _OS_GH_X2 + roff;
        const double *restrict hw = _OS_GH_W + roff;
        for (int r = 0; r < nr; r++) {
            xr[r] = hx2[r] * inv_t;
            wr[r] = hw[r] * inv_st;
        }
    }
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
    const int nc = _MARIJ_CART_N[lc];
    if (!is_sph || lc < 2) {
        memcpy(c, s, (size_t)nc * sizeof(double));
        return;
    }
    if (lc == 2) {
        os_s2c_2_1d(s, c);
        return;
    }
    if (lc == 3) {
        const double *restrict tk = &_C2S_3[0][0];
        for (int ck = 0; ck < 10; ck++) {
            double sum = 0.0;
            for (int sk = 0; sk < 7; sk++)
                sum += tk[ck * 7 + sk] * s[sk];
            c[ck] = sum;
        }
        return;
    }
    const double *restrict tk = &_C2S_4[0][0];
    for (int ck = 0; ck < 15; ck++) {
        double sum = 0.0;
        for (int sk = 0; sk < 9; sk++)
            sum += tk[ck * 9 + sk] * s[sk];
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
#define _OS_V2_LOAD(p) vld1q_f64(p)
#define _OS_V2_STORE(p, v) vst1q_f64(p, v)
#define _OS_V2_SET1(x) vdupq_n_f64(x)
#define _OS_V2_MUL(a, b) vmulq_f64(a, b)
#define _OS_V2_FMA(acc, a, b) vfmaq_f64(acc, a, b)
#define _OS_V2_SUM(v) (vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1))
typedef float64x2_t os_v2_t;
#elif defined(__AVX2__) && defined(__FMA__)
#define _OS_V2_LOAD(p) _mm_loadu_pd(p)
#define _OS_V2_STORE(p, v) _mm_storeu_pd(p, v)
#define _OS_V2_SET1(x) _mm_set1_pd(x)
#define _OS_V2_MUL(a, b) _mm_mul_pd(a, b)
#define _OS_V2_FMA(acc, a, b) _mm_fmadd_pd(a, b, acc)
#define _OS_V2_SUM(v) (_mm_cvtsd_f64(v) + _mm_cvtsd_f64(_mm_unpackhi_pd(v, v)))
typedef __m128d os_v2_t;
#else
typedef struct { double lo, hi; } os_v2_t;
static inline os_v2_t _OS_V2_LOAD(const double *p) { os_v2_t r = { p[0], p[1] }; return r; }
static inline void _OS_V2_STORE(double *p, os_v2_t v) { p[0] = v.lo; p[1] = v.hi; }
static inline os_v2_t _OS_V2_SET1(double x) { os_v2_t r = { x, x }; return r; }
static inline os_v2_t _OS_V2_MUL(os_v2_t a, os_v2_t b) { os_v2_t r = { a.lo * b.lo, a.hi * b.hi }; return r; }
static inline os_v2_t _OS_V2_FMA(os_v2_t c, os_v2_t a, os_v2_t b) { os_v2_t r = { c.lo + a.lo * b.lo, c.hi + a.hi * b.hi }; return r; }
static inline double _OS_V2_SUM(os_v2_t v) { return v.lo + v.hi; }
#endif

static inline void stream_os_rys_1d(const double *restrict rtbl, int le, int lc, int nr,
    double z, double h_iz, double al, double h_ial, double pref_pa,
    double pcx, double pcy, double pcz, double r2, double pax, double pay, double paz,
    double ix[5][7][6], double iy[5][7][6], double iz[5][7][6]) {
    const double iza = 1.0 / (z + al), h_iza = 0.5 * iza;
    const double z_iza = z * iza, al_iza = al * iza;
    double xr[6], wr[6];
    os_rys_eval(rtbl, nr, z_iza * al * r2, xr, wr);
    const double pref = pref_pa * sqrt(iza);
    const int nv = (nr + 1) >> 1;
    double b00[6], b10[6], b01[6], c0x[6], c0y[6], c0z[6], d0x[6], d0y[6], d0z[6];
    for (int r = 0; r < nr; r++) {
        const double u = xr[r], alu = al_iza * u, zu = z_iza * u;
        b00[r] = h_iza * u;
        b10[r] = h_iz * (1.0 - alu);
        b01[r] = h_ial * (1.0 - zu);
        c0x[r] = pax - alu * pcx;
        c0y[r] = pay - alu * pcy;
        c0z[r] = paz - alu * pcz;
        d0x[r] = zu * pcx;
        d0y[r] = zu * pcy;
        d0z[r] = zu * pcz;
        ix[0][0][r] = 1.0;
        iy[0][0][r] = 1.0;
        iz[0][0][r] = pref * wr[r];
    }
    if ((nr & 1) != 0) {
        b00[nr] = b10[nr] = b01[nr] = 0.0;
        c0x[nr] = c0y[nr] = c0z[nr] = d0x[nr] = d0y[nr] = d0z[nr] = 0.0;
        ix[0][0][nr] = iy[0][0][nr] = iz[0][0][nr] = 0.0;
    }
    for (int v = 0; v < nv; v++) {
        const int r = v * 2;
        const os_v2_t vcx = _OS_V2_LOAD(c0x + r), vcy = _OS_V2_LOAD(c0y + r), vcz = _OS_V2_LOAD(c0z + r);
        const os_v2_t vdx = _OS_V2_LOAD(d0x + r), vdy = _OS_V2_LOAD(d0y + r), vdz = _OS_V2_LOAD(d0z + r);
        const os_v2_t vb00 = _OS_V2_LOAD(b00 + r), vb10 = _OS_V2_LOAD(b10 + r), vb01 = _OS_V2_LOAD(b01 + r);
        const os_v2_t z00 = _OS_V2_LOAD(iz[0][0] + r);
        if (le >= 1) {
            _OS_V2_STORE(ix[0][1] + r, vcx);
            _OS_V2_STORE(iy[0][1] + r, vcy);
            _OS_V2_STORE(iz[0][1] + r, _OS_V2_MUL(vcz, z00));
            for (int e = 1; e < le; e++) {
                const os_v2_t fb = _OS_V2_MUL(_OS_V2_SET1((double)e), vb10);
                _OS_V2_STORE(ix[0][e + 1] + r, _OS_V2_FMA(_OS_V2_MUL(vcx, _OS_V2_LOAD(ix[0][e] + r)), fb, _OS_V2_LOAD(ix[0][e - 1] + r)));
                _OS_V2_STORE(iy[0][e + 1] + r, _OS_V2_FMA(_OS_V2_MUL(vcy, _OS_V2_LOAD(iy[0][e] + r)), fb, _OS_V2_LOAD(iy[0][e - 1] + r)));
                _OS_V2_STORE(iz[0][e + 1] + r, _OS_V2_FMA(_OS_V2_MUL(vcz, _OS_V2_LOAD(iz[0][e] + r)), fb, _OS_V2_LOAD(iz[0][e - 1] + r)));
            }
        }
        if (lc >= 1) {
            _OS_V2_STORE(ix[1][0] + r, vdx);
            _OS_V2_STORE(iy[1][0] + r, vdy);
            _OS_V2_STORE(iz[1][0] + r, _OS_V2_MUL(vdz, z00));
            for (int e = 1; e <= le; e++) {
                const os_v2_t fb = _OS_V2_MUL(_OS_V2_SET1((double)e), vb00);
                _OS_V2_STORE(ix[1][e] + r, _OS_V2_FMA(_OS_V2_MUL(vdx, _OS_V2_LOAD(ix[0][e] + r)), fb, _OS_V2_LOAD(ix[0][e - 1] + r)));
                _OS_V2_STORE(iy[1][e] + r, _OS_V2_FMA(_OS_V2_MUL(vdy, _OS_V2_LOAD(iy[0][e] + r)), fb, _OS_V2_LOAD(iy[0][e - 1] + r)));
                _OS_V2_STORE(iz[1][e] + r, _OS_V2_FMA(_OS_V2_MUL(vdz, _OS_V2_LOAD(iz[0][e] + r)), fb, _OS_V2_LOAD(iz[0][e - 1] + r)));
            }
            for (int c = 1; c < lc; c++) {
                const os_v2_t fcb = _OS_V2_MUL(_OS_V2_SET1((double)c), vb01);
                _OS_V2_STORE(ix[c + 1][0] + r, _OS_V2_FMA(_OS_V2_MUL(vdx, _OS_V2_LOAD(ix[c][0] + r)), fcb, _OS_V2_LOAD(ix[c - 1][0] + r)));
                _OS_V2_STORE(iy[c + 1][0] + r, _OS_V2_FMA(_OS_V2_MUL(vdy, _OS_V2_LOAD(iy[c][0] + r)), fcb, _OS_V2_LOAD(iy[c - 1][0] + r)));
                _OS_V2_STORE(iz[c + 1][0] + r, _OS_V2_FMA(_OS_V2_MUL(vdz, _OS_V2_LOAD(iz[c][0] + r)), fcb, _OS_V2_LOAD(iz[c - 1][0] + r)));
                for (int e = 1; e <= le; e++) {
                    const os_v2_t feb = _OS_V2_MUL(_OS_V2_SET1((double)e), vb00);
                    _OS_V2_STORE(ix[c + 1][e] + r, _OS_V2_FMA(_OS_V2_FMA(_OS_V2_MUL(vdx, _OS_V2_LOAD(ix[c][e] + r)), fcb, _OS_V2_LOAD(ix[c - 1][e] + r)), feb, _OS_V2_LOAD(ix[c][e - 1] + r)));
                    _OS_V2_STORE(iy[c + 1][e] + r, _OS_V2_FMA(_OS_V2_FMA(_OS_V2_MUL(vdy, _OS_V2_LOAD(iy[c][e] + r)), fcb, _OS_V2_LOAD(iy[c - 1][e] + r)), feb, _OS_V2_LOAD(iy[c][e - 1] + r)));
                    _OS_V2_STORE(iz[c + 1][e] + r, _OS_V2_FMA(_OS_V2_FMA(_OS_V2_MUL(vdz, _OS_V2_LOAD(iz[c][e] + r)), fcb, _OS_V2_LOAD(iz[c - 1][e] + r)), feb, _OS_V2_LOAD(iz[c][e - 1] + r)));
                }
            }
        }
    }
}

static void stream_os_3c_proj_hgp(const gdft_df_stream *s, int32_t p0, int32_t p1, int32_t a0, int32_t a1,
    uint8_t pt, uint8_t at, double kx, double ky, double kz,
    const double *restrict de, double *restrict acc_c) {
    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], lc = (int)at;
    const int swapped = (la < lb);
    const int lhi = swapped ? lb : la, le = la + lb;
    const int nr = (le + lc) / 2 + 1, nv = (nr + 1) >> 1;
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[le + 1] - e_start;
    const int c_start = _OS_OFF[lc], nc_c = _MARIJ_CART_N[lc];
    const int p_off = swapped ? 8 : 5;
    const double *restrict rtbl = s->rys_tbl;
    double d3[7][7][7];
    if (lc > 0 && le > 0) {
        for (int e = 0; e < n_e; e++)
            d3[_OS_POW[e_start + e][0]][_OS_POW[e_start + e][1]][_OS_POW[e_start + e][2]] = de[e];
    }
    double ix[5][7][6], iy[5][7][6], iz[5][7][6];
    double tz[5][7][7][6], ty[5][5][7][6];
    for (int32_t p = p0; p < p1; p++) {
        const double *restrict pp = s->os_pp + (int64_t)p * 12;
        const double z = pp[0], h_iz = 0.5 * pp[1];
        const double pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
        const double pax = pp[p_off], pay = pp[p_off + 1], paz = pp[p_off + 2];
        const double fab = pp[11];
        const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
        for (int32_t a = a0; a < a1; a++) {
            const double *restrict ap = s->os_ap + (int64_t)a * 3;
            stream_os_rys_1d(rtbl, le, lc, nr, z, h_iz, ap[0], 0.5 * ap[1], fab * ap[2],
                pcx, pcy, pcz, r2, pax, pay, paz, ix, iy, iz);
            if (lc == 0) {
                os_v2_t vacc = _OS_V2_SET1(0.0);
                for (int e = 0; e < n_e; e++) {
                    const int ex = _OS_POW[e_start + e][0], ey = _OS_POW[e_start + e][1], ez = _OS_POW[e_start + e][2];
                    const os_v2_t vd = _OS_V2_SET1(de[e]);
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        const os_v2_t pxy = _OS_V2_MUL(_OS_V2_LOAD(ix[0][ex] + r), _OS_V2_LOAD(iy[0][ey] + r));
                        vacc = _OS_V2_FMA(vacc, vd, _OS_V2_MUL(pxy, _OS_V2_LOAD(iz[0][ez] + r)));
                    }
                }
                acc_c[0] += _OS_V2_SUM(vacc);
                continue;
            }
            if (le == 0) {
                const double d0 = de[0];
                for (int c = 0; c < nc_c; c++) {
                    const int cx = _OS_POW[c_start + c][0], cy = _OS_POW[c_start + c][1], cz = _OS_POW[c_start + c][2];
                    os_v2_t vacc = _OS_V2_SET1(0.0);
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        const os_v2_t pxy = _OS_V2_MUL(_OS_V2_LOAD(ix[cx][0] + r), _OS_V2_LOAD(iy[cy][0] + r));
                        vacc = _OS_V2_FMA(vacc, pxy, _OS_V2_LOAD(iz[cz][0] + r));
                    }
                    acc_c[c] += d0 * _OS_V2_SUM(vacc);
                }
                continue;
            }
            for (int ex = 0; ex <= le; ex++) {
                for (int ey = 0; ey <= le - ex; ey++) {
                    const int ez0 = (lhi > ex + ey) ? (lhi - ex - ey) : 0;
                    const int ez1 = le - ex - ey;
                    for (int cz = 0; cz <= lc; cz++) {
                        double *restrict dst = tz[cz][ex][ey];
                        const os_v2_t vd0 = _OS_V2_SET1(d3[ex][ey][ez0]);
                        for (int v = 0; v < nv; v++) {
                            const int r = v * 2;
                            os_v2_t acc = _OS_V2_MUL(vd0, _OS_V2_LOAD(iz[cz][ez0] + r));
                            for (int ez = ez0 + 1; ez <= ez1; ez++)
                                acc = _OS_V2_FMA(acc, _OS_V2_SET1(d3[ex][ey][ez]), _OS_V2_LOAD(iz[cz][ez] + r));
                            _OS_V2_STORE(dst + r, acc);
                        }
                    }
                }
            }
            for (int cz = 0; cz <= lc; cz++) {
                for (int cy = 0; cy <= lc - cz; cy++) {
                    for (int ex = 0; ex <= le; ex++) {
                        double *restrict dst = ty[cz][cy][ex];
                        for (int v = 0; v < nv; v++) {
                            const int r = v * 2;
                            os_v2_t acc = _OS_V2_MUL(_OS_V2_LOAD(tz[cz][ex][0] + r), _OS_V2_LOAD(iy[cy][0] + r));
                            for (int ey = 1; ey <= le - ex; ey++)
                                acc = _OS_V2_FMA(acc, _OS_V2_LOAD(tz[cz][ex][ey] + r), _OS_V2_LOAD(iy[cy][ey] + r));
                            _OS_V2_STORE(dst + r, acc);
                        }
                    }
                }
            }
            for (int c = 0; c < nc_c; c++) {
                const int cx = _OS_POW[c_start + c][0];
                const int cy = _OS_POW[c_start + c][1];
                const int cz = _OS_POW[c_start + c][2];
                os_v2_t vacc = _OS_V2_SET1(0.0);
                for (int ex = 0; ex <= le; ex++) {
                    const double *restrict src = ty[cz][cy][ex];
                    const double *restrict gx = ix[cx][ex];
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        vacc = _OS_V2_FMA(vacc, _OS_V2_LOAD(src + r), _OS_V2_LOAD(gx + r));
                    }
                }
                acc_c[c] += _OS_V2_SUM(vacc);
            }
        }
    }
}

static void stream_os_3c_acc_hgp(const gdft_df_stream *s, int32_t p0, int32_t p1, int32_t a0, int32_t a1,
    uint8_t pt, uint8_t at, double kx, double ky, double kz,
    const double *restrict c_cart, double *restrict je) {
    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], lc = (int)at;
    const int swapped = (la < lb);
    const int lhi = swapped ? lb : la, le = la + lb;
    const int nr = (le + lc) / 2 + 1, nv = (nr + 1) >> 1;
    const int e_start = _OS_OFF[lhi], n_e = _OS_OFF[le + 1] - e_start;
    const int c_start = _OS_OFF[lc], nc_c = _MARIJ_CART_N[lc];
    const int p_off = swapped ? 8 : 5;
    const double *restrict rtbl = s->rys_tbl;
    double c2[5][5];
    if (lc > 0 && le > 0) {
        for (int c = 0; c < nc_c; c++)
            c2[_OS_POW[c_start + c][1]][_OS_POW[c_start + c][2]] = c_cart[c];
    }
    double ix[5][7][6], iy[5][7][6], iz[5][7][6];
    double ux[5][5][7][6], uy[5][7][7][6];
    for (int32_t p = p0; p < p1; p++) {
        const double *restrict pp = s->os_pp + (int64_t)p * 12;
        const double z = pp[0], h_iz = 0.5 * pp[1];
        const double pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
        const double pax = pp[p_off], pay = pp[p_off + 1], paz = pp[p_off + 2];
        const double fab = pp[11];
        const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
        for (int32_t a = a0; a < a1; a++) {
            const double *restrict ap = s->os_ap + (int64_t)a * 3;
            stream_os_rys_1d(rtbl, le, lc, nr, z, h_iz, ap[0], 0.5 * ap[1], fab * ap[2],
                pcx, pcy, pcz, r2, pax, pay, paz, ix, iy, iz);
            if (lc == 0) {
                const double c0 = c_cart[0];
                for (int e = 0; e < n_e; e++) {
                    const int ex = _OS_POW[e_start + e][0], ey = _OS_POW[e_start + e][1], ez = _OS_POW[e_start + e][2];
                    os_v2_t vacc = _OS_V2_SET1(0.0);
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        const os_v2_t pxy = _OS_V2_MUL(_OS_V2_LOAD(ix[0][ex] + r), _OS_V2_LOAD(iy[0][ey] + r));
                        vacc = _OS_V2_FMA(vacc, pxy, _OS_V2_LOAD(iz[0][ez] + r));
                    }
                    je[e] += c0 * _OS_V2_SUM(vacc);
                }
                continue;
            }
            if (le == 0) {
                os_v2_t vacc = _OS_V2_SET1(0.0);
                for (int c = 0; c < nc_c; c++) {
                    const int cx = _OS_POW[c_start + c][0], cy = _OS_POW[c_start + c][1], cz = _OS_POW[c_start + c][2];
                    const os_v2_t vc = _OS_V2_SET1(c_cart[c]);
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        const os_v2_t pxy = _OS_V2_MUL(_OS_V2_LOAD(ix[cx][0] + r), _OS_V2_LOAD(iy[cy][0] + r));
                        vacc = _OS_V2_FMA(vacc, vc, _OS_V2_MUL(pxy, _OS_V2_LOAD(iz[cz][0] + r)));
                    }
                }
                je[0] += _OS_V2_SUM(vacc);
                continue;
            }
            for (int cz = 0; cz <= lc; cz++) {
                for (int cy = 0; cy <= lc - cz; cy++) {
                    const int cx = lc - cy - cz;
                    const os_v2_t vcv = _OS_V2_SET1(c2[cy][cz]);
                    for (int ex = 0; ex <= le; ex++) {
                        double *restrict dst = ux[cz][cy][ex];
                        const double *restrict gx = ix[cx][ex];
                        for (int v = 0; v < nv; v++) {
                            const int r = v * 2;
                            _OS_V2_STORE(dst + r, _OS_V2_MUL(vcv, _OS_V2_LOAD(gx + r)));
                        }
                    }
                }
            }
            for (int cz = 0; cz <= lc; cz++) {
                for (int ex = 0; ex <= le; ex++) {
                    for (int ey = 0; ey <= le - ex; ey++) {
                        double *restrict dst = uy[cz][ex][ey];
                        for (int v = 0; v < nv; v++) {
                            const int r = v * 2;
                            os_v2_t acc = _OS_V2_MUL(_OS_V2_LOAD(ux[cz][0][ex] + r), _OS_V2_LOAD(iy[0][ey] + r));
                            for (int cy = 1; cy <= lc - cz; cy++)
                                acc = _OS_V2_FMA(acc, _OS_V2_LOAD(ux[cz][cy][ex] + r), _OS_V2_LOAD(iy[cy][ey] + r));
                            _OS_V2_STORE(dst + r, acc);
                        }
                    }
                }
            }
            for (int e = 0; e < n_e; e++) {
                const int ex = _OS_POW[e_start + e][0];
                const int ey = _OS_POW[e_start + e][1];
                const int ez = _OS_POW[e_start + e][2];
                os_v2_t vacc = _OS_V2_SET1(0.0);
                for (int cz = 0; cz <= lc; cz++) {
                    const double *restrict src = uy[cz][ex][ey];
                    const double *restrict gz = iz[cz][ez];
                    for (int v = 0; v < nv; v++) {
                        const int r = v * 2;
                        vacc = _OS_V2_FMA(vacc, _OS_V2_LOAD(src + r), _OS_V2_LOAD(gz + r));
                    }
                }
                je[e] += _OS_V2_SUM(vacc);
            }
        }
    }
}

static inline void stream_os_3c(const gdft_df_stream *s, int32_t r, int32_t ak, uint8_t pt, uint8_t at,
    double kx, double ky, double kz, double *restrict blk) {
    const int32_t p0 = s->os_p_bnds[r], p1 = s->os_p_bnds[r + 1];
    const int32_t a0 = s->os_a_bnds[ak], a1 = s->os_a_bnds[ak + 1];

    if (at == 2) {
        stream_os_3c_d(s, p0, p1, a0, a1, pt, kx, ky, kz, blk);
        return;
    }
    const double *restrict tbl = s->boys_tbl;
    const uint8_t key = (uint8_t)((pt << 1) | at);
    if (key == 0) { /* (s,s|s) */
        double sum = 0.0;
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], px = pp[2] - kx, py = pp[3] - ky, pz = pp[4] - kz, fab = pp[11];
            const double r2 = px * px + py * py + pz * pz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2];
                const double iza = 1.0 / (z + al);
                const double t = z * al * iza * r2;
                sum += fab * fac_a * sqrt(iza) * os_boys_single(tbl, 0, t);
            }
        }
        blk[0] = sum;
        return;
    }
    if (key == 1) { /* (s,s|p) */
        double o0 = 0.0, o1 = 0.0, o2 = 0.0;
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz, fab = pp[11];
            const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2];
                const double iza = 1.0 / (z + al);
                const double t = z * al * iza * r2;
                const double w = fab * fac_a * sqrt(iza) * z * iza * os_boys_single(tbl, 1, t);
                o0 += pcx * w;
                o1 += pcy * w;
                o2 += pcz * w;
            }
        }
        blk[0] = o0;
        blk[1] = o1;
        blk[2] = o2;
        return;
    }
    if (key == 2 || key == 4) { /* (s,p|s) or (p,s|s) */
        const int off = (key == 4) ? 5 : 8;
        double o0 = 0.0, o1 = 0.0, o2 = 0.0;
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
            const double dx = pp[off], dy = pp[off + 1], dz = pp[off + 2], fab = pp[11];
            const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2];
                const double iza = 1.0 / (z + al);
                const double t = z * al * iza * r2;
                double f[2];
                os_boys_eval(tbl, 1, t, f);
                const double pref = fab * fac_a * sqrt(iza);
                const double f0 = pref * f[0], f1 = -al * iza * pref * f[1];
                o0 += dx * f0 + pcx * f1;
                o1 += dy * f0 + pcy * f1;
                o2 += dz * f0 + pcz * f1;
            }
        }
        blk[0] = o0;
        blk[1] = o1;
        blk[2] = o2;
        return;
    }
    if (key == 3 || key == 5) { /* (s,p|p) or (p,s|p) -> blk[c*3 + a] */
        const int off = (key == 5) ? 5 : 8;
        double out[9] = { 0 };
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
            const double da[3] = { pp[off], pp[off + 1], pp[off + 2] };
            const double fab = pp[11];
            const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2];
                const double iza = 1.0 / (z + al);
                const double t = z * al * iza * r2;
                double f[3];
                os_boys_eval(tbl, 2, t, f);
                const double pref = fab * fac_a * sqrt(iza);
                const double f1 = pref * f[1], f2 = pref * f[2];
                const double z_iza = z * iza, al_iza = -al * iza;
                const double wc[3] = { z_iza * pcx, z_iza * pcy, z_iza * pcz };
                const double wp[3] = { al_iza * pcx, al_iza * pcy, al_iza * pcz };
                const double d_term = 0.5 * iza * f1;
                for (int c = 0; c < 3; c++) {
                    const double wcf1 = wc[c] * f1, wcf2 = wc[c] * f2;
                    out[c * 3 + 0] += da[0] * wcf1 + wp[0] * wcf2;
                    out[c * 3 + 1] += da[1] * wcf1 + wp[1] * wcf2;
                    out[c * 3 + 2] += da[2] * wcf1 + wp[2] * wcf2;
                    out[c * 3 + c] += d_term;
                }
            }
        }
        memcpy(blk, out, sizeof(out));
        return;
    }
    if (key == 6) { /* (p,p|s) -> blk[a*3 + b] */
        double out[9] = { 0 };
        for (int32_t p = p0; p < p1; p++) {
            const double *restrict pp = s->os_pp + (int64_t)p * 12;
            const double z = pp[0], iz = pp[1], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
            const double pa[3] = { pp[5], pp[6], pp[7] };
            const double pb[3] = { pp[8], pp[9], pp[10] };
            const double fab = pp[11];
            const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
            for (int32_t a = a0; a < a1; a++) {
                const double *restrict ap = s->os_ap + (int64_t)a * 3;
                const double al = ap[0], fac_a = ap[2];
                const double iza = 1.0 / (z + al);
                const double t = z * al * iza * r2;
                double f[3];
                os_boys_eval(tbl, 2, t, f);
                const double pref = fab * fac_a * sqrt(iza);
                const double f0 = pref * f[0], f1 = pref * f[1], f2 = pref * f[2];
                const double al_iza = -al * iza;
                const double wp[3] = { al_iza * pcx, al_iza * pcy, al_iza * pcz };
                const double v0[3] = { pb[0] * f0 + wp[0] * f1, pb[1] * f0 + wp[1] * f1, pb[2] * f0 + wp[2] * f1 };
                const double v1[3] = { pb[0] * f1 + wp[0] * f2, pb[1] * f1 + wp[1] * f2, pb[2] * f1 + wp[2] * f2 };
                const double d_term = 0.5 * iz * (f0 - al * iza * f1);
                for (int ia = 0; ia < 3; ia++) {
                    out[ia * 3 + 0] += pa[ia] * v0[0] + wp[ia] * v1[0];
                    out[ia * 3 + 1] += pa[ia] * v0[1] + wp[ia] * v1[1];
                    out[ia * 3 + 2] += pa[ia] * v0[2] + wp[ia] * v1[2];
                    out[ia * 3 + ia] += d_term;
                }
            }
        }
        memcpy(blk, out, sizeof(out));
        return;
    }
    /* key == 7: (p,p|p) -> blk[c*9 + a*3 + b] */
    double out[27] = { 0 };
    for (int32_t p = p0; p < p1; p++) {
        const double *restrict pp = s->os_pp + (int64_t)p * 12;
        const double z = pp[0], iz = pp[1], pcx = pp[2] - kx, pcy = pp[3] - ky, pcz = pp[4] - kz;
        const double pa[3] = { pp[5], pp[6], pp[7] };
        const double pb[3] = { pp[8], pp[9], pp[10] };
        const double fab = pp[11];
        const double r2 = pcx * pcx + pcy * pcy + pcz * pcz;
        for (int32_t a = a0; a < a1; a++) {
            const double *restrict ap = s->os_ap + (int64_t)a * 3;
            const double al = ap[0], fac_a = ap[2];
            const double iza = 1.0 / (z + al);
            const double t = z * al * iza * r2;
            double f[4];
            os_boys_eval(tbl, 3, t, f);
            const double pref = fab * fac_a * sqrt(iza);
            const double f1 = pref * f[1], f2 = pref * f[2], f3 = pref * f[3];
            const double al_iza = -al * iza, z_iza = z * iza, h_iza = 0.5 * iza;
            const double wp[3] = { al_iza * pcx, al_iza * pcy, al_iza * pcz };
            const double wc[3] = { z_iza * pcx, z_iza * pcy, z_iza * pcz };
            const double v10[3] = { pa[0] * f1 + wp[0] * f2, pa[1] * f1 + wp[1] * f2, pa[2] * f1 + wp[2] * f2 };
            const double v01[3] = { pb[0] * f1 + wp[0] * f2, pb[1] * f1 + wp[1] * f2, pb[2] * f1 + wp[2] * f2 };
            const double v02[3] = { pb[0] * f2 + wp[0] * f3, pb[1] * f2 + wp[1] * f3, pb[2] * f2 + wp[2] * f3 };
            const double d_ab = 0.5 * iz * (f1 - al * iza * f2);
            double v11[9];
            for (int ia = 0; ia < 3; ia++) {
                v11[ia * 3 + 0] = pa[ia] * v01[0] + wp[ia] * v02[0];
                v11[ia * 3 + 1] = pa[ia] * v01[1] + wp[ia] * v02[1];
                v11[ia * 3 + 2] = pa[ia] * v01[2] + wp[ia] * v02[2];
                v11[ia * 3 + ia] += d_ab;
            }
            for (int c = 0; c < 3; c++) {
                const double wcc = wc[c];
                double *restrict oc = out + c * 9;
                for (int t9 = 0; t9 < 9; t9++)
                    oc[t9] += wcc * v11[t9];
                for (int ib = 0; ib < 3; ib++)
                    oc[c * 3 + ib] += h_iza * v01[ib];
                for (int ia = 0; ia < 3; ia++)
                    oc[ia * 3 + c] += h_iza * v10[ia];
            }
        }
    }
    memcpy(blk, out, sizeof(out));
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
    double *rtbl = malloc((size_t)(_OS_RYS_NSEG * _OS_RYS_TOT_R * 2 * _OS_RYS_NN) * sizeof(double));
    if (!tbl || !rtbl) {
        free(tbl);
        free(rtbl);
        return;
    }
    os_boys_init_tbl(tbl);
    os_rys_init_tbl(rtbl);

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
        free(rtbl);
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
        free(rtbl);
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
        free(rtbl);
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
        if (bk[3] == 1 && (is_sph_basis ? (bk[1] <= 4) : (bk[1] <= 1))) {
            a_type[ak] = (uint8_t)bk[1];
            tot_ap += bk[2];
        } else {
            a_type[ak] = 255;
        }
    }
    a_bnds[naxsh] = (int32_t)tot_ap;

    double *os_pp = calloc((size_t)(tot_pp > 0 ? tot_pp : 1) * 12, sizeof(double));
    double *os_ap = malloc((size_t)(tot_ap > 0 ? tot_ap : 1) * 3 * sizeof(double));
    if (!os_pp || !os_ap) {
        free(tbl);
        free(rtbl);
        free(p_bnds);
        free(p_type);
        free(a_bnds);
        free(a_type);
        free(os_pp);
        free(os_ap);
        return;
    }

    int64_t pos_p = 0;
    for (int64_t r = 0; r < nact; r++) {
        if (p_type[r] == 255)
            continue;
        const int *bi = s->bas + (int64_t)s->pairs[r].i * 8;
        const int *bj = s->bas + (int64_t)s->pairs[r].j * 8;
        const double *ri = s->env + s->atm[bi[0] * 6 + 1], *rj = s->env + s->atm[bj[0] * 6 + 1];
        const double *ei = s->env + bi[5], *ci = s->env + bi[6];
        const double *ej = s->env + bj[5], *cj = s->env + bj[6];
        const double r2ij = (ri[0] - rj[0]) * (ri[0] - rj[0]) + (ri[1] - rj[1]) * (ri[1] - rj[1]) + (ri[2] - rj[2]) * (ri[2] - rj[2]);
        const double ni_f = (bi[1] == 0) ? fac_s : ((bi[1] == 1) ? fac_p : 1.0);
        const double nj_f = (bj[1] == 0) ? fac_s : ((bj[1] == 1) ? fac_p : 1.0);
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
                const double px = (ei[p] * ri[0] + ej[q] * rj[0]) * iz;
                const double py = (ei[p] * ri[1] + ej[q] * rj[1]) * iz;
                const double pz = (ei[p] * ri[2] + ej[q] * rj[2]) * iz;
                double *dst = os_pp + pos_p * 12;
                dst[0] = z;
                dst[1] = iz;
                dst[2] = px;
                dst[3] = py;
                dst[4] = pz;
                dst[5] = px - ri[0];
                dst[6] = py - ri[1];
                dst[7] = pz - ri[2];
                dst[8] = px - rj[0];
                dst[9] = py - rj[1];
                dst[10] = pz - rj[2];
                dst[11] = ci[p] * cj[q] * nij_fac * iz * exp(-arg);
                pos_p++;
            }
        }
    }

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
    s->rys_tbl = rtbl;
    s->os_p_bnds = p_bnds;
    s->os_p_type = p_type;
    s->os_pp = os_pp;
    s->os_a_bnds = a_bnds;
    s->os_a_type = a_type;
    s->os_ap = os_ap;
    s->os_is_sph = is_sph_basis;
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
    free(s->rys_tbl);
    free(s->os_p_bnds);
    free(s->os_p_type);
    free(s->os_pp);
    free(s->os_a_bnds);
    free(s->os_a_type);
    free(s->os_ap);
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

static void stream_prep_de_pack(const gdft_df_stream *s, const stream_proj_pair_t *pord, int64_t np,
    const double *dpack_full, int64_t tot_nij, int64_t cnt, double *de_pack) {
    for (int64_t r = 0; r < np; r++) {
        const int32_t ri = pord[r].r_idx;
        const uint8_t pt = s->os_p_type[ri];
        if (pt > 15)
            continue;
        const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt], swapped = (la < lb);
        const int32_t p0 = s->os_p_bnds[ri], p1 = s->os_p_bnds[ri + 1];
        double ab[3] = { 0.0, 0.0, 0.0 };
        if (p0 < p1) {
            const double *pp0 = s->os_pp + (int64_t)p0 * 12;
            const double sgn = swapped ? -1.0 : 1.0;
            ab[0] = sgn * (pp0[8] - pp0[5]);
            ab[1] = sgn * (pp0[9] - pp0[6]);
            ab[2] = sgn * (pp0[10] - pp0[7]);
        }
        for (int64_t m = 0; m < cnt; m++)
            stream_os_d2e(dpack_full + m * tot_nij + pord[r].d_off, la, lb, swapped, s->os_is_sph, ab,
                de_pack + (m * np + r) * 74);
    }
}

void gdft_3c_stream_proj(const gdft_blas *blas, const void *stream, const double *dens, int64_t cnt, double *proj, int64_t nthreads) {
    (void)blas;
    GDFT_SPAN_FN("ints");
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t tot_nij = s->tot_nij;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const double tol = s->tol, d_tol = tol * s->cfg.dtol_fac, max_qk_st = s->max_qk_stream;
    int *atm = s->atm, *bas = s->bas;
    const int64_t natm = s->natm, nbas = s->nbas;
    double *env = s->env;
    memset(proj, 0, (size_t)(cnt * naux) * sizeof(double));
    if (nact == 0 || naxsh == 0 || cnt <= 0)
        return;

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
    double *de_pack = NULL;
    if (s->os_ready && np > 0) {
        de_pack = gdft_take((size_t)(cnt * np * 74) * sizeof(double));
        stream_prep_de_pack(s, pord, np, dpack_full, tot_nij, cnt, de_pack);
    }

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
        double *acc = scr(6, cnt * max);
        double *acc_c = scr(7, cnt * 15);
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            const stream_aux_t ax = s->aux[ak];
            const double qk = ax.qk;
            if (np == 0 || max_qd * qk < d_tol || s->max_qp * qk < tol)
                continue;
            const int64_t k = ax.sh, k0 = ax.k0, nk = ax.nk;
            const uint8_t at = s->os_ready ? s->os_a_type[ak] : 255;
            const int32_t a0 = (at <= 4) ? s->os_a_bnds[ak] : 0;
            const int32_t a1 = (at <= 4) ? s->os_a_bnds[ak + 1] : 0;
            const int nc_c = (at <= 4) ? _MARIJ_CART_N[at] : 0;
            const uint8_t *far_c = (s->marij_ready && ax.bin < _MARIJ_NBINS)
                ? (s->marij_far_at + ((int64_t)ax.atm * _MARIJ_NBINS + ax.bin) * s->marij_ncells) : NULL;
            memset(acc, 0, (size_t)(cnt * nk) * sizeof(double));
            if (nc_c > 0)
                memset(acc_c, 0, (size_t)(cnt * nc_c) * sizeof(double));
            int has_hgp = 0;
            if (cnt == 1) {
                for (int64_t r = 0; r < np; r++) {
                    if (pord[r].qd * qk < d_tol)
                        break;
                    if (pord[r].q * qk < tol)
                        continue;
                    if (far_c && pord[r].bin < _MARIJ_NBINS && ((far_c[pord[r].atm] >> pord[r].bin) & 1u))
                        continue;
                    if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                            pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                        continue;
                    const int32_t ri = pord[r].r_idx;
                    const uint8_t pt = s->os_ready ? s->os_p_type[ri] : 255;
                    if (pt <= 15 && at <= 4) {
                        if (pt > 3 || at > 2 || (at == 2 && !s->os_is_sph)) {
                            stream_os_3c_proj_hgp(s, s->os_p_bnds[ri], s->os_p_bnds[ri + 1], a0, a1,
                                pt, at, ax.x, ax.y, ax.z, de_pack + r * 74, acc_c);
                            has_hgp = 1;
                            continue;
                        }
                        stream_os_3c(s, ri, (int32_t)ak, pt, at, ax.x, ax.y, ax.z, blk);
                    } else {
                        int shs[3] = { pord[r].j, pord[r].i, (int)k };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                    }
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
#pragma omp simd reduction(+ : sum)
                            for (int64_t t = 0; t < nij; t++)
                                sum += cb[t] * dp[t];
                            acc[c] += sum;
                        }
                    }
                }
                if (has_hgp) {
                    if (s->os_is_sph && at >= 2) {
                        double spk[9];
                        os_c2s_k_blk(acc_c, (int)at, 1, spk);
                        for (int64_t c = 0; c < nk; c++)
                            acc[c] += spk[c];
                    } else {
                        for (int64_t c = 0; c < nk; c++)
                            acc[c] += acc_c[c];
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
                    if (far_c && pord[r].bin < _MARIJ_NBINS && ((far_c[pord[r].atm] >> pord[r].bin) & 1u))
                        continue;
                    if (stream_qqr_skip(pord[r].qd, ax.mp_q, ax.l,
                            pord[r].px - ax.x, pord[r].py - ax.y, pord[r].pz - ax.z, pord[r].ext + ax.ext, d_tol))
                        continue;
                    const int32_t ri = pord[r].r_idx;
                    const uint8_t pt = s->os_ready ? s->os_p_type[ri] : 255;
                    if (pt <= 15 && at <= 4) {
                        if (pt > 3 || at > 2 || (at == 2 && !s->os_is_sph)) {
                            for (int64_t m = 0; m < cnt; m++)
                                stream_os_3c_proj_hgp(s, s->os_p_bnds[ri], s->os_p_bnds[ri + 1], a0, a1,
                                    pt, at, ax.x, ax.y, ax.z, de_pack + (m * np + r) * 74, acc_c + m * nc_c);
                            has_hgp = 1;
                            continue;
                        }
                        stream_os_3c(s, ri, (int32_t)ak, pt, at, ax.x, ax.y, ax.z, blk);
                    } else {
                        int shs[3] = { pord[r].j, pord[r].i, (int)k };
                        if (!INTG(fn3, blk, shs, env, opt, work))
                            continue;
                    }
                    const int64_t nij = pord[r].nij;
                    for (int64_t m = 0; m < cnt; m++) {
                        const double *restrict dp = dpack_full + m * tot_nij + pord[r].d_off;
                        double *restrict am = acc + m * nk;
                        for (int64_t c = 0; c < nk; c++) {
                            const double *restrict cb = blk + c * nij;
                            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                            for (int64_t t = 0; t < nij; t++)
                                sum += cb[t] * dp[t];
                            am[c] += sum;
                        }
                    }
                }
                for (int64_t m = 0; m < cnt; m++) {
                    double *restrict am = acc + m * nk;
                    if (has_hgp) {
                        if (s->os_is_sph && at >= 2) {
                            double spk[9];
                            os_c2s_k_blk(acc_c + m * nc_c, (int)at, 1, spk);
                            for (int64_t c = 0; c < nk; c++)
                                am[c] += spk[c];
                        } else {
                            const double *restrict cm = acc_c + m * nc_c;
                            for (int64_t c = 0; c < nk; c++)
                                am[c] += cm[c];
                        }
                    }
                    double *restrict outk = proj + m * naux + k0;
                    for (int64_t c = 0; c < nk; c++)
                        outk[c] += am[c];
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void stream_prep_c_cart(const gdft_df_stream *s, const stream_acc_aux_t *aord, int64_t na,
    const double *proj, int64_t naux, int64_t cnt, double *c_cart_all) {
    for (int64_t a = 0; a < na; a++) {
        const uint8_t at = s->os_a_type[aord[a].ak_idx];
        if (at > 4)
            continue;
        for (int64_t m = 0; m < cnt; m++)
            os_s2c_k(proj + m * naux + aord[a].k0, (int)at, s->os_is_sph, c_cart_all + (m * na + a) * 15);
    }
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

void gdft_3c_stream_acc(const gdft_blas *blas, const void *stream, const double *proj, int64_t cnt, double *coul, int64_t nthreads) {
    (void)blas;
    GDFT_SPAN_FN("ints");
    const gdft_df_stream *s = (const gdft_df_stream *)stream;
    const int64_t n = s->n, nn = n * n, naux = s->naux, nact = s->nact, naxsh = s->naxsh;
    const int64_t max = s->max_sh, wsize = s->w3, fn3 = s->fn3, opt = (int64_t)s->opt;
    const double tol = s->tol, d_tol = tol * s->cfg.dtol_fac, max_qp = s->max_qp;
    int *atm = s->atm, *bas = s->bas;
    const int64_t natm = s->natm, nbas = s->nbas;
    double *env = s->env;
    memset(coul, 0, (size_t)(cnt * nn) * sizeof(double));
    if (nact == 0 || naxsh == 0 || cnt <= 0)
        return;

    const gdft_mark mk = gdft_arena_mark();
    const int64_t nb_tot = s->marij_ncells * _MARIJ_NBINS;
    double *w_all = NULL;
    if (s->marij_ready) {
        w_all = gdft_take((size_t)(cnt * nb_tot * _MARIJ_NCOMP) * sizeof(double));
        marij_stream_acc(s, proj, cnt, w_all, nthreads);
    }

    stream_acc_aux_t *aord = gdft_take((size_t)naxsh * sizeof(stream_acc_aux_t));
    int64_t na = 0;
    for (int64_t a = 0; a < naxsh; a++) {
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
        if (cmax > 0.0 && max_qp * ax.qk * cmax >= d_tol) {
            aord[na++] = (stream_acc_aux_t) {
                ax.qk * cmax, ax.qk, ax.mp_q * cmax, ax.x, ax.y, ax.z, ax.ext, ax.sh, ax.k0, ax.nk, ax.l, ax.atm, ax.bin, (int32_t)a
            };
        }
    }
    if (na > 1)
        qsort(aord, (size_t)na, sizeof(stream_acc_aux_t), cmp_stream_acc_aux);
    const double max_qc = na > 0 ? aord[0].qc : 0.0;
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
    double *c_cart_all = NULL;
    if (s->os_ready && na > 0) {
        c_cart_all = gdft_take((size_t)(cnt * na * 15) * sizeof(double));
        stream_prep_c_cart(s, aord, na, proj, naux, cnt, c_cart_all);
    }

#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
        double *tot = scr(6, cnt * max * max);
        double *je_buf = scr(7, cnt * 74);
#pragma omp for schedule(dynamic, 8)
        for (int64_t r = 0; r < nact; r++) {
            const pair3c_t p = s->pairs[r];
            const stream_pair_geo_t pg = s->pgeo[r];
            const double qp = p.q;
            const int64_t i = p.i, j = p.j, i0 = p.i0, j0 = p.j0, ni = p.ni, nj = p.nj, nij = ni * nj;
            const int do_stream = (na > 0 && qp * max_qc >= d_tol);
            const int do_marij = (w_all != NULL && pg.mp_off >= 0);
            if (!do_stream && !do_marij)
                continue;
            memset(tot, 0, (size_t)(cnt * nij) * sizeof(double));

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
                const uint64_t *far_row = (s->marij_ready && pg.bin < _MARIJ_NBINS)
                    ? (s->marij_far + (int64_t)pg.atm * natm) : NULL;
                const int bp_sh = pg.bin * _MARIJ_NBINS;
                const uint8_t pt = s->os_ready ? s->os_p_type[r] : 255;
                const int32_t p0 = (pt <= 15) ? s->os_p_bnds[r] : 0;
                const int32_t p1 = (pt <= 15) ? s->os_p_bnds[r + 1] : 0;
                int has_hgp = 0;
                if (pt <= 15) {
                    const int la = _OS_PT_LA[pt], lb = _OS_PT_LB[pt];
                    const int lhi = (la < lb) ? lb : la;
                    const int n_e = _OS_OFF[la + lb + 1] - _OS_OFF[lhi];
                    memset(je_buf, 0, (size_t)(cnt * n_e) * sizeof(double));
                }
                if (cnt == 1) {
                    for (int64_t a = 0; a < na; a++) {
                        if (qp * aord[a].qc < d_tol)
                            break;
                        if (qp * aord[a].qk < tol)
                            continue;
                        if (far_row && aord[a].bin < _MARIJ_NBINS
                            && ((far_row[aord[a].atm] >> (bp_sh + aord[a].bin)) & 1ULL))
                            continue;
                        if (stream_qqr_skip(qp, aord[a].mp_c, aord[a].l,
                                pg.px - aord[a].x, pg.py - aord[a].y, pg.pz - aord[a].z, pg.ext + aord[a].ext, d_tol))
                            continue;
                        const int32_t aki = aord[a].ak_idx;
                        const uint8_t at = s->os_ready ? s->os_a_type[aki] : 255;
                        if (pt <= 15 && at <= 4) {
                            if (pt > 3 || at > 2 || (at == 2 && !s->os_is_sph)) {
                                stream_os_3c_acc_hgp(s, p0, p1, s->os_a_bnds[aki], s->os_a_bnds[aki + 1],
                                    pt, at, aord[a].x, aord[a].y, aord[a].z, c_cart_all + a * 15, je_buf);
                                has_hgp = 1;
                                continue;
                            }
                            stream_os_3c(s, (int32_t)r, aki, pt, at, aord[a].x, aord[a].y, aord[a].z, blk);
                        } else {
                            int shs[3] = { (int)j, (int)i, aord[a].sh };
                            if (!INTG(fn3, blk, shs, env, opt, work))
                                continue;
                        }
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
#pragma omp simd
                                for (int64_t t = 0; t < nij; t++)
                                    tot[t] += cb[t] * pc;
                            }
                        }
                    }
                } else {
                    const int la = (pt <= 15) ? _OS_PT_LA[pt] : 0;
                    const int lb = (pt <= 15) ? _OS_PT_LB[pt] : 0;
                    const int lhi = (la < lb) ? lb : la;
                    const int n_e = (pt <= 15) ? (_OS_OFF[la + lb + 1] - _OS_OFF[lhi]) : 0;
                    for (int64_t a = 0; a < na; a++) {
                        if (qp * aord[a].qc < d_tol)
                            break;
                        if (qp * aord[a].qk < tol)
                            continue;
                        if (far_row && aord[a].bin < _MARIJ_NBINS
                            && ((far_row[aord[a].atm] >> (bp_sh + aord[a].bin)) & 1ULL))
                            continue;
                        if (stream_qqr_skip(qp, aord[a].mp_c, aord[a].l,
                                pg.px - aord[a].x, pg.py - aord[a].y, pg.pz - aord[a].z, pg.ext + aord[a].ext, d_tol))
                            continue;
                        const int32_t aki = aord[a].ak_idx;
                        const uint8_t at = s->os_ready ? s->os_a_type[aki] : 255;
                        if (pt <= 15 && at <= 4) {
                            if (pt > 3 || at > 2 || (at == 2 && !s->os_is_sph)) {
                                for (int64_t m = 0; m < cnt; m++)
                                    stream_os_3c_acc_hgp(s, p0, p1, s->os_a_bnds[aki], s->os_a_bnds[aki + 1],
                                        pt, at, aord[a].x, aord[a].y, aord[a].z,
                                        c_cart_all + (m * na + a) * 15, je_buf + m * n_e);
                                has_hgp = 1;
                                continue;
                            }
                            stream_os_3c(s, (int32_t)r, aki, pt, at, aord[a].x, aord[a].y, aord[a].z, blk);
                        } else {
                            int shs[3] = { (int)j, (int)i, aord[a].sh };
                            if (!INTG(fn3, blk, shs, env, opt, work))
                                continue;
                        }
                        const int64_t nk = aord[a].nk, k0 = aord[a].k0;
                        for (int64_t m = 0; m < cnt; m++) {
                            const double *restrict pv = proj + m * naux + k0;
                            double *restrict tm = tot + m * nij;
                            for (int64_t c = 0; c < nk; c++) {
                                const double pc = pv[c];
                                const double *restrict cb = blk + c * nij;
#pragma omp simd
                                for (int64_t t = 0; t < nij; t++)
                                    tm[t] += cb[t] * pc;
                            }
                        }
                    }
                }
                if (has_hgp)
                    stream_acc_hrr_add(s, pt, p0, p1, je_buf, cnt, nij, tot);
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
    (void)nth;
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
    (void)nth;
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
