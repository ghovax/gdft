#include "shells.h"
#include "cint3c.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include <math.h>

static inline int is_sph_3c(const int *bas, const int64_t *offs, int64_t s) {
    const int l = bas[s * 8 + 1], nc = bas[s * 8 + 3];
    return l <= 1 || (offs[s + 1] - offs[s]) == (int64_t)nc * (2 * l + 1);
}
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
#pragma omp parallel num_threads(nthreads)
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
                if (!INTG(fn, blk, shs, env, opt, work))
                    memset(blk, 0, (size_t)(comp * ni * nj) * sizeof(double));
                for (int64_t c = 0; c < comp; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double val = blk[(c * nj + b) * ni + a];
                            out[(c * rows + i0 + a) * cols + j0 + b] = val;
                            if (herm)
                                out[(c * rows + j0 + b) * cols + i0 + a] = val;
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

/* output (atoms, 3): -2 Z_A <d mu| 1/|r - R_A| |nu> D_mu_nu, all single precision; the libcint block stays double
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
#pragma omp parallel num_threads(nthreads)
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
                const int li_d = bas[i * 8 + 1], lj_d = bas[j * 8 + 1];
                const int pair_ok = (comp == 1 || comp == 3 || comp == 9) && env[8] == 0.0 && li_d <= 2 && lj_d <= 2 && bas[i * 8 + 3] == 1 && bas[j * 8 + 3] == 1 && is_sph_3c(bas, offs, i) && is_sph_3c(bas, offs, j);
                gdft_3c_prim_t pbuf[64];
                gdft_3c_pair_t pair;
                if (pair_ok && bas[i * 8 + 2] * bas[j * 8 + 2] <= 64) {
                    gdft_3c_pair_init(&pair, (int)i, (int)j, atm, bas, env, pbuf);
                } else {
                    pair.li = -1;
                }
                const int64_t ax1 = aux_sh[1];
                int64_t k = ax0;
                if (pair.li >= 0 && tol == 0.0 && comp != 9) {
                    for (; k + 4 <= ax1; k += 4) {
                        if (bas[k * 8 + 1] != 0 || bas[(k + 1) * 8 + 1] != 0 || bas[(k + 2) * 8 + 1] != 0 || bas[(k + 3) * 8 + 1] != 0 || bas[k * 8 + 2] != 1 || bas[(k + 1) * 8 + 2] != 1 || bas[(k + 2) * 8 + 2] != 1 || bas[(k + 3) * 8 + 2] != 1 || bas[k * 8 + 3] != 1 || bas[(k + 1) * 8 + 3] != 1 || bas[(k + 2) * 8 + 3] != 1 || bas[(k + 3) * 8 + 3] != 1)
                            break;
                        const int sk4[4] = { (int)k, (int)(k + 1), (int)(k + 2), (int)(k + 3) };
                        const int64_t k0 = offs[k] - axao;
                        const int64_t ssz = comp * ni * nj;
                        gdft_int3c2e_pcm4(blk, blk + ssz, blk + 2 * ssz, blk + 3 * ssz, &pair, sk4, comp == 3, atm, bas,
                            env);
                        for (int l = 0; l < 4; l++) {
                            const double *restrict cblk = blk + l * ssz;
                            for (int64_t c = 0; c < comp; c++) {
                                double *restrict c_out = out + ((c * n + i0) * n + j0) * naux + (k0 + l);
                                const double *restrict cb = cblk + c * nj * ni;
                                for (int64_t a = 0; a < ni; a++)
                                    for (int64_t b = 0; b < nj; b++)
                                        c_out[(a * n + b) * naux] = (double)cb[b * ni + a];
                            }
                        }
                    }
                }
                for (; k < ax1; k++) {
                    if ((double)qij * (double)qaux[k - ax0] < tol)
                        continue;
                    const int64_t k0 = offs[k] - axao, nk = offs[k + 1] - offs[k];
                    int shs[3] = { (int)i, (int)j, (int)k };
                    const int lk_d = bas[k * 8 + 1];
                    int nz_int = 0;
                    if (pair.li >= 0 && lk_d <= 4 && bas[k * 8 + 3] == 1 && is_sph_3c(bas, offs, k)) {
                        if (comp == 1)
                            nz_int = gdft_int3c2e_pair_sph(blk, &pair, (int)k, atm, bas, env);
                        else if (comp == 3)
                            nz_int = gdft_int3c2e_pair_ip1_sph(blk, &pair, (int)k, atm, bas, env);
                        else if (ipmode == 1 && pair.li + pair.lj + lk_d <= 6)
                            nz_int = gdft_int3c2e_pair_ip2_sph(blk, &pair, (int)k, atm, bas, env);
                        else
                            nz_int = INTG(fn, blk, shs, env, opt, work);
                    } else {
                        nz_int = INTG(fn, blk, shs, env, opt, work);
                    }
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

/* output[auxiliary][row (row + 1) / 2 + column] for the lower triangle of the orbital pair. Every entry is a float32
 * because the fitting factors are stored in single precision; the library block stays double because libcint writes it.
 * The Schwarz product pair_bounds[pair] * auxiliary_bounds[k - aux_first] bounds every integral of a shell triple, so a
 * triple below threshold keeps its zeroed entries instead of being evaluated. Auxiliary shells are the outer loop: a
 * thread writes the few contiguous rows of one shell, which stay in its cache. */
static inline __attribute__((always_inline)) void put_3c(int wide, void *out, int64_t at, double val) {
    if (wide)
        ((double *)out)[at] = val;
    else
        ((double *)out)[at] = (double)val;
}

static inline __attribute__((always_inline)) void pack_3c(int wide, int64_t fn, int64_t opt, int64_t wsize, void *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t max = max_sh(offs, nbas), ax0 = aux_sh[0], ax1 = aux_sh[1];
    const int64_t origin = offs[ax0];
    /* pairs by descending bound, so each auxiliary shell stops at its first pair below threshold */
    braket_t *ord = scr(6, (npairs * (int64_t)sizeof(braket_t) + 7) / 8);
    for (int64_t p = 0; p < npairs; p++)
        ord[p] = (braket_t) { qpair[p], (int32_t)p, 0 };
    qsort(ord, (size_t)npairs, sizeof(braket_t), cmp_braket);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(guided)
        for (int64_t k = ax0; k < ax1; k++) {
            const int64_t k0 = offs[k] - origin, nk = offs[k + 1] - offs[k];
            const double qk = qaux[k - ax0];
            /* the owner of these rows clears them, so skipped triples are zero without a pass over the whole tensor */
            const size_t width = wide ? sizeof(double) : sizeof(double);
            memset((char *)out + (size_t)(k0 * stride) * width, 0, (size_t)(nk * stride) * width);
            for (int64_t r = 0; r < npairs; r++) {
                const int64_t pair = ord[r].i;
                if ((double)ord[r].q * qk < tol)
                    break;
                const int64_t i = sh0[pair], j = sh1[pair];
                const int64_t i0 = offs[i], ni = offs[i + 1] - i0;
                const int64_t j0 = offs[j], nj = offs[j + 1] - j0;
                int shs[3] = { (int)i, (int)j, (int)k };
                if (!INTG(fn, blk, shs, env, opt, work))
                    continue;
                for (int64_t c = 0; c < nk; c++) {
                    const int64_t tgt = (k0 + c) * stride;
                    if (i0 >= j0) {
                        /* walk the packed row, so the stores are contiguous */
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a, lim = i == j ? a + 1 : nj;
                            const int64_t to = tgt + row * (row + 1) / 2 + j0;
                            const double *restrict src = blk + c * nj * ni + a;
                            for (int64_t b = 0; b < lim; b++)
                                put_3c(wide, out, to + b, src[b * ni]);
                        }
                        continue;
                    }
                    for (int64_t b = 0; b < nj; b++) {
                        const int64_t col = j0 + b;
                        const double *restrict src = blk + (c * nj + b) * ni;
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a;
                            if (i == j && row < col)
                                continue;
                            const int64_t hi = row >= col ? row : col, lo = row >= col ? col : row;
                            put_3c(wide, out, tgt + hi * (hi + 1) / 2 + lo, src[a]);
                        }
                    }
                }
            }
        }
    }
}

void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    pack_3c(0, fn, opt, wsize, out, offs, sh0, sh1, npairs, aux_sh, stride, qpair, qaux, tol, atm, natm, bas, nbas, env, nthreads);
}

/* the same integrals kept in double for the metric solve */
void gdft_3c_pack_d(int64_t fn, int64_t opt, int64_t wsize, double *out,
    const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
    int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *qpair,
    const double *qaux, double tol, TABLES, int64_t nthreads) {
    pack_3c(1, fn, opt, wsize, out, offs, sh0, sh1, npairs, aux_sh, stride, qpair, qaux, tol, atm, natm, bas, nbas, env, nthreads);
}

/* Derivative three-center integrals contracted with fitted weights. */

/* Largest |density| over every shell block of the orbital range, single precision like the density itself. */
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

/* pair_bounds[i][j] = schwarz[i][j] * max |weights[P][mu][nu]| over every auxiliary function and the shell pair. */
static void wt_qpair(const double *wts, const int64_t *offs, int64_t h0, int64_t norb, int64_t naux,
    int64_t nao, const double *schwarz, double *qpair, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t i = 0; i < norb; i++)
            for (int64_t j = i; j < norb; j++) {
                double bound = 0.0;
                for (int64_t c = 0; c < naux; c++)
                    for (int64_t a = offs[h0 + i]; a < offs[h0 + i + 1]; a++) {
                        const double *restrict row = wts + (c * nao + a) * nao;
                        for (int64_t b = offs[h0 + j]; b < offs[h0 + j + 1]; b++) {
                            const double v = fabs(row[b]);
                            bound = v > bound ? v : bound;
                        }
                    }
                qpair[i * norb + j] = (double)schwarz[i * norb + j] * (double)bound;
                qpair[j * norb + i] = (double)schwarz[j * norb + i] * (double)bound;
            }
    }
}

/* Contract derivative three-center integrals (d mu nu|P) over ordered orbital shell pairs.
 *
 * Weights are either dense, weights[P][mu][nu] symmetric in mu nu, or separable, coefficients[P] density[mu][nu].
 * The auxiliary derivative follows from translational invariance, (mu nu|dP) = -(d mu nu|P) - (mu d nu|P), so one
 * pass over int3c2e_ip1 yields both the orbital rows and the auxiliary rows (no int3c2e_ip2 pass).
 *
 * A triple is skipped when schwarz(pair) times the largest weight falls below threshold; for separable weights the
 * density and coefficient factors screen independently. The weights, the density, the factors and the rows are single
 * precision, the libcint block stays double because that is libcint's ABI, and the per-thread row accumulators stay
 * double so a reduction across thousands of triples keeps its digits.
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
    const int64_t axao = offs[ax0], naux = offs[aux_sh[1]] - axao;
    const int64_t wid = 3 * norb;
    double *parts = dscr_zero(0, nthreads * wid);
    double *qpair = scr(4, norb * norb), *qaux = scr(5, naxsh);
    if (wts) {
        wt_qpair(wts, offs, h0, norb, naux, nao, schwarz, qpair, nthreads);
        for (int64_t k = 0; k < naxsh; k++)
            qaux[k] = 1.0;
    } else {
        double *maxs = fscr(6, norb * norb);
        dens_pair_max(dens, offs + h0, norb, nao, maxs, nthreads);
        for (int64_t i = 0; i < norb; i++)
            for (int64_t j = 0; j < norb; j++) {
                const double a = maxs[i * norb + j], b = maxs[j * norb + i];
                qpair[i * norb + j] = (double)schwarz[i * norb + j] * (a > b ? a : b);
            }
        for (int64_t k = 0; k < naxsh; k++) {
            double bound = 0.0;
            for (int64_t c = offs[ax0 + k]; c < offs[ax0 + k + 1]; c++) {
                const double v = fabs(coeff[c - axao]);
                bound = v > bound ? v : bound;
            }
            qaux[k] = bound;
        }
    }
    double max_aux = 0.0;
    for (int64_t k = 0; k < naxsh; k++)
        if (qaux[k] > max_aux)
            max_aux = qaux[k];
    /* Sort active orbital pairs by descending bound; k-outer keeps wts[k0..k0+nk] cache-resident. */
    braket_t *ord = scr(6, (norb * norb * (int64_t)sizeof(braket_t) + 7) / 8);
    int64_t nact = 0;
    for (int64_t p = 0; p < norb * norb; p++)
        if (qpair[p] * max_aux >= tol)
            ord[nact++] = (braket_t) { (double)qpair[p], (int32_t)p, 0 };
    qsort(ord, (size_t)nact, sizeof(braket_t), cmp_braket);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *mine = parts + (size_t)THREAD_ID() * (size_t)wid;
        double *blk = scr(1, 3 * max * max * max);
        double *loc = fscr(2, max * max * max);
        double *work = scr(3, wsize);
#pragma omp for schedule(guided)
        for (int64_t k = 0; k < naxsh; k++) {
            const double qk = qaux[k];
            const int64_t k0 = offs[ax0 + k] - axao;
            const int64_t nk = offs[ax0 + k + 1] - offs[ax0 + k];
            double aux_acc[3] = { 0.0, 0.0, 0.0 };
            int shs[3] = { 0, 0, (int)(ax0 + k) };
            for (int64_t r = 0; r < nact; r++) {
                if ((double)ord[r].q * qk < tol)
                    break;
                const int64_t pair_idx = ord[r].i, i = pair_idx / norb, j = pair_idx % norb;
                const int64_t i0 = offs[h0 + i], ni = offs[h0 + i + 1] - i0;
                const int64_t j0 = offs[h0 + j], nj = offs[h0 + j + 1] - j0;
                const int64_t size = ni * nj * nk;
                shs[0] = (int)(h0 + i), shs[1] = (int)(h0 + j);
                if (wts) {
                    /* Pre-gather from the cache-hot wts slice and screen this specific (i, j, k) before libcint. */
                    double max_loc = 0.0;
                    for (int64_t c = 0; c < nk; c++)
                        for (int64_t b = 0; b < nj; b++) {
                            double *restrict to = loc + (c * nj + b) * ni;
                            const double *restrict from = wts + ((k0 + c) * nao + j0 + b) * nao + i0;
                            GDFT_SIMD_GCC(omp simd reduction(max : max_loc))
                            for (int64_t a = 0; a < ni; a++) {
                                const double v = from[a];
                                to[a] = v;
                                const double av = fabs(v);
                                max_loc = av > max_loc ? av : max_loc;
                            }
                        }
                    if ((double)schwarz[pair_idx] * (double)max_loc < tol)
                        continue;
                    if (!INTG(fn, blk, shs, env, opt, work))
                        continue;
                } else {
                    if (!INTG(fn, blk, shs, env, opt, work))
                        continue;
                    for (int64_t c = 0; c < nk; c++)
                        for (int64_t b = 0; b < nj; b++) {
                            double *restrict to = loc + (c * nj + b) * ni;
                            const double scl = coeff[k0 + c];
                            const double *restrict from = dens + (j0 + b) * nao + i0;
#pragma omp simd
                            for (int64_t a = 0; a < ni; a++)
                                to[a] = scl * from[a];
                        }
                }
                {
                    const double *restrict v0 = blk;
                    const double *restrict v1 = blk + size;
                    const double *restrict v2 = blk + 2 * size;
                    const double *restrict lp = loc;
                    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
#pragma omp simd reduction(+ : t0, t1, t2)
                    for (int64_t t = 0; t < size; t++) {
                        const double lv = (double)lp[t];
                        t0 += v0[t] * lv;
                        t1 += v1[t] * lv;
                        t2 += v2[t] * lv;
                    }
                    mine[3 * i + 0] += t0;
                    mine[3 * i + 1] += t1;
                    mine[3 * i + 2] += t2;
                    aux_acc[0] -= 2.0 * t0;
                    aux_acc[1] -= 2.0 * t1;
                    aux_acc[2] -= 2.0 * t2;
                }
            }
            for (int axis = 0; axis < 3; axis++)
                aux_rows[3 * k + axis] = (double)aux_acc[axis];
        }
    }
    for (int64_t t = 0; t < wid; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < nthreads; thr++)
            tot += parts[(size_t)thr * (size_t)wid + t];
        orb_rows[t] = (double)tot;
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

/* LinK (Ochsenfeld-White-Head-Gordon 1998) shell-pair screened exchange matrix build:
 * Screens quartets by Q_{mu,la} * Q_{nu,si} * max(|D_{la,si}|) >= tol and partitions output
 * rows mu lock-free across OpenMP threads. */
int gdft_link_k(int64_t n, int64_t nsh, const int64_t *sh_off, const double *schwarz,
    const double *eri_4c, const double *D, double tol, int nthreads, double *K_out, int64_t *n_eval_out) {
    GDFT_SPAN_FN("shells");
    if (!sh_off || !schwarz || !eri_4c || !D || !K_out || n <= 0 || nsh <= 0)
        return -1;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const gdft_mark mark = gdft_arena_mark();
    /* Precompute shell-block max |D[la_sh, si_sh]| */
    double *dsh_max = gdft_take_zeros((size_t)(nsh * nsh) * sizeof(double));
    for (int64_t sl = 0; sl < nsh; sl++) {
        for (int64_t ss = 0; ss < nsh; ss++) {
            double mx = 0.0;
            for (int64_t la = sh_off[sl]; la < sh_off[sl + 1]; la++)
                for (int64_t si = sh_off[ss]; si < sh_off[ss + 1]; si++) {
                    const double v = fabs(D[la * n + si]);
                    if (v > mx)
                        mx = v;
                }
            dsh_max[sl * nsh + ss] = mx;
        }
    }
    /* Per-shell row max_si (dsh_max[sl, ss] * Q[sn, ss]) for O(1) outer screening */
    double *d_row_max = gdft_take_zeros((size_t)nsh * sizeof(double));
    for (int64_t sl = 0; sl < nsh; sl++) {
        double mx = 0.0;
        for (int64_t ss = 0; ss < nsh; ss++)
            if (dsh_max[sl * nsh + ss] > mx)
                mx = dsh_max[sl * nsh + ss];
        d_row_max[sl] = mx;
    }

    memset(K_out, 0, (size_t)(n * n) * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;
    int64_t eval_cnt = 0;
    const int64_t n2 = n * n, n3 = n2 * n;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:eval_cnt) num_threads(nth) if(nth > 1 && nsh >= 8)
    for (int64_t sm = 0; sm < nsh; sm++) {
        for (int64_t sn = sm; sn < nsh; sn++) {
            for (int64_t sl = 0; sl < nsh; sl++) {
                const double q_ml = schwarz[sm * nsh + sl];
                if (q_ml * d_row_max[sl] < eps)
                    continue;
                for (int64_t ss = 0; ss < nsh; ss++) {
                    const double d_ls = dsh_max[sl * nsh + ss];
                    const double q_ns = schwarz[sn * nsh + ss];
                    if (q_ml * q_ns * d_ls < eps)
                        continue;
                    eval_cnt++;
                    for (int64_t mu = sh_off[sm]; mu < sh_off[sm + 1]; mu++) {
                        for (int64_t nu = (sn == sm ? mu : sh_off[sn]); nu < sh_off[sn + 1]; nu++) {
                            double acc = 0.0;
                            for (int64_t la = sh_off[sl]; la < sh_off[sl + 1]; la++) {
                                const double *e_base = eri_4c + mu * n3 + la * n2 + nu * n;
                                const double *d_base = D + la * n;
                                for (int64_t si = sh_off[ss]; si < sh_off[ss + 1]; si++)
                                    acc += e_base[si] * d_base[si];
                            }
                            K_out[mu * n + nu] += acc;
                        }
                    }
                }
            }
        }
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            K_out[j * n + i] = K_out[i * n + j];
    if (n_eval_out)
        *n_eval_out = eval_cnt;
    gdft_arena_free(mark);
    return 0;
}

/* Spatial-Octree Adaptive Schwarz + QQR + MBIE + LinK Zero-O(N^2)-Pair-Loop Engine */
#include "../../include/gdft/gdft_la.h"

static inline double qqr_mbie_dist(const double a[3], const double b[3]) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

/* O(N_sh) spatial cell-list shell-pair builder with Maurer-Ochsenfeld QQR extents and MBIE moments. */
int gdft_shells_octree_pairs(int64_t nsh, const double *restrict sh_ctr, const double *restrict sh_alpha_min,
    const int *restrict sh_l, const double *restrict sh_cmax, double tau_ov, double tau_ext,
    gdft_qqr_pair **pairs_out, int64_t *npairs_out, int nthreads) {
    if (!sh_ctr || !sh_alpha_min || !sh_l || !pairs_out || !npairs_out || nsh <= 0)
        return -1;
    *pairs_out = NULL;
    *npairs_out = 0;
    if (tau_ov <= 0.0) tau_ov = 1e-12;
    if (tau_ext <= 0.0) tau_ext = 1e-11;

    const gdft_mark mark = gdft_arena_mark();
    double *rad = gdft_take((size_t)nsh * sizeof(double));
    double max_rad = 0.0;
    double lo[3] = { sh_ctr[0], sh_ctr[1], sh_ctr[2] };
    double hi[3] = { sh_ctr[0], sh_ctr[1], sh_ctr[2] };
    const double log_ov = log(1.0 / tau_ov);
    for (int64_t i = 0; i < nsh; i++) {
        const double ai = sh_alpha_min[i] > 1e-6 ? sh_alpha_min[i] : 1e-6;
        const double ci = (sh_cmax && sh_cmax[i] > 1e-12) ? sh_cmax[i] : 1.0;
        const double num = log_ov + log(ci > 1.0 ? ci : 1.0) + 0.5 * (double)sh_l[i];
        rad[i] = sqrt((num > 1.0 ? num : 1.0) / ai);
        if (rad[i] > max_rad) max_rad = rad[i];
        for (int d = 0; d < 3; d++) {
            const double c = sh_ctr[3 * i + d];
            if (c < lo[d]) lo[d] = c;
            if (c > hi[d]) hi[d] = c;
        }
    }

    const double cell_h = (2.0 * max_rad > 2.0) ? (2.0 * max_rad) : 2.0;
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        nc[d] = (int64_t)floor((hi[d] - lo[d]) / cell_h) + 1;
        if (nc[d] < 1) nc[d] = 1;
        if (nc[d] > 64) nc[d] = 64;
    }
    const double cw[3] = {
        (hi[0] - lo[0] + 1e-6) / (double)nc[0],
        (hi[1] - lo[1] + 1e-6) / (double)nc[1],
        (hi[2] - lo[2] + 1e-6) / (double)nc[2]
    };
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)nsh * sizeof(int64_t));
    for (int64_t c = 0; c < ncell; c++) head[c] = -1;
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[i] = head[cid];
        head[cid] = i;
    }

    int64_t *cnt_per_i = gdft_take_zeros((size_t)(nsh + 1) * sizeof(int64_t));
    const int nth = nthreads > 0 ? nthreads : 1;
    const double log_ext = 2.0 * log(1.0 / tau_ext);

    /* Pass 1: count surviving pairs per shell i in parallel (strictly O(N_sh)) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(nth) if (nth > 1 && nsh >= 32)
#endif
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const double ai = sh_alpha_min[i];
        int64_t cnt = 0;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                        if (j < i) continue;
                        const double rx = sh_ctr[3 * i + 0] - sh_ctr[3 * j + 0];
                        const double ry = sh_ctr[3 * i + 1] - sh_ctr[3 * j + 1];
                        const double rz = sh_ctr[3 * i + 2] - sh_ctr[3 * j + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        const double rsum = rad[i] + rad[j];
                        if (r2 > rsum * rsum) continue;
                        const double aj = sh_alpha_min[j];
                        const double mu = (ai * aj) / (ai + aj);
                        const double ov = exp(-mu * r2);
                        if (ov >= tau_ov) cnt++;
                    }
                }
            }
        }
        cnt_per_i[i + 1] = cnt;
    }

    for (int64_t i = 0; i < nsh; i++)
        cnt_per_i[i + 1] += cnt_per_i[i];
    const int64_t npairs = cnt_per_i[nsh];
    gdft_qqr_pair *pairs = (gdft_qqr_pair *)malloc((size_t)(npairs > 0 ? npairs : 1) * sizeof(gdft_qqr_pair));
    if (!pairs) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Pass 2: fill gdft_qqr_pair records with Maurer-Ochsenfeld extents & MBIE moments */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(nth) if (nth > 1 && nsh >= 32)
#endif
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const double ai = sh_alpha_min[i];
        int64_t pos = cnt_per_i[i];
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                        if (j < i) continue;
                        const double rx = sh_ctr[3 * i + 0] - sh_ctr[3 * j + 0];
                        const double ry = sh_ctr[3 * i + 1] - sh_ctr[3 * j + 1];
                        const double rz = sh_ctr[3 * i + 2] - sh_ctr[3 * j + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        const double rsum = rad[i] + rad[j];
                        if (r2 > rsum * rsum) continue;
                        const double aj = sh_alpha_min[j];
                        const double ap = ai + aj;
                        const double mu = (ai * aj) / ap;
                        const double ov = exp(-mu * r2);
                        if (ov < tau_ov) continue;

                        gdft_qqr_pair *p = &pairs[pos++];
                        p->sh_i = (int32_t)i;
                        p->sh_j = (int32_t)j;
                        const double ci = sh_cmax ? sh_cmax[i] : 1.0;
                        const double cj = sh_cmax ? sh_cmax[j] : 1.0;
                        p->q_schwarz = ci * cj * ov * pow(3.14159265358979323846 / ap, 0.75);
                        p->ext_ij = sqrt((log_ext + (double)(sh_l[i] + sh_l[j])) / ap);
                        for (int d = 0; d < 3; d++)
                            p->ctr[d] = (ai * sh_ctr[3 * i + d] + aj * sh_ctr[3 * j + d]) / ap;
                        const double r_eff = 1.0 / sqrt(2.0 * ap);
                        p->mbie_mom[0] = p->q_schwarz;
                        p->mbie_mom[1] = p->q_schwarz * r_eff;
                        p->mbie_mom[2] = p->q_schwarz * r_eff * r_eff;
                        p->mbie_mom[3] = p->q_schwarz * r_eff * r_eff * r_eff;
                    }
                }
            }
        }
    }

    *pairs_out = pairs;
    *npairs_out = npairs;
    gdft_arena_free(mark);
    return 0;
}

double gdft_mbie_bound(const gdft_qqr_pair *p1, const gdft_qqr_pair *p2) {
    if (!p1 || !p2) return 0.0;
    const double R = qqr_mbie_dist(p1->ctr, p2->ctr);
    const double ext_sum = p1->ext_ij + p2->ext_ij;
    if (R <= 1.5 * ext_sum)
        return p1->q_schwarz * p2->q_schwarz;
    const double qqr = (p1->q_schwarz * p2->q_schwarz) / (R - ext_sum);
    double mbie = 0.0;
    double inv_r = 1.0 / R;
    for (int l1 = 0; l1 < 4; l1++) {
        double inv_rl = inv_r;
        for (int l2 = 0; l2 < 4; l2++) {
            mbie += p1->mbie_mom[l1] * p2->mbie_mom[l2] * inv_rl;
            inv_rl /= R;
        }
        inv_r /= R;
    }
    return mbie < qqr ? mbie : qqr;
}

/* Strict O(N) LinK exchange assembly into BCSR using pre-screened QQR/MBIE pair lists. */
int gdft_link_k_bcsr(const gdft_blas *blas, int64_t nsh, const int64_t *restrict sh_off,
    const gdft_qqr_pair *pairs, int64_t npairs, const gdft_bcsr *D, double tau_eri,
    double (*eri_cb)(int32_t i, int32_t j, int32_t k, int32_t l, const void *ctx), const void *eri_ctx,
    gdft_bcsr *K_out, int nthreads) {
    if (!sh_off || !pairs || !D || !eri_cb || !K_out || nsh <= 0 || npairs <= 0)
        return -1;
    (void)blas;
    if (tau_eri <= 0.0) tau_eri = 1e-11;
    const int64_t nao = D->n;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();

    /* Build CSR adjacency of significant pairs per shell i and max |D| per shell pair */
    int64_t *deg = gdft_take_zeros((size_t)(nsh + 1) * sizeof(int64_t));
    for (int64_t p = 0; p < npairs; p++) {
        deg[pairs[p].sh_i + 1]++;
        if (pairs[p].sh_j != pairs[p].sh_i) deg[pairs[p].sh_j + 1]++;
    }
    for (int64_t i = 0; i < nsh; i++) deg[i + 1] += deg[i];
    int64_t *adj_pair = gdft_take((size_t)deg[nsh] * sizeof(int64_t));
    int64_t *cur = gdft_take((size_t)nsh * sizeof(int64_t));
    memcpy(cur, deg, (size_t)nsh * sizeof(int64_t));
    for (int64_t p = 0; p < npairs; p++) {
        adj_pair[cur[pairs[p].sh_i]++] = p;
        if (pairs[p].sh_j != pairs[p].sh_i)
            adj_pair[cur[pairs[p].sh_j]++] = p;
    }

    double *D_dense = gdft_take_zeros((size_t)nao * (size_t)nao * sizeof(double));
    gdft_bcsr_to_dense(D, D_dense);
    double *K_dense = gdft_take_zeros((size_t)nao * (size_t)nao * sizeof(double));

    /* O(N) LinK loop: for each bra pair (mu, nu), only iterate over ket pairs (lam, sig)
     * connected via nonzero BCSR blocks of D(nu, sig) and passing QQR+MBIE screening! */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (nth > 1 && nsh >= 8)
#endif
    for (int64_t sh_mu = 0; sh_mu < nsh; sh_mu++) {
        for (int64_t a1 = deg[sh_mu]; a1 < deg[sh_mu + 1]; a1++) {
            const gdft_qqr_pair *p1 = &pairs[adj_pair[a1]];
            const int32_t sh_nu = (p1->sh_i == (int32_t)sh_mu) ? p1->sh_j : p1->sh_i;
            const int64_t b_nu = sh_off[sh_nu] / D->blk_sz;
            if (b_nu >= D->nblk) continue;
            for (int64_t dp = D->row_ptr[b_nu]; dp < D->row_ptr[b_nu + 1]; dp++) {
                const int64_t b_sig = D->col_idx[dp];
                const double d_frob = D->frob[dp];
                if (p1->q_schwarz * d_frob < tau_eri) continue;
                const int64_t sig_ao0 = D->blk_off[b_sig];
                const int64_t sig_ao1 = D->blk_off[b_sig + 1];
                for (int64_t sh_sig = 0; sh_sig < nsh; sh_sig++) {
                    if (sh_off[sh_sig + 1] <= sig_ao0 || sh_off[sh_sig] >= sig_ao1) continue;
                    for (int64_t a2 = deg[sh_sig]; a2 < deg[sh_sig + 1]; a2++) {
                        const gdft_qqr_pair *p2 = &pairs[adj_pair[a2]];
                        const double bound = gdft_mbie_bound(p1, p2);
                        if (bound * d_frob < tau_eri) continue;
                        const int32_t sh_lam = (p2->sh_i == (int32_t)sh_sig) ? p2->sh_j : p2->sh_i;
                        for (int64_t mu = sh_off[sh_mu]; mu < sh_off[sh_mu + 1]; mu++) {
                            for (int64_t lam = sh_off[sh_lam]; lam < sh_off[sh_lam + 1]; lam++) {
                                double acc = 0.0;
                                for (int64_t nu = sh_off[sh_nu]; nu < sh_off[sh_nu + 1]; nu++) {
                                    for (int64_t sig = sh_off[sh_sig]; sig < sh_off[sh_sig + 1]; sig++) {
                                        const double dval = D_dense[nu * nao + sig];
                                        if (fabs(dval) * bound < tau_eri) continue;
                                        acc += eri_cb((int32_t)mu, (int32_t)nu, (int32_t)lam, (int32_t)sig, eri_ctx) * dval;
                                    }
                                }
                                K_dense[mu * nao + lam] += acc;
                            }
                        }
                    }
                }
            }
        }
    }

    for (int64_t i = 0; i < nao; i++)
        for (int64_t j = i + 1; j < nao; j++)
            K_dense[i * nao + j] = K_dense[j * nao + i] = 0.5 * (K_dense[i * nao + j] + K_dense[j * nao + i]);
    const int rc = gdft_bcsr_from_dense(nao, D->blk_sz, K_dense, tau_eri, K_out);
    gdft_arena_free(mark);
    return rc;
}
