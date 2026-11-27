#include <math.h>
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_blas.h"

/* Shared declarations of the libcint shell loops: integral functions arrive as addresses, work is scheduled
 * dynamically, and every thread owns its scratch and, where needed, its accumulators. */
#ifndef GDFT_SHELLS_H
#define GDFT_SHELLS_H



typedef int (*integral_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

/* libcint atom table, shell table, and parameter buffer, passed last by every driver. */
#define TABLES int *atm, int64_t natm, int *bas, int64_t nbas, double *env
#define INTEGRAL(fn, out, shells, parameters, opt, workspace)                                                          \
    ((integral_fn)(intptr_t)(fn))((out), NULL, (shells), atm, (int)natm, bas, (int)nbas, (parameters),                 \
                                  (void *)(intptr_t)(opt), (workspace))

static inline int64_t max_shell(const int64_t *offs, int64_t nshell) {
    int64_t max = 1;
    for (int64_t s = 0; s < nshell; s++)
        if (offs[s + 1] - offs[s] > max) max = offs[s + 1] - offs[s];
    return max;
}

void gdft_shell_maxima(const double *dm, const int64_t *offsets, int64_t count, int64_t nshell, int64_t n,
                       double *output, int64_t nthreads);

#endif

/* Bilinear density weights shared by the four-center derivative contractions, and ket pairs sorted for early exit.
 *
 * Weight of the quartet (i j|k l):
 *   sum_c a_c (1 + mirror) P_c[i j] Q_c[k l] + sum_e b_e (R_e[i k] S_e[j l] + mirror R_e[i l] S_e[j k]).
 * P and R are held transposed (first function index fastest) so that i runs over contiguous memory. */
#ifndef GDFT_WEIGHTS_H
#define GDFT_WEIGHTS_H


typedef struct {
    double q;
    int32_t k, l;
} pair_t;

typedef struct {
    const double *coul_first, *coul_second, *coul_wts;
    const double *ex_first, *ex_second, *ex_wts;
    int64_t ncoulomb, nexchange, n, nshell;
    double *bounds; /* shell maxima: coulomb first, second, exchange first, second */
} wts_t;

pair_t *sorted_pairs(const double *schwarz, int64_t nshell, int symmetric, int64_t *count);
/* Transposes the first factors (the caller passes them untransposed) and computes the shell maxima. */
void prepare_weights(wts_t *w, const int64_t *offsets, int64_t nthreads);

static inline double wt_bound(const wts_t *w, int64_t i, int64_t j, int64_t k, int64_t l, double mirror) {
    const int64_t ns = w->nshell, s = ns * ns, nc = w->ncoulomb, ne = w->nexchange;
    double bound = 0.0;
    for (int64_t c = 0; c < nc; c++) /* first factors are stored transposed */
        bound += fabs(w->coul_wts[c]) * (1.0 + mirror) * w->bounds[c * s + j * ns + i] *
                 w->bounds[(nc + c) * s + k * ns + l];
    const double *first = w->bounds + 2 * nc * s, *second = first + ne * s;
    for (int64_t e = 0; e < ne; e++)
        bound += fabs(w->ex_wts[e]) * (first[e * s + k * ns + i] * second[e * s + j * ns + l] +
                                                 mirror * first[e * s + l * ns + i] * second[e * s + j * ns + k]);
    return bound;
}

static inline void wt_vec(const wts_t *w, double *restrict out, int64_t i0, int64_t ni, int64_t j, int64_t k,
                                 int64_t l, double mirror) {
    const int64_t n = w->n;
#pragma omp simd
    for (int64_t a = 0; a < ni; a++) out[a] = 0.0;
    for (int64_t c = 0; c < w->ncoulomb; c++) {
        const double scl = w->coul_wts[c] * (1.0 + mirror) * w->coul_second[(c * n + k) * n + l];
        const double *restrict p = w->coul_first + (c * n + j) * n + i0;
#pragma omp simd
        for (int64_t a = 0; a < ni; a++) out[a] += scl * p[a];
    }
    for (int64_t e = 0; e < w->nexchange; e++) {
        const double direct = w->ex_wts[e] * w->ex_second[(e * n + j) * n + l];
        const double swapped = mirror * w->ex_wts[e] * w->ex_second[(e * n + j) * n + k];
        const double *restrict rk = w->ex_first + (e * n + k) * n + i0;
        const double *restrict rl = w->ex_first + (e * n + l) * n + i0;
#pragma omp simd
        for (int64_t a = 0; a < ni; a++) out[a] += direct * rk[a] + swapped * rl[a];
    }
}

#endif


/* Helpers of the point-grid and Gaussian-charge potential drivers (int1e_grids family). The libcint grid blocks
 * are laid out with the grid index fastest, so every contraction is vectorized over points. */
#ifndef GDFT_GRIDS_H
#define GDFT_GRIDS_H


/* Workspace of a grid integral over the widest point range, over diagonal shell pairs. */
static inline int64_t grid_work(int64_t fn, int64_t points, double *params, TABLES) {
    (void)env;
    int64_t max = 1;
    for (int64_t s = 0; s < nbas; s++) {
        int shells[4] = {(int)s, (int)s, 0, (int)points};
        const int64_t required = INTEGRAL(fn, NULL, shells, params, 0, NULL);
        if (required > max) max = required;
    }
    return max;
}

/* Widest point range of blocks (count, 3) rows of (start, stop, group). */
static inline int64_t widest_blk(const int64_t *blks, int64_t nblocks) {
    int64_t widest = 1;
    for (int64_t b = 0; b < nblocks; b++)
        if (blks[3 * b + 1] - blks[3 * b] > widest) widest = blks[3 * b + 1] - blks[3 * b];
    return widest;
}

#endif

/* First and second nuclear derivatives of surface-charge potentials. */

/* electronic (atoms, 3, total_points) and operators (atoms, 3, n, n) */
void gdft_q_deriv1(int64_t fn, int64_t opt, double *elec, double *operators,
                                   const int64_t *offs, const int64_t *sh_atm, const int64_t *point_owners,
                                   const int64_t *sh0, const int64_t *sh1, int64_t npairs,
                                   const int64_t *blks, int64_t nblocks, double *grp, int64_t len,
                                   const double *dens, const double *chgs, int64_t n, int64_t tot_points,
                                   int64_t atoms, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), widest = widest_blk(blks, nblocks);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t first_wid = atoms * 3 * tot_points, operator_width = atoms * 3 * n * n;
    const int64_t wid = first_wid + operator_width;
    double *parts = scr_zeroed(0, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        double *first = parts + THREAD_ID() * wid, *operator = first + first_wid;
        double *vals = scr(1, 3 * widest * max * max), *work = scr(2, wsize);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t b = 0; b < nblocks; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], points = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                const int64_t *restrict owners = point_owners + start;
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j) continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    const int64_t atom = sh_atm[i];
                    int shells[4] = {(int)i, (int)j, (int)start, (int)blks[3 * b + 1]};
                    if (!INTEGRAL(fn, vals, shells, grp + blks[3 * b + 2] * len, opt,
                                  work))
                        continue;
                    const int64_t size = ni * nj * points;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a, column = j0 + c;
                            const double wt = 2.0 * dens[row * n + column];
                            for (int axis = 0; axis < 3; axis++) {
                                const double *restrict v = vals + axis * size + (c * ni + a) * points;
                                double bra_tot = 0.0;
                                for (int64_t p = 0; p < points; p++) {
                                    const double integral = v[p];
                                    const int64_t owner = owners[p], point = start + p;
                                    if (owner != atom) {
                                        first[(atom * 3 + axis) * tot_points + point] -= wt * integral;
                                        first[(owner * 3 + axis) * tot_points + point] += wt * integral;
                                    }
                                    const double weighted = q[p] * integral;
                                    bra_tot += weighted;
                                    operator[((owner * 3 + axis) * n + row) * n + column] -= weighted;
                                    operator[((owner * 3 + axis) * n + column) * n + row] -= weighted;
                                }
                                operator[((atom * 3 + axis) * n + row) * n + column] += bra_tot;
                                operator[((atom * 3 + axis) * n + column) * n + row] += bra_tot;
                            }
                        }
                }
            }
    }
    double *tot = scr(3, wid);
    reduce(tot, parts, wid, nthreads);
    memcpy(elec, tot, (size_t)first_wid * sizeof(double));
    memcpy(operators, tot + first_wid, (size_t)operator_width * sizeof(double));
}

/* hessian (atoms, atoms, 3, 3) of the density- and charge-contracted Gaussian-charge potentials */
void gdft_chg_hess(int64_t same_fn, int64_t cross_fn, double *hess, const int64_t *offs,
                         const int64_t *sh_atm, const int64_t *point_owners, const int64_t *sh0,
                         const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblocks,
                         double *grp, int64_t len, const double *dens, const double *chgs,
                         int64_t n, int64_t atoms, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), widest = widest_blk(blks, nblocks);
    int64_t wsize = grid_work(same_fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t other = grid_work(cross_fn, widest, grp, atm, natm, bas, nbas, env);
    if (other > wsize) wsize = other;
    const int64_t wid = atoms * atoms * 9;
    double *parts = scr_zeroed(4, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * wid;
        double *same = scr(5, 9 * widest * max * max), *cross = scr(6, 9 * widest * max * max);
        double *work = scr(7, wsize);
#define H(a, b) mine[(((a) * atoms + (b)) * 9) + comp]
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t b = 0; b < nblocks; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], points = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                const int64_t *restrict owners = point_owners + start;
                double *params = grp + blks[3 * b + 2] * len;
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j) continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    const int64_t bra = sh_atm[i], ket = sh_atm[j];
                    int shells[4] = {(int)i, (int)j, (int)start, (int)blks[3 * b + 1]};
                    const int has_same = INTEGRAL(same_fn, same, shells, params, 0, work);
                    const int has_cross = INTEGRAL(cross_fn, cross, shells, params, 0, work);
                    if (!has_same && !has_cross) continue;
                    const int64_t size = ni * nj * points;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double wt = 2.0 * dens[(i0 + a) * n + j0 + c];
                            for (int comp = 0; comp < 9; comp++) {
                                const int64_t base = comp * size + (c * ni + a) * points;
                                double same_tot = 0.0, cross_total = 0.0;
                                for (int64_t p = 0; p < points; p++) {
                                    const int64_t owner = owners[p];
                                    const double scl = wt * q[p];
                                    if (has_same && bra != owner) {
                                        const double term = scl * same[base + p];
                                        same_tot += term;
                                        H(owner, owner) += term;
                                        H(bra, owner) -= term;
                                        H(owner, bra) -= term;
                                    }
                                    if (has_cross && owner != bra && owner != ket) {
                                        const double term = scl * cross[base + p];
                                        cross_total += term;
                                        H(owner, owner) += term;
                                        H(bra, owner) -= term;
                                        H(owner, ket) -= term;
                                    }
                                }
                                H(bra, bra) += same_tot;
                                H(bra, ket) += cross_total;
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
void gdft_chg_vpot(int64_t fn, int64_t opt, float *out, int64_t first_col, int64_t cols,
                            const int64_t *row_off, const int64_t *offs, const int64_t *sh0,
                            const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblocks,
                            double *grp, int64_t len, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), widest = widest_blk(blks, nblocks);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        double *vals = scr(0, widest * max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t pair = 0; pair < npairs; pair++)
            for (int64_t b = 0; b < nblocks; b++) {
                const int64_t i = sh0[pair], j = sh1[pair];
                const int64_t cnt = (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
                const int64_t start = blks[3 * b], points = blks[3 * b + 1] - start;
                int shells[4] = {(int)i, (int)j, (int)start, (int)blks[3 * b + 1]};
                if (!INTEGRAL(fn, vals, shells, grp + blks[3 * b + 2] * len, opt,
                              work))
                    memset(vals, 0, (size_t)(cnt * points) * sizeof(double));
                for (int64_t loc = 0; loc < cnt; loc++) {
                    const double *restrict from = vals + loc * points;
                    float *restrict to = out + (row_off[pair] + loc) * cols + start - first_col;
#pragma omp simd
                    for (int64_t p = 0; p < points; p++) to[p] = (float)from[p];
                }
            }
    }
}

/* function_rows (n, 3) and point_rows (points_total, 3) of bra-derivative charge potentials with a density */
void gdft_chg_grad(int64_t fn, int64_t opt, double *fn_rows, double *point_rows,
                          const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
                          int64_t npairs, const int64_t *blks, int64_t nblocks, double *grp,
                          int64_t len, const double *dens, const double *chgs, int64_t n,
                          int64_t tot_points, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), widest = widest_blk(blks, nblocks);
    const int64_t wsize = grid_work(fn, widest, grp, atm, natm, bas, nbas, env);
    const int64_t wid = 3 * (n + tot_points);
    double *parts = scr_zeroed(2, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        double *rows = parts + THREAD_ID() * wid, *point = rows + 3 * n;
        double *vals = scr(3, 3 * widest * max * max), *work = scr(4, wsize);
        double *loc = scr(5, 3 * widest);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t b = 0; b < nblocks; b++)
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t start = blks[3 * b], points = blks[3 * b + 1] - start;
                const double *restrict q = chgs + start;
                memset(loc, 0, (size_t)(3 * points) * sizeof(double));
                for (int ord = 0; ord < 2; ord++) {
                    const int64_t i = ord ? sh1[pair] : sh0[pair];
                    const int64_t j = ord ? sh0[pair] : sh1[pair];
                    if (ord && i == j) continue;
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    int shells[4] = {(int)i, (int)j, (int)start, (int)blks[3 * b + 1]};
                    if (!INTEGRAL(fn, vals, shells, grp + blks[3 * b + 2] * len, opt,
                                  work))
                        continue;
                    const int64_t size = ni * nj * points;
                    for (int64_t c = 0; c < nj; c++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double wt = dens[(i0 + a) * n + j0 + c];
                            for (int axis = 0; axis < 3; axis++) {
                                const double *restrict v = vals + axis * size + (c * ni + a) * points;
                                double *restrict to = loc + axis * points;
                                double tot = 0.0;
#pragma omp simd reduction(+ : tot)
                                for (int64_t p = 0; p < points; p++) {
                                    const double val = wt * v[p];
                                    tot += val * q[p];
                                    to[p] += val;
                                }
                                rows[3 * (i0 + a) + axis] += tot;
                            }
                        }
                }
                for (int64_t p = 0; p < points; p++)
                    for (int axis = 0; axis < 3; axis++) point[3 * (start + p) + axis] += loc[axis * points + p];
            }
    }
    double *tot = scr(6, wid);
    reduce(tot, parts, wid, nthreads);
    memcpy(fn_rows, tot, (size_t)(3 * n) * sizeof(double));
    memcpy(point_rows, tot + 3 * n, (size_t)(3 * tot_points) * sizeof(double));
}

/* Integral-direct Coulomb and exchange builds from int2e with eight-fold permutational symmetry.
 *
 * Significant shell pairs are sorted by Schwarz factor so the quartet loop stops early, density shell maxima screen
 * each quartet, and the larger shell of the quartet is placed first so the vectorized inner loop is as long as
 * possible. The first function index i is contiguous in the libcint block and in every accumulator row, so all
 * updates are vector axpys and dot products without gathers. Accumulators are thread private. */

typedef struct {
    double q;
    int32_t i, j;
} braket_t;

static int by_braket_bound(const void *a, const void *b) {
    const braket_t *x = a, *y = b;
    if (x->q != y->q) return x->q < y->q ? 1 : -1;
    return x->i != y->i ? x->i - y->i : x->j - y->j;
}

typedef struct {
    int64_t n, nj, nk;
    const double *dj;   /* (nj, n, n) symmetric Coulomb densities */
    const double *dk;   /* (nk, n, n) exchange densities */
    const double *dkt;  /* their transposes (same pointer when symmetric) */
    int general;        /* exchange densities are not symmetric: two accumulators per density */
} dens_set_t;

/* Half exchange updates of one (l, k, j) slice: a[c n + r] receives K_rc. */
/* ni is a literal after inlining: plain loops unroll fully, while a simd reduction over three or five lanes spills
 * scalars and reloads them as vectors */
static inline __attribute__((always_inline)) void exchange_slice(
    const int ni, const double *restrict v, int64_t n, const double *d, const double *dt, double *a, int64_t i0,
    int64_t j, int64_t k, int64_t l, double wt, double dbra, double dket) {
    const double to_k = wt * d[j * n + l];
    double *restrict row_k = a + k * n + i0;
    const double *restrict from_l = dt + l * n + i0;
    /* dket is the shell-level ket degeneracy: k != l inside one shell pair must not count both halves. */
    if (dket != 0) {
        const double to_l = wt * dket * d[j * n + k];
        double *restrict row_l = a + l * n + i0;
        const double *restrict from_k = dt + k * n + i0;
        double sum_k = 0.0, sum_l = 0.0;
        for (int p = 0; p < ni; p++) {
            const double vp = v[p];
            row_k[p] += to_k * vp;
            row_l[p] += to_l * vp;
            sum_k += vp * from_l[p];
            sum_l += vp * from_k[p];
        }
        a[k * n + j] += wt * dbra * sum_k;
        a[l * n + j] += wt * dbra * dket * sum_l;
    } else {
        double sum_k = 0.0;
        for (int p = 0; p < ni; p++) {
            const double vp = v[p];
            row_k[p] += to_k * vp;
            sum_k += vp * from_l[p];
        }
        a[k * n + j] += wt * dbra * sum_k;
    }
}

typedef struct {
    int64_t i0, j0, k0, l0, ni, nj, nk, nl;
    double dbra, dket, other; /* other: bra and ket pairs differ */
    double bra_fac, ket_fac, k_wt;
} quartet_t;

static inline __attribute__((always_inline)) void contract(const int ni, const double *restrict blk,
                                                           const dens_set_t *data, const quartet_t *t, double *restrict acc) {
    const int64_t n = data->n, nn = n * n;
    double *const coul = acc, *const ex = acc + data->nj * nn, *const mir = ex + data->nk * nn;
    /* Scalar fast path for (s s | s s) quartets. */
    if (ni == 1 && t->nj == 1 && t->nk == 1 && t->nl == 1 && data->nj == 1 && !data->general) {
        const double v = blk[0];
        const int64_t i = t->i0, j = t->j0, k = t->k0, l = t->l0;
        const double *dj = data->dj;
        coul[j * n + i] += t->bra_fac * dj[k * n + l] * v;
        coul[l * n + k] += t->other * t->ket_fac * dj[j * n + i] * v;
        if (data->nk == 1) {
            const double *dk = data->dk;
            const double wv = t->k_wt * v;
            ex[k * n + i] += wv * dk[j * n + l];
            ex[k * n + j] += t->dbra * wv * dk[l * n + i];
            if (k != l) {
                ex[l * n + i] += wv * dk[j * n + k];
                ex[l * n + j] += t->dbra * wv * dk[k * n + i];
            }
        }
        return;
    }
    /* Fast path: pure-DFT single Coulomb density (nj == 1, nk == 0). */
    if (data->nj == 1 && data->nk == 0) {
        const double *dens = data->dj;
        for (int64_t d = 0; d < t->nl; d++)
            for (int64_t c = 0; c < t->nk; c++) {
                const int64_t k = t->k0 + c, l = t->l0 + d;
                const double scl = t->bra_fac * dens[k * n + l];
                double l_acc = 0.0;
                for (int64_t b = 0; b < t->nj; b++) {
                    const double *restrict v = blk + ((d * t->nk + c) * t->nj + b) * ni;
                    const int64_t j = t->j0 + b;
                    double *restrict row = coul + j * n + t->i0;
                    const double *restrict from = dens + j * n + t->i0;
                    double sum = 0.0;
                    for (int p = 0; p < ni; p++) {
                        const double vp = v[p];
                        row[p] += scl * vp;
                        sum += vp * from[p];
                    }
                    l_acc += sum;
                }
                coul[l * n + k] += t->other * t->ket_fac * l_acc;
            }
        return;
    }
    /* Fast path: closed-shell hybrid RKS/RHF (nj == 1, nk == 1, !general) — fuse J and K in one pass over v[p]. */
    if (data->nj == 1 && data->nk == 1 && !data->general) {
        const double *dj = data->dj, *dk = data->dk;
        const double k_wt = t->k_wt, dbra = t->dbra;
        for (int64_t d = 0; d < t->nl; d++)
            for (int64_t c = 0; c < t->nk; c++) {
                const int64_t k = t->k0 + c, l = t->l0 + d;
                const double j_scl = t->bra_fac * dj[k * n + l];
                const double *restrict from_l = dk + l * n + t->i0;
                const double *restrict from_k = dk + k * n + t->i0;
                double *restrict row_k = ex + k * n + t->i0;
                double *restrict row_l = ex + l * n + t->i0;
                double j_kl = 0.0;
                for (int64_t b = 0; b < t->nj; b++) {
                    const double *restrict v = blk + ((d * t->nk + c) * t->nj + b) * ni;
                    const int64_t j = t->j0 + b;
                    double *restrict j_row = coul + j * n + t->i0;
                    const double *restrict j_from = dj + j * n + t->i0;
                    const double to_k = k_wt * dk[j * n + l];
                    if (t->dket != 0) {
                        const double to_l = k_wt * dk[j * n + k];
                        double j_sum = 0.0, sum_k = 0.0, sum_l = 0.0;
                        for (int p = 0; p < ni; p++) {
                            const double vp = v[p];
                            j_row[p] += j_scl * vp;
                            j_sum += vp * j_from[p];
                            row_k[p] += to_k * vp;
                            row_l[p] += to_l * vp;
                            sum_k += vp * from_l[p];
                            sum_l += vp * from_k[p];
                        }
                        j_kl += j_sum;
                        ex[k * n + j] += k_wt * dbra * sum_k;
                        ex[l * n + j] += k_wt * dbra * sum_l;
                    } else {
                        double j_sum = 0.0, sum_k = 0.0;
                        for (int p = 0; p < ni; p++) {
                            const double vp = v[p];
                            j_row[p] += j_scl * vp;
                            j_sum += vp * j_from[p];
                            row_k[p] += to_k * vp;
                            sum_k += vp * from_l[p];
                        }
                        j_kl += j_sum;
                        ex[k * n + j] += k_wt * dbra * sum_k;
                    }
                }
                coul[l * n + k] += t->other * t->ket_fac * j_kl;
            }
        return;
    }
    for (int64_t d = 0; d < t->nl; d++)
        for (int64_t c = 0; c < t->nk; c++)
            for (int64_t b = 0; b < t->nj; b++) {
                const double *restrict v = blk + ((d * t->nk + c) * t->nj + b) * ni;
                const int64_t j = t->j0 + b, k = t->k0 + c, l = t->l0 + d;
                for (int64_t m = 0; m < data->nj; m++) {
                    const double *dens = data->dj + m * nn;
                    double *h = coul + m * nn;
                    const double scl = t->bra_fac * dens[k * n + l];
                    double *restrict row = h + j * n + t->i0;
                    const double *restrict from = dens + j * n + t->i0;
                    double sum = 0.0;
                    for (int p = 0; p < ni; p++) {
                        row[p] += scl * v[p];
                        sum += v[p] * from[p];
                    }
                    h[l * n + k] += t->other * t->ket_fac * sum;
                }
                for (int64_t m = 0; m < data->nk; m++) {
                    exchange_slice(ni, v, n, data->dk + m * nn, data->dkt + m * nn, ex + m * nn, t->i0, j, k, l,
                                   t->k_wt, t->dbra, t->dket);
                    if (data->general && t->other != 0.0)
                        exchange_slice(ni, v, n, data->dkt + m * nn, data->dk + m * nn, mir + m * nn, t->i0, j, k,
                                       l, t->k_wt, t->dbra, t->dket);
                }
            }
}

static void dispatch(const double *blk, const dens_set_t *data, const quartet_t *t, double *acc) {
    switch (t->ni) {
    case 1: contract(1, blk, data, t, acc); break;
    case 3: contract(3, blk, data, t, acc); break;
    case 5: contract(5, blk, data, t, acc); break;
    case 7: contract(7, blk, data, t, acc); break;
    default: contract((int)t->ni, blk, data, t, acc); break;
    }
}

/* Symmetrized shell maxima over a stack of matrices. */
static double sym_maxima(const double *dm, int64_t cnt, int64_t n, const int64_t *offs, int64_t nshell,
                           double *out) {
    double max = 0.0;
    memset(out, 0, (size_t)(nshell * nshell) * sizeof(double));
#pragma omp parallel for schedule(dynamic, 4) reduction(max : max) if (nshell >= 32)
    for (int64_t i = 0; i < nshell; i++)
        for (int64_t j = 0; j <= i; j++) {
            double peak = 0.0;
            for (int64_t m = 0; m < cnt; m++) {
                const double *dm_m = dm + m * n * n;
                for (int64_t a = offs[i]; a < offs[i + 1]; a++)
                    for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                        const double v1 = fabs(dm_m[a * n + b]);
                        const double v2 = fabs(dm_m[b * n + a]);
                        if (v1 > peak) peak = v1;
                        if (v2 > peak) peak = v2;
                    }
            }
            out[i * nshell + j] = out[j * nshell + i] = peak;
            if (peak > max) max = peak;
        }
    return max;
}

/* half (nj + nk (1 + general), n, n): Coulomb half matrices, then exchange half matrices (K^T layout), then the
 * mirrored accumulators of non-symmetric exchange densities. */
void gdft_direct_jk(int64_t fn, int64_t opt, int64_t wsize, const double *dj, int64_t nj, const double *dk,
                    const double *dkt, int64_t nk, int64_t general, int64_t n, const int64_t *offs,
                    const double *schwarz, int64_t nshell, double tol, TABLES, double *half, int64_t nthreads) {
    const dens_set_t data = {n, nj, nk, dj, dk, dkt, (int)general};
    const dens_set_t data_j = {n, nj, 0, dj, NULL, NULL, 0};
    const dens_set_t data_k = {n, 0, nk, NULL, dk, dkt, (int)general};
    const int64_t mats = nj + nk * (general ? 2 : 1), wid = mats * n * n;
    double *coul_bounds = scr(0, nshell * nshell), *ex_bounds = scr(1, nshell * nshell);
    const double coul_peak = nj ? sym_maxima(dj, nj, n, offs, nshell, coul_bounds) : 0.0;
    double ex_peak = 0.0;
    if (nk) {
        if (nk == nj && dk == dj) {
            memcpy(ex_bounds, coul_bounds, (size_t)(nshell * nshell) * sizeof(double));
            ex_peak = coul_peak;
        } else {
            ex_peak = sym_maxima(dk, nk, n, offs, nshell, ex_bounds);
        }
    }
    const double glob = coul_peak > ex_peak ? coul_peak : ex_peak;
    int64_t max = 1;
    braket_t *pairs = scr(2, ((nshell * (nshell + 1) / 2 + 1) * (int64_t)sizeof(braket_t) + 7) / 8);
    int64_t npairs = 0;
    double max_q = 0.0;
    for (int64_t i = 0; i < nshell; i++) {
        if (offs[i + 1] - offs[i] > max) max = offs[i + 1] - offs[i];
        for (int64_t j = 0; j <= i; j++) {
            const double q = schwarz[i * nshell + j];
            if (q > max_q) max_q = q;
        }
    }
    for (int64_t i = 0; i < nshell; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double q = schwarz[i * nshell + j];
            if (q * max_q < tol || q * max_q * glob < tol) continue;
            const int swap = offs[j + 1] - offs[j] > offs[i + 1] - offs[i];
            pairs[npairs++] = (braket_t){q, (int32_t)(swap ? j : i), (int32_t)(swap ? i : j)};
        }
    qsort(pairs, (size_t)npairs, sizeof(braket_t), by_braket_bound);
    double *parts = scr(3, nthreads * wid);
    int actual_threads = 1;
#pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
#pragma omp single
        actual_threads = omp_get_num_threads();
#endif
        double *mine = parts + THREAD_ID() * wid;
        memset(mine, 0, (size_t)wid * sizeof(double));
        double *blk = scr(4, max * max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t first = npairs - 1; first >= 0; first--) {
            for (int64_t second = 0; second <= first; second++) {
                const double quartet = pairs[first].q * pairs[second].q;
                if (quartet < tol || quartet * glob < tol) break;
                int64_t i = pairs[first].i, j = pairs[first].j, k = pairs[second].i, l = pairs[second].j;
                double j_peak = 0.0, k_peak = 0.0;
                if (nj) {
                    const double a = coul_bounds[i * nshell + j], b = coul_bounds[k * nshell + l];
                    j_peak = a > b ? a : b;
                }
                if (nk) {
                    const double a = ex_bounds[i * nshell + k], b = ex_bounds[i * nshell + l];
                    const double c = ex_bounds[j * nshell + k], d = ex_bounds[j * nshell + l];
                    const double m1 = a > b ? a : b, m2 = c > d ? c : d;
                    k_peak = m1 > m2 ? m1 : m2;
                }
                const int do_j = nj && (quartet * j_peak >= tol);
                const int do_k = nk && (quartet * k_peak >= tol);
                if (!do_j && !do_k) continue;
                if (offs[k + 1] - offs[k] > offs[i + 1] - offs[i]) {
                    const int64_t a = i, b = j;
                    i = k, j = l, k = a, l = b;
                }
                int shells[4] = {(int)i, (int)j, (int)k, (int)l};
                if (!INTEGRAL(fn, blk, shells, env, opt, work))
                    continue;
                quartet_t t;
                t.i0 = offs[i], t.j0 = offs[j], t.k0 = offs[k], t.l0 = offs[l];
                t.ni = offs[i + 1] - t.i0, t.nj = offs[j + 1] - t.j0;
                t.nk = offs[k + 1] - t.k0, t.nl = offs[l + 1] - t.l0;
                t.dbra = i != j, t.dket = k != l, t.other = first != second;
                t.bra_fac = (i == j ? 0.5 : 1.0) * (k == l ? 1.0 : 2.0);
                t.ket_fac = (k == l ? 0.5 : 1.0) * (i == j ? 1.0 : 2.0);
                t.k_wt = !general && first == second ? 0.5 : 1.0;
                if (do_j && do_k)
                    dispatch(blk, &data, &t, mine);
                else if (do_j)
                    dispatch(blk, &data_j, &t, mine);
                else
                    dispatch(blk, &data_k, &t, mine + nj * n * n);
            }
        }
    }
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t t = 0; t < wid; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < actual_threads; thr++) tot += parts[thr * wid + t];
        half[t] = tot;
    }
}

/* Assembly of the Coulomb and exchange matrices from the half accumulators of the direct quartet pass. */

/* output_m = half_m + half_m^T */
void gdft_sym_halves(const double *half, int64_t cnt, int64_t n, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t i = 0; i < n; i++) {
            const double *restrict src = half + m * n * n;
            double *restrict row = out + (m * n + i) * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++) row[j] = src[i * n + j] + src[j * n + i];
        }
}

/* total = sum over the spin densities */
void gdft_sum_mats(const double *mats, int64_t cnt, int64_t n, double *tot) {
    memcpy(tot, mats, (size_t)(n * n) * sizeof(double));
    for (int64_t m = 1; m < cnt; m++) {
        const double *restrict mat = mats + m * n * n;
#pragma omp simd
        for (int64_t t = 0; t < n * n; t++) tot[t] += mat[t];
    }
}

/* T_c = L R_c^T with left (n, k) and right (count, n, k), plus its transpose. */
void gdft_trans_dens(const double *left, const double *right, int64_t cnt, int64_t n, int64_t k,
                               double *transitions, double *trans, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t c = 0; c < cnt; c++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                const double val = dot(left + i * k, right + (c * n + j) * k, k);
                transitions[(c * n + i) * n + j] = val;
                trans[(c * n + j) * n + i] = val;
            }
}

/* output_c = half_c^T + half_{count + c} for non-symmetric exchange densities. */
void gdft_trans_comb(const double *half, int64_t cnt, int64_t n, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t c = 0; c < cnt; c++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                out[(c * n + i) * n + j] = half[(c * n + j) * n + i] + half[((cnt + c) * n + i) * n + j];
}

/* Derivatives of the Coulomb and exchange matrices at fixed densities. */

/* dJ/dR (atoms, 3, n, n) and dK^s/dR (spins, atoms, 3, n, n) at fixed symmetric densities. Each thread accumulates
 * half matrices H whose symmetrization H + H^T is the derivative. */
void gdft_eri_dfock(int64_t fn, int64_t opt, int64_t wsize, double *coul_out,
                                     double *ex_out, const int64_t *offs,
                                     const double *dens, const double *ex_dens, int64_t spins,
                                     const double *schwarz, int64_t nshell, double tol, int64_t n,
                                     int64_t atoms, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), matrices = 3 * (1 + spins), wid = matrices * n * n;
    int64_t npairs;
    pair_t *pairs = sorted_pairs(schwarz, nshell, 1, &npairs);
    const gdft_mark mark = gdft_arena_mark();
    double *parts = gdft_take((size_t)(nthreads * wid) * sizeof(double));
    int64_t *atom_starts = gdft_take((size_t)(atoms + 1) * sizeof(int64_t)); /* shells are ordered by atom */
    for (int64_t atom = 0, shell = 0; atom <= atoms; atom++) {
        while (shell < nshell && bas[8 * shell] < atom) shell++;
        atom_starts[atom] = shell;
    }
    for (int64_t atom = 0; atom < atoms; atom++) {
        memset(parts, 0, (size_t)(nthreads * wid) * sizeof(double));
#pragma omp parallel num_threads(nthreads)
        {
            double *mine = parts + THREAD_ID() * wid;
            double *blk = scr(1, 3 * max * max * max * max), *work = scr(2, wsize);
#pragma omp for schedule(dynamic, 1) collapse(2)
            for (int64_t i = atom_starts[atom]; i < atom_starts[atom + 1]; i++)
                for (int64_t j = 0; j < nshell; j++) {
                    const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                    const double bra = schwarz[i * nshell + j];
                    for (int64_t p = 0; p < npairs; p++) {
                        if (bra * pairs[p].q < tol) break;
                        const int64_t k = pairs[p].k, l = pairs[p].l;
                        const int64_t k0 = offs[k], nk = offs[k + 1] - k0;
                        const int64_t l0 = offs[l], nl = offs[l + 1] - l0;
                        int shells[4] = {(int)i, (int)j, (int)k, (int)l};
                        if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                        const int dist = k != l;
                        const double mirror = dist ? 2.0 : 1.0;
                        const int64_t size = ni * nj * nk * nl;
                        for (int64_t d = 0; d < nl; d++)
                            for (int64_t c = 0; c < nk; c++)
                                for (int64_t b = 0; b < nj; b++) {
                                    const int64_t q = j0 + b, lam = k0 + c, sig = l0 + d;
                                    for (int axis = 0; axis < 3; axis++) {
                                        const double *restrict v = blk + axis * size + ((d * nk + c) * nj + b) * ni;
                                        double *half = mine + axis * n * n;
                                        double *restrict row = half + q * n + i0;
                                        const double *restrict dq = dens + q * n + i0;
                                        const double pair = mirror * dens[lam * n + sig];
                                        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                                        for (int64_t a = 0; a < ni; a++) {
                                            row[a] -= v[a] * pair;
                                            sum += v[a] * dq[a];
                                        }
                                        half[lam * n + sig] -= mirror * sum;
                                        for (int64_t s = 0; s < spins; s++) {
                                            const double *mat = ex_dens + s * n * n;
                                            double *k_half = mine + (3 + 3 * s + axis) * n * n;
                                            double *restrict to_lam = k_half + lam * n + i0;
                                            const double to_lam_scl = mat[q * n + sig];
                                            const double *restrict from_sig = mat + sig * n + i0;
                                            double lam_sum = 0.0;
#pragma omp simd reduction(+ : lam_sum)
                                            for (int64_t a = 0; a < ni; a++) {
                                                to_lam[a] -= v[a] * to_lam_scl;
                                                lam_sum += v[a] * from_sig[a];
                                            }
                                            k_half[q * n + lam] -= lam_sum;
                                            if (!dist) continue;
                                            double *restrict to_sig = k_half + sig * n + i0;
                                            const double to_sig_scl = mat[q * n + lam];
                                            const double *restrict from_lam = mat + lam * n + i0;
                                            double sig_sum = 0.0;
#pragma omp simd reduction(+ : sig_sum)
                                            for (int64_t a = 0; a < ni; a++) {
                                                to_sig[a] -= v[a] * to_sig_scl;
                                                sig_sum += v[a] * from_lam[a];
                                            }
                                            k_half[q * n + sig] -= sig_sum;
                                        }
                                    }
                                }
                    }
                }
        }
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t m = 0; m < matrices; m++) {
            double *tgt = m < 3 ? coul_out + (atom * 3 + m) * n * n
                                   : ex_out + ((((m - 3) / 3) * atoms + atom) * 3 + (m - 3) % 3) * n * n;
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = 0; c < n; c++) {
                    double tot = 0.0;
                    for (int64_t thr = 0; thr < nthreads; thr++)
                        tot += parts[thr * wid + (m * n + r) * n + c] + parts[thr * wid + (m * n + c) * n + r];
                    tgt[r * n + c] = tot;
                }
        }
    }
    gdft_arena_free(mark);
}

/* Point potentials of shell pairs and their contractions. */

/* output (n, n, points) */
void gdft_grid_vpot(int64_t fn, int64_t opt, double *out, const int64_t *offs,
                          const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t n,
                          int64_t points, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    const int64_t wsize = grid_work(fn, points, env, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(0, points * max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            int shells[4] = {(int)i, (int)j, 0, (int)points};
            if (!INTEGRAL(fn, blk, shells, env, opt, work))
                memset(blk, 0, (size_t)(points * ni * nj) * sizeof(double));
            for (int64_t b = 0; b < nj; b++)
                for (int64_t a = 0; a < ni; a++) {
                    const double *src = blk + (b * ni + a) * points;
                    memcpy(out + ((i0 + a) * n + j0 + b) * points, src, (size_t)points * sizeof(double));
                    memcpy(out + ((j0 + b) * n + i0 + a) * points, src, (size_t)points * sizeof(double));
                }
        }
    }
}

/* output (items, n, points) = sum_nu A_mu_nu(g) vectors_item_nu(g) */
void gdft_grid_ctr(int64_t fn, int64_t opt, double *out, const int64_t *offs,
                        const int64_t *sh0, const int64_t *sh1, int64_t npairs,
                        const double *vecs, int64_t items, int64_t n, int64_t points, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), wid = items * n * points;
    const int64_t wsize = grid_work(fn, points, env, atm, natm, bas, nbas, env);
    double *parts = scr_zeroed(2, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * wid;
        double *blk = scr(3, points * max * max), *work = scr(4, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            int shells[4] = {(int)i, (int)j, 0, (int)points};
            if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
            for (int64_t b = 0; b < nj; b++)
                for (int64_t a = 0; a < ni; a++) {
                    const double *restrict vals = blk + (b * ni + a) * points;
                    for (int64_t item = 0; item < items; item++) {
                        const double *restrict col = vecs + (item * n + j0 + b) * points;
                        double *restrict row_out = mine + (item * n + i0 + a) * points;
#pragma omp simd
                        for (int64_t p = 0; p < points; p++) row_out[p] += vals[p] * col[p];
                        if (i == j) continue;
                        const double *restrict row = vecs + (item * n + i0 + a) * points;
                        double *restrict col_out = mine + (item * n + j0 + b) * points;
#pragma omp simd
                        for (int64_t p = 0; p < points; p++) col_out[p] += vals[p] * row[p];
                    }
                }
        }
    }
    reduce(out, parts, wid, nthreads);
}

/* output (orbital shells, 3): screened bra-derivative potentials with w (L_nu R_mu + R_nu L_mu) */
void gdft_grid_grad(int64_t fn, int64_t opt, double *out, const int64_t *offs,
                        const int64_t *ao_sh, const double *left, const double *right, const double *wts,
                        const int8_t *mask, int64_t points, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), origin = ao_sh[0];
    const int64_t cnt = ao_sh[1] - origin;
    const int64_t wsize = grid_work(fn, points, env, atm, natm, bas, nbas, env);
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(5, 3 * points * max * max), *work = scr(6, wsize), *pair = scr(7, points);
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++) {
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0;
            double tot[3] = {0.0, 0.0, 0.0};
            for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                if (!mask[(i - origin) * cnt + j - origin]) continue;
                const int64_t j0 = offs[j], nj = offs[j + 1] - j0;
                int shells[4] = {(int)i, (int)j, 0, (int)points};
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                const int64_t size = ni * nj * points;
                for (int64_t b = 0; b < nj; b++)
                    for (int64_t a = 0; a < ni; a++) {
                        const double *restrict lr = left + (i0 + a) * points, *restrict rc = right + (j0 + b) * points;
                        const double *restrict rr = right + (i0 + a) * points, *restrict lc = left + (j0 + b) * points;
#pragma omp simd
                        for (int64_t p = 0; p < points; p++) pair[p] = wts[p] * (lr[p] * rc[p] + rr[p] * lc[p]);
                        for (int axis = 0; axis < 3; axis++)
                            tot[axis] += dot(blk + axis * size + (b * ni + a) * points, pair, points);
                    }
            }
            for (int axis = 0; axis < 3; axis++) out[3 * (i - origin) + axis] = tot[axis];
        }
    }
}

/* Two-index integral matrices. */

/* output (components, bra functions, ket functions) */
void gdft_int_mat(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                          const int64_t *bra_shells, const int64_t *ket_shells, int64_t hermitian, int64_t comp,
                          int64_t rows, int64_t cols, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    const int64_t bra_origin = offs[bra_shells[0]], ket_origin = offs[ket_shells[0]];
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(0, comp * max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = bra_shells[1] - 1; i >= bra_shells[0]; i--) {
            const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i] - bra_origin;
            const int64_t stop = hermitian ? ket_shells[0] + i - bra_shells[0] + 1 : ket_shells[1];
            for (int64_t j = ket_shells[0]; j < stop; j++) {
                const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j] - ket_origin;
                int shells[2] = {(int)i, (int)j};
                if (!INTEGRAL(fn, blk, shells, env, opt, work))
                    memset(blk, 0, (size_t)(comp * ni * nj) * sizeof(double));
                for (int64_t c = 0; c < comp; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double val = blk[(c * nj + b) * ni + a];
                            out[(c * rows + i0 + a) * cols + j0 + b] = val;
                            if (hermitian) out[(c * rows + j0 + b) * cols + i0 + a] = val;
                        }
            }
        }
    }
}

/* output (naux, 3): sum_Q derivative[axis][P][Q] c_P c_Q, the metric weights of one coefficient vector. */
void gdft_met_gcoeff(const double *deriv, const double *coeff, int64_t naux,
                                       double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t p = 0; p < naux; p++)
        for (int64_t axis = 0; axis < 3; axis++) {
            const double *row = deriv + (axis * naux + p) * naux;
            double tot = 0.0;
            for (int64_t q = 0; q < naux; q++) tot += row[q] * coeff[q];
            out[3 * p + axis] = coeff[p] * tot;
        }
}

/* output (naux, 3): sum_Q derivative[axis][P][Q] weights[P][Q] */
void gdft_metric_grad(const double *deriv, const double *wts, int64_t naux, double *out,
                          int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t p = 0; p < naux; p++)
        for (int axis = 0; axis < 3; axis++)
            out[3 * p + axis] = dot(deriv + (axis * naux + p) * naux, wts + p * naux, naux);
}

/* Operator-derivative nuclear-attraction gradient. */

/* output (atoms, 3): -2 Z_A <d mu| 1/|r - R_A| |nu> D_mu_nu, all single precision; the libcint block stays double
 * because that is libcint's ABI; the per-thread row accumulators stay double so the reduction keeps its digits. */
void gdft_nuc_grad(int64_t fn, int64_t opt, int64_t wsize, float *out, const int64_t *offs,
                           const float *dens, const int64_t *ao_sh, int64_t n, int64_t nparameters, TABLES,
                           int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), origin = offs[ao_sh[0]];
    double *parts = scr_zeroed(0, nthreads * natm * 3);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * natm * 3;
        double *blk = scr(1, 3 * max * max), *work = scr(2, wsize), *loc = scr(3, nparameters);
        memcpy(loc, env, (size_t)nparameters * sizeof(double));
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t atom = 0; atom < natm; atom++)
            for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++) {
                const int64_t slot = atm[atom * 6 + 1];
                for (int axis = 0; axis < 3; axis++) loc[4 + axis] = env[slot + axis];
                const int64_t i0 = offs[i] - origin, ni = offs[i + 1] - offs[i];
                for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                    const int64_t j0 = offs[j] - origin, nj = offs[j + 1] - offs[j];
                    int shells[2] = {(int)i, (int)j};
                    if (!INTEGRAL(fn, blk, shells, loc, opt, work)) continue;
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
        for (int64_t thr = 0; thr < nthreads; thr++) tot += parts[(size_t)thr * (size_t)(natm * 3) + t];
        out[t] = (float)tot;
    }
    for (int64_t atom = 0; atom < natm; atom++)
        for (int c = 0; c < 3; c++) out[3 * atom + c] *= -2.0f * (float)atm[atom * 6];
}

/* Four-center derivative integrals contracted with densities. */

/* output (orbital shells, 3): int2e_ip1 contracted with bilinear density pairs, accumulated on the bra shell. */
void gdft_rep_grad(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                             const double *coulomb_first, const double *coulomb_second, const double *coulomb_weights,
                             int64_t ncoulomb, const double *exchange_first, const double *exchange_second,
                             const double *exchange_weights, int64_t nexchange, const double *schwarz, int64_t nshell,
                             double tol, int64_t n, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    gdft_mark mark = gdft_arena_mark();
    wts_t w = {coulomb_first, coulomb_second, coulomb_weights, exchange_first, exchange_second, exchange_weights,
                 ncoulomb, nexchange, n, nshell, NULL};
    prepare_weights(&w, offs, nthreads);
    const int64_t s = nshell * nshell;
    double *c1 = gdft_take(ncoulomb * n * n * sizeof(double));
    double *e1 = gdft_take(nexchange * n * n * sizeof(double));
    double *wb = gdft_take(2 * (ncoulomb + nexchange) * s * sizeof(double));
    if (ncoulomb * n * n) memcpy(c1, w.coul_first, (size_t)(ncoulomb * n * n) * sizeof(double));
    if (nexchange * n * n) memcpy(e1, w.ex_first, (size_t)(nexchange * n * n) * sizeof(double));
    if (2 * (ncoulomb + nexchange) * s) memcpy(wb, w.bounds, (size_t)(2 * (ncoulomb + nexchange) * s) * sizeof(double));
    w.coul_first = c1; w.ex_first = e1; w.bounds = wb;
    int64_t npairs;
    pair_t *pairs_scr = sorted_pairs(schwarz, nshell, 1, &npairs);
    pair_t *pairs = gdft_take(npairs * sizeof(pair_t));
    if (npairs) memcpy(pairs, pairs_scr, (size_t)npairs * sizeof(pair_t));
    double *parts = scr_zeroed(0, nthreads * nshell * 3);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * nshell * 3;
        double *blk = scr(1, 3 * max * max * max * max), *work = scr(2, wsize);
        double *wt = scr(3, max);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t i = 0; i < nshell; i++)
            for (int64_t j = 0; j < nshell; j++) {
                const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                const double bra = schwarz[i * nshell + j];
                double tot[3] = {0.0, 0.0, 0.0};
                for (int64_t p = 0; p < npairs; p++) {
                    if (bra * pairs[p].q < tol) break;
                    const int64_t k = pairs[p].k, l = pairs[p].l;
                    const double mirror = k != l ? 1.0 : 0.0;
                    if (bra * pairs[p].q * wt_bound(&w, i, j, k, l, mirror) < 0.1 * tol) continue;
                    const int64_t k0 = offs[k], nk = offs[k + 1] - k0, l0 = offs[l], nl = offs[l + 1] - l0;
                    int shells[4] = {(int)i, (int)j, (int)k, (int)l};
                    if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                    const int64_t size = ni * nj * nk * nl;
                    for (int64_t d = 0; d < nl; d++)
                        for (int64_t c = 0; c < nk; c++)
                            for (int64_t b = 0; b < nj; b++) {
                                wt_vec(&w, wt, i0, ni, j0 + b, k0 + c, l0 + d, mirror);
                                const double *vals = blk + ((d * nk + c) * nj + b) * ni;
                                for (int axis = 0; axis < 3; axis++)
                                    tot[axis] += dot(vals + axis * size, wt, ni);
                            }
                }
                for (int axis = 0; axis < 3; axis++) mine[3 * i + axis] += tot[axis];
            }
    }
    reduce(out, parts, nshell * 3, nthreads);
    gdft_arena_free(mark);
}

/* Four-center second-derivative integrals contracted with densities. */

/* output (atoms, atoms, 3, 3) += family_weight times the nine-component second-derivative ERIs contracted with the pair
 * density, rows by the atom of the bra shell and columns by the atom of the shell at second_position. */
void gdft_rep_hess(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                            const int64_t *sh_atm, int64_t second_pos, int64_t ket_sym,
                            const double *coulomb_first, const double *coulomb_second, const double *coulomb_weights,
                            int64_t ncoulomb, const double *exchange_first, const double *exchange_second,
                            const double *exchange_weights, int64_t nexchange, const double *schwarz, int64_t nshell,
                            double tol, int64_t n, int64_t atoms, double family_wt, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), wid = atoms * atoms * 9;
    gdft_mark mark = gdft_arena_mark();
    wts_t w = {coulomb_first, coulomb_second, coulomb_weights, exchange_first, exchange_second, exchange_weights,
                 ncoulomb, nexchange, n, nshell, NULL};
    prepare_weights(&w, offs, nthreads);
    const int64_t s = nshell * nshell;
    double *c1 = gdft_take(ncoulomb * n * n * sizeof(double));
    double *e1 = gdft_take(nexchange * n * n * sizeof(double));
    double *wb = gdft_take(2 * (ncoulomb + nexchange) * s * sizeof(double));
    if (ncoulomb * n * n) memcpy(c1, w.coul_first, (size_t)(ncoulomb * n * n) * sizeof(double));
    if (nexchange * n * n) memcpy(e1, w.ex_first, (size_t)(nexchange * n * n) * sizeof(double));
    if (2 * (ncoulomb + nexchange) * s) memcpy(wb, w.bounds, (size_t)(2 * (ncoulomb + nexchange) * s) * sizeof(double));
    w.coul_first = c1; w.ex_first = e1; w.bounds = wb;
    int64_t npairs;
    pair_t *pairs_scr = sorted_pairs(schwarz, nshell, (int)ket_sym, &npairs);
    pair_t *pairs = gdft_take(npairs * sizeof(pair_t));
    if (npairs) memcpy(pairs, pairs_scr, (size_t)npairs * sizeof(pair_t));
    double *parts = scr_zeroed(0, nthreads * wid);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * wid;
        double *blk = scr(1, 9 * max * max * max * max), *work = scr(2, wsize);
        double *wt = scr(3, max);
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t i = 0; i < nshell; i++)
            for (int64_t j = 0; j < nshell; j++) {
                const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                const double bra = schwarz[i * nshell + j];
                for (int64_t p = 0; p < npairs; p++) {
                    if (bra * pairs[p].q < tol) break;
                    const int64_t k = pairs[p].k, l = pairs[p].l;
                    if (bra * pairs[p].q * wt_bound(&w, i, j, k, l, 1.0) < 0.1 * tol) continue;
                    const int64_t k0 = offs[k], nk = offs[k + 1] - k0, l0 = offs[l], nl = offs[l + 1] - l0;
                    int shells[4] = {(int)i, (int)j, (int)k, (int)l};
                    if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                    const double mirror = ket_sym && k != l ? 2.0 : 1.0;
                    const int64_t size = ni * nj * nk * nl;
                    const int64_t tgt = sh_atm[second_pos == 1 ? j : second_pos == 2 ? k : i];
                    double tot[9] = {0.0};
                    for (int64_t d = 0; d < nl; d++)
                        for (int64_t c = 0; c < nk; c++)
                            for (int64_t b = 0; b < nj; b++) {
                                wt_vec(&w, wt, i0, ni, j0 + b, k0 + c, l0 + d, 1.0);
                                const double *vals = blk + ((d * nk + c) * nj + b) * ni;
                                for (int comp = 0; comp < 9; comp++) {
                                    const double *restrict x = vals + comp * size;
                                    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                                    for (int64_t a = 0; a < ni; a++) sum += x[a] * wt[a];
                                    tot[comp] += sum;
                                }
                            }
                    for (int comp = 0; comp < 9; comp++)
                        mine[(sh_atm[i] * atoms + tgt) * 9 + comp] += mirror * tot[comp];
                }
            }
    }
    double *sum = scr(4, wid);
    reduce(sum, parts, wid, nthreads);
    for (int64_t t = 0; t < wid; t++) out[t] += family_wt * sum[t];
}

/* Schwarz factors and the dense four-center repulsion tensor. */

void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                  const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t nshell, TABLES,
                  int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(0, max * max * max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t size = (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
            int shells[4] = {(int)i, (int)j, (int)i, (int)j};
            double peak = 0.0;
            if (INTEGRAL(fn, blk, shells, env, opt, work))
                for (int64_t t = 0; t < size * size; t++) {
                    const double v = fabs(blk[t]);
                    peak = v > peak ? v : peak;
                }
            out[i * nshell + j] = out[j * nshell + i] = sqrt(peak);
        }
    }
}

void gdft_eri(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                             const int64_t *sh0, const int64_t *sh1, int64_t npairs,
                             const double *schwarz, int64_t nshell, double tol, int64_t n, TABLES,
                             int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(2, max * max * max * max), *work = scr(3, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t bra = npairs - 1; bra >= 0; bra--) {
            const int64_t i = sh0[bra], j = sh1[bra];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            for (int64_t ket = 0; ket <= bra; ket++) {
                const int64_t k = sh0[ket], l = sh1[ket];
                if (schwarz[i * nshell + j] * schwarz[k * nshell + l] < tol) continue;
                const int64_t k0 = offs[k], nk = offs[k + 1] - k0, l0 = offs[l], nl = offs[l + 1] - l0;
                int shells[4] = {(int)i, (int)j, (int)k, (int)l};
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                for (int64_t d = 0; d < nl; d++)
                    for (int64_t c = 0; c < nk; c++)
                        for (int64_t b = 0; b < nj; b++)
                            for (int64_t a = 0; a < ni; a++) {
                                const double v = blk[((d * nk + c) * nj + b) * ni + a];
                                const int64_t p = i0 + a, q = j0 + b, r = k0 + c, s = l0 + d;
                                out[((p * n + q) * n + r) * n + s] = v;
                                out[((q * n + p) * n + r) * n + s] = v;
                                out[((p * n + q) * n + s) * n + r] = v;
                                out[((q * n + p) * n + s) * n + r] = v;
                                out[((r * n + s) * n + p) * n + q] = v;
                                out[((s * n + r) * n + p) * n + q] = v;
                                out[((r * n + s) * n + q) * n + p] = v;
                                out[((s * n + r) * n + q) * n + p] = v;
                            }
            }
        }
    }
}

/* Shell index lists, block offsets, and per-exponent parameter buffers prepared for the shell loops. */

/* Canonical pairs i >= j of shells [start, stop) in row-major triangular order. */
void gdft_shell_pairs(int64_t start, int64_t stop, int64_t *first, int64_t *second) {
    int64_t pair = 0;
    for (int64_t i = start; i < stop; i++)
        for (int64_t j = start; j <= i; j++, pair++) {
            first[pair] = i;
            second[pair] = j;
        }
}

/* Offsets of consecutive shell-triple blocks in a flat buffer; returns the total length. */
int64_t gdft_blk_starts(const int64_t *offs, const int64_t *first, const int64_t *second, const int64_t *third,
                          int64_t cnt, int64_t *starts) {
    int64_t tot = 0;
    for (int64_t t = 0; t < cnt; t++) {
        starts[t] = tot;
        tot += (offs[first[t] + 1] - offs[first[t]]) * (offs[second[t] + 1] - offs[second[t]]) *
                 (offs[third[t] + 1] - offs[third[t]]);
    }
    return tot;
}

/* output (groups, length + 3 points): one libcint parameter buffer per exponent group, each listing every point. */
void gdft_chg_params(const double *base, int64_t len, const double *points, int64_t npoints,
                            const double *expn, int64_t groups, int64_t cnt_slot, int64_t pointer_slot,
                            int64_t expo_slot, double *out) {
    const int64_t wid = len + 3 * npoints;
    for (int64_t g = 0; g < groups; g++) {
        double *row = out + g * wid;
        memcpy(row, base, (size_t)len * sizeof(double));
        memcpy(row + len, points, (size_t)(3 * npoints) * sizeof(double));
        row[cnt_slot] = (double)npoints;
        row[pointer_slot] = (double)len;
        row[expo_slot] = expn[g] * expn[g];
    }
}

/* Screened shell pairs of the surface-charge integrals and their contractions with matrices and charges. */

/* Pairs i >= j of the first nshell shells whose most diffuse primitives overlap above threshold:
 * exp(-a b R^2 / (a + b)) >= threshold. Outputs hold up to nshell (nshell + 1) / 2 entries; returns the pair count. */
int64_t gdft_scr_pairs(const int64_t *offs, int64_t shells, double tol, int64_t *first, int64_t *second,
                            int64_t *row_off, TABLES) {
    (void)natm;
    (void)nbas;
    double *diff = scr(0, shells);
    for (int64_t s = 0; s < shells; s++) {
        double min_val = INFINITY;
        for (int p = 0; p < bas[8 * s + 2]; p++)
            if (env[bas[8 * s + 5] + p] < min_val) min_val = env[bas[8 * s + 5] + p];
        diff[s] = min_val;
    }
    int64_t cnt = 0;
    row_off[0] = 0;
    for (int64_t i = 0; i < shells; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double *a = env + atm[6 * bas[8 * i] + 1], *b = env + atm[6 * bas[8 * j] + 1];
            double sep = 0.0;
            for (int axis = 0; axis < 3; axis++) sep += (a[axis] - b[axis]) * (a[axis] - b[axis]);
            if (!(exp(-diff[i] * diff[j] / (diff[i] + diff[j]) * sep) >= tol)) continue;
            first[cnt] = i;
            second[cnt] = j;
            row_off[cnt + 1] =
                row_off[cnt] + (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
            cnt++;
        }
    return cnt;
}

/* Function indices of every packed row (first shell's function fastest) and one for rows of distinct shells. */
void gdft_row_fns(const int64_t *offs, const int64_t *first, const int64_t *second, int64_t npairs,
                        int64_t *ao0, int64_t *ao1, float *off_diag) {
    int64_t row = 0;
    for (int64_t pair = 0; pair < npairs; pair++) {
        const int64_t i = first[pair], j = second[pair];
        for (int64_t b = offs[j]; b < offs[j + 1]; b++)
            for (int64_t a = offs[i]; a < offs[i + 1]; a++, row++) {
                ao0[row] = a;
                ao1[row] = b;
                off_diag[row] = i != j ? 1.0f : 0.0f;
            }
    }
}

/* Keep the pairs whose density block peak reaches threshold; returns the kept count. */
int64_t gdft_act_pairs(const float *dens, const int64_t *offs, int64_t n, const int64_t *first,
                          const int64_t *second, int64_t npairs, double tol, int64_t *kept_first,
                          int64_t *kept_second, int64_t *row_off, int64_t nthreads) {
    const int64_t cnt = npairs;
    float *peaks = float_scr(1, cnt);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 4)
    for (int64_t pair = 0; pair < cnt; pair++) {
        const int64_t i = first[pair], j = second[pair];
        float peak = 0.0f;
        for (int64_t a = offs[i]; a < offs[i + 1]; a++) {
            const float *restrict row = dens + a * n;
#pragma omp simd reduction(max : peak)
            for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                const float v = fabsf(row[b]);
                peak = v > peak ? v : peak;
            }
        }
        peaks[pair] = peak;
    }
    int64_t kept = 0;
    row_off[0] = 0;
    for (int64_t pair = 0; pair < cnt; pair++) {
        const int64_t i = first[pair], j = second[pair];
        if (!(peaks[pair] >= tol)) continue;
        kept_first[kept] = i;
        kept_second[kept] = j;
        row_off[kept + 1] = row_off[kept] + (offs[i + 1] - offs[i]) * (offs[j + 1] - offs[j]);
        kept++;
    }
    return kept;
}

/* packed (count, rows) = X[mu nu] + off_diagonal X[nu mu] */
void gdft_pack_rows(const float *mats, int64_t cnt, int64_t n, const int64_t *ao0,
                    const int64_t *ao1, const float *off_diag, int64_t rows, float *pack,
                    int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t m = 0; m < cnt; m++) {
        const float *restrict mat = mats + m * n * n;
        float *restrict out = pack + m * rows;
        for (int64_t r = 0; r < rows; r++) {
            const int64_t a = ao0[r], b = ao1[r];
            out[r] = mat[a * n + b] + off_diag[r] * mat[b * n + a];
        }
    }
}

/* output[m][start + g] = sum_r packed[m][r] integrals[r][g] */
void gdft_surf_vpot(const gdft_blas *blas, const float *pack, int64_t cnt, const float *ints,
                             int64_t rows, int64_t points, int64_t start, int64_t tot, float *out) {
    if (cnt && rows && points)
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, points, rows, 1.0f, pack, rows, ints, points, 0.0f,
                    out + start, tot);
}

/* packed[m][r] (= or +=) sum_g weights[m][start + g] integrals[r][g] */
void gdft_surf_rows(const gdft_blas *blas, const float *wts, int64_t cnt, int64_t tot, int64_t start,
                       const float *ints, int64_t rows, int64_t points, int64_t acc, float *pack) {
    if (!acc) memset(pack, 0, (size_t)(cnt * rows) * sizeof(float));
    if (cnt && rows && points)
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, rows, points, 1.0f, wts + start, tot, ints, points,
                    1.0f, pack, rows);
}

/* Symmetric matrices (count, n, n) from packed rows; elements of screened pairs are zero. */
void gdft_scatter_rows(const float *pack, int64_t cnt, int64_t rows, const int64_t *ao0,
                       const int64_t *ao1, int64_t n, float *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t m = 0; m < cnt; m++) {
        float *restrict mat = out + m * n * n;
        memset(mat, 0, (size_t)(n * n) * sizeof(float));
        const float *restrict row = pack + m * rows;
        for (int64_t r = 0; r < rows; r++) {
            const int64_t a = ao0[r], b = ao1[r];
            mat[a * n + b] = mat[b * n + a] = row[r];
        }
    }
}

/* Three-center integrals of selected triples and their contractions. */

/* Selected triples into a flat buffer in libcint layout. */
void gdft_3c_blks(int64_t fn, int64_t opt, int64_t wsize, double *out,
                              const int64_t *blk0, const int64_t *bnds, int64_t ngroups,
                              const int64_t *sh0, const int64_t *sh1,
                              const int64_t *aux_sh, TABLES, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        double *work = scr(0, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t group = 0; group < ngroups; group++)
            for (int64_t t = bnds[group]; t < bnds[group + 1]; t++) {
                int shells[3] = {(int)sh0[t], (int)sh1[t], (int)aux_sh[t]};
                INTEGRAL(fn, out + blk0[t], shells, env, opt, work);
            }
    }
}

/* output (triples, 3) = f sum (d mu nu|P) c_P D_mu_nu */
void gdft_3c_blk_grad(int64_t fn, int64_t opt, int64_t wsize, double *out,
                                       const int64_t *bnds, int64_t ngroups, const int64_t *sh0,
                                       const int64_t *sh1, const int64_t *aux_sh,
                                       const int64_t *offs, int64_t aux_origin, const double *coeff,
                                       const double *dens, int64_t n, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(1, 3 * max * max * max), *work = scr(2, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t group = 0; group < ngroups; group++)
            for (int64_t t = bnds[group]; t < bnds[group + 1]; t++) {
                const int64_t i = sh0[t], j = sh1[t], k = aux_sh[t];
                int shells[3] = {(int)i, (int)j, (int)k};
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
                const int64_t k0 = offs[k] - aux_origin, nk = offs[k + 1] - offs[k];
                const double mult = i == j ? 1.0 : 2.0;
                for (int axis = 0; axis < 3; axis++) {
                    double tot = 0.0;
                    for (int64_t c = 0; c < nk; c++)
                        for (int64_t b = 0; b < nj; b++) {
                            const double *restrict vals = blk + ((axis * nk + c) * nj + b) * ni;
                            const double *restrict row = dens + (j0 + b) * n + i0;
                            double partial = 0.0;
#pragma omp simd reduction(+ : partial)
                            for (int64_t a = 0; a < ni; a++) partial += vals[a] * row[a];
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
    const int64_t max = max_shell(offs, nbas), origin = offs[aux_sh[0]];
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(3, max * max * max), *work = scr(4, wsize);
        double *tot = scr(5, max * max);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            memset(tot, 0, (size_t)(ni * nj) * sizeof(double));
            for (int64_t k = aux_sh[0]; k < aux_sh[1]; k++) {
                int shells[3] = {(int)i, (int)j, (int)k};
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                for (int64_t c = 0; c < offs[k + 1] - offs[k]; c++) {
                    const double wt = wts[offs[k] - origin + c];
                    const double *restrict vals = blk + c * nj * ni;
#pragma omp simd
                    for (int64_t t = 0; t < ni * nj; t++) tot[t] += wt * vals[t];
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
void gdft_3c_full(int64_t fn, int64_t opt, int64_t wsize, float *out, const int64_t *offs,
                            const int64_t *sh0, const int64_t *sh1, const int64_t *aux_sh,
                            int64_t npairs, int64_t comp, int64_t n, int64_t naux, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), origin = offs[aux_sh[0]];
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(0, comp * max * max * max), *work = scr(1, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0, j0 = offs[j], nj = offs[j + 1] - j0;
            for (int64_t k = aux_sh[0]; k < aux_sh[1]; k++) {
                const int64_t k0 = offs[k] - origin, nk = offs[k + 1] - offs[k];
                int shells[3] = {(int)i, (int)j, (int)k};
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                /* The auxiliary function is the fastest axis of the output and the first of the libcint block, so the
                 * copy runs an output-contiguous run of nk per (component, row, column) instead of the strided store an
                 * a-innermost loop forces. */
                for (int64_t c = 0; c < comp; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++) {
                            const double *restrict src = blk + (c * nk * nj + b) * ni + a;
                            float *restrict upper = out + ((c * n + i0 + a) * n + j0 + b) * naux + k0;
                            float *restrict lower = out + ((c * n + j0 + b) * n + i0 + a) * naux + k0;
#pragma omp simd
                            for (int64_t z = 0; z < nk; z++) {
                                const float val = (float)src[z * nj * ni];
                                upper[z] = val;
                                lower[z] = val;
                            }
                        }
            }
        }
    }
}

/* output (components, n, n, auxiliary) over ordered orbital shell pairs, screened by Schwarz bounds. */
void gdft_3c_deriv(int64_t fn, int64_t opt, int64_t wsize, float *out,
                                   const int64_t *offs, const int64_t *ao_sh,
                                   const int64_t *aux_sh, int64_t comp, int64_t n, int64_t naux,
                                   int64_t pair_symmetry, const float *schwarz, const float *aux_bounds,
                                   double tol, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    const int64_t orb_first = ao_sh[0], norb = ao_sh[1] - orb_first;
    const int64_t aux_first = aux_sh[0], naux_shell = aux_sh[1] - aux_first;
    const int64_t origin = offs[orb_first], aux_origin = offs[aux_first];
    float max_aux = 0.0f;
    for (int64_t k = 0; k < naux_shell; k++)
        if (aux_bounds[k] > max_aux) max_aux = aux_bounds[k];
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(2, comp * max * max * max), *work = scr(3, wsize);
/* The inner bound is loop invariant so the pair can be collapsed: an inner start of ``i`` is not a canonical form and
 * makes the whole translation unit fail to compile with OpenMP, which silently serializes every kernel of this library. */
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t i = ao_sh[0]; i < ao_sh[1]; i++)
            for (int64_t j = ao_sh[0]; j < ao_sh[1]; j++) {
                if (pair_symmetry && j < i) continue;
                const float pair_bound = schwarz[(i - orb_first) * norb + (j - orb_first)];
                if ((double)pair_bound * (double)max_aux < tol) continue;
                const int64_t i0 = offs[i] - origin, ni = offs[i + 1] - offs[i];
                const int64_t j0 = offs[j] - origin, nj = offs[j + 1] - offs[j];
                for (int64_t k = aux_first; k < aux_sh[1]; k++) {
                    if ((double)pair_bound * (double)aux_bounds[k - aux_first] < tol) continue;
                    const int64_t k0 = offs[k] - aux_origin, nk = offs[k + 1] - offs[k];
                    int shells[3] = {(int)i, (int)j, (int)k};
                    if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                    for (int64_t c = 0; c < comp; c++)
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b < nj; b++) {
                                float *restrict dst = out + ((c * n + i0 + a) * n + j0 + b) * naux + k0;
                                const double *restrict src = blk + (c * nk * nj + b) * ni + a;
#pragma omp simd
                                for (int64_t z = 0; z < nk; z++) dst[z] = (float)src[z * nj * ni];
                            }
                }
            }
    }
}

/* output (components, n, n, naux): mirror the upper orbital-pair triangle onto the lower one, block by block. With
 * transpose_axes the nine components are (a, b) pairs and block (a, b) mirrors onto block (b, a), as the
 * one-derivative-per-center integrals require. */
void gdft_3c_mirror(float *out, int64_t comp, int64_t n, int64_t naux, int64_t trans_axes,
                              int64_t nthreads) {
    const int64_t blks = trans_axes ? 9 : comp;
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t c = 0; c < blks; c++)
        for (int64_t i = 0; i < n; i++) {
            const int64_t tgt = trans_axes ? (c % 3) * 3 + c / 3 : c;
            for (int64_t j = i + 1; j < n; j++)
                memcpy(out + ((tgt * n + j) * n + i) * naux, out + ((c * n + i) * n + j) * naux,
                       (size_t)naux * sizeof(float));
        }
}

/* output[auxiliary][row (row + 1) / 2 + column] for the lower triangle of the orbital pair. Every entry is a float32
 * because the fitting factors are stored in single precision; the library block stays double because libcint writes it.
 * The Schwarz product pair_bounds[pair] * auxiliary_bounds[k - aux_first] bounds every integral of a shell triple, so a
 * triple below threshold keeps its zeroed entries instead of being evaluated. */
void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, float *out,
                              const int64_t *offs, const int64_t *sh0, const int64_t *sh1,
                              int64_t npairs, const int64_t *aux_sh, int64_t stride, const float *pair_bounds,
                              const float *aux_bounds, double tol, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), aux_first = aux_sh[0], aux_stop = aux_sh[1];
    const int64_t origin = offs[aux_first];
#pragma omp parallel num_threads(nthreads)
    {
        double *blk = scr(4, max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair = npairs - 1; pair >= 0; pair--) {
            const int64_t i = sh0[pair], j = sh1[pair];
            const int64_t i0 = offs[i], ni = offs[i + 1] - i0;
            const int64_t j0 = offs[j], nj = offs[j + 1] - j0;
            const float pair_bound = pair_bounds[pair];
            int shells[3] = {(int)i, (int)j, 0};
            for (int64_t k = aux_first; k < aux_stop; k++) {
                if (pair_bound * aux_bounds[k - aux_first] < tol) continue;
                const int64_t k0 = offs[k] - origin, nk = offs[k + 1] - offs[k];
                shells[2] = (int)k;
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) memset(blk, 0, (size_t)(ni * nj * nk) * sizeof(double));
                for (int64_t c = 0; c < nk; c++) {
                    float *restrict tgt = out + (k0 + c) * stride;
                    if (i0 >= j0) {
                        /* walk the packed row, so the stores are contiguous */
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a, lim = i == j ? a + 1 : nj;
                            float *restrict to = tgt + row * (row + 1) / 2 + j0;
                            const double *restrict src = blk + c * nj * ni + a;
                            for (int64_t b = 0; b < lim; b++) to[b] = (float)src[b * ni];
                        }
                        continue;
                    }
                    for (int64_t b = 0; b < nj; b++) {
                        const int64_t col = j0 + b;
                        const double *restrict src = blk + (c * nj + b) * ni;
                        for (int64_t a = 0; a < ni; a++) {
                            const int64_t row = i0 + a;
                            if (i == j && row < col) continue;
                            const int64_t hi = row >= col ? row : col, lo = row >= col ? col : row;
                            tgt[hi * (hi + 1) / 2 + lo] = (float)src[a];
                        }
                    }
                }
            }
        }
    }
}

/* Derivative three-center integrals contracted with fitted weights. */

/* Largest |density| over every shell block of the orbital range, single precision like the density itself. */
static void dens_pair_maxima(const float *dens, const int64_t *offs, int64_t nshell, int64_t n, float *out,
                                int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) collapse(2)
    for (int64_t i = 0; i < nshell; i++)
        for (int64_t j = 0; j < nshell; j++) {
            float peak = 0.0f;
            for (int64_t a = offs[i]; a < offs[i + 1]; a++) {
                const float *restrict row = dens + a * n;
#pragma omp simd reduction(max : peak)
                for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                    const float v = fabsf(row[b]);
                    peak = v > peak ? v : peak;
                }
            }
            out[i * nshell + j] = peak;
        }
}

/* pair_bounds[i][j] = schwarz[i][j] * max |weights[P][mu][nu]| over every auxiliary function and the shell pair. */
static void wt_pair_bounds(const float *wts, const int64_t *offs, int64_t first, int64_t norb, int64_t naux,
                               int64_t nao, const float *schwarz, double *pair_bounds, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int64_t i = 0; i < norb; i++)
        for (int64_t j = i; j < norb; j++) {
            float bound = 0.0f;
            for (int64_t c = 0; c < naux; c++)
                for (int64_t a = offs[first + i]; a < offs[first + i + 1]; a++) {
                    const float *restrict row = wts + (c * nao + a) * nao;
                    for (int64_t b = offs[first + j]; b < offs[first + j + 1]; b++) {
                        const float v = fabsf(row[b]);
                        bound = v > bound ? v : bound;
                    }
                }
            pair_bounds[i * norb + j] = (double)schwarz[i * norb + j] * (double)bound;
            pair_bounds[j * norb + i] = (double)schwarz[j * norb + i] * (double)bound;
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
                                const int64_t *ao_sh, const int64_t *aux_sh, const float *wts,
                                const float *coeff, const float *dens, int64_t nao, const float *schwarz,
                                double tol, float *orb_rows, float *aux_rows, TABLES,
                                int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    const int64_t first = ao_sh[0], norb = ao_sh[1] - first;
    const int64_t aux_first = aux_sh[0], naux_shell = aux_sh[1] - aux_first;
    const int64_t aux_origin = offs[aux_first], naux = offs[aux_sh[1]] - aux_origin;
    const int64_t wid = 3 * (norb + naux_shell);
    double *parts = scr_zeroed(0, nthreads * wid);
    double *pair_bounds = scr(4, norb * norb), *aux_bounds = scr(5, naux_shell);
    if (wts) {
        wt_pair_bounds(wts, offs, first, norb, naux, nao, schwarz, pair_bounds, nthreads);
        for (int64_t k = 0; k < naux_shell; k++) aux_bounds[k] = 1.0;
    } else {
        float *maxima = float_scr(6, norb * norb);
        dens_pair_maxima(dens, offs + first, norb, nao, maxima, nthreads);
        for (int64_t i = 0; i < norb; i++)
            for (int64_t j = 0; j < norb; j++) {
                const double a = maxima[i * norb + j], b = maxima[j * norb + i];
                pair_bounds[i * norb + j] = (double)schwarz[i * norb + j] * (a > b ? a : b);
            }
        for (int64_t k = 0; k < naux_shell; k++) {
            float bound = 0.0f;
            for (int64_t c = offs[aux_first + k]; c < offs[aux_first + k + 1]; c++) {
                const float v = fabsf(coeff[c - aux_origin]);
                bound = v > bound ? v : bound;
            }
            aux_bounds[k] = bound;
        }
    }
    double max_aux = 0.0;
    for (int64_t k = 0; k < naux_shell; k++)
        if (aux_bounds[k] > max_aux) max_aux = aux_bounds[k];
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + (size_t)THREAD_ID() * (size_t)wid;
        double *blk = scr(1, 3 * max * max * max);
        float *loc = float_scr(2, max * max * max);
        double *work = scr(3, wsize);
/* A counting-down outer loop is not a canonical collapse form either, so the triangular pair is enumerated linearly in
 * the same order the nested form visits it: outer index descending, inner index ascending. */
#pragma omp for schedule(dynamic, 1)
        for (int64_t pair_idx = 0; pair_idx < norb * norb; pair_idx++) {
            const int64_t i = norb - 1 - pair_idx / norb, j = pair_idx % norb;
            const double pair = pair_bounds[i * norb + j];
            if (pair * max_aux < tol) continue;
            const int64_t i0 = offs[first + i], ni = offs[first + i + 1] - i0;
            const int64_t j0 = offs[first + j], nj = offs[first + j + 1] - j0;
            int shells[3] = {(int)(first + i), (int)(first + j), 0};
            for (int64_t k = 0; k < naux_shell; k++) {
                if (pair * aux_bounds[k] < tol) continue;
                const int64_t k0 = offs[aux_first + k] - aux_origin;
                const int64_t nk = offs[aux_first + k + 1] - offs[aux_first + k];
                shells[2] = (int)(aux_first + k);
                if (!INTEGRAL(fn, blk, shells, env, opt, work)) continue;
                /* Gather the weights in the integral block's layout (mu fastest) for one vector dot per axis. */
                const int64_t size = ni * nj * nk;
                for (int64_t c = 0; c < nk; c++)
                    for (int64_t b = 0; b < nj; b++) {
                        float *restrict to = loc + (c * nj + b) * ni;
                        if (wts) {
                            const float *restrict from = wts + ((k0 + c) * nao + j0 + b) * nao + i0;
                            memcpy(to, from, (size_t)ni * sizeof(float));
                        } else {
                            const float scl = coeff[k0 + c];
                            const float *restrict from = dens + (j0 + b) * nao + i0;
#pragma omp simd
                            for (int64_t a = 0; a < ni; a++) to[a] = scl * from[a];
                        }
                    }
                for (int axis = 0; axis < 3; axis++) {
                    const double *restrict vals = blk + axis * size;
                    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
                    for (int64_t t = 0; t < size; t++) tot += vals[t] * (double)loc[t];
                    mine[3 * i + axis] += tot;
                    mine[3 * (norb + k) + axis] -= 2.0 * tot;
                }
            }
        }
    }
    for (int64_t t = 0; t < wid; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < nthreads; thr++) tot += parts[(size_t)thr * (size_t)wid + t];
        if (t < 3 * norb)
            orb_rows[t] = (float)tot;
        else
            aux_rows[t - 3 * norb] = (float)tot;
    }
}

static int by_pair_bound(const void *a, const void *b) {
    const double x = ((const pair_t *)a)->q, y = ((const pair_t *)b)->q;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* Ket shell pairs sorted by descending Schwarz factor, so a screened loop can stop early. */
pair_t *sorted_pairs(const double *schwarz, int64_t nshell, int sym, int64_t *cnt) {
    pair_t *pairs = scr(0, (nshell * nshell * (int64_t)sizeof(pair_t) + 7) / 8);
    int64_t used = 0;
    for (int64_t k = 0; k < nshell; k++)
        for (int64_t l = 0; l < (sym ? k + 1 : nshell); l++)
            pairs[used++] = (pair_t){schwarz[k * nshell + l], (int32_t)k, (int32_t)l};
    qsort(pairs, (size_t)used, sizeof(pair_t), by_pair_bound);
    *cnt = used;
    return pairs;
}

/* Copy count matrices with the last two axes swapped. */
static const double *trans(const double *mats, int64_t cnt, int64_t n, int slot, int64_t nthreads) {
    double *out = scr(slot, cnt * n * n);
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) out[(m * n + i) * n + j] = mats[(m * n + j) * n + i];
    return out;
}

void prepare_weights(wts_t *w, const int64_t *offs, int64_t nthreads) {
    w->coul_first = trans(w->coul_first, w->ncoulomb, w->n, 2, nthreads);
    w->ex_first = trans(w->ex_first, w->nexchange, w->n, 3, nthreads);
    const int64_t s = w->nshell * w->nshell, nc = w->ncoulomb, ne = w->nexchange;
    w->bounds = scr(1, 2 * (nc + ne) * s);
    gdft_shell_maxima(w->coul_first, offs, nc, w->nshell, w->n, w->bounds, nthreads);
    gdft_shell_maxima(w->coul_second, offs, nc, w->nshell, w->n, w->bounds + nc * s, nthreads);
    gdft_shell_maxima(w->ex_first, offs, ne, w->nshell, w->n, w->bounds + 2 * nc * s, nthreads);
    gdft_shell_maxima(w->ex_second, offs, ne, w->nshell, w->n, w->bounds + (2 * nc + ne) * s, nthreads);
}

/* libcint workspace query and shell-block maxima. */

int64_t gdft_query_work(int64_t fn, int64_t ctrs, TABLES) {
    int64_t max = 0;
    for (int64_t s = 0; s < nbas; s++) {
        int shells[4] = {0, 0, 0, 0};
        for (int64_t c = 0; c < ctrs; c++) shells[c] = (int)s;
        const int64_t required = INTEGRAL(fn, NULL, shells, env, 0, NULL);
        if (required > max) max = required;
    }
    return max;
}

/* output[item][row_shell][column_shell] = max |densities| over the block. */
void gdft_shell_maxima(const double *dm, const int64_t *offs, int64_t cnt, int64_t nshell, int64_t n,
                       double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 4) collapse(2)
    for (int64_t item = 0; item < cnt; item++)
        for (int64_t i = 0; i < nshell; i++)
            for (int64_t j = 0; j < nshell; j++) {
                double peak = 0.0;
                for (int64_t a = offs[i]; a < offs[i + 1]; a++) {
                    const double *restrict row = dm + (item * n + a) * n;
#pragma omp simd reduction(max : peak)
                    for (int64_t b = offs[j]; b < offs[j + 1]; b++) {
                        const double v = fabs(row[b]);
                        peak = v > peak ? v : peak;
                    }
                }
                out[(item * nshell + i) * nshell + j] = peak;
            }
}

/* Evaluate one int2e_ip1_sph shell quartet (s0, s1 | s2, s3) contracted against the 8-fold symmetric
 * two-particle density matrix scaled by `fac`, accumulating into grad[a_s0] and subtracting from grad[skip_atom]. */
static inline __attribute__((always_inline)) void grad2e_sum(const int64_t ni, int64_t nj, int64_t nk, int64_t nl,
                                                             int64_t i0, int64_t j0, int64_t k0, int64_t l0,
                                                             const double *blk, double c_half, double x_oct,
                                                             double hyb_x, int64_t n, const double *dens, double *out) {
    const int64_t sz = ni * nj * nk * nl;
    const double *v0_base = blk, *v1_base = blk + sz, *v2_base = blk + 2 * sz;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    for (int64_t d = 0; d < nl; d++) {
        const int64_t ld = l0 + d;
        const double *restrict d_ld = dens + ld * n + i0;
        for (int64_t c = 0; c < nk; c++) {
            const int64_t kc = k0 + c;
            const double *restrict d_kc = dens + kc * n + i0;
            const double c_scl = c_half * dens[kc * n + ld];
            for (int64_t b = 0; b < nj; b++) {
                const int64_t jb = j0 + b;
                const double *restrict d_jb = dens + jb * n + i0;
                const int64_t base = ((d * nk + c) * nj + b) * ni;
                const double *restrict v0 = v0_base + base;
                const double *restrict v1 = v1_base + base;
                const double *restrict v2 = v2_base + base;
                if (hyb_x == 0.0) {
                    for (int64_t a = 0; a < ni; a++) {
                        const double wt = c_scl * d_jb[a];
                        t0 += v0[a] * wt;
                        t1 += v1[a] * wt;
                        t2 += v2[a] * wt;
                    }
                } else {
                    const double x1 = x_oct * dens[jb * n + ld];
                    const double x2 = x_oct * dens[jb * n + kc];
                    for (int64_t a = 0; a < ni; a++) {
                        const double wt = c_scl * d_jb[a] + x1 * d_kc[a] + x2 * d_ld[a];
                        t0 += v0[a] * wt;
                        t1 += v1[a] * wt;
                        t2 += v2[a] * wt;
                    }
                }
            }
        }
    }
    out[0] = t0, out[1] = t1, out[2] = t2;
}

static inline void grad2e_eval(int64_t fn, int64_t opt, int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                               double fac, double hyb_x, int64_t n, const int64_t *offs, const double *dens,
                               double *blk, double *work, TABLES, double *mine, int64_t atom, int64_t skip_atom) {
    int shells[4] = {(int)s0, (int)s1, (int)s2, (int)s3};
    if (!INTEGRAL(fn, blk, shells, env, opt, work)) return;
    const int64_t i0 = offs[s0], ni = offs[s0 + 1] - i0;
    const int64_t j0 = offs[s1], nj = offs[s1 + 1] - j0;
    const int64_t k0 = offs[s2], nk = offs[s2 + 1] - k0;
    const int64_t l0 = offs[s3], nl = offs[s3 + 1] - l0;
    const double c_half = 0.5 * fac;
    const double x_oct = -0.125 * fac * hyb_x;
    double sum[3];
#define GRAD2E(NI) grad2e_sum(NI, nj, nk, nl, i0, j0, k0, l0, blk, c_half, x_oct, hyb_x, n, dens, sum)
    /* literal leading lengths let the compiler unroll; see exchange_slice */
    switch (ni) {
    case 1: GRAD2E(1); break;
    case 3: GRAD2E(3); break;
    case 5: GRAD2E(5); break;
    case 7: GRAD2E(7); break;
    default: GRAD2E(ni); break;
    }
#undef GRAD2E
    const double t0 = sum[0], t1 = sum[1], t2 = sum[2];
    mine[3 * atom + 0] -= t0;
    mine[3 * atom + 1] -= t1;
    mine[3 * atom + 2] -= t2;
    mine[3 * skip_atom + 0] += t0;
    mine[3 * skip_atom + 1] += t1;
    mine[3 * skip_atom + 2] += t2;
}

/* Two-electron ERI nuclear gradient contribution using 8-fold shell quartet symmetry and translational invariance.
 * grad (natm, 3) is accumulated with -d/dR [1/2 D_ij D_kl (ij|kl) - 1/4 hyb_x D_ik D_jl (ij|kl)]. */
void gdft_2e_grad(int64_t fn, int64_t opt, int64_t wsize, const double *dens, double hyb_x, int64_t n,
                  const int64_t *offs, const int64_t *sh_atm, const double *schwarz, int64_t nshell, double tol,
                  TABLES, double *grad, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    const gdft_mark mark = gdft_arena_mark();
    double *dsh = gdft_take((size_t)(nshell * nshell) * sizeof(double));
    const double dmax = sym_maxima(dens, 1, n, offs, nshell, dsh);
    const double max_w = (4.0 + 2.0 * fabs(hyb_x)) * dmax * dmax;
    int64_t npairs = 0;
    braket_t *pairs = gdft_take((size_t)(nshell * (nshell + 1) / 2 + 1) * sizeof(braket_t));
    double max_q = 0.0;
    for (int64_t i = 0; i < nshell; i++)
        for (int64_t j = 0; j <= i; j++)
            if (schwarz[i * nshell + j] > max_q) max_q = schwarz[i * nshell + j];
    for (int64_t i = 0; i < nshell; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double q = schwarz[i * nshell + j];
            if (q * max_q < 1e-10 || q * max_q * max_w < tol) continue;
            pairs[npairs++] = (braket_t){q, (int32_t)i, (int32_t)j};
        }
    qsort(pairs, (size_t)npairs, sizeof(braket_t), by_braket_bound);
    double *parts = scr_zeroed(1, nthreads * natm * 3);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * natm * 3;
        double *blk = scr(2, 3 * max * max * max * max), *work = scr(3, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t first = npairs - 1; first >= 0; first--) {
            const int64_t i = pairs[first].i, j = pairs[first].j;
            const double bij = pairs[first].q;
            const double dij = dsh[i * nshell + j];
            const int64_t a0 = sh_atm[i], a1 = sh_atm[j];
            const double m_bra = (i == j) ? 1.0 : 2.0;
            for (int64_t second = 0; second <= first; second++) {
                const double q = bij * pairs[second].q;
                if (q < 1e-10 || q * max_w < tol) break;
                const int64_t k = pairs[second].i, l = pairs[second].j;
                const int64_t a2 = sh_atm[k], a3 = sh_atm[l];
                /* 1-center quartet: gradient is identically zero by translational invariance. */
                if (a0 == a1 && a0 == a2 && a0 == a3) continue;
                const double m_ket = (k == l) ? 1.0 : 2.0;
                const double m_bk = (first == second) ? 1.0 : 2.0;
                const double mult = m_bra * m_ket * m_bk;
                double wbound = 0.5 * mult * dij * dsh[k * nshell + l];
                if (hyb_x != 0.0) {
                    wbound += 0.125 * mult * fabs(hyb_x) *
                              (dsh[i * nshell + k] * dsh[j * nshell + l] +
                               dsh[i * nshell + l] * dsh[j * nshell + k]);
                }
                if (q * wbound < tol) continue;
                /* Choose skip_atom as the most frequent atom in {a0, a1, a2, a3} to minimize int2e_ip1 calls. */
                const int64_t atms[4] = {a0, a1, a2, a3};
                int64_t skip_atom = a3;
                int best_cnt = 0;
                for (int s = 0; s < 4; s++) {
                    int cnt = 0;
                    for (int t = 0; t < 4; t++) cnt += (atms[t] == atms[s]);
                    if (cnt > best_cnt) { best_cnt = cnt; skip_atom = atms[s]; }
                }
                /* Special case: bra == ket (i == k && j == l, i != j) -> a0 == a2, a1 == a3, skip_atom == a0.
                 * Slots 1 and 3 are identical (j, i | i, j), so evaluate once with 2 * mult. */
                if (first == second) {
                    if (a1 != skip_atom)
                        grad2e_eval(fn, opt, j, i, k, l, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a1, skip_atom);
                    continue;
                }
                /* Bra slots (0 and 1): if i == j, slot 0 == slot 1 -> one call with 2 * mult. */
                if (i == j) {
                    if (a0 != skip_atom)
                        grad2e_eval(fn, opt, i, j, k, l, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a0, skip_atom);
                } else {
                    if (a0 != skip_atom)
                        grad2e_eval(fn, opt, i, j, k, l, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a0, skip_atom);
                    if (a1 != skip_atom)
                        grad2e_eval(fn, opt, j, i, k, l, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a1, skip_atom);
                }
                /* Ket slots (2 and 3): if k == l, slot 2 == slot 3 -> one call with 2 * mult. */
                if (k == l) {
                    if (a2 != skip_atom)
                        grad2e_eval(fn, opt, k, l, i, j, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a2, skip_atom);
                } else {
                    if (a2 != skip_atom)
                        grad2e_eval(fn, opt, k, l, i, j, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a2, skip_atom);
                    if (a3 != skip_atom)
                        grad2e_eval(fn, opt, l, k, i, j, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a3, skip_atom);
                }
            }
    }
    }
    for (int64_t thr = 0; thr < nthreads; thr++)
        for (int64_t t = 0; t < natm * 3; t++)
            grad[t] += parts[thr * natm * 3 + t];
    gdft_arena_free(mark);
}
