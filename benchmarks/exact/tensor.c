#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "exact.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_blas.h"
#include "../../src/integrals/shells.h"

/* Bilinear density weights shared by the four-center derivative contractions, and ket pairs sorted for early exit.
 *
 * Weight of the quartet (i j|k l):
 *   sum_c a_c (1 + mirror) P_c[i j] Q_c[k l] + sum_e b_e (R_e[i k] S_e[j l] + mirror R_e[i l] S_e[j k]).
 * P and R are held transposed (first function index fastest) so that i runs over contiguous memory. */

typedef struct {
    double q;
    int32_t k, l;
} pair_t;

typedef struct {
    const double *j1, *j2, *jwt;
    const double *k1, *k2, *kwt;
    int64_t ncj, nck, n, nshell;
    double *bounds; /* shell maxima: coulomb first, second, exchange first, second */
} wts_t;

pair_t *sorted_pairs(const double *schwarz, int64_t nshell, int symmetric, int64_t *count);
/* Transposes the first factors (the caller passes them untransposed) and computes the shell maxima. */
void prep_wts(wts_t *w, const int64_t *offsets, int64_t nthreads);

static inline double wt_bound(const wts_t *w, int64_t i, int64_t j, int64_t k, int64_t l, double mirror) {
    const int64_t ns = w->nshell, s = ns * ns, nc = w->ncj, ne = w->nck;
    double bound = 0.0;
    for (int64_t c = 0; c < nc; c++) /* first factors are stored transposed */
        bound += fabs(w->jwt[c]) * (1.0 + mirror) * w->bounds[c * s + j * ns + i] *
                 w->bounds[(nc + c) * s + k * ns + l];
    const double *h0 = w->bounds + 2 * nc * s, *h1 = h0 + ne * s;
    for (int64_t e = 0; e < ne; e++)
        bound += fabs(w->kwt[e]) * (h0[e * s + k * ns + i] * h1[e * s + j * ns + l] +
                                                 mirror * h0[e * s + l * ns + i] * h1[e * s + j * ns + k]);
    return bound;
}

static inline void wt_vec(const wts_t *w, double *restrict out, int64_t i0, int64_t ni, int64_t j, int64_t k,
                                 int64_t l, double mirror) {
    const int64_t n = w->n;
#pragma omp simd
    for (int64_t a = 0; a < ni; a++) out[a] = 0.0;
    for (int64_t c = 0; c < w->ncj; c++) {
        const double scl = w->jwt[c] * (1.0 + mirror) * w->j2[(c * n + k) * n + l];
        const double *restrict p = w->j1 + (c * n + j) * n + i0;
#pragma omp simd
        for (int64_t a = 0; a < ni; a++) out[a] += scl * p[a];
    }
    for (int64_t e = 0; e < w->nck; e++) {
        const double direct = w->kwt[e] * w->k2[(e * n + j) * n + l];
        const double swapped = mirror * w->kwt[e] * w->k2[(e * n + j) * n + k];
        const double *restrict rk = w->k1 + (e * n + k) * n + i0;
        const double *restrict rl = w->k1 + (e * n + l) * n + i0;
#pragma omp simd
        for (int64_t a = 0; a < ni; a++) out[a] += direct * rk[a] + swapped * rl[a];
    }
}

static int cmp_pair(const void *a, const void *b) {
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
    qsort(pairs, (size_t)used, sizeof(pair_t), cmp_pair);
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

void prep_wts(wts_t *w, const int64_t *offs, int64_t nthreads) {
    w->j1 = trans(w->j1, w->ncj, w->n, 2, nthreads);
    w->k1 = trans(w->k1, w->nck, w->n, 3, nthreads);
    const int64_t s = w->nshell * w->nshell, nc = w->ncj, ne = w->nck;
    w->bounds = scr(1, 2 * (nc + ne) * s);
    gdft_shell_maxima(w->j1, offs, nc, w->nshell, w->n, w->bounds, nthreads);
    gdft_shell_maxima(w->j2, offs, nc, w->nshell, w->n, w->bounds + nc * s, nthreads);
    gdft_shell_maxima(w->k1, offs, ne, w->nshell, w->n, w->bounds + 2 * nc * s, nthreads);
    gdft_shell_maxima(w->k2, offs, ne, w->nshell, w->n, w->bounds + (2 * nc + ne) * s, nthreads);
}

/* libcint workspace query and shell-block maxima. */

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
    int64_t *at0 = gdft_take((size_t)(atoms + 1) * sizeof(int64_t)); /* shells are ordered by atom */
    for (int64_t atom = 0, shell = 0; atom <= atoms; atom++) {
        while (shell < nshell && bas[8 * shell] < atom) shell++;
        at0[atom] = shell;
    }
    for (int64_t atom = 0; atom < atoms; atom++) {
        memset(parts, 0, (size_t)(nthreads * wid) * sizeof(double));
#pragma omp parallel num_threads(nthreads)
        {
            double *mine = parts + THREAD_ID() * wid;
            double *blk = scr(1, 3 * max * max * max * max), *work = scr(2, wsize);
#pragma omp for schedule(dynamic, 1) collapse(2)
            for (int64_t i = at0[atom]; i < at0[atom + 1]; i++)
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

/* output (orbital shells, 3): int2e_ip1 contracted with bilinear density pairs, accumulated on the bra shell. */
void gdft_rep_grad(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs,
                             const double *cj1, const double *cj2, const double *cjwt,
                             int64_t ncj, const double *ck1, const double *ck2,
                             const double *ckwt, int64_t nck, const double *schwarz, int64_t nshell,
                             double tol, int64_t n, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas);
    gdft_mark mark = gdft_arena_mark();
    wts_t w = {cj1, cj2, cjwt, ck1, ck2, ckwt,
                 ncj, nck, n, nshell, NULL};
    prep_wts(&w, offs, nthreads);
    const int64_t s = nshell * nshell;
    double *c1 = gdft_take(ncj * n * n * sizeof(double));
    double *e1 = gdft_take(nck * n * n * sizeof(double));
    double *wb = gdft_take(2 * (ncj + nck) * s * sizeof(double));
    if (ncj * n * n) memcpy(c1, w.j1, (size_t)(ncj * n * n) * sizeof(double));
    if (nck * n * n) memcpy(e1, w.k1, (size_t)(nck * n * n) * sizeof(double));
    if (2 * (ncj + nck) * s) memcpy(wb, w.bounds, (size_t)(2 * (ncj + nck) * s) * sizeof(double));
    w.j1 = c1; w.k1 = e1; w.bounds = wb;
    int64_t npairs;
    pair_t *pscr = sorted_pairs(schwarz, nshell, 1, &npairs);
    pair_t *pairs = gdft_take(npairs * sizeof(pair_t));
    if (npairs) memcpy(pairs, pscr, (size_t)npairs * sizeof(pair_t));
    double *parts = dscr_zero(0, nthreads * nshell * 3);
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
                            const int64_t *sh_atm, int64_t pos2, int64_t ket_sym,
                            const double *cj1, const double *cj2, const double *cjwt,
                            int64_t ncj, const double *ck1, const double *ck2,
                            const double *ckwt, int64_t nck, const double *schwarz, int64_t nshell,
                            double tol, int64_t n, int64_t atoms, double fwt, TABLES, int64_t nthreads) {
    const int64_t max = max_shell(offs, nbas), wid = atoms * atoms * 9;
    gdft_mark mark = gdft_arena_mark();
    wts_t w = {cj1, cj2, cjwt, ck1, ck2, ckwt,
                 ncj, nck, n, nshell, NULL};
    prep_wts(&w, offs, nthreads);
    const int64_t s = nshell * nshell;
    double *c1 = gdft_take(ncj * n * n * sizeof(double));
    double *e1 = gdft_take(nck * n * n * sizeof(double));
    double *wb = gdft_take(2 * (ncj + nck) * s * sizeof(double));
    if (ncj * n * n) memcpy(c1, w.j1, (size_t)(ncj * n * n) * sizeof(double));
    if (nck * n * n) memcpy(e1, w.k1, (size_t)(nck * n * n) * sizeof(double));
    if (2 * (ncj + nck) * s) memcpy(wb, w.bounds, (size_t)(2 * (ncj + nck) * s) * sizeof(double));
    w.j1 = c1; w.k1 = e1; w.bounds = wb;
    int64_t npairs;
    pair_t *pscr = sorted_pairs(schwarz, nshell, (int)ket_sym, &npairs);
    pair_t *pairs = gdft_take(npairs * sizeof(pair_t));
    if (npairs) memcpy(pairs, pscr, (size_t)npairs * sizeof(pair_t));
    double *parts = dscr_zero(0, nthreads * wid);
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
                    const int64_t tgt = sh_atm[pos2 == 1 ? j : pos2 == 2 ? k : i];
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
    for (int64_t t = 0; t < wid; t++) out[t] += fwt * sum[t];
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
