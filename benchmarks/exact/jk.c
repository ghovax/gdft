#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "exact.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_blas.h"
#include "../../src/integrals/shells.h"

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

static int cmp_braket(const void *a, const void *b) {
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
} dset_t;

typedef struct {
    int64_t i0, j0, k0, l0, ni, nj, nk, nl;
    double dbra, dket, other; /* other: bra and ket pairs differ */
    double bra_fac, ket_fac, k_wt;
} quartet_t;

/* J and K are accumulated in fixed point with this scale: integer sums are associative, so the result does not depend
 * on which thread took which quartet. A quartet contributes in double and is converted once; the 128-bit sums cannot
 * overflow and resolve 6e-14. */
#define FIX_SCALE 17592186044416.0 /* 2^44 */
__extension__ typedef __int128 fix_t;

static inline void fix_add(fix_t *restrict to, double val) { *to += (fix_t)llrint(val * FIX_SCALE); }

/* add a (rows, cols) tile into the (n, n) accumulator at (row0, col0) */
static inline void scatter(fix_t *restrict acc, int64_t n, int64_t row0, int64_t col0, const double *restrict tile,
                                int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++) {
        fix_t *restrict row = acc + (row0 + r) * n + col0;
        for (int64_t c = 0; c < cols; c++) fix_add(row + c, tile[r * cols + c]);
    }
}

static inline void gather(const double *restrict mat, int64_t n, int64_t row0, int64_t col0, double *restrict tile,
                               int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++) {
        const double *restrict row = mat + (row0 + r) * n + col0;
        for (int64_t c = 0; c < cols; c++) tile[r * cols + c] = row[c];
    }
}

/* One quartet against one Coulomb density dj and/or one exchange density dk (transpose dkt): the density blocks are
 * gathered into contiguous tiles, the integral block is folded into zeroed result tiles that alias nothing, and the
 * results are scattered once. Exchange accumulators hold K^T: row c, column r receives K_rc. */
static inline __attribute__((always_inline)) void fold(const int has_j, const int has_k,
                                                               const double *restrict blk, int64_t n,
                                                               const double *dj, fix_t *restrict coul,
                                                               const double *dk, const double *dkt,
                                                               fix_t *restrict ex, const quartet_t *t) {
    const int64_t ni = t->ni, nj = t->nj, nk = t->nk, nl = t->nl, nij = ni * nj;
    const int64_t jsz = has_j ? 2 * nij + nk * nl : 0;
    const int64_t ksz = has_k ? 2 * (nj * nl + nj * nk + nl * ni + nk * ni) : 0;
    double tiles[jsz + ksz + 1];
    double *restrict d_ij = tiles, *restrict j_ij = d_ij + (has_j ? nij : 0);
    double *restrict j_kl = j_ij + (has_j ? nij : 0);
    double *restrict d_jl = tiles + jsz, *restrict d_jk = d_jl + nj * nl;
    double *restrict d_li = d_jk + nj * nk, *restrict d_ki = d_li + nl * ni;
    double *restrict k_ki = d_ki + nk * ni, *restrict k_li = k_ki + nk * ni;
    double *restrict k_kj = k_li + nl * ni, *restrict k_lj = k_kj + nk * nj;
    if (has_j) {
        gather(dj, n, t->j0, t->i0, d_ij, nj, ni);
        for (int64_t p = 0; p < nij; p++) j_ij[p] = 0.0;
    }
    if (has_k) {
        gather(dk, n, t->j0, t->l0, d_jl, nj, nl);
        gather(dk, n, t->j0, t->k0, d_jk, nj, nk);
        gather(dkt, n, t->l0, t->i0, d_li, nl, ni);
        gather(dkt, n, t->k0, t->i0, d_ki, nk, ni);
        memset(k_ki, 0, (size_t)(nk * ni + nl * ni + nk * nj + nl * nj) * sizeof(double));
    }
    for (int64_t d = 0; d < nl; d++)
        for (int64_t c = 0; c < nk; c++) {
            const double *restrict v = blk + (d * nk + c) * nij;
            if (has_j) {
                const double scl = t->bra_fac * dj[(t->k0 + c) * n + t->l0 + d];
                double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                for (int64_t p = 0; p < nij; p++) {
                    j_ij[p] += scl * v[p];
                    sum += v[p] * d_ij[p];
                }
                j_kl[d * nk + c] = t->other * t->ket_fac * sum;
            }
            if (!has_k) continue;
            const double *restrict from_l = d_li + d * ni, *restrict from_k = d_ki + c * ni;
            double *restrict row_k = k_ki + c * ni, *restrict row_l = k_li + d * ni;
            for (int64_t b = 0; b < nj; b++) {
                const double *restrict vb = v + b * ni;
                const double to_k = t->k_wt * d_jl[b * nl + d], to_l = t->k_wt * d_jk[b * nk + c];
                double sum_k = 0.0, sum_l = 0.0;
#pragma omp simd reduction(+ : sum_k, sum_l)
                for (int64_t a = 0; a < ni; a++) {
                    row_k[a] += to_k * vb[a];
                    row_l[a] += to_l * vb[a];
                    sum_k += vb[a] * from_l[a];
                    sum_l += vb[a] * from_k[a];
                }
                k_kj[c * nj + b] += t->k_wt * sum_k;
                k_lj[d * nj + b] += t->k_wt * sum_l;
            }
        }
    if (has_j) {
        scatter(coul, n, t->j0, t->i0, j_ij, nj, ni);
        scatter(coul, n, t->l0, t->k0, j_kl, nl, nk);
    }
    if (!has_k) return;
    scatter(ex, n, t->k0, t->i0, k_ki, nk, ni);
    if (t->dbra != 0) scatter(ex, n, t->k0, t->j0, k_kj, nk, nj);
    /* k != l inside one shell pair must not count both halves */
    if (t->dket != 0) {
        scatter(ex, n, t->l0, t->i0, k_li, nl, ni);
        if (t->dbra != 0) scatter(ex, n, t->l0, t->j0, k_lj, nl, nj);
    }
}

static void fold_jk(const double *blk, int64_t n, const double *dj, fix_t *coul, const double *dk,
                      const double *dkt, fix_t *ex, const quartet_t *t) {
    fold(1, 1, blk, n, dj, coul, dk, dkt, ex, t);
}

static void fold_j(const double *blk, int64_t n, const double *dj, fix_t *coul, const quartet_t *t) {
    fold(1, 0, blk, n, dj, coul, NULL, NULL, NULL, t);
}

static void fold_k(const double *blk, int64_t n, const double *dk, const double *dkt, fix_t *ex,
                    const quartet_t *t) {
    fold(0, 1, blk, n, NULL, NULL, dk, dkt, ex, t);
}

static void dispatch(const double *blk, const dset_t *data, const quartet_t *t, fix_t *acc) {
    const int64_t n = data->n, nn = n * n;
    fix_t *const coul = acc, *const ex = acc + data->nj * nn, *const mir = ex + data->nk * nn;
    /* Scalar fast path for (s s | s s) quartets. */
    if (t->ni == 1 && t->nj == 1 && t->nk == 1 && t->nl == 1 && data->nj == 1 && data->nk <= 1 && !data->general) {
        const double v = blk[0];
        const int64_t i = t->i0, j = t->j0, k = t->k0, l = t->l0;
        const double *dj = data->dj;
        fix_add(coul + j * n + i, t->bra_fac * dj[k * n + l] * v);
        fix_add(coul + l * n + k, t->other * t->ket_fac * dj[j * n + i] * v);
        if (data->nk == 1) {
            const double *dk = data->dk;
            const double wv = t->k_wt * v;
            fix_add(ex + k * n + i, wv * dk[j * n + l]);
            fix_add(ex + k * n + j, t->dbra * wv * dk[l * n + i]);
            if (k != l) {
                fix_add(ex + l * n + i, wv * dk[j * n + k]);
                fix_add(ex + l * n + j, t->dbra * wv * dk[k * n + i]);
            }
        }
        return;
    }
    const int64_t nset = data->nj > data->nk ? data->nj : data->nk;
    for (int64_t m = 0; m < nset; m++) {
        if (m < data->nj && m < data->nk)
            fold_jk(blk, n, data->dj + m * nn, coul + m * nn, data->dk + m * nn, data->dkt + m * nn, ex + m * nn, t);
        else if (m < data->nj)
            fold_j(blk, n, data->dj + m * nn, coul + m * nn, t);
        else
            fold_k(blk, n, data->dk + m * nn, data->dkt + m * nn, ex + m * nn, t);
    }
    if (data->general && t->other != 0.0)
        for (int64_t m = 0; m < data->nk; m++)
            fold_k(blk, n, data->dkt + m * nn, data->dk + m * nn, mir + m * nn, t);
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
    const dset_t data = {n, nj, nk, dj, dk, dkt, (int)general};
    const dset_t data_j = {n, nj, 0, dj, NULL, NULL, 0};
    const dset_t data_k = {n, 0, nk, NULL, dk, dkt, (int)general};
    const int64_t mats = nj + nk * (general ? 2 : 1), wid = mats * n * n;
    double *bj = scr(0, nshell * nshell), *bk = scr(1, nshell * nshell);
    const double jmax = nj ? sym_maxima(dj, nj, n, offs, nshell, bj) : 0.0;
    double kmax = 0.0;
    if (nk) {
        if (nk == nj && dk == dj) {
            memcpy(bk, bj, (size_t)(nshell * nshell) * sizeof(double));
            kmax = jmax;
        } else {
            kmax = sym_maxima(dk, nk, n, offs, nshell, bk);
        }
    }
    const double glob = jmax > kmax ? jmax : kmax;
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
    qsort(pairs, (size_t)npairs, sizeof(braket_t), cmp_braket);
    fix_t *parts = scr(3, 2 * nthreads * wid); /* two doubles of scratch per 128-bit sum */
    int nt = 1;
#pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
#pragma omp single
        nt = omp_get_num_threads();
#endif
        fix_t *mine = parts + THREAD_ID() * wid;
        memset(mine, 0, (size_t)wid * sizeof(fix_t));
        double *blk = scr(4, max * max * max * max), *work = scr(5, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t h0 = npairs - 1; h0 >= 0; h0--) {
            for (int64_t h1 = 0; h1 <= h0; h1++) {
                const double quartet = pairs[h0].q * pairs[h1].q;
                if (quartet < tol || quartet * glob < tol) break;
                int64_t i = pairs[h0].i, j = pairs[h0].j, k = pairs[h1].i, l = pairs[h1].j;
                double j_peak = 0.0, k_peak = 0.0;
                if (nj) {
                    const double a = bj[i * nshell + j], b = bj[k * nshell + l];
                    j_peak = a > b ? a : b;
                }
                if (nk) {
                    const double a = bk[i * nshell + k], b = bk[i * nshell + l];
                    const double c = bk[j * nshell + k], d = bk[j * nshell + l];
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
                t.dbra = i != j, t.dket = k != l, t.other = h0 != h1;
                t.bra_fac = (i == j ? 0.5 : 1.0) * (k == l ? 1.0 : 2.0);
                t.ket_fac = (k == l ? 0.5 : 1.0) * (i == j ? 1.0 : 2.0);
                t.k_wt = !general && h0 == h1 ? 0.5 : 1.0;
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
        fix_t tot = 0;
        for (int64_t thr = 0; thr < nt; thr++) tot += parts[thr * wid + t];
        half[t] = (double)tot * (1.0 / FIX_SCALE);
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

/* output_c = half_c^T + half_{count + c} for non-symmetric exchange densities. */
void gdft_trans_comb(const double *half, int64_t cnt, int64_t n, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t c = 0; c < cnt; c++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                out[(c * n + i) * n + j] = half[(c * n + j) * n + i] + half[((cnt + c) * n + i) * n + j];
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
                               double *blk, double *work, TABLES, double *mine, int64_t atom, int64_t skip) {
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
    mine[3 * skip + 0] += t0;
    mine[3 * skip + 1] += t1;
    mine[3 * skip + 2] += t2;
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
    qsort(pairs, (size_t)npairs, sizeof(braket_t), cmp_braket);
    double *parts = dscr_zero(1, nthreads * natm * 3);
#pragma omp parallel num_threads(nthreads)
    {
        double *mine = parts + THREAD_ID() * natm * 3;
        double *blk = scr(2, 3 * max * max * max * max), *work = scr(3, wsize);
#pragma omp for schedule(dynamic, 1)
        for (int64_t h0 = npairs - 1; h0 >= 0; h0--) {
            const int64_t i = pairs[h0].i, j = pairs[h0].j;
            const double bij = pairs[h0].q;
            const double dij = dsh[i * nshell + j];
            const int64_t a0 = sh_atm[i], a1 = sh_atm[j];
            const double m_bra = (i == j) ? 1.0 : 2.0;
            for (int64_t h1 = 0; h1 <= h0; h1++) {
                const double q = bij * pairs[h1].q;
                if (q < 1e-10 || q * max_w < tol) break;
                const int64_t k = pairs[h1].i, l = pairs[h1].j;
                const int64_t a2 = sh_atm[k], a3 = sh_atm[l];
                /* 1-center quartet: gradient is identically zero by translational invariance. */
                if (a0 == a1 && a0 == a2 && a0 == a3) continue;
                const double m_ket = (k == l) ? 1.0 : 2.0;
                const double m_bk = (h0 == h1) ? 1.0 : 2.0;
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
                int64_t skip = a3;
                int best_cnt = 0;
                for (int s = 0; s < 4; s++) {
                    int cnt = 0;
                    for (int t = 0; t < 4; t++) cnt += (atms[t] == atms[s]);
                    if (cnt > best_cnt) { best_cnt = cnt; skip = atms[s]; }
                }
                /* Special case: bra == ket (i == k && j == l, i != j) -> a0 == a2, a1 == a3, skip_atom == a0.
                 * Slots 1 and 3 are identical (j, i | i, j), so evaluate once with 2 * mult. */
                if (h0 == h1) {
                    if (a1 != skip)
                        grad2e_eval(fn, opt, j, i, k, l, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a1, skip);
                    continue;
                }
                /* Bra slots (0 and 1): if i == j, slot 0 == slot 1 -> one call with 2 * mult. */
                if (i == j) {
                    if (a0 != skip)
                        grad2e_eval(fn, opt, i, j, k, l, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a0, skip);
                } else {
                    if (a0 != skip)
                        grad2e_eval(fn, opt, i, j, k, l, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a0, skip);
                    if (a1 != skip)
                        grad2e_eval(fn, opt, j, i, k, l, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a1, skip);
                }
                /* Ket slots (2 and 3): if k == l, slot 2 == slot 3 -> one call with 2 * mult. */
                if (k == l) {
                    if (a2 != skip)
                        grad2e_eval(fn, opt, k, l, i, j, 2.0 * mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a2, skip);
                } else {
                    if (a2 != skip)
                        grad2e_eval(fn, opt, k, l, i, j, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a2, skip);
                    if (a3 != skip)
                        grad2e_eval(fn, opt, l, k, i, j, mult, hyb_x, n, offs, dens, blk, work,
                                    atm, natm, bas, nbas, env, mine, a3, skip);
                }
            }
    }
    }
    for (int64_t thr = 0; thr < nthreads; thr++)
        for (int64_t t = 0; t < natm * 3; t++)
            grad[t] += parts[thr * natm * 3 + t];
    gdft_arena_free(mark);
}
