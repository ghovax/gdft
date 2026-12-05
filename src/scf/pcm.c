#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"

/* Shared geometry of the polarizable-continuum kernels. Points and centers are row-major (n, 3); atomic units.
 * Everything the kernels exchange and accumulate is single precision. */
#ifndef GDFT_PCM_H
#define GDFT_PCM_H
#ifdef _OPENMP
#endif

/* beyond this scaled distance erf(x) is 1 and the Gaussian tail is below the last bit of every float sum it enters */
#define SATURATED 6.5
#define ERF_DENS 64 /* table points per unit argument */
#define ERF_PTS 418

/* erf and exp(-x^2) at the table points, filled when the library loads (rows.c) */
static const double gdft_erf_table[ERF_PTS];
static const double gdft_gto_tbl[ERF_PTS];

/* erf(x) and exp(-x^2) for x >= 0 by a sixth-order Taylor series about the nearest table point (errors below 1e-7
 * relative, the float resolution); inlines into vector loops, unlike libm. */
static inline __attribute__((always_inline)) void error_fn(double x, double *val, double *gto) {
    const double clip = x < SATURATED ? x : SATURATED;
    const int idx = (int)(clip * ERF_DENS + 0.5);
    const double ctr = (double)idx / ERF_DENS, d = clip - ctr;
    double prev = gdft_gto_tbl[idx];
    double term = -2.0 * ctr * d * prev;
    double deriv = prev + term, intg = prev + 0.5 * term;
#define NEXT(n)                                                                      \
    {                                                                                \
        const double next = -2.0 * d * (1.0 / ((n) + 1)) * (ctr * term + d * prev); \
        deriv += next;                                                               \
        intg += next * (1.0 / ((n) + 2));                                           \
        prev = term;                                                                 \
        term = next;                                                                 \
    }
    NEXT(1)
    NEXT(2)
    NEXT(3)
    NEXT(4)
    NEXT(5)
#undef NEXT
    *val = x < SATURATED ? gdft_erf_table[idx] + 1.12837916709551257390 * d * intg : 1.0;
    *gto = x < SATURATED ? deriv : 0.0;
}

/* Pair units a thread needs before a team pays for itself; below that the loop runs on one thread. */
#define FORK_GRAIN 4096

/* Thread count a loop with `work` independent pair units should use: the resolved count only when the work is worth
 * splitting. The kernels are quadratic, so the unit is a pair, not a row. */
static inline int fork_thrs(int64_t work, int nthreads) {
    return work > (int64_t)nthreads * FORK_GRAIN ? nthreads : 1;
}

static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

static inline double square_dist(const double *a, const double *b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

/* Shape g(r) = erf(xi r) - 2 xi r e^(-(xi r)^2)/sqrt(pi) of the smeared Gaussian charge pair and its radial slope. */
static inline __attribute__((always_inline)) void smooth_shape(double xi, double r, double *shape, double *slp) {
    const double root_pi_inv = 0.56418958354775628695;
    const double scl = xi * r;
    double val, gto;
    error_fn(scl, &val, &gto);
    gto *= root_pi_inv;
    *shape = val - 2.0 * scl * gto;
    *slp = 4.0 * xi * scl * scl * gto;
}

/* The surface points in structure-of-arrays form, taken from the per-thread arena; the caller releases the mark. */
typedef struct {
    int64_t cnt;
    const double *x, *y, *z, *expn, *square;
} cloud_t;

static inline cloud_t cloud_take(const double *pts, const double *alpha, int64_t count) {
    double *stor = gdft_take((size_t)(5 * count) * sizeof(double));
    double *const xyz[3] = { stor, stor + count, stor + 2 * count };
    double *const expn = stor + 3 * count, *const square = stor + 4 * count;
    for (int64_t i = 0; i < count; i++) {
        const double *pt = pts + 3 * i;
        for (int axis = 0; axis < 3; axis++)
            xyz[axis][i] = pt[axis];
        expn[i] = alpha[i];
        square[i] = alpha[i] * alpha[i];
    }
    return (cloud_t) { count, xyz[0], xyz[1], xyz[2], expn, square };
}

/* Separations, distances, inverses, exponents, and shapes of one point against all points, taken from the arena. */
typedef struct {
    double *dx, *dy, *dz, *r, *inv, *xi, *shape, *slp;
} row_t;

static inline row_t row_take(int64_t count) {
    double *stor = gdft_take((size_t)(8 * count) * sizeof(double));
    row_t row = { stor, stor + count, stor + 2 * count, stor + 3 * count,
        stor + 4 * count, stor + 5 * count, stor + 6 * count, stor + 7 * count };
    return row;
}

/* Fill the separation point[i] - point[j], the distance, the pair exponent, and the smeared-Gaussian shape and slope of
 * every column; the diagonal is left with zero inverse and shape, so it contributes nothing. */
static inline void fill_row(const cloud_t *c, int64_t i, row_t *row) {
    const int64_t n = c->cnt;
    const double x = c->x[i], y = c->y[i], z = c->z[i], alpha = c->expn[i], square = c->square[i];
#pragma omp simd
    for (int64_t j = 0; j < n; j++) {
        const double dx = x - c->x[j], dy = y - c->y[j], dz = z - c->z[j];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        row->dx[j] = dx, row->dy[j] = dy, row->dz[j] = dz, row->r[j] = r;
        row->inv[j] = 1.0 / r;
        const double xi = alpha * c->expn[j] / sqrt(square + c->square[j]);
        row->xi[j] = xi;
        smooth_shape(xi, r, &row->shape[j], &row->slp[j]);
    }
    row->inv[i] = 0.0;
    row->xi[i] = row->shape[i] = row->slp[i] = 0.0;
}

/* Add per-thread (natom, natom, 3, 3) accumulators into the output. */
static inline void add_parts(const double *partial, int64_t size, int nthreads, double *out) {
    for (int t = 0; t < nthreads; t++)
        for (int64_t i = 0; i < size; i++)
            out[i] += partial[(int64_t)t * size + i];
}

#define BLK(h0, h1) ((((h0) * natom + (h1)) * 9))

#endif

/* Point derivatives of a^T S b and a^T D b. */

void gdft_coul_frc(const double *pts, const double *expn, const double *h0, const double *h1,
    int64_t n, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const double a = h0[i], b = h1[i];
            double tot[3] = { 0.0, 0.0, 0.0 };
#pragma omp simd reduction(+ : tot[ : 3])
            for (int64_t j = 0; j < n; j++) {
                const double rinv = row.inv[j], cube = rinv * rinv * rinv;
                const double scl = -(a * h1[j] + h0[j] * b) * row.shape[j] * cube;
                const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                for (int axis = 0; axis < 3; axis++)
                    tot[axis] += scl * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++)
                out[3 * i + axis] = tot[axis];
        }
    }
    gdft_arena_free(mark);
}

void gdft_dl_frc(const double *pts, const double *nrms, const double *expn, const double *h0,
    const double *h1, int64_t n, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const double *const own = nrms + 3 * i;
            const double a = h0[i], b = h1[i];
            double tot[3] = { 0.0, 0.0, 0.0 };
#pragma omp simd reduction(+ : tot[ : 3])
            for (int64_t j = 0; j < n; j++) {
                const double rinv = row.inv[j], cube = rinv * rinv * rinv;
                const double phi = row.shape[j] * cube;
                const double radial = (row.slp[j] - 3.0 * row.shape[j] * rinv) * cube;
                const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                const double *const dir = nrms + 3 * j;
                double outgoing = 0.0, incoming = 0.0;
                for (int axis = 0; axis < 3; axis++) {
                    outgoing += sep[axis] * dir[axis];
                    incoming -= sep[axis] * own[axis];
                }
                const double forward = a * h1[j], backward = h0[j] * b;
                const double along = (forward * outgoing + backward * incoming) * radial * rinv;
                for (int axis = 0; axis < 3; axis++)
                    tot[axis] += (forward * dir[axis] - backward * own[axis]) * phi + along * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++)
                out[3 * i + axis] = tot[axis];
        }
    }
    gdft_arena_free(mark);
}

/* Second nuclear derivatives of a^T S b and a^T D b. */

/* Off-diagonal a^T (d2S) b into output[A][B][a][b]. */
void gdft_coul_hess(const double *pts, const double *expn, const int64_t *owners, const double *h0,
    const double *h1, int64_t n, int64_t natom, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    double *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(double));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        double *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom)
                    continue;
                const double rinv = row.inv[j], cube = rinv * rinv * rinv;
                const double iso = -row.shape[j] * cube;
                const double aniso = (3.0 * row.shape[j] - row.r[j] * row.slp[j]) * cube * rinv * rinv;
                const double wt = h0[i] * h1[j] + h0[j] * h1[i];
                const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double term = wt * ((a == b ? iso : 0.0) + aniso * sep[a] * sep[b]);
                        own[BLK(atom, atom) + 3 * a + b] += term;
                        own[BLK(atom, other) + 3 * a + b] -= term;
                    }
            }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* a^T (d2D) b into output[A][B][a][b]. */
void gdft_dl_hess(const double *pts, const double *nrms, const double *expn, const int64_t *owners,
    const double *h0, const double *h1, int64_t n, int64_t natom, int nthreads,
    double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    double *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(double));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        double *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom)
                    continue;
                const double rinv = row.inv[j], r = row.r[j], xi = row.xi[j];
                const double fifth = rinv * rinv * rinv * rinv * rinv;
                const double psi = (r * row.slp[j] - 3.0 * row.shape[j]) * fifth;
                const double chi = (15.0 * row.shape[j] - (5.0 + 2.0 * xi * xi * r * r) * r * row.slp[j]) * fifth * rinv * rinv;
                const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                const double *const dir = nrms + 3 * j;
                double proj = 0.0;
                for (int axis = 0; axis < 3; axis++)
                    proj += sep[axis] * dir[axis];
                const double wt = h0[i] * h1[j];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double term = wt * (psi * (dir[a] * sep[b] + sep[a] * dir[b] + (a == b ? proj : 0.0)) + chi * proj * sep[a] * sep[b]);
                        own[BLK(atom, atom) + 3 * a + b] += term;
                        own[BLK(atom, other) + 3 * a + b] -= term;
                        own[BLK(other, other) + 3 * a + b] += term;
                        own[BLK(other, atom) + 3 * a + b] -= term;
                    }
            }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* Factorization of the surface-operator system and its repeated solves, on LAPACK sgetrf and sgetrs. */

/* Factor the row-major (n, n) matrix into factors and pivots. LAPACK reads a row-major buffer as its transpose, so
 * the stored factorization is that of matrix^T and gdft_pcm_solve asks for the transposed solve to get
 * matrix x = b. Returns the LAPACK info flag, positive when the matrix is singular. */
static int sgetrf_blocked(const gdft_blas *blas, int64_t n, double *restrict a, int64_t *restrict ipiv) {
    enum { NB = 64,
        COL_MAJOR = 102,
        SIDE_LEFT = 141,
        LOWER = 122,
        NO_TRANS = 111,
        UNIT = 132 };
    int info = 0;
    for (int64_t k0 = 0; k0 < n; k0 += NB) {
        const int64_t kb = n - k0 < NB ? n - k0 : NB;
        const int64_t k1 = k0 + kb;
        for (int64_t j = k0; j < k1; j++) {
            double *restrict col = a + j * n;
            int64_t piv = j;
            double best = fabs(col[j]);
            for (int64_t i = j + 1; i < n; i++) {
                const double v = fabs(col[i]);
                if (v > best) {
                    best = v;
                    piv = i;
                }
            }
            ipiv[j] = piv + 1; /* 1-based LAPACK pivot index */
            if (col[piv] == 0.0) {
                if (info == 0)
                    info = (int)(j + 1);
                continue;
            }
            if (piv != j) {
                for (int64_t c = k0; c < k1; c++) {
                    double *restrict cc = a + c * n;
                    const double tmp = cc[j];
                    cc[j] = cc[piv];
                    cc[piv] = tmp;
                }
            }
            const double inv = 1.0 / col[j];
            for (int64_t i = j + 1; i < n; i++)
                col[i] *= inv;
            for (int64_t c = j + 1; c < k1; c++) {
                double *restrict cc = a + c * n;
                const double u = cc[j];
                if (u != 0.0) {
#pragma omp simd
                    for (int64_t i = j + 1; i < n; i++)
                        cc[i] -= u * col[i];
                }
            }
        }
        /* Apply panel row swaps to columns [0, k0) and [k1, n) */
        for (int64_t j = k0; j < k1; j++) {
            const int64_t piv = ipiv[j] - 1;
            if (piv == j)
                continue;
            for (int64_t c = 0; c < k0; c++) {
                double *restrict cc = a + c * n;
                const double tmp = cc[j];
                cc[j] = cc[piv];
                cc[piv] = tmp;
            }
            for (int64_t c = k1; c < n; c++) {
                double *restrict cc = a + c * n;
                const double tmp = cc[j];
                cc[j] = cc[piv];
                cc[piv] = tmp;
            }
        }
        const int64_t rem = n - k1;
        if (rem > 0) {
            blas->dtrsm(COL_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, UNIT, kb, rem, 1.0,
                a + k0 * n + k0, n, a + k1 * n + k0, n);
            blas->dgemm(COL_MAJOR, NO_TRANS, NO_TRANS, rem, rem, kb, -1.0,
                a + k0 * n + k1, n, a + k1 * n + k0, n, 1.0, a + k1 * n + k1, n);
        }
    }
    return info;
}

int gdft_pcm_fac(const gdft_blas *blas, int64_t n, const double *mat, double *facs, int64_t *pivots) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    memcpy(facs, mat, (size_t)(n * n) * sizeof(double));
    if (n <= 192 && blas->dtrsm && blas->dgemm) {
        const int saved = blas->get_threads ? blas->get_threads() : 0;
        if (blas->set_threads)
            blas->set_threads(1);
        const int rc = sgetrf_blocked(blas, n, facs, pivots);
        if (blas->set_threads)
            blas->set_threads(saved);
        return rc;
    }
    int64_t info = 0;
    blas->dgetrf(&n, &n, facs, &n, pivots, &info);
    return (int)info;
}

/* Overwrite the (count, n) row-major right-hand sides of matrix x = right, or of matrix^T x = right when transposed
 * is set, with the solution. Row-major rows of n floats are the column-major stack of nrhs = count with ldb = n, so
 * the block goes to LAPACK unchanged, and every right-hand side rides in one threaded call. */
int gdft_pcm_solve(const gdft_blas *blas, int64_t n, int64_t count, const double *facs, const int64_t *pivots,
    double *right, int64_t trans) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    const char side = trans ? 'N' : 'T';
    int64_t info = 0;
    blas->dgetrs(&side, &n, &count, facs, &n, pivots, right, &n, &info, 1);
    return (int)info;
}

/* B16: Jacobi-preconditioned BiCGSTAB iterative solver for large PCM/COSMO systems (O(N^2) vs O(N^3) LU).
 * Solves mat * x = b (trans == 0) or mat^T * x = b (trans != 0) for count right-hand sides in place. */
int gdft_pcm_solve_iter(const gdft_blas *blas, int64_t n, int64_t count, const double *mat,
    double *right, double tol, int maxit, int64_t trans) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    if (!blas || !mat || !right || n <= 0 || count <= 0)
        return -1;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const int cap = maxit > 0 ? maxit : 100;
    const int tr = trans ? TRANS : NO_TRANS;
    const gdft_mark mark = gdft_arena_mark();
    double *invd = gdft_take((size_t)n * sizeof(double));
    double *x = gdft_take((size_t)n * sizeof(double));
    double *r = gdft_take((size_t)n * sizeof(double));
    double *r0 = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *v = gdft_take((size_t)n * sizeof(double));
    double *s = gdft_take((size_t)n * sizeof(double));
    double *t = gdft_take((size_t)n * sizeof(double));
    double *ph = gdft_take((size_t)n * sizeof(double));
    double *sh = gdft_take((size_t)n * sizeof(double));
    if (!invd || !x || !r || !r0 || !p || !v || !s || !t || !ph || !sh) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        const double d = mat[i * n + i];
        invd[i] = fabs(d) > 1e-14 ? (1.0 / d) : 1.0;
    }
    int status = 0;
    for (int64_t c = 0; c < count && !status; c++) {
        double *b = right + c * n;
        double bn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            bn2 += b[i] * b[i];
            x[i] = b[i] * invd[i];
        }
        const double bnorm = sqrt(bn2);
        if (bnorm <= 1e-15) {
            memset(b, 0, (size_t)n * sizeof(double));
            continue;
        }
        /* r = b - A x */
        blas->dgemm(ROW_MAJOR, tr, NO_TRANS, n, 1, n, -1.0, mat, n, x, 1, 0.0, r, 1);
        for (int64_t i = 0; i < n; i++) {
            r[i] += b[i];
            r0[i] = r[i];
            p[i] = 0.0;
            v[i] = 0.0;
        }
        double rho = 1.0, alpha = 1.0, omega = 1.0;
        int conv = 0;
        for (int it = 0; it < cap; it++) {
            double rn2 = 0.0;
            for (int64_t i = 0; i < n; i++)
                rn2 += r[i] * r[i];
            if (sqrt(rn2) <= eps * bnorm) {
                conv = 1;
                break;
            }
            double rho_new = 0.0;
            for (int64_t i = 0; i < n; i++)
                rho_new += r0[i] * r[i];
            if (fabs(rho_new) < 1e-30)
                break;
            const double beta = (it == 0) ? 0.0 : (rho_new / rho) * (alpha / omega);
            rho = rho_new;
            for (int64_t i = 0; i < n; i++) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
                ph[i] = p[i] * invd[i];
            }
            blas->dgemm(ROW_MAJOR, tr, NO_TRANS, n, 1, n, 1.0, mat, n, ph, 1, 0.0, v, 1);
            double r0v = 0.0;
            for (int64_t i = 0; i < n; i++)
                r0v += r0[i] * v[i];
            if (fabs(r0v) < 1e-30)
                break;
            alpha = rho / r0v;
            double sn2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                s[i] = r[i] - alpha * v[i];
                sn2 += s[i] * s[i];
            }
            if (sqrt(sn2) <= eps * bnorm) {
                for (int64_t i = 0; i < n; i++)
                    x[i] += alpha * ph[i];
                conv = 1;
                break;
            }
            for (int64_t i = 0; i < n; i++)
                sh[i] = s[i] * invd[i];
            blas->dgemm(ROW_MAJOR, tr, NO_TRANS, n, 1, n, 1.0, mat, n, sh, 1, 0.0, t, 1);
            double ts = 0.0, tt = 0.0;
            for (int64_t i = 0; i < n; i++) {
                ts += t[i] * s[i];
                tt += t[i] * t[i];
            }
            if (tt < 1e-30)
                break;
            omega = ts / tt;
            for (int64_t i = 0; i < n; i++) {
                x[i] += alpha * ph[i] + omega * sh[i];
                r[i] = s[i] - omega * t[i];
            }
        }
        if (!conv)
            status = 1;
        else
            memcpy(b, x, (size_t)n * sizeof(double));
    }
    gdft_arena_free(mark);
    return status;
}

/* Potential of the point nuclei at the surface charges and its derivatives. */

static void nuc_shape(const double *pt, const double *ctr, double expn, double *dist, double *shape,
    double *slp) {
    const double r = sqrt(square_dist(pt, ctr)), scaled = expn * r;
    *dist = r;
    double val, gto;
    error_fn(scaled, &val, &gto);
    gto *= 0.56418958354775628695;
    *shape = val - 2.0 * scaled * gto;
    *slp = 4.0 * expn * scaled * scaled * gto;
}

void gdft_nuc_vpot(const double *pts, const double *expn, const double *ctrs, const double *chgs,
    int64_t npt, int64_t natom, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            double tot = 0.0;
            for (int64_t atom = 0; atom < natom; atom++) {
                const double r = sqrt(square_dist(pts + 3 * p, ctrs + 3 * atom));
                const double scl = expn[p] * r;
                double val, gaussian;
                error_fn(scl, &val, &gaussian);
                tot += chgs[atom] * val / r;
            }
            out[p] = tot;
        }
    }
}

void gdft_nuc_frc(const double *pts, const double *expn, const double *ctrs, const double *chgs,
    const double *wts, int64_t npt, int64_t natom, double *atom_rows, double *pt_rows) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    memset(atom_rows, 0, (size_t)(3 * natom) * sizeof(double));
    memset(pt_rows, 0, (size_t)(3 * npt) * sizeof(double));
    for (int64_t p = 0; p < npt; p++)
        for (int64_t atom = 0; atom < natom; atom++) {
            double r, shape, slp;
            nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
            const double scl = wts[p] * chgs[atom] * shape / (r * r * r);
            for (int axis = 0; axis < 3; axis++) {
                const double term = scl * (pts[3 * p + axis] - ctrs[3 * atom + axis]);
                atom_rows[3 * atom + axis] += term;
                pt_rows[3 * p + axis] -= term;
            }
        }
}

/* dv_nuc/dR into output[atom][axis][point] */
void gdft_nuc_v1(const double *pts, const double *expn, const int64_t *own,
    const double *ctrs, const double *chgs, int64_t npt, int64_t natom,
    int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < npt; p++) {
            const int64_t owner = own[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner)
                    continue;
                double r, shape, slp;
                nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
                const double scl = chgs[atom] * shape / (r * r * r);
                for (int axis = 0; axis < 3; axis++) {
                    const double term = scl * (pts[3 * p + axis] - ctrs[3 * atom + axis]);
                    double *tgt = out + (int64_t)(3 * atom + axis) * npt + p;
                    *tgt += term;
                    double *src = out + (int64_t)(3 * owner + axis) * npt + p;
                    *src -= term;
                }
            }
        }
    }
}

/* sum_g q_g d2v_nuc/dR_A dR_B into output[A][B][a][b] */
void gdft_nuc_vh(const double *pts, const double *expn, const int64_t *owners,
    const double *ctrs, const double *chgs, const double *wts, int64_t npt,
    int64_t natom, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    double *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(double));
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < npt; p++) {
            double *own = partial + (int64_t)thr_idx() * size;
            const int64_t owner = owners[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner)
                    continue;
                double r, shape, slp, delta[3];
                nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
                const double cube = r * r * r;
                const double iso = -shape / cube, aniso = (3.0 * shape - r * slp) / (cube * r * r);
                const double wt = wts[p] * chgs[atom];
                for (int axis = 0; axis < 3; axis++)
                    delta[axis] = pts[3 * p + axis] - ctrs[3 * atom + axis];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double term = wt * ((a == b ? iso : 0.0) + aniso * delta[a] * delta[b]);
                        own[BLK(atom, atom) + 3 * a + b] += term;
                        own[BLK(atom, owner) + 3 * a + b] -= term;
                        own[BLK(owner, owner) + 3 * a + b] += term;
                        own[BLK(owner, atom) + 3 * a + b] -= term;
                    }
            }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* The smeared Coulomb operator S and the double-layer operator D. */

void gdft_coul_op(const double *pts, const double *alpha, const double *sw, int64_t n,
    int nthreads, double *output) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, alpha, n);
    const double diag = sqrt(2.0 / (double)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            double *restrict out = output + i * n;
            const double x = c.x[i], y = c.y[i], z = c.z[i], expn_x = c.expn[i], square = c.square[i];
#pragma omp simd
            for (int64_t j = 0; j < n; j++) {
                const double dx = x - c.x[j], dy = y - c.y[j], dz = z - c.z[j];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                const double inv = r > 0.0 ? 1.0 / r : 0.0;
                const double xi = expn_x * c.expn[j] / sqrt(square + c.square[j]);
                double val, gaussian;
                error_fn(xi * r, &val, &gaussian);
                out[j] = val * inv;
            }
            out[i] = expn_x * diag / sw[i];
        }
    }
    gdft_arena_free(mark);
}

void gdft_dl_op(const double *pts, const double *nrms, const double *expn,
    const double *rad, int64_t n, int nthreads, double *output) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    const double diag = sqrt(2.0 / (double)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            double *restrict out = output + i * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++) {
                const double *const dir = nrms + 3 * j;
                const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                double proj = 0.0;
                for (int axis = 0; axis < 3; axis++)
                    proj += sep[axis] * dir[axis];
                out[j] = proj * row.shape[j] * row.inv[j] * row.inv[j] * row.inv[j];
            }
            out[i] = -expn[i] * diag / (2.0 * rad[i]);
        }
    }
    gdft_arena_free(mark);
}

/* Error-function tables of the pair geometry: erf and exp(-x^2) at the interpolation points. */

static const double gdft_erf_table[ERF_PTS] = {
    0.0, 0.0176294893, 0.0352503732, 0.0528540574, 0.0704319775, 0.0879755989, 0.105476446, 0.122926094,
    0.140316203, 0.15763852, 0.174884886, 0.192047238, 0.209117681, 0.22608839, 0.242951706, 0.259700149,
    0.276326388, 0.292823255, 0.309183717, 0.325401068, 0.341468632, 0.357380062, 0.373129189, 0.388710052,
    0.404116899, 0.419344276, 0.434386909, 0.44923979, 0.463898122, 0.478357464, 0.492613465, 0.50666219,
    0.520499885, 0.534123063, 0.547528446, 0.560713172, 0.57367444, 0.586409926, 0.598917365, 0.611194909,
    0.623240888, 0.635053873, 0.646632731, 0.657976508, 0.669084668, 0.679956675, 0.690592468, 0.700992048,
    0.711155653, 0.72108382, 0.730777264, 0.740236998, 0.749464035, 0.758459747, 0.767225683, 0.775763452,
    0.784075081, 0.792162478, 0.800027907, 0.807673693, 0.815102398, 0.822316647, 0.829319179, 0.836112857,
    0.842700779, 0.849086046, 0.855271816, 0.861261427, 0.867058277, 0.872665823, 0.87808758, 0.883327186,
    0.888388216, 0.893274486, 0.897989631, 0.902537405, 0.906921744, 0.911146283, 0.915215015, 0.919131637,
    0.92290014, 0.926524222, 0.930007815, 0.933354676, 0.936568558, 0.939653337, 0.942612708, 0.945450425,
    0.948170066, 0.950775385, 0.953269839, 0.955657125, 0.957940578, 0.960123777, 0.962210059, 0.964202762,
    0.966105163, 0.967920423, 0.969651699, 0.971302092, 0.972874641, 0.974372208, 0.975797713, 0.977154016,
    0.978443742, 0.979669631, 0.980834246, 0.98194015, 0.982989728, 0.983985364, 0.984929442, 0.985824168,
    0.986671686, 0.987474084, 0.988233387, 0.988951623, 0.98963064, 0.990272224, 0.990878224, 0.99145031,
    0.99199003, 0.992499113, 0.99297893, 0.993431032, 0.993856788, 0.994257569, 0.994634569, 0.994989038,
    0.995322287, 0.995635271, 0.995929182, 0.996205032, 0.996463776, 0.996706367, 0.996933699, 0.997146606,
    0.997345984, 0.997532547, 0.997707009, 0.997870088, 0.998022497, 0.998164833, 0.998297691, 0.998421669,
    0.998537302, 0.998645067, 0.998745441, 0.998838902, 0.998925924, 0.999006867, 0.999082148, 0.999152064,
    0.999217033, 0.999277413, 0.999333382, 0.999385297, 0.999433458, 0.999478102, 0.999519408, 0.999557674,
    0.999593019, 0.999625802, 0.999656022, 0.999684036, 0.999709845, 0.999733686, 0.999755681, 0.999775946,
    0.999794602, 0.999811828, 0.999827683, 0.999842286, 0.999855697, 0.999868035, 0.99987942, 0.999889791,
    0.999899387, 0.999908149, 0.999916196, 0.999923587, 0.999930322, 0.999936521, 0.999942183, 0.999947429,
    0.999952137, 0.999956489, 0.999960423, 0.999964058, 0.999967337, 0.999970376, 0.999973118, 0.999975622,
    0.999977887, 0.999979973, 0.99998188, 0.999983609, 0.999985158, 0.999986589, 0.999987841, 0.999989033,
    0.999990106, 0.999991059, 0.999991953, 0.999992728, 0.999993443, 0.999994099, 0.999994695, 0.999995232,
    0.999995708, 0.999996126, 0.999996543, 0.999996901, 0.999997199, 0.999997497, 0.999997735, 0.999997973,
    0.999998212, 0.999998391, 0.999998569, 0.999998689, 0.999998808, 0.999998987, 0.999999046, 0.999999166,
    0.999999285, 0.999999344, 0.999999404, 0.999999464, 0.999999523, 0.999999583, 0.999999642, 0.999999642,
    0.999999702, 0.999999762, 0.999999762, 0.999999821, 0.999999821, 0.999999821, 0.999999881, 0.999999881,
    0.999999881, 0.999999881, 0.99999994, 0.99999994, 0.99999994, 0.99999994, 0.99999994, 0.99999994,
    0.99999994, 0.99999994, 0.99999994, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0
};

static const double gdft_gto_tbl[ERF_PTS] = {
    1.0, 0.999755859, 0.999023914, 0.997805119, 0.996101379, 0.993915081, 0.991249442, 0.988108397,
    0.984496415, 0.980418861, 0.975881577, 0.970891058, 0.965454578, 0.959579825, 0.953275263, 0.946549833,
    0.939413071, 0.931874931, 0.923946083, 0.915637493, 0.906960607, 0.897927463, 0.888550282, 0.878841758,
    0.868815064, 0.858483434, 0.847860575, 0.836960375, 0.825797021, 0.814384818, 0.802738249, 0.790871978,
    0.778800786, 0.766539454, 0.754102826, 0.741505802, 0.728763342, 0.715890169, 0.702901125, 0.689810812,
    0.676633835, 0.663384557, 0.650077283, 0.636725903, 0.623344302, 0.609946072, 0.596544445, 0.583152473,
    0.569782853, 0.556447923, 0.543159902, 0.529930294, 0.516770601, 0.503691673, 0.49070406, 0.477817982,
    0.465043187, 0.452388972, 0.439864278, 0.427477539, 0.415236831, 0.403149724, 0.391223401, 0.379464537,
    0.36787945, 0.356473953, 0.345253438, 0.334222853, 0.323386759, 0.312749267, 0.302314013, 0.292084277,
    0.282062948, 0.27225247, 0.26265496, 0.253272057, 0.244105145, 0.23515515, 0.226422727, 0.217908144,
    0.209611386, 0.201532096, 0.193669617, 0.186023042, 0.178591132, 0.171372458, 0.164365277, 0.15756765,
    0.150977418, 0.144592196, 0.138409436, 0.132426366, 0.126640081, 0.121047497, 0.115645409, 0.110430472,
    0.105399221, 0.100548089, 0.0958734155, 0.0913714468, 0.087038368, 0.0828703046, 0.0788633227, 0.0750134438,
    0.0713166818, 0.0677689984, 0.064366363, 0.0611047298, 0.0579800531, 0.054988306, 0.0521254726, 0.049387563,
    0.0467706211, 0.0442707241, 0.0418839939, 0.0396065898, 0.0374347344, 0.0353647023, 0.0333928317, 0.0315155126,
    0.0297292173, 0.0280304775, 0.0264159031, 0.0248821769, 0.0234260596, 0.0220443867, 0.0207340792, 0.0194921363,
    0.0183156393, 0.0172017496, 0.0161477178, 0.0151508711, 0.0142086232, 0.0133184697, 0.0124779893, 0.0116848415,
    0.0109367678, 0.010231589, 0.00956720579, 0.00894159731, 0.0083528189, 0.00779900001, 0.00727834646, 0.00678913575,
    0.00632971525, 0.00589850312, 0.00549398409, 0.00511470903, 0.00475929258, 0.00442641182, 0.00411480386, 0.00382326543,
    0.00355064846, 0.00329586072, 0.00305786263, 0.00283566583, 0.00262833107, 0.00243496662, 0.0022547266, 0.00208680914,
    0.00193045416, 0.00178494235, 0.00164959324, 0.00152376317, 0.00140684424, 0.00129826239, 0.00119747629, 0.00110397511,
    0.00101727783, 0.000936931465, 0.000862509769, 0.000793611922, 0.000729861145, 0.000670903828, 0.000616407953, 0.000566062168,
    0.000519574678, 0.000476672139, 0.000437098672, 0.000400614983, 0.000366997236, 0.000336036406, 0.000307537324, 0.000281317858,
    0.000257208128, 0.000235049854, 0.000214695654, 0.000196008303, 0.000178860166, 0.000163132587, 0.000148715335, 0.000135506067,
    0.000123409802, 0.000112338479, 0.000102210455, 9.29501475e-05, 8.44875613e-05, 7.6757955e-05, 6.97014766e-05, 6.32628144e-05,
    5.73908874e-05, 5.20385693e-05, 4.71623789e-05, 4.27222367e-05, 3.86812244e-05, 3.50053451e-05, 3.16633232e-05, 2.86263876e-05,
    2.58680993e-05, 2.33641767e-05, 2.10923208e-05, 1.9032077e-05, 1.71646898e-05, 1.54729678e-05, 1.39411723e-05, 1.25548895e-05,
    1.13009364e-05, 1.01672595e-05, 9.14284374e-06, 8.21763206e-06, 7.3824408e-06, 6.62889624e-06, 5.94936228e-06, 5.33688126e-06,
    4.7851172e-06, 4.28830435e-06, 3.84119676e-06, 3.43902593e-06, 3.07745927e-06, 2.75256184e-06, 2.46076297e-06, 2.19882395e-06,
    1.96380824e-06, 1.75305536e-06, 1.56415615e-06, 1.39493045e-06, 1.2434059e-06, 1.10779968e-06, 9.86500936e-07, 8.78054948e-07,
    7.81148913e-07, 6.94598668e-07, 6.17336525e-07, 5.48400635e-07, 4.86924762e-07, 4.32129298e-07, 3.83312965e-07, 3.39845286e-07,
    3.01159758e-07, 2.66747605e-07, 2.3615226e-07, 2.08964067e-07, 1.84815789e-07, 1.63378331e-07, 1.44356989e-07, 1.27487937e-07,
    1.12535176e-07, 9.92877034e-08, 8.75569341e-08, 7.71744624e-08, 6.79899301e-08, 5.98692083e-08, 5.26926911e-08, 4.63537866e-08,
    4.07575378e-08, 3.58194292e-08, 3.14642428e-08, 2.76251004e-08, 2.42425564e-08, 2.12637996e-08, 1.86419467e-08, 1.63353953e-08,
    1.43072416e-08, 1.25247812e-08, 1.09590355e-08, 9.58434487e-09, 8.37800318e-09, 7.31992289e-09, 6.39234887e-09, 5.57959101e-09,
    4.86779372e-09, 4.24472901e-09, 3.69960773e-09, 3.2229186e-09, 2.80627943e-09, 2.44230813e-09, 2.1245059e-09, 1.8471551e-09,
    1.60522806e-09, 1.39430589e-09, 1.21050703e-09, 1.05042364e-09, 9.11065556e-10, 7.89810162e-10, 6.84358625e-10, 5.92696947e-10,
    5.13061704e-10, 4.43909492e-10, 3.83890392e-10, 3.31824124e-10, 2.86679513e-10, 2.47555892e-10, 2.13667181e-10, 1.84327581e-10,
    1.58939098e-10, 1.36980621e-10, 1.17998222e-10, 1.01596731e-10, 8.74323045e-11, 7.52059318e-11, 6.46576889e-11, 5.55617878e-11,
    4.77221734e-11, 4.09686937e-11, 3.51537757e-11, 3.01494767e-11, 2.58449408e-11, 2.21441615e-11, 1.89640404e-11, 1.62326871e-11,
    1.38879437e-11, 1.18760878e-11, 1.01507188e-11, 8.67177771e-12, 7.40469925e-12, 6.31967395e-12, 5.39100622e-12, 4.59656011e-12,
    3.91727449e-12, 3.33674473e-12, 2.84086058e-12, 2.41749069e-12, 2.05621089e-12, 1.74806827e-12, 1.48537844e-12, 1.26154794e-12,
    1.07092319e-12, 9.0865889e-13, 7.70604175e-13, 6.53205409e-13, 5.53421621e-13, 4.68651973e-13, 3.96673037e-13, 3.35585238e-13,
    2.83766419e-13, 2.39831972e-13, 2.02600754e-13, 1.7106573e-13, 1.44368661e-13, 1.21778537e-13, 1.02673065e-13, 8.65227418e-14,
    7.28772443e-14, 6.13538083e-14, 5.16272612e-14, 4.34214737e-14, 3.65021124e-14, 3.06703956e-14, 2.57577959e-14, 2.1621507e-14,
    1.81405794e-14, 1.52126304e-14, 1.27510332e-14, 1.06825373e-14, 8.94522781e-15, 7.4868014e-15, 6.26309714e-15, 5.23684769e-15,
    4.37661839e-15, 3.65590897e-15, 3.05238974e-15, 2.54725571e-15, 2.12467775e-15, 1.77133838e-15, 1.4760393e-15, 1.22936901e-15,
    1.02342142e-15, 8.51559015e-16, 7.08211394e-16, 5.88706745e-16, 4.89128599e-16, 4.06195444e-16, 3.37159162e-16, 2.79719555e-16,
    2.3195227e-16, 1.92248249e-16, 1.59262708e-16, 1.31872349e-16, 1.09139342e-16, 9.02810993e-17, 7.46449307e-17, 6.16867295e-17,
    5.09531544e-17, 4.20666936e-17, 3.47131175e-17, 2.86310173e-17, 2.3603038e-17, 1.94485382e-17, 1.60174724e-17, 1.31852664e-17,
    1.08485523e-17, 8.92159786e-18, 7.33333332e-18, 6.02487587e-18, 4.94746568e-18, 4.06074171e-18, 3.33131668e-18, 2.73158303e-18,
    2.23872545e-18, 1.83389809e-18, 1.50154209e-18, 1.22881857e-18, 1.0051386e-18, 8.21773385e-19, 6.71531122e-19, 5.48489299e-19,
    4.47773235e-19, 3.65372656e-19
};

/* SWIG and ISWIG switching functions and their nuclear derivatives. */

/* Distance between two row-major points. */
static inline double pair_dist(const double *a, const double *b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return sqrt(x * x + y * y + z * z);
}

void gdft_swig_sw(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad,
    const double *widths, double cut, int64_t npt, int64_t natom, int nthreads,
    double *sw, double *ratios, double *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < npt; p++) {
            double val = 1.0;
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == own[p])
                    continue;
                const double dist = pair_dist(pts + 3 * p, ctrs + 3 * atom);
                const double s = (dist - inner_rad[atom]) / widths[atom];
                const int64_t ent = p * natom + atom;
                if (s < cut) {
                    val = 0.0;
                    ratios[ent] = curv[ent] = 0.0;
                } else if (s < 1.0) {
                    const double fac = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
                    const double slp = 30.0 * s * s * (1.0 - s) * (1.0 - s) / widths[atom];
                    const double h1 = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s) / (widths[atom] * widths[atom]);
                    const double log_slp = slp / fac, ratio = log_slp / dist;
                    val *= fac;
                    ratios[ent] = ratio;
                    curv[ent] = (h1 / fac - log_slp * log_slp - ratio) / (dist * dist);
                }
            }
            sw[p] = val;
        }
    }
}

void gdft_iswig_sw(const double *pts, const int64_t *own, const double *ctrs, const double *rad,
    const double *alpha, double cut, int64_t npt, int64_t natom, int nthreads,
    double *sw, double *ratios, double *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const double root_pi = sqrt(M_PI);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < npt; p++) {
            double val = 1.0;
            const double expn = alpha[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == own[p])
                    continue;
                const double dist = pair_dist(pts + 3 * p, ctrs + 3 * atom);
                const double inside = expn * (rad[atom] - dist), outside = expn * (rad[atom] + dist);
                /* 1 - (erf(inside) + erf(outside)) / 2 without the cancellation that rounds buried points to zero */
                const double fac = 0.5 * (erfc(inside) + erfc(outside));
                const int64_t ent = p * natom + atom;
                if (fac < cut) {
                    val = 0.0;
                    ratios[ent] = curv[ent] = 0.0;
                } else {
                    const double exp_inside = exp(-inside * inside), exp_outside = exp(-outside * outside);
                    const double slp = expn / root_pi * (exp_inside - exp_outside);
                    const double h1 = 2.0 * expn * expn / root_pi * (inside * exp_inside + outside * exp_outside);
                    const double log_slp = slp / fac, ratio = log_slp / dist;
                    val *= fac;
                    ratios[ent] = ratio;
                    curv[ent] = (h1 / fac - log_slp * log_slp - ratio) / (dist * dist);
                }
            }
            sw[p] = val;
        }
    }
}

void gdft_sw_grad(const double *pts, const int64_t *own, const double *ctrs, const double *wtd,
    const double *ratios, int64_t npt, int64_t natom, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    memset(out, 0, (size_t)(3 * natom) * sizeof(double));
    for (int64_t p = 0; p < npt; p++) {
        const int64_t owner = own[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner)
                continue;
            const double scl = wtd[p] * ratios[p * natom + atom];
            if (scl == 0.0)
                continue;
            for (int axis = 0; axis < 3; axis++) {
                const double term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                out[3 * atom + axis] += term;
                /* fixed extra spheres (owner < 0) hold still: no reaction row */
                if (owner >= 0)
                    out[3 * owner + axis] -= term;
            }
        }
    }
}

/* output[atom][axis][point] */
void gdft_switch_deriv(const double *pts, const int64_t *own, const double *ctrs,
    const double *sw, const double *ratios, int64_t npt, int64_t natom,
    int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < npt; p++) {
            const int64_t owner = own[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner)
                    continue;
                const double scl = sw[p] * ratios[p * natom + atom];
                if (scl == 0.0)
                    continue;
                for (int axis = 0; axis < 3; axis++) {
                    const double term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    out[(3 * atom + axis) * npt + p] += term;
                    if (owner >= 0)
                        out[(3 * owner + axis) * npt + p] -= term;
                }
            }
        }
    }
}

/* output[A][B][a][b] += sum_i c_i d2F_i/dR_Aa dR_Bb */
void gdft_sw_hess(const double *pts, const int64_t *owners, const double *ctrs, const double *wtd,
    const double *ratios, const double *curv, int64_t npt, int64_t natom,
    int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    double *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(double));
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        double *own = partial + (int64_t)thr_idx() * size;
        double *slopes = gdft_take((size_t)(3 * natom) * sizeof(double)); /* grad ln F of this point */
#pragma omp for schedule(guided)
        for (int64_t p = 0; p < npt; p++) {
            const double wt = wtd[p];
            if (wt == 0.0)
                continue;
            const int64_t owner = owners[p];
            memset(slopes, 0, (size_t)(3 * natom) * sizeof(double));
            for (int64_t atom = 0; atom < natom; atom++) {
                const double rat = ratios[p * natom + atom];
                if (atom == owner || rat == 0.0)
                    continue;
                for (int axis = 0; axis < 3; axis++) {
                    const double term = rat * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    slopes[3 * atom + axis] = term;
                    if (owner >= 0)
                        slopes[3 * owner + axis] -= term;
                }
            }
            for (int64_t h0 = 0; h0 < natom; h0++)
                for (int a = 0; a < 3; a++) {
                    const double scl = wt * slopes[3 * h0 + a];
                    if (scl == 0.0)
                        continue;
                    for (int64_t h1 = 0; h1 < natom; h1++)
                        for (int b = 0; b < 3; b++)
                            own[BLK(h0, h1) + 3 * a + b] += scl * slopes[3 * h1 + b];
                }
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner)
                    continue;
                const double rat = ratios[p * natom + atom], curv_pa = curv[p * natom + atom];
                if (rat == 0.0 && curv_pa == 0.0)
                    continue;
                double delta[3];
                for (int axis = 0; axis < 3; axis++)
                    delta[axis] = ctrs[3 * atom + axis] - pts[3 * p + axis];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double term = wt * ((a == b ? rat : 0.0) + curv_pa * delta[a] * delta[b]);
                        own[BLK(atom, atom) + 3 * a + b] += term;
                        own[BLK(atom, owner) + 3 * a + b] -= term;
                        own[BLK(owner, owner) + 3 * a + b] += term;
                        own[BLK(owner, atom) + 3 * a + b] -= term;
                    }
            }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* Assembly of the continuum system and reaction operators, and their action on surface charges. */

/* K = S - scale (D ∘ a) S into a row-major (n, n) output. Scaling the areas into the columns of D and scaling them
 * into the rows of S are the same product, and the second keeps S in place: one copy, one sgemm, no second matrix. */
void gdft_pcm_system(const gdft_blas *blas, int64_t n, const double *coul, const double *dl, const double *areas,
    double scl, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *wtd = gdft_take((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            wtd[i * n + j] = areas[i] * coul[i * n + j];
    memcpy(out, coul, (size_t)(n * n) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -scl, dl, n, wtd, n, 1.0, out, n);
    gdft_arena_free(mark);
}

/* R = -scale (1 - D a / 2 pi) into a row-major (n, n) output: one pass, no temporary. */
void gdft_pcm_rxn(int64_t n, const double *dl, const double *areas, double scl, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const double fac = scl / (2.0 * (double)M_PI);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            out[i * n + j] = fac * areas[j] * dl[i * n + j] - (i == j ? scl : 0.0);
}

/* Overwrite the (count, n) row-major surface charges with -scale (v - D (a ∘ v) / 2 pi), or with
 * -scale (v - a ∘ (D^T v) / 2 pi) when transposed is set, in one sgemm and without NumPy temporaries. */
void gdft_pcm_apply(const gdft_blas *blas, int64_t n, int64_t count, const double *dl,
    const double *areas, double scl, int64_t trans, double *vals) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    const gdft_mark mark = gdft_arena_mark();
    double *wtd = gdft_take((size_t)(n * count) * sizeof(double));
    double *prod = gdft_take((size_t)(n * count) * sizeof(double));
    for (int64_t row = 0; row < count; row++)
        for (int64_t i = 0; i < n; i++) {
            const double val = vals[(int64_t)row * n + i];
            wtd[(int64_t)row * n + i] = trans ? val : areas[i] * val;
        }
    /* The rows of weighted are the columns of the product, so the charge block is the gemm's A operand and D enters
     * transposed in the forward case: (D w^T)^T = w D^T. */
    blas->dgemm(ROW_MAJOR, NO_TRANS, trans ? NO_TRANS : TRANS, count, n, n, 1.0, wtd, n, dl, n,
        0.0, prod, n);
    const double denom = 2.0 * (double)M_PI;
    for (int64_t row = 0; row < count; row++)
        for (int64_t i = 0; i < n; i++) {
            const int64_t idx = (int64_t)row * n + i;
            const double scaled = trans ? areas[i] * prod[idx] : prod[idx];
            vals[idx] = -scl * (vals[idx] - scaled / denom);
        }
    gdft_arena_free(mark);
}

/* y = alpha M x + beta y for a row-major (n, n) matrix and one vector, with M transposed when requested. */
void gdft_pcm_mul(const gdft_blas *blas, int64_t n, const double *mat, const double *vec, double alpha, double beta,
    int64_t trans, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    (void)blas;
    if (!trans) {
        for (int64_t i = 0; i < n; i++) {
            const double *restrict row = mat + i * n;
            double acc = 0.0;
#pragma omp simd reduction(+ : acc)
            for (int64_t j = 0; j < n; j++)
                acc += row[j] * vec[j];
            out[i] = beta == 0.0 ? alpha * acc : alpha * acc + beta * out[i];
        }
    } else {
        if (beta == 0.0) {
            memset(out, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t j = 0; j < n; j++)
                out[j] *= beta;
        }
        for (int64_t i = 0; i < n; i++) {
            const double a = alpha * vec[i];
            if (a == 0.0)
                continue;
            const double *restrict row = mat + i * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++)
                out[j] += a * row[j];
        }
    }
}

/* Check whether owners[0..n-1] groups points into one contiguous [off0[b], off1[b]) range per atom. */
static int pcm_atom_ranges(const int64_t *owners, int64_t n, int64_t natom, int64_t *off0, int64_t *off1) {
    for (int64_t b = 0; b < natom; b++)
        off0[b] = n, off1[b] = 0;
    int64_t prev = -1;
    for (int64_t j = 0; j < n; j++) {
        const int64_t b = owners[j];
        if (b < 0 || b >= natom)
            return 0;
        if (b != prev) {
            if (off1[b] > 0)
                return 0;
            off0[b] = j;
            prev = b;
        }
        off1[b] = j + 1;
    }
    return 1;
}

/* Nuclear derivatives of S and D applied to a vector. */

/* (dS/dR) v: output[atom][axis][row] accumulates over columns on other atoms */
void gdft_coul_vec(const double *pts, const double *expn, const int64_t *owners, const double *vec,
    int64_t n, int64_t natom, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    double *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(double));
    int64_t *off0 = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *off1 = gdft_take((size_t)natom * sizeof(int64_t));
    const int contig = pcm_atom_ranges(owners, n, natom, off0, off1);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        double *own = loc + (int64_t)thr_idx() * wid;
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            memset(own, 0, (size_t)wid * sizeof(double));
            const int64_t home = owners[i];
            if (contig) {
                double t0 = 0.0, t1 = 0.0, t2 = 0.0;
                const double *restrict r_inv = row.inv, *restrict r_shp = row.shape;
                const double *restrict r_dx = row.dx, *restrict r_dy = row.dy, *restrict r_dz = row.dz;
                for (int64_t b = 0; b < natom; b++) {
                    if (b == home)
                        continue;
                    const int64_t j0 = off0[b], j1 = off1[b];
                    if (j0 >= j1)
                        continue;
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2)
                    for (int64_t j = j0; j < j1; j++) {
                        const double rinv = r_inv[j], cube = rinv * rinv * rinv;
                        const double scl = -r_shp[j] * cube * vec[j];
                        s0 += scl * r_dx[j];
                        s1 += scl * r_dy[j];
                        s2 += scl * r_dz[j];
                    }
                    t0 += s0, t1 += s1, t2 += s2;
                    own[3 * b + 0] -= s0;
                    own[3 * b + 1] -= s1;
                    own[3 * b + 2] -= s2;
                }
                own[3 * home + 0] += t0;
                own[3 * home + 1] += t1;
                own[3 * home + 2] += t2;
            } else {
                double tot[3] = { 0.0, 0.0, 0.0 };
                for (int64_t j = 0; j < n; j++) {
                    const int64_t other = owners[j];
                    if (other == home)
                        continue;
                    const double rinv = row.inv[j], cube = rinv * rinv * rinv;
                    const double scl = -row.shape[j] * cube * vec[j];
                    const double sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                    for (int axis = 0; axis < 3; axis++) {
                        const double term = scl * sep[axis];
                        tot[axis] += term;
                        own[3 * other + axis] -= term;
                    }
                }
                for (int axis = 0; axis < 3; axis++)
                    own[3 * home + axis] += tot[axis];
            }
            for (int64_t row_idx = 0; row_idx < wid; row_idx++)
                out[row_idx * n + i] += own[row_idx];
        }
    }
    gdft_arena_free(mark);
}

/* (dD/dR) v when transposed is 0 (output indexed by row), (dD^T/dR) v otherwise (indexed by column). */
void gdft_dl_vec(const double *pts, const double *nrms, const double *expn, const int64_t *owners,
    const double *vec, int64_t trans, int64_t n, int64_t natom, int nthreads,
    double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    double *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(double));
    int64_t *off0 = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *off1 = gdft_take((size_t)natom * sizeof(int64_t));
    const int contig = pcm_atom_ranges(owners, n, natom, off0, off1);
    const double sign = trans ? -1.0 : 1.0; /* separation r_row - r_column */
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        double *own = loc + (int64_t)thr_idx() * wid;
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            /* the loop index i names the output point; for the transpose it is the column of D */
            fill_row(&c, i, &row);
            memset(own, 0, (size_t)wid * sizeof(double));
            const int64_t home = owners[i];
            if (contig) {
                double t0 = 0.0, t1 = 0.0, t2 = 0.0;
                const double *restrict r_inv = row.inv, *restrict r_shp = row.shape;
                const double *restrict r_r = row.r, *restrict r_slp = row.slp;
                const double *restrict r_dx = row.dx, *restrict r_dy = row.dy, *restrict r_dz = row.dz;
                if (trans) {
                    const double d0 = nrms[3 * i + 0], d1 = nrms[3 * i + 1], d2 = nrms[3 * i + 2];
                    for (int64_t b = 0; b < natom; b++) {
                        if (b == home)
                            continue;
                        const int64_t j0 = off0[b], j1 = off1[b];
                        if (j0 >= j1)
                            continue;
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2)
                        for (int64_t j = j0; j < j1; j++) {
                            const double rinv = r_inv[j], rinv2 = rinv * rinv, cube = rinv2 * rinv;
                            const double phi = r_shp[j] * cube;
                            const double psi = (r_r[j] * r_slp[j] - 3.0 * r_shp[j]) * cube * rinv2;
                            const double sx = -r_dx[j], sy = -r_dy[j], sz = -r_dz[j];
                            const double proj = sx * d0 + sy * d1 + sz * d2;
                            const double vj = vec[j], vp = vj * psi * proj, vf = vj * phi;
                            s0 += vf * d0 + vp * sx;
                            s1 += vf * d1 + vp * sy;
                            s2 += vf * d2 + vp * sz;
                        }
                        own[3 * b + 0] += s0;
                        own[3 * b + 1] += s1;
                        own[3 * b + 2] += s2;
                        t0 -= s0, t1 -= s1, t2 -= s2;
                    }
                } else {
                    for (int64_t b = 0; b < natom; b++) {
                        if (b == home)
                            continue;
                        const int64_t j0 = off0[b], j1 = off1[b];
                        if (j0 >= j1)
                            continue;
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2)
                        for (int64_t j = j0; j < j1; j++) {
                            const double rinv = r_inv[j], rinv2 = rinv * rinv, cube = rinv2 * rinv;
                            const double phi = r_shp[j] * cube;
                            const double psi = (r_r[j] * r_slp[j] - 3.0 * r_shp[j]) * cube * rinv2;
                            const double sx = r_dx[j], sy = r_dy[j], sz = r_dz[j];
                            const double d0 = nrms[3 * j + 0], d1 = nrms[3 * j + 1], d2 = nrms[3 * j + 2];
                            const double proj = sx * d0 + sy * d1 + sz * d2;
                            const double vj = vec[j], vp = vj * psi * proj, vf = vj * phi;
                            s0 += vf * d0 + vp * sx;
                            s1 += vf * d1 + vp * sy;
                            s2 += vf * d2 + vp * sz;
                        }
                        own[3 * b + 0] -= s0;
                        own[3 * b + 1] -= s1;
                        own[3 * b + 2] -= s2;
                        t0 += s0, t1 += s1, t2 += s2;
                    }
                }
                own[3 * home + 0] += t0;
                own[3 * home + 1] += t1;
                own[3 * home + 2] += t2;
            } else {
                for (int64_t j = 0; j < n; j++) {
                    const int64_t other = owners[j];
                    if (other == home)
                        continue;
                    const double rinv = row.inv[j], cube = rinv * rinv * rinv;
                    const double phi = row.shape[j] * cube;
                    const double psi = (row.r[j] * row.slp[j] - 3.0 * row.shape[j]) * cube * rinv * rinv;
                    const double sep[3] = { sign * row.dx[j], sign * row.dy[j], sign * row.dz[j] };
                    const double *const dir = nrms + 3 * (trans ? i : j);
                    double proj = 0.0;
                    for (int axis = 0; axis < 3; axis++)
                        proj += sep[axis] * dir[axis];
                    const int64_t row_own = trans ? other : home, col_own = trans ? home : other;
                    for (int axis = 0; axis < 3; axis++) {
                        const double term = vec[j] * (phi * dir[axis] + psi * proj * sep[axis]);
                        own[3 * row_own + axis] += term;
                        own[3 * col_own + axis] -= term;
                    }
                }
            }
            for (int64_t row_idx = 0; row_idx < wid; row_idx++)
                out[row_idx * n + i] += own[row_idx];
        }
    }
    gdft_arena_free(mark);
}
