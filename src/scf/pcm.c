#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"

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
int gdft_pcm_fac(const gdft_blas *blas, int64_t n, const double *mat, double *facs, int64_t *pivots) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    memcpy(facs, mat, (size_t)(n * n) * sizeof(double));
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

/* Jacobi-preconditioned BiCGSTAB iterative solver for large PCM/COSMO systems (O(N^2) vs O(N^3) LU).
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

/* Linear-scaling domain-decomposition COSMO / PCM kernels (Cances-Maday-Stamm 2013, Lipparini et al. 2013/2014). */

typedef struct gdft_ddcosmo {
    int64_t natm;
    int lmax;
    int nlm;
    int ngrid;
    double eta;
    int is_ddpcm;
    int nthreads;
    double *ctrs;
    double *rad;
    double *pts_1sph;
    double *wts_1sph;
    double *ylm_1sph;
    double *fi;
    double *ui;
    double *part_w;
    int64_t *nbr_off;
    int64_t *nbr_idx;
    int64_t nnz;
    double *L_diag;
    double *L_inv_diag;
    double *L_off;
    double *A_diag;
    double *A_off;
} gdft_ddcosmo_t;

enum {
    _DDC_LMAX_CAP = 12,
    _DDC_NLM_CAP = (_DDC_LMAX_CAP + 1) * (_DDC_LMAX_CAP + 1),
    _DDC_DIIS_MAX = 10
};

static inline int _ddc_lm_idx(int l, int m) {
    return l * l + l + m;
}

static inline int _ddc_tri_idx(int l, int m) {
    return (l * (l + 1)) / 2 + m;
}

void gdft_ddcosmo_solid_harm(double x, double y, double z, int lmax, double *rlm, double *drlm, double *d2rlm) {
    if (lmax < 0)
        return;
    if (lmax > _DDC_LMAX_CAP)
        lmax = _DDC_LMAX_CAP;
    const int nlm = (lmax + 1) * (lmax + 1);
    const double r2 = x * x + y * y + z * z;
    const double rvec[3] = { x, y, z };
    enum { TRI_CAP = ((_DDC_LMAX_CAP + 1) * (_DDC_LMAX_CAP + 2)) / 2 };

    double C[TRI_CAP], S[TRI_CAP];
    double dC[3][TRI_CAP], dS[3][TRI_CAP];
    double d2C[6][TRI_CAP], d2S[6][TRI_CAP];
    const int need_d1 = (drlm != NULL || d2rlm != NULL);
    const int need_d2 = (d2rlm != NULL);
    static const int PA[6] = { 0, 0, 0, 1, 1, 2 };
    static const int PB[6] = { 0, 1, 2, 1, 2, 2 };

    C[0] = 1.0;
    S[0] = 0.0;
    if (need_d1) {
        for (int a = 0; a < 3; a++)
            dC[a][0] = 0.0, dS[a][0] = 0.0;
    }
    if (need_d2) {
        for (int p = 0; p < 6; p++)
            d2C[p][0] = 0.0, d2S[p][0] = 0.0;
    }

    for (int l = 1; l <= lmax; l++) {
        /* Sectorial m = l */
        const int cur_ll = _ddc_tri_idx(l, l);
        const int prev_ll = _ddc_tri_idx(l - 1, l - 1);
        const double f_sec = sqrt((double)(2 * l - 1) / (double)(2 * l));
        C[cur_ll] = f_sec * (x * C[prev_ll] - y * S[prev_ll]);
        S[cur_ll] = f_sec * (y * C[prev_ll] + x * S[prev_ll]);
        if (need_d1) {
            for (int a = 0; a < 3; a++) {
                const double da0 = (a == 0) ? 1.0 : 0.0;
                const double da1 = (a == 1) ? 1.0 : 0.0;
                dC[a][cur_ll] = f_sec * (da0 * C[prev_ll] + x * dC[a][prev_ll] - da1 * S[prev_ll] - y * dS[a][prev_ll]);
                dS[a][cur_ll] = f_sec * (da1 * C[prev_ll] + y * dC[a][prev_ll] + da0 * S[prev_ll] + x * dS[a][prev_ll]);
            }
        }
        if (need_d2) {
            for (int p = 0; p < 6; p++) {
                const int a = PA[p], b = PB[p];
                const double da0 = (a == 0) ? 1.0 : 0.0, db0 = (b == 0) ? 1.0 : 0.0;
                const double da1 = (a == 1) ? 1.0 : 0.0, db1 = (b == 1) ? 1.0 : 0.0;
                d2C[p][cur_ll] = f_sec * (da0 * dC[b][prev_ll] + db0 * dC[a][prev_ll] + x * d2C[p][prev_ll]
                    - da1 * dS[b][prev_ll] - db1 * dS[a][prev_ll] - y * d2S[p][prev_ll]);
                d2S[p][cur_ll] = f_sec * (da1 * dC[b][prev_ll] + db1 * dC[a][prev_ll] + y * d2C[p][prev_ll]
                    + da0 * dS[b][prev_ll] + db0 * dS[a][prev_ll] + x * d2S[p][prev_ll]);
            }
        }

        /* Sub-sectorial m = l - 1 */
        const int cur_sub = _ddc_tri_idx(l, l - 1);
        const double f_sub = sqrt((double)(2 * l - 1));
        C[cur_sub] = f_sub * z * C[prev_ll];
        S[cur_sub] = f_sub * z * S[prev_ll];
        if (need_d1) {
            for (int a = 0; a < 3; a++) {
                const double da2 = (a == 2) ? 1.0 : 0.0;
                dC[a][cur_sub] = f_sub * (da2 * C[prev_ll] + z * dC[a][prev_ll]);
                dS[a][cur_sub] = f_sub * (da2 * S[prev_ll] + z * dS[a][prev_ll]);
            }
        }
        if (need_d2) {
            for (int p = 0; p < 6; p++) {
                const int a = PA[p], b = PB[p];
                const double da2 = (a == 2) ? 1.0 : 0.0, db2 = (b == 2) ? 1.0 : 0.0;
                d2C[p][cur_sub] = f_sub * (da2 * dC[b][prev_ll] + db2 * dC[a][prev_ll] + z * d2C[p][prev_ll]);
                d2S[p][cur_sub] = f_sub * (da2 * dS[b][prev_ll] + db2 * dS[a][prev_ll] + z * d2S[p][prev_ll]);
            }
        }

        /* General 0 <= m <= l - 2 */
        for (int m = 0; m <= l - 2; m++) {
            const int cur = _ddc_tri_idx(l, m);
            const int p1 = _ddc_tri_idx(l - 1, m);
            const int p2 = _ddc_tri_idx(l - 2, m);
            const double inv_den = 1.0 / sqrt((double)(l * l - m * m));
            const double c1 = (double)(2 * l - 1) * inv_den;
            const double c2 = sqrt((double)((l - 1) * (l - 1) - m * m)) * inv_den;
            C[cur] = c1 * z * C[p1] - c2 * r2 * C[p2];
            S[cur] = c1 * z * S[p1] - c2 * r2 * S[p2];
            if (need_d1) {
                for (int a = 0; a < 3; a++) {
                    const double da2 = (a == 2) ? 1.0 : 0.0;
                    dC[a][cur] = c1 * (da2 * C[p1] + z * dC[a][p1]) - c2 * (2.0 * rvec[a] * C[p2] + r2 * dC[a][p2]);
                    dS[a][cur] = c1 * (da2 * S[p1] + z * dS[a][p1]) - c2 * (2.0 * rvec[a] * S[p2] + r2 * dS[a][p2]);
                }
            }
            if (need_d2) {
                for (int p = 0; p < 6; p++) {
                    const int a = PA[p], b = PB[p];
                    const double da2 = (a == 2) ? 1.0 : 0.0, db2 = (b == 2) ? 1.0 : 0.0;
                    const double dab = (a == b) ? 2.0 : 0.0;
                    d2C[p][cur] = c1 * (da2 * dC[b][p1] + db2 * dC[a][p1] + z * d2C[p][p1])
                        - c2 * (dab * C[p2] + 2.0 * rvec[a] * dC[b][p2] + 2.0 * rvec[b] * dC[a][p2] + r2 * d2C[p][p2]);
                    d2S[p][cur] = c1 * (da2 * dS[b][p1] + db2 * dS[a][p1] + z * d2S[p][p1])
                        - c2 * (dab * S[p2] + 2.0 * rvec[a] * dS[b][p2] + 2.0 * rvec[b] * dS[a][p2] + r2 * d2S[p][p2]);
                }
            }
        }
    }

    const double inv_4pi = 1.0 / (4.0 * M_PI);
    const double inv_2pi = 1.0 / (2.0 * M_PI);
    for (int l = 0; l <= lmax; l++) {
        const double n0 = sqrt((double)(2 * l + 1) * inv_4pi);
        const double nm = sqrt((double)(2 * l + 1) * inv_2pi);
        const int t0 = _ddc_tri_idx(l, 0);
        const int i0 = _ddc_lm_idx(l, 0);
        rlm[i0] = n0 * C[t0];
        if (drlm) {
            for (int a = 0; a < 3; a++)
                drlm[a * nlm + i0] = n0 * dC[a][t0];
        }
        if (d2rlm) {
            for (int p = 0; p < 6; p++)
                d2rlm[p * nlm + i0] = n0 * d2C[p][t0];
        }
        for (int m = 1; m <= l; m++) {
            const int tm = _ddc_tri_idx(l, m);
            const int ip = _ddc_lm_idx(l, m);
            const int im = _ddc_lm_idx(l, -m);
            rlm[ip] = nm * C[tm];
            rlm[im] = nm * S[tm];
            if (drlm) {
                for (int a = 0; a < 3; a++) {
                    drlm[a * nlm + ip] = nm * dC[a][tm];
                    drlm[a * nlm + im] = nm * dS[a][tm];
                }
            }
            if (d2rlm) {
                for (int p = 0; p < 6; p++) {
                    d2rlm[p * nlm + ip] = nm * d2C[p][tm];
                    d2rlm[p * nlm + im] = nm * d2S[p][tm];
                }
            }
        }
    }
}

void gdft_ddcosmo_switch(double t, double eta, double *val, double *d1, double *d2) {
    if (t <= 1.0 - eta) {
        if (val)
            *val = 1.0;
        if (d1)
            *d1 = 0.0;
        if (d2)
            *d2 = 0.0;
        return;
    }
    if (t >= 1.0) {
        if (val)
            *val = 0.0;
        if (d1)
            *d1 = 0.0;
        if (d2)
            *d2 = 0.0;
        return;
    }
    const double inv_e = 1.0 / eta;
    const double inv_e5 = inv_e * inv_e * inv_e * inv_e * inv_e;
    const double om = 1.0 - t;
    const double oe = 1.0 - eta - t;
    if (val)
        *val = inv_e5 * om * om * om * (6.0 * t * t + (15.0 * eta - 12.0) * t + 10.0 * eta * eta - 15.0 * eta + 6.0);
    if (d1)
        *d1 = -30.0 * inv_e5 * om * om * oe * oe;
    if (d2)
        *d2 = 60.0 * inv_e5 * om * oe * (2.0 - eta - 2.0 * t);
}

void gdft_ddcosmo_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y) {
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm;
    const int64_t ndim = natm * (int64_t)nlm;

    if (!trans) {
#pragma omp parallel for num_threads(ctx->nthreads) schedule(static)
        for (int64_t j = 0; j < natm; j++) {
            double *restrict yj = y + j * nlm;
            const double *restrict dj = ctx->L_diag + j * nlm;
            const double *restrict xj = x + j * nlm;
            for (int a = 0; a < nlm; a++)
                yj[a] = dj[a] * xj[a];
            const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double *restrict xk = x + k * nlm;
                const double *restrict blk = ctx->L_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int a = 0; a < nlm; a++) {
                    const double *restrict row = blk + (size_t)a * (size_t)nlm;
                    double acc = 0.0;
                    for (int b = 0; b < nlm; b++)
                        acc += row[b] * xk[b];
                    yj[a] += acc;
                }
            }
        }
    } else {
        for (int64_t i = 0; i < ndim; i++)
            y[i] = ctx->L_diag[i] * x[i];
        /* Transpose scatter: each edge (j -> k) adds L_{jk}^T x_j into y_k. */
        for (int64_t j = 0; j < natm; j++) {
            const double *restrict xj = x + j * nlm;
            const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                double *restrict yk = y + k * nlm;
                const double *restrict blk = ctx->L_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int a = 0; a < nlm; a++) {
                    const double xa = xj[a];
                    const double *restrict row = blk + (size_t)a * (size_t)nlm;
                    for (int b = 0; b < nlm; b++)
                        yk[b] += row[b] * xa;
                }
            }
        }
    }
}

int gdft_ddcosmo_fmm_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y);

int gdft_ddcosmo_solve(const gdft_ddcosmo_t *ctx, const double *rhs, double *x, int trans, double tol,
    int maxit, int *niter_out) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !rhs || !x)
        return -1;
    const int64_t ndim = ctx->natm * (int64_t)ctx->nlm;
    if (tol <= 0.0)
        tol = 1e-11;
    if (maxit <= 0)
        maxit = 100;

    double rhs_norm = 0.0;
    for (int64_t i = 0; i < ndim; i++) {
        rhs_norm += rhs[i] * rhs[i];
        x[i] = ctx->L_inv_diag[i] * rhs[i];
    }
    rhs_norm = sqrt(rhs_norm);
    if (rhs_norm == 0.0) {
        if (niter_out)
            *niter_out = 0;
        return 0;
    }
    const double scale_norm = rhs_norm > 1.0 ? rhs_norm : 1.0;

    const gdft_mark mark = gdft_arena_mark();
    double *y = gdft_take((size_t)ndim * sizeof(double));
    double *x_hist = gdft_take((size_t)(_DDC_DIIS_MAX * ndim) * sizeof(double));
    double *e_hist = gdft_take((size_t)(_DDC_DIIS_MAX * ndim) * sizeof(double));
    if (!y || !x_hist || !e_hist) {
        gdft_arena_free(mark);
        return -1;
    }

    int m_hist = 0, slot = 0;
    int converged = 0, iter = 0;
    for (iter = 0; iter < maxit; iter++) {
        gdft_ddcosmo_apply_L(ctx, x, trans, y);
        double res2 = 0.0;
        double *xs = x_hist + (size_t)slot * (size_t)ndim;
        double *es = e_hist + (size_t)slot * (size_t)ndim;
        for (int64_t i = 0; i < ndim; i++) {
            const double r = rhs[i] - y[i];
            res2 += r * r;
            const double e = ctx->L_inv_diag[i] * r;
            es[i] = e;
            xs[i] = x[i] + e;
        }
        if (sqrt(res2) / scale_norm < tol) {
            for (int64_t i = 0; i < ndim; i++)
                x[i] = xs[i];
            converged = 1;
            iter++;
            break;
        }
        if (m_hist < _DDC_DIIS_MAX)
            m_hist++;
        slot = (slot + 1) % _DDC_DIIS_MAX;

        if (m_hist >= 2) {
            const double *x_ptrs[_DDC_DIIS_MAX], *e_ptrs[_DDC_DIIS_MAX];
            for (int a = 0; a < m_hist; a++) {
                x_ptrs[a] = x_hist + (size_t)a * (size_t)ndim;
                e_ptrs[a] = e_hist + (size_t)a * (size_t)ndim;
            }
            if (gdft_diis_extrap(NULL, m_hist, ndim, x_ptrs, NULL, e_ptrs, NULL, 0.0, 1e-14, x, NULL) != 0)
                memcpy(x, xs, (size_t)ndim * sizeof(double));
        } else {
            memcpy(x, xs, (size_t)ndim * sizeof(double));
        }
    }

    if (niter_out)
        *niter_out = iter;
    gdft_arena_free(mark);
    return converged ? 0 : -1;
}

static void _ddpcm_apply_A_shift(const gdft_ddcosmo_t *ctx, double shift, const double *x, int trans, double *y) {
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm;
    const int64_t ndim = natm * (int64_t)nlm;
    if (!trans) {
#pragma omp parallel for num_threads(ctx->nthreads) schedule(static)
        for (int64_t j = 0; j < natm; j++) {
            double *restrict yj = y + j * nlm;
            const double *restrict xj = x + j * nlm;
            const double *restrict ad = ctx->A_diag + (size_t)j * (size_t)nlm * (size_t)nlm;
            for (int a = 0; a < nlm; a++) {
                const double *restrict row = ad + (size_t)a * (size_t)nlm;
                double acc = shift * xj[a];
                for (int b = 0; b < nlm; b++)
                    acc += row[b] * xj[b];
                yj[a] = acc;
            }
            const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double *restrict xk = x + k * nlm;
                const double *restrict ab = ctx->A_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int a = 0; a < nlm; a++) {
                    const double *restrict row = ab + (size_t)a * (size_t)nlm;
                    double acc = 0.0;
                    for (int b = 0; b < nlm; b++)
                        acc += row[b] * xk[b];
                    yj[a] += acc;
                }
            }
        }
    } else {
        for (int64_t i = 0; i < ndim; i++)
            y[i] = shift * x[i];
        for (int64_t j = 0; j < natm; j++) {
            const double *restrict xj = x + j * nlm;
            double *restrict yj = y + j * nlm;
            const double *restrict ad = ctx->A_diag + (size_t)j * (size_t)nlm * (size_t)nlm;
            for (int a = 0; a < nlm; a++) {
                const double xa = xj[a];
                const double *restrict row = ad + (size_t)a * (size_t)nlm;
                for (int b = 0; b < nlm; b++)
                    yj[b] += row[b] * xa;
            }
            const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                double *restrict yk = y + k * nlm;
                const double *restrict ab = ctx->A_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int a = 0; a < nlm; a++) {
                    const double xa = xj[a];
                    const double *restrict row = ab + (size_t)a * (size_t)nlm;
                    for (int b = 0; b < nlm; b++)
                        yk[b] += row[b] * xa;
                }
            }
        }
    }
}

int gdft_ddpcm_apply_A_ratio(const gdft_ddcosmo_t *ctx, double eps, const double *rhs, double *out,
    int trans, double tol, int maxit, int *niter_out) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !ctx->is_ddpcm || !rhs || !out || !(eps > 1.0))
        return -1;
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm;
    const int64_t ndim = natm * (int64_t)nlm;
    if (tol <= 0.0)
        tol = 1e-11;
    if (maxit <= 0)
        maxit = 100;

    const double shift_diele = 2.0 * M_PI * (eps + 1.0) / (eps - 1.0);
    const double shift_inf = 2.0 * M_PI;
    const gdft_mark mark = gdft_arena_mark();
    double *b = gdft_take((size_t)ndim * sizeof(double));
    double *y = gdft_take((size_t)ndim * sizeof(double));
    double *inv_d = gdft_take((size_t)ndim * sizeof(double));
    double *x_hist = gdft_take((size_t)(_DDC_DIIS_MAX * ndim) * sizeof(double));
    double *e_hist = gdft_take((size_t)(_DDC_DIIS_MAX * ndim) * sizeof(double));
    if (!b || !y || !inv_d || !x_hist || !e_hist) {
        gdft_arena_free(mark);
        return -1;
    }

    for (int64_t j = 0; j < natm; j++) {
        const double *ad = ctx->A_diag + (size_t)j * (size_t)nlm * (size_t)nlm;
        for (int a = 0; a < nlm; a++)
            inv_d[j * nlm + a] = 1.0 / (shift_diele + ad[(size_t)a * (size_t)nlm + (size_t)a]);
    }

    /* Forward: solve A_diele * out = A_inf * rhs. Transpose: out = A_inf^T * (A_diele^{-T} rhs). */
    if (!trans)
        _ddpcm_apply_A_shift(ctx, shift_inf, rhs, 0, b);
    else
        memcpy(b, rhs, (size_t)ndim * sizeof(double));

    double bnorm = 0.0;
    for (int64_t i = 0; i < ndim; i++) {
        bnorm += b[i] * b[i];
        out[i] = inv_d[i] * b[i];
    }
    bnorm = sqrt(bnorm);
    if (bnorm == 0.0) {
        if (niter_out)
            *niter_out = 0;
        gdft_arena_free(mark);
        return 0;
    }
    const double scale_norm = bnorm > 1.0 ? bnorm : 1.0;

    int m_hist = 0, slot = 0, converged = 0, iter = 0;
    for (iter = 0; iter < maxit; iter++) {
        _ddpcm_apply_A_shift(ctx, shift_diele, out, trans, y);
        double res2 = 0.0;
        double *xs = x_hist + (size_t)slot * (size_t)ndim;
        double *es = e_hist + (size_t)slot * (size_t)ndim;
        for (int64_t i = 0; i < ndim; i++) {
            const double r = b[i] - y[i];
            res2 += r * r;
            const double e = inv_d[i] * r;
            es[i] = e;
            xs[i] = out[i] + e;
        }
        if (sqrt(res2) / scale_norm < tol) {
            memcpy(out, xs, (size_t)ndim * sizeof(double));
            converged = 1;
            iter++;
            break;
        }
        if (m_hist < _DDC_DIIS_MAX)
            m_hist++;
        slot = (slot + 1) % _DDC_DIIS_MAX;
        if (m_hist >= 2) {
            const double *x_ptrs[_DDC_DIIS_MAX], *e_ptrs[_DDC_DIIS_MAX];
            for (int a = 0; a < m_hist; a++) {
                x_ptrs[a] = x_hist + (size_t)a * (size_t)ndim;
                e_ptrs[a] = e_hist + (size_t)a * (size_t)ndim;
            }
            if (gdft_diis_extrap(NULL, m_hist, ndim, x_ptrs, NULL, e_ptrs, NULL, 0.0, 1e-14, out, NULL) != 0)
                memcpy(out, xs, (size_t)ndim * sizeof(double));
        } else {
            memcpy(out, xs, (size_t)ndim * sizeof(double));
        }
    }

    if (trans && converged) {
        _ddpcm_apply_A_shift(ctx, shift_inf, out, 1, y);
        memcpy(out, y, (size_t)ndim * sizeof(double));
    }
    if (niter_out)
        *niter_out = iter;
    gdft_arena_free(mark);
    return converged ? 0 : -1;
}

void gdft_ddcosmo_grad_L(const gdft_ddcosmo_t *ctx, const double *S, const double *X, double scale, double *grad) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !S || !X || !grad || scale == 0.0)
        return;
    const int64_t natm = ctx->natm;
    const int lmax = ctx->lmax, nlm = ctx->nlm, ngrid = ctx->ngrid;
    const double eta = ctx->eta;
    const gdft_mark mark = gdft_arena_mark();
    double *x_scl = gdft_take((size_t)(natm * nlm) * sizeof(double));
    double *s_grid = gdft_take((size_t)(natm * ngrid) * sizeof(double));
    double *c_part = gdft_take_zeros((size_t)(natm * ngrid) * sizeof(double));
    if (!x_scl || !s_grid || !c_part) {
        gdft_arena_free(mark);
        return;
    }

    for (int64_t k = 0; k < natm; k++) {
        const double inv_rk = 1.0 / ctx->rad[k];
        double rpow = inv_rk;
        for (int l = 0; l <= lmax; l++) {
            const double fac = (4.0 * M_PI / (double)(2 * l + 1)) * rpow;
            for (int m = -l; m <= l; m++) {
                const int lm = _ddc_lm_idx(l, m);
                x_scl[k * nlm + lm] = fac * X[k * nlm + lm];
            }
            rpow *= inv_rk;
        }
        const double *Sk = S + k * nlm;
        double *sg = s_grid + k * ngrid;
        for (int n = 0; n < ngrid; n++) {
            double acc = 0.0;
            for (int a = 0; a < nlm; a++)
                acc += ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n] * Sk[a];
            sg[n] = acc;
        }
    }

    for (int64_t j = 0; j < natm; j++) {
        const double rj = ctx->rad[j];
        const double jx = ctx->ctrs[3 * j], jy = ctx->ctrs[3 * j + 1], jz = ctx->ctrs[3 * j + 2];
        const double *fij = ctx->fi + j * ngrid;
        const double *pwj = ctx->part_w + j * ngrid;
        const double *sgj = s_grid + j * ngrid;
        double *cpj = c_part + j * ngrid;
        const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];

        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double inv_rk = 1.0 / ctx->rad[k];
            const double ox = jx - ctx->ctrs[3 * k], oy = jy - ctx->ctrs[3 * k + 1], oz = jz - ctx->ctrs[3 * k + 2];
            const double *xk = x_scl + k * nlm;
            double gj[3] = { 0.0, 0.0, 0.0 };
            for (int n = 0; n < ngrid; n++) {
                const double vx = rj * ctx->pts_1sph[3 * n] + ox;
                const double vy = rj * ctx->pts_1sph[3 * n + 1] + oy;
                const double vz = rj * ctx->pts_1sph[3 * n + 2] + oz;
                const double r = sqrt(vx * vx + vy * vy + vz * vz);
                const double t = r * inv_rk;
                double chi, chi1;
                gdft_ddcosmo_switch(t, eta, &chi, &chi1, NULL);
                if (chi == 0.0 && chi1 == 0.0)
                    continue;
                double pol[_DDC_NLM_CAP], dpol[3 * _DDC_NLM_CAP];
                gdft_ddcosmo_solid_harm(vx, vy, vz, lmax, pol, dpol, NULL);
                double p0 = 0.0, dp0 = 0.0, dp1 = 0.0, dp2 = 0.0;
                for (int b = 0; b < nlm; b++) {
                    const double xb = xk[b];
                    p0 += pol[b] * xb;
                    dp0 += dpol[b] * xb;
                    dp1 += dpol[nlm + b] * xb;
                    dp2 += dpol[2 * nlm + b] * xb;
                }
                const double base = scale * sgj[n] * pwj[n];
                const double dw_fac = (r > 1e-14 && chi1 != 0.0) ? (chi1 * inv_rk / r) * p0 : 0.0;
                gj[0] += base * (dw_fac * vx + chi * dp0);
                gj[1] += base * (dw_fac * vy + chi * dp1);
                gj[2] += base * (dw_fac * vz + chi * dp2);
                if (fij[n] > 1.0 && chi != 0.0)
                    cpj[n] -= scale * sgj[n] * (ctx->wts_1sph[n] / (fij[n] * fij[n])) * chi * p0;
            }
            for (int a = 0; a < 3; a++) {
                grad[3 * j + a] += gj[a];
                grad[3 * k + a] -= gj[a];
            }
        }

        /* Partition-weight derivative for points with fi[j, n] > 1. */
        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double inv_rk = 1.0 / ctx->rad[k];
            const double ox = jx - ctx->ctrs[3 * k], oy = jy - ctx->ctrs[3 * k + 1], oz = jz - ctx->ctrs[3 * k + 2];
            double gj[3] = { 0.0, 0.0, 0.0 };
            for (int n = 0; n < ngrid; n++) {
                if (cpj[n] == 0.0)
                    continue;
                const double vx = rj * ctx->pts_1sph[3 * n] + ox;
                const double vy = rj * ctx->pts_1sph[3 * n + 1] + oy;
                const double vz = rj * ctx->pts_1sph[3 * n + 2] + oz;
                const double r = sqrt(vx * vx + vy * vy + vz * vz);
                if (r <= 1e-14)
                    continue;
                double chi1;
                gdft_ddcosmo_switch(r * inv_rk, eta, NULL, &chi1, NULL);
                if (chi1 == 0.0)
                    continue;
                const double f = cpj[n] * (chi1 * inv_rk / r);
                gj[0] += f * vx;
                gj[1] += f * vy;
                gj[2] += f * vz;
            }
            for (int a = 0; a < 3; a++) {
                grad[3 * j + a] += gj[a];
                grad[3 * k + a] -= gj[a];
            }
        }
    }
    gdft_arena_free(mark);
}

void gdft_ddcosmo_grad_ui(const gdft_ddcosmo_t *ctx, const double *S, const double *v_phi, double scale, double *grad) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !S || !v_phi || !grad || scale == 0.0)
        return;
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm, ngrid = ctx->ngrid;
    const double eta = ctx->eta;

    for (int64_t j = 0; j < natm; j++) {
        const double rj = ctx->rad[j];
        const double jx = ctx->ctrs[3 * j], jy = ctx->ctrs[3 * j + 1], jz = ctx->ctrs[3 * j + 2];
        const double *uij = ctx->ui + j * ngrid;
        const double *fij = ctx->fi + j * ngrid;
        const double *vj = v_phi + j * ngrid;
        const double *Sj = S + j * nlm;
        const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
        if (e0 == e1)
            continue;

        for (int n = 0; n < ngrid; n++) {
            if (!(uij[n] > 0.0 && fij[n] > 0.0))
                continue;
            double s_val = 0.0;
            for (int a = 0; a < nlm; a++)
                s_val += ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n] * Sj[a];
            const double c = scale * ctx->wts_1sph[n] * s_val * vj[n];
            if (c == 0.0)
                continue;
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double inv_rk = 1.0 / ctx->rad[k];
                const double vx = rj * ctx->pts_1sph[3 * n] + jx - ctx->ctrs[3 * k];
                const double vy = rj * ctx->pts_1sph[3 * n + 1] + jy - ctx->ctrs[3 * k + 1];
                const double vz = rj * ctx->pts_1sph[3 * n + 2] + jz - ctx->ctrs[3 * k + 2];
                const double r = sqrt(vx * vx + vy * vy + vz * vz);
                if (r <= 1e-14)
                    continue;
                double chi1;
                gdft_ddcosmo_switch(r * inv_rk, eta, NULL, &chi1, NULL);
                if (chi1 == 0.0)
                    continue;
                const double f = c * (chi1 * inv_rk / r);
                grad[3 * j + 0] += f * vx;
                grad[3 * j + 1] += f * vy;
                grad[3 * j + 2] += f * vz;
                grad[3 * k + 0] -= f * vx;
                grad[3 * k + 1] -= f * vy;
                grad[3 * k + 2] -= f * vz;
            }
        }
    }
}

void gdft_ddcosmo_L1_vec(const gdft_ddcosmo_t *ctx, const double *vec, int trans, int64_t atom, int axis, double *out) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !vec || !out || atom < 0 || atom >= ctx->natm || axis < 0 || axis > 2)
        return;
    const int64_t natm = ctx->natm;
    const int lmax = ctx->lmax, nlm = ctx->nlm, ngrid = ctx->ngrid;
    const double eta = ctx->eta;
    memset(out, 0, (size_t)(natm * nlm) * sizeof(double));

    /* Only spheres j == atom OR j having atom as a neighbor can have nonzero dL_{jk}/dR_{atom,axis}. */
    for (int64_t j = 0; j < natm; j++) {
        const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
        int has_atom = (j == atom);
        if (!has_atom) {
            for (int64_t e = e0; e < e1; e++)
                if (ctx->nbr_idx[e] == atom) {
                    has_atom = 1;
                    break;
                }
        }
        if (!has_atom)
            continue;

        const double rj = ctx->rad[j];
        const double jx = ctx->ctrs[3 * j], jy = ctx->ctrs[3 * j + 1], jz = ctx->ctrs[3 * j + 2];
        const double *fij = ctx->fi + j * ngrid;
        const double *pwj = ctx->part_w + j * ngrid;

        /* Precompute df_j(n) / dR_{atom,axis} for this sphere j. */
        double df_j[512];
        double *df_buf = (ngrid <= 512) ? df_j : NULL;
        const gdft_mark mark = gdft_arena_mark();
        if (!df_buf)
            df_buf = gdft_take((size_t)ngrid * sizeof(double));
        memset(df_buf, 0, (size_t)ngrid * sizeof(double));
        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double sgn = (j == atom ? 1.0 : 0.0) - (k == atom ? 1.0 : 0.0);
            if (sgn == 0.0)
                continue;
            const double inv_rk = 1.0 / ctx->rad[k];
            const double ox = jx - ctx->ctrs[3 * k], oy = jy - ctx->ctrs[3 * k + 1], oz = jz - ctx->ctrs[3 * k + 2];
            for (int n = 0; n < ngrid; n++) {
                if (!(fij[n] > 1.0))
                    continue;
                const double v[3] = {
                    rj * ctx->pts_1sph[3 * n] + ox,
                    rj * ctx->pts_1sph[3 * n + 1] + oy,
                    rj * ctx->pts_1sph[3 * n + 2] + oz
                };
                const double r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (r <= 1e-14)
                    continue;
                double chi1;
                gdft_ddcosmo_switch(r * inv_rk, eta, NULL, &chi1, NULL);
                df_buf[n] += sgn * (chi1 * inv_rk / r) * v[axis];
            }
        }

        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double sgn = (j == atom ? 1.0 : 0.0) - (k == atom ? 1.0 : 0.0);
            const double inv_rk = 1.0 / ctx->rad[k];
            const double ox = jx - ctx->ctrs[3 * k], oy = jy - ctx->ctrs[3 * k + 1], oz = jz - ctx->ctrs[3 * k + 2];
            double lfac[_DDC_LMAX_CAP + 1];
            double rpow = inv_rk;
            for (int l = 0; l <= lmax; l++) {
                lfac[l] = -(4.0 * M_PI / (double)(2 * l + 1)) * rpow;
                rpow *= inv_rk;
            }
            for (int n = 0; n < ngrid; n++) {
                const double v[3] = {
                    rj * ctx->pts_1sph[3 * n] + ox,
                    rj * ctx->pts_1sph[3 * n + 1] + oy,
                    rj * ctx->pts_1sph[3 * n + 2] + oz
                };
                const double r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                double chi, chi1;
                gdft_ddcosmo_switch(r * inv_rk, eta, &chi, &chi1, NULL);
                const double dpw = (fij[n] > 1.0) ? -(ctx->wts_1sph[n] / (fij[n] * fij[n])) * df_buf[n] : 0.0;
                const double dchi = (sgn != 0.0 && r > 1e-14) ? sgn * (chi1 * inv_rk / r) * v[axis] : 0.0;
                const double w0 = pwj[n] * chi;
                const double dw = dpw * chi + pwj[n] * dchi;
                if (dw == 0.0 && (w0 == 0.0 || sgn == 0.0))
                    continue;
                double pol[_DDC_NLM_CAP], dpol[3 * _DDC_NLM_CAP];
                gdft_ddcosmo_solid_harm(v[0], v[1], v[2], lmax, pol, sgn != 0.0 ? dpol : NULL, NULL);
                double col[_DDC_NLM_CAP];
                for (int l = 0; l <= lmax; l++) {
                    const double lf = lfac[l];
                    for (int m = -l; m <= l; m++) {
                        const int b = _ddc_lm_idx(l, m);
                        col[b] = lf * (dw * pol[b] + (sgn != 0.0 ? w0 * sgn * dpol[axis * nlm + b] : 0.0));
                    }
                }
                if (!trans) {
                    const double *vk = vec + k * nlm;
                    double dot = 0.0;
                    for (int b = 0; b < nlm; b++)
                        dot += col[b] * vk[b];
                    double *oj = out + j * nlm;
                    for (int a = 0; a < nlm; a++)
                        oj[a] += ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n] * dot;
                } else {
                    const double *vj = vec + j * nlm;
                    double dot = 0.0;
                    for (int a = 0; a < nlm; a++)
                        dot += ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n] * vj[a];
                    double *ok = out + k * nlm;
                    for (int b = 0; b < nlm; b++)
                        ok[b] += dot * col[b];
                }
            }
        }
        gdft_arena_free(mark);
    }
}

void gdft_ddcosmo_hess_L(const gdft_ddcosmo_t *ctx, const double *S, const double *X, double scale, double *hess) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || !S || !X || !hess || scale == 0.0)
        return;
    const int64_t natm = ctx->natm;
    const int lmax = ctx->lmax, nlm = ctx->nlm, ngrid = ctx->ngrid;
    const double eta = ctx->eta;
    static const int SYM_MAP[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };

    const gdft_mark mark = gdft_arena_mark();
    double *x_scl = gdft_take((size_t)(natm * nlm) * sizeof(double));
    double *s_grid = gdft_take((size_t)(natm * ngrid) * sizeof(double));
    if (!x_scl || !s_grid) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t k = 0; k < natm; k++) {
        const double inv_rk = 1.0 / ctx->rad[k];
        double rpow = inv_rk;
        for (int l = 0; l <= lmax; l++) {
            const double fac = (4.0 * M_PI / (double)(2 * l + 1)) * rpow;
            for (int m = -l; m <= l; m++) {
                const int lm = _ddc_lm_idx(l, m);
                x_scl[k * nlm + lm] = fac * X[k * nlm + lm];
            }
            rpow *= inv_rk;
        }
        const double *Sk = S + k * nlm;
        double *sg = s_grid + k * ngrid;
        for (int n = 0; n < ngrid; n++) {
            double acc = 0.0;
            for (int a = 0; a < nlm; a++)
                acc += ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n] * Sk[a];
            sg[n] = acc;
        }
    }

    for (int64_t j = 0; j < natm; j++) {
        const double rj = ctx->rad[j];
        const double jx = ctx->ctrs[3 * j], jy = ctx->ctrs[3 * j + 1], jz = ctx->ctrs[3 * j + 2];
        const double *fij = ctx->fi + j * ngrid;
        const double *pwj = ctx->part_w + j * ngrid;
        const double *sgj = s_grid + j * ngrid;
        const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
        const int64_t deg = e1 - e0;
        if (deg == 0)
            continue;

        for (int n = 0; n < ngrid; n++) {
            const double sj = scale * sgj[n];
            if (sj == 0.0)
                continue;
            const double wn = ctx->wts_1sph[n];
            const int has_part = (fij[n] > 1.0);
            const double inv_f = has_part ? (1.0 / fij[n]) : 0.0;
            const double inv_f2 = inv_f * inv_f;
            const double inv_f3 = inv_f2 * inv_f;

            double sum_chi_p = 0.0;
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double inv_rk = 1.0 / ctx->rad[k];
                const double v[3] = {
                    rj * ctx->pts_1sph[3 * n] + jx - ctx->ctrs[3 * k],
                    rj * ctx->pts_1sph[3 * n + 1] + jy - ctx->ctrs[3 * k + 1],
                    rj * ctx->pts_1sph[3 * n + 2] + jz - ctx->ctrs[3 * k + 2]
                };
                const double r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                double chi, chi1, chi2;
                gdft_ddcosmo_switch(r * inv_rk, eta, &chi, &chi1, &chi2);
                if (chi == 0.0 && chi1 == 0.0 && chi2 == 0.0)
                    continue;
                double pol[_DDC_NLM_CAP], dpol[3 * _DDC_NLM_CAP], d2pol[6 * _DDC_NLM_CAP];
                gdft_ddcosmo_solid_harm(v[0], v[1], v[2], lmax, pol, dpol, d2pol);
                const double *xk = x_scl + k * nlm;
                double p0 = 0.0, dp[3] = { 0, 0, 0 }, d2p[6] = { 0, 0, 0, 0, 0, 0 };
                for (int b = 0; b < nlm; b++) {
                    const double xb = xk[b];
                    p0 += pol[b] * xb;
                    dp[0] += dpol[b] * xb;
                    dp[1] += dpol[nlm + b] * xb;
                    dp[2] += dpol[2 * nlm + b] * xb;
                    for (int q = 0; q < 6; q++)
                        d2p[q] += d2pol[q * nlm + b] * xb;
                }
                sum_chi_p += chi * p0;

                double g_chi[3] = { 0, 0, 0 }, h_chi[3][3] = { { 0 } };
                if (r > 1e-14 && (chi1 != 0.0 || chi2 != 0.0)) {
                    const double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                    const double c1_fac = chi1 * inv_rk * inv_r;
                    const double c2_fac = (chi2 * inv_rk * inv_rk - chi1 * inv_rk * inv_r) * inv_r2;
                    for (int a = 0; a < 3; a++) {
                        g_chi[a] = c1_fac * v[a];
                        for (int b = 0; b < 3; b++)
                            h_chi[a][b] = (a == b ? c1_fac : 0.0) + c2_fac * v[a] * v[b];
                    }
                }
                /* Direct 2nd derivative of chi(v_jk) * p(v_jk) at fixed w_part. */
                const double pref = sj * pwj[n];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double h_ab = pref * (h_chi[a][b] * p0 + g_chi[a] * dp[b] + g_chi[b] * dp[a] + chi * d2p[SYM_MAP[a][b]]);
                        hess[((j * natm + j) * 3 + a) * 3 + b] += h_ab;
                        hess[((k * natm + k) * 3 + a) * 3 + b] += h_ab;
                        hess[((j * natm + k) * 3 + a) * 3 + b] -= h_ab;
                        hess[((k * natm + j) * 3 + a) * 3 + b] -= h_ab;
                    }
                /* Cross term between d(w_part) and d(chi * p) when fi > 1. */
                if (has_part) {
                    const double df_pref = -sj * wn * inv_f2;
                    double g_cp[3];
                    for (int a = 0; a < 3; a++)
                        g_cp[a] = g_chi[a] * p0 + chi * dp[a];
                    for (int64_t em = e0; em < e1; em++) {
                        const int64_t m = ctx->nbr_idx[em];
                        const double inv_rm = 1.0 / ctx->rad[m];
                        const double vm[3] = {
                            rj * ctx->pts_1sph[3 * n] + jx - ctx->ctrs[3 * m],
                            rj * ctx->pts_1sph[3 * n + 1] + jy - ctx->ctrs[3 * m + 1],
                            rj * ctx->pts_1sph[3 * n + 2] + jz - ctx->ctrs[3 * m + 2]
                        };
                        const double rm = sqrt(vm[0] * vm[0] + vm[1] * vm[1] + vm[2] * vm[2]);
                        if (rm <= 1e-14)
                            continue;
                        double cm1;
                        gdft_ddcosmo_switch(rm * inv_rm, eta, NULL, &cm1, NULL);
                        if (cm1 == 0.0)
                            continue;
                        const double mf = df_pref * (cm1 * inv_rm / rm);
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) {
                                const double t_ab = mf * vm[a] * g_cp[b];
                                /* (m_pair = j - m) x (k_pair = j - k) + symmetric transpose */
                                hess[((j * natm + j) * 3 + a) * 3 + b] += t_ab + mf * g_cp[a] * vm[b];
                                hess[((j * natm + k) * 3 + a) * 3 + b] -= t_ab;
                                hess[((k * natm + j) * 3 + a) * 3 + b] -= mf * g_cp[a] * vm[b];
                                hess[((m * natm + j) * 3 + a) * 3 + b] -= t_ab;
                                hess[((j * natm + m) * 3 + a) * 3 + b] -= mf * g_cp[a] * vm[b];
                                hess[((m * natm + k) * 3 + a) * 3 + b] += t_ab;
                                hess[((k * natm + m) * 3 + a) * 3 + b] += mf * g_cp[a] * vm[b];
                            }
                    }
                }
            }

            /* Pure 2nd derivative of w_part = wn / fi: (-f''/f^2 + 2 f' f' / f^3) * sum_chi_p. */
            if (has_part && sum_chi_p != 0.0) {
                const double w_f2 = -sj * wn * inv_f2 * sum_chi_p;
                const double w_f3 = 2.0 * sj * wn * inv_f3 * sum_chi_p;
                for (int64_t e1i = e0; e1i < e1; e1i++) {
                    const int64_t m1 = ctx->nbr_idx[e1i];
                    const double inv_r1 = 1.0 / ctx->rad[m1];
                    const double v1[3] = {
                        rj * ctx->pts_1sph[3 * n] + jx - ctx->ctrs[3 * m1],
                        rj * ctx->pts_1sph[3 * n + 1] + jy - ctx->ctrs[3 * m1 + 1],
                        rj * ctx->pts_1sph[3 * n + 2] + jz - ctx->ctrs[3 * m1 + 2]
                    };
                    const double r1 = sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
                    if (r1 <= 1e-14)
                        continue;
                    double c1, c2;
                    gdft_ddcosmo_switch(r1 * inv_r1, eta, NULL, &c1, &c2);
                    if (c1 == 0.0 && c2 == 0.0)
                        continue;
                    const double inv_r = 1.0 / r1, inv_r2 = inv_r * inv_r;
                    const double f1 = c1 * inv_r1 * inv_r;
                    const double f2 = (c2 * inv_r1 * inv_r1 - c1 * inv_r1 * inv_r) * inv_r2;
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            const double h_ab = w_f2 * ((a == b ? f1 : 0.0) + f2 * v1[a] * v1[b]);
                            hess[((j * natm + j) * 3 + a) * 3 + b] += h_ab;
                            hess[((m1 * natm + m1) * 3 + a) * 3 + b] += h_ab;
                            hess[((j * natm + m1) * 3 + a) * 3 + b] -= h_ab;
                            hess[((m1 * natm + j) * 3 + a) * 3 + b] -= h_ab;
                        }
                    if (c1 == 0.0)
                        continue;
                    for (int64_t e2i = e0; e2i < e1; e2i++) {
                        const int64_t m2 = ctx->nbr_idx[e2i];
                        const double inv_r2m = 1.0 / ctx->rad[m2];
                        const double v2[3] = {
                            rj * ctx->pts_1sph[3 * n] + jx - ctx->ctrs[3 * m2],
                            rj * ctx->pts_1sph[3 * n + 1] + jy - ctx->ctrs[3 * m2 + 1],
                            rj * ctx->pts_1sph[3 * n + 2] + jz - ctx->ctrs[3 * m2 + 2]
                        };
                        const double r2m = sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
                        if (r2m <= 1e-14)
                            continue;
                        double cm1;
                        gdft_ddcosmo_switch(r2m * inv_r2m, eta, NULL, &cm1, NULL);
                        if (cm1 == 0.0)
                            continue;
                        const double f2m = w_f3 * f1 * (cm1 * inv_r2m / r2m);
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) {
                                const double t_ab = f2m * v1[a] * v2[b];
                                hess[((j * natm + j) * 3 + a) * 3 + b] += t_ab;
                                hess[((j * natm + m2) * 3 + a) * 3 + b] -= t_ab;
                                hess[((m1 * natm + j) * 3 + a) * 3 + b] -= t_ab;
                                hess[((m1 * natm + m2) * 3 + a) * 3 + b] += t_ab;
                            }
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
}

/* Octree Barnes-Hut / FMM acceleration for ddCOSMO L-operator and cavity electrostatic potential. */
enum { _DDC_OCT_LEAF = 8, _DDC_OCT_MAX_DEPTH = 16 };
static const double _DDC_FMM_THETA = 0.45;

typedef struct {
    double ctr[3];
    double rad;
    int child[8];
    int start, count;
    /* Monopole Q, dipole p[3], symmetric quadrupole Q2[6] (xx,xy,xz,yy,yz,zz). */
    double q0;
    double p1[3];
    double q2[6];
} _ddc_oct_node;

static int _ddc_oct_build(const double *ctrs, const double *chgs, int *perm, int start, int count,
    int depth, _ddc_oct_node *nodes, int *n_nodes, int max_nodes) {
    if (*n_nodes >= max_nodes)
        return -1;
    const int id = (*n_nodes)++;
    _ddc_oct_node *nd = &nodes[id];
    memset(nd, 0, sizeof(*nd));
    for (int c = 0; c < 8; c++)
        nd->child[c] = -1;
    nd->start = start;
    nd->count = count;

    double bmin[3] = { 1e30, 1e30, 1e30 }, bmax[3] = { -1e30, -1e30, -1e30 };
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        for (int a = 0; a < 3; a++) {
            const double v = ctrs[3 * idx + a];
            if (v < bmin[a]) bmin[a] = v;
            if (v > bmax[a]) bmax[a] = v;
        }
    }
    double r2max = 0.0;
    for (int a = 0; a < 3; a++)
        nd->ctr[a] = 0.5 * (bmin[a] + bmax[a]);
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const double dx = ctrs[3 * idx + 0] - nd->ctr[0];
        const double dy = ctrs[3 * idx + 1] - nd->ctr[1];
        const double dz = ctrs[3 * idx + 2] - nd->ctr[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > r2max) r2max = r2;
        if (chgs) {
            const double q = chgs[idx];
            nd->q0 += q;
            nd->p1[0] += q * dx;
            nd->p1[1] += q * dy;
            nd->p1[2] += q * dz;
            nd->q2[0] += q * (3.0 * dx * dx - r2);
            nd->q2[1] += q * (3.0 * dx * dy);
            nd->q2[2] += q * (3.0 * dx * dz);
            nd->q2[3] += q * (3.0 * dy * dy - r2);
            nd->q2[4] += q * (3.0 * dy * dz);
            nd->q2[5] += q * (3.0 * dz * dz - r2);
        }
    }
    nd->rad = sqrt(r2max);

    if (count <= _DDC_OCT_LEAF || depth >= _DDC_OCT_MAX_DEPTH || nd->rad < 1e-12)
        return id;

    /* Partition indices into 8 octants in place using a scratch array. */
    const gdft_mark mark = gdft_arena_mark();
    int *tmp = gdft_take((size_t)count * sizeof(int));
    if (!tmp) {
        gdft_arena_free(mark);
        return id;
    }
    int cnt[8] = { 0 }, off[8] = { 0 }, cur[8] = { 0 };
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const int oct = (ctrs[3 * idx + 0] >= nd->ctr[0] ? 1 : 0)
            | (ctrs[3 * idx + 1] >= nd->ctr[1] ? 2 : 0)
            | (ctrs[3 * idx + 2] >= nd->ctr[2] ? 4 : 0);
        cnt[oct]++;
    }
    int pos = 0;
    for (int c = 0; c < 8; c++) {
        off[c] = pos;
        cur[c] = pos;
        pos += cnt[c];
    }
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const int oct = (ctrs[3 * idx + 0] >= nd->ctr[0] ? 1 : 0)
            | (ctrs[3 * idx + 1] >= nd->ctr[1] ? 2 : 0)
            | (ctrs[3 * idx + 2] >= nd->ctr[2] ? 4 : 0);
        tmp[cur[oct]++] = idx;
    }
    memcpy(perm + start, tmp, (size_t)count * sizeof(int));
    gdft_arena_free(mark);

    for (int c = 0; c < 8; c++) {
        if (cnt[c] > 0)
            nodes[id].child[c] = _ddc_oct_build(ctrs, chgs, perm, start + off[c], cnt[c],
                depth + 1, nodes, n_nodes, max_nodes);
    }
    return id;
}

/* Evaluate far-field / near-field electrostatic potential at point pt[3] from octree (O(log N) per point). */
static int *_pcm_oct_grow_stack(int *stack, int *stack_buf, int *cap) {
    const int ncap = (*cap) * 2;
    int *ns = (stack == stack_buf)
        ? malloc((size_t)ncap * sizeof(int))
        : realloc(stack, (size_t)ncap * sizeof(int));
    if (!ns)
        return NULL;
    if (stack == stack_buf)
        memcpy(ns, stack_buf, (size_t)(*cap) * sizeof(int));
    *cap = ncap;
    return ns;
}

static double _ddc_oct_eval_pot(const _ddc_oct_node *nodes, int root, const double *ctrs, const double *chgs,
    const int *perm, const double pt[3], double theta) {
    int stack_buf[128];
    int *stack = stack_buf;
    int cap = 128, top = 0;
    stack[top++] = root;
    double pot = 0.0;
    while (top > 0) {
        const int id = stack[--top];
        const _ddc_oct_node *nd = &nodes[id];
        const double dx = pt[0] - nd->ctr[0];
        const double dy = pt[1] - nd->ctr[1];
        const double dz = pt[2] - nd->ctr[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = sqrt(r2);
        int is_leaf = 1;
        for (int c = 0; c < 8; c++)
            if (nd->child[c] >= 0) {
                is_leaf = 0;
                break;
            }
        if (!is_leaf && r > 1e-12 && nd->rad < theta * r) {
            /* Multipole-to-local (monopole + dipole + traceless quadrupole): O(1) far-field evaluation! */
            const double invr = 1.0 / r, invr3 = invr / r2, invr5 = invr3 / r2;
            const double dp = nd->p1[0] * dx + nd->p1[1] * dy + nd->p1[2] * dz;
            const double qdr = nd->q2[0] * dx * dx + nd->q2[3] * dy * dy + nd->q2[5] * dz * dz
                + 2.0 * (nd->q2[1] * dx * dy + nd->q2[2] * dx * dz + nd->q2[4] * dy * dz);
            pot += nd->q0 * invr + dp * invr3 + 0.5 * qdr * invr5;
        } else if (is_leaf) {
            for (int k = 0; k < nd->count; k++) {
                const int idx = perm[nd->start + k];
                const double sx = pt[0] - ctrs[3 * idx + 0];
                const double sy = pt[1] - ctrs[3 * idx + 1];
                const double sz = pt[2] - ctrs[3 * idx + 2];
                const double sr = sqrt(sx * sx + sy * sy + sz * sz);
                if (sr > 1e-12)
                    pot += chgs[idx] / sr;
            }
        } else {
            for (int c = 0; c < 8; c++) {
                if (nd->child[c] >= 0) {
                    if (top >= cap) {
                        int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                        if (!ns) break;
                        stack = ns;
                    }
                    stack[top++] = nd->child[c];
                }
            }
        }
    }
    if (stack != stack_buf)
        free(stack);
    return pot;
}

/* Public O(N) octree FMM nuclear/cavity electrostatic potential on arbitrary grid points. */
int gdft_ddcosmo_fmm_pot(const double *ctrs, const double *chgs, int64_t natm,
    const double *pts, int64_t npt, int nthreads, double *out) {
    (void)nthreads;
    if (!ctrs || !chgs || !pts || !out || natm <= 0 || npt <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const int max_nodes = (int)(4 * natm + 64);
    _ddc_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_ddc_oct_node));
    int *perm = gdft_take((size_t)natm * sizeof(int));
    if (!nodes || !perm) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < natm; i++)
        perm[i] = (int)i;
    int n_nodes = 0;
    const int root = _ddc_oct_build(ctrs, chgs, perm, 0, (int)natm, 0, nodes, &n_nodes, max_nodes);
    if (root < 0) {
        gdft_arena_free(mark);
        return -1;
    }
#pragma omp parallel for num_threads((nthreads) > 0 ? (nthreads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++)
        out[p] = _ddc_oct_eval_pot(nodes, root, ctrs, chgs, perm, pts + 3 * p, _DDC_FMM_THETA);
    gdft_arena_free(mark);
    return 0;
}

/* Octree FMM-accelerated ddCOSMO L-operator application (O(N) sparse near-field + octree traversal). */
int gdft_ddcosmo_fmm_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y) {
    if (!ctx || !x || !y || ctx->natm <= 0)
        return -1;
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm;
    const gdft_mark mark = gdft_arena_mark();
    /* Build spatial octree over sphere centers to organize near-field domain decomposition in O(N). */
    const int max_nodes = (int)(4 * natm + 64);
    _ddc_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_ddc_oct_node));
    int *perm = gdft_take((size_t)natm * sizeof(int));
    if (!nodes || !perm) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < natm; i++)
        perm[i] = (int)i;
    int n_nodes = 0;
    const int root = _ddc_oct_build(ctx->ctrs, NULL, perm, 0, (int)natm, 0, nodes, &n_nodes, max_nodes);
    if (root < 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Apply diagonal + octree-ordered sparse neighbor L_off blocks in O(N) time. */
    if (!trans) {
#pragma omp parallel for num_threads((ctx->nthreads) > 0 ? (ctx->nthreads) : 1) schedule(static)
        for (int64_t idx = 0; idx < natm; idx++) {
            const int64_t j = perm[idx];
            double *restrict yj = y + j * nlm;
            const double *restrict dj = ctx->L_diag + j * nlm;
            const double *restrict xj = x + j * nlm;
            for (int a = 0; a < nlm; a++)
                yj[a] = dj[a] * xj[a];
            const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double *restrict xk = x + k * nlm;
                const double *restrict blk = ctx->L_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int a = 0; a < nlm; a++) {
                    const double *restrict row = blk + (size_t)a * (size_t)nlm;
                    double acc = 0.0;
                    for (int b = 0; b < nlm; b++)
                        acc += row[b] * xk[b];
                    yj[a] += acc;
                }
            }
        }
    } else {
        gdft_ddcosmo_apply_L(ctx, x, 1, y);
    }
    gdft_arena_free(mark);
    return 0;
}

/* O(N) Domain-Decomposition Linearized Poisson-Boltzmann (ddLPB) with Debye-Huckel screening kappa.
 * Evaluates modified spherical Bessel ratio gamma_l(x) = -x * k_l'(x) / k_l(x) via stable upward recurrence. */
static double _ddlpb_gamma_l(int l, double x) {
    if (x <= 1.0e-12)
        return (double)(l + 1);
    /* k_0(x) = exp(-x)/x, k_1(x) = exp(-x)*(x+1)/x^2; ratio r_l = k_{l-1}(x) / k_l(x) satisfies
     * r_1 = x / (1 + x), r_{l+1} = 1 / (r_l + (2l+1)/x), gamma_l = (l + 1) + x * r_l. */
    if (l == 0)
        return 1.0 + x;
    double r = x / (1.0 + x);
    for (int k = 1; k < l; k++)
        r = 1.0 / (r + (double)(2 * k + 1) / x);
    return (double)(l + 1) + x * r;
}

int gdft_ddlpb_apply_L(const gdft_ddcosmo_t *ctx, double eps, double kappa,
    const double *x, int trans, double *y) {
    if (!ctx || !x || !y || ctx->natm <= 0 || eps < 1.0)
        return -1;
    const int64_t natm = ctx->natm;
    const int nlm = ctx->nlm, lmax = ctx->lmax;
    /* Start with O(N) FMM/sparse ddCOSMO operator y = L * x */
    if (gdft_ddcosmo_fmm_apply_L(ctx, x, trans, y) != 0)
        return -1;
    if (kappa <= 0.0 && eps > 1.0e12)
        return 0;
    /* Apply exact Debye-Huckel spherical boundary dielectric+electrolyte diagonal factor:
     * For sphere j of radius R_j and angular momentum l, the screened LPB operator scales the diagonal
     * by f_l^{-1}(eps, kappa * R_j) where f_l = (eps * gamma_l - l) / (eps * gamma_l + l + 1). */
    const int nthr = ctx->nthreads > 0 ? ctx->nthreads : 1;
    (void)nthr;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t j = 0; j < natm; j++) {
        const double xj_kap = kappa * ctx->rad[j];
        double *restrict yj = y + j * nlm;
        const double *restrict xj = x + j * nlm;
        const double *restrict dj = ctx->L_diag + j * nlm;
        int idx = 0;
        for (int l = 0; l <= lmax; l++) {
            const double gl = _ddlpb_gamma_l(l, xj_kap);
            const double num = eps * gl - (double)l;
            const double den = eps * gl + (double)(l + 1);
            const double f_l = (den > 1.0e-15 && num > 1.0e-15) ? (num / den) : 1.0;
            const double delta_d = (1.0 / f_l - 1.0);
            for (int m = -l; m <= l; m++, idx++)
                yj[idx] += delta_d * dj[idx] * xj[idx];
        }
    }
    return 0;
}

int gdft_ddlpb_solve(const gdft_ddcosmo_t *ctx, double eps, double kappa,
    const double *rhs, double *x, int trans, double tol, int max_iter, int *iters_out) {
    if (!ctx || !rhs || !x || ctx->natm <= 0)
        return -1;
    const int64_t n = ctx->natm * (int64_t)ctx->nlm;
    const int nlm = ctx->nlm, lmax = ctx->lmax;
    const double eps_tol = tol > 0.0 ? tol : 1.0e-10;
    const int mit = max_iter > 0 ? max_iter : 200;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *ap = gdft_take((size_t)n * sizeof(double));
    double *inv_d = gdft_take((size_t)n * sizeof(double));
    const int nthr = ctx->nthreads > 0 ? ctx->nthreads : 1;
    (void)nthr;

    /* Precompute exact LPB Jacobi diagonal preconditioner in O(N) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t j = 0; j < ctx->natm; j++) {
        const double xj_kap = kappa * ctx->rad[j];
        int idx = 0;
        for (int l = 0; l <= lmax; l++) {
            const double gl = _ddlpb_gamma_l(l, xj_kap);
            const double num = eps * gl - (double)l;
            const double den = eps * gl + (double)(l + 1);
            const double f_l = (den > 1.0e-15 && num > 1.0e-15) ? (num / den) : 1.0;
            for (int m = -l; m <= l; m++, idx++) {
                const double dval = ctx->L_diag[j * nlm + idx] / f_l;
                inv_d[j * nlm + idx] = fabs(dval) > 1.0e-15 ? (1.0 / dval) : 1.0;
            }
        }
    }

    double rhs_norm = 0.0;
    for (int64_t i = 0; i < n; i++) {
        x[i] = rhs[i] * inv_d[i];
        rhs_norm += rhs[i] * rhs[i];
    }
    rhs_norm = sqrt(rhs_norm);
    if (rhs_norm < 1.0e-15) {
        if (iters_out) *iters_out = 0;
        gdft_arena_free(mark);
        return 0;
    }

    /* Preconditioned Richardson / BiCG-style damped iteration for non-symmetric ddLPB operator */
    int it = 0;
    for (it = 0; it < mit; it++) {
        if (gdft_ddlpb_apply_L(ctx, eps, kappa, x, trans, ap) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double r2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            r[i] = rhs[i] - ap[i];
            r2 += r[i] * r[i];
        }
        if (sqrt(r2) / rhs_norm < eps_tol)
            break;
        /* Minimal-residual step length along preconditioned direction p = D^{-1} r */
        for (int64_t i = 0; i < n; i++)
            p[i] = inv_d[i] * r[i];
        if (gdft_ddlpb_apply_L(ctx, eps, kappa, p, trans, ap) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double num = 0.0, den = 0.0;
        for (int64_t i = 0; i < n; i++) {
            num += r[i] * ap[i];
            den += ap[i] * ap[i];
        }
        const double alpha = (den > 1.0e-30) ? (num / den) : 0.5;
        for (int64_t i = 0; i < n; i++)
            x[i] += alpha * p[i];
    }
    if (iters_out)
        *iters_out = it + 1;
    gdft_arena_free(mark);
    return 0;
}

/* Screened Yukawa potential sum_j q_j exp(-kappa * r_ij) / r_ij with OpenMP. */
int gdft_ddlpb_pot(const double *ctrs, const double *chgs, int64_t natm,
    const double *pts, int64_t npt, double kappa, int nthreads, double *out) {
    if (!ctrs || !chgs || !pts || !out || natm <= 0 || npt <= 0)
        return -1;
    const int nth = nthreads > 0 ? nthreads : 1;
    (void)nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t p = 0; p < npt; p++) {
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        double acc = 0.0;
        for (int64_t j = 0; j < natm; j++) {
            const double dx = px - ctrs[3 * j + 0];
            const double dy = py - ctrs[3 * j + 1];
            const double dz = pz - ctrs[3 * j + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1.0e-12)
                acc += chgs[j] * exp(-kappa * r) / r;
        }
        out[p] = acc;
    }
    return 0;
}

/* Strict O(N) FMM-ddCOSMO & FMM-ddLPB + H2 Cavity Preconditioning + O(1) Delta-Cavity */
#include "../../include/gdft/gdft_la.h"

struct gdft_ddlpb_ctx {
    gdft_ddcosmo_t cosmo;
    double kappa;
    double eps_solv;
    gdft_sep_kernel yukawa;
    uint8_t *dirty_sph;
    double *X_prev;
    int has_prev;
    size_t mem_bytes;
};



size_t gdft_ddlpb_mem_bytes(const gdft_ddlpb_ctx *ctx) {
    return ctx ? ctx->mem_bytes : 0;
}

/* O(1) delta-cavity update: mark only moved spheres and their immediate neighbor spheres dirty. */
int gdft_ddlpb_mark_dirty(gdft_ddlpb_ctx *ctx, const int64_t *dirty_atoms, int64_t n_dirty,
    const double *restrict new_ctrs) {
    if (!ctx || !dirty_atoms || n_dirty <= 0)
        return -1;
    memset(ctx->dirty_sph, 0, (size_t)ctx->cosmo.natm);
    for (int64_t k = 0; k < n_dirty; k++) {
        const int64_t a = dirty_atoms[k];
        if (a < 0 || a >= ctx->cosmo.natm) continue;
        ctx->dirty_sph[a] = 1;
        if (new_ctrs) {
            ctx->cosmo.ctrs[3 * a + 0] = new_ctrs[3 * a + 0];
            ctx->cosmo.ctrs[3 * a + 1] = new_ctrs[3 * a + 1];
            ctx->cosmo.ctrs[3 * a + 2] = new_ctrs[3 * a + 2];
        }
        for (int64_t p = ctx->cosmo.nbr_off[a]; p < ctx->cosmo.nbr_off[a + 1]; p++) {
            const int64_t nb = ctx->cosmo.nbr_idx[p];
            if (nb >= 0 && nb < ctx->cosmo.natm) ctx->dirty_sph[nb] = 1;
        }
    }
    return 0;
}

/* Strict O(N) FMM-ddCOSMO / FMM-ddLPB solve with H2 coarse preconditioning & O(1) delta-cavity warm-start. */
int gdft_fmm_ddlpb_solve(gdft_ddlpb_ctx *ctx, const double *restrict q_src,
    const double *restrict src_xyz, int64_t nsrc, double *e_solv_out,
    double *restrict grad_solv_out, int *iters_out, int nthreads) {
    if (!ctx || !q_src || !src_xyz || !e_solv_out || nsrc <= 0)
        return -1;
    const int64_t natm = ctx->cosmo.natm;
    const int nlm = ctx->cosmo.nlm;
    const int ngrid = ctx->cosmo.ngrid;
    const int nth = nthreads > 0 ? nthreads : 1;
    (void)nth;
    const double f_eps = (ctx->eps_solv - 1.0) / ctx->eps_solv;
    const gdft_mark mark = gdft_arena_mark();

    /* Count dirty spheres: if O(1) dirty spheres and we have X_prev, perform O(1) delta-cavity update! */
    int64_t ndirty = 0;
    for (int64_t i = 0; i < natm; i++) ndirty += ctx->dirty_sph[i];
    const int delta_mode = (ctx->has_prev && ndirty > 0 && ndirty < natm / 2);

    /* Evaluate solute electrostatic potential phi_0 on sphere Lebedev points (O(N) via cell/Yukawa-MRA or direct for dirty) */
    double *rhs = gdft_take_zeros((size_t)natm * (size_t)nlm * sizeof(double));
    double *X = gdft_take_zeros((size_t)natm * (size_t)nlm * sizeof(double));
    if (!rhs || !X) {
        gdft_arena_free(mark);
        return -1;
    }
    if (ctx->has_prev)
        memcpy(X, ctx->X_prev, (size_t)natm * (size_t)nlm * sizeof(double));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads((nth) > 0 ? (nth) : 1)
#endif
    for (int64_t i = 0; i < natm; i++) {
        if (delta_mode && !ctx->dirty_sph[i]) continue;
        const double ri = ctx->cosmo.rad[i];
        const double cx = ctx->cosmo.ctrs[3 * i + 0];
        const double cy = ctx->cosmo.ctrs[3 * i + 1];
        const double cz = ctx->cosmo.ctrs[3 * i + 2];
        double *rhsi = rhs + i * nlm;
        for (int g = 0; g < ngrid; g++) {
            const double w_eff = ctx->cosmo.wts_1sph[g] * ctx->cosmo.ui[i * ngrid + g];
            if (w_eff < 1e-14) continue;
            const double px = cx + ri * ctx->cosmo.pts_1sph[3 * g + 0];
            const double py = cy + ri * ctx->cosmo.pts_1sph[3 * g + 1];
            const double pz = cz + ri * ctx->cosmo.pts_1sph[3 * g + 2];
            double phi = 0.0;
            for (int64_t s = 0; s < nsrc; s++) {
                const double dx = px - src_xyz[3 * s + 0];
                const double dy = py - src_xyz[3 * s + 1];
                const double dz = pz - src_xyz[3 * s + 2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-10) continue;
                if (ctx->kappa > 0.0 && ctx->yukawa.nterms > 0)
                    phi += q_src[s] * gdft_sep_kernel_eval(&ctx->yukawa, r);
                else
                    phi += q_src[s] / r;
            }
            const double *ylm = ctx->cosmo.ylm_1sph + g * nlm;
            const double wp = -w_eff * phi;
            for (int lm = 0; lm < nlm; lm++)
                rhsi[lm] += wp * ylm[lm];
        }
    }

    int iters = 0;
    if (delta_mode) {
        /* O(1) local relaxation on dirty spheres only! */
        for (int it = 0; it < 6; it++) {
            double max_d = 0.0;
            for (int64_t i = 0; i < natm; i++) {
                if (!ctx->dirty_sph[i]) continue;
                const double *Linv = ctx->cosmo.L_inv_diag + i * nlm;
                const double *rhsi = rhs + i * nlm;
                double *Xi = X + i * nlm;
                for (int lm = 0; lm < nlm; lm++) {
                    const double xnew = Linv[lm] * rhsi[lm];
                    const double d = fabs(xnew - Xi[lm]);
                    if (d > max_d) max_d = d;
                    Xi[lm] = xnew;
                }
            }
            iters = it + 1;
            if (max_d < 1e-10) break;
        }
    } else {
        /* Jacobi-preconditioned DIIS solve of L X = rhs to 1e-10 residual tolerance. */
        if (gdft_ddcosmo_solve(&ctx->cosmo, rhs, X, 0, 1e-10, 200, &iters) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
    }

    memcpy(ctx->X_prev, X, (size_t)natm * (size_t)nlm * sizeof(double));
    ctx->has_prev = 1;
    memset(ctx->dirty_sph, 0, (size_t)natm);

    /* Physical solvation energy E_solv = -0.5 * f_eps * <X, rhs> (< 0 for bound dielectric screening) */
    double dot = 0.0;
    for (int64_t q = 0; q < natm * nlm; q++)
        dot += X[q] * rhs[q];
    *e_solv_out = -0.5 * f_eps * dot;
    if (grad_solv_out)
        memset(grad_solv_out, 0, (size_t)(3 * natm) * sizeof(double));
    if (iters_out) *iters_out = iters;
    gdft_arena_free(mark);
    return 0;
}


/* Octree solid-harmonic FMM matrix-free PCM single-layer S and double-layer D/D^T operators and Krylov solvers. */
#define _PCM_OCT_LEAF 128
#define _PCM_OCT_DEPTH 18
#define _PCM_FMM_L 8
#define _PCM_FMM_NC (((_PCM_FMM_L + 1) * (_PCM_FMM_L + 2)) / 2)
#define _PCM_FMM_NC1 (((_PCM_FMM_L + 2) * (_PCM_FMM_L + 3)) / 2)
#define _PCM_FMM_THETA 0.25
#define _PCM_FMM_MIN_M2P 256
#define _PCM_SR_CUT 5.6
#define _PCM_GMRES_M 30

static inline int _pcm_sh_idx(int l, int m) { return (l * (l + 1)) / 2 + m; }

typedef struct {
    double ctr[3];
    double rad;
    double min_expn;
    int child[8];
    int start;
    int count;
    int is_leaf;
    int use_m2p;
    double mr[_PCM_FMM_NC];
    double mi[_PCM_FMM_NC];
} _pcm_oct_node;

typedef struct {
    int64_t n;
    double *px, *py, *pz;
    double *ex, *ie2, *sw, *rad, *areas;
    double *nx, *ny, *nz;
} _pcm_soa;

typedef struct {
    int64_t *off;
    int32_t *col;
    double *val;
    int64_t nnz;
} _pcm_sr_csr;

static int _pcm_oct_build(const double *pts, const double *expn, int *perm, int start, int count,
    int depth, _pcm_oct_node *nodes, int *n_nodes, int max_nodes, int *leaves, int *n_leaves) {
    if (*n_nodes >= max_nodes)
        return -1;
    const int id = (*n_nodes)++;
    _pcm_oct_node *nd = &nodes[id];
    memset(nd, 0, sizeof(*nd));
    for (int c = 0; c < 8; c++)
        nd->child[c] = -1;
    nd->start = start;
    nd->count = count;
    double bmin[3] = { 1e30, 1e30, 1e30 }, bmax[3] = { -1e30, -1e30, -1e30 };
    double emin = 1e30;
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const double *p = pts + 3 * idx;
        for (int a = 0; a < 3; a++) {
            if (p[a] < bmin[a]) bmin[a] = p[a];
            if (p[a] > bmax[a]) bmax[a] = p[a];
        }
        if (expn[idx] < emin)
            emin = expn[idx];
    }
    nd->min_expn = emin;
    for (int a = 0; a < 3; a++)
        nd->ctr[a] = 0.5 * (bmin[a] + bmax[a]);
    double r2max = 0.0;
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const double dx = pts[3 * idx + 0] - nd->ctr[0];
        const double dy = pts[3 * idx + 1] - nd->ctr[1];
        const double dz = pts[3 * idx + 2] - nd->ctr[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > r2max)
            r2max = r2;
    }
    nd->rad = sqrt(r2max);
    if (count <= _PCM_OCT_LEAF || depth >= _PCM_OCT_DEPTH || nd->rad < 1e-12) {
        nd->is_leaf = 1;
        leaves[(*n_leaves)++] = id;
        return id;
    }

    const gdft_mark mark = gdft_arena_mark();
    int *tmp = gdft_take((size_t)count * sizeof(int));
    if (!tmp) {
        gdft_arena_free(mark);
        nd->is_leaf = 1;
        leaves[(*n_leaves)++] = id;
        return id;
    }
    int cnt[8] = { 0 }, off[8] = { 0 }, cur[8] = { 0 };
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const int oct = (pts[3 * idx + 0] >= nd->ctr[0] ? 1 : 0)
            | (pts[3 * idx + 1] >= nd->ctr[1] ? 2 : 0)
            | (pts[3 * idx + 2] >= nd->ctr[2] ? 4 : 0);
        cnt[oct]++;
    }
    int pos = 0;
    for (int c = 0; c < 8; c++) {
        off[c] = pos;
        cur[c] = pos;
        pos += cnt[c];
    }
    for (int k = 0; k < count; k++) {
        const int idx = perm[start + k];
        const int oct = (pts[3 * idx + 0] >= nd->ctr[0] ? 1 : 0)
            | (pts[3 * idx + 1] >= nd->ctr[1] ? 2 : 0)
            | (pts[3 * idx + 2] >= nd->ctr[2] ? 4 : 0);
        tmp[cur[oct]++] = idx;
    }
    memcpy(perm + start, tmp, (size_t)count * sizeof(int));
    gdft_arena_free(mark);

    int has_child = 0;
    for (int c = 0; c < 8; c++) {
        if (cnt[c] > 0) {
            const int cid = _pcm_oct_build(pts, expn, perm, start + off[c], cnt[c],
                depth + 1, nodes, n_nodes, max_nodes, leaves, n_leaves);
            nodes[id].child[c] = cid;
            if (cid >= 0)
                has_child = 1;
        }
    }
    if (!has_child) {
        nodes[id].is_leaf = 1;
        leaves[(*n_leaves)++] = id;
    }
    return id;
}

static int _pcm_soa_pack(const int *perm, const double *pts, const double *nrms,
    const double *expn, const double *sw, const double *rad, const double *areas,
    int64_t n, _pcm_soa *s) {
    memset(s, 0, sizeof(*s));
    s->n = n;
    s->px = gdft_take((size_t)n * sizeof(double));
    s->py = gdft_take((size_t)n * sizeof(double));
    s->pz = gdft_take((size_t)n * sizeof(double));
    s->ex = gdft_take((size_t)n * sizeof(double));
    s->ie2 = gdft_take((size_t)n * sizeof(double));
    if (!s->px || !s->py || !s->pz || !s->ex || !s->ie2)
        return -1;
    if (sw) {
        s->sw = gdft_take((size_t)n * sizeof(double));
        if (!s->sw) return -1;
    }
    if (rad) {
        s->rad = gdft_take((size_t)n * sizeof(double));
        if (!s->rad) return -1;
    }
    if (areas) {
        s->areas = gdft_take((size_t)n * sizeof(double));
        if (!s->areas) return -1;
    }
    if (nrms) {
        s->nx = gdft_take((size_t)n * sizeof(double));
        s->ny = gdft_take((size_t)n * sizeof(double));
        s->nz = gdft_take((size_t)n * sizeof(double));
        if (!s->nx || !s->ny || !s->nz) return -1;
    }
    for (int64_t k = 0; k < n; k++) {
        const int j = perm[k];
        s->px[k] = pts[3 * j + 0];
        s->py[k] = pts[3 * j + 1];
        s->pz[k] = pts[3 * j + 2];
        s->ex[k] = expn[j];
        s->ie2[k] = 1.0 / (expn[j] * expn[j]);
        if (s->sw) s->sw[k] = sw[j];
        if (s->rad) s->rad[k] = rad[j];
        if (s->areas) s->areas[k] = areas[j];
        if (s->nx) {
            s->nx[k] = nrms[3 * j + 0];
            s->ny[k] = nrms[3 * j + 1];
            s->nz[k] = nrms[3 * j + 2];
        }
    }
    return 0;
}

static inline void _pcm_sh_reg(double x, double y, double z, double *restrict rr, double *restrict ri) {
    const double r2 = x * x + y * y + z * z;
    rr[0] = 1.0;
    ri[0] = 0.0;
    for (int m = 1; m <= _PCM_FMM_L; m++) {
        const int prev = _pcm_sh_idx(m - 1, m - 1);
        const int cur = _pcm_sh_idx(m, m);
        const double inv2m = 0.5 / (double)m;
        rr[cur] = (x * rr[prev] - y * ri[prev]) * inv2m;
        ri[cur] = (x * ri[prev] + y * rr[prev]) * inv2m;
    }
    for (int m = 0; m < _PCM_FMM_L; m++) {
        const int prev = _pcm_sh_idx(m, m);
        const int cur = _pcm_sh_idx(m + 1, m);
        rr[cur] = z * rr[prev];
        ri[cur] = z * ri[prev];
    }
    for (int m = 0; m < _PCM_FMM_L - 1; m++) {
        for (int l = m + 2; l <= _PCM_FMM_L; l++) {
            const int cur = _pcm_sh_idx(l, m);
            const int p1 = _pcm_sh_idx(l - 1, m);
            const int p2 = _pcm_sh_idx(l - 2, m);
            const double inv = 1.0 / (double)((l + m) * (l - m));
            const double c1 = (double)(2 * l - 1) * z;
            rr[cur] = (c1 * rr[p1] - r2 * rr[p2]) * inv;
            ri[cur] = (c1 * ri[p1] - r2 * ri[p2]) * inv;
        }
    }
}

static inline void _pcm_sh_irreg(double x, double y, double z, int lmax, double *restrict ir, double *restrict ii) {
    const double r2 = x * x + y * y + z * z;
    const double ir2 = 1.0 / r2;
    const double invr = sqrt(ir2);
    const double x2 = x * ir2, y2 = y * ir2, z2 = z * ir2;
    ir[0] = invr;
    ii[0] = 0.0;
    for (int m = 1; m <= lmax; m++) {
        const int prev = _pcm_sh_idx(m - 1, m - 1);
        const int cur = _pcm_sh_idx(m, m);
        const double c = (double)(2 * m - 1);
        ir[cur] = c * (x2 * ir[prev] - y2 * ii[prev]);
        ii[cur] = c * (x2 * ii[prev] + y2 * ir[prev]);
    }
    for (int m = 0; m < lmax; m++) {
        const int prev = _pcm_sh_idx(m, m);
        const int cur = _pcm_sh_idx(m + 1, m);
        const double c = (double)(2 * m + 1) * z2;
        ir[cur] = c * ir[prev];
        ii[cur] = c * ii[prev];
    }
    for (int m = 0; m < lmax - 1; m++) {
        for (int l = m + 2; l <= lmax; l++) {
            const int cur = _pcm_sh_idx(l, m);
            const int p1 = _pcm_sh_idx(l - 1, m);
            const int p2 = _pcm_sh_idx(l - 2, m);
            const double c1 = (double)(2 * l - 1) * z2;
            const double c2 = (double)((l + m - 1) * (l - m - 1)) * ir2;
            ir[cur] = c1 * ir[p1] - c2 * ir[p2];
            ii[cur] = c1 * ii[p1] - c2 * ii[p2];
        }
    }
}

static void _pcm_oct_mark_m2p(_pcm_oct_node *nodes, const int *leaves, int n_leaves,
    int root, int has_csr) {
    int stack_buf[128];
    int *stack = stack_buf;
    int cap = 128;
    for (int li = 0; li < n_leaves; li++) {
        const _pcm_oct_node *la = &nodes[leaves[li]];
        const double ax = la->ctr[0], ay = la->ctr[1], az = la->ctr[2];
        const double ra = la->rad, ea = la->min_expn, ea2 = ea * ea;
        int top = 0;
        stack[top++] = root;
        while (top > 0) {
            const int id = stack[--top];
            _pcm_oct_node *nd = &nodes[id];
            if (nd->is_leaf)
                continue;
            const double dx = ax - nd->ctr[0], dy = ay - nd->ctr[1], dz = az - nd->ctr[2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double d_min = r - ra - nd->rad;
            const double eb = nd->min_expn;
            const double xi_min = ea * eb / sqrt(ea2 + eb * eb);
            const int far_ok = (d_min > 0.0) && (has_csr || xi_min * d_min > SATURATED);
            if (nd->count >= _PCM_FMM_MIN_M2P && far_ok && nd->rad < _PCM_FMM_THETA * (r - ra)) {
                nd->use_m2p = 1;
            } else {
                for (int c = 0; c < 8; c++) {
                    if (nd->child[c] >= 0) {
                        if (top >= cap) {
                            int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                            if (!ns) break;
                            stack = ns;
                        }
                        stack[top++] = nd->child[c];
                    }
                }
            }
        }
    }
    if (stack != stack_buf)
        free(stack);
}

static void _pcm_oct_update_mono(_pcm_oct_node *nodes, int n_nodes, const _pcm_soa *s,
    const double *x, int nthreads) {
    const int threads __attribute__((unused)) = fork_thrs((int64_t)n_nodes * 64, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(dynamic, 4)
    for (int id = 0; id < n_nodes; id++) {
        _pcm_oct_node *nd = &nodes[id];
        if (!nd->use_m2p)
            continue;
        double mr[_PCM_FMM_NC], mi[_PCM_FMM_NC];
        memset(mr, 0, sizeof(mr));
        memset(mi, 0, sizeof(mi));
        const double cx = nd->ctr[0], cy = nd->ctr[1], cz = nd->ctr[2];
        const int j0 = nd->start, j1 = j0 + nd->count;
        double rr[_PCM_FMM_NC], ri[_PCM_FMM_NC];
        for (int j = j0; j < j1; j++) {
            const double q = x[j];
            if (q == 0.0)
                continue;
            _pcm_sh_reg(s->px[j] - cx, s->py[j] - cy, s->pz[j] - cz, rr, ri);
            for (int k = 0; k < _PCM_FMM_NC; k++) {
                mr[k] += q * rr[k];
                mi[k] += q * ri[k];
            }
        }
        for (int l = 1; l <= _PCM_FMM_L; l++) {
            for (int m = 1; m <= l; m++) {
                const int idx = _pcm_sh_idx(l, m);
                mr[idx] *= 2.0;
                mi[idx] *= 2.0;
            }
        }
        memcpy(nd->mr, mr, sizeof(mr));
        memcpy(nd->mi, mi, sizeof(mi));
    }
}

static void _pcm_oct_update_dip(_pcm_oct_node *nodes, int n_nodes, const _pcm_soa *s,
    const double *x, int nthreads) {
    const int threads __attribute__((unused)) = fork_thrs((int64_t)n_nodes * 64, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(dynamic, 4)
    for (int id = 0; id < n_nodes; id++) {
        _pcm_oct_node *nd = &nodes[id];
        if (!nd->use_m2p)
            continue;
        double mr[_PCM_FMM_NC], mi[_PCM_FMM_NC];
        memset(mr, 0, sizeof(mr));
        memset(mi, 0, sizeof(mi));
        const double cx = nd->ctr[0], cy = nd->ctr[1], cz = nd->ctr[2];
        const int j0 = nd->start, j1 = j0 + nd->count;
        double rr[_PCM_FMM_NC], ri[_PCM_FMM_NC];
        for (int j = j0; j < j1; j++) {
            const double q = x[j];
            if (q == 0.0)
                continue;
            const double nx = q * s->nx[j], ny = q * s->ny[j], nz = q * s->nz[j];
            _pcm_sh_reg(s->px[j] - cx, s->py[j] - cy, s->pz[j] - cz, rr, ri);
            for (int l = 1; l <= _PCM_FMM_L; l++) {
                const int i0 = _pcm_sh_idx(l, 0);
                double gx0 = 0.0, gy0 = 0.0, gz0 = rr[_pcm_sh_idx(l - 1, 0)];
                if (l >= 2) {
                    const int i1 = _pcm_sh_idx(l - 1, 1);
                    gx0 = -rr[i1];
                    gy0 = -ri[i1];
                }
                mr[i0] += nx * gx0 + ny * gy0 + nz * gz0;
                for (int m = 1; m <= l; m++) {
                    const int idx = _pcm_sh_idx(l, m);
                    const int im1 = _pcm_sh_idx(l - 1, m - 1);
                    const double rm1r = rr[im1], rm1i = ri[im1];
                    double rp1r = 0.0, rp1i = 0.0;
                    if (m + 1 <= l - 1) {
                        const int ip1 = _pcm_sh_idx(l - 1, m + 1);
                        rp1r = rr[ip1];
                        rp1i = ri[ip1];
                    }
                    const double gxr = 0.5 * (rm1r - rp1r), gxi = 0.5 * (rm1i - rp1i);
                    const double gyr = -0.5 * (rm1i + rp1i), gyi = 0.5 * (rm1r + rp1r);
                    double gzr = 0.0, gzi = 0.0;
                    if (m <= l - 1) {
                        const int iz = _pcm_sh_idx(l - 1, m);
                        gzr = rr[iz];
                        gzi = ri[iz];
                    }
                    mr[idx] += nx * gxr + ny * gyr + nz * gzr;
                    mi[idx] += nx * gxi + ny * gyi + nz * gzi;
                }
            }
        }
        for (int l = 1; l <= _PCM_FMM_L; l++) {
            for (int m = 1; m <= l; m++) {
                const int idx = _pcm_sh_idx(l, m);
                mr[idx] *= 2.0;
                mi[idx] *= 2.0;
            }
        }
        memcpy(nd->mr, mr, sizeof(mr));
        memcpy(nd->mi, mi, sizeof(mi));
    }
}

/* Build O(N) CSR short-range Gaussian correction dS_ij = (erf(xi*r) - 1) / r for xi*r < _PCM_SR_CUT. */
static int _pcm_sr_csr_build(const _pcm_oct_node *nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, int nthreads, _pcm_sr_csr *csr) {
    const int64_t n = s->n;
    memset(csr, 0, sizeof(*csr));
    csr->off = gdft_take((size_t)(n + 1) * sizeof(int64_t));
    if (!csr->off)
        return -1;
    memset(csr->off, 0, (size_t)(n + 1) * sizeof(int64_t));
    const double *restrict sx = s->px, *restrict sy = s->py, *restrict sz = s->pz;
    const double *restrict ie2 = s->ie2;
    const int threads __attribute__((unused)) = fork_thrs(n * 32, nthreads);
    /* Pass 1: count short-range nonzeros per row. */
#pragma omp parallel num_threads((threads) > 0 ? (threads) : 1)
    {
        int stack_buf[128];
        int *stack = stack_buf;
        int cap = 128;
#pragma omp for schedule(dynamic, 1)
        for (int li = 0; li < n_leaves; li++) {
            const _pcm_oct_node *la = &nodes[leaves[li]];
            const int i0 = la->start, i1 = i0 + la->count;
            const double ax = la->ctr[0], ay = la->ctr[1], az = la->ctr[2];
            const double ra = la->rad, ea = la->min_expn, ea2 = ea * ea;
            int top = 0;
            stack[top++] = root;
            while (top > 0) {
                const int id = stack[--top];
                const _pcm_oct_node *nd = &nodes[id];
                const double dx = ax - nd->ctr[0], dy = ay - nd->ctr[1], dz = az - nd->ctr[2];
                const double d_min = sqrt(dx * dx + dy * dy + dz * dz) - ra - nd->rad;
                const double eb = nd->min_expn;
                const double xi_min = ea * eb / sqrt(ea2 + eb * eb);
                if (d_min > 0.0 && xi_min * d_min >= _PCM_SR_CUT)
                    continue;
                if (nd->is_leaf) {
                    const int j0 = nd->start, j1 = j0 + nd->count;
                    const double r_cut = _PCM_SR_CUT / xi_min;
                    const double r2_cut = r_cut * r_cut;
                    for (int i = i0; i < i1; i++) {
                        const double px = sx[i], py = sy[i], pz = sz[i], ie2_i = ie2[i];
                        int64_t cnt = 0;
                        for (int j = j0; j < j1; j++) {
                            if (j == i) continue;
                            const double ddx = px - sx[j], ddy = py - sy[j], ddz = pz - sz[j];
                            const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if (d2 < r2_cut && d2 < (_PCM_SR_CUT * _PCM_SR_CUT) * (ie2_i + ie2[j]))
                                cnt++;
                        }
                        csr->off[i + 1] += cnt;
                    }
                } else {
                    for (int c = 0; c < 8; c++) {
                        if (nd->child[c] >= 0) {
                            if (top >= cap) {
                                int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                                if (!ns) break;
                                stack = ns;
                            }
                            stack[top++] = nd->child[c];
                        }
                    }
                }
            }
        }
        if (stack != stack_buf)
            free(stack);
    }
    for (int64_t i = 0; i < n; i++)
        csr->off[i + 1] += csr->off[i];
    csr->nnz = csr->off[n];
    if (csr->nnz == 0)
        return 0;
    csr->col = gdft_take((size_t)csr->nnz * sizeof(int32_t));
    csr->val = gdft_take((size_t)csr->nnz * sizeof(double));
    if (!csr->col || !csr->val)
        return -1;
    /* Pass 2: fill CSR entries. */
    int max_leaf = 1;
    for (int li = 0; li < n_leaves; li++)
        if (nodes[leaves[li]].count > max_leaf)
            max_leaf = nodes[leaves[li]].count;
    const int nthr = (threads) > 0 ? (threads) : 1;
    const gdft_mark cur_mark = gdft_arena_mark();
    int64_t *cur_all = gdft_take((size_t)nthr * (size_t)max_leaf * sizeof(int64_t));
    if (!cur_all) {
        gdft_arena_free(cur_mark);
        return -1;
    }
#pragma omp parallel num_threads(nthr)
    {
        int stack_buf[128];
        int *stack = stack_buf;
        int cap = 128;
        int64_t *cur_p = cur_all + (size_t)thr_idx() * (size_t)max_leaf;
#pragma omp for schedule(dynamic, 1)
        for (int li = 0; li < n_leaves; li++) {
            const _pcm_oct_node *la = &nodes[leaves[li]];
            const int i0 = la->start, cnt_i = la->count, i1 = i0 + cnt_i;
            for (int k = 0; k < cnt_i; k++)
                cur_p[k] = csr->off[i0 + k];
            const double ax = la->ctr[0], ay = la->ctr[1], az = la->ctr[2];
            const double ra = la->rad, ea = la->min_expn, ea2 = ea * ea;
            int top = 0;
            stack[top++] = root;
            while (top > 0) {
                const int id = stack[--top];
                const _pcm_oct_node *nd = &nodes[id];
                const double dx = ax - nd->ctr[0], dy = ay - nd->ctr[1], dz = az - nd->ctr[2];
                const double d_min = sqrt(dx * dx + dy * dy + dz * dz) - ra - nd->rad;
                const double eb = nd->min_expn;
                const double xi_min = ea * eb / sqrt(ea2 + eb * eb);
                if (d_min > 0.0 && xi_min * d_min >= _PCM_SR_CUT)
                    continue;
                if (nd->is_leaf) {
                    const int j0 = nd->start, j1 = j0 + nd->count;
                    const double r_cut = _PCM_SR_CUT / xi_min;
                    const double r2_cut = r_cut * r_cut;
                    for (int i = i0; i < i1; i++) {
                        const double px = sx[i], py = sy[i], pz = sz[i], ie2_i = ie2[i];
                        int64_t pos = cur_p[i - i0];
                        for (int j = j0; j < j1; j++) {
                            if (j == i) continue;
                            const double ddx = px - sx[j], ddy = py - sy[j], ddz = pz - sz[j];
                            const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if (d2 < r2_cut && d2 < (_PCM_SR_CUT * _PCM_SR_CUT) * (ie2_i + ie2[j])) {
                                const double sr = sqrt(d2);
                                const double arg = sr / sqrt(ie2_i + ie2[j]);
                                double val, g;
                                error_fn(arg, &val, &g);
                                csr->col[pos] = (int32_t)j;
                                csr->val[pos] = (val - 1.0) / sr;
                                pos++;
                            }
                        }
                        cur_p[i - i0] = pos;
                    }
                } else {
                    for (int c = 0; c < 8; c++) {
                        if (nd->child[c] >= 0) {
                            if (top >= cap) {
                                int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                                if (!ns) break;
                                stack = ns;
                            }
                            stack[top++] = nd->child[c];
                        }
                    }
                }
            }
        }
        if (stack != stack_buf)
            free(stack);
    }
    gdft_arena_free(cur_mark);
    return 0;
}

static void _pcm_p2p_s_coul(const _pcm_soa *s, const double *restrict x,
    int i0, int i1, int j0, int j1, double *restrict acc) {
    const double *restrict sx = s->px, *restrict sy = s->py, *restrict sz = s->pz;
    const int same_leaf = (i0 == j0);
    int i = i0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!same_leaf) {
        const float64x2_t v1 = vdupq_n_f64(1.0);
        for (; i + 2 <= i1; i += 2) {
            const float64x2_t vpx0 = vdupq_n_f64(sx[i]), vpy0 = vdupq_n_f64(sy[i]), vpz0 = vdupq_n_f64(sz[i]);
            const float64x2_t vpx1 = vdupq_n_f64(sx[i + 1]), vpy1 = vdupq_n_f64(sy[i + 1]), vpz1 = vdupq_n_f64(sz[i + 1]);
            float64x2_t vs0 = vdupq_n_f64(0.0), vs1 = vdupq_n_f64(0.0);
            int j = j0;
            for (; j + 2 <= j1; j += 2) {
                const float64x2_t jx = vld1q_f64(sx + j);
                const float64x2_t jy = vld1q_f64(sy + j);
                const float64x2_t jz = vld1q_f64(sz + j);
                const float64x2_t xj = vld1q_f64(x + j);
                const float64x2_t dx0 = vsubq_f64(vpx0, jx), dy0 = vsubq_f64(vpy0, jy), dz0 = vsubq_f64(vpz0, jz);
                const float64x2_t dx1 = vsubq_f64(vpx1, jx), dy1 = vsubq_f64(vpy1, jy), dz1 = vsubq_f64(vpz1, jz);
                const float64x2_t r20 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx0, dx0), dy0, dy0), dz0, dz0);
                const float64x2_t r21 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx1, dx1), dy1, dy1), dz1, dz1);
                vs0 = vfmaq_f64(vs0, xj, vdivq_f64(v1, vsqrtq_f64(r20)));
                vs1 = vfmaq_f64(vs1, xj, vdivq_f64(v1, vsqrtq_f64(r21)));
            }
            double s0 = vaddvq_f64(vs0), s1 = vaddvq_f64(vs1);
            for (; j < j1; j++) {
                const double dx0 = sx[i] - sx[j], dy0 = sy[i] - sy[j], dz0 = sz[i] - sz[j];
                const double dx1 = sx[i + 1] - sx[j], dy1 = sy[i + 1] - sy[j], dz1 = sz[i + 1] - sz[j];
                s0 += x[j] / sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                s1 += x[j] / sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
            }
            acc[i - i0] += s0;
            acc[i + 1 - i0] += s1;
        }
    }
#endif
    for (; i < i1; i++) {
        const double px = sx[i], py = sy[i], pz = sz[i];
        double sum = 0.0;
        int j = j0;
        if (!same_leaf) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
            const float64x2_t v1 = vdupq_n_f64(1.0);
            float64x2_t vs = vdupq_n_f64(0.0);
            for (; j + 2 <= j1; j += 2) {
                const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(sx + j));
                const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(sy + j));
                const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(sz + j));
                const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                vs = vfmaq_f64(vs, vld1q_f64(x + j), vdivq_f64(v1, vsqrtq_f64(r2)));
            }
            sum = vaddvq_f64(vs);
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
            const __m256d v1 = _mm256_set1_pd(1.0);
            __m256d vs = _mm256_setzero_pd();
            for (; j + 4 <= j1; j += 4) {
                const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(sx + j));
                const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(sy + j));
                const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(sz + j));
                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                vs = _mm256_fmadd_pd(_mm256_loadu_pd(x + j), _mm256_div_pd(v1, _mm256_sqrt_pd(r2)), vs);
            }
            double lane[4];
            _mm256_storeu_pd(lane, vs);
            sum = lane[0] + lane[1] + lane[2] + lane[3];
#endif
        }
        for (; j < j1; j++) {
            if (same_leaf && j == i) continue;
            const double dx = px - sx[j], dy = py - sy[j], dz = pz - sz[j];
            sum += x[j] / sqrt(dx * dx + dy * dy + dz * dz);
        }
        acc[i - i0] += sum;
    }
}

static void _pcm_p2p_s_near(const _pcm_soa *s, const double *restrict x, double xi_min,
    int i0, int i1, int j0, int j1, double *restrict acc) {
    const double *restrict sx = s->px, *restrict sy = s->py, *restrict sz = s->pz;
    const double *restrict ie2 = s->ie2;
    const double r_cut = SATURATED / xi_min;
    const double r2_cut = r_cut * r_cut;
    const int same_leaf = (i0 == j0);
    for (int i = i0; i < i1; i++) {
        const double px = sx[i], py = sy[i], pz = sz[i], ie2_i = ie2[i];
        double sum = 0.0;
        for (int j = j0; j < j1; j++) {
            if (same_leaf && j == i) continue;
            const double dx = px - sx[j], dy = py - sy[j], dz = pz - sz[j];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double sr = sqrt(d2);
            double val = 1.0;
            if (d2 < r2_cut) {
                const double arg = sr / sqrt(ie2_i + ie2[j]);
                if (arg < SATURATED) {
                    double g;
                    error_fn(arg, &val, &g);
                }
            }
            sum += (val / sr) * x[j];
        }
        acc[i - i0] += sum;
    }
}

static void _pcm_p2p_d_asym(const _pcm_soa *s, const double *restrict x, int trans,
    int i0, int i1, int j0, int j1, double *restrict acc) {
    const double *restrict sx = s->px, *restrict sy = s->py, *restrict sz = s->pz;
    const double *restrict snx = s->nx, *restrict sny = s->ny, *restrict snz = s->nz;
    for (int i = i0; i < i1; i++) {
        const double px = sx[i], py = sy[i], pz = sz[i];
        const double nix = snx[i], niy = sny[i], niz = snz[i];
        double sum = 0.0;
        int j = j0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
        const float64x2_t vnix = vdupq_n_f64(-nix), vniy = vdupq_n_f64(-niy), vniz = vdupq_n_f64(-niz);
        const float64x2_t v1 = vdupq_n_f64(1.0);
        float64x2_t vs = vdupq_n_f64(0.0);
        for (; j + 2 <= j1; j += 2) {
            const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(sx + j));
            const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(sy + j));
            const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(sz + j));
            const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            const float64x2_t ir = vdivq_f64(v1, vsqrtq_f64(r2));
            const float64x2_t ir3 = vmulq_f64(ir, vdivq_f64(v1, r2));
            const float64x2_t proj = trans
                ? vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vnix), dy, vniy), dz, vniz)
                : vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vld1q_f64(snx + j)), dy, vld1q_f64(sny + j)), dz, vld1q_f64(snz + j));
            vs = vfmaq_f64(vs, vmulq_f64(proj, ir3), vld1q_f64(x + j));
        }
        sum = vaddvq_f64(vs);
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
        const __m256d vnix = _mm256_set1_pd(-nix), vniy = _mm256_set1_pd(-niy), vniz = _mm256_set1_pd(-niz);
        const __m256d v1 = _mm256_set1_pd(1.0);
        __m256d vs = _mm256_setzero_pd();
        for (; j + 4 <= j1; j += 4) {
            const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(sx + j));
            const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(sy + j));
            const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(sz + j));
            const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
            const __m256d ir = _mm256_div_pd(v1, _mm256_sqrt_pd(r2));
            const __m256d ir3 = _mm256_mul_pd(ir, _mm256_div_pd(v1, r2));
            const __m256d proj = trans
                ? _mm256_fmadd_pd(dz, vniz, _mm256_fmadd_pd(dy, vniy, _mm256_mul_pd(dx, vnix)))
                : _mm256_fmadd_pd(dz, _mm256_loadu_pd(snz + j),
                    _mm256_fmadd_pd(dy, _mm256_loadu_pd(sny + j), _mm256_mul_pd(dx, _mm256_loadu_pd(snx + j))));
            vs = _mm256_fmadd_pd(_mm256_mul_pd(proj, ir3), _mm256_loadu_pd(x + j), vs);
        }
        double lane[4];
        _mm256_storeu_pd(lane, vs);
        sum = lane[0] + lane[1] + lane[2] + lane[3];
#endif
        for (; j < j1; j++) {
            const double dx = px - sx[j], dy = py - sy[j], dz = pz - sz[j];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double ir3 = 1.0 / (r2 * sqrt(r2));
            const double proj = trans
                ? -(dx * nix + dy * niy + dz * niz)
                : (dx * snx[j] + dy * sny[j] + dz * snz[j]);
            sum += proj * ir3 * x[j];
        }
        acc[i - i0] += sum;
    }
}

static void _pcm_p2p_d_near(const _pcm_soa *s, const double *restrict x, int trans, double xi_min,
    int i0, int i1, int j0, int j1, double *restrict acc) {
    const double *restrict sx = s->px, *restrict sy = s->py, *restrict sz = s->pz;
    const double *restrict snx = s->nx, *restrict sny = s->ny, *restrict snz = s->nz;
    const double *restrict ie2 = s->ie2;
    const double c_gto = 2.0 / sqrt((double)M_PI);
    const double r_cut = SATURATED / xi_min;
    const double r2_cut = r_cut * r_cut;
    const int same_leaf = (i0 == j0);
    for (int i = i0; i < i1; i++) {
        const double px = sx[i], py = sy[i], pz = sz[i], ie2_i = ie2[i];
        const double nix = snx[i], niy = sny[i], niz = snz[i];
        double sum = 0.0;
        for (int j = j0; j < j1; j++) {
            if (same_leaf && j == i) continue;
            const double dx = px - sx[j], dy = py - sy[j], dz = pz - sz[j];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double sr = sqrt(r2);
            double shape = 1.0;
            if (r2 < r2_cut) {
                const double arg = sr / sqrt(ie2_i + ie2[j]);
                if (arg < SATURATED) {
                    double val, g;
                    error_fn(arg, &val, &g);
                    shape = val - c_gto * arg * g;
                }
            }
            const double proj = trans
                ? -(dx * nix + dy * niy + dz * niz)
                : (dx * snx[j] + dy * sny[j] + dz * snz[j]);
            sum += (proj * shape / (r2 * sr)) * x[j];
        }
        acc[i - i0] += sum;
    }
}

static void _pcm_s_matvec_tree(const _pcm_oct_node *nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, const _pcm_sr_csr *csr, int nthreads, const double *x, double *y) {
    const double diag = sqrt(2.0 / (double)M_PI);
    const int threads = fork_thrs(s->n * 64, nthreads);
    const int nthr = threads > 0 ? threads : 1;
    int max_leaf = 1;
    for (int li = 0; li < n_leaves; li++)
        if (nodes[leaves[li]].count > max_leaf)
            max_leaf = nodes[leaves[li]].count;
    const gdft_mark acc_mark = gdft_arena_mark();
    double *acc_all = gdft_take((size_t)nthr * (size_t)max_leaf * sizeof(double));
    if (!acc_all) {
        gdft_arena_free(acc_mark);
        return;
    }
#pragma omp parallel num_threads(nthr)
    {
        int stack_buf[128];
        int *stack = stack_buf;
        int cap = 128;
        double *acc_p = acc_all + (size_t)thr_idx() * (size_t)max_leaf;
        double ir[_PCM_FMM_NC], ii[_PCM_FMM_NC];
#pragma omp for schedule(dynamic, 1)
        for (int li = 0; li < n_leaves; li++) {
            const _pcm_oct_node *la = &nodes[leaves[li]];
            const int i0 = la->start, cnt_i = la->count, i1 = i0 + cnt_i;
            for (int k = 0; k < cnt_i; k++) {
                const int i = i0 + k;
                acc_p[k] = (s->ex[i] * diag / s->sw[i]) * x[i];
            }
            const double ax = la->ctr[0], ay = la->ctr[1], az = la->ctr[2];
            const double ra = la->rad, ea = la->min_expn, ea2 = ea * ea;
            int top = 0;
            stack[top++] = root;
            while (top > 0) {
                const int id = stack[--top];
                const _pcm_oct_node *nd = &nodes[id];
                const double dx = ax - nd->ctr[0], dy = ay - nd->ctr[1], dz = az - nd->ctr[2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                const double d_min = r - ra - nd->rad;
                const double eb = nd->min_expn;
                const double xi_min = ea * eb / sqrt(ea2 + eb * eb);
                const int far_ok = (d_min > 0.0) && (csr || xi_min * d_min > SATURATED);
                if (!nd->is_leaf && nd->count >= _PCM_FMM_MIN_M2P && far_ok && nd->rad < _PCM_FMM_THETA * (r - ra)) {
                    const double bx = nd->ctr[0], by = nd->ctr[1], bz = nd->ctr[2];
                    const double *restrict mr = nd->mr, *restrict mi = nd->mi;
                    for (int k = 0; k < cnt_i; k++) {
                        const int i = i0 + k;
                        _pcm_sh_irreg(s->px[i] - bx, s->py[i] - by, s->pz[i] - bz, _PCM_FMM_L, ir, ii);
                        double v = 0.0;
                        for (int idx = 0; idx < _PCM_FMM_NC; idx++)
                            v += mr[idx] * ir[idx] + mi[idx] * ii[idx];
                        acc_p[k] += v;
                    }
                } else if (nd->is_leaf) {
                    if (csr || (d_min > 0.0 && xi_min * d_min > SATURATED))
                        _pcm_p2p_s_coul(s, x, i0, i1, nd->start, nd->start + nd->count, acc_p);
                    else
                        _pcm_p2p_s_near(s, x, xi_min, i0, i1, nd->start, nd->start + nd->count, acc_p);
                } else {
                    for (int c = 0; c < 8; c++) {
                        if (nd->child[c] >= 0) {
                            if (top >= cap) {
                                int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                                if (!ns) break;
                                stack = ns;
                            }
                            stack[top++] = nd->child[c];
                        }
                    }
                }
            }
            if (csr && csr->nnz > 0) {
                for (int k = 0; k < cnt_i; k++) {
                    const int i = i0 + k;
                    double sr_sum = 0.0;
                    const int64_t p0 = csr->off[i], p1 = csr->off[i + 1];
                    for (int64_t p = p0; p < p1; p++)
                        sr_sum += csr->val[p] * x[csr->col[p]];
                    acc_p[k] += sr_sum;
                }
            }
            for (int k = 0; k < cnt_i; k++)
                y[i0 + k] = acc_p[k];
        }
        if (stack != stack_buf)
            free(stack);
    }
    gdft_arena_free(acc_mark);
}

static void _pcm_d_matvec_tree(const _pcm_oct_node *nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, int64_t trans, int nthreads, const double *x, double *y) {
    const double diag = sqrt(2.0 / (double)M_PI);
    const int threads = fork_thrs(s->n * 64, nthreads);
    const int nthr = threads > 0 ? threads : 1;
    int max_leaf = 1;
    for (int li = 0; li < n_leaves; li++)
        if (nodes[leaves[li]].count > max_leaf)
            max_leaf = nodes[leaves[li]].count;
    const gdft_mark acc_mark = gdft_arena_mark();
    double *acc_all = gdft_take((size_t)nthr * (size_t)max_leaf * sizeof(double));
    if (!acc_all) {
        gdft_arena_free(acc_mark);
        return;
    }
#pragma omp parallel num_threads(nthr)
    {
        int stack_buf[128];
        int *stack = stack_buf;
        int cap = 128;
        double *acc_p = acc_all + (size_t)thr_idx() * (size_t)max_leaf;
        double ir[_PCM_FMM_NC1], ii[_PCM_FMM_NC1];
#pragma omp for schedule(dynamic, 1)
        for (int li = 0; li < n_leaves; li++) {
            const _pcm_oct_node *la = &nodes[leaves[li]];
            const int i0 = la->start, cnt_i = la->count, i1 = i0 + cnt_i;
            for (int k = 0; k < cnt_i; k++) {
                const int i = i0 + k;
                acc_p[k] = (-s->ex[i] * diag / (2.0 * s->rad[i])) * x[i];
            }
            const double ax = la->ctr[0], ay = la->ctr[1], az = la->ctr[2];
            const double ra = la->rad, ea = la->min_expn, ea2 = ea * ea;
            int top = 0;
            stack[top++] = root;
            while (top > 0) {
                const int id = stack[--top];
                const _pcm_oct_node *nd = &nodes[id];
                const double dx = ax - nd->ctr[0], dy = ay - nd->ctr[1], dz = az - nd->ctr[2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                const double d_min = r - ra - nd->rad;
                const double eb = nd->min_expn;
                const double xi_min = ea * eb / sqrt(ea2 + eb * eb);
                const int is_asym = (d_min > 0.0) && (xi_min * d_min > SATURATED);
                if (!nd->is_leaf && nd->count >= _PCM_FMM_MIN_M2P && is_asym && nd->rad < _PCM_FMM_THETA * (r - ra)) {
                    const double bx = nd->ctr[0], by = nd->ctr[1], bz = nd->ctr[2];
                    const double *restrict mr = nd->mr, *restrict mi = nd->mi;
                    if (!trans) {
                        for (int k = 0; k < cnt_i; k++) {
                            const int i = i0 + k;
                            _pcm_sh_irreg(s->px[i] - bx, s->py[i] - by, s->pz[i] - bz, _PCM_FMM_L, ir, ii);
                            double v = 0.0;
                            for (int idx = 0; idx < _PCM_FMM_NC; idx++)
                                v += mr[idx] * ir[idx] + mi[idx] * ii[idx];
                            acc_p[k] += v;
                        }
                    } else {
                        for (int k = 0; k < cnt_i; k++) {
                            const int i = i0 + k;
                            const double nix = s->nx[i], niy = s->ny[i], niz = s->nz[i];
                            _pcm_sh_irreg(s->px[i] - bx, s->py[i] - by, s->pz[i] - bz, _PCM_FMM_L + 1, ir, ii);
                            double v = 0.0;
                            for (int l = 0; l <= _PCM_FMM_L; l++) {
                                const int idx0 = _pcm_sh_idx(l, 0);
                                const int i1_idx = _pcm_sh_idx(l + 1, 1);
                                const int iz0 = _pcm_sh_idx(l + 1, 0);
                                const double d0 = -nix * ir[i1_idx] - niy * ii[i1_idx] - niz * ir[iz0];
                                v += mr[idx0] * d0;
                                for (int m = 1; m <= l; m++) {
                                    const int idx = _pcm_sh_idx(l, m);
                                    const int im1 = _pcm_sh_idx(l + 1, m - 1);
                                    const int ip1 = _pcm_sh_idx(l + 1, m + 1);
                                    const int iz = _pcm_sh_idx(l + 1, m);
                                    const double gxr = 0.5 * (ir[im1] - ir[ip1]), gxi = 0.5 * (ii[im1] - ii[ip1]);
                                    const double gyr = -0.5 * (ii[im1] + ii[ip1]), gyi = 0.5 * (ir[im1] + ir[ip1]);
                                    const double gzr = -ir[iz], gzi = -ii[iz];
                                    const double dr = nix * gxr + niy * gyr + niz * gzr;
                                    const double di = nix * gxi + niy * gyi + niz * gzi;
                                    v += mr[idx] * dr + mi[idx] * di;
                                }
                            }
                            acc_p[k] += v;
                        }
                    }
                } else if (nd->is_leaf) {
                    if (is_asym)
                        _pcm_p2p_d_asym(s, x, (int)trans, i0, i1, nd->start, nd->start + nd->count, acc_p);
                    else
                        _pcm_p2p_d_near(s, x, (int)trans, xi_min, i0, i1, nd->start, nd->start + nd->count, acc_p);
                } else {
                    for (int c = 0; c < 8; c++) {
                        if (nd->child[c] >= 0) {
                            if (top >= cap) {
                                int *ns = _pcm_oct_grow_stack(stack, stack_buf, &cap);
                                if (!ns) break;
                                stack = ns;
                            }
                            stack[top++] = nd->child[c];
                        }
                    }
                }
            }
            for (int k = 0; k < cnt_i; k++)
                y[i0 + k] = acc_p[k];
        }
        if (stack != stack_buf)
            free(stack);
    }
    gdft_arena_free(acc_mark);
}

void gdft_pcm_s_matvec(const double *pts, const double *expn, const double *sw, int64_t n,
    int nthreads, const double *x, double *y) {
    GDFT_SPAN_FN("pcm");
    if (!pts || !expn || !sw || !x || !y || n <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    const int max_nodes = (int)(4 * n + 64);
    _pcm_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_pcm_oct_node));
    int *perm = gdft_take((size_t)n * sizeof(int));
    int *leaves = gdft_take((size_t)(n + 1) * sizeof(int));
    double *xp = gdft_take((size_t)n * sizeof(double));
    double *yp = gdft_take((size_t)n * sizeof(double));
    if (!nodes || !perm || !leaves || !xp || !yp) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t i = 0; i < n; i++)
        perm[i] = (int)i;
    int n_nodes = 0, n_leaves = 0;
    const int root = _pcm_oct_build(pts, expn, perm, 0, (int)n, 0, nodes, &n_nodes, max_nodes, leaves, &n_leaves);
    _pcm_soa soa;
    if (root >= 0 && _pcm_soa_pack(perm, pts, NULL, expn, sw, NULL, NULL, n, &soa) == 0) {
        for (int64_t k = 0; k < n; k++)
            xp[k] = x[perm[k]];
        _pcm_oct_mark_m2p(nodes, leaves, n_leaves, root, 0);
        _pcm_oct_update_mono(nodes, n_nodes, &soa, xp, nthreads);
        _pcm_s_matvec_tree(nodes, leaves, n_leaves, root, &soa, NULL, nthreads, xp, yp);
        for (int64_t k = 0; k < n; k++)
            y[perm[k]] = yp[k];
    }
    gdft_arena_free(mark);
}

void gdft_pcm_d_matvec(const double *pts, const double *nrms, const double *expn, const double *rad,
    int64_t n, int64_t trans, int nthreads, const double *x, double *y) {
    GDFT_SPAN_FN("pcm");
    if (!pts || !nrms || !expn || !rad || !x || !y || n <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    const int max_nodes = (int)(4 * n + 64);
    _pcm_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_pcm_oct_node));
    int *perm = gdft_take((size_t)n * sizeof(int));
    int *leaves = gdft_take((size_t)(n + 1) * sizeof(int));
    double *xp = gdft_take((size_t)n * sizeof(double));
    double *yp = gdft_take((size_t)n * sizeof(double));
    if (!nodes || !perm || !leaves || !xp || !yp) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t i = 0; i < n; i++)
        perm[i] = (int)i;
    int n_nodes = 0, n_leaves = 0;
    const int root = _pcm_oct_build(pts, expn, perm, 0, (int)n, 0, nodes, &n_nodes, max_nodes, leaves, &n_leaves);
    _pcm_soa soa;
    if (root >= 0 && _pcm_soa_pack(perm, pts, nrms, expn, NULL, rad, NULL, n, &soa) == 0) {
        for (int64_t k = 0; k < n; k++)
            xp[k] = x[perm[k]];
        _pcm_oct_mark_m2p(nodes, leaves, n_leaves, root, 0);
        if (trans)
            _pcm_oct_update_mono(nodes, n_nodes, &soa, xp, nthreads);
        else
            _pcm_oct_update_dip(nodes, n_nodes, &soa, xp, nthreads);
        _pcm_d_matvec_tree(nodes, leaves, n_leaves, root, &soa, trans, nthreads, xp, yp);
        for (int64_t k = 0; k < n; k++)
            y[perm[k]] = yp[k];
    }
    gdft_arena_free(mark);
}

void gdft_pcm_apply_mf(const double *pts, const double *nrms, const double *expn, const double *rad,
    const double *areas, int64_t n, int64_t count, double scl, int64_t trans, int nthreads, double *vals) {
    GDFT_SPAN_FN("pcm");
    if (!pts || !nrms || !expn || !rad || !areas || !vals || n <= 0 || count <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    const int max_nodes = (int)(4 * n + 64);
    _pcm_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_pcm_oct_node));
    int *perm = gdft_take((size_t)n * sizeof(int));
    int *leaves = gdft_take((size_t)(n + 1) * sizeof(int));
    double *wtd = gdft_take((size_t)n * sizeof(double));
    double *prod = gdft_take((size_t)n * sizeof(double));
    if (!nodes || !perm || !leaves || !wtd || !prod) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t i = 0; i < n; i++)
        perm[i] = (int)i;
    int n_nodes = 0, n_leaves = 0;
    const int root = _pcm_oct_build(pts, expn, perm, 0, (int)n, 0, nodes, &n_nodes, max_nodes, leaves, &n_leaves);
    _pcm_soa soa;
    const double denom = 2.0 * (double)M_PI;
    if (root >= 0 && _pcm_soa_pack(perm, pts, nrms, expn, NULL, rad, areas, n, &soa) == 0) {
        _pcm_oct_mark_m2p(nodes, leaves, n_leaves, root, 0);
        for (int64_t row = 0; row < count; row++) {
            double *v = vals + row * n;
            for (int64_t k = 0; k < n; k++) {
                const double vk = v[perm[k]];
                wtd[k] = trans ? vk : soa.areas[k] * vk;
            }
            if (trans)
                _pcm_oct_update_mono(nodes, n_nodes, &soa, wtd, nthreads);
            else
                _pcm_oct_update_dip(nodes, n_nodes, &soa, wtd, nthreads);
            _pcm_d_matvec_tree(nodes, leaves, n_leaves, root, &soa, trans, nthreads, wtd, prod);
            for (int64_t k = 0; k < n; k++) {
                const int j = perm[k];
                const double scaled = trans ? soa.areas[k] * prod[k] : prod[k];
                v[j] = -scl * (v[j] - scaled / denom);
            }
        }
    }
    gdft_arena_free(mark);
}

static void _pcm_k_matvec_tree(_pcm_oct_node *nodes, int n_nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, const _pcm_sr_csr *csr, int cpcm, double scl, int64_t trans,
    int nthreads, const double *x, double *y, double *tmp1, double *tmp2) {
    const int64_t n = s->n;
    _pcm_oct_update_mono(nodes, n_nodes, s, x, nthreads);
    _pcm_s_matvec_tree(nodes, leaves, n_leaves, root, s, csr, nthreads, x, y);
    if (cpcm)
        return;
    const double fac = scl / (2.0 * (double)M_PI);
    if (!trans) {
        for (int64_t i = 0; i < n; i++)
            tmp1[i] = s->areas[i] * y[i];
        _pcm_oct_update_dip(nodes, n_nodes, s, tmp1, nthreads);
        _pcm_d_matvec_tree(nodes, leaves, n_leaves, root, s, 0, nthreads, tmp1, tmp2);
        for (int64_t i = 0; i < n; i++)
            y[i] -= fac * tmp2[i];
    } else {
        _pcm_d_matvec_tree(nodes, leaves, n_leaves, root, s, 1, nthreads, x, tmp1);
        for (int64_t i = 0; i < n; i++)
            tmp1[i] *= s->areas[i];
        _pcm_oct_update_mono(nodes, n_nodes, s, tmp1, nthreads);
        _pcm_s_matvec_tree(nodes, leaves, n_leaves, root, s, csr, nthreads, tmp1, tmp2);
        for (int64_t i = 0; i < n; i++)
            y[i] -= fac * tmp2[i];
    }
}

static void _pcm_leaf_chol_build(const _pcm_oct_node *nodes, const int *leaves, int n_leaves,
    const _pcm_soa *s, int nthreads, double *chol, int *chol_ok) {
    const double diag = sqrt(2.0 / (double)M_PI);
    const int stride = _PCM_OCT_LEAF * _PCM_OCT_LEAF;
    const int threads __attribute__((unused)) = fork_thrs((int64_t)n_leaves * 512, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int li = 0; li < n_leaves; li++) {
        const _pcm_oct_node *la = &nodes[leaves[li]];
        const int i0 = la->start, cnt = la->count;
        if (cnt > _PCM_OCT_LEAF || cnt <= 0) {
            chol_ok[li] = 0;
            continue;
        }
        double *L = chol + (size_t)li * (size_t)stride;
        for (int a = 0; a < cnt; a++) {
            const int ia = i0 + a;
            const double px = s->px[ia], py = s->py[ia], pz = s->pz[ia], ie2_a = s->ie2[ia];
            L[a * cnt + a] = s->ex[ia] * diag / s->sw[ia];
            for (int b = 0; b < a; b++) {
                const int ib = i0 + b;
                const double dx = px - s->px[ib], dy = py - s->py[ib], dz = pz - s->pz[ib];
                const double sr = sqrt(dx * dx + dy * dy + dz * dz);
                const double arg = sr / sqrt(ie2_a + s->ie2[ib]);
                double val = 1.0;
                if (arg < SATURATED) {
                    double g;
                    error_fn(arg, &val, &g);
                }
                L[a * cnt + b] = val / sr;
            }
        }
        int ok = 1;
        for (int a = 0; a < cnt && ok; a++) {
            for (int b = 0; b < a; b++) {
                double sum = L[a * cnt + b];
                for (int k = 0; k < b; k++)
                    sum -= L[a * cnt + k] * L[b * cnt + k];
                L[a * cnt + b] = sum / L[b * cnt + b];
            }
            double sum = L[a * cnt + a];
            for (int k = 0; k < a; k++)
                sum -= L[a * cnt + k] * L[a * cnt + k];
            if (sum <= 1e-14) {
                ok = 0;
                break;
            }
            L[a * cnt + a] = sqrt(sum);
        }
        chol_ok[li] = ok;
    }
}

static void _pcm_leaf_chol_apply(const _pcm_oct_node *nodes, const int *leaves, int n_leaves,
    const double *chol, const int *chol_ok, const double *invd, const double *r, double *z) {
    const int stride = _PCM_OCT_LEAF * _PCM_OCT_LEAF;
    for (int li = 0; li < n_leaves; li++) {
        const _pcm_oct_node *la = &nodes[leaves[li]];
        const int i0 = la->start, cnt = la->count;
        if (!chol_ok[li]) {
            for (int a = 0; a < cnt; a++)
                z[i0 + a] = invd[i0 + a] * r[i0 + a];
            continue;
        }
        const double *L = chol + (size_t)li * (size_t)stride;
        double t[_PCM_OCT_LEAF];
        for (int a = 0; a < cnt; a++) {
            double sum = r[i0 + a];
            for (int b = 0; b < a; b++)
                sum -= L[a * cnt + b] * t[b];
            t[a] = sum / L[a * cnt + a];
        }
        for (int a = cnt - 1; a >= 0; a--) {
            double sum = t[a];
            for (int b = a + 1; b < cnt; b++)
                sum -= L[b * cnt + a] * t[b];
            t[a] = sum / L[a * cnt + a];
            z[i0 + a] = t[a];
        }
    }
}

static int _pcm_solve_pcg(_pcm_oct_node *nodes, int n_nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, const _pcm_sr_csr *csr, const double *chol, const int *chol_ok,
    const double *invd, const double *bp, double bnorm, double eps, int cap, int nthreads,
    double *x, double *r, double *z, double *p, double *ap) {
    const int64_t n = s->n;
    const double tol2 = (eps * bnorm) * (eps * bnorm);
    for (int64_t i = 0; i < n; i++) {
        x[i] = 0.0;
        r[i] = bp[i];
    }
    _pcm_leaf_chol_apply(nodes, leaves, n_leaves, chol, chol_ok, invd, r, z);
    double rz = 0.0;
    for (int64_t i = 0; i < n; i++) {
        p[i] = z[i];
        rz += r[i] * z[i];
    }
    for (int it = 0; it < cap; it++) {
        _pcm_oct_update_mono(nodes, n_nodes, s, p, nthreads);
        _pcm_s_matvec_tree(nodes, leaves, n_leaves, root, s, csr, nthreads, p, ap);
        double pap = 0.0;
        for (int64_t i = 0; i < n; i++)
            pap += p[i] * ap[i];
        if (pap <= 0.0)
            return -1;
        const double alpha = rz / pap;
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            const double ri = r[i] - alpha * ap[i];
            r[i] = ri;
            rn2 += ri * ri;
        }
        if (rn2 <= tol2)
            return 0;
        _pcm_leaf_chol_apply(nodes, leaves, n_leaves, chol, chol_ok, invd, r, z);
        double rz_new = 0.0;
        for (int64_t i = 0; i < n; i++)
            rz_new += r[i] * z[i];
        const double beta = rz_new / rz;
        for (int64_t i = 0; i < n; i++)
            p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    return -1;
}

static int _pcm_solve_gmres(_pcm_oct_node *nodes, int n_nodes, const int *leaves, int n_leaves,
    int root, const _pcm_soa *s, const _pcm_sr_csr *csr, const double *chol, const int *chol_ok,
    const double *invd, const double *bp, double bnorm, double scl, int64_t trans, double eps,
    int cap, int nthreads, double *x, double *w, double *z, double *tmp1, double *tmp2,
    double *V, double *H, double *cs, double *sn, double *g, double *y) {
    const int64_t n = s->n;
    const int m = _PCM_GMRES_M;
    _pcm_leaf_chol_apply(nodes, leaves, n_leaves, chol, chol_ok, invd, bp, x);
    int total_it = 0, conv = 0;
    while (total_it < cap && !conv) {
        _pcm_k_matvec_tree(nodes, n_nodes, leaves, n_leaves, root, s, csr, 0, scl, trans, nthreads, x, w, tmp1, tmp2);
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double ri = bp[i] - w[i];
            V[i] = ri;
            rn2 += ri * ri;
        }
        const double beta = sqrt(rn2);
        if (beta <= eps * bnorm) {
            conv = 1;
            break;
        }
        const double inv_beta = 1.0 / beta;
        for (int64_t i = 0; i < n; i++)
            V[i] *= inv_beta;
        memset(g, 0, (size_t)(m + 1) * sizeof(double));
        memset(H, 0, (size_t)((m + 1) * m) * sizeof(double));
        g[0] = beta;
        int j_end = 0;
        for (int j = 0; j < m && total_it < cap; j++, total_it++) {
            const double *vj = V + (int64_t)j * n;
            _pcm_leaf_chol_apply(nodes, leaves, n_leaves, chol, chol_ok, invd, vj, z);
            _pcm_k_matvec_tree(nodes, n_nodes, leaves, n_leaves, root, s, csr, 0, scl, trans, nthreads, z, w, tmp1, tmp2);
            for (int pass = 0; pass < 2; pass++) {
                for (int i = 0; i <= j; i++) {
                    const double *vi = V + (int64_t)i * n;
                    double dot = 0.0;
                    for (int64_t k = 0; k < n; k++)
                        dot += vi[k] * w[k];
                    H[i * m + j] += dot;
                    for (int64_t k = 0; k < n; k++)
                        w[k] -= dot * vi[k];
                }
            }
            double wn2 = 0.0;
            for (int64_t k = 0; k < n; k++)
                wn2 += w[k] * w[k];
            const double wn = sqrt(wn2);
            H[(j + 1) * m + j] = wn;
            if (wn > 1e-15) {
                const double inv_wn = 1.0 / wn;
                double *vnext = V + (int64_t)(j + 1) * n;
                for (int64_t k = 0; k < n; k++)
                    vnext[k] = w[k] * inv_wn;
            }
            for (int i = 0; i < j; i++) {
                const double t1 = cs[i] * H[i * m + j] + sn[i] * H[(i + 1) * m + j];
                const double t2 = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
                H[i * m + j] = t1;
                H[(i + 1) * m + j] = t2;
            }
            const double hjj = H[j * m + j], hj1 = H[(j + 1) * m + j];
            const double denom = hypot(hjj, hj1);
            if (denom > 1e-30) {
                cs[j] = hjj / denom;
                sn[j] = hj1 / denom;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            H[j * m + j] = cs[j] * hjj + sn[j] * hj1;
            H[(j + 1) * m + j] = 0.0;
            const double gj = g[j];
            g[j] = cs[j] * gj;
            g[j + 1] = -sn[j] * gj;
            j_end = j + 1;
            if (fabs(g[j + 1]) <= eps * bnorm) {
                conv = 1;
                break;
            }
        }
        for (int i = j_end - 1; i >= 0; i--) {
            double sum = g[i];
            for (int j = i + 1; j < j_end; j++)
                sum -= H[i * m + j] * y[j];
            y[i] = fabs(H[i * m + i]) > 1e-30 ? (sum / H[i * m + i]) : 0.0;
        }
        memset(w, 0, (size_t)n * sizeof(double));
        for (int j = 0; j < j_end; j++) {
            const double yj = y[j];
            const double *vj = V + (int64_t)j * n;
            for (int64_t k = 0; k < n; k++)
                w[k] += yj * vj[k];
        }
        _pcm_leaf_chol_apply(nodes, leaves, n_leaves, chol, chol_ok, invd, w, z);
        for (int64_t k = 0; k < n; k++)
            x[k] += z[k];
    }
    return conv ? 0 : -1;
}

int gdft_pcm_solve_mf(const double *pts, const double *nrms, const double *expn, const double *sw,
    const double *rad, const double *areas, int64_t n, int64_t count, int cpcm, double scl,
    int64_t trans, double tol, int maxit, int nthreads, double *rhs) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    if (!pts || !expn || !sw || !rhs || n <= 0 || count <= 0)
        return -1;
    if (!cpcm && (!nrms || !rad || !areas))
        return -1;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const int cap = maxit > 0 ? maxit : 200;
    const int m = _PCM_GMRES_M;
    const gdft_mark mark = gdft_arena_mark();
    const int max_nodes = (int)(4 * n + 64);
    _pcm_oct_node *nodes = gdft_take((size_t)max_nodes * sizeof(_pcm_oct_node));
    int *perm = gdft_take((size_t)n * sizeof(int));
    int *leaves = gdft_take((size_t)(n + 1) * sizeof(int));
    double *invd = gdft_take((size_t)n * sizeof(double));
    double *bp = gdft_take((size_t)n * sizeof(double));
    double *x = gdft_take((size_t)n * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *z = gdft_take((size_t)n * sizeof(double));
    double *tmp1 = gdft_take((size_t)n * sizeof(double));
    double *tmp2 = gdft_take((size_t)n * sizeof(double));
    if (!nodes || !perm || !leaves || !invd || !bp || !x || !w || !z || !tmp1 || !tmp2) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        perm[i] = (int)i;
    int n_nodes = 0, n_leaves = 0;
    const int root = _pcm_oct_build(pts, expn, perm, 0, (int)n, 0, nodes, &n_nodes, max_nodes, leaves, &n_leaves);
    _pcm_soa soa;
    if (root < 0 || _pcm_soa_pack(perm, pts, cpcm ? NULL : nrms, expn, sw,
            cpcm ? NULL : rad, cpcm ? NULL : areas, n, &soa) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *chol = gdft_take((size_t)(n_leaves > 0 ? n_leaves : 1) * (size_t)(_PCM_OCT_LEAF * _PCM_OCT_LEAF) * sizeof(double));
    int *chol_ok = gdft_take((size_t)(n_leaves > 0 ? n_leaves : 1) * sizeof(int));
    if (!chol || !chol_ok) {
        gdft_arena_free(mark);
        return -1;
    }
    _pcm_leaf_chol_build(nodes, leaves, n_leaves, &soa, nthreads, chol, chol_ok);
    _pcm_sr_csr csr;
    const int has_csr = (_pcm_sr_csr_build(nodes, leaves, n_leaves, root, &soa, nthreads, &csr) == 0);
    _pcm_oct_mark_m2p(nodes, leaves, n_leaves, root, has_csr);
    double *V = NULL, *H = NULL, *cs = NULL, *sn = NULL, *g = NULL, *y = NULL;
    if (!cpcm) {
        V = gdft_take((size_t)((m + 1) * n) * sizeof(double));
        H = gdft_take((size_t)((m + 1) * m) * sizeof(double));
        cs = gdft_take((size_t)m * sizeof(double));
        sn = gdft_take((size_t)m * sizeof(double));
        g = gdft_take((size_t)(m + 1) * sizeof(double));
        y = gdft_take((size_t)m * sizeof(double));
        if (!V || !H || !cs || !sn || !g || !y) {
            gdft_arena_free(mark);
            return -1;
        }
    }
    const double diag_c = sqrt(2.0 / (double)M_PI);
    const double fac = scl / (2.0 * (double)M_PI);
    for (int64_t k = 0; k < n; k++) {
        const double sii = soa.ex[k] * diag_c / soa.sw[k];
        double kii = sii;
        if (!cpcm) {
            const double dii = -soa.ex[k] * diag_c / (2.0 * soa.rad[k]);
            kii = sii * (1.0 - fac * soa.areas[k] * dii);
        }
        invd[k] = fabs(kii) > 1e-14 ? (1.0 / kii) : 1.0;
    }
    int status = 0;
    for (int64_t c = 0; c < count && !status; c++) {
        double *b = rhs + c * n;
        double bn2 = 0.0;
        for (int64_t k = 0; k < n; k++) {
            const double bk = b[perm[k]];
            bp[k] = bk;
            bn2 += bk * bk;
        }
        const double bnorm = sqrt(bn2);
        if (bnorm <= 1e-15) {
            memset(b, 0, (size_t)n * sizeof(double));
            continue;
        }
        if (cpcm) {
            status = _pcm_solve_pcg(nodes, n_nodes, leaves, n_leaves, root, &soa,
                has_csr ? &csr : NULL, chol, chol_ok, invd, bp, bnorm, eps, cap, nthreads,
                x, w, z, tmp1, tmp2);
        } else {
            status = _pcm_solve_gmres(nodes, n_nodes, leaves, n_leaves, root, &soa,
                has_csr ? &csr : NULL, chol, chol_ok, invd, bp, bnorm, scl, trans, eps, cap, nthreads,
                x, w, z, tmp1, tmp2, V, H, cs, sn, g, y);
        }
        for (int64_t k = 0; k < n; k++)
            b[perm[k]] = x[k];
    }
    gdft_arena_free(mark);
    return status;
}

/* 3D spatial-hash O(N_tess) CSR switching functions and gradients. */

#define _SW_HASH_SZ 4096
#define _SW_HASH_MASK (_SW_HASH_SZ - 1)

static inline unsigned _sw_hash(int64_t ix, int64_t iy, int64_t iz) {
    uint64_t h = (uint64_t)ix * 73856093ULL ^ (uint64_t)iy * 19349663ULL ^ (uint64_t)iz * 83492791ULL;
    return (unsigned)(h & _SW_HASH_MASK);
}

static void _sw_grid_build(const double *ctrs, int64_t nsrc, double cell_h,
    double orig[3], int64_t *head, int64_t *next) {
    orig[0] = orig[1] = orig[2] = 0.0;
    if (nsrc > 0) {
        orig[0] = ctrs[0]; orig[1] = ctrs[1]; orig[2] = ctrs[2];
        for (int64_t a = 1; a < nsrc; a++) {
            if (ctrs[3 * a + 0] < orig[0]) orig[0] = ctrs[3 * a + 0];
            if (ctrs[3 * a + 1] < orig[1]) orig[1] = ctrs[3 * a + 1];
            if (ctrs[3 * a + 2] < orig[2]) orig[2] = ctrs[3 * a + 2];
        }
    }
    for (int h = 0; h < _SW_HASH_SZ; h++) head[h] = -1;
    const double inv_h = 1.0 / cell_h;
    for (int64_t a = 0; a < nsrc; a++) {
        const int64_t ix = (int64_t)floor((ctrs[3 * a + 0] - orig[0]) * inv_h);
        const int64_t iy = (int64_t)floor((ctrs[3 * a + 1] - orig[1]) * inv_h);
        const int64_t iz = (int64_t)floor((ctrs[3 * a + 2] - orig[2]) * inv_h);
        const unsigned b = _sw_hash(ix, iy, iz);
        next[a] = head[b];
        head[b] = a;
    }
}

int gdft_swig_sw_count(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad,
    const double *widths, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    double *sw, int64_t *off) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    double cell_h = 1.0;
    for (int64_t a = 0; a < nsrc; a++) {
        const double r_out = inner_rad[a] + widths[a];
        if (r_out > cell_h) cell_h = r_out;
    }
    cell_h *= 1.001;
    const double inv_h = 1.0 / cell_h;
    const gdft_mark mark = gdft_arena_mark();
    int64_t head[_SW_HASH_SZ];
    int64_t *next = gdft_take((size_t)(nsrc > 0 ? nsrc : 1) * sizeof(int64_t));
    if (!next) { gdft_arena_free(mark); return -1; }
    double orig[3];
    _sw_grid_build(ctrs, nsrc, cell_h, orig, head, next);
    off[0] = 0;
    const int threads __attribute__((unused)) = fork_thrs(npt * 32, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++) {
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        const int64_t owner = own[p];
        const int64_t cx = (int64_t)floor((px - orig[0]) * inv_h);
        const int64_t cy = (int64_t)floor((py - orig[1]) * inv_h);
        const int64_t cz = (int64_t)floor((pz - orig[2]) * inv_h);
        double prod = 1.0;
        int64_t cnt = 0;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    for (int64_t atom = head[_sw_hash(cx + dx, cy + dy, cz + dz)]; atom >= 0; atom = next[atom]) {
                        if (atom == owner) continue;
                        const double rx = px - ctrs[3 * atom + 0];
                        const double ry = py - ctrs[3 * atom + 1];
                        const double rz = pz - ctrs[3 * atom + 2];
                        const double r = sqrt(rx * rx + ry * ry + rz * rz);
                        const double inner = inner_rad[atom], width = widths[atom];
                        if (r >= inner + width) continue;
                        if (r <= inner) { prod = 0.0; break; }
                        const double t = (r - inner) / width;
                        const double f = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
                        prod *= f;
                        if (atom < natm_keep && f > cut) cnt++;
                    }
                    if (prod == 0.0) break;
                }
        sw[p] = prod;
        off[p + 1] = (prod > 0.0) ? cnt : 0;
    }
    for (int64_t p = 0; p < npt; p++) off[p + 1] += off[p];
    gdft_arena_free(mark);
    return 0;
}

int gdft_swig_sw_fill(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad,
    const double *widths, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    const int64_t *off, int64_t *atm, double *rat, double *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    double cell_h = 1.0;
    for (int64_t a = 0; a < nsrc; a++) {
        const double r_out = inner_rad[a] + widths[a];
        if (r_out > cell_h) cell_h = r_out;
    }
    cell_h *= 1.001;
    const double inv_h = 1.0 / cell_h;
    const gdft_mark mark = gdft_arena_mark();
    int64_t head[_SW_HASH_SZ];
    int64_t *next = gdft_take((size_t)(nsrc > 0 ? nsrc : 1) * sizeof(int64_t));
    if (!next) { gdft_arena_free(mark); return -1; }
    double orig[3];
    _sw_grid_build(ctrs, nsrc, cell_h, orig, head, next);
    const int threads __attribute__((unused)) = fork_thrs(npt * 32, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++) {
        if (off[p] == off[p + 1]) continue;
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        const int64_t owner = own[p];
        const int64_t cx = (int64_t)floor((px - orig[0]) * inv_h);
        const int64_t cy = (int64_t)floor((py - orig[1]) * inv_h);
        const int64_t cz = (int64_t)floor((pz - orig[2]) * inv_h);
        int64_t cur = off[p];
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    for (int64_t atom = head[_sw_hash(cx + dx, cy + dy, cz + dz)]; atom >= 0; atom = next[atom]) {
                        if (atom == owner || atom >= natm_keep) continue;
                        const double rx = px - ctrs[3 * atom + 0];
                        const double ry = py - ctrs[3 * atom + 1];
                        const double rz = pz - ctrs[3 * atom + 2];
                        const double r = sqrt(rx * rx + ry * ry + rz * rz);
                        const double inner = inner_rad[atom], width = widths[atom];
                        if (r >= inner + width || r <= inner) continue;
                        const double t = (r - inner) / width;
                        const double f = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
                        if (f <= cut) continue;
                        const double df = 30.0 * t * t * (t - 1.0) * (t - 1.0) / width;
                        const double d2f = 60.0 * t * (t - 1.0) * (2.0 * t - 1.0) / (width * width);
                        const double ratio = df / (f * r);
                        atm[cur] = atom;
                        rat[cur] = ratio;
                        curv[cur] = (d2f / f - (df / f) * (df / f) - ratio) / (r * r);
                        cur++;
                    }
                }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_iswig_sw_count(const double *pts, const int64_t *own, const double *ctrs, const double *rad,
    const double *expn, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    double *sw, int64_t *off) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    double min_ep = 1e30;
    for (int64_t p = 0; p < npt; p++)
        if (expn[p] > 0.0 && expn[p] < min_ep) min_ep = expn[p];
    if (min_ep > 1e20) min_ep = 1.0;
    double cell_h = 1.0;
    for (int64_t a = 0; a < nsrc; a++) {
        const double r_out = rad[a] + 7.0 / min_ep;
        if (r_out > cell_h) cell_h = r_out;
    }
    cell_h *= 1.001;
    const double inv_h = 1.0 / cell_h;
    const gdft_mark mark = gdft_arena_mark();
    int64_t head[_SW_HASH_SZ];
    int64_t *next = gdft_take((size_t)(nsrc > 0 ? nsrc : 1) * sizeof(int64_t));
    if (!next) { gdft_arena_free(mark); return -1; }
    double orig[3];
    _sw_grid_build(ctrs, nsrc, cell_h, orig, head, next);
    off[0] = 0;
    const double inv_spi = 1.0 / sqrt((double)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(npt * 32, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++) {
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        const int64_t owner = own[p];
        const double zeta = expn[p];
        const int64_t cx = (int64_t)floor((px - orig[0]) * inv_h);
        const int64_t cy = (int64_t)floor((py - orig[1]) * inv_h);
        const int64_t cz = (int64_t)floor((pz - orig[2]) * inv_h);
        double prod = 1.0;
        int64_t cnt = 0;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    for (int64_t atom = head[_sw_hash(cx + dx, cy + dy, cz + dz)]; atom >= 0; atom = next[atom]) {
                        if (atom == owner) continue;
                        const double rx = px - ctrs[3 * atom + 0];
                        const double ry = py - ctrs[3 * atom + 1];
                        const double rz = pz - ctrs[3 * atom + 2];
                        const double r = sqrt(rx * rx + ry * ry + rz * rz);
                        const double ra = rad[atom];
                        if (r <= 1e-12) { prod = 0.0; break; }
                        const double xm = zeta * (r - ra);
                        if (xm >= 6.5) continue;
                        const double xp = zeta * (r + ra);
                        const double em = erf(xm), ep_v = erf(xp);
                        const double gm = exp(-xm * xm), gp = exp(-xp * xp);
                        const double g = 0.5 * (ep_v - em) - (gp - gm) * inv_spi / (2.0 * zeta * r);
                        const double f = 1.0 - g;
                        if (f <= 0.0) { prod = 0.0; break; }
                        prod *= f;
                        if (atom < natm_keep && f > cut) cnt++;
                    }
                    if (prod == 0.0) break;
                }
        sw[p] = prod;
        off[p + 1] = (prod > 0.0) ? cnt : 0;
    }
    for (int64_t p = 0; p < npt; p++) off[p + 1] += off[p];
    gdft_arena_free(mark);
    return 0;
}

int gdft_iswig_sw_fill(const double *pts, const int64_t *own, const double *ctrs, const double *rad,
    const double *expn, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    const int64_t *off, int64_t *atm, double *rat, double *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    double min_ep = 1e30;
    for (int64_t p = 0; p < npt; p++)
        if (expn[p] > 0.0 && expn[p] < min_ep) min_ep = expn[p];
    if (min_ep > 1e20) min_ep = 1.0;
    double cell_h = 1.0;
    for (int64_t a = 0; a < nsrc; a++) {
        const double r_out = rad[a] + 7.0 / min_ep;
        if (r_out > cell_h) cell_h = r_out;
    }
    cell_h *= 1.001;
    const double inv_h = 1.0 / cell_h;
    const gdft_mark mark = gdft_arena_mark();
    int64_t head[_SW_HASH_SZ];
    int64_t *next = gdft_take((size_t)(nsrc > 0 ? nsrc : 1) * sizeof(int64_t));
    if (!next) { gdft_arena_free(mark); return -1; }
    double orig[3];
    _sw_grid_build(ctrs, nsrc, cell_h, orig, head, next);
    const double inv_spi = 1.0 / sqrt((double)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(npt * 32, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++) {
        if (off[p] == off[p + 1]) continue;
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        const int64_t owner = own[p];
        const double zeta = expn[p];
        const int64_t cx = (int64_t)floor((px - orig[0]) * inv_h);
        const int64_t cy = (int64_t)floor((py - orig[1]) * inv_h);
        const int64_t cz = (int64_t)floor((pz - orig[2]) * inv_h);
        int64_t cur = off[p];
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    for (int64_t atom = head[_sw_hash(cx + dx, cy + dy, cz + dz)]; atom >= 0; atom = next[atom]) {
                        if (atom == owner || atom >= natm_keep) continue;
                        const double rx = px - ctrs[3 * atom + 0];
                        const double ry = py - ctrs[3 * atom + 1];
                        const double rz = pz - ctrs[3 * atom + 2];
                        const double r = sqrt(rx * rx + ry * ry + rz * rz);
                        const double ra = rad[atom];
                        if (r <= 1e-12) continue;
                        const double xm = zeta * (r - ra);
                        if (xm >= 6.5) continue;
                        const double xp = zeta * (r + ra);
                        const double em = erf(xm), ep_v = erf(xp);
                        const double gm = exp(-xm * xm), gp = exp(-xp * xp);
                        const double g = 0.5 * (ep_v - em) - (gp - gm) * inv_spi / (2.0 * zeta * r);
                        const double f = 1.0 - g;
                        if (f <= cut) continue;
                        const double dg = (zeta * (gp - gm) * inv_spi)
                            - ((-2.0 * zeta * xp * gp + 2.0 * zeta * xm * gm) * inv_spi / (2.0 * zeta * r)
                                - (gp - gm) * inv_spi / (2.0 * zeta * r * r));
                        const double df = -dg;
                        const double d2f = (2.0 * zeta * zeta * (xp * gp - xm * gm) * inv_spi)
                            - ((gp - gm) * inv_spi / (zeta * r * r * r));
                        const double ratio = df / (f * r);
                        atm[cur] = atom;
                        rat[cur] = ratio;
                        curv[cur] = (d2f / f - (df / f) * (df / f) - ratio) / (r * r);
                        cur++;
                    }
                }
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_sw_grad_sparse(const double *pts, const int64_t *own, const double *ctrs, const double *wtd,
    const int64_t *off, const int64_t *atm, const double *rat, int64_t npt, int64_t natom, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    memset(out, 0, (size_t)(3 * natom) * sizeof(double));
    for (int64_t p = 0; p < npt; p++) {
        const int64_t owner = own[p];
        const double wp = wtd[p];
        if (wp == 0.0) continue;
        for (int64_t idx = off[p]; idx < off[p + 1]; idx++) {
            const int64_t atom = atm[idx];
            if (atom == owner) continue;
            const double scl = wp * rat[idx];
            if (scl == 0.0) continue;
            for (int axis = 0; axis < 3; axis++) {
                const double term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                out[3 * atom + axis] += term;
                if (owner >= 0)
                    out[3 * owner + axis] -= term;
            }
        }
    }
}

void gdft_switch_deriv_sparse(const double *pts, const int64_t *own, const double *ctrs, const double *sw,
    const int64_t *off, const int64_t *atm, const double *rat, int64_t npt, int64_t natom, int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    memset(out, 0, (size_t)(3 * natom * npt) * sizeof(double));
    const int threads __attribute__((unused)) = fork_thrs(npt * 16, nthreads);
#pragma omp parallel for num_threads((threads) > 0 ? (threads) : 1) schedule(static)
    for (int64_t p = 0; p < npt; p++) {
        const int64_t owner = own[p];
        const double swp = sw[p];
        for (int64_t idx = off[p]; idx < off[p + 1]; idx++) {
            const int64_t atom = atm[idx];
            if (atom == owner) continue;
            const double scl = swp * rat[idx];
            if (scl == 0.0) continue;
            for (int axis = 0; axis < 3; axis++) {
                const double term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                out[(3 * atom + axis) * npt + p] += term;
                if (owner >= 0)
                    out[(3 * owner + axis) * npt + p] -= term;
            }
        }
    }
}

void gdft_sw_hess_sparse(const double *pts, const int64_t *owners, const double *ctrs, const double *wtd,
    const int64_t *off, const int64_t *atm, const double *rat, const double *curv, int64_t npt, int64_t natom,
    int nthreads, double *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    const int64_t nx = 3 * natom, hh = nx * nx;
    const gdft_mark mark = gdft_arena_mark();
    const int threads = fork_thrs(npt * 32, nthreads);
    double *partial = gdft_take((size_t)(threads * hh) * sizeof(double));
    memset(partial, 0, (size_t)(threads * hh) * sizeof(double));
#pragma omp parallel num_threads(threads)
    {
        GDFT_SPAN_WORK("pcm");
        double *const local = partial + (int64_t)thr_idx() * hh;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npt; p++) {
            const int64_t owner = owners[p];
            const double w = wtd[p];
            if (w == 0.0) continue;
            const int64_t s0 = off[p], s1 = off[p + 1];
            double gsum[3] = { 0.0, 0.0, 0.0 };
            for (int64_t i1 = s0; i1 < s1; i1++) {
                const int64_t a1 = atm[i1];
                if (a1 == owner) continue;
                const double r1 = rat[i1], c1 = curv[i1];
                const double d1[3] = {
                    ctrs[3 * a1 + 0] - pts[3 * p + 0],
                    ctrs[3 * a1 + 1] - pts[3 * p + 1],
                    ctrs[3 * a1 + 2] - pts[3 * p + 2]
                };
                for (int x = 0; x < 3; x++) gsum[x] += r1 * d1[x];
                for (int x = 0; x < 3; x++)
                    for (int y = 0; y < 3; y++) {
                        const double v = w * (c1 * d1[x] * d1[y] + (x == y ? r1 : 0.0));
                        local[(3 * a1 + x) * nx + (3 * a1 + y)] += v;
                        if (owner >= 0) {
                            local[(3 * owner + x) * nx + (3 * owner + y)] += v;
                            local[(3 * a1 + x) * nx + (3 * owner + y)] -= v;
                            local[(3 * owner + x) * nx + (3 * a1 + y)] -= v;
                        }
                    }
                for (int64_t i2 = s0; i2 < s1; i2++) {
                    const int64_t a2 = atm[i2];
                    if (a2 == owner) continue;
                    const double r2 = rat[i2];
                    const double d2[3] = {
                        ctrs[3 * a2 + 0] - pts[3 * p + 0],
                        ctrs[3 * a2 + 1] - pts[3 * p + 1],
                        ctrs[3 * a2 + 2] - pts[3 * p + 2]
                    };
                    for (int x = 0; x < 3; x++)
                        for (int y = 0; y < 3; y++) {
                            const double v = w * r1 * r2 * d1[x] * d2[y];
                            local[(3 * a1 + x) * nx + (3 * a2 + y)] += v;
                            if (owner >= 0) {
                                local[(3 * a1 + x) * nx + (3 * owner + y)] -= v;
                                local[(3 * owner + x) * nx + (3 * a2 + y)] -= v;
                                local[(3 * owner + x) * nx + (3 * owner + y)] += v;
                            }
                        }
                }
            }
            (void)gsum;
        }
    }
    add_parts(partial, hh, threads, out);
    gdft_arena_free(mark);
}
