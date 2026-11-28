#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../include/gdft/gdft_trc.h"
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
#define SATURATED 6.5f
#define ERF_DENS 64 /* table points per unit argument */
#define ERF_PTS 418

/* erf and exp(-x^2) at the table points, filled when the library loads (rows.c) */
extern float gdft_erf_table[ERF_PTS], gdft_gto_tbl[ERF_PTS];

/* erf(x) and exp(-x^2) for x >= 0 by a sixth-order Taylor series about the nearest table point (errors below 1e-7
 * relative, the float resolution); inlines into vector loops, unlike libm. */
static inline __attribute__((always_inline)) void error_fn(float x, float *val, float *gto) {
    const float clip = x < SATURATED ? x : SATURATED;
    const int idx = (int)(clip * ERF_DENS + 0.5f);
    const float ctr = (float)idx / ERF_DENS, d = clip - ctr;
    float prev = gdft_gto_tbl[idx];
    float term = -2.0f * ctr * d * prev;
    float deriv = prev + term, intg = prev + 0.5f * term;
#define NEXT(n)                                                                                                        \
    {                                                                                                                  \
        const float next = -2.0f * d * (1.0f / ((n) + 1)) * (ctr * term + d * prev);                            \
        deriv += next;                                                                                            \
        intg += next * (1.0f / ((n) + 2));                                                                         \
        prev = term;                                                                                               \
        term = next;                                                                                                   \
    }
    NEXT(1) NEXT(2) NEXT(3) NEXT(4) NEXT(5)
#undef NEXT
    *val = x < SATURATED ? gdft_erf_table[idx] + 1.12837916709551257390f * d * intg : 1.0f;
    *gto = x < SATURATED ? deriv : 0.0f;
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

/* Squared length of a Cartesian triplet. */
static inline float square_len(const float delta[3]) {
    float tot = 0.0f;
    for (int axis = 0; axis < 3; axis++) tot += delta[axis] * delta[axis];
    return tot;
}

static inline float square_dist(const float *a, const float *b) {
    const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

/* Shape g(r) = erf(xi r) - 2 xi r e^(-(xi r)^2)/sqrt(pi) of the smeared Gaussian charge pair and its radial slope. */
static inline __attribute__((always_inline)) void smooth_shape(float xi, float r, float *shape, float *slp) {
    const float root_pi_inv = 0.56418958354775628695f;
    const float scl = xi * r;
    float val, gto;
    error_fn(scl, &val, &gto);
    gto *= root_pi_inv;
    *shape = val - 2.0f * scl * gto;
    *slp = 4.0f * xi * scl * scl * gto;
}

/* The surface points in structure-of-arrays form, taken from the per-thread arena; the caller releases the mark. */
typedef struct {
    int64_t cnt;
    const float *x, *y, *z, *expn, *square;
} cloud_t;

static inline cloud_t cloud_take(const float *pts, const float *alpha, int64_t count) {
    float *stor = gdft_take((size_t)(5 * count) * sizeof(float));
    float *const xyz[3] = {stor, stor + count, stor + 2 * count};
    float *const expn = stor + 3 * count, *const square = stor + 4 * count;
    for (int64_t i = 0; i < count; i++) {
        const float *pt = pts + 3 * i;
        for (int axis = 0; axis < 3; axis++) xyz[axis][i] = pt[axis];
        expn[i] = alpha[i];
        square[i] = alpha[i] * alpha[i];
    }
    return (cloud_t){count, xyz[0], xyz[1], xyz[2], expn, square};
}

/* Separations, distances, inverses, exponents, and shapes of one point against all points, taken from the arena. */
typedef struct {
    float *dx, *dy, *dz, *r, *inv, *xi, *shape, *slp;
} row_t;

static inline row_t row_take(int64_t count) {
    float *stor = gdft_take((size_t)(8 * count) * sizeof(float));
    row_t row = {stor,       stor + count,     stor + 2 * count, stor + 3 * count,
               stor + 4 * count, stor + 5 * count, stor + 6 * count, stor + 7 * count};
    return row;
}

/* Fill the separation point[i] - point[j], the distance, the pair exponent, and the smeared-Gaussian shape and slope of
 * every column; the diagonal is left with zero inverse and shape, so it contributes nothing. */
static inline void fill_row(const cloud_t *c, int64_t i, row_t *row) {
    const int64_t n = c->cnt;
    const float x = c->x[i], y = c->y[i], z = c->z[i], alpha = c->expn[i], square = c->square[i];
#pragma omp simd
    for (int64_t j = 0; j < n; j++) {
        const float dx = x - c->x[j], dy = y - c->y[j], dz = z - c->z[j];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
        row->dx[j] = dx, row->dy[j] = dy, row->dz[j] = dz, row->r[j] = r;
        row->inv[j] = 1.0f / r;
        const float xi = alpha * c->expn[j] / sqrtf(square + c->square[j]);
        row->xi[j] = xi;
        smooth_shape(xi, r, &row->shape[j], &row->slp[j]);
    }
    row->inv[i] = 0.0f;
    row->xi[i] = row->shape[i] = row->slp[i] = 0.0f;
}

/* The normals in structure-of-arrays form, taken from the arena; the caller releases the mark. */
typedef struct {
    const float *x, *y, *z;
} field_t;

static inline field_t field_take(const float *vecs, int64_t count) {
    float *stor = gdft_take((size_t)(3 * count) * sizeof(float));
    float *const xyz[3] = {stor, stor + count, stor + 2 * count};
    for (int64_t i = 0; i < count; i++) {
        const float *vec = vecs + 3 * i;
        for (int axis = 0; axis < 3; axis++) xyz[axis][i] = vec[axis];
    }
    return (field_t){xyz[0], xyz[1], xyz[2]};
}

/* Add per-thread (natom, natom, 3, 3) accumulators into the output. */
static inline void add_parts(const float *partial, int64_t size, int nthreads, float *out) {
    for (int t = 0; t < nthreads; t++)
        for (int64_t i = 0; i < size; i++) out[i] += partial[(int64_t)t * size + i];
}

#define BLK(h0, h1) ((((h0) * natom + (h1)) * 9))

#endif

/* Point derivatives of a^T S b and a^T D b. */

void gdft_coul_frc(const float *pts, const float *expn, const float *h0, const float *h1,
                         int64_t n, int nthreads, float *out) {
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
            const float a = h0[i], b = h1[i];
            float tot[3] = {0.0f, 0.0f, 0.0f};
#pragma omp simd reduction(+ : tot[:3])
            for (int64_t j = 0; j < n; j++) {
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float scl = -(a * h1[j] + h0[j] * b) * row.shape[j] * cube;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                for (int axis = 0; axis < 3; axis++) tot[axis] += scl * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++) out[3 * i + axis] = tot[axis];
        }
    }
    gdft_arena_free(mark);
}

void gdft_dl_frc(const float *pts, const float *nrms, const float *expn, const float *h0,
                              const float *h1, int64_t n, int nthreads, float *out) {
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
            const float *const own = nrms + 3 * i;
            const float a = h0[i], b = h1[i];
            float tot[3] = {0.0f, 0.0f, 0.0f};
#pragma omp simd reduction(+ : tot[:3])
            for (int64_t j = 0; j < n; j++) {
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float phi = row.shape[j] * cube;
                const float radial = (row.slp[j] - 3.0f * row.shape[j] * rinv) * cube;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                const float *const dir = nrms + 3 * j;
                float outgoing = 0.0f, incoming = 0.0f;
                for (int axis = 0; axis < 3; axis++) {
                    outgoing += sep[axis] * dir[axis];
                    incoming -= sep[axis] * own[axis];
                }
                const float forward = a * h1[j], backward = h0[j] * b;
                const float along = (forward * outgoing + backward * incoming) * radial * rinv;
                for (int axis = 0; axis < 3; axis++)
                    tot[axis] += (forward * dir[axis] - backward * own[axis]) * phi + along * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++) out[3 * i + axis] = tot[axis];
        }
    }
    gdft_arena_free(mark);
}

/* Second nuclear derivatives of a^T S b and a^T D b. */

/* Off-diagonal a^T (d2S) b into output[A][B][a][b]. */
void gdft_coul_hess(const float *pts, const float *expn, const int64_t *owners, const float *h0,
                         const float *h1, int64_t n, int64_t natom, int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        float *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom) continue;
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float iso = -row.shape[j] * cube;
                const float aniso = (3.0f * row.shape[j] - row.r[j] * row.slp[j]) * cube * rinv * rinv;
                const float wt = h0[i] * h1[j] + h0[j] * h1[i];
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term =
                            wt * ((a == b ? iso : 0.0f) + aniso * sep[a] * sep[b]);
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
void gdft_dl_hess(const float *pts, const float *nrms, const float *expn, const int64_t *owners,
                              const float *h0, const float *h1, int64_t n, int64_t natom, int nthreads,
                              float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        float *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom) continue;
                const float rinv = row.inv[j], r = row.r[j], xi = row.xi[j];
                const float fifth = rinv * rinv * rinv * rinv * rinv;
                const float psi = (r * row.slp[j] - 3.0f * row.shape[j]) * fifth;
                const float chi =
                    (15.0f * row.shape[j] - (5.0f + 2.0f * xi * xi * r * r) * r * row.slp[j]) * fifth * rinv * rinv;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                const float *const dir = nrms + 3 * j;
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++) proj += sep[axis] * dir[axis];
                const float wt = h0[i] * h1[j];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * (psi * (dir[a] * sep[b] +
                                                             sep[a] * dir[b] +
                                                             (a == b ? proj : 0.0f)) +
                                                      chi * proj * sep[a] * sep[b]);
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
static int sgetrf_blocked(const gdft_blas *blas, int64_t n, float *restrict a, int64_t *restrict ipiv) {
    enum { NB = 64, COL_MAJOR = 102, SIDE_LEFT = 141, LOWER = 122, NO_TRANS = 111, UNIT = 132 };
    int info = 0;
    for (int64_t k0 = 0; k0 < n; k0 += NB) {
        const int64_t kb = n - k0 < NB ? n - k0 : NB;
        const int64_t k1 = k0 + kb;
        for (int64_t j = k0; j < k1; j++) {
            float *restrict col = a + j * n;
            int64_t piv = j;
            float best = fabsf(col[j]);
            for (int64_t i = j + 1; i < n; i++) {
                const float v = fabsf(col[i]);
                if (v > best) {
                    best = v;
                    piv = i;
                }
            }
            ipiv[j] = piv + 1; /* 1-based LAPACK pivot index */
            if (col[piv] == 0.0f) {
                if (info == 0) info = (int)(j + 1);
                continue;
            }
            if (piv != j) {
                for (int64_t c = k0; c < k1; c++) {
                    float *restrict cc = a + c * n;
                    const float tmp = cc[j];
                    cc[j] = cc[piv];
                    cc[piv] = tmp;
                }
            }
            const float inv = 1.0f / col[j];
            for (int64_t i = j + 1; i < n; i++) col[i] *= inv;
            for (int64_t c = j + 1; c < k1; c++) {
                float *restrict cc = a + c * n;
                const float u = cc[j];
                if (u != 0.0f) {
#pragma omp simd
                    for (int64_t i = j + 1; i < n; i++) cc[i] -= u * col[i];
                }
            }
        }
        /* Apply panel row swaps to columns [0, k0) and [k1, n) */
        for (int64_t j = k0; j < k1; j++) {
            const int64_t piv = ipiv[j] - 1;
            if (piv == j) continue;
            for (int64_t c = 0; c < k0; c++) {
                float *restrict cc = a + c * n;
                const float tmp = cc[j];
                cc[j] = cc[piv];
                cc[piv] = tmp;
            }
            for (int64_t c = k1; c < n; c++) {
                float *restrict cc = a + c * n;
                const float tmp = cc[j];
                cc[j] = cc[piv];
                cc[piv] = tmp;
            }
        }
        const int64_t rem = n - k1;
        if (rem > 0) {
            blas->strsm(COL_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, UNIT, kb, rem, 1.0f,
                        a + k0 * n + k0, n, a + k1 * n + k0, n);
            blas->sgemm(COL_MAJOR, NO_TRANS, NO_TRANS, rem, rem, kb, -1.0f,
                        a + k0 * n + k1, n, a + k1 * n + k0, n, 1.0f, a + k1 * n + k1, n);
        }
    }
    return info;
}

int gdft_pcm_fac(const gdft_blas *blas, int64_t n, const float *mat, float *facs, int64_t *pivots) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    memcpy(facs, mat, (size_t)(n * n) * sizeof(float));
    if (n <= 1024 && blas->strsm && blas->sgemm) {
        const int saved = blas->get_threads ? blas->get_threads() : 0;
        if (blas->set_threads) blas->set_threads(1);
        const int rc = sgetrf_blocked(blas, n, facs, pivots);
        if (blas->set_threads) blas->set_threads(saved);
        return rc;
    }
    int64_t info = 0;
    blas->sgetrf(&n, &n, facs, &n, pivots, &info);
    return (int)info;
}

/* Overwrite the (count, n) row-major right-hand sides of matrix x = right, or of matrix^T x = right when transposed
 * is set, with the solution. Row-major rows of n floats are the column-major stack of nrhs = count with ldb = n, so
 * the block goes to LAPACK unchanged, and every right-hand side rides in one threaded call. */
int gdft_pcm_solve(const gdft_blas *blas, int64_t n, int64_t count, const float *facs, const int64_t *pivots,
                   float *right, int64_t trans) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    const char side = trans ? 'N' : 'T';
    int64_t info = 0;
    blas->sgetrs(&side, &n, &count, facs, &n, pivots, right, &n, &info, 1);
    return (int)info;
}

/* Potential of the point nuclei at the surface charges and its derivatives. */

static void nuc_shape(const float *pt, const float *ctr, float expn, float *dist, float *shape,
                          float *slp) {
    const float r = sqrtf(square_dist(pt, ctr)), scaled = expn * r;
    *dist = r;
    float val, gto;
    error_fn(scaled, &val, &gto);
    gto *= 0.56418958354775628695f;
    *shape = val - 2.0f * scaled * gto;
    *slp = 4.0f * expn * scaled * scaled * gto;
}

void gdft_nuc_vpot(const float *pts, const float *expn, const float *ctrs, const float *chgs,
                            int64_t npt, int64_t natom, int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            float tot = 0.0f;
            for (int64_t atom = 0; atom < natom; atom++) {
                const float r = sqrtf(square_dist(pts + 3 * p, ctrs + 3 * atom));
                const float scl = expn[p] * r;
                float val, gaussian;
                error_fn(scl, &val, &gaussian);
                tot += chgs[atom] * val / r;
            }
            out[p] = tot;
        }
}
}

void gdft_nuc_frc(const float *pts, const float *expn, const float *ctrs, const float *chgs,
                         const float *wts, int64_t npt, int64_t natom, float *atom_rows, float *pt_rows) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    memset(atom_rows, 0, (size_t)(3 * natom) * sizeof(float));
    memset(pt_rows, 0, (size_t)(3 * npt) * sizeof(float));
    for (int64_t p = 0; p < npt; p++)
        for (int64_t atom = 0; atom < natom; atom++) {
            float r, shape, slp;
            nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
            const float scl = wts[p] * chgs[atom] * shape / (r * r * r);
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (pts[3 * p + axis] - ctrs[3 * atom + axis]);
                atom_rows[3 * atom + axis] += term;
                pt_rows[3 * p + axis] -= term;
            }
        }
}

/* dv_nuc/dR into output[atom][axis][point] */
void gdft_nuc_v1(const float *pts, const float *expn, const int64_t *own,
                                  const float *ctrs, const float *chgs, int64_t npt, int64_t natom,
                                  int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            const int64_t owner = own[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner) continue;
                float r, shape, slp;
                nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
                const float scl = chgs[atom] * shape / (r * r * r);
                for (int axis = 0; axis < 3; axis++) {
                    const float term = scl * (pts[3 * p + axis] - ctrs[3 * atom + axis]);
                    float *tgt = out + (int64_t)(3 * atom + axis) * npt + p;
                    *tgt += term;
                    float *src = out + (int64_t)(3 * owner + axis) * npt + p;
                    *src -= term;
                }
            }
        }
}
}

/* sum_g q_g d2v_nuc/dR_A dR_B into output[A][B][a][b] */
void gdft_nuc_vh(const float *pts, const float *expn, const int64_t *owners,
                                    const float *ctrs, const float *chgs, const float *wts, int64_t npt,
                                    int64_t natom, int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            float *own = partial + (int64_t)thr_idx() * size;
            const int64_t owner = owners[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner) continue;
                float r, shape, slp, delta[3];
                nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
                const float cube = r * r * r;
                const float iso = -shape / cube, aniso = (3.0f * shape - r * slp) / (cube * r * r);
                const float wt = wts[p] * chgs[atom];
                for (int axis = 0; axis < 3; axis++) delta[axis] = pts[3 * p + axis] - ctrs[3 * atom + axis];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * ((a == b ? iso : 0.0f) + aniso * delta[a] * delta[b]);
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

void gdft_coul_op(const float *pts, const float *alpha, const float *sw, int64_t n,
                           int nthreads, float *output) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, alpha, n);
    const float diag = sqrtf(2.0f / (float)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            float *restrict out = output + i * n;
            const float x = c.x[i], y = c.y[i], z = c.z[i], expn_x = c.expn[i], square = c.square[i];
#pragma omp simd
            for (int64_t j = 0; j < n; j++) {
                const float dx = x - c.x[j], dy = y - c.y[j], dz = z - c.z[j];
                const float r = sqrtf(dx * dx + dy * dy + dz * dz);
                const float inv = r > 0.0f ? 1.0f / r : 0.0f;
                const float xi = expn_x * c.expn[j] / sqrtf(square + c.square[j]);
                float val, gaussian;
                error_fn(xi * r, &val, &gaussian);
                out[j] = val * inv;
            }
            out[i] = expn_x * diag / sw[i];
        }
}
    gdft_arena_free(mark);
}

void gdft_dl_op(const float *pts, const float *nrms, const float *expn,
                                const float *rad, int64_t n, int nthreads, float *output) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    const float diag = sqrtf(2.0f / (float)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            float *restrict out = output + i * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++) {
                const float *const dir = nrms + 3 * j;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++) proj += sep[axis] * dir[axis];
                out[j] = proj * row.shape[j] * row.inv[j] * row.inv[j] * row.inv[j];
            }
            out[i] = -expn[i] * diag / (2.0f * rad[i]);
        }
    }
    gdft_arena_free(mark);
}

/* Error-function tables of the pair geometry: erf and exp(-x^2) at the interpolation points. */

float gdft_erf_table[ERF_PTS], gdft_gto_tbl[ERF_PTS];

__attribute__((constructor)) static void fill_tbls(void) {
    for (int i = 0; i < ERF_PTS; i++) {
        const float x = (float)i / ERF_DENS;
        gdft_erf_table[i] = erff(x);
        gdft_gto_tbl[i] = expf(-x * x);
    }
}

/* SWIG and ISWIG switching functions and their nuclear derivatives. */

/* Distance between two row-major points. */
static inline float pair_dist(const float *a, const float *b) {
    const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return sqrtf(x * x + y * y + z * z);
}

void gdft_swig_sw(const float *pts, const int64_t *own, const float *ctrs, const float *inner_rad,
                         const float *widths, float cut, int64_t npt, int64_t natom, int nthreads,
                         float *sw, float *ratios, float *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            float val = 1.0f;
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == own[p]) continue;
                const float dist = pair_dist(pts + 3 * p, ctrs + 3 * atom);
                const float s = (dist - inner_rad[atom]) / widths[atom];
                const int64_t ent = p * natom + atom;
                if (s < cut) {
                    val = 0.0f;
                    ratios[ent] = curv[ent] = 0.0f;
                } else if (s < 1.0f) {
                    const float fac = s * s * s * (10.0f - 15.0f * s + 6.0f * s * s);
                    const float slp = 30.0f * s * s * (1.0f - s) * (1.0f - s) / widths[atom];
                    const float h1 = 60.0f * s * (1.0f - s) * (1.0f - 2.0f * s) / (widths[atom] * widths[atom]);
                    const float log_slp = slp / fac, ratio = log_slp / dist;
                    val *= fac;
                    ratios[ent] = ratio;
                    curv[ent] = (h1 / fac - log_slp * log_slp - ratio) / (dist * dist);
                }
            }
            sw[p] = val;
        }
}
}

void gdft_iswig_sw(const float *pts, const int64_t *own, const float *ctrs, const float *rad,
                          const float *alpha, float cut, int64_t npt, int64_t natom, int nthreads,
                          float *sw, float *ratios, float *curv) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const float root_pi = sqrtf(M_PI);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            float val = 1.0f;
            const float expn = alpha[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == own[p]) continue;
                const float dist = pair_dist(pts + 3 * p, ctrs + 3 * atom);
                const float inside = expn * (rad[atom] - dist), outside = expn * (rad[atom] + dist);
                /* 1 - (erf(inside) + erf(outside)) / 2 without the cancellation that rounds buried points to zero */
                const float fac = 0.5f * (erfcf(inside) + erfcf(outside));
                const int64_t ent = p * natom + atom;
                if (fac < cut) {
                    val = 0.0f;
                    ratios[ent] = curv[ent] = 0.0f;
                } else {
                    const float exp_inside = expf(-inside * inside), exp_outside = expf(-outside * outside);
                    const float slp = expn / root_pi * (exp_inside - exp_outside);
                    const float h1 =
                        2.0f * expn * expn / root_pi * (inside * exp_inside + outside * exp_outside);
                    const float log_slp = slp / fac, ratio = log_slp / dist;
                    val *= fac;
                    ratios[ent] = ratio;
                    curv[ent] = (h1 / fac - log_slp * log_slp - ratio) / (dist * dist);
                }
            }
            sw[p] = val;
        }
}
}

void gdft_sw_grad(const float *pts, const int64_t *own, const float *ctrs, const float *wtd,
                             const float *ratios, int64_t npt, int64_t natom, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    memset(out, 0, (size_t)(3 * natom) * sizeof(float));
    for (int64_t p = 0; p < npt; p++) {
        const int64_t owner = own[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner) continue;
            const float scl = wtd[p] * ratios[p * natom + atom];
            if (scl == 0.0f) continue;
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                out[3 * atom + axis] += term;
                out[3 * owner + axis] -= term;
            }
        }
    }
}

/* output[atom][axis][point] */
void gdft_switch_deriv(const float *pts, const int64_t *own, const float *ctrs,
                                const float *sw, const float *ratios, int64_t npt, int64_t natom,
                                int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
{
    GDFT_SPAN_WORK("pcm");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < npt; p++) {
            const int64_t owner = own[p];
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner) continue;
                const float scl = sw[p] * ratios[p * natom + atom];
                if (scl == 0.0f) continue;
                for (int axis = 0; axis < 3; axis++) {
                    const float term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    out[(3 * atom + axis) * npt + p] += term;
                    out[(3 * owner + axis) * npt + p] -= term;
                }
            }
        }
}
}

/* output[A][B][a][b] += sum_i c_i d2F_i/dR_Aa dR_Bb */
void gdft_sw_hess(const float *pts, const int64_t *owners, const float *ctrs, const float *wtd,
                            const float *ratios, const float *curv, int64_t npt, int64_t natom,
                            int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(npt * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        float *own = partial + (int64_t)thr_idx() * size;
        float *slopes = gdft_take((size_t)(3 * natom) * sizeof(float)); /* grad ln F of this point */
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npt; p++) {
            const float wt = wtd[p];
            if (wt == 0.0f) continue;
            const int64_t owner = owners[p];
            memset(slopes, 0, (size_t)(3 * natom) * sizeof(float));
            for (int64_t atom = 0; atom < natom; atom++) {
                const float rat = ratios[p * natom + atom];
                if (atom == owner || rat == 0.0f) continue;
                for (int axis = 0; axis < 3; axis++) {
                    const float term = rat * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    slopes[3 * atom + axis] = term;
                    slopes[3 * owner + axis] -= term;
                }
            }
            for (int64_t h0 = 0; h0 < natom; h0++)
                for (int a = 0; a < 3; a++) {
                    const float scl = wt * slopes[3 * h0 + a];
                    if (scl == 0.0f) continue;
                    for (int64_t h1 = 0; h1 < natom; h1++)
                        for (int b = 0; b < 3; b++) own[BLK(h0, h1) + 3 * a + b] += scl * slopes[3 * h1 + b];
                }
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner) continue;
                const float rat = ratios[p * natom + atom], curv_pa = curv[p * natom + atom];
                if (rat == 0.0f && curv_pa == 0.0f) continue;
                float delta[3];
                for (int axis = 0; axis < 3; axis++) delta[axis] = ctrs[3 * atom + axis] - pts[3 * p + axis];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * ((a == b ? rat : 0.0f) + curv_pa * delta[a] * delta[b]);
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
void gdft_pcm_system(const gdft_blas *blas, int64_t n, const float *coul, const float *dl, const float *areas,
                     float scl, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *wtd = gdft_take((size_t)(n * n) * sizeof(float));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) wtd[i * n + j] = areas[i] * coul[i * n + j];
    memcpy(out, coul, (size_t)(n * n) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -scl, dl, n, wtd, n, 1.0f, out, n);
    gdft_arena_free(mark);
}

/* R = -scale (1 - D a / 2 pi) into a row-major (n, n) output: one pass, no temporary. */
void gdft_pcm_rxn(int64_t n, const float *dl, const float *areas, float scl, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    const float fac = scl / (2.0f * (float)M_PI);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            out[i * n + j] = fac * areas[j] * dl[i * n + j] - (i == j ? scl : 0.0f);
}

/* Overwrite the (count, n) row-major surface charges with -scale (v - D (a ∘ v) / 2 pi), or with
 * -scale (v - a ∘ (D^T v) / 2 pi) when transposed is set, in one sgemm and without NumPy temporaries. */
void gdft_pcm_apply(const gdft_blas *blas, int64_t n, int64_t count, const float *dl,
                             const float *areas, float scl, int64_t trans, float *vals) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    const gdft_mark mark = gdft_arena_mark();
    float *wtd = gdft_take((size_t)(n * count) * sizeof(float));
    float *prod = gdft_take((size_t)(n * count) * sizeof(float));
    for (int64_t row = 0; row < count; row++)
        for (int64_t i = 0; i < n; i++) {
            const float val = vals[(int64_t)row * n + i];
            wtd[(int64_t)row * n + i] = trans ? val : areas[i] * val;
        }
    /* The rows of weighted are the columns of the product, so the charge block is the gemm's A operand and D enters
     * transposed in the forward case: (D w^T)^T = w D^T. */
    blas->sgemm(ROW_MAJOR, NO_TRANS, trans ? NO_TRANS : TRANS, count, n, n, 1.0f, wtd, n, dl, n,
                0.0f, prod, n);
    const float denom = 2.0f * (float)M_PI;
    for (int64_t row = 0; row < count; row++)
        for (int64_t i = 0; i < n; i++) {
            const int64_t idx = (int64_t)row * n + i;
            const float scaled = trans ? areas[i] * prod[idx] : prod[idx];
            vals[idx] = -scl * (vals[idx] - scaled / denom);
        }
    gdft_arena_free(mark);
}

/* y = alpha M x + beta y for a row-major (n, n) matrix and one vector, with M transposed when requested. */
void gdft_pcm_mul(const gdft_blas *blas, int64_t n, const float *mat, const float *vec, float alpha, float beta,
                       int64_t trans, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    blas->sgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, NO_TRANS, n, 1, n, alpha, mat, n, vec, 1, beta, out,
                1);
}

/* Nuclear derivatives of S and D applied to a vector. */

/* (dS/dR) v: output[atom][axis][row] accumulates over columns on other atoms */
void gdft_coul_vec(const float *pts, const float *expn, const int64_t *owners, const float *vec,
                         int64_t n, int64_t natom, int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    float *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        float *own = loc + (int64_t)thr_idx() * wid;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            memset(own, 0, (size_t)wid * sizeof(float));
            const int64_t home = owners[i];
            float tot[3] = {0.0f, 0.0f, 0.0f};
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == home) continue;
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float scl = -row.shape[j] * cube * vec[j];
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                for (int axis = 0; axis < 3; axis++) {
                    const float term = scl * sep[axis];
                    tot[axis] += term;
                    own[3 * other + axis] -= term;
                }
            }
            for (int axis = 0; axis < 3; axis++) own[3 * home + axis] += tot[axis];
            for (int64_t row_idx = 0; row_idx < wid; row_idx++)
                out[row_idx * n + i] += own[row_idx];
        }
    }
    gdft_arena_free(mark);
}

/* (dD/dR) v when transposed is 0 (output indexed by row), (dD^T/dR) v otherwise (indexed by column). */
void gdft_dl_vec(const float *pts, const float *nrms, const float *expn, const int64_t *owners,
                              const float *vec, int64_t trans, int64_t n, int64_t natom, int nthreads,
                              float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    float *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(float));
    const float sign = trans ? -1.0f : 1.0f; /* separation r_row - r_column */
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
    GDFT_SPAN_WORK("pcm");
        row_t row = row_take(n);
        float *own = loc + (int64_t)thr_idx() * wid;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            /* the loop index i names the output point; for the transpose it is the column of D */
            fill_row(&c, i, &row);
            memset(own, 0, (size_t)wid * sizeof(float));
            const int64_t home = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == home) continue;
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float phi = row.shape[j] * cube;
                const float psi = (row.r[j] * row.slp[j] - 3.0f * row.shape[j]) * cube * rinv * rinv;
                const float sep[3] = {sign * row.dx[j], sign * row.dy[j], sign * row.dz[j]};
                const float *const dir = nrms + 3 * (trans ? i : j);
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++) proj += sep[axis] * dir[axis];
                /* d/dR of the row owner is +term, of the column owner -term */
                const int64_t row_own = trans ? other : home, col_own = trans ? home : other;
                for (int axis = 0; axis < 3; axis++) {
                    const float term =
                        vec[j] * (phi * dir[axis] + psi * proj * sep[axis]);
                    own[3 * row_own + axis] += term;
                    own[3 * col_own + axis] -= term;
                }
            }
            for (int64_t row_idx = 0; row_idx < wid; row_idx++)
                out[row_idx * n + i] += own[row_idx];
        }
    }
    gdft_arena_free(mark);
}
