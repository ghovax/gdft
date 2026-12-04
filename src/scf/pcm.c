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
#define SATURATED 6.5f
#define ERF_DENS 64 /* table points per unit argument */
#define ERF_PTS 418

/* erf and exp(-x^2) at the table points, filled when the library loads (rows.c) */
static const float gdft_erf_table[ERF_PTS];
static const float gdft_gto_tbl[ERF_PTS];

/* erf(x) and exp(-x^2) for x >= 0 by a sixth-order Taylor series about the nearest table point (errors below 1e-7
 * relative, the float resolution); inlines into vector loops, unlike libm. */
static inline __attribute__((always_inline)) void error_fn(float x, float *val, float *gto) {
    const float clip = x < SATURATED ? x : SATURATED;
    const int idx = (int)(clip * ERF_DENS + 0.5f);
    const float ctr = (float)idx / ERF_DENS, d = clip - ctr;
    float prev = gdft_gto_tbl[idx];
    float term = -2.0f * ctr * d * prev;
    float deriv = prev + term, intg = prev + 0.5f * term;
#define NEXT(n)                                                                      \
    {                                                                                \
        const float next = -2.0f * d * (1.0f / ((n) + 1)) * (ctr * term + d * prev); \
        deriv += next;                                                               \
        intg += next * (1.0f / ((n) + 2));                                           \
        prev = term;                                                                 \
        term = next;                                                                 \
    }
    NEXT(1)
    NEXT(2)
    NEXT(3)
    NEXT(4)
    NEXT(5)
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
    for (int axis = 0; axis < 3; axis++)
        tot += delta[axis] * delta[axis];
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
    float *const xyz[3] = { stor, stor + count, stor + 2 * count };
    float *const expn = stor + 3 * count, *const square = stor + 4 * count;
    for (int64_t i = 0; i < count; i++) {
        const float *pt = pts + 3 * i;
        for (int axis = 0; axis < 3; axis++)
            xyz[axis][i] = pt[axis];
        expn[i] = alpha[i];
        square[i] = alpha[i] * alpha[i];
    }
    return (cloud_t) { count, xyz[0], xyz[1], xyz[2], expn, square };
}

/* Separations, distances, inverses, exponents, and shapes of one point against all points, taken from the arena. */
typedef struct {
    float *dx, *dy, *dz, *r, *inv, *xi, *shape, *slp;
} row_t;

static inline row_t row_take(int64_t count) {
    float *stor = gdft_take((size_t)(8 * count) * sizeof(float));
    row_t row = { stor, stor + count, stor + 2 * count, stor + 3 * count,
        stor + 4 * count, stor + 5 * count, stor + 6 * count, stor + 7 * count };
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
    float *const xyz[3] = { stor, stor + count, stor + 2 * count };
    for (int64_t i = 0; i < count; i++) {
        const float *vec = vecs + 3 * i;
        for (int axis = 0; axis < 3; axis++)
            xyz[axis][i] = vec[axis];
    }
    return (field_t) { xyz[0], xyz[1], xyz[2] };
}

/* Add per-thread (natom, natom, 3, 3) accumulators into the output. */
static inline void add_parts(const float *partial, int64_t size, int nthreads, float *out) {
    for (int t = 0; t < nthreads; t++)
        for (int64_t i = 0; i < size; i++)
            out[i] += partial[(int64_t)t * size + i];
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
            float tot[3] = { 0.0f, 0.0f, 0.0f };
#pragma omp simd reduction(+ : tot[ : 3])
            for (int64_t j = 0; j < n; j++) {
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float scl = -(a * h1[j] + h0[j] * b) * row.shape[j] * cube;
                const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                for (int axis = 0; axis < 3; axis++)
                    tot[axis] += scl * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++)
                out[3 * i + axis] = tot[axis];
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
            float tot[3] = { 0.0f, 0.0f, 0.0f };
#pragma omp simd reduction(+ : tot[ : 3])
            for (int64_t j = 0; j < n; j++) {
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float phi = row.shape[j] * cube;
                const float radial = (row.slp[j] - 3.0f * row.shape[j] * rinv) * cube;
                const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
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
            for (int axis = 0; axis < 3; axis++)
                out[3 * i + axis] = tot[axis];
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
                if (other == atom)
                    continue;
                const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                const float iso = -row.shape[j] * cube;
                const float aniso = (3.0f * row.shape[j] - row.r[j] * row.slp[j]) * cube * rinv * rinv;
                const float wt = h0[i] * h1[j] + h0[j] * h1[i];
                const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * ((a == b ? iso : 0.0f) + aniso * sep[a] * sep[b]);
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
                if (other == atom)
                    continue;
                const float rinv = row.inv[j], r = row.r[j], xi = row.xi[j];
                const float fifth = rinv * rinv * rinv * rinv * rinv;
                const float psi = (r * row.slp[j] - 3.0f * row.shape[j]) * fifth;
                const float chi = (15.0f * row.shape[j] - (5.0f + 2.0f * xi * xi * r * r) * r * row.slp[j]) * fifth * rinv * rinv;
                const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                const float *const dir = nrms + 3 * j;
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++)
                    proj += sep[axis] * dir[axis];
                const float wt = h0[i] * h1[j];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * (psi * (dir[a] * sep[b] + sep[a] * dir[b] + (a == b ? proj : 0.0f)) + chi * proj * sep[a] * sep[b]);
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
                if (info == 0)
                    info = (int)(j + 1);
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
            for (int64_t i = j + 1; i < n; i++)
                col[i] *= inv;
            for (int64_t c = j + 1; c < k1; c++) {
                float *restrict cc = a + c * n;
                const float u = cc[j];
                if (u != 0.0f) {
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
        if (blas->set_threads)
            blas->set_threads(1);
        const int rc = sgetrf_blocked(blas, n, facs, pivots);
        if (blas->set_threads)
            blas->set_threads(saved);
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
                if (atom == owner)
                    continue;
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
                if (atom == owner)
                    continue;
                float r, shape, slp, delta[3];
                nuc_shape(pts + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slp);
                const float cube = r * r * r;
                const float iso = -shape / cube, aniso = (3.0f * shape - r * slp) / (cube * r * r);
                const float wt = wts[p] * chgs[atom];
                for (int axis = 0; axis < 3; axis++)
                    delta[axis] = pts[3 * p + axis] - ctrs[3 * atom + axis];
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
                const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++)
                    proj += sep[axis] * dir[axis];
                out[j] = proj * row.shape[j] * row.inv[j] * row.inv[j] * row.inv[j];
            }
            out[i] = -expn[i] * diag / (2.0f * rad[i]);
        }
    }
    gdft_arena_free(mark);
}

/* Error-function tables of the pair geometry: erf and exp(-x^2) at the interpolation points. */

static const float gdft_erf_table[ERF_PTS] = {
    0.0f, 0.0176294893f, 0.0352503732f, 0.0528540574f, 0.0704319775f, 0.0879755989f, 0.105476446f, 0.122926094f,
    0.140316203f, 0.15763852f, 0.174884886f, 0.192047238f, 0.209117681f, 0.22608839f, 0.242951706f, 0.259700149f,
    0.276326388f, 0.292823255f, 0.309183717f, 0.325401068f, 0.341468632f, 0.357380062f, 0.373129189f, 0.388710052f,
    0.404116899f, 0.419344276f, 0.434386909f, 0.44923979f, 0.463898122f, 0.478357464f, 0.492613465f, 0.50666219f,
    0.520499885f, 0.534123063f, 0.547528446f, 0.560713172f, 0.57367444f, 0.586409926f, 0.598917365f, 0.611194909f,
    0.623240888f, 0.635053873f, 0.646632731f, 0.657976508f, 0.669084668f, 0.679956675f, 0.690592468f, 0.700992048f,
    0.711155653f, 0.72108382f, 0.730777264f, 0.740236998f, 0.749464035f, 0.758459747f, 0.767225683f, 0.775763452f,
    0.784075081f, 0.792162478f, 0.800027907f, 0.807673693f, 0.815102398f, 0.822316647f, 0.829319179f, 0.836112857f,
    0.842700779f, 0.849086046f, 0.855271816f, 0.861261427f, 0.867058277f, 0.872665823f, 0.87808758f, 0.883327186f,
    0.888388216f, 0.893274486f, 0.897989631f, 0.902537405f, 0.906921744f, 0.911146283f, 0.915215015f, 0.919131637f,
    0.92290014f, 0.926524222f, 0.930007815f, 0.933354676f, 0.936568558f, 0.939653337f, 0.942612708f, 0.945450425f,
    0.948170066f, 0.950775385f, 0.953269839f, 0.955657125f, 0.957940578f, 0.960123777f, 0.962210059f, 0.964202762f,
    0.966105163f, 0.967920423f, 0.969651699f, 0.971302092f, 0.972874641f, 0.974372208f, 0.975797713f, 0.977154016f,
    0.978443742f, 0.979669631f, 0.980834246f, 0.98194015f, 0.982989728f, 0.983985364f, 0.984929442f, 0.985824168f,
    0.986671686f, 0.987474084f, 0.988233387f, 0.988951623f, 0.98963064f, 0.990272224f, 0.990878224f, 0.99145031f,
    0.99199003f, 0.992499113f, 0.99297893f, 0.993431032f, 0.993856788f, 0.994257569f, 0.994634569f, 0.994989038f,
    0.995322287f, 0.995635271f, 0.995929182f, 0.996205032f, 0.996463776f, 0.996706367f, 0.996933699f, 0.997146606f,
    0.997345984f, 0.997532547f, 0.997707009f, 0.997870088f, 0.998022497f, 0.998164833f, 0.998297691f, 0.998421669f,
    0.998537302f, 0.998645067f, 0.998745441f, 0.998838902f, 0.998925924f, 0.999006867f, 0.999082148f, 0.999152064f,
    0.999217033f, 0.999277413f, 0.999333382f, 0.999385297f, 0.999433458f, 0.999478102f, 0.999519408f, 0.999557674f,
    0.999593019f, 0.999625802f, 0.999656022f, 0.999684036f, 0.999709845f, 0.999733686f, 0.999755681f, 0.999775946f,
    0.999794602f, 0.999811828f, 0.999827683f, 0.999842286f, 0.999855697f, 0.999868035f, 0.99987942f, 0.999889791f,
    0.999899387f, 0.999908149f, 0.999916196f, 0.999923587f, 0.999930322f, 0.999936521f, 0.999942183f, 0.999947429f,
    0.999952137f, 0.999956489f, 0.999960423f, 0.999964058f, 0.999967337f, 0.999970376f, 0.999973118f, 0.999975622f,
    0.999977887f, 0.999979973f, 0.99998188f, 0.999983609f, 0.999985158f, 0.999986589f, 0.999987841f, 0.999989033f,
    0.999990106f, 0.999991059f, 0.999991953f, 0.999992728f, 0.999993443f, 0.999994099f, 0.999994695f, 0.999995232f,
    0.999995708f, 0.999996126f, 0.999996543f, 0.999996901f, 0.999997199f, 0.999997497f, 0.999997735f, 0.999997973f,
    0.999998212f, 0.999998391f, 0.999998569f, 0.999998689f, 0.999998808f, 0.999998987f, 0.999999046f, 0.999999166f,
    0.999999285f, 0.999999344f, 0.999999404f, 0.999999464f, 0.999999523f, 0.999999583f, 0.999999642f, 0.999999642f,
    0.999999702f, 0.999999762f, 0.999999762f, 0.999999821f, 0.999999821f, 0.999999821f, 0.999999881f, 0.999999881f,
    0.999999881f, 0.999999881f, 0.99999994f, 0.99999994f, 0.99999994f, 0.99999994f, 0.99999994f, 0.99999994f,
    0.99999994f, 0.99999994f, 0.99999994f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f
};

static const float gdft_gto_tbl[ERF_PTS] = {
    1.0f, 0.999755859f, 0.999023914f, 0.997805119f, 0.996101379f, 0.993915081f, 0.991249442f, 0.988108397f,
    0.984496415f, 0.980418861f, 0.975881577f, 0.970891058f, 0.965454578f, 0.959579825f, 0.953275263f, 0.946549833f,
    0.939413071f, 0.931874931f, 0.923946083f, 0.915637493f, 0.906960607f, 0.897927463f, 0.888550282f, 0.878841758f,
    0.868815064f, 0.858483434f, 0.847860575f, 0.836960375f, 0.825797021f, 0.814384818f, 0.802738249f, 0.790871978f,
    0.778800786f, 0.766539454f, 0.754102826f, 0.741505802f, 0.728763342f, 0.715890169f, 0.702901125f, 0.689810812f,
    0.676633835f, 0.663384557f, 0.650077283f, 0.636725903f, 0.623344302f, 0.609946072f, 0.596544445f, 0.583152473f,
    0.569782853f, 0.556447923f, 0.543159902f, 0.529930294f, 0.516770601f, 0.503691673f, 0.49070406f, 0.477817982f,
    0.465043187f, 0.452388972f, 0.439864278f, 0.427477539f, 0.415236831f, 0.403149724f, 0.391223401f, 0.379464537f,
    0.36787945f, 0.356473953f, 0.345253438f, 0.334222853f, 0.323386759f, 0.312749267f, 0.302314013f, 0.292084277f,
    0.282062948f, 0.27225247f, 0.26265496f, 0.253272057f, 0.244105145f, 0.23515515f, 0.226422727f, 0.217908144f,
    0.209611386f, 0.201532096f, 0.193669617f, 0.186023042f, 0.178591132f, 0.171372458f, 0.164365277f, 0.15756765f,
    0.150977418f, 0.144592196f, 0.138409436f, 0.132426366f, 0.126640081f, 0.121047497f, 0.115645409f, 0.110430472f,
    0.105399221f, 0.100548089f, 0.0958734155f, 0.0913714468f, 0.087038368f, 0.0828703046f, 0.0788633227f, 0.0750134438f,
    0.0713166818f, 0.0677689984f, 0.064366363f, 0.0611047298f, 0.0579800531f, 0.054988306f, 0.0521254726f, 0.049387563f,
    0.0467706211f, 0.0442707241f, 0.0418839939f, 0.0396065898f, 0.0374347344f, 0.0353647023f, 0.0333928317f, 0.0315155126f,
    0.0297292173f, 0.0280304775f, 0.0264159031f, 0.0248821769f, 0.0234260596f, 0.0220443867f, 0.0207340792f, 0.0194921363f,
    0.0183156393f, 0.0172017496f, 0.0161477178f, 0.0151508711f, 0.0142086232f, 0.0133184697f, 0.0124779893f, 0.0116848415f,
    0.0109367678f, 0.010231589f, 0.00956720579f, 0.00894159731f, 0.0083528189f, 0.00779900001f, 0.00727834646f, 0.00678913575f,
    0.00632971525f, 0.00589850312f, 0.00549398409f, 0.00511470903f, 0.00475929258f, 0.00442641182f, 0.00411480386f, 0.00382326543f,
    0.00355064846f, 0.00329586072f, 0.00305786263f, 0.00283566583f, 0.00262833107f, 0.00243496662f, 0.0022547266f, 0.00208680914f,
    0.00193045416f, 0.00178494235f, 0.00164959324f, 0.00152376317f, 0.00140684424f, 0.00129826239f, 0.00119747629f, 0.00110397511f,
    0.00101727783f, 0.000936931465f, 0.000862509769f, 0.000793611922f, 0.000729861145f, 0.000670903828f, 0.000616407953f, 0.000566062168f,
    0.000519574678f, 0.000476672139f, 0.000437098672f, 0.000400614983f, 0.000366997236f, 0.000336036406f, 0.000307537324f, 0.000281317858f,
    0.000257208128f, 0.000235049854f, 0.000214695654f, 0.000196008303f, 0.000178860166f, 0.000163132587f, 0.000148715335f, 0.000135506067f,
    0.000123409802f, 0.000112338479f, 0.000102210455f, 9.29501475e-05f, 8.44875613e-05f, 7.6757955e-05f, 6.97014766e-05f, 6.32628144e-05f,
    5.73908874e-05f, 5.20385693e-05f, 4.71623789e-05f, 4.27222367e-05f, 3.86812244e-05f, 3.50053451e-05f, 3.16633232e-05f, 2.86263876e-05f,
    2.58680993e-05f, 2.33641767e-05f, 2.10923208e-05f, 1.9032077e-05f, 1.71646898e-05f, 1.54729678e-05f, 1.39411723e-05f, 1.25548895e-05f,
    1.13009364e-05f, 1.01672595e-05f, 9.14284374e-06f, 8.21763206e-06f, 7.3824408e-06f, 6.62889624e-06f, 5.94936228e-06f, 5.33688126e-06f,
    4.7851172e-06f, 4.28830435e-06f, 3.84119676e-06f, 3.43902593e-06f, 3.07745927e-06f, 2.75256184e-06f, 2.46076297e-06f, 2.19882395e-06f,
    1.96380824e-06f, 1.75305536e-06f, 1.56415615e-06f, 1.39493045e-06f, 1.2434059e-06f, 1.10779968e-06f, 9.86500936e-07f, 8.78054948e-07f,
    7.81148913e-07f, 6.94598668e-07f, 6.17336525e-07f, 5.48400635e-07f, 4.86924762e-07f, 4.32129298e-07f, 3.83312965e-07f, 3.39845286e-07f,
    3.01159758e-07f, 2.66747605e-07f, 2.3615226e-07f, 2.08964067e-07f, 1.84815789e-07f, 1.63378331e-07f, 1.44356989e-07f, 1.27487937e-07f,
    1.12535176e-07f, 9.92877034e-08f, 8.75569341e-08f, 7.71744624e-08f, 6.79899301e-08f, 5.98692083e-08f, 5.26926911e-08f, 4.63537866e-08f,
    4.07575378e-08f, 3.58194292e-08f, 3.14642428e-08f, 2.76251004e-08f, 2.42425564e-08f, 2.12637996e-08f, 1.86419467e-08f, 1.63353953e-08f,
    1.43072416e-08f, 1.25247812e-08f, 1.09590355e-08f, 9.58434487e-09f, 8.37800318e-09f, 7.31992289e-09f, 6.39234887e-09f, 5.57959101e-09f,
    4.86779372e-09f, 4.24472901e-09f, 3.69960773e-09f, 3.2229186e-09f, 2.80627943e-09f, 2.44230813e-09f, 2.1245059e-09f, 1.8471551e-09f,
    1.60522806e-09f, 1.39430589e-09f, 1.21050703e-09f, 1.05042364e-09f, 9.11065556e-10f, 7.89810162e-10f, 6.84358625e-10f, 5.92696947e-10f,
    5.13061704e-10f, 4.43909492e-10f, 3.83890392e-10f, 3.31824124e-10f, 2.86679513e-10f, 2.47555892e-10f, 2.13667181e-10f, 1.84327581e-10f,
    1.58939098e-10f, 1.36980621e-10f, 1.17998222e-10f, 1.01596731e-10f, 8.74323045e-11f, 7.52059318e-11f, 6.46576889e-11f, 5.55617878e-11f,
    4.77221734e-11f, 4.09686937e-11f, 3.51537757e-11f, 3.01494767e-11f, 2.58449408e-11f, 2.21441615e-11f, 1.89640404e-11f, 1.62326871e-11f,
    1.38879437e-11f, 1.18760878e-11f, 1.01507188e-11f, 8.67177771e-12f, 7.40469925e-12f, 6.31967395e-12f, 5.39100622e-12f, 4.59656011e-12f,
    3.91727449e-12f, 3.33674473e-12f, 2.84086058e-12f, 2.41749069e-12f, 2.05621089e-12f, 1.74806827e-12f, 1.48537844e-12f, 1.26154794e-12f,
    1.07092319e-12f, 9.0865889e-13f, 7.70604175e-13f, 6.53205409e-13f, 5.53421621e-13f, 4.68651973e-13f, 3.96673037e-13f, 3.35585238e-13f,
    2.83766419e-13f, 2.39831972e-13f, 2.02600754e-13f, 1.7106573e-13f, 1.44368661e-13f, 1.21778537e-13f, 1.02673065e-13f, 8.65227418e-14f,
    7.28772443e-14f, 6.13538083e-14f, 5.16272612e-14f, 4.34214737e-14f, 3.65021124e-14f, 3.06703956e-14f, 2.57577959e-14f, 2.1621507e-14f,
    1.81405794e-14f, 1.52126304e-14f, 1.27510332e-14f, 1.06825373e-14f, 8.94522781e-15f, 7.4868014e-15f, 6.26309714e-15f, 5.23684769e-15f,
    4.37661839e-15f, 3.65590897e-15f, 3.05238974e-15f, 2.54725571e-15f, 2.12467775e-15f, 1.77133838e-15f, 1.4760393e-15f, 1.22936901e-15f,
    1.02342142e-15f, 8.51559015e-16f, 7.08211394e-16f, 5.88706745e-16f, 4.89128599e-16f, 4.06195444e-16f, 3.37159162e-16f, 2.79719555e-16f,
    2.3195227e-16f, 1.92248249e-16f, 1.59262708e-16f, 1.31872349e-16f, 1.09139342e-16f, 9.02810993e-17f, 7.46449307e-17f, 6.16867295e-17f,
    5.09531544e-17f, 4.20666936e-17f, 3.47131175e-17f, 2.86310173e-17f, 2.3603038e-17f, 1.94485382e-17f, 1.60174724e-17f, 1.31852664e-17f,
    1.08485523e-17f, 8.92159786e-18f, 7.33333332e-18f, 6.02487587e-18f, 4.94746568e-18f, 4.06074171e-18f, 3.33131668e-18f, 2.73158303e-18f,
    2.23872545e-18f, 1.83389809e-18f, 1.50154209e-18f, 1.22881857e-18f, 1.0051386e-18f, 8.21773385e-19f, 6.71531122e-19f, 5.48489299e-19f,
    4.47773235e-19f, 3.65372656e-19f
};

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
                if (atom == own[p])
                    continue;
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
                if (atom == own[p])
                    continue;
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
                    const float h1 = 2.0f * expn * expn / root_pi * (inside * exp_inside + outside * exp_outside);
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
            if (atom == owner)
                continue;
            const float scl = wtd[p] * ratios[p * natom + atom];
            if (scl == 0.0f)
                continue;
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                out[3 * atom + axis] += term;
                /* fixed extra spheres (owner < 0) hold still: no reaction row */
                if (owner >= 0)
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
                if (atom == owner)
                    continue;
                const float scl = sw[p] * ratios[p * natom + atom];
                if (scl == 0.0f)
                    continue;
                for (int axis = 0; axis < 3; axis++) {
                    const float term = scl * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    out[(3 * atom + axis) * npt + p] += term;
                    if (owner >= 0)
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
            if (wt == 0.0f)
                continue;
            const int64_t owner = owners[p];
            memset(slopes, 0, (size_t)(3 * natom) * sizeof(float));
            for (int64_t atom = 0; atom < natom; atom++) {
                const float rat = ratios[p * natom + atom];
                if (atom == owner || rat == 0.0f)
                    continue;
                for (int axis = 0; axis < 3; axis++) {
                    const float term = rat * (ctrs[3 * atom + axis] - pts[3 * p + axis]);
                    slopes[3 * atom + axis] = term;
                    if (owner >= 0)
                        slopes[3 * owner + axis] -= term;
                }
            }
            for (int64_t h0 = 0; h0 < natom; h0++)
                for (int a = 0; a < 3; a++) {
                    const float scl = wt * slopes[3 * h0 + a];
                    if (scl == 0.0f)
                        continue;
                    for (int64_t h1 = 0; h1 < natom; h1++)
                        for (int b = 0; b < 3; b++)
                            own[BLK(h0, h1) + 3 * a + b] += scl * slopes[3 * h1 + b];
                }
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner)
                    continue;
                const float rat = ratios[p * natom + atom], curv_pa = curv[p * natom + atom];
                if (rat == 0.0f && curv_pa == 0.0f)
                    continue;
                float delta[3];
                for (int axis = 0; axis < 3; axis++)
                    delta[axis] = ctrs[3 * atom + axis] - pts[3 * p + axis];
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
        for (int64_t j = 0; j < n; j++)
            wtd[i * n + j] = areas[i] * coul[i * n + j];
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
    (void)blas;
    if (!trans) {
        for (int64_t i = 0; i < n; i++) {
            const float *restrict row = mat + i * n;
            float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
            for (int64_t j = 0; j < n; j++)
                acc += row[j] * vec[j];
            out[i] = beta == 0.0f ? alpha * acc : alpha * acc + beta * out[i];
        }
    } else {
        if (beta == 0.0f) {
            memset(out, 0, (size_t)n * sizeof(float));
        } else if (beta != 1.0f) {
            for (int64_t j = 0; j < n; j++)
                out[j] *= beta;
        }
        for (int64_t i = 0; i < n; i++) {
            const float a = alpha * vec[i];
            if (a == 0.0f)
                continue;
            const float *restrict row = mat + i * n;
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
void gdft_coul_vec(const float *pts, const float *expn, const int64_t *owners, const float *vec,
    int64_t n, int64_t natom, int nthreads, float *out) {
    GDFT_SPAN_FN("pcm");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(pts, expn, n);
    float *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(float));
    int64_t *off0 = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *off1 = gdft_take((size_t)natom * sizeof(int64_t));
    const int contig = pcm_atom_ranges(owners, n, natom, off0, off1);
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
            if (contig) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
                const float *restrict r_inv = row.inv, *restrict r_shp = row.shape;
                const float *restrict r_dx = row.dx, *restrict r_dy = row.dy, *restrict r_dz = row.dz;
                for (int64_t b = 0; b < natom; b++) {
                    if (b == home)
                        continue;
                    const int64_t j0 = off0[b], j1 = off1[b];
                    if (j0 >= j1)
                        continue;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2)
                    for (int64_t j = j0; j < j1; j++) {
                        const float rinv = r_inv[j], cube = rinv * rinv * rinv;
                        const float scl = -r_shp[j] * cube * vec[j];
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
                float tot[3] = { 0.0f, 0.0f, 0.0f };
                for (int64_t j = 0; j < n; j++) {
                    const int64_t other = owners[j];
                    if (other == home)
                        continue;
                    const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                    const float scl = -row.shape[j] * cube * vec[j];
                    const float sep[3] = { row.dx[j], row.dy[j], row.dz[j] };
                    for (int axis = 0; axis < 3; axis++) {
                        const float term = scl * sep[axis];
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
    int64_t *off0 = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *off1 = gdft_take((size_t)natom * sizeof(int64_t));
    const int contig = pcm_atom_ranges(owners, n, natom, off0, off1);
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
            if (contig) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
                const float *restrict r_inv = row.inv, *restrict r_shp = row.shape;
                const float *restrict r_r = row.r, *restrict r_slp = row.slp;
                const float *restrict r_dx = row.dx, *restrict r_dy = row.dy, *restrict r_dz = row.dz;
                if (trans) {
                    const float d0 = nrms[3 * i + 0], d1 = nrms[3 * i + 1], d2 = nrms[3 * i + 2];
                    for (int64_t b = 0; b < natom; b++) {
                        if (b == home)
                            continue;
                        const int64_t j0 = off0[b], j1 = off1[b];
                        if (j0 >= j1)
                            continue;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2)
                        for (int64_t j = j0; j < j1; j++) {
                            const float rinv = r_inv[j], rinv2 = rinv * rinv, cube = rinv2 * rinv;
                            const float phi = r_shp[j] * cube;
                            const float psi = (r_r[j] * r_slp[j] - 3.0f * r_shp[j]) * cube * rinv2;
                            const float sx = -r_dx[j], sy = -r_dy[j], sz = -r_dz[j];
                            const float proj = sx * d0 + sy * d1 + sz * d2;
                            const float vj = vec[j], vp = vj * psi * proj, vf = vj * phi;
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
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2)
                        for (int64_t j = j0; j < j1; j++) {
                            const float rinv = r_inv[j], rinv2 = rinv * rinv, cube = rinv2 * rinv;
                            const float phi = r_shp[j] * cube;
                            const float psi = (r_r[j] * r_slp[j] - 3.0f * r_shp[j]) * cube * rinv2;
                            const float sx = r_dx[j], sy = r_dy[j], sz = r_dz[j];
                            const float d0 = nrms[3 * j + 0], d1 = nrms[3 * j + 1], d2 = nrms[3 * j + 2];
                            const float proj = sx * d0 + sy * d1 + sz * d2;
                            const float vj = vec[j], vp = vj * psi * proj, vf = vj * phi;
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
                    const float rinv = row.inv[j], cube = rinv * rinv * rinv;
                    const float phi = row.shape[j] * cube;
                    const float psi = (row.r[j] * row.slp[j] - 3.0f * row.shape[j]) * cube * rinv * rinv;
                    const float sep[3] = { sign * row.dx[j], sign * row.dy[j], sign * row.dz[j] };
                    const float *const dir = nrms + 3 * (trans ? i : j);
                    float proj = 0.0f;
                    for (int axis = 0; axis < 3; axis++)
                        proj += sep[axis] * dir[axis];
                    const int64_t row_own = trans ? other : home, col_own = trans ? home : other;
                    for (int axis = 0; axis < 3; axis++) {
                        const float term = vec[j] * (phi * dir[axis] + psi * proj * sep[axis]);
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
