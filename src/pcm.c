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
#define ERF_DENSITY 64 /* table points per unit argument */
#define ERF_POINTS 418

/* erf and exp(-x^2) at the table points, filled when the library loads (rows.c) */
extern float gdft_erf_table[ERF_POINTS], gdft_gto_tbl[ERF_POINTS];

/* erf(x) and exp(-x^2) for x >= 0 by a sixth-order Taylor series about the nearest table point (errors below 1e-7
 * relative, the float resolution); inlines into vector loops, unlike libm. */
static inline __attribute__((always_inline)) void error_function(float x, float *val, float *gto) {
    const float clip = x < SATURATED ? x : SATURATED;
    const int idx = (int)(clip * ERF_DENSITY + 0.5f);
    const float ctr = (float)idx / ERF_DENSITY, d = clip - ctr;
    float prev = gdft_gto_tbl[idx];
    float term = -2.0f * ctr * d * prev;
    float deriv = prev + term, integral = prev + 0.5f * term;
#define NEXT(n)                                                                                                        \
    {                                                                                                                  \
        const float next = -2.0f * d * (1.0f / ((n) + 1)) * (ctr * term + d * prev);                            \
        deriv += next;                                                                                            \
        integral += next * (1.0f / ((n) + 2));                                                                         \
        prev = term;                                                                                               \
        term = next;                                                                                                   \
    }
    NEXT(1) NEXT(2) NEXT(3) NEXT(4) NEXT(5)
#undef NEXT
    *val = x < SATURATED ? gdft_erf_table[idx] + 1.12837916709551257390f * d * integral : 1.0f;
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
static inline __attribute__((always_inline)) void smooth_shape(float xi, float r, float *shape, float *slope) {
    const float root_pi_inv = 0.56418958354775628695f;
    const float scl = xi * r;
    float val, gto;
    error_function(scl, &val, &gto);
    gto *= root_pi_inv;
    *shape = val - 2.0f * scl * gto;
    *slope = 4.0f * xi * scl * scl * gto;
}

/* The surface points in structure-of-arrays form, taken from the per-thread arena; the caller releases the mark. */
typedef struct {
    int64_t cnt;
    const float *x, *y, *z, *expo, *square;
} cloud_t;

static inline cloud_t cloud_take(const float *points, const float *expn, int64_t count) {
    float *storage = gdft_take((size_t)(5 * count) * sizeof(float));
    float *const xyz[3] = {storage, storage + count, storage + 2 * count};
    float *const exponent = storage + 3 * count, *const square = storage + 4 * count;
    for (int64_t i = 0; i < count; i++) {
        const float *point = points + 3 * i;
        for (int axis = 0; axis < 3; axis++) xyz[axis][i] = point[axis];
        exponent[i] = expn[i];
        square[i] = expn[i] * expn[i];
    }
    return (cloud_t){count, xyz[0], xyz[1], xyz[2], exponent, square};
}

/* Separations, distances, inverses, exponents, and shapes of one point against all points, taken from the arena. */
typedef struct {
    float *dx, *dy, *dz, *r, *inv, *xi, *shape, *slp;
} row_t;

static inline row_t row_take(int64_t count) {
    float *storage = gdft_take((size_t)(8 * count) * sizeof(float));
    row_t row = {storage,       storage + count,     storage + 2 * count, storage + 3 * count,
               storage + 4 * count, storage + 5 * count, storage + 6 * count, storage + 7 * count};
    return row;
}

/* Fill the separation point[i] - point[j], the distance, the pair exponent, and the smeared-Gaussian shape and slope of
 * every column; the diagonal is left with zero inverse and shape, so it contributes nothing. */
static inline void fill_row(const cloud_t *c, int64_t i, row_t *row) {
    const int64_t n = c->cnt;
    const float x = c->x[i], y = c->y[i], z = c->z[i], exponent = c->expo[i], square = c->square[i];
#pragma omp simd
    for (int64_t j = 0; j < n; j++) {
        const float dx = x - c->x[j], dy = y - c->y[j], dz = z - c->z[j];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
        row->dx[j] = dx, row->dy[j] = dy, row->dz[j] = dz, row->r[j] = r;
        row->inv[j] = 1.0f / r;
        const float xi = exponent * c->expo[j] / sqrtf(square + c->square[j]);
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
    float *storage = gdft_take((size_t)(3 * count) * sizeof(float));
    float *const xyz[3] = {storage, storage + count, storage + 2 * count};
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

#define BLOCK(first, second) ((((first) * natom + (second)) * 9))

#endif

/* Point derivatives of a^T S b and a^T D b. */

void gdft_coul_frc(const float *points, const float *expn, const float *first, const float *second,
                         int64_t n, int nthreads, float *out) {
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const float a = first[i], b = second[i];
            float tot[3] = {0.0f, 0.0f, 0.0f};
#pragma omp simd reduction(+ : tot[:3])
            for (int64_t j = 0; j < n; j++) {
                const float inverse = row.inv[j], cube = inverse * inverse * inverse;
                const float scl = -(a * second[j] + first[j] * b) * row.shape[j] * cube;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                for (int axis = 0; axis < 3; axis++) tot[axis] += scl * sep[axis];
            }
            for (int axis = 0; axis < 3; axis++) out[3 * i + axis] = tot[axis];
        }
    }
    gdft_arena_free(mark);
}

void gdft_dl_frc(const float *points, const float *normals, const float *expn, const float *first,
                              const float *second, int64_t n, int nthreads, float *out) {
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const float *const own = normals + 3 * i;
            const float a = first[i], b = second[i];
            float tot[3] = {0.0f, 0.0f, 0.0f};
#pragma omp simd reduction(+ : tot[:3])
            for (int64_t j = 0; j < n; j++) {
                const float inverse = row.inv[j], cube = inverse * inverse * inverse;
                const float phi = row.shape[j] * cube;
                const float radial = (row.slp[j] - 3.0f * row.shape[j] * inverse) * cube;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                const float *const dir = normals + 3 * j;
                float outgoing = 0.0f, incoming = 0.0f;
                for (int axis = 0; axis < 3; axis++) {
                    outgoing += sep[axis] * dir[axis];
                    incoming -= sep[axis] * own[axis];
                }
                const float forward = a * second[j], backward = first[j] * b;
                const float along = (forward * outgoing + backward * incoming) * radial * inverse;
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
void gdft_coul_hess(const float *points, const float *expn, const int64_t *owners, const float *first,
                         const float *second, int64_t n, int64_t natom, int nthreads, float *out) {
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        row_t row = row_take(n);
        float *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom) continue;
                const float inverse = row.inv[j], cube = inverse * inverse * inverse;
                const float iso = -row.shape[j] * cube;
                const float anisotropic = (3.0f * row.shape[j] - row.r[j] * row.slp[j]) * cube * inverse * inverse;
                const float wt = first[i] * second[j] + first[j] * second[i];
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term =
                            wt * ((a == b ? iso : 0.0f) + anisotropic * sep[a] * sep[b]);
                        own[BLOCK(atom, atom) + 3 * a + b] += term;
                        own[BLOCK(atom, other) + 3 * a + b] -= term;
                    }
            }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* a^T (d2D) b into output[A][B][a][b]. */
void gdft_dl_hess(const float *points, const float *normals, const float *expn, const int64_t *owners,
                              const float *first, const float *second, int64_t n, int64_t natom, int nthreads,
                              float *out) {
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        row_t row = row_take(n);
        float *own = partial + (int64_t)thr_idx() * size;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            const int64_t atom = owners[i];
            for (int64_t j = 0; j < n; j++) {
                const int64_t other = owners[j];
                if (other == atom) continue;
                const float inverse = row.inv[j], r = row.r[j], xi = row.xi[j];
                const float fifth = inverse * inverse * inverse * inverse * inverse;
                const float psi = (r * row.slp[j] - 3.0f * row.shape[j]) * fifth;
                const float chi =
                    (15.0f * row.shape[j] - (5.0f + 2.0f * xi * xi * r * r) * r * row.slp[j]) * fifth * inverse * inverse;
                const float sep[3] = {row.dx[j], row.dy[j], row.dz[j]};
                const float *const dir = normals + 3 * j;
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++) proj += sep[axis] * dir[axis];
                const float wt = first[i] * second[j];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * (psi * (dir[a] * sep[b] +
                                                             sep[a] * dir[b] +
                                                             (a == b ? proj : 0.0f)) +
                                                      chi * proj * sep[a] * sep[b]);
                        own[BLOCK(atom, atom) + 3 * a + b] += term;
                        own[BLOCK(atom, other) + 3 * a + b] -= term;
                        own[BLOCK(other, other) + 3 * a + b] += term;
                        own[BLOCK(other, atom) + 3 * a + b] -= term;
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
int gdft_pcm_fac(const gdft_blas *blas, int64_t n, const float *mat, float *facs, int64_t *pivots) {
    memcpy(facs, mat, (size_t)(n * n) * sizeof(float));
    int64_t info = 0;
    blas->sgetrf(&n, &n, facs, &n, pivots, &info);
    return (int)info;
}

/* Overwrite the (count, n) row-major right-hand sides of matrix x = right, or of matrix^T x = right when transposed
 * is set, with the solution. Row-major rows of n floats are the column-major stack of nrhs = count with ldb = n, so
 * the block goes to LAPACK unchanged, and every right-hand side rides in one threaded call. */
int gdft_pcm_solve(const gdft_blas *blas, int64_t n, int64_t count, const float *facs, const int64_t *pivots,
                   float *right, int64_t trans) {
    const char side = trans ? 'N' : 'T';
    int64_t info = 0;
    blas->sgetrs(&side, &n, &count, facs, &n, pivots, right, &n, &info, 1);
    return (int)info;
}

/* Potential of the point nuclei at the surface charges and its derivatives. */

static void nuc_shape(const float *point, const float *ctr, float exponent, float *dist, float *shape,
                          float *slope) {
    const float r = sqrtf(square_dist(point, ctr)), scaled = exponent * r;
    *dist = r;
    float val, gto;
    error_function(scaled, &val, &gto);
    gto *= 0.56418958354775628695f;
    *shape = val - 2.0f * scaled * gto;
    *slope = 4.0f * exponent * scaled * scaled * gto;
}

void gdft_nuc_vpot(const float *points, const float *expn, const float *ctrs, const float *chgs,
                            int64_t npoint, int64_t natom, int nthreads, float *out) {
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        float tot = 0.0f;
        for (int64_t atom = 0; atom < natom; atom++) {
            const float r = sqrtf(square_dist(points + 3 * p, ctrs + 3 * atom));
            const float scl = expn[p] * r;
            float val, gaussian;
            error_function(scl, &val, &gaussian);
            tot += chgs[atom] * val / r;
        }
        out[p] = tot;
    }
}

void gdft_nuc_frc(const float *points, const float *expn, const float *ctrs, const float *chgs,
                         const float *wts, int64_t npoint, int64_t natom, float *atom_rows, float *point_rows) {
    memset(atom_rows, 0, (size_t)(3 * natom) * sizeof(float));
    memset(point_rows, 0, (size_t)(3 * npoint) * sizeof(float));
    for (int64_t p = 0; p < npoint; p++)
        for (int64_t atom = 0; atom < natom; atom++) {
            float r, shape, slope;
            nuc_shape(points + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slope);
            const float scl = wts[p] * chgs[atom] * shape / (r * r * r);
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (points[3 * p + axis] - ctrs[3 * atom + axis]);
                atom_rows[3 * atom + axis] += term;
                point_rows[3 * p + axis] -= term;
            }
        }
}

/* dv_nuc/dR into output[atom][axis][point] */
void gdft_nuc_v1(const float *points, const float *expn, const int64_t *owners,
                                  const float *ctrs, const float *chgs, int64_t npoint, int64_t natom,
                                  int nthreads, float *out) {
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        const int64_t owner = owners[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner) continue;
            float r, shape, slope;
            nuc_shape(points + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slope);
            const float scl = chgs[atom] * shape / (r * r * r);
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (points[3 * p + axis] - ctrs[3 * atom + axis]);
                float *tgt = out + (int64_t)(3 * atom + axis) * npoint + p;
                *tgt += term;
                float *src = out + (int64_t)(3 * owner + axis) * npoint + p;
                *src -= term;
            }
        }
    }
}

/* sum_g q_g d2v_nuc/dR_A dR_B into output[A][B][a][b] */
void gdft_nuc_vh(const float *points, const float *expn, const int64_t *owners,
                                    const float *ctrs, const float *chgs, const float *wts, int64_t npoint,
                                    int64_t natom, int nthreads, float *out) {
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        float *own = partial + (int64_t)thr_idx() * size;
        const int64_t owner = owners[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner) continue;
            float r, shape, slope, delta[3];
            nuc_shape(points + 3 * p, ctrs + 3 * atom, expn[p], &r, &shape, &slope);
            const float cube = r * r * r;
            const float iso = -shape / cube, anisotropic = (3.0f * shape - r * slope) / (cube * r * r);
            const float wt = wts[p] * chgs[atom];
            for (int axis = 0; axis < 3; axis++) delta[axis] = points[3 * p + axis] - ctrs[3 * atom + axis];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    const float term = wt * ((a == b ? iso : 0.0f) + anisotropic * delta[a] * delta[b]);
                    own[BLOCK(atom, atom) + 3 * a + b] += term;
                    own[BLOCK(atom, owner) + 3 * a + b] -= term;
                    own[BLOCK(owner, owner) + 3 * a + b] += term;
                    own[BLOCK(owner, atom) + 3 * a + b] -= term;
                }
        }
    }
    add_parts(partial, size, nthreads, out);
    gdft_arena_free(mark);
}

/* The smeared Coulomb operator S and the double-layer operator D. */

void gdft_coul_op(const float *points, const float *expn, const float *sw, int64_t n,
                           int nthreads, float *output) {
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    const float diag = sqrtf(2.0f / (float)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i = 0; i < n; i++) {
        float *restrict out = output + i * n;
        const float x = c.x[i], y = c.y[i], z = c.z[i], exponent = c.expo[i], square = c.square[i];
#pragma omp simd
        for (int64_t j = 0; j < n; j++) {
            const float dx = x - c.x[j], dy = y - c.y[j], dz = z - c.z[j];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz);
            const float inverse = r > 0.0f ? 1.0f / r : 0.0f;
            const float xi = exponent * c.expo[j] / sqrtf(square + c.square[j]);
            float val, gaussian;
            error_function(xi * r, &val, &gaussian);
            out[j] = val * inverse;
        }
        out[i] = exponent * diag / sw[i];
    }
    gdft_arena_free(mark);
}

void gdft_dl_op(const float *points, const float *normals, const float *expn,
                                const float *rad, int64_t n, int nthreads, float *output) {
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    const float diag = sqrtf(2.0f / (float)M_PI);
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
        row_t row = row_take(n);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            fill_row(&c, i, &row);
            float *restrict out = output + i * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++) {
                const float *const dir = normals + 3 * j;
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

float gdft_erf_table[ERF_POINTS], gdft_gto_tbl[ERF_POINTS];

__attribute__((constructor)) static void fill_tbls(void) {
    for (int i = 0; i < ERF_POINTS; i++) {
        const float x = (float)i / ERF_DENSITY;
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

void gdft_swig_sw(const float *points, const int64_t *owners, const float *ctrs, const float *inner_rad,
                         const float *widths, float cut, int64_t npoint, int64_t natom, int nthreads,
                         float *sw, float *ratios, float *curv) {
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        float val = 1.0f;
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owners[p]) continue;
            const float dist = pair_dist(points + 3 * p, ctrs + 3 * atom);
            const float s = (dist - inner_rad[atom]) / widths[atom];
            const int64_t ent = p * natom + atom;
            if (s < cut) {
                val = 0.0f;
                ratios[ent] = curv[ent] = 0.0f;
            } else if (s < 1.0f) {
                const float fac = s * s * s * (10.0f - 15.0f * s + 6.0f * s * s);
                const float slope = 30.0f * s * s * (1.0f - s) * (1.0f - s) / widths[atom];
                const float second = 60.0f * s * (1.0f - s) * (1.0f - 2.0f * s) / (widths[atom] * widths[atom]);
                const float log_slp = slope / fac, ratio = log_slp / dist;
                val *= fac;
                ratios[ent] = ratio;
                curv[ent] = (second / fac - log_slp * log_slp - ratio) / (dist * dist);
            }
        }
        sw[p] = val;
    }
}

void gdft_iswig_sw(const float *points, const int64_t *owners, const float *ctrs, const float *rad,
                          const float *expn, float cut, int64_t npoint, int64_t natom, int nthreads,
                          float *sw, float *ratios, float *curv) {
    const float root_pi = sqrtf(M_PI);
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        float val = 1.0f;
        const float exponent = expn[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owners[p]) continue;
            const float dist = pair_dist(points + 3 * p, ctrs + 3 * atom);
            const float inside = exponent * (rad[atom] - dist), outside = exponent * (rad[atom] + dist);
            /* 1 - (erf(inside) + erf(outside)) / 2 without the cancellation that rounds buried points to zero */
            const float fac = 0.5f * (erfcf(inside) + erfcf(outside));
            const int64_t ent = p * natom + atom;
            if (fac < cut) {
                val = 0.0f;
                ratios[ent] = curv[ent] = 0.0f;
            } else {
                const float exp_inside = expf(-inside * inside), exp_outside = expf(-outside * outside);
                const float slope = exponent / root_pi * (exp_inside - exp_outside);
                const float second =
                    2.0f * exponent * exponent / root_pi * (inside * exp_inside + outside * exp_outside);
                const float log_slp = slope / fac, ratio = log_slp / dist;
                val *= fac;
                ratios[ent] = ratio;
                curv[ent] = (second / fac - log_slp * log_slp - ratio) / (dist * dist);
            }
        }
        sw[p] = val;
    }
}

void gdft_sw_grad(const float *points, const int64_t *owners, const float *ctrs, const float *weighted,
                             const float *ratios, int64_t npoint, int64_t natom, float *out) {
    memset(out, 0, (size_t)(3 * natom) * sizeof(float));
    for (int64_t p = 0; p < npoint; p++) {
        const int64_t owner = owners[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner) continue;
            const float scl = weighted[p] * ratios[p * natom + atom];
            if (scl == 0.0f) continue;
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (ctrs[3 * atom + axis] - points[3 * p + axis]);
                out[3 * atom + axis] += term;
                out[3 * owner + axis] -= term;
            }
        }
    }
}

/* output[atom][axis][point] */
void gdft_switch_deriv(const float *points, const int64_t *owners, const float *ctrs,
                                const float *sw, const float *ratios, int64_t npoint, int64_t natom,
                                int nthreads, float *out) {
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t p = 0; p < npoint; p++) {
        const int64_t owner = owners[p];
        for (int64_t atom = 0; atom < natom; atom++) {
            if (atom == owner) continue;
            const float scl = sw[p] * ratios[p * natom + atom];
            if (scl == 0.0f) continue;
            for (int axis = 0; axis < 3; axis++) {
                const float term = scl * (ctrs[3 * atom + axis] - points[3 * p + axis]);
                out[(3 * atom + axis) * npoint + p] += term;
                out[(3 * owner + axis) * npoint + p] -= term;
            }
        }
    }
}

/* output[A][B][a][b] += sum_i c_i d2F_i/dR_Aa dR_Bb */
void gdft_sw_hess(const float *points, const int64_t *owners, const float *ctrs, const float *weighted,
                            const float *ratios, const float *curv, int64_t npoint, int64_t natom,
                            int nthreads, float *out) {
    const int64_t size = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    float *partial = gdft_take_zeros((size_t)(nthreads * size) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(npoint * natom, nthreads);
#pragma omp parallel num_threads(threads)
    {
        float *own = partial + (int64_t)thr_idx() * size;
        float *slopes = gdft_take((size_t)(3 * natom) * sizeof(float)); /* grad ln F of this point */
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npoint; p++) {
            const float wt = weighted[p];
            if (wt == 0.0f) continue;
            const int64_t owner = owners[p];
            memset(slopes, 0, (size_t)(3 * natom) * sizeof(float));
            for (int64_t atom = 0; atom < natom; atom++) {
                const float rat = ratios[p * natom + atom];
                if (atom == owner || rat == 0.0f) continue;
                for (int axis = 0; axis < 3; axis++) {
                    const float term = rat * (ctrs[3 * atom + axis] - points[3 * p + axis]);
                    slopes[3 * atom + axis] = term;
                    slopes[3 * owner + axis] -= term;
                }
            }
            for (int64_t first = 0; first < natom; first++)
                for (int a = 0; a < 3; a++) {
                    const float scl = wt * slopes[3 * first + a];
                    if (scl == 0.0f) continue;
                    for (int64_t second = 0; second < natom; second++)
                        for (int b = 0; b < 3; b++) own[BLOCK(first, second) + 3 * a + b] += scl * slopes[3 * second + b];
                }
            for (int64_t atom = 0; atom < natom; atom++) {
                if (atom == owner) continue;
                const float rat = ratios[p * natom + atom], curvature = curv[p * natom + atom];
                if (rat == 0.0f && curvature == 0.0f) continue;
                float delta[3];
                for (int axis = 0; axis < 3; axis++) delta[axis] = ctrs[3 * atom + axis] - points[3 * p + axis];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const float term = wt * ((a == b ? rat : 0.0f) + curvature * delta[a] * delta[b]);
                        own[BLOCK(atom, atom) + 3 * a + b] += term;
                        own[BLOCK(atom, owner) + 3 * a + b] -= term;
                        own[BLOCK(owner, owner) + 3 * a + b] += term;
                        own[BLOCK(owner, atom) + 3 * a + b] -= term;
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
    const gdft_mark mark = gdft_arena_mark();
    float *weighted = gdft_take((size_t)(n * n) * sizeof(float));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) weighted[i * n + j] = areas[i] * coul[i * n + j];
    memcpy(out, coul, (size_t)(n * n) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -scl, dl, n, weighted, n, 1.0f, out, n);
    gdft_arena_free(mark);
}

/* R = -scale (1 - D a / 2 pi) into a row-major (n, n) output: one pass, no temporary. */
void gdft_pcm_rxn(int64_t n, const float *dl, const float *areas, float scl, float *out) {
    const float fac = scl / (2.0f * (float)M_PI);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            out[i * n + j] = fac * areas[j] * dl[i * n + j] - (i == j ? scl : 0.0f);
}

/* Overwrite the (count, n) row-major surface charges with -scale (v - D (a ∘ v) / 2 pi), or with
 * -scale (v - a ∘ (D^T v) / 2 pi) when transposed is set, in one sgemm and without NumPy temporaries. */
void gdft_pcm_apply(const gdft_blas *blas, int64_t n, int64_t count, const float *dl,
                             const float *areas, float scl, int64_t trans, float *vals) {
    const gdft_mark mark = gdft_arena_mark();
    float *weighted = gdft_take((size_t)(n * count) * sizeof(float));
    float *prod = gdft_take((size_t)(n * count) * sizeof(float));
    for (int64_t row = 0; row < count; row++)
        for (int64_t i = 0; i < n; i++) {
            const float val = vals[(int64_t)row * n + i];
            weighted[(int64_t)row * n + i] = trans ? val : areas[i] * val;
        }
    /* The rows of weighted are the columns of the product, so the charge block is the gemm's A operand and D enters
     * transposed in the forward case: (D w^T)^T = w D^T. */
    blas->sgemm(ROW_MAJOR, NO_TRANS, trans ? NO_TRANS : TRANS, count, n, n, 1.0f, weighted, n, dl, n,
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
    blas->sgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, NO_TRANS, n, 1, n, alpha, mat, n, vec, 1, beta, out,
                1);
}

/* Nuclear derivatives of S and D applied to a vector. */

/* (dS/dR) v: output[atom][axis][row] accumulates over columns on other atoms */
void gdft_coul_vec(const float *points, const float *expn, const int64_t *owners, const float *vec,
                         int64_t n, int64_t natom, int nthreads, float *out) {
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    float *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(float));
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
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
                const float inverse = row.inv[j], cube = inverse * inverse * inverse;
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
void gdft_dl_vec(const float *points, const float *normals, const float *expn, const int64_t *owners,
                              const float *vec, int64_t trans, int64_t n, int64_t natom, int nthreads,
                              float *out) {
    const int64_t wid = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    const cloud_t c = cloud_take(points, expn, n);
    float *loc = gdft_take_zeros((size_t)(nthreads * wid) * sizeof(float));
    const float sign = trans ? -1.0f : 1.0f; /* separation r_row - r_column */
    const int threads __attribute__((unused)) = fork_thrs(n * n, nthreads);
#pragma omp parallel num_threads(threads)
    {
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
                const float inverse = row.inv[j], cube = inverse * inverse * inverse;
                const float phi = row.shape[j] * cube;
                const float psi = (row.r[j] * row.slp[j] - 3.0f * row.shape[j]) * cube * inverse * inverse;
                const float sep[3] = {sign * row.dx[j], sign * row.dy[j], sign * row.dz[j]};
                const float *const dir = normals + 3 * (trans ? i : j);
                float proj = 0.0f;
                for (int axis = 0; axis < 3; axis++) proj += sep[axis] * dir[axis];
                /* d/dR of the row owner is +term, of the column owner -term */
                const int64_t row_owner = trans ? other : home, column_owner = trans ? home : other;
                for (int axis = 0; axis < 3; axis++) {
                    const float term =
                        vec[j] * (phi * dir[axis] + psi * proj * sep[axis]);
                    own[3 * row_owner + axis] += term;
                    own[3 * column_owner + axis] -= term;
                }
            }
            for (int64_t row_idx = 0; row_idx < wid; row_idx++)
                out[row_idx * n + i] += own[row_idx];
        }
    }
    gdft_arena_free(mark);
}
