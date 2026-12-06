#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Per-fitting-function MO projections and back-expansions for the density-fitted exchange gradient: parallel over the
 * fitting index with single-threaded GEMMs and no intermediate transposes. */

/* out[P] = C^T B_P C, factors (naux, n, n), C (n, o), out (naux, o, o). */

/* Consolidated geometry path, internal-coordinate, Wilson B-matrix, P-RFO, IRC, and NEB/GSM kernels. */

#define GEOM_VFLR 1.0e-12
#define GEOM_LINCOS 0.999999
#define GDFT_TRIC_SPARSE_NATM 40
#define GDFT_TRIC_PCG_TOL 1.0e-12
#define GDFT_TRIC_PCG_MAXIT 1000

typedef struct {
    int64_t nrows;
    int64_t ncols;
    int64_t nnz;
    int64_t *row_ptr;
    int32_t *col_idx;
    double *val;
} gdft_csr;
#define GEOM_TINY 1.0e-14
#define GEOM_SEC_TOL 1.0e-6
#define GEOM_SHFT_OFF 1.0e-5
#define GEOM_MINSHIFT -1.0e8
#define GEOM_SEC_NITER 80
#define GDFT_GEOM_PI 3.14159265358979323846

static inline double geom_clampf(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void geom_cross3(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline double geom_dot3(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline double geom_norm3(const double *a) {
    return sqrt(geom_dot3(a, a));
}

static inline double geom_norm_n(const double *a, int64_t n) {
    return sqrt(fdot(a, a, n));
}

/* Detect covalent bonds from atomic coordinates and covalent radii. Returns number of bonds. */
int64_t gdft_geom_bonds(int64_t n_atoms, const double *xyz, const double *rad, double bond_scl,
    int32_t *bond_left, int32_t *bond_right) {
    GDFT_SPAN_FN("geom");
    int64_t cnt = 0;
    for (int64_t left = 0; left < n_atoms; left++) {
        const double *cl = xyz + 3 * left;
        const double rl = rad[left];
        for (int64_t right = left + 1; right < n_atoms; right++) {
            const double *cr = xyz + 3 * right;
            const double dx = cl[0] - cr[0];
            const double dy = cl[1] - cr[1];
            const double dz = cl[2] - cr[2];
            const double dist = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist <= bond_scl * (rl + rad[right])) {
                bond_left[cnt] = (int32_t)left;
                bond_right[cnt] = (int32_t)right;
                cnt++;
            }
        }
    }
    return cnt;
}

/* Evaluate internal coordinates: specs (n_int, 5) = [kind, a0, a1, a2, a3]. */
void gdft_geom_q(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs,
    double *vals) {
    GDFT_SPAN_FN("geom");
    (void)n_atoms;
    for (int64_t i = 0; i < n_int; i++) {
        const int32_t *s = specs + 5 * i;
        const int32_t kind = s[0];
        if (kind == 0) {
            const double *a = xyz + 3 * s[1];
            const double *b = xyz + 3 * s[2];
            const double d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
            vals[i] = geom_norm3(d);
        } else if (kind == 1) {
            const double *a = xyz + 3 * s[1];
            const double *c = xyz + 3 * s[2];
            const double *b = xyz + 3 * s[3];
            const double left[3] = { a[0] - c[0], a[1] - c[1], a[2] - c[2] };
            const double right[3] = { b[0] - c[0], b[1] - c[1], b[2] - c[2] };
            const double denom = fmax(geom_norm3(left) * geom_norm3(right), GEOM_VFLR);
            const double cosine = geom_clampf(geom_dot3(left, right) / denom, -1.0, 1.0);
            vals[i] = acos(cosine);
        } else {
            const double *a = xyz + 3 * s[1];
            const double *b = xyz + 3 * s[2];
            const double *c = xyz + 3 * s[3];
            const double *d = xyz + 3 * s[4];
            const double b1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const double b2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
            const double b3[3] = { d[0] - c[0], d[1] - c[1], d[2] - c[2] };
            double n1[3], n2[3], n1xn2[3];
            geom_cross3(b1, b2, n1);
            geom_cross3(b2, b3, n2);
            geom_cross3(n1, n2, n1xn2);
            const double norm2 = fmax(geom_norm3(b2), GEOM_VFLR);
            const double u2[3] = { b2[0] / norm2, b2[1] / norm2, b2[2] / norm2 };
            const double sine = geom_dot3(n1xn2, u2);
            const double cosine = geom_dot3(n1, n2);
            vals[i] = atan2(sine, cosine);
        }
    }
}

/* Signed difference target - current, wrapping dihedral angles (kind == 2) into (-pi, pi]. */
void gdft_geom_dq(int64_t n_int, const int32_t *specs, const double *tgt, const double *cur,
    double *delta) {
    GDFT_SPAN_FN("geom");
    const double two_pi = 2.0 * GDFT_GEOM_PI;
    for (int64_t i = 0; i < n_int; i++) {
        double d = tgt[i] - cur[i];
        if (specs[5 * i] == 2) {
            d = fmod(d + GDFT_GEOM_PI, two_pi);
            if (d < 0.0)
                d += two_pi;
            d -= GDFT_GEOM_PI;
        }
        delta[i] = d;
    }
}

/* Compute exact analytic Wilson B-matrix (n_int, 3 * n_atoms). */
void gdft_geom_bmat(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, double *B) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms;
    memset(B, 0, (size_t)(n_int * n_dof) * sizeof(double));
    for (int64_t i = 0; i < n_int; i++) {
        const int32_t *s = specs + 5 * i;
        const int32_t kind = s[0];
        double *row = B + i * n_dof;
        if (kind == 0) {
            const int32_t a_idx = s[1], b_idx = s[2];
            const double *a = xyz + 3 * a_idx;
            const double *b = xyz + 3 * b_idx;
            const double d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
            const double norm = fmax(geom_norm3(d), GEOM_VFLR);
            for (int k = 0; k < 3; k++) {
                const double u = d[k] / norm;
                row[3 * a_idx + k] += u;
                row[3 * b_idx + k] -= u;
            }
        } else if (kind == 1) {
            const int32_t a_idx = s[1], c_idx = s[2], b_idx = s[3];
            const double *a = xyz + 3 * a_idx;
            const double *c = xyz + 3 * c_idx;
            const double *b = xyz + 3 * b_idx;
            const double left[3] = { a[0] - c[0], a[1] - c[1], a[2] - c[2] };
            const double right[3] = { b[0] - c[0], b[1] - c[1], b[2] - c[2] };
            const double nl = fmax(geom_norm3(left), GEOM_VFLR);
            const double nr = fmax(geom_norm3(right), GEOM_VFLR);
            const double ul[3] = { left[0] / nl, left[1] / nl, left[2] / nl };
            const double ur[3] = { right[0] / nr, right[1] / nr, right[2] / nr };
            const double cosine = geom_clampf(geom_dot3(ul, ur), -GEOM_LINCOS, GEOM_LINCOS);
            const double sine = sqrt(fmax(1.0 - cosine * cosine, GEOM_VFLR));
            for (int k = 0; k < 3; k++) {
                const double gf = (cosine * ul[k] - ur[k]) / (nl * sine);
                const double gt = (cosine * ur[k] - ul[k]) / (nr * sine);
                row[3 * a_idx + k] += gf;
                row[3 * b_idx + k] += gt;
                row[3 * c_idx + k] -= (gf + gt);
            }
        } else {
            const int32_t a_idx = s[1], b_idx = s[2], c_idx = s[3], d_idx = s[4];
            const double *a = xyz + 3 * a_idx;
            const double *b = xyz + 3 * b_idx;
            const double *c = xyz + 3 * c_idx;
            const double *d = xyz + 3 * d_idx;
            const double b1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const double b2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
            const double b3[3] = { d[0] - c[0], d[1] - c[1], d[2] - c[2] };
            double n1[3], n2[3];
            geom_cross3(b1, b2, n1);
            geom_cross3(b2, b3, n2);
            const double norm2 = fmax(geom_norm3(b2), GEOM_VFLR);
            const double norm2_sq = norm2 * norm2;
            const double ns1 = fmax(geom_dot3(n1, n1), GEOM_VFLR);
            const double ns2 = fmax(geom_dot3(n2, n2), GEOM_VFLR);
            const double f1 = geom_dot3(b1, b2) / norm2_sq;
            const double f2 = geom_dot3(b3, b2) / norm2_sq;
            for (int k = 0; k < 3; k++) {
                const double g1 = -(norm2 / ns1) * n1[k];
                const double g4 = (norm2 / ns2) * n2[k];
                row[3 * a_idx + k] += g1;
                row[3 * d_idx + k] += g4;
                row[3 * b_idx + k] += (-1.0 - f1) * g1 + f2 * g4;
                row[3 * c_idx + k] += (-1.0 - f2) * g4 + f1 * g1;
            }
        }
    }
}

/* One-sided Jacobi SVD on row-major M (p, q) with p >= q. Computes M^+ (q, p) in M_pinv. */
static void geom_pinv_tall(int64_t p, int64_t q, double *W, double rcond, double *M_pinv) {
    const gdft_mark mark = gdft_arena_mark();
    /* Store W as column-major (q rows of length p) for fast column dot products and vectorization. */
    double *WT = gdft_take((size_t)(q * p) * sizeof(double));
    double *V = gdft_take_zeros((size_t)(q * q) * sizeof(double));
    double *sigma = gdft_take((size_t)q * sizeof(double));
    for (int64_t i = 0; i < p; i++)
        for (int64_t j = 0; j < q; j++)
            WT[j * p + i] = W[i * q + j];
    for (int64_t j = 0; j < q; j++)
        V[j * q + j] = 1.0;

    const double conv_tol = 1.0e-13;
    for (int sweep = 0; sweep < 60; sweep++) {
        int conv = 1;
        for (int64_t i = 0; i < q - 1; i++) {
            double *wi = WT + i * p;
            double *vi = V + i * q;
            for (int64_t j = i + 1; j < q; j++) {
                double *wj = WT + j * p;
                double *vj = V + j * q;
                const double alpha = fdot(wi, wi, p);
                const double beta = fdot(wj, wj, p);
                const double gamma = fdot(wi, wj, p);
                const double denom = sqrt(alpha * beta);
                if (denom <= 0.0 || fabs(gamma) <= conv_tol * denom)
                    continue;
                conv = 0;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double t = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = c * t;
                for (int64_t k = 0; k < p; k++) {
                    const double x = wi[k], y = wj[k];
                    wi[k] = c * x - s * y;
                    wj[k] = s * x + c * y;
                }
                for (int64_t k = 0; k < q; k++) {
                    const double x = vi[k], y = vj[k];
                    vi[k] = c * x - s * y;
                    vj[k] = s * x + c * y;
                }
            }
        }
        if (conv)
            break;
    }

    double sigma_max = 0.0;
    for (int64_t j = 0; j < q; j++) {
        const double s = geom_norm_n(WT + j * p, p);
        sigma[j] = s;
        if (s > sigma_max)
            sigma_max = s;
    }
    const double cut = rcond * sigma_max;
    /* Scale each column of WT (which is U[:, j] * sigma[j]) by inv_s[j] / sigma[j] = inv_s_sq. */
    for (int64_t j = 0; j < q; j++) {
        const double s = sigma[j];
        const double scl = (s > cut && s > 0.0) ? (1.0 / (s * s)) : 0.0;
        double *wj = WT + j * p;
        for (int64_t k = 0; k < p; k++)
            wj[k] *= scl;
    }
    /* M_pinv (q, p): M_pinv[r, c] = sum_j V[j, r] * WT[j, c] (V has row j = eigenvector j). */
    memset(M_pinv, 0, (size_t)(q * p) * sizeof(double));
    for (int64_t j = 0; j < q; j++) {
        if (sigma[j] <= cut || sigma[j] <= 0.0)
            continue;
        const double *vj = V + j * q;
        const double *uj = WT + j * p;
        for (int64_t r = 0; r < q; r++) {
            const double vr = vj[r];
            double *out = M_pinv + r * p;
            for (int64_t c = 0; c < p; c++)
                out[c] += vr * uj[c];
        }
    }
    gdft_arena_free(mark);
}

/* Moore-Penrose pseudoinverse of row-major A (m, n) -> A_pinv (n, m). */
int gdft_geom_pinv(int64_t m, int64_t n, const double *A, double rcond, double *A_pinv) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (m == 0 || n == 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    if (m >= n) {
        double *W = gdft_take((size_t)(m * n) * sizeof(double));
        memcpy(W, A, (size_t)(m * n) * sizeof(double));
        geom_pinv_tall(m, n, W, rcond, A_pinv);
    } else {
        double *AT = gdft_take((size_t)(n * m) * sizeof(double));
        double *AT_pinv = gdft_take((size_t)(m * n) * sizeof(double));
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++)
                AT[j * m + i] = A[i * n + j];
        geom_pinv_tall(n, m, AT, rcond, AT_pinv);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++)
                A_pinv[j * m + i] = AT_pinv[i * n + j];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Initial inverse Hessian of a minimization from a stretch and bend force-constant model:
 * pinv(B^T k B + shift I) over the bonds detected within bond_scl and the angles between them. */
int gdft_geom_hinv(int64_t n_atoms, const double *xyz, const double *rad, double bond_scl, double k_bond,
    double k_angle, double shft, double rcond, double *inv_hess) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms, max_bond = n_atoms * (n_atoms - 1) / 2;
    const gdft_mark mark = gdft_arena_mark();
    int32_t *left = gdft_take((size_t)(max_bond + 1) * sizeof(int32_t));
    int32_t *right = gdft_take((size_t)(max_bond + 1) * sizeof(int32_t));
    const int64_t n_bond = gdft_geom_bonds(n_atoms, xyz, rad, bond_scl, left, right);
    int32_t *specs = gdft_take_zeros((size_t)(5 * (n_bond + n_bond * (n_bond - 1) / 2 + 1)) * sizeof(int32_t));
    int64_t n_int = 0;
    for (int64_t b = 0; b < n_bond; b++, n_int++) {
        specs[5 * n_int + 1] = left[b];
        specs[5 * n_int + 2] = right[b];
    }
    for (int64_t p = 0; p < n_bond; p++)
        for (int64_t q = p + 1; q < n_bond; q++) {
            const int32_t a = left[p], b = right[p], c = left[q], d = right[q];
            const int32_t vertex = (a == c || a == d) ? a : (b == c || b == d) ? b
                                                                               : -1;
            if (vertex < 0)
                continue;
            int32_t *s = specs + 5 * n_int++;
            s[0] = 1;
            s[1] = a == vertex ? b : a;
            s[2] = vertex;
            s[3] = c == vertex ? d : c;
        }
    double *bmat = gdft_take((size_t)(n_int * n_dof + 1) * sizeof(double));
    double *hess = gdft_take_zeros((size_t)(n_dof * n_dof) * sizeof(double));
    gdft_geom_bmat(n_atoms, xyz, n_int, specs, bmat);
    for (int64_t k = 0; k < n_int; k++) {
        const double force = specs[5 * k] == 0 ? k_bond : k_angle;
        const double *row = bmat + k * n_dof;
        for (int64_t i = 0; i < n_dof; i++) {
            const double scaled = force * row[i];
            double *out = hess + i * n_dof;
#pragma omp simd
            for (int64_t j = 0; j < n_dof; j++)
                out[j] += scaled * row[j];
        }
    }
    for (int64_t i = 0; i < n_dof; i++)
        hess[i * n_dof + i] += shft;
    const int status = gdft_geom_pinv(n_dof, n_dof, hess, rcond, inv_hess);
    gdft_arena_free(mark);
    return status;
}

/* Free heap-allocated CSR arrays. */
void gdft_csr_free(gdft_csr *A) {
    if (!A)
        return;
    free(A->row_ptr);
    free(A->col_idx);
    free(A->val);
    memset(A, 0, sizeof(*A));
}

/* Sparse matrix-vector product y = A * x in O(nnz). */
void gdft_csr_matvec(const gdft_csr *restrict A, const double *restrict x, double *restrict y) {
    const int64_t m = A->nrows;
    const int64_t *restrict rp = A->row_ptr;
    const int32_t *restrict ci = A->col_idx;
    const double *restrict v = A->val;
    for (int64_t i = 0; i < m; i++) {
        double sum = 0.0;
        const int64_t lo = rp[i], hi = rp[i + 1];
        for (int64_t k = lo; k < hi; k++)
            sum += v[k] * x[ci[k]];
        y[i] = sum;
    }
}

/* Sparse transpose matrix-vector product x = A^T * y in O(nnz). */
void gdft_csr_rmatvec(const gdft_csr *restrict A, const double *restrict y, double *restrict x) {
    const int64_t m = A->nrows, n = A->ncols;
    const int64_t *restrict rp = A->row_ptr;
    const int32_t *restrict ci = A->col_idx;
    const double *restrict v = A->val;
    memset(x, 0, (size_t)n * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        const double yi = y[i];
        if (yi == 0.0)
            continue;
        const int64_t lo = rp[i], hi = rp[i + 1];
        for (int64_t k = lo; k < hi; k++)
            x[ci[k]] += v[k] * yi;
    }
}

/* Assemble sparse CSR Wilson B-matrix into caller-supplied buffers (row_ptr: n_int+1, col_idx/val: >= 12*n_int). */
static void geom_bmat_csr_fill(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs,
    int64_t *row_ptr, int32_t *col_idx, double *val, int64_t *out_nnz) {
    int64_t nnz = 0;
    for (int64_t i = 0; i < n_int; i++) {
        row_ptr[i] = nnz;
        const int32_t *s = specs + 5 * i;
        const int32_t kind = s[0];
        if (kind == 0) {
            const int32_t a_idx = s[1], b_idx = s[2];
            const double *a = xyz + 3 * a_idx;
            const double *b = xyz + 3 * b_idx;
            const double d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
            const double norm = fmax(geom_norm3(d), GEOM_VFLR);
            for (int k = 0; k < 3; k++) {
                const double u = d[k] / norm;
                col_idx[nnz] = 3 * a_idx + k;
                val[nnz++] = u;
                col_idx[nnz] = 3 * b_idx + k;
                val[nnz++] = -u;
            }
        } else if (kind == 1) {
            const int32_t a_idx = s[1], c_idx = s[2], b_idx = s[3];
            const double *a = xyz + 3 * a_idx;
            const double *c = xyz + 3 * c_idx;
            const double *b = xyz + 3 * b_idx;
            const double left[3] = { a[0] - c[0], a[1] - c[1], a[2] - c[2] };
            const double right[3] = { b[0] - c[0], b[1] - c[1], b[2] - c[2] };
            const double nl = fmax(geom_norm3(left), GEOM_VFLR);
            const double nr = fmax(geom_norm3(right), GEOM_VFLR);
            const double ul[3] = { left[0] / nl, left[1] / nl, left[2] / nl };
            const double ur[3] = { right[0] / nr, right[1] / nr, right[2] / nr };
            const double cosine = geom_clampf(geom_dot3(ul, ur), -GEOM_LINCOS, GEOM_LINCOS);
            const double sine = sqrt(fmax(1.0 - cosine * cosine, GEOM_VFLR));
            for (int k = 0; k < 3; k++) {
                const double gf = (cosine * ul[k] - ur[k]) / (nl * sine);
                const double gt = (cosine * ur[k] - ul[k]) / (nr * sine);
                col_idx[nnz] = 3 * a_idx + k;
                val[nnz++] = gf;
                col_idx[nnz] = 3 * b_idx + k;
                val[nnz++] = gt;
                col_idx[nnz] = 3 * c_idx + k;
                val[nnz++] = -(gf + gt);
            }
        } else {
            const int32_t a_idx = s[1], b_idx = s[2], c_idx = s[3], d_idx = s[4];
            const double *a = xyz + 3 * a_idx;
            const double *b = xyz + 3 * b_idx;
            const double *c = xyz + 3 * c_idx;
            const double *d = xyz + 3 * d_idx;
            const double b1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const double b2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
            const double b3[3] = { d[0] - c[0], d[1] - c[1], d[2] - c[2] };
            double n1[3], n2[3];
            geom_cross3(b1, b2, n1);
            geom_cross3(b2, b3, n2);
            const double norm2 = fmax(geom_norm3(b2), GEOM_VFLR);
            const double norm2_sq = norm2 * norm2;
            const double ns1 = fmax(geom_dot3(n1, n1), GEOM_VFLR);
            const double ns2 = fmax(geom_dot3(n2, n2), GEOM_VFLR);
            const double f1 = geom_dot3(b1, b2) / norm2_sq;
            const double f2 = geom_dot3(b3, b2) / norm2_sq;
            for (int k = 0; k < 3; k++) {
                const double g1 = -(norm2 / ns1) * n1[k];
                const double g4 = (norm2 / ns2) * n2[k];
                col_idx[nnz] = 3 * a_idx + k;
                val[nnz++] = g1;
                col_idx[nnz] = 3 * d_idx + k;
                val[nnz++] = g4;
                col_idx[nnz] = 3 * b_idx + k;
                val[nnz++] = (-1.0 - f1) * g1 + f2 * g4;
                col_idx[nnz] = 3 * c_idx + k;
                val[nnz++] = (-1.0 - f2) * g4 + f1 * g1;
            }
        }
    }
    row_ptr[n_int] = nnz;
    *out_nnz = nnz;
    (void)n_atoms;
}

/* Build heap-owned CSR Wilson B-matrix in O(N) time and O(N) memory. */
int gdft_geom_bmat_csr(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, gdft_csr *B_csr) {
    GDFT_SPAN_FN("geom");
    if (!B_csr || n_atoms <= 0 || n_int < 0)
        return -1;
    memset(B_csr, 0, sizeof(*B_csr));
    B_csr->nrows = n_int;
    B_csr->ncols = 3 * n_atoms;
    const int64_t cap = (n_int > 0 ? 12 * n_int : 1);
    B_csr->row_ptr = malloc((size_t)(n_int + 1) * sizeof(int64_t));
    B_csr->col_idx = malloc((size_t)cap * sizeof(int32_t));
    B_csr->val = malloc((size_t)cap * sizeof(double));
    if (!B_csr->row_ptr || !B_csr->col_idx || !B_csr->val) {
        gdft_csr_free(B_csr);
        return -1;
    }
    geom_bmat_csr_fill(n_atoms, xyz, n_int, specs, B_csr->row_ptr, B_csr->col_idx, B_csr->val, &B_csr->nnz);
    return 0;
}

/* Build up to 6 orthonormal rigid-body mode vectors (translations + rotations) in O(N). */
static int geom_rigid_basis(int64_t n_atoms, const double *xyz, double *basis) {
    const int64_t n_dof = 3 * n_atoms;
    double com[3] = { 0.0, 0.0, 0.0 };
    for (int64_t a = 0; a < n_atoms; a++)
        for (int k = 0; k < 3; k++)
            com[k] += xyz[3 * a + k];
    const double inv_n = 1.0 / (double)n_atoms;
    for (int k = 0; k < 3; k++)
        com[k] *= inv_n;
    int nr = 0;
    for (int axis = 0; axis < 6; axis++) {
        double *v = basis + (size_t)nr * (size_t)n_dof;
        memset(v, 0, (size_t)n_dof * sizeof(double));
        if (axis < 3) {
            for (int64_t a = 0; a < n_atoms; a++)
                v[3 * a + axis] = 1.0;
        } else {
            const int r = axis - 3;
            for (int64_t a = 0; a < n_atoms; a++) {
                const double dx = xyz[3 * a + 0] - com[0];
                const double dy = xyz[3 * a + 1] - com[1];
                const double dz = xyz[3 * a + 2] - com[2];
                if (r == 0) {
                    v[3 * a + 1] = -dz;
                    v[3 * a + 2] = dy;
                } else if (r == 1) {
                    v[3 * a + 0] = dz;
                    v[3 * a + 2] = -dx;
                } else {
                    v[3 * a + 0] = -dy;
                    v[3 * a + 1] = dx;
                }
            }
        }
        for (int j = 0; j < nr; j++) {
            const double *u = basis + (size_t)j * (size_t)n_dof;
            const double d = fdot(u, v, n_dof);
            for (int64_t i = 0; i < n_dof; i++)
                v[i] -= d * u[i];
        }
        const double nrm = geom_norm_n(v, n_dof);
        if (nrm > 1.0e-10) {
            const double sc = 1.0 / nrm;
            for (int64_t i = 0; i < n_dof; i++)
                v[i] *= sc;
            nr++;
        }
    }
    return nr;
}

static void geom_project_out_rigid(int64_t n_dof, int nr, const double *rigid, double *v) {
    for (int j = 0; j < nr; j++) {
        const double *u = rigid + (size_t)j * (size_t)n_dof;
        const double d = fdot(u, v, n_dof);
        for (int64_t i = 0; i < n_dof; i++)
            v[i] -= d * u[i];
    }
}

/* Solve (B^T B) x = B^T dq via range-preserving Conjugate Gradient (strictly inside range(B^T) = null(B)^perp),
 * matching exact Moore-Penrose B^+ dq to < 1e-12 even when B is rank-deficient, in O(nnz) per iteration. */
static int geom_csr_btb_cg(const gdft_csr *B, const double *rhs_bt, double tol, int max_iter, double *x) {
    const int64_t m = B->nrows, n = B->ncols;
    memset(x, 0, (size_t)n * sizeof(double));
    if (m <= 0 || n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *Ap = gdft_take((size_t)n * sizeof(double));
    double *tmp = gdft_take((size_t)m * sizeof(double));

    memcpy(r, rhs_bt, (size_t)n * sizeof(double));
    const double bnorm = geom_norm_n(r, n);
    if (bnorm <= 1.0e-30) {
        gdft_arena_free(mark);
        return 0;
    }
    memcpy(p, r, (size_t)n * sizeof(double));
    double rr = fdot(r, r, n);
    const double eff_tol = tol > 0.0 ? tol : GDFT_TRIC_PCG_TOL;
    const double tol_sq = (eff_tol * bnorm) * (eff_tol * bnorm);
    const int eff_max = max_iter > 0 ? max_iter : GDFT_TRIC_PCG_MAXIT;

    for (int it = 0; it < eff_max; it++) {
        if (rr <= tol_sq)
            break;
        gdft_csr_matvec(B, p, tmp);
        gdft_csr_rmatvec(B, tmp, Ap);
        const double pAp = fdot(p, Ap, n);
        if (pAp <= 1.0e-30 || !isfinite(pAp))
            break;
        const double alpha = rr / pAp;
        for (int64_t j = 0; j < n; j++) {
            x[j] += alpha * p[j];
            r[j] -= alpha * Ap[j];
        }
        const double rr_new = fdot(r, r, n);
        if (rr_new <= tol_sq || !isfinite(rr_new))
            break;
        const double beta = rr_new / rr;
        for (int64_t j = 0; j < n; j++)
            p[j] = r[j] + beta * p[j];
        rr = rr_new;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Solve (B B^T) y = B g_cart via range-preserving Conjugate Gradient (strictly inside range(B) = null(B^T)^perp),
 * matching exact Moore-Penrose (B^+)^T g_cart to < 1e-12 even when B is redundant or rank-deficient. */
static int geom_csr_bbt_cg(const gdft_csr *B, const double *rhs_b, double tol, int max_iter, double *y) {
    const int64_t m = B->nrows, n = B->ncols;
    memset(y, 0, (size_t)m * sizeof(double));
    if (m <= 0 || n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)m * sizeof(double));
    double *p = gdft_take((size_t)m * sizeof(double));
    double *Ap = gdft_take((size_t)m * sizeof(double));
    double *tmp = gdft_take((size_t)n * sizeof(double));

    memcpy(r, rhs_b, (size_t)m * sizeof(double));
    const double bnorm = geom_norm_n(r, m);
    if (bnorm <= 1.0e-30) {
        gdft_arena_free(mark);
        return 0;
    }
    memcpy(p, r, (size_t)m * sizeof(double));
    double rr = fdot(r, r, m);
    const double eff_tol = tol > 0.0 ? tol : GDFT_TRIC_PCG_TOL;
    const double tol_sq = (eff_tol * bnorm) * (eff_tol * bnorm);
    const int eff_max = max_iter > 0 ? max_iter : GDFT_TRIC_PCG_MAXIT;

    for (int it = 0; it < eff_max; it++) {
        if (rr <= tol_sq)
            break;
        gdft_csr_rmatvec(B, p, tmp);
        gdft_csr_matvec(B, tmp, Ap);
        const double pAp = fdot(p, Ap, m);
        if (pAp <= 1.0e-30 || !isfinite(pAp))
            break;
        const double alpha = rr / pAp;
        for (int64_t i = 0; i < m; i++) {
            y[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rr_new = fdot(r, r, m);
        if (rr_new <= tol_sq || !isfinite(rr_new))
            break;
        const double beta = rr_new / rr;
        for (int64_t i = 0; i < m; i++)
            p[i] = r[i] + beta * p[i];
        rr = rr_new;
    }
    gdft_arena_free(mark);
    return 0;
}

/* O(N) sparse TRIC/internal coordinate step solve: dx = B^+ * delta_int via range-preserving CG on (B^T B) dx = B^T dq. */
int gdft_tric_solve_step(const gdft_csr *B, const double *xyz, const double *delta_int, double tol, int max_iter,
    double *dx) {
    GDFT_SPAN_FN("geom");
    (void)xyz;
    if (!B || !delta_int || !dx)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *rhs = gdft_take((size_t)(B->ncols + 1) * sizeof(double));
    gdft_csr_rmatvec(B, delta_int, rhs);
    const int rc = geom_csr_btb_cg(B, rhs, tol, max_iter, dx);
    gdft_arena_free(mark);
    return rc;
}

/* O(N) sparse TRIC/internal gradient projection: g_int = (B^+)^T g_cart = (B B^T)^+ (B g_cart) via range-preserving CG. */
int gdft_tric_project(const gdft_csr *B, const double *xyz, const double *g_cart, double tol, int max_iter,
    double *g_int) {
    GDFT_SPAN_FN("geom");
    (void)xyz;
    if (!B || !g_cart || !g_int)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *rhs = gdft_take((size_t)(B->nrows + 1) * sizeof(double));
    gdft_csr_matvec(B, g_cart, rhs);
    const int rc = geom_csr_bbt_cg(B, rhs, tol, max_iter, g_int);
    gdft_arena_free(mark);
    return rc;
}

/* O(N) sparse CSR + PCG Newton-Raphson back-transformation (zero dense B or Jacobi SVD). */
int gdft_tric_backtransform(int64_t n_atoms, double *xyz, int64_t n_int, const int32_t *specs,
    const double *delta_int, int max_iter, double tol) {
    GDFT_SPAN_FN("geom");
    if (n_atoms <= 0 || !xyz || n_int <= 0 || !specs || !delta_int)
        return -1;
    const int64_t n_dof = 3 * n_atoms;
    const int64_t cap = 12 * n_int;
    const gdft_mark mark = gdft_arena_mark();
    double *tgt = gdft_take((size_t)n_int * sizeof(double));
    double *cur_q = gdft_take((size_t)n_int * sizeof(double));
    double *res = gdft_take((size_t)n_int * sizeof(double));
    double *step = gdft_take((size_t)n_dof * sizeof(double));
    int64_t *row_ptr = gdft_take((size_t)(n_int + 1) * sizeof(int64_t));
    int32_t *col_idx = gdft_take((size_t)cap * sizeof(int32_t));
    double *val = gdft_take((size_t)cap * sizeof(double));

    gdft_geom_q(n_atoms, xyz, n_int, specs, tgt);
    for (int64_t i = 0; i < n_int; i++)
        tgt[i] += delta_int[i];

    double last_res = 1.0e30;
    for (int iter = 0; iter < max_iter; iter++) {
        gdft_geom_q(n_atoms, xyz, n_int, specs, cur_q);
        gdft_geom_dq(n_int, specs, tgt, cur_q, res);
        const double rnorm = geom_norm_n(res, n_int);
        if (rnorm <= tol || (iter > 0 && rnorm > 2.0 * last_res))
            break;
        last_res = rnorm;
        gdft_csr B_csr = { .nrows = n_int, .ncols = n_dof, .nnz = 0, .row_ptr = row_ptr, .col_idx = col_idx, .val = val };
        geom_bmat_csr_fill(n_atoms, xyz, n_int, specs, row_ptr, col_idx, val, &B_csr.nnz);
        gdft_tric_solve_step(&B_csr, xyz, res, GDFT_TRIC_PCG_TOL, GDFT_TRIC_PCG_MAXIT, step);
        for (int64_t k = 0; k < n_dof; k++)
            xyz[k] += step[k];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Iterative Newton-Raphson back-transformation of delta_internal into Cartesian coords (n_atoms, 3). */
int gdft_geom_bxf(const gdft_blas *blas, int64_t n_atoms, double *xyz, int64_t n_int, const int32_t *specs,
    const double *delta_int, int max_iter, double tol, double rcond) {
    GDFT_SPAN_FN("geom");
    if (n_atoms >= GDFT_TRIC_SPARSE_NATM)
        return gdft_tric_backtransform(n_atoms, xyz, n_int, specs, delta_int, max_iter, tol);
    const int64_t n_dof = 3 * n_atoms;
    const gdft_mark mark = gdft_arena_mark();
    double *tgt = gdft_take((size_t)n_int * sizeof(double));
    double *cur_q = gdft_take((size_t)n_int * sizeof(double));
    double *res = gdft_take((size_t)n_int * sizeof(double));
    double *B = gdft_take((size_t)(n_int * n_dof) * sizeof(double));
    double *B_pinv = gdft_take((size_t)(n_dof * n_int) * sizeof(double));
    double *step = gdft_take((size_t)n_dof * sizeof(double));

    gdft_geom_q(n_atoms, xyz, n_int, specs, tgt);
    for (int64_t i = 0; i < n_int; i++)
        tgt[i] += delta_int[i];

    double last_res = 1.0e30;
    for (int iter = 0; iter < max_iter; iter++) {
        gdft_geom_q(n_atoms, xyz, n_int, specs, cur_q);
        gdft_geom_dq(n_int, specs, tgt, cur_q, res);
        const double rnorm = geom_norm_n(res, n_int);
        if (rnorm <= tol || (iter > 0 && rnorm > 2.0 * last_res))
            break;
        last_res = rnorm;
        gdft_geom_bmat(n_atoms, xyz, n_int, specs, B);
        gdft_geom_pinv(n_int, n_dof, B, rcond, B_pinv);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_int, 1.0, B_pinv, n_int, res, 1, 0.0, step, 1);
        for (int64_t k = 0; k < n_dof; k++)
            xyz[k] += step[k];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute tangent-space projector I - B^+ B (n_dof, n_dof) and constraint residual (n_int,). */
int gdft_geom_cproj(const gdft_blas *blas, int64_t n_atoms, const double *xyz, int64_t n_int,
    const int32_t *specs, const double *tgts, double rcond, double *projector,
    double *res) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms;
    memset(projector, 0, (size_t)(n_dof * n_dof) * sizeof(double));
    for (int64_t i = 0; i < n_dof; i++)
        projector[i * n_dof + i] = 1.0;
    if (n_int == 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    double *B = gdft_take((size_t)(n_int * n_dof) * sizeof(double));
    double *B_pinv = gdft_take((size_t)(n_dof * n_int) * sizeof(double));
    double *cur_q = gdft_take((size_t)n_int * sizeof(double));

    gdft_geom_bmat(n_atoms, xyz, n_int, specs, B);
    gdft_geom_pinv(n_int, n_dof, B, rcond, B_pinv);
    gdft_geom_q(n_atoms, xyz, n_int, specs, cur_q);
    gdft_geom_dq(n_int, specs, tgts, cur_q, res);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_dof, n_int, -1.0, B_pinv, n_int, B, n_dof, 1.0, projector,
        n_dof);
    gdft_arena_free(mark);
    return 0;
}

/* Apply safeguarded BFGS update to inv_hess and return trust-radius-clamped projected step. */
int gdft_geom_pbfgs(const gdft_blas *blas, int64_t n_dof, double *inv_hess, const double *projector,
    const double *pos, const double *proj_grad, const double *prev_pos,
    const double *prev_grad, int has_prev, double max_step_norm, double *dir) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    if (has_prev) {
        double *s = gdft_take((size_t)n_dof * sizeof(double));
        double *y = gdft_take((size_t)n_dof * sizeof(double));
        for (int64_t i = 0; i < n_dof; i++) {
            s[i] = pos[i] - prev_pos[i];
            y[i] = proj_grad[i] - prev_grad[i];
        }
        const double curv = fdot(s, y, n_dof);
        if (curv > GEOM_VFLR) {
            const double rho = 1.0 / curv;
            double *fac = gdft_take_zeros((size_t)(n_dof * n_dof) * sizeof(double));
            double *tmp = gdft_take((size_t)(n_dof * n_dof) * sizeof(double));
            for (int64_t i = 0; i < n_dof; i++)
                fac[i * n_dof + i] = 1.0;
            for (int64_t i = 0; i < n_dof; i++) {
                const double rsi = -rho * s[i];
                double *row = fac + i * n_dof;
                for (int64_t j = 0; j < n_dof; j++)
                    row[j] += rsi * y[j];
            }
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_dof, n_dof, 1.0, fac, n_dof, inv_hess, n_dof,
                0.0, tmp, n_dof);
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_dof, n_dof, n_dof, 1.0, tmp, n_dof, fac, n_dof, 0.0,
                inv_hess, n_dof);
            for (int64_t i = 0; i < n_dof; i++) {
                const double rsi = rho * s[i];
                double *row = inv_hess + i * n_dof;
                for (int64_t j = 0; j < n_dof; j++)
                    row[j] += rsi * s[j];
            }
        }
    }

    double *hg = gdft_take((size_t)n_dof * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_dof, 1.0, inv_hess, n_dof, proj_grad, 1, 0.0, hg, 1);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_dof, -1.0, projector, n_dof, hg, 1, 0.0, dir, 1);

    if (fdot(dir, proj_grad, n_dof) >= 0.0) {
        for (int64_t i = 0; i < n_dof; i++)
            dir[i] = -proj_grad[i];
    }
    const double norm = geom_norm_n(dir, n_dof);
    if (norm > max_step_norm && norm > 0.0) {
        const double scl = max_step_norm / norm;
        for (int64_t i = 0; i < n_dof; i++)
            dir[i] *= scl;
    }
    gdft_arena_free(mark);
    return 0;
}

static double geom_secular(int64_t cnt, const double *evals, const double *pgrad, double sh) {
    double tot = sh;
    for (int64_t k = 0; k < cnt; k++) {
        const double g = pgrad[k];
        tot += (g * g) / (evals[k] - sh);
    }
    return tot;
}

static double geom_min_shft(int64_t cnt, const double *evals, const double *pgrad) {
    const double g2 = fdot(pgrad, pgrad, cnt);
    const double e0 = evals[0] < 0.0 ? evals[0] : 0.0;
    const double upper = e0 - GEOM_SHFT_OFF * (1.0 + fabs(e0));
    if (g2 <= GEOM_TINY)
        return upper;
    double gap = 1.0;
    while (geom_secular(cnt, evals, pgrad, upper - gap) > 0.0 && (upper - gap) > GEOM_MINSHIFT)
        gap *= 4.0;
    double left = upper - gap, right = upper;
    for (int iter = 0; iter < GEOM_SEC_NITER; iter++) {
        const double mid = 0.5 * (left + right);
        if (geom_secular(cnt, evals, pgrad, mid) > 0.0)
            right = mid;
        else
            left = mid;
        if (fabs(right - left) <= GEOM_SEC_TOL * (1.0 + fabs(mid)))
            break;
    }
    return 0.5 * (left + right);
}

/* Baker P-RFO step: maximize along lowest mode, minimize along remaining modes, clamp to trust_radius. */
int gdft_geom_prfo(const gdft_blas *blas, int64_t n, const double *grad, const double *hess, double trust_rad,
    double *step) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *H = gdft_take((size_t)(n * n) * sizeof(double));
    double *evals = gdft_take((size_t)n * sizeof(double));
    double *pgrad = gdft_take((size_t)n * sizeof(double));
    double *s_modes = gdft_take_zeros((size_t)n * sizeof(double));

    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            H[i * n + j] = 0.5 * (hess[i * n + j] + hess[j * n + i]);

    const int info = gdft_eigh(blas, n, H, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    /* H rows are eigenvectors: pgrad = H @ gradient. */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, H, n, grad, 1, 0.0, pgrad, 1);

    const double lowest = evals[0];
    const double lg = pgrad[0];
    const double upper_sh = 0.5 * (lowest + sqrt(lowest * lowest + 4.0 * lg * lg));
    const double denom = lowest - upper_sh;
    s_modes[0] = fabs(denom) > GEOM_TINY ? (-lg / denom) : 0.0;

    if (n > 1) {
        const double lower_sh = geom_min_shft(n - 1, evals + 1, pgrad + 1);
        for (int64_t k = 1; k < n; k++)
            s_modes[k] = -pgrad[k] / (evals[k] - lower_sh);
    }
    /* step = H^T @ s_modes */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, 1, n, 1.0, H, n, s_modes, 1, 0.0, step, 1);
    const double norm = geom_norm_n(step, n);
    if (trust_rad > 0.0 && norm > trust_rad) {
        const double scl = trust_rad / norm;
        for (int64_t k = 0; k < n; k++)
            step[k] *= scl;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Bofill symmetric Hessian update preserving negative curvature. */
void gdft_geom_bofill(int64_t n, const double *hess, const double *step, const double *grad_change,
    double *upd) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *res = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        res[i] = grad_change[i] - fdot(hess + i * n, step, n);

    const double s2 = fdot(step, step, n);
    const double r2 = fdot(res, res, n);
    if (s2 <= GEOM_TINY || r2 <= GEOM_TINY) {
        memcpy(upd, hess, (size_t)(n * n) * sizeof(double));
        gdft_arena_free(mark);
        return;
    }
    const double dot = fdot(res, step, n);
    const double phi = (dot * dot) / (s2 * r2);
    const double inv_dot = fabs(dot) > GEOM_TINY ? (1.0 / dot) : 0.0;
    const double inv_s2 = 1.0 / s2;
    const double dot_over_s2 = dot * inv_s2;

    const double c_sr1 = phi * inv_dot, c_psb = (1.0 - phi) * inv_s2, c_ss = c_psb * dot_over_s2;
    const double *restrict rp = res, *restrict sp = step;
    for (int64_t i = 0; i < n; i++) {
        const double ri = rp[i], si = sp[i];
        double *restrict ui = upd + i * n;
        const double *restrict hi = hess + i * n;
        for (int64_t j = 0; j < n; j++)
            ui[j] = hi[j] + c_sr1 * ri * rp[j] + c_psb * (ri * sp[j] + si * rp[j]) - c_ss * si * sp[j];
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++) {
            const double avg = 0.5 * (upd[i * n + j] + upd[j * n + i]);
            upd[i * n + j] = avg;
            upd[j * n + i] = avg;
        }
    gdft_arena_free(mark);
}

static double geom_irc_res(int64_t n, const double *evals, const double *pgrad, const double *pdisp, double sh,
    double rad) {
    double norm_sq = 0.0;
    for (int64_t k = 0; k < n; k++) {
        const double d = pdisp[k] - (pgrad[k] + sh * pdisp[k]) / (evals[k] - sh);
        norm_sq += d * d;
    }
    return sqrt(norm_sq) - rad;
}

/* Gonzalez-Schlegel hypersphere-constrained Newton step (H - lambda I) dq = -g. */
int gdft_geom_irc(const gdft_blas *blas, int64_t n, const double *grad, const double *hess,
    const double *disp, double rad, double *step) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *H = gdft_take((size_t)(n * n) * sizeof(double));
    double *evals = gdft_take((size_t)n * sizeof(double));
    double *pgrad = gdft_take((size_t)n * sizeof(double));
    double *pdisp = gdft_take((size_t)n * sizeof(double));
    double *s_modes = gdft_take((size_t)n * sizeof(double));

    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            H[i * n + j] = 0.5 * (hess[i * n + j] + hess[j * n + i]);

    const int info = gdft_eigh(blas, n, H, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, H, n, grad, 1, 0.0, pgrad, 1);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, H, n, disp, 1, 0.0, pdisp, 1);

    if (rad <= 0.0) {
        memset(step, 0, (size_t)n * sizeof(double));
        gdft_arena_free(mark);
        return 0;
    }
    const double upper = evals[0] - GEOM_SHFT_OFF * (1.0 + fabs(evals[0]));
    double gap = 1.0;
    while (geom_irc_res(n, evals, pgrad, pdisp, upper - gap, rad) > 0.0 && (upper - gap) > GEOM_MINSHIFT)
        gap *= 4.0;
    const double lower = upper - gap;

    double sh = upper;
    if (geom_irc_res(n, evals, pgrad, pdisp, upper, rad) > 0.0) {
        double left = lower, right = upper;
        for (int iter = 0; iter < GEOM_SEC_NITER; iter++) {
            const double mid = 0.5 * (left + right);
            if (geom_irc_res(n, evals, pgrad, pdisp, mid, rad) > 0.0)
                right = mid;
            else
                left = mid;
            if (fabs(right - left) <= GEOM_SEC_TOL * (1.0 + fabs(mid)))
                break;
        }
        sh = 0.5 * (left + right);
    }

    for (int64_t k = 0; k < n; k++) {
        const double den = evals[k] - sh;
        s_modes[k] = fabs(den) > GEOM_TINY ? -(pgrad[k] + sh * pdisp[k]) / den : 0.0;
    }
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, 1, n, 1.0, H, n, s_modes, 1, 0.0, step, 1);
    gdft_arena_free(mark);
    return 0;
}

/* Compute orthonormal complement basis (n_dof, n_dof - n_rigid) of orthonormal rigid rows (n_rigid, n_dof). */
int gdft_geom_ibasis(const gdft_blas *blas, int64_t n_dof, int64_t n_rigid, const double *rigid, double *basis) {
    GDFT_SPAN_FN("geom");
    const int64_t n_int = n_dof - n_rigid;
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *P = gdft_take((size_t)(n_dof * n_dof) * sizeof(double));
    double *evals = gdft_take((size_t)n_dof * sizeof(double));
    /* P = rigid^T @ rigid; zero eigenvalues correspond to the orthogonal complement. */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_dof, n_dof, n_rigid, 1.0, rigid, n_dof, rigid, n_dof, 0.0, P, n_dof);
    const int info = gdft_eigh(blas, n_dof, P, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    /* First n_int rows of P are eigenvectors with eigenvalue ~0; store as columns of basis (n_dof, n_int). */
    for (int64_t i = 0; i < n_dof; i++)
        for (int64_t j = 0; j < n_int; j++)
            basis[i * n_int + j] = P[j * n_dof + i];
    gdft_arena_free(mark);
    return 0;
}

/* Project Cartesian Hessian (n_dof, n_dof) into internal basis (n_dof, n_int): basis^T @ H @ basis. */
int gdft_geom_phess(const gdft_blas *blas, int64_t n_dof, int64_t n_int, const double *basis,
    const double *hess, double *int_hess) {
    GDFT_SPAN_FN("geom");
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *HB = gdft_take((size_t)(n_dof * n_int) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_int, n_dof, 1.0, hess, n_dof, basis, n_int, 0.0, HB, n_int);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_int, n_int, n_dof, 1.0, basis, n_int, HB, n_int, 0.0, int_hess,
        n_int);
    gdft_arena_free(mark);
    return 0;
}

/* Compute lowest mass-weighted internal eigenvalue and corresponding unit mode in mass-weighted coords. */
int gdft_geom_minm(const gdft_blas *blas, int64_t n_dof, int64_t n_int, const double *basis,
    const double *sqrt_masses, const double *hess, double *lowest_eval,
    double *lowest_mode) {
    GDFT_SPAN_FN("geom");
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *H_mw = gdft_take((size_t)(n_dof * n_dof) * sizeof(double));
    double *H_int = gdft_take((size_t)(n_int * n_int) * sizeof(double));
    double *evals = gdft_take((size_t)n_int * sizeof(double));

    for (int64_t i = 0; i < n_dof; i++) {
        const double inv_si = 1.0 / sqrt_masses[i];
        for (int64_t j = 0; j < n_dof; j++)
            H_mw[i * n_dof + j] = hess[i * n_dof + j] * inv_si / sqrt_masses[j];
    }
    gdft_geom_phess(blas, n_dof, n_int, basis, H_mw, H_int);
    for (int64_t i = 0; i < n_int; i++)
        for (int64_t j = 0; j < i; j++) {
            const double avg = 0.5 * (H_int[i * n_int + j] + H_int[j * n_int + i]);
            H_int[i * n_int + j] = avg;
            H_int[j * n_int + i] = avg;
        }
    const int info = gdft_eigh(blas, n_int, H_int, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    *lowest_eval = evals[0];
    if (lowest_mode) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_int, 1.0, basis, n_int, H_int, 1, 0.0, lowest_mode, 1);
        const double norm = geom_norm_n(lowest_mode, n_dof);
        if (norm > 0.0) {
            const double inv = 1.0 / norm;
            for (int64_t i = 0; i < n_dof; i++)
                lowest_mode[i] *= inv;
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute CI-NEB forces on all n_images - 2 interior images; returns max |force| in *max_force. */
void gdft_geom_nebf(int64_t n_images, int64_t n_dof, const double *xyz, const double *e,
    const double *grads, double k_spr, int64_t climb_idx, double *frc,
    double *max_frc) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    double *tang = gdft_take((size_t)n_dof * sizeof(double));
    double *forward = gdft_take((size_t)n_dof * sizeof(double));
    double *backward = gdft_take((size_t)n_dof * sizeof(double));
    double max_abs = 0.0;

    for (int64_t idx = 1; idx < n_images - 1; idx++) {
        const double *prev = xyz + (idx - 1) * n_dof;
        const double *cur = xyz + idx * n_dof;
        const double *next = xyz + (idx + 1) * n_dof;
        const double e_prev = e[idx - 1];
        const double e_cur = e[idx];
        const double e_next = e[idx + 1];

        for (int64_t k = 0; k < n_dof; k++) {
            forward[k] = next[k] - cur[k];
            backward[k] = cur[k] - prev[k];
        }
        if (e_next > e_cur && e_cur > e_prev) {
            memcpy(tang, forward, (size_t)n_dof * sizeof(double));
        } else if (e_prev > e_cur && e_cur > e_next) {
            memcpy(tang, backward, (size_t)n_dof * sizeof(double));
        } else {
            const double d1 = fabs(e_next - e_cur);
            const double d2 = fabs(e_prev - e_cur);
            const double d_max = d1 > d2 ? d1 : d2;
            const double d_min = d1 < d2 ? d1 : d2;
            if (e_next > e_prev) {
                for (int64_t k = 0; k < n_dof; k++)
                    tang[k] = forward[k] * d_max + backward[k] * d_min;
            } else {
                for (int64_t k = 0; k < n_dof; k++)
                    tang[k] = forward[k] * d_min + backward[k] * d_max;
            }
        }
        const double t_norm = geom_norm_n(tang, n_dof);
        if (t_norm > GEOM_VFLR) {
            const double inv = 1.0 / t_norm;
            for (int64_t k = 0; k < n_dof; k++)
                tang[k] *= inv;
        } else {
            memset(tang, 0, (size_t)n_dof * sizeof(double));
        }

        const double *grad = grads + idx * n_dof;
        const double par = -fdot(grad, tang, n_dof);
        double *out = frc + (idx - 1) * n_dof;
        if (idx == climb_idx) {
            for (int64_t k = 0; k < n_dof; k++)
                out[k] = -grad[k] - 2.0 * par * tang[k];
        } else {
            const double f_len = geom_norm_n(forward, n_dof);
            const double b_len = geom_norm_n(backward, n_dof);
            const double spring = k_spr * (f_len - b_len);
            for (int64_t k = 0; k < n_dof; k++)
                out[k] = -grad[k] + (spring - par) * tang[k];
        }
        for (int64_t k = 0; k < n_dof; k++) {
            const double a = fabs(out[k]);
            if (a > max_abs)
                max_abs = a;
        }
    }
    *max_frc = max_abs;
    gdft_arena_free(mark);
}

/* Redistribute interior images uniformly by cumulative Cartesian arc length in-place. */
void gdft_geom_reparam(int64_t n_images, int64_t n_dof, double *xyz) {
    GDFT_SPAN_FN("geom");
    if (n_images < 3)
        return;
    const gdft_mark mark = gdft_arena_mark();
    double *lens = gdft_take((size_t)n_images * sizeof(double));
    double *upd = gdft_take((size_t)(n_images * n_dof) * sizeof(double));

    lens[0] = 0.0;
    for (int64_t i = 1; i < n_images; i++) {
        const double *a = xyz + (i - 1) * n_dof;
        const double *b = xyz + i * n_dof;
        double sq = 0.0;
        for (int64_t k = 0; k < n_dof; k++) {
            const double d = b[k] - a[k];
            sq += d * d;
        }
        lens[i] = lens[i - 1] + sqrt(sq);
    }
    const double tot = lens[n_images - 1];
    if (tot <= GEOM_VFLR) {
        gdft_arena_free(mark);
        return;
    }

    memcpy(upd, xyz, (size_t)n_dof * sizeof(double));
    memcpy(upd + (n_images - 1) * n_dof, xyz + (n_images - 1) * n_dof, (size_t)n_dof * sizeof(double));
    for (int64_t i = 1; i < n_images - 1; i++) {
        const double tgt = tot * ((double)i / (double)(n_images - 1));
        int64_t seg = 0;
        while (seg < n_images - 2 && lens[seg + 1] < tgt)
            seg++;
        const double span = lens[seg + 1] - lens[seg];
        const double frac = span > GEOM_VFLR ? ((tgt - lens[seg]) / span) : 0.0;
        const double *s0 = xyz + seg * n_dof;
        const double *s1 = xyz + (seg + 1) * n_dof;
        double *dst = upd + i * n_dof;
        for (int64_t k = 0; k < n_dof; k++)
            dst[k] = (1.0 - frac) * s0[k] + frac * s1[k];
    }
    memcpy(xyz, upd, (size_t)(n_images * n_dof) * sizeof(double));
    gdft_arena_free(mark);
}

/* Apply clamped force displacements to interior band images coords[1 .. n_images - 2]. */
void gdft_geom_nebs(int64_t n_images, int64_t n_dof, double *xyz, const double *frc, double step_size,
    double max_disp) {
    GDFT_SPAN_FN("geom");
    for (int64_t idx = 1; idx < n_images - 1; idx++) {
        const double *f = frc + (idx - 1) * n_dof;
        double *c = xyz + idx * n_dof;
        const double f_norm = geom_norm_n(f, n_dof);
        const double disp_norm = step_size * f_norm;
        const double scl = (disp_norm > max_disp && disp_norm > 0.0) ? (max_disp / f_norm) : step_size;
        for (int64_t k = 0; k < n_dof; k++)
            c[k] += scl * f[k];
    }
}

/* Relax a newly grown GSM node perpendicular to the chord direction. */
void gdft_geom_perp(int64_t n_dof, const double *new_node, const double *dir,
    const double *grad, double step_size, double max_disp, double *out_node) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    double *tang = gdft_take((size_t)n_dof * sizeof(double));
    double *perp = gdft_take((size_t)n_dof * sizeof(double));

    const double d_norm = geom_norm_n(dir, n_dof);
    if (d_norm > GEOM_VFLR) {
        const double inv = 1.0 / d_norm;
        for (int64_t k = 0; k < n_dof; k++)
            tang[k] = dir[k] * inv;
    } else {
        memset(tang, 0, (size_t)n_dof * sizeof(double));
    }
    const double g_par = fdot(grad, tang, n_dof);
    for (int64_t k = 0; k < n_dof; k++)
        perp[k] = -grad[k] + g_par * tang[k];

    const double p_norm = geom_norm_n(perp, n_dof);
    const double disp_norm = step_size * p_norm;
    const double scl = (disp_norm > max_disp && disp_norm > 0.0) ? (max_disp / p_norm) : step_size;
    for (int64_t k = 0; k < n_dof; k++)
        out_node[k] = new_node[k] + scl * perp[k];
    gdft_arena_free(mark);
}

/* Symmetric 4x4 Jacobi eigensolver returning eigenvalues ascending and row-major eigenvectors. */
static void geom_eigh4(double a[16], double w[4], double v[16]) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            v[i * 4 + j] = (i == j) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 32; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 3; p++)
            for (int q = p + 1; q < 4; q++)
                off += fabs(a[p * 4 + q]);
        if (off < 1e-15)
            break;
        for (int p = 0; p < 3; p++) {
            for (int q = p + 1; q < 4; q++) {
                const double apq = a[p * 4 + q];
                if (fabs(apq) < 1e-16)
                    continue;
                const double app = a[p * 4 + p], aqq = a[q * 4 + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                a[p * 4 + p] = app - t * apq;
                a[q * 4 + q] = aqq + t * apq;
                a[p * 4 + q] = a[q * 4 + p] = 0.0;
                for (int r = 0; r < 4; r++) {
                    if (r == p || r == q)
                        continue;
                    const double arp = a[r * 4 + p], arq = a[r * 4 + q];
                    a[r * 4 + p] = a[p * 4 + r] = c * arp - s * arq;
                    a[r * 4 + q] = a[q * 4 + r] = s * arp + c * arq;
                }
                for (int r = 0; r < 4; r++) {
                    const double vrp = v[r * 4 + p], vrq = v[r * 4 + q];
                    v[r * 4 + p] = c * vrp - s * vrq;
                    v[r * 4 + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < 4; i++)
        w[i] = a[i * 4 + i];
    /* Sort ascending and store eigenvectors as rows of v_row -> overwrite a then copy back. */
    int ord[4] = { 0, 1, 2, 3 };
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 4; j++)
            if (w[ord[j]] < w[ord[i]]) {
                const int tmp = ord[i];
                ord[i] = ord[j], ord[j] = tmp;
            }
    double w_s[4], v_s[16];
    for (int i = 0; i < 4; i++) {
        w_s[i] = w[ord[i]];
        for (int r = 0; r < 4; r++)
            v_s[i * 4 + r] = v[r * 4 + ord[i]];
    }
    memcpy(w, w_s, sizeof(w_s));
    memcpy(v, v_s, sizeof(v_s));
}

/* Compute (dF / d r_{i, alpha}) * q for Davenport matrix F(C), where C_{a,b} = sum_i r_{i,a} y_{i,b}. */
static void geom_df_q(int alpha, const double y[3], const double q[4], double dq_out[4]) {
    /* Row alpha of dC is y^T, other rows are 0. */
    double c[3][3] = { { 0 } };
    c[alpha][0] = y[0], c[alpha][1] = y[1], c[alpha][2] = y[2];
    const double f00 = c[0][0] + c[1][1] + c[2][2];
    const double f01 = c[2][1] - c[1][2];
    const double f02 = c[0][2] - c[2][0];
    const double f03 = c[1][0] - c[0][1];
    const double f11 = c[0][0] - c[1][1] - c[2][2];
    const double f12 = c[0][1] + c[1][0];
    const double f13 = c[0][2] + c[2][0];
    const double f22 = -c[0][0] + c[1][1] - c[2][2];
    const double f23 = c[1][2] + c[2][1];
    const double f33 = -c[0][0] - c[1][1] + c[2][2];
    dq_out[0] = f00 * q[0] + f01 * q[1] + f02 * q[2] + f03 * q[3];
    dq_out[1] = f01 * q[0] + f11 * q[1] + f12 * q[2] + f13 * q[3];
    dq_out[2] = f02 * q[0] + f12 * q[1] + f22 * q[2] + f23 * q[3];
    dq_out[3] = f03 * q[0] + f13 * q[1] + f23 * q[2] + f33 * q[3];
}

double gdft_geom_tric_rot(int64_t n_frag, const double *x_ref, const double *x_cur, double *rot_vec, double *jac) {
    GDFT_SPAN_FN("geom");
    rot_vec[0] = rot_vec[1] = rot_vec[2] = 0.0;
    if (jac)
        memset(jac, 0, (size_t)(9 * n_frag) * sizeof(double));
    if (n_frag < 2)
        return 0.0;
    double cref[3] = { 0.0, 0.0, 0.0 }, ccur[3] = { 0.0, 0.0, 0.0 };
    const double inv_n = 1.0 / (double)n_frag;
    for (int64_t i = 0; i < n_frag; i++) {
        for (int k = 0; k < 3; k++) {
            cref[k] += x_ref[3 * i + k] * inv_n;
            ccur[k] += x_cur[3 * i + k] * inv_n;
        }
    }
    double r2_sum = 0.0;
    double C[3][3] = { { 0 } };
    for (int64_t i = 0; i < n_frag; i++) {
        const double y[3] = { x_ref[3 * i] - cref[0], x_ref[3 * i + 1] - cref[1], x_ref[3 * i + 2] - cref[2] };
        const double r[3] = { x_cur[3 * i] - ccur[0], x_cur[3 * i + 1] - ccur[1], x_cur[3 * i + 2] - ccur[2] };
        r2_sum += y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                C[a][b] += r[a] * y[b];
    }
    const double rf = sqrt(r2_sum * inv_n);
    if (rf < 1e-8)
        return 0.0;
    double F[16] = {
        C[0][0] + C[1][1] + C[2][2], C[2][1] - C[1][2], C[0][2] - C[2][0], C[1][0] - C[0][1],
        C[2][1] - C[1][2], C[0][0] - C[1][1] - C[2][2], C[0][1] + C[1][0], C[0][2] + C[2][0],
        C[0][2] - C[2][0], C[0][1] + C[1][0], -C[0][0] + C[1][1] - C[2][2], C[1][2] + C[2][1],
        C[1][0] - C[0][1], C[0][2] + C[2][0], C[1][2] + C[2][1], -C[0][0] - C[1][1] + C[2][2]
    };
    double eval[4], evec[16];
    geom_eigh4(F, eval, evec);
    double q[4] = { evec[12], evec[13], evec[14], evec[15] };
    if (q[0] < 0.0) {
        for (int k = 0; k < 4; k++)
            q[k] = -q[k];
    }
    const double s2 = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    const double s = sqrt(s2);
    double c_scl, dc_dq0;
    if (s < 1e-6) {
        c_scl = 2.0 + s2 / 3.0 + (2.0 / 15.0) * s2 * s2;
        dc_dq0 = -(2.0 / 3.0) * q[0] - (8.0 / 15.0) * q[0] * s2;
    } else {
        const double q0c = q[0] > 1.0 ? 1.0 : q[0];
        const double theta = 2.0 * acos(q0c);
        c_scl = theta / s;
        dc_dq0 = (-2.0 + q0c * c_scl) / s2;
    }
    for (int k = 0; k < 3; k++)
        rot_vec[k] = rf * c_scl * q[k + 1];
    if (!jac)
        return rf;
    /* Pseudo-inverse P = (lambda_3 I - F)^+ = sum_{m<3} (1 / (eval[3] - eval[m])) u_m u_m^T */
    double Pinv[16] = { 0 };
    const double lmax = eval[3];
    for (int m = 0; m < 3; m++) {
        const double gap = lmax - eval[m];
        if (gap < 1e-10 * (1.0 + fabs(lmax)))
            continue;
        const double invg = 1.0 / gap;
        const double *um = evec + 4 * m;
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                Pinv[r * 4 + c] += invg * um[r] * um[c];
    }
    const int64_t ncol = 3 * n_frag;
    double mean[3][3] = { { 0 } };
    for (int64_t i = 0; i < n_frag; i++) {
        const double y[3] = { x_ref[3 * i] - cref[0], x_ref[3 * i + 1] - cref[1], x_ref[3 * i + 2] - cref[2] };
        for (int alpha = 0; alpha < 3; alpha++) {
            double dfq[4], dq[4] = { 0 };
            geom_df_q(alpha, y, q, dfq);
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    dq[r] += Pinv[r * 4 + c] * dfq[c];
            for (int k = 0; k < 3; k++) {
                const double dv = rf * (c_scl * dq[k + 1] + dc_dq0 * q[k + 1] * dq[0]);
                jac[(size_t)k * (size_t)ncol + (size_t)(3 * i + alpha)] = dv;
                mean[k][alpha] += dv * inv_n;
            }
        }
    }
    /* Centering chain rule: d/dx_{i,alpha} = d/dr_{i,alpha} - (1/N) sum_j d/dr_{j,alpha}. */
    for (int k = 0; k < 3; k++) {
        double *row = jac + (size_t)k * (size_t)ncol;
        for (int64_t i = 0; i < n_frag; i++)
            for (int alpha = 0; alpha < 3; alpha++)
                row[3 * i + alpha] -= mean[k][alpha];
    }
    return rf;
}

void gdft_geom_kabsch(int64_t n_atoms, const double *x_ref, const double *x_mov, double *x_out) {
    GDFT_SPAN_FN("geom");
    if (n_atoms <= 0)
        return;
    if (n_atoms == 1) {
        memcpy(x_out, x_ref, 3 * sizeof(double));
        return;
    }
    double cref[3] = { 0.0, 0.0, 0.0 }, cmov[3] = { 0.0, 0.0, 0.0 };
    const double inv_n = 1.0 / (double)n_atoms;
    for (int64_t i = 0; i < n_atoms; i++)
        for (int k = 0; k < 3; k++) {
            cref[k] += x_ref[3 * i + k] * inv_n;
            cmov[k] += x_mov[3 * i + k] * inv_n;
        }
    double C[3][3] = { { 0 } };
    for (int64_t i = 0; i < n_atoms; i++) {
        const double r[3] = { x_ref[3 * i] - cref[0], x_ref[3 * i + 1] - cref[1], x_ref[3 * i + 2] - cref[2] };
        const double y[3] = { x_mov[3 * i] - cmov[0], x_mov[3 * i + 1] - cmov[1], x_mov[3 * i + 2] - cmov[2] };
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                C[a][b] += r[a] * y[b];
    }
    double F[16] = {
        C[0][0] + C[1][1] + C[2][2], C[2][1] - C[1][2], C[0][2] - C[2][0], C[1][0] - C[0][1],
        C[2][1] - C[1][2], C[0][0] - C[1][1] - C[2][2], C[0][1] + C[1][0], C[0][2] + C[2][0],
        C[0][2] - C[2][0], C[0][1] + C[1][0], -C[0][0] + C[1][1] - C[2][2], C[1][2] + C[2][1],
        C[1][0] - C[0][1], C[0][2] + C[2][0], C[1][2] + C[2][1], -C[0][0] - C[1][1] + C[2][2]
    };
    double eval[4], evec[16];
    geom_eigh4(F, eval, evec);
    const double q0 = evec[12], q1 = evec[13], q2 = evec[14], q3 = evec[15];
    const double R[3][3] = {
        { 1.0 - 2.0 * (q2 * q2 + q3 * q3), 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2) },
        { 2.0 * (q1 * q2 + q0 * q3), 1.0 - 2.0 * (q1 * q1 + q3 * q3), 2.0 * (q2 * q3 - q0 * q1) },
        { 2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1), 1.0 - 2.0 * (q1 * q1 + q2 * q2) }
    };
    for (int64_t i = 0; i < n_atoms; i++) {
        const double y[3] = { x_mov[3 * i] - cmov[0], x_mov[3 * i + 1] - cmov[1], x_mov[3 * i + 2] - cmov[2] };
        for (int a = 0; a < 3; a++)
            x_out[3 * i + a] = cref[a] + R[a][0] * y[0] + R[a][1] * y[1] + R[a][2] * y[2];
    }
}


/* ============================================================================
 * Active-Region O(1) TRIC Optimization: O(1) Active-Region / Frozen-Environment TRIC + delta_geom Opt
 * References: Wang & Song JCP 144, 214108 (2016); Almlof et al. JCC 3, 385 (1982).
 * ============================================================================ */
#include "../../include/gdft/gdft_mat.h"

int gdft_active_opt_init(gdft_active_opt_ctx *ctx, int natm_tot, const double *xyz_init,
    const int *act_idx, int n_act, int nbas_tot, int n_gblk_tot, double r_buf_bohr) {
    if (!ctx || !xyz_init || !act_idx || natm_tot < 1 || n_act < 1 || n_act > natm_tot) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->natm_tot = natm_tot;
    ctx->n_act = n_act;
    ctx->nbas_tot = nbas_tot;
    ctx->n_gblk_tot = n_gblk_tot;
    ctx->r_buf_bohr = (r_buf_bohr > 0.0) ? r_buf_bohr : 8.0;
    ctx->tau_geom = 1e-5;
    ctx->k_refresh = 10;

    ctx->act_idx = (int *)calloc((size_t)n_act, sizeof(int));
    ctx->ref_xyz = (double *)calloc((size_t)natm_tot * 3, sizeof(double));
    ctx->dirty_shell = (uint8_t *)calloc((size_t)(nbas_tot > 0 ? nbas_tot : 1), sizeof(uint8_t));
    ctx->dirty_gblk = (uint8_t *)calloc((size_t)(n_gblk_tot > 0 ? n_gblk_tot : 1), sizeof(uint8_t));
    if (!ctx->act_idx || !ctx->ref_xyz || !ctx->dirty_shell || !ctx->dirty_gblk) {
        gdft_active_opt_free(ctx);
        return -1;
    }
    memcpy(ctx->act_idx, act_idx, (size_t)n_act * sizeof(int));
    memcpy(ctx->ref_xyz, xyz_init, (size_t)natm_tot * 3 * sizeof(double));

    /* Identify buffer atoms within r_buf_bohr of active region */
    const gdft_mark am = gdft_arena_mark();
    uint8_t *is_act = gdft_take_zeros((size_t)natm_tot * sizeof(uint8_t));
    for (int i = 0; i < n_act; i++)
        if (act_idx[i] >= 0 && act_idx[i] < natm_tot) is_act[act_idx[i]] = 1;
    int *buf_tmp = gdft_take((size_t)natm_tot * sizeof(int));
    int n_buf = 0;
    const double r2_cut = ctx->r_buf_bohr * ctx->r_buf_bohr;
    for (int a = 0; a < natm_tot; a++) {
        if (is_act[a]) continue;
        int near_act = 0;
        for (int i = 0; i < n_act; i++) {
            const int b = act_idx[i];
            const double dx = xyz_init[a * 3 + 0] - xyz_init[b * 3 + 0];
            const double dy = xyz_init[a * 3 + 1] - xyz_init[b * 3 + 1];
            const double dz = xyz_init[a * 3 + 2] - xyz_init[b * 3 + 2];
            if (dx * dx + dy * dy + dz * dz <= r2_cut) { near_act = 1; break; }
        }
        if (near_act) buf_tmp[n_buf++] = a;
    }
    ctx->n_buf = n_buf;
    if (n_buf > 0) {
        ctx->buf_idx = (int *)calloc((size_t)n_buf, sizeof(int));
        if (!ctx->buf_idx) { gdft_arena_free(am); gdft_active_opt_free(ctx); return -1; }
        memcpy(ctx->buf_idx, buf_tmp, (size_t)n_buf * sizeof(int));
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_active_opt_free(gdft_active_opt_ctx *ctx) {
    if (!ctx) return;
    free(ctx->act_idx); free(ctx->buf_idx); free(ctx->ref_xyz);
    free(ctx->dirty_shell); free(ctx->dirty_gblk);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_active_opt_update_dirty(gdft_active_opt_ctx *ctx, const double *xyz_new,
    const int *shell_atom, const double *gblk_center, int *need_full_refresh) {
    if (!ctx || !xyz_new) return -1;
    ctx->step_since_refresh++;
    const int full = (ctx->step_since_refresh >= ctx->k_refresh) ? 1 : 0;
    if (full) ctx->step_since_refresh = 0;
    if (need_full_refresh) *need_full_refresh = full;

    const gdft_mark am = gdft_arena_mark();
    uint8_t *atom_dirty = gdft_take_zeros((size_t)ctx->natm_tot * sizeof(uint8_t));
    const double tau2 = ctx->tau_geom * ctx->tau_geom;
    for (int i = 0; i < ctx->n_act; i++) {
        const int a = ctx->act_idx[i];
        const double dx = xyz_new[a * 3 + 0] - ctx->ref_xyz[a * 3 + 0];
        const double dy = xyz_new[a * 3 + 1] - ctx->ref_xyz[a * 3 + 1];
        const double dz = xyz_new[a * 3 + 2] - ctx->ref_xyz[a * 3 + 2];
        if (full || dx * dx + dy * dy + dz * dz > tau2) atom_dirty[a] = 1;
    }
    if (shell_atom && ctx->nbas_tot > 0) {
        for (int s = 0; s < ctx->nbas_tot; s++) {
            const int a = shell_atom[s];
            ctx->dirty_shell[s] = (full || (a >= 0 && a < ctx->natm_tot && atom_dirty[a])) ? 1 : 0;
        }
    }
    if (gblk_center && ctx->n_gblk_tot > 0) {
        const double rg2 = ctx->r_buf_bohr * ctx->r_buf_bohr;
        for (int b = 0; b < ctx->n_gblk_tot; b++) {
            if (full) { ctx->dirty_gblk[b] = 1; continue; }
            uint8_t dflag = 0;
            for (int i = 0; i < ctx->n_act; i++) {
                const int a = ctx->act_idx[i];
                if (!atom_dirty[a]) continue;
                const double dx = gblk_center[b * 3 + 0] - xyz_new[a * 3 + 0];
                const double dy = gblk_center[b * 3 + 1] - xyz_new[a * 3 + 1];
                const double dz = gblk_center[b * 3 + 2] - xyz_new[a * 3 + 2];
                if (dx * dx + dy * dy + dz * dz <= rg2) { dflag = 1; break; }
            }
            ctx->dirty_gblk[b] = dflag;
        }
    }
    if (full) memcpy(ctx->ref_xyz, xyz_new, (size_t)ctx->natm_tot * 3 * sizeof(double));
    gdft_arena_free(am);
    return 0;
}

int gdft_tric_active_step(const gdft_active_opt_ctx *ctx, const double *xyz,
    const double *grad_act, const double *h_act, double trust_r, double *dxyz_act) {
    if (!ctx || !xyz || !grad_act || !dxyz_act || ctx->n_act < 1) return -1;
    const int n_act = ctx->n_act;
    const int dof = 3 * n_act;
    const double tr = (trust_r > 1e-6) ? trust_r : 0.2;
    const gdft_mark am = gdft_arena_mark();

    /* Strictly O(n_act^3) = O(1) independent of total system size natm_tot! */
    if (!h_act) {
        double gn2 = 0.0;
        for (int i = 0; i < dof; i++) gn2 += grad_act[i] * grad_act[i];
        const double gn = sqrt(gn2);
        const double sc = (gn > tr && gn > 1e-14) ? (tr / gn) : 1.0;
        for (int i = 0; i < dof; i++) dxyz_act[i] = -sc * grad_act[i];
        gdft_arena_free(am);
        return 0;
    }

    /* Regularized Levenberg-Marquardt / trust-region Newton solve on active subspace (dof x dof) */
    double *A = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *rhs = gdft_take((size_t)dof * sizeof(double));
    double *sol = gdft_take((size_t)dof * sizeof(double));
    double damp = 1e-6;
    for (int attempt = 0; attempt < 12; attempt++) {
        for (int i = 0; i < dof; i++) {
            rhs[i] = -grad_act[i];
            for (int j = 0; j < dof; j++)
                A[i * dof + j] = 0.5 * (h_act[i * dof + j] + h_act[j * dof + i]) + (i == j ? damp : 0.0);
        }
        /* Cholesky solve on SPD regularized active Hessian */
        int spd = 1;
        for (int i = 0; i < dof && spd; i++) {
            for (int j = 0; j <= i; j++) {
                double s = A[i * dof + j];
                for (int k = 0; k < j; k++) s -= A[i * dof + k] * A[j * dof + k];
                if (i == j) {
                    if (s <= 1e-12) { spd = 0; break; }
                    A[i * dof + j] = sqrt(s);
                } else {
                    A[i * dof + j] = s / A[j * dof + j];
                }
            }
        }
        if (!spd) { damp = fmax(damp * 10.0, 1e-2); continue; }
        for (int i = 0; i < dof; i++) {
            double s = rhs[i];
            for (int k = 0; k < i; k++) s -= A[i * dof + k] * sol[k];
            sol[i] = s / A[i * dof + i];
        }
        for (int i = dof - 1; i >= 0; i--) {
            double s = sol[i];
            for (int k = i + 1; k < dof; k++) s -= A[k * dof + i] * sol[k];
            sol[i] = s / A[i * dof + i];
        }
        double nrm2 = 0.0;
        for (int i = 0; i < dof; i++) nrm2 += sol[i] * sol[i];
        const double nrm = sqrt(nrm2);
        if (nrm <= tr || attempt == 11) {
            const double sc = (nrm > tr && nrm > 1e-14) ? (tr / nrm) : 1.0;
            for (int i = 0; i < dof; i++) dxyz_act[i] = sc * sol[i];
            break;
        }
        damp = fmax(damp * 4.0, 1e-2);
    }

    gdft_arena_free(am);
    return 0;
}
