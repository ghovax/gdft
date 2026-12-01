#include "../include/gdft/gdft_trc.h"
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
int gdft_proj_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const float *facs,
    const float *c, int nthreads, float *out) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
#ifdef __EMSCRIPTEN__
    /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
    int *const failp = &failed;
#pragma omp parallel num_threads(nthreads)
#else
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
#endif
    {
#ifdef __EMSCRIPTEN__
        int failed = 0;
#else
#endif
        GDFT_SPAN_WORK("geom");
        float *half = gdft_scr(0, (size_t)(n * o) * sizeof(float));
        failed = !half;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (failed)
                continue;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0f, facs + p * n * n, n, c, o, 0.0f, half, o);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0f, c, o, half, o, 0.0f, out + p * o * o, o);
        }
#ifdef __EMSCRIPTEN__
#pragma omp atomic
        *failp |= failed;
    }
#else
    }
#endif
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* weights[Q] += scale C d_Q C^T, d (naux, o, o), weights (naux, n, n). */
int gdft_expand_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const float *d, const float *c,
    float scl, int nthreads, float *wts) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
#ifdef __EMSCRIPTEN__
    /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
    int *const failp = &failed;
#pragma omp parallel num_threads(nthreads)
#else
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
#endif
    {
#ifdef __EMSCRIPTEN__
        int failed = 0;
#else
#endif
        GDFT_SPAN_WORK("geom");
        float *half = gdft_scr(1, (size_t)(n * o) * sizeof(float));
        failed = !half;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < naux; q++) {
            if (failed)
                continue;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0f, c, o, d + q * o * o, o, 0.0f, half, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, scl, half, o, c, o, 1.0f, wts + q * n * n, n);
        }
#ifdef __EMSCRIPTEN__
#pragma omp atomic
        *failp |= failed;
    }
#else
    }
#endif
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* MO projections of skeleton Fock and overlap derivatives in C, parallel over perturbations. */

/* Project overlap_first (npert, n, n) and fock_first (npert, n, n) into (o, o) and (o, v) MO blocks. */
int gdft_proj_d(const gdft_blas *blas, int64_t npert, int64_t n, int64_t o, int64_t v, int nthreads,
    const float *occ, const float *virt, const float *ovlp, const float *fock,
    float *ovlp_oo, float *ovlp_ov, float *fock_oo, float *fock_ov) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
        const gdft_mark mark = gdft_arena_mark();
        float *half = gdft_take((size_t)(o * n) * sizeof(float));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npert; p++) {
            const float *sp = ovlp + p * n * n;
            const float *fp = fock + p * n * n;
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0F, occ, o, sp, n, 0.0F, half, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0F, half, n, occ, o, 0.0F, ovlp_oo + p * o * o, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0F, half, n, virt, v, 0.0F, ovlp_ov + p * o * v, v);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0F, occ, o, fp, n, 0.0F, half, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0F, half, n, occ, o, 0.0F, fock_oo + p * o * o, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0F, half, n, virt, v, 0.0F, fock_ov + p * o * v, v);
        }
        gdft_arena_free(mark);
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Block-Krylov orthonormalization and residual updates in single precision using BLAS, LAPACK, and gdft_arena. */

/* Project candidates (m, dim) orthogonal to basis (k, dim) twice, then orthonormalize via Gram eigendecomposition.
 * Writes up to m orthonormal rows into out (m, dim) and sets *out_count. candidates may be modified in place. */
int gdft_krylov_orth(const gdft_blas *blas, int64_t m, int64_t k, int64_t dim, float dir_flr, float rank_flr,
    float *cands, const float *basis, float *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    *out_cnt = 0;
    if (m <= 0 || dim <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *ovlp = k > 0 ? gdft_take((size_t)(m * k) * sizeof(float)) : NULL;
    float *gram = gdft_take((size_t)(m * m) * sizeof(float));
    float *evals = gdft_take((size_t)m * sizeof(float));
    float *scl = gdft_take((size_t)(m * m) * sizeof(float));

    if (k > 0) {
        for (int round = 0; round < 2; round++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, m, k, dim, 1.0F, cands, dim, basis, dim, 0.0F, ovlp, k);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, cands,
                dim);
        }
    }
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, m, dim, 1.0F, cands, dim, 0.0F, gram, m);
    if (gdft_eigh_f32(blas, m, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    const float top = evals[m - 1] > 0.0F ? evals[m - 1] : 0.0F;
    const float d2 = dir_flr * dir_flr;
    const float r_cut = rank_flr * top;
    const float cut = d2 > r_cut ? d2 : r_cut;
    int64_t keep = 0;
    for (int64_t i = 0; i < m; i++) {
        if (evals[i] > cut) {
            const float inv = 1.0F / sqrtf(evals[i]);
            for (int64_t j = 0; j < m; j++)
                scl[keep * m + j] = gram[i * m + j] * inv;
            keep++;
        }
    }
    if (keep == 0) {
        gdft_arena_free(mark);
        return 0;
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, m, 1.0F, scl, m, cands, dim, 0.0F, out, dim);
    if (k > 0) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, keep, k, dim, 1.0F, out, dim, basis, dim, 0.0F, ovlp, k);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, out, dim);
    }
    /* Second Gram orthonormalization replaces an O(dim * keep^2) QR factorization. */
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, keep, dim, 1.0F, out, dim, 0.0F, gram, keep);
    if (gdft_eigh_f32(blas, keep, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    int64_t final_keep = 0;
    const float f_top = evals[keep - 1] > 0.0F ? evals[keep - 1] : 0.0F;
    const float f_cut = 1.0e-12F * f_top;
    for (int64_t i = 0; i < keep; i++) {
        if (evals[i] > f_cut) {
            const float inv = 1.0F / sqrtf(evals[i]);
            for (int64_t j = 0; j < keep; j++)
                scl[final_keep * keep + j] = gram[i * keep + j] * inv;
            final_keep++;
        }
    }
    if (final_keep > 0) {
        float *tmp = gdft_take((size_t)(final_keep * dim) * sizeof(float));
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, final_keep, dim, keep, 1.0F, scl, keep, out, dim, 0.0F, tmp,
            dim);
        memcpy(out, tmp, (size_t)(final_keep * dim) * sizeof(float));
    }
    *out_cnt = final_keep;
    gdft_arena_free(mark);
    return 0;
}

/* Compute residual = projected - coefficients^T @ product and weighted Euclidean row norms.
 * projected: (count, dim); coefficients: (size, count); product: (size, dim); weight: (dim,) or NULL. */
int gdft_krylov_res(const gdft_blas *blas, int64_t cnt, int64_t size, int64_t dim, int nthreads,
    const float *proj, const float *coeff, const float *prod, const float *wt,
    float *res, float *norms) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    memcpy(res, proj, (size_t)(cnt * dim) * sizeof(float));
    if (size > 0) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, dim, size, -1.0F, coeff, cnt, prod, dim, 1.0F,
            res, dim);
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const float *restrict row = res + c * dim;
            double sum = 0.0;
            if (wt) {
#pragma omp simd reduction(+ : sum)
                for (int64_t j = 0; j < dim; j++) {
                    const double v = (double)row[j] * (double)wt[j];
                    sum += v * v;
                }
            } else {
#pragma omp simd reduction(+ : sum)
                for (int64_t j = 0; j < dim; j++) {
                    const double v = (double)row[j];
                    sum += v * v;
                }
            }
            norms[c] = (float)sqrt(sum);
        }
    }
    return 0;
}

/* Consolidated geometry path, internal-coordinate, Wilson B-matrix, P-RFO, IRC, and NEB/GSM kernels. */

#define GEOM_VFLR 1.0e-12f
#define GEOM_LINCOS 0.999999f
#define GEOM_TINY 1.0e-14f
#define GEOM_SEC_TOL 1.0e-6f
#define GEOM_SHFT_OFF 1.0e-5f
#define GEOM_MINSHIFT -1.0e8f
#define GEOM_SEC_NITER 80
#define GDFT_GEOM_PI 3.14159265358979323846f

static inline float geom_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void geom_cross3(const float *a, const float *b, float *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float geom_dot3(const float *a, const float *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline float geom_norm3(const float *a) {
    return sqrtf(geom_dot3(a, a));
}

static inline float geom_norm_n(const float *a, int64_t n) {
    return sqrtf(fdot(a, a, n));
}

/* Detect covalent bonds from atomic coordinates and covalent radii. Returns number of bonds. */
int64_t gdft_geom_bonds(int64_t n_atoms, const float *xyz, const float *rad, float bond_scl,
    int32_t *bond_left, int32_t *bond_right) {
    GDFT_SPAN_FN("geom");
    int64_t cnt = 0;
    for (int64_t left = 0; left < n_atoms; left++) {
        const float *cl = xyz + 3 * left;
        const float rl = rad[left];
        for (int64_t right = left + 1; right < n_atoms; right++) {
            const float *cr = xyz + 3 * right;
            const float dx = cl[0] - cr[0];
            const float dy = cl[1] - cr[1];
            const float dz = cl[2] - cr[2];
            const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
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
void gdft_geom_q(int64_t n_atoms, const float *xyz, int64_t n_int, const int32_t *specs,
    float *vals) {
    GDFT_SPAN_FN("geom");
    (void)n_atoms;
    for (int64_t i = 0; i < n_int; i++) {
        const int32_t *s = specs + 5 * i;
        const int32_t kind = s[0];
        if (kind == 0) {
            const float *a = xyz + 3 * s[1];
            const float *b = xyz + 3 * s[2];
            const float d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
            vals[i] = geom_norm3(d);
        } else if (kind == 1) {
            const float *a = xyz + 3 * s[1];
            const float *c = xyz + 3 * s[2];
            const float *b = xyz + 3 * s[3];
            const float left[3] = { a[0] - c[0], a[1] - c[1], a[2] - c[2] };
            const float right[3] = { b[0] - c[0], b[1] - c[1], b[2] - c[2] };
            const float denom = fmaxf(geom_norm3(left) * geom_norm3(right), GEOM_VFLR);
            const float cosine = geom_clampf(geom_dot3(left, right) / denom, -1.0f, 1.0f);
            vals[i] = acosf(cosine);
        } else {
            const float *a = xyz + 3 * s[1];
            const float *b = xyz + 3 * s[2];
            const float *c = xyz + 3 * s[3];
            const float *d = xyz + 3 * s[4];
            const float b1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const float b2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
            const float b3[3] = { d[0] - c[0], d[1] - c[1], d[2] - c[2] };
            float n1[3], n2[3], n1xn2[3];
            geom_cross3(b1, b2, n1);
            geom_cross3(b2, b3, n2);
            geom_cross3(n1, n2, n1xn2);
            const float norm2 = fmaxf(geom_norm3(b2), GEOM_VFLR);
            const float u2[3] = { b2[0] / norm2, b2[1] / norm2, b2[2] / norm2 };
            const float sine = geom_dot3(n1xn2, u2);
            const float cosine = geom_dot3(n1, n2);
            vals[i] = atan2f(sine, cosine);
        }
    }
}

/* Signed difference target - current, wrapping dihedral angles (kind == 2) into (-pi, pi]. */
void gdft_geom_dq(int64_t n_int, const int32_t *specs, const float *tgt, const float *cur,
    float *delta) {
    GDFT_SPAN_FN("geom");
    const float two_pi = 2.0f * GDFT_GEOM_PI;
    for (int64_t i = 0; i < n_int; i++) {
        float d = tgt[i] - cur[i];
        if (specs[5 * i] == 2) {
            d = fmodf(d + GDFT_GEOM_PI, two_pi);
            if (d < 0.0f)
                d += two_pi;
            d -= GDFT_GEOM_PI;
        }
        delta[i] = d;
    }
}

/* Compute exact analytic Wilson B-matrix (n_int, 3 * n_atoms). */
void gdft_geom_bmat(int64_t n_atoms, const float *xyz, int64_t n_int, const int32_t *specs, float *B) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms;
    memset(B, 0, (size_t)(n_int * n_dof) * sizeof(float));
    for (int64_t i = 0; i < n_int; i++) {
        const int32_t *s = specs + 5 * i;
        const int32_t kind = s[0];
        float *row = B + i * n_dof;
        if (kind == 0) {
            const int32_t a_idx = s[1], b_idx = s[2];
            const float *a = xyz + 3 * a_idx;
            const float *b = xyz + 3 * b_idx;
            const float d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
            const float norm = fmaxf(geom_norm3(d), GEOM_VFLR);
            for (int k = 0; k < 3; k++) {
                const float u = d[k] / norm;
                row[3 * a_idx + k] += u;
                row[3 * b_idx + k] -= u;
            }
        } else if (kind == 1) {
            const int32_t a_idx = s[1], c_idx = s[2], b_idx = s[3];
            const float *a = xyz + 3 * a_idx;
            const float *c = xyz + 3 * c_idx;
            const float *b = xyz + 3 * b_idx;
            const float left[3] = { a[0] - c[0], a[1] - c[1], a[2] - c[2] };
            const float right[3] = { b[0] - c[0], b[1] - c[1], b[2] - c[2] };
            const float nl = fmaxf(geom_norm3(left), GEOM_VFLR);
            const float nr = fmaxf(geom_norm3(right), GEOM_VFLR);
            const float ul[3] = { left[0] / nl, left[1] / nl, left[2] / nl };
            const float ur[3] = { right[0] / nr, right[1] / nr, right[2] / nr };
            const float cosine = geom_clampf(geom_dot3(ul, ur), -GEOM_LINCOS, GEOM_LINCOS);
            const float sine = sqrtf(fmaxf(1.0f - cosine * cosine, GEOM_VFLR));
            for (int k = 0; k < 3; k++) {
                const float gf = (cosine * ul[k] - ur[k]) / (nl * sine);
                const float gt = (cosine * ur[k] - ul[k]) / (nr * sine);
                row[3 * a_idx + k] += gf;
                row[3 * b_idx + k] += gt;
                row[3 * c_idx + k] -= (gf + gt);
            }
        } else {
            const int32_t a_idx = s[1], b_idx = s[2], c_idx = s[3], d_idx = s[4];
            const float *a = xyz + 3 * a_idx;
            const float *b = xyz + 3 * b_idx;
            const float *c = xyz + 3 * c_idx;
            const float *d = xyz + 3 * d_idx;
            const float b1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const float b2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
            const float b3[3] = { d[0] - c[0], d[1] - c[1], d[2] - c[2] };
            float n1[3], n2[3];
            geom_cross3(b1, b2, n1);
            geom_cross3(b2, b3, n2);
            const float norm2 = fmaxf(geom_norm3(b2), GEOM_VFLR);
            const float norm2_sq = norm2 * norm2;
            const float ns1 = fmaxf(geom_dot3(n1, n1), GEOM_VFLR);
            const float ns2 = fmaxf(geom_dot3(n2, n2), GEOM_VFLR);
            const float f1 = geom_dot3(b1, b2) / norm2_sq;
            const float f2 = geom_dot3(b3, b2) / norm2_sq;
            for (int k = 0; k < 3; k++) {
                const float g1 = -(norm2 / ns1) * n1[k];
                const float g4 = (norm2 / ns2) * n2[k];
                row[3 * a_idx + k] += g1;
                row[3 * d_idx + k] += g4;
                row[3 * b_idx + k] += (-1.0f - f1) * g1 + f2 * g4;
                row[3 * c_idx + k] += (-1.0f - f2) * g4 + f1 * g1;
            }
        }
    }
}

/* One-sided Jacobi SVD on row-major M (p, q) with p >= q. Computes M^+ (q, p) in M_pinv. */
static void geom_pinv_tall(int64_t p, int64_t q, float *W, float rcond, float *M_pinv) {
    const gdft_mark mark = gdft_arena_mark();
    /* Store W as column-major (q rows of length p) for fast column dot products and vectorization. */
    float *WT = gdft_take((size_t)(q * p) * sizeof(float));
    float *V = gdft_take_zeros((size_t)(q * q) * sizeof(float));
    float *sigma = gdft_take((size_t)q * sizeof(float));
    for (int64_t i = 0; i < p; i++)
        for (int64_t j = 0; j < q; j++)
            WT[j * p + i] = W[i * q + j];
    for (int64_t j = 0; j < q; j++)
        V[j * q + j] = 1.0f;

    const float conv_tol = 1.0e-7f;
    for (int sweep = 0; sweep < 40; sweep++) {
        int conv = 1;
        for (int64_t i = 0; i < q - 1; i++) {
            float *wi = WT + i * p;
            float *vi = V + i * q;
            for (int64_t j = i + 1; j < q; j++) {
                float *wj = WT + j * p;
                float *vj = V + j * q;
                const float alpha = fdot(wi, wi, p);
                const float beta = fdot(wj, wj, p);
                const float gamma = fdot(wi, wj, p);
                const float denom = sqrtf(alpha * beta);
                if (denom <= 0.0f || fabsf(gamma) <= conv_tol * denom)
                    continue;
                conv = 0;
                const float zeta = (beta - alpha) / (2.0f * gamma);
                const float t = (zeta >= 0.0f ? 1.0f : -1.0f) / (fabsf(zeta) + sqrtf(1.0f + zeta * zeta));
                const float c = 1.0f / sqrtf(1.0f + t * t);
                const float s = c * t;
                for (int64_t k = 0; k < p; k++) {
                    const float x = wi[k], y = wj[k];
                    wi[k] = c * x - s * y;
                    wj[k] = s * x + c * y;
                }
                for (int64_t k = 0; k < q; k++) {
                    const float x = vi[k], y = vj[k];
                    vi[k] = c * x - s * y;
                    vj[k] = s * x + c * y;
                }
            }
        }
        if (conv)
            break;
    }

    float sigma_max = 0.0f;
    for (int64_t j = 0; j < q; j++) {
        const float s = geom_norm_n(WT + j * p, p);
        sigma[j] = s;
        if (s > sigma_max)
            sigma_max = s;
    }
    const float cut = rcond * sigma_max;
    /* Scale each column of WT (which is U[:, j] * sigma[j]) by inv_s[j] / sigma[j] = inv_s_sq. */
    for (int64_t j = 0; j < q; j++) {
        const float s = sigma[j];
        const float scl = (s > cut && s > 0.0f) ? (1.0f / (s * s)) : 0.0f;
        float *wj = WT + j * p;
        for (int64_t k = 0; k < p; k++)
            wj[k] *= scl;
    }
    /* M_pinv (q, p): M_pinv[r, c] = sum_j V[j, r] * WT[j, c] (V has row j = eigenvector j). */
    memset(M_pinv, 0, (size_t)(q * p) * sizeof(float));
    for (int64_t j = 0; j < q; j++) {
        if (sigma[j] <= cut || sigma[j] <= 0.0f)
            continue;
        const float *vj = V + j * q;
        const float *uj = WT + j * p;
        for (int64_t r = 0; r < q; r++) {
            const float vr = vj[r];
            float *out = M_pinv + r * p;
            for (int64_t c = 0; c < p; c++)
                out[c] += vr * uj[c];
        }
    }
    gdft_arena_free(mark);
}

/* Moore-Penrose pseudoinverse of row-major A (m, n) -> A_pinv (n, m). */
int gdft_geom_pinv(int64_t m, int64_t n, const float *A, float rcond, float *A_pinv) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (m == 0 || n == 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    if (m >= n) {
        float *W = gdft_take((size_t)(m * n) * sizeof(float));
        memcpy(W, A, (size_t)(m * n) * sizeof(float));
        geom_pinv_tall(m, n, W, rcond, A_pinv);
    } else {
        float *AT = gdft_take((size_t)(n * m) * sizeof(float));
        float *AT_pinv = gdft_take((size_t)(m * n) * sizeof(float));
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
int gdft_geom_hinv(int64_t n_atoms, const float *xyz, const float *rad, float bond_scl, float k_bond,
    float k_angle, float shft, float rcond, float *inv_hess) {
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
    float *bmat = gdft_take((size_t)(n_int * n_dof + 1) * sizeof(float));
    float *hess = gdft_take_zeros((size_t)(n_dof * n_dof) * sizeof(float));
    gdft_geom_bmat(n_atoms, xyz, n_int, specs, bmat);
    for (int64_t k = 0; k < n_int; k++) {
        const float force = specs[5 * k] == 0 ? k_bond : k_angle;
        const float *row = bmat + k * n_dof;
        for (int64_t i = 0; i < n_dof; i++) {
            const float scaled = force * row[i];
            float *out = hess + i * n_dof;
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

/* Iterative Newton-Raphson back-transformation of delta_internal into Cartesian coords (n_atoms, 3). */
int gdft_geom_bxf(const gdft_blas *blas, int64_t n_atoms, float *xyz, int64_t n_int, const int32_t *specs,
    const float *delta_int, int max_iter, float tol, float rcond) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms;
    const gdft_mark mark = gdft_arena_mark();
    float *tgt = gdft_take((size_t)n_int * sizeof(float));
    float *cur_q = gdft_take((size_t)n_int * sizeof(float));
    float *res = gdft_take((size_t)n_int * sizeof(float));
    float *B = gdft_take((size_t)(n_int * n_dof) * sizeof(float));
    float *B_pinv = gdft_take((size_t)(n_dof * n_int) * sizeof(float));
    float *step = gdft_take((size_t)n_dof * sizeof(float));

    gdft_geom_q(n_atoms, xyz, n_int, specs, tgt);
    for (int64_t i = 0; i < n_int; i++)
        tgt[i] += delta_int[i];

    float last_res = 1.0e30f;
    for (int iter = 0; iter < max_iter; iter++) {
        gdft_geom_q(n_atoms, xyz, n_int, specs, cur_q);
        gdft_geom_dq(n_int, specs, tgt, cur_q, res);
        const float rnorm = geom_norm_n(res, n_int);
        if (rnorm <= tol || (iter > 0 && rnorm > 2.0f * last_res))
            break;
        last_res = rnorm;
        gdft_geom_bmat(n_atoms, xyz, n_int, specs, B);
        gdft_geom_pinv(n_int, n_dof, B, rcond, B_pinv);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_int, 1.0f, B_pinv, n_int, res, 1, 0.0f, step, 1);
        for (int64_t k = 0; k < n_dof; k++)
            xyz[k] += step[k];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute tangent-space projector I - B^+ B (n_dof, n_dof) and constraint residual (n_int,). */
int gdft_geom_cproj(const gdft_blas *blas, int64_t n_atoms, const float *xyz, int64_t n_int,
    const int32_t *specs, const float *tgts, float rcond, float *projector,
    float *res) {
    GDFT_SPAN_FN("geom");
    const int64_t n_dof = 3 * n_atoms;
    memset(projector, 0, (size_t)(n_dof * n_dof) * sizeof(float));
    for (int64_t i = 0; i < n_dof; i++)
        projector[i * n_dof + i] = 1.0f;
    if (n_int == 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    float *B = gdft_take((size_t)(n_int * n_dof) * sizeof(float));
    float *B_pinv = gdft_take((size_t)(n_dof * n_int) * sizeof(float));
    float *cur_q = gdft_take((size_t)n_int * sizeof(float));

    gdft_geom_bmat(n_atoms, xyz, n_int, specs, B);
    gdft_geom_pinv(n_int, n_dof, B, rcond, B_pinv);
    gdft_geom_q(n_atoms, xyz, n_int, specs, cur_q);
    gdft_geom_dq(n_int, specs, tgts, cur_q, res);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_dof, n_int, -1.0f, B_pinv, n_int, B, n_dof, 1.0f, projector,
        n_dof);
    gdft_arena_free(mark);
    return 0;
}

/* Apply safeguarded BFGS update to inv_hess and return trust-radius-clamped projected step. */
int gdft_geom_pbfgs(const gdft_blas *blas, int64_t n_dof, float *inv_hess, const float *projector,
    const float *pos, const float *proj_grad, const float *prev_pos,
    const float *prev_grad, int has_prev, float max_step_norm, float *dir) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    if (has_prev) {
        float *s = gdft_take((size_t)n_dof * sizeof(float));
        float *y = gdft_take((size_t)n_dof * sizeof(float));
        for (int64_t i = 0; i < n_dof; i++) {
            s[i] = pos[i] - prev_pos[i];
            y[i] = proj_grad[i] - prev_grad[i];
        }
        const float curv = fdot(s, y, n_dof);
        if (curv > GEOM_VFLR) {
            const float rho = 1.0f / curv;
            float *fac = gdft_take_zeros((size_t)(n_dof * n_dof) * sizeof(float));
            float *tmp = gdft_take((size_t)(n_dof * n_dof) * sizeof(float));
            for (int64_t i = 0; i < n_dof; i++)
                fac[i * n_dof + i] = 1.0f;
            for (int64_t i = 0; i < n_dof; i++) {
                const float rsi = -rho * s[i];
                float *row = fac + i * n_dof;
                for (int64_t j = 0; j < n_dof; j++)
                    row[j] += rsi * y[j];
            }
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_dof, n_dof, 1.0f, fac, n_dof, inv_hess, n_dof,
                0.0f, tmp, n_dof);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n_dof, n_dof, n_dof, 1.0f, tmp, n_dof, fac, n_dof, 0.0f,
                inv_hess, n_dof);
            for (int64_t i = 0; i < n_dof; i++) {
                const float rsi = rho * s[i];
                float *row = inv_hess + i * n_dof;
                for (int64_t j = 0; j < n_dof; j++)
                    row[j] += rsi * s[j];
            }
        }
    }

    float *hg = gdft_take((size_t)n_dof * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_dof, 1.0f, inv_hess, n_dof, proj_grad, 1, 0.0f, hg, 1);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_dof, -1.0f, projector, n_dof, hg, 1, 0.0f, dir, 1);

    if (fdot(dir, proj_grad, n_dof) >= 0.0f) {
        for (int64_t i = 0; i < n_dof; i++)
            dir[i] = -proj_grad[i];
    }
    const float norm = geom_norm_n(dir, n_dof);
    if (norm > max_step_norm && norm > 0.0f) {
        const float scl = max_step_norm / norm;
        for (int64_t i = 0; i < n_dof; i++)
            dir[i] *= scl;
    }
    gdft_arena_free(mark);
    return 0;
}

static float geom_secular(int64_t cnt, const float *evals, const float *pgrad, float sh) {
    float tot = sh;
    for (int64_t k = 0; k < cnt; k++) {
        const float g = pgrad[k];
        tot += (g * g) / (evals[k] - sh);
    }
    return tot;
}

static float geom_min_shft(int64_t cnt, const float *evals, const float *pgrad) {
    const float g2 = fdot(pgrad, pgrad, cnt);
    const float e0 = evals[0] < 0.0f ? evals[0] : 0.0f;
    const float upper = e0 - GEOM_SHFT_OFF * (1.0f + fabsf(e0));
    if (g2 <= GEOM_TINY)
        return upper;
    float gap = 1.0f;
    while (geom_secular(cnt, evals, pgrad, upper - gap) > 0.0f && (upper - gap) > GEOM_MINSHIFT)
        gap *= 4.0f;
    float left = upper - gap, right = upper;
    for (int iter = 0; iter < GEOM_SEC_NITER; iter++) {
        const float mid = 0.5f * (left + right);
        if (geom_secular(cnt, evals, pgrad, mid) > 0.0f)
            right = mid;
        else
            left = mid;
        if (fabsf(right - left) <= GEOM_SEC_TOL * (1.0f + fabsf(mid)))
            break;
    }
    return 0.5f * (left + right);
}

/* Baker P-RFO step: maximize along lowest mode, minimize along remaining modes, clamp to trust_radius. */
int gdft_geom_prfo(const gdft_blas *blas, int64_t n, const float *grad, const float *hess, float trust_rad,
    float *step) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *H = gdft_take((size_t)(n * n) * sizeof(float));
    float *evals = gdft_take((size_t)n * sizeof(float));
    float *pgrad = gdft_take((size_t)n * sizeof(float));
    float *s_modes = gdft_take_zeros((size_t)n * sizeof(float));

    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            H[i * n + j] = 0.5f * (hess[i * n + j] + hess[j * n + i]);

    const int info = gdft_eigh_f32(blas, n, H, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    /* H rows are eigenvectors: pgrad = H @ gradient. */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0f, H, n, grad, 1, 0.0f, pgrad, 1);

    const float lowest = evals[0];
    const float lg = pgrad[0];
    const float upper_sh = 0.5f * (lowest + sqrtf(lowest * lowest + 4.0f * lg * lg));
    const float denom = lowest - upper_sh;
    s_modes[0] = fabsf(denom) > GEOM_TINY ? (-lg / denom) : 0.0f;

    if (n > 1) {
        const float lower_sh = geom_min_shft(n - 1, evals + 1, pgrad + 1);
        for (int64_t k = 1; k < n; k++)
            s_modes[k] = -pgrad[k] / (evals[k] - lower_sh);
    }
    /* step = H^T @ s_modes */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n, 1, n, 1.0f, H, n, s_modes, 1, 0.0f, step, 1);
    const float norm = geom_norm_n(step, n);
    if (trust_rad > 0.0f && norm > trust_rad) {
        const float scl = trust_rad / norm;
        for (int64_t k = 0; k < n; k++)
            step[k] *= scl;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Bofill symmetric Hessian update preserving negative curvature. */
void gdft_geom_bofill(int64_t n, const float *hess, const float *step, const float *grad_change,
    float *upd) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *res = gdft_take((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++)
        res[i] = grad_change[i] - fdot(hess + i * n, step, n);

    const float s2 = fdot(step, step, n);
    const float r2 = fdot(res, res, n);
    if (s2 <= GEOM_TINY || r2 <= GEOM_TINY) {
        memcpy(upd, hess, (size_t)(n * n) * sizeof(float));
        gdft_arena_free(mark);
        return;
    }
    const float dot = fdot(res, step, n);
    const float phi = (dot * dot) / (s2 * r2);
    const float inv_dot = fabsf(dot) > GEOM_TINY ? (1.0f / dot) : 0.0f;
    const float inv_s2 = 1.0f / s2;
    const float dot_over_s2 = dot * inv_s2;

    const float c_sr1 = phi * inv_dot, c_psb = (1.0f - phi) * inv_s2, c_ss = c_psb * dot_over_s2;
    const float *restrict rp = res, *restrict sp = step;
    for (int64_t i = 0; i < n; i++) {
        const float ri = rp[i], si = sp[i];
        float *restrict ui = upd + i * n;
        const float *restrict hi = hess + i * n;
        for (int64_t j = 0; j < n; j++)
            ui[j] = hi[j] + c_sr1 * ri * rp[j] + c_psb * (ri * sp[j] + si * rp[j]) - c_ss * si * sp[j];
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++) {
            const float avg = 0.5f * (upd[i * n + j] + upd[j * n + i]);
            upd[i * n + j] = avg;
            upd[j * n + i] = avg;
        }
    gdft_arena_free(mark);
}

static float geom_irc_res(int64_t n, const float *evals, const float *pgrad, const float *pdisp, float sh,
    float rad) {
    float norm_sq = 0.0f;
    for (int64_t k = 0; k < n; k++) {
        const float d = pdisp[k] - (pgrad[k] + sh * pdisp[k]) / (evals[k] - sh);
        norm_sq += d * d;
    }
    return sqrtf(norm_sq) - rad;
}

/* Gonzalez-Schlegel hypersphere-constrained Newton step (H - lambda I) dq = -g. */
int gdft_geom_irc(const gdft_blas *blas, int64_t n, const float *grad, const float *hess,
    const float *disp, float rad, float *step) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    if (n <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *H = gdft_take((size_t)(n * n) * sizeof(float));
    float *evals = gdft_take((size_t)n * sizeof(float));
    float *pgrad = gdft_take((size_t)n * sizeof(float));
    float *pdisp = gdft_take((size_t)n * sizeof(float));
    float *s_modes = gdft_take((size_t)n * sizeof(float));

    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            H[i * n + j] = 0.5f * (hess[i * n + j] + hess[j * n + i]);

    const int info = gdft_eigh_f32(blas, n, H, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0f, H, n, grad, 1, 0.0f, pgrad, 1);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0f, H, n, disp, 1, 0.0f, pdisp, 1);

    if (rad <= 0.0f) {
        memset(step, 0, (size_t)n * sizeof(float));
        gdft_arena_free(mark);
        return 0;
    }
    const float upper = evals[0] - GEOM_SHFT_OFF * (1.0f + fabsf(evals[0]));
    float gap = 1.0f;
    while (geom_irc_res(n, evals, pgrad, pdisp, upper - gap, rad) > 0.0f && (upper - gap) > GEOM_MINSHIFT)
        gap *= 4.0f;
    const float lower = upper - gap;

    float sh = upper;
    if (geom_irc_res(n, evals, pgrad, pdisp, upper, rad) > 0.0f) {
        float left = lower, right = upper;
        for (int iter = 0; iter < GEOM_SEC_NITER; iter++) {
            const float mid = 0.5f * (left + right);
            if (geom_irc_res(n, evals, pgrad, pdisp, mid, rad) > 0.0f)
                right = mid;
            else
                left = mid;
            if (fabsf(right - left) <= GEOM_SEC_TOL * (1.0f + fabsf(mid)))
                break;
        }
        sh = 0.5f * (left + right);
    }

    for (int64_t k = 0; k < n; k++) {
        const float den = evals[k] - sh;
        s_modes[k] = fabsf(den) > GEOM_TINY ? -(pgrad[k] + sh * pdisp[k]) / den : 0.0f;
    }
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n, 1, n, 1.0f, H, n, s_modes, 1, 0.0f, step, 1);
    gdft_arena_free(mark);
    return 0;
}

/* Compute orthonormal complement basis (n_dof, n_dof - n_rigid) of orthonormal rigid rows (n_rigid, n_dof). */
int gdft_geom_ibasis(const gdft_blas *blas, int64_t n_dof, int64_t n_rigid, const float *rigid, float *basis) {
    GDFT_SPAN_FN("geom");
    const int64_t n_int = n_dof - n_rigid;
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *P = gdft_take((size_t)(n_dof * n_dof) * sizeof(float));
    float *evals = gdft_take((size_t)n_dof * sizeof(float));
    /* P = rigid^T @ rigid; zero eigenvalues correspond to the orthogonal complement. */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n_dof, n_dof, n_rigid, 1.0f, rigid, n_dof, rigid, n_dof, 0.0f, P, n_dof);
    const int info = gdft_eigh_f32(blas, n_dof, P, evals);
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
int gdft_geom_phess(const gdft_blas *blas, int64_t n_dof, int64_t n_int, const float *basis,
    const float *hess, float *int_hess) {
    GDFT_SPAN_FN("geom");
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *HB = gdft_take((size_t)(n_dof * n_int) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, n_int, n_dof, 1.0f, hess, n_dof, basis, n_int, 0.0f, HB, n_int);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n_int, n_int, n_dof, 1.0f, basis, n_int, HB, n_int, 0.0f, int_hess,
        n_int);
    gdft_arena_free(mark);
    return 0;
}

/* Compute lowest mass-weighted internal eigenvalue and corresponding unit mode in mass-weighted coords. */
int gdft_geom_minm(const gdft_blas *blas, int64_t n_dof, int64_t n_int, const float *basis,
    const float *sqrt_masses, const float *hess, float *lowest_eval,
    float *lowest_mode) {
    GDFT_SPAN_FN("geom");
    if (n_int <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *H_mw = gdft_take((size_t)(n_dof * n_dof) * sizeof(float));
    float *H_int = gdft_take((size_t)(n_int * n_int) * sizeof(float));
    float *evals = gdft_take((size_t)n_int * sizeof(float));

    for (int64_t i = 0; i < n_dof; i++) {
        const float inv_si = 1.0f / sqrt_masses[i];
        for (int64_t j = 0; j < n_dof; j++)
            H_mw[i * n_dof + j] = hess[i * n_dof + j] * inv_si / sqrt_masses[j];
    }
    gdft_geom_phess(blas, n_dof, n_int, basis, H_mw, H_int);
    for (int64_t i = 0; i < n_int; i++)
        for (int64_t j = 0; j < i; j++) {
            const float avg = 0.5f * (H_int[i * n_int + j] + H_int[j * n_int + i]);
            H_int[i * n_int + j] = avg;
            H_int[j * n_int + i] = avg;
        }
    const int info = gdft_eigh_f32(blas, n_int, H_int, evals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    *lowest_eval = evals[0];
    if (lowest_mode) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_dof, 1, n_int, 1.0f, basis, n_int, H_int, 1, 0.0f, lowest_mode, 1);
        const float norm = geom_norm_n(lowest_mode, n_dof);
        if (norm > 0.0f) {
            const float inv = 1.0f / norm;
            for (int64_t i = 0; i < n_dof; i++)
                lowest_mode[i] *= inv;
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute CI-NEB forces on all n_images - 2 interior images; returns max |force| in *max_force. */
void gdft_geom_nebf(int64_t n_images, int64_t n_dof, const float *xyz, const float *e,
    const float *grads, float k_spr, int64_t climb_idx, float *frc,
    float *max_frc) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    float *tang = gdft_take((size_t)n_dof * sizeof(float));
    float *forward = gdft_take((size_t)n_dof * sizeof(float));
    float *backward = gdft_take((size_t)n_dof * sizeof(float));
    float max_abs = 0.0f;

    for (int64_t idx = 1; idx < n_images - 1; idx++) {
        const float *prev = xyz + (idx - 1) * n_dof;
        const float *cur = xyz + idx * n_dof;
        const float *next = xyz + (idx + 1) * n_dof;
        const float e_prev = e[idx - 1];
        const float e_cur = e[idx];
        const float e_next = e[idx + 1];

        for (int64_t k = 0; k < n_dof; k++) {
            forward[k] = next[k] - cur[k];
            backward[k] = cur[k] - prev[k];
        }
        if (e_next > e_cur && e_cur > e_prev) {
            memcpy(tang, forward, (size_t)n_dof * sizeof(float));
        } else if (e_prev > e_cur && e_cur > e_next) {
            memcpy(tang, backward, (size_t)n_dof * sizeof(float));
        } else {
            const float d1 = fabsf(e_next - e_cur);
            const float d2 = fabsf(e_prev - e_cur);
            const float d_max = d1 > d2 ? d1 : d2;
            const float d_min = d1 < d2 ? d1 : d2;
            if (e_next > e_prev) {
                for (int64_t k = 0; k < n_dof; k++)
                    tang[k] = forward[k] * d_max + backward[k] * d_min;
            } else {
                for (int64_t k = 0; k < n_dof; k++)
                    tang[k] = forward[k] * d_min + backward[k] * d_max;
            }
        }
        const float t_norm = geom_norm_n(tang, n_dof);
        if (t_norm > GEOM_VFLR) {
            const float inv = 1.0f / t_norm;
            for (int64_t k = 0; k < n_dof; k++)
                tang[k] *= inv;
        } else {
            memset(tang, 0, (size_t)n_dof * sizeof(float));
        }

        const float *grad = grads + idx * n_dof;
        const float par = -fdot(grad, tang, n_dof);
        float *out = frc + (idx - 1) * n_dof;
        if (idx == climb_idx) {
            for (int64_t k = 0; k < n_dof; k++)
                out[k] = -grad[k] - 2.0f * par * tang[k];
        } else {
            const float f_len = geom_norm_n(forward, n_dof);
            const float b_len = geom_norm_n(backward, n_dof);
            const float spring = k_spr * (f_len - b_len);
            for (int64_t k = 0; k < n_dof; k++)
                out[k] = -grad[k] + (spring - par) * tang[k];
        }
        for (int64_t k = 0; k < n_dof; k++) {
            const float a = fabsf(out[k]);
            if (a > max_abs)
                max_abs = a;
        }
    }
    *max_frc = max_abs;
    gdft_arena_free(mark);
}

/* Redistribute interior images uniformly by cumulative Cartesian arc length in-place. */
void gdft_geom_reparam(int64_t n_images, int64_t n_dof, float *xyz) {
    GDFT_SPAN_FN("geom");
    if (n_images < 3)
        return;
    const gdft_mark mark = gdft_arena_mark();
    float *lens = gdft_take((size_t)n_images * sizeof(float));
    float *upd = gdft_take((size_t)(n_images * n_dof) * sizeof(float));

    lens[0] = 0.0f;
    for (int64_t i = 1; i < n_images; i++) {
        const float *a = xyz + (i - 1) * n_dof;
        const float *b = xyz + i * n_dof;
        float sq = 0.0f;
        for (int64_t k = 0; k < n_dof; k++) {
            const float d = b[k] - a[k];
            sq += d * d;
        }
        lens[i] = lens[i - 1] + sqrtf(sq);
    }
    const float tot = lens[n_images - 1];
    if (tot <= GEOM_VFLR) {
        gdft_arena_free(mark);
        return;
    }

    memcpy(upd, xyz, (size_t)n_dof * sizeof(float));
    memcpy(upd + (n_images - 1) * n_dof, xyz + (n_images - 1) * n_dof, (size_t)n_dof * sizeof(float));
    for (int64_t i = 1; i < n_images - 1; i++) {
        const float tgt = tot * ((float)i / (float)(n_images - 1));
        int64_t seg = 0;
        while (seg < n_images - 2 && lens[seg + 1] < tgt)
            seg++;
        const float span = lens[seg + 1] - lens[seg];
        const float frac = span > GEOM_VFLR ? ((tgt - lens[seg]) / span) : 0.0f;
        const float *s0 = xyz + seg * n_dof;
        const float *s1 = xyz + (seg + 1) * n_dof;
        float *dst = upd + i * n_dof;
        for (int64_t k = 0; k < n_dof; k++)
            dst[k] = (1.0f - frac) * s0[k] + frac * s1[k];
    }
    memcpy(xyz, upd, (size_t)(n_images * n_dof) * sizeof(float));
    gdft_arena_free(mark);
}

/* Apply clamped force displacements to interior band images coords[1 .. n_images - 2]. */
void gdft_geom_nebs(int64_t n_images, int64_t n_dof, float *xyz, const float *frc, float step_size,
    float max_disp) {
    GDFT_SPAN_FN("geom");
    for (int64_t idx = 1; idx < n_images - 1; idx++) {
        const float *f = frc + (idx - 1) * n_dof;
        float *c = xyz + idx * n_dof;
        const float f_norm = geom_norm_n(f, n_dof);
        const float disp_norm = step_size * f_norm;
        const float scl = (disp_norm > max_disp && disp_norm > 0.0f) ? (max_disp / f_norm) : step_size;
        for (int64_t k = 0; k < n_dof; k++)
            c[k] += scl * f[k];
    }
}

/* Relax a newly grown GSM node perpendicular to the chord direction. */
void gdft_geom_perp(int64_t n_dof, const float *new_node, const float *dir,
    const float *grad, float step_size, float max_disp, float *out_node) {
    GDFT_SPAN_FN("geom");
    const gdft_mark mark = gdft_arena_mark();
    float *tang = gdft_take((size_t)n_dof * sizeof(float));
    float *perp = gdft_take((size_t)n_dof * sizeof(float));

    const float d_norm = geom_norm_n(dir, n_dof);
    if (d_norm > GEOM_VFLR) {
        const float inv = 1.0f / d_norm;
        for (int64_t k = 0; k < n_dof; k++)
            tang[k] = dir[k] * inv;
    } else {
        memset(tang, 0, (size_t)n_dof * sizeof(float));
    }
    const float g_par = fdot(grad, tang, n_dof);
    for (int64_t k = 0; k < n_dof; k++)
        perp[k] = -grad[k] + g_par * tang[k];

    const float p_norm = geom_norm_n(perp, n_dof);
    const float disp_norm = step_size * p_norm;
    const float scl = (disp_norm > max_disp && disp_norm > 0.0f) ? (max_disp / p_norm) : step_size;
    for (int64_t k = 0; k < n_dof; k++)
        out_node[k] = new_node[k] + scl * perp[k];
    gdft_arena_free(mark);
}
