/* Orbital rotations, Davidson and conjugate-gradient steps of stability and second-order SCF. */
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static void trans_f32(int64_t rows, int64_t cols, const double *src, double *dst) {
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            dst[j * rows + i] = src[i * cols + j];
        }
    }
}

/* Compute exp(K) for an (n, n) real skew-symmetric matrix K using scaling and squaring with [6/6] Pade. */
int gdft_skew_exp(const gdft_blas *blas, int64_t n, const double *k_mat, double *out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("n", n);
    if (n <= 0)
        return 0;
    if (n == 1) {
        out[0] = 1.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(n * n);
    double *b = gdft_take(nn * sizeof(double));
    double *b2 = gdft_take(nn * sizeof(double));
    double *b4 = gdft_take(nn * sizeof(double));
    double *b6 = gdft_take(nn * sizeof(double));
    double *u = gdft_take(nn * sizeof(double));
    double *v = gdft_take(nn * sizeof(double));
    double *q_t = gdft_take(nn * sizeof(double));
    double *p_t = gdft_take(nn * sizeof(double));
    double *tmp = gdft_take(nn * sizeof(double));
    int64_t *ipiv = gdft_take((size_t)n * sizeof(int64_t));

    /* 1-norm of k_mat */
    double norm1 = 0.0;
    for (int64_t j = 0; j < n; j++) {
        double col_sum = 0.0;
        for (int64_t i = 0; i < n; i++)
            col_sum += fabs((double)k_mat[i * n + j]);
        if (col_sum > norm1)
            norm1 = col_sum;
    }

    int squarings = 0;
    if (norm1 > 0.25) {
        squarings = (int)ceil(log2(norm1 / 0.25));
        if (squarings < 0)
            squarings = 0;
    }
    const double scl = ldexp(1.0, -squarings);
    for (size_t idx = 0; idx < nn; idx++)
        b[idx] = k_mat[idx] * scl;

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, b, n, b, n, 0.0, b2, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, b2, n, b2, n, 0.0, b4, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, b4, n, b2, n, 0.0, b6, n);

    const double c0 = 1.0;
    const double c1 = 0.5;
    const double c2 = 5.0 / 44.0;
    const double c3 = 1.0 / 66.0;
    const double c4 = 1.0 / 792.0;
    const double c5 = 1.0 / 15840.0;
    const double c6 = 1.0 / 665280.0;

    for (size_t idx = 0; idx < nn; idx++) {
        tmp[idx] = c5 * b4[idx] + c3 * b2[idx];
        v[idx] = c6 * b6[idx] + c4 * b4[idx] + c2 * b2[idx];
    }
    for (int64_t i = 0; i < n; i++) {
        tmp[i * n + i] += c1;
        v[i * n + i] += c0;
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, b, n, tmp, n, 0.0, u, n);

    /* Solve (V - U) * R = (V + U). Transpose into column-major for Fortran sgetrf/sgetrs. */
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double vij = v[i * n + j];
            const double uij = u[i * n + j];
            q_t[j * n + i] = vij - uij;
            p_t[j * n + i] = vij + uij;
        }
    }

    int64_t info = 0;
    blas->dgetrf(&n, &n, q_t, &n, ipiv, &info);
    if (info != 0) {
        gdft_arena_free(mark);
        return (int)info;
    }
    blas->dgetrs("N", &n, &n, q_t, &n, ipiv, p_t, &n, &info, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return (int)info;
    }
    trans_f32(n, n, p_t, out);

    for (int s = 0; s < squarings; s++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, out, n, out, n, 0.0, tmp, n);
        memcpy(out, tmp, nn * sizeof(double));
    }

    gdft_arena_free(mark);
    return 0;
}

/* One Davidson Ritz-projection and preconditioned orthogonalized-correction step for stability analysis. */
int gdft_dav_step(const gdft_blas *blas, int64_t k, int64_t dim, const double *basis, const double *prods,
    const double *diag, double precond_flr, double tol, double *out_curv,
    double *out_lowest, double *out_cand, double *out_corr_norm, int *out_conv) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("dim", dim);
    *out_conv = 0;
    *out_corr_norm = 0.0;
    if (k <= 0 || dim <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    double *proj = gdft_take((size_t)(k * k) * sizeof(double));
    double *proj_d = gdft_take((size_t)(k * k) * sizeof(double));
    double *evals_d = gdft_take((size_t)k * sizeof(double));
    double *coeff = gdft_take((size_t)k * sizeof(double));
    double *res = gdft_take((size_t)dim * sizeof(double));
    double *ovlp = gdft_take((size_t)k * sizeof(double));

    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, k, k, dim, 1.0, basis, dim, prods, dim, 0.0, proj, k);
    for (int64_t i = 0; i < k; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)proj[i * k + j] + (double)proj[j * k + i]);
            proj_d[i * k + j] = val;
            proj_d[j * k + i] = val;
        }
    }
    if (gdft_eigh(blas, k, proj_d, evals_d)) {
        gdft_arena_free(mark);
        return 1;
    }

    const double curv = evals_d[0];
    *out_curv = (double)curv;
    for (int64_t i = 0; i < k; i++)
        coeff[i] = (double)proj_d[i]; /* row 0 of proj_d */

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, 1.0, coeff, k, basis, dim, 0.0, out_lowest, dim);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, 1.0, coeff, k, prods, dim, 0.0, res, dim);
    const double curv_f = (double)curv;
    double res_sq = 0.0;
    for (int64_t j = 0; j < dim; j++) {
        const double r = res[j] - curv_f * out_lowest[j];
        res[j] = r;
        res_sq += (double)r * (double)r;
    }
    if (sqrt(res_sq) <= (double)tol) {
        *out_conv = 1;
        gdft_arena_free(mark);
        return 0;
    }

    for (int64_t j = 0; j < dim; j++) {
        const double sh = diag[j] - curv_f;
        const double denom = fabs(sh) > precond_flr ? sh : copysign(precond_flr, sh);
        out_cand[j] = -res[j] / denom;
    }

    /* Two rounds of orthogonalization against basis rows */
    for (int round = 0; round < 2; round++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 1, k, dim, 1.0, out_cand, dim, basis, dim, 0.0, ovlp, k);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, -1.0, ovlp, k, basis, dim, 1.0, out_cand, dim);
    }

    double corr_sq = 0.0;
    for (int64_t j = 0; j < dim; j++)
        corr_sq += (double)out_cand[j] * (double)out_cand[j];
    const double norm = (double)sqrt(corr_sq);
    *out_corr_norm = norm;
    if (norm > tol) {
        const double inv = 1.0 / norm;
        for (int64_t j = 0; j < dim; j++)
            out_cand[j] *= inv;
    }

    gdft_arena_free(mark);
    return 0;
}

/* Single-vector preconditioned CG update: returns 1 if curvature <= 0, 2 if converged, 0 otherwise. */
int gdft_cg_step(int64_t dim, const double *dir_in, const double *prod, const double *diag,
    double rho, double tgt_norm, double *sol, double *res, double *dir_out,
    double *out_rho_next) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("dim", dim);
    double curv = 0.0;
    for (int64_t i = 0; i < dim; i++)
        curv += (double)dir_in[i] * (double)prod[i];
    if (curv <= 0.0)
        return 1;

    const double step = (double)((double)rho / curv);
    double res_sq = 0.0;
    double rho_next = 0.0;
    for (int64_t i = 0; i < dim; i++) {
        sol[i] += step * dir_in[i];
        const double r = res[i] - step * prod[i];
        res[i] = r;
        res_sq += (double)r * (double)r;
        const double p = r / diag[i];
        rho_next += (double)r * (double)p;
    }
    *out_rho_next = (double)rho_next;
    if (sqrt(res_sq) <= (double)tgt_norm)
        return 2;

    const double beta = (double)(rho_next / (double)rho);
    for (int64_t i = 0; i < dim; i++) {
        const double p = res[i] / diag[i];
        dir_out[i] = p + beta * dir_in[i];
    }
    return 0;
}

/* Diagonalize (m, m) symmetric projection block^T @ fock @ block and return rotated (n, m) orbitals. */
int gdft_sub_diag(const gdft_blas *blas, int64_t n, int64_t m, const double *blk, const double *fock,
    double *out_blk, double *out_evals) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("n", n);
    if (n <= 0 || m <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *half = gdft_take((size_t)(n * m) * sizeof(double));
    double *f_sub = gdft_take((size_t)(m * m) * sizeof(double));
    double *f_sub_d = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals_d = gdft_take((size_t)m * sizeof(double));
    double *vecs = gdft_take((size_t)(m * m) * sizeof(double));

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, fock, n, blk, m, 0.0, half, m);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, blk, m, half, m, 0.0, f_sub, m);
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)f_sub[i * m + j] + (double)f_sub[j * m + i]);
            f_sub_d[i * m + j] = val;
            f_sub_d[j * m + i] = val;
        }
    }
    if (gdft_eigh(blas, m, f_sub_d, evals_d)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t i = 0; i < m; i++)
        out_evals[i] = (double)evals_d[i];
    /* gdft_eigh stores eigenvectors as rows in f_sub_d; transpose to columns in vecs */
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < m; j++) {
            vecs[j * m + i] = (double)f_sub_d[i * m + j];
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0, blk, m, vecs, m, 0.0, out_blk, m);
    gdft_arena_free(mark);
    return 0;
}
