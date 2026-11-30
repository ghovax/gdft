#include "../../include/gdft/gdft_trc.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>

/* Spin-free one-electron X2C core Hamiltonian from the S, T, V, and pVp matrices.

 * The modified Dirac problem is solved in the kinetically balanced basis, the small-component coupling
 * X = C_S C_L^-1 (a pseudo-inverse of the lower-left orbital block, by one-sided Jacobi SVD) is folded onto the
 * electronic states, and the resulting two-component Hamiltonian is renormalized by the square root of its metric.
 * Every transform is a BLAS product and every eigenvalue problem goes through gdft_eigh (dsyevd). */

/* c (m, n) = alpha op(a) op(b) + beta c, row-major (op is the transpose when the flag is set). */
static void gemm(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, const double *a,
    int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a, lda, b, ldb,
        beta, c, ldc);
}

/* out (n, n) = M^exponent for the symmetric part of a, dropping eigenvectors with eigenvalue <= threshold. */
static void sym_power(const gdft_blas *blas, int64_t n, const double *a, double expn, double tol,
    double *out) {
    const gdft_mark mark = gdft_arena_mark();
    double *vecs = gdft_take((size_t)(n * n) * sizeof(double)), *vals = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            vecs[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
    memset(out, 0, (size_t)(n * n) * sizeof(double));
    if (gdft_eigh(blas, n, vecs, vals)) {
        gdft_arena_free(mark);
        return;
    }
    double *scaled = gdft_take((size_t)(n * n) * sizeof(double));
    double *kept = gdft_take((size_t)(n * n) * sizeof(double));
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!(vals[i] > tol))
            continue;
        const double scl = pow(vals[i], expn);
        for (int64_t k = 0; k < n; k++) {
            scaled[cnt * n + k] = scl * vecs[i * n + k];
            kept[cnt * n + k] = vecs[i * n + k];
        }
        cnt++;
    }
    if (cnt)
        gemm(blas, 1, 0, n, n, cnt, scaled, n, kept, n, 0.0, out, n);
    gdft_arena_free(mark);
}

/* Rotate rows p and q of two row-major matrices by one Jacobi rotation. */
static void rot_rows(double *h0, double *h1, double *left, double *right, int64_t n, double cosine,
    double sine) {
    for (int64_t k = 0; k < n; k++) {
        const double a = h0[k], b = h1[k];
        h0[k] = cosine * a - sine * b;
        h1[k] = sine * a + cosine * b;
        const double c = left[k], d = right[k];
        left[k] = cosine * c - sine * d;
        right[k] = sine * c + cosine * d;
    }
}

/* One-sided Jacobi SVD of a (n, n): at receives a^T with row l scaled to U^T row l, vt receives V^T, s the values. */
static void jacobi_svd(const double *a, int64_t n, double *at, double *vt, double *s) {
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            at[i * n + j] = a[j * n + i];
            vt[i * n + j] = i == j ? 1.0 : 0.0;
        }
    for (int sweep = 0; sweep < 60; sweep++) {
        double max = 0.0;
        for (int64_t p = 0; p < n; p++)
            for (int64_t q = p + 1; q < n; q++) {
                double *x = at + p * n, *y = at + q * n;
                const double alpha = dot(x, x, n), beta = dot(y, y, n), gamma = dot(x, y, n);
                const double measure = sqrt(alpha * beta);
                if (!(measure > 0.0))
                    continue;
                const double off = fabs(gamma) / measure;
                if (off > max)
                    max = off;
                if (off <= 1.0e-16)
                    continue;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double tang = (zeta >= 0.0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                const double cosine = 1.0 / sqrt(1.0 + tang * tang), sine = cosine * tang;
                rot_rows(x, y, vt + p * n, vt + q * n, n, cosine, sine);
            }
        if (max <= 1.0e-16)
            break;
    }
    for (int64_t l = 0; l < n; l++)
        s[l] = sqrt(dot(at + l * n, at + l * n, n));
}

/* output (n, n): the scalar-relativistic one-electron core Hamiltonian. */
void gdft_x2c_ham(const gdft_blas *blas, const double *ovlp, const double *kin, const double *nuc,
    const double *rel_vpot, int64_t n, double light_speed, double tol,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    (void)nthreads;
    const int prev_thr = (blas->get_threads && nthreads > 1 && n >= 256) ? blas->get_threads() : 0;
    if (prev_thr > 0)
        blas->set_threads((int)nthreads);
    const int64_t m = 2 * n;
    const double fac = 1.0 / (2.0 * light_speed * light_speed);
    const double kin_scl = sqrt(2.0) * light_speed;
    const gdft_mark mark = gdft_arena_mark();
    double *ovlp_inv_root = gdft_take((size_t)(n * n) * sizeof(double));
    double *kin_inv_root = gdft_take((size_t)(n * n) * sizeof(double));
    sym_power(blas, n, ovlp, -0.5, tol, ovlp_inv_root);
    sym_power(blas, n, kin, -0.5, tol, kin_inv_root);
    for (int64_t i = 0; i < n * n; i++)
        kin_inv_root[i] *= kin_scl;
    double *metric_isq = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            metric_isq[i * m + j] = ovlp_inv_root[i * n + j];
            metric_isq[(n + i) * m + n + j] = kin_inv_root[i * n + j];
        }
    double *dirac = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            dirac[i * m + j] = nuc[i * n + j];
            dirac[i * m + n + j] = kin[i * n + j];
            dirac[(n + i) * m + j] = kin[i * n + j];
            dirac[(n + i) * m + n + j] = 0.5 * fac * rel_vpot[i * n + j] - kin[i * n + j];
        }
    double *work = gdft_take((size_t)(m * m) * sizeof(double));
    double *xform = gdft_take((size_t)(m * m) * sizeof(double));
    gemm(blas, 1, 0, m, m, m, metric_isq, m, dirac, m, 0.0, work, m);
    gemm(blas, 0, 0, m, m, m, work, m, metric_isq, m, 0.0, xform, m);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            work[i * m + j] = 0.5 * (xform[i * m + j] + xform[j * m + i]);
    double *vals = gdft_take((size_t)m * sizeof(double));
    double *orbs = gdft_take((size_t)(m * m) * sizeof(double));
    gdft_eigh(blas, m, work, vals); /* work now holds the eigenvectors as rows */
    gemm(blas, 0, 1, m, m, m, metric_isq, m, work, m, 0.0, orbs, m);
    /* Large and small blocks of the orbital matrix: C_L = orbitals[:n, n:], C_S = orbitals[n:, n:]. */
    double *large = gdft_take((size_t)(n * n) * sizeof(double));
    double *small = gdft_take((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            large[i * n + j] = orbs[i * m + n + j];
            small[i * n + j] = orbs[(n + i) * m + n + j];
        }
    /* Truncated SVD pseudo-inverse via C_L^T C_L = V S^2 V^T: C_S C_L^+ = (C_S V) S^{-2} (C_L V)^T */
    double *trans = gdft_take((size_t)(n * n) * sizeof(double));
    double *rots = gdft_take((size_t)(n * n) * sizeof(double));
    double *vals_s2 = gdft_take((size_t)n * sizeof(double));
    double *proj = gdft_take((size_t)(n * n) * sizeof(double));
    double *coupling = gdft_take((size_t)(n * n) * sizeof(double));
    gemm(blas, 1, 0, n, n, n, large, n, large, n, 0.0, rots, n);
    if (!gdft_eigh(blas, n, rots, vals_s2)) {
        /* rots has eigenvectors as rows (V^T); compute C_L * V and C_S * V */
        gemm(blas, 0, 1, n, n, n, large, n, rots, n, 0.0, trans, n);
        gemm(blas, 0, 1, n, n, n, small, n, rots, n, 0.0, proj, n);
        const double max_s2 = vals_s2[n - 1] > 0.0 ? vals_s2[n - 1] : 0.0;
        const double cut_s2 = 1.0e-14 * max_s2;
        for (int64_t l = 0; l < n; l++) {
            const double inv = vals_s2[l] > cut_s2 ? 1.0 / vals_s2[l] : 0.0;
            for (int64_t i = 0; i < n; i++)
                proj[i * n + l] *= inv;
        }
        gemm(blas, 0, 1, n, n, n, proj, n, trans, n, 0.0, coupling, n);
    } else {
        double *singular = gdft_take((size_t)n * sizeof(double));
        jacobi_svd(large, n, trans, rots, singular);
        double max = 0.0;
        for (int64_t l = 0; l < n; l++)
            if (singular[l] > max)
                max = singular[l];
        const double cut = 1.0e-15 * max;
        gemm(blas, 0, 1, n, n, n, small, n, rots, n, 0.0, proj, n);
        for (int64_t l = 0; l < n; l++) {
            const double scl = singular[l] > cut ? 1.0 / singular[l] : 0.0;
            for (int64_t i = 0; i < n; i++)
                proj[i * n + l] *= scl;
            for (int64_t j = 0; j < n; j++)
                trans[l * n + j] *= scl;
        }
        gemm(blas, 0, 0, n, n, n, proj, n, trans, n, 0.0, coupling, n);
    }
    /* Folded metric and its inverse square root, renormalized by the overlap square root. */
    double *folded_metric = gdft_take((size_t)(n * n) * sizeof(double));
    double *inner = gdft_take((size_t)(n * n) * sizeof(double));
    gemm(blas, 0, 0, n, n, n, kin, n, coupling, n, 0.0, inner, n);
    gemm(blas, 1, 0, n, n, n, coupling, n, inner, n, 0.0, folded_metric, n);
    for (int64_t i = 0; i < n * n; i++)
        folded_metric[i] = ovlp[i] + fac * folded_metric[i];
    double *ovlp_root = gdft_take((size_t)(n * n) * sizeof(double));
    double *folded_inv = gdft_take((size_t)(n * n) * sizeof(double));
    sym_power(blas, n, ovlp, 0.5, tol, ovlp_root);
    sym_power(blas, n, folded_metric, -1.0, tol, folded_inv);
    gemm(blas, 0, 0, n, n, n, ovlp_root, n, folded_inv, n, 0.0, inner, n);
    gemm(blas, 0, 0, n, n, n, inner, n, ovlp_root, n, 0.0, folded_metric, n);
    sym_power(blas, n, folded_metric, 0.5, tol, inner);
    double *metric_fac = gdft_take((size_t)(n * n) * sizeof(double));
    gemm(blas, 0, 0, n, n, n, ovlp_inv_root, n, inner, n, 0.0, work, n);
    gemm(blas, 0, 0, n, n, n, work, n, ovlp_root, n, 0.0, metric_fac, n);
    /* Folded Hamiltonian: V + T C + C^T T + C^T (factor/2 pVp - T) C. */
    double *prod = gdft_take((size_t)(n * n) * sizeof(double));
    double *folded = gdft_take((size_t)(n * n) * sizeof(double));
    gemm(blas, 0, 0, n, n, n, kin, n, coupling, n, 0.0, prod, n);
    for (int64_t i = 0; i < n * n; i++)
        inner[i] = 0.5 * fac * rel_vpot[i] - kin[i];
    gemm(blas, 1, 0, n, n, n, coupling, n, inner, n, 0.0, work, n);
    gemm(blas, 0, 0, n, n, n, work, n, coupling, n, 0.0, trans, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            folded[i * n + j] = nuc[i * n + j] + prod[i * n + j] + prod[j * n + i] + trans[i * n + j];
    gemm(blas, 1, 0, n, n, n, metric_fac, n, folded, n, 0.0, work, n);
    gemm(blas, 0, 0, n, n, n, work, n, metric_fac, n, 0.0, folded, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            out[i * n + j] = 0.5 * (folded[i * n + j] + folded[j * n + i]);
    if (prev_thr > 0)
        blas->set_threads(prev_thr);
    gdft_arena_free(mark);
}

/* Spin-free second-order Douglas-Kroll-Hess (DKH2) one-electron core Hamiltonian. */
void gdft_dkh2_ham(const void *blas_ptr, const double *ovlp, const double *kin, const double *nuc,
    const double *rel_vpot, int64_t n, double light_speed, double tol, double *out, int64_t nthreads) {
    (void)nthreads;
    if (n <= 0)
        return;
    const gdft_blas *blas = blas_ptr;
    const size_t nn = (size_t)(n * n);
    double *smh = malloc(nn * sizeof(double)), *sph = malloc(nn * sizeof(double));
    double *t_o = malloc(nn * sizeof(double)), *v_o = malloc(nn * sizeof(double));
    double *w_o = malloc(nn * sizeof(double)), *h_o = malloc(nn * sizeof(double));
    double *tmp = malloc(nn * sizeof(double)), *cp = malloc(nn * sizeof(double));
    double *va = malloc(nn * sizeof(double)), *wr = malloc(nn * sizeof(double));
    double *vt = malloc(nn * sizeof(double)), *wt = malloc(nn * sizeof(double));
    double *qva = malloc(nn * sizeof(double)), *qwr = malloc(nn * sizeof(double));
    double *eig = malloc((size_t)n * sizeof(double)), *ep = malloc((size_t)n * sizeof(double));
    double *ap = malloc((size_t)n * sizeof(double)), *rp = malloc((size_t)n * sizeof(double));
    double *q = malloc((size_t)n * sizeof(double)), *qi = malloc((size_t)n * sizeof(double));
    if (!smh || !sph || !t_o || !v_o || !w_o || !h_o || !tmp || !cp || !va || !wr || !vt || !wt || !qva || !qwr || !eig || !ep || !ap || !rp || !q || !qi) {
        free(smh), free(sph), free(t_o), free(v_o), free(w_o), free(h_o), free(tmp), free(cp), free(va), free(wr),
            free(vt), free(wt), free(qva), free(qwr), free(eig), free(ep), free(ap), free(rp), free(q), free(qi);
        return;
    }
    sym_power(blas, n, ovlp, -0.5, tol, smh);
    sym_power(blas, n, ovlp, 0.5, tol, sph);
    gemm(blas, 0, 0, n, n, n, kin, n, smh, n, 0.0, tmp, n);
    gemm(blas, 1, 0, n, n, n, smh, n, tmp, n, 0.0, t_o, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double v = 0.5 * (t_o[i * n + j] + t_o[j * n + i]);
            t_o[i * n + j] = t_o[j * n + i] = v;
        }
    gdft_eigh(blas, n, t_o, eig); /* rows of t_o are momentum eigenvectors */
    gemm(blas, 0, 1, n, n, n, smh, n, t_o, n, 0.0, cp, n);
    gemm(blas, 0, 0, n, n, n, nuc, n, cp, n, 0.0, tmp, n);
    gemm(blas, 1, 0, n, n, n, cp, n, tmp, n, 0.0, v_o, n);
    gemm(blas, 0, 0, n, n, n, rel_vpot, n, cp, n, 0.0, tmp, n);
    gemm(blas, 1, 0, n, n, n, cp, n, tmp, n, 0.0, w_o, n);

    const double c2 = light_speed * light_speed, c4 = c2 * c2;
    for (int64_t i = 0; i < n; i++) {
        const double p2 = eig[i] > 0.0 ? 2.0 * eig[i] : 0.0;
        ep[i] = sqrt(c4 + p2 * c2);
        ap[i] = sqrt((ep[i] + c2) / (2.0 * ep[i]));
        rp[i] = light_speed / (ep[i] + c2);
        q[i] = (p2 * rp[i] * rp[i]) / (ap[i] * ap[i]);
        qi[i] = q[i] > 1e-18 ? 1.0 / q[i] : 0.0;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double vaij = ap[i] * v_o[i * n + j] * ap[j];
            const double wrij = rp[i] * w_o[i * n + j] * rp[j];
            const double inv_de = 1.0 / (ep[i] + ep[j]);
            va[i * n + j] = vaij;
            wr[i * n + j] = wrij;
            vt[i * n + j] = vaij * inv_de;
            wt[i * n + j] = wrij * inv_de;
            qva[i * n + j] = q[i] * vaij;
            qwr[i * n + j] = qi[i] * wrij;
            h_o[i * n + j] = (i == j ? ep[i] - c2 : 0.0) + vaij + wrij;
        }
    }
    const double *restrict tp = tmp;
    double *restrict hp = h_o;
    gemm(blas, 0, 0, n, n, n, vt, n, qva, n, 0.0, tmp, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            hp[i * n + j] -= 0.5 * (tp[i * n + j] + tp[j * n + i]);
    gemm(blas, 0, 0, n, n, n, wt, n, qwr, n, 0.0, tmp, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            hp[i * n + j] -= 0.5 * (tp[i * n + j] + tp[j * n + i]);
    gemm(blas, 0, 0, n, n, n, vt, n, wr, n, 0.0, tmp, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            hp[i * n + j] += 0.5 * (tp[i * n + j] + tp[j * n + i]);
    gemm(blas, 0, 0, n, n, n, wt, n, va, n, 0.0, tmp, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            hp[i * n + j] += 0.5 * (tp[i * n + j] + tp[j * n + i]);

    gemm(blas, 0, 0, n, n, n, t_o, n, sph, n, 0.0, tmp, n); /* U * S^{1/2} */
    gemm(blas, 0, 0, n, n, n, h_o, n, tmp, n, 0.0, w_o, n);
    gemm(blas, 1, 0, n, n, n, tmp, n, w_o, n, 0.0, out, n);
    free(smh), free(sph), free(t_o), free(v_o), free(w_o), free(h_o), free(tmp), free(cp), free(va), free(wr),
        free(vt), free(wt), free(qva), free(qwr), free(eig), free(ep), free(ap), free(rp), free(q), free(qi);
}
