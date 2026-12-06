/* Grassmannian Orbital Minimization Method (OMM) with exact quartic line search and BCSR support. */
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double omm_eval_poly(double a0, double a1, double a2, double a3, double a4, double x) {
    return a0 + x * (a1 + x * (a2 + x * (a3 + x * a4)));
}

/* Exact 1D minimizer of E(x) = a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4 along descent direction (a1 < 0). */
static double omm_quartic_min(double a0, double a1, double a2, double a3, double a4) {
    if (a4 <= 1e-30) {
        if (a2 > 1e-30)
            return -0.5 * a1 / a2;
        return 0.1;
    }
    /* Derivative: 4*a4*x^3 + 3*a3*x^2 + 2*a2*x + a1 = 0 -> x^3 + p*x^2 + q*x + r = 0 */
    const double p = (3.0 * a3) / (4.0 * a4);
    const double q = (2.0 * a2) / (4.0 * a4);
    const double r = a1 / (4.0 * a4);
    const double a = q - p * p / 3.0;
    const double b = (2.0 * p * p * p) / 27.0 - (p * q) / 3.0 + r;
    const double disc = 0.25 * b * b + (a * a * a) / 27.0;
    double cands[3];
    int nc = 0;
    if (disc >= 0.0) {
        const double sd = sqrt(disc);
        const double u = cbrt(-0.5 * b + sd);
        const double v = cbrt(-0.5 * b - sd);
        cands[nc++] = u + v - p / 3.0;
    } else {
        const double rho = sqrt(-a * a * a / 27.0);
        double arg = -0.5 * b / rho;
        if (arg > 1.0) arg = 1.0;
        if (arg < -1.0) arg = -1.0;
        const double phi = acos(arg);
        const double rad = 2.0 * cbrt(rho);
        const double pi23 = 2.09439510239319549231;
        cands[nc++] = rad * cos(phi / 3.0) - p / 3.0;
        cands[nc++] = rad * cos((phi + 2.0 * pi23) / 3.0) - p / 3.0;
        cands[nc++] = rad * cos((phi + 4.0 * pi23) / 3.0) - p / 3.0;
    }
    double best_x = 0.0, best_e = a0;
    for (int i = 0; i < nc; i++) {
        if (cands[i] > 0.0) {
            const double e = omm_eval_poly(a0, a1, a2, a3, a4, cands[i]);
            if (e < best_e) {
                best_e = e;
                best_x = cands[i];
            }
        }
    }
    return best_x;
}

static double mat_tr_prod(int64_t m, const double *A, const double *B, int nth) {
    double s = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : s) num_threads(nth) if (m >= 32 && nth > 1)
#endif
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++)
            s += A[i * m + j] * B[j * m + i];
    (void)nth;
    return s;
}

int gdft_omm_solve(const gdft_blas *blas, int64_t n, int64_t nocc, const double *restrict F, const double *restrict S,
    double *restrict C_occ, double tau_blk, double tol, int max_iter, double *e_out, int *iters_out) {
    GDFT_SPAN_FN("omm");
    if (!blas || !F || !S || !C_occ || n <= 0 || nocc <= 0 || nocc > n)
        return -1;
    const int lim = max_iter > 0 ? max_iter : 300;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(n * n), no_n = (size_t)(n * nocc), oo = (size_t)(nocc * nocc);
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth < 1) nth = 1;
#endif

    /* Shift F_sh = F - eta * S with eta > emax(F, S) so all shifted eigenvalues are negative
     * and the Kim-Mauri-Galli functional is bounded below with exact minimum sum_{i=1}^{nocc} (eps_i - eta). */
    double fmax = -1e300, smin = 1e300;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : fmax) reduction(min : smin) num_threads(nth) if (n >= 64 && nth > 1)
#endif
    for (int64_t i = 0; i < n; i++) {
        double rad = 0.0;
        for (int64_t j = 0; j < n; j++)
            if (j != i)
                rad += fabs(F[i * n + j]);
        if (F[i * n + i] + rad > fmax)
            fmax = F[i * n + i] + rad;
        if (S[i * n + i] > 0.0 && S[i * n + i] < smin)
            smin = S[i * n + i];
    }
    const double eta = (fmax > 0.0 ? fmax / (smin > 0.1 ? smin : 0.1) : fmax) + 2.0;

    double *Fsh = gdft_take(nn * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for num_threads(nth) if (nn >= 4096 && nth > 1)
#endif
    for (size_t q = 0; q < nn; q++)
        Fsh[q] = F[q] - eta * S[q];

    /* Optional BCSR sparsification of Fsh/S for large systems */
    if (tau_blk > 0.0 && n >= 64) {
        gdft_bcsr fb, sb;
        if (gdft_bcsr_from_dense(n, 16, Fsh, tau_blk, &fb) == 0 && gdft_bcsr_from_dense(n, 16, S, tau_blk, &sb) == 0) {
            gdft_bcsr_to_dense(&fb, Fsh);
        }
    }

    double *FC = gdft_take(no_n * sizeof(double));
    double *SC = gdft_take(no_n * sizeof(double));
    double *FD = gdft_take(no_n * sizeof(double));
    double *SD = gdft_take(no_n * sizeof(double));
    double *G = gdft_take(no_n * sizeof(double));
    double *G_prev = gdft_take_zeros(no_n * sizeof(double));
    double *D = gdft_take_zeros(no_n * sizeof(double));
    double *H0 = gdft_take(oo * sizeof(double));
    double *S0 = gdft_take(oo * sizeof(double));
    double *H1 = gdft_take(oo * sizeof(double));
    double *S1 = gdft_take(oo * sizeof(double));
    double *H2 = gdft_take(oo * sizeof(double));
    double *S2 = gdft_take(oo * sizeof(double));
    double *T2I = gdft_take(oo * sizeof(double));

    double e_omm = 0.0;
    int it = 0;
    double gnorm_prev2 = 0.0;

    for (it = 0; it < lim; it++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, Fsh, n, C_occ, nocc, 0.0, FC, nocc);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, S, n, C_occ, nocc, 0.0, SC, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, C_occ, nocc, FC, nocc, 0.0, H0, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, C_occ, nocc, SC, nocc, 0.0, S0, nocc);

        for (int64_t i = 0; i < nocc; i++)
            for (int64_t j = 0; j < nocc; j++)
                T2I[i * nocc + j] = (i == j ? 2.0 : 0.0) - S0[i * nocc + j];

        e_omm = mat_tr_prod(nocc, T2I, H0, nth);

        /* Gradient: G = 2 * FC * (2I - S0) - 2 * SC * H0 */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, nocc, 2.0, FC, nocc, T2I, nocc, 0.0, G, nocc);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, nocc, -2.0, SC, nocc, H0, nocc, 1.0, G, nocc);

        double gnorm2 = 0.0;
        for (size_t q = 0; q < no_n; q++)
            gnorm2 += G[q] * G[q];
        if (sqrt(gnorm2) < eps)
            break;

        /* Polak-Ribiere CG direction with automatic steepest-descent reset */
        double beta_cg = 0.0;
        if (it > 0 && gnorm_prev2 > 1e-30) {
            double num = 0.0;
            for (size_t q = 0; q < no_n; q++)
                num += G[q] * (G[q] - G_prev[q]);
            beta_cg = num / gnorm_prev2;
            if (beta_cg < 0.0)
                beta_cg = 0.0;
        }
        for (size_t q = 0; q < no_n; q++)
            D[q] = -G[q] + beta_cg * D[q];
        double gd = 0.0;
        for (size_t q = 0; q < no_n; q++)
            gd += G[q] * D[q];
        if (gd >= 0.0) {
            for (size_t q = 0; q < no_n; q++)
                D[q] = -G[q];
        }

        /* Exact quartic line search along C(x) = C + x * D */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, Fsh, n, D, nocc, 0.0, FD, nocc);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, S, n, D, nocc, 0.0, SD, nocc);

        /* H(x) = H0 + x * H1 + x^2 * H2,  S(x) = S0 + x * S1 + x^2 * S2 */
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, C_occ, nocc, FD, nocc, 0.0, H1, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, D, nocc, FC, nocc, 1.0, H1, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, D, nocc, FD, nocc, 0.0, H2, nocc);

        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, C_occ, nocc, SD, nocc, 0.0, S1, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, D, nocc, SC, nocc, 1.0, S1, nocc);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, D, nocc, SD, nocc, 0.0, S2, nocc);

        const double a0 = e_omm;
        const double a1 = mat_tr_prod(nocc, T2I, H1, nth) - mat_tr_prod(nocc, S1, H0, nth);
        const double a2 = mat_tr_prod(nocc, T2I, H2, nth) - mat_tr_prod(nocc, S1, H1, nth) - mat_tr_prod(nocc, S2, H0, nth);
        const double a3 = -mat_tr_prod(nocc, S1, H2, nth) - mat_tr_prod(nocc, S2, H1, nth);
        const double a4 = -mat_tr_prod(nocc, S2, H2, nth);

        const double alpha = omm_quartic_min(a0, a1, a2, a3, a4);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nth) if (no_n >= 4096 && nth > 1)
#endif
        for (size_t q = 0; q < no_n; q++)
            C_occ[q] += alpha * D[q];
        memcpy(G_prev, G, no_n * sizeof(double));
        gnorm_prev2 = gnorm2;
    }

    if (e_out)
        *e_out = e_omm + (double)nocc * eta;
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}
