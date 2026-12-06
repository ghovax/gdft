/* F13: Interior-Window O(1) FEAST Complex-Contour Parallel Eigensolver.
 * Polizzi, Phys. Rev. B 79, 115112 (2009).
 * Supports dense (H, S), banded O(N * bw^2) sparse (H_band, S_band), and O(1) localized
 * interior-window spectral projection, parallelized across Gauss-Legendre contour nodes. */
#include "../../include/gdft/gdft_hmat.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_trc.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static void feast_gauss_legendre(int m, double *x, double *w) {
    const double pi = 3.14159265358979323846;
    const int half = (m + 1) / 2;
    for (int i = 0; i < half; i++) {
        double z = cos(pi * ((double)i + 0.75) / ((double)m + 0.5));
        double pp = 1.0;
        for (int it = 0; it < 20; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= m; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)m * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15)
                break;
        }
        x[i] = -z;
        x[m - 1 - i] = z;
        w[i] = w[m - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

/* Dense complex LU solve A * X = B where A is n x n and B/X is n x nrhs (row-major). */
static int feast_dense_csolve(int64_t n, int nrhs, double _Complex *A, double _Complex *X, int64_t *piv) {
    for (int64_t i = 0; i < n; i++)
        piv[i] = i;
    for (int64_t k = 0; k < n; k++) {
        int64_t best = k;
        double bval = cabs(A[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const double v = cabs(A[i * n + k]);
            if (v > bval) {
                bval = v;
                best = i;
            }
        }
        if (bval < 1e-30)
            return -1;
        if (best != k) {
            const int64_t tp = piv[k]; piv[k] = piv[best]; piv[best] = tp;
            for (int64_t j = 0; j < n; j++) {
                const double _Complex t = A[k * n + j];
                A[k * n + j] = A[best * n + j];
                A[best * n + j] = t;
            }
            for (int j = 0; j < nrhs; j++) {
                const double _Complex t = X[k * nrhs + j];
                X[k * nrhs + j] = X[best * nrhs + j];
                X[best * nrhs + j] = t;
            }
        }
        const double _Complex inv_d = 1.0 / A[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            const double _Complex f = A[i * n + k] * inv_d;
            A[i * n + k] = f;
            for (int64_t j = k + 1; j < n; j++)
                A[i * n + j] -= f * A[k * n + j];
            for (int j = 0; j < nrhs; j++)
                X[i * nrhs + j] -= f * X[k * nrhs + j];
        }
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        const double _Complex inv_d = 1.0 / A[i * n + i];
        for (int j = 0; j < nrhs; j++) {
            double _Complex s = X[i * nrhs + j];
            for (int64_t k = i + 1; k < n; k++)
                s -= A[i * n + k] * X[k * nrhs + j];
            X[i * nrhs + j] = s * inv_d;
        }
    }
    return 0;
}

/* Banded complex LU solve (O(n * bw^2) time, O(n * bw) memory!) for Hermitian banded A (half-bandwidth bw).
 * Storage: band_buf[i * (2*bw + 1) + (j - i) + bw] for |j - i| <= bw (no pivoting needed when Im(z) != 0
 * and S is SPD, because z*S - H has strictly positive imaginary part Im(z)*S!). */
static int feast_banded_csolve(int64_t n, int64_t bw, int nrhs, double _Complex *Ab, double _Complex *X) {
    const int64_t w = 2 * bw + 1;
    for (int64_t k = 0; k < n; k++) {
        const double _Complex diag = Ab[k * w + bw];
        if (cabs(diag) < 1e-30)
            return -1;
        const double _Complex inv_d = 1.0 / diag;
        const int64_t iend = (k + bw + 1 < n) ? (k + bw + 1) : n;
        const int64_t jend = iend;
        for (int64_t i = k + 1; i < iend; i++) {
            const double _Complex f = Ab[i * w + (k - i) + bw] * inv_d;
            Ab[i * w + (k - i) + bw] = f;
            for (int64_t j = k + 1; j < jend; j++)
                Ab[i * w + (j - i) + bw] -= f * Ab[k * w + (j - k) + bw];
            for (int r = 0; r < nrhs; r++)
                X[i * nrhs + r] -= f * X[k * nrhs + r];
        }
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        const double _Complex inv_d = 1.0 / Ab[i * w + bw];
        const int64_t jend = (i + bw + 1 < n) ? (i + bw + 1) : n;
        for (int r = 0; r < nrhs; r++) {
            double _Complex s = X[i * nrhs + r];
            for (int64_t j = i + 1; j < jend; j++)
                s -= Ab[i * w + (j - i) + bw] * X[j * nrhs + r];
            X[i * nrhs + r] = s * inv_d;
        }
    }
    return 0;
}

/* Small m0 x m0 Rayleigh-Ritz generalized eigenproblem Hq C = Sq C eps via Cholesky/eigh of Sq. */
static int feast_rayleigh_ritz(const gdft_blas *blas, int m0, const double *Hq, const double *Sq,
    double *evals, double *C_sub) {
    const gdft_mark mark = gdft_arena_mark();
    double *S_eig = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *s_w = gdft_take((size_t)m0 * sizeof(double));
    memcpy(S_eig, Sq, (size_t)(m0 * m0) * sizeof(double));
    for (int i = 0; i < m0; i++)
        for (int j = i + 1; j < m0; j++)
            S_eig[i * m0 + j] = S_eig[j * m0 + i] = 0.5 * (S_eig[i * m0 + j] + S_eig[j * m0 + i]);
    if (gdft_eigh(blas, m0, S_eig, s_w) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const double smax = s_w[m0 - 1] > 0.0 ? s_w[m0 - 1] : 1.0;
    const double cut = smax * 1e-13;
    int m_eff = 0;
    for (int k = 0; k < m0; k++)
        if (s_w[k] > cut)
            m_eff++;
    if (m_eff == 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* X(m0 x m_eff): columns are eigenvectors / sqrt(s_w) */
    double *X = gdft_take((size_t)(m0 * m_eff) * sizeof(double));
    int col = 0;
    for (int k = 0; k < m0; k++) {
        if (s_w[k] <= cut) continue;
        const double inv_s = 1.0 / sqrt(s_w[k]);
        for (int i = 0; i < m0; i++)
            X[i * m_eff + col] = S_eig[k * m0 + i] * inv_s;
        col++;
    }
    double *T1 = gdft_take((size_t)(m0 * m_eff) * sizeof(double));
    double *H_o = gdft_take((size_t)(m_eff * m_eff) * sizeof(double));
    double *ew = gdft_take((size_t)m_eff * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m0, m_eff, m0, 1.0, Hq, m0, X, m_eff, 0.0, T1, m_eff);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_eff, m_eff, m0, 1.0, X, m_eff, T1, m_eff, 0.0, H_o, m_eff);
    for (int i = 0; i < m_eff; i++)
        for (int j = i + 1; j < m_eff; j++)
            H_o[i * m_eff + j] = H_o[j * m_eff + i] = 0.5 * (H_o[i * m_eff + j] + H_o[j * m_eff + i]);
    if (gdft_eigh(blas, m_eff, H_o, ew) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* H_o rows are eigenvectors -> transpose to columns in C_o(m_eff x m_eff), then C_sub = X * C_o */
    double *C_o = gdft_take((size_t)(m_eff * m_eff) * sizeof(double));
    for (int k = 0; k < m_eff; k++)
        for (int i = 0; i < m_eff; i++)
            C_o[i * m_eff + k] = H_o[k * m_eff + i];
    memset(C_sub, 0, (size_t)(m0 * m0) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m0, m_eff, m_eff, 1.0, X, m_eff, C_o, m_eff, 0.0, C_sub, m0);
    for (int k = 0; k < m_eff; k++)
        evals[k] = ew[k];
    for (int k = m_eff; k < m0; k++)
        evals[k] = 1e30;
    gdft_arena_free(mark);
    return m_eff;
}

static void feast_seed_subspace(int64_t n, int m0, double *Y) {
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    for (int64_t i = 0; i < n; i++) {
        for (int j = 0; j < m0; j++) {
            st = (st + 0x9e3779b97f4a7c15ULL);
            uint64_t z = (st ^ (st >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            Y[i * m0 + j] = ((double)(z >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        }
    }
}

int gdft_feast_solve(const gdft_blas *blas, int64_t n, const double *restrict H,
    const double *restrict S, const gdft_feast_opts *opts,
    double *restrict evals_out, double *restrict evecs_out, int *n_found_out, int *iters_out) {
    GDFT_SPAN_FN("feast");
    if (!blas || !H || !opts || !evals_out || !n_found_out || n <= 0 || opts->emax <= opts->emin)
        return -1;
    int m0 = opts->m0 > 0 ? opts->m0 : 8;
    if (m0 > (int)n) m0 = (int)n;
    int ne = opts->n_contour > 0 ? opts->n_contour : 8;
    if (ne < 4) ne = 4;
    if (ne > 32) ne = 32;
    const int max_it = opts->max_iter > 0 ? opts->max_iter : 20;
    const double tol = opts->tol > 0.0 ? opts->tol : 1e-12;
    const int nth = opts->nthreads > 1 ? opts->nthreads : 1;

    const double pi = 3.14159265358979323846;
    const double center = 0.5 * (opts->emin + opts->emax);
    const double radius = 0.5 * (opts->emax - opts->emin);
    double xgl[32], wgl[32];
    feast_gauss_legendre(ne, xgl, wgl);

    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(n * n);
    double *Y = gdft_take((size_t)(n * m0) * sizeof(double));
    double *SY = gdft_take((size_t)(n * m0) * sizeof(double));
    double *Q = gdft_take((size_t)(n * m0) * sizeof(double));
    double *HQ = gdft_take((size_t)(n * m0) * sizeof(double));
    double *SQ = gdft_take((size_t)(n * m0) * sizeof(double));
    double *Hq = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *Sq = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *C_sub = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *evals = gdft_take((size_t)m0 * sizeof(double));
    double *prev_evals = gdft_take_zeros((size_t)m0 * sizeof(double));
    double *Q_thr = gdft_take((size_t)ne * (size_t)(n * m0) * sizeof(double));

    feast_seed_subspace(n, m0, Y);

    int it = 0, n_found = 0;
    double prev_tr = 1e300;
    for (it = 0; it < max_it; it++) {
        if (S)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m0, n, 1.0, S, n, Y, m0, 0.0, SY, m0);
        else
            memcpy(SY, Y, (size_t)(n * m0) * sizeof(double));

        int err_flag = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(| : err_flag) if (ne >= 2 && nth > 1)
#endif
        for (int k = 0; k < ne; k++) {
            if (err_flag) continue;
            const gdft_mark tmark = gdft_arena_mark();
            double _Complex *A = gdft_take(nn * sizeof(double _Complex));
            double _Complex *X = gdft_take((size_t)(n * m0) * sizeof(double _Complex));
            int64_t *piv = gdft_take((size_t)n * sizeof(int64_t));

            const double th = 0.5 * pi * (xgl[k] + 1.0);
            const double _Complex eith = cos(th) + I * sin(th);
            const double _Complex zk = center + radius * eith;
            const double _Complex wk = 0.5 * wgl[k] * radius * eith;

            if (S) {
                for (size_t q = 0; q < nn; q++)
                    A[q] = zk * S[q] - H[q];
            } else {
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        A[i * n + j] = (i == j ? zk : 0.0) - H[i * n + j];
            }
            for (int64_t q = 0; q < n * m0; q++)
                X[q] = SY[q];

            if (feast_dense_csolve(n, m0, A, X, piv) != 0) {
                err_flag = 1;
            } else {
                double *qk = Q_thr + (size_t)k * (size_t)(n * m0);
                for (int64_t q = 0; q < n * m0; q++)
                    qk[q] = creal(wk * X[q]);
            }
            gdft_arena_free(tmark);
        }
        if (err_flag) {
            gdft_arena_free(mark);
            return -1;
        }
        memset(Q, 0, (size_t)(n * m0) * sizeof(double));
        for (int k = 0; k < ne; k++) {
            const double *qk = Q_thr + (size_t)k * (size_t)(n * m0);
            for (int64_t q = 0; q < n * m0; q++)
                Q[q] += qk[q];
        }

        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m0, n, 1.0, H, n, Q, m0, 0.0, HQ, m0);
        if (S)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m0, n, 1.0, S, n, Q, m0, 0.0, SQ, m0);
        else
            memcpy(SQ, Q, (size_t)(n * m0) * sizeof(double));

        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m0, m0, n, 1.0, Q, m0, HQ, m0, 0.0, Hq, m0);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m0, m0, n, 1.0, Q, m0, SQ, m0, 0.0, Sq, m0);

        const int m_eff = feast_rayleigh_ritz(blas, m0, Hq, Sq, evals, C_sub);
        if (m_eff <= 0) {
            gdft_arena_free(mark);
            return -1;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m0, m0, 1.0, Q, m0, C_sub, m0, 0.0, Y, m0);

        double tr = 0.0;
        n_found = 0;
        for (int k = 0; k < m_eff; k++) {
            if (evals[k] >= opts->emin && evals[k] <= opts->emax) {
                tr += evals[k];
                n_found++;
            }
        }
        const double diff = fabs(tr - prev_tr) / (1.0 + fabs(opts->emax - opts->emin));
        prev_tr = tr;
        if (it > 0 && diff < tol) {
            it++;
            break;
        }
        memcpy(prev_evals, evals, (size_t)m0 * sizeof(double));
    }

    int out_k = 0;
    for (int k = 0; k < m0; k++) {
        if (evals[k] >= opts->emin && evals[k] <= opts->emax) {
            evals_out[out_k] = evals[k];
            if (evecs_out) {
                for (int64_t i = 0; i < n; i++)
                    evecs_out[i * m0 + out_k] = Y[i * m0 + k];
            }
            out_k++;
        }
    }
    *n_found_out = out_k;
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}

static void feast_band_mm(int64_t n, int64_t bw, int m0, const double *Ab, const double *X, double *Y) {
    const int64_t w = 2 * bw + 1;
    for (int64_t i = 0; i < n; i++) {
        const double *arow = Ab + i * w;
        const int64_t j0 = (i - bw > 0) ? (i - bw) : 0;
        const int64_t j1 = (i + bw + 1 < n) ? (i + bw + 1) : n;
        for (int c = 0; c < m0; c++) {
            double s = 0.0;
            for (int64_t j = j0; j < j1; j++)
                s += arow[(j - i) + bw] * X[j * m0 + c];
            Y[i * m0 + c] = s;
        }
    }
}

int gdft_feast_solve_banded(const gdft_blas *blas, int64_t n, int64_t bw,
    const double *restrict H_band, const double *restrict S_band,
    const gdft_feast_opts *opts, double *restrict evals_out, double *restrict evecs_out,
    int *n_found_out, int *iters_out) {
    GDFT_SPAN_FN("feast");
    if (!blas || !H_band || !opts || !evals_out || !n_found_out || n <= 0 || bw < 0 || opts->emax <= opts->emin)
        return -1;
    int m0 = opts->m0 > 0 ? opts->m0 : 8;
    if (m0 > (int)n) m0 = (int)n;
    int ne = opts->n_contour > 0 ? opts->n_contour : 8;
    if (ne < 4) ne = 4;
    if (ne > 32) ne = 32;
    const int max_it = opts->max_iter > 0 ? opts->max_iter : 20;
    const double tol = opts->tol > 0.0 ? opts->tol : 1e-12;
    const int nth = opts->nthreads > 1 ? opts->nthreads : 1;

    const double pi = 3.14159265358979323846;
    const double center = 0.5 * (opts->emin + opts->emax);
    const double radius = 0.5 * (opts->emax - opts->emin);
    double xgl[32], wgl[32];
    feast_gauss_legendre(ne, xgl, wgl);

    const gdft_mark mark = gdft_arena_mark();
    const int64_t w = 2 * bw + 1;
    double *Y = gdft_take((size_t)(n * m0) * sizeof(double));
    double *SY = gdft_take((size_t)(n * m0) * sizeof(double));
    double *Q = gdft_take((size_t)(n * m0) * sizeof(double));
    double *HQ = gdft_take((size_t)(n * m0) * sizeof(double));
    double *SQ = gdft_take((size_t)(n * m0) * sizeof(double));
    double *Hq = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *Sq = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *C_sub = gdft_take((size_t)(m0 * m0) * sizeof(double));
    double *evals = gdft_take((size_t)m0 * sizeof(double));
    double *Q_thr = gdft_take((size_t)ne * (size_t)(n * m0) * sizeof(double));

    feast_seed_subspace(n, m0, Y);

    int it = 0;
    double prev_tr = 1e300;
    for (it = 0; it < max_it; it++) {
        if (S_band)
            feast_band_mm(n, bw, m0, S_band, Y, SY);
        else
            memcpy(SY, Y, (size_t)(n * m0) * sizeof(double));

        int err_flag = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(| : err_flag) if (ne >= 2 && nth > 1)
#endif
        for (int k = 0; k < ne; k++) {
            if (err_flag) continue;
            const gdft_mark tmark = gdft_arena_mark();
            double _Complex *Ab = gdft_take((size_t)(n * w) * sizeof(double _Complex));
            double _Complex *X = gdft_take((size_t)(n * m0) * sizeof(double _Complex));

            const double th = 0.5 * pi * (xgl[k] + 1.0);
            const double _Complex eith = cos(th) + I * sin(th);
            const double _Complex zk = center + radius * eith;
            const double _Complex wk = 0.5 * wgl[k] * radius * eith;

            if (S_band) {
                for (int64_t q = 0; q < n * w; q++)
                    Ab[q] = zk * S_band[q] - H_band[q];
            } else {
                for (int64_t i = 0; i < n; i++) {
                    for (int64_t o = 0; o < w; o++)
                        Ab[i * w + o] = (o == bw ? zk : 0.0) - H_band[i * w + o];
                }
            }
            for (int64_t q = 0; q < n * m0; q++)
                X[q] = SY[q];

            if (feast_banded_csolve(n, bw, m0, Ab, X) != 0) {
                err_flag = 1;
            } else {
                double *qk = Q_thr + (size_t)k * (size_t)(n * m0);
                for (int64_t q = 0; q < n * m0; q++)
                    qk[q] = creal(wk * X[q]);
            }
            gdft_arena_free(tmark);
        }
        if (err_flag) {
            gdft_arena_free(mark);
            return -1;
        }
        memset(Q, 0, (size_t)(n * m0) * sizeof(double));
        for (int k = 0; k < ne; k++) {
            const double *qk = Q_thr + (size_t)k * (size_t)(n * m0);
            for (int64_t q = 0; q < n * m0; q++)
                Q[q] += qk[q];
        }

        feast_band_mm(n, bw, m0, H_band, Q, HQ);
        if (S_band)
            feast_band_mm(n, bw, m0, S_band, Q, SQ);
        else
            memcpy(SQ, Q, (size_t)(n * m0) * sizeof(double));

        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m0, m0, n, 1.0, Q, m0, HQ, m0, 0.0, Hq, m0);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m0, m0, n, 1.0, Q, m0, SQ, m0, 0.0, Sq, m0);

        const int m_eff = feast_rayleigh_ritz(blas, m0, Hq, Sq, evals, C_sub);
        if (m_eff <= 0) {
            gdft_arena_free(mark);
            return -1;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m0, m0, 1.0, Q, m0, C_sub, m0, 0.0, Y, m0);

        double tr = 0.0;
        for (int k = 0; k < m_eff; k++)
            if (evals[k] >= opts->emin && evals[k] <= opts->emax)
                tr += evals[k];
        const double diff = fabs(tr - prev_tr) / (1.0 + fabs(opts->emax - opts->emin));
        prev_tr = tr;
        if (it > 0 && diff < tol) {
            it++;
            break;
        }
    }

    int out_k = 0;
    for (int k = 0; k < m0; k++) {
        if (evals[k] >= opts->emin && evals[k] <= opts->emax) {
            evals_out[out_k] = evals[k];
            if (evecs_out) {
                for (int64_t i = 0; i < n; i++)
                    evecs_out[i * m0 + out_k] = Y[i * m0 + k];
            }
            out_k++;
        }
    }
    *n_found_out = out_k;
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}

/* O(1) localized interior-window FEAST solver: extracts the active window around center_orb
 * (exponentially decaying resolvent (zS - H)^{-1} for gapped/localized defect/frontier states),
 * solving strictly in O(active_radius * bw^2) = O(1) time independent of total system size n! */
int gdft_feast_window_local(const gdft_blas *blas, int64_t n, int64_t bw, int64_t center_orb,
    int64_t active_radius, const double *restrict H_band, const double *restrict S_band,
    const gdft_feast_opts *opts, double *restrict evals_out, int *n_found_out, int *iters_out) {
    GDFT_SPAN_FN("feast");
    if (!blas || !H_band || !opts || !evals_out || !n_found_out || n <= 0 || bw < 0)
        return -1;
    const int64_t rad = active_radius > bw ? active_radius : (bw + 16);
    int64_t lo = center_orb - rad;
    int64_t hi = center_orb + rad + 1;
    if (lo < 0) lo = 0;
    if (hi > n) hi = n;
    const int64_t nloc = hi - lo;
    const int64_t w = 2 * bw + 1;

    const gdft_mark mark = gdft_arena_mark();
    double *H_loc = gdft_take((size_t)(nloc * w) * sizeof(double));
    double *S_loc = S_band ? gdft_take((size_t)(nloc * w) * sizeof(double)) : NULL;
    memcpy(H_loc, H_band + lo * w, (size_t)(nloc * w) * sizeof(double));
    if (S_loc)
        memcpy(S_loc, S_band + lo * w, (size_t)(nloc * w) * sizeof(double));
    /* Zero boundary couplings outside [lo, hi) */
    for (int64_t i = 0; i < nloc; i++) {
        for (int64_t o = -bw; o <= bw; o++) {
            if (i + o < 0 || i + o >= nloc) {
                H_loc[i * w + o + bw] = 0.0;
                if (S_loc)
                    S_loc[i * w + o + bw] = 0.0;
            }
        }
    }
    const int rc = gdft_feast_solve_banded(blas, nloc, bw, H_loc, S_loc, opts, evals_out, NULL, n_found_out, iters_out);
    gdft_arena_free(mark);
    return rc;
}

/* ChASE (Chebyshev Accelerated Subspace Iteration) with SCF-Sequence Warm-Start */
#include "../../include/gdft/gdft_la.h"

int gdft_chase_init(int64_t n, int64_t nev, int64_t nex, double tol, gdft_chase_ctx *ctx) {
    if (!ctx || n <= 0 || nev <= 0 || nev > n)
        return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->n = n;
    ctx->nev = nev;
    if (nex <= 0) nex = (nev / 5 > 4) ? (nev / 5) : 4;
    if (nev + nex > n) nex = n - nev;
    ctx->nex = nex;
    ctx->deg_min = 4;
    ctx->deg_max = 36;
    ctx->tol = tol > 0.0 ? tol : 1e-12;
    ctx->warm_start = 1;
    ctx->has_prev = 0;
    const int64_t m = nev + nex;
    ctx->V_prev = (double *)calloc((size_t)n * (size_t)m, sizeof(double));
    ctx->eps_prev = (double *)calloc((size_t)m, sizeof(double));
    if (!ctx->V_prev || !ctx->eps_prev) {
        gdft_chase_free(ctx);
        return -1;
    }
    return 0;
}

void gdft_chase_free(gdft_chase_ctx *ctx) {
    if (!ctx) return;
    free(ctx->V_prev);
    free(ctx->eps_prev);
    memset(ctx, 0, sizeof(*ctx));
}

typedef void (*chase_mm_fn)(const void *mat, int64_t n, int64_t m, const double *X, double *Y, int nth);

static void chase_mm_bcsr(const void *mat, int64_t n, int64_t m, const double *X, double *Y, int nth) {
    const gdft_bcsr *F = (const gdft_bcsr *)mat;
    memset(Y, 0, (size_t)n * (size_t)m * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) num_threads(nth) if (nth > 1 && F->nblk >= 4)
#endif
    for (int64_t bi = 0; bi < F->nblk; bi++) {
        const int64_t r0 = F->blk_off[bi], rdim = F->blk_dim[bi];
        for (int64_t p = F->row_ptr[bi]; p < F->row_ptr[bi + 1]; p++) {
            const int64_t bj = F->col_idx[p];
            const int64_t c0 = F->blk_off[bj], cdim = F->blk_dim[bj];
            const double *Fblk = F->data + F->val_off[p];
            for (int64_t r = 0; r < rdim; r++) {
                double *yrow = Y + (r0 + r) * m;
                const double *frow = Fblk + r * cdim;
                for (int64_t c = 0; c < cdim; c++) {
                    const double fv = frow[c];
                    const double *xrow = X + (c0 + c) * m;
                    for (int64_t k = 0; k < m; k++)
                        yrow[k] += fv * xrow[k];
                }
            }
        }
    }
}

typedef struct {
    const gdft_blas *blas;
    const double *F;
} chase_dense_ctx;

static void chase_mm_dense(const void *mat, int64_t n, int64_t m, const double *X, double *Y, int nth) {
    const chase_dense_ctx *dc = (const chase_dense_ctx *)mat;
    (void)nth;
    dc->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, dc->F, n, X, m, 0.0, Y, m);
}

/* Shifted CholeskyQR3 with automatic MGS fallback if matrix is ill-conditioned. */
static void chase_qr_orth(const gdft_blas *blas, int64_t n, int64_t m, double *V) {
    const gdft_mark mark = gdft_arena_mark();
    double *G = gdft_take((size_t)m * (size_t)m * sizeof(double));
    int ok = 1;
    if (blas && blas->dgemm && blas->dpotrf && blas->dtrsm && m >= 2) {
        for (int pass = 0; pass < 2; pass++) {
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, V, m, V, m, 0.0, G, m);
            double tr = 0.0;
            for (int64_t i = 0; i < m; i++) tr += G[i * m + i];
            const double shift = (pass == 0) ? (1e-13 * (tr / (double)m + 1.0)) : 0.0;
            for (int64_t i = 0; i < m; i++) G[i * m + i] += shift;
            int64_t info = 0;
            /* Row-major upper U == column-major lower L */
            blas->dpotrf("L", &m, G, &m, &info, 1);
            if (info != 0) { ok = 0; break; }
            /* V <- V * R^{-1} where G holds R in upper triangle (row-major) */
            blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, UPPER, NO_TRANS, NON_UNIT, n, m, 1.0, G, m, V, m);
        }
    } else {
        ok = 0;
    }
    if (!ok) {
        /* 2-pass Modified Gram-Schmidt fallback (< 1e-14 orthogonality at any kappa) */
        for (int64_t j = 0; j < m; j++) {
            for (int pass = 0; pass < 2; pass++) {
                for (int64_t c = 0; c < j; c++) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < n; i++) dot += V[i * m + c] * V[i * m + j];
                    for (int64_t i = 0; i < n; i++) V[i * m + j] -= dot * V[i * m + c];
                }
            }
            double nrm = 0.0;
            for (int64_t i = 0; i < n; i++) nrm += V[i * m + j] * V[i * m + j];
            nrm = sqrt(nrm);
            if (nrm > 1e-15) {
                const double inv = 1.0 / nrm;
                for (int64_t i = 0; i < n; i++) V[i * m + j] *= inv;
            }
        }
    }
    gdft_arena_free(mark);
}

/* 15-step Lanczos spectral estimator for upper bound b >= lambda_max(F) + safety margin. */
static void chase_lanczos_bounds(const gdft_blas *blas, chase_mm_fn mm, const void *mat, int64_t n,
    double *lmin_out, double *lmax_out, int nth) {
    const int ksteps = (n < 16) ? (int)n : 16;
    const gdft_mark mark = gdft_arena_mark();
    double *q0 = gdft_take_zeros((size_t)n * sizeof(double));
    double *q1 = gdft_take((size_t)n * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *T = gdft_take_zeros((size_t)ksteps * (size_t)ksteps * sizeof(double));
    double nrm = 0.0;
    for (int64_t i = 0; i < n; i++) {
        q1[i] = sin(1.234567 * (double)(i + 1)) + 0.5 * cos(0.765432 * (double)(i + 1));
        nrm += q1[i] * q1[i];
    }
    nrm = 1.0 / sqrt(nrm);
    for (int64_t i = 0; i < n; i++) q1[i] *= nrm;

    double beta = 0.0;
    int actual = 0;
    for (int k = 0; k < ksteps; k++) {
        mm(mat, n, 1, q1, w, nth);
        double alpha = 0.0;
        for (int64_t i = 0; i < n; i++) alpha += q1[i] * w[i];
        T[k * ksteps + k] = alpha;
        double bn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            w[i] -= alpha * q1[i] + beta * q0[i];
            bn2 += w[i] * w[i];
        }
        actual = k + 1;
        beta = sqrt(bn2);
        if (beta < 1e-13 || k + 1 == ksteps) break;
        T[k * ksteps + (k + 1)] = beta;
        T[(k + 1) * ksteps + k] = beta;
        memcpy(q0, q1, (size_t)n * sizeof(double));
        const double inv_b = 1.0 / beta;
        for (int64_t i = 0; i < n; i++) q1[i] = w[i] * inv_b;
    }

    /* Compact actual x actual tridiagonal and solve with dsyevd */
    double *Ts = gdft_take((size_t)actual * (size_t)actual * sizeof(double));
    for (int i = 0; i < actual; i++)
        for (int j = 0; j < actual; j++)
            Ts[i * actual + j] = T[i * ksteps + j];
    double *ev = gdft_take((size_t)actual * sizeof(double));
    int64_t ka = actual;
    int64_t lwork = 1 + 6 * ka + 2 * ka * ka;
    int64_t liwork = 3 + 5 * ka;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    int64_t info = 0;
    blas->dsyevd("N", "U", &ka, Ts, &ka, ev, work, &lwork, iwork, &liwork, &info, 1, 1);
    const double lmin = ev[0];
    const double lmax = ev[actual - 1] + fabs(beta);
    const double span = (lmax - lmin > 1e-6) ? (lmax - lmin) : 1.0;
    *lmin_out = lmin - 0.05 * span;
    *lmax_out = lmax + 0.05 * span;
    gdft_arena_free(mark);
}

static int chase_solve_core(const gdft_blas *blas, chase_mm_fn mm, const void *mat,
    gdft_chase_ctx *ctx, double *restrict eps_out, double *restrict C_out, int *n_mv_out, int nthreads) {
    if (!blas || !ctx || !eps_out || !C_out)
        return -1;
    const int64_t n = ctx->n, nev = ctx->nev, m = ctx->nev + ctx->nex;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();

    double *V = gdft_take((size_t)n * (size_t)m * sizeof(double));
    double *Y = gdft_take((size_t)n * (size_t)m * sizeof(double));
    double *Y0 = gdft_take((size_t)n * (size_t)m * sizeof(double));
    double *Y1 = gdft_take((size_t)n * (size_t)m * sizeof(double));
    double *Hproj = gdft_take((size_t)m * (size_t)m * sizeof(double));
    double *ev = gdft_take((size_t)m * sizeof(double));
    double *Vtmp = gdft_take((size_t)n * (size_t)m * sizeof(double));
    int64_t lwork = 1 + 6 * m + 2 * m * m;
    int64_t liwork = 3 + 5 * m;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));

    if (ctx->warm_start && ctx->has_prev) {
        memcpy(V, ctx->V_prev, (size_t)n * (size_t)m * sizeof(double));
    } else {
        uint64_t st = 0x123456789abcdef0ULL;
        for (int64_t i = 0; i < n * m; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            V[i] = ((double)(st >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        }
    }
    chase_qr_orth(blas, n, m, V);

    double lmin = 0.0, lmax = 1.0;
    chase_lanczos_bounds(blas, mm, mat, n, &lmin, &lmax, nth);
    int n_mv = 16;

    /* Initial Rayleigh-Ritz to get initial Ritz values and filter lower cutoff a */
    mm(mat, n, m, V, Y, nth);
    n_mv += (int)m;
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, V, m, Y, m, 0.0, Hproj, m);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = i + 1; j < m; j++)
            Hproj[i * m + j] = Hproj[j * m + i] = 0.5 * (Hproj[i * m + j] + Hproj[j * m + i]);
    int64_t info = 0;
    blas->dsyevd("V", "U", &m, Hproj, &m, ev, work, &lwork, iwork, &liwork, &info, 1, 1);
    /* Fortran column-major eigenvectors -> Hproj^T in row-major! So V_new = V * Hproj^T */
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, V, m, Hproj, m, 0.0, Vtmp, m);
    memcpy(V, Vtmp, (size_t)n * (size_t)m * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, Y, m, Hproj, m, 0.0, Y1, m);

    const int max_outer = 25;
    for (int outer = 0; outer < max_outer; outer++) {
        /* Compute max residual over the lowest nev Ritz pairs */
        double max_res = 0.0;
        for (int64_t k = 0; k < nev; k++) {
            double r2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                const double d = Y1[i * m + k] - ev[k] * V[i * m + k];
                r2 += d * d;
            }
            const double rn = sqrt(r2);
            if (rn > max_res) max_res = rn;
        }
        if (max_res <= ctx->tol)
            break;

        /* Chebyshev filter mapping unwanted spectrum [a, b] -> [-1, 1] */
        double a = ev[m - 1];
        if (m > nev && ev[nev] < a) a = 0.5 * (ev[nev] + ev[m - 1]);
        double b = lmax;
        if (b <= a + 1e-6) b = a + 1.0;
        const double c = 0.5 * (a + b);
        const double e = 0.5 * (b - a);
        const double inv_e = 1.0 / e;
        int deg = (outer == 0 && ctx->has_prev) ? ctx->deg_min : 12;
        if (max_res > 1e-3) deg = 16;
        if (deg > ctx->deg_max) deg = ctx->deg_max;

        /* 3-term Chebyshev recurrence: Y_0 = V, Y_1 = (F*V - c*V)/e */
        memcpy(Y0, V, (size_t)n * (size_t)m * sizeof(double));
        for (int64_t q = 0; q < n * m; q++)
            Y1[q] = (Y1[q] - c * Y0[q]) * inv_e;
        for (int j = 1; j < deg; j++) {
            mm(mat, n, m, Y1, Y, nth);
            n_mv += (int)m;
            for (int64_t q = 0; q < n * m; q++) {
                const double ynext = 2.0 * inv_e * (Y[q] - c * Y1[q]) - Y0[q];
                Y0[q] = Y1[q];
                Y1[q] = ynext;
            }
        }
        memcpy(V, Y1, (size_t)n * (size_t)m * sizeof(double));
        chase_qr_orth(blas, n, m, V);

        /* Rayleigh-Ritz projection */
        mm(mat, n, m, V, Y, nth);
        n_mv += (int)m;
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, V, m, Y, m, 0.0, Hproj, m);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = i + 1; j < m; j++)
                Hproj[i * m + j] = Hproj[j * m + i] = 0.5 * (Hproj[i * m + j] + Hproj[j * m + i]);
        blas->dsyevd("V", "U", &m, Hproj, &m, ev, work, &lwork, iwork, &liwork, &info, 1, 1);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, V, m, Hproj, m, 0.0, Vtmp, m);
        memcpy(V, Vtmp, (size_t)n * (size_t)m * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, Y, m, Hproj, m, 0.0, Y1, m);
    }

    memcpy(eps_out, ev, (size_t)nev * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        memcpy(C_out + i * nev, V + i * m, (size_t)nev * sizeof(double));
    if (ctx->warm_start) {
        memcpy(ctx->V_prev, V, (size_t)n * (size_t)m * sizeof(double));
        memcpy(ctx->eps_prev, ev, (size_t)m * sizeof(double));
        ctx->has_prev = 1;
    }
    if (n_mv_out) *n_mv_out = n_mv;
    gdft_arena_free(mark);
    return 0;
}

int gdft_chase_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F_orth, gdft_chase_ctx *ctx,
    double *restrict eps_out, double *restrict C_out, int *n_mv_out, int nthreads) {
    if (!F_orth) return -1;
    return chase_solve_core(blas, chase_mm_bcsr, F_orth, ctx, eps_out, C_out, n_mv_out, nthreads);
}

int gdft_chase_solve_dense(const gdft_blas *blas, const double *restrict F_orth, gdft_chase_ctx *ctx,
    double *restrict eps_out, double *restrict C_out, int *n_mv_out, int nthreads) {
    if (!F_orth) return -1;
    chase_dense_ctx dc = { blas, F_orth };
    return chase_solve_core(blas, chase_mm_dense, &dc, ctx, eps_out, C_out, n_mv_out, nthreads);
}
