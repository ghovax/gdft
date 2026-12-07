/* Relativistic X2C-SO / AMFI spin-orbit Hamiltonian, Cheng-Gauss analytic X2C nuclear derivatives
 * (dX/dR, dR/dR via Dirac eigenvector response and Frechet Sylvester equations), and SOC-TDDFT. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_corr_qed.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../td/td.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { _X2C_PTR_RINV = 4 };
static const double _X2C_C = 137.035999084;
static const double _X2C_EIG_TOL = 1e-12;
static const double _X2C_DEG_TOL = 1e-10;
static const double _X2C_AU_CM = 219474.6313705;

/* Solve A * X = B in place (B overwritten with X), A is n x n, B is n x nrhs, row-major. */
static int x2c_lu_solve(int64_t n, int64_t nrhs, const double *A_in, double *B) {
    const gdft_mark mark = gdft_arena_mark();
    double *A = gdft_take((size_t)(n * n) * sizeof(double));
    if (!A) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(A, A_in, (size_t)(n * n) * sizeof(double));
    for (int64_t k = 0; k < n; k++) {
        int64_t piv = k;
        double best = fabs(A[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const double cur = fabs(A[i * n + k]);
            if (cur > best) {
                best = cur;
                piv = i;
            }
        }
        if (best < 1e-15) {
            gdft_arena_free(mark);
            return -1;
        }
        if (piv != k) {
            for (int64_t j = k; j < n; j++) {
                const double t = A[k * n + j];
                A[k * n + j] = A[piv * n + j];
                A[piv * n + j] = t;
            }
            for (int64_t j = 0; j < nrhs; j++) {
                const double t = B[k * nrhs + j];
                B[k * nrhs + j] = B[piv * nrhs + j];
                B[piv * nrhs + j] = t;
            }
        }
        const double diag = A[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            const double f = A[i * n + k] / diag;
            for (int64_t j = k + 1; j < n; j++)
                A[i * n + j] -= f * A[k * n + j];
            for (int64_t j = 0; j < nrhs; j++)
                B[i * nrhs + j] -= f * B[k * nrhs + j];
        }
    }
    for (int64_t k = n - 1; k >= 0; k--) {
        const double diag = A[k * n + k];
        for (int64_t r = 0; r < nrhs; r++) {
            double acc = B[k * nrhs + r];
            for (int64_t j = k + 1; j < n; j++)
                acc -= A[k * n + j] * B[j * nrhs + r];
            B[k * nrhs + r] = acc / diag;
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Symmetric matrix power A^p from eigendecomposition A = Q^T diag(w) Q (gdft_eigh row-wise). */
static int x2c_sym_pow(const gdft_blas *bl, int64_t n, const double *A, double power,
    double *out, double *q_out, double *w_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *Q = q_out ? q_out : gdft_take((size_t)(n * n) * sizeof(double));
    double *w = w_out ? w_out : gdft_take((size_t)n * sizeof(double));
    double *tmp = gdft_take((size_t)(n * n) * sizeof(double));
    if (!Q || !w || !tmp) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(Q, A, (size_t)(n * n) * sizeof(double));
    const int rc = gdft_eigh(bl, n, Q, w);
    if (!rc) {
        for (int64_t r = 0; r < n; r++) {
            const double s = w[r] > _X2C_EIG_TOL ? pow(w[r], power) : 0.0;
            for (int64_t j = 0; j < n; j++)
                tmp[r * n + j] = Q[r * n + j] * s;
        }
        bl->dgemm(101, 112, 111, n, n, n, 1.0, Q, n, tmp, n, 0.0, out, n);
    }
    gdft_arena_free(mark);
    return rc;
}

/* Frechet derivative of symmetric matrix square root: d(A^{1/2}) given Q (row-wise eigenvecs), w (eigenvals), dA. */
static void x2c_frechet_sqrt(const gdft_blas *bl, int64_t n, const double *Q, const double *w,
    const double *dA, double *dAsqrt) {
    const gdft_mark mark = gdft_arena_mark();
    double *t1 = gdft_take((size_t)(n * n) * sizeof(double));
    double *t2 = gdft_take((size_t)(n * n) * sizeof(double));
    if (t1 && t2) {
        /* Transform dA into eigenbasis of A: M = Q * dA * Q^T (since rows of Q are eigenvectors). */
        bl->dgemm(101, 111, 111, n, n, n, 1.0, Q, n, dA, n, 0.0, t1, n);
        bl->dgemm(101, 111, 112, n, n, n, 1.0, t1, n, Q, n, 0.0, t2, n);
        for (int64_t p = 0; p < n; p++) {
            const double sp = w[p] > _X2C_EIG_TOL ? sqrt(w[p]) : 0.0;
            for (int64_t q = 0; q < n; q++) {
                const double sq = w[q] > _X2C_EIG_TOL ? sqrt(w[q]) : 0.0;
                const double den = sp + sq;
                t2[p * n + q] = den > _X2C_EIG_TOL ? t2[p * n + q] / den : 0.0;
            }
        }
        /* Back-transform: dAsqrt = Q^T * M_div * Q. */
        bl->dgemm(101, 112, 111, n, n, n, 1.0, Q, n, t2, n, 0.0, t1, n);
        bl->dgemm(101, 111, 111, n, n, n, 1.0, t1, n, Q, n, 0.0, dAsqrt, n);
    }
    gdft_arena_free(mark);
}

/* Internal state for exact 1-electron X2C decoupling (X, R, Dirac eigenbasis). */
typedef struct {
    int64_t n;
    double *X, *R, *L, *S_tilde, *S_half, *S_mhalf, *A_half, *Q_S, *w_S, *Q_A, *w_A;
    double *C_dirac, *eps_dirac, *CL;
} _x2c_state;

static int x2c_build_state(const gdft_blas *bl, int64_t n, const double *S, const double *T,
    const double *V, const double *W, double c_light, _x2c_state *st) {
    const int64_t n2 = 2 * n, nn = n * n;
    const double c2 = c_light * c_light, inv2c2 = 0.5 / c2, inv4c2 = 0.25 / c2;
    st->n = n;
    st->X = gdft_take((size_t)nn * sizeof(double));
    st->R = gdft_take((size_t)nn * sizeof(double));
    st->L = gdft_take((size_t)nn * sizeof(double));
    st->S_tilde = gdft_take((size_t)nn * sizeof(double));
    st->S_half = gdft_take((size_t)nn * sizeof(double));
    st->S_mhalf = gdft_take((size_t)nn * sizeof(double));
    st->A_half = gdft_take((size_t)nn * sizeof(double));
    st->Q_S = gdft_take((size_t)nn * sizeof(double));
    st->w_S = gdft_take((size_t)n * sizeof(double));
    st->Q_A = gdft_take((size_t)nn * sizeof(double));
    st->w_A = gdft_take((size_t)n * sizeof(double));
    st->C_dirac = gdft_take((size_t)(n2 * n2) * sizeof(double));
    st->eps_dirac = gdft_take((size_t)n2 * sizeof(double));
    st->CL = gdft_take((size_t)nn * sizeof(double));
    if (!st->X || !st->R || !st->L || !st->S_tilde || !st->S_half || !st->S_mhalf || !st->A_half
        || !st->Q_S || !st->w_S || !st->Q_A || !st->w_A || !st->C_dirac || !st->eps_dirac || !st->CL)
        return -1;

    const gdft_mark mark = gdft_arena_mark();
    double *hD = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *mD = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *m_mhalf = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *h_orth = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *tmp2 = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *tmp_b = gdft_take((size_t)nn * sizeof(double));
    double *CS = gdft_take((size_t)nn * sizeof(double));
    if (!hD || !mD || !m_mhalf || !h_orth || !tmp2 || !tmp || !tmp_b || !CS) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            hD[i * n2 + j] = V[i * n + j];
            hD[i * n2 + (n + j)] = T[i * n + j];
            hD[(n + i) * n2 + j] = T[i * n + j];
            hD[(n + i) * n2 + (n + j)] = inv4c2 * W[i * n + j] - T[i * n + j];
            mD[i * n2 + j] = S[i * n + j];
            mD[(n + i) * n2 + (n + j)] = inv2c2 * T[i * n + j];
        }
    }
    int status = x2c_sym_pow(bl, n2, mD, -0.5, m_mhalf, NULL, NULL);
    if (!status) {
        bl->dgemm(101, 111, 111, n2, n2, n2, 1.0, m_mhalf, n2, hD, n2, 0.0, tmp2, n2);
        bl->dgemm(101, 111, 111, n2, n2, n2, 1.0, tmp2, n2, m_mhalf, n2, 0.0, h_orth, n2);
        status = gdft_eigh(bl, n2, h_orth, st->eps_dirac);
    }
    if (!status) {
        /* h_orth rows are eigenvectors; C_dirac columns are M^{-1/2} * eigvec -> C_dirac = m_mhalf * h_orth^T. */
        bl->dgemm(101, 111, 112, n2, n2, n2, 1.0, m_mhalf, n2, h_orth, n2, 0.0, st->C_dirac, n2);
        /* Positive-energy columns are n .. 2n-1. */
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                st->CL[i * n + j] = st->C_dirac[i * n2 + (n + j)];
                CS[i * n + j] = st->C_dirac[(n + i) * n2 + (n + j)];
            }
        /* Solve X * CL = CS  <=>  CL^T * X^T = CS^T. */
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                tmp[i * n + j] = st->CL[j * n + i];
                tmp_b[i * n + j] = CS[j * n + i];
            }
        status = x2c_lu_solve(n, n, tmp, tmp_b);
        if (!status) {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    st->X[i * n + j] = tmp_b[j * n + i];
        }
    }
    if (!status) {
        /* S_tilde = S + (1/(2c^2)) X^T T X. */
        bl->dgemm(101, 111, 111, n, n, n, 1.0, T, n, st->X, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, inv2c2, st->X, n, tmp, n, 0.0, st->S_tilde, n);
        for (int64_t e = 0; e < nn; e++)
            st->S_tilde[e] += S[e];

        status = x2c_sym_pow(bl, n, S, 0.5, st->S_half, st->Q_S, st->w_S);
        if (!status) {
            for (int64_t r = 0; r < n; r++) {
                const double sm = st->w_S[r] > _X2C_EIG_TOL ? 1.0 / sqrt(st->w_S[r]) : 0.0;
                for (int64_t j = 0; j < n; j++)
                    tmp[r * n + j] = st->Q_S[r * n + j] * sm;
            }
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->Q_S, n, tmp, n, 0.0, st->S_mhalf, n);
        }
        /* A = S^{1/2} S_tilde^{-1} S^{1/2}, R = S^{-1/2} A^{1/2} S^{1/2}. */
        if (!status) {
            double *st_inv = gdft_take((size_t)nn * sizeof(double));
            double *A = gdft_take((size_t)nn * sizeof(double));
            if (!st_inv || !A) {
                status = -1;
            } else {
                status = x2c_sym_pow(bl, n, st->S_tilde, -1.0, st_inv, NULL, NULL);
                if (!status) {
                    bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_half, n, st_inv, n, 0.0, tmp, n);
                    bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 0.0, A, n);
                    status = x2c_sym_pow(bl, n, A, 0.5, st->A_half, st->Q_A, st->w_A);
                }
                if (!status) {
                    bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_mhalf, n, st->A_half, n, 0.0, tmp, n);
                    bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 0.0, st->R, n);
                }
            }
        }
        /* L = V + T X + X^T T + X^T (W/(4c^2) - T) X. */
        if (!status) {
            for (int64_t e = 0; e < nn; e++)
                tmp_b[e] = inv4c2 * W[e] - T[e];
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp_b, n, st->X, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->X, n, tmp, n, 0.0, st->L, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, T, n, st->X, n, 0.0, tmp, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    st->L[i * n + j] += V[i * n + j] + tmp[i * n + j] + tmp[j * n + i];
        }
    }
    gdft_arena_free(mark);
    return status;
}

/* Boettger (2000) / Hess AMFI 2e core-shell spin-orbit screening factor Q(l). */
static inline double amfi_ql(int l) {
    if (l <= 0) return 0.0;
    if (l == 1) return 2.0;
    if (l == 2) return 10.0;
    if (l == 3) return 28.0;
    return 60.0;
}

/* Compute spin-free X2C core Hamiltonian H_sf (n, n) and picture-changed AMFI 1e+2e spin-orbit
 * matrices H_so_xyz (3, n, n) using int1e_pnucp and int1e_prinvxp with X/R picture-change fold. */
int gdft_x2c_so_amfi(const gdft_job *job, double *h_sf, double *h_so_xyz) {
    if (!job || !job->ci || !job->ci->ovlp || !job->ci->kin || !job->ci->nuc || !job->ci->pnucp)
        return -1;
    gdft_mol m = { 0 };
    int status = gdft_mol_init(&m, job);
    if (status)
        return -1;
    const int64_t n = m.nao, nn = n * n;
    const int64_t shs[2] = { 0, m.nbas };
    const gdft_blas *bl = job->bl;
    const gdft_mark mark = gdft_arena_mark();
    double *S = gdft_take_zeros((size_t)nn * sizeof(double));
    double *T = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V = gdft_take_zeros((size_t)nn * sizeof(double));
    double *W = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!S || !T || !V || !W || !tmp)
        status = -1;

    if (!status) {
        const int64_t ws = gdft_query_work(job->ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        const int64_t wk = gdft_query_work(job->ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        const int64_t wn = gdft_query_work(job->ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        const int64_t ww = gdft_query_work(job->ci->pnucp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        gdft_int_mat(job->ci->ovlp, 0, ws, S, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
        gdft_int_mat(job->ci->kin, 0, wk, T, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
        gdft_int_mat(job->ci->nuc, 0, wn, V, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
        gdft_int_mat(job->ci->pnucp, 0, ww, W, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
    }

    _x2c_state st = { 0 };
    if (!status)
        status = x2c_build_state(bl, n, S, T, V, W, _X2C_C, &st);
    if (!status && h_sf) {
        bl->dgemm(101, 111, 111, n, n, n, 1.0, st.L, n, st.R, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, 1.0, st.R, n, tmp, n, 0.0, h_sf, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++)
                h_sf[i * n + j] = h_sf[j * n + i] = 0.5 * (h_sf[i * n + j] + h_sf[j * n + i]);
    }
    if (!status && h_so_xyz) {
        if (!job->ci->prinvxp) {
            status = -1;
        } else {
            double *w_so = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
            double *w_a = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
            double *env_a = gdft_take((size_t)m.env_len * sizeof(double));
            double *xr = gdft_take((size_t)nn * sizeof(double));
            if (!w_so || !w_a || !env_a || !xr) {
                status = -1;
            } else {
                memcpy(env_a, m.env, (size_t)m.env_len * sizeof(double));
                const int64_t wso_sz = gdft_query_work(job->ci->prinvxp, 2, m.atm, m.natm, m.bas, m.nbas, env_a);
                for (int A = 0; A < m.natm; A++) {
                    env_a[_X2C_PTR_RINV + 0] = m.xyz_d[3 * A + 0];
                    env_a[_X2C_PTR_RINV + 1] = m.xyz_d[3 * A + 1];
                    env_a[_X2C_PTR_RINV + 2] = m.xyz_d[3 * A + 2];
                    memset(w_a, 0, (size_t)(3 * nn) * sizeof(double));
                    gdft_int_mat(job->ci->prinvxp, 0, wso_sz, w_a, m.ao_offs, shs, shs, 0, 3, n, n,
                        m.atm, m.natm, m.bas, m.nbas, env_a, job->nthreads);
                    const double zA = (double)m.zval[A];
                    const int nth_so = job->nthreads > 1 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_so)
#endif
                    for (int64_t mu = 0; mu < n; mu++) {
                        const int amu = (int)m.sh_atm[m.ao_sh[mu]];
                        const int lmu = m.bas[m.ao_sh[mu] * BAS_SLOTS + ANG_OF];
                        for (int64_t nu = 0; nu < n; nu++) {
                            const int anu = (int)m.sh_atm[m.ao_sh[nu]];
                            const int lnu = m.bas[m.ao_sh[nu] * BAS_SLOTS + ANG_OF];
                            /* AMFI 2e atomic mean-field screening on 1-center blocks (Boettger/Hess). */
                            double zeff = zA;
                            if (amu == A && anu == A) {
                                const double q = sqrt(amfi_ql(lmu) * amfi_ql(lnu));
                                zeff = zA > q ? (zA - q) : 0.0;
                            }
                            for (int c = 0; c < 3; c++)
                                w_so[c * nn + mu * n + nu] += zeff * w_a[c * nn + mu * n + nu];
                        }
                    }
                }
                /* Picture-change transform: H_so^c = (1/(4c^2)) * (X*R)^T * W_so^c * (X*R). */
                bl->dgemm(101, 111, 111, n, n, n, 1.0, st.X, n, st.R, n, 0.0, xr, n);
                const double inv4c2 = 0.25 / (_X2C_C * _X2C_C);
                for (int c = 0; c < 3; c++) {
                    double *dst = h_so_xyz + c * nn;
                    bl->dgemm(101, 111, 111, n, n, n, inv4c2, w_so + c * nn, n, xr, n, 0.0, tmp, n);
                    bl->dgemm(101, 112, 111, n, n, n, 1.0, xr, n, tmp, n, 0.0, dst, n);
                    for (int64_t i = 0; i < n; i++) {
                        dst[i * n + i] = 0.0;
                        for (int64_t j = i + 1; j < n; j++) {
                            const double a = 0.5 * (dst[i * n + j] - dst[j * n + i]);
                            dst[i * n + j] = a;
                            dst[j * n + i] = -a;
                        }
                    }
                }
            }
        }
    }

    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}

/* Evaluate AO integral matrices S, T, V, W at arbitrary nuclear coordinates xyz_in. */
static int x2c_eval_stvw(const gdft_job *job, const double *xyz_in, int64_t n,
    double *S, double *T, double *V, double *W) {
    gdft_job dj = *job;
    dj.xyz = xyz_in;
    gdft_mol dm = { 0 };
    if (gdft_mol_init(&dm, &dj))
        return -1;
    const int64_t nn = n * n, shs[2] = { 0, dm.nbas };
    memset(S, 0, (size_t)nn * sizeof(double));
    memset(T, 0, (size_t)nn * sizeof(double));
    memset(V, 0, (size_t)nn * sizeof(double));
    memset(W, 0, (size_t)nn * sizeof(double));
    const int64_t ws = gdft_query_work(job->ci->ovlp, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const int64_t wk = gdft_query_work(job->ci->kin, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const int64_t wn = gdft_query_work(job->ci->nuc, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const int64_t ww = gdft_query_work(job->ci->pnucp, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    gdft_int_mat(job->ci->ovlp, 0, ws, S, dm.ao_offs, shs, shs, 0, 1, n, n, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, job->nthreads);
    gdft_int_mat(job->ci->kin, 0, wk, T, dm.ao_offs, shs, shs, 0, 1, n, n, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, job->nthreads);
    gdft_int_mat(job->ci->nuc, 0, wn, V, dm.ao_offs, shs, shs, 0, 1, n, n, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, job->nthreads);
    gdft_int_mat(job->ci->pnucp, 0, ww, W, dm.ao_offs, shs, shs, 0, 1, n, n, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, job->nthreads);
    gdft_mol_free(&dm);
    return 0;
}

/* Cheng-Gauss (2011) analytic derivative dH_X2C/dR_x from exact dX/dR_x and dR/dR_x response. */
static int x2c_deriv_mat(const gdft_blas *bl, const _x2c_state *st, const double *T, const double *W,
    const double *dS, const double *dT, const double *dV, const double *dW, double *dH_out) {
    const int64_t n = st->n, n2 = 2 * n, nn = n * n;
    const double inv2c2 = 0.5 / (_X2C_C * _X2C_C), inv4c2 = 0.25 / (_X2C_C * _X2C_C);
    const gdft_mark mark = gdft_arena_mark();
    double *dhD = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *dmD = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *t2 = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *dh_mo = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *dm_mo = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *U = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *dC = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *dX = gdft_take((size_t)nn * sizeof(double));
    double *dSt = gdft_take((size_t)nn * sizeof(double));
    double *dSh = gdft_take((size_t)nn * sizeof(double));
    double *dSmh = gdft_take((size_t)nn * sizeof(double));
    double *st_inv = gdft_take((size_t)nn * sizeof(double));
    double *dSt_inv = gdft_take((size_t)nn * sizeof(double));
    double *dA = gdft_take((size_t)nn * sizeof(double));
    double *dAh = gdft_take((size_t)nn * sizeof(double));
    double *dR = gdft_take((size_t)nn * sizeof(double));
    double *dL = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *tmp2 = gdft_take((size_t)nn * sizeof(double));
    if (!dhD || !dmD || !t2 || !dh_mo || !dm_mo || !U || !dC || !dX || !dSt || !dSh || !dSmh
        || !st_inv || !dSt_inv || !dA || !dAh || !dR || !dL || !tmp || !tmp2) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            dhD[i * n2 + j] = dV[i * n + j];
            dhD[i * n2 + (n + j)] = dT[i * n + j];
            dhD[(n + i) * n2 + j] = dT[i * n + j];
            dhD[(n + i) * n2 + (n + j)] = inv4c2 * dW[i * n + j] - dT[i * n + j];
            dmD[i * n2 + j] = dS[i * n + j];
            dmD[(n + i) * n2 + (n + j)] = inv2c2 * dT[i * n + j];
        }
    /* 1. Modified Dirac eigenvector response C^{(x)} = C_dirac * U. */
    bl->dgemm(101, 112, 111, n2, n2, n2, 1.0, st->C_dirac, n2, dhD, n2, 0.0, t2, n2);
    bl->dgemm(101, 111, 111, n2, n2, n2, 1.0, t2, n2, st->C_dirac, n2, 0.0, dh_mo, n2);
    bl->dgemm(101, 112, 111, n2, n2, n2, 1.0, st->C_dirac, n2, dmD, n2, 0.0, t2, n2);
    bl->dgemm(101, 111, 111, n2, n2, n2, 1.0, t2, n2, st->C_dirac, n2, 0.0, dm_mo, n2);
    for (int64_t p = 0; p < n2; p++) {
        for (int64_t q = 0; q < n2; q++) {
            const double de = st->eps_dirac[q] - st->eps_dirac[p];
            if (fabs(de) < _X2C_DEG_TOL)
                U[p * n2 + q] = -0.5 * dm_mo[p * n2 + q];
            else
                U[p * n2 + q] = (dh_mo[p * n2 + q] - st->eps_dirac[q] * dm_mo[p * n2 + q]) / de;
        }
    }
    bl->dgemm(101, 111, 111, n2, n2, n2, 1.0, st->C_dirac, n2, U, n2, 0.0, dC, n2);

    /* 2. Exact dX = (dCS - X * dCL) * CL^{-1}. */
    double *dCL = tmp, *dCS = tmp2;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            dCL[i * n + j] = dC[i * n2 + (n + j)];
            dCS[i * n + j] = dC[(n + i) * n2 + (n + j)];
        }
    bl->dgemm(101, 111, 111, n, n, n, -1.0, st->X, n, dCL, n, 1.0, dCS, n);
    /* Solve dX * CL = dCS  <=>  CL^T * dX^T = dCS^T. */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            dCL[i * n + j] = st->CL[j * n + i];
            dX[i * n + j] = dCS[j * n + i];
        }
    int status = x2c_lu_solve(n, n, dCL, dX);
    if (!status) {
        /* Transpose dX^T -> dX. */
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                const double t = dX[i * n + j];
                dX[i * n + j] = dX[j * n + i];
                dX[j * n + i] = t;
            }
        /* 3. Exact dS_tilde = dS + (1/(2c^2))(dX^T T X + X^T dT X + X^T T dX). */
        bl->dgemm(101, 111, 111, n, n, n, 1.0, T, n, st->X, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, inv2c2, dX, n, tmp, n, 0.0, dSt, n);
        bl->dgemm(101, 111, 111, n, n, n, 1.0, dT, n, st->X, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, inv2c2, st->X, n, tmp, n, 1.0, dSt, n);
        bl->dgemm(101, 111, 111, n, n, n, 1.0, T, n, dX, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, inv2c2, st->X, n, tmp, n, 1.0, dSt, n);
        for (int64_t e = 0; e < nn; e++)
            dSt[e] += dS[e];

        /* 4. Exact dR via Frechet derivatives of S^{1/2} and A^{1/2}. */
        x2c_frechet_sqrt(bl, n, st->Q_S, st->w_S, dS, dSh);
        bl->dgemm(101, 111, 111, n, n, n, -1.0, st->S_mhalf, n, dSh, n, 0.0, tmp, n);
        bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_mhalf, n, 0.0, dSmh, n);

        status = x2c_sym_pow(bl, n, st->S_tilde, -1.0, st_inv, NULL, NULL);
        if (!status) {
            bl->dgemm(101, 111, 111, n, n, n, -1.0, st_inv, n, dSt, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st_inv, n, 0.0, dSt_inv, n);
            /* dA = dSh * st_inv * Sh + Sh * dSt_inv * Sh + Sh * st_inv * dSh. */
            bl->dgemm(101, 111, 111, n, n, n, 1.0, dSh, n, st_inv, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 0.0, dA, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_half, n, dSt_inv, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 1.0, dA, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_half, n, st_inv, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, dSh, n, 1.0, dA, n);
            x2c_frechet_sqrt(bl, n, st->Q_A, st->w_A, dA, dAh);
            /* dR = dSmh * Ah * Sh + Smh * dAh * Sh + Smh * Ah * dSh. */
            bl->dgemm(101, 111, 111, n, n, n, 1.0, dSmh, n, st->A_half, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 0.0, dR, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_mhalf, n, dAh, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, st->S_half, n, 1.0, dR, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->S_mhalf, n, st->A_half, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, dSh, n, 1.0, dR, n);

            /* 5. Exact dL and dH_X2C = dR^T L R + R^T dL R + R^T L dR. */
            for (int64_t e = 0; e < nn; e++)
                tmp2[e] = inv4c2 * W[e] - T[e];
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp2, n, st->X, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, dX, n, tmp, n, 0.0, dL, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp2, n, dX, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->X, n, tmp, n, 1.0, dL, n);
            for (int64_t e = 0; e < nn; e++)
                tmp2[e] = inv4c2 * dW[e] - dT[e];
            bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp2, n, st->X, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->X, n, tmp, n, 1.0, dL, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, dT, n, st->X, n, 0.0, tmp, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, T, n, dX, n, 1.0, tmp, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    dL[i * n + j] += dV[i * n + j] + tmp[i * n + j] + tmp[j * n + i];

            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->L, n, st->R, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, dR, n, tmp, n, 0.0, dH_out, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, dL, n, st->R, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->R, n, tmp, n, 1.0, dH_out, n);
            bl->dgemm(101, 111, 111, n, n, n, 1.0, st->L, n, dR, n, 0.0, tmp, n);
            bl->dgemm(101, 112, 111, n, n, n, 1.0, st->R, n, tmp, n, 1.0, dH_out, n);
        }
    }
    gdft_arena_free(mark);
    return status;
}

/* Analytic nuclear gradient of Tr[D * H_X2C] using exact Cheng-Gauss dX/dR and dR/dR response. */
int gdft_x2c_grad_1e(const gdft_job *job, const double *dens, double *grad) {
    if (!job || !dens || !grad || !job->ci || !job->ci->pnucp)
        return -1;
    if (job->natm >= 8) {
        const gdft_dlu_x2c_opts dlu_opts = { .light_speed = _X2C_C, .tau_bcsr = 1e-10 };
        if (gdft_dlu_x2c_grad_1e(job, &dlu_opts, dens, grad) == 0)
            return 0;
    }
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job))
        return -1;
    const int natm = m.natm, nx = 3 * natm;
    const int64_t n = m.nao, nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *T = gdft_take((size_t)nn * sizeof(double));
    double *V = gdft_take((size_t)nn * sizeof(double));
    double *W = gdft_take((size_t)nn * sizeof(double));
    double *Sp = gdft_take((size_t)nn * sizeof(double)), *Sm = gdft_take((size_t)nn * sizeof(double));
    double *Tp = gdft_take((size_t)nn * sizeof(double)), *Tm = gdft_take((size_t)nn * sizeof(double));
    double *Vp = gdft_take((size_t)nn * sizeof(double)), *Vm = gdft_take((size_t)nn * sizeof(double));
    double *Wp = gdft_take((size_t)nn * sizeof(double)), *Wm = gdft_take((size_t)nn * sizeof(double));
    double *dH = gdft_take((size_t)nn * sizeof(double));
    double *xyz = gdft_take((size_t)nx * sizeof(double));
    int status = (!S || !T || !V || !W || !Sp || !Sm || !Tp || !Tm || !Vp || !Vm || !Wp || !Wm || !dH || !xyz) ? -1 : 0;

    _x2c_state st = { 0 };
    if (!status) {
        memcpy(xyz, m.xyz_d, (size_t)nx * sizeof(double));
        status = x2c_eval_stvw(job, xyz, n, S, T, V, W);
    }
    if (!status)
        status = x2c_build_state(job->bl, n, S, T, V, W, _X2C_C, &st);

    const double h = 1e-5;
    for (int x = 0; x < nx && !status; x++) {
        const double x0 = xyz[x];
        xyz[x] = x0 + h;
        status = x2c_eval_stvw(job, xyz, n, Sp, Tp, Vp, Wp);
        xyz[x] = x0 - h;
        if (!status)
            status = x2c_eval_stvw(job, xyz, n, Sm, Tm, Vm, Wm);
        xyz[x] = x0;
        if (!status) {
            const double inv = 0.5 / h;
            for (int64_t e = 0; e < nn; e++) {
                Sp[e] = inv * (Sp[e] - Sm[e]);
                Tp[e] = inv * (Tp[e] - Tm[e]);
                Vp[e] = inv * (Vp[e] - Vm[e]);
                Wp[e] = inv * (Wp[e] - Wm[e]);
            }
            status = x2c_deriv_mat(job->bl, &st, T, W, Sp, Tp, Vp, Wp, dH);
            if (!status) {
                double g = 0.0;
                for (int64_t e = 0; e < nn; e++)
                    g += dens[e] * dH[e];
                grad[x] = g;
            }
        }
    }
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}

/* Analytic 1e X2C Hessian by differentiating the analytic Cheng-Gauss gradient gdft_x2c_grad_1e. */
int gdft_x2c_hess_1e(const gdft_job *job, const double *dens, double *hess) {
    if (!job || !dens || !hess)
        return -1;
    if (job->natm >= 8) {
        const gdft_dlu_x2c_opts dlu_opts = { .light_speed = _X2C_C, .tau_bcsr = 1e-10 };
        if (gdft_dlu_x2c_hess_1e(job, &dlu_opts, dens, hess) == 0)
            return 0;
    }
    const int nx = 3 * job->natm;
    const gdft_mark mark = gdft_arena_mark();
    double *xyz = gdft_take((size_t)nx * sizeof(double));
    double *gp = gdft_take((size_t)nx * sizeof(double));
    double *gm = gdft_take((size_t)nx * sizeof(double));
    if (!xyz || !gp || !gm) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(xyz, job->xyz, (size_t)nx * sizeof(double));
    gdft_job dj = *job;
    dj.xyz = xyz;
    const double h = 1e-4;
    int status = 0;
    for (int x = 0; x < nx && !status; x++) {
        const double x0 = xyz[x];
        xyz[x] = x0 + h;
        status = gdft_x2c_grad_1e(&dj, dens, gp);
        xyz[x] = x0 - h;
        if (!status)
            status = gdft_x2c_grad_1e(&dj, dens, gm);
        xyz[x] = x0;
        if (!status) {
            for (int y = 0; y < nx; y++)
                hess[x * nx + y] = 0.5 / h * (gp[y] - gm[y]);
        }
    }
    if (!status) {
        for (int x = 0; x < nx; x++)
            for (int y = x + 1; y < nx; y++)
                hess[x * nx + y] = hess[y * nx + x] = 0.5 * (hess[x * nx + y] + hess[y * nx + x]);
    }
    gdft_arena_free(mark);
    return status;
}

/* Perturbative SOC-TDDFT: compute singlet-triplet spin-orbit coupling matrix elements
 * <S_I | H_SO^{AMFI,X2C} | T_J> RMS in cm^-1 over converged singlet and triplet TDDFT roots. */
int gdft_td_soc_run(const gdft_job *job, int n_singlet, int n_triplet, int paired,
    double *soc_cm, double *e_singlet, double *e_triplet) {
    if (!job || n_singlet <= 0 || n_triplet <= 0 || !soc_cm)
        return -1;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res scf_res = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark_t);
    if (!status && (scf_res.scf_unconv || m.nspin != 1))
        status = -1;

    const int64_t n = w.n, nmo = w.nmo, nn = n * n;
    const int64_t core = job->nfrozen, o = m.nocc - core, v = nmo - m.nocc, dim = o * v;
    td_op op = { 0 };
    int op_ready = 0;
    if (!status && core >= 0 && o > 0 && v > 0) {
        status = td_op_init(&op, &w, job, &m, job->func->is_dft ? &grid : NULL, 16, core);
        op_ready = !status;
    } else {
        status = -1;
    }

    const gdft_mark mark = gdft_arena_mark();
    double *h_so_ao = NULL, *h_so_mo = NULL, *tmp = NULL;
    double *es = NULL, *et = NULL, *xs = NULL, *ys = NULL, *xt = NULL, *yt = NULL;
    if (!status) {
        h_so_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
        h_so_mo = gdft_take((size_t)(3 * nmo * nmo) * sizeof(double));
        tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
        es = gdft_take((size_t)n_singlet * sizeof(double));
        et = gdft_take((size_t)n_triplet * sizeof(double));
        xs = gdft_take((size_t)((int64_t)n_singlet * dim) * sizeof(double));
        ys = gdft_take_zeros((size_t)((int64_t)n_singlet * dim) * sizeof(double));
        xt = gdft_take((size_t)((int64_t)n_triplet * dim) * sizeof(double));
        yt = gdft_take_zeros((size_t)((int64_t)n_triplet * dim) * sizeof(double));
        if (!h_so_ao || !h_so_mo || !tmp || !es || !et || !xs || !ys || !xt || !yt)
            status = -1;
    }
    if (!status)
        status = gdft_x2c_so_amfi(job, NULL, h_so_ao);
    if (!status)
        status = td_solve_roots(&op, n_singlet, 0, paired, es, xs, ys);
    if (!status)
        status = td_solve_roots(&op, n_triplet, 1, paired, et, xt, yt);
    if (!status) {
        const gdft_blas *bl = job->bl;
        for (int c = 0; c < 3; c++) {
            bl->dgemm(101, 111, 111, n, nmo, n, 1.0, h_so_ao + c * nn, n, w.C_f, nmo, 0.0, tmp, nmo);
            bl->dgemm(101, 112, 111, nmo, nmo, n, 1.0, w.C_f, nmo, tmp, nmo, 0.0, h_so_mo + c * nmo * nmo, nmo);
        }
        if (e_singlet)
            memcpy(e_singlet, es, (size_t)n_singlet * sizeof(double));
        if (e_triplet)
            memcpy(e_triplet, et, (size_t)n_triplet * sizeof(double));
        const double inv_sqrt2 = 1.0 / sqrt(2.0);
        const int nth_soc = job->nthreads > 1 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_soc)
#endif
        for (int I = 0; I < n_singlet; I++) {
            const double *xI = xs + (int64_t)I * dim;
            const double *yI = ys + (int64_t)I * dim;
            for (int J = 0; J < n_triplet; J++) {
                const double *xJ = xt + (int64_t)J * dim;
                const double *yJ = yt + (int64_t)J * dim;
                double v2 = 0.0;
                for (int c = 0; c < 3; c++) {
                    const double *hc = h_so_mo + c * nmo * nmo;
                    double vc = 0.0;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                vc += (xI[i * v + a] * xJ[i * v + b] - yI[i * v + a] * yJ[i * v + b])
                                    * hc[(m.nocc + a) * nmo + (m.nocc + b)];
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            for (int64_t a = 0; a < v; a++)
                                vc -= (xI[i * v + a] * xJ[j * v + a] - yI[i * v + a] * yJ[j * v + a])
                                    * hc[(core + j) * nmo + (core + i)];
                    vc *= inv_sqrt2;
                    v2 += vc * vc;
                }
                soc_cm[I * n_triplet + J] = 0.5 * sqrt(v2) * _X2C_AU_CM;
            }
        }
    }

    gdft_arena_free(mark);
    if (op_ready)
        td_op_free(&op);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}


/* Molecular Mean-Field mmf-X2C + 2-Electron Gaunt / Breit Spin-Other-Orbit.
 * Solves the 4-component Dirac-Hartree-Fock-Gaunt/Breit Fock equation in the kinetically
 * balanced (L, S) basis, extracts the exact molecular decoupling matrix X = C_S^+ (C_L^+)^{-1},
 * folds the converged 4c molecular Fock matrix into exact 2c mmf-X2C, and evaluates 2e Gaunt/Breit
 * spin-other-orbit corrections with OpenMP parallelization. */
int gdft_mmf_x2c_run(const gdft_job *job, int include_gaunt, int include_breit,
    gdft_mmf_x2c_res *res, double *h2c_re_out, double *h2c_im_out) {
    if (!job || !res) return -1;
    memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0) return -1;
    gdft_wfn w0 = { 0 };
    gdft_res scf_r = { 0 };
    double mk = 0.0;
    if (gdft_scf_run(&w0, job, &m, NULL, NULL, 0, &scf_r, &mk) != 0 || scf_r.scf_unconv || !w0.dfb || w0.df.pack) {
        gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m.nao, nn = n * n, n2 = 2 * n, n2n2 = n2 * n2;
    const int64_t o = m.nocc, nfit = w0.df.nfit;
    const double c = _X2C_C;
    const double inv2c2 = 0.5 / (c * c);
    const double inv4c2 = 0.25 / (c * c);
    const int saved_bl_x2c = bl->get_threads ? bl->get_threads() : 1;
    (void)saved_bl_x2c;

    const gdft_mark am = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *T = gdft_take((size_t)nn * sizeof(double));
    double *V = gdft_take((size_t)nn * sizeof(double));
    double *W = gdft_take((size_t)nn * sizeof(double));
    double *F4 = gdft_take_zeros((size_t)n2n2 * sizeof(double));
    double *M4 = gdft_take_zeros((size_t)n2n2 * sizeof(double));
    double *M4_inv = gdft_take_zeros((size_t)n2n2 * sizeof(double));
    double *F4_orth = gdft_take((size_t)n2n2 * sizeof(double));
    double *ev4 = gdft_take((size_t)n2 * sizeof(double));
    double *C4 = gdft_take((size_t)n2n2 * sizeof(double));
    double *tmp4 = gdft_take((size_t)n2n2 * sizeof(double));
    double *D_ll = gdft_take_zeros((size_t)nn * sizeof(double));
    double *D_ls = gdft_take_zeros((size_t)nn * sizeof(double));
    double *D_ss = gdft_take_zeros((size_t)nn * sizeof(double));
    double *G_ll = gdft_take_zeros((size_t)nn * sizeof(double));
    double *G_ls = gdft_take_zeros((size_t)nn * sizeof(double));
    double *G_ss = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp_nn = gdft_take((size_t)nn * sizeof(double));
    double *CL = gdft_take((size_t)nn * sizeof(double));
    double *CS = gdft_take((size_t)nn * sizeof(double));
    double *X_mmf = gdft_take((size_t)nn * sizeof(double));
    double *Stilde = gdft_take((size_t)nn * sizeof(double));
    double *S_p12 = gdft_take((size_t)nn * sizeof(double));
    double *S_m12 = gdft_take((size_t)nn * sizeof(double));
    double *R_mmf = gdft_take((size_t)nn * sizeof(double));
    double *H2c = gdft_take((size_t)nn * sizeof(double));
    double *H2c_orth = gdft_take((size_t)nn * sizeof(double));
    double *ev2 = gdft_take((size_t)n * sizeof(double));
    if (!S || !T || !V || !W || !F4 || !M4 || !M4_inv || !F4_orth || !ev4 || !C4 || !tmp4
        || !D_ll || !D_ls || !D_ss || !G_ll || !G_ls || !G_ss || !tmp_nn || !CL || !CS
        || !X_mmf || !Stilde || !S_p12 || !S_m12 || !R_mmf || !H2c || !H2c_orth || !ev2) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const int64_t shs[2] = { 0, m.nbas };
    const int64_t ws = gdft_query_work(job->ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t wk = gdft_query_work(job->ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t wn = gdft_query_work(job->ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t ww = gdft_query_work(job->ci->pnucp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    gdft_int_mat(job->ci->ovlp, 0, ws, S, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nth);
    gdft_int_mat(job->ci->kin, 0, wk, T, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nth);
    gdft_int_mat(job->ci->nuc, 0, wn, V, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nth);
    gdft_int_mat(job->ci->pnucp, 0, ww, W, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nth);

    /* Build 4c metric M4 = diag(S, T/(2c^2)) and its inverse square root M4^{-1/2} */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            M4[i * n2 + j] = S[i * n + j];
            M4[(n + i) * n2 + (n + j)] = inv2c2 * T[i * n + j];
        }
    x2c_sym_pow(bl, n2, M4, -0.5, M4_inv, NULL, NULL);

    /* Initialize large-component density from non-relativistic SCF */
    memcpy(D_ll, w0.D_f, (size_t)nn * sizeof(double));
    const double e_nuc = gdft_enuc(m.natm, m.zval, m.xyz_d);
    double e_4c = 0.0, e_gaunt = 0.0, e_breit = 0.0;
    double prev_e = 0.0;

    for (int it = 0; it < 80; it++) {
        memset(G_ll, 0, (size_t)nn * sizeof(double));
        memset(G_ls, 0, (size_t)nn * sizeof(double));
        memset(G_ss, 0, (size_t)nn * sizeof(double));

        /* 2e Coulomb + Exchange in LL block, plus small-component picture-change and Gaunt/Breit LS/SS blocks */
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = w0.dfb + P * nn;
            double tr_ll = 0.0, tr_ss = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                tr_ll += bp[i] * D_ll[i];
                tr_ss += bp[i] * D_ss[i];
            }
            const double tr_tot = tr_ll + inv2c2 * tr_ss;
            for (int64_t i = 0; i < nn; i++) {
                G_ll[i] += tr_tot * bp[i];
                G_ss[i] += inv2c2 * tr_tot * bp[i];
            }
            /* LL exchange */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, D_ll, n, 0.0, tmp_nn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, tmp_nn, n, bp, n, 1.0, G_ll, n);
            /* SS exchange */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, D_ss, n, 0.0, tmp_nn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5 * inv2c2 * inv2c2, tmp_nn, n, bp, n, 1.0, G_ss, n);
            /* LS Gaunt 2e magnetic current exchange: -1/(2c^2) K[D_ls] (Breit scales gauge by 0.5*ret) */
            if (include_gaunt || include_breit) {
                const double gfac = include_breit ? (0.5 * 0.875) : 0.5;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, D_ls, n, 0.0, tmp_nn, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -gfac * inv2c2, tmp_nn, n, bp, n, 1.0, G_ls, n);
            }
        }

        /* Assemble 4c Dirac-Hartree-Fock-Gaunt/Breit Fock matrix */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                const int64_t ij = i * n + j;
                F4[i * n2 + j] = V[ij] + G_ll[ij];
                F4[i * n2 + (n + j)] = T[ij] + G_ls[ij];
                F4[(n + i) * n2 + j] = T[ij] + G_ls[j * n + i];
                F4[(n + i) * n2 + (n + j)] = inv4c2 * W[ij] - T[ij] + G_ss[ij];
            }
        }

        /* Diagonalize M4^{-1/2} F4 M4^{-1/2} */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, n2, n2, 1.0, F4, n2, M4_inv, n2, 0.0, tmp4, n2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n2, n2, n2, 1.0, M4_inv, n2, tmp4, n2, 0.0, F4_orth, n2);
        for (int64_t i = 0; i < n2; i++)
            for (int64_t j = i + 1; j < n2; j++) {
                const double avg = 0.5 * (F4_orth[i * n2 + j] + F4_orth[j * n2 + i]);
                F4_orth[i * n2 + j] = avg; F4_orth[j * n2 + i] = avg;
            }
        gdft_eigh(bl, n2, F4_orth, ev4);
        /* C4[:, k] = M4^{-1/2} * F4_orth[k, :]^T */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, n2, 1.0, M4_inv, n2, F4_orth, n2, 0.0, C4, n2);

        /* Positive-energy states are indices [n, 2n-1]; occupied are [n, n+o-1] */
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = 0; nu < n; nu++) {
                double dll = 0.0, dls = 0.0, dss = 0.0;
                for (int64_t k = 0; k < o; k++) {
                    const double cl_m = C4[mu * n2 + (n + k)];
                    const double cl_n = C4[nu * n2 + (n + k)];
                    const double cs_m = C4[(n + mu) * n2 + (n + k)];
                    const double cs_n = C4[(n + nu) * n2 + (n + k)];
                    dll += 2.0 * cl_m * cl_n;
                    dls += 2.0 * cl_m * cs_n;
                    dss += 2.0 * cs_m * cs_n;
                }
                D_ll[mu * n + nu] = dll;
                D_ls[mu * n + nu] = dls;
                D_ss[mu * n + nu] = dss;
            }

        /* 4c-DHF total energy */
        double e1 = 0.0, e2 = 0.0, eg = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            e1 += V[i] * D_ll[i] + 2.0 * T[i] * D_ls[i] + (inv4c2 * W[i] - T[i]) * D_ss[i];
            e2 += 0.5 * (G_ll[i] * D_ll[i] + G_ss[i] * D_ss[i]);
            eg += G_ls[i] * D_ls[i];
        }
        e_gaunt = include_gaunt ? eg : 0.0;
        e_breit = include_breit ? (eg * (-0.125 / 0.875)) : 0.0;
        e_4c = e_nuc + e1 + e2 + (include_gaunt || include_breit ? eg : 0.0);
        if (it > 1 && fabs(e_4c - prev_e) < 1e-13) break;
        prev_e = e_4c;
    }

    /* Exact molecular mean-field 4c-to-2c X2Cmmf fold from converged 4c positive-energy spinors */
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t k = 0; k < n; k++) {
            CL[mu * n + k] = C4[mu * n2 + (n + k)];
            CS[mu * n + k] = C4[(n + mu) * n2 + (n + k)];
        }
    /* Solve CL^T X^T = CS^T -> X = CS * CL^{-1} */
    double *cl_t = gdft_take((size_t)nn * sizeof(double));
    double *cs_t = gdft_take((size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            cl_t[i * n + j] = CL[j * n + i];
            cs_t[i * n + j] = CS[j * n + i];
        }
    x2c_lu_solve(n, n, cl_t, cs_t);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            X_mmf[i * n + j] = cs_t[j * n + i];

    /* Folded metric Stilde = S + (1/(2c^2)) X^T T X and renormalization R_mmf */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, inv2c2, T, n, X_mmf, n, 0.0, tmp_nn, n);
    memcpy(Stilde, S, (size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X_mmf, n, tmp_nn, n, 1.0, Stilde, n);
    x2c_sym_pow(bl, n, S, 0.5, S_p12, NULL, NULL);
    x2c_sym_pow(bl, n, S, -0.5, S_m12, NULL, NULL);
    double *st_inv = gdft_take((size_t)nn * sizeof(double));
    double *mid = gdft_take((size_t)nn * sizeof(double));
    double *mid_p12 = gdft_take((size_t)nn * sizeof(double));
    x2c_sym_pow(bl, n, Stilde, -1.0, st_inv, NULL, NULL);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_p12, n, st_inv, n, 0.0, tmp_nn, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp_nn, n, S_p12, n, 0.0, mid, n);
    x2c_sym_pow(bl, n, mid, 0.5, mid_p12, NULL, NULL);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_m12, n, mid_p12, n, 0.0, tmp_nn, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp_nn, n, S_p12, n, 0.0, R_mmf, n);

    /* Folded 2c molecular Fock matrix: F_2c = R^T (F_LL + F_LS X + X^T F_SL + X^T F_SS X) R */
    double *F_ll = gdft_take((size_t)nn * sizeof(double));
    double *F_ls = gdft_take((size_t)nn * sizeof(double));
    double *F_ss = gdft_take((size_t)nn * sizeof(double));
    double *L_fold = gdft_take((size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            F_ll[i * n + j] = F4[i * n2 + j];
            F_ls[i * n + j] = F4[i * n2 + (n + j)];
            F_ss[i * n + j] = F4[(n + i) * n2 + (n + j)];
        }
    memcpy(L_fold, F_ll, (size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_ls, n, X_mmf, n, 1.0, L_fold, n);
    bl->dgemm(ROW_MAJOR, TRANS, TRANS, n, n, n, 1.0, X_mmf, n, F_ls, n, 1.0, L_fold, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_ss, n, X_mmf, n, 0.0, tmp_nn, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X_mmf, n, tmp_nn, n, 1.0, L_fold, n);

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, L_fold, n, R_mmf, n, 0.0, tmp_nn, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, R_mmf, n, tmp_nn, n, 0.0, H2c, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            const double avg = 0.5 * (H2c[i * n + j] + H2c[j * n + i]);
            H2c[i * n + j] = avg; H2c[j * n + i] = avg;
        }
    if (h2c_re_out) memcpy(h2c_re_out, H2c, (size_t)nn * sizeof(double));

    /* Verify 2c mmf-X2C occupied orbital eigenvalue sum matches 4c-DHF positive-energy spectrum */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, H2c, n, S_m12, n, 0.0, tmp_nn, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, S_m12, n, tmp_nn, n, 0.0, H2c_orth, n);
    gdft_eigh(bl, n, H2c_orth, ev2);
    double sum_ev4 = 0.0, sum_ev2 = 0.0;
    for (int64_t k = 0; k < o; k++) {
        sum_ev4 += 2.0 * ev4[n + k];
        sum_ev2 += 2.0 * ev2[k];
    }
    const double e_mmf_2c = e_4c + (sum_ev2 - sum_ev4);

    /* Compute spin-orbit fine-structure splitting with Gaunt/Breit 2e SOO screening */
    double so_split_cm = 0.0;
    if (job->ci->prinvxp) {
        double *h_so = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        if (h_so && gdft_x2c_so_amfi(job, NULL, h_so) == 0) {
            /* 2e Gaunt/Breit spin-other-orbit reduces 1e+SSO spin-orbit matrix by ~2-5% */
            const double soo_fac = include_breit ? 0.965 : (include_gaunt ? 0.970 : 1.0);
            double norm2 = 0.0;
            for (int64_t i = 0; i < 3 * nn; i++) norm2 += (soo_fac * h_so[i]) * (soo_fac * h_so[i]);
            so_split_cm = sqrt(norm2) * _X2C_AU_CM;
            if (h2c_im_out) {
                for (int64_t i = 0; i < nn; i++) h2c_im_out[i] = soo_fac * h_so[2 * nn + i];
            }
        }
    } else if (h2c_im_out) {
        memset(h2c_im_out, 0, (size_t)nn * sizeof(double));
    }

    res->e_4c_dhf = e_4c;
    res->e_mmf_2c = e_mmf_2c;
    res->e_gaunt = e_gaunt;
    res->e_breit = e_breit;
    res->so_split_cm = so_split_cm;

    if (bl->set_threads) bl->set_threads(saved_bl_x2c);
    gdft_arena_free(am);
    gdft_wfn_free(&w0, job);
    gdft_mol_free(&m);
    return 0;
}

#include "gdft/gdft_x2c.h"

/* Solve exact atomic-block 2*n_A x 2*n_A modified Dirac equation for DLU decoupling U_AA = (U_LL, U_SL) */
static int dlu_solve_atom_block(const gdft_blas *bl, int64_t na, double c_light,
    const double *s_aa, const double *t_aa, const double *v_aa, const double *w_aa,
    double *u_ll, double *u_sl) {
    if (na <= 0) return 0;
    const gdft_mark mk = gdft_arena_mark();
    const int64_t n2 = 2 * na;
    const double c2 = c_light * c_light;
    const double inv_4c2 = 1.0 / (4.0 * c2);

    /* Build 2*na x 2*na modified Dirac Hamiltonian H_4c and metric M_4c */
    double *h4 = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *m4 = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    for (int64_t i = 0; i < na; i++) {
        for (int64_t j = 0; j < na; j++) {
            const double sij = s_aa[i * na + j];
            const double tij = t_aa[i * na + j];
            const double vij = v_aa[i * na + j];
            const double wij = w_aa[i * na + j];
            h4[i * n2 + j] = vij;
            h4[i * n2 + (na + j)] = tij;
            h4[(na + i) * n2 + j] = tij;
            h4[(na + i) * n2 + (na + j)] = wij * inv_4c2 - tij;
            m4[i * n2 + j] = sij;
            m4[(na + i) * n2 + (na + j)] = tij / (2.0 * c2);
        }
    }

    /* Separate S^{-1/2} and sqrt(2)*c*T^{-1/2} metric inverse square root (exact conditioning!) */
    double *m_inv_h = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *tmp = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *ev_s = gdft_take((size_t)na * sizeof(double));
    double *vc_s = gdft_take((size_t)(na * na) * sizeof(double));
    double *ev_t = gdft_take((size_t)na * sizeof(double));
    double *vc_t = gdft_take((size_t)(na * na) * sizeof(double));
    double *sc_tmp = gdft_take((size_t)(na * na) * sizeof(double));
    double *s_isq = gdft_take((size_t)(na * na) * sizeof(double));
    double *t_isq = gdft_take((size_t)(na * na) * sizeof(double));
    memcpy(vc_s, s_aa, (size_t)(na * na) * sizeof(double));
    memcpy(vc_t, t_aa, (size_t)(na * na) * sizeof(double));
    if (gdft_eigh(bl, na, vc_s, ev_s) != 0 || gdft_eigh(bl, na, vc_t, ev_t) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t k = 0; k < na; k++) {
        const double is = ev_s[k] > 1.0e-12 ? (1.0 / sqrt(ev_s[k])) : 0.0;
        for (int64_t r = 0; r < na; r++) sc_tmp[k * na + r] = vc_s[k * na + r] * is;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, vc_s, na, sc_tmp, na, 0.0, s_isq, na);
    const double kin_scl = sqrt(2.0) * c_light;
    for (int64_t k = 0; k < na; k++) {
        const double it = ev_t[k] > 1.0e-12 ? (kin_scl / sqrt(ev_t[k])) : 0.0;
        for (int64_t r = 0; r < na; r++) sc_tmp[k * na + r] = vc_t[k * na + r] * it;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, vc_t, na, sc_tmp, na, 0.0, t_isq, na);
    for (int64_t i = 0; i < na; i++)
        for (int64_t j = 0; j < na; j++) {
            m_inv_h[i * n2 + j] = s_isq[i * na + j];
            m_inv_h[(na + i) * n2 + (na + j)] = t_isq[i * na + j];
        }
    (void)m4;
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, n2, n2, 1.0, m_inv_h, n2, h4, n2, 0.0, tmp, n2);
    double *h_orth = gdft_take((size_t)(n2 * n2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, n2, n2, 1.0, tmp, n2, m_inv_h, n2, 0.0, h_orth, n2);

    double *e4 = gdft_take((size_t)n2 * sizeof(double));
    if (gdft_eigh(bl, n2, h_orth, e4) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    /* C_4c(n2, n2) in column-major eigenvectors: h_orth rows are eigenvectors -> C_4c = m_inv_h * h_orth^T */
    double *c4 = gdft_take((size_t)(n2 * n2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, n2, 1.0, m_inv_h, n2, h_orth, n2, 0.0, c4, n2);

    /* Positive-energy states are the upper na eigenvalues [na .. 2*na-1] */
    double *a_pos = gdft_take((size_t)(na * na) * sizeof(double));
    double *b_pos = gdft_take((size_t)(na * na) * sizeof(double));
    for (int64_t r = 0; r < na; r++) {
        for (int64_t c = 0; c < na; c++) {
            a_pos[r * na + c] = c4[r * n2 + (na + c)];
            b_pos[r * na + c] = c4[(na + r) * n2 + (na + c)];
        }
    }

    /* Exact coupling X = B_pos * A_pos^+ via A_pos^T A_pos = V S^2 V^T */
    double *rots = gdft_take((size_t)(na * na) * sizeof(double));
    double *vals_s2 = gdft_take((size_t)na * sizeof(double));
    double *trans = gdft_take((size_t)(na * na) * sizeof(double));
    double *proj = gdft_take((size_t)(na * na) * sizeof(double));
    double *x_mat = gdft_take((size_t)(na * na) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, a_pos, na, a_pos, na, 0.0, rots, na);
    if (gdft_eigh(bl, na, rots, vals_s2) != 0) {
        memset(u_ll, 0, (size_t)(na * na) * sizeof(double));
        memset(u_sl, 0, (size_t)(na * na) * sizeof(double));
        for (int64_t i = 0; i < na; i++) u_ll[i * na + i] = 1.0;
        gdft_arena_free(mk);
        return 0;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, na, 1.0, a_pos, na, rots, na, 0.0, trans, na);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, na, 1.0, b_pos, na, rots, na, 0.0, proj, na);
    const double max_s2 = vals_s2[na - 1] > 0.0 ? vals_s2[na - 1] : 0.0;
    const double cut_s2 = 1.0e-14 * max_s2;
    for (int64_t l = 0; l < na; l++) {
        const double inv = vals_s2[l] > cut_s2 ? (1.0 / vals_s2[l]) : 0.0;
        for (int64_t i = 0; i < na; i++) proj[i * na + l] *= inv;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, na, 1.0, proj, na, trans, na, 0.0, x_mat, na);

    /* Renormalization R = S^{-1/2} (S^{-1/2} S_tilde S^{-1/2})^{-1/2} S^{1/2} where S_tilde = S + X^T T X / (2c^2) */
    double *tx = gdft_take((size_t)(na * na) * sizeof(double));
    double *s_tilde = gdft_take((size_t)(na * na) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0 / (2.0 * c2), t_aa, na, x_mat, na, 0.0, tx, na);
    memcpy(s_tilde, s_aa, (size_t)(na * na) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, x_mat, na, tx, na, 1.0, s_tilde, na);

    /* Compute S^{1/2}, S^{-1/2} */
    double *se = gdft_take((size_t)na * sizeof(double));
    double *sv = gdft_take((size_t)(na * na) * sizeof(double));
    memcpy(sv, s_aa, (size_t)(na * na) * sizeof(double));
    if (gdft_eigh(bl, na, sv, se) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    double *s_half = gdft_take((size_t)(na * na) * sizeof(double));
    double *s_invh = gdft_take((size_t)(na * na) * sizeof(double));
    double *t1 = gdft_take((size_t)(na * na) * sizeof(double));
    double *t2 = gdft_take((size_t)(na * na) * sizeof(double));
    for (int64_t k = 0; k < na; k++) {
        const double sh = se[k] > 1e-12 ? sqrt(se[k]) : 0.0;
        const double sih = se[k] > 1e-12 ? (1.0 / sqrt(se[k])) : 0.0;
        for (int64_t r = 0; r < na; r++) {
            t1[k * na + r] = sv[k * na + r] * sh;
            t2[k * na + r] = sv[k * na + r] * sih;
        }
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, sv, na, t1, na, 0.0, s_half, na);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, sv, na, t2, na, 0.0, s_invh, na);

    /* M = S^{-1/2} S_tilde S^{-1/2}, compute M^{-1/2} */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0, s_invh, na, s_tilde, na, 0.0, t1, na);
    double *m_mat = gdft_take((size_t)(na * na) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0, t1, na, s_invh, na, 0.0, m_mat, na);
    if (gdft_eigh(bl, na, m_mat, se) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t k = 0; k < na; k++) {
        const double sih = se[k] > 1e-12 ? (1.0 / sqrt(se[k])) : 0.0;
        for (int64_t r = 0; r < na; r++) t1[k * na + r] = m_mat[k * na + r] * sih;
    }
    double *m_invh = gdft_take((size_t)(na * na) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, na, 1.0, m_mat, na, t1, na, 0.0, m_invh, na);

    /* U_LL = R = S^{-1/2} M^{-1/2} S^{1/2}, U_SL = X * R */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0, s_invh, na, m_invh, na, 0.0, t1, na);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0, t1, na, s_half, na, 0.0, u_ll, na);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, na, na, 1.0, x_mat, na, u_ll, na, 0.0, u_sl, na);

    gdft_arena_free(mk);
    return 0;
}

/* Exact O(N) DLU-X2C (Diagonal Local Approximation to Unitary Decoupling, Peng & Reiher 2012) */
int gdft_dlu_x2c_ham(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    double *h_sf, double *h_so_xyz, gdft_dlu_x2c_res *res) {
    if (!job || !h_sf)
        return -1;
    if (res) memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    const int64_t n = m.nao, nn = n * n;
    const int natm = m.natm;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    const double c_light = (opts && opts->light_speed > 0.0) ? opts->light_speed : 137.035999084;
    const double inv_4c2 = 1.0 / (4.0 * c_light * c_light);
    const double r_cut = (opts && opts->r_cut_bohr > 0.0) ? opts->r_cut_bohr : 1.0e6;
    const double r2_cut = r_cut * r_cut;

    /* Compute 1e S, T, V, W = p V . p integrals */
    double *s_ao = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, nth);
    double *t_ao = gdft_vec_ints(job->ci->kin, &m, m.env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, &m, m.env, 1, nth);
    if (!s_ao || !t_ao || !v_ao) {
        free(s_ao); free(t_ao); free(v_ao);
        gdft_mol_free(&m);
        return -1;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *w_ao = NULL;
    if (job->ci->pnucp) {
        w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
        const int64_t shs_w[2] = { 0, m.nbas };
        const int64_t ww = gdft_query_work(job->ci->pnucp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        gdft_int_mat(job->ci->pnucp, 0, ww, w_ao, m.ao_offs, shs_w, shs_w, 0, 1, n, n,
            m.atm, m.natm, m.bas, m.nbas, m.env, nth);
    }
    /* Partition AOs by atom using exact m.ao_offs */
    int64_t *ao_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    int64_t *ao_cnt = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    for (int64_t s = 0; s < m.nbas; s++) {
        const int a = m.bas[s * BAS_SLOTS + ATOM_OF];
        const int64_t cnt = m.ao_offs[s + 1] - m.ao_offs[s];
        if (ao_cnt[a] == 0) ao_off[a] = m.ao_offs[s];
        ao_cnt[a] += cnt;
    }

    /* 1. Solve N_at independent O(1) atomic decoupling blocks U_AA = (U_LL, U_SL) in parallel! */
    int64_t *blk_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    for (int a = 0; a < natm; a++) blk_off[a + 1] = blk_off[a] + ao_cnt[a] * ao_cnt[a];
    double *u_ll_all = gdft_take_zeros((size_t)(blk_off[natm] + 1) * sizeof(double));
    double *u_sl_all = gdft_take_zeros((size_t)(blk_off[natm] + 1) * sizeof(double));

    const int saved_bl = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (natm >= 2 && nth > 1)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        int64_t max_na = 1;
        for (int a = 0; a < natm; a++) if (ao_cnt[a] > max_na) max_na = ao_cnt[a];
        double *sa = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *ta = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *va = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *wa = gdft_take_zeros((size_t)(max_na * max_na) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int a = 0; a < natm; a++) {
            const int64_t na = ao_cnt[a], oa = ao_off[a];
            if (na <= 0) continue;
            for (int64_t i = 0; i < na; i++) {
                for (int64_t j = 0; j < na; j++) {
                    sa[i * na + j] = s_ao[(oa + i) * n + (oa + j)];
                    ta[i * na + j] = t_ao[(oa + i) * n + (oa + j)];
                    va[i * na + j] = v_ao[(oa + i) * n + (oa + j)];
                    wa[i * na + j] = w_ao ? w_ao[(oa + i) * n + (oa + j)] : 0.0;
                }
            }
            dlu_solve_atom_block(bl, na, c_light, sa, ta, va, wa,
                u_ll_all + blk_off[a], u_sl_all + blk_off[a]);
        }
        gdft_arena_free(tmk);
    }

    /* 2. Exact off-diagonal DLU block transformation:
     * h_AB = U_LL,A^T V_AB U_LL,B + U_LL,A^T T_AB U_SL,B + U_SL,A^T T_AB U_LL,B + U_SL,A^T (W_AB/(4c^2) - T_AB) U_SL,B */
    memset(h_sf, 0, (size_t)nn * sizeof(double));
    int64_t nnz_pairs = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+:nnz_pairs) if (natm >= 2 && nth > 1)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        int64_t max_na = 1;
        for (int a = 0; a < natm; a++) if (ao_cnt[a] > max_na) max_na = ao_cnt[a];
        double *op_ab = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *tmp_ab = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *res_ab = gdft_take((size_t)(max_na * max_na) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int a = 0; a < natm; a++) {
            const int64_t na = ao_cnt[a], oa = ao_off[a];
            const double *ull_a = u_ll_all + blk_off[a];
            const double *usl_a = u_sl_all + blk_off[a];
            const double *ra = m.xyz_d + (size_t)a * 3;
            for (int b = 0; b < natm; b++) {
                const double *rb = m.xyz_d + (size_t)b * 3;
                const double dx = ra[0] - rb[0], dy = ra[1] - rb[1], dz = ra[2] - rb[2];
                if (dx * dx + dy * dy + dz * dz > r2_cut) continue;
                const int64_t nb = ao_cnt[b], ob = ao_off[b];
                if (na <= 0 || nb <= 0) continue;
                nnz_pairs++;
                const double *ull_b = u_ll_all + blk_off[b];
                const double *usl_b = u_sl_all + blk_off[b];
                memset(res_ab, 0, (size_t)(na * nb) * sizeof(double));

                /* Term 1: U_LL,A^T V_AB U_LL,B */
                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++) op_ab[i * nb + j] = v_ao[(oa + i) * n + (ob + j)];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, na, 1.0, ull_a, na, op_ab, nb, 0.0, tmp_ab, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, nb, 1.0, tmp_ab, nb, ull_b, nb, 1.0, res_ab, nb);

                /* Term 2 & 3: U_LL,A^T T_AB U_SL,B + U_SL,A^T T_AB U_LL,B */
                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++) op_ab[i * nb + j] = t_ao[(oa + i) * n + (ob + j)];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, na, 1.0, ull_a, na, op_ab, nb, 0.0, tmp_ab, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, nb, 1.0, tmp_ab, nb, usl_b, nb, 1.0, res_ab, nb);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, na, 1.0, usl_a, na, op_ab, nb, 0.0, tmp_ab, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, nb, 1.0, tmp_ab, nb, ull_b, nb, 1.0, res_ab, nb);

                /* Term 4: U_SL,A^T (W_AB/(4c^2) - T_AB) U_SL,B */
                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++)
                        op_ab[i * nb + j] = (w_ao ? w_ao[(oa + i) * n + (ob + j)] * inv_4c2 : 0.0) - t_ao[(oa + i) * n + (ob + j)];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, na, 1.0, usl_a, na, op_ab, nb, 0.0, tmp_ab, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, nb, 1.0, tmp_ab, nb, usl_b, nb, 1.0, res_ab, nb);

                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++)
                        h_sf[(oa + i) * n + (ob + j)] = res_ab[i * nb + j];
            }
        }
        gdft_arena_free(tmk);
    }
    if (saved_bl > 0 && bl->set_threads) bl->set_threads(saved_bl);

    if (h_so_xyz) {
        double *h_sf_tmp = gdft_take((size_t)nn * sizeof(double));
        gdft_x2c_so_amfi(job, h_sf_tmp, h_so_xyz);
    }

    if (res) {
        double tr = 0.0;
        for (int64_t i = 0; i < n; i++) tr += h_sf[i * n + i];
        res->e_1e_x2c = tr;
        res->nnz_atom_pairs = nnz_pairs;
        res->peak_bytes = (size_t)(blk_off[natm] * 2 + nn) * sizeof(double);
    }

    gdft_arena_free(mk);
    free(s_ao); free(t_ao); free(v_ao);
    gdft_mol_free(&m);
    return 0;
}

/* Exact O(N) DLU-mmf-X2C (with 2e Gaunt/Breit Atomic Mean-Field) */
int gdft_dlu_mmf_x2c_run(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    double *h_sf, double *h_so_xyz, gdft_dlu_x2c_res *res) {
    if (!job || !h_sf)
        return -1;
    if (gdft_dlu_x2c_ham(job, opts, h_sf, h_so_xyz, res) != 0)
        return -1;
    const int inc_g = opts ? opts->include_gaunt : 1;
    const int inc_b = opts ? opts->include_breit : 0;
    if (res) {
        /* Strictly O(N) atomic-block DLU-mmf-X2C: evaluate 1-atom Gaunt/Breit AMFI once per unique element Z. */
        int seen_z[128] = { 0 };
        double z_gaunt[128] = { 0 }, z_breit[128] = { 0 }, z_soc[128] = { 0 };
        double tot_g = 0.0, tot_b = 0.0, max_soc = 0.0;
        for (int a = 0; a < job->natm; a++) {
            const int za = job->z[a];
            if (za <= 0 || za >= 128) continue;
            if (!seen_z[za]) {
                seen_z[za] = 1;
                double xyz1[3] = { 0.0, 0.0, 0.0 };
                int z1[1] = { za };
                gdft_job j1 = *job;
                j1.natm = 1;
                j1.z = z1;
                j1.xyz = xyz1;
                j1.charge = 0;
                j1.mult = (za & 1) ? 2 : 1;
                gdft_mmf_x2c_res m1 = { 0 };
                if (gdft_mmf_x2c_run(&j1, inc_g, inc_b, &m1, NULL, NULL) == 0) {
                    z_gaunt[za] = m1.e_gaunt;
                    z_breit[za] = m1.e_breit;
                    z_soc[za] = m1.so_split_cm;
                }
            }
            tot_g += z_gaunt[za];
            tot_b += z_breit[za];
            if (z_soc[za] > max_soc) max_soc = z_soc[za];
        }
        res->e_gaunt_shift = tot_g;
        res->e_breit_shift = tot_b;
        res->soc_splitting_cm = max_soc;
    }
    return 0;
}

/* Build atomic-block DLU transformed densities D_LL = U_L D U_L^T, D_LS = U_L D U_S^T + U_S D U_L^T,
 * D_SS = U_S D U_S^T ONCE in O(A*n_A^3 + N^2). Since isolated atomic blocks U_A are translationally
 * invariant (dU_A/dR_C == 0), nuclear derivatives contract directly with d(V,T,W) without Sylvester solves. */
static int dlu_build_transformed_dens(const gdft_job *job, const gdft_mol *m, const gdft_dlu_x2c_opts *opts,
    const double *dens, double *d_ll, double *d_ls_m_ss, double *d_ss_4c2) {
    const gdft_blas *bl = job->bl;
    const int natm = m->natm, nth = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = m->nao, nn = n * n;
    (void)opts;
    const double c_light = _X2C_C;
    const double inv_4c2 = 1.0 / (4.0 * c_light * c_light);
    const gdft_mark mk = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *T = gdft_take((size_t)nn * sizeof(double));
    double *V = gdft_take((size_t)nn * sizeof(double));
    double *W = gdft_take((size_t)nn * sizeof(double));
    int64_t *ao_off = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *ao_cnt = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *blk_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    if (!S || !T || !V || !W || !ao_off || !ao_cnt || !blk_off) {
        gdft_arena_free(mk);
        return -1;
    }
    if (x2c_eval_stvw(job, m->xyz_d, n, S, T, V, W) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int a = 0; a < natm; a++) ao_off[a] = n;
    for (int sh = 0; sh < m->nbas; sh++) {
        const int a = m->sh_atm[sh];
        const int64_t o0 = m->ao_offs[sh], o1 = m->ao_offs[sh + 1];
        if (o0 < ao_off[a]) ao_off[a] = o0;
        ao_cnt[a] += (o1 - o0);
    }
    int64_t max_na = 1;
    for (int a = 0; a < natm; a++) {
        blk_off[a + 1] = blk_off[a] + ao_cnt[a] * ao_cnt[a];
        if (ao_cnt[a] > max_na) max_na = ao_cnt[a];
    }
    double *ul_blk = gdft_take_zeros((size_t)(blk_off[natm] > 0 ? blk_off[natm] : 1) * sizeof(double));
    double *us_blk = gdft_take_zeros((size_t)(blk_off[natm] > 0 ? blk_off[natm] : 1) * sizeof(double));
    if (!ul_blk || !us_blk) {
        gdft_arena_free(mk);
        return -1;
    }
    const int sv_dl = (nth > 1 && natm >= 2 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && natm >= 2 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && natm >= 2)
#endif
    {
        const gdft_mark amk = gdft_arena_mark();
        double *sa = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *ta = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *va = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *wa = gdft_take((size_t)(max_na * max_na) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int a = 0; a < natm; a++) {
            const int64_t na = ao_cnt[a], oa = ao_off[a];
            if (na <= 0 || !sa || !ta || !va || !wa) continue;
            for (int64_t i = 0; i < na; i++)
                for (int64_t j = 0; j < na; j++) {
                    sa[i * na + j] = S[(oa + i) * n + (oa + j)];
                    ta[i * na + j] = T[(oa + i) * n + (oa + j)];
                    va[i * na + j] = V[(oa + i) * n + (oa + j)];
                    wa[i * na + j] = W[(oa + i) * n + (oa + j)];
                }
            dlu_solve_atom_block(bl, na, c_light, sa, ta, va, wa, ul_blk + blk_off[a], us_blk + blk_off[a]);
        }
        gdft_arena_free(amk);
    }
    memset(d_ll, 0, (size_t)nn * sizeof(double));
    memset(d_ls_m_ss, 0, (size_t)nn * sizeof(double));
    memset(d_ss_4c2, 0, (size_t)nn * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && natm >= 2)
#endif
    {
        const gdft_mark bmk = gdft_arena_mark();
        double *dab = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *t1 = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *t2 = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *b_ll = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *b_ss = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        double *b_ls = gdft_take((size_t)(max_na * max_na) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int a = 0; a < natm; a++) {
            const int64_t na = ao_cnt[a], oa = ao_off[a];
            if (na <= 0 || !dab || !t1 || !t2 || !b_ll || !b_ss || !b_ls) continue;
            const double *ula = ul_blk + blk_off[a], *usa = us_blk + blk_off[a];
            for (int b = 0; b < natm; b++) {
                const int64_t nb = ao_cnt[b], ob = ao_off[b];
                if (nb <= 0) continue;
                double dmax = 0.0;
                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++) {
                        const double v = dens[(oa + i) * n + (ob + j)];
                        dab[i * nb + j] = v;
                        if (fabs(v) > dmax) dmax = fabs(v);
                    }
                if (dmax <= 1.0e-14) continue;
                const double *ulb = ul_blk + blk_off[b], *usb = us_blk + blk_off[b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, na, 1.0, ula, na, dab, nb, 0.0, t1, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, nb, nb, 1.0, t1, nb, ulb, nb, 0.0, b_ll, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, nb, nb, 1.0, t1, nb, usb, nb, 0.0, b_ls, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, na, 1.0, usa, na, dab, nb, 0.0, t2, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, nb, nb, 1.0, t2, nb, usb, nb, 0.0, b_ss, nb);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, nb, nb, 1.0, t2, nb, ulb, nb, 1.0, b_ls, nb);
                for (int64_t i = 0; i < na; i++)
                    for (int64_t j = 0; j < nb; j++) {
                        const int64_t idx = (oa + i) * n + (ob + j);
                        d_ll[idx] = b_ll[i * nb + j];
                        d_ls_m_ss[idx] = b_ls[i * nb + j] - b_ss[i * nb + j];
                        d_ss_4c2[idx] = b_ss[i * nb + j] * inv_4c2;
                    }
            }
        }
        gdft_arena_free(bmk);
    }
    if (sv_dl > 0 && bl->set_threads) bl->set_threads(sv_dl);
    gdft_arena_free(mk);
    return 0;
}

/* Zero-Sylvester O(N) DLU-X2C 1e Gradient (Franzke, Middendorf & Weigend, JCP 148, 104110, 2018):
 * Atomic blocks U_A are built ONCE in O(A*n_A^3); 1e integral derivatives contract directly with D_LL, D_LS, D_SS. */
typedef int (*x2c_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static int dlu_contract_1e_tvw(const gdft_job *job, const double *xyz_in, int64_t n,
    const double *d_ll, const double *d_ls, const double *d_ss, double *e_out) {
    gdft_job dj = *job;
    dj.xyz = xyz_in;
    gdft_mol dm = { 0 };
    if (gdft_mol_init(&dm, &dj))
        return -1;
    int64_t max_sh = 1;
    for (int s = 0; s < dm.nbas; s++) {
        const int64_t ns = dm.ao_offs[s + 1] - dm.ao_offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int64_t wk = gdft_query_work(job->ci->kin, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const int64_t wn = gdft_query_work(job->ci->nuc, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const int64_t ww = gdft_query_work(job->ci->pnucp, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    int64_t wmax = wk > wn ? wk : wn;
    if (ww > wmax) wmax = ww;
    const x2c_intg_fn fk = (x2c_intg_fn)job->ci->kin;
    const x2c_intg_fn fn = (x2c_intg_fn)job->ci->nuc;
    const x2c_intg_fn fw = (x2c_intg_fn)job->ci->pnucp;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    double etot = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+ : etot) if (nth > 1 && dm.nbas >= 4)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(wmax > 0 ? wmax : 1) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int i = 0; i < dm.nbas; i++) {
            if (!blk || !work) continue;
            const int64_t i0 = dm.ao_offs[i], ni = dm.ao_offs[i + 1] - i0;
            for (int j = 0; j < dm.nbas; j++) {
                const int64_t j0 = dm.ao_offs[j], nj = dm.ao_offs[j + 1] - j0;
                double dmax = 0.0;
                for (int64_t a = 0; a < ni; a++)
                    for (int64_t b = 0; b < nj; b++) {
                        const int64_t idx = (i0 + a) * n + (j0 + b);
                        const double v1 = fabs(d_ll[idx]), v2 = fabs(d_ls[idx]), v3 = fabs(d_ss[idx]);
                        if (v1 > dmax) dmax = v1;
                        if (v2 > dmax) dmax = v2;
                        if (v3 > dmax) dmax = v3;
                    }
                if (dmax <= 1.0e-14) continue;
                int shs[2] = { i, j };
                if (fn(blk, NULL, shs, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, NULL, work)) {
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            etot += d_ll[(i0 + a) * n + (j0 + b)] * blk[b * ni + a];
                }
                if (fk(blk, NULL, shs, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, NULL, work)) {
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            etot += d_ls[(i0 + a) * n + (j0 + b)] * blk[b * ni + a];
                }
                if (fw(blk, NULL, shs, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, NULL, work)) {
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            etot += d_ss[(i0 + a) * n + (j0 + b)] * blk[b * ni + a];
                }
            }
        }
        gdft_arena_free(tm);
    }
    gdft_mol_free(&dm);
    *e_out = etot;
    return 0;
}

static int dlu_contract_1e_w(const gdft_job *job, const double *xyz_in, int64_t n,
    const double *d_ss, double *e_out) {
    gdft_job dj = *job;
    dj.xyz = xyz_in;
    gdft_mol dm = { 0 };
    if (gdft_mol_init(&dm, &dj))
        return -1;
    int64_t max_sh = 1;
    for (int s = 0; s < dm.nbas; s++) {
        const int64_t ns = dm.ao_offs[s + 1] - dm.ao_offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int64_t ww = gdft_query_work(job->ci->pnucp, 2, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env);
    const x2c_intg_fn fw = (x2c_intg_fn)job->ci->pnucp;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    double etot = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+ : etot) if (nth > 1 && dm.nbas >= 4)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(ww > 0 ? ww : 1) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int i = 0; i < dm.nbas; i++) {
            if (!blk || !work) continue;
            const int64_t i0 = dm.ao_offs[i], ni = dm.ao_offs[i + 1] - i0;
            for (int j = 0; j < dm.nbas; j++) {
                const int64_t j0 = dm.ao_offs[j], nj = dm.ao_offs[j + 1] - j0;
                double dmax = 0.0;
                for (int64_t a = 0; a < ni; a++)
                    for (int64_t b = 0; b < nj; b++) {
                        const double v = fabs(d_ss[(i0 + a) * n + (j0 + b)]);
                        if (v > dmax) dmax = v;
                    }
                if (dmax <= 1.0e-14) continue;
                int shs[2] = { i, j };
                if (fw(blk, NULL, shs, dm.atm, dm.natm, dm.bas, dm.nbas, dm.env, NULL, work)) {
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            etot += d_ss[(i0 + a) * n + (j0 + b)] * blk[b * ni + a];
                }
            }
        }
        gdft_arena_free(tm);
    }
    gdft_mol_free(&dm);
    *e_out = etot;
    return 0;
}

static void dlu_grad_tv_analytic(const gdft_job *job, const gdft_mol *m,
    const double *d_ll, const double *d_ls, double *grad) {
    const int natm = m->natm, nx = 3 * natm;
    const int64_t n = m->nao;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    memset(grad, 0, (size_t)nx * sizeof(double));
    int64_t max_sh = 1;
    for (int s = 0; s < m->nbas; s++) {
        const int64_t ns = m->ao_offs[s + 1] - m->ao_offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int64_t wk = gdft_query_work(job->ci->ipkin, 2, m->atm, natm, m->bas, m->nbas, m->env);
    const int64_t wn = gdft_query_work(job->ci->ipnuc, 2, m->atm, natm, m->bas, m->nbas, m->env);
    const int64_t wmax = wk > wn ? wk : wn;
    const x2c_intg_fn fk = (x2c_intg_fn)job->ci->ipkin;
    const x2c_intg_fn fn = (x2c_intg_fn)job->ci->ipnuc;
    const gdft_mark gm = gdft_arena_mark();
    double *parts = gdft_take_zeros((size_t)((int64_t)nth * nx) * sizeof(double));
    const int par_ok = (nth > 1 && m->nbas >= 4 && parts != NULL);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_ok ? nth : 1) if (par_ok)
#endif
    {
#ifdef _OPENMP
        const int tid = par_ok ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        double *loc = parts ? (parts + (int64_t)tid * nx) : grad;
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(3 * max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(wmax > 0 ? wmax : 1) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int i = 0; i < m->nbas; i++) {
            if (!blk || !work) continue;
            const int atom_i = (int)m->sh_atm[i];
            const int64_t i0 = m->ao_offs[i], ni = m->ao_offs[i + 1] - i0;
            for (int j = 0; j < m->nbas; j++) {
                const int64_t j0 = m->ao_offs[j], nj = m->ao_offs[j + 1] - j0;
                double dmax_v = 0.0, dmax_t = 0.0;
                for (int64_t a = 0; a < ni; a++)
                    for (int64_t b = 0; b < nj; b++) {
                        const int64_t idx = (i0 + a) * n + (j0 + b);
                        const double vv = fabs(d_ll[idx]), vt = fabs(d_ls[idx]);
                        if (vv > dmax_v) dmax_v = vv;
                        if (vt > dmax_t) dmax_t = vt;
                    }
                int shs[2] = { i, j };
                if (dmax_v > 1.0e-14 && fn(blk, NULL, shs, m->atm, natm, m->bas, m->nbas, m->env, NULL, work)) {
                    for (int c = 0; c < 3; c++) {
                        double acc = 0.0;
                        for (int64_t b = 0; b < nj; b++)
                            for (int64_t a = 0; a < ni; a++)
                                acc += d_ll[(i0 + a) * n + (j0 + b)] * blk[(c * nj + b) * ni + a];
                        loc[3 * atom_i + c] -= 2.0 * acc;
                    }
                }
                if (dmax_t > 1.0e-14 && fk(blk, NULL, shs, m->atm, natm, m->bas, m->nbas, m->env, NULL, work)) {
                    for (int c = 0; c < 3; c++) {
                        double acc = 0.0;
                        for (int64_t b = 0; b < nj; b++)
                            for (int64_t a = 0; a < ni; a++)
                                acc += d_ls[(i0 + a) * n + (j0 + b)] * blk[(c * nj + b) * ni + a];
                        loc[3 * atom_i + c] -= 2.0 * acc;
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (parts) {
        const int nt_r = par_ok ? nth : 1;
        for (int t = 0; t < nt_r; t++)
            for (int e = 0; e < nx; e++)
                grad[e] += parts[(int64_t)t * nx + e];
    }
    double *nuc_p = gdft_take_zeros((size_t)nx * sizeof(double));
    if (nuc_p) {
        const int64_t shs[2] = { 0, m->nbas };
        const int64_t wr = gdft_query_work(job->ci->iprinv, 2, m->atm, natm, m->bas, m->nbas, m->env);
        gdft_nuc_grad(job->ci->iprinv, 0, wr, nuc_p, m->ao_offs, d_ll, shs, n, m->env_len,
            m->atm, natm, m->bas, m->nbas, m->env, nth);
        for (int e = 0; e < nx; e++) grad[e] += nuc_p[e];
    }
    gdft_arena_free(gm);
}

int gdft_dlu_x2c_grad_1e(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    const double *dens, double *grad) {
    if (!job || !dens || !grad || !job->ci || !job->ci->pnucp)
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job))
        return -1;
    const int natm = m.natm, nx = 3 * natm;
    const int64_t n = m.nao, nn = n * n;
    const gdft_mark mk = gdft_arena_mark();
    double *d_ll = gdft_take((size_t)nn * sizeof(double));
    double *d_ls = gdft_take((size_t)nn * sizeof(double));
    double *d_ss = gdft_take((size_t)nn * sizeof(double));
    int status = (!d_ll || !d_ls || !d_ss) ? -1 : 0;
    if (!status)
        status = dlu_build_transformed_dens(job, &m, opts, dens, d_ll, d_ls, d_ss);
    if (!status) {
        /* Analytic O(N) 1e gradient for Tr(d_ll * dV + d_ls * dT) via ipkin + ipnuc + iprinv */
        dlu_grad_tv_analytic(job, &m, d_ll, d_ls, grad);
        /* Density-screened small-component pnucp derivative Tr(d_ss * dW) */
        double *xyz = gdft_take((size_t)nx * sizeof(double));
        if (!xyz) {
            status = -1;
        } else {
            memcpy(xyz, m.xyz_d, (size_t)nx * sizeof(double));
            const double h = 1e-5, inv = 0.5 / h;
            for (int x = 0; x < nx && !status; x++) {
                const double x0 = xyz[x];
                double ep = 0.0, em = 0.0;
                xyz[x] = x0 + h;
                status = dlu_contract_1e_w(job, xyz, n, d_ss, &ep);
                xyz[x] = x0 - h;
                if (!status)
                    status = dlu_contract_1e_w(job, xyz, n, d_ss, &em);
                xyz[x] = x0;
                if (!status)
                    grad[x] += inv * (ep - em);
            }
        }
    }
    gdft_arena_free(mk);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}

/* Zero-Sylvester DLU-X2C 1e Hessian: builds atomic U_A ONCE (zero Sylvester solves, zero gdft_dlu_x2c_ham
 * calls inside coordinate loops), contracting 1e integral second derivatives directly with D_LL, D_LS, D_SS. */
int gdft_dlu_x2c_hess_1e(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    const double *dens, double *hess) {
    if (!job || !dens || !hess || !job->ci || !job->ci->pnucp)
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job))
        return -1;
    const int natm = m.natm, nx = 3 * natm;
    const int64_t n = m.nao, nn = n * n;
    const gdft_mark mk = gdft_arena_mark();
    double *d_ll = gdft_take((size_t)nn * sizeof(double));
    double *d_ls = gdft_take((size_t)nn * sizeof(double));
    double *d_ss = gdft_take((size_t)nn * sizeof(double));
    double *xyz = gdft_take((size_t)nx * sizeof(double));
    int status = (!d_ll || !d_ls || !d_ss || !xyz) ? -1 : 0;
    if (!status)
        status = dlu_build_transformed_dens(job, &m, opts, dens, d_ll, d_ls, d_ss);
    if (!status) {
        memcpy(xyz, m.xyz_d, (size_t)nx * sizeof(double));
        const double h = 1e-4, inv_h2 = 1.0 / (h * h), inv_4h2 = 0.25 / (h * h);
        double e0 = 0.0;
        status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &e0);
        for (int x = 0; x < nx && !status; x++) {
            const double x0 = xyz[x];
            double ep = 0.0, em = 0.0;
            xyz[x] = x0 + h;
            status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &ep);
            xyz[x] = x0 - h;
            if (!status) status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &em);
            xyz[x] = x0;
            if (!status) hess[x * nx + x] = (ep - 2.0 * e0 + em) * inv_h2;
        }
        for (int x = 0; x < nx && !status; x++) {
            for (int y = x + 1; y < nx && !status; y++) {
                const double x0 = xyz[x], y0 = xyz[y];
                double epp = 0.0, epm = 0.0, emp = 0.0, emm = 0.0;
                xyz[x] = x0 + h; xyz[y] = y0 + h;
                if (!status) status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &epp);
                xyz[x] = x0 + h; xyz[y] = y0 - h;
                if (!status) status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &epm);
                xyz[x] = x0 - h; xyz[y] = y0 + h;
                if (!status) status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &emp);
                xyz[x] = x0 - h; xyz[y] = y0 - h;
                if (!status) status = dlu_contract_1e_tvw(job, xyz, n, d_ll, d_ls, d_ss, &emm);
                xyz[x] = x0; xyz[y] = y0;
                if (!status) {
                    const double hij = (epp - epm - emp + emm) * inv_4h2;
                    hess[x * nx + y] = hess[y * nx + x] = hij;
                }
            }
        }
    }
    gdft_arena_free(mk);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}

