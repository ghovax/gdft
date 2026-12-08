/* Relativistic X2C-SO / AMFI spin-orbit Hamiltonian, Cheng-Gauss analytic X2C nuclear derivatives
 * (dX/dR, dR/dR via Dirac eigenvector response and Frechet Sylvester equations), and SOC-TDDFT. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_trc.h"
#include "gdft/gdft_x2c.h"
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


int gdft_x2c_decouple(const void *blas_v, const double *ovlp, const double *kin, const double *nuc,
    const double *rel_vpot, int64_t n, double light_speed, double tol,
    double *x_out, double *r_out, double *h_out) {
    GDFT_SPAN_STAGE(sp_dec, "rel", "x2c_decouple");
    (void)tol;
    if (!blas_v || !ovlp || !kin || !nuc || !rel_vpot || n <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const double c_light = light_speed > 0.0 ? light_speed : _X2C_C;
    const gdft_mark mark = gdft_arena_mark();
    _x2c_state st = { 0 };
    int rc = x2c_build_state(bl, n, ovlp, kin, nuc, rel_vpot, c_light, &st);
    if (!rc) {
        const size_t bytes = (size_t)(n * n) * sizeof(double);
        if (x_out)
            memcpy(x_out, st.X, bytes);
        if (r_out)
            memcpy(r_out, st.R, bytes);
        if (h_out) {
            double *tmp = gdft_take(bytes);
            if (!tmp) {
                rc = -2;
            } else {
                bl->dgemm(101, 111, 111, n, n, n, 1.0, st.L, n, st.R, n, 0.0, tmp, n);
                bl->dgemm(101, 112, 111, n, n, n, 1.0, st.R, n, tmp, n, 0.0, h_out, n);
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = i + 1; j < n; j++)
                        h_out[i * n + j] = h_out[j * n + i] = 0.5 * (h_out[i * n + j] + h_out[j * n + i]);
            }
        }
    }
    gdft_arena_free(mark);
    return rc ? -1 : 0;
}

int gdft_x2c_pce_transform(const void *blas_v, int64_t n, const double *x_mat, const double *r_mat,
    const double *o_ll, const double *o_ls, const double *o_sl, const double *o_ss, double *o_out) {
    GDFT_SPAN_STAGE(sp_pce, "rel", "x2c_pce_transform");
    if (!blas_v || !x_mat || !r_mat || !o_out || n <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *acc = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!acc || !tmp) {
        gdft_arena_free(mark);
        return -2;
    }
    if (o_ll)
        memcpy(acc, o_ll, (size_t)nn * sizeof(double));
    if (o_ls)
        bl->dgemm(101, 111, 111, n, n, n, 1.0, o_ls, n, x_mat, n, 1.0, acc, n);
    if (o_sl)
        bl->dgemm(101, 112, 111, n, n, n, 1.0, x_mat, n, o_sl, n, 1.0, acc, n);
    if (o_ss) {
        bl->dgemm(101, 111, 111, n, n, n, 1.0, o_ss, n, x_mat, n, 0.0, tmp, n);
        bl->dgemm(101, 112, 111, n, n, n, 1.0, x_mat, n, tmp, n, 1.0, acc, n);
    }
    bl->dgemm(101, 111, 111, n, n, n, 1.0, acc, n, r_mat, n, 0.0, tmp, n);
    bl->dgemm(101, 112, 111, n, n, n, 1.0, r_mat, n, tmp, n, 0.0, o_out, n);
    gdft_arena_free(mark);
    return 0;
}
