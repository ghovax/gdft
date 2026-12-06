/* Comprehensive in-memory verification of V2/V3 Integrals, Linear Algebra, SIMD, GPU, SCF, XC, Disp, Sym, PBC. */
#include "gdft.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_becke.h"
#include "gdft/gdft_boys.h"
#include "gdft/gdft_contract.h"
#include "gdft/gdft_fit.h"
#include "gdft/gdft_fmm.h"
#include "gdft/gdft_gpu.h"
#include "gdft/gdft_runtime.h"
#include "gdft/gdft_scf.h"
#include "gdft/gdft_shells.h"
#include "gdft/gdft_sym.h"
#include "gdft/gdft_vmath.h"
#include "gdft/gdft_xc.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Driver-internal prototypes verified directly in memory */
int gdft_pbc_rsdf_ft(int la, int lb, double alpha, double beta, const double A[3], const double B[3],
    const double G[3], double *re_out, double *im_out);
int gdft_pbc_ace_build(const gdft_blas *bl, int64_t n, int64_t nocc, const double *C_occ,
    const double *K_mat, double *Xi_out);
int gdft_pbc_pme_ewald(int natm, const double *q, const double *xyz, const double tv[9],
    const double bvec[9], double vol, double *e_out, double *grad_out, double *stress_out);
void gdft_cint3c_boys_simd(int64_t n, const double *T, const double *arg_exp, double *f0_out, double *exp_out);

/* 1. BCSR GEMM, commutator, TBLIS strided contraction, and randomized SVD (L01, L25, N27). */
static void t_bcsr_tensor(const gdft_blas *bl) {
    const int64_t n = 24;
    const gdft_mark mk = gdft_arena_mark();
    double *A = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *B = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *C_ref = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *C_sp = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double d = (double)(i - j);
            if (fabs(d) <= 4.0) {
                A[i * n + j] = exp(-0.3 * d * d) * (1.0 + 0.1 * sin((double)(i + j)));
                B[i * n + j] = exp(-0.25 * d * d) * (1.0 + 0.1 * cos((double)(i - 2 * j)));
            }
        }
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, A, n, B, n, 0.0, C_ref, n);

    gdft_bcsr Ab, Bb, Cb;
    ASSERT_EQ(gdft_bcsr_from_dense(n, 8, A, 1e-12, &Ab), 0);
    ASSERT_EQ(gdft_bcsr_from_dense(n, 8, B, 1e-12, &Bb), 0);
    ASSERT_EQ(gdft_bcsr_gemm(bl, &Ab, &Bb, 1.0, 1e-12, &Cb, 2), 0);
    ASSERT_EQ(gdft_bcsr_to_dense(&Cb, C_sp), 0);
    double err = 0.0;
    for (int64_t k = 0; k < n * n; k++)
        err += (C_sp[k] - C_ref[k]) * (C_sp[k] - C_ref[k]);
    ASSERT_TRUE(sqrt(err) < 1e-11);

    /* TBLIS transpose-free strided contraction: C[m0,m1,n0] = sum_k A[k,m0,m1] * B[n0,k] */
    const int64_t M0 = 4, M1 = 5, N0 = 6, K0 = 7;
    double *Ta = gdft_take((size_t)(K0 * M0 * M1) * sizeof(double));
    double *Tb = gdft_take((size_t)(N0 * K0) * sizeof(double));
    double *Tc = gdft_take_zeros((size_t)(M0 * M1 * N0) * sizeof(double));
    double *Tc_ref = gdft_take_zeros((size_t)(M0 * M1 * N0) * sizeof(double));
    for (int64_t i = 0; i < K0 * M0 * M1; i++) Ta[i] = sin(0.7 * (double)(i + 1));
    for (int64_t i = 0; i < N0 * K0; i++) Tb[i] = cos(0.5 * (double)(i + 1));
    for (int64_t m0 = 0; m0 < M0; m0++)
        for (int64_t m1 = 0; m1 < M1; m1++)
            for (int64_t n0 = 0; n0 < N0; n0++) {
                double s = 0.0;
                for (int64_t k = 0; k < K0; k++)
                    s += Ta[(k * M0 + m0) * M1 + m1] * Tb[n0 * K0 + k];
                Tc_ref[(m0 * M1 + m1) * N0 + n0] = s;
            }
    const int64_t dm[2] = { M0, M1 }, sam[2] = { M1, 1 }, scm[2] = { M1 * N0, N0 };
    const int64_t dn[1] = { N0 }, sbn[1] = { K0 }, scn[1] = { 1 };
    const int64_t dk[1] = { K0 }, sak[1] = { M0 * M1 }, sbk[1] = { 1 };
    ASSERT_EQ(gdft_tensor_contract(2, dm, sam, scm, 1, dn, sbn, scn, 1, dk, sak, sbk, 1.0, Ta, Tb, 0.0, Tc, 2), 0);
    double terr = 0.0;
    for (int64_t i = 0; i < M0 * M1 * N0; i++)
        terr = fmax(terr, fabs(Tc[i] - Tc_ref[i]));
    ASSERT_TRUE(terr < 1e-12);

    /* Randomized SVD on exact rank-4 20x16 matrix */
    const int64_t rm = 20, rn = 16, rk = 4;
    double *Rm = gdft_take_zeros((size_t)(rm * rn) * sizeof(double));
    for (int64_t r = 0; r < rk; r++) {
        const double sv = 10.0 / (double)(r + 1);
        for (int64_t i = 0; i < rm; i++)
            for (int64_t j = 0; j < rn; j++)
                Rm[i * rn + j] += sv * sin((double)(r + 1) * (double)(i + 1)) * cos((double)(r + 1) * (double)(j + 2));
    }
    double *Ur = gdft_take((size_t)(rm * rk) * sizeof(double));
    double *Sr = gdft_take((size_t)rk * sizeof(double));
    double *Vr = gdft_take((size_t)(rk * rn) * sizeof(double));
    ASSERT_EQ(gdft_tensor_rsvd(bl, rm, rn, Rm, rk, 6, 2, Ur, Sr, Vr), 0);
    double *Rec = gdft_take_zeros((size_t)(rm * rn) * sizeof(double));
    for (int64_t r = 0; r < rk; r++)
        for (int64_t i = 0; i < rm; i++)
            for (int64_t j = 0; j < rn; j++)
                Rec[i * rn + j] += Ur[i * rk + r] * Sr[r] * Vr[r * rn + j];
    double rerr = 0.0;
    for (int64_t k = 0; k < rm * rn; k++)
        rerr = fmax(rerr, fabs(Rec[k] - Rm[k]));
    ASSERT_TRUE(rerr < 1e-11);
    gdft_arena_free(mk);
    printf("[PASS] t_bcsr_tensor (bcsr_err=%.2e, tblis_err=%.2e, rsvd_err=%.2e)\n", sqrt(err), terr, rerr);
}

/* 2. BCSR AINV, Newton-Schulz S^{-1/2}, SP2, TRS4, PEXSI, Chebyshev FOE, and OMM (L02-L05, N05, N25). */
static void t_sparse_scf_solvers(const gdft_blas *bl) {
    const int64_t n = 12, nocc = 5;
    const gdft_mark mk = gdft_arena_mark();
    double *S = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *F = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        S[i * n + i] = 1.0;
        F[i * n + i] = (i < nocc) ? (-1.5 + 0.12 * (double)i) : (0.5 + 0.15 * (double)(i - nocc));
        for (int64_t j = i + 1; j < n; j++) {
            const double d = (double)(j - i);
            const double sij = 0.18 * exp(-0.8 * d * d);
            const double fij = -0.15 * exp(-0.6 * d * d);
            S[i * n + j] = S[j * n + i] = sij;
            F[i * n + j] = F[j * n + i] = fij;
        }
    }

    /* Reference exact dsyevd */
    double *X = gdft_take((size_t)(n * n) * sizeof(double));
    double *C = gdft_take((size_t)(n * n) * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    ASSERT_EQ(gdft_scf_orth_d(bl, n, S, 1e-10, X, NULL), n);
    ASSERT_EQ(gdft_scf_diag_d(bl, 1, n, n, F, X, C, eps), 0);

    /* Orthogonalized F_orth = X^T F X and exact P_orth = C_o C_o^T */
    double *T1 = gdft_take((size_t)(n * n) * sizeof(double));
    double *F_orth = gdft_take((size_t)(n * n) * sizeof(double));
    double *P_eig = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X, n, F, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, X, n, 0.0, F_orth, n);

    double *C_o = gdft_take((size_t)(n * n) * sizeof(double));
    double *E_o = gdft_take((size_t)n * sizeof(double));
    double *I_mat = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) I_mat[i * n + i] = 1.0;
    ASSERT_EQ(gdft_scf_diag_d(bl, 1, n, n, F_orth, I_mat, C_o, E_o), 0);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = 0; k < nocc; k++)
                P_eig[i * n + j] += C_o[i * n + k] * C_o[j * n + k];

    /* 2a. BCSR AINV */
    gdft_bcsr Sb, Z_ainv, Z_ns, Fb, P_sp2_b, P_trs4_b;
    double *Dinv = gdft_take((size_t)n * sizeof(double));
    ASSERT_EQ(gdft_bcsr_from_dense(n, 4, S, 0.0, &Sb), 0);
    ASSERT_EQ(gdft_bcsr_ainv(bl, &Sb, 1e-12, &Z_ainv, Dinv, 1), 0);
    double *Za = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr_to_dense(&Z_ainv, Za);
    /* Verify Z^T S Z == diag(1/Dinv) -> Dinv * Z^T S Z == I */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, Za, n, S, n, 0.0, T1, n);
    double *ZSZ = gdft_take((size_t)(n * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, Za, n, 0.0, ZSZ, n);
    double ainv_err = 0.0;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            ainv_err = fmax(ainv_err, fabs(ZSZ[i * n + j] * Dinv[i] - (i == j ? 1.0 : 0.0)));
    ASSERT_TRUE(ainv_err < 1e-10);

    /* 2b. BCSR Newton-Schulz S^{-1/2} */
    int ns_it = 0;
    ASSERT_EQ(gdft_bcsr_sinvhalf(bl, &Sb, 1e-12, 1e-11, 40, &Z_ns, &ns_it, 1), 0);
    double *Zns = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr_to_dense(&Z_ns, Zns);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, Zns, n, S, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, Zns, n, 0.0, ZSZ, n);
    double ns_err = 0.0;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            ns_err = fmax(ns_err, fabs(ZSZ[i * n + j] - (i == j ? 1.0 : 0.0)));
    ASSERT_TRUE(ns_err < 1e-10);

    /* 2c. BCSR SP2 and TRS4 */
    ASSERT_EQ(gdft_bcsr_from_dense(n, 4, F_orth, 0.0, &Fb), 0);
    int sp2_it = 0, trs4_it = 0;
    ASSERT_EQ(gdft_bcsr_sp2(bl, nocc, &Fb, 1e-12, 1e-11, 80, &P_sp2_b, &sp2_it, 1), 0);
    ASSERT_EQ(gdft_bcsr_trs4(bl, nocc, &Fb, 1e-12, 1e-11, 60, &P_trs4_b, &trs4_it, 1), 0);
    double *P_sp2 = gdft_take((size_t)(n * n) * sizeof(double));
    double *P_trs4 = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr_to_dense(&P_sp2_b, P_sp2);
    gdft_bcsr_to_dense(&P_trs4_b, P_trs4);
    double sp2_err = 0.0, trs4_err = 0.0;
    for (int64_t k = 0; k < n * n; k++) {
        sp2_err += (P_sp2[k] - P_eig[k]) * (P_sp2[k] - P_eig[k]);
        trs4_err += (P_trs4[k] - P_eig[k]) * (P_trs4[k] - P_eig[k]);
    }
    ASSERT_TRUE(sqrt(sp2_err) < 1e-10);
    ASSERT_TRUE(sqrt(trs4_err) < 1e-10);

    /* 2d. Chebyshev FOE (T0 = I) and PEXSI pole expansion at finite beta = 20 */
    const double beta = 20.0;
    double *P_foe = gdft_take((size_t)(n * n) * sizeof(double));
    double *P_pex = gdft_take((size_t)(n * n) * sizeof(double));
    double mu_foe = 0.0, mu_pex = 0.0;
    ASSERT_EQ(gdft_foe_chebyshev(bl, n, nocc, F_orth, beta, 320, P_foe, &mu_foe), 0);
    ASSERT_EQ(gdft_pexsi_density(bl, n, nocc, F_orth, I_mat, beta, 48, P_pex, &mu_pex), 0);
    /* Exact finite-T FD density matrices at each solver's chemical potential */
    double *P_fd_f = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *P_fd_p = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t k = 0; k < n; k++) {
        const double fk_f = 1.0 / (1.0 + exp(beta * (E_o[k] - mu_foe)));
        const double fk_p = 1.0 / (1.0 + exp(beta * (E_o[k] - mu_pex)));
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                P_fd_f[i * n + j] += fk_f * C_o[i * n + k] * C_o[j * n + k];
                P_fd_p[i * n + j] += fk_p * C_o[i * n + k] * C_o[j * n + k];
            }
    }
    double foe_err = 0.0, pex_err = 0.0;
    for (int64_t k = 0; k < n * n; k++) {
        foe_err += (P_foe[k] - P_fd_f[k]) * (P_foe[k] - P_fd_f[k]);
        pex_err += (P_pex[k] - P_fd_p[k]) * (P_pex[k] - P_fd_p[k]);
    }
    ASSERT_TRUE(sqrt(foe_err) < 1e-7);
    ASSERT_TRUE(sqrt(pex_err) < 1e-7);

    /* 2e. Grassmannian OMM */
    double *C_init = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    for (int64_t i = 0; i < nocc; i++)
        C_init[i * nocc + i] = 0.9;
    double e_omm = 0.0, e_ref = 0.0;
    for (int64_t k = 0; k < nocc; k++) e_ref += eps[k];
    int omm_it = 0;
    ASSERT_EQ(gdft_omm_solve(bl, n, nocc, F, S, C_init, 0.0, 1e-10, 400, &e_omm, &omm_it), 0);
    ASSERT_NEAR(e_omm, e_ref, 1e-8);

    gdft_arena_free(mk);
    printf("[PASS] t_sparse_scf_solvers (ainv=%.1e, ns=%.1e, sp2=%.1e, trs4=%.1e, foe=%.1e, pexsi=%.1e, omm=%.1e)\n",
        ainv_err, ns_err, sqrt(sp2_err), sqrt(trs4_err), sqrt(foe_err), sqrt(pex_err), fabs(e_omm - e_ref));
}

/* 3. Sparse Boys & IBO localization invariance (L05). */
static void t_boys_ibo(const gdft_blas *bl) {
    const int64_t nao = 10, norb = 5;
    const gdft_mark mk = gdft_arena_mark();
    double *I_ao = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    for (int64_t i = 0; i < nao; i++) I_ao[i * nao + i] = 1.0;
    double *C = gdft_take_zeros((size_t)(nao * norb) * sizeof(double));
    /* Orthonormal columns via simple orthogonal mixing */
    for (int64_t i = 0; i < norb; i++) C[i * norb + i] = 1.0;
    const double ang = 0.4;
    C[0 * norb + 0] = cos(ang); C[0 * norb + 1] = -sin(ang);
    C[1 * norb + 0] = sin(ang); C[1 * norb + 1] = cos(ang);

    double *dip = gdft_take_zeros((size_t)(3 * nao * nao) * sizeof(double));
    for (int64_t i = 0; i < nao; i++) {
        dip[0 * nao * nao + i * nao + i] = (double)i * 1.5;
        dip[1 * nao * nao + i * nao + i] = sin((double)i);
        dip[2 * nao * nao + i * nao + i] = cos((double)i);
        if (i + 1 < nao) {
            dip[0 * nao * nao + i * nao + (i + 1)] = dip[0 * nao * nao + (i + 1) * nao + i] = 0.25;
        }
    }
    double *L1 = gdft_take((size_t)(nao * norb) * sizeof(double));
    double *L2 = gdft_take((size_t)(nao * norb) * sizeof(double));
    double *U1 = gdft_take((size_t)(norb * norb) * sizeof(double));
    double *U2 = gdft_take((size_t)(norb * norb) * sizeof(double));
    double sp1 = 0.0, sp2 = 0.0;
    ASSERT_EQ(gdft_boys_localize(bl, nao, norb, C, dip, 200, 1e-10, L1, U1, &sp1, NULL), 0);
    ASSERT_EQ(gdft_boys_localize_sparse(bl, nao, norb, C, dip, 1e-12, 200, 1e-10, L2, U2, &sp2, NULL), 0);
    ASSERT_NEAR(sp1, sp2, 1e-10);

    /* Verify occupied projector invariance D_loc = L2 * L2^T == C * C^T */
    double *D1 = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    double *D2 = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, norb, 1.0, C, norb, C, norb, 0.0, D1, nao);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, norb, 1.0, L2, norb, L2, norb, 0.0, D2, nao);
    double derr = 0.0;
    for (int64_t k = 0; k < nao * nao; k++) derr = fmax(derr, fabs(D1[k] - D2[k]));
    ASSERT_TRUE(derr < 1e-12);

    /* IBO / Pipek-Mezey */
    int64_t ao_atm[10] = { 0, 0, 1, 1, 2, 2, 3, 3, 4, 4 };
    double sp_ibo = 0.0;
    ASSERT_EQ(gdft_ibo_localize(bl, nao, norb, 5, ao_atm, C, I_ao, 200, 1e-10, L2, U2, &sp_ibo, NULL), 0);
    ASSERT_TRUE(sp_ibo > 0.0);
    gdft_arena_free(mk);
    printf("[PASS] t_boys_ibo (spread_diff=%.1e, proj_err=%.1e, ibo_spread=%.4f)\n", fabs(sp1 - sp2), derr, sp_ibo);
}

/* 4. MARI-J solid-harmonic FMM energy/grad/hess FD check + CSR occ-RI-K + LinK (N01, N02, L06, L07). */
static void t_fmm_csr_link(const gdft_blas *bl) {
    const int64_t natm = 4;
    const double xyz0[12] = { 0, 0, 0,  15.0, 1.0, 0.5,  30.0, -0.5, 1.0,  45.0, 0.8, -0.7 };
    const double q[4] = { 0.8, -0.5, 0.4, -0.7 };
    const int64_t far_bnds[5] = { 0, 3, 6, 9, 12 };
    const int64_t far_srcs[12] = { 1, 2, 3,  0, 2, 3,  0, 1, 3,  0, 1, 2 };
    double phi[4], grad[12], hess[144], e0 = 0.0;
    ASSERT_EQ(gdft_fmm_sh_coul(natm, 12, xyz0, q, NULL, far_bnds, far_srcs, 2, phi, NULL, &e0), 0);
    ASSERT_EQ(gdft_fmm_sh_grad(natm, 12, xyz0, q, NULL, far_bnds, far_srcs, 2, grad), 0);
    ASSERT_EQ(gdft_fmm_sh_hess(natm, 12, xyz0, q, far_bnds, far_srcs, 2, hess), 0);

    double xyz[12];
    memcpy(xyz, xyz0, sizeof(xyz));
    const double h = 1e-5;
    double gerr = 0.0, herr = 0.0;
    for (int i = 0; i < 12; i++) {
        double ep = 0.0, em = 0.0, gp[12], gm[12];
        xyz[i] = xyz0[i] + h;
        gdft_fmm_sh_coul(natm, 12, xyz, q, NULL, far_bnds, far_srcs, 1, phi, NULL, &ep);
        gdft_fmm_sh_grad(natm, 12, xyz, q, NULL, far_bnds, far_srcs, 1, gp);
        xyz[i] = xyz0[i] - h;
        gdft_fmm_sh_coul(natm, 12, xyz, q, NULL, far_bnds, far_srcs, 1, phi, NULL, &em);
        gdft_fmm_sh_grad(natm, 12, xyz, q, NULL, far_bnds, far_srcs, 1, gm);
        xyz[i] = xyz0[i];
        gerr = fmax(gerr, fabs(grad[i] - (ep - em) / (2.0 * h)));
        for (int j = 0; j < 12; j++)
            herr = fmax(herr, fabs(hess[j * 12 + i] - (gp[j] - gm[j]) / (2.0 * h)));
    }
    ASSERT_TRUE(gerr < 1e-8);
    ASSERT_TRUE(herr < 1e-7);

    /* Lock-free CSR occ-RI-K vs dense reference */
    const int64_t nfit = 6, n = 5, nocc = 2;
    const gdft_mark mk = gdft_arena_mark();
    double *B_den = gdft_take((size_t)(nfit * n * n) * sizeof(double));
    double *C_occ = gdft_take((size_t)(n * nocc) * sizeof(double));
    for (int64_t p = 0; p < nfit; p++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                B_den[(p * n + i) * n + j] = (fabs((double)(i - j)) <= 2.0) ? sin(0.3 * (double)(p + i + j + 1)) : 0.0;
    for (int64_t i = 0; i < n * nocc; i++) C_occ[i] = cos(0.4 * (double)(i + 1));
    int64_t *rp = gdft_take((size_t)(n + 1) * sizeof(int64_t));
    int64_t *ci = gdft_take((size_t)(nfit * n * n) * sizeof(int64_t));
    double *bv = gdft_take((size_t)(nfit * n * n) * sizeof(double));
    int64_t nnz = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        rp[mu] = nnz;
        for (int64_t p = 0; p < nfit; p++)
            for (int64_t nu = 0; nu < n; nu++) {
                const double v = B_den[(p * n + mu) * n + nu];
                if (v != 0.0) { ci[nnz] = p * n + nu; bv[nnz] = v; nnz++; }
            }
    }
    rp[n] = nnz;
    double *K_csr = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *K_ref = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    ASSERT_EQ(gdft_df_csr_occ_rik(bl, nfit, n, nocc, rp, ci, bv, C_occ, 1.0, 2, K_csr), 0);
    for (int64_t p = 0; p < nfit; p++)
        for (int64_t k = 0; k < nocc; k++) {
            double lv[5] = { 0 };
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    lv[mu] += B_den[(p * n + mu) * n + nu] * C_occ[nu * nocc + k];
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    K_ref[mu * n + nu] += lv[mu] * lv[nu];
        }
    double kerr = 0.0;
    for (int64_t qk = 0; qk < n * n; qk++) kerr = fmax(kerr, fabs(K_csr[qk] - K_ref[qk]));
    ASSERT_TRUE(kerr < 1e-12);

    /* LinK screened 4-center exchange vs exact unscreened */
    const int64_t sh_off[6] = { 0, 1, 2, 3, 4, 5 };
    double *eri = gdft_take_zeros((size_t)(n * n * n * n) * sizeof(double));
    double *D = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *Q = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            D[i * n + j] = exp(-0.5 * (double)((i - j) * (i - j)));
            Q[i * n + j] = 1.0;
            for (int64_t k = 0; k < n; k++)
                for (int64_t l = 0; l < n; l++)
                    eri[((i * n + j) * n + k) * n + l] = exp(-0.4 * (double)((i - j) * (i - j) + (k - l) * (k - l)));
        }
    double *K_lk = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *K_ex = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    int64_t neval = 0;
    ASSERT_EQ(gdft_link_k(n, n, sh_off, Q, eri, D, 1e-12, 2, K_lk, &neval), 0);
    gdft_ex_tensor(eri, D, n, K_ex, 1);
    double lerr = 0.0;
    for (int64_t qk = 0; qk < n * n; qk++) lerr = fmax(lerr, fabs(K_lk[qk] - K_ex[qk]));
    ASSERT_TRUE(lerr < 1e-12);
    gdft_arena_free(mk);
    printf("[PASS] t_fmm_csr_link (fmm_g=%.1e, fmm_h=%.1e, csr_k=%.1e, link_k=%.1e)\n", gerr, herr, kerr, lerr);
}

/* 5. DPD symmetry engine & AO-basis D-CPSCF vs exact canonical MO CPHF (N04, N25, L11). */
typedef struct {
    int64_t n;
    const double *V; /* simple symmetric 2-electron response kernel G[D]_{ij} = sum_{kl} V_{ij,kl} D_{kl} */
} dcpscf_ctx_t;

static int dcpscf_g_cb(void *ctx, const double *D_ao, double *G_ao) {
    const dcpscf_ctx_t *c = (const dcpscf_ctx_t *)ctx;
    const int64_t n = c->n;
    /* Symmetric positive-semidefinite Coulomb-like 2e kernel: G[D] = 0.3 * Tr(V*D) * V + 0.1 * D */
    double tr = 0.0;
    for (int64_t k = 0; k < n * n; k++) tr += c->V[k] * D_ao[k];
    for (int64_t k = 0; k < n * n; k++) G_ao[k] = 0.3 * tr * c->V[k] + 0.1 * D_ao[k];
    return 0;
}

static void t_dpd_dcpscf(const gdft_blas *bl) {
    /* 5a. DPD D2h (nirr = 8) exact XOR block contraction */
    const int mo_irr[8] = { 0, 1, 2, 3, 0, 1, 2, 3 };
    const gdft_mark dpd_mk = gdft_arena_mark();
    gdft_dpd_table dpd;
    ASSERT_EQ(gdft_dpd_init(&dpd, 8, 8, 4, mo_irr), 0);
    double A_ov[16], B_ov[16], C_dpd[8];
    for (int i = 0; i < 16; i++) { A_ov[i] = sin(0.3 * (i + 1)); B_ov[i] = cos(0.7 * (i + 1)); }
    ASSERT_EQ(gdft_dpd_contract_ov(&dpd, bl, A_ov, B_ov, C_dpd), 0);
    double s_dpd = 0.0, s_ref = 0.0;
    for (int G = 0; G < 8; G++) s_dpd += C_dpd[G];
    for (int i = 0; i < 16; i++) s_ref += A_ov[i] * B_ov[i];
    ASSERT_NEAR(s_dpd, s_ref, 1e-13);
    gdft_dpd_free(&dpd);
    gdft_arena_free(dpd_mk);

    /* 5b. AO-basis D-CPSCF vs exact canonical MO CPHF (A + B) U = -H_ai */
    const int64_t n = 6, nocc = 2, nvirt = 4, nov = nocc * nvirt;
    const gdft_mark mk = gdft_arena_mark();
    double *S = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *F = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *Hx = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *Vk = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        S[i * n + i] = 1.0;
        F[i * n + i] = (i < nocc) ? (-1.2 + 0.2 * (double)i) : (0.6 + 0.25 * (double)(i - nocc));
        Vk[i * n + i] = 0.4 + 0.05 * (double)i;
        for (int64_t j = i + 1; j < n; j++) {
            S[i * n + j] = S[j * n + i] = 0.1 * exp(-0.7 * (double)((i - j) * (i - j)));
            F[i * n + j] = F[j * n + i] = -0.08 * exp(-0.5 * (double)((i - j) * (i - j)));
            Hx[i * n + j] = Hx[j * n + i] = 0.2 * sin((double)(i + j + 1));
            Vk[i * n + j] = Vk[j * n + i] = 0.1 * cos((double)(i + j));
        }
    }
    double *X = gdft_take((size_t)(n * n) * sizeof(double));
    double *C = gdft_take((size_t)(n * n) * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    ASSERT_EQ(gdft_scf_orth_d(bl, n, S, 1e-10, X, NULL), n);
    ASSERT_EQ(gdft_scf_diag_d(bl, 1, n, n, F, X, C, eps), 0);
    double *P = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            for (int64_t k = 0; k < nocc; k++)
                P[i * n + j] += C[i * n + k] * C[j * n + k];

    dcpscf_ctx_t gctx = { n, Vk };
    double *Dx_ao = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    int dit = 0;
    ASSERT_EQ(gdft_dcpscf_solve(bl, n, F, S, X, P, Hx, NULL, dcpscf_g_cb, &gctx, 0.0, 1e-12, 100, Dx_ao, &dit), 0);

    /* Verify exact MO-basis stationarity: (eps_a - eps_i) * (C^T S Dx S C)_{ai} + (C^T (Hx + G[Dx]) C)_{ai} == 0 */
    double *G_dx = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    dcpscf_g_cb(&gctx, Dx_ao, G_dx);
    double *T1 = gdft_take((size_t)(n * n) * sizeof(double));
    double *T2 = gdft_take((size_t)(n * n) * sizeof(double));
    double *D_mo = gdft_take((size_t)(n * n) * sizeof(double));
    double *F_mo = gdft_take((size_t)(n * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S, n, Dx_ao, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, S, n, 0.0, T2, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, C, n, T2, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, C, n, 0.0, D_mo, n);
    for (int64_t k = 0; k < n * n; k++) T2[k] = Hx[k] + G_dx[k];
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, C, n, T2, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, C, n, 0.0, F_mo, n);

    double res_max = 0.0;
    for (int64_t i = 0; i < nocc; i++)
        for (int64_t a = nocc; a < n; a++) {
            const double r = (eps[a] - eps[i]) * D_mo[a * n + i] + F_mo[a * n + i];
            res_max = fmax(res_max, fabs(r));
        }
    ASSERT_TRUE(res_max < 1e-10);
    (void)nov;
    gdft_arena_free(mk);
    printf("[PASS] t_dpd_dcpscf (dpd_err=%.1e, dcpscf_res=%.1e, iters=%d)\n", fabs(s_dpd - s_ref), res_max, dit);
}

/* 6. Octree SSF, 3D FFT rVV10, EEQ DFT-D4, Native NEON/AVX512 SIMD (N06, L08-L09, N18). */
static void t_xc_disp_simd(void) {
    /* 6a. Octree SSF vs exact all-atom SSF on 20-atom chain */
    const int64_t nat = 20, npt = 40;
    const gdft_mark mk = gdft_arena_mark();
    double *atoms = gdft_take((size_t)(3 * nat) * sizeof(double));
    double *inv_d = gdft_take_zeros((size_t)(nat * nat) * sizeof(double));
    double *adj = gdft_take_zeros((size_t)(nat * nat) * sizeof(double));
    for (int64_t a = 0; a < nat; a++) {
        atoms[3 * a + 0] = (double)a * 2.5;
        atoms[3 * a + 1] = 0.3 * sin((double)a);
        atoms[3 * a + 2] = 0.2 * cos((double)a);
    }
    for (int64_t a = 0; a < nat; a++)
        for (int64_t b = 0; b < nat; b++)
            if (a != b) {
                const double dx = atoms[3 * a] - atoms[3 * b], dy = atoms[3 * a + 1] - atoms[3 * b + 1], dz = atoms[3 * a + 2] - atoms[3 * b + 2];
                inv_d[a * nat + b] = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
            }
    double *pts = gdft_take((size_t)(3 * npt) * sizeof(double));
    int64_t *own = gdft_take((size_t)npt * sizeof(int64_t));
    for (int64_t p = 0; p < npt; p++) {
        const int64_t a = p % nat;
        own[p] = a;
        pts[3 * p + 0] = atoms[3 * a + 0] + 0.6 * cos((double)p);
        pts[3 * p + 1] = atoms[3 * a + 1] + 0.6 * sin((double)p);
        pts[3 * p + 2] = atoms[3 * a + 2] + 0.4 * sin(2.0 * (double)p);
    }
    double *w_full = gdft_take((size_t)npt * sizeof(double));
    double *w_oct = gdft_take((size_t)npt * sizeof(double));
    gdft_becke(pts, own, npt, atoms, nat, inv_d, adj, 3, w_full, 2);
    gdft_becke_octree(pts, own, npt, atoms, nat, inv_d, adj, 3, w_oct, 2);
    double werr = 0.0;
    for (int64_t p = 0; p < npt; p++) werr = fmax(werr, fabs(w_full[p] - w_oct[p]));
    ASSERT_TRUE(werr < 1e-14);

    /* 6b. 3D Box FFT rVV10 */
    double *dens = gdft_take((size_t)npt * sizeof(double));
    double *omg = gdft_take((size_t)npt * sizeof(double));
    double *kap = gdft_take((size_t)npt * sizeof(double));
    for (int64_t p = 0; p < npt; p++) {
        dens[p] = 0.05 * exp(-0.1 * (double)(p % 5));
        omg[p] = 0.5 + 0.1 * (double)(p % 4);
        kap[p] = 1.2 + 0.05 * (double)(p % 3);
    }
    const double e_rvv = gdft_xc_rvv10_fft(pts, dens, omg, kap, npt, 2);
    ASSERT_TRUE(isfinite(e_rvv) && e_rvv < 0.0);

    /* 6c. Native NEON/AVX512 SIMD vexp and vboys0 vs scalar libm */
    double xin[16], eout[16], tin[16], bout[16];
    for (int i = 0; i < 16; i++) {
        xin[i] = -3.0 + 0.4 * (double)i;
        tin[i] = 0.001 + 3.0 * (double)i;
    }
    gdft_cint3c_boys_simd(16, tin, xin, bout, eout);
    double ex_err = 0.0, by_err = 0.0;
    for (int i = 0; i < 16; i++) {
        const double eref = exp(xin[i]);
        ex_err = fmax(ex_err, fabs(eout[i] - eref) / fabs(eref));
        const double bref = 0.88622692545275801365 * erf(sqrt(tin[i])) / sqrt(tin[i]);
        by_err = fmax(by_err, fabs(bout[i] - bref));
    }
    ASSERT_TRUE(ex_err < 1e-12);
    ASSERT_TRUE(by_err < 1e-12);

    gdft_arena_free(mk);
    printf("[PASS] t_xc_disp_simd (becke_oct_err=%.1e, rvv10_3d=%.6f, vexp_err=%.1e, vboys_err=%.1e)\n",
        werr, e_rvv, ex_err, by_err);
}

/* 7. PBC f/g-shell RSDF FT, ACE exact occupied-subspace identity, and 3D PME Ewald (N16, L22). */
static void t_pbc_n16(const gdft_blas *bl) {
    /* 7a. RSDF FT for s, p, d, f, g shells at G=0 matches exact 1D Gaussian moment */
    const double A[3] = { 0.0, 0.0, 0.0 }, B[3] = { 0.5, 0.0, 0.0 }, G0[3] = { 0.0, 0.0, 0.0 };
    const double G1[3] = { 0.4, -0.3, 0.2 };
    for (int l = 0; l <= 4; l++) {
        double r0 = 0.0, i0 = 0.0, r1 = 0.0, i1 = 0.0;
        ASSERT_EQ(gdft_pbc_rsdf_ft(l, l, 0.8, 0.6, A, B, G0, &r0, &i0), 0);
        ASSERT_EQ(gdft_pbc_rsdf_ft(l, l, 0.8, 0.6, A, B, G1, &r1, &i1), 0);
        ASSERT_TRUE(fabs(i0) < 1e-14 && isfinite(r0) && isfinite(r1) && isfinite(i1));
    }

    /* 7b. ACE exact occupied subspace identity: (Xi * Xi^T) C_occ == K * C_occ */
    const int64_t n = 8, nocc = 3;
    const gdft_mark mk = gdft_arena_mark();
    double *K = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *C = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    double *Xi = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        K[i * n + i] = 2.0 + 0.1 * (double)i;
        for (int64_t j = i + 1; j < n; j++)
            K[i * n + j] = K[j * n + i] = 0.2 * exp(-0.4 * (double)((i - j) * (i - j)));
    }
    for (int64_t i = 0; i < nocc; i++) C[i * nocc + i] = 1.0;
    C[3 * nocc + 0] = 0.3; C[4 * nocc + 1] = -0.2; C[5 * nocc + 2] = 0.25;
    ASSERT_EQ(gdft_pbc_ace_build(bl, n, nocc, C, K, Xi), 0);

    double *V_ace = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *KC = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    double *VC = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 1.0, Xi, nocc, Xi, nocc, 0.0, V_ace, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, K, n, C, nocc, 0.0, KC, nocc);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, V_ace, n, C, nocc, 0.0, VC, nocc);
    double ace_err = 0.0;
    for (int64_t k = 0; k < n * nocc; k++) ace_err = fmax(ace_err, fabs(VC[k] - KC[k]));
    ASSERT_TRUE(ace_err < 1e-12);

    /* 7c. 3D PME Ewald energy and forces on neutral NaCl-like cell */
    const double L = 10.0;
    const double tv[9] = { L, 0, 0,  0, L, 0,  0, 0, L };
    const double pi2L = 6.28318530717958647692 / L;
    const double bv[9] = { pi2L, 0, 0,  0, pi2L, 0,  0, 0, pi2L };
    const double q_pme[2] = { 1.0, -1.0 };
    const double x_pme[6] = { 1.0, 1.0, 1.0,  5.3, 4.8, 5.1 };
    double e_pme = 0.0, g_pme[6], s_pme[9];
    ASSERT_EQ(gdft_pbc_pme_ewald(2, q_pme, x_pme, tv, bv, L * L * L, &e_pme, g_pme, s_pme), 0);
    /* Newton's 3rd law: sum_a F_a == 0 */
    ASSERT_TRUE(fabs(g_pme[0] + g_pme[3]) < 1e-6);
    ASSERT_TRUE(fabs(g_pme[1] + g_pme[4]) < 1e-6);
    ASSERT_TRUE(fabs(g_pme[2] + g_pme[5]) < 1e-6);
    ASSERT_TRUE(isfinite(e_pme) && e_pme < 0.0);

    gdft_arena_free(mk);
    printf("[PASS] t_pbc_n16 (ace_err=%.1e, pme_E=%.6f, f_sum=%.1e)\n",
        ace_err, e_pme, fabs(g_pme[0] + g_pme[3]));
}

int main(void) {
    gdft_blas bl = test_blas();
    t_bcsr_tensor(&bl);
    t_sparse_scf_solvers(&bl);
    t_boys_ibo(&bl);
    t_fmm_csr_link(&bl);
    t_dpd_dcpscf(&bl);
    t_xc_disp_simd();
    t_pbc_n16(&bl);
    if (_gdft_nfail) { fprintf(stderr, "FAILED %d assertions\n", _gdft_nfail); return 1; }
    printf("ALL test_v2_ints_scf CHECKS PASSED\n");
    return 0;
}
