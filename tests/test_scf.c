#include "gdft.h"
#include "test.h"
#include "test_blas.h"

int main(void) {
    gdft_blas bl = test_blas();
    /* Symmetric positive definite overlap S (3x3) and Fock F (3x3) */
    const double S[9] = {
        1.0, 0.2, 0.05,
        0.2, 1.0, 0.15,
        0.05, 0.15, 1.0
    };
    const double F[9] = {
        -1.2, -0.3, -0.1,
        -0.3, -0.5, -0.2,
        -0.1, -0.2, 0.4
    };
    double X[9] = { 0 };
    int64_t m = gdft_scf_orth_d(&bl, 3, S, 1e-8, X, NULL);
    ASSERT_EQ(m, 3);

    /* Verify X^T S X == I */
    double SX[9] = { 0 }, XSX[9] = { 0 };
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 3, 3, 3, 1.0, S, 3, X, 3, 0.0, SX, 3);
    bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, 3, 3, 3, 1.0, X, 3, SX, 3, 0.0, XSX, 3);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            ASSERT_NEAR(XSX[i * 3 + j], i == j ? 1.0 : 0.0, 1e-10);

    /* Diagonalize F in double */
    double C[9] = { 0 }, E[3] = { 0 };
    ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, F, X, C, E), 0);
    ASSERT_TRUE(E[0] < E[1] && E[1] < E[2]);

    /* Density and orbital gradient at self-consistent Fock orbitals */
    const int64_t occ_idx[1] = { 0 };
    const double occ_wt[1] = { 2.0 };
    double fac[3] = { 0 }, D[9] = { 0 }, err[9] = { 0 };
    gdft_scf_dens_d(&bl, 3, 3, 1, C, occ_idx, occ_wt, fac, D);
    gdft_scf_grad_d(&bl, 1, 3, 3, F, D, S, X, err);
    double max_err = 0.0;
    for (int i = 0; i < 9; i++)
        if (fabs(err[i]) > max_err)
            max_err = fabs(err[i]);
    ASSERT_NEAR(max_err, 0.0, 1e-12);

    /* Float32 path + trace_product + sum_spins + max_abs */
    float S_f[9], F_f[9], X_f[9], C_f[9], E_f[3], D_f[9], fac_f[3];
    for (int i = 0; i < 9; i++) {
        S_f[i] = (float)S[i];
        F_f[i] = (float)F[i];
    }
    ASSERT_EQ(gdft_scf_orth_f(&bl, 3, S_f, 1e-6f, X_f), 3);
    ASSERT_EQ(gdft_scf_diag_f(&bl, 1, 3, 3, F_f, X_f, C_f, E_f), 0);
    const float wt_f[1] = { sqrtf(2.0f) };
    gdft_scf_dens_f(&bl, 3, 3, 1, C_f, occ_idx, wt_f, fac_f, D_f);
    double nelec = gdft_scf_tr_f(9, D_f, S_f);
    ASSERT_NEAR(nelec, 2.0, 1e-5);
    ASSERT_NEAR(gdft_scf_max_f(9, F_f), 1.2f, 1e-6);

    float spin_pair[2 * 4] = { 1, 2, 3, 4, 5, 6, 7, 8 }, spin_sum[4] = { 0 };
    gdft_scf_sspin_f(2, 4, spin_pair, spin_sum);
    ASSERT_NEAR(spin_sum[0], 6.0f, 1e-6);
    ASSERT_NEAR(spin_sum[3], 12.0f, 1e-6);

    /* Level shift & orth_occ */
    float f_sh[9] = { 0 };
    gdft_scf_lsh_f(&bl, 1, 3, F_f, D_f, S_f, 0.5f, 2.0f, f_sh);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            ASSERT_NEAR(f_sh[i * 3 + j], f_sh[j * 3 + i], 1e-5);

    float C_orth[9] = { 0 };
    ASSERT_EQ(gdft_scf_oocc_f(&bl, 3, 3, 1, C_f, S_f, C_orth), 0);

    /* Triangular transpose multiply: X <- R^T * X */
    const double R2[4] = { 2.0, 3.0, 0.0, 4.0 };
    double X2[4] = { 1.0, 2.0, 5.0, 6.0 };
    ASSERT_EQ(gdft_tri_tmul(&bl, 2, 2, R2, 1, X2), 0);
    ASSERT_NEAR(X2[0], 2.0, 1e-12);
    ASSERT_NEAR(X2[1], 4.0, 1e-12);
    ASSERT_NEAR(X2[2], 3.0 * 1.0 + 4.0 * 5.0, 1e-12);
    ASSERT_NEAR(X2[3], 3.0 * 2.0 + 4.0 * 6.0, 1e-12);

    /* DIIS extrapolation */
    double v0[3] = { 1.0, 2.0, 3.0 }, v1[3] = { 2.0, 4.0, 6.0 };
    double e0[3] = { 1.0, 0.0, 0.0 }, e1[3] = { -1.0, 0.0, 0.0 };
    const double *vs[2] = { v0, v1 }, *es[2] = { e0, e1 };
    double vout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 3, 3, vs, es, vout), 0);
    ASSERT_NEAR(vout[0], 1.5, 1e-10);
    ASSERT_NEAR(vout[1], 3.0, 1e-10);
    ASSERT_NEAR(vout[2], 4.5, 1e-10);
    /* Float DIIS, grad_f (nspin=2), diag_f/d (nspin=2), orth_occ_f (occ=0) */
    float fv0[3] = { 1.0f, 2.0f, 3.0f }, fv1[3] = { 2.0f, 4.0f, 6.0f };
    float fe0[3] = { 1.0f, 0.0f, 0.0f }, fe1[3] = { -1.0f, 0.0f, 0.0f };
    const float *fvs[2] = { fv0, fv1 }, *fes[2] = { fe0, fe1 };
    float fvout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_f(&bl, 2, 3, 3, fvs, fes, fvout), 0);
    ASSERT_NEAR(fvout[0], 1.5f, 1e-5);
    ASSERT_NEAR(fvout[1], 3.0f, 1e-5);

    const float fock2f[8] = { 1.0f, 0.2f, 0.2f, 2.0f, 0.5f, -0.1f, -0.1f, 1.5f };
    const float x2f[8] = { 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f };
    const float ovlp2f[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float dm2f[8] = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };
    float coeff2f[8] = { 0 }, evals2f[4] = { 0 }, grad2f[8] = { 0 };
    ASSERT_EQ(gdft_scf_diag_f(&bl, 2, 2, 2, fock2f, x2f, coeff2f, evals2f), 0);
    ASSERT_TRUE(evals2f[0] < evals2f[1] && evals2f[2] < evals2f[3]);
    gdft_scf_grad_f(&bl, 2, 2, 2, fock2f, dm2f, ovlp2f, x2f, grad2f);
    ASSERT_NEAR(grad2f[0], 0.0f, 1e-6);
    ASSERT_NEAR(grad2f[1], -0.2f, 1e-5);
    ASSERT_NEAR(grad2f[2], 0.2f, 1e-5);

    const double fock2d[8] = { 1.0, 0.2, 0.2, 2.0, 0.5, -0.1, -0.1, 1.5 };
    const double x2d[8] = { 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0 };
    double coeff2d[8] = { 0 }, evals2d[4] = { 0 };
    ASSERT_EQ(gdft_scf_diag_d(&bl, 2, 2, 2, fock2d, x2d, coeff2d, evals2d), 0);
    ASSERT_TRUE(evals2d[0] < evals2d[1] && evals2d[2] < evals2d[3]);

    float orth0[4] = { 0 };
    ASSERT_EQ(gdft_scf_oocc_f(&bl, 2, 2, 0, x2f, ovlp2f, orth0), 0);
    ASSERT_NEAR(orth0[0], 1.0f, 1e-6);

    /* ROKS effective Fock & gradient (n=3, m=3, closed=1, open_stop=2) */
    const float fa3[9] = { 1.0f, 0.1f, 0.2f, 0.1f, 2.0f, 0.3f, 0.2f, 0.3f, 3.0f };
    const float fb3[9] = { 1.2f, 0.2f, 0.1f, 0.2f, 2.5f, 0.4f, 0.1f, 0.4f, 3.2f };
    const float id3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    float eff3[9] = { 0 }, roks_err[9] = { 0 };
    gdft_scf_roks_f(&bl, 3, 3, 1, 2, fa3, fb3, id3, id3, id3, eff3, roks_err);
    for (int i = 0; i < 3; i++) {
        ASSERT_NEAR(roks_err[i * 3 + i], 0.0f, 1e-6);
        for (int j = 0; j < i; j++) {
            ASSERT_NEAR(eff3[i * 3 + j], eff3[j * 3 + i], 1e-6);
            ASSERT_NEAR(roks_err[i * 3 + j], -roks_err[j * 3 + i], 1e-6);
        }
    }

    /* DF exchange (gdft_df_ex_f) */
    const float df_facs[8] = { 1.0f, 0.0f, 0.0f, 0.5f, 0.0f, 1.0f, 1.0f, 0.0f };
    const float df_c[2] = { 1.0f, 1.0f };
    double df_ex[4] = { 0 };
    ASSERT_EQ(gdft_df_ex_f(&bl, 2, 2, 1, df_facs, df_c, 1, 1, df_ex), 0);
    ASSERT_NEAR(df_ex[0], 2.0, 1e-5);
    ASSERT_NEAR(df_ex[1], 1.5, 1e-5);
    ASSERT_NEAR(df_ex[3], 1.25, 1e-5);

    /* COSX vecs, acc, sym, scr_pairs */
    const int64_t cosx_idx[2] = { 0, 1 };
    const float cosx_vals[6] = { 1.0f, 0.5f, 0.2f, 0.1f, 1.0f, 0.3f };
    const float cosx_df[6] = { 0.8f, 0.4f, 0.1f, 0.2f, 0.9f, 0.4f };
    const float cosx_wts[3] = { 0.5f, 0.5f, 0.5f };
    float cosx_vecs[2 * 2 * 2 * 3] = { 0 };
    gdft_cosx_vecs(&bl, 2, 2, 2, 3, dm2f, cosx_idx, cosx_vals, cosx_df, cosx_vecs);
    float cosx_out[8] = { 0 };
    gdft_cosx_acc(&bl, 2, 2, 2, 3, cosx_idx, cosx_vals, cosx_df, cosx_wts, cosx_vecs, cosx_out);
    gdft_cosx_sym(2, 2, cosx_out);
    ASSERT_NEAR(cosx_out[1], cosx_out[2], 1e-6);
    const int64_t fn_sh[2] = { 0, 1 }, sh0[3] = { 0, 0, 1 }, sh1[3] = { 0, 1, 1 };
    const float pbounds[4] = { 1.0f, 0.5f, 0.5f, 1.0f }; /* (nshells, nshells) */
    int64_t kept0[3] = { 0 }, kept1[3] = { 0 };
    int64_t nkept = gdft_cosx_pairs(4, 2, 3, cosx_vecs, 2, fn_sh, 3, sh0, sh1, pbounds, 1e-4f, kept0, kept1);
    ASSERT_TRUE(nkept > 0 && nkept <= 3);

    /* sum_spins nspin=0 branch */
    float sum_dummy[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    gdft_scf_sspin_f(0, 4, sum_dummy, sum_dummy);
    ASSERT_NEAR(sum_dummy[0], 1.0f, 1e-6);

    return _gdft_nfail ? 1 : 0;
}
