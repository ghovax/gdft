#include "gdft.h"
#include "test.h"
#include "test_blas.h"

int main(void) {
    Blas bl = test_blas();
    /* Symmetric positive definite overlap S (3x3) and Fock F (3x3) */
    const double S[9] = {
        1.0, 0.2, 0.05,
        0.2, 1.0, 0.15,
        0.05, 0.15, 1.0
    };
    const double F[9] = {
        -1.2, -0.3, -0.1,
        -0.3, -0.5, -0.2,
        -0.1, -0.2,  0.4
    };
    double X[9] = {0};
    int64_t m = gdft_scf_orth_d(&bl, 3, S, 1e-8, X);
    ASSERT_EQ(m, 3);

    /* Verify X^T S X == I */
    double SX[9] = {0}, XSX[9] = {0};
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 3, 3, 3, 1.0, S, 3, X, 3, 0.0, SX, 3);
    bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, 3, 3, 3, 1.0, X, 3, SX, 3, 0.0, XSX, 3);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            ASSERT_NEAR(XSX[i * 3 + j], i == j ? 1.0 : 0.0, 1e-10);

    /* Diagonalize F in double */
    double C[9] = {0}, E[3] = {0};
    ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, F, X, C, E), 0);
    ASSERT_TRUE(E[0] < E[1] && E[1] < E[2]);

    /* Density and orbital gradient at self-consistent Fock orbitals */
    const int64_t occ_idx[1] = {0};
    const double occ_wt[1] = {2.0};
    double fac[3] = {0}, D[9] = {0}, err[9] = {0};
    gdft_scf_dens_d(&bl, 3, 3, 1, C, occ_idx, occ_wt, fac, D);
    gdft_scf_grad_d(&bl, 1, 3, 3, F, D, S, X, err);
    double max_err = 0.0;
    for (int i = 0; i < 9; i++)
        if (fabs(err[i]) > max_err) max_err = fabs(err[i]);
    ASSERT_NEAR(max_err, 0.0, 1e-12);

    /* Float32 path + trace_product + sum_spins */
    float S_f[9], F_f[9], X_f[9], C_f[9], E_f[3], D_f[9], fac_f[3];
    for (int i = 0; i < 9; i++) { S_f[i] = (float)S[i]; F_f[i] = (float)F[i]; }
    ASSERT_EQ(gdft_scf_orth_f(&bl, 3, S_f, 1e-6f, X_f), 3);
    ASSERT_EQ(gdft_scf_diag_f(&bl, 1, 3, 3, F_f, X_f, C_f, E_f), 0);
    const float wt_f[1] = {sqrtf(2.0f)};
    gdft_scf_dens_f(&bl, 3, 3, 1, C_f, occ_idx, wt_f, fac_f, D_f);
    double nelec = gdft_scf_tr_f(9, D_f, S_f);
    ASSERT_NEAR(nelec, 2.0, 1e-5);

    /* DIIS extrapolation */
    double v0[3] = {1.0, 2.0, 3.0}, v1[3] = {2.0, 4.0, 6.0};
    double e0[3] = {1.0, 0.0, 0.0}, e1[3] = {-1.0, 0.0, 0.0};
    const double *vs[2] = {v0, v1}, *es[2] = {e0, e1};
    double vout[3] = {0};
    ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 3, 3, vs, es, vout), 0);
    ASSERT_NEAR(vout[0], 1.5, 1e-10);
    ASSERT_NEAR(vout[1], 3.0, 1e-10);
    ASSERT_NEAR(vout[2], 4.5, 1e-10);
    return _gdft_test_failures ? 1 : 0;
}
