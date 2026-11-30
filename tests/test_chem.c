#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* 3-body dispersion */
    const float x[3 * 3] = { 0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f };
    const float dist[9] = { 0.0f, 3.0f, 3.0f, 3.0f, 0.0f, 4.24264f, 3.0f, 4.24264f, 0.0f };
    const float c6[9] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    const float slp[9] = { 0 };
    const float radii[9] = { 1.0f, 2.0f, 2.0f, 2.0f, 1.0f, 2.0f, 2.0f, 2.0f, 1.0f };
    float e = 0.0f, grad[9] = { 0 }, dcn[3] = { 0 };
    ASSERT_EQ(gdft_3body(3, x, dist, c6, slp, radii, 1.0f, 1.0f, 16.0f, 1, &e, grad, dcn), 0);
    ASSERT_TRUE(e > 0.0f);

    /* gdft_erf */
    const float erf_in[3] = { 0.0f, 1.0f, -1.0f };
    float erf_out[3] = { 0 };
    gdft_erf(erf_in, 3, erf_out);
    ASSERT_NEAR(erf_out[0], 0.0f, 1e-6);
    ASSERT_NEAR(erf_out[1], erff(1.0f), 1e-5);
    ASSERT_NEAR(erf_out[2], -erf_out[1], 1e-6);

    /* gCP and SRB energy + finite-difference gradient */
    const int64_t nums[2] = { 1, 1 };
    const float xyz2[6] = { 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f };
    const float slater[1] = { 1.2f }, incomp[1] = { 0.5f }, vcnt[1] = { 1.0f };
    double e_gcp = 0.0, e_srb = 0.0;
    float g_gcp[6] = { 0 }, g_srb[6] = { 0 };
    ASSERT_EQ(gdft_gcp_e_grad(2, nums, xyz2, slater, incomp, vcnt, 0.5f, 1.0f, 1.0f, 1.0f, 10.0f, 1e-8f, &e_gcp, g_gcp), 0);
    ASSERT_TRUE(e_gcp > 0.0);

    const float srb_rad[1] = { 1.5f };
    ASSERT_EQ(gdft_srb_e_grad(2, nums, xyz2, srb_rad, 0.1f, 2.0f, 10.0f, &e_srb, g_srb), 0);
    ASSERT_TRUE(e_srb < 0.0);
    const float h = 1e-3f;
    for (int ax = 0; ax < 3; ax++) {
        float xp[6], xm[6], gp[6], gm[6];
        memcpy(xp, xyz2, sizeof(xp));
        memcpy(xm, xyz2, sizeof(xm));
        xp[ax] += h;
        xm[ax] -= h;
        double ep = 0, em = 0;
        gdft_srb_e_grad(2, nums, xp, srb_rad, 0.1f, 2.0f, 10.0f, &ep, gp);
        gdft_srb_e_grad(2, nums, xm, srb_rad, 0.1f, 2.0f, 10.0f, &em, gm);
        ASSERT_NEAR(g_srb[ax], (ep - em) / (2.0 * h), 1e-3);
        ASSERT_NEAR(g_srb[ax] + g_srb[3 + ax], 0.0f, 1e-6);
    }

    /* Model Hessian (Lindh-type): 2 atoms -> symmetric 6x6, translational invariance */
    const float mhess_exp[1] = { 1.0f }, mhess_ref[1] = { 1.5f };
    float mhess[36] = { 0 };
    ASSERT_EQ(gdft_chem_mhess(2, nums, xyz2, 0.45f, 0.15f, 0.005f, mhess_exp, mhess_ref, 1e-6f, 1e-4f, 1e-4f, mhess), 0);
    ASSERT_TRUE(mhess[0] > 0.0f);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            ASSERT_NEAR(mhess[i * 6 + j], mhess[j * 6 + i], 1e-6);
    for (int ax = 0; ax < 3; ax++)
        ASSERT_NEAR(mhess[0 * 6 + ax] + mhess[0 * 6 + 3 + ax], 0.0f, 1e-6);

    /* Symmetry: inert_axes, match_op, pair_map / reduce / expand on H2O-like C2v */
    const int64_t h2o_z[3] = { 8, 1, 1 };
    const float h2o_m[3] = { 16.0f, 1.0f, 1.0f };
    const float h2o_x[9] = { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f };
    float ctr[3] = { 0 }, ievals[3] = { 0 }, iaxes[9] = { 0 };
    ASSERT_EQ(gdft_chem_iaxes(3, h2o_x, h2o_m, &bl, ctr, ievals, iaxes), 0);
    /* C2 rotation about y-axis: diag(-1, 1, -1) swaps atoms 1 and 2 */
    const float c2y[9] = { -1, 0, 0, 0, 1, 0, 0, 0, -1 };
    int64_t perm[3] = { 0 };
    float rmsd = 1.0f;
    ASSERT_EQ(gdft_chem_mop(3, h2o_x, h2o_z, c2y, 1e-4f, perm, &rmsd), 1);
    ASSERT_NEAR(rmsd, 0.0f, 1e-6);
    ASSERT_EQ(perm[0], 0);
    ASSERT_EQ(perm[1], 2);
    ASSERT_EQ(perm[2], 1);

    int64_t label[45] = { 0 }, rep[90] = { 0 }, nrep = 0;
    float sign[45] = { 0 };
    ASSERT_EQ(gdft_chem_pmap(3, 1, perm, c2y, label, sign, rep, &nrep), 0);
    float mat9[81] = { 0 }, uniq[45] = { 0 }, exp_mat[81] = { 0 };
    for (int i = 0; i < 9; i++)
        mat9[i * 9 + i] = 1.0f;
    ASSERT_EQ(gdft_chem_pred(9, nrep, label, sign, mat9, uniq), 0);
    ASSERT_EQ(gdft_chem_pexp(9, label, sign, uniq, exp_mat), 0);
    for (int i = 0; i < 81; i++)
        ASSERT_NEAR(exp_mat[i], mat9[i], 1e-5);

    /* Candidate axes and coordinate transforms */
    float cand_axes[32 * 3] = { 0 };
    int64_t naxes = 0;
    ASSERT_EQ(gdft_chem_caxes(3, h2o_x, &bl, 1e-4f, 32, cand_axes, &naxes), 0);
    ASSERT_TRUE(naxes >= 3);
    for (int64_t k = 0; k < naxes; k++) {
        float norm2 = cand_axes[k * 3] * cand_axes[k * 3] + cand_axes[k * 3 + 1] * cand_axes[k * 3 + 1] + cand_axes[k * 3 + 2] * cand_axes[k * 3 + 2];
        ASSERT_NEAR(norm2, 1.0f, 1e-5);
    }
    float xform_out[9] = { 0 };
    const float sh3[3] = { 1.0f, -2.0f, 0.5f };
    ASSERT_EQ(gdft_chem_xform(3, h2o_x, c2y, sh3, xform_out), 0);
    ASSERT_NEAR(xform_out[0], 1.0f, 1e-6);
    ASSERT_NEAR(xform_out[1], -2.0f, 1e-6);
    ASSERT_NEAR(xform_out[2], 0.5f, 1e-6);
    ASSERT_EQ(gdft_chem_xform(3, h2o_x, c2y, NULL, xform_out), 0);
    ASSERT_NEAR(xform_out[3], -1.0f, 1e-6);

    /* Displacement symmetry map (identity + C2y) */
    const int64_t perms2[6] = { 0, 1, 2, 0, 2, 1 };
    const float rots2[18] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, 1, 0, 0, 0, -1 };
    int64_t disp_rep[9] = { 0 }, n_disp_rep = 0, disp_slot[9] = { 0 }, disp_op[9] = { 0 };
    float disp_sign[9] = { 0 };
    ASSERT_EQ(gdft_chem_dmap(3, 2, perms2, rots2, disp_rep, &n_disp_rep, disp_slot, disp_sign, disp_op), 0);
    ASSERT_TRUE(n_disp_rep > 0 && n_disp_rep < 9);

    /* 4-atom non-planar model Hessian (exercises bonds, angles, torsions) */
    const int64_t z4[4] = { 6, 6, 1, 1 };
    const float x4[12] = { 0.0f, 0.0f, 0.0f, 2.5f, 0.0f, 0.0f, -0.5f, 1.5f, 0.3f, 3.0f, 0.3f, 1.5f };
    const float exp4[6] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    const float ref4[6] = { 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f };
    float hess4[144] = { 0 };
    ASSERT_EQ(gdft_chem_mhess(4, z4, x4, 0.45f, 0.15f, 0.05f, exp4, ref4, 1e-6f, 1e-4f, 1e-4f, hess4), 0);
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++)
            ASSERT_NEAR(hess4[i * 12 + j], hess4[j * 12 + i], 1e-5);
    for (int ax = 0; ax < 3; ax++) {
        float col_sum = 0.0f;
        for (int a = 0; a < 4; a++)
            col_sum += hess4[0 * 12 + a * 3 + ax];
        ASSERT_NEAR(col_sum, 0.0f, 1e-4);
    }

    return _gdft_nfail ? 1 : 0;
}
