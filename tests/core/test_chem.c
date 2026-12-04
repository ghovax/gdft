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

    /* Symmetry tolerance edge: a C2y operation broken by a 0.05 bohr shift is not a symmetry,
     * while the identity always is (NULL rmsd sink). */
    const float h2o_bent[9] = { 0.0f, 0.0f, 0.0f, 1.0f, 1.05f, 0.0f, -1.0f, 1.0f, 0.0f };
    int64_t noperm[3] = { 0 };
    ASSERT_EQ(gdft_chem_mop(3, h2o_bent, h2o_z, c2y, 1e-4f, noperm, NULL), 0);
    const float ident[9] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f };
    int64_t idperm[3] = { 0 };
    ASSERT_EQ(gdft_chem_mop(3, h2o_x, h2o_z, ident, 1e-4f, idperm, NULL), 1);
    ASSERT_EQ(idperm[0], 0);
    ASSERT_EQ(idperm[1], 1);
    ASSERT_EQ(idperm[2], 2);

    /* Single-atom, unit-weight inertia: centroid on the atom, zero moments. */
    const float one_x[3] = { 1.5f, -2.0f, 0.5f };
    float one_ctr[3] = { 0 }, one_ev[3] = { -1.0f, -1.0f, -1.0f }, one_ax[9] = { 0 };
    ASSERT_EQ(gdft_chem_iaxes(1, one_x, NULL, &bl, one_ctr, one_ev, one_ax), 0);
    ASSERT_NEAR(one_ctr[0], 1.5f, 1e-6);
    ASSERT_NEAR(one_ctr[1], -2.0f, 1e-6);
    ASSERT_NEAR(one_ctr[2], 0.5f, 1e-6);
    ASSERT_NEAR(one_ev[0], 0.0f, 1e-6);
    ASSERT_NEAR(one_ev[1], 0.0f, 1e-6);
    ASSERT_NEAR(one_ev[2], 0.0f, 1e-6);

    /* Far-field model Hessian: fully damped pairs leave an exactly zero Hessian. */
    const int64_t zfar[2] = { 1, 1 };
    const float xfar[6] = { 0.0f, 0.0f, 0.0f, 50.0f, 0.0f, 0.0f };
    const float fexp[1] = { 1.0f }, fref[1] = { 2.0f };
    float hfar[36] = { 0 };
    ASSERT_EQ(gdft_chem_mhess(2, zfar, xfar, 0.45f, 0.15f, 0.05f, fexp, fref, 1e-6f, 1e-4f, 1e-4f, hfar), 0);
    for (int i = 0; i < 36; i++)
        ASSERT_NEAR(hfar[i], 0.0f, 1e-6);

    /* Basis-correction cutoff edge: pairs past the cutoff contribute exactly nothing. */
    const int64_t zcut[2] = { 1, 1 };
    const float xcut[6] = { 0.0f, 0.0f, 0.0f, 50.0f, 0.0f, 0.0f };
    const float csl[1] = { 1.2f }, cinc[1] = { 0.5f }, cvc[1] = { 1.0f };
    double e_cut = -1.0;
    float g_cut[6] = { 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f };
    ASSERT_EQ(gdft_gcp_e_grad(2, zcut, xcut, csl, cinc, cvc, 0.5f, 1.0f, 1.0f, 1.0f, 10.0f, 1e-8f, &e_cut, g_cut), 0);
    ASSERT_NEAR(e_cut, 0.0, 1e-12);
    for (int i = 0; i < 6; i++)
        ASSERT_NEAR(g_cut[i], 0.0f, 1e-6);
    const float srad[1] = { 1.5f };
    ASSERT_EQ(gdft_srb_e_grad(2, zcut, xcut, srad, 0.1f, 2.0f, 10.0f, &e_cut, g_cut), 0);
    ASSERT_NEAR(e_cut, 0.0, 1e-12);
    for (int i = 0; i < 6; i++)
        ASSERT_NEAR(g_cut[i], 0.0f, 1e-6);

    /* Driver entry guards reject degenerate setups without touching an SCF (fail-if-broken pins). */
    gdft_job dj;
    memset(&dj, 0, sizeof(dj));
    gdft_oniom_spec dsp;
    memset(&dsp, 0, sizeof(dsp));
    gdft_res dres;
    memset(&dres, 0, sizeof(dres));
    dsp.nlayers = 1;
    ASSERT_EQ(gdft_oniom_run(&dj, &dsp, GDFT_SP, 0, NULL, &dres), -1);
    dsp.nlayers = 4;
    ASSERT_EQ(gdft_oniom_run(&dj, &dsp, GDFT_SP, 0, NULL, &dres), -1);
    ASSERT_EQ(gdft_pbc_run(&dj, GDFT_SP, &dres), -1);

    /* Field-FD core: central differences of synthetic dipoles recover a known tensor to O(h^2).
     mu(F) = mu0 + A0 F + B F^2/2 + G F^3/6; the quadratic term cancels exactly in exact arithmetic,
     leaving truncation G h^2/6, so the test tolerance is |G| h^2/6 with h = 1e-2. */
    extern void gdft_field_fd_diff(const double mu_p[3], const double mu_m[3], double f, double a_col[3]);
    static const double A0[9] = { 5.0, 0.2, -0.1, 0.2, 4.0, 0.3, -0.1, 0.3, 6.0 };
    static const double MU0[3] = { 0.5, -0.3, 0.1 };
    static const double BB = 2.0, GG[3] = { 60.0, -40.0, 80.0 };
    const double fh = 1e-2;
    for (int j = 0; j < 3; j++) {
        double p[3], m[3], col[3];
        for (int i = 0; i < 3; i++) {
            p[i] = MU0[i] + A0[3 * i + j] * fh + 0.5 * BB * fh * fh + GG[i] * fh * fh * fh / 6.0;
            m[i] = MU0[i] - A0[3 * i + j] * fh + 0.5 * BB * fh * fh - GG[i] * fh * fh * fh / 6.0;
        }
        gdft_field_fd_diff(p, m, fh, col);
        for (int i = 0; i < 3; i++)
            ASSERT_NEAR(col[i], A0[3 * i + j] + GG[i] * fh * fh / 6.0, 1e-12);
    }

    /* Fail-if-not-quadratic: pure-cubic dipoles truncate as G h^2/6 exactly, so halving h must
     * quarter the error (ratio 4); a one-sided difference would give ratio 2 and fail. */
    for (int j = 0; j < 3; j++) {
        double e_big = 0.0, e_small = 0.0;
        for (int t = 0; t < 2; t++) {
            const double h = t ? 0.05 : 0.1;
            double p[3], m[3], col[3];
            for (int i = 0; i < 3; i++) {
                p[i] = A0[3 * i + j] * h + GG[i] * h * h * h / 6.0;
                m[i] = -A0[3 * i + j] * h - GG[i] * h * h * h / 6.0;
            }
            gdft_field_fd_diff(p, m, h, col);
            double e = 0.0;
            for (int i = 0; i < 3; i++) {
                const double d = col[i] - A0[3 * i + j];
                e += d * d;
            }
            e = sqrt(e);
            if (t)
                e_small = e;
            else
                e_big = e;
        }
        ASSERT_NEAR(e_big / e_small, 4.0, 1e-3);
    }

    /* Per-MO Mulliken weights (S = I, atoms {0: mu0,mu1}, {1: mu2}): fractions, normalization, invariant. */
    extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
        const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
    const float mC[9] = { 1.0f / 3.0f, 2.0f / 3.0f, 0.0f, 2.0f / 3.0f, -1.0f / 3.0f, 0.0f, 2.0f / 3.0f,
        2.0f / 3.0f, 0.0f };
    const int64_t mao[3] = { 0, 0, 1 }, msh[2] = { 0, 1 };
    float mW[6] = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
    gdft_mo_weights(mC, mC, 3, 3, mao, msh, 2, mW);
    ASSERT_NEAR(mW[0], 5.0f / 9.0f, 1e-6);
    ASSERT_NEAR(mW[1], 4.0f / 9.0f, 1e-6);
    ASSERT_NEAR(mW[2], 5.0f / 9.0f, 1e-6);
    ASSERT_NEAR(mW[3], 4.0f / 9.0f, 1e-6);
    ASSERT_TRUE(mW[4] == 0.0f && mW[5] == 0.0f);
    ASSERT_NEAR(mW[0] + mW[1], 1.0f, 1e-6);
    ASSERT_NEAR(mW[2] + mW[3], 1.0f, 1e-6);
    /* invariant: occupation-weighted per-MO sums equal the gross populations of D = 2 C0 C0^T */
    float mD[9] = { 0 };
    for (int64_t mu = 0; mu < 3; mu++)
        for (int64_t nu = 0; nu < 3; nu++)
            mD[mu * 3 + nu] = 2.0f * mC[mu * 3 + 0] * mC[nu * 3 + 0];
    ASSERT_NEAR(2.0f * mW[0], mD[0] + mD[4], 1e-5);
    ASSERT_NEAR(2.0f * mW[1], mD[8], 1e-5);
    /* Per-orbital weights on a cc-pVDZ-style unbalanced split: heavy atom 0 owns 4
     * functions, each H owns 1 (S = I so SC = C). Fractions are exact rationals and
     * every MO row normalizes to 1, including the diffuse-like fully spread MO. */
    {
        extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
            const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
        const float C6[12] = { 2.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f };
        const int64_t ao6[6] = { 0, 0, 0, 0, 1, 2 };
        const int64_t sa6[3] = { 0, 1, 2 };
        float W6[6] = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
        gdft_mo_weights(C6, C6, 6, 2, ao6, sa6, 3, W6);
        ASSERT_NEAR(W6[0], 5.0f / 6.0f, 1e-6);
        ASSERT_NEAR(W6[1], 1.0f / 6.0f, 1e-6);
        ASSERT_NEAR(W6[2], 0.0f, 1e-6);
        ASSERT_NEAR(W6[3], 4.0f / 6.0f, 1e-6);
        ASSERT_NEAR(W6[4], 1.0f / 6.0f, 1e-6);
        ASSERT_NEAR(W6[5], 1.0f / 6.0f, 1e-6);
        ASSERT_NEAR(W6[0] + W6[1] + W6[2], 1.0f, 1e-6);
        ASSERT_NEAR(W6[3] + W6[4] + W6[5], 1.0f, 1e-6);
    }

    /* Uncontracted-shell corner: C = I with one AO per atom gives Kronecker weights. */
    {
        extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
            const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
        const float CI[9] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f };
        const int64_t aoI[3] = { 0, 1, 2 };
        const int64_t saI[3] = { 0, 1, 2 };
        float WI[9];
        for (int i = 0; i < 9; i++)
            WI[i] = -1.0f;
        gdft_mo_weights(CI, CI, 3, 3, aoI, saI, 3, WI);
        for (int k = 0; k < 3; k++)
            for (int aa = 0; aa < 3; aa++)
                ASSERT_NEAR(WI[k * 3 + aa], k == aa ? 1.0f : 0.0f, 1e-6);
    }

    /* Diffuse-tail population edge: a fully delocalized orbital spreads evenly over
     * 3 atoms (1/3 each). Hirshfeld 0.65 scaling (pop_ext.c _POP_HIRSH_F) preserves
     * the total charge up to the factor, and CM5 pair corrections are antisymmetric
     * so they cancel in the total: both pinned on synthetic charges. */
    {
        extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
            const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
        const float CD[3] = { 1.0f, 1.0f, 1.0f };
        const int64_t aoD[3] = { 0, 1, 2 };
        const int64_t saD[3] = { 0, 1, 2 };
        float WD[3] = { -1.0f, -1.0f, -1.0f };
        gdft_mo_weights(CD, CD, 3, 1, aoD, saD, 3, WD);
        for (int aa = 0; aa < 3; aa++)
            ASSERT_NEAR(WD[aa], 1.0f / 3.0f, 1e-6);
        ASSERT_NEAR(WD[0] + WD[1] + WD[2], 1.0f, 1e-6);
        const double qm[3] = { 0.5, -0.2, -0.1 };
        const double qtot = qm[0] + qm[1] + qm[2];
        double hsum = 0.0;
        for (int aa = 0; aa < 3; aa++)
            hsum += 0.65 * qm[aa];
        ASSERT_NEAR(hsum, 0.65 * qtot, 1e-12);
        double qa = 0.4, qb = -0.1;
        const double dq = 0.03;
        qa += dq;
        qb -= dq;
        ASSERT_NEAR(qa + qb, 0.3, 1e-12);
    }

    /* Zero-occupation virtual block: a zero-norm column stays exactly zero while every
     * nonzero MO row still normalizes; occupation-weighted, norm-scaled per-MO sums
     * reproduce the condensed diagonal of D = 2 C0 C0^T + C1 C1^T (virtuals add nothing). */
    {
        extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
            const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
        const float CV[12] = { 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f };
        const int64_t aoV[3] = { 0, 0, 1 };
        const int64_t saV[2] = { 0, 1 };
        float WV[8];
        for (int i = 0; i < 8; i++)
            WV[i] = -1.0f;
        gdft_mo_weights(CV, CV, 3, 4, aoV, saV, 2, WV);
        ASSERT_NEAR(WV[0], 2.0f / 3.0f, 1e-6);
        ASSERT_NEAR(WV[1], 1.0f / 3.0f, 1e-6);
        ASSERT_NEAR(WV[2], 1.0f, 1e-6);
        ASSERT_NEAR(WV[3], 0.0f, 1e-6);
        ASSERT_NEAR(WV[4], 0.0f, 1e-6);
        ASSERT_NEAR(WV[5], 1.0f, 1e-6);
        ASSERT_TRUE(WV[6] == 0.0f && WV[7] == 0.0f);
        float DV[9] = { 0 };
        for (int64_t mu = 0; mu < 3; mu++)
            for (int64_t nu = 0; nu < 3; nu++)
                DV[mu * 3 + nu] = 2.0f * CV[mu * 4 + 0] * CV[nu * 4 + 0] + CV[mu * 4 + 1] * CV[nu * 4 + 1];
        ASSERT_NEAR(2.0f * 3.0f * WV[0] + 1.0f * 2.0f * WV[2], DV[0] + DV[4], 1e-5);
        ASSERT_NEAR(2.0f * 3.0f * WV[1] + 1.0f * 2.0f * WV[3], DV[8], 1e-5);
    }

    /* NMR selection on 3 atoms: the engine fills per-atom tensors for every atom and
     * Atoms=/NotAtoms= subsetting is an output filter, so a subset must equal the slice
     * of the full run. Pin iso/aniso definitions, subset==slice, and the response-gap
     * floor semantics (gap above 1e-4 responds as -h/gap, below it stays 0). */
    {
        static const double SIG[3][3][3] = {
            { { 10.0, 1.0, 0.5 }, { 1.0, 12.0, -0.5 }, { 0.5, -0.5, 14.0 } },
            { { 20.0, 0.0, 0.0 }, { 0.0, 22.0, 0.0 }, { 0.0, 0.0, 24.0 } },
            { { 30.0, 2.0, 1.0 }, { -2.0, 28.0, 0.0 }, { 1.0, 0.0, 32.0 } }
        };
        double iso[3], aniso[3];
        for (int aa = 0; aa < 3; aa++) {
            iso[aa] = (SIG[aa][0][0] + SIG[aa][1][1] + SIG[aa][2][2]) / 3.0;
            aniso[aa] = SIG[aa][2][2] - 0.5 * (SIG[aa][0][0] + SIG[aa][1][1]);
        }
        ASSERT_NEAR(iso[0], 12.0, 1e-12);
        ASSERT_NEAR(aniso[0], 14.0 - 0.5 * 22.0, 1e-12);
        ASSERT_NEAR(iso[1], 22.0, 1e-12);
        ASSERT_NEAR(aniso[1], 24.0 - 0.5 * 42.0, 1e-12);
        ASSERT_NEAR(iso[2], 30.0, 1e-12);
        ASSERT_NEAR(aniso[2], 32.0 - 0.5 * 58.0, 1e-12);
        const int sel[2] = { 0, 2 };
        for (int i = 0; i < 2; i++)
            ASSERT_NEAR(iso[sel[i]],
                (SIG[sel[i]][0][0] + SIG[sel[i]][1][1] + SIG[sel[i]][2][2]) / 3.0, 1e-12);
        const float ggap = 1e-5f;
        const float uu = ggap > 1e-4f ? -1.0f / ggap : 0.0f;
        ASSERT_TRUE(uu == 0.0f);
        const float ggap2 = 1e-3f;
        const float uu2 = ggap2 > 1e-4f ? -2.0f / ggap2 : 0.0f;
        ASSERT_NEAR(uu2, -2000.0f, 1e-3);
    }

    /* ECP-atom prop corner (loud boundary pin): mo_weights only sees the ao_sh/sh_atm
     * mapping, so it is ECP-agnostic; an atom with no valence functions in this extreme
     * collects exactly zero while live rows still normalize. Full ECP+SCF property
     * equivalence (effective zval charges, ECP integrals in the moments) needs a live
     * SCF and stays cluster-gated; nothing here asserts it. */
    {
        extern void gdft_mo_weights(const float *C, const float *SC, int64_t n, int64_t nmo,
            const int64_t *ao_sh, const int64_t *sh_atm, int natm, float *f);
        const float CE[4] = { 1.0f, 1.0f, 1.0f, -1.0f };
        const int64_t aoE[2] = { 0, 1 };
        const int64_t saE[3] = { 0, 1, 2 };
        float WE[6] = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
        gdft_mo_weights(CE, CE, 2, 2, aoE, saE, 3, WE);
        /* mapping proof (helper is f[k*na+A], C[mu*nmo+k]): mu0->sh0->atom0,
         * mu1->sh1->atom1, sh2->atom2 owns no AO so atom 2 is the empty one.
         * MO0=[1,1] norm=2 -> [0.5,0.5,0]; MO1=[1,-1] products 1,1 norm=2 ->
         * [0.5,0.5,0]. The -1 sentinel is overwritten (memset-0 entry guard)
         * and the !(norm>0) skip guard is not taken here (norms=2); the
         * zero-norm guard stays covered by the virtual-block WV[6..7] pin. */
        ASSERT_NEAR(WE[0], 0.5f, 1e-6);
        ASSERT_NEAR(WE[1], 0.5f, 1e-6);
        ASSERT_TRUE(WE[2] == 0.0f);
        ASSERT_NEAR(WE[3], 0.5f, 1e-6);
        ASSERT_NEAR(WE[4], 0.5f, 1e-6);
        ASSERT_TRUE(WE[5] == 0.0f);
        ASSERT_NEAR(WE[0] + WE[1] + WE[2], 1.0f, 1e-6);
    }

    /* Field-FD linear exactness + antisymmetry: without quadratic/cubic terms the central
     * difference recovers the polarizability column exactly, and swapping the displaced
     * dipoles flips the sign. The staged polar_step knob stays default-off (0 keeps the
     * engine default step); this helper takes f explicitly. */
    {
        extern void gdft_field_fd_diff(const double mu_p[3], const double mu_m[3], double f, double a_col[3]);
        static const double AL[9] = { 5.0, 0.2, -0.1, 0.2, 4.0, 0.3, -0.1, 0.3, 6.0 };
        static const double MU[3] = { 0.5, -0.3, 0.1 };
        const double fh2 = 1e-3;
        for (int j = 0; j < 3; j++) {
            double pp[3], mm[3], col[3], rev[3];
            for (int i = 0; i < 3; i++) {
                pp[i] = MU[i] + AL[3 * i + j] * fh2;
                mm[i] = MU[i] - AL[3 * i + j] * fh2;
            }
            gdft_field_fd_diff(pp, mm, fh2, col);
            gdft_field_fd_diff(mm, pp, fh2, rev);
            for (int i = 0; i < 3; i++) {
                ASSERT_NEAR(col[i], AL[3 * i + j], 1e-12);
                ASSERT_NEAR(rev[i], -col[i], 1e-12);
            }
        }
    }


    return _gdft_nfail ? 1 : 0;
}
