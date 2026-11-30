#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

typedef struct {
    int64_t mpoles, slots;
    const float *wts, *pos, *rad, *coeffs;
} bas_t;
typedef struct {
    int64_t atom_cnt, wid;
    const int64_t *nums, *offs, *cnts, *prin_nums, *coul_bal, *light_ovlp,
        *full_core_attr, *pair_quad, *sat_bonds;
    const float *core_chgs, *slater_expn, *resons, *core_rad, *one_ctr, *gto_amps,
        *gto_expn, *gto_ctrs, *pair_expn, *pair_scls, *corr_amps,
        *corr_expn, *gto_corr_amps, *gto_corr_expn,
        *gto_corr_ctrs, *disp_coeffs, *disp_rad, *disp_elec,
        *sat_coeffs, *cov_rad, *bond_tol, *diff_forms;
    bas_t basis[3];
} atoms_t;
typedef struct {
    float feather_cut, feather_steep, ovlp_cut;
} pair_set_t;
typedef struct {
    float sextic_coeff, gen_scl, gen_expn, gto_cut, contact_scl, contact_limit, contact_rat;
} core_const_t;
typedef struct {
    float steep, rad_scl, e_scl, cut;
} disp_const_t;
typedef struct {
    float donor_dist, acc_cut, mid_dist, asym_tol, mid_steep,
        contact_dist, contact_steep, range_dist, range_steep, o2_amp,
        o2_expn, o2_dist, tet_ang, tet_tor, trigonal_ang,
        pyr_tor_span, pyr_ang_span, deriv_step;
} bond_const_t;
typedef struct {
    int64_t atom_cnt;
    const float *scls;
    const int64_t *trigonal_nbrs, *terminal, *pyr, *paired, *donors;
    const float *rad;
} sites_t;
typedef struct {
    int64_t max_iter, diis_space, diis_start, stab_tries, dense_dim, max_sub, dav_iter;
    float e_tol, err_tol, damp, hess_step, asym, stab_tol, eval_tol, ang, precond_flr;
} scf_set_t;
typedef struct {
    const atoms_t *atoms;
    const sites_t *sites;
    const pair_set_t *pairs;
    const core_const_t *core;
    const disp_const_t *disp;
    const bond_const_t *bonds;
    const scf_set_t *scf;
    const gdft_blas *blas;
    const float *e_1c;
    const float *hybrid_dips;
    const float *masses;
    const int64_t *trans;
    int64_t chg, spins, occ[2];
} model_t;

int main(void) {
    gdft_blas bl = test_blas();

    /* Local frame transformation: s (width=1), sp (width=4), spd (width=9) */
    const float disp[3] = { 1.0f, 2.0f, -2.0f };
    const float dist = 3.0f;
    const float s2 = 0.70710678f, s6 = 0.40824829f;
    const float forms[45] = {
        s2, 0, 0, 0, -s2, 0, 0, 0, 0,
        0, 0, s2, 0, 0, 0, s2, 0, 0,
        -s6, 0, 0, 0, -s6, 0, 0, 0, 2.0f * s6,
        0, 0, 0, 0, 0, s2, 0, s2, 0,
        0, s2, 0, s2, 0, 0, 0, 0, 0
    };
    float out1[1] = { 0 }, out4[16] = { 0 }, out9[81] = { 0 };
    gdft_loc_frame(disp, dist, 1, forms, out1);
    ASSERT_NEAR(out1[0], 1.0f, 1e-6);

    gdft_loc_frame(disp, dist, 4, forms, out4);
    ASSERT_NEAR(out4[0], 1.0f, 1e-6);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float dot = 0.0f;
            for (int k = 0; k < 4; k++)
                dot += out4[i * 4 + k] * out4[j * 4 + k];
            ASSERT_NEAR(dot, i == j ? 1.0f : 0.0f, 1e-5);
        }
    }
    for (int k = 0; k < 3; k++)
        ASSERT_NEAR(fabsf(out4[(1 + k) * 4 + 3]), fabsf(disp[k] / dist), 1e-5);

    gdft_loc_frame(disp, dist, 9, forms, out9);
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            float dot = 0.0f;
            for (int k = 0; k < 9; k++)
                dot += out9[i * 9 + k] * out9[j * 9 + k];
            ASSERT_NEAR(dot, i == j ? 1.0f : 0.0f, 1e-5);
        }
    }

    /* Minimal 2-atom H2 model for add_1c, fock, disp, pm7_run, pm7_grad, pm7_hess, lowest_rot */
    const int64_t nums2[2] = { 1, 1 }, offs2[3] = { 0, 1, 2 }, cnts2[2] = { 1, 1 };
    const int64_t prin2[2 * 3] = { 1, 0, 0, 1, 0, 0 };
    const int64_t zeros2[2] = { 0, 0 }, ones2[2] = { 1, 1 }, zeros4[4] = { 0 };
    const float core_chgs2[2] = { 1.0f, 1.0f };
    const float slater2[2 * 3] = { 1.2f, 0.0f, 0.0f, 1.2f, 0.0f, 0.0f };
    const float res2[2 * 3] = { -0.25f, 0.0f, 0.0f, -0.25f, 0.0f, 0.0f };
    const float core_rad2[2] = { 0.5f, 0.5f };
    const float one_c2[2 * 5] = { 0.47f, 0, 0, 0, 0, 0.47f, 0, 0, 0, 0 };
    const float gto_z2[2 * 4] = { 0 };
    const float p_expn2[4] = { 0, 1.0f, 1.0f, 0 }, p_scls2[4] = { 0, 0.5f, 0.5f, 0 };
    const float z4[4] = { 0 };
    const float disp_coeffs2[2] = { 0.15f, 0.15f }, disp_rad2[2] = { 1.5f, 1.5f }, disp_elec2[2] = { 1.0f, 1.0f };
    const float cov_rad2[2] = { 0.32f, 0.32f }, bond_tol2[4] = { 1.3f, 1.3f, 1.3f, 1.3f };

    /* Basis[0..2] for 2 atoms, mpoles=1, slots=1, wid=1 */
    const float bwts2[2] = { 1.0f, 1.0f }, bpos2[2 * 3] = { 0 }, brad2[2] = { 1.0f, 1.0f }, bcoef2[2] = { 1.0f, 1.0f };

    atoms_t atoms2 = { 0 };
    atoms2.atom_cnt = 2;
    atoms2.wid = 1;
    atoms2.nums = nums2;
    atoms2.offs = offs2;
    atoms2.cnts = cnts2;
    atoms2.prin_nums = prin2;
    atoms2.coul_bal = zeros2;
    atoms2.light_ovlp = ones2;
    atoms2.full_core_attr = zeros2;
    atoms2.pair_quad = zeros4;
    atoms2.sat_bonds = zeros2;
    atoms2.core_chgs = core_chgs2;
    atoms2.slater_expn = slater2;
    atoms2.resons = res2;
    atoms2.core_rad = core_rad2;
    atoms2.one_ctr = one_c2;
    atoms2.gto_amps = gto_z2;
    atoms2.gto_expn = gto_z2;
    atoms2.gto_ctrs = gto_z2;
    atoms2.pair_expn = p_expn2;
    atoms2.pair_scls = p_scls2;
    atoms2.corr_amps = z4;
    atoms2.corr_expn = z4;
    atoms2.gto_corr_amps = z4;
    atoms2.gto_corr_expn = z4;
    atoms2.gto_corr_ctrs = z4;
    atoms2.disp_coeffs = disp_coeffs2;
    atoms2.disp_rad = disp_rad2;
    atoms2.disp_elec = disp_elec2;
    atoms2.sat_coeffs = z4;
    atoms2.cov_rad = cov_rad2;
    atoms2.bond_tol = bond_tol2;
    atoms2.diff_forms = forms;
    for (int m = 0; m < 3; m++) {
        atoms2.basis[m].mpoles = 1;
        atoms2.basis[m].slots = 1;
        atoms2.basis[m].wts = bwts2;
        atoms2.basis[m].pos = bpos2;
        atoms2.basis[m].rad = brad2;
        atoms2.basis[m].coeffs = bcoef2;
    }

    const pair_set_t ps = { 20.0f, 2.0f, 30.0f };
    const core_const_t cc = { 0.0f, 0.2f, 1.0f, 20.0f, 1e-4f, 10.0f, 0.3f };
    const disp_const_t dc = { 20.0f, 1.0f, 1.0f, 100.0f };
    const bond_const_t bc = { 2.5f, 8.0f, 5.0f, 0.5f, 4.0f, 2.0f, 4.0f, 7.0f, 2.0f, 0.1f, 1.0f, 5.0f, 1.9f, 1.0f, 2.09f, 0.5f, 0.5f, 1e-3f };
    const float sc_z2[2] = { 0.0f, 0.0f };
    const sites_t sites2 = { 2, sc_z2, zeros2, zeros2, zeros2, zeros2, zeros2, brad2 };
    scf_set_t scf_s = { 40, 4, 1, 1, 100, 10, 10, 1e-6f, 1e-4f, 0.2f, 1e-3f, 1e-3f, 1e-4f, 1e-6f, 0.1f, 1e-3f };
    const float e_1c2[2] = { -0.45f, -0.45f };
    const float hdips2[2 * 1 * 1 * 3] = { 0 };
    const float masses2[2] = { 1.0f, 1.0f };
    const int64_t trans2[2] = { 0, 0 };

    model_t model2 = { &atoms2, &sites2, &ps, &cc, &dc, &bc, &scf_s, &bl, e_1c2, hdips2, masses2, trans2, 0, 1, { 1, 0 } };

    float H2[4] = { 0.0f, -0.35f, -0.35f, 0.0f };
    gdft_pm7_1c(&model2, H2);
    ASSERT_NEAR(H2[0], -0.45f, 1e-6);

    const float dens2[4] = { 1.0f, 1.0f, 1.0f, 1.0f }, rep2[1] = { 0.5f };
    float fock2[4] = { 0 };
    gdft_pm7_fock(&model2, H2, rep2, dens2, 1, fock2);
    ASSERT_NEAR(fock2[1], fock2[2], 1e-5);

    const float xyz_near[6] = { 0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f };
    const float xyz_far[6] = { 0.0f, 0.0f, 0.0f, 6.0f, 0.0f, 0.0f };
    float scr2[6] = { 0 };
    float e_near = gdft_disp(&atoms2, &dc, xyz_near, scr2);
    float e_far = gdft_disp(&atoms2, &dc, xyz_far, scr2);
    ASSERT_TRUE(e_near < 0.0f && e_far < 0.0f && fabsf(e_near) > fabsf(e_far));

    /* Run PM7 SCF + grad + hess on H2 at r=1.4 bohr */
    const float xyz_h2[6] = { 0.0f, 0.0f, 0.0f, 1.4f, 0.0f, 0.0f };
    float summary[5] = { 0 }, d_h2[4] = { 0 }, c_h2[4] = { 0 }, oe_h2[2] = { 0 }, f_h2[4] = { 0 }, dip_h2[3] = { 0 }, g_h2[6] = { 0 };
    int64_t conv = 0, niter = 0;
    gdft_pm7_run(&model2, xyz_h2, NULL, 1, summary, d_h2, c_h2, oe_h2, f_h2, dip_h2, g_h2, &conv, &niter);
    ASSERT_EQ(conv, 1);
    ASSERT_TRUE(isfinite(summary[0]) && niter > 0);
    /* Symmetry: grad[0] == -grad[3] */
    ASSERT_NEAR(g_h2[0] + g_h2[3], 0.0f, 1e-4);

    /* Restart & lowest_rot */
    float rot_h2[4] = { 0 };
    float curv_h2 = gdft_pm7_lrot(&model2, xyz_h2, c_h2, oe_h2, 0.05f, 1, rot_h2);
    ASSERT_TRUE(isfinite(curv_h2));
    gdft_pm7_run(&model2, xyz_h2, d_h2, 1, summary, d_h2, c_h2, oe_h2, f_h2, dip_h2, NULL, &conv, &niter);
    ASSERT_EQ(conv, 1);

    float g_h2_chk[6] = { 0 }, hess_h2[36] = { 0 };
    gdft_pm7_grad(&model2, xyz_h2, d_h2, 1, g_h2_chk);
    ASSERT_NEAR(g_h2_chk[0], g_h2[0], 1e-5);
    gdft_pm7_hess(&model2, xyz_h2, d_h2, 1, hess_h2);
    ASSERT_NEAR(hess_h2[0 * 6 + 3], hess_h2[3 * 6 + 0], 1e-5);

    /* 4-atom O-H ... O-H sp/s model: pair_ints, core_rep (gen + param), coul_ex, pair_grad, hbonds, RHF/UHF, Davidson */
    const int64_t nums4[4] = { 8, 1, 8, 1 }, offs4[5] = { 0, 4, 5, 9, 10 }, cnts4[4] = { 4, 1, 4, 1 };
    const int64_t prin4[4 * 3] = { 2, 2, 0, 1, 0, 0, 2, 2, 0, 1, 0, 0 };
    const int64_t cbal4[4] = { 1, 0, 1, 0 }, lov4[4] = { 0, 1, 0, 1 }, fca4[4] = { 1, 0, 1, 0 };
    const int64_t pq4[16] = { 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 };
    const int64_t sat4[4] = { 0, 0, 0, 0 };
    const float chgs4[4] = { 6.0f, 1.0f, 6.0f, 1.0f };
    const float slater4[4 * 3] = { 2.2f, 2.0f, 0, 1.2f, 0, 0, 2.2f, 2.0f, 0, 1.2f, 0, 0 };
    const float res4[4 * 3] = { -0.8f, -0.5f, 0, -0.25f, 0, 0, -0.8f, -0.5f, 0, -0.25f, 0, 0 };
    const float crad4[4] = { 0.4f, 0.3f, 0.4f, 0.3f };
    float oc4[4 * 256] = { 0 };
    for (int a = 0; a < 4; a++) {
        float *o = oc4 + a * 256;
        for (int i = 0; i < 4; i++)
            o[((i * 4 + i) * 4 + i) * 4 + i] = 0.5f;
    }
    float gto_a4[4 * 4] = { 0 }, gto_e4[4 * 4] = { 0 }, gto_c4[4 * 4] = { 0 };
    gto_a4[0] = 0.05f;
    gto_e4[0] = 2.0f;
    gto_c4[0] = 1.5f;
    float pe4[16] = { 0 }, ps4[16] = { 0 }, ca4[16] = { 0 }, ce4[16] = { 0 }, gca4[16] = { 0 }, gce4[16] = { 0 }, gcc4[16] = { 0 };
    /* Pair (0,1): pair_scls == 0 (gen branch); pair (2,3) & (0,2): pair_scls != 0 */
    ps4[2 * 4 + 3] = ps4[3 * 4 + 2] = 0.5f;
    pe4[2 * 4 + 3] = pe4[3 * 4 + 2] = 1.0f;
    ps4[0 * 4 + 2] = ps4[2 * 4 + 0] = 0.4f;
    pe4[0 * 4 + 2] = pe4[2 * 4 + 0] = 0.8f;
    ca4[2 * 4 + 3] = 0.02f;
    ce4[2 * 4 + 3] = 0.5f;
    gca4[2 * 4 + 3] = 0.01f;
    gce4[2 * 4 + 3] = 1.0f;
    gcc4[2 * 4 + 3] = 1.8f;

    const float dc4[4] = { 0.2f, 0.1f, 0.2f, 0.1f }, dr4[4] = { 1.8f, 1.2f, 1.8f, 1.2f }, de4[4] = { 6.0f, 1.0f, 6.0f, 1.0f };
    const float sc4[16] = { 0 }, cr4[4] = { 0.66f, 0.32f, 0.66f, 0.32f }, bt4[16] = { 0 };

    /* Basis[0..2] for 4 atoms, wid=4, mpoles=2, slots=1 */
    float bwts4[4 * 2 * 1], bpos4[4 * 2 * 1 * 3], brad4[4 * 2 * 1], bcoef4[4 * 4 * 4 * 2];
    memset(bpos4, 0, sizeof(bpos4));
    memset(bcoef4, 0, sizeof(bcoef4));
    for (int a = 0; a < 4; a++) {
        bwts4[a * 2 + 0] = 1.0f;
        bwts4[a * 2 + 1] = 0.5f;
        bpos4[(a * 2 + 1) * 3 + 0] = 0.1f;
        brad4[a * 2 + 0] = 1.0f;
        brad4[a * 2 + 1] = 0.8f;
        for (int i = 0; i < 4; i++) {
            bcoef4[((a * 4 + i) * 4 + i) * 2 + 0] = 1.0f;
            if (i > 0)
                bcoef4[((a * 4 + 0) * 4 + i) * 2 + 1] = 0.3f;
        }
    }

    atoms_t atoms4 = { 0 };
    atoms4.atom_cnt = 4;
    atoms4.wid = 4;
    atoms4.nums = nums4;
    atoms4.offs = offs4;
    atoms4.cnts = cnts4;
    atoms4.prin_nums = prin4;
    atoms4.coul_bal = cbal4;
    atoms4.light_ovlp = lov4;
    atoms4.full_core_attr = fca4;
    atoms4.pair_quad = pq4;
    atoms4.sat_bonds = sat4;
    atoms4.core_chgs = chgs4;
    atoms4.slater_expn = slater4;
    atoms4.resons = res4;
    atoms4.core_rad = crad4;
    atoms4.one_ctr = oc4;
    atoms4.gto_amps = gto_a4;
    atoms4.gto_expn = gto_e4;
    atoms4.gto_ctrs = gto_c4;
    atoms4.pair_expn = pe4;
    atoms4.pair_scls = ps4;
    atoms4.corr_amps = ca4;
    atoms4.corr_expn = ce4;
    atoms4.gto_corr_amps = gca4;
    atoms4.gto_corr_expn = gce4;
    atoms4.gto_corr_ctrs = gcc4;
    atoms4.disp_coeffs = dc4;
    atoms4.disp_rad = dr4;
    atoms4.disp_elec = de4;
    atoms4.sat_coeffs = sc4;
    atoms4.cov_rad = cr4;
    atoms4.bond_tol = bt4;
    atoms4.diff_forms = forms;
    for (int m = 0; m < 3; m++) {
        atoms4.basis[m].mpoles = 2;
        atoms4.basis[m].slots = 1;
        atoms4.basis[m].wts = bwts4;
        atoms4.basis[m].pos = bpos4;
        atoms4.basis[m].rad = brad4;
        atoms4.basis[m].coeffs = bcoef4;
    }

    /* H-bond sites: C(0)-O(1)-H(2) ... O(3)-H(4) */
    const float hb_scls5[5] = { -5.0f, -5.0f, 0.0f, -5.0f, 0.0f };
    const int64_t hb_trig5[5] = { 0, 2, 0, 2, 0 }, hb_term5[5] = { 0, 0, 0, 0, 0 }, hb_pyr5[5] = { 0, 0, 0, 0, 0 }, hb_pair5[5] = { 0, 1, 0, 1, 0 };
    const int64_t hb_don5[5] = { 0, 0, 1, 0, 1 };
    const float hb_rad5[5] = { 1.5f, 1.5f, 0.6f, 1.5f, 0.6f };
    const sites_t sites5 = { 5, hb_scls5, hb_trig5, hb_term5, hb_pyr5, hb_pair5, hb_don5, hb_rad5 };
    const float xyz5[15] = {
        -1.5f, 2.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        1.8f, 0.0f, 0.0f,
        4.8f, 0.0f, 0.0f,
        5.8f, -1.6f, 0.0f
    };
    float hb_grad[15] = { 0 };
    float e_hb = gdft_hbonds(&sites5, &bc, xyz5, hb_grad);
    ASSERT_TRUE(isfinite(e_hb) && e_hb < 0.0f);
    for (int ax = 0; ax < 3; ax++)
        ASSERT_NEAR(hb_grad[ax] + hb_grad[3 + ax] + hb_grad[6 + ax] + hb_grad[9 + ax] + hb_grad[12 + ax], 0.0f, 5e-5);

    const float hb_scls[4] = { -1.0f, 0.0f, -1.0f, 0.0f };
    const int64_t hb_trig[4] = { 0, 0, 0, 0 }, hb_term[4] = { 0, 0, 0, 0 }, hb_pyr[4] = { 0, 0, 0, 0 }, hb_pair[4] = { 0, 0, 0, 0 };
    const int64_t hb_don[4] = { 0, 1, 0, 1 };
    const float hb_rad[4] = { 1.5f, 0.5f, 1.5f, 0.5f };
    const sites_t sites4 = { 4, hb_scls, hb_trig, hb_term, hb_pyr, hb_pair, hb_don, hb_rad };
    const float xyz4[12] = {
        0.0f, 0.0f, 0.0f,
        1.8f, 0.0f, 0.0f,
        5.0f, 0.0f, 0.0f,
        6.8f, 0.0f, 0.0f
    };

    /* Pair ints, core_rep, coul_ex, pair_grad on 4-atom sp/s system */
    float core_mat4[100] = { 0 }, rep4[512] = { 0 }, monop4[16] = { 0 };
    gdft_pair_ints(&atoms4, &ps, xyz4, 1, core_mat4, rep4, monop4);
    float e_cr = gdft_core_rep(&atoms4, &cc, xyz4, monop4);
    ASSERT_TRUE(isfinite(e_cr) && e_cr > 0.0f);

    float tot4[200] = { 0 }, spin4[200] = { 0 }, gx_out[200] = { 0 }, pg4[12] = { 0 };
    for (int i = 0; i < 10; i++) {
        tot4[i * 10 + i] = tot4[100 + i * 10 + i] = 1.0f;
        spin4[i * 10 + i] = spin4[100 + i * 10 + i] = 0.2f;
    }
    gdft_coul_ex(&atoms4, tot4, spin4, rep4, 2, 1, gx_out);
    gdft_pair_grad(&atoms4, &ps, &cc, xyz4, tot4, spin4, 2, 0.5f, 1, pg4);
    ASSERT_TRUE(isfinite(gx_out[0]) && isfinite(pg4[0]));

    /* RHF + UHF pm7_run and Davidson lowest_rot (dense_dim = 2) on 4-atom model */
    const float e_1c4[10] = { -2.0f, -1.0f, -1.0f, -1.0f, -0.45f, -2.0f, -1.0f, -1.0f, -1.0f, -0.45f };
    const float hdips4[4 * 4 * 4 * 3] = { 0 };
    const float masses4[4] = { 16.0f, 1.0f, 16.0f, 1.0f };
    const int64_t trans4[4] = { 0, 0, 0, 0 };
    scf_set_t scf_dav = { 40, 4, 1, 1, 2, 10, 10, 1e-5f, 1e-3f, 0.2f, 1e-3f, 1e-3f, 1e-4f, 1e-6f, 0.1f, 1e-3f };
    model_t model4_rhf = { &atoms4, &sites4, &ps, &cc, &dc, &bc, &scf_dav, &bl, e_1c4, hdips4, masses4, trans4, 0, 1, { 5, 0 } };
    float sum4[5] = { 0 }, d4[200] = { 0 }, c4[200] = { 0 }, oe4[20] = { 0 }, f4[200] = { 0 }, dip4[3] = { 0 }, g4[12] = { 0 }, rot4[200] = { 0 };
    int64_t conv4 = 0, niter4 = 0;
    gdft_pm7_run(&model4_rhf, xyz4, NULL, 1, sum4, d4, c4, oe4, f4, dip4, g4, &conv4, &niter4);
    ASSERT_TRUE(isfinite(sum4[0]) && niter4 > 0);
    float curv4 = gdft_pm7_lrot(&model4_rhf, xyz4, c4, oe4, 0.05f, 1, rot4);
    ASSERT_TRUE(isfinite(curv4));

    /* UHF (spins=2) */
    model_t model4_uhf = { &atoms4, &sites4, &ps, &cc, &dc, &bc, &scf_dav, &bl, e_1c4, hdips4, masses4, trans4, 1, 2, { 5, 4 } };
    gdft_pm7_run(&model4_uhf, xyz4, NULL, 1, sum4, d4, c4, oe4, f4, dip4, g4, &conv4, &niter4);
    ASSERT_TRUE(isfinite(sum4[0]) && niter4 > 0);

    return _gdft_nfail ? 1 : 0;
}
