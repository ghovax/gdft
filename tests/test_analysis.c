#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* Krylov orthonormalization */
    const float basis[2 * 3] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    float cands[2 * 3] = { 1.0f, 1.0f, 2.0f, 2.0f, 0.0f, 0.0f };
    float orth[2 * 3] = { 0 };
    int64_t out_cnt = 0;
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 2, 3, 1e-6f, 1e-6f, cands, basis, orth, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 1);
    ASSERT_NEAR(orth[0], 0.0f, 1e-6);
    ASSERT_NEAR(orth[1], 0.0f, 1e-6);
    ASSERT_NEAR(fabsf(orth[2]), 1.0f, 1e-6);

    /* NMR tensor invariants */
    float tensor[9] = {
        10.0f, 2.0f, 0.0f,
        0.0f, 20.0f, 0.0f,
        0.0f, 0.0f, 30.0f
    };
    float iso = 0.0f, aniso = 0.0f;
    ASSERT_EQ(gdft_tensor_inv(&bl, tensor, &iso, &aniso, 1), 0);
    ASSERT_NEAR(iso, 20.0f, 1e-5);
    ASSERT_TRUE(aniso > 0.0f);

    /* Vibrational thermodynamic terms */
    const float wnums[1] = { 1000.0f };
    double vib_e = 0.0, vib_s = 0.0;
    gdft_vib_terms(1, wnums, 298.15, 100.0, 4.556335e-6, 2.99792458e10, &vib_e, &vib_s);
    ASSERT_TRUE(vib_e > 0.0 && vib_s >= 0.0);

    /* Dipole moment: 2 atoms Z={1,1} at (0,0,0) and (2,0,0), D=I, pos_x=diag(0,2) */
    const float zeff[2] = { 1.0f, 1.0f };
    const float xyz[6] = { 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f };
    const float pos[3 * 4] = {
        0.0f, 0.0f, 0.0f, 2.0f,
        0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f
    };
    const float dens_id[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    float dip[3] = { 0 };
    gdft_dip(2, 2, zeff, xyz, pos, dens_id, dip);
    ASSERT_NEAR(dip[0], 0.0f, 1e-5);
    ASSERT_NEAR(dip[1], 0.0f, 1e-5);
    ASSERT_NEAR(dip[2], 0.0f, 1e-5);

    /* Mulliken & Lowdin charges: symmetric 2-atom system -> q0=q1=0 */
    const int64_t ao_atm[2] = { 0, 1 };
    const float ovlp[4] = { 1.0f, 0.2f, 0.2f, 1.0f };
    const float d_sym[4] = { 1.0f / 1.2f, 1.0f / 1.2f, 1.0f / 1.2f, 1.0f / 1.2f };
    float qm[2] = { 0 }, ql[2] = { 0 };
    gdft_mull_q(2, 2, ao_atm, zeff, d_sym, ovlp, qm);
    ASSERT_EQ(gdft_lowdin_q(&bl, 2, 2, ao_atm, zeff, d_sym, ovlp, ql), 0);
    ASSERT_NEAR(qm[0], 0.0f, 1e-5);
    ASSERT_NEAR(qm[1], 0.0f, 1e-5);
    ASSERT_NEAR(ql[0], 0.0f, 1e-5);
    ASSERT_NEAR(ql[1], 0.0f, 1e-5);

    /* Skew-symmetric matrix exponential -> orthogonal matrix */
    const float K[9] = { 0.0f, 0.5f, -0.3f, -0.5f, 0.0f, 0.4f, 0.3f, -0.4f, 0.0f };
    float U[9] = { 0 };
    ASSERT_EQ(gdft_skew_exp(&bl, 3, K, U), 0);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float dot = 0.0f;
            for (int k = 0; k < 3; k++)
                dot += U[i * 3 + k] * U[j * 3 + k];
            ASSERT_NEAR(dot, i == j ? 1.0f : 0.0f, 1e-5);
        }
    }

    /* Davidson step & Subspace diag */
    const float d_bas[2] = { 1.0f, 0.0f }, d_prd[2] = { 2.0f, 0.5f }, d_dia[2] = { 2.0f, 5.0f };
    float curv = 0, low[2] = { 0 }, cand[2] = { 0 }, cnorm = 0;
    int conv = 0;
    ASSERT_EQ(gdft_dav_step(&bl, 1, 2, d_bas, d_prd, d_dia, 0.1f, 1e-4f, &curv, low, cand, &cnorm, &conv), 0);
    ASSERT_NEAR(curv, 2.0f, 1e-5);
    ASSERT_EQ(conv, 0);

    const float sub_b[4] = { 1, 0, 0, 1 }, sub_f[4] = { 3, 1, 1, 3 };
    float sub_out[4] = { 0 }, sub_e[2] = { 0 };
    ASSERT_EQ(gdft_sub_diag(&bl, 2, 2, sub_b, sub_f, sub_out, sub_e), 0);
    ASSERT_NEAR(sub_e[0], 2.0f, 1e-5);
    ASSERT_NEAR(sub_e[1], 4.0f, 1e-5);

    /* CG step & BPCG step */
    const float cg_dir[2] = { 1.0f, 0.0f }, cg_prd[2] = { 2.0f, 0.0f }, cg_diag[2] = { 2.0f, 3.0f };
    float cg_sol[2] = { 0 }, cg_res[2] = { 1.0f, 0.0f }, cg_dout[2] = { 0 }, rho_next = 0.0f;
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_prd, cg_diag, 0.5f, 1e-6f, cg_sol, cg_res, cg_dout, &rho_next), 0);
    ASSERT_NEAR(cg_sol[0], 0.25f, 1e-5);

    const float bp_pre[2] = { 0.5f, 0.5f };
    const float bp_md[6] = { 2.0f, 0.0f, 2.0f, 0.0f, 2.0f, 0.0f };
    float bp_sol[6] = { 0 }, bp_res[6] = { 1, 0, 1, 0, 1, 0 }, bp_dir[6] = { 1, 0, 1, 0, 1, 0 }, bp_gam[3] = { 0.5f, 0.5f, 0.5f };
    gdft_bpcg_step(2, bp_pre, bp_md, 1e-8f, bp_sol, bp_res, bp_dir, bp_gam);
    ASSERT_NEAR(bp_sol[0], 0.25f, 1e-5);

    /* Rigid modes & Harmonic & Rotational terms */
    const float masses2[2] = { 1.0f, 1.0f };
    float rigid[6 * 6] = { 0 };
    int64_t rrank = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 2, masses2, xyz, 1e-6f, rigid, &rrank), 0);
    ASSERT_EQ(rrank, 5);

    double rot_e = 0.0, rot_s = 0.0;
    const float xyz3[9] = { 0, 0, 0, 1.5f, 0, 0, 0, 1.5f, 0 };
    const float m3[3] = { 16.0f, 1.0f, 1.0f };
    ASSERT_EQ(gdft_rot_terms(&bl, 3, m3, xyz3, 298.15, 2, 1e-6, &rot_e, &rot_s), 0);
    ASSERT_TRUE(rot_e > 0.0 && rot_s > 0.0);

    /* two unit masses a bohr either side of the centre: one vanishing moment along their line, two of 2 */
    const float line[6] = { -1.0f, 0, 0, 1.0f, 0, 0 };
    double moments[3] = { 0.0 }, axes[9] = { 0.0 };
    ASSERT_EQ(gdft_inertia(&bl, 2, masses2, line, moments, axes), 0);
    ASSERT_NEAR(moments[0], 0.0, 1e-6);
    ASSERT_NEAR(moments[1], 2.0, 1e-6);
    ASSERT_NEAR(moments[2], 2.0, 1e-6);
    ASSERT_NEAR(fabs(axes[0]), 1.0, 1e-6);

    /* CHELPG charge fitting: 2 atoms at (-1,0,0), (1,0,0) with exact q=(0.5,-0.5) */
    const float gpts[4 * 3] = { -3, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 2 };
    const float a_pos[2 * 3] = { -1, 0, 0, 1, 0, 0 };
    float inv_dist[4 * 2] = { 0 }, tgt_vpot[4] = { 0 }, q_chelpg[2] = { 0 };
    for (int p = 0; p < 4; p++) {
        for (int a = 0; a < 2; a++) {
            float dx = gpts[3 * p] - a_pos[3 * a];
            float dy = gpts[3 * p + 1] - a_pos[3 * a + 1];
            float dz = gpts[3 * p + 2] - a_pos[3 * a + 2];
            inv_dist[p * 2 + a] = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
        }
        tgt_vpot[p] = 0.5f * inv_dist[p * 2 + 0] - 0.5f * inv_dist[p * 2 + 1];
    }
    ASSERT_EQ(gdft_chelpg(&bl, 2, 4, inv_dist, tgt_vpot, 0.0f, q_chelpg), 0);
    ASSERT_NEAR(q_chelpg[0], 0.5f, 1e-4);
    ASSERT_NEAR(q_chelpg[1], -0.5f, 1e-4);

    /* Extra coverage for analysis.c */
    float u1[1] = { 0 };
    ASSERT_EQ(gdft_skew_exp(&bl, 0, NULL, u1), 0);
    ASSERT_EQ(gdft_skew_exp(&bl, 1, K, u1), 0);
    ASSERT_NEAR(u1[0], 1.0f, 1e-6);
    float K_big[9], U_big[9];
    for (int i = 0; i < 9; i++)
        K_big[i] = 4.0f * K[i];
    ASSERT_EQ(gdft_skew_exp(&bl, 3, K_big, U_big), 0);

    ASSERT_EQ(gdft_dav_step(&bl, 0, 2, d_bas, d_prd, d_dia, 0.1f, 1e-4f, &curv, low, cand, &cnorm, &conv), 0);
    const float d_prd_conv[2] = { 2.0f, 0.0f };
    ASSERT_EQ(gdft_dav_step(&bl, 1, 2, d_bas, d_prd_conv, d_dia, 0.1f, 1e-4f, &curv, low, cand, &cnorm, &conv), 0);
    ASSERT_EQ(conv, 1);

    const float cg_neg[2] = { -1.0f, 0.0f };
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_neg, cg_diag, 0.5f, 1e-6f, cg_sol, cg_res, cg_dout, &rho_next), 1);
    float cg_sol2[2] = { 0 }, cg_res2[2] = { 1.0f, 0.0f };
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_prd, cg_diag, 1.0f, 1e-3f, cg_sol2, cg_res2, cg_dout, &rho_next), 2);

    ASSERT_EQ(gdft_sub_diag(&bl, 0, 2, sub_b, sub_f, sub_out, sub_e), 0);
    ASSERT_EQ(gdft_lowdin_q(&bl, 2, 0, ao_atm, zeff, d_sym, ovlp, ql), 0);

    /* Stockholder charges: symmetric 2-atom system */
    const int64_t st_idx[2] = { 0, 1 };
    const float st_vals[2 * 4] = {
        0.7f, 0.1f, 0.5f, 0.5f,
        0.1f, 0.7f, 0.5f, 0.5f
    };
    const float st_gpts[4 * 3] = { -1, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0 };
    const float st_gwts[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    const float st_xyz[6] = { -1, 0, 0, 1, 0, 0 };
    const float st_dec[2] = { 1.0f, 1.0f };
    float q_st[2] = { 0 };
    gdft_stock_q(&bl, 2, 4, 2, 2, st_idx, st_vals, st_gpts, st_gwts, dens_id, st_xyz, zeff, st_dec, 1e-12f, 2.0f, q_st);
    ASSERT_NEAR(q_st[0], 0.0f, 1e-4);
    ASSERT_NEAR(q_st[1], 0.0f, 1e-4);

    /* Harmonic analysis with dipole derivatives & IR intensities */
    float rig2[6 * 6] = { 0 };
    int64_t rr2 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 2, masses2, xyz, 1e-6f, rig2, &rr2), 0);
    const float hess2[36] = {
        1, 0, 0, -1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        -1, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    };
    const float dip_d[6 * 3] = { 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0 };
    float w_out[6] = { 0 }, m_out[36] = { 0 }, zpe_out = 0.0f, ir_out[6] = { 0 };
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, 6, dip_d, 100.0f, 1e-3f, 2.0f, w_out, m_out, &zpe_out, ir_out), 0);
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, rr2, dip_d, 100.0f, 1e-3f, 2.0f, w_out, m_out, &zpe_out, ir_out), 0);
    ASSERT_NEAR(w_out[0], 100.0f * sqrtf(2.0f), 1e-3);
    ASSERT_TRUE(ir_out[0] > 0.0f);

    /* Rot terms (natom<=1 and linear) & vib terms (quasi_rrho=0, rat>500, wn<=1) */
    double re1 = 0, rs1 = 0;
    ASSERT_EQ(gdft_rot_terms(&bl, 1, masses2, xyz, 298.15, 1, 1e-6, &re1, &rs1), 0);
    ASSERT_EQ(gdft_rot_terms(&bl, 2, masses2, xyz, 298.15, 2, 1e-6, &re1, &rs1), 0);
    ASSERT_TRUE(re1 > 0.0);
    const float wnums3[3] = { 0.5f, 1000.0f, 1.0e5f };
    gdft_vib_terms(3, wnums3, 10.0, 0.0, 4.556335e-6, 2.99792458e10, &vib_e, &vib_s);

    /* ana_mo_ov_3comp, tensor_inv (is_shielding=0), nmr_dm, nmr_contract */
    const float op3[3 * 4] = { 1, 2, 3, 4, 0, 1, 1, 0, 2, 0, 0, 2 };
    const float o1[2] = { 1.0f, 0.0f }, v1[2] = { 0.0f, 1.0f };
    float ov3[3] = { 0 };
    gdft_ana_mov3(&bl, 0, 1, 1, o1, v1, op3, ov3);
    gdft_ana_mov3(&bl, 2, 1, 1, o1, v1, op3, ov3);
    ASSERT_NEAR(ov3[0], 2.0f, 1e-6);

    ASSERT_EQ(gdft_tensor_inv(&bl, tensor, &iso, &aniso, 0), 0);
    ASSERT_NEAR(tensor[1], 1.0f, 1e-6);

    const float amp_mag[3] = { 0.2f, -0.3f, 0.4f };
    float dmag[3 * 4] = { 0 };
    gdft_nmr_dens(&bl, 0, 1, 1, 1.0f, o1, v1, op3, amp_mag, dmag);
    gdft_nmr_dens(&bl, 2, 1, 1, 1.0f, o1, v1, op3, amp_mag, dmag);
    const float dia_int[9 * 4] = {
        1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1
    };
    float nmr_t[9] = { 0 };
    gdft_nmr_contract(2, 1.0f, dia_int, dens_id, op3, dmag, nmr_t);
    ASSERT_NEAR(nmr_t[0], 2.0f - 0.5f * (op3[0] * dmag[0] + op3[1] * dmag[2] + op3[2] * dmag[1] + op3[3] * dmag[3]), 1e-5);


    /* Imaginary mode: negative curvature gives a negative wnum dropped from the ZPE */
    const float hess_neg[36] = {
        -1, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        1, 0, 0, -1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    };
    float wi_out[6] = { 0 }, mi_out[36] = { 0 }, zi_out = -1.0f, ii_out[6] = { 0 };
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess_neg, rig2, rr2, dip_d, 100.0f, 1e-3f, 2.0f, wi_out, mi_out, &zi_out, ii_out), 0);
    ASSERT_TRUE(wi_out[0] < 0.0f);
    ASSERT_NEAR(wi_out[0], -100.0f * sqrtf(2.0f), 1e-3);
    ASSERT_NEAR(zi_out, 0.0f, 1e-6);

    /* Linear molecule: the rotation about its axis vanishes, rank is 5 not 6 */
    const float masses_lin[3] = { 12.0f, 12.0f, 12.0f };
    const float xyz_lin[9] = { -1.0f, 0, 0, 0, 0, 0, 1.0f, 0, 0 };
    float rig_lin[6 * 9] = { 0 };
    int64_t rank_lin = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_lin, xyz_lin, 1e-6f, rig_lin, &rank_lin), 0);
    ASSERT_EQ(rank_lin, 5);

    /* Single atom: no vibrations, zero ZPE, no crash on empty internal space */
    const float masses_1[1] = { 12.0f };
    const float xyz_1[3] = { 0, 0, 0 };
    float rig_1[6 * 3] = { 0 };
    int64_t rank_1 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 1, masses_1, xyz_1, 1e-6f, rig_1, &rank_1), 0);
    ASSERT_EQ(rank_1, 3);
    const float hess_1[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    float w_1[3] = { -7.0f }, z_1 = -1.0f;
    ASSERT_EQ(gdft_harm(&bl, 1, masses_1, hess_1, rig_1, rank_1, NULL, 100.0f, 1e-3f, 2.0f, w_1, NULL, &z_1, NULL), 0);
    ASSERT_NEAR(z_1, 0.0f, 1e-6);

    /* Bent triatomic: 3 modes, orthonormal, ZPE is half the sum (fac 100, e_val 1e-3) */
    const float masses_w[3] = { 16.0f, 1.0f, 1.0f };
    const float xyz_w[9] = { 0, 0, 0, 1.43f, 1.10f, 0, -1.43f, 1.10f, 0 };
    float rig_w[6 * 9] = { 0 };
    int64_t rank_w = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_w, xyz_w, 1e-6f, rig_w, &rank_w), 0);
    ASSERT_EQ(rank_w, 6);
    static float hess_w[81];
    for (int i = 0; i < 81; i++)
        hess_w[i] = (i % 10 == 0) ? 2.0f : 0.0f;
    float w_w[9] = { 0 }, z_w = 0.0f;
    static float m_w[81];
    ASSERT_EQ(gdft_harm(&bl, 3, masses_w, hess_w, rig_w, rank_w, NULL, 100.0f, 1e-3f, 2.0f, w_w, m_w, &z_w, NULL), 0);
    ASSERT_TRUE(w_w[0] > 0.0f && w_w[1] > 0.0f && w_w[2] > 0.0f);
    double zchk = 0.0;
    for (int k = 0; k < 3; k++) {
        double nrm = 0.0;
        for (int i = 0; i < 9; i++)
            nrm += (double)m_w[k * 9 + i] * (double)m_w[k * 9 + i];
        ASSERT_NEAR(nrm, 1.0, 1e-5);
        zchk += 0.5 * (double)w_w[k];
    }
    double crs = 0.0;
    for (int i = 0; i < 9; i++)
        crs += (double)m_w[i] * (double)m_w[9 + i];
    ASSERT_NEAR(crs, 0.0, 1e-5);
    ASSERT_NEAR(z_w, (float)(zchk * 1e-3), 1e-6);

    /* Large equal-mass system: scalar Hessian commutes with the projector, every mode is 100*sqrt(1/6).
       Cost class: two O(n^3) eigh factorizations on 150x150 plus O(nmodes*ncoord^2) float32 SGEMMs,
       all kernel-side with arena scratch and no per-call allocation; well under 1 s, negligible
       against the 10.4 s test_cli baseline. No test in this file exceeds ~1 s by construction. */
    static float hess_big[150 * 150];
    static float modes_big[150 * 144];
    static float w_big[150];
    for (int i = 0; i < 150 * 150; i++)
        hess_big[i] = (i % 151 == 0) ? 2.0f : 0.0f;
    float masses_big[50], xyz_big[150];
    for (int a = 0; a < 50; a++) {
        masses_big[a] = 12.0f;
        xyz_big[3 * a + 0] = (float)(a % 5);
        xyz_big[3 * a + 1] = (float)(a / 5);
        xyz_big[3 * a + 2] = (float)((a * 7) % 3);
    }
    static float rig_big[6 * 150];
    int64_t rank_big = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 50, masses_big, xyz_big, 1e-6f, rig_big, &rank_big), 0);
    ASSERT_EQ(rank_big, 6);
    float z_big = 0.0f;
    ASSERT_EQ(gdft_harm(&bl, 50, masses_big, hess_big, rig_big, rank_big, NULL, 100.0f, 1e-3f, 2.0f, w_big, modes_big, &z_big, NULL), 0);
    ASSERT_NEAR(w_big[0], 40.824829f, 1e-3);
    ASSERT_NEAR(w_big[143], 40.824829f, 1e-3);
    ASSERT_NEAR(z_big, 2.9393877f, 1e-2);

    /* NULL dipole path matches the dipole path wnums; vib_terms drops non-positive modes */
    float w_nod[6] = { 0 }, z_nod = 0.0f;
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, rr2, NULL, 100.0f, 1e-3f, 2.0f, w_nod, NULL, &z_nod, NULL), 0);
    ASSERT_NEAR(w_nod[0], w_out[0], 1e-6);
    ASSERT_NEAR(z_nod, zpe_out, 1e-6);
    const float wnums_mix[2] = { -500.0f, 1000.0f };
    double e_mix = -1.0, s_mix = -1.0;
    gdft_vib_terms(2, wnums_mix, 298.15, 0.0, 4.556335e-6, 2.99792458e10, &e_mix, &s_mix);
    ASSERT_NEAR(e_mix, 2.3150098e-3, 1e-7);
    ASSERT_TRUE(s_mix > 0.0);

    /* Linear rotor branch: E = kT, closed-form entropy at 298.15 K, symmetry 2.
       Band 1e-9 absolute: kT-scale double accumulation (kb/h unit conversions, log/exp
       rounding) plus literal rounding sit near 1e-12 (gate 205823 hit 2.36e-12); 1e-9
       keeps three orders of margin while a wrong symmetry number would shift S by ln 2. */
    double e_lin = 0.0, s_lin = 0.0;
    ASSERT_EQ(gdft_rot_terms(&bl, 2, masses2, xyz, 298.15, 2, 1e-6, &e_lin, &s_lin), 0);
    ASSERT_NEAR(e_lin, 9.4418486764e-4, 1e-9);
    ASSERT_NEAR(s_lin, 7.0814219955e-6, 1e-9);

    return _gdft_nfail ? 1 : 0;
}
