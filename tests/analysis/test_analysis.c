#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* Krylov orthonormalization */
    const double basis[2 * 3] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 };
    double cands[2 * 3] = { 1.0, 1.0, 2.0, 2.0, 0.0, 0.0 };
    double orth[2 * 3] = { 0 };
    int64_t out_cnt = 0;
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 2, 3, 1e-6, 1e-6, cands, basis, orth, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 1);
    ASSERT_NEAR(orth[0], 0.0, 1e-6);
    ASSERT_NEAR(orth[1], 0.0, 1e-6);
    ASSERT_NEAR(fabs(orth[2]), 1.0, 1e-6);

    /* NMR tensor invariants */
    double tensor[9] = {
        10.0, 2.0, 0.0,
        0.0, 20.0, 0.0,
        0.0, 0.0, 30.0
    };
    double iso = 0.0, aniso = 0.0;
    ASSERT_EQ(gdft_tensor_inv(&bl, tensor, &iso, &aniso, 1), 0);
    ASSERT_NEAR(iso, 20.0, 1e-5);
    ASSERT_TRUE(aniso > 0.0);

    /* Vibrational thermodynamic terms */
    const double wnums[1] = { 1000.0 };
    double vib_e = 0.0, vib_s = 0.0;
    gdft_vib_terms(1, wnums, 298.15, 100.0, 4.556335e-6, 2.99792458e10, &vib_e, &vib_s);
    ASSERT_TRUE(vib_e > 0.0 && vib_s >= 0.0);

    /* Dipole moment: 2 atoms Z={1,1} at (0,0,0) and (2,0,0), D=I, pos_x=diag(0,2) */
    const double zeff[2] = { 1.0, 1.0 };
    const double xyz[6] = { 0.0, 0.0, 0.0, 2.0, 0.0, 0.0 };
    const double pos[3 * 4] = {
        0.0, 0.0, 0.0, 2.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0
    };
    const double dens_id[4] = { 1.0, 0.0, 0.0, 1.0 };
    double dip[3] = { 0 };
    gdft_dip(2, 2, zeff, xyz, pos, dens_id, dip);
    ASSERT_NEAR(dip[0], 0.0, 1e-5);
    ASSERT_NEAR(dip[1], 0.0, 1e-5);
    ASSERT_NEAR(dip[2], 0.0, 1e-5);

    /* Mulliken & Lowdin charges: symmetric 2-atom system -> q0=q1=0 */
    const int64_t ao_atm[2] = { 0, 1 };
    const double ovlp[4] = { 1.0, 0.2, 0.2, 1.0 };
    const double d_sym[4] = { 1.0 / 1.2, 1.0 / 1.2, 1.0 / 1.2, 1.0 / 1.2 };
    double qm[2] = { 0 }, ql[2] = { 0 };
    gdft_mull_q(2, 2, ao_atm, zeff, d_sym, ovlp, qm);
    ASSERT_EQ(gdft_lowdin_q(&bl, 2, 2, ao_atm, zeff, d_sym, ovlp, ql), 0);
    ASSERT_NEAR(qm[0], 0.0, 1e-5);
    ASSERT_NEAR(qm[1], 0.0, 1e-5);
    ASSERT_NEAR(ql[0], 0.0, 1e-5);
    ASSERT_NEAR(ql[1], 0.0, 1e-5);

    /* Skew-symmetric matrix exponential -> orthogonal matrix */
    const double K[9] = { 0.0, 0.5, -0.3, -0.5, 0.0, 0.4, 0.3, -0.4, 0.0 };
    double U[9] = { 0 };
    ASSERT_EQ(gdft_skew_exp(&bl, 3, K, U), 0);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double dot = 0.0;
            for (int k = 0; k < 3; k++)
                dot += U[i * 3 + k] * U[j * 3 + k];
            ASSERT_NEAR(dot, i == j ? 1.0 : 0.0, 1e-5);
        }
    }

    /* Davidson step & Subspace diag */
    const double d_bas[2] = { 1.0, 0.0 }, d_prd[2] = { 2.0, 0.5 }, d_dia[2] = { 2.0, 5.0 };
    double curv = 0, low[2] = { 0 }, cand[2] = { 0 }, cnorm = 0;
    int conv = 0;
    ASSERT_EQ(gdft_dav_step(&bl, 1, 2, d_bas, d_prd, d_dia, 0.1, 1e-4, &curv, low, cand, &cnorm, &conv), 0);
    ASSERT_NEAR(curv, 2.0, 1e-5);
    ASSERT_EQ(conv, 0);

    const double sub_b[4] = { 1, 0, 0, 1 }, sub_f[4] = { 3, 1, 1, 3 };
    double sub_out[4] = { 0 }, sub_e[2] = { 0 };
    ASSERT_EQ(gdft_sub_diag(&bl, 2, 2, sub_b, sub_f, sub_out, sub_e), 0);
    ASSERT_NEAR(sub_e[0], 2.0, 1e-5);
    ASSERT_NEAR(sub_e[1], 4.0, 1e-5);

    /* CG step & BPCG step */
    const double cg_dir[2] = { 1.0, 0.0 }, cg_prd[2] = { 2.0, 0.0 }, cg_diag[2] = { 2.0, 3.0 };
    double cg_sol[2] = { 0 }, cg_res[2] = { 1.0, 0.0 }, cg_dout[2] = { 0 }, rho_next = 0.0;
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_prd, cg_diag, 0.5, 1e-6, cg_sol, cg_res, cg_dout, &rho_next), 0);
    ASSERT_NEAR(cg_sol[0], 0.25, 1e-5);

    const double bp_pre[2] = { 0.5, 0.5 };
    const double bp_md[6] = { 2.0, 0.0, 2.0, 0.0, 2.0, 0.0 };
    double bp_sol[6] = { 0 }, bp_res[6] = { 1, 0, 1, 0, 1, 0 }, bp_dir[6] = { 1, 0, 1, 0, 1, 0 }, bp_gam[3] = { 0.5, 0.5, 0.5 };
    gdft_bpcg_step(2, bp_pre, bp_md, 1e-8, bp_sol, bp_res, bp_dir, bp_gam);
    ASSERT_NEAR(bp_sol[0], 0.25, 1e-5);

    /* Rigid modes & Harmonic & Rotational terms */
    const double masses2[2] = { 1.0, 1.0 };
    double rigid[6 * 6] = { 0 };
    int64_t rrank = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 2, masses2, xyz, 1e-6, rigid, &rrank), 0);
    ASSERT_EQ(rrank, 5);

    double rot_e = 0.0, rot_s = 0.0;
    const double xyz3[9] = { 0, 0, 0, 1.5, 0, 0, 0, 1.5, 0 };
    const double m3[3] = { 16.0, 1.0, 1.0 };
    ASSERT_EQ(gdft_rot_terms(&bl, 3, m3, xyz3, 298.15, 2, 1e-6, &rot_e, &rot_s), 0);
    ASSERT_TRUE(rot_e > 0.0 && rot_s > 0.0);

    /* two unit masses a bohr either side of the centre: one vanishing moment along their line, two of 2 */
    const double line[6] = { -1.0, 0, 0, 1.0, 0, 0 };
    double moments[3] = { 0.0 }, axes[9] = { 0.0 };
    ASSERT_EQ(gdft_inertia(&bl, 2, masses2, line, moments, axes), 0);
    ASSERT_NEAR(moments[0], 0.0, 1e-6);
    ASSERT_NEAR(moments[1], 2.0, 1e-6);
    ASSERT_NEAR(moments[2], 2.0, 1e-6);
    ASSERT_NEAR(fabs(axes[0]), 1.0, 1e-6);

    /* CHELPG charge fitting: 2 atoms at (-1,0,0), (1,0,0) with exact q=(0.5,-0.5) */
    const double gpts[4 * 3] = { -3, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 2 };
    const double a_pos[2 * 3] = { -1, 0, 0, 1, 0, 0 };
    double inv_dist[4 * 2] = { 0 }, tgt_vpot[4] = { 0 }, q_chelpg[2] = { 0 };
    for (int p = 0; p < 4; p++) {
        for (int a = 0; a < 2; a++) {
            double dx = gpts[3 * p] - a_pos[3 * a];
            double dy = gpts[3 * p + 1] - a_pos[3 * a + 1];
            double dz = gpts[3 * p + 2] - a_pos[3 * a + 2];
            inv_dist[p * 2 + a] = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
        }
        tgt_vpot[p] = 0.5 * inv_dist[p * 2 + 0] - 0.5 * inv_dist[p * 2 + 1];
    }
    ASSERT_EQ(gdft_chelpg(&bl, 2, 4, inv_dist, tgt_vpot, 0.0, q_chelpg), 0);
    ASSERT_NEAR(q_chelpg[0], 0.5, 1e-4);
    ASSERT_NEAR(q_chelpg[1], -0.5, 1e-4);

    /* Extra coverage for analysis.c */
    double u1[1] = { 0 };
    ASSERT_EQ(gdft_skew_exp(&bl, 0, NULL, u1), 0);
    ASSERT_EQ(gdft_skew_exp(&bl, 1, K, u1), 0);
    ASSERT_NEAR(u1[0], 1.0, 1e-6);
    double K_big[9], U_big[9];
    for (int i = 0; i < 9; i++)
        K_big[i] = 4.0 * K[i];
    ASSERT_EQ(gdft_skew_exp(&bl, 3, K_big, U_big), 0);

    ASSERT_EQ(gdft_dav_step(&bl, 0, 2, d_bas, d_prd, d_dia, 0.1, 1e-4, &curv, low, cand, &cnorm, &conv), 0);
    const double d_prd_conv[2] = { 2.0, 0.0 };
    ASSERT_EQ(gdft_dav_step(&bl, 1, 2, d_bas, d_prd_conv, d_dia, 0.1, 1e-4, &curv, low, cand, &cnorm, &conv), 0);
    ASSERT_EQ(conv, 1);

    const double cg_neg[2] = { -1.0, 0.0 };
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_neg, cg_diag, 0.5, 1e-6, cg_sol, cg_res, cg_dout, &rho_next), 1);
    double cg_sol2[2] = { 0 }, cg_res2[2] = { 1.0, 0.0 };
    ASSERT_EQ(gdft_cg_step(2, cg_dir, cg_prd, cg_diag, 1.0, 1e-3, cg_sol2, cg_res2, cg_dout, &rho_next), 2);

    ASSERT_EQ(gdft_sub_diag(&bl, 0, 2, sub_b, sub_f, sub_out, sub_e), 0);
    ASSERT_EQ(gdft_lowdin_q(&bl, 2, 0, ao_atm, zeff, d_sym, ovlp, ql), 0);

    /* Stockholder charges: symmetric 2-atom system */
    const int64_t st_idx[2] = { 0, 1 };
    const double st_vals[2 * 4] = {
        0.7, 0.1, 0.5, 0.5,
        0.1, 0.7, 0.5, 0.5
    };
    const double st_gpts[4 * 3] = { -1, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0 };
    const double st_gwts[4] = { 1.0, 1.0, 1.0, 1.0 };
    const double st_xyz[6] = { -1, 0, 0, 1, 0, 0 };
    const double st_dec[2] = { 1.0, 1.0 };
    double q_st[2] = { 0 };
    gdft_stock_q(&bl, 2, 4, 2, 2, st_idx, st_vals, st_gpts, st_gwts, dens_id, st_xyz, zeff, st_dec, 1e-12, 2.0, q_st);
    ASSERT_NEAR(q_st[0], 0.0, 1e-4);
    ASSERT_NEAR(q_st[1], 0.0, 1e-4);

    /* Harmonic analysis with dipole derivatives & IR intensities */
    double rig2[6 * 6] = { 0 };
    int64_t rr2 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 2, masses2, xyz, 1e-6, rig2, &rr2), 0);
    const double hess2[36] = {
        1, 0, 0, -1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        -1, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    };
    const double dip_d[6 * 3] = { 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0 };
    double w_out[6] = { 0 }, m_out[36] = { 0 }, zpe_out = 0.0, ir_out[6] = { 0 };
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, 6, dip_d, 100.0, 1e-3, 2.0, w_out, m_out, &zpe_out, ir_out), 0);
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, rr2, dip_d, 100.0, 1e-3, 2.0, w_out, m_out, &zpe_out, ir_out), 0);
    ASSERT_NEAR(w_out[0], 100.0 * sqrt(2.0), 1e-3);
    ASSERT_TRUE(ir_out[0] > 0.0);

    /* Rot terms (natom<=1 and linear) & vib terms (quasi_rrho=0, rat>500, wn<=1) */
    double re1 = 0, rs1 = 0;
    ASSERT_EQ(gdft_rot_terms(&bl, 1, masses2, xyz, 298.15, 1, 1e-6, &re1, &rs1), 0);
    ASSERT_EQ(gdft_rot_terms(&bl, 2, masses2, xyz, 298.15, 2, 1e-6, &re1, &rs1), 0);
    ASSERT_TRUE(re1 > 0.0);
    const double wnums3[3] = { 0.5, 1000.0, 1.0e5 };
    gdft_vib_terms(3, wnums3, 10.0, 0.0, 4.556335e-6, 2.99792458e10, &vib_e, &vib_s);

    /* ana_mo_ov_3comp, tensor_inv (is_shielding=0), nmr_dm, nmr_contract */
    const double op3[3 * 4] = { 1, 2, 3, 4, 0, 1, 1, 0, 2, 0, 0, 2 };
    const double o1[2] = { 1.0, 0.0 }, v1[2] = { 0.0, 1.0 };
    double ov3[3] = { 0 };
    gdft_ana_mov3(&bl, 0, 1, 1, o1, v1, op3, ov3);
    gdft_ana_mov3(&bl, 2, 1, 1, o1, v1, op3, ov3);
    ASSERT_NEAR(ov3[0], 2.0, 1e-6);

    ASSERT_EQ(gdft_tensor_inv(&bl, tensor, &iso, &aniso, 0), 0);
    ASSERT_NEAR(tensor[1], 1.0, 1e-6);

    const double amp_mag[3] = { 0.2, -0.3, 0.4 };
    double dmag[3 * 4] = { 0 };
    gdft_nmr_dens(&bl, 0, 1, 1, 1.0, o1, v1, op3, amp_mag, dmag);
    gdft_nmr_dens(&bl, 2, 1, 1, 1.0, o1, v1, op3, amp_mag, dmag);
    const double dia_int[9 * 4] = {
        1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1
    };
    double nmr_t[9] = { 0 };
    gdft_nmr_contract(2, 1.0, dia_int, dens_id, op3, dmag, nmr_t);
    ASSERT_NEAR(nmr_t[0], 2.0 - 0.5 * (op3[0] * dmag[0] + op3[1] * dmag[2] + op3[2] * dmag[1] + op3[3] * dmag[3]), 1e-5);

    /* Imaginary mode: negative curvature gives a negative wnum dropped from the ZPE */
    const double hess_neg[36] = {
        -1, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        1, 0, 0, -1, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    };
    double wi_out[6] = { 0 }, mi_out[36] = { 0 }, zi_out = -1.0, ii_out[6] = { 0 };
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess_neg, rig2, rr2, dip_d, 100.0, 1e-3, 2.0, wi_out, mi_out, &zi_out, ii_out), 0);
    ASSERT_TRUE(wi_out[0] < 0.0);
    ASSERT_NEAR(wi_out[0], -100.0 * sqrt(2.0), 1e-3);
    ASSERT_NEAR(zi_out, 0.0, 1e-6);

    /* Linear molecule: the rotation about its axis vanishes, rank is 5 not 6 */
    const double masses_lin[3] = { 12.0, 12.0, 12.0 };
    const double xyz_lin[9] = { -1.0, 0, 0, 0, 0, 0, 1.0, 0, 0 };
    double rig_lin[6 * 9] = { 0 };
    int64_t rank_lin = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_lin, xyz_lin, 1e-6, rig_lin, &rank_lin), 0);
    ASSERT_EQ(rank_lin, 5);

    /* Single atom: no vibrations, zero ZPE, no crash on empty internal space */
    const double masses_1[1] = { 12.0 };
    const double xyz_1[3] = { 0, 0, 0 };
    double rig_1[6 * 3] = { 0 };
    int64_t rank_1 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 1, masses_1, xyz_1, 1e-6, rig_1, &rank_1), 0);
    ASSERT_EQ(rank_1, 3);
    const double hess_1[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    double w_1[3] = { -7.0 }, z_1 = -1.0;
    ASSERT_EQ(gdft_harm(&bl, 1, masses_1, hess_1, rig_1, rank_1, NULL, 100.0, 1e-3, 2.0, w_1, NULL, &z_1, NULL), 0);
    ASSERT_NEAR(z_1, 0.0, 1e-6);

    /* Bent triatomic: 3 modes, orthonormal, ZPE is half the sum (fac 100, e_val 1e-3) */
    const double masses_w[3] = { 16.0, 1.0, 1.0 };
    const double xyz_w[9] = { 0, 0, 0, 1.43, 1.10, 0, -1.43, 1.10, 0 };
    double rig_w[6 * 9] = { 0 };
    int64_t rank_w = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_w, xyz_w, 1e-6, rig_w, &rank_w), 0);
    ASSERT_EQ(rank_w, 6);
    static double hess_w[81];
    for (int i = 0; i < 81; i++)
        hess_w[i] = (i % 10 == 0) ? 2.0 : 0.0;
    double w_w[9] = { 0 }, z_w = 0.0;
    static double m_w[81];
    ASSERT_EQ(gdft_harm(&bl, 3, masses_w, hess_w, rig_w, rank_w, NULL, 100.0, 1e-3, 2.0, w_w, m_w, &z_w, NULL), 0);
    ASSERT_TRUE(w_w[0] > 0.0 && w_w[1] > 0.0 && w_w[2] > 0.0);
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
    ASSERT_NEAR(z_w, (double)(zchk * 1e-3), 1e-6);

    /* Large equal-mass system: scalar Hessian commutes with the projector, every mode is 100*sqrt(1/6).
       Cost class: two O(n^3) eigh factorizations on 150x150 plus O(nmodes*ncoord^2) float32 SGEMMs,
       all kernel-side with arena scratch and no per-call allocation; well under 1 s, negligible
       against the 10.4 s test_cli baseline. No test in this file exceeds ~1 s by construction. */
    static double hess_big[150 * 150];
    static double modes_big[150 * 144];
    static double w_big[150];
    for (int i = 0; i < 150 * 150; i++)
        hess_big[i] = (i % 151 == 0) ? 2.0 : 0.0;
    double masses_big[50], xyz_big[150];
    for (int a = 0; a < 50; a++) {
        masses_big[a] = 12.0;
        xyz_big[3 * a + 0] = (double)(a % 5);
        xyz_big[3 * a + 1] = (double)(a / 5);
        xyz_big[3 * a + 2] = (double)((a * 7) % 3);
    }
    static double rig_big[6 * 150];
    int64_t rank_big = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 50, masses_big, xyz_big, 1e-6, rig_big, &rank_big), 0);
    ASSERT_EQ(rank_big, 6);
    double z_big = 0.0;
    ASSERT_EQ(gdft_harm(&bl, 50, masses_big, hess_big, rig_big, rank_big, NULL, 100.0, 1e-3, 2.0, w_big, modes_big, &z_big, NULL), 0);
    ASSERT_NEAR(w_big[0], 40.824829, 1e-3);
    ASSERT_NEAR(w_big[143], 40.824829, 1e-3);
    ASSERT_NEAR(z_big, 2.9393877, 1e-2);

    /* NULL dipole path matches the dipole path wnums; vib_terms drops non-positive modes */
    double w_nod[6] = { 0 }, z_nod = 0.0;
    ASSERT_EQ(gdft_harm(&bl, 2, masses2, hess2, rig2, rr2, NULL, 100.0, 1e-3, 2.0, w_nod, NULL, &z_nod, NULL), 0);
    ASSERT_NEAR(w_nod[0], w_out[0], 1e-6);
    ASSERT_NEAR(z_nod, zpe_out, 1e-6);
    const double wnums_mix[2] = { -500.0, 1000.0 };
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

    /* VPT2 finalize: neutrality tripwire on a non-resonant synthetic pair, thresholds unset */
    static const double VAU = 219474.6313705;
    const double vw_a[2] = { 1000.0, 3000.0 };
    double f3_a[4] = { 0 }, f4_a[4] = { 0 };
    const double wa0 = 1000.0 / VAU, wa1 = 3000.0 / VAU;
    f3_a[0] = 2e-4 * pow(wa0, 1.5);
    f3_a[3] = -1e-4 * pow(wa1, 1.5);
    f3_a[2] = 1e-4 * wa0 * sqrt(wa1);
    f3_a[1] = 3e-4 * wa1 * sqrt(wa0);
    f4_a[0] = 5e-4 * wa0 * wa0;
    f4_a[3] = -2e-4 * wa1 * wa1;
    double aw_a[2] = { 0 }, az_a = 0.0;
    gdft_job vj0 = { 0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vj0, 2, vw_a, f3_a, f4_a, aw_a, &az_a), 0);
    ASSERT_NEAR(aw_a[0], 1000.0624916450241, 1e-9);
    ASSERT_NEAR(aw_a[1], 2999.924992840523, 1e-9);
    ASSERT_NEAR(az_a, 1999.9921779198569, 1e-9);
    ASSERT_EQ(gdft_vpt2_finalize(&vj0, 0, vw_a, f3_a, f4_a, aw_a, &az_a), -1);
    ASSERT_EQ(gdft_vpt2_finalize(&vj0, 2, NULL, f3_a, f4_a, aw_a, &az_a), -1);

    /* staged k11min on a non-degenerate pair: HDCPT2 interpolation moves it smoothly (O(W^2/D^2)) */
    vj0.vpt2_k11min = 50.0;
    double aw_a2[2] = { 0 }, az_a2 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj0, 2, vw_a, f3_a, f4_a, aw_a2, &az_a2), 0);
    ASSERT_NEAR(aw_a2[0], 1000.0624916450247, 1e-9);
    ASSERT_NEAR(aw_a2[1], 2999.924992840533, 1e-9);
    ASSERT_NEAR(az_a2, 1999.9921779198621, 1e-9);
    ASSERT_TRUE(fabs(aw_a2[0] - aw_a[0]) > 0.0);
    /* threshold-independent while no flag flips: identical flops, bit-identical results, no jumps */
    gdft_job vjE = { 0 };
    double ew_k[3][2] = { { 0 } }, ez_k[3] = { 0 };
    const double eks[3] = { 10.0, 20.0, 30.0 };
    for (int k = 0; k < 3; k++) {
        vjE.vpt2_k11min = eks[k];
        ASSERT_EQ(gdft_vpt2_finalize(&vjE, 2, vw_a, f3_a, f4_a, ew_k[k], &ez_k[k]), 0);
    }
    ASSERT_NEAR(ew_k[0][0], aw_a2[0], 0.0);
    ASSERT_NEAR(ew_k[1][0], aw_a2[0], 0.0);
    ASSERT_NEAR(ew_k[2][1], aw_a2[1], 0.0);
    ASSERT_NEAR(ez_k[1], az_a2, 0.0);
    ASSERT_NEAR(ez_k[2], az_a2, 0.0);
    double aw_a3[2] = { 0 }, az_a3 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(NULL, 2, vw_a, f3_a, f4_a, aw_a3, &az_a3), 0);
    ASSERT_NEAR(aw_a3[0], aw_a[0], 0.0);
    ASSERT_NEAR(az_a3, az_a, 0.0);

    /* isolated Fermi resonance: 2x2 variational solution vs closed form (W = phi/4) */
    const double vw_b[2] = { 1000.0, 2005.0 };
    double f3_b[4] = { 0 }, f4_b[4] = { 0 };
    const double wb0 = 1000.0 / VAU, wb1 = 2005.0 / VAU;
    f3_b[2] = 1e-4 * wb0 * sqrt(wb1);
    double bw[2] = { 0 }, bz = 0.0;
    gdft_job vjB = { 0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vjB, 2, vw_b, f3_b, f4_b, bw, &bz), 0);
    ASSERT_NEAR(bw[0], 1000.0, 1e-9);
    ASSERT_NEAR(bw[1], 2005.0, 1e-9);
    ASSERT_NEAR(bz, 1502.5, 1e-9);
    vjB.vpt2_k11min = 50.0;
    double cw[2] = { 0 }, cz = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjB, 2, vw_b, f3_b, f4_b, cw, &cz), 0);
    ASSERT_NEAR(cw[0], 1000.0, 1e-9);
    ASSERT_NEAR(cw[1], 2008.5295684865926, 1e-9);
    ASSERT_NEAR(cz, 1504.2647842432962, 1e-9);
    ASSERT_TRUE(fabs(cw[1] - bw[1]) > 1e-3);

    /* shared-mode fallback: first disjoint pair corrects, the overlapping pair keeps deperturbed values */
    const double vw_c[3] = { 1000.0, 2005.0, 4010.0 };
    double f3_c[9] = { 0 }, f4_c[9] = { 0 };
    const double wu0 = 1000.0 / VAU, wu1 = 2005.0 / VAU, wu2 = 4010.0 / VAU;
    f3_c[1 * 3 + 0] = 1e-4 * wu0 * sqrt(wu1);
    f3_c[2 * 3 + 1] = 2e-4 * wu1 * sqrt(wu2);
    double dw[3] = { 0 }, dz = 0.0;
    gdft_job vjC = { 0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vjC, 3, vw_c, f3_c, f4_c, dw, &dz), 0);
    ASSERT_NEAR(dw[1], 2005.0, 1e-9);
    ASSERT_NEAR(dz, 3507.5, 1e-9);
    vjC.vpt2_k11min = 50.0;
    double ew[3] = { 0 }, ez = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjC, 3, vw_c, f3_c, f4_c, ew, &ez), 0);
    ASSERT_NEAR(ew[1], 2008.5295684865926, 1e-9);
    ASSERT_NEAR(ew[0], dw[0], 0.0);
    ASSERT_NEAR(ew[2], dw[2], 0.0);
    ASSERT_NEAR(ez, 3509.264784243296, 1e-9);
    ASSERT_TRUE(fabs(ew[1] - dw[1]) > 1e-3);

    /* non-finite coupling guard: overflowed W skips the pair instead of poisoning the bands */
    double f3_d[4] = { 0 }, f4_d[4] = { 0 };
    f3_d[2] = 1e300;
    double mw[2] = { 0 }, mz = 0.0;
    gdft_job vjD = { 0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vjD, 2, vw_b, f3_d, f4_d, mw, &mz), 0);
    ASSERT_NEAR(mw[1], 2005.0, 1e-9);
    vjD.vpt2_k11min = 50.0;
    double nw[2] = { 0 }, nz = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjD, 2, vw_b, f3_d, f4_d, nw, &nz), 0);
    ASSERT_NEAR(nw[0], mw[0], 0.0);
    ASSERT_NEAR(nw[1], mw[1], 0.0);
    ASSERT_NEAR(nz, mz, 0.0);

    /* degenerate limit: detuning far below the old clip stays finite and bounded */
    const double vw_f[2] = { 1000.0, 2000.001 };
    double f3_f[4] = { 0 }, f4_f[4] = { 0 };
    const double wf0 = 1000.0 / VAU, wf1 = 2000.001 / VAU;
    f3_f[2] = 1e-4 * wf0 * sqrt(wf1);
    double fw[2] = { 0 }, fz = 0.0;
    gdft_job vjF = { 0 };
    vjF.vpt2_k11min = 1e-6;
    ASSERT_EQ(gdft_vpt2_finalize(&vjF, 2, vw_f, f3_f, f4_f, fw, &fz), 0);
    /* Expectations use the float32-quantized input (2000.001f = 2000.0009765625 exactly): gate 205840's
     * 2.35e-5/1.17e-5 deltas equal that quantization error to 3 figures, so the band below was Mac-overfit
     * to the double literal. finalize is LAPACK-free pure float64, hence no LAPACK variance can enter;
     * residual cross-libm risk is ~1ulp (1e-13 on these magnitudes) << 1e-9. */
    ASSERT_NEAR(fw[0], 999.9999999998153, 1e-9);
    ASSERT_NEAR(fw[1], 2000.001, 1e-9);
    ASSERT_NEAR(fz, 1500.0005, 1e-9);
    ASSERT_TRUE(fabs(fw[0] - 1000.0) < 1e-6);

    /* overlap vetoes: 1-2 triple, k11mini floor, 1-3 (+k13mini floor), Darling-Dennison */
    const double vw_g[3] = { 1000.0, 2005.0, 3005.0 };
    double f3_g[9] = { 0 }, f4_g[9] = { 0 };
    const double wg0 = 1000.0 / VAU, wg1 = 2005.0 / VAU;
    f3_g[1 * 3 + 0] = 1e-4 * wg0 * sqrt(wg1);
    double gw[3] = { 0 }, gz = 0.0;
    gdft_job vjG = { 0 };
    vjG.vpt2_k11min = 50.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjG, 3, vw_g, f3_g, f4_g, gw, &gz), 0);
    ASSERT_NEAR(gw[1], 2008.5295684865926, 1e-9);
    ASSERT_NEAR(gz, 3006.764784243296, 1e-9);
    vjG.vpt2_k12min = 50.0;
    double gw2[3] = { 0 }, gz2 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjG, 3, vw_g, f3_g, f4_g, gw2, &gz2), 0);
    ASSERT_NEAR(gw2[1], 2005.0, 1e-9);
    ASSERT_NEAR(gz2, 3005.0, 1e-9);
    ASSERT_TRUE(fabs(gw2[1] - gw[1]) > 1e-3);
    vjG.vpt2_k12min = 0.0;
    vjG.vpt2_k11mini = 100.0;
    double gw3[3] = { 0 }, gz3 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjG, 3, vw_g, f3_g, f4_g, gw3, &gz3), 0);
    ASSERT_NEAR(gw3[1], 2005.0, 1e-9);
    ASSERT_TRUE(fabs(gw3[1] - gw[1]) > 1e-3);

    const double vw_h[3] = { 1000.0, 2005.0, 3000.0 };
    double f3_h[9] = { 0 }, f4_h[9] = { 0 };
    f3_h[1 * 3 + 0] = 1e-4 * wg0 * sqrt(wg1);
    double hw[3] = { 0 }, hz = 0.0;
    gdft_job vjH = { 0 };
    vjH.vpt2_k11min = 50.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjH, 3, vw_h, f3_h, f4_h, hw, &hz), 0);
    ASSERT_NEAR(hw[1], 2008.5295684865926, 1e-9);
    ASSERT_NEAR(hz, 3004.264784243296, 1e-9);
    vjH.vpt2_k13min = 50.0;
    double hw2[3] = { 0 }, hz2 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjH, 3, vw_h, f3_h, f4_h, hw2, &hz2), 0);
    ASSERT_NEAR(hw2[1], 2005.0, 1e-9);
    ASSERT_NEAR(hz2, 3002.5, 1e-9);
    vjH.vpt2_k13mini = 100.0;
    double hw3[3] = { 0 }, hz3 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjH, 3, vw_h, f3_h, f4_h, hw3, &hz3), 0);
    ASSERT_NEAR(hw3[1], 2008.5295684865926, 1e-9);

    const double vw_q[3] = { 1000.0, 2005.0, 1002.0 };
    double f3_q[9] = { 0 }, f4_q[9] = { 0 };
    f3_q[1 * 3 + 0] = 1e-4 * wg0 * sqrt(wg1);
    double qw[3] = { 0 }, qz = 0.0;
    gdft_job vjQ = { 0 };
    vjQ.vpt2_k11min = 50.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjQ, 3, vw_q, f3_q, f4_q, qw, &qz), 0);
    ASSERT_NEAR(qw[1], 2008.5295684865926, 1e-9);
    ASSERT_NEAR(qz, 2005.2647842432962, 1e-9);
    vjQ.vpt2_k22min = 50.0;
    double qw2[3] = { 0 }, qz2 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjQ, 3, vw_q, f3_q, f4_q, qw2, &qz2), 0);
    ASSERT_NEAR(qw2[1], 2005.0, 1e-9);
    ASSERT_NEAR(qz2, 2003.5, 1e-9);

    /* RedDim neutrality: explicit full set reproduces the unset path bit-identically */
    gdft_job vjR = { 0 };
    const int idx_all[2] = { 0, 1 };
    vjR.vpt2_reddim_n = 2;
    vjR.vpt2_reddim_idx = idx_all;
    double hw_a[2] = { 0 }, hz_a = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjR, 2, vw_a, f3_a, f4_a, hw_a, &hz_a), 0);
    ASSERT_NEAR(hw_a[0], aw_a[0], 0.0);
    ASSERT_NEAR(hw_a[1], aw_a[1], 0.0);
    ASSERT_NEAR(hz_a, az_a, 0.0);

    /* RedDim subset: frozen mode keeps harmonic values exactly, active block matches directly */
    const double vw_i[3] = { 1000.0, 3000.0, 2005.0 };
    double f3_i[9] = { 0 }, f4_i[9] = { 0 };
    const double wx0 = 1000.0 / VAU, wx1 = 3000.0 / VAU, wx2 = 2005.0 / VAU;
    f3_i[1 * 3 + 0] = 0.1 * wx0 * sqrt(wx1);
    f3_i[2 * 3 + 0] = 2e-4 * wx0 * sqrt(wx2);
    f3_i[0] = 1e-4 * pow(wx0, 1.5);
    double iw[3] = { 0 }, iz = 0.0;
    gdft_job vjI = { 0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vjI, 3, vw_i, f3_i, f4_i, iw, &iz), 0);
    ASSERT_NEAR(iw[0], 999.9783553242161, 1e-9);
    ASSERT_NEAR(iz, 3002.4891774016914, 1e-9);
    const int idx_02[2] = { 0, 2 };
    vjI.vpt2_reddim_n = 2;
    vjI.vpt2_reddim_idx = idx_02;
    double jw[3] = { 0 }, jz = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjI, 3, vw_i, f3_i, f4_i, jw, &jz), 0);
    ASSERT_NEAR(jw[0], 999.9999979166666, 1e-9);
    ASSERT_NEAR(jw[1], 3000.0, 0.0);
    ASSERT_NEAR(jw[2], 2005.0, 1e-9);
    ASSERT_NEAR(jz, 3002.4999986979165, 1e-9);
    ASSERT_TRUE(fabs(jw[0] - iw[0]) > 1e-3);

    /* RedDim gates variational promotion: a frozen partner means no promotion */
    gdft_job vjJ = { 0 };
    vjJ.vpt2_k11min = 50.0;
    vjJ.vpt2_reddim_n = 2;
    const int idx_j[2] = { 0, 2 };
    vjJ.vpt2_reddim_idx = idx_j;
    double kw[3] = { 0 }, kz = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjJ, 3, vw_c, f3_c, f4_c, kw, &kz), 0);
    ASSERT_NEAR(kw[1], dw[1], 0.0);
    ASSERT_NEAR(kz, dz, 0.0);
    ASSERT_TRUE(fabs(kw[1] - ew[1]) > 1e-3);

    /* bad subsets fail loud */
    gdft_job vjK = { 0 };
    const int idx_bad[2] = { 0, 5 };
    vjK.vpt2_reddim_n = 2;
    vjK.vpt2_reddim_idx = idx_bad;
    double kw2[2] = { 0 }, kz2 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjK, 2, vw_b, f3_b, f4_b, kw2, &kz2), -1);
    vjK.vpt2_reddim_n = 3;
    ASSERT_EQ(gdft_vpt2_finalize(&vjK, 2, vw_b, f3_b, f4_b, kw2, &kz2), -1);

    /* Linear symmetric triatomic (CO2 analog): rigid rank 5, one degenerate
     * bend pair plus symmetric/antisymmetric stretches, all closed-form.
     * Longitudinal graph k=2: antisymmetric (centre fixed) w^2=k/m_e,
     * symmetric (COM fixed) w^2=k(1/m_e+2/m_c). Transverse graph k_t=1 gives
     * one internal mode per transverse axis (its other graph mode is the
     * rigid rotation about the in-plane axis, removed by the projector), with
     * w_b^2=k_t(1/m_e+2/m_c): an exact y/z degeneracy pair. Every mode has
     * zero total momentum and zero angular momentum about the COM, so the
     * projector preserves them exactly; residual error is float32 SGEMM
     * rounding (~1e-7 rel), hence the 1e-3 absolute bands (30x+ margin). */
    const double masses_e1[3] = { 16.0, 12.0, 16.0 };
    const double xyz_e1[9] = { -1.2, 0, 0, 0, 0, 0, 1.2, 0, 0 };
    static double hess_e1[81];
    for (int i = 0; i < 81; i++)
        hess_e1[i] = 0.0;
    hess_e1[0 * 9 + 0] = 2.0;
    hess_e1[0 * 9 + 3] = -2.0;
    hess_e1[3 * 9 + 0] = -2.0;
    hess_e1[3 * 9 + 3] = 4.0;
    hess_e1[3 * 9 + 6] = -2.0;
    hess_e1[6 * 9 + 3] = -2.0;
    hess_e1[6 * 9 + 6] = 2.0;
    for (int b = 1; b <= 2; b++) {
        const int c0 = b, c1 = 3 + b, c2 = 6 + b;
        hess_e1[c0 * 9 + c0] = 1.0;
        hess_e1[c0 * 9 + c1] = -1.0;
        hess_e1[c1 * 9 + c0] = -1.0;
        hess_e1[c1 * 9 + c1] = 2.0;
        hess_e1[c1 * 9 + c2] = -1.0;
        hess_e1[c2 * 9 + c1] = -1.0;
        hess_e1[c2 * 9 + c2] = 1.0;
    }
    double rig_e1[6 * 9] = { 0 };
    int64_t rank_e1 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_e1, xyz_e1, 1e-6, rig_e1, &rank_e1), 0);
    ASSERT_EQ(rank_e1, 5);
    double w_e1[4] = { 0 }, m_e1[4 * 9] = { 0 }, z_e1 = -1.0;
    ASSERT_EQ(gdft_harm(&bl, 3, masses_e1, hess_e1, rig_e1, rank_e1, NULL, 100.0, 1e-3, 2.0, w_e1, m_e1, &z_e1, NULL), 0);
    const double ea_e1 = 100.0 * sqrt(2.0 / 16.0);
    const double eb_e1 = 100.0 * sqrt(1.0 / 16.0 + 2.0 / 12.0);
    const double es_e1 = 100.0 * sqrt(2.0 * (1.0 / 16.0 + 2.0 / 12.0));
    ASSERT_NEAR(w_e1[0], ea_e1, 1e-3);
    ASSERT_NEAR(w_e1[1], eb_e1, 1e-3);
    ASSERT_NEAR(w_e1[2], eb_e1, 1e-3);
    ASSERT_NEAR(w_e1[3], es_e1, 1e-3);
    ASSERT_TRUE(fabs(w_e1[1] - w_e1[2]) <= 1e-3);
    double dot_e1 = 0.0;
    for (int i = 0; i < 9; i++)
        dot_e1 += (double)m_e1[1 * 9 + i] * (double)m_e1[2 * 9 + i];
    ASSERT_TRUE(fabs(dot_e1) <= 1e-5);
    ASSERT_NEAR(z_e1, 0.5 * (w_e1[0] + w_e1[1] + w_e1[2] + w_e1[3]) * 1e-3, 1e-6);

    /* Near-linear bend: same Hessian, terminal atom rotated 5 deg about the
     * centre (bond angle 175 deg). Rank flips 5 -> 6 (analytic for any
     * nonlinear geometry; the 6th Gram singular value is O(bend^2) ~ 1e-2
     * relative, far above the 1e-6 cut). 4 linear modes -> 3 bent modes:
     * the in-plane bend becomes the 6th rigid rotation and is projected
     * out; survivors are the antisym stretch (ea), the out-of-plane bend
     * (eb, orthogonal to the bend plane, unaffected to first order), and
     * the sym stretch (es). Eigenvalues shift by O(theta^2) ~ 1%
     * (theta = 0.087 rad, theta^2 ~ 7.6e-3: absolute shifts ~0.3-0.5
     * cm-1 on ea ~ 35.4 / eb ~ 47.9 / es ~ 67.7), so every mode stays
     * positive and within 5.0 cm-1 of its linear value (10x+ margin,
     * structural bound not a fit). The unrotated-Hessian inconsistency is
     * O(theta) in matrix elements (~k*sin(theta) ~ 0.17) but moves
     * eigenvalues by only ~1-1.5 cm-1, still inside the 5.0 band (3x+).
     * Sorted gaps (eb-ea ~12.5, es-eb ~19.8) >> shifts (<1.5), so ascending
     * order is preserved with no relabeling (overlap diagonal > 0.996);
     * identity across geometries follows from gap/shift scale separation,
     * not index order alone. No bend pair remains in the bent case, so
     * there is no split pin; the separation pin below guards against
     * collapse/mislabel instead (analytical gap ~19.8, 2x margin,
     * structural not a fit). TRIAGE 205870: :632/:633 failed together
     * because the old :633 (<5.0 on w_e2[1]-w_e2[2]) contradicted :632
     * analytically (|eb-es| ~19.8); PIN side was wrong, engine ascending
     * sort + projector correct. Fixed by replacing the split pin with the
     * separation pin. TRIAGE 205871: mapping pin :646 STILL failed with
     * separation holding because xyz_e2 itself was wrong: -1.2*bc5 puts
     * both terminals on the same side (bond angle 5 deg, O...O ~0.105,
     * an O(1) different molecule), contradicting the 175 deg claim and the
     * oracle CO2BENT5 row (175 deg, correct sign). Fixed the sign to
     * +1.2*bc5; the O(theta^2) bound above applies to the corrected 175
     * deg geometry. Engine exonerated twice over. */
    const double bc5 = cos(5.0 * 3.141592653589793 / 180.0);
    const double bs5 = sin(5.0 * 3.141592653589793 / 180.0);
    const double xyz_e2[9] = { -1.2, 0, 0, 0, 0, 0, (double)(1.2 * bc5), (double)(1.2 * bs5), 0 };
    double rig_e2[6 * 9] = { 0 };
    int64_t rank_e2 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 3, masses_e1, xyz_e2, 1e-6, rig_e2, &rank_e2), 0);
    ASSERT_EQ(rank_e2, 6);
    double w_e2[3] = { 0 }, z_e2 = -1.0;
    ASSERT_EQ(gdft_harm(&bl, 3, masses_e1, hess_e1, rig_e2, rank_e2, NULL, 100.0, 1e-3, 2.0, w_e2, NULL, &z_e2, NULL), 0);
    ASSERT_TRUE(w_e2[0] > 0.0 && w_e2[1] > 0.0 && w_e2[2] > 0.0);
    ASSERT_TRUE(fabs(w_e2[0] - ea_e1) < 5.0 && fabs(w_e2[1] - eb_e1) < 5.0 && fabs(w_e2[2] - es_e1) < 5.0);
    ASSERT_TRUE((w_e2[2] - w_e2[1]) > 10.0);
    ASSERT_NEAR(z_e2, 0.5 * (w_e2[0] + w_e2[1] + w_e2[2]) * 1e-3, 1e-6);

    /* Heavy-atom low mode (Cl2 analog): masses 35.45, weak spring k=0.5.
     * Closed form w=100*sqrt(2k/(2m))=100/sqrt(m); float32 SGEMM rounding is
     * ~1e-7 rel, so the 1e-3 absolute band is 600x margin. Solver relevance:
     * heavy-atom stretches sit at the soft end where projectors and ZPE
     * accumulation lose precision first. */
    const double masses_e3[2] = { 35.45, 35.45 };
    const double xyz_e3[6] = { 0, 0, 0, 2.0, 0, 0 };
    const double hess_e3[36] = {
        0.5, 0, 0, -0.5, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        -0.5, 0, 0, 0.5, 0, 0,
        0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    };
    double rig_e3[6 * 6] = { 0 };
    int64_t rank_e3 = 0;
    ASSERT_EQ(gdft_rigid_modes(&bl, 2, masses_e3, xyz_e3, 1e-6, rig_e3, &rank_e3), 0);
    ASSERT_EQ(rank_e3, 5);
    double w_e3[1] = { 0 }, z_e3 = -1.0;
    ASSERT_EQ(gdft_harm(&bl, 2, masses_e3, hess_e3, rig_e3, rank_e3, NULL, 100.0, 1e-3, 2.0, w_e3, NULL, &z_e3, NULL), 0);
    const double mcl = (double)35.45;
    ASSERT_NEAR(w_e3[0], 100.0 * sqrt(1.0 / mcl), 1e-3);
    ASSERT_NEAR(z_e3, 0.5 * w_e3[0] * 1e-3, 1e-6);

    /* Floppy torsion (H2O2-analog 50 cm-1 mode): quasi-RRHO structural pins.
     * cut=0 is pure harmonic; the kernel never touches e_tot in the RRHO
     * branch, so E is cut-invariant bit-identically (same flops, 0.0 band).
     * Entropy interpolates monotonically from the harmonic value toward the
     * rotor value as the cut grows (weight 1/(1+(cut/wn)^4) is monotone in
     * cut), so ent(0), ent(50), ent(200) are strictly ordered without
     * asserting which end is larger. The cut=0 row is additionally pinned to
     * the closed-form harmonic oscillator evaluated in double (same-flop
     * expression; 1e-12 covers compiler reassociation only). */
    const double w_e4[1] = { 50.0 };
    double e4_0 = 0.0, s4_0 = 0.0, e4_50 = 0.0, s4_50 = 0.0, e4_200 = 0.0, s4_200 = 0.0;
    gdft_vib_terms(1, w_e4, 298.15, 0.0, 4.556335e-6, 2.99792458e10, &e4_0, &s4_0);
    gdft_vib_terms(1, w_e4, 298.15, 50.0, 4.556335e-6, 2.99792458e10, &e4_50, &s4_50);
    gdft_vib_terms(1, w_e4, 298.15, 200.0, 4.556335e-6, 2.99792458e10, &e4_200, &s4_200);
    ASSERT_NEAR(e4_50, e4_0, 0.0);
    ASSERT_NEAR(e4_200, e4_0, 0.0);
    ASSERT_TRUE(((s4_50 - s4_0) * (s4_200 - s4_50)) > 0.0);
    const double q4 = 50.0 * 4.556335e-6;
    const double kb4 = 1.380649e-23 / 4.3597447222071e-18;
    const double rat4 = q4 / (kb4 * 298.15);
    const double er4 = exp(rat4);
    ASSERT_NEAR(e4_0, q4 * (0.5 + 1.0 / (er4 - 1.0)), 1e-12);
    ASSERT_NEAR(s4_0, kb4 * (rat4 / (er4 - 1.0) - log1p(-exp(-rat4))), 1e-12);

    /* Anharmonic X-H regime kernel limit (HF/HCl-analog 4000 cm-1 stretch):
     * at T=298.15 rat~19.3 < 500, so the full harmonic-oscillator branch
     * runs; E is ZPE plus an exp(-rat)-suppressed tail and S is
     * exp(-rat)-suppressed. Bounds are analytic (not fitted): the tail is
     * quantum/(e^rat-1) <= 2*quantum*e^-rat and
     * S = kb*(rat*e^-rat+...) <= 2*kb*(rat+1)*e^-rat; each pinned with 10x
     * headroom against a bound computed in-test from first principles. */
    const double w_e5[1] = { 4000.0 };
    double e5 = -1.0, s5 = -1.0;
    gdft_vib_terms(1, w_e5, 298.15, 0.0, 4.556335e-6, 2.99792458e10, &e5, &s5);
    const double q5 = 4000.0 * 4.556335e-6;
    const double kb5 = 1.380649e-23 / 4.3597447222071e-18;
    const double rat5 = q5 / (kb5 * 298.15);
    ASSERT_TRUE(rat5 < 500.0);
    ASSERT_TRUE(fabs(e5 - 0.5 * q5) < 10.0 * 2.0 * q5 * exp(-rat5));
    ASSERT_TRUE(s5 > 0.0 && s5 < 10.0 * 2.0 * kb5 * (rat5 + 1.0) * exp(-rat5));
    ASSERT_TRUE(e5 > 0.0);

    /* CO2 Fermi analog: bend overtone 2x667=1334 against the 1333 stretch,
     * detuning -1 cm-1. With k11min=50 the pair promotes variationally;
     * closed form with W=phi/4 (phi=1e-4 dimensionless): the fundamental keeps
     * its identity and is pushed away from the overtone above it, landing on
     * avg-sqrt(d^2+W^2), while the lower (overtone-side) mode stays harmonic;
     * ZPE is
     * the half-sum (structural identity pinning the recompute wiring). The
     * nonresonant control (detuning 666) stays deperturbed within 1e-9 of
     * the unset path, mirroring the existing interpolation-constancy pin.
     * finalize is LAPACK-free pure float64, hence the 1e-9 bands. */
    const double vw_e6[3] = { 667.0, 1333.0, 3000.0 };
    double f3_e6[9] = { 0 }, f4_e6[9] = { 0 };
    const double ue0 = 667.0 / VAU, ue1 = 1333.0 / VAU;
    f3_e6[1 * 3 + 0] = 1e-4 * ue0 * sqrt(ue1);
    gdft_job vjE6 = { 0 };
    vjE6.vpt2_k11min = 50.0;
    double ew_e6[3] = { 0 }, ez_e6 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjE6, 3, vw_e6, f3_e6, f4_e6, ew_e6, &ez_e6), 0);
    const double W_e6 = 1e-4 / 4.0 * VAU;
    const double avg_e6 = (2.0 * 667.0 + 1333.0) / 2.0;
    const double d_e6 = (2.0 * 667.0 - 1333.0) / 2.0;
    ASSERT_NEAR(ew_e6[1], avg_e6 - sqrt(d_e6 * d_e6 + W_e6 * W_e6), 1e-9);
    ASSERT_NEAR(ew_e6[0], 667.0, 1e-9);
    ASSERT_NEAR(ew_e6[2], 3000.0, 1e-9);
    ASSERT_NEAR(ez_e6, 0.5 * (ew_e6[0] + ew_e6[1] + ew_e6[2]), 1e-9);
    ASSERT_TRUE(fabs(ew_e6[1] - 1333.0) > 1.0);
    const double vw_e6b[3] = { 667.0, 2000.0, 3000.0 };
    gdft_job vjE6b = { 0 };
    vjE6b.vpt2_k11min = 50.0;
    double ew_eb[3] = { 0 }, ez_eb = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjE6b, 3, vw_e6b, f3_e6, f4_e6, ew_eb, &ez_eb), 0);
    gdft_job vjE6c = { 0 };
    double ew_ec[3] = { 0 }, ez_ec = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vjE6c, 3, vw_e6b, f3_e6, f4_e6, ew_ec, &ez_ec), 0);
    ASSERT_NEAR(ew_eb[0], ew_ec[0], 1e-9);
    ASSERT_NEAR(ew_eb[1], ew_ec[1], 1e-9);
    ASSERT_NEAR(ew_eb[2], ew_ec[2], 1e-9);
    ASSERT_NEAR(ez_eb, ez_ec, 1e-9);

    /* K11MinI floor: W_e6 > 0 is ~0.55 cm-1; floor above |W| suppresses promotion */
    gdft_job vj_floor = vjE6;
    vj_floor.vpt2_k11mini = 10.0;
    double ew_fl[3] = { 0 }, ez_fl = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_floor, 3, vw_e6, f3_e6, f4_e6, ew_fl, &ez_fl), 0);
    ASSERT_NEAR(ew_fl[1], 1333.0, 1e-9);

    /* K12Min (w0+w2-w1) and K22Min (|w0-w1|) and K13Min (|3*w0-w1|) vetoes on the Fermi pair */
    gdft_job vj_k22 = vjE6;
    vj_k22.vpt2_k22min = 700.0;
    double ew_k22[3] = { 0 }, ez_k22 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_k22, 3, vw_e6, f3_e6, f4_e6, ew_k22, &ez_k22), 0);
    ASSERT_NEAR(ew_k22[1], 1333.0, 1e-9);

    gdft_job vj_k13 = vjE6;
    vj_k13.vpt2_k13min = 700.0;
    double ew_k13[3] = { 0 }, ez_k13 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_k13, 3, vw_e6, f3_e6, f4_e6, ew_k13, &ez_k13), 0);
    ASSERT_NEAR(ew_k13[1], 1333.0, 1e-9);

    gdft_job vj_k13i = vj_k13;
    vj_k13i.vpt2_k13mini = 10.0; /* |W| < 10 cm-1 bypasses 1-3 veto */
    double ew_k13i[3] = { 0 }, ez_k13i = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_k13i, 3, vw_e6, f3_e6, f4_e6, ew_k13i, &ez_k13i), 0);
    ASSERT_NEAR(ew_k13i[1], ew_e6[1], 1e-9);

    const double vw_12[3] = { 667.0, 1333.0, 666.0 };
    gdft_job vj_k12 = vjE6;
    vj_k12.vpt2_k12min = 5.0;
    double ew_k12[3] = { 0 }, ez_k12 = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_k12, 3, vw_12, f3_e6, f4_e6, ew_k12, &ez_k12), 0);
    ASSERT_NEAR(ew_k12[1], 1333.0, 1e-9);

    /* RedDim active subset: frozen mode keeps harmonic freq & harmonic ZPE; bad subset returns -1 */
    const int red_idx[2] = { 0, 1 };
    gdft_job vj_red = vjE6;
    vj_red.vpt2_reddim_n = 2;
    vj_red.vpt2_reddim_idx = red_idx;
    double ew_red[3] = { 0 }, ez_red = 0.0;
    ASSERT_EQ(gdft_vpt2_finalize(&vj_red, 3, vw_e6, f3_e6, f4_e6, ew_red, &ez_red), 0);
    ASSERT_NEAR(ew_red[2], 3000.0, 1e-9);
    ASSERT_NEAR(ew_red[1], ew_e6[1], 1e-9);
    const int bad_idx[1] = { 3 };
    gdft_job vj_bad = { .vpt2_reddim_n = 1, .vpt2_reddim_idx = bad_idx };
    ASSERT_EQ(gdft_vpt2_finalize(&vj_bad, 3, vw_e6, f3_e6, f4_e6, ew_red, &ez_red), -1);

    /* Parity C11 kernels: gdft_quad_moment and gdft_dip_origin */
    {
        const int z[2] = { 8, 1 };
        const double xyz[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 2.0 };
        const double orig[3] = { 0.0, 0.0, 0.5 };
        const double dm[4] = { 2.0, 0.0, 0.0, 1.0 };
        double r_ao[12] = { 0 };
        r_ao[2 * 4 + 0] = 0.25;
        r_ao[2 * 4 + 3] = 1.5;
        double dip[3] = { 0 };
        ASSERT_EQ(gdft_dip_origin(2, 2, z, xyz, orig, r_ao, dm, dip), 0);
        ASSERT_NEAR(dip[0], 0.0, 1e-14);
        ASSERT_NEAR(dip[1], 0.0, 1e-14);
        ASSERT_NEAR(dip[2], (8.0 * (-0.5) + 1.0 * 1.5) - (0.25 * 2.0 + 1.5 * 1.0), 1e-14);
        ASSERT_EQ(gdft_dip_origin(2, 2, NULL, xyz, orig, r_ao, dm, dip), -1);

        double rr_ao[36] = { 0 };
        rr_ao[8 * 4 + 0] = 0.5;
        rr_ao[8 * 4 + 3] = 2.0;
        double quad[9] = { 0 };
        ASSERT_EQ(gdft_quad_moment(2, 2, z, xyz, orig, rr_ao, dm, quad), 0);
        ASSERT_NEAR(quad[0], 0.0, 1e-14);
        ASSERT_NEAR(quad[8], (8.0 * 0.25 + 1.0 * 2.25) - (0.5 * 2.0 + 2.0 * 1.0), 1e-14);
        ASSERT_EQ(gdft_quad_moment(2, 2, z, xyz, orig, NULL, dm, quad), -1);
    }

    return _gdft_nfail ? 1 : 0;
}
