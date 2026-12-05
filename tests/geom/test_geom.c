#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* Krylov orth & residual */
    const double b0[3] = { 1.0, 0.0, 0.0 };
    double cands[6] = { 1.0, 1.0, 0.0, 0.5, 0.0, 0.0 };
    double kout[6] = { 0 };
    int64_t kcnt = 0;
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 1, 3, 1e-6, 1e-6, cands, b0, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 1);
    ASSERT_NEAR(kout[0], 0.0, 1e-6);
    ASSERT_NEAR(fabs(kout[1]), 1.0, 1e-6);

    const double proj[6] = { 1.0, 0.0, 0.0, 0.0, 2.0, 0.0 };
    const double coeff[4] = { 1.0, 0.0, 0.0, 1.0 };
    const double prod[2 * 3] = { 1.0, 0.0, 0.0, 0.0, 2.0, 0.0 };
    const double wt[3] = { 1.0, 2.0, 1.0 };
    double res[2 * 3] = { 0 }, norms[2] = { 0 };
    ASSERT_EQ(gdft_krylov_res(&bl, 2, 2, 3, 1, proj, coeff, prod, wt, res, norms), 0);
    ASSERT_NEAR(norms[0], 0.0, 1e-6);
    ASSERT_NEAR(norms[1], 0.0, 1e-6);

    /* Internal coordinates: eval_q, q_diff (dihedral wrap), wilson_mat vs FD */
    const double xyz[12] = {
        0.0, 0.0, 0.0,
        1.5, 0.0, 0.0,
        1.5, 1.5, 0.0,
        1.5, 1.5, 1.5
    };
    const int32_t specs[15] = {
        0, 0, 1, 0, 0, /* bond 0-1 */
        1, 0, 1, 2, 0, /* angle 0-1-2 */
        2, 0, 1, 2, 3 /* dihedral 0-1-2-3 */
    };
    double q[3] = { 0 };
    gdft_geom_q(4, xyz, 3, specs, q);
    ASSERT_NEAR(q[0], 1.5, 1e-6);
    ASSERT_NEAR(q[1], (double)(M_PI / 2.0), 1e-5);
    ASSERT_NEAR(q[2], (double)(M_PI / 2.0), 1e-5);

    const double tgt[3] = { 1.5, (double)(M_PI / 2.0), (double)(-M_PI + 0.1) };
    const double cur[3] = { 1.5, (double)(M_PI / 2.0), (double)(M_PI - 0.1) };
    double dq[3] = { 0 };
    gdft_geom_dq(3, specs, tgt, cur, dq);
    ASSERT_NEAR(dq[2], 0.2, 1e-5);

    double B[3 * 12] = { 0 };
    gdft_geom_bmat(4, xyz, 3, specs, B);
    const double h = 1e-3;
    for (int dof = 0; dof < 12; dof++) {
        double xp[12], xm[12], qp[3], qm[3];
        memcpy(xp, xyz, sizeof(xp));
        memcpy(xm, xyz, sizeof(xm));
        xp[dof] += h;
        xm[dof] -= h;
        gdft_geom_q(4, xp, 3, specs, qp);
        gdft_geom_q(4, xm, 3, specs, qm);
        for (int ic = 0; ic < 3; ic++)
            ASSERT_NEAR(B[ic * 12 + dof], (qp[ic] - qm[ic]) / (2.0 * h), 2e-3);
    }

    /* Bond detection */
    const double rad[4] = { 0.7, 0.7, 0.7, 0.7 };
    int32_t bl_l[6] = { 0 }, bl_r[6] = { 0 };
    int64_t nb = gdft_geom_bonds(4, xyz, rad, 1.3, bl_l, bl_r);
    ASSERT_EQ(nb, 3);

    /* Projected BFGS: descent direction and step norm cap */
    double inv_h[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
    const double P[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 };
    const double pos[3] = { 1.0, 2.0, 0.0 };
    const double pgrad[3] = { 0.6, 0.8, 0.0 };
    double dir[3] = { 0 };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, pos, pgrad, NULL, NULL, 0, 0.5, dir), 0);
    ASSERT_NEAR(dir[2], 0.0, 1e-6);
    double dnorm = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    ASSERT_NEAR(dnorm, 0.5, 1e-5);
    ASSERT_TRUE(dir[0] * pgrad[0] + dir[1] * pgrad[1] < 0.0);

    /* NEB reparam & step, IRC step */
    double path[3 * 2] = { 0.0, 0.0, 0.2, 0.0, 2.0, 0.0 };
    gdft_geom_reparam(3, 2, path);
    ASSERT_NEAR(path[2], 1.0, 1e-5);
    ASSERT_NEAR(path[3], 0.0, 1e-5);

    const double neb_f[2] = { 10.0, 0.0 };
    gdft_geom_nebs(3, 2, path, neb_f, 0.5, 0.25);
    ASSERT_NEAR(path[2], 1.25, 1e-5);

    const double irc_g[2] = { 1.0, 0.0 };
    const double irc_h[4] = { 2.0, 0.0, 0.0, 3.0 };
    const double irc_d[2] = { 0.0, 0.0 };
    double irc_s[2] = { 0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, irc_g, irc_h, irc_d, 0.1, irc_s), 0);
    double snorm = sqrt(irc_s[0] * irc_s[0] + irc_s[1] * irc_s[1]);
    ASSERT_TRUE(snorm <= 0.1 + 1e-5);

    /* gdft_proj_occ, gdft_expand_occ, gdft_proj_d */
    const double g_facs[2 * 9] = {
        1, 0, 0, 0, 2, 0, 0, 0, 3,
        0, 1, 0, 1, 0, 0, 0, 0, 1
    };
    const double g_occ[3 * 2] = { 1, 0, 0, 1, 0, 0 };
    const double g_virt[3 * 1] = { 0, 0, 1 };
    double g_out[2 * 4] = { 0 }, g_wts[2 * 9] = { 0 };
    ASSERT_EQ(gdft_proj_occ(&bl, 2, 3, 2, g_facs, g_occ, 1, g_out), 0);
    ASSERT_NEAR(g_out[0], 1.0, 1e-6);
    ASSERT_NEAR(g_out[3], 2.0, 1e-6);
    ASSERT_EQ(gdft_expand_occ(&bl, 2, 3, 2, g_out, g_occ, 0.5, 1, g_wts), 0);
    ASSERT_NEAR(g_wts[0], 0.5, 1e-6);

    double o_oo[4] = { 0 }, o_ov[2] = { 0 }, f_oo[4] = { 0 }, f_ov[2] = { 0 };
    ASSERT_EQ(gdft_proj_d(&bl, 1, 3, 2, 1, 1, g_occ, g_virt, g_facs, g_facs + 9, o_oo, o_ov, f_oo, f_ov), 0);
    ASSERT_NEAR(o_oo[0], 1.0, 1e-6);
    ASSERT_NEAR(f_ov[0], 0.0, 1e-6);

    /* krylov_orth edge cases & krylov_res with wt=NULL */
    ASSERT_EQ(gdft_krylov_orth(&bl, 0, 1, 3, 1e-6, 1e-6, cands, b0, kout, &kcnt), 0);
    double c_k0[6] = { 1, 0, 0, 0, 1, 0 };
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 0, 3, 1e-6, 1e-6, c_k0, NULL, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 2);
    double c_dep[3] = { 2.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_krylov_orth(&bl, 1, 1, 3, 1e-6, 1e-6, c_dep, b0, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 0);
    ASSERT_EQ(gdft_krylov_res(&bl, 2, 2, 3, 1, proj, coeff, prod, NULL, res, norms), 0);
    ASSERT_NEAR(norms[0], 0.0, 1e-6);

    /* gdft_geom_pinv (tall, wide, rank-deficient, empty) */
    double pinv_out[6] = { 0 };
    ASSERT_EQ(gdft_geom_pinv(0, 3, NULL, 1e-6, pinv_out), 0);
    const double A_tall[3 * 2] = { 1, 0, 0, 2, 0, 0 };
    ASSERT_EQ(gdft_geom_pinv(3, 2, A_tall, 1e-6, pinv_out), 0);
    ASSERT_NEAR(pinv_out[0], 1.0, 1e-5);
    ASSERT_NEAR(pinv_out[4], 0.5, 1e-5);
    const double A_wide[2 * 3] = { 1, 0, 0, 0, 2, 0 };
    ASSERT_EQ(gdft_geom_pinv(2, 3, A_wide, 1e-6, pinv_out), 0);
    ASSERT_NEAR(pinv_out[0], 1.0, 1e-5);
    ASSERT_NEAR(pinv_out[3], 0.5, 1e-5);
    const double A_rank[4] = { 1, 2, 2, 4 };
    double pinv_rk[4] = { 0 };
    ASSERT_EQ(gdft_geom_pinv(2, 2, A_rank, 1e-4, pinv_rk), 0);

    /* gdft_geom_bxf & gdft_geom_cproj */
    double bx_xyz[12];
    memcpy(bx_xyz, xyz, sizeof(bx_xyz));
    const double d_int[3] = { 0.1, 0.0, 0.0 };
    ASSERT_EQ(gdft_geom_bxf(&bl, 4, bx_xyz, 3, specs, d_int, 15, 1e-5, 1e-6), 0);
    double q_after[3] = { 0 };
    gdft_geom_q(4, bx_xyz, 3, specs, q_after);
    ASSERT_NEAR(q_after[0], 1.6, 1e-4);

    double c_proj[12 * 12] = { 0 }, c_res[3] = { 0 };
    ASSERT_EQ(gdft_geom_cproj(&bl, 4, xyz, 0, specs, q, 1e-6, c_proj, c_res), 0);
    ASSERT_EQ(gdft_geom_cproj(&bl, 4, xyz, 3, specs, q, 1e-6, c_proj, c_res), 0);
    ASSERT_NEAR(c_res[0], 0.0, 1e-6);

    /* gdft_geom_pbfgs with has_prev=1 (pos curvature, neg curvature, bad inv_hess) */
    const double prev_p[3] = { 0.5, 1.5, 0.0 };
    const double prev_g[3] = { 0.1, 0.2, 0.0 };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, pos, pgrad, prev_p, prev_g, 1, 0.5, dir), 0);
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, prev_p, pgrad, pos, prev_g, 1, 0.5, dir), 0);
    double bad_h[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, bad_h, P, pos, pgrad, NULL, NULL, 0, 0.5, dir), 0);
    ASSERT_TRUE(dir[0] * pgrad[0] + dir[1] * pgrad[1] < 0.0);

    /* gdft_geom_prfo & gdft_geom_bofill */
    double prfo_s[3] = { 0 };
    ASSERT_EQ(gdft_geom_prfo(&bl, 0, pgrad, inv_h, 0.5, prfo_s), 0);
    const double sad_h[9] = { -2.0, 0, 0, 0, 3.0, 0, 0, 0, 5.0 };
    const double sad_g[3] = { 0.2, 0.6, 1.0 };
    ASSERT_EQ(gdft_geom_prfo(&bl, 3, sad_g, sad_h, 0.05, prfo_s), 0);
    ASSERT_NEAR(sqrt(prfo_s[0] * prfo_s[0] + prfo_s[1] * prfo_s[1] + prfo_s[2] * prfo_s[2]), 0.05, 1e-5);
    const double zero_g2[3] = { 0.2, 0.0, 0.0 };
    ASSERT_EQ(gdft_geom_prfo(&bl, 3, zero_g2, sad_h, 1.0, prfo_s), 0);

    double bof_out[9] = { 0 };
    const double zero_v[3] = { 0, 0, 0 };
    gdft_geom_bofill(3, sad_h, zero_v, sad_g, bof_out);
    const double bof_s[3] = { 0.1, 0.2, -0.1 };
    const double bof_dg[3] = { -0.1, 0.5, -0.4 };
    gdft_geom_bofill(3, sad_h, bof_s, bof_dg, bof_out);
    ASSERT_NEAR(bof_out[1], bof_out[3], 1e-6);

    /* gdft_geom_irc bisection & n<=0 */
    ASSERT_EQ(gdft_geom_irc(&bl, 0, irc_g, irc_h, irc_d, 0.1, irc_s), 0);
    const double big_g[2] = { 10.0, 5.0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, irc_h, irc_d, 0.05, irc_s), 0);
    ASSERT_NEAR(sqrt(irc_s[0] * irc_s[0] + irc_s[1] * irc_s[1]), 0.05, 1e-4);

    /* gdft_geom_ibasis, proj_hess, min_mode */
    const double rig[2 * 4] = { 1, 0, 0, 0, 0, 1, 0, 0 };
    double ibas[4 * 2] = { 0 };
    ASSERT_EQ(gdft_geom_ibasis(&bl, 4, 4, rig, ibas), 0);
    ASSERT_EQ(gdft_geom_ibasis(&bl, 4, 2, rig, ibas), 0);
    const double H4[16] = {
        1, 0, 0, 0,
        0, 2, 0, 0,
        0, 0, 3, 1,
        0, 0, 1, 3
    };
    double Hint[4] = { 0 };
    ASSERT_EQ(gdft_geom_phess(&bl, 4, 0, ibas, H4, Hint), 0);
    ASSERT_EQ(gdft_geom_phess(&bl, 4, 2, ibas, H4, Hint), 0);
    ASSERT_NEAR(Hint[0] + Hint[3], 6.0, 1e-5);

    const double sq_m4[4] = { 1, 1, 1, 1 };
    double low_ev = 0.0, low_md[4] = { 0 };
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 0, ibas, sq_m4, H4, &low_ev, low_md), 0);
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 2, ibas, sq_m4, H4, &low_ev, low_md), 0);
    ASSERT_NEAR(low_ev, 2.0, 1e-4);

    /* gdft_geom_nebf, reparam (n<3 & zero len), gsm_perp */
    const double neb_xyz[5 * 2] = { 0, 0, 1, 0, 2, 0, 3, 0, 4, 0 };
    const double neb_e[5] = { 0.0, 0.5, 1.0, 0.4, 0.1 };
    const double neb_g[5 * 2] = { 0, 0, 0.1, 0.2, 0.3, 0.4, -0.2, 0.1, 0, 0 };
    double neb_out[3 * 2] = { 0 }, max_f = 0.0;
    gdft_geom_nebf(5, 2, neb_xyz, neb_e, neb_g, 1.0, 2, neb_out, &max_f);
    ASSERT_TRUE(max_f > 0.0);
    const double neb_e2[5] = { 1.0, 0.5, 1.0, 0.4, 0.1 };
    gdft_geom_nebf(5, 2, neb_xyz, neb_e2, neb_g, 1.0, 2, neb_out, &max_f);
    const double neb_e3[5] = { 0.0, 1.0, 0.5, 0.4, 0.1 };
    gdft_geom_nebf(5, 2, neb_xyz, neb_e3, neb_g, 1.0, 1, neb_out, &max_f);
    const double neb_zero[5 * 2] = { 0 };
    gdft_geom_nebf(5, 2, neb_zero, neb_e, neb_g, 1.0, 2, neb_out, &max_f);
    double zero_path[3 * 2] = { 0 };
    gdft_geom_reparam(2, 2, zero_path);
    gdft_geom_reparam(3, 2, zero_path);

    const double gsm_node[3] = { 1.0, 2.0, 3.0 };
    const double gsm_dir[3] = { 1.0, 0.0, 0.0 };
    const double gsm_grad[3] = { 5.0, 3.0, 4.0 };
    double gsm_out[3] = { 0 };
    gdft_geom_perp(3, gsm_node, gsm_dir, gsm_grad, 1.0, 0.5, gsm_out);
    ASSERT_NEAR(gsm_out[0], 1.0, 1e-6);
    const double gsm_zero[3] = { 0, 0, 0 };
    gdft_geom_perp(3, gsm_node, gsm_zero, gsm_grad, 0.1, 10.0, gsm_out);

    /* gdft_geom_hinv: a rigid translation is free in the model, so only the shift stiffens it */
    const double h2o[9] = { 0.0, 0.0, 0.22, 0.0, 1.43, -0.89, 0.0, -1.43, -0.89 };
    const double h2o_rad[3] = { 1.25, 0.59, 0.59 };
    double hinv[81] = { 0 };
    ASSERT_EQ(gdft_geom_hinv(3, h2o, h2o_rad, 1.3, 0.45, 0.15, 0.03, 1e-6, hinv), 0);
    double quad = 0.0;
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            ASSERT_NEAR(hinv[i * 9 + j], hinv[j * 9 + i], 1e-3);
            if (i % 3 == 0 && j % 3 == 0)
                quad += hinv[i * 9 + j] / 3.0;
        }
        ASSERT_TRUE(hinv[i * 9 + i] > 0.0);
    }
    ASSERT_NEAR(quad, 1.0 / 0.03, 0.05);

    /* Adversarial stress tests: Bofill noisy/zero secant, IRC bounds, min-mode near-degeneracy */
    const double bof_zero_s[3] = { 0.0, 0.0, 0.0 };
    gdft_geom_bofill(3, sad_h, bof_zero_s, bof_dg, bof_out);
    for (int i = 0; i < 9; i++)
        ASSERT_NEAR(bof_out[i], sad_h[i], 1e-6);
    const double bof_big_s[3] = { 0.5, -0.3, 0.2 };
    const double bof_big_dg[3] = { -12.0, 8.5, -5.0 };
    gdft_geom_bofill(3, sad_h, bof_big_s, bof_big_dg, bof_out);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            ASSERT_NEAR(bof_out[i * 3 + j], bof_out[j * 3 + i], 1e-5);

    const double neg_h[4] = { -2.0, 0.1, 0.1, 3.0 };
    const double neg_d[2] = { 0.0, 0.0 };
    double irc_neg[2] = { 0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, neg_h, neg_d, 0.02, irc_neg), 0);
    ASSERT_NEAR(sqrt(irc_neg[0] * irc_neg[0] + irc_neg[1] * irc_neg[1]), 0.02, 1e-4);
    const double unit_h[4] = { 1.0, 0.0, 0.0, 1.0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, unit_h, neg_d, 0.05, irc_neg), 0);
    ASSERT_NEAR(sqrt(irc_neg[0] * irc_neg[0] + irc_neg[1] * irc_neg[1]), 0.05, 1e-4);
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, unit_h, neg_d, 0.0, irc_neg), 0);
    ASSERT_NEAR(irc_neg[0], 0.0, 1e-6);

    const double H_deg[16] = {
        -0.5, 0, 0, 0,
        0, -0.5 + 1e-4, 0, 0,
        0, 0, 1.0, 0,
        0, 0, 0, 2.0
    };
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 2, ibas, sq_m4, H_deg, &low_ev, low_md), 0);
    ASSERT_TRUE(isfinite(low_ev));


    /* TRIC quaternion exponential-map rotation vector and exact analytic Jacobian vs central FD */
    {
        const double x_ref[9] = {
            0.0, 0.0, 0.0,
            1.43, 1.11, 0.0,
            -1.43, 1.11, 0.0
        };
        /* Rotate by 35 deg around (1, 2, -1)/sqrt(6) and translate by (0.5, -0.3, 1.2) */
        const double ang = 0.610865238198;
        const double ux = 1.0 / sqrt(6.0), uy = 2.0 / sqrt(6.0), uz = -1.0 / sqrt(6.0);
        const double c = cos(ang), s = sin(ang), omc = 1.0 - c;
        const double R[3][3] = {
            { c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s },
            { uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s },
            { uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc }
        };
        double x_cur[9];
        for (int a = 0; a < 3; a++) {
            x_cur[3 * a + 0] = 0.5 + R[0][0] * x_ref[3 * a] + R[0][1] * x_ref[3 * a + 1] + R[0][2] * x_ref[3 * a + 2];
            x_cur[3 * a + 1] = -0.3 + R[1][0] * x_ref[3 * a] + R[1][1] * x_ref[3 * a + 1] + R[1][2] * x_ref[3 * a + 2];
            x_cur[3 * a + 2] = 1.2 + R[2][0] * x_ref[3 * a] + R[2][1] * x_ref[3 * a + 1] + R[2][2] * x_ref[3 * a + 2];
        }
        double rv[3] = { 0 }, jac[27] = { 0 };
        const double rf = gdft_geom_tric_rot(3, x_ref, x_cur, rv, jac);
        ASSERT_TRUE(rf > 1.0);
        ASSERT_NEAR(rv[0], rf * ang * ux, 1e-10);
        ASSERT_NEAR(rv[1], rf * ang * uy, 1e-10);
        ASSERT_NEAR(rv[2], rf * ang * uz, 1e-10);
        const double h = 1e-6;
        for (int col = 0; col < 9; col++) {
            double xp[9], xm[9], rvp[3], rvm[3];
            memcpy(xp, x_cur, sizeof(xp));
            memcpy(xm, x_cur, sizeof(xm));
            xp[col] += h;
            xm[col] -= h;
            gdft_geom_tric_rot(3, x_ref, xp, rvp, NULL);
            gdft_geom_tric_rot(3, x_ref, xm, rvm, NULL);
            for (int k = 0; k < 3; k++)
                ASSERT_NEAR(jac[k * 9 + col], (rvp[k] - rvm[k]) / (2.0 * h), 1e-7);
        }
        /* Kabsch alignment recovers x_ref from rotated+translated x_cur to machine precision */
        double x_aln[9] = { 0 };
        gdft_geom_kabsch(3, x_ref, x_cur, x_aln);
        for (int i = 0; i < 9; i++)
            ASSERT_NEAR(x_aln[i], x_ref[i], 1e-11);
    }

    return _gdft_nfail ? 1 : 0;
}
