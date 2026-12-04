#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* Krylov orth & residual */
    const float b0[3] = { 1.0f, 0.0f, 0.0f };
    float cands[6] = { 1.0f, 1.0f, 0.0f, 0.5f, 0.0f, 0.0f };
    float kout[6] = { 0 };
    int64_t kcnt = 0;
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 1, 3, 1e-6f, 1e-6f, cands, b0, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 1);
    ASSERT_NEAR(kout[0], 0.0f, 1e-6);
    ASSERT_NEAR(fabsf(kout[1]), 1.0f, 1e-6);

    const float proj[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f };
    const float coeff[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float prod[2 * 3] = { 1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f };
    const float wt[3] = { 1.0f, 2.0f, 1.0f };
    float res[2 * 3] = { 0 }, norms[2] = { 0 };
    ASSERT_EQ(gdft_krylov_res(&bl, 2, 2, 3, 1, proj, coeff, prod, wt, res, norms), 0);
    ASSERT_NEAR(norms[0], 0.0f, 1e-6);
    ASSERT_NEAR(norms[1], 0.0f, 1e-6);

    /* Internal coordinates: eval_q, q_diff (dihedral wrap), wilson_mat vs FD */
    const float xyz[12] = {
        0.0f, 0.0f, 0.0f,
        1.5f, 0.0f, 0.0f,
        1.5f, 1.5f, 0.0f,
        1.5f, 1.5f, 1.5f
    };
    const int32_t specs[15] = {
        0, 0, 1, 0, 0, /* bond 0-1 */
        1, 0, 1, 2, 0, /* angle 0-1-2 */
        2, 0, 1, 2, 3 /* dihedral 0-1-2-3 */
    };
    float q[3] = { 0 };
    gdft_geom_q(4, xyz, 3, specs, q);
    ASSERT_NEAR(q[0], 1.5f, 1e-6);
    ASSERT_NEAR(q[1], (float)(M_PI / 2.0), 1e-5);
    ASSERT_NEAR(q[2], (float)(M_PI / 2.0), 1e-5);

    const float tgt[3] = { 1.5f, (float)(M_PI / 2.0), (float)(-M_PI + 0.1) };
    const float cur[3] = { 1.5f, (float)(M_PI / 2.0), (float)(M_PI - 0.1) };
    float dq[3] = { 0 };
    gdft_geom_dq(3, specs, tgt, cur, dq);
    ASSERT_NEAR(dq[2], 0.2f, 1e-5);

    float B[3 * 12] = { 0 };
    gdft_geom_bmat(4, xyz, 3, specs, B);
    const float h = 1e-3f;
    for (int dof = 0; dof < 12; dof++) {
        float xp[12], xm[12], qp[3], qm[3];
        memcpy(xp, xyz, sizeof(xp));
        memcpy(xm, xyz, sizeof(xm));
        xp[dof] += h;
        xm[dof] -= h;
        gdft_geom_q(4, xp, 3, specs, qp);
        gdft_geom_q(4, xm, 3, specs, qm);
        for (int ic = 0; ic < 3; ic++)
            ASSERT_NEAR(B[ic * 12 + dof], (qp[ic] - qm[ic]) / (2.0f * h), 2e-3);
    }

    /* Bond detection */
    const float rad[4] = { 0.7f, 0.7f, 0.7f, 0.7f };
    int32_t bl_l[6] = { 0 }, bl_r[6] = { 0 };
    int64_t nb = gdft_geom_bonds(4, xyz, rad, 1.3f, bl_l, bl_r);
    ASSERT_EQ(nb, 3);

    /* Projected BFGS: descent direction and step norm cap */
    float inv_h[9] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f };
    const float P[9] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float pos[3] = { 1.0f, 2.0f, 0.0f };
    const float pgrad[3] = { 0.6f, 0.8f, 0.0f };
    float dir[3] = { 0 };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, pos, pgrad, NULL, NULL, 0, 0.5f, dir), 0);
    ASSERT_NEAR(dir[2], 0.0f, 1e-6);
    float dnorm = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    ASSERT_NEAR(dnorm, 0.5f, 1e-5);
    ASSERT_TRUE(dir[0] * pgrad[0] + dir[1] * pgrad[1] < 0.0f);

    /* NEB reparam & step, IRC step */
    float path[3 * 2] = { 0.0f, 0.0f, 0.2f, 0.0f, 2.0f, 0.0f };
    gdft_geom_reparam(3, 2, path);
    ASSERT_NEAR(path[2], 1.0f, 1e-5);
    ASSERT_NEAR(path[3], 0.0f, 1e-5);

    const float neb_f[2] = { 10.0f, 0.0f };
    gdft_geom_nebs(3, 2, path, neb_f, 0.5f, 0.25f);
    ASSERT_NEAR(path[2], 1.25f, 1e-5);

    const float irc_g[2] = { 1.0f, 0.0f };
    const float irc_h[4] = { 2.0f, 0.0f, 0.0f, 3.0f };
    const float irc_d[2] = { 0.0f, 0.0f };
    float irc_s[2] = { 0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, irc_g, irc_h, irc_d, 0.1f, irc_s), 0);
    float snorm = sqrtf(irc_s[0] * irc_s[0] + irc_s[1] * irc_s[1]);
    ASSERT_TRUE(snorm <= 0.1f + 1e-5f);

    /* gdft_proj_occ, gdft_expand_occ, gdft_proj_d */
    const float g_facs[2 * 9] = {
        1, 0, 0, 0, 2, 0, 0, 0, 3,
        0, 1, 0, 1, 0, 0, 0, 0, 1
    };
    const float g_occ[3 * 2] = { 1, 0, 0, 1, 0, 0 };
    const float g_virt[3 * 1] = { 0, 0, 1 };
    float g_out[2 * 4] = { 0 }, g_wts[2 * 9] = { 0 };
    ASSERT_EQ(gdft_proj_occ(&bl, 2, 3, 2, g_facs, g_occ, 1, g_out), 0);
    ASSERT_NEAR(g_out[0], 1.0f, 1e-6);
    ASSERT_NEAR(g_out[3], 2.0f, 1e-6);
    ASSERT_EQ(gdft_expand_occ(&bl, 2, 3, 2, g_out, g_occ, 0.5f, 1, g_wts), 0);
    ASSERT_NEAR(g_wts[0], 0.5f, 1e-6);

    float o_oo[4] = { 0 }, o_ov[2] = { 0 }, f_oo[4] = { 0 }, f_ov[2] = { 0 };
    ASSERT_EQ(gdft_proj_d(&bl, 1, 3, 2, 1, 1, g_occ, g_virt, g_facs, g_facs + 9, o_oo, o_ov, f_oo, f_ov), 0);
    ASSERT_NEAR(o_oo[0], 1.0f, 1e-6);
    ASSERT_NEAR(f_ov[0], 0.0f, 1e-6);

    /* krylov_orth edge cases & krylov_res with wt=NULL */
    ASSERT_EQ(gdft_krylov_orth(&bl, 0, 1, 3, 1e-6f, 1e-6f, cands, b0, kout, &kcnt), 0);
    float c_k0[6] = { 1, 0, 0, 0, 1, 0 };
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 0, 3, 1e-6f, 1e-6f, c_k0, NULL, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 2);
    float c_dep[3] = { 2.0f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_krylov_orth(&bl, 1, 1, 3, 1e-6f, 1e-6f, c_dep, b0, kout, &kcnt), 0);
    ASSERT_EQ(kcnt, 0);
    ASSERT_EQ(gdft_krylov_res(&bl, 2, 2, 3, 1, proj, coeff, prod, NULL, res, norms), 0);
    ASSERT_NEAR(norms[0], 0.0f, 1e-6);

    /* gdft_geom_pinv (tall, wide, rank-deficient, empty) */
    float pinv_out[6] = { 0 };
    ASSERT_EQ(gdft_geom_pinv(0, 3, NULL, 1e-6f, pinv_out), 0);
    const float A_tall[3 * 2] = { 1, 0, 0, 2, 0, 0 };
    ASSERT_EQ(gdft_geom_pinv(3, 2, A_tall, 1e-6f, pinv_out), 0);
    ASSERT_NEAR(pinv_out[0], 1.0f, 1e-5);
    ASSERT_NEAR(pinv_out[4], 0.5f, 1e-5);
    const float A_wide[2 * 3] = { 1, 0, 0, 0, 2, 0 };
    ASSERT_EQ(gdft_geom_pinv(2, 3, A_wide, 1e-6f, pinv_out), 0);
    ASSERT_NEAR(pinv_out[0], 1.0f, 1e-5);
    ASSERT_NEAR(pinv_out[3], 0.5f, 1e-5);
    const float A_rank[4] = { 1, 2, 2, 4 };
    float pinv_rk[4] = { 0 };
    ASSERT_EQ(gdft_geom_pinv(2, 2, A_rank, 1e-4f, pinv_rk), 0);

    /* gdft_geom_bxf & gdft_geom_cproj */
    float bx_xyz[12];
    memcpy(bx_xyz, xyz, sizeof(bx_xyz));
    const float d_int[3] = { 0.1f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_geom_bxf(&bl, 4, bx_xyz, 3, specs, d_int, 15, 1e-5f, 1e-6f), 0);
    float q_after[3] = { 0 };
    gdft_geom_q(4, bx_xyz, 3, specs, q_after);
    ASSERT_NEAR(q_after[0], 1.6f, 1e-4);

    float c_proj[12 * 12] = { 0 }, c_res[3] = { 0 };
    ASSERT_EQ(gdft_geom_cproj(&bl, 4, xyz, 0, specs, q, 1e-6f, c_proj, c_res), 0);
    ASSERT_EQ(gdft_geom_cproj(&bl, 4, xyz, 3, specs, q, 1e-6f, c_proj, c_res), 0);
    ASSERT_NEAR(c_res[0], 0.0f, 1e-6);

    /* gdft_geom_pbfgs with has_prev=1 (pos curvature, neg curvature, bad inv_hess) */
    const float prev_p[3] = { 0.5f, 1.5f, 0.0f };
    const float prev_g[3] = { 0.1f, 0.2f, 0.0f };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, pos, pgrad, prev_p, prev_g, 1, 0.5f, dir), 0);
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, inv_h, P, prev_p, pgrad, pos, prev_g, 1, 0.5f, dir), 0);
    float bad_h[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
    ASSERT_EQ(gdft_geom_pbfgs(&bl, 3, bad_h, P, pos, pgrad, NULL, NULL, 0, 0.5f, dir), 0);
    ASSERT_TRUE(dir[0] * pgrad[0] + dir[1] * pgrad[1] < 0.0f);

    /* gdft_geom_prfo & gdft_geom_bofill */
    float prfo_s[3] = { 0 };
    ASSERT_EQ(gdft_geom_prfo(&bl, 0, pgrad, inv_h, 0.5f, prfo_s), 0);
    const float sad_h[9] = { -2.0f, 0, 0, 0, 3.0f, 0, 0, 0, 5.0f };
    const float sad_g[3] = { 0.2f, 0.6f, 1.0f };
    ASSERT_EQ(gdft_geom_prfo(&bl, 3, sad_g, sad_h, 0.05f, prfo_s), 0);
    ASSERT_NEAR(sqrtf(prfo_s[0] * prfo_s[0] + prfo_s[1] * prfo_s[1] + prfo_s[2] * prfo_s[2]), 0.05f, 1e-5);
    const float zero_g2[3] = { 0.2f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_geom_prfo(&bl, 3, zero_g2, sad_h, 1.0f, prfo_s), 0);

    float bof_out[9] = { 0 };
    const float zero_v[3] = { 0, 0, 0 };
    gdft_geom_bofill(3, sad_h, zero_v, sad_g, bof_out);
    const float bof_s[3] = { 0.1f, 0.2f, -0.1f };
    const float bof_dg[3] = { -0.1f, 0.5f, -0.4f };
    gdft_geom_bofill(3, sad_h, bof_s, bof_dg, bof_out);
    ASSERT_NEAR(bof_out[1], bof_out[3], 1e-6);

    /* gdft_geom_irc bisection & n<=0 */
    ASSERT_EQ(gdft_geom_irc(&bl, 0, irc_g, irc_h, irc_d, 0.1f, irc_s), 0);
    const float big_g[2] = { 10.0f, 5.0f };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, irc_h, irc_d, 0.05f, irc_s), 0);
    ASSERT_NEAR(sqrtf(irc_s[0] * irc_s[0] + irc_s[1] * irc_s[1]), 0.05f, 1e-4);

    /* gdft_geom_ibasis, proj_hess, min_mode */
    const float rig[2 * 4] = { 1, 0, 0, 0, 0, 1, 0, 0 };
    float ibas[4 * 2] = { 0 };
    ASSERT_EQ(gdft_geom_ibasis(&bl, 4, 4, rig, ibas), 0);
    ASSERT_EQ(gdft_geom_ibasis(&bl, 4, 2, rig, ibas), 0);
    const float H4[16] = {
        1, 0, 0, 0,
        0, 2, 0, 0,
        0, 0, 3, 1,
        0, 0, 1, 3
    };
    float Hint[4] = { 0 };
    ASSERT_EQ(gdft_geom_phess(&bl, 4, 0, ibas, H4, Hint), 0);
    ASSERT_EQ(gdft_geom_phess(&bl, 4, 2, ibas, H4, Hint), 0);
    ASSERT_NEAR(Hint[0] + Hint[3], 6.0f, 1e-5);

    const float sq_m4[4] = { 1, 1, 1, 1 };
    float low_ev = 0.0f, low_md[4] = { 0 };
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 0, ibas, sq_m4, H4, &low_ev, low_md), 0);
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 2, ibas, sq_m4, H4, &low_ev, low_md), 0);
    ASSERT_NEAR(low_ev, 2.0f, 1e-4);

    /* gdft_geom_nebf, reparam (n<3 & zero len), gsm_perp */
    const float neb_xyz[5 * 2] = { 0, 0, 1, 0, 2, 0, 3, 0, 4, 0 };
    const float neb_e[5] = { 0.0f, 0.5f, 1.0f, 0.4f, 0.1f };
    const float neb_g[5 * 2] = { 0, 0, 0.1f, 0.2f, 0.3f, 0.4f, -0.2f, 0.1f, 0, 0 };
    float neb_out[3 * 2] = { 0 }, max_f = 0.0f;
    gdft_geom_nebf(5, 2, neb_xyz, neb_e, neb_g, 1.0f, 2, neb_out, &max_f);
    ASSERT_TRUE(max_f > 0.0f);
    const float neb_e2[5] = { 1.0f, 0.5f, 1.0f, 0.4f, 0.1f };
    gdft_geom_nebf(5, 2, neb_xyz, neb_e2, neb_g, 1.0f, 2, neb_out, &max_f);
    const float neb_e3[5] = { 0.0f, 1.0f, 0.5f, 0.4f, 0.1f };
    gdft_geom_nebf(5, 2, neb_xyz, neb_e3, neb_g, 1.0f, 1, neb_out, &max_f);
    const float neb_zero[5 * 2] = { 0 };
    gdft_geom_nebf(5, 2, neb_zero, neb_e, neb_g, 1.0f, 2, neb_out, &max_f);
    float zero_path[3 * 2] = { 0 };
    gdft_geom_reparam(2, 2, zero_path);
    gdft_geom_reparam(3, 2, zero_path);

    const float gsm_node[3] = { 1.0f, 2.0f, 3.0f };
    const float gsm_dir[3] = { 1.0f, 0.0f, 0.0f };
    const float gsm_grad[3] = { 5.0f, 3.0f, 4.0f };
    float gsm_out[3] = { 0 };
    gdft_geom_perp(3, gsm_node, gsm_dir, gsm_grad, 1.0f, 0.5f, gsm_out);
    ASSERT_NEAR(gsm_out[0], 1.0f, 1e-6);
    const float gsm_zero[3] = { 0, 0, 0 };
    gdft_geom_perp(3, gsm_node, gsm_zero, gsm_grad, 0.1f, 10.0f, gsm_out);

    /* gdft_geom_hinv: a rigid translation is free in the model, so only the shift stiffens it */
    const float h2o[9] = { 0.0f, 0.0f, 0.22f, 0.0f, 1.43f, -0.89f, 0.0f, -1.43f, -0.89f };
    const float h2o_rad[3] = { 1.25f, 0.59f, 0.59f };
    float hinv[81] = { 0 };
    ASSERT_EQ(gdft_geom_hinv(3, h2o, h2o_rad, 1.3f, 0.45f, 0.15f, 0.03f, 1e-6f, hinv), 0);
    float quad = 0.0f;
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            ASSERT_NEAR(hinv[i * 9 + j], hinv[j * 9 + i], 1e-3);
            if (i % 3 == 0 && j % 3 == 0)
                quad += hinv[i * 9 + j] / 3.0f;
        }
        ASSERT_TRUE(hinv[i * 9 + i] > 0.0f);
    }
    ASSERT_NEAR(quad, 1.0f / 0.03f, 0.05);

    /* Adversarial stress tests: Bofill noisy/zero secant, IRC bounds, min-mode near-degeneracy */
    const float bof_zero_s[3] = { 0.0f, 0.0f, 0.0f };
    gdft_geom_bofill(3, sad_h, bof_zero_s, bof_dg, bof_out);
    for (int i = 0; i < 9; i++)
        ASSERT_NEAR(bof_out[i], sad_h[i], 1e-6);
    const float bof_big_s[3] = { 0.5f, -0.3f, 0.2f };
    const float bof_big_dg[3] = { -12.0f, 8.5f, -5.0f };
    gdft_geom_bofill(3, sad_h, bof_big_s, bof_big_dg, bof_out);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            ASSERT_NEAR(bof_out[i * 3 + j], bof_out[j * 3 + i], 1e-5);

    const float neg_h[4] = { -2.0f, 0.1f, 0.1f, 3.0f };
    const float neg_d[2] = { 0.0f, 0.0f };
    float irc_neg[2] = { 0 };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, neg_h, neg_d, 0.02f, irc_neg), 0);
    ASSERT_NEAR(sqrtf(irc_neg[0] * irc_neg[0] + irc_neg[1] * irc_neg[1]), 0.02f, 1e-4);
    const float unit_h[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, unit_h, neg_d, 0.05f, irc_neg), 0);
    ASSERT_NEAR(sqrtf(irc_neg[0] * irc_neg[0] + irc_neg[1] * irc_neg[1]), 0.05f, 1e-4);
    ASSERT_EQ(gdft_geom_irc(&bl, 2, big_g, unit_h, neg_d, 0.0f, irc_neg), 0);
    ASSERT_NEAR(irc_neg[0], 0.0f, 1e-6);

    const float H_deg[16] = {
        -0.5f, 0, 0, 0,
        0, -0.5f + 1e-4f, 0, 0,
        0, 0, 1.0f, 0,
        0, 0, 0, 2.0f
    };
    ASSERT_EQ(gdft_geom_minm(&bl, 4, 2, ibas, sq_m4, H_deg, &low_ev, low_md), 0);
    ASSERT_TRUE(isfinite(low_ev));

    return _gdft_nfail ? 1 : 0;
}
