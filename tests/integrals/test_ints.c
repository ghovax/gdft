#include "gdft/gdft_fit.h"
#include "gdft/gdft_pcm.h"
#include "gdft/gdft_scf.h"
#include "gdft/gdft_gbs.h"
#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

int main(void) {
    gdft_blas bl = test_blas();
    /* Unpack symmetric packed -> full */
    const double packed[3] = { 1.0, 2.0, 3.0 };
    double unp[4] = { 0 };
    gdft_unpack_d(packed, 1, 2, unp, 1);
    ASSERT_NEAR(unp[0], 1.0, 1e-12);
    ASSERT_NEAR(unp[1], 2.0, 1e-12);
    ASSERT_NEAR(unp[2], 2.0, 1e-12);
    ASSERT_NEAR(unp[3], 3.0, 1e-12);

    /* Metric inverse factor on SPD 2x2 */
    const double metric[4] = { 2.0, 0.5, 0.5, 2.0 };
    double fac[4] = { 0 };
    int64_t kept = gdft_metric_ifac(&bl, metric, 2, 1e-10, fac, 1);
    ASSERT_EQ(kept, 2);

    /* Becke weights for 2 symmetric atoms */
    const double pts[6] = { 0.0, 0.0, 0.0, 2.0, 0.0, 0.0 };
    const int64_t own[2] = { 0, 1 };
    const double atoms[6] = { 0.0, 0.0, 0.0, 2.0, 0.0, 0.0 };
    const double inv_d[4] = { 0.0, 0.5, 0.5, 0.0 };
    const double adj[4] = { 0 };
    double w_out[2] = { 0 };
    gdft_becke(pts, own, 2, atoms, 2, inv_d, adj, 3, w_out, 1);
    ASSERT_NEAR(w_out[0], 1.0, 1e-5);
    ASSERT_NEAR(w_out[1], 1.0, 1e-5);

    /* X2C Hamiltonian in non-relativistic limit (large c -> H = T + V) */
    const double S2[4] = { 1.0, 0.0, 0.0, 1.0 };
    const double T2[4] = { 0.5, 0.1, 0.1, 1.5 };
    const double V2[4] = { -1.2, -0.2, -0.2, -0.6 };
    const double W2[4] = { 0.0, 0.0, 0.0, 0.0 };
    double x2c_h[4] = { 0 };
    gdft_x2c_ham(&bl, S2, T2, V2, W2, 2, 1e5, 1e-10, x2c_h, 1);
    for (int i = 0; i < 4; i++)
        ASSERT_NEAR(x2c_h[i], T2[i] + V2[i], 1e-6);

    /* ECP harmonics, points, radial, sym */
    const double dirs[6 * 3] = {
        1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1
    };
    const double ang_wt[6] = {
        4.0 * M_PI / 6.0, 4.0 * M_PI / 6.0, 4.0 * M_PI / 6.0,
        4.0 * M_PI / 6.0, 4.0 * M_PI / 6.0, 4.0 * M_PI / 6.0
    };
    double y0[6] = { 0 }, y1[6 * 3] = { 0 };
    gdft_ecp_harm(0, dirs, 6, ang_wt, y0, 1);
    double sum_y0 = 0.0;
    for (int i = 0; i < 6; i++)
        sum_y0 += y0[i];
    ASSERT_NEAR(sum_y0, sqrt(4.0 * M_PI), 1e-5);

    gdft_ecp_harm(1, dirs, 6, NULL, y1, 1);
    for (int m1 = 0; m1 < 3; m1++) {
        for (int m2 = 0; m2 < 3; m2++) {
            double dot = 0.0;
            for (int p = 0; p < 6; p++)
                dot += ang_wt[p] * y1[p * 3 + m1] * y1[p * 3 + m2];
            ASSERT_NEAR(dot, m1 == m2 ? 1.0 : 0.0, 1e-5);
        }
    }
    const double ctr[3] = { 1.0, 2.0, 3.0 }, rads[1] = { 0.5 };
    double ecp_pts[6 * 3] = { 0 };
    gdft_ecp_pts(ctr, rads, dirs, 1, 6, ecp_pts, 1);
    ASSERT_NEAR(ecp_pts[0], 1.5, 1e-5);
    ASSERT_NEAR(ecp_pts[6], 2.0, 1e-5);
    ASSERT_NEAR(ecp_pts[12], 3.0, 1e-5);

    const int64_t ang[2] = { 2, 0 }, pows[2] = { 2, 3 }, chs[1] = { 0 };
    const double expn[2] = { 1.0, 0.5 }, coeffs[2] = { 2.0, 3.0 }, rpts[2] = { 1.0, 2.0 };
    double loc[2] = { 0 }, proj[2] = { 0 };
    gdft_ecp_radial(ang, pows, expn, coeffs, 2, rpts, 2, 2, chs, 1, loc, proj, 1);
    ASSERT_NEAR(loc[0], 2.0 * exp(-1.0), 1e-5);
    ASSERT_NEAR(proj[0], 3.0 * 1.0 * exp(-0.5), 1e-5);

    double mat_sym[4] = { 1.0, 3.0, 1.0, 4.0 };
    gdft_ecp_sym(mat_sym, 2, 1);
    ASSERT_NEAR(mat_sym[1], mat_sym[2], 1e-5);
    ASSERT_NEAR(mat_sym[1], 2.0, 1e-5);

    /* FMM min_exp & pair_ctrs */
    const double sh_expn[3] = { 3.0, 1.2, 5.0 };
    const int64_t p0[2] = { 0, 2 }, np[2] = { 2, 1 };
    double min_e[2] = { 0 };
    gdft_min_exp(sh_expn, p0, np, 2, min_e, 1);
    ASSERT_NEAR(min_e[0], 1.2, 1e-12);
    ASSERT_NEAR(min_e[1], 5.0, 1e-12);

    const double c2[6] = { 0.0, 0.0, 0.0, 3.0, 0.0, 0.0 };
    const int64_t f0[1] = { 0 }, s0[1] = { 1 };
    double pctr[3] = { 0 };
    gdft_pair_ctrs(c2, f0, s0, 1, min_e, pctr, 1);
    /* (1.2 * 0 + 5.0 * 3.0) / (1.2 + 5.0) = 15.0 / 6.2 */
    ASSERT_NEAR(pctr[0], 15.0 / 6.2, 1e-10);

    /* Contract: mv_d, mv_f, trans_mv_d, conv_coul, conv_k, ex_tensor */
    const double A[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const double Af[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const double x3[3] = { 1.0, -1.0, 2.0 }, x2[2] = { 1.0, -1.0 };
    double y2[2] = { 0 }, yf[2] = { 0 }, y3[3] = { 0 };
    gdft_mv_d(A, x3, 2, 3, y2, 1);
    gdft_mv_f(Af, x3, 2, 3, yf, 1);
    gdft_trans_mv_d(A, x2, 2, 3, 2, y3, 1);
    ASSERT_NEAR(y2[0], 5.0, 1e-12);
    ASSERT_NEAR(y2[1], 11.0, 1e-12);
    ASSERT_NEAR(yf[0], 5.0, 1e-6);
    ASSERT_NEAR(y3[0], -3.0, 1e-12);
    ASSERT_NEAR(y3[1], -3.0, 1e-12);
    ASSERT_NEAR(y3[2], -3.0, 1e-12);

    /* ERI (2x2x2x2) = I_4 in (pq, rs) */
    double eri[16] = { 0 };
    for (int i = 0; i < 4; i++)
        eri[i * 4 + i] = 1.0;
    const double dens2[4] = { 1.0, 2.0, 2.0, 3.0 };
    double j_out[4] = { 0 }, k_out[4] = { 0 };
    gdft_conv_coul(&bl, eri, dens2, 1, 2, j_out, 1);
    gdft_conv_k(eri, dens2, 1, 2, k_out, 1);
    for (int i = 0; i < 4; i++)
        ASSERT_NEAR(j_out[i], dens2[i], 1e-12);
    ASSERT_NEAR(k_out[0], 4.0, 1e-12);
    ASSERT_NEAR(k_out[1], 0.0, 1e-12);
    ASSERT_NEAR(k_out[2], 0.0, 1e-12);
    ASSERT_NEAR(k_out[3], 4.0, 1e-12);

    /* df_metric_resp & df_metric_hess */
    const double mderiv[3 * 4] = {
        0.0, 1.0, -1.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0
    };
    const double v2[2] = { 1.0, 2.0 };
    const int64_t aux_atm[2] = { 0, 1 };
    double mresp[3 * 2 * 2] = { 0 };
    ASSERT_EQ(gdft_df_mresp(&bl, 2, 1, 2, 1, mderiv, v2, aux_atm, mresp), 0);
    ASSERT_NEAR(mresp[0], -2.0, 1e-6);
    ASSERT_NEAR(mresp[3 * 2 + 1], 1.0, 1e-6);

    const double same[9 * 4] = { 0 };
    const double mixed[9 * 4] = { 0 };
    const double wts2[4] = { 1.0, 0.5, 0.5, 1.0 };
    double mhess[4 * 9] = { 0 };
    ASSERT_EQ(gdft_df_mhess(2, 2, 1, aux_atm, same, mixed, wts2, mhess), 0);

    /* ECP: harm(l>=2), act_shells, scatter, ctr_mat/grad/hess, atom_grad, hess_assets */
    double y2_ecp[6 * 5] = { 0 }, y3_ecp[6 * 7] = { 0 };
    gdft_ecp_harm(2, dirs, 6, ang_wt, y2_ecp, 1);
    gdft_ecp_harm(3, dirs, 6, NULL, y3_ecp, 1);
    for (int m1 = 0; m1 < 5; m1++) {
        double norm2 = 0.0;
        for (int p = 0; p < 6; p++)
            norm2 += y2_ecp[p * 5 + m1] * y2_ecp[p * 5 + m1] / ang_wt[p];
        ASSERT_TRUE(isfinite(norm2) && norm2 >= 0.0);
    }

    /* gdft_ecp_radial with unmapped channel to exercise continue branch */
    const int64_t ang_u[3] = { 2, 0, 1 }, pows_u[3] = { 2, 2, 2 }, chs_u[1] = { 0 };
    const double expn_u[3] = { 1.0, 0.5, 0.25 }, coeffs_u[3] = { 2.0, 3.0, 4.0 };
    double loc_u[2] = { 0 }, proj_u[2] = { 0 };
    gdft_ecp_radial(ang_u, pows_u, expn_u, coeffs_u, 3, rpts, 2, 2, chs_u, 1, loc_u, proj_u, 1);
    ASSERT_NEAR(loc_u[0], 2.0 * exp(-1.0), 1e-5);
    ASSERT_NEAR(proj_u[0], 3.0 * exp(-0.5), 1e-5);

    /* gdft_ecp_act: shell 0 active local, shell 1 active proj only, shell 2 inactive */
    const double rad3[3] = { 0.5, 1.0, 2.0 }, rwt3[3] = { 0.4, 0.5, 0.6 };
    const double loc3[3] = { 1.0, 0.0, 1e-12 }, proj3[3] = { 0.0, 0.8, 1e-12 };
    double sh_r[3] = { 0 }, sh_w[3] = { 0 }, lstr[3] = { 0 }, str3[3] = { 0 };
    int8_t act3[3] = { 0 };
    int64_t nact_ecp = gdft_ecp_act(rad3, rwt3, 3, loc3, proj3, 1, 1e-8, sh_r, sh_w, lstr, act3, str3, 1);
    ASSERT_EQ(nact_ecp, 2);
    ASSERT_EQ(act3[0], 1);
    ASSERT_EQ(act3[1], 0);

    /* gdft_ecp_scatter */
    const double sc_in[2 * 2 * 3] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const int64_t sc_idx[2] = { 1, 3 };
    double sc_out[2 * 4 * 3] = { 0 };
    gdft_ecp_scatter(sc_in, sc_idx, 2, 2, 4, 3, sc_out, 1);
    ASSERT_NEAR(sc_out[1 * 3 + 2], 3.0, 1e-5);
    ASSERT_NEAR(sc_out[(1 * 4 + 3) * 3 + 0], 10.0, 1e-5);

    /* gdft_ecp_cmat, ctr_grad, atom_grad, ctr_hess, hess_assets on nsh=2, nang=6, nch=1 (l=0), n=2, natom=2 */
    const int64_t harm_off[2] = { 0, 1 };
    const double ylm_ecp[6] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    /* vals: 10 derivs * n(2) * points(12) */
    double ecp_vals[10 * 2 * 12];
    for (int d = 0; d < 10; d++)
        for (int i = 0; i < 2; i++)
            for (int p = 0; p < 12; p++)
                ecp_vals[(d * 2 + i) * 12 + p] = 0.1 * (1 + d) + 0.05 * (1 + i) * (p % 6 + 1);
    const double dens_ecp[4] = { 1.0, 0.3, 0.3, 0.8 };
    double ecp_mat[4] = { 0 };
    gdft_ecp_cmat(&bl, ecp_vals, ang_wt, lstr, act3, sh_w, str3, ylm_ecp, harm_off, 1, 2, 6, 1, 2, ecp_mat, 1);
    ASSERT_NEAR(ecp_mat[1], ecp_mat[2], 1e-5);
    ASSERT_TRUE(ecp_mat[0] > 0.0);

    double ecp_rows[2 * 3] = { 0 }, ecp_grad[2 * 3] = { 0 };
    const int64_t ao_atm2[2] = { 0, 1 };
    gdft_ecp_cgrad(&bl, ecp_vals, ang_wt, lstr, act3, sh_w, str3, ylm_ecp, harm_off, 1, dens_ecp, 2, 6, 1, 2, ecp_rows, 1);
    gdft_ecp_agrad(ecp_rows, ao_atm2, 2, 2, 0, ecp_grad, 1);
    /* Translational invariance: sum_A grad[A] == 0 */
    for (int ax = 0; ax < 3; ax++)
        ASSERT_NEAR(ecp_grad[ax] + ecp_grad[3 + ax], 0.0, 1e-5);

    double bra_i0[3 * 4] = { 0 }, bra_ket[9 * 4] = { 0 }, bra_bra[2 * 9] = { 0 };
    gdft_ecp_chess(&bl, ecp_vals, ang_wt, lstr, act3, sh_w, str3, ylm_ecp, harm_off, 1, dens_ecp, 2, 6, 1, 2, bra_i0, bra_ket, bra_bra, 1);
    double ecp_hess[2 * 2 * 9] = { 0 }, ecp_derivs[2 * 3 * 4] = { 0 };
    gdft_ecp_hprep(&bl, bra_i0, bra_ket, bra_bra, dens_ecp, ao_atm2, 2, 2, 0, ecp_hess, ecp_derivs, 1);
    for (int k = 0; k < 9; k++) {
        double row_sum = ecp_hess[k] + ecp_hess[9 + k];
        ASSERT_NEAR(row_sum, 0.0, 1e-5);
    }

    /* CONTRACT: trans_mv_f, unpack_f/ff, trans_ld, conv_trans_k, df_coul, df_facs, trans_mul, metric_inv_fac, mo_ex_fused, df_trans_k */
    double y3f[3] = { 0 };
    gdft_trans_mv_f(Af, x2, 2, 3, 2, y3f, 1);
    for (int i = 0; i < 3; i++)
        ASSERT_NEAR(y3f[i], y3[i], 1e-5);

    const double pk_d[2 * 6] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const double pk_f[2 * 6] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    double up_d[2 * 9] = { 0 };
    double up_df[2 * 9] = { 0 }, up_ff[2 * 9] = { 0 };
    gdft_unpack_d(pk_d, 2, 3, up_d, 1);
    gdft_unpack_f(pk_d, 2, 3, up_df, 1);
    gdft_unpack_ff(pk_f, 2, 3, up_ff, 1);
    ASSERT_NEAR(up_d[0 * 3 + 2], 4.0, 1e-12);
    ASSERT_NEAR(up_df[9 + 1 * 3 + 2], 11.0, 1e-6);
    ASSERT_NEAR(up_ff[9 + 1 * 3 + 2], 11.0, 1e-6);

    const double tld_d_in[2 * 3 * 2] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const double tld_f_in[2 * 3 * 2] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    double tld_d_out[3 * 2 * 2] = { 0 };
    double tld_f_out[3 * 2 * 2] = { 0 };
    gdft_trans_ld_d(tld_d_in, 2, 3, 2, tld_d_out, 1);
    gdft_trans_ld_f(tld_f_in, 2, 3, 2, tld_f_out, 1);
    ASSERT_NEAR(tld_d_out[(1 * 2 + 1) * 2 + 0], 9.0, 1e-12);
    ASSERT_NEAR(tld_f_out[(1 * 2 + 1) * 2 + 0], 9.0, 1e-6);

    const double lk2[4] = { 1, 0, 0, 1 }, rk2[8] = { 1, 2, 2, 3, 0.5, 1.0, 1.0, 1.5 };
    double tk_out[8] = { 0 };
    gdft_conv_tk(&bl, eri, lk2, rk2, 2, 2, 2, tk_out, 1);
    ASSERT_NEAR(tk_out[0], 4.0, 1e-12);

    /* gdft_metric_ifac: 5x5 SPD + 1 near-zero mode */
    double metric5[25] = { 0 };
    for (int i = 0; i < 4; i++)
        metric5[i * 5 + i] = 2.0 + 0.5 * i;
    metric5[0 * 5 + 1] = metric5[1 * 5 + 0] = 0.2;
    metric5[3 * 5 + 3] = 1.0;
    metric5[4 * 5 + 4] = 1.0;
    metric5[3 * 5 + 4] = metric5[4 * 5 + 3] = 1.0;
    double rm12_5[5 * 5] = { 0 };
    int64_t nfit = gdft_metric_ifac(&bl, metric5, 5, 1e-8, rm12_5, 1);
    ASSERT_EQ(nfit, 4);

    /* gdft_df_facs & gdft_trans_mul & gdft_df_coul (pack=0 and pack=1, cnt=1 and cnt=2) */
    const int64_t naux5 = 5, n_orb = 3, pairs3 = 6;
    double df_pk[5 * 6];
    for (int p = 0; p < naux5; p++)
        for (int q = 0; q < pairs3; q++)
            df_pk[p * pairs3 + q] = 0.1 * (p + 1) + 0.05 * (q + 1);
    double df_full[5 * 9];
    gdft_unpack_ff(df_pk, naux5, n_orb, df_full, 1);
    double facs_out[4 * 9] = { 0 };
    gdft_df_facs(&bl, df_pk, rm12_5, naux5, nfit, n_orb, facs_out, 1);
    double x_tm[5 * 2] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, tm_out[4 * 2] = { 0 };
    gdft_trans_mul(&bl, rm12_5, x_tm, naux5, nfit, 2, tm_out, 1);
    ASSERT_TRUE(isfinite(tm_out[0]));

    const double dens3[2 * 9] = {
        1, 0.2, 0.1, 0.2, 1, 0.3, 0.1, 0.3, 1,
        0.5, 0.1, 0, 0.1, 0.5, 0.2, 0, 0.2, 0.5
    };
    double c_pk1[5] = { 0 }, j_pk1[9] = { 0 }, c_pk2[10] = { 0 }, j_pk2[18] = { 0 };
    double c_fl1[5] = { 0 }, j_fl1[9] = { 0 }, c_fl2[10] = { 0 }, j_fl2[18] = { 0 };
    const gdft_metfac eig = { .naux = naux5, .nfit = nfit, .rm12 = rm12_5 };
    gdft_df_coul(&bl, df_pk, &eig, n_orb, 1, dens3, 1, c_pk1, j_pk1, 1);
    gdft_df_coul(&bl, df_pk, &eig, n_orb, 1, dens3, 2, c_pk2, j_pk2, 1);
    gdft_df_coul(&bl, facs_out, &eig, n_orb, 0, dens3, 1, c_fl1, j_fl1, 1);
    gdft_df_coul(&bl, facs_out, &eig, n_orb, 0, dens3, 2, c_fl2, j_fl2, 1);
    for (int i = 0; i < 9; i++) {
        ASSERT_NEAR(j_pk1[i], j_fl1[i], 1e-4);
        ASSERT_NEAR(j_pk1[i], j_pk2[i], 1e-4);
        ASSERT_NEAR(j_fl1[i], j_fl2[i], 1e-4);
    }

    /* Cholesky factor of a definite metric: V c = (P|D), and packed and orthogonalized storage give one J */
    double spd[25] = { 0 };
    for (int i = 0; i < 5; i++)
        spd[i * 5 + i] = 2.0 + 0.5 * i;
    for (int i = 0; i < 4; i++)
        spd[i * 5 + i + 1] = spd[(i + 1) * 5 + i] = 0.4;
    gdft_metfac chol;
    ASSERT_EQ(gdft_metfac_init(&bl, spd, naux5, 1e-10, &chol, 1), 5);
    ASSERT_TRUE(chol.low != NULL);
    double raw_ch[5 * 6], facs_ch[5 * 9];
    memcpy(raw_ch, df_pk, sizeof(raw_ch));
    ASSERT_EQ(gdft_metfac_facs(&bl, &chol, raw_ch, n_orb, facs_ch, 1), 0);
    double c_a[10] = { 0 }, j_a[18] = { 0 }, c_b[10] = { 0 }, j_b[18] = { 0 };
    gdft_df_coul(&bl, df_pk, &chol, n_orb, 1, dens3, 2, c_a, j_a, 1);
    gdft_df_coul(&bl, facs_ch, &chol, n_orb, 0, dens3, 2, c_b, j_b, 1);
    for (int i = 0; i < 18; i++)
        ASSERT_NEAR(j_a[i], j_b[i], 1e-5);
    for (int i = 0; i < 10; i++)
        ASSERT_NEAR(c_a[i], c_b[i], 1e-5);
    for (int p = 0; p < 5; p++) {
        double lhs = 0.0, rhs = 0.0;
        for (int q = 0; q < 5; q++)
            lhs += spd[p * 5 + q] * c_a[q];
        for (int i = 0, e = 0; i < 3; i++)
            for (int j = 0; j <= i; j++, e++)
                rhs += df_pk[p * 6 + e] * dens3[i * 3 + j] * (i == j ? 1.0 : 2.0);
        ASSERT_NEAR(lhs, rhs, 1e-6);
    }
    gdft_metfac_free(&chol);

    /* gdft_df_tk against the explicit sum over fitting modes */
    const double l32[6] = { 1, 0, 0, 1, 0.5, 0.5 };
    const double r32[12] = { 1, 0, 0, 1, 0.5, 0.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7 };
    double dftk[18] = { 0 };
    ASSERT_EQ(gdft_df_tk(&bl, facs_out, nfit, n_orb, l32, 2, r32, 2, 3, dftk, 2), 0);
    for (int c = 0; c < 2; c++)
        for (int u = 0; u < 3; u++)
            for (int v = 0; v < 3; v++) {
                double ref = 0.0;
                for (int p = 0; p < nfit; p++)
                    for (int i = 0; i < 2; i++) {
                        double x = 0.0, y = 0.0;
                        for (int w = 0; w < 3; w++) {
                            x += (double)facs_out[p * 9 + u * 3 + w] * l32[w * 2 + i];
                            y += (double)facs_out[p * 9 + v * 3 + w] * r32[c * 6 + w * 2 + i];
                        }
                        ref += x * y;
                    }
                ASSERT_NEAR(dftk[c * 9 + u * 3 + v], ref, 1e-4 * (1.0 + fabs(ref)));
            }

    /* gdft_mo_exf: naux=4, o=2, v=3, n=5, count=2, chunk=2 */
    double oo_f[4 * 4], ov_f[4 * 6], vv_f[4 * 9], full_f[4 * 25], virt_f[5 * 3], tr_f[2 * 6];
    for (int i = 0; i < 4 * 4; i++)
        oo_f[i] = 0.1 * ((i % 5) + 1);
    for (int i = 0; i < 4 * 6; i++)
        ov_f[i] = 0.08 * ((i % 7) + 1);
    for (int i = 0; i < 4 * 9; i++)
        vv_f[i] = 0.05 * ((i % 6) + 1);
    for (int i = 0; i < 4 * 25; i++)
        full_f[i] = 0.04 * ((i % 8) + 1);
    for (int i = 0; i < 15; i++)
        virt_f[i] = (i % 4 == 0) ? 1.0 : 0.1;
    for (int i = 0; i < 12; i++)
        tr_f[i] = 0.1 * (i + 1);
    double dir_ex[12] = { 0 }, tr_ex[12] = { 0 };
    ASSERT_EQ(gdft_mo_exf(&bl, 4, 2, 3, 5, 2, oo_f, ov_f, tr_f, vv_f, full_f, virt_f, 2, 1, dir_ex, tr_ex), 0);
    ASSERT_TRUE(isfinite(dir_ex[0]) && isfinite(tr_ex[0]));

    /* DF_HESS: coul_blk, ch_acc, ch_deriv, j_deriv, ex_gram, hess2 */
    const int64_t n_df = 3, o_df = 2, nb_df = 4, naux_df = 4, nfit_df = 4, natom_df = 2;
    const int64_t own4[4] = { 0, 0, 1, 1 }, fn_atm3[3] = { 0, 0, 1 }, aux_atm4[4] = { 0, 0, 1, 1 };
    double df0[3 * 4 * 9], df_cblk[4 * 6], df_d3[9], df_occ[6], df_coeff4[4];
    for (int i = 0; i < 3 * 4 * 9; i++)
        df0[i] = 0.05 * ((i % 7) + 1);
    for (int i = 0; i < 4 * 6; i++)
        df_cblk[i] = 0.1 * ((i % 5) + 1);
    for (int i = 0; i < 9; i++)
        df_d3[i] = (i % 4 == 0) ? 1.0 : 0.2;
    for (int i = 0; i < 6; i++)
        df_occ[i] = (i % 3 == 0) ? 1.0 : 0.1;
    for (int i = 0; i < 4; i++)
        df_coeff4[i] = 0.25 * (i + 1);

    /* (3, n, n), (3 n, naux), (3, naux) and (3 natom, n, n) */
    double proj_df[3 * 9] = { 0 }, df_orb[3 * 3 * 4] = { 0 }, df_aux[3 * 4] = { 0 }, aux_coul[3 * 2 * 9] = { 0 };
    ASSERT_EQ(gdft_df_jblk(&bl, n_df, nb_df, naux_df, natom_df, 0, 1, df0, NULL, df_d3, df_coeff4, own4, proj_df, df_orb, df_aux, aux_coul), 0);

    /* (3, naux, n, o) and (3, naux, o, o) */
    double half_df[3 * 4 * 6] = { 0 }, aux_pairs[3 * 4 * 4] = { 0 }, ch_orb[3 * 9] = { 0 }, ch_atom[6 * 9] = { 0 };
    ASSERT_EQ(gdft_df_chacc(&bl, n_df, o_df, nb_df, naux_df, natom_df, 0, 1, df0, NULL, df_occ, df_cblk, own4, fn_atm3, half_df, aux_pairs, ch_orb, ch_atom), 0);

    double mderiv4[3 * 16];
    for (int i = 0; i < 3 * 16; i++)
        mderiv4[i] = 0.03 * ((i % 5) - 2);
    double ch_out[6 * 9] = { 0 };
    ASSERT_EQ(gdft_df_chd(&bl, naux_df, n_df, o_df, natom_df, 1, mderiv4, df_cblk, ch_atom, ch_orb, fn_atm3, aux_atm4, ch_out), 0);
    ASSERT_NEAR(ch_out[1], ch_out[3], 1e-6);

    double rm12_4[16] = { 0 }, facs4[4 * 9] = { 0 }, coul_out_j[6 * 9] = { 0 };
    for (int i = 0; i < 4; i++)
        rm12_4[i * 4 + i] = 0.5;
    for (int i = 0; i < 4 * 9; i++)
        facs4[i] = 0.1 * ((i % 4) + 1);
    double gram_j[6 * 6] = { 0 };
    ASSERT_EQ(gdft_df_jd(&bl, naux_df, nfit_df, n_df, natom_df, 1, rm12_4, facs4, mderiv4, df_coeff4, df_orb, df_aux, proj_df, aux_coul, fn_atm3, aux_atm4, coul_out_j, gram_j), 0);
    ASSERT_TRUE(isfinite(gram_j[0]) && gram_j[0] >= 0.0);

    double half_ex[3 * 4 * 6], pairs_ex[3 * 4 * 4], coeff_ex[4 * 4], gram_ex[6 * 6] = { 0 };
    for (int i = 0; i < 3 * 4 * 6; i++)
        half_ex[i] = 0.04 * ((i % 6) + 1);
    for (int i = 0; i < 3 * 4 * 4; i++)
        pairs_ex[i] = 0.03 * ((i % 5) + 1);
    for (int i = 0; i < 16; i++)
        coeff_ex[i] = 0.1 * ((i % 4) + 1);
    const gdft_metfac mf_ex = { .naux = 4, .nfit = 4, .rm12 = rm12_4 };
    double dderiv4[3 * 16];
    for (int i = 0; i < 3 * 16; i++)
        dderiv4[i] = (double)mderiv4[i];
    ASSERT_EQ(gdft_df_gram(&bl, naux_df, nfit_df, n_df, o_df, natom_df, 1, 1, &mf_ex, dderiv4, half_ex, pairs_ex, coeff_ex, df_occ, aux_atm4, fn_atm3, gram_ex), 0);
    ASSERT_NEAR(gram_ex[0 * 6 + 1], gram_ex[1 * 6 + 0], 1e-6);

    /* gdft_df_mhess with nonzero inputs */
    double same_mh[9 * 16], mixed_mh[9 * 16], wts_mh[16];
    for (int i = 0; i < 9 * 16; i++) {
        same_mh[i] = 0.02 * (i % 5);
        mixed_mh[i] = 0.01 * (i % 3);
    }
    for (int i = 0; i < 16; i++)
        wts_mh[i] = 0.5;
    double mhess_nz[4 * 9] = { 0 };
    ASSERT_EQ(gdft_df_mhess(4, 2, 1, aux_atm4, same_mh, mixed_mh, wts_mh, mhess_nz), 0);

    /* gdft_df_hess2: both branches (mixed==NULL/aux==NULL and mixed!=NULL/aux!=NULL) */
    const int64_t rng_atm[2] = { 0, 1 }, rng_s[2] = { 0, 2 }, rng_e[2] = { 2, 4 };
    double h2_w[3 * 3 * 4], h2_s[9 * 3 * 3 * 4], h2_p[9 * 3 * 3 * 4], h2_m[9 * 3 * 3 * 4], h2_a[9 * 3 * 3 * 4];
    for (int i = 0; i < 36; i++)
        h2_w[i] = 0.2;
    for (int i = 0; i < 9 * 36; i++) {
        h2_s[i] = 0.01;
        h2_p[i] = 0.02;
        h2_m[i] = -0.03;
        h2_a[i] = 0.06;
    }
    double hess2_a[4 * 9] = { 0 }, hess2_b[4 * 9] = { 0 };
    ASSERT_EQ(gdft_df_hess2(3, 4, 2, 2, 1, fn_atm3, rng_atm, rng_s, rng_e, h2_w, h2_s, h2_p, NULL, NULL, hess2_a), 0);
    ASSERT_EQ(gdft_df_hess2(3, 4, 2, 2, 1, fn_atm3, rng_atm, rng_s, rng_e, h2_w, h2_s, h2_p, h2_m, h2_a, hess2_b), 0);
    for (int k = 0; k < 9; k++) {
        double sum_a = hess2_a[0 * 9 + k] + hess2_a[1 * 9 + k] + hess2_a[2 * 9 + k] + hess2_a[3 * 9 + k];
        ASSERT_NEAR(sum_a, 0.0, 1e-6);
        double sum_b = hess2_b[0 * 9 + k] + hess2_b[1 * 9 + k] + hess2_b[2 * 9 + k] + hess2_b[3 * 9 + k];
        ASSERT_NEAR(sum_b, 0.0, 1e-6);
    }

    /* FMM: axis_tbls, inter_lists, inter_lvls/tensor, pair_moms/grad, near/far, translations */
    double ax_tbl[3 * 2 * 2 * 2] = { 0 };
    const double fc_ax[3] = { 0, 0, 0 }, sc_ax[3] = { 1, 0, 0 }, ex_ax[3] = { 0.5, 0, 0 };
    gdft_axis_tbls(fc_ax, sc_ax, ex_ax, 1.0, 1.0, 1, 1, 1, ax_tbl);
    ASSERT_NEAR(ax_tbl[0], sqrt(M_PI / 2.0) * exp(-0.5), 1e-10);

    /* Dual-tree traversal: 2-level octree with root 0 and 2 leaves (1, 2) on both src and tgt */
    const double s_ctrs[9] = { 0, 0, 0, 0, 0, 0, 10, 0, 0 };
    const double s_rad[3] = { 6.0, 0.5, 0.5 };
    const int64_t s_ch[24] = {
        1, 2, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1
    };
    const int64_t s_st[3] = { 0, 0, 1 }, s_sp[3] = { 2, 1, 2 }, s_ord[2] = { 0, 1 };
    int64_t counts[2] = { 0 };
    gdft_inter_lists(s_ctrs, s_rad, s_ch, s_st, s_sp, s_ord,
        s_ctrs, s_rad, s_ch, s_st, s_sp, s_ord,
        0.5, NULL, NULL, NULL, NULL, counts);
    ASSERT_TRUE(counts[0] > 0 && counts[1] > 0);
    int64_t f_srcs[16], f_tgts[16], n_srcs[16], n_tgts[16];
    gdft_inter_lists(s_ctrs, s_rad, s_ch, s_st, s_sp, s_ord,
        s_ctrs, s_rad, s_ch, s_st, s_sp, s_ord,
        0.5, f_srcs, f_tgts, n_srcs, n_tgts, counts);

    /* inter_tensor / inter_lvls for max=2 (10 components) */
    const int64_t comp10[30] = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        2, 0, 0, 1, 1, 0, 1, 0, 1, 0, 2, 0, 0, 1, 1, 0, 0, 2
    };
    const int64_t lo10[30] = {
        -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0,
        1, -1, -1, 2, 1, -1, 3, -1, 1, -1, 2, -1, -1, 3, 2, -1, -1, 3
    };
    const int64_t ld10[10] = { 0, 0, 1, 2, 0, 0, 0, 1, 1, 2 };
    const double seps[6] = { 3.0, 4.0, 0.0, 0.0, 0.0, 5.0 };
    double it_out[20] = { 0 };
    gdft_inter_tensor(seps, 2, 2, comp10, lo10, ld10, 10, it_out, 1);
    ASSERT_NEAR(it_out[0], 0.2, 1e-12);
    ASSERT_NEAR(it_out[10], 0.2, 1e-12);
    ASSERT_NEAR(it_out[1], -3.0 / 125.0, 1e-12);

    /* pair_moms, pair_mom_grad, pair_chgs, pair_field, pair_scr, atom_extents, shell_moms, sh_mom_grad */
    const double sh_ctrs[6] = { 0, 0, 0, 2, 0, 0 };
    const int64_t sh_ao[3] = { 0, 1, 4 }, sh_mom[2] = { 0, 1 }, sh_p0[2] = { 0, 2 }, sh_np[2] = { 2, 2 }, sh_nc[2] = { 1, 1 }, sh_c0[2] = { 0, 2 };
    const double sh_e[4] = { 1.5, 0.5, 1.2, 0.4 }, sh_coeff[4] = { 0.6, 0.4, 0.7, 0.3 };
    double xform[2 * 3 * 3] = { 0 };
    xform[0] = 1.0;
    xform[(1 * 3 + 0) * 3 + 0] = 1.0;
    xform[(1 * 3 + 1) * 3 + 1] = 1.0;
    xform[(1 * 3 + 2) * 3 + 2] = 1.0;
    const int64_t powers[2 * 3 * 3] = {
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 1, 0, 0, 0, 1
    };
    const int64_t p_f[2] = { 0, 0 }, p_s[2] = { 0, 1 };
    const double expnd_p[6] = { 0, 0, 0, 1, 0, 0 };
    const double inv_f4[4] = { 1.0, 1.0, 1.0, 1.0 };
    double pmoms[2 * 3 * 3 * 4] = { 0 };
    gdft_pair_moms(sh_ctrs, sh_mom, sh_p0, sh_np, sh_nc, sh_c0, sh_e, sh_coeff, xform, powers, 3, 3, p_f, p_s, 2, expnd_p, comp10, 4, 1, 3, inv_f4, pmoms, 1);
    ASSERT_TRUE(pmoms[0] > 0.0);

    const double dens4[16] = {
        1, 0.2, 0, 0,
        0.2, 0.5, 0, 0,
        0, 0, 0.5, 0,
        0, 0, 0, 0.5
    };
    double pchgs[2 * 4] = { 0 }, vpot_p[2 * 4] = { 1, 0, 0, 0, 1, 0.1, 0, 0 }, pfield_half[16] = { 0 }, pmgrad[2 * 2 * 3] = { 0 };
    gdft_pair_chgs(pmoms, p_f, p_s, 2, sh_ao, dens4, 4, 3, 4, pchgs, 1);
    gdft_pair_field(pmoms, p_f, p_s, 2, sh_ao, vpot_p, pfield_half, 4, 3, 4, 1);
    gdft_pmom_grad(sh_ctrs, sh_ao, sh_mom, sh_p0, sh_np, sh_nc, sh_c0, sh_e, sh_coeff, xform, powers, 3, 3, p_f, p_s, 2, expnd_p, comp10, 4, 1, dens4, 4, vpot_p, inv_f4, pmgrad, 1);
    ASSERT_TRUE(pchgs[0] > 0.0 && pfield_half[0] > 0.0);

    /* pair_scr & atom_extents */
    const double min_v2[2] = { 0.5, 0.4 };
    int8_t keep2[2] = { 0 };
    double ext2[2] = { 0 }, atm_ext[2] = { 0 };
    const int64_t sh_atm2[2] = { 0, 1 };
    gdft_pair_scr(sh_ctrs, min_v2, sh_mom, p_f, p_s, 2, 1e-6, 10.0, keep2, ext2, 1);
    gdft_atom_extents(min_v2, sh_mom, sh_atm2, 2, 10.0, 2, atm_ext, 1);
    ASSERT_EQ(keep2[0], 1);
    ASSERT_TRUE(atm_ext[0] > 0.0);

    /* near_proj & near_field */
    const double blks_nf[2 * 1 * 3 * 1] = { 1.0, 0.5, 0.2, 0.1 };
    const int64_t blk0_nf[2] = { 0, 1 }, nf_f[2] = { 0, 0 }, nf_s[2] = { 0, 1 }, nf_aux[2] = { 0, 0 }, nf_ord[2] = { 0, 1 };
    const int64_t nf_bnds[2] = { 0, 2 };
    double nf_proj[4] = { 0 }, nf_half[16] = { 0 };
    gdft_near_proj(blks_nf, blk0_nf, nf_f, nf_s, nf_aux, nf_ord, nf_bnds, 1, sh_ao, 0, dens4, 4, nf_proj, 1);
    gdft_near_field(blks_nf, blk0_nf, nf_f, nf_s, nf_aux, nf_bnds, 1, sh_ao, 0, nf_proj, nf_half, 4, 1);
    ASSERT_TRUE(nf_proj[0] > 0.0 && nf_half[0] > 0.0);

    /* metric_inv_chol, atom_srcs, gather_proj, sym_stack, group_rows */
    double metric2[4] = { 4.0, 0.0, 0.0, 4.0 }, inv_ch[4] = { 0 };
    ASSERT_EQ(gdft_metric_ichol(&bl, metric2, 2, inv_ch), 0);
    ASSERT_NEAR(inv_ch[0], 0.5, 1e-10);
    const double c_as[4] = { 1.0, 2.0, 0.5, 1.5 }, m_as[4 * 4] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 };
    const int64_t atms4[4] = { 0, 0, 1, 1 };
    double srcs_out[2 * 4] = { 0 }, gproj[4] = { 0 };
    gdft_atom_srcs(c_as, m_as, atms4, 4, 4, 2, srcs_out, 1);
    gdft_gather_proj(m_as, srcs_out, atms4, 4, 4, gproj, 1);
    ASSERT_NEAR(srcs_out[0], 3.0, 1e-12);
    ASSERT_NEAR(gproj[0], 3.0, 1e-12);

    const double half_st[4] = { 1.0, 2.0, 0.0, 3.0 };
    double sym_st[4] = { 0 }, grp_out[2 * 4] = { 0 };
    gdft_sym_stack(half_st, 1, 2, sym_st, 1);
    ASSERT_NEAR(sym_st[1], 2.0, 1e-12);
    ASSERT_NEAR(sym_st[2], 2.0, 1e-12);
    gdft_grp_rows(m_as, atms4, 4, 4, 2, grp_out, 1);
    ASSERT_NEAR(grp_out[0], 2.0, 1e-12);

    /* shell_moms, sh_mom_grad */
    double smoms[4 * 4] = { 0 }, smgrad[4 * 3] = { 0 };
    const double fit4[4] = { 1, 1, 1, 1 }, vpot4[4 * 4] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 };
    gdft_sh_moms(sh_ao, sh_mom, sh_p0, sh_np, sh_nc, sh_c0, sh_e, sh_coeff, xform, powers, 3, 3, 2, comp10, 4, 1, inv_f4, smoms, 1);
    gdft_sh_mgrad(sh_ao, sh_mom, sh_p0, sh_np, sh_nc, sh_c0, sh_e, sh_coeff, xform, powers, 3, 3, 2, comp10, 4, 1, fit4, vpot4, inv_f4, smgrad, 1);
    ASSERT_TRUE(smoms[0] > 0.0);

    /* sh_moms, sh_locs, sh_locs_into, ctr_sh, ctr_sh_from, trans_far */
    const int64_t diff4[16] = {
        0, -1, -1, -1,
        1, 0, -1, -1,
        2, -1, 0, -1,
        3, -1, -1, 0
    };
    const double sh_v[6] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 };
    const double m_in[8] = { 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0 };
    const int64_t own2[2] = { 0, 0 };
    double m_out[4] = { 0 }, l_out[8] = { 0 }, li_out[4] = { 0 };
    gdft_grp_moms(m_in, sh_v, own2, 2, comp10, diff4, 4, m_out, 1);
    ASSERT_NEAR(m_out[0], 3.0, 1e-12);
    ASSERT_NEAR(m_out[1], 2.0, 1e-12);
    gdft_sh_locs(m_in, sh_v, 2, comp10, diff4, 4, l_out, 1);
    gdft_sh_locsi(m_in, sh_v, own2, 2, comp10, diff4, 4, 0, li_out, 1);
    gdft_sh_locsi(m_in, sh_v, own2, 2, comp10, diff4, 4, 1, li_out, 1);
    ASSERT_TRUE(isfinite(li_out[0]));

    double csh[6] = { 0 }, csh_f[6] = { 0 };
    gdft_ctr_sh(sh_ctrs, p_f, p_s, 2, csh, 1);
    gdft_ctr_shf(sh_ctrs, p_f, sh_ctrs, 2, csh_f, 1);
    ASSERT_NEAR(csh[3], -2.0, 1e-12);
    ASSERT_NEAR(csh_f[3], -2.0, 1e-12);

    const int64_t tf_bnds[2] = { 0, 1 }, tf_srcs[1] = { 1 };
    const double node_m[8] = { 1, 0, 0, 0, 2, 0, 0, 0 }, parity4[4] = { 1, -1, -1, -1 };
    const int64_t sum_idx[16] = {
        0, 1, 2, 3,
        1, 4, 5, 6,
        2, 5, 7, 8,
        3, 6, 8, 9
    };
    double node_l[4] = { 0 };
    gdft_trans_far(tf_bnds, 1, tf_srcs, node_m, sh_ctrs, sh_ctrs, comp10, lo10, ld10, 10, 2, sum_idx, parity4, 4, node_l, 1);
    ASSERT_NEAR(node_l[0], 1.0, 1e-12);


    /* Two-step pivoted Cholesky decomposition exact PSD reconstruction */
    {
        const double mat[16] = {
            4.0, 1.0, 0.5, 0.2,
            1.0, 3.0, 0.4, 0.1,
            0.5, 0.4, 2.5, 0.3,
            0.2, 0.1, 0.3, 2.0
        };
        int64_t piv[4] = { 0 }, npiv = 0;
        double chol[16] = { 0 };
        ASSERT_EQ(gdft_cd_twostep(mat, 4, 1e-12, 4, piv, chol, &npiv), 0);
        ASSERT_EQ(npiv, 4);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                double s = 0.0;
                for (int k = 0; k < npiv; k++)
                    s += chol[k * 4 + i] * chol[k * 4 + j];
                ASSERT_NEAR(s, mat[i * 4 + j], 1e-11);
            }
    }

    /* Stoychev-Auer-Neese AutoAux generator */
    {
        const double ex_s[2] = { 10.0, 0.5 }, cf_s[2] = { 0.5, 0.5 };
        const double ex_p[1] = { 0.8 }, cf_p[1] = { 1.0 };
        const gdft_sh shs[2] = { { 0, 2, 1, ex_s, cf_s }, { 1, 1, 1, ex_p, cf_p } };
        const gdft_elem orb = { .z = 6, .nshell = 2, .shs = shs };
        gdft_elem aux = { 0 };
        ASSERT_EQ(gdft_autoaux_build(&orb, &aux), 0);
        ASSERT_TRUE(aux.nshell > 4);
        for (int i = 0; i < aux.nshell; i++) {
            ASSERT_TRUE(aux.shs[i].expn[0] > 0.0);
            ASSERT_TRUE(aux.shs[i].coeffs[0] > 0.0);
        }
        gdft_autoaux_free(&aux);
    }

    /* occ-RI-K matches exact RI-K on occupied-occupied and occupied-virtual blocks */
    {
        const int64_t n = 4, o = 1, naux = 2;
        double facs[2 * 16] = { 0 };
        for (int64_t p = 0; p < naux; p++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    facs[p * 16 + i * 4 + j] = 0.1 * (double)(1 + p) / (double)(1 + (i - j) * (i - j));
        const double S[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
        const double L[4] = { 1.0, 0.0, 0.0, 0.0 }; /* alpha = 1.0, L^T S L = 1 */
        double k_full[16] = { 0 }, k_occ[16] = { 0 };
        ASSERT_EQ(gdft_df_ex_f(&bl, naux, n, o, facs, L, 4, 1, k_full), 0);
        ASSERT_EQ(gdft_df_occ_rik_d(&bl, naux, n, o, facs, L, S, 1.0, 4, 1, k_occ), 0);
        /* Column 0 and Row 0 (oo + ov + vo blocks) must be bit-identical */
        for (int64_t i = 0; i < n; i++) {
            ASSERT_NEAR(k_occ[i * 4 + 0], k_full[i * 4 + 0], 1e-12);
            ASSERT_NEAR(k_occ[0 * 4 + i], k_full[0 * 4 + i], 1e-12);
        }
    }

    /* Jacobi-preconditioned BiCGSTAB iterative PCM solver matches LU */
    {
        const double A[16] = {
            5.0, 0.4, 0.2, 0.1,
            0.3, 4.5, 0.5, 0.2,
            0.1, 0.3, 6.0, 0.4,
            0.2, 0.1, 0.3, 5.5
        };
        double facs[16] = { 0 }, b_lu[4] = { 1.0, -2.0, 3.0, -0.5 }, b_it[4] = { 1.0, -2.0, 3.0, -0.5 };
        int64_t piv[4] = { 0 };
        ASSERT_EQ(gdft_pcm_fac(&bl, 4, A, facs, piv), 0);
        ASSERT_EQ(gdft_pcm_solve(&bl, 4, 1, facs, piv, b_lu, 0), 0);
        ASSERT_EQ(gdft_pcm_solve_iter(&bl, 4, 1, A, b_it, 1e-12, 50, 0), 0);
        for (int i = 0; i < 4; i++)
            ASSERT_NEAR(b_it[i], b_lu[i], 1e-10);
    }

    /* MARI-J far-field multipole energy, gradient, and Hessian exact analytical parity */
    {
        const double xyz_mj[6] = { 0.0, 0.0, 0.0, 20.0, 0.0, 0.0 };
        const double ext_mj[2] = { 2.0, 2.0 };
        gdft_marij mj = { 0 };
        ASSERT_EQ(gdft_fmm_marij_init(&mj, 2, xyz_mj, ext_mj, 4), 0);
        ASSERT_EQ(mj.n_far_pairs, 2);
        double *moms = calloc((size_t)(2 * mj.ncomp), sizeof(double));
        double *locs = calloc((size_t)(2 * mj.ncomp), sizeof(double));
        ASSERT_TRUE(moms != NULL && locs != NULL);
        moms[0 * mj.ncomp + 0] = 1.5;
        moms[1 * mj.ncomp + 0] = -2.0;
        double e_far = 0.0, g_far[6] = { 0 }, h_far[36] = { 0 };
        ASSERT_EQ(gdft_fmm_marij_coul(&mj, moms, 2, locs, &e_far), 0);
        ASSERT_EQ(gdft_fmm_marij_grad(&mj, moms, 2, g_far), 0);
        ASSERT_EQ(gdft_fmm_marij_hess(&mj, moms, 2, h_far), 0);
        ASSERT_NEAR(e_far, -0.15, 1e-12);
        ASSERT_NEAR(g_far[0], -0.0075, 1e-12);
        ASSERT_NEAR(g_far[3], +0.0075, 1e-12);
        ASSERT_NEAR(g_far[1], 0.0, 1e-14);
        ASSERT_NEAR(h_far[((0 * 2 + 0) * 3 + 0) * 3 + 0], -7.5e-4, 1e-12);
        ASSERT_NEAR(h_far[((0 * 2 + 1) * 3 + 0) * 3 + 0], +7.5e-4, 1e-12);
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                ASSERT_NEAR(h_far[((0 * 2 + 0) * 3 + a) * 3 + b] + h_far[((0 * 2 + 1) * 3 + a) * 3 + b], 0.0, 1e-14);
        free(moms);
        free(locs);
        gdft_fmm_marij_free(&mj);
    }

    return _gdft_nfail ? 1 : 0;
}
