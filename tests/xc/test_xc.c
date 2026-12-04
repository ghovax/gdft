#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

static void mock_cxc(int64_t np, int64_t nspin, const float *rho, const float *sigma, const float *tau,
    float *exc, float *vr, float *vs, float *vt) {
    (void)sigma;
    for (int64_t i = 0; i < np; i++) {
        exc[i] += 0.1f * rho[i * nspin];
        for (int64_t s = 0; s < nspin; s++) {
            vr[i * nspin + s] += 0.2f;
            if (vt && tau)
                vt[i * nspin + s] += 0.05f;
        }
        if (vs)
            vs[i * (nspin == 1 ? 1 : 3)] += 0.01f;
    }
}

static void mock_lda_xc(const void *h, size_t np, const double *rho, double *e, double *vr) {
    (void)h;
    for (size_t i = 0; i < np; i++) {
        e[i] = -0.5 * rho[i];
        vr[i] = -0.5;
    }
}

static void mock_gga_xc(const void *h, size_t np, const double *rho, const double *sig, double *e, double *vr, double *vs) {
    (void)h;
    for (size_t i = 0; i < np; i++) {
        e[i] = -0.3 * rho[i];
        vr[i] = -0.3;
        vs[i] = 0.02 * sig[i];
    }
}

static void mock_mgga_xc(const void *h, size_t np, const double *rho, const double *sig, const double *lap,
    const double *tau, double *e, double *vr, double *vs, double *vlap, double *vt) {
    (void)h;
    (void)sig;
    (void)lap;
    for (size_t i = 0; i < np; i++) {
        e[i] = 0.1 * rho[i];
        vr[i] = 0.1;
        vs[i] = 0.0;
        vlap[i] = 0.0;
        vt[i] = 0.05 * tau[i];
    }
}

static void mock_lda_fxc(const void *h, size_t np, const double *rho, double *fxc) {
    (void)h;
    for (size_t i = 0; i < np; i++) {
        fxc[3 * i] = 1.0 / (rho[2 * i] + 1e-30);
        fxc[3 * i + 1] = 0.1;
        fxc[3 * i + 2] = 1.0 / (rho[2 * i + 1] + 1e-30);
    }
}

static void mock_gga_vxc(const void *h, size_t np, const double *rho, const double *sig, double *vr, double *vs) {
    (void)h;
    (void)sig;
    for (size_t i = 0; i < np; i++) {
        vr[2 * i] = 0.2 * rho[2 * i];
        vr[2 * i + 1] = 0.2 * rho[2 * i + 1];
        vs[3 * i] = 0.01;
        vs[3 * i + 1] = 0.0;
        vs[3 * i + 2] = 0.01;
    }
}

static void mock_lda_kxc(const void *h, size_t np, const double *rho, double *rrr) {
    (void)h;
    for (size_t i = 0; i < np; i++) {
        rrr[4 * i + 0] = 0.5 + 0.1 * rho[2 * i];
        rrr[4 * i + 1] = 0.2;
        rrr[4 * i + 2] = 0.2;
        rrr[4 * i + 3] = 0.5 + 0.1 * rho[2 * i + 1];
    }
}

static void mock_gga_kxc(const void *h, size_t np, const double *rho, const double *sig,
    double *rrr, double *rrs, double *rss, double *sss) {
    (void)h;
    for (size_t i = 0; i < np; i++) {
        for (int k = 0; k < 4; k++)
            rrr[4 * i + k] = 0.1 * (double)(k + 1) + 0.05 * rho[2 * i];
        for (int k = 0; k < 9; k++)
            rrs[9 * i + k] = 0.02 * (double)(k + 1);
        for (int k = 0; k < 12; k++)
            rss[12 * i + k] = 0.01 * (double)(k + 1) + 0.005 * sig[3 * i];
        for (int k = 0; k < 10; k++)
            sss[10 * i + k] = 0.005 * (double)(k + 1);
    }
}

static void mock_gga_fxc(const void *h, size_t np, const double *rho, const double *sig, double *v2r, double *v2rs, double *v2s) {
    (void)h;
    (void)rho;
    (void)sig;
    for (size_t i = 0; i < np; i++) {
        for (int c = 0; c < 3; c++)
            v2r[3 * i + c] = 0.5;
        for (int c = 0; c < 6; c++) {
            v2rs[6 * i + c] = 0.05;
            v2s[6 * i + c] = 0.02;
        }
    }
}

/* two components over two points: row u of the map weights input component v */
static void kernel_map_applies(void) {
    const float map[2 * 2 * 2] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    const float first[2] = { 1.0f, 1.0f }, second[2] = { 10.0f, 100.0f };
    const float *in[2] = { first, second };
    float a[2] = { -1.0f, -1.0f }, b[2] = { -1.0f, -1.0f };
    float *out[2] = { a, b };
    gdft_xc_map(2, 2, map, 2, in, out);
    ASSERT_NEAR(a[0], 31.0f, 1e-6);
    ASSERT_NEAR(a[1], 402.0f, 1e-6);
    ASSERT_NEAR(b[0], 75.0f, 1e-6);
    ASSERT_NEAR(b[1], 806.0f, 1e-6);
}

int main(void) {
    kernel_map_applies();
    const float vals[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float wts[4] = { 0.5f, 0.5f, 2.0f, 2.0f };
    float out[2] = { 0 };
    gdft_xc_combine(vals, 2, 1, 2, wts, 1, out);
    ASSERT_NEAR(out[0], 6.5f, 1e-6);
    ASSERT_NEAR(out[1], 9.0f, 1e-6);

    float tgt[16] = { 0 };
    const int64_t idx[2] = { 1, 3 };
    const float blk[4] = { 5.0f, 1.0f, 1.0f, 7.0f };
    gdft_xc_sadd(tgt, 4, idx, 2, blk, 1);
    ASSERT_NEAR(tgt[0], 0.0f, 1e-6);
    ASSERT_NEAR(tgt[1 * 4 + 1], 5.0f, 1e-6);
    ASSERT_NEAR(tgt[1 * 4 + 3], 1.0f, 1e-6);
    ASSERT_NEAR(tgt[3 * 4 + 3], 7.0f, 1e-6);

    ASSERT_TRUE(gdft_xc_nsz(10, 3, 1) > 0);

    /* Built-in XC_SLATER (4), XC_PW92 (5), XC_PBE_X (6), XC_PBE_C (7) */
    const int64_t kinds[4] = { 4, 5, 6, 7 };
    const float fwt[1] = { 1.0f };
    void *const nulls[1] = { NULL };
    const float rho[2] = { 0.1f, 0.5f };
    const float sigma[2] = { 0.02f, 0.1f };
    float exc[2] = { 0 }, vr[2] = { 0 }, vs[2] = { 0 };

    /* Slater exact check: exc = -3/4 * (3/pi)^(1/3) * rho^(1/3), vr = 4/3 * exc */
    gdft_xcfun slater = { 1, &kinds[0], fwt, nulls, nulls };
    float dummy_s[2] = { 0 }, dummy_vs[2] = { 0 }, dummy_vt[2] = { 0 };
    gdft_xc_eval(&slater, 1, 2, rho, dummy_s, dummy_s, exc, vr, dummy_vs, dummy_vt, 1);
    const double cx = -0.75 * pow(3.0 / M_PI, 1.0 / 3.0);
    for (int i = 0; i < 2; i++) {
        double e_ref = cx * pow((double)rho[i], 1.0 / 3.0);
        ASSERT_NEAR(exc[i], e_ref, 1e-5);
        ASSERT_NEAR(vr[i], (4.0 / 3.0) * e_ref, 1e-5);
    }

    /* Finite-difference check on PW92, PBE_X, PBE_C: d(rho*exc)/d(rho) == vr */
    const float h = 1e-4f;
    for (int f = 1; f < 4; f++) {
        gdft_xcfun func = { 1, &kinds[f], fwt, nulls, nulls };
        float e0[2] = { 0 }, v0[2] = { 0 }, s0[2] = { 0 };
        float vt0[2] = { 0 };
        gdft_xc_eval(&func, 1, 2, rho, sigma, dummy_s, e0, v0, s0, vt0, 1);
        float rp[2] = { rho[0] + h, rho[1] + h }, rm[2] = { rho[0] - h, rho[1] - h };
        float ep[2] = { 0 }, em[2] = { 0 }, vp[2] = { 0 }, vm[2] = { 0 }, sp[2] = { 0 }, sm[2] = { 0 };
        gdft_xc_eval(&func, 1, 2, rp, sigma, dummy_s, ep, vp, sp, vt0, 1);
        gdft_xc_eval(&func, 1, 2, rm, sigma, dummy_s, em, vm, sm, vt0, 1);
        for (int i = 0; i < 2; i++) {
            float fd = (rp[i] * ep[i] - rm[i] * em[i]) / (2.0f * h);
            ASSERT_NEAR(v0[i], fd, 5e-3);
        }
    }

    /* VV10 nonlocal pair correlation */
    const float vv_x[2 * 3] = { 0.0f, 1.5f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float vv_d[2] = { 0.1f, 0.1f };
    const float vv_o[2] = { 0.5f, 0.5f };
    const float vv_k[2] = { 1.0f, 1.0f };
    float vv = gdft_xc_vv10(vv_x, vv_d, vv_o, vv_k, 2, 1);
    ASSERT_TRUE(isfinite(vv) && vv != 0.0f);

    /* Response vectors (LDA, nin=1, count=1, np=2) */
    const float h0[3 * 2] = { -0.5f, -0.6f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float rr[3 * 2] = { -1.2f, -0.8f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float gnd[2 * 3 * 2] = { 0 };
    const float r_in[2] = { 0.2f, -0.3f };
    const float g_in[6] = { 0 };
    float vpot[2] = { 0 }, rvec[6] = { 0 };
    const float rs[6 * 2] = { 0 }, ss[6 * 2] = { 0 };
    gdft_xc_rvec(h0, rr, rs, ss, gnd, 1, 1, 2, 1.0f, r_in, g_in, 1, vpot, rvec);
    ASSERT_NEAR(vpot[0], rr[0] * r_in[0], 1e-5);
    ASSERT_NEAR(vpot[1], rr[1] * r_in[1], 1e-5);

    gdft_blas bl = test_blas();

    /* Unrestricted gdft_xc_eval (nspin=2) for Slater, PW92, PBE_X, PBE_C + custom/LDA/GGA/MGGA */
    const float rho2[6] = { 0.2f, 0.1f, 0.5f, 0.3f, 0.05f, 0.05f };
    const float sig2[9] = { 0.02f, 0.01f, 0.01f, 0.05f, 0.02f, 0.03f, 0.005f, 0.002f, 0.005f };
    const float tau2[6] = { 0.1f, 0.05f, 0.2f, 0.1f, 0.02f, 0.02f };
    float exc2[3] = { 0 }, vr2[6] = { 0 }, vs2[9] = { 0 }, vt2[6] = { 0 };
    gdft_xcfun pbe2 = { 4, kinds, (const float[4]) { 1.0f, 1.0f, 1.0f, 1.0f }, (void *const[4]) { NULL, NULL, NULL, NULL }, (void *const[4]) { NULL, NULL, NULL, NULL } };
    gdft_xc_eval(&pbe2, 2, 3, rho2, sig2, tau2, exc2, vr2, vs2, vt2, 1);
    ASSERT_TRUE(exc2[0] < 0.0f && vr2[0] < 0.0f && vs2[0] != 0.0f);

    const int64_t cb_kinds[4] = { 1, 2, 3, 8 };
    const float cb_wts[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    void *const cb_fns[4] = { (void *)mock_lda_xc, (void *)mock_gga_xc, (void *)mock_mgga_xc, (void *)mock_cxc };
    gdft_xcfun cb_xc = { 4, cb_kinds, cb_wts, (void *const[4]) { NULL, NULL, NULL, NULL }, cb_fns };
    gdft_xc_eval(&cb_xc, 1, 2, rho, sigma, tau2, exc2, vr2, vs2, vt2, 1);
    ASSERT_TRUE(vt2[0] != 0.0f);

    /* gdft_xc_kernel (LDA and GGA, including tiny-density zeroing) */
    const float k_rho[4] = { 0.2f, 0.1f, 1e-16f, 1e-16f };
    const float k_sig[6] = { 0.02f, 0.01f, 0.01f, 0.0f, 0.0f, 0.0f };
    float k_vr[4] = { 0 }, k_vs[6] = { 0 }, k_rr[6] = { 0 }, k_rs[12] = { 0 }, k_ss[12] = { 0 };
    ASSERT_EQ(gdft_xc_kernel(NULL, 0, 2, k_rho, NULL, NULL, (void *)mock_lda_fxc, k_vr, k_vs, k_rr, k_rs, k_ss), 0);
    ASSERT_NEAR(k_rr[3], 0.0f, 1e-6);
    ASSERT_EQ(gdft_xc_kernel(NULL, 1, 2, k_rho, k_sig, (void *)mock_gga_vxc, (void *)mock_gga_fxc, k_vr, k_vs, k_rr, k_rs, k_ss), 0);
    {
        const float drho[4] = { 0.1f, -0.05f, 0.02f, 0.03f }, dsig[6] = { 0.01f, 0.02f, -0.01f, 0.03f, 0.01f, 0.02f };
        float d_rr[6] = { 0 }, d_rs[12] = { 0 }, d_ss[12] = { 0 };
        ASSERT_EQ(gdft_xc_kxc_dir(NULL, 0, 2, k_rho, NULL, drho, NULL, (void *)mock_lda_kxc, d_rr, d_rs, d_ss), 0);
        ASSERT_TRUE(isfinite(d_rr[0]) && fabsf(d_rr[0]) > 1e-4f);
        ASSERT_EQ(gdft_xc_kxc_dir(NULL, 1, 2, k_rho, k_sig, drho, dsig, (void *)mock_gga_kxc, d_rr, d_rs, d_ss), 0);
        ASSERT_TRUE(isfinite(d_rr[0]) && isfinite(d_rs[0]) && isfinite(d_ss[0]));
        const float zrho[2] = { 0.0f, 0.0f }, zsig[3] = { 0.0f, 0.0f, 0.0f };
        ASSERT_EQ(gdft_xc_kxc_dir(NULL, 1, 1, zrho, zsig, drho, dsig, (void *)mock_gga_kxc, d_rr, d_rs, d_ss), 0);
        ASSERT_NEAR(d_rr[0], 0.0f, 1e-12);
    }
    ASSERT_NEAR(k_rr[0], 0.5f, 1e-6);
    ASSERT_NEAR(k_rr[3], 0.0f, 1e-6);

    /* 2-atom Basis + 2-block Grid for all grid/basis/XC passes */
    const float b_ctrs[6] = { 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f };
    const int64_t b_atoms[2] = { 0, 1 }, b_mom[2] = { 0, 0 }, b_p0[2] = { 0, 1 }, b_np[2] = { 1, 1 }, b_c0[2] = { 0, 1 }, b_nc[2] = { 1, 1 };
    const float b_exp[2] = { 1.0f, 0.5f }, b_coeff[2] = { 1.0f, 1.0f }, b_mexp[2] = { 1.0f, 0.5f };
    const int64_t b_fn0[2] = { 0, 1 }, b_nfn[2] = { 1, 1 };
    const int64_t b_nmono[4] = { 10, 10, 10, 10 };
    const int64_t b_mpow[30] = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        2, 0, 0, 1, 1, 0, 1, 0, 1, 0, 2, 0, 0, 1, 1, 0, 0, 2
    };
    const int64_t b_ro[2] = { 0, 1 }, b_t0[21] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 };
    const float b_tc[10] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    const int64_t b_tm[10] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, b_tnr[10] = { 0, 1, 1, 1, 2, 2, 2, 2, 2, 2 };
    gdft_xcbas basis = { b_ctrs, b_atoms, b_mom, b_p0, b_np, b_c0, b_nc, b_exp, b_coeff, b_mexp, b_fn0, b_nfn,
        b_nmono, b_mpow, b_ro, b_t0, b_tc, b_tm, b_tnr, 2, 2, 10, 30.0f };

    const int64_t g_blks[3] = { 0, 2, 4 };
    const float g_pts[12] = { 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, -0.5f, 2.0f, 0.0f, 0.0f, 0.5f, -0.5f, 0.5f };
    const float g_wts[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    int64_t g_act[2] = { 0 }, g_fns[8] = { 0 }, g_starts[2] = { 0, 2 };
    int64_t g_offs[2] = { -1, -1 };
    gdft_xcgrid grid = { 2, g_blks, g_pts, g_wts, g_act, g_fns, g_starts, g_offs, NULL, 1 };

    ASSERT_EQ(gdft_xc_scr(&basis, &grid, 1, g_act), 0);
    ASSERT_EQ(g_act[0], 2);
    ASSERT_EQ(gdft_xc_select(&basis, &grid, 1, 1e-6f, g_fns, g_act), 0);
    ASSERT_TRUE(g_act[0] > 0 && g_act[1] > 0);
    g_starts[1] = g_act[0];
    g_offs[0] = 0;
    g_offs[1] = g_act[0] * 4 * 2;
    float g_cache[2 * 4 * 4] = { 0 };
    grid.cache = g_cache;
    ASSERT_EQ(gdft_xc_cache(&basis, &grid, 1), 0);

    /* gdft_xc_dens (LDA, GGA, MGGA) */
    const float dens1[4] = { 1.0f, 0.2f, 0.2f, 1.0f };
    const float dens2[8] = { 1.0f, 0.2f, 0.2f, 1.0f, 0.8f, 0.1f, 0.1f, 0.9f };
    float dens_out[2 * 5 * 4] = { 0 };
    ASSERT_EQ(gdft_xc_dens(&basis, &grid, &bl, 1, 0, dens1, 1, dens_out), 0);
    ASSERT_TRUE(dens_out[0] > 0.0f);
    ASSERT_EQ(gdft_xc_dens(&basis, &grid, &bl, 2, 1, dens2, 1, dens_out), 0);
    ASSERT_EQ(gdft_xc_dens(&basis, &grid, &bl, 1, 2, dens1, 1, dens_out), 0);

    /* gdft_xc_vpot & gdft_xc_grad (nspin=1 and nspin=2, GGA) */
    const float occ1[2] = { 0.8f, 0.6f };
    const float *occ_p1[1] = { occ1 }, *occ_p2[2] = { occ1, occ1 };
    const int64_t nocc1[1] = { 1 }, nocc2[2] = { 1, 1 };
    float vpot1[4] = { 0 }, vpot2[8] = { 0 }, tot1[2] = { 0 }, tot2[2] = { 0 };
    ASSERT_EQ(gdft_xc_vpot(&basis, &grid, &pbe2, &bl, 1, 1, dens1, occ_p1, nocc1, 1, vpot1, tot1), 0);
    ASSERT_TRUE(tot1[0] < 0.0f && tot1[1] > 0.0f);
    ASSERT_EQ(gdft_xc_vpot(&basis, &grid, &pbe2, &bl, 2, 1, dens2, occ_p2, nocc2, 1, vpot2, tot2), 0);
    ASSERT_NEAR(vpot1[1], vpot1[2], 1e-6);

    float grad_rows[2 * 3] = { 0 };
    ASSERT_EQ(gdft_xc_grad(&basis, &grid, &pbe2, &bl, 1, 1, dens1, occ_p1, nocc1, 1, grad_rows), 0);
    ASSERT_EQ(gdft_xc_grad(&basis, &grid, &pbe2, &bl, 2, 1, dens2, occ_p2, nocc2, 1, grad_rows), 0);

    /* gdft_xc_gfld & gdft_xc_integrate */
    float fields[5 * 4] = { 0 };
    for (int p = 0; p < 4; p++) {
        fields[p] = 0.5f;
        fields[4 + p] = 0.1f;
        fields[16 + p] = 0.05f;
    }
    ASSERT_EQ(gdft_xc_gfld(&basis, &grid, &bl, 1, 1, dens1, fields, 1, grad_rows), 0);
    float int_mat[4] = { 0 };
    ASSERT_EQ(gdft_xc_integrate(&basis, &grid, &bl, 1, 2, fields, 1, int_mat), 0);
    ASSERT_NEAR(int_mat[1], int_mat[2], 1e-6);

    /* gdft_xc_nuc (LDA nspin=1 & GGA nspin=2) */
    const int64_t nuc_atoms[2] = { 0, 1 };
    const float lda0[4] = { -0.2f, -0.2f, -0.2f, -0.2f };
    const float map_lda[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float nuc_hess[36] = { 0 }, nuc_vpot[2 * 6 * 4] = { 0 };
    ASSERT_EQ(gdft_xc_nuc(&basis, &grid, &bl, 1, 0, 2, nuc_atoms, dens1, lda0, map_lda, 1, nuc_hess, nuc_vpot), 0);
    const float gga0[2 * 4 * 4] = { 0 };
    const float map_gga[4 * 8 * 8] = { 0 };
    ASSERT_EQ(gdft_xc_nuc(&basis, &grid, &bl, 2, 1, 2, nuc_atoms, dens2, gga0, map_gga, 1, nuc_hess, nuc_vpot), 0);

    /* gdft_xc_resp (LDA nchannel=1 & GGA nchannel=2) */
    const float left1[2] = { 1.0f, 0.5f };
    const float *left_p1[1] = { left1 }, *left_p2[2] = { left1, left1 };
    const float kernel_lda[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float resp1[2] = { 0 }, resp2_a[2] = { 0 }, resp2_b[2] = { 0 };
    float *resp_out1[1] = { resp1 }, *resp_out2[2] = { resp2_a, resp2_b };
    ASSERT_EQ(gdft_xc_resp(&basis, &grid, &bl, 0, 1, occ_p1, nocc1, 1, left_p1, kernel_lda, 1, 1, resp_out1), 0);
    const float kernel_gga[4 * 8 * 8] = { 0 };
    ASSERT_EQ(gdft_xc_resp(&basis, &grid, &bl, 1, 2, occ_p2, nocc2, 1, left_p2, kernel_gga, 1, 1, resp_out2), 0);

    /* gdft_xc_bas_eval & gdft_xc_bas_proj (first & second) */
    const float pts_t[12] = { 0, 1, 2, 0.5f, 0, 0.5f, 0, -0.5f, 0, -0.5f, 0, 0.5f };
    const int64_t sh2[2] = { 0, 1 };
    float beval[10 * 2 * 4] = { 0 };
    ASSERT_EQ(gdft_xc_bas_eval(&basis, pts_t, 4, 2, 1, sh2, 2, 2, 1, beval), 0);
    ASSERT_NEAR(beval[0], 1.0f, 1e-6);

    const int64_t axes1[8] = { 0, -1, 0, -1, 1, -1, 2, -1 };
    const float pgrad[2 * 4] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    float proj1[3 * 2] = { 0 };
    ASSERT_EQ(gdft_xc_bas_proj(&basis, pts_t, 4, 2, 1, 0, sh2, 2, 2, axes1, 1, pgrad, NULL, NULL, NULL, 1, proj1), 0);

    const int64_t axes1h[20] = { 0, -1, 0, 1, 1, 2, 2, 0, 0, -1, 1, -1, 2, -1, 0, -1, 1, -1, 2, -1 };
    const float pwts[3 * 4] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    ASSERT_EQ(gdft_xc_bas_proj(&basis, pts_t, 4, 2, 2, 0, sh2, 2, 2, axes1h, 1, pgrad, pgrad, pwts, NULL, 1, proj1), 0);

    int64_t axes2[10 * 3 * 2];
    for (int i = 0; i < 60; i++)
        axes2[i] = -1;
    for (int c = 4; c < 10; c++) {
        axes2[(c * 3 + 0) * 2] = c - 4;
        axes2[(c * 3 + 0) * 2 + 1] = 0;
    }
    float proj2[6 * 2] = { 0 };
    ASSERT_EQ(gdft_xc_bas_proj(&basis, pts_t, 4, 2, 2, 1, sh2, 2, 2, axes2, 1, pgrad, pgrad, pwts, NULL, 1, proj2), 0);

    {
        /* built-in PBE correlation and B3LYP against libxc 7.0.0 values */
        const float rr[3] = { 0.3f, 0.02f, 1.7f }, rg[3] = { 0.05f, 0.001f, 4.0f }, rt[3] = { 0 };
        const float pref[3][3] = { { -0.0582115721f, -0.0189250669f, -0.0710739883f },
            { -0.0733527104f, -0.0550914198f, -0.0894123228f },
            { 0.0189277643f, 0.26186695f, 0.00180135775f } };
        const float bref[3][3] = { { -0.446665604f, -0.209383609f, -0.767796084f },
            { -0.578792495f, -0.241992527f, -0.99933236f },
            { -0.0156629014f, -0.247206742f, -0.00165375957f } };
        const float wt1[1] = { 1.0f };
        void *nh[1] = { NULL }, *ge[1] = { (void *)mock_gga_xc };
        const int64_t kp[1] = { 7 }, kb[1] = { 9 };
        const gdft_xcfun fp = { 1, kp, wt1, nh, ge };
        const gdft_xcfun fb = { 1, kb, wt1, nh, ge };
        float e[3], vr[6], vs[9], vt[6];
        for (int w = 0; w < 2; w++) {
            const float (*ref)[3] = w ? bref : pref;
            gdft_xc_eval(w ? &fb : &fp, 1, 3, rr, rg, rt, e, vr, vs, vt, 1);
            for (int i = 0; i < 3; i++) {
                ASSERT_NEAR(e[i], ref[0][i], 3e-6f * fabsf(ref[0][i]));
                ASSERT_NEAR(vr[i], ref[1][i], 3e-6f * fabsf(ref[1][i]));
                ASSERT_NEAR(vs[i], ref[2][i], 3e-5f * fabsf(ref[2][i]));
            }
        }
        /* spin-resolved B3LYP goes to the libxc entry of the component */
        const float sr[2] = { 0.2f, 0.1f }, ss[3] = { 0.05f, 0.01f, 0.02f }, st[2] = { 0 };
        gdft_xc_eval(&fb, 2, 1, sr, ss, st, e, vr, vs, vt, 1);
        ASSERT_NEAR(vr[0], -0.3f, 1e-6f);
    }

    return _gdft_nfail ? 1 : 0;
}
