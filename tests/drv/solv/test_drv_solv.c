/* PCM / SMD solvation driver tests. */
#include "drv_test.h"
#include "gdft/gdft_pcm.h"
#include <time.h>

static void t_drv_solv(void) {
    static const char *INPUT[4] = {
        "# hf/sto-3g nosymm scf=tight scrf\n\nw\n\n0 1\nO 0 0 .1173\nH 0 .7572 -.4692\nH 0 -.7572 -.4692\n\n",
        "# hf/sto-3g nosymm scf=tight scrf=cpcm\n\nw\n\n0 1\nO 0 0 .1173\nH 0 .7572 -.4692\nH 0 -.7572 -.4692\n\n",
        "# uhf/sto-3g nosymm scf=tight scrf\n\nn\n\n0 2\nN 0 0 .14\nH 0 .80 -.49\nH 0 -.80 -.49\n\n",
        "# uhf/sto-3g nosymm scf=tight scrf=cpcm\n\nn\n\n0 2\nN 0 0 .14\nH 0 .80 -.49\nH 0 -.80 -.49\n\n"
    };
    static const double ENERGY[4] = { -74.96747627, -74.96750253, -54.84032619, -54.84035125 };
    /* the heavy atom along z and the first hydrogen along y and z */
    static const double GRAD[4][3] = { { -0.0596125, -0.022104, 0.0298063 },
        { -0.0595998, -0.022095, 0.0297999 },
        { -0.0554636, -0.0264995, 0.0277318 },
        { -0.0554521, -0.0264917, 0.027726 } };
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    for (int k = 0; k < 4 && f; k++) {
        const char *cur = INPUT[k];
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        double grad[9];
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_NEAR(res.energy, ENERGY[k], 3e-6);
        ASSERT_NEAR(grad[2], GRAD[k][0], 3e-5);
        ASSERT_NEAR(grad[4], GRAD[k][1], 3e-5);
        ASSERT_NEAR(grad[5], GRAD[k][2], 3e-5);
    }
    g16_func_close(f);
}

/* static dipole polarizabilities from CPHF against analytic PySCF CPHF on the same molecule */

static void t_drv_solv_suite(void) {
    static const char *const ROUTES[] = {
        "#p force hf/sto-3g scrf=(pcm,solvent=water)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force pbe0/6-31g scrf=(pcm,solvent=acetonitrile)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=dmso)",
        "#p force b3lyp/6-31g scrf=(smd,solvent=water)",
        "#p force pbe/6-31g scrf=(smd,solvent=acetonitrile)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force ub3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force hf/6-31g scrf=(smd,solvent=water)",
    };
    static const char *const GEOMS[] = {
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nC 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58",
        "0 1\nN 0 0 0\nH 0 0.94 -0.33\nH 0.815 -0.47 -0.33\nH -0.815 -0.47 -0.33",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nH 0 0 0\nF 0 0 0.92",
        "1 1\nO 0 0 0.08\nH 0 0.94 -0.25\nH 0.81 -0.47 -0.25\nH -0.81 -0.47 -0.25",
        "-1 1\nO 0 0 0\nH 0 0 0.97",
        "0 2\nN 0 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45",
        "0 1\nC 0 0 0\nO 0 0 1.13",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nsolv exp\n\n%s\n\n", ROUTES[i], GEOMS[i]);
        const char *cur = buf;
        gjf_job in;
        char err[256] = "";
        const int gjf_ok = gjf_next(&cur, &in, err, sizeof(err));
        ASSERT_EQ(gjf_ok, 1);
        if (gjf_ok != 1)
            return;
        g16_func *fn = g16_func_open(in.func);
        ASSERT_TRUE(fn != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
        double grad[12] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_EQ(res.scf_unconv, 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(res.grad_max));
        g16_func_close(fn);
    }
    printf("solv_suite: 10 cases passed\n");
}

static void t_drv_smd_hess_and_td_solv_grad(void) {
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    /* SMD analytic Hessian (gdft_smd_cds_hess, sasa_sph_hess, smd_sts_hess, smd_pair_hess_add, smd_exp_d2, smd_cot_d2) */
    {
        const char *INP = "# hf/sto-3g freq scrf=(smd,solvent=water) nosymm\n\nw\n\n0 1\n"
                          "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n";
        const char *cur = INP;
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
        double hess[9 * 9] = { 0 }, dipd[9 * 3] = { 0 };
        gdft_freq fr = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &fr };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(hess[0]));
    }
    /* Formaldehyde (C, O, H) SMD Hessian to exercise smd_pair_hess_add for C-O and C-H CDS terms */
    {
        const char *INP2 = "# hf/sto-3g freq scrf=(smd,solvent=water) nosymm\n\nh2co\n\n0 1\n"
                           "C 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58\n\n";
        const char *cur = INP2;
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
        double hess[12 * 12] = { 0 }, dipd[12 * 3] = { 0 };
        gdft_freq fr = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &fr };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(hess[0]));
    }
    /* TD-DFT excited-state gradient with PCM & CPCM (gdft_solv_grad_resp, elec_volt) */
    {
        static const char *TD_SOLV[2] = {
            "# hf/sto-3g td=(nstates=2,root=1) force scrf=(pcm,solvent=water) nosymm\n\nw\n\n0 1\n"
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
            "# hf/sto-3g td=(triplets,nstates=2,root=1) force scrf=(cpcm,solvent=water) nosymm\n\nw\n\n0 1\n"
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
        };
        for (int i = 0; i < 2; i++) {
            const char *cur = TD_SOLV[i];
            gjf_job sin;
            char err[256] = "";
            ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
            gdft_job job;
            ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
            double grad[9] = { 0 };
            gdft_state st[2];
            gdft_res res = { .grad = grad, .states = st, .state_cap = 2 };
            ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
            ASSERT_TRUE(isfinite(res.energy) && isfinite(grad[0]));
        }
    }
    g16_func_close(hf);
}

static void t_drv_solv_heavy_radii(void) {
    static const int ZHEAVY[5] = { 46, 47, 53, 78, 79 }; /* Pd, Ag, I, Pt, Au */
    for (int i = 0; i < 5; i++) {
        ASSERT_TRUE(gdft_solv_radius(ZHEAVY[i]) > 1.0);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, ZHEAVY[i], 0.0) > 1.0);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_BONDI, ZHEAVY[i], 0.0) > 1.5);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_SMD, ZHEAVY[i], 0.0) > 1.5);
    }
    ASSERT_NEAR(gdft_solv_radius(103), 0.0, 0.0);
}

static double _now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void t_ddcosmo_kernels(void) {
    /* 1) Solid harmonics 1st and 2nd derivatives vs central finite differences. */
    const int lmax = 6, nlm = (lmax + 1) * (lmax + 1);
    const double x0 = 0.73, y0 = -0.41, z0 = 0.52, h = 1e-5;
    double r0[49], dr0[3 * 49], d2r0[6 * 49];
    gdft_ddcosmo_solid_harm(x0, y0, z0, lmax, r0, dr0, d2r0);
    double max_d1 = 0.0, max_d2 = 0.0;
    const double xyz[3] = { x0, y0, z0 };
    static const int SYM_MAP[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
    for (int a = 0; a < 3; a++) {
        double p[3] = { xyz[0], xyz[1], xyz[2] }, m[3] = { xyz[0], xyz[1], xyz[2] };
        p[a] += h, m[a] -= h;
        double rp[49], rm[49], drp[3 * 49], drm[3 * 49];
        gdft_ddcosmo_solid_harm(p[0], p[1], p[2], lmax, rp, drp, NULL);
        gdft_ddcosmo_solid_harm(m[0], m[1], m[2], lmax, rm, drm, NULL);
        for (int i = 0; i < nlm; i++) {
            const double fd1 = (rp[i] - rm[i]) / (2.0 * h);
            const double e1 = fabs(dr0[a * nlm + i] - fd1);
            if (e1 > max_d1)
                max_d1 = e1;
            for (int b = 0; b < 3; b++) {
                const double fd2 = (drp[b * nlm + i] - drm[b * nlm + i]) / (2.0 * h);
                const double e2 = fabs(d2r0[SYM_MAP[a][b] * nlm + i] - fd2);
                if (e2 > max_d2)
                    max_d2 = e2;
            }
        }
    }
    ASSERT_TRUE(max_d1 < 1e-8);
    ASSERT_TRUE(max_d2 < 1e-7);

    /* 2) Smooth C^2 switching function derivatives vs finite differences. */
    const double eta = 0.1, hs = 1e-6;
    for (int k = 1; k < 10; k++) {
        const double t = 1.0 - eta + eta * (double)k / 10.0;
        double v, d1, d2, vp, vm, d1p, d1m;
        gdft_ddcosmo_switch(t, eta, &v, &d1, &d2);
        gdft_ddcosmo_switch(t + hs, eta, &vp, &d1p, NULL);
        gdft_ddcosmo_switch(t - hs, eta, &vm, &d1m, NULL);
        ASSERT_NEAR(d1, (vp - vm) / (2.0 * hs), 1e-7);
        ASSERT_NEAR(d2, (d1p - d1m) / (2.0 * hs), 1e-5);
    }

    /* 3) Sparse L solver (forward & adjoint), L1_vec, grad_L, and hess_L vs finite differences on H2O cavity. */
    const double ctrs[9] = { 0.0, 0.0, 0.22166, 0.0, 1.43090, -0.88666, 0.0, -1.43090, -0.88666 };
    const double rad[3] = { 3.6377, 2.9996, 2.9996 };
    /* 26-point octahedral Lebedev grid (exact for l <= 3) for fast kernel FD check with lmax = 3. */
    double pts[3 * 26], wts[26];
    int idx = 0;
    const double w0 = 4.0 * M_PI / 21.0, w1 = 4.0 * M_PI * 4.0 / 105.0, w2 = 4.0 * M_PI * 9.0 / 280.0;
    for (int a = 0; a < 3; a++)
        for (int s = -1; s <= 1; s += 2) {
            pts[3 * idx] = pts[3 * idx + 1] = pts[3 * idx + 2] = 0.0;
            pts[3 * idx + a] = (double)s;
            wts[idx++] = w0;
        }
    const double s2 = 1.0 / sqrt(2.0), s3 = 1.0 / sqrt(3.0);
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 3; b++)
            for (int sa = -1; sa <= 1; sa += 2)
                for (int sb = -1; sb <= 1; sb += 2) {
                    pts[3 * idx] = pts[3 * idx + 1] = pts[3 * idx + 2] = 0.0;
                    pts[3 * idx + a] = sa * s2;
                    pts[3 * idx + b] = sb * s2;
                    wts[idx++] = w1;
                }
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2) {
                pts[3 * idx] = sx * s3, pts[3 * idx + 1] = sy * s3, pts[3 * idx + 2] = sz * s3;
                wts[idx++] = w2;
            }
    gdft_ddcosmo_t ctx;
    ASSERT_EQ(gdft_ddcosmo_init(&ctx, 3, ctrs, rad, 3, 0.1, 26, pts, wts, 1, 2), 0);
    const int ndim = 3 * 16;
    double rhs[48], x[48], svec[48], chk[48];
    for (int i = 0; i < ndim; i++)
        rhs[i] = sin(0.37 * (double)(i + 1)), svec[i] = cos(0.29 * (double)(i + 1));
    int nit_f = 0, nit_t = 0;
    ASSERT_EQ(gdft_ddcosmo_solve(&ctx, rhs, x, 0, 1e-12, 100, &nit_f), 0);
    ASSERT_TRUE(nit_f > 0 && nit_f <= 25);
    gdft_ddcosmo_apply_L(&ctx, x, 0, chk);
    for (int i = 0; i < ndim; i++)
        ASSERT_NEAR(chk[i], rhs[i], 1e-11);
    ASSERT_EQ(gdft_ddcosmo_solve(&ctx, svec, x, 1, 1e-12, 100, &nit_t), 0);
    ASSERT_TRUE(nit_t > 0 && nit_t <= 25);
    gdft_ddcosmo_apply_L(&ctx, x, 1, chk);
    for (int i = 0; i < ndim; i++)
        ASSERT_NEAR(chk[i], svec[i], 1e-11);

    /* ddPCM A_ratio forward & transpose consistency: <y, A_ratio x> == <A_ratio^T y, x>. */
    double ax[48], aty[48];
    ASSERT_EQ(gdft_ddpcm_apply_A_ratio(&ctx, 78.3553, rhs, ax, 0, 1e-12, 100, NULL), 0);
    ASSERT_EQ(gdft_ddpcm_apply_A_ratio(&ctx, 78.3553, svec, aty, 1, 1e-12, 100, NULL), 0);
    double dot1 = 0.0, dot2 = 0.0;
    for (int i = 0; i < ndim; i++)
        dot1 += svec[i] * ax[i], dot2 += aty[i] * rhs[i];
    ASSERT_NEAR(dot1, dot2, 1e-10);

    /* Verify grad_L, L1_vec, and hess_L vs central finite differences. */
    double grad_an[9] = { 0 }, hess_an[81] = { 0 };
    gdft_ddcosmo_grad_L(&ctx, svec, rhs, 1.0, grad_an);
    gdft_ddcosmo_hess_L(&ctx, svec, rhs, 1.0, hess_an);
    const double dh = 1e-5;
    for (int a = 0; a < 3; a++) {
        for (int k = 0; k < 3; k++) {
            double cp[9], cm[9];
            memcpy(cp, ctrs, sizeof(cp));
            memcpy(cm, ctrs, sizeof(cm));
            cp[3 * a + k] += dh, cm[3 * a + k] -= dh;
            gdft_ddcosmo_t ctxp, ctxm;
            ASSERT_EQ(gdft_ddcosmo_init(&ctxp, 3, cp, rad, 3, 0.1, 26, pts, wts, 0, 2), 0);
            ASSERT_EQ(gdft_ddcosmo_init(&ctxm, 3, cm, rad, 3, 0.1, 26, pts, wts, 0, 2), 0);
            double yp[48], ym[48], l1v[48], gp[9] = { 0 }, gm[9] = { 0 };
            gdft_ddcosmo_apply_L(&ctxp, rhs, 0, yp);
            gdft_ddcosmo_apply_L(&ctxm, rhs, 0, ym);
            double ep = 0.0, em = 0.0;
            for (int i = 0; i < ndim; i++)
                ep -= svec[i] * yp[i], em -= svec[i] * ym[i];
            ASSERT_NEAR(grad_an[3 * a + k], (ep - em) / (2.0 * dh), 1e-7);

            gdft_ddcosmo_L1_vec(&ctx, rhs, 0, a, k, l1v);
            for (int i = 0; i < ndim; i++)
                ASSERT_NEAR(l1v[i], (yp[i] - ym[i]) / (2.0 * dh), 1e-7);

            gdft_ddcosmo_grad_L(&ctxp, svec, rhs, 1.0, gp);
            gdft_ddcosmo_grad_L(&ctxm, svec, rhs, 1.0, gm);
            for (int b = 0; b < 3; b++)
                for (int l = 0; l < 3; l++)
                    ASSERT_NEAR(hess_an[((a * 3 + b) * 3 + k) * 3 + l], (gp[3 * b + l] - gm[3 * b + l]) / (2.0 * dh), 1e-6);
            gdft_ddcosmo_free(&ctxp);
            gdft_ddcosmo_free(&ctxm);
        }
    }
    gdft_ddcosmo_free(&ctx);
    printf("ddcosmo_kernels: solid_harm/switch/solve(f=%d,t=%d)/grad_L/L1_vec/hess_L passed\n", nit_f, nit_t);
}

static void t_ddcosmo_energy_and_grad(void) {
    /* PySCF solvent.ddCOSMO (HF/STO-3G, water eps=78.3553) reference solvation shifts dE = E_solv - E_gas & dg0z. */
    static const char *const INPS[3] = {
        "# hf/sto-3g nosymm scf=tight scrf=(solvent=water)\n\nh2o\n\n0 1\n"
        "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n",
        "# hf/sto-3g nosymm scf=tight scrf=(solvent=water)\n\nh2co\n\n0 1\n"
        "C 0.0 0.0 0.0\nO 0.0 0.0 1.21\nH 0.0 0.94 -0.58\nH 0.0 -0.94 -0.58\n\n",
        "# hf/sto-3g nosymm scf=tight scrf=(solvent=water)\n\nch3oh\n\n0 1\n"
        "C -0.748 0.015 0.024\nO 0.658 -0.020 -0.020\nH -1.080 1.049 -0.064\n"
        "H -1.148 -0.556 -0.822\nH -1.095 -0.427 0.961\nH 0.968 0.892 -0.056\n\n"
    };
    static const double REF_DE[3] = { -0.0044322518, -0.0020934784, -0.0034115370 };
    static const double REF_DG0Z[3] = { 0.0017381722, 0.0011940616, 0.0001267413 };
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);

    for (int k = 0; k < 3; k++) {
        const char *cur = INPS[k];
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, f, 2, err, sizeof(err)), 0);
        job.eps = 0.0;
        double grad_gas[18] = { 0 };
        gdft_res res_gas = { .grad = grad_gas };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res_gas), 0);

        job.scrf_mode = GDFT_SCRF_DDCOSMO;
        job.eps = 78.3553;
        double grad[18] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_EQ(res.scf_unconv, 0);
        const double de = res.energy - res_gas.energy;
        const double dg0z = grad[2] - grad_gas[2];
        printf("ddcosmo[%d]: dE=%.10f (PySCF=%.10f, diff=%.2e) dg0z=%.8f (PySCF=%.8f, diff=%.2e)\n",
            k, de, REF_DE[k], fabs(de - REF_DE[k]), dg0z, REF_DG0Z[k], fabs(dg0z - REF_DG0Z[k]));
        ASSERT_NEAR(de, REF_DE[k], 1e-6);
        ASSERT_NEAR(dg0z, REF_DG0Z[k], 5e-5);

        /* Finite-difference gradient check on H2O (all 9 coordinates < 1e-6 Ha/bohr). */
        if (k == 0) {
            const double dh = 1e-4;
            double xyz_work[9];
            memcpy(xyz_work, job.xyz, sizeof(xyz_work));
            job.xyz = xyz_work;
            double max_fd_err = 0.0;
            for (int c = 0; c < 9; c++) {
                const double orig = xyz_work[c];
                gdft_res rp = { 0 }, rm = { 0 };
                xyz_work[c] = orig + dh;
                ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &rp), 0);
                xyz_work[c] = orig - dh;
                ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &rm), 0);
                xyz_work[c] = orig;
                const double fd = (rp.energy - rm.energy) / (2.0 * dh);
                const double e = fabs(grad[c] - fd);
                if (e > max_fd_err)
                    max_fd_err = e;
            }
            printf("ddcosmo H2O analytic vs FD max grad error: %.2e Ha/bohr\n", max_fd_err);
            ASSERT_TRUE(max_fd_err < 1e-6);

            /* Also verify ddPCM SCF and ddCOSMO analytic Hessian (GDFT_FREQ) on H2O. */
            job.scrf_mode = GDFT_SCRF_DDPCM;
            gdft_res r_pcm = { 0 };
            ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &r_pcm), 0);
            ASSERT_EQ(r_pcm.scf_unconv, 0);
            const double de_pcm = r_pcm.energy - res_gas.energy;
            printf("ddpcm H2O: dE=%.10f\n", de_pcm);
            ASSERT_TRUE(isfinite(de_pcm) && de_pcm < -0.002 && de_pcm > -0.006);

            job.scrf_mode = GDFT_SCRF_DDCOSMO;
            double hess[81] = { 0 }, dipd[27] = { 0 };
            gdft_freq fr = { .hess = hess, .dipd = dipd };
            gdft_res r_fr = { .freq = &fr };
            ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &r_fr), 0);
            ASSERT_TRUE(isfinite(hess[0]) && isfinite(hess[80]));
        }
    }
    g16_func_close(f);
}

static void t_ddcosmo_linear_scaling(void) {
    /* Compare O(N) ddCOSMO assembly+solve vs O(N^3) dense LU PCM on 15-atom and 30-atom water clusters. */
    const int n_sizes[2] = { 5, 10 }; /* 15 and 30 atoms */
    double t_dd[2] = { 0 }, t_lu[2] = { 0 };
    double pts[3 * 26], wts[26];
    int idx = 0;
    const double w0 = 4.0 * M_PI / 21.0, w1 = 4.0 * M_PI * 4.0 / 105.0, w2 = 4.0 * M_PI * 9.0 / 280.0;
    for (int a = 0; a < 3; a++)
        for (int s = -1; s <= 1; s += 2) {
            pts[3 * idx] = pts[3 * idx + 1] = pts[3 * idx + 2] = 0.0;
            pts[3 * idx + a] = (double)s;
            wts[idx++] = w0;
        }
    const double s2 = 1.0 / sqrt(2.0), s3 = 1.0 / sqrt(3.0);
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 3; b++)
            for (int sa = -1; sa <= 1; sa += 2)
                for (int sb = -1; sb <= 1; sb += 2) {
                    pts[3 * idx] = pts[3 * idx + 1] = pts[3 * idx + 2] = 0.0;
                    pts[3 * idx + a] = sa * s2;
                    pts[3 * idx + b] = sb * s2;
                    wts[idx++] = w1;
                }
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2) {
                pts[3 * idx] = sx * s3, pts[3 * idx + 1] = sy * s3, pts[3 * idx + 2] = sz * s3;
                wts[idx++] = w2;
            }
    const char *bl_inp = "# hf/sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n";
    gjf_job bl_in;
    char bl_err[128] = "";
    ASSERT_EQ(gjf_next(&bl_inp, &bl_in, bl_err, sizeof(bl_err)), 1);
    g16_func *bl_f = g16_func_open(GJF_HF);
    gdft_job bl_job;
    ASSERT_EQ(g16_job_init(&bl_job, &bl_in, bl_f, 4, bl_err, sizeof(bl_err)), 0);
    const gdft_blas *bl = bl_job.bl;
    ASSERT_TRUE(bl != NULL);
    for (int s = 0; s < 2; s++) {
        const int nmol = n_sizes[s], natm = 3 * nmol;
        double *ctrs = malloc((size_t)(3 * natm) * sizeof(double));
        double *rad = malloc((size_t)natm * sizeof(double));
        for (int m = 0; m < nmol; m++) {
            const double ox = (double)m * 5.2;
            ctrs[3 * (3 * m + 0) + 0] = ox, ctrs[3 * (3 * m + 0) + 1] = 0.0, ctrs[3 * (3 * m + 0) + 2] = 0.22;
            ctrs[3 * (3 * m + 1) + 0] = ox, ctrs[3 * (3 * m + 1) + 1] = 1.43, ctrs[3 * (3 * m + 1) + 2] = -0.89;
            ctrs[3 * (3 * m + 2) + 0] = ox, ctrs[3 * (3 * m + 2) + 1] = -1.43, ctrs[3 * (3 * m + 2) + 2] = -0.89;
            rad[3 * m + 0] = 3.64, rad[3 * m + 1] = 3.00, rad[3 * m + 2] = 3.00;
        }
        const int lmax = 6, nlm = (lmax + 1) * (lmax + 1);
        double *rhs = malloc((size_t)(natm * nlm) * sizeof(double));
        double *sol = malloc((size_t)(natm * nlm) * sizeof(double));
        for (int i = 0; i < natm * nlm; i++)
            rhs[i] = sin(0.13 * (double)(i + 1));
        const double t0 = _now_ms();
        gdft_ddcosmo_t ctx;
        ASSERT_EQ(gdft_ddcosmo_init(&ctx, natm, ctrs, rad, lmax, 0.1, 26, pts, wts, 0, 4), 0);
        int nit = 0;
        ASSERT_EQ(gdft_ddcosmo_solve(&ctx, rhs, sol, 0, 1e-10, 100, &nit), 0);
        t_dd[s] = _now_ms() - t0;
        gdft_ddcosmo_free(&ctx);

        /* Dense LU PCM on equivalent tessera count (110 exposed pts/atom -> ~90*natm tesserae). */
        const int64_t np = (int64_t)natm * 90;
        double *ppts = malloc((size_t)(3 * np) * sizeof(double));
        double *expn = malloc((size_t)np * sizeof(double));
        double *sw = malloc((size_t)np * sizeof(double));
        double *coul = malloc((size_t)(np * np) * sizeof(double));
        double *lu = malloc((size_t)(np * np) * sizeof(double));
        int64_t *piv = malloc((size_t)np * sizeof(int64_t));
        for (int64_t p = 0; p < np; p++) {
            const int a = (int)(p / 90);
            const double th = 0.07 * (double)(p % 90), ph = 0.21 * (double)(p % 90);
            ppts[3 * p + 0] = ctrs[3 * a + 0] + rad[a] * sin(th) * cos(ph);
            ppts[3 * p + 1] = ctrs[3 * a + 1] + rad[a] * sin(th) * sin(ph);
            ppts[3 * p + 2] = ctrs[3 * a + 2] + rad[a] * cos(th);
            expn[p] = 2.5;
            sw[p] = 1.0;
        }
        const double t1 = _now_ms();
        gdft_coul_op(ppts, expn, sw, np, 4, coul);
        ASSERT_EQ(gdft_pcm_fac(bl, np, coul, lu, piv), 0);
        t_lu[s] = _now_ms() - t1;
        printf("scaling natm=%d: ddCOSMO=%.2f ms (nit=%d) vs dense_LU_PCM(np=%lld)=%.2f ms (speedup=%.1fx)\n",
            natm, t_dd[s], nit, (long long)np, t_lu[s], t_lu[s] / (t_dd[s] > 1e-6 ? t_dd[s] : 1e-6));
        free(ctrs), free(rad), free(rhs), free(sol), free(ppts), free(expn), free(sw), free(coul), free(lu), free(piv);
    }
    g16_func_close(bl_f);
    ASSERT_TRUE(t_dd[1] < t_lu[1]);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_drv_solv_heavy_radii),
        GDFT_TEST_CASE(t_drv_solv),
        GDFT_TEST_CASE(t_drv_solv_suite),
        GDFT_TEST_CASE(t_drv_smd_hess_and_td_solv_grad),
        GDFT_TEST_CASE(t_ddcosmo_kernels),
        GDFT_TEST_CASE(t_ddcosmo_energy_and_grad),
        GDFT_TEST_CASE(t_ddcosmo_linear_scaling));
}
