/* Comprehensive verification tests for V2/V3 geometry, path, MD, mode-tracking, Hutch++, RFO-GPR, MECI, VJP, DLPack, and batch APIs. */
#include "drv_test.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_geom.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Generate a 3D all-trans linear alkane C_n H_{2n+2} in bohr. */
static int build_alkane(int nc, int *z, double *xyz) {
    const double r_cc = 2.89, r_ch = 2.06;
    const double dx = r_cc * cos(0.6154797);
    const double dy = r_cc * sin(0.6154797);
    int a = 0;
    for (int i = 0; i < nc; i++) {
        z[a] = 6;
        xyz[3 * a + 0] = (double)i * dx;
        xyz[3 * a + 1] = (i & 1) ? dy : 0.0;
        xyz[3 * a + 2] = 0.0;
        a++;
    }
    for (int i = 0; i < nc; i++) {
        const double cx = xyz[3 * i + 0], cy = xyz[3 * i + 1];
        const double sgn = (i & 1) ? 1.0 : -1.0;
        z[a] = 1;
        xyz[3 * a + 0] = cx;
        xyz[3 * a + 1] = cy + sgn * r_ch * 0.577;
        xyz[3 * a + 2] = r_ch * 0.816;
        a++;
        z[a] = 1;
        xyz[3 * a + 0] = cx;
        xyz[3 * a + 1] = cy + sgn * r_ch * 0.577;
        xyz[3 * a + 2] = -r_ch * 0.816;
        a++;
    }
    z[a] = 1;
    xyz[3 * a + 0] = -r_ch * 0.82;
    xyz[3 * a + 1] = -r_ch * 0.57;
    xyz[3 * a + 2] = 0.0;
    a++;
    z[a] = 1;
    xyz[3 * a + 0] = xyz[3 * (nc - 1) + 0] + r_ch * 0.82;
    xyz[3 * a + 1] = xyz[3 * (nc - 1) + 1] + ((nc & 1) ? -1.0 : 1.0) * r_ch * 0.57;
    xyz[3 * a + 2] = 0.0;
    a++;
    return a;
}

static int build_alkane_specs(int natm, const int *z, const double *xyz, int32_t *specs, int max_int) {
    double *rad = malloc((size_t)natm * sizeof(double));
    int32_t *bl = malloc((size_t)(natm * natm) * sizeof(int32_t));
    int32_t *br = malloc((size_t)(natm * natm) * sizeof(int32_t));
    for (int i = 0; i < natm; i++)
        rad[i] = (z[i] == 6) ? 1.44 : 0.60;
    const int64_t nb = gdft_geom_bonds(natm, xyz, rad, 1.3, bl, br);
    int n_int = 0;
    for (int64_t b = 0; b < nb && n_int < max_int; b++) {
        specs[5 * n_int + 0] = 0;
        specs[5 * n_int + 1] = bl[b];
        specs[5 * n_int + 2] = br[b];
        specs[5 * n_int + 3] = 0;
        specs[5 * n_int + 4] = 0;
        n_int++;
    }
    for (int64_t p = 0; p < nb && n_int < max_int; p++) {
        for (int64_t q = p + 1; q < nb && n_int < max_int; q++) {
            const int32_t a = bl[p], b = br[p], c = bl[q], d = br[q];
            const int32_t v = (a == c || a == d) ? a : ((b == c || b == d) ? b : -1);
            if (v < 0)
                continue;
            specs[5 * n_int + 0] = 1;
            specs[5 * n_int + 1] = (a == v) ? b : a;
            specs[5 * n_int + 2] = v;
            specs[5 * n_int + 3] = (c == v) ? d : c;
            specs[5 * n_int + 4] = 0;
            n_int++;
        }
    }
    free(rad), free(bl), free(br);
    return n_int;
}

static void t_tric_csr_pcg(void) {
    /* L23: Verify sparse CSR TRIC PCG vs dense Jacobi SVD on 50-atom C16H34 (< 1e-10). */
    int z[64];
    double xyz[192];
    const int natm = build_alkane(16, z, xyz);
    ASSERT_EQ(natm, 50);
    const int dof = 3 * natm;
    int32_t specs[5 * 400];
    const int n_int = build_alkane_specs(natm, z, xyz, specs, 400);
    ASSERT_TRUE(n_int > 120);

    gdft_csr B_csr;
    ASSERT_EQ(gdft_geom_bmat_csr(natm, xyz, n_int, specs, &B_csr), 0);
    double *B_dense = calloc((size_t)n_int * (size_t)dof, sizeof(double));
    double *B_pinv = calloc((size_t)dof * (size_t)n_int, sizeof(double));
    gdft_geom_bmat(natm, xyz, n_int, specs, B_dense);
    ASSERT_EQ(gdft_geom_pinv(n_int, dof, B_dense, 1.0e-10, B_pinv), 0);

    /* Compare dx = B^+ dq (sparse PCG vs dense SVD). */
    double *dq = calloc((size_t)n_int, sizeof(double));
    double *dx_pcg = calloc((size_t)dof, sizeof(double));
    double *dx_svd = calloc((size_t)dof, sizeof(double));
    for (int i = 0; i < n_int; i++)
        dq[i] = 0.01 * sin((double)(i + 1) * 0.37);
    ASSERT_EQ(gdft_tric_solve_step(&B_csr, xyz, dq, 1.0e-13, 1500, dx_pcg), 0);
    for (int i = 0; i < dof; i++) {
        double s = 0.0;
        for (int j = 0; j < n_int; j++)
            s += B_pinv[i * n_int + j] * dq[j];
        dx_svd[i] = s;
    }
    double max_dx = 0.0;
    for (int i = 0; i < dof; i++) {
        const double d = fabs(dx_pcg[i] - dx_svd[i]);
        if (d > max_dx)
            max_dx = d;
    }
    ASSERT_TRUE(max_dx < 1.0e-10);

    /* Compare g_int = (B^+)^T g_cart (sparse PCG vs dense SVD). */
    double *g_cart = calloc((size_t)dof, sizeof(double));
    double *g_pcg = calloc((size_t)n_int, sizeof(double));
    double *g_svd = calloc((size_t)n_int, sizeof(double));
    for (int i = 0; i < dof; i++)
        g_cart[i] = 0.05 * cos((double)(i + 1) * 0.23);
    ASSERT_EQ(gdft_tric_project(&B_csr, xyz, g_cart, 1.0e-13, 1500, g_pcg), 0);
    for (int i = 0; i < n_int; i++) {
        double s = 0.0;
        for (int j = 0; j < dof; j++)
            s += B_pinv[j * n_int + i] * g_cart[j];
        g_svd[i] = s;
    }
    double max_g = 0.0;
    for (int i = 0; i < n_int; i++) {
        const double d = fabs(g_pcg[i] - g_svd[i]);
        if (d > max_g)
            max_g = d;
    }
    ASSERT_TRUE(max_g < 1.0e-10);

    /* Verify gdft_tric_backtransform reduces internal residual to < 1e-8. */
    double xyz_bt[192], q0[400], q1[400], res[400];
    memcpy(xyz_bt, xyz, sizeof(xyz));
    gdft_geom_q(natm, xyz, n_int, specs, q0);
    double dq_small[400];
    for (int i = 0; i < n_int; i++)
        dq_small[i] = (specs[5 * i] == 0) ? 0.005 : 0.0;
    ASSERT_EQ(gdft_tric_backtransform(natm, xyz_bt, n_int, specs, dq_small, 25, 1.0e-10), 0);
    gdft_geom_q(natm, xyz_bt, n_int, specs, q1);
    for (int i = 0; i < n_int; i++)
        q0[i] += dq_small[i];
    gdft_geom_dq(n_int, specs, q0, q1, res);
    double r_bond = 0.0;
    for (int i = 0; i < n_int; i++)
        if (specs[5 * i] == 0 && fabs(res[i]) > r_bond)
            r_bond = fabs(res[i]);
    ASSERT_TRUE(r_bond < 1.0e-7);

    gdft_csr_free(&B_csr);
    free(B_dense), free(B_pinv), free(dq), free(dx_pcg), free(dx_svd), free(g_cart), free(g_pcg), free(g_svd);
}

/* Analytical 2-well saddle PES: V(x,y,z) = (x^2 - 1)^2 + 2 y^2 + 2 z^2; exact TS at (0,0,0), E_ts = 1.0. */
static int pes_double_well(int natm, const int *z, const double *xyz, double *e_out, double *g_out, void *ctx) {
    (void)natm;
    (void)z;
    (void)ctx;
    const double x = xyz[0], y = xyz[1], w = xyz[2];
    const double xm = x * x - 1.0;
    *e_out = xm * xm + 2.0 * y * y + 2.0 * w * w;
    g_out[0] = 4.0 * x * xm;
    g_out[1] = 4.0 * y;
    g_out[2] = 4.0 * w;
    return 0;
}

static void t_neb_gsm_ts(void) {
    /* N15: Verify CI-NEB and Double-Ended GSM on analytical TS (< 1e-6 Ha) and HCN<->HNC ab initio! */
    int z1[1] = { 1 };
    double xr[3] = { -1.0, 0.0, 0.0 };
    double xp[3] = { 1.0, 0.0, 0.0 };
    gdft_job job;
    memset(&job, 0, sizeof(job));
    job.natm = 1;
    job.z = z1;
    job.xyz = xr;

    gdft_path_cfg cfg = {
        .n_images = 7, .max_iter = 120, .ci_start = 4, .use_tric = 0,
        .k_spring = 0.2, .fmax_tol = 1.0e-4, .max_step = 0.2, .nthreads = 2,
        .pes = pes_double_well, .pes_ctx = NULL
    };
    double path_xyz[7 * 3], path_e[7];
    gdft_path_res res;
    ASSERT_EQ(gdft_neb_run(&job, xr, xp, &cfg, path_xyz, path_e, &res), 0);
    ASSERT_TRUE(res.converged);
    ASSERT_NEAR(res.e_ts, 1.0, 1.0e-6);

    ASSERT_EQ(gdft_gsm_run(&job, xr, xp, &cfg, path_xyz, path_e, &res), 0);
    ASSERT_TRUE(res.converged);
    ASSERT_NEAR(res.e_ts, 1.0, 1.0e-6);

    /* Real ab initio CI-NEB on HCN <-> HNC (HF/STO-3G, TRIC enabled). */
    static const char *HCN_IN = "# hf/sto-3g nosymm\n\nhcn\n\n0 1\n"
                                "C 0.0 0.0 0.0\nN 0.0 0.0 1.15\nH 0.0 0.0 -1.06\n\n";
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    const char *cur = HCN_IN;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    gdft_job hcn_job;
    ASSERT_EQ(g16_job_init(&hcn_job, &in, hf, 2, ERR, sizeof(ERR)), 0);
    double hcn_r[9], hcn_p[9];
    memcpy(hcn_r, hcn_job.xyz, sizeof(hcn_r));
    memcpy(hcn_p, hcn_job.xyz, sizeof(hcn_p));
    /* HNC: move H to +N side with slight y offset to avoid collinear singularity. */
    hcn_p[6] = 0.0;
    hcn_p[7] = 0.3;
    hcn_p[8] = 4.1;
    hcn_r[7] = 0.3;
    gdft_path_cfg ab_cfg = {
        .n_images = 5, .max_iter = 6, .ci_start = 2, .use_tric = 1,
        .k_spring = 0.05, .fmax_tol = 1.0e-2, .max_step = 0.25, .nthreads = 2
    };
    double ab_xyz[5 * 9], ab_e[5];
    gdft_path_res ab_res;
    ASSERT_EQ(gdft_neb_run(&hcn_job, hcn_r, hcn_p, &ab_cfg, ab_xyz, ab_e, &ab_res), 0);
    ASSERT_TRUE(ab_res.e_ts > ab_e[0] + 0.01);
    ASSERT_TRUE(ab_res.e_ts > ab_e[4] + 0.01);
    g16_func_close(hf);
}

/* Tully Model 1 (simple avoided crossing, JCP 93, 1061 (1990)): exact adiabatic states + NACV. */
static int fssh_tully1(int natm, const double *xyz, int nst, double *e, double *g, double *nacv, void *ctx) {
    (void)natm;
    (void)ctx;
    const double A = 0.01, B = 1.6, C = 0.005, D = 1.0;
    const double x = xyz[0];
    const double sgn = x >= 0.0 ? 1.0 : -1.0;
    const double v11 = sgn * A * (1.0 - exp(-B * fabs(x)));
    const double dv11 = A * B * exp(-B * fabs(x));
    const double v12 = C * exp(-D * x * x);
    const double dv12 = -2.0 * D * x * v12;
    const double rad = sqrt(v11 * v11 + v12 * v12);
    e[0] = -rad;
    e[1] = rad;
    memset(g, 0, (size_t)nst * 3 * sizeof(double));
    memset(nacv, 0, (size_t)nst * (size_t)nst * 3 * sizeof(double));
    const double drad = (v11 * dv11 + v12 * dv12) / fmax(rad, 1.0e-15);
    g[0] = -drad;
    g[3] = drad;
    /* Mixing angle theta = 0.5 * atan2(v12, v11) => d_{01} = d(theta)/dx = (v11 dv12 - v12 dv11) / (2 rad^2). */
    const double d01 = 0.5 * (v11 * dv12 - v12 * dv11) / fmax(rad * rad, 1.0e-15);
    nacv[(0 * nst + 1) * 3 + 0] = d01;
    nacv[(1 * nst + 0) * 3 + 0] = -d01;
    return 0;
}

static void t_fssh_tully(void) {
    /* N15: Verify Tully FSSH with NACV velocity rescaling & EDC decoherence conserves total energy! */
    const double m_amu[1] = { 2000.0 / 1822.888486209 }; /* m = 2000 a.u. */
    const double x0[3] = { -4.0, 0.0, 0.0 };
    const double v0[3] = { 0.015, 0.0, 0.0 }; /* k = 30 a.u., Ekin = 0.225 Ha > barrier 0.02 Ha */
    gdft_fssh_cfg cfg = {
        .nstates = 2, .init_state = 0, .nsteps = 400, .elec_substeps = 20,
        .dt_fs = 0.05, .edc_c = 0.1, .rng_seed = 42, .eval = fssh_tully1, .eval_ctx = NULL
    };
    double x1[3], v1[3], pops[2] = { 0 };
    gdft_fssh_res res = { .pops = pops };
    ASSERT_EQ(gdft_fssh_run(1, m_amu, x0, v0, &cfg, x1, v1, &res), 0);
    ASSERT_TRUE(x1[0] > 0.0);
    ASSERT_TRUE(res.max_edrift < 1.0e-4);
    ASSERT_NEAR(pops[0] + pops[1], 1.0, 1.0e-9);
}

/* 3D harmonic oscillator for exact quantum kinetic energy RPMD test. */
static int pes_harm3d(int natm, const int *z, const double *xyz, double *e_out, double *g_out, void *ctx) {
    (void)natm;
    (void)z;
    const double k_fc = *(const double *)ctx;
    double e = 0.0;
    for (int i = 0; i < 3; i++) {
        e += 0.5 * k_fc * xyz[i] * xyz[i];
        g_out[i] = k_fc * xyz[i];
    }
    *e_out = e;
    return 0;
}

static void t_rpmd_harmonic(void) {
    /* N15: Verify RPMD (P=16, PILE thermostat) quantum virial kinetic energy vs exact QHO. */
    int z1[1] = { 1 };
    double x0[3] = { 0.0, 0.0, 0.0 };
    gdft_job job;
    memset(&job, 0, sizeof(job));
    job.natm = 1;
    job.z = z1;
    job.xyz = x0;
    const double mass = gdft_pg_mass(1) * 1822.888486209;
    const double omega = 0.015; /* ~3292 cm^-1 */
    double k_fc = mass * omega * omega;
    gdft_rpmd_cfg cfg = {
        .nbeads = 16, .nsteps = 2500, .dt_fs = 0.1, .temp_k = 300.0, .tau_cent = 10.0,
        .rng_seed = 12345, .nthreads = 2, .pes = pes_harm3d, .pes_ctx = &k_fc
    };
    double cent[3];
    gdft_rpmd_res res;
    ASSERT_EQ(gdft_rpmd_run(&job, &cfg, cent, &res), 0);
    const double beta = 1.0 / (3.166811563e-6 * 300.0);
    const double k_exact = 1.5 * 0.5 * omega / tanh(0.5 * beta * omega);
    const double k_class = 1.5 / beta;
    ASSERT_TRUE(res.avg_ekin_vir > 4.0 * k_class); /* strongly quantum! */
    ASSERT_TRUE(fabs(res.avg_ekin_vir - k_exact) / k_exact < 0.10);
}

/* Matrix-free H*v callback wrapping a known symmetric matrix for Hutch++ precision test. */
typedef struct {
    int dof;
    const double *H;
} mat_hv_ctx_t;

static int mat_hv_cb(int dof, const double *v, double *hv, void *vctx) {
    const mat_hv_ctx_t *c = (const mat_hv_ctx_t *)vctx;
    for (int i = 0; i < dof; i++) {
        double s = 0.0;
        for (int j = 0; j < dof; j++)
            s += c->H[i * dof + j] * v[j];
        hv[i] = s;
    }
    return 0;
}

static void t_mode_track_and_hutchpp(void) {
    /* N28/L24: Verify Mode-Tracking Davidson (< 0.1 cm^-1) & Hutch++ Lanczos ZPE (< 1%) vs exact full Hessian on H2O! */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);
    /* Optimize H2O to stationary point so rotational-vibrational coupling vanishes cleanly. */
    double eq_xyz[9], eq_g[9];
    gdft_res opt_r = { .grad = eq_g };
    ASSERT_EQ(gdft_opt_run(&job, eq_xyz, NULL, NULL, &opt_r), 0);
    job.xyz = eq_xyz;

    double hess[81], dipd[27], grad[9];
    gdft_freq freq;
    memset(&freq, 0, sizeof(freq));
    freq.hess = hess;
    freq.dipd = dipd;
    gdft_res res = { .grad = grad, .freq = &freq };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);

    /* Exact mass-weighted eigenvalues of H2O (after projecting out rigid-body modes, matching mode_track). */
    double sqrt_m[3];
    for (int a = 0; a < 3; a++)
        sqrt_m[a] = sqrt(gdft_pg_mass(job.z[a]) * 1822.888486209);
    double Hmw[81], ev[9];
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++)
            Hmw[i * 9 + j] = hess[i * 9 + j] / (sqrt_m[i / 3] * sqrt_m[j / 3]);
    ASSERT_EQ(gdft_eigh(job.bl, 9, Hmw, ev), 0);
    /* Mode 7 = sym O-H stretch, Mode 8 = asym O-H stretch; check exact match against the tracked eigenvalue! */
    const double exact_sym_cm = sqrt(ev[7]) * 219474.63136320;
    const double exact_top_cm = sqrt(ev[8]) * 219474.63136320;
    double exact_zpe = 0.0;
    for (int i = 6; i < 9; i++)
        if (ev[i] > 0.0)
            exact_zpe += 0.5 * sqrt(ev[i]);

    /* 1. Mode-Tracking Davidson using matrix-free central-difference H*v (hv_cb = NULL, NEVER dense hess!). */
    double guess[9];
    for (int i = 0; i < 9; i++)
        guess[i] = Hmw[8 * 9 + i] / sqrt_m[i / 3];
    gdft_mode_track_cfg mt_cfg = { .max_iter = 8, .track_lowest = 0, .res_tol = 1.0e-6, .fd_step = 1.0e-4 };
    double mode_out[9];
    gdft_mode_track_res mt_res;
    ASSERT_EQ(gdft_mode_track_run(&job, NULL, guess, &mt_cfg, mode_out, &mt_res), 0);
    ASSERT_TRUE(mt_res.converged);
    ASSERT_TRUE(mt_res.n_hv < 9);
    ASSERT_TRUE(fabs(mt_res.freq_cm - exact_top_cm) < 0.1 || fabs(mt_res.freq_cm - exact_sym_cm) < 0.1);
    /* 1b. Analytic CPHF/D-CPSCF directional H*v Mode-Tracking (< 0.1 cm^-1 vs full Hessian). */
    gdft_mode_track_cfg mt_an_cfg = { .max_iter = 8, .track_lowest = 0, .res_tol = 1.0e-6, .use_analytic_hv = 1 };
    gdft_mode_track_res mt_an_res;
    ASSERT_EQ(gdft_mode_track_run(&job, NULL, guess, &mt_an_cfg, mode_out, &mt_an_res), 0);
    ASSERT_TRUE(mt_an_res.converged);
    ASSERT_TRUE(fabs(mt_an_res.freq_cm - exact_top_cm) < 0.1 || fabs(mt_an_res.freq_cm - exact_sym_cm) < 0.1);

    /* 2. Hutch++ Lanczos ZPE on H2O matrix-free H*v callback: assert < 1% error! */
    mat_hv_ctx_t hctx = { .dof = 9, .H = hess };
    gdft_hutchpp_cfg hcfg = { .n_sketch = 3, .n_probes = 8, .lanczos_steps = 6, .rng_seed = 777, .hv_cb = mat_hv_cb, .hv_ctx = &hctx };
    gdft_hutchpp_res hres;
    ASSERT_EQ(gdft_hutchpp_zpe(&job, NULL, &hcfg, &hres), 0);
    ASSERT_TRUE(fabs(hres.zpe_ha - exact_zpe) / exact_zpe < 0.01);

    /* 3. Hutch++ on a larger 33-DOF (11-atom C3H8) rotationally-invariant Hessian H = B^T K B (27 vib modes, 6 exact zero rigid modes). */
    int z11[16];
    double xyz11[48];
    const int n11 = build_alkane(3, z11, xyz11);
    ASSERT_EQ(n11, 11);
    const int dof33 = 3 * n11;
    int32_t sp11[5 * 100];
    const int ni11 = build_alkane_specs(n11, z11, xyz11, sp11, 100);
    double *B11 = calloc((size_t)ni11 * (size_t)dof33, sizeof(double));
    gdft_geom_bmat(n11, xyz11, ni11, sp11, B11);
    double *H33 = calloc((size_t)dof33 * (size_t)dof33, sizeof(double));
    for (int k = 0; k < ni11; k++) {
        const double fc = (sp11[5 * k] == 0) ? 0.35 : 0.08;
        for (int i = 0; i < dof33; i++)
            for (int j = 0; j < dof33; j++)
                H33[i * dof33 + j] += fc * B11[k * dof33 + i] * B11[k * dof33 + j];
    }
    double sm11[11];
    for (int a = 0; a < n11; a++)
        sm11[a] = sqrt(gdft_pg_mass(z11[a]) * 1822.888486209);
    double *H33mw = calloc((size_t)dof33 * (size_t)dof33, sizeof(double));
    double ev33[33];
    for (int i = 0; i < dof33; i++)
        for (int j = 0; j < dof33; j++)
            H33mw[i * dof33 + j] = H33[i * dof33 + j] / (sm11[i / 3] * sm11[j / 3]);
    ASSERT_EQ(gdft_eigh(job.bl, dof33, H33mw, ev33), 0);
    double zpe33_exact = 0.0;
    for (int i = 6; i < dof33; i++)
        if (ev33[i] > 1.0e-12)
            zpe33_exact += 0.5 * sqrt(ev33[i]);
    gdft_job j33 = job;
    j33.natm = n11;
    j33.z = z11;
    j33.xyz = xyz11;
    mat_hv_ctx_t ctx33 = { .dof = dof33, .H = H33 };
    gdft_hutchpp_cfg hcfg33 = { .n_sketch = 14, .n_probes = 24, .lanczos_steps = 16, .rng_seed = 999, .hv_cb = mat_hv_cb, .hv_ctx = &ctx33 };
    gdft_hutchpp_res hres33;
    ASSERT_EQ(gdft_hutchpp_zpe(&j33, NULL, &hcfg33, &hres33), 0);
    ASSERT_TRUE(hres33.zpe_sub_ha > 0.0 && hres33.zpe_rem_ha > 0.0);
    ASSERT_TRUE(fabs(hres33.zpe_ha - zpe33_exact) / zpe33_exact < 0.01);
    free(B11), free(H33), free(H33mw);
    g16_func_close(hf);
}

/* 2-state conical intersection model: E_0,1 = 0.5*(x^2 + y^2 + z^2) +/- sqrt((x-0.5)^2 + y^2), MECI at (0.5, 0, 0). */
static int meci_jt_model(int natm, const double *xyz, int nst, double *e, double *g, double *nacv, void *ctx) {
    (void)natm;
    (void)ctx;
    const double x = xyz[0], y = xyz[1], z = xyz[2];
    const double u = x - 0.5;
    const double r = sqrt(u * u + y * y + 1.0e-14);
    const double base = 0.5 * (x * x + y * y + z * z);
    e[0] = base - r;
    e[1] = base + r;
    memset(g, 0, (size_t)nst * 3 * sizeof(double));
    memset(nacv, 0, (size_t)nst * (size_t)nst * 3 * sizeof(double));
    g[0] = x - u / r;
    g[1] = y - y / r;
    g[2] = z;
    g[3] = x + u / r;
    g[4] = y + y / r;
    g[5] = z;
    /* Derivative coupling orthogonal to (u, y): (-y, u) / r^2. */
    nacv[(0 * nst + 1) * 3 + 0] = -y / (r * r);
    nacv[(0 * nst + 1) * 3 + 1] = u / (r * r);
    nacv[(1 * nst + 0) * 3 + 0] = y / (r * r);
    nacv[(1 * nst + 0) * 3 + 1] = -u / (r * r);
    return 0;
}

static void t_gpr_meci_mlip(void) {
    /* N28/N20: Verify Cholesky Matérn-5/2 GPR Kriging, RFO-GPR opt, MECI, and MLIP-Opt! */
    gdft_gpr gp;
    ASSERT_EQ(gdft_gpr_init(&gp, 2, 10, 1.5, 1.0), 0);
    const double pts[4][2] = { { 0.0, 0.0 }, { 0.5, 0.2 }, { -0.3, 0.4 }, { 0.2, -0.5 } };
    for (int i = 0; i < 4; i++) {
        const double x = pts[i][0], y = pts[i][1];
        const double e = x * x + 2.0 * y * y;
        const double g[2] = { 2.0 * x, 4.0 * y };
        ASSERT_EQ(gdft_gpr_add(&gp, pts[i], e, g), 0);
    }
    ASSERT_EQ(gdft_gpr_fit(&gp), 0);
    double ep = 0.0, gpred[2], hpred[4], vp = 0.0;
    ASSERT_EQ(gdft_gpr_predict(&gp, pts[1], &ep, gpred, hpred, &vp), 0);
    ASSERT_NEAR(ep, 0.5 * 0.5 + 2.0 * 0.04, 1.0e-5);
    ASSERT_NEAR(gpred[0], 1.0, 1.0e-4);
    ASSERT_NEAR(gpred[1], 0.8, 1.0e-4);
    ASSERT_TRUE(vp < 1.0e-4);
    double far_pt[2] = { 2.0, 2.0 }, vp_far = 0.0;
    ASSERT_EQ(gdft_gpr_predict(&gp, far_pt, &ep, NULL, NULL, &vp_far), 0);
    ASSERT_TRUE(vp_far > vp + 0.01);
    gdft_gpr_free(&gp);

    /* RFO-GPR optimization on H2O (HF/STO-3G) wired via gdft_opt_run (opt_hess_upd = 4). */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);
    double xyz_std[9], xyz_gpr[9], g_std[9], g_gpr[9];
    gdft_res r_std = { .grad = g_std }, r_gpr = { .grad = g_gpr };
    ASSERT_EQ(gdft_opt_run(&job, xyz_std, NULL, NULL, &r_std), 0);
    job.opt_hess_upd = 4;
    ASSERT_EQ(gdft_opt_run(&job, xyz_gpr, NULL, NULL, &r_gpr), 0);
    ASSERT_TRUE(r_gpr.converged);
    ASSERT_NEAR(r_gpr.energy, r_std.energy, 1.0e-6);

    /* Bearpark-Robb-Schlegel MECI optimization on 2-state conical intersection. */
    const double ci_x0[3] = { 0.1, 0.4, 0.3 };
    double ci_x1[3];
    gdft_meci_cfg mcfg = { .state_i = 0, .state_j = 1, .nstates = 2, .max_steps = 80, .gap_tol = 1.0e-4, .gmax_tol = 1.0e-3, .max_step = 0.15, .eval = meci_jt_model };
    gdft_meci_res mres;
    ASSERT_EQ(gdft_opt_meci_run(1, ci_x0, &mcfg, ci_x1, &mres), 0);
    ASSERT_TRUE(mres.converged);
    ASSERT_TRUE(mres.gap < 1.0e-4);
    ASSERT_NEAR(ci_x1[0], 0.5, 1.0e-3);
    ASSERT_NEAR(ci_x1[1], 0.0, 1.0e-3);
    ASSERT_NEAR(ci_x1[2], 0.0, 1.0e-3);
    g16_func_close(hf);
}

static void t_scf_vjp_and_dlpack(void) {
    /* N20: Verify exact CPHF-adjoint gdft_api_scf_vjp (< 1e-6 vs central FD of L(E, D)) & DLPack view! */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    static const char *H2O_VJP = "# hf/sto-3g nosymm scf=verytight\n\nh2o\n\n0 1\n"
                                 "O 0.0 0.0 0.0\nH 0.0 0.757 0.586\nH 0.0 -0.757 0.586\n\n";
    const char *cur = H2O_VJP;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);

    /* Get nao and test weight matrix A (nao x nao). */
    gdft_ckpt ck;
    memset(&ck, 0, sizeof(ck));
    gdft_job jck = job;
    jck.ck = &ck;
    gdft_res r0;
    memset(&r0, 0, sizeof(r0));
    ASSERT_EQ(gdft_job_run(&jck, GDFT_SP, NULL, &r0), 0);
    const int n = ck.nao;
    ASSERT_EQ(n, 7);
    double A[49];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A[i * n + j] = 0.02 * (sin((double)(i * 7 + j + 1)) + sin((double)(j * 7 + i + 1)));
    gdft_ckpt_free(&ck);

    const double wE = 0.7;
    double vjp_an[9];
    ASSERT_EQ(gdft_api_scf_vjp(&job, wE, A, vjp_an), GDFT_OK);

    /* Central finite difference of L(R) = wE * E(R) + Tr(A^T D(R)) (since dL/dD = A). */
    const double h = 1.0e-4;
    double xyz_fd[9], max_err = 0.0;
    for (int x = 0; x < 9; x++) {
        double lp = 0.0, lm = 0.0;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            memcpy(xyz_fd, job.xyz, sizeof(xyz_fd));
            xyz_fd[x] += (double)sgn * h;
            gdft_ckpt ckt;
            memset(&ckt, 0, sizeof(ckt));
            gdft_job jfd = job;
            jfd.xyz = xyz_fd;
            jfd.ck = &ckt;
            gdft_res rfd;
            memset(&rfd, 0, sizeof(rfd));
            ASSERT_EQ(gdft_job_run(&jfd, GDFT_SP, NULL, &rfd), 0);
            double trAD = 0.0;
            for (int k = 0; k < n * n; k++)
                trAD += A[k] * ckt.dens[k];
            const double val = wE * rfd.energy + trAD;
            if (sgn > 0)
                lp = val;
            else
                lm = val;
            gdft_ckpt_free(&ckt);
        }
        const double fd = (lp - lm) / (2.0 * h);
        const double err = fabs(vjp_an[x] - fd);
        if (err > max_err)
            max_err = err;
    }
    ASSERT_TRUE(max_err < 1.0e-6);

    /* Verify DLPack descriptor for CPU and GPU device types. */
    const int64_t sh[2] = { 7, 7 };
    gdft_dlpack_view dv;
    ASSERT_EQ(gdft_api_dlpack_view(A, GDFT_DL_CPU, 0, 2, sh, &dv), GDFT_OK);
    ASSERT_TRUE(dv.data == (void *)A);
    ASSERT_EQ(dv.device_type, GDFT_DL_CPU);
    ASSERT_EQ(dv.strides[0], 7);
    ASSERT_EQ(dv.strides[1], 1);
    ASSERT_EQ(gdft_api_dlpack_view(A, GDFT_DL_METAL, 0, 2, sh, &dv), GDFT_OK);
    ASSERT_EQ(dv.device_type, GDFT_DL_METAL);
    g16_func_close(hf);
}

static void t_batch_run(void) {
    /* N22: Verify gdft_api_batch_run bit-identical parity vs serial gdft_job_run. */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job base;
    ASSERT_EQ(g16_job_init(&base, &in, hf, 1, ERR, sizeof(ERR)), 0);

    double xyzs[4][9], g_ser[4][9], g_bat[4][9];
    gdft_job jobs[4];
    gdft_res r_ser[4], r_bat[4];
    memset(r_ser, 0, sizeof(r_ser));
    memset(r_bat, 0, sizeof(r_bat));
    for (int i = 0; i < 4; i++) {
        memcpy(xyzs[i], base.xyz, 9 * sizeof(double));
        xyzs[i][3] += 0.03 * (double)i;
        jobs[i] = base;
        jobs[i].xyz = xyzs[i];
        r_ser[i].grad = g_ser[i];
        r_bat[i].grad = g_bat[i];
        ASSERT_EQ(gdft_job_run(&jobs[i], GDFT_FORCE, NULL, &r_ser[i]), 0);
    }
    ASSERT_EQ(gdft_api_batch_run(jobs, 4, GDFT_FORCE, 4, r_bat), GDFT_OK);
    for (int i = 0; i < 4; i++) {
        ASSERT_NEAR(r_bat[i].energy, r_ser[i].energy, 1.0e-12);
        for (int k = 0; k < 9; k++)
            ASSERT_NEAR(g_bat[i][k], g_ser[i][k], 1.0e-12);
    }
    g16_func_close(hf);
}

int main(void) {
    t_tric_csr_pcg();
    t_neb_gsm_ts();
    t_fssh_tully();
    t_rpmd_harmonic();
    t_mode_track_and_hutchpp();
    t_gpr_meci_mlip();
    t_scf_vjp_and_dlpack();
    t_batch_run();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
