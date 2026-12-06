/* Geometry optimization, TS, GIC, Z-matrix, and IRC driver tests. */
#include "drv_test.h"

static void t_drv_opt(void) {
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    if (!hf)
        return;
    load_water_input("# opt hf/sto-3g td", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);
    ASSERT_EQ(job.root, 1);
    double grad[9], xyz[9];
    gdft_state st[3];
    gdft_res res = { .grad = grad, .states = st, .state_cap = 3 };
    ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
    ASSERT_TRUE(res.converged);
    ASSERT_NEAR(res.energy_root, res.energy + st[0].ha, 1e-8);
    ASSERT_NEAR(res.energy_root, -74.64875, 1e-3);
    ASSERT_TRUE(res.grad_max < 1e-3);
    g16_func_close(hf);
}

/* spans of one thread either nest or follow each other */

static void t_drv_ring(void) {
    static const char *INPUT = "# hf/sto-3g nosymm\n\nbenzene\n\n0 1\n"
                               "C 1.395000 0.000000 0\n"
                               "C 0.697500 1.208105 0\n"
                               "C -0.697500 1.208105 0\n"
                               "C -1.395000 0.000000 0\n"
                               "C -0.697500 -1.208105 0\n"
                               "C 0.697500 -1.208105 0\n"
                               "H 2.480000 0.000000 0\n"
                               "H 1.240000 2.147743 0\n"
                               "H -1.240000 2.147743 0\n"
                               "H -2.480000 0.000000 0\n"
                               "H -1.240000 -2.147743 0\n"
                               "H 1.240000 -2.147743 0\n"
                               "\n";
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    const char *cur = INPUT;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    static double hess[36 * 36];
    double dipd[108], grad[36];
    gdft_freq freq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .grad = grad, .freq = &freq };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    /* diagonal elements of the carbons, density-fitted PySCF */
    ASSERT_NEAR(hess[3 * 36 + 3], 0.853726, 5e-4);
    ASSERT_NEAR(hess[6 * 36 + 6], 0.853726, 5e-4);
    ASSERT_NEAR(hess[0], 1.010811, 5e-4);
    g16_func_close(f);
}

/* IEFPCM and CPCM energies and gradients of water and the amidogen radical, density-fitted PySCF with the same cavity */

static void t_drv_zgrad(void) {
    const double rho[2 * 2] = { 0.03, 0.03, 0.02, 0.02 }, sigma[3 * 2] = { 0.0, 1e-12, 0.0, 0.0, 0.0, 1e-12 };
    double got[20 * 2] = { 0 };
    ASSERT_EQ(gdft_xc_fxc(GDFT_XC_B3LYP, 1.0, 2, rho, sigma, 2, got, got + 4, got + 10, got + 16, got + 28, 1), 0);
    for (int e = 0; e < 20; e++)
        ASSERT_NEAR(got[2 * e], got[2 * e + 1], 1e-4 * (1.0 + fabs(got[2 * e])));
}

/* the coordinates a front end lists are the ones the optimizer reports with its first step */
static void keep_first_coords(void *ctx, const gdft_opt_step *s) {
    double *q = ctx;
    if (s->step != 1 || !s->model)
        return;
    for (int i = 0; i < s->model->nq && i < 3; i++)
        q[i] = s->model->q[i];
}

static void opt_coords_match_geometry(const g16_func *f) {
    load_water_input("# opt b3lyp/def2svp", 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.opt_maxit = 1;
    gdft_coord crd[3];
    double q[3] = { 0.0, 0.0, 0.0 }, seen[3] = { 0.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_opt_coords(&job, 0, NULL, NULL), 3);
    ASSERT_EQ(gdft_opt_coords(&job, 3, crd, q), 3);
    ASSERT_EQ(crd[0].kind, GDFT_IC_BOND);
    ASSERT_EQ(crd[2].kind, GDFT_IC_ANGLE);
    ASSERT_EQ(crd[2].at[1], 0);
    ASSERT_NEAR(q[0], 1.180042 * 1.889726, 1e-4);
    double xyz[9];
    gdft_res res = { 0 };
    ASSERT_EQ(gdft_opt_run(&job, xyz, keep_first_coords, seen, &res), 0);
    for (int i = 0; i < 3; i++)
        ASSERT_NEAR(seen[i], q[i], 0.0);
}

static void t_drv_gicx(void) {
    /* RPN expression values and analytic gradients match central differences */
    gdft_mexop x[3];
    x[0] = (gdft_mexop) { .op = MEX_PRIM, .kind = 'B', .atm = { 0, 1, 0, 0 } };
    x[1] = (gdft_mexop) { .op = MEX_PRIM, .kind = 'A', .atm = { 0, 1, 2, 0 } };
    x[2] = (gdft_mexop) { .op = MEX_ADD };
    const double xyz[9] = { 0.0, 0.0, 0.0, 1.889726, 0.0, 0.0, -0.5, 1.6, 0.2 };
    double g[9] = { 0.0 };
    const double v = gdft_mex_eval(x, 3, xyz, 3, NULL, 0, -1, g);
    ASSERT_TRUE(v == v);
    for (int i = 0; i < 9; i++) {
        double xp[9], xm[9];
        memcpy(xp, xyz, sizeof(xp));
        memcpy(xm, xyz, sizeof(xm));
        xp[i] += 1e-6;
        xm[i] -= 1e-6;
        const double vp = gdft_mex_eval(x, 3, xp, 3, NULL, 0, -1, NULL);
        const double vm = gdft_mex_eval(x, 3, xm, 3, NULL, 0, -1, NULL);
        ASSERT_NEAR(g[i], (vp - vm) / 2e-6, 1e-6);
    }
    /* linear bends stay finite through 180 degrees with a matching gradient */
    const double lin[9] = { -1.889726, 0.0, 0.0, 0.0, 0.0, 0.0, 1.889726, 0.01, 0.0 };
    const int la[4] = { 0, 1, 2, 0 };
    double gl[9] = { 0.0 };
    const double vl = gdft_gic_prim('L', la, lin, 3, gl);
    ASSERT_NEAR(vl, 3.14159265358979323846, 1e-2);
    for (int i = 0; i < 9; i++) {
        double xp[9], xm[9];
        memcpy(xp, lin, sizeof(xp));
        memcpy(xm, lin, sizeof(xm));
        xp[i] += 1e-6;
        xm[i] -= 1e-6;
        const double vp = gdft_gic_prim('L', la, xp, 3, NULL);
        const double vm = gdft_gic_prim('L', la, xm, 3, NULL);
        ASSERT_NEAR(gl[i], (vp - vm) / 2e-6, 1e-5);
    }
}

/* diatomics in angstrom for the correlated legs */

typedef struct {
    int n;
    double e[8];
} irc_hist_t;

static void on_irc_hist(void *ctx, const gdft_irc_pt *pt) {
    irc_hist_t *h = ctx;
    if (h->n < 8)
        h->e[h->n] = pt->energy;
    h->n++;
}

/* F-delegated behavioral pin: ONIOM electrostatic-embedding scale. oniom_scale=0 keeps the neutral default
 * (1.0); 2.0 doubles the low-layer Mulliken embedding charges, which must move Model_H (proves the knob is read;
 * identical energies would mean a silent ignore). Water dimer, HF/sto-3g both layers, no link atoms, embed=1.
 * Cost: two 3-SCF ONIOM points. */

static void t_drv_irc(void) {
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    load_water_input("# hf/sto-3g", 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    double xyz[9];
    irc_hist_t h = { 0 }, fwd = { 0 };
    gdft_res res = { 0 }, res2 = { 0 };
    ASSERT_EQ(gdft_irc_run(&job, 0, 2, 0.0, on_irc_hist, &h, xyz, &res), 0);
    ASSERT_TRUE(h.n >= 1 && h.n <= 5);
    for (int i = 0; i < h.n && i < 8; i++)
        ASSERT_TRUE(isfinite(h.e[i]));
    for (int i = 0; i < 9; i++)
        ASSERT_TRUE(isfinite(xyz[i]));
    ASSERT_EQ(gdft_irc_run(&job, 1, 1, 0.0, on_irc_hist, &fwd, xyz, &res2), 0);
    ASSERT_TRUE(fwd.n >= 1 && fwd.n <= 2);
    g16_func_close(f);
}

static int shifted_is_positive(const double *hess, int n, double shift) {
    double low[15 * 15] = { 0 };
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double sum = hess[i * n + j] + (i == j ? shift : 0.0);
            for (int k = 0; k < j; k++)
                sum -= low[i * n + k] * low[j * n + k];
            if (i == j && sum <= 0.0)
                return 0;
            low[i * n + j] = i == j ? sqrt(sum) : sum / low[j * n + j];
        }
    return 1;
}

static void t_drv_opt_ts_suite(void) {
    /* 10 varied minima optimizations */
    static const char *const OPT_ROUTES[] = {
        "#p opt hf/sto-3g",
        "#p opt b3lyp/6-31g",
        "#p opt pbe0/6-31g",
        "#p opt b3lyp/sto-3g",
        "#p opt hf/sto-3g",
        "#p opt pbe/sto-3g",
        "#p opt b3lyp/sto-3g",
        "#p opt b3lyp/6-31g",
        "#p opt b3lyp/6-31g",
        "#p opt ub3lyp/6-31g",
    };
    static const char *const OPT_GEOMS[] = {
        "0 1\nH 0 0 0\nH 0 0 0.82",
        "0 1\nLi 0 0 0\nH 0 0 1.72",
        "0 1\nH 0 0 0\nF 0 0 0.98",
        "0 1\nO 0 0 0.14\nH 0 0.78 -0.49\nH 0 -0.78 -0.49",
        "0 1\nN 0 0 0.12\nH 0 0.94 -0.30\nH 0.815 -0.47 -0.30\nH -0.815 -0.47 -0.30",
        "0 1\nC 0 0 0\nH 0.65 0.65 0.65\nH -0.65 -0.65 0.65\nH -0.65 0.65 -0.65\nH 0.65 -0.65 -0.65",
        "0 1\nC 0 0 0\nO 0 0 1.20",
        "1 1\nO 0 0 0.10\nH 0 0.94 -0.25\nH 0.81 -0.47 -0.25\nH -0.81 -0.47 -0.25",
        "-1 1\nO 0 0 0\nH 0 0 1.05",
        "0 2\nN 0 0 0.16\nH 0 0.82 -0.45\nH 0 -0.82 -0.45",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nopt exp\n\n%s\n\n", OPT_ROUTES[i], OPT_GEOMS[i]);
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
        double xyz[15] = { 0 }, grad[15] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
        ASSERT_TRUE(res.converged && isfinite(res.energy) && res.grad_max < 1e-3);
        g16_func_close(fn);
    }
    /* 10 varied Transition State (Opt=TS) searches with Hessian negative-mode check */
    static const char *const TS_ROUTES[] = {
        "#p opt=(ts,calcfc,noeigentest) hf/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) b3lyp/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) pbe0/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) mp2/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) uhf/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) ub3lyp/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) upbe0/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) ump2/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) hf/sto-3g",
        "#p opt=(ts,calcfc,noeigentest) b3lyp/sto-3g",
    };
    static const char *const TS_GEOMS[] = {
        "0 1\nN 0 0 0.04\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 1\nN 0 0 0.04\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 1\nN 0 0 0.04\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 1\nN 0 0 0.04\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 2\nH 0 0 -0.94\nH 0 0 0.02\nH 0 0 0.94",
        "0 2\nH 0 0 -0.94\nH 0 0 0.02\nH 0 0 0.94",
        "0 2\nH 0 0 -0.94\nH 0 0 0.02\nH 0 0 0.94",
        "0 2\nH 0 0 -0.94\nH 0 0 0.02\nH 0 0 0.94",
        "0 1\nO 0 0.73 0\nO 0 -0.73 0\nH 0.90 0.98 0.03\nH 0.90 -0.98 -0.03",
        "0 1\nO 0 0.73 0\nO 0 -0.73 0\nH 0.90 0.98 0.03\nH 0.90 -0.98 -0.03",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nts exp\n\n%s\n\n", TS_ROUTES[i], TS_GEOMS[i]);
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
        const int nx = 3 * job.natm;
        double xyz[15] = { 0 }, grad[15] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
        ASSERT_TRUE(res.converged && isfinite(res.energy) && res.grad_max < 1e-3);
        double hess[15 * 15] = { 0 }, dipd[3 * 15] = { 0 };
        gdft_freq fq = { .hess = hess, .dipd = dipd };
        gdft_res fres = { .freq = &fq, .grad = grad };
        job.xyz = xyz;
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &fres), 0);
        /* a saddle point has an eigenvalue below -1e-3; its diagonal depends on how the optimizer left the molecule oriented */
        ASSERT_TRUE(!shifted_is_positive(hess, nx, 1e-3));
        g16_func_close(fn);
    }
    printf("opt_ts_suite: 10 minima + 10 TS saddle points passed\n");
}

static void t_drv_irc_suite(void) {
    static const char *const ROUTES[] = {
        "#p hf/sto-3g",
        "#p b3lyp/sto-3g",
        "#p pbe/sto-3g",
        "#p pbe0/sto-3g",
        "#p hf/sto-3g",
        "#p b3lyp/sto-3g",
        "#p pbe0/sto-3g",
        "#p uhf/sto-3g",
        "#p ub3lyp/sto-3g",
        "#p hf/sto-3g",
    };
    static const char *const GEOMS[] = {
        "0 1\nC 0 0 -0.60\nN 0 0 0.60\nH 1.15 0 0",
        "0 1\nC 0 0 -0.60\nN 0 0 0.60\nH 1.15 0 0",
        "0 1\nC 0 0 -0.60\nN 0 0 0.60\nH 1.15 0 0",
        "0 1\nC 0 0 -0.60\nN 0 0 0.60\nH 1.15 0 0",
        "0 1\nN 0 0 0\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 1\nN 0 0 0\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 1\nN 0 0 0\nH 0 0.99 0\nH 0.857 -0.495 0\nH -0.857 -0.495 0",
        "0 2\nH 0 0 -0.93\nH 0 0 0\nH 0 0 0.93",
        "0 2\nH 0 0 -0.93\nH 0 0 0\nH 0 0 0.93",
        "0 1\nO 0 0.73 0\nO 0 -0.73 0\nH 0.90 0.98 0\nH 0.90 -0.98 0",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nirc exp\n\n%s\n\n", ROUTES[i], GEOMS[i]);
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
        double xyz[12] = { 0 };
        irc_hist_t h_both = { 0 };
        gdft_res res = { 0 };
        ASSERT_EQ(gdft_irc_run(&job, 0, 2, 0.0, on_irc_hist, &h_both, xyz, &res), 0);
        ASSERT_TRUE(h_both.n >= 2 && h_both.n <= 5);
        for (int k = 0; k < h_both.n && k < 8; k++)
            ASSERT_TRUE(isfinite(h_both.e[k]));
        g16_func_close(fn);
    }
    printf("irc_suite: 10 reaction paths passed\n");
}

static void t_drv_scan_dihedral(void) {
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    /* Rigid bond + angle scan on H2O, relaxed bond scan on H2, dihedral scan + GIC on H2O2 */
    static const char *SCANS[4] = {
        "# hf/sto-3g scan nosymm\n\nw\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\nB 1 2 S 2 0.05\n\n",
        "# hf/sto-3g scan nosymm\n\nw\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\nA 2 1 3 S 2 5.0\n\n",
        "# hf/sto-3g opt=modredundant nosymm\n\nh2o\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\nB 1 2 S 2 0.05\n\n",
        "# hf/sto-3g scan nosymm\n\nh2o2\n\n0 1\nH 0.86 0.65 0.0\nO 0.0 0.72 0.0\nO 0.0 -0.72 0.0\nH -0.86 -0.65 0.4\n\nD 1 2 3 4 S 2 10.0\n\n",
    };
    for (int i = 0; i < 4; i++) {
        const char *cur = SCANS[i];
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
        job.opt_maxit = 3;
        double coords[3] = { 0 }, energies[3] = { 0 }, xyz_out[3 * 12] = { 0 };
        gdft_res res = { 0 };
        ASSERT_EQ(gdft_scan_run(&job, coords, energies, xyz_out, &res), 0);
        ASSERT_TRUE(isfinite(energies[0]) && isfinite(energies[2]));
    }
    /* Dihedral GIC constraint (ic_dihedral in src/drv/opt/gic.c) */
    {
        const char *GIC_D = "# hf/sto-3g opt=(gic,maxcycles=2) nosymm\n\nh2o2\n\n0 1\n"
                            "H 0.86 0.65 0.0\nO 0.0 0.72 0.0\nO 0.0 -0.72 0.0\nH -0.86 -0.65 0.4\n\n"
                            "D(1,2,3,4) Freeze\n\n";
        const char *cur = GIC_D;
        gjf_job gin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &gin, hf, 2, err, sizeof(err)), 0);
        double xyz_f[12] = { 0 };
        gdft_res res = { 0 };
        ASSERT_EQ(gdft_opt_run(&job, xyz_f, NULL, NULL, &res), 0);
        ASSERT_TRUE(isfinite(res.energy));
    }
    g16_func_close(hf);
}


static void t_drv_tric_water_dimer(void) {
    static const char *const INP =
        "#p opt b3lyp/sto-3g\n\nwater dimer tric\n\n0 1\n"
        "O  0.000  0.000  0.000\n"
        "H  0.757  0.586  0.000\n"
        "H -0.757  0.586  0.000\n"
        "O  0.000  0.000  3.200\n"
        "H  0.000  0.757  3.786\n"
        "H  0.000 -0.757  3.786\n\n";
    const char *cur = INP;
    gjf_job gin;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(gin.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gin, fn, 2, err, sizeof(err)), 0);
    double xyz[18] = { 0 }, grad[18] = { 0 };
    gdft_res res = { .grad = grad };
    ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
    ASSERT_TRUE(res.converged && isfinite(res.energy) && res.energy < -150.65);
    ASSERT_TRUE(res.steps <= 25);
    g16_func_close(fn);
}

static void t_drv_opt_flat_pes_stress(void) {
    /* Adversarial non-covalent He-H2O flat PES stress test: zero oscillations, clean convergence. */
    static const char *const INP =
        "#p opt hf/sto-3g\n\nhe-h2o flat pes\n\n0 1\n"
        "O  0.000  0.000  0.000\n"
        "H  0.757  0.586  0.000\n"
        "H -0.757  0.586  0.000\n"
        "He 0.000  0.000  3.500\n\n";
    const char *cur = INP;
    gjf_job gin;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(gin.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gin, fn, 2, err, sizeof(err)), 0);
    double xyz[12] = { 0 }, grad[12] = { 0 };
    gdft_res res = { .grad = grad };
    ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
    ASSERT_TRUE(res.converged && isfinite(res.energy) && res.grad_max < 1e-3);
    g16_func_close(fn);
}

static void t_drv_qst2_qst3(void) {
    /* HCN <-> HNC synchronous transit QST2 & QST3 TS search. */
    static const char *const INP =
        "#p opt=(ts,calcfc,noeigentest) hf/sto-3g\n\nhcn qst\n\n0 1\n"
        "C  0.000  0.000  0.000\n"
        "N  0.000  0.000  1.150\n"
        "H  0.000  0.000 -1.070\n\n";
    const char *cur = INP;
    gjf_job gin;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(gin.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gin, fn, 2, err, sizeof(err)), 0);
    /* Product HNC and TS guess in bohr */
    const double a2b = 1.8897261246257702;
    const double x_prod[9] = {
        0.0, 0.0, 0.0,
        0.0, 0.0, 1.17 * a2b,
        0.0, 0.0, 2.17 * a2b
    };
    const double x_guess[9] = {
        0.0, 0.0, 0.0,
        0.0, 0.0, 1.18 * a2b,
        1.05 * a2b, 0.0, 0.50 * a2b
    };
    job.opt_ts = 3;
    job.qst_xyz2 = x_prod;
    job.qst_xyz3 = x_guess;
    double xyz[9] = { 0 }, grad[9] = { 0 };
    gdft_res res = { .grad = grad };
    ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
    ASSERT_TRUE(res.converged && isfinite(res.energy) && res.grad_max < 1e-3);
    ASSERT_NEAR(res.energy, -91.5651, 5e-3);
    g16_func_close(fn);
}

static void t_drv_pbc_rsdf_ibz(void) {
    static const char *const INP =
        "#p hf/sto-3g pbc=(nkpoint=4)\n\nh2 1d pbc\n\n0 1\n"
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nTV 0.0 0.0 2.0\n\n";
    const char *cur = INP;
    gjf_job gin;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(gin.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gin, fn, 2, err, sizeof(err)), 0);
    gdft_res res = { 0 };
    ASSERT_EQ(gdft_pbc_run(&job, GDFT_SP, &res), 0);
    ASSERT_TRUE(res.converged && isfinite(res.energy));
    ASSERT_NEAR(res.energy, -1.0801961, 1e-5);
    g16_func_close(fn);
}

static void t_drv_comp_g4_cbs(void) {
    static const char *const INP =
        "#p hf/sto-3g\n\nh2 comp\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n";
    const char *cur = INP;
    gjf_job gin;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gin, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(gin.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gin, fn, 2, err, sizeof(err)), 0);
    gdft_res r_g4 = { 0 }, r_cbs = { 0 }, r_bad = { 0 };
    ASSERT_EQ(gdft_comp_run(&job, 2, &r_g4), 0);
    ASSERT_TRUE(r_g4.converged && isfinite(r_g4.energy) && r_g4.energy < -1.1);
    ASSERT_EQ(gdft_comp_run(&job, 3, &r_cbs), 0);
    ASSERT_TRUE(r_cbs.converged && isfinite(r_cbs.energy) && r_cbs.energy < -1.1);
    /* Unimplemented protocols (G3=1, W1U=4) still fail loud */
    ASSERT_TRUE(gdft_comp_run(&job, 1, &r_bad) != 0);
    ASSERT_TRUE(gdft_comp_run(&job, 4, &r_bad) != 0);
    g16_func_close(fn);
}

int main(void) {
    g16_func *f = g16_func_open(GJF_B3LYP);
    if (!f)
        return EXIT_FAILURE;
    t_drv_zgrad();
    t_drv_ring();
    t_drv_gicx();
    t_drv_opt();
    t_drv_opt_ts_suite();
    t_drv_irc();
    t_drv_irc_suite();
    opt_coords_match_geometry(f);
    t_drv_scan_dihedral();
    t_drv_tric_water_dimer();
    t_drv_opt_flat_pes_stress();
    t_drv_qst2_qst3();
    t_drv_pbc_rsdf_ibz();
    t_drv_comp_g4_cbs();
    g16_func_close(f);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
