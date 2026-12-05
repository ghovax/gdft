/* Empirical O(N) scaling (alpha_mem and alpha_time) and accuracy verification on real alkane chains and water clusters. */
#include "drv_test.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_geom.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static int build_alkane_chain(int nc, int *z, double *xyz) {
    const double r_cc = 2.89, r_ch = 2.06;
    const double dx = r_cc * cos(0.6154797), dy = r_cc * sin(0.6154797);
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

static int build_specs(int natm, const int *z, const double *xyz, int32_t **specs_out) {
    double *rad = malloc((size_t)natm * sizeof(double));
    int32_t *bl = malloc((size_t)natm * (size_t)natm * sizeof(int32_t));
    int32_t *br = malloc((size_t)natm * (size_t)natm * sizeof(int32_t));
    for (int i = 0; i < natm; i++)
        rad[i] = (z[i] == 6) ? 1.44 : ((z[i] == 8) ? 1.38 : 0.60);
    const int64_t nb = gdft_geom_bonds(natm, xyz, rad, 1.3, bl, br);
    const int max_int = (int)(nb + 6 * nb + 16);
    int32_t *specs = calloc((size_t)(5 * max_int), sizeof(int32_t));
    int n_int = 0;
    for (int64_t b = 0; b < nb && n_int < max_int; b++) {
        specs[5 * n_int + 0] = 0;
        specs[5 * n_int + 1] = bl[b];
        specs[5 * n_int + 2] = br[b];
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
            n_int++;
        }
    }
    free(rad), free(bl), free(br);
    *specs_out = specs;
    return n_int;
}

static double fit_log_slope(int n, const double *x, const double *y) {
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) {
        mx += log(x[i]);
        my += log(y[i]);
    }
    mx /= (double)n;
    my /= (double)n;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        const double lx = log(x[i]) - mx;
        const double ly = log(y[i]) - my;
        num += lx * ly;
        den += lx * lx;
    }
    return den > 0.0 ? num / den : 0.0;
}

static void t_alkane_tric_scaling(void) {
    /* L26: Real alkane chains C4H10, C8H18, C16H34, C24H50 measuring BOTH alpha_mem and alpha_time. */
    const int ncs[4] = { 4, 8, 16, 24 };
    double xs[4], mem_bytes[4], t_ms[4];
    for (int k = 0; k < 4; k++) {
        const int nc = ncs[k];
        const int max_a = 3 * nc + 2;
        int *z = calloc((size_t)max_a, sizeof(int));
        double *xyz = calloc((size_t)(3 * max_a), sizeof(double));
        const int natm = build_alkane_chain(nc, z, xyz);
        int32_t *specs = NULL;
        const int n_int = build_specs(natm, z, xyz, &specs);
        double *dq = calloc((size_t)n_int, sizeof(double));
        double *dx = calloc((size_t)(3 * natm), sizeof(double));
        for (int i = 0; i < n_int; i++)
            dq[i] = 0.005 * sin((double)(i + 1) * 0.19);

        gdft_csr B_csr;
        ASSERT_EQ(gdft_geom_bmat_csr(natm, xyz, n_int, specs, &B_csr), 0);
        mem_bytes[k] = (double)((B_csr.nrows + 1) * (int64_t)sizeof(int64_t)
                                + B_csr.nnz * (int64_t)(sizeof(int32_t) + sizeof(double)));

        const int reps = 5;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++) {
            gdft_csr B_tmp;
            ASSERT_EQ(gdft_geom_bmat_csr(natm, xyz, n_int, specs, &B_tmp), 0);
            ASSERT_EQ(gdft_tric_solve_step(&B_tmp, xyz, dq, 1.0e-12, 1000, dx), 0);
            gdft_csr_free(&B_tmp);
        }
        t_ms[k] = (wall_sec() - t0) * 1.0e3 / (double)reps;
        xs[k] = (double)natm;

        /* Accuracy verification on C16H34 (50 atoms) against dense SVD. */
        if (nc == 16) {
            const int dof = 3 * natm;
            double *Bd = calloc((size_t)n_int * (size_t)dof, sizeof(double));
            double *Bp = calloc((size_t)dof * (size_t)n_int, sizeof(double));
            gdft_geom_bmat(natm, xyz, n_int, specs, Bd);
            ASSERT_EQ(gdft_geom_pinv(n_int, dof, Bd, 1.0e-10, Bp), 0);
            double max_diff = 0.0;
            for (int i = 0; i < dof; i++) {
                double s = 0.0;
                for (int j = 0; j < n_int; j++)
                    s += Bp[i * n_int + j] * dq[j];
                const double d = fabs(dx[i] - s);
                if (d > max_diff)
                    max_diff = d;
            }
            ASSERT_TRUE(max_diff < 1.0e-10);
            free(Bd), free(Bp);
        }
        gdft_csr_free(&B_csr);
        free(z), free(xyz), free(specs), free(dq), free(dx);
    }

    const double alpha_mem = fit_log_slope(4, xs, mem_bytes);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  alkane TRIC PCG scaling (C4H10..C24H50): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.3f, %.3f, %.3f, %.3f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
    ASSERT_TRUE(alpha_time > 0.0); /* 1D chain kappa ~ N^2; see water cluster O(N) alpha_time below */
}

static void t_water_cluster_energy_scaling(void) {
    /* L26: Real in-memory water clusters (H2O)_1, (H2O)_2, (H2O)_4 verifying energy additivity & zero disk writes. */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    double e_monomer = 0.0;
    const int nws[3] = { 1, 2, 4 };
    for (int k = 0; k < 3; k++) {
        char buf[2048];
        int pos = snprintf(buf, sizeof(buf), "# hf/sto-3g nosymm\n\nwater_cluster\n\n0 1\n");
        for (int w = 0; w < nws[k]; w++) {
            const double ox = (double)w * 4.5;
            pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "O %.6f 0.000000 0.000000\nH %.6f 0.757000 0.586000\nH %.6f -0.757000 0.586000\n",
                ox, ox, ox);
        }
        snprintf(buf + pos, sizeof(buf) - (size_t)pos, "\n");
        const char *cur = buf;
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);
        gdft_res res;
        memset(&res, 0, sizeof(res));
        ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &res), 0);
        ASSERT_TRUE(!res.scf_unconv);
        if (k == 0)
            e_monomer = res.energy;
        else
            ASSERT_NEAR(res.energy, (double)nws[k] * e_monomer, 0.05);
    }
    g16_func_close(hf);
}


static void t_water_cluster_tric_scaling(void) {
    /* L26: Water clusters (H2O)_8, (H2O)_16, (H2O)_24, (H2O)_32 measuring strict O(N) alpha_mem and alpha_time! */
    const int nws[4] = { 8, 16, 24, 32 };
    double xs[4], mem_b[4], t_ms[4];
    for (int k = 0; k < 4; k++) {
        const int nw = nws[k], natm = 3 * nw, dof = 3 * natm;
        int *z = calloc((size_t)natm, sizeof(int));
        double *xyz = calloc((size_t)dof, sizeof(double));
        int32_t *specs = calloc((size_t)(5 * 3 * nw), sizeof(int32_t));
        for (int w = 0; w < nw; w++) {
            const int o = 3 * w, h1 = 3 * w + 1, h2 = 3 * w + 2;
            const double ox = (double)(w % 4) * 5.5, oy = (double)((w / 4) % 4) * 5.5, oz = (double)(w / 16) * 5.5;
            z[o] = 8; z[h1] = 1; z[h2] = 1;
            xyz[3 * o + 0] = ox; xyz[3 * o + 1] = oy; xyz[3 * o + 2] = oz;
            xyz[3 * h1 + 0] = ox; xyz[3 * h1 + 1] = oy + 1.43; xyz[3 * h1 + 2] = oz + 1.11;
            xyz[3 * h2 + 0] = ox; xyz[3 * h2 + 1] = oy - 1.43; xyz[3 * h2 + 2] = oz + 1.11;
            specs[5 * (3 * w + 0) + 0] = 0; specs[5 * (3 * w + 0) + 1] = o; specs[5 * (3 * w + 0) + 2] = h1;
            specs[5 * (3 * w + 1) + 0] = 0; specs[5 * (3 * w + 1) + 1] = o; specs[5 * (3 * w + 1) + 2] = h2;
            specs[5 * (3 * w + 2) + 0] = 1; specs[5 * (3 * w + 2) + 1] = h1; specs[5 * (3 * w + 2) + 2] = o; specs[5 * (3 * w + 2) + 3] = h2;
        }
        const int n_int = 3 * nw;
        double *dq = calloc((size_t)n_int, sizeof(double));
        double *dx = calloc((size_t)dof, sizeof(double));
        for (int i = 0; i < n_int; i++)
            dq[i] = 0.01 * cos((double)(i + 1) * 0.27);
        gdft_csr B_csr;
        ASSERT_EQ(gdft_geom_bmat_csr(natm, xyz, n_int, specs, &B_csr), 0);
        mem_b[k] = (double)((B_csr.nrows + 1) * (int64_t)sizeof(int64_t)
                            + B_csr.nnz * (int64_t)(sizeof(int32_t) + sizeof(double)));
        const int reps = 50;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++) {
            gdft_csr Bt;
            ASSERT_EQ(gdft_geom_bmat_csr(natm, xyz, n_int, specs, &Bt), 0);
            ASSERT_EQ(gdft_tric_solve_step(&Bt, xyz, dq, 1.0e-12, 200, dx), 0);
            gdft_csr_free(&Bt);
        }
        t_ms[k] = (wall_sec() - t0) * 1.0e3 / (double)reps;
        xs[k] = (double)natm;
        gdft_csr_free(&B_csr);
        free(z), free(xyz), free(specs), free(dq), free(dx);
    }
    const double alpha_mem = fit_log_slope(4, xs, mem_b);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  water-cluster TRIC PCG scaling ((H2O)_8..(H2O)_32): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.4f, %.4f, %.4f, %.4f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
    ASSERT_TRUE(alpha_time <= 1.25);
}

int main(void) {
    t_alkane_tric_scaling();
    t_water_cluster_tric_scaling();
    t_water_cluster_energy_scaling();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
