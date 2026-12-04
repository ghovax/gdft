#pragma once
/* Shared helpers for focused driver tests under tests/drv/. */
#include "g16.h"
#include "gdft/gdft_pg.h"
#include "gdft/gdft_xc.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ANG 1.8897261246257702

static const double B3LYP_WATER = -76.358142840;
static const double HF_WATER = -75.960928765;
static const double ENERGY_TOL = 5e-6;
static const double REF_TOL = 1e-4;

static gjf_job in;
static char ERR[256];

typedef struct {
    const char *route;
    const char *geom;
    double expect_s2; /* < 0 to skip check */
} drv_sp_case;

static inline void load_water_input(const char *route, int distorted) {
    static const double NEAR[9] = { 0, 0, 0.1173, 0, 0.7572, -0.4692, 0, -0.7572, -0.4692 };
    static const double FAR[9] = { 0, 0, 0.20, 0, 0.95, -0.50, 0.10, -0.70, -0.60 };
    char text[1024];
    const double *r = distorted ? FAR : NEAR;
    snprintf(text, sizeof(text), "%s\n\nwater\n\n0 1\nO %f %f %f\nH %f %f %f\nH %f %f %f\n\n", route, r[0],
        r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]);
    const char *cur = text;
    char err[256];
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
}

static inline void load_diatomic_input(const char *route, const char *a, const char *b, double r, int charge) {
    char text[1024];
    snprintf(text, sizeof(text), "%s\n\ndiatomic\n\n%d 1\n%s 0 0 0\n%s 0 0 %f\n\n", route, charge, a, b, r);
    const char *cur = text;
    char err[256];
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
}

static inline void check_scf_ok(const gdft_res *res) { ASSERT_TRUE(res->scf_unconv == 0); }

static inline double run_sp_energy(const char *route, double z) {
    char text[256];
    snprintf(text, sizeof(text), "%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 %.10f\n\n", route, z);
    const char *cur = text;
    gjf_job j;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &j, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(j.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &j, fn, 2, err, sizeof(err)), 0);
    gdft_res res = { 0 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &res), 0);
    g16_func_close(fn);
    return res.energy;
}

static inline void check_hess_zz_run(const char *route, double z, double *h_zz, double *tr_out) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%s\n\ntest\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 %.10f\n\n", route, z);
    const char *cur = buf;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(in.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
    double hess[6 * 6], dipd[3 * 6], grad[6];
    gdft_freq freq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .freq = &freq, .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    double tr = 0.0;
    for (int i = 0; i < 6; i++) {
        ASSERT_TRUE(isfinite(hess[i * 6 + i]));
        tr += hess[i * 6 + i];
    }
    if (h_zz)
        *h_zz = hess[5 * 6 + 5];
    if (tr_out)
        *tr_out = tr;
    g16_func_close(fn);
}

static inline void check_mp2_hess_vs_fd(const char *route, const char *geom, int natm, int full, double tol) {
    const int nx = 3 * natm;
    char buf[1024];
    snprintf(buf, sizeof(buf), "#p freq %s\n\ntest\n\n%s\n\n", route, geom);
    const char *cur = buf;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(in.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
    if (full)
        job.nfrozen = 0;
    job.scf_err = 1e-6;
    double *hess = calloc((size_t)(nx * nx), sizeof(double));
    double *dipd = calloc((size_t)(3 * nx), sizeof(double));
    double *grad = calloc((size_t)nx, sizeof(double));
    double *hfd = calloc((size_t)(nx * nx), sizeof(double));
    double *xyz0 = malloc((size_t)nx * sizeof(double));
    ASSERT_TRUE(hess && dipd && grad && hfd && xyz0);
    memcpy(xyz0, job.xyz, (size_t)nx * sizeof(double));
    gdft_freq freq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .freq = &freq, .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    ASSERT_EQ(res.scf_unconv, 0);
    /* Translational invariance check */
    for (int k = 0; k < 3; k++) {
        double n2 = 0.0;
        for (int i = 0; i < nx; i++) {
            double s = 0.0;
            for (int j = k; j < nx; j += 3)
                s += hess[i * nx + j];
            n2 += s * s;
        }
        ASSERT_TRUE(sqrt(n2) < 1e-3);
    }
    /* Finite-difference of analytic MP2 gradient */
    const double h = 0.005;
    double *gp = malloc((size_t)nx * sizeof(double));
    double *gm = malloc((size_t)nx * sizeof(double));
    double *xyz = malloc((size_t)nx * sizeof(double));
    ASSERT_TRUE(gp && gm && xyz);
    memcpy(xyz, xyz0, (size_t)nx * sizeof(double));
    for (int j = 0; j < nx; j++) {
        gdft_job jp = job, jm = job;
        jp.xyz = xyz;
        jm.xyz = xyz;
        xyz[j] = xyz0[j] + h;
        gdft_res rp = { .grad = gp }, rm = { .grad = gm };
        ASSERT_EQ(gdft_job_run(&jp, GDFT_FORCE, NULL, &rp), 0);
        ASSERT_EQ(rp.scf_unconv, 0);
        xyz[j] = xyz0[j] - h;
        ASSERT_EQ(gdft_job_run(&jm, GDFT_FORCE, NULL, &rm), 0);
        ASSERT_EQ(rm.scf_unconv, 0);
        xyz[j] = xyz0[j];
        for (int i = 0; i < nx; i++)
            hfd[i * nx + j] = (gp[i] - gm[i]) / (2.0 * h);
    }
    free(xyz);
    double max_dh = 0.0;
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < nx; j++) {
            double df = fabs(hess[i * nx + j] - 0.5 * (hfd[i * nx + j] + hfd[j * nx + i]));
            if (df > max_dh)
                max_dh = df;
        }
    printf("hess_fd %-16s max|dH|=%.2e h00=(%.5f,%.5f) h03=(%.5f,%.5f)\n",
        route, max_dh, hess[0], hfd[0], hess[3], hfd[3]);
    fflush(stdout);
    ASSERT_TRUE(max_dh < tol);
    g16_func_close(fn);
    free(gp), free(gm), free(hess), free(dipd), free(grad), free(hfd), free(xyz0);
}
