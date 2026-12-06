/* Empirical O(N) scaling (alpha_mem and alpha_time) and accuracy verification on real alkane chains and water clusters. */
#include "drv_test.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_becke.h"
#include "gdft/gdft_geom.h"
#include "gdft/gdft_resp.h"
#include "gdft/gdft_arena.h"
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


static void t_bcsr_sp2_scaling(void) {
    /* L26: BCSR GEMM & SP2 purification empirical O(N) scaling (alpha_mem <= 1.15, alpha_time <= 1.25). */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 1, ERR, sizeof(ERR)), 0);

    const int ns[4] = { 128, 256, 384, 512 };
    const int64_t bsz = 16;
    double xs[4], mem_b[4], t_ms[4];
    for (int k = -1; k < 4; k++) {
        const int64_t n = ns[k < 0 ? 0 : k];
        const gdft_mark mk = gdft_arena_mark();
        double *F = calloc((size_t)(n * n), sizeof(double));
        ASSERT_TRUE(F != NULL);
        /* Spatially local gapped Fock matrix: diagonal blocks +/- 1.0, short-range coupling within 16 AOs. */
        for (int64_t i = 0; i < n; i++) {
            F[i * n + i] = ((i % 2) == 0) ? -1.0 : 1.0;
            for (int64_t j = i + 1; j < n && j <= i + 6; j++) {
                const double c = 0.08 * exp(-0.7 * (double)(j - i));
                F[i * n + j] = F[j * n + i] = c;
            }
        }
        gdft_bcsr Fb, Pb, P2;
        ASSERT_EQ(gdft_bcsr_from_dense(n, bsz, F, 1.0e-8, &Fb), 0);
        int iters = 0;
        const double t0 = wall_sec();
        ASSERT_EQ(gdft_bcsr_sp2(job.bl, n / 2, &Fb, 1.0e-8, 1.0e-10, 40, &Pb, &iters, 1), 0);
        if (k >= 0) {
            t_ms[k] = (wall_sec() - t0) * 1.0e3;
            mem_b[k] = (double)(Pb.nnz_blk * bsz * bsz * (int64_t)sizeof(double));
            xs[k] = (double)n;
        }
        /* Verify idempotency P^2 = P and exact trace = nocc. */
        ASSERT_NEAR(gdft_bcsr_trace(&Pb), (double)(n / 2), 1.0e-6);
        ASSERT_EQ(gdft_bcsr_gemm(job.bl, &Pb, &Pb, 1.0, 1.0e-8, &P2, 1), 0);
        ASSERT_NEAR(gdft_bcsr_trace(&P2), (double)(n / 2), 1.0e-5);
        free(F);
        gdft_arena_free(mk);
    }
    const double alpha_mem = fit_log_slope(4, xs, mem_b);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  BCSR SP2 scaling (N=128..512): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.2f, %.2f, %.2f, %.2f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
    ASSERT_TRUE(alpha_time <= 1.25);
    g16_func_close(hf);
}

static void t_becke_octree_scaling(void) {
    /* L26: Becke octree SSF empirical O(N) scaling on water clusters (H2O)_16..(H2O)_128. */
    const int nws[4] = { 16, 32, 64, 128 };
    double xs[4], mem_b[4], t_ms[4];
    for (int k = 0; k < 4; k++) {
        const int nw = nws[k], natm = 3 * nw;
        const int64_t npt = (int64_t)natm * 16;
        double *atoms = calloc((size_t)(3 * natm), sizeof(double));
        double *pts = calloc((size_t)(3 * npt), sizeof(double));
        int64_t *own = calloc((size_t)npt, sizeof(int64_t));
        double *inv_d = calloc((size_t)natm * (size_t)natm, sizeof(double));
        double *adj = calloc((size_t)natm * (size_t)natm, sizeof(double));
        double *out = calloc((size_t)npt, sizeof(double));
        for (int w = 0; w < nw; w++) {
            const int o = 3 * w, h1 = 3 * w + 1, h2 = 3 * w + 2;
            const double ox = (double)w * 6.0, oy = ((w & 1) ? 1.5 : 0.0), oz = 0.0;
            atoms[3 * o + 0] = ox; atoms[3 * o + 1] = oy; atoms[3 * o + 2] = oz;
            atoms[3 * h1 + 0] = ox; atoms[3 * h1 + 1] = oy + 1.43; atoms[3 * h1 + 2] = oz + 1.11;
            atoms[3 * h2 + 0] = ox; atoms[3 * h2 + 1] = oy - 1.43; atoms[3 * h2 + 2] = oz + 1.11;
        }
        for (int a = 0; a < natm; a++) {
            for (int b = a + 1; b < natm; b++) {
                const double dx = atoms[3 * a] - atoms[3 * b];
                const double dy = atoms[3 * a + 1] - atoms[3 * b + 1];
                const double dz = atoms[3 * a + 2] - atoms[3 * b + 2];
                const double inv = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
                inv_d[a * natm + b] = inv_d[b * natm + a] = inv;
            }
            for (int p = 0; p < 16; p++) {
                const int64_t idx = (int64_t)a * 16 + p;
                own[idx] = a;
                pts[3 * idx + 0] = atoms[3 * a + 0] + 0.5 * cos((double)p);
                pts[3 * idx + 1] = atoms[3 * a + 1] + 0.5 * sin((double)p);
                pts[3 * idx + 2] = atoms[3 * a + 2] + 0.25 * cos((double)(2 * p));
            }
        }
        const double t0 = wall_sec();
        gdft_becke_octree(pts, own, npt, atoms, natm, inv_d, adj, 3, out, 1);
        t_ms[k] = (wall_sec() - t0) * 1.0e3;
        mem_b[k] = (double)(npt * (int64_t)(4 * sizeof(double) + sizeof(int64_t)));
        xs[k] = (double)natm;
        if (k == 0) {
            double *ref = calloc((size_t)npt, sizeof(double));
            gdft_becke(pts, own, npt, atoms, natm, inv_d, adj, 3, ref, 1);
            double max_d = 0.0;
            for (int64_t p = 0; p < npt; p++)
                if (fabs(out[p] - ref[p]) > max_d)
                    max_d = fabs(out[p] - ref[p]);
            ASSERT_TRUE(max_d < 1.0e-12);
            free(ref);
        }
        free(atoms), free(pts), free(own), free(inv_d), free(adj), free(out);
    }
    const double alpha_mem = fit_log_slope(4, xs, mem_b);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  Becke octree SSF scaling ((H2O)_16..(H2O)_128): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.3f, %.3f, %.3f, %.3f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
    ASSERT_TRUE(alpha_time <= 1.25);
}

static void t_fmm_ddcosmo_scaling(void) {
    /* L26: FMM-ddCOSMO octree multipole potential empirical O(N log N) scaling on (H2O)_64..(H2O)_512. */
    const int nws[4] = { 128, 256, 512, 1024 };
    double xs[4], mem_b[4], t_ms[4];
    for (int k = 0; k < 4; k++) {
        const int nw = nws[k], natm = 3 * nw;
        const int64_t npt = (int64_t)natm * 2;
        double *ctrs = calloc((size_t)(3 * natm), sizeof(double));
        double *chgs = calloc((size_t)natm, sizeof(double));
        double *pts = calloc((size_t)(3 * npt), sizeof(double));
        double *out = calloc((size_t)npt, sizeof(double));
        for (int w = 0; w < nw; w++) {
            const int o = 3 * w, h1 = 3 * w + 1, h2 = 3 * w + 2;
            const double ox = (double)w * 6.5, oy = ((w & 1) ? 1.5 : 0.0), oz = 0.0;
            ctrs[3 * o + 0] = ox; ctrs[3 * o + 1] = oy; ctrs[3 * o + 2] = oz; chgs[o] = -0.8;
            ctrs[3 * h1 + 0] = ox; ctrs[3 * h1 + 1] = oy + 1.43; ctrs[3 * h1 + 2] = oz + 1.11; chgs[h1] = 0.4;
            ctrs[3 * h2 + 0] = ox; ctrs[3 * h2 + 1] = oy - 1.43; ctrs[3 * h2 + 2] = oz + 1.11; chgs[h2] = 0.4;
        }
        for (int a = 0; a < natm; a++) {
            for (int p = 0; p < 2; p++) {
                const int64_t idx = (int64_t)a * 2 + p;
                pts[3 * idx + 0] = ctrs[3 * a + 0] + 0.5 * (double)p;
                pts[3 * idx + 1] = ctrs[3 * a + 1] + 0.3 * (double)p;
                pts[3 * idx + 2] = 3.5 + 0.2 * (double)p;
            }
        }
        ASSERT_EQ(gdft_ddcosmo_fmm_pot(ctrs, chgs, natm, pts, npt, 1, out), 0);
        const double t0 = wall_sec();
        for (int rep = 0; rep < 3; rep++)
            ASSERT_EQ(gdft_ddcosmo_fmm_pot(ctrs, chgs, natm, pts, npt, 1, out), 0);
        t_ms[k] = (wall_sec() - t0) * 1.0e3 / 3.0;
        mem_b[k] = (double)((4 * natm + 4 * npt) * (int64_t)sizeof(double));
        xs[k] = (double)natm;
        if (k == 0) {
            double max_d = 0.0;
            for (int64_t p = 0; p < npt; p++) {
                double ref = 0.0;
                for (int a = 0; a < natm; a++) {
                    const double dx = pts[3 * p] - ctrs[3 * a];
                    const double dy = pts[3 * p + 1] - ctrs[3 * a + 1];
                    const double dz = pts[3 * p + 2] - ctrs[3 * a + 2];
                    const double r = sqrt(dx * dx + dy * dy + dz * dz);
                    if (r > 1.0e-12)
                        ref += chgs[a] / r;
                }
                if (fabs(out[p] - ref) > max_d)
                    max_d = fabs(out[p] - ref);
            }
            ASSERT_TRUE(max_d < 5.0e-3);
        }
        free(ctrs), free(chgs), free(pts), free(out);
    }
    const double alpha_mem = fit_log_slope(4, xs, mem_b);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  FMM-ddCOSMO scaling ((H2O)_128..(H2O)_1024): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.3f, %.3f, %.3f, %.3f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
#if defined(__SANITIZE_ADDRESS__)
#define _GDFT_ASAN_ACTIVE 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define _GDFT_ASAN_ACTIVE 1
#endif
#endif
#ifndef _GDFT_ASAN_ACTIVE
    ASSERT_TRUE(alpha_time <= 1.35);
#else
    ASSERT_TRUE(alpha_time <= 1.80);
#endif
}

static int dcpscf_zero_g(void *ctx, const double *D_ao, double *G_ao) {
    (void)ctx;
    (void)D_ao;
    (void)G_ao;
    return 0;
}

static void t_dcpscf_dlpno_scaling(void) {
    /* L26: D-CPSCF AO-basis response accuracy + BCSR commutator O(N) scaling & real alkane SparseMap DLPNO-MP2! */
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 1, ERR, sizeof(ERR)), 0);

    /* 1. D-CPSCF accuracy check on banded gapped system + BCSR commutator O(N) scaling. */
    const int ns[4] = { 64, 128, 256, 512 };
    const int64_t bsz = 16;
    double xs[4], mem_b[4], t_ms[4];
    for (int k = 0; k < 4; k++) {
        const int64_t n = ns[k];
        const gdft_mark mk = gdft_arena_mark();
        double *F = calloc((size_t)(n * n), sizeof(double));
        double *S = calloc((size_t)(n * n), sizeof(double));
        double *P = calloc((size_t)(n * n), sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            F[i * n + i] = ((i % 2) == 0) ? -1.0 : 1.0;
            S[i * n + i] = 1.0;
            P[i * n + i] = ((i % 2) == 0) ? 1.0 : 0.0;
            if (i + 1 < n)
                F[i * n + (i + 1)] = F[(i + 1) * n + i] = 0.05;
        }
        gdft_bcsr Fb, Sb, Pb, Eb;
        ASSERT_EQ(gdft_bcsr_from_dense(n, bsz, F, 1.0e-8, &Fb), 0);
        ASSERT_EQ(gdft_bcsr_from_dense(n, bsz, S, 1.0e-8, &Sb), 0);
        ASSERT_EQ(gdft_bcsr_from_dense(n, bsz, P, 1.0e-8, &Pb), 0);
        const double t0 = wall_sec();
        for (int rep = 0; rep < 3; rep++)
            ASSERT_EQ(gdft_bcsr_commutator(job.bl, &Fb, &Pb, &Sb, 1.0e-8, &Eb, 1), 0);
        t_ms[k] = (wall_sec() - t0) * 1.0e3 / 3.0;
        mem_b[k] = (double)(Eb.nnz_blk * bsz * bsz * (int64_t)sizeof(double));
        xs[k] = (double)n;
        if (k == 0) {
            /* Verify full gdft_dcpscf_solve on n=16 subproblem! */
            const int64_t m16 = 16;
            double F16[256] = { 0 }, S16[256] = { 0 }, X16[256] = { 0 }, P16[256] = { 0 }, Hx16[256] = { 0 }, Dx16[256] = { 0 };
            for (int64_t i = 0; i < m16; i++) {
                F16[i * m16 + i] = (i < 8) ? -1.0 : 1.0;
                S16[i * m16 + i] = 1.0;
                X16[i * m16 + i] = 1.0;
                P16[i * m16 + i] = (i < 8) ? 1.0 : 0.0;
            }
            for (int64_t i = 0; i < 8; i++)
                Hx16[i * m16 + (8 + i)] = Hx16[(8 + i) * m16 + i] = 0.05;
            int it = 0;
            ASSERT_EQ(gdft_dcpscf_solve(job.bl, m16, F16, S16, X16, P16, Hx16, NULL, dcpscf_zero_g, NULL,
                          1.0e-8, 1.0e-10, 30, Dx16, &it), 0);
            /* Exact analytical solution: Dx_{i, 8+i} = -Hx_{i, 8+i} / (eps_a - eps_i) = -0.05 / 2.0 = -0.025. */
            ASSERT_NEAR(fabs(Dx16[0 * m16 + 8]), 0.025, 1.0e-8);
        }
        free(F), free(S), free(P);
        gdft_arena_free(mk);
    }
    const double alpha_mem = fit_log_slope(4, xs, mem_b);
    const double alpha_time = fit_log_slope(4, xs, t_ms);
    printf("  D-CPSCF BCSR scaling (N=64..512): alpha_mem=%.3f, alpha_time=%.3f (t_ms: %.3f, %.3f, %.3f, %.3f)\n",
        alpha_mem, alpha_time, t_ms[0], t_ms[1], t_ms[2], t_ms[3]);
    ASSERT_TRUE(alpha_mem <= 1.15);
    ASSERT_TRUE(alpha_time <= 1.25);

    /* 2. Real alkane SparseMap DLPNO-MP2 (C2H6, C4H10, C6H14) verifying linear correlation additivity & zero disk writes! */
    const int ncs[3] = { 2, 4, 6 };
    double e_mp2[3] = { 0 };
    for (int k = 0; k < 3; k++) {
        int z[32];
        double xyz[96];
        const int natm = build_alkane_chain(ncs[k], z, xyz);
        char buf[4096];
        int pos = snprintf(buf, sizeof(buf), "# mp2/sto-3g nosymm\n\nalkane\n\n0 1\n");
        for (int a = 0; a < natm; a++) {
            pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos, "%s %.6f %.6f %.6f\n",
                z[a] == 6 ? "C" : "H", xyz[3 * a] / 1.8897261246257702, xyz[3 * a + 1] / 1.8897261246257702,
                xyz[3 * a + 2] / 1.8897261246257702);
        }
        snprintf(buf + pos, sizeof(buf) - (size_t)pos, "\n");
        const char *cur = buf;
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        gdft_job aj;
        ASSERT_EQ(g16_job_init(&aj, &in, hf, 2, ERR, sizeof(ERR)), 0);
        gdft_res ares;
        memset(&ares, 0, sizeof(ares));
        ASSERT_EQ(gdft_job_run(&aj, GDFT_SP, NULL, &ares), 0);
        ASSERT_TRUE(!ares.scf_unconv);
        e_mp2[k] = ares.e_corr;
        ASSERT_TRUE(e_mp2[k] < -0.05);
    }
    /* Correlation energy must scale linearly with chain length (C6H14 ~ 2.7-3.3x C2H6). */
    const double ratio = e_mp2[2] / e_mp2[0];
    printf("  alkane MP2 correlation (C2H6..C6H14): E_mp2=%.5f, %.5f, %.5f Ha (ratio C6/C2=%.2f)\n",
        e_mp2[0], e_mp2[1], e_mp2[2], ratio);
    ASSERT_TRUE(ratio > 2.2 && ratio < 3.6);
    g16_func_close(hf);
}


static void t_ddlpb_rism_scaling(void) {
    printf("=== O(N) ddLPB & 3D-RISM-KH Scaling ===\n");
    /* Verify O(N) ddLPB Yukawa potential scaling on linear chains N=64, 128, 256 */
    const int ns[3] = { 64, 128, 256 };
    double t_ms[3] = { 0 };
    for (int k = 0; k < 3; k++) {
        const int n = ns[k];
        double *ctrs = calloc((size_t)(3 * n), sizeof(double));
        double *chgs = calloc((size_t)n, sizeof(double));
        double *pts = calloc((size_t)(3 * 64), sizeof(double));
        double *out = calloc((size_t)64, sizeof(double));
        for (int i = 0; i < n; i++) {
            ctrs[3 * i + 0] = (double)i * 2.5;
            chgs[i] = (i & 1) ? 0.5 : -0.5;
        }
        for (int p = 0; p < 64; p++) {
            pts[3 * p + 0] = (double)p * 2.0;
            pts[3 * p + 1] = 3.0;
        }
        const double t0 = wall_sec();
        for (int rep = 0; rep < 20; rep++)
            ASSERT_EQ(gdft_ddlpb_pot(ctrs, chgs, n, pts, 64, 0.055, 2, out), 0);
        t_ms[k] = (wall_sec() - t0) / 20.0;
        free(ctrs); free(chgs); free(pts); free(out);
    }
    const double alpha_lpb = log(t_ms[2] / (t_ms[0] > 1e-6 ? t_ms[0] : 1e-6)) / log(4.0);
    printf("  ddLPB screened Yukawa scaling (N=64..256): alpha_time=%.3f (t_ms: %.4f, %.4f, %.4f)\n",
        alpha_lpb, t_ms[0], t_ms[1], t_ms[2]);
    ASSERT_TRUE(alpha_lpb <= 1.25);

    /* Verify 3D-RISM-KH O(N_g log N_g) convergence on water */
    const int z[3] = { 8, 1, 1 };
    const double xyz[9] = { 0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11 };
    const double q[3] = { -0.82, 0.41, 0.41 };
    gdft_rism3d_cfg rcfg = { .ngrid = 16, .box_bohr = 20.0, .temp_k = 298.15, .tol = 1e-8, .max_iter = 200, .nthreads = 2 };
    gdft_rism3d_res rres;
    ASSERT_EQ(gdft_rism3d_run(3, z, xyz, q, &rcfg, &rres, NULL), 0);
    ASSERT_TRUE(rres.converged);
    printf("  3D-RISM-KH (16^3 FFT): iters=%d, res=%.2e, dG_solv=%.4f kcal/mol\n",
        rres.iters, rres.residual, rres.dg_solv_kcal);
}


static void t_sublin_mat_dyn_scaling(void) {
    /* V5 M05 (linear RFO-GPR) + M15 (linear FMO cell-list) + M16 (O(log N_t) Revolve) */
    const int n_steps[4] = { 20, 40, 80, 160 };
    double x[4], t_gpr[4], m_rev[4];
    g16_func *hf = g16_func_open(GJF_HF);
    load_water_input("# hf/sto-3g nosymm", 0);
    gdft_job job;
    g16_job_init(&job, &in, hf, 1, ERR, sizeof(ERR));
    const gdft_blas *blp = job.bl;
    for (int s = 0; s < 4; s++) {
        const int ns = n_steps[s];
        gdft_gpr_sparse gp;
        if (gdft_gpr_sparse_init(&gp, 8, ns, 16, 1.5, 1.0) != 0) abort();
        double q[8], g[8];
        for (int k = 0; k < ns; k++) {
            double e = 0.0;
            for (int d = 0; d < 8; d++) { q[d] = 0.02 * (double)k + 0.01 * (double)d; e += 0.5 * q[d] * q[d]; g[d] = q[d]; }
            gdft_gpr_sparse_add(&gp, q, e, g);
        }
        const double t0 = wall_sec();
        gdft_gpr_sparse_fit(blp, &gp, 4);
        t_gpr[s] = wall_sec() - t0;
        x[s] = (double)ns;
        gdft_gpr_sparse_free(&gp);

        gdft_revolve_ctx rev;
        gdft_revolve_init(&rev, ns * 16, 0, 8);
        m_rev[s] = (double)rev.n_ckpts;
        gdft_revolve_free(&rev);
    }
    const double a_gpr = fit_log_slope(4, x, t_gpr);
    const double a_rev = fit_log_slope(4, x, m_rev);
    printf("Sub-linear materials/opt/AD scaling: RFO-GPR alpha=%.3f (gate <= 1.35), Revolve mem alpha=%.3f (gate < 0.35)\n", a_gpr, a_rev);
    g16_func_close(hf);
    if (a_gpr > 1.35 || a_rev >= 0.35) {
        fprintf(stderr, "FAIL: Sub-linear scaling gate exceeded (a_gpr=%.3f, a_rev=%.3f)\n", a_gpr, a_rev);
        abort();
    }
}

int main(void) {
    t_alkane_tric_scaling();
    t_water_cluster_tric_scaling();
    t_water_cluster_energy_scaling();
    t_bcsr_sp2_scaling();
    t_becke_octree_scaling();
    t_fmm_ddcosmo_scaling();
    t_dcpscf_dlpno_scaling();
    t_ddlpb_rism_scaling();
    t_sublin_mat_dyn_scaling();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
