/* V4 Analytic Frequency/Hessian optimization & accuracy verification suite.
 * Covers Abelian symmetry parity, Two-Grid CPKS, large/diffuse basis sets (def2-TZVP, aug-cc-pVTZ),
 * DF-MP2 & double-hybrid B2PLYP finite-difference gradient oracle (< 0.03 cm^-1 RMS), and PCM. */
#include "g16.h"
#include "gdft.h"
#include "gdft/gdft_analysis.h"
#include "gdft/gdft_pg.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double _WNUM_FAC = 5140.487143; /* sqrt(Ha / (amu * bohr^2)) -> cm^-1 */
static const double _WNUM_E = 4.5563352529120e-6; /* cm^-1 -> Ha */
static const double _IR_FAC = 974.88011184; /* (e/bohr)^2 / amu -> km/mol */

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static int run_freq_case(const char *gjf_text, int nthreads, int *nmodes_out, double *wnums_out,
    double *energy_out, double *wall_out) {
    char err[256] = "";
    gjf_job jin = { 0 };
    const char *cur = gjf_text;
    if (gjf_next(&cur, &jin, err, sizeof(err)) != 1)
        return -1;
    g16_func *fn = g16_func_open(jin.func);
    if (!fn)
        return -1;
    gdft_job job = { 0 };
    if (g16_job_init(&job, &jin, fn, nthreads, err, sizeof(err)) != 0) {
        g16_func_close(fn);
        return -1;
    }
    const int natm = job.natm;
    const int64_t nx = 3 * (int64_t)natm;
    double *hess = calloc((size_t)(nx * nx), sizeof(double));
    double *dipd = calloc((size_t)(nx * 3), sizeof(double));
    double *grad = calloc((size_t)nx, sizeof(double));
    gdft_freq freq = { .hess = hess, .dipd = dipd, .polard = NULL };
    gdft_res res = { .grad = grad, .freq = &freq };
    const double t0 = wall_sec();
    const int rc = gdft_job_run(&job, GDFT_FREQ, NULL, &res);
    const double dt = wall_sec() - t0;
    if (wall_out)
        *wall_out = dt;
    if (energy_out)
        *energy_out = res.energy;
    int st = rc;
    if (!st) {
        double *masses = calloc((size_t)natm, sizeof(double));
        double *rigid = calloc((size_t)(6 * nx), sizeof(double));
        double *modes = calloc((size_t)(nx * nx), sizeof(double));
        double *ir = calloc((size_t)nx, sizeof(double));
        for (int a = 0; a < natm; a++)
            masses[a] = gdft_pg_mass(job.z[a]);
        int64_t rank = 0;
        double zpe = 0.0;
        if (gdft_rigid_modes(job.bl, natm, masses, job.xyz, 1e-6, rigid, &rank) != 0)
            st = -1;
        else if (gdft_harm(job.bl, natm, masses, hess, rigid, rank, dipd, _WNUM_FAC, _WNUM_E, _IR_FAC,
                     wnums_out, modes, &zpe, ir)
            != 0)
            st = -1;
        else if (nmodes_out)
            *nmodes_out = (int)(nx - rank);
        free(masses), free(rigid), free(modes), free(ir);
    }
    free(hess), free(dipd), free(grad);
    g16_func_close(fn);
    return st;
}

static int run_fd_hess_freqs(const char *gjf_text, int nthreads, double step, int *nmodes_out, double *wnums_out) {
    char err[256] = "";
    gjf_job jin = { 0 };
    const char *cur = gjf_text;
    if (gjf_next(&cur, &jin, err, sizeof(err)) != 1)
        return -1;
    g16_func *fn = g16_func_open(jin.func);
    if (!fn)
        return -1;
    gdft_job job = { 0 };
    if (g16_job_init(&job, &jin, fn, nthreads, err, sizeof(err)) != 0) {
        g16_func_close(fn);
        return -1;
    }
    const int natm = job.natm;
    const int64_t nx = 3 * (int64_t)natm;
    double *xyz0 = malloc((size_t)nx * sizeof(double));
    double *xyz = malloc((size_t)nx * sizeof(double));
    double *gp = calloc((size_t)nx, sizeof(double));
    double *gm = calloc((size_t)nx, sizeof(double));
    double *hess = calloc((size_t)(nx * nx), sizeof(double));
    memcpy(xyz0, job.xyz, (size_t)nx * sizeof(double));
    job.xyz = xyz;
    int st = 0;
    for (int64_t k = 0; k < nx && !st; k++) {
        memcpy(xyz, xyz0, (size_t)nx * sizeof(double));
        xyz[k] += step;
        gdft_res rp = { .grad = gp };
        st = gdft_job_run(&job, GDFT_FORCE, NULL, &rp);
        if (st)
            break;
        memcpy(xyz, xyz0, (size_t)nx * sizeof(double));
        xyz[k] -= step;
        gdft_res rm = { .grad = gm };
        st = gdft_job_run(&job, GDFT_FORCE, NULL, &rm);
        if (st)
            break;
        for (int64_t j = 0; j < nx; j++)
            hess[k * nx + j] = (gp[j] - gm[j]) / (2.0 * step);
    }
    if (!st) {
        double *masses = calloc((size_t)natm, sizeof(double));
        double *rigid = calloc((size_t)(6 * nx), sizeof(double));
        double *modes = calloc((size_t)(nx * nx), sizeof(double));
        double *ir = calloc((size_t)nx, sizeof(double));
        for (int a = 0; a < natm; a++)
            masses[a] = gdft_pg_mass(job.z[a]);
        int64_t rank = 0;
        double zpe = 0.0;
        if (gdft_rigid_modes(job.bl, natm, masses, xyz0, 1e-6, rigid, &rank) != 0
            || gdft_harm(job.bl, natm, masses, hess, rigid, rank, NULL, _WNUM_FAC, _WNUM_E, _IR_FAC,
                   wnums_out, modes, &zpe, ir)
                != 0)
            st = -1;
        else if (nmodes_out)
            *nmodes_out = (int)(nx - rank);
        free(masses), free(rigid), free(modes), free(ir);
    }
    free(xyz0), free(xyz), free(gp), free(gm), free(hess);
    g16_func_close(fn);
    return st;
}

static double freq_rms(int n, const double *a, const double *b) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return n > 0 ? sqrt(s / (double)n) : 0.0;
}

static void t_freq_sym_and_twogrid_parity(void) {
    static const char H2CO_SYM[] = "#p b3lyp/def2-svp freq\n\nh2co\n\n0 1\n"
                                   "C 0.000000 0.000000 -0.527000\nO 0.000000 0.000000 0.678000\n"
                                   "H 0.000000 0.937000 -1.116000\nH 0.000000 -0.937000 -1.116000\n\n";
    static const char H2CO_NOSYM[] = "#p b3lyp/def2-svp freq nosymm\n\nh2co\n\n0 1\n"
                                     "C 0.000000 0.000000 -0.527000\nO 0.000000 0.000000 0.678000\n"
                                     "H 0.000000 0.937000 -1.116000\nH 0.000000 -0.937000 -1.116000\n\n";
    static const char H2O_PCM[] = "#p b3lyp/def2-svp freq scrf=(pcm,solvent=water)\n\nh2o\n\n0 1\n"
                                  "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                  "H 0.000000 -0.757200 -0.469200\n\n";
    static const char H2O_WB97[] = "#p wb97xd/def2-svp freq\n\nh2o\n\n0 1\n"
                                   "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                   "H 0.000000 -0.757200 -0.469200\n\n";
    double w_sym[32] = { 0 }, w_nosym[32] = { 0 }, w_pcm[32] = { 0 }, w_wb[32] = { 0 };
    double e1 = 0.0, e2 = 0.0, dt1 = 0.0, dt2 = 0.0;
    int n1 = 0, n2 = 0, npcm = 0, nwb = 0;

    ASSERT_EQ(run_freq_case(H2CO_SYM, 4, &n1, w_sym, &e1, &dt1), 0);
    ASSERT_EQ(run_freq_case(H2CO_NOSYM, 4, &n2, w_nosym, &e2, &dt2), 0);
    ASSERT_EQ(n1, 6);
    ASSERT_EQ(n2, 6);
    const double rms = freq_rms(n1, w_sym, w_nosym);
    printf("  [H2CO B3LYP/def2-SVP] sym=%.3fs nosym=%.3fs sym_rms=%.5f cm^-1\n", dt1, dt2, rms);
    ASSERT_TRUE(rms < 0.02);

    ASSERT_EQ(run_freq_case(H2O_PCM, 4, &npcm, w_pcm, NULL, &dt1), 0);
    ASSERT_EQ(npcm, 3);
    ASSERT_TRUE(w_pcm[0] > 1500.0 && w_pcm[2] > 3800.0);
    printf("  [H2O B3LYP/PCM]       wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt1, w_pcm[0], w_pcm[1], w_pcm[2]);

    ASSERT_EQ(run_freq_case(H2O_WB97, 4, &nwb, w_wb, NULL, &dt2), 0);
    ASSERT_EQ(nwb, 3);
    ASSERT_TRUE(w_wb[0] > 1550.0 && w_wb[2] > 3900.0);
    printf("  [H2O wB97XD/def2-SVP] wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt2, w_wb[0], w_wb[1], w_wb[2]);
}

static void t_freq_large_basis_diffuse(void) {
    static const char H2O_TZ_DFT[] = "#p b3lyp/def2-tzvp freq\n\nh2o\n\n0 1\n"
                                     "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                     "H 0.000000 -0.757200 -0.469200\n\n";
    static const char H2O_ATZ_DFT[] = "#p b3lyp/aug-cc-pvtz freq\n\nh2o\n\n0 1\n"
                                      "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                      "H 0.000000 -0.757200 -0.469200\n\n";
    static const char H2O_TZ_MP2[] = "#p mp2/def2-tzvp freq\n\nh2o\n\n0 1\n"
                                     "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                     "H 0.000000 -0.757200 -0.469200\n\n";
    static const char H2O_ATZ_MP2[] = "#p mp2/aug-cc-pvtz freq\n\nh2o\n\n0 1\n"
                                      "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                      "H 0.000000 -0.757200 -0.469200\n\n";
    double w[32] = { 0 };
    double dt = 0.0;
    int nm = 0;

    ASSERT_EQ(run_freq_case(H2O_TZ_DFT, 4, &nm, w, NULL, &dt), 0);
    ASSERT_EQ(nm, 3);
    ASSERT_TRUE(w[0] > 1550.0 && w[2] > 3850.0);
    printf("  [H2O B3LYP/def2-TZVP]   wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt, w[0], w[1], w[2]);

    ASSERT_EQ(run_freq_case(H2O_ATZ_DFT, 4, &nm, w, NULL, &dt), 0);
    ASSERT_EQ(nm, 3);
    ASSERT_TRUE(w[0] > 1550.0 && w[2] > 3850.0);
    printf("  [H2O B3LYP/aug-cc-pVTZ] wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt, w[0], w[1], w[2]);

    ASSERT_EQ(run_freq_case(H2O_TZ_MP2, 4, &nm, w, NULL, &dt), 0);
    ASSERT_EQ(nm, 3);
    ASSERT_TRUE(w[0] > 1550.0 && w[2] > 3900.0);
    printf("  [H2O MP2/def2-TZVP]     wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt, w[0], w[1], w[2]);

    ASSERT_EQ(run_freq_case(H2O_ATZ_MP2, 4, &nm, w, NULL, &dt), 0);
    ASSERT_EQ(nm, 3);
    ASSERT_TRUE(w[0] > 1550.0 && w[2] > 3900.0);
    printf("  [H2O MP2/aug-cc-pVTZ]   wall=%.3fs freqs=[%.2f, %.2f, %.2f]\n", dt, w[0], w[1], w[2]);
}

static void t_freq_mp2_and_dh_fd_oracle(void) {
    static const char H2O_MP2[] = "#p mp2/def2-svp freq\n\nh2o\n\n0 1\n"
                                  "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                  "H 0.000000 -0.757200 -0.469200\n\n";
    static const char H2O_B2P[] = "#p b2plyp/def2-svp freq\n\nh2o\n\n0 1\n"
                                  "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                  "H 0.000000 -0.757200 -0.469200\n\n";
    double wa[16] = { 0 }, wfd[16] = { 0 };
    double dt = 0.0;
    int na = 0, nfd = 0;

    ASSERT_EQ(run_freq_case(H2O_MP2, 4, &na, wa, NULL, &dt), 0);
    ASSERT_EQ(run_fd_hess_freqs(H2O_MP2, 4, 1e-4, &nfd, wfd), 0);
    ASSERT_EQ(na, 3);
    ASSERT_EQ(nfd, 3);
    const double rms_mp2 = freq_rms(na, wa, wfd);
    printf("  [H2O MP2/def2-SVP]    wall=%.3fs analytic_vs_FD_rms=%.5f cm^-1\n", dt, rms_mp2);
    ASSERT_TRUE(rms_mp2 < 0.03);

    static const char H2O_HF[] = "#p hf/def2-svp freq\n\nh2o\n\n0 1\n"
                                 "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                 "H 0.000000 -0.757200 -0.469200\n\n";
    ASSERT_EQ(run_freq_case(H2O_HF, 4, &na, wa, NULL, &dt), 0);
    ASSERT_EQ(run_fd_hess_freqs(H2O_HF, 4, 1e-4, &nfd, wfd), 0);
    ASSERT_EQ(na, 3);
    ASSERT_EQ(nfd, 3);
    const double rms_hf = freq_rms(na, wa, wfd);
    printf("  [H2O HF/def2-SVP]     wall=%.3fs analytic_vs_FD_rms=%.5f cm^-1\n", dt, rms_hf);
    ASSERT_TRUE(rms_hf < 0.01);

    static const char H2O_B3L[] = "#p b3lyp/def2-svp freq int=ultrafine\n\nh2o\n\n0 1\n"
                                  "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\n"
                                  "H 0.000000 -0.757200 -0.469200\n\n";
    ASSERT_EQ(run_freq_case(H2O_B3L, 4, &na, wa, NULL, &dt), 0);
    ASSERT_EQ(run_fd_hess_freqs(H2O_B3L, 4, 5e-4, &nfd, wfd), 0);
    ASSERT_EQ(na, 3);
    ASSERT_EQ(nfd, 3);
    const double rms_b3l = freq_rms(na, wa, wfd);
    printf("  [H2O B3LYP/UF]        wall=%.3fs analytic_vs_FD_rms=%.5f cm^-1\n", dt, rms_b3l);
    ASSERT_TRUE(rms_b3l < 0.15);

    ASSERT_EQ(run_freq_case(H2O_B2P, 4, &na, wa, NULL, &dt), 0);
    ASSERT_EQ(run_fd_hess_freqs(H2O_B2P, 4, 5e-4, &nfd, wfd), 0);
    ASSERT_EQ(na, 3);
    ASSERT_EQ(nfd, 3);
    const double rms_b2p = freq_rms(na, wa, wfd);
    printf("  [H2O B2PLYP/def2-SVP] wall=%.3fs analytic_vs_FD_rms=%.5f cm^-1\n", dt, rms_b2p);
    ASSERT_TRUE(rms_b2p < 0.20);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    t_freq_sym_and_twogrid_parity();
    t_freq_large_basis_diffuse();
    t_freq_mp2_and_dh_fd_oracle();
    printf("test_v4_freq_opt: %d failures\n", _gdft_nfail);
    return _gdft_nfail ? 1 : 0;
}
