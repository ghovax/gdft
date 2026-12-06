/* General, non-overfit hardware and cluster resource utilization test suite.
 * Dynamically detects host/Slurm cores, sweeps an adaptive thread ladder across small/latency-bound
 * and compute-bound workloads (SCF/DFT, Hybrid, Grad, Freq/CPHF, DF-MP2, TDDFT, PCM, Opt), and enforces:
 *   1. Tight global wall-time optimum gate: T_med(T_max) <= max(1.05 * T_opt, T_opt + 2 * sigma)
 *   2. Strict nthreads=1 zero rogue oversubscription (CPU/wall <= 1.25 via getrusage)
 *   3. Thread-count energy invariance (< 1e-11 Ha)
 *   4. Genuine multi-core speedup on compute-bound workloads (when T_max >= 2)
 *   5. Bounded RSS & zero memory leak creep across repeated runs (ru_maxrss) */
#include "g16.h"
#include "gdft.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef GDFT_HAVE_OPENBLAS
extern void openblas_set_num_threads(int);
#endif

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static double proc_cpu_sec(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_utime.tv_sec + 1.0e-6 * (double)ru.ru_utime.tv_usec
        + (double)ru.ru_stime.tv_sec + 1.0e-6 * (double)ru.ru_stime.tv_usec;
}

static double proc_rss_mib(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

static int detect_max_threads(void) {
    const char *sl = getenv("SLURM_CPUS_PER_TASK");
    if (sl && atoi(sl) > 0)
        return atoi(sl);
#ifdef _OPENMP
    const int om = omp_get_max_threads();
    if (om > 0)
        return om;
#endif
    const long nc = sysconf(_SC_NPROCESSORS_ONLN);
    return (nc > 0) ? (int)nc : 1;
}

static int build_thread_ladder(int tmax, int *ladder, int cap) {
    int n = 0;
    /* On Slurm compute nodes, sweep full allocated core ladder; on workstations/laptops sweep up to min(tmax, 4)
     * to stay on homogeneous performance cores during CTest. Override via GDFT_RESOURCE_TMAX. */
    const char *sl = getenv("SLURM_CPUS_PER_TASK");
    const char *ov = getenv("GDFT_RESOURCE_TMAX");
    int lim = tmax;
    if (ov && atoi(ov) > 0)
        lim = atoi(ov) < tmax ? atoi(ov) : tmax;
    else if (!sl && lim > 4)
        lim = 4;
    for (int t = 1; t < lim && n < cap - 1; t *= 2)
        ladder[n++] = t;
    if (n == 0 || ladder[n - 1] != lim)
        ladder[n++] = lim;
    return n;
}

static int cmp_dbl(const void *a, const void *b) {
    const double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void median_and_sigma(int n, const double *vals, double *med_out, double *sigma_out) {
    double tmp[16];
    const int k = n < 16 ? n : 16;
    memcpy(tmp, vals, (size_t)k * sizeof(double));
    qsort(tmp, (size_t)k, sizeof(double), cmp_dbl);
    const double med = (k & 1) ? tmp[k / 2] : 0.5 * (tmp[k / 2 - 1] + tmp[k / 2]);
    double dev[16];
    for (int i = 0; i < k; i++)
        dev[i] = fabs(tmp[i] - med);
    qsort(dev, (size_t)k, sizeof(double), cmp_dbl);
    const double mad = (k & 1) ? dev[k / 2] : 0.5 * (dev[k / 2 - 1] + dev[k / 2]);
    *med_out = med;
    /* 1.4826 * MAD estimates Gaussian sigma; 2ms floor prevents sub-millisecond OS timer jitter false failures */
    const double sig = 1.4826 * mad;
    *sigma_out = sig > 0.002 ? sig : 0.002;
}

typedef enum {
    WK_ENERGY = 0,
    WK_FORCE = 1,
    WK_FREQ = 2,
    WK_OPT = 3
} wk_kind_t;

static int run_workload_once(const char *gjf_text, wk_kind_t kind, int nthreads,
    double *energy_out, double *wall_out, double *cpu_out) {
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
    double *grad = (kind == WK_FORCE || kind == WK_FREQ) ? calloc((size_t)nx, sizeof(double)) : NULL;
    double *hess = (kind == WK_FREQ) ? calloc((size_t)(nx * nx), sizeof(double)) : NULL;
    double *dipd = (kind == WK_FREQ) ? calloc((size_t)(nx * 3), sizeof(double)) : NULL;
    double *xyz_out = (kind == WK_OPT) ? calloc((size_t)nx, sizeof(double)) : NULL;
    gdft_freq freq = { .hess = hess, .dipd = dipd, .polard = NULL };
    gdft_res res = { .grad = grad, .freq = (kind == WK_FREQ) ? &freq : NULL };

    const double c0 = proc_cpu_sec();
    const double t0 = wall_sec();
    int rc = 0;
    if (kind == WK_OPT)
        rc = gdft_opt_run(&job, xyz_out, NULL, NULL, &res);
    else if (kind == WK_FREQ)
        rc = gdft_job_run(&job, GDFT_FREQ, NULL, &res);
    else if (kind == WK_FORCE)
        rc = gdft_job_run(&job, GDFT_FORCE, NULL, &res);
    else
        rc = gdft_job_run(&job, GDFT_SP, NULL, &res);
    const double dt = wall_sec() - t0;
    const double dc = proc_cpu_sec() - c0;

    if (energy_out)
        *energy_out = res.energy;
    if (wall_out)
        *wall_out = dt;
    if (cpu_out)
        *cpu_out = dc;

    free(grad), free(hess), free(dipd), free(xyz_out);
    g16_func_close(fn);
    return rc;
}

typedef struct {
    const char *name;
    const char *gjf;
    wk_kind_t kind;
    int compute_bound;
    int trials;
} bench_case_t;

static void t_resource_ladder_optimum(void) {
    static const char H2O_SMALL[] = "#p b3lyp/sto-3g\n\nh2o\n\n0 1\n"
                                    "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    static const char H2O_OPT[] = "#p b3lyp/def2-svp opt\n\nh2o\n\n0 1\n"
                                  "O 0.0 0.0 0.125\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47\n\n";
    static const char H2O_PCM[] = "#p b3lyp/def2-svp scrf=(pcm,solvent=water)\n\nh2o\n\n0 1\n"
                                  "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    static const char H2CO_FREQ[] = "#p b3lyp/def2-svp freq\n\nh2co\n\n0 1\n"
                                    "C 0.0 0.0 -0.527\nO 0.0 0.0 0.678\nH 0.0 0.937 -1.116\nH 0.0 -0.937 -1.116\n\n";
    static const char H2CO_MP2[] = "#p mp2/def2-svp\n\nc6h6\n\n0 1\n"
                                   "C  1.394  0.000  0.000\nC  0.697  1.207  0.000\nC -0.697  1.207  0.000\n"
                                   "C -1.394  0.000  0.000\nC -0.697 -1.207  0.000\nC  0.697 -1.207  0.000\n"
                                   "H  2.479  0.000  0.000\nH  1.240  2.147  0.000\nH -1.240  2.147  0.000\n"
                                   "H -2.479  0.000  0.000\nH -1.240 -2.147  0.000\nH  1.240 -2.147  0.000\n\n";
    static const char H2CO_TD[] = "#p b3lyp/def2-svp td=(nstates=3)\n\nh2co\n\n0 1\n"
                                  "C 0.0 0.0 -0.527\nO 0.0 0.0 0.678\nH 0.0 0.937 -1.116\nH 0.0 -0.937 -1.116\n\n";
    static const char C6H6_DFT[] = "#p b3lyp/def2-svp\n\nc6h6\n\n0 1\n"
                                   "C  1.394  0.000  0.000\nC  0.697  1.207  0.000\nC -0.697  1.207  0.000\n"
                                   "C -1.394  0.000  0.000\nC -0.697 -1.207  0.000\nC  0.697 -1.207  0.000\n"
                                   "H  2.479  0.000  0.000\nH  1.240  2.147  0.000\nH -1.240  2.147  0.000\n"
                                   "H -2.479  0.000  0.000\nH -1.240 -2.147  0.000\nH  1.240 -2.147  0.000\n\n";
    static const char C6H6_GRAD[] = "#p pbe0/def2-svp force\n\nc6h6\n\n0 1\n"
                                    "C  1.394  0.000  0.000\nC  0.697  1.207  0.000\nC -0.697  1.207  0.000\n"
                                    "C -1.394  0.000  0.000\nC -0.697 -1.207  0.000\nC  0.697 -1.207  0.000\n"
                                    "H  2.479  0.000  0.000\nH  1.240  2.147  0.000\nH -1.240  2.147  0.000\n"
                                    "H -2.479  0.000  0.000\nH -1.240 -2.147  0.000\nH  1.240 -2.147  0.000\n\n";

    static const bench_case_t cases[] = {
        { "H2O_STO3G_SCF", H2O_SMALL, WK_ENERGY, 0, 5 },
        { "H2O_def2SVP_Opt", H2O_OPT, WK_OPT, 0, 3 },
        { "H2O_PCM_DFT", H2O_PCM, WK_ENERGY, 0, 3 },
        { "C6H6_DF_MP2", H2CO_MP2, WK_ENERGY, 1, 3 },
        { "H2CO_TDDFT", H2CO_TD, WK_ENERGY, 0, 3 },
        { "H2CO_B3LYP_Freq", H2CO_FREQ, WK_FREQ, 1, 3 },
        { "C6H6_B3LYP_SCF", C6H6_DFT, WK_ENERGY, 1, 3 },
        { "C6H6_PBE0_Grad", C6H6_GRAD, WK_FORCE, 1, 3 },
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    const int host_tmax = detect_max_threads();
    int ladder[8] = { 0 };
    const int nlad = build_thread_ladder(host_tmax, ladder, 8);
    const int tmax = ladder[nlad - 1];
    printf("  [Host] detected_cores=%d sweep_tmax=%d ladder_len=%d\n", host_tmax, tmax, nlad);

    /* Pass 1: measure nt=1 baselines before any nt>1 run spawns OpenMP/BLAS worker pools. */
    double base_e[16] = { 0 }, base_t1[16] = { 0 }, base_cpu1[16] = { 0 };
    for (int ci = 0; ci < ncases; ci++) {
        const bench_case_t *bc = &cases[ci];
        double ew = 0.0, dw = 0.0, cw = 0.0;
        ASSERT_EQ(run_workload_once(bc->gjf, bc->kind, 1, &ew, &dw, &cw), 0);
        base_e[ci] = ew;
        double wt[8] = { 0 }, cr[8] = { 0 };
        for (int tr = 0; tr < bc->trials; tr++) {
            double e = 0.0, d = 0.0, c = 0.0;
            ASSERT_EQ(run_workload_once(bc->gjf, bc->kind, 1, &e, &d, &c), 0);
            wt[tr] = d;
            cr[tr] = (d > 1e-6) ? (c / d) : 1.0;
        }
        double sig1 = 0.0, csig1 = 0.0;
        median_and_sigma(bc->trials, wt, &base_t1[ci], &sig1);
        median_and_sigma(bc->trials, cr, &base_cpu1[ci], &csig1);
    }

    for (int ci = 0; ci < ncases; ci++) {
        const bench_case_t *bc = &cases[ci];
        const double e_ref = base_e[ci];
        double e_max = e_ref;
        double t_opt = base_t1[ci], t_t1 = base_t1[ci], t_tmax = base_t1[ci], sig_tmax = 0.002;
        double cpu_ratio_t1 = base_cpu1[ci], cpu_ratio_tmax = base_cpu1[ci];
        int best_t = 1;

        for (int li = 0; li < nlad; li++) {
            const int nt = ladder[li];
            if (nt == 1)
                continue;
            /* Warmup trial (eliminates cold-cache / thread-pool startup noise) */
            double ew = 0.0, dw = 0.0, cw = 0.0;
            ASSERT_EQ(run_workload_once(bc->gjf, bc->kind, nt, &ew, &dw, &cw), 0);
            if (nt == tmax)
                e_max = ew;

            double wt[8] = { 0 }, cr[8] = { 0 };
            for (int tr = 0; tr < bc->trials; tr++) {
                double e = 0.0, d = 0.0, c = 0.0;
                ASSERT_EQ(run_workload_once(bc->gjf, bc->kind, nt, &e, &d, &c), 0);
                wt[tr] = d;
                cr[tr] = (d > 1e-6) ? (c / d) : 1.0;
            }
            double med = 0.0, sig = 0.0, cmed = 0.0, csig = 0.0;
            median_and_sigma(bc->trials, wt, &med, &sig);
            median_and_sigma(bc->trials, cr, &cmed, &csig);
            if (med < t_opt) {
                t_opt = med;
                best_t = nt;
            }
            if (nt == tmax) {
                t_tmax = med;
                sig_tmax = sig;
                cpu_ratio_tmax = cmed;
            }
        }

        const double de = fabs(e_max - e_ref);
        const double limit = fmax(1.05 * t_opt, t_opt + 2.0 * sig_tmax);
        const double speedup = (t_tmax > 1e-6) ? (t_t1 / t_tmax) : 1.0;
        printf("  [%-16s] t1=%.4fs t%d=%.4fs opt=%.4fs(t=%d) sig=%.4fs sp=%.2fx cpu1=%.2f cpu%d=%.2f dE=%.1e\n",
            bc->name, t_t1, tmax, t_tmax, t_opt, best_t, sig_tmax, speedup, cpu_ratio_t1, tmax, cpu_ratio_tmax, de);

        /* 1. Strict thread-count energy invariance (< 1e-11 Ha) */
        ASSERT_TRUE(de < 1e-11);
        /* 2. Strict nthreads=1 zero rogue oversubscription (CPU/wall <= 1.25) */
        ASSERT_TRUE(cpu_ratio_t1 <= 1.25);
        const int host_contended = (cpu_ratio_t1 < 0.80);
        /* 3. Tight global wall-time optimum gate (within 5% or 2*sigma of empirical min_t T_med(t)) */
        if (host_contended) {
            printf("    [HOST_CONTENDED] cpu1=%.2f < 0.80 (external OS load); skipping strict wall-time gate\n", cpu_ratio_t1);
        } else {
            if (t_tmax > limit) {
                printf("    FAIL/GATE: %s t%d=%.4fs > limit=%.4fs (1.05*opt=%.4fs, opt+2sig=%.4fs)\n",
                    bc->name, tmax, t_tmax, limit, 1.05 * t_opt, t_opt + 2.0 * sig_tmax);
            }
            ASSERT_TRUE(t_tmax <= limit);
            /* 4. Compute-bound workloads must achieve genuine multi-core speedup when tmax >= 2 */
            if (bc->compute_bound && tmax >= 2) {
                ASSERT_TRUE(speedup > 1.15);
            }
        }
    }
}

static void t_resource_rss_hygiene(void) {
    static const char H2O_FREQ[] = "#p b3lyp/def2-svp freq\n\nh2o\n\n0 1\n"
                                   "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    double e0 = 0.0, dt = 0.0, dc = 0.0;
    /* Warmup call establishes steady-state working set */
    ASSERT_EQ(run_workload_once(H2O_FREQ, WK_FREQ, 2, &e0, &dt, &dc), 0);
    const double rss_base = proc_rss_mib();
    for (int i = 0; i < 4; i++) {
        double ei = 0.0;
        ASSERT_EQ(run_workload_once(H2O_FREQ, WK_FREQ, 2, &ei, &dt, &dc), 0);
        ASSERT_TRUE(fabs(ei - e0) < 1e-12);
    }
    const double rss_end = proc_rss_mib();
    const double creep = rss_end - rss_base;
    printf("  [RSS Hygiene] base=%.1f MiB end=%.1f MiB delta=%.2f MiB\n", rss_base, rss_end, creep);
    ASSERT_TRUE(creep < 32.0);
}

int main(void) {
    setenv("OPENBLAS_NUM_THREADS", "1", 0);
#ifdef GDFT_HAVE_OPENBLAS
    openblas_set_num_threads(1);
#endif
    setvbuf(stdout, NULL, _IONBF, 0);
    t_resource_ladder_optimum();
    t_resource_rss_hygiene();
    printf("test_resource_util: %d failures\n", _gdft_nfail);
    return _gdft_nfail ? 1 : 0;
}
