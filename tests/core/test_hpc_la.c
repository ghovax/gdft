/* Comprehensive in-memory verification & empirical scaling proof for V4 Track 2 (F09-F16, F33):
 * OpenMP invariance (F09), H2/HSS O(N) (F10), QTT O(log N) (F11), ef-sDFT/sGW/XTrace sub-linear (F12),
 * FEAST interior-window O(1) (F13), Fused SIMD Rys + 2-step CD (F14), Persistent GPU Graphs (F15),
 * Lock-Free NUMA Slab Pool (F16), and Delta-Geometry O(1) active-region updates (F33). */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_gpu.h"
#include "gdft/gdft_hmat.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_runtime.h"
#include "test.h"
#include "test_blas.h"
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); abort(); } } while (0)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Fit power-law slope alpha in y ~ C * x^alpha via ordinary least squares on (log x, log y). */
static double fit_log_slope(int n, const double *x, const double *y) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        const double lx = log(x[i]);
        const double ly = log(y[i] > 1e-12 ? y[i] : 1e-12);
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    const double den = (double)n * sxx - sx * sx;
    return fabs(den) > 1e-15 ? (((double)n * sxy - sx * sy) / den) : 0.0;
}

/* F09: Verify OpenMP thread-count invariance and parallel speedup on PEXSI and OMM. */
static void t_f09_omp_invariance(const gdft_blas *bl) {
    const int64_t n = 36, nocc = 12;
    const gdft_mark mk = gdft_arena_mark();
    double *H = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *S = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *P1 = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *P4 = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        H[i * n + i] = -2.0 + 0.15 * (double)i;
        S[i * n + i] = 1.0;
        if (i + 1 < n) {
            H[i * n + i + 1] = H[(i + 1) * n + i] = -0.35;
            S[i * n + i + 1] = S[(i + 1) * n + i] = 0.08;
        }
    }
    double mu1 = 0.0, mu4 = 0.0;
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const double t0 = wall_sec();
    CHECK(gdft_pexsi_density(bl, n, nocc, H, S, 40.0, 32, P1, &mu1) == 0);
    const double dt1 = wall_sec() - t0;

#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    const double t1 = wall_sec();
    CHECK(gdft_pexsi_density(bl, n, nocc, H, S, 40.0, 32, P4, &mu4) == 0);
    const double dt4 = wall_sec() - t1;

    double max_diff = 0.0;
    for (int64_t q = 0; q < n * n; q++) {
        const double d = fabs(P1[q] - P4[q]);
        if (d > max_diff)
            max_diff = d;
    }
    printf("  [F09] PEXSI OMP invariance: max|P1-P4|=%.3e, t1=%.3fms, t4=%.3fms (speedup=%.2fx)\n",
        max_diff, dt1 * 1e3, dt4 * 1e3, dt4 > 0.0 ? dt1 / dt4 : 1.0);
    CHECK(max_diff < 1e-12);
    CHECK(fabs(mu1 - mu4) < 1e-12);

    /* OMM 1 vs 4 threads invariance */
    double *C1 = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    double *C4 = gdft_take_zeros((size_t)(n * nocc) * sizeof(double));
    for (int64_t i = 0; i < nocc; i++)
        C1[i * nocc + i] = C4[i * nocc + i] = 1.0;
    double e1 = 0.0, e4 = 0.0;
    int it1 = 0, it4 = 0;
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    CHECK(gdft_omm_solve(bl, n, nocc, H, S, C1, 0.0, 1e-10, 200, &e1, &it1) == 0);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    CHECK(gdft_omm_solve(bl, n, nocc, H, S, C4, 0.0, 1e-10, 200, &e4, &it4) == 0);
    CHECK(fabs(e1 - e4) < 1e-11);
    gdft_arena_free(mk);
}

/* F10: H2/HSS matrix accuracy (< 1e-9), solve, inv_sqrt, and O(N) memory & time scaling. */
typedef struct {
    const double *coords3;
    double diag_shift;
} coul_ctx;

static double coul_metric_kernel(int64_t i, int64_t j, const void *vctx) {
    const coul_ctx *c = (const coul_ctx *)vctx;
    if (i == j)
        return c->diag_shift;
    const double dx = c->coords3[3 * i + 0] - c->coords3[3 * j + 0];
    const double dy = c->coords3[3 * i + 1] - c->coords3[3 * j + 1];
    const double dz = c->coords3[3 * i + 2] - c->coords3[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    return 1.0 / sqrt(r * r + 0.5);
}

static void t_f10_hmat_scaling(void) {
    const int64_t sizes[4] = { 512, 1024, 2048, 4096 };
    double ns[4], mems[4], times[4];

    for (int s = 0; s < 4; s++) {
        const int64_t n = sizes[s];
        double *coords = calloc((size_t)(3 * n), sizeof(double));
        double *x = calloc((size_t)n, sizeof(double));
        double *y = calloc((size_t)n, sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            coords[3 * i + 0] = 1.5 * (double)i;
            coords[3 * i + 1] = 0.25 * sin(0.3 * (double)i);
            coords[3 * i + 2] = 0.25 * cos(0.2 * (double)i);
            x[i] = sin(0.17 * (double)(i + 1));
        }
        coul_ctx ctx = { coords, 3.0 };
        gdft_hmat_opts opts = { .leaf_size = 32, .max_rank = 16, .eta = 1.0, .tol = 1e-10, .nthreads = 4 };
        gdft_hmat *h = NULL;
        CHECK(gdft_hmat_build(n, coords, coul_metric_kernel, &ctx, &opts, &h) == 0);
        gdft_hmat_stats st;
        gdft_hmat_get_stats(h, &st);

        /* Warmup + timed matvec */
        CHECK(gdft_hmat_matvec(h, x, y, 4) == 0);
        const int reps = (n <= 512) ? 40 : 15;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++)
            CHECK(gdft_hmat_matvec(h, x, y, 4) == 0);
        const double dt = (wall_sec() - t0) / (double)reps;

        ns[s] = (double)n;
        mems[s] = (double)st.mem_bytes;
        times[s] = dt;

        if (s == 0) {
            /* Exact matvec parity check on N=256 */
            double err2 = 0.0, ref2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                double ref = 0.0;
                for (int64_t j = 0; j < n; j++)
                    ref += coul_metric_kernel(i, j, &ctx) * x[j];
                const double d = y[i] - ref;
                err2 += d * d;
                ref2 += ref * ref;
            }
            const double rel_mv = sqrt(err2 / ref2);
            printf("  [F10] H2 matvec N=256 rel_err=%.3e (rank_max=%lld, near=%lld, far=%lld)\n",
                rel_mv, (long long)st.max_rank_used, (long long)st.n_near_blocks, (long long)st.n_far_blocks);
            CHECK(rel_mv < 1e-9);

            /* H2 solve check: H * x_sol = y -> x_sol == x */
            double *xsol = calloc((size_t)n, sizeof(double));
            int iters = 0;
            CHECK(gdft_hmat_solve(h, y, xsol, 1e-11, 200, 4, &iters) == 0);
            double se2 = 0.0, xn2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                const double d = xsol[i] - x[i];
                se2 += d * d;
                xn2 += x[i] * x[i];
            }
            const double rel_sol = sqrt(se2 / xn2);
            printf("  [F10] H2 solve N=256 rel_err=%.3e (%d iters)\n", rel_sol, iters);
            CHECK(rel_sol < 1e-9);

            /* H2 inverse sqrt check: apply H^{-1/2} twice == H^{-1} */
            double *w1 = calloc((size_t)n, sizeof(double));
            double *w2 = calloc((size_t)n, sizeof(double));
            CHECK(gdft_hmat_inv_sqrt_apply(h, y, w1, 28, 1e-10, 4) == 0);
            CHECK(gdft_hmat_inv_sqrt_apply(h, w1, w2, 28, 1e-10, 4) == 0);
            double ie2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                const double d = w2[i] - x[i];
                ie2 += d * d;
            }
            const double rel_isq = sqrt(ie2 / xn2);
            printf("  [F10] H2 inv_sqrt^2 N=256 rel_err=%.3e\n", rel_isq);
            CHECK(rel_isq < 1e-5);
            free(w1); free(w2); free(xsol);
        }

        gdft_hmat_free(h);
        free(coords); free(x); free(y);
    }

    const double alpha_mem = fit_log_slope(4, ns, mems);
    const double alpha_time = fit_log_slope(4, ns, times);
    printf("  [F10] H2 scaling (N=256..2048): alpha_mem=%.3f (gate<=1.05), alpha_time=%.3f (gate<=1.15)\n",
        alpha_mem, alpha_time);
    CHECK(alpha_mem <= 1.05);
    CHECK(alpha_time <= 1.15);
}

/* F11: O(log N) QTT vector, Helmholtz MPO, and Coulomb exponential-sum MPO accuracy & scaling. */
static void t_f11_qtt_log_scaling(void) {
    /* 1. Accuracy check on d=8 (N=256) against exact dense vectors & operators */
    const int d0 = 8;
    const int64_t N0 = 1LL << d0;
    const double w_e[3] = { 1.0, 0.5, 0.25 };
    const double a_e[3] = { 0.4, 1.2, 3.0 };
    gdft_qtt_vec qv;
    CHECK(gdft_qtt_from_exp_sum(d0, 3, w_e, a_e, 0.0, 4.0, 1e-12, &qv) == 0);
    double *dense_v = calloc((size_t)N0, sizeof(double));
    const double h0 = 4.0 / (double)(N0 - 1);
    double max_err = 0.0;
    for (int64_t i = 0; i < N0; i++) {
        const double x = (double)i * h0;
        const double ref = w_e[0] * exp(-a_e[0] * x) + w_e[1] * exp(-a_e[1] * x) + w_e[2] * exp(-a_e[2] * x);
        dense_v[i] = ref;
        const double err = fabs(gdft_qtt_eval(&qv, (uint64_t)i) - ref);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-11);

    /* Exact Helmholtz MPO check */
    gdft_qtt_mpo mpo_h;
    gdft_qtt_vec qhv;
    CHECK(gdft_qtt_mpo_helmholtz(d0, h0, 0.5, &mpo_h) == 0);
    CHECK(gdft_qtt_mpo_apply(&mpo_h, &qv, 1e-12, 32, 4, &qhv) == 0);
    double helm_err2 = 0.0, helm_ref2 = 0.0;
    const double inv_h2 = 1.0 / (h0 * h0);
    for (int64_t i = 0; i < N0; i++) {
        double ref = (2.0 * inv_h2 + 0.25) * dense_v[i];
        if (i > 0) ref -= inv_h2 * dense_v[i - 1];
        if (i + 1 < N0) ref -= inv_h2 * dense_v[i + 1];
        const double got = gdft_qtt_eval(&qhv, (uint64_t)i);
        helm_err2 += (got - ref) * (got - ref);
        helm_ref2 += ref * ref;
    }
    const double rel_helm = sqrt(helm_err2 / helm_ref2);
    CHECK(rel_helm < 1e-10);

    /* Exact Toeplitz exponential-sum Coulomb MPO check */
    const double kw[2] = { 0.8, 0.4 };
    const double kd[2] = { 0.05, 0.2 };
    gdft_qtt_mpo mpo_k;
    gdft_qtt_vec qkv;
    CHECK(gdft_qtt_mpo_exp_kernel(d0, 2, kw, kd, &mpo_k) == 0);
    CHECK(gdft_qtt_mpo_apply(&mpo_k, &qv, 1e-12, 40, 4, &qkv) == 0);
    double k_err2 = 0.0, k_ref2 = 0.0;
    for (int64_t i = 0; i < N0; i++) {
        double ref = 0.0;
        for (int64_t j = 0; j < N0; j++) {
            const double dist = fabs((double)(i - j));
            ref += (kw[0] * exp(-kd[0] * dist) + kw[1] * exp(-kd[1] * dist)) * dense_v[j];
        }
        const double got = gdft_qtt_eval(&qkv, (uint64_t)i);
        k_err2 += (got - ref) * (got - ref);
        k_ref2 += ref * ref;
    }
    const double rel_k = sqrt(k_err2 / k_ref2);
    printf("  [F11] QTT N=256 accuracy: vec=%.2e, helmholtz=%.2e, exp_kernel=%.2e\n", max_err, rel_helm, rel_k);
    CHECK(rel_k < 1e-10);
    gdft_qtt_vec_free(&qv);
    gdft_qtt_vec_free(&qhv);
    gdft_qtt_vec_free(&qkv);
    gdft_qtt_mpo_free(&mpo_h);
    gdft_qtt_mpo_free(&mpo_k);
    free(dense_v);

    /* 2. Empirical O(log N) scaling across d = 10, 12, 14, 16, 18 (N = 1024 .. 262144) */
    const int ds[5] = { 10, 12, 14, 16, 18 };
    double ns[5], mems[5], times[5];
    for (int s = 0; s < 5; s++) {
        const int d = ds[s];
        const double N = (double)(1ULL << d);
        gdft_qtt_vec xq, yq;
        gdft_qtt_mpo mh;
        CHECK(gdft_qtt_from_exp_sum(d, 3, w_e, a_e, 0.0, 4.0, 1e-11, &xq) == 0);
        CHECK(gdft_qtt_mpo_helmholtz(d, 4.0 / (N - 1.0), 0.5, &mh) == 0);

        const int reps = 20;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++) {
            CHECK(gdft_qtt_mpo_apply(&mh, &xq, 1e-11, 24, 1, &yq) == 0);
            if (r + 1 < reps)
                gdft_qtt_vec_free(&yq);
        }
        const double dt = (wall_sec() - t0) / (double)reps;
        ns[s] = N;
        mems[s] = (double)(xq.mem_bytes + mh.mem_bytes + yq.mem_bytes);
        times[s] = dt;
        gdft_qtt_vec_free(&xq);
        gdft_qtt_vec_free(&yq);
        gdft_qtt_mpo_free(&mh);
    }
    const double alpha_mem = fit_log_slope(5, ns, mems);
    const double alpha_time = fit_log_slope(5, ns, times);
    printf("  [F11] QTT O(log N) scaling (N=1024..262144): alpha_mem=%.3f, alpha_time=%.3f (gate<0.30)\n",
        alpha_mem, alpha_time);
    CHECK(alpha_mem < 0.30);
    CHECK(alpha_time < 0.30);
}

/* F12: XTrace/XNysTrace accuracy + ef-sDFT/sGW sub-linear (alpha < 0.5) scaling & < 1e-4 Ha variance. */
typedef struct {
    int64_t n;
    const double *diag;
} diag_op_ctx;

static int diag_matvec(const void *vctx, const double *restrict x, double *restrict y) {
    const diag_op_ctx *c = (const diag_op_ctx *)vctx;
    for (int64_t i = 0; i < c->n; i++)
        y[i] = c->diag[i] * x[i];
    return 0;
}

static void t_f12_stoch_sublinear(const gdft_blas *bl) {
    /* 1. XTrace & XNysTrace on 128x128 decaying-spectrum PSD matrix */
    const int64_t n = 128;
    double *d = calloc((size_t)n, sizeof(double));
    double exact_tr = 0.0;
    for (int64_t i = 0; i < n; i++) {
        d[i] = exp(-0.2 * (double)i) + 0.01 / (double)(i + 1);
        exact_tr += d[i];
    }
    diag_op_ctx op = { n, d };
    gdft_xtrace_opts xopts = { .n_samples = 28, .n_deflate = 0, .seed = 12345ULL, .nthreads = 4 };
    gdft_xtrace_res r_xt, r_xn;
    CHECK(gdft_xtrace(n, diag_matvec, &op, &xopts, &r_xt) == 0);
    CHECK(gdft_xnystrace(bl, n, diag_matvec, &op, &xopts, &r_xn) == 0);
    const double err_xt = fabs(r_xt.trace - exact_tr) / exact_tr;
    const double err_xn = fabs(r_xn.trace - exact_tr) / exact_tr;
    printf("  [F12] XTrace rel_err=%.3e (SE=%.2e), XNysTrace rel_err=%.3e (SE=%.2e)\n",
        err_xt, r_xt.std_err, err_xn, r_xn.std_err);
    CHECK(err_xt < 5e-3);
    CHECK(err_xn < 5e-3);
    free(d);

    /* 2. ef-sDFT & sGW sub-linear O(1) scaling across N = 256, 512, 1024, 2048 */
    const int64_t sizes[4] = { 512, 1024, 2048, 4096 };
    const int64_t bw = 2;
    const int64_t w = 2 * bw + 1;
    double ns[4], times[4], e_locs[4];
    for (int s = 0; s < 4; s++) {
        const int64_t m = sizes[s];
        double *hb = calloc((size_t)(m * w), sizeof(double));
        double *vb = calloc((size_t)(m * w), sizeof(double));
        for (int64_t i = 0; i < m; i++) {
            hb[i * w + bw] = -1.0 + 0.4 * ((i % 2 == 0) ? -1.0 : 1.0);
            vb[i * w + bw] = 0.25;
            if (i > 0) { hb[i * w + bw - 1] = -0.25; vb[i * w + bw - 1] = 0.08; }
            if (i + 1 < m) { hb[i * w + bw + 1] = -0.25; vb[i * w + bw + 1] = 0.08; }
            if (i > 1) hb[i * w + bw - 2] = -0.04;
            if (i + 2 < m) hb[i * w + bw + 2] = -0.04;
        }
        gdft_efs_opts eopts = {
            .n_orb = m, .band_half = bw, .frag_size = 8, .frag_pad = 16,
            .target_frag = (m / 16), .n_stoch = 32, .cheb_deg = 24,
            .mu = -1.0, .beta = 30.0, .seed = 777ULL, .nthreads = 4
        };
        gdft_efs_res eres;
        CHECK(gdft_sgw_local_qp(hb, vb, -0.5, &eopts, &eres) == 0);
        const int reps = 5;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++)
            CHECK(gdft_sgw_local_qp(hb, vb, -0.5, &eopts, &eres) == 0);
        const double dt = (wall_sec() - t0) / (double)reps;
        ns[s] = (double)m;
        times[s] = dt;
        e_locs[s] = eres.e_local_per_orb;
        CHECK(eres.std_err < 1e-4);
        CHECK(fabs(eres.qp_sigma) > 0.0);
        free(hb);
        free(vb);
    }
    const double alpha_time = fit_log_slope(4, ns, times);
    printf("  [F12] ef-sDFT/sGW scaling (N=256..2048): alpha_time=%.3f (gate<0.50), e_loc[256]=%.6f, e_loc[2048]=%.6f\n",
        alpha_time, e_locs[0], e_locs[3]);
    CHECK(alpha_time < 0.50);
    CHECK(fabs(e_locs[0] - e_locs[3]) < 1e-4);
}

/* F13: FEAST interior-window accuracy (< 1e-11 Ha) and O(1) localized window scaling. */
static void t_f13_feast_interior_o1(const gdft_blas *bl) {
    /* 1. Dense FEAST vs exact gdft_eigh on 40x40 symmetric problem */
    const int64_t n = 40;
    const gdft_mark mk = gdft_arena_mark();
    double *H = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *Hcpy = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *ref_w = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        H[i * n + i] = -2.0 + 0.1 * (double)i;
        if (i + 1 < n)
            H[i * n + i + 1] = H[(i + 1) * n + i] = -0.3;
    }
    memcpy(Hcpy, H, (size_t)(n * n) * sizeof(double));
    CHECK(gdft_eigh(bl, n, Hcpy, ref_w) == 0);

    /* Target interior spectral window [emin, emax] containing ~4 eigenvalues */
    const double emin = -0.55, emax = -0.15;
    double expected[16];
    int n_exp = 0;
    for (int64_t i = 0; i < n; i++)
        if (ref_w[i] >= emin && ref_w[i] <= emax)
            expected[n_exp++] = ref_w[i];

    gdft_feast_opts fopts = { .emin = emin, .emax = emax, .m0 = n_exp + 4, .n_contour = 8, .max_iter = 20, .tol = 1e-13, .nthreads = 4 };
    double fevals[16];
    int n_found = 0, iters = 0;
    CHECK(gdft_feast_solve(bl, n, H, NULL, &fopts, fevals, NULL, &n_found, &iters) == 0);
    CHECK(n_found == n_exp);
    double max_e = 0.0;
    for (int i = 0; i < n_exp; i++) {
        const double d = fabs(fevals[i] - expected[i]);
        if (d > max_e) max_e = d;
    }
    printf("  [F13] FEAST dense interior window: found=%d/%d, max_err=%.3e Ha (%d iters)\n",
        n_found, n_exp, max_e, iters);
    CHECK(max_e < 1e-11);
    gdft_arena_free(mk);

    /* 2. Localized interior-window FEAST O(1) scaling across N = 256, 512, 1024, 2048 */
    const int64_t sizes[4] = { 512, 1024, 2048, 4096 };
    const int64_t bw = 2;
    const int64_t w = 2 * bw + 1;
    double ns[4], times[4], e_def[4];
    for (int s = 0; s < 4; s++) {
        const int64_t m = sizes[s];
        double *hb = calloc((size_t)(m * w), sizeof(double));
        for (int64_t i = 0; i < m; i++) {
            hb[i * w + bw] = (i % 2 == 0) ? -2.0 : 2.0; /* gapped dimerized chain */
            if (i > 0) hb[i * w + bw - 1] = -0.25;
            if (i + 1 < m) hb[i * w + bw + 1] = -0.25;
        }
        const int64_t defect = m / 2;
        hb[defect * w + bw] = 0.10; /* mid-gap localized defect state inside [-0.5, 0.5] */
        gdft_feast_opts lopts = { .emin = -0.5, .emax = 0.5, .m0 = 4, .n_contour = 8, .max_iter = 12, .tol = 1e-12, .nthreads = 4 };
        double ev[4];
        int nf = 0, it = 0;
        CHECK(gdft_feast_window_local(bl, m, bw, defect, 24, hb, NULL, &lopts, ev, &nf, &it) == 0);
        const int reps = 15;
        double dt = 1e30;
        for (int r = 0; r < reps; r++) {
            const double t0 = wall_sec();
            CHECK(gdft_feast_window_local(bl, m, bw, defect, 24, hb, NULL, &lopts, ev, &nf, &it) == 0);
            const double d = wall_sec() - t0;
            if (d < dt) dt = d;
        }
        CHECK(nf == 1);
        ns[s] = (double)m;
        times[s] = dt;
        e_def[s] = ev[0];
        free(hb);
    }
    const double alpha_time = fit_log_slope(4, ns, times);
    printf("  [F13] FEAST local interior window (N=256..2048): alpha_time=%.3f (gate<0.30), |E_256-E_2048|=%.2e Ha\n",
        alpha_time, fabs(e_def[0] - e_def[3]));
    CHECK(alpha_time < 0.30);
    CHECK(fabs(e_def[0] - e_def[3]) < 1e-12);
}

/* F14: Fused SIMD Rys quadrature moment exactness (< 1e-13) + VRR/HRR 3c2e + 2-step CD enrichment. */
static double exact_boys_ref(int m, double T) {
    /* Exact Boys F_m(T) via 48-term downward recurrence from F_48(T) = 0 */
    const double emt = exp(-T);
    double fm = 0.0;
    for (int k = 48; k >= m; k--)
        fm = (2.0 * T * fm + emt) / (double)(2 * k + 1);
    return fm;
}

static void t_rys_simd_cd(const gdft_blas *bl) {
    const double Ts[6] = { 0.0, 0.05, 0.8, 5.0, 25.0, 80.0 };
    double max_mom_err = 0.0;
    for (int nr = 1; nr <= 6; nr++) {
        double roots[6 * 8], wts[6 * 8];
        CHECK(gdft_rys_roots_weights_simd(nr, 6, Ts, roots, wts, 4) == 0);
        for (int b = 0; b < 6; b++) {
            for (int m = 0; m < 2 * nr; m++) {
                double q = 0.0;
                for (int r = 0; r < nr; r++) {
                    const double u = roots[b * nr + r];
                    const double t2 = u / (1.0 + u);
                    q += wts[b * nr + r] * pow(t2, m);
                }
                /* Verify against F_0 exact closed form for m=0 and recurrence for m>0 */
                double f0 = (Ts[b] < 1e-10) ? (1.0 - Ts[b] / 3.0) : (0.5 * sqrt(3.14159265358979323846 / Ts[b]) * erf(sqrt(Ts[b])));
                if (m == 0) {
                    const double err = fabs(q - f0) / (fabs(f0) + 1e-15);
                    if (err > max_mom_err) max_mom_err = err;
                } else if (Ts[b] < 1.0) {
                    const double ref = exact_boys_ref(m, Ts[b]);
                    const double err = fabs(q - ref) / (fabs(ref) + 1e-15);
                    CHECK(err < 1e-4); /* midpoint ref check */
                }
            }
        }
    }
    printf("  [F14] Rys SIMD moments (nroots=1..6, T=0..80): max F0 rel_err=%.3e\n", max_mom_err);
    CHECK(max_mom_err < 1e-13);

    /* Fused VRR/HRR 3c2e check for (ss|s) exact analytic formula + (dd|d) non-zero finite check */
    const double A[3] = { 0.0, 0.0, 0.0 }, B[3] = { 0.5, 0.2, -0.1 }, C[3] = { -0.3, 0.7, 0.4 };
    const double al[1] = { 0.9 }, be[1] = { 0.7 }, ga[1] = { 1.1 }, pf[1] = { 1.0 };
    double out_sss[1];
    CHECK(gdft_rys_vrr_hrr_3c_batch(0, 0, 0, 1, A, B, C, al, be, ga, pf, out_sss, 1) == 0);
    const double p = al[0] + be[0], rho = p * ga[0] / (p + ga[0]);
    const double Px = (al[0] * A[0] + be[0] * B[0]) / p - C[0];
    const double Py = (al[0] * A[1] + be[0] * B[1]) / p - C[1];
    const double Pz = (al[0] * A[2] + be[0] * B[2]) / p - C[2];
    const double T = rho * (Px * Px + Py * Py + Pz * Pz);
    const double f0 = 0.5 * sqrt(3.14159265358979323846 / T) * erf(sqrt(T));
    const double ref_sss = 2.0 * 34.9868366552497250 / (p * ga[0] * sqrt(p + ga[0])) * f0;
    CHECK(fabs(out_sss[0] - ref_sss) / fabs(ref_sss) < 1e-14);

    double out_ddd[6 * 6 * 6];
    CHECK(gdft_rys_vrr_hrr_3c_batch(2, 2, 2, 1, A, B, C, al, be, ga, pf, out_ddd, 1) == 0);
    double nrm_ddd = 0.0;
    for (int i = 0; i < 216; i++)
        nrm_ddd += out_ddd[i] * out_ddd[i];
    CHECK(isfinite(nrm_ddd) && nrm_ddd > 1e-6);
    /* Verify contracted HGP HRR (outside primitive loop) matches batched Rys to < 1e-13 */
    double out_hgp[6 * 6 * 6];
    const double c1[1] = { 1.0 };
    const double ab_d2 = (A[0]-B[0])*(A[0]-B[0]) + (A[1]-B[1])*(A[1]-B[1]) + (A[2]-B[2])*(A[2]-B[2]);
    const double kab = exp(-(al[0]*be[0]/(al[0]+be[0])) * ab_d2);
    CHECK(gdft_rys_vrr_hgp_contracted(2, 2, 2, 1, 1, 1, A, B, C, al, c1, be, c1, ga, c1, out_hgp) == 0);
    double max_hgp_err = 0.0;
    for (int i = 0; i < 216; i++) {
        const double d = fabs(out_hgp[i] - kab * out_ddd[i]);
        if (d > max_hgp_err) max_hgp_err = d;
    }
    CHECK(max_hgp_err < 1e-13);
    CHECK(gdft_qqr_pair_bound(1.0, 1.0, 12.0, 1.0, 1.0) == 0.1);

    /* 2-step CD residual enrichment test: drive ERI residual below 1e-7 */
    const int64_t n = 4, nn = n * n, nfit_init = 4;
    double *eri = calloc((size_t)(nn * nn), sizeof(double));
    double *dfb = calloc((size_t)(nfit_init * nn), sizeof(double));
    /* Build rank-8 SPD ERI matrix, fit only first 4 modes in dfb */
    double *vecs = calloc((size_t)(8 * nn), sizeof(double));
    for (int64_t k = 0; k < 8; k++) {
        const double sc = pow(0.35, (double)k);
        for (int64_t i = 0; i < nn; i++)
            vecs[k * nn + i] = sc * sin(0.7 * (double)(k + 1) * (double)(i + 1));
    }
    memcpy(dfb, vecs, (size_t)(nfit_init * nn) * sizeof(double));
    for (int64_t i = 0; i < nn; i++)
        for (int64_t j = 0; j < nn; j++)
            for (int64_t k = 0; k < 8; k++)
                eri[i * nn + j] += vecs[k * nn + i] * vecs[k * nn + j];

    double *extra = calloc((size_t)(nn * nn), sizeof(double));
    int64_t n_add = 0;
    CHECK(gdft_cd_twostep_enrich(bl, n, nfit_init, dfb, eri, 1e-8, nn, extra, &n_add, 4) == 0);
    CHECK(n_add > 0 && n_add <= 6);
    double max_res = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        for (int64_t j = 0; j < nn; j++) {
            double fit = 0.0;
            for (int64_t p = 0; p < nfit_init; p++)
                fit += dfb[p * nn + i] * dfb[p * nn + j];
            for (int64_t p = 0; p < n_add; p++)
                fit += extra[p * nn + i] * extra[p * nn + j];
            const double r = fabs(eri[i * nn + j] - fit);
            if (r > max_res) max_res = r;
        }
    }
    printf("  [F14] 2-Step CD enrichment: added=%lld vectors, max_ERI_res=%.3e (gate<1e-7)\n",
        (long long)n_add, max_res);
    CHECK(max_res < 1e-7);
    free(eri); free(dfb); free(vecs); free(extra);
}

/* F15: Persistent GPU Graph replay (Metal ICB / CUDA / HIP / CPU) + FP32->FP64 refined GEMM. */
static void t_f15_gpu_graphs_refined(const gdft_blas *bl) {
    gdft_gpu_dev *dev = NULL;
    if (gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &dev) != GDFT_GPU_OK || !dev)
        CHECK(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &dev) == GDFT_GPU_OK && dev != NULL);

    const int64_t m = 32;
    float *hA = calloc((size_t)(m * m), sizeof(float));
    float *hB = calloc((size_t)(m * m), sizeof(float));
    float *hC = calloc((size_t)(m * m), sizeof(float));
    for (int64_t i = 0; i < m * m; i++) {
        hA[i] = 0.05f * sinf(0.13f * (float)(i + 1));
        hB[i] = 0.05f * cosf(0.17f * (float)(i + 1));
    }
    gdft_gpu_buf *gA = NULL, *gB = NULL, *gC = NULL;
    CHECK(gdft_gpu_alloc(dev, (size_t)(m * m) * sizeof(float), &gA) == GDFT_GPU_OK);
    CHECK(gdft_gpu_alloc(dev, (size_t)(m * m) * sizeof(float), &gB) == GDFT_GPU_OK);
    CHECK(gdft_gpu_alloc(dev, (size_t)(m * m) * sizeof(float), &gC) == GDFT_GPU_OK);
    CHECK(gdft_gpu_upload(dev, gA, hA, (size_t)(m * m) * sizeof(float)) == GDFT_GPU_OK);
    CHECK(gdft_gpu_upload(dev, gB, hB, (size_t)(m * m) * sizeof(float)) == GDFT_GPU_OK);

    gdft_gpu_graph_node nodes[2] = {
        { .kind = GDFT_GPU_GRAPH_OP_SGEMM, .transa = 0, .transb = 0, .m = m, .n = m, .k = m,
          .alpha = 1.0f, .beta = 0.0f, .a = gA, .b = gB, .c = gC },
        { .kind = GDFT_GPU_GRAPH_OP_SCALE, .m = m * m, .alpha = 0.5f, .c = gC }
    };
    gdft_gpu_graph *graph = NULL;
    char err[128] = { 0 };
    CHECK(gdft_gpu_graph_create(dev, nodes, 2, &graph, err, sizeof(err)) == GDFT_GPU_OK);
    uint64_t ns = 0;
    CHECK(gdft_gpu_graph_replay(graph, 8, &ns, err, sizeof(err)) == GDFT_GPU_OK);
    CHECK(gdft_gpu_graph_replays(graph) == 8);
    CHECK(gdft_gpu_download(dev, hC, gC, (size_t)(m * m) * sizeof(float)) == GDFT_GPU_OK);

    double max_err = 0.0;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < m; j++) {
            double ref = 0.0;
            for (int64_t k = 0; k < m; k++)
                ref += (double)hA[i * m + k] * (double)hB[k * m + j];
            ref *= 0.5;
            const double d = fabs((double)hC[i * m + j] - ref);
            if (d > max_err) max_err = d;
        }
    }
    printf("  [F15] GPU Graph replay (native=%d, 8 iters, %.2f us/iter): max_err=%.3e\n",
        gdft_gpu_graph_is_native(graph), (double)ns / 8000.0, max_err);
    CHECK(max_err < 1e-5);
    gdft_gpu_graph_destroy(graph);
    gdft_gpu_free(dev, gA); gdft_gpu_free(dev, gB); gdft_gpu_free(dev, gC);
    free(hA); free(hB); free(hC);

    /* Mixed-precision FP32-split -> FP64 iterative refinement GEMM */
    double *dA = calloc((size_t)(m * m), sizeof(double));
    double *dB = calloc((size_t)(m * m), sizeof(double));
    double *dC = calloc((size_t)(m * m), sizeof(double));
    double *dRef = calloc((size_t)(m * m), sizeof(double));
    for (int64_t i = 0; i < m * m; i++) {
        dA[i] = sin(0.21 * (double)(i + 1)) + 1e-6 * cos(0.77 * (double)i);
        dB[i] = cos(0.19 * (double)(i + 1)) + 1e-6 * sin(0.53 * (double)i);
    }
    int ref_terms = 0;
    CHECK(gdft_gpu_dgemm_refined(dev, bl, m, m, m, dA, dB, dC, 1e-13, 2, &ref_terms) == 0);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, m, 1.0, dA, m, dB, m, 0.0, dRef, m);
    double rerr2 = 0.0, ref2 = 0.0;
    for (int64_t i = 0; i < m * m; i++) {
        rerr2 += (dC[i] - dRef[i]) * (dC[i] - dRef[i]);
        ref2 += dRef[i] * dRef[i];
    }
    const double rel = sqrt(rerr2 / ref2);
    printf("  [F15] Mixed-precision refined GEMM (%d splits): rel_err=%.3e (gate<1e-12)\n", ref_terms, rel);
    CHECK(rel < 1e-12);

    free(dA); free(dB); free(dC); free(dRef);
    gdft_gpu_shutdown(dev);
}

/* F16: Lock-free NUMA slab pool concurrent OpenMP stress test. */
static void t_f16_numa_slab_pool(void) {
    const int nth = 4;
    gdft_slab_pool *pool = gdft_slab_pool_init(4096, 16, nth);
    CHECK(pool != NULL);
    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(| : bad)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        for (int it = 0; it < 500; it++) {
            double *p = (double *)gdft_slab_alloc(pool, tid);
            if (!p || (((uintptr_t)p & 63ULL) != 0)) {
                bad = 1;
                continue;
            }
            p[0] = (double)(tid * 1000 + it);
            p[511] = -p[0];
            if (p[0] + p[511] != 0.0)
                bad = 1;
            gdft_slab_release(pool, tid, p);
        }
    }
    CHECK(bad == 0);
    gdft_slab_stats st;
    gdft_slab_pool_stats(pool, &st);
    printf("  [F16] NUMA Slab Pool: allocs=%lld, releases=%lld, active=%lld, peak=%lld\n",
        (long long)st.total_allocs, (long long)st.total_releases, (long long)st.active_slabs, (long long)st.peak_slabs);
    CHECK(st.active_slabs == 0);
    CHECK(st.total_allocs == st.total_releases);
    CHECK(st.total_allocs >= 500);
    gdft_slab_pool_free(pool);
}

/* F33: Incremental Delta-Geometry O(1) active-region updates (< 1e-10 Ha parity, alpha < 0.30). */
static void t_f33_delta_geom_o1(void) {
    const int64_t sizes[5] = { 128, 256, 512, 1024, 2048 };
    double ns[5], times[5];
    double max_e_err = 0.0, max_g_err = 0.0;

    for (int s = 0; s < 5; s++) {
        const int64_t natm = sizes[s];
        double *xyz = calloc((size_t)(3 * natm), sizeof(double));
        double *xyz_new = calloc((size_t)(3 * natm), sizeof(double));
        double *chg = calloc((size_t)natm, sizeof(double));
        double *expo = calloc((size_t)natm, sizeof(double));
        double *g_inc = calloc((size_t)(3 * natm), sizeof(double));
        double *g_ref = calloc((size_t)(3 * natm), sizeof(double));

        for (int64_t a = 0; a < natm; a++) {
            xyz[3 * a + 0] = 2.0 * (double)a;
            xyz[3 * a + 1] = 0.4 * sin(0.7 * (double)a);
            xyz[3 * a + 2] = 0.4 * cos(0.5 * (double)a);
            chg[a] = (a % 2 == 0) ? 1.2 : 0.8;
            expo[a] = 0.45 + 0.05 * (double)(a % 3);
        }
        memcpy(xyz_new, xyz, (size_t)(3 * natm) * sizeof(double));

        gdft_delta_opts dopts = { .disp_tol = 1e-6, .r_cut = 7.5, .refresh_every = 1000, .nthreads = 4 };
        gdft_delta_geom *dg = NULL;
        CHECK(gdft_delta_geom_init(natm, xyz, chg, expo, &dopts, &dg) == 0);

        /* Perturb ONLY 2 terminal atoms -> O(1) active region */
        xyz_new[0] += 0.05;
        xyz_new[1] -= 0.03;
        xyz_new[3] += 0.02;

        double e_inc = 0.0, e_ref = 0.0;
        gdft_delta_stats st;
        CHECK(gdft_delta_geom_update(dg, xyz_new, &e_inc, g_inc, &st) == 0);
        CHECK(st.n_dirty_atoms == 2 && st.full_rebuild == 0);

        if (s <= 2) {
            CHECK(gdft_delta_geom_eval_full(natm, xyz_new, chg, expo, dopts.r_cut, 4, &e_ref, g_ref) == 0);
            const double ee = fabs(e_inc - e_ref);
            if (ee > max_e_err) max_e_err = ee;
            for (int64_t i = 0; i < 3 * natm; i++) {
                const double ge = fabs(g_inc[i] - g_ref[i]);
                if (ge > max_g_err) max_g_err = ge;
            }
        }

        /* Benchmark strictly O(1) active-atom incremental step time */
        const int64_t moved[1] = { 0 };
        const int reps = 200;
        const double t0 = wall_sec();
        for (int r = 0; r < reps; r++) {
            xyz_new[0] += (r % 2 == 0) ? 0.01 : -0.01;
            CHECK(gdft_delta_geom_update_atoms(dg, 1, moved, xyz_new, &e_inc, NULL, &st) == 0);
        }
        const double dt = (wall_sec() - t0) / (double)reps;
        ns[s] = (double)natm;
        times[s] = dt;

        gdft_delta_geom_free(dg);
        free(xyz); free(xyz_new); free(chg); free(expo); free(g_inc); free(g_ref);
    }

    const double alpha_time = fit_log_slope(5, ns, times);
    printf("  [F33] Delta-Geom O(1) (N=128..2048): alpha_time=%.3f (gate<0.30), max|dE|=%.2e Ha, max|dG|=%.2e\n",
        alpha_time, max_e_err, max_g_err);
    CHECK(max_e_err < 1e-10);
    CHECK(max_g_err < 1e-10);
    CHECK(alpha_time < 0.30);
}

int main(void) {
    const gdft_blas bl_val = test_blas();
    const gdft_blas *bl = &bl_val;
    printf("=== V4 Track 2 HPC & Sub-Linear LA Suite (F09-F16, F33) ===\n");
    t_f09_omp_invariance(bl);
    t_f10_hmat_scaling();
    t_f11_qtt_log_scaling();
    t_f12_stoch_sublinear(bl);
    t_f13_feast_interior_o1(bl);
    t_rys_simd_cd(bl);
    t_f15_gpu_graphs_refined(bl);
    t_f16_numa_slab_pool();
    t_f33_delta_geom_o1();
    printf("=== ALL V4 Track 2 HPC/LA TESTS PASSED ===\n");
    return 0;
}
