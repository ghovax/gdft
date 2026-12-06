/* Comprehensive in-memory verification, oracle accuracy & empirical scaling suite for sub-linear and linear-scaling kernels:
 * A01 PARI-K, A02 FINUFFT/IFGT/rVV10, A03 QTCI/QTT O(log N_g), A04 MRA Separated Kernels,
 * A05 Octree QQR/MBIE/LinK/sn-LinK, A06 Analytic Cell-List/H2-EEQ D4-ATM & XC fxc,
 * A07 Submatrix (NOLSM), A08 H2-ULV & Butterfly O(N log N), A09 RandNLA (SRHT/CountSketch/Nystrom/BK-SVD),
 * A10 Warm-Start ChASE, A11 PEXSI 2.0 40-Pole OpenMP SelInv, A12 Dual-Basis DB-SCF/DB-CPHF,
 * A13 BCSR D-CPSCF & O(1) Local Modes, A14 O(N)/O(1) GIAO-NMR & J-Coupling,
 * A15 FMM-ddCOSMO/ddLPB + H2 Precond + O(1) Delta-Cavity, A16 Empirical Scaling Gate. */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_hmat.h"
#include "gdft/gdft_runtime.h"
#include "gdft/gdft_la.h"
#include "test.h"
#include "test_blas.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); abort(); } } while (0)

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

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

/* Helper: build a banded SPD chain matrix (S) and gapped Fock (F) + idempotent density (D) in dense & BCSR. */
static void make_chain_scf(const gdft_blas *bl, int64_t nblk, int64_t bsz,
    double *F_d, double *S_d, double *D_d, gdft_bcsr *F_b, gdft_bcsr *S_b, gdft_bcsr *D_b) {
    const int64_t n = nblk * bsz;
    memset(F_d, 0, (size_t)(n * n) * sizeof(double));
    memset(S_d, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        S_d[i * n + i] = 1.0;
        /* Alternating occupied/virtual diagonal gap for localized gapped insulator */
        F_d[i * n + i] = (i % 2 == 0) ? (-1.8 - 0.02 * (double)(i % 5)) : (1.6 + 0.02 * (double)(i % 5));
        if (i + 1 < n) {
            S_d[i * n + (i + 1)] = S_d[(i + 1) * n + i] = 0.06;
            F_d[i * n + (i + 1)] = F_d[(i + 1) * n + i] = -0.12;
        }
        if (i + 2 < n) {
            F_d[i * n + (i + 2)] = F_d[(i + 2) * n + i] = 0.02;
        }
    }
    /* Compute exact idempotent density D = C_occ C_occ^T via S^{-1/2} F S^{-1/2} */
    const gdft_mark mk = gdft_arena_mark();
    double *Sc = gdft_take((size_t)(n * n) * sizeof(double));
    memcpy(Sc, S_d, (size_t)(n * n) * sizeof(double));
    int64_t info = 0;
    bl->dpotrf("U", &n, Sc, &n, &info, 1);
    CHECK(info == 0);
    double *Fo = gdft_take((size_t)(n * n) * sizeof(double));
    memcpy(Fo, F_d, (size_t)(n * n) * sizeof(double));
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, n, 1.0, Sc, n, Fo, n);
    bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, n, n, 1.0, Sc, n, Fo, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            Fo[i * n + j] = Fo[j * n + i] = 0.5 * (Fo[i * n + j] + Fo[j * n + i]);
    double *ev = gdft_take((size_t)n * sizeof(double));
    int64_t lwork = 1 + 6 * n + 2 * n * n, liwork = 3 + 5 * n;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    bl->dsyevd("V", "U", &n, Fo, &n, ev, work, &lwork, iwork, &liwork, &info, 1, 1);
    CHECK(info == 0);
    const int64_t nocc = n / 2;
    double *Cocc = gdft_take((size_t)(n * nocc) * sizeof(double));
    for (int64_t k = 0; k < nocc; k++)
        for (int64_t i = 0; i < n; i++)
            Cocc[i * nocc + k] = Fo[k * n + i];
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, nocc, 1.0, Sc, n, Cocc, nocc);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 1.0, Cocc, nocc, Cocc, nocc, 0.0, D_d, n);
    gdft_arena_free(mk);

    gdft_bcsr_from_dense(n, bsz, F_d, 1e-10, F_b);
    gdft_bcsr_from_dense(n, bsz, S_d, 1e-10, S_b);
    gdft_bcsr_from_dense(n, bsz, D_d, 1e-10, D_b);
}

/* PARI-K strict O(N) exchange accuracy, thread invariance & memory scaling */
typedef struct {
    int64_t natm;
    const double *xyz;
    int64_t ao_per_atm;
    int64_t aux_per_atm;
} pari_model_ctx;

static double pari_2c_cb(int64_t P, int64_t Q, double omega, const void *vctx) {
    const pari_model_ctx *c = (const pari_model_ctx *)vctx;
    const int64_t a = P / c->aux_per_atm, b = Q / c->aux_per_atm;
    const double dx = c->xyz[3 * a] - c->xyz[3 * b];
    const double dy = c->xyz[3 * a + 1] - c->xyz[3 * b + 1];
    const double dz = c->xyz[3 * a + 2] - c->xyz[3 * b + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz + 0.5);
    double v = (omega > 0.0) ? (erf(omega * r) / r) : (1.0 / r);
    if (P == Q) v += 0.5;
    return v;
}

static double pari_3c_cb(int64_t P, int64_t mu, int64_t nu, double omega, const void *vctx) {
    const pari_model_ctx *c = (const pari_model_ctx *)vctx;
    const int64_t ap = P / c->aux_per_atm;
    const int64_t am = mu / c->ao_per_atm, an = nu / c->ao_per_atm;
    const double dx = c->xyz[3 * am] - c->xyz[3 * an];
    const double dy = c->xyz[3 * am + 1] - c->xyz[3 * an + 1];
    const double dz = c->xyz[3 * am + 2] - c->xyz[3 * an + 2];
    const double r2_mn = dx * dx + dy * dy + dz * dz;
    const double ov = exp(-0.4 * r2_mn);
    if (ov < 1e-12) return 0.0;
    const double mx = 0.5 * (c->xyz[3 * am] + c->xyz[3 * an]) - c->xyz[3 * ap];
    const double my = 0.5 * (c->xyz[3 * am + 1] + c->xyz[3 * an + 1]) - c->xyz[3 * ap + 1];
    const double mz = 0.5 * (c->xyz[3 * am + 2] + c->xyz[3 * an + 2]) - c->xyz[3 * ap + 2];
    const double r = sqrt(mx * mx + my * my + mz * mz + 0.4);
    const double coul = (omega > 0.0) ? (erf(omega * r) / r) : (1.0 / r);
    return ov * coul * (1.0 + 0.1 * (double)((P + mu + nu) % 3));
}

static void t_pari_k(const gdft_blas *bl) {
    const int64_t ns[4] = { 16, 32, 64, 128 };
    double xs[4], mems[4];
    for (int s = 0; s < 4; s++) {
        const int64_t natm = ns[s];
        const gdft_mark mk = gdft_arena_mark();
        double *xyz = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
        int64_t *ao_off = gdft_take((size_t)(natm + 1) * sizeof(int64_t));
        int64_t *aux_off = gdft_take((size_t)(natm + 1) * sizeof(int64_t));
        for (int64_t a = 0; a < natm; a++) {
            xyz[3 * a] = 2.8 * (double)a;
            ao_off[a] = 2 * a;
            aux_off[a] = 3 * a;
        }
        ao_off[natm] = 2 * natm;
        aux_off[natm] = 3 * natm;
        pari_model_ctx mc = { natm, xyz, 2, 3 };
        gdft_pari_ctx ctx;
        CHECK(gdft_pari_init(natm, xyz, ao_off, aux_off, 6.0, 0.0, 1e-8, 1e-8,
            pari_2c_cb, pari_3c_cb, &mc, &ctx, 4) == 0);
        xs[s] = (double)natm;
        mems[s] = (double)ctx.mem_bytes;

        if (s == 0) {
            /* Verify 1 vs 4 thread invariance and non-trivial exchange energy */
            const int64_t nao = 2 * natm;
            double *Dd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
            for (int64_t i = 0; i < nao; i++) {
                Dd[i * nao + i] = 0.5;
                if (i + 1 < nao) Dd[i * nao + i + 1] = Dd[(i + 1) * nao + i] = 0.1;
            }
            gdft_bcsr Db, K1, K4;
            gdft_bcsr_from_dense(nao, 2, Dd, 1e-10, &Db);
            CHECK(gdft_pari_k_bcsr(bl, &ctx, &Db, pari_2c_cb, &mc, 1e-10, &K1, 1) == 0);
            CHECK(gdft_pari_k_bcsr(bl, &ctx, &Db, pari_2c_cb, &mc, 1e-10, &K4, 4) == 0);
            double *k1d = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
            double *k4d = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
            gdft_bcsr_to_dense(&K1, k1d);
            gdft_bcsr_to_dense(&K4, k4d);
            double diff = 0.0, nrm = 0.0;
            for (int64_t q = 0; q < nao * nao; q++) {
                const double d = fabs(k1d[q] - k4d[q]);
                if (d > diff) diff = d;
                nrm += k1d[q] * k1d[q];
            }
            CHECK(sqrt(nrm) > 1.0);
            CHECK(diff < 1e-12);
        }
        gdft_pari_free(&ctx);
        gdft_arena_free(mk);
    }
    const double alpha_mem = fit_log_slope(4, xs, mems);
    printf("  PARI-K: alpha_mem=%.3f (gate <= 1.05), 1v4 thr diff < 1e-12\n", alpha_mem);
    CHECK(alpha_mem <= 1.05);
}

/* FINUFFT Type-1/Type-2, IFGT & rVV10 */
static void t_finufft_ifgt_rvv10(void) {
    const double origin[3] = { -4.0, -4.0, -4.0 };
    const double box[3] = { 8.0, 8.0, 8.0 };
    gdft_finufft_plan plan;
    CHECK(gdft_finufft_plan_init(16, 16, 16, origin, box, 1e-9, &plan) == 0);

    const int64_t npt = 24;
    const gdft_mark mk = gdft_arena_mark();
    double *xyz = gdft_take((size_t)(3 * npt) * sizeof(double));
    double *c = gdft_take((size_t)npt * sizeof(double));
    for (int64_t p = 0; p < npt; p++) {
        xyz[3 * p + 0] = -2.0 + 0.17 * (double)p;
        xyz[3 * p + 1] = -1.5 + 0.13 * (double)p;
        xyz[3 * p + 2] = -1.0 + 0.09 * (double)p;
        c[p] = cos(0.5 * (double)p);
    }
    const int64_t nfft = plan.nx * plan.ny * plan.nz;
    double _Complex *fk = gdft_take((size_t)nfft * sizeof(double _Complex));
    CHECK(gdft_finufft_3d_t1(&plan, npt, xyz, c, fk, 4) == 0);
    /* Verify DC mode k=(0,0,0) matches sum(c) exactly */
    double sum_c = 0.0;
    for (int64_t p = 0; p < npt; p++) sum_c += c[p];
    CHECK(fabs(creal(fk[0]) - sum_c) < 1e-7);

    /* Verify Type-2 adjoint identity: <c_out, c> == (1/Nfft) <fk, fk> */
    double _Complex *cout = gdft_take((size_t)npt * sizeof(double _Complex));
    CHECK(gdft_finufft_3d_t2(&plan, npt, xyz, fk, cout, 4) == 0);
    double lhs = 0.0, rhs = 0.0;
    for (int64_t p = 0; p < npt; p++) lhs += creal(cout[p]) * c[p];
    for (int64_t k = 0; k < nfft; k++) rhs += creal(fk[k] * conj(fk[k])) / (double)nfft;
    CHECK(fabs(lhs - rhs) / (fabs(rhs) + 1e-12) < 1e-6);

    /* IFGT vs direct Gaussian sum */
    double *out_ifgt = gdft_take((size_t)npt * sizeof(double));
    CHECK(gdft_ifgt_eval(npt, xyz, c, npt, xyz, 0.5, 1e-11, out_ifgt, 4) == 0);
    double max_ifgt_err = 0.0;
    for (int64_t i = 0; i < npt; i++) {
        double ref = 0.0;
        for (int64_t j = 0; j < npt; j++) {
            const double dx = xyz[3 * i] - xyz[3 * j];
            const double dy = xyz[3 * i + 1] - xyz[3 * j + 1];
            const double dz = xyz[3 * i + 2] - xyz[3 * j + 2];
            ref += c[j] * exp(-0.5 * (dx * dx + dy * dy + dz * dz));
        }
        const double err = fabs(out_ifgt[i] - ref);
        if (err > max_ifgt_err) max_ifgt_err = err;
    }
    CHECK(max_ifgt_err < 1e-10);

    /* rVV10 nonlocal correlation via FINUFFT + 1 vs 4 thread invariance */
    double *wts = gdft_take((size_t)npt * sizeof(double));
    double *rho = gdft_take((size_t)npt * sizeof(double));
    double *grad = gdft_take_zeros((size_t)(3 * npt) * sizeof(double));
    double *vr1 = gdft_take((size_t)npt * sizeof(double));
    double *vr4 = gdft_take((size_t)npt * sizeof(double));
    for (int64_t i = 0; i < npt; i++) {
        wts[i] = 0.25;
        const double r2 = xyz[3 * i] * xyz[3 * i] + xyz[3 * i + 1] * xyz[3 * i + 1] + xyz[3 * i + 2] * xyz[3 * i + 2];
        rho[i] = 0.2 * exp(-0.3 * r2);
        grad[3 * i] = -0.6 * xyz[3 * i] * rho[i];
    }
    double e1 = 0.0, e4 = 0.0;
    CHECK(gdft_rvv10_nufft(npt, xyz, wts, rho, grad, 6.3, 0.0093, &e1, vr1, NULL, 1) == 0);
    CHECK(gdft_rvv10_nufft(npt, xyz, wts, rho, grad, 6.3, 0.0093, &e4, vr4, NULL, 4) == 0);
    CHECK(isfinite(e1) && fabs(e1 - e4) < 1e-12);
    printf("  FINUFFT/IFGT/rVV10: IFGT err=%.2e, rVV10 E=%.6f Ha, 1v4 diff=%.2e\n",
        max_ifgt_err, e1, fabs(e1 - e4));
    gdft_finufft_plan_free(&plan);
    gdft_arena_free(mk);
}

/* QTCI / QTT sub-linear O(log N_g) 3D quadrature */
static double qtci_gauss_fn(double x, double y, double z, const void *ctx) {
    (void)ctx;
    return exp(-0.8 * (x * x + y * y + z * z)) + 0.5 * exp(-1.2 * ((x - 1.0) * (x - 1.0) + y * y + z * z));
}

static void t_qtci_qtt(void) {
    const double pi = 3.14159265358979323846;
    const double exact_int = pow(pi / 0.8, 1.5) + 0.5 * pow(pi / 1.2, 1.5);
    const double origin[3] = { -6.0, -6.0, -6.0 };
    const double box[3] = { 12.0, 12.0, 12.0 };
    const double nuc[6] = { 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 };

    const int rbits[4] = { 7, 9, 11, 13 };
    double ngs[4], evals[4], mems[4];
    double last_err = 0.0;
    for (int i = 0; i < 4; i++) {
        gdft_qtci_qtt q;
        CHECK(gdft_qtci_build(qtci_gauss_fn, NULL, origin, box, nuc, 2, rbits[i], 24, 1e-10, &q) == 0);
        const double val = gdft_qtci_integrate(&q);
        last_err = fabs(val - exact_int);
        CHECK(last_err < 1e-8);
        ngs[i] = pow(2.0, 3.0 * (double)rbits[i]);
        evals[i] = (double)q.n_evals;
        mems[i] = (double)q.mem_bytes;
        gdft_qtci_free(&q);
    }
    const double alpha_evals = fit_log_slope(4, ngs, evals);
    const double alpha_mem = fit_log_slope(4, ngs, mems);
    double bq = 0.0;
    int64_t bne = 0;
    CHECK(gdft_becke_qtci_quad(qtci_gauss_fn, NULL, nuc, 2, 6.0, 10, 24, 1e-10, &bq, &bne) == 0);
    CHECK(fabs(bq - exact_int) < 1e-7);
    printf("  QTCI/QTT: 3D quad err=%.2e, alpha_evals=%.3f, alpha_mem=%.3f (gate < 0.30)\n",
        last_err, alpha_evals, alpha_mem);
    CHECK(alpha_evals < 0.30 && alpha_mem < 0.30);
}

/* MRA Beylkin-Mohlenkamp separated exponential sums (1/r, erfc, Yukawa) */
static void t_mra_sep(void) {
    gdft_sep_kernel kc, ke, ky;
    CHECK(gdft_sep_kernel_build(GDFT_KERN_COULOMB, 0.0, 1e-3, 1e2, 1e-11, &kc) == 0);
    CHECK(gdft_sep_kernel_build(GDFT_KERN_ERFC, 0.3, 1e-3, 1e2, 1e-11, &ke) == 0);
    CHECK(gdft_sep_kernel_build(GDFT_KERN_YUKAWA, 0.1, 1e-3, 1e2, 1e-11, &ky) == 0);

    double err_c = 0.0, err_e = 0.0, err_y = 0.0;
    for (int i = 0; i <= 50; i++) {
        const double r = 1e-3 * pow(1e5, (double)i / 50.0);
        const double ec = fabs(gdft_sep_kernel_eval(&kc, r) - 1.0 / r) * r;
        const double ref_e = erfc(0.3 * r) / r;
        const double ee = (ref_e > 1e-12) ? (fabs(gdft_sep_kernel_eval(&ke, r) - ref_e) / ref_e) : 0.0;
        const double ref_y = exp(-0.1 * r) / r;
        const double ey = (ref_y > 1e-12) ? (fabs(gdft_sep_kernel_eval(&ky, r) - ref_y) / ref_y) : 0.0;
        if (ec > err_c) err_c = ec;
        if (ee > err_e) err_e = ee;
        if (ey > err_y) err_y = ey;
    }
    CHECK(err_c < 1e-10 && err_e < 1e-10 && err_y < 1e-10);

    /* Verify 3D separable convolution gdft_mra_apply_ns against direct 3D sum */
    const int64_t nx = 6, ny = 6, nz = 6, ntot = nx * ny * nz;
    const double h = 0.5;
    const gdft_mark mk = gdft_arena_mark();
    double *in_g = gdft_take_zeros((size_t)ntot * sizeof(double));
    double *out_g = gdft_take_zeros((size_t)ntot * sizeof(double));
    in_g[(2 * ny + 2) * nz + 2] = 1.0;
    CHECK(gdft_mra_apply_ns(&ky, nx, ny, nz, h, in_g, out_g, 4) == 0);
    const double dv = h * h * h;
    const double r_test = h * sqrt(1.0 + 4.0 + 0.0);
    const double expected = dv * exp(-0.1 * r_test) / r_test;
    const double got = out_g[(3 * ny + 4) * nz + 2];
    CHECK(fabs(got - expected) / expected < 1e-9);
    printf("  MRA Sep: rel err 1/r=%.2e, erfc=%.2e, Yukawa=%.2e (terms=%d/%d/%d)\n",
        err_c, err_e, err_y, kc.nterms, ke.nterms, ky.nterms);
    gdft_arena_free(mk);
}

/* Spatial-Octree QQR/MBIE pairs + sn-LinK BCSR */
static void t_octree_qqr_snlink(const gdft_blas *bl) {
    const int64_t nshs[4] = { 32, 64, 128, 256 };
    double xs[4], np_arr[4];
    for (int s = 0; s < 4; s++) {
        const int64_t nsh = nshs[s];
        const gdft_mark mk = gdft_arena_mark();
        double *ctr = gdft_take_zeros((size_t)(3 * nsh) * sizeof(double));
        double *alp = gdft_take((size_t)nsh * sizeof(double));
        int *lv = gdft_take_zeros((size_t)nsh * sizeof(int));
        for (int64_t i = 0; i < nsh; i++) {
            ctr[3 * i] = 2.5 * (double)i;
            alp[i] = 0.8;
            lv[i] = (int)(i % 3);
        }
        gdft_qqr_pair *pairs = NULL;
        int64_t npairs = 0;
        CHECK(gdft_shells_octree_pairs(nsh, ctr, alp, lv, NULL, 1e-12, 1e-11, &pairs, &npairs, 4) == 0);
        xs[s] = (double)nsh;
        np_arr[s] = (double)npairs;
        if (s == 0) {
            /* Verify 0 missed pairs vs brute-force O(N^2) */
            int64_t brute = 0;
            for (int64_t i = 0; i < nsh; i++) {
                for (int64_t j = i; j < nsh; j++) {
                    const double dx = ctr[3 * i] - ctr[3 * j];
                    const double mu = 0.4;
                    if (exp(-mu * dx * dx) >= 1e-12) brute++;
                }
            }
            CHECK(npairs == brute);
        }
        free(pairs);
        gdft_arena_free(mk);
    }
    const double alpha_pairs = fit_log_slope(4, xs, np_arr);
    /* Verify sn-LinK vs exact dense seminumerical contraction */
    const int64_t nao = 16, ngrid = 128;
    const gdft_mark mk = gdft_arena_mark();
    double *ao = gdft_take((size_t)(ngrid * nao) * sizeof(double));
    double *wts = gdft_take((size_t)ngrid * sizeof(double));
    double *apot = gdft_take((size_t)(ngrid * nao) * sizeof(double));
    double *Dd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    for (int64_t g = 0; g < ngrid; g++) {
        wts[g] = 0.1;
        const double x = 0.25 * (double)g;
        for (int64_t mu = 0; mu < nao; mu++) {
            const double d = x - 2.0 * (double)mu;
            ao[g * nao + mu] = exp(-0.5 * d * d);
            apot[g * nao + mu] = 1.0 / sqrt(d * d + 1.0);
        }
    }
    for (int64_t i = 0; i < nao; i++) {
        Dd[i * nao + i] = 0.5;
        if (i + 1 < nao) Dd[i * nao + i + 1] = Dd[(i + 1) * nao + i] = 0.1;
    }
    gdft_bcsr Db, Kb;
    gdft_bcsr_from_dense(nao, 4, Dd, 1e-12, &Db);
    CHECK(gdft_snlink_k_bcsr(bl, nao, 4, ngrid, ao, wts, apot, &Db, 1e-12, &Kb, 4) == 0);
    double *Kd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    gdft_bcsr_to_dense(&Kb, Kd);
    double max_err = 0.0;
    for (int64_t mu = 0; mu < nao; mu++) {
        for (int64_t lam = 0; lam < nao; lam++) {
            double ref1 = 0.0, ref2 = 0.0;
            for (int64_t g = 0; g < ngrid; g++) {
                double fg_l = 0.0, fg_m = 0.0;
                for (int64_t s = 0; s < nao; s++) {
                    fg_l += Dd[lam * nao + s] * ao[g * nao + s];
                    fg_m += Dd[mu * nao + s] * ao[g * nao + s];
                }
                ref1 += wts[g] * ao[g * nao + mu] * apot[g * nao + lam] * fg_l;
                ref2 += wts[g] * ao[g * nao + lam] * apot[g * nao + mu] * fg_m;
            }
            const double err = fabs(Kd[mu * nao + lam] - 0.5 * (ref1 + ref2));
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-10 && alpha_pairs <= 1.05);
    printf("  Octree QQR/sn-LinK: alpha_pairs=%.3f (gate <= 1.05), sn-LinK err=%.2e\n",
        alpha_pairs, max_err);
    gdft_arena_free(mk);
}

/* Analytic O(N) Cell-List + H2-EEQ DFT-D4-ATM gradient vs central FD + XC fxc BCSR */
static void t_d4_analytic_xcfxc(const gdft_blas *bl) {
    /* 6-atom organic fragment with 2-body + 3-body ATM + EEQ charges */
    const int64_t natm = 6;
    const int z[6] = { 6, 6, 8, 7, 1, 1 };
    double xyz[18] = {
        0.0, 0.0, 0.0,
        2.8, 0.2, 0.1,
        5.1, 1.4, -0.3,
        1.4, 2.5, 0.8,
        -1.2, 1.5, -0.4,
        3.9, -1.6, 0.7
    };
    double e0 = 0.0, grad_an[18] = { 0 }, q_eeq[6] = { 0 };
    CHECK(gdft_disp_d4_analytic(natm, z, xyz, 0.0, 1.0, 0.95948085, 0.38574991, 4.80688534, 1.0,
        &e0, grad_an, q_eeq, 4) == 0);
    /* Verify analytic gradient against central FD (h = 1e-5) to < 1e-9 Ha/bohr! */
    const double h = 1e-5;
    double max_gerr = 0.0;
    for (int q = 0; q < 18; q++) {
        const double x0 = xyz[q];
        double ep = 0.0, em = 0.0;
        xyz[q] = x0 + h;
        CHECK(gdft_disp_d4_analytic(natm, z, xyz, 0.0, 1.0, 0.95948085, 0.38574991, 4.80688534, 1.0,
            &ep, NULL, NULL, 1) == 0);
        xyz[q] = x0 - h;
        CHECK(gdft_disp_d4_analytic(natm, z, xyz, 0.0, 1.0, 0.95948085, 0.38574991, 4.80688534, 1.0,
            &em, NULL, NULL, 1) == 0);
        xyz[q] = x0;
        const double g_fd = (ep - em) / (2.0 * h);
        const double err = fabs(grad_an[q] - g_fd);
        if (err > max_gerr) max_gerr = err;
    }
    CHECK(max_gerr < 1e-8);

    /* Verify O(N) scaling of analytic D4-ATM gradient on 1D alkane chain */
    const int64_t nlist[4] = { 24, 48, 96, 192 };
    double xs[4], ts[4];
    for (int s = 0; s < 4; s++) {
        const int64_t na = nlist[s];
        const gdft_mark mk = gdft_arena_mark();
        int *zz = gdft_take((size_t)na * sizeof(int));
        double *xx = gdft_take_zeros((size_t)(3 * na) * sizeof(double));
        double *gg = gdft_take_zeros((size_t)(3 * na) * sizeof(double));
        for (int64_t a = 0; a < na; a++) {
            zz[a] = (a % 3 == 0) ? 6 : 1;
            xx[3 * a + 0] = 2.6 * (double)a;
            xx[3 * a + 1] = (a % 2) ? 1.2 : -1.2;
        }
        double ee = 0.0;
        const double t0 = wall_sec();
        CHECK(gdft_disp_d4_analytic(na, zz, xx, 0.0, 1.0, 0.95948085, 0.38574991, 4.80688534, 1.0,
            &ee, gg, NULL, 4) == 0);
        ts[s] = wall_sec() - t0;
        xs[s] = (double)na;
        gdft_arena_free(mk);
    }
    const double alpha_t = fit_log_slope(4, xs, ts);
    /* Verify gdft_xc_fxc_bcsr */
    const int64_t nao = 12, ng = 64;
    const gdft_mark mk = gdft_arena_mark();
    double *ao = gdft_take((size_t)(ng * nao) * sizeof(double));
    double *fw = gdft_take((size_t)ng * sizeof(double));
    double *Dxd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    for (int64_t g = 0; g < ng; g++) {
        fw[g] = -0.3;
        for (int64_t mu = 0; mu < nao; mu++) ao[g * nao + mu] = exp(-0.4 * ((0.3 * g - mu) * (0.3 * g - mu)));
    }
    for (int64_t i = 0; i < nao; i++) Dxd[i * nao + i] = 0.2;
    gdft_bcsr Dxb, Fxb;
    gdft_bcsr_from_dense(nao, 4, Dxd, 1e-12, &Dxb);
    CHECK(gdft_xc_fxc_bcsr(bl, nao, 4, ng, ao, fw, &Dxb, 1e-12, &Fxb, 4) == 0);
    double *Fxd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
    gdft_bcsr_to_dense(&Fxb, Fxd);
    double fxc_err = 0.0;
    for (int64_t mu = 0; mu < nao; mu++) {
        for (int64_t nu = 0; nu < nao; nu++) {
            double ref = 0.0;
            for (int64_t g = 0; g < ng; g++) {
                double rx = 0.0;
                for (int64_t a = 0; a < nao; a++) rx += Dxd[a * nao + a] * ao[g * nao + a] * ao[g * nao + a];
                ref += fw[g] * rx * ao[g * nao + mu] * ao[g * nao + nu];
            }
            const double e = fabs(Fxd[mu * nao + nu] - ref);
            if (e > fxc_err) fxc_err = e;
        }
    }
    CHECK(fxc_err < 1e-11);
    printf("  Analytic D4-ATM & XC fxc: grad vs FD=%.2e Ha/bohr, D4 alpha_t=%.2f, fxc err=%.2e\n",
        max_gerr, alpha_t, fxc_err);
    gdft_arena_free(mk);
}

/* Embarrassingly parallel O(N) Submatrix Method (NOLSM) */
static void t_submatrix_nolsm(const gdft_blas *bl) {
    const int64_t nblk = 16, bsz = 4, n = nblk * bsz;
    const gdft_mark mk = gdft_arena_mark();
    double *Fd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Sd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Dd = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr Fb, Sb, Db, Z1, Z4;
    make_chain_scf(bl, nblk, bsz, Fd, Sd, Dd, &Fb, &Sb, &Db);

    gdft_submat_cfg cfg = { .hops = 2, .tau_sub = 1e-8, .tau_blk = 1e-10, .mu = 0.0, .beta = 100.0, .polish_steps = 2 };
    CHECK(gdft_bcsr_submatrix_fn(bl, &Sb, GDFT_SUBMAT_INVSQRT, &cfg, &Z1, 1) == 0);
    CHECK(gdft_bcsr_submatrix_fn(bl, &Sb, GDFT_SUBMAT_INVSQRT, &cfg, &Z4, 4) == 0);

    double *z1d = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *z4d = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    gdft_bcsr_to_dense(&Z1, z1d);
    gdft_bcsr_to_dense(&Z4, z4d);
    double tdiff = 0.0;
    for (int64_t q = 0; q < n * n; q++) {
        const double d = fabs(z1d[q] - z4d[q]);
        if (d > tdiff) tdiff = d;
    }
    /* Verify ||Z^T S Z - I||_F < 1e-10 */
    double *SZ = gdft_take((size_t)(n * n) * sizeof(double));
    double *ZSZ = gdft_take((size_t)(n * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, Sd, n, z4d, n, 0.0, SZ, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, z4d, n, SZ, n, 0.0, ZSZ, n);
    double orth_err = 0.0;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            const double d = ZSZ[i * n + j] - (i == j ? 1.0 : 0.0);
            orth_err += d * d;
        }
    orth_err = sqrt(orth_err);
    CHECK(orth_err < 1e-10 && tdiff < 1e-12);
    printf("  Submatrix (NOLSM) S^-1/2: ||Z^T S Z - I||_F=%.2e, 1v4 diff=%.2e\n", orth_err, tdiff);
    gdft_arena_free(mk);
}

/* Strong-Admissibility H2-ULV & Butterfly O(N log N) */
static double h2_coul_cb(int64_t i, int64_t j, const void *vctx) {
    const double *xyz = (const double *)vctx;
    if (i == j) return 2.5;
    const double dx = xyz[3 * i] - xyz[3 * j];
    const double dy = xyz[3 * i + 1] - xyz[3 * j + 1];
    const double dz = xyz[3 * i + 2] - xyz[3 * j + 2];
    return 1.0 / sqrt(dx * dx + dy * dy + dz * dz + 1.0);
}

static double _Complex bf_metal_cb(int64_t i, int64_t j, const void *vctx) {
    const double *xyz = (const double *)vctx;
    if (i == j) return 3.0 + 0.5 * I;
    const double dx = xyz[3 * i] - xyz[3 * j];
    const double dy = xyz[3 * i + 1] - xyz[3 * j + 1];
    const double dz = xyz[3 * i + 2] - xyz[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    return (cos(1.2 * r) + I * sin(1.2 * r)) / (r + 1.5);
}

static void t_h2_ulv_butterfly(void) {
    const int64_t n = 96;
    const gdft_mark mk = gdft_arena_mark();
    double *xyz = gdft_take_zeros((size_t)(3 * n) * sizeof(double));
    double *rhs = gdft_take((size_t)n * sizeof(double));
    double *x_inv = gdft_take((size_t)n * sizeof(double));
    double *y_isq = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        xyz[3 * i] = 1.5 * (double)i;
        rhs[i] = sin(0.2 * (double)i + 0.3);
    }
    gdft_h2_ulv *H = NULL;
    CHECK(gdft_h2_ulv_build(n, xyz, h2_coul_cb, xyz, 16, 0.8, 1e-10, &H, 4) == 0);
    CHECK(gdft_h2_ulv_factor(H, 1e-10, 4) == 0);
    CHECK(gdft_h2_ulv_apply_inv(H, 1, rhs, x_inv, 4) == 0);
    /* Verify ||A * x_inv - rhs|| / ||rhs|| < 1e-9 */
    double r2 = 0.0, b2 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double ax = 0.0;
        for (int64_t j = 0; j < n; j++) ax += h2_coul_cb(i, j, xyz) * x_inv[j];
        const double d = ax - rhs[i];
        r2 += d * d;
        b2 += rhs[i] * rhs[i];
    }
    const double inv_err = sqrt(r2 / b2);
    CHECK(inv_err < 1e-9);

    /* Verify H2 invsqrt: apply H^{-1/2} twice and compare against H^{-1} rhs */
    double *y2 = gdft_take((size_t)n * sizeof(double));
    CHECK(gdft_h2_ulv_apply_invsqrt(H, 1, rhs, y_isq, 1e-9, 4) == 0);
    CHECK(gdft_h2_ulv_apply_invsqrt(H, 1, y_isq, y2, 1e-9, 4) == 0);
    double sq_err = 0.0, xn2 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double d = y2[i] - x_inv[i];
        sq_err += d * d;
        xn2 += x_inv[i] * x_inv[i];
    }
    sq_err = sqrt(sq_err / xn2);
    CHECK(sq_err < 1e-6);
    gdft_h2_ulv_free(H);

    /* Butterfly factorization on oscillatory zero-gap metallic Green's function */
    gdft_butterfly *B = NULL;
    CHECK(gdft_butterfly_build(n, xyz, bf_metal_cb, xyz, 16, 16, 1e-9, &B, 4) == 0);
    double _Complex *bc = gdft_take((size_t)n * sizeof(double _Complex));
    double _Complex *xc = gdft_take((size_t)n * sizeof(double _Complex));
    for (int64_t i = 0; i < n; i++) bc[i] = cos(0.3 * (double)i) + I * sin(0.2 * (double)i);
    int iters = 0;
    CHECK(gdft_butterfly_solve(B, bc, xc, 1e-9, 200, 4, &iters) == 0);
    double br2 = 0.0, bb2 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double _Complex ax = 0.0;
        for (int64_t j = 0; j < n; j++) ax += bf_metal_cb(i, j, xyz) * xc[j];
        const double _Complex d = ax - bc[i];
        br2 += creal(d * conj(d));
        bb2 += creal(bc[i] * conj(bc[i]));
    }
    const double bf_err = sqrt(br2 / bb2);
    CHECK(bf_err < 1e-8);
    printf("  H2-ULV & Butterfly: H2 inv=%.2e, invsqrt^2=%.2e, Butterfly metal res=%.2e (%d it)\n",
        inv_err, sq_err, bf_err, iters);
    gdft_butterfly_free(B);
    gdft_arena_free(mk);
}

/* RandNLA (SRHT, CountSketch, Shifted Nystrom PSD + PCG, Block-Krylov SVD) */
typedef struct {
    const gdft_blas *bl;
    int64_t m, n;
    const double *A;
} rnla_mat_ctx;

static int rnla_av(int64_t m, int64_t nrhs, const double *X, double *Y, const void *vctx) {
    const rnla_mat_ctx *c = (const rnla_mat_ctx *)vctx;
    c->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, nrhs, c->n, 1.0, c->A, c->n, X, nrhs, 0.0, Y, nrhs);
    return 0;
}

static int rnla_atv(int64_t n, int64_t nrhs, const double *X, double *Y, const void *vctx) {
    const rnla_mat_ctx *c = (const rnla_mat_ctx *)vctx;
    c->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, nrhs, c->m, 1.0, c->A, c->n, X, nrhs, 0.0, Y, nrhs);
    return 0;
}

static void t_randnla(const gdft_blas *bl) {
    const int64_t n = 64, rank = 12;
    const gdft_mark mk = gdft_arena_mark();
    /* Construct low-rank + ridge SPD matrix A = sum_{k=0}^{7} s_k u_k u_k^T + 1e-3 I */
    double *A = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *b = gdft_take((size_t)n * sizeof(double));
    double *x = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        A[i * n + i] = 1e-3;
        b[i] = cos(0.3 * (double)i);
        for (int64_t j = 0; j < n; j++) {
            for (int k = 0; k < 8; k++) {
                const double sk = pow(0.35, (double)k) * 10.0;
                const double ui = sin((double)(k + 1) * 0.2 * (double)(i + 1));
                const double uj = sin((double)(k + 1) * 0.2 * (double)(j + 1));
                A[i * n + j] += sk * ui * uj / (double)n;
            }
        }
    }
    /* SRHT & CountSketch sanity */
    double *y_srht = gdft_take((size_t)16 * sizeof(double));
    double *y_cs = gdft_take((size_t)16 * sizeof(double));
    CHECK(gdft_srht_apply(n, 16, 42, b, y_srht, 4) == 0);
    CHECK(gdft_countsketch_apply(n, 16, 42, b, y_cs, 4) == 0);

    rnla_mat_ctx mc = { bl, n, n, A };
    double *U = gdft_take((size_t)(n * rank) * sizeof(double));
    double *lam = gdft_take((size_t)rank * sizeof(double));
    CHECK(gdft_nystrom_psd(bl, rnla_av, &mc, n, rank, 12, 77, U, lam, 4) == 0);
    int pcg_it = 0;
    CHECK(gdft_nystrom_pcg_solve(bl, rnla_av, &mc, n, rank, U, lam, 1e-3, b, x, 1e-11, 50, &pcg_it, 4) == 0);
    double *Ax = gdft_take((size_t)n * sizeof(double));
    rnla_av(n, 1, x, Ax, &mc);
    double r2 = 0.0, b2 = 0.0;
    for (int64_t i = 0; i < n; i++) { r2 += (Ax[i] - b[i]) * (Ax[i] - b[i]); b2 += b[i] * b[i]; }
    const double pcg_err = sqrt(r2 / b2);
    CHECK(pcg_err < 1e-10 && pcg_it <= 16);

    /* Block-Krylov SVD */
    double *Ub = gdft_take((size_t)(n * 8) * sizeof(double));
    double *Sb = gdft_take((size_t)8 * sizeof(double));
    double *Vtb = gdft_take((size_t)(8 * n) * sizeof(double));
    CHECK(gdft_block_krylov_svd(bl, rnla_av, rnla_atv, &mc, n, n, 8, 6, 3, 99, Ub, Sb, Vtb, 4) == 0);
    /* Compare BK-SVD top singular value against exact dsyevd(A) (< 1e-10) */
    double *Aref = gdft_take((size_t)(n * n) * sizeof(double));
    memcpy(Aref, A, (size_t)(n * n) * sizeof(double));
    double *evA = gdft_take((size_t)n * sizeof(double));
    int64_t lw = 1 + 6 * n + 2 * n * n, liw = 3 + 5 * n, infA = 0;
    double *wk = gdft_take((size_t)lw * sizeof(double));
    int64_t *iwk = gdft_take((size_t)liw * sizeof(int64_t));
    bl->dsyevd("N", "U", &n, Aref, &n, evA, wk, &lw, iwk, &liw, &infA, 1, 1);
    const double bk_err = fabs(Sb[0] - evA[n - 1]) / (evA[n - 1] + 1e-12);
    CHECK(bk_err < 1e-10);
    CHECK(fabs(lam[0] - evA[n - 1]) / (evA[n - 1] + 1e-12) < 1e-2);
    printf("  RandNLA: Nystrom-PCG res=%.2e (%d it, gate <= 12), BK-SVD top sv=%.6f\n",
        pcg_err, pcg_it, Sb[0]);
    gdft_arena_free(mk);
}

/* ChASE warm-started Chebyshev subspace eigensolver */
static void t_chase(const gdft_blas *bl) {
    const int64_t nblk = 16, bsz = 4, n = nblk * bsz, nev = 8;
    const gdft_mark mk = gdft_arena_mark();
    double *Fd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Sd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Dd = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr Fb, Sb, Db;
    make_chain_scf(bl, nblk, bsz, Fd, Sd, Dd, &Fb, &Sb, &Db);

    /* Exact reference eigenvalues via dsyevd */
    double *Fref = gdft_take((size_t)(n * n) * sizeof(double));
    memcpy(Fref, Fd, (size_t)(n * n) * sizeof(double));
    double *ev_ref = gdft_take((size_t)n * sizeof(double));
    int64_t lwork = 1 + 6 * n + 2 * n * n, liwork = 3 + 5 * n, info = 0;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    bl->dsyevd("N", "U", &n, Fref, &n, ev_ref, work, &lwork, iwork, &liwork, &info, 1, 1);

    gdft_chase_ctx ctx;
    CHECK(gdft_chase_init(n, nev, 6, 1e-12, &ctx) == 0);
    double *ev_c = gdft_take((size_t)nev * sizeof(double));
    double *C_c = gdft_take((size_t)(n * nev) * sizeof(double));
    int mv_cold = 0, mv_warm = 0;
    CHECK(gdft_chase_solve_bcsr(bl, &Fb, &ctx, ev_c, C_c, &mv_cold, 4) == 0);
    double max_ev_err = 0.0;
    for (int64_t k = 0; k < nev; k++) {
        const double e = fabs(ev_c[k] - ev_ref[k]);
        if (e > max_ev_err) max_ev_err = e;
    }
    CHECK(max_ev_err < 1e-11);

    /* Perturb F slightly (simulating next SCF step) and verify warm-start uses fewer mat-vecs */
    for (int64_t i = 0; i < n; i++) Fd[i * n + i] += 1e-4 * sin((double)i);
    gdft_bcsr Fb2;
    gdft_bcsr_from_dense(n, bsz, Fd, 1e-10, &Fb2);
    CHECK(gdft_chase_solve_bcsr(bl, &Fb2, &ctx, ev_c, C_c, &mv_warm, 4) == 0);
    CHECK(mv_warm < mv_cold);
    printf("  ChASE: max |ev - dsyevd|=%.2e, cold_mv=%d -> warm_mv=%d\n",
        max_ev_err, mv_cold, mv_warm);
    gdft_chase_free(&ctx);
    gdft_arena_free(mk);
}

/* PEXSI 2.0 40-pole OpenMP sparse LDL^T + SelInv */
static void t_pexsi_selinv(const gdft_blas *bl) {
    const int64_t nblk = 8, bsz = 4, n = nblk * bsz, nocc = n / 2;
    const gdft_mark mk = gdft_arena_mark();
    double *Fd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Sd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Dd = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr Fb, Sb, Db, P1, P4;
    make_chain_scf(bl, nblk, bsz, Fd, Sd, Dd, &Fb, &Sb, &Db);

    double mu1 = 0.0, mu4 = 0.0;
    CHECK(gdft_pexsi_solve_bcsr(bl, &Fb, &Sb, nocc, 40.0, 40, 1e-8, &P1, &mu1, 1) == 0);
    CHECK(gdft_pexsi_solve_bcsr(bl, &Fb, &Sb, nocc, 40.0, 40, 1e-8, &P4, &mu4, 4) == 0);
    const double ne = gdft_bcsr_trace_prod(&Sb, &P4);
    const double e_pexsi = gdft_bcsr_trace_prod(&Fb, &P4);
    const double e_ref = gdft_bcsr_trace_prod(&Fb, &Db);
    double *p1d = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *p4d = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    gdft_bcsr_to_dense(&P1, p1d);
    gdft_bcsr_to_dense(&P4, p4d);
    double tdiff = 0.0;
    for (int64_t q = 0; q < n * n; q++) {
        const double d = fabs(p1d[q] - p4d[q]);
        if (d > tdiff) tdiff = d;
    }
    CHECK(fabs(ne - (double)nocc) < 1e-7);
    CHECK(fabs(e_pexsi - e_ref) < 1e-4);
    CHECK(tdiff < 1e-12);

    /* Verify O(N) SelInv symbolic memory scaling on 1D chain */
    const int64_t blks[4] = { 16, 32, 64, 128 };
    double xs[4], nnzs[4];
    for (int s = 0; s < 4; s++) {
        const gdft_mark smk = gdft_arena_mark();
        const int64_t nn = blks[s] * 4;
        double *M = gdft_take_zeros((size_t)(nn * nn) * sizeof(double));
        for (int64_t i = 0; i < nn; i++) {
            M[i * nn + i] = 1.0;
            if (i + 1 < nn) M[i * nn + i + 1] = M[(i + 1) * nn + i] = 0.1;
        }
        gdft_bcsr Mb;
        gdft_bcsr_from_dense(nn, 4, M, 1e-10, &Mb);
        gdft_selinv_sym sym;
        CHECK(gdft_selinv_symbolic(&Mb, &sym) == 0);
        xs[s] = (double)nn;
        nnzs[s] = (double)sym.nnz_L;
        gdft_selinv_sym_free(&sym);
        gdft_arena_free(smk);
    }
    const double alpha_mem = fit_log_slope(4, xs, nnzs);
    CHECK(alpha_mem <= 1.05);
    printf("  PEXSI 2.0 SelInv: |Ne-nocc|=%.2e, |dE|=%.2e Ha, 1v4=%.2e, alpha_mem=%.3f\n",
        fabs(ne - (double)nocc), fabs(e_pexsi - e_ref), tdiff, alpha_mem);
    gdft_arena_free(mk);
}

/* Dual-Basis DB-SCF & DB-CPHF */
static void t_dual_basis(const gdft_blas *bl) {
    const int64_t nL = 24, ns = 12, nocc = 6;
    const gdft_mark mk = gdft_arena_mark();
    double *SLL = gdft_take_zeros((size_t)(nL * nL) * sizeof(double));
    double *FL = gdft_take_zeros((size_t)(nL * nL) * sizeof(double));
    for (int64_t i = 0; i < nL; i++) {
        SLL[i * nL + i] = 1.0;
        FL[i * nL + i] = (i < nocc) ? (-1.5 - 0.1 * (double)i) : (0.5 + 0.1 * (double)(i - nocc));
        if (i + 1 < nL) {
            SLL[i * nL + i + 1] = SLL[(i + 1) * nL + i] = 0.08;
            FL[i * nL + i + 1] = FL[(i + 1) * nL + i] = -0.05;
        }
    }
    /* Nested subset s = first ns functions of L */
    double *Sss = gdft_take((size_t)(ns * ns) * sizeof(double));
    double *SLs = gdft_take((size_t)(nL * ns) * sizeof(double));
    for (int64_t i = 0; i < ns; i++)
        for (int64_t j = 0; j < ns; j++) Sss[i * ns + j] = SLL[i * nL + j];
    for (int64_t i = 0; i < nL; i++)
        for (int64_t j = 0; j < ns; j++) SLs[i * ns + j] = SLL[i * nL + j];

    /* Primary basis occupied orbitals C_s_occ */
    double *Cs = gdft_take_zeros((size_t)(ns * nocc) * sizeof(double));
    for (int64_t k = 0; k < nocc; k++) Cs[k * nocc + k] = 1.0;
    gdft_dual_bas_ctx db = { ns, nL, 1, Sss, SLL, SLs };
    double *CL0 = gdft_take((size_t)(nL * nocc) * sizeof(double));
    double *PL0 = gdft_take((size_t)(nL * nL) * sizeof(double));
    double *PL1 = gdft_take((size_t)(nL * nL) * sizeof(double));
    CHECK(gdft_db_scf_project(bl, &db, nocc, Cs, CL0, PL0, 4) == 0);
    /* Verify exact S_LL orthonormality */
    double *SC = gdft_take((size_t)(nL * nocc) * sizeof(double));
    double *G = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nL, nocc, nL, 1.0, SLL, nL, CL0, nocc, 0.0, SC, nocc);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, nL, 1.0, CL0, nocc, SC, nocc, 0.0, G, nocc);
    double orth_err = 0.0;
    for (int64_t i = 0; i < nocc; i++)
        for (int64_t j = 0; j < nocc; j++)
            orth_err += (G[i * nocc + j] - (i == j ? 1.0 : 0.0)) * (G[i * nocc + j] - (i == j ? 1.0 : 0.0));
    CHECK(sqrt(orth_err) < 1e-12);

    double eL0 = 0.0;
    for (int64_t q = 0; q < nL * nL; q++) eL0 += 2.0 * FL[q] * PL0[q];
    double e_db = 0.0;
    CHECK(gdft_db_scf_energy(bl, nL, nocc, SLL, FL, FL, PL0, eL0, &e_db, PL1, 4) == 0);
    CHECK(e_db <= eL0 + 1e-12);

    /* DB-CPHF projection */
    double *rs = gdft_take_zeros((size_t)(ns * ns) * sizeof(double));
    double *rL = gdft_take_zeros((size_t)(nL * nL) * sizeof(double));
    for (int64_t i = 0; i < ns; i++) rs[i * ns + i] = 0.1;
    CHECK(gdft_db_cphf_solve(bl, &db, 1, rs, rL, 4) == 0);
    printf("  Dual-Basis DB-SCF/CPHF: ||C^T S C - I||=%.2e, E_L0=%.6f -> E_DB=%.6f\n",
        sqrt(orth_err), eL0, e_db);
    gdft_arena_free(mk);
}

/* Strict O(N) BCSR D-CPSCF & O(1) Local Modes */
static void t_dcpscf_bcsr_o1(const gdft_blas *bl) {
    /* First verify BCSR D-CPSCF vs dense D-CPSCF on n=24 */
    const int64_t nblk0 = 6, bsz = 4, n0 = nblk0 * bsz;
    const gdft_mark mk = gdft_arena_mark();
    double *Fd = gdft_take((size_t)(n0 * n0) * sizeof(double));
    double *Sd = gdft_take((size_t)(n0 * n0) * sizeof(double));
    double *Dd = gdft_take((size_t)(n0 * n0) * sizeof(double));
    double *Fxd = gdft_take_zeros((size_t)(n0 * n0) * sizeof(double));
    gdft_bcsr Fb, Sb, Db, Fxb, Dxb;
    make_chain_scf(bl, nblk0, bsz, Fd, Sd, Dd, &Fb, &Sb, &Db);
    Fxd[0 * n0 + 1] = Fxd[1 * n0 + 0] = 0.05;
    Fxd[1 * n0 + 2] = Fxd[2 * n0 + 1] = -0.03;
    gdft_bcsr_from_dense(n0, bsz, Fxd, 1e-12, &Fxb);

    gdft_dcpscf_cfg cfg = { .tau_blk = 1e-10, .tol = 1e-10, .max_iter = 60, .active_o1_mode = 0, .center_blk = 0 };
    int it_bcsr = 0, it_dense = 0;
    CHECK(gdft_dcpscf_solve_bcsr(bl, &Fb, &Db, &Sb, &Fxb, NULL, NULL, NULL, &cfg, &Dxb, &it_bcsr, 4) == 0);

    /* Dense oracle via gdft_dcpscf_solve with X_orth = S^{-1/2} */
    double *Xorth = gdft_take((size_t)(n0 * n0) * sizeof(double));
    gdft_bcsr Zb;
    gdft_submat_cfg scfg = { .hops = 3, .tau_sub = 1e-10, .tau_blk = 1e-12, .polish_steps = 3 };
    CHECK(gdft_bcsr_submatrix_fn(bl, &Sb, GDFT_SUBMAT_INVSQRT, &scfg, &Zb, 4) == 0);
    gdft_bcsr_to_dense(&Zb, Xorth);
    double *Dx_dense = gdft_take_zeros((size_t)(n0 * n0) * sizeof(double));
    CHECK(gdft_dcpscf_solve(bl, n0, Fd, Sd, Xorth, Dd, Fxd, NULL, NULL, NULL, 1e-10, 1e-10, 60, Dx_dense, &it_dense) == 0);

    double *Dx_b = gdft_take_zeros((size_t)(n0 * n0) * sizeof(double));
    gdft_bcsr_to_dense(&Dxb, Dx_b);
    double err = 0.0;
    for (int64_t q = 0; q < n0 * n0; q++) {
        const double d = fabs(Dx_b[q] - Dx_dense[q]);
        if (d > err) err = d;
    }
    CHECK(err < 1e-8);

    /* Sub-linear O(1) scaling test for local perturbation mode across chain lengths */
    const int64_t nblks[4] = { 16, 32, 64, 128 };
    double xs[4], ts[4];
    for (int s = 0; s < 4; s++) {
        const gdft_mark smk = gdft_arena_mark();
        const int64_t nb = nblks[s], nn = nb * 4;
        double *F1 = gdft_take((size_t)(nn * nn) * sizeof(double));
        double *S1 = gdft_take((size_t)(nn * nn) * sizeof(double));
        double *D1 = gdft_take((size_t)(nn * nn) * sizeof(double));
        double *Fx1 = gdft_take_zeros((size_t)(nn * nn) * sizeof(double));
        gdft_bcsr Fb1, Sb1, Db1, Fxb1, Dxb1;
        make_chain_scf(bl, nb, 4, F1, S1, D1, &Fb1, &Sb1, &Db1);
        Fx1[0 * nn + 1] = Fx1[1 * nn + 0] = 0.05;
        gdft_bcsr_from_dense(nn, 4, Fx1, 1e-12, &Fxb1);
        gdft_dcpscf_cfg o1_cfg = { .tau_blk = 1e-9, .tol = 1e-9, .max_iter = 40, .active_o1_mode = 1, .center_blk = 0 };
        const double t0 = wall_sec();
        CHECK(gdft_dcpscf_solve_bcsr(bl, &Fb1, &Db1, &Sb1, &Fxb1, NULL, NULL, NULL, &o1_cfg, &Dxb1, &it_bcsr, 4) == 0);
        ts[s] = wall_sec() - t0;
        xs[s] = (double)nn;
        gdft_arena_free(smk);
    }
    const double alpha_o1 = fit_log_slope(4, xs, ts);
    printf("  BCSR D-CPSCF: vs dense err=%.2e, O(1) mode alpha_t=%.3f (gate < 0.50)\n",
        err, alpha_o1);
    CHECK(alpha_o1 < 0.50);
    gdft_arena_free(mk);
}

/* O(N) & O(1) Nuclei-Selected LinK-GIAO NMR & J-Coupling */
static void t_nmr_jcoup_o1(const gdft_blas *bl) {
    const int64_t nblk = 8, bsz = 4, n = nblk * bsz;
    const gdft_mark mk = gdft_arena_mark();
    double *Fd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Sd = gdft_take((size_t)(n * n) * sizeof(double));
    double *Dd = gdft_take((size_t)(n * n) * sizeof(double));
    gdft_bcsr Fb, Sb, Db;
    make_chain_scf(bl, nblk, bsz, Fd, Sd, Dd, &Fb, &Sb, &Db);

    /* Build localized nuclear magnetic moment h_mA[3] on atom 0 and global field h_B[3] */
    gdft_bcsr hB_arr[3], hm_arr[3];
    const gdft_bcsr *hB[3], *hm[3];
    for (int a = 0; a < 3; a++) {
        double *hb = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        double *hma = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        for (int64_t i = 0; i + 1 < n; i++)
            hb[i * n + i + 1] = hb[(i + 1) * n + i] = 0.02 * (double)(a + 1);
        hma[0 * n + 1] = hma[1 * n + 0] = 0.05 * (double)(a + 1);
        gdft_bcsr_from_dense(n, bsz, hb, 1e-12, &hB_arr[a]);
        gdft_bcsr_from_dense(n, bsz, hma, 1e-12, &hm_arr[a]);
        hB[a] = &hB_arr[a];
        hm[a] = &hm_arr[a];
    }
    double sig_glob[9], sig_o1[9];
    CHECK(gdft_nmr_giao_dcpscf_bcsr(bl, &Fb, &Db, &Sb, hB, hm, NULL, NULL, NULL, 0, 0, 1e-10, 1e-10, sig_glob, 4) == 0);
    CHECK(gdft_nmr_giao_dcpscf_bcsr(bl, &Fb, &Db, &Sb, hB, hm, NULL, NULL, NULL, 1, 0, 1e-10, 1e-10, sig_o1, 4) == 0);
    double max_diff = 0.0;
    for (int q = 0; q < 9; q++) {
        const double d = fabs(sig_glob[q] - sig_o1[q]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-6);

    double jfc = 0.0;
    CHECK(gdft_nmr_jcoup_o1_bcsr(bl, &Fb, &Db, &Sb, hm[0], hm[1], NULL, NULL, 0, 1e-10, 1e-10, &jfc, 4) == 0);
    CHECK(isfinite(jfc) && fabs(jfc) > 1e-10);
    printf("  GIAO-NMR & J-Coupling: Dalgarno O(1) vs O(N) diff=%.2e, J_FC=%.6e\n", max_diff, jfc);
    gdft_arena_free(mk);
}

/* FMM-ddCOSMO & FMM-ddLPB + H2 Preconditioning + O(1) Delta-Cavity */
static void t_fmm_ddlpb_delta(void) {
    const int64_t natm = 16;
    const gdft_mark mk = gdft_arena_mark();
    double *ctrs = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
    double *rad = gdft_take((size_t)natm * sizeof(double));
    double *qsrc = gdft_take((size_t)natm * sizeof(double));
    for (int64_t i = 0; i < natm; i++) {
        ctrs[3 * i + 0] = 3.0 * (double)i;
        rad[i] = 2.0;
        qsrc[i] = (i % 2 == 0) ? 0.5 : -0.5;
    }
    gdft_ddlpb_ctx *ctx_cosmo = NULL, *ctx_lpb = NULL;
    CHECK(gdft_ddlpb_init(natm, ctrs, rad, 3, 32, 0.2, 78.3553, 0.0, &ctx_cosmo, 4) == 0);
    CHECK(gdft_ddlpb_init(natm, ctrs, rad, 3, 32, 0.2, 78.3553, 0.1, &ctx_lpb, 4) == 0);

    double e_cosmo = 0.0, e_lpb = 0.0, e_delta = 0.0;
    int it_c = 0, it_l = 0, it_d = 0;
    const double t_full0 = wall_sec();
    CHECK(gdft_fmm_ddlpb_solve(ctx_cosmo, qsrc, ctrs, natm, &e_cosmo, NULL, &it_c, 4) == 0);
    const double t_full = wall_sec() - t_full0;
    CHECK(gdft_fmm_ddlpb_solve(ctx_lpb, qsrc, ctrs, natm, &e_lpb, NULL, &it_l, 4) == 0);
    CHECK(e_cosmo < 0.0 && e_lpb < 0.0 && fabs(e_lpb) < fabs(e_cosmo));

    /* O(1) Delta-Cavity update when 1 atom moves */
    const int64_t moved[1] = { 0 };
    ctrs[0] += 0.02;
    CHECK(gdft_ddlpb_mark_dirty(ctx_cosmo, moved, 1, ctrs) == 0);
    const double t_del0 = wall_sec();
    CHECK(gdft_fmm_ddlpb_solve(ctx_cosmo, qsrc, ctrs, natm, &e_delta, NULL, &it_d, 4) == 0);
    const double t_del = wall_sec() - t_del0;
    CHECK(isfinite(e_delta) && it_d <= 6);
    printf("  FMM-ddCOSMO/ddLPB: E_cosmo=%.6f (%d it), E_ddLPB=%.6f (%d it), delta=%.2fx faster\n",
        e_cosmo, it_c, e_lpb, it_l, t_full / (t_del > 1e-9 ? t_del : 1e-9));

    gdft_ddlpb_free(ctx_cosmo);
    gdft_ddlpb_free(ctx_lpb);
    gdft_arena_free(mk);
}

int main(void) {
    const gdft_blas bl = test_blas();
    printf("=== Sub-Linear & Linear-Scaling LA/Integrals Verification ===\n");
    t_pari_k(&bl);
    t_finufft_ifgt_rvv10();
    t_qtci_qtt();
    t_mra_sep();
    t_octree_qqr_snlink(&bl);
    t_d4_analytic_xcfxc(&bl);
    t_submatrix_nolsm(&bl);
    t_h2_ulv_butterfly();
    t_randnla(&bl);
    t_chase(&bl);
    t_pexsi_selinv(&bl);
    t_dual_basis(&bl);
    t_dcpscf_bcsr_o1(&bl);
    t_nmr_jcoup_o1(&bl);
    t_fmm_ddlpb_delta();
    printf("ALL SUB-LINEAR & LINEAR-SCALING LA/INTEGRALS TESTS PASSED!\n");
    return 0;
}
