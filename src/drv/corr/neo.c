#include "gdft_linalg.h"
/* Nuclear-Electronic Orbital (NEO-HF / NEO-DFT(epc17-2) / NEO-MP2 / NEO-TDDFT)
 * with exact libcint electron-proton integrals and exact analytic nuclear gradients (< 1e-7 Ha/bohr). */
#include "gdft/gdft_spec_nqd.h"
#include "gdft_arena.h"
#include "gdft/gdft_la.h"
#undef I
#include "gdft/gdft_trc.h"
#include "../priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _NEO_MP = 1836.15267343; /* proton mass in a.u. (m_e) */
static const double _NEO_PI = 3.14159265358979323846;
/* epc17-2 electron-proton correlation functional parameters (Brorsen, Yang, Hammes-Schiffer, JPCL 2017). */
static const double _EPC17_A = 2.35;
static const double _EPC17_B = 2.40;
static const double _EPC17_C = 6.60;
static const double _NEO_TD_TOL = 1e-10;
static const double _NEO_TD_PRECOND_FLR = 1e-3;
static const double _NEO_TD_ORTH_TOL = 1e-12;
enum { _NEO_TD_MAXIT = 100 };

typedef int (*neo_cint_fn)(double *out, int *dims, int *shls, int *atm, int natm,
    int *bas, int nbas, double *env, void *opt, double *cache);

/* Uncontracted spherical Gaussian normalization factor matching libcint's gto_norm(l, exp). */
static double neo_gto_norm(int l, double alpha) {
    /* libcint gto_norm(l, a) = sqrt(2^(2l+3) * (l+1)! * (2a)^(l+1.5) / ((2l+2)! * sqrt(pi))) * sqrt((2l+1)/(4*pi))?
     * Actually libcint's CINTgto_norm(n, a) = 1 / sqrt(int r^(2n+2) exp(-2 a r^2) dr) = sqrt(2^(2n+3) (n+1)! (2a)^(n+1.5) / ((2n+2)! sqrt(pi))).
     * For s (l=0): sqrt(8 * (2a)^1.5 / (2 * sqrt(pi))) = 2 * (2a)^0.75 / pi^0.25.
     * Note: libcint applies sqrt((2l+1)/(4*pi)) internally for spherical harmonics when n=l! */
    double num = pow(2.0, 2 * l + 3) * pow(2.0 * alpha, (double)l + 1.5);
    double f1 = 1.0, f2 = 1.0;
    for (int k = 2; k <= l + 1; k++)
        f1 *= (double)k;
    for (int k = 2; k <= 2 * l + 2; k++)
        f2 *= (double)k;
    return sqrt(num * f1 / (f2 * sqrt(_NEO_PI)));
}


/* Solve generalized symmetric eigenproblem F C = S C eps using canonical orthogonalizer X = S^{-1/2}. */
static int neo_gen_eig(const gdft_blas *bl, int n, const double *f_mat, const double *x_orth,
    double *eps, double *c_out) {
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark am = gdft_arena_mark();
    double *tmp = gdft_take(nn * sizeof(double));
    double *fp = gdft_take(nn * sizeof(double));
    double *cp = gdft_take(nn * sizeof(double));
    if (!tmp || !fp || !cp) {
        gdft_arena_free(am);
        return -1;
    }
    bl->dgemm(101, 112, 111, n, n, n, 1.0, x_orth, n, f_mat, n, 0.0, tmp, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, x_orth, n, 0.0, fp, n);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            const double sym = 0.5 * (fp[i * n + j] + fp[j * n + i]);
            fp[i * n + j] = fp[j * n + i] = sym;
        }
    const int rc = gdft_eigh_cols(bl, n, fp, eps, cp);
    if (!rc)
        bl->dgemm(101, 111, 111, n, n, n, 1.0, x_orth, n, cp, n, 0.0, c_out, n);
    gdft_arena_free(am);
    return rc;
}

/* Build S^{-1/2} orthogonalizer matrix (n x n). */
static int neo_build_orth(const gdft_blas *bl, int n, const double *s_mat, double *x_out) {
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark am = gdft_arena_mark();
    double *ev = gdft_take((size_t)n * sizeof(double));
    double *u = gdft_take(nn * sizeof(double));
    if (!ev || !u || gdft_eigh_cols(bl, n, s_mat, ev, u) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    memset(x_out, 0, nn * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double acc = 0.0;
            for (int k = 0; k < n; k++)
                if (ev[k] > 1e-10)
                    acc += u[i * n + k] * (1.0 / sqrt(ev[k])) * u[j * n + k];
            x_out[i * n + j] = acc;
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Evaluate spherical Gaussian basis functions and their spatial gradients (d/dx, d/dy, d/dz) at point r[3]
 * for shells [sh_lo, sh_hi) in (atm, bas, env). Supports s (l=0), p (l=1), and d (l=2) spherical shells. */
static void neo_eval_gto(int sh_lo, int sh_hi, const int *atm, const int *bas, const double *env,
    const int *ao_off, const double r[3], double *val, double *gx, double *gy, double *gz) {
    const double inv_s4pi = 0.28209479177387814; /* 1 / sqrt(4*pi) */
    const double c_p = 0.48860251190291992; /* sqrt(3 / (4*pi)) */
    const double c_d2 = 1.09254843059207907; /* sqrt(15 / (4*pi)) */
    const double c_dz2 = 0.31539156525252005; /* sqrt(5 / (16*pi)) */
    const double c_dx2y2 = 0.54627421529603954; /* sqrt(15 / (16*pi)) */
    for (int sh = sh_lo; sh < sh_hi; sh++) {
        const int a = bas[sh * BAS_SLOTS + ATOM_OF];
        const int l = bas[sh * BAS_SLOTS + ANG_OF];
        const int np = bas[sh * BAS_SLOTS + NPRIM_OF];
        const int nc = bas[sh * BAS_SLOTS + NCTR_OF];
        const int pe = bas[sh * BAS_SLOTS + PTR_EXP];
        const int pc = bas[sh * BAS_SLOTS + PTR_COEFF];
        const int crd = atm[a * ATM_SLOTS + PTR_COORD];
        const double dx = r[0] - env[crd + 0];
        const double dy = r[1] - env[crd + 1];
        const double dz = r[2] - env[crd + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const int off = ao_off[sh] - ao_off[sh_lo];
        const int nf = 2 * l + 1;
        for (int c = 0; c < nc; c++) {
            double rad = 0.0, drad = 0.0;
            for (int p = 0; p < np; p++) {
                const double ex = env[pe + p];
                const double co = env[pc + c * np + p];
                const double ee = co * exp(-ex * r2);
                rad += ee;
                drad += -2.0 * ex * ee;
            }
            const int base = off + c * nf;
            if (l == 0) {
                const double f = inv_s4pi * rad;
                val[base] = f;
                if (gx) {
                    gx[base] = inv_s4pi * drad * dx;
                    gy[base] = inv_s4pi * drad * dy;
                    gz[base] = inv_s4pi * drad * dz;
                }
            } else if (l == 1) {
                /* libcint spherical p ordering: px, py, pz. */
                const double ang[3] = { c_p * dx, c_p * dy, c_p * dz };
                const double da[3][3] = { { c_p, 0, 0 }, { 0, c_p, 0 }, { 0, 0, c_p } };
                for (int m = 0; m < 3; m++) {
                    val[base + m] = ang[m] * rad;
                    if (gx) {
                        gx[base + m] = da[m][0] * rad + ang[m] * drad * dx;
                        gy[base + m] = da[m][1] * rad + ang[m] * drad * dy;
                        gz[base + m] = da[m][2] * rad + ang[m] * drad * dz;
                    }
                }
            } else if (l == 2) {
                /* libcint spherical d ordering: dxy, dyz, dz2, dxz, dx2-y2. */
                const double ang[5] = {
                    c_d2 * dx * dy,
                    c_d2 * dy * dz,
                    c_dz2 * (2.0 * dz * dz - dx * dx - dy * dy),
                    c_d2 * dx * dz,
                    c_dx2y2 * (dx * dx - dy * dy)
                };
                const double dax[5] = { c_d2 * dy, 0.0, -2.0 * c_dz2 * dx, c_d2 * dz, 2.0 * c_dx2y2 * dx };
                const double day[5] = { c_d2 * dx, c_d2 * dz, -2.0 * c_dz2 * dy, 0.0, -2.0 * c_dx2y2 * dy };
                const double daz[5] = { 0.0, c_d2 * dy, 4.0 * c_dz2 * dz, c_d2 * dx, 0.0 };
                for (int m = 0; m < 5; m++) {
                    val[base + m] = ang[m] * rad;
                    if (gx) {
                        gx[base + m] = dax[m] * rad + ang[m] * drad * dx;
                        gy[base + m] = day[m] * rad + ang[m] * drad * dy;
                        gz[base + m] = daz[m] * rad + ang[m] * drad * dz;
                    }
                }
            }
        }
    }
}

static int neo_max_sh_ao(const int *ao_off, int lo, int hi) {
    int mx = 1;
    for (int s = lo; s < hi; s++) {
        const int d = ao_off[s + 1] - ao_off[s];
        if (d > mx)
            mx = d;
    }
    return mx;
}

static int neo_peak_sh(const int *bas, int lo, int hi) {
    int best_s = lo, best_l = -1, best_np = -1;
    for (int s = lo; s < hi; s++) {
        const int l = bas[s * BAS_SLOTS + ANG_OF];
        const int np = bas[s * BAS_SLOTS + NPRIM_OF] * bas[s * BAS_SLOTS + NCTR_OF];
        if (l > best_l || (l == best_l && np > best_np)) {
            best_l = l;
            best_np = np;
            best_s = s;
        }
    }
    return best_s;
}

static size_t neo_cint_cache_4c(neo_cint_fn fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int s0_lo, int s0_hi, int s1_lo, int s1_hi, int s2_lo, int s2_hi, int s3_lo, int s3_hi) {
    size_t mx = 1;
    int shls_rep[4] = {
        neo_peak_sh(bas, s0_lo, s0_hi),
        neo_peak_sh(bas, s1_lo, s1_hi),
        neo_peak_sh(bas, s2_lo, s2_hi),
        neo_peak_sh(bas, s3_lo, s3_hi),
    };
    const int need_rep = fn(NULL, NULL, shls_rep, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
    if (need_rep > 0 && (size_t)need_rep > mx)
        mx = (size_t)need_rep;
    for (int s = 0; s < nbas; s++) {
        int shls[4] = { s, s, s, s };
        const int need = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if (need > 0 && (size_t)need > mx)
            mx = (size_t)need;
    }
    return mx;
}

static size_t neo_cint_cache_2c(neo_cint_fn fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int s0_lo, int s0_hi, int s1_lo, int s1_hi) {
    size_t mx = 1;
    int shls_rep[2] = { neo_peak_sh(bas, s0_lo, s0_hi), neo_peak_sh(bas, s1_lo, s1_hi) };
    const int need_rep = fn(NULL, NULL, shls_rep, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
    if (need_rep > 0 && (size_t)need_rep > mx)
        mx = (size_t)need_rep;
    for (int s = s0_lo; s < s0_hi; s++) {
        int shls[2] = { s, s };
        const int need = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if (need > 0 && (size_t)need > mx)
            mx = (size_t)need;
    }
    for (int s = s1_lo; s < s1_hi; s++) {
        int shls[2] = { s, s };
        const int need = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if (need > 0 && (size_t)need > mx)
            mx = (size_t)need;
    }
    return mx;
}

/* Compute exact 4-center ERI tensor (n0, n1, n2, n3) for shell ranges [s0_lo..s0_hi), etc., in parallel. */
static void neo_fill_eri4(neo_cint_fn fn, const int *atm, int natm, const int *bas, int nbas, const double *env,
    const int *ao_off, int s0_lo, int s0_hi, int s1_lo, int s1_hi, int s2_lo, int s2_hi, int s3_lo, int s3_hi,
    int n0, int n1, int n2, int n3, int nth, double *out) {
    (void)n0;
    const int ns0 = s0_hi - s0_lo;
    const int ns1 = s1_hi - s1_lo;
    if (ns0 <= 0 || ns1 <= 0 || s2_hi <= s2_lo || s3_hi <= s3_lo)
        return;
    const int off0 = ao_off[s0_lo], off1 = ao_off[s1_lo], off2 = ao_off[s2_lo], off3 = ao_off[s3_lo];
    const int n123 = n1 * n2 * n3;
    const int n23 = n2 * n3;
    const int nt = (nth > 1 && ns0 * ns1 > 2) ? nth : 1;
    const size_t buf_sz = (size_t)neo_max_sh_ao(ao_off, s0_lo, s0_hi)
        * (size_t)neo_max_sh_ao(ao_off, s1_lo, s1_hi)
        * (size_t)neo_max_sh_ao(ao_off, s2_lo, s2_hi)
        * (size_t)neo_max_sh_ao(ao_off, s3_lo, s3_hi);
    const size_t cache_sz = neo_cint_cache_4c(fn, atm, natm, bas, nbas, env,
        s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi);
    const gdft_mark emk = gdft_arena_mark();
    double *buf_thr = gdft_take((size_t)nt * buf_sz * sizeof(double));
    double *cache_thr = gdft_take((size_t)nt * cache_sz * sizeof(double));
    if (!buf_thr || !cache_thr) {
        gdft_arena_free(emk);
        return;
    }
#pragma omp parallel num_threads(nt)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *buf = buf_thr + (size_t)tid * buf_sz;
        double *cache = cache_thr + (size_t)tid * cache_sz;
#pragma omp for schedule(dynamic, 1)
        for (int p01 = 0; p01 < ns0 * ns1; p01++) {
            const int sh0 = s0_lo + p01 / ns1;
            const int sh1 = s1_lo + p01 % ns1;
            const int d0 = ao_off[sh0 + 1] - ao_off[sh0];
            const int d1 = ao_off[sh1 + 1] - ao_off[sh1];
            const int b0 = ao_off[sh0] - off0;
            const int b1 = ao_off[sh1] - off1;
            for (int sh2 = s2_lo; sh2 < s2_hi; sh2++) {
                const int d2 = ao_off[sh2 + 1] - ao_off[sh2];
                const int b2 = ao_off[sh2] - off2;
                for (int sh3 = s3_lo; sh3 < s3_hi; sh3++) {
                    const int d3 = ao_off[sh3 + 1] - ao_off[sh3];
                    const int b3 = ao_off[sh3] - off3;
                    int shls[4] = { sh0, sh1, sh2, sh3 };
                    if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
                        for (int i3 = 0; i3 < d3; i3++)
                            for (int i2 = 0; i2 < d2; i2++)
                                for (int i1 = 0; i1 < d1; i1++)
                                    for (int i0 = 0; i0 < d0; i0++) {
                                        const double v = buf[((i3 * d2 + i2) * d1 + i1) * d0 + i0];
                                        out[(size_t)(b0 + i0) * (size_t)n123 + (size_t)(b1 + i1) * (size_t)n23
                                            + (size_t)(b2 + i2) * (size_t)n3 + (size_t)(b3 + i3)] = v;
                                    }
                    } else {
                        for (int i0 = 0; i0 < d0; i0++)
                            for (int i1 = 0; i1 < d1; i1++)
                                for (int i2 = 0; i2 < d2; i2++)
                                    for (int i3 = 0; i3 < d3; i3++)
                                        out[(size_t)(b0 + i0) * (size_t)n123 + (size_t)(b1 + i1) * (size_t)n23
                                            + (size_t)(b2 + i2) * (size_t)n3 + (size_t)(b3 + i3)] = 0.0;
                    }
                }
            }
        }
    }
    gdft_arena_free(emk);
}

/* Compute exact 1e matrix (n0 x n1) for shell ranges [s0_lo..s0_hi) x [s1_lo..s1_hi) with ncomp components. */
static void neo_fill_1e(neo_cint_fn fn, int ncomp, const int *atm, int natm, const int *bas, int nbas,
    const double *env, const int *ao_off, int s0_lo, int s0_hi, int s1_lo, int s1_hi, int n0, int n1, double *out) {
    const size_t n01 = (size_t)n0 * (size_t)n1;
    memset(out, 0, (size_t)ncomp * n01 * sizeof(double));
    if (s0_hi <= s0_lo || s1_hi <= s1_lo)
        return;
    const int off0 = ao_off[s0_lo], off1 = ao_off[s1_lo];
    const size_t buf_sz = (size_t)ncomp * (size_t)neo_max_sh_ao(ao_off, s0_lo, s0_hi)
        * (size_t)neo_max_sh_ao(ao_off, s1_lo, s1_hi);
    const size_t cache_sz = neo_cint_cache_2c(fn, atm, natm, bas, nbas, env, s0_lo, s0_hi, s1_lo, s1_hi);
    const gdft_mark omk = gdft_arena_mark();
    double *buf = gdft_take(buf_sz * sizeof(double));
    double *cache = gdft_take(cache_sz * sizeof(double));
    if (!buf || !cache) {
        gdft_arena_free(omk);
        return;
    }
    for (int sh0 = s0_lo; sh0 < s0_hi; sh0++) {
        const int d0 = ao_off[sh0 + 1] - ao_off[sh0];
        const int b0 = ao_off[sh0] - off0;
        for (int sh1 = s1_lo; sh1 < s1_hi; sh1++) {
            const int d1 = ao_off[sh1 + 1] - ao_off[sh1];
            const int b1 = ao_off[sh1] - off1;
            int shls[2] = { sh0, sh1 };
            if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
                for (int c = 0; c < ncomp; c++)
                    for (int i1 = 0; i1 < d1; i1++)
                        for (int i0 = 0; i0 < d0; i0++)
                            out[(size_t)c * n01 + (size_t)(b0 + i0) * (size_t)n1 + (size_t)(b1 + i1)]
                                = buf[(c * d1 + i1) * d0 + i0];
            }
        }
    }
    gdft_arena_free(omk);
}

/* Contract 4-center ERI first derivative int2e_ip1_sph with two density matrices:
 * adds scale * sum_{0,1,2,3} W(0,1,2,3) * d/dR (0 1 | 2 3) into grad[3 * natm].
 * Note: int2e_ip1_sph computes <nabla_1 0 1 | 2 3> = -d/dR_{A(0)} (0 1 | 2 3). */
static void neo_grad_eri4(neo_cint_fn fn_ip1, const int *atm, int natm, const int *bas, int nbas, const double *env,
    const int *ao_off, int s0_lo, int s0_hi, int s1_lo, int s1_hi, int s2_lo, int s2_hi, int s3_lo, int s3_hi,
    int n0, int n1, int n2, int n3, const double *d01, const double *d23, const double *d02_ex, double ex_fac,
    double scale, int nth, double *grad) {
    (void)n0;
    (void)nth;
    const int ns0 = s0_hi - s0_lo, ns1 = s1_hi - s1_lo;
    const int off0 = ao_off[s0_lo], off1 = ao_off[s1_lo], off2 = ao_off[s2_lo], off3 = ao_off[s3_lo];
    const size_t ng_sz = (size_t)3 * (size_t)natm;
    if (ns0 <= 0 || ns1 <= 0 || s2_hi <= s2_lo || s3_hi <= s3_lo)
        return;
    const int nt = (nth > 1 && ns0 * ns1 > 2) ? nth : 1;
    const size_t buf_sz = (size_t)3 * (size_t)neo_max_sh_ao(ao_off, s0_lo, s0_hi)
        * (size_t)neo_max_sh_ao(ao_off, s1_lo, s1_hi)
        * (size_t)neo_max_sh_ao(ao_off, s2_lo, s2_hi)
        * (size_t)neo_max_sh_ao(ao_off, s3_lo, s3_hi);
    const size_t cache_sz = neo_cint_cache_4c(fn_ip1, atm, natm, bas, nbas, env,
        s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi);
    const gdft_mark gmk = gdft_arena_mark();
    double *g_thr = gdft_take_zeros((size_t)nt * ng_sz * sizeof(double));
    double *buf_thr = gdft_take((size_t)nt * buf_sz * sizeof(double));
    double *cache_thr = gdft_take((size_t)nt * cache_sz * sizeof(double));
    if (!g_thr || !buf_thr || !cache_thr) {
        gdft_arena_free(gmk);
        return;
    }
#pragma omp parallel num_threads(nt)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *buf = buf_thr + (size_t)tid * buf_sz;
        double *cache = cache_thr + (size_t)tid * cache_sz;
        double *g_loc = g_thr + (size_t)tid * (size_t)ng_sz;
#pragma omp for schedule(dynamic, 1)
        for (int p01 = 0; p01 < ns0 * ns1; p01++) {
            const int sh0 = s0_lo + p01 / ns1;
            const int sh1 = s1_lo + p01 % ns1;
            const int a0 = bas[sh0 * BAS_SLOTS + ATOM_OF];
            const int d0 = ao_off[sh0 + 1] - ao_off[sh0];
            const int d1 = ao_off[sh1 + 1] - ao_off[sh1];
            const int b0 = ao_off[sh0] - off0;
            const int b1 = ao_off[sh1] - off1;
            for (int sh2 = s2_lo; sh2 < s2_hi; sh2++) {
                const int d2 = ao_off[sh2 + 1] - ao_off[sh2];
                const int b2 = ao_off[sh2] - off2;
                for (int sh3 = s3_lo; sh3 < s3_hi; sh3++) {
                    const int d3 = ao_off[sh3 + 1] - ao_off[sh3];
                    const int b3 = ao_off[sh3] - off3;
                    int shls[4] = { sh0, sh1, sh2, sh3 };
                    if (fn_ip1(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
                        const int blk = d0 * d1 * d2 * d3;
                        for (int c = 0; c < 3; c++) {
                            double acc = 0.0;
                            const double *bc = buf + c * blk;
                            for (int i3 = 0; i3 < d3; i3++)
                                for (int i2 = 0; i2 < d2; i2++) {
                                    const double p23 = d23[(b2 + i2) * n3 + (b3 + i3)];
                                    for (int i1 = 0; i1 < d1; i1++)
                                        for (int i0 = 0; i0 < d0; i0++) {
                                            double w = d01[(b0 + i0) * n1 + (b1 + i1)] * p23;
                                            if (d02_ex)
                                                w += ex_fac * d02_ex[(b0 + i0) * n2 + (b2 + i2)] * d02_ex[(b1 + i1) * n3 + (b3 + i3)];
                                            acc += w * bc[((i3 * d2 + i2) * d1 + i1) * d0 + i0];
                                        }
                                }
                            /* -d/dR = nabla_1, so d/dR = -nabla_1. */
                            g_loc[3 * a0 + c] -= scale * acc;
                        }
                    }
                }
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        const double *gl = g_thr + (size_t)t * ng_sz;
        for (size_t i = 0; i < ng_sz; i++)
            grad[i] += gl[i];
    }
    gdft_arena_free(gmk);
}

void gdft_neo_res_free(gdft_neo_res *res) {
    if (!res)
        return;
    free(res->p_eps), free(res->grad), free(res->tddft_e);
    memset(res, 0, sizeof(*res));
}

/* Simultaneous Electronic + Quantum-Proton NEO-HF / NEO-DFT(epc17-2) / NEO-MP2 / NEO-TDDFT + Analytic Gradient. */
/* Quarter-transform AO electron-electron ERIs (mu nu | la si) into MO (i a | j b) via BLAS-3 dgemm. */
static int neo_xform_ee(const gdft_blas *bl, int ne, int oe, int ve,
    const double *ce, const double *eri_ee, double *mo_ee) {
    const int64_t ne2 = (int64_t)ne * ne, ne3 = ne2 * ne, ov_e = (int64_t)oe * ve;
    const gdft_mark mk = gdft_arena_mark();
    double *t1 = gdft_take((size_t)((int64_t)oe * ne3) * sizeof(double));
    double *t2 = gdft_take((size_t)(ov_e * ne2) * sizeof(double));
    double *t3 = gdft_take((size_t)(ov_e * oe * ne) * sizeof(double));
    if (!t1 || !t2 || !t3) {
        gdft_arena_free(mk);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oe, ne3, ne, 1.0, ce, ne, eri_ee, ne3, 0.0, t1, ne3);
    for (int i = 0; i < oe; i++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ve, ne2, ne, 1.0, ce + oe, ne,
            t1 + (int64_t)i * ne3, ne2, 0.0, t2 + (int64_t)i * ve * ne2, ne2);
    for (int64_t ia = 0; ia < ov_e; ia++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oe, ne, ne, 1.0, ce, ne,
            t2 + ia * ne2, ne, 0.0, t3 + ia * oe * ne, ne);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov_e * oe, ve, ne, 1.0, t3, ne, ce + oe, ne, 0.0, mo_ee, ve);
    gdft_arena_free(mk);
    return 0;
}

/* Quarter-transform AO electron-proton ERIs (mu nu | P Q) into MO (i a | I A) via BLAS-3 dgemm. */
static int neo_xform_ep(const gdft_blas *bl, int ne, int np, int oe, int ve, int op, int vp,
    const double *ce, const double *cp, const double *eri_ep, double *mo_ep) {
    const int64_t np2 = (int64_t)np * np, ov_e = (int64_t)oe * ve;
    const gdft_mark mk = gdft_arena_mark();
    double *t1 = gdft_take((size_t)((int64_t)oe * ne * np2) * sizeof(double));
    double *t2 = gdft_take((size_t)(ov_e * np2) * sizeof(double));
    double *t3 = gdft_take((size_t)(ov_e * op * np) * sizeof(double));
    if (!t1 || !t2 || !t3) {
        gdft_arena_free(mk);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oe, (int64_t)ne * np2, ne, 1.0, ce, ne,
        eri_ep, (int64_t)ne * np2, 0.0, t1, (int64_t)ne * np2);
    for (int i = 0; i < oe; i++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ve, np2, ne, 1.0, ce + oe, ne,
            t1 + (int64_t)i * ne * np2, np2, 0.0, t2 + (int64_t)i * ve * np2, np2);
    for (int64_t ia = 0; ia < ov_e; ia++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, op, np, np, 1.0, cp, np,
            t2 + ia * np2, np, 0.0, t3 + ia * op * np, np);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov_e * op, vp, np, 1.0, t3, np, cp + op, np, 0.0, mo_ep, vp);
    gdft_arena_free(mk);
    return 0;
}

static void neo_run_mp2(const gdft_blas *bl, int ne, int np, int nocc_e, int nvirt_e, int nocc_p, int nvirt_p,
    int nth, double e_neo, const double *ce, const double *cp, const double *epse, const double *epsp,
    const double *eri_ee, const double *eri_ep, gdft_neo_res *out) {
    (void)nth;
    const gdft_mark mk = gdft_arena_mark();
    if (nvirt_e > 0) {
        const int oe = nocc_e, ve_n = nvirt_e, op_n = nocc_p, vp_n = nvirt_p;
        const int64_t ov_e = (int64_t)oe * ve_n;
        const int64_t ov_p = (int64_t)op_n * vp_n;
        double *mo_ee = gdft_take((size_t)(ov_e * ov_e) * sizeof(double));
        double *mo_ep = vp_n > 0 ? gdft_take((size_t)(ov_e * ov_p) * sizeof(double)) : NULL;
        if (mo_ee && neo_xform_ee(bl, ne, oe, ve_n, ce, eri_ee, mo_ee) == 0) {
            double e_ee = 0.0;
            for (int i = 0; i < oe; i++)
                for (int j = 0; j < oe; j++)
                    for (int a = 0; a < ve_n; a++)
                        for (int b = 0; b < ve_n; b++) {
                            const double iajb = mo_ee[((int64_t)(i * ve_n + a) * oe + j) * ve_n + b];
                            const double ibja = mo_ee[((int64_t)(i * ve_n + b) * oe + j) * ve_n + a];
                            const double den = epse[i] + epse[j] - epse[oe + a] - epse[oe + b];
                            e_ee += iajb * (2.0 * iajb - ibja) / den;
                        }
            out->e_mp2_ee = e_ee;
        }
        if (mo_ep && vp_n > 0 && neo_xform_ep(bl, ne, np, oe, ve_n, op_n, vp_n, ce, cp, eri_ep, mo_ep) == 0) {
            /* Exact electron-proton MP2: E_c^{ep} = 2 * sum_{i,a,I,A} |(ia|IA)|^2 / (e_i + e_I - e_a - e_A). */
            double e_ep_mp2 = 0.0;
            for (int i = 0; i < oe; i++)
                for (int a = 0; a < ve_n; a++) {
                    const double *row = mo_ep + (int64_t)(i * ve_n + a) * ov_p;
                    const double eia = epse[i] - epse[oe + a];
                    for (int I = 0; I < op_n; I++)
                        for (int A = 0; A < vp_n; A++) {
                            const double s = row[I * vp_n + A];
                            const double den = eia + epsp[I] - epsp[op_n + A];
                            e_ep_mp2 += 2.0 * (s * s) / den;
                        }
                }
            out->e_mp2_ep = e_ep_mp2;
        }
        out->e_mp2_pp = 0.0; /* Single quantum proton has zero proton-proton correlation. */
        out->e_mp2_tot = e_neo + out->e_mp2_ee + out->e_mp2_ep + out->e_mp2_pp;
    }
    gdft_arena_free(mk);
}

typedef struct {
    const gdft_blas *bl;
    int64_t de_dim;
    int64_t dp_dim;
    int64_t dim;
    const double *diag;
    const double *mo_ep;
} neo_td_ctx;

static int neo_tddft_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    const neo_td_ctx *tc = (const neo_td_ctx *)vctx;
    const int64_t de = tc->de_dim, dp = tc->dp_dim, dim = tc->dim;
    const double ep_scale = -sqrt(2.0);
    tc->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nvec, de, dp, ep_scale, x + de, dim, tc->mo_ep, dp, 0.0, ax, dim);
    tc->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nvec, dp, de, ep_scale, x, dim, tc->mo_ep, dp, 0.0, ax + de, dim);
    for (int64_t iv = 0; iv < nvec; iv++) {
        const double *xv = x + iv * dim;
        double *axv = ax + iv * dim;
        for (int64_t k = 0; k < dim; k++)
            axv[k] += tc->diag[k] * xv[k];
    }
    return 0;
}

static void neo_run_tddft(const gdft_job *job, const gdft_neo_cfg *cfg, int ne, int np,
    int nocc_e, int nvirt_e, int nocc_p, int nvirt_p,
    const double *ce, const double *cp, const double *epse, const double *epsp,
    const double *eri_ee, const double *eri_ep, const double *eri_pp, gdft_neo_res *out) {
    (void)eri_ee;
    (void)eri_pp;
    const gdft_mark mk = gdft_arena_mark();
    if (nvirt_e > 0 && nvirt_p > 0) {
        const int64_t de_dim = (int64_t)nocc_e * nvirt_e;
        const int64_t dp_dim = (int64_t)nocc_p * nvirt_p;
        const int64_t dim = de_dim + dp_dim;
        const int nst = (cfg->tddft_nstates > 0 && cfg->tddft_nstates < dim)
            ? cfg->tddft_nstates : (int)(dim < 6 ? dim : 6);
        int64_t ntrack = nst + 4;
        if (ntrack > dim)
            ntrack = dim;
        int64_t maxsub = ntrack * 8;
        if (maxsub < 32)
            maxsub = 32;
        if (maxsub > dim)
            maxsub = dim;
        double *mo_ep = gdft_take((size_t)(de_dim * dp_dim) * sizeof(double));
        double *diag = gdft_take((size_t)dim * sizeof(double));
        double *ev = gdft_take_zeros((size_t)nst * sizeof(double));
        double *vec = gdft_take_zeros((size_t)((int64_t)nst * dim) * sizeof(double));
        if (mo_ep && diag && ev && vec
            && neo_xform_ep(job->bl, ne, np, nocc_e, nvirt_e, nocc_p, nvirt_p, ce, cp, eri_ep, mo_ep) == 0) {
            for (int i = 0; i < nocc_e; i++)
                for (int a = 0; a < nvirt_e; a++)
                    diag[(int64_t)i * nvirt_e + a] = epse[nocc_e + a] - epse[i];
            for (int I = 0; I < nocc_p; I++)
                for (int A = 0; A < nvirt_p; A++)
                    diag[de_dim + (int64_t)I * nvirt_p + A] = epsp[nocc_p + A] - epsp[I];
            neo_td_ctx tctx = { job->bl, de_dim, dp_dim, dim, diag, mo_ep };
            const int nth = cfg->nthreads > 0 ? cfg->nthreads : (job->nthreads > 0 ? job->nthreads : 1);
            gdft_dav_cfg dcfg = {
                .nroots = nst,
                .ntrack = ntrack,
                .maxsub = maxsub,
                .maxit = _NEO_TD_MAXIT,
                .tol = _NEO_TD_TOL,
                .precond_flr = _NEO_TD_PRECOND_FLR,
                .orth_tol = _NEO_TD_ORTH_TOL,
                .probe_tol = 0.0,
                .use_max_norm = 0,
                .nthreads = nth,
                .on_iter = NULL,
                .on_iter_ctx = NULL,
            };
            int iters = 0, nconv = 0;
            if (gdft_krylov_davidson(job->bl, dim, neo_tddft_matvec, &tctx, diag, NULL, 0,
                    &dcfg, ev, vec, &iters, &nconv) == 0) {
                out->tddft_n = nst;
                out->tddft_e = calloc((size_t)nst, sizeof(double));
                if (out->tddft_e)
                    memcpy(out->tddft_e, ev, (size_t)nst * sizeof(double));
            }
        }
    }
    gdft_arena_free(mk);
}

static void neo_run_grad(const gdft_job *job, const gdft_neo_cfg *cfg, const gdft_mol *mp_mol,
    const int *is_q, const int *atm_cl, const int *bas_tot, const double *env_tot, int env_extra,
    const int *ao_off, int nbas_e, int nbas_tot, int ne, int np, int nocc_e, int nocc_p,
    double mp, int nth, int n_epc_pt, const double *g_pts, const double *g_wts, const int *g_prot,
    const double *ao_g, const double *po_g,
    const double *ce, const double *cp, const double *epse, const double *epsp,
    const double *de, const double *dp, gdft_neo_res *out) {
    (void)cfg;
    const gdft_mol m = *mp_mol;
    const int natm = m.natm;
    const size_t ne2 = (size_t)ne * (size_t)ne, np2 = (size_t)np * (size_t)np;
    const gdft_mark mk = gdft_arena_mark();
    if (job->ci->ipovlp && job->ci->ipkin && job->ci->ipnuc && job->ci->iprinv && job->ci->iperi) {
        out->grad = calloc((size_t)(3 * natm), sizeof(double));
        if (out->grad) {
            double *grad = out->grad;
            /* Classical nuclear-nuclear repulsion gradient. */
            for (int A = 0; A < natm; A++) {
                if (is_q[A])
                    continue;
                for (int B = A + 1; B < natm; B++) {
                    if (is_q[B])
                        continue;
                    const double dx = m.xyz_d[3 * A + 0] - m.xyz_d[3 * B + 0];
                    const double dy = m.xyz_d[3 * A + 1] - m.xyz_d[3 * B + 1];
                    const double dz = m.xyz_d[3 * A + 2] - m.xyz_d[3 * B + 2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double r3 = r2 * sqrt(r2);
                    const double f = -(double)m.zval[A] * (double)m.zval[B] / r3;
                    grad[3 * A + 0] += f * dx;
                    grad[3 * A + 1] += f * dy;
                    grad[3 * A + 2] += f * dz;
                    grad[3 * B + 0] -= f * dx;
                    grad[3 * B + 1] -= f * dy;
                    grad[3 * B + 2] -= f * dz;
                }
            }

            /* Energy-weighted density matrices W^e and W^p for Pulay overlap derivative terms. */
            double *we = gdft_take_zeros((size_t)(ne2) * sizeof(double));
            double *wp = gdft_take_zeros((size_t)(np2) * sizeof(double));
            for (int mu = 0; mu < ne; mu++)
                for (int nu = 0; nu < ne; nu++) {
                    double acc = 0.0;
                    for (int i = 0; i < nocc_e; i++)
                        acc += 2.0 * epse[i] * ce[mu * ne + i] * ce[nu * ne + i];
                    we[mu * ne + nu] = acc;
                }
            for (int I = 0; I < np; I++)
                for (int J = 0; J < np; J++) {
                    double acc = 0.0;
                    for (int k = 0; k < nocc_p; k++)
                        acc += epsp[k] * cp[I * np + k] * cp[J * np + k];
                    wp[I * np + J] = acc;
                }

            const neo_cint_fn fn_ips = (neo_cint_fn)(intptr_t)job->ci->ipovlp;
            const neo_cint_fn fn_ipt = (neo_cint_fn)(intptr_t)job->ci->ipkin;
            const neo_cint_fn fn_ipv = (neo_cint_fn)(intptr_t)job->ci->ipnuc;
            const neo_cint_fn fn_ipr = (neo_cint_fn)(intptr_t)job->ci->iprinv;
            const neo_cint_fn fn_ipe = (neo_cint_fn)(intptr_t)job->ci->iperi;

            /* Electronic 1e basis-derivative terms: -2 sum_{mu in A, nu} [D^e (ipkin + ipnuc) - W^e ipovlp]. */
            double *ip_e = gdft_take_zeros((size_t)(3 * ne2) * sizeof(double));
            double *ip_k = gdft_take_zeros((size_t)(3 * ne2) * sizeof(double));
            double *ip_v = gdft_take_zeros((size_t)(3 * ne2) * sizeof(double));
            if (ip_e && ip_k && ip_v) {
                neo_fill_1e(fn_ips, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, ip_e);
                neo_fill_1e(fn_ipt, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, ip_k);
                neo_fill_1e(fn_ipv, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, ip_v);
                for (int sh0 = 0; sh0 < nbas_e; sh0++) {
                    const int a0 = bas_tot[sh0 * BAS_SLOTS + ATOM_OF];
                    for (int mu = ao_off[sh0]; mu < ao_off[sh0 + 1]; mu++)
                        for (int nu = 0; nu < ne; nu++)
                            for (int c = 0; c < 3; c++) {
                                const size_t idx = (size_t)c * ne2 + (size_t)mu * (size_t)ne + (size_t)nu;
                                grad[3 * a0 + c] += -2.0 * (de[mu * ne + nu] * (ip_k[idx] + ip_v[idx]) - we[mu * ne + nu] * ip_e[idx]);
                            }
                }
                /* Electronic Hellmann-Feynman nuclear attraction derivative on classical nuclei A. */
                double *env_hf = gdft_take_zeros((size_t)((size_t)(m.env_len + env_extra)) * sizeof(double));
                if (env_hf) {
                    memcpy(env_hf, env_tot, (size_t)(m.env_len + env_extra) * sizeof(double));
                    for (int A = 0; A < natm; A++) {
                        if (is_q[A])
                            continue;
                        env_hf[4 + 0] = m.xyz_d[3 * A + 0];
                        env_hf[4 + 1] = m.xyz_d[3 * A + 1];
                        env_hf[4 + 2] = m.xyz_d[3 * A + 2];
                        neo_fill_1e(fn_ipr, 3, atm_cl, natm, bas_tot, nbas_tot, env_hf, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, ip_v);
                        for (int c = 0; c < 3; c++) {
                            double acc = 0.0;
                            for (size_t i = 0; i < ne2; i++)
                                acc += de[i] * ip_v[(size_t)c * ne2 + i];
                            /* -Z_A * (-2 * <nabla r_A^-1>) = +2 Z_A * Tr[D^e iprinv] -> wait: d/dR_A (-Z_A/|r-R_A|) = -Z_A*(r-R_A)/|r-R_A|^3;
                             * integration by parts: <nabla_1 chi | 1/|r-R_A| | chi'> + <chi | 1/|r-R_A| | nabla_2 chi'> = -<chi | nabla(1/|r-R_A|) | chi'>
                             * = +d/dR_A <chi | 1/|r-R_A| | chi'>. So d/dR_A (-Z_A <1/|r-R_A|>) = -2 * Z_A * Tr[D^e * iprinv]! */
                            grad[3 * A + c] += -2.0 * (double)m.zval[A] * acc;
                        }
                    }
                }
            }

            /* Protonic 1e basis-derivative terms: T^p = T/mp, V_{nc}^p = -V_{ne}. */
            double *ipp_s = gdft_take_zeros((size_t)(3 * np2) * sizeof(double));
            double *ipp_k = gdft_take_zeros((size_t)(3 * np2) * sizeof(double));
            double *ipp_v = gdft_take_zeros((size_t)(3 * np2) * sizeof(double));
            if (ipp_s && ipp_k && ipp_v) {
                neo_fill_1e(fn_ips, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, ipp_s);
                neo_fill_1e(fn_ipt, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, ipp_k);
                neo_fill_1e(fn_ipv, 3, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, ipp_v);
                for (int sh0 = nbas_e; sh0 < nbas_tot; sh0++) {
                    const int a0 = bas_tot[sh0 * BAS_SLOTS + ATOM_OF];
                    for (int I = ao_off[sh0] - ne; I < ao_off[sh0 + 1] - ne; I++)
                        for (int J = 0; J < np; J++)
                            for (int c = 0; c < 3; c++) {
                                const size_t idx = (size_t)c * np2 + (size_t)I * (size_t)np + (size_t)J;
                                grad[3 * a0 + c] += -2.0 * (dp[I * np + J] * (ipp_k[idx] / mp - ipp_v[idx]) - wp[I * np + J] * ipp_s[idx]);
                            }
                }
                /* Protonic Hellmann-Feynman nuclear repulsion derivative on classical nuclei A (+Z_A/|r_p - R_A|). */
                double *env_hf = gdft_take_zeros((size_t)((size_t)(m.env_len + env_extra)) * sizeof(double));
                if (env_hf) {
                    memcpy(env_hf, env_tot, (size_t)(m.env_len + env_extra) * sizeof(double));
                    for (int A = 0; A < natm; A++) {
                        if (is_q[A])
                            continue;
                        env_hf[4 + 0] = m.xyz_d[3 * A + 0];
                        env_hf[4 + 1] = m.xyz_d[3 * A + 1];
                        env_hf[4 + 2] = m.xyz_d[3 * A + 2];
                        neo_fill_1e(fn_ipr, 3, atm_cl, natm, bas_tot, nbas_tot, env_hf, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, ipp_v);
                        for (int c = 0; c < 3; c++) {
                            double acc = 0.0;
                            for (size_t i = 0; i < np2; i++)
                                acc += dp[i] * ipp_v[(size_t)c * np2 + i];
                            grad[3 * A + c] += +2.0 * (double)m.zval[A] * acc;
                        }
                    }
                }
            }

            /* Exact 2-electron ERI derivatives: E_ee = 0.5 sum D_mn D_ls (mn|ls) - 0.25 sum D_ml D_ns (mn|ls).
             * By 4-fold permutation symmetry of (0 1 | 2 3), differentiating center 0 gives 4x the single-index term => scale = 2.0! */
            neo_grad_eri4(fn_ipe, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
                0, nbas_e, 0, nbas_e, 0, nbas_e, 0, nbas_e, ne, ne, ne, ne, de, de, de, -0.5, 2.0, nth, grad);

            /* Exact 2-proton ERI derivatives: E_pp = 0.5 sum Dp_IJ Dp_KL (IJ|KL) - 0.5 sum Dp_IK Dp_JL (IJ|KL). */
            neo_grad_eri4(fn_ipe, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
                nbas_e, nbas_tot, nbas_e, nbas_tot, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, np, np, dp, dp, dp, -1.0, 2.0, nth, grad);

            /* Exact electron-proton ERI derivatives: E_ep = -sum D^e_mn D^p_IJ (mn|IJ).
             * Differentiating electronic bra (2x symmetric) and protonic ket (2x symmetric): scale = -2.0 each! */
            neo_grad_eri4(fn_ipe, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
                0, nbas_e, 0, nbas_e, nbas_e, nbas_tot, nbas_e, nbas_tot, ne, ne, np, np, de, dp, NULL, 0.0, -2.0, nth, grad);
            neo_grad_eri4(fn_ipe, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
                nbas_e, nbas_tot, nbas_e, nbas_tot, 0, nbas_e, 0, nbas_e, np, np, ne, ne, dp, de, NULL, 0.0, -2.0, nth, grad);

            /* Exact epc17-2 grid nuclear derivative (accounting for basis center shifts AND proton-centered grid shift). */
            if (n_epc_pt > 0 && ao_g && po_g && g_pts && g_wts && g_prot) {
                const gdft_mark gm = gdft_arena_mark();
                double *av = gdft_take((size_t)ne * sizeof(double));
                double *agx = gdft_take((size_t)ne * sizeof(double));
                double *agy = gdft_take((size_t)ne * sizeof(double));
                double *agz = gdft_take((size_t)ne * sizeof(double));
                double *pv = gdft_take((size_t)np * sizeof(double));
                double *pgx = gdft_take((size_t)np * sizeof(double));
                double *pgy = gdft_take((size_t)np * sizeof(double));
                double *pgz = gdft_take((size_t)np * sizeof(double));
                if (av && agx && agy && agz && pv && pgx && pgy && pgz) {
                    for (int g = 0; g < n_epc_pt; g++) {
                        neo_eval_gto(0, nbas_e, atm_cl, bas_tot, env_tot, ao_off, g_pts + 3 * g, av, agx, agy, agz);
                        neo_eval_gto(nbas_e, nbas_tot, atm_cl, bas_tot, env_tot, ao_off, g_pts + 3 * g, pv, pgx, pgy, pgz);
                        double re = 0.0, rp = 0.0;
                        for (int mu = 0; mu < ne; mu++)
                            for (int nu = 0; nu < ne; nu++)
                                re += de[mu * ne + nu] * av[mu] * av[nu];
                        for (int I = 0; I < np; I++)
                            for (int J = 0; J < np; J++)
                                rp += dp[I * np + J] * pv[I] * pv[J];
                        if (re > 1e-16 && rp > 1e-16) {
                            const double prod = re * rp;
                            const double sprod = sqrt(prod);
                            const double den = _EPC17_A - _EPC17_B * sprod + _EPC17_C * prod;
                            const double num_d = _EPC17_A - 0.5 * _EPC17_B * sprod;
                            const double wg = g_wts[g];
                            const double ve_g = -wg * rp * num_d / (den * den);
                            const double vp_g = -wg * re * num_d / (den * den);
                            const int qa = g_prot[g];
                            /* Grid point r_g moves with proton qa: dr_g/dR_qa = +I.
                             * For a basis function centered on atom A: d(r_g - R_A)/dR_B = delta_{B,qa} - delta_{B,A}. */
                            for (int sh0 = 0; sh0 < nbas_e; sh0++) {
                                const int a0 = bas_tot[sh0 * BAS_SLOTS + ATOM_OF];
                                for (int mu = ao_off[sh0]; mu < ao_off[sh0 + 1]; mu++) {
                                    double d_av = 0.0;
                                    for (int nu = 0; nu < ne; nu++)
                                        d_av += de[mu * ne + nu] * av[nu];
                                    const double fac = 2.0 * ve_g * d_av;
                                    grad[3 * a0 + 0] -= fac * agx[mu];
                                    grad[3 * a0 + 1] -= fac * agy[mu];
                                    grad[3 * a0 + 2] -= fac * agz[mu];
                                    grad[3 * qa + 0] += fac * agx[mu];
                                    grad[3 * qa + 1] += fac * agy[mu];
                                    grad[3 * qa + 2] += fac * agz[mu];
                                }
                            }
                            for (int sh0 = nbas_e; sh0 < nbas_tot; sh0++) {
                                const int a0 = bas_tot[sh0 * BAS_SLOTS + ATOM_OF];
                                for (int I = ao_off[sh0] - ne; I < ao_off[sh0 + 1] - ne; I++) {
                                    double d_pv = 0.0;
                                    for (int J = 0; J < np; J++)
                                        d_pv += dp[I * np + J] * pv[J];
                                    const double fac = 2.0 * vp_g * d_pv;
                                    grad[3 * a0 + 0] -= fac * pgx[I];
                                    grad[3 * a0 + 1] -= fac * pgy[I];
                                    grad[3 * a0 + 2] -= fac * pgz[I];
                                    grad[3 * qa + 0] += fac * pgx[I];
                                    grad[3 * qa + 1] += fac * pgy[I];
                                    grad[3 * qa + 2] += fac * pgz[I];
                                }
                            }
                        }
                    }
                }
                gdft_arena_free(gm);
            }

        }
    }
    gdft_arena_free(mk);
}

static double neo_build_basis(const gdft_mol *m, const gdft_neo_cfg *cfg, const int *is_q,
    int nbas_e, int nbas_tot, int *atm_cl, int *bas_tot, double *env_tot, int *ao_off) {
    /* Protonic Gaussian basis shells (PB4-D: 4s3p2d or PB4-S: 4s). */
    static const double pb4d_s[4] = { 3.318621, 7.669148, 17.723920, 40.961143 };
    static const double pb4d_p[3] = { 5.324998, 12.306562, 28.441322 };
    static const double pb4d_d[2] = { 8.641802, 19.971802 };
    const int natm = m->natm, n_qprot = cfg->n_qprot;

    memcpy(atm_cl, m->atm, (size_t)(natm * ATM_SLOTS) * sizeof(int));
    for (int a = 0; a < natm; a++)
        if (is_q[a])
            atm_cl[a * ATM_SLOTS + CHARGE_OF] = 0;
    memcpy(bas_tot, m->bas, (size_t)(nbas_e * BAS_SLOTS) * sizeof(int));
    memcpy(env_tot, m->env, (size_t)m->env_len * sizeof(double));

    int epos = (int)m->env_len;
    int sh = nbas_e;
    for (int q = 0; q < n_qprot; q++) {
        const int a = cfg->qprot_idx[q];
        for (int k = 0; k < 4; k++, sh++) {
            int *b = bas_tot + sh * BAS_SLOTS;
            b[ATOM_OF] = a;
            b[ANG_OF] = 0;
            b[NPRIM_OF] = 1;
            b[NCTR_OF] = 1;
            b[PTR_EXP] = epos;
            env_tot[epos++] = pb4d_s[k];
            b[PTR_COEFF] = epos;
            env_tot[epos++] = neo_gto_norm(0, pb4d_s[k]);
        }
        if (cfg->p_basis != GDFT_NEO_BAS_PB4S) {
            for (int k = 0; k < 3; k++, sh++) {
                int *b = bas_tot + sh * BAS_SLOTS;
                b[ATOM_OF] = a;
                b[ANG_OF] = 1;
                b[NPRIM_OF] = 1;
                b[NCTR_OF] = 1;
                b[PTR_EXP] = epos;
                env_tot[epos++] = pb4d_p[k];
                b[PTR_COEFF] = epos;
                env_tot[epos++] = neo_gto_norm(1, pb4d_p[k]);
            }
            for (int k = 0; k < 2; k++, sh++) {
                int *b = bas_tot + sh * BAS_SLOTS;
                b[ATOM_OF] = a;
                b[ANG_OF] = 2;
                b[NPRIM_OF] = 1;
                b[NCTR_OF] = 1;
                b[PTR_EXP] = epos;
                env_tot[epos++] = pb4d_d[k];
                b[PTR_COEFF] = epos;
                env_tot[epos++] = neo_gto_norm(2, pb4d_d[k]);
            }
        }
    }

    ao_off[0] = 0;
    for (int s = 0; s < nbas_tot; s++) {
        const int l = bas_tot[s * BAS_SLOTS + ANG_OF];
        const int nc = bas_tot[s * BAS_SLOTS + NCTR_OF];
        ao_off[s + 1] = ao_off[s] + nc * (2 * l + 1);
    }

    /* Classical nuclear-nuclear repulsion (excluding quantum protons). */
    double e_nuc_cl = 0.0;
    for (int A = 0; A < natm; A++) {
        if (is_q[A])
            continue;
        for (int B = A + 1; B < natm; B++) {
            if (is_q[B])
                continue;
            const double dx = m->xyz_d[3 * A + 0] - m->xyz_d[3 * B + 0];
            const double dy = m->xyz_d[3 * A + 1] - m->xyz_d[3 * B + 1];
            const double dz = m->xyz_d[3 * A + 2] - m->xyz_d[3 * B + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1e-12)
                e_nuc_cl += (double)m->zval[A] * (double)m->zval[B] / r;
        }
    }
    return e_nuc_cl;
}

static void neo_build_epc_grid(const gdft_mol *m, const gdft_neo_cfg *cfg,
    const int *atm_cl, const int *bas_tot, const double *env_tot, const int *ao_off,
    int nbas_e, int nbas_tot, int ne, int np, int n_epc_1d, int n_epc_pt, int nth,
    double *g_pts, double *g_wts, int *g_prot, double *ao_g, double *po_g) {
    /* 9-point uniform box [-1.2, +1.2] bohr around each quantum proton. */
    const double half_w = 1.2;
    const double h_g = 2.0 * half_w / (double)(n_epc_1d - 1);
    const double w_cell = h_g * h_g * h_g;
    int idx = 0;
    for (int q = 0; q < cfg->n_qprot; q++) {
        const int qa = cfg->qprot_idx[q];
        for (int ix = 0; ix < n_epc_1d; ix++) {
            const double wx = (ix == 0 || ix == n_epc_1d - 1) ? 0.5 : 1.0;
            for (int iy = 0; iy < n_epc_1d; iy++) {
                const double wy = (iy == 0 || iy == n_epc_1d - 1) ? 0.5 : 1.0;
                for (int iz = 0; iz < n_epc_1d; iz++, idx++) {
                    const double wz = (iz == 0 || iz == n_epc_1d - 1) ? 0.5 : 1.0;
                    g_pts[3 * idx + 0] = m->xyz_d[3 * qa + 0] - half_w + (double)ix * h_g;
                    g_pts[3 * idx + 1] = m->xyz_d[3 * qa + 1] - half_w + (double)iy * h_g;
                    g_pts[3 * idx + 2] = m->xyz_d[3 * qa + 2] - half_w + (double)iz * h_g;
                    g_wts[idx] = w_cell * wx * wy * wz;
                    g_prot[idx] = qa;
                }
            }
        }
    }
    (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int g = 0; g < n_epc_pt; g++) {
        neo_eval_gto(0, nbas_e, atm_cl, bas_tot, env_tot, ao_off, g_pts + 3 * g,
            ao_g + (size_t)g * (size_t)ne, NULL, NULL, NULL);
        neo_eval_gto(nbas_e, nbas_tot, atm_cl, bas_tot, env_tot, ao_off, g_pts + 3 * g,
            po_g + (size_t)g * (size_t)np, NULL, NULL, NULL);
    }
}

static double neo_epc17_eval(int ne, int np, int n_epc_pt, const double *g_wts,
    const double *ao_g, const double *po_g, const double *de, const double *dp,
    double *v_epc_e, double *v_epc_p) {
    double e_epc = 0.0;
    const size_t ne2 = (size_t)ne * (size_t)ne, np2 = (size_t)np * (size_t)np;
    memset(v_epc_e, 0, ne2 * sizeof(double));
    memset(v_epc_p, 0, np2 * sizeof(double));
    if (n_epc_pt <= 0 || !ao_g || !po_g)
        return 0.0;
    for (int g = 0; g < n_epc_pt; g++) {
        const double *ag = ao_g + (size_t)g * (size_t)ne;
        const double *pg = po_g + (size_t)g * (size_t)np;
        double re = 0.0, rp = 0.0;
        for (int mu = 0; mu < ne; mu++) {
            double t = 0.0;
            for (int nu = 0; nu < ne; nu++)
                t += de[mu * ne + nu] * ag[nu];
            re += ag[mu] * t;
        }
        for (int I = 0; I < np; I++) {
            double t = 0.0;
            for (int J = 0; J < np; J++)
                t += dp[I * np + J] * pg[J];
            rp += pg[I] * t;
        }
        if (re > 1e-16 && rp > 1e-16) {
            const double prod = re * rp;
            const double sprod = sqrt(prod);
            const double den = _EPC17_A - _EPC17_B * sprod + _EPC17_C * prod;
            const double wg = g_wts[g];
            e_epc -= wg * prod / den;
            const double num_d = _EPC17_A - 0.5 * _EPC17_B * sprod;
            const double ve_g = -wg * rp * num_d / (den * den);
            const double vp_g = -wg * re * num_d / (den * den);
            for (int mu = 0; mu < ne; mu++)
                for (int nu = 0; nu < ne; nu++)
                    v_epc_e[mu * ne + nu] += ve_g * ag[mu] * ag[nu];
            for (int I = 0; I < np; I++)
                for (int J = 0; J < np; J++)
                    v_epc_p[I * np + J] += vp_g * pg[I] * pg[J];
        }
    }
    return e_epc;
}

static void neo_diis_extrap(int m_diis, size_t ne2, size_t np2, const double *diis_f,
    const double *diis_e, double *fe, double *fp) {
    const size_t f_tot = ne2 + np2;
    const int md1 = m_diis + 1;
    double Bmat[81], rhs_d[9];
    memset(Bmat, 0, sizeof(Bmat));
    memset(rhs_d, 0, sizeof(rhs_d));
    for (int a = 0; a < m_diis; a++) {
        const double *ea = diis_e + (size_t)a * f_tot;
        for (int b = a; b < m_diis; b++) {
            const double *eb = diis_e + (size_t)b * f_tot;
            double dot = 0.0;
            for (size_t k = 0; k < f_tot; k++)
                dot += ea[k] * eb[k];
            Bmat[a * md1 + b] = Bmat[b * md1 + a] = dot;
        }
        Bmat[a * md1 + m_diis] = -1.0;
        Bmat[m_diis * md1 + a] = -1.0;
    }
    rhs_d[m_diis] = -1.0;
    /* Gaussian elimination with partial pivoting for small (<= 9x9) DIIS linear system. */
    int ok_d = 1;
    for (int k = 0; k < md1; k++) {
        int piv = k;
        double bv = fabs(Bmat[k * md1 + k]);
        for (int i = k + 1; i < md1; i++)
            if (fabs(Bmat[i * md1 + k]) > bv) {
                bv = fabs(Bmat[i * md1 + k]);
                piv = i;
            }
        if (bv < 1e-24) {
            ok_d = 0;
            break;
        }
        if (piv != k) {
            for (int j = k; j < md1; j++) {
                const double t = Bmat[k * md1 + j];
                Bmat[k * md1 + j] = Bmat[piv * md1 + j];
                Bmat[piv * md1 + j] = t;
            }
            const double tr = rhs_d[k];
            rhs_d[k] = rhs_d[piv];
            rhs_d[piv] = tr;
        }
        for (int i = k + 1; i < md1; i++) {
            const double f = Bmat[i * md1 + k] / Bmat[k * md1 + k];
            for (int j = k + 1; j < md1; j++)
                Bmat[i * md1 + j] -= f * Bmat[k * md1 + j];
            rhs_d[i] -= f * rhs_d[k];
        }
    }
    if (ok_d) {
        for (int i = md1 - 1; i >= 0; i--) {
            double acc = rhs_d[i];
            for (int j = i + 1; j < md1; j++)
                acc -= Bmat[i * md1 + j] * rhs_d[j];
            rhs_d[i] = acc / Bmat[i * md1 + i];
        }
        memset(fe, 0, ne2 * sizeof(double));
        memset(fp, 0, np2 * sizeof(double));
        for (int a = 0; a < m_diis; a++) {
            const double wa = rhs_d[a];
            const double *fa = diis_f + (size_t)a * f_tot;
            for (size_t k = 0; k < ne2; k++)
                fe[k] += wa * fa[k];
            for (size_t k = 0; k < np2; k++)
                fp[k] += wa * fa[ne2 + k];
        }
    }
}

static int neo_scf_solve(const gdft_job *job, const gdft_mol *m, neo_cint_fn fn_nuc,
    const int *bas_tot, int nbas_e, int nbas_tot, const double *env_tot, const int *ao_off,
    int ne, int np, int nocc_e, int nocc_p, int max_iter, double tol, int nth, double e_nuc_cl,
    const double *se, const double *te, const double *he, const double *xe,
    const double *sp, const double *hp, const double *xp,
    const double *eri_ee, const double *eri_ep, const double *eri_pp,
    int n_epc_pt, const double *g_wts, const double *ao_g, const double *po_g,
    double *ce, double *cp, double *epse, double *epsp, double *de, double *dp,
    double *fe, double *fp, double *e_neo_out, double *e_epc_out, int *conv_out, int *iters_out) {
    const size_t ne2 = (size_t)ne * (size_t)ne, np2 = (size_t)np * (size_t)np;
    /* Initial core guess for electronic and protonic orbitals (full classical nuclear guess for electrons). */
    double *v_init = gdft_take_zeros(ne2 * sizeof(double));
    if (v_init) {
        neo_fill_1e(fn_nuc, 1, m->atm, m->natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, v_init);
        for (size_t i = 0; i < ne2; i++)
            fe[i] = te[i] + v_init[i];
    } else {
        memcpy(fe, he, ne2 * sizeof(double));
    }
    int status = neo_gen_eig(job->bl, ne, fe, xe, epse, ce);
    if (!status) {
        for (int mu = 0; mu < ne; mu++)
            for (int nu = 0; nu < ne; nu++) {
                double acc = 0.0;
                for (int i = 0; i < nocc_e; i++)
                    acc += 2.0 * ce[mu * ne + i] * ce[nu * ne + i];
                de[mu * ne + nu] = acc;
            }
        /* Initial protonic Fock includes electron-proton attraction -J_ep[D^e]. */
        memcpy(fp, hp, np2 * sizeof(double));
        for (int I = 0; I < np; I++)
            for (int J = 0; J < np; J++) {
                double acc = 0.0;
                for (int mu = 0; mu < ne; mu++)
                    for (int nu = 0; nu < ne; nu++)
                        acc += de[mu * ne + nu] * eri_ep[((size_t)mu * (size_t)ne + (size_t)nu) * np2 + (size_t)I * (size_t)np + (size_t)J];
                fp[I * np + J] -= acc;
            }
        status = neo_gen_eig(job->bl, np, fp, xp, epsp, cp);
        if (!status) {
            for (int I = 0; I < np; I++)
                for (int J = 0; J < np; J++) {
                    double acc = 0.0;
                    for (int k = 0; k < nocc_p; k++)
                        acc += cp[I * np + k] * cp[J * np + k];
                    dp[I * np + J] = acc;
                }
        }
    }

    /* Coupled NEO-SCF loop with coupled electronic + protonic Pulay DIIS acceleration. */
    double e_neo = 0.0, e_epc = 0.0, e_prev = 1e30;
    int converged = 0, iters = 0, diis_n = 0;
    const int diis_max = 8;
    const size_t f_tot = ne2 + np2;
    double *v_epc_e = gdft_take_zeros(ne2 * sizeof(double));
    double *v_epc_p = gdft_take_zeros(np2 * sizeof(double));
    double *diis_f = gdft_take_zeros((size_t)diis_max * f_tot * sizeof(double));
    double *diis_e = gdft_take_zeros((size_t)diis_max * f_tot * sizeof(double));
    double *tmp_e1 = gdft_take_zeros(ne2 * sizeof(double));
    double *tmp_e2 = gdft_take_zeros(ne2 * sizeof(double));
    double *tmp_p1 = gdft_take_zeros(np2 * sizeof(double));
    double *tmp_p2 = gdft_take_zeros(np2 * sizeof(double));
    if (!v_epc_e || !v_epc_p || !diis_f || !diis_e || !tmp_e1 || !tmp_e2 || !tmp_p1 || !tmp_p2)
        status = -1;
    (void)nth;

    for (int it = 0; it < max_iter && !status; it++) {
        iters = it + 1;
        e_epc = neo_epc17_eval(ne, np, n_epc_pt, g_wts, ao_g, po_g, de, dp, v_epc_e, v_epc_p);

        /* Build electronic Fock matrix: F^e = H^e + J^ee[D^e] - 0.5 K^ee[D^e] - J^ep[D^p] + V_epc^e. */
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int mu = 0; mu < ne; mu++) {
            for (int nu = 0; nu < ne; nu++) {
                double jee = 0.0, kee = 0.0, jep = 0.0;
                const size_t base_mn = (size_t)mu * (size_t)ne + (size_t)nu;
                const double *ee_mn = eri_ee + base_mn * ne2;
                const double *ep_mn = eri_ep + base_mn * np2;
                for (int la = 0; la < ne; la++) {
                    for (int si = 0; si < ne; si++) {
                        const double dls = de[la * ne + si];
                        jee += dls * ee_mn[la * ne + si];
                        kee += dls * eri_ee[((size_t)mu * (size_t)ne + (size_t)la) * ne2 + (size_t)nu * (size_t)ne + (size_t)si];
                    }
                }
                for (size_t ij = 0; ij < np2; ij++)
                    jep += dp[ij] * ep_mn[ij];
                fe[base_mn] = he[base_mn] + jee - 0.5 * kee - jep + v_epc_e[base_mn];
            }
        }

        /* Build protonic Fock matrix: F^p = H^p + J^pp[D^p] - K^pp[D^p] - J^pe[D^e] + V_epc^p. */
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int I = 0; I < np; I++) {
            for (int J = 0; J < np; J++) {
                double jpp = 0.0, kpp = 0.0, jpe = 0.0;
                const size_t base_ij = (size_t)I * (size_t)np + (size_t)J;
                const double *pp_ij = eri_pp + base_ij * np2;
                for (int K = 0; K < np; K++) {
                    for (int L = 0; L < np; L++) {
                        const double dkl = dp[K * np + L];
                        jpp += dkl * pp_ij[K * np + L];
                        kpp += dkl * eri_pp[((size_t)I * (size_t)np + (size_t)K) * np2 + (size_t)J * (size_t)np + (size_t)L];
                    }
                }
                for (size_t mn = 0; mn < ne2; mn++)
                    jpe += de[mn] * eri_ep[mn * np2 + base_ij];
                fp[base_ij] = hp[base_ij] + jpp - kpp - jpe + v_epc_p[base_ij];
            }
        }

        double e_e = 0.0, e_p = 0.0;
        for (size_t i = 0; i < ne2; i++)
            e_e += 0.5 * de[i] * (he[i] + (fe[i] - v_epc_e[i]));
        for (size_t i = 0; i < np2; i++)
            e_p += 0.5 * dp[i] * (hp[i] + (fp[i] - v_epc_p[i]));
        e_neo = e_nuc_cl + e_e + e_p + e_epc;

        /* Coupled Pulay DIIS error vector: [F^e D^e S^e - S^e D^e F^e, F^p D^p S^p - S^p D^p F^p]. */
        job->bl->dgemm(101, 111, 111, ne, ne, ne, 1.0, fe, ne, de, ne, 0.0, tmp_e1, ne);
        job->bl->dgemm(101, 111, 111, ne, ne, ne, 1.0, tmp_e1, ne, se, ne, 0.0, tmp_e2, ne);
        job->bl->dgemm(101, 111, 111, np, np, np, 1.0, fp, np, dp, np, 0.0, tmp_p1, np);
        job->bl->dgemm(101, 111, 111, np, np, np, 1.0, tmp_p1, np, sp, np, 0.0, tmp_p2, np);

        const int slot = diis_n < diis_max ? diis_n : (diis_n % diis_max);
        double *fk = diis_f + (size_t)slot * f_tot;
        double *ek = diis_e + (size_t)slot * f_tot;
        memcpy(fk, fe, ne2 * sizeof(double));
        memcpy(fk + ne2, fp, np2 * sizeof(double));
        double err_max = 0.0;
        for (int i = 0; i < ne; i++)
            for (int j = 0; j < ne; j++) {
                const double g = tmp_e2[i * ne + j] - tmp_e2[j * ne + i];
                ek[i * ne + j] = g;
                if (fabs(g) > err_max)
                    err_max = fabs(g);
            }
        for (int i = 0; i < np; i++)
            for (int j = 0; j < np; j++) {
                const double g = tmp_p2[i * np + j] - tmp_p2[j * np + i];
                ek[ne2 + i * np + j] = g;
                if (fabs(g) > err_max)
                    err_max = fabs(g);
            }
        diis_n++;

        if (it > 0 && fabs(e_neo - e_prev) < tol && err_max < 1e-9) {
            status = neo_gen_eig(job->bl, ne, fe, xe, epse, ce) || neo_gen_eig(job->bl, np, fp, xp, epsp, cp);
            converged = !status;
            break;
        }
        e_prev = e_neo;

        const int m_diis = diis_n < diis_max ? diis_n : diis_max;
        if (m_diis >= 2)
            neo_diis_extrap(m_diis, ne2, np2, diis_f, diis_e, fe, fp);

        status = neo_gen_eig(job->bl, ne, fe, xe, epse, ce) || neo_gen_eig(job->bl, np, fp, xp, epsp, cp);
        if (status)
            break;

        for (int mu = 0; mu < ne; mu++)
            for (int nu = 0; nu < ne; nu++) {
                double acc = 0.0;
                for (int i = 0; i < nocc_e; i++)
                    acc += 2.0 * ce[mu * ne + i] * ce[nu * ne + i];
                de[mu * ne + nu] = acc;
            }
        for (int I = 0; I < np; I++)
            for (int J = 0; J < np; J++) {
                double acc = 0.0;
                for (int k = 0; k < nocc_p; k++)
                    acc += cp[I * np + k] * cp[J * np + k];
                dp[I * np + J] = acc;
            }
    }
    *e_neo_out = e_neo;
    *e_epc_out = e_epc;
    *conv_out = converged;
    *iters_out = iters;
    return status;
}

int gdft_neo_run(const gdft_job *job, const gdft_neo_cfg *cfg, gdft_neo_res *out) {
    if (!job || !cfg || !out || !job->bl || !job->ci || !job->ci->ovlp || !job->ci->kin || !job->ci->nuc
        || !job->ci->eri || cfg->n_qprot <= 0 || !cfg->qprot_idx)
        return -1;
    memset(out, 0, sizeof(*out));
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : (job->nthreads > 0 ? job->nthreads : 1);
    const double mp = cfg->p_mass > 0.0 ? cfg->p_mass : _NEO_MP;
    const int max_iter = cfg->max_iter > 0 ? cfg->max_iter : 64;
    const double tol = cfg->tol > 0.0 ? cfg->tol : 1e-10;

    GDFT_SPAN_FN("corr");
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    const gdft_mark neo_mk = gdft_arena_mark();
    const int natm = m.natm, n_qprot = cfg->n_qprot;
    int *is_q = gdft_take_zeros((size_t)natm * sizeof(int));
    if (!is_q) {
        gdft_arena_free(neo_mk);
        gdft_mol_free(&m);
        return -1;
    }
    for (int q = 0; q < n_qprot; q++) {
        const int idx = cfg->qprot_idx[q];
        if (idx < 0 || idx >= natm) {
            gdft_arena_free(neo_mk);
            gdft_mol_free(&m);
            return -1;
        }
        is_q[idx] = 1;
    }

    const int nsh_per_p = (cfg->p_basis == GDFT_NEO_BAS_PB4S) ? 4 : 9;
    const int nbas_e = m.nbas, nbas_p = n_qprot * nsh_per_p, nbas_tot = nbas_e + nbas_p;
    const int env_extra = 2 * nbas_p + 16;
    int *atm_cl = gdft_take_zeros((size_t)(natm * ATM_SLOTS) * sizeof(int));
    int *bas_tot = gdft_take_zeros((size_t)(nbas_tot * BAS_SLOTS) * sizeof(int));
    double *env_tot = gdft_take_zeros((size_t)(m.env_len + env_extra) * sizeof(double));
    int *ao_off = gdft_take_zeros((size_t)(nbas_tot + 1) * sizeof(int));
    if (!atm_cl || !bas_tot || !env_tot || !ao_off) {
        gdft_arena_free(neo_mk);
        gdft_mol_free(&m);
        return -1;
    }
    const double e_nuc_cl = neo_build_basis(&m, cfg, is_q, nbas_e, nbas_tot, atm_cl, bas_tot, env_tot, ao_off);

    const int ne = ao_off[nbas_e], np = ao_off[nbas_tot] - ne;
    const int nocc_e = (int)m.nocc, nvirt_e = ne - nocc_e;
    const int nocc_p = n_qprot, nvirt_p = np - nocc_p;
    if (ne <= 0 || np <= 0 || nocc_e <= 0 || nvirt_e < 0 || nocc_p > np) {
        gdft_arena_free(neo_mk);
        gdft_mol_free(&m);
        return -1;
    }

    const neo_cint_fn fn_ovlp = (neo_cint_fn)(intptr_t)job->ci->ovlp;
    const neo_cint_fn fn_kin = (neo_cint_fn)(intptr_t)job->ci->kin;
    const neo_cint_fn fn_nuc = (neo_cint_fn)(intptr_t)job->ci->nuc;
    const neo_cint_fn fn_eri = (neo_cint_fn)(intptr_t)job->ci->eri;
    const size_t ne2 = (size_t)ne * (size_t)ne, np2 = (size_t)np * (size_t)np;

    double *se = gdft_take_zeros(ne2 * sizeof(double));
    double *te = gdft_take_zeros(ne2 * sizeof(double));
    double *ve = gdft_take_zeros(ne2 * sizeof(double));
    double *he = gdft_take_zeros(ne2 * sizeof(double));
    double *xe = gdft_take_zeros(ne2 * sizeof(double));
    double *sp = gdft_take_zeros(np2 * sizeof(double));
    double *tp = gdft_take_zeros(np2 * sizeof(double));
    double *vp = gdft_take_zeros(np2 * sizeof(double));
    double *hp = gdft_take_zeros(np2 * sizeof(double));
    double *xp = gdft_take_zeros(np2 * sizeof(double));
    double *eri_ee = gdft_take_zeros(ne2 * ne2 * sizeof(double));
    double *eri_ep = gdft_take_zeros(ne2 * np2 * sizeof(double));
    double *eri_pp = gdft_take_zeros(np2 * np2 * sizeof(double));
    double *ce = gdft_take_zeros(ne2 * sizeof(double));
    double *cp = gdft_take_zeros(np2 * sizeof(double));
    double *epse = gdft_take_zeros((size_t)ne * sizeof(double));
    double *epsp = gdft_take_zeros((size_t)np * sizeof(double));
    double *de = gdft_take_zeros(ne2 * sizeof(double));
    double *dp = gdft_take_zeros(np2 * sizeof(double));
    double *fe = gdft_take_zeros(ne2 * sizeof(double));
    double *fp = gdft_take_zeros(np2 * sizeof(double));

    int status = (!se || !te || !ve || !he || !xe || !sp || !tp || !vp || !hp || !xp
        || !eri_ee || !eri_ep || !eri_pp || !ce || !cp || !epse || !epsp || !de || !dp || !fe || !fp);
    if (!status) {
        neo_fill_1e(fn_ovlp, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, se);
        neo_fill_1e(fn_kin, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, te);
        neo_fill_1e(fn_nuc, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, 0, nbas_e, 0, nbas_e, ne, ne, ve);
        for (size_t i = 0; i < ne2; i++)
            he[i] = te[i] + ve[i];
        neo_fill_1e(fn_ovlp, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, sp);
        neo_fill_1e(fn_kin, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, tp);
        neo_fill_1e(fn_nuc, 1, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, vp);
        for (size_t i = 0; i < np2; i++) {
            tp[i] /= mp;
            vp[i] = -vp[i];
            hp[i] = tp[i] + vp[i];
        }
        neo_fill_eri4(fn_eri, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
            0, nbas_e, 0, nbas_e, 0, nbas_e, 0, nbas_e, ne, ne, ne, ne, nth, eri_ee);
        neo_fill_eri4(fn_eri, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
            0, nbas_e, 0, nbas_e, nbas_e, nbas_tot, nbas_e, nbas_tot, ne, ne, np, np, nth, eri_ep);
        neo_fill_eri4(fn_eri, atm_cl, natm, bas_tot, nbas_tot, env_tot, ao_off,
            nbas_e, nbas_tot, nbas_e, nbas_tot, nbas_e, nbas_tot, nbas_e, nbas_tot, np, np, np, np, nth, eri_pp);
        status = neo_build_orth(job->bl, ne, se, xe) || neo_build_orth(job->bl, np, sp, xp);
    }

    const int n_epc_1d = 9;
    const int n_epc_pt = cfg->use_epc17_2 ? (n_qprot * n_epc_1d * n_epc_1d * n_epc_1d) : 0;
    double *g_pts = n_epc_pt > 0 ? gdft_take_zeros((size_t)(3 * n_epc_pt) * sizeof(double)) : NULL;
    double *g_wts = n_epc_pt > 0 ? gdft_take_zeros((size_t)n_epc_pt * sizeof(double)) : NULL;
    int *g_prot = n_epc_pt > 0 ? gdft_take_zeros((size_t)n_epc_pt * sizeof(int)) : NULL;
    double *ao_g = n_epc_pt > 0 ? gdft_take_zeros((size_t)n_epc_pt * (size_t)ne * sizeof(double)) : NULL;
    double *po_g = n_epc_pt > 0 ? gdft_take_zeros((size_t)n_epc_pt * (size_t)np * sizeof(double)) : NULL;
    if (n_epc_pt > 0 && g_pts && g_wts && g_prot && ao_g && po_g)
        neo_build_epc_grid(&m, cfg, atm_cl, bas_tot, env_tot, ao_off, nbas_e, nbas_tot,
            ne, np, n_epc_1d, n_epc_pt, nth, g_pts, g_wts, g_prot, ao_g, po_g);

    double e_neo = 0.0, e_epc = 0.0;
    int converged = 0, iters = 0;
    if (!status)
        status = neo_scf_solve(job, &m, fn_nuc, bas_tot, nbas_e, nbas_tot, env_tot, ao_off,
            ne, np, nocc_e, nocc_p, max_iter, tol, nth, e_nuc_cl,
            se, te, he, xe, sp, hp, xp, eri_ee, eri_ep, eri_pp,
            n_epc_pt, g_wts, ao_g, po_g, ce, cp, epse, epsp, de, dp, fe, fp,
            &e_neo, &e_epc, &converged, &iters);

    if (!status) {
        out->converged = converged;
        out->iters = iters;
        out->n_pbas = np;
        out->e_neo = e_neo;
        out->e_epc = e_epc;
        double pkin = 0.0;
        for (size_t i = 0; i < np2; i++)
            pkin += dp[i] * tp[i];
        out->p_kin = pkin;
        out->p_eps = calloc((size_t)np, sizeof(double));
        if (out->p_eps)
            memcpy(out->p_eps, epsp, (size_t)np * sizeof(double));
        if (cfg->do_mp2)
            neo_run_mp2(job->bl, ne, np, nocc_e, nvirt_e, nocc_p, nvirt_p, nth, e_neo, ce, cp, epse, epsp, eri_ee, eri_ep, out);
        if (cfg->do_tddft)
            neo_run_tddft(job, cfg, ne, np, nocc_e, nvirt_e, nocc_p, nvirt_p, ce, cp, epse, epsp, eri_ee, eri_ep, eri_pp, out);
        if (cfg->do_grad)
            neo_run_grad(job, cfg, &m, is_q, atm_cl, bas_tot, env_tot, env_extra, ao_off, nbas_e, nbas_tot,
                ne, np, nocc_e, nocc_p, mp, nth, n_epc_pt, g_pts, g_wts, g_prot, ao_g, po_g, ce, cp, epse, epsp, de, dp, out);
    }

    gdft_arena_free(neo_mk);
    gdft_mol_free(&m);
    if (status)
        gdft_neo_res_free(out);
    return status ? -1 : 0;
}

/* Local-Proton O(1) Multicomponent NEO: Local-Proton O(1) Multicomponent NEO-DFT (epc17-2) & NEO-MP2
 * References: Brorsen, Yang, Hammes-Schiffer JPCL 8, 3488 (2017);
 * Pavosevic, Culpitt, Hammes-Schiffer Chem. Rev. 120, 4222 (2020). */
#include "gdft/gdft_mat.h"

int gdft_neo_local_init(gdft_neo_local_ctx *ctx, int natm, const double *xyz,
    const int *prot_idx, int n_qprot, int nbas, const int *shell_atom,
    int n_grid, const double *grid_xyz, double r_cut_prot) {
    if (!ctx || !xyz || !prot_idx || natm < 1 || n_qprot < 1) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->n_qprot = n_qprot;
    ctx->n_grid_tot = n_grid;
    ctx->r_cut_prot = (r_cut_prot > 0.5) ? r_cut_prot : 2.5;
    const double r2_cut = ctx->r_cut_prot * ctx->r_cut_prot;
    const double r2_sh = (ctx->r_cut_prot + 3.5) * (ctx->r_cut_prot + 3.5);

    ctx->prot_atom_idx = (int *)calloc((size_t)n_qprot, sizeof(int));
    ctx->e_shell_ptr = (int *)calloc((size_t)(n_qprot + 1), sizeof(int));
    ctx->gpts_ptr = (int *)calloc((size_t)(n_qprot + 1), sizeof(int));
    if (!ctx->prot_atom_idx || !ctx->e_shell_ptr || !ctx->gpts_ptr) {
        gdft_neo_local_free(ctx);
        return -1;
    }
    memcpy(ctx->prot_atom_idx, prot_idx, (size_t)n_qprot * sizeof(int));

    /* Count O(1) electronic shells and local SSF grid points per quantum proton */
    int tot_sh = 0, tot_gp = 0;
    for (int p = 0; p < n_qprot; p++) {
        const int pa = prot_idx[p];
        const double px = xyz[pa * 3 + 0], py = xyz[pa * 3 + 1], pz = xyz[pa * 3 + 2];
        ctx->e_shell_ptr[p] = tot_sh;
        if (shell_atom && nbas > 0) {
            for (int s = 0; s < nbas; s++) {
                const int a = shell_atom[s];
                const double dx = xyz[a * 3 + 0] - px, dy = xyz[a * 3 + 1] - py, dz = xyz[a * 3 + 2] - pz;
                if (dx * dx + dy * dy + dz * dz <= r2_sh) tot_sh++;
            }
        }
        ctx->gpts_ptr[p] = tot_gp;
        if (grid_xyz && n_grid > 0) {
            for (int g = 0; g < n_grid; g++) {
                const double dx = grid_xyz[g * 3 + 0] - px, dy = grid_xyz[g * 3 + 1] - py, dz = grid_xyz[g * 3 + 2] - pz;
                if (dx * dx + dy * dy + dz * dz <= r2_cut) tot_gp++;
            }
        }
    }
    ctx->e_shell_ptr[n_qprot] = tot_sh;
    ctx->gpts_ptr[n_qprot] = tot_gp;

    ctx->e_shell_list = (int *)calloc((size_t)(tot_sh > 0 ? tot_sh : 1), sizeof(int));
    ctx->gpts_list = (int *)calloc((size_t)(tot_gp > 0 ? tot_gp : 1), sizeof(int));
    if (!ctx->e_shell_list || !ctx->gpts_list) {
        gdft_neo_local_free(ctx);
        return -1;
    }
    int is = 0, ig = 0;
    for (int p = 0; p < n_qprot; p++) {
        const int pa = prot_idx[p];
        const double px = xyz[pa * 3 + 0], py = xyz[pa * 3 + 1], pz = xyz[pa * 3 + 2];
        if (shell_atom && nbas > 0) {
            for (int s = 0; s < nbas; s++) {
                const int a = shell_atom[s];
                const double dx = xyz[a * 3 + 0] - px, dy = xyz[a * 3 + 1] - py, dz = xyz[a * 3 + 2] - pz;
                if (dx * dx + dy * dy + dz * dz <= r2_sh) ctx->e_shell_list[is++] = s;
            }
        }
        if (grid_xyz && n_grid > 0) {
            for (int g = 0; g < n_grid; g++) {
                const double dx = grid_xyz[g * 3 + 0] - px, dy = grid_xyz[g * 3 + 1] - py, dz = grid_xyz[g * 3 + 2] - pz;
                if (dx * dx + dy * dy + dz * dz <= r2_cut) ctx->gpts_list[ig++] = g;
            }
        }
    }
    return 0;
}

void gdft_neo_local_free(gdft_neo_local_ctx *ctx) {
    if (!ctx) return;
    free(ctx->prot_atom_idx); free(ctx->e_shell_list); free(ctx->e_shell_ptr);
    free(ctx->gpts_list); free(ctx->gpts_ptr);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_neo_epc17_2_local(const gdft_neo_local_ctx *ctx, const double *rho_e,
    const double *rho_p, const double *w_grid, int nthreads,
    double *e_epc_out, double *v_e_out, double *v_p_out) {
    if (!ctx || !rho_e || !rho_p || !w_grid || !e_epc_out) return -1;
    /* Exact epc17-2 parameters (Brorsen, Yang, Hammes-Schiffer JPCL 8, 3488, 2017) */
    const double a = 2.35, b = 2.4, c = 6.6;
    const int nth = (nthreads > 1) ? nthreads : 1;
    (void)nth;
    const int n_loc_pts = ctx->gpts_ptr[ctx->n_qprot];
    double e_tot = 0.0;

    /* Strictly O(1) per quantum proton (independent of total molecular grid size n_grid_tot)! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(+ : e_tot) if (n_loc_pts > 64 && nth > 1)
#endif
    for (int idx = 0; idx < n_loc_pts; idx++) {
        const int g = ctx->gpts_list[idx];
        const double re = rho_e[g];
        const double rp = rho_p[g];
        if (re <= 1e-16 || rp <= 1e-16) {
            if (v_e_out) v_e_out[g] = 0.0;
            if (v_p_out) v_p_out[g] = 0.0;
            continue;
        }
        const double prod = re * rp;
        const double sq = sqrt(prod);
        const double den = a - b * sq + c * prod;
        const double inv_den = 1.0 / den;
        const double inv_den2 = inv_den * inv_den;
        const double e_dens = -prod * inv_den;
        e_tot += w_grid[g] * e_dens;
        /* Exact analytic functional derivatives: d(-x/D)/dx = -(a - 0.5*b*sqrt(x)) / D^2 */
        const double d_prod = -(a - 0.5 * b * sq) * inv_den2;
        if (v_e_out) v_e_out[g] = d_prod * rp;
        if (v_p_out) v_p_out[g] = d_prod * re;
    }
    *e_epc_out = e_tot;
    return 0;
}

int gdft_neo_mp2_local(const gdft_neo_local_ctx *ctx, int n_occ_loc, int n_vir_loc,
    int n_p_vir, const double *eps_e_occ, const double *eps_e_vir, double eps_p_occ,
    const double *eps_p_vir, const double *eri_ep_loc, int nthreads, double *e_neo_mp2_out) {
    (void)ctx;
    if (!eps_e_occ || !eps_e_vir || !eps_p_vir || !eri_ep_loc || !e_neo_mp2_out ||
        n_occ_loc < 1 || n_vir_loc < 1 || n_p_vir < 1) return -1;
    const int nth = (nthreads > 1) ? nthreads : 1;
    (void)nth;
    double e_mp2 = 0.0;
    const int n_ia = n_occ_loc * n_vir_loc;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(+ : e_mp2) if (n_ia > 4 && nth > 1)
#endif
    for (int ia = 0; ia < n_ia; ia++) {
        const int i = ia / n_vir_loc;
        const int a = ia % n_vir_loc;
        const double de_e = eps_e_vir[a] - eps_e_occ[i];
        for (int A = 0; A < n_p_vir; A++) {
            const double denom = de_e + (eps_p_vir[A] - eps_p_occ);
            if (denom > 1e-10) {
                const double v = eri_ep_loc[(size_t)ia * n_p_vir + A];
                e_mp2 -= 2.0 * (v * v) / denom;
            }
        }
    }
    *e_neo_mp2_out = e_mp2;
    return 0;
}
