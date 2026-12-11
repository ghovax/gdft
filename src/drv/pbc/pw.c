/* Native C11 float64 plane-wave / FFT Kohn-Sham DFT engine for periodic solids, metals, and slabs. */
#include "pw.h"
#include "gdft_linalg.h"
#include "gdft_fft.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_trc.h"
#include "gdft_drv.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _PW_PI = 3.14159265358979323846;
static const double _PW_2PI = 6.28318530717958647692;

static int pw_next_pow2(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}
static const double _PW_SQRT_PI = 1.77245385090551602730;
static const double _PW_SQRT_2PI3 = 15.749609945722419; /* (2*pi)^(3/2) */

/* Built-in local GTH pseudopotential parameters (Z_val, r_loc, C1, C2, C3, C4) for Z = 1..18. */
typedef struct {
    double zv;
    double rl;
    double c[4];
} pw_gth_t;

static pw_gth_t pw_gth_default(int z) {
    static const pw_gth_t tbl[18] = {
        { 1.0, 0.200000, { -4.17890044,  0.72446331,  0.0, 0.0 } }, /* H  */
        { 2.0, 0.200000, { -9.11202340,  1.69836797,  0.0, 0.0 } }, /* He */
        { 1.0, 0.400000, { -1.40000000,  0.00000000,  0.0, 0.0 } }, /* Li */
        { 2.0, 0.325000, { -1.85513615,  0.00000000,  0.0, 0.0 } }, /* Be */
        { 3.0, 0.433930, { -5.57864200,  0.80425100,  0.0, 0.0 } }, /* B  */
        { 4.0, 0.348830, { -8.51377100,  1.22843200,  0.0, 0.0 } }, /* C  */
        { 5.0, 0.288904, { -12.2046419,  1.75582490,  0.0, 0.0 } }, /* N  */
        { 6.0, 0.247621, { -16.5803180,  2.39570100,  0.0, 0.0 } }, /* O  */
        { 7.0, 0.218524, { -21.3073610,  3.07286900,  0.0, 0.0 } }, /* F  */
        { 8.0, 0.194500, { -26.4000000,  3.80000000,  0.0, 0.0 } }, /* Ne */
        { 1.0, 0.885509, { -1.23884600,  0.00000000,  0.0, 0.0 } }, /* Na */
        { 2.0, 0.650000, { -2.20000000,  0.00000000,  0.0, 0.0 } }, /* Mg */
        { 3.0, 0.450000, { -8.49131500,  0.00000000,  0.0, 0.0 } }, /* Al */
        { 4.0, 0.440000, { -7.33610297,  0.00000000,  0.0, 0.0 } }, /* Si */
        { 5.0, 0.389000, { -8.54192800,  0.00000000,  0.0, 0.0 } }, /* P  */
        { 6.0, 0.350000, { -9.60000000,  0.00000000,  0.0, 0.0 } }, /* S  */
        { 7.0, 0.320000, { -10.8000000,  0.00000000,  0.0, 0.0 } }, /* Cl */
        { 8.0, 0.300000, { -12.0000000,  0.00000000,  0.0, 0.0 } }  /* Ar */
    };
    if (z >= 1 && z <= 18) return tbl[z - 1];
    pw_gth_t fb = { (double)(z > 0 ? z : 1), 0.4, { 0.0, 0.0, 0.0, 0.0 } };
    return fb;
}

void gdft_pw_cfg_init(gdft_pw_cfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->lattice[0] = 10.0;
    cfg->lattice[4] = 10.0;
    cfg->lattice[8] = 10.0;
    cfg->ecut = 10.0;
    cfg->nk[0] = 1;
    cfg->nk[1] = 1;
    cfg->nk[2] = 1;
    cfg->xc = GDFT_PW_XC_LDA;
    cfg->smear = GDFT_PW_SMEAR_FD;
    cfg->sigma = 1.0e-3;
    cfg->max_iter = 64;
    cfg->tol_e = 1.0e-10;
    cfg->tol_rho = 1.0e-8;
    cfg->mix_beta = 0.5;
    cfg->kerker_q0 = 0.8;
    cfg->diis_dim = 8;
    cfg->nthreads = 1;
}

void gdft_pw_res_free(gdft_pw_res *res) {
    if (!res) return;
    free(res->eigvals);
    free(res->occ);
    free(res->forces);
    free(res->kpts_ibz);
    free(res->kpts_wgt);
    free(res->dos_e);
    free(res->dos);
    memset(res, 0, sizeof(*res));
}

/* Lattice Geometry and Reciprocal Grid */

static double pw_recip_lattice(const double a[9], double b[9]) {
    const double *a0 = a + 0, *a1 = a + 3, *a2 = a + 6;
    const double c0[3] = { a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2], a1[0] * a2[1] - a1[1] * a2[0] };
    const double c1[3] = { a2[1] * a0[2] - a2[2] * a0[1], a2[2] * a0[0] - a2[0] * a0[2], a2[0] * a0[1] - a2[1] * a0[0] };
    const double c2[3] = { a0[1] * a1[2] - a0[2] * a1[1], a0[2] * a1[0] - a0[0] * a1[2], a0[0] * a1[1] - a0[1] * a1[0] };
    const double det = a0[0] * c0[0] + a0[1] * c0[1] + a0[2] * c0[2];
    const double vol = fabs(det);
    if (vol < 1.0e-12) return 0.0;
    const double fac = _PW_2PI / det;
    for (int d = 0; d < 3; d++) {
        b[0 + d] = fac * c0[d];
        b[3 + d] = fac * c1[d];
        b[6 + d] = fac * c2[d];
    }
    return vol;
}


/* Exact LDA (Slater + PW92) and PBE GGA Exchange-Correlation Kernels */

static void pw_lda_pw92_pt(double rho, double *eps_xc, double *v_xc) {
    if (rho < 1.0e-14) {
        *eps_xc = 0.0;
        *v_xc = 0.0;
        return;
    }
    /* Slater exchange */
    const double cx = -0.7385587663820224; /* -(3/4)*(3/pi)^(1/3) */
    const double rho13 = cbrt(rho);
    const double ex = cx * rho13;
    const double vx = (4.0 / 3.0) * ex;
    /* Perdew-Wang 92 unpolarized correlation */
    const double rs = cbrt(3.0 / (4.0 * _PW_PI * rho));
    const double srs = sqrt(rs);
    const double A = 0.0310907, a1 = 0.21370;
    const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const double q0 = -2.0 * A * (1.0 + a1 * rs);
    const double q1 = 2.0 * A * srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)));
    const double q1p = A * (b1 / srs + 2.0 * b2 + 3.0 * b3 * srs + 4.0 * b4 * rs);
    const double q2 = log(1.0 + 1.0 / q1);
    const double ec = q0 * q2;
    const double dec_drs = -2.0 * A * a1 * q2 - q0 * q1p / (q1 * q1 + q1);
    const double vc = ec - (rs / 3.0) * dec_drs;
    *eps_xc = ex + ec;
    *v_xc = vx + vc;
}

static void pw_pbe_pt(double rho, double sigma, double *eps_xc, double *v_rho, double *v_sig) {
    if (rho < 1.0e-14) {
        *eps_xc = 0.0;
        *v_rho = 0.0;
        *v_sig = 0.0;
        return;
    }
    /* Exchange: PBE96 */
    const double cx = -0.7385587663820224;
    const double rho13 = cbrt(rho);
    const double ex_lda = cx * rho13;
    const double kf = cbrt(3.0 * _PW_PI * _PW_PI * rho);
    const double s2 = sigma / (4.0 * kf * kf * rho * rho);
    const double kap = 0.804, mu = 0.2195149727645171;
    const double den_x = 1.0 + (mu / kap) * s2;
    const double fx = 1.0 + kap - kap / den_x;
    const double dfx_ds2 = mu / (den_x * den_x);
    const double ex = ex_lda * fx;
    const double ds2_drho = -(8.0 / 3.0) * s2 / rho;
    const double ds2_dsig = 1.0 / (4.0 * kf * kf * rho * rho);
    const double vx_rho = (4.0 / 3.0) * ex + rho * ex_lda * dfx_ds2 * ds2_drho;
    const double vx_sig = rho * ex_lda * dfx_ds2 * ds2_dsig;

    /* Correlation: PW92 + PBE96 gradient correction */
    const double rs = cbrt(3.0 / (4.0 * _PW_PI * rho));
    const double srs = sqrt(rs);
    const double A_pw = 0.0310907, a1 = 0.21370;
    const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const double q0 = -2.0 * A_pw * (1.0 + a1 * rs);
    const double q1 = 2.0 * A_pw * srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)));
    const double q1p = A_pw * (b1 / srs + 2.0 * b2 + 3.0 * b3 * srs + 4.0 * b4 * rs);
    const double q2 = log(1.0 + 1.0 / q1);
    const double ec_lda = q0 * q2;
    const double dec_drs = -2.0 * A_pw * a1 * q2 - q0 * q1p / (q1 * q1 + q1);
    const double dec_drho = -(rs / (3.0 * rho)) * dec_drs;

    const double gam = 0.031090690869654895; /* (1 - ln 2) / pi^2 */
    const double bet = 0.06672455060314922;
    const double ks = sqrt(4.0 * kf / _PW_PI);
    const double t2 = sigma / (4.0 * ks * ks * rho * rho);
    const double exp_ec = exp(-ec_lda / gam);
    const double exm1 = exp_ec - 1.0;
    const double Ac = (fabs(exm1) > 1.0e-15) ? ((bet / gam) / exm1) : 0.0;
    const double at2 = Ac * t2;
    const double num_c = 1.0 + at2;
    const double den_c = 1.0 + at2 + at2 * at2;
    const double frac = num_c / den_c;
    const double arg = 1.0 + (bet / gam) * t2 * frac;
    const double H = gam * log(arg);

    const double dH_dt2 = bet * (1.0 + 2.0 * at2) / (arg * den_c * den_c);
    const double dH_dAc = -bet * t2 * t2 * at2 * (2.0 + at2) / (arg * den_c * den_c);
    const double dAc_dec = (fabs(exm1) > 1.0e-15) ? (Ac * exp_ec / (gam * exm1)) : 0.0;
    const double dt2_drho = -(7.0 / 3.0) * t2 / rho;
    const double dt2_dsig = 1.0 / (4.0 * ks * ks * rho * rho);
    const double vc_rho = (ec_lda + H) + rho * (dec_drho + dH_dt2 * dt2_drho + dH_dAc * dAc_dec * dec_drho);
    const double vc_sig = rho * dH_dt2 * dt2_dsig;

    *eps_xc = ex + ec_lda + H;
    *v_rho = vx_rho + vc_rho;
    *v_sig = vx_sig + vc_sig;
}

/* Analytic Local GTH Form Factor and 3D Ewald Energy / Force / Stress */

static double pw_vloc_g(const pw_gth_t *g, double vol, double g2, double *dv_dg2_vol) {
    const double rl = g->rl, rl2 = rl * rl, rl3 = rl2 * rl;
    if (g2 < 1.0e-14) {
        if (dv_dg2_vol) *dv_dg2_vol = 0.0;
        const double csum = g->c[0] + 3.0 * g->c[1] + 15.0 * g->c[2] + 105.0 * g->c[3];
        return (_PW_2PI * g->zv * rl2 + _PW_SQRT_2PI3 * rl3 * csum) / vol;
    }
    const double x = g2 * rl2;
    const double e = exp(-0.5 * x);
    const double p = g->c[0] + g->c[1] * (3.0 - x) + g->c[2] * (15.0 - 10.0 * x + x * x)
                   + g->c[3] * (105.0 - 105.0 * x + 21.0 * x * x - x * x * x);
    const double v_vol = (-4.0 * _PW_PI * g->zv / g2 + _PW_SQRT_2PI3 * rl3 * p) * e;
    if (dv_dg2_vol) {
        const double dp = -g->c[1] + g->c[2] * (-10.0 + 2.0 * x) + g->c[3] * (-105.0 + 42.0 * x - 3.0 * x * x);
        const double df1 = 4.0 * _PW_PI * g->zv * e * (1.0 / (g2 * g2) + 0.5 * rl2 / g2);
        const double df2 = _PW_SQRT_2PI3 * rl3 * rl2 * e * (dp - 0.5 * p);
        *dv_dg2_vol = df1 + df2;
    }
    return v_vol / vol;
}

/* UPF Local Potential, Spherical Bessels, Solid Harmonics & Nonlocal KB */

static const double _PW_UPF_RC = 1.0;

static double pw_sph_bessel_jl_div_xl(int l, double x) {
    static const double dfact[5] = { 1.0, 3.0, 15.0, 105.0, 945.0 };
    if (l < 0 || l > 4) return 0.0;
    const double x2 = x * x;
    if (x < 0.05) {
        const double c1 = 1.0 / (2.0 * (double)(2 * l + 3));
        const double c2 = c1 / (4.0 * (double)(2 * l + 5));
        return (1.0 - x2 * c1 + x2 * x2 * c2) / dfact[l];
    }
    const double s = sin(x), c = cos(x), invx = 1.0 / x, invx2 = invx * invx;
    if (l == 0) return s * invx;
    if (l == 1) return (s * invx - c) * invx2;
    if (l == 2) return ((3.0 * invx2 - 1.0) * s - 3.0 * invx * c) * invx * invx2;
    if (l == 3) {
        const double invx3 = invx2 * invx;
        return ((15.0 * invx3 - 6.0 * invx) * s - (15.0 * invx2 - 1.0) * c) * invx2 * invx2;
    }
    const double invx3 = invx2 * invx, invx4 = invx2 * invx2;
    return ((105.0 * invx4 - 45.0 * invx2 + 1.0) * s - (105.0 * invx3 - 10.0 * invx) * c) * invx3 * invx2;
}

static void pw_solid_harm_grad(int l, int m, const double q[3], double *val, double grad[3]) {
    const double x = q[0], y = q[1], z = q[2];
    const double r2 = x * x + y * y + z * z;
    double v = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    if (l == 0) {
        v = 0.28209479177387814; /* 1 / sqrt(4*pi) */
    } else if (l == 1) {
        const double c1 = 0.48860251190291992; /* sqrt(3 / (4*pi)) */
        if (m == 0) { v = c1 * y; gy = c1; }
        else if (m == 1) { v = c1 * z; gz = c1; }
        else { v = c1 * x; gx = c1; }
    } else if (l == 2) {
        const double c2 = 1.0925484305920792; /* sqrt(15 / (4*pi)) */
        const double c20 = 0.31539156525252005; /* sqrt(5 / (16*pi)) */
        const double c22 = 0.5462742152960396;  /* sqrt(15 / (16*pi)) */
        if (m == 0) { v = c2 * x * y; gx = c2 * y; gy = c2 * x; }
        else if (m == 1) { v = c2 * y * z; gy = c2 * z; gz = c2 * y; }
        else if (m == 2) {
            v = c20 * (2.0 * z * z - x * x - y * y);
            gx = -2.0 * c20 * x; gy = -2.0 * c20 * y; gz = 4.0 * c20 * z;
        } else if (m == 3) { v = c2 * x * z; gx = c2 * z; gz = c2 * x; }
        else { v = c22 * (x * x - y * y); gx = 2.0 * c22 * x; gy = -2.0 * c22 * y; }
    } else if (l == 3) {
        const double c3a = 0.5900435899266435; /* sqrt(35 / (32*pi)) */
        const double c3b = 2.890611442640554;  /* sqrt(105 / (4*pi)) */
        const double c3c = 0.45704579946446574; /* sqrt(21 / (32*pi)) */
        const double c3d = 0.3731763325901154; /* sqrt(7 / (16*pi)) */
        const double c3e = 1.445305721320277;  /* sqrt(105 / (16*pi)) */
        if (m == 0) {
            v = c3a * y * (3.0 * x * x - y * y);
            gx = 6.0 * c3a * x * y; gy = 3.0 * c3a * (x * x - y * y);
        } else if (m == 1) {
            v = c3b * x * y * z;
            gx = c3b * y * z; gy = c3b * x * z; gz = c3b * x * y;
        } else if (m == 2) {
            v = c3c * y * (5.0 * z * z - r2);
            gx = -2.0 * c3c * x * y; gy = c3c * (4.0 * z * z - x * x - 3.0 * y * y); gz = 8.0 * c3c * y * z;
        } else if (m == 3) {
            v = c3d * z * (5.0 * z * z - 3.0 * r2);
            gx = -6.0 * c3d * x * z; gy = -6.0 * c3d * y * z; gz = 3.0 * c3d * (2.0 * z * z - x * x - y * y);
        } else if (m == 4) {
            v = c3c * x * (5.0 * z * z - r2);
            gx = c3c * (4.0 * z * z - 3.0 * x * x - y * y); gy = -2.0 * c3c * x * y; gz = 8.0 * c3c * x * z;
        } else if (m == 5) {
            v = c3e * z * (x * x - y * y);
            gx = 2.0 * c3e * x * z; gy = -2.0 * c3e * y * z; gz = c3e * (x * x - y * y);
        } else {
            v = c3a * x * (x * x - 3.0 * y * y);
            gx = 3.0 * c3a * (x * x - y * y); gy = -6.0 * c3a * x * y;
        }
    }
    if (val) *val = v;
    if (grad) { grad[0] = gx; grad[1] = gy; grad[2] = gz; }
}

static double pw_upf_vloc_g(const gdft_upf_t *upf, double vol, double g2, double *dv_dg2_vol) {
    const double zv = upf->z_valence, rc = _PW_UPF_RC, rc2 = rc * rc;
    const int n = upf->nmesh;
    const double g = sqrt(g2);
    double sr_int = 0.0, dsr_int = 0.0;
    for (int k = 0; k < n; k++) {
        const double r = upf->r[k];
        const double w = upf->rab[k] * ((k == 0 || k == n - 1) ? 0.5 : 1.0);
        const double erf_ov_r = (r > 1.0e-12) ? (erf(r / rc) / r) : (2.0 / (_PW_SQRT_PI * rc));
        const double vsr = upf->v_loc[k] + zv * erf_ov_r;
        const double r2 = r * r;
        const double gr = g * r;
        sr_int += w * r2 * vsr * pw_sph_bessel_jl_div_xl(0, gr);
        if (dv_dg2_vol && g2 >= 1.0e-14)
            dsr_int += w * r2 * r2 * vsr * pw_sph_bessel_jl_div_xl(1, gr);
    }
    if (g2 < 1.0e-14) {
        if (dv_dg2_vol) *dv_dg2_vol = 0.0;
        return (_PW_PI * zv * rc2 + 4.0 * _PW_PI * sr_int) / vol;
    }
    const double e = exp(-0.25 * g2 * rc2);
    const double v_vol = -4.0 * _PW_PI * zv * e / g2 + 4.0 * _PW_PI * sr_int;
    if (dv_dg2_vol) {
        const double df_lr = 4.0 * _PW_PI * zv * e * (1.0 / (g2 * g2) + 0.25 * rc2 / g2);
        const double df_sr = -2.0 * _PW_PI * dsr_int;
        *dv_dg2_vol = df_lr + df_sr;
    }
    return v_vol / vol;
}

static void pw_tab_interp(const double *f, int n, double dq, double q, int even_origin,
    double *val_out, double *df_dq_out) {
    if (!f || n < 2 || dq <= 0.0) {
        if (val_out) *val_out = 0.0;
        if (df_dq_out) *df_dq_out = 0.0;
        return;
    }
    const double qmax = (double)(n - 1) * dq;
    if (q <= 0.0) {
        if (val_out) *val_out = f[0];
        if (df_dq_out) {
            if (even_origin) {
                *df_dq_out = 0.0;
            } else if (n >= 3) {
                *df_dq_out = (-1.5 * f[0] + 2.0 * f[1] - 0.5 * f[2]) / dq;
            } else {
                *df_dq_out = (f[1] - f[0]) / dq;
            }
        }
        return;
    }
    if (q >= qmax) {
        if (val_out) *val_out = 0.0;
        if (df_dq_out) *df_dq_out = 0.0;
        return;
    }
    const double u = q / dq;
    int k = (int)floor(u);
    if (k < 0) k = 0;
    if (k >= n - 1) k = n - 2;
    const double t = u - (double)k;
    const double t2 = t * t, t3 = t2 * t;
    const double fk = f[k], fk1 = f[k + 1];
    double mk, mk1;
    if (k == 0) {
        mk = even_origin ? 0.0 : ((n >= 3) ? (-1.5 * f[0] + 2.0 * f[1] - 0.5 * f[2]) : (f[1] - f[0]));
    } else {
        mk = 0.5 * (f[k + 1] - f[k - 1]);
    }
    if (k + 1 == n - 1) {
        mk1 = 0.0;
    } else {
        mk1 = 0.5 * (f[k + 2] - f[k]);
    }
    if (val_out) {
        const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const double h10 = t3 - 2.0 * t2 + t;
        const double h01 = -2.0 * t3 + 3.0 * t2;
        const double h11 = t3 - t2;
        *val_out = h00 * fk + h10 * mk + h01 * fk1 + h11 * mk1;
    }
    if (df_dq_out) {
        const double dh00 = 6.0 * t2 - 6.0 * t;
        const double dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        const double dh01 = -6.0 * t2 + 6.0 * t;
        const double dh11 = 3.0 * t2 - 2.0 * t;
        *df_dq_out = (dh00 * fk + dh10 * mk + dh01 * fk1 + dh11 * mk1) / dq;
    }
}

static double pw_tab_vloc_g(const gdft_pw_tab_pp *tab, double vol, double g2, double *dv_dg2_vol) {
    const double zv = tab->z_valence;
    const double rc = tab->r_loc_lr;
    if (g2 < 1.0e-14) {
        if (dv_dg2_vol) *dv_dg2_vol = 0.0;
        double v0 = 0.0;
        pw_tab_interp(tab->v_loc_q, tab->nq_loc, tab->dq_loc, 0.0, 1, &v0, NULL);
        const double lr0 = (rc > 0.0) ? (_PW_PI * zv * rc * rc) : 0.0;
        return (lr0 + v0) / vol;
    }
    const double g = sqrt(g2);
    double vsr = 0.0, dvsr_dg = 0.0;
    pw_tab_interp(tab->v_loc_q, tab->nq_loc, tab->dq_loc, g, 1, &vsr, dv_dg2_vol ? &dvsr_dg : NULL);
    if (rc > 0.0) {
        const double rc2 = rc * rc;
        const double e = exp(-0.25 * g2 * rc2);
        const double v_vol = -4.0 * _PW_PI * zv * e / g2 + vsr;
        if (dv_dg2_vol) {
            const double df_lr = 4.0 * _PW_PI * zv * e * (1.0 / (g2 * g2) + 0.25 * rc2 / g2);
            *dv_dg2_vol = df_lr + dvsr_dg / (2.0 * g);
        }
        return v_vol / vol;
    }
    const double v_vol = -4.0 * _PW_PI * zv / g2 + vsr;
    if (dv_dg2_vol) *dv_dg2_vol = 4.0 * _PW_PI * zv / (g2 * g2) + dvsr_dg / (2.0 * g);
    return v_vol / vol;
}

static double pw_vloc_atom_g(const pw_gth_t *gth, const gdft_upf_t *upf,
    const gdft_pw_tab_pp *tab, double vol, double g2, double *dv_dg2_vol) {
    if (tab && tab->nq_loc > 1 && tab->dq_loc > 0.0 && tab->v_loc_q)
        return pw_tab_vloc_g(tab, vol, g2, dv_dg2_vol);
    if (upf) return pw_upf_vloc_g(upf, vol, g2, dv_dg2_vol);
    return pw_vloc_g(gth, vol, g2, dv_dg2_vol);
}

static void pw_tab_beta_radial(const gdft_pw_tab_pp *tab, int p, double q, double *h_val, double *g_val) {
    const int l = tab->proj_l[p];
    const double *bq = tab->beta_q + (size_t)p * (size_t)tab->nq_nl;
    const int even_origin = (l == 0) ? 1 : 0;
    double b = 0.0, db_dq = 0.0;
    pw_tab_interp(bq, tab->nq_nl, tab->dq_nl, q, even_origin, &b, (g_val || (l == 1 && q <= 1.0e-10)) ? &db_dq : NULL);
    if (l == 0) {
        *h_val = b;
        if (g_val) *g_val = (q > 1.0e-10) ? (db_dq / q) : 0.0;
        return;
    }
    if (q <= 1.0e-10) {
        *h_val = (l == 1) ? db_dq : 0.0;
        if (g_val) *g_val = 0.0;
        return;
    }
    double ql = q;
    for (int k = 1; k < l; k++) ql *= q;
    *h_val = b / ql;
    if (g_val) *g_val = (q * db_dq - (double)l * b) / (ql * q * q);
}

static void pw_upf_beta_radial(const gdft_upf_t *upf, int p, double q, double *h_val, double *g_val) {
    const int l = upf->proj_l[p];
    const int ncut = (upf->proj_rcut_idx[p] > 0 && upf->proj_rcut_idx[p] <= upf->nmesh)
                   ? upf->proj_rcut_idx[p] : upf->nmesh;
    const double *u = upf->beta + (size_t)p * (size_t)upf->nmesh;
    double h = 0.0, g = 0.0;
    for (int k = 0; k < ncut; k++) {
        const double r = upf->r[k];
        const double w = upf->rab[k] * ((k == 0 || k == ncut - 1) ? 0.5 : 1.0);
        const double qr = q * r;
        const double rl = (l == 0) ? 1.0 : ((l == 1) ? r : ((l == 2) ? r * r : r * r * r));
        const double ru = w * r * u[k] * rl;
        h += ru * pw_sph_bessel_jl_div_xl(l, qr);
        if (g_val) g -= ru * r * r * pw_sph_bessel_jl_div_xl(l + 1, qr);
    }
    *h_val = h;
    if (g_val) *g_val = g;
}

typedef struct {
    int natm;
    int nchan;
    const gdft_upf_t *const *upf;
    const gdft_pw_tab_pp *const *tab_pp;
    const double *xyz;
    int *atom_off; /* Length natm + 1 */
    int *chan_atom;
    int *chan_proj;
    int *chan_l;
    int *chan_m;
} pw_nl_spec_t;

static int pw_nl_atom_info(const pw_nl_spec_t *sp, int i,
    int *nproj_out, const int **proj_l_out, const double **dij_out, int *is_tab_out) {
    if (sp->tab_pp && sp->tab_pp[i]) {
        const gdft_pw_tab_pp *t = sp->tab_pp[i];
        if (t->nproj > 0 && t->nq_nl > 1 && t->dq_nl > 0.0 && t->proj_l && t->dij0 && t->beta_q) {
            if (nproj_out) *nproj_out = t->nproj;
            if (proj_l_out) *proj_l_out = t->proj_l;
            if (dij_out) *dij_out = t->dij0;
            if (is_tab_out) *is_tab_out = 1;
            return 1;
        }
        return 0;
    }
    if (sp->upf && sp->upf[i] && sp->upf[i]->nproj > 0) {
        const gdft_upf_t *u = sp->upf[i];
        if (nproj_out) *nproj_out = u->nproj;
        if (proj_l_out) *proj_l_out = u->proj_l;
        if (dij_out) *dij_out = u->dij;
        if (is_tab_out) *is_tab_out = 0;
        return 1;
    }
    return 0;
}

static int pw_nl_spec_init(int natm, const gdft_upf_t *const *upf,
    const gdft_pw_tab_pp *const *tab_pp, const double *xyz, pw_nl_spec_t *sp) {
    memset(sp, 0, sizeof(*sp));
    sp->natm = natm;
    sp->upf = upf;
    sp->tab_pp = tab_pp;
    sp->xyz = xyz;
    if ((!upf && !tab_pp) || natm <= 0) return 0;
    int nchan = 0;
    for (int i = 0; i < natm; i++) {
        int np = 0;
        const int *pl = NULL;
        if (!pw_nl_atom_info(sp, i, &np, &pl, NULL, NULL)) continue;
        for (int p = 0; p < np; p++) nchan += 2 * pl[p] + 1;
    }
    sp->nchan = nchan;
    if (nchan == 0) return 0;
    sp->atom_off = gdft_take((size_t)(natm + 1) * sizeof(int));
    sp->chan_atom = gdft_take((size_t)nchan * sizeof(int));
    sp->chan_proj = gdft_take((size_t)nchan * sizeof(int));
    sp->chan_l = gdft_take((size_t)nchan * sizeof(int));
    sp->chan_m = gdft_take((size_t)nchan * sizeof(int));
    if (!sp->atom_off || !sp->chan_atom || !sp->chan_proj || !sp->chan_l || !sp->chan_m) {
        sp->nchan = 0;
        return -1;
    }
    int c = 0;
    for (int i = 0; i < natm; i++) {
        sp->atom_off[i] = c;
        int np = 0;
        const int *pl = NULL;
        if (!pw_nl_atom_info(sp, i, &np, &pl, NULL, NULL)) continue;
        for (int p = 0; p < np; p++) {
            const int l = pl[p];
            for (int m = 0; m < 2 * l + 1; m++, c++) {
                sp->chan_atom[c] = i;
                sp->chan_proj[c] = p;
                sp->chan_l[c] = l;
                sp->chan_m[c] = m;
            }
        }
    }
    sp->atom_off[natm] = c;
    return 0;
}

static double complex pw_neg_i_pow(int l) {
    const int r = l & 3;
    if (r == 0) return 1.0;
    if (r == 1) return -I;
    if (r == 2) return -1.0;
    return I;
}

/* Crystal Space-Group Symmetry Detection & IBZ k-Point Reduction */

typedef struct {
    int nsym;
    int S[48][9];       /* Fractional integer rotation matrices: x' = S x + t */
    int S_inv_T[48][9]; /* Fractional k-point rotation matrices: k' = S^{-T} k */
    double t[48][3];    /* Fractional translations in [0, 1) */
    double R_cart[48][9]; /* Cartesian rotation matrices */
    int *atom_map;      /* Shape (nsym, natm): atom index J = atom_map[s*natm + I] */
} pw_sym_t;

static int pw_mat3_det_int(const int m[9]) {
    return m[0] * (m[4] * m[8] - m[5] * m[7])
         - m[1] * (m[3] * m[8] - m[5] * m[6])
         + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

static void pw_mat3_inv_T_int(const int m[9], int det, int out[9]) {
    /* Cofactor matrix divided by det equals M^{-T} */
    out[0] = (m[4] * m[8] - m[5] * m[7]) / det;
    out[1] = -(m[3] * m[8] - m[5] * m[6]) / det;
    out[2] = (m[3] * m[7] - m[4] * m[6]) / det;
    out[3] = -(m[1] * m[8] - m[2] * m[7]) / det;
    out[4] = (m[0] * m[8] - m[2] * m[6]) / det;
    out[5] = -(m[0] * m[7] - m[1] * m[6]) / det;
    out[6] = (m[1] * m[5] - m[2] * m[4]) / det;
    out[7] = -(m[0] * m[5] - m[2] * m[3]) / det;
    out[8] = (m[0] * m[4] - m[1] * m[3]) / det;
}

static double pw_wrap_diff(double a, double b) {
    double d = a - b;
    d -= floor(d + 0.5);
    return d;
}

static int pw_find_lattice_pg(const double a[9], int ops[48][9]) {
    double M[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            M[i][j] = a[3 * i + 0] * a[3 * j + 0] + a[3 * i + 1] * a[3 * j + 1] + a[3 * i + 2] * a[3 * j + 2];
    const double scale = fmax(M[0][0], fmax(M[1][1], M[2][2]));
    const double tol = 1.0e-5 * scale;
    int cand[3][64][3];
    int ncand[3] = { 0, 0, 0 };
    for (int v0 = -2; v0 <= 2; v0++)
        for (int v1 = -2; v1 <= 2; v1++)
            for (int v2 = -2; v2 <= 2; v2++) {
                if (v0 == 0 && v1 == 0 && v2 == 0) continue;
                const double vv[3] = { (double)v0, (double)v1, (double)v2 };
                double n2 = 0.0;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) n2 += vv[i] * M[i][j] * vv[j];
                for (int col = 0; col < 3; col++) {
                    if (fabs(n2 - M[col][col]) < tol && ncand[col] < 64) {
                        cand[col][ncand[col]][0] = v0;
                        cand[col][ncand[col]][1] = v1;
                        cand[col][ncand[col]][2] = v2;
                        ncand[col]++;
                    }
                }
            }
    int nops = 0;
    for (int i0 = 0; i0 < ncand[0] && nops < 48; i0++) {
        for (int i1 = 0; i1 < ncand[1] && nops < 48; i1++) {
            double d01 = 0.0;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) d01 += cand[0][i0][r] * M[r][c] * cand[1][i1][c];
            if (fabs(d01 - M[0][1]) > tol) continue;
            for (int i2 = 0; i2 < ncand[2] && nops < 48; i2++) {
                double d02 = 0.0, d12 = 0.0;
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        d02 += cand[0][i0][r] * M[r][c] * cand[2][i2][c];
                        d12 += cand[1][i1][r] * M[r][c] * cand[2][i2][c];
                    }
                if (fabs(d02 - M[0][2]) > tol || fabs(d12 - M[1][2]) > tol) continue;
                int S[9] = {
                    cand[0][i0][0], cand[1][i1][0], cand[2][i2][0],
                    cand[0][i0][1], cand[1][i1][1], cand[2][i2][1],
                    cand[0][i0][2], cand[1][i1][2], cand[2][i2][2]
                };
                const int det = pw_mat3_det_int(S);
                if (det != 1 && det != -1) continue;
                memcpy(ops[nops], S, 9 * sizeof(int));
                nops++;
            }
        }
    }
    return nops;
}

static void pw_detect_symmetry(const double a[9], const double b[9], int natm, const int *z,
    const double *xyz, const gdft_upf_t *const *upf, const gdft_pw_tab_pp *const *tab_pp,
    const int *nfft_best, pw_sym_t *sym, int *atom_map_buf) {
    memset(sym, 0, sizeof(*sym));
    sym->atom_map = atom_map_buf;
    int pg[48][9];
    const int npg = pw_find_lattice_pg(a, pg);

    /* Convert atomic Cartesian coordinates to fractional coordinates x = (b / 2pi) * r */
    const gdft_mark mk = gdft_arena_mark();
    const int n_chk = (natm > 0) ? natm : 0;
    double *xfrac = (n_chk > 0) ? (double *)gdft_take((size_t)n_chk * 3u * sizeof(double)) : NULL;
    int *map_tmp = (n_chk > 0) ? (int *)gdft_take((size_t)n_chk * sizeof(int)) : NULL;
    for (int i = 0; i < n_chk; i++) {
        for (int d = 0; d < 3; d++) {
            double f = (b[3 * d + 0] * xyz[3 * i + 0] + b[3 * d + 1] * xyz[3 * i + 1]
                      + b[3 * d + 2] * xyz[3 * i + 2]) / _PW_2PI;
            f -= floor(f);
            if (f >= 1.0 - 1.0e-12) f = 0.0;
            xfrac[3 * i + d] = f;
        }
    }

    for (int io = 0; io < npg && sym->nsym < 48; io++) {
        const int *S = pg[io];
        if (nfft_best) {
            int ok_fft = 1;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    if (S[3 * r + c] != 0 && (nfft_best[r] * abs(S[3 * r + c])) % nfft_best[c] != 0)
                        ok_fft = 0;
            if (!ok_fft) continue;
        }
        int n_cand_t = (natm == 0) ? 1 : n_chk;
        for (int j0 = 0; j0 < n_cand_t; j0++) {
            if (natm > 0) {
                if (z && z[j0] != z[0]) continue;
                if (upf && upf[j0] != upf[0]) continue;
                if (tab_pp && tab_pp[j0] != tab_pp[0]) continue;
            }
            double t[3] = { 0.0, 0.0, 0.0 };
            if (natm > 0) {
                for (int d = 0; d < 3; d++) {
                    const double sx = S[3 * d + 0] * xfrac[0] + S[3 * d + 1] * xfrac[1]
                                    + S[3 * d + 2] * xfrac[2];
                    double td = xfrac[3 * j0 + d] - sx;
                    td -= floor(td);
                    if (td >= 1.0 - 1.0e-9 || td < 1.0e-9) td = 0.0;
                    t[d] = td;
                }
            }
            if (nfft_best) {
                int ok_t = 1;
                for (int d = 0; d < 3; d++) {
                    const double nt = t[d] * (double)nfft_best[d];
                    if (fabs(nt - floor(nt + 0.5)) > 1.0e-4) ok_t = 0;
                }
                if (!ok_t) continue;
            }
            int all_ok = 1;
            for (int i = 0; i < n_chk; i++) {
                double xp[3];
                for (int d = 0; d < 3; d++) {
                    xp[d] = S[3 * d + 0] * xfrac[3 * i + 0] + S[3 * d + 1] * xfrac[3 * i + 1]
                          + S[3 * d + 2] * xfrac[3 * i + 2] + t[d];
                }
                int match = -1;
                for (int j = 0; j < n_chk; j++) {
                    if (z && z[j] != z[i]) continue;
                    if (upf && upf[j] != upf[i]) continue;
                    if (tab_pp && tab_pp[j] != tab_pp[i]) continue;
                    const double d0 = pw_wrap_diff(xp[0], xfrac[3 * j + 0]);
                    const double d1 = pw_wrap_diff(xp[1], xfrac[3 * j + 1]);
                    const double d2 = pw_wrap_diff(xp[2], xfrac[3 * j + 2]);
                    if (d0 * d0 + d1 * d1 + d2 * d2 < 1.0e-10) { match = j; break; }
                }
                if (match < 0) { all_ok = 0; break; }
                map_tmp[i] = match;
            }
            if (!all_ok) continue;

            const int s = sym->nsym;
            memcpy(sym->S[s], S, 9 * sizeof(int));
            const int det = pw_mat3_det_int(S);
            pw_mat3_inv_T_int(S, det, sym->S_inv_T[s]);
            for (int d = 0; d < 3; d++) sym->t[s][d] = t[d];
            /* Cartesian rotation R_cart = A^T * S * (B / 2pi) */
            for (int al = 0; al < 3; al++) {
                for (int be = 0; be < 3; be++) {
                    double v = 0.0;
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++)
                            v += a[3 * r + al] * (double)S[3 * r + c] * (b[3 * c + be] / _PW_2PI);
                    sym->R_cart[s][3 * al + be] = v;
                }
            }
            if (atom_map_buf && n_chk > 0) memcpy(atom_map_buf + (size_t)s * (size_t)natm, map_tmp, (size_t)n_chk * sizeof(int));
            sym->nsym++;
            break; /* One valid translation per point-group rotation (primitive cell) */
        }
    }
    if (sym->nsym == 0) {
        static const int id9[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        memcpy(sym->S[0], id9, 9 * sizeof(int));
        memcpy(sym->S_inv_T[0], id9, 9 * sizeof(int));
        for (int i = 0; i < 9; i++) sym->R_cart[0][i] = (double)id9[i];
        if (atom_map_buf) for (int i = 0; i < natm; i++) atom_map_buf[i] = i;
        sym->nsym = 1;
    }
    gdft_arena_free(mk);
}

int gdft_pw_ibz_reduce(const double lattice[9], int natm, const int *z, const double *xyz,
    const int nk[3], int time_reversal, int *nsym_out, int *nk_ibz_out,
    double *kpts_ibz_frac, double *kpts_wgt, int *k_map_full_to_ibz) {
    GDFT_SPAN_STAGE(sp, "pw", "ibz_reduce");
    if (!lattice || !nk || !nk_ibz_out || !kpts_ibz_frac || !kpts_wgt) return -1;
    if (nk[0] <= 0 || nk[1] <= 0 || nk[2] <= 0) return -1;
    double b[9];
    if (pw_recip_lattice(lattice, b) <= 1.0e-12) return -1;

    pw_sym_t sym;
    pw_detect_symmetry(lattice, b, natm, z, xyz, NULL, NULL, NULL, &sym, NULL);
    if (nsym_out) *nsym_out = sym.nsym;

    const int n0 = nk[0], n1 = nk[1], n2 = nk[2], nfull = n0 * n1 * n2;
    const gdft_mark mk = gdft_arena_mark();
    int *kmap = gdft_take((size_t)nfull * sizeof(int));
    for (int i = 0; i < nfull; i++) kmap[i] = -1;

    int nibz = 0;
    const int ntr = time_reversal ? 2 : 1;
    for (int i0 = 0; i0 < n0; i0++) {
        for (int i1 = 0; i1 < n1; i1++) {
            for (int i2 = 0; i2 < n2; i2++) {
                const int idx = (i0 * n1 + i1) * n2 + i2;
                if (kmap[idx] >= 0) continue;
                const int id = nibz++;
                const double kf[3] = { (double)i0 / (double)n0, (double)i1 / (double)n1, (double)i2 / (double)n2 };
                kpts_ibz_frac[3 * id + 0] = kf[0];
                kpts_ibz_frac[3 * id + 1] = kf[1];
                kpts_ibz_frac[3 * id + 2] = kf[2];
                int mult = 0;
                for (int s = 0; s < sym.nsym; s++) {
                    for (int tr = 0; tr < ntr; tr++) {
                        const double sgn = (tr == 0) ? 1.0 : -1.0;
                        double kr[3];
                        for (int d = 0; d < 3; d++) {
                            double v = sgn * (sym.S_inv_T[s][3 * d + 0] * kf[0]
                                            + sym.S_inv_T[s][3 * d + 1] * kf[1]
                                            + sym.S_inv_T[s][3 * d + 2] * kf[2]);
                            v -= floor(v);
                            if (v >= 1.0 - 1.0e-12) v = 0.0;
                            kr[d] = v;
                        }
                        const double g0 = kr[0] * (double)n0, g1 = kr[1] * (double)n1, g2 = kr[2] * (double)n2;
                        const int j0 = ((int)floor(g0 + 0.5)) % n0;
                        const int j1 = ((int)floor(g1 + 0.5)) % n1;
                        const int j2 = ((int)floor(g2 + 0.5)) % n2;
                        if (fabs(g0 - floor(g0 + 0.5)) > 1.0e-6 || fabs(g1 - floor(g1 + 0.5)) > 1.0e-6
                            || fabs(g2 - floor(g2 + 0.5)) > 1.0e-6)
                            continue;
                        const int jdx = (j0 * n1 + j1) * n2 + j2;
                        if (kmap[jdx] < 0) {
                            kmap[jdx] = id;
                            mult++;
                        }
                    }
                }
                kpts_wgt[id] = (double)mult / (double)nfull;
            }
        }
    }
    *nk_ibz_out = nibz;
    if (k_map_full_to_ibz) memcpy(k_map_full_to_ibz, kmap, (size_t)nfull * sizeof(int));
    gdft_arena_free(mk);
    return 0;
}

static void pw_symmetrize_rho(int nx, int ny, int nz, const pw_sym_t *sym, double *rho_r, double *tmp_r) {
    if (sym->nsym <= 1) return;
    const int ng = nx * ny * nz;
    memset(tmp_r, 0, (size_t)ng * sizeof(double));
    const double inv_n = 1.0 / (double)sym->nsym;
    const int N[3] = { nx, ny, nz };
    for (int s = 0; s < sym->nsym; s++) {
        int M[9], tr[3];
        for (int r = 0; r < 3; r++) {
            tr[r] = (int)floor(sym->t[s][r] * (double)N[r] + 0.5);
            for (int c = 0; c < 3; c++) M[3 * r + c] = (N[r] * sym->S[s][3 * r + c]) / N[c];
        }
        for (int ix = 0; ix < nx; ix++) {
            for (int iy = 0; iy < ny; iy++) {
                for (int iz = 0; iz < nz; iz++) {
                    int jx = (M[0] * ix + M[1] * iy + M[2] * iz + tr[0]) % nx;
                    int jy = (M[3] * ix + M[4] * iy + M[5] * iz + tr[1]) % ny;
                    int jz = (M[6] * ix + M[7] * iy + M[8] * iz + tr[2]) % nz;
                    if (jx < 0) jx += nx;
                    if (jy < 0) jy += ny;
                    if (jz < 0) jz += nz;
                    tmp_r[(jx * ny + jy) * nz + jz] += rho_r[(ix * ny + iy) * nz + iz];
                }
            }
        }
    }
    for (int g = 0; g < ng; g++) rho_r[g] = tmp_r[g] * inv_n;
}

static void pw_symmetrize_force_stress(int natm, const pw_sym_t *sym, double *forces, double stress[9]) {
    if (sym->nsym <= 1) return;
    const double inv_n = 1.0 / (double)sym->nsym;
    if (forces && natm > 0 && sym->atom_map) {
        const gdft_mark mk = gdft_arena_mark();
        double *ftmp = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
        for (int s = 0; s < sym->nsym; s++) {
            const double *R = sym->R_cart[s];
            for (int i = 0; i < natm; i++) {
                const int j = sym->atom_map[(size_t)s * (size_t)natm + i];
                const double *fi = forces + 3 * i;
                for (int al = 0; al < 3; al++)
                    ftmp[3 * j + al] += R[3 * al + 0] * fi[0] + R[3 * al + 1] * fi[1] + R[3 * al + 2] * fi[2];
            }
        }
        for (int i = 0; i < 3 * natm; i++) forces[i] = ftmp[i] * inv_n;
        gdft_arena_free(mk);
    }
    if (stress) {
        double stmp[9] = { 0 };
        for (int s = 0; s < sym->nsym; s++) {
            const double *R = sym->R_cart[s];
            for (int al = 0; al < 3; al++)
                for (int be = 0; be < 3; be++) {
                    double v = 0.0;
                    for (int g = 0; g < 3; g++)
                        for (int d = 0; d < 3; d++)
                            v += R[3 * al + g] * stress[3 * g + d] * R[3 * be + d];
                    stmp[3 * al + be] += v;
                }
        }
        for (int i = 0; i < 9; i++) stress[i] = stmp[i] * inv_n;
    }
}

/* Bloechl Linear Tetrahedron BZ Integration (DOS, IDOS & Occupations) */

static const int _PW_TET_CORNERS[6][4] = {
    { 0, 1, 3, 7 }, { 0, 1, 5, 7 }, { 0, 2, 3, 7 },
    { 0, 2, 6, 7 }, { 0, 4, 5, 7 }, { 0, 4, 6, 7 }
};

static void pw_sort4(double e[4], int idx[4]) {
    for (int i = 1; i < 4; i++) {
        const double ke = e[i];
        const int ki = idx[i];
        int j = i - 1;
        while (j >= 0 && e[j] > ke) {
            e[j + 1] = e[j];
            idx[j + 1] = idx[j];
            j--;
        }
        e[j + 1] = ke;
        idx[j + 1] = ki;
    }
}

static void pw_tetra_eval_one(const double e[4], double ef, double vt,
    double *n_out, double *d_out, double w_out[4]) {
    const double e1 = e[0], e2 = e[1], e3 = e[2], e4 = e[3];
    double nt = 0.0, dt = 0.0;
    double w[4] = { 0.0, 0.0, 0.0, 0.0 };
    if (ef <= e1) {
        nt = 0.0;
        dt = 0.0;
    } else if (ef >= e4) {
        nt = vt;
        dt = 0.0;
        w[0] = w[1] = w[2] = w[3] = 0.25 * vt;
    } else if (ef <= e2) {
        const double d21 = e2 - e1, d31 = e3 - e1, d41 = e4 - e1;
        const double de = ef - e1;
        if (d21 > 1.0e-14 && d31 > 1.0e-14 && d41 > 1.0e-14) {
            const double den = d21 * d31 * d41;
            nt = vt * de * de * de / den;
            dt = 3.0 * vt * de * de / den;
            if (w_out) {
                const double c = 0.25 * nt;
                w[1] = c * de / d21;
                w[2] = c * de / d31;
                w[3] = c * de / d41;
                w[0] = nt - w[1] - w[2] - w[3];
            }
        }
    } else if (ef <= e3) {
        const double d21 = e2 - e1, d31 = e3 - e1, d41 = e4 - e1;
        const double d32 = e3 - e2, d42 = e4 - e2;
        const double de = ef - e2;
        if (d31 > 1.0e-14 && d41 > 1.0e-14 && d32 > 1.0e-14 && d42 > 1.0e-14) {
            const double pref = vt / (d31 * d41);
            const double q = (d31 + d42) / (d32 * d42);
            nt = pref * (d21 * d21 + 3.0 * d21 * de + 3.0 * de * de - q * de * de * de);
            dt = pref * (3.0 * d21 + 6.0 * de - 3.0 * q * de * de);
            if (w_out) {
                const double c1 = 0.25 * vt * (ef - e1) * (ef - e1) / (d41 * d31);
                const double c2 = 0.25 * vt * (ef - e1) * (ef - e2) * (e3 - ef) / (d41 * d32 * d31);
                const double c3 = 0.25 * vt * (ef - e2) * (ef - e2) * (e4 - ef) / (d42 * d32 * d41);
                w[0] = c1 + (c1 + c2) * (e3 - ef) / d31 + (c1 + c2 + c3) * (e4 - ef) / d41;
                w[1] = c1 + c2 + c3 + (c2 + c3) * (e3 - ef) / d32 + c3 * (e4 - ef) / d42;
                w[2] = (c1 + c2) * (ef - e1) / d31 + (c2 + c3) * (ef - e2) / d32;
                w[3] = (c1 + c2 + c3) * (ef - e1) / d41 + c3 * (ef - e2) / d42;
            }
        }
    } else {
        const double d41 = e4 - e1, d42 = e4 - e2, d43 = e4 - e3;
        const double de = e4 - ef;
        if (d41 > 1.0e-14 && d42 > 1.0e-14 && d43 > 1.0e-14) {
            const double den = d41 * d42 * d43;
            const double c4 = vt * de * de * de / den;
            nt = vt - c4;
            dt = 3.0 * vt * de * de / den;
            if (w_out) {
                const double c = 0.25 * c4;
                w[0] = 0.25 * vt - c * de / d41;
                w[1] = 0.25 * vt - c * de / d42;
                w[2] = 0.25 * vt - c * de / d43;
                w[3] = nt - w[0] - w[1] - w[2];
            }
        } else {
            nt = vt;
            w[0] = w[1] = w[2] = w[3] = 0.25 * vt;
        }
    }
    if (w_out) {
        /* Bloechl curvature correction (sum_i dw_i = 0 identically) */
        const double esum = e1 + e2 + e3 + e4;
        for (int i = 0; i < 4; i++) w_out[i] = w[i] + (dt / 40.0) * (esum - 4.0 * e[i]);
    }
    if (n_out) *n_out = nt;
    if (d_out) *d_out = dt;
}

int gdft_pw_tetra_dos(const int nk[3], int nbands, const int *k_map, const double *eigvals_ibz,
    int n_dos, const double *e_grid, double *dos_out, double *idos_out) {
    GDFT_SPAN_STAGE(sp, "pw", "tetra_dos");
    if (!nk || !eigvals_ibz || !e_grid || !dos_out || nbands <= 0 || n_dos <= 0) return -1;
    const int n0 = nk[0], n1 = nk[1], n2 = nk[2];
    if (n0 <= 0 || n1 <= 0 || n2 <= 0) return -1;
    const int nfull = n0 * n1 * n2;
    const double vt = 1.0 / (6.0 * (double)nfull);
    memset(dos_out, 0, (size_t)n_dos * sizeof(double));
    if (idos_out) memset(idos_out, 0, (size_t)n_dos * sizeof(double));

    for (int i0 = 0; i0 < n0; i0++) {
        for (int i1 = 0; i1 < n1; i1++) {
            for (int i2 = 0; i2 < n2; i2++) {
                int cube[8];
                for (int b = 0; b < 8; b++) {
                    const int j0 = (i0 + ((b >> 0) & 1)) % n0;
                    const int j1 = (i1 + ((b >> 1) & 1)) % n1;
                    const int j2 = (i2 + ((b >> 2) & 1)) % n2;
                    const int full_idx = (j0 * n1 + j1) * n2 + j2;
                    cube[b] = k_map ? k_map[full_idx] : full_idx;
                }
                for (int t = 0; t < 6; t++) {
                    for (int ib = 0; ib < nbands; ib++) {
                        double ev[4];
                        int idx[4] = { 0, 1, 2, 3 };
                        for (int c = 0; c < 4; c++) ev[c] = eigvals_ibz[(size_t)cube[_PW_TET_CORNERS[t][c]] * (size_t)nbands + ib];
                        pw_sort4(ev, idx);
                        for (int ie = 0; ie < n_dos; ie++) {
                            double nt = 0.0, dt = 0.0;
                            pw_tetra_eval_one(ev, e_grid[ie], vt, &nt, &dt, NULL);
                            dos_out[ie] += 2.0 * dt;
                            if (idos_out) idos_out[ie] += 2.0 * nt;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static double pw_solve_fermi_tetra(const int nk_mesh[3], int nk_ibz, int nb, const int *k_map,
    const double *kwgt, const double *eig, double nelec, double *occ, double *e_ent_out, double *nelec_out) {
    const int n0 = nk_mesh[0], n1 = nk_mesh[1], n2 = nk_mesh[2], nfull = n0 * n1 * n2;
    const double vt = 1.0 / (6.0 * (double)nfull);
    double elo = eig[0], ehi = eig[0];
    for (int i = 1; i < nk_ibz * nb; i++) {
        if (eig[i] < elo) elo = eig[i];
        if (eig[i] > ehi) ehi = eig[i];
    }
    elo -= 0.5;
    ehi += 0.5;
    double ef = 0.5 * (elo + ehi), dummy_dos = 0.0;
    for (int it = 0; it < 100; it++) {
        ef = 0.5 * (elo + ehi);
        double idos = 0.0;
        gdft_pw_tetra_dos(nk_mesh, nb, k_map, eig, 1, &ef, &dummy_dos, &idos);
        if (fabs(idos - nelec) < 1.0e-13 || (ehi - elo) < 1.0e-14) break;
        if (idos < nelec) elo = ef;
        else ehi = ef;
    }
    memset(occ, 0, (size_t)(nk_ibz * nb) * sizeof(double));
    for (int i0 = 0; i0 < n0; i0++) {
        for (int i1 = 0; i1 < n1; i1++) {
            for (int i2 = 0; i2 < n2; i2++) {
                int cube[8];
                for (int b = 0; b < 8; b++) {
                    const int j0 = (i0 + ((b >> 0) & 1)) % n0;
                    const int j1 = (i1 + ((b >> 1) & 1)) % n1;
                    const int j2 = (i2 + ((b >> 2) & 1)) % n2;
                    const int full_idx = (j0 * n1 + j1) * n2 + j2;
                    cube[b] = k_map ? k_map[full_idx] : full_idx;
                }
                for (int t = 0; t < 6; t++) {
                    for (int ib = 0; ib < nb; ib++) {
                        double ev[4], wt[4];
                        int cid[4];
                        for (int c = 0; c < 4; c++) {
                            cid[c] = cube[_PW_TET_CORNERS[t][c]];
                            ev[c] = eig[(size_t)cid[c] * (size_t)nb + ib];
                        }
                        pw_sort4(ev, cid);
                        pw_tetra_eval_one(ev, ef, vt, NULL, NULL, wt);
                        for (int c = 0; c < 4; c++) occ[(size_t)cid[c] * (size_t)nb + ib] += 2.0 * wt[c];
                    }
                }
            }
        }
    }
    double ntot = 0.0;
    for (int ik = 0; ik < nk_ibz; ik++) {
        const double inv_wk = (kwgt[ik] > 1.0e-15) ? (1.0 / kwgt[ik]) : 0.0;
        for (int ib = 0; ib < nb; ib++) {
            occ[(size_t)ik * (size_t)nb + ib] *= inv_wk;
            ntot += kwgt[ik] * occ[(size_t)ik * (size_t)nb + ib];
        }
    }
    if (e_ent_out) *e_ent_out = 0.0;
    if (nelec_out) *nelec_out = ntot;
    return ef;
}

static double pw_ewald_3d(int natm, const double *zv, const double *xyz, const double a[9], const double b[9],
    double vol, double *forces, double stress[9]) {
    if (forces) memset(forces, 0, (size_t)(3 * natm) * sizeof(double));
    if (stress) memset(stress, 0, 9 * sizeof(double));
    if (natm <= 0) return 0.0;
    double qsum = 0.0, q2sum = 0.0;
    for (int i = 0; i < natm; i++) {
        qsum += zv[i];
        q2sum += zv[i] * zv[i];
    }
    if (q2sum < 1.0e-20) return 0.0;
    double eta = sqrt(_PW_PI) * pow((double)natm / (vol * vol), 1.0 / 6.0);
    if (eta < 0.25) eta = 0.25;
    if (eta > 1.5) eta = 1.5;
    const double rcut = 6.5 / eta, gcut = 13.0 * eta;
    const double rcut2 = rcut * rcut, gcut2 = gcut * gcut;

    /* Determine real-space and reciprocal-space integer bounds */
    int nr[3], ng[3];
    for (int d = 0; d < 3; d++) {
        const double bn = sqrt(b[3 * d] * b[3 * d] + b[3 * d + 1] * b[3 * d + 1] + b[3 * d + 2] * b[3 * d + 2]);
        const double an = sqrt(a[3 * d] * a[3 * d] + a[3 * d + 1] * a[3 * d + 1] + a[3 * d + 2] * a[3 * d + 2]);
        nr[d] = (int)ceil(rcut * bn / _PW_2PI) + 1;
        ng[d] = (int)ceil(gcut * an / _PW_2PI) + 1;
        if (nr[d] > 12) nr[d] = 12;
        if (ng[d] > 12) ng[d] = 12;
    }

    double e_real = 0.0;
    for (int i = 0; i < natm; i++) {
        for (int j = 0; j < natm; j++) {
            const double qij = zv[i] * zv[j];
            for (int n0 = -nr[0]; n0 <= nr[0]; n0++)
                for (int n1 = -nr[1]; n1 <= nr[1]; n1++)
                    for (int n2 = -nr[2]; n2 <= nr[2]; n2++) {
                        if (i == j && n0 == 0 && n1 == 0 && n2 == 0) continue;
                        const double dx = xyz[3 * i + 0] - xyz[3 * j + 0] + n0 * a[0] + n1 * a[3] + n2 * a[6];
                        const double dy = xyz[3 * i + 1] - xyz[3 * j + 1] + n0 * a[1] + n1 * a[4] + n2 * a[7];
                        const double dz = xyz[3 * i + 2] - xyz[3 * j + 2] + n0 * a[2] + n1 * a[5] + n2 * a[8];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > rcut2 || r2 < 1.0e-18) continue;
                        const double r = sqrt(r2);
                        const double er = eta * r;
                        const double erfc_v = erfc(er);
                        e_real += 0.5 * qij * erfc_v / r;
                        const double df = qij * (erfc_v / (r2 * r) + (2.0 * eta / _PW_SQRT_PI) * exp(-er * er) / r2);
                        if (forces) {
                            forces[3 * i + 0] += df * dx;
                            forces[3 * i + 1] += df * dy;
                            forces[3 * i + 2] += df * dz;
                        }
                        if (stress) {
                            const double vfac = -0.5 * df / vol;
                            const double dv[3] = { dx, dy, dz };
                            for (int al = 0; al < 3; al++)
                                for (int be = 0; be < 3; be++)
                                    stress[3 * al + be] += vfac * dv[al] * dv[be];
                        }
                    }
        }
    }

    double e_recip = 0.0;
    const double inv_4eta2 = 1.0 / (4.0 * eta * eta);
    for (int m0 = -ng[0]; m0 <= ng[0]; m0++)
        for (int m1 = -ng[1]; m1 <= ng[1]; m1++)
            for (int m2 = -ng[2]; m2 <= ng[2]; m2++) {
                if (m0 == 0 && m1 == 0 && m2 == 0) continue;
                const double gx = m0 * b[0] + m1 * b[3] + m2 * b[6];
                const double gy = m0 * b[1] + m1 * b[4] + m2 * b[7];
                const double gz = m0 * b[2] + m1 * b[5] + m2 * b[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > gcut2) continue;
                double sr = 0.0, si = 0.0;
                for (int i = 0; i < natm; i++) {
                    const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                    sr += zv[i] * cos(gr);
                    si -= zv[i] * sin(gr);
                }
                const double s2 = sr * sr + si * si;
                const double fac = (_PW_2PI / vol) * exp(-g2 * inv_4eta2) / g2;
                e_recip += fac * s2;
                if (forces) {
                    const double fpref = 2.0 * fac;
                    for (int i = 0; i < natm; i++) {
                        const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                        const double fmag = fpref * zv[i] * (sin(gr) * sr + cos(gr) * si);
                        forces[3 * i + 0] += fmag * gx;
                        forces[3 * i + 1] += fmag * gy;
                        forces[3 * i + 2] += fmag * gz;
                    }
                }
                if (stress) {
                    const double gv[3] = { gx, gy, gz };
                    const double term = fac * s2 / vol;
                    const double kfac = 2.0 * (1.0 / g2 + inv_4eta2);
                    for (int al = 0; al < 3; al++)
                        for (int be = 0; be < 3; be++)
                            stress[3 * al + be] += term * (kfac * gv[al] * gv[be] - (al == be ? 1.0 : 0.0));
                }
            }

    const double e_self = -(eta / _PW_SQRT_PI) * q2sum;
    const double e_bg = -(_PW_PI / (2.0 * eta * eta * vol)) * qsum * qsum;
    if (stress) {
        const double s_bg = -e_bg / vol;
        stress[0] += s_bg;
        stress[4] += s_bg;
        stress[8] += s_bg;
    }
    return e_real + e_recip + e_self + e_bg;
}

/* Metallic Smearing Occupations & Chemical Potential Solver */

static void pw_smear_occ(int kind, double x, double *f, double *s_ent) {
    /* Returns single-spin occupation f(x) in [0, 1] and dimensionless entropy weight s(x) so E_ent = -sigma * sum w_k g_s s(x). */
    if (kind == GDFT_PW_SMEAR_GAUSS) {
        *f = 0.5 * erfc(x);
        *s_ent = (0.5 / _PW_SQRT_PI) * exp(-x * x);
    } else if (kind == GDFT_PW_SMEAR_MP1) {
        const double ex2 = exp(-x * x);
        *f = 0.5 * erfc(x) + (x / (2.0 * _PW_SQRT_PI)) * ex2;
        *s_ent = (1.0 / (4.0 * _PW_SQRT_PI)) * (1.0 - 2.0 * x * x) * ex2;
    } else {
        /* Fermi-Dirac */
        if (x > 40.0) {
            *f = 0.0;
            *s_ent = 0.0;
        } else if (x < -40.0) {
            *f = 1.0;
            *s_ent = 0.0;
        } else {
            const double fv = 1.0 / (1.0 + exp(x));
            *f = fv;
            *s_ent = (fv > 1.0e-15 && fv < 1.0 - 1.0e-15) ? -(fv * log(fv) + (1.0 - fv) * log(1.0 - fv)) : 0.0;
        }
    }
}

static double pw_solve_fermi(int nk, int nb, const double *kwgt, const double *eig, double nelec,
    int smear, double sigma, double *occ, double *e_ent_out, double *nelec_out) {
    const double sig = (sigma > 1.0e-12) ? sigma : 1.0e-4;
    double emin = eig[0], emax = eig[0];
    for (int i = 1; i < nk * nb; i++) {
        if (eig[i] < emin) emin = eig[i];
        if (eig[i] > emax) emax = eig[i];
    }
    double lo = emin - 20.0 * sig - 1.0;
    double hi = emax + 20.0 * sig + 1.0;
    double mu = 0.5 * (lo + hi);
    for (int it = 0; it < 120; it++) {
        mu = 0.5 * (lo + hi);
        double ntot = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            for (int ib = 0; ib < nb; ib++) {
                double fv, sv;
                pw_smear_occ(smear, (eig[ik * nb + ib] - mu) / sig, &fv, &sv);
                ntot += 2.0 * kwgt[ik] * fv;
            }
        }
        if (ntot < nelec) lo = mu;
        else hi = mu;
        if (fabs(ntot - nelec) < 1.0e-14 || (hi - lo) < 1.0e-15) break;
    }
    double ntot = 0.0, ent = 0.0;
    for (int ik = 0; ik < nk; ik++) {
        for (int ib = 0; ib < nb; ib++) {
            double fv, sv;
            pw_smear_occ(smear, (eig[ik * nb + ib] - mu) / sig, &fv, &sv);
            occ[ik * nb + ib] = 2.0 * fv;
            ntot += 2.0 * kwgt[ik] * fv;
            ent -= 2.0 * kwgt[ik] * sig * sv;
        }
    }
    *e_ent_out = ent;
    *nelec_out = ntot;
    return mu;
}

/* Matrix-Free Plane-Wave Hamiltonian Application and Block Davidson Solver */

enum { _PW_FFT_MAX_STAGES = 32 };

typedef struct {
    int n;
    int is_smooth;
    int nstages;
    int rad[_PW_FFT_MAX_STAGES];
    int m_val[_PW_FFT_MAX_STAGES];
    int tw_off[_PW_FFT_MAX_STAGES];
    double *tw_fwd; /* Precomputed twiddles [re, im] for sign=-1 */
    double *tw_bwd; /* Precomputed twiddles [re, im] for sign=+1 */
} pw_fft1d_plan_t;

typedef struct {
    int nx, ny, nz;
    int ngrid;
    int npw;
    int *g_idx;     /* Grid flat index for each plane wave (length npw) */
    double *ekin;   /* 0.5 * |k + G|^2 (length npw) */
    double *kpg;    /* (k + G) Cartesian vectors (length 3*npw) */
    int n_zsticks;  /* Number of non-empty (ix, iy) sticks along z */
    int *z_sticks;  /* Flat (ix * ny + iy) stick indices (length n_zsticks) */
    int n_xplanes;  /* Number of non-empty ix planes */
    int *x_planes;  /* Active ix indices (length n_xplanes) */
    pw_fft1d_plan_t px, py, pz;
    int nchan;      /* Total nonlocal KB projector channels (0 if local-only) */
    double complex *beta; /* Precomputed <k+G | beta_{I,p,m}>, shape (nchan, npw) */
    double *beta_re; /* Real part of beta, shape (nchan, npw) */
    double *beta_im; /* Imag part of beta, shape (nchan, npw) */
} pw_kbasis_t;

static int pw_fft1d_plan_init(int n, pw_fft1d_plan_t *pl) {
    memset(pl, 0, sizeof(*pl));
    pl->n = n;
    if (n <= 1) { pl->is_smooth = 1; return 0; }
    int rem = n, ns = 0, tot_tw = 0, m = 1;
    while (rem > 1 && ns < _PW_FFT_MAX_STAGES) {
        int r = 0;
        if ((rem % 4) == 0) r = 4;
        else if ((rem % 2) == 0) r = 2;
        else if ((rem % 3) == 0) r = 3;
        else if ((rem % 5) == 0) r = 5;
        else break;
        pl->rad[ns] = r;
        pl->m_val[ns] = m;
        pl->tw_off[ns] = tot_tw;
        tot_tw += (r - 1) * m;
        m *= r;
        rem /= r;
        ns++;
    }
    if (rem != 1) { pl->is_smooth = 0; return 0; }
    pl->is_smooth = 1;
    pl->nstages = ns;
    pl->tw_fwd = gdft_take((size_t)(2 * (tot_tw > 0 ? tot_tw : 1)) * sizeof(double));
    pl->tw_bwd = gdft_take((size_t)(2 * (tot_tw > 0 ? tot_tw : 1)) * sizeof(double));
    if (!pl->tw_fwd || !pl->tw_bwd) return -1;
    for (int s = 0; s < ns; s++) {
        const int r = pl->rad[s], ms = pl->m_val[s], off = pl->tw_off[s];
        const double d_ang = 2.0 * _PW_PI / (double)(r * ms);
        for (int j = 0; j < ms; j++) {
            for (int p = 1; p < r; p++) {
                const double ang = d_ang * (double)(p * j);
                const double c = cos(ang), sn = sin(ang);
                const int idx = 2 * (off + j * (r - 1) + (p - 1));
                pl->tw_bwd[idx + 0] = c; pl->tw_bwd[idx + 1] = sn;
                pl->tw_fwd[idx + 0] = c; pl->tw_fwd[idx + 1] = -sn;
            }
        }
    }
    return 0;
}

static void pw_stockham_stage(int r, int q, int ms, int m, int sgn, const double *restrict tws,
    const double *restrict in, double *restrict out) {
    const int st = 2 * m;
    const double s3 = (double)sgn * 0.86602540378443864676;
    const double c51 = 0.30901699437494742410, c52 = -0.80901699437494742410;
    const double s51 = (double)sgn * 0.95105651629515357212;
    const double s52 = (double)sgn * 0.58778525229247312917;
    for (int k = 0; k < q; k++) {
        for (int j = 0; j < ms; j++) {
            const double *twj = tws + 2 * j * (r - 1);
            const double *in0 = in + (size_t)(k * ms + j) * st;
            double *out0 = out + (size_t)(k * r * ms + j) * st;
            if (r == 2) {
                const double *in1 = in + (size_t)((q + k) * ms + j) * st;
                double *out1 = out + (size_t)((k * 2 + 1) * ms + j) * st;
                const double w1r = twj[0], w1i = twj[1];
                for (int i = 0; i < m; i++) {
                    const double a0r = in0[2 * i], a0i = in0[2 * i + 1];
                    const double a1r = in1[2 * i] * w1r - in1[2 * i + 1] * w1i;
                    const double a1i = in1[2 * i] * w1i + in1[2 * i + 1] * w1r;
                    out0[2 * i] = a0r + a1r; out0[2 * i + 1] = a0i + a1i;
                    out1[2 * i] = a0r - a1r; out1[2 * i + 1] = a0i - a1i;
                }
            } else if (r == 4) {
                const double *in1 = in + (size_t)((q + k) * ms + j) * st;
                const double *in2 = in + (size_t)((2 * q + k) * ms + j) * st;
                const double *in3 = in + (size_t)((3 * q + k) * ms + j) * st;
                double *out1 = out + (size_t)((k * 4 + 1) * ms + j) * st;
                double *out2 = out + (size_t)((k * 4 + 2) * ms + j) * st;
                double *out3 = out + (size_t)((k * 4 + 3) * ms + j) * st;
                const double w1r = twj[0], w1i = twj[1], w2r = twj[2], w2i = twj[3], w3r = twj[4], w3i = twj[5];
                const double ds = (double)sgn;
                for (int i = 0; i < m; i++) {
                    const double a0r = in0[2 * i], a0i = in0[2 * i + 1];
                    const double a1r = in1[2 * i] * w1r - in1[2 * i + 1] * w1i;
                    const double a1i = in1[2 * i] * w1i + in1[2 * i + 1] * w1r;
                    const double a2r = in2[2 * i] * w2r - in2[2 * i + 1] * w2i;
                    const double a2i = in2[2 * i] * w2i + in2[2 * i + 1] * w2r;
                    const double a3r = in3[2 * i] * w3r - in3[2 * i + 1] * w3i;
                    const double a3i = in3[2 * i] * w3i + in3[2 * i + 1] * w3r;
                    const double t0r = a0r + a2r, t0i = a0i + a2i;
                    const double t1r = a0r - a2r, t1i = a0i - a2i;
                    const double t2r = a1r + a3r, t2i = a1i + a3i;
                    const double d3r = a1r - a3r, d3i = a1i - a3i;
                    const double t3r = -ds * d3i, t3i = ds * d3r;
                    out0[2 * i] = t0r + t2r; out0[2 * i + 1] = t0i + t2i;
                    out2[2 * i] = t0r - t2r; out2[2 * i + 1] = t0i - t2i;
                    out1[2 * i] = t1r + t3r; out1[2 * i + 1] = t1i + t3i;
                    out3[2 * i] = t1r - t3r; out3[2 * i + 1] = t1i - t3i;
                }
            } else if (r == 3) {
                const double *in1 = in + (size_t)((q + k) * ms + j) * st;
                const double *in2 = in + (size_t)((2 * q + k) * ms + j) * st;
                double *out1 = out + (size_t)((k * 3 + 1) * ms + j) * st;
                double *out2 = out + (size_t)((k * 3 + 2) * ms + j) * st;
                const double w1r = twj[0], w1i = twj[1], w2r = twj[2], w2i = twj[3];
                for (int i = 0; i < m; i++) {
                    const double a0r = in0[2 * i], a0i = in0[2 * i + 1];
                    const double a1r = in1[2 * i] * w1r - in1[2 * i + 1] * w1i;
                    const double a1i = in1[2 * i] * w1i + in1[2 * i + 1] * w1r;
                    const double a2r = in2[2 * i] * w2r - in2[2 * i + 1] * w2i;
                    const double a2i = in2[2 * i] * w2i + in2[2 * i + 1] * w2r;
                    const double t1r = a1r + a2r, t1i = a1i + a2i;
                    const double d1r = a1r - a2r, d1i = a1i - a2i;
                    const double m0r = a0r - 0.5 * t1r, m0i = a0i - 0.5 * t1i;
                    const double t2r = -s3 * d1i, t2i = s3 * d1r;
                    out0[2 * i] = a0r + t1r; out0[2 * i + 1] = a0i + t1i;
                    out1[2 * i] = m0r + t2r; out1[2 * i + 1] = m0i + t2i;
                    out2[2 * i] = m0r - t2r; out2[2 * i + 1] = m0i - t2i;
                }
            } else {
                const double *in1 = in + (size_t)((q + k) * ms + j) * st;
                const double *in2 = in + (size_t)((2 * q + k) * ms + j) * st;
                const double *in3 = in + (size_t)((3 * q + k) * ms + j) * st;
                const double *in4 = in + (size_t)((4 * q + k) * ms + j) * st;
                double *out1 = out + (size_t)((k * 5 + 1) * ms + j) * st;
                double *out2 = out + (size_t)((k * 5 + 2) * ms + j) * st;
                double *out3 = out + (size_t)((k * 5 + 3) * ms + j) * st;
                double *out4 = out + (size_t)((k * 5 + 4) * ms + j) * st;
                const double w1r = twj[0], w1i = twj[1], w2r = twj[2], w2i = twj[3];
                const double w3r = twj[4], w3i = twj[5], w4r = twj[6], w4i = twj[7];
                for (int i = 0; i < m; i++) {
                    const double a0r = in0[2 * i], a0i = in0[2 * i + 1];
                    const double a1r = in1[2 * i] * w1r - in1[2 * i + 1] * w1i;
                    const double a1i = in1[2 * i] * w1i + in1[2 * i + 1] * w1r;
                    const double a2r = in2[2 * i] * w2r - in2[2 * i + 1] * w2i;
                    const double a2i = in2[2 * i] * w2i + in2[2 * i + 1] * w2r;
                    const double a3r = in3[2 * i] * w3r - in3[2 * i + 1] * w3i;
                    const double a3i = in3[2 * i] * w3i + in3[2 * i + 1] * w3r;
                    const double a4r = in4[2 * i] * w4r - in4[2 * i + 1] * w4i;
                    const double a4i = in4[2 * i] * w4i + in4[2 * i + 1] * w4r;
                    const double t1r = a1r + a4r, t1i = a1i + a4i;
                    const double t2r = a2r + a3r, t2i = a2i + a3i;
                    const double d1r = a1r - a4r, d1i = a1i - a4i;
                    const double d2r = a2r - a3r, d2i = a2i - a3i;
                    out0[2 * i] = a0r + t1r + t2r; out0[2 * i + 1] = a0i + t1i + t2i;
                    const double m1r = a0r + c51 * t1r + c52 * t2r, m1i = a0i + c51 * t1i + c52 * t2i;
                    const double m2r = a0r + c52 * t1r + c51 * t2r, m2i = a0i + c52 * t1i + c51 * t2i;
                    const double p1r = -(s51 * d1i + s52 * d2i), p1i = s51 * d1r + s52 * d2r;
                    const double p2r = -(s52 * d1i - s51 * d2i), p2i = s52 * d1r - s51 * d2r;
                    out1[2 * i] = m1r + p1r; out1[2 * i + 1] = m1i + p1i;
                    out4[2 * i] = m1r - p1r; out4[2 * i + 1] = m1i - p1i;
                    out2[2 * i] = m2r + p2r; out2[2 * i + 1] = m2i + p2i;
                    out3[2 * i] = m2r - p2r; out3[2 * i + 1] = m2i - p2i;
                }
            }
        }
    }
}

/* Stockham mixed-radix {4,2,3,5} batched 1D FFT across n rows of m contiguous complex values. */
static void pw_fft1d_batch(const pw_fft1d_plan_t *pl, double *restrict data, double *restrict tmp,
    int m, int sign, int normalize) {
    const int n = pl->n;
    if (n <= 1 || m <= 0) return;
    const int sgn = (sign >= 0) ? 1 : -1;
    const double *tw = (sgn > 0) ? pl->tw_bwd : pl->tw_fwd;
    double *src = data, *dst = tmp;
    int l = n;
    for (int s = 0; s < pl->nstages; s++) {
        const int r = pl->rad[s], ms = pl->m_val[s], q = l / r;
        pw_stockham_stage(r, q, ms, m, sgn, tw + 2 * pl->tw_off[s], src, dst);
        double *sw = src; src = dst; dst = sw;
        l = q;
    }
    const size_t tot = (size_t)n * (size_t)(2 * m);
    if (src != data) memcpy(data, src, tot * sizeof(double));
    if (normalize) {
        const double inv = 1.0 / (double)n;
        for (size_t k = 0; k < tot; k++) data[k] *= inv;
    }
}

static void pw_fft3d_g2r(const pw_kbasis_t *kb, const double complex *restrict c_in,
    double complex *restrict grid_buf, double complex *restrict work_buf) {
    const int nx = kb->nx, ny = kb->ny, nz = kb->nz, ng = kb->ngrid, npw = kb->npw;
    const int nyz = ny * nz;
    memset(grid_buf, 0, (size_t)ng * sizeof(double complex));
    for (int ig = 0; ig < npw; ig++) grid_buf[kb->g_idx[ig]] = c_in[ig];
    if (kb->pz.is_smooth) {
        for (int s = 0; s < kb->n_zsticks; s++)
            pw_fft1d_batch(&kb->pz, (double *)(grid_buf + (size_t)kb->z_sticks[s] * nz), (double *)work_buf, 1, +1, 1);
    } else {
        for (int s = 0; s < kb->n_zsticks; s++)
            gdft_fft1d_z(nz, (double *)(grid_buf + (size_t)kb->z_sticks[s] * nz), +1, 1);
    }
    if (kb->py.is_smooth) {
        for (int p = 0; p < kb->n_xplanes; p++)
            pw_fft1d_batch(&kb->py, (double *)(grid_buf + (size_t)kb->x_planes[p] * nyz), (double *)work_buf, nz, +1, 1);
    } else {
        for (int p = 0; p < kb->n_xplanes; p++) {
            double complex *plane = grid_buf + (size_t)kb->x_planes[p] * nyz;
            for (int iz = 0; iz < nz; iz++) {
                for (int iy = 0; iy < ny; iy++) work_buf[iy] = plane[iy * nz + iz];
                gdft_fft1d_z(ny, (double *)work_buf, +1, 1);
                for (int iy = 0; iy < ny; iy++) plane[iy * nz + iz] = work_buf[iy];
            }
        }
    }
    if (kb->px.is_smooth) {
        pw_fft1d_batch(&kb->px, (double *)grid_buf, (double *)work_buf, nyz, +1, 1);
    } else {
        for (int off = 0; off < nyz; off++) {
            for (int ix = 0; ix < nx; ix++) work_buf[ix] = grid_buf[(size_t)ix * nyz + off];
            gdft_fft1d_z(nx, (double *)work_buf, +1, 1);
            for (int ix = 0; ix < nx; ix++) grid_buf[(size_t)ix * nyz + off] = work_buf[ix];
        }
    }
}

static void pw_fft3d_r2g(const pw_kbasis_t *kb, double complex *restrict grid_buf,
    const double complex *restrict c_in, double complex *restrict hc_out,
    double complex *restrict work_buf) {
    const int nx = kb->nx, ny = kb->ny, nz = kb->nz, npw = kb->npw;
    const int nyz = ny * nz;
    if (kb->px.is_smooth) {
        pw_fft1d_batch(&kb->px, (double *)grid_buf, (double *)work_buf, nyz, -1, 0);
    } else {
        for (int off = 0; off < nyz; off++) {
            for (int ix = 0; ix < nx; ix++) work_buf[ix] = grid_buf[(size_t)ix * nyz + off];
            gdft_fft1d_z(nx, (double *)work_buf, -1, 0);
            for (int ix = 0; ix < nx; ix++) grid_buf[(size_t)ix * nyz + off] = work_buf[ix];
        }
    }
    if (kb->py.is_smooth) {
        for (int p = 0; p < kb->n_xplanes; p++)
            pw_fft1d_batch(&kb->py, (double *)(grid_buf + (size_t)kb->x_planes[p] * nyz), (double *)work_buf, nz, -1, 0);
    } else {
        for (int p = 0; p < kb->n_xplanes; p++) {
            double complex *plane = grid_buf + (size_t)kb->x_planes[p] * nyz;
            for (int iz = 0; iz < nz; iz++) {
                for (int iy = 0; iy < ny; iy++) work_buf[iy] = plane[iy * nz + iz];
                gdft_fft1d_z(ny, (double *)work_buf, -1, 0);
                for (int iy = 0; iy < ny; iy++) plane[iy * nz + iz] = work_buf[iy];
            }
        }
    }
    if (kb->pz.is_smooth) {
        for (int s = 0; s < kb->n_zsticks; s++)
            pw_fft1d_batch(&kb->pz, (double *)(grid_buf + (size_t)kb->z_sticks[s] * nz), (double *)work_buf, 1, -1, 0);
    } else {
        for (int s = 0; s < kb->n_zsticks; s++)
            gdft_fft1d_z(nz, (double *)(grid_buf + (size_t)kb->z_sticks[s] * nz), -1, 0);
    }
    for (int ig = 0; ig < npw; ig++)
        hc_out[ig] = kb->ekin[ig] * c_in[ig] + grid_buf[kb->g_idx[ig]];
}

static void pw_fft3d_full(const pw_fft1d_plan_t *px, const pw_fft1d_plan_t *py, const pw_fft1d_plan_t *pz,
    double complex *restrict grid_buf, double complex *restrict work_buf, int sign, int normalize) {
    const int nx = px->n, ny = py->n, nz = pz->n, nyz = ny * nz;
    if (pz->is_smooth) {
        for (int s = 0; s < nx * ny; s++)
            pw_fft1d_batch(pz, (double *)(grid_buf + (size_t)s * nz), (double *)work_buf, 1, sign, normalize);
    } else {
        for (int s = 0; s < nx * ny; s++)
            gdft_fft1d_z(nz, (double *)(grid_buf + (size_t)s * nz), sign, normalize);
    }
    if (py->is_smooth) {
        for (int ix = 0; ix < nx; ix++)
            pw_fft1d_batch(py, (double *)(grid_buf + (size_t)ix * nyz), (double *)work_buf, nz, sign, normalize);
    } else {
        for (int ix = 0; ix < nx; ix++) {
            double complex *plane = grid_buf + (size_t)ix * nyz;
            for (int iz = 0; iz < nz; iz++) {
                for (int iy = 0; iy < ny; iy++) work_buf[iy] = plane[iy * nz + iz];
                gdft_fft1d_z(ny, (double *)work_buf, sign, normalize);
                for (int iy = 0; iy < ny; iy++) plane[iy * nz + iz] = work_buf[iy];
            }
        }
    }
    if (px->is_smooth) {
        pw_fft1d_batch(px, (double *)grid_buf, (double *)work_buf, nyz, sign, normalize);
    } else {
        for (int off = 0; off < nyz; off++) {
            for (int ix = 0; ix < nx; ix++) work_buf[ix] = grid_buf[(size_t)ix * nyz + off];
            gdft_fft1d_z(nx, (double *)work_buf, sign, normalize);
            for (int ix = 0; ix < nx; ix++) grid_buf[(size_t)ix * nyz + off] = work_buf[ix];
        }
    }
}


/* Complex inner product <a|b> = sum_k conj(a[k]) * b[k] with SIMD vectorization. */

/* Complex BLAS-3 GEMM on split real/imag matrices: C = beta*C + op(A)*op(B).
 * conj_a != 0 conjugates A; conj_b != 0 conjugates B. */
static void pw_zgemm_split(const gdft_blas *bl, int ta, int tb, int conj_a, int conj_b,
    int64_t m, int64_t n, int64_t k,
    const double *ar, const double *ai, int64_t lda,
    const double *br, const double *bi, int64_t ldb,
    double beta_c, double *cr, double *ci, int64_t ldc) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const double sa = conj_a ? -1.0 : 1.0;
    const double sb = conj_b ? -1.0 : 1.0;
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, 1.0, ar, lda, br, ldb, beta_c, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, -sa * sb, ai, lda, bi, ldb, 1.0, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, sb, ar, lda, bi, ldb, beta_c, ci, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, sa, ai, lda, br, ldb, 1.0, ci, ldc);
}

/* BLAS-3 nonlocal Kleinman-Bylander operator on split real/imag band blocks. */
static void pw_apply_vnl_split(const gdft_blas *bl, const pw_kbasis_t *kb, const pw_nl_spec_t *nl, int nvec,
    const double *cr, const double *ci, double *hcr, double *hci, double *proj_buf) {
    if (!nl || kb->nchan <= 0 || nvec <= 0) return;
    const int npw = kb->npw, nchan = kb->nchan;
    const size_t cn = (size_t)nchan * (size_t)nvec;
    double *pr = proj_buf, *pi = proj_buf + cn;
    double *dpr = proj_buf + 2 * cn, *dpi = proj_buf + 3 * cn;
    /* P (nchan, nvec) = conj(beta) (nchan, npw) * C^T (npw, nvec) */
    pw_zgemm_split(bl, NO_TRANS, TRANS, 1, 0, nchan, nvec, npw,
        kb->beta_re, kb->beta_im, npw, cr, ci, npw, 0.0, pr, pi, nvec);
    memset(dpr, 0, cn * sizeof(double));
    memset(dpi, 0, cn * sizeof(double));
    for (int i = 0; i < nl->natm; i++) {
        int np = 0;
        const int *pl = NULL;
        const double *dij = NULL;
        if (!pw_nl_atom_info(nl, i, &np, &pl, &dij, NULL)) continue;
        const int off = nl->atom_off[i];
        int c1 = off;
        for (int p1 = 0; p1 < np; p1++) {
            const int l1 = pl[p1], nm1 = 2 * l1 + 1;
            int c2 = off;
            for (int p2 = 0; p2 < np; p2++) {
                const int l2 = pl[p2], nm2 = 2 * l2 + 1;
                const double d12 = dij[(size_t)p1 * (size_t)np + p2];
                if (l1 == l2 && fabs(d12) > 1.0e-15) {
                    for (int m = 0; m < nm1; m++) {
                        double *dpr_row = dpr + (size_t)(c1 + m) * nvec;
                        double *dpi_row = dpi + (size_t)(c1 + m) * nvec;
                        const double *pr_row = pr + (size_t)(c2 + m) * nvec;
                        const double *pi_row = pi + (size_t)(c2 + m) * nvec;
                        for (int v = 0; v < nvec; v++) {
                            dpr_row[v] += d12 * pr_row[v];
                            dpi_row[v] += d12 * pi_row[v];
                        }
                    }
                }
                c2 += nm2;
            }
            c1 += nm1;
        }
    }
    /* HC (nvec, npw) += DP^T (nvec, nchan) * beta (nchan, npw) */
    pw_zgemm_split(bl, TRANS, NO_TRANS, 0, 0, nvec, npw, nchan,
        dpr, dpi, nvec, kb->beta_re, kb->beta_im, npw, 1.0, hcr, hci, npw);
}

static void pw_apply_hk_split(const gdft_blas *bl, const pw_kbasis_t *kb, const pw_nl_spec_t *nl,
    const double *v_eff_r, int nvec, int inner_nth,
    const double *cr, const double *ci, double *hcr, double *hci,
    double complex *grid_all, double complex *line_all, double *proj_buf) {
    const int ng = kb->ngrid, npw = kb->npw;
    const int nth = inner_nth > 1 ? inner_nth : 1;
    (void)nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int v = 0; v < nvec; v++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double complex *gbuf = grid_all + (size_t)tid * (size_t)ng;
        double complex *lbuf = line_all + (size_t)tid * (size_t)(ng + 2 * npw);
        const double *cvr = cr + (size_t)v * npw;
        const double *cvi = ci + (size_t)v * npw;
        double *hvr = hcr + (size_t)v * npw;
        double *hvi = hci + (size_t)v * npw;
        double complex *cz = lbuf + (size_t)ng;
        double complex *hz = cz + (size_t)npw;
        for (int ig = 0; ig < npw; ig++) cz[ig] = cvr[ig] + I * cvi[ig];
        pw_fft3d_g2r(kb, cz, gbuf, lbuf);
        for (int r = 0; r < ng; r++) gbuf[r] *= v_eff_r[r];
        pw_fft3d_r2g(kb, gbuf, cz, hz, lbuf);
        for (int ig = 0; ig < npw; ig++) { hvr[ig] = creal(hz[ig]); hvi[ig] = cimag(hz[ig]); }
    }
    if (kb->nchan > 0) pw_apply_vnl_split(bl, kb, nl, nvec, cr, ci, hcr, hci, proj_buf);
}

/* Normalize each row of W (ncand, npw) to unit norm; compact non-zero rows in place. */
static int pw_normalize_rows(int npw, int ncand, double *wr, double *wi, double tol) {
    int nout = 0;
    for (int a = 0; a < ncand; a++) {
        const double *ar = wr + (size_t)a * npw, *ai = wi + (size_t)a * npw;
        double n2 = 0.0;
        for (int ig = 0; ig < npw; ig++) n2 += ar[ig] * ar[ig] + ai[ig] * ai[ig];
        if (n2 <= tol * tol) continue;
        const double inv = 1.0 / sqrt(n2);
        double *dr = wr + (size_t)nout * npw, *di = wi + (size_t)nout * npw;
        for (int ig = 0; ig < npw; ig++) { dr[ig] = ar[ig] * inv; di[ig] = ai[ig] * inv; }
        nout++;
    }
    return nout;
}

/* BLAS-3 Block Classical Gram-Schmidt (2-pass) + Hermitian Cholesky-QR orthonormalization.
 * Returns number of orthonormal vectors appended (<= ncand). */
static int pw_ortho_block(const gdft_blas *bl, int npw, int ncur, int ncand,
    double *vr, double *vi, double *wr, double *wi) {
    ncand = pw_normalize_rows(npw, ncand, wr, wi, 1.0e-14);
    if (ncand <= 0) return 0;
    const gdft_mark mk = gdft_arena_mark();
    if (ncur > 0) {
        double *sr = gdft_take((size_t)ncur * (size_t)ncand * sizeof(double));
        double *si = gdft_take((size_t)ncur * (size_t)ncand * sizeof(double));
        if (!sr || !si) { gdft_arena_free(mk); return 0; }
        for (int pass = 0; pass < 2; pass++) {
            pw_zgemm_split(bl, NO_TRANS, TRANS, 1, 0, ncur, ncand, npw,
                vr, vi, npw, wr, wi, npw, 0.0, sr, si, ncand);
            for (size_t k = 0; k < (size_t)ncur * (size_t)ncand; k++) { sr[k] = -sr[k]; si[k] = -si[k]; }
            pw_zgemm_split(bl, TRANS, NO_TRANS, 0, 0, ncand, npw, ncur,
                sr, si, ncand, vr, vi, npw, 1.0, wr, wi, npw);
        }
        ncand = pw_normalize_rows(npw, ncand, wr, wi, 1.0e-7);
        if (ncand <= 0) { gdft_arena_free(mk); return 0; }
    }
    /* Gram matrix G (ncand, ncand) = conj(W) * W^T; try Hermitian Cholesky G = L * L^H */
    double *gr = gdft_take((size_t)ncand * (size_t)ncand * sizeof(double));
    double *gi = gdft_take((size_t)ncand * (size_t)ncand * sizeof(double));
    double *lr = gdft_take_zeros((size_t)ncand * (size_t)ncand * sizeof(double));
    double *li = gdft_take_zeros((size_t)ncand * (size_t)ncand * sizeof(double));
    double *ir = gdft_take_zeros((size_t)ncand * (size_t)ncand * sizeof(double));
    double *ii = gdft_take_zeros((size_t)ncand * (size_t)ncand * sizeof(double));
    if (!gr || !gi || !lr || !li || !ir || !ii) { gdft_arena_free(mk); return 0; }
    pw_zgemm_split(bl, NO_TRANS, TRANS, 1, 0, ncand, ncand, npw, wr, wi, npw, wr, wi, npw, 0.0, gr, gi, ncand);
    int chol_ok = 1;
    for (int j = 0; j < ncand; j++) {
        double diag = gr[(size_t)j * ncand + j];
        for (int k = 0; k < j; k++) {
            const double ljk_r = lr[(size_t)j * ncand + k], ljk_i = li[(size_t)j * ncand + k];
            diag -= ljk_r * ljk_r + ljk_i * ljk_i;
        }
        if (diag <= 1.0e-10) { chol_ok = 0; break; }
        const double ljj = sqrt(diag), inv_ljj = 1.0 / ljj;
        lr[(size_t)j * ncand + j] = ljj;
        for (int i = j + 1; i < ncand; i++) {
            double sr = gr[(size_t)i * ncand + j], si = gi[(size_t)i * ncand + j];
            for (int k = 0; k < j; k++) {
                const double lik_r = lr[(size_t)i * ncand + k], lik_i = li[(size_t)i * ncand + k];
                const double ljk_r = lr[(size_t)j * ncand + k], ljk_i = li[(size_t)j * ncand + k];
                sr -= lik_r * ljk_r + lik_i * ljk_i;
                si -= lik_i * ljk_r - lik_r * ljk_i;
            }
            lr[(size_t)i * ncand + j] = sr * inv_ljj;
            li[(size_t)i * ncand + j] = si * inv_ljj;
        }
    }
    int nkeep = 0;
    if (chol_ok) {
        /* Compute X = (L^{-1})^T so that W_orth = X * W satisfies W_orth^* W_orth^T = I */
        for (int i = 0; i < ncand; i++) {
            ir[(size_t)i * ncand + i] = 1.0 / lr[(size_t)i * ncand + i];
            for (int j = 0; j < i; j++) {
                double sr = 0.0, si = 0.0;
                for (int k = j; k < i; k++) {
                    const double lik_r = lr[(size_t)i * ncand + k], lik_i = li[(size_t)i * ncand + k];
                    const double xkj_r = ir[(size_t)k * ncand + j], xkj_i = ii[(size_t)k * ncand + j];
                    sr += lik_r * xkj_r - lik_i * xkj_i;
                    si += lik_r * xkj_i + lik_i * xkj_r;
                }
                const double inv = -1.0 / lr[(size_t)i * ncand + i];
                ir[(size_t)i * ncand + j] = sr * inv;
                ii[(size_t)i * ncand + j] = si * inv;
            }
        }
        /* W_orth = conj(L^{-1}) * W: (conj(L^{-1}) * W)^* (conj(L^{-1}) * W)^T = L^{-1} G (L^{-1})^H = I */
        pw_zgemm_split(bl, NO_TRANS, NO_TRANS, 1, 0, ncand, npw, ncand,
            ir, ii, ncand, wr, wi, npw, 0.0, vr + (size_t)ncur * npw, vi + (size_t)ncur * npw, npw);
        nkeep = ncand;
    } else {
        /* Rank-deficient block: eigendecomposition of G */
        double *ur = lr, *ui = li;
        double *eval = gdft_take((size_t)ncand * sizeof(double));
        if (!eval) { gdft_arena_free(mk); return 0; }
        for (int i = 0; i < ncand; i++) gi[(size_t)i * ncand + i] = 0.0;
        if (gdft_zheev(bl, ncand, gr, gi, eval, ur, ui) != 0) { gdft_arena_free(mk); return 0; }
        for (int j = 0; j < ncand; j++) {
            if (eval[j] <= 1.0e-10) continue;
            const double inv_s = 1.0 / sqrt(eval[j]);
            for (int i = 0; i < ncand; i++) {
                ir[(size_t)nkeep * ncand + i] = ur[(size_t)i * ncand + j] * inv_s;
                ii[(size_t)nkeep * ncand + i] = ui[(size_t)i * ncand + j] * inv_s;
            }
            nkeep++;
        }
        if (nkeep > 0)
            pw_zgemm_split(bl, NO_TRANS, NO_TRANS, 0, 0, nkeep, npw, ncand,
                ir, ii, ncand, wr, wi, npw, 0.0, vr + (size_t)ncur * npw, vi + (size_t)ncur * npw, npw);
    }
    gdft_arena_free(mk);
    return nkeep;
}

static int pw_davidson_k(const gdft_blas *bl, const pw_kbasis_t *kb, const pw_nl_spec_t *nl, int nb,
    int inner_nth, const double *v_eff_r, double complex *psi, double *eigvals, double tol_res) {
    const int npw = kb->npw;
    if (nb > npw) nb = npw;
    const int max_sub = (4 * nb < npw) ? (4 * nb) : npw;
    const int nth = inner_nth > 1 ? inner_nth : 1;
    const gdft_mark mk = gdft_arena_mark();
    double *vr = gdft_take_zeros((size_t)max_sub * npw * sizeof(double));
    double *vi = gdft_take_zeros((size_t)max_sub * npw * sizeof(double));
    double *hvr = gdft_take_zeros((size_t)max_sub * npw * sizeof(double));
    double *hvi = gdft_take_zeros((size_t)max_sub * npw * sizeof(double));
    double *hcr = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double));
    double *hci = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double));
    double *hsr = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double));
    double *hsi = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double));
    double *zr = gdft_take((size_t)max_sub * max_sub * sizeof(double));
    double *zi = gdft_take((size_t)max_sub * max_sub * sizeof(double));
    double *ztr = gdft_take((size_t)nb * max_sub * sizeof(double));
    double *zti = gdft_take((size_t)nb * max_sub * sizeof(double));
    double *esub = gdft_take((size_t)max_sub * sizeof(double));
    double *pr = gdft_take((size_t)nb * npw * sizeof(double));
    double *pi = gdft_take((size_t)nb * npw * sizeof(double));
    double *hpr = gdft_take((size_t)nb * npw * sizeof(double));
    double *hpi = gdft_take((size_t)nb * npw * sizeof(double));
    double *wr = gdft_take((size_t)nb * npw * sizeof(double));
    double *wi = gdft_take((size_t)nb * npw * sizeof(double));
    double complex *grid_all = gdft_take((size_t)nth * (size_t)kb->ngrid * sizeof(double complex));
    double complex *line_all = gdft_take((size_t)nth * (size_t)(kb->ngrid + 2 * npw) * sizeof(double complex));
    double *proj_buf = (kb->nchan > 0)
        ? gdft_take((size_t)(4 * kb->nchan) * (size_t)max_sub * sizeof(double)) : NULL;
    if (!vr || !vi || !hvr || !hvi || !hcr || !hci || !hsr || !hsi || !zr || !zi || !ztr || !zti
        || !esub || !pr || !pi || !hpr || !hpi || !wr || !wi || !grid_all || !line_all
        || (kb->nchan > 0 && !proj_buf)) {
        gdft_arena_free(mk);
        return -1;
    }

    for (int ib = 0; ib < nb; ib++) {
        const double complex *p = psi + (size_t)ib * npw;
        double *wri = wr + (size_t)ib * npw, *wii = wi + (size_t)ib * npw;
        for (int ig = 0; ig < npw; ig++) { wri[ig] = creal(p[ig]); wii[ig] = cimag(p[ig]); }
    }
    int nsub = pw_ortho_block(bl, npw, 0, nb, vr, vi, wr, wi);
    int ndone = 0, rc = 0;
    for (int it = 0; it < 64; it++) {
        if (nsub > ndone) {
            const int nnew = nsub - ndone;
            pw_apply_hk_split(bl, kb, nl, v_eff_r, nnew, nth,
                vr + (size_t)ndone * npw, vi + (size_t)ndone * npw,
                hvr + (size_t)ndone * npw, hvi + (size_t)ndone * npw,
                grid_all, line_all, proj_buf);
            /* H_block (nsub, nnew) = conj(V[0:nsub]) * HV[ndone:nsub]^T */
            pw_zgemm_split(bl, NO_TRANS, TRANS, 1, 0, nsub, nnew, npw,
                vr, vi, npw, hvr + (size_t)ndone * npw, hvi + (size_t)ndone * npw, npw,
                0.0, hsr, hsi, nnew);
            for (int r = 0; r < nsub; r++) {
                for (int c = 0; c < nnew; c++) {
                    const int col = ndone + c;
                    if (r > col) continue;
                    const double re = hsr[(size_t)r * nnew + c];
                    const double im = (r == col) ? 0.0 : hsi[(size_t)r * nnew + c];
                    hcr[(size_t)r * max_sub + col] = re;
                    hci[(size_t)r * max_sub + col] = im;
                    hcr[(size_t)col * max_sub + r] = re;
                    hci[(size_t)col * max_sub + r] = -im;
                }
            }
            ndone = nsub;
        }
        for (int r = 0; r < nsub; r++) {
            memcpy(hsr + (size_t)r * nsub, hcr + (size_t)r * max_sub, (size_t)nsub * sizeof(double));
            memcpy(hsi + (size_t)r * nsub, hci + (size_t)r * max_sub, (size_t)nsub * sizeof(double));
        }
        double max_im = 0.0;
        for (size_t k = 0; k < (size_t)nsub * (size_t)nsub; k++) {
            const double a = fabs(hsi[k]);
            if (a > max_im) max_im = a;
        }
        if (max_im <= 1.0e-13) {
            if (gdft_eigh_cols(bl, nsub, hsr, esub, zr) != 0) { rc = -1; break; }
            memset(zi, 0, (size_t)nsub * (size_t)nsub * sizeof(double));
        } else {
            if (gdft_zheev(bl, nsub, hsr, hsi, esub, zr, zi) != 0) { rc = -1; break; }
        }
        /* Z_T (nb, nsub): row ib = col ib of Z (eigenvector ib) */
        for (int ib = 0; ib < nb; ib++) {
            eigvals[ib] = esub[ib];
            for (int j = 0; j < nsub; j++) {
                ztr[(size_t)ib * nsub + j] = zr[(size_t)j * nsub + ib];
                zti[(size_t)ib * nsub + j] = zi[(size_t)j * nsub + ib];
            }
        }
        /* psi = Z_T * V, hpsi = Z_T * HV via BLAS-3 */
        pw_zgemm_split(bl, NO_TRANS, NO_TRANS, 0, 0, nb, npw, nsub, ztr, zti, nsub, vr, vi, npw, 0.0, pr, pi, npw);
        pw_zgemm_split(bl, NO_TRANS, NO_TRANS, 0, 0, nb, npw, nsub, ztr, zti, nsub, hvr, hvi, npw, 0.0, hpr, hpi, npw);

        double max_rnrm = 0.0;
        int ncand = 0;
        for (int ib = 0; ib < nb; ib++) {
            const double *p_r = pr + (size_t)ib * npw, *p_i = pi + (size_t)ib * npw;
            const double *hp_r = hpr + (size_t)ib * npw, *hp_i = hpi + (size_t)ib * npw;
            const double ev = esub[ib];
            double rn2 = 0.0, ek_band = 0.0;
            for (int ig = 0; ig < npw; ig++) {
                const double rr = hp_r[ig] - ev * p_r[ig], ri = hp_i[ig] - ev * p_i[ig];
                rn2 += rr * rr + ri * ri;
                ek_band += kb->ekin[ig] * (p_r[ig] * p_r[ig] + p_i[ig] * p_i[ig]);
            }
            const double rn = sqrt(rn2);
            if (rn > max_rnrm) max_rnrm = rn;
            if (rn > tol_res && nsub + ncand < max_sub) {
                double *wnr = wr + (size_t)ncand * npw, *wni = wi + (size_t)ncand * npw;
                const double inv_ek = 1.0 / (ek_band > 1.0 ? ek_band : 1.0);
                for (int ig = 0; ig < npw; ig++) {
                    const double x = kb->ekin[ig] * inv_ek;
                    const double x2 = x * x;
                    const double poly = 27.0 + x * (18.0 + x * (12.0 + 8.0 * x));
                    const double k_tpa = poly / (poly + 16.0 * x2 * x2);
                    wnr[ig] = k_tpa * (hp_r[ig] - ev * p_r[ig]);
                    wni[ig] = k_tpa * (hp_i[ig] - ev * p_i[ig]);
                }
                ncand++;
            }
        }
        if (max_rnrm <= tol_res) break;
        const int nadd = (ncand > 0) ? pw_ortho_block(bl, npw, nsub, ncand, vr, vi, wr, wi) : 0;
        if (nadd > 0) {
            nsub += nadd;
        } else if (nsub > nb) {
            memcpy(vr, pr, (size_t)nb * npw * sizeof(double));
            memcpy(vi, pi, (size_t)nb * npw * sizeof(double));
            memcpy(hvr, hpr, (size_t)nb * npw * sizeof(double));
            memcpy(hvi, hpi, (size_t)nb * npw * sizeof(double));
            for (int ib = 0; ib < nb; ib++)
                for (int jb = 0; jb < nb; jb++) {
                    hcr[(size_t)ib * max_sub + jb] = (ib == jb) ? esub[ib] : 0.0;
                    hci[(size_t)ib * max_sub + jb] = 0.0;
                }
            nsub = nb;
            ndone = nb;
        } else {
            break;
        }
    }
    for (int ib = 0; ib < nb; ib++) {
        double complex *p = psi + (size_t)ib * npw;
        const double *p_r = pr + (size_t)ib * npw, *p_i = pi + (size_t)ib * npw;
        for (int ig = 0; ig < npw; ig++) p[ig] = p_r[ig] + I * p_i[ig];
    }
    gdft_arena_free(mk);
    return rc;
}

static int pw_solve_linear(int n, double *A, double *b) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        double mx = fabs(A[i * n + i]);
        for (int r = i + 1; r < n; r++) {
            const double v = fabs(A[r * n + i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1.0e-18) return -1;
        if (piv != i) {
            for (int c = i; c < n; c++) {
                const double t = A[i * n + c]; A[i * n + c] = A[piv * n + c]; A[piv * n + c] = t;
            }
            const double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
        }
        const double inv = 1.0 / A[i * n + i];
        for (int r = i + 1; r < n; r++) {
            const double fac = A[r * n + i] * inv;
            for (int c = i; c < n; c++) A[r * n + c] -= fac * A[i * n + c];
            b[r] -= fac * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int c = i + 1; c < n; c++) s -= A[i * n + c] * b[c];
        b[i] = s / A[i * n + i];
    }
    return 0;
}

static void pw_kerker_pulay_mix(int ng, int hist_len, double beta, double q0, const double *g2_grid,
    double complex *rho_g_hist, double complex *res_g_hist, double complex *rho_g_out) {
    const int m = hist_len;
    const double q02 = q0 * q0;
    if (m <= 1) {
        const double complex *rg = rho_g_hist;
        const double complex *dg = res_g_hist;
        for (int i = 0; i < ng; i++) {
            const double g2 = g2_grid[i];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[i] = rg[i] + w * dg[i];
        }
        return;
    }
    const gdft_mark mk = gdft_arena_mark();
    const int dim = m + 1;
    double *B = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)dim * sizeof(double));
    for (int i = 0; i < m; i++) {
        for (int j = i; j < m; j++) {
            double dot = 0.0;
            const double complex *ri = res_g_hist + (size_t)i * ng;
            const double complex *rj = res_g_hist + (size_t)j * ng;
            for (int g = 0; g < ng; g++) dot += creal(conj(ri[g]) * rj[g]);
            B[i * dim + j] = B[j * dim + i] = dot;
        }
        B[i * dim + m] = 1.0;
        B[m * dim + i] = 1.0;
    }
    rhs[m] = 1.0;
    int ok = (B && rhs) ? (pw_solve_linear(dim, B, rhs) == 0) : 0;
    if (!ok) {
        const double complex *rg = rho_g_hist + (size_t)(m - 1) * ng;
        const double complex *dg = res_g_hist + (size_t)(m - 1) * ng;
        for (int i = 0; i < ng; i++) {
            const double g2 = g2_grid[i];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[i] = rg[i] + w * dg[i];
        }
        gdft_arena_free(mk);
        return;
    }
    memset(rho_g_out, 0, (size_t)ng * sizeof(double complex));
    for (int i = 0; i < m; i++) {
        const double ci = rhs[i];
        const double complex *rg = rho_g_hist + (size_t)i * ng;
        const double complex *dg = res_g_hist + (size_t)i * ng;
        for (int g = 0; g < ng; g++) {
            const double g2 = g2_grid[g];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[g] += ci * (rg[g] + w * dg[g]);
        }
    }
    gdft_arena_free(mk);
}

/* Effective Potential (Local + Hartree + LDA/PBE XC) and Stress Evaluation */

static void pw_eval_pot_xc(const pw_fft1d_plan_t *px, const pw_fft1d_plan_t *py, const pw_fft1d_plan_t *pz,
    double vol, int xc_kind,
    const double *gvec_grid, const double *g2_grid, const int *nyq_mask,
    const double *v_ion_r, const double *rho_r, const double complex *rho_g,
    const double *rho_core_r, const double complex *rho_core_g,
    double *v_eff_r, double *v_xc_r_out, double *e_h_out, double *e_xc_out, double *e_loc_out,
    double stress_h[9], double stress_xc[9], double complex *cbuf, double complex *wbuf) {
    const int nx = px->n, ny = py->n, nz = pz->n;
    GDFT_SPAN_STAGE(sp_xc, "pw", "xc");
    const int ng = nx * ny * nz;
    const double dvol = vol / (double)ng;
    /* Hartree in G-space */
    double e_h = 0.0;
    if (stress_h) memset(stress_h, 0, 9 * sizeof(double));
    cbuf[0] = 0.0;
    for (int g = 1; g < ng; g++) {
        const double g2 = g2_grid[g];
        if (g2 > 1.0e-14) {
            const double pref = 4.0 * _PW_PI / g2;
            const double n2 = creal(rho_g[g]) * creal(rho_g[g]) + cimag(rho_g[g]) * cimag(rho_g[g]);
            e_h += 0.5 * vol * pref * n2;
            cbuf[g] = pref * rho_g[g];
            if (stress_h) {
                const double *gv = gvec_grid + 3 * g;
                const double fac = 0.5 * pref * n2;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_h[3 * al + be] += fac * (2.0 * gv[al] * gv[be] / g2 - (al == be ? 1.0 : 0.0));
            }
        } else {
            cbuf[g] = 0.0;
        }
    }
    pw_fft3d_full(px, py, pz, cbuf, wbuf, +1, 1);
    double e_loc = 0.0;
    for (int r = 0; r < ng; r++) {
        v_eff_r[r] = v_ion_r[r] + (double)ng * creal(cbuf[r]);
        e_loc += dvol * v_ion_r[r] * rho_r[r];
    }
    *e_h_out = e_h;
    *e_loc_out = e_loc;

    /* Exchange-correlation (with optional NLCC partial core density) */
    if (v_xc_r_out) memcpy(v_xc_r_out, v_eff_r, (size_t)ng * sizeof(double));
    double e_xc = 0.0;
    if (stress_xc) memset(stress_xc, 0, 9 * sizeof(double));
    if (xc_kind == GDFT_PW_XC_LDA) {
        double s_iso = 0.0;
        for (int r = 0; r < ng; r++) {
            const double rt = rho_r[r] + (rho_core_r ? rho_core_r[r] : 0.0);
            double eps_pt = 0.0, v_pt = 0.0;
            pw_lda_pw92_pt(rt, &eps_pt, &v_pt);
            e_xc += dvol * rt * eps_pt;
            v_eff_r[r] += v_pt;
            s_iso += (eps_pt - v_pt) * rt;
        }
        if (stress_xc) {
            const double sv = s_iso / (double)ng;
            stress_xc[0] = stress_xc[4] = stress_xc[8] = sv;
        }
    } else if (xc_kind == GDFT_PW_XC_PBE) {
        const gdft_mark mk = gdft_arena_mark();
        double *gr_r = gdft_take((size_t)(3 * ng) * sizeof(double));
        double *vsig_r = gdft_take((size_t)ng * sizeof(double));
        if (!gr_r || !vsig_r) { gdft_arena_free(mk); return; }
        for (int d = 0; d < 3; d++) {
            for (int g = 0; g < ng; g++) {
                const double complex rtg = rho_g[g] + (rho_core_g ? rho_core_g[g] : 0.0);
                cbuf[g] = nyq_mask[g] ? 0.0 : (I * gvec_grid[3 * g + d] * rtg);
            }
            pw_fft3d_full(px, py, pz, cbuf, wbuf, +1, 1);
            for (int r = 0; r < ng; r++) gr_r[3 * r + d] = (double)ng * creal(cbuf[r]);
        }
        double s_iso = 0.0;
        for (int r = 0; r < ng; r++) {
            const double rt = rho_r[r] + (rho_core_r ? rho_core_r[r] : 0.0);
            const double gx = gr_r[3 * r + 0], gy = gr_r[3 * r + 1], gz = gr_r[3 * r + 2];
            const double sig = gx * gx + gy * gy + gz * gz;
            double eps_pt = 0.0, vr_pt = 0.0, vs_pt = 0.0;
            pw_pbe_pt(rt, sig, &eps_pt, &vr_pt, &vs_pt);
            e_xc += dvol * rt * eps_pt;
            v_eff_r[r] += vr_pt;
            vsig_r[r] = vs_pt;
            s_iso += (eps_pt - vr_pt) * rt - 2.0 * vs_pt * sig;
            if (stress_xc) {
                const double gv[3] = { gx, gy, gz };
                const double fac = -2.0 * vs_pt / (double)ng;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_xc[3 * al + be] += fac * gv[al] * gv[be];
            }
        }
        if (stress_xc) {
            const double sv = s_iso / (double)ng;
            stress_xc[0] += sv;
            stress_xc[4] += sv;
            stress_xc[8] += sv;
        }
        /* Add GGA potential divergence: -div(2 * vsig * grad rho) via FFT */
        double complex *div_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
        if (!div_g) { gdft_arena_free(mk); return; }
        for (int d = 0; d < 3; d++) {
            for (int r = 0; r < ng; r++) cbuf[r] = 2.0 * vsig_r[r] * gr_r[3 * r + d];
            pw_fft3d_full(px, py, pz, cbuf, wbuf, -1, 0);
            for (int g = 0; g < ng; g++)
                if (!nyq_mask[g]) div_g[g] += I * gvec_grid[3 * g + d] * cbuf[g];
        }
        pw_fft3d_full(px, py, pz, div_g, wbuf, +1, 1);
        for (int r = 0; r < ng; r++) v_eff_r[r] -= creal(div_g[r]);
        gdft_arena_free(mk);
    }
    if (v_xc_r_out) {
        for (int r = 0; r < ng; r++) v_xc_r_out[r] = v_eff_r[r] - v_xc_r_out[r];
    }
    *e_xc_out = e_xc;
}

/* Plane-Wave Basis & K-Point Mesh Setup */

static void pw_build_ggrid(int nx, int ny, int nz, const double b[9],
    double *gvec, double *g2, int *nyq_mask) {
    for (int ix = 0; ix < nx; ix++) {
        const int mx = (ix <= nx / 2) ? ix : ix - nx;
        const int nx_nyq = ((nx % 2 == 0) && ix == nx / 2);
        for (int iy = 0; iy < ny; iy++) {
            const int my = (iy <= ny / 2) ? iy : iy - ny;
            const int ny_nyq = ((ny % 2 == 0) && iy == ny / 2);
            for (int iz = 0; iz < nz; iz++) {
                const int mz = (iz <= nz / 2) ? iz : iz - nz;
                const int nz_nyq = ((nz % 2 == 0) && iz == nz / 2);
                const int idx = (ix * ny + iy) * nz + iz;
                const double gx = mx * b[0] + my * b[3] + mz * b[6];
                const double gy = mx * b[1] + my * b[4] + mz * b[7];
                const double gz = mx * b[2] + my * b[5] + mz * b[8];
                gvec[3 * idx + 0] = gx;
                gvec[3 * idx + 1] = gy;
                gvec[3 * idx + 2] = gz;
                g2[idx] = gx * gx + gy * gy + gz * gz;
                nyq_mask[idx] = (nx_nyq || ny_nyq || nz_nyq) ? 1 : 0;
            }
        }
    }
}

static int pw_build_kbasis(int nx, int ny, int nz, const double *gvec, const double kcart[3],
    double ecut, pw_kbasis_t *kb) {
    const int ng = nx * ny * nz;
    kb->nx = nx; kb->ny = ny; kb->nz = nz; kb->ngrid = ng;
    int cnt = 0;
    for (int g = 0; g < ng; g++) {
        const double kx = kcart[0] + gvec[3 * g + 0];
        const double ky = kcart[1] + gvec[3 * g + 1];
        const double kz = kcart[2] + gvec[3 * g + 2];
        if (0.5 * (kx * kx + ky * ky + kz * kz) <= ecut + 1.0e-12) cnt++;
    }
    if (cnt <= 0) return -1;
    kb->npw = cnt;
    kb->g_idx = gdft_take((size_t)cnt * sizeof(int));
    kb->ekin = gdft_take((size_t)cnt * sizeof(double));
    kb->kpg = gdft_take((size_t)(3 * cnt) * sizeof(double));
    if (!kb->g_idx || !kb->ekin || !kb->kpg) return -1;
    int p = 0;
    for (int g = 0; g < ng; g++) {
        const double kx = kcart[0] + gvec[3 * g + 0];
        const double ky = kcart[1] + gvec[3 * g + 1];
        const double kz = kcart[2] + gvec[3 * g + 2];
        const double ek = 0.5 * (kx * kx + ky * ky + kz * kz);
        if (ek <= ecut + 1.0e-12) {
            kb->g_idx[p] = g;
            kb->ekin[p] = ek;
            kb->kpg[3 * p + 0] = kx;
            kb->kpg[3 * p + 1] = ky;
            kb->kpg[3 * p + 2] = kz;
            p++;
        }
    }
    /* Sort plane waves by ascending kinetic energy so initial trial states are exact free-electron states */
    for (int i = 1; i < cnt; i++) {
        const double ke = kb->ekin[i];
        const int gi = kb->g_idx[i];
        const double k0 = kb->kpg[3 * i + 0], k1 = kb->kpg[3 * i + 1], k2 = kb->kpg[3 * i + 2];
        int j = i - 1;
        while (j >= 0 && kb->ekin[j] > ke) {
            kb->ekin[j + 1] = kb->ekin[j];
            kb->g_idx[j + 1] = kb->g_idx[j];
            kb->kpg[3 * (j + 1) + 0] = kb->kpg[3 * j + 0];
            kb->kpg[3 * (j + 1) + 1] = kb->kpg[3 * j + 1];
            kb->kpg[3 * (j + 1) + 2] = kb->kpg[3 * j + 2];
            j--;
        }
        kb->ekin[j + 1] = ke;
        kb->g_idx[j + 1] = gi;
        kb->kpg[3 * (j + 1) + 0] = k0;
        kb->kpg[3 * (j + 1) + 1] = k1;
        kb->kpg[3 * (j + 1) + 2] = k2;
    }
    unsigned char *st_mask = gdft_take_zeros((size_t)(nx * ny));
    unsigned char *xp_mask = gdft_take_zeros((size_t)nx);
    if (!st_mask || !xp_mask) return -1;
    for (int i = 0; i < cnt; i++) {
        const int st = kb->g_idx[i] / nz;
        st_mask[st] = 1;
        xp_mask[st / ny] = 1;
    }
    int nst = 0, nxp = 0;
    for (int s = 0; s < nx * ny; s++) if (st_mask[s]) nst++;
    for (int x = 0; x < nx; x++) if (xp_mask[x]) nxp++;
    kb->n_zsticks = nst;
    kb->n_xplanes = nxp;
    kb->z_sticks = gdft_take((size_t)nst * sizeof(int));
    kb->x_planes = gdft_take((size_t)nxp * sizeof(int));
    if (!kb->z_sticks || !kb->x_planes) return -1;
    int ws = 0, wx = 0;
    for (int s = 0; s < nx * ny; s++) if (st_mask[s]) kb->z_sticks[ws++] = s;
    for (int x = 0; x < nx; x++) if (xp_mask[x]) kb->x_planes[wx++] = x;
    if (pw_fft1d_plan_init(nx, &kb->px) != 0 || pw_fft1d_plan_init(ny, &kb->py) != 0
        || pw_fft1d_plan_init(nz, &kb->pz) != 0) return -1;
    return 0;
}

/* Analytic Hellmann-Feynman Forces & Local Pseudopotential Stress */

static int pw_build_kbeta(pw_kbasis_t *kb, const pw_nl_spec_t *nl, double vol) {
    kb->nchan = nl ? nl->nchan : 0;
    kb->beta = NULL;
    kb->beta_re = NULL;
    kb->beta_im = NULL;
    if (kb->nchan <= 0) return 0;
    const int npw = kb->npw;
    kb->beta = gdft_take((size_t)kb->nchan * (size_t)npw * sizeof(double complex));
    kb->beta_re = gdft_take((size_t)kb->nchan * (size_t)npw * sizeof(double));
    kb->beta_im = gdft_take((size_t)kb->nchan * (size_t)npw * sizeof(double));
    if (!kb->beta || !kb->beta_re || !kb->beta_im) {
        kb->nchan = 0;
        return -1;
    }
    const double inv_sqrt_vol = 1.0 / sqrt(vol);
    for (int i = 0; i < nl->natm; i++) {
        int np = 0, is_tab = 0;
        const int *pl = NULL;
        if (!pw_nl_atom_info(nl, i, &np, &pl, NULL, &is_tab)) continue;
        const double pref = is_tab ? inv_sqrt_vol : (4.0 * _PW_PI * inv_sqrt_vol);
        const double rx = nl->xyz[3 * i + 0], ry = nl->xyz[3 * i + 1], rz = nl->xyz[3 * i + 2];
        int c = nl->atom_off[i];
        for (int p = 0; p < np; p++) {
            const int l = pl[p], nm = 2 * l + 1;
            const double complex il = pw_neg_i_pow(l) * pref;
            for (int ig = 0; ig < npw; ig++) {
                const double *qv = kb->kpg + 3 * ig;
                const double q = sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2]);
                double h_val = 0.0;
                if (is_tab) pw_tab_beta_radial(nl->tab_pp[i], p, q, &h_val, NULL);
                else pw_upf_beta_radial(nl->upf[i], p, q, &h_val, NULL);
                const double qr = qv[0] * rx + qv[1] * ry + qv[2] * rz;
                const double complex sf = (cos(qr) - I * sin(qr)) * il * h_val;
                for (int m = 0; m < nm; m++) {
                    double rlm = 0.0;
                    pw_solid_harm_grad(l, m, qv, &rlm, NULL);
                    const double complex bval = sf * rlm;
                    const size_t bidx = (size_t)(c + m) * (size_t)npw + ig;
                    kb->beta[bidx] = bval;
                    kb->beta_re[bidx] = creal(bval);
                    kb->beta_im[bidx] = cimag(bval);
                }
            }
            c += nm;
        }
    }
    return 0;
}

static double pw_eval_nl_energy(int nk, int nb, const pw_kbasis_t *kbas, const pw_nl_spec_t *nl,
    const double *kwgt, const double *occ, double complex *const *psi_k) {
    if (!nl || nl->nchan <= 0) return 0.0;
    const int nchan = nl->nchan;
    const gdft_mark mk = gdft_arena_mark();
    double complex *P = gdft_take((size_t)nchan * sizeof(double complex));
    double e_nl = 0.0;
    for (int ik = 0; ik < nk; ik++) {
        const pw_kbasis_t *kb = &kbas[ik];
        const int npw = kb->npw;
        const double wk = kwgt[ik];
        for (int ib = 0; ib < nb; ib++) {
            const double focc = occ[(size_t)ik * (size_t)nb + ib];
            if (fabs(focc) < 1.0e-15) continue;
            const double complex *c = psi_k[ik] + (size_t)ib * (size_t)npw;
            for (int ch = 0; ch < nchan; ch++) {
                const double complex *bc = kb->beta + (size_t)ch * (size_t)npw;
                double complex dot = 0.0;
                for (int ig = 0; ig < npw; ig++) dot += conj(bc[ig]) * c[ig];
                P[ch] = dot;
            }
            double e_kb = 0.0;
            for (int i = 0; i < nl->natm; i++) {
                int np = 0;
                const int *pl = NULL;
                const double *dij = NULL;
                if (!pw_nl_atom_info(nl, i, &np, &pl, &dij, NULL)) continue;
                const int off = nl->atom_off[i];
                int c1 = off;
                for (int p1 = 0; p1 < np; p1++) {
                    const int l1 = pl[p1], nm1 = 2 * l1 + 1;
                    int c2 = off;
                    for (int p2 = 0; p2 < np; p2++) {
                        const int l2 = pl[p2], nm2 = 2 * l2 + 1;
                        const double d12 = dij[(size_t)p1 * (size_t)np + p2];
                        if (l1 == l2 && fabs(d12) > 1.0e-15) {
                            for (int m = 0; m < nm1; m++) e_kb += d12 * creal(conj(P[c1 + m]) * P[c2 + m]);
                        }
                        c2 += nm2;
                    }
                    c1 += nm1;
                }
            }
            e_nl += wk * focc * e_kb;
        }
    }
    gdft_arena_free(mk);
    return e_nl;
}

static void pw_eval_nl_force_stress(int nk, int nb, double vol, const pw_kbasis_t *kbas, const pw_nl_spec_t *nl,
    const double *kwgt, const double *occ, double complex *const *psi_k, double e_nl,
    double *forces, double stress_nl[9]) {
    if (stress_nl) memset(stress_nl, 0, 9 * sizeof(double));
    if (!nl || nl->nchan <= 0 || (!forces && !stress_nl)) return;
    const int nchan = nl->nchan;
    const gdft_mark mk = gdft_arena_mark();
    double complex *P = gdft_take((size_t)nchan * sizeof(double complex));
    double complex *Q = forces ? gdft_take((size_t)(3 * nchan) * sizeof(double complex)) : NULL;
    double complex *S = stress_nl ? gdft_take((size_t)(9 * nchan) * sizeof(double complex)) : NULL;
    const double inv_sqrt_vol = 1.0 / sqrt(vol);
    if (!P || (forces && !Q) || (stress_nl && !S)) { gdft_arena_free(mk); return; }

    for (int ik = 0; ik < nk; ik++) {
        const pw_kbasis_t *kb = &kbas[ik];
        const int npw = kb->npw;
        const double wk = kwgt[ik];
        double complex *dbeta_dq = NULL;
        if (stress_nl) {
            dbeta_dq = gdft_take((size_t)(3 * nchan) * (size_t)npw * sizeof(double complex));
            if (!dbeta_dq) { gdft_arena_free(mk); return; }
            for (int i = 0; i < nl->natm; i++) {
                int np = 0, is_tab = 0;
                const int *pl = NULL;
                if (!pw_nl_atom_info(nl, i, &np, &pl, NULL, &is_tab)) continue;
                const double pref = is_tab ? inv_sqrt_vol : (4.0 * _PW_PI * inv_sqrt_vol);
                const double rx = nl->xyz[3 * i + 0], ry = nl->xyz[3 * i + 1], rz = nl->xyz[3 * i + 2];
                int c = nl->atom_off[i];
                for (int p = 0; p < np; p++) {
                    const int l = pl[p], nm = 2 * l + 1;
                    const double complex il = pw_neg_i_pow(l) * pref;
                    for (int ig = 0; ig < npw; ig++) {
                        const double *qv = kb->kpg + 3 * ig;
                        const double q = sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2]);
                        double h_val = 0.0, g_val = 0.0;
                        if (is_tab) pw_tab_beta_radial(nl->tab_pp[i], p, q, &h_val, &g_val);
                        else pw_upf_beta_radial(nl->upf[i], p, q, &h_val, &g_val);
                        const double qr = qv[0] * rx + qv[1] * ry + qv[2] * rz;
                        const double complex sf = (cos(qr) - I * sin(qr)) * il;
                        for (int m = 0; m < nm; m++) {
                            double rlm = 0.0, gr[3];
                            pw_solid_harm_grad(l, m, qv, &rlm, gr);
                            for (int al = 0; al < 3; al++) {
                                const double db = gr[al] * h_val + rlm * qv[al] * g_val;
                                dbeta_dq[(size_t)(3 * (c + m) + al) * (size_t)npw + ig] = sf * db;
                            }
                        }
                    }
                    c += nm;
                }
            }
        }
        for (int ib = 0; ib < nb; ib++) {
            const double focc = occ[(size_t)ik * (size_t)nb + ib];
            if (fabs(focc) < 1.0e-15) continue;
            const double wf = wk * focc;
            const double complex *psi = psi_k[ik] + (size_t)ib * (size_t)npw;
            for (int ch = 0; ch < nchan; ch++) {
                const double complex *bc = kb->beta + (size_t)ch * (size_t)npw;
                double complex p0 = 0.0, q0 = 0.0, q1 = 0.0, q2 = 0.0;
                for (int ig = 0; ig < npw; ig++) {
                    const double complex w = conj(bc[ig]) * psi[ig];
                    p0 += w;
                    if (forces) {
                        const double *qv = kb->kpg + 3 * ig;
                        q0 += I * qv[0] * w;
                        q1 += I * qv[1] * w;
                        q2 += I * qv[2] * w;
                    }
                }
                P[ch] = p0;
                if (forces) {
                    Q[3 * ch + 0] = q0;
                    Q[3 * ch + 1] = q1;
                    Q[3 * ch + 2] = q2;
                }
                if (stress_nl) {
                    for (int al = 0; al < 3; al++) {
                        const double complex *dbc = dbeta_dq + (size_t)(3 * ch + al) * (size_t)npw;
                        double complex s0 = 0.0, s1 = 0.0, s2 = 0.0;
                        for (int ig = 0; ig < npw; ig++) {
                            const double complex w = conj(dbc[ig]) * psi[ig];
                            const double *qv = kb->kpg + 3 * ig;
                            s0 += w * qv[0];
                            s1 += w * qv[1];
                            s2 += w * qv[2];
                        }
                        S[9 * ch + 3 * al + 0] = s0;
                        S[9 * ch + 3 * al + 1] = s1;
                        S[9 * ch + 3 * al + 2] = s2;
                    }
                }
            }
            for (int i = 0; i < nl->natm; i++) {
                int np = 0;
                const int *pl = NULL;
                const double *dij = NULL;
                if (!pw_nl_atom_info(nl, i, &np, &pl, &dij, NULL)) continue;
                const int off = nl->atom_off[i];
                int c1 = off;
                for (int p1 = 0; p1 < np; p1++) {
                    const int l1 = pl[p1], nm1 = 2 * l1 + 1;
                    int c2 = off;
                    for (int p2 = 0; p2 < np; p2++) {
                        const int l2 = pl[p2], nm2 = 2 * l2 + 1;
                        const double d12 = dij[(size_t)p1 * (size_t)np + p2];
                        if (l1 == l2 && fabs(d12) > 1.0e-15) {
                            for (int m = 0; m < nm1; m++) {
                                const double complex pc1 = conj(P[c1 + m]);
                                if (forces) {
                                    for (int al = 0; al < 3; al++)
                                        forces[3 * i + al] -= 2.0 * wf * d12 * creal(pc1 * Q[3 * (c2 + m) + al]);
                                }
                                if (stress_nl) {
                                    for (int idx = 0; idx < 9; idx++)
                                        stress_nl[idx] -= (2.0 * wf * d12 / vol) * creal(pc1 * S[9 * (c2 + m) + idx]);
                                }
                            }
                        }
                        c2 += nm2;
                    }
                    c1 += nm1;
                }
            }
        }
    }
    if (stress_nl) {
        stress_nl[0] -= e_nl / vol;
        stress_nl[4] -= e_nl / vol;
        stress_nl[8] -= e_nl / vol;
    }
    gdft_arena_free(mk);
}

static void pw_eval_loc_force_stress(int natm, int ng, double vol, const double *xyz,
    const pw_gth_t *gth, const gdft_upf_t *const *upf, const gdft_pw_tab_pp *const *tab_pp,
    const double *gvec, const double *g2,
    const double complex *rho_g, double *forces, double stress_loc[9]) {
    if (natm <= 0) return;
    if (forces) {
        GDFT_SPAN_STAGE(sp_f, "pw", "force");
        for (int i = 0; i < natm; i++) {
            double fx = 0.0, fy = 0.0, fz = 0.0;
            const double rx = xyz[3 * i + 0], ry = xyz[3 * i + 1], rz = xyz[3 * i + 2];
            for (int g = 1; g < ng; g++) {
                const double vl = pw_vloc_atom_g(&gth[i], upf ? upf[i] : NULL, tab_pp ? tab_pp[i] : NULL, vol, g2[g], NULL);
                const double gr = gvec[3 * g + 0] * rx + gvec[3 * g + 1] * ry + gvec[3 * g + 2] * rz;
                const double complex prod = conj(rho_g[g]) * (cos(gr) - I * sin(gr));
                const double im_p = cimag(prod);
                const double fac = -vol * vl * im_p;
                fx += fac * gvec[3 * g + 0];
                fy += fac * gvec[3 * g + 1];
                fz += fac * gvec[3 * g + 2];
            }
            forces[3 * i + 0] += fx;
            forces[3 * i + 1] += fy;
            forces[3 * i + 2] += fz;
        }
    }
    if (stress_loc) {
        GDFT_SPAN_STAGE(sp_s, "pw", "stress");
        memset(stress_loc, 0, 9 * sizeof(double));
        for (int g = 0; g < ng; g++) {
            const double gx = gvec[3 * g + 0], gy = gvec[3 * g + 1], gz = gvec[3 * g + 2];
            const double gv[3] = { gx, gy, gz };
            double re_v = 0.0, re_dv = 0.0;
            for (int i = 0; i < natm; i++) {
                double dv_vol = 0.0;
                const double vl = pw_vloc_atom_g(&gth[i], upf ? upf[i] : NULL, tab_pp ? tab_pp[i] : NULL, vol, g2[g], &dv_vol);
                const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                const double re_p = creal(conj(rho_g[g]) * (cos(gr) - I * sin(gr)));
                re_v += re_p * vl;
                re_dv += re_p * (dv_vol / vol);
            }
            for (int al = 0; al < 3; al++)
                for (int be = 0; be < 3; be++)
                    stress_loc[3 * al + be] -= re_v * (al == be ? 1.0 : 0.0) + 2.0 * gv[al] * gv[be] * re_dv;
        }
    }
}

/* Public Plane-Wave DFT Driver Helpers */

static void pw_setup_kpts(const gdft_pw_cfg *cfg, const double b[9], int nk, double *kcart, double *kwgt) {
    if (cfg->nk_explicit > 0 && cfg->kpts_frac) {
        double wsum = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            const double f0 = cfg->kpts_frac[3 * ik + 0];
            const double f1 = cfg->kpts_frac[3 * ik + 1];
            const double f2 = cfg->kpts_frac[3 * ik + 2];
            for (int d = 0; d < 3; d++) kcart[3 * ik + d] = f0 * b[d] + f1 * b[3 + d] + f2 * b[6 + d];
            kwgt[ik] = cfg->kpts_wgt ? cfg->kpts_wgt[ik] : (1.0 / (double)nk);
            wsum += kwgt[ik];
        }
        if (wsum > 1.0e-15) for (int ik = 0; ik < nk; ik++) kwgt[ik] /= wsum;
    } else {
        const int n0 = cfg->nk[0] > 0 ? cfg->nk[0] : 1;
        const int n1 = cfg->nk[1] > 0 ? cfg->nk[1] : 1;
        const int n2 = cfg->nk[2] > 0 ? cfg->nk[2] : 1;
        int ik = 0;
        for (int i0 = 0; i0 < n0; i0++)
            for (int i1 = 0; i1 < n1; i1++)
                for (int i2 = 0; i2 < n2; i2++, ik++) {
                    const double f0 = (double)i0 / (double)n0;
                    const double f1 = (double)i1 / (double)n1;
                    const double f2 = (double)i2 / (double)n2;
                    for (int d = 0; d < 3; d++) kcart[3 * ik + d] = f0 * b[d] + f1 * b[3 + d] + f2 * b[6 + d];
                    kwgt[ik] = 1.0 / (double)nk;
                }
    }
}

static void pw_build_vion(int natm, int nx, int ny, int nz, double vol, const double *xyz,
    const pw_gth_t *gth, const gdft_upf_t *const *upf, const gdft_pw_tab_pp *const *tab_pp,
    const double *gvec, const double *g2, double *v_ion_r, double complex *cbuf) {
    const int ng = nx * ny * nz;
    memset(v_ion_r, 0, (size_t)ng * sizeof(double));
    if (natm <= 0) return;
    for (int g = 0; g < ng; g++) {
        double complex vg = 0.0;
        for (int i = 0; i < natm; i++) {
            const double gr = gvec[3 * g + 0] * xyz[3 * i + 0]
                            + gvec[3 * g + 1] * xyz[3 * i + 1]
                            + gvec[3 * g + 2] * xyz[3 * i + 2];
            vg += (cos(gr) - I * sin(gr)) * pw_vloc_atom_g(&gth[i], upf ? upf[i] : NULL,
                tab_pp ? tab_pp[i] : NULL, vol, g2[g], NULL);
        }
        cbuf[g] = vg;
    }
    gdft_fft3d_z(nx, ny, nz, (double *)(cbuf), +1, 1, 1);
    for (int r = 0; r < ng; r++) v_ion_r[r] = (double)ng * creal(cbuf[r]);
}

static int pw_build_rho_core(int natm, int nx, int ny, int nz, double vol, const double *xyz,
    const gdft_pw_tab_pp *const *tab_pp, const double *gvec, const double *g2,
    double **rho_core_r_out, double complex **rho_core_g_out, double complex *cbuf) {
    *rho_core_r_out = NULL;
    *rho_core_g_out = NULL;
    if (!tab_pp || natm <= 0) return 0;
    int has_core = 0;
    for (int i = 0; i < natm; i++) {
        if (tab_pp[i] && tab_pp[i]->nq_core > 1 && tab_pp[i]->dq_core > 0.0 && tab_pp[i]->rho_core_q) {
            has_core = 1;
            break;
        }
    }
    if (!has_core) return 0;
    const int ng = nx * ny * nz;
    double *rc_r = gdft_take((size_t)ng * sizeof(double));
    double complex *rc_g = gdft_take((size_t)ng * sizeof(double complex));
    if (!rc_r || !rc_g) return -1;
    const double inv_vol = 1.0 / vol;
    for (int g = 0; g < ng; g++) {
        const double q = sqrt(g2[g]);
        double complex rg = 0.0;
        for (int i = 0; i < natm; i++) {
            const gdft_pw_tab_pp *t = tab_pp[i];
            if (!t || t->nq_core <= 1 || t->dq_core <= 0.0 || !t->rho_core_q) continue;
            double rval = 0.0;
            pw_tab_interp(t->rho_core_q, t->nq_core, t->dq_core, q, 1, &rval, NULL);
            const double gr = gvec[3 * g + 0] * xyz[3 * i + 0]
                            + gvec[3 * g + 1] * xyz[3 * i + 1]
                            + gvec[3 * g + 2] * xyz[3 * i + 2];
            rg += (cos(gr) - I * sin(gr)) * (rval * inv_vol);
        }
        rc_g[g] = rg;
        cbuf[g] = rg;
    }
    gdft_fft3d_z(nx, ny, nz, (double *)(cbuf), +1, 1, 1);
    for (int r = 0; r < ng; r++) rc_r[r] = (double)ng * creal(cbuf[r]);
    *rho_core_r_out = rc_r;
    *rho_core_g_out = rc_g;
    return 1;
}

static void pw_eval_nlcc_force_stress(int natm, int ng, double vol, const double *xyz,
    const gdft_pw_tab_pp *const *tab_pp, const double *gvec, const double *g2,
    const double complex *v_xc_g, double *forces, double stress_nlcc[9]) {
    if (stress_nlcc) memset(stress_nlcc, 0, 9 * sizeof(double));
    if (!tab_pp || !v_xc_g || natm <= 0) return;
    if (forces) {
        for (int i = 0; i < natm; i++) {
            const gdft_pw_tab_pp *t = tab_pp[i];
            if (!t || t->nq_core <= 1 || t->dq_core <= 0.0 || !t->rho_core_q) continue;
            double fx = 0.0, fy = 0.0, fz = 0.0;
            const double rx = xyz[3 * i + 0], ry = xyz[3 * i + 1], rz = xyz[3 * i + 2];
            for (int g = 1; g < ng; g++) {
                const double q = sqrt(g2[g]);
                double rval = 0.0;
                pw_tab_interp(t->rho_core_q, t->nq_core, t->dq_core, q, 1, &rval, NULL);
                const double gr = gvec[3 * g + 0] * rx + gvec[3 * g + 1] * ry + gvec[3 * g + 2] * rz;
                const double im_p = cimag(conj(v_xc_g[g]) * (cos(gr) - I * sin(gr)));
                const double fac = -rval * im_p;
                fx += fac * gvec[3 * g + 0];
                fy += fac * gvec[3 * g + 1];
                fz += fac * gvec[3 * g + 2];
            }
            forces[3 * i + 0] += fx;
            forces[3 * i + 1] += fy;
            forces[3 * i + 2] += fz;
        }
    }
    if (stress_nlcc) {
        const double inv_vol = 1.0 / vol;
        for (int g = 1; g < ng; g++) {
            if (g2[g] < 1.0e-14) continue;
            const double q = sqrt(g2[g]);
            const double gx = gvec[3 * g + 0], gy = gvec[3 * g + 1], gz = gvec[3 * g + 2];
            const double gv[3] = { gx, gy, gz };
            double re_dr = 0.0;
            for (int i = 0; i < natm; i++) {
                const gdft_pw_tab_pp *t = tab_pp[i];
                if (!t || t->nq_core <= 1 || t->dq_core <= 0.0 || !t->rho_core_q) continue;
                double dr_dq = 0.0;
                pw_tab_interp(t->rho_core_q, t->nq_core, t->dq_core, q, 1, NULL, &dr_dq);
                const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                const double re_p = creal(conj(v_xc_g[g]) * (cos(gr) - I * sin(gr)));
                re_dr += re_p * dr_dq;
            }
            const double fac = -re_dr * inv_vol / q;
            for (int al = 0; al < 3; al++)
                for (int be = 0; be < 3; be++)
                    stress_nlcc[3 * al + be] += fac * gv[al] * gv[be];
        }
    }
}

static double pw_accum_density(int nk, int nb, int nx, int ny, int nz, double vol,
    const pw_kbasis_t *kbas, const double *kwgt, const double *occ,
    double complex *const *psi_k, double *rho_new_r, int nth) {
    const int ng = nx * ny * nz;
    memset(rho_new_r, 0, (size_t)ng * sizeof(double));
    double e_kin = 0.0;
    const double ng_scale = (double)ng * (double)ng / vol;
    const int use_nth = (nth > 0) ? nth : 1;
    const gdft_mark mk = gdft_arena_mark();
    double *rho_thr = gdft_take_zeros((size_t)use_nth * (size_t)ng * sizeof(double));
    double complex *grid_thr = gdft_take((size_t)use_nth * (size_t)ng * sizeof(double complex));
    double complex *line_thr = gdft_take((size_t)use_nth * (size_t)ng * sizeof(double complex));
    if (!rho_thr || !grid_thr || !line_thr) {
        gdft_arena_free(mk);
        return 0.0;
    }
    (void)use_nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(use_nth) reduction(+ : e_kin)
#endif
    for (int task = 0; task < nk * nb; task++) {
        const int ik = task / nb, ib = task % nb;
        const double focc = occ[task];
        if (fabs(focc) < 1.0e-15) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const pw_kbasis_t *kb = &kbas[ik];
        const double wk = kwgt[ik];
        const double complex *c = psi_k[ik] + (size_t)ib * kb->npw;
        double tk = 0.0;
        for (int ig = 0; ig < kb->npw; ig++) {
            const double c2 = creal(c[ig]) * creal(c[ig]) + cimag(c[ig]) * cimag(c[ig]);
            tk += kb->ekin[ig] * c2;
        }
        e_kin += wk * focc * tk;
        double complex *gbuf = grid_thr + (size_t)tid * ng;
        double complex *lbuf = line_thr + (size_t)tid * ng;
        pw_fft3d_g2r(kb, c, gbuf, lbuf);
        const double wf = wk * focc * ng_scale;
        double *rloc = rho_thr + (size_t)tid * ng;
        for (int r = 0; r < ng; r++) {
            const double pr = creal(gbuf[r]), pi = cimag(gbuf[r]);
            rloc[r] += wf * (pr * pr + pi * pi);
        }
    }
    for (int t = 0; t < use_nth; t++) {
        const double *rloc = rho_thr + (size_t)t * ng;
        for (int r = 0; r < ng; r++) rho_new_r[r] += rloc[r];
    }
    gdft_arena_free(mk);
    return e_kin;
}

static void pw_eval_kin_stress(int nk, int nb, double vol, const pw_kbasis_t *kbas,
    const double *kwgt, const double *occ, double complex *const *psi_k, double stress_kin[9]) {
    memset(stress_kin, 0, 9 * sizeof(double));
    for (int ik = 0; ik < nk; ik++) {
        const pw_kbasis_t *kb = &kbas[ik];
        const double wk = kwgt[ik];
        for (int ib = 0; ib < nb; ib++) {
            const double focc = occ[ik * nb + ib];
            if (fabs(focc) < 1.0e-15) continue;
            const double complex *c = psi_k[ik] + (size_t)ib * kb->npw;
            const double pref = -(wk * focc) / vol;
            for (int ig = 0; ig < kb->npw; ig++) {
                const double c2 = creal(c[ig]) * creal(c[ig]) + cimag(c[ig]) * cimag(c[ig]);
                const double *kv = kb->kpg + 3 * ig;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_kin[3 * al + be] += pref * c2 * kv[al] * kv[be];
            }
        }
    }
}

static void pw_mix_step(const pw_fft1d_plan_t *px, const pw_fft1d_plan_t *py, const pw_fft1d_plan_t *pz,
    int diis_cap, double beta, double q0,
    const double *g2, const double complex *rho_new_g, int *hist_len,
    double complex *rho_hist, double complex *res_hist, double complex *rho_g,
    double *rho_r, double complex *cbuf, double complex *wbuf) {
    const int nx = px->n, ny = py->n, nz = pz->n;
    const int ng = nx * ny * nz;
    if (*hist_len == diis_cap) {
        memmove(rho_hist, rho_hist + ng, (size_t)(diis_cap - 1) * ng * sizeof(double complex));
        memmove(res_hist, res_hist + ng, (size_t)(diis_cap - 1) * ng * sizeof(double complex));
        *hist_len = diis_cap - 1;
    }
    memcpy(rho_hist + (size_t)(*hist_len) * ng, rho_g, (size_t)ng * sizeof(double complex));
    for (int g = 0; g < ng; g++) res_hist[(size_t)(*hist_len) * ng + g] = rho_new_g[g] - rho_g[g];
    (*hist_len)++;
    pw_kerker_pulay_mix(ng, *hist_len, beta, q0, g2, rho_hist, res_hist, rho_g);
    for (int g = 0; g < ng; g++) cbuf[g] = rho_g[g];
    pw_fft3d_full(px, py, pz, cbuf, wbuf, +1, 1);
    for (int r = 0; r < ng; r++) {
        const double val = (double)ng * creal(cbuf[r]);
        rho_r[r] = (val > 0.0) ? val : 0.0;
    }
}

static int pw_setup_kpts_ibz(const gdft_pw_cfg *cfg, const double b[9], const int nk_mesh[3],
    int explicit_k, int nk_full, const pw_sym_t *sym, double *kfrac, double *kcart, double *kwgt, int *k_map) {
    if (cfg->use_sym && !explicit_k) {
        for (int i = 0; i < nk_full; i++) k_map[i] = -1;
        int nk = 0;
        const int n0 = nk_mesh[0], n1 = nk_mesh[1], n2 = nk_mesh[2];
        for (int i0 = 0; i0 < n0; i0++)
            for (int i1 = 0; i1 < n1; i1++)
                for (int i2 = 0; i2 < n2; i2++) {
                    const int idx = (i0 * n1 + i1) * n2 + i2;
                    if (k_map[idx] >= 0) continue;
                    const int id = nk++;
                    const double kf[3] = { (double)i0 / (double)n0, (double)i1 / (double)n1, (double)i2 / (double)n2 };
                    kfrac[3 * id + 0] = kf[0]; kfrac[3 * id + 1] = kf[1]; kfrac[3 * id + 2] = kf[2];
                    int mult = 0;
                    for (int s = 0; s < sym->nsym; s++) {
                        for (int tr = 0; tr < 2; tr++) {
                            const double sgn = (tr == 0) ? 1.0 : -1.0;
                            double kr[3];
                            for (int d = 0; d < 3; d++) {
                                double v = sgn * (sym->S_inv_T[s][3 * d + 0] * kf[0]
                                                + sym->S_inv_T[s][3 * d + 1] * kf[1]
                                                + sym->S_inv_T[s][3 * d + 2] * kf[2]);
                                v -= floor(v);
                                if (v >= 1.0 - 1.0e-12) v = 0.0;
                                kr[d] = v;
                            }
                            const double g0 = kr[0] * (double)n0, g1 = kr[1] * (double)n1, g2 = kr[2] * (double)n2;
                            if (fabs(g0 - floor(g0 + 0.5)) > 1.0e-6 || fabs(g1 - floor(g1 + 0.5)) > 1.0e-6
                                || fabs(g2 - floor(g2 + 0.5)) > 1.0e-6) continue;
                            const int j0 = ((int)floor(g0 + 0.5)) % n0;
                            const int j1 = ((int)floor(g1 + 0.5)) % n1;
                            const int j2 = ((int)floor(g2 + 0.5)) % n2;
                            const int jdx = (j0 * n1 + j1) * n2 + j2;
                            if (k_map[jdx] < 0) { k_map[jdx] = id; mult++; }
                        }
                    }
                    kwgt[id] = (double)mult / (double)nk_full;
                    for (int d = 0; d < 3; d++)
                        kcart[3 * id + d] = kf[0] * b[d] + kf[1] * b[3 + d] + kf[2] * b[6 + d];
                }
        return nk;
    }
    pw_setup_kpts(cfg, b, nk_full, kcart, kwgt);
    if (explicit_k) {
        memcpy(kfrac, cfg->kpts_frac, (size_t)(3 * nk_full) * sizeof(double));
    } else {
        int ik = 0;
        for (int i0 = 0; i0 < nk_mesh[0]; i0++)
            for (int i1 = 0; i1 < nk_mesh[1]; i1++)
                for (int i2 = 0; i2 < nk_mesh[2]; i2++, ik++) {
                    kfrac[3 * ik + 0] = (double)i0 / (double)nk_mesh[0];
                    kfrac[3 * ik + 1] = (double)i1 / (double)nk_mesh[1];
                    kfrac[3 * ik + 2] = (double)i2 / (double)nk_mesh[2];
                    k_map[ik] = ik;
                }
    }
    return nk_full;
}

static void pw_eval_dos_post(const gdft_pw_cfg *cfg, const int nk_mesh[3], int nk, int nb,
    const int *k_map, gdft_pw_res *out) {
    out->n_dos = cfg->n_dos;
    out->dos_e = calloc((size_t)cfg->n_dos, sizeof(double));
    out->dos = calloc((size_t)cfg->n_dos, sizeof(double));
    if (!out->dos_e || !out->dos) return;
    double emin = cfg->dos_emin, emax = cfg->dos_emax;
    if (emax <= emin) {
        emin = out->eigvals[0]; emax = out->eigvals[0];
        for (int i = 1; i < nk * nb; i++) {
            if (out->eigvals[i] < emin) emin = out->eigvals[i];
            if (out->eigvals[i] > emax) emax = out->eigvals[i];
        }
        emin -= 0.1; emax += 0.1;
    }
    for (int ie = 0; ie < cfg->n_dos; ie++)
        out->dos_e[ie] = (cfg->n_dos > 1) ? (emin + (emax - emin) * (double)ie / (double)(cfg->n_dos - 1)) : emin;
    gdft_pw_tetra_dos(nk_mesh, nb, k_map, out->eigvals, cfg->n_dos, out->dos_e, out->dos, NULL);
}

static void pw_finalize_force_stress(const gdft_pw_cfg *cfg, int natm, int ng, int nk, int nb,
    double vol, const pw_gth_t *gth, const double *gvec, const double *g2, const double complex *rho_g,
    const double complex *v_xc_g,
    const pw_kbasis_t *kbas, const pw_nl_spec_t *nl, const pw_sym_t *sym, const double *kwgt,
    double complex *const *psi_k, double e_nl, const double stress_h[9], const double stress_xc[9],
    const double stress_ew[9], gdft_pw_res *out) {
    double stress_loc[9] = { 0 }, stress_nl[9] = { 0 }, stress_nlcc[9] = { 0 };
    if (cfg->calc_force || cfg->calc_stress) {
        pw_eval_loc_force_stress(natm, ng, vol, cfg->xyz, gth, cfg->upf, cfg->tab_pp, gvec, g2, rho_g,
            cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_loc : NULL);
        pw_eval_nl_force_stress(nk, nb, vol, kbas, nl, kwgt, out->occ, psi_k, e_nl,
            cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_nl : NULL);
        if (v_xc_g) {
            pw_eval_nlcc_force_stress(natm, ng, vol, cfg->xyz, cfg->tab_pp, gvec, g2, v_xc_g,
                cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_nlcc : NULL);
        }
    }
    if (cfg->calc_stress) {
        double stress_kin[9];
        pw_eval_kin_stress(nk, nb, vol, kbas, kwgt, out->occ, psi_k, stress_kin);
        for (int i = 0; i < 9; i++)
            out->stress[i] = stress_kin[i] + stress_h[i] + stress_xc[i] + stress_loc[i]
                + stress_nl[i] + stress_nlcc[i] + stress_ew[i];
    }
    if (sym->nsym > 1 && (cfg->calc_force || cfg->calc_stress))
        pw_symmetrize_force_stress(natm, sym, cfg->calc_force ? out->forces : NULL,
            cfg->calc_stress ? out->stress : NULL);
    if (cfg->calc_stress) {
        for (int al = 0; al < 3; al++)
            for (int be = al + 1; be < 3; be++) {
                const double avg = 0.5 * (out->stress[3 * al + be] + out->stress[3 * be + al]);
                out->stress[3 * al + be] = out->stress[3 * be + al] = avg;
            }
    }
}

static double pw_init_atoms(const gdft_pw_cfg *cfg, int natm, pw_gth_t *gth, double *zv) {
    double zsum = 0.0;
    for (int i = 0; i < natm; i++) {
        gth[i] = pw_gth_default(cfg->z ? cfg->z[i] : 1);
        if (cfg->tab_pp && cfg->tab_pp[i] && cfg->tab_pp[i]->z_valence > 0.0)
            gth[i].zv = cfg->tab_pp[i]->z_valence;
        else if (cfg->upf && cfg->upf[i])
            gth[i].zv = cfg->upf[i]->z_valence;
        if (cfg->z_val) gth[i].zv = cfg->z_val[i];
        if (cfg->r_loc) gth[i].rl = cfg->r_loc[i];
        if (cfg->c_loc) memcpy(gth[i].c, cfg->c_loc + 4 * i, 4 * sizeof(double));
        zv[i] = gth[i].zv;
        zsum += zv[i];
    }
    return zsum;
}

static void pw_pick_nfft(const gdft_pw_cfg *cfg, double ecut, int nfft[3]) {
    const double gmax = sqrt(2.0 * ecut);
    for (int d = 0; d < 3; d++) {
        nfft[d] = cfg->nfft[d];
        if (nfft[d] <= 0) {
            const double an = sqrt(cfg->lattice[3 * d + 0] * cfg->lattice[3 * d + 0]
                                 + cfg->lattice[3 * d + 1] * cfg->lattice[3 * d + 1]
                                 + cfg->lattice[3 * d + 2] * cfg->lattice[3 * d + 2]);
            const int req = (int)ceil(2.0 * gmax * an / _PW_PI) + 1;
            nfft[d] = pw_next_pow2(req < 8 ? 8 : req);
        }
    }
}

static int pw_alloc_out(const gdft_pw_cfg *cfg, const int nfft[3], int nk, int nk_full,
    int nsym, int nb, int natm, double vol, const double *kfrac, const double *kwgt, gdft_pw_res *out) {
    out->nfft[0] = nfft[0]; out->nfft[1] = nfft[1]; out->nfft[2] = nfft[2];
    out->nk = nk; out->nk_full = nk_full; out->nsym = nsym;
    out->nbands = nb; out->natm = natm; out->volume = vol;
    out->eigvals = calloc((size_t)(nk * nb), sizeof(double));
    out->occ = calloc((size_t)(nk * nb), sizeof(double));
    out->kpts_ibz = calloc((size_t)(3 * nk), sizeof(double));
    out->kpts_wgt = calloc((size_t)nk, sizeof(double));
    if (cfg->calc_force && natm > 0) out->forces = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->eigvals || !out->occ || !out->kpts_ibz || !out->kpts_wgt ||
        (cfg->calc_force && natm > 0 && !out->forces)) {
        gdft_pw_res_free(out);
        return -1;
    }
    memcpy(out->kpts_ibz, kfrac, (size_t)(3 * nk) * sizeof(double));
    memcpy(out->kpts_wgt, kwgt, (size_t)nk * sizeof(double));
    return 0;
}

int gdft_pw_run(const gdft_pw_cfg *cfg, gdft_pw_res *out) {
    GDFT_SPAN_STAGE(sp_pw, "pw", "scf");
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    const int natm = cfg->natm;
    if (natm < 0 || (natm > 0 && !cfg->xyz)) return -1;
    const double ecut = (cfg->ecut > 0.0) ? cfg->ecut : 10.0;
    double b[9];
    const double vol = pw_recip_lattice(cfg->lattice, b);
    if (vol <= 0.0) return -1;

    int nfft[3];
    pw_pick_nfft(cfg, ecut, nfft);
    const int nx = nfft[0], ny = nfft[1], nz = nfft[2], ng = nx * ny * nz;
    const int nk_mesh[3] = {
        cfg->nk[0] > 0 ? cfg->nk[0] : 1,
        cfg->nk[1] > 0 ? cfg->nk[1] : 1,
        cfg->nk[2] > 0 ? cfg->nk[2] : 1
    };
    const int explicit_k = (cfg->nk_explicit > 0 && cfg->kpts_frac != NULL);
    const int nk_full = explicit_k ? cfg->nk_explicit : (nk_mesh[0] * nk_mesh[1] * nk_mesh[2]);
    const int nth = (cfg->nthreads > 0) ? cfg->nthreads : 1; (void)nth;

    const gdft_mark am = gdft_arena_mark();
    pw_gth_t *gth = natm > 0 ? gdft_take((size_t)natm * sizeof(pw_gth_t)) : NULL;
    double *zv = natm > 0 ? gdft_take((size_t)natm * sizeof(double)) : NULL;
    if (natm > 0 && (!gth || !zv)) { gdft_arena_free(am); return -1; }
    const double zsum = pw_init_atoms(cfg, natm, gth, zv);
    const double nelec = (cfg->nelec > 0.0) ? cfg->nelec : zsum;
    int nb = (cfg->nbands > 0) ? cfg->nbands : ((int)ceil(0.5 * nelec) + 4);
    if (nb < 1) nb = 1;

    pw_sym_t sym;
    int *atom_map_buf = (cfg->use_sym && !explicit_k && natm > 0) ? gdft_take((size_t)(48 * natm) * sizeof(int)) : NULL;
    if (cfg->use_sym && !explicit_k && natm > 0 && !atom_map_buf) { gdft_arena_free(am); return -1; }
    if (cfg->use_sym && !explicit_k) {
        pw_detect_symmetry(cfg->lattice, b, natm, cfg->z, cfg->xyz, cfg->upf, cfg->tab_pp, nfft, &sym, atom_map_buf);
    } else {
        memset(&sym, 0, sizeof(sym));
        sym.nsym = 1;
    }

    double *kfrac = gdft_take((size_t)(3 * nk_full) * sizeof(double));
    double *kcart = gdft_take((size_t)(3 * nk_full) * sizeof(double));
    double *kwgt = gdft_take((size_t)nk_full * sizeof(double));
    int *k_map = (!explicit_k) ? gdft_take((size_t)nk_full * sizeof(int)) : NULL;
    double *gvec = gdft_take((size_t)(3 * ng) * sizeof(double));
    double *g2 = gdft_take((size_t)ng * sizeof(double));
    int *nyq = gdft_take((size_t)ng * sizeof(int));
    if (!kfrac || !kcart || !kwgt || (!explicit_k && !k_map) || !gvec || !g2 || !nyq) { gdft_arena_free(am); return -1; }
    const int nk = pw_setup_kpts_ibz(cfg, b, nk_mesh, explicit_k, nk_full, &sym, kfrac, kcart, kwgt, k_map);
    pw_build_ggrid(nx, ny, nz, b, gvec, g2, nyq);

    pw_nl_spec_t nl;
    if (pw_nl_spec_init(natm, cfg->upf, cfg->tab_pp, cfg->xyz, &nl) != 0) { gdft_arena_free(am); return -1; }

    pw_kbasis_t *kbas = gdft_take((size_t)nk * sizeof(pw_kbasis_t));
    if (!kbas) { gdft_arena_free(am); return -1; }
    int min_npw = ng;
    for (int ik = 0; ik < nk; ik++) {
        if (pw_build_kbasis(nx, ny, nz, gvec, kcart + 3 * ik, ecut, &kbas[ik]) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        if (pw_build_kbeta(&kbas[ik], &nl, vol) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        if (kbas[ik].npw < min_npw) min_npw = kbas[ik].npw;
    }
    if (nb > min_npw) nb = min_npw;

    if (pw_alloc_out(cfg, nfft, nk, nk_full, sym.nsym, nb, natm, vol, kfrac, kwgt, out) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    double complex *cbuf = gdft_take((size_t)ng * sizeof(double complex));
    double *v_ion_r = gdft_take_zeros((size_t)ng * sizeof(double));
    if (!cbuf || !v_ion_r) { gdft_arena_free(am); return -1; }
    pw_build_vion(natm, nx, ny, nz, vol, cfg->xyz, gth, cfg->upf, cfg->tab_pp, gvec, g2, v_ion_r, cbuf);
    double *rho_core_r = NULL;
    double complex *rho_core_g = NULL;
    const int has_nlcc = pw_build_rho_core(natm, nx, ny, nz, vol, cfg->xyz, cfg->tab_pp, gvec, g2, &rho_core_r, &rho_core_g, cbuf);
    if (has_nlcc < 0) { gdft_arena_free(am); return -1; }

    double stress_ew[9] = { 0 };
    out->e_ewald = pw_ewald_3d(natm, zv, cfg->xyz, cfg->lattice, b, vol,
        cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_ew : NULL);

    double complex **psi_k = gdft_take((size_t)nk * sizeof(double complex *));
    if (!psi_k) { gdft_arena_free(am); return -1; }
    for (int ik = 0; ik < nk; ik++) {
        psi_k[ik] = gdft_take_zeros((size_t)nb * kbas[ik].npw * sizeof(double complex));
        if (!psi_k[ik]) { gdft_arena_free(am); return -1; }
        for (int ib = 0; ib < nb; ib++) psi_k[ik][(size_t)ib * kbas[ik].npw + ib] = 1.0;
    }

    double *rho_r = gdft_take((size_t)ng * sizeof(double));
    double *rho_new_r = gdft_take((size_t)ng * sizeof(double));
    double *rho_sym_tmp = (sym.nsym > 1) ? gdft_take((size_t)ng * sizeof(double)) : NULL;
    double *v_eff_r = gdft_take((size_t)ng * sizeof(double));
    double complex *rho_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
    double complex *rho_new_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
    if (!rho_r || !rho_new_r || (sym.nsym > 1 && !rho_sym_tmp) || !v_eff_r || !rho_g || !rho_new_g) { gdft_arena_free(am); return -1; }
    for (int r = 0; r < ng; r++) rho_r[r] = nelec / vol;
    rho_g[0] = nelec / vol;

    const int max_it = (cfg->max_iter > 0) ? cfg->max_iter : 64;
    const double tol_e = (cfg->tol_e > 0.0) ? cfg->tol_e : 1.0e-10;
    const double tol_rho = (cfg->tol_rho > 0.0) ? cfg->tol_rho : 1.0e-8;
    const double beta = (cfg->mix_beta > 0.0 && cfg->mix_beta <= 1.0) ? cfg->mix_beta : 0.5;
    const double q0 = (cfg->kerker_q0 >= 0.0) ? cfg->kerker_q0 : 0.8;
    const int diis_cap = (cfg->diis_dim > 0) ? cfg->diis_dim : 8;
    double complex *wbuf = gdft_take((size_t)ng * sizeof(double complex));
    double complex *rho_hist = gdft_take((size_t)diis_cap * ng * sizeof(double complex));
    double complex *res_hist = gdft_take((size_t)diis_cap * ng * sizeof(double complex));
    if (!wbuf || !rho_hist || !res_hist) { gdft_arena_free(am); return -1; }

    double e_free_prev = 1.0e30, rho_res = 1.0;
    double e_kin = 0.0, e_h = 0.0, e_xc = 0.0, e_loc = 0.0, e_nl = 0.0, e_ent = 0.0;
    double stress_h[9] = { 0 }, stress_xc[9] = { 0 };
    int hist_len = 0, conv = 0, it = 0;

    for (it = 0; it < max_it; it++) {
        pw_eval_pot_xc(&kbas[0].px, &kbas[0].py, &kbas[0].pz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_r, rho_g,
            rho_core_r, rho_core_g, v_eff_r, NULL, &e_h, &e_xc, &e_loc, NULL, NULL, cbuf, wbuf);
        double dav_tol = (it == 0) ? 1.0e-5 : (0.05 * rho_res);
        if (dav_tol > 1.0e-3) dav_tol = 1.0e-3;
        if (dav_tol < 1.0e-11 || nelec <= 0.0) dav_tol = 1.0e-11;
        {
            GDFT_SPAN_STAGE(sp_diag, "pw", "diag");
            const gdft_blas *bl = gdft_default_blas();
            const int k_nth_raw = (nk < nth) ? nk : nth;
            const int k_nth = k_nth_raw > 0 ? k_nth_raw : 1;
            const int inner_nth = (k_nth > 0 && nth > k_nth) ? (nth / k_nth) : 1;
            if (k_nth > 1) gdft_blas_clamp_enter(bl);
            _Atomic int diag_err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(k_nth)
#endif
            for (int ik = 0; ik < nk; ik++) {
                if (pw_davidson_k(bl, &kbas[ik], &nl, nb, inner_nth, v_eff_r, psi_k[ik],
                        out->eigvals + (size_t)ik * nb, dav_tol) != 0)
                    atomic_store_explicit(&diag_err, 1, memory_order_relaxed);
            }
            if (k_nth > 1) gdft_blas_clamp_leave(bl);
            if (diag_err) {
                gdft_arena_free(am);
                return -1;
            }
        }
        if (nelec > 0.0) {
            if (cfg->use_tetra && !explicit_k) {
                out->e_fermi = pw_solve_fermi_tetra(nk_mesh, nk, nb, k_map, kwgt, out->eigvals, nelec,
                    out->occ, &e_ent, &out->nelec_calc);
            } else {
                out->e_fermi = pw_solve_fermi(nk, nb, kwgt, out->eigvals, nelec, cfg->smear, cfg->sigma,
                    out->occ, &e_ent, &out->nelec_calc);
            }
        } else {
            memset(out->occ, 0, (size_t)(nk * nb) * sizeof(double));
            out->e_fermi = out->eigvals[0];
            e_ent = 0.0;
            out->nelec_calc = 0.0;
        }
        e_kin = pw_accum_density(nk, nb, nx, ny, nz, vol, kbas, kwgt, out->occ, psi_k, rho_new_r, nth);
        if (sym.nsym > 1) pw_symmetrize_rho(nx, ny, nz, &sym, rho_new_r, rho_sym_tmp);
        e_nl = pw_eval_nl_energy(nk, nb, kbas, &nl, kwgt, out->occ, psi_k);
        for (int r = 0; r < ng; r++) cbuf[r] = rho_new_r[r];
        pw_fft3d_full(&kbas[0].px, &kbas[0].py, &kbas[0].pz, cbuf, wbuf, -1, 0);
        const double inv_ng = 1.0 / (double)ng;
        double dr2 = 0.0;
        for (int g = 0; g < ng; g++) {
            rho_new_g[g] = cbuf[g] * inv_ng;
            const double complex d = rho_new_g[g] - rho_g[g];
            dr2 += creal(d) * creal(d) + cimag(d) * cimag(d);
        }
        rho_res = sqrt(vol * dr2);

        pw_eval_pot_xc(&kbas[0].px, &kbas[0].py, &kbas[0].pz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_new_r, rho_new_g,
            rho_core_r, rho_core_g, v_eff_r, NULL, &e_h, &e_xc, &e_loc, NULL, NULL, cbuf, wbuf);
        const double e_free = e_kin + e_h + e_xc + e_loc + e_nl + out->e_ewald + e_ent;
        const double de = fabs(e_free - e_free_prev);
        e_free_prev = e_free;
        if (rho_res < tol_rho && (it == 0 ? (rho_res < 1.0e-12) : (de < tol_e))) {
            memcpy(rho_r, rho_new_r, (size_t)ng * sizeof(double));
            memcpy(rho_g, rho_new_g, (size_t)ng * sizeof(double complex));
            conv = 1;
            it++;
            break;
        }
        pw_mix_step(&kbas[0].px, &kbas[0].py, &kbas[0].pz, diis_cap, beta, q0, g2, rho_new_g, &hist_len, rho_hist, res_hist, rho_g, rho_r, cbuf, wbuf);
    }

    double *v_xc_r = (has_nlcc && (cfg->calc_force || cfg->calc_stress)) ? gdft_take((size_t)ng * sizeof(double)) : NULL;
    double complex *v_xc_g = v_xc_r ? gdft_take((size_t)ng * sizeof(double complex)) : NULL;
    if (has_nlcc && (cfg->calc_force || cfg->calc_stress) && (!v_xc_r || !v_xc_g)) { gdft_arena_free(am); return -1; }
    pw_eval_pot_xc(&kbas[0].px, &kbas[0].py, &kbas[0].pz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_r, rho_g,
        rho_core_r, rho_core_g, v_eff_r, v_xc_r, &e_h, &e_xc, &e_loc, cfg->calc_stress ? stress_h : NULL,
        cfg->calc_stress ? stress_xc : NULL, cbuf, wbuf);
    if (v_xc_g) {
        const double inv_ng = 1.0 / (double)ng;
        for (int r = 0; r < ng; r++) cbuf[r] = v_xc_r[r];
        pw_fft3d_full(&kbas[0].px, &kbas[0].py, &kbas[0].pz, cbuf, wbuf, -1, 0);
        for (int g = 0; g < ng; g++) v_xc_g[g] = cbuf[g] * inv_ng;
    }
    pw_finalize_force_stress(cfg, natm, ng, nk, nb, vol, gth, gvec, g2, rho_g, v_xc_g,
        kbas, &nl, &sym, kwgt, psi_k, e_nl, stress_h, stress_xc, stress_ew, out);

    if (cfg->n_dos > 0 && !explicit_k)
        pw_eval_dos_post(cfg, nk_mesh, nk, nb, k_map, out);

    out->converged = conv;
    out->iters = it;
    out->e_kin = e_kin;
    out->e_hartree = e_h;
    out->e_xc = e_xc;
    out->e_loc = e_loc;
    out->e_nl = e_nl;
    out->e_ent = e_ent;
    out->e_tot = e_kin + e_h + e_xc + e_loc + e_nl + out->e_ewald;
    out->e_free = out->e_tot + e_ent;
    out->rho_res = rho_res;
    gdft_arena_free(am);
    return 0;
}
