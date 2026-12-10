/* Spin-resolved first and second derivatives of the built-in functionals, pointwise and vectorized.
 *
 * Each energy density is written once in its natural variables as a second-order jet (value, three first and six second
 * derivatives); the chain rule through densities, spin polarization and reduced gradients follows from the jet
 * operations. The loops run over points, and every jet operation is inlined into them.
 *
 * Jet variables are scaled by their natural size (a density by itself, a sigma by its density squared), so that the
 * intermediate derivatives of the far tail, where the unscaled ones leave single precision, stay representable. */
#include "../../include/gdft.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_vmath.h"
#include <math.h>
#include <stdint.h>

enum { FXC_CHUNK = 512,
    NVAR = 3,
    NSEC = 6 };
/* total densities below this carry no weight in the quadrature, and their derivatives overflow single precision */
static const double DENS_CUT = 1e-8;
static const double _XC_RHO_MIN = 1e-12;
/* floor of one spin density for well-conditioned inverse density powers */
static const double SPIN_FLR = 1e-12;

typedef struct {
    double v, d[NVAR], h[NSEC];
} jet_t;

#define JET static inline __attribute__((always_inline)) jet_t
#define UNROLL _Pragma("unroll")

static const int SEC_ROW[NSEC] = { 0, 0, 0, 1, 1, 2 }, SEC_COL[NSEC] = { 0, 1, 2, 1, 2, 2 };

JET j_const(double v) {
    jet_t r = { v, { 0 }, { 0 } };
    return r;
}

/* variable i of value v, differentiated with respect to v / scale */
JET j_var(double v, int i, double scale) {
    jet_t r = { v, { 0 }, { 0 } };
    r.d[i] = scale;
    return r;
}

/* a x + b y + c */
JET j_lin(double a, jet_t x, double b, jet_t y, double c) {
    jet_t r;
    r.v = a * x.v + b * y.v + c;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = a * x.d[i] + b * y.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = a * x.h[k] + b * y.h[k];
    return r;
}

JET j_scl(double a, jet_t x, double c) {
    jet_t r;
    r.v = a * x.v + c;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = a * x.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = a * x.h[k];
    return r;
}

JET j_add(jet_t x, jet_t y) { return j_lin(1.0, x, 1.0, y, 0.0); }
JET j_sub(jet_t x, jet_t y) { return j_lin(1.0, x, -1.0, y, 0.0); }

JET j_mul(jet_t x, jet_t y) {
    jet_t r;
    r.v = x.v * y.v;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = x.d[i] * y.v + x.v * y.d[i];
    UNROLL for (int k = 0; k < NSEC; k++)
        r.h[k]
        = x.h[k] * y.v + x.d[SEC_ROW[k]] * y.d[SEC_COL[k]] + x.d[SEC_COL[k]] * y.d[SEC_ROW[k]] + x.v * y.h[k];
    return r;
}

/* f(x) from the value and two derivatives of f at x.v */
JET j_fn(jet_t x, double f, double df, double ddf) {
    jet_t r;
    r.v = f;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = df * x.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = df * x.h[k] + ddf * x.d[SEC_ROW[k]] * x.d[SEC_COL[k]];
    return r;
}

JET j_sel(int cond, jet_t x, jet_t y) {
    jet_t r;
    r.v = cond ? x.v : y.v;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = cond ? x.d[i] : y.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = cond ? x.h[k] : y.h[k];
    return r;
}

JET j_inv(jet_t x) {
    const double f = 1.0 / x.v;
    return j_fn(x, f, -f * f, 2.0 * f * f * f);
}

JET j_div(jet_t x, jet_t y) { return j_mul(x, j_inv(y)); }

JET j_cbrt(jet_t x) {
    const double f = gdft_cbrt_d(x.v), r = 1.0 / x.v, df = f * r * (1.0 / 3.0);
    return j_fn(x, f, df, -2.0 / 3.0 * df * r);
}

JET j_sqrt(jet_t x) {
    const double f = sqrt(x.v), r = 1.0 / x.v, df = 0.5 * f * r;
    return j_fn(x, f, df, -0.5 * df * r);
}

JET j_log1p(jet_t x) {
    const double r = 1.0 / (1.0 + x.v);
    return j_fn(x, gdft_log1p_d(x.v), r, -r * r);
}

JET j_exp(jet_t x) {
    const double e = gdft_exp_d(x.v);
    return j_fn(x, e, e, e);
}

/* exp(x) - 1, by its series near zero where the subtraction loses the leading digits */
JET j_expm1(jet_t x) {
    const int ok = x.v > -0.5 && x.v < 0.5;
    const double y = ok ? x.v : 0.0;
    const double ser = y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0 + y * (1.0 / 5040.0)))))));
    const double e = gdft_exp_d(x.v);
    return j_fn(x, ok ? ser : e - 1.0, e, e);
}

JET j_atan(jet_t x) {
    const double r = 1.0 / (1.0 + x.v * x.v);
    return j_fn(x, gdft_atan_d(x.v), r, -2.0 * x.v * r * r);
}

/* derivatives of one point in libxc's polarized order: vrho (a, b), vsigma (aa, ab, bb), v2rho2 (aa, ab, bb),
 * v2rhosigma (a aa, a ab, a bb, b aa, b ab, b bb), v2sigma2 (aa aa, aa ab, aa bb, ab ab, ab bb, bb bb) */
typedef struct {
    double v[2], s[3], rr[3], rs[6], ss[6];
} point_t;

#define PT static inline __attribute__((always_inline)) void

/* derivative i, and second derivative (i, j), of a jet with respect to the unscaled variables of inverse scales inv */
#define D1(e, inv, i) ((e).d[i] * (inv)[i])
#define D2(e, inv, k) ((e).h[k] * (inv)[SEC_ROW[k]] * (inv)[SEC_COL[k]])

/* a term of one spin in (density, sigma of that spin) */
PT put_spin(point_t *o, double wt, int spin, jet_t e, const double *inv) {
    o->v[spin] += wt * D1(e, inv, 0);
    o->s[2 * spin] += wt * D1(e, inv, 1);
    o->rr[2 * spin] += wt * D2(e, inv, 0);
    o->rs[5 * spin] += wt * D2(e, inv, 1);
    o->ss[5 * spin] += wt * D2(e, inv, 3);
}

/* a term in the two spin densities */
PT put_dens(point_t *o, double wt, jet_t e, const double *inv) {
    o->v[0] += wt * D1(e, inv, 0), o->v[1] += wt * D1(e, inv, 1);
    o->rr[0] += wt * D2(e, inv, 0), o->rr[1] += wt * D2(e, inv, 1), o->rr[2] += wt * D2(e, inv, 3);
}

PT slater_pt(point_t *o, double wt, const double *rho) {
    UNROLL for (int s = 0; s < 2; s++) {
        const double inv[NVAR] = { 1.0 / rho[s], 0.0, 0.0 };
        const jet_t n = j_scl(2.0, j_var(rho[s], 0, rho[s]), 0.0);
        const jet_t e = j_scl(0.5 * -0.738558769, j_mul(n, j_cbrt(n)), 0.0);
        o->v[s] += wt * D1(e, inv, 0);
        o->rr[2 * s] += wt * D2(e, inv, 0);
    }
}

PT slater_pt_u(point_t *o, double wt, const double *rho) {
    const double inv[NVAR] = { 1.0 / rho[0], 0.0, 0.0 };
    const jet_t n = j_scl(2.0, j_var(rho[0], 0, rho[0]), 0.0);
    const jet_t e = j_scl(0.5 * -0.738558769, j_mul(n, j_cbrt(n)), 0.0);
    const double dv = wt * D1(e, inv, 0), drr = wt * D2(e, inv, 0);
    o->v[0] += dv; o->v[1] += dv;
    o->rr[0] += drr; o->rr[2] += drr;
}

#define KAPPA 0.804
#define MU_X 0.2195149727645171
#define FERMI 3.09366775 /* (3 pi^2)^(1/3) */
#define WIGNER 0.62035048 /* (3 / 4 pi)^(1/3) */

/* PBE exchange by spin scaling: half the unpolarized energy of twice each spin density */
PT pbex_pt(point_t *o, double wt, const double *rho, const double *sigma) {
    UNROLL for (int s = 0; s < 2; s++) {
        const double ds = rho[s], gs = ds * ds, inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0 };
        const jet_t n = j_scl(2.0, j_var(rho[s], 0, ds), 0.0), g = j_scl(4.0, j_var(sigma[2 * s], 1, gs), 0.0);
        const jet_t c = j_cbrt(n), den = j_inv(j_scl(2.0 * FERMI, j_mul(c, n), 0.0));
        const jet_t s2 = j_mul(g, j_mul(den, den));
        const jet_t f = j_scl(-KAPPA * KAPPA, j_inv(j_scl(MU_X, s2, KAPPA)), 1.0 + KAPPA);
        put_spin(o, wt, s, j_scl(0.5 * -0.738558769, j_mul(j_mul(c, n), f), 0.0), inv);
    }
}

PT put_spin_u(point_t *o, double wt, jet_t e, const double *inv) {
    const double dv = wt * D1(e, inv, 0), ds = wt * D1(e, inv, 1);
    const double drr = wt * D2(e, inv, 0), drs = wt * D2(e, inv, 1), dss = wt * D2(e, inv, 3);
    o->v[0] += dv; o->v[1] += dv;
    o->s[0] += ds; o->s[2] += ds;
    o->rr[0] += drr; o->rr[2] += drr;
    o->rs[0] += drs; o->rs[5] += drs;
    o->ss[0] += dss; o->ss[5] += dss;
}

PT pbex_pt_u(point_t *o, double wt, const double *rho, const double *sigma) {
    const double ds = rho[0], gs = ds * ds, inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0 };
    const jet_t n = j_scl(2.0, j_var(rho[0], 0, ds), 0.0), g = j_scl(4.0, j_var(sigma[0], 1, gs), 0.0);
    const jet_t c = j_cbrt(n), den = j_inv(j_scl(2.0 * FERMI, j_mul(c, n), 0.0));
    const jet_t s2 = j_mul(g, j_mul(den, den));
    const jet_t f = j_scl(-KAPPA * KAPPA, j_inv(j_scl(MU_X, s2, KAPPA)), 1.0 + KAPPA);
    put_spin_u(o, wt, j_scl(0.5 * -0.738558769, j_mul(j_mul(c, n), f), 0.0), inv);
}

/* Perdew-Wang 92 fit of one channel in the Wigner radius r with square root h */
JET pw92_jet(jet_t r, jet_t h, double amp, double alpha, double c1, double c2, double c3, double c4) {
    const jet_t th = j_mul(r, h), r2 = j_mul(r, r);
    jet_t poly = j_lin(2.0 * amp * c1, h, 2.0 * amp * c2, r, 0.0);
    poly = j_add(poly, j_lin(2.0 * amp * c3, th, 2.0 * amp * c4, r2, 0.0));
    return j_mul(j_scl(-2.0 * amp * alpha, r, -2.0 * amp), j_log1p(j_inv(poly)));
}

/* spin polarization (a - b) / (a + b), kept inside (-1, 1) where the derivatives of the spin factors diverge */
JET zeta_jet(jet_t a, jet_t b, jet_t inv_n) {
    const jet_t z = j_mul(j_sub(a, b), inv_n);
    const double lim = 1.0 - 1e-6;
    const int out = z.v > lim || z.v < -lim;
    return j_sel(out, j_const(z.v > 0.0 ? lim : -lim), z);
}

/* PBE correlation in (density a, density b, total sigma) */
PT pbec_pt(point_t *o, double wt, const double *rho, const double *sigma) {
    const double total = sigma[0] + 2.0 * sigma[1] + sigma[2];
    const double ds = rho[0] + rho[1], gs = ds * ds, inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds, inv_ds * inv_ds };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds), g = j_var(total, 2, gs);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), z = zeta_jet(a, b, inv_n);
    const jet_t c = j_cbrt(n), r = j_scl(WIGNER, j_inv(c), 0.0), h = j_sqrt(r);
    const jet_t e0 = pw92_jet(r, h, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
    const jet_t e1 = pw92_jet(r, h, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
    const jet_t ac = pw92_jet(r, h, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
    const jet_t cp = j_cbrt(j_scl(1.0, z, 1.0)), cm = j_cbrt(j_scl(-1.0, z, 1.0));
    const jet_t f = j_scl(1.0 / 0.519842088,
        j_lin(1.0, j_mul(j_scl(1.0, z, 1.0), cp), 1.0, j_mul(j_scl(-1.0, z, 1.0), cm), -2.0),
        0.0);
    const jet_t z2 = j_mul(z, z), z4 = j_mul(z2, z2);
    jet_t eps = j_sub(e0, j_scl(1.0 / 1.70992088, j_mul(ac, j_mul(f, j_scl(-1.0, z4, 1.0))), 0.0));
    eps = j_add(eps, j_mul(j_sub(e1, e0), j_mul(f, z4)));
    const jet_t phi = j_scl(0.5, j_add(j_mul(cp, cp), j_mul(cm, cm)), 0.0);
    const jet_t ks = j_sqrt(j_scl(4.0 * FERMI / 3.14159265, c, 0.0));
    const jet_t den = j_inv(j_scl(2.0, j_mul(phi, j_mul(ks, n)), 0.0));
    const jet_t t2 = j_mul(g, j_mul(den, den));
    const jet_t gp = j_scl(0.0310906917, j_mul(phi, j_mul(phi, phi)), 0.0);
    /* R = P Q (P + Q) / (P^2 + P Q + Q^2), bounded when both are scaled by the larger */
    const jet_t p = j_scl(2.14612627, t2, 0.0), q = j_expm1(j_scl(-1.0, j_div(eps, gp), 0.0));
    const int gt = p.v > q.v;
    const jet_t hi = j_sel(gt, p, q), lo = j_sel(gt, q, p), t = j_div(lo, hi);
    const jet_t rat = j_div(j_mul(lo, j_scl(1.0, t, 1.0)), j_lin(1.0, t, 1.0, j_mul(t, t), 1.0));
    const jet_t e = j_mul(n, j_add(eps, j_mul(gp, j_log1p(rat))));
    put_dens(o, wt, e, inv);
    /* the total sigma is aa + 2 ab + bb */
    static const double MIX[3] = { 1.0, 2.0, 1.0 };
    UNROLL for (int i = 0; i < 3; i++) {
        o->s[i] += wt * MIX[i] * D1(e, inv, 2);
        o->rs[i] += wt * MIX[i] * D2(e, inv, 2);
        o->rs[3 + i] += wt * MIX[i] * D2(e, inv, 4);
    }
    static const double PAIR[6] = { 1.0, 2.0, 1.0, 4.0, 2.0, 1.0 };
    UNROLL for (int k = 0; k < 6; k++) o->ss[k] += wt * PAIR[k] * D2(e, inv, 5);
}

/* x asinh x as a function of X = x^2, by its series where the closed forms cancel */
JET xasinh_jet(jet_t x) {
    const double X = x.v > 0.0 ? x.v : 0.0;
    const int low = X < 0.08;
    const double Y = low ? 1.0 : X, y = sqrt(Y), q = sqrt(1.0 + Y), ash = gdft_log1p_d(y + Y / (1.0 + q));
    const double S = low ? X : 0.0;
    const double f0 = S * (1.0 + S * (-1.0 / 6.0 + S * (3.0 / 40.0 + S * (-5.0 / 112.0 + S * (35.0 / 1152.0)))));
    const double f1 = 1.0 + S * (-1.0 / 3.0 + S * (9.0 / 40.0 + S * (-5.0 / 28.0 + S * (175.0 / 1152.0))));
    const double f2 = -1.0 / 3.0 + S * (9.0 / 20.0 + S * (-15.0 / 28.0 + S * (175.0 / 288.0)));
    const double inv_y = 1.0 / y, inv_q = 1.0 / q, inv_Y = inv_y * inv_y;
    const double ash_iy = ash * inv_y;
    const double g0 = y * ash, g1 = 0.5 * (ash_iy + inv_q);
    const double g2 = 0.25 * (inv_Y * (inv_q - ash_iy) - inv_q * inv_q * inv_q);
    return j_fn(x, low ? f0 : g0, low ? f1 : g1, low ? f2 : g2);
}

/* Becke 88 exchange of one spin, local part included */
PT b88_pt(point_t *o, double wt, const double *rho, const double *sigma) {
    const double beta = 0.0042, lda = 0.9305257364;
    UNROLL for (int s = 0; s < 2; s++) {
        const double ds = rho[s], gs = ds * ds, inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0 };
        const jet_t n = j_var(rho[s], 0, ds), g = j_var(sigma[2 * s], 1, gs);
        const jet_t r43 = j_mul(n, j_cbrt(n)), rinv = j_inv(r43), X = j_mul(g, j_mul(rinv, rinv));
        const jet_t enh = j_mul(X, j_inv(j_scl(6.0 * beta, xasinh_jet(X), 1.0)));
        put_spin(o, wt, s, j_mul(r43, j_scl(-beta, enh, -lda)), inv);
    }
}

PT b88_pt_u(point_t *o, double wt, const double *rho, const double *sigma) {
    const double beta = 0.0042, lda = 0.9305257364;
    const double ds = rho[0], gs = ds * ds, inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0 };
    const jet_t n = j_var(rho[0], 0, ds), g = j_var(sigma[0], 1, gs);
    const jet_t r43 = j_mul(n, j_cbrt(n)), rinv = j_inv(r43), X = j_mul(g, j_mul(rinv, rinv));
    const jet_t enh = j_mul(X, j_inv(j_scl(6.0 * beta, xasinh_jet(X), 1.0)));
    put_spin_u(o, wt, j_mul(r43, j_scl(-beta, enh, -lda)), inv);
}

/* one Vosko-Wilk-Nusair fit in x = sqrt(rs) with precomputed x2 = x*x and inv_x2 = 1/x^2 */
JET vwn_jet(jet_t x, jet_t x2, jet_t inv_x2, double amp, double b, double c, double x0) {
    const double q = sqrt(4.0 * c - b * b), inv_q = 1.0 / q, x00 = x0 * x0 + b * x0 + c, mx = b * x0 / x00;
    const jet_t xx = j_add(x2, j_scl(b, x, c)), ix = j_inv(xx);
    const jet_t at = j_atan(j_scl(q, j_inv(j_scl(2.0, x, b)), 0.0));
    const jet_t l0 = j_scl(-1.0, j_log1p(j_mul(j_scl(b, x, c), inv_x2)), 0.0);
    const jet_t l1 = j_log1p(j_mul(j_scl(-(b + 2.0 * x0), x, x0 * x0 - c), ix));
    const jet_t main = j_add(l0, j_scl(2.0 * b * inv_q, at, 0.0));
    const jet_t shift = j_add(l1, j_scl(2.0 * (b + 2.0 * x0) * inv_q, at, 0.0));
    return j_scl(amp, j_lin(1.0, main, -mx, shift, 0.0), 0.0);
}

/* the random-phase fit of Vosko, Wilk and Nusair, interpolated between the para- and ferromagnetic limits */
PT vwnrpa_pt(point_t *o, double wt, const double *rho) {
    const double ds = rho[0] + rho[1], inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds, 0.0 };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), z = zeta_jet(a, b, inv_n);
    const jet_t x2 = j_scl(WIGNER, j_inv(j_cbrt(n)), 0.0), x = j_sqrt(x2), inv_x2 = j_inv(x2);
    const jet_t para = vwn_jet(x, x2, inv_x2, 0.0310907, 13.0720, 42.7198, -0.409286);
    const jet_t ferro = vwn_jet(x, x2, inv_x2, 0.01554535, 20.1231, 101.578, -0.743294);
    const jet_t up = j_scl(1.0, z, 1.0), dn = j_scl(-1.0, z, 1.0);
    const jet_t f = j_scl(1.0 / 0.519842088,
        j_lin(1.0, j_mul(up, j_cbrt(up)), 1.0, j_mul(dn, j_cbrt(dn)), -2.0), 0.0);
    put_dens(o, wt, j_mul(n, j_add(para, j_mul(f, j_sub(ferro, para)))), inv);
}

/* Lee-Yang-Parr correlation: linear in the three sigmas, so only the density dependence needs jets */
PT lyp_pt(point_t *o, double wt, const double *rho, const double *sigma) {
    const double A = 0.04918, B = 0.132, C = 0.2533, D = 0.349, CF = 2.871234, TWO113 = 12.699208;
    const double ds = rho[0] + rho[1], inv_ds = 1.0 / ds, inv[NVAR] = { inv_ds, inv_ds, 0.0 };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), ta = j_mul(a, inv_n), tb = j_mul(b, inv_n), tt = j_mul(ta, tb);
    const jet_t r = j_inv(j_cbrt(n)), q = j_inv(j_scl(D, r, 1.0));
    /* omega rho^2 = exp(-c r) q r^5 */
    const jet_t r2 = j_mul(r, r), r5 = j_mul(r, j_mul(r2, r2));
    const jet_t w = j_mul(j_exp(j_scl(-C, r, 0.0)), j_mul(q, r5));
    const jet_t delta = j_add(j_scl(C, r, 0.0), j_scl(D, j_mul(r, q), 0.0));
    const jet_t ca = j_cbrt(a), cb = j_cbrt(b);
    const jet_t a83 = j_mul(j_mul(a, a), j_mul(ca, ca)), b83 = j_mul(j_mul(b, b), j_mul(cb, cb));
    jet_t e0 = j_scl(-4.0 * A, j_mul(q, j_mul(tt, n)), 0.0);
    e0 = j_add(e0, j_scl(-A * B * TWO113 * CF, j_mul(w, j_mul(tt, j_add(a83, b83))), 0.0));
    const jet_t base = j_scl(-1.0 / 3.0, delta, 1.0 / 9.0), slope = j_scl(-1.0 / 9.0, delta, 11.0 / 9.0);
    const jet_t scale = j_scl(-A * B, w, 0.0);
    jet_t coef[3];
    coef[0] = j_mul(scale, j_sub(j_mul(tt, j_add(base, j_mul(slope, ta))), j_mul(tb, tb)));
    coef[1] = j_mul(scale, j_add(j_mul(tt, j_scl(-7.0 / 9.0, delta, 47.0 / 9.0)), j_const(-4.0 / 3.0)));
    coef[2] = j_mul(scale, j_sub(j_mul(tt, j_add(base, j_mul(slope, tb))), j_mul(ta, ta)));
    jet_t e = e0;
    UNROLL for (int k = 0; k < 3; k++) e = j_lin(1.0, e, sigma[k], coef[k], 0.0);
    put_dens(o, wt, e, inv);
    UNROLL for (int k = 0; k < 3; k++) {
        o->s[k] += wt * coef[k].v;
        o->rs[k] += wt * D1(coef[k], inv, 0);
        o->rs[3 + k] += wt * D1(coef[k], inv, 1);
    }
}

typedef struct {
    const double *rho, *sigma;
    double *v0, *h0, *rr, *rs, *ss;
    int64_t stride;
    double dens_cut;
} fxc_t;


/* clang's cost model rejects the large point loops that run four times faster vectorized, so the width is stated */
#define PRAGMA(x) _Pragma(#x)
#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
#define POINT_SIMD
#elif defined(__clang__) && defined(__AVX512F__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(8) interleave_count(1))
#elif defined(__clang__) && defined(__AVX__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(4) interleave_count(1))
#elif defined(__clang__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(2) interleave_count(1))
#else
#define POINT_SIMD PRAGMA(omp simd)
#endif

typedef struct {
    int64_t idx[FXC_CHUNK];
    double da[FXC_CHUNK], db[FXC_CHUNK], aa[FXC_CHUNK], ab[FXC_CHUNK], bb[FXC_CHUNK];
    int64_t nact;
    int unpol;
} fxc_pack_t;

static inline void fxc_pack_chunk(const fxc_t *io, int64_t first, int64_t last, fxc_pack_t *pk) {
    const int64_t st = io->stride;
    const double *restrict da_in = io->rho, *restrict db_in = io->rho + st;
    const double *restrict aa_in = io->sigma, *restrict ab_in = io->sigma + st, *restrict bb_in = io->sigma + 2 * st;
    const double cut = io->dens_cut > _XC_RHO_MIN ? io->dens_cut : _XC_RHO_MIN;
    int64_t nact = 0;
    int unpol = 1;
    for (int64_t p = first; p < last; p++) {
        const double da = da_in[p], db = db_in[p];
        if (da + db >= cut) {
            const double ra = da > SPIN_FLR ? da : SPIN_FLR;
            const double rb = db > SPIN_FLR ? db : SPIN_FLR;
            const double aa = aa_in[p] > 0.0 ? aa_in[p] : 0.0;
            const double ab = ab_in[p];
            const double bb = bb_in[p] > 0.0 ? bb_in[p] : 0.0;
            pk->idx[nact] = p;
            pk->da[nact] = ra;
            pk->db[nact] = rb;
            pk->aa[nact] = aa;
            pk->ab[nact] = ab;
            pk->bb[nact] = bb;
            if (ra != rb || aa != bb)
                unpol = 0;
            nact++;
        }
    }
    pk->nact = nact;
    pk->unpol = unpol;
}

/* Evaluate one functional over packed active points in pk, accumulating into io. */
#define FXC_LOOP_PK(PK, BODY)                                                                                  \
    {                                                                                                          \
        const int64_t st = io->stride, nact = (PK)->nact;                                                      \
        const int64_t *restrict idx = (PK)->idx;                                                               \
        const double *restrict da_a = (PK)->da, *restrict db_a = (PK)->db;                                     \
        const double *restrict aa_a = (PK)->aa, *restrict ab_a = (PK)->ab, *restrict bb_a = (PK)->bb;          \
        double *restrict v0 = io->v0, *restrict h0 = io->h0, *restrict rr = io->rr, *restrict rs = io->rs;      \
        double *restrict ss = io->ss;                                                                           \
        double vo[2][FXC_CHUNK], so[3][FXC_CHUNK], rro[3][FXC_CHUNK], rso[6][FXC_CHUNK], sso[6][FXC_CHUNK];    \
        POINT_SIMD for (int64_t q = 0; q < nact; q++) {                                                        \
            const double rho[2] = { da_a[q], db_a[q] };                                                        \
            const double sigma[3] = { aa_a[q], ab_a[q], bb_a[q] };                                             \
            point_t o = { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } };                                                 \
            BODY;                                                                                              \
            UNROLL for (int c = 0; c < 2; c++) vo[c][q] = o.v[c];                                              \
            UNROLL for (int c = 0; c < 3; c++) so[c][q] = o.s[c];                                              \
            UNROLL for (int c = 0; c < 3; c++) rro[c][q] = o.rr[c];                                            \
            UNROLL for (int c = 0; c < 6; c++) rso[c][q] = o.rs[c];                                            \
            UNROLL for (int c = 0; c < 6; c++) sso[c][q] = o.ss[c];                                            \
        }                                                                                                      \
        for (int64_t q = 0; q < nact; q++) {                                                                   \
            const int64_t p = idx[q];                                                                          \
            UNROLL for (int c = 0; c < 2; c++) v0[c * st + p] += vo[c][q];                                     \
            UNROLL for (int c = 0; c < 3; c++) h0[c * st + p] += so[c][q];                                     \
            UNROLL for (int c = 0; c < 3; c++) rr[c * st + p] += rro[c][q];                                    \
            UNROLL for (int c = 0; c < 6; c++) rs[c * st + p] += rso[c][q];                                    \
            UNROLL for (int c = 0; c < 6; c++) ss[c * st + p] += sso[c][q];                                    \
        }                                                                                                      \
    }

static void slater_run(const fxc_t *io, double wt, int64_t first, int64_t last) {
    fxc_pack_t pk;
    fxc_pack_chunk(io, first, last, &pk);
    if (!pk.nact)
        return;
    if (pk.unpol)
        FXC_LOOP_PK(&pk, slater_pt_u(&o, wt, rho); (void)sigma)
    else
        FXC_LOOP_PK(&pk, slater_pt(&o, wt, rho); (void)sigma)
}
static void pbex_run(const fxc_t *io, double wt, int64_t first, int64_t last) {
    fxc_pack_t pk;
    fxc_pack_chunk(io, first, last, &pk);
    if (!pk.nact)
        return;
    if (pk.unpol)
        FXC_LOOP_PK(&pk, pbex_pt_u(&o, wt, rho, sigma))
    else
        FXC_LOOP_PK(&pk, pbex_pt(&o, wt, rho, sigma))
}
static void pbec_run(const fxc_t *io, double wt, int64_t first, int64_t last) {
    fxc_pack_t pk;
    fxc_pack_chunk(io, first, last, &pk);
    if (!pk.nact)
        return;
    FXC_LOOP_PK(&pk, pbec_pt(&o, wt, rho, sigma))
}
/* B3LYP without its exact exchange, in two loops so that each stays within the registers */
static void b3lyp_run(const fxc_t *io, double wt, int64_t first, int64_t last) {
    fxc_pack_t pk;
    fxc_pack_chunk(io, first, last, &pk);
    if (!pk.nact)
        return;
    if (pk.unpol)
        FXC_LOOP_PK(&pk, slater_pt_u(&o, 0.08 * wt, rho); b88_pt_u(&o, 0.72 * wt, rho, sigma))
    else
        FXC_LOOP_PK(&pk, slater_pt(&o, 0.08 * wt, rho); b88_pt(&o, 0.72 * wt, rho, sigma))
    FXC_LOOP_PK(&pk, vwnrpa_pt(&o, 0.19 * wt, rho); lyp_pt(&o, 0.81 * wt, rho, sigma))
}

int gdft_xc_fxc_cut(int kind, double wt, int64_t np, const double *restrict rho, const double *restrict sigma, int64_t stride, double *restrict v0,
    double *restrict h0, double *restrict rr, double *restrict rs, double *restrict ss, double dens_cut, int nthreads) {
    void (*run)(const fxc_t *, double, int64_t, int64_t) = kind == GDFT_XC_SLATER ? slater_run
        : kind == GDFT_XC_PBE_X                                                  ? pbex_run
        : kind == GDFT_XC_PBE_C                                                  ? pbec_run
        : kind == GDFT_XC_B3LYP                                                  ? b3lyp_run
                                                                                 : NULL;
    if (!run)
        return -1;
    GDFT_SPAN_FN("xc");
    const fxc_t io = { rho, sigma, v0, h0, rr, rs, ss, stride, dens_cut > 0.0 ? dens_cut : DENS_CUT };
    const int64_t nchunk = (np + FXC_CHUNK - 1) / FXC_CHUNK;
    int tuse = nthreads > 1 ? nthreads : 1;
    if (nchunk < 2)
        tuse = 1;
    else if (tuse > (int)nchunk)
        tuse = (int)nchunk;
#pragma omp parallel num_threads(tuse)
    {
        GDFT_SPAN_WORK("xc");
#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t first = 0; first < np; first += FXC_CHUNK)
            run(&io, wt, first, first + FXC_CHUNK < np ? first + FXC_CHUNK : np);
    }
    return 0;
}

int gdft_xc_fxc(int kind, double wt, int64_t np, const double *restrict rho, const double *restrict sigma, int64_t stride, double *restrict v0,
    double *restrict h0, double *restrict rr, double *restrict rs, double *restrict ss, int nthreads) {
    return gdft_xc_fxc_cut(kind, wt, np, rho, sigma, stride, v0, h0, rr, rs, ss, DENS_CUT, nthreads);
}
