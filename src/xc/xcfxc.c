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
static const float DENS_CUT = 1e-8f;
/* floor of one spin density, which the powers of the inverse density still hold in single precision */
static const float SPIN_FLR = 1e-12f;

typedef struct {
    float v, d[NVAR], h[NSEC];
} jet_t;

#define JET static inline __attribute__((always_inline)) jet_t
#define UNROLL _Pragma("unroll")

static const int SEC_ROW[NSEC] = { 0, 0, 0, 1, 1, 2 }, SEC_COL[NSEC] = { 0, 1, 2, 1, 2, 2 };

JET j_const(float v) {
    jet_t r = { v, { 0 }, { 0 } };
    return r;
}

/* variable i of value v, differentiated with respect to v / scale */
JET j_var(float v, int i, float scale) {
    jet_t r = { v, { 0 }, { 0 } };
    r.d[i] = scale;
    return r;
}

/* a x + b y + c */
JET j_lin(float a, jet_t x, float b, jet_t y, float c) {
    jet_t r;
    r.v = a * x.v + b * y.v + c;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = a * x.d[i] + b * y.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = a * x.h[k] + b * y.h[k];
    return r;
}

JET j_scl(float a, jet_t x, float c) {
    jet_t r;
    r.v = a * x.v + c;
    UNROLL for (int i = 0; i < NVAR; i++) r.d[i] = a * x.d[i];
    UNROLL for (int k = 0; k < NSEC; k++) r.h[k] = a * x.h[k];
    return r;
}

JET j_add(jet_t x, jet_t y) { return j_lin(1.0f, x, 1.0f, y, 0.0f); }
JET j_sub(jet_t x, jet_t y) { return j_lin(1.0f, x, -1.0f, y, 0.0f); }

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
JET j_fn(jet_t x, float f, float df, float ddf) {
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
    const float f = 1.0f / x.v;
    return j_fn(x, f, -f * f, 2.0f * f * f * f);
}

JET j_div(jet_t x, jet_t y) { return j_mul(x, j_inv(y)); }

JET j_cbrt(jet_t x) {
    const float f = gdft_cbrt_f(x.v), r = 1.0f / x.v, df = f * r * (1.0f / 3.0f);
    return j_fn(x, f, df, -2.0f / 3.0f * df * r);
}

JET j_sqrt(jet_t x) {
    const float f = sqrtf(x.v), r = 1.0f / x.v, df = 0.5f * f * r;
    return j_fn(x, f, df, -0.5f * df * r);
}

JET j_log1p(jet_t x) {
    const float r = 1.0f / (1.0f + x.v);
    return j_fn(x, gdft_log1p_f(x.v), r, -r * r);
}

JET j_exp(jet_t x) {
    const float e = gdft_exp_f(x.v);
    return j_fn(x, e, e, e);
}

/* exp(x) - 1, by its series near zero where the subtraction loses the leading digits */
JET j_expm1(jet_t x) {
    const int ok = x.v > -0.5f && x.v < 0.5f;
    const float y = ok ? x.v : 0.0f;
    const float ser = y * (1.0f + y * (0.5f + y * (1.0f / 6.0f + y * (1.0f / 24.0f + y * (1.0f / 120.0f + y * (1.0f / 720.0f + y * (1.0f / 5040.0f)))))));
    const float e = gdft_exp_f(x.v);
    return j_fn(x, ok ? ser : e - 1.0f, e, e);
}

JET j_atan(jet_t x) {
    const float r = 1.0f / (1.0f + x.v * x.v);
    return j_fn(x, gdft_atan_f(x.v), r, -2.0f * x.v * r * r);
}

/* derivatives of one point in libxc's polarized order: vrho (a, b), vsigma (aa, ab, bb), v2rho2 (aa, ab, bb),
 * v2rhosigma (a aa, a ab, a bb, b aa, b ab, b bb), v2sigma2 (aa aa, aa ab, aa bb, ab ab, ab bb, bb bb) */
typedef struct {
    float v[2], s[3], rr[3], rs[6], ss[6];
} point_t;

#define PT static inline __attribute__((always_inline)) void

/* derivative i, and second derivative (i, j), of a jet with respect to the unscaled variables of inverse scales inv */
#define D1(e, inv, i) ((e).d[i] * (inv)[i])
#define D2(e, inv, k) ((e).h[k] * (inv)[SEC_ROW[k]] * (inv)[SEC_COL[k]])

/* a term of one spin in (density, sigma of that spin) */
PT put_spin(point_t *o, float wt, int spin, jet_t e, const float *inv) {
    o->v[spin] += wt * D1(e, inv, 0);
    o->s[2 * spin] += wt * D1(e, inv, 1);
    o->rr[2 * spin] += wt * D2(e, inv, 0);
    o->rs[5 * spin] += wt * D2(e, inv, 1);
    o->ss[5 * spin] += wt * D2(e, inv, 3);
}

/* a term in the two spin densities */
PT put_dens(point_t *o, float wt, jet_t e, const float *inv) {
    o->v[0] += wt * D1(e, inv, 0), o->v[1] += wt * D1(e, inv, 1);
    o->rr[0] += wt * D2(e, inv, 0), o->rr[1] += wt * D2(e, inv, 1), o->rr[2] += wt * D2(e, inv, 3);
}

PT slater_pt(point_t *o, float wt, const float *rho) {
    UNROLL for (int s = 0; s < 2; s++) {
        const float inv[NVAR] = { 1.0f / rho[s], 0.0f, 0.0f };
        const jet_t n = j_scl(2.0f, j_var(rho[s], 0, rho[s]), 0.0f);
        const jet_t e = j_scl(0.5f * -0.738558769f, j_mul(n, j_cbrt(n)), 0.0f);
        o->v[s] += wt * D1(e, inv, 0);
        o->rr[2 * s] += wt * D2(e, inv, 0);
    }
}

#define KAPPA 0.804f
#define MU_X 0.2195149727645171f
#define FERMI 3.09366775f /* (3 pi^2)^(1/3) */
#define WIGNER 0.62035048f /* (3 / 4 pi)^(1/3) */

/* PBE exchange by spin scaling: half the unpolarized energy of twice each spin density */
PT pbex_pt(point_t *o, float wt, const float *rho, const float *sigma) {
    UNROLL for (int s = 0; s < 2; s++) {
        const float ds = rho[s], gs = ds * ds, inv_ds = 1.0f / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0f };
        const jet_t n = j_scl(2.0f, j_var(rho[s], 0, ds), 0.0f), g = j_scl(4.0f, j_var(sigma[2 * s], 1, gs), 0.0f);
        const jet_t c = j_cbrt(n), den = j_inv(j_scl(2.0f * FERMI, j_mul(c, n), 0.0f));
        const jet_t s2 = j_mul(g, j_mul(den, den));
        const jet_t f = j_scl(-KAPPA * KAPPA, j_inv(j_scl(MU_X, s2, KAPPA)), 1.0f + KAPPA);
        put_spin(o, wt, s, j_scl(0.5f * -0.738558769f, j_mul(j_mul(c, n), f), 0.0f), inv);
    }
}

/* Perdew-Wang 92 fit of one channel in the Wigner radius r with square root h */
JET pw92_jet(jet_t r, jet_t h, float amp, float alpha, float c1, float c2, float c3, float c4) {
    const jet_t th = j_mul(r, h), r2 = j_mul(r, r);
    jet_t poly = j_lin(2.0f * amp * c1, h, 2.0f * amp * c2, r, 0.0f);
    poly = j_add(poly, j_lin(2.0f * amp * c3, th, 2.0f * amp * c4, r2, 0.0f));
    return j_mul(j_scl(-2.0f * amp * alpha, r, -2.0f * amp), j_log1p(j_inv(poly)));
}

/* spin polarization (a - b) / (a + b), kept inside (-1, 1) where the derivatives of the spin factors diverge */
JET zeta_jet(jet_t a, jet_t b, jet_t inv_n) {
    const jet_t z = j_mul(j_sub(a, b), inv_n);
    const float lim = 1.0f - 1e-6f;
    const int out = z.v > lim || z.v < -lim;
    return j_sel(out, j_const(z.v > 0.0f ? lim : -lim), z);
}

/* PBE correlation in (density a, density b, total sigma) */
PT pbec_pt(point_t *o, float wt, const float *rho, const float *sigma) {
    const float total = sigma[0] + 2.0f * sigma[1] + sigma[2];
    const float ds = rho[0] + rho[1], gs = ds * ds, inv_ds = 1.0f / ds, inv[NVAR] = { inv_ds, inv_ds, inv_ds * inv_ds };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds), g = j_var(total, 2, gs);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), z = zeta_jet(a, b, inv_n);
    const jet_t c = j_cbrt(n), r = j_scl(WIGNER, j_inv(c), 0.0f), h = j_sqrt(r);
    const jet_t e0 = pw92_jet(r, h, 0.0310907f, 0.21370f, 7.5957f, 3.5876f, 1.6382f, 0.49294f);
    const jet_t e1 = pw92_jet(r, h, 0.01554535f, 0.20548f, 14.1189f, 6.1977f, 3.3662f, 0.62517f);
    const jet_t ac = pw92_jet(r, h, 0.0168869f, 0.11125f, 10.357f, 3.6231f, 0.88026f, 0.49671f);
    const jet_t cp = j_cbrt(j_scl(1.0f, z, 1.0f)), cm = j_cbrt(j_scl(-1.0f, z, 1.0f));
    const jet_t f = j_scl(1.0f / 0.519842088f,
        j_lin(1.0f, j_mul(j_scl(1.0f, z, 1.0f), cp), 1.0f, j_mul(j_scl(-1.0f, z, 1.0f), cm), -2.0f),
        0.0f);
    const jet_t z2 = j_mul(z, z), z4 = j_mul(z2, z2);
    jet_t eps = j_sub(e0, j_scl(1.0f / 1.70992088f, j_mul(ac, j_mul(f, j_scl(-1.0f, z4, 1.0f))), 0.0f));
    eps = j_add(eps, j_mul(j_sub(e1, e0), j_mul(f, z4)));
    const jet_t phi = j_scl(0.5f, j_add(j_mul(cp, cp), j_mul(cm, cm)), 0.0f);
    const jet_t ks = j_sqrt(j_scl(4.0f * FERMI / 3.14159265f, c, 0.0f));
    const jet_t den = j_inv(j_scl(2.0f, j_mul(phi, j_mul(ks, n)), 0.0f));
    const jet_t t2 = j_mul(g, j_mul(den, den));
    const jet_t gp = j_scl(0.0310906917f, j_mul(phi, j_mul(phi, phi)), 0.0f);
    /* R = P Q (P + Q) / (P^2 + P Q + Q^2), bounded when both are scaled by the larger */
    const jet_t p = j_scl(2.14612627f, t2, 0.0f), q = j_expm1(j_scl(-1.0f, j_div(eps, gp), 0.0f));
    const int gt = p.v > q.v;
    const jet_t hi = j_sel(gt, p, q), lo = j_sel(gt, q, p), t = j_div(lo, hi);
    const jet_t rat = j_div(j_mul(lo, j_scl(1.0f, t, 1.0f)), j_lin(1.0f, t, 1.0f, j_mul(t, t), 1.0f));
    const jet_t e = j_mul(n, j_add(eps, j_mul(gp, j_log1p(rat))));
    put_dens(o, wt, e, inv);
    /* the total sigma is aa + 2 ab + bb */
    static const float MIX[3] = { 1.0f, 2.0f, 1.0f };
    UNROLL for (int i = 0; i < 3; i++) {
        o->s[i] += wt * MIX[i] * D1(e, inv, 2);
        o->rs[i] += wt * MIX[i] * D2(e, inv, 2);
        o->rs[3 + i] += wt * MIX[i] * D2(e, inv, 4);
    }
    static const float PAIR[6] = { 1.0f, 2.0f, 1.0f, 4.0f, 2.0f, 1.0f };
    UNROLL for (int k = 0; k < 6; k++) o->ss[k] += wt * PAIR[k] * D2(e, inv, 5);
}

/* x asinh x as a function of X = x^2, by its series where the closed forms cancel */
JET xasinh_jet(jet_t x) {
    const float X = x.v > 0.0f ? x.v : 0.0f;
    const int low = X < 0.08f;
    const float Y = low ? 1.0f : X, y = sqrtf(Y), q = sqrtf(1.0f + Y), ash = gdft_log1p_f(y + Y / (1.0f + q));
    const float S = low ? X : 0.0f;
    const float f0 = S * (1.0f + S * (-1.0f / 6.0f + S * (3.0f / 40.0f + S * (-5.0f / 112.0f + S * (35.0f / 1152.0f)))));
    const float f1 = 1.0f + S * (-1.0f / 3.0f + S * (9.0f / 40.0f + S * (-5.0f / 28.0f + S * (175.0f / 1152.0f))));
    const float f2 = -1.0f / 3.0f + S * (9.0f / 20.0f + S * (-15.0f / 28.0f + S * (175.0f / 288.0f)));
    const float inv_y = 1.0f / y, inv_q = 1.0f / q, inv_Y = inv_y * inv_y;
    const float ash_iy = ash * inv_y;
    const float g0 = y * ash, g1 = 0.5f * (ash_iy + inv_q);
    const float g2 = 0.25f * (inv_Y * (inv_q - ash_iy) - inv_q * inv_q * inv_q);
    return j_fn(x, low ? f0 : g0, low ? f1 : g1, low ? f2 : g2);
}

/* Becke 88 exchange of one spin, local part included */
PT b88_pt(point_t *o, float wt, const float *rho, const float *sigma) {
    const float beta = 0.0042f, lda = 0.9305257364f;
    UNROLL for (int s = 0; s < 2; s++) {
        const float ds = rho[s], gs = ds * ds, inv_ds = 1.0f / ds, inv[NVAR] = { inv_ds, inv_ds * inv_ds, 0.0f };
        const jet_t n = j_var(rho[s], 0, ds), g = j_var(sigma[2 * s], 1, gs);
        const jet_t r43 = j_mul(n, j_cbrt(n)), rinv = j_inv(r43), X = j_mul(g, j_mul(rinv, rinv));
        const jet_t enh = j_mul(X, j_inv(j_scl(6.0f * beta, xasinh_jet(X), 1.0f)));
        put_spin(o, wt, s, j_mul(r43, j_scl(-beta, enh, -lda)), inv);
    }
}

/* one Vosko-Wilk-Nusair fit in x = sqrt(rs) with precomputed x2 = x*x and inv_x2 = 1/x^2 */
JET vwn_jet(jet_t x, jet_t x2, jet_t inv_x2, float amp, float b, float c, float x0) {
    const float q = sqrtf(4.0f * c - b * b), inv_q = 1.0f / q, x00 = x0 * x0 + b * x0 + c, mx = b * x0 / x00;
    const jet_t xx = j_add(x2, j_scl(b, x, c)), ix = j_inv(xx);
    const jet_t at = j_atan(j_scl(q, j_inv(j_scl(2.0f, x, b)), 0.0f));
    const jet_t l0 = j_scl(-1.0f, j_log1p(j_mul(j_scl(b, x, c), inv_x2)), 0.0f);
    const jet_t l1 = j_log1p(j_mul(j_scl(-(b + 2.0f * x0), x, x0 * x0 - c), ix));
    const jet_t main = j_add(l0, j_scl(2.0f * b * inv_q, at, 0.0f));
    const jet_t shift = j_add(l1, j_scl(2.0f * (b + 2.0f * x0) * inv_q, at, 0.0f));
    return j_scl(amp, j_lin(1.0f, main, -mx, shift, 0.0f), 0.0f);
}

/* the random-phase fit of Vosko, Wilk and Nusair, interpolated between the para- and ferromagnetic limits */
PT vwnrpa_pt(point_t *o, float wt, const float *rho) {
    const float ds = rho[0] + rho[1], inv_ds = 1.0f / ds, inv[NVAR] = { inv_ds, inv_ds, 0.0f };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), z = zeta_jet(a, b, inv_n);
    const jet_t x2 = j_scl(WIGNER, j_inv(j_cbrt(n)), 0.0f), x = j_sqrt(x2), inv_x2 = j_inv(x2);
    const jet_t para = vwn_jet(x, x2, inv_x2, 0.0310907f, 13.0720f, 42.7198f, -0.409286f);
    const jet_t ferro = vwn_jet(x, x2, inv_x2, 0.01554535f, 20.1231f, 101.578f, -0.743294f);
    const jet_t up = j_scl(1.0f, z, 1.0f), dn = j_scl(-1.0f, z, 1.0f);
    const jet_t f = j_scl(1.0f / 0.519842088f,
        j_lin(1.0f, j_mul(up, j_cbrt(up)), 1.0f, j_mul(dn, j_cbrt(dn)), -2.0f), 0.0f);
    put_dens(o, wt, j_mul(n, j_add(para, j_mul(f, j_sub(ferro, para)))), inv);
}

/* Lee-Yang-Parr correlation: linear in the three sigmas, so only the density dependence needs jets */
PT lyp_pt(point_t *o, float wt, const float *rho, const float *sigma) {
    const float A = 0.04918f, B = 0.132f, C = 0.2533f, D = 0.349f, CF = 2.871234f, TWO113 = 12.699208f;
    const float ds = rho[0] + rho[1], inv_ds = 1.0f / ds, inv[NVAR] = { inv_ds, inv_ds, 0.0f };
    const jet_t a = j_var(rho[0], 0, ds), b = j_var(rho[1], 1, ds);
    const jet_t n = j_add(a, b), inv_n = j_inv(n), ta = j_mul(a, inv_n), tb = j_mul(b, inv_n), tt = j_mul(ta, tb);
    const jet_t r = j_inv(j_cbrt(n)), q = j_inv(j_scl(D, r, 1.0f));
    /* omega rho^2 = exp(-c r) q r^5 */
    const jet_t r2 = j_mul(r, r), r5 = j_mul(r, j_mul(r2, r2));
    const jet_t w = j_mul(j_exp(j_scl(-C, r, 0.0f)), j_mul(q, r5));
    const jet_t delta = j_add(j_scl(C, r, 0.0f), j_scl(D, j_mul(r, q), 0.0f));
    const jet_t ca = j_cbrt(a), cb = j_cbrt(b);
    const jet_t a83 = j_mul(j_mul(a, a), j_mul(ca, ca)), b83 = j_mul(j_mul(b, b), j_mul(cb, cb));
    jet_t e0 = j_scl(-4.0f * A, j_mul(q, j_mul(tt, n)), 0.0f);
    e0 = j_add(e0, j_scl(-A * B * TWO113 * CF, j_mul(w, j_mul(tt, j_add(a83, b83))), 0.0f));
    const jet_t base = j_scl(-1.0f / 3.0f, delta, 1.0f / 9.0f), slope = j_scl(-1.0f / 9.0f, delta, 11.0f / 9.0f);
    const jet_t scale = j_scl(-A * B, w, 0.0f);
    jet_t coef[3];
    coef[0] = j_mul(scale, j_sub(j_mul(tt, j_add(base, j_mul(slope, ta))), j_mul(tb, tb)));
    coef[1] = j_mul(scale, j_add(j_mul(tt, j_scl(-7.0f / 9.0f, delta, 47.0f / 9.0f)), j_const(-4.0f / 3.0f)));
    coef[2] = j_mul(scale, j_sub(j_mul(tt, j_add(base, j_mul(slope, tb))), j_mul(ta, ta)));
    jet_t e = e0;
    UNROLL for (int k = 0; k < 3; k++) e = j_lin(1.0f, e, sigma[k], coef[k], 0.0f);
    put_dens(o, wt, e, inv);
    UNROLL for (int k = 0; k < 3; k++) {
        o->s[k] += wt * coef[k].v;
        o->rs[k] += wt * D1(coef[k], inv, 0);
        o->rs[3 + k] += wt * D1(coef[k], inv, 1);
    }
}

typedef struct {
    const float *rho, *sigma;
    float *v0, *h0, *rr, *rs, *ss;
    int64_t stride;
} fxc_t;

PT store(float *out, float val, int keep) { *out += keep && fabsf(val) <= 3.4e38f ? val : 0.0f; }

/* clang's cost model rejects the large point loops that run four times faster vectorized, so the width is stated */
#define PRAGMA(x) _Pragma(#x)
#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
#define POINT_SIMD
#elif defined(__clang__) && defined(__AVX512F__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(16) interleave_count(1))
#elif defined(__clang__) && defined(__AVX__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(8) interleave_count(1))
#elif defined(__clang__)
#define POINT_SIMD PRAGMA(clang loop vectorize(enable) vectorize_width(4) interleave_count(1))
#else
#define POINT_SIMD PRAGMA(omp simd)
#endif

/* one functional over points [first, last), adding into the arrays; each case instantiates the point loop */
#define FXC_LOOP(BODY)                                                                                         \
    {                                                                                                          \
        const int64_t st = io->stride;                                                                         \
        const float *restrict da_in = io->rho, *restrict db_in = io->rho + st, *restrict aa_in = io->sigma;    \
        const float *restrict ab_in = io->sigma + st, *restrict bb_in = io->sigma + 2 * st;                    \
        float *restrict v0 = io->v0, *restrict h0 = io->h0, *restrict rr = io->rr, *restrict rs = io->rs;      \
        float *restrict ss = io->ss;                                                                           \
        POINT_SIMD for (int64_t p = first; p < last; p++) {                                                    \
            const float da = da_in[p], db = db_in[p];                                                          \
            const int keep = da + db >= DENS_CUT;                                                              \
            const float rho[2] = { keep && da > SPIN_FLR ? da : (keep ? SPIN_FLR : 1.0f),                      \
                keep && db > SPIN_FLR ? db : (keep ? SPIN_FLR : 1.0f) };                                       \
            const float sigma[3] = { keep ? aa_in[p] : 0.0f, keep ? ab_in[p] : 0.0f, keep ? bb_in[p] : 0.0f }; \
            point_t o = { { 0 }, { 0 }, { 0 }, { 0 }, { 0 } };                                                 \
            BODY;                                                                                              \
            UNROLL for (int c = 0; c < 2; c++) store(v0 + c * st + p, o.v[c], keep);                           \
            UNROLL for (int c = 0; c < 3; c++) store(h0 + c * st + p, o.s[c], keep);                           \
            UNROLL for (int c = 0; c < 3; c++) store(rr + c * st + p, o.rr[c], keep);                          \
            UNROLL for (int c = 0; c < 6; c++) store(rs + c * st + p, o.rs[c], keep);                          \
            UNROLL for (int c = 0; c < 6; c++) store(ss + c * st + p, o.ss[c], keep);                          \
        }                                                                                                      \
    }

static void slater_run(const fxc_t *io, float wt, int64_t first, int64_t last) {
    FXC_LOOP(slater_pt(&o, wt, rho); (void)sigma)
}
static void pbex_run(const fxc_t *io, float wt, int64_t first, int64_t last) {
    FXC_LOOP(pbex_pt(&o, wt, rho, sigma))
}
static void pbec_run(const fxc_t *io, float wt, int64_t first, int64_t last) {
    FXC_LOOP(pbec_pt(&o, wt, rho, sigma))
}
/* B3LYP without its exact exchange, in two loops so that each stays within the registers */
static void b3lyp_run(const fxc_t *io, float wt, int64_t first, int64_t last) {
    FXC_LOOP(slater_pt(&o, 0.08f * wt, rho); b88_pt(&o, 0.72f * wt, rho, sigma))
    FXC_LOOP(vwnrpa_pt(&o, 0.19f * wt, rho); lyp_pt(&o, 0.81f * wt, rho, sigma))
}

int gdft_xc_fxc(int kind, float wt, int64_t np, const float *restrict rho, const float *restrict sigma, int64_t stride, float *restrict v0,
    float *restrict h0, float *restrict rr, float *restrict rs, float *restrict ss, int nthreads) {
    void (*run)(const fxc_t *, float, int64_t, int64_t) = kind == GDFT_XC_SLATER ? slater_run
        : kind == GDFT_XC_PBE_X                                                  ? pbex_run
        : kind == GDFT_XC_PBE_C                                                  ? pbec_run
        : kind == GDFT_XC_B3LYP                                                  ? b3lyp_run
                                                                                 : NULL;
    if (!run)
        return -1;
    GDFT_SPAN_FN("xc");
    const fxc_t io = { rho, sigma, v0, h0, rr, rs, ss, stride };
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("xc");
#pragma omp for schedule(static) nowait
        for (int64_t first = 0; first < np; first += FXC_CHUNK)
            run(&io, wt, first, first + FXC_CHUNK < np ? first + FXC_CHUNK : np);
    }
    return 0;
}
