#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

enum { WIDTH = 64 }; /* points per batch */

/* Multiply the two cell products of one atom pair over a batch and return their largest values. The call with a
 * literal niter lets the step-function iteration unroll, without which the point loop stays scalar. */
__attribute__((always_inline)) static inline void bpair(const double *restrict ra, const double *restrict rb,
    double *restrict ca, double *restrict cb, double inv,
    double adjust, const int64_t niter, double *ta,
    double *tb) {
    double ma = 0.0, mb = 0.0;
    GDFT_SIMD_GCC(omp simd reduction(max : ma, mb))
    for (int p = 0; p < WIDTH; p++) {
        const double confocal = (ra[p] - rb[p]) * inv;
        double m = confocal + adjust * (1.0 - confocal * confocal);
#pragma GCC unroll 3
        for (int64_t it = 0; it < niter; it++)
            m = m * (1.5 - 0.5 * m * m);
        ca[p] *= 0.5 - 0.5 * m;
        cb[p] *= 0.5 + 0.5 * m;
        ma = ca[p] > ma ? ca[p] : ma;
        mb = cb[p] > mb ? cb[p] : mb;
    }
    *ta = ma, *tb = mb;
}

/* Becke partition weight of every point (3 point components, atoms (natom, 3)). */
void gdft_becke(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *dist = fscr(0, natom * WIDTH);
        double *cell = fscr(1, natom * WIDTH);
        double *top = fscr(2, natom); /* largest cell product of each atom over the batch */
        const gdft_mark am_b = gdft_arena_mark();
        int64_t *act = gdft_take((size_t)natom * sizeof(int64_t));
        uint8_t *is_act = gdft_take((size_t)natom * sizeof(uint8_t));
#pragma omp for schedule(guided)
        for (int64_t bat = 0; bat < (npt + WIDTH - 1) / WIDTH; bat++) {
            const int64_t start = bat * WIDTH, np = npt - start < WIDTH ? npt - start : WIDTH;
            double px[WIDTH], py[WIDTH], pz[WIDTH];
            const int64_t own0 = own[start];
            int same_own = 1;
            for (int64_t p = 1; p < np; p++)
                if (own[start + p] != own0) {
                    same_own = 0;
                    break;
                }
            for (int64_t p = 0; p < WIDTH; p++) {
                const int64_t q = start + (p < np ? p : 0);
                px[p] = pts[3 * q], py[p] = pts[3 * q + 1], pz[p] = pts[3 * q + 2];
            }
            for (int64_t a = 0; a < natom; a++) {
                double *restrict r = dist + a * WIDTH, *restrict c = cell + a * WIDTH;
                const double ax = atoms[3 * a], ay = atoms[3 * a + 1], az = atoms[3 * a + 2];
#pragma omp simd
                for (int p = 0; p < WIDTH; p++) {
                    const double dx = px[p] - ax, dy = py[p] - ay, dz = pz[p] - az;
                    r[p] = sqrt(dx * dx + dy * dy + dz * dz);
                    c[p] = 1.0;
                }
                top[a] = 1.0;
            }
            /* Pair the nearest atom against all others first so distant atoms collapse immediately. */
            int64_t seed = 0;
            double best_r = dist[0];
            for (int64_t a = 1; a < natom; a++)
                if (dist[a * WIDTH] < best_r) {
                    best_r = dist[a * WIDTH];
                    seed = a;
                }
            for (int64_t b = 0; b < natom; b++) {
                if (b == seed)
                    continue;
                const double inv = inv_dist[seed * natom + b], adjust = adj[seed * natom + b];
                const double *restrict ra = dist + seed * WIDTH, *restrict rb = dist + b * WIDTH;
                double *restrict ca = cell + seed * WIDTH, *restrict cb = cell + b * WIDTH;
                if (niter == 3)
                    bpair(ra, rb, ca, cb, inv, adjust, 3, &top[seed], &top[b]);
                else
                    bpair(ra, rb, ca, cb, inv, adjust, niter, &top[seed], &top[b]);
            }
            /* Compact active atoms after seed pass: only O(1) neighbors survive */
            int64_t nact = 0;
            const double cut_base = same_own ? 1e-10 : 0.0;
            for (int64_t a = 0; a < natom; a++) {
                const int keep = (a != seed) && ((same_own && a == own0) || top[a] > cut_base);
                is_act[a] = (uint8_t)keep;
                if (keep)
                    act[nact++] = a;
            }
            for (int64_t ia = 0; ia < nact; ia++) {
                const int64_t a = act[ia];
                const double cut_a = (same_own && a != own0) ? 1e-10 : 0.0;
                if (top[a] <= cut_a)
                    continue;
                for (int64_t ib = 0; ib < ia; ib++) {
                    const int64_t b = act[ib];
                    const double cut = (same_own && a != own0 && b != own0) ? 1e-10 : 0.0;
                    if (top[a] <= cut && top[b] <= cut)
                        continue;
                    const double inv = inv_dist[a * natom + b], adjust = adj[a * natom + b];
                    const double *restrict ra = dist + a * WIDTH, *restrict rb = dist + b * WIDTH;
                    double *restrict ca = cell + a * WIDTH, *restrict cb = cell + b * WIDTH;
                    if (niter == 3)
                        bpair(ra, rb, ca, cb, inv, adjust, 3, &top[a], &top[b]);
                    else
                        bpair(ra, rb, ca, cb, inv, adjust, niter, &top[a], &top[b]);
                }
                for (int64_t b = 0; b < natom; b++) {
                    if (b == seed || is_act[b])
                        continue;
                    const double cut = (same_own && a != own0 && b != own0) ? 1e-10 : 0.0;
                    if (top[a] <= cut)
                        break;
                    const double inv = inv_dist[a * natom + b], adjust = adj[a * natom + b];
                    const double *restrict ra = dist + a * WIDTH, *restrict rb = dist + b * WIDTH;
                    double *restrict ca = cell + a * WIDTH, *restrict cb = cell + b * WIDTH;
                    if (niter == 3)
                        bpair(ra, rb, ca, cb, inv, adjust, 3, &top[a], &top[b]);
                    else
                        bpair(ra, rb, ca, cb, inv, adjust, niter, &top[a], &top[b]);
                }
            }
            for (int64_t p = 0; p < np; p++) {
                double tot = cell[seed * WIDTH + p];
                for (int64_t ia = 0; ia < nact; ia++)
                    tot += cell[act[ia] * WIDTH + p];
                out[start + p] = tot > 0.0 ? cell[own[start + p] * WIDTH + p] / tot : 0.0;
            }
        }
        gdft_arena_free(am_b);
    }
}

/* Scalar Becke step polynomial f_k(nu) and its 1st/2nd derivatives with respect to nu. */
static inline void becke_poly(double nu, int64_t niter, double *fk, double *dfk, double *d2fk) {
    double f = nu, df = 1.0, d2f = 0.0;
    for (int64_t it = 0; it < niter; it++) {
        const double one_m_f2 = 1.0 - f * f;
        const double nf = 0.5 * f * (3.0 - f * f);
        const double ndf = 1.5 * one_m_f2 * df;
        const double nd2f = 1.5 * one_m_f2 * d2f - 3.0 * f * df * df;
        f = nf, df = ndf, d2f = nd2f;
    }
    *fk = f, *dfk = df, *d2fk = d2f;
}

/* Double-precision Becke step polynomial for 2nd weight derivatives (avoids float32 1/s^2 cancellation). */
static inline void becke_poly_d(double nu, int64_t niter, double *fk, double *dfk, double *d2fk) {
    double f = nu, df = 1.0, d2f = 0.0;
    for (int64_t it = 0; it < niter; it++) {
        const double one_m_f2 = 1.0 - f * f;
        const double nf = 0.5 * f * (3.0 - f * f);
        const double ndf = 1.5 * one_m_f2 * df;
        const double nd2f = 1.5 * one_m_f2 * d2f - 3.0 * f * df * df;
        f = nf, df = ndf, d2f = nd2f;
    }
    *fk = f, *dfk = df, *d2fk = d2f;
}

static const double _BECKE_R_CUT = 1e-12;
static const double _BECKE_S_CUT = 1e-15;
static const double _BECKE_W_CUT = 1e-14;

static inline int64_t becke_add_act(int64_t atom, int64_t *pos, int64_t *act_g, int64_t *nact_g) {
    int64_t idx = pos[atom];
    if (idx < 0) {
        idx = (*nact_g)++;
        pos[atom] = idx;
        act_g[idx] = atom;
    }
    return idx;
}

/* Compute compact dW_p / dR_{C,a} on active atoms act_g[0..nact_g-1] for one grid point p. */
/* Double-precision Becke weight 1st derivative per point (avoids 1/(1-f) float32 cancellation near cell walls). */
static int64_t becke_pt_d1_compact(const double pt[3], int64_t I, double rad_w, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter,
    double *r, double *u, double *P, int64_t *act, uint8_t *is_act, int64_t *pos, int64_t *act_g,
    double *G, double *gmean, double *dw_c) {
    if (natom <= 1 || rad_w == 0.0)
        return 0;
    const double r_cut = (double)_BECKE_R_CUT, s_cut = (double)_BECKE_S_CUT, w_cut = (double)_BECKE_W_CUT;
    int64_t seed = 0;
    double best_r = 1e30;
    for (int64_t a = 0; a < natom; a++) {
        const double dx = (double)pt[0] - (double)atoms[3 * a];
        const double dy = (double)pt[1] - (double)atoms[3 * a + 1];
        const double dz = (double)pt[2] - (double)atoms[3 * a + 2];
        const double ra = sqrt(dx * dx + dy * dy + dz * dz);
        r[a] = ra;
        if (ra < best_r) {
            best_r = ra;
            seed = a;
        }
        if (ra > r_cut) {
            const double inv_r = 1.0 / ra;
            u[3 * a] = dx * inv_r, u[3 * a + 1] = dy * inv_r, u[3 * a + 2] = dz * inv_r;
        } else {
            u[3 * a] = u[3 * a + 1] = u[3 * a + 2] = 0.0;
        }
        P[a] = 1.0;
    }
    for (int64_t b = 0; b < natom; b++) {
        if (b == seed)
            continue;
        const double inv_R = (double)inv_dist[seed * natom + b];
        if (inv_R == 0.0)
            continue;
        const double mu = (r[seed] - r[b]) * inv_R;
        const double nu = mu + (double)adj[seed * natom + b] * (1.0 - mu * mu);
        double fk, dfk, d2fk;
        becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
        P[seed] *= 0.5 * (1.0 - fk);
        P[b] *= 0.5 * (1.0 + fk);
    }
    int64_t nact = 0;
    const double p_cut = 1e-30;
    for (int64_t a = 0; a < natom; a++) {
        const int keep = (a != seed) && (P[a] > p_cut);
        is_act[a] = (uint8_t)keep;
        if (keep)
            act[nact++] = a;
    }
    for (int64_t ia = 0; ia < nact; ia++) {
        const int64_t a = act[ia];
        if (P[a] <= p_cut)
            continue;
        for (int64_t ib = 0; ib < ia; ib++) {
            const int64_t b = act[ib];
            if (P[a] <= p_cut && P[b] <= p_cut)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
            P[b] *= 0.5 * (1.0 + fk);
        }
        for (int64_t b = 0; b < natom; b++) {
            if (b == seed || is_act[b])
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
        }
    }
    double Z = 0.0;
    for (int64_t a = 0; a < natom; a++)
        Z += P[a];
    if (Z <= 0.0)
        return 0;
    const double inv_Z = 1.0 / Z;
    const double WI = P[I] * inv_Z;
    if (WI <= w_cut)
        return 0;
    int64_t nact_w = 0, nact_g = 0;
    for (int64_t a = 0; a < natom; a++) {
        if (P[a] * inv_Z <= w_cut)
            continue;
        act[nact_w++] = a;
        becke_add_act(a, pos, act_g, &nact_g);
        for (int64_t b = 0; b < natom; b++) {
            if (b == a)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            if (0.5 * (1.0 - fk) > s_cut && dfk != 0.0)
                becke_add_act(b, pos, act_g, &nact_g);
        }
    }
    const int64_t mx = 3 * nact_g;
    memset(gmean, 0, (size_t)mx * sizeof(double));
    double *GI = G;
    memset(GI, 0, (size_t)mx * sizeof(double));
    for (int64_t ia = 0; ia < nact_w; ia++) {
        const int64_t a = act[ia];
        const double Wa = P[a] * inv_Z;
        const int64_t ua = pos[a];
        double *Ga = (a == I) ? GI : (G + mx);
        if (a != I)
            memset(Ga, 0, (size_t)mx * sizeof(double));
        for (int64_t ib = 0; ib < nact_g; ib++) {
            const int64_t b = act_g[ib];
            if (b == a)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = (double)adj[a * natom + b];
            const double nu = mu + aab * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            const double one_m_f = 1.0 - fk;
            if (0.5 * one_m_f <= s_cut || dfk == 0.0)
                continue;
            const double dt_dnu = -dfk / one_m_f;
            const double g_ab = dt_dnu * (1.0 - 2.0 * aab * mu);
            const double ex = ((double)atoms[3 * a] - (double)atoms[3 * b]) * inv_R;
            const double ey = ((double)atoms[3 * a + 1] - (double)atoms[3 * b + 1]) * inv_R;
            const double ez = ((double)atoms[3 * a + 2] - (double)atoms[3 * b + 2]) * inv_R;
            const double dmu_a[3] = { (-u[3 * a] - mu * ex) * inv_R, (-u[3 * a + 1] - mu * ey) * inv_R, (-u[3 * a + 2] - mu * ez) * inv_R };
            const double dmu_b[3] = { (u[3 * b] + mu * ex) * inv_R, (u[3 * b + 1] + mu * ey) * inv_R, (u[3 * b + 2] + mu * ez) * inv_R };
            for (int x = 0; x < 3; x++) {
                Ga[3 * ua + x] += g_ab * dmu_a[x];
                Ga[3 * ib + x] += g_ab * dmu_b[x];
            }
        }
        for (int64_t c = 0; c < mx; c++)
            gmean[c] += Wa * Ga[c];
    }
    const double w_tot = (double)rad_w * WI;
    for (int64_t c = 0; c < mx; c++)
        dw_c[c] = (double)(w_tot * (GI[c] - gmean[c]));
    for (int64_t u_i = 0; u_i < nact_g; u_i++)
        pos[act_g[u_i]] = -1;
    return nact_g;
}

void gdft_becke_pts_d1(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter, double *dw) {
    const int64_t nx = 3 * natom;
    memset(dw, 0, (size_t)(nx * npt) * sizeof(double));
    if (natom <= 1 || npt <= 0)
        return;
    const gdft_mark am = gdft_arena_mark();
    double *r = gdft_take((size_t)natom * sizeof(double));
    double *u = gdft_take((size_t)nx * sizeof(double));
    double *P = gdft_take((size_t)natom * sizeof(double));
    int64_t *act = gdft_take((size_t)natom * sizeof(int64_t));
    uint8_t *is_act = gdft_take((size_t)natom * sizeof(uint8_t));
    int64_t *pos = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *act_g = gdft_take((size_t)natom * sizeof(int64_t));
    double *G = gdft_take((size_t)(2 * nx) * sizeof(double));
    double *gmean = gdft_take((size_t)nx * sizeof(double));
    double *dw_c = gdft_take((size_t)nx * sizeof(double));
    for (int64_t a = 0; a < natom; a++)
        pos[a] = -1;
    for (int64_t p = 0; p < npt; p++) {
        const int64_t nact_g = becke_pt_d1_compact(pts + 3 * p, own[p], rad_wts[p], atoms, natom, inv_dist, adj,
            niter, r, u, P, act, is_act, pos, act_g, G, gmean, dw_c);
        for (int64_t ui = 0; ui < nact_g; ui++) {
            const int64_t A = act_g[ui];
            dw[(3 * A + 0) * npt + p] = dw_c[3 * ui + 0];
            dw[(3 * A + 1) * npt + p] = dw_c[3 * ui + 1];
            dw[(3 * A + 2) * npt + p] = dw_c[3 * ui + 2];
        }
    }
    gdft_arena_free(am);
}

void gdft_becke_grad(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter,
    const double *vals, double *grad, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    if (natom <= 1 || npt <= 0)
        return;
    const int64_t nx = 3 * natom;
    const int nth = nthreads > 1 ? (int)nthreads : 1;
    const size_t g_stride = ((size_t)nx + 7u) & ~(size_t)7u;
    const gdft_mark gmark = gdft_arena_mark();
    double *g_parts = gdft_take_zeros((size_t)nth * g_stride * sizeof(double));
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        const gdft_mark am = gdft_arena_mark();
        double *r = gdft_take((size_t)natom * sizeof(double));
        double *u = gdft_take((size_t)nx * sizeof(double));
        double *P = gdft_take((size_t)natom * sizeof(double));
        int64_t *act = gdft_take((size_t)natom * sizeof(int64_t));
        uint8_t *is_act = gdft_take((size_t)natom * sizeof(uint8_t));
        int64_t *pos = gdft_take((size_t)natom * sizeof(int64_t));
        int64_t *act_g = gdft_take((size_t)natom * sizeof(int64_t));
        double *G = gdft_take((size_t)(2 * nx) * sizeof(double));
        double *gmean = gdft_take((size_t)nx * sizeof(double));
        double *dw_c = gdft_take((size_t)nx * sizeof(double));
        for (int64_t a = 0; a < natom; a++)
            pos[a] = -1;
        double *g_loc = g_parts + (size_t)gdft_tid() * g_stride;
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t p = 0; p < npt; p++) {
            const double val = vals[p];
            if (val == 0.0)
                continue;
            const int64_t nact_g = becke_pt_d1_compact(pts + 3 * p, own[p], rad_wts[p], atoms, natom, inv_dist, adj,
                niter, r, u, P, act, is_act, pos, act_g, G, gmean, dw_c);
            const double vd = (double)val;
            for (int64_t ui = 0; ui < nact_g; ui++) {
                const int64_t A = act_g[ui];
                g_loc[3 * A + 0] += (double)dw_c[3 * ui + 0] * vd;
                g_loc[3 * A + 1] += (double)dw_c[3 * ui + 1] * vd;
                g_loc[3 * A + 2] += (double)dw_c[3 * ui + 2] * vd;
            }
        }
        gdft_arena_free(am);
    }
    for (int t = 0; t < nth; t++) {
        const double *g_loc = g_parts + (size_t)t * g_stride;
        for (int64_t c = 0; c < nx; c++)
            grad[c] += g_loc[c];
    }
    gdft_arena_free(gmark);
}

/* Accumulate d^2 W_p / (dR_{C,a} dR_{D,b}) * val into h_loc (nx, nx) in double precision (avoids 1/s^2 cancellation). */
static void becke_pt_d2(const double pt[3], int64_t I, double rad_w, double val, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter,
    double *r, double *u, double *P, int64_t *act, uint8_t *is_act, int64_t *pos, int64_t *act_g,
    double *G_all, double *gmean, double *H_acc, double *h_loc) {
    const int64_t nx = 3 * natom;
    if (natom <= 1 || rad_w == 0.0 || val == 0.0)
        return;
    const double r_cut = (double)_BECKE_R_CUT, s_cut = (double)_BECKE_S_CUT, w_cut = (double)_BECKE_W_CUT;
    int64_t seed = 0;
    double best_r = 1e30;
    for (int64_t a = 0; a < natom; a++) {
        const double dx = (double)pt[0] - (double)atoms[3 * a];
        const double dy = (double)pt[1] - (double)atoms[3 * a + 1];
        const double dz = (double)pt[2] - (double)atoms[3 * a + 2];
        const double ra = sqrt(dx * dx + dy * dy + dz * dz);
        r[a] = ra;
        if (ra < best_r) {
            best_r = ra;
            seed = a;
        }
        if (ra > r_cut) {
            const double inv_r = 1.0 / ra;
            u[3 * a] = dx * inv_r, u[3 * a + 1] = dy * inv_r, u[3 * a + 2] = dz * inv_r;
        } else {
            u[3 * a] = u[3 * a + 1] = u[3 * a + 2] = 0.0;
        }
        P[a] = 1.0;
    }
    for (int64_t b = 0; b < natom; b++) {
        if (b == seed)
            continue;
        const double inv_R = (double)inv_dist[seed * natom + b];
        if (inv_R == 0.0)
            continue;
        const double mu = (r[seed] - r[b]) * inv_R;
        const double nu = mu + (double)adj[seed * natom + b] * (1.0 - mu * mu);
        double fk, dfk, d2fk;
        becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
        P[seed] *= 0.5 * (1.0 - fk);
        P[b] *= 0.5 * (1.0 + fk);
    }
    int64_t nact = 0;
    const double p_cut = 1e-30;
    for (int64_t a = 0; a < natom; a++) {
        const int keep = (a != seed) && (P[a] > p_cut);
        is_act[a] = (uint8_t)keep;
        if (keep)
            act[nact++] = a;
    }
    for (int64_t ia = 0; ia < nact; ia++) {
        const int64_t a = act[ia];
        if (P[a] <= p_cut)
            continue;
        for (int64_t ib = 0; ib < ia; ib++) {
            const int64_t b = act[ib];
            if (P[a] <= p_cut && P[b] <= p_cut)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
            P[b] *= 0.5 * (1.0 + fk);
        }
        for (int64_t b = 0; b < natom; b++) {
            if (b == seed || is_act[b])
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
        }
    }
    double Z = 0.0;
    for (int64_t a = 0; a < natom; a++)
        Z += P[a];
    if (Z <= 0.0)
        return;
    const double inv_Z = 1.0 / Z;
    const double WI = P[I] * inv_Z;
    if (WI <= w_cut)
        return;
    /* Collect compact active atom list act_g[0..nact_g-1] (nact_g = O(1)) */
    int64_t nact_w = 0;
    int64_t nact_g = 0;
    for (int64_t a = 0; a < natom; a++) {
        if (P[a] * inv_Z <= w_cut)
            continue;
        act[nact_w++] = a;
        becke_add_act(a, pos, act_g, &nact_g);
        for (int64_t b = 0; b < natom; b++) {
            if (b == a)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double nu = mu + (double)adj[a * natom + b] * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            if (0.5 * (1.0 - fk) > s_cut && (dfk != 0.0 || d2fk != 0.0))
                becke_add_act(b, pos, act_g, &nact_g);
        }
    }
    const int64_t mx = 3 * nact_g;
    /* H_acc holds (H_I - sum_A W_A H_A) - sum_A W_A G_A G_A^T, compact shape (mx, mx) */
    memset(gmean, 0, (size_t)mx * sizeof(double));
    memset(H_acc, 0, (size_t)(mx * mx) * sizeof(double));
    double *GI = G_all;
    memset(GI, 0, (size_t)mx * sizeof(double));
    for (int64_t ia = 0; ia < nact_w; ia++) {
        const int64_t a = act[ia];
        const double Wa = P[a] * inv_Z;
        const int64_t ua = pos[a];
        double *Ga = (a == I) ? GI : (G_all + mx);
        if (a != I)
            memset(Ga, 0, (size_t)mx * sizeof(double));
        const double h_wt = (a == I ? 1.0 : 0.0) - Wa;
        const double inv_ra = r[a] > r_cut ? 1.0 / r[a] : 0.0;
        for (int64_t ib = 0; ib < nact_g; ib++) {
            const int64_t b = act_g[ib];
            if (b == a)
                continue;
            const double inv_R = (double)inv_dist[a * natom + b];
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = (double)adj[a * natom + b];
            const double nu = mu + aab * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            const double one_m_f = 1.0 - fk;
            if (0.5 * one_m_f <= s_cut || (dfk == 0.0 && d2fk == 0.0))
                continue;
            const double dt_dnu = -dfk / one_m_f;
            const double d2t_dnu2 = -d2fk / one_m_f - dt_dnu * dt_dnu;
            const double dnu = 1.0 - 2.0 * aab * mu;
            const double g_ab = dt_dnu * dnu;
            const double h_ab = d2t_dnu2 * dnu * dnu - 2.0 * aab * dt_dnu;
            const double e[3] = {
                ((double)atoms[3 * a] - (double)atoms[3 * b]) * inv_R,
                ((double)atoms[3 * a + 1] - (double)atoms[3 * b + 1]) * inv_R,
                ((double)atoms[3 * a + 2] - (double)atoms[3 * b + 2]) * inv_R
            };
            const double dmu_a[3] = { (-u[3 * a] - mu * e[0]) * inv_R, (-u[3 * a + 1] - mu * e[1]) * inv_R, (-u[3 * a + 2] - mu * e[2]) * inv_R };
            const double dmu_b[3] = { (u[3 * b] + mu * e[0]) * inv_R, (u[3 * b + 1] + mu * e[1]) * inv_R, (u[3 * b + 2] + mu * e[2]) * inv_R };
            for (int x = 0; x < 3; x++) {
                Ga[3 * ua + x] += g_ab * dmu_a[x];
                Ga[3 * ib + x] += g_ab * dmu_b[x];
            }
            if (h_wt == 0.0)
                continue;
            const double inv_R2 = inv_R * inv_R;
            const double inv_rb = r[b] > r_cut ? 1.0 / r[b] : 0.0;
            for (int x = 0; x < 3; x++) {
                for (int y = 0; y < 3; y++) {
                    const double dxy = (x == y) ? 1.0 : 0.0;
                    const double p_ee = dxy - e[x] * e[y];
                    {
                        const double d2_aa = (dxy - u[3 * a + x] * u[3 * a + y]) * inv_ra * inv_R
                            - mu * p_ee * inv_R2 - (dmu_a[x] * e[y] + e[x] * dmu_a[y]) * inv_R;
                        H_acc[(3 * ua + x) * mx + (3 * ua + y)] += h_wt * (h_ab * dmu_a[x] * dmu_a[y] + g_ab * d2_aa);
                    }
                    {
                        const double d2_bb = -(dxy - u[3 * b + x] * u[3 * b + y]) * inv_rb * inv_R
                            - mu * p_ee * inv_R2 + (dmu_b[x] * e[y] + e[x] * dmu_b[y]) * inv_R;
                        H_acc[(3 * ib + x) * mx + (3 * ib + y)] += h_wt * (h_ab * dmu_b[x] * dmu_b[y] + g_ab * d2_bb);
                    }
                    {
                        const double d2_ab = mu * p_ee * inv_R2 - e[x] * dmu_b[y] * inv_R + dmu_a[x] * e[y] * inv_R;
                        const double t_ab = h_wt * (h_ab * dmu_a[x] * dmu_b[y] + g_ab * d2_ab);
                        H_acc[(3 * ua + x) * mx + (3 * ib + y)] += t_ab;
                        H_acc[(3 * ib + y) * mx + (3 * ua + x)] += t_ab;
                    }
                }
            }
        }
        for (int64_t c = 0; c < mx; c++)
            gmean[c] += Wa * Ga[c];
        for (int64_t c = 0; c < mx; c++) {
            if (Ga[c] == 0.0)
                continue;
            const double wgc = Wa * Ga[c];
            double *restrict row = H_acc + c * mx;
            for (int64_t d = 0; d < mx; d++)
                row[d] -= wgc * Ga[d];
        }
    }
    const double scale = (double)rad_w * WI * (double)val;
    for (int64_t c = 0; c < mx; c++) {
        const double dgc = GI[c] - gmean[c], gmc = gmean[c];
        double *restrict row = H_acc + c * mx;
        for (int64_t d = 0; d < mx; d++)
            row[d] += dgc * (GI[d] - gmean[d]) + gmc * gmean[d];
    }
    for (int64_t ui = 0; ui < nact_g; ui++) {
        const int64_t A = act_g[ui];
        for (int64_t vi = 0; vi < nact_g; vi++) {
            const int64_t B = act_g[vi];
            for (int x = 0; x < 3; x++) {
                double *restrict dst = h_loc + (3 * A + x) * nx + 3 * B;
                const double *restrict src = H_acc + (3 * ui + x) * mx + 3 * vi;
                dst[0] += scale * src[0];
                dst[1] += scale * src[1];
                dst[2] += scale * src[2];
            }
        }
    }
    for (int64_t ui = 0; ui < nact_g; ui++)
        pos[act_g[ui]] = -1;
}

void gdft_becke_hess(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter,
    const double *vals, double *hess, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    if (natom <= 1 || npt <= 0)
        return;
    const int64_t nx = 3 * natom;
    const int nth = nthreads > 1 ? (int)nthreads : 1;
    const size_t h_stride = ((size_t)(nx * nx) + 7u) & ~(size_t)7u;
    const gdft_mark hmark = gdft_arena_mark();
    double *h_parts = gdft_take_zeros((size_t)nth * h_stride * sizeof(double));
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        const gdft_mark am = gdft_arena_mark();
        double *r = gdft_take((size_t)natom * sizeof(double));
        double *u = gdft_take((size_t)nx * sizeof(double));
        double *P = gdft_take((size_t)natom * sizeof(double));
        int64_t *act = gdft_take((size_t)natom * sizeof(int64_t));
        uint8_t *is_act = gdft_take((size_t)natom * sizeof(uint8_t));
        int64_t *pos = gdft_take((size_t)natom * sizeof(int64_t));
        int64_t *act_g = gdft_take((size_t)natom * sizeof(int64_t));
        double *G_all = gdft_take((size_t)(2 * nx) * sizeof(double));
        double *gmean = gdft_take((size_t)nx * sizeof(double));
        double *H_acc = gdft_take((size_t)(nx * nx) * sizeof(double));
        for (int64_t a = 0; a < natom; a++)
            pos[a] = -1;
        double *h_loc = h_parts + (size_t)gdft_tid() * h_stride;
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t p = 0; p < npt; p++)
            becke_pt_d2(pts + 3 * p, own[p], rad_wts[p], vals[p], atoms, natom, inv_dist, adj, niter,
                r, u, P, act, is_act, pos, act_g, G_all, gmean, H_acc, h_loc);
        gdft_arena_free(am);
    }
    for (int t = 0; t < nth; t++) {
        const double *h_loc = h_parts + (size_t)t * h_stride;
        for (int64_t A = 0; A < natom; A++)
            for (int64_t B = 0; B < natom; B++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        hess[((A * natom + B) * 3 + a) * 3 + b] += h_loc[(3 * A + a) * nx + (3 * B + b)];
    }
    gdft_arena_free(hmark);
}
