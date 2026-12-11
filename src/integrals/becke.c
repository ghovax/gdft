#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_parallel.h"

enum { WIDTH = 64 }; /* points per batch */

/* Stratmann-Scuseria-Frisch (CPL 257, 213, 1996) compact-support cutoff a = 0.64. */
static const double _SSF_A = 0.64;
static const double _SSF_INV_A = 1.5625; /* reciprocal of _SSF_A */

/* Multiply the two cell products of one atom pair over a batch using SSF compact-support weights
 * (exact 0/1 outside |nu| >= 0.64, C^2 smooth across boundaries). */
__attribute__((always_inline, unused)) static inline void bpair(const double *restrict ra, const double *restrict rb,
    double *restrict ca, double *restrict cb, double inv,
    double adjust, const int64_t niter, double *ta,
    double *tb) {
    (void)niter;
    double ma = 0.0, mb = 0.0;
    GDFT_SIMD_GCC(omp simd reduction(max : ma, mb))
    for (int p = 0; p < WIDTH; p++) {
        const double confocal = (ra[p] - rb[p]) * inv;
        const double nu = confocal + adjust * (1.0 - confocal * confocal);
        double m;
        if (nu <= -_SSF_A) {
            m = -1.0;
        } else if (nu >= _SSF_A) {
            m = 1.0;
        } else {
            const double u = nu * _SSF_INV_A;
            const double u2 = u * u;
            m = 0.0625 * u * (35.0 + u2 * (-35.0 + u2 * (21.0 - 5.0 * u2)));
        }
        ca[p] *= 0.5 - 0.5 * m;
        cb[p] *= 0.5 + 0.5 * m;
        ma = ca[p] > ma ? ca[p] : ma;
        mb = cb[p] > mb ? cb[p] : mb;
    }
    *ta = ma, *tb = mb;
}


/* Unbounded 3D spatial hash for O(1) SSF neighbor lookup at arbitrary molecular extent. */
typedef struct {
    int64_t natom, nbucket;
    uint64_t mask;
    int64_t ix_min, ix_max, iy_min, iy_max, iz_min, iz_max;
    double inv_h;
    int64_t *head;
    int64_t *next;
} becke_cell_list;

static inline uint64_t becke_cell_hash(int64_t ix, int64_t iy, int64_t iz) {
    uint64_t h = (uint64_t)ix * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)iy * 0xbf58476d1ce4e5b9ULL;
    h ^= (uint64_t)iz * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
}

static int becke_cells_build(becke_cell_list *cl, const double *atoms, int64_t natom, double cell_h) {
    const double h = cell_h > 1.0 ? cell_h : 8.0;
    cl->natom = natom;
    cl->inv_h = 1.0 / h;
    int64_t cap = 64;
    while (cap < 4 * natom)
        cap <<= 1;
    cl->nbucket = cap;
    cl->mask = (uint64_t)(cap - 1);
    cl->head = gdft_take((size_t)cap * sizeof(int64_t));
    cl->next = gdft_take((size_t)natom * sizeof(int64_t));
    if (!cl->head || !cl->next) {
        cl->head = cl->next = NULL;
        return -1;
    }
    for (int64_t c = 0; c < cap; c++)
        cl->head[c] = -1;
    for (int64_t a = 0; a < natom; a++) {
        const int64_t ix = (int64_t)floor(atoms[3 * a + 0] * cl->inv_h);
        const int64_t iy = (int64_t)floor(atoms[3 * a + 1] * cl->inv_h);
        const int64_t iz = (int64_t)floor(atoms[3 * a + 2] * cl->inv_h);
        if (a == 0) {
            cl->ix_min = cl->ix_max = ix;
            cl->iy_min = cl->iy_max = iy;
            cl->iz_min = cl->iz_max = iz;
        } else {
            if (ix < cl->ix_min) cl->ix_min = ix;
            if (ix > cl->ix_max) cl->ix_max = ix;
            if (iy < cl->iy_min) cl->iy_min = iy;
            if (iy > cl->iy_max) cl->iy_max = iy;
            if (iz < cl->iz_min) cl->iz_min = iz;
            if (iz > cl->iz_max) cl->iz_max = iz;
        }
        const int64_t b = (int64_t)(becke_cell_hash(ix, iy, iz) & cl->mask);
        cl->next[a] = cl->head[b];
        cl->head[b] = a;
    }
    return 0;
}

/* Query all atoms within sphere (cx, cy, cz, rad) using O(1) spatial hash traversal. */
static int64_t becke_cells_query(const becke_cell_list *cl, const double *atoms, double cx, double cy, double cz,
    double rad, int64_t *out_atoms, uint8_t *seen) {
    int64_t ix0 = (int64_t)floor((cx - rad) * cl->inv_h);
    int64_t ix1 = (int64_t)floor((cx + rad) * cl->inv_h);
    int64_t iy0 = (int64_t)floor((cy - rad) * cl->inv_h);
    int64_t iy1 = (int64_t)floor((cy + rad) * cl->inv_h);
    int64_t iz0 = (int64_t)floor((cz - rad) * cl->inv_h);
    int64_t iz1 = (int64_t)floor((cz + rad) * cl->inv_h);
    if (ix0 < cl->ix_min) ix0 = cl->ix_min;
    if (ix1 > cl->ix_max) ix1 = cl->ix_max;
    if (iy0 < cl->iy_min) iy0 = cl->iy_min;
    if (iy1 > cl->iy_max) iy1 = cl->iy_max;
    if (iz0 < cl->iz_min) iz0 = cl->iz_min;
    if (iz1 > cl->iz_max) iz1 = cl->iz_max;
    if (ix0 > ix1 || iy0 > iy1 || iz0 > iz1)
        return 0;
    const double r2 = rad * rad;
    const int64_t nx = ix1 - ix0 + 1;
    const int64_t ny = iy1 - iy0 + 1;
    const int64_t nz = iz1 - iz0 + 1;
    int64_t cnt = 0;
    if (nx > cl->natom || ny > cl->natom || nz > cl->natom || nx * ny > cl->natom || nx * ny * nz > cl->natom) {
        for (int64_t a = 0; a < cl->natom; a++) {
            const double dx = atoms[3 * a + 0] - cx;
            const double dy = atoms[3 * a + 1] - cy;
            const double dz = atoms[3 * a + 2] - cz;
            if (dx * dx + dy * dy + dz * dz <= r2)
                out_atoms[cnt++] = a;
        }
        return cnt;
    }
    for (int64_t ix = ix0; ix <= ix1; ix++)
        for (int64_t iy = iy0; iy <= iy1; iy++)
            for (int64_t iz = iz0; iz <= iz1; iz++) {
                const int64_t b = (int64_t)(becke_cell_hash(ix, iy, iz) & cl->mask);
                for (int64_t a = cl->head[b]; a >= 0; a = cl->next[a]) {
                    if (seen[a])
                        continue;
                    const double dx = atoms[3 * a + 0] - cx;
                    const double dy = atoms[3 * a + 1] - cy;
                    const double dz = atoms[3 * a + 2] - cz;
                    if (dx * dx + dy * dy + dz * dz <= r2) {
                        seen[a] = 1;
                        out_atoms[cnt++] = a;
                    }
                }
            }
    for (int64_t k = 0; k < cnt; k++)
        seen[out_atoms[k]] = 0;
    return cnt;
}

static inline double ssf_step(double nu) {
    if (nu <= -_SSF_A)
        return -1.0;
    if (nu >= _SSF_A)
        return 1.0;
    const double u = nu * _SSF_INV_A;
    const double u2 = u * u;
    return 0.0625 * u * (35.0 + u2 * (-35.0 + u2 * (21.0 - 5.0 * u2)));
}

static inline double atom_inv_dist(const double *atoms, const double *inv_dist, int64_t natom, int64_t a, int64_t b) {
    if (inv_dist)
        return inv_dist[a * natom + b];
    const double rx = atoms[3 * a + 0] - atoms[3 * b + 0];
    const double ry = atoms[3 * a + 1] - atoms[3 * b + 1];
    const double rz = atoms[3 * a + 2] - atoms[3 * b + 2];
    const double d = sqrt(rx * rx + ry * ry + rz * rz);
    return d > 1e-12 ? 1.0 / d : 0.0;
}

static void becke_eval_cells(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, double becke_cut, double *out, int64_t nthreads) {
    if (natom <= 1) {
        for (int64_t p = 0; p < npt; p++)
            out[p] = 1.0;
        return;
    }
    const gdft_mark gmark = gdft_arena_mark();
    becke_cell_list cl;
    if (becke_cells_build(&cl, atoms, natom, 10.0) != 0) {
        gdft_arena_free(gmark);
        return;
    }
    double *r_safe_sq = gdft_take((size_t)natom * sizeof(double));
    if (!r_safe_sq) {
        gdft_arena_free(gmark);
        return;
    }
    for (int64_t a = 0; a < natom; a++) {
        double rmin = 1e30;
        const double xa = atoms[3 * a + 0], ya = atoms[3 * a + 1], za = atoms[3 * a + 2];
        for (int64_t b = 0; b < natom; b++) {
            if (b == a)
                continue;
            const double dx = xa - atoms[3 * b + 0], dy = ya - atoms[3 * b + 1], dz = za - atoms[3 * b + 2];
            const double rab = sqrt(dx * dx + dy * dy + dz * dz);
            const double ab = adj ? adj[a * natom + b] : 0.0;
            double t0 = -_SSF_A;
            if (fabs(ab) > 1e-12) {
                const double disc = 1.0 + 4.0 * ab * (ab + _SSF_A);
                t0 = (1.0 - sqrt(disc > 0.0 ? disc : 0.0)) / (2.0 * ab);
            }
            const double rs = 0.5 * (1.0 + t0) * rab;
            if (rs < rmin)
                rmin = rs;
        }
        r_safe_sq[a] = rmin > 0.0 ? (0.999999 * rmin * rmin) : 0.0;
    }
    const double w1 = 1.0 >= becke_cut ? 1.0 : 0.0;
    const int nth = nthreads > 0 ? (int)nthreads : 1;
    (void)nth;
    #pragma omp parallel num_threads(nth)
    {
        const gdft_mark tmark = gdft_arena_mark();
        int64_t *cand = gdft_take((size_t)natom * sizeof(int64_t));
        uint8_t *seen = gdft_take_zeros((size_t)natom);
        double *r_all = gdft_take((size_t)natom * sizeof(double));
        int64_t *act = gdft_take((size_t)natom * sizeof(int64_t));
        double *c_act = gdft_take((size_t)natom * sizeof(double));
        const int lok = (cand && seen && r_all && act && c_act);
        #pragma omp for schedule(guided)
        for (int64_t p = 0; p < npt; p++) {
            if (!lok) {
                out[p] = 0.0;
                continue;
            }
            const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
            const int64_t oa = own[p];
            const double dx0 = px - atoms[3 * oa + 0], dy0 = py - atoms[3 * oa + 1], dz0 = pz - atoms[3 * oa + 2];
            const double r0_sq = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
            if (r0_sq <= r_safe_sq[oa]) {
                out[p] = w1;
                continue;
            }
            const double r_min = sqrt(r0_sq);
            const double rad = (adj ? 13.0 : 5.0) * r_min + 20.0;
            const int64_t nc = becke_cells_query(&cl, atoms, px, py, pz, rad, cand, seen);
            double c_own = 1.0;
            int64_t na = 0;
            int killed = 0;
            for (int64_t k = 0; k < nc; k++) {
                const int64_t b = cand[k];
                if (b == oa) {
                    r_all[k] = r_min;
                    continue;
                }
                const double dx = px - atoms[3 * b + 0], dy = py - atoms[3 * b + 1], dz = pz - atoms[3 * b + 2];
                const double rb = sqrt(dx * dx + dy * dy + dz * dz);
                r_all[k] = rb;
                const double inv_r = atom_inv_dist(atoms, inv_dist, natom, oa, b);
                const double mu = (r_min - rb) * inv_r;
                const double nu = mu + (adj ? adj[oa * natom + b] : 0.0) * (1.0 - mu * mu);
                if (nu >= _SSF_A) {
                    killed = 1;
                    break;
                }
                if (nu > -_SSF_A) {
                    const double m = ssf_step(nu);
                    c_own *= 0.5 - 0.5 * m;
                    const double cb = 0.5 + 0.5 * m;
                    if (cb > 0.0) {
                        act[na] = k;
                        c_act[na] = cb;
                        na++;
                    }
                }
            }
            if (killed || c_own == 0.0) {
                out[p] = 0.0;
                continue;
            }
            if (na == 0) {
                out[p] = w1;
                continue;
            }
            double sum = c_own;
            for (int64_t i = 0; i < na; i++) {
                const int64_t ki = act[i];
                const int64_t a = cand[ki];
                const double ra = r_all[ki];
                double ca = c_act[i];
                for (int64_t j = 0; j < nc; j++) {
                    const int64_t b = cand[j];
                    if (b == a || b == oa)
                        continue;
                    const double inv_r = atom_inv_dist(atoms, inv_dist, natom, a, b);
                    const double mu = (ra - r_all[j]) * inv_r;
                    const double nu = mu + (adj ? adj[a * natom + b] : 0.0) * (1.0 - mu * mu);
                    if (nu >= _SSF_A) {
                        ca = 0.0;
                        break;
                    }
                    if (nu > -_SSF_A)
                        ca *= 0.5 - 0.5 * ssf_step(nu);
                }
                sum += ca;
            }
            const double wp = sum > 1e-30 ? (c_own / sum) : 0.0;
            out[p] = wp >= becke_cut ? wp : 0.0;
        }
        gdft_arena_free(tmark);
    }
    gdft_arena_free(gmark);
}

/* Becke partition weight of every point (3 point components, atoms (natom, 3)). */
void gdft_becke_cut(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double becke_cut, double *out,
    int64_t nthreads) {
    (void)niter;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
    becke_eval_cells(pts, own, npt, atoms, natom, inv_dist, adj, becke_cut, out, nthreads);
}

void gdft_becke(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double *out,
    int64_t nthreads) {
    gdft_becke_cut(pts, own, npt, atoms, natom, inv_dist, adj, niter, 0.0, out, nthreads);
}

/* Stratmann-Scuseria-Frisch C^2 compact-support step polynomial and exact 1st/2nd derivatives. */
static inline void becke_poly_d(double nu, int64_t niter, double *fk, double *dfk, double *d2fk) {
    (void)niter;
    if (nu <= -_SSF_A) {
        *fk = -1.0, *dfk = 0.0, *d2fk = 0.0;
        return;
    }
    if (nu >= _SSF_A) {
        *fk = 1.0, *dfk = 0.0, *d2fk = 0.0;
        return;
    }
    const double u = nu * _SSF_INV_A;
    const double u2 = u * u;
    const double t = 1.0 - u2;
    *fk = 0.0625 * u * (35.0 + u2 * (-35.0 + u2 * (21.0 - 5.0 * u2)));
    *dfk = (35.0 / 16.0) * _SSF_INV_A * t * t * t;
    *d2fk = -(105.0 / 8.0) * _SSF_INV_A * _SSF_INV_A * u * t * t;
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
    const double ssf_fac = adj ? 9.7 : 4.6;
    const double r_lim_seed = ssf_fac * r[seed];
    for (int64_t b = 0; b < natom; b++) {
        if (b == seed)
            continue;
        if (r[b] >= r_lim_seed) {
            P[b] = 0.0;
            continue;
        }
        const double inv_R = atom_inv_dist(atoms, inv_dist, natom, seed, b);
        if (inv_R == 0.0)
            continue;
        const double mu = (r[seed] - r[b]) * inv_R;
        const double aab = adj ? adj[seed * natom + b] : 0.0;
        const double nu = mu + aab * (1.0 - mu * mu);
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
        const double r_lim_a = ssf_fac * r[a];
        for (int64_t ib = 0; ib < ia; ib++) {
            const int64_t b = act[ib];
            if (P[a] <= p_cut && P[b] <= p_cut)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
            P[b] *= 0.5 * (1.0 + fk);
        }
        for (int64_t b = 0; b < natom; b++) {
            if (b == seed || is_act[b] || r[b] >= r_lim_a)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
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
        const double r_lim_a = ssf_fac * r[a];
        for (int64_t b = 0; b < natom; b++) {
            if (b == a || r[b] >= r_lim_a)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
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
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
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
    becke_cell_list cl;
    if (becke_cells_build(&cl, atoms, natom, 10.0) != 0) {
        gdft_arena_free(am);
        return;
    }
    int64_t *cand = gdft_take((size_t)natom * sizeof(int64_t));
    uint8_t *seen = gdft_take_zeros((size_t)natom);
    double *latm = gdft_take((size_t)nx * sizeof(double));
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
    if (!cand || !seen || !latm || !r || !u || !P || !act || !is_act || !pos || !act_g || !G || !gmean || !dw_c) {
        gdft_arena_free(am);
        return;
    }
    for (int64_t p = 0; p < npt; p++) {
        if (rad_wts[p] == 0.0)
            continue;
        const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
        const int64_t O = own[p];
        const double dx0 = px - atoms[3 * O + 0], dy0 = py - atoms[3 * O + 1], dz0 = pz - atoms[3 * O + 2];
        const double r_min = sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
        const double rad = (adj ? 13.0 : 5.0) * r_min + 20.0;
        int64_t nc = becke_cells_query(&cl, atoms, px, py, pz, rad, cand, seen);
        int64_t loc_O = -1;
        for (int64_t i = 0; i < nc; i++) {
            if (cand[i] == O) {
                loc_O = i;
                break;
            }
        }
        if (loc_O < 0) {
            loc_O = nc;
            cand[nc++] = O;
        }
        if (nc <= 1)
            continue;
        const gdft_mark pm = gdft_arena_mark();
        double *linv = inv_dist ? gdft_take((size_t)(nc * nc) * sizeof(double)) : NULL;
        double *ladj = adj ? gdft_take((size_t)(nc * nc) * sizeof(double)) : NULL;
        if ((inv_dist && !linv) || (adj && !ladj)) {
            gdft_arena_free(pm);
            continue;
        }
        for (int64_t i = 0; i < nc; i++) {
            const int64_t gi = cand[i];
            latm[3 * i + 0] = atoms[3 * gi + 0];
            latm[3 * i + 1] = atoms[3 * gi + 1];
            latm[3 * i + 2] = atoms[3 * gi + 2];
            pos[i] = -1;
            if (linv) {
                for (int64_t j = 0; j < nc; j++)
                    linv[i * nc + j] = inv_dist[gi * natom + cand[j]];
            }
            if (ladj) {
                for (int64_t j = 0; j < nc; j++)
                    ladj[i * nc + j] = adj[gi * natom + cand[j]];
            }
        }
        const int64_t nact_g = becke_pt_d1_compact(pts + 3 * p, loc_O, rad_wts[p], latm, nc, linv, ladj,
            niter, r, u, P, act, is_act, pos, act_g, G, gmean, dw_c);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int64_t ui = 0; ui < nact_g; ui++) {
            const int64_t A = cand[act_g[ui]];
            if (A == O)
                continue;
            const double d0 = dw_c[3 * ui + 0], d1 = dw_c[3 * ui + 1], d2 = dw_c[3 * ui + 2];
            dw[(3 * A + 0) * npt + p] = d0;
            dw[(3 * A + 1) * npt + p] = d1;
            dw[(3 * A + 2) * npt + p] = d2;
            s0 += d0;
            s1 += d1;
            s2 += d2;
        }
        dw[(3 * O + 0) * npt + p] = -s0;
        dw[(3 * O + 1) * npt + p] = -s1;
        dw[(3 * O + 2) * npt + p] = -s2;
        gdft_arena_free(pm);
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
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int64_t a = 0; a < natom; a++) {
        cx += atoms[3 * a + 0];
        cy += atoms[3 * a + 1];
        cz += atoms[3 * a + 2];
    }
    const double inv_n = 1.0 / (double)natom;
    cx *= inv_n; cy *= inv_n; cz *= inv_n;
    double r_mol = 0.0;
    for (int64_t a = 0; a < natom; a++) {
        const double dx = atoms[3 * a + 0] - cx, dy = atoms[3 * a + 1] - cy, dz = atoms[3 * a + 2] - cz;
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        if (d > r_mol)
            r_mol = d;
    }
    const double *full_inv = inv_dist;
    double *built_inv = NULL;
    if (!full_inv) {
        built_inv = gdft_take_zeros((size_t)(natom * natom) * sizeof(double));
        if (!built_inv) {
            gdft_arena_free(gmark);
            return;
        }
        for (int64_t a = 0; a < natom; a++)
            for (int64_t b = a + 1; b < natom; b++) {
                const double rx = atoms[3 * a + 0] - atoms[3 * b + 0];
                const double ry = atoms[3 * a + 1] - atoms[3 * b + 1];
                const double rz = atoms[3 * a + 2] - atoms[3 * b + 2];
                const double d = sqrt(rx * rx + ry * ry + rz * rz);
                const double ir = d > 1e-12 ? 1.0 / d : 0.0;
                built_inv[a * natom + b] = built_inv[b * natom + a] = ir;
            }
        full_inv = built_inv;
    }
    const double *full_adj = adj;
    double *zero_adj = NULL;
    if (!full_adj) {
        zero_adj = gdft_take_zeros((size_t)(natom * natom) * sizeof(double));
        if (!zero_adj) {
            gdft_arena_free(gmark);
            return;
        }
        full_adj = zero_adj;
    }
    becke_cell_list cl;
    if (!g_parts || becke_cells_build(&cl, atoms, natom, 10.0) != 0) {
        gdft_arena_free(gmark);
        return;
    }
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        const gdft_mark am = gdft_arena_mark();
        double *g_loc = g_parts + (size_t)gdft_tid() * g_stride;
        int64_t *cand = gdft_take((size_t)natom * sizeof(int64_t));
        uint8_t *seen = gdft_take_zeros((size_t)natom);
        double *latm = gdft_take((size_t)nx * sizeof(double));
        double *linv = gdft_take((size_t)(natom * natom) * sizeof(double));
        double *ladj = gdft_take((size_t)(natom * natom) * sizeof(double));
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
        const int lok = (cand && seen && latm && linv && ladj && r && u && P && act && is_act && pos && act_g && G && gmean && dw_c);
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t p = 0; p < npt; p++) {
            if (!lok)
                continue;
            const double val = vals[p];
            if (val == 0.0 || rad_wts[p] == 0.0)
                continue;
            const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
            const int64_t O = own[p];
            const double dx0 = px - atoms[3 * O + 0], dy0 = py - atoms[3 * O + 1], dz0 = pz - atoms[3 * O + 2];
            const double r_min = sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
            const double rad = (adj ? 13.0 : 5.0) * r_min + 20.0;
            const double dcx = px - cx, dcy = py - cy, dcz = pz - cz;
            const double d_cen = sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
            if (d_cen + r_mol <= rad) {
                for (int64_t i = 0; i < natom; i++)
                    pos[i] = -1;
                const int64_t nact_g = becke_pt_d1_compact(pts + 3 * p, O, rad_wts[p], atoms, natom, full_inv,
                    full_adj, niter, r, u, P, act, is_act, pos, act_g, G, gmean, dw_c);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int64_t ui = 0; ui < nact_g; ui++) {
                    const int64_t A = act_g[ui];
                    if (A == O)
                        continue;
                    const double d0 = dw_c[3 * ui + 0] * val;
                    const double d1 = dw_c[3 * ui + 1] * val;
                    const double d2 = dw_c[3 * ui + 2] * val;
                    g_loc[3 * A + 0] += d0;
                    g_loc[3 * A + 1] += d1;
                    g_loc[3 * A + 2] += d2;
                    s0 += d0;
                    s1 += d1;
                    s2 += d2;
                }
                g_loc[3 * O + 0] -= s0;
                g_loc[3 * O + 1] -= s1;
                g_loc[3 * O + 2] -= s2;
            } else {
                int64_t nc = becke_cells_query(&cl, atoms, px, py, pz, rad, cand, seen);
                int64_t loc_O = -1;
                for (int64_t k = 0; k < nc; k++)
                    if (cand[k] == O) {
                        loc_O = k;
                        break;
                    }
                if (loc_O < 0) {
                    loc_O = nc;
                    cand[nc++] = O;
                }
                if (nc <= 1)
                    continue;
                for (int64_t i = 0; i < nc; i++) {
                    const int64_t a = cand[i];
                    latm[3 * i + 0] = atoms[3 * a + 0];
                    latm[3 * i + 1] = atoms[3 * a + 1];
                    latm[3 * i + 2] = atoms[3 * a + 2];
                    linv[i * nc + i] = 0.0;
                    ladj[i * nc + i] = 0.0;
                    pos[i] = -1;
                }
                for (int64_t i = 0; i < nc; i++) {
                    const int64_t a = cand[i];
                    for (int64_t j = i + 1; j < nc; j++) {
                        const int64_t b = cand[j];
                        const double ir = full_inv[a * natom + b];
                        linv[i * nc + j] = linv[j * nc + i] = ir;
                        ladj[i * nc + j] = full_adj[a * natom + b];
                        ladj[j * nc + i] = full_adj[b * natom + a];
                    }
                }
                const int64_t nact_g = becke_pt_d1_compact(pts + 3 * p, loc_O, rad_wts[p], latm, nc, linv, ladj,
                    niter, r, u, P, act, is_act, pos, act_g, G, gmean, dw_c);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int64_t ui = 0; ui < nact_g; ui++) {
                    const int64_t lA = act_g[ui];
                    if (lA == loc_O)
                        continue;
                    const int64_t A = cand[lA];
                    const double d0 = dw_c[3 * ui + 0] * val;
                    const double d1 = dw_c[3 * ui + 1] * val;
                    const double d2 = dw_c[3 * ui + 2] * val;
                    g_loc[3 * A + 0] += d0;
                    g_loc[3 * A + 1] += d1;
                    g_loc[3 * A + 2] += d2;
                    s0 += d0;
                    s1 += d1;
                    s2 += d2;
                }
                g_loc[3 * O + 0] -= s0;
                g_loc[3 * O + 1] -= s1;
                g_loc[3 * O + 2] -= s2;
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
    const double ssf_fac = adj ? 9.7 : 4.6;
    const double r_lim_seed = ssf_fac * r[seed];
    for (int64_t b = 0; b < natom; b++) {
        if (b == seed)
            continue;
        if (r[b] >= r_lim_seed) {
            P[b] = 0.0;
            continue;
        }
        const double inv_R = atom_inv_dist(atoms, inv_dist, natom, seed, b);
        if (inv_R == 0.0)
            continue;
        const double mu = (r[seed] - r[b]) * inv_R;
        const double aab = adj ? adj[seed * natom + b] : 0.0;
        const double nu = mu + aab * (1.0 - mu * mu);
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
        const double r_lim_a = ssf_fac * r[a];
        for (int64_t ib = 0; ib < ia; ib++) {
            const int64_t b = act[ib];
            if (P[a] <= p_cut && P[b] <= p_cut)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
            double fk, dfk, d2fk;
            becke_poly_d(nu, niter, &fk, &dfk, &d2fk);
            P[a] *= 0.5 * (1.0 - fk);
            P[b] *= 0.5 * (1.0 + fk);
        }
        for (int64_t b = 0; b < natom; b++) {
            if (b == seed || is_act[b] || r[b] >= r_lim_a)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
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
        const double r_lim_a = ssf_fac * r[a];
        for (int64_t b = 0; b < natom; b++) {
            if (b == a || r[b] >= r_lim_a)
                continue;
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
            const double nu = mu + aab * (1.0 - mu * mu);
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
            const double inv_R = atom_inv_dist(atoms, inv_dist, natom, a, b);
            if (inv_R == 0.0)
                continue;
            const double mu = (r[a] - r[b]) * inv_R;
            const double aab = adj ? adj[a * natom + b] : 0.0;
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
    /* Exact moving-grid projection at owner atom I: d/dR_I = -sum_{A != I} d/dR_A|_fixed */
    for (int x = 0; x < 3; x++) {
        for (int y = 0; y < 3; y++) {
            double sum_ii = 0.0;
            for (int64_t ui = 0; ui < nact_g; ui++) {
                const int64_t A = act_g[ui];
                if (A == I)
                    continue;
                double sum_ai = 0.0, sum_ia = 0.0;
                for (int64_t vi = 0; vi < nact_g; vi++) {
                    const int64_t B = act_g[vi];
                    if (B == I)
                        continue;
                    const double v = scale * H_acc[(3 * ui + x) * mx + (3 * vi + y)];
                    h_loc[(3 * A + x) * nx + (3 * B + y)] += v;
                    sum_ai += v;
                    sum_ia += scale * H_acc[(3 * vi + x) * mx + (3 * ui + y)];
                }
                h_loc[(3 * A + x) * nx + (3 * I + y)] -= sum_ai;
                h_loc[(3 * I + x) * nx + (3 * A + y)] -= sum_ia;
                sum_ii += sum_ai;
            }
            h_loc[(3 * I + x) * nx + (3 * I + y)] += sum_ii;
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
    becke_cell_list cl;
    if (!h_parts || becke_cells_build(&cl, atoms, natom, 10.0) != 0) {
        gdft_arena_free(hmark);
        return;
    }
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        const gdft_mark am = gdft_arena_mark();
        double *h_loc = h_parts + (size_t)gdft_tid() * h_stride;
        {
            int64_t *cand = gdft_take((size_t)natom * sizeof(int64_t));
            uint8_t *seen = gdft_take_zeros((size_t)natom);
            const int lok = (cand && seen);
#pragma omp for schedule(dynamic, 64) nowait
            for (int64_t p = 0; p < npt; p++) {
                if (!lok)
                    continue;
                if (rad_wts[p] == 0.0 || vals[p] == 0.0)
                    continue;
                const double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
                const int64_t O = own[p];
                const double dx0 = px - atoms[3 * O + 0], dy0 = py - atoms[3 * O + 1], dz0 = pz - atoms[3 * O + 2];
                const double r_min = sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                const double rad = (adj ? 13.0 : 5.0) * r_min + 20.0;
                int64_t nc = becke_cells_query(&cl, atoms, px, py, pz, rad, cand, seen);
                int64_t loc_O = -1;
                for (int64_t k = 0; k < nc; k++)
                    if (cand[k] == O) {
                        loc_O = k;
                        break;
                    }
                if (loc_O < 0) {
                    loc_O = nc;
                    cand[nc++] = O;
                }
                if (nc <= 1)
                    continue;
                const gdft_mark pm = gdft_arena_mark();
                const int64_t lnx = 3 * nc;
                double *latm = gdft_take((size_t)lnx * sizeof(double));
                double *linv = gdft_take_zeros((size_t)(nc * nc) * sizeof(double));
                double *ladj = gdft_take_zeros((size_t)(nc * nc) * sizeof(double));
                for (int64_t i = 0; i < nc; i++) {
                    const int64_t a = cand[i];
                    latm[3 * i + 0] = atoms[3 * a + 0];
                    latm[3 * i + 1] = atoms[3 * a + 1];
                    latm[3 * i + 2] = atoms[3 * a + 2];
                }
                for (int64_t i = 0; i < nc; i++) {
                    const int64_t a = cand[i];
                    for (int64_t j = i + 1; j < nc; j++) {
                        const int64_t b = cand[j];
                        double ir;
                        if (inv_dist) {
                            ir = inv_dist[a * natom + b];
                        } else {
                            const double rx = latm[3 * i] - latm[3 * j];
                            const double ry = latm[3 * i + 1] - latm[3 * j + 1];
                            const double rz = latm[3 * i + 2] - latm[3 * j + 2];
                            const double d = sqrt(rx * rx + ry * ry + rz * rz);
                            ir = d > 1e-12 ? 1.0 / d : 0.0;
                        }
                        linv[i * nc + j] = linv[j * nc + i] = ir;
                        if (adj) {
                            ladj[i * nc + j] = adj[a * natom + b];
                            ladj[j * nc + i] = adj[b * natom + a];
                        }
                    }
                }
                double *r = gdft_take((size_t)nc * sizeof(double));
                double *u = gdft_take((size_t)lnx * sizeof(double));
                double *P = gdft_take((size_t)nc * sizeof(double));
                int64_t *act = gdft_take((size_t)nc * sizeof(int64_t));
                uint8_t *is_act = gdft_take((size_t)nc * sizeof(uint8_t));
                int64_t *pos = gdft_take((size_t)nc * sizeof(int64_t));
                int64_t *act_g = gdft_take((size_t)nc * sizeof(int64_t));
                double *G_all = gdft_take((size_t)(2 * lnx) * sizeof(double));
                double *gmean = gdft_take((size_t)lnx * sizeof(double));
                double *H_acc = gdft_take((size_t)(lnx * lnx) * sizeof(double));
                double *h_sub = gdft_take_zeros((size_t)(lnx * lnx) * sizeof(double));
                if (!latm || !linv || !ladj || !r || !u || !P || !act || !is_act || !pos || !act_g || !G_all || !gmean || !H_acc || !h_sub) {
                    gdft_arena_free(pm);
                    continue;
                }
                for (int64_t i = 0; i < nc; i++)
                    pos[i] = -1;
                becke_pt_d2(pts + 3 * p, loc_O, rad_wts[p], vals[p], latm, nc, linv, ladj, niter,
                    r, u, P, act, is_act, pos, act_g, G_all, gmean, H_acc, h_sub);
                for (int64_t i = 0; i < nc; i++) {
                    const int64_t gA = cand[i];
                    for (int64_t j = 0; j < nc; j++) {
                        const int64_t gB = cand[j];
                        for (int64_t x = 0; x < 3; x++)
                            for (int64_t y = 0; y < 3; y++)
                                h_loc[(3 * gA + x) * nx + (3 * gB + y)] += h_sub[(3 * i + x) * lnx + (3 * j + y)];
                    }
                }
                gdft_arena_free(pm);
            }
        }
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

/* O(N) cell-list SSF Becke partition weights (bit-identical to all-atom gdft_becke). */
void gdft_becke_octree(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double *out, int64_t nthreads) {
    (void)niter;
    GDFT_SPAN_FN("ints");
    becke_eval_cells(pts, own, npt, atoms, natom, inv_dist, adj, 0.0, out, nthreads);
}
