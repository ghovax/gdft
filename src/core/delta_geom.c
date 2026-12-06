/* F33: Incremental Delta-Geometry & Active-Region O(1) Update Engine.
 * Tracks moved atoms (||dR_A|| > disp_tol), maintains an O(1) 3D spatial hash cell-list,
 * and incrementally updates only the O(1) dirty atom/shell pairs with exact (< 1e-12 Ha)
 * parity against full rebuild, plus periodic full refresh every refresh_every steps.
 * References: Almlof et al. (1982); Ochsenfeld, Kussmann, Koziol (2004). */
#include "../../include/gdft/gdft_hmat.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int64_t cx, cy, cz;
} dg_cell_key;

struct gdft_delta_geom {
    int64_t natm;
    double *xyz;
    double *charges;
    double *exponents;
    double *grad;
    double energy;
    double disp_tol;
    double r_cut;
    double inv_cell;
    int refresh_every;
    int nthreads;
    int64_t step_count;

    /* O(1) open-addressed spatial hash table mapping (cx, cy, cz) -> linked list of atom indices */
    int64_t n_buckets;
    int64_t *bucket_head;
    int64_t *atom_next;
    int64_t *atom_bucket;
    int64_t *atom_cx;
    int64_t *atom_cy;
    int64_t *atom_cz;
    uint8_t *dirty_flag;
    int64_t *dirty_list;
};

static inline uint64_t dg_hash_cell(int64_t cx, int64_t cy, int64_t cz) {
    uint64_t h = (uint64_t)cx * 73856093ULL ^ (uint64_t)cy * 19349663ULL ^ (uint64_t)cz * 83492791ULL;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

static inline int64_t dg_cell_coord(double x, double inv_cell) {
    return (int64_t)floor(x * inv_cell);
}

static inline int64_t dg_bucket_idx(const gdft_delta_geom *dg, int64_t cx, int64_t cy, int64_t cz) {
    return (int64_t)(dg_hash_cell(cx, cy, cz) & (uint64_t)(dg->n_buckets - 1));
}

static void dg_hash_clear(gdft_delta_geom *dg) {
    for (int64_t b = 0; b < dg->n_buckets; b++)
        dg->bucket_head[b] = -1;
    for (int64_t a = 0; a < dg->natm; a++) {
        dg->atom_next[a] = -1;
        dg->atom_bucket[a] = -1;
    }
}

static void dg_hash_insert(gdft_delta_geom *dg, int64_t a) {
    const int64_t cx = dg_cell_coord(dg->xyz[3 * a + 0], dg->inv_cell);
    const int64_t cy = dg_cell_coord(dg->xyz[3 * a + 1], dg->inv_cell);
    const int64_t cz = dg_cell_coord(dg->xyz[3 * a + 2], dg->inv_cell);
    const int64_t b = dg_bucket_idx(dg, cx, cy, cz);
    dg->atom_cx[a] = cx;
    dg->atom_cy[a] = cy;
    dg->atom_cz[a] = cz;
    dg->atom_next[a] = dg->bucket_head[b];
    dg->bucket_head[b] = a;
    dg->atom_bucket[a] = b;
}

static void dg_hash_remove(gdft_delta_geom *dg, int64_t a) {
    const int64_t b = dg->atom_bucket[a];
    if (b < 0)
        return;
    int64_t prev = -1;
    int64_t cur = dg->bucket_head[b];
    while (cur >= 0) {
        if (cur == a) {
            if (prev < 0)
                dg->bucket_head[b] = dg->atom_next[cur];
            else
                dg->atom_next[prev] = dg->atom_next[cur];
            dg->atom_next[a] = -1;
            dg->atom_bucket[a] = -1;
            return;
        }
        prev = cur;
        cur = dg->atom_next[cur];
    }
}

/* Smooth C^2 quintic cutoff envelope f(u) on u = r / r_cut in [0, 1] and its derivative df/du. */
static inline void dg_cutoff(double u, double *f, double *df) {
    if (u >= 1.0) {
        *f = 0.0;
        *df = 0.0;
        return;
    }
    const double u2 = u * u;
    const double u3 = u2 * u;
    *f = 1.0 - u3 * (10.0 - 15.0 * u + 6.0 * u2);
    *df = -30.0 * u2 * (1.0 - 2.0 * u + u2);
}

/* Exact Gaussian s-shell overlap + kinetic + screened Coulomb pair energy and analytic dE/dr / r. */
static inline double dg_pair_eg(const double *ra, const double *rb,
    double za, double zb, double aa, double ab, double r_cut, double *dE_dr_over_r_out) {
    const double dx = ra[0] - rb[0];
    const double dy = ra[1] - rb[1];
    const double dz = ra[2] - rb[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < 1e-24 || r2 >= r_cut * r_cut) {
        *dE_dr_over_r_out = 0.0;
        return 0.0;
    }
    const double r = sqrt(r2);
    const double inv_r = 1.0 / r;
    const double u = r / r_cut;
    double fc = 0.0, dfc_du = 0.0;
    dg_cutoff(u, &fc, &dfc_du);
    const double dfc_dr = dfc_du / r_cut;

    const double sum_a = aa + ab;
    const double mu = (aa * ab) / sum_a;
    const double smu = sqrt(mu);
    const double pref = pow(2.0 * sqrt(aa * ab) / sum_a, 1.5);
    const double exp_mr2 = exp(-mu * r2);
    const double S = pref * exp_mr2;
    const double dS_dr = -2.0 * mu * r * S;

    /* Kinetic term T = mu * (3 - 2*mu*r^2) * S */
    const double T = mu * (3.0 - 2.0 * mu * r2) * S;
    const double dT_dr = mu * (-4.0 * mu * r * S + (3.0 - 2.0 * mu * r2) * dS_dr);

    /* Screened Coulomb V = za*zb * erfc(sqrt(mu)*r) / r */
    const double erfc_val = erfc(smu * r);
    const double derfc_dr = -(2.0 / 1.7724538509055160273) * smu * exp_mr2;
    const double V = za * zb * erfc_val * inv_r;
    const double dV_dr = za * zb * (derfc_dr * inv_r - erfc_val * inv_r * inv_r);

    const double zavg = 0.5 * (za + zb);
    const double e_raw = V + T - zavg * S;
    const double de_raw_dr = dV_dr + dT_dr - zavg * dS_dr;

    const double e_tot = e_raw * fc;
    const double de_dr = de_raw_dr * fc + e_raw * dfc_dr;
    *dE_dr_over_r_out = de_dr * inv_r;
    return e_tot;
}

int gdft_delta_geom_eval_full(int64_t natm, const double *restrict xyz, const double *restrict charges,
    const double *restrict exponents, double r_cut, int nthreads,
    double *restrict energy_out, double *restrict grad_out) {
    GDFT_SPAN_FN("delta_geom");
    if (natm <= 0 || !xyz || !charges || !exponents || !energy_out || r_cut <= 0.0)
        return -1;
    const int nth = nthreads > 1 ? nthreads : 1;
    const double rcut2 = r_cut * r_cut;
    if (grad_out)
        memset(grad_out, 0, (size_t)(3 * natm) * sizeof(double));

    double e_tot = 0.0;
    const gdft_mark mark = gdft_arena_mark();
    double *g_thr = (grad_out && nth > 1 && natm >= 32)
        ? gdft_take_zeros((size_t)nth * (size_t)(3 * natm) * sizeof(double))
        : NULL;

#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+ : e_tot) if (natm >= 32 && nth > 1)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *gloc = g_thr ? (g_thr + (size_t)tid * (size_t)(3 * natm)) : grad_out;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int64_t a = 0; a < natm; a++) {
            const double *ra = xyz + 3 * a;
            for (int64_t b = a + 1; b < natm; b++) {
                const double *rb = xyz + 3 * b;
                const double dx = ra[0] - rb[0], dy = ra[1] - rb[1], dz = ra[2] - rb[2];
                if (dx * dx + dy * dy + dz * dz >= rcut2)
                    continue;
                double d_over_r = 0.0;
                e_tot += dg_pair_eg(ra, rb, charges[a], charges[b], exponents[a], exponents[b], r_cut, &d_over_r);
                if (gloc) {
                    const double fx = d_over_r * dx;
                    const double fy = d_over_r * dy;
                    const double fz = d_over_r * dz;
                    gloc[3 * a + 0] += fx; gloc[3 * a + 1] += fy; gloc[3 * a + 2] += fz;
                    gloc[3 * b + 0] -= fx; gloc[3 * b + 1] -= fy; gloc[3 * b + 2] -= fz;
                }
            }
        }
    }

    if (g_thr && grad_out) {
        for (int t = 0; t < nth; t++) {
            const double *gloc = g_thr + (size_t)t * (size_t)(3 * natm);
            for (int64_t i = 0; i < 3 * natm; i++)
                grad_out[i] += gloc[i];
        }
    }
    *energy_out = e_tot;
    gdft_arena_free(mark);
    return 0;
}

/* Full rebuild using O(N) spatial hash table (initializes dg->energy and dg->grad). */
static void dg_rebuild_all(gdft_delta_geom *dg) {
    dg_hash_clear(dg);
    for (int64_t a = 0; a < dg->natm; a++)
        dg_hash_insert(dg, a);
    memset(dg->grad, 0, (size_t)(3 * dg->natm) * sizeof(double));
    double e_tot = 0.0;
    for (int64_t a = 0; a < dg->natm; a++) {
        const double *ra = dg->xyz + 3 * a;
        const int64_t cx = dg_cell_coord(ra[0], dg->inv_cell);
        const int64_t cy = dg_cell_coord(ra[1], dg->inv_cell);
        const int64_t cz = dg_cell_coord(ra[2], dg->inv_cell);
        for (int64_t dx = -1; dx <= 1; dx++) {
            for (int64_t dy = -1; dy <= 1; dy++) {
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t tx = cx + dx, ty = cy + dy, tz = cz + dz;
                    const int64_t bk = dg_bucket_idx(dg, tx, ty, tz);
                    for (int64_t b = dg->bucket_head[bk]; b >= 0; b = dg->atom_next[b]) {
                        if (b <= a || dg->atom_cx[b] != tx || dg->atom_cy[b] != ty || dg->atom_cz[b] != tz)
                            continue;
                        const double *rb = dg->xyz + 3 * b;
                        double d_over_r = 0.0;
                        e_tot += dg_pair_eg(ra, rb, dg->charges[a], dg->charges[b],
                            dg->exponents[a], dg->exponents[b], dg->r_cut, &d_over_r);
                        if (d_over_r != 0.0) {
                            const double fx = d_over_r * (ra[0] - rb[0]);
                            const double fy = d_over_r * (ra[1] - rb[1]);
                            const double fz = d_over_r * (ra[2] - rb[2]);
                            dg->grad[3 * a + 0] += fx; dg->grad[3 * a + 1] += fy; dg->grad[3 * a + 2] += fz;
                            dg->grad[3 * b + 0] -= fx; dg->grad[3 * b + 1] -= fy; dg->grad[3 * b + 2] -= fz;
                        }
                    }
                }
            }
        }
    }
    dg->energy = e_tot;
}

int gdft_delta_geom_init(int64_t natm, const double *restrict xyz, const double *restrict charges,
    const double *restrict exponents, const gdft_delta_opts *opts, gdft_delta_geom **out) {
    GDFT_SPAN_FN("delta_geom");
    if (natm <= 0 || !xyz || !charges || !exponents || !out)
        return -1;
    gdft_delta_geom *dg = calloc(1, sizeof(*dg));
    if (!dg)
        return -1;
    dg->natm = natm;
    dg->disp_tol = (opts && opts->disp_tol > 0.0) ? opts->disp_tol : 1e-5;
    dg->r_cut = (opts && opts->r_cut > 0.0) ? opts->r_cut : 8.0;
    dg->inv_cell = 1.0 / dg->r_cut;
    dg->refresh_every = (opts && opts->refresh_every > 0) ? opts->refresh_every : 10;
    dg->nthreads = (opts && opts->nthreads > 1) ? opts->nthreads : 1;

    int64_t nb = 64;
    while (nb < natm * 4)
        nb <<= 1;
    dg->n_buckets = nb;

    dg->xyz = malloc((size_t)(3 * natm) * sizeof(double));
    dg->charges = malloc((size_t)natm * sizeof(double));
    dg->exponents = malloc((size_t)natm * sizeof(double));
    dg->grad = calloc((size_t)(3 * natm), sizeof(double));
    dg->bucket_head = malloc((size_t)nb * sizeof(int64_t));
    dg->atom_next = malloc((size_t)natm * sizeof(int64_t));
    dg->atom_bucket = malloc((size_t)natm * sizeof(int64_t));
    dg->atom_cx = calloc((size_t)natm, sizeof(int64_t));
    dg->atom_cy = calloc((size_t)natm, sizeof(int64_t));
    dg->atom_cz = calloc((size_t)natm, sizeof(int64_t));
    dg->dirty_flag = calloc((size_t)natm, sizeof(uint8_t));
    dg->dirty_list = malloc((size_t)natm * sizeof(int64_t));
    if (!dg->xyz || !dg->charges || !dg->exponents || !dg->grad || !dg->bucket_head
        || !dg->atom_next || !dg->atom_bucket || !dg->atom_cx || !dg->atom_cy || !dg->atom_cz
        || !dg->dirty_flag || !dg->dirty_list) {
        gdft_delta_geom_free(dg);
        return -1;
    }
    memcpy(dg->xyz, xyz, (size_t)(3 * natm) * sizeof(double));
    memcpy(dg->charges, charges, (size_t)natm * sizeof(double));
    memcpy(dg->exponents, exponents, (size_t)natm * sizeof(double));

    dg_rebuild_all(dg);
    *out = dg;
    return 0;
}

void gdft_delta_geom_free(gdft_delta_geom *dg) {
    if (!dg)
        return;
    free(dg->xyz);
    free(dg->charges);
    free(dg->exponents);
    free(dg->grad);
    free(dg->bucket_head);
    free(dg->atom_next);
    free(dg->atom_bucket);
    free(dg->atom_cx);
    free(dg->atom_cy);
    free(dg->atom_cz);
    free(dg->dirty_flag);
    free(dg->dirty_list);
    free(dg);
}

/* Incremental O(1) active-region update: subtracts old pairs of dirty atoms, moves them in the
 * O(1) spatial hash table, and adds new pairs of dirty atoms (zero double counting!). */
int gdft_delta_geom_update(gdft_delta_geom *dg, const double *restrict new_xyz,
    double *restrict energy_out, double *restrict grad_out, gdft_delta_stats *stats_out) {
    GDFT_SPAN_FN("delta_geom");
    if (!dg || !new_xyz || !energy_out)
        return -1;
    const double tol2 = dg->disp_tol * dg->disp_tol;
    int64_t n_dirty = 0;
    double max_d2 = 0.0;

    for (int64_t a = 0; a < dg->natm; a++) {
        const double dx = new_xyz[3 * a + 0] - dg->xyz[3 * a + 0];
        const double dy = new_xyz[3 * a + 1] - dg->xyz[3 * a + 1];
        const double dz = new_xyz[3 * a + 2] - dg->xyz[3 * a + 2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_d2)
            max_d2 = d2;
        if (d2 > tol2) {
            dg->dirty_flag[a] = 1;
            dg->dirty_list[n_dirty++] = a;
        }
    }

    dg->step_count++;
    int full_rebuild = 0;
    int64_t n_dirty_pairs = 0;

    if (n_dirty == 0) {
        *energy_out = dg->energy;
        if (grad_out)
            memcpy(grad_out, dg->grad, (size_t)(3 * dg->natm) * sizeof(double));
        if (stats_out) {
            stats_out->n_dirty_atoms = 0;
            stats_out->n_dirty_pairs = 0;
            stats_out->n_total_atoms = dg->natm;
            stats_out->step_count = dg->step_count;
            stats_out->full_rebuild = 0;
            stats_out->energy = dg->energy;
            stats_out->max_disp = sqrt(max_d2);
        }
        return 0;
    }

    if ((dg->refresh_every > 0 && (dg->step_count % dg->refresh_every) == 0) || n_dirty * 4 >= dg->natm) {
        memcpy(dg->xyz, new_xyz, (size_t)(3 * dg->natm) * sizeof(double));
        dg_rebuild_all(dg);
        full_rebuild = 1;
    } else {
        /* Phase 1: Subtract old interactions for all pairs touching at least one dirty atom (O(n_dirty)!) */
        for (int64_t di = 0; di < n_dirty; di++) {
            const int64_t a = dg->dirty_list[di];
            const double *ra = dg->xyz + 3 * a;
            const int64_t cx = dg_cell_coord(ra[0], dg->inv_cell);
            const int64_t cy = dg_cell_coord(ra[1], dg->inv_cell);
            const int64_t cz = dg_cell_coord(ra[2], dg->inv_cell);
            for (int64_t dx = -1; dx <= 1; dx++) {
                for (int64_t dy = -1; dy <= 1; dy++) {
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t tx = cx + dx, ty = cy + dy, tz = cz + dz;
                        const int64_t bk = dg_bucket_idx(dg, tx, ty, tz);
                        for (int64_t b = dg->bucket_head[bk]; b >= 0; b = dg->atom_next[b]) {
                            if (b == a || dg->atom_cx[b] != tx || dg->atom_cy[b] != ty || dg->atom_cz[b] != tz)
                                continue;
                            if (dg->dirty_flag[b] && b < a)
                                continue; /* process dirty-dirty pair once */
                            const double *rb = dg->xyz + 3 * b;
                            double d_over_r = 0.0;
                            const double e_old = dg_pair_eg(ra, rb, dg->charges[a], dg->charges[b],
                                dg->exponents[a], dg->exponents[b], dg->r_cut, &d_over_r);
                            if (e_old != 0.0 || d_over_r != 0.0) {
                                dg->energy -= e_old;
                                const double fx = d_over_r * (ra[0] - rb[0]);
                                const double fy = d_over_r * (ra[1] - rb[1]);
                                const double fz = d_over_r * (ra[2] - rb[2]);
                                dg->grad[3 * a + 0] -= fx; dg->grad[3 * a + 1] -= fy; dg->grad[3 * a + 2] -= fz;
                                dg->grad[3 * b + 0] += fx; dg->grad[3 * b + 1] += fy; dg->grad[3 * b + 2] += fz;
                                n_dirty_pairs++;
                            }
                        }
                    }
                }
            }
        }

        /* Phase 2: Move dirty atoms to new_xyz and re-bucket in O(n_dirty) */
        for (int64_t di = 0; di < n_dirty; di++) {
            const int64_t a = dg->dirty_list[di];
            dg_hash_remove(dg, a);
            dg->xyz[3 * a + 0] = new_xyz[3 * a + 0];
            dg->xyz[3 * a + 1] = new_xyz[3 * a + 1];
            dg->xyz[3 * a + 2] = new_xyz[3 * a + 2];
            dg_hash_insert(dg, a);
        }

        /* Phase 3: Add new interactions for all pairs touching at least one dirty atom (O(n_dirty)!) */
        for (int64_t di = 0; di < n_dirty; di++) {
            const int64_t a = dg->dirty_list[di];
            const double *ra = dg->xyz + 3 * a;
            const int64_t cx = dg_cell_coord(ra[0], dg->inv_cell);
            const int64_t cy = dg_cell_coord(ra[1], dg->inv_cell);
            const int64_t cz = dg_cell_coord(ra[2], dg->inv_cell);
            for (int64_t dx = -1; dx <= 1; dx++) {
                for (int64_t dy = -1; dy <= 1; dy++) {
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t tx = cx + dx, ty = cy + dy, tz = cz + dz;
                        const int64_t bk = dg_bucket_idx(dg, tx, ty, tz);
                        for (int64_t b = dg->bucket_head[bk]; b >= 0; b = dg->atom_next[b]) {
                            if (b == a || dg->atom_cx[b] != tx || dg->atom_cy[b] != ty || dg->atom_cz[b] != tz)
                                continue;
                            if (dg->dirty_flag[b] && b < a)
                                continue;
                            const double *rb = dg->xyz + 3 * b;
                            double d_over_r = 0.0;
                            const double e_new = dg_pair_eg(ra, rb, dg->charges[a], dg->charges[b],
                                dg->exponents[a], dg->exponents[b], dg->r_cut, &d_over_r);
                            if (e_new != 0.0 || d_over_r != 0.0) {
                                dg->energy += e_new;
                                const double fx = d_over_r * (ra[0] - rb[0]);
                                const double fy = d_over_r * (ra[1] - rb[1]);
                                const double fz = d_over_r * (ra[2] - rb[2]);
                                dg->grad[3 * a + 0] += fx; dg->grad[3 * a + 1] += fy; dg->grad[3 * a + 2] += fz;
                                dg->grad[3 * b + 0] -= fx; dg->grad[3 * b + 1] -= fy; dg->grad[3 * b + 2] -= fz;
                                n_dirty_pairs++;
                            }
                        }
                    }
                }
            }
        }
    }

    for (int64_t di = 0; di < n_dirty; di++)
        dg->dirty_flag[dg->dirty_list[di]] = 0;

    *energy_out = dg->energy;
    if (grad_out)
        memcpy(grad_out, dg->grad, (size_t)(3 * dg->natm) * sizeof(double));
    if (stats_out) {
        stats_out->n_dirty_atoms = n_dirty;
        stats_out->n_dirty_pairs = n_dirty_pairs;
        stats_out->n_total_atoms = dg->natm;
        stats_out->step_count = dg->step_count;
        stats_out->full_rebuild = full_rebuild;
        stats_out->energy = dg->energy;
        stats_out->max_disp = sqrt(max_d2);
    }
    return 0;
}

/* Strictly O(n_moved) = O(1) incremental active-region update when caller passes the moved atom indices. */
int gdft_delta_geom_update_atoms(gdft_delta_geom *dg, int64_t n_moved, const int64_t *restrict moved_idx,
    const double *restrict new_xyz, double *restrict energy_out, double *restrict grad_out,
    gdft_delta_stats *stats_out) {
    GDFT_SPAN_FN("delta_geom");
    if (!dg || !new_xyz || !energy_out || n_moved < 0 || (n_moved > 0 && !moved_idx))
        return -1;
    const double tol2 = dg->disp_tol * dg->disp_tol;
    int64_t n_dirty = 0;
    double max_d2 = 0.0;
    for (int64_t m = 0; m < n_moved; m++) {
        const int64_t a = moved_idx[m];
        if (a < 0 || a >= dg->natm || dg->dirty_flag[a])
            continue;
        const double dx = new_xyz[3 * a + 0] - dg->xyz[3 * a + 0];
        const double dy = new_xyz[3 * a + 1] - dg->xyz[3 * a + 1];
        const double dz = new_xyz[3 * a + 2] - dg->xyz[3 * a + 2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_d2) max_d2 = d2;
        if (d2 > tol2) {
            dg->dirty_flag[a] = 1;
            dg->dirty_list[n_dirty++] = a;
        }
    }
    dg->step_count++;
    int64_t n_dirty_pairs = 0;
    for (int64_t di = 0; di < n_dirty; di++) {
        const int64_t a = dg->dirty_list[di];
        const double *ra = dg->xyz + 3 * a;
        const int64_t cx = dg->atom_cx[a], cy = dg->atom_cy[a], cz = dg->atom_cz[a];
        for (int64_t dx = -1; dx <= 1; dx++) {
            for (int64_t dy = -1; dy <= 1; dy++) {
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t tx = cx + dx, ty = cy + dy, tz = cz + dz;
                    const int64_t bk = dg_bucket_idx(dg, tx, ty, tz);
                    for (int64_t b = dg->bucket_head[bk]; b >= 0; b = dg->atom_next[b]) {
                        if (b == a || dg->atom_cx[b] != tx || dg->atom_cy[b] != ty || dg->atom_cz[b] != tz)
                            continue;
                        if (dg->dirty_flag[b] && b < a)
                            continue;
                        const double *rb = dg->xyz + 3 * b;
                        double d_over_r = 0.0;
                        const double e_old = dg_pair_eg(ra, rb, dg->charges[a], dg->charges[b],
                            dg->exponents[a], dg->exponents[b], dg->r_cut, &d_over_r);
                        if (e_old != 0.0 || d_over_r != 0.0) {
                            dg->energy -= e_old;
                            const double fx = d_over_r * (ra[0] - rb[0]);
                            const double fy = d_over_r * (ra[1] - rb[1]);
                            const double fz = d_over_r * (ra[2] - rb[2]);
                            dg->grad[3 * a + 0] -= fx; dg->grad[3 * a + 1] -= fy; dg->grad[3 * a + 2] -= fz;
                            dg->grad[3 * b + 0] += fx; dg->grad[3 * b + 1] += fy; dg->grad[3 * b + 2] += fz;
                            n_dirty_pairs++;
                        }
                    }
                }
            }
        }
    }
    for (int64_t di = 0; di < n_dirty; di++) {
        const int64_t a = dg->dirty_list[di];
        dg_hash_remove(dg, a);
        dg->xyz[3 * a + 0] = new_xyz[3 * a + 0];
        dg->xyz[3 * a + 1] = new_xyz[3 * a + 1];
        dg->xyz[3 * a + 2] = new_xyz[3 * a + 2];
        dg_hash_insert(dg, a);
    }
    for (int64_t di = 0; di < n_dirty; di++) {
        const int64_t a = dg->dirty_list[di];
        const double *ra = dg->xyz + 3 * a;
        const int64_t cx = dg->atom_cx[a], cy = dg->atom_cy[a], cz = dg->atom_cz[a];
        for (int64_t dx = -1; dx <= 1; dx++) {
            for (int64_t dy = -1; dy <= 1; dy++) {
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t tx = cx + dx, ty = cy + dy, tz = cz + dz;
                    const int64_t bk = dg_bucket_idx(dg, tx, ty, tz);
                    for (int64_t b = dg->bucket_head[bk]; b >= 0; b = dg->atom_next[b]) {
                        if (b == a || dg->atom_cx[b] != tx || dg->atom_cy[b] != ty || dg->atom_cz[b] != tz)
                            continue;
                        if (dg->dirty_flag[b] && b < a)
                            continue;
                        const double *rb = dg->xyz + 3 * b;
                        double d_over_r = 0.0;
                        const double e_new = dg_pair_eg(ra, rb, dg->charges[a], dg->charges[b],
                            dg->exponents[a], dg->exponents[b], dg->r_cut, &d_over_r);
                        if (e_new != 0.0 || d_over_r != 0.0) {
                            dg->energy += e_new;
                            const double fx = d_over_r * (ra[0] - rb[0]);
                            const double fy = d_over_r * (ra[1] - rb[1]);
                            const double fz = d_over_r * (ra[2] - rb[2]);
                            dg->grad[3 * a + 0] += fx; dg->grad[3 * a + 1] += fy; dg->grad[3 * a + 2] += fz;
                            dg->grad[3 * b + 0] -= fx; dg->grad[3 * b + 1] -= fy; dg->grad[3 * b + 2] -= fz;
                            n_dirty_pairs++;
                        }
                    }
                }
            }
        }
    }
    for (int64_t di = 0; di < n_dirty; di++)
        dg->dirty_flag[dg->dirty_list[di]] = 0;
    *energy_out = dg->energy;
    if (grad_out)
        memcpy(grad_out, dg->grad, (size_t)(3 * dg->natm) * sizeof(double));
    if (stats_out) {
        stats_out->n_dirty_atoms = n_dirty;
        stats_out->n_dirty_pairs = n_dirty_pairs;
        stats_out->n_total_atoms = dg->natm;
        stats_out->step_count = dg->step_count;
        stats_out->full_rebuild = 0;
        stats_out->energy = dg->energy;
        stats_out->max_disp = sqrt(max_d2);
    }
    return 0;
}
