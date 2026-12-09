/* Becke-partitioned atom-centred quadrature, Morton-ordered and blocked. */
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"
#include "priv.h"
#include "../../include/gdft/gdft_parallel.h"
#include "tbls.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t code;
    int32_t idx;
} morton_t;

#define _GRID_PI 3.14159265358979323846
static const double _GRID_COSX_WT_CUT = 1e-9;
static const double _GRID_COSX_AO_CUT = 1e-6;
static const double _GRID_COSX_BECKE_CUT = 1e-11;
enum {
    _GRID_RAD_COSX_R3 = 12,
    _GRID_RAD_COSX_R4 = 20,
    _GRID_RAD_COSX_R5 = 25,
    _GRID_RAD_STD_R3 = 37,
    _GRID_RAD_STD_R4 = 60,
    _GRID_RAD_STD_R5 = 70
};
static const double _GRID_PRUNE_FAR_6 = 13.0;
static const double _GRID_PRUNE_CORE_6 = 0.08;
static const double _GRID_PRUNE_FAR_26 = 9.5;
static const double _GRID_PRUNE_CORE_26 = 0.18;
static const double _GRID_PRUNE_FAR_110 = 6.5;
static const double _GRID_PRUNE_CORE_110 = 0.32;
static const double _GRID_PRUNE_FAR_194_H = 5.0;
static const double _GRID_PRUNE_FAR_194_X = 4.5;
static const double _GRID_COSX_SCF_FAR_6 = 7.0;
static const double _GRID_COSX_SCF_CORE_6 = 0.30;
static const double _GRID_COSX_SCF_FAR_26 = 4.2;
static const double _GRID_COSX_SCF_CORE_26 = 0.65;
static const double _GRID_COSX_SCF_FAR_50 = 2.8;
static const double _GRID_COSX_SCF_CORE_50 = 1.00;
static const double _GRID_COSX_FIN_FAR_6 = 11.5;
static const double _GRID_COSX_FIN_CORE_6 = 0.08;
static const double _GRID_COSX_FIN_FAR_26 = 8.5;
static const double _GRID_COSX_FIN_CORE_26 = 0.16;
static const double _GRID_COSX_FIN_FAR_50 = 6.5;
static const double _GRID_COSX_FIN_CORE_50 = 0.26;
static const double _GRID_COSX_FIN_FAR_110 = 5.0;
static const double _GRID_COSX_FIN_CORE_110 = 0.38;
static const double _GRID_COSX_FIN_FAR_194 = 3.8;
static const double _GRID_COSX_FIN_CORE_194 = 0.55;
static const double _LEB50[50][4];
static const double _LEB74[74][4];

/* 30-bit 3D Hilbert curve index (Skilling, 10 bits per axis) for compact spatial grid blocks. */
static inline uint32_t hilbert3d(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t c[3] = { x, y, z };
    for (uint32_t q = 1u << 9; q > 1u; q >>= 1) {
        const uint32_t p = q - 1u;
        for (int i = 0; i < 3; i++) {
            if (c[i] & q)
                c[0] ^= p;
            else {
                const uint32_t t = (c[0] ^ c[i]) & p;
                c[0] ^= t;
                c[i] ^= t;
            }
        }
    }
    c[1] ^= c[0];
    c[2] ^= c[1];
    uint32_t t = 0u;
    for (uint32_t q = 1u << 9; q > 1u; q >>= 1)
        if (c[2] & q)
            t ^= q - 1u;
    c[0] ^= t;
    c[1] ^= t;
    c[2] ^= t;
    uint32_t code = 0u;
    for (int b = 9; b >= 0; b--)
        code = (code << 3) | (((c[0] >> b) & 1u) << 2) | (((c[1] >> b) & 1u) << 1) | ((c[2] >> b) & 1u);
    return code;
}

/* Parallel stable 3-pass LSD radix sort over 30-bit Morton codes; returns whichever buffer holds the result. */
static morton_t *rsort(morton_t *items, morton_t *spare, int64_t cnt, int nthreads) {
    enum { BITS = 10,
        BINS = 1 << BITS,
        PASSES = 3 };
    const int nth = nthreads > 1 ? nthreads : 1;
    if (cnt <= 1)
        return items;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *hist = gdft_take((size_t)nth * BINS * sizeof(int64_t));
    if (!hist) {
        gdft_arena_free(mark);
        return items;
    }
#pragma omp parallel num_threads(nth)
    {
        const int tid =
gdft_tid();
        const int64_t c0 = (cnt * tid) / nth;
        const int64_t c1 = (cnt * (tid + 1)) / nth;
        int64_t *my = hist + (size_t)tid * BINS;
        morton_t *src = items, *dst = spare;
        for (int pass = 0; pass < PASSES; pass++) {
            const int shft = pass * BITS;
            memset(my, 0, BINS * sizeof(int64_t));
            for (int64_t i = c0; i < c1; i++)
                my[(src[i].code >> shft) & (BINS - 1)]++;
#pragma omp barrier
#pragma omp single
            {
                int64_t at = 0;
                for (int bin = 0; bin < BINS; bin++) {
                    for (int t = 0; t < nth; t++) {
                        const int64_t held = hist[(size_t)t * BINS + bin];
                        hist[(size_t)t * BINS + bin] = at;
                        at += held;
                    }
                }
            }
            for (int64_t i = c0; i < c1; i++) {
                const uint32_t b = (src[i].code >> shft) & (BINS - 1);
                dst[my[b]++] = src[i];
            }
#pragma omp barrier
            morton_t *swap = src;
            src = dst;
            dst = swap;
        }
    }
    if (PASSES & 1) {
        morton_t *swap = items;
        items = spare;
        spare = swap;
    }
    gdft_arena_free(mark);
    return items;
}

void gdft_grid_free(gdft_grid *g) {
    free(g->pts);
    free(g->wts);
    free(g->cache);
    free(g->blks);
    free(g->act);
    free(g->fns);
    free(g->starts);
    free(g->offs);
}

/* radial node counts of hydrogen and of heavier atoms, and the angular rule of the unpruned shells */
typedef struct {
    int rad_h, rad_x, nang;
    const double (*ang)[4];
    int unpruned; /* 0 = XC prune, 1 = unpruned, 2 = COSX SCF prune, 3 = COSX final prune */
} qgrid_t;

/* Radial shell count by periodic-table row. */
static inline int rad_count(const qgrid_t *q, int z) {
    if (q->unpruned >= 2) {
        if (z <= 2)
            return q->rad_h;
        if (z <= 10)
            return q->rad_x;
        if (z <= 18)
            return q->rad_x + _GRID_RAD_COSX_R3;
        if (z <= 36)
            return q->rad_x + _GRID_RAD_COSX_R4;
        return q->rad_x + _GRID_RAD_COSX_R5;
    }
    if (z <= 2)
        return q->rad_h;
    if (z <= 10)
        return q->rad_x;
    if (z <= 18)
        return q->rad_x + _GRID_RAD_STD_R3;
    if (z <= 36)
        return q->rad_x + _GRID_RAD_STD_R4;
    return q->rad_x + _GRID_RAD_STD_R5;
}

/* Bragg-Slater radial-zone angular pruning across all elements: keeps full angular
 * order in bonding/valence shells while pruning spherical core and exponential tail. */
static inline int prune_nang(int z, double r, double ra, int full_nang) {
    const double o1 = z <= 2 ? _GRID_PRUNE_FAR_194_H : _GRID_PRUNE_FAR_194_X;
    if (r > _GRID_PRUNE_FAR_6 * ra || (z <= 18 && r < _GRID_PRUNE_CORE_6 * ra))
        return 6 < full_nang ? 6 : full_nang;
    if (r > _GRID_PRUNE_FAR_26 * ra || (z <= 18 && r < _GRID_PRUNE_CORE_26 * ra))
        return 26 < full_nang ? 26 : full_nang;
    if (full_nang > 110 && (r > _GRID_PRUNE_FAR_110 * ra || (z <= 18 && r < _GRID_PRUNE_CORE_110 * ra)))
        return 110;
    if (full_nang > 194 && r > o1 * ra)
        return 194;
    return full_nang;
}

/* Bragg-Slater radial-zone angular pruning tailored for seminumerical COSX exchange. */
static inline int prune_cosx_nang(int mode, int z, double r, double ra, int full_nang) {
    if (mode == 2) {
        if (r > _GRID_COSX_SCF_FAR_6 * ra || (z <= 18 && r < _GRID_COSX_SCF_CORE_6 * ra))
            return 6 < full_nang ? 6 : full_nang;
        if (r > _GRID_COSX_SCF_FAR_26 * ra || (z <= 18 && r < _GRID_COSX_SCF_CORE_26 * ra))
            return 26 < full_nang ? 26 : full_nang;
        if (full_nang > 50 && (r > _GRID_COSX_SCF_FAR_50 * ra || (z <= 18 && r < _GRID_COSX_SCF_CORE_50 * ra)))
            return 50;
        return full_nang;
    }
    if (r > _GRID_COSX_FIN_FAR_6 * ra || (z <= 18 && r < _GRID_COSX_FIN_CORE_6 * ra))
        return 6 < full_nang ? 6 : full_nang;
    if (r > _GRID_COSX_FIN_FAR_26 * ra || (z <= 18 && r < _GRID_COSX_FIN_CORE_26 * ra))
        return 26 < full_nang ? 26 : full_nang;
    if (full_nang > 50 && (r > _GRID_COSX_FIN_FAR_50 * ra || (z <= 18 && r < _GRID_COSX_FIN_CORE_50 * ra)))
        return 50;
    if (full_nang > 110 && (r > _GRID_COSX_FIN_FAR_110 * ra || (z <= 18 && r < _GRID_COSX_FIN_CORE_110 * ra)))
        return 110;
    if (full_nang > 194 && (r > _GRID_COSX_FIN_FAR_194 * ra || (z <= 18 && r < _GRID_COSX_FIN_CORE_194 * ra)))
        return 194;
    return full_nang;
}

static inline int shell_nang(const qgrid_t *q, int z, double r, double ra) {
    if (q->unpruned == 1)
        return q->nang;
    if (q->unpruned >= 2)
        return prune_cosx_nang(q->unpruned, z, r, ra, q->nang);
    return prune_nang(z, r, ra, q->nang);
}

int gdft_xc_select_cache(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, double cut,
    size_t cache_bytes, int64_t *restrict tmp_fns, int64_t *restrict act, int64_t *restrict starts,
    int64_t *restrict offs, int64_t **fns_out, double **cache_out);

void gdft_becke_cut(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double becke_cut, double *out, int64_t nthreads);

static void mkgrid_cfg(gdft_grid *g, const gdft_mol *m, const qgrid_t *q, int cache_ord,
    double wt_cut, double ao_cut, double becke_cut, size_t cache_bytes, int nthreads) {
    GDFT_SPAN_FN("drv");
    memset(g, 0, sizeof(*g));
    const int nth = nthreads > 0 ? nthreads : 1;
    const double ln2 = log(2.0);
    const gdft_mark amark = gdft_arena_mark();
    int64_t *atom_off = gdft_take((size_t)(m->natm + 1) * sizeof(int64_t));
    atom_off[0] = 0;
    for (int a = 0; a < m->natm; a++) {
        const int nrad = rad_count(q, m->z[a]);
        const double ra = (double)bs_rad(m->z[a]);
        const double step = _GRID_PI / (double)(nrad + 1);
        int64_t cnt = 0;
        for (int ir = 1; ir <= nrad; ir++) {
            const double node = cos(step * (double)ir);
            const double r = -pow(1.0 + node, 0.6) * log((1.0 - node) / 2.0) / ln2;
            cnt += shell_nang(q, m->z[a], r, ra);
        }
        atom_off[a + 1] = atom_off[a] + cnt;
    }
    const int64_t np_raw = atom_off[m->natm];
    double *raw_pts = gdft_take((size_t)(3 * np_raw) * sizeof(double));
    double *raw_wts = gdft_take((size_t)np_raw * sizeof(double));
    int64_t *raw_own = gdft_take((size_t)np_raw * sizeof(int64_t));
    /* Exact 26-point Lebedev (L=7) weights for core/far-tail radial pruning (reuses LEB_PTS[0..25]). */
    static const double LEB26_W[3] = {
        4.0 * _GRID_PI / 21.0,
        4.0 * _GRID_PI * 4.0 / 105.0,
        4.0 * _GRID_PI * 9.0 / 280.0
    };
    static const double LEB6_W = 4.0 * _GRID_PI / 6.0;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(dynamic, 1) nowait
        for (int a = 0; a < m->natm; a++) {
            int64_t pos = atom_off[a];
            const int nrad = rad_count(q, m->z[a]);
            const double ra = (double)bs_rad(m->z[a]);
            const double step = _GRID_PI / (double)(nrad + 1);
            const double ax = m->xyz_f[3 * a + 0];
            const double ay = m->xyz_f[3 * a + 1];
            const double az = m->xyz_f[3 * a + 2];
            for (int ir = 1; ir <= nrad; ir++) {
                const double ang = step * (double)ir;
                const double node = cos(ang);
                const double p06 = pow(1.0 + node, 0.6);
                const double logt = log((1.0 - node) / 2.0);
                const double r = -p06 * logt / ln2;
                const double dr = step * sin(ang) * p06 / ln2 * (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
                const double wr = r * r * dr;
                const int nang = shell_nang(q, m->z[a], r, ra);
                const double (*rule)[4] = (nang == 6 || nang == 26 || nang == 194) ? LEB_PTS
                    : (nang == 50 ? _LEB50 : (nang == 74 ? _LEB74 : (nang == 110 ? LEBC : q->ang)));
                for (int il = 0; il < nang; il++) {
                    const double aw = (nang == 6) ? LEB6_W
                                                  : (nang == 26 ? (il < 6 ? LEB26_W[0] : (il < 18 ? LEB26_W[1] : LEB26_W[2]))
                                                                : rule[il][3]);
                    raw_pts[3 * pos + 0] = ax + r * rule[il][0];
                    raw_pts[3 * pos + 1] = ay + r * rule[il][1];
                    raw_pts[3 * pos + 2] = az + r * rule[il][2];
                    raw_wts[pos] = wr * aw;
                    raw_own[pos] = a;
                    pos++;
                }
            }
        }
    }

    const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
    double *inv_dist = gdft_take_zeros((size_t)nn_atm * sizeof(double));
    double *adjust = gdft_take_zeros((size_t)nn_atm * sizeof(double));
    for (int a = 0; a < m->natm; a++) {
        const double ra = bs_rad(m->z[a]);
        for (int b = 0; b < m->natm; b++) {
            if (a == b)
                continue;
            const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            inv_dist[a * m->natm + b] = d > 1e-12 ? 1.0 / d : 0.0;
            const double rb = bs_rad(m->z[b]);
            const double chi = sqrt(ra / rb);
            const double u = (chi - 1.0) / (chi + 1.0);
            double aab = u / (u * u - 1.0);
            if (aab > 0.5)
                aab = 0.5;
            if (aab < -0.5)
                aab = -0.5;
            adjust[a * m->natm + b] = aab;
        }
    }
    double *becke_w = gdft_take((size_t)np_raw * sizeof(double));
    gdft_becke_cut(raw_pts, raw_own, np_raw, m->xyz_f, m->natm, inv_dist, adjust, 3, becke_cut, becke_w, nth);

    /* Parallel two-pass compaction + bounding box reduction */
    int64_t *tcnt = gdft_take_zeros((size_t)(nth + 1) * sizeof(int64_t));
    double *tmin = gdft_take((size_t)(3 * nth) * sizeof(double));
    double *tmax = gdft_take((size_t)(3 * nth) * sizeof(double));
#pragma omp parallel num_threads(nth)
    {
        const int tid =
gdft_tid();
        const int64_t i0 = (np_raw * tid) / nth;
        const int64_t i1 = (np_raw * (tid + 1)) / nth;
        int64_t k = 0;
        double lo0 = 1e30, lo1 = 1e30, lo2 = 1e30;
        double hi0 = -1e30, hi1 = -1e30, hi2 = -1e30;
        for (int64_t i = i0; i < i1; i++) {
            const double w = raw_wts[i] * becke_w[i];
            if (w > wt_cut) {
                k++;
                const double x = raw_pts[3 * i + 0];
                const double y = raw_pts[3 * i + 1];
                const double z = raw_pts[3 * i + 2];
                if (x < lo0) lo0 = x;
                if (x > hi0) hi0 = x;
                if (y < lo1) lo1 = y;
                if (y > hi1) hi1 = y;
                if (z < lo2) lo2 = z;
                if (z > hi2) hi2 = z;
            }
        }
        tcnt[tid + 1] = k;
        tmin[3 * tid + 0] = lo0;
        tmin[3 * tid + 1] = lo1;
        tmin[3 * tid + 2] = lo2;
        tmax[3 * tid + 0] = hi0;
        tmax[3 * tid + 1] = hi1;
        tmax[3 * tid + 2] = hi2;
    }
    double pmin[3] = { 1e30, 1e30, 1e30 }, pmax[3] = { -1e30, -1e30, -1e30 };
    for (int t = 0; t < nth; t++) {
        tcnt[t + 1] += tcnt[t];
        for (int k = 0; k < 3; k++) {
            if (tmin[3 * t + k] < pmin[k]) pmin[k] = tmin[3 * t + k];
            if (tmax[3 * t + k] > pmax[k]) pmax[k] = tmax[3 * t + k];
        }
    }
    const int64_t nkeep = tcnt[nth];
    double *keep_pts = gdft_take((size_t)(3 * nkeep) * sizeof(double));
    double *keep_wts = gdft_take((size_t)nkeep * sizeof(double));
    double *keep_rad = gdft_take((size_t)nkeep * sizeof(double));
    int64_t *keep_own = gdft_take((size_t)nkeep * sizeof(int64_t));
    morton_t *items = gdft_take((size_t)(2 * nkeep) * sizeof(morton_t));
    double scl[3];
    for (int k = 0; k < 3; k++) {
        const double sp = pmax[k] - pmin[k];
        scl[k] = sp > 1e-12 ? 1023.0 / sp : 0.0;
    }
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
        const int tid =
gdft_tid();
        const int64_t i0 = (np_raw * tid) / nth;
        const int64_t i1 = (np_raw * (tid + 1)) / nth;
        int64_t dst = tcnt[tid];
        for (int64_t i = i0; i < i1; i++) {
            const double w = raw_wts[i] * becke_w[i];
            if (w > wt_cut) {
                const double x = raw_pts[3 * i + 0];
                const double y = raw_pts[3 * i + 1];
                const double z = raw_pts[3 * i + 2];
                keep_pts[3 * dst + 0] = x;
                keep_pts[3 * dst + 1] = y;
                keep_pts[3 * dst + 2] = z;
                keep_wts[dst] = w;
                keep_rad[dst] = raw_wts[i];
                keep_own[dst] = raw_own[i];
                const double fx = (x - pmin[0]) * scl[0];
                const double fy = (y - pmin[1]) * scl[1];
                const double fz = (z - pmin[2]) * scl[2];
                const uint32_t ix = fx <= 0.0 ? 0u : fx >= 1023.0 ? 1023u : (uint32_t)fx;
                const uint32_t iy = fy <= 0.0 ? 0u : fy >= 1023.0 ? 1023u : (uint32_t)fy;
                const uint32_t iz = fz <= 0.0 ? 0u : fz >= 1023.0 ? 1023u : (uint32_t)fz;
                items[dst].code = hilbert3d(ix, iy, iz);
                items[dst].idx = (int32_t)dst;
                dst++;
            }
        }
    }
    const morton_t *order = rsort(items, items + nkeep, nkeep, nth);

    g->npt = nkeep;
    g->pts = malloc((size_t)(3 * nkeep) * sizeof(double));
    /* wts layout: [0..nkeep) total weights, [nkeep..2*nkeep) rad_wts, [2*nkeep..+nn_atm) inv_dist, [+nn_atm..+2*nn_atm) adjust */
    g->wts = malloc((size_t)(2 * nkeep + 2 * nn_atm) * sizeof(double));
    const int64_t CHUNK = 128;
    g->nblk = (nkeep + CHUNK - 1) / CHUNK;
    /* blks layout: [0..nblk] block offsets, [nblk+1..nblk+1+nkeep) owner atom index per point */
    g->blks = malloc((size_t)(g->nblk + 1 + nkeep) * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblk; b++)
        g->blks[b] = b * CHUNK;
    g->blks[g->nblk] = nkeep;
    int64_t *own_dst = g->blks + g->nblk + 1;
    double *rad_dst = g->wts + nkeep;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < nkeep; i++) {
            const int64_t src = order[i].idx;
            g->pts[3 * i + 0] = keep_pts[3 * src + 0];
            g->pts[3 * i + 1] = keep_pts[3 * src + 1];
            g->pts[3 * i + 2] = keep_pts[3 * src + 2];
            g->wts[i] = keep_wts[src];
            rad_dst[i] = keep_rad[src];
            own_dst[i] = keep_own[src];
        }
    }
    memcpy(g->wts + 2 * nkeep, inv_dist, (size_t)nn_atm * sizeof(double));
    memcpy(g->wts + 2 * nkeep + nn_atm, adjust, (size_t)nn_atm * sizeof(double));
    gdft_arena_free(amark);

    g->act = calloc((size_t)g->nblk, sizeof(int64_t));
    g->starts = calloc((size_t)g->nblk, sizeof(int64_t));
    g->offs = malloc((size_t)g->nblk * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblk; b++)
        g->starts[b] = b * m->nao;
    const gdft_mark fmark = gdft_arena_mark();
    int64_t *tmp_fns = gdft_take((size_t)(g->nblk * m->nao) * sizeof(int64_t));
    g->xc_grid = (gdft_xcgrid) { g->nblk, g->blks, g->pts, g->wts, g->act, tmp_fns, g->starts, g->offs, NULL, cache_ord };
    const int sc_err = gdft_xc_select_cache(&m->xc_basis, &g->xc_grid, nth, ao_cut, cache_bytes, tmp_fns, g->act, g->starts, g->offs, &g->fns, &g->cache);
    gdft_arena_free(fmark);
    if (sc_err) {
        gdft_grid_free(g);
        memset(g, 0, sizeof(*g));
        return;
    }
    g->xc_grid.fns = g->fns;
    g->xc_grid.cache = g->cache;
}

static const double LEB302[302][4];

static void grid_resolve_cuts(const gdft_job *job, double *wt_cut, double *ao_cut, double *bcut) {
    gdft_job def;
    gdft_job_init(&def);
    *wt_cut = (job && job->grid_prune_tol > 0.0) ? job->grid_prune_tol : def.grid_prune_tol;
    *ao_cut = (job && job->xc_ao_cut > 0.0) ? job->xc_ao_cut : def.xc_ao_cut;
    *bcut = (job && job->becke_cut > 0.0) ? job->becke_cut : def.becke_cut;
}

static void mkgrid(gdft_grid *g, const gdft_mol *m, const qgrid_t *q, int cache_ord, int nthreads) {
    double wt_cut, ao_cut, bcut;
    grid_resolve_cuts(NULL, &wt_cut, &ao_cut, &bcut);
    mkgrid_cfg(g, m, q, cache_ord, wt_cut, ao_cut, bcut, 0, nthreads);
}

void gdft_grid_init(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads) {
    const qgrid_t fine = { 50, 75, 302, LEB302, 0 };
    mkgrid(g, m, &fine, cache_ord, nthreads);
}

void gdft_grid_cinit(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads) {
    const qgrid_t coarse = { 35, 35, LEBC_N, LEBC, 0 };
    mkgrid(g, m, &coarse, cache_ord, nthreads);
}

static const double _LEB50[50][4] = {
    { 1, 0, 0, 0.15957296018233871 },
    { -1, 0, 0, 0.15957296018233871 },
    { 0, 1, 0, 0.15957296018233871 },
    { 0, -1, 0, 0.15957296018233871 },
    { 0, 0, 1, 0.15957296018233871 },
    { 0, 0, -1, 0.15957296018233871 },
    { 0, 0.70710678118654757, 0.70710678118654757, 0.28368526254637988 },
    { 0, -0.70710678118654757, 0.70710678118654757, 0.28368526254637988 },
    { 0, 0.70710678118654757, -0.70710678118654757, 0.28368526254637988 },
    { 0, -0.70710678118654757, -0.70710678118654757, 0.28368526254637988 },
    { 0.70710678118654757, 0, 0.70710678118654757, 0.28368526254637988 },
    { -0.70710678118654757, 0, 0.70710678118654757, 0.28368526254637988 },
    { 0.70710678118654757, 0, -0.70710678118654757, 0.28368526254637988 },
    { -0.70710678118654757, 0, -0.70710678118654757, 0.28368526254637988 },
    { 0.70710678118654757, 0.70710678118654757, 0, 0.28368526254637988 },
    { -0.70710678118654757, 0.70710678118654757, 0, 0.28368526254637988 },
    { 0.70710678118654757, -0.70710678118654757, 0, 0.28368526254637988 },
    { -0.70710678118654757, -0.70710678118654757, 0, 0.28368526254637988 },
    { 0.57735026918962573, 0.57735026918962573, 0.57735026918962573, 0.26507188014663879 },
    { -0.57735026918962573, 0.57735026918962573, 0.57735026918962573, 0.26507188014663879 },
    { 0.57735026918962573, -0.57735026918962573, 0.57735026918962573, 0.26507188014663879 },
    { -0.57735026918962573, -0.57735026918962573, 0.57735026918962573, 0.26507188014663879 },
    { 0.57735026918962573, 0.57735026918962573, -0.57735026918962573, 0.26507188014663879 },
    { -0.57735026918962573, 0.57735026918962573, -0.57735026918962573, 0.26507188014663879 },
    { 0.57735026918962573, -0.57735026918962573, -0.57735026918962573, 0.26507188014663879 },
    { -0.57735026918962573, -0.57735026918962573, -0.57735026918962573, 0.26507188014663879 },
    { 0.30151134457776357, 0.30151134457776357, 0.90453403373329089, 0.25350561089731127 },
    { -0.30151134457776357, 0.30151134457776357, 0.90453403373329089, 0.25350561089731127 },
    { 0.30151134457776357, -0.30151134457776357, 0.90453403373329089, 0.25350561089731127 },
    { -0.30151134457776357, -0.30151134457776357, 0.90453403373329089, 0.25350561089731127 },
    { 0.30151134457776357, 0.30151134457776357, -0.90453403373329089, 0.25350561089731127 },
    { -0.30151134457776357, 0.30151134457776357, -0.90453403373329089, 0.25350561089731127 },
    { 0.30151134457776357, -0.30151134457776357, -0.90453403373329089, 0.25350561089731127 },
    { -0.30151134457776357, -0.30151134457776357, -0.90453403373329089, 0.25350561089731127 },
    { 0.30151134457776357, 0.90453403373329089, 0.30151134457776357, 0.25350561089731127 },
    { -0.30151134457776357, 0.90453403373329089, 0.30151134457776357, 0.25350561089731127 },
    { 0.30151134457776357, -0.90453403373329089, 0.30151134457776357, 0.25350561089731127 },
    { -0.30151134457776357, -0.90453403373329089, 0.30151134457776357, 0.25350561089731127 },
    { 0.30151134457776357, 0.90453403373329089, -0.30151134457776357, 0.25350561089731127 },
    { -0.30151134457776357, 0.90453403373329089, -0.30151134457776357, 0.25350561089731127 },
    { 0.30151134457776357, -0.90453403373329089, -0.30151134457776357, 0.25350561089731127 },
    { -0.30151134457776357, -0.90453403373329089, -0.30151134457776357, 0.25350561089731127 },
    { 0.90453403373329089, 0.30151134457776357, 0.30151134457776357, 0.25350561089731127 },
    { -0.90453403373329089, 0.30151134457776357, 0.30151134457776357, 0.25350561089731127 },
    { 0.90453403373329089, -0.30151134457776357, 0.30151134457776357, 0.25350561089731127 },
    { -0.90453403373329089, -0.30151134457776357, 0.30151134457776357, 0.25350561089731127 },
    { 0.90453403373329089, 0.30151134457776357, -0.30151134457776357, 0.25350561089731127 },
    { -0.90453403373329089, 0.30151134457776357, -0.30151134457776357, 0.25350561089731127 },
    { 0.90453403373329089, -0.30151134457776357, -0.30151134457776357, 0.25350561089731127 },
    { -0.90453403373329089, -0.30151134457776357, -0.30151134457776357, 0.25350561089731127 },
};

static const double _LEB74[74][4] = {
    { 1, 0, 0, 0.0064473923305995431 },
    { -1, 0, 0, 0.0064473923305995431 },
    { 0, 1, 0, 0.0064473923305995431 },
    { 0, -1, 0, 0.0064473923305995431 },
    { 0, 0, 1, 0.0064473923305995431 },
    { 0, 0, -1, 0.0064473923305995431 },
    { 0, 0.70710678118654757, 0.70710678118654757, 0.20865289186971622 },
    { 0, -0.70710678118654757, 0.70710678118654757, 0.20865289186971622 },
    { 0, 0.70710678118654757, -0.70710678118654757, 0.20865289186971622 },
    { 0, -0.70710678118654757, -0.70710678118654757, 0.20865289186971622 },
    { 0.70710678118654757, 0, 0.70710678118654757, 0.20865289186971622 },
    { -0.70710678118654757, 0, 0.70710678118654757, 0.20865289186971622 },
    { 0.70710678118654757, 0, -0.70710678118654757, 0.20865289186971622 },
    { -0.70710678118654757, 0, -0.70710678118654757, 0.20865289186971622 },
    { 0.70710678118654757, 0.70710678118654757, 0, 0.20865289186971622 },
    { -0.70710678118654757, 0.70710678118654757, 0, 0.20865289186971622 },
    { 0.70710678118654757, -0.70710678118654757, 0, 0.20865289186971622 },
    { -0.70710678118654757, -0.70710678118654757, 0, 0.20865289186971622 },
    { 0.57735026918962573, 0.57735026918962573, 0.57735026918962573, -0.37178913059528557 },
    { -0.57735026918962573, 0.57735026918962573, 0.57735026918962573, -0.37178913059528557 },
    { 0.57735026918962573, -0.57735026918962573, 0.57735026918962573, -0.37178913059528557 },
    { -0.57735026918962573, -0.57735026918962573, 0.57735026918962573, -0.37178913059528557 },
    { 0.57735026918962573, 0.57735026918962573, -0.57735026918962573, -0.37178913059528557 },
    { -0.57735026918962573, 0.57735026918962573, -0.57735026918962573, -0.37178913059528557 },
    { 0.57735026918962573, -0.57735026918962573, -0.57735026918962573, -0.37178913059528557 },
    { -0.57735026918962573, -0.57735026918962573, -0.57735026918962573, -0.37178913059528557 },
    { 0.48038446141526142, 0.48038446141526142, 0.73379938570534275, 0.33396646771837279 },
    { -0.48038446141526142, 0.48038446141526142, 0.73379938570534275, 0.33396646771837279 },
    { 0.48038446141526142, -0.48038446141526142, 0.73379938570534275, 0.33396646771837279 },
    { -0.48038446141526142, -0.48038446141526142, 0.73379938570534275, 0.33396646771837279 },
    { 0.48038446141526142, 0.48038446141526142, -0.73379938570534275, 0.33396646771837279 },
    { -0.48038446141526142, 0.48038446141526142, -0.73379938570534275, 0.33396646771837279 },
    { 0.48038446141526142, -0.48038446141526142, -0.73379938570534275, 0.33396646771837279 },
    { -0.48038446141526142, -0.48038446141526142, -0.73379938570534275, 0.33396646771837279 },
    { 0.48038446141526142, 0.73379938570534275, 0.48038446141526142, 0.33396646771837279 },
    { -0.48038446141526142, 0.73379938570534275, 0.48038446141526142, 0.33396646771837279 },
    { 0.48038446141526142, -0.73379938570534275, 0.48038446141526142, 0.33396646771837279 },
    { -0.48038446141526142, -0.73379938570534275, 0.48038446141526142, 0.33396646771837279 },
    { 0.48038446141526142, 0.73379938570534275, -0.48038446141526142, 0.33396646771837279 },
    { -0.48038446141526142, 0.73379938570534275, -0.48038446141526142, 0.33396646771837279 },
    { 0.48038446141526142, -0.73379938570534275, -0.48038446141526142, 0.33396646771837279 },
    { -0.48038446141526142, -0.73379938570534275, -0.48038446141526142, 0.33396646771837279 },
    { 0.73379938570534275, 0.48038446141526142, 0.48038446141526142, 0.33396646771837279 },
    { -0.73379938570534275, 0.48038446141526142, 0.48038446141526142, 0.33396646771837279 },
    { 0.73379938570534275, -0.48038446141526142, 0.48038446141526142, 0.33396646771837279 },
    { -0.73379938570534275, -0.48038446141526142, 0.48038446141526142, 0.33396646771837279 },
    { 0.73379938570534275, 0.48038446141526142, -0.48038446141526142, 0.33396646771837279 },
    { -0.73379938570534275, 0.48038446141526142, -0.48038446141526142, 0.33396646771837279 },
    { 0.73379938570534275, -0.48038446141526142, -0.48038446141526142, 0.33396646771837279 },
    { -0.73379938570534275, -0.48038446141526142, -0.48038446141526142, 0.33396646771837279 },
    { 0.3207726489807764, 0.94715622136258792, 0, 0.20762372406084659 },
    { -0.3207726489807764, 0.94715622136258792, 0, 0.20762372406084659 },
    { 0.3207726489807764, -0.94715622136258792, 0, 0.20762372406084659 },
    { -0.3207726489807764, -0.94715622136258792, 0, 0.20762372406084659 },
    { 0.94715622136258792, 0.3207726489807764, 0, 0.20762372406084659 },
    { -0.94715622136258792, 0.3207726489807764, 0, 0.20762372406084659 },
    { 0.94715622136258792, -0.3207726489807764, 0, 0.20762372406084659 },
    { -0.94715622136258792, -0.3207726489807764, 0, 0.20762372406084659 },
    { 0.3207726489807764, 0, 0.94715622136258792, 0.20762372406084659 },
    { -0.3207726489807764, 0, 0.94715622136258792, 0.20762372406084659 },
    { 0.3207726489807764, 0, -0.94715622136258792, 0.20762372406084659 },
    { -0.3207726489807764, 0, -0.94715622136258792, 0.20762372406084659 },
    { 0.94715622136258792, 0, 0.3207726489807764, 0.20762372406084659 },
    { -0.94715622136258792, 0, 0.3207726489807764, 0.20762372406084659 },
    { 0.94715622136258792, 0, -0.3207726489807764, 0.20762372406084659 },
    { -0.94715622136258792, 0, -0.3207726489807764, 0.20762372406084659 },
    { 0, 0.3207726489807764, 0.94715622136258792, 0.20762372406084659 },
    { 0, -0.3207726489807764, 0.94715622136258792, 0.20762372406084659 },
    { 0, 0.3207726489807764, -0.94715622136258792, 0.20762372406084659 },
    { 0, -0.3207726489807764, -0.94715622136258792, 0.20762372406084659 },
    { 0, 0.94715622136258792, 0.3207726489807764, 0.20762372406084659 },
    { 0, -0.94715622136258792, 0.3207726489807764, 0.20762372406084659 },
    { 0, 0.94715622136258792, -0.3207726489807764, 0.20762372406084659 },
    { 0, -0.94715622136258792, -0.3207726489807764, 0.20762372406084659 },
};

static const double LEB302[302][4] = {
    { 1, 0, 0, 0.010739109397555787 },
    { -1, 0, 0, 0.010739109397555787 },
    { 0, 1, 0, 0.010739109397555787 },
    { 0, -1, 0, 0.010739109397555787 },
    { 0, 0, 1, 0.010739109397555787 },
    { 0, 0, -1, 0.010739109397555787 },
    { 0.57735026918962573, 0.57735026918962573, 0.57735026918962573, 0.045227866820918727 },
    { -0.57735026918962573, 0.57735026918962573, 0.57735026918962573, 0.045227866820918727 },
    { 0.57735026918962573, -0.57735026918962573, 0.57735026918962573, 0.045227866820918727 },
    { -0.57735026918962573, -0.57735026918962573, 0.57735026918962573, 0.045227866820918727 },
    { 0.57735026918962573, 0.57735026918962573, -0.57735026918962573, 0.045227866820918727 },
    { -0.57735026918962573, 0.57735026918962573, -0.57735026918962573, 0.045227866820918727 },
    { 0.57735026918962573, -0.57735026918962573, -0.57735026918962573, 0.045227866820918727 },
    { -0.57735026918962573, -0.57735026918962573, -0.57735026918962573, 0.045227866820918727 },
    { 0.35156403455701052, 0.35156403455701052, 0.86764362454408339, 0.043351319880953879 },
    { -0.35156403455701052, 0.35156403455701052, 0.86764362454408339, 0.043351319880953879 },
    { 0.35156403455701052, -0.35156403455701052, 0.86764362454408339, 0.043351319880953879 },
    { -0.35156403455701052, -0.35156403455701052, 0.86764362454408339, 0.043351319880953879 },
    { 0.35156403455701052, 0.35156403455701052, -0.86764362454408339, 0.043351319880953879 },
    { -0.35156403455701052, 0.35156403455701052, -0.86764362454408339, 0.043351319880953879 },
    { 0.35156403455701052, -0.35156403455701052, -0.86764362454408339, 0.043351319880953879 },
    { -0.35156403455701052, -0.35156403455701052, -0.86764362454408339, 0.043351319880953879 },
    { 0.35156403455701052, 0.86764362454408339, 0.35156403455701052, 0.043351319880953879 },
    { -0.35156403455701052, 0.86764362454408339, 0.35156403455701052, 0.043351319880953879 },
    { 0.35156403455701052, -0.86764362454408339, 0.35156403455701052, 0.043351319880953879 },
    { -0.35156403455701052, -0.86764362454408339, 0.35156403455701052, 0.043351319880953879 },
    { 0.35156403455701052, 0.86764362454408339, -0.35156403455701052, 0.043351319880953879 },
    { -0.35156403455701052, 0.86764362454408339, -0.35156403455701052, 0.043351319880953879 },
    { 0.35156403455701052, -0.86764362454408339, -0.35156403455701052, 0.043351319880953879 },
    { -0.35156403455701052, -0.86764362454408339, -0.35156403455701052, 0.043351319880953879 },
    { 0.86764362454408339, 0.35156403455701052, 0.35156403455701052, 0.043351319880953879 },
    { -0.86764362454408339, 0.35156403455701052, 0.35156403455701052, 0.043351319880953879 },
    { 0.86764362454408339, -0.35156403455701052, 0.35156403455701052, 0.043351319880953879 },
    { -0.86764362454408339, -0.35156403455701052, 0.35156403455701052, 0.043351319880953879 },
    { 0.86764362454408339, 0.35156403455701052, -0.35156403455701052, 0.043351319880953879 },
    { -0.86764362454408339, 0.35156403455701052, -0.35156403455701052, 0.043351319880953879 },
    { 0.86764362454408339, -0.35156403455701052, -0.35156403455701052, 0.043351319880953879 },
    { -0.86764362454408339, -0.35156403455701052, -0.35156403455701052, 0.043351319880953879 },
    { 0.65663294102196124, 0.65663294102196124, 0.37103417838482095, 0.045299536808460591 },
    { -0.65663294102196124, 0.65663294102196124, 0.37103417838482095, 0.045299536808460591 },
    { 0.65663294102196124, -0.65663294102196124, 0.37103417838482095, 0.045299536808460591 },
    { -0.65663294102196124, -0.65663294102196124, 0.37103417838482095, 0.045299536808460591 },
    { 0.65663294102196124, 0.65663294102196124, -0.37103417838482095, 0.045299536808460591 },
    { -0.65663294102196124, 0.65663294102196124, -0.37103417838482095, 0.045299536808460591 },
    { 0.65663294102196124, -0.65663294102196124, -0.37103417838482095, 0.045299536808460591 },
    { -0.65663294102196124, -0.65663294102196124, -0.37103417838482095, 0.045299536808460591 },
    { 0.65663294102196124, 0.37103417838482095, 0.65663294102196124, 0.045299536808460591 },
    { -0.65663294102196124, 0.37103417838482095, 0.65663294102196124, 0.045299536808460591 },
    { 0.65663294102196124, -0.37103417838482095, 0.65663294102196124, 0.045299536808460591 },
    { -0.65663294102196124, -0.37103417838482095, 0.65663294102196124, 0.045299536808460591 },
    { 0.65663294102196124, 0.37103417838482095, -0.65663294102196124, 0.045299536808460591 },
    { -0.65663294102196124, 0.37103417838482095, -0.65663294102196124, 0.045299536808460591 },
    { 0.65663294102196124, -0.37103417838482095, -0.65663294102196124, 0.045299536808460591 },
    { -0.65663294102196124, -0.37103417838482095, -0.65663294102196124, 0.045299536808460591 },
    { 0.37103417838482095, 0.65663294102196124, 0.65663294102196124, 0.045299536808460591 },
    { -0.37103417838482095, 0.65663294102196124, 0.65663294102196124, 0.045299536808460591 },
    { 0.37103417838482095, -0.65663294102196124, 0.65663294102196124, 0.045299536808460591 },
    { -0.37103417838482095, -0.65663294102196124, 0.65663294102196124, 0.045299536808460591 },
    { 0.37103417838482095, 0.65663294102196124, -0.65663294102196124, 0.045299536808460591 },
    { -0.37103417838482095, 0.65663294102196124, -0.65663294102196124, 0.045299536808460591 },
    { 0.37103417838482095, -0.65663294102196124, -0.65663294102196124, 0.045299536808460591 },
    { -0.37103417838482095, -0.65663294102196124, -0.65663294102196124, 0.045299536808460591 },
    { 0.47290541325810048, 0.47290541325810048, 0.74345204298755574, 0.044946510516838671 },
    { -0.47290541325810048, 0.47290541325810048, 0.74345204298755574, 0.044946510516838671 },
    { 0.47290541325810048, -0.47290541325810048, 0.74345204298755574, 0.044946510516838671 },
    { -0.47290541325810048, -0.47290541325810048, 0.74345204298755574, 0.044946510516838671 },
    { 0.47290541325810048, 0.47290541325810048, -0.74345204298755574, 0.044946510516838671 },
    { -0.47290541325810048, 0.47290541325810048, -0.74345204298755574, 0.044946510516838671 },
    { 0.47290541325810048, -0.47290541325810048, -0.74345204298755574, 0.044946510516838671 },
    { -0.47290541325810048, -0.47290541325810048, -0.74345204298755574, 0.044946510516838671 },
    { 0.47290541325810048, 0.74345204298755574, 0.47290541325810048, 0.044946510516838671 },
    { -0.47290541325810048, 0.74345204298755574, 0.47290541325810048, 0.044946510516838671 },
    { 0.47290541325810048, -0.74345204298755574, 0.47290541325810048, 0.044946510516838671 },
    { -0.47290541325810048, -0.74345204298755574, 0.47290541325810048, 0.044946510516838671 },
    { 0.47290541325810048, 0.74345204298755574, -0.47290541325810048, 0.044946510516838671 },
    { -0.47290541325810048, 0.74345204298755574, -0.47290541325810048, 0.044946510516838671 },
    { 0.47290541325810048, -0.74345204298755574, -0.47290541325810048, 0.044946510516838671 },
    { -0.47290541325810048, -0.74345204298755574, -0.47290541325810048, 0.044946510516838671 },
    { 0.74345204298755574, 0.47290541325810048, 0.47290541325810048, 0.044946510516838671 },
    { -0.74345204298755574, 0.47290541325810048, 0.47290541325810048, 0.044946510516838671 },
    { 0.74345204298755574, -0.47290541325810048, 0.47290541325810048, 0.044946510516838671 },
    { -0.74345204298755574, -0.47290541325810048, 0.47290541325810048, 0.044946510516838671 },
    { 0.74345204298755574, 0.47290541325810048, -0.47290541325810048, 0.044946510516838671 },
    { -0.74345204298755574, 0.47290541325810048, -0.47290541325810048, 0.044946510516838671 },
    { 0.74345204298755574, -0.47290541325810048, -0.47290541325810048, 0.044946510516838671 },
    { -0.74345204298755574, -0.47290541325810048, -0.47290541325810048, 0.044946510516838671 },
    { 0.096183085226147838, 0.096183085226147838, 0.9907056213794081, 0.029557378086976182 },
    { -0.096183085226147838, 0.096183085226147838, 0.9907056213794081, 0.029557378086976182 },
    { 0.096183085226147838, -0.096183085226147838, 0.9907056213794081, 0.029557378086976182 },
    { -0.096183085226147838, -0.096183085226147838, 0.9907056213794081, 0.029557378086976182 },
    { 0.096183085226147838, 0.096183085226147838, -0.9907056213794081, 0.029557378086976182 },
    { -0.096183085226147838, 0.096183085226147838, -0.9907056213794081, 0.029557378086976182 },
    { 0.096183085226147838, -0.096183085226147838, -0.9907056213794081, 0.029557378086976182 },
    { -0.096183085226147838, -0.096183085226147838, -0.9907056213794081, 0.029557378086976182 },
    { 0.096183085226147838, 0.9907056213794081, 0.096183085226147838, 0.029557378086976182 },
    { -0.096183085226147838, 0.9907056213794081, 0.096183085226147838, 0.029557378086976182 },
    { 0.096183085226147838, -0.9907056213794081, 0.096183085226147838, 0.029557378086976182 },
    { -0.096183085226147838, -0.9907056213794081, 0.096183085226147838, 0.029557378086976182 },
    { 0.096183085226147838, 0.9907056213794081, -0.096183085226147838, 0.029557378086976182 },
    { -0.096183085226147838, 0.9907056213794081, -0.096183085226147838, 0.029557378086976182 },
    { 0.096183085226147838, -0.9907056213794081, -0.096183085226147838, 0.029557378086976182 },
    { -0.096183085226147838, -0.9907056213794081, -0.096183085226147838, 0.029557378086976182 },
    { 0.9907056213794081, 0.096183085226147838, 0.096183085226147838, 0.029557378086976182 },
    { -0.9907056213794081, 0.096183085226147838, 0.096183085226147838, 0.029557378086976182 },
    { 0.9907056213794081, -0.096183085226147838, 0.096183085226147838, 0.029557378086976182 },
    { -0.9907056213794081, -0.096183085226147838, 0.096183085226147838, 0.029557378086976182 },
    { 0.9907056213794081, 0.096183085226147838, -0.096183085226147838, 0.029557378086976182 },
    { -0.9907056213794081, 0.096183085226147838, -0.096183085226147838, 0.029557378086976182 },
    { 0.9907056213794081, -0.096183085226147838, -0.096183085226147838, 0.029557378086976182 },
    { -0.9907056213794081, -0.096183085226147838, -0.096183085226147838, 0.029557378086976182 },
    { 0.22196452362941779, 0.22196452362941779, 0.94945431722644313, 0.039068257158919401 },
    { -0.22196452362941779, 0.22196452362941779, 0.94945431722644313, 0.039068257158919401 },
    { 0.22196452362941779, -0.22196452362941779, 0.94945431722644313, 0.039068257158919401 },
    { -0.22196452362941779, -0.22196452362941779, 0.94945431722644313, 0.039068257158919401 },
    { 0.22196452362941779, 0.22196452362941779, -0.94945431722644313, 0.039068257158919401 },
    { -0.22196452362941779, 0.22196452362941779, -0.94945431722644313, 0.039068257158919401 },
    { 0.22196452362941779, -0.22196452362941779, -0.94945431722644313, 0.039068257158919401 },
    { -0.22196452362941779, -0.22196452362941779, -0.94945431722644313, 0.039068257158919401 },
    { 0.22196452362941779, 0.94945431722644313, 0.22196452362941779, 0.039068257158919401 },
    { -0.22196452362941779, 0.94945431722644313, 0.22196452362941779, 0.039068257158919401 },
    { 0.22196452362941779, -0.94945431722644313, 0.22196452362941779, 0.039068257158919401 },
    { -0.22196452362941779, -0.94945431722644313, 0.22196452362941779, 0.039068257158919401 },
    { 0.22196452362941779, 0.94945431722644313, -0.22196452362941779, 0.039068257158919401 },
    { -0.22196452362941779, 0.94945431722644313, -0.22196452362941779, 0.039068257158919401 },
    { 0.22196452362941779, -0.94945431722644313, -0.22196452362941779, 0.039068257158919401 },
    { -0.22196452362941779, -0.94945431722644313, -0.22196452362941779, 0.039068257158919401 },
    { 0.94945431722644313, 0.22196452362941779, 0.22196452362941779, 0.039068257158919401 },
    { -0.94945431722644313, 0.22196452362941779, 0.22196452362941779, 0.039068257158919401 },
    { 0.94945431722644313, -0.22196452362941779, 0.22196452362941779, 0.039068257158919401 },
    { -0.94945431722644313, -0.22196452362941779, 0.22196452362941779, 0.039068257158919401 },
    { 0.94945431722644313, 0.22196452362941779, -0.22196452362941779, 0.039068257158919401 },
    { -0.94945431722644313, 0.22196452362941779, -0.22196452362941779, 0.039068257158919401 },
    { 0.94945431722644313, -0.22196452362941779, -0.22196452362941779, 0.039068257158919401 },
    { -0.94945431722644313, -0.22196452362941779, -0.22196452362941779, 0.039068257158919401 },
    { 0.70117664160895454, 0.70117664160895454, 0.12923867271051442, 0.045867828378660352 },
    { -0.70117664160895454, 0.70117664160895454, 0.12923867271051442, 0.045867828378660352 },
    { 0.70117664160895454, -0.70117664160895454, 0.12923867271051442, 0.045867828378660352 },
    { -0.70117664160895454, -0.70117664160895454, 0.12923867271051442, 0.045867828378660352 },
    { 0.70117664160895454, 0.70117664160895454, -0.12923867271051442, 0.045867828378660352 },
    { -0.70117664160895454, 0.70117664160895454, -0.12923867271051442, 0.045867828378660352 },
    { 0.70117664160895454, -0.70117664160895454, -0.12923867271051442, 0.045867828378660352 },
    { -0.70117664160895454, -0.70117664160895454, -0.12923867271051442, 0.045867828378660352 },
    { 0.70117664160895454, 0.12923867271051442, 0.70117664160895454, 0.045867828378660352 },
    { -0.70117664160895454, 0.12923867271051442, 0.70117664160895454, 0.045867828378660352 },
    { 0.70117664160895454, -0.12923867271051442, 0.70117664160895454, 0.045867828378660352 },
    { -0.70117664160895454, -0.12923867271051442, 0.70117664160895454, 0.045867828378660352 },
    { 0.70117664160895454, 0.12923867271051442, -0.70117664160895454, 0.045867828378660352 },
    { -0.70117664160895454, 0.12923867271051442, -0.70117664160895454, 0.045867828378660352 },
    { 0.70117664160895454, -0.12923867271051442, -0.70117664160895454, 0.045867828378660352 },
    { -0.70117664160895454, -0.12923867271051442, -0.70117664160895454, 0.045867828378660352 },
    { 0.12923867271051442, 0.70117664160895454, 0.70117664160895454, 0.045867828378660352 },
    { -0.12923867271051442, 0.70117664160895454, 0.70117664160895454, 0.045867828378660352 },
    { 0.12923867271051442, -0.70117664160895454, 0.70117664160895454, 0.045867828378660352 },
    { -0.12923867271051442, -0.70117664160895454, 0.70117664160895454, 0.045867828378660352 },
    { 0.12923867271051442, 0.70117664160895454, -0.70117664160895454, 0.045867828378660352 },
    { -0.12923867271051442, 0.70117664160895454, -0.70117664160895454, 0.045867828378660352 },
    { 0.12923867271051442, -0.70117664160895454, -0.70117664160895454, 0.045867828378660352 },
    { -0.12923867271051442, -0.70117664160895454, -0.70117664160895454, 0.045867828378660352 },
    { 0.26441528870606629, 0.96440891487920599, 0, 0.037477252107084247 },
    { -0.26441528870606629, 0.96440891487920599, 0, 0.037477252107084247 },
    { 0.26441528870606629, -0.96440891487920599, 0, 0.037477252107084247 },
    { -0.26441528870606629, -0.96440891487920599, 0, 0.037477252107084247 },
    { 0.96440891487920599, 0.26441528870606629, 0, 0.037477252107084247 },
    { -0.96440891487920599, 0.26441528870606629, 0, 0.037477252107084247 },
    { 0.96440891487920599, -0.26441528870606629, 0, 0.037477252107084247 },
    { -0.96440891487920599, -0.26441528870606629, 0, 0.037477252107084247 },
    { 0.26441528870606629, 0, 0.96440891487920599, 0.037477252107084247 },
    { -0.26441528870606629, 0, 0.96440891487920599, 0.037477252107084247 },
    { 0.26441528870606629, 0, -0.96440891487920599, 0.037477252107084247 },
    { -0.26441528870606629, 0, -0.96440891487920599, 0.037477252107084247 },
    { 0.96440891487920599, 0, 0.26441528870606629, 0.037477252107084247 },
    { -0.96440891487920599, 0, 0.26441528870606629, 0.037477252107084247 },
    { 0.96440891487920599, 0, -0.26441528870606629, 0.037477252107084247 },
    { -0.96440891487920599, 0, -0.26441528870606629, 0.037477252107084247 },
    { 0, 0.26441528870606629, 0.96440891487920599, 0.037477252107084247 },
    { 0, -0.26441528870606629, 0.96440891487920599, 0.037477252107084247 },
    { 0, 0.26441528870606629, -0.96440891487920599, 0.037477252107084247 },
    { 0, -0.26441528870606629, -0.96440891487920599, 0.037477252107084247 },
    { 0, 0.96440891487920599, 0.26441528870606629, 0.037477252107084247 },
    { 0, -0.96440891487920599, 0.26441528870606629, 0.037477252107084247 },
    { 0, 0.96440891487920599, -0.26441528870606629, 0.037477252107084247 },
    { 0, -0.96440891487920599, -0.26441528870606629, 0.037477252107084247 },
    { 0.57189558918789607, 0.82032641982775933, 0, 0.045249250350174325 },
    { -0.57189558918789607, 0.82032641982775933, 0, 0.045249250350174325 },
    { 0.57189558918789607, -0.82032641982775933, 0, 0.045249250350174325 },
    { -0.57189558918789607, -0.82032641982775933, 0, 0.045249250350174325 },
    { 0.82032641982775933, 0.57189558918789607, 0, 0.045249250350174325 },
    { -0.82032641982775933, 0.57189558918789607, 0, 0.045249250350174325 },
    { 0.82032641982775933, -0.57189558918789607, 0, 0.045249250350174325 },
    { -0.82032641982775933, -0.57189558918789607, 0, 0.045249250350174325 },
    { 0.57189558918789607, 0, 0.82032641982775933, 0.045249250350174325 },
    { -0.57189558918789607, 0, 0.82032641982775933, 0.045249250350174325 },
    { 0.57189558918789607, 0, -0.82032641982775933, 0.045249250350174325 },
    { -0.57189558918789607, 0, -0.82032641982775933, 0.045249250350174325 },
    { 0.82032641982775933, 0, 0.57189558918789607, 0.045249250350174325 },
    { -0.82032641982775933, 0, 0.57189558918789607, 0.045249250350174325 },
    { 0.82032641982775933, 0, -0.57189558918789607, 0.045249250350174325 },
    { -0.82032641982775933, 0, -0.57189558918789607, 0.045249250350174325 },
    { 0, 0.57189558918789607, 0.82032641982775933, 0.045249250350174325 },
    { 0, -0.57189558918789607, 0.82032641982775933, 0.045249250350174325 },
    { 0, 0.57189558918789607, -0.82032641982775933, 0.045249250350174325 },
    { 0, -0.57189558918789607, -0.82032641982775933, 0.045249250350174325 },
    { 0, 0.82032641982775933, 0.57189558918789607, 0.045249250350174325 },
    { 0, -0.82032641982775933, 0.57189558918789607, 0.045249250350174325 },
    { 0, 0.82032641982775933, -0.57189558918789607, 0.045249250350174325 },
    { 0, -0.82032641982775933, -0.57189558918789607, 0.045249250350174325 },
    { 0.25100347517704652, 0.80007274940739515, 0.54486773725807736, 0.044881302269213164 },
    { -0.25100347517704652, 0.80007274940739515, 0.54486773725807736, 0.044881302269213164 },
    { 0.25100347517704652, -0.80007274940739515, 0.54486773725807736, 0.044881302269213164 },
    { -0.25100347517704652, -0.80007274940739515, 0.54486773725807736, 0.044881302269213164 },
    { 0.25100347517704652, 0.80007274940739515, -0.54486773725807736, 0.044881302269213164 },
    { -0.25100347517704652, 0.80007274940739515, -0.54486773725807736, 0.044881302269213164 },
    { 0.25100347517704652, -0.80007274940739515, -0.54486773725807736, 0.044881302269213164 },
    { -0.25100347517704652, -0.80007274940739515, -0.54486773725807736, 0.044881302269213164 },
    { 0.25100347517704652, 0.54486773725807736, 0.80007274940739515, 0.044881302269213164 },
    { -0.25100347517704652, 0.54486773725807736, 0.80007274940739515, 0.044881302269213164 },
    { 0.25100347517704652, -0.54486773725807736, 0.80007274940739515, 0.044881302269213164 },
    { -0.25100347517704652, -0.54486773725807736, 0.80007274940739515, 0.044881302269213164 },
    { 0.25100347517704652, 0.54486773725807736, -0.80007274940739515, 0.044881302269213164 },
    { -0.25100347517704652, 0.54486773725807736, -0.80007274940739515, 0.044881302269213164 },
    { 0.25100347517704652, -0.54486773725807736, -0.80007274940739515, 0.044881302269213164 },
    { -0.25100347517704652, -0.54486773725807736, -0.80007274940739515, 0.044881302269213164 },
    { 0.80007274940739515, 0.25100347517704652, 0.54486773725807736, 0.044881302269213164 },
    { -0.80007274940739515, 0.25100347517704652, 0.54486773725807736, 0.044881302269213164 },
    { 0.80007274940739515, -0.25100347517704652, 0.54486773725807736, 0.044881302269213164 },
    { -0.80007274940739515, -0.25100347517704652, 0.54486773725807736, 0.044881302269213164 },
    { 0.80007274940739515, 0.25100347517704652, -0.54486773725807736, 0.044881302269213164 },
    { -0.80007274940739515, 0.25100347517704652, -0.54486773725807736, 0.044881302269213164 },
    { 0.80007274940739515, -0.25100347517704652, -0.54486773725807736, 0.044881302269213164 },
    { -0.80007274940739515, -0.25100347517704652, -0.54486773725807736, 0.044881302269213164 },
    { 0.80007274940739515, 0.54486773725807736, 0.25100347517704652, 0.044881302269213164 },
    { -0.80007274940739515, 0.54486773725807736, 0.25100347517704652, 0.044881302269213164 },
    { 0.80007274940739515, -0.54486773725807736, 0.25100347517704652, 0.044881302269213164 },
    { -0.80007274940739515, -0.54486773725807736, 0.25100347517704652, 0.044881302269213164 },
    { 0.80007274940739515, 0.54486773725807736, -0.25100347517704652, 0.044881302269213164 },
    { -0.80007274940739515, 0.54486773725807736, -0.25100347517704652, 0.044881302269213164 },
    { 0.80007274940739515, -0.54486773725807736, -0.25100347517704652, 0.044881302269213164 },
    { -0.80007274940739515, -0.54486773725807736, -0.25100347517704652, 0.044881302269213164 },
    { 0.54486773725807736, 0.25100347517704652, 0.80007274940739515, 0.044881302269213164 },
    { -0.54486773725807736, 0.25100347517704652, 0.80007274940739515, 0.044881302269213164 },
    { 0.54486773725807736, -0.25100347517704652, 0.80007274940739515, 0.044881302269213164 },
    { -0.54486773725807736, -0.25100347517704652, 0.80007274940739515, 0.044881302269213164 },
    { 0.54486773725807736, 0.25100347517704652, -0.80007274940739515, 0.044881302269213164 },
    { -0.54486773725807736, 0.25100347517704652, -0.80007274940739515, 0.044881302269213164 },
    { 0.54486773725807736, -0.25100347517704652, -0.80007274940739515, 0.044881302269213164 },
    { -0.54486773725807736, -0.25100347517704652, -0.80007274940739515, 0.044881302269213164 },
    { 0.54486773725807736, 0.80007274940739515, 0.25100347517704652, 0.044881302269213164 },
    { -0.54486773725807736, 0.80007274940739515, 0.25100347517704652, 0.044881302269213164 },
    { 0.54486773725807736, -0.80007274940739515, 0.25100347517704652, 0.044881302269213164 },
    { -0.54486773725807736, -0.80007274940739515, 0.25100347517704652, 0.044881302269213164 },
    { 0.54486773725807736, 0.80007274940739515, -0.25100347517704652, 0.044881302269213164 },
    { -0.54486773725807736, 0.80007274940739515, -0.25100347517704652, 0.044881302269213164 },
    { 0.54486773725807736, -0.80007274940739515, -0.25100347517704652, 0.044881302269213164 },
    { -0.54486773725807736, -0.80007274940739515, -0.25100347517704652, 0.044881302269213164 },
    { 0.1233548532583327, 0.41277240831685308, 0.90244252953300041, 0.042629052407721503 },
    { -0.1233548532583327, 0.41277240831685308, 0.90244252953300041, 0.042629052407721503 },
    { 0.1233548532583327, -0.41277240831685308, 0.90244252953300041, 0.042629052407721503 },
    { -0.1233548532583327, -0.41277240831685308, 0.90244252953300041, 0.042629052407721503 },
    { 0.1233548532583327, 0.41277240831685308, -0.90244252953300041, 0.042629052407721503 },
    { -0.1233548532583327, 0.41277240831685308, -0.90244252953300041, 0.042629052407721503 },
    { 0.1233548532583327, -0.41277240831685308, -0.90244252953300041, 0.042629052407721503 },
    { -0.1233548532583327, -0.41277240831685308, -0.90244252953300041, 0.042629052407721503 },
    { 0.1233548532583327, 0.90244252953300041, 0.41277240831685308, 0.042629052407721503 },
    { -0.1233548532583327, 0.90244252953300041, 0.41277240831685308, 0.042629052407721503 },
    { 0.1233548532583327, -0.90244252953300041, 0.41277240831685308, 0.042629052407721503 },
    { -0.1233548532583327, -0.90244252953300041, 0.41277240831685308, 0.042629052407721503 },
    { 0.1233548532583327, 0.90244252953300041, -0.41277240831685308, 0.042629052407721503 },
    { -0.1233548532583327, 0.90244252953300041, -0.41277240831685308, 0.042629052407721503 },
    { 0.1233548532583327, -0.90244252953300041, -0.41277240831685308, 0.042629052407721503 },
    { -0.1233548532583327, -0.90244252953300041, -0.41277240831685308, 0.042629052407721503 },
    { 0.41277240831685308, 0.1233548532583327, 0.90244252953300041, 0.042629052407721503 },
    { -0.41277240831685308, 0.1233548532583327, 0.90244252953300041, 0.042629052407721503 },
    { 0.41277240831685308, -0.1233548532583327, 0.90244252953300041, 0.042629052407721503 },
    { -0.41277240831685308, -0.1233548532583327, 0.90244252953300041, 0.042629052407721503 },
    { 0.41277240831685308, 0.1233548532583327, -0.90244252953300041, 0.042629052407721503 },
    { -0.41277240831685308, 0.1233548532583327, -0.90244252953300041, 0.042629052407721503 },
    { 0.41277240831685308, -0.1233548532583327, -0.90244252953300041, 0.042629052407721503 },
    { -0.41277240831685308, -0.1233548532583327, -0.90244252953300041, 0.042629052407721503 },
    { 0.41277240831685308, 0.90244252953300041, 0.1233548532583327, 0.042629052407721503 },
    { -0.41277240831685308, 0.90244252953300041, 0.1233548532583327, 0.042629052407721503 },
    { 0.41277240831685308, -0.90244252953300041, 0.1233548532583327, 0.042629052407721503 },
    { -0.41277240831685308, -0.90244252953300041, 0.1233548532583327, 0.042629052407721503 },
    { 0.41277240831685308, 0.90244252953300041, -0.1233548532583327, 0.042629052407721503 },
    { -0.41277240831685308, 0.90244252953300041, -0.1233548532583327, 0.042629052407721503 },
    { 0.41277240831685308, -0.90244252953300041, -0.1233548532583327, 0.042629052407721503 },
    { -0.41277240831685308, -0.90244252953300041, -0.1233548532583327, 0.042629052407721503 },
    { 0.90244252953300041, 0.1233548532583327, 0.41277240831685308, 0.042629052407721503 },
    { -0.90244252953300041, 0.1233548532583327, 0.41277240831685308, 0.042629052407721503 },
    { 0.90244252953300041, -0.1233548532583327, 0.41277240831685308, 0.042629052407721503 },
    { -0.90244252953300041, -0.1233548532583327, 0.41277240831685308, 0.042629052407721503 },
    { 0.90244252953300041, 0.1233548532583327, -0.41277240831685308, 0.042629052407721503 },
    { -0.90244252953300041, 0.1233548532583327, -0.41277240831685308, 0.042629052407721503 },
    { 0.90244252953300041, -0.1233548532583327, -0.41277240831685308, 0.042629052407721503 },
    { -0.90244252953300041, -0.1233548532583327, -0.41277240831685308, 0.042629052407721503 },
    { 0.90244252953300041, 0.41277240831685308, 0.1233548532583327, 0.042629052407721503 },
    { -0.90244252953300041, 0.41277240831685308, 0.1233548532583327, 0.042629052407721503 },
    { 0.90244252953300041, -0.41277240831685308, 0.1233548532583327, 0.042629052407721503 },
    { -0.90244252953300041, -0.41277240831685308, 0.1233548532583327, 0.042629052407721503 },
    { 0.90244252953300041, 0.41277240831685308, -0.1233548532583327, 0.042629052407721503 },
    { -0.90244252953300041, 0.41277240831685308, -0.1233548532583327, 0.042629052407721503 },
    { 0.90244252953300041, -0.41277240831685308, -0.1233548532583327, 0.042629052407721503 },
    { -0.90244252953300041, -0.41277240831685308, -0.1233548532583327, 0.042629052407721503 },
};

void gdft_grid_cosx_init(gdft_grid *g, const gdft_mol *m, int nthreads) {
    /* Compact COSX GridX1 SCF grid (Helmrich & Neese, JCP 155, 104109, 2021): 16/20 radial, Bragg-Slater pruned 50-pt Lebedev. */
    const qgrid_t cosx = { 16, 20, 50, _LEB50, 2 };
    mkgrid_cfg(g, m, &cosx, 0, _GRID_COSX_WT_CUT, _GRID_COSX_AO_CUT, _GRID_COSX_BECKE_CUT, 0, nthreads);
}

static const double (*grid_leb_table(int req, int *nang_out))[4] {
    if (req <= 50) { *nang_out = 50; return _LEB50; }
    if (req <= 74) { *nang_out = 74; return _LEB74; }
    if (req <= LEBC_N) { *nang_out = LEBC_N; return LEBC; }
    if (req <= LEB_N) { *nang_out = LEB_N; return LEB_PTS; }
    if (req <= 302) { *nang_out = 302; return LEB302; }
    *nang_out = LEB590_N;
    return LEB590;
}

void gdft_grid_coarse_init(gdft_grid *g, const gdft_mol *m, const gdft_job *job, int cache_ord, int nthreads) {
    gdft_job def;
    gdft_job_init(&def);
    double wt_cut, ao_cut, bcut;
    grid_resolve_cuts(job, &wt_cut, &ao_cut, &bcut);
    const int rad_h = (job && job->grid_coarse_rad_h > 0) ? job->grid_coarse_rad_h : def.grid_coarse_rad_h;
    const int rad_x = (job && job->grid_coarse_rad_x > 0) ? job->grid_coarse_rad_x : def.grid_coarse_rad_x;
    const int req_nang = (job && job->grid_coarse_nang > 0) ? job->grid_coarse_nang : def.grid_coarse_nang;
    const int unpruned = job ? job->grid_coarse_unpruned : def.grid_coarse_unpruned;
    int nang = LEBC_N;
    const double (*leb)[4] = grid_leb_table(req_nang, &nang);
    const qgrid_t coarse = { rad_h, rad_x, nang, leb, unpruned };
    mkgrid_cfg(g, m, &coarse, cache_ord, wt_cut, ao_cut, bcut, 0, nthreads);
}

void gdft_grid_cosx_final_init(gdft_grid *g, const gdft_mol *m, int nthreads) {
    /* Compact pruned COSX final-energy grid: 35/45 radial, Bragg-Slater pruned 302-pt valence Lebedev. */
    double wt_cut, ao_cut, bcut;
    grid_resolve_cuts(NULL, &wt_cut, &ao_cut, &bcut);
    const qgrid_t cosx_f = { 35, 45, 302, LEB302, 3 };
    mkgrid_cfg(g, m, &cosx_f, 0, wt_cut, ao_cut, bcut, 0, nthreads);
}

void gdft_grid_init_lvl(gdft_grid *g, const gdft_mol *m, int lvl, int cache_ord, int nthreads) {
    if (lvl == 1) {
        const qgrid_t c = { 35, 35, LEBC_N, LEBC, 0 };
        mkgrid(g, m, &c, cache_ord, nthreads);
        return;
    }
    if (lvl == 3) {
        const qgrid_t uf = { 60, 75, 302, LEB302, 0 };
        mkgrid(g, m, &uf, cache_ord, nthreads);
        return;
    }
    if (lvl >= 4) {
        const qgrid_t sf = { 75, 99, 302, LEB302, lvl >= 6 };
        mkgrid(g, m, &sf, cache_ord, nthreads);
        return;
    }
    gdft_grid_init(g, m, cache_ord, nthreads);
}

void gdft_grid_init_cfg(gdft_grid *g, const gdft_mol *m, const gdft_job *job, int cache_ord, int nthreads) {
    double wt_cut, ao_cut, bcut;
    grid_resolve_cuts(job, &wt_cut, &ao_cut, &bcut);
    const size_t cache_bytes = (job && job->xc_cache_bytes > 0) ? (size_t)job->xc_cache_bytes : 0;
    const int lvl = job ? job->grid_lvl : 0;
    if (lvl == 1) {
        const qgrid_t c = { 35, 35, LEBC_N, LEBC, 0 };
        mkgrid_cfg(g, m, &c, cache_ord, wt_cut, ao_cut, bcut, cache_bytes, nthreads);
    } else if (lvl == 3) {
        const qgrid_t uf = { 60, 75, 302, LEB302, 0 };
        mkgrid_cfg(g, m, &uf, cache_ord, wt_cut, ao_cut, bcut, cache_bytes, nthreads);
    } else if (lvl >= 4 || (job && job->func && job->func->level == 2)) {
        const qgrid_t sf = { 75, 99, 302, LEB302, lvl >= 6 };
        mkgrid_cfg(g, m, &sf, cache_ord, wt_cut, ao_cut, bcut, cache_bytes, nthreads);
    } else {
        const qgrid_t fine = { 60, 75, 302, LEB302, 0 };
        mkgrid_cfg(g, m, &fine, cache_ord, wt_cut, ao_cut, bcut, cache_bytes, nthreads);
    }
}
