/* Becke-partitioned atom-centred quadrature, Morton-ordered and blocked. */
#include "priv.h"
#include "tabs.h"

typedef struct {
    uint64_t code;
    int64_t idx;
} morton_t;

static uint64_t spread3(uint32_t a) {
    uint64_t x = a & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}

/* Stable least-significant-digit radix sort over the 63-bit Morton codes; returns whichever buffer holds the result. */
static morton_t *rsort(morton_t *items, morton_t *spare, int64_t cnt) {
    enum { BITS = 11, BINS = 1 << BITS, PASSES = 6 };
    for (int pass = 0; pass < PASSES; pass++) {
        const int shift = pass * BITS;
        int64_t heads[BINS] = {0};
        for (int64_t i = 0; i < cnt; i++) heads[(items[i].code >> shift) & (BINS - 1)]++;
        for (int64_t bin = 0, at = 0; bin < BINS; bin++) {
            const int64_t held = heads[bin];
            heads[bin] = at;
            at += held;
        }
        for (int64_t i = 0; i < cnt; i++) spare[heads[(items[i].code >> shift) & (BINS - 1)]++] = items[i];
        morton_t *swap = items;
        items = spare, spare = swap;
    }
    return items;
}

void gdft_grid_free(gdft_grid *g) {
    free(g->points); free(g->wts); free(g->cache);
    free(g->blks); free(g->act); free(g->fns); free(g->starts); free(g->offs);
}

/* radial node counts of hydrogen and of heavier atoms, and the angular rule of the unpruned shells */
typedef struct {
    int rad_h, rad_x, nang;
    const float (*ang)[4];
} qgrid_t;

static void mkgrid(gdft_grid *g, const gdft_mol *m, const qgrid_t *q, int cache_ord, int nthreads) {
    memset(g, 0, sizeof(*g));
    int64_t max_pts = 0;
    for (int a = 0; a < m->natm; a++) max_pts += (m->z[a] == 1 ? q->rad_h : q->rad_x) * q->nang;

    float *raw_pts = malloc((size_t)(3 * max_pts) * sizeof(float));
    float *raw_wts = malloc((size_t)max_pts * sizeof(float));
    int64_t *raw_own = malloc((size_t)max_pts * sizeof(int64_t));
    int64_t np_raw = 0;
    const double ln2 = log(2.0);
    /* Exact 26-point Lebedev (L=7) weights for core/far-tail radial pruning (reuses LEB_PTS[0..25]). */
    static const float LEB26_W[3] = {
        (float)(4.0 * M_PI / 21.0),
        (float)(4.0 * M_PI * 4.0 / 105.0),
        (float)(4.0 * M_PI * 9.0 / 280.0)
    };
    static const float LEB6_W = (float)(4.0 * M_PI / 6.0);
    for (int a = 0; a < m->natm; a++) {
        int nrad = (m->z[a] == 1) ? q->rad_h : q->rad_x;
        double ra = (double)bs_radius(m->z[a]);
        double step = M_PI / (double)(nrad + 1);
        for (int ir = 1; ir <= nrad; ir++) {
            double ang = step * (double)ir;
            double node = cos(ang);
            double logt = log((1.0 - node) / 2.0);
            double r = -pow(1.0 + node, 0.6) * logt / ln2;
            double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 *
                        (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
            double wr = r * r * dr;
            int use_tiny = (r < 0.12 * ra || r > 8.0 * ra);
            int use_small = !use_tiny && (r < 0.30 * ra || r > 5.0 * ra);
            int nang = use_tiny ? 6 : (use_small ? 26 : q->nang);
            const float (*rule)[4] = use_tiny || use_small ? LEB_PTS : q->ang;
            for (int il = 0; il < nang; il++) {
                float x = m->coords_f[3 * a + 0] + (float)r * rule[il][0];
                float y = m->coords_f[3 * a + 1] + (float)r * rule[il][1];
                float z = m->coords_f[3 * a + 2] + (float)r * rule[il][2];
                float aw = use_tiny ? LEB6_W
                                    : (use_small ? (il < 6 ? LEB26_W[0] : (il < 18 ? LEB26_W[1] : LEB26_W[2]))
                                                 : rule[il][3]);
                raw_pts[3 * np_raw + 0] = x;
                raw_pts[3 * np_raw + 1] = y;
                raw_pts[3 * np_raw + 2] = z;
                raw_wts[np_raw] = (float)(wr * (double)aw);
                raw_own[np_raw] = a;
                np_raw++;
            }
        }
    }

    float *inv_dist = calloc((size_t)(m->natm * m->natm), sizeof(float));
    float *adjust = calloc((size_t)(m->natm * m->natm), sizeof(float));
    for (int a = 0; a < m->natm; a++) {
        float ra = bs_radius(m->z[a]);
        for (int b = 0; b < m->natm; b++) {
            if (a == b) continue;
            float dx = m->coords_f[3 * a + 0] - m->coords_f[3 * b + 0];
            float dy = m->coords_f[3 * a + 1] - m->coords_f[3 * b + 1];
            float dz = m->coords_f[3 * a + 2] - m->coords_f[3 * b + 2];
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            inv_dist[a * m->natm + b] = d > 1e-12f ? 1.0f / d : 0.0f;
            float rb = bs_radius(m->z[b]);
            float chi = ra / rb;
            float u = (chi - 1.0f) / (chi + 1.0f);
            float aab = u / (u * u - 1.0f);
            if (aab > 0.5f) aab = 0.5f;
            if (aab < -0.5f) aab = -0.5f;
            adjust[a * m->natm + b] = aab;
        }
    }
    float *becke_w = malloc((size_t)np_raw * sizeof(float));
    gdft_becke(raw_pts, raw_own, np_raw, m->coords_f, m->natm, inv_dist, adjust, 3, becke_w, nthreads);
    free(inv_dist); free(adjust);

    int64_t nkeep = 0;
    float pmin[3] = {1e30f, 1e30f, 1e30f}, pmax[3] = {-1e30f, -1e30f, -1e30f};
    for (int64_t i = 0; i < np_raw; i++) {
        float w = raw_wts[i] * becke_w[i];
        if (w > 1e-12f) {
            raw_wts[nkeep] = w;
            raw_pts[3 * nkeep + 0] = raw_pts[3 * i + 0];
            raw_pts[3 * nkeep + 1] = raw_pts[3 * i + 1];
            raw_pts[3 * nkeep + 2] = raw_pts[3 * i + 2];
            for (int k = 0; k < 3; k++) {
                if (raw_pts[3 * nkeep + k] < pmin[k]) pmin[k] = raw_pts[3 * nkeep + k];
                if (raw_pts[3 * nkeep + k] > pmax[k]) pmax[k] = raw_pts[3 * nkeep + k];
            }
            nkeep++;
        }
    }
    free(becke_w); free(raw_own);

    morton_t *items = malloc((size_t)(2 * nkeep) * sizeof(morton_t));
    float scale[3];
    for (int k = 0; k < 3; k++) {
        float span = pmax[k] - pmin[k];
        scale[k] = span > 1e-6f ? ((float)((1 << 21) - 1) / span) : 0.0f;
    }
    for (int64_t i = 0; i < nkeep; i++) {
        uint32_t ix = (uint32_t)((raw_pts[3 * i + 0] - pmin[0]) * scale[0]);
        uint32_t iy = (uint32_t)((raw_pts[3 * i + 1] - pmin[1]) * scale[1]);
        uint32_t iz = (uint32_t)((raw_pts[3 * i + 2] - pmin[2]) * scale[2]);
        items[i].code = (spread3(ix) << 2) | (spread3(iy) << 1) | spread3(iz);
        items[i].idx = i;
    }
    const morton_t *order = rsort(items, items + nkeep, nkeep);

    g->npoints = nkeep;
    g->points = malloc((size_t)(3 * nkeep) * sizeof(float));
    g->wts = malloc((size_t)nkeep * sizeof(float));
    for (int64_t i = 0; i < nkeep; i++) {
        int64_t src = order[i].idx;
        g->points[3 * i + 0] = raw_pts[3 * src + 0];
        g->points[3 * i + 1] = raw_pts[3 * src + 1];
        g->points[3 * i + 2] = raw_pts[3 * src + 2];
        g->wts[i] = raw_wts[src];
    }
    free(items); free(raw_pts); free(raw_wts);

    const int64_t CHUNK = 256;
    g->nblocks = (nkeep + CHUNK - 1) / CHUNK;
    g->blks = malloc((size_t)(g->nblocks + 1) * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblocks; b++) g->blks[b] = b * CHUNK;
    g->blks[g->nblocks] = nkeep;

    g->act = calloc((size_t)g->nblocks, sizeof(int64_t));
    g->starts = calloc((size_t)g->nblocks, sizeof(int64_t));
    g->offs = malloc((size_t)g->nblocks * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblocks; b++) g->starts[b] = b * m->nao;
    int64_t *tmp_fns = malloc((size_t)(g->nblocks * m->nao) * sizeof(int64_t));
    g->xc_grid = (gdft_xcgrid){g->nblocks, g->blks, g->points, g->wts, g->act, tmp_fns, g->starts, g->offs, NULL, cache_ord};
    gdft_xc_select(&m->xc_basis, &g->xc_grid, nthreads, 1e-10f, tmp_fns, g->act);

    int64_t tot_fns = 0;
    for (int64_t b = 0; b < g->nblocks; b++) tot_fns += g->act[b];
    g->fns = malloc((size_t)(tot_fns > 0 ? tot_fns : 1) * sizeof(int64_t));
    int64_t cur = 0, cache_elems = 0;
    for (int64_t b = 0; b < g->nblocks; b++) {
        g->starts[b] = cur;
        if (g->act[b] > 0) memcpy(g->fns + cur, tmp_fns + b * m->nao, (size_t)g->act[b] * sizeof(int64_t));
        cur += g->act[b];
        int64_t np_b = g->blks[b + 1] - g->blks[b];
        g->offs[b] = cache_elems;
        cache_elems += (cache_ord ? 4 : 1) * g->act[b] * np_b;
    }
    free(tmp_fns);
    g->xc_grid.fns = g->fns;
    g->cache = malloc((size_t)(cache_elems > 0 ? cache_elems : 1) * sizeof(float));
    g->xc_grid.cache = g->cache;
    gdft_xc_cache(&m->xc_basis, &g->xc_grid, nthreads);
}

void gdft_grid_init(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads) {
    const qgrid_t fine = {50, 75, LEB_N, LEB_PTS};
    mkgrid(g, m, &fine, cache_ord, nthreads);
}

void gdft_grid_cinit(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads) {
    const qgrid_t coarse = {35, 35, LEBC_N, LEBC};
    mkgrid(g, m, &coarse, cache_ord, nthreads);
}
