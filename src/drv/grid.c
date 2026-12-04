/* Becke-partitioned atom-centred quadrature, Morton-ordered and blocked. */
#include "../../include/gdft/gdft_trc.h"
#include "priv.h"
#include "tbls.h"

typedef struct {
    uint32_t code;
    int32_t idx;
} morton_t;

static uint32_t spread3(uint32_t a) {
    uint32_t x = a & 0x3ffu;
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8)) & 0x0300f00fu;
    x = (x | (x << 4)) & 0x030c30c3u;
    x = (x | (x << 2)) & 0x09249249u;
    return x;
}

/* Stable least-significant-digit radix sort over the 30-bit Morton codes; returns whichever buffer holds the result. */
static morton_t *rsort(morton_t *items, morton_t *spare, int64_t cnt) {
    enum { BITS = 10,
        BINS = 1 << BITS,
        PASSES = 3 };
    for (int pass = 0; pass < PASSES; pass++) {
        const int shft = pass * BITS;
        int64_t heads[BINS] = { 0 };
        for (int64_t i = 0; i < cnt; i++)
            heads[(items[i].code >> shft) & (BINS - 1)]++;
        for (int64_t bin = 0, at = 0; bin < BINS; bin++) {
            const int64_t held = heads[bin];
            heads[bin] = at;
            at += held;
        }
        for (int64_t i = 0; i < cnt; i++)
            spare[heads[(items[i].code >> shft) & (BINS - 1)]++] = items[i];
        morton_t *swap = items;
        items = spare, spare = swap;
    }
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
    const float (*ang)[4];
} qgrid_t;

/* radial nodes by period: the core of a heavier atom needs more of them */
static int rad_count(const qgrid_t *q, int z) {
    if (z == 1)
        return q->rad_h;
    return q->rad_x + (z > 18 ? q->rad_x * 4 / 5 : z > 10 ? q->rad_x / 2
                                                          : 0);
}

/* Shells near the nucleus and far out carry little angular structure and take the 6 or 26 point rules; pruning the
 * tail closer than 8 radii moved excitation energies by up to 8 meV. From
 * potassium on, d shells reach into both regions, so every shell takes the full rule. */
static void prune(int z, double r, double ra, int *tiny, int *small) {
    *tiny = z <= 18 && (r < 0.12 * ra || r > 12.0 * ra);
    *small = z <= 18 && !*tiny && (r < 0.30 * ra || r > 8.0 * ra);
}

static void mkgrid(gdft_grid *g, const gdft_mol *m, const qgrid_t *q, int cache_ord, int nthreads) {
    GDFT_SPAN_FN("drv");
    memset(g, 0, sizeof(*g));
    const double ln2 = log(2.0);
    int64_t *atom_off = malloc((size_t)(m->natm + 1) * sizeof(int64_t));
    atom_off[0] = 0;
    for (int a = 0; a < m->natm; a++) {
        int nrad = rad_count(q, m->z[a]);
        double ra = (double)bs_rad(m->z[a]);
        double step = M_PI / (double)(nrad + 1);
        int64_t cnt = 0;
        for (int ir = 1; ir <= nrad; ir++) {
            double node = cos(step * (double)ir);
            double r = -pow(1.0 + node, 0.6) * log((1.0 - node) / 2.0) / ln2;
            int use_tiny, use_small;
            prune(m->z[a], r, ra, &use_tiny, &use_small);
            cnt += use_tiny ? 6 : (use_small ? 26 : q->nang);
        }
        atom_off[a + 1] = atom_off[a] + cnt;
    }
    const int64_t np_raw = atom_off[m->natm];
    float *raw_pts = malloc((size_t)(3 * np_raw) * sizeof(float));
    float *raw_wts = malloc((size_t)np_raw * sizeof(float));
    int64_t *raw_own = malloc((size_t)np_raw * sizeof(int64_t));
    /* Exact 26-point Lebedev (L=7) weights for core/far-tail radial pruning (reuses LEB_PTS[0..25]). */
    static const float LEB26_W[3] = {
        (float)(4.0 * M_PI / 21.0),
        (float)(4.0 * M_PI * 4.0 / 105.0),
        (float)(4.0 * M_PI * 9.0 / 280.0)
    };
    static const float LEB6_W = (float)(4.0 * M_PI / 6.0);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(dynamic, 1) nowait
        for (int a = 0; a < m->natm; a++) {
            int64_t pos = atom_off[a];
            int nrad = rad_count(q, m->z[a]);
            double ra = (double)bs_rad(m->z[a]);
            double step = M_PI / (double)(nrad + 1);
            for (int ir = 1; ir <= nrad; ir++) {
                double ang = step * (double)ir;
                double node = cos(ang);
                double logt = log((1.0 - node) / 2.0);
                double r = -pow(1.0 + node, 0.6) * logt / ln2;
                double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 * (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
                double wr = r * r * dr;
                int use_tiny, use_small;
                prune(m->z[a], r, ra, &use_tiny, &use_small);
                int nang = use_tiny ? 6 : (use_small ? 26 : q->nang);
                const float (*rule)[4] = use_tiny || use_small ? LEB_PTS : q->ang;
                for (int il = 0; il < nang; il++) {
                    float x = m->xyz_f[3 * a + 0] + (float)r * rule[il][0];
                    float y = m->xyz_f[3 * a + 1] + (float)r * rule[il][1];
                    float z = m->xyz_f[3 * a + 2] + (float)r * rule[il][2];
                    float aw = use_tiny ? LEB6_W
                                        : ((use_small || q->nang == 26) ? (il < 6 ? LEB26_W[0] : (il < 18 ? LEB26_W[1] : LEB26_W[2]))
                                                                        : rule[il][3]);
                    raw_pts[3 * pos + 0] = x;
                    raw_pts[3 * pos + 1] = y;
                    raw_pts[3 * pos + 2] = z;
                    raw_wts[pos] = (float)(wr * (double)aw);
                    raw_own[pos] = a;
                    pos++;
                }
            }
        }
    }
    free(atom_off);

    float *inv_dist = calloc((size_t)(m->natm * m->natm), sizeof(float));
    float *adjust = calloc((size_t)(m->natm * m->natm), sizeof(float));
    for (int a = 0; a < m->natm; a++) {
        float ra = bs_rad(m->z[a]);
        for (int b = 0; b < m->natm; b++) {
            if (a == b)
                continue;
            float dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            float dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            float dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            inv_dist[a * m->natm + b] = d > 1e-12f ? 1.0f / d : 0.0f;
            float rb = bs_rad(m->z[b]);
            float chi = sqrtf(ra / rb);
            float u = (chi - 1.0f) / (chi + 1.0f);
            float aab = u / (u * u - 1.0f);
            if (aab > 0.5f)
                aab = 0.5f;
            if (aab < -0.5f)
                aab = -0.5f;
            adjust[a * m->natm + b] = aab;
        }
    }
    float *becke_w = malloc((size_t)np_raw * sizeof(float));
    float *raw_rad = malloc((size_t)np_raw * sizeof(float));
    gdft_becke(raw_pts, raw_own, np_raw, m->xyz_f, m->natm, inv_dist, adjust, 3, becke_w, nthreads);

    int64_t nkeep = 0;
    float pmin[3] = { 1e30f, 1e30f, 1e30f }, pmax[3] = { -1e30f, -1e30f, -1e30f };
    for (int64_t i = 0; i < np_raw; i++) {
        float w = raw_wts[i] * becke_w[i];
        if (w > 1e-12f) {
            raw_rad[nkeep] = raw_wts[i];
            raw_wts[nkeep] = w;
            raw_own[nkeep] = raw_own[i];
            raw_pts[3 * nkeep + 0] = raw_pts[3 * i + 0];
            raw_pts[3 * nkeep + 1] = raw_pts[3 * i + 1];
            raw_pts[3 * nkeep + 2] = raw_pts[3 * i + 2];
            for (int k = 0; k < 3; k++) {
                if (raw_pts[3 * nkeep + k] < pmin[k])
                    pmin[k] = raw_pts[3 * nkeep + k];
                if (raw_pts[3 * nkeep + k] > pmax[k])
                    pmax[k] = raw_pts[3 * nkeep + k];
            }
            nkeep++;
        }
    }
    free(becke_w);

    morton_t *items = malloc((size_t)(2 * nkeep) * sizeof(morton_t));
    float scl[3];
    for (int k = 0; k < 3; k++) {
        float span = pmax[k] - pmin[k];
        scl[k] = span > 1e-6f ? (1023.0f / span) : 0.0f;
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < nkeep; i++) {
            float fx = (raw_pts[3 * i + 0] - pmin[0]) * scl[0];
            float fy = (raw_pts[3 * i + 1] - pmin[1]) * scl[1];
            float fz = (raw_pts[3 * i + 2] - pmin[2]) * scl[2];
            uint32_t ix = fx <= 0.0f ? 0u : fx >= 1023.0f ? 1023u
                                                          : (uint32_t)fx;
            uint32_t iy = fy <= 0.0f ? 0u : fy >= 1023.0f ? 1023u
                                                          : (uint32_t)fy;
            uint32_t iz = fz <= 0.0f ? 0u : fz >= 1023.0f ? 1023u
                                                          : (uint32_t)fz;
            items[i].code = (spread3(ix) << 2) | (spread3(iy) << 1) | spread3(iz);
            items[i].idx = (int32_t)i;
        }
    }
    const morton_t *order = rsort(items, items + nkeep, nkeep);

    g->npt = nkeep;
    const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
    g->pts = malloc((size_t)(3 * nkeep) * sizeof(float));
    /* wts layout: [0..nkeep) total weights, [nkeep..2*nkeep) rad_wts, [2*nkeep..+nn_atm) inv_dist, [+nn_atm..+2*nn_atm) adjust */
    g->wts = malloc((size_t)(2 * nkeep + 2 * nn_atm) * sizeof(float));
    const int64_t CHUNK = 256;
    g->nblk = (nkeep + CHUNK - 1) / CHUNK;
    /* blks layout: [0..nblk] block offsets, [nblk+1..nblk+1+nkeep) owner atom index per point */
    g->blks = malloc((size_t)(g->nblk + 1 + nkeep) * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblk; b++)
        g->blks[b] = b * CHUNK;
    g->blks[g->nblk] = nkeep;
    int64_t *own_dst = g->blks + g->nblk + 1;
    float *rad_dst = g->wts + nkeep;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < nkeep; i++) {
            int64_t src = order[i].idx;
            g->pts[3 * i + 0] = raw_pts[3 * src + 0];
            g->pts[3 * i + 1] = raw_pts[3 * src + 1];
            g->pts[3 * i + 2] = raw_pts[3 * src + 2];
            g->wts[i] = raw_wts[src];
            rad_dst[i] = raw_rad[src];
            own_dst[i] = raw_own[src];
        }
    }
    memcpy(g->wts + 2 * nkeep, inv_dist, (size_t)nn_atm * sizeof(float));
    memcpy(g->wts + 2 * nkeep + nn_atm, adjust, (size_t)nn_atm * sizeof(float));
    free(items);
    free(raw_pts);
    free(raw_wts);
    free(raw_rad);
    free(raw_own);
    free(inv_dist);
    free(adjust);

    g->act = calloc((size_t)g->nblk, sizeof(int64_t));
    g->starts = calloc((size_t)g->nblk, sizeof(int64_t));
    g->offs = malloc((size_t)g->nblk * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblk; b++)
        g->starts[b] = b * m->nao;
    int64_t *tmp_fns = malloc((size_t)(g->nblk * m->nao) * sizeof(int64_t));
    g->xc_grid = (gdft_xcgrid) { g->nblk, g->blks, g->pts, g->wts, g->act, tmp_fns, g->starts, g->offs, NULL, cache_ord };
    gdft_xc_select(&m->xc_basis, &g->xc_grid, nthreads, 1e-10f, tmp_fns, g->act);

    int64_t tot_fns = 0;
    for (int64_t b = 0; b < g->nblk; b++)
        tot_fns += g->act[b];
    g->fns = malloc((size_t)(tot_fns > 0 ? tot_fns : 1) * sizeof(int64_t));
    int64_t cur = 0, cache_elems = 0;
    for (int64_t b = 0; b < g->nblk; b++) {
        g->starts[b] = cur;
        if (g->act[b] > 0)
            memcpy(g->fns + cur, tmp_fns + b * m->nao, (size_t)g->act[b] * sizeof(int64_t));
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
    const qgrid_t fine = { 50, 75, LEB_N, LEB_PTS };
    mkgrid(g, m, &fine, cache_ord, nthreads);
}

void gdft_grid_cinit(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads) {
    const qgrid_t coarse = { 35, 35, LEBC_N, LEBC };
    mkgrid(g, m, &coarse, cache_ord, nthreads);
}

static const float LEB50[50][4] = {
    { 1.000000000f, 0.000000000f, 0.000000000f, 0.159572960f },
    { -1.000000000f, 0.000000000f, 0.000000000f, 0.159572960f },
    { 0.000000000f, 1.000000000f, 0.000000000f, 0.159572960f },
    { 0.000000000f, -1.000000000f, 0.000000000f, 0.159572960f },
    { 0.000000000f, 0.000000000f, 1.000000000f, 0.159572960f },
    { 0.000000000f, 0.000000000f, -1.000000000f, 0.159572960f },
    { 0.000000000f, 0.707106781f, 0.707106781f, 0.283685263f },
    { 0.000000000f, -0.707106781f, 0.707106781f, 0.283685263f },
    { 0.000000000f, 0.707106781f, -0.707106781f, 0.283685263f },
    { 0.000000000f, -0.707106781f, -0.707106781f, 0.283685263f },
    { 0.707106781f, 0.000000000f, 0.707106781f, 0.283685263f },
    { -0.707106781f, 0.000000000f, 0.707106781f, 0.283685263f },
    { 0.707106781f, 0.000000000f, -0.707106781f, 0.283685263f },
    { -0.707106781f, 0.000000000f, -0.707106781f, 0.283685263f },
    { 0.707106781f, 0.707106781f, 0.000000000f, 0.283685263f },
    { -0.707106781f, 0.707106781f, 0.000000000f, 0.283685263f },
    { 0.707106781f, -0.707106781f, 0.000000000f, 0.283685263f },
    { -0.707106781f, -0.707106781f, 0.000000000f, 0.283685263f },
    { 0.577350269f, 0.577350269f, 0.577350269f, 0.265071880f },
    { -0.577350269f, 0.577350269f, 0.577350269f, 0.265071880f },
    { 0.577350269f, -0.577350269f, 0.577350269f, 0.265071880f },
    { -0.577350269f, -0.577350269f, 0.577350269f, 0.265071880f },
    { 0.577350269f, 0.577350269f, -0.577350269f, 0.265071880f },
    { -0.577350269f, 0.577350269f, -0.577350269f, 0.265071880f },
    { 0.577350269f, -0.577350269f, -0.577350269f, 0.265071880f },
    { -0.577350269f, -0.577350269f, -0.577350269f, 0.265071880f },
    { 0.301511345f, 0.301511345f, 0.904534034f, 0.253505611f },
    { -0.301511345f, 0.301511345f, 0.904534034f, 0.253505611f },
    { 0.301511345f, -0.301511345f, 0.904534034f, 0.253505611f },
    { -0.301511345f, -0.301511345f, 0.904534034f, 0.253505611f },
    { 0.301511345f, 0.301511345f, -0.904534034f, 0.253505611f },
    { -0.301511345f, 0.301511345f, -0.904534034f, 0.253505611f },
    { 0.301511345f, -0.301511345f, -0.904534034f, 0.253505611f },
    { -0.301511345f, -0.301511345f, -0.904534034f, 0.253505611f },
    { 0.301511345f, 0.904534034f, 0.301511345f, 0.253505611f },
    { -0.301511345f, 0.904534034f, 0.301511345f, 0.253505611f },
    { 0.301511345f, -0.904534034f, 0.301511345f, 0.253505611f },
    { -0.301511345f, -0.904534034f, 0.301511345f, 0.253505611f },
    { 0.301511345f, 0.904534034f, -0.301511345f, 0.253505611f },
    { -0.301511345f, 0.904534034f, -0.301511345f, 0.253505611f },
    { 0.301511345f, -0.904534034f, -0.301511345f, 0.253505611f },
    { -0.301511345f, -0.904534034f, -0.301511345f, 0.253505611f },
    { 0.904534034f, 0.301511345f, 0.301511345f, 0.253505611f },
    { -0.904534034f, 0.301511345f, 0.301511345f, 0.253505611f },
    { 0.904534034f, -0.301511345f, 0.301511345f, 0.253505611f },
    { -0.904534034f, -0.301511345f, 0.301511345f, 0.253505611f },
    { 0.904534034f, 0.301511345f, -0.301511345f, 0.253505611f },
    { -0.904534034f, 0.301511345f, -0.301511345f, 0.253505611f },
    { 0.904534034f, -0.301511345f, -0.301511345f, 0.253505611f },
    { -0.904534034f, -0.301511345f, -0.301511345f, 0.253505611f },
};
void gdft_grid_cosx_init(gdft_grid *g, const gdft_mol *m, int nthreads) {
    const qgrid_t cosx = { 28, 32, 50, LEB50 };
    mkgrid(g, m, &cosx, 0, nthreads);
}

void gdft_grid_init_lvl(gdft_grid *g, const gdft_mol *m, int lvl, int cache_ord, int nthreads) {
    if (lvl == 1) {
        const qgrid_t c = { 35, 35, LEBC_N, LEBC };
        mkgrid(g, m, &c, cache_ord, nthreads);
        return;
    }
    if (lvl == 3) {
        const qgrid_t uf = { 99, 99, LEB_N, LEB_PTS };
        mkgrid(g, m, &uf, cache_ord, nthreads);
        return;
    }
    if (lvl == 4) {
        const qgrid_t sf = { 150, 175, LEB_N, LEB_PTS };
        mkgrid(g, m, &sf, cache_ord, nthreads);
        return;
    }
    gdft_grid_init(g, m, cache_ord, nthreads);
}
