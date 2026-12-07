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
    const double (*ang)[4];
    int unpruned;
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
static const double LEB50[50][4];

/* Dasgupta-Herbert SG-2/SG-3 style radial-zone pruning: 6-pt deep core/far tail,
 * 26-pt inner/outer shell, 50-pt intermediate transition shell, full rule in valence. */
static int prune_nang(int z, double r, double ra, int full_nang) {
    if (z > 18)
        return full_nang;
    if (r < 0.12 * ra || r > 12.0 * ra)
        return 6 < full_nang ? 6 : full_nang;
    if (r < 0.30 * ra || r > 8.5 * ra)
        return 26 < full_nang ? 26 : full_nang;
    if (full_nang > 50 && (r < 0.50 * ra || r > 6.5 * ra))
        return 50;
    return full_nang;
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
            cnt += q->unpruned ? q->nang : prune_nang(m->z[a], r, ra, q->nang);
        }
        atom_off[a + 1] = atom_off[a] + cnt;
    }
    const int64_t np_raw = atom_off[m->natm];
    double *raw_pts = malloc((size_t)(3 * np_raw) * sizeof(double));
    double *raw_wts = malloc((size_t)np_raw * sizeof(double));
    int64_t *raw_own = malloc((size_t)np_raw * sizeof(int64_t));
    /* Exact 26-point Lebedev (L=7) weights for core/far-tail radial pruning (reuses LEB_PTS[0..25]). */
    static const double LEB26_W[3] = {
        (double)(4.0 * M_PI / 21.0),
        (double)(4.0 * M_PI * 4.0 / 105.0),
        (double)(4.0 * M_PI * 9.0 / 280.0)
    };
    static const double LEB6_W = (double)(4.0 * M_PI / 6.0);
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
                const int nang = q->unpruned ? q->nang : prune_nang(m->z[a], r, ra, q->nang);
                const double (*rule)[4] = (nang == 6 || nang == 26) ? LEB_PTS : (nang == 50 ? LEB50 : q->ang);
                for (int il = 0; il < nang; il++) {
                    double x = m->xyz_f[3 * a + 0] + (double)r * rule[il][0];
                    double y = m->xyz_f[3 * a + 1] + (double)r * rule[il][1];
                    double z = m->xyz_f[3 * a + 2] + (double)r * rule[il][2];
                    double aw = (nang == 6) ? LEB6_W
                                            : (nang == 26 ? (il < 6 ? LEB26_W[0] : (il < 18 ? LEB26_W[1] : LEB26_W[2]))
                                                          : rule[il][3]);
                    raw_pts[3 * pos + 0] = x;
                    raw_pts[3 * pos + 1] = y;
                    raw_pts[3 * pos + 2] = z;
                    raw_wts[pos] = (double)(wr * (double)aw);
                    raw_own[pos] = a;
                    pos++;
                }
            }
        }
    }
    free(atom_off);

    double *inv_dist = (m->natm < 32) ? calloc((size_t)(m->natm * m->natm), sizeof(double)) : NULL;
    double *adjust = calloc((size_t)(m->natm * m->natm), sizeof(double));
    for (int a = 0; a < m->natm; a++) {
        double ra = bs_rad(m->z[a]);
        for (int b = 0; b < m->natm; b++) {
            if (a == b)
                continue;
            if (inv_dist) {
                double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
                double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
                double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
                double d = sqrt(dx * dx + dy * dy + dz * dz);
                inv_dist[a * m->natm + b] = d > 1e-12 ? 1.0 / d : 0.0;
            }
            double rb = bs_rad(m->z[b]);
            double chi = sqrt(ra / rb);
            double u = (chi - 1.0) / (chi + 1.0);
            double aab = u / (u * u - 1.0);
            if (aab > 0.5)
                aab = 0.5;
            if (aab < -0.5)
                aab = -0.5;
            adjust[a * m->natm + b] = aab;
        }
    }
    double *becke_w = malloc((size_t)np_raw * sizeof(double));
    double *raw_rad = malloc((size_t)np_raw * sizeof(double));
    gdft_becke(raw_pts, raw_own, np_raw, m->xyz_f, m->natm, inv_dist, adjust, 3, becke_w, nthreads);

    int64_t nkeep = 0;
    double pmin[3] = { 1e30, 1e30, 1e30 }, pmax[3] = { -1e30, -1e30, -1e30 };
    for (int64_t i = 0; i < np_raw; i++) {
        double w = raw_wts[i] * becke_w[i];
        if (w > 1e-12) {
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
    double scl[3];
    for (int k = 0; k < 3; k++) {
        double span = pmax[k] - pmin[k];
        scl[k] = span > 1e-6 ? (1023.0 / span) : 0.0;
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("drv");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < nkeep; i++) {
            double fx = (raw_pts[3 * i + 0] - pmin[0]) * scl[0];
            double fy = (raw_pts[3 * i + 1] - pmin[1]) * scl[1];
            double fz = (raw_pts[3 * i + 2] - pmin[2]) * scl[2];
            uint32_t ix = fx <= 0.0 ? 0u : fx >= 1023.0 ? 1023u
                                                          : (uint32_t)fx;
            uint32_t iy = fy <= 0.0 ? 0u : fy >= 1023.0 ? 1023u
                                                          : (uint32_t)fy;
            uint32_t iz = fz <= 0.0 ? 0u : fz >= 1023.0 ? 1023u
                                                          : (uint32_t)fz;
            items[i].code = (spread3(ix) << 2) | (spread3(iy) << 1) | spread3(iz);
            items[i].idx = (int32_t)i;
        }
    }
    const morton_t *order = rsort(items, items + nkeep, nkeep);

    g->npt = nkeep;
    const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
    g->pts = malloc((size_t)(3 * nkeep) * sizeof(double));
    /* wts layout: [0..nkeep) total weights, [nkeep..2*nkeep) rad_wts, [2*nkeep..+nn_atm) inv_dist, [+nn_atm..+2*nn_atm) adjust */
    g->wts = malloc((size_t)(2 * nkeep + 2 * nn_atm) * sizeof(double));
    const int64_t CHUNK = 256;
    g->nblk = (nkeep + CHUNK - 1) / CHUNK;
    /* blks layout: [0..nblk] block offsets, [nblk+1..nblk+1+nkeep) owner atom index per point */
    g->blks = malloc((size_t)(g->nblk + 1 + nkeep) * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblk; b++)
        g->blks[b] = b * CHUNK;
    g->blks[g->nblk] = nkeep;
    int64_t *own_dst = g->blks + g->nblk + 1;
    double *rad_dst = g->wts + nkeep;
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
    memcpy(g->wts + 2 * nkeep, inv_dist, (size_t)nn_atm * sizeof(double));
    memcpy(g->wts + 2 * nkeep + nn_atm, adjust, (size_t)nn_atm * sizeof(double));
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
    gdft_xc_select(&m->xc_basis, &g->xc_grid, nthreads, 1e-10, tmp_fns, g->act);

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
    g->cache = malloc((size_t)(cache_elems > 0 ? cache_elems : 1) * sizeof(double));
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

static const double LEB50[50][4] = {
    { 1.000000000, 0.000000000, 0.000000000, 0.159572960 },
    { -1.000000000, 0.000000000, 0.000000000, 0.159572960 },
    { 0.000000000, 1.000000000, 0.000000000, 0.159572960 },
    { 0.000000000, -1.000000000, 0.000000000, 0.159572960 },
    { 0.000000000, 0.000000000, 1.000000000, 0.159572960 },
    { 0.000000000, 0.000000000, -1.000000000, 0.159572960 },
    { 0.000000000, 0.707106781, 0.707106781, 0.283685263 },
    { 0.000000000, -0.707106781, 0.707106781, 0.283685263 },
    { 0.000000000, 0.707106781, -0.707106781, 0.283685263 },
    { 0.000000000, -0.707106781, -0.707106781, 0.283685263 },
    { 0.707106781, 0.000000000, 0.707106781, 0.283685263 },
    { -0.707106781, 0.000000000, 0.707106781, 0.283685263 },
    { 0.707106781, 0.000000000, -0.707106781, 0.283685263 },
    { -0.707106781, 0.000000000, -0.707106781, 0.283685263 },
    { 0.707106781, 0.707106781, 0.000000000, 0.283685263 },
    { -0.707106781, 0.707106781, 0.000000000, 0.283685263 },
    { 0.707106781, -0.707106781, 0.000000000, 0.283685263 },
    { -0.707106781, -0.707106781, 0.000000000, 0.283685263 },
    { 0.577350269, 0.577350269, 0.577350269, 0.265071880 },
    { -0.577350269, 0.577350269, 0.577350269, 0.265071880 },
    { 0.577350269, -0.577350269, 0.577350269, 0.265071880 },
    { -0.577350269, -0.577350269, 0.577350269, 0.265071880 },
    { 0.577350269, 0.577350269, -0.577350269, 0.265071880 },
    { -0.577350269, 0.577350269, -0.577350269, 0.265071880 },
    { 0.577350269, -0.577350269, -0.577350269, 0.265071880 },
    { -0.577350269, -0.577350269, -0.577350269, 0.265071880 },
    { 0.301511345, 0.301511345, 0.904534034, 0.253505611 },
    { -0.301511345, 0.301511345, 0.904534034, 0.253505611 },
    { 0.301511345, -0.301511345, 0.904534034, 0.253505611 },
    { -0.301511345, -0.301511345, 0.904534034, 0.253505611 },
    { 0.301511345, 0.301511345, -0.904534034, 0.253505611 },
    { -0.301511345, 0.301511345, -0.904534034, 0.253505611 },
    { 0.301511345, -0.301511345, -0.904534034, 0.253505611 },
    { -0.301511345, -0.301511345, -0.904534034, 0.253505611 },
    { 0.301511345, 0.904534034, 0.301511345, 0.253505611 },
    { -0.301511345, 0.904534034, 0.301511345, 0.253505611 },
    { 0.301511345, -0.904534034, 0.301511345, 0.253505611 },
    { -0.301511345, -0.904534034, 0.301511345, 0.253505611 },
    { 0.301511345, 0.904534034, -0.301511345, 0.253505611 },
    { -0.301511345, 0.904534034, -0.301511345, 0.253505611 },
    { 0.301511345, -0.904534034, -0.301511345, 0.253505611 },
    { -0.301511345, -0.904534034, -0.301511345, 0.253505611 },
    { 0.904534034, 0.301511345, 0.301511345, 0.253505611 },
    { -0.904534034, 0.301511345, 0.301511345, 0.253505611 },
    { 0.904534034, -0.301511345, 0.301511345, 0.253505611 },
    { -0.904534034, -0.301511345, 0.301511345, 0.253505611 },
    { 0.904534034, 0.301511345, -0.301511345, 0.253505611 },
    { -0.904534034, 0.301511345, -0.301511345, 0.253505611 },
    { 0.904534034, -0.301511345, -0.301511345, 0.253505611 },
    { -0.904534034, -0.301511345, -0.301511345, 0.253505611 },
};
void gdft_grid_cosx_init(gdft_grid *g, const gdft_mol *m, int nthreads) {
    /* ORCA-5 DefGrid2-class COSX grid (Helmich-Paris et al., JCP 155, 104109, 2021): 35/52 radial, 110-pt Lebedev. */
    const qgrid_t cosx = { 35, 35, LEBC_N, LEBC };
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
    if (lvl >= 4) {
        const qgrid_t sf = { 120, 150, LEB590_N, LEB590, 1 };
        mkgrid(g, m, &sf, cache_ord, nthreads);
        return;
    }
    gdft_grid_init(g, m, cache_ord, nthreads);
}
