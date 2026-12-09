/* Native C11 float64 linear-scaling O(N) spatial-hash ACE MLIP and online O(d^2) Bayesian AIMD kernels. */
#include "gdft/gdft_mlip.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_common.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

static const double _MLIP_PI = 3.14159265358979323846264338327950288;
static const double _MLIP_SQRT3 = 1.73205080756887729352744634150587237;
static const double _MLIP_SQRT3_8 = 0.61237243569579452454932101867647285;
static const double _MLIP_SQRT15 = 3.87298334620741688517926539978239961;
static const double _MLIP_SQRT5_8 = 0.79056941504209483299972338610817624;
static const double _MLIP_KB_HA = GDFT_BOLTZMANN_JK / GDFT_HARTREE_J;

void gdft_mlip_cfg_init(gdft_mlip_cfg *cfg) {
    if (!cfg)
        return;
    cfg->r_cut = GDFT_MLIP_R_CUT;
    cfg->n_rad = GDFT_MLIP_N_RAD;
    cfg->l_max = GDFT_MLIP_L_MAX;
    cfg->n_species = GDFT_MLIP_N_SPECIES;
    cfg->prior_alpha = GDFT_MLIP_PRIOR_ALPHA;
    cfg->noise_beta = GDFT_MLIP_NOISE_BETA;
    cfg->force_weight = GDFT_MLIP_FORCE_WEIGHT;
    cfg->unc_thresh = GDFT_MLIP_UNC_THRESH;
    cfg->dt_au = GDFT_MLIP_DT_AU;
    cfg->diag_jitter = GDFT_MLIP_DIAG_JITTER;
    cfg->friction_au = GDFT_MLIP_FRICTION_AU;
    cfg->temp_k = GDFT_MLIP_TEMP_K;
    cfg->nthreads = 0;
    cfg->rng_seed = GDFT_MLIP_RNG_SEED;
}

static gdft_mlip_cfg mlip_resolve_cfg(const gdft_mlip_cfg *cfg) {
    gdft_mlip_cfg c;
    if (cfg)
        c = *cfg;
    else
        gdft_mlip_cfg_init(&c);
    return c;
}

static int mlip_valid_cfg(const gdft_mlip_cfg *c) {
    if (!(c->r_cut > 0.0) || !isfinite(c->r_cut))
        return 0;
    if (c->n_rad < 1 || c->l_max < 0 || c->l_max > GDFT_MLIP_MAX_L)
        return 0;
    if (c->n_species < 1)
        return 0;
    if (!(c->prior_alpha > 0.0) || !isfinite(c->prior_alpha))
        return 0;
    if (!(c->noise_beta > 0.0) || !isfinite(c->noise_beta))
        return 0;
    if (c->force_weight < 0.0 || !isfinite(c->force_weight))
        return 0;
    if (c->unc_thresh < 0.0 || !isfinite(c->unc_thresh))
        return 0;
    if (!(c->dt_au > 0.0) || !isfinite(c->dt_au))
        return 0;
    if (c->diag_jitter < 0.0 || !isfinite(c->diag_jitter))
        return 0;
    if (c->friction_au < 0.0 || !isfinite(c->friction_au))
        return 0;
    if (c->temp_k < 0.0 || !isfinite(c->temp_k))
        return 0;
    return 1;
}

static inline int mlip_pair_idx(int s1, int s2, int n_sp) {
    const int a = s1 <= s2 ? s1 : s2;
    const int b = s1 <= s2 ? s2 : s1;
    return a * n_sp - (a * (a - 1)) / 2 + (b - a);
}

static inline int mlip_dim_sp(const gdft_mlip_cfg *c) {
    const int s = c->n_species;
    const int n_pair = (s * (s + 1)) / 2;
    return 1 + s * c->n_rad + n_pair * c->n_rad * (c->l_max + 1);
}

int gdft_mlip_dim(const gdft_mlip_cfg *cfg) {
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c))
        return -1;
    return c.n_species * mlip_dim_sp(&c);
}

static inline int mlip_n_ylm(int l_max) { return (l_max + 1) * (l_max + 1); }

static inline int mlip_floor_div(int a, int b) {
    const int q = a / b;
    const int r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? q - 1 : q;
}

static inline int mlip_wrap_mod(int a, int b) {
    const int r = a % b;
    return r < 0 ? r + b : r;
}

static inline int mlip_hash3(int cx, int cy, int cz, int mask) {
    const uint64_t hx = (uint64_t)(uint32_t)cx * 73856093ULL;
    const uint64_t hy = (uint64_t)(uint32_t)cy * 19349663ULL;
    const uint64_t hz = (uint64_t)(uint32_t)cz * 83492791ULL;
    return (int)((hx ^ hy ^ hz) & (uint64_t)mask);
}

static double mlip_dot(int n, const double *a, const double *b) {
    double sum = 0.0;
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t acc = vdupq_n_f64(0.0);
    for (; i + 1 < n; i += 2)
        acc = vfmaq_f64(acc, vld1q_f64(a + i), vld1q_f64(b + i));
    sum = vaddvq_f64(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d acc = _mm256_setzero_pd();
    for (; i + 3 < n; i += 4)
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc);
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

static void mlip_axpy(int n, double alpha, const double *x, double *y) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 1 < n; i += 2) {
        float64x2_t vy = vld1q_f64(y + i);
        vy = vfmaq_f64(vy, va, vld1q_f64(x + i));
        vst1q_f64(y + i, vy);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d va = _mm256_set1_pd(alpha);
    for (; i + 3 < n; i += 4) {
        __m256d vy = _mm256_loadu_pd(y + i);
        vy = _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), vy);
        _mm256_storeu_pd(y + i, vy);
    }
#endif
    for (; i < n; i++)
        y[i] += alpha * x[i];
}

static void mlip_radial_eval(double r, double inv_rcut, int n_rad, double *g, double *dg) {
    const double u = r * inv_rcut;
    const double om = 1.0 - u;
    const double om2 = om * om;
    const double fc = om2 * om * (1.0 + u * (3.0 + 6.0 * u));
    const double dfc = dg ? (-30.0 * u * u * om2 * inv_rcut) : 0.0;
    const double x = 2.0 * u - 1.0;
    const double dx = 2.0 * inv_rcut;

    double t_prev = 1.0;
    double dt_prev = 0.0;
    g[0] = fc;
    if (dg)
        dg[0] = dfc;
    if (n_rad == 1)
        return;

    double t_cur = x;
    double dt_cur = 1.0;
    g[1] = fc * t_cur;
    if (dg)
        dg[1] = dfc * t_cur + fc * dx * dt_cur;

    for (int n = 2; n < n_rad; n++) {
        const double t_next = 2.0 * x * t_cur - t_prev;
        const double dt_next = 2.0 * t_cur + 2.0 * x * dt_cur - dt_prev;
        g[n] = fc * t_next;
        if (dg)
            dg[n] = dfc * t_next + fc * dx * dt_next;
        t_prev = t_cur;
        t_cur = t_next;
        dt_prev = dt_cur;
        dt_cur = dt_next;
    }
}

static void mlip_ylm_eval(double ux, double uy, double uz, int l_max, double *ylm) {
    ylm[0] = 1.0;
    if (l_max < 1)
        return;
    ylm[1] = ux;
    ylm[2] = uy;
    ylm[3] = uz;
    if (l_max < 2)
        return;
    const double x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    ylm[4] = _MLIP_SQRT3 * ux * uy;
    ylm[5] = _MLIP_SQRT3 * uy * uz;
    ylm[6] = _MLIP_SQRT3 * uz * ux;
    ylm[7] = 0.5 * _MLIP_SQRT3 * (x2 - y2);
    ylm[8] = 0.5 * (3.0 * z2 - 1.0);
    if (l_max < 3)
        return;
    ylm[9] = 0.5 * uz * (5.0 * z2 - 3.0);
    ylm[10] = _MLIP_SQRT3_8 * ux * (5.0 * z2 - 1.0);
    ylm[11] = _MLIP_SQRT3_8 * uy * (5.0 * z2 - 1.0);
    ylm[12] = 0.5 * _MLIP_SQRT15 * uz * (x2 - y2);
    ylm[13] = _MLIP_SQRT15 * ux * uy * uz;
    ylm[14] = _MLIP_SQRT5_8 * ux * (x2 - 3.0 * y2);
    ylm[15] = _MLIP_SQRT5_8 * uy * (3.0 * x2 - y2);
}

static inline void mlip_proj_grad(double ux, double uy, double uz, double inv_r, double gx0,
    double gy0, double gz0, double *gx, double *gy, double *gz) {
    const double dot = ux * gx0 + uy * gy0 + uz * gz0;
    *gx = (gx0 - dot * ux) * inv_r;
    *gy = (gy0 - dot * uy) * inv_r;
    *gz = (gz0 - dot * uz) * inv_r;
}

static void mlip_ylm_grad(double ux, double uy, double uz, double inv_r, int l_max, double *ylm,
    double *gx, double *gy, double *gz) {
    mlip_ylm_eval(ux, uy, uz, l_max, ylm);
    gx[0] = 0.0;
    gy[0] = 0.0;
    gz[0] = 0.0;
    if (l_max < 1)
        return;
    mlip_proj_grad(ux, uy, uz, inv_r, 1.0, 0.0, 0.0, &gx[1], &gy[1], &gz[1]);
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, 1.0, 0.0, &gx[2], &gy[2], &gz[2]);
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, 0.0, 1.0, &gx[3], &gy[3], &gz[3]);
    if (l_max < 2)
        return;
    const double c2 = _MLIP_SQRT3;
    mlip_proj_grad(ux, uy, uz, inv_r, c2 * uy, c2 * ux, 0.0, &gx[4], &gy[4], &gz[4]);
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, c2 * uz, c2 * uy, &gx[5], &gy[5], &gz[5]);
    mlip_proj_grad(ux, uy, uz, inv_r, c2 * uz, 0.0, c2 * ux, &gx[6], &gy[6], &gz[6]);
    mlip_proj_grad(ux, uy, uz, inv_r, c2 * ux, -c2 * uy, 0.0, &gx[7], &gy[7], &gz[7]);
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, 0.0, 3.0 * uz, &gx[8], &gy[8], &gz[8]);
    if (l_max < 3)
        return;
    const double x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const double c3a = _MLIP_SQRT3_8, c3b = _MLIP_SQRT15, c3c = _MLIP_SQRT5_8;
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, 0.0, 0.5 * (15.0 * z2 - 3.0), &gx[9], &gy[9], &gz[9]);
    mlip_proj_grad(ux, uy, uz, inv_r, c3a * (5.0 * z2 - 1.0), 0.0, 10.0 * c3a * ux * uz, &gx[10],
        &gy[10], &gz[10]);
    mlip_proj_grad(ux, uy, uz, inv_r, 0.0, c3a * (5.0 * z2 - 1.0), 10.0 * c3a * uy * uz, &gx[11],
        &gy[11], &gz[11]);
    mlip_proj_grad(ux, uy, uz, inv_r, c3b * ux * uz, -c3b * uy * uz, 0.5 * c3b * (x2 - y2), &gx[12],
        &gy[12], &gz[12]);
    mlip_proj_grad(ux, uy, uz, inv_r, c3b * uy * uz, c3b * ux * uz, c3b * ux * uy, &gx[13], &gy[13],
        &gz[13]);
    mlip_proj_grad(ux, uy, uz, inv_r, 3.0 * c3c * (x2 - y2), -6.0 * c3c * ux * uy, 0.0, &gx[14],
        &gy[14], &gz[14]);
    mlip_proj_grad(ux, uy, uz, inv_r, 6.0 * c3c * ux * uy, 3.0 * c3c * (x2 - y2), 0.0, &gx[15],
        &gy[15], &gz[15]);
}

typedef struct {
    int pbc;
    int natm;
    int hash_mask;
    int ncell[3];
    int span[3];
    double cell[9];
    double inv_cell[9];
    double vol;
    double r_min[3];
    const double *xyz;
    double *frac;
    int *cx;
    int *cy;
    int *cz;
    int *head;
    int *next;
} mlip_grid;

static int mlip_cell_invert(const double cell[9], double inv[9], double *vol_out) {
    const double c00 = cell[4] * cell[8] - cell[5] * cell[7];
    const double c01 = cell[5] * cell[6] - cell[3] * cell[8];
    const double c02 = cell[3] * cell[7] - cell[4] * cell[6];
    const double det = cell[0] * c00 + cell[1] * c01 + cell[2] * c02;
    if (!isfinite(det) || fabs(det) < 1e-12)
        return GDFT_ERR_PARAM;
    const double idet = 1.0 / det;
    inv[0] = c00 * idet;
    inv[1] = (cell[2] * cell[7] - cell[1] * cell[8]) * idet;
    inv[2] = (cell[1] * cell[5] - cell[2] * cell[4]) * idet;
    inv[3] = c01 * idet;
    inv[4] = (cell[0] * cell[8] - cell[2] * cell[6]) * idet;
    inv[5] = (cell[2] * cell[3] - cell[0] * cell[5]) * idet;
    inv[6] = c02 * idet;
    inv[7] = (cell[1] * cell[6] - cell[0] * cell[7]) * idet;
    inv[8] = (cell[0] * cell[4] - cell[1] * cell[3]) * idet;
    *vol_out = fabs(det);
    return GDFT_OK;
}

static int mlip_grid_build(mlip_grid *g, int natm, const double *xyz, const double *cell,
    double r_cut) {
    memset(g, 0, sizeof(*g));
    g->natm = natm;
    g->xyz = xyz;
    int hsz = 64;
    while (hsz < 4 * natm && hsz < (1 << 24))
        hsz <<= 1;
    g->hash_mask = hsz - 1;
    g->cx = gdft_take((size_t)natm * sizeof(int));
    g->cy = gdft_take((size_t)natm * sizeof(int));
    g->cz = gdft_take((size_t)natm * sizeof(int));
    g->next = gdft_take((size_t)natm * sizeof(int));
    g->head = gdft_take((size_t)hsz * sizeof(int));
    for (int i = 0; i < hsz; i++)
        g->head[i] = -1;

    if (cell) {
        g->pbc = 1;
        memcpy(g->cell, cell, 9 * sizeof(double));
        const int rc = mlip_cell_invert(cell, g->inv_cell, &g->vol);
        if (rc != GDFT_OK)
            return rc;
        for (int a = 0; a < 3; a++) {
            const double nx = g->inv_cell[a], ny = g->inv_cell[3 + a], nz = g->inv_cell[6 + a];
            const double inv_h = sqrt(nx * nx + ny * ny + nz * nz);
            const double h = inv_h > 0.0 ? (1.0 / inv_h) : 0.0;
            const int nc = (int)floor(h / r_cut);
            g->ncell[a] = nc >= 1 ? nc : 1;
            const int sp = (int)ceil((r_cut * (double)g->ncell[a]) / h);
            g->span[a] = sp >= 1 ? sp : 1;
        }
        g->frac = gdft_take((size_t)3 * (size_t)natm * sizeof(double));
        for (int i = 0; i < natm; i++) {
            const double x = xyz[3 * i + 0], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
            int c3[3];
            for (int a = 0; a < 3; a++) {
                double f = x * g->inv_cell[a] + y * g->inv_cell[3 + a] + z * g->inv_cell[6 + a];
                f -= floor(f);
                if (f >= 1.0)
                    f = 0.0;
                g->frac[3 * i + a] = f;
                int ci = (int)floor(f * (double)g->ncell[a]);
                if (ci >= g->ncell[a])
                    ci = g->ncell[a] - 1;
                if (ci < 0)
                    ci = 0;
                c3[a] = ci;
            }
            g->cx[i] = c3[0];
            g->cy[i] = c3[1];
            g->cz[i] = c3[2];
            const int h = mlip_hash3(c3[0], c3[1], c3[2], g->hash_mask);
            g->next[i] = g->head[h];
            g->head[h] = i;
        }
    } else {
        g->pbc = 0;
        g->span[0] = g->span[1] = g->span[2] = 1;
        g->r_min[0] = xyz[0];
        g->r_min[1] = xyz[1];
        g->r_min[2] = xyz[2];
        for (int i = 1; i < natm; i++) {
            for (int a = 0; a < 3; a++) {
                if (xyz[3 * i + a] < g->r_min[a])
                    g->r_min[a] = xyz[3 * i + a];
            }
        }
        const double inv_rc = 1.0 / r_cut;
        for (int i = 0; i < natm; i++) {
            const int cx = (int)floor((xyz[3 * i + 0] - g->r_min[0]) * inv_rc);
            const int cy = (int)floor((xyz[3 * i + 1] - g->r_min[1]) * inv_rc);
            const int cz = (int)floor((xyz[3 * i + 2] - g->r_min[2]) * inv_rc);
            g->cx[i] = cx;
            g->cy[i] = cy;
            g->cz[i] = cz;
            const int h = mlip_hash3(cx, cy, cz, g->hash_mask);
            g->next[i] = g->head[h];
            g->head[h] = i;
        }
    }
    return GDFT_OK;
}

static int mlip_validate_atoms(const gdft_mlip_cfg *c, int natm, const int *species,
    const double *xyz) {
    if (natm < 1 || !species || !xyz)
        return GDFT_ERR_PARAM;
    for (int i = 0; i < natm; i++) {
        if (species[i] < 0 || species[i] >= c->n_species)
            return GDFT_ERR_PARAM;
        if (!isfinite(xyz[3 * i]) || !isfinite(xyz[3 * i + 1]) || !isfinite(xyz[3 * i + 2]))
            return GDFT_ERR_GEOM_NONFINITE;
    }
    return GDFT_OK;
}

static inline void mlip_nbr_disp(const mlip_grid *g, int i, int j, int tx, int ty, int tz,
    double dr[3]) {
    if (g->pbc) {
        const double df0 = g->frac[3 * j + 0] - g->frac[3 * i + 0] + (double)tx;
        const double df1 = g->frac[3 * j + 1] - g->frac[3 * i + 1] + (double)ty;
        const double df2 = g->frac[3 * j + 2] - g->frac[3 * i + 2] + (double)tz;
        dr[0] = df0 * g->cell[0] + df1 * g->cell[3] + df2 * g->cell[6];
        dr[1] = df0 * g->cell[1] + df1 * g->cell[4] + df2 * g->cell[7];
        dr[2] = df0 * g->cell[2] + df1 * g->cell[5] + df2 * g->cell[8];
    } else {
        dr[0] = g->xyz[3 * j + 0] - g->xyz[3 * i + 0];
        dr[1] = g->xyz[3 * j + 1] - g->xyz[3 * i + 1];
        dr[2] = g->xyz[3 * j + 2] - g->xyz[3 * i + 2];
    }
}

static void mlip_atom_accum_a(const gdft_mlip_cfg *c, const mlip_grid *g, const int *species, int i,
    double *a_buf, double *g_rad) {
    const int n_rad = c->n_rad;
    const int l_max = c->l_max;
    const int n_ylm = mlip_n_ylm(l_max);
    const int stride_s = n_rad * n_ylm;
    const double rc2 = c->r_cut * c->r_cut;
    const double inv_rc = 1.0 / c->r_cut;
    double ylm[16];

    memset(a_buf, 0, (size_t)c->n_species * (size_t)stride_s * sizeof(double));
    const int cxi = g->cx[i], cyi = g->cy[i], czi = g->cz[i];

    for (int dx = -g->span[0]; dx <= g->span[0]; dx++) {
        const int tx = g->pbc ? mlip_floor_div(cxi + dx, g->ncell[0]) : 0;
        const int wx = g->pbc ? mlip_wrap_mod(cxi + dx, g->ncell[0]) : (cxi + dx);
        for (int dy = -g->span[1]; dy <= g->span[1]; dy++) {
            const int ty = g->pbc ? mlip_floor_div(cyi + dy, g->ncell[1]) : 0;
            const int wy = g->pbc ? mlip_wrap_mod(cyi + dy, g->ncell[1]) : (cyi + dy);
            for (int dz = -g->span[2]; dz <= g->span[2]; dz++) {
                const int tz = g->pbc ? mlip_floor_div(czi + dz, g->ncell[2]) : 0;
                const int wz = g->pbc ? mlip_wrap_mod(czi + dz, g->ncell[2]) : (czi + dz);
                const int h = mlip_hash3(wx, wy, wz, g->hash_mask);
                for (int j = g->head[h]; j >= 0; j = g->next[j]) {
                    if (g->cx[j] != wx || g->cy[j] != wy || g->cz[j] != wz)
                        continue;
                    if (j == i && tx == 0 && ty == 0 && tz == 0)
                        continue;
                    double dr[3];
                    mlip_nbr_disp(g, i, j, tx, ty, tz, dr);
                    const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                    if (!(r2 > 0.0) || r2 >= rc2)
                        continue;
                    const double r = sqrt(r2);
                    const double inv_r = 1.0 / r;
                    mlip_radial_eval(r, inv_rc, n_rad, g_rad, NULL);
                    mlip_ylm_eval(dr[0] * inv_r, dr[1] * inv_r, dr[2] * inv_r, l_max, ylm);
                    double *a_s = a_buf + (size_t)species[j] * (size_t)stride_s;
                    for (int n = 0; n < n_rad; n++) {
                        const double gn = g_rad[n];
                        double *row = a_s + (size_t)n * (size_t)n_ylm;
                        for (int q = 0; q < n_ylm; q++)
                            row[q] += gn * ylm[q];
                    }
                }
            }
        }
    }
}

static void mlip_atom_build_b(const gdft_mlip_cfg *c, const double *a_buf, double *b_out) {
    const int n_sp = c->n_species;
    const int n_rad = c->n_rad;
    const int l_max = c->l_max;
    const int n_ylm = mlip_n_ylm(l_max);
    const int stride_s = n_rad * n_ylm;

    int idx = 0;
    b_out[idx++] = 1.0;
    for (int s = 0; s < n_sp; s++) {
        const double *a_s = a_buf + (size_t)s * (size_t)stride_s;
        for (int n = 0; n < n_rad; n++)
            b_out[idx++] = a_s[(size_t)n * (size_t)n_ylm];
    }
    for (int s1 = 0; s1 < n_sp; s1++) {
        const double *a1 = a_buf + (size_t)s1 * (size_t)stride_s;
        for (int s2 = s1; s2 < n_sp; s2++) {
            const double *a2 = a_buf + (size_t)s2 * (size_t)stride_s;
            for (int n = 0; n < n_rad; n++) {
                const double *r1 = a1 + (size_t)n * (size_t)n_ylm;
                const double *r2 = a2 + (size_t)n * (size_t)n_ylm;
                for (int l = 0; l <= l_max; l++) {
                    const int m0 = l * l;
                    const int nm = 2 * l + 1;
                    double acc = 0.0;
                    for (int m = 0; m < nm; m++)
                        acc += r1[m0 + m] * r2[m0 + m];
                    b_out[idx++] = acc;
                }
            }
        }
    }
}

static void mlip_atom_build_abar(const gdft_mlip_cfg *c, const double *a_buf, const double *w_sp,
    double *abar) {
    const int n_sp = c->n_species;
    const int n_rad = c->n_rad;
    const int l_max = c->l_max;
    const int n_ylm = mlip_n_ylm(l_max);
    const int stride_s = n_rad * n_ylm;
    const int off2 = 1;
    const int off3 = 1 + n_sp * n_rad;

    memset(abar, 0, (size_t)n_sp * (size_t)stride_s * sizeof(double));
    for (int s1 = 0; s1 < n_sp; s1++) {
        double *ab1 = abar + (size_t)s1 * (size_t)stride_s;
        for (int n = 0; n < n_rad; n++)
            ab1[(size_t)n * (size_t)n_ylm] = w_sp[off2 + s1 * n_rad + n];
        for (int s2 = 0; s2 < n_sp; s2++) {
            const double mult = (s1 == s2) ? 2.0 : 1.0;
            const int pidx = mlip_pair_idx(s1, s2, n_sp);
            const double *a2 = a_buf + (size_t)s2 * (size_t)stride_s;
            const double *wp = w_sp + off3 + pidx * n_rad * (l_max + 1);
            for (int n = 0; n < n_rad; n++) {
                double *ab_row = ab1 + (size_t)n * (size_t)n_ylm;
                const double *a2_row = a2 + (size_t)n * (size_t)n_ylm;
                for (int l = 0; l <= l_max; l++) {
                    const double wl = mult * wp[n * (l_max + 1) + l];
                    const int m0 = l * l;
                    const int nm = 2 * l + 1;
                    for (int m = 0; m < nm; m++)
                        ab_row[m0 + m] += wl * a2_row[m0 + m];
                }
            }
        }
    }
}

static void mlip_atom_force_pass(const gdft_mlip_cfg *c, const mlip_grid *g, const int *species,
    int i, const double *abar, double *g_rad, double *dg_rad, double *f_loc, double vir_loc[9]) {
    const int n_rad = c->n_rad;
    const int l_max = c->l_max;
    const int n_ylm = mlip_n_ylm(l_max);
    const int stride_s = n_rad * n_ylm;
    const double rc2 = c->r_cut * c->r_cut;
    const double inv_rc = 1.0 / c->r_cut;
    double ylm[16], gx[16], gy[16], gz[16];
    const int cxi = g->cx[i], cyi = g->cy[i], czi = g->cz[i];

    for (int dx = -g->span[0]; dx <= g->span[0]; dx++) {
        const int tx = g->pbc ? mlip_floor_div(cxi + dx, g->ncell[0]) : 0;
        const int wx = g->pbc ? mlip_wrap_mod(cxi + dx, g->ncell[0]) : (cxi + dx);
        for (int dy = -g->span[1]; dy <= g->span[1]; dy++) {
            const int ty = g->pbc ? mlip_floor_div(cyi + dy, g->ncell[1]) : 0;
            const int wy = g->pbc ? mlip_wrap_mod(cyi + dy, g->ncell[1]) : (cyi + dy);
            for (int dz = -g->span[2]; dz <= g->span[2]; dz++) {
                const int tz = g->pbc ? mlip_floor_div(czi + dz, g->ncell[2]) : 0;
                const int wz = g->pbc ? mlip_wrap_mod(czi + dz, g->ncell[2]) : (czi + dz);
                const int h = mlip_hash3(wx, wy, wz, g->hash_mask);
                for (int j = g->head[h]; j >= 0; j = g->next[j]) {
                    if (g->cx[j] != wx || g->cy[j] != wy || g->cz[j] != wz)
                        continue;
                    if (j == i && tx == 0 && ty == 0 && tz == 0)
                        continue;
                    double dr[3];
                    mlip_nbr_disp(g, i, j, tx, ty, tz, dr);
                    const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                    if (!(r2 > 0.0) || r2 >= rc2)
                        continue;
                    const double r = sqrt(r2);
                    const double inv_r = 1.0 / r;
                    const double ux = dr[0] * inv_r, uy = dr[1] * inv_r, uz = dr[2] * inv_r;
                    mlip_radial_eval(r, inv_rc, n_rad, g_rad, dg_rad);
                    mlip_ylm_grad(ux, uy, uz, inv_r, l_max, ylm, gx, gy, gz);
                    const double *ab_s = abar + (size_t)species[j] * (size_t)stride_s;
                    double fx = 0.0, fy = 0.0, fz = 0.0;
                    for (int n = 0; n < n_rad; n++) {
                        const double gn = g_rad[n], dgn = dg_rad[n];
                        const double *row = ab_s + (size_t)n * (size_t)n_ylm;
                        double s_rad = 0.0, s_gx = 0.0, s_gy = 0.0, s_gz = 0.0;
                        for (int q = 0; q < n_ylm; q++) {
                            const double ab = row[q];
                            s_rad += ab * ylm[q];
                            s_gx += ab * gx[q];
                            s_gy += ab * gy[q];
                            s_gz += ab * gz[q];
                        }
                        fx += dgn * ux * s_rad + gn * s_gx;
                        fy += dgn * uy * s_rad + gn * s_gy;
                        fz += dgn * uz * s_rad + gn * s_gz;
                    }
                    if (f_loc) {
                        f_loc[3 * i + 0] += fx;
                        f_loc[3 * i + 1] += fy;
                        f_loc[3 * i + 2] += fz;
                        f_loc[3 * j + 0] -= fx;
                        f_loc[3 * j + 1] -= fy;
                        f_loc[3 * j + 2] -= fz;
                    }
                    if (vir_loc) {
                        vir_loc[0] += fx * dr[0];
                        vir_loc[1] += fx * dr[1];
                        vir_loc[2] += fx * dr[2];
                        vir_loc[3] += fy * dr[0];
                        vir_loc[4] += fy * dr[1];
                        vir_loc[5] += fy * dr[2];
                        vir_loc[6] += fz * dr[0];
                        vir_loc[7] += fz * dr[1];
                        vir_loc[8] += fz * dr[2];
                    }
                }
            }
        }
    }
}

static void mlip_atom_dphi_pass(const gdft_mlip_cfg *c, const mlip_grid *g, const int *species,
    int i, const double *a_buf, double *g_rad, double *dg_rad, double *phi_f) {
    const int n_sp = c->n_species;
    const int n_rad = c->n_rad;
    const int l_max = c->l_max;
    const int n_ylm = mlip_n_ylm(l_max);
    const int stride_s = n_rad * n_ylm;
    const int d_sp = mlip_dim_sp(c);
    const int d_tot = n_sp * d_sp;
    const int off_sp = species[i] * d_sp;
    const int off2 = off_sp + 1;
    const int off3 = off_sp + 1 + n_sp * n_rad;
    const double rc2 = c->r_cut * c->r_cut;
    const double inv_rc = 1.0 / c->r_cut;
    double ylm[16], gx[16], gy[16], gz[16];
    const int cxi = g->cx[i], cyi = g->cy[i], czi = g->cz[i];

    for (int dx = -g->span[0]; dx <= g->span[0]; dx++) {
        const int tx = g->pbc ? mlip_floor_div(cxi + dx, g->ncell[0]) : 0;
        const int wx = g->pbc ? mlip_wrap_mod(cxi + dx, g->ncell[0]) : (cxi + dx);
        for (int dy = -g->span[1]; dy <= g->span[1]; dy++) {
            const int ty = g->pbc ? mlip_floor_div(cyi + dy, g->ncell[1]) : 0;
            const int wy = g->pbc ? mlip_wrap_mod(cyi + dy, g->ncell[1]) : (cyi + dy);
            for (int dz = -g->span[2]; dz <= g->span[2]; dz++) {
                const int tz = g->pbc ? mlip_floor_div(czi + dz, g->ncell[2]) : 0;
                const int wz = g->pbc ? mlip_wrap_mod(czi + dz, g->ncell[2]) : (czi + dz);
                const int h = mlip_hash3(wx, wy, wz, g->hash_mask);
                for (int j = g->head[h]; j >= 0; j = g->next[j]) {
                    if (g->cx[j] != wx || g->cy[j] != wy || g->cz[j] != wz)
                        continue;
                    if (j == i && tx == 0 && ty == 0 && tz == 0)
                        continue;
                    double dr[3];
                    mlip_nbr_disp(g, i, j, tx, ty, tz, dr);
                    const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                    if (!(r2 > 0.0) || r2 >= rc2)
                        continue;
                    const double r = sqrt(r2);
                    const double inv_r = 1.0 / r;
                    const double ux = dr[0] * inv_r, uy = dr[1] * inv_r, uz = dr[2] * inv_r;
                    const int sj = species[j];
                    mlip_radial_eval(r, inv_rc, n_rad, g_rad, dg_rad);
                    mlip_ylm_grad(ux, uy, uz, inv_r, l_max, ylm, gx, gy, gz);

                    double *ri0 = phi_f + (size_t)(3 * i + 0) * (size_t)d_tot;
                    double *ri1 = phi_f + (size_t)(3 * i + 1) * (size_t)d_tot;
                    double *ri2 = phi_f + (size_t)(3 * i + 2) * (size_t)d_tot;
                    double *rj0 = phi_f + (size_t)(3 * j + 0) * (size_t)d_tot;
                    double *rj1 = phi_f + (size_t)(3 * j + 1) * (size_t)d_tot;
                    double *rj2 = phi_f + (size_t)(3 * j + 2) * (size_t)d_tot;

                    for (int n = 0; n < n_rad; n++) {
                        const int col2 = off2 + sj * n_rad + n;
                        const double fx = dg_rad[n] * ux;
                        const double fy = dg_rad[n] * uy;
                        const double fz = dg_rad[n] * uz;
                        ri0[col2] += fx;
                        ri1[col2] += fy;
                        ri2[col2] += fz;
                        rj0[col2] -= fx;
                        rj1[col2] -= fy;
                        rj2[col2] -= fz;
                    }
                    for (int s2 = 0; s2 < n_sp; s2++) {
                        const double mult = (sj == s2) ? 2.0 : 1.0;
                        const int pidx = mlip_pair_idx(sj, s2, n_sp);
                        const double *a2 = a_buf + (size_t)s2 * (size_t)stride_s;
                        const int base3 = off3 + pidx * n_rad * (l_max + 1);
                        for (int n = 0; n < n_rad; n++) {
                            const double gn = g_rad[n], dgn = dg_rad[n];
                            const double *a2_row = a2 + (size_t)n * (size_t)n_ylm;
                            for (int l = 0; l <= l_max; l++) {
                                const int m0 = l * l;
                                const int nm = 2 * l + 1;
                                double sr = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                                for (int m = 0; m < nm; m++) {
                                    const double av = a2_row[m0 + m];
                                    sr += av * ylm[m0 + m];
                                    sx += av * gx[m0 + m];
                                    sy += av * gy[m0 + m];
                                    sz += av * gz[m0 + m];
                                }
                                const double fx = mult * (dgn * ux * sr + gn * sx);
                                const double fy = mult * (dgn * uy * sr + gn * sy);
                                const double fz = mult * (dgn * uz * sr + gn * sz);
                                const int col3 = base3 + n * (l_max + 1) + l;
                                ri0[col3] += fx;
                                ri1[col3] += fy;
                                ri2[col3] += fz;
                                rj0[col3] -= fx;
                                rj1[col3] -= fy;
                                rj2[col3] -= fz;
                            }
                        }
                    }
                }
            }
        }
    }
}

int gdft_mlip_desc(const gdft_mlip_cfg *cfg, int natm, const int *species, const double *xyz,
    const double *cell, double *desc_atom, double *phi_e, double *phi_f) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("natm", natm);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c))
        return GDFT_ERR_PARAM;
    const int vrc = mlip_validate_atoms(&c, natm, species, xyz);
    if (vrc != GDFT_OK)
        return vrc;

    const int d_sp = mlip_dim_sp(&c);
    const int d_tot = c.n_species * d_sp;
    const int n_ylm = mlip_n_ylm(c.l_max);
    const size_t a_len = (size_t)c.n_species * (size_t)c.n_rad * (size_t)n_ylm;

    if (phi_e)
        memset(phi_e, 0, (size_t)d_tot * sizeof(double));
    if (phi_f)
        memset(phi_f, 0, (size_t)3 * (size_t)natm * (size_t)d_tot * sizeof(double));

    const gdft_mark mark = gdft_arena_mark();
    mlip_grid g;
    const int grc = mlip_grid_build(&g, natm, xyz, cell, c.r_cut);
    if (grc != GDFT_OK) {
        gdft_arena_free(mark);
        return grc;
    }

    double *a_buf = gdft_take(a_len * sizeof(double));
    double *b_buf = gdft_take((size_t)d_sp * sizeof(double));
    double *g_rad = gdft_take((size_t)c.n_rad * sizeof(double));
    double *dg_rad = gdft_take((size_t)c.n_rad * sizeof(double));

    for (int i = 0; i < natm; i++) {
        mlip_atom_accum_a(&c, &g, species, i, a_buf, g_rad);
        mlip_atom_build_b(&c, a_buf, b_buf);
        if (desc_atom)
            memcpy(desc_atom + (size_t)i * (size_t)d_sp, b_buf, (size_t)d_sp * sizeof(double));
        if (phi_e) {
            double *pe = phi_e + (size_t)species[i] * (size_t)d_sp;
            for (int k = 0; k < d_sp; k++)
                pe[k] += b_buf[k];
        }
        if (phi_f)
            mlip_atom_dphi_pass(&c, &g, species, i, a_buf, g_rad, dg_rad, phi_f);
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_mlip_eval(const gdft_mlip_cfg *cfg, int natm, const int *species, const double *xyz,
    const double *cell, const double *weights, double *energy_out, double *forces_out,
    double *stress_out) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("natm", natm);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || !weights)
        return GDFT_ERR_PARAM;
    const int vrc = mlip_validate_atoms(&c, natm, species, xyz);
    if (vrc != GDFT_OK)
        return vrc;

    const int d_sp = mlip_dim_sp(&c);
    const int n_ylm = mlip_n_ylm(c.l_max);
    const size_t a_len = (size_t)c.n_species * (size_t)c.n_rad * (size_t)n_ylm;

    if (forces_out)
        memset(forces_out, 0, (size_t)3 * (size_t)natm * sizeof(double));
    if (stress_out)
        memset(stress_out, 0, 9 * sizeof(double));

    const gdft_mark mark = gdft_arena_mark();
    mlip_grid g;
    const int grc = mlip_grid_build(&g, natm, xyz, cell, c.r_cut);
    if (grc != GDFT_OK) {
        gdft_arena_free(mark);
        return grc;
    }

    double e_tot = 0.0;
    double vir_tot[9] = { 0.0 };
    const int need_deriv = (forces_out != NULL || stress_out != NULL);

#ifdef _OPENMP
    const int nth = c.nthreads > 0 ? c.nthreads : omp_get_max_threads();
#pragma omp parallel num_threads(nth) reduction(+ : e_tot)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *a_buf = gdft_take(a_len * sizeof(double));
        double *abar = need_deriv ? gdft_take(a_len * sizeof(double)) : NULL;
        double *b_buf = gdft_take((size_t)d_sp * sizeof(double));
        double *g_rad = gdft_take((size_t)c.n_rad * sizeof(double));
        double *dg_rad = need_deriv ? gdft_take((size_t)c.n_rad * sizeof(double)) : NULL;
        double *f_loc = forces_out ? gdft_take_zeros((size_t)3 * (size_t)natm * sizeof(double)) : NULL;
        double vir_loc[9] = { 0.0 };

#pragma omp for schedule(static)
        for (int i = 0; i < natm; i++) {
            mlip_atom_accum_a(&c, &g, species, i, a_buf, g_rad);
            const double *w_sp = weights + (size_t)species[i] * (size_t)d_sp;
            if (energy_out) {
                mlip_atom_build_b(&c, a_buf, b_buf);
                e_tot += mlip_dot(d_sp, w_sp, b_buf);
            }
            if (need_deriv) {
                mlip_atom_build_abar(&c, a_buf, w_sp, abar);
                mlip_atom_force_pass(&c, &g, species, i, abar, g_rad, dg_rad, f_loc,
                    stress_out ? vir_loc : NULL);
            }
        }

        if (f_loc || stress_out) {
#pragma omp critical(gdft_mlip_eval_red)
            {
                if (f_loc) {
                    for (int k = 0; k < 3 * natm; k++)
                        forces_out[k] += f_loc[k];
                }
                if (stress_out) {
                    for (int k = 0; k < 9; k++)
                        vir_tot[k] += vir_loc[k];
                }
            }
        }
        gdft_arena_free(tmark);
    }
#else
    double *a_buf = gdft_take(a_len * sizeof(double));
    double *abar = need_deriv ? gdft_take(a_len * sizeof(double)) : NULL;
    double *b_buf = gdft_take((size_t)d_sp * sizeof(double));
    double *g_rad = gdft_take((size_t)c.n_rad * sizeof(double));
    double *dg_rad = need_deriv ? gdft_take((size_t)c.n_rad * sizeof(double)) : NULL;
    for (int i = 0; i < natm; i++) {
        mlip_atom_accum_a(&c, &g, species, i, a_buf, g_rad);
        const double *w_sp = weights + (size_t)species[i] * (size_t)d_sp;
        if (energy_out) {
            mlip_atom_build_b(&c, a_buf, b_buf);
            e_tot += mlip_dot(d_sp, w_sp, b_buf);
        }
        if (need_deriv) {
            mlip_atom_build_abar(&c, a_buf, w_sp, abar);
            mlip_atom_force_pass(&c, &g, species, i, abar, g_rad, dg_rad, forces_out,
                stress_out ? vir_tot : NULL);
        }
    }
#endif

    if (energy_out)
        *energy_out = e_tot;
    if (stress_out) {
        const double inv_v = g.pbc ? (1.0 / g.vol) : 1.0;
        for (int k = 0; k < 9; k++)
            stress_out[k] = vir_tot[k] * inv_v;
    }
    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_mlip_bayes_init(const gdft_mlip_cfg *cfg, double *weights, double *cov) {
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || !weights || !cov)
        return GDFT_ERR_PARAM;
    const int d = c.n_species * mlip_dim_sp(&c);
    memset(weights, 0, (size_t)d * sizeof(double));
    memset(cov, 0, (size_t)d * (size_t)d * sizeof(double));
    const double inv_alpha = 1.0 / c.prior_alpha;
    for (int i = 0; i < d; i++)
        cov[(size_t)i * (size_t)d + (size_t)i] = inv_alpha;
    return GDFT_OK;
}

static void mlip_sm_rank1(const gdft_blas *blas, int d, const double *phi, double target,
    double prec, double *w, double *cov, double *v) {
    if (!(prec > 0.0))
        return;
    if (blas && blas->dgemm) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, d, 1, d, 1.0, cov, d, phi, 1, 0.0, v, 1);
    } else {
        for (int i = 0; i < d; i++)
            v[i] = mlip_dot(d, cov + (size_t)i * (size_t)d, phi);
    }
    const double phi_v = mlip_dot(d, phi, v);
    const double denom = (1.0 / prec) + phi_v;
    if (!(denom > 0.0) || !isfinite(denom))
        return;
    const double inv_denom = 1.0 / denom;
    const double resid = target - mlip_dot(d, phi, w);
    mlip_axpy(d, resid * inv_denom, v, w);
    for (int i = 0; i < d; i++) {
        const double scale = -v[i] * inv_denom;
        mlip_axpy(d, scale, v, cov + (size_t)i * (size_t)d);
    }
}

int gdft_mlip_bayes_update(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int n_obs,
    const double *phi_rows, const double *targets, const double *precisions, double *weights,
    double *cov) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("n_obs", n_obs);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || n_obs < 0 || !weights || !cov)
        return GDFT_ERR_PARAM;
    if (n_obs == 0)
        return GDFT_OK;
    if (!phi_rows || !targets)
        return GDFT_ERR_PARAM;

    const int d = c.n_species * mlip_dim_sp(&c);
    const gdft_mark mark = gdft_arena_mark();
    double *v = gdft_take((size_t)d * sizeof(double));

    for (int r = 0; r < n_obs; r++) {
        const double prec = precisions ? precisions[r] : c.noise_beta;
        if (prec < 0.0 || !isfinite(prec) || !isfinite(targets[r])) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        mlip_sm_rank1(blas, d, phi_rows + (size_t)r * (size_t)d, targets[r], prec, weights, cov, v);
    }

    for (int i = 0; i < d; i++) {
        for (int j = i + 1; j < d; j++) {
            const double avg = 0.5 * (cov[(size_t)i * (size_t)d + (size_t)j]
                                      + cov[(size_t)j * (size_t)d + (size_t)i]);
            cov[(size_t)i * (size_t)d + (size_t)j] = avg;
            cov[(size_t)j * (size_t)d + (size_t)i] = avg;
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_mlip_bayes_frame(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int natm,
    const int *species, const double *xyz, const double *cell, double energy,
    const double *forces, double *weights, double *cov) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("natm", natm);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || !weights || !cov || !isfinite(energy))
        return GDFT_ERR_PARAM;
    const int d = c.n_species * mlip_dim_sp(&c);
    const int use_f = (forces != NULL && c.force_weight > 0.0);

    const gdft_mark mark = gdft_arena_mark();
    double *phi_e = gdft_take((size_t)d * sizeof(double));
    double *phi_f = use_f ? gdft_take((size_t)3 * (size_t)natm * (size_t)d * sizeof(double)) : NULL;

    int rc = gdft_mlip_desc(&c, natm, species, xyz, cell, NULL, phi_e, phi_f);
    if (rc == GDFT_OK)
        rc = gdft_mlip_bayes_update(blas, &c, 1, phi_e, &energy, NULL, weights, cov);
    if (rc == GDFT_OK && use_f) {
        const int nf = 3 * natm;
        double *prec_f = gdft_take((size_t)nf * sizeof(double));
        const double pf = c.noise_beta * c.force_weight;
        for (int k = 0; k < nf; k++)
            prec_f[k] = pf;
        rc = gdft_mlip_bayes_update(blas, &c, nf, phi_f, forces, prec_f, weights, cov);
    }

    gdft_arena_free(mark);
    return rc;
}

static int mlip_chol_portable(int n, double *a) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = a[(size_t)i * (size_t)n + (size_t)j];
            for (int k = 0; k < j; k++)
                sum -= a[(size_t)i * (size_t)n + (size_t)k]
                       * a[(size_t)j * (size_t)n + (size_t)k];
            if (i == j) {
                if (!(sum > 0.0) || !isfinite(sum))
                    return GDFT_ERR_RUNTIME;
                a[(size_t)i * (size_t)n + (size_t)i] = sqrt(sum);
            } else {
                a[(size_t)i * (size_t)n + (size_t)j] = sum / a[(size_t)j * (size_t)n + (size_t)j];
            }
        }
        for (int j = i + 1; j < n; j++)
            a[(size_t)i * (size_t)n + (size_t)j] = 0.0;
    }
    return GDFT_OK;
}

static void mlip_chol_solve_vec(int n, const double *l, const double *rhs, double *x) {
    for (int i = 0; i < n; i++) {
        double sum = rhs[i];
        const double *row = l + (size_t)i * (size_t)n;
        for (int k = 0; k < i; k++)
            sum -= row[k] * x[k];
        x[i] = sum / row[i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double sum = x[i];
        for (int k = i + 1; k < n; k++)
            sum -= l[(size_t)k * (size_t)n + (size_t)i] * x[k];
        x[i] = sum / l[(size_t)i * (size_t)n + (size_t)i];
    }
}

int gdft_mlip_bayes_solve(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int n_obs,
    const double *phi_rows, const double *targets, const double *precisions, double *weights,
    double *cov) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("n_obs", n_obs);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || n_obs < 0 || !weights || !cov)
        return GDFT_ERR_PARAM;
    if (n_obs == 0)
        return gdft_mlip_bayes_init(&c, weights, cov);
    if (!phi_rows || !targets)
        return GDFT_ERR_PARAM;

    const int d = c.n_species * mlip_dim_sp(&c);
    const gdft_mark mark = gdft_arena_mark();
    double *a_mat = gdft_take_zeros((size_t)d * (size_t)d * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)d * sizeof(double));

    for (int i = 0; i < d; i++)
        a_mat[(size_t)i * (size_t)d + (size_t)i] = c.prior_alpha + c.diag_jitter;

    for (int r = 0; r < n_obs; r++) {
        const double prec = precisions ? precisions[r] : c.noise_beta;
        if (prec < 0.0 || !isfinite(prec) || !isfinite(targets[r])) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        const double *phi = phi_rows + (size_t)r * (size_t)d;
        mlip_axpy(d, prec * targets[r], phi, rhs);
        for (int i = 0; i < d; i++)
            mlip_axpy(d, prec * phi[i], phi, a_mat + (size_t)i * (size_t)d);
    }

    int rc = GDFT_OK;
    if (blas && blas->dpotrf && blas->dtrtri && blas->dgemm) {
        if (gdft_chol(blas, (int64_t)d, a_mat) != 0)
            rc = GDFT_ERR_RUNTIME;
        if (rc == GDFT_OK) {
            mlip_chol_solve_vec(d, a_mat, rhs, weights);
            if (gdft_inv_lower(blas, (int64_t)d, a_mat) != 0)
                rc = GDFT_ERR_RUNTIME;
            else
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, d, d, d, 1.0, a_mat, d, a_mat, d, 0.0, cov,
                    d);
        }
    } else {
        rc = mlip_chol_portable(d, a_mat);
        if (rc == GDFT_OK) {
            mlip_chol_solve_vec(d, a_mat, rhs, weights);
            double *e_col = gdft_take_zeros((size_t)d * sizeof(double));
            double *x_col = gdft_take((size_t)d * sizeof(double));
            for (int j = 0; j < d; j++) {
                e_col[j] = 1.0;
                mlip_chol_solve_vec(d, a_mat, e_col, x_col);
                e_col[j] = 0.0;
                for (int i = 0; i < d; i++)
                    cov[(size_t)i * (size_t)d + (size_t)j] = x_col[i];
            }
        }
    }

    gdft_arena_free(mark);
    return rc;
}

int gdft_mlip_bayes_unc(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int natm,
    const int *species, const double *xyz, const double *cell, const double *cov,
    double *energy_var_out, double *force_unc_out) {
    GDFT_SPAN_FN("mlip");
    GDFT_SPAN_N("natm", natm);
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || !cov)
        return GDFT_ERR_PARAM;
    const int d = c.n_species * mlip_dim_sp(&c);
    const gdft_mark mark = gdft_arena_mark();
    double *phi_e = energy_var_out ? gdft_take((size_t)d * sizeof(double)) : NULL;
    double *phi_f = force_unc_out ? gdft_take((size_t)3 * (size_t)natm * (size_t)d * sizeof(double)) : NULL;

    const int rc = gdft_mlip_desc(&c, natm, species, xyz, cell, NULL, phi_e, phi_f);
    if (rc != GDFT_OK) {
        gdft_arena_free(mark);
        return rc;
    }

    if (energy_var_out) {
        double *v = gdft_take((size_t)d * sizeof(double));
        if (blas && blas->dgemm)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, d, 1, d, 1.0, cov, d, phi_e, 1, 0.0, v, 1);
        else
            for (int i = 0; i < d; i++)
                v[i] = mlip_dot(d, cov + (size_t)i * (size_t)d, phi_e);
        double var_e = mlip_dot(d, phi_e, v);
        if (var_e < 0.0)
            var_e = 0.0;
        *energy_var_out = var_e;
    }

    if (force_unc_out) {
        const int nf = 3 * natm;
        double *u = gdft_take((size_t)nf * (size_t)d * sizeof(double));
        if (blas && blas->dgemm) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, d, d, 1.0, phi_f, d, cov, d, 0.0, u, d);
        } else {
            for (int r = 0; r < nf; r++) {
                const double *pr = phi_f + (size_t)r * (size_t)d;
                double *ur = u + (size_t)r * (size_t)d;
                for (int k = 0; k < d; k++)
                    ur[k] = mlip_dot(d, pr, cov + (size_t)k * (size_t)d);
            }
        }
        for (int i = 0; i < natm; i++) {
            double var_f = 0.0;
            for (int a = 0; a < 3; a++) {
                const size_t row = (size_t)(3 * i + a) * (size_t)d;
                const double vc = mlip_dot(d, phi_f + row, u + row);
                if (vc > 0.0)
                    var_f += vc;
            }
            force_unc_out[i] = sqrt(var_f);
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static double mlip_rng_norm(uint64_t *rng) {
    double u[2];
    for (int i = 0; i < 2; i++) {
        *rng = (*rng * 6364136223846793005ULL + 1442695040888963407ULL);
        u[i] = ((double)(*rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    return sqrt(-2.0 * log(u[0])) * cos(2.0 * _MLIP_PI * u[1]);
}

int gdft_mlip_md_step(const gdft_mlip_cfg *cfg, int natm, const double *masses_au,
    const double *forces, int stage, double *xyz, double *vel, uint64_t *rng_state,
    double *ekin_out) {
    const gdft_mlip_cfg c = mlip_resolve_cfg(cfg);
    if (!mlip_valid_cfg(&c) || natm < 1 || !masses_au || !forces || !xyz || !vel)
        return GDFT_ERR_PARAM;
    if (stage != 0 && stage != 1)
        return GDFT_ERR_PARAM;
    for (int i = 0; i < natm; i++) {
        if (!(masses_au[i] > 0.0) || !isfinite(masses_au[i]))
            return GDFT_ERR_PARAM;
    }

    const double dt = c.dt_au;
    const double half_dt = 0.5 * dt;

    if (stage == 0) {
        for (int i = 0; i < natm; i++) {
            const double inv_m = 1.0 / masses_au[i];
            for (int a = 0; a < 3; a++)
                vel[3 * i + a] += half_dt * forces[3 * i + a] * inv_m;
        }
        if (c.friction_au > 0.0) {
            uint64_t local_rng = rng_state ? *rng_state : (c.rng_seed ? c.rng_seed : 1ULL);
            const double c1 = exp(-c.friction_au * dt);
            const double c2 = sqrt(1.0 - c1 * c1);
            const double kt = _MLIP_KB_HA * c.temp_k;
            for (int i = 0; i < natm; i++) {
                const double sig = c2 * sqrt(kt / masses_au[i]);
                for (int a = 0; a < 3; a++) {
                    xyz[3 * i + a] += half_dt * vel[3 * i + a];
                    vel[3 * i + a] = c1 * vel[3 * i + a] + sig * mlip_rng_norm(&local_rng);
                    xyz[3 * i + a] += half_dt * vel[3 * i + a];
                }
            }
            if (rng_state)
                *rng_state = local_rng;
        } else {
            for (int i = 0; i < 3 * natm; i++)
                xyz[i] += dt * vel[i];
        }
    } else {
        double ekin = 0.0;
        for (int i = 0; i < natm; i++) {
            const double m = masses_au[i];
            const double inv_m = 1.0 / m;
            double v2 = 0.0;
            for (int a = 0; a < 3; a++) {
                vel[3 * i + a] += half_dt * forces[3 * i + a] * inv_m;
                v2 += vel[3 * i + a] * vel[3 * i + a];
            }
            ekin += 0.5 * m * v2;
        }
        if (ekin_out)
            *ekin_out = ekin;
    }
    return GDFT_OK;
}
