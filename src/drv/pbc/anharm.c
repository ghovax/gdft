/* Native C11 float64 sparse O(N) anharmonic phonons, SSCHA, and Wannier EPW / Migdal-Eliashberg. */
#include "gdft/gdft_anharm.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_common.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define GDFT_ANHARM_PI 3.14159265358979323846264338327950288
#define GDFT_ANHARM_TWO_PI 6.28318530717958647692528676655900577
#define GDFT_ANHARM_INV_SQRT2PI 0.39894228040143267793994605993438187
#define GDFT_ANHARM_AU_KELVIN (GDFT_HARTREE_J / GDFT_BOLTZMANN_JK)


void gdft_anharm_cfg_init(gdft_anharm_cfg *cfg) {
    if (!cfg)
        return;
    cfg->temp_k = GDFT_ANHARM_TEMP_K;
    cfg->smear = GDFT_ANHARM_SMEAR;
    cfg->smear_kind = GDFT_ANHARM_SMEAR_GAUSS;
    cfg->sscha_samples = GDFT_ANHARM_SSCHA_SAMPLES;
    cfg->sscha_max_iter = GDFT_ANHARM_SSCHA_MAX_ITER;
    cfg->sscha_tol = GDFT_ANHARM_SSCHA_TOL;
    cfg->sscha_step = GDFT_ANHARM_SSCHA_STEP;
    cfg->mu_star = GDFT_ANHARM_MU_STAR;
    cfg->n_matsubara = GDFT_ANHARM_N_MATSUBARA;
    cfg->me_tol = GDFT_ANHARM_ME_TOL;
    cfg->me_max_iter = GDFT_ANHARM_ME_MAX_ITER;
    cfg->me_mix = GDFT_ANHARM_ME_MIX;
    cfg->freq_cut = GDFT_ANHARM_FREQ_CUT;
    cfg->asr_tol = GDFT_ANHARM_ASR_TOL;
    cfg->asr_max_iter = GDFT_ANHARM_ASR_MAX_ITER;
    cfg->seed = GDFT_ANHARM_SEED;
    cfg->nthreads = 1;
    cfg->exp_clamp = GDFT_ANHARM_EXP_CLAMP;
    cfg->delta_init = GDFT_ANHARM_DELTA_INIT;
    cfg->taylor_cut = GDFT_ANHARM_TAYLOR_CUT;
    cfg->deg_cut = GDFT_ANHARM_DEG_CUT;
    cfg->diag_floor = GDFT_ANHARM_DIAG_FLOOR;
}

static gdft_anharm_cfg anharm_resolve_cfg(const gdft_anharm_cfg *cfg) {
    gdft_anharm_cfg c;
    if (cfg)
        c = *cfg;
    else
        gdft_anharm_cfg_init(&c);
    return c;
}

static int anharm_valid_cfg(const gdft_anharm_cfg *c) {
    if (c->temp_k < 0.0 || !isfinite(c->temp_k))
        return 0;
    if (!(c->smear > 0.0) || !isfinite(c->smear))
        return 0;
    if (c->smear_kind != GDFT_ANHARM_SMEAR_LORENTZ && c->smear_kind != GDFT_ANHARM_SMEAR_GAUSS)
        return 0;
    if (c->sscha_samples < 2 || c->sscha_max_iter <= 0)
        return 0;
    if (!(c->sscha_tol > 0.0) || !isfinite(c->sscha_tol))
        return 0;
    if (!(c->sscha_step > 0.0) || c->sscha_step > 2.0 || !isfinite(c->sscha_step))
        return 0;
    if (c->mu_star < 0.0 || !isfinite(c->mu_star))
        return 0;
    if (c->n_matsubara <= 0 || c->me_max_iter <= 0)
        return 0;
    if (!(c->me_tol > 0.0) || !isfinite(c->me_tol))
        return 0;
    if (!(c->me_mix > 0.0) || c->me_mix > 1.0 || !isfinite(c->me_mix))
        return 0;
    if (c->freq_cut < 0.0 || !isfinite(c->freq_cut))
        return 0;
    if (!(c->asr_tol > 0.0) || !isfinite(c->asr_tol) || c->asr_max_iter <= 0)
        return 0;
    if (!(c->exp_clamp > 0.0) || !isfinite(c->exp_clamp))
        return 0;
    if (!(c->delta_init > 0.0) || !isfinite(c->delta_init))
        return 0;
    if (!(c->taylor_cut > 0.0) || !isfinite(c->taylor_cut))
        return 0;
    if (!(c->deg_cut > 0.0) || !isfinite(c->deg_cut))
        return 0;
    if (!(c->diag_floor > 0.0) || !isfinite(c->diag_floor))
        return 0;
    return 1;
}

static double anharm_smear_val(double x, double sigma, int kind, double exp_clamp) {
    if (kind == GDFT_ANHARM_SMEAR_LORENTZ)
        return (sigma / GDFT_ANHARM_PI) / (x * x + sigma * sigma);
    const double u = x / sigma;
    if (u * u > 2.0 * exp_clamp)
        return 0.0;
    return (GDFT_ANHARM_INV_SQRT2PI / sigma) * exp(-0.5 * u * u);
}

static double anharm_bose(double omega, double kbt, double exp_clamp) {
    if (kbt <= 0.0 || omega <= 0.0)
        return 0.0;
    const double x = omega / kbt;
    if (x > exp_clamp)
        return 0.0;
    return 1.0 / expm1(x);
}

static double anharm_heat_cap(double omega, double kbt, double exp_clamp, double taylor_cut) {
    if (kbt <= 0.0 || omega <= 0.0)
        return 0.0;
    const double x = omega / kbt;
    if (x > exp_clamp)
        return 0.0;
    if (x < taylor_cut) {
        const double x2 = x * x;
        return 1.0 - x2 / 12.0 + x2 * x2 / 240.0;
    }
    const double hx = 0.5 * x;
    const double r = hx / sinh(hx);
    return r * r;
}

static size_t anharm_next_pow2(size_t v) {
    size_t p = 1;
    while (p < v)
        p <<= 1;
    return p;
}

static uint64_t anharm_hash2(int32_t a, int32_t b) {
    uint64_t h = ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}

static uint64_t anharm_hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = anharm_hash2(a, b) ^ ((uint64_t)(uint32_t)c * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

typedef struct {
    int64_t n_grp;
    int64_t *elem_gid;
    double *inv_cnt;
} fc3_pair_map;

static fc3_pair_map fc3_build_pair_map(int64_t nnz, const int32_t *ka, const int32_t *kb) {
    fc3_pair_map m;
    m.elem_gid = gdft_take((size_t)nnz * sizeof(int64_t));
    int64_t *counts = gdft_take_zeros((size_t)nnz * sizeof(int64_t));

    const gdft_mark tmp = gdft_arena_mark();
    const size_t cap = anharm_next_pow2((size_t)(nnz * 2 + 8));
    const size_t mask = cap - 1;
    int32_t *slot_a = gdft_take(cap * sizeof(int32_t));
    int32_t *slot_b = gdft_take(cap * sizeof(int32_t));
    int64_t *slot_cnt = gdft_take_zeros(cap * sizeof(int64_t));
    int64_t *slot_gid = gdft_take(cap * sizeof(int64_t));
    int64_t n_grp = 0;

    for (int64_t e = 0; e < nnz; e++) {
        size_t pos = (size_t)anharm_hash2(ka[e], kb[e]) & mask;
        while (slot_cnt[pos] > 0 && (slot_a[pos] != ka[e] || slot_b[pos] != kb[e]))
            pos = (pos + 1) & mask;
        if (slot_cnt[pos] == 0) {
            slot_a[pos] = ka[e];
            slot_b[pos] = kb[e];
            slot_gid[pos] = n_grp++;
        }
        slot_cnt[pos]++;
        const int64_t g = slot_gid[pos];
        m.elem_gid[e] = g;
        counts[g]++;
    }
    gdft_arena_free(tmp);

    m.n_grp = n_grp;
    m.inv_cnt = gdft_take((size_t)n_grp * sizeof(double));
    for (int64_t g = 0; g < n_grp; g++)
        m.inv_cnt[g] = 1.0 / (double)counts[g];
    return m;
}

static double fc3_apply_pair(int64_t nnz, const fc3_pair_map *m, double *sums, double *val) {
    memset(sums, 0, (size_t)m->n_grp * 27 * sizeof(double));
    for (int64_t e = 0; e < nnz; e++) {
        double *sg = sums + m->elem_gid[e] * 27;
        const double *ve = val + e * 27;
        for (int c = 0; c < 27; c++)
            sg[c] += ve[c];
    }

    double max_before = 0.0;
    for (int64_t g = 0; g < m->n_grp; g++) {
        const double inv = m->inv_cnt[g];
        double *sg = sums + g * 27;
        for (int c = 0; c < 27; c++) {
            const double a = fabs(sg[c]);
            if (a > max_before)
                max_before = a;
            sg[c] *= inv;
        }
    }

    for (int64_t e = 0; e < nnz; e++) {
        const double *sg = sums + m->elem_gid[e] * 27;
        double *ve = val + e * 27;
        for (int c = 0; c < 27; c++)
            ve[c] -= sg[c];
    }
    return max_before;
}

static double fc3_pair_res(int64_t nnz, const fc3_pair_map *m, double *sums, const double *val) {
    memset(sums, 0, (size_t)m->n_grp * 27 * sizeof(double));
    for (int64_t e = 0; e < nnz; e++) {
        double *sg = sums + m->elem_gid[e] * 27;
        const double *ve = val + e * 27;
        for (int c = 0; c < 27; c++)
            sg[c] += ve[c];
    }
    double max_res = 0.0;
    for (int64_t i = 0; i < m->n_grp * 27; i++) {
        const double a = fabs(sums[i]);
        if (a > max_res)
            max_res = a;
    }
    return max_res;
}

int gdft_anharm_fc3_asr(int64_t nnz, const int32_t *idx_i, const int32_t *idx_j,
    const int32_t *idx_k, const double *val_in, int sym, const gdft_anharm_cfg *cfg,
    double *val_out, double *max_res) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("nnz", nnz);
    if (!idx_i || !idx_j || !idx_k || !val_in || !val_out)
        return GDFT_ERR_NULL;
    if (nnz <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    if (val_out != val_in)
        memcpy(val_out, val_in, (size_t)nnz * 27 * sizeof(double));

    const gdft_mark mark = gdft_arena_mark();
    double res = 0.0;
    if (!sym) {
        const fc3_pair_map m_ij = fc3_build_pair_map(nnz, idx_i, idx_j);
        double *sums = gdft_take((size_t)m_ij.n_grp * 27 * sizeof(double));
        (void)fc3_apply_pair(nnz, &m_ij, sums, val_out);
        res = fc3_pair_res(nnz, &m_ij, sums, val_out);
    } else {
        const fc3_pair_map m_ij = fc3_build_pair_map(nnz, idx_i, idx_j);
        const fc3_pair_map m_ik = fc3_build_pair_map(nnz, idx_i, idx_k);
        const fc3_pair_map m_jk = fc3_build_pair_map(nnz, idx_j, idx_k);
        int64_t max_grp = m_ij.n_grp > m_ik.n_grp ? m_ij.n_grp : m_ik.n_grp;
        if (m_jk.n_grp > max_grp)
            max_grp = m_jk.n_grp;
        double *sums = gdft_take((size_t)max_grp * 27 * sizeof(double));

        int converged = 0;
        for (int it = 0; it < c.asr_max_iter; it++) {
            const double b1 = fc3_apply_pair(nnz, &m_ij, sums, val_out);
            const double b2 = fc3_apply_pair(nnz, &m_ik, sums, val_out);
            const double b3 = fc3_apply_pair(nnz, &m_jk, sums, val_out);
            double bmax = b1 > b2 ? b1 : b2;
            if (b3 > bmax)
                bmax = b3;
            if (bmax <= c.asr_tol) {
                const double r1 = fc3_pair_res(nnz, &m_ij, sums, val_out);
                const double r2 = fc3_pair_res(nnz, &m_ik, sums, val_out);
                const double r3 = fc3_pair_res(nnz, &m_jk, sums, val_out);
                res = r1 > r2 ? r1 : r2;
                if (r3 > res)
                    res = r3;
                if (res <= c.asr_tol) {
                    converged = 1;
                    break;
                }
            }
        }
        if (!converged) {
            const double r1 = fc3_pair_res(nnz, &m_ij, sums, val_out);
            const double r2 = fc3_pair_res(nnz, &m_ik, sums, val_out);
            const double r3 = fc3_pair_res(nnz, &m_jk, sums, val_out);
            res = r1 > r2 ? r1 : r2;
            if (r3 > res)
                res = r3;
        }
    }
    gdft_arena_free(mark);
    if (max_res)
        *max_res = res;
    return GDFT_OK;
}

int gdft_anharm_fc4_asr(int64_t nnz, const int32_t *idx_i, const int32_t *idx_j,
    const int32_t *idx_k, const int32_t *idx_l, const double *val_in,
    const gdft_anharm_cfg *cfg, double *val_out, double *max_res) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("nnz", nnz);
    if (!idx_i || !idx_j || !idx_k || !idx_l || !val_in || !val_out)
        return GDFT_ERR_NULL;
    if (nnz <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    if (val_out != val_in)
        memcpy(val_out, val_in, (size_t)nnz * 81 * sizeof(double));

    const gdft_mark mark = gdft_arena_mark();
    const size_t cap = anharm_next_pow2((size_t)(nnz * 2 + 8));
    const size_t mask = cap - 1;
    int32_t *sa = gdft_take(cap * sizeof(int32_t));
    int32_t *sb = gdft_take(cap * sizeof(int32_t));
    int32_t *sc = gdft_take(cap * sizeof(int32_t));
    int64_t *scnt = gdft_take_zeros(cap * sizeof(int64_t));
    int64_t *sgid = gdft_take(cap * sizeof(int64_t));
    int64_t *egid = gdft_take((size_t)nnz * sizeof(int64_t));
    int64_t n_grp = 0;

    for (int64_t e = 0; e < nnz; e++) {
        size_t pos = (size_t)anharm_hash3(idx_i[e], idx_j[e], idx_k[e]) & mask;
        while (scnt[pos] > 0 && (sa[pos] != idx_i[e] || sb[pos] != idx_j[e] || sc[pos] != idx_k[e]))
            pos = (pos + 1) & mask;
        if (scnt[pos] == 0) {
            sa[pos] = idx_i[e];
            sb[pos] = idx_j[e];
            sc[pos] = idx_k[e];
            sgid[pos] = n_grp++;
        }
        scnt[pos]++;
        egid[e] = sgid[pos];
    }

    double *sums = gdft_take_zeros((size_t)n_grp * 81 * sizeof(double));
    int64_t *counts = gdft_take_zeros((size_t)n_grp * sizeof(int64_t));
    for (int64_t e = 0; e < nnz; e++) {
        const int64_t g = egid[e];
        counts[g]++;
        double *sg = sums + g * 81;
        const double *ve = val_out + e * 81;
        for (int comp = 0; comp < 81; comp++)
            sg[comp] += ve[comp];
    }
    for (int64_t g = 0; g < n_grp; g++) {
        const double inv = 1.0 / (double)counts[g];
        double *sg = sums + g * 81;
        for (int comp = 0; comp < 81; comp++)
            sg[comp] *= inv;
    }
    for (int64_t e = 0; e < nnz; e++) {
        const double *sg = sums + egid[e] * 81;
        double *ve = val_out + e * 81;
        for (int comp = 0; comp < 81; comp++)
            ve[comp] -= sg[comp];
    }
    memset(sums, 0, (size_t)n_grp * 81 * sizeof(double));
    for (int64_t e = 0; e < nnz; e++) {
        double *sg = sums + egid[e] * 81;
        const double *ve = val_out + e * 81;
        for (int comp = 0; comp < 81; comp++)
            sg[comp] += ve[comp];
    }
    double res = 0.0;
    for (int64_t i = 0; i < n_grp * 81; i++) {
        const double a = fabs(sums[i]);
        if (a > res)
            res = a;
    }
    if (max_res)
        *max_res = res;
    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_anharm_gruneisen(int n_atom, const double *masses, int64_t nnz, const int32_t *idx_i,
    const int32_t *idx_j, const double *r_j, const double *r_k, const double *fc3, int n_q,
    const double *qpts, const double *omega, const double *evec, const gdft_anharm_cfg *cfg,
    double *gamma) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_q", n_q);
    if (!masses || !idx_i || !idx_j || !r_j || !r_k || !fc3 || !qpts || !omega || !evec || !gamma)
        return GDFT_ERR_NULL;
    if (n_atom <= 0 || nnz <= 0 || n_q <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    double *inv_sqrt_m = gdft_take((size_t)n_atom * sizeof(double));
    for (int a = 0; a < n_atom; a++) {
        if (!(masses[a] > 0.0) || !isfinite(masses[a])) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        inv_sqrt_m[a] = 1.0 / sqrt(masses[a]);
    }
    for (int64_t e = 0; e < nnz; e++) {
        if (idx_i[e] < 0 || idx_i[e] >= n_atom || idx_j[e] < 0 || idx_j[e] >= n_atom) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
    }

    const int n_mode = 3 * n_atom;
    const int nthr = c.nthreads > 0 ? c.nthreads : 1;
#ifndef _OPENMP
    (void)nthr;
#endif

#pragma omp parallel for schedule(static) num_threads(nthr)
    for (int iq = 0; iq < n_q; iq++) {
        const double qx = qpts[iq * 3 + 0];
        const double qy = qpts[iq * 3 + 1];
        const double qz = qpts[iq * 3 + 2];
        const double *om_q = omega + (size_t)iq * (size_t)n_mode;
        const double *ev_q = evec + (size_t)iq * (size_t)n_mode * (size_t)n_mode * 2;
        double *gam_q = gamma + (size_t)iq * (size_t)n_mode;

        for (int nu = 0; nu < n_mode; nu++) {
            const double w = om_q[nu];
            if (w <= c.freq_cut) {
                gam_q[nu] = 0.0;
                continue;
            }
            const double *ev_nu = ev_q + (size_t)nu * (size_t)n_mode * 2;
            double acc = 0.0;
            for (int64_t e = 0; e < nnz; e++) {
                const int ai = idx_i[e];
                const int aj = idx_j[e];
                const double mfac = inv_sqrt_m[ai] * inv_sqrt_m[aj];
                const double phase = qx * r_j[e * 3 + 0] + qy * r_j[e * 3 + 1] + qz * r_j[e * 3 + 2];
                const double cp = cos(phase);
                const double sp = sin(phase);
                const double rkx = r_k[e * 3 + 0];
                const double rky = r_k[e * 3 + 1];
                const double rkz = r_k[e * 3 + 2];
                const double *phi = fc3 + e * 27;

                double t_re = 0.0;
                double t_im = 0.0;
                for (int a = 0; a < 3; a++) {
                    const double eia_re = ev_nu[(ai * 3 + a) * 2 + 0];
                    const double eia_im = ev_nu[(ai * 3 + a) * 2 + 1];
                    for (int b = 0; b < 3; b++) {
                        const double ejb_re = ev_nu[(aj * 3 + b) * 2 + 0];
                        const double ejb_im = ev_nu[(aj * 3 + b) * 2 + 1];
                        const double p_re = eia_re * ejb_re + eia_im * ejb_im;
                        const double p_im = eia_re * ejb_im - eia_im * ejb_re;
                        const double f_r = phi[a * 9 + b * 3 + 0] * rkx
                            + phi[a * 9 + b * 3 + 1] * rky + phi[a * 9 + b * 3 + 2] * rkz;
                        t_re += p_re * f_r;
                        t_im += p_im * f_r;
                    }
                }
                acc += mfac * (t_re * cp - t_im * sp);
            }
            gam_q[nu] = -acc / (6.0 * w * w);
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static double anharm_fc3_elem_sq(int64_t nnz, const int32_t *idx_i, const int32_t *idx_j,
    const int32_t *idx_k, const double *r_j, const double *r_k, const double *fc3,
    const double *inv_sqrt_m, const double *q1, const double *q2, const double *ev0,
    const double *ev1, int conj1, const double *ev2) {
    const double sgn1 = conj1 ? -1.0 : 1.0;
    double sum_re = 0.0;
    double sum_im = 0.0;
    for (int64_t e = 0; e < nnz; e++) {
        const int ai = idx_i[e];
        const int aj = idx_j[e];
        const int ak = idx_k[e];
        const double mfac = inv_sqrt_m[ai] * inv_sqrt_m[aj] * inv_sqrt_m[ak];
        const double ph = q1[0] * r_j[e * 3 + 0] + q1[1] * r_j[e * 3 + 1] + q1[2] * r_j[e * 3 + 2]
            + q2[0] * r_k[e * 3 + 0] + q2[1] * r_k[e * 3 + 1] + q2[2] * r_k[e * 3 + 2];
        const double cp = cos(ph);
        const double sp = sin(ph);
        const double *phi = fc3 + e * 27;

        double t_re = 0.0;
        double t_im = 0.0;
        for (int a = 0; a < 3; a++) {
            const double e0_re = ev0[(ai * 3 + a) * 2 + 0];
            const double e0_im = -ev0[(ai * 3 + a) * 2 + 1];
            for (int b = 0; b < 3; b++) {
                const double e1_re = ev1[(aj * 3 + b) * 2 + 0];
                const double e1_im = sgn1 * ev1[(aj * 3 + b) * 2 + 1];
                const double p01_re = e0_re * e1_re - e0_im * e1_im;
                const double p01_im = e0_re * e1_im + e0_im * e1_re;
                double c_re = 0.0;
                double c_im = 0.0;
                for (int g = 0; g < 3; g++) {
                    const double f = phi[a * 9 + b * 3 + g];
                    c_re += f * ev2[(ak * 3 + g) * 2 + 0];
                    c_im += f * ev2[(ak * 3 + g) * 2 + 1];
                }
                t_re += p01_re * c_re - p01_im * c_im;
                t_im += p01_re * c_im + p01_im * c_re;
            }
        }
        sum_re += mfac * (t_re * cp - t_im * sp);
        sum_im += mfac * (t_re * sp + t_im * cp);
    }
    return sum_re * sum_re + sum_im * sum_im;
}

int gdft_anharm_linewidth(int n_atom, const double *masses, int64_t nnz, const int32_t *idx_i,
    const int32_t *idx_j, const int32_t *idx_k, const double *r_j, const double *r_k,
    const double *fc3, int n_q, const double *qpts, const int32_t *q_sub, const int32_t *q_add,
    const double *omega, const double *evec, const gdft_anharm_cfg *cfg, double *gamma_lw) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_q", n_q);
    if (!masses || !idx_i || !idx_j || !idx_k || !r_j || !r_k || !fc3 || !qpts || !q_sub || !q_add
        || !omega || !evec || !gamma_lw)
        return GDFT_ERR_NULL;
    if (n_atom <= 0 || nnz <= 0 || n_q <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    double *inv_sqrt_m = gdft_take((size_t)n_atom * sizeof(double));
    for (int a = 0; a < n_atom; a++) {
        if (!(masses[a] > 0.0) || !isfinite(masses[a])) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        inv_sqrt_m[a] = 1.0 / sqrt(masses[a]);
    }
    for (int64_t e = 0; e < nnz; e++) {
        if (idx_i[e] < 0 || idx_i[e] >= n_atom || idx_j[e] < 0 || idx_j[e] >= n_atom
            || idx_k[e] < 0 || idx_k[e] >= n_atom) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
    }
    for (int i = 0; i < n_q * n_q; i++) {
        if (q_sub[i] < 0 || q_sub[i] >= n_q || q_add[i] < 0 || q_add[i] >= n_q) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
    }

    const int n_mode = 3 * n_atom;
    const double kbt = c.temp_k / GDFT_ANHARM_AU_KELVIN;
    double *n_bose = gdft_take((size_t)n_q * (size_t)n_mode * sizeof(double));
    for (int i = 0; i < n_q * n_mode; i++)
        n_bose[i] = omega[i] > c.freq_cut ? anharm_bose(omega[i], kbt, c.exp_clamp) : 0.0;

    const double pref = GDFT_ANHARM_PI / (16.0 * (double)n_q);
    const size_t ev_stride = (size_t)n_mode * (size_t)n_mode * 2;
    const int nthr = c.nthreads > 0 ? c.nthreads : 1;
#ifndef _OPENMP
    (void)nthr;
#endif

#pragma omp parallel for schedule(static) num_threads(nthr)
    for (int iq = 0; iq < n_q; iq++) {
        for (int nu = 0; nu < n_mode; nu++) {
            const double w0 = omega[iq * n_mode + nu];
            if (w0 <= c.freq_cut) {
                gamma_lw[iq * n_mode + nu] = 0.0;
                continue;
            }
            const double *ev0 = evec + (size_t)iq * ev_stride + (size_t)nu * (size_t)n_mode * 2;
            double acc = 0.0;
            for (int iq1 = 0; iq1 < n_q; iq1++) {
                const int iq_dec = q_sub[iq * n_q + iq1];
                const int iq_coa = q_add[iq * n_q + iq1];
                const double *q1 = qpts + (size_t)iq1 * 3;
                const double neg_q1[3] = { -q1[0], -q1[1], -q1[2] };
                const double *q_dec = qpts + (size_t)iq_dec * 3;
                const double *q_coa = qpts + (size_t)iq_coa * 3;
                for (int n1 = 0; n1 < n_mode; n1++) {
                    const double w1 = omega[iq1 * n_mode + n1];
                    if (w1 <= c.freq_cut)
                        continue;
                    const double b1 = n_bose[iq1 * n_mode + n1];
                    const double *ev1 = evec + (size_t)iq1 * ev_stride + (size_t)n1 * (size_t)n_mode * 2;
                    for (int n2 = 0; n2 < n_mode; n2++) {
                        const double w2d = omega[iq_dec * n_mode + n2];
                        if (w2d > c.freq_cut) {
                            const double d_dec = anharm_smear_val(w0 - w1 - w2d, c.smear, c.smear_kind, c.exp_clamp);
                            if (d_dec > 0.0) {
                                const double b2 = n_bose[iq_dec * n_mode + n2];
                                const double *ev2 = evec + (size_t)iq_dec * ev_stride
                                    + (size_t)n2 * (size_t)n_mode * 2;
                                const double phi2 = anharm_fc3_elem_sq(nnz, idx_i, idx_j, idx_k,
                                    r_j, r_k, fc3, inv_sqrt_m, q1, q_dec, ev0, ev1, 0, ev2);
                                acc += (phi2 / (w0 * w1 * w2d)) * (b1 + b2 + 1.0) * d_dec;
                            }
                        }
                        const double w2c = omega[iq_coa * n_mode + n2];
                        if (w2c > c.freq_cut) {
                            const double dn = b1 - n_bose[iq_coa * n_mode + n2];
                            if (dn > 0.0) {
                                const double d_coa = anharm_smear_val(w0 + w1 - w2c, c.smear, c.smear_kind, c.exp_clamp);
                                if (d_coa > 0.0) {
                                    const double *ev2 = evec + (size_t)iq_coa * ev_stride
                                        + (size_t)n2 * (size_t)n_mode * 2;
                                    const double phi2 = anharm_fc3_elem_sq(nnz, idx_i, idx_j, idx_k,
                                        r_j, r_k, fc3, inv_sqrt_m, neg_q1, q_coa, ev0, ev1, 1, ev2);
                                    acc += (phi2 / (w0 * w1 * w2c)) * (2.0 * dn) * d_coa;
                                }
                            }
                        }
                    }
                }
            }
            gamma_lw[iq * n_mode + nu] = pref * acc;
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_anharm_kappa_rta(int n_q, int n_mode, double cell_vol, const double *omega,
    const double *vel, const double *gamma_lw, const gdft_anharm_cfg *cfg, double *kappa) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_q", n_q);
    if (!omega || !vel || !gamma_lw || !kappa)
        return GDFT_ERR_NULL;
    if (n_q <= 0 || n_mode <= 0 || !(cell_vol > 0.0) || !isfinite(cell_vol))
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    memset(kappa, 0, 9 * sizeof(double));
    const double kbt = c.temp_k / GDFT_ANHARM_AU_KELVIN;
    const double norm = 1.0 / ((double)n_q * cell_vol);
    const int total = n_q * n_mode;
    for (int idx = 0; idx < total; idx++) {
        const double w = omega[idx];
        const double g = gamma_lw[idx];
        if (w <= c.freq_cut || g <= 0.0)
            continue;
        const double cv = anharm_heat_cap(w, kbt, c.exp_clamp, c.taylor_cut);
        const double tau = 0.5 / g;
        const double wt = norm * cv * tau;
        const double vx = vel[idx * 3 + 0];
        const double vy = vel[idx * 3 + 1];
        const double vz = vel[idx * 3 + 2];
        kappa[0] += wt * vx * vx;
        kappa[1] += wt * vx * vy;
        kappa[2] += wt * vx * vz;
        kappa[4] += wt * vy * vy;
        kappa[5] += wt * vy * vz;
        kappa[8] += wt * vz * vz;
    }
    kappa[3] = kappa[1];
    kappa[6] = kappa[2];
    kappa[7] = kappa[5];
    return GDFT_OK;
}

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void xoshiro256ss_seed(uint64_t s[4], uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++)
        s[i] = splitmix64_next(&x);
}

static uint64_t xoshiro256ss_next(uint64_t s[4]) {
    const uint64_t r = s[1] * 5ULL;
    const uint64_t res = ((r << 7) | (r >> 57)) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return res;
}

static double xoshiro256ss_u01(uint64_t s[4]) {
    return ((double)(xoshiro256ss_next(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static void anharm_box_muller(uint64_t s[4], double *z0, double *z1) {
    const double u1 = xoshiro256ss_u01(s);
    const double u2 = xoshiro256ss_u01(s);
    const double rad = sqrt(-2.0 * log(u1));
    const double ang = GDFT_ANHARM_TWO_PI * u2;
    *z0 = rad * cos(ang);
    *z1 = rad * sin(ang);
}

static int sscha_diag_dyn(const gdft_blas *blas, int n_dof, const double *masses,
    const double *phi_aux, double *inv_sqrt_m, double *w2, double *evecs) {
    const gdft_mark mark = gdft_arena_mark();
    double *dyn = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));
    for (int i = 0; i < n_dof; i++) {
        if (!(masses[i] > 0.0) || !isfinite(masses[i])) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        inv_sqrt_m[i] = 1.0 / sqrt(masses[i]);
    }
    for (int i = 0; i < n_dof; i++) {
        for (int j = 0; j < n_dof; j++) {
            const double sym_phi = 0.5 * (phi_aux[i * n_dof + j] + phi_aux[j * n_dof + i]);
            dyn[i * n_dof + j] = sym_phi * inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }
    const int rc = gdft_eigh_cols(blas, (int64_t)n_dof, dyn, w2, evecs);
    gdft_arena_free(mark);
    return rc == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

int gdft_anharm_sscha_sample(const gdft_blas *blas, int n_dof, const double *masses,
    const double *centroid, const double *phi_aux, int n_samples, const gdft_anharm_cfg *cfg,
    double *omega_out, double *disp_out, double *pos_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_samples", n_samples);
    if (!masses || !centroid || !phi_aux || !omega_out || !disp_out)
        return GDFT_ERR_NULL;
    if (n_dof <= 0 || n_samples < 2)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    double *inv_sqrt_m = gdft_take((size_t)n_dof * sizeof(double));
    double *w2 = gdft_take((size_t)n_dof * sizeof(double));
    double *evecs = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));
    double *width = gdft_take((size_t)n_dof * sizeof(double));
    double *zvec = gdft_take((size_t)n_dof * sizeof(double));

    const int rc = sscha_diag_dyn(blas, n_dof, masses, phi_aux, inv_sqrt_m, w2, evecs);
    if (rc != GDFT_OK) {
        gdft_arena_free(mark);
        return rc;
    }

    const double kbt = c.temp_k / GDFT_ANHARM_AU_KELVIN;
    for (int mu = 0; mu < n_dof; mu++) {
        const double om = w2[mu] > 0.0 ? sqrt(w2[mu]) : 0.0;
        omega_out[mu] = om;
        if (om > c.freq_cut) {
            const double nb = anharm_bose(om, kbt, c.exp_clamp);
            width[mu] = sqrt((0.5 / om) * (1.0 + 2.0 * nb));
        } else {
            width[mu] = 0.0;
        }
    }

    double *cov_sqrt = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));
    for (int a = 0; a < n_dof; a++) {
        const double *ea = evecs + (size_t)a * (size_t)n_dof;
        for (int b = 0; b < n_dof; b++) {
            const double *eb = evecs + (size_t)b * (size_t)n_dof;
            double acc = 0.0;
            for (int mu = 0; mu < n_dof; mu++)
                acc += ea[mu] * width[mu] * eb[mu];
            cov_sqrt[a * n_dof + b] = acc * inv_sqrt_m[a];
        }
    }

    uint64_t rng[4];
    xoshiro256ss_seed(rng, c.seed);
    const int n_pairs = n_samples / 2;
    for (int p = 0; p < n_pairs; p++) {
        for (int b = 0; b < n_dof; b += 2) {
            double z0 = 0.0, z1 = 0.0;
            anharm_box_muller(rng, &z0, &z1);
            zvec[b] = z0;
            if (b + 1 < n_dof)
                zvec[b + 1] = z1;
        }
        double *u_pos = disp_out + (size_t)(2 * p) * (size_t)n_dof;
        double *u_neg = disp_out + (size_t)(2 * p + 1) * (size_t)n_dof;
        for (int a = 0; a < n_dof; a++) {
            double ua = 0.0;
            const double *crow = cov_sqrt + (size_t)a * (size_t)n_dof;
            for (int b = 0; b < n_dof; b++)
                ua += crow[b] * zvec[b];
            u_pos[a] = ua;
            u_neg[a] = -ua;
            if (pos_out) {
                pos_out[(size_t)(2 * p) * (size_t)n_dof + (size_t)a] = centroid[a] + ua;
                pos_out[(size_t)(2 * p + 1) * (size_t)n_dof + (size_t)a] = centroid[a] - ua;
            }
        }
    }
    if (n_samples & 1) {
        double *u_last = disp_out + (size_t)(n_samples - 1) * (size_t)n_dof;
        memset(u_last, 0, (size_t)n_dof * sizeof(double));
        if (pos_out) {
            memcpy(pos_out + (size_t)(n_samples - 1) * (size_t)n_dof, centroid,
                (size_t)n_dof * sizeof(double));
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static double sscha_lambda_elem(double om_a, double om_b, double a2_a, double a2_b, double kbt,
    double deg_cut, double exp_clamp) {
    const double dw2 = om_a * om_a - om_b * om_b;
    if (fabs(dw2) > deg_cut * (om_a * om_a + om_b * om_b))
        return -(a2_a - a2_b) / dw2;
    const double om = 0.5 * (om_a + om_b);
    const double nb = anharm_bose(om, kbt, exp_clamp);
    double val = (1.0 + 2.0 * nb) / (4.0 * om * om * om);
    if (kbt > 0.0)
        val += (nb * (nb + 1.0)) / (2.0 * kbt * om * om);
    return val;
}

int gdft_anharm_sscha_eval(const gdft_blas *blas, int n_dof, const double *masses,
    const double *phi_aux, int n_samples, const double *disp, const double *energies,
    const double *forces, const gdft_anharm_cfg *cfg, double *free_energy,
    double *grad_centroid, double *grad_phi, double *dphi_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_samples", n_samples);
    if (!masses || !phi_aux || !disp || !energies || !forces || !free_energy)
        return GDFT_ERR_NULL;
    if (n_dof <= 0 || n_samples <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    double *inv_sqrt_m = gdft_take((size_t)n_dof * sizeof(double));
    double *sqrt_m = gdft_take((size_t)n_dof * sizeof(double));
    double *w2 = gdft_take((size_t)n_dof * sizeof(double));
    double *omega = gdft_take((size_t)n_dof * sizeof(double));
    double *a2 = gdft_take((size_t)n_dof * sizeof(double));
    double *evecs = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));
    double *upsilon = gdft_take_zeros((size_t)n_dof * (size_t)n_dof * sizeof(double));

    const int rc = sscha_diag_dyn(blas, n_dof, masses, phi_aux, inv_sqrt_m, w2, evecs);
    if (rc != GDFT_OK) {
        gdft_arena_free(mark);
        return rc;
    }

    const double kbt = c.temp_k / GDFT_ANHARM_AU_KELVIN;
    double f_harm = 0.0;
    for (int i = 0; i < n_dof; i++)
        sqrt_m[i] = sqrt(masses[i]);
    for (int mu = 0; mu < n_dof; mu++) {
        const double om = w2[mu] > 0.0 ? sqrt(w2[mu]) : 0.0;
        omega[mu] = om;
        if (om > c.freq_cut) {
            const double nb = anharm_bose(om, kbt, c.exp_clamp);
            a2[mu] = (0.5 / om) * (1.0 + 2.0 * nb);
            f_harm += 0.5 * om;
            if (kbt > 0.0) {
                const double x = om / kbt;
                if (x < c.exp_clamp)
                    f_harm += kbt * log(-expm1(-x));
            }
        } else {
            a2[mu] = 0.0;
        }
    }

    for (int i = 0; i < n_dof; i++) {
        for (int j = 0; j < n_dof; j++) {
            double acc = 0.0;
            for (int mu = 0; mu < n_dof; mu++) {
                if (a2[mu] > 0.0)
                    acc += evecs[i * n_dof + mu] * evecs[j * n_dof + mu] / a2[mu];
            }
            upsilon[i * n_dof + j] = sqrt_m[i] * sqrt_m[j] * acc;
        }
    }

    double *dphi = gdft_take_zeros((size_t)n_dof * (size_t)n_dof * sizeof(double));
    double *g_cent = gdft_take_zeros((size_t)n_dof * sizeof(double));
    double *phi_u = gdft_take((size_t)n_dof * sizeof(double));
    double *ups_u = gdft_take((size_t)n_dof * sizeof(double));
    double *df = gdft_take((size_t)n_dof * sizeof(double));
    double dv_sum = 0.0;

    for (int s = 0; s < n_samples; s++) {
        const double *us = disp + (size_t)s * (size_t)n_dof;
        const double *fs = forces + (size_t)s * (size_t)n_dof;
        double v_aux = 0.0;
        for (int i = 0; i < n_dof; i++) {
            double pu = 0.0;
            double uu = 0.0;
            const double *prow = phi_aux + (size_t)i * (size_t)n_dof;
            const double *urow = upsilon + (size_t)i * (size_t)n_dof;
            for (int j = 0; j < n_dof; j++) {
                pu += prow[j] * us[j];
                uu += urow[j] * us[j];
            }
            phi_u[i] = pu;
            ups_u[i] = uu;
            df[i] = fs[i] + pu;
            v_aux += 0.5 * us[i] * pu;
            g_cent[i] -= fs[i];
        }
        dv_sum += energies[s] - v_aux;
        for (int i = 0; i < n_dof; i++) {
            for (int j = 0; j < n_dof; j++)
                dphi[i * n_dof + j] -= 0.5 * (ups_u[i] * df[j] + df[i] * ups_u[j]);
        }
    }

    const double inv_ns = 1.0 / (double)n_samples;
    *free_energy = f_harm + dv_sum * inv_ns;
    for (int i = 0; i < n_dof; i++)
        g_cent[i] *= inv_ns;
    for (int i = 0; i < n_dof * n_dof; i++)
        dphi[i] *= inv_ns;

    if (grad_centroid)
        memcpy(grad_centroid, g_cent, (size_t)n_dof * sizeof(double));
    if (dphi_out)
        memcpy(dphi_out, dphi, (size_t)n_dof * (size_t)n_dof * sizeof(double));

    if (grad_phi) {
        double *dp_mode = gdft_take_zeros((size_t)n_dof * (size_t)n_dof * sizeof(double));
        for (int mu = 0; mu < n_dof; mu++) {
            if (omega[mu] <= c.freq_cut)
                continue;
            for (int nu = 0; nu < n_dof; nu++) {
                if (omega[nu] <= c.freq_cut)
                    continue;
                double proj = 0.0;
                for (int i = 0; i < n_dof; i++) {
                    const double em = evecs[i * n_dof + mu] * inv_sqrt_m[i];
                    for (int j = 0; j < n_dof; j++)
                        proj += em * dphi[i * n_dof + j] * evecs[j * n_dof + nu] * inv_sqrt_m[j];
                }
                const double lam = sscha_lambda_elem(omega[mu], omega[nu], a2[mu], a2[nu], kbt,
                c.deg_cut, c.exp_clamp);
                dp_mode[mu * n_dof + nu] = -0.5 * lam * proj;
            }
        }
        for (int i = 0; i < n_dof; i++) {
            for (int j = 0; j < n_dof; j++) {
                double acc = 0.0;
                for (int mu = 0; mu < n_dof; mu++) {
                    const double em = evecs[i * n_dof + mu];
                    for (int nu = 0; nu < n_dof; nu++)
                        acc += em * dp_mode[mu * n_dof + nu] * evecs[j * n_dof + nu];
                }
                grad_phi[i * n_dof + j] = acc * inv_sqrt_m[i] * inv_sqrt_m[j];
            }
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_anharm_sscha_solve(const gdft_blas *blas, int n_dof, const double *masses,
    double *centroid_io, double *phi_io, int fix_centroid, gdft_anharm_force_fn force_fn,
    void *force_ctx, const gdft_anharm_cfg *cfg, double *omega_out, double *free_energy,
    int *iters_out, int *converged_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_dof", n_dof);
    if (!masses || !centroid_io || !phi_io || !force_fn || !omega_out || !free_energy)
        return GDFT_ERR_NULL;
    if (n_dof <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    const int ns = c.sscha_samples;
    double *disp = gdft_take((size_t)ns * (size_t)n_dof * sizeof(double));
    double *pos = gdft_take((size_t)ns * (size_t)n_dof * sizeof(double));
    double *energies = gdft_take((size_t)ns * sizeof(double));
    double *forces = gdft_take((size_t)ns * (size_t)n_dof * sizeof(double));
    double *g_cent = gdft_take((size_t)n_dof * sizeof(double));
    double *dphi = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));
    double *om_prev = gdft_take_zeros((size_t)n_dof * sizeof(double));
    double *inv_sqrt_m = gdft_take((size_t)n_dof * sizeof(double));
    double *w2 = gdft_take((size_t)n_dof * sizeof(double));
    double *evecs = gdft_take((size_t)n_dof * (size_t)n_dof * sizeof(double));

    int converged = 0;
    int iters = 0;
    double fe = 0.0;
    gdft_anharm_cfg step_cfg = c;

    for (int it = 0; it < c.sscha_max_iter; it++) {
        iters = it + 1;
        step_cfg.seed = c.seed;
        int rc = gdft_anharm_sscha_sample(blas, n_dof, masses, centroid_io, phi_io, ns, &step_cfg,
            omega_out, disp, pos);
        if (rc != GDFT_OK) {
            gdft_arena_free(mark);
            return rc;
        }
        for (int s = 0; s < ns; s++) {
            rc = force_fn(n_dof, pos + (size_t)s * (size_t)n_dof, &energies[s],
                forces + (size_t)s * (size_t)n_dof, force_ctx);
            if (rc != GDFT_OK) {
                gdft_arena_free(mark);
                return rc;
            }
        }
        rc = gdft_anharm_sscha_eval(blas, n_dof, masses, phi_io, ns, disp, energies, forces,
            &step_cfg, &fe, g_cent, NULL, dphi);
        if (rc != GDFT_OK) {
            gdft_arena_free(mark);
            return rc;
        }

        double max_dphi = 0.0;
        for (int i = 0; i < n_dof * n_dof; i++) {
            const double a = fabs(dphi[i]);
            if (a > max_dphi)
                max_dphi = a;
        }
        double max_gc = 0.0;
        if (!fix_centroid) {
            for (int i = 0; i < n_dof; i++) {
                const double a = fabs(g_cent[i]);
                if (a > max_gc)
                    max_gc = a;
            }
        }
        double max_dom = 0.0;
        if (it > 0) {
            for (int i = 0; i < n_dof; i++) {
                const double a = fabs(omega_out[i] - om_prev[i]);
                if (a > max_dom)
                    max_dom = a;
            }
            if (max_dom <= c.sscha_tol && max_gc <= c.sscha_tol) {
                converged = 1;
                break;
            }
        } else if (max_dphi <= c.sscha_tol && max_gc <= c.sscha_tol) {
            converged = 1;
            break;
        }
        memcpy(om_prev, omega_out, (size_t)n_dof * sizeof(double));

        for (int i = 0; i < n_dof * n_dof; i++)
            phi_io[i] += c.sscha_step * dphi[i];
        if (!fix_centroid) {
            for (int i = 0; i < n_dof; i++) {
                const double denom = phi_io[i * n_dof + i] > c.diag_floor ? phi_io[i * n_dof + i] : 1.0;
                centroid_io[i] -= c.sscha_step * g_cent[i] / denom;
            }
        }

        rc = sscha_diag_dyn(blas, n_dof, masses, phi_io, inv_sqrt_m, w2, evecs);
        if (rc != GDFT_OK) {
            gdft_arena_free(mark);
            return rc;
        }
        const double min_w2 = c.freq_cut * c.freq_cut * 4.0;
        int clamped = 0;
        for (int mu = 0; mu < n_dof; mu++) {
            if (w2[mu] < min_w2) {
                w2[mu] = min_w2;
                clamped = 1;
            }
            omega_out[mu] = sqrt(w2[mu]);
        }
        if (clamped) {
            for (int i = 0; i < n_dof; i++) {
                const double si = sqrt(masses[i]);
                for (int j = 0; j < n_dof; j++) {
                    const double sj = sqrt(masses[j]);
                    double acc = 0.0;
                    for (int mu = 0; mu < n_dof; mu++)
                        acc += evecs[i * n_dof + mu] * w2[mu] * evecs[j * n_dof + mu];
                    phi_io[i * n_dof + j] = si * sj * acc;
                }
            }
        }
    }

    *free_energy = fe;
    if (iters_out)
        *iters_out = iters;
    if (converged_out)
        *converged_out = converged;
    gdft_arena_free(mark);
    return GDFT_OK;
}

static void epw_rotate_kq(int n_w, int n_p, const double *gw, const double *uk, const double *ukq,
    const double *uq, double *tmp1, double *tmp2, double *out) {
    const size_t nwp = (size_t)n_w * (size_t)n_w * (size_t)n_p * 2;
    if (!uk && !ukq && !uq) {
        memcpy(out, gw, nwp * sizeof(double));
        return;
    }

    const double *src = gw;
    if (uk) {
        memset(tmp1, 0, nwp * sizeof(double));
        for (int m = 0; m < n_w; m++) {
            for (int n = 0; n < n_w; n++) {
                for (int p = 0; p < n_p; p++) {
                    double re = 0.0, im = 0.0;
                    for (int k = 0; k < n_w; k++) {
                        const size_t gi = ((size_t)(m * n_w + k) * (size_t)n_p + (size_t)p) * 2;
                        const size_t ui = (size_t)(k * n_w + n) * 2;
                        re += src[gi] * uk[ui] - src[gi + 1] * uk[ui + 1];
                        im += src[gi] * uk[ui + 1] + src[gi + 1] * uk[ui];
                    }
                    const size_t oi = ((size_t)(m * n_w + n) * (size_t)n_p + (size_t)p) * 2;
                    tmp1[oi] = re;
                    tmp1[oi + 1] = im;
                }
            }
        }
        src = tmp1;
    }

    if (ukq) {
        double *dst = uq ? tmp2 : out;
        memset(dst, 0, nwp * sizeof(double));
        for (int m = 0; m < n_w; m++) {
            for (int n = 0; n < n_w; n++) {
                for (int p = 0; p < n_p; p++) {
                    double re = 0.0, im = 0.0;
                    for (int k = 0; k < n_w; k++) {
                        const size_t ui = (size_t)(k * n_w + m) * 2;
                        const size_t gi = ((size_t)(k * n_w + n) * (size_t)n_p + (size_t)p) * 2;
                        const double u_re = ukq[ui];
                        const double u_im = -ukq[ui + 1];
                        re += u_re * src[gi] - u_im * src[gi + 1];
                        im += u_re * src[gi + 1] + u_im * src[gi];
                    }
                    const size_t oi = ((size_t)(m * n_w + n) * (size_t)n_p + (size_t)p) * 2;
                    dst[oi] = re;
                    dst[oi + 1] = im;
                }
            }
        }
        src = dst;
    }

    if (uq) {
        memset(out, 0, nwp * sizeof(double));
        for (int m = 0; m < n_w; m++) {
            for (int n = 0; n < n_w; n++) {
                for (int nu = 0; nu < n_p; nu++) {
                    double re = 0.0, im = 0.0;
                    for (int p = 0; p < n_p; p++) {
                        const size_t gi = ((size_t)(m * n_w + n) * (size_t)n_p + (size_t)p) * 2;
                        const size_t ui = (size_t)(p * n_p + nu) * 2;
                        re += src[gi] * uq[ui] - src[gi + 1] * uq[ui + 1];
                        im += src[gi] * uq[ui + 1] + src[gi + 1] * uq[ui];
                    }
                    const size_t oi = ((size_t)(m * n_w + n) * (size_t)n_p + (size_t)nu) * 2;
                    out[oi] = re;
                    out[oi + 1] = im;
                }
            }
        }
    } else if (src != out) {
        memcpy(out, src, nwp * sizeof(double));
    }
}

int gdft_anharm_epw_interp(int n_w, int n_p, int64_t nnz, const double *re_vec,
    const double *rp_vec, const int32_t *idx_m, const int32_t *idx_n, const int32_t *idx_p,
    const double *g_r, int n_kq, const double *kpts, const double *qpts, const double *u_k,
    const double *u_kq, const double *u_q, const gdft_anharm_cfg *cfg, double *g_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_kq", n_kq);
    if (!re_vec || !rp_vec || !idx_m || !idx_n || !idx_p || !g_r || !kpts || !qpts || !g_out)
        return GDFT_ERR_NULL;
    if (n_w <= 0 || n_p <= 0 || nnz <= 0 || n_kq <= 0)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    for (int64_t e = 0; e < nnz; e++) {
        if (idx_m[e] < 0 || idx_m[e] >= n_w || idx_n[e] < 0 || idx_n[e] >= n_w || idx_p[e] < 0
            || idx_p[e] >= n_p)
            return GDFT_ERR_PARAM;
    }

    const size_t block = (size_t)n_w * (size_t)n_w * (size_t)n_p * 2;
    const size_t u_w_stride = (size_t)n_w * (size_t)n_w * 2;
    const size_t u_p_stride = (size_t)n_p * (size_t)n_p * 2;
    const int nthr = c.nthreads > 0 ? c.nthreads : 1;
#ifndef _OPENMP
    (void)nthr;
#endif

#pragma omp parallel for schedule(static) num_threads(nthr)
    for (int ikq = 0; ikq < n_kq; ikq++) {
        const gdft_mark mark = gdft_arena_mark();
        double *gw = gdft_take_zeros(block * sizeof(double));
        double *tmp1 = gdft_take(block * sizeof(double));
        double *tmp2 = gdft_take(block * sizeof(double));
        const double kx = kpts[ikq * 3 + 0];
        const double ky = kpts[ikq * 3 + 1];
        const double kz = kpts[ikq * 3 + 2];
        const double qx = qpts[ikq * 3 + 0];
        const double qy = qpts[ikq * 3 + 1];
        const double qz = qpts[ikq * 3 + 2];

        for (int64_t e = 0; e < nnz; e++) {
            const double dot = kx * re_vec[e * 3 + 0] + ky * re_vec[e * 3 + 1]
                + kz * re_vec[e * 3 + 2] + qx * rp_vec[e * 3 + 0] + qy * rp_vec[e * 3 + 1]
                + qz * rp_vec[e * 3 + 2];
            const double ang = GDFT_ANHARM_TWO_PI * dot;
            const double cp = cos(ang);
            const double sp = sin(ang);
            const double gr = g_r[e * 2 + 0];
            const double gi = g_r[e * 2 + 1];
            const size_t oi = ((size_t)(idx_m[e] * n_w + idx_n[e]) * (size_t)n_p + (size_t)idx_p[e]) * 2;
            gw[oi] += gr * cp - gi * sp;
            gw[oi + 1] += gr * sp + gi * cp;
        }

        const double *uk_i = u_k ? u_k + (size_t)ikq * u_w_stride : NULL;
        const double *ukq_i = u_kq ? u_kq + (size_t)ikq * u_w_stride : NULL;
        const double *uq_i = u_q ? u_q + (size_t)ikq * u_p_stride : NULL;
        epw_rotate_kq(n_w, n_p, gw, uk_i, ukq_i, uq_i, tmp1, tmp2, g_out + (size_t)ikq * block);
        gdft_arena_free(mark);
    }
    return GDFT_OK;
}

int gdft_anharm_a2f(int n_kq, int n_b, int n_p, const double *weights, const double *eig_k,
    const double *eig_kq, const double *omega_q, const double *g_kq, double e_fermi,
    double dos_ef, double smear_el, int n_w, const double *w_grid, const gdft_anharm_cfg *cfg,
    double *a2f_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_kq", n_kq);
    if (!eig_k || !eig_kq || !omega_q || !g_kq || !w_grid || !a2f_out)
        return GDFT_ERR_NULL;
    if (n_kq <= 0 || n_b <= 0 || n_p <= 0 || n_w < 2 || !(dos_ef > 0.0) || !isfinite(dos_ef))
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const double sig_el = smear_el > 0.0 ? smear_el : c.smear;
    const double sig_ph = c.smear;
    const double inv_2dos = 0.5 / dos_ef;
    const double w_unif = 1.0 / (double)n_kq;
    memset(a2f_out, 0, (size_t)n_w * sizeof(double));

    const size_t g_stride = (size_t)n_b * (size_t)n_b * (size_t)n_p * 2;
    for (int ikq = 0; ikq < n_kq; ikq++) {
        const double wkq = weights ? weights[ikq] : w_unif;
        const double *ek = eig_k + (size_t)ikq * (size_t)n_b;
        const double *ekq = eig_kq + (size_t)ikq * (size_t)n_b;
        const double *omq = omega_q + (size_t)ikq * (size_t)n_p;
        const double *gkq = g_kq + (size_t)ikq * g_stride;

        for (int nu = 0; nu < n_p; nu++) {
            const double w_ph = omq[nu];
            if (w_ph <= c.freq_cut)
                continue;
            double weight_mode = 0.0;
            for (int n = 0; n < n_b; n++) {
                const double dk = anharm_smear_val(ek[n] - e_fermi, sig_el, c.smear_kind, c.exp_clamp);
                if (dk == 0.0)
                    continue;
                for (int m = 0; m < n_b; m++) {
                    const double dkq = anharm_smear_val(ekq[m] - e_fermi, sig_el, c.smear_kind, c.exp_clamp);
                    if (dkq == 0.0)
                        continue;
                    const size_t gi = ((size_t)(m * n_b + n) * (size_t)n_p + (size_t)nu) * 2;
                    const double g2 = gkq[gi] * gkq[gi] + gkq[gi + 1] * gkq[gi + 1];
                    weight_mode += g2 * dk * dkq;
                }
            }
            if (weight_mode <= 0.0)
                continue;
            const double scale = wkq * inv_2dos * weight_mode;
            for (int iw = 0; iw < n_w; iw++)
                a2f_out[iw] += scale * anharm_smear_val(w_grid[iw] - w_ph, sig_ph, c.smear_kind, c.exp_clamp);
        }
    }
    return GDFT_OK;
}

int gdft_anharm_tc_ad(int n_w, const double *w_grid, const double *a2f, const gdft_anharm_cfg *cfg,
    double *lambda_out, double *w_log_out, double *w_2_out, double *tc_mcm_k_out,
    double *tc_ad_k_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_w", n_w);
    if (!w_grid || !a2f || !lambda_out || !w_log_out || !tc_ad_k_out)
        return GDFT_ERR_NULL;
    if (n_w < 2)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    double lam = 0.0;
    double log_int = 0.0;
    double w2_int = 0.0;
    for (int i = 0; i < n_w - 1; i++) {
        const double w0 = w_grid[i];
        const double w1 = w_grid[i + 1];
        const double dw = w1 - w0;
        if (!(dw > 0.0))
            return GDFT_ERR_PARAM;
        const double f0 = (w0 > c.freq_cut && a2f[i] > 0.0) ? a2f[i] / w0 : 0.0;
        const double f1 = (w1 > c.freq_cut && a2f[i + 1] > 0.0) ? a2f[i + 1] / w1 : 0.0;
        lam += (f0 + f1) * dw;
        const double l0 = f0 > 0.0 ? f0 * log(w0) : 0.0;
        const double l1 = f1 > 0.0 ? f1 * log(w1) : 0.0;
        log_int += (l0 + l1) * dw;
        const double q0 = (w0 > c.freq_cut && a2f[i] > 0.0) ? a2f[i] * w0 : 0.0;
        const double q1 = (w1 > c.freq_cut && a2f[i + 1] > 0.0) ? a2f[i + 1] * w1 : 0.0;
        w2_int += (q0 + q1) * dw;
    }

    *lambda_out = lam;
    if (lam <= 0.0) {
        *w_log_out = 0.0;
        if (w_2_out)
            *w_2_out = 0.0;
        if (tc_mcm_k_out)
            *tc_mcm_k_out = 0.0;
        *tc_ad_k_out = 0.0;
        return GDFT_OK;
    }

    const double w_log = exp(log_int / lam);
    const double w_2 = sqrt(w2_int / lam);
    *w_log_out = w_log;
    if (w_2_out)
        *w_2_out = w_2;

    const double denom = lam - c.mu_star * (1.0 + 0.62 * lam);
    if (denom <= 0.0) {
        if (tc_mcm_k_out)
            *tc_mcm_k_out = 0.0;
        *tc_ad_k_out = 0.0;
        return GDFT_OK;
    }

    const double tc_mcm_au = (w_log / 1.20) * exp(-1.04 * (1.0 + lam) / denom);
    const double l1 = 2.46 * (1.0 + 3.8 * c.mu_star);
    const double l2 = 1.82 * (1.0 + 6.3 * c.mu_star) * (w_2 / w_log);
    const double f1 = cbrt(1.0 + pow(lam / l1, 1.5));
    const double f2 = 1.0 + ((w_2 / w_log - 1.0) * lam * lam) / (lam * lam + l2 * l2);
    if (tc_mcm_k_out)
        *tc_mcm_k_out = tc_mcm_au * GDFT_ANHARM_AU_KELVIN;
    *tc_ad_k_out = f1 * f2 * tc_mcm_au * GDFT_ANHARM_AU_KELVIN;
    return GDFT_OK;
}

int gdft_anharm_eliashberg(int n_w, const double *w_grid, const double *a2f, double delta_init,
    const gdft_anharm_cfg *cfg, double *omega_n_out, double *z_out, double *delta_out,
    int *iters_out, int *converged_out) {
    GDFT_SPAN_FN("anharm");
    GDFT_SPAN_N("n_w", n_w);
    if (!w_grid || !a2f || !z_out || !delta_out)
        return GDFT_ERR_NULL;
    if (n_w < 2)
        return GDFT_ERR_PARAM;
    const gdft_anharm_cfg c = anharm_resolve_cfg(cfg);
    if (!anharm_valid_cfg(&c) || !(c.temp_k > 0.0))
        return GDFT_ERR_PARAM;

    const int nm = c.n_matsubara;
    const double kbt = c.temp_k / GDFT_ANHARM_AU_KELVIN;
    const double pi_t = GDFT_ANHARM_PI * kbt;

    const gdft_mark mark = gdft_arena_mark();
    double *om_n = gdft_take((size_t)nm * sizeof(double));
    double *lam_b = gdft_take_zeros((size_t)(2 * nm) * sizeof(double));
    double *z_new = gdft_take((size_t)nm * sizeof(double));
    double *d_new = gdft_take((size_t)nm * sizeof(double));
    double *inv_sq = gdft_take((size_t)nm * sizeof(double));

    for (int n = 0; n < nm; n++) {
        om_n[n] = (double)(2 * n + 1) * pi_t;
        z_out[n] = 1.0;
        delta_out[n] = delta_init > 0.0 ? delta_init : c.delta_init;
    }
    if (omega_n_out)
        memcpy(omega_n_out, om_n, (size_t)nm * sizeof(double));

    for (int m = 0; m < 2 * nm; m++) {
        const double nu_m = 2.0 * (double)m * pi_t;
        const double nu2 = nu_m * nu_m;
        double acc = 0.0;
        for (int i = 0; i < n_w - 1; i++) {
            const double w0 = w_grid[i];
            const double w1 = w_grid[i + 1];
            const double dw = w1 - w0;
            if (!(dw > 0.0)) {
                gdft_arena_free(mark);
                return GDFT_ERR_PARAM;
            }
            const double g0 = (w0 > c.freq_cut && a2f[i] > 0.0)
                ? (w0 * a2f[i]) / (w0 * w0 + nu2) : 0.0;
            const double g1 = (w1 > c.freq_cut && a2f[i + 1] > 0.0)
                ? (w1 * a2f[i + 1]) / (w1 * w1 + nu2) : 0.0;
            acc += (g0 + g1) * dw;
        }
        lam_b[m] = acc;
    }

    int converged = 0;
    int iters = 0;
    for (int it = 0; it < c.me_max_iter; it++) {
        iters = it + 1;
        for (int n = 0; n < nm; n++)
            inv_sq[n] = 1.0 / hypot(om_n[n], delta_out[n]);

        for (int n = 0; n < nm; n++) {
            double z_acc = 0.0;
            double d_acc = 0.0;
            for (int np = 0; np < nm; np++) {
                const int md = n >= np ? (n - np) : (np - n);
                const int ms = n + np + 1;
                const double lm = lam_b[md] - lam_b[ms];
                const double lp = lam_b[md] + lam_b[ms] - 2.0 * c.mu_star;
                z_acc += (om_n[np] * inv_sq[np]) * lm;
                d_acc += (delta_out[np] * inv_sq[np]) * lp;
            }
            z_new[n] = 1.0 + (pi_t / om_n[n]) * z_acc;
            d_new[n] = (pi_t * d_acc) / z_new[n];
        }

        double max_diff = 0.0;
        for (int n = 0; n < nm; n++) {
            const double dz = fabs(z_new[n] - z_out[n]);
            const double dd = fabs(d_new[n] - delta_out[n]);
            if (dz > max_diff)
                max_diff = dz;
            if (dd > max_diff)
                max_diff = dd;
            z_out[n] = (1.0 - c.me_mix) * z_out[n] + c.me_mix * z_new[n];
            delta_out[n] = (1.0 - c.me_mix) * delta_out[n] + c.me_mix * d_new[n];
        }
        if (max_diff <= c.me_tol) {
            converged = 1;
            break;
        }
    }

    if (iters_out)
        *iters_out = iters;
    if (converged_out)
        *converged_out = converged;
    gdft_arena_free(mark);
    return GDFT_OK;
}
