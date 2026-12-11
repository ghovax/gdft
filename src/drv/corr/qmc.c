/* Native C11 float64 Slater-Jastrow VMC and Fixed-Node DMC. */
#include "gdft/gdft_qmc.h"
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_blas.h"
#include "gdft/gdft_rng.h"
#include "gdft/gdft_trc.h"
#include "gdft/gdft_xc.h"
#include "gdft_drv.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

#ifdef _OPENMP
#include <omp.h>
#endif

enum { _QMC_WBLK = 64, _QMC_REINV_STRIDE = 64 };

typedef struct {
    const gdft_mol *mol;
    const gdft_xcbas *bas;
    const gdft_blas *bl;
    const int64_t *shs;
    int nao;
    int natm;
    int n_up;
    int n_dn;
    int n_elec;
    const double *c_up;
    const double *c_dn;
    double *c_up_t;
    double *c_dn_t;
    double enuc;
    gdft_qmc_cfg cfg;
} qmc_ctx;

typedef struct {
    double *phi;
    double *pts_3xb;
    double *mo_buf;
    double *r_new;
    double *veff_old;
    double *j_old;
    double *dr2;
    double *dr2_prop;
    double *dr2_acc;
    double *lu_buf;
    int *piv;
    double *sm_u;
    double *sm_col;
    double *row_tmp;
    double *grad_j;
    double *lap_j;
    double *grad_s;
    double *lap_s;
} qmc_bws;

typedef struct {
    double *phi;
    double *pts_3xn;
    double *d_up, *dinv_up, *gx_up, *gy_up, *gz_up, *lap_up;
    double *d_dn, *dinv_dn, *gx_dn, *gy_dn, *gz_dn, *lap_dn;
    double *lu_buf;
    int *piv;
    double *mo_row, *mo_gx, *mo_gy, *mo_gz, *mo_lap;
    double *sm_u, *sm_col;
    double *grad_j, *lap_j;
    double *grad_s, *lap_s;
} qmc_ws;

void gdft_qmc_cfg_init(gdft_qmc_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_walkers = GDFT_QMC_NWALKERS;
    cfg->n_blocks = GDFT_QMC_NBLOCKS;
    cfg->n_steps_block = GDFT_QMC_NSTEPS_BLOCK;
    cfg->n_equil_blocks = GDFT_QMC_NEQUIL_BLOCKS;
    cfg->vmc_step = GDFT_QMC_VMC_STEP;
    cfg->dmc_dt = GDFT_QMC_DMC_DT;
    cfg->seed = GDFT_QMC_SEED;
    cfg->use_jastrow = GDFT_QMC_USE_JASTROW;
    cfg->jastrow_b_ud = GDFT_QMC_JASTROW_B_UD;
    cfg->jastrow_b_uu = GDFT_QMC_JASTROW_B_UU;
    cfg->jastrow_c_en = GDFT_QMC_JASTROW_C_EN;
    cfg->jastrow_d_en = GDFT_QMC_JASTROW_D_EN;
    cfg->jastrow_sr_step = GDFT_QMC_JASTROW_SR_STEP;
    cfg->jastrow_sr_reg = GDFT_QMC_JASTROW_SR_REG;
    cfg->jastrow_sr_iter = GDFT_QMC_JASTROW_SR_ITER;
    cfg->dmc_et_damp = GDFT_QMC_DMC_ET_DAMP;
    cfg->ao_exp_cut = GDFT_QMC_AO_EXP_CUT;
    cfg->r_min = GDFT_QMC_R_MIN;
    cfg->det_min = GDFT_QMC_DET_MIN;
    cfg->init_retries = GDFT_QMC_INIT_RETRIES;
    cfg->jastrow_b_min = GDFT_QMC_JASTROW_B_MIN;
    cfg->jastrow_b_max = GDFT_QMC_JASTROW_B_MAX;
    cfg->jastrow_c_max = GDFT_QMC_JASTROW_C_MAX;
    cfg->sr_pivot_cut = GDFT_QMC_SR_PIVOT_CUT;
    cfg->sr_ess_min = GDFT_QMC_SR_ESS_MIN;
    cfg->sr_diag_shift = GDFT_QMC_SR_DIAG_SHIFT;
    cfg->sr_bt_steps = GDFT_QMC_SR_BT_STEPS;
    cfg->sr_bt_scale = GDFT_QMC_SR_BT_SCALE;
    cfg->dmc_ecut_min = GDFT_QMC_DMC_ECUT_MIN;
    cfg->dmc_ecut_scale = GDFT_QMC_DMC_ECUT_SCALE;
    cfg->dmc_exp_clamp = GDFT_QMC_DMC_EXP_CLAMP;
}

static gdft_qmc_cfg resolve_cfg(const gdft_qmc_cfg *cfg_in) {
    gdft_qmc_cfg out, def;
    gdft_qmc_cfg_init(&def);
    if (!cfg_in)
        return def;
    out = *cfg_in;
    if (out.n_walkers <= 0)
        out.n_walkers = def.n_walkers;
    if (out.n_blocks <= 0)
        out.n_blocks = def.n_blocks;
    if (out.n_steps_block <= 0)
        out.n_steps_block = def.n_steps_block;
    if (out.n_equil_blocks < 0)
        out.n_equil_blocks = def.n_equil_blocks;
    if (out.vmc_step <= 0.0)
        out.vmc_step = def.vmc_step;
    if (out.dmc_dt <= 0.0)
        out.dmc_dt = def.dmc_dt;
    if (out.jastrow_b_ud <= 0.0)
        out.jastrow_b_ud = def.jastrow_b_ud;
    if (out.jastrow_b_uu <= 0.0)
        out.jastrow_b_uu = def.jastrow_b_uu;
    if (out.jastrow_d_en <= 0.0)
        out.jastrow_d_en = def.jastrow_d_en;
    if (out.jastrow_sr_step <= 0.0)
        out.jastrow_sr_step = def.jastrow_sr_step;
    if (out.jastrow_sr_reg <= 0.0)
        out.jastrow_sr_reg = def.jastrow_sr_reg;
    if (out.jastrow_sr_iter <= 0)
        out.jastrow_sr_iter = def.jastrow_sr_iter;
    if (out.dmc_et_damp <= 0.0)
        out.dmc_et_damp = def.dmc_et_damp;
    if (out.ao_exp_cut <= 0.0)
        out.ao_exp_cut = def.ao_exp_cut;
    if (out.r_min <= 0.0)
        out.r_min = def.r_min;
    if (out.det_min <= 0.0)
        out.det_min = def.det_min;
    if (out.init_retries <= 0)
        out.init_retries = def.init_retries;
    if (out.jastrow_b_min <= 0.0)
        out.jastrow_b_min = def.jastrow_b_min;
    if (out.jastrow_b_max <= 0.0 || out.jastrow_b_max < out.jastrow_b_min)
        out.jastrow_b_max = def.jastrow_b_max;
    if (out.jastrow_c_max <= 0.0)
        out.jastrow_c_max = def.jastrow_c_max;
    if (out.sr_pivot_cut <= 0.0)
        out.sr_pivot_cut = def.sr_pivot_cut;
    if (out.sr_ess_min <= 0.0 || out.sr_ess_min > 1.0)
        out.sr_ess_min = def.sr_ess_min;
    if (out.sr_diag_shift <= 0.0)
        out.sr_diag_shift = def.sr_diag_shift;
    if (out.sr_bt_steps <= 0)
        out.sr_bt_steps = def.sr_bt_steps;
    if (out.sr_bt_scale <= 0.0 || out.sr_bt_scale >= 1.0)
        out.sr_bt_scale = def.sr_bt_scale;
    if (out.dmc_ecut_min <= 0.0)
        out.dmc_ecut_min = def.dmc_ecut_min;
    if (out.dmc_ecut_scale <= 0.0)
        out.dmc_ecut_scale = def.dmc_ecut_scale;
    if (out.dmc_exp_clamp <= 0.0)
        out.dmc_exp_clamp = def.dmc_exp_clamp;
    return out;
}

static int qmc_nthreads(const gdft_job *job) {
    if (job && job->nthreads > 0)
        return job->nthreads;
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static void ws_alloc(qmc_ws *ws, const qmc_ctx *ctx) {
    const int nao = ctx->nao;
    const int ne = ctx->n_elec;
    const int nu = ctx->n_up > 0 ? ctx->n_up : 1;
    const int nd = ctx->n_dn > 0 ? ctx->n_dn : 1;
    const int nm = nu > nd ? nu : nd;
    ws->phi = gdft_take((size_t)(10 * nao * ne) * sizeof(double));
    ws->pts_3xn = gdft_take((size_t)(3 * ne) * sizeof(double));
    ws->d_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->dinv_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->gx_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->gy_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->gz_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->lap_up = gdft_take((size_t)(nu * nu) * sizeof(double));
    ws->d_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->dinv_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->gx_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->gy_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->gz_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->lap_dn = gdft_take((size_t)(nd * nd) * sizeof(double));
    ws->lu_buf = gdft_take((size_t)(nm * nm) * sizeof(double));
    ws->piv = gdft_take((size_t)nm * sizeof(int));
    ws->mo_row = gdft_take((size_t)nm * sizeof(double));
    ws->mo_gx = gdft_take((size_t)nm * sizeof(double));
    ws->mo_gy = gdft_take((size_t)nm * sizeof(double));
    ws->mo_gz = gdft_take((size_t)nm * sizeof(double));
    ws->mo_lap = gdft_take((size_t)nm * sizeof(double));
    ws->sm_u = gdft_take((size_t)nm * sizeof(double));
    ws->sm_col = gdft_take((size_t)nm * sizeof(double));
    ws->grad_j = gdft_take((size_t)(3 * ne) * sizeof(double));
    ws->lap_j = gdft_take((size_t)ne * sizeof(double));
    ws->grad_s = gdft_take((size_t)(3 * ne) * sizeof(double));
    ws->lap_s = gdft_take((size_t)ne * sizeof(double));
}

/* Invert an n x n row-major matrix via partial-pivoting LU and return log|det| and sign. */
static int mat_inv_det(int n, const double *a, double det_min, double *lu, int *piv,
    double *a_inv, double *log_abs_det, int *sign_out) {
    if (n <= 0) {
        *log_abs_det = 0.0;
        *sign_out = 1;
        return 0;
    }
    if (n == 1) {
        const double v = a[0];
        if (fabs(v) < det_min)
            return -1;
        *sign_out = v > 0.0 ? 1 : -1;
        *log_abs_det = log(fabs(v));
        a_inv[0] = 1.0 / v;
        return 0;
    }
    if (n == 2) {
        const double det = a[0] * a[3] - a[1] * a[2];
        if (fabs(det) < det_min)
            return -1;
        const double inv = 1.0 / det;
        *sign_out = det > 0.0 ? 1 : -1;
        *log_abs_det = log(fabs(det));
        a_inv[0] = a[3] * inv;
        a_inv[1] = -a[1] * inv;
        a_inv[2] = -a[2] * inv;
        a_inv[3] = a[0] * inv;
        return 0;
    }
    memcpy(lu, a, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; i++)
        piv[i] = i;
    int sgn = 1;
    for (int k = 0; k < n; k++) {
        int imax = k;
        double vmax = fabs(lu[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            const double v = fabs(lu[i * n + k]);
            if (v > vmax) {
                vmax = v;
                imax = i;
            }
        }
        if (vmax < det_min)
            return -1;
        if (imax != k) {
            sgn = -sgn;
            const int tp = piv[k];
            piv[k] = piv[imax];
            piv[imax] = tp;
            for (int j = 0; j < n; j++) {
                const double tmp = lu[k * n + j];
                lu[k * n + j] = lu[imax * n + j];
                lu[imax * n + j] = tmp;
            }
        }
        const double inv_p = 1.0 / lu[k * n + k];
        for (int i = k + 1; i < n; i++) {
            const double f = lu[i * n + k] * inv_p;
            lu[i * n + k] = f;
            for (int j = k + 1; j < n; j++)
                lu[i * n + j] -= f * lu[k * n + j];
        }
    }
    double lad = 0.0;
    for (int i = 0; i < n; i++) {
        const double d = lu[i * n + i];
        if (d < 0.0)
            sgn = -sgn;
        lad += log(fabs(d));
    }
    *log_abs_det = lad;
    *sign_out = sgn;
    for (int col = 0; col < n; col++) {
        for (int i = 0; i < n; i++) {
            double s = (piv[i] == col) ? 1.0 : 0.0;
            for (int j = 0; j < i; j++)
                s -= lu[i * n + j] * a_inv[j * n + col];
            a_inv[i * n + col] = s;
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = a_inv[i * n + col];
            for (int j = i + 1; j < n; j++)
                s -= lu[i * n + j] * a_inv[j * n + col];
            a_inv[i * n + col] = s / lu[i * n + i];
        }
    }
    return 0;
}

/* Update D^{-1} in place after replacing row `row_i` of D with `new_row` (ratio = new_row . col_i). */
static void sm_row_update(int n, int row_i, const double *new_row, double ratio,
    double *dinv, double *u_buf, double *col_buf) {
    const double inv_r = 1.0 / ratio;
    for (int k = 0; k < n; k++)
        col_buf[k] = dinv[k * n + row_i];
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < n; k++)
            s += new_row[k] * dinv[k * n + j];
        u_buf[j] = s;
    }
    for (int k = 0; k < n; k++) {
        const double ck = col_buf[k] * inv_r;
        double *row_k = dinv + k * n;
        for (int j = 0; j < n; j++) {
            if (j == row_i)
                row_k[j] = ck;
            else
                row_k[j] -= u_buf[j] * ck;
        }
    }
}

/* Evaluate MO values, gradients, and optional Laplacians at one 3D point for one spin channel. */
static int eval_elec_mo(const qmc_ctx *ctx, qmc_ws *ws, int spin, const double r[3], int order) {
    const int nao = ctx->nao;
    const int ns = spin == 0 ? ctx->n_up : ctx->n_dn;
    const double *c_mo = spin == 0 ? ctx->c_up : ctx->c_dn;
    double pt[3] = { r[0], r[1], r[2] };
    if (gdft_xc_bas_eval(ctx->bas, pt, 1, 1, order, ctx->shs, ctx->bas->nshell, nao, 1, ws->phi) != 0)
        return -1;
    memset(ws->mo_row, 0, (size_t)ns * sizeof(double));
    if (order >= 1) {
        memset(ws->mo_gx, 0, (size_t)ns * sizeof(double));
        memset(ws->mo_gy, 0, (size_t)ns * sizeof(double));
        memset(ws->mo_gz, 0, (size_t)ns * sizeof(double));
    }
    if (order >= 2)
        memset(ws->mo_lap, 0, (size_t)ns * sizeof(double));
    const double *p0 = ws->phi;
    const double *px = ws->phi + nao;
    const double *py = ws->phi + 2 * nao;
    const double *pz = ws->phi + 3 * nao;
    const double *pxx = ws->phi + 4 * nao;
    const double *pyy = ws->phi + 7 * nao;
    const double *pzz = ws->phi + 9 * nao;
    for (int mu = 0; mu < nao; mu++) {
        const double *cm = c_mo + (size_t)mu * (size_t)ns;
        const double v0 = p0[mu];
        if (order == 0) {
            for (int k = 0; k < ns; k++)
                ws->mo_row[k] += v0 * cm[k];
        } else if (order == 1) {
            const double vx = px[mu], vy = py[mu], vz = pz[mu];
            for (int k = 0; k < ns; k++) {
                const double ck = cm[k];
                ws->mo_row[k] += v0 * ck;
                ws->mo_gx[k] += vx * ck;
                ws->mo_gy[k] += vy * ck;
                ws->mo_gz[k] += vz * ck;
            }
        } else {
            const double vx = px[mu], vy = py[mu], vz = pz[mu];
            const double vl = pxx[mu] + pyy[mu] + pzz[mu];
            for (int k = 0; k < ns; k++) {
                const double ck = cm[k];
                ws->mo_row[k] += v0 * ck;
                ws->mo_gx[k] += vx * ck;
                ws->mo_gy[k] += vy * ck;
                ws->mo_gz[k] += vz * ck;
                ws->mo_lap[k] += vl * ck;
            }
        }
    }
    return 0;
}

/* Fill Slater matrices and derivatives for one spin channel from batched AO array phi. */
static void fill_spin_mats(int nao, int ne, int offset, int ns, const double *phi, const double *c_mo,
    double *d_mat, double *gx, double *gy, double *gz, double *lap) {
    if (ns <= 0)
        return;
    const size_t stride = (size_t)nao * (size_t)ne;
    const size_t n2 = (size_t)ns * (size_t)ns;
    memset(d_mat, 0, n2 * sizeof(double));
    memset(gx, 0, n2 * sizeof(double));
    memset(gy, 0, n2 * sizeof(double));
    memset(gz, 0, n2 * sizeof(double));
    memset(lap, 0, n2 * sizeof(double));
    const double *p0 = phi;
    const double *px = phi + stride;
    const double *py = phi + 2 * stride;
    const double *pz = phi + 3 * stride;
    const double *pxx = phi + 4 * stride;
    const double *pyy = phi + 7 * stride;
    const double *pzz = phi + 9 * stride;
    for (int i = 0; i < ns; i++) {
        const int ep = offset + i;
        double *di = d_mat + (size_t)i * (size_t)ns;
        double *gxi = gx + (size_t)i * (size_t)ns;
        double *gyi = gy + (size_t)i * (size_t)ns;
        double *gzi = gz + (size_t)i * (size_t)ns;
        double *li = lap + (size_t)i * (size_t)ns;
        for (int mu = 0; mu < nao; mu++) {
            const size_t idx = (size_t)mu * (size_t)ne + (size_t)ep;
            const double v0 = p0[idx];
            const double vx = px[idx];
            const double vy = py[idx];
            const double vz = pz[idx];
            const double vl = pxx[idx] + pyy[idx] + pzz[idx];
            const double *cm = c_mo + (size_t)mu * (size_t)ns;
            for (int k = 0; k < ns; k++) {
                const double ck = cm[k];
                di[k] += v0 * ck;
                gxi[k] += vx * ck;
                gyi[k] += vy * ck;
                gzi[k] += vz * ck;
                li[k] += vl * ck;
            }
        }
    }
}

/* Compute exact Slater drift and Laplacian ratios from D^{-1} for one spin channel. */
static void slater_derivs(int ns, int offset, const double *dinv, const double *gx,
    const double *gy, const double *gz, const double *lap, double *grad_s, double *lap_s) {
    for (int i = 0; i < ns; i++) {
        double sx = 0.0, sy = 0.0, sz = 0.0, sl = 0.0;
        const double *gxi = gx + (size_t)i * (size_t)ns;
        const double *gyi = gy + (size_t)i * (size_t)ns;
        const double *gzi = gz + (size_t)i * (size_t)ns;
        const double *li = lap + (size_t)i * (size_t)ns;
        for (int k = 0; k < ns; k++) {
            const double inv_ki = dinv[(size_t)k * (size_t)ns + (size_t)i];
            sx += gxi[k] * inv_ki;
            sy += gyi[k] * inv_ki;
            sz += gzi[k] * inv_ki;
            sl += li[k] * inv_ki;
        }
        const int ep = offset + i;
        grad_s[3 * ep + 0] = sx;
        grad_s[3 * ep + 1] = sy;
        grad_s[3 * ep + 2] = sz;
        lap_s[ep] = sl;
    }
}

/* Evaluate full Slater determinant matrices, inverses, gradients, and Laplacians. */
static int eval_slater_full(const qmc_ctx *ctx, qmc_ws *ws, const double *pos,
    double *log_slater, int *sign_slater) {
    const int ne = ctx->n_elec;
    for (int i = 0; i < ne; i++) {
        ws->pts_3xn[i] = pos[3 * i + 0];
        ws->pts_3xn[ne + i] = pos[3 * i + 1];
        ws->pts_3xn[2 * ne + i] = pos[3 * i + 2];
    }
    if (gdft_xc_bas_eval(ctx->bas, ws->pts_3xn, ne, ne, 2, ctx->shs,
            ctx->bas->nshell, ctx->nao, 1, ws->phi) != 0)
        return -1;
    fill_spin_mats(ctx->nao, ne, 0, ctx->n_up, ws->phi, ctx->c_up,
        ws->d_up, ws->gx_up, ws->gy_up, ws->gz_up, ws->lap_up);
    double log_up = 0.0, log_dn = 0.0;
    int sgn_up = 1, sgn_dn = 1;
    if (mat_inv_det(ctx->n_up, ws->d_up, ctx->cfg.det_min, ws->lu_buf, ws->piv, ws->dinv_up, &log_up, &sgn_up) != 0)
        return -1;
    slater_derivs(ctx->n_up, 0, ws->dinv_up, ws->gx_up, ws->gy_up, ws->gz_up, ws->lap_up,
        ws->grad_s, ws->lap_s);
    if (ctx->n_dn > 0) {
        fill_spin_mats(ctx->nao, ne, ctx->n_up, ctx->n_dn, ws->phi, ctx->c_dn,
            ws->d_dn, ws->gx_dn, ws->gy_dn, ws->gz_dn, ws->lap_dn);
        if (mat_inv_det(ctx->n_dn, ws->d_dn, ctx->cfg.det_min, ws->lu_buf, ws->piv, ws->dinv_dn, &log_dn, &sgn_dn) != 0)
            return -1;
        slater_derivs(ctx->n_dn, ctx->n_up, ws->dinv_dn, ws->gx_dn, ws->gy_dn, ws->gz_dn, ws->lap_dn,
            ws->grad_s, ws->lap_s);
    }
    *log_slater = log_up + log_dn;
    *sign_slater = sgn_up * sgn_dn;
    return 0;
}

/* Evaluate full Pade Jastrow J(R), gradient nabla_i J, and Laplacian nabla_i^2 J. */
static void eval_jastrow_full(const qmc_ctx *ctx, const double *pos,
    double *j_out, double *grad_j, double *lap_j) {
    const int ne = ctx->n_elec;
    memset(grad_j, 0, (size_t)(3 * ne) * sizeof(double));
    memset(lap_j, 0, (size_t)ne * sizeof(double));
    *j_out = 0.0;
    if (!ctx->cfg.use_jastrow)
        return;
    const double b_ud = ctx->cfg.jastrow_b_ud;
    const double b_uu = ctx->cfg.jastrow_b_uu;
    const double c_en = ctx->cfg.jastrow_c_en;
    const double d_en = ctx->cfg.jastrow_d_en;
    double jsum = 0.0;
    for (int i = 0; i < ne; i++) {
        const int si = (i < ctx->n_up) ? 0 : 1;
        const double xi = pos[3 * i + 0], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
        for (int j = i + 1; j < ne; j++) {
            const int sj = (j < ctx->n_up) ? 0 : 1;
            const double a = (si == sj) ? 0.25 : 0.5;
            const double b = (si == sj) ? b_uu : b_ud;
            const double dx = xi - pos[3 * j + 0];
            const double dy = yi - pos[3 * j + 1];
            const double dz = zi - pos[3 * j + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double rs = r > ctx->cfg.r_min ? r : ctx->cfg.r_min;
            const double den = 1.0 + b * r;
            const double den2 = den * den;
            const double gfac = a / (rs * den2);
            const double lval = (2.0 * a) / (rs * den2 * den);
            jsum += (a * r) / den;
            grad_j[3 * i + 0] += gfac * dx;
            grad_j[3 * i + 1] += gfac * dy;
            grad_j[3 * i + 2] += gfac * dz;
            grad_j[3 * j + 0] -= gfac * dx;
            grad_j[3 * j + 1] -= gfac * dy;
            grad_j[3 * j + 2] -= gfac * dz;
            lap_j[i] += lval;
            lap_j[j] += lval;
        }
    }
    if (c_en != 0.0) {
        const double *xyz = ctx->mol->xyz_d;
        const int *zval = ctx->mol->zval;
        for (int i = 0; i < ne; i++) {
            const double xi = pos[3 * i + 0], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
            for (int a = 0; a < ctx->natm; a++) {
                if (zval[a] <= 0)
                    continue;
                const double dx = xi - xyz[3 * a + 0];
                const double dy = yi - xyz[3 * a + 1];
                const double dz = zi - xyz[3 * a + 2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                const double rs = r > ctx->cfg.r_min ? r : ctx->cfg.r_min;
                const double den = 1.0 + d_en * r;
                const double den2 = den * den;
                const double gfac = c_en / (rs * den2);
                jsum += (c_en * r) / den;
                grad_j[3 * i + 0] += gfac * dx;
                grad_j[3 * i + 1] += gfac * dy;
                grad_j[3 * i + 2] += gfac * dz;
                lap_j[i] += (2.0 * c_en) / (rs * den2 * den);
            }
        }
    }
    *j_out = jsum;
}

/* Evaluate Jastrow terms and gradient depending only on electron `ei` at position `ri`. */
static void eval_jastrow_single(const qmc_ctx *ctx, const double *pos, int ei,
    const double ri[3], double *j_out, double g_out[3]) {
    *j_out = 0.0;
    g_out[0] = g_out[1] = g_out[2] = 0.0;
    if (!ctx->cfg.use_jastrow)
        return;
    const int si = (ei < ctx->n_up) ? 0 : 1;
    const double b_ud = ctx->cfg.jastrow_b_ud;
    const double b_uu = ctx->cfg.jastrow_b_uu;
    const double c_en = ctx->cfg.jastrow_c_en;
    const double d_en = ctx->cfg.jastrow_d_en;
    double jsum = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int j = 0; j < ctx->n_elec; j++) {
        if (j == ei)
            continue;
        const int sj = (j < ctx->n_up) ? 0 : 1;
        const double a = (si == sj) ? 0.25 : 0.5;
        const double b = (si == sj) ? b_uu : b_ud;
        const double dx = ri[0] - pos[3 * j + 0];
        const double dy = ri[1] - pos[3 * j + 1];
        const double dz = ri[2] - pos[3 * j + 2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double rs = r > ctx->cfg.r_min ? r : ctx->cfg.r_min;
        const double den = 1.0 + b * r;
        const double gfac = a / (rs * den * den);
        jsum += (a * r) / den;
        gx += gfac * dx;
        gy += gfac * dy;
        gz += gfac * dz;
    }
    if (c_en != 0.0) {
        const double *xyz = ctx->mol->xyz_d;
        const int *zval = ctx->mol->zval;
        for (int a = 0; a < ctx->natm; a++) {
            if (zval[a] <= 0)
                continue;
            const double dx = ri[0] - xyz[3 * a + 0];
            const double dy = ri[1] - xyz[3 * a + 1];
            const double dz = ri[2] - xyz[3 * a + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double rs = r > ctx->cfg.r_min ? r : ctx->cfg.r_min;
            const double den = 1.0 + d_en * r;
            const double gfac = c_en / (rs * den * den);
            jsum += (c_en * r) / den;
            gx += gfac * dx;
            gy += gfac * dy;
            gz += gfac * dz;
        }
    }
    *j_out = jsum;
    g_out[0] = gx;
    g_out[1] = gy;
    g_out[2] = gz;
}

/* Evaluate Coulomb potential energy V_en + V_ee + V_nn in Hartree. */
static double eval_coulomb(const qmc_ctx *ctx, const double *pos) {
    const int ne = ctx->n_elec;
    const double *xyz = ctx->mol->xyz_d;
    const int *zval = ctx->mol->zval;
    double v = ctx->enuc;
    for (int i = 0; i < ne; i++) {
        const double xi = pos[3 * i + 0], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
        for (int a = 0; a < ctx->natm; a++) {
            if (zval[a] <= 0)
                continue;
            const double dx = xi - xyz[3 * a + 0];
            const double dy = yi - xyz[3 * a + 1];
            const double dz = zi - xyz[3 * a + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            v -= (double)zval[a] / (r > ctx->cfg.r_min ? r : ctx->cfg.r_min);
        }
        for (int j = i + 1; j < ne; j++) {
            const double dx = xi - pos[3 * j + 0];
            const double dy = yi - pos[3 * j + 1];
            const double dz = zi - pos[3 * j + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            v += 1.0 / (r > ctx->cfg.r_min ? r : ctx->cfg.r_min);
        }
    }
    return v;
}

/* Evaluate complete Slater-Jastrow wavefunction quantities and local energy. */
static int eval_wfn_full(const qmc_ctx *ctx, qmc_ws *ws, const double *pos,
    double *log_psi, int *sign_psi, double *grad_out, double *lap_out, double *e_loc) {
    double log_s = 0.0;
    int sgn_s = 1;
    if (eval_slater_full(ctx, ws, pos, &log_s, &sgn_s) != 0)
        return -1;
    double j_val = 0.0;
    eval_jastrow_full(ctx, pos, &j_val, ws->grad_j, ws->lap_j);
    if (log_psi)
        *log_psi = log_s + j_val;
    if (sign_psi)
        *sign_psi = sgn_s;
    double lap_sum = 0.0;
    for (int i = 0; i < ctx->n_elec; i++) {
        const double gsx = ws->grad_s[3 * i + 0];
        const double gsy = ws->grad_s[3 * i + 1];
        const double gsz = ws->grad_s[3 * i + 2];
        const double gjx = ws->grad_j[3 * i + 0];
        const double gjy = ws->grad_j[3 * i + 1];
        const double gjz = ws->grad_j[3 * i + 2];
        if (grad_out) {
            grad_out[3 * i + 0] = gsx + gjx;
            grad_out[3 * i + 1] = gsy + gjy;
            grad_out[3 * i + 2] = gsz + gjz;
        }
        const double lap_i = ws->lap_s[i] + 2.0 * (gsx * gjx + gsy * gjy + gsz * gjz)
            + ws->lap_j[i] + (gjx * gjx + gjy * gjy + gjz * gjz);
        if (lap_out)
            lap_out[i] = lap_i;
        lap_sum += lap_i;
    }
    if (e_loc)
        *e_loc = -0.5 * lap_sum + eval_coulomb(ctx, pos);
    return 0;
}

/* Umrigar-Nightingale-Runge scaled drift velocity for time step dt. */
static inline void scale_drift(const double v[3], double dt, double out[3]) {
    const double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double x = v2 * dt;
    const double s = (x > 1e-8) ? (sqrt(1.0 + 2.0 * x) - 1.0) / x : (1.0 - 0.5 * x + 0.5 * x * x);
    out[0] = s * v[0];
    out[1] = s * v[1];
    out[2] = s * v[2];
}

/* Draw non-singular initial electron coordinates distributed around real nuclei. */
static int init_walker_pos(const qmc_ctx *ctx, qmc_ws *ws, gdft_rng *rng, double *pos) {
    const int ne = ctx->n_elec;
    const double *xyz = ctx->mol->xyz_d;
    const int *zval = ctx->mol->zval;
    int z_tot = 0;
    for (int a = 0; a < ctx->natm; a++) {
        if (zval[a] > 0)
            z_tot += zval[a];
    }
    for (int attempt = 0; attempt < ctx->cfg.init_retries; attempt++) {
        for (int i = 0; i < ne; i++) {
            int atom = 0;
            if (z_tot > 0) {
                int target = (i * z_tot) / ne;
                int acc = 0;
                for (int a = 0; a < ctx->natm; a++) {
                    if (zval[a] <= 0)
                        continue;
                    acc += zval[a];
                    if (target < acc) {
                        atom = a;
                        break;
                    }
                }
            }
            const double z_eff = zval[atom] > 0 ? (double)zval[atom] : 1.0;
            const double sigma = 1.0 / cbrt(z_eff);
            pos[3 * i + 0] = xyz[3 * atom + 0] + sigma * gdft_rng_gauss(rng);
            pos[3 * i + 1] = xyz[3 * atom + 1] + sigma * gdft_rng_gauss(rng);
            pos[3 * i + 2] = xyz[3 * atom + 2] + sigma * gdft_rng_gauss(rng);
        }
        double log_s = 0.0;
        int sgn_s = 1;
        if (eval_slater_full(ctx, ws, pos, &log_s, &sgn_s) == 0 && isfinite(log_s))
            return 0;
    }
    return -1;
}

/* Perform one single-electron drift-diffusion sweep across all electrons in a walker. */
static int qmc_sweep(const qmc_ctx *ctx, qmc_ws *ws, gdft_rng *rng, double *pos,
    double dt, int fixed_node, double *e_loc_out, int *n_acc_out, double *dt_eff_out) {
    const int ne = ctx->n_elec;
    const double sqrt_dt = sqrt(dt);
    double log_s = 0.0;
    int sgn_s = 1;
    if (eval_slater_full(ctx, ws, pos, &log_s, &sgn_s) != 0)
        return -1;
    int n_acc = 0;
    double dr2_prop = 0.0, dr2_acc = 0.0;
    for (int ei = 0; ei < ne; ei++) {
        const int spin = (ei < ctx->n_up) ? 0 : 1;
        const int ns = spin == 0 ? ctx->n_up : ctx->n_dn;
        const int row_i = spin == 0 ? ei : (ei - ctx->n_up);
        double *d_mat = spin == 0 ? ws->d_up : ws->d_dn;
        double *dinv = spin == 0 ? ws->dinv_up : ws->dinv_dn;
        double *gx_m = spin == 0 ? ws->gx_up : ws->gx_dn;
        double *gy_m = spin == 0 ? ws->gy_up : ws->gy_dn;
        double *gz_m = spin == 0 ? ws->gz_up : ws->gz_dn;

        double gs_old[3] = { 0.0, 0.0, 0.0 };
        const double *gxi = gx_m + (size_t)row_i * (size_t)ns;
        const double *gyi = gy_m + (size_t)row_i * (size_t)ns;
        const double *gzi = gz_m + (size_t)row_i * (size_t)ns;
        for (int k = 0; k < ns; k++) {
            const double inv_ki = dinv[(size_t)k * (size_t)ns + (size_t)row_i];
            gs_old[0] += gxi[k] * inv_ki;
            gs_old[1] += gyi[k] * inv_ki;
            gs_old[2] += gzi[k] * inv_ki;
        }
        const double r_old[3] = { pos[3 * ei + 0], pos[3 * ei + 1], pos[3 * ei + 2] };
        double j_old = 0.0, gj_old[3];
        eval_jastrow_single(ctx, pos, ei, r_old, &j_old, gj_old);
        const double v_old[3] = { gs_old[0] + gj_old[0], gs_old[1] + gj_old[1], gs_old[2] + gj_old[2] };
        double veff_old[3];
        scale_drift(v_old, dt, veff_old);

        const double r_new[3] = {
            r_old[0] + veff_old[0] * dt + sqrt_dt * gdft_rng_gauss(rng),
            r_old[1] + veff_old[1] * dt + sqrt_dt * gdft_rng_gauss(rng),
            r_old[2] + veff_old[2] * dt + sqrt_dt * gdft_rng_gauss(rng)
        };
        const double dr[3] = { r_new[0] - r_old[0], r_new[1] - r_old[1], r_new[2] - r_old[2] };
        const double dr2 = dot3(dr, dr);
        dr2_prop += dr2;

        if (eval_elec_mo(ctx, ws, spin, r_new, 1) != 0)
            continue;
        double r_slater = 0.0, gx_sum = 0.0, gy_sum = 0.0, gz_sum = 0.0;
        for (int k = 0; k < ns; k++) {
            const double inv_ki = dinv[(size_t)k * (size_t)ns + (size_t)row_i];
            r_slater += ws->mo_row[k] * inv_ki;
            gx_sum += ws->mo_gx[k] * inv_ki;
            gy_sum += ws->mo_gy[k] * inv_ki;
            gz_sum += ws->mo_gz[k] * inv_ki;
        }
        if (fixed_node && r_slater <= 0.0)
            continue;
        if (fabs(r_slater) < ctx->cfg.det_min)
            continue;
        const double inv_rs = 1.0 / r_slater;
        const double gs_new[3] = { gx_sum * inv_rs, gy_sum * inv_rs, gz_sum * inv_rs };
        double j_new = 0.0, gj_new[3];
        eval_jastrow_single(ctx, pos, ei, r_new, &j_new, gj_new);
        const double v_new[3] = { gs_new[0] + gj_new[0], gs_new[1] + gj_new[1], gs_new[2] + gj_new[2] };
        double veff_new[3];
        scale_drift(v_new, dt, veff_new);

        const double df[3] = {
            r_new[0] - r_old[0] - veff_old[0] * dt,
            r_new[1] - r_old[1] - veff_old[1] * dt,
            r_new[2] - r_old[2] - veff_old[2] * dt
        };
        const double db[3] = {
            r_old[0] - r_new[0] - veff_new[0] * dt,
            r_old[1] - r_new[1] - veff_new[1] * dt,
            r_old[2] - r_new[2] - veff_new[2] * dt
        };
        const double log_g = -(dot3(db, db) - dot3(df, df)) / (2.0 * dt);
        const double log_acc = 2.0 * log(fabs(r_slater)) + 2.0 * (j_new - j_old) + log_g;
        const int accept = (log_acc >= 0.0) ? 1 : (gdft_rng_u01(rng) < exp(log_acc));
        if (accept) {
            n_acc++;
            dr2_acc += dr2;
            pos[3 * ei + 0] = r_new[0];
            pos[3 * ei + 1] = r_new[1];
            pos[3 * ei + 2] = r_new[2];
            memcpy(d_mat + (size_t)row_i * (size_t)ns, ws->mo_row, (size_t)ns * sizeof(double));
            memcpy(gx_m + (size_t)row_i * (size_t)ns, ws->mo_gx, (size_t)ns * sizeof(double));
            memcpy(gy_m + (size_t)row_i * (size_t)ns, ws->mo_gy, (size_t)ns * sizeof(double));
            memcpy(gz_m + (size_t)row_i * (size_t)ns, ws->mo_gz, (size_t)ns * sizeof(double));
            sm_row_update(ns, row_i, ws->mo_row, r_slater, dinv, ws->sm_u, ws->sm_col);
        }
    }
    double eloc = 0.0;
    if (eval_wfn_full(ctx, ws, pos, NULL, NULL, NULL, NULL, &eloc) != 0)
        return -1;
    if (e_loc_out)
        *e_loc_out = eloc;
    if (n_acc_out)
        *n_acc_out = n_acc;
    if (dt_eff_out)
        *dt_eff_out = (dr2_prop > 1e-30) ? dt * (dr2_acc / dr2_prop) : dt;
    return 0;
}

static size_t wstate_doubles(const qmc_ctx *ctx) {
    const size_t uu = (size_t)ctx->n_up * (size_t)ctx->n_up;
    const size_t dd = (size_t)ctx->n_dn * (size_t)ctx->n_dn;
    return 6 * (uu + dd);
}

static void wstate_ptrs(const qmc_ctx *ctx, double *slab, int spin,
    double **d_m, double **dinv, double **gx, double **gy, double **gz, double **lap) {
    const size_t uu = (size_t)ctx->n_up * (size_t)ctx->n_up;
    const size_t dd = (size_t)ctx->n_dn * (size_t)ctx->n_dn;
    double *base = spin == 0 ? slab : (slab + 6 * uu);
    const size_t n2 = spin == 0 ? uu : dd;
    *d_m = base;
    *dinv = base + n2;
    *gx = base + 2 * n2;
    *gy = base + 3 * n2;
    *gz = base + 4 * n2;
    *lap = base + 5 * n2;
}

static int bws_alloc(qmc_bws *bws, const qmc_ctx *ctx, int bmax) {
    const int nao = ctx->nao, ne = ctx->n_elec;
    const int nm = ctx->n_up > ctx->n_dn ? ctx->n_up : (ctx->n_dn > 0 ? ctx->n_dn : 1);
    const int pmax = bmax > ne ? bmax : ne;
    bws->phi = gdft_take((size_t)(10 * nao * pmax) * sizeof(double));
    bws->pts_3xb = gdft_take((size_t)(3 * pmax) * sizeof(double));
    bws->mo_buf = gdft_take((size_t)(5 * nm * bmax) * sizeof(double));
    bws->r_new = gdft_take((size_t)(3 * bmax) * sizeof(double));
    bws->veff_old = gdft_take((size_t)(3 * bmax) * sizeof(double));
    bws->j_old = gdft_take((size_t)bmax * sizeof(double));
    bws->dr2 = gdft_take((size_t)bmax * sizeof(double));
    bws->dr2_prop = gdft_take((size_t)bmax * sizeof(double));
    bws->dr2_acc = gdft_take((size_t)bmax * sizeof(double));
    bws->lu_buf = gdft_take((size_t)(nm * nm) * sizeof(double));
    bws->piv = gdft_take((size_t)nm * sizeof(int));
    bws->sm_u = gdft_take((size_t)nm * sizeof(double));
    bws->sm_col = gdft_take((size_t)nm * sizeof(double));
    bws->row_tmp = gdft_take((size_t)nm * sizeof(double));
    bws->grad_j = gdft_take((size_t)(3 * ne) * sizeof(double));
    bws->lap_j = gdft_take((size_t)ne * sizeof(double));
    bws->grad_s = gdft_take((size_t)(3 * ne) * sizeof(double));
    bws->lap_s = gdft_take((size_t)ne * sizeof(double));
    if (!bws->phi || !bws->pts_3xb || !bws->mo_buf || !bws->r_new || !bws->veff_old || !bws->j_old
        || !bws->dr2 || !bws->dr2_prop || !bws->dr2_acc || !bws->lu_buf || !bws->piv || !bws->sm_u
        || !bws->sm_col || !bws->row_tmp || !bws->grad_j || !bws->lap_j || !bws->grad_s || !bws->lap_s)
        return -1;
    return 0;
}

static int wstate_init_one(const qmc_ctx *ctx, qmc_bws *bws, const double *pos, double *slab) {
    const int ne = ctx->n_elec, nao = ctx->nao;
    for (int i = 0; i < ne; i++) {
        bws->pts_3xb[i] = pos[3 * i + 0];
        bws->pts_3xb[ne + i] = pos[3 * i + 1];
        bws->pts_3xb[2 * ne + i] = pos[3 * i + 2];
    }
    if (gdft_xc_bas_eval(ctx->bas, bws->pts_3xb, ne, ne, 2, ctx->shs, ctx->bas->nshell, nao, 1, bws->phi) != 0)
        return -1;
    double *d_m, *dinv, *gx, *gy, *gz, *lap;
    double ld = 0.0;
    int sg = 1;
    if (ctx->n_up > 0) {
        wstate_ptrs(ctx, slab, 0, &d_m, &dinv, &gx, &gy, &gz, &lap);
        fill_spin_mats(nao, ne, 0, ctx->n_up, bws->phi, ctx->c_up, d_m, gx, gy, gz, lap);
        if (mat_inv_det(ctx->n_up, d_m, ctx->cfg.det_min, bws->lu_buf, bws->piv, dinv, &ld, &sg) != 0)
            return -1;
    }
    if (ctx->n_dn > 0) {
        wstate_ptrs(ctx, slab, 1, &d_m, &dinv, &gx, &gy, &gz, &lap);
        fill_spin_mats(nao, ne, ctx->n_up, ctx->n_dn, bws->phi, ctx->c_dn, d_m, gx, gy, gz, lap);
        if (mat_inv_det(ctx->n_dn, d_m, ctx->cfg.det_min, bws->lu_buf, bws->piv, dinv, &ld, &sg) != 0)
            return -1;
    }
    return 0;
}

static int wstate_reinv_one(const qmc_ctx *ctx, qmc_bws *bws, double *slab) {
    double *d_m, *dinv, *gx, *gy, *gz, *lap;
    double ld = 0.0;
    int sg = 1;
    if (ctx->n_up > 0) {
        wstate_ptrs(ctx, slab, 0, &d_m, &dinv, &gx, &gy, &gz, &lap);
        if (mat_inv_det(ctx->n_up, d_m, ctx->cfg.det_min, bws->lu_buf, bws->piv, dinv, &ld, &sg) != 0)
            return -1;
    }
    if (ctx->n_dn > 0) {
        wstate_ptrs(ctx, slab, 1, &d_m, &dinv, &gx, &gy, &gz, &lap);
        if (mat_inv_det(ctx->n_dn, d_m, ctx->cfg.det_min, bws->lu_buf, bws->piv, dinv, &ld, &sg) != 0)
            return -1;
    }
    return 0;
}

static double wstate_eval_eloc(const qmc_ctx *ctx, qmc_bws *bws, const double *pos, double *slab) {
    const int ne = ctx->n_elec;
    double *d_m, *dinv, *gx, *gy, *gz, *lap;
    if (ctx->n_up > 0) {
        wstate_ptrs(ctx, slab, 0, &d_m, &dinv, &gx, &gy, &gz, &lap);
        slater_derivs(ctx->n_up, 0, dinv, gx, gy, gz, lap, bws->grad_s, bws->lap_s);
    }
    if (ctx->n_dn > 0) {
        wstate_ptrs(ctx, slab, 1, &d_m, &dinv, &gx, &gy, &gz, &lap);
        slater_derivs(ctx->n_dn, ctx->n_up, dinv, gx, gy, gz, lap, bws->grad_s, bws->lap_s);
    }
    double jv = 0.0;
    eval_jastrow_full(ctx, pos, &jv, bws->grad_j, bws->lap_j);
    double lap_sum = 0.0;
    for (int i = 0; i < ne; i++) {
        const double gsx = bws->grad_s[3 * i + 0], gsy = bws->grad_s[3 * i + 1], gsz = bws->grad_s[3 * i + 2];
        const double gjx = bws->grad_j[3 * i + 0], gjy = bws->grad_j[3 * i + 1], gjz = bws->grad_j[3 * i + 2];
        lap_sum += bws->lap_s[i] + 2.0 * (gsx * gjx + gsy * gjy + gsz * gjz)
            + bws->lap_j[i] + (gjx * gjx + gjy * gjy + gjz * gjz);
    }
    return -0.5 * lap_sum + eval_coulomb(ctx, pos);
}

static int qmc_sweep_batch(const qmc_ctx *ctx, qmc_bws *bws, int nw_blk, gdft_rng *rngs,
    double *pos_blk, double *st_blk, double dt, int fixed_node,
    double *eloc_out, int *acc_out, double *dt_eff_out) {
    const int ne = ctx->n_elec, nao = ctx->nao;
    const size_t st_stride = wstate_doubles(ctx);
    const size_t p_stride = (size_t)(3 * ne);
    const double sqrt_dt = sqrt(dt);
    for (int w = 0; w < nw_blk; w++) {
        bws->dr2_prop[w] = 0.0;
        bws->dr2_acc[w] = 0.0;
        if (acc_out)
            acc_out[w] = 0;
    }
    for (int ei = 0; ei < ne; ei++) {
        const int spin = ei < ctx->n_up ? 0 : 1;
        const int ns = spin == 0 ? ctx->n_up : ctx->n_dn;
        const int row_i = spin == 0 ? ei : (ei - ctx->n_up);
        const double *c_t = spin == 0 ? ctx->c_up_t : ctx->c_dn_t;
        for (int w = 0; w < nw_blk; w++) {
            const double *pos = pos_blk + (size_t)w * p_stride;
            double *d_m, *dinv, *gx, *gy, *gz, *lap;
            wstate_ptrs(ctx, st_blk + (size_t)w * st_stride, spin, &d_m, &dinv, &gx, &gy, &gz, &lap);
            double gs_old[3] = { 0.0, 0.0, 0.0 };
            const double *gxi = gx + (size_t)row_i * (size_t)ns;
            const double *gyi = gy + (size_t)row_i * (size_t)ns;
            const double *gzi = gz + (size_t)row_i * (size_t)ns;
            for (int k = 0; k < ns; k++) {
                const double inv_ki = dinv[(size_t)k * (size_t)ns + (size_t)row_i];
                gs_old[0] += gxi[k] * inv_ki;
                gs_old[1] += gyi[k] * inv_ki;
                gs_old[2] += gzi[k] * inv_ki;
            }
            const double r_old[3] = { pos[3 * ei + 0], pos[3 * ei + 1], pos[3 * ei + 2] };
            double j_old = 0.0, gj_old[3];
            eval_jastrow_single(ctx, pos, ei, r_old, &j_old, gj_old);
            bws->j_old[w] = j_old;
            const double v_old[3] = { gs_old[0] + gj_old[0], gs_old[1] + gj_old[1], gs_old[2] + gj_old[2] };
            double *veo = bws->veff_old + 3 * w;
            scale_drift(v_old, dt, veo);
            double *rn = bws->r_new + 3 * w;
            rn[0] = r_old[0] + veo[0] * dt + sqrt_dt * gdft_rng_gauss(&rngs[w]);
            rn[1] = r_old[1] + veo[1] * dt + sqrt_dt * gdft_rng_gauss(&rngs[w]);
            rn[2] = r_old[2] + veo[2] * dt + sqrt_dt * gdft_rng_gauss(&rngs[w]);
            const double dr[3] = { rn[0] - r_old[0], rn[1] - r_old[1], rn[2] - r_old[2] };
            const double d2 = dot3(dr, dr);
            bws->dr2[w] = d2;
            bws->dr2_prop[w] += d2;
            bws->pts_3xb[w] = rn[0];
            bws->pts_3xb[nw_blk + w] = rn[1];
            bws->pts_3xb[2 * nw_blk + w] = rn[2];
        }
        if (gdft_xc_bas_eval(ctx->bas, bws->pts_3xb, nw_blk, nw_blk, 2, ctx->shs, ctx->bas->nshell, nao, 1, bws->phi) != 0)
            return -1;
        const size_t blk = (size_t)nao * (size_t)nw_blk;
        double *plap = bws->phi + 4 * blk;
        const double *pyy = bws->phi + 7 * blk;
        const double *pzz = bws->phi + 9 * blk;
        for (size_t idx = 0; idx < blk; idx++)
            plap[idx] += pyy[idx] + pzz[idx];
        const size_t mblk = (size_t)ns * (size_t)nw_blk;
        for (int comp = 0; comp < 5; comp++) {
            ctx->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ns, nw_blk, nao, 1.0, c_t, nao,
                bws->phi + (size_t)comp * blk, nw_blk, 0.0, bws->mo_buf + (size_t)comp * mblk, nw_blk);
        }
        const double *m0 = bws->mo_buf;
        const double *mx = bws->mo_buf + mblk;
        const double *my = bws->mo_buf + 2 * mblk;
        const double *mz = bws->mo_buf + 3 * mblk;
        const double *ml = bws->mo_buf + 4 * mblk;
        for (int w = 0; w < nw_blk; w++) {
            double *pos = pos_blk + (size_t)w * p_stride;
            double *d_m, *dinv, *gx, *gy, *gz, *lap;
            wstate_ptrs(ctx, st_blk + (size_t)w * st_stride, spin, &d_m, &dinv, &gx, &gy, &gz, &lap);
            double r_slater = 0.0, gx_sum = 0.0, gy_sum = 0.0, gz_sum = 0.0;
            for (int k = 0; k < ns; k++) {
                const double inv_ki = dinv[(size_t)k * (size_t)ns + (size_t)row_i];
                const size_t kw = (size_t)k * (size_t)nw_blk + (size_t)w;
                r_slater += m0[kw] * inv_ki;
                gx_sum += mx[kw] * inv_ki;
                gy_sum += my[kw] * inv_ki;
                gz_sum += mz[kw] * inv_ki;
            }
            if (fixed_node && r_slater <= 0.0)
                continue;
            if (fabs(r_slater) < ctx->cfg.det_min)
                continue;
            const double inv_rs = 1.0 / r_slater;
            const double gs_new[3] = { gx_sum * inv_rs, gy_sum * inv_rs, gz_sum * inv_rs };
            const double *rn = bws->r_new + 3 * w;
            double j_new = 0.0, gj_new[3];
            eval_jastrow_single(ctx, pos, ei, rn, &j_new, gj_new);
            const double v_new[3] = { gs_new[0] + gj_new[0], gs_new[1] + gj_new[1], gs_new[2] + gj_new[2] };
            double veff_new[3];
            scale_drift(v_new, dt, veff_new);
            const double r_old[3] = { pos[3 * ei + 0], pos[3 * ei + 1], pos[3 * ei + 2] };
            const double *veo = bws->veff_old + 3 * w;
            const double df[3] = { rn[0] - r_old[0] - veo[0] * dt, rn[1] - r_old[1] - veo[1] * dt,
                rn[2] - r_old[2] - veo[2] * dt };
            const double db[3] = { r_old[0] - rn[0] - veff_new[0] * dt, r_old[1] - rn[1] - veff_new[1] * dt,
                r_old[2] - rn[2] - veff_new[2] * dt };
            const double log_g = -(dot3(db, db) - dot3(df, df)) / (2.0 * dt);
            const double log_acc = 2.0 * log(fabs(r_slater)) + 2.0 * (j_new - bws->j_old[w]) + log_g;
            const int accept = (log_acc >= 0.0) ? 1 : (gdft_rng_u01(&rngs[w]) < exp(log_acc));
            if (accept) {
                if (acc_out)
                    acc_out[w]++;
                bws->dr2_acc[w] += bws->dr2[w];
                pos[3 * ei + 0] = rn[0];
                pos[3 * ei + 1] = rn[1];
                pos[3 * ei + 2] = rn[2];
                const size_t roff = (size_t)row_i * (size_t)ns;
                for (int k = 0; k < ns; k++) {
                    const size_t kw = (size_t)k * (size_t)nw_blk + (size_t)w;
                    bws->row_tmp[k] = m0[kw];
                    d_m[roff + (size_t)k] = m0[kw];
                    gx[roff + (size_t)k] = mx[kw];
                    gy[roff + (size_t)k] = my[kw];
                    gz[roff + (size_t)k] = mz[kw];
                    lap[roff + (size_t)k] = ml[kw];
                }
                sm_row_update(ns, row_i, bws->row_tmp, r_slater, dinv, bws->sm_u, bws->sm_col);
            }
        }
    }
    for (int w = 0; w < nw_blk; w++) {
        const double *pos = pos_blk + (size_t)w * p_stride;
        if (eloc_out)
            eloc_out[w] = wstate_eval_eloc(ctx, bws, pos, st_blk + (size_t)w * st_stride);
        if (dt_eff_out)
            dt_eff_out[w] = (bws->dr2_prop[w] > 1e-30) ? dt * (bws->dr2_acc[w] / bws->dr2_prop[w]) : dt;
    }
    return 0;
}

static int setup_ctx(const gdft_job *job, const gdft_qmc_cfg *cfg_in, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_mol *mol_out, qmc_ctx *ctx) {
    if (!job || !c_up || n_up < 1 || n_dn < 0)
        return -1;
    if (n_dn > 0 && !c_dn && n_dn != n_up)
        return -1;
    if (gdft_mol_init(mol_out, job) != 0)
        return -1;
    ctx->cfg = resolve_cfg(cfg_in);
    mol_out->xc_basis.exp_cut = ctx->cfg.ao_exp_cut;
    ctx->mol = mol_out;
    ctx->bas = &mol_out->xc_basis;
    ctx->nao = (int)mol_out->xc_basis.nao;
    ctx->natm = mol_out->natm;
    ctx->n_up = n_up;
    ctx->n_dn = n_dn;
    ctx->n_elec = n_up + n_dn;
    ctx->c_up = c_up;
    ctx->c_dn = (n_dn > 0) ? (c_dn ? c_dn : c_up) : NULL;
    ctx->enuc = gdft_enuc(mol_out->natm, mol_out->zval, mol_out->xyz_d);
    int64_t *shs = gdft_take((size_t)ctx->bas->nshell * sizeof(int64_t));
    if (!shs)
        return -1;
    for (int64_t s = 0; s < ctx->bas->nshell; s++)
        shs[s] = s;
    ctx->shs = shs;
    ctx->bl = (job->bl && job->bl->dgemm) ? job->bl : gdft_default_blas();
    if (!ctx->bl || !ctx->bl->dgemm)
        return -1;
    ctx->c_up_t = gdft_take((size_t)(n_up * ctx->nao) * sizeof(double));
    if (!ctx->c_up_t)
        return -1;
    for (int mu = 0; mu < ctx->nao; mu++)
        for (int k = 0; k < n_up; k++)
            ctx->c_up_t[(size_t)k * (size_t)ctx->nao + (size_t)mu] = ctx->c_up[(size_t)mu * (size_t)n_up + (size_t)k];
    if (n_dn > 0) {
        if (ctx->c_dn == ctx->c_up && n_dn == n_up) {
            ctx->c_dn_t = ctx->c_up_t;
        } else {
            ctx->c_dn_t = gdft_take((size_t)(n_dn * ctx->nao) * sizeof(double));
            if (!ctx->c_dn_t)
                return -1;
            for (int mu = 0; mu < ctx->nao; mu++)
                for (int k = 0; k < n_dn; k++)
                    ctx->c_dn_t[(size_t)k * (size_t)ctx->nao + (size_t)mu] =
                        ctx->c_dn[(size_t)mu * (size_t)n_dn + (size_t)k];
        }
    } else {
        ctx->c_dn_t = NULL;
    }
    return 0;
}

static void fill_res_stats(const double *blk_e, int n_blocks, double e_sum, double e2_sum,
    int n_samples, double acc_rate, double e_trial, const gdft_qmc_cfg *cfg, gdft_qmc_res *res) {
    double mean = 0.0;
    for (int b = 0; b < n_blocks; b++)
        mean += blk_e[b];
    mean /= (double)n_blocks;
    double stderr_e = 0.0;
    if (n_blocks > 1) {
        double v = 0.0;
        for (int b = 0; b < n_blocks; b++) {
            const double d = blk_e[b] - mean;
            v += d * d;
        }
        stderr_e = sqrt(v / ((double)n_blocks * (double)(n_blocks - 1)));
    }
    const double inv_n = n_samples > 0 ? 1.0 / (double)n_samples : 0.0;
    const double em = e_sum * inv_n;
    double var_e = e2_sum * inv_n - em * em;
    if (var_e < 0.0)
        var_e = 0.0;
    res->energy = mean;
    res->stderr_e = stderr_e;
    res->var_e = var_e;
    res->accept_rate = acc_rate;
    res->e_trial = e_trial;
    res->jastrow_b_ud = cfg->jastrow_b_ud;
    res->jastrow_b_uu = cfg->jastrow_b_uu;
    res->jastrow_c_en = cfg->jastrow_c_en;
    res->n_samples = n_samples;
}

int gdft_qmc_eval_wfn(const gdft_job *job, const gdft_qmc_cfg *cfg, int n_up, int n_dn,
    const double *c_up, const double *c_dn, const double *pos,
    double *log_psi, int *sign_psi, double *grad, double *lap, double *e_loc) {
    GDFT_SPAN_FN("qmc");
    if (!pos)
        return -1;
    gdft_mol mol;
    const gdft_mark mark = gdft_arena_mark();
    qmc_ctx ctx;
    if (setup_ctx(job, cfg, n_up, n_dn, c_up, c_dn, &mol, &ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    qmc_ws ws;
    ws_alloc(&ws, &ctx);
    const int rc = eval_wfn_full(&ctx, &ws, pos, log_psi, sign_psi, grad, lap, e_loc);
    gdft_arena_free(mark);
    gdft_mol_free(&mol);
    return rc;
}

int gdft_qmc_vmc(const gdft_job *job, const gdft_qmc_cfg *cfg_in, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res) {
    GDFT_SPAN_FN("qmc");
    if (!res)
        return -1;
    gdft_mol mol;
    const gdft_mark mark = gdft_arena_mark();
    qmc_ctx ctx;
    if (setup_ctx(job, cfg_in, n_up, n_dn, c_up, c_dn, &mol, &ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int nw = ctx.cfg.n_walkers;
    const int ne = ctx.n_elec;
    const int nb = ctx.cfg.n_blocks;
    const int ns_blk = ctx.cfg.n_steps_block;
    const int n_eq = ctx.cfg.n_equil_blocks;
    const int nthr = qmc_nthreads(job);

    qmc_ws *ws_arr = gdft_take((size_t)nthr * sizeof(qmc_ws));
    for (int t = 0; t < nthr; t++)
        ws_alloc(&ws_arr[t], &ctx);
    double *w_pos = gdft_take((size_t)(nw * 3 * ne) * sizeof(double));
    gdft_rng *w_rng = gdft_take((size_t)nw * sizeof(gdft_rng));
    double *w_eblk = gdft_take((size_t)(nw * nb) * sizeof(double));
    double *w_e2sum = gdft_take((size_t)nw * sizeof(double));
    double *w_esum = gdft_take((size_t)nw * sizeof(double));
    int *w_acc = gdft_take((size_t)nw * sizeof(int));
    double *blk_e = gdft_take((size_t)nb * sizeof(double));

    _Atomic int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int w = 0; w < nw; w++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        qmc_ws *ws = &ws_arr[tid];
        double *pos = w_pos + (size_t)w * (size_t)(3 * ne);
        gdft_rng_seed_stream(&w_rng[w], ctx.cfg.seed, (uint64_t)w);
        if (init_walker_pos(&ctx, ws, &w_rng[w], pos) != 0) {
            atomic_store_explicit(&err, 1, memory_order_relaxed);
            continue;
        }
        double eloc = 0.0;
        int acc = 0;
        for (int b = 0; b < n_eq; b++) {
            for (int s = 0; s < ns_blk; s++)
                qmc_sweep(&ctx, ws, &w_rng[w], pos, ctx.cfg.vmc_step, 0, &eloc, &acc, NULL);
        }
        double esum = 0.0, e2sum = 0.0;
        int acc_tot = 0;
        for (int b = 0; b < nb; b++) {
            double bsum = 0.0;
            for (int s = 0; s < ns_blk; s++) {
                if (qmc_sweep(&ctx, ws, &w_rng[w], pos, ctx.cfg.vmc_step, 0, &eloc, &acc, NULL) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                bsum += eloc;
                esum += eloc;
                e2sum += eloc * eloc;
                acc_tot += acc;
            }
            w_eblk[(size_t)w * (size_t)nb + (size_t)b] = bsum / (double)ns_blk;
        }
        w_esum[w] = esum;
        w_e2sum[w] = e2sum;
        w_acc[w] = acc_tot;
    }

    if (!err) {
        double esum = 0.0, e2sum = 0.0;
        int64_t acc_tot = 0;
        for (int b = 0; b < nb; b++) {
            double s = 0.0;
            for (int w = 0; w < nw; w++)
                s += w_eblk[(size_t)w * (size_t)nb + (size_t)b];
            blk_e[b] = s / (double)nw;
        }
        for (int w = 0; w < nw; w++) {
            esum += w_esum[w];
            e2sum += w_e2sum[w];
            acc_tot += (int64_t)w_acc[w];
        }
        const int n_samp = nw * nb * ns_blk;
        const double acc_rate = (double)acc_tot / (double)((int64_t)n_samp * (int64_t)ne);
        fill_res_stats(blk_e, nb, esum, e2sum, n_samp, acc_rate, 0.0, &ctx.cfg, res);
        res->e_trial = res->energy;
    }
    gdft_arena_free(mark);
    gdft_mol_free(&mol);
    return err ? -1 : 0;
}

/* Compute Jastrow log-derivatives O_p = dJ/dtheta_p for theta = (b_ud, b_uu, c_en). */
static void jastrow_derivs(const qmc_ctx *ctx, const double *pos, double o_vec[3]) {
    o_vec[0] = o_vec[1] = o_vec[2] = 0.0;
    const int ne = ctx->n_elec;
    const double b_ud = ctx->cfg.jastrow_b_ud;
    const double b_uu = ctx->cfg.jastrow_b_uu;
    const double d_en = ctx->cfg.jastrow_d_en;
    for (int i = 0; i < ne; i++) {
        const int si = (i < ctx->n_up) ? 0 : 1;
        const double xi = pos[3 * i + 0], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
        for (int j = i + 1; j < ne; j++) {
            const int sj = (j < ctx->n_up) ? 0 : 1;
            const double dx = xi - pos[3 * j + 0];
            const double dy = yi - pos[3 * j + 1];
            const double dz = zi - pos[3 * j + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (si == sj) {
                const double den = 1.0 + b_uu * r;
                o_vec[1] -= (0.25 * r * r) / (den * den);
            } else {
                const double den = 1.0 + b_ud * r;
                o_vec[0] -= (0.5 * r * r) / (den * den);
            }
        }
        const double *xyz = ctx->mol->xyz_d;
        const int *zval = ctx->mol->zval;
        for (int a = 0; a < ctx->natm; a++) {
            if (zval[a] <= 0)
                continue;
            const double dx = xi - xyz[3 * a + 0];
            const double dy = yi - xyz[3 * a + 1];
            const double dz = zi - xyz[3 * a + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            o_vec[2] += r / (1.0 + d_en * r);
        }
    }
}

/* Solve a 3x3 symmetric positive-definite linear system S * x = rhs via Gaussian elimination. */
static int solve3(const double s_in[9], const double rhs_in[3], double pivot_cut, double x[3]) {
    double a[3][4];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++)
            a[i][j] = s_in[3 * i + j];
        a[i][3] = rhs_in[i];
    }
    for (int k = 0; k < 3; k++) {
        int piv = k;
        double vmax = fabs(a[k][k]);
        for (int i = k + 1; i < 3; i++) {
            if (fabs(a[i][k]) > vmax) {
                vmax = fabs(a[i][k]);
                piv = i;
            }
        }
        if (vmax < pivot_cut)
            return -1;
        if (piv != k) {
            for (int j = k; j < 4; j++) {
                const double t = a[k][j];
                a[k][j] = a[piv][j];
                a[piv][j] = t;
            }
        }
        const double inv = 1.0 / a[k][k];
        for (int i = k + 1; i < 3; i++) {
            const double f = a[i][k] * inv;
            for (int j = k; j < 4; j++)
                a[i][j] -= f * a[k][j];
        }
    }
    for (int i = 2; i >= 0; i--) {
        double s = a[i][3];
        for (int j = i + 1; j < 3; j++)
            s -= a[i][j] * x[j];
        x[i] = s / a[i][i];
    }
    return 0;
}

/* Evaluate correlated-sampling energy at trial Jastrow parameters on a fixed walker sample. */
static double cs_eval_energy(const qmc_ctx *base_ctx, qmc_ws *ws, int n_cfg,
    const double *pos_all, const double *j_ref, const double *slater_lap_ref,
    const double *slater_grad_ref, const double *coul_ref,
    double b_ud, double b_uu, double c_en) {
    qmc_ctx trial = *base_ctx;
    trial.cfg.jastrow_b_ud = b_ud;
    trial.cfg.jastrow_b_uu = b_uu;
    trial.cfg.jastrow_c_en = c_en;
    const int ne = trial.n_elec;
    double max_dj = -1e300;
    double w_sum = 0.0, w2_sum = 0.0, e_sum = 0.0;
    for (int c = 0; c < n_cfg; c++) {
        double jv = 0.0;
        eval_jastrow_full(&trial, pos_all + (size_t)c * (size_t)(3 * ne), &jv, ws->grad_j, ws->lap_j);
        const double dj = 2.0 * (jv - j_ref[c]);
        if (dj > max_dj)
            max_dj = dj;
    }
    for (int c = 0; c < n_cfg; c++) {
        const double *pos = pos_all + (size_t)c * (size_t)(3 * ne);
        const double *gs = slater_grad_ref + (size_t)c * (size_t)(3 * ne);
        const double *ls = slater_lap_ref + (size_t)c * (size_t)ne;
        double jv = 0.0;
        eval_jastrow_full(&trial, pos, &jv, ws->grad_j, ws->lap_j);
        double lap_sum = 0.0;
        for (int i = 0; i < ne; i++) {
            const double gsx = gs[3 * i + 0], gsy = gs[3 * i + 1], gsz = gs[3 * i + 2];
            const double gjx = ws->grad_j[3 * i + 0], gjy = ws->grad_j[3 * i + 1], gjz = ws->grad_j[3 * i + 2];
            lap_sum += ls[i] + 2.0 * (gsx * gjx + gsy * gjy + gsz * gjz)
                + ws->lap_j[i] + (gjx * gjx + gjy * gjy + gjz * gjz);
        }
        const double eloc = -0.5 * lap_sum + coul_ref[c];
        const double wt = exp(2.0 * (jv - j_ref[c]) - max_dj);
        w_sum += wt;
        w2_sum += wt * wt;
        e_sum += wt * eloc;
    }
    if (w2_sum <= base_ctx->cfg.det_min || (w_sum * w_sum) / w2_sum < base_ctx->cfg.sr_ess_min * (double)n_cfg)
        return 1e300;
    return e_sum / w_sum;
}

static inline double clamp_val(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

int gdft_qmc_jastrow_fit(const gdft_job *job, gdft_qmc_cfg *cfg_io, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res) {
    GDFT_SPAN_FN("qmc");
    if (!cfg_io)
        return -1;
    cfg_io->use_jastrow = 1;
    gdft_mol mol;
    const gdft_mark mark = gdft_arena_mark();
    qmc_ctx ctx;
    if (setup_ctx(job, cfg_io, n_up, n_dn, c_up, c_dn, &mol, &ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int nw = ctx.cfg.n_walkers;
    const int ne = ctx.n_elec;
    const int ns_blk = ctx.cfg.n_steps_block;
    const int n_iter = ctx.cfg.jastrow_sr_iter;
    const int nthr = qmc_nthreads(job);

    const int n_cs = nw * ns_blk;
    qmc_ws *ws_arr = gdft_take((size_t)nthr * sizeof(qmc_ws));
    for (int t = 0; t < nthr; t++)
        ws_alloc(&ws_arr[t], &ctx);
    double *w_pos = gdft_take((size_t)(nw * 3 * ne) * sizeof(double));
    gdft_rng *w_rng = gdft_take((size_t)nw * sizeof(gdft_rng));
    double *w_eloc = gdft_take((size_t)nw * sizeof(double));
    double *cs_pos = gdft_take((size_t)(n_cs * 3 * ne) * sizeof(double));
    double *cs_jref = gdft_take((size_t)n_cs * sizeof(double));
    double *cs_coul = gdft_take((size_t)n_cs * sizeof(double));
    double *cs_sgrad = gdft_take((size_t)(n_cs * 3 * ne) * sizeof(double));
    double *cs_slap = gdft_take((size_t)(n_cs * ne) * sizeof(double));
    double *w_o = gdft_take((size_t)(nw * 3) * sizeof(double));
    double *w_oe = gdft_take((size_t)(nw * 3) * sizeof(double));
    double *w_oo = gdft_take((size_t)(nw * 9) * sizeof(double));

    _Atomic int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int w = 0; w < nw; w++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        gdft_rng_seed_stream(&w_rng[w], ctx.cfg.seed, (uint64_t)w);
        if (init_walker_pos(&ctx, &ws_arr[tid], &w_rng[w], w_pos + (size_t)w * (size_t)(3 * ne)) != 0)
            atomic_store_explicit(&err, 1, memory_order_relaxed);
    }

    for (int it = 0; it < n_iter && !err; it++) {
        const int n_eq_s = (it == 0 && ctx.cfg.n_equil_blocks > 0) ? 2 * ns_blk : 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int w = 0; w < nw; w++) {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            qmc_ws *ws = &ws_arr[tid];
            double *pos = w_pos + (size_t)w * (size_t)(3 * ne);
            double eloc = 0.0;
            for (int s = 0; s < n_eq_s; s++) {
                if (qmc_sweep(&ctx, ws, &w_rng[w], pos, ctx.cfg.vmc_step, 0, &eloc, NULL, NULL) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
            }
            double esum = 0.0, osum[3] = { 0.0, 0.0, 0.0 }, oesum[3] = { 0.0, 0.0, 0.0 };
            double oosum[9] = { 0.0 };
            for (int s = 0; s < ns_blk; s++) {
                if (qmc_sweep(&ctx, ws, &w_rng[w], pos, ctx.cfg.vmc_step, 0, &eloc, NULL, NULL) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                double ov[3];
                jastrow_derivs(&ctx, pos, ov);
                esum += eloc;
                for (int p = 0; p < 3; p++) {
                    osum[p] += ov[p];
                    oesum[p] += ov[p] * eloc;
                    for (int q = 0; q < 3; q++)
                        oosum[3 * p + q] += ov[p] * ov[q];
                }
                const size_t idx = (size_t)w * (size_t)ns_blk + (size_t)s;
                double jv = 0.0;
                eval_jastrow_full(&ctx, pos, &jv, ws->grad_j, ws->lap_j);
                cs_jref[idx] = jv;
                cs_coul[idx] = eval_coulomb(&ctx, pos);
                memcpy(cs_pos + idx * (size_t)(3 * ne), pos, (size_t)(3 * ne) * sizeof(double));
                memcpy(cs_sgrad + idx * (size_t)(3 * ne), ws->grad_s, (size_t)(3 * ne) * sizeof(double));
                memcpy(cs_slap + idx * (size_t)ne, ws->lap_s, (size_t)ne * sizeof(double));
            }
            w_eloc[w] = esum / (double)ns_blk;
            for (int p = 0; p < 3; p++) {
                w_o[3 * w + p] = osum[p] / (double)ns_blk;
                w_oe[3 * w + p] = oesum[p] / (double)ns_blk;
                for (int q = 0; q < 3; q++)
                    w_oo[9 * w + 3 * p + q] = oosum[3 * p + q] / (double)ns_blk;
            }
        }
        if (err)
            break;

        double e_mean = 0.0, o_mean[3] = { 0.0, 0.0, 0.0 }, oe_mean[3] = { 0.0, 0.0, 0.0 };
        double oo_mean[9] = { 0.0 };
        for (int w = 0; w < nw; w++) {
            e_mean += w_eloc[w];
            for (int p = 0; p < 3; p++) {
                o_mean[p] += w_o[3 * w + p];
                oe_mean[p] += w_oe[3 * w + p];
                for (int q = 0; q < 3; q++)
                    oo_mean[3 * p + q] += w_oo[9 * w + 3 * p + q];
            }
        }
        const double inv_nw = 1.0 / (double)nw;
        e_mean *= inv_nw;
        double s_mat[9] = { 0.0 };
        double g_vec[3] = { 0.0 };
        for (int p = 0; p < 3; p++) {
            o_mean[p] *= inv_nw;
            oe_mean[p] *= inv_nw;
            g_vec[p] = 2.0 * (oe_mean[p] - o_mean[p] * e_mean);
            for (int q = 0; q < 3; q++) {
                oo_mean[3 * p + q] *= inv_nw;
                s_mat[3 * p + q] = oo_mean[3 * p + q] - o_mean[p] * o_mean[q];
            }
            s_mat[3 * p + p] = s_mat[3 * p + p] * (1.0 + ctx.cfg.jastrow_sr_reg)
                + ctx.cfg.sr_diag_shift * ctx.cfg.jastrow_sr_reg;
        }

        double rhs[3] = { -g_vec[0], -g_vec[1], -g_vec[2] };
        double dtheta[3] = { 0.0, 0.0, 0.0 };
        if (solve3(s_mat, rhs, ctx.cfg.sr_pivot_cut, dtheta) != 0)
            continue;
        const double step_norm = sqrt(dot3(dtheta, dtheta));
        if (step_norm > ctx.cfg.jastrow_sr_step) {
            const double sc = ctx.cfg.jastrow_sr_step / step_norm;
            dtheta[0] *= sc;
            dtheta[1] *= sc;
            dtheta[2] *= sc;
        }

        double best_e = cs_eval_energy(&ctx, &ws_arr[0], n_cs, cs_pos, cs_jref, cs_slap,
            cs_sgrad, cs_coul, ctx.cfg.jastrow_b_ud, ctx.cfg.jastrow_b_uu, ctx.cfg.jastrow_c_en);
        double best_b_ud = ctx.cfg.jastrow_b_ud;
        double best_b_uu = ctx.cfg.jastrow_b_uu;
        double best_c_en = ctx.cfg.jastrow_c_en;
        double alpha = 1.0;
        for (int a = 0; a < ctx.cfg.sr_bt_steps; a++, alpha *= ctx.cfg.sr_bt_scale) {
            const double t_bud = clamp_val(ctx.cfg.jastrow_b_ud + alpha * dtheta[0],
                ctx.cfg.jastrow_b_min, ctx.cfg.jastrow_b_max);
            const double t_buu = clamp_val(ctx.cfg.jastrow_b_uu + alpha * dtheta[1],
                ctx.cfg.jastrow_b_min, ctx.cfg.jastrow_b_max);
            const double t_cen = clamp_val(ctx.cfg.jastrow_c_en + alpha * dtheta[2],
                -ctx.cfg.jastrow_c_max, ctx.cfg.jastrow_c_max);
            const double te = cs_eval_energy(&ctx, &ws_arr[0], n_cs, cs_pos, cs_jref, cs_slap,
                cs_sgrad, cs_coul, t_bud, t_buu, t_cen);
            if (isfinite(te) && te < best_e) {
                best_e = te;
                best_b_ud = t_bud;
                best_b_uu = t_buu;
                best_c_en = t_cen;
            }
        }
        ctx.cfg.jastrow_b_ud = best_b_ud;
        ctx.cfg.jastrow_b_uu = best_b_uu;
        ctx.cfg.jastrow_c_en = best_c_en;
    }

    cfg_io->jastrow_b_ud = ctx.cfg.jastrow_b_ud;
    cfg_io->jastrow_b_uu = ctx.cfg.jastrow_b_uu;
    cfg_io->jastrow_c_en = ctx.cfg.jastrow_c_en;
    gdft_arena_free(mark);
    gdft_mol_free(&mol);
    if (err)
        return -1;
    if (res)
        return gdft_qmc_vmc(job, cfg_io, n_up, n_dn, c_up, c_dn, res);
    return 0;
}

/* Stochastic comb resampling keeping population fixed at nw with zero dynamic allocation. */
static void comb_resample(int nw, int ne, size_t st_stride, const double *weights, double w_tot,
    const double *pos_src, const double *eloc_src, const double *st_src,
    double *pos_dst, double *eloc_dst, double *st_dst, gdft_rng *master_rng) {
    const double u0 = gdft_rng_u01(master_rng);
    const double step = w_tot / (double)nw;
    double cum = weights[0];
    int src = 0;
    const size_t stride = (size_t)(3 * ne);
    for (int m = 0; m < nw; m++) {
        const double target = ((double)m + u0) * step;
        while (src < nw - 1 && cum < target) {
            src++;
            cum += weights[src];
        }
        memcpy(pos_dst + (size_t)m * stride, pos_src + (size_t)src * stride, stride * sizeof(double));
        memcpy(st_dst + (size_t)m * st_stride, st_src + (size_t)src * st_stride, st_stride * sizeof(double));
        eloc_dst[m] = eloc_src[src];
    }
}

int gdft_qmc_dmc(const gdft_job *job, const gdft_qmc_cfg *cfg_in, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res) {
    GDFT_SPAN_FN("qmc");
    if (!res)
        return -1;
    gdft_mol mol;
    const gdft_mark mark = gdft_arena_mark();
    qmc_ctx ctx;
    if (setup_ctx(job, cfg_in, n_up, n_dn, c_up, c_dn, &mol, &ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int nw = ctx.cfg.n_walkers;
    const int ne = ctx.n_elec;
    const int nb = ctx.cfg.n_blocks;
    const int ns_blk = ctx.cfg.n_steps_block;
    const int n_eq = ctx.cfg.n_equil_blocks;
    const double dt = ctx.cfg.dmc_dt;
    const double e_cut = fmax(ctx.cfg.dmc_ecut_min, ctx.cfg.dmc_ecut_scale / sqrt(dt));
    const int nthr = qmc_nthreads(job);
    const size_t st_stride = wstate_doubles(&ctx);
    const int bmax = nw < _QMC_WBLK ? nw : _QMC_WBLK;

    qmc_ws *ws_arr = gdft_take((size_t)nthr * sizeof(qmc_ws));
    qmc_bws *bws_arr = gdft_take((size_t)nthr * sizeof(qmc_bws));
    double *pos_a = gdft_take((size_t)(nw * 3 * ne) * sizeof(double));
    double *pos_b = gdft_take((size_t)(nw * 3 * ne) * sizeof(double));
    double *st_a = gdft_take((size_t)nw * st_stride * sizeof(double));
    double *st_b = gdft_take((size_t)nw * st_stride * sizeof(double));
    double *eloc_a = gdft_take((size_t)nw * sizeof(double));
    double *eloc_b = gdft_take((size_t)nw * sizeof(double));
    double *dt_eff_arr = gdft_take((size_t)nw * sizeof(double));
    double *weights = gdft_take((size_t)nw * sizeof(double));
    int *w_acc = gdft_take((size_t)nw * sizeof(int));
    gdft_rng *w_rng = gdft_take((size_t)nw * sizeof(gdft_rng));
    double *blk_e = gdft_take((size_t)nb * sizeof(double));
    if (!ws_arr || !bws_arr || !pos_a || !pos_b || !st_a || !st_b || !eloc_a || !eloc_b
        || !dt_eff_arr || !weights || !w_acc || !w_rng || !blk_e) {
        gdft_arena_free(mark);
        gdft_mol_free(&mol);
        return -1;
    }
    int alloc_err = 0;
    for (int t = 0; t < nthr; t++) {
        ws_alloc(&ws_arr[t], &ctx);
        if (bws_alloc(&bws_arr[t], &ctx, bmax) != 0)
            alloc_err = 1;
    }
    if (alloc_err) {
        gdft_arena_free(mark);
        gdft_mol_free(&mol);
        return -1;
    }
    gdft_rng master_rng;
    gdft_rng_seed_stream(&master_rng, ctx.cfg.seed, 0ULL);

    gdft_blas_clamp_enter(ctx.bl);
    _Atomic int err = 0;
    const int n_chunks = (nw + bmax - 1) / bmax;
    const int eq_vmc = (n_eq > 0 ? n_eq : 4) * ns_blk;
#pragma omp parallel for schedule(static) num_threads(nthr)
    for (int ch = 0; ch < n_chunks; ch++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const int w0 = ch * bmax;
        const int nw_c = (w0 + bmax < nw) ? bmax : (nw - w0);
        qmc_ws *ws = &ws_arr[tid];
        qmc_bws *bws = &bws_arr[tid];
        for (int k = 0; k < nw_c; k++) {
            const int w = w0 + k;
            double *pos = pos_a + (size_t)w * (size_t)(3 * ne);
            gdft_rng_seed_stream(&w_rng[w], ctx.cfg.seed, (uint64_t)(w + 1));
            if (init_walker_pos(&ctx, ws, &w_rng[w], pos) != 0
                || wstate_init_one(&ctx, bws, pos, st_a + (size_t)w * st_stride) != 0) {
                atomic_store_explicit(&err, 1, memory_order_relaxed);
            }
            weights[w] = 1.0;
        }
        if (atomic_load_explicit(&err, memory_order_relaxed))
            continue;
        for (int s = 0; s < eq_vmc; s++) {
            if (qmc_sweep_batch(&ctx, bws, nw_c, &w_rng[w0], pos_a + (size_t)w0 * (size_t)(3 * ne),
                st_a + (size_t)w0 * st_stride, ctx.cfg.vmc_step, 0,
                (s == eq_vmc - 1) ? &eloc_a[w0] : NULL, NULL, NULL) != 0) {
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                break;
            }
            if (((s + 1) % _QMC_REINV_STRIDE) == 0) {
                for (int k = 0; k < nw_c; k++) {
                    if (wstate_reinv_one(&ctx, bws, st_a + (size_t)(w0 + k) * st_stride) != 0)
                        atomic_store_explicit(&err, 1, memory_order_relaxed);
                }
            }
        }
    }

    double e_ref = 0.0;
    if (!err) {
        for (int w = 0; w < nw; w++)
            e_ref += eloc_a[w];
        e_ref /= (double)nw;
    }
    double e_trial = e_ref;
    double esum_tot = 0.0, e2sum_tot = 0.0;
    int64_t acc_tot = 0;
    const int tot_blocks = n_eq + nb;
    int64_t step_idx = 0;

    for (int b = 0; b < tot_blocks && !err; b++) {
        double blk_num = 0.0, blk_den = 0.0;
        for (int s = 0; s < ns_blk && !err; s++) {
            step_idx++;
            const int do_reinv = ((step_idx % _QMC_REINV_STRIDE) == 0);
#pragma omp parallel for schedule(static) num_threads(nthr)
            for (int ch = 0; ch < n_chunks; ch++) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                const int w0 = ch * bmax;
                const int nw_c = (w0 + bmax < nw) ? bmax : (nw - w0);
                qmc_bws *bws = &bws_arr[tid];
                if (qmc_sweep_batch(&ctx, bws, nw_c, &w_rng[w0], pos_a + (size_t)w0 * (size_t)(3 * ne),
                    st_a + (size_t)w0 * st_stride, dt, 1, &eloc_b[w0], &w_acc[w0], &dt_eff_arr[w0]) != 0) {
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                    continue;
                }
                for (int k = 0; k < nw_c; k++) {
                    const int w = w0 + k;
                    const double de_old = clamp_val(eloc_a[w] - e_trial, -e_cut, e_cut);
                    const double de_new = clamp_val(eloc_b[w] - e_trial, -e_cut, e_cut);
                    const double expo = clamp_val(-0.5 * dt_eff_arr[w] * (de_old + de_new),
                        -ctx.cfg.dmc_exp_clamp, ctx.cfg.dmc_exp_clamp);
                    weights[w] = exp(expo);
                    eloc_a[w] = eloc_b[w];
                    if (do_reinv && wstate_reinv_one(&ctx, bws, st_a + (size_t)w * st_stride) != 0)
                        atomic_store_explicit(&err, 1, memory_order_relaxed);
                }
            }
            if (err)
                break;

            double w_tot = 0.0, step_num = 0.0;
            for (int w = 0; w < nw; w++) {
                const double ww = weights[w];
                const double ew = eloc_a[w];
                w_tot += ww;
                step_num += ww * ew;
                if (b >= n_eq) {
                    esum_tot += ew;
                    e2sum_tot += ew * ew;
                    acc_tot += (int64_t)w_acc[w];
                }
            }
            const double e_step = step_num / w_tot;
            blk_num += step_num;
            blk_den += w_tot;
            e_ref = (1.0 - ctx.cfg.dmc_et_damp) * e_ref + ctx.cfg.dmc_et_damp * e_step;
            e_trial = e_ref - (ctx.cfg.dmc_et_damp / dt) * log(w_tot / (double)nw);

            comb_resample(nw, ne, st_stride, weights, w_tot, pos_a, eloc_a, st_a,
                pos_b, eloc_b, st_b, &master_rng);
            double *tp = pos_a; pos_a = pos_b; pos_b = tp;
            double *ts = st_a; st_a = st_b; st_b = ts;
            double *te = eloc_a; eloc_a = eloc_b; eloc_b = te;
        }
        if (b >= n_eq && blk_den > 0.0)
            blk_e[b - n_eq] = blk_num / blk_den;
    }
    gdft_blas_clamp_leave(ctx.bl);

    if (!err) {
        const int n_samp = nw * nb * ns_blk;
        const double acc_rate = (double)acc_tot / (double)((int64_t)n_samp * (int64_t)ne);
        fill_res_stats(blk_e, nb, esum_tot, e2sum_tot, n_samp, acc_rate, e_trial, &ctx.cfg, res);
    }
    gdft_arena_free(mark);
    gdft_mol_free(&mol);
    return err ? -1 : 0;
}
