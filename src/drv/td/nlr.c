/* Native C11 float64 quadratic and cubic optical response (beta, gamma, TPA, ORD, ECD, MCD). */
#include "../../../include/gdft/gdft_nlr.h"
#include "../../../include/gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_la.h"
#include "../../../include/gdft/gdft_scf.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_xc.h"
#include "td.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const int _ROW = 101;
static const int _NT = 111;
static const int _TR = 112;
static const double _NLR_SQRT2 = 1.41421356237309504880168872420969808;

typedef struct {
    gdft_job sjob;
    gdft_mol m;
    gdft_grid grid;
    gdft_wfn w;
    td_op op;
    gdft_nlr_cfg cfg;
    int has_grid;
    int has_op;
    int nth;
    int64_t n;
    int64_t nmo;
    int64_t o;
    int64_t v;
    int64_t ov;
} nlr_ctx;

typedef struct {
    nlr_ctx *ctx;
    double omega;
    double damping;
    int antisym;
} nlr_mv_ctx;

typedef struct {
    double *x;    /* (o, v) */
    double *y;    /* (o, v) */
    double *u_p;  /* (o, v) symmetric part (X + Y) / 2 */
    double *u_m;  /* (o, v) antisymmetric part (X - Y) / 2 */
    double *f_oo; /* (o, o) first-order Fock oo block */
    double *f_vv; /* (v, v) first-order Fock vv block */
    double *f_ov; /* (o, v) first-order Fock ov block (optional) */
    double *d_sym;/* (n, n) symmetric spin-summed AO density */
    double *rho;  /* (nc, np) grid density fields (optional, DFT only) */
} nlr_pert;

void gdft_nlr_cfg_init(gdft_nlr_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->resp_tol = 1e-10;
    cfg->resp_max_iter = 64;
    cfg->resp_subspace = 32;
    cfg->n_states = 8;
    cfg->damping = 0.0;
    cfg->gauge = GDFT_NLR_MODVEL;
    cfg->res_slop = 10.0;
    cfg->diag_flr = 1e-12;
    cfg->dir_flr = 1e-12;
    cfg->rank_flr = 1e-12;
    cfg->xc_fd_step = 1e-5;
    cfg->mcd_deg_cut = 1e-6;
    cfg->op_cap = GDFT_NLR_OPCAP;
    cfg->tk_blk = GDFT_NLR_TK_BLK;
    cfg->xc_blk = GDFT_NLR_XC_BLK;
    cfg->freq_cut = GDFT_NLR_FREQ_CUT;
    cfg->freq_eq = GDFT_NLR_FREQ_EQ;
    cfg->use_origin = 0;
    cfg->nthreads = 0;
}

static void nlr_cfg_resolve(const gdft_nlr_cfg *in, const gdft_job *job, gdft_nlr_cfg *out) {
    gdft_nlr_cfg_init(out);
    if (in)
        *out = *in;
    if (out->resp_tol <= 0.0)
        out->resp_tol = 1e-10;
    if (out->resp_max_iter <= 0)
        out->resp_max_iter = 64;
    if (out->resp_subspace <= 0)
        out->resp_subspace = 32;
    if (out->n_states <= 0)
        out->n_states = 8;
    if (out->damping < 0.0)
        out->damping = 0.0;
    if (out->res_slop < 1.0)
        out->res_slop = 10.0;
    if (out->diag_flr <= 0.0)
        out->diag_flr = 1e-12;
    if (out->dir_flr <= 0.0)
        out->dir_flr = 1e-12;
    if (out->rank_flr <= 0.0)
        out->rank_flr = 1e-12;
    if (out->xc_fd_step <= 0.0)
        out->xc_fd_step = 1e-5;
    if (out->mcd_deg_cut <= 0.0)
        out->mcd_deg_cut = 1e-6;
    if (out->op_cap <= 0)
        out->op_cap = GDFT_NLR_OPCAP;
    if (out->tk_blk <= 0)
        out->tk_blk = GDFT_NLR_TK_BLK;
    if (out->xc_blk <= 0)
        out->xc_blk = GDFT_NLR_XC_BLK;
    if (out->freq_cut <= 0.0)
        out->freq_cut = GDFT_NLR_FREQ_CUT;
    if (out->freq_eq <= 0.0)
        out->freq_eq = GDFT_NLR_FREQ_EQ;
    if (out->nthreads <= 0)
        out->nthreads = (job && job->nthreads > 0) ? job->nthreads : 1;
}

static void nlr_ctx_free(nlr_ctx *ctx) {
    if (!ctx)
        return;
    if (ctx->has_op)
        td_op_free(&ctx->op);
    gdft_wfn_free(&ctx->w, &ctx->sjob);
    if (ctx->has_grid)
        gdft_grid_free(&ctx->grid);
    gdft_mol_free(&ctx->m);
    memset(ctx, 0, sizeof(*ctx));
}

static int nlr_ctx_init(nlr_ctx *ctx, const gdft_job *job, const gdft_nlr_cfg *cfg_in) {
    memset(ctx, 0, sizeof(*ctx));
    if (!job || !job->func || !job->bl || !job->ci || job->unres || job->rohf || job->smult > 1)
        return -1;
    nlr_cfg_resolve(cfg_in, job, &ctx->cfg);
    ctx->sjob = *job;
    ctx->sjob.cosx = 0;
    ctx->sjob.nthreads = ctx->cfg.nthreads;
    ctx->nth = ctx->cfg.nthreads;

    if (gdft_mol_init(&ctx->m, &ctx->sjob) != 0) {
        nlr_ctx_free(ctx);
        return -1;
    }
    if (ctx->sjob.func->is_dft) {
        gdft_grid_init_job(&ctx->grid, &ctx->m, &ctx->sjob, 1, ctx->nth);
        ctx->has_grid = 1;
    }
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    if (gdft_scf_run(&ctx->w, &ctx->sjob, &ctx->m, ctx->has_grid ? &ctx->grid : NULL, NULL, 1, &scf_res, &mark) != 0
        || scf_res.scf_unconv) {
        nlr_ctx_free(ctx);
        return -1;
    }
    if (ctx->w.dfb && ctx->w.df.pack != 0) {
        gdft_func pk_func = *ctx->sjob.func;
        gdft_job pk_job = ctx->sjob;
        pk_func.hyb_x = 1.0;
        pk_job.func = &pk_func;
        gdft_dfit_free(&ctx->w.df);
        ctx->w.dfb = gdft_dfit_init(&ctx->w.df, &pk_job, &ctx->m, ctx->w.schwarz, NULL);
        if (!ctx->w.dfb) {
            nlr_ctx_free(ctx);
            return -1;
        }
    }
    ctx->n = ctx->w.n;
    ctx->nmo = ctx->w.nmo;
    ctx->o = ctx->m.nocc;
    ctx->v = ctx->nmo - ctx->o;
    ctx->ov = ctx->o * ctx->v;
    if (ctx->o <= 0 || ctx->v <= 0) {
        nlr_ctx_free(ctx);
        return -1;
    }
    if (td_op_init(&ctx->op, &ctx->w, &ctx->sjob, &ctx->m, ctx->has_grid ? &ctx->grid : NULL, ctx->cfg.op_cap, 0) != 0) {
        nlr_ctx_free(ctx);
        return -1;
    }
    ctx->has_op = 1;
    if (ctx->w.dfb && ctx->w.df.pack && (ctx->op.hyb != 0.0 || ctx->op.hyb_lr != 0.0)) {
        nlr_ctx_free(ctx);
        return -1;
    }
    return 0;
}

static void nlr_gauge_origin(const nlr_ctx *ctx, double orig[3]) {
    if (ctx->cfg.use_origin) {
        orig[0] = ctx->cfg.origin[0];
        orig[1] = ctx->cfg.origin[1];
        orig[2] = ctx->cfg.origin[2];
        return;
    }
    double zsum = 0.0;
    orig[0] = orig[1] = orig[2] = 0.0;
    for (int a = 0; a < ctx->m.natm; a++) {
        const double z = ctx->m.zval[a];
        zsum += z;
        orig[0] += z * ctx->m.xyz_d[3 * a + 0];
        orig[1] += z * ctx->m.xyz_d[3 * a + 1];
        orig[2] += z * ctx->m.xyz_d[3 * a + 2];
    }
    if (zsum > 0.0) {
        orig[0] /= zsum;
        orig[1] /= zsum;
        orig[2] /= zsum;
    }
}

/* Fill arena-allocated 1e AO integral tensor (comp, n, n) with libcint origin at orig. */
static double *nlr_int1e_ao(const nlr_ctx *ctx, int64_t fn, int comp, const double orig[3]) {
    if (!fn)
        return NULL;
    const gdft_mol *m = &ctx->m;
    const int64_t n = ctx->n;
    const int64_t len = (int64_t)comp * n * n;
    double *out = gdft_take_zeros((size_t)len * sizeof(double));
    if (!out)
        return NULL;
    const gdft_mark emk = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    if (!env) {
        gdft_arena_free(emk);
        return NULL;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = orig[0];
    env[2] = orig[1];
    env[3] = orig[2];
    const int64_t shs[2] = { 0, m->nbas };
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, env);
    gdft_int_mat(fn, 0, wsize, out, m->ao_offs, shs, shs, 0, comp, n, n, m->atm, m->natm, m->bas, m->nbas, env,
        ctx->nth);
    gdft_arena_free(emk);
    return out;
}

/* Transform AO matrix a_ao (n, n) to MO blocks oo (o, o), vv (v, v), ov (o, v); any output may be NULL. */
static int nlr_ao_mo(const nlr_ctx *ctx, const double *a_ao, int trans, double *oo, double *vv, double *ov) {
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v;
    const int ta = trans ? _TR : _NT;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * (o > v ? o : v)) * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mk);
        return -1;
    }
    if (oo) {
        bl->dgemm(_ROW, ta, _NT, n, o, n, 1.0, a_ao, n, ctx->op.occ, o, 0.0, tmp, o);
        bl->dgemm(_ROW, _TR, _NT, o, o, n, 1.0, ctx->op.occ, o, tmp, o, 0.0, oo, o);
    }
    if (vv || ov) {
        bl->dgemm(_ROW, ta, _NT, n, v, n, 1.0, a_ao, n, ctx->op.virt, v, 0.0, tmp, v);
        if (vv)
            bl->dgemm(_ROW, _TR, _NT, v, v, n, 1.0, ctx->op.virt, v, tmp, v, 0.0, vv, v);
        if (ov)
            bl->dgemm(_ROW, _TR, _NT, o, v, n, 1.0, ctx->op.occ, o, tmp, v, 0.0, ov, v);
    }
    gdft_arena_free(mk);
    return 0;
}

static int nlr_has_ex(const nlr_ctx *ctx) {
    return ctx->op.hyb != 0.0 || (ctx->op.hyb_lr != 0.0 && ctx->w.df_lr.store != NULL);
}

/* Apply (A - B) to cnt vectors x (cnt, ov) -> out (cnt, ov). */
static int nlr_apply_amb(nlr_ctx *ctx, int64_t cnt, const double *x, double *out) {
    const int64_t ov = ctx->ov;
    if (!nlr_has_ex(ctx)) {
        for (int64_t c = 0; c < cnt; c++) {
            const double *xc = x + c * ov;
            double *oc = out + c * ov;
            for (int64_t k = 0; k < ov; k++)
                oc[k] = ctx->op.gaps[k] * xc[k];
        }
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *dummy = gdft_take((size_t)(cnt * ov) * sizeof(double));
    if (!dummy) {
        gdft_arena_free(mk);
        return -1;
    }
    const int rc = td_apply(&ctx->op, cnt, x, 0, 1, dummy, out);
    gdft_arena_free(mk);
    return rc;
}

static int nlr_mv_static_apb(void *vctx, int64_t nvec, const double *x, double *ax) {
    nlr_mv_ctx *mc = (nlr_mv_ctx *)vctx;
    return td_apply(&mc->ctx->op, nvec, x, 0, 1, ax, NULL);
}

static int nlr_mv_static_amb(void *vctx, int64_t nvec, const double *x, double *ax) {
    nlr_mv_ctx *mc = (nlr_mv_ctx *)vctx;
    return nlr_apply_amb(mc->ctx, nvec, x, ax);
}

/* Coupled 2*ov real symmetric operator: [A+B, -w I; -w I, A-B] [u+; u-]. */
static int nlr_mv_dyn(void *vctx, int64_t nvec, const double *x, double *ax) {
    nlr_mv_ctx *mc = (nlr_mv_ctx *)vctx;
    nlr_ctx *ctx = mc->ctx;
    const int64_t ov = ctx->ov, dim = 2 * ov;
    const double w = mc->omega;
    const gdft_mark mk = gdft_arena_mark();
    double *up = gdft_take((size_t)(nvec * ov) * sizeof(double));
    double *um = gdft_take((size_t)(nvec * ov) * sizeof(double));
    double *apb = gdft_take((size_t)(nvec * ov) * sizeof(double));
    double *amb = gdft_take((size_t)(nvec * ov) * sizeof(double));
    if (!up || !um || !apb || !amb) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t c = 0; c < nvec; c++) {
        memcpy(up + c * ov, x + c * dim, (size_t)ov * sizeof(double));
        memcpy(um + c * ov, x + c * dim + ov, (size_t)ov * sizeof(double));
    }
    int rc = td_apply(&ctx->op, nvec, up, 0, 1, apb, NULL);
    if (!rc)
        rc = nlr_apply_amb(ctx, nvec, um, amb);
    if (!rc) {
        for (int64_t c = 0; c < nvec; c++) {
            double *dst_p = ax + c * dim;
            double *dst_m = ax + c * dim + ov;
            const double *src_up = up + c * ov;
            const double *src_um = um + c * ov;
            const double *src_apb = apb + c * ov;
            const double *src_amb = amb + c * ov;
            for (int64_t k = 0; k < ov; k++) {
                dst_p[k] = src_apb[k] - w * src_um[k];
                dst_m[k] = src_amb[k] - w * src_up[k];
            }
        }
    }
    gdft_arena_free(mk);
    return rc;
}

/* Coupled 4*ov real operator for complex damped response with w_c = omega + i * gamma. */
static int nlr_mv_damped(void *vctx, int64_t nvec, const double *x, double *ax) {
    nlr_mv_ctx *mc = (nlr_mv_ctx *)vctx;
    nlr_ctx *ctx = mc->ctx;
    const int64_t ov = ctx->ov, dim = 4 * ov;
    const double w = mc->omega, g = mc->damping;
    const gdft_mark mk = gdft_arena_mark();
    double *up = gdft_take((size_t)(2 * nvec * ov) * sizeof(double));
    double *um = gdft_take((size_t)(2 * nvec * ov) * sizeof(double));
    double *apb = gdft_take((size_t)(2 * nvec * ov) * sizeof(double));
    double *amb = gdft_take((size_t)(2 * nvec * ov) * sizeof(double));
    if (!up || !um || !apb || !amb) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t c = 0; c < nvec; c++) {
        memcpy(up + (2 * c + 0) * ov, x + c * dim + 0 * ov, (size_t)ov * sizeof(double));
        memcpy(um + (2 * c + 0) * ov, x + c * dim + 1 * ov, (size_t)ov * sizeof(double));
        memcpy(up + (2 * c + 1) * ov, x + c * dim + 2 * ov, (size_t)ov * sizeof(double));
        memcpy(um + (2 * c + 1) * ov, x + c * dim + 3 * ov, (size_t)ov * sizeof(double));
    }
    int rc = td_apply(&ctx->op, 2 * nvec, up, 0, 1, apb, NULL);
    if (!rc)
        rc = nlr_apply_amb(ctx, 2 * nvec, um, amb);
    if (!rc) {
        for (int64_t c = 0; c < nvec; c++) {
            const double *ru_p = up + (2 * c + 0) * ov, *iu_p = up + (2 * c + 1) * ov;
            const double *ru_m = um + (2 * c + 0) * ov, *iu_m = um + (2 * c + 1) * ov;
            const double *r_apb = apb + (2 * c + 0) * ov, *i_apb = apb + (2 * c + 1) * ov;
            const double *r_amb = amb + (2 * c + 0) * ov, *i_amb = amb + (2 * c + 1) * ov;
            double *out_rp = ax + c * dim + 0 * ov;
            double *out_rm = ax + c * dim + 1 * ov;
            double *out_ip = ax + c * dim + 2 * ov;
            double *out_im = ax + c * dim + 3 * ov;
            for (int64_t k = 0; k < ov; k++) {
                out_rp[k] = r_apb[k] - w * ru_m[k] + g * iu_m[k];
                out_rm[k] = r_amb[k] - w * ru_p[k] + g * iu_p[k];
                out_ip[k] = i_apb[k] - w * iu_m[k] - g * ru_m[k];
                out_im[k] = i_amb[k] - w * iu_p[k] - g * ru_p[k];
            }
        }
    }
    gdft_arena_free(mk);
    return rc;
}

static void nlr_krylov_cfg(const nlr_ctx *ctx, int symmetric, int64_t dim, gdft_krylov_lin_cfg *lcfg) {
    memset(lcfg, 0, sizeof(*lcfg));
    lcfg->maxit = ctx->cfg.resp_max_iter;
    const int64_t cap = (int64_t)ctx->cfg.resp_subspace * 4;
    lcfg->maxsub = cap < dim ? cap : dim;
    if (lcfg->maxsub < 8)
        lcfg->maxsub = dim < 8 ? dim : 8;
    lcfg->tol = ctx->cfg.resp_tol > 1e-13 ? (ctx->cfg.resp_tol * 1e-3) : ctx->cfg.resp_tol;
    if (lcfg->tol < 1e-13)
        lcfg->tol = 1e-13;
    lcfg->res_slop = ctx->cfg.res_slop;
    lcfg->diag_flr = ctx->cfg.diag_flr;
    lcfg->dir_flr = ctx->cfg.dir_flr;
    lcfg->rank_flr = ctx->cfg.rank_flr;
    lcfg->symmetric = symmetric;
    lcfg->nthreads = ctx->nth;
}

/* Matrix-free Hartree/RPA operator: [(gaps - w^2 / gaps) + 4 K_J] x (no XC grid sweep). */
static int nlr_mv_coul_only(void *vctx, int64_t nvec, const double *x, double *ax) {
    nlr_mv_ctx *mc = (nlr_mv_ctx *)vctx;
    nlr_ctx *ctx = mc->ctx;
    td_op *op = &ctx->op;
    const gdft_blas *bl = ctx->sjob.bl;
    const gdft_wfn *w = &ctx->w;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v;
    const double w2 = mc->omega * mc->omega, flr = ctx->cfg.diag_flr;
    const double *gaps = op->gaps;
    const gdft_mark mk = gdft_arena_mark();
    double *mo_tmp = gdft_take((size_t)(n * o) * sizeof(double));
    double *coul_ov = gdft_take((size_t)(op->cap * dim) * sizeof(double));
    if (!mo_tmp || !coul_ov) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t first = 0; first < nvec; first += op->cap) {
        const int64_t len = nvec - first < op->cap ? nvec - first : op->cap;
        const double *xc = x + first * dim;
        bl->dgemm(_ROW, _NT, _TR, len * o, n, v, 1.0, xc, v, op->virt, v, 0.0, op->left, n);
        for (int64_t c = 0; c < len; c++) {
            bl->dgemm(_ROW, _NT, _NT, n, n, o, 1.0, op->occ, o, op->left + c * o * n, n, 0.0, op->tmp, n);
            double *restrict sc = op->sym + c * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    sc[a * n + b] = 0.5 * (op->tmp[a * n + b] + op->tmp[b * n + a]);
        }
        if (!w->dfb) {
            double *jk = gdft_take((size_t)(3 * len * nn) * sizeof(double));
            if (!jk) {
                gdft_arena_free(mk);
                return -1;
            }
            ctx->sjob.ref->resp(w->ref, op->sym, op->sym, op->sym, len, 0, jk);
            memcpy(op->coul, jk, (size_t)(len * nn) * sizeof(double));
        } else {
            gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, op->sym, len, NULL, op->coul, op->nthreads);
            if (w->solv && gdft_solv_resp(w->solv, op->m, len, op->sym, op->coul, op->noneq && !op->static_resp)) {
                gdft_arena_free(mk);
                return -1;
            }
        }
        for (int64_t c = 0; c < len; c++) {
            bl->dgemm(_ROW, _NT, _NT, n, o, n, 1.0, op->coul + c * nn, n, op->occ, o, 0.0, mo_tmp, o);
            bl->dgemm(_ROW, _TR, _NT, o, v, n, 1.0, mo_tmp, o, op->virt, v, 0.0, coul_ov + c * dim, v);
        }
        for (int64_t c = 0; c < len; c++) {
            const double *xin = xc + c * dim;
            const double *jov = coul_ov + c * dim;
            double *out = ax + (first + c) * dim;
            for (int64_t k = 0; k < dim; k++) {
                const double g = gaps[k];
                const double d = (w2 != 0.0 && fabs(g) > flr) ? (g - w2 / g) : g;
                out[k] = d * xin[k] + 4.0 * jov[k];
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Solve m x m dense linear system A * X = B (A is m x m row-major, B is nrhs x m row-major) with partial pivoting. */
static int nlr_lu_solve(int64_t m, int64_t nrhs, double *a, double *b) {
    for (int64_t k = 0; k < m; k++) {
        int64_t piv = k;
        double best = fabs(a[k * m + k]);
        for (int64_t i = k + 1; i < m; i++) {
            const double v = fabs(a[i * m + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best < 1e-15)
            return -1;
        if (piv != k) {
            for (int64_t j = k; j < m; j++) {
                const double t = a[k * m + j];
                a[k * m + j] = a[piv * m + j];
                a[piv * m + j] = t;
            }
            for (int64_t r = 0; r < nrhs; r++) {
                const double t = b[r * m + k];
                b[r * m + k] = b[r * m + piv];
                b[r * m + piv] = t;
            }
        }
        const double inv = 1.0 / a[k * m + k];
        for (int64_t i = k + 1; i < m; i++) {
            const double fac = a[i * m + k] * inv;
            if (fac == 0.0)
                continue;
            for (int64_t j = k + 1; j < m; j++)
                a[i * m + j] -= fac * a[k * m + j];
            for (int64_t r = 0; r < nrhs; r++)
                b[r * m + i] -= fac * b[r * m + k];
        }
    }
    for (int64_t k = m - 1; k >= 0; k--) {
        const double inv = 1.0 / a[k * m + k];
        for (int64_t r = 0; r < nrhs; r++) {
            double s = b[r * m + k];
            for (int64_t j = k + 1; j < m; j++)
                s -= a[k * m + j] * b[r * m + j];
            b[r * m + k] = s * inv;
        }
    }
    return 0;
}

/* Precondition nact_f residuals r_act via matrix-free Hartree/RPA inner Krylov (D(w) + 4 K_J) z = r. */
static void nlr_precond_rpa(nlr_ctx *ctx, double omega, int64_t nact_f, const double *diag_f,
    const double *r_act, gdft_krylov_recycle *coul_rec, double *z_act) {
    const int64_t ov = ctx->ov;
    nlr_mv_ctx mc = { ctx, omega, 0.0, 0 };
    gdft_krylov_lin_cfg pcfg;
    memset(&pcfg, 0, sizeof(pcfg));
    pcfg.maxit = 5;
    pcfg.maxsub = 32 < ov ? 32 : ov;
    if (pcfg.maxsub < 4)
        pcfg.maxsub = ov < 4 ? ov : 4;
    pcfg.tol = 2e-2;
    pcfg.res_slop = 1e12;
    pcfg.diag_flr = ctx->cfg.diag_flr;
    pcfg.dir_flr = ctx->cfg.dir_flr;
    pcfg.rank_flr = ctx->cfg.rank_flr;
    pcfg.symmetric = 1;
    pcfg.nthreads = ctx->nth;
    const int rc = gdft_krylov_lin(ctx->sjob.bl, ov, nact_f, nlr_mv_coul_only, &mc, diag_f, r_act, &pcfg,
        coul_rec, z_act, NULL, NULL);
    int ok = (rc == 0);
    if (ok) {
        for (int64_t k = 0; k < nact_f * ov; k++) {
            if (!isfinite(z_act[k])) {
                ok = 0;
                break;
            }
        }
    }
    if (!ok) {
        const double flr = ctx->cfg.diag_flr;
        for (int64_t c = 0; c < nact_f; c++) {
            for (int64_t k = 0; k < ov; k++) {
                const double d = diag_f[k];
                z_act[c * ov + k] = fabs(d) > flr ? r_act[c * ov + k] / d : r_act[c * ov + k];
            }
        }
    }
}

/* Seed orthonormal S0-scaled subspace (v_bas, w_bas, z_bas, g_ab, g_d) from rec or (seed_v, seed_w). */
static int64_t nlr_seed_pure_subspace(const gdft_blas *bl, int64_t ov, int64_t cap, double dir_flr,
    const double *scl0, const double *inv_g2, const gdft_krylov_recycle *rec, int64_t nseed,
    const double *seed_v, const double *seed_w, double *v_bas, double *w_bas, double *z_bas,
    double *g_ab, double *g_d, double *h_red) {
    int64_t m = 0;
    if (rec && rec->size > 0 && rec->size < cap && rec->basis && rec->prod && rec->red) {
        m = rec->size;
        memcpy(v_bas, rec->basis, (size_t)(m * ov) * sizeof(double));
        memcpy(w_bas, rec->prod, (size_t)(m * ov) * sizeof(double));
        for (int64_t i = 0; i < m; i++) {
            const double *vi = v_bas + i * ov;
            double *zi = z_bas + i * ov;
            for (int64_t k = 0; k < ov; k++)
                zi[k] = vi[k] * inv_g2[k];
            memcpy(g_ab + i * cap, rec->red + i * m, (size_t)m * sizeof(double));
        }
        bl->dgemm(_ROW, _NT, _TR, m, m, ov, 1.0, v_bas, ov, z_bas, ov, 0.0, h_red, m);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                g_d[i * cap + j] = 0.5 * (h_red[i * m + j] + h_red[j * m + i]);
        return m;
    }
    for (int64_t s = 0; s < nseed && m < cap; s++) {
        double *vs = v_bas + m * ov, *ws = w_bas + m * ov;
        for (int64_t k = 0; k < ov; k++) {
            vs[k] = seed_v[s * ov + k] * scl0[k];
            ws[k] = seed_w[s * ov + k] / scl0[k];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t j = 0; j < m; j++) {
                const double *vj = v_bas + j * ov, *wj = w_bas + j * ov;
                double dot = 0.0;
                for (int64_t k = 0; k < ov; k++)
                    dot += vj[k] * vs[k];
                for (int64_t k = 0; k < ov; k++) {
                    vs[k] -= dot * vj[k];
                    ws[k] -= dot * wj[k];
                }
            }
        }
        double n2 = 0.0;
        for (int64_t k = 0; k < ov; k++)
            n2 += vs[k] * vs[k];
        const double nrm = sqrt(n2);
        if (nrm > dir_flr) {
            const double inv = 1.0 / nrm;
            double *zs = z_bas + m * ov;
            for (int64_t k = 0; k < ov; k++) {
                vs[k] *= inv;
                ws[k] *= inv;
                zs[k] = vs[k] * inv_g2[k];
            }
            m++;
        }
    }
    if (m > 0) {
        bl->dgemm(_ROW, _NT, _TR, m, m, ov, 1.0, v_bas, ov, w_bas, ov, 0.0, h_red, m);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                g_ab[i * cap + j] = h_red[i * m + j];
        bl->dgemm(_ROW, _NT, _TR, m, m, ov, 1.0, v_bas, ov, z_bas, ov, 0.0, h_red, m);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                g_d[i * cap + j] = 0.5 * (h_red[i * m + j] + h_red[j * m + i]);
    }
    return m;
}

/* Update projected Gram matrices g_ab = V^T W (exact unsymmetrized) and g_d = V^T Z for got new basis vectors. */
static void nlr_pure_update_gram(const gdft_blas *bl, int64_t ov, int64_t cap, int64_t m, int64_t got,
    const double *v_bas, const double *w_bas, const double *z_bas, double *blk_g, double *g_ab, double *g_d) {
    const int64_t tot = m + got;
    bl->dgemm(_ROW, _NT, _TR, tot, got, ov, 1.0, v_bas, ov, w_bas + m * ov, ov, 0.0, blk_g, got);
    for (int64_t i = 0; i < tot; i++)
        for (int64_t j = 0; j < got; j++)
            g_ab[i * cap + (m + j)] = blk_g[i * got + j];
    if (m > 0) {
        bl->dgemm(_ROW, _NT, _TR, got, m, ov, 1.0, v_bas + m * ov, ov, w_bas, ov, 0.0, blk_g, m);
        for (int64_t j = 0; j < got; j++)
            for (int64_t i = 0; i < m; i++)
                g_ab[(m + j) * cap + i] = blk_g[j * m + i];
    }
    bl->dgemm(_ROW, _NT, _TR, tot, got, ov, 1.0, v_bas, ov, z_bas + m * ov, ov, 0.0, blk_g, got);
    for (int64_t i = 0; i < tot; i++)
        for (int64_t j = 0; j < got; j++) {
            const double val = blk_g[i * got + j];
            g_d[i * cap + (m + j)] = val;
            if (i < m)
                g_d[(m + j) * cap + i] = val;
        }
}

/* Unified Hartree/RPA-preconditioned shared-operator multi-frequency Krylov solver for pure DFT.
 * Works in S = sqrt(gaps) scaled coordinates so S^-1 (A+B) S^-1 has unit orbital-gap diagonal.
 * Solves [(A + B) - freqs[f]^2 * D^-1] u_p[f] = rhs_f[f] for all f = 0..nfreq-1 simultaneously. */
static int nlr_solve_pure_multi(nlr_ctx *ctx, int nfreq, const double *freqs, const int64_t *nrhs_f,
    const double *const *rhs_f, gdft_krylov_recycle *rec, int64_t nseed, const double *seed_v,
    const double *seed_w, double **u_p_out) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t ov = ctx->ov;
    const double flr = ctx->cfg.diag_flr;
    const double *gaps = ctx->op.gaps;
    gdft_krylov_lin_cfg lcfg;
    nlr_krylov_cfg(ctx, 1, ov, &lcfg);
    int64_t tot_rhs = 0;
    for (int f = 0; f < nfreq; f++)
        tot_rhs += nrhs_f[f];
    int64_t cap = lcfg.maxsub + nseed + tot_rhs * 4;
    if (cap > ov)
        cap = ov;
    if (cap < 8)
        cap = ov < 8 ? ov : 8;
    const int64_t max_batch = ctx->cfg.op_cap > 0 ? ctx->cfg.op_cap : 16;
    const int64_t crec_cap = ov < 32 ? ov : 32;

    const gdft_mark mk = gdft_arena_mark();
    double *scl0 = gdft_take((size_t)ov * sizeof(double));
    double *inv_g2 = gdft_take((size_t)ov * sizeof(double));
    double *b_scl = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    double *v_bas = gdft_take((size_t)(cap * ov) * sizeof(double));
    double *w_bas = gdft_take((size_t)(cap * ov) * sizeof(double));
    double *z_bas = gdft_take((size_t)(cap * ov) * sizeof(double));
    double *g_ab = gdft_take_zeros((size_t)(cap * cap) * sizeof(double));
    double *g_d = gdft_take_zeros((size_t)(cap * cap) * sizeof(double));
    double *h_red = gdft_take((size_t)(cap * cap) * sizeof(double));
    double *blk_g = gdft_take((size_t)(cap * max_batch) * sizeof(double));
    double *c_all = gdft_take_zeros((size_t)(tot_rhs * cap) * sizeof(double));
    double *r_all = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    double *diag_all = gdft_take((size_t)(nfreq * ov) * sizeof(double));
    double *scl_rat = gdft_take((size_t)(nfreq * ov) * sizeof(double));
    double *rhs_nrm = gdft_take((size_t)tot_rhs * sizeof(double));
    double *cand = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    double *dirs = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    double *x_mv = gdft_take((size_t)(max_batch * ov) * sizeof(double));
    double *r_act = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    double *z_act = gdft_take((size_t)(tot_rhs * ov) * sizeof(double));
    gdft_krylov_recycle *crec = gdft_take_zeros((size_t)nfreq * sizeof(gdft_krylov_recycle));
    double *crec_b = gdft_take((size_t)((int64_t)nfreq * crec_cap * ov) * sizeof(double));
    double *crec_p = gdft_take((size_t)((int64_t)nfreq * crec_cap * ov) * sizeof(double));
    double *crec_r = gdft_take((size_t)((int64_t)nfreq * crec_cap * crec_cap) * sizeof(double));
    if (!scl0 || !inv_g2 || !b_scl || !v_bas || !w_bas || !z_bas || !g_ab || !g_d || !h_red || !blk_g || !c_all
        || !r_all || !diag_all || !scl_rat || !rhs_nrm || !cand || !dirs || !x_mv || !r_act || !z_act || !crec
        || !crec_b || !crec_p || !crec_r) {
        gdft_arena_free(mk);
        return -1;
    }

    for (int64_t k = 0; k < ov; k++) {
        const double ag = fabs(gaps[k]);
        const double sg = ag > flr ? ag : flr;
        scl0[k] = sqrt(sg);
        inv_g2[k] = ag > flr ? (1.0 / (gaps[k] * sg)) : 0.0;
    }

    int64_t roff = 0;
    for (int f = 0; f < nfreq; f++) {
        crec[f].cap = crec_cap;
        crec[f].basis = crec_b + (int64_t)f * crec_cap * ov;
        crec[f].prod = crec_p + (int64_t)f * crec_cap * ov;
        crec[f].red = crec_r + (int64_t)f * crec_cap * crec_cap;
        const double w2 = freqs[f] * freqs[f];
        double *df = diag_all + (int64_t)f * ov, *sr = scl_rat + (int64_t)f * ov;
        for (int64_t k = 0; k < ov; k++) {
            const double g = gaps[k];
            const double d = (w2 != 0.0 && fabs(g) > flr) ? (g - w2 / g) : g;
            df[k] = d;
            const double ad = fabs(d);
            sr[k] = scl0[k] / sqrt(ad > flr ? ad : flr);
        }
        for (int64_t c = 0; c < nrhs_f[f]; c++) {
            const double *bc = rhs_f[f] + c * ov;
            double *bs = b_scl + (roff + c) * ov;
            double n2 = 0.0;
            for (int64_t k = 0; k < ov; k++) {
                bs[k] = bc[k] / scl0[k];
                const double t = bs[k] * sr[k];
                n2 += t * t;
            }
            rhs_nrm[roff + c] = 1.0 + sqrt(n2);
            memcpy(r_all + (roff + c) * ov, bs, (size_t)ov * sizeof(double));
        }
        roff += nrhs_f[f];
    }

    int64_t m = nlr_seed_pure_subspace(bl, ov, cap, lcfg.dir_flr, scl0, inv_g2, rec, nseed, seed_v, seed_w,
        v_bas, w_bas, z_bas, g_ab, g_d, h_red);

    int status = 0, stag = 0;
    double best_res = 1e30;
    for (int it = 0; it <= lcfg.maxit && !status; it++) {
        if (m > 0) {
            roff = 0;
            for (int f = 0; f < nfreq; f++) {
                const int64_t nf = nrhs_f[f];
                const double w2 = freqs[f] * freqs[f];
                double *cf = c_all + roff * cap;
                for (int64_t i = 0; i < m; i++)
                    for (int64_t j = 0; j < m; j++)
                        h_red[i * m + j] = g_ab[i * cap + j] - w2 * g_d[i * cap + j];
                const double *bf = b_scl + roff * ov;
                bl->dgemm(_ROW, _NT, _TR, nf, m, ov, 1.0, bf, ov, v_bas, ov, 0.0, cf, m);
                if (nlr_lu_solve(m, nf, h_red, cf) != 0) {
                    status = -1;
                    break;
                }
                double *rf = r_all + roff * ov;
                memcpy(rf, bf, (size_t)(nf * ov) * sizeof(double));
                bl->dgemm(_ROW, _NT, _NT, nf, ov, m, -1.0, cf, m, w_bas, ov, 1.0, rf, ov);
                if (w2 != 0.0)
                    bl->dgemm(_ROW, _NT, _NT, nf, ov, m, w2, cf, m, z_bas, ov, 1.0, rf, ov);
                roff += nf;
            }
            if (status)
                break;
        }
        if (it == lcfg.maxit)
            break;

        int64_t ncand = 0;
        double max_rel = 0.0;
        roff = 0;
        for (int f = 0; f < nfreq; f++) {
            const int64_t nf = nrhs_f[f];
            const double *sr = scl_rat + (int64_t)f * ov, *df = diag_all + (int64_t)f * ov;
            int64_t nact_f = 0;
            for (int64_t c = 0; c < nf; c++) {
                const double *rc_v = r_all + (roff + c) * ov;
                double n2 = 0.0;
                for (int64_t k = 0; k < ov; k++) {
                    const double t = rc_v[k] * sr[k];
                    n2 += t * t;
                }
                const double rk = sqrt(n2);
                const double rel = rk / rhs_nrm[roff + c];
                if (rel > max_rel)
                    max_rel = rel;
                if (rk <= lcfg.tol * rhs_nrm[roff + c])
                    continue;
                const double inv = 1.0 / rk;
                double *dst = r_act + nact_f * ov;
                for (int64_t k = 0; k < ov; k++)
                    dst[k] = rc_v[k] * scl0[k] * inv;
                nact_f++;
            }
            if (nact_f > 0) {
                nlr_precond_rpa(ctx, freqs[f], nact_f, df, r_act, &crec[f], z_act);
                for (int64_t c = 0; c < nact_f && ncand < max_batch; c++) {
                    double *dst = cand + ncand * ov;
                    const double *src = z_act + c * ov;
                    for (int64_t k = 0; k < ov; k++)
                        dst[k] = src[k] * scl0[k];
                    ncand++;
                }
            }
            roff += nf;
        }
        if (ncand == 0)
            break;
        if (max_rel < best_res * 0.99) {
            best_res = max_rel;
            stag = 0;
        } else if (max_rel <= lcfg.res_slop * lcfg.tol && ++stag >= 3) {
            break;
        }
        int64_t got = 0;
        status = gdft_krylov_orth(bl, ncand, m, ov, lcfg.dir_flr, lcfg.rank_flr, cand, v_bas, dirs, &got);
        if (status || got == 0)
            break;
        if (m + got > cap)
            got = cap - m;
        if (got <= 0)
            break;
        memcpy(v_bas + m * ov, dirs, (size_t)(got * ov) * sizeof(double));
        for (int64_t c = 0; c < got; c++) {
            const double *vc = dirs + c * ov;
            double *xc = x_mv + c * ov;
            for (int64_t k = 0; k < ov; k++)
                xc[k] = vc[k] / scl0[k];
        }
        status = td_apply(&ctx->op, got, x_mv, 0, 1, w_bas + m * ov, NULL);
        if (status)
            break;
        for (int64_t c = 0; c < got; c++) {
            const double *vc = v_bas + (m + c) * ov;
            double *wc = w_bas + (m + c) * ov, *zc = z_bas + (m + c) * ov;
            for (int64_t k = 0; k < ov; k++) {
                wc[k] /= scl0[k];
                zc[k] = vc[k] * inv_g2[k];
            }
        }
        nlr_pure_update_gram(bl, ov, cap, m, got, v_bas, w_bas, z_bas, blk_g, g_ab, g_d);
        m += got;
    }

    if (!status && m > 0) {
        roff = 0;
        for (int f = 0; f < nfreq; f++) {
            const int64_t nf = nrhs_f[f];
            const double *sr = scl_rat + (int64_t)f * ov, *cf = c_all + roff * cap;
            bl->dgemm(_ROW, _NT, _NT, nf, ov, m, 1.0, cf, m, v_bas, ov, 0.0, u_p_out[f], ov);
            for (int64_t c = 0; c < nf; c++) {
                double *uc = u_p_out[f] + c * ov;
                for (int64_t k = 0; k < ov; k++)
                    uc[k] /= scl0[k];
                const double *rc_v = r_all + (roff + c) * ov;
                double n2 = 0.0;
                for (int64_t k = 0; k < ov; k++) {
                    const double t = rc_v[k] * sr[k];
                    n2 += t * t;
                }
                if (sqrt(n2) > lcfg.res_slop * lcfg.tol * rhs_nrm[roff + c])
                    status = -1;
            }
            roff += nf;
        }
        if (!status && rec && rec->basis && rec->prod && rec->red && rec->cap > 0) {
            const int64_t keep = m < rec->cap ? m : rec->cap;
            memcpy(rec->basis, v_bas, (size_t)(keep * ov) * sizeof(double));
            memcpy(rec->prod, w_bas, (size_t)(keep * ov) * sizeof(double));
            for (int64_t i = 0; i < keep; i++)
                memcpy(rec->red + i * keep, g_ab + i * cap, (size_t)keep * sizeof(double));
            rec->size = keep;
        }
    } else if (!status) {
        for (int f = 0; f < nfreq; f++)
            memset(u_p_out[f], 0, (size_t)(nrhs_f[f] * ov) * sizeof(double));
    }
    gdft_arena_free(mk);
    return status;
}

/* Solve TD-CPHF for nrhs perturbations h_ov (nrhs, ov) at frequency omega.
 * antisym == 0: real symmetric operator (RHS = (-h_ov, 0)).
 * antisym == 1: real antisymmetric operator (RHS = (0, -h_ov)).
 * Writes u_p (nrhs, ov) and u_m (nrhs, ov). */
static int nlr_solve_tdcphf(nlr_ctx *ctx, int64_t nrhs, const double *h_ov, double omega, int antisym,
    gdft_krylov_recycle *rec, double *u_p, double *u_m) {
    GDFT_SPAN_FN("excited");
    const int64_t ov = ctx->ov;
    const double gamma = ctx->cfg.damping;
    const gdft_mark mk = gdft_arena_mark();
    ctx->op.static_resp = (omega == 0.0 && gamma == 0.0) ? 1 : 0;

    if (omega == 0.0 && gamma == 0.0) {
        double *rhs = gdft_take((size_t)(nrhs * ov) * sizeof(double));
        if (!rhs) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t k = 0; k < nrhs * ov; k++)
            rhs[k] = -h_ov[k];
        if (antisym) {
            memset(u_p, 0, (size_t)(nrhs * ov) * sizeof(double));
            if (!nlr_has_ex(ctx)) {
                for (int64_t c = 0; c < nrhs; c++)
                    for (int64_t k = 0; k < ov; k++) {
                        const double d = ctx->op.gaps[k];
                        u_m[c * ov + k] = fabs(d) > ctx->cfg.diag_flr ? rhs[c * ov + k] / d : 0.0;
                    }
                gdft_arena_free(mk);
                return 0;
            }
            nlr_mv_ctx mc = { ctx, 0.0, 0.0, 1 };
            gdft_krylov_lin_cfg lcfg;
            nlr_krylov_cfg(ctx, 1, ov, &lcfg);
            const int rc = gdft_krylov_lin(ctx->sjob.bl, ov, nrhs, nlr_mv_static_amb, &mc, ctx->op.gaps, rhs, &lcfg,
                rec, u_m, NULL, NULL);
            gdft_arena_free(mk);
            return rc;
        }
        memset(u_m, 0, (size_t)(nrhs * ov) * sizeof(double));
        if (!nlr_has_ex(ctx)) {
            const double f0 = 0.0;
            const double *r0 = rhs;
            double *u0 = u_p;
            const int rc = nlr_solve_pure_multi(ctx, 1, &f0, &nrhs, &r0, rec, 0, NULL, NULL, &u0);
            gdft_arena_free(mk);
            return rc;
        }
        nlr_mv_ctx mc = { ctx, 0.0, 0.0, 0 };
        gdft_krylov_lin_cfg lcfg;
        nlr_krylov_cfg(ctx, 1, ov, &lcfg);
        const int rc = gdft_krylov_lin(ctx->sjob.bl, ov, nrhs, nlr_mv_static_apb, &mc, ctx->op.gaps, rhs, &lcfg,
            rec, u_p, NULL, NULL);
        gdft_arena_free(mk);
        return rc;
    }

    if (gamma == 0.0) {
        if (!nlr_has_ex(ctx)) {
            double *rhs = gdft_take((size_t)(nrhs * ov) * sizeof(double));
            double *diag = gdft_take((size_t)ov * sizeof(double));
            if (!rhs || !diag) {
                gdft_arena_free(mk);
                return -1;
            }
            const double w2 = omega * omega, flr = ctx->cfg.diag_flr;
            const double *gaps = ctx->op.gaps;
            for (int64_t k = 0; k < ov; k++) {
                const double g = gaps[k];
                diag[k] = fabs(g) > flr ? (g - w2 / g) : g;
            }
            for (int64_t c = 0; c < nrhs; c++) {
                for (int64_t k = 0; k < ov; k++) {
                    const double h = h_ov[c * ov + k], g = gaps[k];
                    rhs[c * ov + k] = antisym ? (fabs(g) > flr ? (-omega * h / g) : 0.0) : -h;
                }
            }
            const double *r0 = rhs;
            double *u0 = u_p;
            const int rc = nlr_solve_pure_multi(ctx, 1, &omega, &nrhs, &r0, rec, 0, NULL, NULL, &u0);
            if (!rc) {
                for (int64_t c = 0; c < nrhs; c++) {
                    for (int64_t k = 0; k < ov; k++) {
                        const double g = gaps[k];
                        const double num = omega * u_p[c * ov + k] - (antisym ? h_ov[c * ov + k] : 0.0);
                        u_m[c * ov + k] = fabs(g) > flr ? num / g : 0.0;
                    }
                }
            }
            gdft_arena_free(mk);
            return rc;
        }
        const int64_t dim = 2 * ov;
        double *rhs = gdft_take_zeros((size_t)(nrhs * dim) * sizeof(double));
        double *sol = gdft_take_zeros((size_t)(nrhs * dim) * sizeof(double));
        double *diag = gdft_take((size_t)dim * sizeof(double));
        if (!rhs || !sol || !diag) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t k = 0; k < ov; k++)
            diag[k] = diag[ov + k] = ctx->op.gaps[k];
        for (int64_t c = 0; c < nrhs; c++) {
            double *dst = rhs + c * dim + (antisym ? ov : 0);
            for (int64_t k = 0; k < ov; k++)
                dst[k] = -h_ov[c * ov + k];
        }
        nlr_mv_ctx mc = { ctx, omega, 0.0, antisym };
        gdft_krylov_lin_cfg lcfg;
        nlr_krylov_cfg(ctx, 1, dim, &lcfg);
        const int rc = gdft_krylov_lin(ctx->sjob.bl, dim, nrhs, nlr_mv_dyn, &mc, diag, rhs, &lcfg, rec, sol, NULL,
            NULL);
        if (!rc) {
            for (int64_t c = 0; c < nrhs; c++) {
                memcpy(u_p + c * ov, sol + c * dim, (size_t)ov * sizeof(double));
                memcpy(u_m + c * ov, sol + c * dim + ov, (size_t)ov * sizeof(double));
            }
        }
        gdft_arena_free(mk);
        return rc;
    }

    const int64_t dim = 4 * ov;
    double *rhs = gdft_take_zeros((size_t)(nrhs * dim) * sizeof(double));
    double *sol = gdft_take_zeros((size_t)(nrhs * dim) * sizeof(double));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    if (!rhs || !sol || !diag) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t k = 0; k < ov; k++)
        diag[k] = diag[ov + k] = diag[2 * ov + k] = diag[3 * ov + k] = ctx->op.gaps[k];
    for (int64_t c = 0; c < nrhs; c++) {
        double *dst = rhs + c * dim + (antisym ? ov : 0);
        for (int64_t k = 0; k < ov; k++)
            dst[k] = -h_ov[c * ov + k];
    }
    nlr_mv_ctx mc = { ctx, omega, gamma, antisym };
    gdft_krylov_lin_cfg lcfg;
    nlr_krylov_cfg(ctx, 0, dim, &lcfg);
    const int rc = gdft_krylov_lin(ctx->sjob.bl, dim, nrhs, nlr_mv_damped, &mc, diag, rhs, &lcfg, NULL, sol, NULL,
        NULL);
    if (!rc) {
        for (int64_t c = 0; c < nrhs; c++) {
            memcpy(u_p + c * ov, sol + c * dim, (size_t)ov * sizeof(double));
            memcpy(u_m + c * ov, sol + c * dim + ov, (size_t)ov * sizeof(double));
        }
    }
    gdft_arena_free(mk);
    return rc;
}

/* Build symmetric spin-summed AO density D_sym = 2 (C_o U_+ C_v^T + C_v U_+^T C_o^T). */
static int nlr_dens_sym_ov(const nlr_ctx *ctx, const double *u_p, double *d_sym) {
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v;
    const gdft_mark mk = gdft_arena_mark();
    double *uv = gdft_take((size_t)(o * n) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * n) * sizeof(double));
    if (!uv || !tmp) {
        gdft_arena_free(mk);
        return -1;
    }
    bl->dgemm(_ROW, _NT, _TR, o, n, v, 1.0, u_p, v, ctx->op.virt, v, 0.0, uv, n);
    bl->dgemm(_ROW, _NT, _NT, n, n, o, 1.0, ctx->op.occ, o, uv, n, 0.0, tmp, n);
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            d_sym[a * n + b] = 2.0 * (tmp[a * n + b] + tmp[b * n + a]);
    gdft_arena_free(mk);
    return 0;
}

/* Build batched AO Fock responses G[D_c] for cnt ov perturbations (x_all, y_all, d_sym_all). */
static int nlr_fock_ov_ao_batch(nlr_ctx *ctx, int64_t cnt, const double *x_all, const double *y_all,
    const double *d_sym_all, double *g_ao_all) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = ctx->sjob.bl;
    const gdft_wfn *w = &ctx->w;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n;
    const int with_k = nlr_has_ex(ctx);
    const int with_xc = ctx->sjob.func->is_dft;
    const gdft_mark mk = gdft_arena_mark();
    memset(g_ao_all, 0, (size_t)(cnt * nn) * sizeof(double));

    if (!w->dfb) {
        double *jk = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *dm = gdft_take((size_t)(2 * nn) * sizeof(double));
        double *tmp = gdft_take((size_t)(o * n) * sizeof(double));
        if (!jk || !dm || !tmp) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t c = 0; c < cnt; c++) {
            const double *x = x_all + c * ov, *y = y_all + c * ov, *ds = d_sym_all + c * nn;
            double *g_ao = g_ao_all + c * nn;
            bl->dgemm(_ROW, _NT, _TR, o, n, v, 1.0, y, v, ctx->op.virt, v, 0.0, tmp, n);
            bl->dgemm(_ROW, _NT, _NT, n, n, o, 2.0, ctx->op.occ, o, tmp, n, 0.0, dm, n);
            bl->dgemm(_ROW, _NT, _TR, o, n, v, 1.0, x, v, ctx->op.virt, v, 0.0, tmp, n);
            bl->dgemm(_ROW, _TR, _TR, n, n, o, 2.0, tmp, n, ctx->op.occ, o, 1.0, dm, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    dm[nn + i * n + j] = dm[j * n + i];
            ctx->sjob.ref->resp(w->ref, ds, dm, dm + nn, 1, with_k, jk);
            for (int64_t e = 0; e < nn; e++)
                g_ao[e] = jk[e] - (with_k ? 0.5 * ctx->op.hyb * jk[nn + e] : 0.0);
        }
    } else {
        gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, d_sym_all, cnt, NULL, g_ao_all, ctx->nth);
        if (w->solv && gdft_solv_resp(w->solv, &ctx->m, cnt, d_sym_all, g_ao_all, 0) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        if (with_k) {
            double *rx = gdft_take((size_t)(2 * cnt * n * o) * sizeof(double));
            double *kx = gdft_take((size_t)(2 * cnt * nn) * sizeof(double));
            if (!rx || !kx) {
                gdft_arena_free(mk);
                return -1;
            }
            for (int64_t c = 0; c < cnt; c++) {
                bl->dgemm(_ROW, _NT, _TR, n, o, v, 1.0, ctx->op.virt, v, y_all + c * ov, v, 0.0,
                    rx + (2 * c) * n * o, o);
                bl->dgemm(_ROW, _NT, _TR, n, o, v, 1.0, ctx->op.virt, v, x_all + c * ov, v, 0.0,
                    rx + (2 * c + 1) * n * o, o);
            }
            const int nfac = (ctx->op.hyb_lr != 0.0 && w->df_lr.store != NULL) ? 2 : 1;
            for (int fi = 0; fi < nfac; fi++) {
                const gdft_df_store *facs = fi == 0 ? w->dfb : w->df_lr.store;
                const int64_t nfit = fi == 0 ? w->df.nfit : w->df_lr.nfit;
                const double cx = fi == 0 ? ctx->op.hyb : ctx->op.hyb_lr;
                if (cx == 0.0 || !facs)
                    continue;
                if (gdft_df_tk_store(bl, facs, nfit, n, ctx->op.occ, o, rx, 2 * cnt, ctx->cfg.tk_blk, kx, ctx->nth) != 0) {
                    gdft_arena_free(mk);
                    return -1;
                }
                for (int64_t c = 0; c < cnt; c++) {
                    double *g_ao = g_ao_all + c * nn;
                    const double *ky = kx + (2 * c) * nn;
                    const double *kxv = kx + (2 * c + 1) * nn;
                    for (int64_t i = 0; i < n; i++)
                        for (int64_t j = 0; j < n; j++)
                            g_ao[i * n + j] -= cx * (ky[i * n + j] + kxv[j * n + i]);
                }
            }
        }
    }
    if (with_xc) {
        double *xc_ao = gdft_take((size_t)(cnt * nn) * sizeof(double));
        if (!xc_ao
            || gdft_xc_resp_ao(&ctx->m.xc_basis, &ctx->grid.xc_grid, bl, ctx->sjob.func->level, 1, cnt, d_sym_all,
                   ctx->op.map[0], ctx->nth, cnt, xc_ao)
                != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t e = 0; e < cnt * nn; e++)
            g_ao_all[e] += 0.5 * xc_ao[e];
    }
    gdft_arena_free(mk);
    return 0;
}

/* Build batched AO Fock responses G[D_sym] for cnt general symmetric AO densities. */
static int nlr_fock_sym_ao_batch(nlr_ctx *ctx, int64_t cnt, const double *d_sym_all, const double *p_oo_all,
    const double *p_vv_all, const double *u_ov_all, double *g_ao_all) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = ctx->sjob.bl;
    const gdft_wfn *w = &ctx->w;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n;
    const int with_k = nlr_has_ex(ctx);
    const int with_xc = ctx->sjob.func->is_dft;
    const gdft_mark mk = gdft_arena_mark();
    memset(g_ao_all, 0, (size_t)(cnt * nn) * sizeof(double));

    if (!w->dfb) {
        double *jk = gdft_take((size_t)(3 * nn) * sizeof(double));
        if (!jk) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t c = 0; c < cnt; c++) {
            const double *ds = d_sym_all + c * nn;
            double *g_ao = g_ao_all + c * nn;
            ctx->sjob.ref->resp(w->ref, ds, ds, ds, 1, with_k, jk);
            for (int64_t e = 0; e < nn; e++)
                g_ao[e] = jk[e] - (with_k ? 0.5 * ctx->op.hyb * jk[nn + e] : 0.0);
        }
    } else {
        gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, d_sym_all, cnt, NULL, g_ao_all, ctx->nth);
        if (w->solv && gdft_solv_resp(w->solv, &ctx->m, cnt, d_sym_all, g_ao_all, 0) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        if (with_k) {
            const int64_t kmax = o > v ? o : v;
            double *rmat = gdft_take((size_t)(cnt * n * kmax) * sizeof(double));
            double *ktmp = gdft_take((size_t)(cnt * nn) * sizeof(double));
            if (!rmat || !ktmp) {
                gdft_arena_free(mk);
                return -1;
            }
            const int nfac = (ctx->op.hyb_lr != 0.0 && w->df_lr.store != NULL) ? 2 : 1;
            for (int fi = 0; fi < nfac; fi++) {
                const gdft_df_store *facs = fi == 0 ? w->dfb : w->df_lr.store;
                const int64_t nfit = fi == 0 ? w->df.nfit : w->df_lr.nfit;
                const double cx = fi == 0 ? ctx->op.hyb : ctx->op.hyb_lr;
                if (cx == 0.0 || !facs)
                    continue;
                if (p_oo_all) {
                    for (int64_t c = 0; c < cnt; c++)
                        bl->dgemm(_ROW, _NT, _TR, n, o, o, 1.0, ctx->op.occ, o, p_oo_all + c * o * o, o, 0.0,
                            rmat + c * n * o, o);
                    if (gdft_df_tk_store(bl, facs, nfit, n, ctx->op.occ, o, rmat, cnt, ctx->cfg.tk_blk, ktmp, ctx->nth) != 0) {
                        gdft_arena_free(mk);
                        return -1;
                    }
                    for (int64_t e = 0; e < cnt * nn; e++)
                        g_ao_all[e] -= cx * ktmp[e];
                }
                if (p_vv_all) {
                    for (int64_t c = 0; c < cnt; c++)
                        bl->dgemm(_ROW, _NT, _TR, n, v, v, 1.0, ctx->op.virt, v, p_vv_all + c * v * v, v, 0.0,
                            rmat + c * n * v, v);
                    if (gdft_df_tk_store(bl, facs, nfit, n, ctx->op.virt, v, rmat, cnt, ctx->cfg.tk_blk, ktmp, ctx->nth) != 0) {
                        gdft_arena_free(mk);
                        return -1;
                    }
                    for (int64_t e = 0; e < cnt * nn; e++)
                        g_ao_all[e] -= cx * ktmp[e];
                }
                if (u_ov_all) {
                    for (int64_t c = 0; c < cnt; c++)
                        bl->dgemm(_ROW, _NT, _TR, n, o, v, 1.0, ctx->op.virt, v, u_ov_all + c * ov, v, 0.0,
                            rmat + c * n * o, o);
                    if (gdft_df_tk_store(bl, facs, nfit, n, ctx->op.occ, o, rmat, cnt, ctx->cfg.tk_blk, ktmp, ctx->nth) != 0) {
                        gdft_arena_free(mk);
                        return -1;
                    }
                    for (int64_t c = 0; c < cnt; c++) {
                        double *g_ao = g_ao_all + c * nn;
                        const double *kc = ktmp + c * nn;
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                g_ao[i * n + j] -= cx * (kc[i * n + j] + kc[j * n + i]);
                    }
                }
            }
        }
    }
    if (with_xc) {
        double *xc_ao = gdft_take((size_t)(cnt * nn) * sizeof(double));
        if (!xc_ao
            || gdft_xc_resp_ao(&ctx->m.xc_basis, &ctx->grid.xc_grid, bl, ctx->sjob.func->level, 1, cnt, d_sym_all,
                   ctx->op.map[0], ctx->nth, cnt, xc_ao)
                != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t e = 0; e < cnt * nn; e++)
            g_ao_all[e] += 0.5 * xc_ao[e];
    }
    gdft_arena_free(mk);
    return 0;
}

/* Evaluate grid fields (nc, np) for a spin-summed symmetric AO density matrix d_sym (n, n). */
static int nlr_xc_grid_dens(const nlr_ctx *ctx, const double *d_sym, double *fields) {
    return gdft_xc_dens(&ctx->m.xc_basis, &ctx->grid.xc_grid, ctx->sjob.bl, 1, ctx->sjob.func->level, d_sym, ctx->nth,
        fields);
}

/* Contract 2nd XC kernel with spin-resolved density/gradient/tau perturbation and accumulate into pot (nc, np). */
static void nlr_xc_accum(const td_kern *kern, const double *ground, const double *in_rho, const double *in_grad,
    const double *in_tau, int is_mgga, int64_t nc, int64_t np, double wt, int nth, double *vpot, double *vec,
    double *pot) {
    if (nc > 1) {
        gdft_xc_rvec(kern->h0, kern->rr, kern->rs, kern->ss, ground, 2, 1, np, 1.0, in_rho, in_grad, nth, vpot, vec);
        if (is_mgga) {
            static const int SYM_T[2][2] = { { 0, 1 }, { 1, 2 } };
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t p = 0; p < np; p++) {
                const double ra = in_rho[p], rb = in_rho[np + p];
                const double ta = in_tau[p], tb = in_tau[np + p];
                double ds0 = 0.0, ds1 = 0.0, ds2 = 0.0;
                for (int x = 0; x < 3; x++) {
                    const double ga = ground[x * np + p], gb = ground[(3 + x) * np + p];
                    const double dga = in_grad[x * np + p], dgb = in_grad[(3 + x) * np + p];
                    ds0 += 2.0 * ga * dga;
                    ds1 += ga * dgb + gb * dga;
                    ds2 += 2.0 * gb * dgb;
                }
                double vp_sum = vpot[p] + vpot[np + p];
                double vg_sum[3] = { vec[p] + vec[3 * np + p], vec[np + p] + vec[4 * np + p],
                    vec[2 * np + p] + vec[5 * np + p] };
                double vt_sum = 0.0;
                for (int s = 0; s < 2; s++) {
                    vp_sum += kern->rt[(s * 2 + 0) * np + p] * ta + kern->rt[(s * 2 + 1) * np + p] * tb;
                    const double c_ss = kern->st[((2 * s) * 2 + 0) * np + p] * ta
                        + kern->st[((2 * s) * 2 + 1) * np + p] * tb;
                    const double c_ab = kern->st[(1 * 2 + 0) * np + p] * ta + kern->st[(1 * 2 + 1) * np + p] * tb;
                    for (int x = 0; x < 3; x++) {
                        const double gs = ground[(s * 3 + x) * np + p];
                        const double go = ground[((1 - s) * 3 + x) * np + p];
                        vg_sum[x] += 2.0 * c_ss * gs + c_ab * go;
                    }
                    vt_sum += kern->rt[(0 * 2 + s) * np + p] * ra + kern->rt[(1 * 2 + s) * np + p] * rb
                        + kern->st[(0 * 2 + s) * np + p] * ds0 + kern->st[(1 * 2 + s) * np + p] * ds1
                        + kern->st[(2 * 2 + s) * np + p] * ds2 + kern->tt[SYM_T[s][0] * np + p] * ta
                        + kern->tt[SYM_T[s][1] * np + p] * tb;
                }
                pot[p] += wt * vp_sum;
                for (int x = 0; x < 3; x++)
                    pot[(1 + x) * np + p] += wt * vg_sum[x];
                pot[4 * np + p] += wt * vt_sum;
            }
        } else {
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t p = 0; p < np; p++) {
                pot[p] += wt * (vpot[p] + vpot[np + p]);
                for (int x = 0; x < 3; x++)
                    pot[(1 + x) * np + p] += wt * (vec[x * np + p] + vec[(3 + x) * np + p]);
            }
        }
    } else {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t p = 0; p < np; p++) {
            const double v0 = (kern->rr[p] + kern->rr[np + p]) * in_rho[p]
                + (kern->rr[np + p] + kern->rr[2 * np + p]) * in_rho[np + p];
            pot[p] += wt * v0;
        }
    }
}

/* Evaluate 2nd-order XC potential fields pot (nc, np) = d/dh [f_xc(rho + h*fa) * fb]|_{h=0} for closed-shell spin-summed fa, fb. */
/* Evaluate 3rd XC derivative potentials f_xc^(3)[fa, fb_j] for n_fb perturbations reusing kern(rho +/- h*fa). */
static int nlr_xc3_batch(nlr_ctx *ctx, const double *fa, int n_fb, const double *const *fb_list, double *const *pots) {
    const td_op *op = &ctx->op;
    const int64_t np = op->np, nc = op->nc;
    const int is_mgga = nc == 5 && op->tau != NULL;
    const double step = ctx->cfg.xc_fd_step;
    const gdft_mark mk = gdft_arena_mark();
    const int64_t nbuf = (is_mgga ? 28 : 24) * np;
    double *buf = gdft_take((size_t)nbuf * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        return -1;
    }
    double *rho = buf;
    double *ground = rho + 2 * np;
    double *in_rho = ground + 6 * np;
    double *in_grad = in_rho + 2 * np;
    double *vpot = in_grad + 6 * np;
    double *vec = vpot + 2 * np;
    double *tau = is_mgga ? vec + 6 * np : NULL;
    double *in_tau = is_mgga ? tau + 2 * np : NULL;

    for (int j = 0; j < n_fb; j++)
        memset(pots[j], 0, (size_t)(nc * np) * sizeof(double));

    td_kern kern = { 0 };
    int status = 0;
    for (int dir = -1; dir <= 1 && !status; dir += 2) {
        const double h = (double)dir * step;
#pragma omp parallel for num_threads(ctx->nth) schedule(static)
        for (int64_t p = 0; p < np; p++) {
            const double dra = 0.5 * fa[p];
            for (int s = 0; s < 2; s++) {
                const double mv = op->rho[s * np + p] + h * dra;
                rho[s * np + p] = mv > 0.0 ? mv : 0.0;
                if (is_mgga) {
                    const double mt = op->tau[s * np + p] + h * 0.5 * fa[4 * np + p];
                    tau[s * np + p] = mt > 0.0 ? mt : 0.0;
                }
            }
            for (int x = 0; x < 3; x++) {
                const double dg = nc > 1 ? 0.5 * fa[(1 + x) * np + p] : 0.0;
                ground[x * np + p] = op->ground[x * np + p] + h * dg;
                ground[(3 + x) * np + p] = op->ground[(3 + x) * np + p] + h * dg;
            }
        }
        status = td_kern_make_mgga(&ctx->sjob.func->fxc, np, rho, ground, tau, ctx->nth, &kern);
        if (status)
            break;
        const double wt = (double)dir * 0.5 / (2.0 * step);
        for (int j = 0; j < n_fb; j++) {
            const double *fb = fb_list[j];
            for (int s = 0; s < 2; s++) {
                for (int64_t p = 0; p < np; p++) {
                    in_rho[s * np + p] = 0.5 * fb[p];
                    if (is_mgga)
                        in_tau[s * np + p] = 0.5 * fb[4 * np + p];
                }
                for (int x = 0; x < 3; x++)
                    for (int64_t p = 0; p < np; p++)
                        in_grad[(s * 3 + x) * np + p] = nc > 1 ? 0.5 * fb[(1 + x) * np + p] : 0.0;
            }
            nlr_xc_accum(&kern, ground, in_rho, in_grad, in_tau, is_mgga, nc, np, wt, ctx->nth, vpot, vec, pots[j]);
        }
    }
    td_kern_free(&kern);
    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Contract potential fields pot (nc, np) with total density fields fc (nc, np) over grid weights. */
static double nlr_xc_dot(const nlr_ctx *ctx, const double *pot, const double *fc) {
    const int64_t np = ctx->op.np, nc = ctx->op.nc;
    const double *wts = ctx->grid.xc_grid.wts;
    double sum = 0.0;
#pragma omp parallel for num_threads(ctx->nth) reduction(+ : sum) schedule(static)
    for (int64_t p = 0; p < np; p++) {
        double acc = pot[p] * fc[p];
        for (int64_t c = 1; c < nc; c++)
            acc += pot[c * np + p] * fc[c * np + p];
        sum += wts[p] * acc;
    }
    return sum;
}

/* Build full symmetric 6x6 table of 4th XC derivatives E_xc^(4)[a, b, c, d] reusing perturbed f_xc kernels. */
static int nlr_xc4_table(nlr_ctx *ctx, const nlr_pert p1[3], double xc4_tbl[6][6]) {
    static const int PAIR_A[6] = { 0, 0, 0, 1, 1, 2 };
    static const int PAIR_B[6] = { 0, 1, 2, 1, 2, 2 };
    const td_op *op = &ctx->op;
    const int64_t np = op->np, nc = op->nc;
    const int is_mgga = nc == 5 && op->tau != NULL;
    const double step = ctx->cfg.xc_fd_step;
    const double inv4s2 = 0.5 / (4.0 * step * step);
    const gdft_mark mk = gdft_arena_mark();
    const int64_t nbuf = (is_mgga ? 28 : 24) * np;
    double *buf = gdft_take((size_t)nbuf * sizeof(double));
    double *pot3 = gdft_take((size_t)(3 * 5 * np) * sizeof(double));
    double *in_r3 = gdft_take((size_t)(3 * 2 * np) * sizeof(double));
    double *in_g3 = gdft_take((size_t)(3 * 6 * np) * sizeof(double));
    double *in_t3 = is_mgga ? gdft_take((size_t)(3 * 2 * np) * sizeof(double)) : NULL;
    if (!buf || !pot3 || !in_r3 || !in_g3 || (is_mgga && !in_t3)) {
        gdft_arena_free(mk);
        return -1;
    }
    double *rho = buf;
    double *ground = rho + 2 * np;
    double *vpot = ground + 6 * np;
    double *vec = vpot + 2 * np;
    double *tau = is_mgga ? vec + 6 * np : NULL;

    for (int c = 0; c < 3; c++) {
        const double *fc = p1[c].rho;
        for (int s = 0; s < 2; s++) {
            for (int64_t p = 0; p < np; p++) {
                in_r3[(c * 2 + s) * np + p] = 0.5 * fc[p];
                if (is_mgga)
                    in_t3[(c * 2 + s) * np + p] = 0.5 * fc[4 * np + p];
            }
            for (int x = 0; x < 3; x++)
                for (int64_t p = 0; p < np; p++)
                    in_g3[(c * 6 + s * 3 + x) * np + p] = nc > 1 ? 0.5 * fc[(1 + x) * np + p] : 0.0;
        }
    }

    /* Precompute unperturbed ground-state f_xc dot products once for all diagonal (a == b) pairs. */
    double base_dot[3][3];
    memset(base_dot, 0, sizeof(base_dot));
    td_kern kern = { 0 };
    int status = td_kern_make_mgga(&ctx->sjob.func->fxc, np, op->rho, op->ground, op->tau, ctx->nth, &kern);
    if (!status) {
        for (int c = 0; c < 3; c++) {
            double *pc = pot3 + c * 5 * np;
            memset(pc, 0, (size_t)(nc * np) * sizeof(double));
            nlr_xc_accum(&kern, op->ground, in_r3 + c * 2 * np, in_g3 + c * 6 * np,
                is_mgga ? in_t3 + c * 2 * np : NULL, is_mgga, nc, np, 1.0, ctx->nth, vpot, vec, pc);
            for (int d = c; d < 3; d++)
                base_dot[c][d] = base_dot[d][c] = nlr_xc_dot(ctx, pc, p1[d].rho);
        }
    }

    for (int pab = 0; pab < 6 && !status; pab++) {
        const int a = PAIR_A[pab], b = PAIR_B[pab];
        const double *fa = p1[a].rho, *fb = p1[b].rho;
        memset(pot3, 0, (size_t)(3 * 5 * np) * sizeof(double));
        const int ncor = (a == b) ? 2 : 4;
        const int sa_tab[4] = { -1, 1, -1, 1 };
        const int sb_tab[4] = { -1, 1, 1, -1 };
        for (int ci = 0; ci < ncor && !status; ci++) {
            const double ha = (double)sa_tab[ci] * step;
            const double hb = (double)sb_tab[ci] * step;
#pragma omp parallel for num_threads(ctx->nth) schedule(static)
            for (int64_t p = 0; p < np; p++) {
                const double dr = 0.5 * (ha * fa[p] + hb * fb[p]);
                for (int s = 0; s < 2; s++) {
                    const double mv = op->rho[s * np + p] + dr;
                    rho[s * np + p] = mv > 0.0 ? mv : 0.0;
                    if (is_mgga) {
                        const double mt = op->tau[s * np + p] + 0.5 * (ha * fa[4 * np + p] + hb * fb[4 * np + p]);
                        tau[s * np + p] = mt > 0.0 ? mt : 0.0;
                    }
                }
                for (int x = 0; x < 3; x++) {
                    const double dg = nc > 1 ? 0.5 * (ha * fa[(1 + x) * np + p] + hb * fb[(1 + x) * np + p]) : 0.0;
                    ground[x * np + p] = op->ground[x * np + p] + dg;
                    ground[(3 + x) * np + p] = op->ground[(3 + x) * np + p] + dg;
                }
            }
            status = td_kern_make_mgga(&ctx->sjob.func->fxc, np, rho, ground, tau, ctx->nth, &kern);
            if (status)
                break;
            const double wt = (double)(sa_tab[ci] * sb_tab[ci]) * inv4s2;
            for (int c = 0; c < 3; c++) {
                nlr_xc_accum(&kern, ground, in_r3 + c * 2 * np, in_g3 + c * 6 * np,
                    is_mgga ? in_t3 + c * 2 * np : NULL, is_mgga, nc, np, wt, ctx->nth, vpot, vec, pot3 + c * 5 * np);
            }
        }
        if (!status) {
            for (int pcd = pab; pcd < 6; pcd++) {
                const int c = PAIR_A[pcd], d = PAIR_B[pcd];
                double v4 = nlr_xc_dot(ctx, pot3 + c * 5 * np, p1[d].rho);
                if (a == b)
                    v4 -= 2.0 * inv4s2 * base_dot[c][d];
                xc4_tbl[pab][pcd] = xc4_tbl[pcd][pab] = v4;
            }
        }
    }
    td_kern_free(&kern);
    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Prepare all 3 Cartesian electric-dipole first-order perturbations at frequency omega. */
/* Populate nf sets of Cartesian dipole responses p_list[f][0..2] with ONE batched nlr_fock_ov_ao_batch sweep. */
static int nlr_finish_dipole_batch(nlr_ctx *ctx, int nf, const double *r_oo, const double *r_vv, const double *r_ov,
    int need_fov, const double *const *up_list, const double *const *um_list, nlr_pert *const *p_list,
    double *const *alpha_list) {
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n, cnt = (int64_t)nf * 3;
    const int is_dft = ctx->sjob.func->is_dft;
    const gdft_mark tmk = gdft_arena_mark();
    double *x_all = gdft_take((size_t)(cnt * ov) * sizeof(double));
    double *y_all = gdft_take((size_t)(cnt * ov) * sizeof(double));
    double *d_all = gdft_take((size_t)(cnt * nn) * sizeof(double));
    double *g_all = gdft_take((size_t)(cnt * nn) * sizeof(double));
    if (!x_all || !y_all || !d_all || !g_all) {
        gdft_arena_free(tmk);
        return -1;
    }
    for (int f = 0; f < nf; f++) {
        const double *u_p_all = up_list[f], *u_m_all = um_list[f];
        nlr_pert *p = p_list[f];
        double *alpha_out = alpha_list ? alpha_list[f] : NULL;
        if (alpha_out) {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    double dot = 0.0;
                    const double *ra = r_ov + a * ov, *ub = u_p_all + b * ov;
                    for (int64_t k = 0; k < ov; k++)
                        dot += ra[k] * ub[k];
                    alpha_out[3 * a + b] = -4.0 * dot;
                }
            }
        }
        for (int a = 0; a < 3; a++) {
            const int64_t idx = (int64_t)f * 3 + a;
            const double *up = u_p_all + a * ov, *um = u_m_all + a * ov;
            memcpy(p[a].u_p, up, (size_t)ov * sizeof(double));
            memcpy(p[a].u_m, um, (size_t)ov * sizeof(double));
            for (int64_t k = 0; k < ov; k++) {
                p[a].x[k] = x_all[idx * ov + k] = up[k] + um[k];
                p[a].y[k] = y_all[idx * ov + k] = up[k] - um[k];
            }
            if (nlr_dens_sym_ov(ctx, p[a].u_p, p[a].d_sym) != 0) {
                gdft_arena_free(tmk);
                return -1;
            }
            memcpy(d_all + idx * nn, p[a].d_sym, (size_t)nn * sizeof(double));
        }
    }
    if (nlr_fock_ov_ao_batch(ctx, cnt, x_all, y_all, d_all, g_all) != 0) {
        gdft_arena_free(tmk);
        return -1;
    }
    for (int f = 0; f < nf; f++) {
        nlr_pert *p = p_list[f];
        for (int a = 0; a < 3; a++) {
            const int64_t idx = (int64_t)f * 3 + a;
            if (nlr_ao_mo(ctx, g_all + idx * nn, 0, p[a].f_oo, p[a].f_vv, need_fov ? p[a].f_ov : NULL) != 0) {
                gdft_arena_free(tmk);
                return -1;
            }
            for (int64_t k = 0; k < o * o; k++)
                p[a].f_oo[k] += r_oo[a * o * o + k];
            for (int64_t k = 0; k < v * v; k++)
                p[a].f_vv[k] += r_vv[a * v * v + k];
            if (need_fov && p[a].f_ov) {
                for (int64_t k = 0; k < ov; k++)
                    p[a].f_ov[k] += r_ov[a * ov + k];
            }
            if (is_dft && p[a].rho) {
                if (nlr_xc_grid_dens(ctx, p[a].d_sym, p[a].rho) != 0) {
                    gdft_arena_free(tmk);
                    return -1;
                }
            }
        }
    }
    gdft_arena_free(tmk);
    return 0;
}

static int nlr_prep_dipole_resp(nlr_ctx *ctx, const double *r_ao, const double *r_oo, const double *r_vv,
    const double *r_ov, double omega, int need_fov, gdft_krylov_recycle *rec, nlr_pert p[3], double alpha_out[9]) {
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n;
    const int is_dft = ctx->sjob.func->is_dft;
    const gdft_mark tmk = gdft_arena_mark();
    double *u_p_all = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *u_m_all = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *x_all = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *y_all = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *d_all = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *g_all = gdft_take((size_t)(3 * nn) * sizeof(double));
    if (!u_p_all || !u_m_all || !x_all || !y_all || !d_all || !g_all) {
        gdft_arena_free(tmk);
        return -1;
    }
    if (nlr_solve_tdcphf(ctx, 3, r_ov, omega, 0, rec, u_p_all, u_m_all) != 0) {
        gdft_arena_free(tmk);
        return -1;
    }
    if (alpha_out) {
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                double dot = 0.0;
                const double *ra = r_ov + a * ov;
                const double *ub = u_p_all + b * ov;
                for (int64_t k = 0; k < ov; k++)
                    dot += ra[k] * ub[k];
                alpha_out[3 * a + b] = -4.0 * dot;
            }
        }
    }
    for (int a = 0; a < 3; a++) {
        const double *up = u_p_all + a * ov;
        const double *um = u_m_all + a * ov;
        memcpy(p[a].u_p, up, (size_t)ov * sizeof(double));
        memcpy(p[a].u_m, um, (size_t)ov * sizeof(double));
        for (int64_t k = 0; k < ov; k++) {
            p[a].x[k] = x_all[a * ov + k] = up[k] + um[k];
            p[a].y[k] = y_all[a * ov + k] = up[k] - um[k];
        }
        if (nlr_dens_sym_ov(ctx, p[a].u_p, p[a].d_sym) != 0) {
            gdft_arena_free(tmk);
            return -1;
        }
        memcpy(d_all + a * nn, p[a].d_sym, (size_t)nn * sizeof(double));
    }
    if (nlr_fock_ov_ao_batch(ctx, 3, x_all, y_all, d_all, g_all) != 0) {
        gdft_arena_free(tmk);
        return -1;
    }
    for (int a = 0; a < 3; a++) {
        if (nlr_ao_mo(ctx, g_all + a * nn, 0, p[a].f_oo, p[a].f_vv, need_fov ? p[a].f_ov : NULL) != 0) {
            gdft_arena_free(tmk);
            return -1;
        }
        for (int64_t k = 0; k < o * o; k++)
            p[a].f_oo[k] += r_oo[a * o * o + k];
        for (int64_t k = 0; k < v * v; k++)
            p[a].f_vv[k] += r_vv[a * v * v + k];
        if (need_fov && p[a].f_ov) {
            for (int64_t k = 0; k < ov; k++)
                p[a].f_ov[k] += r_ov[a * ov + k];
        }
        if (is_dft && p[a].rho) {
            if (nlr_xc_grid_dens(ctx, p[a].d_sym, p[a].rho) != 0) {
                gdft_arena_free(tmk);
                return -1;
            }
        }
    }
    (void)r_ao;
    gdft_arena_free(tmk);
    return 0;
}

static int nlr_alloc_pert(const nlr_ctx *ctx, int need_fov, nlr_pert p[3]) {
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n;
    const int is_dft = ctx->sjob.func->is_dft;
    for (int a = 0; a < 3; a++) {
        memset(&p[a], 0, sizeof(p[a]));
        p[a].x = gdft_take((size_t)ov * sizeof(double));
        p[a].y = gdft_take((size_t)ov * sizeof(double));
        p[a].u_p = gdft_take((size_t)ov * sizeof(double));
        p[a].u_m = gdft_take((size_t)ov * sizeof(double));
        p[a].f_oo = gdft_take((size_t)(o * o) * sizeof(double));
        p[a].f_vv = gdft_take((size_t)(v * v) * sizeof(double));
        p[a].f_ov = need_fov ? gdft_take((size_t)ov * sizeof(double)) : NULL;
        p[a].d_sym = gdft_take((size_t)nn * sizeof(double));
        p[a].rho = is_dft ? gdft_take_zeros((size_t)(5 * ctx->op.np) * sizeof(double)) : NULL;
        if (!p[a].x || !p[a].y || !p[a].u_p || !p[a].u_m || !p[a].f_oo || !p[a].f_vv || !p[a].d_sym
            || (need_fov && !p[a].f_ov) || (is_dft && !p[a].rho))
            return -1;
    }
    return 0;
}

/* Single trace term: Tr(X_p^T F_q_oo Y_r) - Tr(Y_p F_q_vv X_r^T). */
static double nlr_beta_trace(const nlr_ctx *ctx, const double *xp, const double *yp, const double *fq_oo, int trans_q,
    const double *fq_vv, const double *xr, const double *yr) {
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t o = ctx->o, v = ctx->v, ov = ctx->ov;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take((size_t)ov * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mk);
        return 0.0;
    }
    const int tq = trans_q ? _TR : _NT;
    /* tmp = F_q_oo * Y_r (o, v) */
    bl->dgemm(_ROW, tq, _NT, o, v, o, 1.0, fq_oo, o, yr, v, 0.0, tmp, v);
    double t1 = 0.0;
    for (int64_t k = 0; k < ov; k++)
        t1 += xp[k] * tmp[k];
    /* tmp = X_r * F_q_vv^T if !trans_q else X_r * F_q_vv (note Tr(Y_p F_q_vv X_r^T) = sum_{i,a,b} Y_p[i,a] F_q_vv[a,b] X_r[i,b]). */
    bl->dgemm(_ROW, _NT, trans_q ? _NT : _TR, o, v, v, 1.0, xr, v, fq_vv, v, 0.0, tmp, v);
    double t2 = 0.0;
    for (int64_t k = 0; k < ov; k++)
        t2 += yp[k] * tmp[k];
    gdft_arena_free(mk);
    return t1 - t2;
}

/* Evaluate Wigner 2n+1 trace sum over all 6 permutations of (A, B, C) with per-slot frequency sign negation (X<->Y, F^T). */
static double nlr_beta_2n1_elem(const nlr_ctx *ctx, const nlr_pert *pa, int neg_a, const nlr_pert *pb, int neg_b,
    const nlr_pert *pc, int neg_c) {
    const double *xs[3] = { neg_a ? pa->y : pa->x, neg_b ? pb->y : pb->x, neg_c ? pc->y : pc->x };
    const double *ys[3] = { neg_a ? pa->x : pa->y, neg_b ? pb->x : pb->y, neg_c ? pc->x : pc->y };
    const double *foo[3] = { pa->f_oo, pb->f_oo, pc->f_oo };
    const double *fvv[3] = { pa->f_vv, pb->f_vv, pc->f_vv };
    const int tr[3] = { neg_a ? 1 : 0, neg_b ? 1 : 0, neg_c ? 1 : 0 };
    static const int PERMS[6][3] = {
        { 0, 1, 2 }, { 0, 2, 1 }, { 1, 0, 2 }, { 1, 2, 0 }, { 2, 0, 1 }, { 2, 1, 0 }
    };
    double acc = 0.0;
    for (int m = 0; m < 6; m++) {
        const int i = PERMS[m][0], j = PERMS[m][1], k = PERMS[m][2];
        acc += nlr_beta_trace(ctx, xs[i], ys[i], foo[j], tr[j], fvv[j], xs[k], ys[k]);
    }
    return 2.0 * acc;
}

static void nlr_beta_summary(const double beta[27], double beta_vec[3], double *beta_tot) {
    double n2 = 0.0;
    for (int i = 0; i < 3; i++) {
        double s = 0.0;
        for (int j = 0; j < 3; j++)
            s += beta[9 * i + 3 * j + j] + beta[9 * j + 3 * i + j] + beta[9 * j + 3 * j + i];
        beta_vec[i] = s / 3.0;
        n2 += beta_vec[i] * beta_vec[i];
    }
    *beta_tot = sqrt(n2);
}

int gdft_nlr_beta(const gdft_job *job, const gdft_nlr_cfg *cfg, double omega1, double omega2, gdft_nlr_beta_res *out) {
    GDFT_SPAN_FN("excited");
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    out->omega1 = omega1;
    out->omega2 = omega2;

    nlr_ctx ctx;
    if (nlr_ctx_init(&ctx, job, cfg) != 0)
        return -1;
    if (!ctx.sjob.ci->r) {
        nlr_ctx_free(&ctx);
        return -1;
    }

    const gdft_mark mk = gdft_arena_mark();
    double orig[3];
    nlr_gauge_origin(&ctx, orig);
    double *r_ao = nlr_int1e_ao(&ctx, ctx.sjob.ci->r, 3, orig);
    const int64_t n = ctx.n, o = ctx.o, v = ctx.v, ov = ctx.ov, nn = n * n;
    double *r_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *r_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    double *r_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    if (!r_ao || !r_oo || !r_vv || !r_ov) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }
    for (int a = 0; a < 3; a++) {
        if (nlr_ao_mo(&ctx, r_ao + a * nn, 0, r_oo + a * o * o, r_vv + a * v * v, r_ov + a * ov) != 0) {
            gdft_arena_free(mk);
            nlr_ctx_free(&ctx);
            return -1;
        }
    }

    const double w1 = fabs(omega1), w2 = fabs(omega2), ws = fabs(omega1 + omega2);
    nlr_pert p_w1[3], p_w2[3], p_ws[3];
    const int same_21 = fabs(w2 - w1) < ctx.cfg.freq_eq;
    const int same_s1 = fabs(ws - w1) < ctx.cfg.freq_eq;
    const int same_s2 = fabs(ws - w2) < ctx.cfg.freq_eq;

    int rc = nlr_alloc_pert(&ctx, 0, p_w1);
    if (!rc && !same_21)
        rc = nlr_alloc_pert(&ctx, 0, p_w2);
    if (!rc && !same_s1 && !same_s2)
        rc = nlr_alloc_pert(&ctx, 0, p_ws);
    if (!rc && !nlr_has_ex(&ctx) && ctx.cfg.damping == 0.0 && (!same_21 || !same_s1)) {
        double freqs[3];
        int64_t nrhs_f[3];
        const double *rhs_f[3];
        double *up_f[3], *um_f[3];
        nlr_pert *p_f[3];
        double *alp_f[3];
        int nf = 0;
        double *neg_r = gdft_take((size_t)(3 * ov) * sizeof(double));
        if (!neg_r)
            rc = -1;
        for (int64_t k = 0; k < 3 * ov && !rc; k++)
            neg_r[k] = -r_ov[k];
        if (!rc) {
            freqs[nf] = w1; nrhs_f[nf] = 3; rhs_f[nf] = neg_r; p_f[nf] = p_w1; alp_f[nf] = out->alpha_w1; nf++;
            if (!same_21) {
                freqs[nf] = w2; nrhs_f[nf] = 3; rhs_f[nf] = neg_r; p_f[nf] = p_w2; alp_f[nf] = out->alpha_w2; nf++;
            }
            if (!same_s1 && !same_s2) {
                freqs[nf] = ws; nrhs_f[nf] = 3; rhs_f[nf] = neg_r; p_f[nf] = p_ws; alp_f[nf] = out->alpha_ws; nf++;
            }
            double *up_buf = gdft_take((size_t)(nf * 3 * ov) * sizeof(double));
            double *um_buf = gdft_take((size_t)(nf * 3 * ov) * sizeof(double));
            if (!up_buf || !um_buf)
                rc = -1;
            for (int f = 0; f < nf && !rc; f++) {
                up_f[f] = up_buf + (int64_t)f * 3 * ov;
                um_f[f] = um_buf + (int64_t)f * 3 * ov;
            }
            if (!rc) {
                ctx.op.static_resp = 0;
                rc = nlr_solve_pure_multi(&ctx, nf, freqs, nrhs_f, rhs_f, NULL, 0, NULL, NULL, up_f);
            }
            for (int f = 0; f < nf && !rc; f++) {
                const double wf = freqs[f], flr = ctx.cfg.diag_flr;
                for (int c = 0; c < 3; c++)
                    for (int64_t k = 0; k < ov; k++) {
                        const double g = ctx.op.gaps[k];
                        um_f[f][c * ov + k] = (wf != 0.0 && fabs(g) > flr) ? (wf * up_f[f][c * ov + k] / g) : 0.0;
                    }
            }
            if (!rc)
                rc = nlr_finish_dipole_batch(&ctx, nf, r_oo, r_vv, r_ov, 0, (const double *const *)up_f,
                    (const double *const *)um_f, p_f, alp_f);
            if (!rc && same_21)
                memcpy(out->alpha_w2, out->alpha_w1, 9 * sizeof(double));
            if (!rc && same_s1)
                memcpy(out->alpha_ws, out->alpha_w1, 9 * sizeof(double));
            else if (!rc && same_s2)
                memcpy(out->alpha_ws, out->alpha_w2, 9 * sizeof(double));
        }
    } else {
        if (!rc)
            rc = nlr_prep_dipole_resp(&ctx, r_ao, r_oo, r_vv, r_ov, w1, 0, NULL, p_w1, out->alpha_w1);
        if (!rc) {
            if (same_21) {
                memcpy(out->alpha_w2, out->alpha_w1, 9 * sizeof(double));
            } else {
                rc = nlr_prep_dipole_resp(&ctx, r_ao, r_oo, r_vv, r_ov, w2, 0, NULL, p_w2, out->alpha_w2);
            }
        }
        if (!rc) {
            if (same_s1) {
                memcpy(out->alpha_ws, out->alpha_w1, 9 * sizeof(double));
            } else if (same_s2) {
                memcpy(out->alpha_ws, out->alpha_w2, 9 * sizeof(double));
            } else {
                rc = nlr_prep_dipole_resp(&ctx, r_ao, r_oo, r_vv, r_ov, ws, 0, NULL, p_ws, out->alpha_ws);
            }
        }
    }

    const nlr_pert *pa = same_s1 ? p_w1 : (same_s2 ? p_w2 : p_ws);
    const nlr_pert *pb = p_w1;
    const nlr_pert *pc = same_21 ? p_w1 : p_w2;

    if (!rc) {
        const int is_dft = ctx.sjob.func->is_dft;
        double *xc_pot = is_dft ? gdft_take_zeros((size_t)(3 * 5 * ctx.op.np) * sizeof(double)) : NULL;
        if (is_dft && !xc_pot)
            rc = -1;
        const int neg_a = (omega1 + omega2) > 0.0;
        const int neg_b = omega1 < 0.0;
        const int neg_c = omega2 < 0.0;
        const int sym_ab = (same_s1 && same_21 && !neg_a && !neg_b && !neg_c);
        const double *fb_ptrs[3] = { pb[0].rho, pb[1].rho, pb[2].rho };
        double *pot_ptrs[3] = {
            is_dft ? xc_pot : NULL,
            is_dft ? xc_pot + 5 * ctx.op.np : NULL,
            is_dft ? xc_pot + 10 * ctx.op.np : NULL
        };
        for (int a = 0; a < 3 && !rc; a++) {
            const int b0 = sym_ab ? a : 0;
            if (is_dft)
                rc = nlr_xc3_batch(&ctx, pa[a].rho, 3 - b0, fb_ptrs + b0, pot_ptrs + b0);
            for (int b = b0; b < 3 && !rc; b++) {
                for (int c = 0; c < 3 && !rc; c++) {
                    double val = nlr_beta_2n1_elem(&ctx, &pa[a], neg_a, &pb[b], neg_b, &pc[c], neg_c);
                    if (is_dft)
                        val -= nlr_xc_dot(&ctx, pot_ptrs[b], pc[c].rho);
                    out->beta[9 * a + 3 * b + c] = val;
                    if (sym_ab && a != b)
                        out->beta[9 * b + 3 * a + c] = val;
                }
            }
        }
        if (!rc)
            nlr_beta_summary(out->beta, out->beta_vec, &out->beta_tot);
    }

    gdft_arena_free(mk);
    nlr_ctx_free(&ctx);
    return rc;
}

static void nlr_gamma_assemble(const nlr_ctx *ctx, const nlr_pert p1[3], const double *u2, const double *p2_oo,
    const double *p2_vv, const double *f2_oo, const double *f2_vv, const double xc3_12[6][6],
    const double xc4_tbl[6][6], int is_dft, double *m_ai, double *tmp_ov, gdft_nlr_gamma_res *out) {
    static const int PAIR_IDX[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t o = ctx->o, v = ctx->v, ov = ctx->ov;
    int rc = 0;
        for (int a = 0; a < 3 && !rc; a++) {
            for (int b = 0; b < 3 && !rc; b++) {
                for (int c = 0; c < 3 && !rc; c++) {
                    for (int d = 0; d < 3 && !rc; d++) {
                        const int cyc[3][3] = { { b, c, d }, { c, d, b }, { d, b, c } };
                        double gval = 0.0;
                        for (int m = 0; m < 3; m++) {
                            const int x = cyc[m][0], y = cyc[m][1], z = cyc[m][2];
                            const int pyz = PAIR_IDX[y][z];
                            const double *uyz = u2 + pyz * ov;
                            const double *pyz_oo = p2_oo + pyz * o * o;
                            const double *pyz_vv = p2_vv + pyz * v * v;
                            const double *fyz_oo = f2_oo + pyz * o * o;
                            const double *fyz_vv = f2_vv + pyz * v * v;

                            /* +4 (Tr(U^x^T F^a_oo U^(yz)) - Tr(U^x F^a_vv U^(yz)^T)). */
                            bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, p1[a].f_oo, o, uyz, v, 0.0, tmp_ov, v);
                            double t1 = 0.0;
                            for (int64_t k = 0; k < ov; k++)
                                t1 += p1[x].u_p[k] * tmp_ov[k];
                            bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, uyz, v, p1[a].f_vv, v, 0.0, tmp_ov, v);
                            double t2 = 0.0;
                            for (int64_t k = 0; k < ov; k++)
                                t2 += p1[x].u_p[k] * tmp_ov[k];
                            gval += 4.0 * (t1 - t2);

                            /* -4 <U^a, ([F^x, P^(yz)] + [F^(yz), P^x])_ai>. */
                            bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, uyz, v, p1[x].f_vv, v, 0.0, m_ai, v);
                            bl->dgemm(_ROW, _NT, _NT, o, v, o, -1.0, p1[x].f_oo, o, uyz, v, 1.0, m_ai, v);
                            bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, pyz_oo, o, p1[x].f_ov, v, 1.0, m_ai, v);
                            bl->dgemm(_ROW, _NT, _NT, o, v, v, -1.0, p1[x].f_ov, v, pyz_vv, v, 1.0, m_ai, v);
                            bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, p1[x].u_p, v, fyz_vv, v, 1.0, m_ai, v);
                            bl->dgemm(_ROW, _NT, _NT, o, v, o, -1.0, fyz_oo, o, p1[x].u_p, v, 1.0, m_ai, v);
                            double t3 = 0.0;
                            for (int64_t k = 0; k < ov; k++)
                                t3 += p1[a].u_p[k] * m_ai[k];
                            gval -= 4.0 * t3;

                            if (is_dft)
                                gval -= xc3_12[PAIR_IDX[a][x]][pyz];
                        }
                        if (is_dft)
                            gval -= xc4_tbl[PAIR_IDX[a][b]][PAIR_IDX[c][d]];
                        out->gamma[27 * a + 9 * b + 3 * c + d] = gval;
                    }
                }
            }
        }
        if (!rc) {
            double iso = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    iso += out->gamma[27 * i + 9 * i + 3 * j + j] + out->gamma[27 * i + 9 * j + 3 * i + j]
                        + out->gamma[27 * i + 9 * j + 3 * j + i];
            out->gamma_iso = iso / 15.0;
        }

}

int gdft_nlr_gamma(const gdft_job *job, const gdft_nlr_cfg *cfg, gdft_nlr_gamma_res *out) {
    GDFT_SPAN_FN("excited");
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));

    nlr_ctx ctx;
    if (nlr_ctx_init(&ctx, job, cfg) != 0)
        return -1;
    if (!ctx.sjob.ci->r) {
        nlr_ctx_free(&ctx);
        return -1;
    }

    const gdft_mark mk = gdft_arena_mark();
    double orig[3];
    nlr_gauge_origin(&ctx, orig);
    double *r_ao = nlr_int1e_ao(&ctx, ctx.sjob.ci->r, 3, orig);
    const int64_t n = ctx.n, o = ctx.o, v = ctx.v, ov = ctx.ov, nn = n * n;
    const int is_dft = ctx.sjob.func->is_dft;
    double *r_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *r_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    double *r_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    if (!r_ao || !r_oo || !r_vv || !r_ov) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }
    for (int a = 0; a < 3; a++) {
        if (nlr_ao_mo(&ctx, r_ao + a * nn, 0, r_oo + a * o * o, r_vv + a * v * v, r_ov + a * ov) != 0) {
            gdft_arena_free(mk);
            nlr_ctx_free(&ctx);
            return -1;
        }
    }

    const int64_t rec_cap = ov < 96 ? ov : 96;
    double *rec_b = gdft_take((size_t)(rec_cap * ov) * sizeof(double));
    double *rec_p = gdft_take((size_t)(rec_cap * ov) * sizeof(double));
    double *rec_r = gdft_take((size_t)(rec_cap * rec_cap) * sizeof(double));
    gdft_krylov_recycle rec = { 0, rec_cap, rec_b, rec_p, rec_r };
    gdft_krylov_recycle *rec_ptr = (rec_b && rec_p && rec_r) ? &rec : NULL;

    nlr_pert p1[3];
    int rc = nlr_alloc_pert(&ctx, 1, p1);
    if (!rc)
        rc = nlr_prep_dipole_resp(&ctx, r_ao, r_oo, r_vv, r_ov, 0.0, 1, rec_ptr, p1, out->alpha);
    if (rc) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }

    static const int PAIR_A[6] = { 0, 0, 0, 1, 1, 2 };
    static const int PAIR_B[6] = { 0, 1, 2, 1, 2, 2 };
    static const int PAIR_IDX[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };

    double *p2_oo = gdft_take((size_t)(6 * o * o) * sizeof(double));
    double *p2_vv = gdft_take((size_t)(6 * v * v) * sizeof(double));
    double *rhs2 = gdft_take_zeros((size_t)(6 * ov) * sizeof(double));
    double *u2 = gdft_take_zeros((size_t)(6 * ov) * sizeof(double));
    double *u2_m = gdft_take_zeros((size_t)(6 * ov) * sizeof(double));
    double *f2_oo = gdft_take((size_t)(6 * o * o) * sizeof(double));
    double *f2_vv = gdft_take((size_t)(6 * v * v) * sizeof(double));
    double *xc2_ao = is_dft ? gdft_take_zeros((size_t)(6 * nn) * sizeof(double)) : NULL;
    double *rho2 = is_dft ? gdft_take_zeros((size_t)(6 * 5 * ctx.op.np) * sizeof(double)) : NULL;
    double *d_all = gdft_take((size_t)(6 * nn) * sizeof(double));
    double *g_all = gdft_take((size_t)(6 * nn) * sizeof(double));
    double *mo_tmp = gdft_take((size_t)(n * (o > v ? o : v)) * sizeof(double));
    const gdft_mark x3mk = gdft_arena_mark();
    double *xc3_pots = is_dft ? gdft_take_zeros((size_t)(6 * 5 * ctx.op.np) * sizeof(double)) : NULL;
    if (!p2_oo || !p2_vv || !rhs2 || !u2 || !u2_m || !f2_oo || !f2_vv || !d_all || !g_all || !mo_tmp
        || (is_dft && (!xc2_ao || !rho2 || !xc3_pots))) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }

    const gdft_blas *bl = ctx.sjob.bl;
    for (int pi = 0; pi < 6; pi++) {
        const int a = PAIR_A[pi], b = PAIR_B[pi];
        double *poo = p2_oo + pi * o * o;
        double *pvv = p2_vv + pi * v * v;
        double *d_pi = d_all + pi * nn;
        bl->dgemm(_ROW, _NT, _TR, o, o, v, -1.0, p1[a].u_p, v, p1[b].u_p, v, 0.0, poo, o);
        bl->dgemm(_ROW, _NT, _TR, o, o, v, -1.0, p1[b].u_p, v, p1[a].u_p, v, 1.0, poo, o);
        bl->dgemm(_ROW, _TR, _NT, v, v, o, 1.0, p1[a].u_p, v, p1[b].u_p, v, 0.0, pvv, v);
        bl->dgemm(_ROW, _TR, _NT, v, v, o, 1.0, p1[b].u_p, v, p1[a].u_p, v, 1.0, pvv, v);
        bl->dgemm(_ROW, _NT, _NT, n, o, o, 2.0, ctx.op.occ, o, poo, o, 0.0, mo_tmp, o);
        bl->dgemm(_ROW, _NT, _TR, n, n, o, 1.0, mo_tmp, o, ctx.op.occ, o, 0.0, d_pi, n);
        bl->dgemm(_ROW, _NT, _NT, n, v, v, 2.0, ctx.op.virt, v, pvv, v, 0.0, mo_tmp, v);
        bl->dgemm(_ROW, _NT, _TR, n, n, v, 1.0, mo_tmp, v, ctx.op.virt, v, 1.0, d_pi, n);
    }

    rc = nlr_fock_sym_ao_batch(&ctx, 6, d_all, p2_oo, p2_vv, NULL, g_all);
    if (!rc && is_dft) {
        /* Compute all 6 unique f_xc^(3)[D^a, D^b] potentials in 3 outer a-loops (6 fxc calls total). */
        for (int a = 0; a < 3 && !rc; a++) {
            const double *fb_list[3];
            double *pot_list[3];
            int n_fb = 0;
            for (int b = a; b < 3; b++) {
                fb_list[n_fb] = p1[b].rho;
                pot_list[n_fb] = xc3_pots + PAIR_IDX[a][b] * 5 * ctx.op.np;
                n_fb++;
            }
            rc = nlr_xc3_batch(&ctx, p1[a].rho, n_fb, fb_list, pot_list);
        }
    }
    for (int pi = 0; pi < 6 && !rc; pi++) {
        const int a = PAIR_A[pi], b = PAIR_B[pi];
        double *g_pi = g_all + pi * nn;
        if (is_dft) {
            const double *xc_pot = xc3_pots + pi * 5 * ctx.op.np;
            for (int c = 0; c < 3; c++) {
                double bval = nlr_beta_2n1_elem(&ctx, &p1[a], 0, &p1[b], 0, &p1[c], 0) - nlr_xc_dot(&ctx, xc_pot, p1[c].rho);
                out->beta[9 * a + 3 * b + c] = bval;
                out->beta[9 * b + 3 * a + c] = bval;
            }
            rc = gdft_xc_integrate(&ctx.m.xc_basis, &ctx.grid.xc_grid, bl, 1, ctx.sjob.func->level, xc_pot, ctx.nth,
                xc2_ao + pi * nn);
            if (!rc) {
                for (int64_t e = 0; e < nn; e++)
                    g_pi[e] += xc2_ao[pi * nn + e];
            }
        } else {
            for (int c = 0; c < 3; c++) {
                const double bval = nlr_beta_2n1_elem(&ctx, &p1[a], 0, &p1[b], 0, &p1[c], 0);
                out->beta[9 * a + 3 * b + c] = bval;
                out->beta[9 * b + 3 * a + c] = bval;
            }
        }
        if (!rc) {
            double *rh = rhs2 + pi * ov;
            rc = nlr_ao_mo(&ctx, g_pi, 0, NULL, NULL, rh);
            if (!rc) {
                bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, p1[b].u_p, v, p1[a].f_vv, v, 1.0, rh, v);
                bl->dgemm(_ROW, _NT, _NT, o, v, o, -1.0, p1[a].f_oo, o, p1[b].u_p, v, 1.0, rh, v);
                bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, p1[a].u_p, v, p1[b].f_vv, v, 1.0, rh, v);
                bl->dgemm(_ROW, _NT, _NT, o, v, o, -1.0, p1[b].f_oo, o, p1[a].u_p, v, 1.0, rh, v);
            }
        }
    }

    /* Solve 2nd-order CPHF: (A + B) U^(ab) = -RHS^(ab) reusing static Krylov subspace. */
    if (!rc)
        rc = nlr_solve_tdcphf(&ctx, 6, rhs2, 0.0, 0, rec_ptr, u2, u2_m);

    for (int pi = 0; pi < 6 && !rc; pi++) {
        const double *poo = p2_oo + pi * o * o;
        const double *pvv = p2_vv + pi * v * v;
        const double *uab = u2 + pi * ov;
        double *d_pi = d_all + pi * nn;
        rc = nlr_dens_sym_ov(&ctx, uab, d_pi);
        if (!rc) {
            bl->dgemm(_ROW, _NT, _NT, n, o, o, 2.0, ctx.op.occ, o, poo, o, 0.0, mo_tmp, o);
            bl->dgemm(_ROW, _NT, _TR, n, n, o, 1.0, mo_tmp, o, ctx.op.occ, o, 1.0, d_pi, n);
            bl->dgemm(_ROW, _NT, _NT, n, v, v, 2.0, ctx.op.virt, v, pvv, v, 0.0, mo_tmp, v);
            bl->dgemm(_ROW, _NT, _TR, n, n, v, 1.0, mo_tmp, v, ctx.op.virt, v, 1.0, d_pi, n);
        }
    }
    if (!rc)
        rc = nlr_fock_sym_ao_batch(&ctx, 6, d_all, p2_oo, p2_vv, u2, g_all);
    for (int pi = 0; pi < 6 && !rc; pi++) {
        double *g_pi = g_all + pi * nn;
        if (is_dft) {
            for (int64_t e = 0; e < nn; e++)
                g_pi[e] += xc2_ao[pi * nn + e];
            rc = nlr_xc_grid_dens(&ctx, d_all + pi * nn, rho2 + pi * 5 * ctx.op.np);
        }
        if (!rc)
            rc = nlr_ao_mo(&ctx, g_pi, 0, f2_oo + pi * o * o, f2_vv + pi * v * v, NULL);
    }

    /* Assemble gamma_{abcd}(0; 0, 0, 0) via exact 2n+1 rule. */
    if (!rc) {
        double xc3_12[6][6];
        double xc4_tbl[6][6];
        memset(xc3_12, 0, sizeof(xc3_12));
        memset(xc4_tbl, 0, sizeof(xc4_tbl));
        if (is_dft) {
            for (int pab = 0; pab < 6; pab++) {
                const double *xc_pot = xc3_pots + pab * 5 * ctx.op.np;
                for (int pcd = 0; pcd < 6; pcd++)
                    xc3_12[pab][pcd] = nlr_xc_dot(&ctx, xc_pot, rho2 + pcd * 5 * ctx.op.np);
            }
        }
        gdft_arena_free(x3mk);
        if (is_dft)
            rc = nlr_xc4_table(&ctx, p1, xc4_tbl);
        double *m_ai = gdft_take((size_t)ov * sizeof(double));
        double *tmp_ov = gdft_take((size_t)ov * sizeof(double));
        if (!m_ai || !tmp_ov)
            rc = -1;
        if (!rc)
            nlr_gamma_assemble(&ctx, p1, u2, p2_oo, p2_vv, f2_oo, f2_vv, xc3_12, xc4_tbl, is_dft, m_ai, tmp_ov, out);
    }
    gdft_arena_free(mk);
    nlr_ctx_free(&ctx);
    return rc;
}

int gdft_nlr_ord(const gdft_job *job, const gdft_nlr_cfg *cfg, double omega, gdft_nlr_ord_res *out) {
    GDFT_SPAN_FN("excited");
    const double freq_cut = (cfg && cfg->freq_cut > 0.0) ? cfg->freq_cut : GDFT_NLR_FREQ_CUT;
    if (!job || !out || fabs(omega) < freq_cut)
        return -1;
    memset(out, 0, sizeof(*out));
    out->omega = omega;

    nlr_ctx ctx;
    if (nlr_ctx_init(&ctx, job, cfg) != 0)
        return -1;
    const gdft_cint *ci = ctx.sjob.ci;
    if (!ci->r || !ci->ipovlp || !ci->rxp) {
        nlr_ctx_free(&ctx);
        return -1;
    }

    const gdft_mark mk = gdft_arena_mark();
    double orig[3];
    nlr_gauge_origin(&ctx, orig);
    const int64_t n = ctx.n, ov = ctx.ov, nn = n * n;
    double *r_ao = nlr_int1e_ao(&ctx, ci->r, 3, orig);
    double *ip_ao = nlr_int1e_ao(&ctx, ci->ipovlp, 3, orig);
    double *rxp_ao = nlr_int1e_ao(&ctx, ci->rxp, 3, orig);
    double *r_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *nab_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *rxp_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *u_p = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *u_m = gdft_take((size_t)(3 * ov) * sizeof(double));
    if (!r_ao || !ip_ao || !rxp_ao || !r_ov || !nab_ov || !rxp_ov || !u_p || !u_m) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }

    int rc = 0;
    for (int a = 0; a < 3 && !rc; a++) {
        rc = nlr_ao_mo(&ctx, r_ao + a * nn, 0, NULL, NULL, r_ov + a * ov);
        /* <i | nabla | a> is the transpose of <nabla i | a> (ipovlp). */
        if (!rc)
            rc = nlr_ao_mo(&ctx, ip_ao + a * nn, 1, NULL, NULL, nab_ov + a * ov);
        if (!rc)
            rc = nlr_ao_mo(&ctx, rxp_ao + a * nn, 0, NULL, NULL, rxp_ov + a * ov);
    }

    if (!rc) {
        if (ctx.cfg.gauge == GDFT_NLR_LEN) {
            rc = nlr_solve_tdcphf(&ctx, 3, r_ov, omega, 0, NULL, u_p, u_m);
            if (!rc) {
                double a_tr = 0.0;
                for (int a = 0; a < 3; a++) {
                    for (int64_t k = 0; k < ov; k++)
                        a_tr += -4.0 * r_ov[a * ov + k] * u_p[a * ov + k];
                    for (int b = 0; b < 3; b++) {
                        double dot = 0.0;
                        const double *lb = rxp_ov + b * ov;
                        const double *uma = u_m + a * ov;
                        for (int64_t k = 0; k < ov; k++)
                            dot += lb[k] * uma[k];
                        out->g_prime[3 * a + b] = 2.0 * dot;
                    }
                }
                out->alpha_iso = a_tr / 3.0;
            }
        } else {
            double *u0_p = gdft_take((size_t)(3 * ov) * sizeof(double));
            double *u0_m = gdft_take((size_t)(3 * ov) * sizeof(double));
            if (!u0_p || !u0_m)
                rc = -1;
            if (!rc)
                rc = nlr_solve_tdcphf(&ctx, 3, nab_ov, omega, 1, NULL, u_p, u_m);
            if (!rc && ctx.cfg.gauge == GDFT_NLR_MODVEL)
                rc = nlr_solve_tdcphf(&ctx, 3, nab_ov, 0.0, 1, NULL, u0_p, u0_m);
            if (!rc) {
                const int modvel = ctx.cfg.gauge == GDFT_NLR_MODVEL;
                double a_tr = 0.0;
                for (int a = 0; a < 3; a++) {
                    for (int64_t k = 0; k < ov; k++) {
                        const double dm = u_m[a * ov + k] - (modvel ? u0_m[a * ov + k] : 0.0);
                        a_tr += -4.0 * nab_ov[a * ov + k] * dm / (omega * omega);
                    }
                    for (int b = 0; b < 3; b++) {
                        double dot = 0.0;
                        const double *lb = rxp_ov + b * ov;
                        const double *uma = u_m + a * ov;
                        const double *u0ma = u0_m + a * ov;
                        for (int64_t k = 0; k < ov; k++)
                            dot += lb[k] * (uma[k] - (modvel ? u0ma[k] : 0.0));
                        out->g_prime[3 * a + b] = 2.0 * dot / omega;
                    }
                }
                out->alpha_iso = a_tr / 3.0;
            }
        }
        if (!rc) {
            const double tr_gp = out->g_prime[0] + out->g_prime[4] + out->g_prime[8];
            out->beta_opt = -tr_gp / (3.0 * omega);
        }
    }

    gdft_arena_free(mk);
    nlr_ctx_free(&ctx);
    return rc;
}

/* Compute unrelaxed excited-to-excited dipole matrix element <k | mu_bar_b | f> = -<k | r_bar_b | f>
 * using Casida singlet eigenvectors (X_k, Y_k) and (X_f, Y_f). */
static double nlr_ex_ex_dip(const nlr_ctx *ctx, const double *xk, const double *yk, const double *xf, const double *yf,
    const double *r_oo, const double *r_vv) {
    const gdft_blas *bl = ctx->sjob.bl;
    const int64_t o = ctx->o, v = ctx->v, ov = ctx->ov;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take((size_t)ov * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mk);
        return 0.0;
    }
    /* <k | r_bar | f> = Tr(X_k^T X_f r_vv - X_k r_oo X_f^T) + Tr(Y_k^T Y_f r_vv - Y_k r_oo Y_f^T). */
    bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, xf, v, r_vv, v, 0.0, tmp, v);
    double vv_x = 0.0;
    for (int64_t e = 0; e < ov; e++)
        vv_x += xk[e] * tmp[e];
    bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, r_oo, o, xf, v, 0.0, tmp, v);
    double oo_x = 0.0;
    for (int64_t e = 0; e < ov; e++)
        oo_x += xk[e] * tmp[e];

    bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, yf, v, r_vv, v, 0.0, tmp, v);
    double vv_y = 0.0;
    for (int64_t e = 0; e < ov; e++)
        vv_y += yk[e] * tmp[e];
    bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, r_oo, o, yf, v, 0.0, tmp, v);
    double oo_y = 0.0;
    for (int64_t e = 0; e < ov; e++)
        oo_y += yk[e] * tmp[e];

    gdft_arena_free(mk);
    /* mu = -r, so <k | mu_bar | f> = -(vv - oo) = oo - vv. */
    return (oo_x - vv_x) + (oo_y - vv_y);
}

/* Evaluate Two-Photon Absorption (TPA) tensors and cross sections for want singlet excited states. */
static int nlr_tpa_eval(nlr_ctx *ctx, int64_t want, const double *energy, const double *x_all, const double *y_all,
    const double *r_ao, const double *r_oo, const double *r_vv, const double *r_ov, gdft_nlr_spec_res *out) {
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = n * n;
    const int is_dft = ctx->sjob.func->is_dft;
    const gdft_mark mk = gdft_arena_mark();
    nlr_pert pf;
    memset(&pf, 0, sizeof(pf));
    pf.x = gdft_take((size_t)ov * sizeof(double));
    pf.y = gdft_take((size_t)ov * sizeof(double));
    pf.u_p = gdft_take((size_t)ov * sizeof(double));
    pf.u_m = gdft_take((size_t)ov * sizeof(double));
    pf.f_oo = gdft_take((size_t)(o * o) * sizeof(double));
    pf.f_vv = gdft_take((size_t)(v * v) * sizeof(double));
    pf.d_sym = gdft_take((size_t)nn * sizeof(double));
    pf.rho = is_dft ? gdft_take_zeros((size_t)(5 * ctx->op.np) * sizeof(double)) : NULL;
    double *pf_d_all = gdft_take((size_t)(want * nn) * sizeof(double));
    double *pf_g_all = gdft_take((size_t)(want * nn) * sizeof(double));
    double *xc_pot = is_dft ? gdft_take_zeros((size_t)(3 * 5 * ctx->op.np) * sizeof(double)) : NULL;
    nlr_pert pw[3];
    int rc = 0;
    if (!pf.x || !pf.y || !pf.u_p || !pf.u_m || !pf.f_oo || !pf.f_vv || !pf.d_sym || !pf_d_all || !pf_g_all
        || (is_dft && (!pf.rho || !xc_pot)) || nlr_alloc_pert(ctx, 0, pw) != 0)
        rc = -1;

    for (int64_t s = 0; s < want && !rc; s++) {
        const double *xs = x_all + s * ov, *ys = y_all + s * ov;
        for (int64_t k = 0; k < ov; k++)
            pf.u_p[k] = 0.5 * (xs[k] + ys[k]);
        rc = nlr_dens_sym_ov(ctx, pf.u_p, pf_d_all + s * nn);
    }
    if (!rc)
        rc = nlr_fock_ov_ao_batch(ctx, want, x_all, y_all, pf_d_all, pf_g_all);

    double *tpa_up = NULL, *tpa_um = NULL;
    const int batch_tpa = !nlr_has_ex(ctx) && ctx->cfg.damping == 0.0 && want > 0;
    if (!rc && batch_tpa) {
        tpa_up = gdft_take((size_t)(want * 3 * ov) * sizeof(double));
        tpa_um = gdft_take((size_t)(want * 3 * ov) * sizeof(double));
        double *freqs = gdft_take((size_t)want * sizeof(double));
        int64_t *nrhs_f = gdft_take((size_t)want * sizeof(int64_t));
        const double **rhs_f = gdft_take((size_t)want * sizeof(double *));
        double **up_ptrs = gdft_take((size_t)want * sizeof(double *));
        double *neg_r = gdft_take((size_t)(3 * ov) * sizeof(double));
        double *seed_v = gdft_take((size_t)(want * ov) * sizeof(double));
        double *seed_w = gdft_take((size_t)(want * ov) * sizeof(double));
        if (!tpa_up || !tpa_um || !freqs || !nrhs_f || !rhs_f || !up_ptrs || !neg_r || !seed_v || !seed_w) {
            rc = -1;
        } else {
            for (int64_t k = 0; k < 3 * ov; k++)
                neg_r[k] = -r_ov[k];
            for (int64_t s = 0; s < want; s++) {
                freqs[s] = 0.5 * energy[s];
                nrhs_f[s] = 3;
                rhs_f[s] = neg_r;
                up_ptrs[s] = tpa_up + s * 3 * ov;
                const double *xs = x_all + s * ov, *ys = y_all + s * ov;
                const double ws = energy[s];
                for (int64_t k = 0; k < ov; k++) {
                    seed_v[s * ov + k] = xs[k] + ys[k];
                    seed_w[s * ov + k] = ws * ctx->op.gaps[k] * (xs[k] - ys[k]);
                }
            }
            ctx->op.static_resp = 0;
            rc = nlr_solve_pure_multi(ctx, (int)want, freqs, nrhs_f, rhs_f, NULL, want, seed_v, seed_w, up_ptrs);
            for (int64_t s = 0; s < want && !rc; s++) {
                const double wh = freqs[s], flr = ctx->cfg.diag_flr;
                for (int c = 0; c < 3; c++)
                    for (int64_t k = 0; k < ov; k++) {
                        const double g = ctx->op.gaps[k];
                        tpa_um[(s * 3 + c) * ov + k] = fabs(g) > flr ? (wh * tpa_up[(s * 3 + c) * ov + k] / g) : 0.0;
                    }
            }
        }
    }

    for (int64_t s = 0; s < want && !rc; s++) {
        const double w_half = 0.5 * energy[s];
        const double *xs = x_all + s * ov, *ys = y_all + s * ov;
        for (int64_t k = 0; k < ov; k++) {
            pf.x[k] = xs[k];
            pf.y[k] = ys[k];
            pf.u_p[k] = 0.5 * (xs[k] + ys[k]);
            pf.u_m[k] = 0.5 * (xs[k] - ys[k]);
        }
        memcpy(pf.d_sym, pf_d_all + s * nn, (size_t)nn * sizeof(double));
        rc = nlr_ao_mo(ctx, pf_g_all + s * nn, 0, pf.f_oo, pf.f_vv, NULL);
        if (!rc && is_dft)
            rc = nlr_xc_grid_dens(ctx, pf.d_sym, pf.rho);
        if (!rc) {
            if (batch_tpa) {
                const double *up1[1] = { tpa_up + s * 3 * ov }, *um1[1] = { tpa_um + s * 3 * ov };
                nlr_pert *p1_arr[1] = { pw };
                rc = nlr_finish_dipole_batch(ctx, 1, r_oo, r_vv, r_ov, 0, up1, um1, p1_arr, NULL);
            } else {
                rc = nlr_prep_dipole_resp(ctx, r_ao, r_oo, r_vv, r_ov, w_half, 0, NULL, pw, NULL);
            }
        }
        double s_mat[9] = { 0.0 };
        if (!rc && is_dft) {
            const double *fb3[3] = { pw[0].rho, pw[1].rho, pw[2].rho };
            double *pt3[3] = { xc_pot, xc_pot + 5 * ctx->op.np, xc_pot + 10 * ctx->op.np };
            rc = nlr_xc3_batch(ctx, pf.rho, 3, fb3, pt3);
        }
        for (int a = 0; a < 3 && !rc; a++) {
            const double *pa_pot = is_dft ? xc_pot + a * 5 * ctx->op.np : NULL;
            for (int b = a; b < 3 && !rc; b++) {
                double val = (0.5 * _NLR_SQRT2) * nlr_beta_2n1_elem(ctx, &pf, 1, &pw[a], 0, &pw[b], 0);
                if (is_dft)
                    val -= (0.5 * _NLR_SQRT2) * nlr_xc_dot(ctx, pa_pot, pw[b].rho);
                s_mat[3 * a + b] = val;
                s_mat[3 * b + a] = val;
            }
        }
        if (!rc) {
            if (out->tpa_tensor)
                memcpy(out->tpa_tensor + 9 * s, s_mat, 9 * sizeof(double));
            const double tr_s = s_mat[0] + s_mat[4] + s_mat[8];
            double s2 = 0.0;
            for (int e = 0; e < 9; e++)
                s2 += s_mat[e] * s_mat[e];
            if (out->tpa_lin)
                out->tpa_lin[s] = (tr_s * tr_s + 2.0 * s2) / 15.0;
            if (out->tpa_circ)
                out->tpa_circ[s] = (3.0 * s2 - tr_s * tr_s) / 15.0;
        }
    }
    gdft_arena_free(mk);
    return rc;
}

int gdft_nlr_tpa_cd(const gdft_job *job, const gdft_nlr_cfg *cfg, gdft_nlr_spec_res *out) {
    GDFT_SPAN_FN("excited");
    if (!job || !out)
        return -1;
    out->n_states = 0;
    nlr_ctx ctx;
    if (nlr_ctx_init(&ctx, job, cfg) != 0)
        return -1;
    const gdft_cint *ci = ctx.sjob.ci;
    if (!ci->r || !ci->ipovlp || !ci->rxp) {
        nlr_ctx_free(&ctx);
        return -1;
    }
    const int64_t n = ctx.n, o = ctx.o, v = ctx.v, ov = ctx.ov, nn = n * n;
    const int64_t want = ctx.cfg.n_states < ov ? (int64_t)ctx.cfg.n_states : ov;
    if (want <= 0) {
        nlr_ctx_free(&ctx);
        return -1;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *energy = gdft_take((size_t)want * sizeof(double));
    double *x_all = gdft_take((size_t)(want * ov) * sizeof(double));
    double *y_all = gdft_take((size_t)(want * ov) * sizeof(double));
    if (!energy || !x_all || !y_all) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }
    if (td_solve_roots(&ctx.op, want, 0, 1, energy, x_all, y_all) != 0) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }
    out->n_states = (int)want;
    double orig[3];
    nlr_gauge_origin(&ctx, orig);
    double *r_ao = nlr_int1e_ao(&ctx, ci->r, 3, orig);
    double *ip_ao = nlr_int1e_ao(&ctx, ci->ipovlp, 3, orig);
    double *rxp_ao = nlr_int1e_ao(&ctx, ci->rxp, 3, orig);
    double *r_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *r_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    double *r_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *nab_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *rxp_ov = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *mu_0n = gdft_take((size_t)(want * 3) * sizeof(double));
    double *vel_0n = gdft_take((size_t)(want * 3) * sizeof(double));
    double *mag_0n = gdft_take((size_t)(want * 3) * sizeof(double));
    if (!r_ao || !ip_ao || !rxp_ao || !r_oo || !r_vv || !r_ov || !nab_ov || !rxp_ov || !mu_0n || !vel_0n || !mag_0n) {
        gdft_arena_free(mk);
        nlr_ctx_free(&ctx);
        return -1;
    }

    int rc = 0;
    for (int a = 0; a < 3 && !rc; a++) {
        rc = nlr_ao_mo(&ctx, r_ao + a * nn, 0, r_oo + a * o * o, r_vv + a * v * v, r_ov + a * ov);
        if (!rc)
            rc = nlr_ao_mo(&ctx, ip_ao + a * nn, 1, NULL, NULL, nab_ov + a * ov);
        if (!rc)
            rc = nlr_ao_mo(&ctx, rxp_ao + a * nn, 0, NULL, NULL, rxp_ov + a * ov);
    }

    /* Transition dipole, velocity, magnetic dipole, oscillator strengths, and ECD rotatory strengths. */
    for (int64_t s = 0; s < want && !rc; s++) {
        const double w_s = energy[s];
        const double *xs = x_all + s * ov;
        const double *ys = y_all + s * ov;
        double d2 = 0.0, r_l = 0.0, r_v = 0.0;
        for (int a = 0; a < 3; a++) {
            const double *ra = r_ov + a * ov;
            const double *na = nab_ov + a * ov;
            const double *la = rxp_ov + a * ov;
            double dp = 0.0, dv = 0.0, dm = 0.0;
            for (int64_t k = 0; k < ov; k++) {
                const double xp = xs[k] + ys[k];
                const double xm = xs[k] - ys[k];
                dp += ra[k] * xp;
                dv += na[k] * xm;
                dm += la[k] * xm;
            }
            /* Electronic dipole mu = -r, velocity nabla, magnetic m_rxp = r x nabla. */
            const double d_len = _NLR_SQRT2 * dp;
            const double d_vel = _NLR_SQRT2 * dv;
            const double m_rxp = _NLR_SQRT2 * dm;
            mu_0n[3 * s + a] = -d_len;
            vel_0n[3 * s + a] = d_vel;
            mag_0n[3 * s + a] = 0.5 * m_rxp;
            d2 += d_len * d_len;
            r_l += 0.5 * d_len * m_rxp;
            r_v += w_s > 0.0 ? 0.5 * d_vel * m_rxp / w_s : 0.0;
        }
        if (out->exc_e)
            out->exc_e[s] = w_s;
        if (out->osc)
            out->osc[s] = (2.0 / 3.0) * w_s * d2;
        if (out->rot_len)
            out->rot_len[s] = r_l;
        if (out->rot_vel)
            out->rot_vel[s] = r_v;
    }

    if (!rc && (out->tpa_tensor || out->tpa_lin || out->tpa_circ))
        rc = nlr_tpa_eval(&ctx, want, energy, x_all, y_all, r_ao, r_oo, r_vv, r_ov, out);

    /* MCD Faraday B-terms: static magnetic-dipole response (ground-state mixing) + excited-state manifold mixing. */
    if (!rc && out->mcd_b) {
        double *um_p = gdft_take((size_t)(3 * ov) * sizeof(double));
        double *um_m = gdft_take((size_t)(3 * ov) * sizeof(double));
        double *m_rhs = gdft_take((size_t)(3 * ov) * sizeof(double));
        if (!um_p || !um_m || !m_rhs)
            rc = -1;
        for (int c = 0; c < 3 && !rc; c++) {
            for (int64_t k = 0; k < ov; k++)
                m_rhs[c * ov + k] = 0.5 * rxp_ov[c * ov + k];
        }
        if (!rc)
            rc = nlr_solve_tdcphf(&ctx, 3, m_rhs, 0.0, 1, NULL, um_p, um_m);
        static const int LC[6][4] = {
            { 0, 1, 2, 1 }, { 1, 2, 0, 1 }, { 2, 0, 1, 1 },
            { 0, 2, 1, -1 }, { 2, 1, 0, -1 }, { 1, 0, 2, -1 }
        };
        for (int64_t f = 0; f < want && !rc; f++) {
            const double *xf = x_all + f * ov;
            const double *yf = y_all + f * ov;
            double b_tot = 0.0;
            for (int m = 0; m < 6; m++) {
                const int a = LC[m][0], b = LC[m][1], c = LC[m][2];
                const double sgn = (double)LC[m][3];
                const double mu_0fa = mu_0n[3 * f + a];
                /* Ground-state magnetic mixing via exact static magnetic response U_m^(c)(0). */
                const double *umc = um_m + c * ov;
                double gs_mix = 0.0;
                const gdft_mark bmk = gdft_arena_mark();
                double *tmp = gdft_take((size_t)ov * sizeof(double));
                if (!tmp) {
                    gdft_arena_free(bmk);
                    rc = -1;
                    break;
                }
                const gdft_blas *bl = ctx.sjob.bl;
                /* Contract <f | r_bar_b | m_c^(1)> = -<f | mu_bar_b | m_c^(1)> (antisymmetric m_c^(1): X = +U_m, Y = -U_m). */
                bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, xf, v, r_vv + b * v * v, v, 0.0, tmp, v);
                for (int64_t k = 0; k < ov; k++)
                    gs_mix -= umc[k] * tmp[k];
                bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, r_oo + b * o * o, o, xf, v, 0.0, tmp, v);
                for (int64_t k = 0; k < ov; k++)
                    gs_mix += umc[k] * tmp[k];
                bl->dgemm(_ROW, _NT, _NT, o, v, v, 1.0, yf, v, r_vv + b * v * v, v, 0.0, tmp, v);
                for (int64_t k = 0; k < ov; k++)
                    gs_mix += umc[k] * tmp[k];
                bl->dgemm(_ROW, _NT, _NT, o, v, o, 1.0, r_oo + b * o * o, o, yf, v, 0.0, tmp, v);
                for (int64_t k = 0; k < ov; k++)
                    gs_mix -= umc[k] * tmp[k];
                gdft_arena_free(bmk);
                gs_mix *= _NLR_SQRT2;

                /* Excited-state manifold mixing: sum_{k != f} <0|m_c|k> <k|mu_bar_b|f> / (w_k - w_f). */
                double ex_mix = 0.0;
                for (int64_t k = 0; k < want; k++) {
                    if (k == f)
                        continue;
                    const double dw = energy[k] - energy[f];
                    if (fabs(dw) < ctx.cfg.mcd_deg_cut)
                        continue;
                    const double m_0kc = mag_0n[3 * k + c];
                    const double mu_kfb = nlr_ex_ex_dip(&ctx, x_all + k * ov, y_all + k * ov, xf, yf,
                        r_oo + b * o * o, r_vv + b * v * v);
                    ex_mix += m_0kc * mu_kfb / dw;
                }
                b_tot += sgn * mu_0fa * (gs_mix + ex_mix);
            }
            out->mcd_b[f] = b_tot;
        }
    }

    gdft_arena_free(mk);
    nlr_ctx_free(&ctx);
    return rc;
}
