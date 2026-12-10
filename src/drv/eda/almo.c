/* Native C11 float64 ALMO-EDA (Khaliullin-Head-Gordon), COV directional CT, and ETS-NOCV. */
#include "gdft/gdft_almo.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_fit.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_scf.h"
#include "gdft/gdft_trc.h"
#include "../priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern void gdft_grid_coarse_init(gdft_grid *g, const gdft_mol *m, const gdft_job *job, int cache_ord, int nthreads);
int gdft_xc_vpot_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc,
    const gdft_blas *restrict blas, int64_t nspin, int level, const double *dens, const double *const *occ_ptrs,
    const int64_t *restrict nocc, double dens_cut, int nthreads, double *vpot, double *tot);

typedef struct {
    const gdft_blas *bl;
    const gdft_job *job;
    const gdft_almo_cfg *cfg;
    const gdft_mol *m;
    const gdft_grid *grid;
    const gdft_wfn *w_full;
    const gdft_dfit *df_pk;
    const gdft_func *fs;
    const double *S_d;
    const double *H_d;
    double enuc;
    int nthreads;
} almo_ctx;

typedef struct {
    int nfrag;
    int64_t nao;
    int64_t nocc;
    int64_t *frag_nao;
    int64_t *frag_nocc;
    int64_t *frag_occ_off;
    int64_t *frag_ao_off;
    int64_t *frag_ao_idx;
} almo_frag_map;

void gdft_almo_cfg_init(gdft_almo_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->scf_tol = GDFT_ALMO_SCF_TOL;
    cfg->max_iter = GDFT_ALMO_MAX_ITER;
    cfg->diis_space = GDFT_ALMO_DIIS_SPACE;
    cfg->level_shift = GDFT_ALMO_LEVEL_SHIFT;
    cfg->nocv_thresh = GDFT_ALMO_NOCV_THRESH;
    cfg->ts_quad_pts = GDFT_ALMO_TS_QUAD_PTS;
    cfg->df_chunk = GDFT_ALMO_DF_CHUNK;
    cfg->eig_cut = GDFT_ALMO_EIG_CUT;
    cfg->virt_cut = GDFT_ALMO_VIRT_CUT;
    cfg->gap_min = GDFT_ALMO_GAP_MIN;
    cfg->diis_reg = GDFT_ALMO_DIIS_REG;
    cfg->shift_step = GDFT_ALMO_SHIFT_STEP;
    cfg->shift_max = GDFT_ALMO_SHIFT_MAX;
    cfg->damp_init = GDFT_ALMO_DAMP_INIT;
    cfg->damp_step = GDFT_ALMO_DAMP_STEP;
    cfg->damp_max = GDFT_ALMO_DAMP_MAX;
    cfg->osc_de_tol = GDFT_ALMO_OSC_DE_TOL;
    cfg->shift_relax_grad = GDFT_ALMO_SHIFT_RELAX_GRAD;
    cfg->damp_relax_grad = GDFT_ALMO_DAMP_RELAX_GRAD;
    cfg->xc_dens_cut = GDFT_ALMO_XC_DENS_CUT;
    cfg->nthreads = 0;
}

static gdft_almo_cfg almo_resolve_cfg(const gdft_almo_cfg *cfg_in) {
    gdft_almo_cfg def;
    gdft_almo_cfg_init(&def);
    if (!cfg_in)
        return def;
    gdft_almo_cfg c = *cfg_in;
    if (c.scf_tol <= 0.0) c.scf_tol = def.scf_tol;
    if (c.max_iter <= 0) c.max_iter = def.max_iter;
    if (c.diis_space < 0) c.diis_space = def.diis_space;
    if (c.level_shift < 0.0) c.level_shift = def.level_shift;
    if (c.nocv_thresh < 0.0) c.nocv_thresh = def.nocv_thresh;
    if (c.ts_quad_pts <= 0) c.ts_quad_pts = def.ts_quad_pts;
    if (c.df_chunk <= 0) c.df_chunk = def.df_chunk;
    if (c.eig_cut <= 0.0) c.eig_cut = def.eig_cut;
    if (c.virt_cut <= 0.0) c.virt_cut = def.virt_cut;
    if (c.gap_min <= 0.0) c.gap_min = def.gap_min;
    if (c.diis_reg <= 0.0) c.diis_reg = def.diis_reg;
    if (c.shift_step <= 0.0) c.shift_step = def.shift_step;
    if (c.shift_max <= 0.0) c.shift_max = def.shift_max;
    if (c.damp_init <= 0.0) c.damp_init = def.damp_init;
    if (c.damp_step <= 0.0) c.damp_step = def.damp_step;
    if (c.damp_max <= 0.0) c.damp_max = def.damp_max;
    if (c.osc_de_tol <= 0.0) c.osc_de_tol = def.osc_de_tol;
    if (c.shift_relax_grad <= 0.0) c.shift_relax_grad = def.shift_relax_grad;
    if (c.damp_relax_grad <= 0.0) c.damp_relax_grad = def.damp_relax_grad;
    if (c.xc_dens_cut <= 0.0) c.xc_dens_cut = def.xc_dens_cut;
    return c;
}

/* Compute exact Gauss-Legendre quadrature nodes and weights on [0, 1] via Golub-Welsch. */
static int almo_gl_rule(const gdft_blas *bl, int npts, double *nodes, double *weights) {
    if (npts < 1)
        return -1;
    if (npts == 1) {
        nodes[0] = 0.5;
        weights[0] = 1.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *jac = gdft_take_zeros((size_t)((int64_t)npts * npts) * sizeof(double));
    double *w = gdft_take((size_t)npts * sizeof(double));
    if (!jac || !w) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int i = 1; i < npts; i++) {
        const double b = (double)i / sqrt(4.0 * (double)i * (double)i - 1.0);
        jac[(int64_t)(i - 1) * npts + i] = b;
        jac[(int64_t)i * npts + (i - 1)] = b;
    }
    const int rc = gdft_eigh(bl, (int64_t)npts, jac, w);
    if (rc == 0) {
        for (int i = 0; i < npts; i++) {
            nodes[i] = 0.5 * (w[i] + 1.0);
            const double v0 = jac[(int64_t)i * npts + 0];
            weights[i] = v0 * v0;
        }
    }
    gdft_arena_free(mark);
    return rc;
}

/* Compute any requested subset of A^{-1}, A^{-1/2}, and A^{1/2} for symmetric matrix A (n, n). */
static int almo_sym_powers(const gdft_blas *bl, int64_t n, const double *a, double cut,
    double *inv_out, double *inv_sqrt_out, double *sqrt_out) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n;
    double *evecs = gdft_take((size_t)nn * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *scaled = gdft_take((size_t)nn * sizeof(double));
    if (!evecs || !w || !scaled) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++)
            evecs[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
    }
    if (gdft_eigh(bl, n, evecs, w) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    if (inv_out) {
        for (int64_t k = 0; k < n; k++) {
            const double sc = w[k] > cut ? (1.0 / w[k]) : 0.0;
            const double *src = evecs + k * n;
            double *dst = scaled + k * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] = sc * src[j];
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, evecs, n, scaled, n, 0.0, inv_out, n);
    }
    if (inv_sqrt_out) {
        for (int64_t k = 0; k < n; k++) {
            const double sc = w[k] > cut ? (1.0 / sqrt(w[k])) : 0.0;
            const double *src = evecs + k * n;
            double *dst = scaled + k * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] = sc * src[j];
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, evecs, n, scaled, n, 0.0, inv_sqrt_out, n);
    }
    if (sqrt_out) {
        for (int64_t k = 0; k < n; k++) {
            const double sc = w[k] > 0.0 ? sqrt(w[k]) : 0.0;
            const double *src = evecs + k * n;
            double *dst = scaled + k * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] = sc * src[j];
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, evecs, n, scaled, n, 0.0, sqrt_out, n);
    }
    gdft_arena_free(mark);
    return 0;
}

/* Build AO overlap S_d, core Hamiltonian H_d, and nuclear repulsion energy for m. */
static int almo_build_hcore(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl,
    int nthreads, double *S_d, double *H_d, double *enuc_out) {
    GDFT_SPAN_FN("almo");
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao, nn = n * n;
    const int64_t bra_sh[2] = { 0, m->nbas };
    const gdft_mark mark = gdft_arena_mark();
    double *T_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V_d = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!T_d || !V_d) {
        gdft_arena_free(mark);
        return -1;
    }
    const int64_t w1 = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wk = gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wn = gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    memset(S_d, 0, (size_t)nn * sizeof(double));
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->kin, 0, wk, T_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->nuc, 0, wn, V_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);

    int status = 0;
    if (job->nchg > 0 && ci->rinv) {
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cd = gdft_take((size_t)nn * sizeof(double));
        if (!cenv || !cd) {
            status = -1;
        } else {
            memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
            const int64_t wr = gdft_query_work(ci->rinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
            for (int k = 0; k < job->nchg; k++) {
                cenv[4] = job->chg_xyz[3 * k + 0];
                cenv[5] = job->chg_xyz[3 * k + 1];
                cenv[6] = job->chg_xyz[3 * k + 2];
                memset(cd, 0, (size_t)nn * sizeof(double));
                gdft_int_mat(ci->rinv, 0, wr, cd, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n,
                    m->atm, m->natm, m->bas, m->nbas, cenv, nthreads);
                const double qk = job->chg_q[k];
                for (int64_t i = 0; i < nn; i++)
                    V_d[i] -= qk * cd[i];
            }
        }
    }
    if (!status) {
        for (int64_t i = 0; i < nn; i++)
            H_d[i] = T_d[i] + V_d[i];
    }
    if (!status && m->necp) {
        double *core = gdft_take_zeros((size_t)nn * sizeof(double));
        status |= (!core || gdft_ecp_add(m, bl, nthreads, core, job->int_ecpacc));
        if (!status) {
            for (int64_t i = 0; i < nn; i++)
                H_d[i] += core[i];
        }
    }
    double enuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int i = 0; i < m->natm; i++) {
        for (int k = 0; k < job->nchg; k++) {
            const double dx = m->xyz_d[3 * i + 0] - job->chg_xyz[3 * k + 0];
            const double dy = m->xyz_d[3 * i + 1] - job->chg_xyz[3 * k + 1];
            const double dz = m->xyz_d[3 * i + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m->zval[i] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    *enuc_out = enuc;
    gdft_arena_free(mark);
    return status;
}

/* Build closed-shell spin-summed density D = 2 T sigma^{-1} T^T and Cholesky-like factor L = sqrt(2) T sigma^{-1/2}. */
static int almo_build_dm(const gdft_blas *bl, int64_t n, int64_t nocc, double eig_cut,
    const double *S_d, const double *T, double *D_out, double *L_out) {
    GDFT_SPAN_FN("almo");
    const gdft_mark mark = gdft_arena_mark();
    double *ST = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *sigma = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *sig_isq = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    if (!ST || !sigma || !sig_isq) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, S_d, n, T, nocc, 0.0, ST, nocc);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, T, nocc, ST, nocc, 0.0, sigma, nocc);
    if (almo_sym_powers(bl, nocc, sigma, eig_cut, NULL, sig_isq, NULL) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const double s2 = sqrt(2.0);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, nocc, s2, T, nocc, sig_isq, nocc, 0.0, L_out, nocc);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 1.0, L_out, nocc, L_out, nocc, 0.0, D_out, n);
    gdft_arena_free(mark);
    return 0;
}

/* Evaluate AO Fock matrix, optional J/K/Klr/Vxc components, and total closed-shell energy. */
static int almo_eval_fock(const almo_ctx *ctx, const gdft_grid *grid_use, const double *D_d,
    const double *L_occ, int64_t nocc, const double *D_ref_j, const double *J_ref,
    double *J_out, double *K_out, double *Klr_out, double *Vxc_out, double *F_out, double *e_tot_out) {
    GDFT_SPAN_FN("almo");
    const int64_t n = ctx->m->nao, nn = n * n;
    const gdft_blas *bl = ctx->bl;
    const gdft_func *fs = ctx->fs;
    const gdft_wfn *wf = ctx->w_full;
    const gdft_mark mark = gdft_arena_mark();
    double *J = J_out ? J_out : gdft_take_zeros((size_t)nn * sizeof(double));
    double *K = K_out ? K_out : gdft_take_zeros((size_t)nn * sizeof(double));
    double *Klr = Klr_out ? Klr_out : ((fs->hyb_lr != 0.0 && wf->df_lr.store) ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL);
    double *Vxc = Vxc_out ? Vxc_out : gdft_take_zeros((size_t)nn * sizeof(double));
    if (!J || !K || !Vxc || (fs->hyb_lr != 0.0 && wf->df_lr.store && !Klr)) {
        gdft_arena_free(mark);
        return -1;
    }
    memset(J, 0, (size_t)nn * sizeof(double));
    memset(K, 0, (size_t)nn * sizeof(double));
    if (Klr)
        memset(Klr, 0, (size_t)nn * sizeof(double));
    memset(Vxc, 0, (size_t)nn * sizeof(double));

    const int has_hyb = (fs->hyb_x != 0.0 || fs->hyb_lr != 0.0);
    int status = 0;
    if (wf->dfb) {
        const gdft_df_store *j_store = (ctx->df_pk && ctx->df_pk->store) ? ctx->df_pk->store : wf->dfb;
        const gdft_metfac *j_mf = (ctx->df_pk && ctx->df_pk->store) ? &ctx->df_pk->mf : &wf->df.mf;
        const int j_pack = (ctx->df_pk && ctx->df_pk->store) ? ctx->df_pk->pack : wf->df.pack;
        if (D_ref_j && J_ref) {
            double *dD = gdft_take((size_t)nn * sizeof(double));
            if (!dD) {
                gdft_arena_free(mark);
                return -1;
            }
            for (int64_t i = 0; i < nn; i++)
                dD[i] = D_d[i] - D_ref_j[i];
            gdft_df_coul_store(bl, j_store, j_mf, n, j_pack, dD, 1, NULL, J, ctx->nthreads);
            for (int64_t i = 0; i < nn; i++)
                J[i] += J_ref[i];
        } else {
            gdft_df_coul_store(bl, j_store, j_mf, n, j_pack, D_d, 1, NULL, J, ctx->nthreads);
        }
        if (has_hyb && L_occ && nocc > 0) {
            if (fs->hyb_x != 0.0) {
                if (wf->df.pack) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_RUNTIME;
                }
                status |= gdft_df_ex_f_store(bl, wf->df.nfit, n, nocc, wf->dfb, L_occ, ctx->cfg->df_chunk, ctx->nthreads, K);
            }
            if (fs->hyb_lr != 0.0) {
                if (!Klr || !wf->df_lr.store || wf->df_lr.pack) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_RUNTIME;
                }
                status |= gdft_df_ex_f_store(bl, wf->df_lr.nfit, n, nocc, wf->df_lr.store, L_occ, ctx->cfg->df_chunk, ctx->nthreads, Klr);
            }
        }
    } else if (wf->ref && ctx->job->ref) {
        double *jk = gdft_take_zeros((size_t)(2 * nn) * sizeof(double));
        if (!jk) {
            gdft_arena_free(mark);
            return -1;
        }
        ctx->job->ref->fock(wf->ref, 1, has_hyb ? 1 : 0, D_d, jk);
        memcpy(J, jk, (size_t)nn * sizeof(double));
        if (has_hyb)
            memcpy(K, jk + nn, (size_t)nn * sizeof(double));
    } else {
        gdft_arena_free(mark);
        return -1;
    }

    double exc_val = 0.0;
    if (!status && fs->is_dft && grid_use) {
        const double *occ_ptrs[1] = { L_occ };
        const int64_t nel_arr[1] = { nocc };
        double tot[2] = { 0.0, 0.0 };
        const double dens_cut = ctx->job->xc_dens_cut > 0.0 ? ctx->job->xc_dens_cut : ctx->cfg->xc_dens_cut;
        status |= gdft_xc_vpot_cut(&ctx->m->xc_basis, &grid_use->xc_grid, &fs->xc, bl, 1, fs->level,
            D_d, (L_occ && nocc > 0) ? occ_ptrs : NULL, nel_arr, dens_cut, ctx->nthreads, Vxc, tot);
        exc_val = tot[0];
    }

    if (!status) {
        const double kfac = 0.5 * fs->hyb_x;
        const double kfac_lr = 0.5 * fs->hyb_lr;
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0, tr_klr = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            const double dv = D_d[i], hv = ctx->H_d[i], jv = J[i], kv = K[i];
            const double klv = Klr ? Klr[i] : 0.0;
            if (F_out)
                F_out[i] = hv + jv - kfac * kv - kfac_lr * klv + Vxc[i];
            tr_h += dv * hv;
            tr_j += dv * jv;
            tr_k += dv * kv;
            tr_klr += dv * klv;
        }
        if (e_tot_out)
            *e_tot_out = tr_h + 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc_val + ctx->enuc;
    }
    gdft_arena_free(mark);
    return status;
}

/* Build fragment-to-AO mapping and run isolated closed-shell fragment SCF calculations. */
static int almo_run_frags(const gdft_job *job, const gdft_mol *m, int nfrag, const int *frag_id,
    const int *frag_charge, const gdft_almo_cfg *cfg, int nthreads, almo_frag_map *fm,
    double *T_frz, double *frag_e, double *e_iso_out) {
    GDFT_SPAN_FN("almo");
    const int64_t n = m->nao;
    memset(fm, 0, sizeof(*fm));
    fm->nfrag = nfrag;
    fm->nao = n;
    fm->nocc = m->nocc;
    fm->frag_nao = gdft_take_zeros((size_t)nfrag * sizeof(int64_t));
    fm->frag_nocc = gdft_take_zeros((size_t)nfrag * sizeof(int64_t));
    fm->frag_occ_off = gdft_take_zeros((size_t)(nfrag + 1) * sizeof(int64_t));
    fm->frag_ao_off = gdft_take_zeros((size_t)(nfrag + 1) * sizeof(int64_t));
    fm->frag_ao_idx = gdft_take_zeros((size_t)n * sizeof(int64_t));
    if (!fm->frag_nao || !fm->frag_nocc || !fm->frag_occ_off || !fm->frag_ao_off || !fm->frag_ao_idx)
        return GDFT_ERR_ALLOC;

    for (int sh = 0; sh < m->nbas; sh++) {
        const int a = (int)m->sh_atm[sh];
        const int f = frag_id[a];
        const int64_t cnt = m->ao_offs[sh + 1] - m->ao_offs[sh];
        fm->frag_nao[f] += cnt;
    }
    for (int f = 0; f < nfrag; f++)
        fm->frag_ao_off[f + 1] = fm->frag_ao_off[f] + fm->frag_nao[f];

    const gdft_mark mark = gdft_arena_mark();
    int64_t *cur = gdft_take_zeros((size_t)nfrag * sizeof(int64_t));
    int *fz = gdft_take((size_t)m->natm * sizeof(int));
    double *fxyz = gdft_take((size_t)(3 * m->natm) * sizeof(double));
    int *fghost = job->ghost ? gdft_take((size_t)m->natm * sizeof(int)) : NULL;
    if (!cur || !fz || !fxyz || (job->ghost && !fghost)) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    for (int sh = 0; sh < m->nbas; sh++) {
        const int a = (int)m->sh_atm[sh];
        const int f = frag_id[a];
        for (int64_t mu = m->ao_offs[sh]; mu < m->ao_offs[sh + 1]; mu++)
            fm->frag_ao_idx[fm->frag_ao_off[f] + cur[f]++] = mu;
    }

    memset(T_frz, 0, (size_t)(n * m->nocc) * sizeof(double));
    double e_iso = 0.0;
    int64_t occ_off = 0;
    for (int f = 0; f < nfrag; f++) {
        int fnatm = 0;
        for (int a = 0; a < m->natm; a++) {
            if (frag_id[a] == f) {
                fz[fnatm] = job->z[a];
                fxyz[3 * fnatm + 0] = job->xyz[3 * a + 0];
                fxyz[3 * fnatm + 1] = job->xyz[3 * a + 1];
                fxyz[3 * fnatm + 2] = job->xyz[3 * a + 2];
                if (fghost)
                    fghost[fnatm] = job->ghost[a];
                fnatm++;
            }
        }
        if (fnatm == 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_PARAM;
        }
        gdft_job fjob = *job;
        fjob.natm = fnatm;
        fjob.z = fz;
        fjob.xyz = fxyz;
        fjob.ghost = fghost;
        fjob.charge = frag_charge ? frag_charge[f] : 0;
        fjob.smult = 1;
        fjob.unres = 0;
        fjob.rohf = 0;
        fjob.nosymm = 1;
        fjob.scf_err = cfg->scf_tol;
        fjob.scf_maxit = cfg->max_iter;
        fjob.nthreads = nthreads;
        fjob.ck = NULL;
        fjob.ck_path = NULL;
        fjob.on_scf = NULL;
        fjob.on_td = NULL;
        fjob.eps = 0.0;

        gdft_mol fm_mol;
        memset(&fm_mol, 0, sizeof(fm_mol));
        if (gdft_mol_init(&fm_mol, &fjob) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        if (fm_mol.nao != fm->frag_nao[f] || fm_mol.nel[0] != fm_mol.nel[1]) {
            gdft_mol_free(&fm_mol);
            gdft_arena_free(mark);
            return GDFT_ERR_CHARGE_SPIN;
        }
        fm->frag_nocc[f] = fm_mol.nocc;
        fm->frag_occ_off[f] = occ_off;
        if (occ_off + fm_mol.nocc > m->nocc) {
            gdft_mol_free(&fm_mol);
            gdft_arena_free(mark);
            return GDFT_ERR_CHARGE_SPIN;
        }

        gdft_grid fgrid;
        memset(&fgrid, 0, sizeof(fgrid));
        const int is_dft = (fjob.func && fjob.func->is_dft);
        if (is_dft)
            gdft_grid_init_job(&fgrid, &fm_mol, &fjob, 1, nthreads);

        gdft_wfn fw;
        memset(&fw, 0, sizeof(fw));
        gdft_res fres;
        memset(&fres, 0, sizeof(fres));
        double tmark = now_sec();
        const int rc = gdft_scf_run(&fw, &fjob, &fm_mol, is_dft ? &fgrid : NULL, NULL, 0, &fres, &tmark);
        if (rc != 0 || fres.scf_unconv) {
            gdft_wfn_free(&fw, &fjob);
            if (is_dft)
                gdft_grid_free(&fgrid);
            gdft_mol_free(&fm_mol);
            gdft_arena_free(mark);
            return fres.scf_unconv ? GDFT_ERR_NOT_CONVERGED : GDFT_ERR_RUNTIME;
        }

        frag_e[f] = fres.energy;
        e_iso += fres.energy;
        const int64_t nf_ao = fm_mol.nao;
        const int64_t nf_occ = fm_mol.nocc;
        const int64_t ao_base = fm->frag_ao_off[f];
        for (int64_t r = 0; r < nf_ao; r++) {
            const int64_t mu = fm->frag_ao_idx[ao_base + r];
            for (int64_t c = 0; c < nf_occ; c++)
                T_frz[mu * m->nocc + (occ_off + c)] = fw.C[r * fw.nmo + c];
        }
        occ_off += nf_occ;
        gdft_wfn_free(&fw, &fjob);
        if (is_dft)
            gdft_grid_free(&fgrid);
        gdft_mol_free(&fm_mol);
    }
    fm->frag_occ_off[nfrag] = occ_off;
    gdft_arena_free(mark);
    if (occ_off != m->nocc)
        return GDFT_ERR_CHARGE_SPIN;
    *e_iso_out = e_iso;
    return GDFT_OK;
}

/* Form Stoll/Gianinetti projected Fock F_x^proj and overlap S_x^proj, compute Pulay error, and diagonalize. */
static int almo_frag_proj_step(const gdft_blas *bl, int64_t n, int64_t nocc, int x, const almo_frag_map *fm, double eig_cut,
    const double *S_d, const double *F_d, const double *T_cur, double vshift,
    double *C_occ_out, double *C_virt_out, double *eps_occ_out, double *err_x_out, double *grad_x_out) {
    GDFT_SPAN_FN("almo");
    const int64_t nx = fm->frag_nao[x];
    const int64_t nox = fm->frag_nocc[x];
    const int64_t nvx = nx - nox;
    const int64_t occ0 = fm->frag_occ_off[x];
    const int64_t ao0 = fm->frag_ao_off[x];
    const int64_t nbar = nocc - nox;
    const int64_t *ao_x = fm->frag_ao_idx + ao0;

    const gdft_mark mark = gdft_arena_mark();
    double *Q_x = gdft_take_zeros((size_t)(nx * n) * sizeof(double));
    double *S_proj = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *F_proj = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *tmp_qn = gdft_take((size_t)(nx * n) * sizeof(double));
    double *X_x = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *C_raw = gdft_take((size_t)(nx * (nox > 0 ? nox : 1)) * sizeof(double));
    double *SC_raw = gdft_take((size_t)(nx * (nox > 0 ? nox : 1)) * sizeof(double));
    double *M_ov = gdft_take((size_t)((nox > 0 ? nox : 1) * (nox > 0 ? nox : 1)) * sizeof(double));
    double *M_isq = gdft_take((size_t)((nox > 0 ? nox : 1) * (nox > 0 ? nox : 1)) * sizeof(double));
    double *C_norm = gdft_take((size_t)(nx * (nox > 0 ? nox : 1)) * sizeof(double));
    double *D_x = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *t1 = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *t2 = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *F_orth = gdft_take((size_t)(nx * nx) * sizeof(double));
    double *evals = gdft_take((size_t)nx * sizeof(double));
    if (!Q_x || !S_proj || !F_proj || !tmp_qn || !X_x || !C_raw || !SC_raw || !M_ov || !M_isq
        || !C_norm || !D_x || !t1 || !t2 || !F_orth || !evals) {
        gdft_arena_free(mark);
        return -1;
    }

    for (int64_t i = 0; i < nx; i++) {
        Q_x[i * n + ao_x[i]] = 1.0;
        for (int64_t j = 0; j < nx; j++)
            S_proj[i * nx + j] = S_d[ao_x[i] * n + ao_x[j]];
    }

    if (nbar > 0) {
        double *T_bar = gdft_take((size_t)(n * nbar) * sizeof(double));
        double *S_Tbar = gdft_take((size_t)(n * nbar) * sizeof(double));
        double *ST_x = gdft_take((size_t)(nx * nbar) * sizeof(double));
        double *sig_bar = gdft_take((size_t)(nbar * nbar) * sizeof(double));
        double *sig_inv = gdft_take((size_t)(nbar * nbar) * sizeof(double));
        double *W_x = gdft_take((size_t)(nx * nbar) * sizeof(double));
        if (!T_bar || !S_Tbar || !ST_x || !sig_bar || !sig_inv || !W_x) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t r = 0; r < n; r++) {
            int64_t col = 0;
            for (int64_t c = 0; c < nocc; c++) {
                if (c < occ0 || c >= occ0 + nox)
                    T_bar[r * nbar + col++] = T_cur[r * nocc + c];
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nbar, n, 1.0, S_d, n, T_bar, nbar, 0.0, S_Tbar, nbar);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nbar, nbar, n, 1.0, T_bar, nbar, S_Tbar, nbar, 0.0, sig_bar, nbar);
        if (almo_sym_powers(bl, nbar, sig_bar, eig_cut, sig_inv, NULL, NULL) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t i = 0; i < nx; i++)
            memcpy(ST_x + i * nbar, S_Tbar + ao_x[i] * nbar, (size_t)nbar * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nbar, nbar, 1.0, ST_x, nbar, sig_inv, nbar, 0.0, W_x, nbar);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, n, nbar, -1.0, W_x, nbar, T_bar, nbar, 1.0, Q_x, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, nbar, -1.0, W_x, nbar, ST_x, nbar, 1.0, S_proj, nx);
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, n, n, 1.0, Q_x, n, F_d, n, 0.0, tmp_qn, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, n, 1.0, tmp_qn, n, Q_x, n, 0.0, F_proj, nx);
    for (int64_t i = 0; i < nx; i++) {
        for (int64_t j = i + 1; j < nx; j++) {
            const double avg = 0.5 * (F_proj[i * nx + j] + F_proj[j * nx + i]);
            F_proj[i * nx + j] = avg;
            F_proj[j * nx + i] = avg;
        }
    }

    if (almo_sym_powers(bl, nx, S_proj, eig_cut, NULL, X_x, NULL) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    if (nox > 0) {
        for (int64_t i = 0; i < nx; i++) {
            for (int64_t c = 0; c < nox; c++)
                C_raw[i * nox + c] = T_cur[ao_x[i] * nocc + (occ0 + c)];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nox, nx, 1.0, S_proj, nx, C_raw, nox, 0.0, SC_raw, nox);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nox, nox, nx, 1.0, C_raw, nox, SC_raw, nox, 0.0, M_ov, nox);
        if (almo_sym_powers(bl, nox, M_ov, eig_cut, NULL, M_isq, NULL) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nox, nox, 1.0, C_raw, nox, M_isq, nox, 0.0, C_norm, nox);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, nox, 1.0, C_norm, nox, C_norm, nox, 0.0, D_x, nx);
    } else {
        memset(D_x, 0, (size_t)(nx * nx) * sizeof(double));
    }

    /* Pulay commutator residual in orthogonalized fragment basis: X^T (F D S - S D F) X. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, F_proj, nx, D_x, nx, 0.0, t1, nx);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, t1, nx, S_proj, nx, 0.0, t2, nx);
    for (int64_t i = 0; i < nx; i++) {
        for (int64_t j = 0; j < nx; j++)
            t1[i * nx + j] = t2[i * nx + j] - t2[j * nx + i];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, t1, nx, X_x, nx, 0.0, t2, nx);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nx, nx, nx, 1.0, X_x, nx, t2, nx, 0.0, t1, nx);
    double gmax = 0.0;
    for (int64_t i = 0; i < nx * nx; i++) {
        const double av = fabs(t1[i]);
        if (av > gmax)
            gmax = av;
    }
    if (err_x_out)
        memcpy(err_x_out, t1, (size_t)(nx * nx) * sizeof(double));
    if (grad_x_out)
        *grad_x_out = gmax;

    if (vshift > 0.0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, S_proj, nx, D_x, nx, 0.0, t1, nx);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, t1, nx, S_proj, nx, 0.0, t2, nx);
        for (int64_t i = 0; i < nx * nx; i++)
            F_proj[i] += vshift * (S_proj[i] - t2[i]);
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nx, nx, 1.0, F_proj, nx, X_x, nx, 0.0, t1, nx);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nx, nx, nx, 1.0, X_x, nx, t1, nx, 0.0, F_orth, nx);
    if (gdft_eigh(bl, nx, F_orth, evals) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* F_orth holds row-wise eigenvectors; C_all = X_x * F_orth^T has eigenvectors as columns. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, nx, 1.0, X_x, nx, F_orth, nx, 0.0, t1, nx);
    if (C_occ_out && nox > 0) {
        for (int64_t r = 0; r < nx; r++)
            memcpy(C_occ_out + r * nox, t1 + r * nx, (size_t)nox * sizeof(double));
    }
    if (C_virt_out && nvx > 0) {
        for (int64_t r = 0; r < nx; r++)
            memcpy(C_virt_out + r * nvx, t1 + r * nx + nox, (size_t)nvx * sizeof(double));
    }
    if (eps_occ_out && nox > 0)
        memcpy(eps_occ_out, evals, (size_t)nox * sizeof(double));

    gdft_arena_free(mark);
    return 0;
}

/* Self-consistent Stoll/Gianinetti MI-SCF with Pulay DIIS and adaptive anti-oscillation safeguards. */
static int almo_run_miscf(const almo_ctx *ctx, const almo_frag_map *fm, const gdft_almo_cfg *cfg,
    const double *T_frz, const double *D_frz, const double *J_frz, const double *F_frz, double e_frz_tot,
    double *T_mi, double *D_mi, double *F_mi, double *V_mi, double *eps_mi,
    double *e_mi_out, int *iter_out, int *conv_out, double *grad_out) {
    GDFT_SPAN_FN("almo");
    const int64_t n = ctx->m->nao, nn = n * n, nocc = ctx->m->nocc;
    const int nfrag = fm->nfrag, max_it = cfg->max_iter, diis_cap = cfg->diis_space;
    const double tol = cfg->scf_tol;
    int64_t max_nx = 1;
    for (int f = 0; f < nfrag; f++) {
        if (fm->frag_nao[f] > max_nx)
            max_nx = fm->frag_nao[f];
    }

    const int use_two_grid = (ctx->fs->is_dft && ctx->grid && ctx->job->grid_lvl != 1 && ctx->job->grid_lvl < 6);
    gdft_grid cgrid;
    memset(&cgrid, 0, sizeof(cgrid));
    if (use_two_grid)
        gdft_grid_coarse_init(&cgrid, ctx->m, ctx->job, 1, ctx->nthreads);

    const gdft_mark mark = gdft_arena_mark();
    double *L_cur = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *F_cur = gdft_take((size_t)nn * sizeof(double));
    double *F_use = gdft_take((size_t)nn * sizeof(double));
    double *F_prev = gdft_take((size_t)nn * sizeof(double));
    double *D_prev_j = gdft_take((size_t)nn * sizeof(double));
    double *J_prev = gdft_take((size_t)nn * sizeof(double));
    double *J_cur = gdft_take((size_t)nn * sizeof(double));
    double *T_next = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *err_cur = gdft_take_zeros((size_t)nn * sizeof(double));
    double *C_buf = gdft_take((size_t)(max_nx * max_nx) * sizeof(double));
    double *diis_f = diis_cap > 0 ? gdft_take((size_t)((int64_t)diis_cap * nn) * sizeof(double)) : NULL;
    double *diis_e = diis_cap > 0 ? gdft_take((size_t)((int64_t)diis_cap * nn) * sizeof(double)) : NULL;
    const double **f_ptrs = diis_cap > 0 ? gdft_take((size_t)diis_cap * sizeof(double *)) : NULL;
    const double **e_ptrs = diis_cap > 0 ? gdft_take((size_t)diis_cap * sizeof(double *)) : NULL;
    if (!L_cur || !F_cur || !F_use || !F_prev || !D_prev_j || !J_prev || !J_cur || !T_next
        || !err_cur || !C_buf || (diis_cap > 0 && (!diis_f || !diis_e || !f_ptrs || !e_ptrs))) {
        gdft_arena_free(mark);
        if (use_two_grid)
            gdft_grid_free(&cgrid);
        return GDFT_ERR_ALLOC;
    }

    memcpy(T_mi, T_frz, (size_t)(n * nocc) * sizeof(double));
    memcpy(D_prev_j, D_frz, (size_t)nn * sizeof(double));
    memcpy(J_prev, J_frz, (size_t)nn * sizeof(double));
    double e_prev = e_frz_tot, e_cur = e_frz_tot, gmax = 1.0;
    double vshift = cfg->level_shift > 0.0 ? cfg->level_shift : 0.0, damp = 0.0;
    int inc_cnt = 0, diis_cnt = 0, diis_pos = 0, converged = 0, it = 0;
    int use_coarse = use_two_grid, fine_iters = 0, inc_steps = 0;

    for (it = 0; it < max_it; it++) {
        if (it == 0) {
            memcpy(D_mi, D_frz, (size_t)nn * sizeof(double));
            memcpy(F_cur, F_frz, (size_t)nn * sizeof(double));
            e_cur = e_frz_tot;
        } else {
            if (almo_build_dm(ctx->bl, n, nocc, cfg->eig_cut, ctx->S_d, T_mi, D_mi, L_cur) != 0) {
                gdft_arena_free(mark);
                if (use_two_grid)
                    gdft_grid_free(&cgrid);
                return GDFT_ERR_RUNTIME;
            }
            const int do_inc = (inc_steps < 8 && ctx->w_full->dfb != NULL);
            const gdft_grid *g_use = use_coarse ? &cgrid : ctx->grid;
            if (almo_eval_fock(ctx, g_use, D_mi, L_cur, nocc,
                    do_inc ? D_prev_j : NULL, do_inc ? J_prev : NULL,
                    J_cur, NULL, NULL, NULL, F_cur, &e_cur) != 0) {
                gdft_arena_free(mark);
                if (use_two_grid)
                    gdft_grid_free(&cgrid);
                return GDFT_ERR_RUNTIME;
            }
            memcpy(D_prev_j, D_mi, (size_t)nn * sizeof(double));
            memcpy(J_prev, J_cur, (size_t)nn * sizeof(double));
            inc_steps = do_inc ? (inc_steps + 1) : 0;
            if (!use_coarse)
                fine_iters++;
        }

        memset(err_cur, 0, (size_t)nn * sizeof(double));
        gmax = 0.0;
        int64_t eoff = 0;
        for (int f = 0; f < nfrag; f++) {
            double gf = 0.0;
            const int64_t nx = fm->frag_nao[f];
            if (almo_frag_proj_step(ctx->bl, n, nocc, f, fm, cfg->eig_cut, ctx->S_d, F_cur, T_mi, 0.0,
                    NULL, NULL, NULL, err_cur + eoff, &gf) != 0) {
                gdft_arena_free(mark);
                if (use_two_grid)
                    gdft_grid_free(&cgrid);
                return GDFT_ERR_RUNTIME;
            }
            if (gf > gmax)
                gmax = gf;
            eoff += nx * nx;
        }

        if (use_coarse && it > 0 && (gmax < 1e-3 || it >= 6)) {
            use_coarse = 0;
            diis_cnt = 0;
            diis_pos = 0;
            inc_cnt = 0;
            inc_steps = 8;
            e_prev = e_cur;
            continue;
        }

        const double de = fabs(e_cur - e_prev);
        if (!use_coarse && it > 0 && (!use_two_grid || fine_iters >= 2) && gmax < tol && de < tol) {
            converged = 1;
            break;
        }

        if (it > 0 && e_cur > e_prev + cfg->osc_de_tol) {
            inc_cnt++;
            if (inc_cnt >= 2) {
                vshift = vshift < cfg->shift_step ? cfg->shift_step : fmin(vshift + cfg->shift_step, cfg->shift_max);
                damp = damp < cfg->damp_init ? cfg->damp_init : fmin(damp + cfg->damp_step, cfg->damp_max);
                if (inc_cnt >= 4) {
                    diis_cnt = 0;
                    diis_pos = 0;
                }
            }
        } else if (it > 0 && e_cur <= e_prev) {
            inc_cnt = 0;
            if (gmax < cfg->shift_relax_grad && vshift > cfg->level_shift)
                vshift = fmax(cfg->level_shift, 0.5 * vshift);
            if (gmax < cfg->damp_relax_grad)
                damp = 0.0;
        }

        memcpy(F_use, F_cur, (size_t)nn * sizeof(double));
        if (diis_cap > 0) {
            const int slot = diis_cnt < diis_cap ? diis_cnt : diis_pos;
            memcpy(diis_f + (int64_t)slot * nn, F_cur, (size_t)nn * sizeof(double));
            memcpy(diis_e + (int64_t)slot * nn, err_cur, (size_t)nn * sizeof(double));
            if (diis_cnt < diis_cap)
                diis_cnt++;
            diis_pos = (slot + 1) % diis_cap;
            if (diis_cnt >= 2 && damp == 0.0) {
                for (int k = 0; k < diis_cnt; k++) {
                    f_ptrs[k] = diis_f + (int64_t)k * nn;
                    e_ptrs[k] = diis_e + (int64_t)k * nn;
                }
                if (gdft_diis_extrap(ctx->bl, diis_cnt, nn, f_ptrs, NULL, e_ptrs, NULL, 0.0, cfg->diis_reg, F_use, NULL) != 0)
                    memcpy(F_use, F_cur, (size_t)nn * sizeof(double));
            }
        }
        if (damp > 0.0 && it > 0) {
            const double keep = 1.0 - damp;
            for (int64_t i = 0; i < nn; i++)
                F_use[i] = keep * F_use[i] + damp * F_prev[i];
        }
        memcpy(F_prev, F_cur, (size_t)nn * sizeof(double));

        memset(T_next, 0, (size_t)(n * nocc) * sizeof(double));
        for (int f = 0; f < nfrag; f++) {
            const int64_t nx = fm->frag_nao[f], nox = fm->frag_nocc[f];
            const int64_t occ0 = fm->frag_occ_off[f], ao0 = fm->frag_ao_off[f];
            if (almo_frag_proj_step(ctx->bl, n, nocc, f, fm, cfg->eig_cut, ctx->S_d, F_use, T_mi, vshift,
                    C_buf, NULL, NULL, NULL, NULL) != 0) {
                gdft_arena_free(mark);
                if (use_two_grid)
                    gdft_grid_free(&cgrid);
                return GDFT_ERR_RUNTIME;
            }
            for (int64_t r = 0; r < nx; r++) {
                const int64_t mu = fm->frag_ao_idx[ao0 + r];
                for (int64_t c = 0; c < nox; c++)
                    T_next[mu * nocc + (occ0 + c)] = C_buf[r * nox + c];
            }
        }
        memcpy(T_mi, T_next, (size_t)(n * nocc) * sizeof(double));
        e_prev = e_cur;
    }

    if (converged && !use_coarse) {
        memcpy(F_mi, F_cur, (size_t)nn * sizeof(double));
    } else {
        if (almo_build_dm(ctx->bl, n, nocc, cfg->eig_cut, ctx->S_d, T_mi, D_mi, L_cur) != 0
            || almo_eval_fock(ctx, ctx->grid, D_mi, L_cur, nocc, NULL, NULL, NULL, NULL, NULL, NULL, F_mi, &e_cur) != 0) {
            gdft_arena_free(mark);
            if (use_two_grid)
                gdft_grid_free(&cgrid);
            return GDFT_ERR_RUNTIME;
        }
    }
    const int64_t nvirt = n - nocc;
    memset(V_mi, 0, (size_t)(n * (nvirt > 0 ? nvirt : 1)) * sizeof(double));
    int64_t virt_off = 0;
    for (int f = 0; f < nfrag; f++) {
        const int64_t nx = fm->frag_nao[f], nox = fm->frag_nocc[f], nvx = nx - nox;
        const int64_t occ0 = fm->frag_occ_off[f], ao0 = fm->frag_ao_off[f];
        if (almo_frag_proj_step(ctx->bl, n, nocc, f, fm, cfg->eig_cut, ctx->S_d, F_mi, T_mi, 0.0,
                NULL, C_buf, eps_mi + occ0, NULL, NULL) != 0) {
            gdft_arena_free(mark);
            if (use_two_grid)
                gdft_grid_free(&cgrid);
            return GDFT_ERR_RUNTIME;
        }
        for (int64_t r = 0; r < nx; r++) {
            const int64_t mu = fm->frag_ao_idx[ao0 + r];
            for (int64_t c = 0; c < nvx; c++)
                V_mi[mu * nvirt + (virt_off + c)] = C_buf[r * nvx + c];
        }
        virt_off += nvx;
    }

    *e_mi_out = e_cur;
    *iter_out = it + (converged ? 1 : 0);
    *conv_out = converged;
    *grad_out = gmax;
    gdft_arena_free(mark);
    if (use_two_grid)
        gdft_grid_free(&cgrid);
    return GDFT_OK;
}

/* Orthonormalize and Fock-canonicalize a column slice [col0 .. col0 + m) of AO orbital matrix src (n, ld). */
static int almo_cov_canon_block(const gdft_blas *bl, int64_t n, int64_t ld, int64_t col0, int64_t m,
    double cut, const double *S_d, const double *F_mi, const double *src, double *dst, double *eps_out) {
    if (m <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *B = gdft_take((size_t)(n * m) * sizeof(double));
    double *SB = gdft_take((size_t)(n * m) * sizeof(double));
    double *M = gdft_take((size_t)(m * m) * sizeof(double));
    double *Misq = gdft_take((size_t)(m * m) * sizeof(double));
    double *Bh = gdft_take((size_t)(n * m) * sizeof(double));
    double *FBh = gdft_take((size_t)(n * m) * sizeof(double));
    double *Fsub = gdft_take((size_t)(m * m) * sizeof(double));
    double *Bc = gdft_take((size_t)(n * m) * sizeof(double));
    if (!B || !SB || !M || !Misq || !Bh || !FBh || !Fsub || !Bc) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t r = 0; r < n; r++)
        memcpy(B + r * m, src + r * ld + col0, (size_t)m * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, S_d, n, B, m, 0.0, SB, m);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, B, m, SB, m, 0.0, M, m);
    if (almo_sym_powers(bl, m, M, cut, NULL, Misq, NULL) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0, B, m, Misq, m, 0.0, Bh, m);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, F_mi, n, Bh, m, 0.0, FBh, m);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, Bh, m, FBh, m, 0.0, Fsub, m);
    if (gdft_eigh(bl, m, Fsub, eps_out) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, Bh, m, Fsub, m, 0.0, Bc, m);
    for (int64_t r = 0; r < n; r++)
        memcpy(dst + r * ld + col0, Bc + r * m, (size_t)m * sizeof(double));
    gdft_arena_free(mark);
    return 0;
}

/* Compute COV SVD directional charge-transfer energy and electron count for donor x to acceptor y. */
static int almo_cov_pair(const gdft_blas *bl, int64_t nox, int64_t nvy, int64_t nvirt, int64_t occ0,
    int64_t v0, double gap_min, const double *F_ov_all, const double *eps_o, const double *eps_v,
    double *e_out, double *q_out) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t kdim = nox < nvy ? nox : nvy;
    double *F_xy = gdft_take((size_t)(nox * nvy) * sizeof(double));
    double *U_xy = gdft_take((size_t)(nox * nvy) * sizeof(double));
    double *G = gdft_take((size_t)(kdim * kdim) * sizeof(double));
    double *gw = gdft_take((size_t)kdim * sizeof(double));
    double *L_cov = gdft_take((size_t)(nox * kdim) * sizeof(double));
    double *R_cov = gdft_take((size_t)(nvy * kdim) * sizeof(double));
    double *tmp_r = gdft_take((size_t)(nox * kdim) * sizeof(double));
    if (!F_xy || !U_xy || !G || !gw || !L_cov || !R_cov || !tmp_r) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < nox; i++) {
        const double ei = eps_o[occ0 + i];
        for (int64_t a = 0; a < nvy; a++) {
            const double fij = F_ov_all[(occ0 + i) * nvirt + (v0 + a)];
            F_xy[i * nvy + a] = fij;
            const double gap = eps_v[v0 + a] - ei;
            U_xy[i * nvy + a] = gap > gap_min ? (-fij / gap) : 0.0;
        }
    }
    if (nox <= nvy) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nox, nox, nvy, 1.0, U_xy, nvy, U_xy, nvy, 0.0, G, nox);
        if (gdft_eigh(bl, nox, G, gw) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t k = 0; k < nox; k++)
            for (int64_t i = 0; i < nox; i++)
                L_cov[i * kdim + k] = G[k * nox + i];
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nvy, kdim, nox, 1.0, U_xy, nvy, L_cov, kdim, 0.0, R_cov, kdim);
        for (int64_t k = 0; k < kdim; k++) {
            const double sk = gw[k] > 0.0 ? sqrt(gw[k]) : 0.0;
            for (int64_t a = 0; a < nvy; a++)
                R_cov[a * kdim + k] = sk > 1e-14 ? (R_cov[a * kdim + k] / sk) : 0.0;
        }
    } else {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nvy, nvy, nox, 1.0, U_xy, nvy, U_xy, nvy, 0.0, G, nvy);
        if (gdft_eigh(bl, nvy, G, gw) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t k = 0; k < nvy; k++)
            for (int64_t a = 0; a < nvy; a++)
                R_cov[a * kdim + k] = G[k * nvy + a];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nox, kdim, nvy, 1.0, U_xy, nvy, R_cov, kdim, 0.0, L_cov, kdim);
        for (int64_t k = 0; k < kdim; k++) {
            const double sk = gw[k] > 0.0 ? sqrt(gw[k]) : 0.0;
            for (int64_t i = 0; i < nox; i++)
                L_cov[i * kdim + k] = sk > 1e-14 ? (L_cov[i * kdim + k] / sk) : 0.0;
        }
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nox, kdim, nvy, 1.0, F_xy, nvy, R_cov, kdim, 0.0, tmp_r, kdim);
    double e_xy = 0.0, q_xy = 0.0;
    for (int64_t k = 0; k < kdim; k++) {
        if (gw[k] <= 1e-28)
            continue;
        double fk = 0.0, eo = 0.0, ev = 0.0;
        for (int64_t i = 0; i < nox; i++) {
            const double li = L_cov[i * kdim + k];
            fk += li * tmp_r[i * kdim + k];
            eo += li * li * eps_o[occ0 + i];
        }
        for (int64_t a = 0; a < nvy; a++) {
            const double ra = R_cov[a * kdim + k];
            ev += ra * ra * eps_v[v0 + a];
        }
        const double gap = ev - eo;
        if (gap <= gap_min)
            continue;
        const double af = fabs(fk);
        const double th = 0.5 * atan2(2.0 * af, gap);
        const double st = sin(th), ct = cos(th);
        e_xy += 2.0 * (gap * st * st - 2.0 * af * st * ct);
        q_xy += 2.0 * st * st;
    }
    *e_out = e_xy;
    *q_out = q_xy;
    gdft_arena_free(mark);
    return 0;
}

/* Compute COV directional charge-transfer energy and electron transfer matrices (nfrag, nfrag). */
static int almo_cov_decomp(const gdft_blas *bl, const almo_frag_map *fm, const gdft_almo_cfg *cfg,
    const double *S_d, const double *F_mi, const double *T_mi, const double *V_mi, const double *D_mi,
    double *ct_mat, double *ct_q) {
    GDFT_SPAN_FN("almo");
    const int nfrag = fm->nfrag;
    const int64_t n = fm->nao, nocc = fm->nocc, nvirt = n - nocc;
    memset(ct_mat, 0, (size_t)(nfrag * nfrag) * sizeof(double));
    memset(ct_q, 0, (size_t)(nfrag * nfrag) * sizeof(double));
    if (nvirt <= 0 || nocc <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    double *Qt = gdft_take((size_t)(n * n) * sizeof(double));
    double *V_proj = gdft_take((size_t)(n * nvirt) * sizeof(double));
    double *F_V = gdft_take((size_t)(n * nvirt) * sizeof(double));
    double *T_hat = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *eps_o = gdft_take((size_t)nocc * sizeof(double));
    double *V_hat = gdft_take((size_t)(n * nvirt) * sizeof(double));
    double *eps_v = gdft_take((size_t)nvirt * sizeof(double));
    double *F_ov_all = gdft_take((size_t)(nocc * nvirt) * sizeof(double));
    int64_t *virt_off = gdft_take((size_t)(nfrag + 1) * sizeof(int64_t));
    int64_t *virt_cnt = gdft_take((size_t)nfrag * sizeof(int64_t));
    if (!Qt || !V_proj || !F_V || !T_hat || !eps_o || !V_hat || !eps_v || !F_ov_all || !virt_off || !virt_cnt) {
        gdft_arena_free(mark);
        return -1;
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, D_mi, n, S_d, n, 0.0, Qt, n);
    for (int64_t i = 0; i < n; i++)
        Qt[i * n + i] += 1.0;

    virt_off[0] = 0;
    for (int f = 0; f < nfrag; f++) {
        virt_cnt[f] = fm->frag_nao[f] - fm->frag_nocc[f];
        virt_off[f + 1] = virt_off[f] + virt_cnt[f];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nvirt, n, 1.0, Qt, n, V_mi, nvirt, 0.0, V_proj, nvirt);

    for (int f = 0; f < nfrag; f++) {
        if (almo_cov_canon_block(bl, n, nocc, fm->frag_occ_off[f], fm->frag_nocc[f], cfg->eig_cut,
                S_d, F_mi, T_mi, T_hat, eps_o + fm->frag_occ_off[f]) != 0
            || almo_cov_canon_block(bl, n, nvirt, virt_off[f], virt_cnt[f], cfg->virt_cut,
                S_d, F_mi, V_proj, V_hat, eps_v + virt_off[f]) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nvirt, n, 1.0, F_mi, n, V_hat, nvirt, 0.0, F_V, nvirt);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nvirt, n, 1.0, T_hat, nocc, F_V, nvirt, 0.0, F_ov_all, nvirt);

    for (int x = 0; x < nfrag; x++) {
        if (fm->frag_nocc[x] <= 0)
            continue;
        for (int y = 0; y < nfrag; y++) {
            if (x == y || virt_cnt[y] <= 0)
                continue;
            if (almo_cov_pair(bl, fm->frag_nocc[x], virt_cnt[y], nvirt, fm->frag_occ_off[x], virt_off[y],
                    cfg->gap_min, F_ov_all, eps_o, eps_v, &ct_mat[x * nfrag + y], &ct_q[x * nfrag + y]) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

/* Assemble exact transition-state Fock matrix F_ts = int_0^1 F[P_frz + lambda * (P_full - P_frz)] dlambda. */
static int almo_build_fock_ts(const almo_ctx *ctx, int nq, const double *D_frz, const double *D_full,
    const double *J_frz, const double *K_frz, const double *Klr_frz,
    const double *J_full, const double *K_full, const double *Klr_full, double *F_ts) {
    GDFT_SPAN_FN("almo");
    const int64_t n = ctx->m->nao, nn = n * n;
    const double kfac = 0.5 * ctx->fs->hyb_x;
    const double kfac_lr = 0.5 * ctx->fs->hyb_lr;
    for (int64_t i = 0; i < nn; i++) {
        const double j_avg = 0.5 * (J_frz[i] + J_full[i]);
        const double k_avg = 0.5 * (K_frz[i] + K_full[i]);
        const double klr_avg = (Klr_frz && Klr_full) ? 0.5 * (Klr_frz[i] + Klr_full[i]) : 0.0;
        F_ts[i] = ctx->H_d[i] + j_avg - kfac * k_avg - kfac_lr * klr_avg;
    }
    if (!ctx->fs->is_dft || !ctx->grid)
        return 0;

    const gdft_mark qmark = gdft_arena_mark();
    double *nodes = gdft_take((size_t)nq * sizeof(double));
    double *wts = gdft_take((size_t)nq * sizeof(double));
    double *D_lam = gdft_take((size_t)nn * sizeof(double));
    double *V_lam = gdft_take((size_t)nn * sizeof(double));
    if (!nodes || !wts || !D_lam || !V_lam || almo_gl_rule(ctx->bl, nq, nodes, wts) != 0) {
        gdft_arena_free(qmark);
        return -1;
    }
    const double dens_cut = ctx->job->xc_dens_cut > 0.0 ? ctx->job->xc_dens_cut : ctx->cfg->xc_dens_cut;
    const int64_t nel_arr[1] = { ctx->m->nocc };
    for (int q = 0; q < nq; q++) {
        const double lam = nodes[q];
        const double oml = 1.0 - lam;
        for (int64_t i = 0; i < nn; i++)
            D_lam[i] = oml * D_frz[i] + lam * D_full[i];
        memset(V_lam, 0, (size_t)nn * sizeof(double));
        double tot[2] = { 0.0, 0.0 };
        if (gdft_xc_vpot_cut(&ctx->m->xc_basis, &ctx->grid->xc_grid, &ctx->fs->xc, ctx->bl, 1,
                ctx->fs->level, D_lam, NULL, nel_arr, dens_cut, ctx->nthreads, V_lam, tot) != 0) {
            gdft_arena_free(qmark);
            return -1;
        }
        const double wq = wts[q];
        for (int64_t i = 0; i < nn; i++)
            F_ts[i] += wq * V_lam[i];
    }
    gdft_arena_free(qmark);
    return 0;
}

int gdft_ets_nocv(const gdft_blas *bl, int64_t nao, const double *ovlp, const double *dm_frz,
    const double *dm_full, const double *fock_ts, double nocv_thresh, double *nocv_eig, double *nocv_vec,
    double *pair_nu, double *pair_de, int *n_pairs_out, double *e_orb_sum_out, double *trace_out) {
    GDFT_SPAN_FN("almo");
    if (!bl || !ovlp || !dm_frz || !dm_full || !fock_ts || nao <= 0)
        return GDFT_ERR_NULL;

    const int64_t nn = nao * nao;
    const gdft_mark mark = gdft_arena_mark();
    double *S_sq = gdft_take((size_t)nn * sizeof(double));
    double *S_isq = gdft_take((size_t)nn * sizeof(double));
    double *dP = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *M = gdft_take((size_t)nn * sizeof(double));
    double *w = gdft_take((size_t)nao * sizeof(double));
    double *Psi = gdft_take((size_t)nn * sizeof(double));
    double *FPsi = gdft_take((size_t)nn * sizeof(double));
    double *fdiag = gdft_take((size_t)nao * sizeof(double));
    if (!S_sq || !S_isq || !dP || !tmp || !M || !w || !Psi || !FPsi || !fdiag) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    if (almo_sym_powers(bl, nao, ovlp, GDFT_ALMO_EIG_CUT, NULL, S_isq, S_sq) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    for (int64_t i = 0; i < nn; i++)
        dP[i] = dm_full[i] - dm_frz[i];

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, S_sq, nao, dP, nao, 0.0, tmp, nao);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, tmp, nao, S_sq, nao, 0.0, M, nao);
    for (int64_t i = 0; i < nao; i++) {
        for (int64_t j = i + 1; j < nao; j++) {
            const double avg = 0.5 * (M[i * nao + j] + M[j * nao + i]);
            M[i * nao + j] = avg;
            M[j * nao + i] = avg;
        }
    }
    if (gdft_eigh(bl, nao, M, w) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }

    /* M holds row-wise eigenvectors; Psi = S^{-1/2} * M^T holds column-wise AO NOCVs. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nao, 1.0, S_isq, nao, M, nao, 0.0, Psi, nao);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, fock_ts, nao, Psi, nao, 0.0, FPsi, nao);

    double tr = 0.0;
    for (int64_t k = 0; k < nao; k++) {
        tr += w[k];
        double fk = 0.0;
        for (int64_t mu = 0; mu < nao; mu++)
            fk += Psi[mu * nao + k] * FPsi[mu * nao + k];
        fdiag[k] = fk;
    }

    if (nocv_eig)
        memcpy(nocv_eig, w, (size_t)nao * sizeof(double));
    if (nocv_vec)
        memcpy(nocv_vec, Psi, (size_t)nn * sizeof(double));

    const int64_t npairs = nao / 2;
    int n_sig = 0;
    double e_sum = 0.0;
    for (int64_t p = 0; p < npairs; p++) {
        const int64_t pos = nao - 1 - p;
        const int64_t neg = p;
        const double nu = 0.5 * (w[pos] - w[neg]);
        const double de = w[pos] * fdiag[pos] + w[neg] * fdiag[neg];
        if (pair_nu)
            pair_nu[p] = nu;
        if (pair_de)
            pair_de[p] = de;
        e_sum += de;
        if (nu >= nocv_thresh)
            n_sig++;
    }
    if (nao % 2 == 1) {
        const int64_t mid = nao / 2;
        e_sum += w[mid] * fdiag[mid];
    }

    if (n_pairs_out)
        *n_pairs_out = n_sig;
    if (e_orb_sum_out)
        *e_orb_sum_out = e_sum;
    if (trace_out)
        *trace_out = tr;

    gdft_arena_free(mark);
    return GDFT_OK;
}

static int almo_init_df_pk(const gdft_wfn *w_full, const gdft_job *sjob, const gdft_mol *m, gdft_dfit *df_pk) {
    if (!w_full->dfb || w_full->df.pack != 2 || !w_full->schwarz)
        return 0;
    gdft_func pk_func = *sjob->func;
    pk_func.hyb_x = 1.0;
    gdft_job pk_job = *sjob;
    pk_job.func = &pk_func;
    if (gdft_dfit_init(df_pk, &pk_job, m, w_full->schwarz, NULL) != NULL && df_pk->pack == 0)
        return 1;
    gdft_dfit_free(df_pk);
    return 0;
}

static void almo_reset_res(gdft_almo_res *res) {
    gdft_almo_res saved = *res;
    memset(res, 0, sizeof(*res));
    res->frag_e = saved.frag_e;
    res->ct_mat = saved.ct_mat;
    res->ct_q = saved.ct_q;
    res->nocv_eig = saved.nocv_eig;
    res->nocv_vec = saved.nocv_vec;
    res->nocv_pair_nu = saved.nocv_pair_nu;
    res->nocv_pair_de = saved.nocv_pair_de;
    res->dm_frz = saved.dm_frz;
    res->dm_mi = saved.dm_mi;
    res->dm_full = saved.dm_full;
}

int gdft_almo_run(const gdft_job *job, int nfrag, const int *frag_id, const int *frag_charge,
    const gdft_almo_cfg *cfg_in, gdft_almo_res *res) {
    GDFT_SPAN_FN("almo");
    if (!job || !frag_id || !res || !job->bl || !job->ci || !job->func)
        return GDFT_ERR_NULL;
    if (nfrag < 2 || job->natm < nfrag)
        return GDFT_ERR_PARAM;
    if (job->unres || job->rohf || (job->smult > 1))
        return GDFT_ERR_METHOD_COMPAT;

    for (int a = 0; a < job->natm; a++) {
        if (frag_id[a] < 0 || frag_id[a] >= nfrag)
            return GDFT_ERR_PARAM;
    }

    const gdft_almo_cfg cfg = almo_resolve_cfg(cfg_in);
    const int nthreads = cfg.nthreads > 0 ? cfg.nthreads : (job->nthreads > 0 ? job->nthreads : 1);

    /* Preserve caller output buffer pointers before zeroing scalar fields. */
    almo_reset_res(res);

    gdft_job sjob = *job;
    sjob.nosymm = 1;
    sjob.cosx = 0;
    sjob.scf_err = cfg.scf_tol;
    sjob.scf_maxit = cfg.max_iter;
    sjob.nthreads = nthreads;
    sjob.ck = NULL;
    sjob.ck_path = NULL;
    sjob.on_scf = NULL;
    sjob.on_td = NULL;
    sjob.eps = 0.0;

    gdft_mol m;
    memset(&m, 0, sizeof(m));
    if (gdft_mol_init(&m, &sjob) != 0)
        return GDFT_ERR_RUNTIME;

    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = sjob.func->is_dft;
    if (is_dft)
        gdft_grid_init_job(&grid, &m, &sjob, 1, nthreads);

    const int64_t n = m.nao, nn = n * n, nocc = m.nocc, nvirt = n - nocc;
    const gdft_mark amark = gdft_arena_mark();
    double *S_d = gdft_take((size_t)nn * sizeof(double));
    double *H_d = gdft_take((size_t)nn * sizeof(double));
    double *T_frz = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *T_mi = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *V_mi = gdft_take((size_t)(n * (nvirt > 0 ? nvirt : 1)) * sizeof(double));
    double *eps_mi = gdft_take((size_t)nocc * sizeof(double));
    double *L_frz = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *L_full = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *D_frz = gdft_take((size_t)nn * sizeof(double));
    double *D_guess = gdft_take((size_t)nn * sizeof(double));
    double *D_mi = gdft_take((size_t)nn * sizeof(double));
    double *F_frz = gdft_take((size_t)nn * sizeof(double));
    double *F_mi = gdft_take((size_t)nn * sizeof(double));
    double *J_frz = gdft_take((size_t)nn * sizeof(double));
    double *K_frz = gdft_take((size_t)nn * sizeof(double));
    double *J_full = gdft_take((size_t)nn * sizeof(double));
    double *K_full = gdft_take((size_t)nn * sizeof(double));
    double *F_ts = gdft_take((size_t)nn * sizeof(double));
    double *frag_e = gdft_take((size_t)nfrag * sizeof(double));
    double *ct_mat = gdft_take((size_t)(nfrag * nfrag) * sizeof(double));
    double *ct_q = gdft_take((size_t)(nfrag * nfrag) * sizeof(double));
    almo_frag_map fm;
    memset(&fm, 0, sizeof(fm));
    gdft_wfn w_full;
    memset(&w_full, 0, sizeof(w_full));
    gdft_dfit df_pk;
    memset(&df_pk, 0, sizeof(df_pk));
    int has_df_pk = 0;
    gdft_res full_res;
    memset(&full_res, 0, sizeof(full_res));
    double *Klr_frz = NULL, *Klr_full = NULL;
    int status = GDFT_OK;

    if (!S_d || !H_d || !T_frz || !T_mi || !V_mi || !eps_mi || !L_frz || !L_full || !D_frz
        || !D_guess || !D_mi || !F_frz || !F_mi || !J_frz || !K_frz || !J_full || !K_full
        || !F_ts || !frag_e || !ct_mat || !ct_q) {
        status = GDFT_ERR_ALLOC;
        goto cleanup;
    }

    double enuc = 0.0;
    if (almo_build_hcore(&m, &sjob, sjob.bl, nthreads, S_d, H_d, &enuc) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }

    double e_iso = 0.0;
    status = almo_run_frags(&sjob, &m, nfrag, frag_id, frag_charge, &cfg, nthreads, &fm, T_frz, frag_e, &e_iso);
    if (status != GDFT_OK)
        goto cleanup;

    if (almo_build_dm(sjob.bl, n, nocc, cfg.eig_cut, S_d, T_frz, D_frz, L_frz) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }
    memcpy(D_guess, D_frz, (size_t)nn * sizeof(double));
    gdft_warm warm = { .dens = D_guess, .size = nn };
    gdft_job fjob = sjob;
    if (fjob.scf_err > 1e-10)
        fjob.scf_err = 1e-10;
    double mark_t = now_sec();
    status = gdft_scf_run(&w_full, &fjob, &m, is_dft ? &grid : NULL, &warm, 0, &full_res, &mark_t);
    if (status != 0 || full_res.scf_unconv) {
        status = full_res.scf_unconv ? GDFT_ERR_NOT_CONVERGED : GDFT_ERR_RUNTIME;
        goto cleanup;
    }
    if (sjob.func->hyb_lr != 0.0 && w_full.df_lr.store) {
        Klr_frz = gdft_take((size_t)nn * sizeof(double));
        Klr_full = gdft_take((size_t)nn * sizeof(double));
        if (!Klr_frz || !Klr_full) {
            status = GDFT_ERR_ALLOC;
            goto cleanup;
        }
    }

    has_df_pk = almo_init_df_pk(&w_full, &sjob, &m, &df_pk);

    const almo_ctx ctx = {
        .bl = sjob.bl,
        .job = &sjob,
        .cfg = &cfg,
        .m = &m,
        .grid = is_dft ? &grid : NULL,
        .w_full = &w_full,
        .df_pk = has_df_pk ? &df_pk : NULL,
        .fs = sjob.func,
        .S_d = S_d,
        .H_d = H_d,
        .enuc = enuc,
        .nthreads = nthreads,
    };

    double e_frz_tot = 0.0;
    if (almo_eval_fock(&ctx, ctx.grid, D_frz, L_frz, nocc, NULL, NULL, J_frz, K_frz, Klr_frz, NULL, F_frz, &e_frz_tot) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }

    /* Evaluate full SCF components on the exact same Fock/XC grid context for exact sum rules. */
    const double s2 = sqrt(2.0);
    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < nocc; c++)
            L_full[r * nocc + c] = s2 * w_full.C[r * w_full.nmo + c];
    }
    double e_full = 0.0;
    if (almo_eval_fock(&ctx, ctx.grid, w_full.D, L_full, nocc, NULL, NULL, J_full, K_full, Klr_full, NULL, NULL, &e_full) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }

    /* Run locally projected MI-SCF for polarization energy E_pol. */
    double e_mi_tot = 0.0;
    int mi_iter = 0, mi_conv = 0;
    double mi_grad = 0.0;
    status = almo_run_miscf(&ctx, &fm, &cfg, T_frz, D_frz, J_frz, F_frz, e_frz_tot, T_mi, D_mi, F_mi, V_mi, eps_mi,
        &e_mi_tot, &mi_iter, &mi_conv, &mi_grad);
    if (status != GDFT_OK)
        goto cleanup;

    /* Run COV directional charge-transfer decomposition. */
    if (almo_cov_decomp(sjob.bl, &fm, &cfg, S_d, F_mi, T_mi, V_mi, D_mi, ct_mat, ct_q) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }
    double ct_pair_sum = 0.0;
    for (int i = 0; i < nfrag * nfrag; i++)
        ct_pair_sum += ct_mat[i];

    if (almo_build_fock_ts(&ctx, cfg.ts_quad_pts, D_frz, w_full.D, J_frz, K_frz, Klr_frz,
            J_full, K_full, Klr_full, F_ts) != 0) {
        status = GDFT_ERR_RUNTIME;
        goto cleanup;
    }

    int n_nocv_pairs = 0;
    double e_orb_sum = 0.0, nocv_trace = 0.0;
    status = gdft_ets_nocv(sjob.bl, n, S_d, D_frz, w_full.D, F_ts, cfg.nocv_thresh,
        res->nocv_eig, res->nocv_vec, res->nocv_pair_nu, res->nocv_pair_de,
        &n_nocv_pairs, &e_orb_sum, &nocv_trace);
    if (status != GDFT_OK)
        goto cleanup;

    res->e_iso = e_iso;
    res->e_frz_tot = e_frz_tot;
    res->e_mi_tot = e_mi_tot;
    res->e_full = e_full;
    res->e_int = e_full - e_iso;
    res->e_frz = e_frz_tot - e_iso;
    res->e_pol = e_mi_tot - e_frz_tot;
    res->e_ct = e_full - e_mi_tot;
    res->e_ct_ho = res->e_ct - ct_pair_sum;
    res->e_orb = e_full - e_frz_tot;
    res->e_orb_sum = e_orb_sum;
    res->nocv_trace = nocv_trace;
    res->nfrag = nfrag;
    res->nao = n;
    res->nocc = nocc;
    res->mi_iter = mi_iter;
    res->mi_converged = mi_conv;
    res->mi_grad = mi_grad;
    res->n_nocv_pairs = n_nocv_pairs;

    if (res->frag_e)
        memcpy(res->frag_e, frag_e, (size_t)nfrag * sizeof(double));
    if (res->ct_mat)
        memcpy(res->ct_mat, ct_mat, (size_t)(nfrag * nfrag) * sizeof(double));
    if (res->ct_q)
        memcpy(res->ct_q, ct_q, (size_t)(nfrag * nfrag) * sizeof(double));
    if (res->dm_frz)
        memcpy(res->dm_frz, D_frz, (size_t)nn * sizeof(double));
    if (res->dm_mi)
        memcpy(res->dm_mi, D_mi, (size_t)nn * sizeof(double));
    if (res->dm_full)
        memcpy(res->dm_full, w_full.D, (size_t)nn * sizeof(double));

cleanup:
    gdft_arena_free(amark);
    if (has_df_pk)
        gdft_dfit_free(&df_pk);
    gdft_wfn_free(&w_full, &sjob);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}
