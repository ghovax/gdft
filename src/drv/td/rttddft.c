/* Native C11 float64 Real-Time TDDFT (RT-TDDFT) and Ehrenfest dynamics. */
#include "gdft/gdft_rttddft.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_fft.h"
#include "gdft/gdft_fit.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_pg.h"
#include "gdft/gdft_trc.h"
#include "../priv.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define _RT_PI 3.141592653589793238462643383279502884
#define _RT_C_AU 137.035999084
#define _RT_AMU_ME 1822.888486209

enum {
    _RT_ROW_MAJOR = 101,
    _RT_NO_TRANS = 111,
    _RT_TRANS = 112
};

int gdft_xc_vpot_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc,
    const gdft_blas *restrict blas, int64_t nspin, int level, const double *dens, const double *const *occ_ptrs,
    const int64_t *restrict nocc, double dens_cut, int nthreads, double *vpot, double *tot);

typedef struct {
    const gdft_blas *bl;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    const gdft_wfn *wf;
    const gdft_func *fs;
    const double *S;
    const double *H0;
    const double *R_ao;
    const double *X;
    const double *S_half;
    double enuc;
    double eig_cut;
    double norm_cut;
    double im_cut;
    double xc_dens_cut;
    int df_chunk;
    int nthreads;
} rt_ctx;

void gdft_rt_cfg_init(gdft_rt_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dt = GDFT_RT_DT;
    cfg->n_steps = GDFT_RT_NSTEPS;
    cfg->pc_tol = GDFT_RT_PC_TOL;
    cfg->pc_max_iter = GDFT_RT_PC_MAX_ITER;
    cfg->propagator = GDFT_RT_MAGNUS2;
    cfg->field_type = GDFT_FIELD_DELTA;
    cfg->field_amp = GDFT_RT_FIELD_AMP;
    cfg->field_pol[0] = 1.0;
    cfg->field_pol[1] = 0.0;
    cfg->field_pol[2] = 0.0;
    cfg->field_omega = 0.0;
    cfg->field_t0 = 0.0;
    cfg->field_sigma = 1.0;
    cfg->field_chirp = 0.0;
    cfg->field_phase = 0.0;
    cfg->damp_gamma = GDFT_RT_DAMP_GAMMA;
    cfg->ehrenfest = 0;
    cfg->nuc_stride = GDFT_RT_NUC_STRIDE;
    cfg->scf_tol = GDFT_RT_SCF_TOL;
    cfg->df_chunk = GDFT_RT_DF_CHUNK;
    cfg->eig_cut = GDFT_RT_EIG_CUT;
    cfg->norm_cut = GDFT_RT_NORM_CUT;
    cfg->im_cut = GDFT_RT_IM_CUT;
    cfg->xc_dens_cut = GDFT_RT_XC_DENS_CUT;
    cfg->nthreads = 0;
    cfg->vel_init = NULL;
}

static void rt_unit_pol(const double *pol, double norm_cut, double out[3]) {
    if (!pol) {
        out[0] = 1.0;
        out[1] = 0.0;
        out[2] = 0.0;
        return;
    }
    const double nrm = sqrt(pol[0] * pol[0] + pol[1] * pol[1] + pol[2] * pol[2]);
    if (nrm > norm_cut) {
        out[0] = pol[0] / nrm;
        out[1] = pol[1] / nrm;
        out[2] = pol[2] / nrm;
    } else {
        out[0] = 1.0;
        out[1] = 0.0;
        out[2] = 0.0;
    }
}

double gdft_rt_field_eval(const gdft_rt_cfg *cfg, double t, double *e_out) {
    if (e_out) {
        e_out[0] = 0.0;
        e_out[1] = 0.0;
        e_out[2] = 0.0;
    }
    if (!cfg || cfg->field_type == GDFT_FIELD_DELTA)
        return 0.0;
    double pol[3];
    const double norm_cut = cfg->norm_cut > 0.0 ? cfg->norm_cut : GDFT_RT_NORM_CUT;
    rt_unit_pol(cfg->field_pol, norm_cut, pol);
    double amp = 0.0;
    if (cfg->field_type == GDFT_FIELD_GAUSS) {
        const double tau = t - cfg->field_t0;
        const double sig = cfg->field_sigma > 0.0 ? cfg->field_sigma : 1.0;
        const double env = exp(-0.5 * (tau * tau) / (sig * sig));
        const double arg = cfg->field_omega * tau + cfg->field_phase + 0.5 * cfg->field_chirp * tau * tau;
        amp = cfg->field_amp * env * cos(arg);
    } else if (cfg->field_type == GDFT_FIELD_CW) {
        amp = cfg->field_amp * sin(cfg->field_omega * t + cfg->field_phase);
    }
    if (e_out) {
        e_out[0] = amp * pol[0];
        e_out[1] = amp * pol[1];
        e_out[2] = amp * pol[2];
    }
    return fabs(amp);
}

int gdft_rt_spectrum(int64_t n_pts, double dt, const double *dipole, const double *pol,
    double field_amp, double damp_gamma, double *freq_out, double *sigma_out,
    double *strength_out, double *hhg_out) {
    GDFT_SPAN_FN("rttddft");
    if (n_pts < 4 || dt <= 0.0 || !dipole)
        return GDFT_ERR_PARAM;

    const int64_t n_freq = n_pts / 2 + 1;
    const double dw = 2.0 * _RT_PI / ((double)n_pts * dt);
    if (freq_out) {
        for (int64_t m = 0; m < n_freq; m++)
            freq_out[m] = (double)m * dw;
    }

    const int need_abs = (sigma_out != NULL || strength_out != NULL);
    const int need_hhg = (hhg_out != NULL);
    if (!need_abs && !need_hhg)
        return GDFT_OK;

    const gdft_mark mark = gdft_arena_mark();
    double *re = gdft_take((size_t)n_pts * sizeof(double));
    double *im = gdft_take((size_t)n_pts * sizeof(double));
    if (!re || !im) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    if (need_abs) {
        double upol[3];
        rt_unit_pol(pol, GDFT_RT_NORM_CUT, upol);
        const double mu0 = upol[0] * dipole[0] + upol[1] * dipole[1] + upol[2] * dipole[2];
        const double gamma = damp_gamma > 0.0 ? damp_gamma : 0.0;
        for (int64_t k = 0; k < n_pts; k++) {
            const double muk = upol[0] * dipole[3 * k + 0] + upol[1] * dipole[3 * k + 1]
                + upol[2] * dipole[3 * k + 2];
            const double w_end = (k == 0 || k == n_pts - 1) ? 0.5 : 1.0;
            const double damp = gamma > 0.0 ? exp(-gamma * (double)k * dt) : 1.0;
            re[k] = (muk - mu0) * damp * w_end;
            im[k] = 0.0;
        }
        if (gdft_fft1d(n_pts, re, im, 1, 0) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        const double inv_amp = fabs(field_amp) > GDFT_RT_NORM_CUT ? 1.0 / field_amp : 0.0;
        for (int64_t m = 0; m < n_freq; m++) {
            const double w = (double)m * dw;
            const double im_alpha = dt * inv_amp * im[m];
            if (strength_out)
                strength_out[m] = (2.0 * w / _RT_PI) * im_alpha;
            if (sigma_out)
                sigma_out[m] = (4.0 * _RT_PI * w / _RT_C_AU) * im_alpha;
        }
    }

    if (need_hhg) {
        memset(hhg_out, 0, (size_t)n_freq * sizeof(double));
        const double inv_dt2 = 1.0 / (dt * dt);
        const double inv_nm1 = 1.0 / (double)(n_pts - 1);
        for (int c = 0; c < 3; c++) {
            re[0] = 0.0;
            im[0] = 0.0;
            for (int64_t k = 1; k < n_pts - 1; k++) {
                const double acc = (dipole[3 * (k + 1) + c] - 2.0 * dipole[3 * k + c]
                    + dipole[3 * (k - 1) + c]) * inv_dt2;
                const double hann = 0.5 * (1.0 - cos(2.0 * _RT_PI * (double)k * inv_nm1));
                re[k] = acc * hann * dt;
                im[k] = 0.0;
            }
            re[n_pts - 1] = 0.0;
            im[n_pts - 1] = 0.0;
            if (gdft_fft1d(n_pts, re, im, -1, 0) != 0) {
                gdft_arena_free(mark);
                return GDFT_ERR_RUNTIME;
            }
            for (int64_t m = 0; m < n_freq; m++)
                hhg_out[m] += re[m] * re[m] + im[m] * im[m];
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static int rt_build_1e(const gdft_job *job, const gdft_mol *m, int nthreads,
    double *S, double *H0, double *R_ao) {
    GDFT_SPAN_FN("rttddft");
    const int64_t n = m->nao, nn = n * n;
    const int64_t shs[2] = { 0, m->nbas };
    const gdft_cint *ci = job->ci;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    memset(S, 0, (size_t)nn * sizeof(double));
    memset(H0, 0, (size_t)nn * sizeof(double));
    memset(R_ao, 0, (size_t)(3 * nn) * sizeof(double));

    const int64_t ws_s = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(ci->ovlp, 0, ws_s, S, m->ao_offs, shs, shs, 0, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);

    const int64_t ws_t = gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(ci->kin, 0, ws_t, H0, m->ao_offs, shs, shs, 0, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);

    const int64_t ws_v = gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(ci->nuc, 0, ws_v, tmp, m->ao_offs, shs, shs, 0, 1, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    for (int64_t i = 0; i < nn; i++)
        H0[i] += tmp[i];

    if (m->necp) {
        if (gdft_ecp_add(m, job->bl, nthreads, H0, job->int_ecpacc) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
    }

    if (ci->r) {
        const int64_t ws_r = gdft_query_work(ci->r, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
        gdft_int_mat(ci->r, 0, ws_r, R_ao, m->ao_offs, shs, shs, 0, 3, n, n,
            m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static int rt_lowdin(const gdft_blas *bl, int64_t n, const double *S, double eig_cut, double *X, double *S_half) {
    GDFT_SPAN_FN("rttddft");
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *u = gdft_take((size_t)nn * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *scaled = gdft_take((size_t)nn * sizeof(double));
    if (!u || !w || !scaled) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    memcpy(u, S, (size_t)nn * sizeof(double));
    if (gdft_eigh(bl, n, u, w) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    /* gdft_eigh stores eigenvectors as rows of u: S = u^T diag(w) u */
    for (int64_t k = 0; k < n; k++) {
        const double inv_sq = w[k] > eig_cut ? 1.0 / sqrt(w[k]) : 0.0;
        for (int64_t i = 0; i < n; i++)
            scaled[k * n + i] = inv_sq * u[k * n + i];
    }
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, n, n, 1.0, u, n, scaled, n, 0.0, X, n);

    for (int64_t k = 0; k < n; k++) {
        const double sq = w[k] > eig_cut ? sqrt(w[k]) : 0.0;
        for (int64_t i = 0; i < n; i++)
            scaled[k * n + i] = sq * u[k * n + i];
    }
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, n, n, 1.0, u, n, scaled, n, 0.0, S_half, n);

    gdft_arena_free(mark);
    return GDFT_OK;
}

static void rt_congruence(const gdft_blas *bl, int64_t n, const double *T,
    const double *A, double *out, double *tmp) {
    /* out = T^T * A * T (T is symmetric for Lowdin X and S^{1/2}). */
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, n, n, 1.0, T, n, A, n, 0.0, tmp, n);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 1.0, tmp, n, T, n, 0.0, out, n);
}

static void rt_symmetrize(int64_t n, double *re, double *im) {
    for (int64_t i = 0; i < n; i++) {
        if (im)
            im[i * n + i] = 0.0;
        for (int64_t j = i + 1; j < n; j++) {
            const double sr = 0.5 * (re[i * n + j] + re[j * n + i]);
            re[i * n + j] = sr;
            re[j * n + i] = sr;
            if (im) {
                const double ai = 0.5 * (im[i * n + j] - im[j * n + i]);
                im[i * n + j] = ai;
                im[j * n + i] = -ai;
            }
        }
    }
}

static double rt_frob_norm(int64_t nn, const double *a, const double *b) {
    double s = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        s += a[i] * a[i];
        if (b)
            s += b[i] * b[i];
    }
    return sqrt(s);
}

static double rt_frob_diff(int64_t nn, const double *a_re, const double *a_im,
    const double *b_re, const double *b_im) {
    double s = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        const double dr = a_re[i] - b_re[i];
        s += dr * dr;
        if (a_im && b_im) {
            const double di = a_im[i] - b_im[i];
            s += di * di;
        }
    }
    return sqrt(s);
}

/* Form closed-shell density P = 2 C C^dagger from occupied orbitals C = C_re + i C_im (n x o). */
static void rt_mo_dens(const gdft_blas *bl, int64_t n, int64_t o, const double *C_re, const double *C_im,
    double *P_re, double *P_im) {
    const int64_t nn = n * n;
    if (o <= 0) {
        memset(P_re, 0, (size_t)nn * sizeof(double));
        if (P_im)
            memset(P_im, 0, (size_t)nn * sizeof(double));
        return;
    }
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_TRANS, n, n, o, 2.0, C_re, o, C_re, o, 0.0, P_re, n);
    if (C_im)
        bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_TRANS, n, n, o, 2.0, C_im, o, C_im, o, 1.0, P_re, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            const double s = 0.5 * (P_re[i * n + j] + P_re[j * n + i]);
            P_re[i * n + j] = P_re[j * n + i] = s;
        }
    if (P_im) {
        if (C_im) {
            bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_TRANS, n, n, o, 2.0, C_im, o, C_re, o, 0.0, P_im, n);
            for (int64_t i = 0; i < n; i++) {
                P_im[i * n + i] = 0.0;
                for (int64_t j = i + 1; j < n; j++) {
                    const double a = P_im[i * n + j] - P_im[j * n + i];
                    P_im[i * n + j] = a;
                    P_im[j * n + i] = -a;
                }
            }
        } else {
            memset(P_im, 0, (size_t)nn * sizeof(double));
        }
    }
}

/* Factored O(N_aux N^2 N_occ) DF exchange K[P_R] and K[P_I] for pure-state P = 2 C C^dagger. */
static int rt_df_ex_mo(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t o, int chunk,
    const gdft_df_store *dfb, const double *C_re, const double *C_im, int has_im, int nthreads,
    double *K_re, double *K_im) {
    GDFT_SPAN_FN("rttddft");
    const int64_t nn = n * n;
    memset(K_re, 0, (size_t)nn * sizeof(double));
    if (K_im)
        memset(K_im, 0, (size_t)nn * sizeof(double));
    if (nfit <= 0 || !dfb || o <= 0)
        return GDFT_OK;

    const int64_t blk = chunk > 0 ? (int64_t)chunk : (int64_t)GDFT_RT_DF_CHUNK;
    const gdft_mark mark = gdft_arena_mark();
    if (!has_im || !C_im) {
        if (gdft_df_ex_f_store(bl, nfit, n, o, dfb, C_re, blk, nthreads, K_re) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
    } else {
        double *C_ri = gdft_take((size_t)(n * 2 * o) * sizeof(double));
        if (!C_ri) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(C_ri + mu * (2 * o), C_re + mu * o, (size_t)o * sizeof(double));
            memcpy(C_ri + mu * (2 * o) + o, C_im + mu * o, (size_t)o * sizeof(double));
        }
        if (gdft_df_ex_f_store(bl, nfit, n, 2 * o, dfb, C_ri, blk, nthreads, K_re) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
    }
    for (int64_t i = 0; i < nn; i++)
        K_re[i] *= 2.0;

    if (has_im && C_im && K_im) {
        double *M_ir = gdft_take_zeros((size_t)nn * sizeof(double));
        if (!M_ir) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        if (gdft_df_tk_store(bl, dfb, nfit, n, C_im, o, C_re, 1, blk, M_ir, nthreads) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        for (int64_t i = 0; i < n; i++) {
            K_im[i * n + i] = 0.0;
            for (int64_t j = i + 1; j < n; j++) {
                const double a = 2.0 * (M_ir[i * n + j] - M_ir[j * n + i]);
                K_im[i * n + j] = a;
                K_im[j * n + i] = -a;
            }
        }
    }
    gdft_arena_free(mark);
    return GDFT_OK;
}

static void rt_dipole_eval(const rt_ctx *ctx, const double *P_re, double dip_out[3]) {
    const int64_t n = ctx->m->nao, nn = n * n;
    for (int c = 0; c < 3; c++) {
        double nuc = 0.0;
        for (int a = 0; a < ctx->m->natm; a++)
            nuc += (double)ctx->m->zval[a] * ctx->m->xyz_d[3 * a + c];
        double elec = 0.0;
        const double *rc = ctx->R_ao + (int64_t)c * nn;
        for (int64_t i = 0; i < nn; i++)
            elec += P_re[i] * rc[i];
        dip_out[c] = nuc - elec;
    }
}

/* Build complex AO Fock F[P, E(t)] = H0 + E.r + J[P_R] + Vxc[P_R] - (cx/2) K[P_R] - i(cx/2) K[P_I]. */
static int rt_eval_fock(const rt_ctx *ctx, const double *P_re, const double *P_im,
    const double *C_re, const double *C_im, const double efield[3],
    double *F_re, double *F_im, double *e_elec_out) {
    GDFT_SPAN_FN("rttddft");
    const int64_t n = ctx->m->nao, o = ctx->m->nocc, nn = n * n;
    const gdft_blas *bl = ctx->bl;
    const gdft_func *fs = ctx->fs;
    const gdft_wfn *wf = ctx->wf;
    const gdft_mark mark = gdft_arena_mark();

    double *J = gdft_take_zeros((size_t)nn * sizeof(double));
    double *K_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *K_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *Vxc = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!J || !K_re || !K_im || !Vxc) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    const int has_hyb = (fs->hyb_x != 0.0 || fs->hyb_lr != 0.0);
    const int has_im = (P_im != NULL && rt_frob_norm(nn, P_im, NULL) > ctx->im_cut);

    if (wf->dfb) {
        gdft_df_coul_store(bl, wf->dfb, &wf->df.mf, n, wf->df.pack, P_re, 1, NULL, J, ctx->nthreads);
        if (has_hyb) {
            if (fs->hyb_x != 0.0) {
                if (wf->df.pack) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_PARAM;
                }
                if (rt_df_ex_mo(bl, wf->df.nfit, n, o, ctx->df_chunk, wf->dfb, C_re, C_im, has_im, ctx->nthreads, K_re, K_im) != 0) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_RUNTIME;
                }
            }
            if (fs->hyb_lr != 0.0 && wf->df_lr.store) {
                if (wf->df_lr.pack) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_PARAM;
                }
                double *Klr_re = gdft_take_zeros((size_t)nn * sizeof(double));
                double *Klr_im = has_im ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
                if (!Klr_re || (has_im && !Klr_im)) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_ALLOC;
                }
                if (rt_df_ex_mo(bl, wf->df_lr.nfit, n, o, ctx->df_chunk, wf->df_lr.store, C_re, C_im, has_im, ctx->nthreads, Klr_re, Klr_im) != 0) {
                    gdft_arena_free(mark);
                    return GDFT_ERR_RUNTIME;
                }
                const double lr_ratio = fs->hyb_x != 0.0 ? fs->hyb_lr / fs->hyb_x : 1.0;
                for (int64_t i = 0; i < nn; i++) {
                    K_re[i] = (fs->hyb_x != 0.0 ? K_re[i] : 0.0) + lr_ratio * Klr_re[i];
                    if (has_im)
                        K_im[i] = (fs->hyb_x != 0.0 ? K_im[i] : 0.0) + lr_ratio * Klr_im[i];
                }
            }
        }
    } else if (ctx->job->ref && wf->ref) {
        double *jk = gdft_take_zeros((size_t)((has_hyb ? 2 : 1) * nn) * sizeof(double));
        if (!jk) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        ctx->job->ref->fock(wf->ref, 1, has_hyb ? 1 : 0, P_re, jk);
        memcpy(J, jk, (size_t)nn * sizeof(double));
        if (has_hyb)
            memcpy(K_re, jk + nn, (size_t)nn * sizeof(double));
        if (has_hyb && has_im) {
            memset(jk, 0, (size_t)(2 * nn) * sizeof(double));
            ctx->job->ref->fock(wf->ref, 1, 1, P_im, jk);
            memcpy(K_im, jk + nn, (size_t)nn * sizeof(double));
        }
    }

    double exc = 0.0;
    if (fs->is_dft && ctx->grid) {
        const int64_t nel_arr[1] = { ctx->m->nocc };
        double tot[2] = { 0.0, 0.0 };
        if (gdft_xc_vpot_cut(&ctx->m->xc_basis, &ctx->grid->xc_grid, &fs->xc, bl, 1, fs->level,
                P_re, NULL, nel_arr, ctx->xc_dens_cut, ctx->nthreads, Vxc, tot) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        exc = tot[0];
    }

    const double cx = fs->hyb_x != 0.0 ? fs->hyb_x : fs->hyb_lr;
    const double half_cx = 0.5 * cx;
    const double ex = efield ? efield[0] : 0.0;
    const double ey = efield ? efield[1] : 0.0;
    const double ez = efield ? efield[2] : 0.0;
    const double *rx = ctx->R_ao;
    const double *ry = ctx->R_ao + nn;
    const double *rz = ctx->R_ao + 2 * nn;

    double e_core = 0.0, e_j = 0.0, e_k = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        const double h_ext = ctx->H0[i] + ex * rx[i] + ey * ry[i] + ez * rz[i];
        F_re[i] = h_ext + J[i] + Vxc[i] - half_cx * K_re[i];
        F_im[i] = -half_cx * K_im[i];
        e_core += P_re[i] * ctx->H0[i];
        e_j += 0.5 * P_re[i] * J[i];
        if (cx != 0.0) {
            e_k -= 0.25 * cx * P_re[i] * K_re[i];
            if (has_im)
                e_k -= 0.25 * cx * P_im[i] * K_im[i];
        }
    }

    if (e_elec_out) {
        double dip[3];
        rt_dipole_eval(ctx, P_re, dip);
        const double e_field = -(ex * dip[0] + ey * dip[1] + ez * dip[2]);
        *e_elec_out = ctx->enuc + e_core + e_j + e_k + exc + e_field;
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

/* Exact unitary orbital propagation C_out = exp(-i F dt) C in orthonormal basis (n x o). */
static int rt_unitary_mo(const gdft_blas *bl, int64_t n, int64_t o, const double *F_re, const double *F_im,
    double dt, const double *C_re, const double *C_im, double *C_out_re, double *C_out_im) {
    GDFT_SPAN_FN("rttddft");
    if (o <= 0)
        return GDFT_OK;
    const int64_t nn = n * n, no = n * o;
    const gdft_mark mark = gdft_arena_mark();
    double *w = gdft_take((size_t)n * sizeof(double));
    double *tr = gdft_take((size_t)no * sizeof(double));
    double *ti = gdft_take((size_t)no * sizeof(double));
    if (!w || !tr || !ti) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    if (!F_im) {
        double *u = gdft_take((size_t)nn * sizeof(double));
        if (!u) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        memcpy(u, F_re, (size_t)nn * sizeof(double));
        if (gdft_eigh(bl, n, u, w) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, u, n, C_re, o, 0.0, tr, o);
        bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, u, n, C_im, o, 0.0, ti, o);
        for (int64_t j = 0; j < n; j++) {
            const double c = cos(-w[j] * dt), s = sin(-w[j] * dt);
            double *trj = tr + j * o, *tij = ti + j * o;
            for (int64_t k = 0; k < o; k++) {
                const double r = trj[k], im = tij[k];
                trj[k] = c * r - s * im;
                tij[k] = c * im + s * r;
            }
        }
        bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, 1.0, u, n, tr, o, 0.0, C_out_re, o);
        bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, 1.0, u, n, ti, o, 0.0, C_out_im, o);
        gdft_arena_free(mark);
        return GDFT_OK;
    }

    double *vr = gdft_take((size_t)nn * sizeof(double));
    double *vi = gdft_take((size_t)nn * sizeof(double));
    if (!vr || !vi) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    if (gdft_zheev(bl, n, F_re, F_im, w, vr, vi) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }

    /* T = V^dagger * C */
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vr, n, C_re, o, 0.0, tr, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vi, n, C_im, o, 1.0, tr, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vr, n, C_im, o, 0.0, ti, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_TRANS, _RT_NO_TRANS, n, o, n, -1.0, vi, n, C_re, o, 1.0, ti, o);

    for (int64_t j = 0; j < n; j++) {
        const double c = cos(-w[j] * dt), s = sin(-w[j] * dt);
        double *trj = tr + j * o, *tij = ti + j * o;
        for (int64_t k = 0; k < o; k++) {
            const double r = trj[k], im = tij[k];
            trj[k] = c * r - s * im;
            tij[k] = c * im + s * r;
        }
    }

    /* C_out = V * T */
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vr, n, tr, o, 0.0, C_out_re, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, -1.0, vi, n, ti, o, 1.0, C_out_re, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vr, n, ti, o, 0.0, C_out_im, o);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, vi, n, tr, o, 1.0, C_out_im, o);

    gdft_arena_free(mark);
    return GDFT_OK;
}

/* Measure trace error, Hermiticity error, and per-spin idempotency error ||(P'/2)^2 - P'/2||_F. */
static void rt_diagnostics(const rt_ctx *ctx, const double *P_ao_re, const double *P_orth_re,
    const double *P_orth_im, double *trace_err, double *herm_err, double *idemp_err) {
    const int64_t n = ctx->m->nao, nn = n * n;
    double tr = 0.0;
    for (int64_t i = 0; i < nn; i++)
        tr += P_ao_re[i] * ctx->S[i];
    *trace_err = fabs(tr - (double)ctx->m->nelec);

    double h2 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        h2 += P_orth_im[i * n + i] * P_orth_im[i * n + i];
        for (int64_t j = i + 1; j < n; j++) {
            const double dr = P_orth_re[i * n + j] - P_orth_re[j * n + i];
            const double di = P_orth_im[i * n + j] + P_orth_im[j * n + i];
            h2 += 2.0 * (dr * dr + di * di);
        }
    }
    *herm_err = sqrt(h2);

    const gdft_mark mark = gdft_arena_mark();
    double *p2_re = gdft_take((size_t)nn * sizeof(double));
    double *p2_im = gdft_take((size_t)nn * sizeof(double));
    if (p2_re && p2_im) {
        /* (P'/2)^2 = 0.25 * (P_r^2 - P_i^2) + i * 0.25 * (P_r P_i + P_i P_r) */
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 0.25, P_orth_re, n, P_orth_re, n, 0.0, p2_re, n);
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, -0.25, P_orth_im, n, P_orth_im, n, 1.0, p2_re, n);
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 0.25, P_orth_re, n, P_orth_im, n, 0.0, p2_im, n);
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 0.25, P_orth_im, n, P_orth_re, n, 1.0, p2_im, n);
        double id2 = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            const double dr = p2_re[i] - 0.5 * P_orth_re[i];
            const double di = p2_im[i] - 0.5 * P_orth_im[i];
            id2 += dr * dr + di * di;
        }
        *idemp_err = sqrt(id2);
    } else {
        *idemp_err = 0.0;
    }
    gdft_arena_free(mark);
}

/* Second-order Magnus predictor-corrector step t_n to t_n + dt. */
static int rt_step_magnus2(const rt_ctx *ctx, const gdft_rt_cfg *cfg, double t_next,
    const double *C_re, const double *C_im, const double *F_curr_re, const double *F_curr_im,
    const double *F_prev_re, const double *F_prev_im, const double *F_prev2_re, const double *F_prev2_im,
    double *C_next_re, double *C_next_im, double *C_ao_next_re, double *C_ao_next_im,
    double *P_next_re, double *P_next_im, double *P_ao_next_re, double *P_ao_next_im,
    double *F_next_re, double *F_next_im, double *e_next_out, int *unconv_out) {
    GDFT_SPAN_FN("rttddft");
    const int64_t n = ctx->m->nao, o = ctx->m->nocc, nn = n * n;
    const int has_hyb = (ctx->fs->hyb_x != 0.0) || (ctx->fs->hyb_lr != 0.0 && ctx->wf->df_lr.store != NULL);
    const gdft_mark mark = gdft_arena_mark();
    double *F_mid_re = gdft_take((size_t)nn * sizeof(double));
    double *F_mid_im = has_hyb ? gdft_take((size_t)nn * sizeof(double)) : NULL;
    double *F_ao_re = gdft_take((size_t)nn * sizeof(double));
    double *F_ao_im = gdft_take((size_t)nn * sizeof(double));
    double *P_prev_re = gdft_take((size_t)nn * sizeof(double));
    double *P_prev_im = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!F_mid_re || (has_hyb && !F_mid_im) || !F_ao_re || !F_ao_im || !P_prev_re || !P_prev_im || !tmp) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    double e_next[3];
    gdft_rt_field_eval(cfg, t_next, e_next);
    if (F_prev_re && F_prev2_re) {
        for (int64_t i = 0; i < nn; i++)
            F_mid_re[i] = 1.875 * F_curr_re[i] - 1.25 * F_prev_re[i] + 0.375 * F_prev2_re[i];
        if (has_hyb && F_prev_im && F_prev2_im) {
            for (int64_t i = 0; i < nn; i++)
                F_mid_im[i] = 1.875 * F_curr_im[i] - 1.25 * F_prev_im[i] + 0.375 * F_prev2_im[i];
        } else if (has_hyb) {
            memcpy(F_mid_im, F_curr_im, (size_t)nn * sizeof(double));
        }
    } else if (F_prev_re) {
        for (int64_t i = 0; i < nn; i++)
            F_mid_re[i] = 1.5 * F_curr_re[i] - 0.5 * F_prev_re[i];
        if (has_hyb && F_prev_im) {
            for (int64_t i = 0; i < nn; i++)
                F_mid_im[i] = 1.5 * F_curr_im[i] - 0.5 * F_prev_im[i];
        } else if (has_hyb) {
            memcpy(F_mid_im, F_curr_im, (size_t)nn * sizeof(double));
        }
    } else {
        memcpy(F_mid_re, F_curr_re, (size_t)nn * sizeof(double));
        if (has_hyb)
            memcpy(F_mid_im, F_curr_im, (size_t)nn * sizeof(double));
    }

    int converged = 0;
    double e_elec = 0.0;
    for (int it = 0; it < cfg->pc_max_iter; it++) {
        if (rt_unitary_mo(ctx->bl, n, o, F_mid_re, has_hyb ? F_mid_im : NULL, cfg->dt, C_re, C_im, C_next_re, C_next_im) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_re, o, 0.0, C_ao_next_re, o);
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_im, o, 0.0, C_ao_next_im, o);
        rt_mo_dens(ctx->bl, n, o, C_ao_next_re, C_ao_next_im, P_ao_next_re, has_hyb ? P_ao_next_im : NULL);
        rt_mo_dens(ctx->bl, n, o, C_next_re, C_next_im, P_next_re, P_next_im);

        if (rt_eval_fock(ctx, P_ao_next_re, has_hyb ? P_ao_next_im : NULL, C_ao_next_re,
                has_hyb ? C_ao_next_im : NULL, e_next, F_ao_re, F_ao_im, &e_elec) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        rt_congruence(ctx->bl, n, ctx->X, F_ao_re, F_next_re, tmp);
        if (has_hyb) {
            rt_congruence(ctx->bl, n, ctx->X, F_ao_im, F_next_im, tmp);
            rt_symmetrize(n, F_next_re, F_next_im);
        } else {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i + 1; j < n; j++) {
                    const double s = 0.5 * (F_next_re[i * n + j] + F_next_re[j * n + i]);
                    F_next_re[i * n + j] = F_next_re[j * n + i] = s;
                }
            memset(F_next_im, 0, (size_t)nn * sizeof(double));
        }

        double f_diff2 = 0.0;
        if (has_hyb) {
            for (int64_t i = 0; i < nn; i++) {
                const double nr = 0.5 * (F_curr_re[i] + F_next_re[i]);
                const double ni = 0.5 * (F_curr_im[i] + F_next_im[i]);
                const double dr = nr - F_mid_re[i];
                const double di = ni - F_mid_im[i];
                f_diff2 += dr * dr + di * di;
                F_mid_re[i] = nr;
                F_mid_im[i] = ni;
            }
        } else {
            for (int64_t i = 0; i < nn; i++) {
                const double nr = 0.5 * (F_curr_re[i] + F_next_re[i]);
                const double dr = nr - F_mid_re[i];
                f_diff2 += dr * dr;
                F_mid_re[i] = nr;
            }
        }
        const double p_diff = (it > 0) ? rt_frob_diff(nn, P_next_re, P_next_im, P_prev_re, P_prev_im) : 1.0;
        memcpy(P_prev_re, P_next_re, (size_t)nn * sizeof(double));
        memcpy(P_prev_im, P_next_im, (size_t)nn * sizeof(double));

        if (sqrt(f_diff2) < cfg->pc_tol || (it > 0 && p_diff < cfg->pc_tol)) {
            converged = 1;
            break;
        }
    }
    if (!has_hyb)
        rt_mo_dens(ctx->bl, n, o, C_ao_next_re, C_ao_next_im, P_ao_next_re, P_ao_next_im);

    if (e_next_out)
        *e_next_out = e_elec;
    if (unconv_out && !converged)
        (*unconv_out)++;
    gdft_arena_free(mark);
    return GDFT_OK;
}

/* Enforced Time-Reversal Symmetry (ETRS) step t_n to t_n + dt. */
static int rt_step_etrs(const rt_ctx *ctx, const gdft_rt_cfg *cfg, double t_next,
    const double *C_re, const double *C_im, const double *F_curr_re, const double *F_curr_im,
    double *C_next_re, double *C_next_im, double *C_ao_next_re, double *C_ao_next_im,
    double *P_next_re, double *P_next_im, double *P_ao_next_re, double *P_ao_next_im,
    double *F_next_re, double *F_next_im, double *e_next_out, int *unconv_out) {
    GDFT_SPAN_FN("rttddft");
    const int64_t n = ctx->m->nao, o = ctx->m->nocc, nn = n * n, no = n * o;
    const int has_hyb = (ctx->fs->hyb_x != 0.0) || (ctx->fs->hyb_lr != 0.0 && ctx->wf->df_lr.store != NULL);
    const gdft_mark mark = gdft_arena_mark();
    double *C_half_re = gdft_take((size_t)no * sizeof(double));
    double *C_half_im = gdft_take((size_t)no * sizeof(double));
    double *P_prev_re = gdft_take((size_t)nn * sizeof(double));
    double *P_prev_im = gdft_take((size_t)nn * sizeof(double));
    double *F_ao_re = gdft_take((size_t)nn * sizeof(double));
    double *F_ao_im = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!C_half_re || !C_half_im || !P_prev_re || !P_prev_im || !F_ao_re || !F_ao_im || !tmp) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }

    if (rt_unitary_mo(ctx->bl, n, o, F_curr_re, has_hyb ? F_curr_im : NULL, 0.5 * cfg->dt, C_re, C_im, C_half_re, C_half_im) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    if (rt_unitary_mo(ctx->bl, n, o, F_curr_re, has_hyb ? F_curr_im : NULL, 0.5 * cfg->dt, C_half_re, C_half_im, C_next_re, C_next_im) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_re, o, 0.0, C_ao_next_re, o);
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_im, o, 0.0, C_ao_next_im, o);
    rt_mo_dens(ctx->bl, n, o, C_next_re, C_next_im, P_prev_re, P_prev_im);
    rt_mo_dens(ctx->bl, n, o, C_ao_next_re, C_ao_next_im, P_ao_next_re, P_ao_next_im);

    double e_next[3];
    gdft_rt_field_eval(cfg, t_next, e_next);
    double e_elec = 0.0;
    if (rt_eval_fock(ctx, P_ao_next_re, P_ao_next_im, C_ao_next_re, C_ao_next_im, e_next, F_ao_re, F_ao_im, &e_elec) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    rt_congruence(ctx->bl, n, ctx->X, F_ao_re, F_next_re, tmp);
    rt_congruence(ctx->bl, n, ctx->X, F_ao_im, F_next_im, tmp);
    rt_symmetrize(n, F_next_re, F_next_im);

    int converged = 0;
    for (int it = 0; it < cfg->pc_max_iter; it++) {
        if (rt_unitary_mo(ctx->bl, n, o, F_next_re, has_hyb ? F_next_im : NULL, 0.5 * cfg->dt, C_half_re, C_half_im, C_next_re, C_next_im) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_re, o, 0.0, C_ao_next_re, o);
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_next_im, o, 0.0, C_ao_next_im, o);
        rt_mo_dens(ctx->bl, n, o, C_next_re, C_next_im, P_next_re, P_next_im);
        rt_mo_dens(ctx->bl, n, o, C_ao_next_re, C_ao_next_im, P_ao_next_re, P_ao_next_im);

        if (rt_eval_fock(ctx, P_ao_next_re, P_ao_next_im, C_ao_next_re, C_ao_next_im, e_next, F_ao_re, F_ao_im, &e_elec) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        rt_congruence(ctx->bl, n, ctx->X, F_ao_re, F_next_re, tmp);
        rt_congruence(ctx->bl, n, ctx->X, F_ao_im, F_next_im, tmp);
        rt_symmetrize(n, F_next_re, F_next_im);

        const double p_diff = rt_frob_diff(nn, P_next_re, P_next_im, P_prev_re, P_prev_im);
        memcpy(P_prev_re, P_next_re, (size_t)nn * sizeof(double));
        memcpy(P_prev_im, P_next_im, (size_t)nn * sizeof(double));
        if (p_diff < cfg->pc_tol) {
            converged = 1;
            break;
        }
    }

    if (e_next_out)
        *e_next_out = e_elec;
    if (unconv_out && !converged)
        (*unconv_out)++;
    gdft_arena_free(mark);
    return GDFT_OK;
}

/* Ehrenfest nuclear gradient dE/dR from complex AO density P and AO Fock F. */
static int rt_ehrenfest_grad(const rt_ctx *ctx, const double *P_ao_re, const double *P_ao_im,
    const double *P_orth_re, const double *F_ao_re, const double *F_ao_im,
    const double efield[3], double *grad) {
    GDFT_SPAN_FN("rttddft");
    const gdft_mol *m = ctx->m;
    const gdft_blas *bl = ctx->bl;
    const gdft_func *fs = ctx->fs;
    const int64_t n = m->nao, nn = n * n;
    memset(grad, 0, (size_t)(3 * m->natm) * sizeof(double));

    /* Nuclear repulsion and nuclear electric-field force. */
    for (int a = 0; a < m->natm; a++) {
        const double ax = m->xyz_d[3 * a + 0], ay = m->xyz_d[3 * a + 1], az = m->xyz_d[3 * a + 2];
        const double za = (double)m->zval[a];
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (int b = 0; b < m->natm; b++) {
            if (b == a)
                continue;
            const double dx = ax - m->xyz_d[3 * b + 0];
            const double dy = ay - m->xyz_d[3 * b + 1];
            const double dz = az - m->xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r3 = (za * (double)m->zval[b]) / (r2 * sqrt(r2));
            gx -= inv_r3 * dx;
            gy -= inv_r3 * dy;
            gz -= inv_r3 * dz;
        }
        grad[3 * a + 0] += gx - (efield ? za * efield[0] : 0.0);
        grad[3 * a + 1] += gy - (efield ? za * efield[1] : 0.0);
        grad[3 * a + 2] += gz - (efield ? za * efield[2] : 0.0);
    }

    const gdft_mark mark = gdft_arena_mark();
    /* Energy-weighted Pulay density W = 0.5 * Re(P F P). */
    double *pf_re = gdft_take((size_t)nn * sizeof(double));
    double *pf_im = gdft_take((size_t)nn * sizeof(double));
    double *W = gdft_take((size_t)nn * sizeof(double));
    if (!pf_re || !pf_im || !W) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 1.0, P_ao_re, n, F_ao_re, n, 0.0, pf_re, n);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, -1.0, P_ao_im, n, F_ao_im, n, 1.0, pf_re, n);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 1.0, P_ao_re, n, F_ao_im, n, 0.0, pf_im, n);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 1.0, P_ao_im, n, F_ao_re, n, 1.0, pf_im, n);

    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, 0.5, pf_re, n, P_ao_re, n, 0.0, W, n);
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, n, n, -0.5, pf_im, n, P_ao_im, n, 1.0, W, n);
    rt_symmetrize(n, W, NULL);

    if (gdft_grad_1e(ctx->job, m, P_ao_re, W, ctx->nthreads, grad) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }

    /* Natural-orbital factorization of P_R for DF exchange gradient. */
    double *u = gdft_take((size_t)nn * sizeof(double));
    double *ev = gdft_take((size_t)n * sizeof(double));
    double *no_ao = gdft_take((size_t)nn * sizeof(double));
    double *no_occ = gdft_take((size_t)nn * sizeof(double));
    if (!u || !ev || !no_ao || !no_occ) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    memcpy(u, P_orth_re, (size_t)nn * sizeof(double));
    if (gdft_eigh(bl, n, u, ev) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    /* Columns of no_ao = X * u^T (u rows are eigenvectors). */
    bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_TRANS, n, n, n, 1.0, ctx->X, n, u, n, 0.0, no_ao, n);
    int64_t n_pos = 0;
    for (int64_t k = 0; k < n; k++) {
        if (ev[k] > ctx->eig_cut)
            n_pos++;
    }
    if (n_pos > 0) {
        int64_t col = 0;
        for (int64_t k = 0; k < n; k++) {
            if (ev[k] > ctx->eig_cut) {
                const double sc = sqrt(ev[k]);
                for (int64_t mu = 0; mu < n; mu++)
                    no_occ[mu * n_pos + col] = sc * no_ao[mu * n + k];
                col++;
            }
        }
    }
    const double *occ_ptrs[1] = { n_pos > 0 ? no_occ : NULL };
    const int64_t nel[1] = { n_pos };

    if (ctx->wf->dfb) {
        double *two = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
        if (!two) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        if (gdft_dfit_grad(&ctx->wf->df, ctx->job, m, ctx->wf->schwarz, P_ao_re, occ_ptrs, nel, 1, two) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        if (ctx->wf->df_lr.store && fs->hyb_lr != 0.0) {
            if (gdft_dfit_grad_lr(&ctx->wf->df_lr, ctx->job, m, ctx->wf->schwarz, occ_ptrs, nel, 1, fs->hyb_lr, two) != 0) {
                gdft_arena_free(mark);
                return GDFT_ERR_RUNTIME;
            }
        }
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += two[i];
    } else if (ctx->job->ref && ctx->wf->ref) {
        ctx->job->ref->grad(ctx->wf->ref, P_ao_re, fs->hyb_x, 0, grad);
    }

    if (fs->is_dft && ctx->grid) {
        int64_t *fn_atm = gdft_take((size_t)n * sizeof(int64_t));
        if (!fn_atm) {
            gdft_arena_free(mark);
            return GDFT_ERR_ALLOC;
        }
        for (int64_t mu = 0; mu < n; mu++)
            fn_atm[mu] = m->sh_atm[m->ao_sh[mu]];
        const int64_t *own_g = ctx->grid->blks + ctx->grid->nblk + 1;
        if (gdft_xc_grad_mol(&m->xc_basis, &ctx->grid->xc_grid, &fs->xc, bl, 1, fs->level,
                m->natm, fn_atm, own_g, P_ao_re, NULL, NULL, nel, ctx->nthreads, grad) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        if (m->natm > 1 && ctx->grid->npt > 0) {
            const int64_t np = ctx->grid->npt;
            const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
            const double *rad_wts = ctx->grid->wts + np;
            const double *inv_dist = ctx->grid->wts + 2 * np;
            const double *adj = inv_dist + nn_atm;
            double *fields = gdft_take((size_t)(5 * np) * sizeof(double));
            double *rho = gdft_take((size_t)np * sizeof(double));
            double *sig = gdft_take_zeros((size_t)np * sizeof(double));
            double *tau = gdft_take_zeros((size_t)np * sizeof(double));
            double *exc = gdft_take_zeros((size_t)np * sizeof(double));
            double *vr = gdft_take_zeros((size_t)np * sizeof(double));
            double *vs = gdft_take_zeros((size_t)np * sizeof(double));
            double *vt = gdft_take_zeros((size_t)np * sizeof(double));
            if (!fields || !rho || !sig || !tau || !exc || !vr || !vs || !vt) {
                gdft_arena_free(mark);
                return GDFT_ERR_ALLOC;
            }
            if (gdft_xc_dens(&m->xc_basis, &ctx->grid->xc_grid, bl, 1, fs->level, P_ao_re,
                    ctx->nthreads, fields) == 0) {
                for (int64_t p = 0; p < np; p++) {
                    rho[p] = fields[p] > 0.0 ? fields[p] : 0.0;
                    if (fs->level >= 1) {
                        const double gx = fields[np + p], gy = fields[2 * np + p], gz = fields[3 * np + p];
                        sig[p] = gx * gx + gy * gy + gz * gz;
                    }
                    if (fs->level == 2)
                        tau[p] = fields[4 * np + p] > 0.0 ? fields[4 * np + p] : 0.0;
                }
                gdft_xc_eval(&fs->xc, 1, np, rho, sig, tau, exc, vr, vs, vt, ctx->nthreads);
                for (int64_t p = 0; p < np; p++)
                    exc[p] *= rho[p];
                gdft_becke_grad(ctx->grid->pts, own_g, rad_wts, np, m->xyz_f, m->natm,
                    inv_dist, adj, 3, exc, grad, ctx->nthreads);
            }
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}

static double rt_kin_energy(int natm, const double *mass, const double *vel) {
    double ek = 0.0;
    for (int a = 0; a < natm; a++) {
        const double vx = vel[3 * a + 0], vy = vel[3 * a + 1], vz = vel[3 * a + 2];
        ek += 0.5 * mass[a] * (vx * vx + vy * vy + vz * vz);
    }
    return ek;
}

/* Rebuild molecular geometry, grid, DF tensors, and 1e operators after a nuclear Ehrenfest step. */
static int rt_rebuild_geom(const gdft_job *sjob, const double *xyz_new, int is_dft, int nthreads,
    gdft_mol *m, gdft_grid *grid, gdft_wfn *wf, rt_ctx *ctx, double *schwarz_buf,
    double *S, double *H0, double *R_ao, double *X, double *S_half) {
    GDFT_SPAN_FN("rttddft");
    gdft_wfn_free(wf, sjob);
    if (is_dft)
        gdft_grid_free(grid);
    gdft_mol_free(m);

    gdft_job njob = *sjob;
    njob.xyz = xyz_new;
    memset(m, 0, sizeof(*m));
    if (gdft_mol_init(m, &njob) != 0)
        return GDFT_ERR_RUNTIME;
    if (is_dft) {
        memset(grid, 0, sizeof(*grid));
        gdft_grid_init_job(grid, m, &njob, 1, nthreads);
    }

    memset(wf, 0, sizeof(*wf));
    wf->n = m->nao;
    wf->nmo = m->nao;
    const int has_hyb = (njob.func->hyb_x != 0.0 || njob.func->hyb_lr != 0.0);

    /* Rebuild Schwarz screening and DF tensors matching SCF without re-converging SCF. */
    const int64_t nsh = m->nbas;
    const int64_t npairs = nsh * (nsh + 1) / 2;
    const gdft_mark smark = gdft_arena_mark();
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    if (!sh0 || !sh1) {
        gdft_arena_free(smark);
        return GDFT_ERR_ALLOC;
    }
    int64_t pidx = 0;
    for (int64_t i = 0; i < nsh; i++)
        for (int64_t j = 0; j <= i; j++) {
            sh0[pidx] = i;
            sh1[pidx] = j;
            pidx++;
        }
    const int64_t ws = gdft_query_work(njob.ci->eri, 4, m->atm, m->natm, m->bas, m->nbas, m->env);
    memset(schwarz_buf, 0, (size_t)(nsh * nsh) * sizeof(double));
    gdft_schwarz(njob.ci->eri, 0, ws, schwarz_buf, m->ao_offs, sh0, sh1, npairs, nsh,
        m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_arena_free(smark);
    wf->schwarz = schwarz_buf;

    if (!njob.ref && njob.aux && njob.naux > 0) {
        if (has_hyb)
            wf->dfb = gdft_dfit_init(&wf->df, &njob, m, schwarz_buf, NULL);
        else
            wf->dfb = gdft_dfit_init(&wf->df, &njob, m, schwarz_buf, &(gdft_dfit_opts) { .mode = GDFT_DFIT_PACK });
        if (!wf->dfb) {
            wf->schwarz = NULL;
            return GDFT_ERR_RUNTIME;
        }
        if (njob.func->hyb_lr != 0.0 && njob.func->omega > 0.0) {
            if (!gdft_dfit_init(&wf->df_lr, &njob, m, schwarz_buf, &(gdft_dfit_opts) { .omega = njob.func->omega })) {
                wf->schwarz = NULL;
                return GDFT_ERR_RUNTIME;
            }
        }
    } else if (njob.ref) {
        wf->tbls.atm = m->atm;
        wf->tbls.natm = m->natm;
        wf->tbls.bas = m->bas;
        wf->tbls.nbas = m->nbas;
        wf->tbls.env = m->env;
        wf->tbls.ao_offs = m->ao_offs;
        wf->tbls.sh_atm = m->sh_atm;
        wf->ref = njob.ref->open(&wf->tbls, njob.ci, schwarz_buf, is_dft, nthreads);
    }

    if (rt_build_1e(&njob, m, nthreads, S, H0, R_ao) != 0)
        return GDFT_ERR_RUNTIME;
    if (rt_lowdin(njob.bl, m->nao, S, ctx->eig_cut, X, S_half) != 0)
        return GDFT_ERR_RUNTIME;

    ctx->m = m;
    ctx->grid = is_dft ? grid : NULL;
    ctx->wf = wf;
    ctx->enuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    return GDFT_OK;
}

static int rt_apply_kick(const rt_ctx *ctx, const gdft_rt_cfg *cfg,
    double *C_orth_re, double *C_orth_im, double *C_ao_re, double *C_ao_im,
    double *C_next_re, double *C_next_im, double *P_orth_re, double *P_orth_im,
    double *P_ao_re, double *P_ao_im, double *tmp) {
    if (cfg->field_type != GDFT_FIELD_DELTA || fabs(cfg->field_amp) <= 0.0)
        return GDFT_OK;
    const int64_t n = ctx->m->nao, o = ctx->m->nocc, nn = n * n, no = n * o;
    const gdft_mark mark = gdft_arena_mark();
    double *kick_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *kick_orth = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!kick_ao || !kick_orth) {
        gdft_arena_free(mark);
        return GDFT_ERR_ALLOC;
    }
    double upol[3];
    rt_unit_pol(cfg->field_pol, cfg->norm_cut, upol);
    for (int64_t i = 0; i < nn; i++) {
        kick_ao[i] = cfg->field_amp
            * (upol[0] * ctx->R_ao[i] + upol[1] * ctx->R_ao[nn + i] + upol[2] * ctx->R_ao[2 * nn + i]);
    }
    rt_congruence(ctx->bl, n, ctx->X, kick_ao, kick_orth, tmp);
    rt_symmetrize(n, kick_orth, NULL);
    const int st = rt_unitary_mo(ctx->bl, n, o, kick_orth, NULL, 1.0,
        C_orth_re, C_orth_im, C_next_re, C_next_im);
    gdft_arena_free(mark);
    if (st != 0)
        return st;
    memcpy(C_orth_re, C_next_re, (size_t)no * sizeof(double));
    memcpy(C_orth_im, C_next_im, (size_t)no * sizeof(double));
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_orth_re, o, 0.0, C_ao_re, o);
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->X, n, C_orth_im, o, 0.0, C_ao_im, o);
    rt_mo_dens(ctx->bl, n, o, C_orth_re, C_orth_im, P_orth_re, P_orth_im);
    rt_mo_dens(ctx->bl, n, o, C_ao_re, C_ao_im, P_ao_re, P_ao_im);
    return GDFT_OK;
}

static void rt_record_step(const rt_ctx *ctx, const gdft_rt_cfg *cfg, gdft_rt_res *res,
    int64_t step, double t_now, double e_elec, double e_kin, const double e_vec[3],
    const double *P_ao_re, const double *P_orth_re, const double *P_orth_im,
    const double *xyz, const double *vel, double *dip_buf,
    double *max_tr, double *max_herm, double *max_idemp) {
    double tr_e = 0.0, h_e = 0.0, id_e = 0.0;
    rt_diagnostics(ctx, P_ao_re, P_orth_re, P_orth_im, &tr_e, &h_e, &id_e);
    *max_tr = fmax(*max_tr, tr_e);
    *max_herm = fmax(*max_herm, h_e);
    *max_idemp = fmax(*max_idemp, id_e);
    rt_dipole_eval(ctx, P_ao_re, dip_buf + 3 * step);
    if (res->time)
        res->time[step] = t_now;
    if (res->energy)
        res->energy[step] = e_elec;
    if (res->kin_energy)
        res->kin_energy[step] = e_kin;
    if (res->field) {
        res->field[3 * step + 0] = e_vec[0];
        res->field[3 * step + 1] = e_vec[1];
        res->field[3 * step + 2] = e_vec[2];
    }
    if (cfg->ehrenfest) {
        const int dof = 3 * ctx->m->natm;
        if (res->xyz_traj)
            memcpy(res->xyz_traj + step * dof, xyz, (size_t)dof * sizeof(double));
        if (res->vel_traj)
            memcpy(res->vel_traj + step * dof, vel, (size_t)dof * sizeof(double));
    }
}

static int rt_ehrenfest_step(const gdft_job *sjob, const gdft_rt_cfg *cfg, int is_dft, int nthreads,
    gdft_mol *m, gdft_grid *grid, gdft_wfn *wf, rt_ctx *ctx, double *schwarz_buf,
    int *owns_schwarz_in_arena, const double e_vec[3],
    double *S, double *H0, double *R_ao, double *X, double *S_half,
    const double *C_orth_re, const double *C_orth_im, double *C_ao_re, double *C_ao_im,
    const double *P_orth_re, double *P_ao_re, double *P_ao_im, double *F_ao_re, double *F_ao_im,
    double *F_orth_re, double *F_orth_im, double *tmp,
    double *xyz, double *vel, double *grad, const double *mass,
    double *e_elec_out, double *e_kin_out) {
    const int natm = m->natm;
    const int64_t n = m->nao, o = m->nocc;
    const double dt_nuc = cfg->dt * (double)cfg->nuc_stride;
    for (int a = 0; a < natm; a++) {
        const double inv_m = 1.0 / mass[a];
        for (int c = 0; c < 3; c++) {
            vel[3 * a + c] -= 0.5 * dt_nuc * grad[3 * a + c] * inv_m;
            xyz[3 * a + c] += dt_nuc * vel[3 * a + c];
        }
    }
    if (*owns_schwarz_in_arena)
        wf->schwarz = NULL;
    int st = rt_rebuild_geom(sjob, xyz, is_dft, nthreads, m, grid, wf, ctx, schwarz_buf,
        S, H0, R_ao, X, S_half);
    *owns_schwarz_in_arena = 1;
    if (st != 0)
        return st;
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, X, n, C_orth_re, o, 0.0, C_ao_re, o);
    ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, X, n, C_orth_im, o, 0.0, C_ao_im, o);
    rt_mo_dens(ctx->bl, n, o, C_ao_re, C_ao_im, P_ao_re, P_ao_im);
    st = rt_eval_fock(ctx, P_ao_re, P_ao_im, C_ao_re, C_ao_im, e_vec, F_ao_re, F_ao_im, e_elec_out);
    if (st != 0)
        return st;
    rt_congruence(ctx->bl, n, X, F_ao_re, F_orth_re, tmp);
    rt_congruence(ctx->bl, n, X, F_ao_im, F_orth_im, tmp);
    rt_symmetrize(n, F_orth_re, F_orth_im);
    st = rt_ehrenfest_grad(ctx, P_ao_re, P_ao_im, P_orth_re, F_ao_re, F_ao_im, e_vec, grad);
    if (st != 0)
        return st;
    for (int a = 0; a < natm; a++) {
        const double inv_m = 1.0 / mass[a];
        for (int c = 0; c < 3; c++)
            vel[3 * a + c] -= 0.5 * dt_nuc * grad[3 * a + c] * inv_m;
    }
    *e_kin_out = rt_kin_energy(natm, mass, vel);
    return GDFT_OK;
}

static int rt_validate_cfg(const gdft_rt_cfg *cfg_in, gdft_rt_cfg *cfg) {
    if (cfg_in)
        *cfg = *cfg_in;
    else
        gdft_rt_cfg_init(cfg);
    if (cfg->dt <= 0.0 || cfg->n_steps < 0 || cfg->pc_max_iter <= 0 || cfg->pc_tol <= 0.0)
        return GDFT_ERR_PARAM;
    if (cfg->propagator != GDFT_RT_MAGNUS2 && cfg->propagator != GDFT_RT_ETRS)
        return GDFT_ERR_PARAM;
    if (cfg->field_type != GDFT_FIELD_DELTA && cfg->field_type != GDFT_FIELD_GAUSS && cfg->field_type != GDFT_FIELD_CW)
        return GDFT_ERR_PARAM;
    if (cfg->nuc_stride <= 0)
        cfg->nuc_stride = GDFT_RT_NUC_STRIDE;
    if (cfg->scf_tol <= 0.0)
        cfg->scf_tol = GDFT_RT_SCF_TOL;
    if (cfg->df_chunk <= 0)
        cfg->df_chunk = GDFT_RT_DF_CHUNK;
    if (cfg->eig_cut <= 0.0)
        cfg->eig_cut = GDFT_RT_EIG_CUT;
    if (cfg->norm_cut <= 0.0)
        cfg->norm_cut = GDFT_RT_NORM_CUT;
    if (cfg->im_cut <= 0.0)
        cfg->im_cut = GDFT_RT_IM_CUT;
    if (cfg->xc_dens_cut <= 0.0)
        cfg->xc_dens_cut = GDFT_RT_XC_DENS_CUT;
    return GDFT_OK;
}

static int rt_df_pk_init(gdft_wfn *wf, const gdft_job *sjob, const gdft_mol *m) {
    if (!wf->dfb || wf->df.pack == 0)
        return GDFT_OK;
    gdft_func pk_func = *sjob->func;
    gdft_job pk_job = *sjob;
    pk_func.hyb_x = 1.0;
    pk_job.func = &pk_func;
    gdft_dfit_free(&wf->df);
    wf->dfb = gdft_dfit_init(&wf->df, &pk_job, m, wf->schwarz, NULL);
    return wf->dfb ? GDFT_OK : GDFT_ERR_ALLOC;
}

static void rt_reset_res(gdft_rt_res *res) {
    double *out_time = res->time, *out_dipole = res->dipole, *out_energy = res->energy;
    double *out_kin = res->kin_energy, *out_field = res->field, *out_freq = res->freq;
    double *out_sigma = res->sigma, *out_strength = res->strength, *out_hhg = res->hhg;
    double *out_dm_re = res->dm_re, *out_dm_im = res->dm_im;
    double *out_xyz = res->xyz_traj, *out_vel = res->vel_traj;
    memset(res, 0, sizeof(*res));
    res->time = out_time;
    res->dipole = out_dipole;
    res->energy = out_energy;
    res->kin_energy = out_kin;
    res->field = out_field;
    res->freq = out_freq;
    res->sigma = out_sigma;
    res->strength = out_strength;
    res->hhg = out_hhg;
    res->dm_re = out_dm_re;
    res->dm_im = out_dm_im;
    res->xyz_traj = out_xyz;
    res->vel_traj = out_vel;
}

static int rt_init_state(const rt_ctx *ctx, const gdft_rt_cfg *cfg,
    double *C_orth_re, double *C_orth_im, double *C_ao_re, double *C_ao_im,
    double *C_next_re, double *C_next_im, double *P_orth_re, double *P_orth_im,
    double *P_ao_re, double *P_ao_im, double *F_ao_re, double *F_ao_im,
    double *F_orth_re, double *F_orth_im, double *tmp,
    double *xyz, double *vel, double *grad, double *mass,
    double e0_vec[3], double *e_elec_out, double *e_kin_out) {
    const int64_t n = ctx->m->nao, o = ctx->m->nocc;
    const int natm = ctx->m->natm, dof = 3 * natm;
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t i = 0; i < o; i++)
            C_ao_re[mu * o + i] = ctx->wf->C[mu * ctx->wf->nmo + i];
    if (o > 0)
        ctx->bl->dgemm(_RT_ROW_MAJOR, _RT_NO_TRANS, _RT_NO_TRANS, n, o, n, 1.0, ctx->S_half, n, C_ao_re, o, 0.0, C_orth_re, o);
    rt_mo_dens(ctx->bl, n, o, C_ao_re, C_ao_im, P_ao_re, P_ao_im);
    rt_mo_dens(ctx->bl, n, o, C_orth_re, C_orth_im, P_orth_re, P_orth_im);

    int status = rt_apply_kick(ctx, cfg, C_orth_re, C_orth_im, C_ao_re, C_ao_im,
        C_next_re, C_next_im, P_orth_re, P_orth_im, P_ao_re, P_ao_im, tmp);
    if (status != 0)
        return status;
    gdft_rt_field_eval(cfg, 0.0, e0_vec);
    status = rt_eval_fock(ctx, P_ao_re, P_ao_im, C_ao_re, C_ao_im, e0_vec, F_ao_re, F_ao_im, e_elec_out);
    if (status != 0)
        return status;
    rt_congruence(ctx->bl, n, ctx->X, F_ao_re, F_orth_re, tmp);
    rt_congruence(ctx->bl, n, ctx->X, F_ao_im, F_orth_im, tmp);
    rt_symmetrize(n, F_orth_re, F_orth_im);
    *e_kin_out = 0.0;
    if (cfg->ehrenfest) {
        memcpy(xyz, ctx->m->xyz_d, (size_t)dof * sizeof(double));
        for (int a = 0; a < natm; a++) {
            const double m_amu = gdft_pg_mass(ctx->m->z[a]);
            mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * _RT_AMU_ME;
        }
        if (cfg->vel_init)
            memcpy(vel, cfg->vel_init, (size_t)dof * sizeof(double));
        *e_kin_out = rt_kin_energy(natm, mass, vel);
        status = rt_ehrenfest_grad(ctx, P_ao_re, P_ao_im, P_orth_re, F_ao_re, F_ao_im, e0_vec, grad);
    }
    return status;
}

int gdft_rt_run(const gdft_job *job, const gdft_rt_cfg *cfg_in, gdft_rt_res *res) {
    GDFT_SPAN_FN("rttddft");
    if (!job || !res || !job->bl || !job->ci || !job->func)
        return GDFT_ERR_PARAM;
    if (job->unres || job->rohf || job->smult > 1)
        return GDFT_ERR_METHOD_COMPAT;

    gdft_rt_cfg cfg;
    if (rt_validate_cfg(cfg_in, &cfg) != GDFT_OK)
        return GDFT_ERR_PARAM;

    const int nthreads = cfg.nthreads > 0 ? cfg.nthreads : (job->nthreads > 0 ? job->nthreads : 1);
    rt_reset_res(res);

    gdft_job sjob = *job;
    sjob.nosymm = 1;
    sjob.cosx = 0;
    sjob.scf_err = cfg.scf_tol;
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

    gdft_wfn wf;
    memset(&wf, 0, sizeof(wf));
    gdft_res scf_res;
    memset(&scf_res, 0, sizeof(scf_res));
    double mark_t = now_sec();
    int status = gdft_scf_run(&wf, &sjob, &m, is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark_t);
    if (status != 0 || scf_res.scf_unconv) {
        gdft_wfn_free(&wf, &sjob);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return scf_res.scf_unconv ? GDFT_ERR_NOT_CONVERGED : GDFT_ERR_RUNTIME;
    }
    if (rt_df_pk_init(&wf, &sjob, &m) != GDFT_OK) {
        gdft_wfn_free(&wf, &sjob);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return GDFT_ERR_ALLOC;
    }

    const int64_t n = m.nao, o = m.nocc, nn = n * n, no = n * o, n_pts = cfg.n_steps + 1;
    const int64_t n_freq = n_pts / 2 + 1;
    const int natm = m.natm;
    const int dof = 3 * natm;

    int owns_schwarz_in_arena = 0;
    const gdft_mark amark = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *H0 = gdft_take((size_t)nn * sizeof(double));
    double *R_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *X = gdft_take((size_t)nn * sizeof(double));
    double *S_half = gdft_take((size_t)nn * sizeof(double));
    double *C_orth_re = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *C_orth_im = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *C_ao_re = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *C_ao_im = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *C_next_re = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *C_next_im = gdft_take_zeros((size_t)(no > 0 ? no : 1) * sizeof(double));
    double *P_orth_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_orth_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_ao_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_ao_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_next_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_next_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_orth_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_orth_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_next_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_next_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_ao_re = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_ao_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *dip_buf = res->dipole ? res->dipole : gdft_take((size_t)(3 * n_pts) * sizeof(double));
    double *xyz = cfg.ehrenfest ? gdft_take((size_t)dof * sizeof(double)) : NULL;
    double *vel = cfg.ehrenfest ? gdft_take_zeros((size_t)dof * sizeof(double)) : NULL;
    double *grad = cfg.ehrenfest ? gdft_take_zeros((size_t)dof * sizeof(double)) : NULL;
    double *mass = cfg.ehrenfest ? gdft_take((size_t)natm * sizeof(double)) : NULL;
    double *schwarz_buf = cfg.ehrenfest ? gdft_take_zeros((size_t)((int64_t)m.nbas * (int64_t)m.nbas) * sizeof(double)) : NULL;

    if (!S || !H0 || !R_ao || !X || !S_half || !C_orth_re || !C_orth_im || !C_ao_re || !C_ao_im
        || !C_next_re || !C_next_im || !P_orth_re || !P_orth_im || !P_ao_re || !P_ao_im
        || !P_next_re || !P_next_im || !F_orth_re || !F_orth_im || !F_next_re || !F_next_im
        || !F_ao_re || !F_ao_im || !tmp || !dip_buf
        || (cfg.ehrenfest && (!xyz || !vel || !grad || !mass || !schwarz_buf))) {
        status = GDFT_ERR_ALLOC;
        goto cleanup;
    }

    status = rt_build_1e(&sjob, &m, nthreads, S, H0, R_ao);
    if (status == 0)
        status = rt_lowdin(sjob.bl, n, S, cfg.eig_cut, X, S_half);
    if (status != 0)
        goto cleanup;

    rt_ctx ctx;
    ctx.bl = sjob.bl;
    ctx.job = &sjob;
    ctx.m = &m;
    ctx.grid = is_dft ? &grid : NULL;
    ctx.wf = &wf;
    ctx.fs = sjob.func;
    ctx.S = S;
    ctx.H0 = H0;
    ctx.R_ao = R_ao;
    ctx.X = X;
    ctx.S_half = S_half;
    ctx.enuc = gdft_enuc(m.natm, m.zval, m.xyz_d);
    ctx.eig_cut = cfg.eig_cut;
    ctx.norm_cut = cfg.norm_cut;
    ctx.im_cut = cfg.im_cut;
    ctx.xc_dens_cut = cfg.xc_dens_cut;
    ctx.df_chunk = cfg.df_chunk;
    ctx.nthreads = nthreads;

    double e0_vec[3], e_elec = 0.0, e_kin = 0.0;
    status = rt_init_state(&ctx, &cfg, C_orth_re, C_orth_im, C_ao_re, C_ao_im,
        C_next_re, C_next_im, P_orth_re, P_orth_im, P_ao_re, P_ao_im,
        F_ao_re, F_ao_im, F_orth_re, F_orth_im, tmp, xyz, vel, grad, mass,
        e0_vec, &e_elec, &e_kin);
    if (status != 0)
        goto cleanup;

    const double e_tot0 = e_elec + e_kin;
    double max_edrift = 0.0, max_tr = 0.0, max_herm = 0.0, max_idemp = 0.0;
    int pc_unconv = 0;

    double *F_prev_re = gdft_take((size_t)nn * sizeof(double));
    double *F_prev_im = gdft_take((size_t)nn * sizeof(double));
    double *F_prev2_re = gdft_take((size_t)nn * sizeof(double));
    double *F_prev2_im = gdft_take((size_t)nn * sizeof(double));
    if (!F_prev_re || !F_prev_im || !F_prev2_re || !F_prev2_im) {
        status = GDFT_ERR_ALLOC;
        goto cleanup;
    }
    int hist_cnt = 0;

    rt_record_step(&ctx, &cfg, res, 0, 0.0, e_elec, e_kin, e0_vec,
        P_ao_re, P_orth_re, P_orth_im, xyz, vel, dip_buf, &max_tr, &max_herm, &max_idemp);

    for (int64_t step = 1; step <= cfg.n_steps; step++) {
        const double t_next = (double)step * cfg.dt;
        if (cfg.propagator == GDFT_RT_MAGNUS2) {
            status = rt_step_magnus2(&ctx, &cfg, t_next, C_orth_re, C_orth_im, F_orth_re, F_orth_im,
                hist_cnt >= 1 ? F_prev_re : NULL, hist_cnt >= 1 ? F_prev_im : NULL,
                hist_cnt >= 2 ? F_prev2_re : NULL, hist_cnt >= 2 ? F_prev2_im : NULL,
                C_next_re, C_next_im, C_ao_re, C_ao_im, P_next_re, P_next_im,
                P_ao_re, P_ao_im, F_next_re, F_next_im, &e_elec, &pc_unconv);
        } else {
            status = rt_step_etrs(&ctx, &cfg, t_next, C_orth_re, C_orth_im, F_orth_re, F_orth_im,
                C_next_re, C_next_im, C_ao_re, C_ao_im, P_next_re, P_next_im,
                P_ao_re, P_ao_im, F_next_re, F_next_im, &e_elec, &pc_unconv);
        }
        if (status != 0)
            break;

        if (hist_cnt >= 1) {
            memcpy(F_prev2_re, F_prev_re, (size_t)nn * sizeof(double));
            memcpy(F_prev2_im, F_prev_im, (size_t)nn * sizeof(double));
        }
        memcpy(F_prev_re, F_orth_re, (size_t)nn * sizeof(double));
        memcpy(F_prev_im, F_orth_im, (size_t)nn * sizeof(double));
        if (hist_cnt < 2)
            hist_cnt++;
        if (no > 0) {
            memcpy(C_orth_re, C_next_re, (size_t)no * sizeof(double));
            memcpy(C_orth_im, C_next_im, (size_t)no * sizeof(double));
        }
        memcpy(P_orth_re, P_next_re, (size_t)nn * sizeof(double));
        memcpy(P_orth_im, P_next_im, (size_t)nn * sizeof(double));
        memcpy(F_orth_re, F_next_re, (size_t)nn * sizeof(double));
        memcpy(F_orth_im, F_next_im, (size_t)nn * sizeof(double));

        double e_vec[3];
        gdft_rt_field_eval(&cfg, t_next, e_vec);

        if (cfg.ehrenfest && (step % cfg.nuc_stride == 0)) {
            status = rt_ehrenfest_step(&sjob, &cfg, is_dft, nthreads, &m, &grid, &wf, &ctx,
                schwarz_buf, &owns_schwarz_in_arena, e_vec, S, H0, R_ao, X, S_half,
                C_orth_re, C_orth_im, C_ao_re, C_ao_im, P_orth_re, P_ao_re, P_ao_im,
                F_ao_re, F_ao_im, F_orth_re, F_orth_im, tmp, xyz, vel, grad, mass, &e_elec, &e_kin);
            if (status != 0)
                break;
            hist_cnt = 0;
        }
        max_edrift = fmax(max_edrift, fabs((e_elec + e_kin) - e_tot0));
        rt_record_step(&ctx, &cfg, res, step, t_next, e_elec, e_kin, e_vec,
            P_ao_re, P_orth_re, P_orth_im, xyz, vel, dip_buf, &max_tr, &max_herm, &max_idemp);
    }

    if (status == 0) {
        if (res->dm_re)
            memcpy(res->dm_re, P_ao_re, (size_t)nn * sizeof(double));
        if (res->dm_im)
            memcpy(res->dm_im, P_ao_im, (size_t)nn * sizeof(double));
        if (n_pts >= 4 && (res->freq || res->sigma || res->strength || res->hhg)) {
            status = gdft_rt_spectrum(n_pts, cfg.dt, dip_buf, cfg.field_pol, cfg.field_amp,
                cfg.damp_gamma, res->freq, res->sigma, res->strength, res->hhg);
        }
    }

    res->nao = n;
    res->nocc = m.nocc;
    res->n_steps = cfg.n_steps;
    res->n_freq = n_freq;
    res->e_init = e_tot0;
    res->e_final = e_elec + e_kin;
    res->max_energy_drift = max_edrift;
    res->max_trace_err = max_tr;
    res->max_herm_err = max_herm;
    res->max_idemp_err = max_idemp;
    res->pc_unconv_steps = pc_unconv;

cleanup:
    if (owns_schwarz_in_arena)
        wf.schwarz = NULL;
    gdft_arena_free(amark);
    gdft_wfn_free(&wf, &sjob);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}
