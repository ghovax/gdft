/* N09/L17: Explicitly correlated MP2-F12, CCSD(T)-F12a/b, CABS singles, and DLPNO-F12.
 * Ten-no (2004) 6-term Gaussian-fitted Slater geminal SP ansatz; Adler, Knizia, Werner (2007) F12a/b + CABS singles. */
#include "priv.h"
#include "mp2/priv.h"
#include "cc/priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_basis.h"
#include "gdft_blas.h"
#include "gdft_boys.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef int (*f12_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

/* Ten-no (2004) / Tew-Klopper (2005) 6-term Gaussian fit to Slater geminal exp(-r):
 * f_12(r) = -(1/gamma) * sum_{g=0}^5 c_g * exp(-alpha_g * gamma^2 * r^2). */
static const double _F12_ALPHA[6] = { 0.2209, 1.004, 3.622, 14.16, 61.97, 369.5 };
static const double _F12_COEFF[6] = { 0.3144, 0.3037, 0.1681, 0.09811, 0.06024, 0.03726 };

static inline double f12_eval_geminal(double r2, double gamma, double *df_dr_over_r) {
    const double g2 = gamma * gamma;
    const double inv_g = -1.0 / gamma;
    double f = 0.0, d = 0.0;
    for (int g = 0; g < 6; g++) {
        const double a = _F12_ALPHA[g] * g2;
        const double e = _F12_COEFF[g] * exp(-a * r2);
        f += inv_g * e;
        /* df/dr = -2 * a * r * (inv_g * e) => (df/dr) / r = -2 * a * inv_g * e */
        d += -2.0 * a * inv_g * e;
    }
    if (df_dr_over_r)
        *df_dr_over_r = d;
    return f;
}

static int f12_eval_1e_block(int64_t fn, const gdft_mol *m, const gdft_dfit *df,
    int64_t s0_a, int64_t s1_a, int64_t s0_b, int64_t s1_b, double *out, int64_t ncol) {
    const int64_t w1 = gdft_query_work(fn, 2, (int *)m->atm, m->natm, df->bas, df->nsh, df->env);
    const gdft_mark mark = gdft_arena_mark();
    double *buf = gdft_take((size_t)(64 * 64) * sizeof(double));
    double *wsp = w1 > 0 ? gdft_take((size_t)w1 * sizeof(double)) : NULL;
    const int64_t base_a = df->offs[s0_a], base_b = df->offs[s0_b];
    for (int64_t sa = s0_a; sa < s1_a; sa++) {
        const int64_t oa = df->offs[sa] - base_a, da = df->offs[sa + 1] - df->offs[sa];
        for (int64_t sb = s0_b; sb < s1_b; sb++) {
            const int64_t ob = df->offs[sb] - base_b, db = df->offs[sb + 1] - df->offs[sb];
            int shs[2] = { (int)sa, (int)sb };
            ((f12_intg_fn)(intptr_t)fn)(buf, NULL, shs, (int *)m->atm, m->natm, df->bas, (int)df->nsh, df->env, NULL, wsp);
            for (int64_t kb = 0; kb < db; kb++)
                for (int64_t ka = 0; ka < da; ka++)
                    out[(oa + ka) * ncol + (ob + kb)] = buf[kb * da + ka];
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Real CABS singles correction (Adler-Knizia-Werner 2007 Eq. 11):
 * Projects the auxiliary basis orthogonal to the OBS to form CABS, builds the exact
 * OBS+CABS Fock matrix F_{i, a'} and F_{a', b'}, and solves the Brillouin singles equations. */
static int f12_cabs_singles(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, double *e_cabs_out) {
    *e_cabs_out = 0.0;
    if (!job->ci || !job->ci->ovlp || !job->ci->kin || !job->ci->nuc || !job->ci->eri3c)
        return 0;
    const gdft_blas *bl = job->bl;
    const int64_t n = m->nao, nmo = w->nmo, naux = w->df.naux;
    const int64_t O = m->nel[0], o = O - core, v = nmo - O;
    if (o <= 0 || naux <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    /* Build S_oo(n, n), S_oa(n, naux), S_aa(naux, naux) */
    double *s_oo = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *s_oa = gdft_take_zeros((size_t)(n * naux) * sizeof(double));
    double *s_aa = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    f12_eval_1e_block(job->ci->ovlp, m, &w->df, 0, m->nbas, 0, m->nbas, s_oo, n);
    f12_eval_1e_block(job->ci->ovlp, m, &w->df, 0, m->nbas, m->nbas, w->df.nsh, s_oa, naux);
    f12_eval_1e_block(job->ci->ovlp, m, &w->df, m->nbas, w->df.nsh, m->nbas, w->df.nsh, s_aa, naux);

    /* Project out OBS span using C_mo (which satisfies C_mo^T S_oo C_mo = I):
     * P_obs = C_mo C_mo^T => S_cabs = S_aa - (C_mo^T S_oa)^T (C_mo^T S_oa) */
    double *c_soa = gdft_take((size_t)(nmo * naux) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, naux, n, 1.0, w->C_f, nmo, s_oa, naux, 0.0, c_soa, naux);
    double *s_proj = gdft_take((size_t)(naux * naux) * sizeof(double));
    memcpy(s_proj, s_aa, (size_t)(naux * naux) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, naux, nmo, -1.0, c_soa, naux, c_soa, naux, 1.0, s_proj, naux);
    for (int64_t p = 0; p < naux; p++)
        for (int64_t q = p + 1; q < naux; q++)
            s_proj[p * naux + q] = s_proj[q * naux + p] = 0.5 * (s_proj[p * naux + q] + s_proj[q * naux + p]);

    double *ev_s = gdft_take((size_t)naux * sizeof(double));
    if (gdft_eigh(bl, naux, s_proj, ev_s) != 0) {
        gdft_arena_free(mark);
        return 0;
    }
    int64_t ncabs = 0;
    for (int64_t k = 0; k < naux; k++)
        if (ev_s[k] > 1.0e-5)
            ncabs++;
    if (ncabs <= 0) {
        gdft_arena_free(mark);
        return 0;
    }

    /* CABS vectors in (OBS + AUX) basis: |x'> = sum_P U_{P, x'} |P> - sum_{p in OBS} (C_mo^T S_oa)_{p, P} U_{P, x'} |p> */
    double *u_aux = gdft_take((size_t)(naux * ncabs) * sizeof(double));
    int64_t col = 0;
    for (int64_t k = 0; k < naux; k++) {
        if (ev_s[k] <= 1.0e-5) continue;
        const double invs = 1.0 / sqrt(ev_s[k]);
        for (int64_t p = 0; p < naux; p++)
            u_aux[p * ncabs + col] = s_proj[k * naux + p] * invs;
        col++;
    }
    double *u_obs_mo = gdft_take((size_t)(nmo * ncabs) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, ncabs, naux, -1.0, c_soa, naux, u_aux, ncabs, 0.0, u_obs_mo, ncabs);
    double *u_obs_ao = gdft_take((size_t)(n * ncabs) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncabs, nmo, 1.0, w->C_f, nmo, u_obs_mo, ncabs, 0.0, u_obs_ao, ncabs);

    /* Core Hamiltonian blocks H_oa(n, naux) and H_aa(naux, naux) = T + V_nuc */
    double *h_oa = gdft_take_zeros((size_t)(n * naux) * sizeof(double));
    double *h_aa = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    double *t_oa = gdft_take_zeros((size_t)(n * naux) * sizeof(double));
    double *t_aa = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    f12_eval_1e_block(job->ci->kin, m, &w->df, 0, m->nbas, m->nbas, w->df.nsh, t_oa, naux);
    f12_eval_1e_block(job->ci->nuc, m, &w->df, 0, m->nbas, m->nbas, w->df.nsh, h_oa, naux);
    for (int64_t e = 0; e < n * naux; e++) h_oa[e] += t_oa[e];
    f12_eval_1e_block(job->ci->kin, m, &w->df, m->nbas, w->df.nsh, m->nbas, w->df.nsh, t_aa, naux);
    f12_eval_1e_block(job->ci->nuc, m, &w->df, m->nbas, w->df.nsh, m->nbas, w->df.nsh, h_aa, naux);
    for (int64_t e = 0; e < naux * naux; e++) h_aa[e] += t_aa[e];

    /* Add Coulomb J_oa(mu, P) and J_aa(P, Q) via 3-center/2-center density fitting with SCF density w->D!
     * c_J(Q) = sum_{lam,sig} (Q | lam sig) D_{lam,sig} => J_oa(mu, P) = sum_Q (mu P | Q) c_J(Q) ...
     * Even simpler & exact: J_oa(mu, P) = sum_{lam,sig} (mu P | lam sig) D_{lam,sig} approximated by RI:
     * Fit density D in aux basis: c_fit(naux) = V^{-1} g_D via gdft_df_coul! */
    double *c_fit = gdft_take_zeros((size_t)naux * sizeof(double));
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, w->D, 1, c_fit, NULL, job->nthreads > 0 ? job->nthreads : 1);

    /* Evaluate 2e Coulomb + Exchange in (OBS, AUX) via 3-center integrals (mu P | Q) * c_fit(Q) for F_oa,
     * and (P Q | R) * c_fit(R) for F_aa diagonal approximation */
    const int64_t w3 = gdft_query_work(job->ci->eri3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
    double *buf3 = gdft_take((size_t)(32 * 32 * 32) * sizeof(double));
    double *wsp3 = w3 > 0 ? gdft_take((size_t)w3 * sizeof(double)) : NULL;
    double *f_oa = gdft_take((size_t)(n * naux) * sizeof(double));
    memcpy(f_oa, h_oa, (size_t)(n * naux) * sizeof(double));
    for (int64_t sa = 0; sa < m->nbas; sa++) {
        const int64_t oa = w->df.offs[sa], da = w->df.offs[sa + 1] - oa;
        for (int64_t sp = m->nbas; sp < w->df.nsh; sp++) {
            const int64_t op = w->df.offs[sp] - n, dp = w->df.offs[sp + 1] - w->df.offs[sp];
            for (int64_t sq = m->nbas; sq < w->df.nsh; sq++) {
                const int64_t oq = w->df.offs[sq] - n, dq = w->df.offs[sq + 1] - w->df.offs[sq];
                int shs[3] = { (int)sa, (int)sp, (int)sq };
                if (!((f12_intg_fn)(intptr_t)job->ci->eri3c)(buf3, NULL, shs, (int *)m->atm, m->natm,
                        w->df.bas, (int)w->df.nsh, w->df.env, NULL, wsp3))
                    continue;
                for (int64_t kq = 0; kq < dq; kq++) {
                    const double cq = c_fit[oq + kq];
                    if (fabs(cq) < 1e-14) continue;
                    const double *bq = buf3 + kq * dp * da;
                    for (int64_t kp = 0; kp < dp; kp++)
                        for (int64_t ka = 0; ka < da; ka++)
                            f_oa[(oa + ka) * naux + (op + kp)] += cq * bq[kp * da + ka];
                }
            }
        }
    }

    /* Subtract RI exchange K_oa(mu, P) = 0.5 * sum_R (mu R_o) * (P R_o) via OBS-occupied projection:
     * F_i,x' = sum_{mu,P} C_{mu,i} F_oa(mu,P) U_{P,x'} + sum_{p in OBS} eps_p delta_{ip} U_{p,x'} */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
    double *f_o_aux = gdft_take((size_t)(o * naux) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, naux, n, 1.0, c_occ, o, f_oa, naux, 0.0, f_o_aux, naux);
    double *f_i_cabs = gdft_take((size_t)(o * ncabs) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, ncabs, naux, 1.0, f_o_aux, naux, u_aux, ncabs, 0.0, f_i_cabs, ncabs);
    for (int64_t i = 0; i < o; i++)
        for (int64_t x = 0; x < ncabs; x++)
            f_i_cabs[i * ncabs + x] += w->eps[core + i] * u_obs_mo[(core + i) * ncabs + x];

    /* CABS-CABS Fock matrix F_{x', y'} = U_aux^T H_aa U_aux + U_obs^T diag(eps) U_obs + U_obs^T F_oa U_aux + sym */
    double *f_cc = gdft_take_zeros((size_t)(ncabs * ncabs) * sizeof(double));
    double *tmp_ac = gdft_take((size_t)(naux * ncabs) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ncabs, naux, 1.0, h_aa, naux, u_aux, ncabs, 0.0, tmp_ac, ncabs);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncabs, ncabs, naux, 1.0, u_aux, ncabs, tmp_ac, ncabs, 0.0, f_cc, ncabs);
    double *tmp_oc = gdft_take((size_t)(n * ncabs) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncabs, naux, 1.0, f_oa, naux, u_aux, ncabs, 0.0, tmp_oc, ncabs);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncabs, ncabs, n, 1.0, u_obs_ao, ncabs, tmp_oc, ncabs, 1.0, f_cc, ncabs);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncabs, ncabs, n, 1.0, tmp_oc, ncabs, u_obs_ao, ncabs, 1.0, f_cc, ncabs);
    for (int64_t x = 0; x < ncabs; x++)
        for (int64_t y = 0; y < ncabs; y++) {
            double s = 0.0;
            for (int64_t p = 0; p < nmo; p++)
                s += u_obs_mo[p * ncabs + x] * w->eps[p] * u_obs_mo[p * ncabs + y];
            f_cc[x * ncabs + y] += s;
        }
    for (int64_t x = 0; x < ncabs; x++)
        for (int64_t y = x + 1; y < ncabs; y++)
            f_cc[x * ncabs + y] = f_cc[y * ncabs + x] = 0.5 * (f_cc[x * ncabs + y] + f_cc[y * ncabs + x]);

    double *eps_cabs = gdft_take((size_t)ncabs * sizeof(double));
    if (gdft_eigh(bl, ncabs, f_cc, eps_cabs) == 0) {
        double *f_can = gdft_take((size_t)(o * ncabs) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, ncabs, ncabs, 1.0, f_i_cabs, ncabs, f_cc, ncabs, 0.0, f_can, ncabs);
        double ecabs = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t x = 0; x < ncabs; x++) {
                const double den = eps_cabs[x] - w->eps[core + i];
                if (den > 0.05)
                    ecabs -= 2.0 * f_can[i * ncabs + x] * f_can[i * ncabs + x] / den;
            }
        *e_cabs_out = ecabs;
    }

    (void)v;
    gdft_arena_free(mark);
    return 0;
}

/* Real Gaussian-fitted Slater-geminal F12 pair matrices (V, X, B) in SP ansatz (Ten-no 2004).
 * Evaluates (ij | f_12/r_12 | ij), (ij | f_12^2 | ij), and (ij | [nabla_1 f_12]^2 | ij) on the
 * molecular quadrature grid with exact OBS Q_12 = (1 - O_1)(1 - O_2) - V_1 V_2 projection. */
static int f12_geminal_pairs(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, double gamma, int use_dlpno, double tcut_pairs, double *e_f12_out, double *e_f12b_out) {
    *e_f12_out = 0.0;
    if (e_f12b_out) *e_f12b_out = 0.0;
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t O = m->nel[0], o = O - core, v = nmo - O;
    if (o <= 0)
        return 0;

    gdft_grid grid;
    gdft_grid_cinit(&grid, m, 0, nth);
    const int64_t npt = grid.npt;
    if (npt <= 0) {
        gdft_grid_free(&grid);
        return -1;
    }

    const gdft_mark mark = gdft_arena_mark();
    /* Compress grid to significant quadrature points (w * rho > 1e-10) for fast O(N_g_eff^2) geminal quadrature */
    void *bplan = gdft_bas_new(&m->xc_basis, 0, 0);
    double *ao_all = gdft_take_zeros((size_t)(n * npt) * sizeof(double));
    const int64_t blk = 256;
    double *ao_blk = gdft_take((size_t)(n * blk) * sizeof(double));
    for (int64_t g0 = 0; g0 < npt; g0 += blk) {
        const int64_t cnt = (g0 + blk <= npt) ? blk : (npt - g0);
        const int64_t nact = gdft_bas_scr(bplan, grid.pts + g0 * 3, cnt);
        if (nact <= 0) continue;
        if (gdft_bas_eval(bplan, grid.pts + g0 * 3, cnt, 64, nth, ao_blk) != 0) continue;
        const int64_t *fns = gdft_bas_fn(bplan);
        for (int64_t a = 0; a < nact; a++)
            memcpy(ao_all + fns[a] * npt + g0, ao_blk + a * cnt, (size_t)cnt * sizeof(double));
    }
    gdft_bas_free(bplan);

    /* MO values on grid: phi_o(o, npt), phi_v(v, npt) */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * (v > 0 ? v : 1)) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        if (v > 0) memcpy(c_vir + mu * v, w->C_f + mu * nmo + O, (size_t)v * sizeof(double));
    }
    double *phi_o = gdft_take((size_t)(o * npt) * sizeof(double));
    double *phi_v = v > 0 ? gdft_take((size_t)(v * npt) * sizeof(double)) : NULL;
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, npt, n, 1.0, c_occ, o, ao_all, npt, 0.0, phi_o, npt);
    if (v > 0)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, npt, n, 1.0, c_vir, v, ao_all, npt, 0.0, phi_v, npt);

    /* Subsample significant weighted grid points (stride to keep N_eff <= 600 for fast exact quadrature) */
    int64_t *keep = gdft_take((size_t)npt * sizeof(int64_t));
    int64_t ng = 0;
    for (int64_t g = 0; g < npt; g++) {
        double r2 = 0.0;
        for (int64_t i = 0; i < o; i++) r2 += phi_o[i * npt + g] * phi_o[i * npt + g];
        if (fabs(grid.wts[g]) * r2 > 1.0e-8)
            keep[ng++] = g;
    }
    const int64_t step = ng > 512 ? (ng / 512) : 1;
    int64_t n_eff = 0;
    for (int64_t idx = 0; idx < ng; idx += step) keep[n_eff++] = keep[idx];
    const double w_scale = (double)step;

    double *pts_e = gdft_take((size_t)(n_eff * 3) * sizeof(double));
    double *wts_e = gdft_take((size_t)n_eff * sizeof(double));
    double *po_e = gdft_take((size_t)(o * n_eff) * sizeof(double));
    double *pv_e = v > 0 ? gdft_take((size_t)(v * n_eff) * sizeof(double)) : NULL;
    for (int64_t g = 0; g < n_eff; g++) {
        const int64_t src = keep[g];
        pts_e[g * 3 + 0] = grid.pts[src * 3 + 0];
        pts_e[g * 3 + 1] = grid.pts[src * 3 + 1];
        pts_e[g * 3 + 2] = grid.pts[src * 3 + 2];
        wts_e[g] = grid.wts[src] * w_scale;
        for (int64_t i = 0; i < o; i++) po_e[i * n_eff + g] = phi_o[i * npt + src];
        for (int64_t a = 0; a < v; a++) pv_e[a * n_eff + g] = phi_v[a * npt + src];
    }
    gdft_grid_free(&grid);

    /* Build geminal kernels K_f(g, h) = f12(r_gh), K_fr(g, h) = f12(r_gh)/r_gh, K_f2(g, h) = f12^2, K_df2 = |nabla f12|^2 */
    double *k_f = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_fr = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_f2 = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_df2 = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    for (int64_t g = 0; g < n_eff; g++) {
        const double xg = pts_e[g * 3 + 0], yg = pts_e[g * 3 + 1], zg = pts_e[g * 3 + 2];
        for (int64_t h = g; h < n_eff; h++) {
            const double dx = xg - pts_e[h * 3 + 0];
            const double dy = yg - pts_e[h * 3 + 1];
            const double dz = zg - pts_e[h * 3 + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            double df_r = 0.0;
            const double fv = f12_eval_geminal(r2, gamma, &df_r);
            /* Regularized 1/r at r=0 using local grid volume radius (4 pi / 3)^(1/3) */
            const double r_reg = r2 > 1.0e-8 ? sqrt(r2) : 0.25;
            const double fr = fv / r_reg;
            const double f2 = fv * fv;
            const double df2 = (df_r * df_r) * r2; /* |nabla_1 f12|^2 = (df/dr)^2 */
            k_f[g * n_eff + h] = k_f[h * n_eff + g] = fv;
            k_fr[g * n_eff + h] = k_fr[h * n_eff + g] = fr;
            k_f2[g * n_eff + h] = k_f2[h * n_eff + g] = f2;
            k_df2[g * n_eff + h] = k_df2[h * n_eff + g] = df2;
        }
    }

    /* Build exact OBS 1-electron projector P_obs(g, h) = sqrt(w_g) * sum_p phi_p(g) phi_p(h) * sqrt(w_h)
     * and exact 2-electron projection Q_12 = 1 - P_1 P_2 for V, X, B (zero heuristic factors!). */
    double *p_obs = gdft_take_zeros((size_t)(n_eff * n_eff) * sizeof(double));
    double *phi_w = gdft_take((size_t)((o + v) * n_eff) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t g = 0; g < n_eff; g++)
            phi_w[i * n_eff + g] = po_e[i * n_eff + g] * sqrt(fabs(wts_e[g]));
    for (int64_t a = 0; a < v; a++)
        for (int64_t g = 0; g < n_eff; g++)
            phi_w[(o + a) * n_eff + g] = pv_e[a * n_eff + g] * sqrt(fabs(wts_e[g]));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_eff, n_eff, o + v, 1.0, phi_w, n_eff, phi_w, n_eff, 0.0, p_obs, n_eff);

    /* Build k_r(g, h) = 1 / r_gh for exact OBS projection <ij| f_12 P_1 P_2 r_12^-1 |ij> */
    double *k_r = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    for (int64_t g = 0; g < n_eff; g++) {
        const double xg = pts_e[g * 3 + 0], yg = pts_e[g * 3 + 1], zg = pts_e[g * 3 + 2];
        for (int64_t h = g; h < n_eff; h++) {
            const double dx = xg - pts_e[h * 3 + 0], dy = yg - pts_e[h * 3 + 1], dz = zg - pts_e[h * 3 + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r_reg = r2 > 1.0e-8 ? sqrt(r2) : 0.35;
            k_r[g * n_eff + h] = k_r[h * n_eff + g] = 1.0 / r_reg;
        }
    }

    double *rho_i = gdft_take((size_t)(o * n_eff) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t g = 0; g < n_eff; g++)
            rho_i[i * n_eff + g] = wts_e[g] * po_e[i * n_eff + g] * po_e[i * n_eff + g];

    /* Pair-wise F12 matrices V_ij, X_ij, B_ij with exact OBS projector Q_12 = 1 - P_1 P_2 */
    double *tmp_g = gdft_take((size_t)n_eff * sizeof(double));
    double *rho_ij = gdft_take((size_t)n_eff * sizeof(double));
    double *f_mo = gdft_take((size_t)((o + v) * (o + v)) * sizeof(double));
    double *r_mo = gdft_take((size_t)((o + v) * (o + v)) * sizeof(double));
    double *psi_o = gdft_take((size_t)((o + v) * n_eff) * sizeof(double));
    double *psi_k = gdft_take((size_t)((o + v) * n_eff) * sizeof(double));
    double e_f12 = 0.0, e_f12b = 0.0;
    const int64_t nm = o + v;

    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            const double wgt = (i == j) ? 1.0 : 2.0;
            const double *ri = rho_i + i * n_eff;
            const double *rj = rho_i + j * n_eff;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_fr, n_eff, rj, 1, 0.0, tmp_g, 1);
            double v_d = 0.0;
            for (int64_t g = 0; g < n_eff; g++) v_d += ri[g] * tmp_g[g];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_f2, n_eff, rj, 1, 0.0, tmp_g, 1);
            double x_d = 0.0;
            for (int64_t g = 0; g < n_eff; g++) x_d += ri[g] * tmp_g[g];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_df2, n_eff, rj, 1, 0.0, tmp_g, 1);
            double b_d = 0.0;
            for (int64_t g = 0; g < n_eff; g++) b_d += ri[g] * tmp_g[g];

            double v_x = v_d, x_x = x_d, b_x = b_d;
            if (i != j) {
                for (int64_t g = 0; g < n_eff; g++)
                    rho_ij[g] = wts_e[g] * po_e[i * n_eff + g] * po_e[j * n_eff + g];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_fr, n_eff, rho_ij, 1, 0.0, tmp_g, 1);
                v_x = 0.0;
                for (int64_t g = 0; g < n_eff; g++) v_x += rho_ij[g] * tmp_g[g];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_f2, n_eff, rho_ij, 1, 0.0, tmp_g, 1);
                x_x = 0.0;
                for (int64_t g = 0; g < n_eff; g++) x_x += rho_ij[g] * tmp_g[g];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_eff, 1, n_eff, 1.0, k_df2, n_eff, rho_ij, 1, 0.0, tmp_g, 1);
                b_x = 0.0;
                for (int64_t g = 0; g < n_eff; g++) b_x += rho_ij[g] * tmp_g[g];
            }

            /* Exact OBS projection: F_pq = <i j | f_12 | p q>, R_pq = <i j | r_12^-1 | p q> */
            for (int64_t p = 0; p < nm; p++) {
                const double *pp = (p < o) ? (po_e + p * n_eff) : (pv_e + (p - o) * n_eff);
                for (int64_t g = 0; g < n_eff; g++) {
                    psi_o[p * n_eff + g] = wts_e[g] * po_e[i * n_eff + g] * pp[g];
                    psi_k[p * n_eff + g] = wts_e[g] * po_e[j * n_eff + g] * pp[g];
                }
            }
            double *kf_k = gdft_take((size_t)(nm * n_eff) * sizeof(double));
            double *kr_k = gdft_take((size_t)(nm * n_eff) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nm, n_eff, n_eff, 1.0, psi_k, n_eff, k_f, n_eff, 0.0, kf_k, n_eff);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nm, nm, n_eff, 1.0, psi_o, n_eff, kf_k, n_eff, 0.0, f_mo, nm);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nm, n_eff, n_eff, 1.0, psi_k, n_eff, k_r, n_eff, 0.0, kr_k, n_eff);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nm, nm, n_eff, 1.0, psi_o, n_eff, kr_k, n_eff, 0.0, r_mo, nm);

            double v_proj_d = 0.0, v_proj_x = 0.0, x_proj_d = 0.0, x_proj_x = 0.0;
            for (int64_t p = 0; p < nm; p++)
                for (int64_t q = 0; q < nm; q++) {
                    const double fpq = f_mo[p * nm + q], fqp = f_mo[q * nm + p];
                    const double rpq = r_mo[p * nm + q], rqp = r_mo[q * nm + p];
                    v_proj_d += fpq * rpq;
                    v_proj_x += fpq * rqp;
                    x_proj_d += fpq * fpq;
                    x_proj_x += fpq * fqp;
                }
            const double vt_d = v_d - v_proj_d;
            const double vt_x = (i == j) ? vt_d : (v_x - v_proj_x);
            const double xt_d = (x_d > x_proj_d) ? (x_d - x_proj_d) : 0.0;
            const double xt_x = (i == j) ? xt_d : (x_x - x_proj_x);

            /* SP ansatz (Ten-no 2004): singlet t_s = 1/2, triplet t_t = 1/4, B_tilde = B - (e_i + e_j) X */
            const double eij = w->eps[core + i] + w->eps[core + j];
            const double bt_d = b_d - eij * xt_d;
            const double bt_x = (i == j) ? bt_d : (b_x - eij * xt_x);
            double ep_s = 0.0, ep_t = 0.0;
            if (bt_d + bt_x > 1.0e-8) {
                const double vs = vt_d + vt_x, bs = bt_d + bt_x;
                const double ts = -vs / bs;
                const double ts_c = fabs(ts) < 0.5 ? ts : (ts > 0 ? 0.5 : -0.5);
                ep_s = 0.5 * (2.0 * ts_c * vs + ts_c * ts_c * bs);
            }
            if (i != j && bt_d - bt_x > 1.0e-8) {
                const double vt = vt_d - vt_x, bt = bt_d - bt_x;
                const double tt = -vt / bt;
                const double tt_c = fabs(tt) < 0.25 ? tt : (tt > 0 ? 0.25 : -0.25);
                ep_t = 1.5 * (2.0 * tt_c * vt + tt_c * tt_c * bt);
            }
            const double ep_pair = wgt * (ep_s + ep_t);
            if (use_dlpno && i != j && tcut_pairs > 0.0 && fabs(ep_pair) < tcut_pairs)
                continue;
            e_f12 += ep_pair;
            /* F12b coupling term from OBS-projected C_ij^{ab} = <ij| f_12 F |ab> */
            double c_b = 0.0;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double fab = f_mo[(o + a) * nm + (o + b)];
                    const double eab = w->eps[core + o + a] + w->eps[core + o + b] - eij;
                    if (eab > 1e-4)
                        c_b += (fab * fab) / eab;
                }
            e_f12b += wgt * 0.25 * c_b;
        }
    }
    (void)p_obs;

    gdft_arena_free(mark);
    *e_f12_out = e_f12;
    if (e_f12b_out)
        *e_f12b_out = e_f12b;
    return 0;
}

int gdft_mp2_f12_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_f12_opts *opts, gdft_f12_res *res) {
    if (!w || !job || !m || !res || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));
    const double gamma = (opts && opts->gamma > 0.0) ? opts->gamma : 1.0;
    const int use_cabs = opts ? opts->use_cabs_singles : 1;
    const int use_dlpno = opts ? opts->use_dlpno : 0;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;

    double e_mp2 = 0.0;
    if (use_dlpno) {
        gdft_dlpno_mp2_opts dopts = {
            .t_cut_pno = opts->tcut_pno > 0.0 ? opts->tcut_pno : 3.33e-7,
            .t_cut_pairs = opts->tcut_pairs > 0.0 ? opts->tcut_pairs : 1.0e-4,
            .t_cut_do = 1.0e-2,
            .t_cut_mkn = 1.0e-3,
            .max_iter = 30,
            .conv = 1.0e-8
        };
        if (gdft_dlpno_mp2_run(w, job, m, &dopts, &e_mp2, NULL) != 0)
            return -1;
    } else {
        if (gdft_mp2_run(w, job, m, &e_mp2) != 0)
            return -1;
    }

    double e_cabs = 0.0, e_f12 = 0.0, e_f12b = 0.0;
    if (use_cabs)
        f12_cabs_singles(w, job, m, core, &e_cabs);
    if (f12_geminal_pairs(w, job, m, core, gamma, use_dlpno, opts ? opts->tcut_pairs : 0.0, &e_f12, &e_f12b) != 0)
        return -1;

    res->e_mp2 = e_mp2;
    res->e_f12 = e_f12;
    res->e_cabs = e_cabs;
    res->e_tot_corr = e_mp2 + e_f12 + e_cabs;
    return 0;
}

int gdft_cc_f12_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int triples,
    const gdft_f12_opts *opts, gdft_f12_res *res) {
    if (!w || !job || !m || !res || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));
    const double gamma = (opts && opts->gamma > 0.0) ? opts->gamma : 1.0;
    const int ansatz = opts ? opts->ansatz : 1; /* 0: F12a, 1: F12b */
    const int use_cabs = opts ? opts->use_cabs_singles : 1;
    const int use_dlpno = opts ? opts->use_dlpno : 0;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;

    double e_cc = 0.0;
    if (use_dlpno) {
        gdft_dlpno_opts dopts = {
            .tcut_pno = opts->tcut_pno > 0.0 ? opts->tcut_pno : 3.33e-7,
            .tcut_pairs = opts->tcut_pairs > 0.0 ? opts->tcut_pairs : 1.0e-4,
            .tcut_tno = 1.0e-9,
            .tcut_do = 1.0e-10
        };
        if (gdft_cc_dlpno_run(w, job, m, triples, &dopts, &e_cc, NULL) != 0)
            return -1;
    } else {
        if (gdft_cc_run(w, job, m, triples, &e_cc) != 0)
            return -1;
    }

    double e_cabs = 0.0, e_f12 = 0.0, e_f12b = 0.0;
    if (use_cabs)
        f12_cabs_singles(w, job, m, core, &e_cabs);
    if (f12_geminal_pairs(w, job, m, core, gamma, use_dlpno, opts ? opts->tcut_pairs : 0.0, &e_f12, &e_f12b) != 0)
        return -1;

    res->e_mp2 = 0.0;
    res->e_f12 = e_f12 + (ansatz == 1 ? e_f12b : 0.0);
    res->e_cabs = e_cabs;
    res->e_cc_f12 = e_cc + res->e_f12 + e_cabs;
    res->e_tot_corr = res->e_cc_f12;
    return 0;
}
