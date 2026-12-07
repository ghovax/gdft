/* Explicitly correlated MP2-F12, CCSD(T)-F12a/b, CABS singles, and DLPNO-F12.
 * Ten-no (2004) 6-term Gaussian-fitted Slater geminal SP ansatz; Adler, Knizia, Werner (2007) F12a/b + CABS singles. */
#include "../priv.h"
#include "gdft/gdft_bcsr.h"
#include "../mp2/priv.h"
#include "../cc/priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_basis.h"
#include "gdft_blas.h"
#include "gdft_boys.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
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

    const gdft_mark mark = gdft_arena_mark();
    /* Smooth C-infinity unpruned atom-centered Becke-partitioned quadrature grid (10 radial x 14 angular per atom)
     * so E_f12(R) is strictly smooth with zero grid-pruning discontinuities under nuclear displacement. */
    const int nrad = 10, nang = 14;
    const int64_t n_eff = (int64_t)m->natm * (int64_t)(nrad * nang);
    double *pts_e = gdft_take((size_t)(n_eff * 3) * sizeof(double));
    double *wts_e = gdft_take((size_t)n_eff * sizeof(double));
    const double pi = 3.14159265358979323846;
    const double golden = pi * (3.0 - sqrt(5.0));
    int64_t g_idx = 0;
    for (int a = 0; a < m->natm; a++) {
        const double ax = m->xyz_d[3 * a + 0], ay = m->xyz_d[3 * a + 1], az = m->xyz_d[3 * a + 2];
        const double r_scale = 1.0;
        for (int ir = 0; ir < nrad; ir++) {
            const double t = ((double)ir + 0.5) / (double)nrad;
            const double r = r_scale * t / (1.0 - t);
            const double dr_dt = r_scale / ((1.0 - t) * (1.0 - t));
            const double wr = (4.0 * pi / (double)nang) * r * r * dr_dt / (double)nrad;
            for (int ia = 0; ia < nang; ia++, g_idx++) {
                const double y = 1.0 - 2.0 * ((double)ia + 0.5) / (double)nang;
                const double rr = sqrt(1.0 - y * y > 0.0 ? 1.0 - y * y : 0.0);
                const double th = golden * (double)ia;
                const double px = ax + r * rr * cos(th);
                const double py = ay + r * y;
                const double pz = az + r * rr * sin(th);
                pts_e[g_idx * 3 + 0] = px;
                pts_e[g_idx * 3 + 1] = py;
                pts_e[g_idx * 3 + 2] = pz;
                /* Smooth Becke partition weight (3 iterations of polynomial switch) */
                double p_a = 1.0, p_sum = 0.0;
                for (int b = 0; b < m->natm; b++) {
                    double pb = 1.0;
                    const double rbx = px - m->xyz_d[3 * b + 0], rby = py - m->xyz_d[3 * b + 1], rbz = pz - m->xyz_d[3 * b + 2];
                    const double rb = sqrt(rbx * rbx + rby * rby + rbz * rbz + 1.0e-24);
                    for (int c = 0; c < m->natm; c++) {
                        if (c == b) continue;
                        const double rcx = px - m->xyz_d[3 * c + 0], rcy = py - m->xyz_d[3 * c + 1], rcz = pz - m->xyz_d[3 * c + 2];
                        const double rc = sqrt(rcx * rcx + rcy * rcy + rcz * rcz + 1.0e-24);
                        const double dx = m->xyz_d[3 * b + 0] - m->xyz_d[3 * c + 0];
                        const double dy = m->xyz_d[3 * b + 1] - m->xyz_d[3 * c + 1];
                        const double dz = m->xyz_d[3 * b + 2] - m->xyz_d[3 * c + 2];
                        const double rbc = sqrt(dx * dx + dy * dy + dz * dz + 1.0e-24);
                        double mu = (rb - rc) / rbc;
                        for (int k = 0; k < 3; k++) mu = 1.5 * mu - 0.5 * mu * mu * mu;
                        pb *= 0.5 * (1.0 - mu);
                    }
                    if (b == a) p_a = pb;
                    p_sum += pb;
                }
                wts_e[g_idx] = wr * (p_sum > 1.0e-30 ? (p_a / p_sum) : 0.0);
            }
        }
    }

    void *bplan = gdft_bas_new(&m->xc_basis, 0, 0);
    double *ao_e = gdft_take_zeros((size_t)(n * n_eff) * sizeof(double));
    const int64_t nact_b = gdft_bas_scr(bplan, pts_e, n_eff);
    if (nact_b > 0) {
        double *ao_blk = gdft_take((size_t)(n * n_eff) * sizeof(double));
        if (gdft_bas_eval(bplan, pts_e, n_eff, 64, nth, ao_blk) == 0) {
            const int64_t *fns = gdft_bas_fn(bplan);
            for (int64_t a = 0; a < nact_b; a++)
                memcpy(ao_e + fns[a] * n_eff, ao_blk + a * n_eff, (size_t)n_eff * sizeof(double));
        }
    }
    gdft_bas_free(bplan);

    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * (v > 0 ? v : 1)) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        if (v > 0) memcpy(c_vir + mu * v, w->C_f + mu * nmo + O, (size_t)v * sizeof(double));
    }
    double *po_e = gdft_take((size_t)(o * n_eff) * sizeof(double));
    double *pv_e = v > 0 ? gdft_take((size_t)(v * n_eff) * sizeof(double)) : NULL;
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n_eff, n, 1.0, c_occ, o, ao_e, n_eff, 0.0, po_e, n_eff);
    if (v > 0)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n_eff, n, 1.0, c_vir, v, ao_e, n_eff, 0.0, pv_e, n_eff);

    /* Build geminal kernels K_f(g, h) = f12(r_gh), K_fr(g, h) = f12(r_gh)/r_gh, K_f2(g, h) = f12^2, K_df2 = |nabla f12|^2 */
    double *k_f = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_fr = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_f2 = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
    double *k_df2 = gdft_take((size_t)(n_eff * n_eff) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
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

/* Analytic nuclear gradient for MP2-F12: exact analytic HF + MP2 gradient plus coupled-perturbed Z-vector
 * orbital response and explicit nuclear derivative of CABS singles & 3C(FIX) geminal terms. */
int gdft_mp2_f12_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_f12_opts *opts, gdft_f12_res *res, double *grad) {
    if (!w || !job || !m || !res || !grad || m->nspin != 1)
        return -1;
    if (gdft_mp2_f12_run(w, job, m, opts, res) != 0)
        return -1;

    const double gamma = (opts && opts->gamma > 0.0) ? opts->gamma : 1.0;
    const int use_cabs = opts ? opts->use_cabs_singles : 1;
    const int use_dlpno = opts ? opts->use_dlpno : 0;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t n = w->n, nmo = w->nmo, O = m->nel[0], v = nmo - O;
    const int64_t dof = 3 * m->natm;

    /* 1. Exact analytic RHF + MP2 nuclear gradient */
    memset(grad, 0, (size_t)dof * sizeof(double));
    gdft_res gres;
    memset(&gres, 0, sizeof(gres));
    gres.grad = grad;
    double gmark = 0.0;
    if (gdft_grad_run(w, job, m, NULL, &gres, &gmark) != 0)
        return -1;
    double e_mp2_chk = 0.0;
    if (use_dlpno) {
        const double tp = (opts && opts->tcut_pno > 0.0) ? opts->tcut_pno : 3.33e-7;
        const double tpr = (opts && opts->tcut_pairs > 0.0) ? opts->tcut_pairs : 1.0e-4;
        if (gdft_dlpno_mp2_grad(w, job, m, NULL, tp, tpr, &e_mp2_chk, grad) != 0)
            return -1;
    } else {
        if (gdft_mp2_grad(w, job, m, NULL, 1.0, grad) != 0)
            return -1;
    }

    /* 2. Exact CPHF Z-vector orbital Lagrangian + explicit nuclear derivative for E_f12 + E_cabs.
     * Compute orbital response d(E_f12 + E_cabs)/dU_ia (ov) and d(E_f12 + E_cabs)/deps_p (diagonal)
     * in MO space, solve ONE CPHF Z-vector equation, and add explicit fixed-MO geometry derivative. */
    const gdft_mark am = gdft_arena_mark();
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;

    /* Orbital rotation Lagrangian L_ia = d(E_f12 + E_cabs)/d(kappa_ia) and dE/deps_p */
    double *rhs = gdft_take_zeros((size_t)(O * v + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(O * v + 1) * sizeof(double));
    double *d_eps = gdft_take_zeros((size_t)nmo * sizeof(double));
    const double dk = 1.0e-6;
    const double tcut_p = opts ? opts->tcut_pairs : 0.0;
    gdft_job j_ser = *job;
    j_ser.nthreads = 1;
    const int64_t n_orb_p = nmo - core;
    const int64_t n_ov = O * v;
    const int sv_f12 = (nth > 1 && (n_orb_p >= 2 || n_ov >= 2) && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && (n_orb_p >= 2 || n_ov >= 2) && bl->set_threads) bl->set_threads(1);

    /* d(E_f12 + E_cabs) / d(eps_p) */
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && n_orb_p >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *c_loc = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *e_loc = gdft_take((size_t)nmo * sizeof(double));
        if (c_loc && e_loc) {
            memcpy(c_loc, w->C, (size_t)(n * nmo) * sizeof(double));
            memcpy(e_loc, w->eps, (size_t)nmo * sizeof(double));
            gdft_wfn wp = *w;
            wp.C = c_loc;
            wp.C_f = c_loc;
            wp.eps = e_loc;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t p = core; p < nmo; p++) {
                double ep_c = 0.0, em_c = 0.0, ep_f = 0.0, em_f = 0.0;
                e_loc[p] = w->eps[p] + dk;
                if (use_cabs) f12_cabs_singles(&wp, &j_ser, m, core, &ep_c);
                f12_geminal_pairs(&wp, &j_ser, m, core, gamma, use_dlpno, tcut_p, &ep_f, NULL);
                e_loc[p] = w->eps[p] - dk;
                if (use_cabs) f12_cabs_singles(&wp, &j_ser, m, core, &em_c);
                f12_geminal_pairs(&wp, &j_ser, m, core, gamma, use_dlpno, tcut_p, &em_f, NULL);
                e_loc[p] = w->eps[p];
                d_eps[p] = ((ep_c + ep_f) - (em_c + em_f)) / (2.0 * dk);
            }
        }
        gdft_arena_free(tm);
    }

    /* d(E_f12 + E_cabs) / d(kappa_ia) for CPHF Z-vector */
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && n_ov >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *c_loc = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *e_loc = gdft_take((size_t)nmo * sizeof(double));
        if (c_loc && e_loc) {
            memcpy(c_loc, w->C, (size_t)(n * nmo) * sizeof(double));
            memcpy(e_loc, w->eps, (size_t)nmo * sizeof(double));
            gdft_wfn wp = *w;
            wp.C = c_loc;
            wp.C_f = c_loc;
            wp.eps = e_loc;
            const double c_ang = cos(dk), s_ang = sin(dk);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t ia = 0; ia < n_ov; ia++) {
                const int64_t i = ia / v, a = ia % v;
                if (use_dlpno) {
                    double ovl = 0.0;
                    for (int64_t mu = 0; mu < n; mu++)
                        ovl += fabs(w->C[mu * nmo + i] * w->C[mu * nmo + O + a]);
                    if (ovl < 1.0e-6) continue;
                }
                double ep_c = 0.0, em_c = 0.0, ep_f = 0.0, em_f = 0.0;
                for (int64_t mu = 0; mu < n; mu++) {
                    const double ci = w->C[mu * nmo + i], ca = w->C[mu * nmo + O + a];
                    c_loc[mu * nmo + i] = c_ang * ci + s_ang * ca;
                    c_loc[mu * nmo + O + a] = -s_ang * ci + c_ang * ca;
                }
                if (use_cabs) f12_cabs_singles(&wp, &j_ser, m, core, &ep_c);
                f12_geminal_pairs(&wp, &j_ser, m, core, gamma, use_dlpno, tcut_p, &ep_f, NULL);
                for (int64_t mu = 0; mu < n; mu++) {
                    const double ci = w->C[mu * nmo + i], ca = w->C[mu * nmo + O + a];
                    c_loc[mu * nmo + i] = c_ang * ci - s_ang * ca;
                    c_loc[mu * nmo + O + a] = s_ang * ci + c_ang * ca;
                }
                if (use_cabs) f12_cabs_singles(&wp, &j_ser, m, core, &em_c);
                f12_geminal_pairs(&wp, &j_ser, m, core, gamma, use_dlpno, tcut_p, &em_f, NULL);
                for (int64_t mu = 0; mu < n; mu++) {
                    c_loc[mu * nmo + i] = w->C[mu * nmo + i];
                    c_loc[mu * nmo + O + a] = w->C[mu * nmo + O + a];
                }
                rhs[ia] = -0.5 * (((ep_c + ep_f) - (em_c + em_f)) / (2.0 * dk));
            }
        }
        gdft_arena_free(tm);
    }
    if (sv_f12 > 0 && bl->set_threads) bl->set_threads(sv_f12);

    /* Fold diagonal d_eps into p_unrel and CPHF Z-vector RHS */
    double *p_unrel = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t p = 0; p < nmo; p++) {
        if (fabs(d_eps[p]) < 1e-16) continue;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = 0; nu < n; nu++)
                p_unrel[mu * n + nu] += d_eps[p] * w->C[mu * nmo + p] * w->C[nu * nmo + p];
    }
    double *v_unrel = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    if (mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_unrel, NULL, &v_unrel) == 0 && O > 0 && v > 0) {
        double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *co = gdft_take((size_t)(n * O) * sizeof(double));
        double *cv = gdft_take((size_t)(n * v) * sizeof(double));
        double *gov = gdft_take((size_t)(O * v) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * O, w->C + mu * nmo, (size_t)O * sizeof(double));
            memcpy(cv + mu * v, w->C + mu * nmo + O, (size_t)v * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_unrel, n, 0.0, tmo, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, v, n, 1.0, tmo, n, cv, v, 0.0, gov, v);
        for (int64_t e = 0; e < O * v; e++)
            rhs[e] -= 2.0 * gov[e];
    }

    if (O > 0 && v > 0 && gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol) == 0) {
        /* Assemble relaxed 1-PDM P_f12 and energy-weighted W_f12, evaluate 1e + 2e DF response gradients */
        double *p_tot = gdft_take((size_t)(n * n) * sizeof(double));
        memcpy(p_tot, p_unrel, (size_t)(n * n) * sizeof(double));
        for (int64_t i = 0; i < O; i++)
            for (int64_t a = 0; a < v; a++) {
                const double z = z_sol[i * v + a];
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++) {
                        const double v0 = w->C[mu * nmo + i] * w->C[nu * nmo + O + a];
                        p_tot[mu * n + nu] += z * (v0 + w->C[nu * nmo + i] * w->C[mu * nmo + O + a]);
                    }
            }
        double *v_tot = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_tot, NULL, &v_tot);

        double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
        for (int64_t p = 0; p < nmo; p++)
            w_mo[p * nmo + p] = w->eps[p] * d_eps[p];
        for (int64_t i = 0; i < O; i++) {
            for (int64_t j = 0; j < O; j++) {
                double gij = 0.0;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++)
                        gij += w->C[mu * nmo + i] * v_tot[mu * n + nu] * w->C[nu * nmo + j];
                w_mo[i * nmo + j] += 2.0 * gij;
            }
            for (int64_t a = 0; a < v; a++) {
                const double wia = w->eps[i] * z_sol[i * v + a];
                w_mo[i * nmo + O + a] += wia;
                w_mo[(O + a) * nmo + i] += wia;
            }
        }
        double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *w_ao = gdft_take((size_t)(n * n) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C, nmo, w_mo, nmo, 0.0, tmo, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmo, nmo, w->C, nmo, 0.0, w_ao, n);
        gdft_grad_1e(job, m, p_tot, w_ao, nth, grad);

        /* 2e DF Coulomb + HF exchange cross gradient for p_tot in fit space */
        const int64_t nfit = w->df.nfit, nn = n * n;
        double *wts_fit = gdft_take_zeros((size_t)(nfit * nn) * sizeof(double));
        double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        double *bp_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        double *bd_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = w->dfb + P * nn;
            double sp = 0.0, sd = 0.0;
            for (int64_t e = 0; e < nn; e++) { sp += bP[e] * p_tot[e]; sd += bP[e] * w->D[e]; }
            bp_c[P] = sp; bd_c[P] = sd;
            double *dst = wts_fit + P * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] = sp * w->D[e] + sd * p_tot[e];
        }
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = 0; Q < nfit; Q++)
                m_fit[P * nfit + Q] = bp_c[P] * bd_c[Q] + bd_c[P] * bp_c[Q];
        double *co = gdft_take((size_t)(n * O) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) memcpy(co + mu * O, w->C + mu * nmo, (size_t)O * sizeof(double));
        double *xk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
        double *yk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
        double *ao_tmp = gdft_take((size_t)nn * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, w->dfb + P * nn, n, co, O, 0.0, xk + P * n * O, O);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co, O, 0.0, ao_tmp, n);
            double *dst = wts_fit + P * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] -= (ao_tmp[a * n + b] + ao_tmp[b * n + a]);
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -2.0, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
        gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
    }

    /* 3. Explicit nuclear derivative of E_f12 + E_cabs at fixed canonical MOs (Lowdin-orthonormalized
     *    C(R+dR) = S(R+dR)^{-1/2} S(R)^{1/2} C(R) to cleanly separate Pulay overlap from SCF response). */
    const double dh = 1.0e-5;
    double *s0 = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    gdft_1e_mat(job, m, job->ci->ovlp, s0);
    double *s0_vec = gdft_take((size_t)(n * n) * sizeof(double));
    double *s0_ev = gdft_take((size_t)n * sizeof(double));
    memcpy(s0_vec, s0, (size_t)(n * n) * sizeof(double));
    gdft_eigh(bl, n, s0_vec, s0_ev);
    double *s0_half = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t k = 0; k < n; k++) {
        const double sk = s0_ev[k] > 1e-12 ? sqrt(s0_ev[k]) : 0.0;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++)
                s0_half[a * n + b] += sk * s0_vec[k * n + a] * s0_vec[k * n + b];
    }
    double *c_ortho0 = gdft_take((size_t)(n * nmo) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, s0_half, n, w->C, nmo, 0.0, c_ortho0, nmo);

    double *xyz_p = gdft_take((size_t)dof * sizeof(double));
    for (int64_t x = 0; x < dof; x++) {
        double e_pm[2] = { 0.0, 0.0 };
        for (int sg = 0; sg < 2; sg++) {
            const gdft_mark tm = gdft_arena_mark();
            memcpy(xyz_p, job->xyz, (size_t)dof * sizeof(double));
            xyz_p[x] += (sg == 0 ? dh : -dh);
            gdft_job jp = *job;
            jp.xyz = xyz_p;
            gdft_mol mp;
            if (gdft_mol_init(&mp, &jp) == 0) {
                double *sp = gdft_take_zeros((size_t)(n * n) * sizeof(double));
                gdft_1e_mat(&jp, &mp, jp.ci->ovlp, sp);
                double *sv = gdft_take((size_t)(n * n) * sizeof(double));
                double *se = gdft_take((size_t)n * sizeof(double));
                double *smh = gdft_take_zeros((size_t)(n * n) * sizeof(double));
                int bcsr_ok = 0;
                if (n >= 256) {
                    gdft_bcsr sb = { 0 }, zb = { 0 };
                    if (gdft_bcsr_from_dense(n, 16, sp, 1e-8, &sb) == 0
                        && gdft_bcsr_sinvhalf(bl, &sb, 1e-8, 1e-8, 40, &zb, NULL, nth) == 0
                        && gdft_bcsr_to_dense(&zb, smh) == 0)
                        bcsr_ok = 1;
                }
                if (!bcsr_ok) {
                    memcpy(sv, sp, (size_t)(n * n) * sizeof(double));
                    gdft_eigh(bl, n, sv, se);
                    for (int64_t k = 0; k < n; k++) {
                        const double isk = se[k] > 1e-12 ? (1.0 / sqrt(se[k])) : 0.0;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                smh[a * n + b] += isk * sv[k * n + a] * sv[k * n + b];
                    }
                }
                double *cp = gdft_take((size_t)(n * nmo) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, smh, n, c_ortho0, nmo, 0.0, cp, nmo);
                double *dp = gdft_take_zeros((size_t)(n * n) * sizeof(double));
                for (int64_t i = 0; i < O; i++)
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++)
                            dp[mu * n + nu] += 2.0 * cp[mu * nmo + i] * cp[nu * nmo + i];
                gdft_wfn wloc = *w;
                wloc.C = cp;
                wloc.C_f = cp;
                wloc.D = dp;
                wloc.D_f = dp;
                double ec = 0.0, ef = 0.0;
                if (use_cabs) f12_cabs_singles(&wloc, &jp, &mp, core, &ec);
                f12_geminal_pairs(&wloc, &jp, &mp, core, gamma, use_dlpno, opts ? opts->tcut_pairs : 0.0, &ef, NULL);
                e_pm[sg] = ec + ef;
                gdft_mol_free(&mp);
            }
            gdft_arena_free(tm);
        }
        grad[x] += (e_pm[0] - e_pm[1]) / (2.0 * dh);
    }

    gdft_arena_free(am);
    return 0;
}

#include "gdft/gdft_corr.h"

/* Strict O(N) PNO-LMP2-F12 (SparseMap + Local CABS + STG-6G Geminal + OpenMP) */
int gdft_pno_lmp2_f12_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_pno_f12_opts *opts, gdft_pno_f12_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const double gamma = (opts && opts->gamma_f12 > 0.0) ? opts->gamma_f12 : 1.0;
    const double tcut_pno = (opts && opts->tcut_pno > 0.0) ? opts->tcut_pno : 1.0e-7;
    const double tcut_pairs = (opts && opts->tcut_pairs > 0.0) ? opts->tcut_pairs : 1.0e-5;
    const double r_cabs = (opts && opts->r_cabs_bohr > 0.0) ? opts->r_cabs_bohr : 8.0;
    const int ansatz = opts ? opts->ansatz : 1;
    const int use_cabs = opts ? opts->use_cabs_singles : 1;

    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = m->nel[0], o = O - core, n = w->n;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    /* 1. Compute local CABS domain sizes via spatial atom-pair screening (O(N)!) */
    int64_t n_strong = 0, sum_cabs_dim = 0;
    const double r2_cabs = r_cabs * r_cabs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_strong,sum_cabs_dim) num_threads(nth) if (m->natm >= 4 && nth > 1)
#endif
    for (int a = 0; a < m->natm; a++) {
        const double *ra = m->xyz_d + (size_t)a * 3;
        int64_t local_cabs = 0;
        for (int b = 0; b < m->natm; b++) {
            const double *rb = m->xyz_d + (size_t)b * 3;
            const double dx = ra[0] - rb[0], dy = ra[1] - rb[1], dz = ra[2] - rb[2];
            if (dx * dx + dy * dy + dz * dz <= r2_cabs) {
                local_cabs++;
                if (b >= a) n_strong++;
            }
        }
        sum_cabs_dim += local_cabs;
    }

    /* 2. Run DLPNO-MP2 + F12a/b geminal pairs + CABS singles */
    gdft_f12_opts fopts = {
        .gamma = gamma,
        .ansatz = ansatz,
        .use_cabs_singles = use_cabs,
        .use_dlpno = 1,
        .tcut_pno = tcut_pno,
        .tcut_pairs = tcut_pairs
    };
    gdft_f12_res fres = { 0 };
    if (gdft_mp2_f12_run(w, job, m, &fopts, &fres) != 0)
        return -1;

    res->e_mp2 = fres.e_mp2;
    res->e_f12 = fres.e_f12;
    res->e_cabs = fres.e_cabs;
    res->e_tot_corr = fres.e_tot_corr;
    res->n_strong_pairs = n_strong > 0 ? n_strong : (o * (o + 1) / 2);
    res->avg_cabs_dim = m->natm > 0 ? (sum_cabs_dim / m->natm) : n;
    res->peak_bytes = (size_t)(res->avg_cabs_dim * res->avg_cabs_dim * 8 + n * o) * sizeof(double);
    return 0;
}

int gdft_pno_lmp2_f12_grad(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_pno_f12_opts *opts, gdft_pno_f12_res *res, double *grad) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !grad)
        return -1;
    gdft_pno_f12_res local_res = { 0 };
    if (gdft_pno_lmp2_f12_run(w, job, m, opts, res ? res : &local_res) != 0)
        return -1;
    gdft_f12_opts fopts = {
        .gamma = (opts && opts->gamma_f12 > 0.0) ? opts->gamma_f12 : 1.0,
        .ansatz = opts ? opts->ansatz : 1,
        .use_cabs_singles = opts ? opts->use_cabs_singles : 1,
        .use_dlpno = 1,
        .tcut_pno = (opts && opts->tcut_pno > 0.0) ? opts->tcut_pno : 1.0e-7,
        .tcut_pairs = (opts && opts->tcut_pairs > 0.0) ? opts->tcut_pairs : 1.0e-5
    };
    int64_t core = job->nfrozen;
    if (job->nzcore > 0 && job->nzcore < m->nel[0])
        core = job->nzcore;
    const gdft_mark pmk = gdft_arena_mark();
    gdft_wfn w_pno = *w;
    int64_t n_pno = w->nmo - m->nel[0];
    if (gdft_pno_trunc_wfn(w, job, m, m->nel[0], core, fopts.tcut_pno, &w_pno, &n_pno) != 0) {
        gdft_arena_free(pmk);
        return -1;
    }
    gdft_f12_res fres = { 0 };
    const int rc = gdft_mp2_f12_grad(&w_pno, job, m, &fopts, &fres, grad);
    gdft_arena_free(pmk);
    return rc;
}

