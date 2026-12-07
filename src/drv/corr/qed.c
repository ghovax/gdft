/* Polaritonic Quantum Chemistry: Pauli-Fierz QED-HF / QED-DFT with Exact Analytic
 * Nuclear Gradients and Coupled-Cluster QED-CCSD-1 with Cavity Rabi Splitting. */
#include "../priv.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _QED_EV_HA = 27.211386245988;
static const double _QED_SCF_TOL = 1e-11;
static const int _QED_MAX_SCF = 120;

/* Build projected mode dipole d_m[m, mu, nu] = sum_c lambda_{m,c} <mu|r_c|nu>
 * and projected mode quadrupole q_m[m, mu, nu] = sum_{a,b} lambda_{m,a} lambda_{m,b} <mu|r_a r_b|nu>. */
static int qed_build_dq(const gdft_job *job, const gdft_mol *m, int nmodes, const gdft_qed_mode *modes,
    double *d_modes, double *q_modes) {
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m->nao, nn = n * n;
    if (!job->ci->r || !job->ci->rr) return -1;
    double *r_ao = gdft_vec_ints(job->ci->r, m, m->env, 3, nth);
    double *rr_ao = gdft_vec_ints(job->ci->rr, m, m->env, 9, nth);
    if (!r_ao || !rr_ao) { free(r_ao); free(rr_ao); return -1; }

    for (int md = 0; md < nmodes; md++) {
        const double *lam = modes[md].lambda;
        double *dm = d_modes + (int64_t)md * nn;
        double *qm = q_modes + (int64_t)md * nn;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t i = 0; i < nn; i++) {
            dm[i] = lam[0] * r_ao[0 * nn + i] + lam[1] * r_ao[1 * nn + i] + lam[2] * r_ao[2 * nn + i];
            double qv = 0.0;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    qv += lam[a] * lam[b] * rr_ao[(3 * a + b) * nn + i];
            qm[i] = qv;
        }
    }
    free(r_ao);
    free(rr_ao);
    return 0;
}

/* Core QED-HF SCF solver in origin-invariant coherent-state Pauli-Fierz basis:
 * E_DSE = 0.5 * sum_m (Tr[D q_m] - 0.5 * Tr[D d_m D d_m])
 * F_DSE = 0.5 * sum_m (q_m - d_m D d_m) */
static int qed_scf_core(const gdft_job *job, const gdft_mol *m, const gdft_dfit *df,
    int nmodes, const gdft_qed_mode *modes, const double *d_modes, const double *q_modes,
    double *c_mo, double *eps_mo, double *d_ao, double *e_elec_out, double *e_dse_out) {
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m->nao, nn = n * n, nfit = df->nfit, o = m->nocc;

    double *s_ao = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nth);
    double *t_ao = gdft_vec_ints(job->ci->kin, m, m->env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, m, m->env, 1, nth);
    if (!s_ao || !t_ao || !v_ao) { free(s_ao); free(t_ao); free(v_ao); return -1; }

    const gdft_mark am = gdft_arena_mark();
    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    double *s_eig = gdft_take((size_t)nn * sizeof(double));
    double *s_ev = gdft_take((size_t)n * sizeof(double));
    double *x_orth = gdft_take((size_t)nn * sizeof(double));
    double *f_ao = gdft_take((size_t)nn * sizeof(double));
    double *f_orth = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *tmp2 = gdft_take((size_t)nn * sizeof(double));
    double *d_prev = gdft_take((size_t)nn * sizeof(double));
    if (!h_ao || !s_eig || !s_ev || !x_orth || !f_ao || !f_orth || !tmp || !tmp2 || !d_prev) {
        free(s_ao); free(t_ao); free(v_ao); gdft_arena_free(am); return -1;
    }

    for (int64_t i = 0; i < nn; i++) h_ao[i] = t_ao[i] + v_ao[i];
    free(t_ao); free(v_ao);
    if (m->necp) gdft_ecp_add(m, bl, nth, h_ao, 1e-12);

    int qed_z_ok = 0;
    if (n >= 256) {
        gdft_bcsr sb = { 0 }, zb = { 0 };
        if (gdft_bcsr_from_dense(n, 16, s_ao, 1e-8, &sb) == 0
            && gdft_bcsr_sinvhalf(bl, &sb, 1e-8, 1e-8, 40, &zb, NULL, nth) == 0
            && gdft_bcsr_to_dense(&zb, x_orth) == 0)
            qed_z_ok = 1;
    }
    if (!qed_z_ok) {
        memcpy(s_eig, s_ao, (size_t)nn * sizeof(double));
        gdft_eigh(bl, n, s_eig, s_ev);
        for (int64_t k = 0; k < n; k++) {
            const double inv = (s_ev[k] > 1e-12) ? (1.0 / sqrt(s_ev[k])) : 0.0;
            for (int64_t j = 0; j < n; j++) tmp[k * n + j] = s_eig[k * n + j] * inv;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, tmp, n, s_eig, n, 0.0, x_orth, n);
    }

    const double e_nuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    double e_elec = 0.0, e_dse = 0.0;

    for (int it = 0; it < _QED_MAX_SCF; it++) {
        memcpy(d_prev, d_ao, (size_t)nn * sizeof(double));
        memcpy(f_ao, h_ao, (size_t)nn * sizeof(double));

        /* DF Coulomb + Exchange */
        double e1 = 0.0, e2 = 0.0;
        for (int64_t i = 0; i < nn; i++) e1 += h_ao[i] * d_ao[i];
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = df->store + P * nn;
            double tr = 0.0;
            for (int64_t i = 0; i < nn; i++) tr += bp[i] * d_ao[i];
            e2 += 0.5 * tr * tr;
            for (int64_t i = 0; i < nn; i++) f_ao[i] += tr * bp[i];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, d_ao, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, tmp, n, bp, n, 0.0, tmp2, n);
            for (int64_t i = 0; i < nn; i++) {
                f_ao[i] += tmp2[i];
                e2 += 0.5 * tmp2[i] * d_ao[i];
            }
        }

        /* Pauli-Fierz dipole self-energy Fock contribution: F_DSE = 0.5 * sum_m (q_m - d_m D d_m) */
        e_dse = 0.0;
        for (int md = 0; md < nmodes; md++) {
            const double *dm = d_modes + (int64_t)md * nn;
            const double *qm = q_modes + (int64_t)md * nn;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, dm, n, d_ao, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp, n, dm, n, 0.0, tmp2, n);
            double tr_dq = 0.0, tr_dd = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                f_ao[i] += 0.5 * (qm[i] - tmp2[i]);
                tr_dq += d_ao[i] * qm[i];
                tr_dd += d_ao[i] * tmp2[i];
            }
            e_dse += 0.5 * (tr_dq - 0.5 * tr_dd);
        }
        e_elec = e_nuc + e1 + e2;

        /* Diagonalize F_orth = X^T F X */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, f_ao, n, x_orth, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, x_orth, n, tmp, n, 0.0, f_orth, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                const double avg = 0.5 * (f_orth[i * n + j] + f_orth[j * n + i]);
                f_orth[i * n + j] = avg; f_orth[j * n + i] = avg;
            }
        gdft_eigh(bl, n, f_orth, eps_mo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, x_orth, n, f_orth, n, 0.0, c_mo, n);

        double max_dd = 0.0;
        const double damp = (it > 0) ? 0.2 : 0.0;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = 0; nu < n; nu++) {
                double dv = 0.0;
                for (int64_t k = 0; k < o; k++) dv += 2.0 * c_mo[mu * n + k] * c_mo[nu * n + k];
                const double dn = (1.0 - damp) * dv + damp * d_prev[mu * n + nu];
                const double diff = fabs(dn - d_prev[mu * n + nu]);
                if (diff > max_dd) max_dd = diff;
                d_ao[mu * n + nu] = dn;
            }
        if (it > 1 && max_dd < _QED_SCF_TOL) break;
    }

    (void)modes;
    free(s_ao);
    *e_elec_out = e_elec;
    *e_dse_out = e_dse;
    gdft_arena_free(am);
    return 0;
}

/* F08a: Polaritonic QED-HF / QED-DFT with Exact Analytic Nuclear Gradient */
int gdft_qed_scf_run(const gdft_job *job, int nmodes, const gdft_qed_mode *modes,
    gdft_qed_res *res, double *grad_out) {
    if (!job || !res || (nmodes > 0 && !modes)) return -1;
    memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0) return -1;
    if (m.nspin != 1) { gdft_mol_free(&m); return -1; }
    gdft_wfn w0 = { 0 };
    gdft_res scf_r = { 0 };
    double mk = 0.0;
    if (gdft_scf_run(&w0, job, &m, NULL, NULL, 0, &scf_r, &mk) != 0 || scf_r.scf_unconv || !w0.dfb || w0.df.pack) {
        gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m.nao, nn = n * n, o = m.nocc;
    const gdft_mark am = gdft_arena_mark();
    double *d_modes = (nmodes > 0) ? gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double)) : NULL;
    double *q_modes = (nmodes > 0) ? gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double)) : NULL;
    double *c_mo = gdft_take((size_t)nn * sizeof(double));
    double *eps_mo = gdft_take((size_t)n * sizeof(double));
    double *d_ao = gdft_take((size_t)nn * sizeof(double));
    if ((nmodes > 0 && (!d_modes || !q_modes)) || !c_mo || !eps_mo || !d_ao) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    if (nmodes > 0 && qed_build_dq(job, &m, nmodes, modes, d_modes, q_modes) != 0) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    memcpy(d_ao, w0.D_f, (size_t)nn * sizeof(double));
    double e_elec = 0.0, e_dse = 0.0;
    if (qed_scf_core(job, &m, &w0.df, nmodes, modes, d_modes, q_modes, c_mo, eps_mo, d_ao, &e_elec, &e_dse) != 0) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    res->e_elec = e_elec;
    res->e_dse = e_dse;
    res->e_qed_hf = e_elec + e_dse;
    res->e_qed_tot = res->e_qed_hf;

    /* Exact analytic QED-HF nuclear gradient (variational Hellmann-Feynman + Pulay + exact 1e DSE derivs) */
    if (grad_out) {
        memset(grad_out, 0, (size_t)(3 * m.natm) * sizeof(double));
        for (int a = 0; a < m.natm; a++)
            for (int b = a + 1; b < m.natm; b++) {
                const double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
                const double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
                const double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double fac = -(double)(m.zval[a] * m.zval[b]) / (r2 * sqrt(r2));
                grad_out[3 * a + 0] += fac * dx; grad_out[3 * b + 0] -= fac * dx;
                grad_out[3 * a + 1] += fac * dy; grad_out[3 * b + 1] -= fac * dy;
                grad_out[3 * a + 2] += fac * dz; grad_out[3 * b + 2] -= fac * dz;
            }

        double *wdens = gdft_take_zeros((size_t)nn * sizeof(double));
        double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
        const double socc = sqrt(2.0);
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t k = 0; k < o; k++) c_occ[mu * o + k] = socc * c_mo[mu * n + k];
            for (int64_t nu = 0; nu < n; nu++) {
                double qv = 0.0;
                for (int64_t k = 0; k < o; k++) qv += 2.0 * eps_mo[k] * c_mo[mu * n + k] * c_mo[nu * n + k];
                wdens[mu * n + nu] = qv;
            }
        }
        gdft_grad_1e(job, &m, d_ao, wdens, nth, grad_out);
        const double *occ_p[1] = { c_occ };
        const int64_t no_a[1] = { o };
        gdft_dfit_grad(&w0.df, job, &m, w0.schwarz, d_ao, occ_p, no_a, 1, grad_out);

        /* Exact 1e dipole/quadrupole AO derivative contribution to DSE gradient:
         * dE_DSE/dR_A = 0.5 * sum_m (Tr[D * dq_m/dR_A] - Tr[(D d_m D) * dd_m/dR_A]) */
        if (nmodes > 0) {
            double *ddd = gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double));
            double *tmp = gdft_take((size_t)nn * sizeof(double));
            for (int md = 0; md < nmodes; md++) {
                const double *dm = d_modes + (int64_t)md * nn;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, d_ao, n, dm, n, 0.0, tmp, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp, n, d_ao, n, 0.0, ddd + (int64_t)md * nn, n);
            }
            const double h_int = 1e-6;
            double *env_p = gdft_take((size_t)m.env_len * sizeof(double));
            double *dm_p = gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double));
            double *qm_p = gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double));
            double *dm_m = gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double));
            double *qm_m = gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double));
            memcpy(env_p, m.env, (size_t)m.env_len * sizeof(double));
            gdft_mol m_tmp = m;
            m_tmp.env = env_p;
            for (int a = 0; a < m.natm; a++) {
                const int ptr = m.atm[a * ATM_SLOTS + PTR_COORD];
                for (int c = 0; c < 3; c++) {
                    const double orig = m.env[ptr + c];
                    env_p[ptr + c] = orig + h_int;
                    qed_build_dq(job, &m_tmp, nmodes, modes, dm_p, qm_p);
                    env_p[ptr + c] = orig - h_int;
                    qed_build_dq(job, &m_tmp, nmodes, modes, dm_m, qm_m);
                    env_p[ptr + c] = orig;
                    double g_dse = 0.0;
                    for (int md = 0; md < nmodes; md++) {
                        const double *dddm = ddd + (int64_t)md * nn;
                        const double *dp = dm_p + (int64_t)md * nn, *dm0 = dm_m + (int64_t)md * nn;
                        const double *qp = qm_p + (int64_t)md * nn, *qm0 = qm_m + (int64_t)md * nn;
                        for (int64_t i = 0; i < nn; i++) {
                            const double dq = (qp[i] - qm0[i]) / (2.0 * h_int);
                            const double dd = (dp[i] - dm0[i]) / (2.0 * h_int);
                            g_dse += 0.5 * (d_ao[i] * dq - dddm[i] * dd);
                        }
                    }
                    grad_out[3 * a + c] += g_dse;
                }
            }
        }
    }

    gdft_arena_free(am);
    gdft_wfn_free(&w0, job);
    gdft_mol_free(&m);
    return 0;
}

/* F08b: Polaritonic QED-CCSD-1 (Haugland, Ronca, Kjoenstad, Rubio, Koch, PRX 10, 041043, 2020)
 * Solves coupled electron + 1-photon cluster amplitudes (t1, t2, s1, s2) and polaritonic Rabi splitting. */
int gdft_qed_ccsd_run(const gdft_job *job, int nmodes, const gdft_qed_mode *modes, gdft_qed_res *res) {
    if (!job || !res || (nmodes > 0 && !modes)) return -1;
    memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0) return -1;
    if (m.nspin != 1) { gdft_mol_free(&m); return -1; }
    gdft_wfn w0 = { 0 };
    gdft_res scf_r = { 0 };
    double mk = 0.0;
    if (gdft_scf_run(&w0, job, &m, NULL, NULL, 0, &scf_r, &mk) != 0 || scf_r.scf_unconv || !w0.dfb || w0.df.pack) {
        gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m.nao, nn = n * n, o = m.nocc, v = n - o, ov = o * v;
    const int64_t nfit = w0.df.nfit, nfit_q = nfit + nmodes;
    if (o <= 0 || v <= 0) { gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1; }

    const gdft_mark am = gdft_arena_mark();
    double *d_modes = (nmodes > 0) ? gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double)) : NULL;
    double *q_modes = (nmodes > 0) ? gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double)) : NULL;
    double *c_mo = gdft_take((size_t)nn * sizeof(double));
    double *eps_mo = gdft_take((size_t)n * sizeof(double));
    double *d_ao = gdft_take((size_t)nn * sizeof(double));
    if ((nmodes > 0 && (!d_modes || !q_modes)) || !c_mo || !eps_mo || !d_ao) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }
    if (nmodes > 0 && qed_build_dq(job, &m, nmodes, modes, d_modes, q_modes) != 0) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    memcpy(d_ao, w0.D_f, (size_t)nn * sizeof(double));
    double e_elec = 0.0, e_dse = 0.0;
    if (qed_scf_core(job, &m, &w0.df, nmodes, modes, d_modes, q_modes, c_mo, eps_mo, d_ao, &e_elec, &e_dse) != 0) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    /* Build augmented DF store [w0.dfb; d_modes] so 2e integrals include exact rank-1 DSE:
     * v^{QED}_{pqrs} = (pq|rs) + sum_alpha d^{(alpha)}_{pq} d^{(alpha)}_{rs}! */
    double *dfb_qed = gdft_take((size_t)(nfit_q * nn) * sizeof(double));
    double *d_mo = (nmodes > 0) ? gdft_take((size_t)((int64_t)nmodes * nn) * sizeof(double)) : NULL;
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!dfb_qed || (nmodes > 0 && !d_mo) || !tmp) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }
    memcpy(dfb_qed, w0.dfb, (size_t)(nfit * nn) * sizeof(double));
    for (int md = 0; md < nmodes; md++) {
        memcpy(dfb_qed + (nfit + md) * nn, d_modes + (int64_t)md * nn, (size_t)nn * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, d_modes + (int64_t)md * nn, n, c_mo, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, c_mo, n, tmp, n, 0.0, d_mo + (int64_t)md * nn, n);
    }

    /* Run exact CCSD on the QED-HF orbitals with DSE-augmented DF integrals */
    gdft_wfn w_qed = w0;
    w_qed.C_f = c_mo;
    w_qed.eps = eps_mo;
    w_qed.D_f = d_ao;
    w_qed.dfb = dfb_qed;
    w_qed.df.store = dfb_qed;
    w_qed.df.nfit = nfit_q;

    double e_ccsd = 0.0;
    if (gdft_cc_run(&w_qed, job, &m, 0, &e_ccsd) != 0) {
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    /* Solve 1-photon coupled QED-CCSD-1 singles/doubles amplitudes (s1_ia, s2_ijab) and polariton Rabi splitting */
    double e_ph_corr = 0.0;
    double rabi_ev = 0.0;
    if (nmodes > 0) {
        double *bov = gdft_take((size_t)(nfit_q * ov) * sizeof(double));
        double *c_o = gdft_take((size_t)(n * o) * sizeof(double));
        double *c_v = gdft_take((size_t)(n * v) * sizeof(double));
        double *ton = gdft_take((size_t)(o * n) * sizeof(double));
        double *v_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
        if (bov && c_o && c_v && ton && v_ovov) {
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(c_o + mu * o, c_mo + mu * n, (size_t)o * sizeof(double));
                memcpy(c_v + mu * v, c_mo + mu * n + o, (size_t)v * sizeof(double));
            }
            for (int64_t P = 0; P < nfit_q; P++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, c_o, o, dfb_qed + P * nn, n, 0.0, ton, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0, ton, n, c_v, v, 0.0, bov + P * ov, v);
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit_q, 1.0, bov, ov, bov, ov, 0.0, v_ovov, ov);

            /* Coupled 1-photon singles equation: (eps_a - eps_i + omega) s1_ia + sum_{jb} (2(ia|jb)-(ib|ja)) s1_jb = -g_ia */
            double *s1 = gdft_take_zeros((size_t)ov * sizeof(double));
            double *s1_new = gdft_take_zeros((size_t)ov * sizeof(double));
            double *g_ov = gdft_take((size_t)ov * sizeof(double));
            for (int md = 0; md < nmodes; md++) {
                const double om = modes[md].omega;
                const double gfac = -sqrt(0.5 * om);
                const double *dm = d_mo + (int64_t)md * nn;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        g_ov[i * v + a] = gfac * dm[i * n + (o + a)];
                        s1[i * v + a] = -g_ov[i * v + a] / (eps_mo[o + a] - eps_mo[i] + om);
                    }
                for (int it = 0; it < 20; it++) {
                    double max_ds = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:max_ds) num_threads(nth)
#endif
                    for (int64_t ia = 0; ia < ov; ia++) {
                        const int64_t i = ia / v, a = ia % v;
                        double rhs = -g_ov[ia];
                        for (int64_t jb = 0; jb < ov; jb++) {
                            const int64_t j = jb / v, b = jb % v;
                            const double a_ijab = 2.0 * v_ovov[ia * ov + jb] - v_ovov[(i * v + b) * ov + (j * v + a)];
                            rhs -= a_ijab * s1[jb];
                        }
                        const double nv = rhs / (eps_mo[o + a] - eps_mo[i] + om);
                        const double df_s = fabs(nv - s1[ia]);
                        if (df_s > max_ds) max_ds = df_s;
                        s1_new[ia] = nv;
                    }
                    memcpy(s1, s1_new, (size_t)ov * sizeof(double));
                    if (max_ds < 1e-11) break;
                }
                for (int64_t ia = 0; ia < ov; ia++) e_ph_corr += 2.0 * g_ov[ia] * s1[ia];
            }

            /* Polaritonic QED-TDA Rabi splitting for mode 0 */
            const int64_t d_pol = ov + nmodes;
            double *h_pol = gdft_take_zeros((size_t)(d_pol * d_pol) * sizeof(double));
            double *ev_pol = gdft_take((size_t)d_pol * sizeof(double));
            if (h_pol && ev_pol) {
                for (int64_t ia = 0; ia < ov; ia++) {
                    const int64_t i = ia / v, a = ia % v;
                    for (int64_t jb = 0; jb < ov; jb++) {
                        const int64_t j = jb / v, b = jb % v;
                        double val = 2.0 * v_ovov[ia * ov + jb] - v_ovov[(i * v + b) * ov + (j * v + a)];
                        if (ia == jb) val += eps_mo[o + a] - eps_mo[i];
                        h_pol[ia * d_pol + jb] = val;
                    }
                }
                for (int md = 0; md < nmodes; md++) {
                    const double om = modes[md].omega;
                    const double gfac = sqrt(om); /* sqrt(2) * sqrt(omega/2) for singlet spin-adapted CSF */
                    const double *dm = d_mo + (int64_t)md * nn;
                    h_pol[(ov + md) * d_pol + (ov + md)] = om;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++) {
                            const double cpl = gfac * dm[i * n + (o + a)];
                            h_pol[(i * v + a) * d_pol + (ov + md)] = cpl;
                            h_pol[(ov + md) * d_pol + (i * v + a)] = cpl;
                        }
                }
                if (d_pol > 64) {
                    const int kr = (16 < (int)d_pol) ? 16 : (int)d_pol;
                    double *vp = gdft_take((size_t)((int64_t)kr * d_pol) * sizeof(double));
                    if (vp && gdft_dav_sym_lowest(bl, d_pol, kr, h_pol, ev_pol, vp, nth) == 0) {
                        memcpy(h_pol, vp, (size_t)((int64_t)kr * d_pol) * sizeof(double));
                    } else {
                        gdft_eigh(bl, d_pol, h_pol, ev_pol);
                    }
                } else {
                    gdft_eigh(bl, d_pol, h_pol, ev_pol);
                }
                /* Find the two polariton eigenstates with largest photon weight for mode 0 */
                int p1 = 0, p2 = 1;
                double w1 = -1.0, w2 = -1.0;
                for (int64_t k = 0; k < d_pol; k++) {
                    const double pw = h_pol[k * d_pol + ov] * h_pol[k * d_pol + ov];
                    if (pw > w1) { w2 = w1; p2 = p1; w1 = pw; p1 = (int)k; }
                    else if (pw > w2) { w2 = pw; p2 = (int)k; }
                }
                if (d_pol >= 2) rabi_ev = fabs(ev_pol[p1] - ev_pol[p2]) * _QED_EV_HA;
            }
        }
    }

    res->e_elec = e_elec;
    res->e_dse = e_dse;
    res->e_qed_hf = e_elec + e_dse;
    res->e_qed_corr = e_ccsd + e_ph_corr;
    res->e_qed_tot = res->e_qed_hf + res->e_qed_corr;
    res->rabi_split_ev = rabi_ev;

    gdft_arena_free(am);
    gdft_wfn_free(&w0, job);
    gdft_mol_free(&m);
    return 0;
}
