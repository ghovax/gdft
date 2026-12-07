/* Constrained DFT (CDFT) with Exact Concave Newton-Raphson Lagrange Multipliers,
 * Exact Analytic Nuclear Gradients, and Non-Orthogonal CI (NOCI / CDFT-CI) Diabatic Couplings. */
#include "../priv.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_scf.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _CDFT_CON_TOL = 1e-10;
static const double _CDFT_SCF_TOL = 1e-11;
static const int _CDFT_MAX_LAMBDA_IT = 40;
static const int _CDFT_MAX_SCF_IT = 120;

/* Build fragment indicator array frag_mask[0..n-1] and symmetric Mulliken/projected weight matrix
 * W_{mu,nu} = 0.5 * (I_mu + I_nu) * S_{mu,nu} (exact analytic nuclear derivative via ipovlp!). */
static void cdft_build_wmat(const gdft_mol *m, const gdft_cdft_constraint *con,
    const double *ovlp, double *frag_ao, double *wmat) {
    const int64_t n = m->nao;
    memset(frag_ao, 0, (size_t)n * sizeof(double));
    for (int64_t s = 0; s < m->nbas; s++) {
        const int atm = (int)m->sh_atm[s];
        int in_frag = 0;
        for (int k = 0; k < con->natm_frag; k++) {
            if (con->frag_atoms[k] == atm) { in_frag = 1; break; }
        }
        if (in_frag) {
            for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
                frag_ao[mu] = 1.0;
        }
    }
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t nu = 0; nu < n; nu++)
            wmat[mu * n + nu] = 0.5 * (frag_ao[mu] + frag_ao[nu]) * ovlp[mu * n + nu];
}

/* Solve constrained SCF for fixed Lagrange multiplier V_c (spin-restricted or unrestricted HF/DF):
 * F_s(V_c) = H_core + J[D_tot] - K[D_s] + sgn_s * V_c * W_c
 * Returns electronic+nuclear energy E, constraint value N_actual = Tr[D_eff W_c],
 * and exact linear-response curvature dN/dV_c = 2 * sum_{i,a} |W_{ia}|^2 / (eps_i - eps_a). */
static int cdft_solve_scf_fixed_v(const gdft_job *job, const gdft_mol *m, const gdft_dfit *df,
    const double *h_ao, const double *s_ao, const double *x_orth, const double *wmat,
    int is_spin, double v_c, double *c_mo, double *eps_mo, double *d_tot, double *d_sp,
    double *e_out, double *n_act_out, double *dndv_out) {
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m->nao, nn = n * n, nfit = df->nfit;
    const int ns = m->nspin;

    const gdft_mark am = gdft_arena_mark();
    double *f_ao = gdft_take((size_t)(ns * nn) * sizeof(double));
    double *f_orth = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *c_new = gdft_take((size_t)nn * sizeof(double));
    double *d_prev = gdft_take((size_t)(ns * nn) * sizeof(double));
    double *j_ao = gdft_take((size_t)nn * sizeof(double));
    double *k_ao = gdft_take((size_t)nn * sizeof(double));
    double *k_sp = gdft_take_zeros((size_t)(ns * nn) * sizeof(double));
    double *q_aux = gdft_take((size_t)(nfit > 0 ? nfit : 1) * sizeof(double));
    double *c_occ = gdft_take((size_t)nn * sizeof(double));
    double *w_mo = gdft_take((size_t)nn * sizeof(double));
    if (!f_ao || !f_orth || !tmp || !c_new || !d_prev || !j_ao || !k_ao || !k_sp || !q_aux || !c_occ || !w_mo) {
        gdft_arena_free(am);
        return -1;
    }

    int saved_blas = bl->get_threads ? bl->get_threads() : 1;
    const int64_t ex_chunk = nfit > 64 ? 64 : (nfit > 0 ? nfit : 1);
    double e_tot = 0.0;
    const double e_nuc = gdft_enuc(m->natm, m->zval, m->xyz_d);

    /* Initialize K[d_sp] from initial occupied MOs in O(N_aux * N^2 * N_occ) */
    for (int s = 0; s < ns; s++) {
        const int64_t nocc = (ns == 1) ? m->nocc : m->nel[s];
        const double occ_w = (ns == 1) ? 2.0 : 1.0;
        double *ks = k_sp + (int64_t)s * nn;
        if (nocc > 0 && nfit > 0) {
            const double *cs = c_mo + (int64_t)s * nn;
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(c_occ + mu * nocc, cs + mu * n, (size_t)nocc * sizeof(double));
            if (gdft_df_ex_f(bl, nfit, n, nocc, df->store, c_occ, ex_chunk, nth, ks) != 0) {
                gdft_arena_free(am);
                return -1;
            }
            if (occ_w != 1.0)
                for (int64_t i = 0; i < nn; i++) ks[i] *= occ_w;
        }
    }

    for (int it = 0; it < _CDFT_MAX_SCF_IT; it++) {
        memcpy(d_prev, d_sp, (size_t)(ns * nn) * sizeof(double));
        if (ns == 1) {
            memcpy(d_tot, d_sp, (size_t)nn * sizeof(double));
        } else {
            for (int64_t i = 0; i < nn; i++) d_tot[i] = d_sp[i] + d_sp[nn + i];
        }

        /* Build DF Coulomb J[d_tot] via BLAS matrix-vector products */
        if (nfit > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, nn, 1.0, df->store, nn, d_tot, 1, 0.0, q_aux, 1);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nn, 1, nfit, 1.0, df->store, nn, q_aux, 1, 0.0, j_ao, 1);
        } else {
            memset(j_ao, 0, (size_t)nn * sizeof(double));
        }

        double e1 = 0.0, e2 = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            e1 += h_ao[i] * d_tot[i];
            e2 += 0.5 * j_ao[i] * d_tot[i];
        }

        for (int s = 0; s < ns; s++) {
            const double *ds = d_sp + (int64_t)s * nn;
            const double k_scale = (ns == 1) ? 0.5 : 1.0;
            double *ks = k_sp + (int64_t)s * nn;
            for (int64_t i = 0; i < nn; i++) e2 -= 0.5 * k_scale * ks[i] * ds[i];

            const double sgn_v = (is_spin && s == 1) ? -1.0 : 1.0;
            double *fs = f_ao + (int64_t)s * nn;
            for (int64_t i = 0; i < nn; i++)
                fs[i] = h_ao[i] + j_ao[i] - k_scale * ks[i] + sgn_v * v_c * wmat[i];

            /* Transform F_orth = X^T F X and diagonalize */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, fs, n, x_orth, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, x_orth, n, tmp, n, 0.0, f_orth, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i + 1; j < n; j++) {
                    const double avg = 0.5 * (f_orth[i * n + j] + f_orth[j * n + i]);
                    f_orth[i * n + j] = avg; f_orth[j * n + i] = avg;
                }
            gdft_eigh(bl, n, f_orth, eps_mo + (int64_t)s * n);
            /* f_orth rows are eigenvectors -> C_mo = X * f_orth^T */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, x_orth, n, f_orth, n, 0.0, c_mo + (int64_t)s * nn, n);

            const int64_t nocc = (ns == 1) ? m->nocc : m->nel[s];
            const double occ_w = (ns == 1) ? 2.0 : 1.0;
            const double *cs = c_mo + (int64_t)s * nn;
            if (nocc > 0) {
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(c_occ + mu * nocc, cs + mu * n, (size_t)nocc * sizeof(double));
                bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, nocc, occ_w, c_occ, nocc, 0.0, c_new, n);
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = i + 1; j < n; j++)
                        c_new[j * n + i] = c_new[i * n + j];
                if (nfit > 0) {
                    if (gdft_df_ex_f(bl, nfit, n, nocc, df->store, c_occ, ex_chunk, nth, k_ao) != 0) {
                        gdft_arena_free(am);
                        return -1;
                    }
                    if (occ_w != 1.0)
                        for (int64_t i = 0; i < nn; i++) k_ao[i] *= occ_w;
                } else {
                    memset(k_ao, 0, (size_t)nn * sizeof(double));
                }
            } else {
                memset(c_new, 0, (size_t)nn * sizeof(double));
                memset(k_ao, 0, (size_t)nn * sizeof(double));
            }
            const double damp = (it > 0) ? 0.25 : 0.0;
            for (int64_t i = 0; i < nn; i++) {
                d_sp[(int64_t)s * nn + i] = (1.0 - damp) * c_new[i] + damp * d_prev[(int64_t)s * nn + i];
                ks[i] = (1.0 - damp) * k_ao[i] + damp * ks[i];
            }
        }

        e_tot = e_nuc + e1 + e2;
        double max_dd = 0.0;
        for (int64_t i = 0; i < ns * nn; i++) {
            const double dd = fabs(d_sp[i] - d_prev[i]);
            if (dd > max_dd) max_dd = dd;
        }
        if (it > 1 && max_dd < _CDFT_SCF_TOL) break;
    }

    if (ns == 1) memcpy(d_tot, d_sp, (size_t)nn * sizeof(double));
    else for (int64_t i = 0; i < nn; i++) d_tot[i] = d_sp[i] + d_sp[nn + i];

    /* Constraint value N_actual and exact linear-response curvature dN/dV_c */
    double n_act = 0.0, dndv = 0.0;
    for (int s = 0; s < ns; s++) {
        const double *ds = d_sp + (int64_t)s * nn;
        const double sgn_v = (is_spin && s == 1) ? -1.0 : 1.0;
        for (int64_t i = 0; i < nn; i++) n_act += sgn_v * ds[i] * wmat[i];

        const double *cs = c_mo + (int64_t)s * nn;
        const double *es = eps_mo + (int64_t)s * n;
        const int64_t nocc = (ns == 1) ? m->nocc : m->nel[s];
        const double occ_w = (ns == 1) ? 4.0 : 2.0;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, wmat, n, cs, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, cs, n, tmp, n, 0.0, w_mo, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:dndv) num_threads(nth)
#endif
        for (int64_t i = 0; i < nocc; i++) {
            for (int64_t a = nocc; a < n; a++) {
                const double wia = w_mo[i * n + a];
                const double den = es[i] - es[a];
                if (fabs(den) > 1e-10) dndv += occ_w * wia * wia / den;
            }
        }
    }
    (void)s_ao;
    if (bl->set_threads) bl->set_threads(saved_blas);

    *e_out = e_tot;
    *n_act_out = n_act;
    *dndv_out = dndv;
    gdft_arena_free(am);
    return 0;
}

/* Constrained DFT (CDFT) with exact analytic nuclear gradient */
int gdft_cdft_run(const gdft_job *job, const gdft_cdft_constraint *con,
    gdft_cdft_res *res, double *C_out, double *D_out, double *grad_out) {
    if (!job || !con || !res || con->natm_frag <= 0 || !con->frag_atoms) return -1;
    memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0) return -1;
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m.nao, nn = n * n;
    const int ns = m.nspin;

    /* Run initial unconstrained SCF to get DF integrals & starting density */
    gdft_wfn w0 = { 0 };
    gdft_res scf_r = { 0 };
    double mark_t = 0.0;
    if (gdft_scf_run(&w0, job, &m, NULL, NULL, 0, &scf_r, &mark_t) != 0 || scf_r.scf_unconv || !w0.dfb || w0.df.pack) {
        gdft_wfn_free(&w0, job);
        gdft_mol_free(&m);
        return -1;
    }

    double *s_ao = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, nth);
    double *t_ao = gdft_vec_ints(job->ci->kin, &m, m.env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, &m, m.env, 1, nth);
    if (!s_ao || !t_ao || !v_ao) {
        free(s_ao); free(t_ao); free(v_ao);
        gdft_wfn_free(&w0, job); gdft_mol_free(&m);
        return -1;
    }

    const gdft_mark am = gdft_arena_mark();
    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    double *s_eig = gdft_take((size_t)nn * sizeof(double));
    double *s_ev = gdft_take((size_t)n * sizeof(double));
    double *x_orth = gdft_take((size_t)nn * sizeof(double));
    double *frag_ao = gdft_take((size_t)n * sizeof(double));
    double *wmat = gdft_take((size_t)nn * sizeof(double));
    double *c_mo = gdft_take((size_t)(ns * nn) * sizeof(double));
    double *eps_mo = gdft_take((size_t)(ns * n) * sizeof(double));
    double *d_tot = gdft_take((size_t)nn * sizeof(double));
    double *d_sp = gdft_take((size_t)(ns * nn) * sizeof(double));
    if (!h_ao || !s_eig || !s_ev || !x_orth || !frag_ao || !wmat || !c_mo || !eps_mo || !d_tot || !d_sp) {
        free(s_ao); free(t_ao); free(v_ao);
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m);
        return -1;
    }

    for (int64_t i = 0; i < nn; i++) h_ao[i] = t_ao[i] + v_ao[i];
    free(t_ao); free(v_ao);
    if (m.necp) gdft_ecp_add(&m, bl, nth, h_ao, 1e-12);

    /* Symmetric orthogonalizer X = S^{-1/2} (BCSR for n >= 256). */
    int cdft_z_ok = 0;
    if (n >= 256) {
        gdft_bcsr sb = { 0 }, zb = { 0 };
        if (gdft_bcsr_from_dense(n, 16, s_ao, 1e-8, &sb) == 0
            && gdft_bcsr_sinvhalf(bl, &sb, 1e-8, 1e-8, 40, &zb, NULL, nth) == 0
            && gdft_bcsr_to_dense(&zb, x_orth) == 0)
            cdft_z_ok = 1;
    }
    if (!cdft_z_ok) {
        memcpy(s_eig, s_ao, (size_t)nn * sizeof(double));
        gdft_eigh(bl, n, s_eig, s_ev);
        double *tmp_x = gdft_take((size_t)nn * sizeof(double));
        for (int64_t k = 0; k < n; k++) {
            const double inv = (s_ev[k] > 1e-12) ? (1.0 / sqrt(s_ev[k])) : 0.0;
            for (int64_t j = 0; j < n; j++) tmp_x[k * n + j] = s_eig[k * n + j] * inv;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, tmp_x, n, s_eig, n, 0.0, x_orth, n);
    }

    cdft_build_wmat(&m, con, s_ao, frag_ao, wmat);

    /* Initialize MOs and density from unconstrained SCF */
    for (int s = 0; s < ns; s++) {
        const double *wC = w0.C_f + (int64_t)s * n * w0.nmo;
        double *c_dst = c_mo + (int64_t)s * nn;
        memset(c_dst, 0, (size_t)nn * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(c_dst + mu * n, wC + mu * w0.nmo, (size_t)w0.nmo * sizeof(double));
    }
    if (ns == 1) {
        memcpy(d_sp, w0.D_f, (size_t)nn * sizeof(double));
    } else {
        memcpy(d_sp, w0.Ds_f, (size_t)(2 * nn) * sizeof(double));
    }

    /* Optimize Lagrange multiplier V_c via exact concave Newton-Raphson */
    double v_c = 0.0, e_cdft = 0.0, n_act = 0.0, dndv = 0.0;
    int niter = 0;
    for (int it = 0; it < _CDFT_MAX_LAMBDA_IT; it++) {
        niter = it + 1;
        if (cdft_solve_scf_fixed_v(job, &m, &w0.df, h_ao, s_ao, x_orth, wmat,
                con->is_spin, v_c, c_mo, eps_mo, d_tot, d_sp, &e_cdft, &n_act, &dndv) != 0) {
            free(s_ao); gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m);
            return -1;
        }
        const double err = n_act - con->target;
        if (fabs(err) < _CDFT_CON_TOL) break;
        /* Newton step: dN/dV_c <= 0 (concave functional W(V_c)), so dV = -err / dndv */
        double dv = (fabs(dndv) > 1e-10) ? (-err / dndv) : (err > 0.0 ? 0.2 : -0.2);
        if (dv > 2.0) dv = 2.0;
        if (dv < -2.0) dv = -2.0;
        v_c += dv;
    }

    res->e_cdft = e_cdft;
    res->w_func = e_cdft + v_c * (n_act - con->target);
    res->lambda_opt = v_c;
    res->actual_val = n_act;
    res->niter = niter;

    if (C_out) memcpy(C_out, c_mo, (size_t)(ns * nn) * sizeof(double));
    if (D_out) memcpy(D_out, d_tot, (size_t)nn * sizeof(double));

    /* Exact analytic CDFT nuclear gradient:
     * dE_CDFT/dR = dE_nuc/dR + Tr[D dH/dR] + dE_2e(DF)/dR - Tr[W_eff dS/dR] + V_c Tr[D_eff dW_c/dR]
     * Note: dW_c/dR = 0.5*(I_mu + I_nu) dS_{mu,nu}/dR, so we fold -V_c * 0.5*(I_mu + I_nu) * D_eff[mu,nu]
     * directly into the overlap-weighted density wdens passed to gdft_grad_1e! */
    if (grad_out) {
        memset(grad_out, 0, (size_t)(3 * m.natm) * sizeof(double));
        /* Nuclear repulsion gradient */
        for (int a = 0; a < m.natm; a++) {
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
        }

        double *wdens = gdft_take_zeros((size_t)nn * sizeof(double));
        for (int s = 0; s < ns; s++) {
            const double *cs = c_mo + (int64_t)s * nn;
            const double *es = eps_mo + (int64_t)s * n;
            const double *ds = d_sp + (int64_t)s * nn;
            const int64_t nocc = (ns == 1) ? m.nocc : m.nel[s];
            const double occ_w = (ns == 1) ? 2.0 : 1.0;
            const double sgn_v = (con->is_spin && s == 1) ? -1.0 : 1.0;
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++) {
                    double q = 0.0;
                    for (int64_t k = 0; k < nocc; k++) q += occ_w * es[k] * cs[mu * n + k] * cs[nu * n + k];
                    /* gdft_grad_1e subtracts Tr[wdens dS/dR], so adding -V_c*sgn_v*0.5*(I_mu+I_nu)*ds adds +V_c Tr[D dW/dR]! */
                    wdens[mu * n + nu] += q - sgn_v * v_c * 0.5 * (frag_ao[mu] + frag_ao[nu]) * ds[mu * n + nu];
                }
        }
        gdft_grad_1e(job, &m, d_tot, wdens, nth, grad_out);

        /* Exact DF 2e gradient with constrained occupied MOs */
        const double *occ_ptrs[2];
        int64_t no_arr[2];
        double *c_occ_buf = gdft_take((size_t)(ns * nn) * sizeof(double));
        for (int s = 0; s < ns; s++) {
            const int64_t nocc = (ns == 1) ? m.nocc : m.nel[s];
            no_arr[s] = nocc;
            double *dst = c_occ_buf + (int64_t)s * nn;
            const double *cs = c_mo + (int64_t)s * nn;
            const double socc = (ns == 1) ? sqrt(2.0) : 1.0;
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t k = 0; k < nocc; k++)
                    dst[mu * nocc + k] = socc * cs[mu * n + k];
            occ_ptrs[s] = dst;
        }
        gdft_dfit_grad(&w0.df, job, &m, w0.schwarz, d_tot, occ_ptrs, no_arr, ns, grad_out);
    }

    free(s_ao);
    gdft_arena_free(am);
    gdft_wfn_free(&w0, job);
    gdft_mol_free(&m);
    return 0;
}

/* Matrix determinant & inverse of real (o x o) matrix for NOCI biorthogonal overlap */
static int noci_inv_det(int64_t o, const double *a_in, double *inv_out, double *det_out,
    double *lu, int64_t *piv) {
    memcpy(lu, a_in, (size_t)(o * o) * sizeof(double));
    for (int64_t i = 0; i < o; i++) piv[i] = i;
    double det = 1.0;
    for (int64_t k = 0; k < o; k++) {
        int64_t p = k;
        double mx = fabs(lu[k * o + k]);
        for (int64_t i = k + 1; i < o; i++) {
            const double v = fabs(lu[i * o + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (mx < 1e-14) { *det_out = 0.0; return -1; }
        if (p != k) {
            det = -det;
            int64_t tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
            for (int64_t j = 0; j < o; j++) {
                double t = lu[k * o + j]; lu[k * o + j] = lu[p * o + j]; lu[p * o + j] = t;
            }
        }
        det *= lu[k * o + k];
        for (int64_t i = k + 1; i < o; i++) {
            lu[i * o + k] /= lu[k * o + k];
            for (int64_t j = k + 1; j < o; j++) lu[i * o + j] -= lu[i * o + k] * lu[k * o + j];
        }
    }
    *det_out = det;
    for (int64_t col = 0; col < o; col++) {
        for (int64_t i = 0; i < o; i++) {
            double s = (piv[i] == col) ? 1.0 : 0.0;
            for (int64_t j = 0; j < i; j++) s -= lu[i * o + j] * inv_out[j * o + col];
            inv_out[i * o + col] = s;
        }
        for (int64_t i = o - 1; i >= 0; i--) {
            double s = inv_out[i * o + col];
            for (int64_t j = i + 1; j < o; j++) s -= lu[i * o + j] * inv_out[j * o + col];
            inv_out[i * o + col] = s / lu[i * o + i];
        }
    }
    return 0;
}

/* Non-Orthogonal CI (NOCI / CDFT-CI) exact diabatic coupling H_ab and adiabatic states */
int gdft_noci_coupling(const gdft_job *job, const double *C_a, const double *C_b, gdft_noci_res *res) {
    if (!job || !C_a || !C_b || !res) return -1;
    memset(res, 0, sizeof(*res));

    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0) return -1;
    gdft_wfn w0 = { 0 };
    gdft_res scf_r = { 0 };
    double mk = 0.0;
    if (gdft_scf_run(&w0, job, &m, NULL, NULL, 0, &scf_r, &mk) != 0 || scf_r.scf_unconv || !w0.dfb || w0.df.pack) {
        gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = m.nao, nn = n * n, nfit = w0.df.nfit, o = m.nocc;
    double *s_ao = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, nth);
    double *t_ao = gdft_vec_ints(job->ci->kin, &m, m.env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, &m, m.env, 1, nth);
    if (!s_ao || !t_ao || !v_ao) {
        free(s_ao); free(t_ao); free(v_ao);
        gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    const gdft_mark am = gdft_arena_mark();
    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    double *ca_o = gdft_take((size_t)(n * o) * sizeof(double));
    double *cb_o = gdft_take((size_t)(n * o) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * o) * sizeof(double));
    double *m_ov = gdft_take((size_t)(o * o) * sizeof(double));
    double *m_inv = gdft_take((size_t)(o * o) * sizeof(double));
    double *lu = gdft_take((size_t)(o * o) * sizeof(double));
    int64_t *piv = gdft_take((size_t)o * sizeof(int64_t));
    double *p_aa = gdft_take((size_t)nn * sizeof(double));
    double *p_bb = gdft_take((size_t)nn * sizeof(double));
    double *p_ab = gdft_take((size_t)nn * sizeof(double));
    double *t_nn = gdft_take((size_t)nn * sizeof(double));
    if (!h_ao || !ca_o || !cb_o || !tmp || !m_ov || !m_inv || !lu || !piv || !p_aa || !p_bb || !p_ab || !t_nn) {
        free(s_ao); free(t_ao); free(v_ao);
        gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m); return -1;
    }

    for (int64_t i = 0; i < nn; i++) h_ao[i] = t_ao[i] + v_ao[i];
    free(t_ao); free(v_ao);
    if (m.necp) gdft_ecp_add(&m, bl, nth, h_ao, 1e-12);

    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(ca_o + mu * o, C_a + mu * n, (size_t)o * sizeof(double));
        memcpy(cb_o + mu * o, C_b + mu * n, (size_t)o * sizeof(double));
    }

    /* Overlap matrix M = C_a^T S C_b */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, s_ao, n, cb_o, o, 0.0, tmp, o);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, ca_o, o, tmp, o, 0.0, m_ov, o);

    double det_m = 0.0;
    const int inv_ok = (noci_inv_det(o, m_ov, m_inv, &det_m, lu, piv) == 0);
    const double s_ab = inv_ok ? (det_m * det_m) : 0.0;

    /* Densities P_aa, P_bb, and biorthogonal transition density P_ab = 2 * C_b M^{-1} C_a^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 2.0, ca_o, o, ca_o, o, 0.0, p_aa, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 2.0, cb_o, o, cb_o, o, 0.0, p_bb, n);
    if (inv_ok) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 2.0, cb_o, o, m_inv, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp, o, ca_o, o, 0.0, p_ab, n);
    } else {
        memset(p_ab, 0, (size_t)nn * sizeof(double));
    }

    const double e_nuc = gdft_enuc(m.natm, m.zval, m.xyz_d);
    double *c_ab_l = gdft_take((size_t)(n * o + 1) * sizeof(double));
    if (!c_ab_l) {
        free(s_ao); gdft_arena_free(am); gdft_wfn_free(&w0, job); gdft_mol_free(&m);
        return -1;
    }
    if (inv_ok)
        for (int64_t q = 0; q < n * o; q++) c_ab_l[q] = 0.5 * tmp[q];
    const double *p_list[3] = { p_aa, p_bb, p_ab };
    const double *cl_list[3] = { ca_o, cb_o, c_ab_l };
    const double *cr_list[3] = { ca_o, cb_o, ca_o };
    double e_list[3] = { 0.0, 0.0, 0.0 };
    for (int idx = 0; idx < 3; idx++) {
        if (idx == 2 && !inv_ok) { e_list[2] = 0.0; continue; }
        const double *pm = p_list[idx];
        const double *c_l = cl_list[idx], *c_r = cr_list[idx];
        double e1 = 0.0, ej = 0.0, ek = 0.0;
        for (int64_t i = 0; i < nn; i++) e1 += h_ao[i] * pm[i];
        const int par_ci = (nth > 1 && nfit > 1);
        const int saved_blas = (par_ci && bl->get_threads) ? bl->get_threads() : 0;
        if (par_ci && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel reduction(+:ej,ek) num_threads(nth) if (par_ci)
#endif
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *t1 = gdft_take((size_t)(n * o + 1) * sizeof(double));
            double *m1 = gdft_take((size_t)(o * o + 1) * sizeof(double));
            double *t2 = (idx == 2) ? gdft_take((size_t)(n * o + 1) * sizeof(double)) : NULL;
            double *m2 = (idx == 2) ? gdft_take((size_t)(o * o + 1) * sizeof(double)) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t P = 0; P < nfit; P++) {
                if (!t1 || !m1 || (idx == 2 && (!t2 || !m2)))
                    continue;
                const double *bp = w0.dfb + P * nn;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bp, n, c_l, o, 0.0, t1, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c_l, o, t1, o, 0.0, m1, o);
                double tr = 0.0, k_loc = 0.0;
                if (idx < 2) {
                    for (int64_t i = 0; i < o; i++) tr += 2.0 * m1[i * o + i];
                    for (int64_t q = 0; q < o * o; q++) k_loc += m1[q] * m1[q];
                } else {
                    for (int64_t q = 0; q < n * o; q++) tr += 2.0 * c_r[q] * t1[q];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bp, n, c_r, o, 0.0, t2, o);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c_r, o, t2, o, 0.0, m2, o);
                    for (int64_t q = 0; q < o * o; q++) k_loc += m1[q] * m2[q];
                }
                ej += 0.5 * tr * tr;
                ek += k_loc;
            }
            gdft_arena_free(tmark);
        }
        if (par_ci && bl->set_threads && saved_blas > 0) bl->set_threads(saved_blas);
        e_list[idx] = e_nuc + e1 + ej - ek;
    }

    const double h_aa = e_list[0];
    const double h_bb = e_list[1];
    const double h_ab = s_ab * e_list[2];

    res->s_ab = s_ab;
    res->h_aa = h_aa;
    res->h_bb = h_bb;
    res->h_ab = h_ab;
    const double denom = 1.0 - s_ab * s_ab;
    res->v_coupling = (fabs(denom) > 1e-12) ? ((h_ab - 0.5 * (h_aa + h_bb) * s_ab) / denom) : 0.0;

    /* Solve 2x2 generalized eigenvalue problem H c = E S c */
    if (fabs(denom) > 1e-12) {
        const double b_coef = -(h_aa + h_bb - 2.0 * h_ab * s_ab) / denom;
        const double c_coef = (h_aa * h_bb - h_ab * h_ab) / denom;
        const double disc = fmax(0.0, b_coef * b_coef - 4.0 * c_coef);
        res->e_adiab[0] = 0.5 * (-b_coef - sqrt(disc));
        res->e_adiab[1] = 0.5 * (-b_coef + sqrt(disc));
    } else {
        res->e_adiab[0] = h_aa;
        res->e_adiab[1] = h_bb;
    }

    free(s_ao);
    gdft_arena_free(am);
    gdft_wfn_free(&w0, job);
    gdft_mol_free(&m);
    return 0;
}
