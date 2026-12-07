/* Numerical electric-field static polarizabilities by central finite differences of the dipole moment.
 *
 * Gaussian Polar Step=N sets the electric-field step to 0.0001N a.u. for numerical differentiation; the engine's
 * analytic CPHF path never engages such a step, so this driver is its only reader (staged gdft_job.polar_step,
 * 0/unset keeps _FIELD_FD_STEP). Each displaced point reuses the existing static-field application in scf.c
 * (F.r in the core Hamiltonian plus the -Z(F.R) nuclear term, with the field term in the grad.c gradient) and
 * reads the total dipole from gdft_prop.mom, adding no new physics. The analytic default path is untouched:
 * nothing dispatches to this driver yet (route stays loud until the pins pass), and existing tests never call it. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft_arena.h"

enum { _FIELD_FD_NAXIS = 3 };
static const double _FIELD_FD_STEP = 1e-4; /* default field step in a.u., Gaussian Step N=1 */
static const double _FIELD_FD_MIN = 1e-8; /* field floor: dipole differences below this are SCF noise */

static double field_step(const gdft_job *job, double field) {
    if (field > 0.0)
        return field;
    if (job->polar_step > 0.0)
        return job->polar_step;
    return _FIELD_FD_STEP;
}

/* central difference of one dipole-component pair: derivative column dmu/dF for the field along one axis */
void gdft_field_fd_diff(const double mu_p[3], const double mu_m[3], double f, double alpha_col[3]) {
    const double inv = 0.5 / f;
    for (int i = 0; i < _FIELD_FD_NAXIS; i++)
        alpha_col[i] = (mu_p[i] - mu_m[i]) * inv;
}

/* total dipole (nuclear minus electronic, atomic units) of one field-displaced SCF point */
static int field_dipole(const gdft_job *job, int axis, double f, double *mu) {
    if (!job || !mu || axis < 0 || axis > 2)
        return -1;
    if (!job->ci || !job->ci->r)
        return -1; /* the field couples through the dipole integrals: without them the SCF ignores F */
    const int natm = job->natm;
    if (natm < 1)
        return -1;
    gdft_job dj = *job;
    dj.efield[0] = job->efield[0];
    dj.efield[1] = job->efield[1];
    dj.efield[2] = job->efield[2];
    dj.efield[axis] += f;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
        dj.scf_err = 1e-6; /* finite differences need a tight SCF noise floor */
    const int cap = 64 * natm + 16;
    gdft_prop prop = { 0 };
    prop.cap = cap;
    prop.eps = malloc((size_t)cap * sizeof(double));
    prop.irr = malloc((size_t)cap * sizeof(int));
    prop.guess = malloc((size_t)cap * sizeof(int));
    prop.cond = malloc((size_t)natm * (size_t)natm * sizeof(double));
    prop.eps_b = malloc((size_t)cap * sizeof(double));
    prop.irr_b = malloc((size_t)cap * sizeof(int));
    prop.guess_b = malloc((size_t)cap * sizeof(int));
    prop.spin = malloc((size_t)natm * (size_t)natm * sizeof(double));
    if (!prop.eps || !prop.irr || !prop.guess || !prop.cond || !prop.eps_b || !prop.irr_b || !prop.guess_b
        || !prop.spin) {
        free(prop.eps), free(prop.irr), free(prop.guess), free(prop.cond);
        free(prop.eps_b), free(prop.irr_b), free(prop.guess_b), free(prop.spin);
        return -1;
    }
    gdft_res res = { 0 };
    res.prop = &prop;
    const int st = gdft_job_run(&dj, GDFT_SP, NULL, &res);
    const int ok = st == 0 && !res.scf_unconv;
    if (ok)
        for (int i = 0; i < _FIELD_FD_NAXIS; i++)
            mu[i] = (double)prop.mom[i];
    free(prop.eps), free(prop.irr), free(prop.guess), free(prop.cond);
    free(prop.eps_b), free(prop.irr_b), free(prop.guess_b), free(prop.spin);
    return ok ? 0 : -1;
}

int gdft_field_fd_run(const gdft_job *job, double field, double *alpha) {
    if (!job || !alpha)
        return -1;
    /* Route directly to analytic CPHF / BCSR D-CPSCF when supported (HF/DFT, no explicit FD step). */
    if (field <= 0.0 && job->post_hf == 0 && job->ci && job->ci->r && job->bl && job->func) {
        gdft_job aj = *job;
        aj.ck = NULL;
        aj.ck_path = NULL;
        aj.on_scf = NULL;
        aj.on_td = NULL;
        gdft_freq freq = { 0 };
        gdft_res res = { 0 };
        res.freq = &freq;
        if (gdft_job_run(&aj, GDFT_POLAR, NULL, &res) == 0 && !res.scf_unconv) {
            for (int i = 0; i < 9; i++)
                alpha[i] = freq.polar[i];
            return 0;
        }
    }
    const double f = field_step(job, field);
    if (f < _FIELD_FD_MIN)
        return -1;
    for (int j = 0; j < _FIELD_FD_NAXIS; j++) {
        double mu_p[3] = { 0.0, 0.0, 0.0 }, mu_m[3] = { 0.0, 0.0, 0.0 }, col[3] = { 0.0, 0.0, 0.0 };
        if (field_dipole(job, j, f, mu_p) || field_dipole(job, j, -f, mu_m))
            return -1;
        gdft_field_fd_diff(mu_p, mu_m, f, col);
        for (int i = 0; i < _FIELD_FD_NAXIS; i++)
            alpha[3 * i + j] = col[i];
    }
    return 0;
}

/* Analytic static polarizability alpha[9] and first hyperpolarizability beta[27] via Wigner's 2n+1 theorem
 * from a single ground-state SCF and 3-RHS electric-field CPHF solve (zero extra SCF runs).
 * Convention: mu_i(E) = mu_i(0) + sum_j alpha_{ij} E_j + (1/2) sum_{jk} beta_{ijk} E_j E_k + ... */
int gdft_polar_hyper_analytic(const gdft_job *job, double *alpha, double *beta) {
    if (!job || (!alpha && !beta) || !job->ci || !job->ci->r || !job->bl || !job->func)
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    gdft_grid grid = { 0 };
    if (job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, nth);

    gdft_job sj = *job;
    sj.ck = NULL;
    sj.ck_path = NULL;
    sj.on_scf = NULL;
    sj.on_td = NULL;
    if (sj.scf_err <= 0.0 || sj.scf_err > 1e-8)
        sj.scf_err = 1e-8;
    gdft_wfn w = { 0 };
    gdft_res res = { 0 };
    double mark = now_sec();
    int status = gdft_scf_run(&w, &sj, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &res, &mark);
    if (status != 0 || res.scf_unconv) {
        gdft_wfn_free(&w, &sj);
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    const gdft_blas *bl = job->bl;
    const int64_t n = w.n, nmo = w.nmo, nn = n * n;
    const int ns = m.nspin;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    const double hyb_x = job->func->hyb_x;
    const double hyb_lr = job->func->hyb_lr;
    int64_t no[2] = { 0, 0 }, nv[2] = { 0, 0 }, off[3] = { 0, 0, 0 };
    for (int s = 0; s < ns; s++) {
        no[s] = m.nel[s];
        nv[s] = nmo - no[s];
        off[s + 1] = off[s] + no[s] * nv[s];
    }
    const int64_t dim = off[ns];

    double *env = malloc((size_t)m.env_len * sizeof(double));
    if (!env)
        status = -1;
    double *dip = NULL;
    if (!status) {
        memcpy(env, m.env, (size_t)m.env_len * sizeof(double));
        env[1] = env[2] = env[3] = 0.0;
        dip = gdft_vec_ints(job->ci->r, &m, env, 3, nth);
        if (!dip)
            status = -1;
    }
    free(env);

    const gdft_mark amark = gdft_arena_mark();
    double *rhs = !status ? gdft_take_zeros((size_t)(3 * dim + 1) * sizeof(double)) : NULL;
    double *sol = !status ? gdft_take_zeros((size_t)(3 * dim + 1) * sizeof(double)) : NULL;
    double *tmp = !status ? gdft_take((size_t)(n * nmo + nn) * sizeof(double)) : NULL;
    if (!status && (!rhs || !sol || !tmp))
        status = -1;

    /* Build dipole MO RHS: rhs[a, off[s] + i*v + c] = (C_o^T r_a C_v)_{ic}. */
    double *occ[2] = { NULL, NULL }, *virt[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = no[s], v = nv[s];
        occ[s] = gdft_take((size_t)(n * o + 1) * sizeof(double));
        virt[s] = gdft_take((size_t)(n * v + 1) * sizeof(double));
        if (!occ[s] || !virt[s]) {
            status = -1;
            break;
        }
        const double *Cs = w.C_f + s * n * nmo;
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < o; i++)
                occ[s][mu * o + i] = Cs[mu * nmo + i];
            for (int64_t c = 0; c < v; c++)
                virt[s][mu * v + c] = Cs[mu * nmo + o + c];
        }
        if (o > 0 && v > 0) {
            for (int a = 0; a < 3; a++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, dip + a * nn, n, virt[s], v, 0.0, tmp, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ[s], o, tmp, v, 0.0,
                    rhs + a * dim + off[s], v);
            }
        }
    }

    /* Solve 3-RHS electric-field CPHF: (A + B) sol = rhs => U^(E_a)_{ci} = -sol[a, i, c]. */
    if (!status && dim > 0)
        status = gdft_cphf_zvec_batch(&w, &sj, &m, job->func->is_dft ? &grid : NULL, 3, rhs, sol);

    /* Static polarizability alpha[3*a + b] = 2 * wgt * sum_{s,i,c} rhs[a, i, c] * sol[b, i, c]. */
    if (!status && alpha) {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double acc = 0.0;
                for (int64_t k = 0; k < dim; k++)
                    acc += rhs[a * dim + k] * sol[b * dim + k];
                alpha[3 * a + b] = 2.0 * wgt * acc;
            }
    }

    /* Static first hyperpolarizability beta[9*a + 3*b + c] via Wigner's 2n+1 theorem. */
    if (!status && beta) {
        memset(beta, 0, 27 * sizeof(double));
        if (dim > 0) {
            double *d_tot = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
            double *coul = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
            double *f_ao = gdft_take((size_t)(ns * 3 * nn) * sizeof(double));
            double *ex_s = gdft_take((size_t)(3 * nn) * sizeof(double));
            double *ex_lr = (hyb_lr != 0.0 && w.df_lr.store) ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
            if (!d_tot || !coul || !f_ao || !ex_s || (hyb_lr != 0.0 && w.df_lr.store && !ex_lr)) {
                status = -1;
            } else {
                /* Form perturbed densities D^(a) = wgt * sum_s (C_o R_s^T + R_s C_o^T) where R_s = C_v U_vo^(a). */
                double *u_vo[2] = { NULL, NULL };
                double *right[2] = { NULL, NULL };
                for (int s = 0; s < ns && !status; s++) {
                    const int64_t o = no[s], v = nv[s];
                    u_vo[s] = gdft_take((size_t)(3 * v * o + 1) * sizeof(double));
                    right[s] = gdft_take((size_t)(3 * n * o + 1) * sizeof(double));
                    if (!u_vo[s] || !right[s]) {
                        status = -1;
                        break;
                    }
                    for (int a = 0; a < 3; a++) {
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t c = 0; c < v; c++)
                                u_vo[s][(a * v + c) * o + i] = -sol[a * dim + off[s] + i * v + c];
                        if (o > 0 && v > 0) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, virt[s], v,
                                u_vo[s] + a * v * o, o, 0.0, right[s] + a * n * o, o);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, right[s] + a * n * o, o, occ[s], o,
                                0.0, tmp, n);
                            double *da = d_tot + a * nn;
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++)
                                    da[mu * n + nu] += wgt * (tmp[mu * n + nu] + tmp[nu * n + mu]);
                        }
                    }
                }
                if (!status && w.dfb)
                    gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, d_tot, 3, NULL, coul, nth);
                if (!status && w.solv)
                    status = gdft_solv_resp(w.solv, &m, 3, d_tot, coul, 0);

                for (int s = 0; s < ns && !status; s++) {
                    const int64_t o = no[s], v = nv[s];
                    for (int a = 0; a < 3; a++) {
                        double *fa = f_ao + (s * 3 + a) * nn;
                        for (int64_t k = 0; k < nn; k++)
                            fa[k] = dip[a * nn + k] + coul[a * nn + k];
                    }
                    if (hyb_x != 0.0 && w.dfb && !w.df.pack && o > 0 && v > 0) {
                        memset(ex_s, 0, (size_t)(3 * nn) * sizeof(double));
                        if (gdft_df_tk(bl, w.dfb, w.df.mf.nfit, n, occ[s], o, right[s], 3, 32, ex_s, nth))
                            status = -1;
                        else {
                            for (int a = 0; a < 3; a++) {
                                double *fa = f_ao + (s * 3 + a) * nn;
                                const double *ea = ex_s + a * nn;
                                for (int64_t mu = 0; mu < n; mu++)
                                    for (int64_t nu = 0; nu < n; nu++)
                                        fa[mu * n + nu] -= hyb_x * (ea[mu * n + nu] + ea[nu * n + mu]);
                            }
                        }
                    }
                    if (!status && ex_lr && o > 0 && v > 0) {
                        memset(ex_lr, 0, (size_t)(3 * nn) * sizeof(double));
                        if (gdft_df_tk(bl, w.df_lr.store, w.df_lr.mf.nfit, n, occ[s], o, right[s], 3, 32, ex_lr, nth))
                            status = -1;
                        else {
                            for (int a = 0; a < 3; a++) {
                                double *fa = f_ao + (s * 3 + a) * nn;
                                const double *ea = ex_lr + a * nn;
                                for (int64_t mu = 0; mu < n; mu++)
                                    for (int64_t nu = 0; nu < n; nu++)
                                        fa[mu * n + nu] -= hyb_lr * (ea[mu * n + nu] + ea[nu * n + mu]);
                            }
                        }
                    }
                }

                /* Transform F^(b)_AO to F_oo^(b) and F_vv^(b) and contract Wigner 2n+1 expression. */
                for (int s = 0; s < ns && !status; s++) {
                    const int64_t o = no[s], v = nv[s];
                    if (o <= 0 || v <= 0)
                        continue;
                    double *f_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
                    double *f_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
                    double *fu = gdft_take((size_t)(v * o) * sizeof(double));
                    if (!f_oo || !f_vv || !fu) {
                        status = -1;
                        break;
                    }
                    for (int b = 0; b < 3; b++) {
                        const double *fb = f_ao + (s * 3 + b) * nn;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, fb, n, occ[s], o, 0.0, tmp, o);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ[s], o, tmp, o, 0.0,
                            f_oo + b * o * o, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, fb, n, virt[s], v, 0.0, tmp, v);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt[s], v, tmp, v, 0.0,
                            f_vv + b * v * v, v);
                    }
                    /* Precompute T[p, q, r] = Tr((U^p)^T F_vv^q U^r) - Tr(U^p F_oo^q (U^r)^T). */
                    double t_val[3][3][3];
                    for (int p = 0; p < 3; p++) {
                        const double *up = u_vo[s] + p * v * o;
                        for (int q = 0; q < 3; q++) {
                            const double *fvv_q = f_vv + q * v * v;
                            const double *foo_q = f_oo + q * o * o;
                            for (int r = 0; r < 3; r++) {
                                const double *ur = u_vo[s] + r * v * o;
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, fvv_q, v, ur, o, 0.0, fu, o);
                                double tvv = 0.0;
                                for (int64_t k = 0; k < v * o; k++)
                                    tvv += up[k] * fu[k];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, 1.0, up, o, foo_q, o, 0.0, fu, o);
                                double too = 0.0;
                                for (int64_t k = 0; k < v * o; k++)
                                    too += fu[k] * ur[k];
                                t_val[p][q][r] = tvv - too;
                            }
                        }
                    }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            for (int c = 0; c < 3; c++) {
                                const double sum6 = t_val[a][b][c] + t_val[a][c][b] + t_val[b][a][c]
                                    + t_val[b][c][a] + t_val[c][a][b] + t_val[c][b][a];
                                beta[9 * a + 3 * b + c] -= wgt * sum6;
                            }
                }
            }
        }
    }

    gdft_arena_free(amark);
    free(dip);
    gdft_wfn_free(&w, &sj);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

/* Analytic static polarizability alpha (3,3), first hyperpolarizability beta (3,3,3), and
 * second hyperpolarizability gamma (3,3,3,3) via 2nd-order CPHF (6 unique field pairs) and
 * Wigner's (2n+1) theorem (Karna & Dupuis 1991 / Sekino & Bartlett 1986). */
int gdft_gamma_analytic(const gdft_job *job, double *alpha, double *beta, double *gamma) {
    if (!job || !job->ci || !job->ci->r)
        return -1;
    if (!gamma)
        return gdft_polar_hyper_analytic(job, alpha, beta);

    gdft_job sj = *job;
    sj.prop_flags = 0;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res sr = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, &sj);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, &sj, 1, sj.nthreads);
    if (!status)
        status = gdft_scf_run(&w, &sj, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &sr, &mark_t);
    if (!status && (sr.scf_unconv || m.nspin != 1))
        status = -1;

    const int64_t n = w.n, nn = n * n, nmo = w.nmo, o = m.nel[0], v = nmo - o, dim = o * v;
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads;
    const double wgt = 2.0;
    const double hyb_x = job->func->hyb_x, hyb_lr = job->func->hyb_lr;

    const gdft_mark amark = gdft_arena_mark();
    double *dip = NULL;
    if (!status) {
        dip = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        if (!dip)
            status = -1;
        else {
            const int64_t shs[2] = { 0, m.nbas };
            const int64_t wr = gdft_query_work(job->ci->r, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            gdft_int_mat(job->ci->r, 0, wr, dip, m.ao_offs, shs, shs, 0, 3, n, n,
                m.atm, m.natm, m.bas, m.nbas, m.env, nth);
        }
    }
    if (!status && o > 0 && v > 0) {
        static const int PA[6] = { 0, 0, 0, 1, 1, 2 };
        static const int PB[6] = { 0, 1, 2, 1, 2, 2 };
        static const int PAIR_IDX[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
        double *occ = gdft_take((size_t)(n * o) * sizeof(double));
        double *virt = gdft_take((size_t)(n * v) * sizeof(double));
        double *tmp = gdft_take((size_t)(nn + n * nmo) * sizeof(double));
        double *rhs1 = gdft_take_zeros((size_t)(3 * dim) * sizeof(double));
        double *sol1 = gdft_take_zeros((size_t)(3 * dim) * sizeof(double));
        double *u1 = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *right1 = gdft_take((size_t)(3 * n * o) * sizeof(double));
        double *d1 = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        double *f1_ao = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        double *f1_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
        double *f1_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
        double *f1_vo = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *d2_inh = gdft_take_zeros((size_t)(6 * nn) * sizeof(double));
        double *g2_inh = gdft_take_zeros((size_t)(6 * nn) * sizeof(double));
        double *rhs2 = gdft_take_zeros((size_t)(6 * dim) * sizeof(double));
        double *sol2 = gdft_take_zeros((size_t)(6 * dim) * sizeof(double));
        double *u2 = gdft_take((size_t)(6 * v * o) * sizeof(double));
        double *d2 = gdft_take_zeros((size_t)(6 * nn) * sizeof(double));
        double *f2_ao = gdft_take_zeros((size_t)(6 * nn) * sizeof(double));
        double *f2_oo = gdft_take((size_t)(6 * o * o) * sizeof(double));
        double *f2_vv = gdft_take((size_t)(6 * v * v) * sizeof(double));
        double *ex_w = gdft_take((size_t)(6 * nn) * sizeof(double));
        if (!occ || !virt || !tmp || !rhs1 || !sol1 || !u1 || !right1 || !d1 || !f1_ao || !f1_oo || !f1_vv || !f1_vo
            || !d2_inh || !g2_inh || !rhs2 || !sol2 || !u2 || !d2 || !f2_ao || !f2_oo || !f2_vv || !ex_w) {
            status = -1;
        } else {
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < o; i++)
                    occ[mu * o + i] = w.C_f[mu * nmo + i];
                for (int64_t a = 0; a < v; a++)
                    virt[mu * v + a] = w.C_f[mu * nmo + o + a];
            }
            for (int a = 0; a < 3; a++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, dip + a * nn, n, virt, v, 0.0, tmp, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, tmp, v, 0.0, rhs1 + a * dim, v);
            }
            /* 1. Solve 1st-order CPHF (3 axes). */
            status = gdft_cphf_zvec_batch(&w, &sj, &m, job->func->is_dft ? &grid : NULL, 3, rhs1, sol1);
            if (!status && alpha) {
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < dim; k++)
                            acc += rhs1[a * dim + k] * sol1[b * dim + k];
                        alpha[3 * a + b] = 2.0 * wgt * acc;
                    }
            }
            /* Build U1_vo, D1, F1_ao = -dip + G[D1], and MO blocks F1_oo, F1_vv, F1_vo. */
            if (!status) {
                for (int a = 0; a < 3; a++) {
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t c = 0; c < v; c++)
                            u1[(a * v + c) * o + i] = -sol1[a * dim + i * v + c];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, virt, v, u1 + a * v * o, o, 0.0, right1 + a * n * o, o);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, right1 + a * n * o, o, occ, o, 0.0, tmp, n);
                    double *da = d1 + a * nn;
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++)
                            da[mu * n + nu] = wgt * (tmp[mu * n + nu] + tmp[nu * n + mu]);
                }
                if (w.dfb)
                    gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, d1, 3, NULL, f1_ao, nth);
                for (int64_t e = 0; e < 3 * nn; e++)
                    f1_ao[e] += dip[e];
                if (w.dfb && hyb_x != 0.0) {
                    memset(ex_w, 0, (size_t)(3 * nn) * sizeof(double));
                    if (gdft_df_tk(bl, w.dfb, w.df.nfit, n, occ, o, right1, 3, 32, ex_w, nth))
                        status = -1;
                    else
                        for (int a = 0; a < 3; a++)
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++)
                                    f1_ao[a * nn + mu * n + nu] -= hyb_x * (ex_w[a * nn + mu * n + nu] + ex_w[a * nn + nu * n + mu]);
                }
                if (!status && w.df_lr.store && hyb_lr != 0.0) {
                    memset(ex_w, 0, (size_t)(3 * nn) * sizeof(double));
                    if (gdft_df_tk(bl, w.df_lr.store, w.df_lr.mf.nfit, n, occ, o, right1, 3, 32, ex_w, nth))
                        status = -1;
                    else
                        for (int a = 0; a < 3; a++)
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++)
                                    f1_ao[a * nn + mu * n + nu] -= hyb_lr * (ex_w[a * nn + mu * n + nu] + ex_w[a * nn + nu * n + mu]);
                }
                for (int a = 0; a < 3 && !status; a++) {
                    const double *fa = f1_ao + a * nn;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, fa, n, occ, o, 0.0, tmp, o);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, f1_oo + a * o * o, o);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, f1_vo + a * v * o, o);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, fa, n, virt, v, 0.0, tmp, v);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, tmp, v, 0.0, f1_vv + a * v * v, v);
                }
                if (!status && beta) {
                    memset(beta, 0, 27 * sizeof(double));
                    double *fu = gdft_take((size_t)(v * o) * sizeof(double));
                    double t_val[3][3][3];
                    for (int p = 0; p < 3; p++)
                        for (int q = 0; q < 3; q++)
                            for (int r = 0; r < 3; r++) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, f1_vv + q * v * v, v, u1 + r * v * o, o, 0.0, fu, o);
                                double tvv = 0.0, too = 0.0;
                                for (int64_t k = 0; k < v * o; k++)
                                    tvv += u1[p * v * o + k] * fu[k];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, 1.0, u1 + p * v * o, o, f1_oo + q * o * o, o, 0.0, fu, o);
                                for (int64_t k = 0; k < v * o; k++)
                                    too += fu[k] * u1[r * v * o + k];
                                t_val[p][q][r] = tvv - too;
                            }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            for (int c = 0; c < 3; c++)
                                beta[9 * a + 3 * b + c] = -wgt * (t_val[a][b][c] + t_val[a][c][b] + t_val[b][a][c]
                                    + t_val[b][c][a] + t_val[c][a][b] + t_val[c][b][a]);
                }
            }
            /* 2. Build 6 unique 2nd-order CPHF RHS and solve via gdft_cphf_zvec_batch. */
            if (!status) {
                double *oo_t = gdft_take((size_t)(o * o) * sizeof(double));
                double *vv_t = gdft_take((size_t)(v * v) * sizeof(double));
                double *vo_t = gdft_take((size_t)(v * o) * sizeof(double));
                if (!oo_t || !vv_t || !vo_t) {
                    status = -1;
                } else {
                    for (int p = 0; p < 6; p++) {
                        const int a = PA[p], b = PB[p];
                        const double *ua = u1 + a * v * o, *ub = u1 + b * v * o;
                        /* D2_inhom = wgt * [ Cv (Ua Ub^T + Ub Ua^T) Cv^T - Co (Ua^T Ub + Ub^T Ua) Co^T ]. */
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, 1.0, ua, o, ub, o, 0.0, vv_t, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, 1.0, ub, o, ua, o, 1.0, vv_t, v);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 1.0, ua, o, ub, o, 0.0, oo_t, o);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 1.0, ub, o, ua, o, 1.0, oo_t, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0, virt, v, vv_t, v, 0.0, tmp, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, wgt, tmp, v, virt, v, 0.0, d2_inh + p * nn, n);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, oo_t, o, 0.0, tmp, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, -wgt, tmp, o, occ, o, 1.0, d2_inh + p * nn, n);
                    }
                    /* G[D2_inhom] = J[D2_inhom] - 0.5*hyb_x*K[D2_inhom]. */
                    if (w.dfb) {
                        gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, d2_inh, 6, NULL, g2_inh, nth);
                        if (hyb_x != 0.0) {
                            double *bp = gdft_take((size_t)nn * sizeof(double));
                            for (int p = 0; p < 6; p++) {
                                double *gp = g2_inh + p * nn;
                                const double *dp = d2_inh + p * nn;
                                for (int64_t P = 0; P < w.df.nfit; P++) {
                                    const double *B = w.dfb + P * nn;
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, B, n, dp, n, 0.0, bp, n);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5 * hyb_x, bp, n, B, n, 1.0, gp, n);
                                }
                            }
                        }
                    }
                    for (int p = 0; p < 6; p++) {
                        const int a = PA[p], b = PB[p];
                        const double *ua = u1 + a * v * o, *ub = u1 + b * v * o;
                        /* RHS2_vo = F1_vv^a U1^b - U1^b F1_oo^a + F1_vv^b U1^a - U1^a F1_oo^b + G2_inh_vo. */
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, f1_vv + a * v * v, v, ub, o, 0.0, vo_t, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, -1.0, ub, o, f1_oo + a * o * o, o, 1.0, vo_t, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, f1_vv + b * v * v, v, ua, o, 1.0, vo_t, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, -1.0, ua, o, f1_oo + b * o * o, o, 1.0, vo_t, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, g2_inh + p * nn, n, occ, o, 0.0, tmp, o);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 1.0, vo_t, o);
                        /* gdft_cphf_zvec_batch solves (A+B) sol2 = rhs2 in (o, v) layout; U2_vo = -sol2^T. */
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t c = 0; c < v; c++)
                                rhs2[p * dim + i * v + c] = vo_t[c * o + i];
                    }
                    status = gdft_cphf_zvec_batch(&w, &sj, &m, job->func->is_dft ? &grid : NULL, 6, rhs2, sol2);
                    if (!status) {
                        /* Assemble total D2 = D2_inhom + wgt*(Cv U2 Co^T + Co U2^T Cv^T) and F2 = G[D2]. */
                        memcpy(d2, d2_inh, (size_t)(6 * nn) * sizeof(double));
                        for (int p = 0; p < 6; p++) {
                            for (int64_t i = 0; i < o; i++)
                                for (int64_t c = 0; c < v; c++)
                                    u2[(p * v + c) * o + i] = -sol2[p * dim + i * v + c];
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, virt, v, u2 + p * v * o, o, 0.0, tmp, o);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp, o, occ, o, 0.0, ex_w, n);
                            double *dp = d2 + p * nn;
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++)
                                    dp[mu * n + nu] += wgt * (ex_w[mu * n + nu] + ex_w[nu * n + mu]);
                        }
                        if (w.dfb) {
                            gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, d2, 6, NULL, f2_ao, nth);
                            if (hyb_x != 0.0) {
                                double *bp = gdft_take((size_t)nn * sizeof(double));
                                for (int p = 0; p < 6; p++) {
                                    double *fp = f2_ao + p * nn;
                                    const double *dp = d2 + p * nn;
                                    for (int64_t P = 0; P < w.df.nfit; P++) {
                                        const double *B = w.dfb + P * nn;
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, B, n, dp, n, 0.0, bp, n);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5 * hyb_x, bp, n, B, n, 1.0, fp, n);
                                    }
                                }
                            }
                        }
                        for (int p = 0; p < 6; p++) {
                            const int a = PA[p], b = PB[p];
                            const double *fp = f2_ao + p * nn;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, fp, n, occ, o, 0.0, tmp, o);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, f2_oo + p * o * o, o);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, fp, n, virt, v, 0.0, tmp, v);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, tmp, v, 0.0, f2_vv + p * v * v, v);
                            /* Add MO-rotation corrections: dF1_vv -= U1^a (F1_vo^b)^T + F1_vo^a (U1^b)^T (sym in a,b),
                             * dF1_oo += (U1^a)^T F1_vo^b + (F1_vo^a)^T U1^b (sym in a,b). */
                            const double *ua = u1 + a * v * o, *ub = u1 + b * v * o;
                            const double *fa_vo = f1_vo + a * v * o, *fb_vo = f1_vo + b * v * o;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, -0.5, ua, o, fb_vo, o, 1.0, f2_vv + p * v * v, v);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, -0.5, fa_vo, o, ub, o, 1.0, f2_vv + p * v * v, v);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, -0.5, ub, o, fa_vo, o, 1.0, f2_vv + p * v * v, v);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o, -0.5, fb_vo, o, ua, o, 1.0, f2_vv + p * v * v, v);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 0.5, ua, o, fb_vo, o, 1.0, f2_oo + p * o * o, o);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 0.5, fa_vo, o, ub, o, 1.0, f2_oo + p * o * o, o);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 0.5, ub, o, fa_vo, o, 1.0, f2_oo + p * o * o, o);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, v, 0.5, fb_vo, o, ua, o, 1.0, f2_oo + p * o * o, o);
                        }
                        /* 3. Assemble all 81 components of gamma_{abcd} via 24-permutation Wigner (2n+1) rule. */
                        double t1[3][3][6], t2[3][6][3];
                        for (int a = 0; a < 3; a++) {
                            const double *ua = u1 + a * v * o;
                            for (int b = 0; b < 3; b++) {
                                for (int p = 0; p < 6; p++) {
                                    const double *up = u2 + p * v * o;
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, f1_vv + b * v * v, v, up, o, 0.0, vo_t, o);
                                    double tvv = 0.0, too = 0.0;
                                    for (int64_t k = 0; k < v * o; k++)
                                        tvv += ua[k] * vo_t[k];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, 1.0, ua, o, f1_oo + b * o * o, o, 0.0, vo_t, o);
                                    for (int64_t k = 0; k < v * o; k++)
                                        too += vo_t[k] * up[k];
                                    t1[a][b][p] = tvv - too;
                                }
                            }
                            for (int p = 0; p < 6; p++) {
                                for (int d = 0; d < 3; d++) {
                                    const double *ud = u1 + d * v * o;
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, v, 1.0, f2_vv + p * v * v, v, ud, o, 0.0, vo_t, o);
                                    double tvv = 0.0, too = 0.0;
                                    for (int64_t k = 0; k < v * o; k++)
                                        tvv += ua[k] * vo_t[k];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, o, o, 1.0, ua, o, f2_oo + p * o * o, o, 0.0, vo_t, o);
                                    for (int64_t k = 0; k < v * o; k++)
                                        too += vo_t[k] * ud[k];
                                    t2[a][p][d] = tvv - too;
                                }
                            }
                        }
                        static const int PERM24[24][4] = {
                            {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
                            {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
                            {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
                            {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
                        };
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++)
                                for (int c = 0; c < 3; c++)
                                    for (int d = 0; d < 3; d++) {
                                        const int idx[4] = { a, b, c, d };
                                        double sum = 0.0;
                                        for (int k = 0; k < 24; k++) {
                                            const int i0 = idx[PERM24[k][0]], i1 = idx[PERM24[k][1]];
                                            const int i2 = idx[PERM24[k][2]], i3 = idx[PERM24[k][3]];
                                            sum += t1[i0][i1][PAIR_IDX[i2][i3]] + 0.5 * t2[i0][PAIR_IDX[i1][i2]][i3];
                                        }
                                        gamma[((a * 3 + b) * 3 + c) * 3 + d] = -0.5 * wgt * sum;
                                    }
                    }
                }
            }
        }
    }

    gdft_arena_free(amark);
    gdft_wfn_free(&w, &sj);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}
