/* Numerical electric-field static polarizabilities by central finite differences of the dipole moment.
 *
 * Gaussian Polar Step=N sets the electric-field step to 0.0001N a.u. for numerical differentiation; the engine's
 * analytic CPHF path never engages such a step, so this driver is its only reader (staged gdft_job.polar_step,
 * 0/unset keeps _FIELD_FD_STEP). Each displaced point reuses the existing static-field application in scf.c
 * (F.r in the core Hamiltonian plus the -Z(F.R) nuclear term, with the field term in the grad.c gradient) and
 * reads the total dipole from gdft_prop.mom, adding no new physics. The analytic default path is untouched:
 * nothing dispatches to this driver yet (route stays loud until the pins pass), and existing tests never call it. */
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
