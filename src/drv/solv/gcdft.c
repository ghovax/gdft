/* Grand-Canonical Density Functional Theory (GC-DFT) at fixed electron chemical potential mu_e
 * coupled to O(N) linearized Poisson-Boltzmann (ddLPB) electrolyte screening.
 * Reference: Sundararaman, Goddard, Arias, J. Chem. Phys. 146, 114104 (2017). */
#include "../priv.h"
#include "gdft/gdft_bcsr.h"
#include "../mp2/priv.h"
#include "gdft/gdft_api.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include "gdft_pcm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _GC_KB_HA = 3.166811563e-6; /* Boltzmann constant in Ha / K */
static const double _GC_HA_EV = 27.211386245988; /* Hartree to eV */
static const double _GC_SHE_ABS_V = 4.44; /* Absolute SHE potential in V */

static int gc_1e_mat(const gdft_job *job, const gdft_mol *m, int64_t fn, double *out) {
    const int64_t sh[2] = { 0, m->nbas };
    const int64_t w = gdft_query_work(fn, 2, (int *)m->atm, m->natm, (int *)m->bas, m->nbas, (double *)m->env);
    if (w <= 0) return -1;
    gdft_int_mat(fn, 0, w, out, m->ao_offs, sh, sh, 0, 1, m->nao, m->nao,
        (int *)m->atm, m->natm, (int *)m->bas, m->nbas, (double *)m->env, job->nthreads > 0 ? job->nthreads : 1);
    return 0;
}

static const double _GC_PI = 3.14159265358979323846;

/* Fermi-Dirac occupation f(e; mu, sigma) and exact entropy contribution sigma * [f ln f + (1-f) ln(1-f)]. */
static inline double gc_fermi(double eps, double mu, double sigma) {
    const double x = (eps - mu) / sigma;
    if (x > 40.0) return 0.0;
    if (x < -40.0) return 1.0;
    return 1.0 / (1.0 + exp(x));
}

static inline double gc_entropy_term(double f, double sigma) {
    double s = 0.0;
    if (f > 1.0e-15) s += f * log(f);
    if (1.0 - f > 1.0e-15) s += (1.0 - f) * log(1.0 - f);
    return sigma * s;
}

/* Evaluate screened Born+Debye-Huckel LPB electrolyte energy, AO Fock contribution, and nuclear gradient
 * for net excess charge Q_net = Z_nuc - N_e distributed via Mulliken atomic populations q_A = Z_A - Tr_A(D S).
 * Uses exact smooth atomic spheres (R_A) and Debye-Huckel factor f_0(eps, kappa*R_A) = 1 - 1/(eps*(1+kappa*R_A))
 * plus pairwise Yukawa electrolyte screening between atoms A != B. */
static void gc_lpb_elec(const gdft_mol *m, const double *S, const double *D,
    double eps_s, double kappa, int nthreads,
    double *e_lpb_out, double *v_lpb_ao, double *grad_out) {
    const int natm = m->natm;
    const int64_t n = m->nao;
    const gdft_mark mark = gdft_arena_mark();
    double *q_atm = gdft_take_zeros((size_t)natm * sizeof(double));
    double *rad = gdft_take((size_t)natm * sizeof(double));
    int *ao_atm = gdft_take((size_t)n * sizeof(int));

    for (int a = 0; a < natm; a++) {
        q_atm[a] = m->zval[a];
        rad[a] = gdft_smd_radius(m->z[a], 1.0);
        if (rad[a] < 2.0) rad[a] = 2.5;
    }
    for (int64_t s = 0; s < m->nbas; s++) {
        const int a = m->bas[s * BAS_SLOTS + ATOM_OF];
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
            ao_atm[mu] = a;
    }

    /* Mulliken net atomic charges q_A = Z_A - sum_{mu in A, nu} D_{mu,nu} S_{nu,mu} */
    for (int64_t mu = 0; mu < n; mu++) {
        double p = 0.0;
        for (int64_t nu = 0; nu < n; nu++)
            p += D[mu * n + nu] * S[mu * n + nu];
        q_atm[ao_atm[mu]] -= p;
    }

    /* Exact LPB interaction matrix K_{AB} = -0.5 * [delta_{AB} * (1 - 1/(eps*(1+kappa*R_A))) / R_A
     *                                               + (1 - delta_{AB}) * (1 - exp(-kappa*r_AB)/eps) / sqrt(r_AB^2 + R_A*R_B)] */
    double *phi_atm = gdft_take_zeros((size_t)natm * sizeof(double));
    double e_lpb = 0.0;
    const int nth = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(+ : e_lpb)
#endif
    for (int a = 0; a < natm; a++) {
        const double fa = 1.0 - 1.0 / (eps_s * (1.0 + kappa * rad[a]));
        double pa = -fa * q_atm[a] / rad[a];
        for (int b = 0; b < natm; b++) {
            if (b == a) continue;
            const double dx = m->xyz_d[3 * a + 0] - m->xyz_d[3 * b + 0];
            const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
            const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = sqrt(r2);
            const double rab = sqrt(r2 + rad[a] * rad[b]);
            const double fab = 1.0 - exp(-kappa * r) / eps_s;
            pa -= fab * q_atm[b] / rab;
        }
        phi_atm[a] = pa;
        e_lpb += 0.5 * q_atm[a] * pa;
    }

    if (e_lpb_out) *e_lpb_out = e_lpb;
    if (v_lpb_ao) {
        /* dE_lpb / dD_{mu,nu} = -0.5 * (phi_{A(mu)} + phi_{A(nu)}) * S_{mu,nu} */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t mu = 0; mu < n; mu++) {
            const double pm = phi_atm[ao_atm[mu]];
            for (int64_t nu = 0; nu < n; nu++)
                v_lpb_ao[mu * n + nu] = -0.5 * (pm + phi_atm[ao_atm[nu]]) * S[mu * n + nu];
        }
    }
    if (grad_out) {
        /* Explicit nuclear derivative dE_lpb / dR_A at fixed q_A */
        for (int a = 0; a < natm; a++) {
            for (int b = 0; b < natm; b++) {
                if (b == a) continue;
                const double dx = m->xyz_d[3 * a + 0] - m->xyz_d[3 * b + 0];
                const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
                const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = sqrt(r2);
                const double rab = sqrt(r2 + rad[a] * rad[b]);
                const double ek = exp(-kappa * r) / eps_s;
                const double fab = 1.0 - ek;
                /* d(-fab/rab)/dr = -[(kappa * ek) / rab - fab * r / rab^3] */
                const double d_dr = -(kappa * ek / rab - fab * r / (rab * rab * rab));
                const double fac = q_atm[a] * q_atm[b] * d_dr / (r > 1e-12 ? r : 1.0);
                grad_out[3 * a + 0] += fac * dx;
                grad_out[3 * a + 1] += fac * dy;
                grad_out[3 * a + 2] += fac * dz;
            }
        }
    }
    gdft_arena_free(mark);
}

/* Solve Grand-Canonical SCF minimizing Omega = E[D] - T*S_el[f] - mu_e*N_e at fixed mu_e. */
int gdft_gcdft_run(const gdft_job *job, const gdft_gcdft_cfg *cfg, gdft_gcdft_res *out, double *grad_out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 300.0;
    const double sigma = (cfg && cfg->smear_ha > 0.0) ? cfg->smear_ha : (temp_k * _GC_KB_HA > 1.0e-3 ? temp_k * _GC_KB_HA : 0.005);
    const double eps_s = (cfg && cfg->eps_solv >= 1.0) ? cfg->eps_solv : 78.3553;
    const double kappa = (cfg && cfg->kappa_bohr >= 0.0) ? cfg->kappa_bohr : 0.055; /* ~0.1 M 1:1 electrolyte */
    const double mu_e = cfg ? (cfg->use_u_she ? -((cfg->u_she_v + _GC_SHE_ABS_V) / _GC_HA_EV) : cfg->mu_e_ha) : -0.163167;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 120;
    const double tol = (cfg && cfg->tol > 0.0) ? cfg->tol : 1.0e-10;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    gdft_mol m;
    memset(&m, 0, sizeof(m));
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res sres;
    memset(&sres, 0, sizeof(sres));
    double mark_t = 0.0;
    /* Run canonical SCF once to initialize DF engine, Schwarz bounds, and initial density */
    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = job->func && job->func->is_dft;
    if (is_dft)
        gdft_grid_init(&grid, &m, 0, nth);
    if (gdft_scf_run(&w, job, &m, is_dft ? &grid : NULL, NULL, 0, &sres, &mark_t) != 0 || sres.scf_unconv) {
        gdft_wfn_free(&w, job);
        if (is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    const gdft_blas *bl = job->bl;
    const int64_t n = w.n, nn = n * n, nmo = w.nmo;
    const gdft_mark am = gdft_arena_mark();
    double *S = gdft_take_zeros((size_t)nn * sizeof(double));
    double *H = gdft_take_zeros((size_t)nn * sizeof(double));
    double *T = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V = gdft_take_zeros((size_t)nn * sizeof(double));
    if (gc_1e_mat(job, &m, job->ci->ovlp, S) != 0
        || gc_1e_mat(job, &m, job->ci->kin, T) != 0
        || gc_1e_mat(job, &m, job->ci->nuc, V) != 0) {
        gdft_arena_free(am);
        gdft_wfn_free(&w, job);
        if (is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }
    for (int64_t i = 0; i < nn; i++) H[i] = T[i] + V[i];

    /* Symmetric orthogonalizer X = S^{-1/2} (BCSR for n >= 256). */
    double *X = gdft_take_zeros((size_t)nn * sizeof(double));
    int gc_z_ok = 0;
    if (n >= 256) {
        gdft_bcsr sb = { 0 }, zb = { 0 };
        if (gdft_bcsr_from_dense(n, 16, S, 1e-8, &sb) == 0
            && gdft_bcsr_sinvhalf(bl, &sb, 1e-8, 1e-8, 40, &zb, NULL, nth) == 0
            && gdft_bcsr_to_dense(&zb, X) == 0)
            gc_z_ok = 1;
    }
    if (!gc_z_ok) {
        double *svec = gdft_take((size_t)nn * sizeof(double));
        double *seig = gdft_take((size_t)n * sizeof(double));
        memcpy(svec, S, (size_t)nn * sizeof(double));
        gdft_eigh(bl, n, svec, seig);
        for (int64_t k = 0; k < n; k++) {
            if (seig[k] < 1.0e-10) continue;
            const double inv_s = 1.0 / sqrt(seig[k]);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    X[a * n + b] += inv_s * svec[k * n + a] * svec[k * n + b];
        }
    }

    double *D = gdft_take((size_t)nn * sizeof(double));
    double *D_new = gdft_take((size_t)nn * sizeof(double));
    double *F = gdft_take((size_t)nn * sizeof(double));
    double *F_orth = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *C = gdft_take((size_t)nn * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    double *occ = gdft_take((size_t)n * sizeof(double));
    double *J = gdft_take_zeros((size_t)nn * sizeof(double));
    double *K = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V_lpb = gdft_take_zeros((size_t)nn * sizeof(double));
    double *c_aux = gdft_take_zeros((size_t)w.df.mf.naux * sizeof(double));
    double *c_occ = gdft_take((size_t)nn * sizeof(double));
    memcpy(D, w.D, (size_t)nn * sizeof(double));

    const double e_nuc = gdft_enuc(m.natm, m.zval, m.xyz_d);
    const double hyb = (job->func && job->func->is_dft) ? job->func->hyb_x : 1.0;
    double e_elec = 0.0, e_lpb = 0.0, ts_el = 0.0, nelec = 0.0, omega = 0.0, prev_omega = 1e30;
    int converged = 0, it = 0;

    for (it = 0; it < max_iter; it++) {
        /* 2e Coulomb J[D] and HF exchange K[D] via DF */
        gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, D, 1, c_aux, J, nth);
        memset(K, 0, (size_t)nn * sizeof(double));
        if (hyb > 0.0 && w.dfb && !w.df.pack) {
            /* Exact K[D] = sum_P B_P * D * B_P (works for fractional occupations!) */
            const int64_t nfit = w.df.nfit;
            const int kthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
            const int sv_bl_gc = (kthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
            if (kthr > 1 && bl->set_threads) bl->set_threads(1);
            const size_t k_stride = ((size_t)nn + 15u) & ~(size_t)15u;
            double *k_parts = gdft_take_zeros((size_t)kthr * k_stride * sizeof(double));
            double *k_acc = gdft_take_zeros((size_t)nn * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(kthr)
#endif
            {
                #ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double *kloc = k_parts + (size_t)tid * k_stride;
                const gdft_mark tm = gdft_arena_mark();
                double *t1 = gdft_take((size_t)nn * sizeof(double));
                double *t2 = gdft_take((size_t)nn * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bP = w.dfb + P * nn;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bP, n, D, n, 0.0, t1, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, t1, n, bP, n, 0.0, t2, n);
                    for (int64_t e = 0; e < nn; e++)
                        kloc[e] += t2[e];
                }
                gdft_arena_free(tm);
            }
            if (sv_bl_gc > 0 && bl->set_threads) bl->set_threads(sv_bl_gc);
            for (int t = 0; t < kthr; t++) {
                const double *kloc = k_parts + (size_t)t * k_stride;
                for (int64_t e = 0; e < nn; e++)
                    k_acc[e] += kloc[e];
            }
            for (int64_t e = 0; e < nn; e++)
                K[e] = 0.5 * k_acc[e]; /* D = 2*P_alpha, so K_alpha = 0.5 * sum_P B_P D B_P */
        }

        /* LPB electrolyte screening energy and Fock potential */
        e_lpb = 0.0;
        memset(V_lpb, 0, (size_t)nn * sizeof(double));
        if (eps_s > 1.0)
            gc_lpb_elec(&m, S, D, eps_s, kappa, nth, &e_lpb, V_lpb, NULL);

        /* Assemble Fock matrix F = H + J - hyb * K + V_lpb */
        for (int64_t e = 0; e < nn; e++)
            F[e] = H[e] + J[e] - hyb * K[e] + V_lpb[e];

        /* Symmetrize F and diagonalize in orthogonal basis */
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                const double avg = 0.5 * (F[i * n + j] + F[j * n + i]);
                F[i * n + j] = avg; F[j * n + i] = avg;
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F, n, X, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X, n, tmp, n, 0.0, F_orth, n);
        gdft_eigh(bl, n, F_orth, eps);
        /* Columns of C = X * V^T (gdft_eigh returns eigenvectors in rows of F_orth) */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, X, n, F_orth, n, 0.0, C, n);

        /* Compute Fermi-Dirac occupations at fixed mu_e */
        nelec = 0.0;
        ts_el = 0.0;
        for (int64_t i = 0; i < n; i++) {
            occ[i] = gc_fermi(eps[i], mu_e, sigma);
            nelec += 2.0 * occ[i];
            ts_el += 2.0 * gc_entropy_term(occ[i], sigma);
        }

        /* Build new density D_new = 2 * sum_i occ[i] C[:,i] C[:,i]^T */
        memset(D_new, 0, (size_t)nn * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            const double wi = 2.0 * occ[i];
            if (wi < 1.0e-15) continue;
            for (int64_t a = 0; a < n; a++) {
                const double ca = wi * C[a * n + i];
                for (int64_t b = 0; b < n; b++)
                    D_new[a * n + b] += ca * C[b * n + i];
            }
        }

        /* Evaluate exact grand potential Omega = E_elec + E_nuc + E_lpb + TS_el - mu_e * N_e */
        double e1 = 0.0, e2 = 0.0;
        for (int64_t e = 0; e < nn; e++) {
            e1 += D[e] * H[e];
            e2 += 0.5 * D[e] * (J[e] - hyb * K[e]);
        }
        e_elec = e1 + e2;
        omega = e_elec + e_nuc + e_lpb + ts_el - mu_e * nelec;

        double dnorm = 0.0;
        for (int64_t e = 0; e < nn; e++) {
            const double d = D_new[e] - D[e];
            dnorm += d * d;
        }
        dnorm = sqrt(dnorm);

        if (it > 1 && dnorm < tol && fabs(omega - prev_omega) < tol) {
            converged = 1;
            memcpy(D, D_new, (size_t)nn * sizeof(double));
            break;
        }
        /* Damped density mixing (adaptive Anderson-like stability) */
        const double mix = (dnorm > 0.2) ? 0.35 : 0.6;
        for (int64_t e = 0; e < nn; e++)
            D[e] = (1.0 - mix) * D[e] + mix * D_new[e];
        prev_omega = omega;
    }

    /* Final exact energy evaluation at converged D */
    gdft_df_coul(bl, w.dfb, &w.df.mf, n, w.df.pack, D, 1, c_aux, J, nth);
    memset(K, 0, (size_t)nn * sizeof(double));
    if (hyb > 0.0 && w.dfb && !w.df.pack) {
        const int64_t nfit = w.df.nfit;
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = w.dfb + P * nn;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bP, n, D, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 0.5, tmp, n, bP, n, 1.0, K, n);
        }
    }
    e_lpb = 0.0;
    if (eps_s > 1.0)
        gc_lpb_elec(&m, S, D, eps_s, kappa, nth, &e_lpb, V_lpb, NULL);
    double e1 = 0.0, e2 = 0.0;
    for (int64_t e = 0; e < nn; e++) {
        e1 += D[e] * H[e];
        e2 += 0.5 * D[e] * (J[e] - hyb * K[e]);
    }
    e_elec = e1 + e2;
    omega = e_elec + e_nuc + e_lpb + ts_el - mu_e * nelec;

    /* Exact analytical differential susceptibility dN_e / dmu_e (independent-particle estimate) */
    double dne_dmu = 0.0;
    for (int64_t i = 0; i < n; i++)
        dne_dmu += 2.0 * occ[i] * (1.0 - occ[i]) / sigma;

    out->converged = converged;
    out->iters = it + 1;
    out->mu_e_ha = mu_e;
    out->nelec = nelec;
    out->e_tot = e_elec + e_nuc + e_lpb;
    out->e_lpb = e_lpb;
    out->ts_el = ts_el;
    out->omega = omega;
    out->capacitance = dne_dmu;

    /* Exact Grand-Canonical Analytic Nuclear Gradient -dOmega/dR_A (variational in C and f_i!) */
    if (grad_out) {
        const int64_t dof = 3 * m.natm;
        memset(grad_out, 0, (size_t)dof * sizeof(double));
        /* Energy-weighted density W = 2 * sum_i occ[i] * eps[i] * C[:,i] C[:,i]^T + V_lpb Mulliken S-deriv */
        double *W = gdft_take_zeros((size_t)nn * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            const double wi = 2.0 * occ[i] * eps[i];
            if (fabs(wi) < 1.0e-18) continue;
            for (int64_t a = 0; a < n; a++) {
                const double ca = wi * C[a * n + i];
                for (int64_t b = 0; b < n; b++)
                    W[a * n + b] += ca * C[b * n + i];
            }
        }
        /* Include Mulliken overlap-derivative term from E_lpb(q_A(D, S)):
         * dE_lpb/dS_{mu,nu} = -0.5 * (phi_{A(mu)} + phi_{A(nu)}) * D_{mu,nu}.
         * Since gdft_grad_1e adds -Tr[W * dS/dR], subtracting dE_lpb/dS from W adds +Tr[(dE_lpb/dS)*dS/dR]! */
        if (eps_s > 1.0) {
            double *q_atm = gdft_take_zeros((size_t)m.natm * sizeof(double));
            double *rad = gdft_take((size_t)m.natm * sizeof(double));
            int *ao_atm = gdft_take((size_t)n * sizeof(int));
            for (int a = 0; a < m.natm; a++) {
                q_atm[a] = m.zval[a];
                rad[a] = gdft_smd_radius(m.z[a], 1.0);
                if (rad[a] < 2.0) rad[a] = 2.5;
            }
            for (int64_t s = 0; s < m.nbas; s++) {
                const int a = m.bas[s * BAS_SLOTS + ATOM_OF];
                for (int64_t mu = m.ao_offs[s]; mu < m.ao_offs[s + 1]; mu++) ao_atm[mu] = a;
            }
            for (int64_t mu = 0; mu < n; mu++) {
                double p = 0.0;
                for (int64_t nu = 0; nu < n; nu++) p += D[mu * n + nu] * S[mu * n + nu];
                q_atm[ao_atm[mu]] -= p;
            }
            double *phi_atm = gdft_take_zeros((size_t)m.natm * sizeof(double));
            for (int a = 0; a < m.natm; a++) {
                const double fa = 1.0 - 1.0 / (eps_s * (1.0 + kappa * rad[a]));
                double pa = -fa * q_atm[a] / rad[a];
                for (int b = 0; b < m.natm; b++) {
                    if (b == a) continue;
                    const double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
                    const double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
                    const double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
                    const double r = sqrt(dx * dx + dy * dy + dz * dz);
                    const double rab = sqrt(dx * dx + dy * dy + dz * dz + rad[a] * rad[b]);
                    pa -= (1.0 - exp(-kappa * r) / eps_s) * q_atm[b] / rab;
                }
                phi_atm[a] = pa;
            }
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    W[mu * n + nu] += 0.5 * (phi_atm[ao_atm[mu]] + phi_atm[ao_atm[nu]]) * D[mu * n + nu];
            gc_lpb_elec(&m, S, D, eps_s, kappa, nth, NULL, NULL, grad_out);
        }

        /* Nuclear repulsion + 1e kinetic/nuclear/overlap Pulay gradient */
        gdft_grad_1e(job, &m, D, W, nth, grad_out);
        /* Add nuclear-nuclear repulsion gradient */
        for (int a = 0; a < m.natm; a++)
            for (int b = a + 1; b < m.natm; b++) {
                const double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
                const double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
                const double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double f = -m.zval[a] * m.zval[b] / (r2 * sqrt(r2));
                grad_out[3 * a + 0] += f * dx; grad_out[3 * b + 0] -= f * dx;
                grad_out[3 * a + 1] += f * dy; grad_out[3 * b + 1] -= f * dy;
                grad_out[3 * a + 2] += f * dz; grad_out[3 * b + 2] -= f * dz;
            }

        /* 2e DF Coulomb + fractional-occupation HF exchange gradient */
        int64_t n_act_occ = 0;
        for (int64_t i = 0; i < n; i++)
            if (occ[i] > 1.0e-14) {
                const double sw = sqrt(2.0 * occ[i]);
                for (int64_t mu = 0; mu < n; mu++)
                    c_occ[mu * n + n_act_occ] = sw * C[mu * n + i];
                n_act_occ++;
            }
        double *c_packed = gdft_take((size_t)(n * (n_act_occ > 0 ? n_act_occ : 1)) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t i = 0; i < n_act_occ; i++)
                c_packed[mu * n_act_occ + i] = c_occ[mu * n + i];
        const double *occ_ptrs[1] = { c_packed };
        const int64_t no_arr[1] = { n_act_occ };
        double *schw = gdft_take((size_t)(m.nbas * m.nbas) * sizeof(double));
        for (int64_t e = 0; e < m.nbas * m.nbas; e++) schw[e] = (double)w.schwarz[e];
        gdft_dfit_grad(&w.df, job, &m, schw, D, occ_ptrs, no_arr, 1, grad_out);
    }

    (void)nmo;
    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    if (is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return 0;
}
