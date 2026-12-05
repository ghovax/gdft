#include "../../../include/gdft/gdft_api.h"
/* Born-Oppenheimer MD (BOMD) and Atom-Centered Density Matrix Propagation (ADMP).
 * ADMP fictitious electron mass (job->admp_mass in amu, the ElectronMass leg; non-positive keeps _ADMP_MU_E,
 * atomic units of electron mass, about 0.1 amu).
 * A larger mass slows the fictitious density dynamics toward the Born-Oppenheimer surface at the cost of a smaller
 * stable nuclear step; the fictitious kinetic energy it weights is reported as e_fict. DKE/NKE have no engine
 * state (the fictitious velocities start at zero and no kinetic-energy input is consumed), and the BOMD
 * NSample/NTraj/Sample/Update/RTemp legs have no engine (one trajectory; NVT only rescales to the target
 * temperature): those legs stay rejected upstream. */
static const double _ADMP_MU_E = 180.0;
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"

static const double AMU_ME = 1822.888486209;
static const double FS_AU = 41.341373335;
static const double KB_HA = 3.166811563e-6;

static double lcg_norm(uint64_t *rng) {
    /* Deterministic Box-Muller via 64-bit LCG */
    double u[2];
    for (int i = 0; i < 2; i++) {
        *rng = (*rng * 6364136223846793005ULL + 1442695040888963407ULL);
        u[i] = ((double)(*rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    return sqrt(-2.0 * log(u[0])) * cos(2.0 * M_PI * u[1]);
}

/* DKE overrides only the kinetic-energy scale, never the directions: explicit vel_in keeps its directions
 * (rescaled to DKE when staged, verbatim otherwise); without vel_in the Maxwell-Boltzmann draw keeps its shape
 * (T-independent up to scale) and is rescaled to DKE instead of the thermal target. dke <= 0 keeps legacy
 * behavior bit-identically (verbatim vel_in, zero start on temp_k <= 0, else MB draw rescaled to temperature). */
/* rng_seed selects the Maxwell-Boltzmann stream: 0 keeps the legacy fixed LCG seed (bit-identical
 * draws), nonzero selects an independent stream for sampling trajectories. */
static void init_vel(int natm, const double *mass, double temp_k, double dke, const double *vel_in, double *v,
    uint64_t rng_seed) {
    const int dof = 3 * natm;
    if (vel_in) {
        memcpy(v, vel_in, (size_t)dof * sizeof(double));
        if (dke <= 0.0)
            return;
    } else if (temp_k <= 0.0 && dke <= 0.0) {
        memset(v, 0, (size_t)dof * sizeof(double));
        return;
    } else {
        const double t_draw = temp_k > 0.0 ? temp_k : 300.0;
        uint64_t rng = rng_seed ? rng_seed : 0x9e3779b97f4a7c15ULL;
        double p_cm[3] = { 0 }, m_tot = 0.0;
        for (int a = 0; a < natm; a++) {
            const double sig = sqrt(KB_HA * t_draw / mass[a]);
            m_tot += mass[a];
            for (int c = 0; c < 3; c++) {
                v[3 * a + c] = sig * lcg_norm(&rng);
                p_cm[c] += mass[a] * v[3 * a + c];
            }
        }
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++)
                v[3 * a + c] -= p_cm[c] / m_tot;
    }
    double ek = 0.0;
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            ek += 0.5 * mass[a] * v[3 * a + c] * v[3 * a + c];
    const double target = dke > 0.0 ? dke : 0.5 * (double)dof * KB_HA * temp_k;
    /* a zero-velocity input stays zero even under DKE: there is no direction to scale, and inventing one
     * would silently discard the caller's explicit input */
    if (ek > 1e-16 && target > 0.0) {
        const double sc = sqrt(target / ek);
        for (int i = 0; i < dof; i++)
            v[i] *= sc;
    }
}

static double kinetic_energy(int natm, const double *mass, const double *v) {
    double ek = 0.0;
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            ek += 0.5 * mass[a] * v[3 * a + c] * v[3 * a + c];
    return ek;
}

/* McWeeny purification P <- 3 P^2 - 2 P^3 in float32 using gdft_arena */
static void mcweeny_purify(const gdft_blas *bl, int64_t n, double *p) {
    const gdft_mark amark = gdft_arena_mark();
    const int64_t nn = n * n;
    double *p2 = gdft_take((size_t)nn * sizeof(double));
    double *p3 = gdft_take((size_t)nn * sizeof(double));
    for (int it = 0; it < 3; it++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p, n, p, n, 0.0, p2, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p2, n, p, n, 0.0, p3, n);
        for (int64_t i = 0; i < nn; i++)
            p[i] = 3.0 * p2[i] - 2.0 * p3[i];
    }
    gdft_arena_free(amark);
}

int gdft_md_run(const gdft_job *job, int admp, int nvt, int maxpoints, double stepsize_fs, double temp_k,
    const double *vel_in, gdft_md_trace trace, void *ctx, double *xyz_out, gdft_res *res) {
    if (!job || job->natm <= 0)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int nsteps = maxpoints > 0 ? maxpoints : 10;
    const double dt_fs = stepsize_fs > 0.0 ? stepsize_fs : (admp ? 0.2 : 0.5);
    const double dt = dt_fs * FS_AU;
    const double t_tgt = temp_k > 0.0 ? temp_k : 300.0;

    double *x = malloc((size_t)dof * sizeof(double));
    double *v = malloc((size_t)dof * sizeof(double));
    double *g = malloc((size_t)dof * sizeof(double));
    double *mass = malloc((size_t)natm * sizeof(double));
    if (!x || !v || !g || !mass) {
        free(x), free(v), free(g), free(mass);
        return -1;
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * AMU_ME;
    }
    init_vel(natm, mass, temp_k > 0.0 ? temp_k : 300.0, job->md_dke, vel_in, v, 0);

    gdft_warm warm = { NULL, 0 };
    int status = 0, iters = 0;
    gdft_job pt = *job;
    pt.xyz = x;
    pt.ck = NULL, pt.ck_path = NULL, pt.on_scf = NULL, pt.on_td = NULL;
    gdft_res one = { .grad = g, .states = res->states, .state_cap = res->state_cap, .prop = res->prop };
    if (gdft_job_run(&pt, GDFT_FORCE, &warm, &one) != 0 || one.scf_unconv)
        status = -1;
    iters += one.iters;

    /* Niklasson XL-BOMD (PRL 100, 123004, 2008; JCP 147, 054103, 2017) dissipative
     * time-reversible Verlet auxiliary density matrix propagation (K = 5). */
    enum { XL_K = 6 };
    static const double xl_kappa = 1.82;
    static const double xl_alpha = 0.018;
    static const double xl_c[XL_K] = { -6.0, 14.0, -8.0, -3.0, 4.0, -1.0 };
    double *xl_p[XL_K] = { 0 };
    double *xl_next = NULL;
    int64_t xl_len = 0;
    if (!status && warm.dens && warm.size > 0) {
        xl_len = warm.size;
        int ok = 1;
        for (int k = 0; k < XL_K; k++) {
            xl_p[k] = malloc((size_t)xl_len * sizeof(double));
            if (!xl_p[k])
                ok = 0;
        }
        xl_next = malloc((size_t)xl_len * sizeof(double));
        if (ok && xl_next) {
            for (int k = 0; k < XL_K; k++)
                memcpy(xl_p[k], warm.dens, (size_t)xl_len * sizeof(double));
        } else {
            for (int k = 0; k < XL_K; k++) {
                free(xl_p[k]);
                xl_p[k] = NULL;
            }
            free(xl_next);
            xl_next = NULL;
            xl_len = 0;
        }
    }

    /* ADMP fictitious density matrix state (in orthonormal basis, dimension n_ao) */
    int64_t n_ao = 0;
    double *p_mat = NULL, *vp_mat = NULL, *p_old = NULL;
    if (!status && admp && res->prop && res->prop->nmo > 0) {
        n_ao = res->prop->nmo;
        const int64_t nn = n_ao * n_ao;
        p_mat = calloc((size_t)nn, sizeof(double));
        vp_mat = calloc((size_t)nn, sizeof(double));
        p_old = calloc((size_t)nn, sizeof(double));
        if (p_mat && vp_mat && p_old) {
            for (int64_t i = 0; i < res->prop->nocc && i < n_ao; i++)
                p_mat[i * n_ao + i] = 1.0;
        } else {
            free(p_mat), free(vp_mat), free(p_old);
            p_mat = vp_mat = p_old = NULL;
        }
    }

    /* the ElectronMass override converts amu to atomic units; non-positive keeps the 0.1 amu default */
    const double mu_e = job->admp_mass > 0.0 ? job->admp_mass * AMU_ME : _ADMP_MU_E;
    double ek = kinetic_energy(natm, mass, v);
    double ep = one.energy, efict = 0.0;
    if (!status && trace) {
        const gdft_md_pt mp = { .step = 0, .time_fs = 0.0, .e_pot = ep, .e_kin = ek, .e_tot = ep + ek, .temp_k = 2.0 * ek / ((double)dof * KB_HA), .e_fict = efict };
        trace(ctx, &mp);
    }

    for (int step = 1; !status && step <= nsteps; step++) {
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++) {
                v[3 * a + c] -= 0.5 * (g[3 * a + c] / mass[a]) * dt;
                x[3 * a + c] += v[3 * a + c] * dt;
            }
        if (p_mat) {
            const int64_t nn = n_ao * n_ao;
            memcpy(p_old, p_mat, (size_t)nn * sizeof(double));
            /* Propagate density projector with fictitious mass mu_e and McWeeny purification */
            for (int64_t i = 0; i < nn; i++)
                p_mat[i] += (double)dt * vp_mat[i];
            mcweeny_purify(job->bl, n_ao, p_mat);
            double vp2 = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                vp_mat[i] = (p_mat[i] - p_old[i]) / (double)dt;
                vp2 += (double)vp_mat[i] * (double)vp_mat[i];
            }
            efict = 0.5 * mu_e * vp2;
        }

        if (gdft_job_run(&pt, GDFT_FORCE, &warm, &one) != 0 || one.scf_unconv) {
            status = -1;
            break;
        }
        iters += one.iters;
        /* Propagate XL-BOMD auxiliary density P_{n+1} from converged ground-state density D_n */
        if (xl_len > 0 && warm.dens && warm.size == xl_len) {
            const double *dn = warm.dens;
            const double *p0 = xl_p[0], *p1 = xl_p[1];
#pragma omp simd
            for (int64_t i = 0; i < xl_len; i++) {
                const double diss = xl_c[0] * xl_p[0][i] + xl_c[1] * xl_p[1][i] + xl_c[2] * xl_p[2][i]
                    + xl_c[3] * xl_p[3][i] + xl_c[4] * xl_p[4][i] + xl_c[5] * xl_p[5][i];
                xl_next[i] = 2.0 * p0[i] - p1[i] + xl_kappa * (dn[i] - p0[i]) + xl_alpha * diss;
            }
            double *oldest = xl_p[XL_K - 1];
            for (int k = XL_K - 1; k > 0; k--)
                xl_p[k] = xl_p[k - 1];
            xl_p[0] = oldest;
            memcpy(xl_p[0], xl_next, (size_t)xl_len * sizeof(double));
            memcpy(warm.dens, xl_next, (size_t)xl_len * sizeof(double));
        }
        ep = one.energy;
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++)
                v[3 * a + c] -= 0.5 * (g[3 * a + c] / mass[a]) * dt;

        ek = kinetic_energy(natm, mass, v);
        double tk = 2.0 * ek / ((double)dof * KB_HA);
        if (nvt && tk > 1e-6) {
            /* Berendsen thermostat (tau = 10 * dt) */
            const double lam = sqrt(1.0 + 0.1 * (t_tgt / tk - 1.0));
            for (int i = 0; i < dof; i++)
                v[i] *= lam;
            ek = kinetic_energy(natm, mass, v);
            tk = 2.0 * ek / ((double)dof * KB_HA);
        }
        if (trace) {
            const gdft_md_pt mp = { .step = step, .time_fs = (double)step * dt_fs, .e_pot = ep, .e_kin = ek, .e_tot = ep + ek + efict, .temp_k = tk, .e_fict = efict };
            trace(ctx, &mp);
        }
    }

    if (xyz_out)
        memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    if (res->grad)
        memcpy(res->grad, g, (size_t)dof * sizeof(double));
    res->energy = ep;
    res->iters = iters;
    res->steps = nsteps;
    res->converged = (status == 0);
    free(p_mat), free(vp_mat), free(p_old);
    for (int k = 0; k < XL_K; k++)
        free(xl_p[k]);
    free(xl_next);
        free(x), free(v), free(g), free(mass), free(warm.dens);
    return status;
}

/* Multi-trajectory BOMD/ADMP sampling: NTraj independent gdft_md_run trajectories. Each trajectory draws its
 * own initial velocities (Maxwell-Boltzmann shape rescaled to md_dke when staged, else the thermal target)
 * from an independent LCG stream seeded by md_seed + traj (md_seed 0 keeps the legacy fixed stream, so
 * trajectory 0 reproduces the single-trajectory draw). Explicit caller vel_in is single-trajectory only and
 * rejected here; md_rtemp overrides the NVT reservoir target when set. Trajectory points stream through trace
 * in order, delimited by step-0 points (gdft_md_pt itself is unchanged); xyz_out, when given, holds (ntraj,
 * dof) rows; res carries the final trajectory with iters accumulated over the ensemble. A single trajectory
 * (ntraj <= 1, seed 0) delegates directly to gdft_md_run, bit-identical to calling it directly. */
int gdft_md_sample(const gdft_job *job, int admp, int nvt, int maxpoints, double stepsize_fs, double temp_k,
    const double *vel_in, gdft_md_trace trace, void *ctx, double *xyz_out, gdft_res *res) {
    if (!job || job->natm <= 0 || !res)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int ntraj = job->md_ntraj > 1 ? job->md_ntraj : 1;
    const uint64_t seed = job->md_seed;
    if (ntraj <= 1 && seed == 0) {
        const double tk = (nvt && job->md_rtemp > 0.0) ? job->md_rtemp : temp_k;
        return gdft_md_run(job, admp, nvt, maxpoints, stepsize_fs, tk, vel_in, trace, ctx, xyz_out, res);
    }
    if (vel_in)
        return -1; /* sampling draws its own velocities; explicit vel_in is single-trajectory only */
    double *mass = malloc((size_t)natm * sizeof(double));
    double *v0 = malloc((size_t)dof * sizeof(double));
    if (!mass || !v0) {
        free(mass), free(v0);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * AMU_ME;
    }
    const double t_draw = temp_k > 0.0 ? temp_k : 300.0;
    const double tk = (nvt && job->md_rtemp > 0.0) ? job->md_rtemp : temp_k;
    int status = 0, iters = 0;
    double e_last = 0.0;
    int steps_last = 0;
    for (int tr = 0; tr < ntraj && !status; tr++) {
        init_vel(natm, mass, t_draw, 0.0, NULL, v0, seed + (uint64_t)tr);
        gdft_res one = { 0 };
        one.grad = res->grad;
        one.states = res->states;
        one.state_cap = res->state_cap;
        one.prop = res->prop;
        const int st = gdft_md_run(job, admp, nvt, maxpoints, stepsize_fs, tk, v0, trace, ctx,
            xyz_out ? xyz_out + (size_t)tr * dof : NULL, &one);
        iters += one.iters;
        if (st != 0 || !one.converged) {
            status = -1;
            break;
        }
        e_last = one.energy;
        steps_last = one.steps;
    }
    free(mass), free(v0);
    res->energy = e_last;
    res->iters = iters;
    res->steps = steps_last;
    res->converged = (status == 0);
    return status;
}

/* * Tully's Fewest-Switches Surface Hopping (FSSH) with NACV velocity rescaling
 * and Granucci-Persico Energy-Based Decoherence (EDC).
 * */

static double lcg_unif(uint64_t *rng) {
    *rng = (*rng) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((*rng) >> 11) * (1.0 / 9007199254740992.0);
}

static void fssh_dc_dt(int nst, const double *e, const double *vd, const double *cr, const double *ci,
    double *dcr, double *dci) {
    /* i dc_I/dt = E_I c_I - i sum_J (v . d_IJ) c_J
     * => d(Re c_I)/dt = E_I Im c_I - sum_J vd_{IJ} Re c_J
     *    d(Im c_I)/dt = -E_I Re c_I - sum_J vd_{IJ} Im c_J */
    for (int i = 0; i < nst; i++) {
        double dr = e[i] * ci[i];
        double di = -e[i] * cr[i];
        for (int j = 0; j < nst; j++) {
            if (j == i)
                continue;
            const double coup = vd[i * nst + j];
            dr -= coup * cr[j];
            di -= coup * ci[j];
        }
        dcr[i] = dr;
        dci[i] = di;
    }
}

int gdft_fssh_run(int natm, const double *mass_amu, const double *xyz_init, const double *vel_init,
    const gdft_fssh_cfg *cfg, double *xyz_out, double *vel_out, gdft_fssh_res *out) {
    if (natm <= 0 || !mass_amu || !xyz_init || !vel_init || !cfg || !cfg->eval || cfg->nstates < 2)
        return -1;
    const int dof = 3 * natm;
    const int nst = cfg->nstates;
    const int nsteps = cfg->nsteps > 0 ? cfg->nsteps : 10;
    const int nsub = cfg->elec_substeps > 0 ? cfg->elec_substeps : 20;
    const double dt = (cfg->dt_fs > 0.0 ? cfg->dt_fs : 0.25) * FS_AU;
    const double dt_sub = dt / (double)nsub;
    const double edc_c = cfg->edc_c > 0.0 ? cfg->edc_c : 0.1;
    int state = (cfg->init_state >= 0 && cfg->init_state < nst) ? cfg->init_state : 0;
    uint64_t rng = cfg->rng_seed ? cfg->rng_seed : 0x517cc1b727220a95ULL;

    double *x = malloc((size_t)dof * sizeof(double));
    double *v = malloc((size_t)dof * sizeof(double));
    double *mass = malloc((size_t)natm * sizeof(double));
    double *e = malloc((size_t)nst * sizeof(double));
    double *g = malloc((size_t)nst * (size_t)dof * sizeof(double));
    double *nacv = malloc((size_t)nst * (size_t)nst * (size_t)dof * sizeof(double));
    double *vd = malloc((size_t)nst * (size_t)nst * sizeof(double));
    double *cr = calloc((size_t)nst, sizeof(double));
    double *ci = calloc((size_t)nst, sizeof(double));
    double *k1r = malloc((size_t)nst * sizeof(double)), *k1i = malloc((size_t)nst * sizeof(double));
    double *k2r = malloc((size_t)nst * sizeof(double)), *k2i = malloc((size_t)nst * sizeof(double));
    double *k3r = malloc((size_t)nst * sizeof(double)), *k3i = malloc((size_t)nst * sizeof(double));
    double *k4r = malloc((size_t)nst * sizeof(double)), *k4i = malloc((size_t)nst * sizeof(double));
    double *tr = malloc((size_t)nst * sizeof(double)), *ti = malloc((size_t)nst * sizeof(double));
    if (!x || !v || !mass || !e || !g || !nacv || !vd || !cr || !ci || !k1r || !k1i || !k2r || !k2i || !k3r || !k3i
        || !k4r || !k4i || !tr || !ti) {
        free(x), free(v), free(mass), free(e), free(g), free(nacv), free(vd), free(cr), free(ci);
        free(k1r), free(k1i), free(k2r), free(k2i), free(k3r), free(k3i), free(k4r), free(k4i), free(tr), free(ti);
        return -1;
    }

    memcpy(x, xyz_init, (size_t)dof * sizeof(double));
    memcpy(v, vel_init, (size_t)dof * sizeof(double));
    for (int a = 0; a < natm; a++)
        mass[a] = (mass_amu[a] > 0.0 ? mass_amu[a] : 1.0) * AMU_ME;
    cr[state] = 1.0;

    int status = cfg->eval(natm, x, nst, e, g, nacv, cfg->eval_ctx);
    const double e_init = status == 0 ? (e[state] + kinetic_energy(natm, mass, v)) : 0.0;
    double max_drift = 0.0;
    int n_hops = 0, n_frust = 0;

    for (int step = 0; !status && step < nsteps; step++) {
        /* Half-step velocity & full-step position on active state. */
        const double *ga = g + (size_t)state * (size_t)dof;
        for (int a = 0; a < natm; a++) {
            const double inv_m = 1.0 / mass[a];
            for (int c = 0; c < 3; c++) {
                v[3 * a + c] -= 0.5 * dt * ga[3 * a + c] * inv_m;
                x[3 * a + c] += dt * v[3 * a + c];
            }
        }
        status = cfg->eval(natm, x, nst, e, g, nacv, cfg->eval_ctx);
        if (status != 0)
            break;
        ga = g + (size_t)state * (size_t)dof;
        for (int a = 0; a < natm; a++) {
            const double inv_m = 1.0 / mass[a];
            for (int c = 0; c < 3; c++)
                v[3 * a + c] -= 0.5 * dt * ga[3 * a + c] * inv_m;
        }

        /* Compute non-adiabatic scalar couplings vd_{IJ} = v . d_{IJ}. */
        for (int i = 0; i < nst; i++) {
            for (int j = 0; j < nst; j++) {
                double s = 0.0;
                const double *dij = nacv + (size_t)(i * nst + j) * (size_t)dof;
                for (int k = 0; k < dof; k++)
                    s += v[k] * dij[k];
                vd[i * nst + j] = s;
            }
        }

        /* Propagate electronic amplitudes via nsub RK4 substeps. */
        for (int sub = 0; sub < nsub; sub++) {
            fssh_dc_dt(nst, e, vd, cr, ci, k1r, k1i);
            for (int i = 0; i < nst; i++)
                tr[i] = cr[i] + 0.5 * dt_sub * k1r[i], ti[i] = ci[i] + 0.5 * dt_sub * k1i[i];
            fssh_dc_dt(nst, e, vd, tr, ti, k2r, k2i);
            for (int i = 0; i < nst; i++)
                tr[i] = cr[i] + 0.5 * dt_sub * k2r[i], ti[i] = ci[i] + 0.5 * dt_sub * k2i[i];
            fssh_dc_dt(nst, e, vd, tr, ti, k3r, k3i);
            for (int i = 0; i < nst; i++)
                tr[i] = cr[i] + dt_sub * k3r[i], ti[i] = ci[i] + dt_sub * k3i[i];
            fssh_dc_dt(nst, e, vd, tr, ti, k4r, k4i);
            for (int i = 0; i < nst; i++) {
                cr[i] += (dt_sub / 6.0) * (k1r[i] + 2.0 * k2r[i] + 2.0 * k3r[i] + k4r[i]);
                ci[i] += (dt_sub / 6.0) * (k1i[i] + 2.0 * k2i[i] + 2.0 * k3i[i] + k4i[i]);
            }
        }

        /* Tully fewest-switches hopping probability g_{k -> j}. */
        const double pop_k = cr[state] * cr[state] + ci[state] * ci[state];
        const double u = lcg_unif(&rng);
        double cum = 0.0;
        int target = -1;
        if (pop_k > 1.0e-14) {
            for (int j = 0; j < nst; j++) {
                if (j == state)
                    continue;
                /* Re(c_k^* c_j) = cr_k cr_j + ci_k ci_j */
                const double re_rho = cr[state] * cr[j] + ci[state] * ci[j];
                double gj = -2.0 * dt * re_rho * vd[state * nst + j] / pop_k;
                if (gj < 0.0)
                    gj = 0.0;
                cum += gj;
                if (u < cum) {
                    target = j;
                    break;
                }
            }
        }

        /* Velocity rescaling along NACV d_{k, target} to conserve exact total energy. */
        if (target >= 0) {
            const double *dkj = nacv + (size_t)(state * nst + target) * (size_t)dof;
            const double de = e[target] - e[state];
            double qa = 0.0, qb = 0.0;
            for (int a = 0; a < natm; a++) {
                const double inv_m = 1.0 / mass[a];
                for (int c = 0; c < 3; c++) {
                    const double dc = dkj[3 * a + c];
                    qa += 0.5 * dc * dc * inv_m;
                    qb += v[3 * a + c] * dc;
                }
            }
            const double disc = qb * qb - 4.0 * qa * de;
            if (qa > 1.0e-20 && disc >= 0.0) {
                const double sdisc = sqrt(disc);
                const double g1 = (-qb + sdisc) / (2.0 * qa);
                const double g2 = (-qb - sdisc) / (2.0 * qa);
                const double gamma = fabs(g1) < fabs(g2) ? g1 : g2;
                for (int a = 0; a < natm; a++) {
                    const double inv_m = 1.0 / mass[a];
                    for (int c = 0; c < 3; c++)
                        v[3 * a + c] += gamma * dkj[3 * a + c] * inv_m;
                }
                state = target;
                n_hops++;
            } else {
                /* Frustrated hop: reflect momentum along NACV direction. */
                if (qa > 1.0e-20) {
                    const double refl = -qb / qa;
                    for (int a = 0; a < natm; a++) {
                        const double inv_m = 1.0 / mass[a];
                        for (int c = 0; c < 3; c++)
                            v[3 * a + c] += refl * dkj[3 * a + c] * inv_m;
                    }
                }
                n_frust++;
            }
        }

        /* Granucci-Persico Energy-Based Decoherence (EDC). */
        const double ekin = kinetic_energy(natm, mass, v);
        if (ekin > 1.0e-12) {
            double sum_other = 0.0;
            for (int j = 0; j < nst; j++) {
                if (j == state)
                    continue;
                const double de = fabs(e[j] - e[state]);
                if (de > 1.0e-12) {
                    const double tau = (1.0 / de) * (1.0 + edc_c / ekin);
                    const double decay = exp(-dt / tau);
                    cr[j] *= decay;
                    ci[j] *= decay;
                }
                sum_other += cr[j] * cr[j] + ci[j] * ci[j];
            }
            const double pk_now = cr[state] * cr[state] + ci[state] * ci[state];
            if (pk_now > 1.0e-16 && sum_other < 1.0) {
                const double sc = sqrt((1.0 - sum_other) / pk_now);
                cr[state] *= sc;
                ci[state] *= sc;
            }
        }

        const double etot = e[state] + kinetic_energy(natm, mass, v);
        const double drift = fabs(etot - e_init);
        if (drift > max_drift)
            max_drift = drift;
    }

    if (xyz_out)
        memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    if (vel_out)
        memcpy(vel_out, v, (size_t)dof * sizeof(double));
    if (out) {
        out->final_state = state;
        out->n_hops = n_hops;
        out->n_frustrated = n_frust;
        out->e_init = e_init;
        out->e_final = status == 0 ? (e[state] + kinetic_energy(natm, mass, v)) : 0.0;
        out->max_edrift = max_drift;
        if (out->pops) {
            for (int i = 0; i < nst; i++)
                out->pops[i] = cr[i] * cr[i] + ci[i] * ci[i];
        }
    }
    free(x), free(v), free(mass), free(e), free(g), free(nacv), free(vd), free(cr), free(ci);
    free(k1r), free(k1i), free(k2r), free(k2i), free(k3r), free(k3i), free(k4r), free(k4i), free(tr), free(ti);
    return status;
}

/* * Ring-Polymer Molecular Dynamics (RPMD) with exact normal-mode free-ring
 * propagator, PILE Langevin thermostat, OpenMP batch bead evaluation, and
 * centroid virial quantum kinetic energy estimator (Ceriotti et al. 2010).
 * */

static void rpmd_build_orth_c(int P, double *C) {
    /* Real orthogonal normal-mode matrix C (P, P): C[j * P + k], k = 0..P-1. */
    const double pi = 3.14159265358979323846;
    const double inv_sP = 1.0 / sqrt((double)P);
    const double sq2_sP = sqrt(2.0 / (double)P);
    for (int j = 0; j < P; j++) {
        C[j * P + 0] = inv_sP;
        for (int k = 1; k < P; k++) {
            if (2 * k < P)
                C[j * P + k] = sq2_sP * cos(2.0 * pi * (double)(j * k) / (double)P);
            else if (2 * k == P)
                C[j * P + k] = inv_sP * ((j & 1) ? -1.0 : 1.0);
            else
                C[j * P + k] = sq2_sP * sin(2.0 * pi * (double)(j * k) / (double)P);
        }
    }
}


static int rpmd_eval_beads(const gdft_job *job, const gdft_rpmd_cfg *cfg, int P, int tot_thr,
    const double *q, double *ep, double *g) {
    const int natm = job->natm, dof = 3 * natm;
    if (!cfg || !cfg->pes) {
        gdft_job *j_all = calloc((size_t)P + 1, sizeof(gdft_job));
        gdft_res *r_all = calloc((size_t)P + 1, sizeof(gdft_res));
        if (!j_all || !r_all) {
            free(j_all), free(r_all);
            return -1;
        }
        for (int j = 0; j < P; j++) {
            j_all[j] = *job;
            j_all[j].xyz = q + (size_t)j * (size_t)dof;
            r_all[j].grad = g + (size_t)j * (size_t)dof;
        }
        const int rc = gdft_api_batch_run(j_all, P, GDFT_FORCE, tot_thr, r_all);
        for (int j = 0; j < P; j++)
            ep[j] = r_all[j].energy;
        free(j_all), free(r_all);
        return rc == GDFT_OK ? 0 : -1;
    }
    const int n_teams = P < tot_thr ? P : tot_thr;
    int fail = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_teams) reduction(| : fail)
    for (int j = 0; j < P; j++) {
        if (cfg->pes(natm, job->z, q + (size_t)j * (size_t)dof, &ep[j], g + (size_t)j * (size_t)dof, cfg->pes_ctx) != 0)
            fail = 1;
    }
    return fail ? -1 : 0;
}

int gdft_rpmd_run(const gdft_job *job, const gdft_rpmd_cfg *cfg, double *cent_xyz_out, gdft_rpmd_res *out) {
    if (!job || job->natm <= 0 || !job->xyz)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int P = (cfg && cfg->nbeads >= 1) ? cfg->nbeads : 8;
    const int nsteps = (cfg && cfg->nsteps > 0) ? cfg->nsteps : 50;
    const double dt = ((cfg && cfg->dt_fs > 0.0) ? cfg->dt_fs : 0.25) * FS_AU;
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 300.0;
    const double beta = 1.0 / (KB_HA * temp_k);
    const double beta_p = beta / (double)P;
    const double omega_p = (double)P / beta;
    const double pi = 3.14159265358979323846;
    uint64_t rng = (cfg && cfg->rng_seed) ? cfg->rng_seed : 0x9e3779b97f4a7c15ULL;

    double *q = calloc((size_t)P * (size_t)dof + 1, sizeof(double));
    double *p = calloc((size_t)P * (size_t)dof + 1, sizeof(double));
    double *g = calloc((size_t)P * (size_t)dof + 1, sizeof(double));
    double *ep = calloc((size_t)P + 1, sizeof(double));
    double *qt = calloc((size_t)P * (size_t)dof + 1, sizeof(double));
    double *pt = calloc((size_t)P * (size_t)dof + 1, sizeof(double));
    double *C = calloc((size_t)P * (size_t)P + 1, sizeof(double));
    double *wk = calloc((size_t)P + 1, sizeof(double));
    double *c1 = calloc((size_t)P + 1, sizeof(double));
    double *c2 = calloc((size_t)P + 1, sizeof(double));
    double *mass = calloc((size_t)natm + 1, sizeof(double));
    double *cent = calloc((size_t)dof + 1, sizeof(double));
    if (!q || !p || !g || !ep || !qt || !pt || !C || !wk || !c1 || !c2 || !mass || !cent) {
        free(q), free(p), free(g), free(ep), free(qt), free(pt), free(C), free(wk), free(c1), free(c2), free(mass), free(cent);
        return -1;
    }

    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * AMU_ME;
    }
    rpmd_build_orth_c(P, C);
    for (int k = 0; k < P; k++) {
        wk[k] = 2.0 * omega_p * sin((double)k * pi / (double)P);
        double gamma_k = 0.0;
        if (k > 0)
            gamma_k = 2.0 * wk[k]; /* critical damping of internal ring-polymer modes (PILE) */
        else if (cfg && cfg->tau_cent > 0.0)
            gamma_k = 1.0 / (cfg->tau_cent * FS_AU);
        c1[k] = exp(-0.5 * dt * gamma_k);
        c2[k] = sqrt(fmax(0.0, 1.0 - c1[k] * c1[k]));
    }

    /* Initialize all beads at job->xyz with Maxwell-Boltzmann momenta at temperature P * T (beta_P). */
    for (int j = 0; j < P; j++) {
        memcpy(q + (size_t)j * (size_t)dof, job->xyz, (size_t)dof * sizeof(double));
        for (int a = 0; a < natm; a++) {
            const double sig_p = sqrt(mass[a] / beta_p);
            for (int c = 0; c < 3; c++)
                p[(size_t)j * (size_t)dof + 3 * a + c] = sig_p * lcg_norm(&rng);
        }
    }

    /* Evaluate initial bead forces concurrently via OpenMP teams. */
    const int tot_thr = (cfg && cfg->nthreads > 0) ? cfg->nthreads : (job->nthreads > 0 ? job->nthreads : 1);
    int status = rpmd_eval_beads(job, cfg, P, tot_thr, q, ep, g);

    double sum_kvir = 0.0, sum_kprim = 0.0, sum_epot = 0.0, sum_tk = 0.0;
    for (int step = 0; !status && step < nsteps; step++) {
        /* 1. Half-step PILE thermostat in normal-mode space. */
        for (int i = 0; i < dof; i++) {
            const int a = i / 3;
            const double sig_p = sqrt(mass[a] / beta_p);
            for (int k = 0; k < P; k++) {
                double pk = 0.0;
                for (int j = 0; j < P; j++)
                    pk += C[j * P + k] * p[(size_t)j * (size_t)dof + i];
                pk = c1[k] * pk + sig_p * c2[k] * lcg_norm(&rng);
                pt[(size_t)k * (size_t)dof + i] = pk;
            }
            for (int j = 0; j < P; j++) {
                double pj = 0.0;
                for (int k = 0; k < P; k++)
                    pj += C[j * P + k] * pt[(size_t)k * (size_t)dof + i];
                p[(size_t)j * (size_t)dof + i] = pj;
            }
        }

        /* 2. Half-step physical forces. */
        for (int j = 0; j < P; j++)
            for (int i = 0; i < dof; i++)
                p[(size_t)j * (size_t)dof + i] -= 0.5 * dt * g[(size_t)j * (size_t)dof + i];

        /* 3. Exact normal-mode free-ring-polymer propagation for full dt. */
        for (int i = 0; i < dof; i++) {
            const int a = i / 3;
            const double ma = mass[a];
            for (int k = 0; k < P; k++) {
                double qk = 0.0, pk = 0.0;
                for (int j = 0; j < P; j++) {
                    const double cjk = C[j * P + k];
                    qk += cjk * q[(size_t)j * (size_t)dof + i];
                    pk += cjk * p[(size_t)j * (size_t)dof + i];
                }
                if (k == 0) {
                    qk += (dt / ma) * pk;
                } else {
                    const double w = wk[k];
                    const double cw = cos(w * dt), sw = sin(w * dt);
                    const double qn = cw * qk + (sw / (ma * w)) * pk;
                    const double pn = -ma * w * sw * qk + cw * pk;
                    qk = qn;
                    pk = pn;
                }
                qt[(size_t)k * (size_t)dof + i] = qk;
                pt[(size_t)k * (size_t)dof + i] = pk;
            }
            for (int j = 0; j < P; j++) {
                double qj = 0.0, pj = 0.0;
                for (int k = 0; k < P; k++) {
                    const double cjk = C[j * P + k];
                    qj += cjk * qt[(size_t)k * (size_t)dof + i];
                    pj += cjk * pt[(size_t)k * (size_t)dof + i];
                }
                q[(size_t)j * (size_t)dof + i] = qj;
                p[(size_t)j * (size_t)dof + i] = pj;
            }
        }

        status = rpmd_eval_beads(job, cfg, P, tot_thr, q, ep, g);
        if (status)
            break;

        /* 5. Second half-step physical forces. */
        for (int j = 0; j < P; j++)
            for (int i = 0; i < dof; i++)
                p[(size_t)j * (size_t)dof + i] -= 0.5 * dt * g[(size_t)j * (size_t)dof + i];

        /* 6. Second half-step PILE thermostat. */
        for (int i = 0; i < dof; i++) {
            const int a = i / 3;
            const double sig_p = sqrt(mass[a] / beta_p);
            for (int k = 0; k < P; k++) {
                double pk = 0.0;
                for (int j = 0; j < P; j++)
                    pk += C[j * P + k] * p[(size_t)j * (size_t)dof + i];
                pk = c1[k] * pk + sig_p * c2[k] * lcg_norm(&rng);
                pt[(size_t)k * (size_t)dof + i] = pk;
            }
            for (int j = 0; j < P; j++) {
                double pj = 0.0;
                for (int k = 0; k < P; k++)
                    pj += C[j * P + k] * pt[(size_t)k * (size_t)dof + i];
                p[(size_t)j * (size_t)dof + i] = pj;
            }
        }

        /* Accumulate centroid virial & primitive quantum kinetic energy estimators. */
        memset(cent, 0, (size_t)dof * sizeof(double));
        double ep_avg = 0.0;
        for (int j = 0; j < P; j++) {
            ep_avg += ep[j];
            for (int i = 0; i < dof; i++)
                cent[i] += q[(size_t)j * (size_t)dof + i];
        }
        for (int i = 0; i < dof; i++)
            cent[i] /= (double)P;
        ep_avg /= (double)P;

        double vir_term = 0.0, spring_term = 0.0, ek_beads = 0.0;
        for (int j = 0; j < P; j++) {
            const int jn = (j + 1) % P;
            for (int i = 0; i < dof; i++) {
                const int a = i / 3;
                const double qji = q[(size_t)j * (size_t)dof + i];
                const double qni = q[(size_t)jn * (size_t)dof + i];
                const double pji = p[(size_t)j * (size_t)dof + i];
                vir_term += (qji - cent[i]) * g[(size_t)j * (size_t)dof + i];
                spring_term += 0.5 * mass[a] * omega_p * omega_p * (qni - qji) * (qni - qji);
                ek_beads += 0.5 * pji * pji / mass[a];
            }
        }
        const double k_vir = 0.5 * (double)dof / beta + 0.5 * vir_term / (double)P;
        const double k_prim = 0.5 * (double)(P * dof) / beta - spring_term / (double)P;
        const double t_inst = (2.0 * ek_beads) / ((double)(P * dof) * KB_HA * (double)P);
        sum_kvir += k_vir;
        sum_kprim += k_prim;
        sum_epot += ep_avg;
        sum_tk += t_inst;
    }

    if (cent_xyz_out)
        memcpy(cent_xyz_out, cent, (size_t)dof * sizeof(double));
    if (out) {
        out->steps = status ? 0 : nsteps;
        out->avg_ekin_vir = nsteps > 0 ? sum_kvir / (double)nsteps : 0.0;
        out->avg_ekin_prim = nsteps > 0 ? sum_kprim / (double)nsteps : 0.0;
        out->avg_epot = nsteps > 0 ? sum_epot / (double)nsteps : 0.0;
        out->avg_temp_k = nsteps > 0 ? sum_tk / (double)nsteps : 0.0;
    }
    free(q), free(p), free(g), free(ep), free(qt), free(pt), free(C), free(wk), free(c1), free(c2), free(mass), free(cent);
    return status ? -1 : 0;
}
