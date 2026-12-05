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

    /* B18: Niklasson XL-BOMD (PRL 100, 123004, 2008; JCP 147, 054103, 2017) dissipative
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
