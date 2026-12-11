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
#include "../../../include/gdft/gdft_resp.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <stdatomic.h>

static const double _AMU_ME = 1822.888486209;
static const double _FS_AU = 41.341373335;
static const double _KB_HA = 3.166811563e-6;
static const double _MD_PI = 3.14159265358979323846;

static double lcg_norm(uint64_t *rng) {
    /* Deterministic Box-Muller via 64-bit LCG */
    double u[2];
    for (int i = 0; i < 2; i++) {
        *rng = (*rng * 6364136223846793005ULL + 1442695040888963407ULL);
        u[i] = ((double)(*rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    return sqrt(-2.0 * log(u[0])) * cos(2.0 * _MD_PI * u[1]);
}

/* DKE overrides only the kinetic-energy scale, never the directions: explicit vel_in keeps its directions
 * (rescaled to DKE when staged, verbatim otherwise); without vel_in the Maxwell-Boltzmann draw keeps its shape
 * (T-independent up to scale) and is rescaled to DKE instead of the thermal target. dke <= 0 keeps legacy
 * behavior bit-identically (verbatim vel_in, zero start on temp_k <= 0, else MB draw rescaled to temperature). */
/* rng_seed selects the deterministic Maxwell-Boltzmann stream (0 uses default seed). */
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
            const double sig = sqrt(_KB_HA * t_draw / mass[a]);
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
    const double target = dke > 0.0 ? dke : 0.5 * (double)dof * _KB_HA * temp_k;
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

static void remove_com_drift(int natm, const double *mass, double *v) {
    if (natm <= 1)
        return;
    double m_tot = 0.0, vcm[3] = { 0.0, 0.0, 0.0 };
    for (int a = 0; a < natm; a++) {
        m_tot += mass[a];
        vcm[0] += mass[a] * v[3 * a + 0];
        vcm[1] += mass[a] * v[3 * a + 1];
        vcm[2] += mass[a] * v[3 * a + 2];
    }
    if (m_tot <= 0.0)
        return;
    vcm[0] /= m_tot, vcm[1] /= m_tot, vcm[2] /= m_tot;
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            v[3 * a + c] -= vcm[c];
}

/* Bussi-Donadio-Parrinello Canonical Sampling through Velocity Rescaling (JCP 126, 014101, 2007). */
static void bussi_csvr_thermostat(int natm, const double *mass, double dt, double tau, double t_tgt,
    double *v, uint64_t *rng) {
    const int dof = 3 * natm;
    const int nf = natm > 1 ? dof - 3 : dof;
    if (nf <= 0 || t_tgt <= 0.0 || tau <= 0.0)
        return;
    double ek = kinetic_energy(natm, mass, v);
    const double k_bar = 0.5 * (double)nf * _KB_HA * t_tgt;
    if (ek <= 1e-18) {
        for (int a = 0; a < natm; a++) {
            const double sig = sqrt(_KB_HA * t_tgt / mass[a]);
            for (int c = 0; c < 3; c++)
                v[3 * a + c] = sig * lcg_norm(rng);
        }
        remove_com_drift(natm, mass, v);
        ek = kinetic_energy(natm, mass, v);
        if (ek > 1e-18) {
            const double sc = sqrt(k_bar / ek);
            for (int i = 0; i < dof; i++)
                v[i] *= sc;
        }
        return;
    }
    const double c = exp(-dt / tau);
    const double r1 = lcg_norm(rng);
    double r2_sum = 0.0;
    for (int i = 1; i < nf; i++) {
        const double rn = lcg_norm(rng);
        r2_sum += rn * rn;
    }
    const double c1 = 1.0 - c;
    const double k_per_dof = k_bar / (double)nf;
    const double ek_new = c * ek + c1 * k_per_dof * (r1 * r1 + r2_sum)
        + 2.0 * sqrt(c * c1 * ek * k_per_dof) * r1;
    const double alpha = sqrt((ek_new > 0.0 ? ek_new : 1e-18) / ek);
    for (int i = 0; i < dof; i++)
        v[i] *= alpha;
    remove_com_drift(natm, mass, v);
}

/* Ornstein-Uhlenbeck velocity step for BAOAB Langevin NVT thermostat. */
static void langevin_ou_step(int natm, const double *mass, double dt, double gamma, double t_tgt,
    double *v, uint64_t *rng) {
    if (t_tgt <= 0.0 || gamma <= 0.0)
        return;
    const double c1 = exp(-gamma * dt);
    const double c2 = sqrt(1.0 - c1 * c1);
    for (int a = 0; a < natm; a++) {
        const double sig = c2 * sqrt(_KB_HA * t_tgt / mass[a]);
        for (int c = 0; c < 3; c++)
            v[3 * a + c] = c1 * v[3 * a + c] + sig * lcg_norm(rng);
    }
    remove_com_drift(natm, mass, v);
}

/* McWeeny purification P <- 3 P^2 - 2 P^3 in float64 using gdft_arena */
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
    GDFT_SPAN_STAGE(_sp_md, "md", "bomd");
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int nsteps = maxpoints > 0 ? maxpoints : 10;
    const double dt_fs = stepsize_fs > 0.0 ? stepsize_fs : (admp ? 0.2 : 0.5);
    const double dt = dt_fs * _FS_AU;
    const double t_tgt = temp_k > 0.0 ? temp_k : 300.0;

    double *x = gdft_take((size_t)dof * sizeof(double));
    double *v = gdft_take((size_t)dof * sizeof(double));
    double *g = gdft_take((size_t)dof * sizeof(double));
    double *mass = gdft_take((size_t)natm * sizeof(double));
    if (!x || !v || !g || !mass) {
        { gdft_arena_free(_am); return -1; }
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * _AMU_ME;
    }
    init_vel(natm, mass, temp_k > 0.0 ? temp_k : 300.0, job->md_dke, vel_in, v, job->md_seed);
    if (!vel_in && natm > 1) {
        remove_com_drift(natm, mass, v);
        const double ek0 = kinetic_energy(natm, mass, v);
        const double ek_tgt = job->md_dke > 0.0 ? job->md_dke : 0.5 * (double)(dof - 3) * _KB_HA * t_tgt;
        if (ek0 > 1e-18 && ek_tgt > 0.0) {
            const double sc = sqrt(ek_tgt / ek0);
            for (int i = 0; i < dof; i++)
                v[i] *= sc;
        }
    }
    uint64_t thermo_rng = job->md_seed ? (job->md_seed ^ 0x9e3779b97f4a7c15ULL) : 0x9e3779b97f4a7c15ULL;

    gdft_scf_state scf_st = { 0 };
    int status = 0, iters = 0;
    gdft_job pt = *job;
    pt.xyz = x;
    pt.ck = NULL, pt.ck_path = NULL, pt.on_scf = NULL, pt.on_td = NULL;
    gdft_res one = { .grad = g, .states = res->states, .state_cap = res->state_cap, .prop = res->prop };
    int scf_ok = 1;
    if (gdft_job_run(&pt, GDFT_FORCE, &scf_st, &one) != 0 || one.scf_unconv) {
        if (one.scf_unconv) {
            scf_ok = 0;
            res->scf_unconv = 1;
        }
        status = -1;
    }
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
    if (!status && scf_st.dm && scf_st.size > 0) {
        xl_len = scf_st.size;
        int ok = 1;
        for (int k = 0; k < XL_K; k++) {
            xl_p[k] = gdft_take((size_t)xl_len * sizeof(double));
            if (!xl_p[k])
                ok = 0;
        }
        xl_next = gdft_take((size_t)xl_len * sizeof(double));
        if (ok && xl_next) {
            for (int k = 0; k < XL_K; k++)
                memcpy(xl_p[k], scf_st.dm, (size_t)xl_len * sizeof(double));
        } else {
            for (int k = 0; k < XL_K; k++) {
                xl_p[k] = NULL;
            }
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
        p_mat = gdft_take_zeros(((size_t)nn) * sizeof(double));
        vp_mat = gdft_take_zeros(((size_t)nn) * sizeof(double));
        p_old = gdft_take_zeros(((size_t)nn) * sizeof(double));
        if (p_mat && vp_mat && p_old) {
            for (int64_t i = 0; i < res->prop->nocc && i < n_ao; i++)
                p_mat[i * n_ao + i] = 1.0;
        } else {
            p_mat = vp_mat = p_old = NULL;
        }
    }

    /* the ElectronMass override converts amu to atomic units; non-positive keeps the 0.1 amu default */
    const double mu_e = job->admp_mass > 0.0 ? job->admp_mass * _AMU_ME : _ADMP_MU_E;
    double ek = kinetic_energy(natm, mass, v);
    double ep = one.energy, efict = 0.0;
    if (!status && trace) {
        const gdft_md_pt mp = { .step = 0, .time_fs = 0.0, .e_pot = ep, .e_kin = ek, .e_tot = ep + ek, .temp_k = 2.0 * ek / ((double)dof * _KB_HA), .e_fict = efict };
        trace(ctx, &mp);
    }

    const double thermo_tau = 10.0 * dt;
    const double langevin_gamma = 1.0 / thermo_tau;
    const int nf_t = (!vel_in && natm > 1) ? (dof - 3) : dof;
    for (int step = 1; !status && step <= nsteps; step++) {
        if (nvt == 2) {
            for (int a = 0; a < natm; a++)
                for (int c = 0; c < 3; c++) {
                    v[3 * a + c] -= 0.5 * (g[3 * a + c] / mass[a]) * dt;
                    x[3 * a + c] += 0.5 * v[3 * a + c] * dt;
                }
            langevin_ou_step(natm, mass, dt, langevin_gamma, t_tgt, v, &thermo_rng);
            for (int a = 0; a < natm; a++)
                for (int c = 0; c < 3; c++)
                    x[3 * a + c] += 0.5 * v[3 * a + c] * dt;
        } else {
            for (int a = 0; a < natm; a++)
                for (int c = 0; c < 3; c++) {
                    v[3 * a + c] -= 0.5 * (g[3 * a + c] / mass[a]) * dt;
                    x[3 * a + c] += v[3 * a + c] * dt;
                }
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

        if (gdft_job_run(&pt, GDFT_FORCE, &scf_st, &one) != 0 || one.scf_unconv) {
            if (one.scf_unconv) {
                scf_ok = 0;
                res->scf_unconv = 1;
            }
            status = -1;
            break;
        }
        iters += one.iters;
        /* Propagate XL-BOMD auxiliary density P_{n+1} from converged ground-state density D_n */
        if (xl_len > 0 && scf_st.dm && scf_st.size == xl_len) {
            const double *dn = scf_st.dm;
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
            memcpy(scf_st.dm, xl_next, (size_t)xl_len * sizeof(double));
        }
        ep = one.energy;
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++)
                v[3 * a + c] -= 0.5 * (g[3 * a + c] / mass[a]) * dt;

        if (nvt == 1)
            bussi_csvr_thermostat(natm, mass, dt, thermo_tau, t_tgt, v, &thermo_rng);
        ek = kinetic_energy(natm, mass, v);
        const double tk = 2.0 * ek / ((double)nf_t * _KB_HA);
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
    res->converged = (status == 0 && scf_ok);
    free(scf_st.dm);
    { gdft_arena_free(_am); return status; }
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
    GDFT_SPAN_STAGE(_sp_sample, "md", "sample");
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0 || !res)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int ntraj = job->md_ntraj > 1 ? job->md_ntraj : 1;
    const uint64_t seed = job->md_seed;
    if (ntraj <= 1 && seed == 0) {
        const double tk = (nvt && job->md_rtemp > 0.0) ? job->md_rtemp : temp_k;
        { gdft_arena_free(_am); return gdft_md_run(job, admp, nvt, maxpoints, stepsize_fs, tk, vel_in, trace, ctx, xyz_out, res); }
    }
    if (vel_in)
        { gdft_arena_free(_am); return -1; } /* sampling draws its own velocities; explicit vel_in is single-trajectory only */
    double *mass = gdft_take((size_t)natm * sizeof(double));
    double *v0 = gdft_take((size_t)dof * sizeof(double));
    if (!mass || !v0) {
        { gdft_arena_free(_am); return -1; }
    }
    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * _AMU_ME;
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
        if (one.scf_unconv)
            res->scf_unconv = 1;
        if (st != 0 || !one.converged || one.scf_unconv) {
            status = -1;
            break;
        }
        e_last = one.energy;
        steps_last = one.steps;
    }
    res->energy = e_last;
    res->iters = iters;
    res->steps = steps_last;
    res->converged = (status == 0 && !res->scf_unconv);
    { gdft_arena_free(_am); return status; }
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

static void fssh_elec_propagate(int nst, int dof, int state, int nsub_base, double dt,
    const double *e, const double *v, const double *nacv, double *vd, double *e_rel,
    double *cr, double *ci, double *k1r, double *k1i, double *k2r, double *k2i,
    double *k3r, double *k3i, double *k4r, double *k4i, double *tr, double *ti, double *b_acc) {
    double max_h = 0.0;
    for (int i = 0; i < nst; i++) {
        vd[i * nst + i] = 0.0;
        for (int j = i + 1; j < nst; j++) {
            double sij = 0.0, sji = 0.0;
            const double *dij = nacv + (size_t)(i * nst + j) * (size_t)dof;
            const double *dji = nacv + (size_t)(j * nst + i) * (size_t)dof;
            for (int k = 0; k < dof; k++)
                sij += v[k] * dij[k], sji += v[k] * dji[k];
            const double v_anti = 0.5 * (sij - sji);
            vd[i * nst + j] = v_anti;
            vd[j * nst + i] = -v_anti;
            if (fabs(v_anti) > max_h)
                max_h = fabs(v_anti);
        }
    }
    double e_mean = 0.0;
    for (int i = 0; i < nst; i++)
        e_mean += e[i];
    e_mean /= (double)nst;
    for (int i = 0; i < nst; i++) {
        e_rel[i] = e[i] - e_mean;
        if (fabs(e_rel[i]) > max_h)
            max_h = fabs(e_rel[i]);
    }
    int nsub = nsub_base;
    const int nsub_need = (int)ceil(dt * (max_h > 0.0 ? max_h : 1e-6) / 0.015);
    if (nsub_need > nsub)
        nsub = nsub_need < 20000 ? nsub_need : 20000;
    const double dt_sub = dt / (double)nsub;
    memset(b_acc, 0, (size_t)nst * sizeof(double));

    for (int sub = 0; sub < nsub; sub++) {
        fssh_dc_dt(nst, e_rel, vd, cr, ci, k1r, k1i);
        for (int i = 0; i < nst; i++)
            tr[i] = cr[i] + 0.5 * dt_sub * k1r[i], ti[i] = ci[i] + 0.5 * dt_sub * k1i[i];
        fssh_dc_dt(nst, e_rel, vd, tr, ti, k2r, k2i);
        for (int i = 0; i < nst; i++)
            tr[i] = cr[i] + 0.5 * dt_sub * k2r[i], ti[i] = ci[i] + 0.5 * dt_sub * k2i[i];
        fssh_dc_dt(nst, e_rel, vd, tr, ti, k3r, k3i);
        for (int i = 0; i < nst; i++)
            tr[i] = cr[i] + dt_sub * k3r[i], ti[i] = ci[i] + dt_sub * k3i[i];
        fssh_dc_dt(nst, e_rel, vd, tr, ti, k4r, k4i);
        for (int i = 0; i < nst; i++) {
            cr[i] += (dt_sub / 6.0) * (k1r[i] + 2.0 * k2r[i] + 2.0 * k3r[i] + k4r[i]);
            ci[i] += (dt_sub / 6.0) * (k1i[i] + 2.0 * k2i[i] + 2.0 * k3i[i] + k4i[i]);
        }
        /* Accumulate continuous-time Tully Eq. (19) positive hopping flux across substeps. */
        for (int j = 0; j < nst; j++) {
            if (j == state)
                continue;
            const double re_rho = cr[state] * cr[j] + ci[state] * ci[j];
            const double flux = 2.0 * re_rho * vd[state * nst + j] * dt_sub;
            if (flux > 0.0)
                b_acc[j] += flux;
        }
    }
}

static void fssh_hop_rescale(int natm, int nst, const double *mass, const double *e,
    const double *nacv, const double *cr, const double *ci, const double *b_acc,
    double *v, int *state_io, uint64_t *rng, int *n_hops, int *n_frust) {
    const int dof = 3 * natm;
    const int state = *state_io;
    const double pop_k = cr[state] * cr[state] + ci[state] * ci[state];
    int target = -1;
    if (pop_k > 1.0e-14) {
        const double u = lcg_unif(rng);
        double cum = 0.0;
        for (int j = 0; j < nst; j++) {
            if (j == state)
                continue;
            double gj = b_acc[j] / pop_k;
            if (gj < 0.0)
                gj = 0.0;
            cum += gj;
            if (u < cum) {
                target = j;
                break;
            }
        }
    }
    if (target < 0)
        return;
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
        *state_io = target;
        (*n_hops)++;
    } else {
        if (qa > 1.0e-20) {
            const double refl = -qb / qa;
            for (int a = 0; a < natm; a++) {
                const double inv_m = 1.0 / mass[a];
                for (int c = 0; c < 3; c++)
                    v[3 * a + c] += refl * dkj[3 * a + c] * inv_m;
            }
        }
        (*n_frust)++;
    }
}

static void fssh_apply_edc(int nst, int state, double dt, double edc_c, double ekin,
    const double *e, double *cr, double *ci) {
    if (edc_c <= 0.0 || ekin <= 1.0e-12)
        return;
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

int gdft_fssh_run(int natm, const double *mass_amu, const double *xyz_init, const double *vel_init,
    const gdft_fssh_cfg *cfg, double *xyz_out, double *vel_out, gdft_fssh_res *out) {
    GDFT_SPAN_STAGE(_sp_fssh, "md", "fssh");
    const gdft_mark _am = gdft_arena_mark();
    if (natm <= 0 || !mass_amu || !xyz_init || !vel_init || !cfg || !cfg->eval || cfg->nstates < 2)
        { gdft_arena_free(_am); return -1; }
    const int dof = 3 * natm;
    const int nst = cfg->nstates;
    const int nsteps = cfg->nsteps > 0 ? cfg->nsteps : 10;
    const int nsub_base = cfg->elec_substeps > 0 ? cfg->elec_substeps : 40;
    const double dt = (cfg->dt_fs > 0.0 ? cfg->dt_fs : 0.25) * _FS_AU;
    const double edc_c = cfg->edc_c < 0.0 ? 0.0 : (cfg->edc_c > 0.0 ? cfg->edc_c : 0.1);
    int state = (cfg->init_state >= 0 && cfg->init_state < nst) ? cfg->init_state : 0;
    uint64_t rng = cfg->rng_seed ? cfg->rng_seed : 0x517cc1b727220a95ULL;

    double *x = gdft_take((size_t)dof * sizeof(double));
    double *v = gdft_take((size_t)dof * sizeof(double));
    double *mass = gdft_take((size_t)natm * sizeof(double));
    double *e = gdft_take((size_t)nst * sizeof(double));
    double *e_rel = gdft_take((size_t)nst * sizeof(double));
    double *g = gdft_take((size_t)nst * (size_t)dof * sizeof(double));
    double *nacv = gdft_take((size_t)nst * (size_t)nst * (size_t)dof * sizeof(double));
    double *vd = gdft_take((size_t)nst * (size_t)nst * sizeof(double));
    double *cr = gdft_take_zeros((size_t)nst * sizeof(double));
    double *ci = gdft_take_zeros((size_t)nst * sizeof(double));
    double *b_acc = gdft_take_zeros((size_t)nst * sizeof(double));
    double *k1r = gdft_take((size_t)nst * sizeof(double)), *k1i = gdft_take((size_t)nst * sizeof(double));
    double *k2r = gdft_take((size_t)nst * sizeof(double)), *k2i = gdft_take((size_t)nst * sizeof(double));
    double *k3r = gdft_take((size_t)nst * sizeof(double)), *k3i = gdft_take((size_t)nst * sizeof(double));
    double *k4r = gdft_take((size_t)nst * sizeof(double)), *k4i = gdft_take((size_t)nst * sizeof(double));
    double *tr = gdft_take((size_t)nst * sizeof(double)), *ti = gdft_take((size_t)nst * sizeof(double));
    if (!x || !v || !mass || !e || !e_rel || !g || !nacv || !vd || !cr || !ci || !b_acc
        || !k1r || !k1i || !k2r || !k2i || !k3r || !k3i || !k4r || !k4i || !tr || !ti) {
        gdft_arena_free(_am);
        return -1;
    }

    memcpy(x, xyz_init, (size_t)dof * sizeof(double));
    memcpy(v, vel_init, (size_t)dof * sizeof(double));
    for (int a = 0; a < natm; a++)
        mass[a] = (mass_amu[a] > 0.0 ? mass_amu[a] : 1.0) * _AMU_ME;
    cr[state] = 1.0;

    int status = cfg->eval(natm, x, nst, e, g, nacv, cfg->eval_ctx);
    const double e_init = status == 0 ? (e[state] + kinetic_energy(natm, mass, v)) : 0.0;
    double max_drift = 0.0;
    int n_hops = 0, n_frust = 0;

    for (int step = 0; !status && step < nsteps; step++) {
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
        fssh_elec_propagate(nst, dof, state, nsub_base, dt, e, v, nacv, vd, e_rel,
            cr, ci, k1r, k1i, k2r, k2i, k3r, k3i, k4r, k4i, tr, ti, b_acc);
        fssh_hop_rescale(natm, nst, mass, e, nacv, cr, ci, b_acc, v, &state, &rng, &n_hops, &n_frust);
        fssh_apply_edc(nst, state, dt, edc_c, kinetic_energy(natm, mass, v), e, cr, ci);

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
    gdft_arena_free(_am);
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
    const gdft_mark _am = gdft_arena_mark();
    const int natm = job->natm, dof = 3 * natm;
    if (!cfg || !cfg->pes) {
        gdft_job *j_all = gdft_take_zeros(((size_t)P + 1) * sizeof(gdft_job));
        gdft_res *r_all = gdft_take_zeros(((size_t)P + 1) * sizeof(gdft_res));
        if (!j_all || !r_all) {
            { gdft_arena_free(_am); return -1; }
        }
        for (int j = 0; j < P; j++) {
            j_all[j] = *job;
            j_all[j].xyz = q + (size_t)j * (size_t)dof;
            r_all[j].grad = g + (size_t)j * (size_t)dof;
        }
        const int rc = gdft_api_batch_run(j_all, P, GDFT_FORCE, tot_thr, r_all);
        int scf_ok = (rc == GDFT_OK);
        for (int j = 0; j < P; j++) {
            ep[j] = r_all[j].energy;
            if (r_all[j].scf_unconv)
                scf_ok = 0;
        }
        { gdft_arena_free(_am); return scf_ok ? 0 : -1; }
    }
    const int n_teams = P < tot_thr ? P : tot_thr;
    (void)n_teams;
    _Atomic int fail = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_teams)
    for (int j = 0; j < P; j++) {
        if (cfg->pes(natm, job->z, q + (size_t)j * (size_t)dof, &ep[j], g + (size_t)j * (size_t)dof, cfg->pes_ctx) != 0)
            atomic_store_explicit(&fail, 1, memory_order_relaxed);
    }
    { gdft_arena_free(_am); return fail ? -1 : 0; }
}

int gdft_rpmd_run(const gdft_job *job, const gdft_rpmd_cfg *cfg, double *cent_xyz_out, gdft_rpmd_res *out) {
    GDFT_SPAN_STAGE(_sp_rpmd, "md", "rpmd");
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0 || !job->xyz)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int P = (cfg && cfg->nbeads >= 1) ? cfg->nbeads : 8;
    const int nsteps = (cfg && cfg->nsteps > 0) ? cfg->nsteps : 50;
    const double dt = ((cfg && cfg->dt_fs > 0.0) ? cfg->dt_fs : 0.25) * _FS_AU;
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 300.0;
    const double beta = 1.0 / (_KB_HA * temp_k);
    const double beta_p = beta / (double)P;
    const double omega_p = (double)P / beta;
    const double pi = 3.14159265358979323846;
    uint64_t rng = (cfg && cfg->rng_seed) ? cfg->rng_seed : 0x9e3779b97f4a7c15ULL;

    double *q = gdft_take_zeros(((size_t)P * (size_t)dof + 1) * sizeof(double));
    double *p = gdft_take_zeros(((size_t)P * (size_t)dof + 1) * sizeof(double));
    double *g = gdft_take_zeros(((size_t)P * (size_t)dof + 1) * sizeof(double));
    double *ep = gdft_take_zeros(((size_t)P + 1) * sizeof(double));
    double *qt = gdft_take_zeros(((size_t)P * (size_t)dof + 1) * sizeof(double));
    double *pt = gdft_take_zeros(((size_t)P * (size_t)dof + 1) * sizeof(double));
    double *C = gdft_take_zeros(((size_t)P * (size_t)P + 1) * sizeof(double));
    double *wk = gdft_take_zeros(((size_t)P + 1) * sizeof(double));
    double *c1 = gdft_take_zeros(((size_t)P + 1) * sizeof(double));
    double *c2 = gdft_take_zeros(((size_t)P + 1) * sizeof(double));
    double *mass = gdft_take_zeros(((size_t)natm + 1) * sizeof(double));
    double *cent = gdft_take_zeros(((size_t)dof + 1) * sizeof(double));
    if (!q || !p || !g || !ep || !qt || !pt || !C || !wk || !c1 || !c2 || !mass || !cent) {
        { gdft_arena_free(_am); return -1; }
    }

    for (int a = 0; a < natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        mass[a] = (m_amu > 0.0 ? m_amu : 1.0) * _AMU_ME;
    }
    rpmd_build_orth_c(P, C);
    for (int k = 0; k < P; k++) {
        wk[k] = 2.0 * omega_p * sin((double)k * pi / (double)P);
        double gamma_k = 0.0;
        if (k > 0)
            gamma_k = 2.0 * wk[k]; /* critical damping of internal ring-polymer modes (PILE) */
        else if (cfg && cfg->tau_cent > 0.0)
            gamma_k = 1.0 / (cfg->tau_cent * _FS_AU);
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
        /* Half-step PILE thermostat in normal-mode space. */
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

        /* Half-step physical forces. */
        for (int j = 0; j < P; j++)
            for (int i = 0; i < dof; i++)
                p[(size_t)j * (size_t)dof + i] -= 0.5 * dt * g[(size_t)j * (size_t)dof + i];

        /* Exact normal-mode free-ring-polymer propagation for full dt. */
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

        /* Second half-step physical forces. */
        for (int j = 0; j < P; j++)
            for (int i = 0; i < dof; i++)
                p[(size_t)j * (size_t)dof + i] -= 0.5 * dt * g[(size_t)j * (size_t)dof + i];

        /* Second half-step PILE thermostat. */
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
        const double t_inst = (2.0 * ek_beads) / ((double)(P * dof) * _KB_HA * (double)P);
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
    { gdft_arena_free(_am); return status ? -1 : 0; }
}

/* Mapping Approach to Surface Hopping (MASH, Mannouch & Richardson, JCP 158, 104111, 2023). */
static uint64_t mash_xorshift(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static double mash_u01(uint64_t *st) {
    return (double)(mash_xorshift(st) >> 11) * (1.0 / 9007199254740992.0);
}

static void mash_elec_rhs(int nst, const double *e, const double *vd, const double *cr, const double *ci,
    double *dcr, double *dci) {
    /* i dc_n/dt = E_n c_n - i sum_m (v.d_{nm}) c_m  =>  dcr_n = E_n ci_n - sum_m vd_{nm} cr_m,
     *                                                   dci_n = -E_n cr_n - sum_m vd_{nm} ci_m. */
    for (int n = 0; n < nst; n++) {
        double rr = e[n] * ci[n];
        double ii = -e[n] * cr[n];
        for (int m = 0; m < nst; m++) {
            const double c_nm = vd[n * nst + m];
            rr -= c_nm * cr[m];
            ii -= c_nm * ci[m];
        }
        dcr[n] = rr;
        dci[n] = ii;
    }
}

static void mash_elec_rk4(int nst, double dt_sub, const double *e, const double *vd, double *cr, double *ci) {
    double k1r[16], k1i[16], k2r[16], k2i[16], k3r[16], k3i[16], k4r[16], k4i[16], tr[16], ti[16];
    mash_elec_rhs(nst, e, vd, cr, ci, k1r, k1i);
    for (int n = 0; n < nst; n++) {
        tr[n] = cr[n] + 0.5 * dt_sub * k1r[n];
        ti[n] = ci[n] + 0.5 * dt_sub * k1i[n];
    }
    mash_elec_rhs(nst, e, vd, tr, ti, k2r, k2i);
    for (int n = 0; n < nst; n++) {
        tr[n] = cr[n] + 0.5 * dt_sub * k2r[n];
        ti[n] = ci[n] + 0.5 * dt_sub * k2i[n];
    }
    mash_elec_rhs(nst, e, vd, tr, ti, k3r, k3i);
    for (int n = 0; n < nst; n++) {
        tr[n] = cr[n] + dt_sub * k3r[n];
        ti[n] = ci[n] + dt_sub * k3i[n];
    }
    mash_elec_rhs(nst, e, vd, tr, ti, k4r, k4i);
    double nrm2 = 0.0;
    for (int n = 0; n < nst; n++) {
        cr[n] += (dt_sub / 6.0) * (k1r[n] + 2.0 * k2r[n] + 2.0 * k3r[n] + k4r[n]);
        ci[n] += (dt_sub / 6.0) * (k1i[n] + 2.0 * k2i[n] + 2.0 * k3i[n] + k4i[n]);
        nrm2 += cr[n] * cr[n] + ci[n] * ci[n];
    }
    if (nrm2 > 1e-24) {
        const double inv = 1.0 / sqrt(nrm2);
        for (int n = 0; n < nst; n++) {
            cr[n] *= inv;
            ci[n] *= inv;
        }
    }
}

void gdft_mash_res_free(gdft_mash_res *res) {
    if (!res)
        return;
    free(res->pop_final), free(res->trans_prob), free(res->refl_prob);
    memset(res, 0, sizeof(*res));
}

int gdft_mash_run(const gdft_mash_cfg *cfg, gdft_na_pes_fn pes_fn, void *pes_ctx, gdft_mash_res *out) {
    GDFT_SPAN_STAGE(_sp_mash, "md", "mash");
    if (!cfg || !pes_fn || !out || cfg->dof <= 0 || cfg->nstates < 2 || cfg->nstates > 16
        || !cfg->mass || !cfg->x0 || !cfg->v0 || cfg->dt <= 0.0)
        return -1;
    memset(out, 0, sizeof(*out));
    const int dof = cfg->dof;
    const int nst = cfg->nstates;
    const int nsteps = cfg->nsteps > 0 ? cfg->nsteps : 100;
    const int nsub = cfg->elec_substeps > 0 ? cfg->elec_substeps : 20;
    const int ntraj = cfg->n_traj > 0 ? cfg->n_traj : 1;
    const int init_st = (cfg->init_state >= 0 && cfg->init_state < nst) ? cfg->init_state : 0;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    (void)nth;
    const double dt = cfg->dt;
    const double dt_sub = dt / (double)nsub;

    out->nstates = nst;
    out->n_traj = ntraj;
    out->pop_final = calloc((size_t)nst, sizeof(double));
    out->trans_prob = calloc((size_t)nst, sizeof(double));
    out->refl_prob = calloc((size_t)nst, sizeof(double));
    if (!out->pop_final || !out->trans_prob || !out->refl_prob) {
        gdft_mash_res_free(out);
        return -1;
    }

    int tot_hops = 0, tot_frust = 0;
    double max_drift_all = 0.0;
    int err_flag = 0;
    const int nthr = nth > 1 ? nth : 1;
    const gdft_mark omk = gdft_arena_mark();
    double *pop_thr = gdft_take_zeros((size_t)(nthr * nst) * sizeof(double));
    double *tr_thr = gdft_take_zeros((size_t)(nthr * nst) * sizeof(double));
    double *rf_thr = gdft_take_zeros((size_t)(nthr * nst) * sizeof(double));

#pragma omp parallel num_threads(nthr) reduction(+ : tot_hops, tot_frust) reduction(max : max_drift_all) if (nthr > 1 && ntraj > 1)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        const gdft_mark pm = gdft_arena_mark();
        double *x = gdft_take((size_t)dof * sizeof(double));
        double *v = gdft_take((size_t)dof * sizeof(double));
        double *e = gdft_take((size_t)nst * sizeof(double));
        double *grad = gdft_take((size_t)(nst * dof) * sizeof(double));
        double *nacv = gdft_take((size_t)(nst * nst * dof) * sizeof(double));
        double *vd = gdft_take((size_t)(nst * nst) * sizeof(double));
        double *loc_pop = pop_thr + (size_t)tid * (size_t)nst;
        double *loc_tr = tr_thr + (size_t)tid * (size_t)nst;
        double *loc_rf = rf_thr + (size_t)tid * (size_t)nst;
        int loc_hops = 0, loc_frust = 0;
        double loc_drift = 0.0;

#pragma omp for schedule(dynamic, 4)
        for (int tr = 0; tr < ntraj; tr++) {
            if (!x || !v || !e || !grad || !nacv || !vd) {
                err_flag = 1;
                continue;
            }
            uint64_t rng = (cfg->seed ? cfg->seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tr + 1) * 0xbf58476d1ce4e5b9ULL);
            if (rng == 0)
                rng = 1;

            /* Sample initial MASH electronic spin-mapping state on the Bloch sphere hemisphere of init_st.
             * For 2 states, importance sampling |S_z| = sqrt(u) gives exact Mannouch-Richardson W_2 = 2|S_z|
             * weighting with unit trajectory weight and minimal variance. */
            double cr[16] = { 0 }, ci[16] = { 0 };
            if (nst == 2) {
                const double u = mash_u01(&rng);
                const double sz_mag = sqrt(u > 1e-12 ? u : 1e-12);
                const double sz = (init_st == 0) ? -sz_mag : sz_mag;
                const double phi = 2.0 * _MD_PI * mash_u01(&rng);
                const double c0 = sqrt(0.5 * (1.0 - sz));
                const double c1 = sqrt(0.5 * (1.0 + sz));
                cr[0] = c0;
                ci[0] = 0.0;
                cr[1] = c1 * cos(phi);
                ci[1] = c1 * sin(phi);
            } else {
                /* Multi-state MASH: sample until |c_{init_st}|^2 is strictly the maximum population. */
                for (int tries = 0; tries < 256; tries++) {
                    double n2 = 0.0;
                    for (int n = 0; n < nst; n++) {
                        const double u1 = mash_u01(&rng) + 1e-15;
                        const double u2 = mash_u01(&rng);
                        const double r = sqrt(-2.0 * log(u1));
                        cr[n] = r * cos(2.0 * _MD_PI * u2);
                        ci[n] = r * sin(2.0 * _MD_PI * u2);
                        n2 += cr[n] * cr[n] + ci[n] * ci[n];
                    }
                    const double inv = 1.0 / sqrt(n2);
                    int best = 0;
                    double bp = -1.0;
                    for (int n = 0; n < nst; n++) {
                        cr[n] *= inv;
                        ci[n] *= inv;
                        const double p = cr[n] * cr[n] + ci[n] * ci[n];
                        if (p > bp) {
                            bp = p;
                            best = n;
                        }
                    }
                    if (best == init_st)
                        break;
                    if (tries == 255) {
                        /* Swap best and init_st to guarantee initial active surface. */
                        const double tr0 = cr[init_st], ti0 = ci[init_st];
                        cr[init_st] = cr[best], ci[init_st] = ci[best];
                        cr[best] = tr0, ci[best] = ti0;
                    }
                }
            }

            memcpy(x, cfg->x0, (size_t)dof * sizeof(double));
            memcpy(v, cfg->v0, (size_t)dof * sizeof(double));
            int act = init_st;
            if (pes_fn(dof, nst, x, e, grad, nacv, pes_ctx) != 0) {
                err_flag = 1;
                continue;
            }
            double ek0 = 0.0;
            for (int i = 0; i < dof; i++)
                ek0 += 0.5 * cfg->mass[i] * v[i] * v[i];
            const double e_init = e[act] + ek0;

            for (int step = 0; step < nsteps; step++) {
                /* Velocity-Verlet half kick + drift on active adiabatic surface. */
                for (int i = 0; i < dof; i++) {
                    v[i] -= 0.5 * dt * grad[act * dof + i] / cfg->mass[i];
                    x[i] += dt * v[i];
                }
                if (pes_fn(dof, nst, x, e, grad, nacv, pes_ctx) != 0) {
                    err_flag = 1;
                    break;
                }
                for (int i = 0; i < dof; i++)
                    v[i] -= 0.5 * dt * grad[act * dof + i] / cfg->mass[i];

                /* Build skew-symmetric non-adiabatic coupling matrix vd[n,m] = v . d_{nm}. */
                for (int n = 0; n < nst; n++) {
                    vd[n * nst + n] = 0.0;
                    for (int m = n + 1; m < nst; m++) {
                        double dot = 0.0;
                        const double *dnm = nacv + (n * nst + m) * dof;
                        for (int i = 0; i < dof; i++)
                            dot += v[i] * dnm[i];
                        vd[n * nst + m] = dot;
                        vd[m * nst + n] = -dot;
                    }
                }
                /* Propagate electronic mapping amplitudes deterministically with RK4 substeps. */
                for (int sub = 0; sub < nsub; sub++)
                    mash_elec_rk4(nst, dt_sub, e, vd, cr, ci);

                /* Deterministic MASH active-state check: a_new = argmax_n |c_n|^2. */
                int a_new = act;
                double p_max = cr[act] * cr[act] + ci[act] * ci[act];
                for (int n = 0; n < nst; n++) {
                    const double pn = cr[n] * cr[n] + ci[n] * ci[n];
                    if (pn > p_max) {
                        p_max = pn;
                        a_new = n;
                    }
                }
                if (a_new != act) {
                    const double *d_ab = nacv + (act * nst + a_new) * dof;
                    double qa = 0.0, qb = 0.0;
                    for (int i = 0; i < dof; i++) {
                        qa += d_ab[i] * d_ab[i] / cfg->mass[i];
                        qb += v[i] * d_ab[i];
                    }
                    const double de = e[a_new] - e[act];
                    const double disc = qb * qb - 2.0 * qa * de;
                    if (qa > 1e-20 && disc >= 0.0) {
                        /* Allowed deterministic MASH hop: exact QCLE momentum rescaling along d_{ab}. */
                        const double sgn = qb >= 0.0 ? 1.0 : -1.0;
                        const double gamma = (-qb + sgn * sqrt(disc)) / qa;
                        for (int i = 0; i < dof; i++)
                            v[i] += gamma * d_ab[i] / cfg->mass[i];
                        act = a_new;
                        loc_hops++;
                    } else if (qa > 1e-20) {
                        /* Frustrated hop: exact reflection of momentum along d_{ab} and amplitude swap. */
                        const double refl = -2.0 * qb / qa;
                        for (int i = 0; i < dof; i++)
                            v[i] += refl * d_ab[i] / cfg->mass[i];
                        const double tr0 = cr[act], ti0 = ci[act];
                        cr[act] = cr[a_new], ci[act] = ci[a_new];
                        cr[a_new] = tr0, ci[a_new] = ti0;
                        loc_frust++;
                    }
                }

                double ek = 0.0;
                for (int i = 0; i < dof; i++)
                    ek += 0.5 * cfg->mass[i] * v[i] * v[i];
                const double drift = fabs((e[act] + ek) - e_init);
                if (drift > loc_drift)
                    loc_drift = drift;
            }

            loc_pop[act] += 1.0;
            if (x[0] > 0.0)
                loc_tr[act] += 1.0;
            else
                loc_rf[act] += 1.0;
        }
        tot_hops += loc_hops;
        tot_frust += loc_frust;
        if (loc_drift > max_drift_all)
            max_drift_all = loc_drift;
        gdft_arena_free(pm);
    }
    for (int t = 0; t < nthr; t++) {
        for (int n = 0; n < nst; n++) {
            out->pop_final[n] += pop_thr[(size_t)t * (size_t)nst + (size_t)n];
            out->trans_prob[n] += tr_thr[(size_t)t * (size_t)nst + (size_t)n];
            out->refl_prob[n] += rf_thr[(size_t)t * (size_t)nst + (size_t)n];
        }
    }
    gdft_arena_free(omk);

    const double inv_n = 1.0 / (double)ntraj;
    for (int n = 0; n < nst; n++) {
        out->pop_final[n] *= inv_n;
        out->trans_prob[n] *= inv_n;
        out->refl_prob[n] *= inv_n;
    }
    out->total_hops = tot_hops;
    out->total_frust = tot_frust;
    out->max_edrift = max_drift_all;
    return err_flag ? -1 : 0;
}

typedef struct {
    const gdft_job *job;
    gdft_scf_state scf_st;
} mash_job_ctx;

static int mash_job_pes(int dof, int nstates, const double *x, double *e, double *grad, double *nacv, void *vctx) {
    const gdft_mark _am = gdft_arena_mark();
    mash_job_ctx *c = (mash_job_ctx *)vctx;
    gdft_job dj = *c->job;
    dj.xyz = (double *)x;
    dj.nstates = nstates > 1 ? nstates - 1 : 1;
    dj.nosymm = 1;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    memset(nacv, 0, (size_t)(nstates * nstates * dof) * sizeof(double));
    gdft_mol m;
    memset(&m, 0, sizeof(m));
    if (gdft_mol_init(&m, &dj) != 0)
        { gdft_arena_free(_am); return -1; }
    const int is_dft = (dj.func != NULL && dj.func->is_dft);
    gdft_grid grid = { 0 };
    if (is_dft)
        gdft_grid_init_job(&grid, &m, &dj, 1, dj.nthreads > 0 ? dj.nthreads : 1);
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res r0 = { 0 };
    r0.grad = grad;
    double mark = 0.0;
    int rc = gdft_scf_run(&w, &dj, &m, is_dft ? &grid : NULL, &c->scf_st, 0, &r0, &mark);
    if (rc == 0 && !r0.scf_unconv)
        rc = gdft_grad_run(&w, &dj, &m, is_dft ? &grid : NULL, &r0, &mark);
    if (rc == 0 && !r0.scf_unconv && dj.smd)
        rc = gdft_smd_cds(&dj, &m, NULL, grad);
    if (rc == 0 && !r0.scf_unconv && dj.disp)
        rc = gdft_disp_d3(&dj, &m, NULL, grad);
    if (rc != 0 || r0.scf_unconv) {
        gdft_wfn_free(&w, &dj);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        gdft_arena_free(_am);
        return -1;
    }
    e[0] = r0.energy;
    for (int s = 1; s < nstates; s++) {
        gdft_job ds = dj;
        ds.root = s;
        gdft_res rs = { 0 };
        rs.energy = r0.energy;
        rs.grad = grad + (size_t)s * (size_t)dof;
        memcpy(rs.grad, grad, (size_t)dof * sizeof(double));
        rs.state_cap = dj.nstates;
        const gdft_mark _sm = gdft_arena_mark();
        rs.states = gdft_take_zeros((size_t)ds.nstates * sizeof(*rs.states));
        if (!rs.states) {
            gdft_arena_free(_sm);
            gdft_wfn_free(&w, &dj);
            if (is_dft)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            gdft_arena_free(_am);
            return -1;
        }
        const int trc = gdft_td_run(&w, &ds, &m, is_dft ? &grid : NULL, !ds.root_tda, &rs);
        e[s] = (trc == 0) ? rs.energy_root : e[0];
        gdft_arena_free(_sm);
        if (trc != 0) {
            gdft_wfn_free(&w, &dj);
            if (is_dft)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            gdft_arena_free(_am);
            return -1;
        }
    }
    gdft_wfn_free(&w, &dj);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    for (int i = 0; i < nstates; i++) {
        for (int j = i + 1; j < nstates; j++) {
            double de_ij = 0.0;
            double *dij = nacv + (i * nstates + j) * dof;
            if (gdft_td_nacv(&dj, i, j, !dj.root_tda, dij, &de_ij) == 0) {
                double *dji = nacv + (j * nstates + i) * dof;
                for (int k = 0; k < dof; k++)
                    dji[k] = -dij[k];
            }
        }
    }
    { gdft_arena_free(_am); return 0; }
}

int gdft_mash_job_run(const gdft_job *job, int nstates, int init_state, int nsteps, double dt,
    const double *v0, gdft_mash_res *out) {
    GDFT_SPAN_STAGE(_sp_mash_job, "md", "mash_job");
    const gdft_mark _am = gdft_arena_mark();
    if (!job || !v0 || !out || job->natm <= 0 || nstates < 2)
        { gdft_arena_free(_am); return -1; }
    const int dof = 3 * job->natm;
    double *mass = gdft_take_zeros(((size_t)dof) * sizeof(double));
    if (!mass)
        { gdft_arena_free(_am); return -1; }
    for (int a = 0; a < job->natm; a++) {
        const double m_amu = gdft_pg_mass(job->z[a]);
        const double ma = (m_amu > 0.0 ? m_amu : 1.0) * _AMU_ME;
        mass[3 * a + 0] = mass[3 * a + 1] = mass[3 * a + 2] = ma;
    }
    gdft_mash_cfg cfg = { .dof = dof, .nstates = nstates, .init_state = init_state, .nsteps = nsteps,
        .elec_substeps = 20, .n_traj = 1, .nthreads = 1, .seed = 42, .dt = dt,
        .mass = mass, .x0 = job->xyz, .v0 = v0 };
    mash_job_ctx ctx = { .job = job, .scf_st = { 0 } };
    const int rc = gdft_mash_run(&cfg, mash_job_pes, &ctx, out);
    free(ctx.scf_st.dm);
    { gdft_arena_free(_am); return rc; }
}

/* Well-Tempered Metadynamics (WT-MetaD, Barducci-Bussi-Parrinello, PRL 100, 020603, 2008). */
void gdft_wtmetad_res_free(gdft_wtmetad_res *res) {
    if (!res)
        return;
    free(res->hill_centers), free(res->hill_heights), free(res->x_final), free(res->v_final);
    memset(res, 0, sizeof(*res));
}

double gdft_wtmetad_eval_fes(const gdft_wtmetad_cfg *cfg, const gdft_wtmetad_res *res, const double *s) {
    if (!cfg || !res || !s || !cfg->hill_sigma || res->n_hills <= 0)
        return 0.0;
    const int ncv = res->n_cv;
    double vbias = 0.0;
    for (int h = 0; h < res->n_hills; h++) {
        double arg = 0.0;
        for (int d = 0; d < ncv; d++) {
            const double ds = (s[d] - res->hill_centers[h * ncv + d]) / cfg->hill_sigma[d];
            arg += 0.5 * ds * ds;
        }
        vbias += res->hill_heights[h] * exp(-arg);
    }
    const double T = cfg->temp_k > 1e-6 ? cfg->temp_k : 300.0;
    const double dT = cfg->delta_t_k > 1e-6 ? cfg->delta_t_k : 1200.0;
    return -((T + dT) / dT) * vbias;
}

int gdft_wtmetad_run(const gdft_wtmetad_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    gdft_cv_fn cv_fn, void *cv_ctx, gdft_wtmetad_res *out) {
    GDFT_SPAN_STAGE(_sp_wtmetad, "md", "wtmetad");
    if (!cfg || !pes_fn || !cv_fn || !out || cfg->dof <= 0 || cfg->n_cv <= 0 || cfg->n_cv > 4
        || !cfg->mass || !cfg->x0 || !cfg->hill_sigma || cfg->dt <= 0.0)
        return -1;
    memset(out, 0, sizeof(*out));
    const int dof = cfg->dof;
    const int ncv = cfg->n_cv;
    const int nsteps = cfg->nsteps > 0 ? cfg->nsteps : 200;
    const int stride = cfg->deposit_stride > 0 ? cfg->deposit_stride : 20;
    const int max_hills = nsteps / stride + 2;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    (void)nth;
    const double dt = cfg->dt;
    const double kbt = _KB_HA * (cfg->temp_k > 1e-6 ? cfg->temp_k : 300.0);
    const double kb_dt = _KB_HA * (cfg->delta_t_k > 1e-6 ? cfg->delta_t_k : 1200.0);
    const double gamma_l = cfg->gamma_langevin > 0.0 ? cfg->gamma_langevin : 0.01;
    const double c_lan = exp(-gamma_l * dt);
    const double s_lan = sqrt(1.0 - c_lan * c_lan);

    out->n_cv = ncv;
    out->hill_centers = calloc((size_t)(max_hills * ncv), sizeof(double));
    out->hill_heights = calloc((size_t)max_hills, sizeof(double));
    out->x_final = calloc((size_t)dof, sizeof(double));
    out->v_final = calloc((size_t)dof, sizeof(double));
    const gdft_mark am = gdft_arena_mark();
    double *grad = gdft_take((size_t)dof * sizeof(double));
    double *ds_dx = gdft_take((size_t)(ncv * dof) * sizeof(double));
    if (!out->hill_centers || !out->hill_heights || !out->x_final || !out->v_final || !grad || !ds_dx) {
        gdft_arena_free(am);
        gdft_wtmetad_res_free(out);
        return -1;
    }

    uint64_t rng = cfg->seed ? cfg->seed : 0x517cc1b727220a95ULL;
    memcpy(out->x_final, cfg->x0, (size_t)dof * sizeof(double));
    if (cfg->v0) {
        memcpy(out->v_final, cfg->v0, (size_t)dof * sizeof(double));
    } else {
        for (int i = 0; i < dof; i++) {
            const double u1 = mash_u01(&rng) + 1e-15;
            const double u2 = mash_u01(&rng);
            out->v_final[i] = sqrt(kbt / cfg->mass[i]) * sqrt(-2.0 * log(u1)) * cos(2.0 * _MD_PI * u2);
        }
    }

    double *x = out->x_final;
    double *v = out->v_final;
    double s[4] = { 0 }, dv_ds[4] = { 0 };
    int nhills = 0;
    double e_pot = 0.0, vbias = 0.0;

    if (pes_fn(dof, x, &e_pot, grad, pes_ctx) != 0) {
        gdft_arena_free(am);
        gdft_wtmetad_res_free(out);
        return -1;
    }

    for (int step = 0; step < nsteps; step++) {
        /* Compute current CV values s(x) and Jacobian ds/dx. */
        cv_fn(dof, ncv, x, s, ds_dx, cv_ctx);

        /* Evaluate accumulated Gaussian bias potential V_bias(s) and dV_bias/ds in parallel. */
        vbias = 0.0;
        for (int d = 0; d < ncv; d++)
            dv_ds[d] = 0.0;
        if (nhills > 0) {
            double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : vbias, g0, g1, g2, g3) num_threads(nth) if (nth > 1 && nhills > 32)
            for (int h = 0; h < nhills; h++) {
                double arg = 0.0, ds_s[4] = { 0 };
                for (int d = 0; d < ncv; d++) {
                    const double inv_s = 1.0 / cfg->hill_sigma[d];
                    const double diff = (s[d] - out->hill_centers[h * ncv + d]) * inv_s;
                    ds_s[d] = diff * inv_s;
                    arg += 0.5 * diff * diff;
                }
                const double gh = out->hill_heights[h] * exp(-arg);
                vbias += gh;
                if (ncv > 0)
                    g0 += -gh * ds_s[0];
                if (ncv > 1)
                    g1 += -gh * ds_s[1];
                if (ncv > 2)
                    g2 += -gh * ds_s[2];
                if (ncv > 3)
                    g3 += -gh * ds_s[3];
            }
            dv_ds[0] = g0;
            if (ncv > 1)
                dv_ds[1] = g1;
            if (ncv > 2)
                dv_ds[2] = g2;
            if (ncv > 3)
                dv_ds[3] = g3;
        }

        /* Deposit a new Well-Tempered Gaussian hill every deposit_stride steps. */
        if (step > 0 && (step % stride == 0) && nhills < max_hills) {
            const double w_k = cfg->hill_h0 * exp(-vbias / kb_dt);
            for (int d = 0; d < ncv; d++)
                out->hill_centers[nhills * ncv + d] = s[d];
            out->hill_heights[nhills] = w_k;
            nhills++;
        }

        /* Add bias gradient dV_bias/dx = sum_d (dV_bias/ds_d) * (ds_d/dx) and step BAOAB Langevin MD. */
        for (int i = 0; i < dof; i++) {
            double gtot = grad[i];
            for (int d = 0; d < ncv; d++)
                gtot += dv_ds[d] * ds_dx[d * dof + i];
            v[i] -= 0.5 * dt * gtot / cfg->mass[i];
            x[i] += 0.5 * dt * v[i];
            const double u1 = mash_u01(&rng) + 1e-15;
            const double u2 = mash_u01(&rng);
            const double rnd = sqrt(-2.0 * log(u1)) * cos(2.0 * _MD_PI * u2);
            v[i] = c_lan * v[i] + s_lan * sqrt(kbt / cfg->mass[i]) * rnd;
            x[i] += 0.5 * dt * v[i];
        }
        if (pes_fn(dof, x, &e_pot, grad, pes_ctx) != 0) {
            gdft_arena_free(am);
            gdft_wtmetad_res_free(out);
            return -1;
        }
        cv_fn(dof, ncv, x, s, ds_dx, cv_ctx);
        for (int i = 0; i < dof; i++) {
            double gtot = grad[i];
            for (int d = 0; d < ncv; d++)
                gtot += dv_ds[d] * ds_dx[d * dof + i];
            v[i] -= 0.5 * dt * gtot / cfg->mass[i];
        }
    }

    out->n_hills = nhills;
    out->e_bias_final = vbias;
    gdft_arena_free(am);
    return 0;
}


/* Ring-Polymer Contraction (RPC) & Banded O(P) Instanton: Ab Initio Ring-Polymer Contraction (RPC) for RPMD
 * RESPA + XL-BOMD + Gap-Gated Delta-ML: RESPA + XL-BOMD + Gap-Gated Delta-ML for MASH / AIMS
 * References: Markland & Manolopoulos JCP 129, 024105 (2008); Marsalek & Markland JCP 144, 054112 (2016);
 * Tuckerman et al. JCP 97, 1990 (1992); Niklasson PRL 100, 123004 (2008); Mannouch & Richardson JCP 158, 104111 (2023). */
#include "../../../include/gdft/gdft_mat.h"

static const double _RPC_PI = 3.14159265358979323846;

static void rpc_nm_matrix(int P, double *C) {
    /* Exact orthogonal ring-polymer normal-mode transform C[k, j] (P x P) */
    const double inv_sqP = 1.0 / sqrt((double)P);
    const double sq2_P = sqrt(2.0 / (double)P);
    for (int j = 0; j < P; j++) C[0 * P + j] = inv_sqP;
    for (int k = 1; k < P; k++) {
        if (k <= (P - 1) / 2) {
            for (int j = 0; j < P; j++)
                C[k * P + j] = sq2_P * cos(2.0 * _RPC_PI * (double)k * (double)j / (double)P);
        } else if (P % 2 == 0 && k == P / 2) {
            for (int j = 0; j < P; j++)
                C[k * P + j] = ((j % 2 == 0) ? 1.0 : -1.0) * inv_sqP;
        } else {
            const int m = P - k;
            for (int j = 0; j < P; j++)
                C[k * P + j] = sq2_P * sin(2.0 * _RPC_PI * (double)m * (double)j / (double)P);
        }
    }
}

int gdft_rpc_init(gdft_rpc_ctx *rpc, int natm, int n_beads, int n_contract, double beta_au,
    const double *q_init) {
    if (!rpc || natm < 1 || n_beads < 1 || n_contract < 1 || n_contract > n_beads) return -1;
    memset(rpc, 0, sizeof(*rpc));
    rpc->natm = natm;
    rpc->n_beads = n_beads;
    rpc->n_contract = n_contract;
    rpc->beta_au = (beta_au > 0.0) ? beta_au : 1052.58;
    const size_t dof = (size_t)(3 * natm);
    rpc->t_mat = (double *)calloc((size_t)(n_contract * n_beads), sizeof(double));
    rpc->q_beads = (double *)calloc((size_t)n_beads * dof, sizeof(double));
    rpc->p_beads = (double *)calloc((size_t)n_beads * dof, sizeof(double));
    if (!rpc->t_mat || !rpc->q_beads || !rpc->p_beads) {
        gdft_rpc_free(rpc);
        return -1;
    }
    if (q_init) memcpy(rpc->q_beads, q_init, (size_t)n_beads * dof * sizeof(double));

    /* Build exact normal-mode contraction matrix T_{P' <- P} = sqrt(P'/P) * C_{P'}^T * [I_{P'}, 0] * C_P */
    const gdft_mark am = gdft_arena_mark();
    double *cp = gdft_take((size_t)(n_beads * n_beads) * sizeof(double));
    double *cp2 = gdft_take((size_t)(n_contract * n_contract) * sizeof(double));
    rpc_nm_matrix(n_beads, cp);
    rpc_nm_matrix(n_contract, cp2);
    const double scl = sqrt((double)n_contract / (double)n_beads);
    for (int j = 0; j < n_contract; j++) {
        for (int k = 0; k < n_beads; k++) {
            double s = 0.0;
            /* Retain lowest n_contract normal modes: 0, 1..floor((P'-1)/2), and symmetric sin modes */
            for (int m = 0; m < n_contract; m++) {
                int m_full = m;
                if (m > n_contract / 2) m_full = n_beads - (n_contract - m);
                s += cp2[m * n_contract + j] * cp[m_full * n_beads + k];
            }
            rpc->t_mat[j * n_beads + k] = scl * s;
        }
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_rpc_free(gdft_rpc_ctx *rpc) {
    if (!rpc) return;
    free(rpc->t_mat); free(rpc->q_beads); free(rpc->p_beads);
    memset(rpc, 0, sizeof(*rpc));
}

int gdft_rpc_force_eval(gdft_rpc_pes_fn dft_fn, void *dft_ctx, gdft_rpc_pes_fn ref_fn, void *ref_ctx,
    const gdft_rpc_ctx *rpc, int nthreads, double *f_beads_out, double *e_tot_out) {
    if (!dft_fn || !ref_fn || !rpc || !f_beads_out || !e_tot_out) return -1;
    const int P = rpc->n_beads;
    const int Pp = rpc->n_contract;
    const int dof = 3 * rpc->natm;
    const int nth = (nthreads > 1) ? nthreads : 1;
    (void)nth;
    const gdft_mark am = gdft_arena_mark();

    /* Evaluate fast reference potential on all P beads in parallel */
    double *e_ref_p = gdft_take_zeros((size_t)P * sizeof(double));
    double *g_ref_p = gdft_take_zeros((size_t)P * (size_t)dof * sizeof(double));
    _Atomic int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int k = 0; k < P; k++) {
        if (ref_fn(rpc->natm, rpc->q_beads + (size_t)k * dof, &e_ref_p[k], g_ref_p + (size_t)k * dof, ref_ctx) != 0)
            atomic_store_explicit(&err, 1, memory_order_relaxed);
    }
    if (err) { gdft_arena_free(am); return -1; }

    /* Contract ring-polymer beads q'_j = sum_k T_{j,k} q_k onto P' << P beads */
    double *q_c = gdft_take_zeros((size_t)Pp * (size_t)dof * sizeof(double));
    for (int j = 0; j < Pp; j++) {
        for (int k = 0; k < P; k++) {
            const double tjk = rpc->t_mat[j * P + k];
            const double *qk = rpc->q_beads + (size_t)k * dof;
            double *qj = q_c + (size_t)j * dof;
            for (int c = 0; c < dof; c++) qj[c] += tjk * qk[c];
        }
    }

    /* Evaluate exact DFT - ref difference strictly on P' contracted beads (P/P' speedup!) */
    double *de_c = gdft_take_zeros((size_t)Pp * sizeof(double));
    double *dg_c = gdft_take_zeros((size_t)Pp * (size_t)dof * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int j = 0; j < Pp; j++) {
        const gdft_mark tm = gdft_arena_mark();
        double e_d = 0.0, e_r = 0.0;
        double *g_d = gdft_take((size_t)dof * sizeof(double));
        double *g_r = gdft_take((size_t)dof * sizeof(double));
        const double *qj = q_c + (size_t)j * dof;
        if (dft_fn(rpc->natm, qj, &e_d, g_d, dft_ctx) != 0 || ref_fn(rpc->natm, qj, &e_r, g_r, ref_ctx) != 0) {
            atomic_store_explicit(&err, 1, memory_order_relaxed);
        } else {
            de_c[j] = e_d - e_r;
            double *dgj = dg_c + (size_t)j * dof;
            for (int c = 0; c < dof; c++) dgj[c] = g_d[c] - g_r[c];
        }
        gdft_arena_free(tm);
    }
    if (err) { gdft_arena_free(am); return -1; }

    /* Project forces back to all P beads: F_k = -g_ref(q_k) - (P/P') sum_j T_{j,k} dg_c(q'_j) */
    const double ratio = (double)P / (double)Pp;
    double e_tot = 0.0;
    for (int k = 0; k < P; k++) e_tot += e_ref_p[k];
    for (int j = 0; j < Pp; j++) e_tot += ratio * de_c[j];
    *e_tot_out = e_tot / (double)P;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (P > 1 && nth > 1)
#endif
    for (int k = 0; k < P; k++) {
        double *fk = f_beads_out + (size_t)k * dof;
        const double *grk = g_ref_p + (size_t)k * dof;
        for (int c = 0; c < dof; c++) fk[c] = -grk[c];
        for (int j = 0; j < Pp; j++) {
            const double wt = -ratio * rpc->t_mat[j * P + k];
            const double *dgj = dg_c + (size_t)j * dof;
            for (int c = 0; c < dof; c++) fk[c] += wt * dgj[c];
        }
    }

    gdft_arena_free(am);
    return 0;
}

int gdft_mash_respa_init(gdft_mash_respa_ctx *ctx, int dof, int n_states, int init_state,
    int n_respa, double dt_inner_au, const double *mass_au, int xl_dim) {
    if (!ctx || dof < 1 || n_states < 1 || !mass_au) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->dof = dof;
    ctx->n_states = n_states;
    ctx->active_state = (init_state >= 0 && init_state < n_states) ? init_state : 0;
    ctx->n_respa = (n_respa > 0) ? n_respa : 8;
    ctx->dt_inner_au = (dt_inner_au > 0.0) ? dt_inner_au : 10.335;
    ctx->gap_qm_thresh = 0.005512; /* 0.15 eV in Ha */
    ctx->sigma_ml_thresh = 0.001;
    ctx->mass_au = mass_au;
    ctx->xl_dim = (xl_dim > 0) ? xl_dim : dof;
    ctx->c_re = (double *)calloc((size_t)n_states, sizeof(double));
    ctx->c_im = (double *)calloc((size_t)n_states, sizeof(double));
    ctx->p_aux_xl = (double *)calloc((size_t)ctx->xl_dim, sizeof(double));
    if (!ctx->c_re || !ctx->c_im || !ctx->p_aux_xl) {
        gdft_mash_respa_free(ctx);
        return -1;
    }
    ctx->c_re[ctx->active_state] = 1.0;
    return 0;
}

void gdft_mash_respa_free(gdft_mash_respa_ctx *ctx) {
    if (!ctx) return;
    free(ctx->c_re); free(ctx->c_im); free(ctx->p_aux_xl);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_mash_respa_step(gdft_na_pes_fn qm_fn, void *qm_ctx, gdft_na_pes_fn ref_fn, void *ref_ctx,
    gdft_mash_respa_ctx *ctx, double *xyz, double *vel, double *e_tot_out) {
    if (!qm_fn || !ref_fn || !ctx || !xyz || !vel) return -1;
    const int dof = ctx->dof;
    const int nst = ctx->n_states;
    const int nr = ctx->n_respa;
    const double dt = ctx->dt_inner_au;
    const double dt_out = dt * (double)nr;
    const gdft_mark am = gdft_arena_mark();

    double *e_qm = gdft_take((size_t)nst * sizeof(double));
    double *g_qm = gdft_take((size_t)(nst * dof) * sizeof(double));
    double *nac_qm = gdft_take((size_t)(nst * nst * dof) * sizeof(double));
    double *e_ref = gdft_take((size_t)nst * sizeof(double));
    double *g_ref = gdft_take((size_t)(nst * dof) * sizeof(double));
    double *nac_ref = gdft_take((size_t)(nst * nst * dof) * sizeof(double));
    if (!e_qm || !g_qm || !nac_qm || !e_ref || !g_ref || !nac_ref) {
        gdft_arena_free(am);
        return -1;
    }

    /* Outer RESPA half-kick: slow residual force dF = -(g_qm - g_ref) */
    if (qm_fn(dof, nst, xyz, e_qm, g_qm, nac_qm, qm_ctx) != 0) { gdft_arena_free(am); return -1; }
    if (ref_fn(dof, nst, xyz, e_ref, g_ref, nac_ref, ref_ctx) != 0) { gdft_arena_free(am); return -1; }
    ctx->qm_eval_count++;
    ctx->surr_eval_count++;

    const int s0 = ctx->active_state;
    for (int i = 0; i < dof; i++) {
        const double df_direct = -(g_qm[s0 * dof + i] - g_ref[s0 * dof + i]);
        vel[i] += 0.5 * dt_out * df_direct / ctx->mass_au[i];
    }

    /* n_respa fast inner Verlet + unitary MASH electronic steps (gap-gated exact QM near CI!) */
    for (int sub = 0; sub < nr; sub++) {
        const int sa = ctx->active_state;
        /* Check minimum energy gap for conical-intersection exact QM gate */
        double min_gap = 1e30;
        for (int j = 0; j < nst; j++) {
            if (j != sa) {
                const double g = fabs(e_ref[j] - e_ref[sa]);
                if (g < min_gap) min_gap = g;
            }
        }
        const int use_exact = (min_gap < ctx->gap_qm_thresh) ? 1 : 0;
        const double *g_use = use_exact ? g_qm : g_ref;
        const double *e_use = use_exact ? e_qm : e_ref;
        const double *nac_use = use_exact ? nac_qm : nac_ref;

        for (int i = 0; i < dof; i++) {
            vel[i] -= 0.5 * dt * g_use[sa * dof + i] / ctx->mass_au[i];
            xyz[i] += dt * vel[i];
        }
        if (ref_fn(dof, nst, xyz, e_ref, g_ref, nac_ref, ref_ctx) != 0) { gdft_arena_free(am); return -1; }
        ctx->surr_eval_count++;
        if (use_exact) {
            if (qm_fn(dof, nst, xyz, e_qm, g_qm, nac_qm, qm_ctx) != 0) { gdft_arena_free(am); return -1; }
            ctx->qm_eval_count++;
            g_use = g_qm; e_use = e_qm; nac_use = nac_qm;
        } else {
            g_use = g_ref; e_use = e_ref; nac_use = nac_ref;
        }

        /* Unitary electronic amplitude propagation (Crank-Nicolson / Cayley step preserving |c|^2 = 1) */
        double *cr_new = gdft_take((size_t)nst * sizeof(double));
        double *ci_new = gdft_take((size_t)nst * sizeof(double));
        double nrm2 = 0.0;
        for (int a = 0; a < nst; a++) {
            const double ph = -e_use[a] * dt;
            const double cp = cos(ph), sp = sin(ph);
            double nr_a = cp * ctx->c_re[a] - sp * ctx->c_im[a];
            double ni_a = sp * ctx->c_re[a] + cp * ctx->c_im[a];
            for (int b = 0; b < nst; b++) {
                if (b == a) continue;
                double vd = 0.0;
                for (int i = 0; i < dof; i++) vd += vel[i] * nac_use[(a * nst + b) * dof + i];
                nr_a -= dt * vd * ctx->c_re[b];
                ni_a -= dt * vd * ctx->c_im[b];
            }
            cr_new[a] = nr_a;
            ci_new[a] = ni_a;
            nrm2 += nr_a * nr_a + ni_a * ni_a;
        }
        const double inv_n = (nrm2 > 1e-18) ? (1.0 / sqrt(nrm2)) : 1.0;
        int best_s = sa;
        double best_p = -1.0;
        for (int a = 0; a < nst; a++) {
            ctx->c_re[a] = cr_new[a] * inv_n;
            ctx->c_im[a] = ci_new[a] * inv_n;
            const double pa = ctx->c_re[a] * ctx->c_re[a] + ctx->c_im[a] * ctx->c_im[a];
            if (pa > best_p) { best_p = pa; best_s = a; }
        }
        if (best_s != ctx->active_state) {
            ctx->active_state = best_s;
            ctx->n_hops++;
        }
        const int sb = ctx->active_state;
        for (int i = 0; i < dof; i++)
            vel[i] -= 0.5 * dt * g_use[sb * dof + i] / ctx->mass_au[i];
    }

    /* Closing outer RESPA half-kick */
    if (qm_fn(dof, nst, xyz, e_qm, g_qm, nac_qm, qm_ctx) != 0) { gdft_arena_free(am); return -1; }
    ctx->qm_eval_count++;
    const int sf = ctx->active_state;
    for (int i = 0; i < dof; i++) {
        const double df_direct = -(g_qm[sf * dof + i] - g_ref[sf * dof + i]);
        vel[i] += 0.5 * dt_out * df_direct / ctx->mass_au[i];
    }
    /* XL-BOMD auxiliary state update */
    const int xd = (ctx->xl_dim < dof) ? ctx->xl_dim : dof;
    for (int i = 0; i < xd; i++) ctx->p_aux_xl[i] = 2.0 * xyz[i] - ctx->p_aux_xl[i];

    if (e_tot_out) {
        double ke = 0.0;
        for (int i = 0; i < dof; i++) ke += 0.5 * ctx->mass_au[i] * vel[i] * vel[i];
        *e_tot_out = ke + e_qm[sf];
    }
    gdft_arena_free(am);
    return 0;
}
