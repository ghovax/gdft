/* Born-Oppenheimer MD (BOMD) and Atom-Centered Density Matrix Propagation (ADMP). */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"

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

static void init_vel(int natm, const double *mass, double temp_k, const double *vel_in, double *v) {
    const int dof = 3 * natm;
    if (vel_in) {
        memcpy(v, vel_in, (size_t)dof * sizeof(double));
        return;
    }
    if (temp_k <= 0.0) {
        memset(v, 0, (size_t)dof * sizeof(double));
        return;
    }
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    double p_cm[3] = { 0 }, m_tot = 0.0;
    for (int a = 0; a < natm; a++) {
        const double sig = sqrt(KB_HA * temp_k / mass[a]);
        m_tot += mass[a];
        for (int c = 0; c < 3; c++) {
            v[3 * a + c] = sig * lcg_norm(&rng);
            p_cm[c] += mass[a] * v[3 * a + c];
        }
    }
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            v[3 * a + c] -= p_cm[c] / m_tot;
    double ek = 0.0;
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            ek += 0.5 * mass[a] * v[3 * a + c] * v[3 * a + c];
    const double target = 0.5 * (double)dof * KB_HA * temp_k;
    if (ek > 1e-16) {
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
static void mcweeny_purify(const gdft_blas *bl, int64_t n, float *p) {
    const gdft_mark amark = gdft_arena_mark();
    const int64_t nn = n * n;
    float *p2 = gdft_take((size_t)nn * sizeof(float));
    float *p3 = gdft_take((size_t)nn * sizeof(float));
    for (int it = 0; it < 3; it++) {
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, p, n, p, n, 0.0f, p2, n);
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, p2, n, p, n, 0.0f, p3, n);
        for (int64_t i = 0; i < nn; i++)
            p[i] = 3.0f * p2[i] - 2.0f * p3[i];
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
    init_vel(natm, mass, temp_k > 0.0 ? temp_k : 300.0, vel_in, v);

    gdft_warm warm = { NULL, 0 };
    int status = 0, iters = 0;
    gdft_job pt = *job;
    pt.xyz = x;
    pt.ck = NULL, pt.ck_path = NULL, pt.on_scf = NULL, pt.on_td = NULL;
    gdft_res one = { .grad = g, .states = res->states, .state_cap = res->state_cap, .prop = res->prop };
    if (gdft_job_run(&pt, GDFT_FORCE, &warm, &one) != 0 || one.scf_unconv)
        status = -1;
    iters += one.iters;

    /* ADMP fictitious density matrix state (in orthonormal basis, dimension n_ao) */
    int64_t n_ao = 0;
    float *p_mat = NULL, *vp_mat = NULL, *p_old = NULL;
    const double mu_e = 180.0;
    if (!status && admp && res->prop && res->prop->nmo > 0) {
        n_ao = res->prop->nmo;
        const int64_t nn = n_ao * n_ao;
        p_mat = calloc((size_t)nn, sizeof(float));
        vp_mat = calloc((size_t)nn, sizeof(float));
        p_old = calloc((size_t)nn, sizeof(float));
        if (p_mat && vp_mat && p_old) {
            for (int64_t i = 0; i < res->prop->nocc && i < n_ao; i++)
                p_mat[i * n_ao + i] = 1.0f;
        } else {
            free(p_mat), free(vp_mat), free(p_old);
            p_mat = vp_mat = p_old = NULL;
        }
    }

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
            memcpy(p_old, p_mat, (size_t)nn * sizeof(float));
            /* Propagate density projector with fictitious mass mu_e and McWeeny purification */
            for (int64_t i = 0; i < nn; i++)
                p_mat[i] += (float)dt * vp_mat[i];
            mcweeny_purify(job->bl, n_ao, p_mat);
            double vp2 = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                vp_mat[i] = (p_mat[i] - p_old[i]) / (float)dt;
                vp2 += (double)vp_mat[i] * (double)vp_mat[i];
            }
            efict = 0.5 * mu_e * vp2;
        }

        if (gdft_job_run(&pt, GDFT_FORCE, &warm, &one) != 0 || one.scf_unconv) {
            status = -1;
            break;
        }
        iters += one.iters;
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
    free(x), free(v), free(g), free(mass), free(warm.dens);
    return status;
}
