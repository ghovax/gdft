/* Numerical electric-field static polarizabilities by central finite differences of the dipole moment.
 *
 * Gaussian Polar Step=N sets the electric-field step to 0.0001N a.u. for numerical differentiation; the engine's
 * analytic CPHF path never engages such a step, so this driver is its only reader (staged gdft_job.polar_step,
 * 0/unset keeps _FIELD_FD_STEP). Each displaced point reuses the existing static-field application in scf.c
 * (F.r in the core Hamiltonian plus the -Z(F.R) nuclear term, with the field term in the grad.c gradient) and
 * reads the total dipole from gdft_prop.mom, adding no new physics. The analytic default path is untouched:
 * nothing dispatches to this driver yet (route stays loud until the pins pass), and existing tests never call it. */
#include "../priv.h"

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
    prop.eps = malloc((size_t)cap * sizeof(float));
    prop.irr = malloc((size_t)cap * sizeof(int));
    prop.guess = malloc((size_t)cap * sizeof(int));
    prop.cond = malloc((size_t)natm * (size_t)natm * sizeof(float));
    prop.eps_b = malloc((size_t)cap * sizeof(float));
    prop.irr_b = malloc((size_t)cap * sizeof(int));
    prop.guess_b = malloc((size_t)cap * sizeof(int));
    prop.spin = malloc((size_t)natm * (size_t)natm * sizeof(float));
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

int gdft_field_fd_richardson(const gdft_job *job, double field, double *alpha, double *err) {
    if (!job || !alpha || !err)
        return -1;
    const double f = field_step(job, field);
    if (f < _FIELD_FD_MIN)
        return -1;
    double a1[9] = { 0.0 }, a2[9] = { 0.0 };
    if (gdft_field_fd_run(job, f, a1) || gdft_field_fd_run(job, 0.5 * f, a2))
        return -1;
    /* Richardson extrapolation for an O(f^2) central difference: err is the |a(f)-a(f/2)|/3 estimate */
    for (int k = 0; k < 9; k++) {
        alpha[k] = a2[k] + (a2[k] - a1[k]) / 3.0;
        err[k] = fabs(a2[k] - a1[k]) / 3.0;
    }
    return 0;
}
