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
#include <stdlib.h>

enum { _FIELD_FD_NAXIS = 3 };
static const double _FIELD_FD_STEP = 1e-4; /* default field step in a.u., Gaussian Step N=1 */
static const double _FIELD_FD_MIN = 1e-8; /* field floor: dipole differences below this are SCF noise */
static const double _FIELD_FD_DEF_SCF_ERR = 1e-6;
static const double _FIELD_FD_MIN_SCF_ERR = 1e-10;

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
static int field_dipole(const gdft_job *job, gdft_scf_state *scf_st, int axis, double f, double *mu) {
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
    if (dj.scf_err <= 0.0) {
        const double fd_tol = fabs(f) * fabs(f);
        dj.scf_err = fd_tol < _FIELD_FD_DEF_SCF_ERR
            ? (fd_tol > _FIELD_FD_MIN_SCF_ERR ? fd_tol : _FIELD_FD_MIN_SCF_ERR)
            : _FIELD_FD_DEF_SCF_ERR;
    }
    const int cap = 64 * natm + 16;
    const gdft_mark mk = gdft_arena_mark();
    gdft_prop prop = { 0 };
    prop.cap = cap;
    prop.eps = gdft_take((size_t)cap * sizeof(double));
    prop.irr = gdft_take((size_t)cap * sizeof(int));
    prop.guess = gdft_take((size_t)cap * sizeof(int));
    prop.cond = gdft_take((size_t)natm * (size_t)natm * sizeof(double));
    prop.eps_b = gdft_take((size_t)cap * sizeof(double));
    prop.irr_b = gdft_take((size_t)cap * sizeof(int));
    prop.guess_b = gdft_take((size_t)cap * sizeof(int));
    prop.spin = gdft_take((size_t)natm * (size_t)natm * sizeof(double));
    if (!prop.eps || !prop.irr || !prop.guess || !prop.cond || !prop.eps_b || !prop.irr_b || !prop.guess_b
        || !prop.spin) {
        gdft_arena_free(mk);
        return -1;
    }
    gdft_res res = { 0 };
    res.prop = &prop;
    const int st = gdft_job_run(&dj, GDFT_SP, scf_st, &res);
    const int ok = st == 0 && !res.scf_unconv;
    if (ok)
        for (int i = 0; i < _FIELD_FD_NAXIS; i++)
            mu[i] = (double)prop.mom[i];
    gdft_arena_free(mk);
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
    gdft_scf_state scf_st = { 0 };
    int rc = 0;
    for (int j = 0; j < _FIELD_FD_NAXIS; j++) {
        double mu_p[3] = { 0.0, 0.0, 0.0 }, mu_m[3] = { 0.0, 0.0, 0.0 }, col[3] = { 0.0, 0.0, 0.0 };
        if (field_dipole(job, &scf_st, j, f, mu_p) || field_dipole(job, &scf_st, j, -f, mu_m)) {
            rc = -1;
            break;
        }
        gdft_field_fd_diff(mu_p, mu_m, f, col);
        for (int i = 0; i < _FIELD_FD_NAXIS; i++)
            alpha[3 * i + j] = col[i];
    }
    free(scf_st.dm);
    return rc;
}

