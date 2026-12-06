/* COSMO-RS (Conductor-like Screening Model for Real Solvents) statistical thermodynamics.
 * Extracts sigma-profile p(sigma) from ddCOSMO screening charges, solves self-consistent
 * sigma-potential mu_S(sigma), and computes Delta G_solv, log P (octanol/water), and pKa.
 * Reference: A. Klamt, J. Phys. Chem. 99, 2224 (1995). */
#include "../priv.h"
#include "gdft/gdft_api.h"
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _CRS_R_KCAL = 1.987204259e-3; /* kcal / (mol * K) */
static const double _CRS_KCAL_HA = 627.5094740631;
static const double _CRS_BOHR_ANG = 0.529177210903;
static const double _CRS_PI = 3.14159265358979323846;

/* COSMO-RS universal parameters (Klamt 1998, converted to kcal/mol and A^2) */
static const double _CRS_ALPHA_P = 5950.0; /* electrostatic misfit prefactor kcal/mol * A^4 / e^2 */
static const double _CRS_C_HB = 36700.0; /* H-bond interaction prefactor kcal/mol * A^4 / e^2 */
static const double _CRS_SIG_HB = 0.0084; /* H-bond threshold e / A^2 */
static const double _CRS_A_EFF = 7.5; /* effective contact segment area A^2 */

static inline double crs_e_int(double s1, double s2) {
    const double e_misfit = 0.5 * _CRS_ALPHA_P * (s1 + s2) * (s1 + s2);
    const double s_acc = (s1 > s2) ? s1 : s2;
    const double s_don = (s1 < s2) ? s1 : s2;
    double e_hb = 0.0;
    if (s_acc > _CRS_SIG_HB && s_don < -_CRS_SIG_HB)
        e_hb = _CRS_C_HB * (s_acc - _CRS_SIG_HB) * (s_don + _CRS_SIG_HB); /* negative (attractive) */
    return e_misfit + e_hb;
}

/* Built-in reference solvent normalized sigma-profiles p_S(sigma) on [-0.03, +0.03] e/A^2. */
static void crs_solvent_profile(int solv_id, int nbins, const double *sig_grid, double *p_solv) {
    double sum = 0.0;
    for (int i = 0; i < nbins; i++) {
        const double s = sig_grid[i];
        double val = 0.0;
        if (solv_id == 0) {
            /* Water: symmetric strong H-bond donor (-0.016) + acceptor (+0.016) peaks */
            val = 0.45 * exp(-0.5 * pow((s + 0.0155) / 0.0038, 2.0))
                + 0.45 * exp(-0.5 * pow((s - 0.0155) / 0.0038, 2.0))
                + 0.10 * exp(-0.5 * pow(s / 0.005, 2.0));
        } else if (solv_id == 1) {
            /* 1-Octanol: large nonpolar alkane peak (0.0) + small OH donor/acceptor shoulders */
            val = 0.78 * exp(-0.5 * pow(s / 0.0035, 2.0))
                + 0.11 * exp(-0.5 * pow((s + 0.014) / 0.0035, 2.0))
                + 0.11 * exp(-0.5 * pow((s - 0.015) / 0.0035, 2.0));
        } else {
            /* Nonpolar alkane (hexane/cyclohexane) */
            val = exp(-0.5 * pow(s / 0.0032, 2.0));
        }
        p_solv[i] = val;
        sum += val;
    }
    if (sum > 0.0)
        for (int i = 0; i < nbins; i++) p_solv[i] /= sum;
}

/* Solve self-consistent COSMO-RS sigma-potential mu_S(sigma) in kcal/mol per effective segment. */
static int crs_solve_mu(int nbins, const double *sig_grid, const double *p_solv, double temp_k,
    int nthr, double *mu_out) {
    const double rt = _CRS_R_KCAL * temp_k;
    const gdft_mark am = gdft_arena_mark();
    double *mu_new = gdft_take((size_t)nbins * sizeof(double));
    double *e_mat = gdft_take((size_t)(nbins * nbins) * sizeof(double));
    const int nt = nthr > 0 ? nthr : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int i = 0; i < nbins; i++)
        for (int j = 0; j < nbins; j++)
            e_mat[i * nbins + j] = _CRS_A_EFF * crs_e_int(sig_grid[i], sig_grid[j]);

    memset(mu_out, 0, (size_t)nbins * sizeof(double));
    for (int it = 0; it < 500; it++) {
        double max_diff = 0.0;
        for (int i = 0; i < nbins; i++) {
            /* Numerically stable log-sum-exp */
            double mx = -1e30;
            for (int j = 0; j < nbins; j++) {
                if (p_solv[j] <= 1.0e-30) continue;
                const double arg = (mu_out[j] - e_mat[i * nbins + j]) / rt;
                if (arg > mx) mx = arg;
            }
            double acc = 0.0;
            for (int j = 0; j < nbins; j++) {
                if (p_solv[j] <= 1.0e-30) continue;
                acc += p_solv[j] * exp((mu_out[j] - e_mat[i * nbins + j]) / rt - mx);
            }
            mu_new[i] = -rt * (mx + log(acc > 1.0e-300 ? acc : 1.0e-300));
            const double d = fabs(mu_new[i] - mu_out[i]);
            if (d > max_diff) max_diff = d;
        }
        for (int i = 0; i < nbins; i++)
            mu_out[i] = 0.5 * (mu_out[i] + mu_new[i]);
        if (max_diff < 1.0e-12)
            break;
    }
    gdft_arena_free(am);
    return 0;
}

int gdft_cosmo_rs_run(int natm, const int *z, const double *xyz, const double *charges,
    const gdft_cosmo_rs_cfg *cfg, gdft_cosmo_rs_res *out) {
    if (natm <= 0 || !z || !xyz || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 298.15;
    const int solv_id = cfg ? cfg->solvent_id : 0; /* 0=water, 1=octanol, 2=hexane */
    const int nthr = (cfg && cfg->nthreads > 0) ? cfg->nthreads : 1;
    const int nbins = 61;
    const double s_min = -0.03, s_max = 0.03;
    const double ds = (s_max - s_min) / (double)(nbins - 1);

    const gdft_mark am = gdft_arena_mark();
    double *sig_grid = gdft_take((size_t)nbins * sizeof(double));
    double *p_solute = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *p_water = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *p_oct = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *p_sel = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *mu_water = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *mu_oct = gdft_take_zeros((size_t)nbins * sizeof(double));
    double *mu_sel = gdft_take_zeros((size_t)nbins * sizeof(double));

    for (int i = 0; i < nbins; i++)
        sig_grid[i] = s_min + (double)i * ds;

    /* Build solute surface screening charge histogram (sigma-profile) on exposed atomic spheres */
    const int n_ang = 50; /* Fibonacci sphere quadrature points per atom */
    double area_tot = 0.0;
    double *rad_a = gdft_take((size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++) {
        rad_a[a] = gdft_smd_radius(z[a], 1.0) * _CRS_BOHR_ANG; /* in Angstrom */
        if (rad_a[a] < 1.1) rad_a[a] = 1.2;
    }

    const double golden = _CRS_PI * (3.0 - sqrt(5.0));
    double e_cosmo_el = 0.0;
    for (int a = 0; a < natm; a++) {
        const double ra = rad_a[a];
        const double da = 4.0 * _CRS_PI * ra * ra / (double)n_ang;
        const double ax = xyz[3 * a + 0] * _CRS_BOHR_ANG;
        const double ay = xyz[3 * a + 1] * _CRS_BOHR_ANG;
        const double az = xyz[3 * a + 2] * _CRS_BOHR_ANG;
        for (int k = 0; k < n_ang; k++) {
            const double y = 1.0 - 2.0 * ((double)k + 0.5) / (double)n_ang;
            const double rr = sqrt(1.0 - y * y > 0.0 ? 1.0 - y * y : 0.0);
            const double th = golden * (double)k;
            const double px = ax + ra * rr * cos(th);
            const double py = ay + ra * y;
            const double pz = az + ra * rr * sin(th);
            /* Check if buried inside another atom's sphere */
            int buried = 0;
            for (int b = 0; b < natm; b++) {
                if (b == a) continue;
                const double dx = px - xyz[3 * b + 0] * _CRS_BOHR_ANG;
                const double dy = py - xyz[3 * b + 1] * _CRS_BOHR_ANG;
                const double dz = pz - xyz[3 * b + 2] * _CRS_BOHR_ANG;
                if (dx * dx + dy * dy + dz * dz < rad_a[b] * rad_a[b]) { buried = 1; break; }
            }
            if (buried) continue;
            /* Conductor screening charge density sigma = -E_normal / (4*pi) in e / A^2 */
            const double nx = (px - ax) / ra, ny = (py - ay) / ra, nz = (pz - az) / ra;
            double en = 0.0, phi = 0.0;
            for (int b = 0; b < natm; b++) {
                const double qb = charges ? charges[b] : 0.0;
                const double dx = px - xyz[3 * b + 0] * _CRS_BOHR_ANG;
                const double dy = py - xyz[3 * b + 1] * _CRS_BOHR_ANG;
                const double dz = pz - xyz[3 * b + 2] * _CRS_BOHR_ANG;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = sqrt(r2 > 1e-8 ? r2 : 1e-8);
                en += qb * (dx * nx + dy * ny + dz * nz) / (r * r2);
                phi += qb / r;
            }
            const double sig = -en / (4.0 * _CRS_PI);
            e_cosmo_el += 0.5 * (sig * da) * phi * (_CRS_BOHR_ANG * _CRS_KCAL_HA);
            area_tot += da;
            /* Gaussian-smoothed binning onto sigma_grid */
            const double w_smear = 0.0020;
            double wsum = 0.0;
            for (int i = 0; i < nbins; i++) {
                const double d = (sig_grid[i] - sig) / w_smear;
                wsum += exp(-0.5 * d * d);
            }
            if (wsum > 0.0) {
                for (int i = 0; i < nbins; i++) {
                    const double d = (sig_grid[i] - sig) / w_smear;
                    p_solute[i] += da * exp(-0.5 * d * d) / wsum;
                }
            }
        }
    }

    crs_solvent_profile(0, nbins, sig_grid, p_water);
    crs_solvent_profile(1, nbins, sig_grid, p_oct);
    crs_solvent_profile(solv_id, nbins, sig_grid, p_sel);

    crs_solve_mu(nbins, sig_grid, p_water, temp_k, nthr, mu_water);
    crs_solve_mu(nbins, sig_grid, p_oct, temp_k, nthr, mu_oct);
    crs_solve_mu(nbins, sig_grid, p_sel, temp_k, nthr, mu_sel);

    double mu_res_w = 0.0, mu_res_o = 0.0, mu_res_s = 0.0;
    for (int i = 0; i < nbins; i++) {
        const double nseg = p_solute[i] / _CRS_A_EFF;
        mu_res_w += nseg * mu_water[i];
        mu_res_o += nseg * mu_oct[i];
        mu_res_s += nseg * mu_sel[i];
    }

    const double dg_w = e_cosmo_el + mu_res_w;
    const double dg_o = e_cosmo_el + mu_res_o;
    const double dg_s = e_cosmo_el + mu_res_s;
    const double rt_ln10 = _CRS_R_KCAL * temp_k * log(10.0);

    out->area_ang2 = area_tot;
    out->dg_solv_kcal = dg_s;
    out->dg_solv_ha = dg_s / _CRS_KCAL_HA;
    out->log_p = (dg_w - dg_o) / rt_ln10;
    out->pka_shift = -dg_w / rt_ln10;
    if (out->sigma_profile_n > 0 && out->sigma_profile) {
        const int nc = out->sigma_profile_n < nbins ? out->sigma_profile_n : nbins;
        memcpy(out->sigma_profile, p_solute, (size_t)nc * sizeof(double));
    }

    gdft_arena_free(am);
    return 0;
}
