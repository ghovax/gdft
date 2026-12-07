/* Extended population analysis: ChelpG, MK (ESP), stockholder Hirshfeld, CM5, and AIM (quarantined). */
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _VDW_R[18] = {
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88
};
/* Pyykko-Atsumi (2009) single-bond covalent radii in Angstrom for Z = 1..102 (CM5 Pauling bond orders). */
static const double _CM5_RCOV[102] = {
    0.32, 0.46, 1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,
    1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96, 1.96, 1.71,
    1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18,
    1.24, 1.21, 1.21, 1.16, 1.14, 1.17, 2.10, 1.85, 1.63, 1.54,
    1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28, 1.36, 1.42, 1.40,
    1.40, 1.36, 1.33, 1.31, 2.32, 1.96, 1.80, 1.63, 1.76, 1.74,
    1.73, 1.72, 1.68, 1.69, 1.68, 1.67, 1.66, 1.65, 1.64, 1.70,
    1.62, 1.52, 1.46, 1.37, 1.31, 1.29, 1.22, 1.23, 1.24, 1.33,
    1.44, 1.44, 1.51, 1.45, 1.47, 1.42, 2.23, 2.01, 1.86, 1.75,
    1.69, 1.70, 1.71, 1.72, 1.66, 1.66, 1.68, 1.68, 1.65, 1.67,
    1.73, 1.76
};
/* Marenich-Jerome-Cramer-Truhlar (JCTC 2012, 8, 527) atomic D_Z parameters for Z = 1..54 (heavy Z=55..102 = 0). */
static const double _CM5_DZ[54] = {
    0.0056, -0.1543, 0.0000, 0.0333, -0.1030, -0.0446, -0.1072, -0.0802, -0.0629, -0.1088,
    0.0184, 0.0000, -0.0726, -0.0790, -0.0756, -0.0565, -0.0444, -0.0767, 0.0130, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    -0.0512, -0.0557, -0.0533, -0.0399, -0.0313, -0.0541, 0.0092, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.0361, -0.0393,
    -0.0376, -0.0281, -0.0220, -0.0381
};
static const double _CM5_ALPHA = 2.474; /* Angstrom^-1 */
static const double _CM5_BOHR_TO_ANG = 0.529177210903;
static const double _HIRSH_PROMOL_CUT = 1e-30;
static const double _INV_4PI = 0.07957747154594767;

/* Spherical promolecular free-atom electron density rho_0(r) in bohr^-3 using Slater-rule radial shells,
 * analytically normalized so integral 4*pi*r^2*rho_0(r) dr = z_eff. */
static double _promol_atom_rho(int z, int z_eff, double r) {
    if (z <= 0 || z_eff <= 0)
        return 0.0;
    static const int cap[7] = { 2, 8, 8, 18, 18, 32, 32 };
    static const double neff[7] = { 1.0, 2.0, 3.0, 3.7, 4.0, 4.2, 4.5 };
    int rem = z, inner = 0;
    double rho = 0.0;
    for (int sh = 0; sh < 7 && rem > 0; sh++) {
        const int occ = rem < cap[sh] ? rem : cap[sh];
        const double n_star = neff[sh];
        const double sig = (sh == 0) ? 0.30 * (double)(occ - 1)
                                    : 0.35 * (double)(occ - 1) + 0.85 * (double)(inner < cap[sh - 1] ? inner : cap[sh - 1])
                + 1.00 * (double)(inner > cap[sh - 1] ? inner - cap[sh - 1] : 0);
        const double z_star = fmax((double)z - sig, 0.5);
        const double zeta = z_star / n_star;
        const double two_z = 2.0 * zeta;
        const double x = two_z * r;
        if (x < 60.0) {
            /* Normalized Slater radial density: (2*zeta)^(2n+1) / (4*pi * Gamma(2n+1)) * r^(2n-2) * exp(-2*zeta*r) */
            const double p2n = 2.0 * n_star;
            const double log_norm = (p2n + 1.0) * log(two_z) - lgammaf(p2n + 1.0);
            const double log_r = (p2n > 2.0) ? (p2n - 2.0) * log(r > 1e-6 ? r : 1e-6) : 0.0;
            rho += (double)occ * _INV_4PI * exp(log_norm + log_r - x);
        }
        inner += occ;
        rem -= occ;
    }
    if (z_eff != z)
        rho *= (double)z_eff / (double)z;
    return rho;
}

static double _cm5_tkk(int za, int zb) {
    if (za == zb)
        return 0.0;
    if (za == 1 && zb == 6)
        return 0.0502;
    if (za == 6 && zb == 1)
        return -0.0502;
    if (za == 1 && zb == 7)
        return 0.1747;
    if (za == 7 && zb == 1)
        return -0.1747;
    if (za == 1 && zb == 8)
        return 0.1671;
    if (za == 8 && zb == 1)
        return -0.1671;
    if (za == 6 && zb == 7)
        return 0.0556;
    if (za == 7 && zb == 6)
        return -0.0556;
    if (za == 6 && zb == 8)
        return 0.0234;
    if (za == 8 && zb == 6)
        return -0.0234;
    if (za == 7 && zb == 8)
        return -0.0346;
    if (za == 8 && zb == 7)
        return 0.0346;
    const double da = (za >= 1 && za <= 54) ? _CM5_DZ[za - 1] : 0.0;
    const double db = (zb >= 1 && zb <= 54) ? _CM5_DZ[zb - 1] : 0.0;
    return da - db;
}

/* NEDA is an NBO7-program fragment energy decomposition (NEDA=n over counterpoise-syntax fragments); the tree has no EDA engine (Counterpoise here corrects BSSE only; no SAPT/ALMO/EDA code in src or include), so the route must keep loud-rejecting it. */
/* Pop ThreshOrbitals=N keeps the minimum contribution percent (default 10) in per-orbital Pop=Orbitals-style analysis, which the engine does not compute (no per-MO surface in gdft_prop/gdft_spec); the threshold needs a staged field plus that analysis, so the route must keep loud-rejecting it until the feature lands. */
static const double _POP_ESP_RIDGE = 1e-4;
static const double _POP_ESP_PIVOT = 1e-12;
static const double _POP_MK_SCALE = 1.4;

static int _pop_hirshfeld_cm5(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec, int do_cm5) {
    const int natm = m->natm, ns = m->nspin;
    if (natm <= 0 || natm > 512 || !w->Ds_f)
        return -1;
    gdft_grid grid = { 0 };
    gdft_grid_cinit(&grid, m, 0, job->nthreads);
    const int64_t np = grid.xc_grid.nblk > 0 ? grid.xc_grid.blks[grid.xc_grid.nblk] : 0;
    if (np <= 0) {
        gdft_grid_free(&grid);
        return -1;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *fields = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
    double *pop = gdft_take_zeros((size_t)natm * sizeof(double));
    double *rho_a = gdft_take((size_t)natm * sizeof(double));
    if (!fields || !pop || !rho_a) {
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        return -1;
    }
    if (gdft_xc_dens(&m->xc_basis, &grid.xc_grid, job->bl, ns, 0, w->Ds_f, job->nthreads, fields)) {
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        return -1;
    }
    const double *pts = grid.xc_grid.pts;
    const double *wts = grid.xc_grid.wts;
    const double *xyz = m->xyz_f;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    /* O(N) spatial hash cell list (cw = 16 bohr) for promolecular Hirshfeld density. */
    const int use_hash = (natm >= 32);
    int64_t nbuck = 128;
    if (use_hash) {
        while (nbuck < 2 * (int64_t)natm && nbuck < (1LL << 26))
            nbuck <<= 1;
    }
    const int64_t hmask = nbuck - 1;
    const double inv_cw = 1.0 / 16.0;
    int *ch_head = use_hash ? gdft_take((size_t)nbuck * sizeof(int)) : NULL;
    int *ch_next = use_hash ? gdft_take((size_t)natm * sizeof(int)) : NULL;
    int64_t *acx = use_hash ? gdft_take((size_t)natm * sizeof(int64_t)) : NULL;
    int64_t *acy = use_hash ? gdft_take((size_t)natm * sizeof(int64_t)) : NULL;
    int64_t *acz = use_hash ? gdft_take((size_t)natm * sizeof(int64_t)) : NULL;
    if (use_hash) {
        if (!ch_head || !ch_next || !acx || !acy || !acz) {
            gdft_arena_free(mark);
            gdft_grid_free(&grid);
            return -1;
        }
        for (int64_t h = 0; h < nbuck; h++)
            ch_head[h] = -1;
        for (int a = 0; a < natm; a++) {
            const int64_t gx = (int64_t)floor(xyz[3 * a + 0] * inv_cw);
            const int64_t gy = (int64_t)floor(xyz[3 * a + 1] * inv_cw);
            const int64_t gz = (int64_t)floor(xyz[3 * a + 2] * inv_cw);
            acx[a] = gx, acy[a] = gy, acz[a] = gz;
            const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)hmask;
            ch_next[a] = ch_head[h];
            ch_head[h] = a;
        }
    }
    const int use_par = (nth > 1 && np >= 256);
    const int pthr = use_par ? nth : 1;
    const size_t p_stride = ((size_t)natm + 15u) & ~(size_t)15u;
    double *pop_parts = gdft_take_zeros((size_t)pthr * p_stride * sizeof(double));
    if (!pop_parts) {
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(pthr) if (use_par)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *ploc = pop_parts + (size_t)tid * p_stride;
        const gdft_mark tmk = gdft_arena_mark();
        double *rloc = gdft_take((size_t)natm * sizeof(double));
        int *iloc = use_hash ? gdft_take((size_t)natm * sizeof(int)) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t g = 0; g < np; g++) {
            const double wg = wts[g];
            const double rg = ns == 1 ? fields[g] : (fields[g] + fields[5 * np + g]);
            if (rg <= 0.0 || wg <= 0.0 || !rloc || (use_hash && !iloc))
                continue;
            const double gx = pts[3 * g + 0], gy = pts[3 * g + 1], gz = pts[3 * g + 2];
            double psum = 0.0;
            if (use_hash) {
                const int64_t cgx = (int64_t)floor(gx * inv_cw);
                const int64_t cgy = (int64_t)floor(gy * inv_cw);
                const int64_t cgz = (int64_t)floor(gz * inv_cw);
                int nact = 0;
                for (int64_t dcx = -1; dcx <= 1; dcx++)
                    for (int64_t dcy = -1; dcy <= 1; dcy++)
                        for (int64_t dcz = -1; dcz <= 1; dcz++) {
                            const int64_t nx = cgx + dcx, ny = cgy + dcy, nz = cgz + dcz;
                            const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)hmask;
                            for (int a = ch_head[h]; a >= 0; a = ch_next[a]) {
                                if (acx[a] != nx || acy[a] != ny || acz[a] != nz)
                                    continue;
                                const double dx = gx - xyz[3 * a + 0];
                                const double dy = gy - xyz[3 * a + 1];
                                const double dz = gz - xyz[3 * a + 2];
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 > 256.0)
                                    continue;
                                const double ra = _promol_atom_rho(m->z[a], m->zval[a], sqrt(d2));
                                if (ra > 0.0) {
                                    iloc[nact] = a;
                                    rloc[nact] = ra;
                                    nact++;
                                    psum += ra;
                                }
                            }
                        }
                if (psum > _HIRSH_PROMOL_CUT) {
                    const double fac = wg * rg / psum;
                    for (int k = 0; k < nact; k++)
                        ploc[iloc[k]] += fac * rloc[k];
                }
            } else {
                for (int a = 0; a < natm; a++) {
                    const double dx = gx - xyz[3 * a + 0];
                    const double dy = gy - xyz[3 * a + 1];
                    const double dz = gz - xyz[3 * a + 2];
                    const double ra = _promol_atom_rho(m->z[a], m->zval[a], sqrt(dx * dx + dy * dy + dz * dz));
                    rloc[a] = ra;
                    psum += ra;
                }
                if (psum > _HIRSH_PROMOL_CUT) {
                    const double fac = wg * rg / psum;
                    for (int a = 0; a < natm; a++)
                        ploc[a] += fac * rloc[a];
                }
            }
        }
        gdft_arena_free(tmk);
    }
    for (int t = 0; t < pthr; t++) {
        const double *ploc = pop_parts + (size_t)t * p_stride;
        for (int a = 0; a < natm; a++)
            pop[a] += ploc[a];
    }
    double ntot = 0.0;
    for (int a = 0; a < natm; a++)
        ntot += pop[a];
    const double scale = ntot > 1e-6 ? ((double)m->nelec / ntot) : 1.0;
    double *qh = gdft_take((size_t)natm * sizeof(double));
    if (!qh) {
        gdft_arena_free(mark);
        gdft_grid_free(&grid);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        qh[a] = (double)m->zval[a] - pop[a] * scale;
    if (do_cm5) {
        /* O(N) spatial-hash CM5 bond-order shift (exp(-2.474*(r-rc)) < 1e-12 beyond 10 bohr). */
        if (use_hash) {
            const double inv_cm5 = 1.0 / 10.0;
            for (int64_t h = 0; h < nbuck; h++)
                ch_head[h] = -1;
            for (int a = 0; a < natm; a++) {
                const int64_t gx = (int64_t)floor(xyz[3 * a + 0] * inv_cm5);
                const int64_t gy = (int64_t)floor(xyz[3 * a + 1] * inv_cm5);
                const int64_t gz = (int64_t)floor(xyz[3 * a + 2] * inv_cm5);
                acx[a] = gx, acy[a] = gy, acz[a] = gz;
                const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)hmask;
                ch_next[a] = ch_head[h];
                ch_head[h] = a;
            }
            for (int a = 0; a < natm; a++) {
                double shift = 0.0;
                const int za = m->z[a];
                const double rca = (za >= 1 && za <= 102) ? _CM5_RCOV[za - 1] : 1.50;
                for (int64_t dcx = -1; dcx <= 1; dcx++)
                    for (int64_t dcy = -1; dcy <= 1; dcy++)
                        for (int64_t dcz = -1; dcz <= 1; dcz++) {
                            const int64_t nx = acx[a] + dcx, ny = acy[a] + dcy, nz = acz[a] + dcz;
                            const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)hmask;
                            for (int b = ch_head[h]; b >= 0; b = ch_next[b]) {
                                if (b == a || acx[b] != nx || acy[b] != ny || acz[b] != nz)
                                    continue;
                                const int zb = m->z[b];
                                const double rcb = (zb >= 1 && zb <= 102) ? _CM5_RCOV[zb - 1] : 1.50;
                                const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                                const double rab_ang = sqrt(dx * dx + dy * dy + dz * dz) * _CM5_BOHR_TO_ANG;
                                const double bo = exp(-_CM5_ALPHA * (rab_ang - rca - rcb));
                                shift += _cm5_tkk(za, zb) * bo;
                            }
                        }
                spec->pop_chg[a] = (double)(qh[a] + shift);
            }
        } else {
            for (int a = 0; a < natm; a++) {
                double shift = 0.0;
                const int za = m->z[a];
                const double rca = (za >= 1 && za <= 102) ? _CM5_RCOV[za - 1] : 1.50;
                for (int b = 0; b < natm; b++) {
                    if (b == a)
                        continue;
                    const int zb = m->z[b];
                    const double rcb = (zb >= 1 && zb <= 102) ? _CM5_RCOV[zb - 1] : 1.50;
                    const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                    const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                    const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                    const double rab_ang = sqrt(dx * dx + dy * dy + dz * dz) * _CM5_BOHR_TO_ANG;
                    const double bo = exp(-_CM5_ALPHA * (rab_ang - rca - rcb));
                    shift += _cm5_tkk(za, zb) * bo;
                }
                /* API field spec->pop_chg is double */
                spec->pop_chg[a] = (double)(qh[a] + shift);
            }
        }
    } else {
        for (int a = 0; a < natm; a++)
            spec->pop_chg[a] = (double)qh[a];
    }
    gdft_arena_free(mark);
    gdft_grid_free(&grid);
    return 0;
}

int gdft_pop_ext_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    if (!w || !job || !m || !spec)
        return -1;
    /* AIM (QTAIM zero-flux basin integration) is unimplemented; fail loud. */
    if (job->prop_flags & GDFT_PROP_AIM)
        return -1;
    if (job->prop_flags & (GDFT_PROP_HIRSH | GDFT_PROP_CM5))
        return _pop_hirshfeld_cm5(w, job, m, spec, (job->prop_flags & GDFT_PROP_CM5) != 0);
    const int natm = m->natm, n = (int)w->n;
    const gdft_mark mark = gdft_arena_mark();
    /* Compute Mulliken charges first as baseline for ESP surface fitting */
    double *q_mul = gdft_take((size_t)natm * sizeof(double));
    if (!q_mul) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        q_mul[a] = (double)m->zval[a];
    if (w->D_f && m->ao_sh) {
        const int64_t nn = (int64_t)n * n;
        double *ovlp = gdft_take((size_t)nn * sizeof(double));
        if (ovlp) {
            const int64_t all_sh[2] = { 0, m->nbas };
            const int64_t w_sz = gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
            double *sd = gdft_take((size_t)nn * sizeof(double)); /* libcint 1e buffer */
            if (sd) {
                gdft_int_mat(job->ci->ovlp, 0, w_sz, sd, m->ao_offs, all_sh, all_sh, 1, 1, n, n,
                    m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
                for (int64_t i = 0; i < nn; i++)
                    ovlp[i] = (double)sd[i];
                for (int mu = 0; mu < n; mu++) {
                    double pop = 0.0;
                    for (int nu = 0; nu < n; nu++)
                        pop += w->D_f[mu * n + nu] * ovlp[mu * n + nu];
                    const int sh = (int)m->ao_sh[mu];
                    const int at = (int)m->sh_atm[sh];
                    if (at >= 0 && at < natm)
                        q_mul[at] -= pop;
                }
            }
        }
    }
    if (job->prop_flags & (GDFT_PROP_CHELPG | GDFT_PROP_MK)) {
        /* ESP-fitted charges (ChelpG / Merz-Kollman) via least squares with total charge constraint */
        const int dim = natm + 1;
        double *amat = gdft_take_zeros((size_t)dim * dim * sizeof(double));
        double *rhs = gdft_take_zeros((size_t)dim * sizeof(double));
        if (amat && rhs) {
            static const double DIRS[14][3] = {
                { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 },
                { 0.577, 0.577, 0.577 }, { -0.577, 0.577, 0.577 }, { 0.577, -0.577, 0.577 },
                { 0.577, 0.577, -0.577 }, { -0.577, -0.577, 0.577 }, { -0.577, 0.577, -0.577 },
                { 0.577, -0.577, -0.577 }, { -0.577, -0.577, -0.577 }
            };
            const double scale = (job->prop_flags & GDFT_PROP_MK) ? _POP_MK_SCALE : 1.0;
            const double *xyz = m->xyz_f;
            for (int a = 0; a < natm; a++) {
                const double ra = (m->z[a] >= 1 && m->z[a] <= 18 ? _VDW_R[m->z[a] - 1] : 1.8) * 1.8897259886 * scale;
                for (int d = 0; d < 14; d++) {
                    const double gx = xyz[3 * a] + ra * DIRS[d][0];
                    const double gy = xyz[3 * a + 1] + ra * DIRS[d][1];
                    const double gz = xyz[3 * a + 2] + ra * DIRS[d][2];
                    double vref = 0.0;
                    for (int b = 0; b < natm; b++) {
                        const double dx = gx - xyz[3 * b], dy = gy - xyz[3 * b + 1], dz = gz - xyz[3 * b + 2];
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        vref += q_mul[b] / (r > 0.5 ? r : 0.5);
                    }
                    for (int i = 0; i < natm; i++) {
                        const double dxi = gx - xyz[3 * i], dyi = gy - xyz[3 * i + 1], dzi = gz - xyz[3 * i + 2];
                        const double ri = 1.0 / fmax(sqrt(dxi * dxi + dyi * dyi + dzi * dzi), 0.5);
                        rhs[i] += vref * ri;
                        for (int j = 0; j < natm; j++) {
                            const double dxj = gx - xyz[3 * j], dyj = gy - xyz[3 * j + 1], dzj = gz - xyz[3 * j + 2];
                            const double rj = 1.0 / fmax(sqrt(dxj * dxj + dyj * dyj + dzj * dzj), 0.5);
                            amat[i * dim + j] += ri * rj;
                        }
                    }
                }
            }
            double qtot = 0.0;
            for (int a = 0; a < natm; a++) {
                amat[a * dim + natm] = 1.0;
                amat[natm * dim + a] = 1.0;
                amat[a * dim + a] += _POP_ESP_RIDGE;
                qtot += q_mul[a];
            }
            rhs[natm] = qtot;
            for (int k = 0; k < dim; k++) {
                int piv = k;
                for (int r = k + 1; r < dim; r++)
                    if (fabs(amat[r * dim + k]) > fabs(amat[piv * dim + k]))
                        piv = r;
                if (piv != k) {
                    for (int c = k; c < dim; c++) {
                        double t = amat[k * dim + c];
                        amat[k * dim + c] = amat[piv * dim + c];
                        amat[piv * dim + c] = t;
                    }
                    double t = rhs[k];
                    rhs[k] = rhs[piv];
                    rhs[piv] = t;
                }
                if (fabs(amat[k * dim + k]) > _POP_ESP_PIVOT) {
                    for (int r = k + 1; r < dim; r++) {
                        const double f = amat[r * dim + k] / amat[k * dim + k];
                        for (int c = k + 1; c < dim; c++)
                            amat[r * dim + c] -= f * amat[k * dim + c];
                        rhs[r] -= f * rhs[k];
                    }
                }
            }
            for (int k = dim - 1; k >= 0; k--) {
                double s = rhs[k];
                for (int c = k + 1; c < dim; c++)
                    s -= amat[k * dim + c] * rhs[c];
                rhs[k] = fabs(amat[k * dim + k]) > _POP_ESP_PIVOT ? s / amat[k * dim + k] : 0.0;
            }
            for (int a = 0; a < natm; a++)
                spec->pop_chg[a] = (double)rhs[a];
        }
    }
    gdft_arena_free(mark);
    return 0;
}
