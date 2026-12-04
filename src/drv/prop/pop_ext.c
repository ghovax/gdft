/* Extended population analysis: ChelpG, MK (ESP), stockholder Hirshfeld, CM5, and AIM (quarantined). */
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const float _VDW_R[18] = {
    1.20f, 1.40f, 1.82f, 1.53f, 1.92f, 1.70f, 1.55f, 1.52f, 1.47f, 1.54f,
    2.27f, 1.73f, 1.84f, 2.10f, 1.80f, 1.80f, 1.75f, 1.88f
};
/* Pyykko-Atsumi (2009) single-bond covalent radii in Angstrom for Z = 1..102 (CM5 Pauling bond orders). */
static const float _CM5_RCOV[102] = {
    0.32f, 0.46f, 1.33f, 1.02f, 0.85f, 0.75f, 0.71f, 0.63f, 0.64f, 0.67f,
    1.55f, 1.39f, 1.26f, 1.16f, 1.11f, 1.03f, 0.99f, 0.96f, 1.96f, 1.71f,
    1.48f, 1.36f, 1.34f, 1.22f, 1.19f, 1.16f, 1.11f, 1.10f, 1.12f, 1.18f,
    1.24f, 1.21f, 1.21f, 1.16f, 1.14f, 1.17f, 2.10f, 1.85f, 1.63f, 1.54f,
    1.47f, 1.38f, 1.28f, 1.25f, 1.25f, 1.20f, 1.28f, 1.36f, 1.42f, 1.40f,
    1.40f, 1.36f, 1.33f, 1.31f, 2.32f, 1.96f, 1.80f, 1.63f, 1.76f, 1.74f,
    1.73f, 1.72f, 1.68f, 1.69f, 1.68f, 1.67f, 1.66f, 1.65f, 1.64f, 1.70f,
    1.62f, 1.52f, 1.46f, 1.37f, 1.31f, 1.29f, 1.22f, 1.23f, 1.24f, 1.33f,
    1.44f, 1.44f, 1.51f, 1.45f, 1.47f, 1.42f, 2.23f, 2.01f, 1.86f, 1.75f,
    1.69f, 1.70f, 1.71f, 1.72f, 1.66f, 1.66f, 1.68f, 1.68f, 1.65f, 1.67f,
    1.73f, 1.76f
};
/* Marenich-Jerome-Cramer-Truhlar (JCTC 2012, 8, 527) atomic D_Z parameters for Z = 1..54 (heavy Z=55..102 = 0). */
static const float _CM5_DZ[54] = {
    0.0056f, -0.1543f, 0.0000f, 0.0333f, -0.1030f, -0.0446f, -0.1072f, -0.0802f, -0.0629f, -0.1088f,
    0.0184f, 0.0000f, -0.0726f, -0.0790f, -0.0756f, -0.0565f, -0.0444f, -0.0767f, 0.0130f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f,
    -0.0512f, -0.0557f, -0.0533f, -0.0399f, -0.0313f, -0.0541f, 0.0092f, 0.0000f, 0.0000f, 0.0000f,
    0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, 0.0000f, -0.0361f, -0.0393f,
    -0.0376f, -0.0281f, -0.0220f, -0.0381f
};
static const float _CM5_ALPHA = 2.474f; /* Angstrom^-1 */
static const float _CM5_BOHR_TO_ANG = 0.529177210903f;
static const float _HIRSH_PROMOL_CUT = 1e-30f;
static const float _INV_4PI = 0.07957747154594767f;

/* Spherical promolecular free-atom electron density rho_0(r) in bohr^-3 using Slater-rule radial shells,
 * analytically normalized so integral 4*pi*r^2*rho_0(r) dr = z_eff. */
static float _promol_atom_rho(int z, int z_eff, float r) {
    if (z <= 0 || z_eff <= 0)
        return 0.0f;
    static const int cap[7] = { 2, 8, 8, 18, 18, 32, 32 };
    static const float neff[7] = { 1.0f, 2.0f, 3.0f, 3.7f, 4.0f, 4.2f, 4.5f };
    int rem = z, inner = 0;
    float rho = 0.0f;
    for (int sh = 0; sh < 7 && rem > 0; sh++) {
        const int occ = rem < cap[sh] ? rem : cap[sh];
        const float n_star = neff[sh];
        const float sig = (sh == 0) ? 0.30f * (float)(occ - 1)
                                    : 0.35f * (float)(occ - 1) + 0.85f * (float)(inner < cap[sh - 1] ? inner : cap[sh - 1])
                + 1.00f * (float)(inner > cap[sh - 1] ? inner - cap[sh - 1] : 0);
        const float z_star = fmaxf((float)z - sig, 0.5f);
        const float zeta = z_star / n_star;
        const float two_z = 2.0f * zeta;
        const float x = two_z * r;
        if (x < 60.0f) {
            /* Normalized Slater radial density: (2*zeta)^(2n+1) / (4*pi * Gamma(2n+1)) * r^(2n-2) * exp(-2*zeta*r) */
            const float p2n = 2.0f * n_star;
            const float log_norm = (p2n + 1.0f) * logf(two_z) - lgammaf(p2n + 1.0f);
            const float log_r = (p2n > 2.0f) ? (p2n - 2.0f) * logf(r > 1e-6f ? r : 1e-6f) : 0.0f;
            rho += (float)occ * _INV_4PI * expf(log_norm + log_r - x);
        }
        inner += occ;
        rem -= occ;
    }
    if (z_eff != z)
        rho *= (float)z_eff / (float)z;
    return rho;
}

static float _cm5_tkk(int za, int zb) {
    if (za == zb)
        return 0.0f;
    if (za == 1 && zb == 6)
        return 0.0502f;
    if (za == 6 && zb == 1)
        return -0.0502f;
    if (za == 1 && zb == 7)
        return 0.1747f;
    if (za == 7 && zb == 1)
        return -0.1747f;
    if (za == 1 && zb == 8)
        return 0.1671f;
    if (za == 8 && zb == 1)
        return -0.1671f;
    if (za == 6 && zb == 7)
        return 0.0556f;
    if (za == 7 && zb == 6)
        return -0.0556f;
    if (za == 6 && zb == 8)
        return 0.0234f;
    if (za == 8 && zb == 6)
        return -0.0234f;
    if (za == 7 && zb == 8)
        return -0.0346f;
    if (za == 8 && zb == 7)
        return 0.0346f;
    const float da = (za >= 1 && za <= 54) ? _CM5_DZ[za - 1] : 0.0f;
    const float db = (zb >= 1 && zb <= 54) ? _CM5_DZ[zb - 1] : 0.0f;
    return da - db;
}

/* NEDA is an NBO7-program fragment energy decomposition (NEDA=n over counterpoise-syntax fragments); the tree has no EDA engine (Counterpoise here corrects BSSE only; no SAPT/ALMO/EDA code in src or include), so the route must keep loud-rejecting it. */
/* Pop ThreshOrbitals=N keeps the minimum contribution percent (default 10) in per-orbital Pop=Orbitals-style analysis, which the engine does not compute (no per-MO surface in gdft_prop/gdft_spec); the threshold needs a staged field plus that analysis, so the route must keep loud-rejecting it until the feature lands. */
static const float _POP_ESP_RIDGE = 1e-4f;
static const float _POP_ESP_PIVOT = 1e-12f;
static const float _POP_MK_SCALE = 1.4f;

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
    float *fields = gdft_take((size_t)(ns * 5 * np) * sizeof(float));
    float *pop = gdft_take_zeros((size_t)natm * sizeof(float));
    float *rho_a = gdft_take((size_t)natm * sizeof(float));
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
    const float *pts = grid.xc_grid.pts;
    const float *wts = grid.xc_grid.wts;
    const float *xyz = m->xyz_f;
    for (int64_t g = 0; g < np; g++) {
        const float wg = wts[g];
        const float rg = ns == 1 ? fields[g] : (fields[g] + fields[5 * np + g]);
        if (rg <= 0.0f || wg <= 0.0f)
            continue;
        const float gx = pts[3 * g + 0], gy = pts[3 * g + 1], gz = pts[3 * g + 2];
        float psum = 0.0f;
        for (int a = 0; a < natm; a++) {
            const float dx = gx - xyz[3 * a + 0];
            const float dy = gy - xyz[3 * a + 1];
            const float dz = gz - xyz[3 * a + 2];
            const float ra = _promol_atom_rho(m->z[a], m->zval[a], sqrtf(dx * dx + dy * dy + dz * dz));
            rho_a[a] = ra;
            psum += ra;
        }
        if (psum > _HIRSH_PROMOL_CUT) {
            const float fac = wg * rg / psum;
            for (int a = 0; a < natm; a++)
                pop[a] += fac * rho_a[a];
        }
    }
    float ntot = 0.0f;
    for (int a = 0; a < natm; a++)
        ntot += pop[a];
    const float scale = ntot > 1e-6f ? ((float)m->nelec / ntot) : 1.0f;
    float qh[512];
    for (int a = 0; a < natm; a++)
        qh[a] = (float)m->zval[a] - pop[a] * scale;
    if (do_cm5) {
        for (int a = 0; a < natm; a++) {
            float shift = 0.0f;
            const int za = m->z[a];
            const float rca = (za >= 1 && za <= 102) ? _CM5_RCOV[za - 1] : 1.50f;
            for (int b = 0; b < natm; b++) {
                if (b == a)
                    continue;
                const int zb = m->z[b];
                const float rcb = (zb >= 1 && zb <= 102) ? _CM5_RCOV[zb - 1] : 1.50f;
                const float dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                const float dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const float dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const float rab_ang = sqrtf(dx * dx + dy * dy + dz * dz) * _CM5_BOHR_TO_ANG;
                const float bo = expf(-_CM5_ALPHA * (rab_ang - rca - rcb));
                shift += _cm5_tkk(za, zb) * bo;
            }
            /* API field spec->pop_chg is double */
            spec->pop_chg[a] = (double)(qh[a] + shift);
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
    float *q_mul = gdft_take((size_t)natm * sizeof(float));
    if (!q_mul) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        q_mul[a] = (float)m->zval[a];
    if (w->D_f && m->ao_sh) {
        const int64_t nn = (int64_t)n * n;
        float *ovlp = gdft_take((size_t)nn * sizeof(float));
        if (ovlp) {
            const int64_t all_sh[2] = { 0, m->nbas };
            const int64_t w_sz = gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
            double *sd = gdft_take((size_t)nn * sizeof(double)); /* libcint 1e buffer */
            if (sd) {
                gdft_int_mat(job->ci->ovlp, 0, w_sz, sd, m->ao_offs, all_sh, all_sh, 1, 1, n, n,
                    m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
                for (int64_t i = 0; i < nn; i++)
                    ovlp[i] = (float)sd[i];
                for (int mu = 0; mu < n; mu++) {
                    float pop = 0.0f;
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
        float *amat = gdft_take_zeros((size_t)dim * dim * sizeof(float));
        float *rhs = gdft_take_zeros((size_t)dim * sizeof(float));
        if (amat && rhs) {
            static const float DIRS[14][3] = {
                { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 },
                { 0.577f, 0.577f, 0.577f }, { -0.577f, 0.577f, 0.577f }, { 0.577f, -0.577f, 0.577f },
                { 0.577f, 0.577f, -0.577f }, { -0.577f, -0.577f, 0.577f }, { -0.577f, 0.577f, -0.577f },
                { 0.577f, -0.577f, -0.577f }, { -0.577f, -0.577f, -0.577f }
            };
            const float scale = (job->prop_flags & GDFT_PROP_MK) ? _POP_MK_SCALE : 1.0f;
            const float *xyz = m->xyz_f;
            for (int a = 0; a < natm; a++) {
                const float ra = (m->z[a] >= 1 && m->z[a] <= 18 ? _VDW_R[m->z[a] - 1] : 1.8f) * 1.8897259886f * scale;
                for (int d = 0; d < 14; d++) {
                    const float gx = xyz[3 * a] + ra * DIRS[d][0];
                    const float gy = xyz[3 * a + 1] + ra * DIRS[d][1];
                    const float gz = xyz[3 * a + 2] + ra * DIRS[d][2];
                    float vref = 0.0f;
                    for (int b = 0; b < natm; b++) {
                        const float dx = gx - xyz[3 * b], dy = gy - xyz[3 * b + 1], dz = gz - xyz[3 * b + 2];
                        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
                        vref += q_mul[b] / (r > 0.5f ? r : 0.5f);
                    }
                    for (int i = 0; i < natm; i++) {
                        const float dxi = gx - xyz[3 * i], dyi = gy - xyz[3 * i + 1], dzi = gz - xyz[3 * i + 2];
                        const float ri = 1.0f / fmaxf(sqrtf(dxi * dxi + dyi * dyi + dzi * dzi), 0.5f);
                        rhs[i] += vref * ri;
                        for (int j = 0; j < natm; j++) {
                            const float dxj = gx - xyz[3 * j], dyj = gy - xyz[3 * j + 1], dzj = gz - xyz[3 * j + 2];
                            const float rj = 1.0f / fmaxf(sqrtf(dxj * dxj + dyj * dyj + dzj * dzj), 0.5f);
                            amat[i * dim + j] += ri * rj;
                        }
                    }
                }
            }
            float qtot = 0.0f;
            for (int a = 0; a < natm; a++) {
                amat[a * dim + natm] = 1.0f;
                amat[natm * dim + a] = 1.0f;
                amat[a * dim + a] += _POP_ESP_RIDGE;
                qtot += q_mul[a];
            }
            rhs[natm] = qtot;
            for (int k = 0; k < dim; k++) {
                int piv = k;
                for (int r = k + 1; r < dim; r++)
                    if (fabsf(amat[r * dim + k]) > fabsf(amat[piv * dim + k]))
                        piv = r;
                if (piv != k) {
                    for (int c = k; c < dim; c++) {
                        float t = amat[k * dim + c];
                        amat[k * dim + c] = amat[piv * dim + c];
                        amat[piv * dim + c] = t;
                    }
                    float t = rhs[k];
                    rhs[k] = rhs[piv];
                    rhs[piv] = t;
                }
                if (fabsf(amat[k * dim + k]) > _POP_ESP_PIVOT) {
                    for (int r = k + 1; r < dim; r++) {
                        const float f = amat[r * dim + k] / amat[k * dim + k];
                        for (int c = k + 1; c < dim; c++)
                            amat[r * dim + c] -= f * amat[k * dim + c];
                        rhs[r] -= f * rhs[k];
                    }
                }
            }
            for (int k = dim - 1; k >= 0; k--) {
                float s = rhs[k];
                for (int c = k + 1; c < dim; c++)
                    s -= amat[k * dim + c] * rhs[c];
                rhs[k] = fabsf(amat[k * dim + k]) > _POP_ESP_PIVOT ? s / amat[k * dim + k] : 0.0f;
            }
            for (int a = 0; a < natm; a++)
                spec->pop_chg[a] = (double)rhs[a];
        }
    }
    gdft_arena_free(mark);
    return 0;
}
