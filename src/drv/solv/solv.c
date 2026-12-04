/* Polarizable continuum solvation: a switching-Gaussian cavity on UFF (default), Bondi, or SMD radii with
 * Lebedev spheres, the conductor (CPCM) or integral-equation (IEFPCM) surface response, and its Fock
 * contribution and nuclear gradient. */
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft_hint.h"
#include "../tbls.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

/* UFF van der Waals radii in angstrom, from hydrogen to krypton, and their scale in the cavity.
 * PySCF-harness mirror note (tests/solv_pyscf.py): pyscf/solvent/pcm.py PCM.build passes
 * radii_table straight to gen_surface, which indexes rad[atomic_number] with coords in bohr --
 * so the harness table must be keyed by int Z with values in bohr (angstrom / BOHR). The engine
 * table here correctly stays in angstrom (BOHR_ANG applied at the cavity build below). */
static const float UFF_RADII[102] = {
    1.4430f, 1.1810f, 1.2255f, 1.3725f, 2.0415f, 1.9255f, 1.8300f, 1.7500f, 1.6820f, 1.6215f,
    1.4915f, 1.5105f, 2.2495f, 2.1475f, 2.0735f, 2.0175f, 1.9735f, 1.9340f, 1.9060f, 1.6995f,
    1.6475f, 1.5875f, 1.5720f, 1.5115f, 1.4805f, 1.4560f, 1.4360f, 1.4170f, 1.7475f, 1.3815f,
    2.1915f, 2.1400f, 2.1150f, 2.1025f, 2.0945f, 2.0705f, 2.0570f, 1.8205f, 1.6725f, 1.5620f,
    1.5825f, 1.5260f, 1.4990f, 1.4815f, 1.4645f, 1.4495f, 1.5740f, 1.4240f, 2.2315f, 2.1960f,
    2.2100f, 2.2350f, 2.2500f, 2.2020f, 2.2585f, 1.8515f, 1.7610f, 1.7780f, 1.8030f, 1.7875f,
    1.7735f, 1.7600f, 1.7465f, 1.6840f, 1.7255f, 1.7140f, 1.7045f, 1.6955f, 1.6870f, 1.6775f,
    1.8200f, 1.5705f, 1.5850f, 1.5345f, 1.4770f, 1.5600f, 1.4200f, 1.3770f, 1.6465f, 1.3525f,
    2.1735f, 2.1485f, 2.1850f, 2.3545f, 2.3750f, 2.3825f, 2.4500f, 1.8385f, 1.7390f, 1.6980f,
    1.7120f, 1.6975f, 1.7120f, 1.7120f, 1.6905f, 1.6630f, 1.6695f, 1.6565f, 1.6495f, 1.6430f,
    1.6370f, 1.6240f
};
static const float RADII_SCALE = 1.1f;
/* the Gaussian charge exponent of the 194-point rule and the switching parameters of Lange and Herbert */
static const float ZETA_194 = 4.90337644248f, SWIG_POINTS = 14.0f, SWIG_OFFSET = 1.0f / 28.0f;
static const float SWITCH_CUT = 1e-8f, WEIGHT_CUT = 1e-16f;
/* degenerate sphere radius (bohr) for NSph-capped or SphereOnH-dropped sources: switching-inert
 * (SWIG s >> 1, ISWIG fac = 1) and owning no points, so excluded entries are never read uninitialized */
static const float SKIP_RAD = 1e-30f;
/* surface integrals are kept in memory below this size and recomputed in blocks of it above */
static const int64_t INT_BYTES = (int64_t)512 << 20;

double gdft_solv_radius(int z) { return z >= 1 && z <= 102 ? (double)UFF_RADII[z - 1] : 0.0; }

/* SCRF epsilon floor: a static permittivity below vacuum is unphysical and rejected loudly in gdft_solv_open
 * (eps == 0 means gas phase, which never opens a continuum); eps_inf <= 0 falls back to eps. */
static const double _solv_eps_min = 1.0;

/* Bondi (1964) van der Waals radii in angstrom, hydrogen to krypton, as in the SMD table of smd.c. */
static const float _solv_bondi[102] = {
    1.20f, 1.40f, 1.82f, 1.53f, 1.92f, 1.70f, 1.55f, 1.52f, 1.47f, 1.54f,
    2.27f, 1.73f, 1.84f, 2.10f, 1.80f, 1.80f, 1.75f, 1.88f, 2.75f, 2.31f,
    2.16f, 1.87f, 1.79f, 1.89f, 1.97f, 1.94f, 1.92f, 1.84f, 1.86f, 2.10f,
    1.87f, 2.11f, 1.85f, 1.90f, 1.85f, 2.02f, 3.03f, 2.49f, 2.19f, 1.86f,
    2.07f, 2.09f, 2.09f, 2.07f, 1.95f, 2.02f, 2.03f, 2.30f, 1.93f, 2.17f,
    2.06f, 2.06f, 1.98f, 2.16f, 3.43f, 2.68f, 2.40f, 2.35f, 2.39f, 2.29f,
    2.36f, 2.29f, 2.33f, 2.37f, 2.21f, 2.29f, 2.16f, 2.35f, 2.27f, 2.42f,
    2.21f, 2.12f, 2.17f, 2.10f, 2.17f, 2.16f, 2.02f, 2.09f, 2.17f, 2.09f,
    1.96f, 2.02f, 2.07f, 1.97f, 2.02f, 2.20f, 3.48f, 2.83f, 2.60f, 2.37f,
    2.43f, 2.40f, 2.21f, 2.43f, 2.44f, 2.45f, 2.44f, 2.45f, 2.45f, 2.45f,
    2.46f, 2.46f
};

/* Unscaled cavity radius in angstrom for element z: UFF by default, Bondi, or the SMD Coulomb radius;
 * unknown elements and models fall back to UFF and 0.0 respectively; the caller applies the Alpha/OFac scale. */
double gdft_solv_radius_model(int model, int z, double alpha) {
    if (z < 1 || z > 102)
        return 0.0;
    if (model == GDFT_SOLV_RADII_BONDI)
        return (double)_solv_bondi[z - 1];
    if (model == GDFT_SOLV_RADII_SMD)
        return gdft_smd_radius(z, alpha);
    return (double)UFF_RADII[z - 1];
}

/* Reaction-field prefactor f(eps): (eps - 1)/eps for the conductor (CPCM/COSMO), (eps - 1)/(eps + 1) for
 * IEFPCM, the Onsager 2(eps-1)/(2eps+1) and COSMO-RS (eps-1)/(eps+0.5) forms for scrf_mode 4/5; the caller
 * rejects eps below vacuum. Route Eps=/Dielectric= override job->eps, EpsInf= job->eps_inf. */
double gdft_solv_feps(double eps, int cpcm, int scrf_mode) {
    if (scrf_mode == 5)
        return (eps - 1.0) / (eps + 0.5);
    if (scrf_mode == 4)
        return 2.0 * (eps - 1.0) / (2.0 * eps + 1.0);
    return cpcm ? (eps - 1.0) / eps : (eps - 1.0) / (eps + 1.0);
}

/* angstrom cavity radius honoring the staged Radii model (GDFT_SOLV_RADII_*) and Alpha/OFac scale fields:
 * zero model and non-positive scale keep the engine defaults (unscaled SMD Coulomb radius, else RADII_SCALE
 * times UFF), so the cavity default branch below reproduces the historical expressions bit-for-bit.
 * Non-static for test_pcm.c pins; moves to gdft_drv.h once headers reopen (frozen this round). */
float gdft_solv_cavity_radius(int model, int z, double alpha, double scale, int smd, double a0) {
    if (!model && !(scale > 0.0) && !(a0 != 0.0)) {
        if (smd)
            return (float)gdft_smd_radius(z, alpha);
        return RADII_SCALE * (float)gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, z, alpha);
    }
    const int eff = model ? model : (smd ? GDFT_SOLV_RADII_SMD : GDFT_SOLV_RADII_UFF);
    /* SMD keeps its unscaled Coulomb radius unless an explicit scale arrives; UFF keeps RADII_SCALE */
    const float scl = scale > 0.0 ? (float)scale : (smd && !model ? 1.0f : RADII_SCALE);
    return scl * (float)gdft_solv_radius_model(eff, z, alpha) + (float)a0;
}

/* effective atom-centered sphere count for staged NSph: non-positive or >= natm keeps every sphere */
int gdft_solv_nsph_eff(int field, int natm) {
    return field > 0 && field < natm ? field : natm;
}
/* 1 when element z keeps a cavity sphere under staged SphereOnH: a nonzero flag drops hydrogen spheres only */
int gdft_solv_has_sphere(int z, int flag) {
    return flag && z == 1 ? 0 : 1;
}
/* effective ExtraSph count: positive count with both geometry arrays present, else none (never derefs null) */
int gdft_solv_nextra_eff(int n, const double *xyz, const double *rad) {
    return n > 0 && xyz && rad ? n : 0;
}
/* staged Surface switching selector: 0 SWIG (default), nonzero ISWIG; every value runs a real kernel */
int gdft_solv_surface_mode(int field) {
    return field ? 1 : 0;
}
/* staged RMin floor on cavity radii: non-positive floor keeps the radius (default, no floor); the floor
 * arrives in angstrom and the radius lives in bohr. Non-static for test_pcm.c pins. */
float gdft_solv_floor_radius(float r, double floor_ang) {
    if (!(floor_ang > 0.0))
        return r;
    const float fl = (float)(floor_ang * BOHR_ANG);
    return r < fl ? fl : r;
}

/* SCRF external-iteration stop (route MaxExtIt/MxIter caps, QConv/PDens thresholds): done once the cycle cap
 * is reached or both the charge residual dq and the polarization-density residual dp clear their thresholds.
 * The defaults below are gdft-chosen fallbacks until the route wires explicit values. */
static const int _solv_dflt_maxit = 50;
static const double _solv_dflt_qconv = 1e-8, _solv_dflt_pdens = 1e-8;

int gdft_solv_extit_done(int cycle, int maxit, double dq, double qconv, double dp, double pdens) {
    if (maxit <= 0)
        maxit = _solv_dflt_maxit;
    if (!(qconv > 0.0))
        qconv = _solv_dflt_qconv;
    if (!(pdens > 0.0))
        pdens = _solv_dflt_pdens;
    if (cycle + 1 >= maxit)
        return 1;
    return dq < qconv && dp < pdens;
}

struct gdft_solv {
    int64_t n, nsh, natm, np, block;
    int cpcm, smd, nthreads;
    int radii_model; /* staged SCRF Radii model (GDFT_SOLV_RADII_*); 0 keeps the engine default */
    float radii_scale; /* staged SCRF Alpha/OFac scale; 0 keeps RADII_SCALE */
    double a0; /* staged SCRF A0 radii offset in angstrom; 0 keeps the current surface */
    double rmin; /* staged SCRF RMin floor in angstrom; 0 keeps no floor */
    int nsph, sphere_on_h, surface, nextra; /* staged NSph/SphereOnH/Surface/ExtraSph; 0 keeps defaults */
    const double *exyz, *exrad; /* borrowed ExtraSph centers/radii in angstrom; null keeps none */
    float scl, scl_inf; /* static and optical (eps - 1) / eps (CPCM) or (eps - 1) / (eps + 1) (IEFPCM) */
    double smd_a;
    const gdft_blas *bl;
    const gdft_cint *ci;
    float *pts, *nrms, *expn, *rad, *areas, *sw, *ratios, *curv, *diag_slope, *area_slope;
    float *ctrs, *chg, *coul, *dl, *lu, *lu_inf;
    int64_t *own, *piv, *piv_inf, *offs, *aux_sh;
    int *atm, *bas;
    double *env, *vnuc, *volt, *volt_work, *charges;
    float *ints; /* (n, n, np) when kept */
    float *ones;
    /* per-cycle buffers: potential and charges in float32, the symmetrized response and uncached integrals */
    float *volt_f, *chg_f, *back, *work;
    void *opt;
};

void gdft_solv_close(struct gdft_solv *s) {
    if (!s)
        return;
    if (s->opt)
        s->ci->opt_del(&s->opt);
    free(s->pts), free(s->nrms), free(s->expn), free(s->rad), free(s->areas), free(s->sw), free(s->ratios);
    free(s->curv), free(s->diag_slope), free(s->area_slope), free(s->ctrs), free(s->chg), free(s->coul), free(s->dl);
    free(s->lu), free(s->lu_inf), free(s->own), free(s->piv), free(s->piv_inf), free(s->offs), free(s->atm), free(s->bas), free(s->env), free(s->vnuc);
    free(s->volt), free(s->volt_work), free(s->charges), free(s->ints), free(s->ones);
    free(s->volt_f), free(s->chg_f), free(s->back), free(s->work);
    free(s);
}

/* the kept points of the cavity spheres, with their switching values. Staged NSph/SphereOnH/ExtraSph/Surface
 * generalize the sphere list and the switching kernel; every default reproduces the historical fixed 194-point
 * SWIG cavity bit-for-bit (equal inputs into the same kernels, verbatim radius expressions, dense indexing) */
static int cavity(struct gdft_solv *s, const gdft_mol *m) {
    const int natm = m->natm;
    const int nsph = gdft_solv_nsph_eff(s->nsph, natm);
    const int64_t nsrc = (int64_t)natm + s->nextra;
    const int64_t cap = nsrc * LEB_N;
    float *pts = malloc((size_t)(3 * cap) * sizeof(float)), *sw = malloc((size_t)cap * sizeof(float));
    /* the switching kernel writes only the pairs within a switching shell */
    float *ratios = calloc((size_t)(cap * nsrc), sizeof(float)), *curv = calloc((size_t)(cap * nsrc), sizeof(float));
    int64_t *own = malloc((size_t)cap * sizeof(int64_t));
    float *radius = malloc((size_t)nsrc * sizeof(float)), *inner = malloc((size_t)nsrc * sizeof(float));
    float *width = malloc((size_t)nsrc * sizeof(float));
    /* extended centers for the switching call only when extra spheres exist; per-point ISWIG exponents */
    float *xctrs = s->nextra ? malloc((size_t)(3 * nsrc) * sizeof(float)) : NULL;
    float *expn_full = s->surface ? malloc((size_t)cap * sizeof(float)) : NULL;
    int status = !pts || !sw || !ratios || !curv || !own || !radius || !inner || !width
        || (s->nextra && !xctrs) || (s->surface && !expn_full);
    const int radii_dflt = !s->radii_model && !(s->radii_scale > 0.0f) && !(s->a0 != 0.0);
    int64_t npt = 0;
    for (int a = 0; a < natm && !status; a++) {
        const int z = m->z[a];
        if (!s->smd && (z < 1 || z > 36)) {
            status = 1;
            break;
        }
        /* capped or H-dropped sources keep switching-inert degenerate entries (never read uninitialized) and
         * own no points; ownership stays atom-indexed so gradients map to the true parent atom */
        if (a >= nsph || !gdft_solv_has_sphere(z, s->sphere_on_h)) {
            radius[a] = SKIP_RAD;
            width[a] = radius[a] * sqrtf(SWIG_POINTS / (float)LEB_N);
            const float ratio_sk = radius[a] / width[a];
            inner[a] = radius[a] - (0.5f + ratio_sk - sqrtf(ratio_sk * ratio_sk - SWIG_OFFSET)) * width[a];
            continue;
        }
        if (radii_dflt)
            radius[a] = s->smd ? (float)(gdft_smd_radius(z, s->smd_a) * BOHR_ANG)
                               : RADII_SCALE * (float)gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, z, s->smd_a) * (float)BOHR_ANG;
        else
            radius[a] = gdft_solv_cavity_radius(s->radii_model, z, s->smd_a, s->radii_scale, s->smd, s->a0) * (float)BOHR_ANG;
        /* staged RMin floor; default 0 returns the radius unchanged (bit-identical) */
        radius[a] = gdft_solv_floor_radius(radius[a], s->rmin);
        width[a] = radius[a] * sqrtf(SWIG_POINTS / (float)LEB_N);
        const float ratio = radius[a] / width[a];
        inner[a] = radius[a] - (0.5f + ratio - sqrtf(ratio * ratio - SWIG_OFFSET)) * width[a];
        if (xctrs)
            for (int x = 0; x < 3; x++)
                xctrs[3 * a + x] = s->ctrs[3 * a + x];
        for (int k = 0; k < LEB_N; k++) {
            const int64_t p = npt++;
            own[p] = a;
            for (int x = 0; x < 3; x++)
                pts[3 * p + x] = s->ctrs[3 * a + x] + radius[a] * LEB_PTS[k][x];
            if (expn_full)
                expn_full[p] = ZETA_194 / (radius[a] * sqrtf(LEB_PTS[k][3]));
        }
    }
    /* fixed extra spheres: centers and radii arrive in angstrom, convert to bohr once here */
    for (int e = 0; e < s->nextra && !status; e++) {
        /* non-positive extra radii collapse to the inert degenerate sphere rather than garbage switching */
        const float er = (float)(s->exrad[e] * BOHR_ANG);
        radius[natm + e] = gdft_solv_floor_radius(er > 0.0f ? er : SKIP_RAD, s->rmin);
        width[natm + e] = radius[natm + e] * sqrtf(SWIG_POINTS / (float)LEB_N);
        const float ratio = radius[natm + e] / width[natm + e];
        inner[natm + e] = radius[natm + e] - (0.5f + ratio - sqrtf(ratio * ratio - SWIG_OFFSET)) * width[natm + e];
        if (xctrs)
            for (int x = 0; x < 3; x++)
                xctrs[3 * (natm + e) + x] = (float)(s->exyz[3 * e + x] * BOHR_ANG);
        for (int k = 0; k < LEB_N; k++) {
            const int64_t p = npt++;
            own[p] = natm + e;
            for (int x = 0; x < 3; x++)
                pts[3 * p + x] = xctrs[3 * (natm + e) + x] + radius[natm + e] * LEB_PTS[k][x];
            if (expn_full)
                expn_full[p] = ZETA_194 / (radius[natm + e] * sqrtf(LEB_PTS[k][3]));
        }
    }
    const int64_t full = npt;
    const float *c_ctrs = s->nextra ? xctrs : s->ctrs;
    if (!status) {
        if (!s->surface)
            gdft_swig_sw(pts, own, c_ctrs, inner, width, SWITCH_CUT, full, nsrc, s->nthreads, sw, ratios, curv);
        else
            gdft_iswig_sw(pts, own, c_ctrs, radius, expn_full, SWITCH_CUT, full, nsrc, s->nthreads, sw, ratios, curv);
    }
    int64_t np = 0;
    for (int64_t p = 0; p < full && !status; p++)
        np += LEB_PTS[p % LEB_N][3] * sw[p] > WEIGHT_CUT;
    status |= !np;
    if (!status) {
        s->np = np;
        s->pts = malloc((size_t)(3 * np) * sizeof(float)), s->nrms = malloc((size_t)(3 * np) * sizeof(float));
        s->expn = malloc((size_t)np * sizeof(float)), s->rad = malloc((size_t)np * sizeof(float));
        s->areas = malloc((size_t)np * sizeof(float)), s->sw = malloc((size_t)np * sizeof(float));
        s->ratios = malloc((size_t)(np * natm) * sizeof(float)), s->curv = malloc((size_t)(np * natm) * sizeof(float));
        s->diag_slope = malloc((size_t)np * sizeof(float)), s->area_slope = malloc((size_t)np * sizeof(float));
        s->own = malloc((size_t)np * sizeof(int64_t));
        status = !s->pts || !s->nrms || !s->expn || !s->rad || !s->areas || !s->sw || !s->ratios || !s->curv || !s->diag_slope || !s->area_slope || !s->own;
    }
    for (int64_t p = 0, k = 0; p < full && !status; p++) {
        const float *rule = LEB_PTS[p % LEB_N];
        if (!(rule[3] * sw[p] > WEIGHT_CUT))
            continue;
        const float r = radius[own[p]];
        for (int x = 0; x < 3; x++)
            s->pts[3 * k + x] = pts[3 * p + x], s->nrms[3 * k + x] = rule[x];
        /* fixed extra spheres parent to no atom: their point rows never remap (see the guarded sites) */
        s->own[k] = own[p] < natm ? own[p] : -1, s->rad[k] = r, s->sw[k] = sw[p];
        s->expn[k] = ZETA_194 / (r * sqrtf(rule[3]));
        s->area_slope[k] = rule[3] * r * r, s->areas[k] = s->area_slope[k] * sw[p];
        s->diag_slope[k] = -s->expn[k] * sqrtf(2.0f / (float)M_PI) / (sw[p] * sw[p]);
        if (!s->nextra) {
            memcpy(s->ratios + k * natm, ratios + p * natm, (size_t)natm * sizeof(float));
            memcpy(s->curv + k * natm, curv + p * natm, (size_t)natm * sizeof(float));
        } else {
            for (int64_t a = 0; a < natm; a++) {
                s->ratios[k * natm + a] = ratios[p * nsrc + a];
                s->curv[k * natm + a] = curv[p * nsrc + a];
            }
        }
        k++;
    }
    free(pts), free(sw), free(ratios), free(curv), free(own), free(radius), free(inner), free(width);
    free(xctrs), free(expn_full);
    return status ? -1 : 0;
}

/* S and, for IEFPCM, D and the factored system S - scl / (2 pi) D A S */
static int surface(struct gdft_solv *s) {
    const int64_t np = s->np;
    s->coul = malloc((size_t)(np * np) * sizeof(float)), s->lu = malloc((size_t)(np * np) * sizeof(float));
    s->dl = s->cpcm ? NULL : malloc((size_t)(np * np) * sizeof(float));
    s->piv = malloc((size_t)np * sizeof(int64_t));
    float *sys = s->cpcm ? NULL : malloc((size_t)(np * np) * sizeof(float));
    if (!s->coul || !s->lu || !s->piv || (!s->cpcm && (!s->dl || !sys)))
        return free(sys), -1;
    gdft_coul_op(s->pts, s->expn, s->sw, np, s->nthreads, s->coul);
    if (!s->cpcm) {
        gdft_dl_op(s->pts, s->nrms, s->expn, s->rad, np, s->nthreads, s->dl);
        gdft_pcm_system(s->bl, np, s->coul, s->dl, s->areas, s->scl / (2.0f * (float)M_PI), sys);
    }
    const int status = gdft_pcm_fac(s->bl, np, s->cpcm ? s->coul : sys, s->lu, s->piv);
    free(sys);
    return status ? -1 : 0;
}

/* the libcint tables with one s Gaussian of unit charge at every surface point behind the orbital shells */
static int charges_basis(struct gdft_solv *s, const gdft_job *job, const gdft_mol *m) {
    const int64_t np = s->np, natm = m->natm, nsh = m->nbas + np;
    int64_t env_len = m->env_len;
    s->nsh = nsh;
    s->atm = calloc((size_t)((natm + np) * ATM_SLOTS), sizeof(int));
    s->bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    s->env = calloc((size_t)(env_len + 5 * np), sizeof(double));
    s->offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    if (!s->atm || !s->bas || !s->env || !s->offs)
        return -1;
    memcpy(s->atm, m->atm, (size_t)(natm * ATM_SLOTS) * sizeof(int));
    memcpy(s->bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(s->env, m->env, (size_t)env_len * sizeof(double));
    memcpy(s->offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    s->offs[m->nbas] = s->n;
    for (int64_t p = 0; p < np; p++) {
        int *atm = s->atm + (natm + p) * ATM_SLOTS, *bas = s->bas + (m->nbas + p) * BAS_SLOTS;
        atm[PTR_COORD] = (int)env_len;
        for (int x = 0; x < 3; x++)
            s->env[env_len++] = (double)s->pts[3 * p + x];
        const double alpha = (double)s->expn[p] * (double)s->expn[p];
        bas[ATOM_OF] = (int)(natm + p), bas[NPRIM_OF] = 1, bas[NCTR_OF] = 1;
        bas[PTR_EXP] = (int)env_len, s->env[env_len++] = alpha;
        /* unit charge: libcint multiplies an s function by 1 / (2 sqrt(pi)) */
        bas[PTR_COEFF] = (int)env_len, s->env[env_len++] = 2.0 * alpha * sqrt(alpha) / M_PI;
        s->offs[m->nbas + p + 1] = s->n + p + 1;
    }
    job->ci->opt_eri3c(&s->opt, s->atm, (int)(natm + np), s->bas, (int)nsh, s->env);
    return 0;
}

/* (comp, n, n, nb) integrals of the points [p0, p0 + nb) */
static void surface_ints(const struct gdft_solv *s, const gdft_mol *m, int64_t fn, void *opt, int64_t comp,
    int64_t p0, int64_t nb, float *out) {
    const int64_t n = s->n, ao[2] = { 0, m->nbas }, aux[2] = { m->nbas + p0, m->nbas + p0 + nb };
    const int natm = m->natm + (int)s->np;
    const int64_t wsize = gdft_query_work(fn, 3, s->atm, natm, s->bas, (int)s->nsh, s->env);
    memset(out, 0, (size_t)(comp * n * n * nb) * sizeof(float));
    gdft_3c_deriv(fn, (int64_t)opt, wsize, out, s->offs, ao, aux, comp, n, nb, comp == 1, s->ones, s->ones, 0.0, s->atm,
        natm, s->bas, s->nsh, s->env, s->nthreads, 0);
    if (comp == 1)
        gdft_3c_mirror(out, 1, n, nb, 0, s->nthreads);
}

struct gdft_solv *gdft_solv_open(const gdft_job *job, const gdft_mol *m) {
    struct gdft_solv *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    const int natm = m->natm;
    const double eps = job->eps, eps_inf = job->eps_inf > 0.0 ? job->eps_inf : eps;
    s->n = m->nao, s->natm = natm, s->nthreads = job->nthreads, s->bl = job->bl, s->ci = job->ci;
    s->cpcm = job->cpcm, s->smd = job->smd, s->smd_a = job->smd_a;
    s->radii_model = job->solv_radii_model, s->radii_scale = (float)job->solv_radii_scale;
    s->a0 = job->solv_a0, s->nsph = job->solv_nsph, s->sphere_on_h = job->solv_sphere_on_h;
    s->rmin = job->solv_rmin;
    s->surface = gdft_solv_surface_mode(job->solv_surface);
    s->nextra = gdft_solv_nextra_eff(job->solv_nextra, job->solv_extra_xyz, job->solv_extra_rad);
    s->exyz = job->solv_extra_xyz, s->exrad = job->solv_extra_rad;
    /* isodensity cavities (ExternalIteration, SCIPCM, IPCM) are not implemented: fail loudly rather than
     * silently running IEFPCM on a fixed cavity. */
    if (!s->smd && job->scrf_mode >= 1 && job->scrf_mode <= 3) {
        gdft_solv_close(s);
        return NULL;
    }
    /* a static permittivity below vacuum (including NaN) is unphysical; gas phase never opens a continuum. */
    if (!(eps >= _solv_eps_min)) {
        gdft_solv_close(s);
        return NULL;
    }
    s->scl = (float)gdft_solv_feps(eps, s->cpcm, job->scrf_mode);
    s->scl_inf = (float)gdft_solv_feps(eps_inf, s->cpcm, job->scrf_mode);
    s->ctrs = malloc((size_t)(3 * natm) * sizeof(float)), s->chg = malloc((size_t)natm * sizeof(float));
    int status = !s->ctrs || !s->chg;
    for (int a = 0; a < natm && !status; a++) {
        for (int x = 0; x < 3; x++)
            s->ctrs[3 * a + x] = m->xyz_f[3 * a + x];
        s->chg[a] = (float)m->zval[a];
    }
    status = status || cavity(s, m) || surface(s) || charges_basis(s, job, m);
    if (!status) {
        const int64_t np = s->np, nn = s->n * s->n;
        s->block = INT_BYTES / (4 * nn * (int64_t)sizeof(float));
        if (s->block < 1)
            s->block = 1;
        if (s->block > np)
            s->block = np;
        s->ones = malloc((size_t)(m->nbas * m->nbas + np) * sizeof(float));
        s->vnuc = malloc((size_t)np * sizeof(double)), s->volt = malloc((size_t)np * sizeof(double));
        s->volt_work = malloc((size_t)np * sizeof(double)), s->charges = malloc((size_t)np * sizeof(double));
        float *vnuc = malloc((size_t)np * sizeof(float));
        status = !s->ones || !s->vnuc || !s->volt || !s->volt_work || !s->charges || !vnuc;
        if (!status) {
            for (int64_t e = 0; e < m->nbas * m->nbas + np; e++)
                s->ones[e] = 1.0f;
            gdft_nuc_vpot(s->pts, s->expn, s->ctrs, s->chg, np, natm, s->nthreads, vnuc);
            for (int64_t p = 0; p < np; p++)
                s->vnuc[p] = (double)vnuc[p];
        }
        free(vnuc);
        if (!status && s->block == np && nn * np * (int64_t)sizeof(float) <= INT_BYTES) {
            s->ints = malloc((size_t)(nn * np) * sizeof(float));
            if (s->ints)
                surface_ints(s, m, s->ci->eri3c, s->opt, 1, 0, np, s->ints);
        }
        if (!status) {
            s->volt_f = malloc((size_t)np * sizeof(float)), s->chg_f = malloc((size_t)np * sizeof(float));
            s->back = malloc((size_t)np * sizeof(float));
            s->work = s->ints ? NULL : malloc((size_t)(nn * s->block) * sizeof(float));
            status = !s->volt_f || !s->chg_f || !s->back || (!s->ints && !s->work);
        }
    }
    if (status)
        gdft_solv_close(s), s = NULL;
    return s;
}

/* apparent surface charges of a surface potential: -scl S^-1 v for the conductor, otherwise the symmetrized
 * K^-1 R v of the integral equation */
static int respond_with(const struct gdft_solv *s, float scl, const float *lu, const int64_t *piv, const float *volt,
    float *charges) {
    const int64_t np = s->np;
    if (s->cpcm) {
        for (int64_t p = 0; p < np; p++)
            charges[p] = -scl * volt[p];
        return gdft_pcm_solve(s->bl, np, 1, lu, piv, charges, 0);
    }
    float *back = s->back;
    memcpy(charges, volt, (size_t)np * sizeof(float));
    gdft_pcm_apply(s->bl, np, 1, s->dl, s->areas, scl, 0, charges);
    memcpy(back, volt, (size_t)np * sizeof(float));
    int status = gdft_pcm_solve(s->bl, np, 1, lu, piv, charges, 0);
    status |= gdft_pcm_solve(s->bl, np, 1, lu, piv, back, 1);
    gdft_pcm_apply(s->bl, np, 1, s->dl, s->areas, scl, 1, back);
    for (int64_t p = 0; p < np; p++)
        charges[p] = 0.5f * (charges[p] + back[p]);
    return status ? -1 : 0;
}

static int respond(const struct gdft_solv *s, const float *volt, float *charges) {
    return respond_with(s, s->scl, s->lu, s->piv, volt, charges);
}

/* The surface potential, charges and Fock contribution belong to the SCF fixed point and accumulate in double, the
 * exception of that state to the float32 rule. */
int gdft_solv_fock(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *fock, double *energy) {
    GDFT_SPAN_FN("drv");
    const int64_t n = s->n, nn = n * n, np = s->np;
    float *work = s->work, *volt = s->volt_f, *chg = s->chg_f;
    float *dens_f = malloc((size_t)nn * sizeof(float));
    float *tmp_f = malloc((size_t)(nn > np ? nn : np) * sizeof(float));
    int status = !dens_f || !tmp_f;
    for (int64_t e = 0; e < nn && !status; e++)
        dens_f[e] = (float)dens[e];
    const int prev_thr = (s->bl->get_threads && s->nthreads > 1) ? s->bl->get_threads() : 0;
    if (prev_thr > 0)
        s->bl->set_threads(s->nthreads);
    for (int64_t p0 = 0; p0 < np && !status; p0 += s->block) {
        const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
        const float *ints = s->ints;
        if (!ints)
            surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, work), ints = work;
        s->bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, 1, nn, -1.0f, ints, nb, dens_f, 1, 0.0f, tmp_f, 1);
        double *restrict out = s->volt + p0;
        for (int64_t p = 0; p < nb; p++)
            out[p] = s->vnuc[p0 + p] + (double)tmp_f[p];
    }
    for (int64_t p = 0; p < np && !status; p++)
        volt[p] = (float)s->volt[p];
    status = status || respond(s, volt, chg);
    double sum = 0.0;
    for (int64_t p = 0; p < np && !status; p++)
        s->charges[p] = (double)chg[p], sum += s->volt[p] * s->charges[p];
    if (!status)
        *energy = 0.5 * sum;
    for (int64_t p0 = 0; p0 < np && !status; p0 += s->block) {
        const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
        const float *ints = s->ints;
        if (!ints)
            surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, work), ints = work;
        s->bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nn, 1, nb, -1.0f, ints, nb, chg + p0, 1, 0.0f, tmp_f, 1);
        if (p0 == 0)
            for (int64_t e = 0; e < nn; e++)
                fock[e] = (double)tmp_f[e];
        else
            for (int64_t e = 0; e < nn; e++)
                fock[e] += (double)tmp_f[e];
    }
    if (prev_thr > 0)
        s->bl->set_threads(prev_thr);
    free(dens_f), free(tmp_f);
    return status ? -1 : 0;
}

/* non-equilibrium linear-response solvation potential added into pot (cnt, n, n) for symmetric transition densities;
 * route SCRF(NonEq)/TD(NonEqSolv) arrive as td_noneq=1 (td_eq=0, the default) while the ground-state SCF above
 * always uses the static scl, so a NonEq single point is bit-identical to equilibrium by construction. */
int gdft_solv_resp(struct gdft_solv *s, const gdft_mol *m, int64_t cnt, const double *dens, double *pot, int noneq) {
    GDFT_SPAN_FN("drv");
    const int64_t n = s->n, nn = n * n, np = s->np;
    if (noneq && !s->cpcm && !s->lu_inf) {
        float *sys = malloc((size_t)(np * np) * sizeof(float));
        s->lu_inf = malloc((size_t)(np * np) * sizeof(float));
        s->piv_inf = malloc((size_t)np * sizeof(int64_t));
        if (!sys || !s->lu_inf || !s->piv_inf) {
            free(sys), free(s->lu_inf), free(s->piv_inf);
            s->lu_inf = NULL, s->piv_inf = NULL;
            return -1;
        }
        gdft_pcm_system(s->bl, np, s->coul, s->dl, s->areas, s->scl_inf / (2.0f * (float)M_PI), sys);
        const int fail = gdft_pcm_fac(s->bl, np, sys, s->lu_inf, s->piv_inf);
        free(sys);
        if (fail)
            return -1;
    }
    const float scl = noneq ? s->scl_inf : s->scl;
    const float *lu = (s->cpcm || !noneq) ? s->lu : s->lu_inf;
    const int64_t *piv = (s->cpcm || !noneq) ? s->piv : s->piv_inf;
    float *work = s->work, *volt = s->volt_f, *chg = s->chg_f;
    for (int64_t c = 0; c < cnt; c++) {
        const double *dmat = dens + c * nn;
        double *out = pot + c * nn;
        memset(s->volt_work, 0, (size_t)np * sizeof(double));
        for (int64_t p0 = 0; p0 < np; p0 += s->block) {
            const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
            const float *ints = s->ints;
            if (!ints)
                surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, work), ints = work;
            double *restrict vp = s->volt_work + p0;
            const int nth = s->nthreads > 1 ? s->nthreads : 1;
            const size_t vp_stride = ((size_t)nb + 7u) & ~(size_t)7u;
            const gdft_mark vmark = gdft_arena_mark();
            double *vp_parts = gdft_take_zeros((size_t)nth * vp_stride * sizeof(double));
#pragma omp parallel num_threads(nth)
            {
                double *mine = vp_parts + (size_t)gdft_tid() * vp_stride;
#pragma omp for schedule(static) nowait
                for (int64_t e = 0; e < nn; e++) {
                    const double d = dmat[e];
                    const float *restrict row = ints + e * nb;
                    for (int64_t p = 0; p < nb; p++)
                        mine[p] -= d * (double)row[p];
                }
            }
            for (int t = 0; t < nth; t++) {
                const double *src = vp_parts + (size_t)t * vp_stride;
                for (int64_t p = 0; p < nb; p++)
                    vp[p] += src[p];
            }
            gdft_arena_free(vmark);
        }
        for (int64_t p = 0; p < np; p++)
            volt[p] = (float)s->volt_work[p];
        if (respond_with(s, scl, lu, piv, volt, chg))
            return -1;
        for (int64_t p0 = 0; p0 < np; p0 += s->block) {
            const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
            const float *ints = s->ints;
            if (!ints)
                surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, work), ints = work;
            const float *restrict q = chg + p0;
#pragma omp parallel for num_threads(s->nthreads) schedule(static)
            for (int64_t e = 0; e < nn; e++) {
                const float *restrict row = ints + e * nb;
                double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                for (int64_t p = 0; p < nb; p++)
                    acc += (double)(row[p] * q[p]);
                out[e] -= acc;
            }
        }
    }
    return 0;
}

/* derivative of the surface integrals: basis functions and points, contracted with the density and the charges */
static int ints_grad(const struct gdft_solv *s, const gdft_mol *m, const float *dens, const float *chg, float *grad) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    int64_t block = s->block / 3;
    if (block < 1)
        block = 1;
    float *work = malloc((size_t)(3 * nn * block) * sizeof(float));
    float *pts = calloc((size_t)(3 * np), sizeof(float)), *fns = calloc((size_t)(3 * n), sizeof(float));
    void *opt = NULL;
    if (!work || !pts || !fns)
        return free(work), free(pts), free(fns), -1;
    const int natm = m->natm + (int)np;
    s->ci->opt_iperi3c(&opt, s->atm, natm, s->bas, (int)s->nsh, s->env);
    for (int64_t p0 = 0; p0 < np; p0 += block) {
        const int64_t nb = np - p0 < block ? np - p0 : block;
        surface_ints(s, m, s->ci->iperi3c, opt, 3, p0, nb, work);
        for (int x = 0; x < 3; x++)
            for (int64_t mu = 0; mu < n; mu++) {
                float acc = 0.0f;
                for (int64_t nu = 0; nu < n; nu++) {
                    const float d = dens[mu * n + nu];
                    const float *restrict row = work + ((x * n + mu) * n + nu) * nb;
                    float *restrict out = pts + x * np + p0;
                    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
                    for (int64_t p = 0; p < nb; p++) {
                        out[p] += d * row[p];
                        sum += chg[p0 + p] * row[p];
                    }
                    acc += d * sum;
                }
                fns[x * n + mu] += acc;
            }
    }
    s->ci->opt_del(&opt);
    for (int x = 0; x < 3; x++) {
        for (int64_t mu = 0; mu < n; mu++)
            grad[3 * m->sh_atm[m->ao_sh[mu]] + x] += 2.0f * fns[x * n + mu];
        for (int64_t p = 0; p < np; p++)
            if (s->own[p] >= 0)
                grad[3 * s->own[p] + x] -= 2.0f * chg[p] * pts[x * np + p];
    }
    free(work), free(pts), free(fns);
    return 0;
}

/* derivative of scale * v1^T Q v2 at fixed surface potentials v1, v2 */
static int operator_grad_pair(const struct gdft_solv *s, float scale, float scl, const float *lu, const int64_t *piv,
    const float *v1, const float *q1, const float *v2, const float *q2, float *pt_rows,
    float *atom_rows) {
    const int64_t np = s->np;
    float *buf = calloc((size_t)(6 * np), sizeof(float)), *rows = malloc((size_t)(3 * np) * sizeof(float));
    if (!buf || !rows)
        return free(buf), free(rows), -1;
    float *first = buf, *wtd = buf + np, *second = buf + 2 * np;
    int status = 0;
    if (s->cpcm) {
        for (int64_t p = 0; p < np; p++)
            first[p] = scale * q1[p] / scl;
        gdft_coul_frc(s->pts, s->expn, first, q2, np, s->nthreads, pt_rows);
        for (int64_t p = 0; p < np; p++)
            wtd[p] = first[p] * q2[p] * s->diag_slope[p] * s->sw[p];
    } else {
        float *adj = buf + 3 * np, *left = buf + 4 * np, *sq = buf + 5 * np;
        const float fac = scl / (2.0f * (float)M_PI);
        memcpy(second, v2, (size_t)np * sizeof(float));
        gdft_pcm_apply(s->bl, np, 1, s->dl, s->areas, scl, 0, second);
        status = gdft_pcm_solve(s->bl, np, 1, lu, piv, second, 0);
        memcpy(adj, v1, (size_t)np * sizeof(float));
        status |= gdft_pcm_solve(s->bl, np, 1, lu, piv, adj, 1);
        gdft_pcm_mul(s->bl, np, s->dl, adj, 1.0f, 0.0f, 1, left);
        gdft_pcm_mul(s->bl, np, s->coul, second, 1.0f, 0.0f, 0, sq);
        for (int64_t p = 0; p < np; p++) {
            sq[p] += v2[p];
            first[p] = scale * (fac * s->areas[p] * left[p] - adj[p]);
        }
        gdft_coul_frc(s->pts, s->expn, first, second, np, s->nthreads, pt_rows);
        float *half = malloc((size_t)(2 * np) * sizeof(float));
        status |= !half;
        if (half) {
            for (int64_t p = 0; p < np; p++)
                half[p] = scale * adj[p], half[np + p] = fac * s->areas[p] * sq[p];
            gdft_dl_frc(s->pts, s->nrms, s->expn, half, half + np, np, s->nthreads, rows);
            for (int64_t e = 0; e < 3 * np; e++)
                pt_rows[e] += rows[e];
        }
        free(half);
        for (int64_t p = 0; p < np; p++)
            wtd[p] = (first[p] * second[p] * s->diag_slope[p] + scale * fac * left[p] * sq[p] * s->area_slope[p]) * s->sw[p];
    }
    if (!status)
        gdft_sw_grad(s->pts, s->own, s->ctrs, wtd, s->ratios, np, s->natm, atom_rows);
    free(buf), free(rows);
    return status ? -1 : 0;
}

static int operator_grad(const struct gdft_solv *s, const float *volt, const float *chg, float *pt_rows,
    float *atom_rows) {
    return operator_grad_pair(s, 0.5f, s->scl, s->lu, s->piv, volt, chg, volt, chg, pt_rows, atom_rows);
}

/* adds the gradient of the solvation energy at the converged total density; gdft_solv_fock ran for it */
int gdft_solv_grad(struct gdft_solv *s, const gdft_mol *m, const float *dens, double *grad) {
    GDFT_SPAN_FN("drv");
    const int64_t np = s->np, natm = s->natm;
    float *volt = malloc((size_t)np * sizeof(float)), *chg = malloc((size_t)np * sizeof(float));
    float *pt_rows = calloc((size_t)(9 * np), sizeof(float)), *atom_rows = calloc((size_t)(9 * natm), sizeof(float));
    int status = !volt || !chg || !pt_rows || !atom_rows;
    if (!status) {
        for (int64_t p = 0; p < np; p++)
            volt[p] = (float)s->volt[p], chg[p] = (float)s->charges[p];
        float *nuc_atom = atom_rows + 3 * natm, *nuc_pt = pt_rows + 3 * np, *total = atom_rows + 6 * natm;
        gdft_nuc_frc(s->pts, s->expn, s->ctrs, s->chg, chg, np, natm, nuc_atom, nuc_pt);
        status = operator_grad(s, volt, chg, pt_rows, atom_rows) || ints_grad(s, m, dens, chg, total);
        for (int64_t p = 0; p < np && !status; p++)
            if (s->own[p] < 0)
                continue;
            else
                for (int x = 0; x < 3; x++)
                    total[3 * s->own[p] + x] += pt_rows[3 * p + x] + nuc_pt[3 * p + x];
        for (int64_t e = 0; e < 3 * natm && !status; e++)
            grad[e] += (double)(total[e] + atom_rows[e] + nuc_atom[e]);
    }
    free(volt), free(chg), free(pt_rows), free(atom_rows);
    return status ? -1 : 0;
}

/* surface potential of an electronic density matrix (no nuclear charges) */
static void elec_volt(const struct gdft_solv *s, const gdft_mol *m, const float *dens, float *volt_f) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    memset(s->volt_work, 0, (size_t)np * sizeof(double));
    for (int64_t p0 = 0; p0 < np; p0 += s->block) {
        const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
        const float *ints = s->ints;
        if (!ints)
            surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, s->work), ints = s->work;
        double *restrict vp = s->volt_work + p0;
        const int nth = s->nthreads > 1 ? s->nthreads : 1;
        const size_t vp_stride = ((size_t)nb + 7u) & ~(size_t)7u;
        const gdft_mark vmark = gdft_arena_mark();
        double *vp_parts = gdft_take_zeros((size_t)nth * vp_stride * sizeof(double));
#pragma omp parallel num_threads(nth)
        {
            double *mine = vp_parts + (size_t)gdft_tid() * vp_stride;
#pragma omp for schedule(static) nowait
            for (int64_t e = 0; e < nn; e++) {
                const double d = (double)dens[e];
                const float *restrict row = ints + e * nb;
                for (int64_t p = 0; p < nb; p++)
                    mine[p] -= d * (double)row[p];
            }
        }
        for (int t = 0; t < nth; t++) {
            const double *src = vp_parts + (size_t)t * vp_stride;
            for (int64_t p = 0; p < nb; p++)
                vp[p] += src[p];
        }
        gdft_arena_free(vmark);
    }
    for (int64_t p = 0; p < np; p++)
        volt_f[p] = (float)s->volt_work[p];
}

/* adds excited-state solvation gradient contributions from relaxed difference density and singlet transition density */
int gdft_solv_grad_resp(struct gdft_solv *s, const gdft_mol *m, const float *d0, const float *diff, const float *sym,
    int triplet, double *grad) {
    GDFT_SPAN_FN("drv");
    const int64_t np = s->np, natm = s->natm;
    float *v0 = malloc((size_t)np * sizeof(float)), *q0 = malloc((size_t)np * sizeof(float));
    float *vd = malloc((size_t)np * sizeof(float)), *qd = malloc((size_t)np * sizeof(float));
    float *pt = calloc((size_t)(9 * np), sizeof(float)), *at = calloc((size_t)(9 * natm), sizeof(float));
    int status = !v0 || !q0 || !vd || !qd || !pt || !at;
    if (!status) {
        /* 1. ground-state cavity field (v0, q0) paired with relaxed difference density (vd, qd) */
        for (int64_t p = 0; p < np; p++)
            v0[p] = (float)s->volt[p], q0[p] = (float)s->charges[p];
        elec_volt(s, m, diff, vd);
        status = respond(s, vd, qd);
        if (!status) {
            gdft_nuc_frc(s->pts, s->expn, s->ctrs, s->chg, qd, np, natm, at + 3 * natm, pt + 3 * np);
            float *pt_t = calloc((size_t)(3 * np), sizeof(float)), *at_t = calloc((size_t)(3 * natm), sizeof(float));
            status = !pt_t || !at_t || operator_grad_pair(s, 0.5f, s->scl, s->lu, s->piv, v0, q0, vd, qd, pt, at) || operator_grad_pair(s, 0.5f, s->scl, s->lu, s->piv, vd, qd, v0, q0, pt_t, at_t) || ints_grad(s, m, diff, q0, at + 6 * natm) || ints_grad(s, m, d0, qd, at + 6 * natm);
            for (int64_t e = 0; e < 3 * np && !status; e++)
                pt[e] += pt_t[e];
            for (int64_t e = 0; e < 3 * natm && !status; e++)
                at[e] += at_t[e];
            free(pt_t), free(at_t);
        }
        for (int64_t p = 0; p < np && !status; p++)
            if (s->own[p] < 0)
                continue;
            else
                for (int x = 0; x < 3; x++)
                    at[6 * natm + 3 * s->own[p] + x] += pt[3 * p + x] + pt[3 * np + 3 * p + x];
        for (int64_t e = 0; e < 3 * natm && !status; e++)
            grad[e] += (double)(at[e] + at[3 * natm + e] + at[6 * natm + e]);
        /* 2. singlet transition density (vt, qt) with non-equilibrium eps_inf */
        if (!status && !triplet) {
            const float scl = s->scl_inf;
            const float *lu = s->cpcm ? s->lu : s->lu_inf;
            const int64_t *piv = s->cpcm ? s->piv : s->piv_inf;
            elec_volt(s, m, sym, vd);
            status = respond_with(s, scl, lu, piv, vd, qd);
            if (!status) {
                float *pt2 = calloc((size_t)(3 * np), sizeof(float)), *at2 = calloc((size_t)(3 * natm), sizeof(float));
                float *tgrad = calloc((size_t)(3 * natm), sizeof(float));
                if (!pt2 || !at2 || !tgrad)
                    status = -1;
                else {
                    status = operator_grad_pair(s, 0.5f, scl, lu, piv, vd, qd, vd, qd, pt2, at2) || ints_grad(s, m, sym, qd, tgrad);
                    for (int64_t p = 0; p < np && !status; p++)
                        if (s->own[p] < 0)
                            continue;
                        else
                            for (int x = 0; x < 3; x++)
                                grad[3 * s->own[p] + x] += (double)pt2[3 * p + x];
                    for (int64_t e = 0; e < 3 * natm && !status; e++)
                        grad[e] += (double)(tgrad[e] + at2[e]);
                }
                free(pt2), free(at2), free(tgrad);
            }
        }
    }
    free(v0), free(q0), free(vd), free(qd), free(pt), free(at);
    return status ? -1 : 0;
}

/* Analytic 1st-order electronic surface potential v1_elec (nx, np) and skeleton Fock deriv fock (ns, nx, nn)
 * from 3c2e_ip1 integrals, plus 2nd-order electronic surface Hessian sum_p q_p d2V_elec[p]/(dR_A dR_B) from
 * 3c2e_ipip1 and 3c2e_ipvip1 via translational invariance d/dR_p = -(d/dR_mu + d/dR_nu). */
static int ints_hess_parts(const struct gdft_solv *s, const gdft_mol *m, const float *dens, const float *chg,
    int ns, float *v1_elec, float *fock, double *hess) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    const int natm = m->natm, nx = 3 * natm;
    const int n_all = natm + (int)np;
    /* 1) First derivatives (3c2e_ip1): v1_elec (nx, np) and skeleton q * I^(x) into fock. */
    int64_t blk1 = s->block / 3;
    if (blk1 < 1)
        blk1 = 1;
    float *work = malloc((size_t)(3 * nn * blk1) * sizeof(float));
    if (!work)
        return -1;
    void *opt = NULL;
    s->ci->opt_iperi3c(&opt, s->atm, n_all, s->bas, (int)s->nsh, s->env);
    for (int64_t p0 = 0; p0 < np; p0 += blk1) {
        const int64_t nb = np - p0 < blk1 ? np - p0 : blk1;
        surface_ints(s, m, s->ci->iperi3c, opt, 3, p0, nb, work);
        for (int x = 0; x < 3; x++) {
            for (int64_t mu = 0; mu < n; mu++) {
                const int amu = m->sh_atm[m->ao_sh[mu]];
                float *v_mu = v1_elec + (int64_t)(3 * amu + x) * np + p0;
                for (int64_t nu = 0; nu < n; nu++) {
                    const float d = dens[mu * n + nu];
                    const float *restrict row = work + ((x * n + mu) * n + nu) * nb;
                    float f_mu = 0.0f;
                    for (int64_t p = 0; p < nb; p++) {
                        const float g = row[p];
                        const float dg = 2.0f * d * g;
                        v_mu[p] += dg;
                        const int64_t ow = s->own[p0 + p];
                        if (ow >= 0) {
                            v1_elec[(int64_t)(3 * ow + x) * np + (p0 + p)] -= dg;
                            if (fock) {
                                const float qg = chg[p0 + p] * g;
                                for (int t = 0; t < ns; t++) {
                                    fock[(t * nx + 3 * ow + x) * nn + mu * n + nu] -= qg;
                                    fock[(t * nx + 3 * ow + x) * nn + nu * n + mu] -= qg;
                                }
                            }
                        }
                        f_mu += chg[p0 + p] * g;
                    }
                    if (fock) {
                        for (int t = 0; t < ns; t++) {
                            fock[(t * nx + 3 * amu + x) * nn + mu * n + nu] += f_mu;
                            fock[(t * nx + 3 * amu + x) * nn + nu * n + mu] += f_mu;
                        }
                    }
                }
            }
        }
    }
    s->ci->opt_del(&opt);
    free(work);

    if (!hess)
        return 0;

    /* 2) Second derivatives (3c2e_ipip1 & 3c2e_ipvip1): -sum_{mu,nu,p} D_{mu,nu} q_p d2(mu nu | p)/(dR_A dR_B).
     * libcint ipip1[a*3+b] = <d_a d_b mu, nu | p>, ipvip1[a*3+b] = <d_a mu, d_b nu | p> (derivatives wrt r = -d/dR).
     * Since d/dR_mu = -d_1, d/dR_nu = -d_2, d/dR_p = d_1 + d_2:
     *   d2/dR_mu dR_mu = +ipip1(mu,nu), d2/dR_mu dR_nu = +ipvip1(mu,nu),
     *   d2/dR_mu dR_p  = -(ipip1(mu,nu) + ipvip1(mu,nu)),
     *   d2/dR_p  dR_p  = ipip1(mu,nu) + ipip1(nu,mu) + ipvip1(mu,nu) + ipvip1(nu,mu).
     * Summing over all (mu, nu) with symmetric D_{mu,nu}, each pair (mu, nu) contributes:
     *   A=amu,B=amu: -D*q*ipip1;  A=amu,B=anu: -D*q*ipvip1;
     *   A=amu,B=ow:  +D*q*(ipip1 + ipvip1);  A=ow,B=amu: +D*q*(ipip1 + ipvip1)^T;
     *   A=ow, B=ow:  -D*q*(ipip1 + ipip1^T + ipvip1 + ipvip1^T) / 2 ... wait: summed over (mu,nu) AND (nu,mu) it is
     *   simply 2*(ipip1 + ipvip1) symmetrized! Wait: d2/dR_1^2 + d2/dR_2^2 + d2/dR_1 dR_2 + d2/dR_2 dR_1 summed over all (mu,nu)
     *   equals 2*sum_{mu,nu} D_{mu,nu} (ipip1_{mu,nu} + ipvip1_{mu,nu})! Let's check exact factor:
     *   For a single pair (mu, nu), d/dR_p = -(d/dR_1 + d/dR_2), so:
     *     d2 I / (dR_1a dR_1b) = ipip1(mu,nu)_{ab}
     *     d2 I / (dR_2a dR_2b) = ipip1(nu,mu)_{ab}
     *     d2 I / (dR_1a dR_2b) = ipvip1(mu,nu)_{ab}
     *     d2 I / (dR_2a dR_1b) = ipvip1(nu,mu)_{ab} = ipvip1(mu,nu)_{ba}
     *   With V_elec = -sum_{mu,nu} D_{mu,nu} I_{mu,nu,p}, summing over ALL (mu,nu) visits both (mu,nu) and (nu,mu),
     *   so (amu, amu) gets -2*ipip1, (amu, anu) gets -ipvip1 - ipvip1^T -> -2*ipvip1 (since swapping mu<->nu swaps a<->b!).
     *   Even cleaner: accumulate for each (mu, nu) with weight w = -D_{mu,nu} * q_p:
     *     (amu, amu)_{ab} += w * ipip1(mu,nu)_{ab}   (Wait: each (mu,nu) has I_{mu,nu} ONCE in -sum_{mu,nu} D_{mu,nu} I_{mu,nu}!)
     *   Since sum_{mu,nu} D_{mu,nu} I_{mu,nu} already counts BOTH (mu,nu) and (nu,mu):
     *     d2/dR_Aa dR_Bb [ sum_{mu,nu} D_{mu,nu} I_{mu,nu} ] = sum_{mu,nu} D_{mu,nu} [
     *       (A==amu && B==amu) * ipip1(mu,nu)_{ab} + (A==anu && B==anu) * ipip1(nu,mu)_{ab}
     *     + (A==amu && B==anu) * ipvip1(mu,nu)_{ab} + (A==anu && B==amu) * ipvip1(mu,nu)_{ba}
     *     - (A==amu && B==ow)  * (ipip1(mu,nu)_{ab} + ipvip1(mu,nu)_{ab})
     *     - (A==ow  && B==amu) * (ipip1(mu,nu)_{ba} + ipvip1(mu,nu)_{ba})
     *     - (A==anu && B==ow)  * (ipip1(nu,mu)_{ab} + ipvip1(mu,nu)_{ba})
     *     - (A==ow  && B==anu) * (ipip1(nu,mu)_{ba} + ipvip1(mu,nu)_{ab})
     *     + (A==ow  && B==ow)  * (ipip1(mu,nu)_{ab} + ipip1(nu,mu)_{ab} + ipvip1(mu,nu)_{ab} + ipvip1(mu,nu)_{ba}) ].
     *   By symmetry of D_{mu,nu} = D_{nu,mu}, the (amu,...) and (anu,...) terms are identical upon swapping mu<->nu!
     *   So for each (mu, nu) with w = -D_{mu,nu} * q_p:
     *     (amu, amu)_{ab} += 2 * w * ipip1_{ab}
     *     (amu, anu)_{ab} += 2 * w * ipvip1_{ab}
     *     (amu, ow )_{ab} -= 2 * w * (ipip1_{ab} + ipvip1_{ab})
     *     (ow,  amu)_{ab} -= 2 * w * (ipip1_{ba} + ipvip1_{ba})
     *     (ow,  ow )_{ab} += 2 * w * (ipip1_{ab} + ipvip1_{ab})  (symmetrized in a,b by summing over all mu,nu!). */
    int64_t blk2 = s->block / 9;
    if (blk2 < 1)
        blk2 = 1;
    float *w_ipip = malloc((size_t)(9 * nn * blk2) * sizeof(float));
    float *w_ipvip = malloc((size_t)(9 * nn * blk2) * sizeof(float));
    if (!w_ipip || !w_ipvip) {
        free(w_ipip), free(w_ipvip);
        return -1;
    }
    for (int64_t p0 = 0; p0 < np; p0 += blk2) {
        const int64_t nb = np - p0 < blk2 ? np - p0 : blk2;
        surface_ints(s, m, s->ci->eri3c_ipip, NULL, 9, p0, nb, w_ipip);
        surface_ints(s, m, s->ci->eri3c_ipvip, NULL, 9, p0, nb, w_ipvip);
        for (int64_t mu = 0; mu < n; mu++) {
            const int amu = m->sh_atm[m->ao_sh[mu]];
            for (int64_t nu = 0; nu < n; nu++) {
                const int anu = m->sh_atm[m->ao_sh[nu]];
                const double d = (double)dens[mu * n + nu];
                double q_ipip[9] = { 0 }, q_ipvip[9] = { 0 };
                for (int c = 0; c < 9; c++) {
                    const float *restrict r1 = w_ipip + ((c * n + mu) * n + nu) * nb;
                    const float *restrict r2 = w_ipvip + ((c * n + mu) * n + nu) * nb;
                    double s1 = 0.0, s2 = 0.0;
                    for (int64_t p = 0; p < nb; p++) {
                        const double q = (double)chg[p0 + p];
                        const double v1 = (double)r1[p], v2 = (double)r2[p];
                        s1 += q * v1;
                        s2 += q * v2;
                        const int64_t ow = s->own[p0 + p];
                        if (ow >= 0) {
                            const int a = c / 3, b = c % 3;
                            const double w = -2.0 * d * q * (v1 + v2);
                            hess[((amu * natm + ow) * 3 + a) * 3 + b] -= w;
                            hess[((ow * natm + amu) * 3 + b) * 3 + a] -= w;
                            hess[((ow * natm + ow) * 3 + a) * 3 + b] += w;
                        }
                    }
                    q_ipip[c] = s1;
                    q_ipvip[c] = s2;
                }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const int c = a * 3 + b;
                        hess[((amu * natm + amu) * 3 + a) * 3 + b] += -2.0 * d * q_ipip[c];
                        hess[((amu * natm + anu) * 3 + a) * 3 + b] += -2.0 * d * q_ipvip[c];
                    }
            }
        }
    }
    free(w_ipip), free(w_ipvip);
    return 0;
}

/* Analytic 2nd-order PCM solvation Hessian and 1st-order Fock derivatives at fixed density dens (n, n). */
int gdft_solv_hess(const gdft_job *job, const gdft_mol *m, const float *dens, int ns, double *hess, float *fock) {
    if (!job || job->eps <= 1.0 || !m || !dens)
        return 0;
    GDFT_SPAN_FN("drv");
    const int natm = m->natm, nx = 3 * natm;
    const int64_t n = m->nao, nn = n * n;

    struct gdft_solv *s = gdft_solv_open(job, m);
    if (!s)
        return -1;
    const int64_t np = s->np;
    double *dens_d = calloc((size_t)nn, sizeof(double));
    double *f0 = calloc((size_t)nn, sizeof(double));
    if (!dens_d || !f0) {
        free(dens_d), free(f0), gdft_solv_close(s);
        return -1;
    }
    for (int64_t e = 0; e < nn; e++)
        dens_d[e] = (double)dens[e];
    double e_solv = 0.0;
    int status = gdft_solv_fock(s, m, dens_d, f0, &e_solv);
    free(dens_d), free(f0);
    if (status || s->nextra > 0 || !s->ci->eri3c_ipip || !s->ci->eri3c_ipvip) {
        gdft_solv_close(s);
        return status ? -1 : 0;
    }

    const int64_t hh_sz = (int64_t)natm * natm * 9;
    float *v0 = calloc((size_t)np, sizeof(float));
    float *q0 = calloc((size_t)np, sizeof(float));
    float *v1 = calloc((size_t)(nx * np), sizeof(float));
    float *dF = calloc((size_t)(nx * np), sizeof(float));
    float *q1 = calloc((size_t)(nx * np), sizeof(float));
    float *htmp = calloc((size_t)hh_sz, sizeof(float));
    float *wtd = calloc((size_t)np, sizeof(float));
    if (!v0 || !q0 || !v1 || !dF || !q1 || !htmp || !wtd) {
        free(v0), free(q0), free(v1), free(dF), free(q1), free(htmp), free(wtd);
        gdft_solv_close(s);
        return -1;
    }
    for (int64_t p = 0; p < np; p++)
        v0[p] = (float)s->volt[p], q0[p] = (float)s->charges[p];

    /* 1) First-order surface potential V^(x) = V_nuc^(x) + V_elec^(x), skeleton q*I^(x) -> fock, and q*V_elec^(xy) -> hess. */
    gdft_nuc_v1(s->pts, s->expn, s->own, s->ctrs, s->chg, np, natm, s->nthreads, v1);
    status = ints_hess_parts(s, m, dens, q0, ns, v1, fock, hess);
    if (hess && !status) {
        memset(htmp, 0, (size_t)hh_sz * sizeof(float));
        gdft_nuc_vh(s->pts, s->expn, s->own, s->ctrs, s->chg, q0, np, natm, s->nthreads, htmp);
        for (int64_t k = 0; k < hh_sz; k++)
            hess[k] += (double)htmp[k];
    }

    /* 2) Switching function first derivative dF/dR (nx, np). */
    gdft_switch_deriv(s->pts, s->own, s->ctrs, s->sw, s->ratios, np, natm, s->nthreads, dF);

    if (!status && s->cpcm) {
        /* CPCM: S q = -scl V. */
        float *sq1 = calloc((size_t)(nx * np), sizeof(float));
        float *q_sc = malloc((size_t)np * sizeof(float));
        if (!sq1 || !q_sc) {
            status = -1;
        } else {
            gdft_coul_vec(s->pts, s->expn, s->own, q0, np, natm, s->nthreads, sq1);
            for (int x = 0; x < nx; x++)
                for (int64_t p = 0; p < np; p++) {
                    sq1[x * np + p] += s->diag_slope[p] * dF[x * np + p] * q0[p];
                    q1[x * np + p] = -(s->scl * v1[x * np + p] + sq1[x * np + p]);
                }
            status = gdft_pcm_solve(s->bl, np, nx, s->lu, s->piv, q1, 0);
            if (!status && hess) {
                const float inv_scl = 1.0f / s->scl;
                /* 0.5/scl * q^T S^(xy) q: off-diagonal via gdft_coul_hess, diagonal via gdft_sw_hess + dF*dF. */
                for (int64_t p = 0; p < np; p++) {
                    q_sc[p] = 0.5f * inv_scl * q0[p];
                    wtd[p] = 0.5f * inv_scl * q0[p] * q0[p] * s->diag_slope[p] * s->sw[p];
                }
                memset(htmp, 0, (size_t)hh_sz * sizeof(float));
                gdft_coul_hess(s->pts, s->expn, s->own, q_sc, q0, np, natm, s->nthreads, htmp);
                gdft_sw_hess(s->pts, s->own, s->ctrs, wtd, s->ratios, s->curv, np, natm, s->nthreads, htmp);
                for (int64_t k = 0; k < hh_sz; k++)
                    hess[k] += (double)htmp[k];
                /* Diagonal (d2(1/F) = -F''/F^2 + 2*(F')^2/F^3): second term + response q1^(x)^T (v1^(y) + (1/scl)*sq1^(y)). */
                for (int a = 0; a < natm; a++)
                    for (int k = 0; k < 3; k++) {
                        const int x = 3 * a + k;
                        for (int b = 0; b < natm; b++)
                            for (int l = 0; l < 3; l++) {
                                const int y = 3 * b + l;
                                double acc = 0.0;
                                for (int64_t p = 0; p < np; p++) {
                                    const double d2 = (double)(-inv_scl * q0[p] * q0[p] * s->diag_slope[p] / s->sw[p]);
                                    acc += d2 * (double)dF[x * np + p] * (double)dF[y * np + p];
                                    acc += (double)q1[x * np + p] * ((double)v1[y * np + p] + (double)inv_scl * (double)sq1[y * np + p]);
                                }
                                hess[((a * natm + b) * 3 + k) * 3 + l] += acc;
                            }
                    }
            }
        }
        free(sq1), free(q_sc);
    } else if (!status) {
        /* IEFPCM: K q_R = R V, K^T q_L = V, q = 0.5*(q_R + R^T q_L), K = S - alpha D A S, R = alpha D A - scl I. */
        const float alpha = s->scl / (2.0f * (float)M_PI);
        float *qR = malloc((size_t)np * sizeof(float));
        float *qL = malloc((size_t)np * sizeof(float));
        float *sq = malloc((size_t)np * sizeof(float));
        float *left = malloc((size_t)np * sizeof(float));
        float *asq = malloc((size_t)np * sizeof(float));
        float *qR1 = calloc((size_t)(nx * np), sizeof(float));
        float *qL1 = calloc((size_t)(nx * np), sizeof(float));
        float *sqR1 = calloc((size_t)(nx * np), sizeof(float));
        float *dsq1 = calloc((size_t)(nx * np), sizeof(float));
        float *dtqL1 = calloc((size_t)(nx * np), sizeof(float));
        float *r1v = calloc((size_t)(nx * np), sizeof(float));
        float *k1qR = calloc((size_t)(nx * np), sizeof(float));
        float *tvec = malloc((size_t)(nx * np) * sizeof(float));
        if (!qR || !qL || !sq || !left || !asq || !qR1 || !qL1 || !sqR1 || !dsq1 || !dtqL1 || !r1v || !k1qR || !tvec) {
            status = -1;
        } else {
            memcpy(qR, v0, (size_t)np * sizeof(float));
            gdft_pcm_apply(s->bl, np, 1, s->dl, s->areas, s->scl, 0, qR);
            status = gdft_pcm_solve(s->bl, np, 1, s->lu, s->piv, qR, 0);
            memcpy(qL, v0, (size_t)np * sizeof(float));
            status |= gdft_pcm_solve(s->bl, np, 1, s->lu, s->piv, qL, 1);
            gdft_pcm_mul(s->bl, np, s->coul, qR, 1.0f, 0.0f, 0, sq);
            for (int64_t p = 0; p < np; p++) {
                sq[p] += v0[p];
                asq[p] = alpha * s->areas[p] * sq[p];
            }
            gdft_pcm_mul(s->bl, np, s->dl, qL, 1.0f, 0.0f, 1, left);

            /* S^(x) q_R, D^(x) (alpha A sq), D^(x)^T q_L */
            gdft_coul_vec(s->pts, s->expn, s->own, qR, np, natm, s->nthreads, sqR1);
            for (int x = 0; x < nx; x++)
                for (int64_t p = 0; p < np; p++)
                    sqR1[x * np + p] += s->diag_slope[p] * dF[x * np + p] * qR[p];
            gdft_dl_vec(s->pts, s->nrms, s->expn, s->own, asq, 0, np, natm, s->nthreads, dsq1);
            gdft_dl_vec(s->pts, s->nrms, s->expn, s->own, qL, 1, np, natm, s->nthreads, dtqL1);

            /* R^(x) V - K^(x) q_R = alpha D^(x) A sq + alpha D A^(x) sq + (alpha D A - I) S^(x) q_R. */
            /* Compute tvec[x, p] = alpha * (area_slope[p] * dF[x,p] * sq[p] + areas[p] * sqR1[x,p]). */
            for (int x = 0; x < nx; x++)
                for (int64_t p = 0; p < np; p++)
                    tvec[x * np + p] = alpha * (s->area_slope[p] * dF[x * np + p] * sq[p] + s->areas[p] * sqR1[x * np + p]);
            /* qR1 = R V^(x) + R^(x) V - K^(x) q_R -> solve K qR1 = rhs_R. */
            memcpy(qR1, v1, (size_t)(nx * np) * sizeof(float));
            gdft_pcm_apply(s->bl, np, nx, s->dl, s->areas, s->scl, 0, qR1);
            /* Add D * tvec + dsq1 - sqR1 into qR1. */
            s->bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, np, np, 1.0f, tvec, np, s->dl, np, 1.0f, qR1, np);
            for (int64_t k = 0; k < (int64_t)nx * np; k++)
                qR1[k] += dsq1[k] - sqR1[k];
            status |= gdft_pcm_solve(s->bl, np, nx, s->lu, s->piv, qR1, 0);

            /* For q^(x) = 0.5*(qR1 + R^T qL1 + R^(x)^T qL): need qL1 solving K^T qL1 = V^(x) - K^(x)^T qL.
             * Compute K^(x)^T qL = S^(x) qL - alpha S^(x) A D^T qL - alpha S A^(x) D^T qL - alpha S A D^(x)^T qL.
             * Let u_L[p] = qL[p] - alpha * areas[p] * left[p], so S^(x) u_L + ... */
            float *uL = malloc((size_t)np * sizeof(float));
            float *suL1 = calloc((size_t)(nx * np), sizeof(float));
            if (!uL || !suL1) {
                status = -1;
            } else {
                for (int64_t p = 0; p < np; p++)
                    uL[p] = qL[p] - alpha * s->areas[p] * left[p];
                gdft_coul_vec(s->pts, s->expn, s->own, uL, np, natm, s->nthreads, suL1);
                for (int x = 0; x < nx; x++)
                    for (int64_t p = 0; p < np; p++) {
                        suL1[x * np + p] += s->diag_slope[p] * dF[x * np + p] * uL[p];
                        tvec[x * np + p] = alpha * (s->area_slope[p] * dF[x * np + p] * left[p] + s->areas[p] * dtqL1[x * np + p]);
                    }
                /* qL1 = V^(x) - suL1 + S * tvec -> solve K^T qL1 = rhs_L. */
                for (int64_t k = 0; k < (int64_t)nx * np; k++)
                    qL1[k] = v1[k] - suL1[k];
                s->bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, np, np, 1.0f, tvec, np, s->coul, np, 1.0f, qL1, np);
                status |= gdft_pcm_solve(s->bl, np, nx, s->lu, s->piv, qL1, 1);

                /* q^(x) = 0.5 * (qR1 + R^T qL1 + R^(x)^T qL), where R^(x)^T qL = tvec. */
                memcpy(q1, qL1, (size_t)(nx * np) * sizeof(float));
                gdft_pcm_apply(s->bl, np, nx, s->dl, s->areas, s->scl, 1, q1);
                for (int64_t k = 0; k < (int64_t)nx * np; k++)
                    q1[k] = 0.5f * (qR1[k] + q1[k] + tvec[k]);

                if (!status && hess) {
                    /* 0.5 * q_L^T (R^(xy) V - K^(xy) q_R):
                     *   1) 0.5 * (alpha A left - qL)^T S^(xy) qR (coul_hess + sw_hess + dF*dF)
                     *   2) 0.5 * qL^T D^(xy) (alpha A sq) (dl_hess)
                     *   3) 0.5 * (alpha left * sq * area_slope)^T F^(xy) (sw_hess)
                     *   4) Cross terms: (D^(x) A^(y) + D^(y) A^(x)), (D^(x) A S^(y) + ...), D (A^(x) S^(y) + ...)
                     * Plus response terms:
                     *   0.5 * [ V^(x)^T qR^(y) + V^(y)^T qR^(x) + qL^T R^(x) V^(y) + qL^T R^(y) V^(x)
                     *           - qL^T K^(x) qR^(y) - qL^T K^(y) qR^(x) ].
                     * Notice: qL^T R^(x) = (R^(x)^T qL)^T = tvec[x]^T!
                     * And qL^T K^(x) = (K^(x)^T qL)^T = (suL1[x] - S tvec[x])^T = (v1[x] - K^T qL1[x])^T!
                     * Even simpler: since K^T qL1[x] = v1[x] - K^(x)^T qL, we have:
                     *   V^(x)^T qR^(y) - qL^T K^(x) qR^(y) = (K^T qL1[x])^T qR^(y) = qL1[x]^T (K qR^(y))!!
                     * Let's keep it explicitly in terms of tvec[x] (= R^(x)^T qL) and k1t_qL[x] (= suL1[x] - S tvec[x]):
                     *   response(x, y) = 0.5 * ( (v1[x] - k1t_qL[x]) . qR1[y] + (v1[y] - k1t_qL[y]) . qR1[x]
                     *                            + tvec[x] . v1[y] + tvec[y] . v1[x] )!
                     * CHECK THAT: ZERO extra matvecs needed!! */
                    float *h_first = malloc((size_t)np * sizeof(float));
                    float *k1t_qL = malloc((size_t)(nx * np) * sizeof(float));
                    if (h_first && k1t_qL) {
                        for (int64_t p = 0; p < np; p++) {
                            h_first[p] = 0.5f * (alpha * s->areas[p] * left[p] - qL[p]);
                            wtd[p] = (h_first[p] * qR[p] * s->diag_slope[p]
                                + 0.5f * alpha * left[p] * sq[p] * s->area_slope[p]) * s->sw[p];
                        }
                        memset(htmp, 0, (size_t)hh_sz * sizeof(float));
                        gdft_coul_hess(s->pts, s->expn, s->own, h_first, qR, np, natm, s->nthreads, htmp);
                        for (int64_t p = 0; p < np; p++)
                            h_first[p] = 0.5f * qL[p];
                        gdft_dl_hess(s->pts, s->nrms, s->expn, s->own, h_first, asq, np, natm, s->nthreads, htmp);
                        gdft_sw_hess(s->pts, s->own, s->ctrs, wtd, s->ratios, s->curv, np, natm, s->nthreads, htmp);
                        for (int64_t k = 0; k < hh_sz; k++)
                            hess[k] += (double)htmp[k];

                        /* k1t_qL = suL1 - S * tvec */
                        memcpy(k1t_qL, suL1, (size_t)(nx * np) * sizeof(float));
                        s->bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, np, np, -1.0f, tvec, np, s->coul, np, 1.0f, k1t_qL, np);

                        for (int a = 0; a < natm; a++)
                            for (int k = 0; k < 3; k++) {
                                const int x = 3 * a + k;
                                for (int b = 0; b < natm; b++)
                                    for (int l = 0; l < 3; l++) {
                                        const int y = 3 * b + l;
                                        double acc = 0.0;
                                        for (int64_t p = 0; p < np; p++) {
                                            /* 1) Diagonal S^(xy) 2*(F')^2/F^3 term */
                                            const double hf = 0.5 * ((double)(alpha * s->areas[p] * left[p] - qL[p]));
                                            const double d2s = -2.0 * hf * (double)qR[p] * (double)s->diag_slope[p] / (double)s->sw[p];
                                            acc += d2s * (double)dF[x * np + p] * (double)dF[y * np + p];
                                            /* 2) Cross terms: 0.5 * alpha * [ dtqL1[x]*dA[y]*sq + dtqL1[y]*dA[x]*sq
                                             *    + (dtqL1[x]*A + left*dA[x])*sqR1[y] + (dtqL1[y]*A + left*dA[y])*sqR1[x] ] */
                                            const double dAx = (double)s->area_slope[p] * (double)dF[x * np + p];
                                            const double dAy = (double)s->area_slope[p] * (double)dF[y * np + p];
                                            acc += 0.5 * (double)alpha * (
                                                (double)dtqL1[x * np + p] * dAy * (double)sq[p]
                                                + (double)dtqL1[y * np + p] * dAx * (double)sq[p]
                                                + ((double)dtqL1[x * np + p] * (double)s->areas[p] + (double)left[p] * dAx) * (double)sqR1[y * np + p]
                                                + ((double)dtqL1[y * np + p] * (double)s->areas[p] + (double)left[p] * dAy) * (double)sqR1[x * np + p]);
                                            /* 3) Response terms */
                                            acc += 0.5 * (
                                                ((double)v1[x * np + p] - (double)k1t_qL[x * np + p]) * (double)qR1[y * np + p]
                                                + ((double)v1[y * np + p] - (double)k1t_qL[y * np + p]) * (double)qR1[x * np + p]
                                                + (double)tvec[x * np + p] * (double)v1[y * np + p]
                                                + (double)tvec[y * np + p] * (double)v1[x * np + p]);
                                        }
                                        hess[((a * natm + b) * 3 + k) * 3 + l] += acc;
                                    }
                            }
                    }
                    free(h_first), free(k1t_qL);
                }
            }
            free(uL), free(suL1);
        }
        free(qR), free(qL), free(sq), free(left), free(asq), free(qR1), free(qL1), free(sqR1), free(dsq1), free(dtqL1), free(r1v), free(k1qR), free(tvec);
    }

    /* 3) Add -sum_p q1[x, p] * I_{mu,nu,p} into skeleton Fock derivative fock (ns, nx, nn). */
    if (!status && fock) {
        for (int64_t p0 = 0; p0 < np; p0 += s->block) {
            const int64_t nb = np - p0 < s->block ? np - p0 : s->block;
            const float *ints = s->ints;
            if (!ints)
                surface_ints(s, m, s->ci->eri3c, s->opt, 1, p0, nb, s->work), ints = s->work;
            const float *src = s->ints ? s->ints + p0 : ints;
            const int64_t ldi = s->ints ? np : nb;
            for (int x = 0; x < nx; x++) {
                const float *qx = q1 + (int64_t)x * np + p0;
                for (int64_t e = 0; e < nn; e++) {
                    const float *restrict row = src + e * ldi;
                    double acc = 0.0;
                    for (int64_t p = 0; p < nb; p++)
                        acc += (double)row[p] * (double)qx[p];
                    for (int t = 0; t < ns; t++)
                        fock[(t * nx + x) * nn + e] -= (float)acc;
                }
            }
        }
    }

    free(v0), free(q0), free(v1), free(dF), free(q1), free(htmp), free(wtd);
    gdft_solv_close(s);
    return status ? -1 : 0;
}
