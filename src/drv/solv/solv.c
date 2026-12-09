/* Polarizable continuum solvation: a switching-Gaussian cavity on UFF (default), Bondi, or SMD radii with
 * Lebedev spheres, the conductor (CPCM) or integral-equation (IEFPCM) surface response, and its Fock
 * contribution and nuclear gradient. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "../td/td.h"
#include "../tbls.h"
#include "gdft/gdft_arena.h"
#include "gdft_hint.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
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
static const double UFF_RADII[102] = {
    1.4430, 1.1810, 1.2255, 1.3725, 2.0415, 1.9255, 1.8300, 1.7500, 1.6820, 1.6215,
    1.4915, 1.5105, 2.2495, 2.1475, 2.0735, 2.0175, 1.9735, 1.9340, 1.9060, 1.6995,
    1.6475, 1.5875, 1.5720, 1.5115, 1.4805, 1.4560, 1.4360, 1.4170, 1.7475, 1.3815,
    2.1915, 2.1400, 2.1150, 2.1025, 2.0945, 2.0705, 2.0570, 1.8205, 1.6725, 1.5620,
    1.5825, 1.5260, 1.4990, 1.4815, 1.4645, 1.4495, 1.5740, 1.4240, 2.2315, 2.1960,
    2.2100, 2.2350, 2.2500, 2.2020, 2.2585, 1.8515, 1.7610, 1.7780, 1.8030, 1.7875,
    1.7735, 1.7600, 1.7465, 1.6840, 1.7255, 1.7140, 1.7045, 1.6955, 1.6870, 1.6775,
    1.8200, 1.5705, 1.5850, 1.5345, 1.4770, 1.5600, 1.4200, 1.3770, 1.6465, 1.3525,
    2.1735, 2.1485, 2.1850, 2.3545, 2.3750, 2.3825, 2.4500, 1.8385, 1.7390, 1.6980,
    1.7120, 1.6975, 1.7120, 1.7120, 1.6905, 1.6630, 1.6695, 1.6565, 1.6495, 1.6430,
    1.6370, 1.6240
};
static const double RADII_SCALE = 1.1;
/* the Gaussian charge exponent of the 194-point rule and the switching parameters of Lange and Herbert */
static const double ZETA_194 = 4.90337644248, SWIG_POINTS = 14.0, SWIG_OFFSET = 1.0 / 28.0;
static const double SWITCH_CUT = 1e-8, WEIGHT_CUT = 1e-16;
/* degenerate sphere radius (bohr) for NSph-capped or SphereOnH-dropped sources: switching-inert
 * (SWIG s >> 1, ISWIG fac = 1) and owning no points, so excluded entries are never read uninitialized */
static const double SKIP_RAD = 1e-30;
/* surface integrals are kept in memory below this size and recomputed in blocks of it above */
static const int64_t INT_BYTES = (int64_t)(512u << 20);
/* exact Cauchy-Schwarz thresholds for <mu nu | g_p> and its nuclear derivatives */
static const double _SOLV_PAIR_TOL = 1e-13;
static const double _SOLV_DERIV_TOL = 1e-15;

double gdft_solv_radius(int z) { return z >= 1 && z <= 102 ? (double)UFF_RADII[z - 1] : 0.0; }

/* SCRF epsilon floor: a static permittivity below vacuum is unphysical and rejected loudly in gdft_solv_open
 * (eps == 0 means gas phase, which never opens a continuum); eps_inf <= 0 falls back to eps. */
static const double _solv_eps_min = 1.0;

/* Bondi (1964) van der Waals radii in angstrom, hydrogen to krypton, as in the SMD table of smd.c. */
static const double _solv_bondi[102] = {
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 2.31,
    2.16, 1.87, 1.79, 1.89, 1.97, 1.94, 1.92, 1.84, 1.86, 2.10,
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49, 2.19, 1.86,
    2.07, 2.09, 2.09, 2.07, 1.95, 2.02, 2.03, 2.30, 1.93, 2.17,
    2.06, 2.06, 1.98, 2.16, 3.43, 2.68, 2.40, 2.35, 2.39, 2.29,
    2.36, 2.29, 2.33, 2.37, 2.21, 2.29, 2.16, 2.35, 2.27, 2.42,
    2.21, 2.12, 2.17, 2.10, 2.17, 2.16, 2.02, 2.09, 2.17, 2.09,
    1.96, 2.02, 2.07, 1.97, 2.02, 2.20, 3.48, 2.83, 2.60, 2.37,
    2.43, 2.40, 2.21, 2.43, 2.44, 2.45, 2.44, 2.45, 2.45, 2.45,
    2.46, 2.46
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
    if (scrf_mode == GDFT_SCRF_DDCOSMO || scrf_mode == GDFT_SCRF_DDPCM)
        return (eps - 1.0) / eps;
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
double gdft_solv_cavity_radius(int model, int z, double alpha, double scale, int smd, double a0) {
    if (!model && !(scale > 0.0) && !(a0 != 0.0)) {
        if (smd)
            return (double)gdft_smd_radius(z, alpha);
        return RADII_SCALE * (double)gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, z, alpha);
    }
    const int eff = model ? model : (smd ? GDFT_SOLV_RADII_SMD : GDFT_SOLV_RADII_UFF);
    /* SMD keeps its unscaled Coulomb radius unless an explicit scale arrives; UFF keeps RADII_SCALE */
    const double scl = scale > 0.0 ? (double)scale : (smd && !model ? 1.0 : RADII_SCALE);
    return scl * (double)gdft_solv_radius_model(eff, z, alpha) + (double)a0;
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
double gdft_solv_floor_radius(double r, double floor_ang) {
    if (!(floor_ang > 0.0))
        return r;
    const double fl = (double)(floor_ang * BOHR_ANG);
    return r < fl ? fl : r;
}

/* SCRF external-iteration stop (route MaxExtIt/MxIter caps, QConv/PDens thresholds): done once the cycle cap
 * is reached or both the charge residual dq and the polarization-density residual dp clear their thresholds.
 * The defaults below are gdft-chosen fallbacks until the route wires explicit values. */
static const int _solv_dflt_maxit = 64;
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
    double radii_scale; /* staged SCRF Alpha/OFac scale; 0 keeps RADII_SCALE */
    double a0; /* staged SCRF A0 radii offset in angstrom; 0 keeps the current surface */
    double rmin; /* staged SCRF RMin floor in angstrom; 0 keeps no floor */
    int nsph, sphere_on_h, surface, nextra; /* staged NSph/SphereOnH/Surface/ExtraSph; 0 keeps defaults */
    const double *exyz, *exrad; /* borrowed ExtraSph centers/radii in angstrom; null keeps none */
    double scl, scl_inf; /* static and optical (eps - 1) / eps (CPCM) or (eps - 1) / (eps + 1) (IEFPCM) */
    double smd_a;
    const gdft_blas *bl;
    const gdft_cint *ci;
    double *pts, *nrms, *expn, *rad, *areas, *sw, *sw_rat, *sw_curv, *diag_slope, *area_slope;
    int64_t *sw_off, *sw_atm;
    double *ctrs, *chg, *coul, *dl, *lu, *lu_inf;
    int64_t *own, *piv, *piv_inf, *offs, *aux_sh;
    int *atm, *bas;
    double *env, *vnuc, *volt, *volt_work, *charges;
    double *ints; /* packed (rows, np) when kept */
    double *schwarz, *q_gp; /* (nbas, nbas) shell-pair Schwarz bounds and (np) tessera self-norms */
    int64_t npairs, rows;
    int64_t *p_sh0, *p_sh1, *p_roff, *p_ao0, *p_ao1;
    double *p_off, *p_q;
    /* per-cycle buffers: potential, charges, symmetrized response, and packed D/F */
    double *volt_f, *chg_f, *back, *d_pack, *f_pack;
    void *opt;
    /* Domain-decomposition COSMO / PCM state (active when is_dd != 0) */
    int is_dd, is_ddpcm;
    double eps, eps_inf;
    gdft_ddcosmo_t dd;
    int64_t *dd_gidx;
    int64_t dd_ng;
    int64_t *dd_atom_off, *dd_gown;
    double *dd_gpts, *dd_gpts_aos, *dd_gwts, *dd_grad_wts, *dd_inv_dist, *dd_adj;
    double *dd_fac_pol, *dd_ao;
    double *dd_X, *dd_S;
};

void gdft_solv_close(struct gdft_solv *s) {
    if (!s)
        return;
    if (s->opt)
        s->ci->opt_del(&s->opt);
    if (s->is_dd)
        gdft_ddcosmo_free(&s->dd);
    free(s->dd_gidx), free(s->dd_atom_off), free(s->dd_gown);
    free(s->dd_gpts), free(s->dd_gpts_aos), free(s->dd_gwts), free(s->dd_grad_wts);
    free(s->dd_inv_dist), free(s->dd_adj), free(s->dd_fac_pol), free(s->dd_ao);
    free(s->dd_X), free(s->dd_S);
    free(s->pts), free(s->nrms), free(s->expn), free(s->rad), free(s->areas), free(s->sw), free(s->sw_off), free(s->sw_atm);
    free(s->sw_rat), free(s->sw_curv), free(s->diag_slope), free(s->area_slope), free(s->ctrs), free(s->chg), free(s->coul), free(s->dl);
    free(s->lu), free(s->lu_inf), free(s->own), free(s->piv), free(s->piv_inf), free(s->offs), free(s->atm), free(s->bas), free(s->env), free(s->vnuc);
    free(s->volt), free(s->volt_work), free(s->charges), free(s->ints);
    free(s->schwarz), free(s->q_gp);
    free(s->p_sh0), free(s->p_sh1), free(s->p_roff), free(s->p_ao0), free(s->p_ao1);
    free(s->p_off), free(s->p_q);
    free(s->volt_f), free(s->chg_f), free(s->back), free(s->d_pack), free(s->f_pack);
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
    const gdft_mark cm = gdft_arena_mark();
    double *pts = gdft_take((size_t)(3 * cap) * sizeof(double)), *sw = gdft_take((size_t)cap * sizeof(double));
    int64_t *own = gdft_take((size_t)cap * sizeof(int64_t));
    double *radius = gdft_take((size_t)nsrc * sizeof(double)), *inner = gdft_take((size_t)nsrc * sizeof(double));
    double *width = gdft_take((size_t)nsrc * sizeof(double));
    /* extended centers for the switching call only when extra spheres exist; per-point ISWIG exponents */
    double *xctrs = s->nextra ? gdft_take((size_t)(3 * nsrc) * sizeof(double)) : NULL;
    double *expn_full = s->surface ? gdft_take((size_t)cap * sizeof(double)) : NULL;
    int64_t *f_off = NULL, *f_atm = NULL;
    double *f_rat = NULL, *f_curv = NULL;
    int status = !pts || !sw || !own || !radius || !inner || !width
        || (s->nextra && !xctrs) || (s->surface && !expn_full);
    const int radii_dflt = !s->radii_model && !(s->radii_scale > 0.0) && !(s->a0 != 0.0);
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
            width[a] = radius[a] * sqrt(SWIG_POINTS / (double)LEB_N);
            const double ratio_sk = radius[a] / width[a];
            inner[a] = radius[a] - (0.5 + ratio_sk - sqrt(ratio_sk * ratio_sk - SWIG_OFFSET)) * width[a];
            continue;
        }
        if (radii_dflt)
            radius[a] = s->smd ? (double)(gdft_smd_radius(z, s->smd_a) * BOHR_ANG)
                               : RADII_SCALE * (double)gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, z, s->smd_a) * (double)BOHR_ANG;
        else
            radius[a] = gdft_solv_cavity_radius(s->radii_model, z, s->smd_a, s->radii_scale, s->smd, s->a0) * (double)BOHR_ANG;
        /* staged RMin floor; default 0 returns the radius unchanged (bit-identical) */
        radius[a] = gdft_solv_floor_radius(radius[a], s->rmin);
        width[a] = radius[a] * sqrt(SWIG_POINTS / (double)LEB_N);
        const double ratio = radius[a] / width[a];
        inner[a] = radius[a] - (0.5 + ratio - sqrt(ratio * ratio - SWIG_OFFSET)) * width[a];
        if (xctrs)
            for (int x = 0; x < 3; x++)
                xctrs[3 * a + x] = s->ctrs[3 * a + x];
        for (int k = 0; k < LEB_N; k++) {
            const int64_t p = npt++;
            own[p] = a;
            for (int x = 0; x < 3; x++)
                pts[3 * p + x] = s->ctrs[3 * a + x] + radius[a] * LEB_PTS[k][x];
            if (expn_full)
                expn_full[p] = ZETA_194 / (radius[a] * sqrt(LEB_PTS[k][3]));
        }
    }
    /* fixed extra spheres: centers and radii arrive in angstrom, convert to bohr once here */
    for (int e = 0; e < s->nextra && !status; e++) {
        /* non-positive extra radii collapse to the inert degenerate sphere rather than garbage switching */
        const double er = (double)(s->exrad[e] * BOHR_ANG);
        radius[natm + e] = gdft_solv_floor_radius(er > 0.0 ? er : SKIP_RAD, s->rmin);
        width[natm + e] = radius[natm + e] * sqrt(SWIG_POINTS / (double)LEB_N);
        const double ratio = radius[natm + e] / width[natm + e];
        inner[natm + e] = radius[natm + e] - (0.5 + ratio - sqrt(ratio * ratio - SWIG_OFFSET)) * width[natm + e];
        if (xctrs)
            for (int x = 0; x < 3; x++)
                xctrs[3 * (natm + e) + x] = (double)(s->exyz[3 * e + x] * BOHR_ANG);
        for (int k = 0; k < LEB_N; k++) {
            const int64_t p = npt++;
            own[p] = natm + e;
            for (int x = 0; x < 3; x++)
                pts[3 * p + x] = xctrs[3 * (natm + e) + x] + radius[natm + e] * LEB_PTS[k][x];
            if (expn_full)
                expn_full[p] = ZETA_194 / (radius[natm + e] * sqrt(LEB_PTS[k][3]));
        }
    }
    const int64_t full = npt;
    const double *c_ctrs = s->nextra ? xctrs : s->ctrs;
    if (!status) {
        f_off = gdft_take_zeros((size_t)(full + 1) * sizeof(int64_t));
        status = !f_off;
        if (!status) {
            if (!s->surface)
                status = gdft_swig_sw_count(pts, own, c_ctrs, inner, width, SWITCH_CUT, full, nsrc, natm, s->nthreads, sw, f_off);
            else
                status = gdft_iswig_sw_count(pts, own, c_ctrs, radius, expn_full, SWITCH_CUT, full, nsrc, natm, s->nthreads, sw, f_off);
        }
        if (!status) {
            const int64_t f_nnz = f_off[full];
            f_atm = gdft_take((size_t)(f_nnz > 0 ? f_nnz : 1) * sizeof(int64_t));
            f_rat = gdft_take((size_t)(f_nnz > 0 ? f_nnz : 1) * sizeof(double));
            f_curv = gdft_take((size_t)(f_nnz > 0 ? f_nnz : 1) * sizeof(double));
            status = !f_atm || !f_rat || !f_curv;
        }
        if (!status) {
            if (!s->surface)
                status = gdft_swig_sw_fill(pts, own, c_ctrs, inner, width, SWITCH_CUT, full, nsrc, natm, s->nthreads, f_off, f_atm, f_rat, f_curv);
            else
                status = gdft_iswig_sw_fill(pts, own, c_ctrs, radius, expn_full, SWITCH_CUT, full, nsrc, natm, s->nthreads, f_off, f_atm, f_rat, f_curv);
        }
    }
    int64_t np = 0, nnz_kept = 0;
    for (int64_t p = 0; p < full && !status; p++) {
        if (LEB_PTS[p % LEB_N][3] * sw[p] > WEIGHT_CUT) {
            np++;
            nnz_kept += f_off[p + 1] - f_off[p];
        }
    }
    status |= !np;
    if (!status) {
        s->np = np;
        s->pts = malloc((size_t)(3 * np) * sizeof(double)), s->nrms = malloc((size_t)(3 * np) * sizeof(double));
        s->expn = malloc((size_t)np * sizeof(double)), s->rad = malloc((size_t)np * sizeof(double));
        s->areas = malloc((size_t)np * sizeof(double)), s->sw = malloc((size_t)np * sizeof(double));
        s->sw_off = malloc((size_t)(np + 1) * sizeof(int64_t));
        s->sw_atm = malloc((size_t)(nnz_kept > 0 ? nnz_kept : 1) * sizeof(int64_t));
        s->sw_rat = malloc((size_t)(nnz_kept > 0 ? nnz_kept : 1) * sizeof(double));
        s->sw_curv = malloc((size_t)(nnz_kept > 0 ? nnz_kept : 1) * sizeof(double));
        s->diag_slope = malloc((size_t)np * sizeof(double)), s->area_slope = malloc((size_t)np * sizeof(double));
        s->own = malloc((size_t)np * sizeof(int64_t));
        status = !s->pts || !s->nrms || !s->expn || !s->rad || !s->areas || !s->sw || !s->sw_off || !s->sw_atm
            || !s->sw_rat || !s->sw_curv || !s->diag_slope || !s->area_slope || !s->own;
    }
    int64_t cur_nnz = 0;
    for (int64_t p = 0, k = 0; p < full && !status; p++) {
        const double *rule = LEB_PTS[p % LEB_N];
        if (!(rule[3] * sw[p] > WEIGHT_CUT))
            continue;
        const double r = radius[own[p]];
        for (int x = 0; x < 3; x++)
            s->pts[3 * k + x] = pts[3 * p + x], s->nrms[3 * k + x] = rule[x];
        /* fixed extra spheres parent to no atom: their point rows never remap (see the guarded sites) */
        s->own[k] = own[p] < natm ? own[p] : -1, s->rad[k] = r, s->sw[k] = sw[p];
        s->expn[k] = ZETA_194 / (r * sqrt(rule[3]));
        s->area_slope[k] = rule[3] * r * r, s->areas[k] = s->area_slope[k] * sw[p];
        s->diag_slope[k] = -s->expn[k] * sqrt(2.0 / (double)M_PI) / (sw[p] * sw[p]);
        s->sw_off[k] = cur_nnz;
        const int64_t c0 = f_off[p], c1 = f_off[p + 1], cnt = c1 - c0;
        if (cnt > 0) {
            memcpy(s->sw_atm + cur_nnz, f_atm + c0, (size_t)cnt * sizeof(int64_t));
            memcpy(s->sw_rat + cur_nnz, f_rat + c0, (size_t)cnt * sizeof(double));
            memcpy(s->sw_curv + cur_nnz, f_curv + c0, (size_t)cnt * sizeof(double));
            cur_nnz += cnt;
        }
        k++;
    }
    if (!status) s->sw_off[np] = cur_nnz;
    gdft_arena_free(cm);
    return status ? -1 : 0;
}

/* S and, for IEFPCM, D and the factored system S - scl / (2 pi) D A S */

static void pcm_mul_s(const struct gdft_solv *s, int64_t count, const double *x, double alpha, double beta, double *out) {
    const int64_t np = s->np;
    if (count == 1)
        gdft_pcm_mul(s->bl, np, s->coul, x, alpha, beta, 0, out);
    else
        s->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, count, np, np, alpha, x, np, s->coul, np, beta, out, np);
}

static void pcm_mul_d(const struct gdft_solv *s, int64_t count, int64_t trans, const double *x, double alpha, double beta, double *out) {
    const int64_t np = s->np;
    if (count == 1)
        gdft_pcm_mul(s->bl, np, s->dl, x, alpha, beta, trans, out);
    else
        s->bl->dgemm(ROW_MAJOR, NO_TRANS, trans ? NO_TRANS : TRANS, count, np, np, alpha, x, np, s->dl, np, beta, out, np);
}

static int surface(struct gdft_solv *s) {
    const int64_t np = s->np;
    const gdft_mark sm = gdft_arena_mark();
    s->coul = s->cpcm ? NULL : malloc((size_t)(np * np) * sizeof(double));
    s->lu = malloc((size_t)(np * np) * sizeof(double));
    s->dl = s->cpcm ? NULL : malloc((size_t)(np * np) * sizeof(double));
    s->piv = malloc((size_t)np * sizeof(int64_t));
    double *sys = gdft_take((size_t)(np * np) * sizeof(double));
    if (!s->lu || !s->piv || !sys || (!s->cpcm && (!s->coul || !s->dl)))
        return gdft_arena_free(sm), -1;
    double *coul = s->cpcm ? sys : s->coul;
    gdft_coul_op(s->pts, s->expn, s->sw, np, s->nthreads, coul);
    if (!s->cpcm) {
        gdft_dl_op(s->pts, s->nrms, s->expn, s->rad, np, s->nthreads, s->dl);
        gdft_pcm_system(s->bl, np, s->coul, s->dl, s->areas, s->scl / (2.0 * (double)M_PI), sys);
    }
    const int status = gdft_pcm_fac(s->bl, np, sys, s->lu, s->piv);
    gdft_arena_free(sm);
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

typedef int (*_solv_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

/* (comp, n, n, nb) derivative integrals of the points [p0, p0 + nb) with exact Cauchy-Schwarz screening */
static void surface_ints(const struct gdft_solv *s, const gdft_mol *m, int64_t fn, void *opt, int64_t comp,
    int64_t p0, int64_t nb, double *out) {
    const int64_t n = s->n, ao[2] = { 0, m->nbas }, aux[2] = { m->nbas + p0, m->nbas + p0 + nb };
    const int natm = m->natm + (int)s->np;
    const int64_t wsize = gdft_query_work(fn, 3, s->atm, natm, s->bas, (int)s->nsh, s->env);
    const double tol = comp == 1 ? _SOLV_PAIR_TOL : _SOLV_DERIV_TOL;
    memset(out, 0, (size_t)(comp * n * n * nb) * sizeof(double));
    gdft_3c_deriv(fn, (int64_t)opt, wsize, out, s->offs, ao, aux, comp, n, nb, comp == 1, s->schwarz,
        s->q_gp + p0, tol, s->atm, natm, s->bas, s->nsh, s->env, s->nthreads, 0);
    if (comp == 1)
        gdft_3c_mirror(out, 1, n, nb, 0, s->nthreads);
}

/* Compute packed (rows, np) surface integrals <mu nu | g_p> for all screened unique AO pairs. */
static int surface_ints_packed(const struct gdft_solv *s, const gdft_mol *m, double *out) {
    GDFT_SPAN_FN("ints");
    const int64_t np = s->np, npairs = s->npairs, nbas_orb = m->nbas;
    if (npairs == 0 || np == 0)
        return 0;
    const int natm = m->natm + (int)np;
    const int64_t fn_addr = s->ci->eri3c;
    const _solv_intg_fn fn = (_solv_intg_fn)(intptr_t)fn_addr;
    const int64_t wsize = gdft_query_work(fn_addr, 3, s->atm, natm, s->bas, (int)s->nsh, s->env);
    int64_t max_ni = 1;
    for (int64_t sh = 0; sh < nbas_orb; sh++) {
        const int64_t ni = m->ao_offs[sh + 1] - m->ao_offs[sh];
        if (ni > max_ni)
            max_ni = ni;
    }
    const int nth = s->nthreads > 1 ? s->nthreads : 1;
    const size_t blk_stride = ((size_t)(max_ni * max_ni) + 7u) & ~(size_t)7u;
    const size_t wrk_stride = ((size_t)(wsize > 1 ? wsize : 1) + 7u) & ~(size_t)7u;
    const size_t thr_stride = blk_stride + wrk_stride;
    const gdft_mark pm = gdft_arena_mark();
    double *tbuf = gdft_take((size_t)nth * thr_stride * sizeof(double));
    if (!tbuf)
        return gdft_arena_free(pm), -1;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = tbuf + (size_t)gdft_tid() * thr_stride;
        double *work = blk + blk_stride;
#pragma omp for schedule(guided) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = s->p_sh0[pair], j = s->p_sh1[pair];
            const int64_t ni = m->ao_offs[i + 1] - m->ao_offs[i];
            const int64_t nj = m->ao_offs[j + 1] - m->ao_offs[j];
            const int64_t r0 = s->p_roff[pair], rcnt = s->p_roff[pair + 1] - r0;
            const double qij = s->p_q[pair];
            double *restrict dst_base = out + r0 * np;
            memset(dst_base, 0, (size_t)(rcnt * np) * sizeof(double));
            for (int64_t p = 0; p < np; p++) {
                if (qij * s->q_gp[p] < _SOLV_PAIR_TOL)
                    continue;
                int shs[3] = { (int)i, (int)j, (int)(nbas_orb + p) };
                if (!fn(blk, NULL, shs, s->atm, natm, s->bas, (int)s->nsh, s->env, s->opt, work))
                    continue;
                if (i == j) {
                    int64_t loc = 0;
                    for (int64_t a = 0; a < ni; a++)
                        for (int64_t b = 0; b <= a; b++)
                            dst_base[(loc++) * np + p] = blk[b * ni + a];
                } else {
                    int64_t loc = 0;
                    for (int64_t a = 0; a < ni; a++)
                        for (int64_t b = 0; b < nj; b++)
                            dst_base[(loc++) * np + p] = blk[b * ni + a];
                }
            }
        }
    }
    gdft_arena_free(pm);
    return 0;
}

/* SIMD axpy: y[0..n) += a * x[0..n) */
static inline void solv_axpy(double *restrict y, const double *restrict x, double a, int64_t n) {
    int64_t p = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t va = vdupq_n_f64(a);
    for (; p + 8 <= n; p += 8) {
        vst1q_f64(y + p + 0, vfmaq_f64(vld1q_f64(y + p + 0), va, vld1q_f64(x + p + 0)));
        vst1q_f64(y + p + 2, vfmaq_f64(vld1q_f64(y + p + 2), va, vld1q_f64(x + p + 2)));
        vst1q_f64(y + p + 4, vfmaq_f64(vld1q_f64(y + p + 4), va, vld1q_f64(x + p + 4)));
        vst1q_f64(y + p + 6, vfmaq_f64(vld1q_f64(y + p + 6), va, vld1q_f64(x + p + 6)));
    }
    for (; p + 2 <= n; p += 2)
        vst1q_f64(y + p, vfmaq_f64(vld1q_f64(y + p), va, vld1q_f64(x + p)));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d va = _mm256_set1_pd(a);
    for (; p + 8 <= n; p += 8) {
        _mm256_storeu_pd(y + p + 0, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + p + 0), _mm256_loadu_pd(y + p + 0)));
        _mm256_storeu_pd(y + p + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + p + 4), _mm256_loadu_pd(y + p + 4)));
    }
    for (; p + 4 <= n; p += 4)
        _mm256_storeu_pd(y + p, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + p), _mm256_loadu_pd(y + p)));
#else
#pragma omp simd
    for (; p < n; p++)
        y[p] += a * x[p];
#endif
    for (; p < n; p++)
        y[p] += a * x[p];
}

/* SIMD dot product: sum_{p=0..n-1} a[p] * b[p] */
static inline double solv_dot(const double *restrict a, const double *restrict b, int64_t n) {
    int64_t p = 0;
    double acc = 0.0;
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0), s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    for (; p + 8 <= n; p += 8) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + p + 0), vld1q_f64(b + p + 0));
        s1 = vfmaq_f64(s1, vld1q_f64(a + p + 2), vld1q_f64(b + p + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(a + p + 4), vld1q_f64(b + p + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(a + p + 6), vld1q_f64(b + p + 6));
    }
    s0 = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
    for (; p + 2 <= n; p += 2)
        s0 = vfmaq_f64(s0, vld1q_f64(a + p), vld1q_f64(b + p));
    acc = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    for (; p + 8 <= n; p += 8) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + p + 0), _mm256_loadu_pd(b + p + 0), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + p + 4), _mm256_loadu_pd(b + p + 4), s1);
    }
    s0 = _mm256_add_pd(s0, s1);
    for (; p + 4 <= n; p += 4)
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + p), _mm256_loadu_pd(b + p), s0);
    __m128d lo = _mm256_castpd256_pd128(s0), hi = _mm256_extractf128_pd(s0, 1);
    __m128d sum2 = _mm_add_pd(lo, hi);
    acc = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
#else
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    for (; p + 4 <= n; p += 4) {
        c0 += a[p + 0] * b[p + 0];
        c1 += a[p + 1] * b[p + 1];
        c2 += a[p + 2] * b[p + 2];
        c3 += a[p + 3] * b[p + 3];
    }
    acc = (c0 + c1) + (c2 + c3);
#endif
    for (; p < n; p++)
        acc += a[p] * b[p];
    return acc;
}

/* Pack dense (n, n) matrix into unique screened AO pairs (handles both symmetric and non-symmetric dens). */
static void solv_pack_dens(const struct gdft_solv *s, const double *dens, double *out) {
    const int64_t n = s->n, rows = s->rows;
    const int64_t *restrict ao0 = s->p_ao0, *restrict ao1 = s->p_ao1;
    const double *restrict off = s->p_off;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t a = ao0[r], b = ao1[r];
        out[r] = dens[a * n + b] + off[r] * dens[b * n + a];
    }
}

/* Scatter symmetric packed (rows) vector into (n, n) matrix: out = beta * out + scatter(in). */
static void solv_scatter_sym(const struct gdft_solv *s, const double *in, double beta, double *out) {
    const int64_t n = s->n, nn = n * n, rows = s->rows;
    if (beta == 0.0)
        memset(out, 0, (size_t)nn * sizeof(double));
    else if (beta != 1.0)
        for (int64_t e = 0; e < nn; e++)
            out[e] *= beta;
    const int64_t *restrict ao0 = s->p_ao0, *restrict ao1 = s->p_ao1;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t a = ao0[r], b = ao1[r];
        const double v = in[r];
        out[a * n + b] += v;
        if (a != b)
            out[b * n + a] += v;
    }
}

/* v_out[p] += scale * sum_{mu,nu} dens[mu,nu] * <mu nu | g_p> (cached SIMD or zero-work direct). */
static int solv_vpot(const struct gdft_solv *s, const gdft_mol *m, const double *dens, double scale, double *v_out) {
    const int64_t np = s->np, rows = s->rows;
    if (rows == 0 || np == 0)
        return 0;
    enum { _SOLV_PAR_WORK_MIN = 262144 };
    double *dpack = s->d_pack;
    solv_pack_dens(s, dens, dpack);
    const int nth = (s->nthreads > 1 && (!s->ints || rows * np >= _SOLV_PAR_WORK_MIN)) ? s->nthreads : 1;
    const size_t vp_stride = ((size_t)np + 7u) & ~(size_t)7u;
    const gdft_mark vm = gdft_arena_mark();
    double *vp_parts = gdft_take_zeros((size_t)nth * vp_stride * sizeof(double));
    if (!vp_parts)
        return gdft_arena_free(vm), -1;
    if (s->ints) {
        const double *restrict ints = s->ints;
#pragma omp parallel num_threads(nth)
        {
            double *restrict mine = vp_parts + (size_t)gdft_tid() * vp_stride;
#pragma omp for schedule(static) nowait
            for (int64_t r = 0; r < rows; r++) {
                const double d = scale * dpack[r];
                if (d == 0.0)
                    continue;
                solv_axpy(mine, ints + r * np, d, np);
            }
        }
    } else {
        const int64_t npairs = s->npairs, nbas_orb = m->nbas;
        const int natm = m->natm + (int)np;
        const int64_t fn_addr = s->ci->eri3c;
        const _solv_intg_fn fn = (_solv_intg_fn)(intptr_t)fn_addr;
        const int64_t wsize = gdft_query_work(fn_addr, 3, s->atm, natm, s->bas, (int)s->nsh, s->env);
        int64_t max_ni = 1;
        for (int64_t sh = 0; sh < nbas_orb; sh++) {
            const int64_t ni = m->ao_offs[sh + 1] - m->ao_offs[sh];
            if (ni > max_ni)
                max_ni = ni;
        }
        const size_t blk_stride = ((size_t)(max_ni * max_ni) + 7u) & ~(size_t)7u;
        const size_t wrk_stride = ((size_t)(wsize > 1 ? wsize : 1) + 7u) & ~(size_t)7u;
        const size_t thr_stride = blk_stride + wrk_stride;
        double *tbuf = gdft_take((size_t)nth * thr_stride * sizeof(double));
        if (!tbuf)
            return gdft_arena_free(vm), -1;
#pragma omp parallel num_threads(nth)
        {
            const int tid = gdft_tid();
            double *restrict mine = vp_parts + (size_t)tid * vp_stride;
            double *blk = tbuf + (size_t)tid * thr_stride;
            double *work = blk + blk_stride;
#pragma omp for schedule(guided) nowait
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t i = s->p_sh0[pair], j = s->p_sh1[pair];
                const int64_t ni = m->ao_offs[i + 1] - m->ao_offs[i];
                const int64_t nj = m->ao_offs[j + 1] - m->ao_offs[j];
                const int64_t r0 = s->p_roff[pair];
                const double qij = s->p_q[pair];
                const double *restrict dp = dpack + r0;
                for (int64_t p = 0; p < np; p++) {
                    if (qij * s->q_gp[p] < _SOLV_PAIR_TOL)
                        continue;
                    int shs[3] = { (int)i, (int)j, (int)(nbas_orb + p) };
                    if (!fn(blk, NULL, shs, s->atm, natm, s->bas, (int)s->nsh, s->env, s->opt, work))
                        continue;
                    double acc = 0.0;
                    if (i == j) {
                        int64_t loc = 0;
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b <= a; b++)
                                acc += dp[loc++] * blk[b * ni + a];
                    } else {
                        int64_t loc = 0;
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b < nj; b++)
                                acc += dp[loc++] * blk[b * ni + a];
                    }
                    mine[p] += scale * acc;
                }
            }
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *restrict src = vp_parts + (size_t)t * vp_stride;
        for (int64_t p = 0; p < np; p++)
            v_out[p] += src[p];
    }
    gdft_arena_free(vm);
    return 0;
}

/* mat_out[mu,nu] = beta * mat_out[mu,nu] + scale * sum_p chg[p] * <mu nu | g_p> */
static int solv_fock_mat(const struct gdft_solv *s, const gdft_mol *m, const double *chg, double scale, double beta,
    double *mat_out) {
    const int64_t np = s->np, rows = s->rows;
    if (rows == 0 || np == 0) {
        if (beta == 0.0)
            memset(mat_out, 0, (size_t)(s->n * s->n) * sizeof(double));
        else if (beta != 1.0)
            for (int64_t e = 0; e < s->n * s->n; e++)
                mat_out[e] *= beta;
        return 0;
    }
    enum { _SOLV_PAR_WORK_MIN = 262144 };
    double *fpack = s->f_pack;
    const int nth = (s->nthreads > 1 && (!s->ints || rows * np >= _SOLV_PAR_WORK_MIN)) ? s->nthreads : 1;
    if (s->ints) {
        const double *restrict ints = s->ints;
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t r = 0; r < rows; r++)
            fpack[r] = scale * solv_dot(ints + r * np, chg, np);
    } else {
        const int64_t npairs = s->npairs, nbas_orb = m->nbas;
        const int natm = m->natm + (int)np;
        const int64_t fn_addr = s->ci->eri3c;
        const _solv_intg_fn fn = (_solv_intg_fn)(intptr_t)fn_addr;
        const int64_t wsize = gdft_query_work(fn_addr, 3, s->atm, natm, s->bas, (int)s->nsh, s->env);
        int64_t max_ni = 1;
        for (int64_t sh = 0; sh < nbas_orb; sh++) {
            const int64_t ni = m->ao_offs[sh + 1] - m->ao_offs[sh];
            if (ni > max_ni)
                max_ni = ni;
        }
        const size_t blk_stride = ((size_t)(max_ni * max_ni) + 7u) & ~(size_t)7u;
        const size_t wrk_stride = ((size_t)(wsize > 1 ? wsize : 1) + 7u) & ~(size_t)7u;
        const size_t thr_stride = blk_stride + wrk_stride;
        const gdft_mark fm = gdft_arena_mark();
        double *tbuf = gdft_take((size_t)nth * thr_stride * sizeof(double));
        if (!tbuf)
            return gdft_arena_free(fm), -1;
#pragma omp parallel num_threads(nth)
        {
            double *blk = tbuf + (size_t)gdft_tid() * thr_stride;
            double *work = blk + blk_stride;
#pragma omp for schedule(guided) nowait
            for (int64_t pair = 0; pair < npairs; pair++) {
                const int64_t i = s->p_sh0[pair], j = s->p_sh1[pair];
                const int64_t ni = m->ao_offs[i + 1] - m->ao_offs[i];
                const int64_t nj = m->ao_offs[j + 1] - m->ao_offs[j];
                const int64_t r0 = s->p_roff[pair], rcnt = s->p_roff[pair + 1] - r0;
                const double qij = s->p_q[pair];
                double *restrict fp = fpack + r0;
                for (int64_t loc = 0; loc < rcnt; loc++)
                    fp[loc] = 0.0;
                for (int64_t p = 0; p < np; p++) {
                    const double qp = scale * chg[p];
                    if (qp == 0.0 || qij * s->q_gp[p] < _SOLV_PAIR_TOL)
                        continue;
                    int shs[3] = { (int)i, (int)j, (int)(nbas_orb + p) };
                    if (!fn(blk, NULL, shs, s->atm, natm, s->bas, (int)s->nsh, s->env, s->opt, work))
                        continue;
                    if (i == j) {
                        int64_t loc = 0;
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b <= a; b++)
                                fp[loc++] += qp * blk[b * ni + a];
                    } else {
                        int64_t loc = 0;
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b < nj; b++)
                                fp[loc++] += qp * blk[b * ni + a];
                    }
                }
            }
        }
        gdft_arena_free(fm);
    }
    solv_scatter_sym(s, fpack, beta, mat_out);
    return 0;
}

/* Build shell-pair Schwarz bounds, screened packed pair tables, and cached (rows, np) integrals if <= INT_BYTES. */
static int solv_init_integrals(struct gdft_solv *s, const gdft_mol *m) {
    const int64_t nbas = m->nbas, np = s->np;
    const int64_t max_pairs = nbas * (nbas + 1) / 2;
    s->schwarz = malloc((size_t)(nbas * nbas) * sizeof(double));
    s->q_gp = malloc((size_t)np * sizeof(double));
    if (!s->schwarz || !s->q_gp)
        return -1;
    if (s->ci->eri) {
        const gdft_mark sm = gdft_arena_mark();
        int64_t *sh0 = gdft_take((size_t)max_pairs * sizeof(int64_t));
        int64_t *sh1 = gdft_take((size_t)max_pairs * sizeof(int64_t));
        if (!sh0 || !sh1)
            return gdft_arena_free(sm), -1;
        gdft_sh_pairs(0, nbas, sh0, sh1);
        const int64_t w2 = gdft_query_work(s->ci->eri, 4, m->atm, m->natm, m->bas, m->nbas, m->env);
        gdft_schwarz(s->ci->eri, 0, w2, s->schwarz, m->ao_offs, sh0, sh1, max_pairs, nbas,
            m->atm, m->natm, m->bas, m->nbas, m->env, s->nthreads);
        gdft_arena_free(sm);
    } else {
        for (int64_t e = 0; e < nbas * nbas; e++)
            s->schwarz[e] = 1.0;
    }
    double q_gp_max = 0.0;
    for (int64_t p = 0; p < np; p++) {
        const double alpha = s->expn[p] * s->expn[p];
        const double qg = pow(2.0 * alpha / M_PI, 0.25);
        s->q_gp[p] = qg;
        if (qg > q_gp_max)
            q_gp_max = qg;
    }
    int64_t npairs = 0, rows = 0;
    for (int64_t i = 0; i < nbas; i++) {
        const int64_t ni = m->ao_offs[i + 1] - m->ao_offs[i];
        for (int64_t j = 0; j <= i; j++) {
            if (s->schwarz[i * nbas + j] * q_gp_max < _SOLV_PAIR_TOL)
                continue;
            const int64_t nj = m->ao_offs[j + 1] - m->ao_offs[j];
            npairs++;
            rows += (i == j) ? (ni * (ni + 1) / 2) : (ni * nj);
        }
    }
    s->npairs = npairs;
    s->rows = rows;
    const size_t np_alloc = (size_t)(npairs > 0 ? npairs : 1);
    const size_t r_alloc = (size_t)(rows > 0 ? rows : 1);
    s->p_sh0 = malloc(np_alloc * sizeof(int64_t));
    s->p_sh1 = malloc(np_alloc * sizeof(int64_t));
    s->p_roff = malloc((size_t)(npairs + 1) * sizeof(int64_t));
    s->p_q = malloc(np_alloc * sizeof(double));
    s->p_ao0 = malloc(r_alloc * sizeof(int64_t));
    s->p_ao1 = malloc(r_alloc * sizeof(int64_t));
    s->p_off = malloc(r_alloc * sizeof(double));
    s->d_pack = malloc(r_alloc * sizeof(double));
    s->f_pack = malloc(r_alloc * sizeof(double));
    if (!s->p_sh0 || !s->p_sh1 || !s->p_roff || !s->p_q || !s->p_ao0 || !s->p_ao1 || !s->p_off
        || !s->d_pack || !s->f_pack)
        return -1;
    int64_t pidx = 0, ridx = 0;
    s->p_roff[0] = 0;
    for (int64_t i = 0; i < nbas; i++) {
        const int64_t i0 = m->ao_offs[i], ni = m->ao_offs[i + 1] - i0;
        for (int64_t j = 0; j <= i; j++) {
            const double qij = s->schwarz[i * nbas + j];
            if (qij * q_gp_max < _SOLV_PAIR_TOL)
                continue;
            const int64_t j0 = m->ao_offs[j], nj = m->ao_offs[j + 1] - j0;
            s->p_sh0[pidx] = i;
            s->p_sh1[pidx] = j;
            s->p_q[pidx] = qij;
            if (i == j) {
                for (int64_t a = 0; a < ni; a++)
                    for (int64_t b = 0; b <= a; b++) {
                        s->p_ao0[ridx] = i0 + a;
                        s->p_ao1[ridx] = i0 + b;
                        s->p_off[ridx] = (a == b) ? 0.0 : 1.0;
                        ridx++;
                    }
            } else {
                for (int64_t a = 0; a < ni; a++)
                    for (int64_t b = 0; b < nj; b++) {
                        s->p_ao0[ridx] = i0 + a;
                        s->p_ao1[ridx] = j0 + b;
                        s->p_off[ridx] = 1.0;
                        ridx++;
                    }
            }
            pidx++;
            s->p_roff[pidx] = ridx;
        }
    }
    if (rows > 0 && rows * np * (int64_t)sizeof(double) <= INT_BYTES) {
        s->ints = malloc((size_t)(rows * np) * sizeof(double));
        if (s->ints && surface_ints_packed(s, m, s->ints))
            return -1;
    }
    return 0;
}

/* Domain-decomposition COSMO / PCM initialization: sparse cavity, exposed point-charge basis, and atomic Becke grid. */
static int dd_open(struct gdft_solv *s, const gdft_job *job, const gdft_mol *m) {
    const int natm = m->natm;
    const int lmax = 6, nlm = (lmax + 1) * (lmax + 1);
    const double eta = 0.1;
    const int ngrid = LEBC_N;
    const gdft_mark dom = gdft_arena_mark();
    double *rad = gdft_take((size_t)natm * sizeof(double));
    double pts_1sph[3 * LEBC_N], wts_1sph[LEBC_N];
    if (!rad)
        return -1;
    const int radii_dflt = !s->radii_model && !(s->radii_scale > 0.0) && !(s->a0 != 0.0);
    for (int a = 0; a < natm; a++) {
        const int z = m->z[a];
        if (z < 1 || z > 102) {
            gdft_arena_free(dom);
            return -1;
        }
        if (radii_dflt)
            rad[a] = RADII_SCALE * gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, z, s->smd_a) * BOHR_ANG;
        else
            rad[a] = gdft_solv_cavity_radius(s->radii_model, z, s->smd_a, s->radii_scale, s->smd, s->a0) * BOHR_ANG;
        rad[a] = gdft_solv_floor_radius(rad[a], s->rmin);
    }
    for (int k = 0; k < ngrid; k++) {
        pts_1sph[3 * k + 0] = LEBC[k][0];
        pts_1sph[3 * k + 1] = LEBC[k][1];
        pts_1sph[3 * k + 2] = LEBC[k][2];
        wts_1sph[k] = LEBC[k][3];
    }
    if (gdft_ddcosmo_init(&s->dd, natm, s->ctrs, rad, lmax, eta, ngrid, pts_1sph, wts_1sph, s->is_ddpcm, s->nthreads)) {
        gdft_arena_free(dom);
        return -1;
    }

    /* Collect exposed cavity surface points (ui > 0) for exact 3c2e point-charge integrals. */
    int64_t np = 0;
    for (int a = 0; a < natm; a++)
        for (int k = 0; k < ngrid; k++)
            np += (s->dd.ui[a * ngrid + k] > 0.0);
    if (np == 0) {
        gdft_arena_free(dom);
        return -1;
    }
    s->np = np;
    s->pts = malloc((size_t)(3 * np) * sizeof(double));
    s->expn = malloc((size_t)np * sizeof(double));
    s->own = malloc((size_t)np * sizeof(int64_t));
    s->dd_gidx = malloc((size_t)np * sizeof(int64_t));
    s->dd_X = calloc((size_t)(natm * nlm), sizeof(double));
    s->dd_S = calloc((size_t)(natm * nlm), sizeof(double));
    if (!s->pts || !s->expn || !s->own || !s->dd_gidx || !s->dd_X || !s->dd_S) {
        gdft_arena_free(dom);
        return -1;
    }
    for (int a = 0, p = 0; a < natm; a++) {
        for (int k = 0; k < ngrid; k++) {
            if (!(s->dd.ui[a * ngrid + k] > 0.0))
                continue;
            for (int x = 0; x < 3; x++)
                s->pts[3 * p + x] = s->ctrs[3 * a + x] + rad[a] * pts_1sph[3 * k + x];
            s->expn[p] = 1e8; /* alpha = expn^2 = 1e16: exact point charge in libcint */
            s->own[p] = a;
            s->dd_gidx[p] = k;
            p++;
        }
    }
    if (charges_basis(s, job, m)) {
        gdft_arena_free(dom);
        return -1;
    }

    const int64_t nn = s->n * s->n;
    s->block = INT_BYTES / (4 * nn * (int64_t)sizeof(double));
    if (s->block < 1)
        s->block = 1;
    if (s->block > np)
        s->block = np;
    s->vnuc = malloc((size_t)np * sizeof(double));
    s->volt = malloc((size_t)np * sizeof(double));
    s->volt_work = malloc((size_t)np * sizeof(double));
    s->charges = malloc((size_t)np * sizeof(double));
    s->volt_f = malloc((size_t)np * sizeof(double));
    s->chg_f = malloc((size_t)np * sizeof(double));
    if (!s->vnuc || !s->volt || !s->volt_work || !s->charges || !s->volt_f || !s->chg_f) {
        gdft_arena_free(dom);
        return -1;
    }
    for (int64_t p = 0; p < np; p++) {
        double vn = 0.0;
        const double px = s->pts[3 * p], py = s->pts[3 * p + 1], pz = s->pts[3 * p + 2];
        for (int a = 0; a < natm; a++) {
            const double dx = px - s->ctrs[3 * a], dy = py - s->ctrs[3 * a + 1], dz = pz - s->ctrs[3 * a + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1e-14)
                vn += s->chg[a] / r;
        }
        s->vnuc[p] = vn;
    }
    if (solv_init_integrals(s, m)) {
        gdft_arena_free(dom);
        return -1;
    }

    /* Build atomic Becke-partitioned quadrature grid for solute multipole Psi and Fock V1. */
    const double ln2 = log(2.0);
    const int nang_becke = LEB_N;
    int64_t *raw_off = gdft_take((size_t)(natm + 1) * sizeof(int64_t));
    if (!raw_off) {
        gdft_arena_free(dom);
        return -1;
    }
    raw_off[0] = 0;
    for (int a = 0; a < natm; a++) {
        const int nrad = (m->z[a] == 1) ? 50 : 75;
        raw_off[a + 1] = raw_off[a] + (int64_t)nrad * (int64_t)nang_becke;
    }
    const int64_t np_raw = raw_off[natm];
    double *raw_pts = gdft_take((size_t)(3 * np_raw) * sizeof(double));
    double *raw_wts = gdft_take((size_t)np_raw * sizeof(double));
    int64_t *raw_own = gdft_take((size_t)np_raw * sizeof(int64_t));
    double *becke_w = gdft_take((size_t)np_raw * sizeof(double));
    s->dd_inv_dist = calloc((size_t)(natm * natm), sizeof(double));
    s->dd_adj = calloc((size_t)(natm * natm), sizeof(double));
    if (!raw_pts || !raw_wts || !raw_own || !becke_w || !s->dd_inv_dist || !s->dd_adj) {
        gdft_arena_free(dom);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const double ra_bs = bs_rad(m->z[a]);
        for (int b = 0; b < natm; b++) {
            if (a == b)
                continue;
            const double dx = s->ctrs[3 * a] - s->ctrs[3 * b];
            const double dy = s->ctrs[3 * a + 1] - s->ctrs[3 * b + 1];
            const double dz = s->ctrs[3 * a + 2] - s->ctrs[3 * b + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            s->dd_inv_dist[a * natm + b] = d > 1e-12 ? 1.0 / d : 0.0;
            const double rb_bs = bs_rad(m->z[b]);
            const double chi = sqrt(ra_bs / rb_bs);
            const double u = (chi - 1.0) / (chi + 1.0);
            double aab = u / (u * u - 1.0);
            if (aab > 0.5)
                aab = 0.5;
            if (aab < -0.5)
                aab = -0.5;
            s->dd_adj[a * natm + b] = aab;
        }
    }
    for (int a = 0; a < natm; a++) {
        int64_t pos = raw_off[a];
        const int nrad = (m->z[a] == 1) ? 50 : 75;
        const double step = M_PI / (double)(nrad + 1);
        for (int ir = 1; ir <= nrad; ir++) {
            const double ang = step * (double)ir;
            const double node = cos(ang);
            const double logt = log((1.0 - node) / 2.0);
            const double r = -pow(1.0 + node, 0.6) * logt / ln2;
            const double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 * (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
            const double wr = r * r * dr;
            for (int il = 0; il < nang_becke; il++) {
                raw_pts[3 * pos + 0] = s->ctrs[3 * a + 0] + r * LEB_PTS[il][0];
                raw_pts[3 * pos + 1] = s->ctrs[3 * a + 1] + r * LEB_PTS[il][1];
                raw_pts[3 * pos + 2] = s->ctrs[3 * a + 2] + r * LEB_PTS[il][2];
                raw_wts[pos] = wr * LEB_PTS[il][3];
                raw_own[pos] = a;
                pos++;
            }
        }
    }
    gdft_becke(raw_pts, raw_own, np_raw, s->ctrs, natm, s->dd_inv_dist, s->dd_adj, 3, becke_w, s->nthreads);

    s->dd_atom_off = calloc((size_t)(natm + 1), sizeof(int64_t));
    if (!s->dd_atom_off) {
        gdft_arena_free(dom);
        return -1;
    }
    int64_t ng = 0;
    for (int a = 0; a < natm; a++) {
        for (int64_t p = raw_off[a]; p < raw_off[a + 1]; p++)
            if (raw_wts[p] * becke_w[p] > 1e-12)
                ng++;
        s->dd_atom_off[a + 1] = ng;
    }
    s->dd_ng = ng;
    s->dd_gpts = malloc((size_t)(3 * ng) * sizeof(double));
    s->dd_gpts_aos = malloc((size_t)(3 * ng) * sizeof(double));
    s->dd_gwts = malloc((size_t)ng * sizeof(double));
    s->dd_grad_wts = malloc((size_t)ng * sizeof(double));
    s->dd_gown = malloc((size_t)ng * sizeof(int64_t));
    s->dd_fac_pol = malloc((size_t)(ng * nlm) * sizeof(double));
    if (!s->dd_gpts || !s->dd_gpts_aos || !s->dd_gwts || !s->dd_grad_wts || !s->dd_gown || !s->dd_fac_pol) {
        gdft_arena_free(dom);
        return -1;
    }
    for (int a = 0, dst = 0; a < natm; a++) {
        const double ra = rad[a];
        const double inv_ra = 1.0 / ra;
        for (int64_t p = raw_off[a]; p < raw_off[a + 1]; p++) {
            const double w = raw_wts[p] * becke_w[p];
            if (!(w > 1e-12))
                continue;
            const double px = raw_pts[3 * p + 0], py = raw_pts[3 * p + 1], pz = raw_pts[3 * p + 2];
            s->dd_gpts[0 * ng + dst] = px;
            s->dd_gpts[1 * ng + dst] = py;
            s->dd_gpts[2 * ng + dst] = pz;
            s->dd_gpts_aos[3 * dst + 0] = px;
            s->dd_gpts_aos[3 * dst + 1] = py;
            s->dd_gpts_aos[3 * dst + 2] = pz;
            s->dd_gwts[dst] = w;
            s->dd_grad_wts[dst] = raw_wts[p];
            s->dd_gown[dst] = a;
            const double vx = px - s->ctrs[3 * a + 0];
            const double vy = py - s->ctrs[3 * a + 1];
            const double vz = pz - s->ctrs[3 * a + 2];
            const double r = sqrt(vx * vx + vy * vy + vz * vz);
            double pol[49];
            gdft_ddcosmo_solid_harm(vx, vy, vz, lmax, pol, NULL, NULL);
            double *fp = s->dd_fac_pol + (size_t)dst * (size_t)nlm;
            if (r <= ra) {
                double rpow = inv_ra;
                for (int l = 0; l <= lmax; l++) {
                    const double fac = (4.0 * M_PI / (double)(2 * l + 1)) * rpow;
                    for (int m_i = -l; m_i <= l; m_i++)
                        fp[l * l + l + m_i] = fac * pol[l * l + l + m_i];
                    rpow *= inv_ra;
                }
            } else {
                const double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double ra_pow = 1.0, inv_r2l1 = inv_r;
                for (int l = 0; l <= lmax; l++) {
                    const double fac = (4.0 * M_PI / (double)(2 * l + 1)) * ra_pow * inv_r2l1;
                    for (int m_i = -l; m_i <= l; m_i++)
                        fp[l * l + l + m_i] = fac * pol[l * l + l + m_i];
                    ra_pow *= ra;
                    inv_r2l1 *= inv_r2;
                }
            }
            dst++;
        }
    }
    gdft_arena_free(dom);

    /* Cache AO values on the atomic grid when it fits in half of INT_BYTES. */
    if (s->n * ng * (int64_t)sizeof(double) <= INT_BYTES / 2) {
        int64_t *all_sh = gdft_take((size_t)m->nbas * sizeof(int64_t));
        s->dd_ao = malloc((size_t)(s->n * ng) * sizeof(double));
        if (all_sh && s->dd_ao) {
            for (int64_t sh = 0; sh < m->nbas; sh++)
                all_sh[sh] = sh;
            if (gdft_xc_bas_eval(&m->xc_basis, s->dd_gpts, ng, 64, 0, all_sh, m->nbas, s->n, s->nthreads, s->dd_ao)) {
                free(s->dd_ao);
                s->dd_ao = NULL;
            }
        } else {
            free(s->dd_ao);
            s->dd_ao = NULL;
        }
        gdft_arena_free(dom);
    }
    return 0;
}

static int dd_fock_core(struct gdft_solv *s, const gdft_mol *m, const double *dens, int with_nuc, double eps_use,
    double scl_use, double *fock, double *energy, int accumulate) {
    const int64_t n = s->n, nn = n * n, np = s->np, natm = s->natm, ng = s->dd_ng;
    const int nlm = s->dd.nlm, ngrid = s->dd.ngrid;
    const int64_t ndim = natm * (int64_t)nlm;

    const gdft_mark dm = gdft_arena_mark();
    double *phi = gdft_take_zeros((size_t)ndim * sizeof(double));
    double *phi_eff = gdft_take((size_t)ndim * sizeof(double));
    double *X = gdft_take((size_t)ndim * sizeof(double));
    double *psi = gdft_take_zeros((size_t)ndim * sizeof(double));
    double *S = gdft_take((size_t)ndim * sizeof(double));
    double *S_eff = gdft_take((size_t)ndim * sizeof(double));
    double *xi = gdft_take_zeros((size_t)np * sizeof(double));
    double *v1 = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)(nn > np ? nn : np) * sizeof(double));
    if (!phi || !phi_eff || !X || !psi || !S || !S_eff || !xi || !v1 || !tmp) {
        gdft_arena_free(dm);
        return -1;
    }

    const int prev_thr = (s->bl->get_threads && s->nthreads > 1) ? s->bl->get_threads() : 0;
    if (prev_thr > 0)
        s->bl->set_threads(s->nthreads);

    /* 1) Surface electrostatic potential at exposed points: V = V_nuc - V_elec. */
    (void)tmp;
    if (with_nuc)
        memcpy(s->volt, s->vnuc, (size_t)np * sizeof(double));
    else
        memset(s->volt, 0, (size_t)np * sizeof(double));
    if (solv_vpot(s, m, dens, -1.0, s->volt)) {
        if (prev_thr > 0)
            s->bl->set_threads(prev_thr);
        gdft_arena_free(dm);
        return -1;
    }

    /* 2) Project exposed potential onto spherical harmonics: Phi_{j,lm} = -sum_n w_n u_j(n) Y_{lm}(s_n) V_{j,n}. */
    for (int64_t p = 0; p < np; p++) {
        const int64_t j = s->own[p], k = s->dd_gidx[p];
        const double wuv = -s->dd.wts_1sph[k] * s->dd.ui[j * ngrid + k] * s->volt[p];
        double *phij = phi + j * nlm;
        for (int a = 0; a < nlm; a++)
            phij[a] += wuv * s->dd.ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)k];
    }

    /* 3) Solve L X = Phi (with ddPCM A_diele^{-1} A_inf pre-operator when is_ddpcm != 0). */
    int status = 0;
    if (s->is_ddpcm)
        status = gdft_ddpcm_apply_A_ratio(&s->dd, eps_use, phi, phi_eff, 0, 1e-11, 100, NULL);
    else
        memcpy(phi_eff, phi, (size_t)ndim * sizeof(double));
    if (!status)
        status = gdft_ddcosmo_solve(&s->dd, phi_eff, X, 0, 1e-11, 100, NULL);

    /* 4) Evaluate solute multipole Psi and first Fock matrix V1 on the atomic Becke grid. */
    if (!status) {
        if (with_nuc) {
            const double s4pi = sqrt(4.0 * M_PI);
            for (int64_t a = 0; a < natm; a++)
                psi[a * nlm] = s4pi * s->chg[a] / s->dd.rad[a];
        }
        const int64_t bmax = s->dd_ao ? ng : (ng < 4096 ? ng : 4096);
        double *ao_blk = s->dd_ao ? NULL : gdft_take((size_t)(n * bmax) * sizeof(double));
        double *dao_d = gdft_take((size_t)(n * bmax) * sizeof(double));
        double *wao = gdft_take((size_t)(n * bmax) * sizeof(double));
        int64_t *all_sh = s->dd_ao ? NULL : gdft_take((size_t)m->nbas * sizeof(int64_t));
        if ((!s->dd_ao && (!ao_blk || !all_sh)) || !dao_d || !wao) {
            status = -1;
        } else {
            if (all_sh)
                for (int64_t sh = 0; sh < m->nbas; sh++)
                    all_sh[sh] = sh;
            for (int64_t g0 = 0; g0 < ng && !status; g0 += bmax) {
                const int64_t nb = ng - g0 < bmax ? ng - g0 : bmax;
                const double *ao = NULL;
                if (s->dd_ao) {
                    ao = s->dd_ao; /* full (n, ng) with g0 == 0, nb == ng */
                } else {
                    const gdft_mark pm = gdft_arena_mark();
                    double *pts_b = gdft_take((size_t)(3 * nb) * sizeof(double));
                    if (!pts_b) {
                        status = -1;
                        break;
                    }
                    memcpy(pts_b + 0 * nb, s->dd_gpts + 0 * ng + g0, (size_t)nb * sizeof(double));
                    memcpy(pts_b + 1 * nb, s->dd_gpts + 1 * ng + g0, (size_t)nb * sizeof(double));
                    memcpy(pts_b + 2 * nb, s->dd_gpts + 2 * ng + g0, (size_t)nb * sizeof(double));
                    status = gdft_xc_bas_eval(&m->xc_basis, pts_b, nb, 64, 0, all_sh, m->nbas, n, s->nthreads, ao_blk);
                    gdft_arena_free(pm);
                    if (status)
                        break;
                    ao = ao_blk;
                }
                /* dao_d (n, nb) = dens (n, n) * ao (n, nb) */
                s->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0, dens, n, ao, nb, 0.0, dao_d, nb);
                for (int64_t p = 0; p < nb; p++) {
                    const int64_t gp = g0 + p;
                    const int64_t a = s->dd_gown[gp];
                    const double wp = s->dd_gwts[gp];
                    double rho = 0.0;
                    for (int64_t mu = 0; mu < n; mu++)
                        rho += ao[mu * nb + p] * dao_d[mu * nb + p];
                    const double wrho = -wp * rho;
                    const double *fp = s->dd_fac_pol + (size_t)gp * (size_t)nlm;
                    double *psia = psi + a * nlm;
                    const double *Xa = X + a * nlm;
                    double eta_p = 0.0;
                    for (int lm = 0; lm < nlm; lm++) {
                        psia[lm] += wrho * fp[lm];
                        eta_p += fp[lm] * Xa[lm];
                    }
                    const double weta = wp * eta_p;
                    for (int64_t mu = 0; mu < n; mu++)
                        wao[mu * nb + p] = weta * ao[mu * nb + p];
                }
                /* v1 (n, n) -= ao (n, nb) * wao^T (nb, n) */
                s->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nb, -1.0, ao, nb, wao, nb, 1.0, v1, n);
            }
        }
        /* released with dm */
    }

    /* 5) Solve adjoint L^T S = Psi (and apply A_ratio^T for ddPCM). */
    if (!status)
        status = gdft_ddcosmo_solve(&s->dd, psi, S, 1, 1e-11, 100, NULL);
    if (!status) {
        if (s->is_ddpcm)
            status = gdft_ddpcm_apply_A_ratio(&s->dd, eps_use, S, S_eff, 1, 1e-11, 100, NULL);
        else
            memcpy(S_eff, S, (size_t)ndim * sizeof(double));
    }

    /* 6) Effective surface weights xi_p and second Fock matrix V2 = +sum_p xi_p * (mu nu | r_p). */
    if (!status) {
        for (int64_t p = 0; p < np; p++) {
            const int64_t j = s->own[p], k = s->dd_gidx[p];
            const double *Sj = S_eff + j * nlm;
            double s_val = 0.0;
            for (int a = 0; a < nlm; a++)
                s_val += s->dd.ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)k] * Sj[a];
            xi[p] = s->dd.wts_1sph[k] * s->dd.ui[j * ngrid + k] * s_val;
        }
        status = solv_fock_mat(s, m, xi, 1.0, 1.0, v1);
        const double half_f = 0.5 * scl_use;
        if (energy) {
            double e_dot = 0.0;
            for (int64_t i = 0; i < ndim; i++)
                e_dot += psi[i] * X[i];
            *energy = half_f * e_dot;
        }
        if (accumulate) {
            for (int64_t e = 0; e < nn; e++)
                fock[e] += half_f * v1[e];
        } else {
            for (int64_t e = 0; e < nn; e++)
                fock[e] = half_f * v1[e];
        }
        if (with_nuc) {
            memcpy(s->dd_X, X, (size_t)ndim * sizeof(double));
            memcpy(s->dd_S, S, (size_t)ndim * sizeof(double));
            for (int64_t p = 0; p < np; p++)
                s->charges[p] = -half_f * xi[p];
        }
    }

    if (prev_thr > 0)
        s->bl->set_threads(prev_thr);
    gdft_arena_free(dm);
    return status ? -1 : 0;
}

static int ints_grad(const struct gdft_solv *s, const gdft_mol *m, const double *dens, const double *chg, double *grad);

static int dd_grad(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *grad) {
    const int64_t n = s->n, np = s->np, natm = s->natm, ng = s->dd_ng;
    const int nlm = s->dd.nlm, ngrid = s->dd.ngrid;
    const double half_f = 0.5 * s->scl;

    /* 1) -0.5 * f(eps) * S^T (dL/dR) X in O(N) time. */
    gdft_ddcosmo_grad_L(&s->dd, s->dd_S, s->dd_X, half_f, grad);

    /* 2) +0.5 * f(eps) * S . dPhi/dR: switching weight ui derivative + nuclear/electronic potential derivatives. */
    const gdft_mark gm = gdft_arena_mark();
    double *v_full = gdft_take_zeros((size_t)(natm * ngrid) * sizeof(double));
    double *nuc_atom = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
    double *nuc_pt = gdft_take_zeros((size_t)(3 * np) * sizeof(double));
    double *elec_tot = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
    if (!v_full || !nuc_atom || !nuc_pt || !elec_tot) {
        gdft_arena_free(gm);
        return -1;
    }
    for (int64_t p = 0; p < np; p++)
        v_full[s->own[p] * ngrid + s->dd_gidx[p]] = s->volt[p];
    gdft_ddcosmo_grad_ui(&s->dd, s->dd_S, v_full, half_f, grad);

    gdft_nuc_frc(s->pts, s->expn, s->ctrs, s->chg, s->charges, np, natm, nuc_atom, nuc_pt);
    int status = ints_grad(s, m, dens, s->charges, elec_tot);
    if (!status) {
        for (int64_t p = 0; p < np; p++) {
            const int64_t ow = s->own[p];
            for (int x = 0; x < 3; x++)
                grad[3 * ow + x] += nuc_pt[3 * p + x];
        }
        for (int64_t e = 0; e < 3 * natm; e++)
            grad[e] += nuc_atom[e] + elec_tot[e];
    }
    if (status) {
        gdft_arena_free(gm);
        return -1;
    }

    /* 3) +0.5 * f(eps) * dPsi/dR . X: Becke weight derivative (moving-grid-point TI) + AO derivative on atomic grid. */
    const int64_t bmax = ng < 4096 ? ng : 4096;
    double *becke_vals = gdft_take_zeros((size_t)bmax * sizeof(double));
    double *becke_dw = gdft_take((size_t)(3 * natm * bmax) * sizeof(double));
    double *ao_d1 = gdft_take((size_t)(4 * n * bmax) * sizeof(double));
    double *dao_d = gdft_take((size_t)(n * bmax) * sizeof(double));
    double *pts_b = gdft_take((size_t)(3 * bmax) * sizeof(double));
    int64_t *all_sh = gdft_take((size_t)m->nbas * sizeof(int64_t));
    if (!becke_vals || !becke_dw || !ao_d1 || !dao_d || !pts_b || !all_sh) {
        gdft_arena_free(gm);
        return -1;
    }
    for (int64_t sh = 0; sh < m->nbas; sh++)
        all_sh[sh] = sh;

    for (int64_t g0 = 0; g0 < ng && !status; g0 += bmax) {
        const int64_t nb = ng - g0 < bmax ? ng - g0 : bmax;
        memcpy(pts_b + 0 * nb, s->dd_gpts + 0 * ng + g0, (size_t)nb * sizeof(double));
        memcpy(pts_b + 1 * nb, s->dd_gpts + 1 * ng + g0, (size_t)nb * sizeof(double));
        memcpy(pts_b + 2 * nb, s->dd_gpts + 2 * ng + g0, (size_t)nb * sizeof(double));
        status = gdft_xc_bas_eval(&m->xc_basis, pts_b, nb, 64, 1, all_sh, m->nbas, n, s->nthreads, ao_d1);
        if (status)
            break;
        const double *ao0 = ao_d1;
        s->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0, dens, n, ao0, nb, 0.0, dao_d, nb);

        for (int64_t p = 0; p < nb; p++) {
            const int64_t gp = g0 + p;
            const int64_t a = s->dd_gown[gp];
            const double wp = s->dd_gwts[gp];
            const double *fp = s->dd_fac_pol + (size_t)gp * (size_t)nlm;
            const double *Xa = s->dd_X + a * nlm;
            double eta_p = 0.0;
            for (int lm = 0; lm < nlm; lm++)
                eta_p += fp[lm] * Xa[lm];
            double rho = 0.0, drho[3] = { 0.0, 0.0, 0.0 };
            for (int64_t mu = 0; mu < n; mu++) {
                const double d_mu = dao_d[mu * nb + p];
                rho += ao0[mu * nb + p] * d_mu;
                const int amu = m->sh_atm[m->ao_sh[mu]];
                const double w_mu = 2.0 * half_f * wp * eta_p * d_mu;
                for (int x = 0; x < 3; x++) {
                    const double g_mu = ao_d1[(1 + x) * n * nb + mu * nb + p];
                    drho[x] += 2.0 * g_mu * d_mu;
                    grad[3 * amu + x] += w_mu * g_mu;
                }
            }
            becke_vals[p] = -half_f * rho * eta_p;
            for (int x = 0; x < 3; x++)
                grad[3 * a + x] -= half_f * wp * eta_p * drho[x];
        }
        /* Total derivative of moving-atom Becke weight W_a(R_a + dr_p): dW_a/dR_B for B != a, and -sum_{B!=a} for B == a. */
        gdft_becke_pts_d1(s->dd_gpts_aos + 3 * g0, s->dd_gown + g0, s->dd_grad_wts + g0, nb, s->ctrs, natm,
            s->dd_inv_dist, s->dd_adj, 3, becke_dw);
        for (int64_t p = 0; p < nb; p++) {
            const double vp = becke_vals[p];
            if (vp == 0.0)
                continue;
            const int64_t own = s->dd_gown[g0 + p];
            for (int64_t b = 0; b < natm; b++) {
                if (b == own)
                    continue;
                for (int x = 0; x < 3; x++) {
                    const double dw = becke_dw[(3 * b + x) * nb + p] * vp;
                    grad[3 * b + x] += dw;
                    grad[3 * own + x] -= dw;
                }
            }
        }
    }
    gdft_arena_free(gm);
    return status ? -1 : 0;
}

struct gdft_solv *gdft_solv_open(const gdft_job *job, const gdft_mol *m) {
    struct gdft_solv *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    const int natm = m->natm;
    const double eps = job->eps, eps_inf = job->eps_inf > 0.0 ? job->eps_inf : eps;
    s->n = m->nao, s->natm = natm, s->nthreads = job->nthreads, s->bl = job->bl, s->ci = job->ci;
    s->cpcm = job->cpcm, s->smd = job->smd, s->smd_a = job->smd_a;
    s->is_dd = (job->scrf_mode == GDFT_SCRF_DDCOSMO || job->scrf_mode == GDFT_SCRF_DDPCM);
    s->is_ddpcm = (job->scrf_mode == GDFT_SCRF_DDPCM);
    s->eps = eps, s->eps_inf = eps_inf;
    s->radii_model = job->solv_radii_model, s->radii_scale = (double)job->solv_radii_scale;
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
    s->scl = (double)gdft_solv_feps(eps, s->cpcm, job->scrf_mode);
    s->scl_inf = (double)gdft_solv_feps(eps_inf, s->cpcm, job->scrf_mode);
    s->ctrs = malloc((size_t)(3 * natm) * sizeof(double)), s->chg = malloc((size_t)natm * sizeof(double));
    int status = !s->ctrs || !s->chg;
    for (int a = 0; a < natm && !status; a++) {
        for (int x = 0; x < 3; x++)
            s->ctrs[3 * a + x] = m->xyz_f[3 * a + x];
        s->chg[a] = (double)m->zval[a];
    }
    if (!status && s->is_dd) {
        status = dd_open(s, job, m);
        if (status)
            gdft_solv_close(s), s = NULL;
        return s;
    }
    status = status || cavity(s, m) || surface(s) || charges_basis(s, job, m);
    if (!status) {
        const int64_t np = s->np, nn = s->n * s->n;
        s->block = INT_BYTES / (4 * nn * (int64_t)sizeof(double));
        if (s->block < 1)
            s->block = 1;
        if (s->block > np)
            s->block = np;
        s->vnuc = malloc((size_t)np * sizeof(double)), s->volt = malloc((size_t)np * sizeof(double));
        s->volt_work = malloc((size_t)np * sizeof(double)), s->charges = malloc((size_t)np * sizeof(double));
        s->volt_f = malloc((size_t)np * sizeof(double)), s->chg_f = malloc((size_t)np * sizeof(double));
        s->back = malloc((size_t)np * sizeof(double));
        status = !s->vnuc || !s->volt || !s->volt_work || !s->charges || !s->volt_f || !s->chg_f || !s->back;
        if (!status) {
            gdft_nuc_vpot(s->pts, s->expn, s->ctrs, s->chg, np, natm, s->nthreads, s->vnuc);
            status = solv_init_integrals(s, m);
        }
    }
    if (status)
        gdft_solv_close(s), s = NULL;
    return s;
}

/* apparent surface charges of a surface potential: -scl S^-1 v for the conductor, otherwise the symmetrized
 * K^-1 R v of the integral equation */
static int respond_with(const struct gdft_solv *s, double scl, const double *lu, const int64_t *piv, const double *volt,
    double *charges) {
    const int64_t np = s->np;
    if (s->cpcm) {
        for (int64_t p = 0; p < np; p++)
            charges[p] = -scl * volt[p];
        return gdft_pcm_solve(s->bl, s->np, 1, lu, piv, charges, 0);
    }
    double *back = s->back;
    memcpy(charges, volt, (size_t)np * sizeof(double));
    gdft_pcm_apply(s->bl, s->np, 1, s->dl, s->areas, scl, 0, charges);
    memcpy(back, volt, (size_t)np * sizeof(double));
    int status = gdft_pcm_solve(s->bl, s->np, 1, lu, piv, charges, 0);
    status |= gdft_pcm_solve(s->bl, s->np, 1, lu, piv, back, 1);
    gdft_pcm_apply(s->bl, s->np, 1, s->dl, s->areas, scl, 1, back);
    for (int64_t p = 0; p < np; p++)
        charges[p] = 0.5 * (charges[p] + back[p]);
    return status ? -1 : 0;
}

static int respond(const struct gdft_solv *s, const double *volt, double *charges) {
    return respond_with(s, s->scl, s->lu, s->piv, volt, charges);
}

/* Evaluate the PCM/SMD surface potential, apparent surface charges, solvation energy, and Fock contribution. */
int gdft_solv_fock(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *fock, double *energy) {
    GDFT_SPAN_FN("drv");
    if (s->is_dd)
        return dd_fock_core(s, m, dens, 1, s->eps, s->scl, fock, energy, 0);
    const int64_t np = s->np;
    const int prev_thr = (s->bl->get_threads && s->nthreads > 1) ? s->bl->get_threads() : 0;
    if (prev_thr > 0)
        s->bl->set_threads(s->nthreads);
    memcpy(s->volt, s->vnuc, (size_t)np * sizeof(double));
    int status = solv_vpot(s, m, dens, -1.0, s->volt);
    if (!status)
        status = respond(s, s->volt, s->charges);
    if (!status) {
        double sum = 0.0;
        for (int64_t p = 0; p < np; p++)
            sum += s->volt[p] * s->charges[p];
        *energy = 0.5 * sum;
        status = solv_fock_mat(s, m, s->charges, -1.0, 0.0, fock);
    }
    if (prev_thr > 0)
        s->bl->set_threads(prev_thr);
    return status ? -1 : 0;
}

/* non-equilibrium linear-response solvation potential added into pot (cnt, n, n) for symmetric transition densities;
 * route SCRF(NonEq)/TD(NonEqSolv) arrive as td_noneq=1 (td_eq=0, the default) while the ground-state SCF above
 * always uses the static scl, so a NonEq single point is bit-identical to equilibrium by construction. */
int gdft_solv_resp(struct gdft_solv *s, const gdft_mol *m, int64_t cnt, const double *dens, double *pot, int noneq) {
    GDFT_SPAN_FN("drv");
    if (s->is_dd) {
        const int64_t nn = s->n * s->n;
        const double eps_use = noneq ? s->eps_inf : s->eps;
        const double scl_use = noneq ? s->scl_inf : s->scl;
        for (int64_t c = 0; c < cnt; c++) {
            if (dd_fock_core(s, m, dens + c * nn, 0, eps_use, scl_use, pot + c * nn, NULL, 1))
                return -1;
        }
        return 0;
    }
    const int64_t n = s->n, nn = n * n, np = s->np;
    if (noneq && !s->cpcm && !s->lu_inf) {
        const gdft_mark rm = gdft_arena_mark();
        double *sys = gdft_take((size_t)(np * np) * sizeof(double));
        s->lu_inf = malloc((size_t)(np * np) * sizeof(double));
        s->piv_inf = malloc((size_t)np * sizeof(int64_t));
        if (!sys || !s->lu_inf || !s->piv_inf) {
            gdft_arena_free(rm);
            free(s->lu_inf), free(s->piv_inf);
            s->lu_inf = NULL, s->piv_inf = NULL;
            return -1;
        }
        gdft_pcm_system(s->bl, np, s->coul, s->dl, s->areas, s->scl_inf / (2.0 * (double)M_PI), sys);
        const int fail = gdft_pcm_fac(s->bl, np, sys, s->lu_inf, s->piv_inf);
        gdft_arena_free(rm);
        if (fail)
            return -1;
    }
    const double scl = noneq ? s->scl_inf : s->scl;
    const double *lu = (s->cpcm || !noneq) ? s->lu : s->lu_inf;
    const int64_t *piv = (s->cpcm || !noneq) ? s->piv : s->piv_inf;
    double *volt = s->volt_f, *chg = s->chg_f;
    for (int64_t c = 0; c < cnt; c++) {
        const double *dmat = dens + c * nn;
        double *out = pot + c * nn;
        memset(volt, 0, (size_t)np * sizeof(double));
        if (solv_vpot(s, m, dmat, -1.0, volt))
            return -1;
        if (respond_with(s, scl, lu, piv, volt, chg))
            return -1;
        if (solv_fock_mat(s, m, chg, -1.0, 1.0, out))
            return -1;
    }
    return 0;
}

/* derivative of the surface integrals: basis functions and points, contracted with the density and the charges */
static int ints_grad(const struct gdft_solv *s, const gdft_mol *m, const double *dens, const double *chg, double *grad) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    int64_t block = s->block / 3;
    if (block < 1)
        block = 1;
    const gdft_mark im = gdft_arena_mark();
    double *work = gdft_take((size_t)(3 * nn * block) * sizeof(double));
    double *pts = gdft_take_zeros((size_t)(3 * np) * sizeof(double)), *fns = gdft_take_zeros((size_t)(3 * n) * sizeof(double));
    void *opt = NULL;
    if (!work || !pts || !fns)
        return gdft_arena_free(im), -1;
    const int natm = m->natm + (int)np;
    s->ci->opt_iperi3c(&opt, s->atm, natm, s->bas, (int)s->nsh, s->env);
    for (int64_t p0 = 0; p0 < np; p0 += block) {
        const int64_t nb = np - p0 < block ? np - p0 : block;
        surface_ints(s, m, s->ci->iperi3c, opt, 3, p0, nb, work);
        for (int x = 0; x < 3; x++)
            for (int64_t mu = 0; mu < n; mu++) {
                double acc = 0.0;
                for (int64_t nu = 0; nu < n; nu++) {
                    const double d = dens[mu * n + nu];
                    const double *restrict row = work + ((x * n + mu) * n + nu) * nb;
                    double *restrict out = pts + x * np + p0;
                    double sum = 0.0;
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
            grad[3 * m->sh_atm[m->ao_sh[mu]] + x] += 2.0 * fns[x * n + mu];
        for (int64_t p = 0; p < np; p++)
            if (s->own[p] >= 0)
                grad[3 * s->own[p] + x] -= 2.0 * chg[p] * pts[x * np + p];
    }
    gdft_arena_free(im);
    return 0;
}

/* derivative of scale * v1^T Q v2 at fixed surface potentials v1, v2 */
static int operator_grad_pair(const struct gdft_solv *s, double scale, double scl, const double *lu, const int64_t *piv,
    const double *v1, const double *q1, const double *v2, const double *q2, double *pt_rows,
    double *atom_rows) {
    const int64_t np = s->np;
    const gdft_mark om = gdft_arena_mark();
    double *buf = gdft_take_zeros((size_t)(6 * np) * sizeof(double)), *rows = gdft_take((size_t)(3 * np) * sizeof(double));
    if (!buf || !rows)
        return gdft_arena_free(om), -1;
    double *first = buf, *wtd = buf + np, *second = buf + 2 * np;
    int status = 0;
    if (s->cpcm) {
        for (int64_t p = 0; p < np; p++)
            first[p] = scale * q1[p] / scl;
        gdft_coul_frc(s->pts, s->expn, first, q2, np, s->nthreads, pt_rows);
        for (int64_t p = 0; p < np; p++)
            wtd[p] = first[p] * q2[p] * s->diag_slope[p] * s->sw[p];
    } else {
        double *adj = buf + 3 * np, *left = buf + 4 * np, *sq = buf + 5 * np;
        const double fac = scl / (2.0 * (double)M_PI);
        memcpy(second, v2, (size_t)np * sizeof(double));
        gdft_pcm_apply(s->bl, s->np, 1, s->dl, s->areas, scl, 0, second);
        status = gdft_pcm_solve(s->bl, s->np, 1, lu, piv, second, 0);
        memcpy(adj, v1, (size_t)np * sizeof(double));
        status |= gdft_pcm_solve(s->bl, s->np, 1, lu, piv, adj, 1);
        pcm_mul_d(s, 1, 1, adj, 1.0, 0.0, left);
        pcm_mul_s(s, 1, second, 1.0, 0.0, sq);
        for (int64_t p = 0; p < np; p++) {
            sq[p] += v2[p];
            first[p] = scale * (fac * s->areas[p] * left[p] - adj[p]);
        }
        gdft_coul_frc(s->pts, s->expn, first, second, np, s->nthreads, pt_rows);
        double *half = gdft_take((size_t)(2 * np) * sizeof(double));
        status |= !half;
        if (half) {
            for (int64_t p = 0; p < np; p++)
                half[p] = scale * adj[p], half[np + p] = fac * s->areas[p] * sq[p];
            gdft_dl_frc(s->pts, s->nrms, s->expn, half, half + np, np, s->nthreads, rows);
            for (int64_t e = 0; e < 3 * np; e++)
                pt_rows[e] += rows[e];
        }
        /* released with om */
        for (int64_t p = 0; p < np; p++)
            wtd[p] = (first[p] * second[p] * s->diag_slope[p] + scale * fac * left[p] * sq[p] * s->area_slope[p]) * s->sw[p];
    }
    if (!status)
        gdft_sw_grad_sparse(s->pts, s->own, s->ctrs, wtd, s->sw_off, s->sw_atm, s->sw_rat, np, s->natm, atom_rows);
    gdft_arena_free(om);
    return status ? -1 : 0;
}

static int operator_grad(const struct gdft_solv *s, const double *volt, const double *chg, double *pt_rows,
    double *atom_rows) {
    return operator_grad_pair(s, 0.5, s->scl, s->lu, s->piv, volt, chg, volt, chg, pt_rows, atom_rows);
}

/* adds the gradient of the solvation energy at the converged total density; gdft_solv_fock ran for it */
int gdft_solv_grad(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *grad) {
    GDFT_SPAN_FN("drv");
    if (s->is_dd)
        return dd_grad(s, m, dens, grad);
    const int64_t np = s->np, natm = s->natm;
    const gdft_mark gm = gdft_arena_mark();
    double *volt = gdft_take((size_t)np * sizeof(double)), *chg = gdft_take((size_t)np * sizeof(double));
    double *pt_rows = gdft_take_zeros((size_t)(9 * np) * sizeof(double)), *atom_rows = gdft_take_zeros((size_t)(9 * natm) * sizeof(double));
    int status = !volt || !chg || !pt_rows || !atom_rows;
    if (!status) {
        for (int64_t p = 0; p < np; p++)
            volt[p] = (double)s->volt[p], chg[p] = (double)s->charges[p];
        double *nuc_atom = atom_rows + 3 * natm, *nuc_pt = pt_rows + 3 * np, *total = atom_rows + 6 * natm;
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
    gdft_arena_free(gm);
    return status ? -1 : 0;
}

/* surface potential of an electronic density matrix (no nuclear charges) */
static void elec_volt(const struct gdft_solv *s, const gdft_mol *m, const double *dens, double *volt_f) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    (void)nn;
    memset(s->volt_work, 0, (size_t)np * sizeof(double));
    (void)solv_vpot(s, m, dens, -1.0, s->volt_work);
    for (int64_t p = 0; p < np; p++)
        volt_f[p] = (double)s->volt_work[p];
}

/* adds excited-state solvation gradient contributions from relaxed difference density and singlet transition density */
int gdft_solv_grad_resp(struct gdft_solv *s, const gdft_mol *m, const double *d0, const double *diff, const double *sym,
    int triplet, double *grad) {
    GDFT_SPAN_FN("drv");
    const int64_t np = s->np, natm = s->natm;
    const gdft_mark rm = gdft_arena_mark();
    double *v0 = gdft_take((size_t)np * sizeof(double)), *q0 = gdft_take((size_t)np * sizeof(double));
    double *vd = gdft_take((size_t)np * sizeof(double)), *qd = gdft_take((size_t)np * sizeof(double));
    double *pt = gdft_take_zeros((size_t)(9 * np) * sizeof(double)), *at = gdft_take_zeros((size_t)(9 * natm) * sizeof(double));
    int status = !v0 || !q0 || !vd || !qd || !pt || !at;
    if (!status) {
        /* ground-state cavity field (v0, q0) paired with relaxed difference density (vd, qd) */
        for (int64_t p = 0; p < np; p++)
            v0[p] = (double)s->volt[p], q0[p] = (double)s->charges[p];
        elec_volt(s, m, diff, vd);
        status = respond(s, vd, qd);
        if (!status) {
            gdft_nuc_frc(s->pts, s->expn, s->ctrs, s->chg, qd, np, natm, at + 3 * natm, pt + 3 * np);
            double *pt_t = gdft_take_zeros((size_t)(3 * np) * sizeof(double)), *at_t = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
            status = !pt_t || !at_t || operator_grad_pair(s, 0.5, s->scl, s->lu, s->piv, v0, q0, vd, qd, pt, at) || operator_grad_pair(s, 0.5, s->scl, s->lu, s->piv, vd, qd, v0, q0, pt_t, at_t) || ints_grad(s, m, diff, q0, at + 6 * natm) || ints_grad(s, m, d0, qd, at + 6 * natm);
            for (int64_t e = 0; e < 3 * np && !status; e++)
                pt[e] += pt_t[e];
            for (int64_t e = 0; e < 3 * natm && !status; e++)
                at[e] += at_t[e];
            /* released with rm */
        }
        for (int64_t p = 0; p < np && !status; p++)
            if (s->own[p] < 0)
                continue;
            else
                for (int x = 0; x < 3; x++)
                    at[6 * natm + 3 * s->own[p] + x] += pt[3 * p + x] + pt[3 * np + 3 * p + x];
        for (int64_t e = 0; e < 3 * natm && !status; e++)
            grad[e] += (double)(at[e] + at[3 * natm + e] + at[6 * natm + e]);
        /* singlet transition density (vt, qt) with non-equilibrium eps_inf */
        if (!status && !triplet) {
            const double scl = s->scl_inf;
            const double *lu = s->cpcm ? s->lu : s->lu_inf;
            const int64_t *piv = s->cpcm ? s->piv : s->piv_inf;
            elec_volt(s, m, sym, vd);
            status = respond_with(s, scl, lu, piv, vd, qd);
            if (!status) {
                double *pt2 = gdft_take_zeros((size_t)(3 * np) * sizeof(double)), *at2 = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
                double *tgrad = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
                if (!pt2 || !at2 || !tgrad)
                    status = -1;
                else {
                    status = operator_grad_pair(s, 0.5, scl, lu, piv, vd, qd, vd, qd, pt2, at2) || ints_grad(s, m, sym, qd, tgrad);
                    for (int64_t p = 0; p < np && !status; p++)
                        if (s->own[p] < 0)
                            continue;
                        else
                            for (int x = 0; x < 3; x++)
                                grad[3 * s->own[p] + x] += (double)pt2[3 * p + x];
                    for (int64_t e = 0; e < 3 * natm && !status; e++)
                        grad[e] += (double)(tgrad[e] + at2[e]);
                }
                /* released with rm */
            }
        }
    }
    gdft_arena_free(rm);
    return status ? -1 : 0;
}

/* Analytic 1st-order electronic surface potential v1_elec (nx, np) and skeleton Fock deriv fock (ns, nx, nn)
 * from 3c2e_ip1 integrals, plus 2nd-order electronic surface Hessian sum_p q_p d2V_elec[p]/(dR_A dR_B) from
 * 3c2e_ipip1 and 3c2e_ipvip1 via translational invariance d/dR_p = -(d/dR_mu + d/dR_nu). */
static int ints_hess_parts(const struct gdft_solv *s, const gdft_mol *m, const double *dens, const double *chg,
    int ns, double *v1_elec, double *fock, double *hess) {
    const int64_t n = s->n, nn = n * n, np = s->np;
    const int natm = m->natm, nx = 3 * natm;
    const int n_all = natm + (int)np;
    /* 1) First derivatives (3c2e_ip1): v1_elec (nx, np) and skeleton q * I^(x) into fock. */
    int64_t blk1 = s->block / 3;
    if (blk1 < 1)
        blk1 = 1;
    const gdft_mark hm = gdft_arena_mark();
    double *work = gdft_take((size_t)(3 * nn * blk1) * sizeof(double));
    if (!work)
        return gdft_arena_free(hm), -1;
    void *opt = NULL;
    s->ci->opt_iperi3c(&opt, s->atm, n_all, s->bas, (int)s->nsh, s->env);
    for (int64_t p0 = 0; p0 < np; p0 += blk1) {
        const int64_t nb = np - p0 < blk1 ? np - p0 : blk1;
        surface_ints(s, m, s->ci->iperi3c, opt, 3, p0, nb, work);
        for (int x = 0; x < 3; x++) {
            for (int64_t mu = 0; mu < n; mu++) {
                const int amu = m->sh_atm[m->ao_sh[mu]];
                double *v_mu = v1_elec + (int64_t)(3 * amu + x) * np + p0;
                for (int64_t nu = 0; nu < n; nu++) {
                    const double d = dens[mu * n + nu];
                    const double *restrict row = work + ((x * n + mu) * n + nu) * nb;
                    double f_mu = 0.0;
                    for (int64_t p = 0; p < nb; p++) {
                        const double g = row[p];
                        const double dg = 2.0 * d * g;
                        v_mu[p] += dg;
                        const int64_t ow = s->own[p0 + p];
                        if (ow >= 0) {
                            v1_elec[(int64_t)(3 * ow + x) * np + (p0 + p)] -= dg;
                            if (fock) {
                                const double qg = chg[p0 + p] * g;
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
    gdft_arena_free(hm);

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
    const gdft_mark hm2 = gdft_arena_mark();
    double *w_ipip = gdft_take((size_t)(9 * nn * blk2) * sizeof(double));
    double *w_ipvip = gdft_take((size_t)(9 * nn * blk2) * sizeof(double));
    if (!w_ipip || !w_ipvip) {
        gdft_arena_free(hm2);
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
                    const double *restrict r1 = w_ipip + ((c * n + mu) * n + nu) * nb;
                    const double *restrict r2 = w_ipvip + ((c * n + mu) * n + nu) * nb;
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
    gdft_arena_free(hm2);
    return 0;
}

/* Analytic 2nd-order PCM solvation Hessian and 1st-order Fock derivatives at fixed density dens (n, n). */
int gdft_solv_hess(const gdft_job *job, const gdft_mol *m, const double *dens, int ns, double *hess, double *fock) {
    if (!job || job->eps <= 1.0 || !m || !dens)
        return 0;
    GDFT_SPAN_FN("drv");
    const int natm = m->natm, nx = 3 * natm;
    const int64_t n = m->nao, nn = n * n;

    struct gdft_solv *s = gdft_solv_open(job, m);
    const gdft_mark hmark = gdft_arena_mark();
    if (!s)
        return -1;
    if (s->is_dd) {
        /* Analytic ddCOSMO/ddPCM skeleton Hessian & Fock derivatives using unperturbed cavity charges q0,
         * analytic 1e/nuclear surface-potential derivatives (gdft_nuc_v1, ints_hess_parts, gdft_nuc_vh),
         * and first-order linear-response ddCOSMO solves L X^(x) = Phi^(x). */
        const int64_t np_dd = s->np;
        const int nlm = s->dd.nlm, ngrid = s->dd.ngrid;
        const int64_t ndim = (int64_t)natm * (int64_t)nlm;
        const int64_t hh_sz_dd = (int64_t)natm * natm * 9;
        double *dens_d = gdft_take_zeros(((size_t)nn) * sizeof(double));
        double *f0 = gdft_take_zeros(((size_t)nn) * sizeof(double));
        if (!dens_d || !f0) {
            gdft_arena_free(hmark); gdft_solv_close(s);
            return -1;
        }
        for (int64_t e = 0; e < nn; e++)
            dens_d[e] = (double)dens[e];
        double e_solv = 0.0;
        int st = gdft_solv_fock(s, m, dens_d, f0, &e_solv);
        if (st || !s->ci->eri3c_ipip || !s->ci->eri3c_ipvip) {
            gdft_arena_free(hmark); gdft_solv_close(s);
            return st ? -1 : 0;
        }
        double *q0 = gdft_take_zeros(((size_t)np_dd) * sizeof(double));
        double *v1 = gdft_take_zeros(((size_t)(nx * np_dd)) * sizeof(double));
        double *q1 = gdft_take_zeros(((size_t)(nx * np_dd)) * sizeof(double));
        double *htmp = gdft_take_zeros(((size_t)hh_sz_dd) * sizeof(double));
        double *phi_x = gdft_take_zeros(((size_t)ndim) * sizeof(double));
        double *phi_eff = gdft_take_zeros(((size_t)ndim) * sizeof(double));
        double *X_x = gdft_take_zeros(((size_t)ndim) * sizeof(double));
        if (!q0 || !v1 || !q1 || !htmp || !phi_x || !phi_eff || !X_x) {
            gdft_arena_free(hmark); gdft_solv_close(s);
            return -1;
        }
        for (int64_t p = 0; p < np_dd; p++)
            q0[p] = (double)s->charges[p];
        gdft_nuc_v1(s->pts, s->expn, s->own, s->ctrs, s->chg, np_dd, natm, s->nthreads, v1);
        st = ints_hess_parts(s, m, dens, q0, ns, v1, fock, hess);
        if (!st && hess) {
            gdft_nuc_vh(s->pts, s->expn, s->own, s->ctrs, s->chg, q0, np_dd, natm, s->nthreads, htmp);
            for (int64_t k = 0; k < hh_sz_dd; k++)
                hess[k] += htmp[k];
        }
        const double half_f = 0.5 * s->scl;
        for (int x = 0; x < nx && !st; x++) {
            memset(phi_x, 0, (size_t)ndim * sizeof(double));
            const double *vx = v1 + (int64_t)x * np_dd;
            for (int64_t p = 0; p < np_dd; p++) {
                const int64_t j = s->own[p], k = s->dd_gidx[p];
                const double wuv = -s->dd.wts_1sph[k] * s->dd.ui[j * ngrid + k] * vx[p];
                double *phij = phi_x + j * nlm;
                for (int a = 0; a < nlm; a++)
                    phij[a] += wuv * s->dd.ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)k];
            }
            if (s->is_ddpcm)
                st = gdft_ddpcm_apply_A_ratio(&s->dd, s->eps, phi_x, phi_eff, 0, 1e-10, 80, NULL);
            else
                memcpy(phi_eff, phi_x, (size_t)ndim * sizeof(double));
            if (!st)
                st = gdft_ddcosmo_solve(&s->dd, phi_eff, X_x, 0, 1e-10, 80, NULL);
            if (!st) {
                double *qx = q1 + (int64_t)x * np_dd;
                for (int64_t p = 0; p < np_dd; p++) {
                    const int64_t j = s->own[p], k = s->dd_gidx[p];
                    const double *Xj = X_x + j * nlm;
                    double sval = 0.0;
                    for (int a = 0; a < nlm; a++)
                        sval += s->dd.ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)k] * Xj[a];
                    qx[p] = -half_f * s->dd.wts_1sph[k] * s->dd.ui[j * ngrid + k] * sval;
                }
            }
        }
        if (!st && hess) {
            for (int a = 0; a < natm; a++)
                for (int k = 0; k < 3; k++) {
                    const int x = 3 * a + k;
                    for (int b = 0; b < natm; b++)
                        for (int l = 0; l < 3; l++) {
                            const int y = 3 * b + l;
                            double acc = 0.0;
                            const double *qx = q1 + (int64_t)x * np_dd;
                            const double *vy = v1 + (int64_t)y * np_dd;
                            for (int64_t p = 0; p < np_dd; p++)
                                acc += qx[p] * vy[p];
                            hess[((a * natm + b) * 3 + k) * 3 + l] += acc;
                        }
                }
        }
        if (!st && fock) {
            double *df_ao = gdft_take_zeros(((size_t)nn) * sizeof(double));
            if (!df_ao) {
                st = -1;
            } else {
                for (int x = 0; x < nx && !st; x++) {
                    const double *qx = q1 + (int64_t)x * np_dd;
                    st = solv_fock_mat(s, m, qx, -1.0, 0.0, df_ao);
                    if (!st)
                        for (int t = 0; t < ns; t++)
                            for (int64_t e = 0; e < nn; e++)
                                fock[(t * nx + x) * nn + e] += df_ao[e];
                }
            }
        }
        gdft_arena_free(hmark); gdft_solv_close(s);
        return st ? -1 : 0;
    }
    const int64_t np = s->np;
    double *dens_d = gdft_take_zeros(((size_t)nn) * sizeof(double));
    double *f0 = gdft_take_zeros(((size_t)nn) * sizeof(double));
    if (!dens_d || !f0) {
        gdft_arena_free(hmark); gdft_solv_close(s);
        return -1;
    }
    for (int64_t e = 0; e < nn; e++)
        dens_d[e] = (double)dens[e];
    double e_solv = 0.0;
    int status = gdft_solv_fock(s, m, dens_d, f0, &e_solv);
    if (status || s->nextra > 0 || !s->ci->eri3c_ipip || !s->ci->eri3c_ipvip) {
        gdft_arena_free(hmark); gdft_solv_close(s);
        return status ? -1 : 0;
    }

    const int64_t hh_sz = (int64_t)natm * natm * 9;
    double *v0 = gdft_take_zeros(((size_t)np) * sizeof(double));
    double *q0 = gdft_take_zeros(((size_t)np) * sizeof(double));
    double *v1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
    double *dF = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
    double *q1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
    double *htmp = gdft_take_zeros(((size_t)hh_sz) * sizeof(double));
    double *wtd = gdft_take_zeros(((size_t)np) * sizeof(double));
    if (!v0 || !q0 || !v1 || !dF || !q1 || !htmp || !wtd) {
        gdft_arena_free(hmark); gdft_solv_close(s);
        return -1;
    }
    for (int64_t p = 0; p < np; p++)
        v0[p] = (double)s->volt[p], q0[p] = (double)s->charges[p];

    /* 1) First-order surface potential V^(x) = V_nuc^(x) + V_elec^(x), skeleton q*I^(x) -> fock, and q*V_elec^(xy) -> hess. */
    gdft_nuc_v1(s->pts, s->expn, s->own, s->ctrs, s->chg, np, natm, s->nthreads, v1);
    status = ints_hess_parts(s, m, dens, q0, ns, v1, fock, hess);
    if (hess && !status) {
        memset(htmp, 0, (size_t)hh_sz * sizeof(double));
        gdft_nuc_vh(s->pts, s->expn, s->own, s->ctrs, s->chg, q0, np, natm, s->nthreads, htmp);
        for (int64_t k = 0; k < hh_sz; k++)
            hess[k] += (double)htmp[k];
    }

    /* 2) Switching function first derivative dF/dR (nx, np). */
    gdft_switch_deriv_sparse(s->pts, s->own, s->ctrs, s->sw, s->sw_off, s->sw_atm, s->sw_rat, np, natm, s->nthreads, dF);

    if (!status && s->cpcm) {
        /* CPCM: S q = -scl V. */
        double *sq1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *q_sc = gdft_take((size_t)np * sizeof(double));
        if (!sq1 || !q_sc) {
            status = -1;
        } else {
            gdft_coul_vec(s->pts, s->expn, s->own, q0, np, natm, s->nthreads, sq1);
            for (int x = 0; x < nx; x++)
                for (int64_t p = 0; p < np; p++) {
                    sq1[x * np + p] += s->diag_slope[p] * dF[x * np + p] * q0[p];
                    q1[x * np + p] = -(s->scl * v1[x * np + p] + sq1[x * np + p]);
                }
            status = gdft_pcm_solve(s->bl, s->np, nx, s->lu, s->piv, q1, 0);
            if (!status && hess) {
                const double inv_scl = 1.0 / s->scl;
                /* 0.5/scl * q^T S^(xy) q: off-diagonal via gdft_coul_hess, diagonal via gdft_sw_hess + dF*dF. */
                for (int64_t p = 0; p < np; p++) {
                    q_sc[p] = 0.5 * inv_scl * q0[p];
                    wtd[p] = 0.5 * inv_scl * q0[p] * q0[p] * s->diag_slope[p] * s->sw[p];
                }
                memset(htmp, 0, (size_t)hh_sz * sizeof(double));
                gdft_coul_hess(s->pts, s->expn, s->own, q_sc, q0, np, natm, s->nthreads, htmp);
                gdft_sw_hess_sparse(s->pts, s->own, s->ctrs, wtd, s->sw_off, s->sw_atm, s->sw_rat, s->sw_curv, np, natm, s->nthreads, htmp);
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
    } else if (!status) {
        /* IEFPCM: K q_R = R V, K^T q_L = V, q = 0.5*(q_R + R^T q_L), K = S - alpha D A S, R = alpha D A - scl I. */
        const double alpha = s->scl / (2.0 * (double)M_PI);
        double *qR = gdft_take((size_t)np * sizeof(double));
        double *qL = gdft_take((size_t)np * sizeof(double));
        double *sq = gdft_take((size_t)np * sizeof(double));
        double *left = gdft_take((size_t)np * sizeof(double));
        double *asq = gdft_take((size_t)np * sizeof(double));
        double *qR1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *qL1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *sqR1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *dsq1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *dtqL1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *r1v = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *k1qR = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
        double *tvec = gdft_take((size_t)(nx * np) * sizeof(double));
        if (!qR || !qL || !sq || !left || !asq || !qR1 || !qL1 || !sqR1 || !dsq1 || !dtqL1 || !r1v || !k1qR || !tvec) {
            status = -1;
        } else {
            memcpy(qR, v0, (size_t)np * sizeof(double));
            gdft_pcm_apply(s->bl, s->np, 1, s->dl, s->areas, s->scl, 0, qR);
            status = gdft_pcm_solve(s->bl, s->np, 1, s->lu, s->piv, qR, 0);
            memcpy(qL, v0, (size_t)np * sizeof(double));
            status |= gdft_pcm_solve(s->bl, s->np, 1, s->lu, s->piv, qL, 1);
            pcm_mul_s(s, 1, qR, 1.0, 0.0, sq);
            for (int64_t p = 0; p < np; p++) {
                sq[p] += v0[p];
                asq[p] = alpha * s->areas[p] * sq[p];
            }
            pcm_mul_d(s, 1, 1, qL, 1.0, 0.0, left);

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
            memcpy(qR1, v1, (size_t)(nx * np) * sizeof(double));
            gdft_pcm_apply(s->bl, s->np, nx, s->dl, s->areas, s->scl, 0, qR1);
            /* Add D * tvec + dsq1 - sqR1 into qR1. */
            pcm_mul_d(s, nx, 0, tvec, 1.0, 1.0, qR1);
            for (int64_t k = 0; k < (int64_t)nx * np; k++)
                qR1[k] += dsq1[k] - sqR1[k];
            status |= gdft_pcm_solve(s->bl, s->np, nx, s->lu, s->piv, qR1, 0);

            /* For q^(x) = 0.5*(qR1 + R^T qL1 + R^(x)^T qL): need qL1 solving K^T qL1 = V^(x) - K^(x)^T qL.
             * Compute K^(x)^T qL = S^(x) qL - alpha S^(x) A D^T qL - alpha S A^(x) D^T qL - alpha S A D^(x)^T qL.
             * Let u_L[p] = qL[p] - alpha * areas[p] * left[p], so S^(x) u_L + ... */
            double *uL = gdft_take((size_t)np * sizeof(double));
            double *suL1 = gdft_take_zeros(((size_t)(nx * np)) * sizeof(double));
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
                pcm_mul_s(s, nx, tvec, 1.0, 1.0, qL1);
                status |= gdft_pcm_solve(s->bl, s->np, nx, s->lu, s->piv, qL1, 1);

                /* q^(x) = 0.5 * (qR1 + R^T qL1 + R^(x)^T qL), where R^(x)^T qL = tvec. */
                memcpy(q1, qL1, (size_t)(nx * np) * sizeof(double));
                gdft_pcm_apply(s->bl, s->np, nx, s->dl, s->areas, s->scl, 1, q1);
                for (int64_t k = 0; k < (int64_t)nx * np; k++)
                    q1[k] = 0.5 * (qR1[k] + q1[k] + tvec[k]);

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
                    double *h_first = gdft_take((size_t)np * sizeof(double));
                    double *k1t_qL = gdft_take((size_t)(nx * np) * sizeof(double));
                    if (h_first && k1t_qL) {
                        for (int64_t p = 0; p < np; p++) {
                            h_first[p] = 0.5 * (alpha * s->areas[p] * left[p] - qL[p]);
                            wtd[p] = (h_first[p] * qR[p] * s->diag_slope[p]
                                         + 0.5 * alpha * left[p] * sq[p] * s->area_slope[p])
                                * s->sw[p];
                        }
                        memset(htmp, 0, (size_t)hh_sz * sizeof(double));
                        gdft_coul_hess(s->pts, s->expn, s->own, h_first, qR, np, natm, s->nthreads, htmp);
                        for (int64_t p = 0; p < np; p++)
                            h_first[p] = 0.5 * qL[p];
                        gdft_dl_hess(s->pts, s->nrms, s->expn, s->own, h_first, asq, np, natm, s->nthreads, htmp);
                        gdft_sw_hess_sparse(s->pts, s->own, s->ctrs, wtd, s->sw_off, s->sw_atm, s->sw_rat, s->sw_curv, np, natm, s->nthreads, htmp);
                        for (int64_t k = 0; k < hh_sz; k++)
                            hess[k] += (double)htmp[k];

                        /* k1t_qL = suL1 - S * tvec */
                        memcpy(k1t_qL, suL1, (size_t)(nx * np) * sizeof(double));
                        pcm_mul_s(s, nx, tvec, -1.0, 1.0, k1t_qL);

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
                                            acc += 0.5 * (double)alpha * ((double)dtqL1[x * np + p] * dAy * (double)sq[p] + (double)dtqL1[y * np + p] * dAx * (double)sq[p] + ((double)dtqL1[x * np + p] * (double)s->areas[p] + (double)left[p] * dAx) * (double)sqR1[y * np + p] + ((double)dtqL1[y * np + p] * (double)s->areas[p] + (double)left[p] * dAy) * (double)sqR1[x * np + p]);
                                            /* 3) Response terms */
                                            acc += 0.5 * (((double)v1[x * np + p] - (double)k1t_qL[x * np + p]) * (double)qR1[y * np + p] + ((double)v1[y * np + p] - (double)k1t_qL[y * np + p]) * (double)qR1[x * np + p] + (double)tvec[x * np + p] * (double)v1[y * np + p] + (double)tvec[y * np + p] * (double)v1[x * np + p]);
                                        }
                                        hess[((a * natm + b) * 3 + k) * 3 + l] += acc;
                                    }
                            }
                    }
                }
            }
        }
    }

    /* 3) Add -sum_p q1[x, p] * I_{mu,nu,p} into skeleton Fock derivative fock (ns, nx, nn). */
    if (!status && fock) {
        double *df_ao = gdft_take((size_t)nn * sizeof(double));
        if (!df_ao) {
            status = -1;
        } else {
            for (int x = 0; x < nx && !status; x++) {
                status = solv_fock_mat(s, m, q1 + (int64_t)x * np, -1.0, 0.0, df_ao);
                if (!status)
                    for (int t = 0; t < ns; t++)
                        for (int64_t e = 0; e < nn; e++)
                            fock[(t * nx + x) * nn + e] += df_ao[e];
            }
        }
    }
    gdft_arena_free(hmark); gdft_solv_close(s);
    return status ? -1 : 0;
}

#ifndef _DDC_LMAX_CAP
#define _DDC_LMAX_CAP 12
#define _DDC_NLM_CAP ((_DDC_LMAX_CAP + 1) * (_DDC_LMAX_CAP + 1))
static inline int _ddc_lm_idx(int l, int m) { return l * l + l + m; }
#endif

void gdft_ddcosmo_free(gdft_ddcosmo_t *ctx) {
    if (!ctx)
        return;
    free(ctx->ctrs);
    free(ctx->rad);
    free(ctx->pts_1sph);
    free(ctx->wts_1sph);
    free(ctx->ylm_1sph);
    free(ctx->fi);
    free(ctx->ui);
    free(ctx->part_w);
    free(ctx->nbr_off);
    free(ctx->nbr_idx);
    free(ctx->L_diag);
    free(ctx->L_inv_diag);
    free(ctx->L_off);
    free(ctx->A_diag);
    free(ctx->A_off);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_ddcosmo_init(gdft_ddcosmo_t *ctx, int64_t natm, const double *ctrs, const double *rad, int lmax,
    double eta, int ngrid, const double *pts_1sph, const double *wts_1sph, int is_ddpcm, int nthreads) {
    GDFT_SPAN_FN("pcm");
    if (!ctx || natm <= 0 || !ctrs || !rad || !pts_1sph || !wts_1sph || ngrid <= 0)
        return -1;
    if (lmax < 0 || lmax > _DDC_LMAX_CAP || !(eta > 0.0 && eta < 1.0))
        return -1;
    memset(ctx, 0, sizeof(*ctx));
    const int nlm = (lmax + 1) * (lmax + 1);
    ctx->natm = natm;
    ctx->lmax = lmax;
    ctx->nlm = nlm;
    ctx->ngrid = ngrid;
    ctx->eta = eta;
    ctx->is_ddpcm = is_ddpcm ? 1 : 0;
    ctx->nthreads = nthreads > 0 ? nthreads : 1;

    ctx->ctrs = malloc((size_t)(3 * natm) * sizeof(double));
    ctx->rad = malloc((size_t)natm * sizeof(double));
    ctx->pts_1sph = malloc((size_t)(3 * ngrid) * sizeof(double));
    ctx->wts_1sph = malloc((size_t)ngrid * sizeof(double));
    ctx->ylm_1sph = malloc((size_t)(nlm * ngrid) * sizeof(double));
    ctx->fi = calloc((size_t)(natm * ngrid), sizeof(double));
    ctx->ui = calloc((size_t)(natm * ngrid), sizeof(double));
    ctx->part_w = malloc((size_t)(natm * ngrid) * sizeof(double));
    ctx->nbr_off = calloc((size_t)(natm + 1), sizeof(int64_t));
    ctx->L_diag = malloc((size_t)(natm * nlm) * sizeof(double));
    ctx->L_inv_diag = malloc((size_t)(natm * nlm) * sizeof(double));
    if (!ctx->ctrs || !ctx->rad || !ctx->pts_1sph || !ctx->wts_1sph || !ctx->ylm_1sph || !ctx->fi || !ctx->ui
        || !ctx->part_w || !ctx->nbr_off || !ctx->L_diag || !ctx->L_inv_diag) {
        gdft_ddcosmo_free(ctx);
        return -1;
    }
    memcpy(ctx->ctrs, ctrs, (size_t)(3 * natm) * sizeof(double));
    memcpy(ctx->rad, rad, (size_t)natm * sizeof(double));
    memcpy(ctx->pts_1sph, pts_1sph, (size_t)(3 * ngrid) * sizeof(double));
    memcpy(ctx->wts_1sph, wts_1sph, (size_t)ngrid * sizeof(double));

    /* Precompute real orthonormal spherical harmonics Y_lm on unit sphere (nlm, ngrid). */
    for (int n = 0; n < ngrid; n++) {
        double tmp[_DDC_NLM_CAP];
        gdft_ddcosmo_solid_harm(pts_1sph[3 * n], pts_1sph[3 * n + 1], pts_1sph[3 * n + 2], lmax, tmp, NULL, NULL);
        for (int lm = 0; lm < nlm; lm++)
            ctx->ylm_1sph[(size_t)lm * (size_t)ngrid + (size_t)n] = tmp[lm];
    }

    /* Build sparse CSR overlapping-sphere neighbor list: ||R_j - R_k|| < r_j + r_k. */
    for (int64_t j = 0; j < natm; j++) {
        int64_t cnt = 0;
        const double rj = rad[j];
        const double jx = ctrs[3 * j], jy = ctrs[3 * j + 1], jz = ctrs[3 * j + 2];
        for (int64_t k = 0; k < natm; k++) {
            if (k == j)
                continue;
            const double dx = jx - ctrs[3 * k], dy = jy - ctrs[3 * k + 1], dz = jz - ctrs[3 * k + 2];
            const double rsum = rj + rad[k];
            if (dx * dx + dy * dy + dz * dz < rsum * rsum)
                cnt++;
        }
        ctx->nbr_off[j + 1] = ctx->nbr_off[j] + cnt;
    }
    ctx->nnz = ctx->nbr_off[natm];
    const size_t nnz_alloc = ctx->nnz > 0 ? (size_t)ctx->nnz : 1u;
    ctx->nbr_idx = malloc(nnz_alloc * sizeof(int64_t));
    ctx->L_off = calloc(nnz_alloc * (size_t)nlm * (size_t)nlm, sizeof(double));
    if (!ctx->nbr_idx || !ctx->L_off) {
        gdft_ddcosmo_free(ctx);
        return -1;
    }
    if (ctx->is_ddpcm) {
        ctx->A_diag = calloc((size_t)natm * (size_t)nlm * (size_t)nlm, sizeof(double));
        ctx->A_off = calloc(nnz_alloc * (size_t)nlm * (size_t)nlm, sizeof(double));
        if (!ctx->A_diag || !ctx->A_off) {
            gdft_ddcosmo_free(ctx);
            return -1;
        }
    }
    for (int64_t j = 0; j < natm; j++) {
        int64_t pos = ctx->nbr_off[j];
        const double rj = rad[j];
        const double jx = ctrs[3 * j], jy = ctrs[3 * j + 1], jz = ctrs[3 * j + 2];
        for (int64_t k = 0; k < natm; k++) {
            if (k == j)
                continue;
            const double dx = jx - ctrs[3 * k], dy = jy - ctrs[3 * k + 1], dz = jz - ctrs[3 * k + 2];
            const double rsum = rj + rad[k];
            if (dx * dx + dy * dy + dz * dz < rsum * rsum)
                ctx->nbr_idx[pos++] = k;
        }
    }

    /* Diagonal L_{jj} = 4*pi / ((2l+1) * R_j) I. */
    for (int64_t j = 0; j < natm; j++) {
        const double inv_r = 1.0 / rad[j];
        for (int l = 0; l <= lmax; l++) {
            const double dval = (4.0 * M_PI / (double)(2 * l + 1)) * inv_r;
            const double idval = 1.0 / dval;
            for (int m = -l; m <= l; m++) {
                const int lm = _ddc_lm_idx(l, m);
                ctx->L_diag[j * nlm + lm] = dval;
                ctx->L_inv_diag[j * nlm + lm] = idval;
            }
        }
    }

    /* Evaluate overlap sums fi, exposed weights ui, partition weights part_w, and sparse L_off (and A for ddPCM). */
#pragma omp parallel for num_threads(ctx->nthreads) schedule(dynamic, 1)
    for (int64_t j = 0; j < natm; j++) {
        const double rj = rad[j];
        const double jx = ctrs[3 * j], jy = ctrs[3 * j + 1], jz = ctrs[3 * j + 2];
        double *fij = ctx->fi + j * ngrid;
        double *uij = ctx->ui + j * ngrid;
        double *pwj = ctx->part_w + j * ngrid;
        const int64_t e0 = ctx->nbr_off[j], e1 = ctx->nbr_off[j + 1];

        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double inv_rk = 1.0 / rad[k];
            const double ox = jx - ctrs[3 * k], oy = jy - ctrs[3 * k + 1], oz = jz - ctrs[3 * k + 2];
            for (int n = 0; n < ngrid; n++) {
                const double vx = rj * pts_1sph[3 * n] + ox;
                const double vy = rj * pts_1sph[3 * n + 1] + oy;
                const double vz = rj * pts_1sph[3 * n + 2] + oz;
                const double t = sqrt(vx * vx + vy * vy + vz * vz) * inv_rk;
                double chi;
                gdft_ddcosmo_switch(t, eta, &chi, NULL, NULL);
                fij[n] += chi;
            }
        }
        for (int n = 0; n < ngrid; n++) {
            if (fij[n] < 1e-20)
                fij[n] = 0.0;
            uij[n] = fij[n] < 1.0 ? (1.0 - fij[n]) : 0.0;
            pwj[n] = fij[n] > 1.0 ? (wts_1sph[n] / fij[n]) : wts_1sph[n];
        }

        /* Sparse off-diagonal blocks L_{jk}. */
        for (int64_t e = e0; e < e1; e++) {
            const int64_t k = ctx->nbr_idx[e];
            const double rk = rad[k], inv_rk = 1.0 / rk;
            const double ox = jx - ctrs[3 * k], oy = jy - ctrs[3 * k + 1], oz = jz - ctrs[3 * k + 2];
            double *blk = ctx->L_off + (size_t)e * (size_t)nlm * (size_t)nlm;
            double lfac[_DDC_LMAX_CAP + 1];
            double rpow = inv_rk;
            for (int l = 0; l <= lmax; l++) {
                lfac[l] = -(4.0 * M_PI / (double)(2 * l + 1)) * rpow;
                rpow *= inv_rk;
            }
            for (int n = 0; n < ngrid; n++) {
                const double vx = rj * pts_1sph[3 * n] + ox;
                const double vy = rj * pts_1sph[3 * n + 1] + oy;
                const double vz = rj * pts_1sph[3 * n + 2] + oz;
                const double t = sqrt(vx * vx + vy * vy + vz * vz) * inv_rk;
                double chi;
                gdft_ddcosmo_switch(t, eta, &chi, NULL, NULL);
                if (chi == 0.0)
                    continue;
                const double w = pwj[n] * chi;
                double pol[_DDC_NLM_CAP];
                gdft_ddcosmo_solid_harm(vx, vy, vz, lmax, pol, NULL, NULL);
                for (int l = 0; l <= lmax; l++) {
                    const double sc = w * lfac[l];
                    for (int m = -l; m <= l; m++)
                        pol[_ddc_lm_idx(l, m)] *= sc;
                }
                for (int a = 0; a < nlm; a++) {
                    const double ya = ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n];
                    double *restrict row = blk + (size_t)a * (size_t)nlm;
                    for (int b = 0; b < nlm; b++)
                        row[b] += ya * pol[b];
                }
            }
        }

        /* Optional ddPCM sparse A operator blocks. */
        if (ctx->is_ddpcm) {
            double *adiag = ctx->A_diag + (size_t)j * (size_t)nlm * (size_t)nlm;
            for (int n = 0; n < ngrid; n++) {
                const double wu = wts_1sph[n] * uij[n];
                if (wu == 0.0)
                    continue;
                double ycol[_DDC_NLM_CAP];
                for (int l = 0; l <= lmax; l++) {
                    const double fac = -2.0 * M_PI / (double)(2 * l + 1) * wu;
                    for (int m = -l; m <= l; m++) {
                        const int b = _ddc_lm_idx(l, m);
                        ycol[b] = fac * ctx->ylm_1sph[(size_t)b * (size_t)ngrid + (size_t)n];
                    }
                }
                for (int a = 0; a < nlm; a++) {
                    const double ya = ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n];
                    double *restrict row = adiag + (size_t)a * (size_t)nlm;
                    for (int b = 0; b < nlm; b++)
                        row[b] += ya * ycol[b];
                }
            }
            for (int64_t e = e0; e < e1; e++) {
                const int64_t k = ctx->nbr_idx[e];
                const double rk = rad[k];
                const double ox = jx - ctrs[3 * k], oy = jy - ctrs[3 * k + 1], oz = jz - ctrs[3 * k + 2];
                double *ablk = ctx->A_off + (size_t)e * (size_t)nlm * (size_t)nlm;
                for (int n = 0; n < ngrid; n++) {
                    const double wu = wts_1sph[n] * uij[n];
                    if (wu == 0.0)
                        continue;
                    const double vx = rj * pts_1sph[3 * n] + ox;
                    const double vy = rj * pts_1sph[3 * n + 1] + oy;
                    const double vz = rj * pts_1sph[3 * n + 2] + oz;
                    const double rjk = sqrt(vx * vx + vy * vy + vz * vz);
                    if (rjk <= 1e-12)
                        continue;
                    double pol[_DDC_NLM_CAP];
                    gdft_ddcosmo_solid_harm(vx, vy, vz, lmax, pol, NULL, NULL);
                    pol[0] = 0.0; /* l = 0 factor 4*pi*l/(2l+1) is 0 */
                    const double inv_r2 = 1.0 / (rjk * rjk);
                    double inv_r2l1 = inv_r2 / rjk; /* rjk^-3 for l=1 */
                    double rk_pow = rk * rk;        /* rk^2 for l=1 */
                    for (int l = 1; l <= lmax; l++) {
                        const double fac = -(4.0 * M_PI * (double)l / (double)(2 * l + 1)) * rk_pow * wu * inv_r2l1;
                        for (int m = -l; m <= l; m++)
                            pol[_ddc_lm_idx(l, m)] *= fac;
                        inv_r2l1 *= inv_r2;
                        rk_pow *= rk;
                    }
                    for (int a = 0; a < nlm; a++) {
                        const double ya = ctx->ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)n];
                        double *restrict row = ablk + (size_t)a * (size_t)nlm;
                        for (int b = 0; b < nlm; b++)
                            row[b] += ya * pol[b];
                    }
                }
            }
        }
    }
    return 0;
}


/* Real state-specific non-equilibrium cLR (Caricato et al. 2006) and ptSS solvated TDDFT
 * using the exact ddCOSMO / PCM reaction-field solver (gdft_solv_resp with noneq=1, eps_inf)
 * on excited-state relaxed and transition densities. */
int gdft_solv_clr_ptss_run(const gdft_job *job, int root, int paired, gdft_solv_ex_res *out) {
    if (!job || root <= 0 || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res sr = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &sr, &mark_t);
    if (!status && (sr.scf_unconv || m.nspin != 1 || !w.solv))
        status = -1;

    const int64_t n = w.n, nn = n * n, nmo = w.nmo;
    const int64_t core = job->nfrozen, o = m.nocc - core, v = nmo - m.nocc, dim = o * v;
    td_op op = { 0 };
    int op_ready = 0;
    if (!status && core >= 0 && o > 0 && v > 0) {
        status = td_op_init(&op, &w, job, &m, job->func->is_dft ? &grid : NULL, 16, core);
        op_ready = !status;
    } else {
        status = -1;
    }

    const gdft_mark amark = gdft_arena_mark();
    if (!status) {
        const gdft_blas *bl = job->bl;
        double *en = gdft_take((size_t)root * sizeof(double));
        double *x_all = gdft_take((size_t)((int64_t)root * dim) * sizeof(double));
        double *y_all = gdft_take_zeros((size_t)((int64_t)root * dim) * sizeof(double));
        double *p_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
        double *p_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
        double *d_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
        double *t_sym = gdft_take_zeros((size_t)nn * sizeof(double));
        double *v_clr = gdft_take_zeros((size_t)nn * sizeof(double));
        double *v_lr = gdft_take_zeros((size_t)nn * sizeof(double));
        double *tmp = gdft_take((size_t)(n * (o > v ? o : v)) * sizeof(double));
        if (!en || !x_all || !y_all || !p_oo || !p_vv || !d_unrel || !t_sym || !v_clr || !v_lr || !tmp) {
            status = -1;
        } else {
            status = td_solve_roots(&op, root, 0, paired, en, x_all, y_all);
            if (!status) {
                out->e_lr = en[root - 1];
                const double *x = x_all + (int64_t)(root - 1) * dim;
                const double *y = y_all + (int64_t)(root - 1) * dim;
                /* Unrelaxed excited-state difference density:
                 * P_vv = X^T X + Y^T Y, P_oo = -(X X^T + Y Y^T),
                 * D_unrel = C_v P_vv C_v^T + C_o P_oo C_o^T. */
                bl->dgemm(101, 112, 111, v, v, o, 1.0, x, v, x, v, 0.0, p_vv, v);
                bl->dgemm(101, 112, 111, v, v, o, 1.0, y, v, y, v, 1.0, p_vv, v);
                bl->dgemm(101, 111, 112, o, o, v, -1.0, x, v, x, v, 0.0, p_oo, o);
                bl->dgemm(101, 111, 112, o, o, v, -1.0, y, v, y, v, 1.0, p_oo, o);
                bl->dgemm(101, 111, 111, n, v, v, 1.0, op.virt, v, p_vv, v, 0.0, tmp, v);
                bl->dgemm(101, 111, 112, n, n, v, 1.0, tmp, v, op.virt, v, 0.0, d_unrel, n);
                bl->dgemm(101, 111, 111, n, o, o, 1.0, op.occ, o, p_oo, o, 0.0, tmp, o);
                bl->dgemm(101, 111, 112, n, n, o, 1.0, tmp, o, op.occ, o, 1.0, d_unrel, n);
                /* Transition density T = sqrt(2) * (C_v (X+Y)^T C_o^T + C_o (X+Y) C_v^T). */
                double *xpy = gdft_take((size_t)dim * sizeof(double));
                if (!xpy) {
                    status = -1;
                } else {
                    for (int64_t e = 0; e < dim; e++)
                        xpy[e] = x[e] + y[e];
                    bl->dgemm(101, 111, 112, n, o, v, 1.0, op.virt, v, xpy, v, 0.0, tmp, o);
                    bl->dgemm(101, 111, 112, n, n, o, 1.0, tmp, o, op.occ, o, 0.0, t_sym, n);
                    const double s2 = sqrt(0.5);
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = mu; nu < n; nu++) {
                            const double s = s2 * (t_sym[mu * n + nu] + t_sym[nu * n + mu]);
                            t_sym[mu * n + nu] = t_sym[nu * n + mu] = s;
                        }
                    /* Real ddCOSMO / PCM optical-dielectric (noneq=1, eps_inf) reaction fields! */
                    status = gdft_solv_resp(w.solv, &m, 1, d_unrel, v_clr, 1);
                    if (!status)
                        status = gdft_solv_resp(w.solv, &m, 1, t_sym, v_lr, 1);
                    if (!status) {
                        double e_ss = 0.0, e_dyn = 0.0;
                        for (int64_t e = 0; e < nn; e++) {
                            e_ss += d_unrel[e] * v_clr[e];
                            e_dyn += t_sym[e] * v_lr[e];
                        }
                        out->de_clr = 0.5 * e_ss;
                        out->de_ptss = 0.5 * e_ss - 0.5 * e_dyn;
                        out->e_clr = out->e_lr + out->de_clr;
                        out->e_ptss = out->e_lr + out->de_ptss;
                    }
                }
            }
        }
    }

    gdft_arena_free(amark);
    if (op_ready)
        td_op_free(&op);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}
