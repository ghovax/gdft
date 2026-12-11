/* Polarizable continuum solvation: a switching-Gaussian cavity on UFF (default), Bondi, or SMD radii with
 * Lebedev spheres, the conductor (CPCM) or integral-equation (IEFPCM) surface response, and its Fock
 * contribution and nuclear gradient. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "../td/td.h"
#include "../tbls.h"
#include "gdft/gdft_arena.h"
#include "gdft_hint.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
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

/* UFF van der Waals radii in angstrom, from hydrogen to nobelium (Z = 1..102), and their scale in the cavity.
 * PySCF-harness mirror note (tests/solv_pyscf.py): pyscf/solvent/pcm.py PCM.build passes
 * radii_table straight to gen_surface, which indexes rad[atomic_number] with coords in bohr --
 * so the harness table must be keyed by int Z with values in bohr (angstrom / BOHR). The engine
 * table here correctly stays in angstrom (BOHR_ANG applied at the cavity build below). */
#define _SOLV_MAX_Z 102
static const double UFF_RADII[_SOLV_MAX_Z] = {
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
/* derivative integral tile size for nuclear gradients and Hessians */
static const int64_t _SOLV_DERIV_BLK = 64;
/* exact Cauchy-Schwarz thresholds for <mu nu | g_p> and its nuclear derivatives */
static const double _SOLV_PAIR_TOL = 1e-13;
static const double _SOLV_DERIV_TOL = 1e-15;

double gdft_solv_radius(int z) { return z >= 1 && z <= _SOLV_MAX_Z ? (double)UFF_RADII[z - 1] : 0.0; }

/* SCRF epsilon floor: a static permittivity below vacuum is unphysical and rejected loudly in gdft_solv_open
 * (eps == 0 means gas phase, which never opens a continuum); eps_inf <= 0 falls back to eps. */
static const double _solv_eps_min = 1.0;

/* Bondi (1964) van der Waals radii in angstrom, hydrogen to nobelium (Z = 1..102), as in the SMD table of smd.c. */
static const double _solv_bondi[_SOLV_MAX_Z] = {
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
    if (z < 1 || z > _SOLV_MAX_Z)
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
    double *ctrs, *chg;
    int64_t *own, *offs, *aux_sh;
    int *atm, *bas;
    double *env, *vnuc, *volt, *volt_work, *charges;
    double *boys_tbl; /* Boys Taylor table for direct MD surface-charge integrals */
    int64_t ngrp; /* cavity-atom groups for SoA SIMD surface-point evaluation */
    int64_t *g_off, *g_idx;
    double *g_x, *g_y, *g_z, *g_al, *g_ctr, *g_rad, *g_min_al;
    double *schwarz, *q_gp; /* (nbas, nbas) shell-pair Schwarz bounds and (np) tessera self-norms */
    int64_t npairs, rows;
    int64_t *p_sh0, *p_sh1, *p_roff, *p_ao0, *p_ao1;
    double *p_off, *p_q;
    /* per-cycle buffers: potential, charges, symmetrized response, packed D/F, and incremental state */
    double *volt_f, *chg_f, *back, *d_pack, *f_pack;
    int has_prev, sub_n, sub_cap;
    double *d_prev, *f_prev, *v_elec_prev, *q_prev;
    double *sub_v, *sub_q, *sub_tol;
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
    free(s->sw_rat), free(s->sw_curv), free(s->diag_slope), free(s->area_slope), free(s->ctrs), free(s->chg);
    free(s->own), free(s->offs), free(s->atm), free(s->bas), free(s->env), free(s->vnuc);
    free(s->volt), free(s->volt_work), free(s->charges), free(s->boys_tbl);
    free(s->g_off), free(s->g_idx), free(s->g_x), free(s->g_y), free(s->g_z), free(s->g_al);
    free(s->g_ctr), free(s->g_rad), free(s->g_min_al);
    free(s->schwarz), free(s->q_gp);
    free(s->p_sh0), free(s->p_sh1), free(s->p_roff), free(s->p_ao0), free(s->p_ao1);
    free(s->p_off), free(s->p_q);
    free(s->volt_f), free(s->chg_f), free(s->back), free(s->d_pack), free(s->f_pack);
    free(s->d_prev), free(s->f_prev), free(s->v_elec_prev), free(s->q_prev);
    free(s->sub_v), free(s->sub_q), free(s->sub_tol);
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
        if (!s->smd && (z < 1 || z > _SOLV_MAX_Z)) {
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

/* Matrix-free PCM cavity operators S, D, R, and K^{-1} via FMM-GMRES (zero O(Np^2) storage). */

static const double _PCM_MF_TOL = 1e-10;
static const int _PCM_MF_MAXIT = 200;

static int pcm_mul_s(const struct gdft_solv *s, int64_t count, const double *x, double alpha, double beta, double *out) {
    const int64_t np = s->np;
    const gdft_mark pm = gdft_arena_mark();
    double *tmp = gdft_take((size_t)np * sizeof(double));
    if (!tmp)
        return gdft_arena_free(pm), -1;
    for (int64_t c = 0; c < count; c++) {
        gdft_pcm_s_matvec(s->pts, s->expn, s->sw, np, s->nthreads, x + c * np, tmp);
        double *dst = out + c * np;
        if (beta == 0.0) {
            for (int64_t p = 0; p < np; p++)
                dst[p] = alpha * tmp[p];
        } else {
            for (int64_t p = 0; p < np; p++)
                dst[p] = alpha * tmp[p] + beta * dst[p];
        }
    }
    gdft_arena_free(pm);
    return 0;
}

static int pcm_mul_d(const struct gdft_solv *s, int64_t count, int64_t trans, const double *x, double alpha, double beta, double *out) {
    const int64_t np = s->np;
    const gdft_mark pm = gdft_arena_mark();
    double *tmp = gdft_take((size_t)np * sizeof(double));
    if (!tmp)
        return gdft_arena_free(pm), -1;
    for (int64_t c = 0; c < count; c++) {
        gdft_pcm_d_matvec(s->pts, s->nrms, s->expn, s->rad, np, trans, s->nthreads, x + c * np, tmp);
        double *dst = out + c * np;
        if (beta == 0.0) {
            for (int64_t p = 0; p < np; p++)
                dst[p] = alpha * tmp[p];
        } else {
            for (int64_t p = 0; p < np; p++)
                dst[p] = alpha * tmp[p] + beta * dst[p];
        }
    }
    gdft_arena_free(pm);
    return 0;
}

static void pcm_apply(const struct gdft_solv *s, int64_t count, double scl, int64_t trans, double *vals) {
    gdft_pcm_apply_mf(s->pts, s->nrms, s->expn, s->rad, s->areas, s->np, count, scl, trans, s->nthreads, vals);
}

static int pcm_solve_tol(const struct gdft_solv *s, int64_t count, double scl, int64_t trans, double tol, double *rhs) {
    return gdft_pcm_solve_mf(s->pts, s->cpcm ? NULL : s->nrms, s->expn, s->sw,
        s->cpcm ? NULL : s->rad, s->cpcm ? NULL : s->areas,
        s->np, count, s->cpcm, scl, trans, tol, _PCM_MF_MAXIT, s->nthreads, rhs);
}

static int pcm_solve(const struct gdft_solv *s, int64_t count, double scl, int64_t trans, double *rhs) {
    return pcm_solve_tol(s, count, scl, trans, _PCM_MF_TOL, rhs);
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

/* McMurchie-Davidson direct surface-charge integral engine (0-MB cache, 4-wide SIMD + asymptotic 1/R). */
enum { _SOLV_BOYS_NTBL = 400, _SOLV_BOYS_MMAX = 14, _SOLV_BOYS_STRIDE = 16, _SOLV_LMAX = 4 };
static const double _SOLV_BOYS_TMAX = 40.0;
static const double _SOLV_BOYS_INV_DX = 10.0; /* _SOLV_BOYS_NTBL / _SOLV_BOYS_TMAX */
static const double _SOLV_ASYM_T = 38.0;
static const double _SOLV_INC_TOL = 1e-14;

static const int _SOLV_CART_N[5] = { 1, 3, 6, 10, 15 };
static const int _SOLV_H_OFF[10] = { 0, 1, 4, 10, 20, 35, 56, 84, 120, 165 };

static const double _SOLV_C2S_4[15][9] = {
    { 0.0, 0.0, 0.0, 0.0, 3.17356640745612928e-01, 0.0, -4.73087347878779985e-01, 0.0, 6.25835735449176145e-01 },
    { 2.50334294179670458e+00, 0.0, -9.46174695757559969e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, -2.00713963067186763e+00, 0.0, 1.77013076977993045e+00, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 6.34713281491225856e-01, 0.0, 0.0, 0.0, -3.75501441269505687e+00 },
    { 0.0, 5.31039230933979134e+00, 0.0, -2.00713963067186763e+00, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, -2.53885312596490342e+00, 0.0, 2.83852408727268024e+00, 0.0, 0.0 },
    { -2.50334294179670458e+00, 0.0, -9.46174695757559969e-01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, -2.00713963067186763e+00, 0.0, -5.31039230933979134e+00, 0.0 },
    { 0.0, 0.0, 5.67704817454536048e+00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 0.0, 2.67618617422915683e+00, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 3.17356640745612928e-01, 0.0, 4.73087347878779985e-01, 0.0, 6.25835735449176145e-01 },
    { 0.0, -1.77013076977993045e+00, 0.0, -2.00713963067186763e+00, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, -2.53885312596490342e+00, 0.0, -2.83852408727268024e+00, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 2.67618617422915683e+00, 0.0, 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0, 8.46284375321634474e-01, 0.0, 0.0, 0.0, 0.0 }
};

static void solv_boys_init(double *tbl) {
    const double dx = _SOLV_BOYS_TMAX / (double)_SOLV_BOYS_NTBL;
    for (int i = 0; i <= _SOLV_BOYS_NTBL; i++) {
        const double t = (double)i * dx;
        double *row = tbl + (size_t)i * _SOLV_BOYS_STRIDE;
        if (t < 1e-12) {
            for (int m = 0; m <= _SOLV_BOYS_MMAX; m++)
                row[m] = 1.0 / (double)(2 * m + 1);
        } else if (t > 25.0) {
            const double inv_t = 1.0 / t;
            double fm = 0.5 * sqrt(M_PI * inv_t) * erf(sqrt(t));
            const double emt = exp(-t);
            row[0] = fm;
            for (int m = 1; m <= _SOLV_BOYS_MMAX; m++) {
                fm = ((double)(2 * m - 1) * fm - emt) * (0.5 * inv_t);
                row[m] = fm;
            }
        } else {
            const double emt = exp(-t);
            double sum = 1.0 / (double)(2 * _SOLV_BOYS_MMAX + 1), term = sum;
            for (int k = 1; k < 120; k++) {
                term *= (2.0 * t) / (double)(2 * (_SOLV_BOYS_MMAX + k) + 1);
                sum += term;
                if (term < sum * 1e-16)
                    break;
            }
            double fm = emt * sum;
            row[_SOLV_BOYS_MMAX] = fm;
            for (int m = _SOLV_BOYS_MMAX - 1; m >= 0; m--) {
                fm = (2.0 * t * fm + emt) / (double)(2 * m + 1);
                row[m] = fm;
            }
        }
    }
}

static inline void solv_boys_eval(const double *restrict tbl, int mmax, double t, double *restrict f) {
    if (t < _SOLV_BOYS_TMAX) {
        const double x = t * _SOLV_BOYS_INV_DX;
        int idx = (int)(x + 0.5);
        if (idx > _SOLV_BOYS_NTBL)
            idx = _SOLV_BOYS_NTBL;
        const double h = t - (double)idx * (1.0 / _SOLV_BOYS_INV_DX);
        const double h2 = 0.5 * h * h, h3 = -(1.0 / 6.0) * h * h * h;
        const double h4 = (1.0 / 24.0) * h * h * h * h, h5 = -(1.0 / 120.0) * h * h * h * h * h;
        const double *restrict row = tbl + (size_t)idx * _SOLV_BOYS_STRIDE;
        for (int m = 0; m <= mmax; m++)
            f[m] = row[m] - h * row[m + 1] + h2 * row[m + 2] + h3 * row[m + 3] + h4 * row[m + 4] + h5 * row[m + 5];
    } else {
        const double inv_t = 1.0 / t;
        double fm = 0.5 * sqrt(M_PI * inv_t);
        f[0] = fm;
        for (int m = 1; m <= mmax; m++) {
            fm *= ((double)(2 * m - 1) * 0.5) * inv_t;
            f[m] = fm;
        }
    }
}

static inline int solv_h_idx(int t, int u, int v) {
    const int n = t + u + v;
    const int r = u + v;
    return _SOLV_H_OFF[n] + r * (r + 1) / 2 + v;
}

static void solv_md_e1d(int la, int lb, double pa, double pb, double inv2z, double E[5][5][9]) {
    for (int i = 0; i <= la; i++)
        for (int j = 0; j <= lb; j++)
            for (int t = 0; t <= i + j; t++)
                E[i][j][t] = 0.0;
    E[0][0][0] = 1.0;
    for (int i = 0; i < la; i++) {
        for (int t = 0; t <= i; t++) {
            const double v = E[i][0][t];
            if (t > 0)
                E[i + 1][0][t - 1] += (double)t * v;
            E[i + 1][0][t] += pa * v;
            E[i + 1][0][t + 1] += inv2z * v;
        }
    }
    for (int j = 0; j < lb; j++) {
        for (int i = 0; i <= la; i++) {
            for (int t = 0; t <= i + j; t++) {
                const double v = E[i][j][t];
                if (t > 0)
                    E[i][j + 1][t - 1] += (double)t * v;
                E[i][j + 1][t] += pb * v;
                E[i][j + 1][t + 1] += inv2z * v;
            }
        }
    }
}

static void solv_c2s_1d(int l, const double *restrict c, double *restrict s) {
    if (l == 2) {
        s[0] = 1.09254843059207918e+00 * c[1];
        s[1] = 1.09254843059207918e+00 * c[4];
        s[2] = -3.15391565252519990e-01 * (c[0] + c[3]) + 6.30783130505039979e-01 * c[5];
        s[3] = 1.09254843059207918e+00 * c[2];
        s[4] = 5.46274215296039589e-01 * (c[0] - c[3]);
    } else if (l == 3) {
        s[0] = 1.77013076977993045e+00 * c[1] - 5.90043589926643519e-01 * c[6];
        s[1] = 2.89061144264055425e+00 * c[4];
        s[2] = -4.57045799464465718e-01 * (c[1] + c[6]) + 1.82818319785786287e+00 * c[8];
        s[3] = -1.11952899777034620e+00 * (c[2] + c[7]) + 7.46352665180230801e-01 * c[9];
        s[4] = -4.57045799464465718e-01 * (c[0] + c[3]) + 1.82818319785786287e+00 * c[5];
        s[5] = 1.44530572132027713e+00 * (c[2] - c[7]);
        s[6] = 5.90043589926643519e-01 * c[0] - 1.77013076977993045e+00 * c[3];
    } else if (l == 4) {
        for (int k = 0; k < 9; k++) {
            double v = 0.0;
            for (int r = 0; r < 15; r++)
                v += _SOLV_C2S_4[r][k] * c[r];
            s[k] = v;
        }
    }
}

static void solv_s2c_1d(int l, const double *restrict s, double *restrict c) {
    if (l == 2) {
        c[0] = -3.15391565252519990e-01 * s[2] + 5.46274215296039589e-01 * s[4];
        c[1] = 1.09254843059207918e+00 * s[0];
        c[2] = 1.09254843059207918e+00 * s[3];
        c[3] = -3.15391565252519990e-01 * s[2] - 5.46274215296039589e-01 * s[4];
        c[4] = 1.09254843059207918e+00 * s[1];
        c[5] = 6.30783130505039979e-01 * s[2];
    } else if (l == 3) {
        c[0] = -4.57045799464465718e-01 * s[4] + 5.90043589926643519e-01 * s[6];
        c[1] = 1.77013076977993045e+00 * s[0] - 4.57045799464465718e-01 * s[2];
        c[2] = -1.11952899777034620e+00 * s[3] + 1.44530572132027713e+00 * s[5];
        c[3] = -4.57045799464465718e-01 * s[4] - 1.77013076977993045e+00 * s[6];
        c[4] = 2.89061144264055425e+00 * s[1];
        c[5] = 1.82818319785786287e+00 * s[4];
        c[6] = -5.90043589926643519e-01 * s[0] - 4.57045799464465718e-01 * s[2];
        c[7] = -1.11952899777034620e+00 * s[3] - 1.44530572132027713e+00 * s[5];
        c[8] = 1.82818319785786287e+00 * s[2];
        c[9] = 7.46352665180230801e-01 * s[3];
    } else if (l == 4) {
        for (int r = 0; r < 15; r++) {
            double v = 0.0;
            for (int k = 0; k < 9; k++)
                v += _SOLV_C2S_4[r][k] * s[k];
            c[r] = v;
        }
    }
}

static inline double solv_l_norm(int l) {
    if (l == 0)
        return 0.28209479177387814347; /* 1 / (2 sqrt(pi)) */
    if (l == 1)
        return 0.48860251190291992159; /* sqrt(3 / (4 pi)) */
    return 1.0;
}

static void solv_cart_lmn(int l, int lx[15], int ly[15], int lz[15]) {
    int k = 0;
    for (int ix = l; ix >= 0; ix--)
        for (int iy = l - ix; iy >= 0; iy--) {
            lx[k] = ix;
            ly[k] = iy;
            lz[k] = l - ix - iy;
            k++;
        }
}

/* Build Hermite Coulomb integrals R_{t,u,v}^{(0)} from scaled Boys B_m = (-2 rho)^m sqrt(al/(z+al)) F_m(T). */
static inline void solv_md_r_build(int le, double dx, double dy, double dz, const double *restrict bm, double *restrict r_out) {
    if (le == 0) {
        r_out[0] = bm[0];
        return;
    }
    if (le == 1) {
        r_out[0] = bm[0];
        r_out[1] = dx * bm[1];
        r_out[2] = dy * bm[1];
        r_out[3] = dz * bm[1];
        return;
    }
    if (le == 2) {
        const double b1 = bm[1], b2 = bm[2];
        r_out[0] = bm[0];
        r_out[1] = dx * b1;
        r_out[2] = dy * b1;
        r_out[3] = dz * b1;
        r_out[4] = b1 + dx * dx * b2;
        r_out[5] = dx * dy * b2;
        r_out[6] = dx * dz * b2;
        r_out[7] = b1 + dy * dy * b2;
        r_out[8] = dy * dz * b2;
        r_out[9] = b1 + dz * dz * b2;
        return;
    }
    double cur[165], nxt[165];
    cur[0] = bm[le];
    for (int m = le - 1; m >= 0; m--) {
        const int lmax = le - m;
        nxt[0] = bm[m];
        for (int n = 1; n <= lmax; n++) {
            for (int t = n; t >= 0; t--) {
                for (int u = n - t; u >= 0; u--) {
                    const int v = n - t - u;
                    double val;
                    if (t > 0) {
                        val = dx * cur[solv_h_idx(t - 1, u, v)];
                        if (t > 1)
                            val += (double)(t - 1) * cur[solv_h_idx(t - 2, u, v)];
                    } else if (u > 0) {
                        val = dy * cur[solv_h_idx(0, u - 1, v)];
                        if (u > 1)
                            val += (double)(u - 1) * cur[solv_h_idx(0, u - 2, v)];
                    } else {
                        val = dz * cur[solv_h_idx(0, 0, v - 1)];
                        if (v > 1)
                            val += (double)(v - 1) * cur[solv_h_idx(0, 0, v - 2)];
                    }
                    nxt[solv_h_idx(t, u, v)] = val;
                }
            }
        }
        memcpy(cur, nxt, (size_t)_SOLV_H_OFF[lmax + 1] * sizeof(double));
    }
    memcpy(r_out, cur, (size_t)_SOLV_H_OFF[le + 1] * sizeof(double));
}

/* Evaluate polynomial sum_{t,u,v} dh[t,u,v] * R_{t,u,v}(dx,dy,dz, bm) for le <= 4 without building R. */
static inline double solv_md_dot_le4(int le, double dx, double dy, double dz,
    const double *restrict dh, const double *restrict bm,
    double tr2, double c3x, double c3y, double c3z, double c4_0, const double c4_2[6]) {
    double acc = dh[0] * bm[0];
    if (le == 0)
        return acc;
    const double dot1 = dx * dh[1] + dy * dh[2] + dz * dh[3];
    if (le == 1)
        return acc + dot1 * bm[1];
    const double dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
    const double dot2 = dx * (dx * dh[4] + dy * dh[5] + dz * dh[6])
        + dy * (dy * dh[7] + dz * dh[8]) + dz2 * dh[9];
    acc += (dot1 + tr2) * bm[1];
    if (le == 2)
        return acc + dot2 * bm[2];
    const double dot3 = dx2 * (dx * dh[10] + dy * dh[11] + dz * dh[12])
        + dx * (dy2 * dh[13] + dy * dz * dh[14] + dz2 * dh[15])
        + dy2 * (dy * dh[16] + dz * dh[17]) + dz2 * (dy * dh[18] + dz * dh[19]);
    acc += (dot2 + dx * c3x + dy * c3y + dz * c3z + c4_0) * bm[2];
    if (le == 3)
        return acc + dot3 * bm[3];
    const double q3 = dx2 * c4_2[0] + dy2 * c4_2[1] + dz2 * c4_2[2]
        + dx * dy * c4_2[3] + dx * dz * c4_2[4] + dy * dz * c4_2[5];
    const double dot4 = dx2 * (dx2 * dh[20] + dx * dy * dh[21] + dx * dz * dh[22] + dy2 * dh[23] + dy * dz * dh[24] + dz2 * dh[25])
        + dx * (dy2 * (dy * dh[26] + dz * dh[27]) + dz2 * (dy * dh[28] + dz * dh[29]))
        + dy2 * (dy2 * dh[30] + dy * dz * dh[31] + dz2 * dh[32])
        + dz2 * (dy * dz * dh[33] + dz2 * dh[34]);
    return acc + (dot3 + q3) * bm[3] + dot4 * bm[4];
}

/* Accumulate rh[0..nh-1] += R_{t,u,v}(dx,dy,dz, bm) for le <= 4 directly into registers without memcpy. */
static inline void solv_md_acc_le4(int le, double dx, double dy, double dz,
    const double *restrict bm, double *restrict rh) {
    rh[0] += bm[0];
    if (le == 0)
        return;
    const double b1 = bm[1];
    rh[1] += dx * b1; rh[2] += dy * b1; rh[3] += dz * b1;
    if (le == 1)
        return;
    const double b2 = bm[2], dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
    const double dx_b2 = dx * b2, dy_b2 = dy * b2, dz_b2 = dz * b2;
    rh[4] += b1 + dx * dx_b2; rh[5] += dx * dy_b2; rh[6] += dx * dz_b2;
    rh[7] += b1 + dy * dy_b2; rh[8] += dy * dz_b2; rh[9] += b1 + dz * dz_b2;
    if (le == 2)
        return;
    const double b3 = bm[3], dx_b3 = dx * b3, dy_b3 = dy * b3, dz_b3 = dz * b3;
    rh[10] += 3.0 * dx_b2 + dx2 * dx_b3;
    rh[11] += dy_b2 + dx2 * dy_b3;
    rh[12] += dz_b2 + dx2 * dz_b3;
    rh[13] += dx_b2 + dy2 * dx_b3;
    rh[14] += dx * dy * dz_b3;
    rh[15] += dx_b2 + dz2 * dx_b3;
    rh[16] += 3.0 * dy_b2 + dy2 * dy_b3;
    rh[17] += dz_b2 + dy2 * dz_b3;
    rh[18] += dy_b2 + dz2 * dy_b3;
    rh[19] += 3.0 * dz_b2 + dz2 * dz_b3;
    if (le == 3)
        return;
    const double b4 = bm[4], dx3 = dx2 * dx, dy3 = dy2 * dy, dz3 = dz2 * dz;
    const double dx2_b3 = dx2 * b3, dy2_b3 = dy2 * b3, dz2_b3 = dz2 * b3;
    rh[20] += 3.0 * b2 + 6.0 * dx2_b3 + dx3 * dx * b4;
    rh[21] += 3.0 * dx * dy_b3 + dx3 * dy * b4;
    rh[22] += 3.0 * dx * dz_b3 + dx3 * dz * b4;
    rh[23] += b2 + dx2_b3 + dy2_b3 + dx2 * dy2 * b4;
    rh[24] += dy * dz_b3 + dx2 * dy * dz * b4;
    rh[25] += b2 + dx2_b3 + dz2_b3 + dx2 * dz2 * b4;
    rh[26] += 3.0 * dx * dy_b3 + dx * dy3 * b4;
    rh[27] += dx * dz_b3 + dx * dy2 * dz * b4;
    rh[28] += dx * dy_b3 + dx * dy * dz2 * b4;
    rh[29] += 3.0 * dx * dz_b3 + dx * dz3 * b4;
    rh[30] += 3.0 * b2 + 6.0 * dy2_b3 + dy3 * dy * b4;
    rh[31] += 3.0 * dy * dz_b3 + dy3 * dz * b4;
    rh[32] += b2 + dy2_b3 + dz2_b3 + dy2 * dz2 * b4;
    rh[33] += 3.0 * dy * dz_b3 + dy * dz3 * b4;
    rh[34] += 3.0 * b2 + 6.0 * dz2_b3 + dz3 * dz * b4;
}

/* Evaluate v_grp[p] += sum_{t,u,v} dh[t,u,v] * R_{t,u,v}(P - C_p) for one primitive pair across all cavity groups. */
static void solv_md_vpot_grp_le4(int le, double px, double py, double pz, double asym_c0,
    const double *restrict gx, const double *restrict gy, const double *restrict gz,
    const double *restrict dh, double tr2, double c3x, double c3y, double c3z, double c4_0,
    const double c4_2[6], int64_t p0, int64_t p1, double *restrict v_grp) {
            int64_t p = p0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
            const float64x2_t vc0 = vdupq_n_f64(asym_c0), v1 = vdupq_n_f64(1.0);
            const float64x2_t vm3 = vdupq_n_f64(-3.0), vm5 = vdupq_n_f64(-5.0), vm7 = vdupq_n_f64(-7.0);
            for (; p + 2 <= p1; p += 2) {
                const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(gx + p));
                const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(gy + p));
                const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(gz + p));
                const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                const float64x2_t ir = vdivq_f64(v1, vsqrtq_f64(r2));
                const float64x2_t ir2 = vmulq_f64(ir, ir);
                const float64x2_t b0 = vmulq_f64(vc0, ir);
                const float64x2_t b1 = vnegq_f64(vmulq_f64(b0, ir2));
                const float64x2_t b2 = vmulq_f64(vm3, vmulq_f64(b1, ir2));
                const float64x2_t b3 = vmulq_f64(vm5, vmulq_f64(b2, ir2));
                const float64x2_t dx2 = vmulq_f64(dx, dx), dy2 = vmulq_f64(dy, dy), dz2 = vmulq_f64(dz, dz);
                const float64x2_t dot1 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vdupq_n_f64(dh[1])), dy, vdupq_n_f64(dh[2])), dz, vdupq_n_f64(dh[3]));
                const float64x2_t dot2 = vfmaq_f64(
                    vfmaq_f64(vmulq_f64(dx, vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vdupq_n_f64(dh[4])), dy, vdupq_n_f64(dh[5])), dz, vdupq_n_f64(dh[6]))),
                        dy, vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dh[7])), dz, vdupq_n_f64(dh[8]))),
                    dz2, vdupq_n_f64(dh[9]));
                const float64x2_t dot3 = vaddq_f64(
                    vfmaq_f64(vmulq_f64(dx2, vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vdupq_n_f64(dh[10])), dy, vdupq_n_f64(dh[11])), dz, vdupq_n_f64(dh[12]))),
                        dx, vfmaq_f64(vfmaq_f64(vmulq_f64(dy2, vdupq_n_f64(dh[13])), vmulq_f64(dy, dz), vdupq_n_f64(dh[14])), dz2, vdupq_n_f64(dh[15]))),
                    vfmaq_f64(vmulq_f64(dy2, vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dh[16])), dz, vdupq_n_f64(dh[17]))),
                        dz2, vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dh[18])), dz, vdupq_n_f64(dh[19]))));
                float64x2_t acc = vfmaq_f64(vmulq_f64(vdupq_n_f64(dh[0]), b0), vaddq_f64(dot1, vdupq_n_f64(tr2)), b1);
                const float64x2_t t2 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vaddq_f64(dot2, vdupq_n_f64(c4_0)), dx, vdupq_n_f64(c3x)), dy, vdupq_n_f64(c3y)), dz, vdupq_n_f64(c3z));
                acc = vfmaq_f64(acc, t2, b2);
                if (le == 3) {
                    acc = vfmaq_f64(acc, dot3, b3);
                } else {
                    const float64x2_t b4 = vmulq_f64(vm7, vmulq_f64(b3, ir2));
                    const float64x2_t q3 = vfmaq_f64(vfmaq_f64(vfmaq_f64(
                        vfmaq_f64(vfmaq_f64(vmulq_f64(dx2, vdupq_n_f64(c4_2[0])), dy2, vdupq_n_f64(c4_2[1])), dz2, vdupq_n_f64(c4_2[2])),
                        vmulq_f64(dx, dy), vdupq_n_f64(c4_2[3])), vmulq_f64(dx, dz), vdupq_n_f64(c4_2[4])), vmulq_f64(dy, dz), vdupq_n_f64(c4_2[5]));
                    const float64x2_t p4a = vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(
                        vmulq_f64(dx2, vdupq_n_f64(dh[20])), vmulq_f64(dx, dy), vdupq_n_f64(dh[21])),
                        vmulq_f64(dx, dz), vdupq_n_f64(dh[22])), dy2, vdupq_n_f64(dh[23])),
                        vmulq_f64(dy, dz), vdupq_n_f64(dh[24])), dz2, vdupq_n_f64(dh[25]));
                    const float64x2_t p4b = vfmaq_f64(
                        vmulq_f64(dy2, vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dh[26])), dz, vdupq_n_f64(dh[27]))),
                        dz2, vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dh[28])), dz, vdupq_n_f64(dh[29])));
                    const float64x2_t p4c = vfmaq_f64(vfmaq_f64(vmulq_f64(dy2, vdupq_n_f64(dh[30])), vmulq_f64(dy, dz), vdupq_n_f64(dh[31])), dz2, vdupq_n_f64(dh[32]));
                    const float64x2_t p4d = vfmaq_f64(vmulq_f64(vmulq_f64(dy, dz), vdupq_n_f64(dh[33])), dz2, vdupq_n_f64(dh[34]));
                    const float64x2_t dot4 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx2, p4a), dx, p4b), dy2, p4c), dz2, p4d);
                    acc = vfmaq_f64(vfmaq_f64(acc, vaddq_f64(dot3, q3), b3), dot4, b4);
                }
                vst1q_f64(v_grp + p, vaddq_f64(vld1q_f64(v_grp + p), acc));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
            const __m256d vc0 = _mm256_set1_pd(asym_c0), v1 = _mm256_set1_pd(1.0);
            const __m256d vm3 = _mm256_set1_pd(-3.0), vm5 = _mm256_set1_pd(-5.0), vm7 = _mm256_set1_pd(-7.0);
            for (; p + 4 <= p1; p += 4) {
                const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(gx + p));
                const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(gy + p));
                const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(gz + p));
                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d ir = _mm256_div_pd(v1, _mm256_sqrt_pd(r2));
                const __m256d ir2 = _mm256_mul_pd(ir, ir);
                const __m256d b0 = _mm256_mul_pd(vc0, ir);
                const __m256d b1 = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_mul_pd(b0, ir2));
                const __m256d b2 = _mm256_mul_pd(vm3, _mm256_mul_pd(b1, ir2));
                const __m256d b3 = _mm256_mul_pd(vm5, _mm256_mul_pd(b2, ir2));
                const __m256d dx2 = _mm256_mul_pd(dx, dx), dy2 = _mm256_mul_pd(dy, dy), dz2 = _mm256_mul_pd(dz, dz);
                const __m256d dot1 = _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[3]), _mm256_fmadd_pd(dy, _mm256_set1_pd(dh[2]), _mm256_mul_pd(dx, _mm256_set1_pd(dh[1]))));
                const __m256d dot2 = _mm256_fmadd_pd(dz2, _mm256_set1_pd(dh[9]),
                    _mm256_fmadd_pd(dy, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[8]), _mm256_mul_pd(dy, _mm256_set1_pd(dh[7]))),
                        _mm256_mul_pd(dx, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[6]), _mm256_fmadd_pd(dy, _mm256_set1_pd(dh[5]), _mm256_mul_pd(dx, _mm256_set1_pd(dh[4])))))));
                const __m256d dot3 = _mm256_add_pd(
                    _mm256_fmadd_pd(dx, _mm256_fmadd_pd(dz2, _mm256_set1_pd(dh[15]), _mm256_fmadd_pd(_mm256_mul_pd(dy, dz), _mm256_set1_pd(dh[14]), _mm256_mul_pd(dy2, _mm256_set1_pd(dh[13])))),
                        _mm256_mul_pd(dx2, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[12]), _mm256_fmadd_pd(dy, _mm256_set1_pd(dh[11]), _mm256_mul_pd(dx, _mm256_set1_pd(dh[10])))))),
                    _mm256_fmadd_pd(dz2, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[19]), _mm256_mul_pd(dy, _mm256_set1_pd(dh[18]))),
                        _mm256_mul_pd(dy2, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[17]), _mm256_mul_pd(dy, _mm256_set1_pd(dh[16]))))));
                __m256d acc = _mm256_fmadd_pd(_mm256_add_pd(dot1, _mm256_set1_pd(tr2)), b1, _mm256_mul_pd(_mm256_set1_pd(dh[0]), b0));
                const __m256d t2 = _mm256_fmadd_pd(dz, _mm256_set1_pd(c3z), _mm256_fmadd_pd(dy, _mm256_set1_pd(c3y), _mm256_fmadd_pd(dx, _mm256_set1_pd(c3x), _mm256_add_pd(dot2, _mm256_set1_pd(c4_0)))));
                acc = _mm256_fmadd_pd(t2, b2, acc);
                if (le == 3) {
                    acc = _mm256_fmadd_pd(dot3, b3, acc);
                } else {
                    const __m256d b4 = _mm256_mul_pd(vm7, _mm256_mul_pd(b3, ir2));
                    const __m256d q3 = _mm256_fmadd_pd(_mm256_mul_pd(dy, dz), _mm256_set1_pd(c4_2[5]),
                        _mm256_fmadd_pd(_mm256_mul_pd(dx, dz), _mm256_set1_pd(c4_2[4]),
                            _mm256_fmadd_pd(_mm256_mul_pd(dx, dy), _mm256_set1_pd(c4_2[3]),
                                _mm256_fmadd_pd(dz2, _mm256_set1_pd(c4_2[2]), _mm256_fmadd_pd(dy2, _mm256_set1_pd(c4_2[1]), _mm256_mul_pd(dx2, _mm256_set1_pd(c4_2[0])))))));
                    const __m256d p4a = _mm256_fmadd_pd(dz2, _mm256_set1_pd(dh[25]),
                        _mm256_fmadd_pd(_mm256_mul_pd(dy, dz), _mm256_set1_pd(dh[24]),
                            _mm256_fmadd_pd(dy2, _mm256_set1_pd(dh[23]),
                                _mm256_fmadd_pd(_mm256_mul_pd(dx, dz), _mm256_set1_pd(dh[22]),
                                    _mm256_fmadd_pd(_mm256_mul_pd(dx, dy), _mm256_set1_pd(dh[21]), _mm256_mul_pd(dx2, _mm256_set1_pd(dh[20])))))));
                    const __m256d p4b = _mm256_fmadd_pd(dz2, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[29]), _mm256_mul_pd(dy, _mm256_set1_pd(dh[28]))),
                        _mm256_mul_pd(dy2, _mm256_fmadd_pd(dz, _mm256_set1_pd(dh[27]), _mm256_mul_pd(dy, _mm256_set1_pd(dh[26])))));
                    const __m256d p4c = _mm256_fmadd_pd(dz2, _mm256_set1_pd(dh[32]), _mm256_fmadd_pd(_mm256_mul_pd(dy, dz), _mm256_set1_pd(dh[31]), _mm256_mul_pd(dy2, _mm256_set1_pd(dh[30]))));
                    const __m256d p4d = _mm256_fmadd_pd(dz2, _mm256_set1_pd(dh[34]), _mm256_mul_pd(_mm256_mul_pd(dy, dz), _mm256_set1_pd(dh[33])));
                    const __m256d dot4 = _mm256_fmadd_pd(dz2, p4d, _mm256_fmadd_pd(dy2, p4c, _mm256_fmadd_pd(dx, p4b, _mm256_mul_pd(dx2, p4a))));
                    acc = _mm256_fmadd_pd(dot4, b4, _mm256_fmadd_pd(_mm256_add_pd(dot3, q3), b3, acc));
                }
                _mm256_storeu_pd(v_grp + p, _mm256_add_pd(_mm256_loadu_pd(v_grp + p), acc));
            }
#endif
            for (; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
                double bm[5];
                bm[0] = asym_c0 * ir;
                bm[1] = -bm[0] * ir2;
                bm[2] = -3.0 * bm[1] * ir2;
                bm[3] = -5.0 * bm[2] * ir2;
                bm[4] = -7.0 * bm[3] * ir2;
                v_grp[p] += solv_md_dot_le4(le, dx, dy, dz, dh, bm, tr2, c3x, c3y, c3z, c4_0, c4_2);
            }
}

static void solv_md_vpot_prim(const struct gdft_solv *s, int le, double z, double px, double py, double pz,
    const double *restrict dh, double *restrict v_grp) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict btbl = s->boys_tbl;
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z, *restrict gal = s->g_al;
    const double asym_c0 = 0.5 * sqrt(M_PI / z);
    const int64_t ngrp = s->ngrp;
    const double tr2 = le >= 2 ? (dh[4] + dh[7] + dh[9]) : 0.0;
    const double c3x = le >= 3 ? (3.0 * dh[10] + dh[13] + dh[15]) : 0.0;
    const double c3y = le >= 3 ? (dh[11] + 3.0 * dh[16] + dh[18]) : 0.0;
    const double c3z = le >= 3 ? (dh[12] + dh[17] + 3.0 * dh[19]) : 0.0;
    const double c4_0 = le >= 4 ? (3.0 * (dh[20] + dh[30] + dh[34]) + dh[23] + dh[25] + dh[32]) : 0.0;
    const double c4_2[6] = {
        le >= 4 ? (6.0 * dh[20] + dh[23] + dh[25]) : 0.0,
        le >= 4 ? (dh[23] + 6.0 * dh[30] + dh[32]) : 0.0,
        le >= 4 ? (dh[25] + dh[32] + 6.0 * dh[34]) : 0.0,
        le >= 4 ? (3.0 * dh[21] + 3.0 * dh[26] + dh[28]) : 0.0,
        le >= 4 ? (3.0 * dh[22] + dh[27] + 3.0 * dh[29]) : 0.0,
        le >= 4 ? (dh[24] + 3.0 * dh[31] + 3.0 * dh[33]) : 0.0
    };
    for (int64_t g = 0; g < ngrp; g++) {
        const int64_t p0 = s->g_off[g], p1 = s->g_off[g + 1];
        if (p0 >= p1)
            continue;
        const double dcx = px - s->g_ctr[3 * g + 0], dcy = py - s->g_ctr[3 * g + 1], dcz = pz - s->g_ctr[3 * g + 2];
        const double dist = sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - s->g_rad[g];
        const double al_min = s->g_min_al[g];
        const int all_asym = (dist > 0.0) && ((z * al_min / (z + al_min)) * dist * dist > _SOLV_ASYM_T);
        if (all_asym && le <= 2) {
            const double d0 = dh[0] * asym_c0;
            const double d1x = le >= 1 ? dh[1] * asym_c0 : 0.0, d1y = le >= 1 ? dh[2] * asym_c0 : 0.0, d1z = le >= 1 ? dh[3] * asym_c0 : 0.0;
            const double dxx = le >= 2 ? dh[4] * asym_c0 : 0.0, dxy = le >= 2 ? dh[5] * asym_c0 : 0.0, dxz = le >= 2 ? dh[6] * asym_c0 : 0.0;
            const double dyy = le >= 2 ? dh[7] * asym_c0 : 0.0, dyz = le >= 2 ? dh[8] * asym_c0 : 0.0, dzz = le >= 2 ? dh[9] * asym_c0 : 0.0;
            const double tr2s = tr2 * asym_c0;
            int64_t p = p0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
            const float64x2_t vd0 = vdupq_n_f64(d0), v3 = vdupq_n_f64(3.0);
            for (; p + 2 <= p1; p += 2) {
                const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(gx + p));
                const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(gy + p));
                const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(gz + p));
                const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                const float64x2_t ir = vdivq_f64(vdupq_n_f64(1.0), vsqrtq_f64(r2));
                float64x2_t acc = vmulq_f64(vd0, ir);
                if (le >= 1) {
                    const float64x2_t ir2 = vmulq_f64(ir, ir);
                    const float64x2_t ir3 = vmulq_f64(ir, ir2);
                    const float64x2_t dot1 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vdupq_n_f64(d1x)), dy, vdupq_n_f64(d1y)), dz, vdupq_n_f64(d1z));
                    acc = vfmsq_f64(acc, dot1, ir3);
                    if (le >= 2) {
                        const float64x2_t qx = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, vdupq_n_f64(dxx)), dy, vdupq_n_f64(dxy)), dz, vdupq_n_f64(dxz));
                        const float64x2_t qy = vfmaq_f64(vmulq_f64(dy, vdupq_n_f64(dyy)), dz, vdupq_n_f64(dyz));
                        const float64x2_t dot2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, qx), dy, qy), dz, vmulq_f64(dz, vdupq_n_f64(dzz)));
                        acc = vfmsq_f64(acc, vdupq_n_f64(tr2s), ir3);
                        acc = vfmaq_f64(acc, vmulq_f64(v3, dot2), vmulq_f64(ir3, ir2));
                    }
                }
                vst1q_f64(v_grp + p, vaddq_f64(vld1q_f64(v_grp + p), acc));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
            const __m256d vd0 = _mm256_set1_pd(d0), v3 = _mm256_set1_pd(3.0);
            for (; p + 4 <= p1; p += 4) {
                const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(gx + p));
                const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(gy + p));
                const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(gz + p));
                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d ir = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(r2));
                __m256d acc = _mm256_mul_pd(vd0, ir);
                if (le >= 1) {
                    const __m256d ir2 = _mm256_mul_pd(ir, ir);
                    const __m256d ir3 = _mm256_mul_pd(ir, ir2);
                    const __m256d dot1 = _mm256_fmadd_pd(dz, _mm256_set1_pd(d1z), _mm256_fmadd_pd(dy, _mm256_set1_pd(d1y), _mm256_mul_pd(dx, _mm256_set1_pd(d1x))));
                    acc = _mm256_fnmadd_pd(dot1, ir3, acc);
                    if (le >= 2) {
                        const __m256d qx = _mm256_fmadd_pd(dz, _mm256_set1_pd(dxz), _mm256_fmadd_pd(dy, _mm256_set1_pd(dxy), _mm256_mul_pd(dx, _mm256_set1_pd(dxx))));
                        const __m256d qy = _mm256_fmadd_pd(dz, _mm256_set1_pd(dyz), _mm256_mul_pd(dy, _mm256_set1_pd(dyy)));
                        const __m256d dot2 = _mm256_fmadd_pd(dz, _mm256_mul_pd(dz, _mm256_set1_pd(dzz)), _mm256_fmadd_pd(dy, qy, _mm256_mul_pd(dx, qx)));
                        acc = _mm256_fnmadd_pd(_mm256_set1_pd(tr2s), ir3, acc);
                        acc = _mm256_fmadd_pd(_mm256_mul_pd(v3, dot2), _mm256_mul_pd(ir3, ir2), acc);
                    }
                }
                _mm256_storeu_pd(v_grp + p, _mm256_add_pd(_mm256_loadu_pd(v_grp + p), acc));
            }
#endif
            for (; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
                double acc = d0 * ir;
                if (le >= 1) {
                    const double ir2 = ir * ir, ir3 = ir * ir2;
                    acc -= (dx * d1x + dy * d1y + dz * d1z) * ir3;
                    if (le >= 2) {
                        const double dot2 = dx * (dx * dxx + dy * dxy + dz * dxz) + dy * (dy * dyy + dz * dyz) + dz * dz * dzz;
                        acc += (-tr2s + 3.0 * dot2 * ir2) * ir3;
                    }
                }
                v_grp[p] += acc;
            }
        } else if (all_asym && le <= 4) {
            solv_md_vpot_grp_le4(le, px, py, pz, asym_c0, gx, gy, gz, dh, tr2, c3x, c3y, c3z, c4_0, c4_2, p0, p1, v_grp);
        } else if (all_asym) {
            double bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
                double c = asym_c0 * ir;
                bm[0] = c;
                for (int m = 1; m <= le; m++) {
                    c *= -(double)(2 * m - 1) * ir2;
                    bm[m] = c;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                double acc = 0.0;
                for (int h = 0; h < nh; h++)
                    acc += dh[h] * rv[h];
                v_grp[p] += acc;
            }
        } else if (le <= 4) {
            double f[5], bm[5];
            for (int64_t p = p0; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                const double sfac = sqrt(al * inv_za);
                solv_boys_eval(btbl, le, t, f);
                double m2r = sfac;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m];
                    m2r *= -2.0 * rho;
                }
                v_grp[p] += solv_md_dot_le4(le, dx, dy, dz, dh, bm, tr2, c3x, c3y, c3z, c4_0, c4_2);
            }
        } else {
            double f[9], bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                const double sfac = sqrt(al * inv_za);
                solv_boys_eval(btbl, le, t, f);
                double m2r = sfac;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m];
                    m2r *= -2.0 * rho;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                double acc = 0.0;
                for (int h = 0; h < nh; h++)
                    acc += dh[h] * rv[h];
                v_grp[p] += acc;
            }
        }
    }
}

/* Accumulate rh[t,u,v] += sum_p q_grp[p] * R_{t,u,v}(P - C_p) for one primitive pair across all cavity groups. */
static void solv_md_fock_grp_le4(int le, int nh, double px, double py, double pz, double asym_c0,
    const double *restrict gx, const double *restrict gy, const double *restrict gz,
    const double *restrict q_grp, int64_t p0, int64_t p1, double *restrict rh) {
    (void)nh;
            int64_t p = p0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
            const float64x2_t vc0 = vdupq_n_f64(asym_c0), v1 = vdupq_n_f64(1.0);
            const float64x2_t v3 = vdupq_n_f64(3.0), v6 = vdupq_n_f64(6.0);
            const float64x2_t vm3 = vdupq_n_f64(-3.0), vm5 = vdupq_n_f64(-5.0), vm7 = vdupq_n_f64(-7.0);
            float64x2_t vr[35];
            for (int h = 0; h < nh; h++) vr[h] = vdupq_n_f64(0.0);
            for (; p + 2 <= p1; p += 2) {
                const float64x2_t qp = vld1q_f64(q_grp + p);
                const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(gx + p));
                const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(gy + p));
                const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(gz + p));
                const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                const float64x2_t ir = vdivq_f64(v1, vsqrtq_f64(r2));
                const float64x2_t ir2 = vmulq_f64(ir, ir);
                const float64x2_t b0 = vmulq_f64(vmulq_f64(vc0, ir), qp);
                const float64x2_t b1 = vnegq_f64(vmulq_f64(b0, ir2));
                const float64x2_t b2 = vmulq_f64(vm3, vmulq_f64(b1, ir2));
                const float64x2_t b3 = vmulq_f64(vm5, vmulq_f64(b2, ir2));
                const float64x2_t dx2 = vmulq_f64(dx, dx), dy2 = vmulq_f64(dy, dy), dz2 = vmulq_f64(dz, dz);
                const float64x2_t dxb2 = vmulq_f64(dx, b2), dyb2 = vmulq_f64(dy, b2), dzb2 = vmulq_f64(dz, b2);
                const float64x2_t dxb3 = vmulq_f64(dx, b3), dyb3 = vmulq_f64(dy, b3), dzb3 = vmulq_f64(dz, b3);
                vr[0] = vaddq_f64(vr[0], b0);
                vr[1] = vfmaq_f64(vr[1], dx, b1); vr[2] = vfmaq_f64(vr[2], dy, b1); vr[3] = vfmaq_f64(vr[3], dz, b1);
                vr[4] = vaddq_f64(vr[4], vfmaq_f64(b1, dx, dxb2)); vr[5] = vfmaq_f64(vr[5], dx, dyb2); vr[6] = vfmaq_f64(vr[6], dx, dzb2);
                vr[7] = vaddq_f64(vr[7], vfmaq_f64(b1, dy, dyb2)); vr[8] = vfmaq_f64(vr[8], dy, dzb2); vr[9] = vaddq_f64(vr[9], vfmaq_f64(b1, dz, dzb2));
                vr[10] = vaddq_f64(vr[10], vfmaq_f64(vmulq_f64(v3, dxb2), dx2, dxb3));
                vr[11] = vaddq_f64(vr[11], vfmaq_f64(dyb2, dx2, dyb3));
                vr[12] = vaddq_f64(vr[12], vfmaq_f64(dzb2, dx2, dzb3));
                vr[13] = vaddq_f64(vr[13], vfmaq_f64(dxb2, dy2, dxb3));
                vr[14] = vfmaq_f64(vr[14], vmulq_f64(dx, dy), dzb3);
                vr[15] = vaddq_f64(vr[15], vfmaq_f64(dxb2, dz2, dxb3));
                vr[16] = vaddq_f64(vr[16], vfmaq_f64(vmulq_f64(v3, dyb2), dy2, dyb3));
                vr[17] = vaddq_f64(vr[17], vfmaq_f64(dzb2, dy2, dzb3));
                vr[18] = vaddq_f64(vr[18], vfmaq_f64(dyb2, dz2, dyb3));
                vr[19] = vaddq_f64(vr[19], vfmaq_f64(vmulq_f64(v3, dzb2), dz2, dzb3));
                if (le == 4) {
                    const float64x2_t b4 = vmulq_f64(vm7, vmulq_f64(b3, ir2));
                    const float64x2_t dx3 = vmulq_f64(dx2, dx), dy3 = vmulq_f64(dy2, dy), dz3 = vmulq_f64(dz2, dz);
                    const float64x2_t dx2b3 = vmulq_f64(dx2, b3), dy2b3 = vmulq_f64(dy2, b3), dz2b3 = vmulq_f64(dz2, b3);
                    const float64x2_t dxdyb3 = vmulq_f64(dx, dyb3), dxdzb3 = vmulq_f64(dx, dzb3), dydzb3 = vmulq_f64(dy, dzb3);
                    vr[20] = vaddq_f64(vr[20], vfmaq_f64(vfmaq_f64(vmulq_f64(v3, b2), v6, dx2b3), vmulq_f64(dx3, dx), b4));
                    vr[21] = vaddq_f64(vr[21], vfmaq_f64(vmulq_f64(v3, dxdyb3), vmulq_f64(dx3, dy), b4));
                    vr[22] = vaddq_f64(vr[22], vfmaq_f64(vmulq_f64(v3, dxdzb3), vmulq_f64(dx3, dz), b4));
                    vr[23] = vaddq_f64(vr[23], vfmaq_f64(vaddq_f64(b2, vaddq_f64(dx2b3, dy2b3)), vmulq_f64(dx2, dy2), b4));
                    vr[24] = vaddq_f64(vr[24], vfmaq_f64(dydzb3, vmulq_f64(dx2, vmulq_f64(dy, dz)), b4));
                    vr[25] = vaddq_f64(vr[25], vfmaq_f64(vaddq_f64(b2, vaddq_f64(dx2b3, dz2b3)), vmulq_f64(dx2, dz2), b4));
                    vr[26] = vaddq_f64(vr[26], vfmaq_f64(vmulq_f64(v3, dxdyb3), vmulq_f64(dx, dy3), b4));
                    vr[27] = vaddq_f64(vr[27], vfmaq_f64(dxdzb3, vmulq_f64(vmulq_f64(dx, dy2), dz), b4));
                    vr[28] = vaddq_f64(vr[28], vfmaq_f64(dxdyb3, vmulq_f64(vmulq_f64(dx, dy), dz2), b4));
                    vr[29] = vaddq_f64(vr[29], vfmaq_f64(vmulq_f64(v3, dxdzb3), vmulq_f64(dx, dz3), b4));
                    vr[30] = vaddq_f64(vr[30], vfmaq_f64(vfmaq_f64(vmulq_f64(v3, b2), v6, dy2b3), vmulq_f64(dy3, dy), b4));
                    vr[31] = vaddq_f64(vr[31], vfmaq_f64(vmulq_f64(v3, dydzb3), vmulq_f64(dy3, dz), b4));
                    vr[32] = vaddq_f64(vr[32], vfmaq_f64(vaddq_f64(b2, vaddq_f64(dy2b3, dz2b3)), vmulq_f64(dy2, dz2), b4));
                    vr[33] = vaddq_f64(vr[33], vfmaq_f64(vmulq_f64(v3, dydzb3), vmulq_f64(dy, dz3), b4));
                    vr[34] = vaddq_f64(vr[34], vfmaq_f64(vfmaq_f64(vmulq_f64(v3, b2), v6, dz2b3), vmulq_f64(dz3, dz), b4));
                }
            }
            for (int h = 0; h < nh; h++) rh[h] += vaddvq_f64(vr[h]);
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
            const __m256d vc0 = _mm256_set1_pd(asym_c0), v1 = _mm256_set1_pd(1.0);
            const __m256d v3 = _mm256_set1_pd(3.0), v6 = _mm256_set1_pd(6.0);
            const __m256d vm3 = _mm256_set1_pd(-3.0), vm5 = _mm256_set1_pd(-5.0), vm7 = _mm256_set1_pd(-7.0);
            __m256d vr[35];
            for (int h = 0; h < nh; h++) vr[h] = _mm256_setzero_pd();
            for (; p + 4 <= p1; p += 4) {
                const __m256d qp = _mm256_loadu_pd(q_grp + p);
                const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(gx + p));
                const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(gy + p));
                const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(gz + p));
                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d ir = _mm256_div_pd(v1, _mm256_sqrt_pd(r2));
                const __m256d ir2 = _mm256_mul_pd(ir, ir);
                const __m256d b0 = _mm256_mul_pd(_mm256_mul_pd(vc0, ir), qp);
                const __m256d b1 = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_mul_pd(b0, ir2));
                const __m256d b2 = _mm256_mul_pd(vm3, _mm256_mul_pd(b1, ir2));
                const __m256d b3 = _mm256_mul_pd(vm5, _mm256_mul_pd(b2, ir2));
                const __m256d dx2 = _mm256_mul_pd(dx, dx), dy2 = _mm256_mul_pd(dy, dy), dz2 = _mm256_mul_pd(dz, dz);
                const __m256d dxb2 = _mm256_mul_pd(dx, b2), dyb2 = _mm256_mul_pd(dy, b2), dzb2 = _mm256_mul_pd(dz, b2);
                const __m256d dxb3 = _mm256_mul_pd(dx, b3), dyb3 = _mm256_mul_pd(dy, b3), dzb3 = _mm256_mul_pd(dz, b3);
                vr[0] = _mm256_add_pd(vr[0], b0);
                vr[1] = _mm256_fmadd_pd(dx, b1, vr[1]); vr[2] = _mm256_fmadd_pd(dy, b1, vr[2]); vr[3] = _mm256_fmadd_pd(dz, b1, vr[3]);
                vr[4] = _mm256_add_pd(vr[4], _mm256_fmadd_pd(dx, dxb2, b1)); vr[5] = _mm256_fmadd_pd(dx, dyb2, vr[5]); vr[6] = _mm256_fmadd_pd(dx, dzb2, vr[6]);
                vr[7] = _mm256_add_pd(vr[7], _mm256_fmadd_pd(dy, dyb2, b1)); vr[8] = _mm256_fmadd_pd(dy, dzb2, vr[8]); vr[9] = _mm256_add_pd(vr[9], _mm256_fmadd_pd(dz, dzb2, b1));
                vr[10] = _mm256_add_pd(vr[10], _mm256_fmadd_pd(dx2, dxb3, _mm256_mul_pd(v3, dxb2)));
                vr[11] = _mm256_add_pd(vr[11], _mm256_fmadd_pd(dx2, dyb3, dyb2));
                vr[12] = _mm256_add_pd(vr[12], _mm256_fmadd_pd(dx2, dzb3, dzb2));
                vr[13] = _mm256_add_pd(vr[13], _mm256_fmadd_pd(dy2, dxb3, dxb2));
                vr[14] = _mm256_fmadd_pd(_mm256_mul_pd(dx, dy), dzb3, vr[14]);
                vr[15] = _mm256_add_pd(vr[15], _mm256_fmadd_pd(dz2, dxb3, dxb2));
                vr[16] = _mm256_add_pd(vr[16], _mm256_fmadd_pd(dy2, dyb3, _mm256_mul_pd(v3, dyb2)));
                vr[17] = _mm256_add_pd(vr[17], _mm256_fmadd_pd(dy2, dzb3, dzb2));
                vr[18] = _mm256_add_pd(vr[18], _mm256_fmadd_pd(dz2, dyb3, dyb2));
                vr[19] = _mm256_add_pd(vr[19], _mm256_fmadd_pd(dz2, dzb3, _mm256_mul_pd(v3, dzb2)));
                if (le == 4) {
                    const __m256d b4 = _mm256_mul_pd(vm7, _mm256_mul_pd(b3, ir2));
                    const __m256d dx3 = _mm256_mul_pd(dx2, dx), dy3 = _mm256_mul_pd(dy2, dy), dz3 = _mm256_mul_pd(dz2, dz);
                    const __m256d dx2b3 = _mm256_mul_pd(dx2, b3), dy2b3 = _mm256_mul_pd(dy2, b3), dz2b3 = _mm256_mul_pd(dz2, b3);
                    const __m256d dxdyb3 = _mm256_mul_pd(dx, dyb3), dxdzb3 = _mm256_mul_pd(dx, dzb3), dydzb3 = _mm256_mul_pd(dy, dzb3);
                    vr[20] = _mm256_add_pd(vr[20], _mm256_fmadd_pd(_mm256_mul_pd(dx3, dx), b4, _mm256_fmadd_pd(v6, dx2b3, _mm256_mul_pd(v3, b2))));
                    vr[21] = _mm256_add_pd(vr[21], _mm256_fmadd_pd(_mm256_mul_pd(dx3, dy), b4, _mm256_mul_pd(v3, dxdyb3)));
                    vr[22] = _mm256_add_pd(vr[22], _mm256_fmadd_pd(_mm256_mul_pd(dx3, dz), b4, _mm256_mul_pd(v3, dxdzb3)));
                    vr[23] = _mm256_add_pd(vr[23], _mm256_fmadd_pd(_mm256_mul_pd(dx2, dy2), b4, _mm256_add_pd(b2, _mm256_add_pd(dx2b3, dy2b3))));
                    vr[24] = _mm256_add_pd(vr[24], _mm256_fmadd_pd(_mm256_mul_pd(dx2, _mm256_mul_pd(dy, dz)), b4, dydzb3));
                    vr[25] = _mm256_add_pd(vr[25], _mm256_fmadd_pd(_mm256_mul_pd(dx2, dz2), b4, _mm256_add_pd(b2, _mm256_add_pd(dx2b3, dz2b3))));
                    vr[26] = _mm256_add_pd(vr[26], _mm256_fmadd_pd(_mm256_mul_pd(dx, dy3), b4, _mm256_mul_pd(v3, dxdyb3)));
                    vr[27] = _mm256_add_pd(vr[27], _mm256_fmadd_pd(_mm256_mul_pd(_mm256_mul_pd(dx, dy2), dz), b4, dxdzb3));
                    vr[28] = _mm256_add_pd(vr[28], _mm256_fmadd_pd(_mm256_mul_pd(_mm256_mul_pd(dx, dy), dz2), b4, dxdyb3));
                    vr[29] = _mm256_add_pd(vr[29], _mm256_fmadd_pd(_mm256_mul_pd(dx, dz3), b4, _mm256_mul_pd(v3, dxdzb3)));
                    vr[30] = _mm256_add_pd(vr[30], _mm256_fmadd_pd(_mm256_mul_pd(dy3, dy), b4, _mm256_fmadd_pd(v6, dy2b3, _mm256_mul_pd(v3, b2))));
                    vr[31] = _mm256_add_pd(vr[31], _mm256_fmadd_pd(_mm256_mul_pd(dy3, dz), b4, _mm256_mul_pd(v3, dydzb3)));
                    vr[32] = _mm256_add_pd(vr[32], _mm256_fmadd_pd(_mm256_mul_pd(dy2, dz2), b4, _mm256_add_pd(b2, _mm256_add_pd(dy2b3, dz2b3))));
                    vr[33] = _mm256_add_pd(vr[33], _mm256_fmadd_pd(_mm256_mul_pd(dy, dz3), b4, _mm256_mul_pd(v3, dydzb3)));
                    vr[34] = _mm256_add_pd(vr[34], _mm256_fmadd_pd(_mm256_mul_pd(dz3, dz), b4, _mm256_fmadd_pd(v6, dz2b3, _mm256_mul_pd(v3, b2))));
                }
            }
            for (int h = 0; h < nh; h++) {
                double lane[4];
                _mm256_storeu_pd(lane, vr[h]);
                rh[h] += lane[0] + lane[1] + lane[2] + lane[3];
            }
#endif
            for (; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
                double bm[5];
                bm[0] = asym_c0 * ir * qp;
                bm[1] = -bm[0] * ir2;
                bm[2] = -3.0 * bm[1] * ir2;
                bm[3] = -5.0 * bm[2] * ir2;
                bm[4] = -7.0 * bm[3] * ir2;
                solv_md_acc_le4(le, dx, dy, dz, bm, rh);
            }
}

static void solv_md_fock_prim(const struct gdft_solv *s, int le, double z, double px, double py, double pz,
    const double *restrict q_grp, const double *restrict g_qmax, double qij, double *restrict rh) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict btbl = s->boys_tbl;
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z, *restrict gal = s->g_al;
    const double asym_c0 = 0.5 * sqrt(M_PI / z);
    const int64_t ngrp = s->ngrp;
    memset(rh, 0, (size_t)nh * sizeof(double));
    for (int64_t g = 0; g < ngrp; g++) {
        const int64_t p0 = s->g_off[g], p1 = s->g_off[g + 1];
        if (p0 >= p1 || qij * g_qmax[g] < _SOLV_INC_TOL)
            continue;
        const double dcx = px - s->g_ctr[3 * g + 0], dcy = py - s->g_ctr[3 * g + 1], dcz = pz - s->g_ctr[3 * g + 2];
        const double dist = sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - s->g_rad[g];
        const double al_min = s->g_min_al[g];
        const int all_asym = (dist > 0.0) && ((z * al_min / (z + al_min)) * dist * dist > _SOLV_ASYM_T);
        if (all_asym && le <= 2) {
            double r0 = 0.0, rx = 0.0, ry = 0.0, rz = 0.0;
            double rxx = 0.0, rxy = 0.0, rxz = 0.0, ryy = 0.0, ryz = 0.0, rzz = 0.0;
            int64_t p = p0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz);
            const float64x2_t v3 = vdupq_n_f64(3.0);
            float64x2_t vr0 = vdupq_n_f64(0.0), vrx = vdupq_n_f64(0.0), vry = vdupq_n_f64(0.0), vrz = vdupq_n_f64(0.0);
            float64x2_t vrxx = vdupq_n_f64(0.0), vrxy = vdupq_n_f64(0.0), vrxz = vdupq_n_f64(0.0);
            float64x2_t vryy = vdupq_n_f64(0.0), vryz = vdupq_n_f64(0.0), vrzz = vdupq_n_f64(0.0);
            for (; p + 2 <= p1; p += 2) {
                const float64x2_t qp = vld1q_f64(q_grp + p);
                const float64x2_t dx = vsubq_f64(vpx, vld1q_f64(gx + p));
                const float64x2_t dy = vsubq_f64(vpy, vld1q_f64(gy + p));
                const float64x2_t dz = vsubq_f64(vpz, vld1q_f64(gz + p));
                const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                const float64x2_t ir = vdivq_f64(vdupq_n_f64(1.0), vsqrtq_f64(r2));
                const float64x2_t q1 = vmulq_f64(qp, ir);
                vr0 = vaddq_f64(vr0, q1);
                if (le >= 1) {
                    const float64x2_t ir2 = vmulq_f64(ir, ir);
                    const float64x2_t q3 = vmulq_f64(q1, ir2);
                    vrx = vfmsq_f64(vrx, dx, q3);
                    vry = vfmsq_f64(vry, dy, q3);
                    vrz = vfmsq_f64(vrz, dz, q3);
                    if (le >= 2) {
                        const float64x2_t q5 = vmulq_f64(v3, vmulq_f64(q3, ir2));
                        vrxx = vsubq_f64(vfmaq_f64(vrxx, vmulq_f64(dx, dx), q5), q3);
                        vrxy = vfmaq_f64(vrxy, vmulq_f64(dx, dy), q5);
                        vrxz = vfmaq_f64(vrxz, vmulq_f64(dx, dz), q5);
                        vryy = vsubq_f64(vfmaq_f64(vryy, vmulq_f64(dy, dy), q5), q3);
                        vryz = vfmaq_f64(vryz, vmulq_f64(dy, dz), q5);
                        vrzz = vsubq_f64(vfmaq_f64(vrzz, vmulq_f64(dz, dz), q5), q3);
                    }
                }
            }
            r0 = vaddvq_f64(vr0);
            if (le >= 1) { rx = vaddvq_f64(vrx); ry = vaddvq_f64(vry); rz = vaddvq_f64(vrz); }
            if (le >= 2) {
                rxx = vaddvq_f64(vrxx); rxy = vaddvq_f64(vrxy); rxz = vaddvq_f64(vrxz);
                ryy = vaddvq_f64(vryy); ryz = vaddvq_f64(vryz); rzz = vaddvq_f64(vrzz);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
            const __m256d v3 = _mm256_set1_pd(3.0);
            __m256d vr0 = _mm256_setzero_pd(), vrx = _mm256_setzero_pd(), vry = _mm256_setzero_pd(), vrz = _mm256_setzero_pd();
            __m256d vrxx = _mm256_setzero_pd(), vrxy = _mm256_setzero_pd(), vrxz = _mm256_setzero_pd();
            __m256d vryy = _mm256_setzero_pd(), vryz = _mm256_setzero_pd(), vrzz = _mm256_setzero_pd();
            for (; p + 4 <= p1; p += 4) {
                const __m256d qp = _mm256_loadu_pd(q_grp + p);
                const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(gx + p));
                const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(gy + p));
                const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(gz + p));
                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d ir = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(r2));
                const __m256d q1 = _mm256_mul_pd(qp, ir);
                vr0 = _mm256_add_pd(vr0, q1);
                if (le >= 1) {
                    const __m256d ir2 = _mm256_mul_pd(ir, ir);
                    const __m256d q3 = _mm256_mul_pd(q1, ir2);
                    vrx = _mm256_fnmadd_pd(dx, q3, vrx);
                    vry = _mm256_fnmadd_pd(dy, q3, vry);
                    vrz = _mm256_fnmadd_pd(dz, q3, vrz);
                    if (le >= 2) {
                        const __m256d q5 = _mm256_mul_pd(v3, _mm256_mul_pd(q3, ir2));
                        vrxx = _mm256_sub_pd(_mm256_fmadd_pd(_mm256_mul_pd(dx, dx), q5, vrxx), q3);
                        vrxy = _mm256_fmadd_pd(_mm256_mul_pd(dx, dy), q5, vrxy);
                        vrxz = _mm256_fmadd_pd(_mm256_mul_pd(dx, dz), q5, vrxz);
                        vryy = _mm256_sub_pd(_mm256_fmadd_pd(_mm256_mul_pd(dy, dy), q5, vryy), q3);
                        vryz = _mm256_fmadd_pd(_mm256_mul_pd(dy, dz), q5, vryz);
                        vrzz = _mm256_sub_pd(_mm256_fmadd_pd(_mm256_mul_pd(dz, dz), q5, vrzz), q3);
                    }
                }
            }
            double t4[4];
            _mm256_storeu_pd(t4, vr0); r0 = t4[0] + t4[1] + t4[2] + t4[3];
            if (le >= 1) {
                _mm256_storeu_pd(t4, vrx); rx = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vry); ry = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vrz); rz = t4[0] + t4[1] + t4[2] + t4[3];
            }
            if (le >= 2) {
                _mm256_storeu_pd(t4, vrxx); rxx = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vrxy); rxy = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vrxz); rxz = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vryy); ryy = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vryz); ryz = t4[0] + t4[1] + t4[2] + t4[3];
                _mm256_storeu_pd(t4, vrzz); rzz = t4[0] + t4[1] + t4[2] + t4[3];
            }
#endif
            for (; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
                const double q1 = qp * ir;
                r0 += q1;
                if (le >= 1) {
                    const double ir2 = ir * ir, q3 = q1 * ir2;
                    rx -= dx * q3; ry -= dy * q3; rz -= dz * q3;
                    if (le >= 2) {
                        const double q5 = 3.0 * q3 * ir2;
                        rxx += dx * dx * q5 - q3; rxy += dx * dy * q5; rxz += dx * dz * q5;
                        ryy += dy * dy * q5 - q3; ryz += dy * dz * q5; rzz += dz * dz * q5 - q3;
                    }
                }
            }
            rh[0] += asym_c0 * r0;
            if (le >= 1) { rh[1] += asym_c0 * rx; rh[2] += asym_c0 * ry; rh[3] += asym_c0 * rz; }
            if (le >= 2) {
                rh[4] += asym_c0 * rxx; rh[5] += asym_c0 * rxy; rh[6] += asym_c0 * rxz;
                rh[7] += asym_c0 * ryy; rh[8] += asym_c0 * ryz; rh[9] += asym_c0 * rzz;
            }
        } else if (all_asym && le <= 4) {
            solv_md_fock_grp_le4(le, nh, px, py, pz, asym_c0, gx, gy, gz, q_grp, p0, p1, rh);
        } else if (all_asym) {
            double bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
                double c = asym_c0 * ir * qp;
                bm[0] = c;
                for (int m = 1; m <= le; m++) {
                    c *= -(double)(2 * m - 1) * ir2;
                    bm[m] = c;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                for (int h = 0; h < nh; h++)
                    rh[h] += rv[h];
            }
        } else if (le <= 4) {
            double f[5], bm[5];
            for (int64_t p = p0; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                const double sfac = sqrt(al * inv_za) * qp;
                solv_boys_eval(btbl, le, t, f);
                double m2r = sfac;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m];
                    m2r *= -2.0 * rho;
                }
                solv_md_acc_le4(le, dx, dy, dz, bm, rh);
            }
        } else {
            double f[9], bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                const double sfac = sqrt(al * inv_za) * qp;
                solv_boys_eval(btbl, le, t, f);
                double m2r = sfac;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m];
                    m2r *= -2.0 * rho;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                for (int h = 0; h < nh; h++)
                    rh[h] += rv[h];
            }
        }
    }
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

/* Minimum exponent z for which an atom-centered Gaussian at R_a is asymptotic to every cavity point. */
static void solv_atom_zcut(const struct gdft_solv *s, const gdft_mol *m, double *zcut) {
    const int natm = m->natm;
    const int64_t np = s->np;
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z, *restrict gal = s->g_al;
    for (int a = 0; a < natm; a++) {
        const double *ra = m->env + m->atm[a * ATM_SLOTS + PTR_COORD];
        const double ax = ra[0], ay = ra[1], az = ra[2];
        double zc = 0.0;
        for (int64_t p = 0; p < np; p++) {
            const double dx = ax - gx[p], dy = ay - gy[p], dz = az - gz[p];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double al = gal[p];
            if (al * d2 <= _SOLV_ASYM_T) {
                zc = 1e300;
                break;
            }
            const double req = (_SOLV_ASYM_T * al) / (al * d2 - _SOLV_ASYM_T);
            if (req > zc)
                zc = req;
        }
        zcut[a] = zc;
    }
}

/* Evaluate asymptotic 1/R potential for an atom-collapsed Hermite vector dh_a (already scaled by 0.5*sqrt(pi/z)). */
static void solv_md_vpot_atom_asym(const struct gdft_solv *s, int le, double px, double py, double pz,
    const double *restrict dh, double *restrict v_grp) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z;
    const double tr2 = le >= 2 ? (dh[4] + dh[7] + dh[9]) : 0.0;
    const double c3x = le >= 3 ? (3.0 * dh[10] + dh[13] + dh[15]) : 0.0;
    const double c3y = le >= 3 ? (dh[11] + 3.0 * dh[16] + dh[18]) : 0.0;
    const double c3z = le >= 3 ? (dh[12] + dh[17] + 3.0 * dh[19]) : 0.0;
    const double c4_0 = le >= 4 ? (3.0 * (dh[20] + dh[30] + dh[34]) + dh[23] + dh[25] + dh[32]) : 0.0;
    const double c4_2[6] = {
        le >= 4 ? (6.0 * dh[20] + dh[23] + dh[25]) : 0.0,
        le >= 4 ? (dh[23] + 6.0 * dh[30] + dh[32]) : 0.0,
        le >= 4 ? (dh[25] + dh[32] + 6.0 * dh[34]) : 0.0,
        le >= 4 ? (3.0 * dh[21] + 3.0 * dh[26] + dh[28]) : 0.0,
        le >= 4 ? (3.0 * dh[22] + dh[27] + 3.0 * dh[29]) : 0.0,
        le >= 4 ? (dh[24] + 3.0 * dh[31] + 3.0 * dh[33]) : 0.0
    };
    const int64_t np = s->np;
    if (le <= 4) {
        for (int64_t p = 0; p < np; p++) {
            const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
            const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
            double bm[5];
            bm[0] = ir;
            bm[1] = -ir * ir2;
            bm[2] = -3.0 * bm[1] * ir2;
            bm[3] = -5.0 * bm[2] * ir2;
            bm[4] = -7.0 * bm[3] * ir2;
            v_grp[p] += solv_md_dot_le4(le, dx, dy, dz, dh, bm, tr2, c3x, c3y, c3z, c4_0, c4_2);
        }
    } else {
        double bm[9], rv[165];
        for (int64_t p = 0; p < np; p++) {
            const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
            const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
            double c = ir;
            bm[0] = c;
            for (int m = 1; m <= le; m++) {
                c *= -(double)(2 * m - 1) * ir2;
                bm[m] = c;
            }
            solv_md_r_build(le, dx, dy, dz, bm, rv);
            double acc = 0.0;
            for (int h = 0; h < nh; h++)
                acc += dh[h] * rv[h];
            v_grp[p] += acc;
        }
    }
}

/* Precompute asymptotic 1/R Hermite potential vector rh_a[0..nh-1] (without 0.5*sqrt(pi/z)) at atom center R_a. */
static void solv_md_fock_atom_asym(const struct gdft_solv *s, int le, double px, double py, double pz,
    const double *restrict q_grp, double *restrict rh) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z;
    const int64_t np = s->np;
    memset(rh, 0, (size_t)nh * sizeof(double));
    if (le <= 4) {
        for (int64_t p = 0; p < np; p++) {
            const double qp = q_grp[p];
            if (qp == 0.0)
                continue;
            const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
            const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
            double bm[5];
            bm[0] = qp * ir;
            bm[1] = -bm[0] * ir2;
            bm[2] = -3.0 * bm[1] * ir2;
            bm[3] = -5.0 * bm[2] * ir2;
            bm[4] = -7.0 * bm[3] * ir2;
            solv_md_acc_le4(le, dx, dy, dz, bm, rh);
        }
    } else {
        double bm[9], rv[165];
        for (int64_t p = 0; p < np; p++) {
            const double qp = q_grp[p];
            if (qp == 0.0)
                continue;
            const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
            const double ir = 1.0 / sqrt(dx * dx + dy * dy + dz * dz), ir2 = ir * ir;
            double c = qp * ir;
            bm[0] = c;
            for (int m = 1; m <= le; m++) {
                c *= -(double)(2 * m - 1) * ir2;
                bm[m] = c;
            }
            solv_md_r_build(le, dx, dy, dz, bm, rv);
            for (int h = 0; h < nh; h++)
                rh[h] += rv[h];
        }
    }
}

/* v_out[p] += scale * sum_{mu,nu} dpack[r] * <mu nu | g_p> using direct MD + SIMD + atom-collapsed asymptotic 1/R. */
/* Short-range (Boys - asym) correction for an on-atom primitive pair on non-asymptotic groups only. */
static void solv_md_vpot_prim_sr(const struct gdft_solv *s, int le, double z, double px, double py, double pz,
    const double *restrict dh, double *restrict v_grp) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict btbl = s->boys_tbl;
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z, *restrict gal = s->g_al;
    const double asym_c0 = 0.5 * sqrt(M_PI / z);
    const int64_t ngrp = s->ngrp;
    const double tr2 = le >= 2 ? (dh[4] + dh[7] + dh[9]) : 0.0;
    const double c3x = le >= 3 ? (3.0 * dh[10] + dh[13] + dh[15]) : 0.0;
    const double c3y = le >= 3 ? (dh[11] + 3.0 * dh[16] + dh[18]) : 0.0;
    const double c3z = le >= 3 ? (dh[12] + dh[17] + 3.0 * dh[19]) : 0.0;
    const double c4_0 = le >= 4 ? (3.0 * (dh[20] + dh[30] + dh[34]) + dh[23] + dh[25] + dh[32]) : 0.0;
    const double c4_2[6] = {
        le >= 4 ? (6.0 * dh[20] + dh[23] + dh[25]) : 0.0,
        le >= 4 ? (dh[23] + 6.0 * dh[30] + dh[32]) : 0.0,
        le >= 4 ? (dh[25] + dh[32] + 6.0 * dh[34]) : 0.0,
        le >= 4 ? (3.0 * dh[21] + 3.0 * dh[26] + dh[28]) : 0.0,
        le >= 4 ? (3.0 * dh[22] + dh[27] + 3.0 * dh[29]) : 0.0,
        le >= 4 ? (dh[24] + 3.0 * dh[31] + 3.0 * dh[33]) : 0.0
    };
    for (int64_t g = 0; g < ngrp; g++) {
        const int64_t p0 = s->g_off[g], p1 = s->g_off[g + 1];
        if (p0 >= p1) continue;
        const double dcx = px - s->g_ctr[3 * g + 0], dcy = py - s->g_ctr[3 * g + 1], dcz = pz - s->g_ctr[3 * g + 2];
        const double dist = sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - s->g_rad[g];
        const double al_min = s->g_min_al[g];
        if ((dist > 0.0) && ((z * al_min / (z + al_min)) * dist * dist > _SOLV_ASYM_T))
            continue;
        if (le <= 4) {
            double f[5], bm[5];
            for (int64_t p = p0; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                if (t > _SOLV_ASYM_T) continue;
                const double sfac = sqrt(al * inv_za);
                solv_boys_eval(btbl, le, t, f);
                const double ir = 1.0 / sqrt(r2), ir2 = ir * ir;
                double m2r = sfac, ac = asym_c0 * ir;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m] - ac;
                    m2r *= -2.0 * rho;
                    ac *= -(double)(2 * m + 1) * ir2;
                }
                v_grp[p] += solv_md_dot_le4(le, dx, dy, dz, dh, bm, tr2, c3x, c3y, c3z, c4_0, c4_2);
            }
        } else {
            double f[9], bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                if (t > _SOLV_ASYM_T) continue;
                const double sfac = sqrt(al * inv_za);
                solv_boys_eval(btbl, le, t, f);
                const double ir = 1.0 / sqrt(r2), ir2 = ir * ir;
                double m2r = sfac, ac = asym_c0 * ir;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m] - ac;
                    m2r *= -2.0 * rho;
                    ac *= -(double)(2 * m + 1) * ir2;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                double acc = 0.0;
                for (int h = 0; h < nh; h++)
                    acc += dh[h] * rv[h];
                v_grp[p] += acc;
            }
        }
    }
}

static void solv_md_fock_prim_sr(const struct gdft_solv *s, int le, double z, double px, double py, double pz,
    const double *restrict q_grp, const double *restrict g_qmax, double qij, double *restrict rh) {
    const int nh = _SOLV_H_OFF[le + 1];
    const double *restrict btbl = s->boys_tbl;
    const double *restrict gx = s->g_x, *restrict gy = s->g_y, *restrict gz = s->g_z, *restrict gal = s->g_al;
    const double asym_c0 = 0.5 * sqrt(M_PI / z);
    const int64_t ngrp = s->ngrp;
    for (int64_t g = 0; g < ngrp; g++) {
        const int64_t p0 = s->g_off[g], p1 = s->g_off[g + 1];
        if (p0 >= p1 || qij * g_qmax[g] < _SOLV_INC_TOL) continue;
        const double dcx = px - s->g_ctr[3 * g + 0], dcy = py - s->g_ctr[3 * g + 1], dcz = pz - s->g_ctr[3 * g + 2];
        const double dist = sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - s->g_rad[g];
        const double al_min = s->g_min_al[g];
        if ((dist > 0.0) && ((z * al_min / (z + al_min)) * dist * dist > _SOLV_ASYM_T))
            continue;
        if (le <= 4) {
            double f[5], bm[5];
            for (int64_t p = p0; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                if (t > _SOLV_ASYM_T) continue;
                const double sfac = sqrt(al * inv_za) * qp;
                solv_boys_eval(btbl, le, t, f);
                const double ir = 1.0 / sqrt(r2), ir2 = ir * ir;
                double m2r = sfac, ac = asym_c0 * ir * qp;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m] - ac;
                    m2r *= -2.0 * rho;
                    ac *= -(double)(2 * m + 1) * ir2;
                }
                solv_md_acc_le4(le, dx, dy, dz, bm, rh);
            }
        } else {
            double f[9], bm[9], rv[165];
            for (int64_t p = p0; p < p1; p++) {
                const double qp = q_grp[p];
                const double dx = px - gx[p], dy = py - gy[p], dz = pz - gz[p];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double al = gal[p], inv_za = 1.0 / (z + al);
                const double rho = z * al * inv_za, t = rho * r2;
                if (t > _SOLV_ASYM_T) continue;
                const double sfac = sqrt(al * inv_za) * qp;
                solv_boys_eval(btbl, le, t, f);
                const double ir = 1.0 / sqrt(r2), ir2 = ir * ir;
                double m2r = sfac, ac = asym_c0 * ir * qp;
                for (int m = 0; m <= le; m++) {
                    bm[m] = m2r * f[m] - ac;
                    m2r *= -2.0 * rho;
                    ac *= -(double)(2 * m + 1) * ir2;
                }
                solv_md_r_build(le, dx, dy, dz, bm, rv);
                for (int h = 0; h < nh; h++)
                    rh[h] += rv[h];
            }
        }
    }
}

static int solv_vpot_packed(const struct gdft_solv *s, const gdft_mol *m, const double *dpack, double scale, double *v_out) {
    GDFT_SPAN_FN("pcm");
    const int64_t np = s->np, npairs = s->npairs;
    const int natm = m->natm;
    if (s->rows == 0 || np == 0)
        return 0;
    const int nth = s->nthreads > 1 ? s->nthreads : 1;
    const size_t vp_stride = ((size_t)np + 7u) & ~(size_t)7u;
    const gdft_mark vm = gdft_arena_mark();
    double *vp_parts = gdft_take_zeros((size_t)nth * vp_stride * sizeof(double));
    const size_t natm_s = (size_t)(natm > 0 ? natm : 1);
    double *a_zcut = gdft_take(natm_s * sizeof(double));
    double *a_dh_parts = gdft_take_zeros((size_t)nth * natm_s * 165u * sizeof(double));
    int *a_le_parts = gdft_take_zeros((size_t)nth * natm_s * sizeof(int));
    if (!vp_parts || !a_zcut || !a_dh_parts || !a_le_parts)
        return gdft_arena_free(vm), -1;
    solv_atom_zcut(s, m, a_zcut);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("pcm");
        double *restrict mine = vp_parts + (size_t)gdft_tid() * vp_stride;
        double d_cart[15 * 15], d_tmp[15 * 15], d_sph[15 * 15], dh[165];
        double ex[5][5][9], ey[5][5][9], ez[5][5][9];
        int lxa[15], lya[15], lza[15], lxb[15], lyb[15], lzb[15];
#pragma omp for schedule(guided) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = s->p_sh0[pair], j = s->p_sh1[pair];
            const int64_t r0 = s->p_roff[pair], r1 = s->p_roff[pair + 1];
            const double *restrict dp = dpack + r0;
            double dmax = 0.0;
            for (int64_t r = 0; r < r1 - r0; r++) {
                const double av = fabs(dp[r]);
                if (av > dmax)
                    dmax = av;
            }
            if (dmax * s->p_q[pair] < _SOLV_INC_TOL)
                continue;
            const int *ba = m->bas + i * BAS_SLOTS, *bb = m->bas + j * BAS_SLOTS;
            const int la = ba[ANG_OF], lb = bb[ANG_OF];
            const int npri_a = ba[NPRIM_OF], nctr_a = ba[NCTR_OF];
            const int npri_b = bb[NPRIM_OF], nctr_b = bb[NCTR_OF];
            const int nfn_a = (int)(m->ao_offs[i + 1] - m->ao_offs[i]) / nctr_a;
            const int nfn_b = (int)(m->ao_offs[j + 1] - m->ao_offs[j]) / nctr_b;
            const int sph_a = (la >= 2) && (nfn_a == 2 * la + 1);
            const int sph_b = (lb >= 2) && (nfn_b == 2 * lb + 1);
            const int nca = _SOLV_CART_N[la], ncb = _SOLV_CART_N[lb], le = la + lb, nh = _SOLV_H_OFF[le + 1];
            const double *ra = m->env + m->atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double *rb = m->env + m->atm[bb[ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double rab2 = (ra[0] - rb[0]) * (ra[0] - rb[0]) + (ra[1] - rb[1]) * (ra[1] - rb[1]) + (ra[2] - rb[2]) * (ra[2] - rb[2]);
            const double *ea = m->env + ba[PTR_EXP], *ca = m->env + ba[PTR_COEFF];
            const double *eb = m->env + bb[PTR_EXP], *cb = m->env + bb[PTR_COEFF];
            const double nrm_ab = solv_l_norm(la) * solv_l_norm(lb) * scale;
            const int nj = nfn_b * nctr_b;
            solv_cart_lmn(la, lxa, lya, lza);
            solv_cart_lmn(lb, lxb, lyb, lzb);
            const int single_ctr = (nctr_a == 1 && nctr_b == 1);
            if (single_ctr) {
                for (int a = 0; a < nfn_a; a++) {
                    for (int b = 0; b < nfn_b; b++) {
                        if (i == j) {
                            const int hi = a >= b ? a : b, lo = a >= b ? b : a;
                            d_sph[a * nfn_b + b] = (a == b) ? dp[hi * (hi + 1) / 2 + lo] : 0.5 * dp[hi * (hi + 1) / 2 + lo];
                        } else {
                            d_sph[a * nfn_b + b] = dp[a * nj + b];
                        }
                    }
                }
                if (sph_b) {
                    for (int a = 0; a < nfn_a; a++)
                        solv_s2c_1d(lb, d_sph + a * nfn_b, d_tmp + a * ncb);
                } else {
                    memcpy(d_tmp, d_sph, (size_t)(nfn_a * ncb) * sizeof(double));
                }
                if (sph_a) {
                    for (int cb_i = 0; cb_i < ncb; cb_i++) {
                        double col_s[15], col_c[15];
                        for (int a = 0; a < nfn_a; a++)
                            col_s[a] = d_tmp[a * ncb + cb_i];
                        solv_s2c_1d(la, col_s, col_c);
                        for (int ca_i = 0; ca_i < nca; ca_i++)
                            d_cart[ca_i * ncb + cb_i] = col_c[ca_i];
                    }
                } else {
                    memcpy(d_cart, d_tmp, (size_t)(nca * ncb) * sizeof(double));
                }
            }
            for (int pa = 0; pa < npri_a; pa++) {
                const double aa = ea[pa];
                for (int pb = 0; pb < npri_b; pb++) {
                    const double ab = eb[pb], z = aa + ab, inv_z = 1.0 / z;
                    const double kab = exp(-aa * ab * inv_z * rab2);
                    if (kab < 1e-16)
                        continue;
                    double w_ctr = 1.0;
                    if (single_ctr) {
                        w_ctr = ca[pa] * cb[pb];
                        if (fabs(w_ctr) * kab * dmax < 1e-16)
                            continue;
                    } else {
                        memset(d_cart, 0, (size_t)(nca * ncb) * sizeof(double));
                        for (int ia_c = 0; ia_c < nctr_a; ia_c++) {
                            const double wca = ca[ia_c * npri_a + pa];
                            if (wca == 0.0)
                                continue;
                            for (int jb_c = 0; jb_c < nctr_b; jb_c++) {
                                const double w = wca * cb[jb_c * npri_b + pb];
                                if (w == 0.0)
                                    continue;
                                for (int a = 0; a < nfn_a; a++) {
                                    const int ao_a = ia_c * nfn_a + a;
                                    for (int b = 0; b < nfn_b; b++) {
                                        const int ao_b = jb_c * nfn_b + b;
                                        double dv;
                                        if (i == j) {
                                            const int hi = ao_a >= ao_b ? ao_a : ao_b, lo = ao_a >= ao_b ? ao_b : ao_a;
                                            dv = (ao_a == ao_b) ? dp[hi * (hi + 1) / 2 + lo] : 0.5 * dp[hi * (hi + 1) / 2 + lo];
                                        } else {
                                            dv = dp[ao_a * nj + ao_b];
                                        }
                                        d_sph[a * nfn_b + b] = w * dv;
                                    }
                                }
                                if (sph_b) {
                                    for (int a = 0; a < nfn_a; a++)
                                        solv_s2c_1d(lb, d_sph + a * nfn_b, d_tmp + a * ncb);
                                } else {
                                    memcpy(d_tmp, d_sph, (size_t)(nfn_a * ncb) * sizeof(double));
                                }
                                if (sph_a) {
                                    for (int cb_i = 0; cb_i < ncb; cb_i++) {
                                        double col_s[15], col_c[15];
                                        for (int a = 0; a < nfn_a; a++)
                                            col_s[a] = d_tmp[a * ncb + cb_i];
                                        solv_s2c_1d(la, col_s, col_c);
                                        for (int ca_i = 0; ca_i < nca; ca_i++)
                                            d_cart[ca_i * ncb + cb_i] += col_c[ca_i];
                                    }
                                } else {
                                    for (int k = 0; k < nca * ncb; k++)
                                        d_cart[k] += d_tmp[k];
                                }
                            }
                        }
                    }
                    const double px = (aa * ra[0] + ab * rb[0]) * inv_z;
                    const double py = (aa * ra[1] + ab * rb[1]) * inv_z;
                    const double pz = (aa * ra[2] + ab * rb[2]) * inv_z;
                    solv_md_e1d(la, lb, px - ra[0], px - rb[0], 0.5 * inv_z, ex);
                    solv_md_e1d(la, lb, py - ra[1], py - rb[1], 0.5 * inv_z, ey);
                    solv_md_e1d(la, lb, pz - ra[2], pz - rb[2], 0.5 * inv_z, ez);
                    memset(dh, 0, (size_t)nh * sizeof(double));
                    const double pfac = (2.0 * M_PI * inv_z) * kab * nrm_ab * w_ctr;
                    for (int ca_i = 0; ca_i < nca; ca_i++) {
                        const int ax = lxa[ca_i], ay = lya[ca_i], az = lza[ca_i];
                        for (int cb_i = 0; cb_i < ncb; cb_i++) {
                            const double val = pfac * d_cart[ca_i * ncb + cb_i];
                            if (val == 0.0)
                                continue;
                            const int bx = lxb[cb_i], by = lyb[cb_i], bz = lzb[cb_i];
                            for (int t = 0; t <= ax + bx; t++) {
                                const double vt = val * ex[ax][bx][t];
                                for (int u = 0; u <= ay + by; u++) {
                                    const double vtu = vt * ey[ay][by][u];
                                    for (int v = 0; v <= az + bz; v++)
                                        dh[solv_h_idx(t, u, v)] += vtu * ez[az][bz][v];
                                }
                            }
                        }
                    }
                    double dh_max = 0.0;
                    for (int h = 0; h < nh; h++) {
                        const double av = fabs(dh[h]);
                        if (av > dh_max)
                            dh_max = av;
                    }
                    if (dh_max < 1e-16)
                        continue;
                    const int at_a = ba[ATOM_OF], at_b = bb[ATOM_OF];
                    if (at_a == at_b) {
                        const double sc = 0.5 * sqrt(M_PI / z);
                        double *restrict ad = a_dh_parts + ((size_t)gdft_tid() * natm_s + (size_t)at_a) * 165u;
                        for (int h = 0; h < nh; h++)
                            ad[h] += sc * dh[h];
                        int *al = a_le_parts + (size_t)gdft_tid() * natm_s + (size_t)at_a;
                        if (le + 1 > *al)
                            *al = le + 1;
                        if (z <= a_zcut[at_a])
                            solv_md_vpot_prim_sr(s, le, z, px, py, pz, dh, mine);
                    } else {
                        solv_md_vpot_prim(s, le, z, px, py, pz, dh, mine);
                    }
                }
            }
        }
    }
#pragma omp parallel num_threads(nth)
    {
        double *restrict mine = vp_parts + (size_t)gdft_tid() * vp_stride;
        double dh_sum[165];
#pragma omp for schedule(static) nowait
        for (int a = 0; a < natm; a++) {
            int max_le1 = 0;
            for (int t = 0; t < nth; t++) {
                const int l1 = a_le_parts[(size_t)t * (size_t)natm + (size_t)a];
                if (l1 > max_le1)
                    max_le1 = l1;
            }
            if (max_le1 == 0)
                continue;
            const int le = max_le1 - 1, nh = _SOLV_H_OFF[le + 1];
            memset(dh_sum, 0, (size_t)nh * sizeof(double));
            for (int t = 0; t < nth; t++) {
                const double *restrict src_d = a_dh_parts + ((size_t)t * (size_t)natm + (size_t)a) * 165u;
                for (int h = 0; h < nh; h++)
                    dh_sum[h] += src_d[h];
            }
            const double *ra = m->env + m->atm[a * ATM_SLOTS + PTR_COORD];
            solv_md_vpot_atom_asym(s, le, ra[0], ra[1], ra[2], dh_sum, mine);
        }

    }
    const int64_t *restrict gidx = s->g_idx;
    for (int t = 0; t < nth; t++) {
        const double *restrict src = vp_parts + (size_t)t * vp_stride;
        for (int64_t p = 0; p < np; p++)
            v_out[gidx[p]] += src[p];
    }
    gdft_arena_free(vm);
    return 0;
}

static int solv_vpot(const struct gdft_solv *s, const gdft_mol *m, const double *dens, double scale, double *v_out) {
    if (s->rows == 0 || s->np == 0)
        return 0;
    solv_pack_dens(s, dens, s->d_pack);
    return solv_vpot_packed(s, m, s->d_pack, scale, v_out);
}

/* fpack[r] = beta_f * fpack[r] + scale * sum_p chg[p] * <mu nu | g_p> using direct MD + SIMD + asymptotic 1/R. */
static int solv_fock_packed(const struct gdft_solv *s, const gdft_mol *m, const double *chg, double scale,
    double beta_f, double *fpack) {
    GDFT_SPAN_FN("pcm");
    const int64_t np = s->np, npairs = s->npairs, ngrp = s->ngrp;
    if (s->rows == 0 || np == 0)
        return 0;
    const gdft_mark fm = gdft_arena_mark();
    double *q_grp = gdft_take((size_t)np * sizeof(double));
    double *g_qmax = gdft_take((size_t)(ngrp > 0 ? ngrp : 1) * sizeof(double));
    if (!q_grp || !g_qmax)
        return gdft_arena_free(fm), -1;
    double qmax_all = 0.0;
    for (int64_t g = 0; g < ngrp; g++) {
        double gm = 0.0;
        for (int64_t p = s->g_off[g]; p < s->g_off[g + 1]; p++) {
            const double q = scale * chg[s->g_idx[p]];
            q_grp[p] = q;
            const double aq = fabs(q);
            if (aq > gm)
                gm = aq;
        }
        g_qmax[g] = gm;
        if (gm > qmax_all)
            qmax_all = gm;
    }
    const int natm = m->natm;
    const int nth = s->nthreads > 1 ? s->nthreads : 1;
    (void)nth;
    const size_t natm_s = (size_t)(natm > 0 ? natm : 1);
    double *a_zcut = gdft_take(natm_s * sizeof(double));
    int *a_lmax = gdft_take_zeros(natm_s * sizeof(int));
    double *a_rh = gdft_take_zeros(natm_s * 165u * sizeof(double));
    if (!a_zcut || !a_lmax || !a_rh)
        return gdft_arena_free(fm), -1;
    solv_atom_zcut(s, m, a_zcut);
    for (int sh = 0; sh < m->nbas; sh++) {
        const int a = m->bas[sh * BAS_SLOTS + ATOM_OF];
        const int l = m->bas[sh * BAS_SLOTS + ANG_OF];
        if (2 * l + 1 > a_lmax[a])
            a_lmax[a] = 2 * l + 1;
    }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int a = 0; a < natm; a++) {
        if (a_lmax[a] > 0) {
            const double *ra = m->env + m->atm[a * ATM_SLOTS + PTR_COORD];
            solv_md_fock_atom_asym(s, a_lmax[a] - 1, ra[0], ra[1], ra[2], q_grp, a_rh + (size_t)a * 165u);
        }
    }
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("pcm");
        double f_cart[15 * 15], f_tmp[15 * 15], f_sph[15 * 15], rh[165];
        double ex[5][5][9], ey[5][5][9], ez[5][5][9];
        int lxa[15], lya[15], lza[15], lxb[15], lyb[15], lzb[15];
#pragma omp for schedule(guided) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t i = s->p_sh0[pair], j = s->p_sh1[pair];
            const int64_t r0 = s->p_roff[pair], r1 = s->p_roff[pair + 1];
            double *restrict fp = fpack + r0;
            if (beta_f == 0.0)
                memset(fp, 0, (size_t)(r1 - r0) * sizeof(double));
            else if (beta_f != 1.0)
                for (int64_t r = 0; r < r1 - r0; r++)
                    fp[r] *= beta_f;
            if (qmax_all * s->p_q[pair] < _SOLV_INC_TOL)
                continue;
            const int *ba = m->bas + i * BAS_SLOTS, *bb = m->bas + j * BAS_SLOTS;
            const int la = ba[ANG_OF], lb = bb[ANG_OF];
            const int npri_a = ba[NPRIM_OF], nctr_a = ba[NCTR_OF];
            const int npri_b = bb[NPRIM_OF], nctr_b = bb[NCTR_OF];
            const int nfn_a = (int)(m->ao_offs[i + 1] - m->ao_offs[i]) / nctr_a;
            const int nfn_b = (int)(m->ao_offs[j + 1] - m->ao_offs[j]) / nctr_b;
            const int sph_a = (la >= 2) && (nfn_a == 2 * la + 1);
            const int sph_b = (lb >= 2) && (nfn_b == 2 * lb + 1);
            const int nca = _SOLV_CART_N[la], ncb = _SOLV_CART_N[lb], le = la + lb;
            const double *ra = m->env + m->atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double *rb = m->env + m->atm[bb[ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double rab2 = (ra[0] - rb[0]) * (ra[0] - rb[0]) + (ra[1] - rb[1]) * (ra[1] - rb[1]) + (ra[2] - rb[2]) * (ra[2] - rb[2]);
            const double *ea = m->env + ba[PTR_EXP], *ca = m->env + ba[PTR_COEFF];
            const double *eb = m->env + bb[PTR_EXP], *cb = m->env + bb[PTR_COEFF];
            const double nrm_ab = solv_l_norm(la) * solv_l_norm(lb);
            const int nj = nfn_b * nctr_b;
            const int single_ctr = (nctr_a == 1 && nctr_b == 1);
            solv_cart_lmn(la, lxa, lya, lza);
            solv_cart_lmn(lb, lxb, lyb, lzb);
            if (single_ctr)
                memset(f_cart, 0, (size_t)(nca * ncb) * sizeof(double));
            for (int pa = 0; pa < npri_a; pa++) {
                const double aa = ea[pa];
                for (int pb = 0; pb < npri_b; pb++) {
                    const double ab = eb[pb], z = aa + ab, inv_z = 1.0 / z;
                    const double kab = exp(-aa * ab * inv_z * rab2);
                    if (kab < 1e-16)
                        continue;
                    if (single_ctr && fabs(ca[pa] * cb[pb]) * kab * qmax_all < 1e-16)
                        continue;
                    const double px = (aa * ra[0] + ab * rb[0]) * inv_z;
                    const double py = (aa * ra[1] + ab * rb[1]) * inv_z;
                    const double pz = (aa * ra[2] + ab * rb[2]) * inv_z;
                    const int at_a = ba[ATOM_OF], at_b = bb[ATOM_OF];
                    if (at_a == at_b) {
                        const double sc = 0.5 * sqrt(M_PI / z);
                        const int nh = _SOLV_H_OFF[le + 1];
                        const double *restrict ar = a_rh + (size_t)at_a * 165u;
                        for (int h = 0; h < nh; h++)
                            rh[h] = sc * ar[h];
                        if (z <= a_zcut[at_a])
                            solv_md_fock_prim_sr(s, le, z, px, py, pz, q_grp, g_qmax, s->p_q[pair], rh);
                    } else {
                        solv_md_fock_prim(s, le, z, px, py, pz, q_grp, g_qmax, s->p_q[pair], rh);
                    }
                    solv_md_e1d(la, lb, px - ra[0], px - rb[0], 0.5 * inv_z, ex);
                    solv_md_e1d(la, lb, py - ra[1], py - rb[1], 0.5 * inv_z, ey);
                    solv_md_e1d(la, lb, pz - ra[2], pz - rb[2], 0.5 * inv_z, ez);
                    const double pfac = (2.0 * M_PI * inv_z) * kab * nrm_ab * (single_ctr ? (ca[pa] * cb[pb]) : 1.0);
                    for (int ca_i = 0; ca_i < nca; ca_i++) {
                        const int ax = lxa[ca_i], ay = lya[ca_i], az = lza[ca_i];
                        for (int cb_i = 0; cb_i < ncb; cb_i++) {
                            const int bx = lxb[cb_i], by = lyb[cb_i], bz = lzb[cb_i];
                            double sum = 0.0;
                            for (int t = 0; t <= ax + bx; t++) {
                                const double et = ex[ax][bx][t];
                                for (int u = 0; u <= ay + by; u++) {
                                    const double etu = et * ey[ay][by][u];
                                    for (int v = 0; v <= az + bz; v++)
                                        sum += etu * ez[az][bz][v] * rh[solv_h_idx(t, u, v)];
                                }
                            }
                            if (single_ctr)
                                f_cart[ca_i * ncb + cb_i] += pfac * sum;
                            else
                                f_cart[ca_i * ncb + cb_i] = pfac * sum;
                        }
                    }
                    if (!single_ctr) {
                        if (sph_b) {
                            for (int ca_i = 0; ca_i < nca; ca_i++)
                                solv_c2s_1d(lb, f_cart + ca_i * ncb, f_tmp + ca_i * nfn_b);
                        } else {
                            memcpy(f_tmp, f_cart, (size_t)(nca * nfn_b) * sizeof(double));
                        }
                        if (sph_a) {
                            for (int b = 0; b < nfn_b; b++) {
                                double col_c[15], col_s[15];
                                for (int ca_i = 0; ca_i < nca; ca_i++)
                                    col_c[ca_i] = f_tmp[ca_i * nfn_b + b];
                                solv_c2s_1d(la, col_c, col_s);
                                for (int a = 0; a < nfn_a; a++)
                                    f_sph[a * nfn_b + b] = col_s[a];
                            }
                        } else {
                            memcpy(f_sph, f_tmp, (size_t)(nfn_a * nfn_b) * sizeof(double));
                        }
                        for (int ia_c = 0; ia_c < nctr_a; ia_c++) {
                            const double wca = ca[ia_c * npri_a + pa];
                            if (wca == 0.0)
                                continue;
                            for (int jb_c = 0; jb_c < nctr_b; jb_c++) {
                                const double w = wca * cb[jb_c * npri_b + pb];
                                if (w == 0.0)
                                    continue;
                                if (i == j) {
                                    for (int a = 0; a < nfn_a; a++) {
                                        const int ao_a = ia_c * nfn_a + a;
                                        for (int b = 0; b < nfn_b; b++) {
                                            const int ao_b = jb_c * nfn_b + b;
                                            if (ao_a >= ao_b)
                                                fp[ao_a * (ao_a + 1) / 2 + ao_b] += w * f_sph[a * nfn_b + b];
                                        }
                                    }
                                } else {
                                    for (int a = 0; a < nfn_a; a++) {
                                        const int ao_a = ia_c * nfn_a + a;
                                        for (int b = 0; b < nfn_b; b++) {
                                            const int ao_b = jb_c * nfn_b + b;
                                            fp[ao_a * nj + ao_b] += w * f_sph[a * nfn_b + b];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (single_ctr) {
                if (sph_b) {
                    for (int ca_i = 0; ca_i < nca; ca_i++)
                        solv_c2s_1d(lb, f_cart + ca_i * ncb, f_tmp + ca_i * nfn_b);
                } else {
                    memcpy(f_tmp, f_cart, (size_t)(nca * nfn_b) * sizeof(double));
                }
                if (sph_a) {
                    for (int b = 0; b < nfn_b; b++) {
                        double col_c[15], col_s[15];
                        for (int ca_i = 0; ca_i < nca; ca_i++)
                            col_c[ca_i] = f_tmp[ca_i * nfn_b + b];
                        solv_c2s_1d(la, col_c, col_s);
                        for (int a = 0; a < nfn_a; a++)
                            f_sph[a * nfn_b + b] = col_s[a];
                    }
                } else {
                    memcpy(f_sph, f_tmp, (size_t)(nfn_a * nfn_b) * sizeof(double));
                }
                if (i == j) {
                    for (int a = 0; a < nfn_a; a++)
                        for (int b = 0; b <= a; b++)
                            fp[a * (a + 1) / 2 + b] += f_sph[a * nfn_b + b];
                } else {
                    for (int a = 0; a < nfn_a; a++)
                        for (int b = 0; b < nfn_b; b++)
                            fp[a * nj + b] += f_sph[a * nfn_b + b];
                }
            }
        }
    }
    gdft_arena_free(fm);
    return 0;
}

static int solv_fock_mat(const struct gdft_solv *s, const gdft_mol *m, const double *chg, double scale, double beta,
    double *mat_out) {
    if (s->rows == 0 || s->np == 0) {
        if (beta == 0.0)
            memset(mat_out, 0, (size_t)(s->n * s->n) * sizeof(double));
        else if (beta != 1.0)
            for (int64_t e = 0; e < s->n * s->n; e++)
                mat_out[e] *= beta;
        return 0;
    }
    if (solv_fock_packed(s, m, chg, scale, 0.0, s->f_pack))
        return -1;
    solv_scatter_sym(s, s->f_pack, beta, mat_out);
    return 0;
}

/* Build shell-pair Schwarz bounds, screened packed pair tables, Boys table, and cavity-atom SoA point groups. */
static int solv_init_integrals(struct gdft_solv *s, const gdft_mol *m) {
    const int64_t nbas = m->nbas, np = s->np;
    const int64_t max_pairs = nbas * (nbas + 1) / 2;
    s->schwarz = malloc((size_t)(nbas * nbas) * sizeof(double));
    s->q_gp = malloc((size_t)np * sizeof(double));
    s->boys_tbl = malloc((size_t)(_SOLV_BOYS_NTBL + 1) * _SOLV_BOYS_STRIDE * sizeof(double));
    if (!s->schwarz || !s->q_gp || !s->boys_tbl)
        return -1;
    solv_boys_init(s->boys_tbl);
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
    int64_t max_own = 0;
    for (int64_t p = 0; p < np; p++) {
        const double alpha = s->expn[p] * s->expn[p];
        const double qg = pow(2.0 * alpha / M_PI, 0.25);
        s->q_gp[p] = qg;
        if (qg > q_gp_max)
            q_gp_max = qg;
        if (s->own && s->own[p] > max_own)
            max_own = s->own[p];
    }
    const int64_t ngrp = np > 0 ? (max_own + 1) : 0;
    s->ngrp = ngrp;
    s->g_off = calloc((size_t)(ngrp + 1), sizeof(int64_t));
    s->g_idx = malloc((size_t)(np > 0 ? np : 1) * sizeof(int64_t));
    s->g_x = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    s->g_y = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    s->g_z = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    s->g_al = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    s->g_ctr = calloc((size_t)(ngrp > 0 ? 3 * ngrp : 3), sizeof(double));
    s->g_rad = calloc((size_t)(ngrp > 0 ? ngrp : 1), sizeof(double));
    s->g_min_al = malloc((size_t)(ngrp > 0 ? ngrp : 1) * sizeof(double));
    if (!s->g_off || !s->g_idx || !s->g_x || !s->g_y || !s->g_z || !s->g_al || !s->g_ctr || !s->g_rad || !s->g_min_al)
        return -1;
    for (int64_t p = 0; p < np; p++)
        s->g_off[s->own[p] + 1]++;
    for (int64_t g = 0; g < ngrp; g++)
        s->g_off[g + 1] += s->g_off[g];
    const gdft_mark gm = gdft_arena_mark();
    int64_t *cur = gdft_take((size_t)(ngrp > 0 ? ngrp : 1) * sizeof(int64_t));
    if (!cur)
        return gdft_arena_free(gm), -1;
    memcpy(cur, s->g_off, (size_t)ngrp * sizeof(int64_t));
    for (int64_t p = 0; p < np; p++) {
        const int64_t g = s->own[p];
        const int64_t dst = cur[g]++;
        s->g_idx[dst] = p;
        s->g_x[dst] = s->pts[3 * p + 0];
        s->g_y[dst] = s->pts[3 * p + 1];
        s->g_z[dst] = s->pts[3 * p + 2];
        s->g_al[dst] = s->expn[p] * s->expn[p];
    }
    gdft_arena_free(gm);
    for (int64_t g = 0; g < ngrp; g++) {
        const int64_t p0 = s->g_off[g], p1 = s->g_off[g + 1];
        if (p0 >= p1) {
            s->g_min_al[g] = 1.0;
            continue;
        }
        double cx = 0.0, cy = 0.0, cz = 0.0, amin = s->g_al[p0];
        for (int64_t p = p0; p < p1; p++) {
            cx += s->g_x[p];
            cy += s->g_y[p];
            cz += s->g_z[p];
            if (s->g_al[p] < amin)
                amin = s->g_al[p];
        }
        const double inv_n = 1.0 / (double)(p1 - p0);
        cx *= inv_n; cy *= inv_n; cz *= inv_n;
        double rmax2 = 0.0;
        for (int64_t p = p0; p < p1; p++) {
            const double dx = s->g_x[p] - cx, dy = s->g_y[p] - cy, dz = s->g_z[p] - cz;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rmax2)
                rmax2 = r2;
        }
        s->g_ctr[3 * g + 0] = cx;
        s->g_ctr[3 * g + 1] = cy;
        s->g_ctr[3 * g + 2] = cz;
        s->g_rad[g] = sqrt(rmax2);
        s->g_min_al[g] = amin;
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
    s->d_prev = malloc(r_alloc * sizeof(double));
    s->f_prev = malloc(r_alloc * sizeof(double));
    s->v_elec_prev = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    s->q_prev = malloc((size_t)(np > 0 ? np : 1) * sizeof(double));
    if (!s->p_sh0 || !s->p_sh1 || !s->p_roff || !s->p_q || !s->p_ao0 || !s->p_ao1 || !s->p_off
        || !s->d_pack || !s->f_pack || !s->d_prev || !s->f_prev || !s->v_elec_prev || !s->q_prev)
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
        if (z < 1 || z > _SOLV_MAX_Z) {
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

    s->block = np < _SOLV_DERIV_BLK ? np : _SOLV_DERIV_BLK;
    if (s->block < 1)
        s->block = 1;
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

    s->dd_ao = NULL;
    return 0;
}

/* Precompute squared radial cutoff per shell for spatial bounding-box block screening. */
static void dd_shell_radii(const gdft_mol *m, double *sh_rad2) {
    for (int sh = 0; sh < m->nbas; sh++) {
        double amin = 1e30;
        const int64_t p0 = m->xc_basis.prim0[sh], np = m->xc_basis.nprim[sh];
        for (int64_t k = 0; k < np; k++) {
            const double a = m->xc_basis.expn[p0 + k];
            if (a > 0.0 && a < amin)
                amin = a;
        }
        if (amin > 1e20)
            amin = 1.0;
        const double rcut = sqrt(36.0 / (amin > 1e-6 ? amin : 1e-6)) + 1.5 * (double)m->xc_basis.lmom[sh];
        sh_rad2[sh] = rcut * rcut;
    }
}

/* Screen shells overlapping the axis-aligned bounding box of SoA block pts_b (3, nb). */
static int64_t dd_screen_block(const gdft_mol *m, const double *sh_rad2, const double *pts_b, int64_t nb,
    int64_t *act_sh, int64_t *act_ao, int64_t *nact_sh_out) {
    double bx0 = pts_b[0], bx1 = pts_b[0];
    double by0 = pts_b[nb], by1 = pts_b[nb];
    double bz0 = pts_b[2 * nb], bz1 = pts_b[2 * nb];
    for (int64_t p = 1; p < nb; p++) {
        const double px = pts_b[p], py = pts_b[nb + p], pz = pts_b[2 * nb + p];
        if (px < bx0) bx0 = px;
        if (px > bx1) bx1 = px;
        if (py < by0) by0 = py;
        if (py > by1) by1 = py;
        if (pz < bz0) bz0 = pz;
        if (pz > bz1) bz1 = pz;
    }
    int64_t nact_sh = 0, nact = 0;
    for (int sh = 0; sh < m->nbas; sh++) {
        const double cx = m->xc_basis.ctrs[3 * sh + 0];
        const double cy = m->xc_basis.ctrs[3 * sh + 1];
        const double cz = m->xc_basis.ctrs[3 * sh + 2];
        const double dx = (cx < bx0) ? (bx0 - cx) : (cx > bx1 ? cx - bx1 : 0.0);
        const double dy = (cy < by0) ? (by0 - cy) : (cy > by1 ? cy - by1 : 0.0);
        const double dz = (cz < bz0) ? (bz0 - cz) : (cz > bz1 ? cz - bz1 : 0.0);
        if (dx * dx + dy * dy + dz * dz <= sh_rad2[sh]) {
            act_sh[nact_sh++] = sh;
            const int64_t f0 = m->xc_basis.fn0[sh], nf = m->xc_basis.nfn[sh];
            for (int64_t f = 0; f < nf; f++)
                act_ao[nact++] = f0 + f;
        }
    }
    *nact_sh_out = nact_sh;
    return nact;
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

    const int prev_thr = (s->bl->get_threads && s->bl->set_threads && s->nthreads > 1) ? s->bl->get_threads() : 0;
    if (prev_thr > 0 && s->bl->set_threads)
        s->bl->set_threads(s->nthreads);

    /* Surface electrostatic potential at exposed points: V = V_nuc - V_elec. */
    (void)tmp;
    if (with_nuc)
        memcpy(s->volt, s->vnuc, (size_t)np * sizeof(double));
    else
        memset(s->volt, 0, (size_t)np * sizeof(double));
    if (solv_vpot(s, m, dens, -1.0, s->volt)) {
        if (prev_thr > 0 && s->bl->set_threads)
            s->bl->set_threads(prev_thr);
        gdft_arena_free(dm);
        return -1;
    }

    /* Project exposed potential onto spherical harmonics: Phi_{j,lm} = -sum_n w_n u_j(n) Y_{lm}(s_n) V_{j,n}. */
    for (int64_t p = 0; p < np; p++) {
        const int64_t j = s->own[p], k = s->dd_gidx[p];
        const double wuv = -s->dd.wts_1sph[k] * s->dd.ui[j * ngrid + k] * s->volt[p];
        double *phij = phi + j * nlm;
        for (int a = 0; a < nlm; a++)
            phij[a] += wuv * s->dd.ylm_1sph[(size_t)a * (size_t)ngrid + (size_t)k];
    }

    /* Solve L X = Phi (with ddPCM A_diele^{-1} A_inf pre-operator when is_ddpcm != 0). */
    int status = 0;
    if (s->is_ddpcm)
        status = gdft_ddpcm_apply_A_ratio(&s->dd, eps_use, phi, phi_eff, 0, 1e-11, 100, NULL);
    else
        memcpy(phi_eff, phi, (size_t)ndim * sizeof(double));
    if (!status)
        status = gdft_ddcosmo_solve(&s->dd, phi_eff, X, 0, 1e-11, 100, NULL);

    /* Evaluate solute multipole Psi and first Fock matrix V1 using O(N) shell-block screening. */
    if (!status) {
        if (with_nuc) {
            const double s4pi = sqrt(4.0 * M_PI);
            for (int64_t a = 0; a < natm; a++)
                psi[a * nlm] = s4pi * s->chg[a] / s->dd.rad[a];
        }
        const int64_t bmax = ng < 256 ? ng : 256;
        double *sh_rad2 = gdft_take((size_t)m->nbas * sizeof(double));
        int64_t *act_sh = gdft_take((size_t)m->nbas * sizeof(int64_t));
        int64_t *act_ao = gdft_take((size_t)n * sizeof(int64_t));
        double *pts_b = gdft_take((size_t)(3 * bmax) * sizeof(double));
        double *ao_blk = gdft_take((size_t)(n * bmax) * sizeof(double));
        double *dao_d = gdft_take((size_t)(n * bmax) * sizeof(double));
        double *wao = gdft_take((size_t)(n * bmax) * sizeof(double));
        double *d_sub = gdft_take((size_t)(n * n) * sizeof(double));
        double *v_sub = gdft_take((size_t)(n * n) * sizeof(double));
        if (!sh_rad2 || !act_sh || !act_ao || !pts_b || !ao_blk || !dao_d || !wao || !d_sub || !v_sub) {
            status = -1;
        } else {
            dd_shell_radii(m, sh_rad2);
            for (int64_t g0 = 0; g0 < ng; g0 += bmax) {
                const int64_t nb = ng - g0 < bmax ? ng - g0 : bmax;
                memcpy(pts_b + 0 * nb, s->dd_gpts + 0 * ng + g0, (size_t)nb * sizeof(double));
                memcpy(pts_b + 1 * nb, s->dd_gpts + 1 * ng + g0, (size_t)nb * sizeof(double));
                memcpy(pts_b + 2 * nb, s->dd_gpts + 2 * ng + g0, (size_t)nb * sizeof(double));
                int64_t nact_sh = 0;
                const int64_t na = dd_screen_block(m, sh_rad2, pts_b, nb, act_sh, act_ao, &nact_sh);
                if (na <= 0)
                    continue;
                status = gdft_xc_bas_eval(&m->xc_basis, pts_b, nb, 64, 0, act_sh, nact_sh, na, s->nthreads, ao_blk);
                if (status)
                    break;
                for (int64_t i = 0; i < na; i++) {
                    const double *drow = dens + act_ao[i] * n;
                    double *srow = d_sub + i * na;
                    for (int64_t j = 0; j < na; j++)
                        srow[j] = drow[act_ao[j]];
                }
                s->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, na, 1.0, d_sub, na, ao_blk, nb, 0.0, dao_d, nb);
                for (int64_t p = 0; p < nb; p++) {
                    const int64_t gp = g0 + p;
                    const int64_t a = s->dd_gown[gp];
                    const double wp = s->dd_gwts[gp];
                    double rho = 0.0;
                    for (int64_t mu = 0; mu < na; mu++)
                        rho += ao_blk[mu * nb + p] * dao_d[mu * nb + p];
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
                    for (int64_t mu = 0; mu < na; mu++)
                        wao[mu * nb + p] = weta * ao_blk[mu * nb + p];
                }
                s->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, nb, -1.0, ao_blk, nb, wao, nb, 0.0, v_sub, na);
                for (int64_t i = 0; i < na; i++) {
                    double *vrow = v1 + act_ao[i] * n;
                    const double *srow = v_sub + i * na;
                    for (int64_t j = 0; j < na; j++)
                        vrow[act_ao[j]] += srow[j];
                }
            }
        }
    }

    /* Solve adjoint L^T S = Psi (and apply A_ratio^T for ddPCM). */
    if (!status)
        status = gdft_ddcosmo_solve(&s->dd, psi, S, 1, 1e-11, 100, NULL);
    if (!status) {
        if (s->is_ddpcm)
            status = gdft_ddpcm_apply_A_ratio(&s->dd, eps_use, S, S_eff, 1, 1e-11, 100, NULL);
        else
            memcpy(S_eff, S, (size_t)ndim * sizeof(double));
    }

    /* Effective surface weights xi_p and second Fock matrix V2 = +sum_p xi_p * (mu nu | r_p). */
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

    if (prev_thr > 0 && s->bl->set_threads)
        s->bl->set_threads(prev_thr);
    gdft_arena_free(dm);
    return status ? -1 : 0;
}

static int ints_grad(const struct gdft_solv *s, const gdft_mol *m, const double *dens, const double *chg, double *grad);

static int dd_grad(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *grad) {
    const int64_t n = s->n, np = s->np, natm = s->natm, ng = s->dd_ng;
    const int nlm = s->dd.nlm, ngrid = s->dd.ngrid;
    const double half_f = 0.5 * s->scl;

    /* Cavity coupling derivative -0.5 * f(eps) * S^T (dL/dR) X in O(N) time. */
    gdft_ddcosmo_grad_L(&s->dd, s->dd_S, s->dd_X, half_f, grad);

    /* Surface potential derivative +0.5 * f(eps) * S . dPhi/dR. */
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

    /* Solute multipole derivative +0.5 * f(eps) * dPsi/dR . X with O(N) shell-block screening. */
    const int64_t bmax = ng < 256 ? ng : 256;
    double *sh_rad2 = gdft_take((size_t)m->nbas * sizeof(double));
    int64_t *act_sh = gdft_take((size_t)m->nbas * sizeof(int64_t));
    int64_t *act_ao = gdft_take((size_t)n * sizeof(int64_t));
    double *becke_vals = gdft_take_zeros((size_t)bmax * sizeof(double));
    double *becke_dw = gdft_take((size_t)(3 * natm * bmax) * sizeof(double));
    double *ao_d1 = gdft_take((size_t)(4 * n * bmax) * sizeof(double));
    double *dao_d = gdft_take((size_t)(n * bmax) * sizeof(double));
    double *d_sub = gdft_take((size_t)(n * n) * sizeof(double));
    double *pts_b = gdft_take((size_t)(3 * bmax) * sizeof(double));
    if (!sh_rad2 || !act_sh || !act_ao || !becke_vals || !becke_dw || !ao_d1 || !dao_d || !d_sub || !pts_b) {
        gdft_arena_free(gm);
        return -1;
    }
    dd_shell_radii(m, sh_rad2);

    for (int64_t g0 = 0; g0 < ng && !status; g0 += bmax) {
        const int64_t nb = ng - g0 < bmax ? ng - g0 : bmax;
        memcpy(pts_b + 0 * nb, s->dd_gpts + 0 * ng + g0, (size_t)nb * sizeof(double));
        memcpy(pts_b + 1 * nb, s->dd_gpts + 1 * ng + g0, (size_t)nb * sizeof(double));
        memcpy(pts_b + 2 * nb, s->dd_gpts + 2 * ng + g0, (size_t)nb * sizeof(double));
        int64_t nact_sh = 0;
        const int64_t na = dd_screen_block(m, sh_rad2, pts_b, nb, act_sh, act_ao, &nact_sh);
        if (na <= 0)
            continue;
        status = gdft_xc_bas_eval(&m->xc_basis, pts_b, nb, 64, 1, act_sh, nact_sh, na, s->nthreads, ao_d1);
        if (status)
            break;
        for (int64_t i = 0; i < na; i++) {
            const double *drow = dens + act_ao[i] * n;
            double *srow = d_sub + i * na;
            for (int64_t j = 0; j < na; j++)
                srow[j] = drow[act_ao[j]];
        }
        const double *ao0 = ao_d1;
        s->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, na, 1.0, d_sub, na, ao0, nb, 0.0, dao_d, nb);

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
            for (int64_t mu = 0; mu < na; mu++) {
                const double d_mu = dao_d[mu * nb + p];
                rho += ao0[mu * nb + p] * d_mu;
                const int amu = m->sh_atm[m->ao_sh[act_ao[mu]]];
                const double w_mu = 2.0 * half_f * wp * eta_p * d_mu;
                for (int x = 0; x < 3; x++) {
                    const double g_mu = ao_d1[(1 + x) * na * nb + mu * nb + p];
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
    status = status || cavity(s, m) || charges_basis(s, job, m);
    if (!status) {
        const int64_t np = s->np;
        s->block = np < _SOLV_DERIV_BLK ? np : _SOLV_DERIV_BLK;
        if (s->block < 1)
            s->block = 1;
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
static int respond_tol(const struct gdft_solv *s, double scl, double tol, const double *volt, double *charges) {
    const int64_t np = s->np;
    if (s->cpcm) {
        for (int64_t p = 0; p < np; p++)
            charges[p] = -scl * volt[p];
        return pcm_solve_tol(s, 1, scl, 0, tol, charges);
    }
    double *back = s->back;
    memcpy(charges, volt, (size_t)np * sizeof(double));
    pcm_apply(s, 1, scl, 0, charges);
    memcpy(back, volt, (size_t)np * sizeof(double));
    int status = pcm_solve_tol(s, 1, scl, 0, tol, charges);
    status |= pcm_solve_tol(s, 1, scl, 1, tol, back);
    pcm_apply(s, 1, scl, 1, back);
    for (int64_t p = 0; p < np; p++)
        charges[p] = 0.5 * (charges[p] + back[p]);
    return status ? -1 : 0;
}

static int respond_with(const struct gdft_solv *s, double scl, const double *volt, double *charges) {
    return respond_tol(s, scl, _PCM_MF_TOL, volt, charges);
}

/* Evaluate the PCM/SMD surface potential, apparent surface charges, solvation energy, and Fock contribution. */
static const int _SOLV_QSUB_MAX = 16;

static int respond_subspace(struct gdft_solv *s, double scl, const double *volt, double *charges) {
    const int64_t np = s->np;
    if (!s->sub_v && np > 0) {
        double *sv = malloc((size_t)_SOLV_QSUB_MAX * (size_t)np * sizeof(double));
        double *sq = malloc((size_t)_SOLV_QSUB_MAX * (size_t)np * sizeof(double));
        double *st = malloc((size_t)_SOLV_QSUB_MAX * sizeof(double));
        if (sv && sq && st) {
            s->sub_v = sv;
            s->sub_q = sq;
            s->sub_tol = st;
            s->sub_cap = _SOLV_QSUB_MAX;
            s->sub_n = 0;
        } else {
            free(sv);
            free(sq);
            free(st);
        }
    }
    double vn2 = 0.0;
    for (int64_t p = 0; p < np; p++) {
        s->volt_work[p] = volt[p];
        charges[p] = 0.0;
        vn2 += volt[p] * volt[p];
    }
    const double vnorm = sqrt(vn2);
    if (vnorm <= 1e-15)
        return 0;
    const int nsub = s->sub_v ? s->sub_n : 0;
    for (int pass = 0; pass < 2 && nsub > 0; pass++) {
        for (int j = 0; j < nsub; j++) {
            const double *restrict uj = s->sub_v + (size_t)j * (size_t)np;
            const double *restrict wj = s->sub_q + (size_t)j * (size_t)np;
            double c = 0.0;
            for (int64_t p = 0; p < np; p++)
                c += uj[p] * s->volt_work[p];
            if (c == 0.0 || fabs(c) * s->sub_tol[j] > 2.0 * _PCM_MF_TOL * vnorm)
                continue;
            for (int64_t p = 0; p < np; p++) {
                s->volt_work[p] -= c * uj[p];
                charges[p] += c * wj[p];
            }
        }
    }
    double rn2 = 0.0;
    for (int64_t p = 0; p < np; p++)
        rn2 += s->volt_work[p] * s->volt_work[p];
    const double rnorm = sqrt(rn2);
    if (rnorm <= 1e-13 * vnorm)
        return 0;
    double tol_eff = 0.25 * _PCM_MF_TOL * (vnorm / rnorm);
    if (tol_eff < _PCM_MF_TOL) tol_eff = _PCM_MF_TOL;
    if (tol_eff > 1e-2) tol_eff = 1e-2;
    const int status = respond_tol(s, scl, tol_eff, s->volt_work, s->chg_f);
    if (status)
        return -1;
    for (int64_t p = 0; p < np; p++)
        charges[p] += s->chg_f[p];
    if (s->sub_v && s->sub_n < s->sub_cap && tol_eff <= 1e-6 && rnorm > 1e-10 * vnorm) {
        const double inv_r = 1.0 / rnorm;
        double *restrict uj = s->sub_v + (size_t)s->sub_n * (size_t)np;
        double *restrict wj = s->sub_q + (size_t)s->sub_n * (size_t)np;
        for (int64_t p = 0; p < np; p++) {
            uj[p] = s->volt_work[p] * inv_r;
            wj[p] = s->chg_f[p] * inv_r;
        }
        s->sub_tol[s->sub_n] = tol_eff;
        s->sub_n++;
    }
    return 0;
}

int gdft_solv_fock(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *fock, double *energy) {
    GDFT_SPAN_FN("drv");
    if (s->is_dd)
        return dd_fock_core(s, m, dens, 1, s->eps, s->scl, fock, energy, 0);
    const int64_t np = s->np, rows = s->rows;
    const int prev_thr = (s->bl->get_threads && s->bl->set_threads && s->nthreads > 1) ? s->bl->get_threads() : 0;
    if (prev_thr > 0 && s->bl->set_threads)
        s->bl->set_threads(s->nthreads);
    solv_pack_dens(s, dens, s->d_pack);
    int status = 0;
    if (s->has_prev) {
        for (int64_t r = 0; r < rows; r++) {
            const double dn = s->d_pack[r];
            s->d_pack[r] = dn - s->d_prev[r];
            s->d_prev[r] = dn;
        }
        status = solv_vpot_packed(s, m, s->d_pack, -1.0, s->v_elec_prev);
    } else {
        memcpy(s->d_prev, s->d_pack, (size_t)rows * sizeof(double));
        memset(s->v_elec_prev, 0, (size_t)np * sizeof(double));
        status = solv_vpot_packed(s, m, s->d_pack, -1.0, s->v_elec_prev);
    }
    for (int64_t p = 0; p < np; p++)
        s->volt[p] = s->vnuc[p] + s->v_elec_prev[p];
    if (!status)
        status = respond_subspace(s, s->scl, s->volt, s->charges);
    if (!status) {
        double sum = 0.0;
        for (int64_t p = 0; p < np; p++)
            sum += s->volt[p] * s->charges[p];
        *energy = 0.5 * sum;
        if (s->has_prev) {
            for (int64_t p = 0; p < np; p++) {
                const double qn = s->charges[p];
                s->chg_f[p] = qn - s->q_prev[p];
                s->q_prev[p] = qn;
            }
            status = solv_fock_packed(s, m, s->chg_f, -1.0, 1.0, s->f_prev);
        } else {
            memcpy(s->q_prev, s->charges, (size_t)np * sizeof(double));
            status = solv_fock_packed(s, m, s->charges, -1.0, 0.0, s->f_prev);
            if (!status)
                s->has_prev = 1;
        }
        if (!status)
            solv_scatter_sym(s, s->f_prev, 0.0, fock);
    }
    if (prev_thr > 0 && s->bl->set_threads)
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
    const double scl = noneq ? s->scl_inf : s->scl;
    double *volt = s->volt_f, *chg = s->chg_f;
    for (int64_t c = 0; c < cnt; c++) {
        const double *dmat = dens + c * nn;
        double *out = pot + c * nn;
        memset(volt, 0, (size_t)np * sizeof(double));
        if (solv_vpot(s, m, dmat, -1.0, volt))
            return -1;
        if (respond_with(s, scl, volt, chg))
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
static int operator_grad_pair(const struct gdft_solv *s, double scale, double scl,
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
        pcm_apply(s, 1, scl, 0, second);
        status = pcm_solve(s, 1, scl, 0, second);
        memcpy(adj, v1, (size_t)np * sizeof(double));
        status |= pcm_solve(s, 1, scl, 1, adj);
        status |= pcm_mul_d(s, 1, 1, adj, 1.0, 0.0, left);
        status |= pcm_mul_s(s, 1, second, 1.0, 0.0, sq);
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
        status = operator_grad_pair(s, 0.5, s->scl, volt, chg, volt, chg, pt_rows, atom_rows) || ints_grad(s, m, dens, chg, total);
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
        status = respond_with(s, s->scl, vd, qd);
        if (!status) {
            gdft_nuc_frc(s->pts, s->expn, s->ctrs, s->chg, qd, np, natm, at + 3 * natm, pt + 3 * np);
            double *pt_t = gdft_take_zeros((size_t)(3 * np) * sizeof(double)), *at_t = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
            status = !pt_t || !at_t || operator_grad_pair(s, 0.5, s->scl, v0, q0, vd, qd, pt, at) || operator_grad_pair(s, 0.5, s->scl, vd, qd, v0, q0, pt_t, at_t) || ints_grad(s, m, diff, q0, at + 6 * natm) || ints_grad(s, m, d0, qd, at + 6 * natm);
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
            elec_volt(s, m, sym, vd);
            status = respond_with(s, scl, vd, qd);
            if (!status) {
                double *pt2 = gdft_take_zeros((size_t)(3 * np) * sizeof(double)), *at2 = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
                double *tgrad = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
                if (!pt2 || !at2 || !tgrad)
                    status = -1;
                else {
                    status = operator_grad_pair(s, 0.5, scl, vd, qd, vd, qd, pt2, at2) || ints_grad(s, m, sym, qd, tgrad);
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
    /* First derivatives (3c2e_ip1): v1_elec (nx, np) and skeleton q * I^(x) into fock. */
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

    /* Second derivatives (3c2e_ipip1 & 3c2e_ipvip1): -sum_{mu,nu,p} D_{mu,nu} q_p d2(mu nu | p)/(dR_A dR_B).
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
static int solv_hess_dd(struct gdft_solv *s, const gdft_mol *m, const double *dens, int ns,
    int natm, int nx, int64_t nn, gdft_mark hmark, double *hess, double *fock) {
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

static int solv_hess_cpcm(struct gdft_solv *s, int natm, int nx, int64_t np,
    const double *v1, const double *q0, const double *dF, double *q1, double *htmp, double *wtd, double *hess) {
    int status = 0;
    const int64_t hh_sz = (int64_t)natm * natm * 9;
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
            status = pcm_solve(s, nx, s->scl, 0, q1);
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
    return status;
}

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
        return solv_hess_dd(s, m, dens, ns, natm, nx, nn, hmark, hess, fock);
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

    /* First-order surface potential V^(x) = V_nuc^(x) + V_elec^(x), skeleton q*I^(x) into fock, and q*V_elec^(xy) into hess. */
    gdft_nuc_v1(s->pts, s->expn, s->own, s->ctrs, s->chg, np, natm, s->nthreads, v1);
    status = ints_hess_parts(s, m, dens, q0, ns, v1, fock, hess);
    if (hess && !status) {
        memset(htmp, 0, (size_t)hh_sz * sizeof(double));
        gdft_nuc_vh(s->pts, s->expn, s->own, s->ctrs, s->chg, q0, np, natm, s->nthreads, htmp);
        for (int64_t k = 0; k < hh_sz; k++)
            hess[k] += (double)htmp[k];
    }

    /* Switching function first derivative dF/dR (nx, np). */
    gdft_switch_deriv_sparse(s->pts, s->own, s->ctrs, s->sw, s->sw_off, s->sw_atm, s->sw_rat, np, natm, s->nthreads, dF);

    if (!status && s->cpcm) {
        status = solv_hess_cpcm(s, natm, nx, np, v1, q0, dF, q1, htmp, wtd, hess);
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
            pcm_apply(s, 1, s->scl, 0, qR);
            status = pcm_solve(s, 1, s->scl, 0, qR);
            memcpy(qL, v0, (size_t)np * sizeof(double));
            status |= pcm_solve(s, 1, s->scl, 1, qL);
            status |= pcm_mul_s(s, 1, qR, 1.0, 0.0, sq);
            for (int64_t p = 0; p < np; p++) {
                sq[p] += v0[p];
                asq[p] = alpha * s->areas[p] * sq[p];
            }
            status |= pcm_mul_d(s, 1, 1, qL, 1.0, 0.0, left);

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
            pcm_apply(s, nx, s->scl, 0, qR1);
            /* Add D * tvec + dsq1 - sqR1 into qR1. */
            status |= pcm_mul_d(s, nx, 0, tvec, 1.0, 1.0, qR1);
            for (int64_t k = 0; k < (int64_t)nx * np; k++)
                qR1[k] += dsq1[k] - sqR1[k];
            status |= pcm_solve(s, nx, s->scl, 0, qR1);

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
                status |= pcm_mul_s(s, nx, tvec, 1.0, 1.0, qL1);
                status |= pcm_solve(s, nx, s->scl, 1, qL1);

                /* q^(x) = 0.5 * (qR1 + R^T qL1 + R^(x)^T qL), where R^(x)^T qL = tvec. */
                memcpy(q1, qL1, (size_t)(nx * np) * sizeof(double));
                pcm_apply(s, nx, s->scl, 1, q1);
                for (int64_t k = 0; k < (int64_t)nx * np; k++)
                    q1[k] = 0.5 * (qR1[k] + q1[k] + tvec[k]);

                if (!status && hess) {
                    /* 0.5 * q_L^T (R^(xy) V - K^(xy) q_R):
                     *   - 0.5 * (alpha A left - qL)^T S^(xy) qR (coul_hess + sw_hess + dF*dF)
                     *   - 0.5 * qL^T D^(xy) (alpha A sq) (dl_hess)
                     *   - 0.5 * (alpha left * sq * area_slope)^T F^(xy) (sw_hess)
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
                        status |= pcm_mul_s(s, nx, tvec, -1.0, 1.0, k1t_qL);

                        for (int a = 0; a < natm; a++)
                            for (int k = 0; k < 3; k++) {
                                const int x = 3 * a + k;
                                for (int b = 0; b < natm; b++)
                                    for (int l = 0; l < 3; l++) {
                                        const int y = 3 * b + l;
                                        double acc = 0.0;
                                        for (int64_t p = 0; p < np; p++) {
                                            /* Diagonal S^(xy) 2*(F')^2/F^3 term */
                                            const double hf = 0.5 * ((double)(alpha * s->areas[p] * left[p] - qL[p]));
                                            const double d2s = -2.0 * hf * (double)qR[p] * (double)s->diag_slope[p] / (double)s->sw[p];
                                            acc += d2s * (double)dF[x * np + p] * (double)dF[y * np + p];
                                            /* Cross terms: 0.5 * alpha * [ dtqL1[x]*dA[y]*sq + dtqL1[y]*dA[x]*sq
                                             *    + (dtqL1[x]*A + left*dA[x])*sqR1[y] + (dtqL1[y]*A + left*dA[y])*sqR1[x] ] */
                                            const double dAx = (double)s->area_slope[p] * (double)dF[x * np + p];
                                            const double dAy = (double)s->area_slope[p] * (double)dF[y * np + p];
                                            acc += 0.5 * (double)alpha * ((double)dtqL1[x * np + p] * dAy * (double)sq[p] + (double)dtqL1[y * np + p] * dAx * (double)sq[p] + ((double)dtqL1[x * np + p] * (double)s->areas[p] + (double)left[p] * dAx) * (double)sqR1[y * np + p] + ((double)dtqL1[y * np + p] * (double)s->areas[p] + (double)left[p] * dAy) * (double)sqR1[x * np + p]);
                                            /* Response terms */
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

    /* Add -sum_p q1[x, p] * I_{mu,nu,p} into skeleton Fock derivative fock (ns, nx, nn). */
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
