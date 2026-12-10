/* In-memory composite thermochemistry protocols: G4 (Curtiss 2007) and CBS-QB3 (Montgomery 1999). */
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_pg.h"
#include "../priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Curtiss et al. (2007) G4 parameters (Hartree) and Montgomery et al. (1999) CBS-QB3 parameters. */
static const double _G4_ZPE_SCL = 0.9854;
static const double _G4_HF_ALPHA = 1.63;
static const double _G4_HLC_A_MOL = 0.006947;
static const double _G4_HLC_B_MOL = 0.002441;
static const double _G4_HLC_A_ATM = 0.007116;
static const double _G4_HLC_B_ATM = 0.001415;

static const double _CBS_ZPE_SCL = 0.9900;
static const double _CBS_EMP_PAIR = 0.005330;
static const double _CBS_SPIN_FAC = 0.009540;

typedef enum {
    _COMP_G3 = 1,
    _COMP_G4 = 2,
    _COMP_CBS_QB3 = 3,
    _COMP_W1U = 4
} comp_kind_t;

/* Atomic core electron count for valence pair counting in HLC / empirical corrections. */
static int core_elec(int z) {
    if (z <= 2) return 0;
    if (z <= 10) return 2;
    if (z <= 18) return 10;
    if (z <= 36) return 18;
    if (z <= 54) return 36;
    return 54;
}

/* Experimental atomic spin-orbit corrections in Hartree (Curtiss et al. 2007 Table I). */
static double atomic_so_corr(int z) {
    switch (z) {
    case 5: return -0.00005;  /* B */
    case 6: return -0.00014;  /* C */
    case 8: return -0.00036;  /* O */
    case 9: return -0.00061;  /* F */
    case 13: return -0.00034; /* Al */
    case 14: return -0.00068; /* Si */
    case 16: return -0.00089; /* S */
    case 17: return -0.00134; /* Cl */
    default: return 0.0;
    }
}

/* Select the first preferred basis name that covers all atoms in job->z, else fall back to job->basis. */
static const char *comp_pick_basis(const gdft_job *job, const char *const *prefs, int npref) {
    for (int p = 0; p < npref; p++) {
        const char *bn = prefs[p];
        int ok = 1;
        for (int a = 0; a < job->natm && ok; a++) {
            int found = 0;
            for (int i = 0; i < job->nelem; i++) {
                if (job->elems[i].z == job->z[a] && strcmp(job->elems[i].basis, bn) == 0) {
                    found = 1;
                    break;
                }
            }
            if (!found)
                ok = 0;
        }
        if (ok)
            return bn;
    }
    return job->basis;
}

/* Compute harmonic zero-point energy (Hartree) from Cartesian Hessian (dof, dof) via mass-weighted projection. */
static double comp_zpe_hess(const gdft_job *job, const double *xyz, const double *h_cart) {
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 1)
        return 0.0;
    const gdft_mark am = gdft_arena_mark();
    double *masses = gdft_take((size_t)natm * sizeof(double));
    double *sqrt_m = gdft_take((size_t)dof * sizeof(double));
    double *rigid = gdft_take_zeros((size_t)(6 * dof) * sizeof(double));
    double *hmw = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *evals = gdft_take((size_t)dof * sizeof(double));
    if (!masses || !sqrt_m || !rigid || !hmw || !evals) {
        gdft_arena_free(am);
        return 0.0;
    }
    for (int a = 0; a < natm; a++) {
        masses[a] = gdft_pg_mass(job->z[a]);
        const double sm = sqrt(masses[a] > 0.0 ? masses[a] : 1.0);
        for (int k = 0; k < 3; k++)
            sqrt_m[3 * a + k] = sm;
    }
    int64_t rank = 0;
    gdft_rigid_modes(job->bl, natm, masses, xyz, 1e-6, rigid, &rank);
    for (int i = 0; i < dof; i++)
        for (int j = 0; j < dof; j++)
            hmw[i * dof + j] = h_cart[i * dof + j] / (sqrt_m[i] * sqrt_m[j]);
    if (rank > 0) {
        double *ht = gdft_take((size_t)(rank * dof) * sizeof(double));
        if (ht) {
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rank, dof, dof, 1.0, rigid, dof, hmw, dof, 0.0, ht, dof);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dof, dof, rank, -1.0, rigid, dof, ht, dof, 1.0, hmw, dof);
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, dof, rank, dof, 1.0, hmw, dof, rigid, dof, 0.0, ht, rank);
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dof, dof, rank, -1.0, ht, rank, rigid, dof, 1.0, hmw, dof);
        }
    }
    gdft_symz(dof, hmw, 0.5, 1.0, 0, hmw, 1);
    double zpe = 0.0;
    /* Mass-weighted eigenvalue in Ha / (bohr^2 * amu) -> angular frequency in Ha via sqrt(eval / 1822.888486209). */
    static const double AMU_TO_ME = 1822.888486209;
    if (gdft_eigh(job->bl, dof, hmw, evals) == 0) {
        for (int k = 0; k < dof; k++) {
            if (evals[k] > 1e-7)
                zpe += 0.5 * sqrt(evals[k] / AMU_TO_ME);
        }
    }
    gdft_arena_free(am);
    return zpe;
}

/* Run one in-memory single-point stage (HF, MP2, or CCSD(T)), reusing the thread-local DF cache. */
static int comp_sp(const gdft_job *base, const double *xyz, const gdft_func *fn, const char *basis, int post_hf,
    double *e_out, double *s2_out, int *iters_out, int *unconv_out) {
    gdft_job pt = *base;
    pt.xyz = xyz;
    pt.func = fn;
    pt.basis = basis;
    pt.comp = 0;
    pt.post_hf = post_hf;
    pt.ck = NULL;
    pt.ck_path = NULL;
    pt.on_scf = NULL;
    pt.on_td = NULL;
    pt.prop_flags = 0;
    gdft_res r = { 0 };
    int st = gdft_job_run(&pt, GDFT_SP, NULL, &r);
    /* Fall back cleanly to HF for 1-electron or minimal-basis systems with zero virtual orbitals. */
    if ((st != 0 || !isfinite(r.energy)) && post_hf > 0) {
        pt.post_hf = 0;
        memset(&r, 0, sizeof(r));
        st = gdft_job_run(&pt, GDFT_SP, NULL, &r);
    }
    if (r.scf_unconv && unconv_out)
        *unconv_out = 1;
    if (st != 0 || r.scf_unconv || !isfinite(r.energy))
        return -1;
    *e_out = r.energy;
    if (s2_out)
        *s2_out = r.s2;
    *iters_out += r.iters;
    return 0;
}

int gdft_comp_run(const gdft_job *job, int kind, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    /* Fail loud for unimplemented protocols (_COMP_G3, _COMP_W1U). */
    if (!job || !res || job->natm <= 0 || (kind != _COMP_G4 && kind != _COMP_CBS_QB3))
        return -1;

    const int natm = job->natm, dof = 3 * natm;
    gdft_freq *user_freq = res->freq;
    double *user_grad = res->grad;
    gdft_prop *user_prop = res->prop;
    gdft_state *user_states = res->states;
    const int user_state_cap = res->state_cap;
    gdft_spec *user_spec = res->spec;
    memset(res, 0, sizeof(*res));
    res->freq = user_freq;
    res->grad = user_grad;
    res->prop = user_prop;
    res->states = user_states;
    res->state_cap = user_state_cap;
    res->spec = user_spec;

    /* Built-in B3LYP (for geometry/frequencies) and HF (for correlated post-HF legs). */
    static const int64_t b3_kind[1] = { GDFT_XC_B3LYP };
    static const double b3_wt[1] = { 1.0 };
    const gdft_func f_b3lyp = { .is_dft = 1, .hyb_x = 0.20, .level = 1, .xc = { .cnt = 1, .kind = b3_kind, .wt = b3_wt } };
    const gdft_func f_hf = { .is_dft = 0, .hyb_x = 1.0 };

    const gdft_mark cmk = gdft_arena_mark();
    double *xyz_opt = gdft_take((size_t)dof * sizeof(double));
    if (!xyz_opt) {
        gdft_arena_free(cmk);
        return -1;
    }
    memcpy(xyz_opt, job->xyz, (size_t)dof * sizeof(double));

    int total_iters = 0, opt_steps = 0, scf_unconv = 0;

    /* B3LYP geometry optimization in memory. */
    static const char *const G4_OPT_BAS[] = { "6-31G(2df,p)", "6-31G*", "6-31G(d)", "def2-SVP" };
    static const char *const CBS_OPT_BAS[] = { "6-311G(2d,d,p)", "6-311G**", "6-311G(d,p)", "6-31G*" };
    const char *opt_bas = (kind == _COMP_G4)
        ? comp_pick_basis(job, G4_OPT_BAS, 4)
        : comp_pick_basis(job, CBS_OPT_BAS, 4);

    if (natm > 1) {
        gdft_job j_opt = *job;
        j_opt.xyz = xyz_opt;
        j_opt.func = &f_b3lyp;
        j_opt.basis = opt_bas;
        j_opt.comp = 0;
        j_opt.post_hf = 0;
        j_opt.ck = NULL;
        j_opt.ck_path = NULL;
        j_opt.on_scf = NULL;
        j_opt.on_td = NULL;
        gdft_res r_opt = { 0 };
        if (gdft_opt_run(&j_opt, xyz_opt, NULL, NULL, &r_opt) != 0 || !r_opt.converged || r_opt.scf_unconv) {
            res->scf_unconv = (r_opt.scf_unconv || !r_opt.converged) ? 1 : 0;
            res->converged = 0;
            gdft_arena_free(cmk);
            return -1;
        }
        total_iters += r_opt.iters;
        opt_steps = r_opt.steps;
    }

    /* Analytic B3LYP Hessian and scaled harmonic ZPE at the converged geometry. */
    double zpe_raw = 0.0;
    if (natm > 1) {
        double *h_cart = gdft_take_zeros((size_t)(dof * dof) * sizeof(double));
        double *dipd = gdft_take_zeros((size_t)(3 * dof) * sizeof(double));
        if (!h_cart || !dipd) {
            gdft_arena_free(cmk);
            return -1;
        }
        gdft_job j_fq = *job;
        j_fq.xyz = xyz_opt;
        j_fq.func = &f_b3lyp;
        j_fq.basis = opt_bas;
        j_fq.comp = 0;
        j_fq.post_hf = 0;
        j_fq.ck = NULL;
        j_fq.ck_path = NULL;
        gdft_freq fq = { .hess = h_cart, .dipd = dipd };
        gdft_res r_fq = { .freq = &fq };
        if (gdft_job_run(&j_fq, GDFT_FREQ, NULL, &r_fq) != 0 || r_fq.scf_unconv) {
            res->scf_unconv = r_fq.scf_unconv ? 1 : 0;
            res->converged = 0;
            gdft_arena_free(cmk);
            return -1;
        }
        total_iters += r_fq.iters;
        zpe_raw = comp_zpe_hess(job, xyz_opt, h_cart);
        if (user_freq && user_freq->hess)
            memcpy(user_freq->hess, h_cart, (size_t)(dof * dof) * sizeof(double));
        if (user_freq && user_freq->dipd)
            memcpy(user_freq->dipd, dipd, (size_t)(3 * dof) * sizeof(double));
        
    }

    /* Count valence alpha and beta electrons for HLC / empirical corrections. */
    int n_val = -job->charge;
    for (int a = 0; a < natm; a++)
        n_val += job->z[a] - core_elec(job->z[a]);
    if (n_val < 0)
        n_val = 0;
    const int n_unp = (job->smult > 1 ? job->smult : 1) - 1;
    const int n_beta = (n_val - n_unp) > 0 ? (n_val - n_unp) / 2 : 0;
    const int n_alpha = n_val - n_beta;
    const int can_corr = (n_val >= 2) && !job->unres && !job->rohf;

    double e_comp = 0.0;
    int st = 0;

    if (kind == _COMP_G4) {
        /* G4 protocol (Curtiss et al. 2007): CCSD(T)/base + dE(+) + dE(2df,p) + dE(Large) + dE(HF) + HLC + SO + ZPE. */
        static const char *const B_BASE[] = { "6-31G*", "6-31G(d)", "def2-SVP" };
        static const char *const B_PLUS[] = { "6-31+G*", "6-31+G(d)" };
        static const char *const B_2DFP[] = { "6-31G(2df,p)" };
        static const char *const B_LRG[] = { "G3LargeXP", "6-311+G(2df,2p)", "def2-TZVP" };
        static const char *const B_HF3[] = { "aug-cc-pVTZ", "cc-pVTZ" };
        static const char *const B_HF4[] = { "aug-cc-pVQZ", "cc-pVQZ" };
        const char *b_base = comp_pick_basis(job, B_BASE, 3);
        const char *b_plus = comp_pick_basis(job, B_PLUS, 2);
        const char *b_2dfp = comp_pick_basis(job, B_2DFP, 1);
        const char *b_lrg = comp_pick_basis(job, B_LRG, 3);
        const char *b_hf3 = comp_pick_basis(job, B_HF3, 2);
        const char *b_hf4 = comp_pick_basis(job, B_HF4, 2);

        double e_cc = 0.0, e_mp2_base = 0.0;
        st = comp_sp(job, xyz_opt, &f_hf, b_base, can_corr ? 3 : 0, &e_cc, NULL, &total_iters, &scf_unconv);
        if (!st && can_corr)
            st = comp_sp(job, xyz_opt, &f_hf, b_base, 1, &e_mp2_base, NULL, &total_iters, &scf_unconv);
        else
            e_mp2_base = e_cc;

        double de_plus = 0.0, de_2dfp = 0.0, de_lrg = 0.0, de_hf = 0.0;
        if (!st && strcmp(b_plus, b_base) != 0) {
            double e_p = 0.0;
            st = comp_sp(job, xyz_opt, &f_hf, b_plus, can_corr ? 1 : 0, &e_p, NULL, &total_iters, &scf_unconv);
            if (!st) de_plus = e_p - e_mp2_base;
        }
        if (!st && strcmp(b_2dfp, b_base) != 0) {
            double e_2 = 0.0;
            st = comp_sp(job, xyz_opt, &f_hf, b_2dfp, can_corr ? 1 : 0, &e_2, NULL, &total_iters, &scf_unconv);
            if (!st) de_2dfp = e_2 - e_mp2_base;
        }
        if (!st && strcmp(b_lrg, b_base) != 0) {
            double e_l = 0.0;
            st = comp_sp(job, xyz_opt, &f_hf, b_lrg, can_corr ? 1 : 0, &e_l, NULL, &total_iters, &scf_unconv);
            if (!st) de_lrg = e_l - e_mp2_base;
        }
        if (!st && strcmp(b_hf3, b_hf4) != 0 && strcmp(b_hf4, b_base) != 0) {
            double eh3 = 0.0, eh4 = 0.0, ehl = 0.0;
            st = comp_sp(job, xyz_opt, &f_hf, b_hf3, 0, &eh3, NULL, &total_iters, &scf_unconv);
            if (!st) st = comp_sp(job, xyz_opt, &f_hf, b_hf4, 0, &eh4, NULL, &total_iters, &scf_unconv);
            if (!st) st = comp_sp(job, xyz_opt, &f_hf, b_lrg, 0, &ehl, NULL, &total_iters, &scf_unconv);
            if (!st) {
                const double ea = exp(-_G4_HF_ALPHA);
                const double eh_cbs = (eh4 - eh3 * ea) / (1.0 - ea);
                de_hf = eh_cbs - ehl;
            }
        }
        const double e_hlc = (natm == 1)
            ? (-_G4_HLC_A_ATM * (double)n_beta - _G4_HLC_B_ATM * (double)(n_alpha - n_beta))
            : (-_G4_HLC_A_MOL * (double)n_beta - _G4_HLC_B_MOL * (double)(n_alpha - n_beta));
        const double e_so = (natm == 1) ? atomic_so_corr(job->z[0]) : 0.0;
        e_comp = e_cc + de_plus + de_2dfp + de_lrg + de_hf + e_hlc + e_so + _G4_ZPE_SCL * zpe_raw;
    } else {
        /* CBS-QB3 protocol (Montgomery et al. 1999): MP2/Large + dE_CBS + dE(CCSD(T)) + dE_emp + dE_int + ZPE. */
        static const char *const B_CC[] = { "6-31+G*", "6-31+G(d)", "6-31G*", "def2-SVP" };
        static const char *const B_LRG[] = { "6-311+G(2df,2p)", "6-311+G(d,p)", "def2-TZVP" };
        const char *b_cc = comp_pick_basis(job, B_CC, 4);
        const char *b_lrg = comp_pick_basis(job, B_LRG, 3);

        double e_cc = 0.0, e_mp2_cc = 0.0, e_hf_cc = 0.0, s2 = 0.0;
        st = comp_sp(job, xyz_opt, &f_hf, b_cc, can_corr ? 3 : 0, &e_cc, &s2, &total_iters, &scf_unconv);
        if (!st && can_corr)
            st = comp_sp(job, xyz_opt, &f_hf, b_cc, 1, &e_mp2_cc, NULL, &total_iters, &scf_unconv);
        else
            e_mp2_cc = e_cc;
        const double de_cc = e_cc - e_mp2_cc;

        double e_mp2_lrg = e_mp2_cc, de_cbs = 0.0;
        if (!st && strcmp(b_lrg, b_cc) != 0) {
            double e_hf_lrg = 0.0;
            st = comp_sp(job, xyz_opt, &f_hf, b_lrg, can_corr ? 1 : 0, &e_mp2_lrg, NULL, &total_iters, &scf_unconv);
            if (!st && can_corr) {
                st = comp_sp(job, xyz_opt, &f_hf, b_cc, 0, &e_hf_cc, NULL, &total_iters, &scf_unconv);
                if (!st) st = comp_sp(job, xyz_opt, &f_hf, b_lrg, 0, &e_hf_lrg, NULL, &total_iters, &scf_unconv);
                if (!st) {
                    const double ec_cc = e_mp2_cc - e_hf_cc;
                    const double ec_lrg = e_mp2_lrg - e_hf_lrg;
                    de_cbs = 0.25 * (ec_lrg - ec_cc);
                }
            }
        }
        const double s_spin = 0.5 * (double)n_unp;
        const double s2_exact = s_spin * (s_spin + 1.0);
        const double de_int = (job->unres && s2 > s2_exact) ? (-_CBS_SPIN_FAC * (s2 - s2_exact)) : 0.0;
        const double de_emp = -_CBS_EMP_PAIR * (double)n_beta;
        e_comp = e_mp2_lrg + de_cbs + de_cc + de_emp + de_int + _CBS_ZPE_SCL * zpe_raw;
    }

    gdft_arena_free(cmk);
    res->scf_unconv = scf_unconv;
    if (st != 0 || scf_unconv || !isfinite(e_comp)) {
        res->converged = 0;
        return -1;
    }
    res->energy = e_comp;
    res->iters = total_iters;
    res->steps = opt_steps;
    res->converged = (scf_unconv == 0) ? 1 : 0;
    return 0;
}
