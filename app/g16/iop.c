/* Table-driven Gaussian 16 IOp(ov/op=val) parser and semantic dispatcher (Overlays 1-11, 99). */
#include "iop.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    IOP_ACTIVE = 0, /* alters job or route semantics */
    IOP_PRINT, /* print/verbosity level control */
    IOP_NOOP, /* internal/I/O/storage Gaussian option that does not alter physics */
    IOP_UNIMPL /* requests an explicitly unimplemented physical theory (fail loud) */
} iop_kind_t;

typedef struct {
    int ov, op;
    iop_kind_t kind;
    const char *reason; /* non-null only for IOP_UNIMPL */
} iop_spec_t;

/* Authoritative Overlay 1-11 and 99 IOp registry. */
static const iop_spec_t IOP_TABLE[] = {
    /* Overlay 1: Opt / IRC / Scan / MD / Driver */
    { 1, 6, IOP_ACTIVE, NULL }, /* MaxCycle */
    { 1, 7, IOP_ACTIVE, NULL }, /* Opt convergence threshold (units of 1e-6 RMS force, -1 tight) */
    { 1, 8, IOP_ACTIVE, NULL }, /* MaxStep (units of 0.01 bohr) */
    { 1, 9, IOP_ACTIVE, NULL }, /* Hessian update (BFGS / Bofill) */
    { 1, 10, IOP_ACTIVE, NULL }, /* Initial Hessian (CalcFC / CalcAll / ReadFC) */
    { 1, 11, IOP_ACTIVE, NULL }, /* Coordinate system (Cart / Redundant / GIC) */
    { 1, 12, IOP_NOOP, NULL }, /* Internal trust-radius update control */
    { 1, 13, IOP_NOOP, NULL }, /* Initial trust radius control */
    { 1, 14, IOP_NOOP, NULL }, /* Internal step control */
    { 1, 15, IOP_NOOP, NULL }, /* Step scaling control */
    { 1, 18, IOP_ACTIVE, NULL }, /* Opt=TS / Saddle */
    { 1, 19, IOP_NOOP, NULL }, /* Optimizer step algorithm (RFO/GDIIS/GEDIIS) */
    { 1, 20, IOP_ACTIVE, NULL }, /* IRC StepSize (units of 0.01 bohr*amu^1/2) */
    { 1, 29, IOP_ACTIVE, NULL }, /* IRC MaxPoints */
    { 1, 33, IOP_PRINT, NULL }, /* Print level */
    { 1, 38, IOP_ACTIVE, NULL }, /* NoEigenTest */
    { 1, 40, IOP_UNIMPL, "composite G3/G4/CBS driver via IOp(1/40) is not supported" },
    { 1, 44, IOP_NOOP, NULL }, /* MD / random seed */
    { 1, 52, IOP_NOOP, NULL }, /* External/misc (verified no-op in G16) */
    { 1, 152, IOP_NOOP, NULL }, /* External/misc (verified no-op in G16) */

    /* Overlay 2: Symmetry & Orientation */
    { 2, 9, IOP_ACTIVE, NULL }, /* Print distance/angle matrix */
    { 2, 12, IOP_NOOP, NULL }, /* Crowd check control */
    { 2, 15, IOP_ACTIVE, NULL }, /* NoSymm / symmetry control */
    { 2, 16, IOP_NOOP, NULL }, /* Action on symmetry change */
    { 2, 17, IOP_NOOP, NULL }, /* Symmetry tolerance (point group) */
    { 2, 18, IOP_NOOP, NULL }, /* Symmetry tolerance (framework) */
    { 2, 33, IOP_PRINT, NULL }, /* Print level */
    { 2, 40, IOP_ACTIVE, NULL }, /* Orientation control */

    /* Overlay 3: Basis, Integrals, DFT Functionals, Dispersion, Relativistic, DF */
    { 3, 5, IOP_ACTIVE, NULL }, /* Basis set selector */
    { 3, 6, IOP_ACTIVE, NULL }, /* 6D/5D/7F/10F pure vs Cartesian shells */
    { 3, 11, IOP_NOOP, NULL }, /* 2e integral storage / compression */
    { 3, 24, IOP_NOOP, NULL }, /* Integral print control */
    { 3, 25, IOP_ACTIVE, NULL }, /* 2e integral / Schwarz screening cutoff (10^-N) */
    { 3, 27, IOP_ACTIVE, NULL }, /* 2e integral / Schwarz screening cutoff (10^-N) */
    { 3, 32, IOP_ACTIVE, NULL }, /* Linear dependence / overlap check */
    { 3, 33, IOP_PRINT, NULL }, /* Print 1e integrals */
    { 3, 59, IOP_ACTIVE, NULL }, /* Basis transformation / orthogonalization threshold (10^-N) */
    { 3, 74, IOP_ACTIVE, NULL }, /* DFT functional selector */
    { 3, 75, IOP_ACTIVE, NULL }, /* DFT integration grid */
    { 3, 76, IOP_ACTIVE, NULL }, /* HF / local-Slater exchange weights (MMMMMNNNNN) */
    { 3, 77, IOP_ACTIVE, NULL }, /* Non-local GGA / local exchange weights (MMMMMNNNNN) */
    { 3, 78, IOP_ACTIVE, NULL }, /* Non-local / local correlation weights (MMMMMNNNNN) */
    { 3, 93, IOP_ACTIVE, NULL }, /* X2C / DKH scalar relativistic Hamiltonian */
    { 3, 107, IOP_ACTIVE, NULL }, /* Range-separation omega (exchange, MMMMMNNNNN) */
    { 3, 108, IOP_ACTIVE, NULL }, /* Range-separation omega (correlation, MMMMMNNNNN) */
    { 3, 119, IOP_ACTIVE, NULL }, /* Short-range / long-range HF exchange (MMMMMNNNNN) */
    { 3, 124, IOP_ACTIVE, NULL }, /* EmpiricalDispersion selector (GD3 / GD3BJ / off) */
    { 3, 125, IOP_ACTIVE, NULL }, /* EmpiricalDispersion s6 scaling */
    { 3, 130, IOP_ACTIVE, NULL }, /* Full HF exchange weight (MMMMMNNNNN) */
    { 3, 131, IOP_ACTIVE, NULL }, /* Double-hybrid MP2 correlation scaling c_PT2 */
    { 3, 174, IOP_ACTIVE, NULL }, /* D3/D3BJ s6 scaling (units of 1e-6) */
    { 3, 175, IOP_ACTIVE, NULL }, /* D3/D3BJ s8 scaling (units of 1e-6) */
    { 3, 176, IOP_ACTIVE, NULL }, /* D3/D3BJ a1 scaling (units of 1e-6) */
    { 3, 177, IOP_ACTIVE, NULL }, /* D3/D3BJ a2 scaling (units of 1e-6) */

    /* Overlay 4: Initial Guess */
    { 4, 5, IOP_ACTIVE, NULL }, /* Initial guess type (Core/Harris/Huckel/Read/INDO) */
    { 4, 6, IOP_ACTIVE, NULL }, /* Guess=Mix / Alter */
    { 4, 7, IOP_ACTIVE, NULL }, /* Guess=Only */
    { 4, 33, IOP_PRINT, NULL }, /* Print level */
    { 4, 35, IOP_ACTIVE, NULL }, /* Fermi smearing */

    /* Overlay 5: SCF */
    { 5, 6, IOP_ACTIVE, NULL }, /* SCF convergence threshold (10^-N) */
    { 5, 7, IOP_ACTIVE, NULL }, /* SCF MaxCycle */
    { 5, 8, IOP_ACTIVE, NULL }, /* SCF algorithm (DIIS/QC/XQC/YQC) */
    { 5, 13, IOP_ACTIVE, NULL }, /* Continue on SCF non-convergence */
    { 5, 14, IOP_ACTIVE, NULL }, /* Virtual level shift VShift (mHa) */
    { 5, 22, IOP_ACTIVE, NULL }, /* Damping / DIIS control */
    { 5, 32, IOP_ACTIVE, NULL }, /* DIIS subspace size */
    { 5, 33, IOP_PRINT, NULL }, /* SCF print level */
    { 5, 38, IOP_ACTIVE, NULL }, /* SCF convergence preset (Tight/VeryTight/Loose) */
    { 5, 87, IOP_ACTIVE, NULL }, /* Fermi temperature (K) */
    { 5, 98, IOP_ACTIVE, NULL }, /* Wavefunction stability */

    /* Overlay 6: Population, Properties, Exports, Localization */
    { 6, 7, IOP_ACTIVE, NULL }, /* Pop=None/Minimal/Regular/Full */
    { 6, 12, IOP_NOOP, NULL }, /* Density matrix print */
    { 6, 22, IOP_NOOP, NULL }, /* Density source */
    { 6, 28, IOP_ACTIVE, NULL }, /* CHELPG / MK ESP charges */
    { 6, 33, IOP_PRINT, NULL }, /* Print level */
    { 6, 41, IOP_NOOP, NULL }, /* ESP grid layers */
    { 6, 42, IOP_NOOP, NULL }, /* ESP grid point density */
    { 6, 43, IOP_NOOP, NULL }, /* ESP radii / increment */
    { 6, 72, IOP_ACTIVE, NULL }, /* Hirshfeld / CM5 population */
    { 6, 79, IOP_ACTIVE, NULL }, /* Wavefunction export (WFN/WFX/Molden) */
    { 6, 80, IOP_ACTIVE, NULL }, /* Boys / LMO localization */

    /* Overlay 7: Forces, Hessians, Frequencies, Thermochemistry */
    { 7, 10, IOP_ACTIVE, NULL }, /* Temperature (K) */
    { 7, 11, IOP_ACTIVE, NULL }, /* Pressure (atm) */
    { 7, 12, IOP_ACTIVE, NULL }, /* Frequency Scale=X (units of 1e-4) */
    { 7, 25, IOP_ACTIVE, NULL }, /* CPHF convergence (10^-N) */
    { 7, 27, IOP_ACTIVE, NULL }, /* CPHF MaxCycle */
    { 7, 30, IOP_NOOP, NULL }, /* Analytic / numeric control */
    { 7, 32, IOP_NOOP, NULL }, /* Projected frequencies */
    { 7, 33, IOP_ACTIVE, NULL }, /* Print force constants */
    { 7, 40, IOP_ACTIVE, NULL }, /* Raman / polarizability */
    { 7, 41, IOP_UNIMPL, "VCD/ROA via IOp(7/41) is not supported" },
    { 7, 116, IOP_ACTIVE, NULL }, /* HPModes high-precision normal modes */

    /* Overlay 8: MO Integral Transformation & Frozen Core */
    { 8, 6, IOP_ACTIVE, NULL }, /* Frozen core (FC / Full) */
    { 8, 10, IOP_NOOP, NULL }, /* MO transformation method */
    { 8, 11, IOP_ACTIVE, NULL }, /* MO transformation cutoff */
    { 8, 33, IOP_PRINT, NULL }, /* Print level */

    /* Overlay 9: Post-HF, TD-DFT, EOM */
    { 9, 6, IOP_ACTIVE, NULL }, /* Post-HF / TD-DFT MaxCycle */
    { 9, 7, IOP_ACTIVE, NULL }, /* Post-HF convergence (10^-N) */
    { 9, 28, IOP_ACTIVE, NULL }, /* NStates */
    { 9, 33, IOP_PRINT, NULL }, /* Print level */
    { 9, 40, IOP_ACTIVE, NULL }, /* TD-DFT orbital-coefficient print threshold (10^-N) */
    { 9, 41, IOP_ACTIVE, NULL }, /* Root=N */
    { 9, 42, IOP_ACTIVE, NULL }, /* TD-DFT Davidson convergence (10^-N) */
    { 9, 44, IOP_ACTIVE, NULL }, /* Singlets / Triplets / 50-50 */
    { 9, 73, IOP_ACTIVE, NULL }, /* TDA / RPA */
    { 9, 74, IOP_ACTIVE, NULL }, /* EOM roots */

    /* Overlay 10: CPHF, NMR, PCM/SCRF */
    { 10, 6, IOP_ACTIVE, NULL }, /* CPHF convergence (10^-N) */
    { 10, 7, IOP_ACTIVE, NULL }, /* CPHF MaxCycle */
    { 10, 18, IOP_ACTIVE, NULL }, /* PCM / SCRF model */
    { 10, 33, IOP_PRINT, NULL }, /* Print level */
    { 10, 46, IOP_ACTIVE, NULL }, /* NMR=GIAO */

    /* Overlay 11: 2e Integral Derivatives */
    { 11, 33, IOP_PRINT, NULL }, /* Print level */
    { 11, 42, IOP_ACTIVE, NULL }, /* 2e derivative screening (10^-N) */
    { 11, 43, IOP_UNIMPL, "ROA via IOp(11/43) is not supported" },

    /* Overlay 99: Archive & Termination */
    { 99, 5, IOP_ACTIVE, NULL }, /* Archive print control */
    { 99, 9, IOP_NOOP, NULL }, /* Coordinate print control */
    { 99, 33, IOP_PRINT, NULL }, /* Print level */
};

static const iop_spec_t *find_spec(int ov, int op) {
    for (size_t i = 0; i < sizeof(IOP_TABLE) / sizeof(*IOP_TABLE); i++)
        if (IOP_TABLE[i].ov == ov && IOP_TABLE[i].op == op)
            return &IOP_TABLE[i];
    return NULL;
}

int gjf_iop_find(const gjf_job *job, int ov, int op, int *val) {
    int found = 0;
    for (int i = 0; i < job->niops; i++)
        if (job->iops[i].ov == ov && job->iops[i].op == op) {
            if (val)
                *val = job->iops[i].val;
            found = 1;
        }
    return found;
}

int gjf_iop_parse(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    if (!nopt)
        return gjf_fail(rd, "IOp needs overlay/op=value");
    for (int i = 0; i < nopt; i++) {
        int ov = 0, op = 0, n = 0;
        char *eq = strchr(opt[i], '=');
        if (!eq || sscanf(opt[i], "%d/%d=%n", &ov, &op, &n) != 2 || n <= 0 || opt[i] + n != eq + 1 || ov < 1 || op < 1)
            return gjf_fail(rd, "unsupported IOp: %s", opt[i]);
        char *end = NULL;
        const long v = strtol(eq + 1, &end, 10);
        if (!end || end == eq + 1 || *end || v < (long)INT_MIN || v > (long)INT_MAX)
            return gjf_fail(rd, "unsupported IOp: %s", opt[i]);
        const iop_spec_t *sp = find_spec(ov, op);
        if (!sp)
            return gjf_fail(rd, "unsupported IOp: %d/%d", ov, op);
        if (sp->kind == IOP_UNIMPL)
            return gjf_fail(rd, "%s", sp->reason);
        if (job->niops >= GJF_MAXIOP)
            return gjf_fail(rd, "too many IOp entries (max %d)", GJF_MAXIOP);
        job->iops[job->niops++] = (gjf_iop) { ov, op, (int)v };
    }
    return 0;
}

static int is_dft_remixable(gjf_func f) {
    switch (f) {
    case GJF_SVWN5:
    case GJF_PBE:
    case GJF_BLYP:
    case GJF_BP86:
    case GJF_OLYP:
    case GJF_PW91:
    case GJF_B3LYP:
    case GJF_PBE0:
    case GJF_B3PW91:
    case GJF_B3P86:
    case GJF_O3LYP:
    case GJF_BHANDHLYP:
    case GJF_B2PLYP:
    case GJF_B2PLYPD3:
    case GJF_PBE0DH:
    case GJF_MPW2PLYP:
        return 1;
    default:
        return 0;
    }
}

static double decode_pt2(int v) {
    if (v <= 0)
        return 0.0;
    if (v >= 100000 && (v % 100000) == 0)
        return (double)(v / 100000) / 10000.0;
    return (double)(v % 100000) / 10000.0;
}

static double decode_disp_s6(int v) {
    if (v <= 0)
        return 0.0;
    if (v >= 100000 && (v % 100000) == 0)
        return (double)(v / 100000) / 10000.0;
    return (double)(v % 100000) / 10000.0;
}

int gjf_iop_apply(gjf_rd *rd, gjf_job *job, gjf_iop_route *rt) {
    int has_xc = 0;
    int v376 = 0, has376 = 0;
    int v377 = 0, has377 = 0;
    int v378 = 0, has378 = 0;
    int v3107 = 0, has3107 = 0;
    int v3108 = 0, has3108 = 0;
    int v3119 = 0, has3119 = 0;
    int v3130 = 0, has3130 = 0;
    int v3131 = 0, has3131 = 0;

    for (int i = 0; i < job->niops; i++) {
        const int ov = job->iops[i].ov, op = job->iops[i].op, v = job->iops[i].val;
        const iop_spec_t *sp = find_spec(ov, op);
        if (sp && sp->kind == IOP_PRINT) {
            if (v >= 1)
                job->level = GJF_VERBOSE;
            continue;
        }
        if (sp && sp->kind == IOP_NOOP)
            continue;

        /* Overlay 1: Opt / IRC / Scan / MD */
        if (ov == 1) {
            if (op == 6 && v > 0)
                job->opt_maxit = v;
            else if (op == 7) {
                if (v < -1)
                    return gjf_fail(rd, "unsupported IOp value: 1/7");
                job->opt_conv = v < 0 ? 1.0 / 600.0 : v ? (double)v / 1000000.0 : 0.0;
            } else if (op == 8 && v > 0)
                job->opt_maxstep = 0.01 * (double)v;
            else if (op == 9) {
                if (v == 1 || v == 10)
                    job->opt_hess_upd = 1;
                else if (v == 2 || v == 3)
                    job->opt_hess_upd = 2;
                else if (v == 0)
                    job->opt_hess_upd = 0;
            } else if (op == 10) {
                if (v == 4 || v == 7)
                    job->opt_calcfc = 1;
                else if (v == 5)
                    job->opt_calcfc = 2;
                else if (v == 0)
                    job->opt_calcfc = 0;
            } else if (op == 11) {
                if (v == 1)
                    job->opt_cart = 1;
                else if (v == 0 || v == 2)
                    job->opt_cart = 0;
                else if (v == 3)
                    job->gic = 1;
            } else if (op == 18 && v > 0)
                job->opt_ts = 1;
            else if (op == 20 && v > 0)
                job->irc_stepsize = 0.01 * (double)v;
            else if (op == 29 && v > 0)
                job->irc_maxpoints = v;
            else if (op == 38 && v > 0)
                job->opt_noeigentest = 1;
        }
        /* Overlay 2: Symmetry & Orientation */
        else if (ov == 2) {
            if (op == 9 && v > 0)
                job->iop_print_dist = v;
            else if (op == 15) {
                if (v == 3)
                    rt->nosymm = 1;
                else if (v == 0)
                    rt->nosymm = 0;
            } else if (op == 40 && v == 1)
                rt->nosymm = 1;
        }
        /* Overlay 3: Basis, Integrals, DFT, Dispersion, Relativistic */
        else if (ov == 3) {
            if (op == 5 && rt->basis < 0 && v > 0) {
                /* Standard Gaussian L301 basis codes when no route basis is given */
                if (v == 1)
                    rt->basis = 0; /* STO-3G */
            } else if (op == 6) {
                const int d = v % 10;
                if (d == 1)
                    rt->pure = 1, rt->cart = 0;
                else if (d == 2)
                    rt->cart = 1, rt->pure = 0;
            } else if ((op == 25 || op == 27) && v > 0)
                job->int_acc2e = pow(10.0, -(double)v);
            else if (op == 32 && v == 2)
                job->int_basistransform = 1e-8;
            else if (op == 59 && v > 0)
                job->int_basistransform = pow(10.0, -(double)v);
            else if (op == 74 && v != 0) {
                if (v == 100)
                    job->func = GJF_SVWN5, rt->method = 1;
                else if (v == -4 || v == 402)
                    job->func = GJF_BLYP, rt->method = 1;
                else if (v == -5 || v == 401)
                    job->func = GJF_B3LYP, rt->method = 1;
                else if (v == -9 || v == 101)
                    job->func = GJF_PBE, rt->method = 1;
                else if (v == -10)
                    job->func = GJF_PBE0, rt->method = 1;
                else if (v == -13)
                    job->func = GJF_BP86, rt->method = 1;
            } else if (op == 75 && v > 0) {
                if (v == 1 || v <= 55000)
                    job->grid_lvl = (v >= 1 && v <= 4) ? v : 1;
                else if (v <= 80000)
                    job->grid_lvl = 2;
                else if (v <= 120000)
                    job->grid_lvl = 3;
                else
                    job->grid_lvl = 4;
            } else if (op == 76) {
                v376 = v, has376 = 1, has_xc = 1;
            } else if (op == 77) {
                v377 = v, has377 = 1, has_xc = 1;
            } else if (op == 78) {
                v378 = v, has378 = 1, has_xc = 1;
            } else if (op == 93) {
                job->rel = v > 0 ? 1 : 0;
            } else if (op == 107) {
                v3107 = v, has3107 = 1, has_xc = 1;
            } else if (op == 108) {
                v3108 = v, has3108 = 1, has_xc = 1;
            } else if (op == 119) {
                v3119 = v, has3119 = 1, has_xc = 1;
            } else if (op == 124) {
                if (v == 1 || v == 3 || v == 30)
                    job->disp = 1, job->disp_ovr_mask |= 16;
                else if (v == 4 || v == 40)
                    job->disp = 2, job->disp_ovr_mask |= 16;
                else if (v < 0 || v == 10)
                    job->disp = 0, job->disp_ovr_mask |= 16;
            } else if (op == 125 && v > 0) {
                job->disp_s6 = decode_disp_s6(v);
                job->disp_ovr_mask |= 1;
            } else if (op == 130) {
                v3130 = v, has3130 = 1, has_xc = 1;
            } else if (op == 131) {
                v3131 = v, has3131 = 1, has_xc = 1;
            } else if (op == 174 && v > 0) {
                job->disp_s6 = (double)v * 1e-6;
                job->disp_ovr_mask |= 1;
            } else if (op == 175 && v >= 0) {
                job->disp_s8 = (double)v * 1e-6;
                job->disp_ovr_mask |= 2;
            } else if (op == 176 && v > 0) {
                job->disp_a1 = (double)v * 1e-6;
                job->disp_ovr_mask |= 4;
            } else if (op == 177 && v > 0) {
                job->disp_a2 = (double)v * 1e-6;
                job->disp_ovr_mask |= 8;
            }
        }
        /* Overlay 4: Initial Guess */
        else if (ov == 4) {
            if (op == 5) {
                if (v == 1 || v == 7)
                    job->guess_read = 1;
                else if (v >= 2 && v <= 5)
                    job->guess_mode = v;
            } else if (op == 6) {
                if (v == 1)
                    job->guess_mix = 1;
                else if (v == 2)
                    job->guess_alter = 1;
            } else if (op == 7 && v > 0) {
                job->scf_maxit = 1;
            } else if (op == 35 && v > 0) {
                job->scf_fermi = (double)v;
            }
        }
        /* Overlay 5: SCF */
        else if (ov == 5) {
            if (op == 6 && v > 0)
                job->scf_conv = pow(10.0, -(double)v);
            else if (op == 7 && v > 0)
                job->scf_maxit = v;
            else if (op == 8) {
                if (v == 1)
                    job->scf_qc = 2;
                else if (v == 2 || v == 3)
                    job->scf_qc = 1;
                else if (v == 0 || v == 4)
                    job->scf_qc = 0;
            } else if (op == 13)
                job->scf_noconv = v == 1 ? 1 : 0;
            else if (op == 14 && v > 0)
                job->scf_vshift = (double)v * 1e-3;
            else if (op == 22)
                job->scf_diis_mode = v == 1 ? 1 : (v == 2 ? 2 : 0);
            else if (op == 32 && v >= 2)
                job->scf_diis_max = v;
            else if (op == 38) {
                if (v == 1)
                    job->tight = 1;
                else if (v == 2)
                    job->scf_conv = 1e-6;
                else if (v == 3)
                    job->scf_conv = 1e-3;
            } else if (op == 87 && v > 0)
                job->scf_fermi = (double)v;
            else if (op == 98 && v > 0) {
                rt->stab = 1;
                if (v >= 2)
                    job->stab_opt = 1;
            }
        }
        /* Overlay 6: Population, Properties, Exports, Localization */
        else if (ov == 6) {
            if (op == 7) {
                if (v == 1)
                    job->pop_level = -1; /* None */
                else if (v == 2)
                    job->pop_level = 1; /* Minimal */
                else if (v == 3)
                    job->pop_level = 2, job->pop_mo = 1; /* Full */
                else
                    job->pop_level = 0; /* Regular */
            } else if (op == 28) {
                if (v == 1)
                    job->prop_flags |= 64; /* MK */
                else if (v == 2)
                    job->prop_flags |= 32; /* ChelpG */
            } else if (op == 72) {
                if (v == 1)
                    job->prop_flags |= 128; /* Hirshfeld */
                else if (v == 2)
                    job->prop_flags |= 256; /* CM5 */
            } else if (op == 79 && v >= 1 && v <= 3) {
                job->out_wfn = v;
            } else if (op == 80 && v > 0) {
                job->prop_flags |= 2048; /* Boys */
            }
        }
        /* Overlay 7: Forces, Hessians, Frequencies, Thermo */
        else if (ov == 7) {
            if (op == 10 && v > 0)
                job->temp = (double)v;
            else if (op == 11 && v > 0)
                job->press = (double)v;
            else if (op == 12 && v > 0)
                job->freq_scale = (double)v / 10000.0;
            else if (op == 25 && v > 0)
                job->cphf_conv = pow(10.0, -(double)v);
            else if (op == 27 && v > 0)
                job->cphf_maxit = v;
            else if (op == 33) {
                if (v < 0)
                    job->freq_noprint_fc = 1;
                else if (v >= 1)
                    job->level = GJF_VERBOSE;
            } else if (op == 40) {
                if (v == 1)
                    job->raman = 1;
                else if (v < 0)
                    job->raman = -1;
            } else if (op == 116 && v > 0) {
                job->freq_hpmodes = 1;
            }
        }
        /* Overlay 8: MO Transform & Frozen Core */
        else if (ov == 8) {
            if (op == 6) {
                if (v == 1)
                    rt->full = 1;
                else if (v == 0 || v == 2)
                    rt->full = 0;
            } else if (op == 11 && v > 0 && job->int_acc2e == 0.0)
                job->int_acc2e = pow(10.0, -(double)v);
        }
        /* Overlay 9: Post-HF, TD-DFT, EOM */
        else if (ov == 9) {
            if (op == 6 && v > 0)
                job->cc_maxcyc = v, job->eom_maxcyc = v, job->td_maxit = v;
            else if (op == 7 && v > 0)
                job->cc_tol = pow(10.0, -(double)v), job->eom_conv = pow(10.0, -(double)v);
            else if (op == 28 && v > 0)
                rt->nstates = v;
            else if (op == 40 && v > 0)
                job->td_print_cut = pow(10.0, -(double)v);
            else if (op == 41 && v > 0)
                rt->root = v;
            else if (op == 42 && v > 0)
                job->td_conv = pow(10.0, -(double)v);
            else if (op == 44 && v >= 0 && v <= 2)
                rt->spin = v;
            else if (op == 73) {
                if (v == 1)
                    rt->tda = 1, rt->td = 0;
                else if (v == 0 && rt->tda)
                    rt->tda = 0, rt->td = 1;
            } else if (op == 74 && v > 0)
                rt->nstates = v;
        }
        /* Overlay 10: CPHF, NMR, PCM/SCRF */
        else if (ov == 10) {
            if (op == 6 && v > 0)
                job->cphf_conv = pow(10.0, -(double)v);
            else if (op == 7 && v > 0)
                job->cphf_maxit = v;
            else if (op == 18) {
                if (v == 1)
                    job->cpcm = 1;
                else if (v == 2)
                    job->smd = 1;
            } else if (op == 46 && v > 0)
                job->prop_flags |= 1; /* NMR=GIAO */
        }
        /* Overlay 11: 2e Integral Derivatives */
        else if (ov == 11) {
            if (op == 42 && v > 0)
                job->int_acc2e = pow(10.0, -(double)v);
        }
        /* Overlay 99: Archive & Termination */
        else if (ov == 99) {
            if (op == 5)
                job->no_archive = (v == 0) ? 1 : 0;
        }
    }

    /* Overlay 3 custom DFT functional resolution: 3/76, 3/77, 3/78, 3/107, 3/108, 3/119, 3/130, 3/131 */
    if (has_xc) {
        if (!is_dft_remixable(job->func))
            return gjf_fail(rd, "IOp(3/76..3/131) requires a DFT functional");
        if (job->oniom_layers)
            return gjf_fail(rd, "IOp with ONIOM is not supported");
        if ((has376 && v376 < 0) || (has377 && v377 < 0) || (has378 && v378 < 0) || (has3107 && v3107 < 0)
            || (has3108 && v3108 < 0) || (has3119 && v3119 < 0) || (has3130 && v3130 < 0) || (has3131 && v3131 < 0))
            return gjf_fail(rd, "unsupported negative Overlay 3 XC IOp value");

        /* Gaussian GetDFT formula:
         * 3/76 = MMMMMNNNNN -> P1 = MMMMM/10000 (DFT X scale), P2 = NNNNN/10000 (HF X)
         * 3/77 = MMMMMNNNNN -> P3 = MMMMM/10000 (non-local GGA X), P4 = NNNNN/10000 (local Slater X)
         * 3/78 = MMMMMNNNNN -> P5 = MMMMM/10000 (non-local GGA C), P6 = NNNNN/10000 (local C) */
        const double p1 = has376 ? (double)(v376 / 100000) / 10000.0 : 1.0;
        const double p2 = has3130 ? (double)(v3130 % 100000) / 10000.0
            : has376              ? (double)(v376 % 100000) / 10000.0
                                  : 0.0;
        const double p3 = has377 ? (double)(v377 / 100000) / 10000.0 : 1.0;
        const double p4 = has377 ? (double)(v377 % 100000) / 10000.0 : 1.0;
        const double p5 = has378 ? (double)(v378 / 100000) / 10000.0 : 1.0;
        const double p6 = has378 ? (double)(v378 % 100000) / 10000.0 : 1.0;

        job->iop_hfx = p2;
        if (job->func == GJF_SVWN5) {
            job->iop_dfx[0] = job->iop_dfx[1] = p1 * p4;
            job->iop_dfx[2] = job->iop_dfx[3] = p6;
        } else {
            job->iop_dfx[0] = p1 * p4;
            job->iop_dfx[1] = p1 * p3;
            job->iop_dfx[2] = p6;
            job->iop_dfx[3] = p5;
        }
        if (has3107) {
            const int hi = v3107 / 100000, lo = v3107 % 100000;
            job->iop_omega = (lo ? (double)lo : (double)hi) / 10000.0;
        } else if (has3108) {
            const int hi = v3108 / 100000, lo = v3108 % 100000;
            job->iop_omega = (lo ? (double)lo : (double)hi) / 10000.0;
        }
        if (has3119) {
            job->iop_lr_hfx = (double)(v3119 / 100000) / 10000.0;
            job->iop_sr_hfx = (double)(v3119 % 100000) / 10000.0;
        }
        if (has3131)
            job->iop_pt2 = decode_pt2(v3131);
        job->iop_custom = 1;
    }

    return 0;
}
