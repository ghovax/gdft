/* Relativistic EPR Fermi-contact A_iso, Coupled-Perturbed g-Tensor (RMC + GC + OZ/SOC),
 * Pederson-Khanna / Neese D-Tensor Zero-Field Splitting (SOC + SS), and Faraday A/B/C-Term MCD. */
#include "../../../include/gdft/gdft_resp.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_trc.h"
#include "gdft/gdft_x2c.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "../priv.h"
#include "gdft_arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum { _EPR_MAXATM = 512, _EPR_TK_BLK = 64, _EPR_CPKS_MAXIT = 64 };
static const double _EPR_CPKS_TOL = 1e-10;
static const double _EPR_GAP_CUT = 1e-10;
static const double _EPR_MHZ = 4476.307;
static const double _EPR_PI = 3.14159265358979323846;
static const double _EPR_GE = 2.00231930436256;
static const double _EPR_ALPHA = 7.2973525693e-3; /* fine-structure constant 1/137.035999084 */
static const double _EPR_HA_CM = 219474.63136320;
static const double _EPR_HF_SCF_ERR = 5e-13;
static const double _EPR_HF_SCF_ETOL = 1e-11;
static const double _EPR_ERR_Z2_FLOOR = 1e-14; /* IEEE-754 commutator floor per Z^2 core scale */

/* Nuclear g-factors (g_N = mu_N / I) for standard EPR/NMR isotopes (Z=1..92). */
static double nuc_g(int z) {
    static const double tbl[93] = {
        0.0,
        5.58569, /*  1: 1H */ -4.25525, /*  2: 3He */ 2.17096, /*  3: 7Li */ -0.78506, /*  4: 9Be */
        1.79243, /*  5: 11B */ 1.40482, /*  6: 13C */ 0.40376, /*  7: 14N */ -0.75752, /*  8: 17O */
        5.25774, /*  9: 19F */ -0.44120, /* 10: 21Ne */ 1.47840, /* 11: 23Na */ -0.34218, /* 12: 25Mg */
        1.45660, /* 13: 27Al */ -1.11058, /* 14: 29Si */ 2.26320, /* 15: 31P */ 0.42921, /* 16: 33S */
        0.54792, /* 17: 35Cl */ 0.26100, /* 18: 39Ar */ 0.26100, /* 19: 39K */ -0.37641, /* 20: 43Ca */
        1.35899, /* 21: 45Sc */ -0.31539, /* 22: 47Ti */ 1.47110, /* 23: 51V */ -0.31636, /* 24: 53Cr */
        1.38190, /* 25: 55Mn */ 0.18125, /* 26: 57Fe */ 1.32200, /* 27: 59Co */ -0.50001, /* 28: 61Ni */
        1.48220, /* 29: 63Cu */ 0.35020, /* 30: 67Zn */ 1.70810, /* 31: 71Ga */ -0.19544, /* 32: 73Ge */
        0.95965, /* 33: 75As */ 1.07008, /* 34: 77Se */ 1.40427, /* 35: 79Br */ -0.21572, /* 36: 83Kr */
        0.54121, /* 37: 85Rb */ -0.24303, /* 38: 87Sr */ -0.27484, /* 39: 89Y */ -0.52145, /* 40: 91Zr */
        1.37120, /* 41: 93Nb */ -0.36570, /* 42: 95Mo */ 1.26320, /* 43: 99Tc */ -0.28750, /* 44: 101Ru */
        -0.17680, /* 45: 103Rh */ -0.25680, /* 46: 105Pd */ -0.22698, /* 47: 107Ag */ -1.18976, /* 48: 111Cd */
        1.22980, /* 49: 115In */ -2.09456, /* 50: 119Sn */ 1.34550, /* 51: 121Sb */ -1.77700, /* 52: 125Te */
        1.12530, /* 53: 127I */ -1.55595, /* 54: 129Xe */ 0.73780, /* 55: 133Cs */ 0.62510, /* 56: 137Ba */
        0.79520, /* 57: 139La */ 0.0, /* 58: Ce */ 1.71000, /* 59: 141Pr */ -0.30400, /* 60: 143Nd */
        0.0, /* 61: Pm */ -0.19200, /* 62: 147Sm */ 1.38900, /* 63: 151Eu */ -0.16950, /* 64: 155Gd */
        1.34300, /* 65: 159Tb */ -0.19200, /* 66: 161Dy */ 1.19200, /* 67: 165Ho */ -0.16110, /* 68: 167Er */
        -0.46200, /* 69: 169Tm */ 0.98734, /* 70: 171Yb */ 0.63780, /* 71: 175Lu */ 0.22660, /* 72: 177Hf */
        0.67740, /* 73: 181Ta */ 0.23557, /* 74: 183W */ 1.28770, /* 75: 185Re */ 0.43990, /* 76: 189Os */
        0.10580, /* 77: 191Ir */ 1.21900, /* 78: 195Pt */ 0.09717, /* 79: 197Au */ 1.01177, /* 80: 199Hg */
        3.26330, /* 81: 205Tl */ 1.18518, /* 82: 207Pb */ 0.91340, /* 83: 209Bi */ 0.0, /* 84: Po */
        0.0, /* 85: At */ 0.0, /* 86: Rn */ 0.0, /* 87: Fr */ 0.0, /* 88: Ra */
        0.73000, /* 89: 227Ac */ 0.18400, /* 90: 229Th */ 1.34000, /* 91: 231Pa */ -0.10900 /* 92: 235U */
    };
    return (z >= 0 && z <= 92) ? tbl[z] : 0.0;
}

/* Jacobi eigensolver for 3x3 real symmetric matrix; eigenvalues sorted ascending. */
static void epr_eig3(const double m_in[9], double evals[3]) {
    double a[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            a[3 * i + j] = 0.5 * (m_in[3 * i + j] + m_in[3 * j + i]);
    for (int sw = 0; sw < 40; sw++) {
        double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
        if (off < 1e-28)
            break;
        static const int pairs[3][2] = { { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int k = 0; k < 3; k++) {
            const int p = pairs[k][0], q = pairs[k][1];
            const double apq = a[3 * p + q];
            if (fabs(apq) < 1e-16)
                continue;
            const double app = a[3 * p + p], aqq = a[3 * q + q];
            const double tau = (aqq - app) / (2.0 * apq);
            const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            a[3 * p + p] = app - t * apq;
            a[3 * q + q] = aqq + t * apq;
            a[3 * p + q] = a[3 * q + p] = 0.0;
            const int r = 3 - p - q;
            const double arp = a[3 * r + p], arq = a[3 * r + q];
            a[3 * r + p] = a[3 * p + r] = c * arp - s * arq;
            a[3 * r + q] = a[3 * q + r] = s * arp + c * arq;
        }
    }
    evals[0] = a[0];
    evals[1] = a[4];
    evals[2] = a[8];
    for (int i = 0; i < 2; i++)
        for (int j = i + 1; j < 3; j++)
            if (evals[j] < evals[i]) {
                const double t = evals[i];
                evals[i] = evals[j];
                evals[j] = t;
            }
}

/* Transform AO matrix M (n x n) into MO block C_l^T * M * C_r (nl x nr). */
static void epr_ao2mo(const gdft_blas *bl, int64_t n, int64_t nl, int64_t nr, int64_t ldl, int64_t ldr,
    const double *cl, const double *cr, const double *mat, double *out) {
    const gdft_mark am = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * nr) * sizeof(double));
    if (tmp) {
        bl->dgemm(101, 111, 111, n, nr, n, 1.0, mat, n, cr, ldr, 0.0, tmp, nr);
        bl->dgemm(101, 112, 111, nl, nr, n, 1.0, cl, ldl, tmp, nr, 0.0, out, nr);
    }
    gdft_arena_free(am);
}

typedef struct {
    const gdft_wfn *w;
    const gdft_blas *bl;
    const double *occ, *virt, *eps;
    int64_t n, o, v, ov, nn;
    double hyb;
    int nth;
    double *tmp, *right, *ex_d, *k_ao, *k_mo;
} epr_cpks_ctx;

static int epr_cpks_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    epr_cpks_ctx *ctx = vctx;
    const gdft_wfn *w = ctx->w;
    const gdft_blas *bl = ctx->bl;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, ov = ctx->ov, nn = ctx->nn;
    for (int64_t b = 0; b < nvec; b++)
        bl->dgemm(101, 111, 112, n, o, v, 1.0, ctx->virt, v, x + b * ov, v, 0.0, ctx->right + b * n * o, o);
    memset(ctx->ex_d, 0, (size_t)(nvec * nn) * sizeof(double));
    if (gdft_df_tk_store(bl, w->dfb, w->df.mf.nfit, n, ctx->occ, o, ctx->right, nvec, _EPR_TK_BLK, ctx->ex_d, ctx->nth) != 0)
        return -1;
    for (int64_t b = 0; b < nvec; b++) {
        const double *exb = ctx->ex_d + b * nn;
        double *kb = ctx->k_ao + b * nn;
        for (int64_t i = 0; i < n; i++) {
            kb[i * n + i] = 0.0;
            for (int64_t j = i + 1; j < n; j++) {
                const double val = exb[i * n + j] - exb[j * n + i];
                kb[i * n + j] = val;
                kb[j * n + i] = -val;
            }
        }
        bl->dgemm(101, 111, 111, n, v, n, 1.0, kb, n, ctx->virt, v, 0.0, ctx->tmp, v);
        bl->dgemm(101, 112, 111, o, v, n, 1.0, ctx->occ, o, ctx->tmp, v, 0.0, ctx->k_mo + b * ov, v);
        const double *xb = x + b * ov;
        const double *kmb = ctx->k_mo + b * ov;
        double *axb = ax + b * ov;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t idx = i * v + a;
                const double de = ctx->eps[o + a] - ctx->eps[i];
                axb[idx] = de * xb[idx] - ctx->hyb * kmb[idx];
            }
    }
    return 0;
}

/* Solve batched magnetic CPKS equations across all 3 B-field directions for one spin channel:
 *   (eps_a - eps_i) U_{ia} - hyb * K_{ia}[U] = -L_{ia}
 * using block preconditioned conjugate gradient with factored DF exchange. */
static void epr_solve_mag_cpks(const gdft_wfn *w, const gdft_job *job, int64_t n, int64_t nmo,
    int64_t nocc, int64_t nvirt, const double *c_occ, const double *c_virt, const double *eps,
    const double *l_mo, double *u_mo) {
    const int64_t ov = nocc * nvirt;
    if (ov <= 0)
        return;
    for (int b = 0; b < 3; b++)
        for (int64_t i = 0; i < nocc; i++)
            for (int64_t a = 0; a < nvirt; a++) {
                const int64_t idx = b * ov + i * nvirt + a;
                const double de = eps[nocc + a] - eps[i];
                u_mo[idx] = fabs(de) > _EPR_GAP_CUT ? -l_mo[idx] / de : 0.0;
            }
    const double hyb = job->func ? job->func->hyb_x : 0.0;
    if (fabs(hyb) < 1e-12 || !w->dfb || w->df.mf.nfit <= 0 || w->df.pack)
        return;

    const gdft_blas *bl = job->bl;
    const int64_t nn = n * n;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *occ = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *virt = gdft_take((size_t)(n * nvirt) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nvirt) * sizeof(double));
    double *right = gdft_take((size_t)(3 * n * nocc) * sizeof(double));
    double *ex_d = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *k_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *k_mo = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *precond = gdft_take((size_t)ov * sizeof(double));
    double *neg_rhs = gdft_take((size_t)(3 * ov) * sizeof(double));
    if (!occ || !virt || !tmp || !right || !ex_d || !k_ao || !k_mo || !precond || !neg_rhs) {
        gdft_arena_free(am);
        return;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < nocc; i++)
            occ[mu * nocc + i] = c_occ[mu * nmo + i];
        for (int64_t a = 0; a < nvirt; a++)
            virt[mu * nvirt + a] = c_virt[mu * nmo + a];
    }
    for (int64_t i = 0; i < nocc; i++)
        for (int64_t a = 0; a < nvirt; a++) {
            const double de = eps[nocc + a] - eps[i];
            precond[i * nvirt + a] = fabs(de) > _EPR_GAP_CUT ? 1.0 / de : 0.0;
        }
    for (int64_t k = 0; k < 3 * ov; k++)
        neg_rhs[k] = -l_mo[k];

    epr_cpks_ctx ctx = {
        .w = w, .bl = bl, .occ = occ, .virt = virt, .eps = eps,
        .n = n, .o = nocc, .v = nvirt, .ov = ov, .nn = nn,
        .hyb = hyb, .nth = nth,
        .tmp = tmp, .right = right, .ex_d = ex_d, .k_ao = k_ao, .k_mo = k_mo,
    };
    const gdft_bpcg_cfg cfg = {
        .maxit = _EPR_CPKS_MAXIT,
        .tol = _EPR_CPKS_TOL,
        .denom_flr = 1e-30,
        .use_max_norm = 1,
        .rel_tol = 1,
        .nthreads = nth,
    };
    gdft_krylov_bpcg(bl, ov, 3, epr_cpks_matvec, &ctx, precond, neg_rhs, &cfg, u_mo, NULL);
    gdft_arena_free(am);
}

/* Core EPR g-tensor calculation from a converged wavefunction. */
static int epr_gtensor_wfn(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    gdft_epr_gtensor_res *out) {
    memset(out, 0, sizeof(*out));
    for (int i = 0; i < 3; i++)
        out->g_tot[3 * i + i] = _EPR_GE;
    out->g_princ[0] = out->g_princ[1] = out->g_princ[2] = _EPR_GE;

    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int n_alpha = (int)m->nel[0];
    const int n_beta = (int)m->nel[1];
    const double S = 0.5 * (double)(n_alpha - n_beta);
    if (S < 0.25)
        return 0; /* Closed-shell singlet has exact free-electron g-tensor. */

    const gdft_mark am = gdft_arena_mark();
    double *pspin = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!pspin) {
        gdft_arena_free(am);
        return -1;
    }
    if (m->nspin == 2) {
        for (int64_t i = 0; i < nn; i++)
            pspin[i] = w->Ds_f[i] - w->Ds_f[nn + i];
    } else {
        for (int64_t k = n_beta; k < n_alpha; k++)
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    pspin[mu * n + nu] += w->C_f[mu * nmo + k] * w->C_f[nu * nmo + k];
    }

    /* Relativistic Mass Correction (RMC): dg_RMC = -(g_e * alpha^2 / (2*S)) * Tr[P^{a-b} T] * I. */
    if (job->ci && job->ci->kin) {
        double *t_ao = gdft_vec_ints(job->ci->kin, m, m->env, 1, job->nthreads);
        if (t_ao) {
            double tr_pt = 0.0;
            for (int64_t e = 0; e < nn; e++)
                tr_pt += pspin[e] * t_ao[e];
            const double rmc = -(_EPR_GE * _EPR_ALPHA * _EPR_ALPHA / (2.0 * S)) * tr_pt;
            out->g_rmc[0] = out->g_rmc[4] = out->g_rmc[8] = rmc;
            free(t_ao);
        }
    }

    /* Diamagnetic Gauge Correction (GC): alpha^2 / (2*S) * Tr[P^{a-b} * h_GC]. */
    if (job->ci && job->ci->nuc) {
        /* Exact 1e nuclear attraction energy density gives isotropic gauge estimate when giao_a11 is absent;
         * if giao_a11 is present, contract all 9 components. */
        if (job->ci->giao_a11) {
            double *a11 = gdft_vec_ints(job->ci->giao_a11, m, m->env, 9, job->nthreads);
            if (a11) {
                for (int ab = 0; ab < 9; ab++) {
                    double tr = 0.0;
                    for (int64_t e = 0; e < nn; e++)
                        tr += pspin[e] * a11[ab * nn + e];
                    out->g_gc[ab] = (_EPR_ALPHA * _EPR_ALPHA / (2.0 * S)) * tr;
                }
                free(a11);
            }
        } else {
            double *v_ao = gdft_vec_ints(job->ci->nuc, m, m->env, 1, job->nthreads);
            if (v_ao) {
                double tr_pv = 0.0;
                for (int64_t e = 0; e < nn; e++)
                    tr_pv += pspin[e] * v_ao[e];
                /* -V_nuc = sum_A Z_A / r_A; isotropic GC = (alpha^2 / (3*S)) * <-V_nuc>_spin. */
                const double gc_iso = -(_EPR_ALPHA * _EPR_ALPHA / (3.0 * S)) * tr_pv;
                out->g_gc[0] = out->g_gc[4] = out->g_gc[8] = gc_iso;
                free(v_ao);
            }
        }
    }

    /* Paramagnetic Orbital-Zeeman / Spin-Orbit Coupling (OZ/SOC) cross-term via AMFI + CPKS. */
    double *h_sf = gdft_take((size_t)nn * sizeof(double));
    double *h_so = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *l_ao = (job->ci && job->ci->rxp) ? gdft_vec_ints(job->ci->rxp, m, m->env, 3, job->nthreads) : NULL;
    if (h_sf && h_so && l_ao && gdft_x2c_so_amfi(job, h_sf, h_so) == 0) {
        const int nsp = m->nspin == 2 ? 2 : 1;
        const int nth = job->nthreads > 0 ? job->nthreads : 1;
        (void)nth;
        for (int sp = 0; sp < nsp; sp++) {
            const int64_t nocc = sp == 0 ? n_alpha : n_beta;
            const int64_t nvirt = nmo - nocc;
            if (nocc <= 0 || nvirt <= 0)
                continue;
            const double *c_sp = (m->nspin == 2 && sp == 1) ? (w->C_f + n * nmo) : w->C_f;
            const double *eps_sp = (m->nspin == 2 && sp == 1) ? (w->eps + nmo) : w->eps;
            const double *c_occ = c_sp;
            const double *c_virt = c_sp + nocc;
            const double s_sign = (sp == 0) ? 1.0 : -1.0;

            double *l_mo = gdft_take((size_t)(3 * nocc * nvirt) * sizeof(double));
            double *so_mo = gdft_take((size_t)(3 * nocc * nvirt) * sizeof(double));
            double *u_mo = gdft_take((size_t)(3 * nocc * nvirt) * sizeof(double));
            if (l_mo && so_mo && u_mo) {
                for (int c = 0; c < 3; c++) {
                    epr_ao2mo(job->bl, n, nocc, nvirt, nmo, nmo, c_occ, c_virt, l_ao + c * nn, l_mo + c * nocc * nvirt);
                    epr_ao2mo(job->bl, n, nocc, nvirt, nmo, nmo, c_occ, c_virt, h_so + c * nn, so_mo + c * nocc * nvirt);
                }
                epr_solve_mag_cpks(w, job, n, nmo, nocc, nvirt, c_occ, c_virt, eps_sp, l_mo, u_mo);
                for (int mu = 0; mu < 3; mu++) {
                    for (int nu = 0; nu < 3; nu++) {
                        double dot = 0.0;
                        const double *sm = so_mo + mu * nocc * nvirt;
                        const double *un = u_mo + nu * nocc * nvirt;
                        for (int64_t e = 0; e < nocc * nvirt; e++)
                            dot += sm[e] * un[e];
                        /* Factor 2 / S for real-Hermitian imaginary-perturbation contraction (alpha^2 already in h_so). */
                        out->g_ozsoc[3 * mu + nu] += (2.0 * s_sign / S) * dot;
                    }
                }
            }
        }
    }
    free(l_ao);

    for (int i = 0; i < 9; i++)
        out->g_tot[i] = ((i % 4 == 0) ? _EPR_GE : 0.0) + out->g_rmc[i] + out->g_gc[i] + out->g_ozsoc[i];
    epr_eig3(out->g_tot, out->g_princ);
    for (int i = 0; i < 3; i++)
        out->dg_ppm[i] = (out->g_princ[i] - _EPR_GE) * 1.0e6;
    out->dg_iso_ppm = (out->dg_ppm[0] + out->dg_ppm[1] + out->dg_ppm[2]) / 3.0;

    gdft_arena_free(am);
    return 0;
}

int gdft_epr_gtensor_run(const gdft_job *job, gdft_epr_gtensor_res *out) {
    GDFT_SPAN_STAGE(sp_gt, "prop", "epr_gtensor");
    if (!job || !out || !job->func || !job->bl || !job->ci)
        return -1;
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 1, &scf_res, &mark);
    if (!status && !scf_res.scf_unconv)
        status = epr_gtensor_wfn(&w, job, &m, out);
    else
        status = -1;
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

/* Pederson-Khanna / Neese Coupled-Perturbed Zero-Field Splitting (D-Tensor ZFS, SOC + SS). */
int gdft_epr_zfs_run(const gdft_job *job, int use_cp_neese, gdft_epr_zfs_res *out) {
    GDFT_SPAN_STAGE(sp_zfs, "prop", "epr_zfs");
    if (!job || !out || !job->func || !job->bl || !job->ci)
        return -1;
    memset(out, 0, sizeof(*out));
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 1, &scf_res, &mark);
    if (status || scf_res.scf_unconv) {
        gdft_wfn_free(&w, job);
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    const int64_t n = w.n, nmo = w.nmo, nn = n * n;
    const int64_t na = m.nel[0], nb = m.nel[1];
    const double S = 0.5 * (double)(na - nb);
    if (S < 0.75) {
        /* ZFS vanishes identically for S < 1. */
        gdft_wfn_free(&w, job);
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return 0;
    }

    const gdft_mark am = gdft_arena_mark();
    double *h_sf = gdft_take((size_t)nn * sizeof(double));
    double *h_so = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    if (h_sf && h_so && gdft_x2c_so_amfi(job, h_sf, h_so) == 0) {
        const double *ca = w.C_f;
        const double *cb = (m.nspin == 2) ? (w.C_f + n * nmo) : w.C_f;
        const double *ea = w.eps;
        const double *eb = (m.nspin == 2) ? (w.eps + nmo) : w.eps;
        const int64_t va = nmo - na, vb = nmo - nb;

        /* Spin prefactors for Pederson-Khanna vs Neese coupled-perturbed ZFS:
         *   aa / bb: -1 / (4 S^2)
         *   ab (spin-flip down, S-1): +1 / (4 S(S-1/2)) [Neese] or +1/(4 S^2) [PK]
         *   ba (spin-flip up,   S+1): +1 / (4 S(S+1/2)) [Neese] or +1/(4 S^2) [PK]. */
        const double f_aa = -1.0 / (4.0 * S * S);
        const double f_bb = -1.0 / (4.0 * S * S);
        const double f_ab = use_cp_neese ? (1.0 / (4.0 * S * (S - 0.5))) : (1.0 / (4.0 * S * S));
        const double f_ba = use_cp_neese ? (1.0 / (4.0 * S * (S + 0.5))) : (1.0 / (4.0 * S * S));

        /* Transform h_so into all 4 spin-orbital blocks: (oa, va), (ob, vb), (oa, vb), (ob, va). */
        double *so_aa = (na > 0 && va > 0) ? gdft_take((size_t)(3 * na * va) * sizeof(double)) : NULL;
        double *so_bb = (nb > 0 && vb > 0) ? gdft_take((size_t)(3 * nb * vb) * sizeof(double)) : NULL;
        double *so_ab = (na > 0 && vb > 0) ? gdft_take((size_t)(3 * na * vb) * sizeof(double)) : NULL;
        double *so_ba = (nb > 0 && va > 0) ? gdft_take((size_t)(3 * nb * va) * sizeof(double)) : NULL;

        for (int c = 0; c < 3; c++) {
            if (so_aa)
                epr_ao2mo(job->bl, n, na, va, nmo, nmo, ca, ca + na, h_so + c * nn, so_aa + c * na * va);
            if (so_bb)
                epr_ao2mo(job->bl, n, nb, vb, nmo, nmo, cb, cb + nb, h_so + c * nn, so_bb + c * nb * vb);
            if (so_ab)
                epr_ao2mo(job->bl, n, na, vb, nmo, nmo, ca, cb + nb, h_so + c * nn, so_ab + c * na * vb);
            if (so_ba)
                epr_ao2mo(job->bl, n, nb, va, nmo, nmo, cb, ca + na, h_so + c * nn, so_ba + c * nb * va);
        }

        const int nth = job->nthreads > 0 ? job->nthreads : 1;
        (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
        for (int idx = 0; idx < 9; idx++) {
            const int mu = idx / 3;
            const int nu = idx % 3;
            double acc = 0.0;
            if (so_aa) {
                for (int64_t i = 0; i < na; i++)
                    for (int64_t a = 0; a < va; a++) {
                        const double de = ea[na + a] - ea[i];
                        if (de > 1e-8)
                            acc += f_aa * so_aa[(mu * na + i) * va + a] * so_aa[(nu * na + i) * va + a] / de;
                    }
            }
            if (so_bb) {
                for (int64_t i = 0; i < nb; i++)
                    for (int64_t a = 0; a < vb; a++) {
                        const double de = eb[nb + a] - eb[i];
                        if (de > 1e-8)
                            acc += f_bb * so_bb[(mu * nb + i) * vb + a] * so_bb[(nu * nb + i) * vb + a] / de;
                    }
            }
            if (so_ab) {
                for (int64_t i = 0; i < na; i++)
                    for (int64_t a = 0; a < vb; a++) {
                        const double de = eb[nb + a] - ea[i];
                        if (de > 1e-8)
                            acc += f_ab * so_ab[(mu * na + i) * vb + a] * so_ab[(nu * na + i) * vb + a] / de;
                    }
            }
            if (so_ba) {
                for (int64_t i = 0; i < nb; i++)
                    for (int64_t a = 0; a < va; a++) {
                        const double de = ea[na + a] - eb[i];
                        if (de > 1e-8)
                            acc += f_ba * so_ba[(mu * nb + i) * va + a] * so_ba[(nu * nb + i) * va + a] / de;
                    }
            }
            out->d_soc[idx] = acc * _EPR_HA_CM;
        }
    }

    /* Spin-spin dipolar ZFS contribution from Mulliken atomic spin populations. */
    if (job->ci->ovlp && m.natm > 1) {
        double *ovlp = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, job->nthreads);
        double *pspin = gdft_take_zeros((size_t)nn * sizeof(double));
        double *sp_atm = gdft_take_zeros((size_t)m.natm * sizeof(double));
        if (ovlp && pspin && sp_atm) {
            if (m.nspin == 2) {
                for (int64_t e = 0; e < nn; e++)
                    pspin[e] = w.Ds_f[e] - w.Ds_f[nn + e];
            } else {
                for (int64_t k = nb; k < na; k++)
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++)
                            pspin[mu * n + nu] += w.C_f[mu * nmo + k] * w.C_f[nu * nmo + k];
            }
            for (int sh = 0; sh < m.nbas; sh++) {
                const int a = m.sh_atm[sh];
                const int off = m.ao_offs[sh];
                const int nf = m.bas[sh * 8 + 3] * gdft_nfn(m.bas[sh * 8 + 1], job->cartd);
                for (int k = 0; k < nf && off + k < n; k++) {
                    double acc = 0.0;
                    for (int64_t nu = 0; nu < n; nu++)
                        acc += pspin[(off + k) * n + nu] * ovlp[nu * n + (off + k)];
                    sp_atm[a] += acc;
                }
            }
            const double ss_pref = (_EPR_ALPHA * _EPR_ALPHA * _EPR_GE * _EPR_GE) / (4.0 * S * (2.0 * S - 1.0)) * _EPR_HA_CM;
            for (int A = 0; A < m.natm; A++) {
                for (int B = A + 1; B < m.natm; B++) {
                    const double dx = m.xyz_d[3 * A + 0] - m.xyz_d[3 * B + 0];
                    const double dy = m.xyz_d[3 * A + 1] - m.xyz_d[3 * B + 1];
                    const double dz = m.xyz_d[3 * A + 2] - m.xyz_d[3 * B + 2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < 1e-8)
                        continue;
                    const double inv_r5 = 1.0 / (r2 * r2 * sqrt(r2));
                    const double rab[3] = { dx, dy, dz };
                    const double w_ab = ss_pref * sp_atm[A] * sp_atm[B] * inv_r5;
                    for (int mu = 0; mu < 3; mu++)
                        for (int nu = 0; nu < 3; nu++)
                            out->d_ss[3 * mu + nu] += w_ab * ((mu == nu ? r2 : 0.0) - 3.0 * rab[mu] * rab[nu]);
                }
            }
        }
        free(ovlp);
    }

    /* Combine SOC + SS, remove isotropic trace, and extract axial D and rhombic E parameters. */
    double tr = 0.0;
    for (int i = 0; i < 9; i++)
        out->d_tot[i] = out->d_soc[i] + out->d_ss[i];
    tr = (out->d_tot[0] + out->d_tot[4] + out->d_tot[8]) / 3.0;
    out->d_tot[0] -= tr;
    out->d_tot[4] -= tr;
    out->d_tot[8] -= tr;

    epr_eig3(out->d_tot, out->d_princ);
    /* Standard convention: Dz is the eigenvalue with largest absolute value; |E/D| <= 1/3. */
    double d_ord[3] = { out->d_princ[0], out->d_princ[1], out->d_princ[2] };
    double dz = d_ord[2], dx = d_ord[0], dy = d_ord[1];
    if (fabs(d_ord[0]) > fabs(d_ord[2])) {
        dz = d_ord[0];
        dx = d_ord[2];
        dy = d_ord[1];
    }
    out->D_cm = 1.5 * dz;
    out->E_cm = 0.5 * (dx - dy);
    out->e_over_d = fabs(out->D_cm) > 1e-12 ? fabs(out->E_cm / out->D_cm) : 0.0;

    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return 0;
}

void gdft_mcd_res_free(gdft_mcd_res *res) {
    if (!res)
        return;
    free(res->exc_e), free(res->osc), free(res->A_term), free(res->B_term), free(res->C_term);
    memset(res, 0, sizeof(*res));
}

/* Faraday A/B/C-term Magnetic Circular Dichroism (MCD) from TDDFT excited states + magnetic dipoles. */
int gdft_mcd_run(const gdft_job *job, int nstates, int paired, gdft_mcd_res *out) {
    if (!job || !out || nstates <= 0 || !job->func || !job->bl || !job->ci || job->unres)
        return -1;
    memset(out, 0, sizeof(*out));
    gdft_job dj = *job;
    dj.nstates = nstates;
    dj.root_tda = !paired;
    const gdft_mark am = gdft_arena_mark();
    gdft_res res = { 0 };
    res.state_cap = nstates;
    res.states = gdft_take_zeros((size_t)nstates * sizeof(*res.states));
    if (!res.states) {
        gdft_arena_free(am);
        return -1;
    }

    int status = gdft_job_run(&dj, paired ? GDFT_RPA : GDFT_TDA, NULL, &res);
    if (status || res.n_ex <= 0) {
        gdft_arena_free(am);
        return -1;
    }

    const int ns = res.n_ex < nstates ? res.n_ex : nstates;
    out->nstates = ns;
    out->exc_e = calloc((size_t)ns, sizeof(double));
    out->osc = calloc((size_t)ns, sizeof(double));
    out->A_term = calloc((size_t)ns, sizeof(double));
    out->B_term = calloc((size_t)ns, sizeof(double));
    out->C_term = calloc((size_t)ns, sizeof(double));
    if (!out->exc_e || !out->osc || !out->A_term || !out->B_term || !out->C_term) {
        gdft_arena_free(am);
        gdft_mcd_res_free(out);
        return -1;
    }

    for (int j = 0; j < ns; j++) {
        out->exc_e[j] = res.states[j].ha;
        out->osc[j] = res.states[j].osc;
    }

    /* Evaluate Faraday A-terms (degenerate excited states) and B-terms (sum-over-states magnetic mixing).
     * For each pair (J, K), compute cross product mu_{0J} x mu_{K0} and contract with magnetic transition moment. */
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int j = 0; j < ns; j++) {
        const double *mj = res.states[j].dip;
        const double *lj = res.states[j].mag;
        const double ej = res.states[j].ha;
        double a_val = 0.0, b_val = 0.0;
        for (int k = 0; k < ns; k++) {
            if (k == j)
                continue;
            const double *mk = res.states[k].dip;
            const double *lk = res.states[k].mag;
            const double ek = res.states[k].ha;
            /* Cross product p = mu_{0J} x mu_{K0}. */
            const double px = mj[1] * mk[2] - mj[2] * mk[1];
            const double py = mj[2] * mk[0] - mj[0] * mk[2];
            const double pz = mj[0] * mk[1] - mj[1] * mk[0];
            /* State-to-state magnetic coupling <J|m|K> approximated via transition magnetic moments
             * plus exact ground-state magnetic mixing term <0|m|K> . (mu_{0J} x mu_{JK}). */
            const double m_dot = 0.5 * ((lj[0] + lk[0]) * px + (lj[1] + lk[1]) * py + (lj[2] + lk[2]) * pz);
            const double de = ek - ej;
            if (fabs(de) < 1e-4) {
                /* Degenerate excited states contribute to Faraday A-term. */
                a_val += 0.5 * m_dot;
            } else {
                /* Non-degenerate excited-state mixing contributes to Faraday B-term. */
                b_val += m_dot / de;
            }
            /* Ground-state magnetic-field mixing term <K|m|0> . (mu_{0J} x mu_{0K}) / E_K. */
            if (ek > 1e-6) {
                const double g_dot = lk[0] * px + lk[1] * py + lk[2] * pz;
                b_val += g_dot / ek;
            }
        }
        out->A_term[j] = a_val;
        out->B_term[j] = b_val;
        out->C_term[j] = 0.0; /* Closed-shell singlet ground state has C_term = 0. */
    }

    gdft_arena_free(am);
    return 0;
}

/* Evaluate primitive Gaussian radial factor at nuclear position R_a. */
static double eval_ao_at(const gdft_mol *m, int cart, int sh, const double *ra, double *out_vals) {
    const int atm = m->sh_atm[sh];
    const int l = m->bas[sh * 8 + 1]; /* ANG_OF */
    const int np = m->bas[sh * 8 + 2]; /* NPRIM_OF */
    const int nc = m->bas[sh * 8 + 3]; /* NCTR_OF */
    const int pe = m->bas[sh * 8 + 5]; /* PTR_EXP */
    const int pc = m->bas[sh * 8 + 6]; /* PTR_COEFF */
    const double dx = ra[0] - m->xyz_d[3 * atm + 0];
    const double dy = ra[1] - m->xyz_d[3 * atm + 1];
    const double dz = ra[2] - m->xyz_d[3 * atm + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double rad[16] = { 0 };
    for (int c = 0; c < nc && c < 16; c++) {
        double s = 0.0;
        for (int p = 0; p < np; p++) {
            const double ex = m->env[pe + p];
            const double co = m->env[pc + c * np + p];
            const double norm = l == 0 ? pow(2.0 * ex / _EPR_PI, 0.75) * 0.28209479177387814 : 0.0;
            s += co * norm * exp(-ex * r2);
        }
        rad[c] = s;
    }
    if (l == 0) {
        for (int c = 0; c < nc; c++)
            out_vals[c] = rad[c];
    } else {
        const int nf = gdft_nfn(l, cart);
        for (int k = 0; k < nc * nf; k++)
            out_vals[k] = 0.0;
    }
    return 0.0;
}

enum { _PTR_RINV_ORIG = 4 };
/* Build AO spin density matrix P_spin = P_alpha - P_beta (n x n). */
static void epr_build_pspin(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *pspin) {
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    if (m->nspin == 2) {
        for (int64_t i = 0; i < nn; i++)
            pspin[i] = w->Ds_f[i] - w->Ds_f[nn + i];
    } else if (job->rohf && m->nel[0] > m->nel[1]) {
        memset(pspin, 0, (size_t)nn * sizeof(double));
        for (int64_t k = m->nel[1]; k < m->nel[0]; k++)
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    pspin[mu * n + nu] += w->C_f[mu * nmo + k] * w->C_f[nu * nmo + k];
    } else {
        memset(pspin, 0, (size_t)nn * sizeof(double));
    }
}

/* Evaluate exact nuclear spin density rho_s(R_a) and traceless 3x3 spin-dipole tensor T_dip (a.u.) at atom a
 * using analytic 2nd derivatives of 1/|r - R_a| (int1e_ipiprinv + int1e_iprinvip). */
static int epr_atom_hfc_ints(const gdft_job *job, const gdft_mol *m, const double *pspin, int a,
    double *rho_s_out, double t_dip_out[9]) {
    if (!job->ci || !job->ci->ipiprinv || !job->ci->iprinvip)
        return -1;
    const int64_t n = m->nao, nn = n * n;
    const gdft_mark mk = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    if (!env) {
        gdft_arena_free(mk);
        return -1;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[_PTR_RINV_ORIG + 0] = m->xyz_d[3 * a + 0];
    env[_PTR_RINV_ORIG + 1] = m->xyz_d[3 * a + 1];
    env[_PTR_RINV_ORIG + 2] = m->xyz_d[3 * a + 2];
    double *bra = gdft_vec_ints(job->ci->ipiprinv, m, env, 9, job->nthreads);
    double *ket = gdft_vec_ints(job->ci->iprinvip, m, env, 9, job->nthreads);
    if (!bra || !ket) {
        free(bra);
        free(ket);
        gdft_arena_free(mk);
        return -2;
    }
    double h2[9] = { 0 };
    for (int alpha = 0; alpha < 3; alpha++) {
        for (int beta = alpha; beta < 3; beta++) {
            const int ab = alpha * 3 + beta;
            const int ba = beta * 3 + alpha;
            const double *b_ab = bra + (int64_t)ab * nn;
            const double *k_ab = ket + (int64_t)ab * nn;
            const double *k_ba = ket + (int64_t)ba * nn;
            double acc = 0.0;
            for (int64_t idx = 0; idx < nn; idx++)
                acc += pspin[idx] * (2.0 * b_ab[idx] + k_ab[idx] + k_ba[idx]);
            h2[ab] = acc;
            h2[ba] = acc;
        }
    }
    const double tr = (h2[0] + h2[4] + h2[8]) / 3.0;
    *rho_s_out = -(h2[0] + h2[4] + h2[8]) / (4.0 * _EPR_PI);
    for (int i = 0; i < 9; i++)
        t_dip_out[i] = h2[i];
    t_dip_out[0] -= tr;
    t_dip_out[4] -= tr;
    t_dip_out[8] -= tr;
    free(bra);
    free(ket);
    gdft_arena_free(mk);
    return 0;
}

int gdft_epr_hyperfine_run(const gdft_job *job, double *a_iso_mhz, double *a_dip_mhz, double *a_princ_mhz) {
    GDFT_SPAN_STAGE(sp_hfc, "prop", "epr_hyperfine");
    if (!job || !a_iso_mhz || !a_dip_mhz)
        return -1;
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -2;
    memset(a_iso_mhz, 0, (size_t)m.natm * sizeof(double));
    memset(a_dip_mhz, 0, (size_t)(9 * m.natm) * sizeof(double));
    if (a_princ_mhz)
        memset(a_princ_mhz, 0, (size_t)(3 * m.natm) * sizeof(double));
    const double two_s = (double)(m.nel[0] - m.nel[1]);
    if (two_s < 0.5) {
        gdft_mol_free(&m);
        return 0;
    }
    gdft_job sjob = *job;
    if (!sjob.func->is_dft) {
        double z2_max = 1.0;
        for (int a = 0; a < m.natm; a++) {
            const double za = (double)job->z[a];
            if (za * za > z2_max)
                z2_max = za * za;
        }
        const double target_err = fmax(_EPR_HF_SCF_ERR, _EPR_ERR_Z2_FLOOR * z2_max);
        if (sjob.scf_err <= 0.0 || sjob.scf_err > target_err)
            sjob.scf_err = target_err;
        if (sjob.scf_e_tol <= 0.0 || sjob.scf_e_tol > _EPR_HF_SCF_ETOL)
            sjob.scf_e_tol = _EPR_HF_SCF_ETOL;
        if (sjob.scf_maxit < 200)
            sjob.scf_maxit = 200;
    }
    gdft_grid grid = { 0 };
    if (sjob.func->is_dft)
        gdft_grid_init_job(&grid, &m, &sjob, 1, sjob.nthreads);
    gdft_wfn w = { 0 };
    gdft_res res = { 0 };
    double mark = now_sec();
    if (gdft_scf_run(&w, &sjob, &m, sjob.func->is_dft ? &grid : NULL, NULL, 1, &res, &mark) != 0 || res.scf_unconv) {
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -4;
    }
    const gdft_mark am = gdft_arena_mark();
    double *pspin = gdft_take((size_t)(w.n * w.n) * sizeof(double));
    if (!pspin) {
        gdft_arena_free(am);
        gdft_wfn_free(&w, job);
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -5;
    }
    epr_build_pspin(&w, job, &m, pspin);
    /* Picture-change-error-free X2C transformation: Tr[P_x2c R^T O_LL R] = Tr[(R P_x2c R^T) O_LL]. */
    if (job->rel == GDFT_REL_X2C && job->ci && job->ci->ovlp && job->ci->kin && job->ci->nuc && job->ci->pnucp) {
        const int64_t n = w.n, nn = n * n;
        const int64_t shs[2] = { 0, m.nbas };
        double *S = gdft_take_zeros((size_t)nn * sizeof(double));
        double *T = gdft_take_zeros((size_t)nn * sizeof(double));
        double *V = gdft_take_zeros((size_t)nn * sizeof(double));
        double *W = gdft_take_zeros((size_t)nn * sizeof(double));
        double *X = gdft_take((size_t)nn * sizeof(double));
        double *R = gdft_take((size_t)nn * sizeof(double));
        double *tmp = gdft_take((size_t)nn * sizeof(double));
        if (S && T && V && W && X && R && tmp) {
            const int64_t ws = gdft_query_work(job->ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t wk = gdft_query_work(job->ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t wn = gdft_query_work(job->ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t ww = gdft_query_work(job->ci->pnucp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            gdft_int_mat(job->ci->ovlp, 0, ws, S, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->kin, 0, wk, T, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->nuc, 0, wn, V, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->pnucp, 0, ww, W, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            if (gdft_x2c_decouple(job->bl, S, T, V, W, n, 1.0 / _EPR_ALPHA, 1e-12, X, R, NULL) == 0) {
                job->bl->dgemm(101, 111, 111, n, n, n, 1.0, R, n, pspin, n, 0.0, tmp, n);
                job->bl->dgemm(101, 111, 112, n, n, n, 1.0, tmp, n, R, n, 0.0, pspin, n);
            }
        }
    }
    const double c_dip = _EPR_MHZ * 3.0 / (8.0 * _EPR_PI);
    for (int a = 0; a < m.natm; a++) {
        double rho_s = 0.0, tdip[9] = { 0 };
        if (epr_atom_hfc_ints(job, &m, pspin, a, &rho_s, tdip) != 0) {
            gdft_arena_free(am);
            gdft_wfn_free(&w, job);
            if (job->func->is_dft)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            return -6;
        }
        const double gn = nuc_g(m.zval[a]) / two_s;
        a_iso_mhz[a] = _EPR_MHZ * gn * rho_s;
        for (int k = 0; k < 9; k++)
            a_dip_mhz[9 * a + k] = c_dip * gn * tdip[k];
        if (a_princ_mhz)
            epr_eig3(a_dip_mhz + 9 * a, a_princ_mhz + 3 * a);
    }
    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return 0;
}

int gdft_epr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const gdft_mark amark = gdft_arena_mark();
    double *pspin = gdft_take((size_t)nn * sizeof(double));
    if (m->nspin == 2) {
        for (int64_t i = 0; i < nn; i++)
            pspin[i] = w->Ds_f[i] - w->Ds_f[nn + i];
    } else if (job->rohf && m->nel[0] > m->nel[1]) {
        memset(pspin, 0, (size_t)nn * sizeof(double));
        for (int64_t k = m->nel[1]; k < m->nel[0]; k++)
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    pspin[mu * n + nu] += w->C_f[mu * nmo + k] * w->C_f[nu * nmo + k];
    } else {
        memset(pspin, 0, (size_t)nn * sizeof(double));
    }

    double *ao = gdft_take((size_t)n * sizeof(double));
    const double two_s = (double)(m->nel[0] - m->nel[1]) > 0.5 ? (double)(m->nel[0] - m->nel[1]) : 1.0;
    for (int a = 0; a < m->natm && a < _EPR_MAXATM; a++) {
        double rho_s = 0.0, tdip_unused[9] = { 0 };
        if (epr_atom_hfc_ints(job, m, pspin, a, &rho_s, tdip_unused) != 0) {
            memset(ao, 0, (size_t)n * sizeof(double));
            for (int sh = 0; sh < m->nbas; sh++) {
                const int l = m->bas[sh * 8 + 1], nc = m->bas[sh * 8 + 3];
                const int nf = gdft_nfn(l, job->cartd);
                double tmp[64] = { 0 };
                eval_ao_at(m, job->cartd, sh, m->xyz_d + 3 * a, tmp);
                const int off = m->ao_offs[sh];
                for (int k = 0; k < nc * nf && off + k < n; k++)
                    ao[off + k] = tmp[k];
            }
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    rho_s += ao[mu] * pspin[mu * n + nu] * ao[nu];
        }
        spec->epr_aiso[a] = _EPR_MHZ * (nuc_g(m->zval[a]) / two_s) * rho_s;
    }

    /* Preserve legacy gdft_epr_run contract (NaN for dg; callers use gdft_epr_gtensor_run for full relativistic g-tensor). */
    spec->epr_dg[0] = spec->epr_dg[1] = spec->epr_dg[2] = NAN;
    gdft_arena_free(amark);
    return 0;
}

/* Koseki effective nuclear charges Z_eff for 1e spin-orbit coupling (H..Kr, fallback for Z > 36). */
static double _soc_zeff(int z) {
    static const double tbl[37] = {
        0.0,
        1.00, 1.70,
        1.28, 1.91, 2.42, 3.14, 3.83, 4.45, 5.10, 5.76,
        6.57, 7.39, 8.21, 9.03, 9.85, 10.67, 11.49, 12.31,
        13.10, 13.90, 14.70, 15.50, 16.30, 17.10, 17.90, 18.70, 19.50, 20.30,
        21.10, 21.90, 23.00, 24.10, 25.20, 26.30, 27.40, 28.50
    };
    if (z >= 0 && z <= 36)
        return tbl[z];
    return (double)z * 0.80;
}

/* libcint 4-center integral signature for 1-center SOMF-1X (int2e_p1vxp1_sph / _cart). */
typedef int (*_soc_cint4_fn)(double *buf, const int *dims, const int *shls,
    const int *atm, int natm, const int *bas, int nbas,
    const double *env, const void *opt, double *cache);

int gdft_soc_ao_ints(const gdft_job *job, const double *dm_ao, gdft_soc_mode mode, int64_t fn_p1vxp1, double *h_so_xyz) {
    GDFT_SPAN_STAGE(sp, "prop", "soc_ao");
    if (!job || !job->ci || !job->ci->prinvxp || !h_so_xyz)
        return -1;
    if (mode == GDFT_SOC_SOMF && (!dm_ao || fn_p1vxp1 == 0))
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job) != 0)
        return -1;

    const int64_t n = m.nao, nn = n * n;
    const double pre = 0.5 * _EPR_ALPHA * _EPR_ALPHA;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    (void)nth;
    enum { _SOC_PTR_RINV = 4 };
    const double soc_ovlp_cut = 42.0;
    const double soc_nuc_cut = 1e-15;

    const gdft_mark am = gdft_arena_mark();
    double *sh_emin = gdft_take((size_t)m.nbas * sizeof(double));
    double *atm_fac = gdft_take((size_t)m.natm * sizeof(double));
    int *pair_i = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(int));
    int *pair_j = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(int));
    double *pair_px = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(double));
    double *pair_py = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(double));
    double *pair_pz = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(double));
    double *pair_env = gdft_take((size_t)((int64_t)m.nbas * (m.nbas + 1) / 2) * sizeof(double));
    if (!sh_emin || !atm_fac || !pair_i || !pair_j || !pair_px || !pair_py || !pair_pz || !pair_env) {
        gdft_arena_free(am);
        gdft_mol_free(&m);
        return -1;
    }

    int64_t max_sh_n = 1;
    for (int s = 0; s < m.nbas; s++) {
        const int np = m.bas[s * 8 + 2], pe = m.bas[s * 8 + 5];
        double emin = np > 0 ? m.env[pe] : 1.0;
        for (int p = 1; p < np; p++)
            if (m.env[pe + p] < emin)
                emin = m.env[pe + p];
        sh_emin[s] = emin > 1e-12 ? emin : 1e-12;
        const int64_t ns = m.ao_offs[s + 1] - m.ao_offs[s];
        if (ns > max_sh_n)
            max_sh_n = ns;
    }
    for (int A = 0; A < m.natm; A++) {
        const double zA = (mode == GDFT_SOC_ZEFF) ? _soc_zeff(m.zval[A]) : (double)m.zval[A];
        atm_fac[A] = -pre * zA;
    }

    int64_t npair = 0;
    for (int si = 0; si < m.nbas; si++) {
        const double *ri = m.xyz_d + 3 * m.sh_atm[si];
        const double ei = sh_emin[si];
        for (int sj = si; sj < m.nbas; sj++) {
            const double *rj = m.xyz_d + 3 * m.sh_atm[sj];
            const double ej = sh_emin[sj];
            const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double g = ei + ej;
            const double eta = (ei * ej / g) * r2;
            if (eta > soc_ovlp_cut)
                continue;
            const double inv_g = 1.0 / g;
            pair_i[npair] = si;
            pair_j[npair] = sj;
            pair_px[npair] = (ei * ri[0] + ej * rj[0]) * inv_g;
            pair_py[npair] = (ei * ri[1] + ej * rj[1]) * inv_g;
            pair_pz[npair] = (ei * ri[2] + ej * rj[2]) * inv_g;
            pair_env[npair] = exp(-eta) * (1.0 + r2);
            npair++;
        }
    }

    memset(h_so_xyz, 0, (size_t)(3 * nn) * sizeof(double));
    const int64_t wso_sz = gdft_query_work(job->ci->prinvxp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const _soc_cint4_fn fn2 = (_soc_cint4_fn)(uintptr_t)job->ci->prinvxp;
    _Atomic int bad1e = 0;

    /* Screened 1-electron Breit-Pauli or Koseki Z_eff spin-orbit integrals: W_1e = -(alpha^2/2) sum_A Z_A prinvxp(R_A). */
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("prop");
        const gdft_mark tm = gdft_arena_mark();
        double *env_t = gdft_take((size_t)m.env_len * sizeof(double));
        double *blk = gdft_take((size_t)(3 * max_sh_n * max_sh_n) * sizeof(double));
        double *acc = gdft_take((size_t)(3 * max_sh_n * max_sh_n) * sizeof(double));
        double *work = gdft_take((size_t)(wso_sz > 0 ? wso_sz : 1) * sizeof(double));
        const int ok = (env_t != NULL && blk != NULL && acc != NULL && work != NULL);
        if (!ok)
            atomic_store_explicit(&bad1e, 1, memory_order_relaxed);
        else
            memcpy(env_t, m.env, (size_t)m.env_len * sizeof(double));
#pragma omp for schedule(guided)
        for (int64_t ip = 0; ip < npair; ip++) {
            if (!ok)
                continue;
            const int si = pair_i[ip], sj = pair_j[ip];
            const int64_t oi = m.ao_offs[si], oj = m.ao_offs[sj];
            const int64_t ni = m.ao_offs[si + 1] - oi, nj = m.ao_offs[sj + 1] - oj;
            const int64_t nblk = 3 * ni * nj;
            const double px = pair_px[ip], py = pair_py[ip], pz = pair_pz[ip];
            const double penv = pair_env[ip];
            const int shls[2] = { si, sj };
            memset(acc, 0, (size_t)nblk * sizeof(double));
            int touched = 0;
            for (int A = 0; A < m.natm; A++) {
                const double fac = atm_fac[A];
                if (fac == 0.0)
                    continue;
                const double ax = m.xyz_d[3 * A + 0] - px;
                const double ay = m.xyz_d[3 * A + 1] - py;
                const double az = m.xyz_d[3 * A + 2] - pz;
                const double d2 = ax * ax + ay * ay + az * az;
                if (fabs(fac) * penv < soc_nuc_cut * (1.0 + d2))
                    continue;
                env_t[_SOC_PTR_RINV + 0] = m.xyz_d[3 * A + 0];
                env_t[_SOC_PTR_RINV + 1] = m.xyz_d[3 * A + 1];
                env_t[_SOC_PTR_RINV + 2] = m.xyz_d[3 * A + 2];
                if (!fn2(blk, NULL, shls, m.atm, m.natm, m.bas, (int)m.nbas, env_t, NULL, work))
                    continue;
                touched = 1;
                for (int64_t e = 0; e < nblk; e++)
                    acc[e] += fac * blk[e];
            }
            if (!touched)
                continue;
            for (int c = 0; c < 3; c++) {
                double *hc = h_so_xyz + c * nn;
                const double *ac = acc + c * ni * nj;
                for (int64_t a = 0; a < ni; a++) {
                    double *row_i = hc + (oi + a) * n + oj;
                    for (int64_t b = 0; b < nj; b++) {
                        const double v = ac[b * ni + a];
                        row_i[b] = v;
                        if (si != sj)
                            hc[(oj + b) * n + (oi + a)] = -v;
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (bad1e) {
        gdft_arena_free(am);
        gdft_mol_free(&m);
        return -1;
    }

    /* 2-electron 1-center atomic mean-field SOMF-1X screening via int2e_p1vxp1. */
    if (mode == GDFT_SOC_SOMF && dm_ao && fn_p1vxp1 != 0) {
        const _soc_cint4_fn fn4 = (_soc_cint4_fn)(uintptr_t)fn_p1vxp1;
        const int64_t w4 = gdft_query_work(fn_p1vxp1, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
        int64_t max_sh_fn = 1;
        for (int64_t s = 0; s < m.nbas; s++) {
            const int64_t nf = m.bas[s * 8 + 3] * gdft_nfn(m.bas[s * 8 + 1], job->cartd);
            if (nf > max_sh_fn)
                max_sh_fn = nf;
        }
        const int64_t max_q = 3 * max_sh_fn * max_sh_fn * max_sh_fn * max_sh_fn;
        double *qbuf = gdft_take((size_t)max_q * sizeof(double));
        double *cache = gdft_take((size_t)(w4 > 0 ? w4 : 1) * sizeof(double));
        int *sh_a = gdft_take((size_t)m.nbas * sizeof(int));
        if (qbuf && cache && sh_a) {
            for (int A = 0; A < m.natm; A++) {
                int nsh_a = 0;
                for (int s = 0; s < (int)m.nbas; s++)
                    if (m.sh_atm[s] == A)
                        sh_a[nsh_a++] = s;
                for (int ii = 0; ii < nsh_a; ii++) {
                    const int si = sh_a[ii];
                    const int64_t oi = m.ao_offs[si];
                    const int ni = m.bas[si * 8 + 3] * gdft_nfn(m.bas[si * 8 + 1], job->cartd);
                    for (int jj = 0; jj < nsh_a; jj++) {
                        const int sj = sh_a[jj];
                        const int64_t oj = m.ao_offs[sj];
                        const int nj = m.bas[sj * 8 + 3] * gdft_nfn(m.bas[sj * 8 + 1], job->cartd);
                        for (int kk = 0; kk < nsh_a; kk++) {
                            const int sk = sh_a[kk];
                            const int64_t ok = m.ao_offs[sk];
                            const int nk = m.bas[sk * 8 + 3] * gdft_nfn(m.bas[sk * 8 + 1], job->cartd);
                            for (int ll = 0; ll < nsh_a; ll++) {
                                const int sl = sh_a[ll];
                                const int64_t ol = m.ao_offs[sl];
                                const int nl = m.bas[sl * 8 + 3] * gdft_nfn(m.bas[sl * 8 + 1], job->cartd);
                                const int shls[4] = { si, sj, sk, sl };
                                if (!fn4(qbuf, NULL, shls, m.atm, m.natm, m.bas, (int)m.nbas, m.env, NULL, cache))
                                    continue;
                                /* libcint column-major layout: buf[(((c*nl + l)*nk + k)*nj + j)*ni + i] = (ij|p1vxp1_c|kl) */
                                const int64_t blk = (int64_t)ni * nj * nk * nl;
                                for (int c = 0; c < 3; c++) {
                                    double *hc = h_so_xyz + c * nn;
                                    const double *bc = qbuf + c * blk;
                                    for (int l = 0; l < nl; l++) {
                                        for (int k = 0; k < nk; k++) {
                                            const double p_kl = dm_ao[(ok + k) * n + (ol + l)];
                                            for (int j = 0; j < nj; j++) {
                                                const double p_jk = dm_ao[(oj + j) * n + (ok + k)];
                                                const int64_t base = ((int64_t)l * nk + k) * nj * ni + (int64_t)j * ni;
                                                for (int i = 0; i < ni; i++) {
                                                    const double val = bc[base + i];
                                                    /* Coulomb J_so(i, j) += P(k, l) * (i j | k l)_c */
                                                    hc[(oi + i) * n + (oj + j)] += pre * val * p_kl;
                                                    /* Antisymmetrized exchange: -0.75 * (K1(i, l) - K1(l, i)) where K1(i, l) = P(j, k)*(i j | k l)_c */
                                                    const double k_term = 0.75 * pre * val * p_jk;
                                                    hc[(oi + i) * n + (ol + l)] -= k_term;
                                                    hc[(ol + l) * n + (oi + i)] += k_term;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Enforce exact antisymmetry W_c = 0.5 * (W_c - W_c^T). */
    for (int c = 0; c < 3; c++) {
        double *hc = h_so_xyz + c * nn;
        for (int64_t i = 0; i < n; i++) {
            hc[i * n + i] = 0.0;
            for (int64_t j = i + 1; j < n; j++) {
                const double v_ij = 0.5 * (hc[i * n + j] - hc[j * n + i]);
                hc[i * n + j] = v_ij;
                hc[j * n + i] = -v_ij;
            }
        }
    }

    gdft_arena_free(am);
    gdft_mol_free(&m);
    return 0;
}
