/* Orthogonal, batteries-included C execution and composable workflow engine built on libgdft. */
#include "g16.h"
#include "gdft/gdft_analysis.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_common.h"
#include "../../src/drv/priv.h"
#include "../../src/drv/mp2/priv.h"
#include "gdft/gdft_posthf.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int set_diag(gdft_diag *d, int code, const char *field, const char *msg) {
    if (d) {
        d->code = code;
        snprintf(d->field, sizeof(d->field), "%s", field ? field : "");
        snprintf(d->msg, sizeof(d->msg), "%s", msg ? msg : "");
    }
    return code;
}

static int norm_eq(const char *a, const char *b) {
    if (!a || !b)
        return 0;
    while (*a || *b) {
        while (*a == '-' || *a == '_' || *a == ' ')
            a++;
        while (*b == '-' || *b == '_' || *b == ' ')
            b++;
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return 0;
        if (*a)
            a++;
        if (*b)
            b++;
    }
    return 1;
}

static int resolve_func(const char *name, gjf_func *out) {
    static const struct {
        const char *alias;
        gjf_func id;
    } TBL[] = {
        { "hf", GJF_HF },
        { "lda", GJF_SVWN5 },
        { "lsda", GJF_SVWN5 },
        { "svwn", GJF_SVWN5 },
        { "svwn5", GJF_SVWN5 },
        { "svwn3", GJF_SVWN5 },
        { "lda,vwn", GJF_SVWN5 },
        { "slater,vwn", GJF_SVWN5 },
        { "pbe", GJF_PBE },
        { "pbepbe", GJF_PBE },
        { "pbe,pbe", GJF_PBE },
        { "blyp", GJF_BLYP },
        { "b88,lyp", GJF_BLYP },
        { "bp86", GJF_BP86 },
        { "b88,p86", GJF_BP86 },
        { "olyp", GJF_OLYP },
        { "pw91", GJF_PW91 },
        { "pw91pw91", GJF_PW91 },
        { "b3lyp", GJF_B3LYP },
        { "b3lypg", GJF_B3LYP },
        { "pbe0", GJF_PBE0 },
        { "pbe1pbe", GJF_PBE0 },
        { "pbeh1pbe", GJF_PBE0 },
        { "b3pw91", GJF_B3PW91 },
        { "b3p86", GJF_B3P86 },
        { "o3lyp", GJF_O3LYP },
        { "bhandhlyp", GJF_BHANDHLYP },
        { "bhahlyp", GJF_BHANDHLYP },
        { "camb3lyp", GJF_CAM_B3LYP },
        { "wb97xd", GJF_WB97XD },
        { "b2plyp", GJF_B2PLYP },
        { "b2plypd3", GJF_B2PLYPD3 },
        { "tpss", GJF_TPSS },
        { "tpsstpss", GJF_TPSS },
        { "scan", GJF_SCAN },
        { "r2scan", GJF_R2SCAN },
        { "m06l", GJF_M06L },
        { "tpssh", GJF_TPSSH },
        { "m06", GJF_M06 },
        { "m062x", GJF_M062X },
        { "lcwpbe", GJF_LC_WPBE },
        { "lcwhpbe", GJF_LC_WHPBE },
        { "lcblyp", GJF_LC_BLYP },
        { "hse06", GJF_HSE06 },
        { "hseh1pbe", GJF_HSE06 },
        { "b97d", GJF_B97D },
        { "b97d3", GJF_B97D3 },
        { "mpw1pw91", GJF_MPW1PW91 },
        { "mpw1pbe", GJF_MPW1PBE },
        { "mpw1lyp", GJF_MPW1LYP },
        { "mpw1k", GJF_MPW1K },
        { "bmk", GJF_BMK },
        { "mn15", GJF_MN15 },
        { "mn15l", GJF_MN15L },
        { "m11", GJF_M11 },
        { "m11l", GJF_M11L },
        { "m06hf", GJF_M06HF },
        { "m05", GJF_M05 },
        { "m052x", GJF_M052X },
        { "wb97x", GJF_WB97X },
        { "wb97", GJF_WB97 },
        { "x3lyp", GJF_X3LYP },
        { "sogga11", GJF_SOGGA11 },
        { "sogga11x", GJF_SOGGA11X },
        { "pbe0dh", GJF_PBE0DH },
        { "mpw2plyp", GJF_MPW2PLYP },
    };
    if (!name || !name[0])
        return 0;
    for (size_t i = 0; i < sizeof(TBL) / sizeof(TBL[0]); i++) {
        if (norm_eq(name, TBL[i].alias)) {
            if (out)
                *out = TBL[i].id;
            return 1;
        }
    }
    return 0;
}

int gdft_basis_exists(const char *name) {
    if (!name || !name[0])
        return 0;
    return gjf_basis_key(name) != NULL ? 1 : 0;
}

int gdft_func_exists(const char *name) {
    return resolve_func(name, NULL);
}

int gdft_solvent_exists(const char *name) {
    if (!name || !name[0])
        return 0;
    return gjf_solvent_find(name) != NULL ? 1 : 0;
}

static double calc_enuc(const gdft_mol_spec *mol) {
    double enuc = 0.0;
    for (int i = 0; i < mol->natm; i++) {
        if (mol->ghost && mol->ghost[i])
            continue;
        for (int j = i + 1; j < mol->natm; j++) {
            if (mol->ghost && mol->ghost[j])
                continue;
            const double dx = mol->xyz[3 * i + 0] - mol->xyz[3 * j + 0];
            const double dy = mol->xyz[3 * i + 1] - mol->xyz[3 * j + 1];
            const double dz = mol->xyz[3 * i + 2] - mol->xyz[3 * j + 2];
            enuc += (double)(mol->z[i] * mol->z[j]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    return enuc;
}

typedef struct {
    gjf_job in;
    g16_func *func;
    gdft_job job;
} exec_ctx;

int g16_aux_load(const char *name, const gdft_elem **elems, int *nelem, char *err, size_t cap);

static void exec_ctx_free(exec_ctx *c) {
    if (!c)
        return;
    if (c->func)
        g16_func_close(c->func);
    memset(c, 0, sizeof(*c));
}

static int exec_ctx_build(exec_ctx *c, const gdft_mol_spec *mol, const gdft_scf_cfg *scf, int post_hf,
    gdft_diag *diag) {
    memset(c, 0, sizeof(*c));
    if (mol->natm > GJF_MAXATM)
        return set_diag(diag, GDFT_ERR_PARAM, "natm", "atom count exceeds GJF_MAXATM");

    const int is_gen = (mol->basis && !strncmp(mol->basis, "gen\n", 4)) ? 1 : 0;
    const char *bkey = is_gen ? "gen" : gjf_basis_key(mol->basis);
    if (!bkey) {
        char buf[256];
        snprintf(buf, sizeof(buf), "unknown basis set '%s'", mol->basis ? mol->basis : "");
        return set_diag(diag, GDFT_ERR_BASIS, "basis", buf);
    }

    gjf_func fid = GJF_HF;
    if (scf->method == GDFT_METHOD_RKS || scf->method == GDFT_METHOD_UKS || scf->method == GDFT_METHOD_ROKS) {
        if (!resolve_func(scf->xc, &fid) || fid == GJF_HF) {
            char buf[256];
            snprintf(buf, sizeof(buf), "unknown or non-DFT xc functional '%s'", scf->xc ? scf->xc : "");
            return set_diag(diag, GDFT_ERR_FUNC, "xc", buf);
        }
    } else {
        fid = GJF_HF;
    }

    if (post_hf == 1)
        fid = GJF_MP2;
    else if (post_hf == 2)
        fid = GJF_CCSD;
    else if (post_hf == 3)
        fid = GJF_CCSDT;
    else if (post_hf == 4)
        fid = GJF_CASSCF;
    else if (post_hf == 5)
        fid = GJF_MRCI;
    else if (post_hf == 6)
        fid = GJF_MP3;
    else if (post_hf == 7)
        fid = GJF_MP4;
    else if (post_hf == 8)
        fid = GJF_MP4SDQ;
    else if (post_hf == 9)
        fid = GJF_CISD;
    else if (post_hf == 10)
        fid = GJF_QCISD;
    else if (post_hf == 11)
        fid = GJF_QCISDT;
    else if (post_hf == 12 || post_hf == 14 || post_hf == 15)
        fid = GJF_EOMCCSD;

    c->in.natm = mol->natm;
    c->in.charge = mol->charge;
    c->in.mult = mol->spin + 1;
    c->in.func = fid;
    c->in.basis = bkey;
    c->in.label = is_gen ? ((mol->ecp && mol->ecp[0]) ? "GenECP" : "Gen") : mol->basis;
    if (is_gen) {
        c->in.gen = mol->basis + 4;
        if (mol->ecp && mol->ecp[0]) {
            c->in.ecp = mol->ecp;
            c->in.pseudo = 1;
        }
    }
    c->in.nosymm = 1; /* preserve exact caller coordinate frame (PySCF convention) */
    c->in.unres = (scf->method == GDFT_METHOD_UHF || scf->method == GDFT_METHOD_UKS) ? 1 : 0;
    c->in.rohf = (scf->method == GDFT_METHOD_ROHF || scf->method == GDFT_METHOD_ROKS) ? 1 : 0;
    c->in.cartd = mol->cart ? 1 : 0;
    c->in.scf_qc = scf->qc ? 1 : 0;
    c->in.scf_maxit = scf->max_cycle;
    c->in.scf_fermi = scf->fermi;
    c->in.scf_vshift = scf->level_shift;
    c->in.guess_mix = scf->guess_mix ? 1 : 0;
    c->in.disp = scf->disp;
    if (scf->disp_s6 > 0.0) {
        c->in.disp_s6 = scf->disp_s6;
        c->in.disp_ovr_mask |= 1;
    }
    if (scf->disp_s8 > 0.0) {
        c->in.disp_s8 = scf->disp_s8;
        c->in.disp_ovr_mask |= 2;
    }
    if (scf->disp_a1 > 0.0) {
        c->in.disp_a1 = scf->disp_a1;
        c->in.disp_ovr_mask |= 4;
    }
    if (scf->disp_a2 > 0.0) {
        c->in.disp_a2 = scf->disp_a2;
        c->in.disp_ovr_mask |= 8;
    }
    c->in.rel = scf->rel;
    if (scf->grid_level > 0)
        c->in.grid_lvl = scf->grid_level;
    for (int i = 0; i < 3; i++)
        c->in.efield[i] = scf->efield[i];

    if (scf->solv_model != GDFT_SOLV_NONE) {
        const gjf_solvent *sv = (scf->solvent && scf->solvent[0]) ? gjf_solvent_find(scf->solvent) : NULL;
        if (scf->solvent && scf->solvent[0] && !sv) {
            char buf[256];
            snprintf(buf, sizeof(buf), "unknown solvent '%s'", scf->solvent);
            return set_diag(diag, GDFT_ERR_SOLVENT, "solvent", buf);
        }
        if (!sv)
            sv = gjf_solvent_find("water");
        c->in.solvent = sv;
        c->in.cpcm = (scf->solv_model == GDFT_SOLV_CPCM || scf->solv_model == GDFT_SOLV_DDCOSMO) ? 1 : 0;
        c->in.smd = (scf->solv_model == GDFT_SOLV_SMD) ? 1 : 0;
        if (scf->solv_eps >= 1.0)
            c->in.eps_ovr = scf->solv_eps;
        if (scf->solv_eps_inf >= 1.0)
            c->in.eps_inf_ovr = scf->solv_eps_inf;
    }

    for (int i = 0; i < mol->natm; i++) {
        c->in.z[i] = mol->z[i];
        c->in.ghost[i] = (mol->ghost && mol->ghost[i]) ? 1 : 0;
        c->in.xyz[3 * i + 0] = mol->xyz[3 * i + 0];
        c->in.xyz[3 * i + 1] = mol->xyz[3 * i + 1];
        c->in.xyz[3 * i + 2] = mol->xyz[3 * i + 2];

    }
    if (mol->nchg > 0) {
        if (mol->nchg > GJF_MAXCHG)
            return set_diag(diag, GDFT_ERR_PARAM, "nchg", "external charge count exceeds GJF_MAXCHG");
        c->in.nchg = mol->nchg;
        for (int i = 0; i < mol->nchg; i++) {
            c->in.chg_xyz[3 * i + 0] = mol->chg_xyz[3 * i + 0];
            c->in.chg_xyz[3 * i + 1] = mol->chg_xyz[3 * i + 1];
            c->in.chg_xyz[3 * i + 2] = mol->chg_xyz[3 * i + 2];
            c->in.chg_q[i] = mol->chg_q[i];
        }
    }
    if (mol->n_tv > 0) {
        c->in.n_tv = mol->n_tv;
        c->in.pbc_nk = mol->pbc_nk;
        for (int i = 0; i < 3 * mol->n_tv; i++)
            c->in.tv[i] = mol->tv[i];
    }

    c->func = g16_func_open(fid);
    if (!c->func) {
        char buf[256];
        snprintf(buf, sizeof(buf), "failed to initialize functional '%s'", scf->xc ? scf->xc : "hf");
        return set_diag(diag, GDFT_ERR_FUNC, "xc", buf);
    }

    char ebuf[256] = "";
    const int nthr = scf->nthreads > 0 ? scf->nthreads : 4;
    if (g16_job_init(&c->job, &c->in, c->func, nthr, ebuf, sizeof(ebuf)) != 0) {
        exec_ctx_free(c);
        return set_diag(diag, GDFT_ERR_BASIS, "basis", ebuf[0] ? ebuf : "failed to initialize basis/job");
    }

    if (scf->conv_tol > 0.0)
        c->job.scf_err = scf->conv_tol;
    if (scf->max_cycle > 0)
        c->job.scf_maxit = scf->max_cycle;
    if (scf->grid_prune_tol > 0.0)
        c->job.grid_prune_tol = scf->grid_prune_tol;
    if (scf->xc_ao_cut > 0.0)
        c->job.xc_ao_cut = scf->xc_ao_cut;
    if (scf->xc_dens_cut > 0.0)
        c->job.xc_dens_cut = scf->xc_dens_cut;
    if (scf->xc_fxc_cut > 0.0)
        c->job.xc_fxc_cut = scf->xc_fxc_cut;
    if (scf->scf_e_tol > 0.0)
        c->job.scf_e_tol = scf->scf_e_tol;
    if (scf->diis_space > 0)
        c->job.scf_diis_max = scf->diis_space;
    if (scf->diis_cmax > 0.0)
        c->job.scf_diis_cmax = scf->diis_cmax;
    if (scf->scf_inc_max > 0)
        c->job.scf_inc_max = scf->scf_inc_max;
    if (scf->cosx != 0)
        c->job.cosx = scf->cosx;
    if (scf->dfit_tol > 0.0)
        c->job.dfit_tol = scf->dfit_tol;
    if (scf->dfit_metric_tol > 0.0)
        c->job.dfit_metric_tol = scf->dfit_metric_tol;
    if (scf->dfit_grad_tol > 0.0)
        c->job.dfit_grad_tol = scf->dfit_grad_tol;
    if (scf->cosx_screen_tol > 0.0)
        c->job.cosx_screen_tol = scf->cosx_screen_tol;
    if (scf->becke_cut > 0.0)
        c->job.becke_cut = scf->becke_cut;
    if (mol->ghost)
        c->job.ghost = mol->ghost;
    if (scf->density_fit == 0) {
        c->job.aux = NULL;
        c->job.naux = 0;
    } else if (scf->aux_basis && scf->aux_basis[0]) {
        const gdft_elem *ae = NULL;
        int an = 0;
        if (g16_aux_load(scf->aux_basis, &ae, &an, ebuf, sizeof(ebuf)) != 0) {
            exec_ctx_free(c);
            return set_diag(diag, GDFT_ERR_BASIS, "aux_basis", ebuf[0] ? ebuf : "failed to load auxiliary basis");
        }
        c->job.aux = ae;
        c->job.naux = an;
    }
    c->job.post_hf = post_hf;

    return set_diag(diag, GDFT_OK, "", "");
}

static int fill_mf_ckpt(gdft_mf_res *out, const gdft_mol_spec *mol, const gdft_res *res,
    const gdft_prop *prop, gdft_ckpt *ck, gdft_diag *diag) {
    const int natm = mol->natm;
    const int nao = ck->nao;
    const int nmo = ck->nmo;
    const int unres = (ck->mo_b != NULL) ? 1 : 0;

    int sum_z = 0;
    for (int i = 0; i < natm; i++)
        if (!mol->ghost || !mol->ghost[i])
            sum_z += mol->z[i];
    const int nelec = sum_z - mol->charge;
    const int nalpha = (nelec + mol->spin) / 2;
    const int nbeta = (nelec - mol->spin) / 2;

    out->converged = res->scf_unconv == 0 ? 1 : 0;
    out->iters = res->iters;
    out->nao = nao;
    out->nmo = nmo;
    out->nalpha = nalpha;
    out->nbeta = nbeta;
    out->unres = unres;
    out->natm = natm;
    out->e_tot = res->energy;
    out->e_nuc = calc_enuc(mol);
    out->e_elec = res->energy - out->e_nuc;
    out->e_disp = res->e_disp;
    out->e_solv = res->smd_cds;
    out->s2 = res->s2;
    out->s2a = res->s2a;
    if (prop) {
        out->dip[0] = prop->mom[0];
        out->dip[1] = prop->mom[1];
        out->dip[2] = prop->mom[2];
    }

    const size_t nmo_sz = nmo > 0 ? (size_t)nmo : 1;
    const size_t mo_sz = (nao > 0 && nmo > 0) ? (size_t)nao * (size_t)nmo : 1;
    const size_t dm_sz = nao > 0 ? (size_t)nao * (size_t)nao : 1;

    out->mo_energy = calloc(nmo_sz, sizeof(double));
    out->mo_coeff = calloc(mo_sz, sizeof(double));
    out->mo_occ = calloc(nmo_sz, sizeof(double));
    out->dm = calloc(dm_sz, sizeof(double));
    out->mulliken = calloc((size_t)natm, sizeof(double));
    if (!out->mo_energy || !out->mo_coeff || !out->mo_occ || !out->dm || !out->mulliken)
        return set_diag(diag, GDFT_ERR_ALLOC, "mf", "out of memory allocating mean-field result");

    if (ck->eps && nmo > 0)
        memcpy(out->mo_energy, ck->eps, (size_t)nmo * sizeof(double));
    if (ck->mo && nao > 0 && nmo > 0)
        memcpy(out->mo_coeff, ck->mo, (size_t)nao * (size_t)nmo * sizeof(double));

    if (unres) {
        out->mo_energy_b = calloc(nmo_sz, sizeof(double));
        out->mo_coeff_b = calloc(mo_sz, sizeof(double));
        out->mo_occ_b = calloc(nmo_sz, sizeof(double));
        out->dm_b = calloc(dm_sz, sizeof(double));
        if (!out->mo_energy_b || !out->mo_coeff_b || !out->mo_occ_b || !out->dm_b)
            return set_diag(diag, GDFT_ERR_ALLOC, "mf", "out of memory allocating unrestricted mean-field result");
        if (ck->eps_b && nmo > 0)
            memcpy(out->mo_energy_b, ck->eps_b, (size_t)nmo * sizeof(double));
        if (ck->mo_b && nao > 0 && nmo > 0)
            memcpy(out->mo_coeff_b, ck->mo_b, (size_t)nao * (size_t)nmo * sizeof(double));
        for (int i = 0; i < nmo; i++) {
            out->mo_occ[i] = i < nalpha ? 1.0 : 0.0;
            out->mo_occ_b[i] = i < nbeta ? 1.0 : 0.0;
        }
        if (ck->dens && ck->spin_dens && nao > 0) {
            for (size_t i = 0; i < dm_sz; i++) {
                out->dm[i] = 0.5 * (ck->dens[i] + ck->spin_dens[i]);
                out->dm_b[i] = 0.5 * (ck->dens[i] - ck->spin_dens[i]);
            }
        }
    } else {
        for (int i = 0; i < nmo; i++) {
            if (i < nbeta)
                out->mo_occ[i] = 2.0;
            else if (i < nalpha)
                out->mo_occ[i] = 1.0;
            else
                out->mo_occ[i] = 0.0;
        }
        if (ck->dens && nao > 0)
            memcpy(out->dm, ck->dens, dm_sz * sizeof(double));
    }

    if (prop && prop->cond) {
        for (int a = 0; a < natm; a++) {
            double pop = 0.0;
            for (int b = 0; b < natm; b++)
                pop += prop->cond[a * natm + b];
            const double za = (mol->ghost && mol->ghost[a]) ? 0.0 : (double)mol->z[a];
            out->mulliken[a] = za - pop;
        }
    }

    /* Transfer ownership of in-memory checkpoint into out->ckpt. */
    out->ckpt = *ck;
    memset(ck, 0, sizeof(*ck));
    return set_diag(diag, GDFT_OK, "", "");
}

static int validate_parent_mf(const gdft_mol_spec *mol, const gdft_mf_res *mf, gdft_diag *diag) {
    if (!mf)
        return GDFT_OK;
    if (!mf->converged)
        return set_diag(diag, GDFT_ERR_STATE, "mf", "parent SCF state is not converged");
    if (mf->natm != mol->natm)
        return set_diag(diag, GDFT_ERR_STATE, "mf", "parent SCF state atom count does not match molecule");
    return GDFT_OK;
}

int gdft_exec_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess, gdft_mf_res *out,
    gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mf_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    gdft_ckpt ck = { 0 };
    ctx.job.ck = &ck;
    ctx.job.ck_path = NULL;
    gdft_warm warm = { 0 };
    if (guess && guess->natm == mol->natm && guess->dens && guess->nao > 0) {
        const int is_u = (scf->method == GDFT_METHOD_UHF || scf->method == GDFT_METHOD_UKS);
        const size_t nn = (size_t)guess->nao * (size_t)guess->nao;
        const size_t ns = is_u ? 2 : 1;
        warm.dens = malloc(ns * nn * sizeof(double));
        if (warm.dens) {
            warm.size = (int64_t)(ns * nn);
            if (is_u && guess->spin_dens) {
                for (size_t i = 0; i < nn; i++) {
                    warm.dens[i] = 0.5 * (guess->dens[i] + guess->spin_dens[i]);
                    warm.dens[nn + i] = 0.5 * (guess->dens[i] - guess->spin_dens[i]);
                }
            } else {
                memcpy(warm.dens, guess->dens, nn * sizeof(double));
                if (is_u)
                    memcpy(warm.dens + nn, guess->dens, nn * sizeof(double));
            }
        }
        ctx.job.guess = guess;
    }

    gdft_prop prop = { 0 };
    const int ncap = 4096;
    const size_t na2 = (size_t)mol->natm * (size_t)mol->natm;
    prop.cap = ncap;
    prop.eps = calloc((size_t)ncap, sizeof(double));
    prop.irr = calloc((size_t)ncap, sizeof(int));
    prop.cond = calloc(na2, sizeof(double));
    prop.eps_b = calloc((size_t)ncap, sizeof(double));
    prop.irr_b = calloc((size_t)ncap, sizeof(int));
    prop.spin = calloc(na2, sizeof(double));

    gdft_res res = { 0 };
    res.prop = (prop.eps && prop.irr && prop.cond && prop.eps_b && prop.irr_b && prop.spin) ? &prop : NULL;

    int jrc = (mol->n_tv > 0) ? gdft_pbc_run(&ctx.job, GDFT_SP, &res) : gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
    free(warm.dens);
    if (jrc != 0) {
        gdft_ckpt_free(&ck);
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "scf", "SCF execution failed");
    }

    rc = fill_mf_ckpt(out, mol, &res, res.prop, &ck, diag);
    gdft_ckpt_free(&ck);
    free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin);
    exec_ctx_free(&ctx);
    return rc;
}

int gdft_exec_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_grad_cfg *cfg, gdft_grad_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_grad_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_grad(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg) {
        ctx.job.root = cfg->root;
        ctx.job.root_tda = cfg->root_tda;
        ctx.job.td_noneq = cfg->td_noneq;
        if (cfg->root > 0 && ctx.job.nstates < cfg->root)
            ctx.job.nstates = cfg->root;
    }

    out->natm = mol->natm;
    out->grad = calloc((size_t)(3 * mol->natm), sizeof(double));
    if (!out->grad) {
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "grad", "out of memory allocating gradient buffer");
    }
    gdft_res res = { 0 };
    res.grad = out->grad;
    int jrc = (mol->n_tv > 0) ? gdft_pbc_run(&ctx.job, GDFT_FORCE, &res) : gdft_job_run(&ctx.job, GDFT_FORCE, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_grad_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "grad", "analytic gradient execution failed");
    }
    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = (cfg && cfg->root > 0) ? res.energy_root : res.energy;
    out->grad_max = res.grad_max;
    return set_diag(diag, GDFT_OK, "", "");
}

static int exec_hess_core(exec_ctx *ctx, const gdft_mol_spec *mol, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag) {
    if (mf && mf->ckpt.dens)
        ctx->job.guess = &mf->ckpt;
    if (cfg && cfg->cphf_maxit > 0)
        ctx->job.cphf_maxit = cfg->cphf_maxit;
    if (cfg && cfg->cphf_tol > 0.0) {
        ctx->job.cphf_tol = cfg->cphf_tol;
        ctx->job.cphf_conv = cfg->cphf_tol;
    }

    const int natm = mol->natm;
    const int nx = 3 * natm;
    out->natm = natm;
    out->grad = calloc((size_t)nx, sizeof(double));
    out->hess = calloc((size_t)(nx * nx), sizeof(double));
    out->dipd = calloc((size_t)(3 * nx), sizeof(double));
    if (!out->grad || !out->hess || !out->dipd) {
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "hess", "out of memory allocating Hessian buffers");
    }

    gdft_freq freq = { 0 };
    freq.hess = out->hess;
    freq.dipd = out->dipd;
    gdft_res res = { 0 };
    res.grad = out->grad;
    res.freq = &freq;

    int jrc = gdft_job_run(&ctx->job, GDFT_FREQ, NULL, &res);
    if (jrc != 0) {
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "hess", "analytic Hessian execution failed");
    }

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    memcpy(out->polar, freq.polar, sizeof(out->polar));

    /* Pure C11 harmonic vibrational analysis and thermochemistry. */
    double *mass = malloc((size_t)natm * sizeof(double));
    double *rigid = calloc((size_t)(6 * nx), sizeof(double));
    double *wnum = calloc((size_t)nx, sizeof(double));
    double *modes = calloc((size_t)(nx * nx), sizeof(double));
    double *ir = calloc((size_t)nx, sizeof(double));
    if (!mass || !rigid || !wnum || !modes || !ir) {
        free(mass), free(rigid), free(wnum), free(modes), free(ir);
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "hess", "out of memory allocating harmonic analysis buffers");
    }
    for (int a = 0; a < natm; a++)
        mass[a] = gdft_pg_mass(mol->z[a]);

    int64_t rank = 0;
    if (gdft_rigid_modes(ctx->job.bl, natm, mass, mol->xyz, 1e-3, rigid, &rank) == 0) {
        const int nmode = nx - (int)rank;
        const double wfac = sqrt(GDFT_HARTREE_J / (GDFT_DALTON_KG * GDFT_BOHR_M * GDFT_BOHR_M))
            / (2.0 * M_PI * GDFT_LIGHT_CMS);
        const double w_ha = GDFT_PLANCK_JS * GDFT_LIGHT_CMS / GDFT_HARTREE_J;
        const double ir_fac = 974.88011;
        double zpe = 0.0;
        if (nmode > 0
            && gdft_harm(ctx->job.bl, natm, mass, out->hess, rigid, rank, out->dipd, wfac, w_ha, ir_fac, wnum, modes,
                   &zpe, ir)
                == 0) {
            out->nmode = nmode;
            out->zpe = zpe;
            out->freq_cm = malloc((size_t)nmode * sizeof(double));
            out->ir_int = malloc((size_t)nmode * sizeof(double));
            out->modes = malloc((size_t)(nmode * nx) * sizeof(double));
            if (out->freq_cm && out->ir_int && out->modes) {
                memcpy(out->freq_cm, wnum, (size_t)nmode * sizeof(double));
                memcpy(out->ir_int, ir, (size_t)nmode * sizeof(double));
                memcpy(out->modes, modes, (size_t)(nmode * nx) * sizeof(double));
                int nimag = 0;
                for (int k = 0; k < nmode; k++)
                    if (wnum[k] < 0.0)
                        nimag++;
                out->nimag = nimag;
            }
            const double temp = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 298.15;
            const double press_pa = ((cfg && cfg->press_atm > 0.0) ? cfg->press_atm : 1.0) * GDFT_ATM_PA;
            const double kb_ha = GDFT_BOLTZMANN_JK / GDFT_HARTREE_J;
            const double kt_ha = kb_ha * temp;
            double tot_mass = 0.0;
            for (int a = 0; a < natm; a++)
                tot_mass += mass[a];
            const double m_kg = tot_mass * GDFT_DALTON_KG;
            const double q_tr = pow(2.0 * M_PI * m_kg * GDFT_BOLTZMANN_JK * temp / (GDFT_PLANCK_JS * GDFT_PLANCK_JS), 1.5)
                * (GDFT_BOLTZMANN_JK * temp / press_pa);
            const double e_tr = 1.5 * kt_ha;
            const double s_tr = kb_ha * (log(q_tr) + 2.5);
            const double s_el = kb_ha * log((double)(mol->spin + 1));
            double e_rot = 0.0, s_rot = 0.0, e_vib = 0.0, s_vib = 0.0;
            gdft_rot_terms(ctx->job.bl, natm, mass, mol->xyz, temp, 1, 1e-3, &e_rot, &s_rot);
            const double hz_per_eh = GDFT_HARTREE_J / GDFT_PLANCK_JS;
            gdft_vib_terms(nmode, wnum, temp, 0.0, w_ha, hz_per_eh, &e_vib, &s_vib);
            out->e_thermal = e_tr + e_rot + e_vib;
            out->h_thermal = out->e_thermal + kt_ha;
            out->s_tot = s_tr + s_rot + s_vib + s_el;
            out->g_thermal = out->h_thermal - temp * out->s_tot;
        }
    }

    free(mass), free(rigid), free(wnum), free(modes), free(ir);
    exec_ctx_free(ctx);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_hess_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_hess(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    return exec_hess_core(&ctx, mol, mf, cfg, out, diag);
}

/* Compute the analytic DF-MP2 nuclear Hessian, harmonic frequencies, and thermochemistry in atomic units.
 * Populates caller-owned out (free with gdft_hess_res_free), setting out->e_tot to the total MP2 energy.
 * Returns GDFT_OK (0) on success or a non-zero gdft_err_code with diag populated on failure. */
int gdft_exec_mp2_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *mcfg, const gdft_hess_cfg *hcfg, gdft_hess_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_hess_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, mcfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = gdft_validate_hess(mol, scf, hcfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mcfg && mcfg->frozen >= 0) {
        ctx.job.nfrozen = mcfg->frozen;
        ctx.job.nzcore = mcfg->frozen;
    }
    return exec_hess_core(&ctx, mol, mf, hcfg, out, diag);
}

int gdft_exec_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_mp2_cfg *cfg,
    gdft_mp2_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mp2_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_res res = { 0 };
    int jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "mp2", "MP2 execution failed");

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_corr = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_dlpno_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_mp2_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mp2_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res sres = { 0 };
    double mark_t = 0.0;
    double e_corr = 0.0;
    int jrc = gdft_mol_init(&m, &ctx.job);
    if (!jrc)
        jrc = gdft_scf_run(&w, &ctx.job, &m, NULL, NULL, 0, &sres, &mark_t);
    if (!jrc && !sres.scf_unconv) {
        gdft_dlpno_mp2_opts opts;
        memset(&opts, 0, sizeof(opts));
        opts.t_cut_pno = tcut_pno;
        opts.t_cut_pairs = tcut_pairs;
        const gdft_dlpno_mp2_opts *opt_ptr = (tcut_pno > 0.0 || tcut_pairs > 0.0) ? &opts : NULL;
        jrc = gdft_dlpno_mp2_run(&w, &ctx.job, &m, opt_ptr, &e_corr, NULL);
    }
    gdft_wfn_free(&w, &ctx.job);
    gdft_mol_free(&m);
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "dlpno_mp2", "DLPNO-MP2 execution failed");

    out->converged = sres.scf_unconv == 0 ? 1 : 0;
    out->e_hf = sres.energy;
    out->e_corr = e_corr;
    out->e_tot = sres.energy + e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_dlpno_mp2_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_grad_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_grad_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res sres = { 0 };
    double mark_t = 0.0;
    double e_corr = 0.0;
    double *grad = NULL;
    int jrc = gdft_mol_init(&m, &ctx.job);
    if (!jrc)
        jrc = gdft_scf_run(&w, &ctx.job, &m, NULL, NULL, 0, &sres, &mark_t);
    if (!jrc && !sres.scf_unconv) {
        grad = calloc((size_t)(3 * m.natm), sizeof(double));
        double *g_dlp = calloc((size_t)(3 * m.natm), sizeof(double));
        if (!grad || !g_dlp) {
            free(g_dlp);
            jrc = -1;
        } else {
            sres.grad = grad;
            jrc = gdft_grad_run(&w, &ctx.job, &m, NULL, &sres, &mark_t);
            if (!jrc)
                jrc = gdft_dlpno_mp2_grad(&w, &ctx.job, &m, NULL, tcut_pno, tcut_pairs, &e_corr, g_dlp);
            if (!jrc) {
                for (int i = 0; i < 3 * m.natm; i++)
                    grad[i] += g_dlp[i];
            }
            free(g_dlp);
        }
    }
    const int natm_out = m.natm;
    gdft_wfn_free(&w, &ctx.job);
    gdft_mol_free(&m);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(grad);
        return set_diag(diag, GDFT_ERR_RUNTIME, "dlpno_mp2_grad", "DLPNO-MP2 gradient execution failed");
    }

    double gmax = 0.0;
    if (grad) {
        for (int i = 0; i < 3 * natm_out; i++)
            if (fabs(grad[i]) > gmax)
                gmax = fabs(grad[i]);
    }
    out->converged = sres.scf_unconv == 0 ? 1 : 0;
    out->natm = natm_out;
    out->e_tot = sres.energy + e_corr;
    out->grad_max = gmax;
    out->grad = grad;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cc_cfg *cfg,
    gdft_cc_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_cc_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_cc(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    static const int KIND_TO_POSTHF[11] = { 2, 3, 12, 9, 10, 11, 6, 7, 8, 14, 15 };
    const int post_hf = KIND_TO_POSTHF[cfg->kind];

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, post_hf, diag);
    if (rc != GDFT_OK)
        return rc;
    ctx.job.post_hf = post_hf;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.nfrozen = cfg->frozen;
    ctx.job.nzcore = cfg->frozen;
    if (cfg->max_cycle > 0)
        ctx.job.cc_maxcyc = cfg->max_cycle;
    if (cfg->conv_tol > 0.0)
        ctx.job.cc_tol = cfg->conv_tol;
    if (cfg->diis_space > 0)
        ctx.job.cc_diis_max = cfg->diis_space;
    if (cfg->schwarz_tol > 0.0)
        ctx.job.cc_schwarz_tol = cfg->schwarz_tol;

    gdft_state *states = NULL;
    gdft_res res = { 0 };
    if (cfg->kind == GDFT_CC_EOM_CCSD || cfg->kind == GDFT_CC_EOM_IP || cfg->kind == GDFT_CC_EOM_EA) {
        const int ns = cfg->nstates > 0 ? cfg->nstates : GDFT_NSTATES;
        ctx.job.nstates = ns;
        states = calloc((size_t)ns, sizeof(gdft_state));
        if (!states) {
            exec_ctx_free(&ctx);
            return set_diag(diag, GDFT_ERR_ALLOC, "cc", "out of memory allocating EOM-CCSD states");
        }
        res.states = states;
        res.state_cap = ns;
    }

    int jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(states);
        return set_diag(diag, GDFT_ERR_RUNTIME, "cc", "coupled-cluster execution failed");
    }

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_corr = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    if (states && res.n_ex > 0) {
        out->nstates = res.n_ex;
        out->exc_ha = malloc((size_t)res.n_ex * sizeof(double));
        if (out->exc_ha) {
            for (int i = 0; i < res.n_ex; i++)
                out->exc_ha[i] = states[i].ha;
        }
    }
    free(states);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    gdft_td_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_td_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_td(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.nstates = cfg->nstates;
    ctx.job.mult = (gdft_mult)cfg->mult;
    ctx.job.nfrozen = cfg->frozen;
    ctx.job.td_noneq = cfg->noneq_solv;
    if (cfg->conv_tol > 0.0) {
        ctx.job.td_conv = cfg->conv_tol;
        ctx.job.td_tol = cfg->conv_tol;
    }
    if (cfg->max_cycle > 0)
        ctx.job.td_maxit = cfg->max_cycle;

    const int cap = (cfg->mult == GDFT_BOTH) ? (2 * cfg->nstates) : cfg->nstates;
    gdft_state *states = calloc((size_t)cap, sizeof(gdft_state));
    if (!states) {
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "td", "out of memory allocating excited state buffer");
    }

    gdft_res res = { 0 };
    res.states = states;
    res.state_cap = cap;
    const gdft_work work = cfg->tda ? GDFT_TDA : GDFT_RPA;
    int jrc = gdft_job_run(&ctx.job, work, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(states);
        return set_diag(diag, GDFT_ERR_RUNTIME, "td", "TDDFT/TDA execution failed");
    }

    out->converged = (res.scf_unconv == 0 && res.td_unconv == 0) ? 1 : 0;
    out->e_gs = res.energy;
    out->has_osc = res.has_osc;
    out->nstates = res.n_ex;
    if (res.n_ex > 0) {
        out->exc_ha = calloc((size_t)res.n_ex, sizeof(double));
        out->osc = calloc((size_t)res.n_ex, sizeof(double));
        out->trans_dip = calloc((size_t)(3 * res.n_ex), sizeof(double));
        out->mult = calloc((size_t)res.n_ex, sizeof(int));
        if (!out->exc_ha || !out->osc || !out->trans_dip || !out->mult) {
            free(states);
            gdft_td_res_free(out);
            return set_diag(diag, GDFT_ERR_ALLOC, "td", "out of memory allocating TD results");
        }
        for (int i = 0; i < res.n_ex; i++) {
            out->exc_ha[i] = states[i].ha;
            out->osc[i] = states[i].osc;
            out->mult[i] = states[i].mult;
            out->trans_dip[3 * i + 0] = states[i].dip[0];
            out->trans_dip[3 * i + 1] = states[i].dip[1];
            out->trans_dip[3 * i + 2] = states[i].dip[2];
        }
    }
    free(states);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cas_cfg *cfg,
    gdft_cas_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_cas_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_cas(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, cfg->mrci ? 5 : 4, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.cas_elec = cfg->nelecas;
    ctx.job.cas_orb = cfg->ncas;
    if (cfg->max_cycle > 0) {
        ctx.job.cas_maxcyc = cfg->max_cycle;
        ctx.job.cas_maxit = cfg->max_cycle;
    }
    if (cfg->conv_tol > 0.0)
        ctx.job.cas_conv = cfg->conv_tol;

    gdft_res res = { 0 };
    int jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "cas", "CASSCF/MRCI execution failed");

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_cas = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess,
    const gdft_opt_cfg *cfg, gdft_opt_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_opt_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_opt(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    if (cfg) {
        ctx.job.opt_ts = cfg->ts;
        ctx.job.opt_conical = cfg->conical;
        if (cfg->max_steps > 0)
            ctx.job.opt_maxit = cfg->max_steps;
        if (cfg->max_step > 0.0)
            ctx.job.opt_maxstep = cfg->max_step;
        if (cfg->frms > 0.0)
            ctx.job.opt_conv = cfg->frms;
        ctx.job.opt_calcfc = cfg->calcfc;
        ctx.job.root = cfg->root;
        ctx.job.root_tda = cfg->root_tda;
        if (cfg->root > 0 && ctx.job.nstates < cfg->root)
            ctx.job.nstates = cfg->root;
        if (cfg->nmods > 0) {
            ctx.job.mods = cfg->mods;
            ctx.job.nmods = cfg->nmods;
        }
    }

    const int natm = mol->natm;
    out->natm = natm;
    out->xyz_out = calloc((size_t)(3 * natm), sizeof(double));
    out->grad_out = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->xyz_out || !out->grad_out) {
        gdft_opt_res_free(out);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "opt", "out of memory allocating optimization output");
    }

    ctx.job.ck = &out->ckpt;
    ctx.job.ck_path = NULL;
    if (guess && guess->natm == mol->natm && guess->dens)
        ctx.job.guess = guess;
    gdft_res res = { 0 };
    res.grad = out->grad_out;

    int jrc = gdft_opt_run(&ctx.job, out->xyz_out, NULL, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_opt_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "opt", "geometry optimization failed");
    }
    out->converged = res.converged;
    out->nsteps = res.steps;
    out->e_tot = res.energy;
    out->grad_max = res.grad_max;
    return set_diag(diag, GDFT_OK, "", "");
}

typedef struct {
    int natm;
    int cap;
    int npts;
    double *s_pts;
    double *e_pts;
    double *xyz_pts;
} irc_buf;

static void on_irc_pt(void *vctx, const gdft_irc_pt *pt) {
    irc_buf *b = (irc_buf *)vctx;
    if (!b || !pt || b->npts >= b->cap)
        return;
    const int k = b->npts++;
    b->s_pts[k] = pt->rxcoord;
    b->e_pts[k] = pt->energy;
    if (pt->xyz)
        memcpy(b->xyz_pts + (size_t)k * (size_t)(3 * b->natm), pt->xyz, (size_t)(3 * b->natm) * sizeof(double));
}

int gdft_exec_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_hess,
    gdft_irc_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_irc_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_irc(mol, scf, cfg, has_ts_hess, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    const int dir = cfg ? cfg->dir : 0;
    const int maxpts = (cfg && cfg->max_points > 0) ? cfg->max_points : 10;
    const double step = (cfg && cfg->step_size > 0.0) ? cfg->step_size : 0.1;
    const int cap = (dir == 0 ? 2 * maxpts + 4 : maxpts + 4);
    const int natm = mol->natm;

    irc_buf buf = { 0 };
    buf.natm = natm;
    buf.cap = cap;
    buf.s_pts = calloc((size_t)cap, sizeof(double));
    buf.e_pts = calloc((size_t)cap, sizeof(double));
    buf.xyz_pts = calloc((size_t)(cap * 3 * natm), sizeof(double));
    double *xyz_last = calloc((size_t)(3 * natm), sizeof(double));
    if (!buf.s_pts || !buf.e_pts || !buf.xyz_pts || !xyz_last) {
        free(buf.s_pts), free(buf.e_pts), free(buf.xyz_pts), free(xyz_last);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "irc", "out of memory allocating IRC trajectory");
    }

    gdft_res res = { 0 };
    int jrc = gdft_irc_run(&ctx.job, dir, maxpts, step, on_irc_pt, &buf, xyz_last, &res);
    free(xyz_last);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(buf.s_pts), free(buf.e_pts), free(buf.xyz_pts);
        return set_diag(diag, GDFT_ERR_RUNTIME, "irc", "IRC execution failed");
    }
    out->natm = natm;
    out->npts = buf.npts;
    out->converged = 1;
    out->s_pts = buf.s_pts;
    out->e_pts = buf.e_pts;
    out->xyz_pts = buf.xyz_pts;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_scan_res *out,
    gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_scan_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scan(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    int total_pts = 1;
    for (int i = 0; i < cfg->nmods; i++) {
        if (cfg->mods[i].nsteps > 0)
            total_pts *= (cfg->mods[i].nsteps + 1);
    }
    ctx.job.mods = cfg->mods;
    ctx.job.nmods = cfg->nmods;
    ctx.job.scan_mode = cfg->relaxed ? 2 : 1;
    if (cfg->max_cycle > 0)
        ctx.job.scan_maxit = cfg->max_cycle;
    if (cfg->gtol > 0.0)
        ctx.job.scan_gtol = cfg->gtol;

    const int natm = mol->natm;
    out->natm = natm;
    out->npts = total_pts;
    out->coords = calloc((size_t)total_pts, sizeof(double));
    out->energies = calloc((size_t)total_pts, sizeof(double));
    out->xyz_pts = calloc((size_t)(total_pts * 3 * natm), sizeof(double));
    if (!out->coords || !out->energies || !out->xyz_pts) {
        gdft_scan_res_free(out);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "scan", "out of memory allocating scan buffers");
    }

    gdft_res res = { 0 };
    int jrc = gdft_scan_run(&ctx.job, out->coords, out->energies, out->xyz_pts, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_scan_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "scan", "PES scan execution failed");
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_stab(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_stab_cfg *cfg,
    gdft_stab_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_stab_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;

    gdft_ckpt ck = { 0 };
    ctx.job.ck = &ck;
    ctx.job.ck_path = NULL;
    gdft_res res = { 0 };
    const gdft_work work = (cfg && cfg->opt_wfn) ? GDFT_STAB_OPT : GDFT_STAB;
    int jrc = gdft_job_run(&ctx.job, work, NULL, &res);
    if (jrc != 0) {
        gdft_ckpt_free(&ck);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "stab", "wavefunction stability analysis failed");
    }
    out->unstable = res.stab_unstable;
    out->lowest_eig = res.stab_eig;
    rc = fill_mf_ckpt(&out->mf, mol, &res, NULL, &ck, diag);
    gdft_ckpt_free(&ck);
    exec_ctx_free(&ctx);
    return rc;
}

int gdft_exec_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_prop_cfg *cfg,
    gdft_prop_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_prop_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_prop(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.prop_flags = cfg->flags;
    if (cfg->nmr_tol > 0.0)
        ctx.job.nmr_tol = cfg->nmr_tol;

    const int natm = mol->natm;
    const size_t na2 = (size_t)natm * (size_t)natm;
    gdft_prop prop = { 0 };
    prop.cap = 4096;
    prop.eps = calloc(4096, sizeof(double));
    prop.irr = calloc(4096, sizeof(int));
    prop.cond = calloc(na2, sizeof(double));
    prop.eps_b = calloc(4096, sizeof(double));
    prop.irr_b = calloc(4096, sizeof(int));
    prop.spin = calloc(na2, sizeof(double));
    gdft_spec *spec = calloc(1, sizeof(*spec));
    if (!prop.eps || !prop.irr || !prop.cond || !prop.eps_b || !prop.irr_b || !prop.spin || !spec) {
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "prop", "out of memory allocating property buffers");
    }

    gdft_res res = { 0 };
    res.prop = &prop;
    res.spec = spec;
    int jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
        return set_diag(diag, GDFT_ERR_RUNTIME, "prop", "property calculation failed");
    }

    out->natm = natm;
    out->flags = cfg->flags;
    out->dip[0] = prop.mom[0];
    out->dip[1] = prop.mom[1];
    out->dip[2] = prop.mom[2];
    out->mulliken = calloc((size_t)natm, sizeof(double));
    if (out->mulliken) {
        for (int a = 0; a < natm; a++) {
            double pop = 0.0;
            for (int b = 0; b < natm; b++)
                pop += prop.cond[a * natm + b];
            out->mulliken[a] = ((mol->ghost && mol->ghost[a]) ? 0.0 : (double)mol->z[a]) - pop;
        }
    }
    if (cfg->flags & GDFT_PROP_NMR) {
        out->nmr_iso = malloc((size_t)natm * sizeof(double));
        out->nmr_aniso = malloc((size_t)natm * sizeof(double));
        if (out->nmr_iso && out->nmr_aniso) {
            memcpy(out->nmr_iso, spec->nmr_iso, (size_t)natm * sizeof(double));
            memcpy(out->nmr_aniso, spec->nmr_aniso, (size_t)natm * sizeof(double));
        }
    }
    if (cfg->flags & (GDFT_PROP_CHELPG | GDFT_PROP_MK | GDFT_PROP_HIRSH | GDFT_PROP_CM5 | GDFT_PROP_AIM)) {
        out->esp_q = malloc((size_t)natm * sizeof(double));
        if (out->esp_q)
            memcpy(out->esp_q, spec->pop_chg, (size_t)natm * sizeof(double));
    }
    free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_workflow(const gdft_wf_plan *plan, gdft_wf_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_wf_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_workflow(plan, diag);
    if (rc != GDFT_OK)
        return rc;

    const int nsteps = plan->nsteps;
    const int natm = plan->mol->natm;
    out->nsteps = nsteps;
    out->natm = natm;
    out->steps = calloc((size_t)nsteps, sizeof(gdft_wf_step_out));
    out->final_xyz = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->steps || !out->final_xyz) {
        gdft_wf_res_free(out);
        return set_diag(diag, GDFT_ERR_ALLOC, "workflow", "out of memory allocating workflow results");
    }
    memcpy(out->final_xyz, plan->mol->xyz, (size_t)(3 * natm) * sizeof(double));

    int deps[GDFT_WF_MAX_STEPS];
    int done[GDFT_WF_MAX_STEPS];
    for (int i = 0; i < nsteps; i++) {
        int d = plan->steps[i].depends_on;
        if (d == GDFT_DEP_PREV)
            d = (i > 0) ? (i - 1) : GDFT_DEP_NONE;
        deps[i] = d;
        done[i] = 0;
    }

    int executed = 0;
    while (executed < nsteps) {
        int progressed = 0;
        for (int i = 0; i < nsteps; i++) {
            if (done[i])
                continue;
            const int dep = deps[i];
            if (dep != GDFT_DEP_NONE && !done[dep])
                continue;

            const gdft_wf_step *st = &plan->steps[i];
            gdft_wf_step_out *so = &out->steps[i];
            so->kind = st->kind;

            /* Resolve effective geometry (from upstream Opt/TS if pass_geom, else latest/initial). */
            gdft_mol_spec cur_mol = *plan->mol;
            const double *xyz_ptr = plan->mol->xyz;
            if (st->pass_geom && dep != GDFT_DEP_NONE) {
                int anc = dep;
                while (anc != GDFT_DEP_NONE) {
                    if ((out->steps[anc].kind == GDFT_STEP_OPT || out->steps[anc].kind == GDFT_STEP_TS)
                        && out->steps[anc].opt.xyz_out) {
                        xyz_ptr = out->steps[anc].opt.xyz_out;
                        break;
                    }
                    anc = deps[anc];
                }
            }
            cur_mol.xyz = xyz_ptr;

            /* Resolve effective SCF config. */
            const gdft_scf_cfg *scf = st->scf;
            int anc = dep;
            while (!scf && anc != GDFT_DEP_NONE) {
                scf = plan->steps[anc].scf;
                anc = deps[anc];
            }
            if (!scf)
                scf = plan->default_scf;

            /* Resolve upstream in-memory wavefunction if pass_wfn. */
            const gdft_mf_res *parent_mf = NULL;
            const gdft_ckpt *parent_ck = NULL;
            if (st->pass_wfn && dep != GDFT_DEP_NONE) {
                int wanc = dep;
                while (wanc != GDFT_DEP_NONE) {
                    if (out->steps[wanc].kind == GDFT_STEP_SCF && out->steps[wanc].mf.converged) {
                        parent_mf = &out->steps[wanc].mf;
                        parent_ck = &out->steps[wanc].mf.ckpt;
                        break;
                    }
                    if (out->steps[wanc].kind == GDFT_STEP_STAB && out->steps[wanc].stab.mf.converged) {
                        parent_mf = &out->steps[wanc].stab.mf;
                        parent_ck = &out->steps[wanc].stab.mf.ckpt;
                        break;
                    }
                    if ((out->steps[wanc].kind == GDFT_STEP_OPT || out->steps[wanc].kind == GDFT_STEP_TS)
                        && out->steps[wanc].opt.ckpt.dens) {
                        parent_ck = &out->steps[wanc].opt.ckpt;
                        break;
                    }
                    wanc = deps[wanc];
                }
            }

            switch (st->kind) {
            case GDFT_STEP_SCF:
                rc = gdft_exec_scf(&cur_mol, scf, parent_ck, &so->mf, diag);
                so->e_tot = so->mf.e_tot;
                so->converged = so->mf.converged;
                break;
            case GDFT_STEP_GRAD:
                rc = gdft_exec_grad(&cur_mol, scf, parent_mf, st->grad, &so->grad, diag);
                so->e_tot = so->grad.e_tot;
                so->converged = so->grad.converged;
                break;
            case GDFT_STEP_HESS:
                rc = gdft_exec_hess(&cur_mol, scf, parent_mf, st->hess, &so->hess, diag);
                so->e_tot = so->hess.e_tot;
                so->converged = so->hess.converged;
                break;
            case GDFT_STEP_MP2:
                rc = gdft_exec_mp2(&cur_mol, scf, parent_mf, st->mp2, &so->mp2, diag);
                so->e_tot = so->mp2.e_tot;
                so->e_corr = so->mp2.e_corr;
                so->converged = so->mp2.converged;
                break;
            case GDFT_STEP_CC:
                rc = gdft_exec_cc(&cur_mol, scf, parent_mf, st->cc, &so->cc, diag);
                so->e_tot = so->cc.e_tot;
                so->e_corr = so->cc.e_corr;
                so->converged = so->cc.converged;
                break;
            case GDFT_STEP_TD:
                rc = gdft_exec_td(&cur_mol, scf, parent_mf, st->td, &so->td, diag);
                so->e_tot = so->td.e_gs;
                so->converged = so->td.converged;
                break;
            case GDFT_STEP_CAS:
                rc = gdft_exec_cas(&cur_mol, scf, parent_mf, st->cas, &so->cas, diag);
                so->e_tot = so->cas.e_tot;
                so->e_corr = so->cas.e_cas;
                so->converged = so->cas.converged;
                break;
            case GDFT_STEP_OPT:
            case GDFT_STEP_TS: {
                gdft_opt_cfg ocfg;
                if (st->opt)
                    ocfg = *st->opt;
                else
                    gdft_opt_cfg_default(&ocfg);
                if (st->kind == GDFT_STEP_TS)
                    ocfg.ts = 1;
                rc = gdft_exec_opt(&cur_mol, scf, parent_ck, &ocfg, &so->opt, diag);
                so->e_tot = so->opt.e_tot;
                so->converged = so->opt.converged;
                if (rc == GDFT_OK && so->opt.xyz_out)
                    memcpy(out->final_xyz, so->opt.xyz_out, (size_t)(3 * natm) * sizeof(double));
                break;
            }
            case GDFT_STEP_IRC:
                rc = gdft_exec_irc(&cur_mol, scf, st->irc, 1, &so->irc, diag);
                so->converged = so->irc.converged;
                if (rc == GDFT_OK && so->irc.npts > 0)
                    so->e_tot = so->irc.e_pts[so->irc.npts - 1];
                break;
            case GDFT_STEP_SCAN:
                rc = gdft_exec_scan(&cur_mol, scf, st->scan, &so->scan, diag);
                so->converged = 1;
                if (rc == GDFT_OK && so->scan.npts > 0)
                    so->e_tot = so->scan.energies[so->scan.npts - 1];
                break;
            case GDFT_STEP_STAB:
                rc = gdft_exec_stab(&cur_mol, scf, parent_mf, st->stab, &so->stab, diag);
                so->e_tot = so->stab.mf.e_tot;
                so->converged = so->stab.mf.converged;
                break;
            case GDFT_STEP_PROP:
                rc = gdft_exec_prop(&cur_mol, scf, parent_mf, st->prop, &so->prop, diag);
                so->converged = 1;
                break;
            default:
                rc = set_diag(diag, GDFT_ERR_WORKFLOW, "kind", "unknown step kind");
                break;
            }
            so->status = rc;
            if (rc != GDFT_OK)
                return rc;
            done[i] = 1;
            out->completed++;
            executed++;
            progressed = 1;
        }
        if (!progressed)
            return set_diag(diag, GDFT_ERR_WORKFLOW, "depends_on", "workflow scheduling deadlock");
    }

    return set_diag(diag, GDFT_OK, "", "");
}

int g16_parse_mem(const char *gjf_text, gjf_job *out, gdft_diag *diag) {
    if (!gjf_text || !gjf_text[0])
        return set_diag(diag, GDFT_ERR_NULL, "gjf_text", "Gaussian input text is empty or NULL");
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gjf_job pointer is NULL");
    memset(out, 0, sizeof(*out));
    const char *cur = gjf_text;
    char err[256] = "";
    int rc = gjf_next(&cur, out, err, sizeof(err));
    if (rc <= 0)
        return set_diag(diag, GDFT_ERR_WORKFLOW, "gjf", err[0] ? err : "failed to parse Gaussian input");
    if (out->natm > 0 && gjf_check(out, err, sizeof(err)) != 0)
        return set_diag(diag, GDFT_ERR_GEOM_OVERLAP, "gjf", err[0] ? err : "Gaussian molecule check failed");
    return set_diag(diag, GDFT_OK, "", "");
}

int g16_run_gjf_mem(const char *gjf_text, char **out_log, size_t *out_len, gdft_diag *diag) {
    gjf_job parsed;
    int rc = g16_parse_mem(gjf_text, &parsed, diag);
    if (rc != GDFT_OK)
        return rc;
    g16_func *fn = g16_func_open(parsed.func);
    if (!fn)
        return set_diag(diag, GDFT_ERR_RUNTIME, "func", "failed to initialize functional");
    gdft_job job;
    char err[256] = "";
    if (g16_job_init(&job, &parsed, fn, 1, err, sizeof(err)) != 0) {
        g16_func_close(fn);
        return set_diag(diag, GDFT_ERR_RUNTIME, "g16", err[0] ? err : "job initialization failed");
    }
    gdft_res res = { 0 };
    const int erc = gdft_job_run(&job, GDFT_SP, NULL, &res);
    g16_func_close(fn);
    if (erc != 0 || res.scf_unconv)
        return set_diag(diag, GDFT_ERR_RUNTIME, "g16", "Gaussian in-memory job execution failed");
    char *buf = (char *)malloc(256);
    if (!buf)
        return set_diag(diag, GDFT_ERR_ALLOC, "out_log", "out of memory formatting summary log");
    const int n = snprintf(buf, 256, "SCF Done:  E = %.10f A.U.\nNormal termination\n", res.energy);
    if (out_log)
        *out_log = buf;
    else
        free(buf);
    if (out_len)
        *out_len = (n > 0) ? (size_t)n : 0;
    return set_diag(diag, GDFT_OK, "", "");
}
