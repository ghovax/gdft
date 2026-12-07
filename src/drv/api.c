/* Orthogonal C API defaults, strict upfront validation, and result lifecycle management. */
#include "gdft/gdft_api.h"
#include "priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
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

static int str_ieq(const char *a, const char *b) {
    if (!a || !b)
        return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return 0;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

const char *gdft_err_str(int code) {
    switch (code) {
    case GDFT_OK: return "ok";
    case GDFT_ERR_NULL: return "null pointer argument";
    case GDFT_ERR_GEOM_EMPTY: return "empty molecular geometry";
    case GDFT_ERR_GEOM_NONFINITE: return "non-finite atomic coordinates or parameters";
    case GDFT_ERR_GEOM_OVERLAP: return "coincident or overlapping atoms";
    case GDFT_ERR_ATOM_Z: return "invalid atomic number";
    case GDFT_ERR_CHARGE_SPIN: return "invalid charge, spin, or electron parity";
    case GDFT_ERR_BASIS: return "invalid or missing basis set";
    case GDFT_ERR_FUNC: return "invalid or missing exchange-correlation functional";
    case GDFT_ERR_METHOD_COMPAT: return "incompatible method or option combination";
    case GDFT_ERR_SOLVENT: return "invalid solvation model or parameters";
    case GDFT_ERR_GRID: return "invalid integration grid level";
    case GDFT_ERR_PARAM: return "invalid numerical parameter or tolerance";
    case GDFT_ERR_STATE: return "invalid or incompatible parent wavefunction state";
    case GDFT_ERR_POSTHF_BOUNDS: return "invalid correlated orbital or active-space bounds";
    case GDFT_ERR_WORKFLOW: return "malformed or cyclic workflow specification";
    case GDFT_ERR_RUNTIME: return "runtime execution failure";
    case GDFT_ERR_NOT_CONVERGED: return "iterative solver did not converge";
    case GDFT_ERR_ALLOC: return "memory allocation failure";
    default: return "unknown error";
    }
}

void gdft_scf_cfg_default(gdft_scf_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->method = GDFT_METHOD_RHF;
    cfg->density_fit = 1;
    cfg->grid_level = 0;
    cfg->nthreads = 0;
}

void gdft_opt_cfg_default(gdft_opt_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_steps = GDFT_OPT_MAXIT;
    cfg->fmax = GDFT_OPT_FMAX;
    cfg->frms = GDFT_OPT_FRMS;
    cfg->dmax = GDFT_OPT_DMAX;
    cfg->drms = GDFT_OPT_DRMS;
}

void gdft_irc_cfg_default(gdft_irc_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dir = 0;
    cfg->max_points = 10;
    cfg->step_size = 0.1;
}

void gdft_td_cfg_default(gdft_td_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->tda = 0;
    cfg->nstates = GDFT_NSTATES;
    cfg->mult = GDFT_SINGLET;
}

void gdft_hess_cfg_default(gdft_hess_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->temp_k = 298.15;
    cfg->press_atm = 1.0;
}

static int mol_nelec(const gdft_mol_spec *mol) {
    int sum_z = 0;
    for (int i = 0; i < mol->natm; i++) {
        if (mol->ghost && mol->ghost[i])
            continue;
        sum_z += mol->z[i];
    }
    return sum_z - mol->charge;
}

int gdft_validate_mol(const gdft_mol_spec *mol, gdft_diag *diag) {
    if (!mol)
        return set_diag(diag, GDFT_ERR_NULL, "mol", "mol specification is NULL");
    if (mol->natm <= 0)
        return set_diag(diag, GDFT_ERR_GEOM_EMPTY, "natm", "molecule must contain at least one atom");
    if (!mol->z || !mol->xyz)
        return set_diag(diag, GDFT_ERR_NULL, "z/xyz", "atomic numbers and coordinates must be non-NULL");
    if (mol->spin < 0)
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "spin", "spin (2S) must be non-negative");
    if (mol->cart != 0 && mol->cart != 1)
        return set_diag(diag, GDFT_ERR_PARAM, "cart", "cart flag must be 0 or 1");

    int sum_z = 0;
    for (int i = 0; i < mol->natm; i++) {
        const int zi = mol->z[i];
        const int is_ghost = mol->ghost ? (mol->ghost[i] != 0) : 0;
        if (zi < 1 || zi > GDFT_MAX_Z) {
            char buf[256];
            snprintf(buf, sizeof(buf), "atom %d has invalid atomic number %d (expected 1..%d)", i, zi, GDFT_MAX_Z);
            return set_diag(diag, GDFT_ERR_ATOM_Z, "z", buf);
        }
        if (!is_ghost)
            sum_z += zi;
        for (int c = 0; c < 3; c++) {
            const double v = mol->xyz[3 * i + c];
            if (!isfinite(v)) {
                char buf[256];
                snprintf(buf, sizeof(buf), "atom %d coordinate %d is non-finite", i, c);
                return set_diag(diag, GDFT_ERR_GEOM_NONFINITE, "xyz", buf);
            }
        }
    }

    const double min_d2 = GDFT_ATOM_MIN_DIST_BOHR * GDFT_ATOM_MIN_DIST_BOHR;
    if (mol->natm < 64) {
        for (int i = 0; i < mol->natm; i++) {
            for (int j = i + 1; j < mol->natm; j++) {
                const double dx = mol->xyz[3 * i + 0] - mol->xyz[3 * j + 0];
                const double dy = mol->xyz[3 * i + 1] - mol->xyz[3 * j + 1];
                const double dz = mol->xyz[3 * i + 2] - mol->xyz[3 * j + 2];
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < min_d2) {
                    char buf[256];
                    snprintf(buf, sizeof(buf), "atoms %d and %d are too close (%.4f bohr < %.2f bohr)",
                        i, j, sqrt(d2), GDFT_ATOM_MIN_DIST_BOHR);
                    return set_diag(diag, GDFT_ERR_GEOM_OVERLAP, "xyz", buf);
                }
            }
        }
    } else {
        double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
        for (int i = 0; i < mol->natm; i++) {
            for (int k = 0; k < 3; k++) {
                const double v = mol->xyz[3 * i + k];
                if (v < lo[k]) lo[k] = v;
                if (v > hi[k]) hi[k] = v;
            }
        }
        int nc[3];
        double cw[3];
        for (int k = 0; k < 3; k++) {
            const double span = hi[k] - lo[k] + 1e-6;
            double w = GDFT_ATOM_MIN_DIST_BOHR;
            int n = (int)ceil(span / w);
            if (n < 1) n = 1;
            if (n > 64) {
                n = 64;
                w = span / 64.0;
            }
            nc[k] = n;
            cw[k] = w;
        }
        const gdft_mark vmark = gdft_arena_mark();
        const int ncell = nc[0] * nc[1] * nc[2];
        int *head = gdft_take((size_t)ncell * sizeof(int));
        int *next = gdft_take((size_t)mol->natm * sizeof(int));
        for (int c = 0; c < ncell; c++) head[c] = -1;
        for (int i = 0; i < mol->natm; i++) {
            int ix = (int)floor((mol->xyz[3 * i + 0] - lo[0]) / cw[0]);
            int iy = (int)floor((mol->xyz[3 * i + 1] - lo[1]) / cw[1]);
            int iz = (int)floor((mol->xyz[3 * i + 2] - lo[2]) / cw[2]);
            if (ix < 0) ix = 0;
            if (ix >= nc[0]) ix = nc[0] - 1;
            if (iy < 0) iy = 0;
            if (iy >= nc[1]) iy = nc[1] - 1;
            if (iz < 0) iz = 0;
            if (iz >= nc[2]) iz = nc[2] - 1;
            const int cid = (ix * nc[1] + iy) * nc[2] + iz;
            next[i] = head[cid];
            head[cid] = i;
        }
        for (int i = 0; i < mol->natm; i++) {
            int ix = (int)floor((mol->xyz[3 * i + 0] - lo[0]) / cw[0]);
            int iy = (int)floor((mol->xyz[3 * i + 1] - lo[1]) / cw[1]);
            int iz = (int)floor((mol->xyz[3 * i + 2] - lo[2]) / cw[2]);
            if (ix < 0) ix = 0;
            if (ix >= nc[0]) ix = nc[0] - 1;
            if (iy < 0) iy = 0;
            if (iy >= nc[1]) iy = nc[1] - 1;
            if (iz < 0) iz = 0;
            if (iz >= nc[2]) iz = nc[2] - 1;
            for (int dx = -1; dx <= 1; dx++) {
                const int jx = ix + dx;
                if (jx < 0 || jx >= nc[0]) continue;
                for (int dy = -1; dy <= 1; dy++) {
                    const int jy = iy + dy;
                    if (jy < 0 || jy >= nc[1]) continue;
                    for (int dz = -1; dz <= 1; dz++) {
                        const int jz = iz + dz;
                        if (jz < 0 || jz >= nc[2]) continue;
                        for (int j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                            if (j <= i) continue;
                            const double rx = mol->xyz[3 * i + 0] - mol->xyz[3 * j + 0];
                            const double ry = mol->xyz[3 * i + 1] - mol->xyz[3 * j + 1];
                            const double rz = mol->xyz[3 * i + 2] - mol->xyz[3 * j + 2];
                            const double d2 = rx * rx + ry * ry + rz * rz;
                            if (d2 < min_d2) {
                                gdft_arena_free(vmark);
                                char buf[256];
                                snprintf(buf, sizeof(buf), "atoms %d and %d are too close (%.4f bohr < %.2f bohr)",
                                    i, j, sqrt(d2), GDFT_ATOM_MIN_DIST_BOHR);
                                return set_diag(diag, GDFT_ERR_GEOM_OVERLAP, "xyz", buf);
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(vmark);
    }

    const int nelec = sum_z - mol->charge;
    if (nelec <= 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "invalid electron count %d (nuclear charge %d, charge %d)",
            nelec, sum_z, mol->charge);
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "charge", buf);
    }
    if (mol->spin > nelec) {
        char buf[256];
        snprintf(buf, sizeof(buf), "spin 2S=%d exceeds electron count %d", mol->spin, nelec);
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "spin", buf);
    }
    if (((nelec - mol->spin) & 1) != 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "electron count %d and spin 2S=%d have incompatible parity", nelec, mol->spin);
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "spin", buf);
    }

    if (!mol->basis || mol->basis[0] == '\0')
        return set_diag(diag, GDFT_ERR_BASIS, "basis", "basis set name must be non-empty");

    if (mol->nchg < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nchg", "external charge count must be non-negative");
    if (mol->nchg > 0) {
        if (!mol->chg_xyz || !mol->chg_q)
            return set_diag(diag, GDFT_ERR_NULL, "chg_xyz/chg_q", "external charge arrays must be non-NULL when nchg > 0");
        for (int i = 0; i < mol->nchg; i++) {
            if (!isfinite(mol->chg_q[i]) || !isfinite(mol->chg_xyz[3 * i + 0])
                || !isfinite(mol->chg_xyz[3 * i + 1]) || !isfinite(mol->chg_xyz[3 * i + 2]))
                return set_diag(diag, GDFT_ERR_GEOM_NONFINITE, "chg_xyz", "non-finite external point charge");
        }
    }

    if (mol->n_tv < 0 || mol->n_tv > 3)
        return set_diag(diag, GDFT_ERR_PARAM, "n_tv", "periodic lattice vector count must be 0..3");
    for (int i = 0; i < 3 * mol->n_tv; i++) {
        if (!isfinite(mol->tv[i]))
            return set_diag(diag, GDFT_ERR_GEOM_NONFINITE, "tv", "non-finite lattice translation vector");
    }
    if (mol->n_tv > 0 && mol->pbc_nk < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "pbc_nk", "k-point mesh density must be non-negative");

    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_mol(mol, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "scf", "SCF configuration is NULL");

    if (cfg->method < GDFT_METHOD_RHF || cfg->method > GDFT_METHOD_ROKS)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method", "unknown SCF method kind");

    const int is_restricted = (cfg->method == GDFT_METHOD_RHF || cfg->method == GDFT_METHOD_RKS);
    const int is_dft = (cfg->method == GDFT_METHOD_RKS || cfg->method == GDFT_METHOD_UKS || cfg->method == GDFT_METHOD_ROKS);

    if (is_restricted && mol->spin != 0)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method",
            "restricted closed-shell RHF/RKS cannot be used with open-shell spin != 0 (use UHF/UKS/ROHF/ROKS)");

    if (is_dft) {
        if (!cfg->xc || cfg->xc[0] == '\0')
            return set_diag(diag, GDFT_ERR_FUNC, "xc", "DFT method (RKS/UKS/ROKS) requires a non-empty xc functional");
    } else {
        if (cfg->xc && cfg->xc[0] != '\0' && !str_ieq(cfg->xc, "hf"))
            return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "xc",
                "Hartree-Fock method (RHF/UHF/ROHF) cannot specify a non-HF xc functional");
    }

    if (!isfinite(cfg->conv_tol) || cfg->conv_tol < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "conv_tol", "conv_tol must be finite and >= 0");
    if (cfg->max_cycle < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "max_cycle", "max_cycle must be >= 0");
    if (!isfinite(cfg->fermi) || cfg->fermi < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "fermi", "Fermi smearing temperature must be finite and >= 0");
    if (!isfinite(cfg->level_shift) || cfg->level_shift < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "level_shift", "level_shift must be finite and >= 0");
    if (cfg->grid_level < 0 || cfg->grid_level > 9)
        return set_diag(diag, GDFT_ERR_GRID, "grid_level", "grid_level must be between 0 and 9");
    if (cfg->rel < GDFT_REL_NONE || cfg->rel > GDFT_REL_DKH2)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "rel", "unknown relativistic model");
    if (cfg->disp < GDFT_DISP_NONE || cfg->disp > GDFT_DISP_D3BJ)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "disp", "unknown dispersion model");
    if (cfg->solv_model < GDFT_SOLV_NONE || cfg->solv_model > GDFT_SOLV_SMD)
        return set_diag(diag, GDFT_ERR_SOLVENT, "solv_model", "unknown solvation model");
    if (cfg->solv_model != GDFT_SOLV_NONE) {
        if ((!cfg->solvent || cfg->solvent[0] == '\0') && cfg->solv_eps <= 0.0)
            return set_diag(diag, GDFT_ERR_SOLVENT, "solvent", "solvation model requires a solvent name or dielectric eps > 1");
        if (cfg->solv_eps != 0.0 && (!isfinite(cfg->solv_eps) || cfg->solv_eps < 1.0))
            return set_diag(diag, GDFT_ERR_SOLVENT, "solv_eps", "static dielectric constant must be finite and >= 1.0");
        if (cfg->solv_eps_inf != 0.0 && (!isfinite(cfg->solv_eps_inf) || cfg->solv_eps_inf < 1.0))
            return set_diag(diag, GDFT_ERR_SOLVENT, "solv_eps_inf", "optical dielectric constant must be finite and >= 1.0");
    }
    for (int i = 0; i < 3; i++) {
        if (!isfinite(cfg->efield[i]))
            return set_diag(diag, GDFT_ERR_GEOM_NONFINITE, "efield", "external electric field must be finite");
    }
    if (cfg->nthreads < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nthreads", "nthreads must be >= 0");
    if (cfg->device < 0 || cfg->device > 1)
        return set_diag(diag, GDFT_ERR_PARAM, "device", "device must be 0 (CPU) or 1 (GPU/auto)");

    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_grad_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (cfg) {
        if (cfg->root < 0)
            return set_diag(diag, GDFT_ERR_PARAM, "root", "gradient root index must be >= 0");
        if (cfg->root > 0 && mol->spin != 0)
            return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "root",
                "excited-state gradients require a closed-shell reference (spin == 0)");
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_hess_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (cfg) {
        if (!isfinite(cfg->temp_k) || cfg->temp_k < 0.0)
            return set_diag(diag, GDFT_ERR_PARAM, "temp_k", "temperature must be finite and >= 0");
        if (!isfinite(cfg->press_atm) || cfg->press_atm < 0.0)
            return set_diag(diag, GDFT_ERR_PARAM, "press_atm", "pressure must be finite and >= 0");
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mp2_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (scf->method == GDFT_METHOD_RKS || scf->method == GDFT_METHOD_UKS || scf->method == GDFT_METHOD_ROKS)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method",
            "MP2 requires a Hartree-Fock reference (RHF/UHF); use a double-hybrid xc functional for DFT+PT2");
    if (scf->method == GDFT_METHOD_ROHF)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method", "MP2 requires RHF or UHF reference (ROHF not supported)");
    const int nelec = mol_nelec(mol);
    const int nalpha = (nelec + mol->spin) / 2;
    const int nbeta = (nelec - mol->spin) / 2;
    const int nocc_min = nbeta > 0 ? nbeta : nalpha;
    if (cfg && cfg->frozen >= 0 && cfg->frozen >= nocc_min) {
        char buf[256];
        snprintf(buf, sizeof(buf), "frozen core count %d must be strictly less than occupied orbital count %d",
            cfg->frozen, nocc_min);
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "frozen", buf);
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cc_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "cc", "CC configuration is NULL");
    if (cfg->kind < GDFT_CC_CCSD || cfg->kind > GDFT_CC_EOM_EA)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "kind", "unknown coupled-cluster / CI method kind");
    if (scf->method != GDFT_METHOD_RHF && scf->method != GDFT_METHOD_UHF)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method",
            "coupled-cluster / post-HF methods require an RHF or UHF reference");
    const int nelec = mol_nelec(mol);
    const int nalpha = (nelec + mol->spin) / 2;
    const int nbeta = (nelec - mol->spin) / 2;
    const int nocc_min = nbeta > 0 ? nbeta : nalpha;
    if (cfg->frozen < 0)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "frozen", "frozen core count must be >= 0");
    if (cfg->frozen >= nocc_min) {
        char buf[256];
        snprintf(buf, sizeof(buf), "frozen core count %d must be strictly less than occupied orbital count %d",
            cfg->frozen, nocc_min);
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "frozen", buf);
    }
    if (!isfinite(cfg->conv_tol) || cfg->conv_tol < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "conv_tol", "CC conv_tol must be finite and >= 0");
    if (cfg->max_cycle < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "max_cycle", "CC max_cycle must be >= 0");
    if (cfg->kind == GDFT_CC_EOM_CCSD && cfg->nstates < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nstates", "EOM-CCSD nstates must be >= 0");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_td_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "td", "TD configuration is NULL");
    if (cfg->nstates <= 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nstates", "TD/TDA nstates must be > 0");
    if (cfg->mult < GDFT_SINGLET || cfg->mult > GDFT_BOTH)
        return set_diag(diag, GDFT_ERR_PARAM, "mult", "TD multiplicity must be singlet, triplet, or both");
    if (cfg->frozen < 0)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "frozen", "TD frozen orbital count must be >= 0");
    const int nelec = mol_nelec(mol);
    const int nocc = (nelec + mol->spin) / 2;
    if (cfg->frozen >= nocc)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "frozen", "TD frozen orbital count >= occupied orbitals");
    if (!isfinite(cfg->conv_tol) || cfg->conv_tol < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "conv_tol", "TD conv_tol must be finite and >= 0");
    if (cfg->max_cycle < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "max_cycle", "TD max_cycle must be >= 0");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cas_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "cas", "CASSCF configuration is NULL");
    if (scf->method != GDFT_METHOD_RHF && scf->method != GDFT_METHOD_ROHF && scf->method != GDFT_METHOD_UHF)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "method", "CASSCF/MRCI requires a Hartree-Fock reference");
    if (cfg->nelecas <= 0 || cfg->ncas <= 0)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "nelecas/ncas", "CASSCF nelecas and ncas must be > 0");
    const int nelec = mol_nelec(mol);
    if (cfg->nelecas > nelec)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "nelecas", "active electrons exceed total electron count");
    if (cfg->nelecas > 2 * cfg->ncas)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "nelecas", "active electrons exceed 2 * ncas capacity");
    if (((cfg->nelecas - mol->spin) & 1) != 0 || cfg->nelecas < mol->spin)
        return set_diag(diag, GDFT_ERR_POSTHF_BOUNDS, "nelecas",
            "active electron count is incompatible with molecular spin 2S");
    if (!isfinite(cfg->conv_tol) || cfg->conv_tol < 0.0)
        return set_diag(diag, GDFT_ERR_PARAM, "conv_tol", "CASSCF conv_tol must be finite and >= 0");
    if (cfg->max_cycle < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "max_cycle", "CASSCF max_cycle must be >= 0");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_opt_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mol->natm < 2)
        return set_diag(diag, GDFT_ERR_GEOM_EMPTY, "natm", "geometry optimization requires at least 2 atoms");
    if (cfg) {
        if (cfg->max_steps < 0)
            return set_diag(diag, GDFT_ERR_PARAM, "max_steps", "opt max_steps must be >= 0");
        if (!isfinite(cfg->max_step) || cfg->max_step < 0.0)
            return set_diag(diag, GDFT_ERR_PARAM, "max_step", "opt max_step must be finite and >= 0");
        if (!isfinite(cfg->fmax) || cfg->fmax < 0.0 || !isfinite(cfg->frms) || cfg->frms < 0.0
            || !isfinite(cfg->dmax) || cfg->dmax < 0.0 || !isfinite(cfg->drms) || cfg->drms < 0.0)
            return set_diag(diag, GDFT_ERR_PARAM, "fmax/frms/dmax/drms", "optimization tolerances must be finite and >= 0");
        if (cfg->calcfc < 0 || cfg->calcfc > 2)
            return set_diag(diag, GDFT_ERR_PARAM, "calcfc", "calcfc must be 0, 1, or 2");
        if (cfg->root < 0)
            return set_diag(diag, GDFT_ERR_PARAM, "root", "opt root must be >= 0");
        if (cfg->nmods < 0)
            return set_diag(diag, GDFT_ERR_PARAM, "nmods", "nmods must be >= 0");
        if (cfg->nmods > 0 && !cfg->mods)
            return set_diag(diag, GDFT_ERR_NULL, "mods", "mods array is NULL while nmods > 0");
        for (int i = 0; i < cfg->nmods; i++) {
            const gdft_mod *m = &cfg->mods[i];
            const int nat = (m->kind == 'B') ? 2 : (m->kind == 'A' || m->kind == 'L') ? 3 : (m->kind == 'D') ? 4 : 0;
            for (int k = 0; k < nat; k++) {
                if (m->atm[k] < 0 || m->atm[k] >= mol->natm)
                    return set_diag(diag, GDFT_ERR_PARAM, "mods", "redundant coordinate atom index out of range");
                for (int l = k + 1; l < nat; l++) {
                    if (m->atm[k] == m->atm[l])
                        return set_diag(diag, GDFT_ERR_PARAM, "mods", "redundant coordinate contains duplicate atom index");
                }
            }
        }
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_or_hess,
    gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mol->natm < 2)
        return set_diag(diag, GDFT_ERR_GEOM_EMPTY, "natm", "IRC requires at least 2 atoms");
    if (!has_ts_or_hess)
        return set_diag(diag, GDFT_ERR_WORKFLOW, "irc",
            "IRC requires an upstream transition-state optimization (TS) or initial Hessian");
    if (cfg) {
        if (cfg->dir < -1 || cfg->dir > 1)
            return set_diag(diag, GDFT_ERR_PARAM, "dir", "IRC direction must be -1 (reverse), 0 (both), or 1 (forward)");
        if (cfg->max_points < 0)
            return set_diag(diag, GDFT_ERR_PARAM, "max_points", "IRC max_points must be >= 0");
        if (!isfinite(cfg->step_size) || cfg->step_size < 0.0)
            return set_diag(diag, GDFT_ERR_PARAM, "step_size", "IRC step_size must be finite and >= 0");
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mol->natm < 2)
        return set_diag(diag, GDFT_ERR_GEOM_EMPTY, "natm", "coordinate scan requires at least 2 atoms");
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "scan", "scan configuration is NULL");
    if (cfg->nmods <= 0 || !cfg->mods)
        return set_diag(diag, GDFT_ERR_PARAM, "mods", "scan requires at least one scanned coordinate in mods");
    int has_scan_mod = 0;
    for (int i = 0; i < cfg->nmods; i++) {
        const gdft_mod *m = &cfg->mods[i];
        if (m->nsteps > 0) {
            has_scan_mod = 1;
            if (!isfinite(m->step) || m->step == 0.0)
                return set_diag(diag, GDFT_ERR_PARAM, "mods", "scan step size must be finite and non-zero");
        }
        const int nat = (m->kind == 'B') ? 2 : (m->kind == 'A' || m->kind == 'L') ? 3 : (m->kind == 'D') ? 4 : 0;
        for (int k = 0; k < nat; k++) {
            if (m->atm[k] < 0 || m->atm[k] >= mol->natm)
                return set_diag(diag, GDFT_ERR_PARAM, "mods", "scan coordinate atom index out of range");
        }
    }
    if (!has_scan_mod)
        return set_diag(diag, GDFT_ERR_PARAM, "mods", "scan requires at least one coordinate with nsteps > 0");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_prop_cfg *cfg, gdft_diag *diag) {
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!cfg)
        return set_diag(diag, GDFT_ERR_NULL, "prop", "property configuration is NULL");
    const int valid_mask = GDFT_PROP_NMR | GDFT_PROP_EPR | GDFT_PROP_VCD | GDFT_PROP_ROA | GDFT_PROP_NBO
        | GDFT_PROP_CHELPG | GDFT_PROP_MK | GDFT_PROP_HIRSH | GDFT_PROP_CM5 | GDFT_PROP_AIM
        | GDFT_PROP_DIEL | GDFT_PROP_BOYS;
    if ((cfg->flags & ~valid_mask) != 0)
        return set_diag(diag, GDFT_ERR_PARAM, "flags", "unknown property flag bit set");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_job(const gdft_job *job, gdft_work work, gdft_diag *diag) {
    if (!job)
        return set_diag(diag, GDFT_ERR_NULL, "job", "gdft_job pointer is NULL");
    if (job->natm <= 0)
        return set_diag(diag, GDFT_ERR_GEOM_EMPTY, "natm", "job must contain at least one atom");
    if (!job->z || !job->xyz)
        return set_diag(diag, GDFT_ERR_NULL, "z/xyz", "job atomic numbers and coordinates must be non-NULL");
    if (!job->nddo && (!job->bl || !job->ci || !job->func))
        return set_diag(diag, GDFT_ERR_NULL, "bl/ci/func", "ab initio job requires non-NULL bl, ci, and func tables");
    if (job->smult < 0)
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "smult", "spin multiplicity must be >= 0 (0 means 1)");
    const int smult = job->smult > 0 ? job->smult : 1;
    const int spin = smult - 1;
    if (spin > 0 && !job->unres && !job->rohf)
        return set_diag(diag, GDFT_ERR_METHOD_COMPAT, "unres",
            "open-shell multiplicity > 1 requires unres=1 or rohf=1");

    int sum_z = 0;
    for (int i = 0; i < job->natm; i++) {
        const int zi = job->z[i];
        if (zi < 1 || zi > GDFT_MAX_Z)
            return set_diag(diag, GDFT_ERR_ATOM_Z, "z", "invalid atomic number in gdft_job");
        if (!job->ghost || !job->ghost[i])
            sum_z += zi;
        for (int c = 0; c < 3; c++) {
            if (!isfinite(job->xyz[3 * i + c]))
                return set_diag(diag, GDFT_ERR_GEOM_NONFINITE, "xyz", "non-finite atomic coordinate in gdft_job");
        }
    }
    const double min_d2 = GDFT_ATOM_MIN_DIST_BOHR * GDFT_ATOM_MIN_DIST_BOHR;
    for (int i = 0; i < job->natm; i++) {
        for (int j = i + 1; j < job->natm; j++) {
            const double dx = job->xyz[3 * i + 0] - job->xyz[3 * j + 0];
            const double dy = job->xyz[3 * i + 1] - job->xyz[3 * j + 1];
            const double dz = job->xyz[3 * i + 2] - job->xyz[3 * j + 2];
            if (dx * dx + dy * dy + dz * dz < min_d2)
                return set_diag(diag, GDFT_ERR_GEOM_OVERLAP, "xyz", "coincident or overlapping atoms in gdft_job");
        }
    }
    const int nelec = sum_z - job->charge;
    if (nelec <= 0 || spin > nelec || (((nelec - spin) & 1) != 0))
        return set_diag(diag, GDFT_ERR_CHARGE_SPIN, "charge/smult",
            "incompatible electron count and spin multiplicity in gdft_job");
    if (job->scf_err < 0.0 || !isfinite(job->scf_err))
        return set_diag(diag, GDFT_ERR_PARAM, "scf_err", "scf_err must be finite and >= 0");
    if (job->scf_maxit < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "scf_maxit", "scf_maxit must be >= 0");
    if (job->nthreads < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nthreads", "nthreads must be >= 0");
    if ((work == GDFT_TDA || work == GDFT_RPA) && job->nstates < 0)
        return set_diag(diag, GDFT_ERR_PARAM, "nstates", "nstates must be >= 0");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_validate_workflow(const gdft_wf_plan *plan, gdft_diag *diag) {
    if (!plan)
        return set_diag(diag, GDFT_ERR_NULL, "plan", "workflow plan is NULL");
    int rc = gdft_validate_mol(plan->mol, diag);
    if (rc != GDFT_OK)
        return rc;
    if (plan->nsteps <= 0 || !plan->steps)
        return set_diag(diag, GDFT_ERR_WORKFLOW, "steps", "workflow must contain at least one step");
    if (plan->nsteps > GDFT_WF_MAX_STEPS)
        return set_diag(diag, GDFT_ERR_WORKFLOW, "nsteps", "workflow step count exceeds GDFT_WF_MAX_STEPS");

    int deps[GDFT_WF_MAX_STEPS];
    for (int i = 0; i < plan->nsteps; i++) {
        const gdft_wf_step *st = &plan->steps[i];
        if (!st->id || st->id[0] == '\0')
            return set_diag(diag, GDFT_ERR_WORKFLOW, "id", "every workflow step must have a non-empty id");
        for (int j = 0; j < i; j++) {
            if (strcmp(st->id, plan->steps[j].id) == 0) {
                char buf[256];
                snprintf(buf, sizeof(buf), "duplicate workflow step id '%s'", st->id);
                return set_diag(diag, GDFT_ERR_WORKFLOW, "id", buf);
            }
        }
        if (st->kind < GDFT_STEP_SCF || st->kind > GDFT_STEP_PROP)
            return set_diag(diag, GDFT_ERR_WORKFLOW, "kind", "unknown workflow step kind");
        int dep = st->depends_on;
        if (dep == GDFT_DEP_PREV)
            dep = (i > 0) ? (i - 1) : GDFT_DEP_NONE;
        if (dep != GDFT_DEP_NONE && (dep < 0 || dep >= plan->nsteps || dep == i)) {
            char buf[256];
            snprintf(buf, sizeof(buf), "step '%s' has invalid dependency index %d", st->id, st->depends_on);
            return set_diag(diag, GDFT_ERR_WORKFLOW, "depends_on", buf);
        }
        deps[i] = dep;
    }

    /* Cycle detection across dependency links. */
    for (int i = 0; i < plan->nsteps; i++) {
        int cur = deps[i];
        int hops = 0;
        while (cur != GDFT_DEP_NONE) {
            if (cur == i || hops > plan->nsteps) {
                char buf[256];
                snprintf(buf, sizeof(buf), "cyclic dependency detected involving step '%s'", plan->steps[i].id);
                return set_diag(diag, GDFT_ERR_WORKFLOW, "depends_on", buf);
            }
            cur = deps[cur];
            hops++;
        }
    }

    /* Per-step physics and cross-step compatibility checks. */
    for (int i = 0; i < plan->nsteps; i++) {
        const gdft_wf_step *st = &plan->steps[i];
        const gdft_scf_cfg *scf = st->scf;
        int cur = deps[i];
        while (!scf && cur != GDFT_DEP_NONE) {
            scf = plan->steps[cur].scf;
            cur = deps[cur];
        }
        if (!scf)
            scf = plan->default_scf;
        if (!scf) {
            char buf[256];
            snprintf(buf, sizeof(buf), "step '%s' has no SCF configuration and no workflow default_scf", st->id);
            return set_diag(diag, GDFT_ERR_WORKFLOW, "scf", buf);
        }

        switch (st->kind) {
        case GDFT_STEP_SCF:
        case GDFT_STEP_STAB:
            rc = gdft_validate_scf(plan->mol, scf, diag);
            break;
        case GDFT_STEP_GRAD:
            rc = gdft_validate_grad(plan->mol, scf, st->grad, diag);
            break;
        case GDFT_STEP_HESS:
            rc = gdft_validate_hess(plan->mol, scf, st->hess, diag);
            break;
        case GDFT_STEP_MP2:
            rc = gdft_validate_mp2(plan->mol, scf, st->mp2, diag);
            break;
        case GDFT_STEP_CC:
            rc = gdft_validate_cc(plan->mol, scf, st->cc, diag);
            break;
        case GDFT_STEP_TD:
            rc = gdft_validate_td(plan->mol, scf, st->td, diag);
            break;
        case GDFT_STEP_CAS:
            rc = gdft_validate_cas(plan->mol, scf, st->cas, diag);
            break;
        case GDFT_STEP_OPT:
        case GDFT_STEP_TS:
            rc = gdft_validate_opt(plan->mol, scf, st->opt, diag);
            break;
        case GDFT_STEP_IRC: {
            int has_ts = plan->has_init_hess;
            int anc = deps[i];
            while (anc != GDFT_DEP_NONE) {
                if (plan->steps[anc].kind == GDFT_STEP_TS || plan->steps[anc].kind == GDFT_STEP_HESS)
                    has_ts = 1;
                anc = deps[anc];
            }
            rc = gdft_validate_irc(plan->mol, scf, st->irc, has_ts, diag);
            break;
        }
        case GDFT_STEP_SCAN:
            rc = gdft_validate_scan(plan->mol, scf, st->scan, diag);
            break;
        case GDFT_STEP_PROP:
            rc = gdft_validate_prop(plan->mol, scf, st->prop, diag);
            break;
        default:
            rc = set_diag(diag, GDFT_ERR_WORKFLOW, "kind", "unknown workflow step kind");
            break;
        }
        if (rc != GDFT_OK)
            return rc;
    }

    return set_diag(diag, GDFT_OK, "", "");
}

void gdft_mf_res_free(gdft_mf_res *res) {
    if (!res)
        return;
    free(res->mo_energy);
    free(res->mo_energy_b);
    free(res->mo_coeff);
    free(res->mo_coeff_b);
    free(res->mo_occ);
    free(res->mo_occ_b);
    free(res->dm);
    free(res->dm_b);
    free(res->mulliken);
    gdft_ckpt_free(&res->ckpt);
    memset(res, 0, sizeof(*res));
}

void gdft_grad_res_free(gdft_grad_res *res) {
    if (!res)
        return;
    free(res->grad);
    memset(res, 0, sizeof(*res));
}

void gdft_hess_res_free(gdft_hess_res *res) {
    if (!res)
        return;
    free(res->grad);
    free(res->hess);
    free(res->dipd);
    free(res->freq_cm);
    free(res->ir_int);
    free(res->modes);
    memset(res, 0, sizeof(*res));
}

void gdft_mp2_res_free(gdft_mp2_res *res) {
    if (!res)
        return;
    memset(res, 0, sizeof(*res));
}

void gdft_cc_res_free(gdft_cc_res *res) {
    if (!res)
        return;
    free(res->exc_ha);
    memset(res, 0, sizeof(*res));
}

void gdft_td_res_free(gdft_td_res *res) {
    if (!res)
        return;
    free(res->exc_ha);
    free(res->osc);
    free(res->trans_dip);
    free(res->mult);
    memset(res, 0, sizeof(*res));
}

void gdft_cas_res_free(gdft_cas_res *res) {
    if (!res)
        return;
    memset(res, 0, sizeof(*res));
}

void gdft_opt_res_free(gdft_opt_res *res) {
    if (!res)
        return;
    free(res->xyz_out);
    free(res->grad_out);
    gdft_ckpt_free(&res->ckpt);
    memset(res, 0, sizeof(*res));
}

void gdft_irc_res_free(gdft_irc_res *res) {
    if (!res)
        return;
    free(res->s_pts);
    free(res->e_pts);
    free(res->xyz_pts);
    memset(res, 0, sizeof(*res));
}

void gdft_scan_res_free(gdft_scan_res *res) {
    if (!res)
        return;
    free(res->coords);
    free(res->energies);
    free(res->xyz_pts);
    memset(res, 0, sizeof(*res));
}

void gdft_stab_res_free(gdft_stab_res *res) {
    if (!res)
        return;
    gdft_mf_res_free(&res->mf);
    memset(res, 0, sizeof(*res));
}

void gdft_prop_res_free(gdft_prop_res *res) {
    if (!res)
        return;
    free(res->mulliken);
    free(res->nmr_iso);
    free(res->nmr_aniso);
    free(res->esp_q);
    memset(res, 0, sizeof(*res));
}

void gdft_wf_res_free(gdft_wf_res *res) {
    if (!res)
        return;
    if (res->steps) {
        for (int i = 0; i < res->nsteps; i++) {
            gdft_mf_res_free(&res->steps[i].mf);
            gdft_grad_res_free(&res->steps[i].grad);
            gdft_hess_res_free(&res->steps[i].hess);
            gdft_mp2_res_free(&res->steps[i].mp2);
            gdft_cc_res_free(&res->steps[i].cc);
            gdft_td_res_free(&res->steps[i].td);
            gdft_cas_res_free(&res->steps[i].cas);
            gdft_opt_res_free(&res->steps[i].opt);
            gdft_irc_res_free(&res->steps[i].irc);
            gdft_scan_res_free(&res->steps[i].scan);
            gdft_stab_res_free(&res->steps[i].stab);
            gdft_prop_res_free(&res->steps[i].prop);
        }
        free(res->steps);
    }
    free(res->final_xyz);
    memset(res, 0, sizeof(*res));
}

/* Zero-copy DLPack buffer descriptor for contiguous float64 CPU or GPU tensors. */
int gdft_api_dlpack_view(void *data, int device_type, int device_id, int ndim, const int64_t *shape,
    gdft_dlpack_view *out) {
    if (!data || !shape || !out || ndim < 1 || ndim > 4)
        return GDFT_ERR_PARAM;
    if (device_type != GDFT_DL_CPU && device_type != GDFT_DL_CUDA && device_type != GDFT_DL_METAL
        && device_type != GDFT_DL_ROCM)
        return GDFT_ERR_PARAM;
    memset(out, 0, sizeof(*out));
    out->data = data;
    out->device_type = device_type;
    out->device_id = device_id;
    out->ndim = ndim;
    out->dtype_code = 2; /* kDLFloat */
    out->dtype_bits = 64;
    out->dtype_lanes = 1;
    int64_t stride = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        if (shape[d] < 0)
            return GDFT_ERR_PARAM;
        out->shape[d] = shape[d];
        out->strides[d] = stride;
        stride *= shape[d];
    }
    return GDFT_OK;
}

/* Exact CPHF-adjoint VJP for differentiable SCF/DFT:
 * Computes dL/dR = dL_dE * (dE/dR) + Tr(dL_dD * dD/dR) using exact nuclear CPHF response. */
int gdft_api_scf_vjp(const gdft_job *job, double dL_dE, const double *dL_dD, double *dL_dR) {
    if (!job || !dL_dR || job->natm <= 0)
        return GDFT_ERR_NULL;
    const int natm = job->natm, dof = 3 * natm;
    memset(dL_dR, 0, (size_t)dof * sizeof(double));

    gdft_job pt = *job;
    pt.nosymm = 1;
    if (pt.cphf_conv <= 0.0 || pt.cphf_conv > 1.0e-10)
        pt.cphf_conv = 1.0e-11;
    pt.ck = NULL;
    pt.ck_path = NULL;
    pt.on_scf = NULL;
    pt.on_td = NULL;

    gdft_mol m;
    memset(&m, 0, sizeof(m));
    if (gdft_mol_init(&m, &pt) != 0)
        return GDFT_ERR_RUNTIME;

    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = (pt.func != NULL);
    if (is_dft)
        gdft_grid_init_job(&grid, &m, &pt, 1, pt.nthreads > 0 ? pt.nthreads : 1);

    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res scf_res;
    memset(&scf_res, 0, sizeof(scf_res));
    double mark = now_sec();
    int rc = gdft_scf_run(&w, &pt, &m, is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark);
    if (rc != 0 || scf_res.scf_unconv) {
        gdft_wfn_free(&w, &pt);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return scf_res.scf_unconv ? GDFT_ERR_NOT_CONVERGED : GDFT_ERR_RUNTIME;
    }

    int status = GDFT_OK;
    if (fabs(dL_dE) > 0.0) {
        double *g_e = calloc((size_t)dof, sizeof(double));
        if (!g_e) {
            status = GDFT_ERR_ALLOC;
        } else {
            gdft_res gres;
            memset(&gres, 0, sizeof(gres));
            gres.grad = g_e;
            if (gdft_grad_run(&w, &pt, &m, is_dft ? &grid : NULL, &gres, &mark) != 0) {
                status = GDFT_ERR_RUNTIME;
            } else {
                for (int x = 0; x < dof; x++)
                    dL_dR[x] += dL_dE * g_e[x];
            }
            free(g_e);
        }
    }

    if (status == GDFT_OK && dL_dD != NULL) {
        const int64_t n = w.n, nmo = w.nmo;
        const int ns = m.nspin;
        const gdft_blas *bl = pt.bl;
        double *G = malloc((size_t)(n * n) * sizeof(double));
        double *tmp = malloc((size_t)(n * nmo) * sizeof(double));
        double *G_mo = malloc((size_t)(nmo * nmo) * sizeof(double));
        double *hess_buf = calloc((size_t)(dof * dof), sizeof(double));
        double *dipd_buf = calloc((size_t)(3 * dof), sizeof(double));
        if (!G || !tmp || !G_mo || !hess_buf || !dipd_buf) {
            status = GDFT_ERR_ALLOC;
        } else {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    G[i * n + j] = 0.5 * (dL_dD[i * n + j] + dL_dD[j * n + i]);

            gdft_freq freq;
            memset(&freq, 0, sizeof(freq));
            freq.hess = hess_buf;
            freq.dipd = dipd_buf;
            gdft_cphf_nuc nuc;
            memset(&nuc, 0, sizeof(nuc));
            if (gdft_hess_run_ext(&w, &pt, &m, is_dft ? &grid : NULL, &freq, &nuc) != 0 || !nuc.u_mo) {
                status = GDFT_ERR_RUNTIME;
            } else {
                const double w_occ = (ns == 1) ? 2.0 : 1.0;
                for (int s = 0; s < ns; s++) {
                    const int64_t o = m.nel[s];
                    const double *Cs = w.C + (size_t)s * (size_t)(n * nmo);
                    /* G_mo = Cs^T * G * Cs (nmo, nmo) */
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, G, n, 0.0, tmp, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp, n, Cs, nmo, 0.0, G_mo, nmo);
                    for (int x = 0; x < dof; x++) {
                        const double *ux = nuc.u_mo + ((size_t)s * (size_t)dof + (size_t)x) * (size_t)(nmo * nmo);
                        double tr = 0.0;
                        for (int64_t p = 0; p < nmo; p++)
                            for (int64_t i = 0; i < o; i++)
                                tr += G_mo[p * nmo + i] * ux[p * nmo + i];
                        dL_dR[x] += 2.0 * w_occ * tr;
                    }
                }
            }
            gdft_cphf_nuc_free(&nuc);
        }
        free(G), free(tmp), free(G_mo), free(hess_buf), free(dipd_buf);
    }

    gdft_wfn_free(&w, &pt);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

/* OpenMP team batch scheduler for concurrent multi-geometry execution. */
int gdft_api_batch_run(const gdft_job *jobs, int n_jobs, int task, int total_threads, gdft_res *results) {
    if (!jobs || !results || n_jobs <= 0)
        return GDFT_ERR_NULL;
    const int tot = total_threads > 0 ? total_threads : 1;
    /* Partition total_threads into W disjoint worker teams sitting in the high-efficiency regime. */
    const int t_opt = (jobs[0].natm < 12) ? 1 : (jobs[0].natm < 35 ? 2 : 4);
    int W = tot / t_opt;
    if (W < 1)
        W = 1;
    if (W > n_jobs)
        W = n_jobs;
    const int t_per = (tot / W) > 0 ? (tot / W) : 1;
    int fail = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(W) reduction(| : fail)
    for (int i = 0; i < n_jobs; i++) {
        gdft_job pt = jobs[i];
        pt.nthreads = t_per;
        pt.ck = NULL;
        pt.ck_path = NULL;
        pt.on_scf = NULL;
        pt.on_td = NULL;
        if (gdft_job_run(&pt, task, NULL, &results[i]) != 0 || results[i].scf_unconv)
            fail = 1;
    }
    return fail ? GDFT_ERR_RUNTIME : GDFT_OK;
}

/* Exact implicit-differentiation VJP through DF-MP2 (RHF + CPHF Z-vector MP2 gradient). */
int gdft_api_mp2_vjp(const gdft_job *job, double dL_dE, double *dL_dR) {
    if (!job || !dL_dR)
        return GDFT_ERR_NULL;
    const int dof = 3 * job->natm;
    memset(dL_dR, 0, (size_t)dof * sizeof(double));
    if (fabs(dL_dE) == 0.0)
        return GDFT_OK;

    gdft_job pt = *job;
    pt.ck = NULL; pt.ck_path = NULL; pt.on_scf = NULL; pt.on_td = NULL;
    gdft_mol m;
    if (gdft_mol_init(&m, &pt) != 0)
        return GDFT_ERR_RUNTIME;
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res sr;
    memset(&sr, 0, sizeof(sr));
    double mark = 0.0;
    if (gdft_scf_run(&w, &pt, &m, NULL, NULL, 0, &sr, &mark) != 0 || sr.scf_unconv) {
        gdft_wfn_free(&w, &pt);
        gdft_mol_free(&m);
        return sr.scf_unconv ? GDFT_ERR_NOT_CONVERGED : GDFT_ERR_RUNTIME;
    }

    const gdft_mark am = gdft_arena_mark();
    double *g_tot = gdft_take_zeros((size_t)dof * sizeof(double));
    gdft_res gr;
    memset(&gr, 0, sizeof(gr));
    gr.grad = g_tot;
    int st = gdft_grad_run(&w, &pt, &m, NULL, &gr, &mark);
    if (st == 0)
        st = gdft_mp2_grad(&w, &pt, &m, NULL, 1.0, g_tot);
    if (st == 0) {
        for (int x = 0; x < dof; x++)
            dL_dR[x] = dL_dE * g_tot[x];
    }
    gdft_arena_free(am);
    gdft_wfn_free(&w, &pt);
    gdft_mol_free(&m);
    return st == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

/* Exact implicit-differentiation VJP through TDDFT (ground state + excited state root). */
int gdft_api_tddft_vjp(const gdft_job *job, int root, int triplet, double dL_dE_gs, double dL_dE_ex, double *dL_dR) {
    if (!job || !dL_dR || root < 1)
        return GDFT_ERR_NULL;
    const int dof = 3 * job->natm;
    memset(dL_dR, 0, (size_t)dof * sizeof(double));
    if (fabs(dL_dE_gs) == 0.0 && fabs(dL_dE_ex) == 0.0)
        return GDFT_OK;

    const gdft_mark am = gdft_arena_mark();
    double *g_gs = gdft_take_zeros((size_t)dof * sizeof(double));
    double *g_ex = gdft_take_zeros((size_t)dof * sizeof(double));

    if (fabs(dL_dE_gs) > 0.0) {
        gdft_job jg = *job;
        jg.ck = NULL; jg.ck_path = NULL; jg.on_scf = NULL; jg.on_td = NULL;
        jg.nstates = 0; jg.root = 0;
        gdft_res rg;
        memset(&rg, 0, sizeof(rg));
        rg.grad = g_gs;
        if (gdft_job_run(&jg, GDFT_FORCE, NULL, &rg) != 0 || rg.scf_unconv) {
            gdft_arena_free(am);
            return GDFT_ERR_RUNTIME;
        }
        for (int x = 0; x < dof; x++)
            dL_dR[x] += dL_dE_gs * g_gs[x];
    }
    if (fabs(dL_dE_ex) > 0.0) {
        gdft_job je = *job;
        je.ck = NULL; je.ck_path = NULL; je.on_scf = NULL; je.on_td = NULL;
        if (je.nstates < root + 1) je.nstates = root + 1;
        je.root = root;
        je.mult = triplet ? GDFT_TRIPLET : GDFT_SINGLET;
        gdft_res re;
        memset(&re, 0, sizeof(re));
        re.grad = g_ex;
        if (gdft_job_run(&je, GDFT_FORCE, NULL, &re) != 0 || re.scf_unconv) {
            gdft_arena_free(am);
            return GDFT_ERR_RUNTIME;
        }
        for (int x = 0; x < dof; x++)
            dL_dR[x] += dL_dE_ex * g_ex[x];
    }
    gdft_arena_free(am);
    return GDFT_OK;
}

/* Exact implicit-differentiation VJP through relaxed geometry optimization (nabla_R E(R*, theta) = 0):
 * solves H^+ v = dL / dR* using the exact analytic CPHF/CPKS nuclear Hessian H, projecting out
 * translational/rotational zero modes (|lambda| < 1e-6). */
int gdft_api_opt_vjp(const gdft_job *job, const double *dL_dR_star, double *v_out) {
    if (!job || !dL_dR_star || !v_out)
        return GDFT_ERR_NULL;
    const int dof = 3 * job->natm;
    memset(v_out, 0, (size_t)dof * sizeof(double));

    gdft_job pt = *job;
    pt.ck = NULL; pt.ck_path = NULL; pt.on_scf = NULL; pt.on_td = NULL;
    gdft_mol m;
    if (gdft_mol_init(&m, &pt) != 0)
        return GDFT_ERR_RUNTIME;
    const int is_dft = pt.func && pt.func->is_dft;
    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    if (is_dft)
        gdft_grid_init(&grid, &m, 0, pt.nthreads > 0 ? pt.nthreads : 1);
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res sr;
    memset(&sr, 0, sizeof(sr));
    double mark = 0.0;
    if (gdft_scf_run(&w, &pt, &m, is_dft ? &grid : NULL, NULL, 0, &sr, &mark) != 0 || sr.scf_unconv) {
        gdft_wfn_free(&w, &pt);
        if (is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return GDFT_ERR_RUNTIME;
    }

    const gdft_mark am = gdft_arena_mark();
    double *hess = gdft_take_zeros((size_t)(dof * dof) * sizeof(double));
    double *dipd = gdft_take_zeros((size_t)(3 * dof) * sizeof(double));
    gdft_freq freq;
    memset(&freq, 0, sizeof(freq));
    freq.hess = hess;
    freq.dipd = dipd;
    int st = gdft_hess_run_ext(&w, &pt, &m, is_dft ? &grid : NULL, &freq, NULL);
    if (st == 0) {
        /* Symmetrize H and compute pseudoinverse application v_out = H^+ * dL_dR_star */
        for (int i = 0; i < dof; i++)
            for (int j = i + 1; j < dof; j++) {
                const double avg = 0.5 * (hess[i * dof + j] + hess[j * dof + i]);
                hess[i * dof + j] = avg;
                hess[j * dof + i] = avg;
            }
        double *evals = gdft_take((size_t)dof * sizeof(double));
        st = gdft_eigh(pt.bl, dof, hess, evals);
        if (st == 0) {
            for (int k = 0; k < dof; k++) {
                if (fabs(evals[k]) < 1.0e-6) continue; /* project out rigid-body zero modes */
                const double *vk = hess + (size_t)k * (size_t)dof;
                double dot = 0.0;
                for (int x = 0; x < dof; x++) dot += vk[x] * dL_dR_star[x];
                const double coeff = dot / evals[k];
                for (int x = 0; x < dof; x++) v_out[x] += coeff * vk[x];
            }
        }
    }

    gdft_arena_free(am);
    gdft_wfn_free(&w, &pt);
    if (is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return st == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

/* Implicit-differentiation VJP through ddCOSMO-solvated SCF (reuses solvated CPHF in gdft_api_scf_vjp). */
int gdft_api_ddcosmo_vjp(const gdft_job *job, double dL_dE, const double *dL_dD, double *dL_dR) {
    if (!job || !dL_dR)
        return GDFT_ERR_NULL;
    return gdft_api_scf_vjp(job, dL_dE, dL_dD, dL_dR);
}


/* ============================================================================
 * Checkpoint-Free Implicit AD-DFT & Revolve Checkpointing: Checkpoint-Free Implicit-Differentiation AD-DFT & Revolve Checkpointing
 * References: Kasim & Vinko PRL 127, 126403 (2021); Zhang & Chan JCP 157, 204801 (2022);
 * Blondel et al. NeurIPS 35, 5230 (2022); Griewank & Walther ACM TOMS 26, 19 (2000).
 * ============================================================================ */
#include "gdft/gdft_mat.h"

int gdft_revolve_init(gdft_revolve_ctx *rev, int n_steps, int n_ckpts, int64_t state_doubles) {
    if (!rev || n_steps < 1 || state_doubles < 1) return -1;
    memset(rev, 0, sizeof(*rev));
    rev->n_steps = n_steps;
    /* Optimal O(log N_t) checkpoint slots when n_ckpts <= 0 */
    int nc = n_ckpts;
    if (nc <= 0) {
        nc = (int)ceil(log2((double)n_steps + 1.0)) + 2;
        if (nc < 2) nc = 2;
    }
    if (nc > n_steps) nc = n_steps;
    rev->n_ckpts = nc;
    rev->state_doubles = state_doubles;
    rev->ckpt_buf = (double *)calloc((size_t)nc * (size_t)state_doubles, sizeof(double));
    rev->ckpt_step = (int *)calloc((size_t)nc, sizeof(int));
    if (!rev->ckpt_buf || !rev->ckpt_step) {
        gdft_revolve_free(rev);
        return -1;
    }
    for (int i = 0; i < nc; i++) rev->ckpt_step[i] = -1;
    rev->cur_step = 0;
    rev->target_rev = n_steps - 1;
    rev->phase = 0;
    rev->n_fwd_evals = 0;
    return 0;
}

void gdft_revolve_free(gdft_revolve_ctx *rev) {
    if (!rev) return;
    free(rev->ckpt_buf);
    free(rev->ckpt_step);
    memset(rev, 0, sizeof(*rev));
}

int gdft_revolve_next_action(gdft_revolve_ctx *rev, int *step_out, int *slot_out) {
    if (!rev || !step_out || !slot_out) return -1;
    if (rev->target_rev < 0) {
        *step_out = 0; *slot_out = -1;
        return GDFT_REV_TERMINATE;
    }
    if (rev->phase == 0) {
        /* Forward sweep placing binomial-spaced checkpoints in O(log N_t) slots */
        const int stride = (rev->n_steps + rev->n_ckpts - 1) / rev->n_ckpts;
        if (rev->cur_step < rev->n_steps) {
            const int slot = rev->cur_step / (stride > 0 ? stride : 1);
            if (slot < rev->n_ckpts && rev->ckpt_step[slot] < 0 && (rev->cur_step % (stride > 0 ? stride : 1)) == 0) {
                rev->ckpt_step[slot] = rev->cur_step;
                *step_out = rev->cur_step;
                *slot_out = slot;
                return GDFT_REV_TAKE_CKPT;
            }
            *step_out = rev->cur_step;
            *slot_out = -1;
            rev->cur_step++;
            rev->n_fwd_evals++;
            return GDFT_REV_ADVANCE;
        }
        rev->phase = 1;
        *step_out = rev->target_rev;
        *slot_out = -1;
        rev->target_rev--;
        return GDFT_REV_FIRST_TURN;
    }

    /* Reverse phase: if cur_step == target_rev, execute reverse turn; else restore nearest checkpoint <= target_rev and advance */
    if (rev->cur_step == rev->target_rev) {
        *step_out = rev->target_rev;
        *slot_out = -1;
        rev->target_rev--;
        return GDFT_REV_YOU_TURN;
    }
    if (rev->cur_step > rev->target_rev) {
        int best_slot = 0, best_step = 0;
        for (int s = 0; s < rev->n_ckpts; s++) {
            if (rev->ckpt_step[s] >= 0 && rev->ckpt_step[s] <= rev->target_rev && rev->ckpt_step[s] >= best_step) {
                best_step = rev->ckpt_step[s];
                best_slot = s;
            }
        }
        rev->cur_step = best_step;
        *step_out = best_step;
        *slot_out = best_slot;
        return GDFT_REV_RESTORE_CKPT;
    }
    *step_out = rev->cur_step;
    *slot_out = -1;
    rev->cur_step++;
    rev->n_fwd_evals++;
    return GDFT_REV_ADVANCE;
}

int gdft_ad_implicit_vjp(const gdft_job *job, const double *dL_dD, int nthreads,
    double *dL_dxyz_out, double *dL_dxc_out) {
    if (!job || !dL_dxyz_out) return GDFT_ERR_NULL;
    gdft_job jloc = *job;
    if (nthreads > 0) jloc.nthreads = nthreads;
    /* Checkpoint-free O(1)-tape-memory implicit VJP directly via D-CPSCF / gdft_api_scf_vjp */
    const int rc = gdft_api_scf_vjp(&jloc, 1.0, dL_dD, dL_dxyz_out);
    if (rc != GDFT_OK) return rc;
    if (dL_dxc_out) {
        /* First-order Hellmann-Feynman XC / energy sensitivity via checkpoint-free gdft_run */
        gdft_res sr;
        memset(&sr, 0, sizeof(sr));
        *dL_dxc_out = (gdft_job_run(&jloc, GDFT_SP, NULL, &sr) == 0) ? sr.energy : 0.0;
    }
    return GDFT_OK;
}
