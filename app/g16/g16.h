/* Shared declarations of the g16 front end. */
#pragma once
#include "gdft.h"
#include "gdft/gdft_pg.h"
#include "gjf.h"
#include <stdio.h>

enum { G16_PATH = 4096 };

/* libxc handles and the functional table built on them */
typedef struct g16_func g16_func;

/* setup.c: the molecular job of one input step with the library's basis, fitting and integral tables */
g16_func *g16_func_open(gjf_func id);
void g16_func_close(g16_func *f);
const gdft_func *g16_func_get(const g16_func *f, int unres);
/* tables of job point into static storage and f; in must outlive the job. The basis sets are read from the shipped
 * files, and in takes the core electrons of its potentials; 0, or -1 with a message in err when a file or an element
 * of the molecule is missing. */
int g16_job_init(gdft_job *job, gjf_job *in, const g16_func *f, int nthreads, char *err, size_t cap);
int g16_core_orbs(int z);

/* mixed.c: fitting integrals of Cartesian orbital and spherical fitting shells, in libcint's calling convention */
typedef int g16_intg_fn(double *out, int *dims, int *shls, int *atm, int natm, int *bas, int nbas, double *env,
    void *opt, double *cache);
g16_intg_fn g16_eri2c_mixed, g16_eri3c_mixed, g16_iperi2c_mixed, g16_iperi3c_mixed;
g16_intg_fn g16_eri3c_ipip_mixed, g16_eri3c_ipvip_mixed, g16_eri2c_ipip_mixed, g16_eri2c_ipvip_mixed;

/* api_exec.c: orthogonal, batteries-included C execution and composable workflow API */
int gdft_basis_exists(const char *name);
int gdft_func_exists(const char *name);
int gdft_solvent_exists(const char *name);
int gdft_exec_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess, gdft_mf_res *out,
    gdft_diag *diag);
int gdft_exec_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_grad_cfg *cfg, gdft_grad_res *out, gdft_diag *diag);
int gdft_exec_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag);
/* Execute an analytical DF-MP2 nuclear Hessian and harmonic frequency calculation into `out`, writing diagnostics to `diag`; returns 0 on success. */
int gdft_exec_mp2_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *mcfg, const gdft_hess_cfg *hcfg, gdft_hess_res *out, gdft_diag *diag);
int gdft_exec_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_mp2_cfg *cfg,
    gdft_mp2_res *out, gdft_diag *diag);
int gdft_exec_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cc_cfg *cfg,
    gdft_cc_res *out, gdft_diag *diag);
int gdft_exec_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    gdft_td_res *out, gdft_diag *diag);
int gdft_exec_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cas_cfg *cfg,
    gdft_cas_res *out, gdft_diag *diag);
int gdft_exec_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess,
    const gdft_opt_cfg *cfg, gdft_opt_res *out, gdft_diag *diag);
int gdft_exec_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_or_hess,
    gdft_irc_res *out, gdft_diag *diag);
int gdft_exec_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_scan_res *out,
    gdft_diag *diag);
int gdft_exec_stab(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_stab_cfg *cfg,
    gdft_stab_res *out, gdft_diag *diag);
int gdft_exec_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_prop_cfg *cfg,
    gdft_prop_res *out, gdft_diag *diag);
int gdft_exec_workflow(const gdft_wf_plan *plan, gdft_wf_res *out, gdft_diag *diag);
int g16_parse_mem(const char *gjf_text, gjf_job *out, gdft_diag *diag);
int g16_run_gjf_mem(const char *gjf_text, char **out_log, size_t *out_len, gdft_diag *diag);
