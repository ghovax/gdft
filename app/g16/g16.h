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
g16_func *g16_func_open_iop(const gjf_job *in, char *err, size_t cap);
void g16_func_close(g16_func *f);
const gdft_func *g16_func_get(const g16_func *f, int unres);
/* tables of job point into static storage and f; in must outlive the job. The basis sets are read from the shipped
 * files, and in takes the core electrons of its potentials; 0, or -1 with a message in err when a file or an element
 * of the molecule is missing. */
int g16_oniom_run(const gjf_job *in, const gdft_job *job, gdft_work work, int opt, double *fin, gdft_res *res, char *err, size_t cap);
int g16_job_init(gdft_job *job, gjf_job *in, const g16_func *f, int nthreads, char *err, size_t cap);
/* Gaussian name of a method with its spin prefix, such as RB3LYP or UHF */
const char *g16_func_name(gjf_func id);
int g16_core_orbs(int z);
const char *g16_method(gjf_func id, int unres);
const char *g16_method_job(const gjf_job *in, int unres);

/* mixed.c: fitting integrals of Cartesian orbital and spherical fitting shells, in libcint's calling convention */
typedef int g16_intg_fn(double *out, int *dims, int *shls, int *atm, int natm, int *bas, int nbas, double *env,
    void *opt, double *cache);
g16_intg_fn g16_eri2c_mixed, g16_eri3c_mixed, g16_iperi2c_mixed, g16_iperi3c_mixed;
g16_intg_fn g16_eri3c_ipip_mixed, g16_eri3c_ipvip_mixed, g16_eri2c_ipip_mixed, g16_eri2c_ipvip_mixed;

/* report.c */
/* the point group and the map from input to standard coordinates: std = rot (input - ctr) */
typedef struct {
    gdft_pg pg;
    double rot[9], ctr[3];
} g16_frame;

/* finds the group of in and moves in->xyz to the standard orientation, unless the route or checkpoint forbids it */
int g16_frame_set(g16_frame *f, gjf_job *in, const gdft_blas *bl);
/* vectors (natm, 3) back to the input orientation; positions take shft */
void g16_frame_back(const g16_frame *f, int natm, const double *std, int shft, double *out);

enum { G16_MAXCYC = 512 };

typedef struct {
    FILE *out;
    const gjf_job *in;
    const g16_frame *frame;
    const gdft_blas *bl;
    const gdft_prop *prop; /* of the geometry just computed */
    const gdft_job *job;
    const char *exe; /* of this binary, which the link lines of #P name */
    double nn;
    int link; /* link entered last, 0 for none */
    double wall, cpu; /* when it was entered */
    int nadapt, adapted[8]; /* spherical functions of every irrep */
    int nstep; /* optimization steps printed */
    int ncycle; /* SCF cycles held back until the section that precedes them is printed */
    double energy[G16_MAXCYC], err[G16_MAXCYC];
    FILE *tdlog; /* excited-state iterations, held back until the SCF is printed */
    double *tdha; /* energies of the previous iteration */
    int nimag;
    double zpe, thermal; /* corrections of the harmonic analysis, hartree */
} g16_trace;

/* tdlog.c */
void g16_on_td(void *ctx, const gdft_td_iter *it);
/* the orbital ranges of the excited states and the iterations held back */
void g16_print_td_iters(g16_trace *t, const gdft_res *res);

/* the opening lines of a log; ipath and opath are null for the standard streams */
void g16_print_banner(FILE *out, const char *exe, const char *ipath, const char *opath, const char *scratch);
/* with #P, closes the link entered last and enters next; 0 only closes */
void g16_link(g16_trace *t, int next);
/* Link 0 lines, route, title and molecule specification, before the geometry is reoriented */
void g16_print_header(g16_trace *t);
/* geometry, basis and electron count */
void g16_print_system(g16_trace *t, const gdft_job *job);
/* Hill-order formula such as C2H6O; ones writes single counts too */
void g16_formula(const gjf_job *in, int ones, char *buf, size_t cap);
/* both orientations, symmetry and rotational constants of coordinates xyz in the computing frame */
void g16_print_geom(FILE *out, const gjf_job *in, const g16_frame *f, const gdft_blas *bl, const double *xyz);
void g16_print_forces(FILE *out, const gjf_job *in, const g16_frame *f, const double *grad);
/* the orthogonalization and guess lines, held cycles, then "SCF Done" and its summary */
void g16_print_scf(g16_trace *t, const gdft_job *job, const gdft_res *res);
/* label and a Fortran D value with twelve decimals */
void g16_print_dexp(FILE *out, const char *label, double val);
/* the occupied and virtual irreps of one orbital set, or "Alpha Orbitals" and "Beta  Orbitals" blocks of irr and
 * irr_b for an unrestricted p */
void g16_print_irreps(FILE *out, const gdft_prop *p, const int *irr, const int *irr_b);
/* irrep of the determinant of the occupied orbitals with irreps irr and irr_b, or -1 when one is unknown */
int g16_state_irr(const gdft_prop *p, const int *irr, const int *irr_b);
/* the job's basis of element z, or null */
const gdft_elem *g16_elem(const gdft_job *job, int z);
/* x as a Fortran D value with a leading zero and the given digits, such as -0.39D-08 */
const char *g16_frac(double x, int digits, char *buf, size_t cap);

/* basis.c: the blocks of GFInput and GFPrint, whichever the route asks for; shell coordinates are those of in */
void g16_print_basis(FILE *out, const gjf_job *in, const gdft_job *job);

/* spherical functions of the job's basis */
int g16_nbas(const gjf_job *in, const gdft_job *job);
/* the occupied and virtual irreps; nothing for a non-abelian group */
void g16_print_orbsym(FILE *out, const gdft_prop *p);
/* nn is the nuclear repulsion energy */
void g16_print_pop(FILE *out, const gjf_job *in, const gdft_prop *p, double nn);
double g16_nn_energy(const gjf_job *in, const double *xyz);
void g16_print_states(FILE *out, const gjf_job *in, const gdft_res *res);
/* the block that ends a job needing more than the energy of an unconverged SCF */
void g16_print_scf_error(FILE *out);
void g16_print_times(FILE *out, double cpu, double wall);
/* the termination line; exe names the program in an error */
void g16_print_end(FILE *out, int failed, const char *exe);
void g16_on_cycle(void *ctx, int cycle, double energy, double err);
void g16_on_freq(void *ctx, int done, int total);
void g16_on_cphf(void *ctx, int phase, int iter, double err, double tol, int conv, int total);
void g16_on_td_js(int step, int iter, int nroot, double e1_ev, double err);
void g16_on_step(void *ctx, const gdft_opt_step *step);

/* berny.c: the optimizer's blocks */
/* the table of initial parameters of the job's optimization; 0 or -1 */
int g16_print_start(FILE *out, const gdft_job *job);
/* the block of one step: quadratic model, step and convergence tests, closed by the final table; full prints the
 * model and the tables */
void g16_print_berny(FILE *out, int full, const gdft_opt_step *step);

/* restart.c: reads what the step takes from its checkpoint `path` or %oldchk into in and src; 0 or -1 with a
 * message in err */
int g16_restart(gjf_job *in, const char *path, gdft_ckpt *src, char *err, size_t cap);
/* whether the checkpoint holds exactly the shells of job, which two Gen sections of one name need not */
int g16_same_shells(const gjf_job *in, const gdft_job *job, const gdft_ckpt *src);
/* the unnamed checkpoint of this run, in GAUSS_SCRDIR or the working directory */
void g16_scratch_path(char *out, size_t cap);

/* archive.c: the archive entry and quotation of a finished step; xyz is the last geometry in the computing frame.
 * 0 or -1 */
int g16_print_archive(const g16_trace *t, const gdft_res *res, const double *xyz);
/* the symmetric tensor or per-atom block turned into the input orientation: out = rot^T in rot, all (3, 3) */
void g16_block_back(const g16_frame *f, const double *std, double *out);

/* freq.c: harmonic analysis, thermochemistry, forces and force constants of res; xyz is the geometry in the computing
 * frame. 0 or -1 */
int g16_print_freq(g16_trace *t, const gdft_res *res, const double *xyz);
int g16_print_vib_ext(g16_trace *t, const gdft_job *job, const gdft_res *res, const double *xyz);
/* turns the finished optimization in into the frequency step that follows it */
void g16_freq_step(gjf_job *in);

/* run.c: one step; scratch names the checkpoint used when the step has no %chk, exe this binary */
int g16_run(FILE *out, gjf_job *in, const char *scratch, const char *exe, int nthreads);
int g16_eval_mem(const char *gjf_text, char **out_buf, size_t *out_len);
/* IO-free, log-free programmable G16 entry points */
int g16_gjf_parse_str(const char *gjf_text, gjf_job *out, char *err, size_t cap);
int g16_step_raw(gjf_job *in, int nthreads, gdft_res *res, double *out_xyz, char *err, size_t cap);
void g16_res_free(gdft_res *res);

/* Cooperative single-step execution for pausable/resumable optimizations: runs 1 step; returns 0 if done, 2 if paused at valid checkpoint, -1 on error. */
int g16_run_step(FILE *out, gjf_job *in, const char *scratch, const char *exe, int nthreads, int print_hdr, int *paused_valid);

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
