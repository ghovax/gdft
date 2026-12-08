/* Polarizable QM/MM and projection-based WF-in-DFT quantum embedding interfaces. */
#pragma once
#include "../../include/gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Polarizable QM/MM (Thole-damped induced point-dipole embedding with analytic QM and MM gradients). */
typedef struct {
    double thole_a;     /* Thole exponential damping parameter (0 uses default 2.1304; < 0 disables damping) */
    double pol_tol;     /* induced-dipole CG/self-consistency residual tolerance (0 uses 1e-10) */
    double scf_tol;     /* embedded QM SCF commutator residual tolerance (0 uses 1e-10) */
    int max_pol_iter;   /* maximum CG iterations per induced-dipole solve (0 uses 64) */
    int max_scf_iter;   /* maximum self-consistent QM/MM SCF iterations (0 uses 64) */
    int diis_space;     /* SCF DIIS subspace depth (0 uses 8) */
    int compute_grad;   /* 1 to compute analytic QM and MM nuclear gradients, 0 for energy only */
} gdft_qmmm_pol_cfg;

typedef struct {
    int converged;      /* 1 if both QM SCF and induced dipoles converged within tolerances */
    int scf_iters;      /* number of self-consistent QM/MM SCF iterations performed */
    int pol_iters;      /* total CG iterations across induced-dipole solves */
    double pol_res;     /* final induced-dipole linear-system residual norm */
    double e_tot;       /* total polarizable QM/MM energy in Hartree */
    double e_qm;        /* QM energy including permanent MM electrostatic interaction in Hartree */
    double e_mm_perm;   /* permanent MM-MM Coulomb energy in Hartree */
    double e_pol;       /* mutual polarization energy (-0.5 * sum_i mu_i . E0_i) in Hartree */
    double *mu_ind;     /* optional caller buffer (3 * n_mm) for converged induced dipoles (e*bohr) */
    double *grad_qm;    /* optional caller buffer (3 * natm) for QM nuclear gradient (Ha/bohr) */
    double *grad_mm;    /* optional caller buffer (3 * n_mm) for MM site gradient (Ha/bohr) */
} gdft_qmmm_pol_res;

/* Populate polarizable QM/MM configuration `cfg` with standard defaults. */
void gdft_qmmm_pol_cfg_default(gdft_qmmm_pol_cfg *cfg);

/* Run self-consistent polarizable QM/MM energy (and optional analytic QM+MM nuclear gradients); returns 0 on success. */
int gdft_qmmm_pol_run(const gdft_job *job, int n_mm, const double *mm_xyz, const double *mm_q,
    const double *mm_alpha, const gdft_qmmm_pol_cfg *cfg, gdft_qmmm_pol_res *res);

/* Projection-based WF-in-DFT and DFT-in-DFT quantum embedding (Manby-Miller level-shift and Huzinaga). */
typedef enum {
    GDFT_PROJ_LEVEL_SHIFT = 0, /* Manby-Miller mu * S * P_B * S level-shift projector */
    GDFT_PROJ_HUZINAGA = 1     /* parameter-free Huzinaga -(F P_B S + S P_B F) projector */
} gdft_proj_mode;

typedef enum {
    GDFT_PROJ_HIGH_SAME = 0,  /* same functional as low-level supersystem (exact DFT-in-DFT) */
    GDFT_PROJ_HIGH_HF = 1,    /* HF-in-DFT */
    GDFT_PROJ_HIGH_MP2 = 2,   /* DF-MP2-in-DFT */
    GDFT_PROJ_HIGH_CCSD = 3,  /* CCSD-in-DFT */
    GDFT_PROJ_HIGH_CCSDT = 4  /* CCSD(T)-in-DFT */
} gdft_proj_high;

typedef struct {
    int proj_mode;      /* gdft_proj_mode (0 = Manby-Miller level-shift, 1 = Huzinaga) */
    int high_method;    /* gdft_proj_high (0 = same DFT, 1 = HF, 2 = MP2, 3 = CCSD, 4 = CCSD(T)) */
    int nocc_a;         /* occupied spatial orbitals in subsystem A (0 = auto from nuclear charges of A) */
    int frozen;         /* frozen core spatial orbitals for post-HF subsystem A correlation */
    double level_shift; /* Manby-Miller level-shift parameter mu in Hartree (0 uses 1e6) */
    double scf_tol;     /* embedded subsystem SCF commutator residual tolerance (0 uses 1e-10) */
    int max_scf_iter;   /* maximum embedded subsystem SCF iterations (0 uses 64) */
    int diis_space;     /* embedded subsystem SCF DIIS subspace depth (0 uses 8) */
    int loc_max_iter;   /* maximum Pipek-Mezey localization Jacobi sweeps (0 uses 128) */
    double loc_tol;     /* Pipek-Mezey localization convergence tolerance (0 uses 1e-10) */
} gdft_proj_embed_cfg;

typedef struct {
    int converged;      /* 1 if supersystem and embedded subsystem SCF converged */
    int scf_iters;      /* embedded subsystem SCF iterations performed */
    int nocc_a;         /* occupied spatial orbitals assigned to active subsystem A */
    int nocc_b;         /* occupied spatial orbitals assigned to frozen environment B */
    double e_sup;       /* supersystem low-level DFT energy E_low[D_tot] in Hartree */
    double e_sub_low;   /* subsystem A low-level energy E_low[D_A^0] in Hartree */
    double e_sub_high;  /* subsystem A high-level SCF energy E_high[D_A] in Hartree */
    double e_corr;      /* subsystem A post-HF correlation energy (MP2/CCSD/CCSD(T)) in Hartree */
    double e_emb;       /* total projection-embedded energy in Hartree */
    double orth_err;    /* subsystem density orthogonality diagnostic Tr(D_A S D_B S) */
} gdft_proj_embed_res;

/* Populate projection-based embedding configuration `cfg` with standard defaults. */
void gdft_proj_embed_cfg_default(gdft_proj_embed_cfg *cfg);

/* Run projection-based WF-in-DFT or DFT-in-DFT embedding for atom partition `atom_subsys` (0 = A, 1 = B); returns 0 on success. */
int gdft_proj_embed_run(const gdft_job *job, const int *atom_subsys, const gdft_proj_embed_cfg *cfg,
    gdft_proj_embed_res *res);

#ifdef __cplusplus
}
#endif
