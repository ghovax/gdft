/**
 * @file gdft_corr_solid.h
 * @brief Native C11 float64 DFT+U/DFT+U+V, linear-response U, periodic DMET, and DMFT ED impurity solver.
 *
 * All energies, potentials, frequencies, and inverse temperatures use atomic units
 * (Hartree and Hartree^-1).
 */
#pragma once
#include "../gdft_drv.h"
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default self-consistency convergence tolerance (Hartree). */
#define GDFT_CORR_SOLID_SCF_TOL 1e-10

/** @brief Default maximum self-consistency iterations. */
#define GDFT_CORR_SOLID_MAX_ITER 128

/** @brief Default linear/Anderson mixing factor in (0, 1]. */
#define GDFT_CORR_SOLID_MIX 0.5

/** @brief Default chemical-potential electron-count matching tolerance. */
#define GDFT_CORR_SOLID_MU_TOL 1e-8

/** @brief Default inverse temperature beta = 1 / (k_B T) (Hartree^-1). */
#define GDFT_CORR_SOLID_BETA 32.0

/** @brief Default number of positive fermionic Matsubara frequencies. */
#define GDFT_CORR_SOLID_N_MATSUBARA 128

/** @brief Default number of Anderson bath orbitals for DMFT ED. */
#define GDFT_CORR_SOLID_N_BATH 4

/** @brief Default bath-discretization residual tolerance. */
#define GDFT_CORR_SOLID_BATH_TOL 1e-8

/** @brief Default finite-difference perturbation alpha for linear-response U (Hartree). */
#define GDFT_CORR_SOLID_LR_ALPHA 1e-2

/** @brief Default DIIS/Anderson extrapolation history depth. */
#define GDFT_CORR_SOLID_DIIS_SPACE 8

/** @brief Default diagonal regularization for DIIS Pulay matrix. */
#define GDFT_CORR_SOLID_DIIS_REG 1e-12

/** @brief Default eigenvalue cutoff for orthonormalization and Schmidt bath selection. */
#define GDFT_CORR_SOLID_EIG_CUT 1e-12

/** @brief Default Boltzmann weight cutoff for Lehmann Green's function summation. */
#define GDFT_CORR_SOLID_BOLTZ_CUT 1e-18

/** @brief Default exponential argument cutoff beta * (E - E_min) for Boltzmann weights. */
#define GDFT_CORR_SOLID_EXP_CUT 42.0

/** @brief Default neutrality-mode null-space tolerance for linear-response U inversion. */
#define GDFT_CORR_SOLID_LR_NEUTRAL_TOL 1e-6

/** @brief Default initial Levenberg-Marquardt damping for Anderson bath fitting. */
#define GDFT_CORR_SOLID_BATH_LM_INIT 1e-3

/** @brief Default maximum Levenberg-Marquardt trial steps per bath-fit iteration. */
#define GDFT_CORR_SOLID_BATH_LM_MAX_TRIES 16

/** @brief Default Levenberg-Marquardt damping shrink factor on accepted steps. */
#define GDFT_CORR_SOLID_BATH_LM_SHRINK 0.5

/** @brief Default Levenberg-Marquardt damping growth factor on rejected steps. */
#define GDFT_CORR_SOLID_BATH_LM_GROW 4.0

/** @brief Default Levenberg-Marquardt damping growth factor on singular linear systems. */
#define GDFT_CORR_SOLID_BATH_LM_SING_GROW 10.0

/** @brief Default Levenberg-Marquardt relative cost, floor, and min-damping tolerance. */
#define GDFT_CORR_SOLID_BATH_LM_TOL 1e-12

/** @brief Double-counting functional selector for Liechtenstein DFT+U. */
typedef enum {
    GDFT_DFTU_DC_FLL = 0, /**< Fully Localized Limit (FLL) double counting. */
    GDFT_DFTU_DC_AMF = 1  /**< Around Mean Field (AMF) double counting. */
} gdft_dftu_dc;

/**
 * @brief Configuration parameters for DFT+U, linear-response U, DMET, and DMFT solvers.
 */
typedef struct {
    double scf_tol;   /**< Self-consistency convergence tolerance (Hartree). */
    int max_iter;     /**< Maximum self-consistency iterations. */
    double mix;       /**< Mixing parameter in (0, 1]. */
    double mu_tol;    /**< Chemical-potential electron-count matching tolerance. */
    double beta;      /**< Inverse temperature beta (Hartree^-1). */
    int n_matsubara;  /**< Number of positive fermionic Matsubara frequencies. */
    int n_bath;       /**< Number of Anderson bath orbitals for DMFT ED. */
    double bath_tol;  /**< Bath-fitting residual convergence tolerance. */
    double lr_alpha;  /**< Finite-difference perturbation step alpha for linear-response U (Hartree). */
    int diis_space;   /**< DIIS/Anderson extrapolation subspace depth. */
    double diis_reg;  /**< DIIS Pulay matrix diagonal regularization. */
    double eig_cut;          /**< Eigenvalue cutoff for bath construction and pseudoinversion. */
    int nthreads;            /**< Number of OpenMP threads (<= 0 uses 1). */
    double boltz_cut;        /**< Boltzmann weight cutoff for Lehmann Green's function (default 1e-18). */
    double exp_cut;          /**< Exponential cutoff beta*(E - E_min) for thermal weights (default 42.0). */
    double lr_neutral_tol;   /**< Neutrality null-space tolerance in linear-response U (default 1e-6). */
    double bath_lm_init;     /**< Initial Levenberg-Marquardt damping lambda for bath fit (default 1e-3). */
    int bath_lm_max_tries;   /**< Maximum LM damping trials per bath-fit iteration (default 16). */
    double bath_lm_shrink;   /**< LM damping shrink factor on accepted step (default 0.5). */
    double bath_lm_grow;     /**< LM damping growth factor on rejected step (default 4.0). */
    double bath_lm_sing_grow;/**< LM damping growth factor on singular solve (default 10.0). */
    double bath_lm_tol;      /**< LM relative cost, diagonal-floor, and min-lambda tolerance (default 1e-12). */
} gdft_corr_solid_cfg;

/**
 * @brief Summary output of a DMET impurity calculation.
 */
typedef struct {
    double e_site;     /**< DMET energy per impurity site (Hartree). */
    double e_frag;     /**< Total DMET fragment energy (Hartree). */
    double mu;         /**< Converged impurity chemical potential (Hartree). */
    double n_imp_elec; /**< Total electron count on impurity sites. */
    int64_t n_bath;    /**< Number of entangled Schmidt bath orbitals. */
    int64_t n_emb;     /**< Total embedding space dimension (n_imp + n_bath). */
    int mu_iters;      /**< Chemical-potential root-finding iterations performed. */
    int converged;     /**< Non-zero if chemical-potential matching converged within mu_tol. */
} gdft_dmet_res;

/**
 * @brief Summary output of a DMFT self-consistency calculation.
 */
typedef struct {
    double z_qp;       /**< Quasiparticle renormalization factor Z = [1 - Im Sigma(i w_0) / w_0]^-1. */
    double n_imp;      /**< Total impurity occupation <n_up + n_dn>. */
    double double_occ; /**< Impurity double occupancy <n_up n_dn>. */
    double e_imp;      /**< Impurity ground/thermal expectation energy (Hartree). */
    double bath_err;   /**< Final bath discretization RMS residual. */
    double sigma_err;  /**< Final self-energy max-norm residual (Hartree). */
    int iters;         /**< DMFT self-consistency iterations performed. */
    int converged;     /**< Non-zero if self-energy converged within scf_tol. */
} gdft_dmft_res;

/**
 * @brief Initialize a @c gdft_corr_solid_cfg struct with standard library defaults.
 *
 * @param cfg Configuration struct to initialize (ignored if NULL).
 */
void gdft_corr_solid_cfg_init(gdft_corr_solid_cfg *cfg);

/**
 * @brief Evaluate Dudarev rotationally invariant DFT+U energy and orbital potential.
 *
 * Computes @f$ E_U = \frac{U_{\mathrm{eff}}}{2}\sum_\sigma \mathrm{Tr}[n^\sigma (I - n^\sigma)] @f$
 * and @f$ V^\sigma_{mm'} = U_{\mathrm{eff}}(\frac{1}{2}\delta_{mm'} - n^\sigma_{mm'}) @f$.
 * When @p n_spin is 1 (spin-restricted), @p occ holds the single-spin occupation matrix
 * @f$ n^\alpha = n^\beta @f$ and @p e_u includes the spin factor of 2 while @p v_u holds
 * the single-spin potential.
 *
 * @param n_orb  Correlated orbital block dimension M.
 * @param n_spin Number of spin channels (1 for restricted, 2 for unrestricted).
 * @param u_eff  Effective Hubbard parameter U_eff = U - J (Hartree).
 * @param occ    Spin-resolved occupation matrices of shape (@p n_spin, @p n_orb, @p n_orb).
 * @param e_u    Output Hubbard energy correction (Hartree).
 * @param v_u    Output Hubbard potential of shape (@p n_spin, @p n_orb, @p n_orb) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftu_dudarev(int64_t n_orb, int n_spin, double u_eff, const double *occ, double *e_u, double *v_u);

/**
 * @brief Evaluate Liechtenstein full (U, J) rotationally invariant DFT+U energy and potential.
 *
 * Supports Fully Localized Limit (@c GDFT_DFTU_DC_FLL) and Around Mean Field
 * (@c GDFT_DFTU_DC_AMF) double counting. When @p u_ijkl is NULL, constructs the
 * rotationally invariant Kanamori interaction tensor from (@p u_val, @p j_val)
 * in chemist's notation @f$ (m_1 m_2 | m_3 m_4) @f$, which reduces identically to
 * Dudarev FLL when @p j_val == 0.
 *
 * @param n_orb   Correlated orbital block dimension M.
 * @param n_spin  Number of spin channels (1 for restricted, 2 for unrestricted).
 * @param u_val   On-site Coulomb parameter U (Hartree).
 * @param j_val   On-site Hund exchange parameter J (Hartree).
 * @param dc_type Double-counting functional (@c GDFT_DFTU_DC_FLL or @c GDFT_DFTU_DC_AMF).
 * @param u_ijkl  Optional 4-index Coulomb tensor (@p n_orb^4) in chemist's notation, or NULL.
 * @param occ     Spin-resolved occupation matrices of shape (@p n_spin, @p n_orb, @p n_orb).
 * @param e_u     Output net Hubbard energy E_ee - E_dc (Hartree).
 * @param e_dc    Optional output double-counting energy E_dc (Hartree), or NULL.
 * @param v_u     Output net Hubbard potential of shape (@p n_spin, @p n_orb, @p n_orb) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftu_liechtenstein(int64_t n_orb, int n_spin, double u_val, double j_val, int dc_type,
    const double *u_ijkl, const double *occ, double *e_u, double *e_dc, double *v_u);

/**
 * @brief Evaluate inter-site DFT+U+V energy and orbital potential for a pair (I, J).
 *
 * Computes @f$ E_V = -\frac{V_{IJ}}{2}\sum_\sigma \mathrm{Tr}[n^{IJ\sigma} n^{JI\sigma}] @f$
 * and @f$ V^{IJ\sigma}_{mm'} = -V_{IJ} n^{IJ\sigma}_{mm'} @f$.
 *
 * @param n_orb_i  Orbital block dimension on site I.
 * @param n_orb_j  Orbital block dimension on site J.
 * @param n_spin   Number of spin channels (1 for restricted, 2 for unrestricted).
 * @param v_ij     Inter-site Hubbard interaction V_IJ (Hartree).
 * @param occ_ij   Inter-site occupation matrices of shape (@p n_spin, @p n_orb_i, @p n_orb_j).
 * @param e_v      Output inter-site energy correction (Hartree).
 * @param v_ij_out Output inter-site potential of shape (@p n_spin, @p n_orb_i, @p n_orb_j) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftuv_intersite(int64_t n_orb_i, int64_t n_orb_j, int n_spin, double v_ij, const double *occ_ij,
    double *e_v, double *v_ij_out);

/**
 * @brief Project an AO-basis density matrix onto a local orbital subspace.
 *
 * Computes @f$ n = P^T D P @f$ for projector @p proj of shape (@p nao, @p n_orb).
 *
 * @param blas  Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nao   Number of atomic orbitals.
 * @param n_orb Correlated orbital subspace dimension.
 * @param proj  Projector matrix of shape (@p nao, @p n_orb), e.g. S^{1/2} columns.
 * @param dm    AO-basis density matrix of shape (@p nao, @p nao).
 * @param occ   Output projected occupation matrix of shape (@p n_orb, @p n_orb).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftu_project(const gdft_blas *blas, int64_t nao, int64_t n_orb, const double *proj, const double *dm,
    double *occ);

/**
 * @brief Accumulate an on-site local Hubbard potential into an AO-basis Fock matrix.
 *
 * Accumulates @f$ V_{\mathrm{AO}} \mathrel{+}= P V_U P^T @f$.
 *
 * @param blas  Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nao   Number of atomic orbitals.
 * @param n_orb Correlated orbital subspace dimension.
 * @param proj  Projector matrix of shape (@p nao, @p n_orb).
 * @param v_u   Local Hubbard potential of shape (@p n_orb, @p n_orb) (Hartree).
 * @param v_ao  In/out AO-basis potential matrix of shape (@p nao, @p nao) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftu_unproject(const gdft_blas *blas, int64_t nao, int64_t n_orb, const double *proj, const double *v_u,
    double *v_ao);

/**
 * @brief Accumulate an inter-site Hubbard V potential into a symmetric AO-basis Fock matrix.
 *
 * Accumulates @f$ V_{\mathrm{AO}} \mathrel{+}= \frac{1}{2}(P_I V_{IJ} P_J^T + P_J V_{IJ}^T P_I^T) @f$.
 *
 * @param blas    Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nao     Number of atomic orbitals.
 * @param n_orb_i Orbital dimension on site I.
 * @param n_orb_j Orbital dimension on site J.
 * @param proj_i  Projector matrix for site I of shape (@p nao, @p n_orb_i).
 * @param proj_j  Projector matrix for site J of shape (@p nao, @p n_orb_j).
 * @param v_ij    Inter-site potential of shape (@p n_orb_i, @p n_orb_j) (Hartree).
 * @param v_ao    In/out symmetric AO-basis potential of shape (@p nao, @p nao) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftuv_unproject(const gdft_blas *blas, int64_t nao, int64_t n_orb_i, int64_t n_orb_j, const double *proj_i,
    const double *proj_j, const double *v_ij, double *v_ao);

/**
 * @brief Invert bare and self-consistent response matrices for linear-response Hubbard U.
 *
 * Computes @f$ U_{\mathrm{mat}} = \chi_0^+ - \chi^+ @f$ using symmetric eigendecomposition
 * with threshold @c cfg->eig_cut, handling closed-system background-neutrality modes cleanly.
 *
 * @param blas   Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_site Number of correlated sites.
 * @param chi0   Bare occupation response matrix (@p n_site, @p n_site).
 * @param chi    Self-consistent occupation response matrix (@p n_site, @p n_site).
 * @param cfg    Configuration struct (if NULL, uses standard defaults).
 * @param u_mat  Output interaction matrix (@p n_site, @p n_site) (Hartree).
 * @param u_site Output effective per-site U values (@p n_site,) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dftu_lr_invert(const gdft_blas *blas, int64_t n_site, const double *chi0, const double *chi,
    const gdft_corr_solid_cfg *cfg, double *u_mat, double *u_site);

/**
 * @brief Compute linear-response Hubbard U directly on a mean-field lattice Hamiltonian.
 *
 * Applies symmetric finite-difference perturbations @f$ \pm \alpha @f$ (@c cfg->lr_alpha)
 * to each site of @p h0 with mean-field on-site interaction @p u_in, computes bare @p chi0
 * and self-consistent @p chi via C11 SCF with DIIS, and inverts to recover @p u_site.
 *
 * @param blas   Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_site Number of lattice sites.
 * @param h0     One-body lattice Hamiltonian (@p n_site, @p n_site) (Hartree).
 * @param u_in   Known on-site interaction parameter per site (@p n_site,) (Hartree).
 * @param n_occ  Number of occupied spin-orbitals per spin channel.
 * @param cfg    Configuration struct (if NULL, uses standard defaults).
 * @param chi0   Output bare response matrix (@p n_site, @p n_site).
 * @param chi    Output self-consistent response matrix (@p n_site, @p n_site).
 * @param u_mat  Output interaction matrix (@p n_site, @p n_site) (Hartree).
 * @param u_site Output recovered per-site linear-response U (@p n_site,) (Hartree).
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dftu_lr_hubbard(const gdft_blas *blas, int64_t n_site, const double *h0, const double *u_in, int64_t n_occ,
    const gdft_corr_solid_cfg *cfg, double *chi0, double *chi, double *u_mat, double *u_site);

/**
 * @brief Compute linear-response Hubbard U via analytic CPKS/CPHF on a molecular or periodic @c gdft_job.
 *
 * Constructs the unified system (single molecule for @c n_tv == 0 or nearest-image periodic supercell
 * for @c n_tv in 1..3), solves the ground-state SCF, projects Lowdin site operators onto the occupied-virtual
 * orbital space, evaluates the bare (@p chi0) and self-consistent CPKS/CPHF (@p chi) occupation-response
 * matrices, and inverts them into the interaction matrix @p u_mat and on-site values @p u_site.
 *
 * @param job       Molecular or periodic calculation descriptor (@c n_tv in 0..3).
 * @param n_site    Number of correlated sites.
 * @param ao_starts Inclusive unit-cell AO start indices of length @p n_site.
 * @param ao_stops  Exclusive unit-cell AO stop indices of length @p n_site.
 * @param cfg       Configuration struct (if NULL, uses standard defaults).
 * @param chi0      Output bare occupation-response matrix (@p n_site, @p n_site) (e/Hartree).
 * @param chi       Output self-consistent occupation-response matrix (@p n_site, @p n_site) (e/Hartree).
 * @param u_mat     Output full Hubbard interaction matrix (@p n_site, @p n_site) (Hartree).
 * @param u_site    Output diagonal site Hubbard U values (@p n_site,) (Hartree).
 * @return 0 on success, or negative error code on invalid arguments or solver failure.
 */
int gdft_dftu_lr_job(const gdft_job *job, int64_t n_site, const int64_t *ao_starts, const int64_t *ao_stops,
    const gdft_corr_solid_cfg *cfg, double *chi0, double *chi, double *u_mat, double *u_site);

/**
 * @brief Construct the exact Schmidt bath and orthonormal embedding basis T = [I_imp, B_bath].
 *
 * Extracts the environment-impurity block @f$ D_{\mathrm{env,imp}} @f$ from @p rdm1,
 * diagonalizes its Gram matrix via @c gdft_eigh_cols, keeps singular values above
 * @c cfg->eig_cut, and orthonormalizes the resulting bath orbitals.
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_orb      Total number of lattice orbitals.
 * @param n_imp      Number of impurity orbitals (indexed 0 .. n_imp - 1).
 * @param rdm1       Mean-field single-spin 1-RDM of shape (@p n_orb, @p n_orb).
 * @param cfg        Configuration struct (if NULL, uses standard defaults).
 * @param n_bath_out Output number of entangled bath orbitals (<= n_imp).
 * @param emb_basis  Output embedding basis T of shape (@p n_orb, @p n_imp + *n_bath_out),
 *                   caller buffer must hold at least @p n_orb * (2 * @p n_imp) doubles.
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dmet_bath(const gdft_blas *blas, int64_t n_orb, int64_t n_imp, const double *rdm1,
    const gdft_corr_solid_cfg *cfg, int64_t *n_bath_out, double *emb_basis);

/**
 * @brief Build a real-space mean-field 1-RDM from k-space Bloch Hamiltonians.
 *
 * Diagonalizes each Hermitian @f$ H(\mathbf{k}) @f$ via @c gdft_zheev, determines the
 * global Fermi level for @p n_occ_tot occupied bands across all k-points, and Fourier
 * transforms the occupied projector into real-space lattice blocks.
 *
 * @param blas      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nk        Number of k-points.
 * @param n_cell    Number of orbitals per unit cell.
 * @param n_occ_tot Total number of occupied single-spin states across all @p nk k-points.
 * @param hk_re     Real part of Bloch Hamiltonians (@p nk, @p n_cell, @p n_cell).
 * @param hk_im     Imaginary part of Bloch Hamiltonians (@p nk, @p n_cell, @p n_cell).
 * @param kpts_frac Fractional k-point coordinates (@p nk, 3).
 * @param rvecs     Integer lattice translation vectors (@p n_r, 3).
 * @param n_r       Number of real-space unit cells.
 * @param rdm1_real Output real-space 1-RDM of shape (@p n_r * @p n_cell, @p n_r * @p n_cell).
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dmet_kspace_rdm1(const gdft_blas *blas, int64_t nk, int64_t n_cell, int64_t n_occ_tot,
    const double *hk_re, const double *hk_im, const double *kpts_frac, const double *rvecs, int64_t n_r,
    double *rdm1_real);

/**
 * @brief Solve a periodic or finite Hubbard lattice via single-shot DMET with C11 FCI impurity solver.
 *
 * Constructs the mean-field 1-RDM from @p h1, builds the exact Schmidt bath, projects the
 * embedding Hamiltonian, matches the impurity electron count @p target_n_imp via chemical
 * potential optimization, and computes the exact DMET energy per site.
 *
 * @param blas         Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_site       Total number of lattice sites.
 * @param n_imp        Number of impurity sites (indexed 0 .. n_imp - 1).
 * @param n_occ_spin   Number of occupied electrons per spin channel in the full lattice.
 * @param h1           One-body lattice Hamiltonian (@p n_site, @p n_site) (Hartree).
 * @param u_val        On-site Hubbard interaction U (Hartree).
 * @param target_n_imp Target total electron count (both spins) on the impurity fragment.
 * @param cfg          Configuration struct (if NULL, uses standard defaults).
 * @param res          Output DMET summary result struct.
 * @param rdm1_emb     Optional output spin-summed embedding 1-RDM (caller buffer >= (2*n_imp)^2 doubles), or NULL.
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dmet_hubbard(const gdft_blas *blas, int64_t n_site, int64_t n_imp, int64_t n_occ_spin, const double *h1,
    double u_val, double target_n_imp, const gdft_corr_solid_cfg *cfg, gdft_dmet_res *res, double *rdm1_emb);

/**
 * @brief Generate positive fermionic Matsubara frequencies @f$ \omega_n = (2n + 1)\pi / \beta @f$.
 *
 * @param beta        Inverse temperature (Hartree^-1).
 * @param n_matsubara Number of Matsubara frequencies.
 * @param omega       Output frequency array of length @p n_matsubara (Hartree).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dmft_matsubara_grid(double beta, int n_matsubara, double *omega);

/**
 * @brief Compute the local lattice Matsubara Green's function for a single-band dispersion.
 *
 * Evaluates @f$ G_{\mathrm{loc}}(i\omega_n) = \sum_k w_k [i\omega_n + \mu - \epsilon_k - \Sigma(i\omega_n)]^{-1} @f$.
 *
 * @param nk          Number of k-points / quadrature nodes.
 * @param eps_k       Band energies of length @p nk (Hartree).
 * @param weights     Normalized k-point weights of length @p nk.
 * @param mu          Chemical potential (Hartree).
 * @param n_matsubara Number of Matsubara frequencies.
 * @param omega       Matsubara frequencies of length @p n_matsubara (Hartree).
 * @param sigma_re    Real part of self-energy of length @p n_matsubara (Hartree).
 * @param sigma_im    Imaginary part of self-energy of length @p n_matsubara (Hartree).
 * @param gloc_re     Output real part of G_loc of length @p n_matsubara (Hartree^-1).
 * @param gloc_im     Output imaginary part of G_loc of length @p n_matsubara (Hartree^-1).
 * @return 0 on success, or negative error code on invalid arguments.
 */
int gdft_dmft_gloc(int64_t nk, const double *eps_k, const double *weights, double mu, int n_matsubara,
    const double *omega, const double *sigma_re, const double *sigma_im, double *gloc_re, double *gloc_im);

/**
 * @brief Solve the Anderson Impurity Model via exact diagonalization and Lehmann Green's function.
 *
 * Diagonalizes all particle-number sectors @f$ (n_\alpha, n_\beta) @f$ via @c gdft_eigh_cols
 * and evaluates the exact finite-temperature Lehmann Matsubara Green's function @f$ G(i\omega_n) @f$,
 * impurity occupation, double occupancy, and thermal expectation energy.
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param eps_imp    Local impurity orbital energy (Hartree).
 * @param mu         Chemical potential (Hartree).
 * @param u_val      On-site Hubbard interaction U (Hartree).
 * @param n_bath     Number of Anderson bath orbitals (>= 0).
 * @param eps_bath   Bath orbital energies of length @p n_bath (Hartree), may be NULL if @p n_bath == 0.
 * @param v_bath     Impurity-bath hybridization hoppings of length @p n_bath (Hartree), may be NULL if @p n_bath == 0.
 * @param beta       Inverse temperature (Hartree^-1).
 * @param n_matsubara Number of Matsubara frequencies.
 * @param omega      Matsubara frequencies of length @p n_matsubara (Hartree).
 * @param cfg        Optional configuration struct (if NULL, uses standard defaults).
 * @param g_re       Output real part of impurity Green's function of length @p n_matsubara (Hartree^-1).
 * @param g_im       Output imaginary part of impurity Green's function of length @p n_matsubara (Hartree^-1).
 * @param n_imp_out  Optional output total impurity occupation <n_up + n_dn>, or NULL.
 * @param docc_out   Optional output double occupancy <n_up n_dn>, or NULL.
 * @param e_imp_out  Optional output thermal expectation energy (Hartree), or NULL.
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dmft_aim_ed(const gdft_blas *blas, double eps_imp, double mu, double u_val, int n_bath,
    const double *eps_bath, const double *v_bath, double beta, int n_matsubara, const double *omega,
    const gdft_corr_solid_cfg *cfg, double *g_re, double *g_im, double *n_imp_out, double *docc_out,
    double *e_imp_out);

/**
 * @brief Fit an Anderson bath discretization to a target Matsubara hybridization function.
 *
 * Minimizes @f$ \sum_n \omega_n^{-1} |\Delta(i\omega_n) - \sum_b V_b^2 / (i\omega_n - \epsilon_b)|^2 @f$
 * via damped Gauss-Newton (Levenberg-Marquardt) with analytic Jacobians.
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_matsubara Number of Matsubara frequencies.
 * @param omega      Matsubara frequencies of length @p n_matsubara (Hartree).
 * @param hyb_re     Real part of target hybridization Delta(i w_n) of length @p n_matsubara.
 * @param hyb_im     Imaginary part of target hybridization Delta(i w_n) of length @p n_matsubara.
 * @param n_bath     Number of bath orbitals to fit (>= 0).
 * @param cfg        Configuration struct (if NULL, uses standard defaults).
 * @param eps_bath   In/out bath energies of length @p n_bath (Hartree).
 * @param v_bath     In/out bath hoppings of length @p n_bath (Hartree).
 * @param err_out    Optional output final RMS fitting residual, or NULL.
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dmft_fit_bath(const gdft_blas *blas, int n_matsubara, const double *omega, const double *hyb_re,
    const double *hyb_im, int n_bath, const gdft_corr_solid_cfg *cfg, double *eps_bath, double *v_bath,
    double *err_out);

/**
 * @brief Run full single-site DMFT self-consistency with C11 ED impurity solver and DIIS mixing.
 *
 * Iterates local lattice Green's function, Weiss field, Anderson bath discretization,
 * exact-diagonalization impurity solver, Dyson self-energy, and DIIS/linear mixing
 * until @c cfg->scf_tol or @c cfg->max_iter is reached.
 *
 * @param blas      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nk        Number of k-points / quadrature nodes.
 * @param eps_k     Band dispersion energies of length @p nk (Hartree).
 * @param weights   Normalized k-point weights of length @p nk.
 * @param mu        Chemical potential (Hartree).
 * @param u_val     On-site Hubbard interaction U (Hartree).
 * @param cfg       Configuration struct (if NULL, uses standard defaults).
 * @param res       Output DMFT summary result struct.
 * @param omega_out Optional output Matsubara frequencies of length @c cfg->n_matsubara, or NULL.
 * @param sigma_re  Optional output real part of self-energy of length @c cfg->n_matsubara, or NULL.
 * @param sigma_im  Optional output imaginary part of self-energy of length @c cfg->n_matsubara, or NULL.
 * @param gloc_re   Optional output real part of local Green's function of length @c cfg->n_matsubara, or NULL.
 * @param gloc_im   Optional output imaginary part of local Green's function of length @c cfg->n_matsubara, or NULL.
 * @return 0 on success, or negative error code on failure.
 */
int gdft_dmft_solve(const gdft_blas *blas, int64_t nk, const double *eps_k, const double *weights, double mu,
    double u_val, const gdft_corr_solid_cfg *cfg, gdft_dmft_res *res, double *omega_out, double *sigma_re,
    double *sigma_im, double *gloc_re, double *gloc_im);

#ifdef __cplusplus
}
#endif
