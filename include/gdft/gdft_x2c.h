/* Relativistic Hamiltonians and 4-component Dirac-Coulomb-Breit (DCB) kernels. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Construct the spin-free one-electron X2C (exact two-component) core Hamiltonian.
 *
 * Solves the modified Dirac equation in the kinetically balanced basis, extracts the decoupling matrix @f$ X = C_S C_L^+ @f$ via one-sided Jacobi SVD of @f$ C_L @f$, builds the folded metric @f$ \tilde{S} = S + (2c^2)^{-1} X^\top T X @f$ and renormalization factor @f$ R = S^{-1/2} (S^{1/2} \tilde{S}^{-1} S^{1/2})^{1/2} S^{1/2} @f$, and returns the symmetrized scalar-relativistic Hamiltonian @f$ H_{\text{X2C}} = R^\top (V + T X + X^\top T + X^\top (\tfrac{1}{4c^2} W - T) X) R @f$ in Hartree.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table providing `dgemm` and `dsyevd` (via `gdft_eigh`).
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major symmetric.
 * @param[in] kin AO non-relativistic kinetic energy matrix @f$ T @f$ in Hartree, shape `(n, n)` row-major symmetric.
 * @param[in] nuc AO nuclear-electron attraction potential matrix @f$ V @f$ in Hartree, shape `(n, n)` row-major symmetric.
 * @param[in] rel_vpot Small-component relativistic potential matrix @f$ W = \langle \mathbf{p} V \cdot \mathbf{p} \rangle @f$ in atomic units, shape `(n, n)` row-major symmetric.
 * @param[in] n Number of spatial AO basis functions.
 * @param[in] light_speed Speed of light @f$ c @f$ in atomic units (approximately 137.036).
 * @param[in] tol Eigenvalue threshold below which near-linearly-dependent modes are dropped in symmetric matrix powers.
 * @param[out] out Symmetrized X2C one-electron core Hamiltonian in Hartree, shape `(n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; parallelism is handled by BLAS).
 */
void gdft_x2c_ham(const void *blas, const double *ovlp, const double *kin, const double *nuc, const double *rel_vpot, int64_t n, double light_speed, double tol, double *out, int64_t nthreads);

/**
 * @brief Construct the spin-free second-order Douglas-Kroll-Hess (DKH2) one-electron core Hamiltonian.
 */
void gdft_dkh2_ham(const void *blas, const double *ovlp, const double *kin, const double *nuc, const double *rel_vpot, int64_t n, double light_speed, double tol, double *out, int64_t nthreads);

/**
 * @brief Extract the spin-free one-electron X2C decoupling matrix @f$ X @f$, renormalization matrix @f$ R @f$, and optionally the core Hamiltonian @f$ H_{\text{X2C}} @f$.
 *
 * Solves the spin-free modified Dirac equation in the kinetically balanced AO basis and writes the decoupling matrix @f$ X = C_S C_L^{-1} @f$ and metric renormalization factor @f$ R = S^{-1/2} (S^{1/2} \tilde{S}^{-1} S^{1/2})^{1/2} S^{1/2} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] kin AO non-relativistic kinetic energy matrix @f$ T @f$, shape `(n, n)` row-major.
 * @param[in] nuc AO nuclear attraction matrix @f$ V @f$, shape `(n, n)` row-major.
 * @param[in] rel_vpot Small-component relativistic potential @f$ W = \langle \mathbf{p} V \cdot \mathbf{p} \rangle @f$, shape `(n, n)` row-major.
 * @param[in] n Number of spatial AO basis functions.
 * @param[in] light_speed Speed of light @f$ c @f$ in atomic units (<= 0 selects GDFT_SPEED_LIGHT_AU = 137.03599917685017).
 * @param[in] tol Eigenvalue threshold for symmetric matrix powers (<= 0 selects 1e-12).
 * @param[out] x_out Decoupling matrix @f$ X @f$, shape `(n, n)` row-major (may be NULL).
 * @param[out] r_out Renormalization matrix @f$ R @f$, shape `(n, n)` row-major (may be NULL).
 * @param[out] h_out Optional spin-free X2C core Hamiltonian @f$ H_{\text{X2C}} @f$, shape `(n, n)` row-major (may be NULL).
 * @return 0 on success, negative error code on failure.
 */
int gdft_x2c_decouple(const void *blas, const double *ovlp, const double *kin, const double *nuc,
    const double *rel_vpot, int64_t n, double light_speed, double tol,
    double *x_out, double *r_out, double *h_out);

/**
 * @brief Apply the exact picture-change-error-free (PCE-free) spin-free X2C operator transformation.
 *
 * Computes @f$ O_{\text{X2C}} = R^\top (O_{LL} + O_{LS} X + X^\top O_{SL} + X^\top O_{SS} X) R @f$.
 * Any of `o_ll`, `o_ls`, `o_sl`, `o_ss` may be NULL and are treated as zero matrices.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Matrix dimension (number of spatial AOs).
 * @param[in] x_mat X2C decoupling matrix @f$ X @f$, shape `(n, n)` row-major.
 * @param[in] r_mat X2C renormalization matrix @f$ R @f$, shape `(n, n)` row-major.
 * @param[in] o_ll Large-large operator block @f$ O_{LL} @f$, shape `(n, n)` (may be NULL).
 * @param[in] o_ls Large-small operator block @f$ O_{LS} @f$, shape `(n, n)` (may be NULL).
 * @param[in] o_sl Small-large operator block @f$ O_{SL} @f$, shape `(n, n)` (may be NULL).
 * @param[in] o_ss Small-small operator block @f$ O_{SS} @f$, shape `(n, n)` (may be NULL).
 * @param[out] o_out Picture-change-transformed operator @f$ O_{\text{X2C}} @f$, shape `(n, n)` row-major.
 * @return 0 on success, negative error code on failure.
 */
int gdft_x2c_pce_transform(const void *blas, int64_t n, const double *x_mat, const double *r_mat,
    const double *o_ll, const double *o_ls, const double *o_sl, const double *o_ss, double *o_out);

/**
 * @brief Extract 2-component spinor X2C decoupling matrix @f$ X @f$, renormalization matrix @f$ R @f$, and optionally @f$ H_{\text{X2C}} @f$.
 *
 * Solves the 4-component one-electron Dirac equation in the kinetically balanced 2c spinor basis
 * using split real/imaginary float64 layout and returns complex @f$ X = C_S C_L^{-1} @f$ and
 * @f$ R = S^{-1/2} (S^{1/2} \tilde{S}^{-1} S^{1/2})^{1/2} S^{1/2} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n2c Number of 2-component spinor basis functions.
 * @param[in] s_r Real part of spinor overlap @f$ S @f$, shape `(n2c, n2c)`.
 * @param[in] s_i Imaginary part of spinor overlap @f$ S @f$, shape `(n2c, n2c)`.
 * @param[in] t_r Real part of spinor kinetic energy @f$ T = \tfrac{1}{2} \langle \boldsymbol{\sigma}\cdot\mathbf{p} | \boldsymbol{\sigma}\cdot\mathbf{p} \rangle @f$, shape `(n2c, n2c)`.
 * @param[in] t_i Imaginary part of spinor kinetic energy @f$ T @f$, shape `(n2c, n2c)`.
 * @param[in] v_r Real part of spinor nuclear attraction @f$ V @f$, shape `(n2c, n2c)`.
 * @param[in] v_i Imaginary part of spinor nuclear attraction @f$ V @f$, shape `(n2c, n2c)`.
 * @param[in] w_r Real part of spinor @f$ W = \langle (\boldsymbol{\sigma}\cdot\mathbf{p}) V (\boldsymbol{\sigma}\cdot\mathbf{p}) \rangle @f$, shape `(n2c, n2c)`.
 * @param[in] w_i Imaginary part of spinor @f$ W @f$, shape `(n2c, n2c)`.
 * @param[in] light_speed Speed of light @f$ c @f$ in atomic units (<= 0 selects GDFT_SPEED_LIGHT_AU = 137.03599917685017).
 * @param[in] tol Metric eigenvalue cutoff (<= 0 selects 1e-12).
 * @param[out] x_r Real part of decoupling matrix @f$ X @f$, shape `(n2c, n2c)` (may be NULL).
 * @param[out] x_i Imaginary part of decoupling matrix @f$ X @f$, shape `(n2c, n2c)` (may be NULL).
 * @param[out] r_r Real part of renormalization matrix @f$ R @f$, shape `(n2c, n2c)` (may be NULL).
 * @param[out] r_i Imaginary part of renormalization matrix @f$ R @f$, shape `(n2c, n2c)` (may be NULL).
 * @param[out] h_r Optional real part of 2c X2C core Hamiltonian, shape `(n2c, n2c)` (may be NULL).
 * @param[out] h_i Optional imaginary part of 2c X2C core Hamiltonian, shape `(n2c, n2c)` (may be NULL).
 * @return 0 on success, negative error code on failure.
 */
int gdft_x2c_spinor_decouple(const void *blas, int64_t n2c,
    const double *s_r, const double *s_i, const double *t_r, const double *t_i,
    const double *v_r, const double *v_i, const double *w_r, const double *w_i,
    double light_speed, double tol,
    double *x_r, double *x_i, double *r_r, double *r_i, double *h_r, double *h_i);

/**
 * @brief Apply the exact picture-change-error-free (PCE-free) 2-component spinor X2C operator transformation.
 *
 * Computes @f$ O_{\text{X2C}} = R^\dagger (O_{LL} + O_{LS} X + X^\dagger O_{SL} + X^\dagger O_{SS} X) R @f$
 * in split real/imaginary float64 layout. Any operator block pair `(r, i)` may be NULL and is treated as zero.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n2c Number of 2-component spinor basis functions.
 * @param[in] x_r Real part of decoupling matrix @f$ X @f$, shape `(n2c, n2c)`.
 * @param[in] x_i Imaginary part of decoupling matrix @f$ X @f$, shape `(n2c, n2c)`.
 * @param[in] r_r Real part of renormalization matrix @f$ R @f$, shape `(n2c, n2c)`.
 * @param[in] r_i Imaginary part of renormalization matrix @f$ R @f$, shape `(n2c, n2c)`.
 * @param[in] oll_r Real part of @f$ O_{LL} @f$ (may be NULL).
 * @param[in] oll_i Imaginary part of @f$ O_{LL} @f$ (may be NULL).
 * @param[in] ols_r Real part of @f$ O_{LS} @f$ (may be NULL).
 * @param[in] ols_i Imaginary part of @f$ O_{LS} @f$ (may be NULL).
 * @param[in] osl_r Real part of @f$ O_{SL} @f$ (may be NULL).
 * @param[in] osl_i Imaginary part of @f$ O_{SL} @f$ (may be NULL).
 * @param[in] oss_r Real part of @f$ O_{SS} @f$ (may be NULL).
 * @param[in] oss_i Imaginary part of @f$ O_{SS} @f$ (may be NULL).
 * @param[out] out_r Real part of @f$ O_{\text{X2C}} @f$, shape `(n2c, n2c)`.
 * @param[out] out_i Imaginary part of @f$ O_{\text{X2C}} @f$, shape `(n2c, n2c)`.
 * @return 0 on success, negative error code on failure.
 */
int gdft_x2c_spinor_pce_transform(const void *blas, int64_t n2c,
    const double *x_r, const double *x_i, const double *r_r, const double *r_i,
    const double *oll_r, const double *oll_i, const double *ols_r, const double *ols_i,
    const double *osl_r, const double *osl_i, const double *oss_r, const double *oss_i,
    double *out_r, double *out_i);

/** @brief Relativistic two-electron interaction level for 4-component Dirac-Hartree-Fock. */
typedef enum {
    GDFT_DCB_COULOMB = 0, /**< Dirac-Coulomb (LLLL + SSLL + SSSS). */
    GDFT_DCB_GAUNT = 1,   /**< Dirac-Coulomb-Gaunt (adds magnetic Gaunt interaction). */
    GDFT_DCB_BREIT = 2    /**< Dirac-Coulomb-Breit (adds full Breit interaction). */
} gdft_dcb_mode;

/** @brief libcint spinor integral function addresses for 4-component DCB-SCF. */
typedef struct {
    int64_t cgto_spinor;     /**< Address of CINTcgto_spinor(int bas_id, const int *bas). */
    int64_t ovlp_spinor;     /**< Address of int1e_ovlp_spinor. */
    int64_t nuc_spinor;      /**< Address of int1e_nuc_spinor. */
    int64_t spsp_spinor;     /**< Address of int1e_spsp_spinor. */
    int64_t spnucsp_spinor;  /**< Address of int1e_spnucsp_spinor. */
    int64_t eri_llll;        /**< Address of int2e_spinor. */
    int64_t eri_ssll;        /**< Address of int2e_spsp1_spinor. */
    int64_t eri_ssss;        /**< Address of int2e_spsp1spsp2_spinor. */
    int64_t eri_gaunt_lsls;  /**< Address of int2e_ssp1ssp2_spinor (mode == GDFT_DCB_GAUNT). */
    int64_t eri_gaunt_lssl;  /**< Address of int2e_ssp1sps2_spinor (mode == GDFT_DCB_GAUNT). */
    int64_t eri_breit_lsls;  /**< Address of int2e_breit_ssp1ssp2_spinor (mode == GDFT_DCB_BREIT). */
    int64_t eri_breit_lssl;  /**< Address of int2e_breit_ssp1sps2_spinor (mode == GDFT_DCB_BREIT). */
} gdft_dcb_cint;

/** @brief Configuration parameters for 4-component Dirac-Coulomb-Breit Hartree-Fock. */
typedef struct {
    int natm;             /**< Number of atoms in libcint atm table. */
    int nbas;             /**< Number of basis shells in libcint bas table. */
    int nelec;            /**< Total number of electrons. */
    int mode;             /**< Interaction level (gdft_dcb_mode). */
    int max_iter;         /**< Maximum SCF iterations (0 selects default 80). */
    int nthreads;         /**< OpenMP thread count (0 selects 1). */
    double light_speed;   /**< Speed of light c in a.u. (<= 0 selects GDFT_SPEED_LIGHT_AU = 137.03599917685017). */
    double e_nuc;         /**< Nuclear repulsion energy in Hartree. */
    double conv_tol;      /**< SCF energy convergence tolerance in Hartree (<= 0 selects 1e-9). */
    double lin_dep_tol;   /**< Metric eigenvalue threshold (<= 0 selects 1e-10). */
} gdft_dcb_cfg;

/** @brief Converged energies and metadata returned by gdft_dcb_scf. */
typedef struct {
    double e_tot;         /**< Total 4-component relativistic HF energy in Hartree. */
    double e_elec;        /**< Electronic energy in Hartree. */
    double e_1e;          /**< One-electron energy in Hartree. */
    double e_2e;          /**< Two-electron energy in Hartree. */
    int n2c;              /**< Number of 2-component spinor basis functions. */
    int n4c;              /**< Number of 4-component bispinor basis functions (2 * n2c). */
    int niter;            /**< Number of SCF iterations performed. */
    int converged;        /**< 1 if SCF converged within tolerance, 0 otherwise. */
} gdft_dcb_res;

/**
 * @brief Run 4-component Dirac-Coulomb(-Gaunt/-Breit) Hartree-Fock with restricted kinetic balance.
 *
 * Solves the 4-component Dirac-Fock equations in the kinetically balanced spinor basis using
 * split real/imaginary float64 complex arithmetic, Pulay DIIS acceleration, and arena scratch.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] ci Pointer to `gdft_dcb_cint` holding libcint spinor integral addresses.
 * @param[in] atm libcint atom table, shape `(natm, 6)`.
 * @param[in] bas libcint basis table, shape `(nbas, 8)`.
 * @param[in] env libcint environment double array.
 * @param[in] cfg Pointer to `gdft_dcb_cfg` solver configuration.
 * @param[out] res Pointer to `gdft_dcb_res` receiving energies and convergence metadata.
 * @param[out] mo_energy_out Optional buffer of length `2 * n2c` for sorted 4c spinor eigenvalues (Hartree); may be NULL.
 * @param[out] dm_re_out Optional buffer of length `4 * n2c * n2c` for real part of 4c density matrix; may be NULL.
 * @param[out] dm_im_out Optional buffer of length `4 * n2c * n2c` for imaginary part of 4c density matrix; may be NULL.
 * @return 0 on success, negative error code on invalid input or numerical failure.
 */
int gdft_dcb_scf(const void *blas, const gdft_dcb_cint *ci, const int *atm, const int *bas,
    const double *env, const gdft_dcb_cfg *cfg, gdft_dcb_res *res,
    double *mo_energy_out, double *dm_re_out, double *dm_im_out);

/**
 * @brief Run core-valence-separated CVS-EOM-CCSD for core-level XAS excitation energies.
 *
 * Projects the EOM-CCSD sigma vector and Davidson subspace onto excitations containing at least
 * one core hole index `i < cvs_ncore` (within the active occupied space), isolating K-/L-edge
 * core-excited states from the valence continuum.
 * @param[in] w Converged RHF/CCSD wavefunction (`gdft_wfn`).
 * @param[in] job Job descriptor (`gdft_job`).
 * @param[in] mol Molecular basis descriptor (`gdft_mol`).
 * @param[in] cvs_ncore Number of lowest active occupied orbitals defining the core projector (>= 1).
 * @param[in] nstates Number of lowest core-excited states to compute.
 * @param[out] exc_ha Output array of length `nstates` receiving CVS-EOM-CCSD excitation energies in Hartree.
 * @param[out] osc_out Optional output array of length `nstates` receiving oscillator strengths (may be NULL).
 * @return 0 on success, negative error code on failure.
 */
int gdft_cvs_eomcc_run(const gdft_job *job, int cvs_ncore, int nstates,
    double *exc_ha, double *osc_out);

/**
 * @brief Compute isotropic Fermi-contact and anisotropic spin-dipole hyperfine coupling tensors.
 *
 * Evaluates full AO spin density (all angular momenta l >= 0) at each nuclear position for
 * isotropic Fermi-contact couplings `a_iso_mhz` (MHz) and the traceless 3x3 spin-dipole tensor
 * `a_dip_mhz` (MHz) per atom using analytic dipole field-gradient integrals.
 * @param[in] job Job descriptor (`gdft_job`) for an open-shell (UHF/UKS/ROHF) system.
 * @param[out] a_iso_mhz Output array of length `natm` for isotropic hyperfine couplings in MHz.
 * @param[out] a_dip_mhz Output array of length `9 * natm` for 3x3 traceless dipolar hyperfine tensors in MHz.
 * @param[out] a_princ_mhz Optional output array of length `3 * natm` for principal dipolar eigenvalues in MHz (may be NULL).
 * @return 0 on success, negative error code on failure.
 */
int gdft_epr_hyperfine_run(const gdft_job *job, double *a_iso_mhz, double *a_dip_mhz, double *a_princ_mhz);

/**
 * @brief Assemble a 1-electron complex spinor integral matrix in compiled C11 with OpenMP.
 *
 * Evaluates all shell pairs of a `libcint` 1e spinor integral (`int1e_ovlp_spinor`,
 * `int1e_spsp_spinor`, `int1e_nuc_spinor`, `int1e_spnucsp_spinor`, `int1e_r_spinor`,
 * `int1e_sprsp_spinor`, `int1e_p_spinor`, etc.) using per-thread `gdft_arena` scratch
 * and `libcint` cache buffers, writing split real and imaginary arrays in row-major
 * `(comp, n2c, n2c)` layout.
 * @param[in] cgto_fn Function pointer address of `CINTcgto_spinor` cast to `int64_t`.
 * @param[in] intor_fn Function pointer address of the `libcint` 1e spinor integral cast to `int64_t`.
 * @param[in] atm `libcint` atom table (`natm * 6` ints).
 * @param[in] natm Number of atoms (`> 0`).
 * @param[in] bas `libcint` basis shell table (`nbas * 8` ints).
 * @param[in] nbas Number of shells (`> 0`).
 * @param[in] env `libcint` environment double array (caller sets `env[4..6]` for `rinv` origins).
 * @param[in] comp Number of integral operator components (`>= 1`).
 * @param[in] nthreads OpenMP thread count (`<= 0` uses runtime default).
 * @param[out] out_re Real part output buffer of length `comp * n2c * n2c` in row-major `(comp, n2c, n2c)` order.
 * @param[out] out_im Imaginary part output buffer of length `comp * n2c * n2c` in row-major `(comp, n2c, n2c)` order.
 * @return 0 on success, negative error code on invalid arguments or allocation failure.
 */
int gdft_x2c_spinor_1e(int64_t cgto_fn, int64_t intor_fn, const int *atm, int natm,
    const int *bas, int nbas, const double *env, int comp, int nthreads,
    double *out_re, double *out_im);

#ifdef __cplusplus
}
#endif
