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
    double light_speed;   /**< Speed of light c in a.u. (<= 0 selects 137.03599967994). */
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

#ifdef __cplusplus
}
#endif
