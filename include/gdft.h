#pragma once
/* Unified public C interface for libgdft. */
#include <stddef.h>
#include <stdint.h>

#include "gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/* analysis.c */
/**
 * @brief Compute the matrix exponential @f$ \exp(K) @f$ of a real matrix via scaling and squaring.
 *
 * Uses a degree-13 Padé approximant @f$ R_{13}(B) = (V - U)^{-1}(V + U) @f$ on @f$ B = 2^{-s} K @f$ with @f$ \|B\|_1 \le 0.25 @f$, followed by @f$ s @f$ repeated squarings.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `sgesv`).
 * @param[in] n Matrix dimension.
 * @param[in] k_mat Input square matrix @f$ K @f$ (typically skew-symmetric orbital rotation generator), shape `(n, n)` row-major.
 * @param[out] out Output matrix exponential @f$ \exp(K) @f$, shape `(n, n)` row-major.
 * @return 0 on success, or non-zero if Padé linear solve (`sgesv`) fails.
 */
int gdft_skew_exp(const void * blas, int64_t n, const float * k_mat, float * out);
/**
 * @brief Perform one subspace projection and preconditioned Davidson update step.
 *
 * Projects the operator onto the current Krylov basis @f$ H_{\text{sub}} = B A B^\top @f$, diagonalizes @f$ H_{\text{sub}} @f$ for the lowest Ritz value/vector, computes the residual @f$ r = (A - \lambda_0 I) x_0 @f$, and applies the diagonal Jacobi-Davidson preconditioner @f$ \delta_i = -r_i / \max(|d_i - \lambda_0|, \text{precond\_flr}) @f$ orthogonalized against @p basis.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] k Current subspace dimension.
 * @param[in] dim Full vector dimension.
 * @param[in] basis Orthonormal subspace basis vectors as rows, shape `(k, dim)` row-major.
 * @param[in] prods Matrix-vector products @f$ A B^\top @f$ stored as rows, shape `(k, dim)` row-major.
 * @param[in] diag Diagonal elements of the operator @f$ A @f$, length `dim`.
 * @param[in] precond_flr Minimum denominator magnitude in the diagonal preconditioner.
 * @param[in] tol Convergence threshold on the residual norm @f$ \|r\|_2 @f$.
 * @param[out] out_curv Lowest Ritz eigenvalue @f$ \lambda_0 @f$.
 * @param[out] out_lowest Lowest Ritz vector @f$ x_0 @f$, length `dim`.
 * @param[out] out_cand Normalized preconditioned correction candidate vector orthogonal to @p basis, length `dim`.
 * @param[out] out_corr_norm Euclidean norm of the residual @f$ \|r\|_2 @f$.
 * @param[out] out_conv Convergence flag (`1` if @f$ \|r\|_2 \le \text{tol} @f$, else `0`).
 * @return 0 on success, or `1` if subspace diagonalization (`gdft_eigh`) fails.
 */
int gdft_dav_step(const void * blas, int64_t k, int64_t dim, const float * basis, const float * prods, const float * diag, float precond_flr, float tol, float * out_curv, float * out_lowest, float * out_cand, float * out_corr_norm, int * out_conv);
/**
 * @brief Perform one preconditioned conjugate-gradient (PCG) iteration.
 *
 * Computes step size @f$ \alpha = \rho / (\mathbf{d} \cdot \mathbf{p}) @f$, updates solution @f$ \mathbf{x} \mathrel{+}= \alpha \mathbf{d} @f$ and residual @f$ \mathbf{r} \mathrel{-}= \alpha \mathbf{p} @f$, evaluates @f$ \rho_{\text{next}} = \mathbf{r} \cdot (\mathbf{r} / \text{diag}) @f$, and forms the new search direction @f$ \mathbf{d}_{\text{out}} = \mathbf{r}/\text{diag} + (\rho_{\text{next}}/\rho)\mathbf{d} @f$.
 * @param[in] dim Vector dimension.
 * @param[in] dir_in Current conjugate search direction @f$ \mathbf{d} @f$, length `dim`.
 * @param[in] prod Matrix-vector product @f$ A \mathbf{d} @f$, length `dim`.
 * @param[in] diag Diagonal preconditioner entries, length `dim`.
 * @param[in] rho Previous preconditioned residual inner product @f$ \mathbf{r}_{\text{prev}}^\top M^{-1} \mathbf{r}_{\text{prev}} @f$.
 * @param[in] tgt_norm Residual Euclidean norm convergence tolerance.
 * @param[in,out] sol Solution vector updated in place, length `dim`.
 * @param[in,out] res Residual vector updated in place, length `dim`.
 * @param[out] dir_out Updated search direction, length `dim`.
 * @param[out] out_rho_next Updated preconditioned residual inner product @f$ \rho_{\text{next}} @f$.
 * @return 0 to continue, `2` if @f$ \|\mathbf{r}\|_2 \le \text{tgt\_norm} @f$ (converged), or `1` if curvature @f$ \mathbf{d} \cdot A\mathbf{d} \le 0 @f$.
 */
int gdft_cg_step(int64_t dim, const float * dir_in, const float * prod, const float * diag, float rho, float tgt_norm, float * sol, float * res, float * dir_out, float * out_rho_next);
/**
 * @brief Diagonalize the Fock matrix within an orbital subspace.
 *
 * Forms @f$ F_{\text{sub}} = C_{\text{blk}}^\top F C_{\text{blk}} @f$, symmetrizes and diagonalizes it via `gdft_eigh`, and rotates the subspace orbitals @f$ C_{\text{out}} = C_{\text{blk}} U @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions (rows of `blk`).
 * @param[in] m Subspace dimension (columns of `blk`).
 * @param[in] blk Input orbital subspace block, shape `(n, m)` row-major.
 * @param[in] fock AO Fock matrix in Hartree, shape `(n, n)` row-major symmetric.
 * @param[out] out_blk Canonicalized subspace orbitals, shape `(n, m)` row-major.
 * @param[out] out_evals Subspace orbital eigenvalues in Hartree, length `m`.
 * @return 0 on success, or `1` if eigensolver fails.
 */
int gdft_sub_diag(const void * blas, int64_t n, int64_t m, const float * blk, const float * fock, float * out_blk, float * out_evals);
/**
 * @brief Compute the molecular electric dipole moment vector in atomic units.
 *
 * Evaluates @f$ \mu_x = \sum_A Z_A R_{Ax} - \sum_{\mu\nu} D_{\mu\nu} \langle \mu | r_x | \nu \rangle @f$ in @f$ e \cdot a_0 @f$ for @f$ x \in \{0, 1, 2\} @f$.
 * @param[in] natom Number of atoms.
 * @param[in] nao Number of AO basis functions.
 * @param[in] zeff Effective nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] pos AO dipole integrals @f$ \langle \mu | r_x | \nu \rangle @f$ in bohr, shape `(3, nao, nao)` row-major.
 * @param[in] dens Total AO density matrix @f$ D_{\mu\nu} @f$, shape `(nao, nao)` row-major.
 * @param[out] out_dip Dipole moment vector @f$ (\mu_x, \mu_y, \mu_z) @f$ in atomic units (@f$ e\,a_0 @f$), length 3.
 */
void gdft_dip(int64_t natom, int64_t nao, const float * zeff, const float * xyz, const float * pos, const float * dens, float * out_dip);
/**
 * @brief Compute Mulliken atomic partial charges.
 *
 * Evaluates @f$ q_A = Z_A - \sum_{\mu \in A} (D S)_{\mu\mu} @f$ from the AO density and overlap matrices.
 * @param[in] natom Number of atoms.
 * @param[in] nao Number of AO basis functions.
 * @param[in] ao_atm Atom owner index for each AO function, length `nao`.
 * @param[in] zeff Effective nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] dens Total AO density matrix @f$ D_{\mu\nu} @f$, shape `(nao, nao)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S_{\mu\nu} @f$, shape `(nao, nao)` row-major.
 * @param[out] q_out Mulliken atomic partial charges in @f$ e @f$, length `natom`.
 */
void gdft_mull_q(int64_t natom, int64_t nao, const int64_t * ao_atm, const float * zeff, const float * dens, const float * ovlp, float * q_out);
/**
 * @brief Compute Löwdin symmetric-orthogonalized atomic partial charges.
 *
 * Forms @f$ S^{1/2} @f$ via eigendecomposition of @p ovlp and evaluates @f$ q_A = Z_A - \sum_{\mu \in A} (S^{1/2} D S^{1/2})_{\mu\mu} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] nao Number of AO basis functions.
 * @param[in] ao_atm Atom owner index for each AO function, length `nao`.
 * @param[in] zeff Effective nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] dens Total AO density matrix @f$ D @f$, shape `(nao, nao)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(nao, nao)` row-major.
 * @param[out] q_out Löwdin atomic partial charges in @f$ e @f$, length `natom`.
 * @return 0 on success, or `1` if overlap eigendecomposition fails.
 */
int gdft_lowdin_q(const void * blas, int64_t natom, int64_t nao, const int64_t * ao_atm, const float * zeff, const float * dens, const float * ovlp, float * q_out);
/**
 * @brief Compute Stockholder (Hirshfeld-like) atomic partial charges on a quadrature grid.
 *
 * Evaluates electron density @f$ \rho(\mathbf{r}_g) @f$ on the active AO subset, partitions it by exponential promolecular weights @f$ w_A(\mathbf{r}_g) \propto Z_A \exp(-\alpha_A |\mathbf{r}_g - \mathbf{R}_A|) @f$, normalizes total integrated electrons to @p elec_tgt, and returns @f$ q_A = Z_A - N_A @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] ngrid Number of quadrature grid points.
 * @param[in] nidx Number of active AO basis functions in this block.
 * @param[in] nao Total number of AO basis functions.
 * @param[in] idx Global AO indices of the active functions, length `nidx`.
 * @param[in] vals Active AO values on the grid, shape `(nidx, ngrid)` row-major.
 * @param[in] grid_points Grid coordinates in bohr, shape `(ngrid, 3)` row-major.
 * @param[in] grid_wts Quadrature integration weights, length `ngrid`.
 * @param[in] dens Total AO density matrix, shape `(nao, nao)` row-major.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] zeff Effective nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] decays Per-atom radial decay exponents @f$ \alpha_A @f$ in bohr@f$^{-1}@f$, length `natom`.
 * @param[in] wt_flr Minimum promolecular denominator floor to avoid division by zero.
 * @param[in] elec_tgt Target total electron count for grid-integration normalization.
 * @param[out] q_out Stockholder atomic partial charges in @f$ e @f$, length `natom`.
 */
void gdft_stock_q(const void * blas, int64_t natom, int64_t ngrid, int64_t nidx, int64_t nao, const int64_t * idx, const float * vals, const float * grid_points, const float * grid_wts, const float * dens, const float * xyz, const float * zeff, const float * decays, float wt_flr, float elec_tgt, float * q_out);
/**
 * @brief Fit CHELPG electrostatic-potential-derived atomic charges with total-charge constraint.
 *
 * Solves the constrained least-squares system @f$ \begin{bmatrix} A^\top A & \mathbf{1} \\ \mathbf{1}^\top & 0 \end{bmatrix} \begin{bmatrix} \mathbf{q} \\ \lambda \end{bmatrix} = \begin{bmatrix} A^\top \mathbf{V} \\ Q_{\text{tot}} \end{bmatrix} @f$ where @f$ A_{p, A} = 1 / |\mathbf{r}_p - \mathbf{R}_A| @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] npts Number of ESP grid points.
 * @param[in] inv_dist Matrix of inverse distances @f$ 1/r_{pA} @f$ in bohr@f$^{-1}@f$, shape `(npts, natom)` row-major.
 * @param[in] tgt_pot Reference quantum electrostatic potential at grid points in Hartree/@f$e@f$, length `npts`.
 * @param[in] tot_chg Total molecular charge constraint @f$ Q_{\text{tot}} @f$ in @f$ e @f$.
 * @param[out] q_out Fitted CHELPG atomic charges in @f$ e @f$, length `natom`.
 * @return 0 on success, or `1` if the linear system solve (`gdft_solve`) fails.
 */
int gdft_chelpg(const void * blas, int64_t natom, int64_t npts, const float * inv_dist, const float * tgt_pot, float tot_chg, float * q_out);
/**
 * @brief Construct an orthonormal basis for the rigid-body translation and rotation modes.
 *
 * Builds mass-weighted translation and rotation vectors around the center of mass, diagonalizes their @f$ 6 \times 6 @f$ Gram matrix, and retains modes with eigenvalue exceeding @p rank_tol.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] masses Atomic masses in Daltons, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] rank_tol Eigenvalue threshold for retaining independent rigid-body modes (e.g. 5 for linear, 6 for nonlinear).
 * @param[out] out_basis Orthonormal mass-weighted rigid-body mode vectors as rows, shape `(6, 3 * natom)` (first `out_rank` rows populated).
 * @param[out] out_rank Number of linearly independent rigid-body modes found.
 * @return 0 on success, or `1` if Gram matrix eigendecomposition fails.
 */
int gdft_rigid_modes(const void * blas, int64_t natom, const float * masses, const float * xyz, float rank_tol, float * out_basis, int64_t * out_rank);
/**
 * @brief Perform harmonic vibrational frequency analysis from the Cartesian Hessian.
 *
 * Mass-weights the Hessian @f$ H_{ij} / \sqrt{m_i m_j} @f$, projects out the rigid-body modes via @f$ P = I - R^\top R @f$, diagonalizes in the @f$ 3N - r @f$ internal space, converts eigenvalues to wavenumbers @f$ \tilde{\nu}_m = \operatorname{sgn}(\lambda_m)\sqrt{|\lambda_m|}\,\text{wnum\_fac} @f$, and optionally computes normal modes and IR intensities.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] masses Atomic masses in Daltons, length `natom`.
 * @param[in] hess Cartesian nuclear Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)` row-major.
 * @param[in] rigid Orthonormal rigid-body mode basis from `gdft_rigid_modes`, shape `(rigid_rank, 3 * natom)`.
 * @param[in] rigid_rank Number of rigid-body modes (rows of `rigid`).
 * @param[in] dip_derivs Optional dipole derivatives @f$ \partial \boldsymbol{\mu} / \partial X @f$ in atomic units, shape `(3 * natom, 3)` row-major, or `NULL`.
 * @param[in] wnum_fac Conversion factor from @f$ \sqrt{E_h / (\text{Da}\,a_0^2)} @f$ to cm@f$^{-1}@f$.
 * @param[in] wnum_e_val Conversion factor from cm@f$^{-1}@f$ to Hartree.
 * @param[in] ir_fac Conversion factor from squared mass-weighted dipole derivatives to IR intensity (km/mol).
 * @param[out] out_wnums Harmonic vibrational wavenumbers in cm@f$^{-1}@f$ (negative for imaginary modes), length `3 * natom - rigid_rank`.
 * @param[out] out_modes Optional unweighted Cartesian normal modes as rows, shape `(3 * natom - rigid_rank, 3 * natom)`, or `NULL`.
 * @param[out] out_zpe Zero-point vibrational energy @f$ \tfrac{1}{2}\sum_{\tilde{\nu}>0} h c \tilde{\nu} @f$ in Hartree.
 * @param[out] out_ir Optional IR intensities in km/mol, length `3 * natom - rigid_rank`, or `NULL`.
 * @return 0 on success, or `1` if eigendecomposition fails.
 */
int gdft_harmonic(const void * blas, int64_t natom, const float * masses, const float * hess, const float * rigid, int64_t rigid_rank, const float * dip_derivs, float wnum_fac, float wnum_e_val, float ir_fac, float * out_wnums, float * out_modes, float * out_zpe, float * out_ir);
/**
 * @brief Compute rigid-rotor rotational thermal energy and entropy contributions.
 *
 * Diagonalizes the molecular inertia tensor in SI units, detects linear vs nonlinear geometry using @p lin_tol, and evaluates @f$ E_{\text{rot}} @f$ and @f$ S_{\text{rot}} @f$ in Hartree and Hartree/K.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] masses Atomic masses in Daltons, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] temperature Temperature in Kelvin.
 * @param[in] symmetry_num Rotational symmetry number @f$ \sigma @f$.
 * @param[in] lin_tol Principal moment of inertia threshold (kg@f$\cdot@f$m@f$^2@f$) below which a molecule is treated as linear.
 * @param[out] out_e Rotational thermal energy in Hartree.
 * @param[out] out_ent Rotational entropy @f$ S_{\text{rot}} @f$ in Hartree/K.
 * @return 0 on success, or `1` if inertia tensor diagonalization fails.
 */
int gdft_rot_terms(const void * blas, int64_t natom, const float * masses, const float * xyz, double temperature, int64_t symmetry_num, double lin_tol, double * out_e, double * out_ent);
/**
 * @brief Compute harmonic vibrational thermal energy and quasi-RRHO entropy.
 *
 * Sums zero-point + thermal vibrational energy @f$ \sum_m h\nu_m (\tfrac{1}{2} + (e^{h\nu_m/k_B T} - 1)^{-1}) @f$ and Grimme quasi-RRHO damped entropy for modes with @f$ \tilde{\nu}_m > 1\,\text{cm}^{-1} @f$.
 * @param[in] nmodes Number of vibrational modes.
 * @param[in] wnums Harmonic wavenumbers in cm@f$^{-1}@f$, length `nmodes`.
 * @param[in] temperature Temperature in Kelvin.
 * @param[in] quasi_rrho_cut Grimme quasi-RRHO crossover frequency in cm@f$^{-1}@f$ (0 to use pure RRHO).
 * @param[in] wnum_e_val Conversion factor from cm@f$^{-1}@f$ to Hartree.
 * @param[in] hz_per_eh Conversion factor from Hartree to Hz.
 * @param[out] out_e Total vibrational energy (ZPE + thermal) in Hartree.
 * @param[out] out_ent Vibrational entropy in Hartree/K.
 */
void gdft_vib_terms(int64_t nmodes, const float * wnums, double temperature, double quasi_rrho_cut, double wnum_e_val, double hz_per_eh, double * out_e, double * out_ent);
/**
 * @brief Transform a 3-component AO operator into the occupied-virtual MO basis.
 *
 * Computes @f$ O^{\text{MO}}_{a} = C_{\text{occ}}^\top O^{\text{AO}}_{a} C_{\text{virt}} @f$ for each Cartesian component @f$ a \in \{0, 1, 2\} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nao Number of AO basis functions.
 * @param[in] nocc Number of occupied MOs.
 * @param[in] nvirt Number of virtual MOs.
 * @param[in] occ Occupied MO coefficients, shape `(nao, nocc)` row-major.
 * @param[in] virt Virtual MO coefficients, shape `(nao, nvirt)` row-major.
 * @param[in] op_ao 3-component AO operator matrices, shape `(3, nao, nao)` row-major.
 * @param[out] out_ov Transformed occupied-virtual MO blocks, shape `(3, nocc, nvirt)` row-major.
 */
void gdft_ana_mov3(const void * blas, int64_t nao, int64_t nocc, int64_t nvirt, const float * occ, const float * virt, const float * op_ao, float * out_ov);
/**
 * @brief Compute isotropic average and anisotropy invariants of a 3x3 property tensor.
 *
 * Symmetrizes @p tensor, computes @f$ \sigma_{\text{iso}} = \tfrac{1}{3}\operatorname{Tr}(\sigma_{\text{sym}}) @f$, diagonalizes @f$ \sigma_{\text{sym}} @f$, and computes either shielding anisotropy @f$ \lambda_2 - \tfrac{1}{2}(\lambda_0 + \lambda_1) @f$ (`is_shielding != 0`) or von Mises anisotropy (`is_shielding == 0`).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in,out] tensor 3x3 tensor (row-major); overwritten with its symmetric part when `is_shielding == 0`.
 * @param[out] out_iso Isotropic scalar invariant @f$ \tfrac{1}{3}\operatorname{Tr}(T) @f$.
 * @param[out] out_aniso Anisotropy invariant.
 * @param[in] is_shielding Non-zero for NMR shielding anisotropy convention; 0 for general tensor anisotropy.
 * @return 0 on success, or `1` if 3x3 eigendecomposition fails.
 */
int gdft_tensor_inv(const void * blas, float * tensor, float * out_iso, float * out_aniso, int is_shielding);
/**
 * @brief Perform one batched 3-axis preconditioned conjugate-gradient step for magnetic response.
 *
 * Advances three independent PCG linear systems simultaneously (Cartesian axes @f$ x, y, z @f$) using diagonal preconditioner @p precond and denominator floor @p denom_flr.
 * @param[in] dim Vector dimension per Cartesian axis.
 * @param[in] precond Diagonal preconditioner inverse entries, length `dim`.
 * @param[in] mat_dir Matrix-vector products @f$ A \mathbf{d}_a @f$ for @f$ a=0,1,2 @f$, shape `(3, dim)` row-major.
 * @param[in] denom_flr Minimum magnitude guard for CG denominators.
 * @param[in,out] solution Solution vectors updated in place, shape `(3, dim)` row-major.
 * @param[in,out] residual Residual vectors updated in place, shape `(3, dim)` row-major.
 * @param[in,out] direction Conjugate search directions updated in place, shape `(3, dim)` row-major.
 * @param[in,out] gamma Preconditioned residual inner products @f$ \mathbf{r}_a^\top M^{-1} \mathbf{r}_a @f$, length 3.
 */
void gdft_bpcg_step(int64_t dim, const float * precond, const float * mat_dir, float denom_flr, float * solution, float * residual, float * direction, float * gamma);
/**
 * @brief Accumulate the GIAO magnetic-field first-order density matrix in the AO basis.
 *
 * Evaluates @f$ D^B_a \mathrel{+}= \text{fac} \cdot (C_{\text{occ}} U_a C_{\text{virt}}^\top - C_{\text{virt}} U_a^\top C_{\text{occ}}^\top - \tfrac{1}{2} C_{\text{occ}} S^B_{a,\text{oo}} C_{\text{occ}}^\top) @f$ for each field axis @f$ a \in \{0, 1, 2\} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nao Number of AO basis functions.
 * @param[in] nocc Number of occupied MOs.
 * @param[in] nvirt Number of virtual MOs.
 * @param[in] fac Spin/occupation prefactor (e.g. `2.0f` for RHF/RKS).
 * @param[in] occ Occupied MO coefficients, shape `(nao, nocc)` row-major.
 * @param[in] virt Virtual MO coefficients, shape `(nao, nvirt)` row-major.
 * @param[in] ovlp_mag First-order magnetic overlap derivatives @f$ S^B_a @f$, shape `(3, nao, nao)` row-major.
 * @param[in] amp CPHF magnetic response amplitudes @f$ U_a @f$, shape `(3, nocc, nvirt)` row-major.
 * @param[in,out] out_dens_mag First-order magnetic density matrices accumulated in place, shape `(3, nao, nao)` row-major.
 */
void gdft_nmr_dm(const void * blas, int64_t nao, int64_t nocc, int64_t nvirt, float fac, const float * occ, const float * virt, const float * ovlp_mag, const float * amp, float * out_dens_mag);
/**
 * @brief Contract diamagnetic and paramagnetic NMR shielding integrals with AO densities.
 *
 * Computes @f$ \sigma_{ab} = \text{ppm} \cdot \left(\sum_{\mu\nu} h^{\text{dia}}_{ab,\mu\nu} D_{\mu\nu} - \tfrac{1}{2} \sum_{\mu\nu} h^{\text{para}}_{a,\mu\nu} D^B_{b,\nu\mu}\right) @f$ in ppm.
 * @param[in] nao Number of AO basis functions.
 * @param[in] ppm Conversion factor from atomic units to parts per million (10@f$^6@f$).
 * @param[in] dia_int Diamagnetic shielding integrals, shape `(3, 3, nao, nao)` row-major.
 * @param[in] tot_dens Ground-state total AO density matrix @f$ D_{\mu\nu} @f$, shape `(nao, nao)` row-major.
 * @param[in] para_int Paramagnetic shielding integrals, shape `(3, nao, nao)` row-major.
 * @param[in] dens_mag First-order magnetic density matrices @f$ D^B_b @f$, shape `(3, nao, nao)` row-major.
 * @param[out] out_tensor Nuclear magnetic shielding tensor @f$ \sigma_{ab} @f$ in ppm, shape `(3, 3)` row-major.
 */
void gdft_nmr_contract(int64_t nao, float ppm, const float * dia_int, const float * tot_dens, const float * para_int, const float * dens_mag, float * out_tensor);

/* basis.c */
/**
 * @brief Allocate and initialize a compiled GTO basis evaluation plan.
 *
 * Stores a copy of the caller-owned `gdft_basis` descriptor, precomputes derivative component counts up to @p order, and allocates scratch index arrays for shell and function screening.
 * @param[in] record Pointer to a populated `gdft_basis` struct whose backing arrays outlive the plan.
 * @param[in] order Maximum Cartesian derivative order in `[0, 7]`.
 * @param[in] comp0 Lowest derivative component index consumed by the caller (clamped to `>= 0`).
 * @return Newly allocated `gdft_basis_plan` handle, or `NULL` if `order` is out of range or allocation fails.
 */
void * gdft_bas_new(const void * record, int order, int comp0);
/**
 * @brief Free a basis evaluation plan allocated by `gdft_bas_new`.
 *
 * Releases the internal screening arrays and the plan struct itself; safe to call with `NULL`.
 * @param[in,out] plan Pointer to the `gdft_basis_plan` to destroy (or `NULL`).
 */
void gdft_bas_free(void * plan);
/**
 * @brief Screen GTO shells against a grid-point block bounding sphere.
 *
 * Computes the centroid and radius @f$ R @f$ of @p points and retains shells satisfying @f$ \alpha_{\min} \max(0, \|\mathbf{r}_s - \mathbf{c}\| - R)^2 \le \text{exp\_cut} @f$, populating the plan's active shell/function lists and widest-atom count.
 * @param[in,out] plan Basis evaluation plan updated with the active shell/function lists.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points in the block.
 * @return Number of active AO basis functions (`nactive`) surviving screening.
 */
int64_t gdft_bas_scr(void * plan, const float * points, int64_t npoint);
/**
 * @brief Return the active shell index array from the last screening pass.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Borrowed pointer to the array of `nact_sh` active shell indices.
 */
const int64_t * gdft_bas_sh(const void * plan);
/**
 * @brief Return the active global AO function index array from the last screening pass.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Borrowed pointer to the array of `nactive` global AO indices.
 */
const int64_t * gdft_bas_fn(const void * plan);
/**
 * @brief Return the maximum number of active AO functions on any single atom.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Maximum active function count on a single atom from the last `gdft_bas_scr` call.
 */
int64_t gdft_bas_maxatm(const void * plan);
/**
 * @brief Evaluate active GTO basis functions and Cartesian derivatives on a grid-point block.
 *
 * Computes @f$ \phi_\mu(\mathbf{r}_p) @f$ and its Cartesian derivatives up to the plan's order for all active functions from `gdft_bas_scr` across @p npoint points in parallel.
 * @param[in] plan Screened `gdft_basis_plan` handle.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width (clamped to `[1, 256]`).
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Output tensor of shape `(ncomponent, nactive, npoint)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_bas_eval(void * plan, const float * points, int64_t npoint, int64_t width, int nthreads, float * out);
/**
 * @brief Evaluate basis derivatives on the fly and project against XC grid densities/gradients.
 *
 * Fuses GTO evaluation with grid contraction to accumulate first- or second-derivative XC nuclear gradient/Hessian contributions without materializing the full basis tensor.
 * @param[in] plan Screened `gdft_basis_plan` handle.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width (clamped to `[1, 256]`).
 * @param[in] splits Component-to-axis/pair mapping table indexed by derivative component.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] gradient Orbital-grid first-derivative target array of shape `(nspin, nactive, npoint)`.
 * @param[in] hessian Optional orbital-grid second-derivative target array of shape `(nspin, nactive, npoint)`, or `NULL`.
 * @param[in] weights Grid GGA gradient weights of shape `(nspin, 3, npoint)`.
 * @param[in] axis_targets Optional axis-resolved target array of shape `(nspin, 3, nactive, npoint)`, or `NULL`.
 * @param[in] second Non-zero to accumulate 6 symmetric second-derivative rows; 0 for 3 first-derivative rows.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Reduced projection output of shape `(3, nactive)` if `second == 0`, or `(6, nactive)` otherwise.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_bas_proj(void * plan, const float * points, int64_t npoint, int64_t width, const int64_t * splits, int nspin, const float * gradient, const float * hessian, const float * weights, const float * axis_targets, int second, int nthreads, float * out);

/* chem.c */
/**
 * @brief Compute center of mass, principal moments of inertia, and principal axes.
 *
 * Forms the mass-weighted inertia tensor @f$ I_{\alpha\beta} = \sum_A m_A (|\Delta \mathbf{r}_A|^2 \delta_{\alpha\beta} - \Delta r_{A\alpha} \Delta r_{A\beta}) @f$ and diagonalizes it via `gdft_eigh`.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] masses Optional atomic weights/masses of length `natom`, or `NULL` for unit weights.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[out] ctr_out Center of mass (or geometric centroid if `masses == NULL`), length 3.
 * @param[out] evals_out Principal moments of inertia in ascending order, length 3.
 * @param[out] axes_out Principal axis eigenvectors as rows, shape `(3, 3)` row-major.
 * @return 0 on success, `-1` on invalid arguments, or non-zero LAPACK error code.
 */
int gdft_chem_iaxes(int64_t natom, const float * xyz, const float * masses, const void * blas, float * ctr_out, float * evals_out, float * axes_out);
/**
 * @brief Generate candidate symmetry rotation/reflection axes from molecular geometry.
 *
 * Collects normalized radial atom vectors, pairwise cross products, and principal inertia axes, deduplicating antiparallel/collinear directions within @p degenerate_len.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] blas Optional `gdft_blas` dispatch table to include principal inertia axes, or `NULL`.
 * @param[in] degenerate_len Minimum vector norm / cross-product tolerance for non-degeneracy.
 * @param[in] max_axes Maximum capacity of `axes_out` (number of 3-vectors).
 * @param[out] axes_out Unique unit candidate axes, shape `(max_axes, 3)` row-major.
 * @param[out] naxes_out Number of unique candidate axes written.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_caxes(int64_t natom, const float * xyz, const void * blas, float degenerate_len, int64_t max_axes, float * axes_out, int64_t * naxes_out);
/**
 * @brief Verify whether a 3x3 orthogonal transformation is a molecular symmetry operation.
 *
 * Applies @p rot to @p xyz, greedily matches each transformed atom to the nearest same-element atom within @p tol, and optionally computes the RMSD.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] nums Atomic numbers, length `natom`.
 * @param[in] rot 3x3 Cartesian transformation matrix, row-major.
 * @param[in] tol Maximum allowed atomic position mismatch in bohr.
 * @param[out] permutation_out Atom mapping permutation array, length `natom`.
 * @param[out] rmsd_out Optional root-mean-square deviation in bohr, or `NULL`.
 * @return 0 if valid symmetry operation, `1` if any atom fails to match within `tol`, or `-1` on invalid arguments.
 */
int gdft_chem_mop(int64_t natom, const float * xyz, const int64_t * nums, const float * rot, float tol, int64_t * permutation_out, float * rmsd_out);
/**
 * @brief Apply an affine Cartesian transformation @f$ \mathbf{r}' = R \mathbf{r} + \mathbf{s} @f$ to atomic coordinates.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Input coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] rot 3x3 rotation/reflection matrix @f$ R @f$, row-major.
 * @param[in] sh Optional 3-vector translation shift @f$ \mathbf{s} @f$ in bohr, or `NULL` for zero shift.
 * @param[out] out Transformed coordinates in bohr, shape `(natom, 3)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_xform(int64_t natom, const float * xyz, const float * rot, const float * sh, float * out);
/**
 * @brief Build symmetry equivalence map for 3N Cartesian displacement coordinates.
 *
 * Partitions the @f$ 3N @f$ Cartesian degrees of freedom into symmetry orbits under @p nops point-group operations, returning orbit representatives, slots, signs, and generating operations.
 * @param[in] natom Number of atoms.
 * @param[in] nops Number of point-group symmetry operations.
 * @param[in] permutations Atom permutation table for each operation, shape `(nops, natom)` row-major.
 * @param[in] rots 3x3 Cartesian matrices for each operation, shape `(nops, 3, 3)` row-major.
 * @param[out] rep_out Unique representative coordinate indices, length at most `3 * natom`.
 * @param[out] nrep_out Number of unique displacement orbits.
 * @param[out] slot_out Orbit index in `[0, nrep_out)` for each coordinate, length `3 * natom`.
 * @param[out] sign_out Relative sign/scale factor mapping each coordinate to its orbit representative, length `3 * natom`.
 * @param[out] op_out Operation index mapping each coordinate to its representative, length `3 * natom`.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_dmap(int64_t natom, int64_t nops, const int64_t * permutations, const float * rots, int64_t * rep_out, int64_t * nrep_out, int64_t * slot_out, float * sign_out, int64_t * op_out);
/**
 * @brief Build symmetry equivalence map for the upper triangle of a 3N x 3N Hessian.
 *
 * Groups the @f$ 3N(3N+1)/2 @f$ upper-triangular Cartesian Hessian entries into symmetry-unique orbits under @p nops point-group operations.
 * @param[in] natom Number of atoms.
 * @param[in] nops Number of point-group symmetry operations.
 * @param[in] permutations Atom permutation table, shape `(nops, natom)` row-major.
 * @param[in] rots 3x3 Cartesian matrices, shape `(nops, 3, 3)` row-major.
 * @param[out] label_out Orbit label for each upper-triangular pair, length `3 * natom * (3 * natom + 1) / 2`.
 * @param[out] sign_out Relative sign/scale factor for each pair, length `3 * natom * (3 * natom + 1) / 2`.
 * @param[out] rep_out Representative pair index for each orbit.
 * @param[out] nrep_out Number of unique Hessian pair orbits.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pmap(int64_t natom, int64_t nops, const int64_t * permutations, const float * rots, int64_t * label_out, float * sign_out, int64_t * rep_out, int64_t * nrep_out);
/**
 * @brief Reduce a symmetric matrix to symmetry-unique orbit averages.
 *
 * Averages upper-triangular entries of @p mat belonging to each orbit @p label with weights @p sign.
 * @param[in] cnt Matrix dimension (`3 * natom`).
 * @param[in] nrep Number of unique orbits.
 * @param[in] label Orbit labels for upper-triangular entries from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] sign Sign factors for upper-triangular entries, length `cnt * (cnt + 1) / 2`.
 * @param[in] mat Symmetric matrix, shape `(cnt, cnt)` row-major.
 * @param[out] unique_out Orbit-averaged unique values, length `nrep`.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pred(int64_t cnt, int64_t nrep, const int64_t * label, const float * sign, const float * mat, float * unique_out);
/**
 * @brief Expand symmetry-unique orbit values into a full symmetric matrix.
 *
 * Reconstructs @f$ M_{rc} = M_{cr} = \text{sign}_p \cdot \text{unique}[\text{label}_p] @f$ for all upper-triangular pairs @f$ p = (r, c) @f$.
 * @param[in] cnt Matrix dimension (`3 * natom`).
 * @param[in] label Orbit labels from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] sign Sign factors from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] unique Unique orbit values, length `nrep`.
 * @param[out] mat_out Reconstructed full symmetric matrix, shape `(cnt, cnt)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pexp(int64_t cnt, const int64_t * label, const float * sign, const float * unique, float * mat_out);
/**
 * @brief Construct a Lindh-style model internal-coordinate Cartesian Hessian.
 *
 * Builds exponential bond-damping weights @f$ \rho_{ij} = \exp(\alpha_{r_i r_j}(R_{\text{ref}}^2 - r_{ij}^2)) @f$ and accumulates bond-stretch, angle-bend, and torsion force-constant projections into @p hess_out.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] stretch_constant Bond-stretch force constant in atomic units.
 * @param[in] bend_constant Angle-bend force constant in atomic units.
 * @param[in] tor_constant Torsion force constant in atomic units.
 * @param[in] expn 3x3 row-pair exponential decay table @f$ \alpha @f$ in bohr@f$^{-2}@f$.
 * @param[in] ref_dists 3x3 row-pair reference bond lengths in bohr.
 * @param[in] term_tol Neighbor/term damping cutoff threshold.
 * @param[in] bend_min_sine Minimum @f$ \sin\theta @f$ threshold for bend terms.
 * @param[in] tor_min_sine Minimum @f$ \sin\theta @f$ threshold for torsion terms.
 * @param[out] hess_out Model Cartesian Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_mhess(int64_t natom, const int64_t * nums, const float * xyz, float stretch_constant, float bend_constant, float tor_constant, const float * expn, const float * ref_dists, float term_tol, float bend_min_sine, float tor_min_sine, float * hess_out);
/**
 * @brief Evaluate the error function @f$ \operatorname{erf}(x) @f$ elementwise in single precision.
 * @param[in] vals Input values, length `cnt`.
 * @param[in] cnt Number of elements.
 * @param[out] out Output values @f$ \operatorname{erf}(\text{vals}[i]) @f$, length `cnt`.
 */
void gdft_erf(const float * vals, int64_t cnt, float * out);
/**
 * @brief Compute geometric counterpoise (gCP) basis-set superposition correction energy and gradient.
 *
 * Evaluates pairwise Slater-overlap-based repulsion @f$ E_{\text{gCP}} = \sigma \sum_{i \neq j} e_i^{\text{miss}} \exp(-\alpha R_{ij}^\beta) / \sqrt{S_{ij} n_j^{\text{virt}}} @f$ and its nuclear gradient.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers (1-based), length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] slater Per-element Slater exponents indexed by `Z - 1`.
 * @param[in] incompleteness Per-element atomic basis-set incompleteness parameters @f$ e_i^{\text{miss}} @f$.
 * @param[in] virt_cnts Per-element virtual orbital counts @f$ n_j^{\text{virt}} @f$.
 * @param[in] sigma Global gCP scaling factor @f$ \sigma @f$.
 * @param[in] alpha Exponential distance damping parameter @f$ \alpha @f$.
 * @param[in] beta Exponential distance power @f$ \beta @f$.
 * @param[in] eta Slater exponent scaling factor @f$ \eta @f$.
 * @param[in] cut Pairwise distance cutoff in bohr.
 * @param[in] tol Numerical tolerance for small-exponent Slater overlap evaluation.
 * @param[out] e_out gCP correction energy in Hartree.
 * @param[out] grad gCP nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return 0 on success.
 */
int gdft_gcp_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * slater, const float * incompleteness, const float * virt_cnts, float sigma, float alpha, float beta, float eta, float cut, float tol, double * e_out, float * grad);
/**
 * @brief Compute short-range basis (SRB) correction energy and nuclear gradient.
 *
 * Evaluates @f$ E_{\text{SRB}} = -s \sum_{i < j} (Z_i Z_j)^{3/2} \exp(-\gamma (R_i + R_j)^{3/4} R_{ij}) @f$ and its nuclear gradient.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers (1-based), length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] radii Per-element atomic radii in bohr indexed by `Z - 1`.
 * @param[in] scale Global SRB energy scaling factor @f$ s @f$.
 * @param[in] gamma SRB exponential decay constant @f$ \gamma @f$.
 * @param[in] cut Pairwise distance cutoff in bohr.
 * @param[out] e_out SRB correction energy in Hartree.
 * @param[out] grad SRB nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return 0 on success.
 */
int gdft_srb_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * radii, float scale, float gamma, float cut, double * e_out, float * grad);
/**
 * @brief Compute Axilrod-Teller-Muto (ATM) three-body dispersion energy, gradient, and CN derivative.
 *
 * Evaluates the damped ATM triple-dipole dispersion sum over unique atom triples @f$ (i, j, k) @f$ with Becke-Johnson/rational damping and accumulates Cartesian gradients and coordination-number derivatives @p dcn.
 * @param[in] n Number of atoms.
 * @param[in] x Nuclear coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] distances Pairwise internuclear distances in bohr, shape `(n, n)` row-major.
 * @param[in] c6 Pairwise @f$ C_6 @f$ dispersion coefficients in Hartree@f$\cdot@f$bohr@f$^6@f$, shape `(n, n)` row-major.
 * @param[in] slope Derivatives @f$ \partial C_{6, ij} / \partial \text{CN}_i @f$, shape `(n, n)` row-major.
 * @param[in] radii Cutoff radii @f$ R_{0, ij} @f$ in bohr, shape `(n, n)` row-major.
 * @param[in] scale Global three-body scaling factor @f$ s_9 @f$.
 * @param[in] radius_scale Damping radius scaling factor @f$ a_1 @f$ / @f$ R_0 @f$ multiplier.
 * @param[in] alpha Steepness exponent @f$ \alpha @f$ in the rational damping function.
 * @param[in] nthreads Number of worker threads.
 * @param[out] e Three-body dispersion energy in Hartree.
 * @param[out] grad Three-body dispersion nuclear gradient in Hartree/bohr, shape `(n, 3)` row-major.
 * @param[out] dcn Energy derivative with respect to atomic coordination numbers @f$ \partial E_9 / \partial \text{CN}_i @f$, length `n`.
 * @return 0 on success.
 */
int gdft_3body(int64_t n, const float * x, const float * distances, const float * c6, const float * slope, const float * radii, float scale, float radius_scale, float alpha, int nthreads, float * e, float * grad, float * dcn);

/* excited.c */
/**
 * @brief Orthonormalize candidate Davidson trial vectors against an existing basis.
 *
 * Normalizes @p dirs, projects out @p basis twice (classical Gram-Schmidt reorthogonalization), diagonalizes the residual Gram matrix, and keeps linear-independent vectors with eigenvalue @f$ > \text{tol}^2 @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] m Number of candidate vectors.
 * @param[in] k Number of existing orthonormal basis vectors.
 * @param[in] dim Vector dimension.
 * @param[in] nthreads Thread count parameter.
 * @param[in] tol Norm/singularity threshold; modes with Gram eigenvalue @f$ \le \text{tol}^2 @f$ are dropped.
 * @param[in] dirs Candidate vectors as rows, shape `(m, dim)` row-major.
 * @param[in] basis Existing orthonormal basis vectors as rows, shape `(k, dim)` row-major.
 * @param[out] out Surviving orthonormalized vectors as rows, shape `(out_cnt, dim)` row-major.
 * @param[out] out_cnt Number of linearly independent vectors written to `out`.
 * @return 0 on success, or `1` if Gram matrix eigendecomposition fails.
 */
int gdft_dav_orth(const void * blas, int64_t m, int64_t k, int64_t dim, int nthreads, float tol, const float * dirs, const float * basis, float * out, int64_t * out_cnt);
/**
 * @brief Solve the Tamm-Dancoff (Hermitian) Davidson subspace problem and form residuals.
 *
 * Projects @f$ H_{\text{sub}} = B (A B^\top) @f$, diagonalizes for the lowest @p blk Ritz pairs @f$ (\omega_k, X_k) @f$, and computes residuals @f$ R_k = A X_k - \omega_k X_k @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] size Current Davidson subspace dimension.
 * @param[in] dim Full excitation vector dimension.
 * @param[in] blk Number of lowest excited states requested.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] basis Subspace basis vectors as rows, shape `(size, dim)`.
 * @param[in] image Matrix-vector products @f$ A B^\top @f$ as rows, shape `(size, dim)`.
 * @param[out] energies Lowest @p blk Ritz excitation energies in Hartree, length `blk`.
 * @param[out] coeff Ritz expansion coefficients, shape `(size, blk)` row-major.
 * @param[out] vecs Reconstructed Ritz vectors @f$ X_k @f$, shape `(blk, dim)` row-major.
 * @param[out] res Residual vectors @f$ R_k = A X_k - \omega_k X_k @f$, shape `(blk, dim)` row-major.
 * @return 0 on success, or `1` if subspace diagonalization fails.
 */
int gdft_dav_tda(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * image, float * energies, float * coeff, float * vecs, float * res);
/**
 * @brief Apply diagonal orbital-energy-gap preconditioner to pending Davidson residuals.
 *
 * Computes @f$ \delta_{k, j} = r_{k, j} / (\Delta \varepsilon_j - \omega_k) @f$ (clamping denominator magnitude to @p flr_val) for pending states; handles both TDA (`paired == 0`) and RPA (`paired != 0`) residual pairs.
 * @param[in] blk Number of target states.
 * @param[in] dim Excitation vector dimension.
 * @param[in] paired Non-zero for paired @f$ (X, Y) @f$ RPA residuals (`res0`, `res1`); 0 for TDA (`res0` only).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] flr_val Minimum denominator magnitude floor in Hartree.
 * @param[in] energies Current Ritz excitation energies @f$ \omega_k @f$ in Hartree, length `blk`.
 * @param[in] pending Per-state flag (`1` if not yet converged, else `0`), length `blk`.
 * @param[in] gaps Orbital energy differences @f$ \varepsilon_a - \varepsilon_i @f$ in Hartree, length `dim`.
 * @param[in] res0 Primary residual vectors (`R` for TDA, `R_+` for RPA), shape `(blk, dim)`.
 * @param[in] res1 Secondary residual vectors (`R_-` for RPA), shape `(blk, dim)` (unused if `paired == 0`).
 * @param[out] out Preconditioned correction vectors, shape `(out_cnt, dim)` row-major.
 * @param[out] out_cnt Number of correction vectors written (`p_cnt` for TDA, `2 * p_cnt` for RPA).
 * @return 0 on success.
 */
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, float flr_val, const float * energies, const int8_t * pending, const float * gaps, const float * res0, const float * res1, float * out, int64_t * out_cnt);
/**
 * @brief Solve the non-Hermitian Casida TDDFT/RPA Davidson subspace problem.
 *
 * Forms the reduced @f$ (A+B) @f$ and @f$ (A-B) @f$ matrices, Cholesky/eigen-factorizes @f$ (A-B) = L L^\top @f$, diagonalizes @f$ L^\top (A+B) L @f$ for positive excitation energies @f$ \omega_k @f$, and reconstructs @f$ X+Y @f$, @f$ X-Y @f$, and residuals.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] size Current subspace dimension.
 * @param[in] dim Excitation vector dimension.
 * @param[in] blk Number of lowest excited states requested.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] basis Subspace basis vectors as rows, shape `(size, dim)`.
 * @param[in] img_sum Matrix-vector products @f$ (A+B) B^\top @f$ products as rows, shape `(size, dim)`.
 * @param[in] img_diff Matrix-vector products @f$ (A-B) B^\top @f$ products as rows, shape `(size, dim)`.
 * @param[out] e Lowest @p blk excitation energies @f$ \omega_k @f$ in Hartree, length `blk`.
 * @param[out] plus_coeff Subspace coefficients for @f$ X+Y @f$, shape `(size, blk)`.
 * @param[out] minus_coeff Subspace coefficients for @f$ X-Y @f$, shape `(size, blk)`.
 * @param[out] plus Reconstructed @f$ X+Y @f$ vectors, shape `(blk, dim)`.
 * @param[out] minus Reconstructed @f$ X-Y @f$ vectors, shape `(blk, dim)`.
 * @param[out] res_plus Residuals @f$ (A+B)(X+Y) - \omega (X-Y) @f$, shape `(blk, dim)`.
 * @param[out] res_minus Residuals @f$ (A-B)(X-Y) - \omega (X+Y) @f$, shape `(blk, dim)`.
 * @return 0 on success, or `1` if matrix factorization or diagonalization fails.
 */
int gdft_dav_rpa(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * img_sum, const float * img_diff, float * e, float * plus_coeff, float * minus_coeff, float * plus, float * minus, float * res_plus, float * res_minus);
/**
 * @brief Contract MO-space density-fitting factors with trial vectors for TDDFT/CPKS exchange.
 *
 * Evaluates @f$ \text{res}_{c, i, v} = \sum_{P, x, y} \text{left}_{P, i, x} \text{op}(\text{trial}_c)_{x, y} \text{right}_{P, y, v} @f$ in auxiliary chunks.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of auxiliary fitting modes.
 * @param[in] o Output row dimension (e.g. occupied MOs).
 * @param[in] x First trial dimension.
 * @param[in] y Second trial dimension.
 * @param[in] v Output column dimension (e.g. virtual MOs).
 * @param[in] cnt Number of trial vectors.
 * @param[in] left Left 3-center MO factors, shape `(naux, o, x)`.
 * @param[in] trial Trial vectors, shape `(cnt, x, y)` (or `(cnt, y, x)` if `trial_trans != 0`).
 * @param[in] trial_trans Non-zero to transpose each trial matrix before contraction.
 * @param[in] right Optional right 3-center MO factors, shape `(naux, y, v)`, or `NULL` to build from `full` and `virt_`.
 * @param[in] full Full AO fitting factors, shape `(naux, n, n)`, used if `right == NULL`.
 * @param[in] virt_ MO coefficient matrix, shape `(n, v)`, used if `right == NULL`.
 * @param[in] n Number of AO basis functions.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] res Accumulated exchange contraction output, shape `(cnt, o, v)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_mo_ex(const void * blas, int64_t naux, int64_t o, int64_t x, int64_t y, int64_t v, int64_t cnt, const float * left, const float * trial, int trial_trans, const float * right, const float * full, const float * virt_, int64_t n, int64_t chunk, int nthreads, float * res);
/**
 * @brief Build unrelaxed excited-state density blocks and symmetric/antisymmetric transition densities.
 *
 * From TDA/RPA amplitudes @f$ X @f$ (`exc`) and @f$ Y @f$ (`deexc`), computes @f$ P_{oo} @f$, @f$ P_{vv} @f$, and transforms unrelaxed difference @f$ P_{\Delta} @f$, symmetric @f$ T_{\text{sym}} @f$, and antisymmetric @f$ T_{\text{asym}} @f$ matrices to AO basis.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)` row-major.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)` row-major.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)` row-major.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)` row-major.
 * @param[out] p_oo Occupied-occupied unrelaxed difference density block, shape `(o, o)`.
 * @param[out] p_vv Virtual-virtual unrelaxed difference density block, shape `(v, v)`.
 * @param[out] unrel AO unrelaxed difference density matrix, shape `(n, n)`.
 * @param[out] sym_tr AO symmetrized transition density matrix, shape `(n, n)`.
 * @param[out] asym_tr AO antisymmetrized transition density matrix, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_chblk(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * exc, const float * deexc, float * p_oo, float * p_vv, float * unrel, float * sym_tr, float * asym_tr);
/**
 * @brief Assemble the right-hand side of the Z-vector (CPKS) equation for excited-state gradients.
 *
 * Combines Fock-weighted unrelaxed density contractions, Fock-transformed transition potentials, and third-derivative XC terms into the occupied-virtual Z-vector RHS.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] fock Ground-state AO Fock matrix, shape `(n, n)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] p_oo Occupied-occupied unrelaxed difference block, shape `(o, o)`.
 * @param[in] p_vv Virtual-virtual unrelaxed difference block, shape `(v, v)`.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)`.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)`.
 * @param[in] pot_unrel AO Fock-like response potential of `unrel`, shape `(n, n)`.
 * @param[in] third_deriv Third-derivative XC contribution in AO basis, shape `(n, n)`.
 * @param[in] pot_sym AO response potential of symmetric transition density, shape `(n, n)`.
 * @param[in] pot_asym AO response potential of antisymmetric transition density, shape `(n, n)`.
 * @param[out] half_occ Half-transformed occupied potential intermediate, shape `(n, o)`.
 * @param[out] half_virt Half-transformed virtual potential intermediate, shape `(n, v)`.
 * @param[out] rhs Z-vector right-hand side in MO space, shape `(o, v)`.
 * @return 0 on success.
 */
int gdft_exg_zrhs(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * fock, const float * occ, const float * virt, const float * p_oo, const float * p_vv, const float * exc, const float * deexc, const float * pot_unrel, const float * third_deriv, const float * pot_sym, const float * pot_asym, float * half_occ, float * half_virt, float * rhs);
/**
 * @brief Transform Z-vector orbital rotation amplitudes @f$ Z_{ia} @f$ into AO relaxed density matrices.
 *
 * Computes @f$ P_Z = C_{\text{occ}} Z C_{\text{virt}}^\top + C_{\text{virt}} Z^\top C_{\text{occ}}^\top @f$ (`resp_ao`) and @f$ P_{\text{tot}} = P_{\text{unrel}} + P_Z @f$ (`diff`).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] rot Solved Z-vector amplitudes @f$ Z @f$, shape `(o, v)`.
 * @param[in] unrel AO unrelaxed difference density matrix, shape `(n, n)`.
 * @param[out] resp_ao AO relaxed orbital-response density @f$ P_Z @f$, shape `(n, n)`.
 * @param[out] diff Total AO excited-state difference density @f$ P_{\text{unrel}} + P_Z @f$, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_zdm(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * rot, const float * unrel, float * resp_ao, float * diff);
/**
 * @brief Assemble the excited-state energy-weighted difference density matrix @f$ W @f$ in AO basis.
 *
 * Combines `half_occ`, `half_virt`, Z-vector Fock contractions, and @f$ H^+[P_Z] @f$ (`pot_resp`) into the Pulay energy-weighted density matrix @f$ W @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] fock Ground-state AO Fock matrix, shape `(n, n)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] rot Solved Z-vector amplitudes @f$ Z @f$, shape `(o, v)`.
 * @param[in] half_occ Half-transformed occupied intermediate from `gdft_exg_zrhs`, shape `(n, o)`.
 * @param[in] half_virt Half-transformed virtual intermediate from `gdft_exg_zrhs`, shape `(n, v)`.
 * @param[in] pot_resp AO Fock-like response potential of `resp_ao`, shape `(n, n)`.
 * @param[out] ew Energy-weighted difference density matrix @f$ W @f$ in AO basis, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_w(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * fock, const float * occ, const float * virt, const float * rot, const float * half_occ, const float * half_virt, const float * pot_resp, float * ew);
/**
 * @brief Contract one-electron core and overlap derivatives with excited-state difference densities.
 *
 * Accumulates @f$ g_{A x} \mathrel{+}= 2 \sum_{\mu \in A, \nu} (P^{\text{diff}}_{\mu\nu} h^{(x)}_{\mu\nu} - W_{\mu\nu} S^{(x)}_{\mu\nu}) @f$ into @p grad.
 * @param[in] n Number of AO basis functions.
 * @param[in] natoms Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] core_deriv Half-derivative core Hamiltonian integrals @f$ \langle \partial_x \mu | h | \nu \rangle @f$, shape `(3, n, n)`.
 * @param[in] ovlp_deriv Half-derivative overlap integrals @f$ \langle \partial_x \mu | \nu \rangle @f$, shape `(3, n, n)`.
 * @param[in] tot_diff Total AO excited-state difference density @f$ P^{\text{diff}} @f$, shape `(n, n)`.
 * @param[in] ew Energy-weighted difference density @f$ W @f$, shape `(n, n)`.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in,out] grad Nuclear gradient in Hartree/bohr accumulated in place, shape `(natoms, 3)`.
 * @return 0 on success.
 */
int gdft_exg_1e(int64_t n, int64_t natoms, int nthreads, const float * core_deriv, const float * ovlp_deriv, const float * tot_diff, const float * ew, const int64_t * ao_atm, float * grad);
/**
 * @brief Compute density-fitted Coulomb 3-center and 2-center metric contraction weights for excited-state gradients.
 *
 * Contracts @p facs and @p inv_root with ground-state density @p dens, relaxed difference density @p diff, and optional @p sym_trans to produce auxiliary fitting weights.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] facs AO density-fitting factors @f$ B @f$, shape `(nfit, n, n)`.
 * @param[in] inv_root Metric inverse square root @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] dens Ground-state AO density matrix, shape `(n, n)`.
 * @param[in] diff Total excited-state difference density, shape `(n, n)`.
 * @param[in] sym_trans Optional symmetric transition density, shape `(n, n)`, or `NULL`.
 * @param[out] three_center Three-center Coulomb contraction weights, shape `(naux, n, n)` or packed per implementation.
 * @param[out] metric Two-center auxiliary metric contraction weights, shape `(naux, naux)`.
 * @return 0 on success.
 */
int gdft_exg_dfjw(const void * blas, int64_t nfit, int64_t naux, int64_t n, int nthreads, const float * facs, const float * inv_root, const float * dens, const float * diff, const float * sym_trans, float * three_center, float * metric);
/**
 * @brief Compute density-fitted exact-exchange 3-center and 2-center metric weights for excited-state gradients.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] facs AO density-fitting factors @f$ B @f$, shape `(nfit, n, n)`.
 * @param[in] inv_root Metric inverse square root @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] diff Total excited-state difference density, shape `(n, n)`.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)`.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)`.
 * @param[in] has_deexc Non-zero if @p deexc is active (RPA); 0 for TDA.
 * @param[out] three_center Three-center exchange contraction weights.
 * @param[out] metric Two-center auxiliary metric exchange weights, shape `(naux, naux)`.
 * @return 0 on success.
 */
int gdft_exg_dfk(const void * blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, float xfrac, const float * facs, const float * inv_root, const float * occ, const float * virt, const float * diff, const float * exc, const float * deexc, int has_deexc, float * three_center, float * metric);
/**
 * @brief Solve spin-flip TDA excited states using a conventional 4-index AO ERI tensor.
 *
 * Transforms @p eri to @f$ (i_\alpha j_\alpha | a_\beta b_\beta) @f$, builds the spin-flip exchange-only matrix, diagonalizes it, and returns lowest @p cnt excitation energies and amplitudes.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] o_a Number of alpha occupied MOs.
 * @param[in] v_b Number of beta virtual MOs.
 * @param[in] cnt Number of lowest spin-flip states requested.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] eri Four-center AO ERI tensor, shape `(n, n, n, n)`.
 * @param[in] alpha_occ Alpha occupied MO coefficients, shape `(n, o_a)`.
 * @param[in] beta_virt Beta virtual MO coefficients, shape `(n, v_b)`.
 * @param[in] alpha_e Alpha occupied orbital energies in Hartree, length `o_a`.
 * @param[in] beta_e Beta virtual orbital energies in Hartree, length `v_b`.
 * @param[out] out_e Spin-flip excitation energies in Hartree, length `cnt`.
 * @param[out] out_amps Spin-flip excitation amplitudes, shape `(cnt, o_a, v_b)`.
 * @return 0 on success, or non-zero if diagonalization fails.
 */
int gdft_exg_sfconv(const void * blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * eri, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
/**
 * @brief Solve spin-flip TDA excited states using density-fitted 3-center factors.
 *
 * Contracts @p facs into @f$ B^{\alpha\alpha} @f$ and @f$ B^{\beta\beta} @f$, forms the spin-flip TDA matrix, diagonalizes it, and returns lowest @p cnt excitation energies and amplitudes.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o_a Number of alpha occupied MOs.
 * @param[in] v_b Number of beta virtual MOs.
 * @param[in] cnt Number of lowest spin-flip states requested.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] facs AO density-fitting factors, shape `(naux, n, n)`.
 * @param[in] alpha_occ Alpha occupied MO coefficients, shape `(n, o_a)`.
 * @param[in] beta_virt Beta virtual MO coefficients, shape `(n, v_b)`.
 * @param[in] alpha_e Alpha occupied orbital energies in Hartree, length `o_a`.
 * @param[in] beta_e Beta virtual orbital energies in Hartree, length `v_b`.
 * @param[out] out_e Spin-flip excitation energies in Hartree, length `cnt`.
 * @param[out] out_amps Spin-flip excitation amplitudes, shape `(cnt, o_a, v_b)`.
 * @return 0 on success, or non-zero if diagonalization fails.
 */
int gdft_exg_sfdf(const void * blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * facs, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
/**
 * @brief Accumulate the symmetrized transition density between two excited states for NACME.
 *
 * Adds @f$ \tfrac{1}{2} C_{\text{virt}} (X_1^\top X_2 + X_2^\top X_1) C_{\text{virt}}^\top - \tfrac{1}{2} C_{\text{occ}} (X_1 X_2^\top + X_2 X_1^\top) C_{\text{occ}}^\top @f$ into @p sym_trans.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] amp1 First state excitation amplitudes @f$ X_1 @f$, shape `(o, v)`.
 * @param[in] amp2 Second state excitation amplitudes @f$ X_2 @f$, shape `(o, v)`.
 * @param[in,out] sym_trans Symmetrized AO transition density accumulated in place, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_nacdm(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * amp1, const float * amp2, float * sym_trans);
/**
 * @brief Compute one atom's non-adiabatic coupling vector contribution from one-electron derivatives.
 *
 * Contracts @p sym_trans with nuclear attraction derivatives @p nuc_deriv and bra core-Hamiltonian derivatives @p core_deriv_bra (on @p atom) and divides by @f$ \Delta E @f$.
 * @param[in] n Number of AO basis functions.
 * @param[in] atom Target atom index.
 * @param[in] e_gap Energy gap @f$ E_J - E_I @f$ in Hartree.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] sym_trans Symmetrized AO transition density, shape `(n, n)`.
 * @param[in] core_deriv_bra Bra-derivative core Hamiltonian integrals, shape `(3, n, n)`.
 * @param[in] nuc_deriv Nuclear-attraction derivative integrals for `atom`, shape `(3, n, n)`.
 * @param[out] out_atom_3 Atomic non-adiabatic coupling vector @f$ d_{IJ}^{(A)} @f$ in bohr@f$^{-1}@f$, length 3.
 * @return 0 on success.
 */
int gdft_exg_nacatm(int64_t n, int64_t atom, float e_gap, const int64_t * ao_atm, const float * sym_trans, const float * core_deriv_bra, const float * nuc_deriv, float * out_atom_3);
/**
 * @brief Transform AO density-fitting factors into MO blocks @f$ B^{\text{oo}}, B^{\text{ov}}, B^{\text{vv}} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] storage Full AO fitting factors @f$ B_P @f$, shape `(naux, n, n)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[out] b_oo Optional occupied-occupied factors @f$ B^{\text{oo}} @f$, shape `(naux, o, o)`, or `NULL`.
 * @param[out] b_ov Optional occupied-virtual factors @f$ B^{\text{ov}} @f$, shape `(naux, o, v)`, or `NULL`.
 * @param[out] b_vv Optional virtual-virtual factors @f$ B^{\text{vv}} @f$, shape `(naux, v, v)`, or `NULL`.
 * @return 0 on success.
 */
int gdft_mo_facs(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, const float * storage, const float * occ, const float * virt, float * b_oo, float * b_ov, float * b_vv);
/**
 * @brief Compute density-fitted MO-space Coulomb contractions across one or more spin channels.
 *
 * Forms auxiliary fitting coefficients @f$ \gamma_{P, c} = \sum_s B_{\text{in}, s} T_{s, c}^\top @f$ and expands @f$ \text{out}_{a, s} = \text{wt} \cdot \gamma^\top B_{a, s} @f$ (and optionally @p out_b).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] cnt Number of trial vectors.
 * @param[in] nchannel Number of spin channels.
 * @param[in] wt Coulomb scaling weight (e.g. `2.0f` for singlet RKS, `1.0f` for UKS).
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] m_in Input MO-pair dimensions per channel, length `nchannel`.
 * @param[in] b_in Array of `nchannel` pointers to input fitting factors, each `(naux, m_in[s])`.
 * @param[in] trials Array of `nchannel` pointers to trial vectors, each `(cnt, m_in[s])`.
 * @param[in] m_a Output A MO-pair dimensions per channel, length `nchannel`.
 * @param[in] b_a Array of `nchannel` pointers to output A fitting factors, each `(naux, m_a[s])`.
 * @param[out] out_a Array of `nchannel` pointers to output A contractions, each `(cnt, m_a[s])`.
 * @param[in] m_b Optional output B MO-pair dimensions per channel, or `NULL`.
 * @param[in] b_b Optional array of `nchannel` pointers to output B fitting factors, or `NULL`.
 * @param[out] out_b Optional array of `nchannel` pointers to output B contractions, or `NULL`.
 * @return 0 on success.
 */
int gdft_mo_coul(const void * blas, int64_t naux, int64_t cnt, int nchannel, float wt, int nthreads, const int64_t * m_in, const float *const * b_in, const float *const * trials, const int64_t * m_a, const float *const * b_a, float *const * out_a, const int64_t * m_b, const float *const * b_b, float *const * out_b);
/**
 * @brief Combine diagonal orbital-energy-gap and weighted Coulomb/exchange/XC trial products.
 *
 * Computes @f$ \text{out}_{c,k} = \Delta\varepsilon_k b_{c,k} + c_w J_{c,k} + d_w K^{\text{dir}}_{c,k} + t_w K^{\text{tr}}_{c,k} + x_w V^{\text{XC}}_{c,k} @f$, skipping `NULL` terms.
 * @param[in] cnt Number of trial vectors.
 * @param[in] dim Excitation vector dimension.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] gaps Orbital energy differences @f$ \varepsilon_a - \varepsilon_i @f$ in Hartree, length `dim`.
 * @param[in] blk Trial vectors, shape `(cnt, dim)`.
 * @param[in] cw Coulomb weight.
 * @param[in] coul Optional Coulomb contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] dw Direct exchange weight.
 * @param[in] dir Optional direct exchange contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] tw Transposed exchange weight.
 * @param[in] tr Optional transposed exchange contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] xw XC kernel weight.
 * @param[in] xc Optional XC kernel contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[out] out Combined sigma vectors, shape `(cnt, dim)`.
 * @return 0 on success.
 */
int gdft_mo_comb(int64_t cnt, int64_t dim, int nthreads, const float * gaps, const float * blk, float cw, const float * coul, float dw, const float * dir, float tw, const float * tr, float xw, const float * xc, float * out);

/* geom.c */
/**
 * @brief Project AO density-fitting factors onto occupied MOs: @f$ B^{\text{occ}}_{P, \mu i} = \sum_\nu B_{P, \mu\nu} C_{\nu i} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] facs AO fitting factors @f$ B_P @f$, shape `(naux, n, n)`.
 * @param[in] c Occupied MO coefficients @f$ C @f$, shape `(n, o)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Half-transformed factors @f$ B^{\text{occ}} @f$, shape `(naux, n, o)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_proj_occ(const void * blas, int64_t naux, int64_t n, int64_t o, const float * facs, const float * c, int nthreads, float * out);
/**
 * @brief Expand occupied-projected response weights back into AO space.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] d Half-transformed occupied factors, shape `(naux, n, o)`.
 * @param[in] c Occupied MO coefficients, shape `(n, o)`.
 * @param[in] scl Scaling factor.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] wts Expanded AO weights, shape `(naux, n, n)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_expand_occ(const void * blas, int64_t naux, int64_t n, int64_t o, const float * d, const float * c, float scl, int nthreads, float * wts);
/**
 * @brief Project AO overlap and Fock derivative matrices into OO and OV MO blocks for CPSCF.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] npert Number of perturbations (e.g. `3 * natom`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] ovlp AO overlap derivative matrices, shape `(npert, n, n)`.
 * @param[in] fock AO Fock derivative matrices, shape `(npert, n, n)`.
 * @param[out] ovlp_oo MO occupied-occupied overlap derivatives, shape `(npert, o, o)`.
 * @param[out] ovlp_ov MO occupied-virtual overlap derivatives, shape `(npert, o, v)`.
 * @param[out] fock_oo MO occupied-occupied Fock derivatives, shape `(npert, o, o)`.
 * @param[out] fock_ov MO occupied-virtual Fock derivatives, shape `(npert, o, v)`.
 * @return 0 on success.
 */
int gdft_proj_d(const void * blas, int64_t npert, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * ovlp, const float * fock, float * ovlp_oo, float * ovlp_ov, float * fock_oo, float * fock_ov);
/**
 * @brief Orthonormalize candidate Krylov vectors for linear-response / CPSCF solvers.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] m Number of candidate vectors.
 * @param[in] k Number of existing basis vectors.
 * @param[in] dim Vector dimension.
 * @param[in] dir_flr Minimum norm floor for candidate directions.
 * @param[in] rank_flr Eigenvalue threshold for linear independence.
 * @param[in,out] cands Candidate vectors (normalized/modified in place), shape `(m, dim)`.
 * @param[in] basis Existing orthonormal basis vectors, shape `(k, dim)`.
 * @param[out] out Surviving orthonormal vectors, shape `(out_cnt, dim)`.
 * @param[out] out_cnt Number of surviving vectors written to `out`.
 * @return 0 on success, or non-zero if eigendecomposition fails.
 */
int gdft_krylov_orth(const void * blas, int64_t m, int64_t k, int64_t dim, float dir_flr, float rank_flr, float * cands, const float * basis, float * out, int64_t * out_cnt);
/**
 * @brief Compute Krylov linear-system residuals @f$ r_c = \text{proj}_c - \sum_k \text{coeff}_{k, c} \text{prod}_k @f$ and weighted norms.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] cnt Number of right-hand sides / systems.
 * @param[in] size Current Krylov subspace size.
 * @param[in] dim Vector dimension.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] proj Target RHS vectors, shape `(cnt, dim)`.
 * @param[in] coeff Subspace solution coefficients, shape `(size, cnt)`.
 * @param[in] prod Subspace operator products, shape `(size, dim)`.
 * @param[in] wt Optional elementwise weights for norm computation, length `dim`, or `NULL`.
 * @param[out] res Residual vectors, shape `(cnt, dim)`.
 * @param[out] norms Weighted Euclidean residual norms, length `cnt`.
 * @return 0 on success.
 */
int gdft_krylov_res(const void * blas, int64_t cnt, int64_t size, int64_t dim, int nthreads, const float * proj, const float * coeff, const float * prod, const float * wt, float * res, float * norms);
/**
 * @brief Detect covalent bonds from atomic coordinates and covalent radii.
 *
 * Identifies pairs @f$ (i < j) @f$ satisfying @f$ r_{ij} \le \text{bond\_scl} (R_i + R_j) @f$.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] rad Atomic covalent radii in bohr, length `n_atoms`.
 * @param[in] bond_scl Covalent radius sum multiplier (e.g. `1.3f`).
 * @param[out] bond_left First atom index of each detected bond.
 * @param[out] bond_right Second atom index of each detected bond.
 * @return Number of bonds detected.
 */
int64_t gdft_geom_bonds(int64_t n_atoms, const float * xyz, const float * rad, float bond_scl, int32_t * bond_left, int32_t * bond_right);
/**
 * @brief Evaluate redundant internal coordinates (bonds, angles, dihedrals) from Cartesian geometry.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions `(kind, a, b, c, d)`, shape `(n_int, 5)` (`kind`: 0=bond, 1=angle, 2=torsion).
 * @param[out] vals Evaluated internal coordinates (bohr for bonds, radians for angles/torsions), length `n_int`.
 */
void gdft_geom_q(int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, float * vals);
/**
 * @brief Compute wrapped internal-coordinate differences @f$ \Delta q = q_{\text{tgt}} - q_{\text{cur}} @f$.
 *
 * Wraps torsion angle differences (`kind == 2`) into @f$ [-\pi, \pi] @f$.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions, shape `(n_int, 5)`.
 * @param[in] tgt Target internal coordinate values, length `n_int`.
 * @param[in] cur Current internal coordinate values, length `n_int`.
 * @param[out] delta Wrapped differences @f$ \Delta q @f$, length `n_int`.
 */
void gdft_geom_dq(int64_t n_int, const int32_t * specs, const float * tgt, const float * cur, float * delta);
/**
 * @brief Construct the Wilson @f$ B @f$-matrix @f$ B_{i, 3a+x} = \partial q_i / \partial R_{ax} @f$.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions, shape `(n_int, 5)`.
 * @param[out] B Wilson @f$ B @f$-matrix, shape `(n_int, 3 * n_atoms)` row-major.
 */
void gdft_geom_bmat(int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, float * B);
/**
 * @brief Compute the Moore-Penrose pseudoinverse @f$ A^+ @f$ of a float32 matrix using singular-value thresholding.
 * @param[in] m Number of rows of `A`.
 * @param[in] n Number of columns of `A`.
 * @param[in] A Input matrix, shape `(m, n)` row-major.
 * @param[in] rcond Relative singular-value cutoff; singular values @f$ \le \text{rcond} \cdot \sigma_{\max} @f$ are zeroed.
 * @param[out] A_pinv Pseudoinverse matrix @f$ A^+ @f$, shape `(n, m)` row-major.
 * @return 0 on success.
 */
int gdft_geom_pinv(int64_t m, int64_t n, const float * A, float rcond, float * A_pinv);
/**
 * @brief Back-transform an internal-coordinate step @f$ \Delta q @f$ to Cartesian coordinates iteratively.
 *
 * Solves @f$ \Delta \mathbf{x} = B^+ (q_{\text{tgt}} - q(\mathbf{x})) @f$ iteratively until @f$ \|\Delta q\|_\infty \le \text{tol} @f$ or @p max_iter.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n_atoms Number of atoms.
 * @param[in,out] xyz Cartesian coordinates in bohr updated in place, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions, shape `(n_int, 5)`.
 * @param[in] delta_int Desired internal-coordinate displacement @f$ \Delta q @f$, length `n_int`.
 * @param[in] max_iter Maximum Newton back-transformation iterations.
 * @param[in] tol Convergence tolerance on internal-coordinate residual.
 * @param[in] rcond Relative singular-value cutoff for @f$ B^+ @f$.
 * @return 0 on convergence, or `1` if `max_iter` is reached without converging.
 */
int gdft_geom_bxf(const void * blas, int64_t n_atoms, float * xyz, int64_t n_int, const int32_t * specs, const float * delta_int, int max_iter, float tol, float rcond);
/**
 * @brief Build a model initial inverse Hessian for a geometry minimization.
 *
 * Returns @f$ (B^\top k B + \sigma I)^+ @f$ over the bonds found within @p bond_scl and the angles between them.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] rad Covalent radii in bohr, length `n_atoms`.
 * @param[in] bond_scl Bond detection factor on the sum of covalent radii.
 * @param[in] k_bond Stretch force constant in Hartree per bohr squared.
 * @param[in] k_angle Bend force constant in Hartree per radian squared.
 * @param[in] shift Diagonal stiffness @f$ \sigma @f$ for motions the model leaves free.
 * @param[in] rcond Relative singular-value cutoff of the pseudoinverse.
 * @param[out] inv_hess Inverse Hessian, shape `(3 * n_atoms, 3 * n_atoms)`.
 * @return 0 on success.
 */
int gdft_geom_hinv(int64_t n_atoms, const float * xyz, const float * rad, float bond_scl, float k_bond, float k_angle, float shift, float rcond, float * inv_hess);
/**
 * @brief Build the Cartesian constraint tangent-space projector @f$ P = I - B^+ B @f$ and constraint residual.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of constrained internal coordinates.
 * @param[in] specs Constrained internal coordinate definitions, shape `(n_int, 5)`.
 * @param[in] tgts Target values for constrained coordinates, length `n_int`.
 * @param[in] rcond Relative singular-value cutoff for @f$ B^+ @f$.
 * @param[out] projector Cartesian constraint projector @f$ I - B^+ B @f$, shape `(3 * n_atoms, 3 * n_atoms)`.
 * @param[out] res Constraint violation vector @f$ q_{\text{cur}} - q_{\text{tgt}} @f$, length `n_int`.
 * @return 0 on success.
 */
int gdft_geom_cproj(const void * blas, int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, const float * tgts, float rcond, float * projector, float * res);
/**
 * @brief Update the projected inverse Hessian (BFGS) and compute a trust-capped optimization step.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n_dof Number of Cartesian degrees of freedom (`3 * n_atoms`).
 * @param[in,out] inv_hess Projected inverse Hessian updated in place, shape `(n_dof, n_dof)`.
 * @param[in] projector Constraint tangent-space projector @f$ P @f$, shape `(n_dof, n_dof)`.
 * @param[in] pos Current coordinates, length `n_dof`.
 * @param[in] proj_grad Current projected gradient @f$ P \mathbf{g} @f$, length `n_dof`.
 * @param[in] prev_pos Previous coordinates (used if `has_prev != 0`), length `n_dof`.
 * @param[in] prev_grad Previous projected gradient (used if `has_prev != 0`), length `n_dof`.
 * @param[in] has_prev Non-zero if previous step data is available for BFGS update.
 * @param[in] max_step_norm Maximum allowed Euclidean step norm in bohr.
 * @param[out] dir Computed optimization step vector, length `n_dof`.
 * @return 0 on success.
 */
int gdft_geom_pbfgs(const void * blas, int64_t n_dof, float * inv_hess, const float * projector, const float * pos, const float * proj_grad, const float * prev_pos, const float * prev_grad, int has_prev, float max_step_norm, float * dir);
/**
 * @brief Compute a Partitioned Rational Function Optimization (P-RFO) transition-state search step.
 *
 * Diagonalizes the Hessian, maximizes along the lowest mode with RFO shift @f$ \lambda_p @f$, minimizes along all higher modes with shift @f$ \lambda_n @f$, and scales the step to @p trust_rad if needed.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of internal degrees of freedom.
 * @param[in] grad Internal gradient vector, length `n`.
 * @param[in] hess Internal Hessian matrix, shape `(n, n)`.
 * @param[in] trust_rad Trust radius upper bound on the step norm.
 * @param[out] step Computed P-RFO step vector, length `n`.
 * @return 0 on success, or non-zero if Hessian eigendecomposition fails.
 */
int gdft_geom_prfo(const void * blas, int64_t n, const float * grad, const float * hess, float trust_rad, float * step);
/**
 * @brief Apply Bofill's mixed Murtagh-Sargent / Powell Hessian update for transition-state searches.
 *
 * Computes @f$ H_{\text{new}} = H + \phi \Delta H_{\text{MS}} + (1 - \phi) \Delta H_{\text{Powell}} @f$ with @f$ \phi = (\mathbf{r}\cdot\mathbf{s})^2 / (\|\mathbf{s}\|^2 \|\mathbf{r}\|^2) @f$.
 * @param[in] n Hessian dimension.
 * @param[in] hess Current symmetric Hessian, shape `(n, n)`.
 * @param[in] step Coordinate displacement @f$ \mathbf{s} @f$, length `n`.
 * @param[in] grad_change Gradient change @f$ \mathbf{y} = \mathbf{g}_{k+1} - \mathbf{g}_k @f$, length `n`.
 * @param[out] updated Updated symmetric Hessian, shape `(n, n)`.
 */
void gdft_geom_bofill(int64_t n, const float * hess, const float * step, const float * grad_change, float * updated);
/**
 * @brief Compute a Gonzales-Schlegel intrinsic reaction coordinate (IRC) constrained step.
 *
 * Solves the constrained trust-radius quadratic subproblem on the hypersphere of radius @p rad around the pivot point.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of mass-weighted degrees of freedom.
 * @param[in] grad Mass-weighted gradient vector, length `n`.
 * @param[in] hess Mass-weighted Hessian matrix, shape `(n, n)`.
 * @param[in] displacement Current displacement from the IRC pivot point, length `n`.
 * @param[in] rad IRC step radius @f$ s / 2 @f$.
 * @param[out] step Computed IRC step vector, length `n`.
 * @return 0 on success, or non-zero if eigendecomposition fails.
 */
int gdft_geom_irc(const void * blas, int64_t n, const float * grad, const float * hess, const float * displacement, float rad, float * step);
/**
 * @brief Construct an orthonormal internal-space basis orthogonal to rigid-body modes.
 *
 * Diagonalizes @f$ P = R^\top R @f$ and retains the `n_dof - n_rigid` eigenvectors with smallest eigenvalues.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n_dof Number of Cartesian degrees of freedom (`3 * n_atoms`).
 * @param[in] n_rigid Number of rigid-body translation/rotation modes.
 * @param[in] rigid Orthonormal rigid-body mode vectors as rows, shape `(n_rigid, n_dof)`.
 * @param[out] basis Orthonormal internal-space basis columns, shape `(n_dof, n_dof - n_rigid)`.
 * @return 0 on success, or non-zero if eigendecomposition fails.
 */
int gdft_geom_ibasis(const void * blas, int64_t n_dof, int64_t n_rigid, const float * rigid, float * basis);
/**
 * @brief Project a Cartesian Hessian into an orthonormal internal-space basis: @f$ H_{\text{int}} = B^\top H B @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n_dof Number of Cartesian degrees of freedom.
 * @param[in] n_int Number of internal modes.
 * @param[in] basis Orthonormal internal-space basis columns, shape `(n_dof, n_int)`.
 * @param[in] hess Cartesian Hessian, shape `(n_dof, n_dof)`.
 * @param[out] int_hess Projected internal Hessian, shape `(n_int, n_int)`.
 * @return 0 on success.
 */
int gdft_geom_phess(const void * blas, int64_t n_dof, int64_t n_int, const float * basis, const float * hess, float * int_hess);
/**
 * @brief Find the lowest mass-weighted internal Hessian eigenvalue and corresponding Cartesian mode.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n_dof Number of Cartesian degrees of freedom.
 * @param[in] n_int Number of internal modes.
 * @param[in] basis Orthonormal internal-space basis columns, shape `(n_dof, n_int)`.
 * @param[in] sqrt_masses Square roots of atomic masses per Cartesian DOF, length `n_dof`.
 * @param[in] hess Cartesian Hessian, shape `(n_dof, n_dof)`.
 * @param[out] lowest_eval Lowest mass-weighted internal Hessian eigenvalue.
 * @param[out] lowest_mode Corresponding Cartesian normal-mode direction, length `n_dof`.
 * @return 0 on success, or non-zero if eigendecomposition fails.
 */
int gdft_geom_minm(const void * blas, int64_t n_dof, int64_t n_int, const float * basis, const float * sqrt_masses, const float * hess, float * lowest_eval, float * lowest_mode);
/**
 * @brief Compute Nudged Elastic Band (NEB) tangent-projected spring and perpendicular true forces.
 *
 * Evaluates climbing-image force @f$ \mathbf{F}_{\text{CI}} = -\mathbf{g} + 2(\mathbf{g}\cdot\hat{\tau})\hat{\tau} @f$ at @p climb_idx and Henkelman-Jónsson NEB forces on all other interior images.
 * @param[in] n_images Total number of band images (including endpoints).
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in] xyz Image geometries in bohr, shape `(n_images, n_dof)`.
 * @param[in] e Image energies in Hartree, length `n_images`.
 * @param[in] gradients True Cartesian gradients @f$ \nabla E @f$ in Hartree/bohr, shape `(n_images, n_dof)`.
 * @param[in] spring_constant NEB spring constant @f$ k @f$ in Hartree/bohr@f$^2@f$.
 * @param[in] climb_idx Index of climbing image (or `< 0` to disable climbing image).
 * @param[out] frc NEB forces on interior images, shape `(n_images - 2, n_dof)`.
 * @param[out] max_frc Maximum absolute NEB force component across all interior images.
 */
void gdft_geom_nebf(int64_t n_images, int64_t n_dof, const float * xyz, const float * e, const float * gradients, float spring_constant, int64_t climb_idx, float * frc, float * max_frc);
/**
 * @brief Redistribute NEB interior images uniformly by arc length along the piecewise-linear path.
 * @param[in] n_images Total number of band images.
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in,out] xyz Image geometries updated in place (endpoints fixed), shape `(n_images, n_dof)`.
 */
void gdft_geom_reparam(int64_t n_images, int64_t n_dof, float * xyz);
/**
 * @brief Advance NEB interior image coordinates along the NEB force with a step-norm cap.
 * @param[in] n_images Total number of band images.
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in,out] xyz Image geometries updated in place, shape `(n_images, n_dof)`.
 * @param[in] frc NEB forces on interior images, shape `(n_images - 2, n_dof)`.
 * @param[in] step_size Steepest-descent step multiplier.
 * @param[in] max_disp Maximum allowed Euclidean displacement per image in bohr.
 */
void gdft_geom_nebs(int64_t n_images, int64_t n_dof, float * xyz, const float * frc, float step_size, float max_disp);
/**
 * @brief Relax an IRC/path node perpendicular to the path tangent direction.
 *
 * Projects @p grad orthogonal to @p dir and steps @p new_node by @f$ -\text{step\_size} \cdot \mathbf{g}_\perp @f$, capped at @p max_disp.
 * @param[in] n_dof Number of degrees of freedom.
 * @param[in] new_node Current node coordinates, length `n_dof`.
 * @param[in] dir Path tangent direction vector, length `n_dof`.
 * @param[in] grad Gradient at `new_node`, length `n_dof`.
 * @param[in] step_size Relaxation step multiplier.
 * @param[in] max_disp Maximum allowed perpendicular displacement norm.
 * @param[out] out_node Relaxed node coordinates, length `n_dof`.
 */
void gdft_geom_perp(int64_t n_dof, const float * new_node, const float * dir, const float * grad, float step_size, float max_disp, float * out_node);

/* integrals/becke.c */
/**
 * @brief Compute Becke fuzzy-Voronoi molecular quadrature partition weights.
 *
 * Evaluates atomic cell functions @f$ P_A(\mathbf{r}) = \prod_{B \neq A} s(\mu_{AB}(\mathbf{r})) @f$ using the heteronuclear confocal coordinate @f$ \mu_{AB} = (r_A - r_B)/R_{AB} + a_{AB}(1 - ((r_A - r_B)/R_{AB})^2) @f$ and @p niter iterations of the smoothing polynomial @f$ p(\mu) = \tfrac{3}{2}\mu - \tfrac{1}{2}\mu^3 @f$, @f$ s(\mu) = \tfrac{1}{2}(1 - p^{(k)}(\mu)) @f$, returning @f$ w_i = P_{\text{owners}[i]}(\mathbf{r}_i) / \sum_A P_A(\mathbf{r}_i) @f$.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] owners Parent atom index in `[0, natom)` for each grid point, length `npoint`.
 * @param[in] npoint Number of quadrature grid points.
 * @param[in] atoms Nuclear Cartesian coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] natom Number of atoms.
 * @param[in] inv_dist Reciprocal internuclear distances @f$ 1/R_{AB} @f$ in bohr@f$^{-1}@f$, shape `(natom, natom)` row-major.
 * @param[in] adjustment Becke atomic-size adjustment parameters @f$ a_{AB} @f$, shape `(natom, natom)` row-major.
 * @param[in] niter Number of polynomial smoothing iterations (typically 3).
 * @param[out] out Normalized Becke partition weights of length `npoint`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_becke(const float * points, const int64_t * owners, int64_t npoint, const float * atoms, int64_t natom, const float * inv_dist, const float * adjustment, int64_t niter, float * out, int64_t nthreads);

/* integrals/contract.c */
/**
 * @brief Compute double-precision matrix-vector product @f$ y = A x @f$.
 * @param[in] matrix Input matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input vector @f$ x @f$, length `columns`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[out] output Output vector @f$ y @f$, length `rows`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_mv_d(const double * matrix, const double * vector, int64_t rows, int64_t columns, double * output, int64_t nthreads);
/**
 * @brief Compute mixed-precision matrix-vector product @f$ y = A x @f$ (float32 matrix, float64 vector/output).
 * @param[in] matrix Input single-precision matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input double-precision vector @f$ x @f$, length `columns`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[out] output Output double-precision vector @f$ y @f$, length `rows`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_mv_f(const float * matrix, const double * vector, int64_t rows, int64_t columns, double * output, int64_t nthreads);
/**
 * @brief Compute double-precision transposed matrix-vector product @f$ y = A^\top x @f$.
 *
 * Accumulates column blocks of width @p block in parallel without forming @f$ A^\top @f$.
 * @param[in] matrix Input matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input vector @f$ x @f$, length `rows`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[in] block Column tile width for parallelization.
 * @param[out] output Output vector @f$ y @f$, length `columns`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_mv_d(const double * matrix, const double * vector, int64_t rows, int64_t columns, int64_t block, double * output, int64_t nthreads);
/**
 * @brief Compute mixed-precision transposed matrix-vector product @f$ y = A^\top x @f$ (float32 matrix, float64 vector/output).
 *
 * Accumulates column blocks of width @p block in parallel without forming @f$ A^\top @f$.
 * @param[in] matrix Input single-precision matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input double-precision vector @f$ x @f$, length `rows`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[in] block Column tile width for parallelization.
 * @param[out] output Output double-precision vector @f$ y @f$, length `columns`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_mv_f(const float * matrix, const double * vector, int64_t rows, int64_t columns, int64_t block, double * output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed double matrices into full symmetric double matrices.
 * @param[in] packed Lower-triangular packed matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_d(const double * packed, int64_t count, int64_t size, double * output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed double matrices into full symmetric float32 matrices.
 * @param[in] packed Lower-triangular packed double matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric float32 matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_f(const double * packed, int64_t count, int64_t size, float * output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed float32 matrices into full symmetric float32 matrices.
 * @param[in] packed Lower-triangular packed float32 matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric float32 matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_ff(const float * packed, int64_t count, int64_t size, float * output, int64_t nthreads);
/**
 * @brief Contract a 4-center ERI tensor with a density matrix to form the exchange matrix.
 *
 * Computes @f$ K_{ij} = \sum_{kl} (ik|jl) D_{kl} @f$ in double precision.
 * @param[in] eri Four-center electron repulsion integrals @f$ (ik|jl) @f$ in chemist's notation, shape `(n, n, n, n)` row-major.
 * @param[in] density Density matrix @f$ D_{kl} @f$, shape `(n, n)` row-major.
 * @param[in] n Number of AO basis functions.
 * @param[out] output Exchange matrix @f$ K_{ij} @f$, shape `(n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ex_tensor(const double * eri, const double * density, int64_t n, double * output, int64_t nthreads);
/**
 * @brief Build Coulomb matrices @f$ J_c @f$ for a stack of density matrices from an in-core 4-center ERI tensor.
 *
 * Computes @f$ J_{c, \mu\nu} = \sum_{\lambda\sigma} (\mu\nu|\lambda\sigma) D_{c, \lambda\sigma} @f$ via `dgemm`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] eri Four-center ERI tensor, shape `(n * n, n * n)` row-major.
 * @param[in] dm Stack of density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Output Coulomb matrices @f$ J_c @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_conv_coul(const void * blas, const double * eri, const double * dm, int64_t cnt, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Build exchange matrices @f$ K_c @f$ for a stack of density matrices from an in-core 4-center ERI tensor.
 *
 * Calls `gdft_ex_tensor` for each density matrix @f$ D_c @f$ in the stack.
 * @param[in] eri Four-center ERI tensor, shape `(n, n, n, n)` row-major.
 * @param[in] dm Stack of density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Output exchange matrices @f$ K_c @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_conv_k(const double * eri, const double * dm, int64_t cnt, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Build exchange matrices for non-symmetric transition products @f$ T_c = L R_c^\top @f$ from an in-core ERI tensor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] eri Four-center ERI tensor, shape `(n, n, n, n)` row-major.
 * @param[in] left Left factor matrix @f$ L @f$, shape `(n, k)` row-major.
 * @param[in] right Stack of right factor matrices @f$ R_c @f$, shape `(cnt, n, k)` row-major.
 * @param[in] cnt Number of right-hand factor matrices.
 * @param[in] n Number of AO basis functions.
 * @param[in] k Inner contraction dimension (e.g. number of occupied MOs).
 * @param[out] out Output transition exchange matrices @f$ K(L R_c^\top) @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_conv_tk(const void * blas, const double * eri, const double * left, const double * right, int64_t cnt, int64_t n, int64_t k, double * out, int64_t nthreads);
/**
 * @brief Compute density-fitted Coulomb fitting coefficients and @f$ J @f$ matrices for a density stack.
 *
 * Supports both full orthogonalized factor storage `(nfit, n, n)` and packed raw 3-center storage `(naux, n*(n+1)/2)` with metric inverse @f$ V^{-1} = R R^\top @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] storage Stored float32 3-center integrals or orthogonalized fitting factors.
 * @param[in] naux Number of auxiliary functions (or `nfit` for full storage).
 * @param[in] n Number of AO basis functions.
 * @param[in] pack Non-zero if `storage` is packed raw 3-center integrals; 0 if full orthogonalized factors.
 * @param[in] rm12 Metric inverse square root @f$ R @f$ such that @f$ R R^\top = V^{-1} @f$, shape `(roots, nfit)`, used when `pack != 0`.
 * @param[in] roots Row count of `rm12` (auxiliary count for packed storage).
 * @param[in] nfit Column count of `rm12` (fitting mode count).
 * @param[in] dm Stack of AO density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[out] coeffs_out Optional output fitting coefficients, shape `(cnt, rows)`, or `NULL`.
 * @param[out] coul Optional output Coulomb matrices @f$ J_c @f$, shape `(cnt, n, n)` row-major, or `NULL`.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 */
void gdft_df_coul(const void * blas, const float * storage, int64_t naux, int64_t n, int64_t pack, const float * rm12, int64_t roots, int64_t nfit, const double * dm, int64_t cnt, double * coeffs_out, double * coul, int64_t nthreads);
/**
 * @brief Transform packed 3-center integrals into unpacked orthogonalized density-fitting factors.
 *
 * Computes @f$ B_{k, \mu\nu} = \sum_P R_{Pk} (P|\mu\nu) @f$ via `sgemm` and unpacks lower triangles to full symmetric `(nfit, n, n)` tensors.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] storage Packed lower-triangular 3-center integrals @f$ (P|\mu\nu) @f$, shape `(naux, n*(n+1)/2)`.
 * @param[in] rm12 Metric inverse square-root factor @f$ R @f$, shape `(naux, nfit)` row-major.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[out] facs Output full symmetric fitting factors @f$ B @f$, shape `(nfit, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_df_facs(const void * blas, const float * storage, const float * rm12, int64_t naux, int64_t nfit, int64_t n, float * facs, int64_t nthreads);
/**
 * @brief Compute direct and transposed MO-basis exchange contractions in single precision with double accumulation.
 *
 * Evaluates @f$ D_{c, ia} = \sum_{P, j, b} B^{\text{oo}}_{P, ij} T_{c, jb} B^{\text{vv}}_{P, ba} @f$ and @f$ X_{c, ia} = \sum_{P, j, b} B^{\text{ov}}_{P, ib} T^\top_{c, bj} B^{\text{ov}}_{P, ja} @f$ in auxiliary chunks.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of auxiliary fitting modes.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] n Number of AO basis functions.
 * @param[in] count Number of trial vectors.
 * @param[in] occupied_occupied Occupied-occupied fitting factors @f$ B^{\text{oo}} @f$, shape `(naux, o, o)`.
 * @param[in] occupied_virtual Occupied-virtual fitting factors @f$ B^{\text{ov}} @f$, shape `(naux, o, v)`.
 * @param[in] trial Trial vectors @f$ T @f$, shape `(count, o, v)` row-major.
 * @param[in] virtual_virtual Optional virtual-virtual fitting factors @f$ B^{\text{vv}} @f$, shape `(naux, v, v)`, or `NULL` to build from `full`.
 * @param[in] full Full AO fitting factors @f$ B @f$, shape `(naux, n, n)`, used if `virtual_virtual == NULL`.
 * @param[in] virtual_ Virtual MO coefficients, shape `(n, v)` row-major, used if `virtual_virtual == NULL`.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] direct Direct exchange contraction output, shape `(count, o, v)` in double precision.
 * @param[out] transposed Transposed exchange contraction output, shape `(count, o, v)` in double precision.
 * @return 0 on success, or non-zero if scratch allocation fails.
 */
int gdft_mo_exf(const void * blas, int64_t naux, int64_t o, int64_t v, int64_t n, int64_t count, const float * occupied_occupied, const float * occupied_virtual, const float * trial, const float * virtual_virtual, const float * full, const float * virtual_, int64_t chunk, int nthreads, double * direct, double * transposed);
/**
 * @brief Compute single-precision transposed matrix product @f$ \text{out} = r^\top x @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] r Left matrix @f$ r @f$, shape `(naux, nfit)` row-major.
 * @param[in] x Right matrix @f$ x @f$, shape `(naux, m)` row-major.
 * @param[in] naux Shared inner dimension.
 * @param[in] nfit Number of output rows (columns of `r`).
 * @param[in] m Number of output columns (columns of `x`).
 * @param[out] out Output matrix @f$ r^\top x @f$, shape `(nfit, m)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_trans_mul(const void * blas, const float * r, const float * x, int64_t naux, int64_t nfit, int64_t m, float * out, int64_t nthreads);
/**
 * @brief Factorize the symmetric Coulomb metric @f$ V @f$ into a float32 inverse square-root factor @f$ R @f$.
 *
 * Applies Jacobi equilibration @f$ d_i = V_{ii}^{-1/2} @f$, takes the eigendecomposition and drops eigenvalues @f$ \le \text{tol} \cdot \lambda_{\max} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] metric Symmetric positive-(semi)definite Coulomb metric @f$ V @f$ in double precision, shape `(n, n)` row-major.
 * @param[in] n Number of auxiliary basis functions.
 * @param[in] tol Relative eigenvalue cutoff threshold for linear dependence.
 * @param[out] fac Output float32 factor @f$ R @f$ such that @f$ R R^\top \approx V^{-1} @f$, shape `(n, nfit)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 * @return Number of retained fitting columns `nfit`, or `0` on failure.
 */
int64_t gdft_met_ifac(const void * blas, const double * metric, int64_t n, double tol, float * fac, int64_t nthreads);
/**
 * @brief Transpose the leading two dimensions of a 3D double-precision array `(a, b, c) -> (b, a, c)`.
 * @param[in] vals Input array, shape `(a, b, c)` row-major.
 * @param[in] a First dimension size.
 * @param[in] b Second dimension size.
 * @param[in] c Trailing contiguous slice length.
 * @param[out] out Transposed output array, shape `(b, a, c)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_ld_d(const double * vals, int64_t a, int64_t b, int64_t c, double * out, int64_t nthreads);
/**
 * @brief Transpose the leading two dimensions of a 3D float32 array `(a, b, c) -> (b, a, c)`.
 * @param[in] vals Input array, shape `(a, b, c)` row-major.
 * @param[in] a First dimension size.
 * @param[in] b Second dimension size.
 * @param[in] c Trailing contiguous slice length.
 * @param[out] out Transposed output array, shape `(b, a, c)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_ld_f(const float * vals, int64_t a, int64_t b, int64_t c, float * out, int64_t nthreads);
/**
 * @brief Density-fitted exchange for non-symmetric transition products @f$ T_c = L R_c^\top @f$.
 *
 * Evaluates @f$ K_c = \sum_P (B_P L)(B_P R_c)^\top @f$ with float32 products and a double running sum.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] facs Fitting factors @f$ B_P @f$, shape `(nfit, n, n)`, each symmetric.
 * @param[in] nfit Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] left Left factor @f$ L @f$, shape `(n, k)`.
 * @param[in] k Inner contraction dimension.
 * @param[in] right Right factors @f$ R_c @f$, shape `(cnt, n, k)`.
 * @param[in] cnt Number of right factors.
 * @param[in] blk Auxiliary block size per worker.
 * @param[out] out Transition exchange matrices, shape `(cnt, n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return 0 on success, 1 if scratch allocation fails.
 */
int gdft_df_tk(const void * blas, const float * facs, int64_t nfit, int64_t n, const float * left, int64_t k, const float * right, int64_t cnt, int64_t blk, double * out, int64_t nthreads);

/**
 * @brief Weights of the density-fitted Coulomb and exchange nuclear gradient.
 *
 * The derivative of the fitted two-electron energy is @f$ \sum_P W_{P\mu\nu} \partial(P|\mu\nu) - \tfrac12 \sum_{PQ} M_{PQ} \partial V_{PQ} @f$.
 * Contract @p wts with `gdft_3c_grad` and @p met with `gdft_metric_grad`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] facs Fitting factors from `gdft_df_facs`, shape `(nfit, n, n)`.
 * @param[in] rm12 Metric factor from `gdft_met_ifac`, shape `(naux, nfit)`.
 * @param[in] dens AO density @f$ D @f$, shape `(n, n)`.
 * @param[in] occ Occupied factor @f$ L @f$ with @f$ D = L L^\top @f$, shape `(n, no)`; unused when @p hyb_x is zero.
 * @param[in] hyb_x Exact-exchange fraction.
 * @param[out] coeff Fitting coefficients, length `naux`.
 * @param[out] wts Three-center weights, shape `(naux, n, n)`; unused when @p hyb_x is zero (pass @p coeff and @p dens to `gdft_3c_grad`).
 * @param[out] met Two-center weights @f$ M @f$, shape `(naux, naux)`.
 * @return 0 on success, 1 if scratch allocation fails.
 */
int gdft_df_gwts(const void * blas, const float * facs, const float * rm12, int64_t naux, int64_t nfit, int64_t n, const float * dens, const float * occ, int64_t no, float hyb_x, float * coeff, float * wts, double * met, int64_t nthreads);

/* integrals/fit.c */
/**
 * @brief Zeroed, 2 MiB-aligned buffer for large tensors, first touched in parallel; release with `free`.
 * @param[in] bytes Requested size.
 * @return The buffer, or NULL when allocation fails.
 */
void *gdft_big_alloc(size_t bytes);

/**
 * @brief Build the fitted factors of a molecule: metric, three-center integrals, inverse root and transform.
 *
 * Auxiliary shells follow the orbital shells in @p bas, and @p offs continues through them (`nbas + 1` entries).
 * @param[in] fn2 libcint two-center integral; @p w2 its work size.
 * @param[in] fn3 libcint three-center integral; @p opt3 and @p w3 its optimizer and work size.
 * @param[in] norb Number of orbital shells.
 * @param[in] schwarz Orbital shell-pair Schwarz bounds, shape `(norb, norb)`.
 * @param[in] tol Three-center screening threshold.
 * @param[in] met_tol Relative eigenvalue cutoff of the metric.
 * @param[out] rm12 Metric factor, caller-allocated `(naux, naux)`.
 * @param[out] facs Fitting factors, caller-allocated `(naux, n, n)`; the first `nfit` slices are written.
 * @return Number of fitting modes `nfit`, 0 on failure.
 */
int64_t gdft_df_make(const void * blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3, const int64_t * offs, int64_t norb, const double * schwarz, double tol, double met_tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, float * rm12, float * facs, int64_t nthreads);

/**
 * @brief Add the fitted Coulomb and exchange nuclear gradient.
 *
 * @param[in] fn3 Three-center first-derivative integral (`int3c2e_ip1_sph`); @p opt3, @p w3 its optimizer and work size.
 * @param[in] fn2 Two-center first-derivative integral (`int2c2e_ip1_sph`); @p w2 its work size.
 * @param[in] facs,rm12,nfit Output of `gdft_df_make`.
 * @param[in] dens AO density @f$ D @f$, shape `(n, n)`.
 * @param[in] occ Occupied factor @f$ L @f$ with @f$ D = L L^\top @f$, shape `(n, no)`.
 * @param[in] hyb_x Exact-exchange fraction.
 * @param[in] tol Derivative screening threshold.
 * @param[in,out] grad Nuclear gradient, shape `(natm, 3)`, accumulated.
 * @return 0 on success, 1 on allocation failure.
 */
int gdft_df_grad(const void * blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2, const float * facs, const float * rm12, int64_t nfit, const int64_t * offs, int64_t norb, const double * schwarz, const double * dens, const float * occ, int64_t no, double hyb_x, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, double * grad, int64_t nthreads);

/* integrals/df_hess.c */
/**
 * @brief Accumulate one auxiliary block of density-fitted Coulomb derivative terms for the Hessian.
 *
 * Contracts the 3-center integral first derivatives @f$ (\nabla \mu\nu | P) @f$ with density and fitting coefficients, exploiting translational invariance @f$ (\mu\nu | \nabla P) = -(\nabla \mu\nu | P) - (\mu \nabla\nu | P) @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] nb Number of auxiliary functions in this block `[b0, b0 + nb)`.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] b0 Starting global auxiliary index of this block.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] first First-derivative 3-center integrals @f$ (\partial_x \mu\nu | P) @f$, shape `(3, n, n, nb)` row-major.
 * @param[in] second_unused Unused parameter retained for interface symmetry (may be `NULL`).
 * @param[in] dens Symmetric AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] coeff Coulomb fitting coefficients @f$ c_P @f$ for this block, length `nb`.
 * @param[in] owners Atom owner index for each auxiliary function in the block, length `nb`.
 * @param[in,out] proj Accumulated AO-projected Coulomb derivative @f$ \sum_P (\partial_x \mu\nu | P) c_P @f$, shape `(3, n, n)`.
 * @param[out] df_orb Orbital-pair derivative contractions @f$ \sum_\nu D_{\mu\nu} (\partial_x \mu\nu | P) @f$, shape `(3, n, naux)`.
 * @param[out] df_aux Auxiliary derivative sums @f$ -2 \sum_\mu \text{df\_orb}[x, \mu, P] @f$, shape `(3, naux)`.
 * @param[in,out] aux_coul Atom-resolved auxiliary Coulomb derivative matrices, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_jblk(const void * blas, int64_t n, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * first, const float * second_unused, const float * dens, const float * coeff, const int64_t * owners, float * proj, float * df_orb, float * df_aux, float * aux_coul);
/**
 * @brief Accumulate one auxiliary block of density-fitted exchange derivative intermediates.
 *
 * Contracts @f$ (\partial_x \mu\nu | P) @f$ with occupied MO coefficients @f$ C_{\mu i} @f$ and Cholesky/fitted factors @f$ B_{P \mu i} @f$ into half-transformed intermediates, auxiliary-pair tensors, and orbital/atom exchange gradient parts.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs in this spin channel.
 * @param[in] nb Number of auxiliary functions in this block `[b0, b0 + nb)`.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] b0 Starting global auxiliary index of this block.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] first First-derivative 3-center integrals, shape `(3, n, n, nb)` row-major.
 * @param[in] second_unused Unused parameter retained for interface symmetry (may be `NULL`).
 * @param[in] occ Occupied MO coefficients @f$ C_{\mu i} @f$, shape `(n, o)` row-major.
 * @param[in] df_blk Fitted 3-center block @f$ B_{P\mu i} @f$, shape `(nb, n, o)` row-major.
 * @param[in] owners Atom owner index for each auxiliary function in the block, length `nb`.
 * @param[in] function_atoms Atom owner index for each AO basis function, length `n`.
 * @param[out] half Half-transformed derivative integrals, shape `(3, naux, n, o)`.
 * @param[out] aux_pairs Occupied-pair derivative integrals, shape `(3, naux, o, o)`.
 * @param[in,out] orb_part Accumulated AO-orbital exchange derivative contribution, shape `(3, n, n)`.
 * @param[in,out] atom_part Accumulated atom-resolved exchange derivative contribution, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_chacc(const void * blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * first, const float * second_unused, const float * occ, const float * df_blk, const int64_t * owners, const int64_t * function_atoms, float * half, float * aux_pairs, float * orb_part, float * atom_part);
/**
 * @brief Assemble the nuclear exchange-matrix derivative @f$ \partial K / \partial R_{Ax} @f$ for one spin channel.
 *
 * Combines `atom_part`, `orb_part` for functions on atom @f$ A @f$, and the auxiliary metric-derivative contraction @f$ (\partial_x V_{PQ}) B_{Q\mu i} @f$, then symmetrizes the resulting AO matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs in this spin channel.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] metric Auxiliary metric first-derivative matrices @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] df Fitted 3-center tensor @f$ B_{P\mu i} @f$, shape `(naux, n, o)`.
 * @param[in] atom_part Atom-resolved exchange derivative part, shape `(natom, 3, n, n)`.
 * @param[in] orb_part Orbital-resolved exchange derivative part, shape `(3, n, n)`.
 * @param[in] function_atoms Atom owner index for each AO function, length `n`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[out] out Assembled symmetric exchange derivatives @f$ \partial K / \partial R_{Ax} @f$, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_chd(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads, const float * metric, const float * df, const float * atom_part, const float * orb_part, const int64_t * function_atoms, const int64_t * aux_atm, float * out);
/**
 * @brief Accumulate two-center auxiliary metric second-derivative contributions into the nuclear Hessian.
 *
 * Contracts @f$ \text{same}_{c, P, Q} @f$ and @f$ \text{mixed}_{c, P, Q} @f$ with fitting weight products @f$ W_{PQ} @f$ into the diagonal-atom and off-diagonal-atom Cartesian blocks of @p hess.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[in] same Same-center metric second-derivative tensor, shape `(9, naux, naux)`.
 * @param[in] mixed Mixed-center metric second-derivative tensor, shape `(9, naux, naux)`.
 * @param[in] weights Symmetric auxiliary pair weights @f$ W_{PQ} @f$, shape `(naux, naux)`.
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)` row-major.
 * @return 0 on success.
 */
int gdft_df_mhess(int64_t naux, int64_t natom, int nthreads, const int64_t * aux_atm, const float * same, const float * mixed, const float * weights, double * hess);
/**
 * @brief Assemble nuclear Coulomb derivatives @f$ \partial J / \partial R_{Ax} @f$ and the Coulomb fitting-response Gram matrix.
 *
 * Forms the auxiliary response vectors @f$ R_{Ax, P} @f$, transforms by @f$ V^{-1/2} @f$ (`rm12`), updates @p coul_out via @f$ B \cdot R @f$, subtracts symmetrized AO projections, and computes @f$ G_{Ax, By} = \sum_k \tilde{R}_{Ax, k} \tilde{R}_{By, k} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes (columns of `rm12`).
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] rm12 Inverse square root of the auxiliary metric @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] facs Coulomb fitting factors @f$ B_{k, \mu\nu} @f$, shape `(nfit, n * n)`.
 * @param[in] metric_deriv Auxiliary metric first derivatives @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] coeff Coulomb fitting coefficients @f$ c_P @f$, length `naux`.
 * @param[in] df_orb Orbital Coulomb derivative sums from `gdft_df_jblk`, shape `(3, n, naux)`.
 * @param[in] df_aux Auxiliary Coulomb derivative sums from `gdft_df_jblk`, shape `(3, naux)`.
 * @param[in] projected AO-projected Coulomb derivatives, shape `(3, n, n)`.
 * @param[in] aux_coul Auxiliary Coulomb derivative contribution, shape `(natom, 3, n, n)`.
 * @param[in] function_atoms Atom owner index for each AO function, length `n`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[out] coul_out Assembled Coulomb derivative matrices @f$ \partial J / \partial R_{Ax} @f$, shape `(natom, 3, n, n)`.
 * @param[out] gram_out Coulomb fitting-response Gram matrix, shape `(natom, natom, 3, 3)` row-major.
 * @return 0 on success.
 */
int gdft_df_jd(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t natom, int nthreads, const float * rm12, const float * facs, const float * metric_deriv, const float * coeff, const float * df_orb, const float * df_aux, const float * projected, const float * aux_coul, const int64_t * function_atoms, const int64_t * aux_atm, float * coul_out, double * gram_out);
/**
 * @brief Apply the nuclear derivative of the auxiliary metric @f$ V^x @f$ to a block of vectors.
 *
 * Computes @f$ (V^{Ax} v)_P = -\delta_{P \in A} (D_x v)_P - \sum_{Q \in A} D_x[Q, P] v_Q @f$ for all atoms @f$ A @f$ and Cartesian axes @f$ x @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] k Number of columns in @p vecs.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] metric Auxiliary metric first-derivative matrices @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] vecs Input auxiliary vectors @f$ v @f$, shape `(naux, k)` row-major.
 * @param[in] atoms Atom owner index for each auxiliary function, length `naux`.
 * @param[out] out Output metric-response tensor @f$ V^{Ax} v @f$, shape `(3 * natom, naux, k)` row-major.
 * @return 0 on success, or `1` if temporary allocation fails.
 */
int gdft_df_mresp(const void * blas, int64_t naux, int64_t k, int64_t natom, int nthreads, const float * metric, const float * vecs, const int64_t * atoms, float * out);
/**
 * @brief Compute the exchange fitting-response Gram matrix @f$ G_{Ax, By} = \sum_{ij} \mathbf{f}^{Ax}_{ij} \cdot \mathbf{f}^{By}_{ij} @f$.
 *
 * Evaluates occupied-pair fitting responses in blocks of size @p block along @f$ i @f$ without materializing the full @f$ (3 N_{\text{at}}, N_{\text{fit}}, o, o) @f$ tensor, accumulating @f$ G = F F^\top @f$ via `ssyrk`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] natom Number of atoms.
 * @param[in] block Block size along the first occupied index @f$ i @f$.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] root Auxiliary metric inverse square root @f$ R @f$ (@f$ R R^\top = V^{-1} @f$), shape `(naux, nfit)`.
 * @param[in] metric Auxiliary metric first derivatives @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] half Half-transformed 3-center derivatives, shape `(3, naux, n, o)`.
 * @param[in] pairs Occupied-pair 3-center derivatives, shape `(3, naux, o, o)`.
 * @param[in] coeff Occupied-pair fitting coefficients @f$ c_{P ij} @f$, shape `(naux, o, o)`.
 * @param[in] occ Occupied MO coefficients @f$ C_{\mu i} @f$, shape `(n, o)`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[in] function_atoms Atom owner index for each AO function, length `n`.
 * @param[out] gram Symmetric exchange fitting-response Gram matrix, shape `(3 * natom, 3 * natom)` row-major.
 * @return 0 on success, or `1` if temporary allocation fails.
 */
int gdft_df_gram(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t o, int64_t natom, int64_t block, int nthreads, const float * root, const float * metric, const float * half, const float * pairs, const float * coeff, const float * occ, const int64_t * aux_atm, const int64_t * function_atoms, float * gram);
/**
 * @brief Accumulate 3-center and 2-center density-fitted second-derivative contributions into the nuclear Hessian.
 *
 * Reduces per-atom-pair and per-range second-derivative blocks (`same`, `pair`, `mixed`, `auxiliary`) contracted with @p weights across threads into @p hess.
 * @param[in] size Leading dimension (number of AO or auxiliary functions) for the contraction blocks.
 * @param[in] block Block size along the primary index.
 * @param[in] atom_count Number of atoms.
 * @param[in] range_count Number of contiguous atom-owned basis ranges.
 * @param[in] nthreads Number of worker threads.
 * @param[in] function_atoms Atom owner index per function, length `size`.
 * @param[in] range_atoms Atom index per range, length `range_count`.
 * @param[in] range_starts Start function index per range, length `range_count`.
 * @param[in] range_stops Exclusive stop function index per range, length `range_count`.
 * @param[in] weights Contraction density/fitting weights.
 * @param[in] same Same-center second-derivative integral blocks.
 * @param[in] pair Pair-center second-derivative integral blocks.
 * @param[in] mixed Mixed-center second-derivative integral blocks.
 * @param[in] auxiliary Auxiliary second-derivative contribution blocks.
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atom_count, atom_count, 3, 3)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_df_hess2(int64_t size, int64_t block, int64_t atom_count, int64_t range_count, int nthreads, const int64_t * function_atoms, const int64_t * range_atoms, const int64_t * range_starts, const int64_t * range_stops, const float * weights, const float * same, const float * pair, const float * mixed, const float * auxiliary, double * hess);

/* integrals/ecp.c */
/**
 * @brief Evaluate real spherical harmonics @f$ Y_{\ell m}(\hat{\mathbf{r}}) @f$ without Condon-Shortley phase.
 *
 * Computes @f$ Y_{\ell m} @f$ for @f$ m = -\ell, \dots, +\ell @f$ on unit direction vectors @p dirs using associated Legendre recurrences, optionally scaled by quadrature weights @p ang_wt.
 * @param[in] angular_momentum Angular momentum quantum number @f$ \ell \in [0, 20] @f$.
 * @param[in] dirs Unit direction vectors on the sphere, shape `(count, 3)` row-major.
 * @param[in] count Number of angular quadrature points.
 * @param[in] ang_wt Optional angular quadrature weights of length `count`, or `NULL` for unscaled harmonics.
 * @param[out] output Real spherical harmonic values, shape `(count, 2 * angular_momentum + 1)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_harm(int64_t angular_momentum, const double * dirs, int64_t count, const double * ang_wt, double * output, int64_t nthreads);
/**
 * @brief Generate 3D Cartesian quadrature points for active radial shells around an ECP center.
 *
 * Computes @f$ \mathbf{r}_{s, g} = \mathbf{R}_C + r_s \hat{\mathbf{u}}_g @f$ in bohr for each radial shell @f$ s @f$ and angular direction @f$ g @f$.
 * @param[in] center ECP atomic center coordinates in bohr, length 3.
 * @param[in] radii Active radial shell radii @f$ r_s @f$ in bohr, length `nsh`.
 * @param[in] dirs Unit angular quadrature directions @f$ \hat{\mathbf{u}}_g @f$, shape `(nang, 3)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per radial shell.
 * @param[out] output Quadrature point coordinates in bohr, shape `(nsh * nang, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_points(const double * center, const double * radii, const double * dirs, int64_t nsh, int64_t nang, double * output, int64_t nthreads);
/**
 * @brief Screen and compact radial ECP quadrature shells above a strength threshold.
 *
 * Retains radial shells where either @f$ |U_{\text{loc}}(r_s)| > \text{screening} @f$ or any projected channel @f$ |U_\ell(r_s)| > \text{screening} @f$, packing surviving radii, weights, and channel strengths.
 * @param[in] radii Radial grid points @f$ r_s @f$ in bohr, length `npts`.
 * @param[in] rad_wt Radial quadrature weights, length `npts`.
 * @param[in] npts Total number of radial grid points.
 * @param[in] local Local ECP radial potential values @f$ U_{\text{loc}}(r_s) @f$, length `npts`.
 * @param[in] proj Projected ECP radial channel values @f$ U_\ell(r_s) @f$, shape `(nch, npts)` row-major.
 * @param[in] nch Number of non-local angular momentum channels.
 * @param[in] screening Magnitude screening threshold.
 * @param[out] shell_radii Compacted active radial shell radii, length at most `npts`.
 * @param[out] shell_weights Compacted active radial quadrature weights, length at most `npts`.
 * @param[out] loc_str Compacted local potential strengths, length at most `npts`.
 * @param[out] active Per-shell flag (`1` if `|local| > screening`, else `0`), length at most `npts`.
 * @param[out] str Compacted projected channel strengths, shape `(nact, nch)` row-major.
 * @param[in] nthreads Thread count parameter (unused; loop is serial).
 * @return Number of surviving active radial shells (`nact`).
 */
int64_t gdft_ecp_act(const double * radii, const double * rad_wt, int64_t npts, const double * local, const double * proj, int64_t nch, double screening, double * shell_radii, double * shell_weights, double * loc_str, int8_t * active, double * str, int64_t nthreads);
/**
 * @brief Evaluate Gaussian-expanded local and projected radial ECP potentials on a radial grid.
 *
 * Accumulates @f$ U_\ell(r) = \sum_k d_k r^{n_k - 2} e^{-\zeta_k r^2} @f$ into @p local for @f$ \ell = \text{local\_angular} @f$ and into @p proj for each channel in @p channels.
 * @param[in] angular Angular momentum @f$ \ell_k @f$ of each Gaussian ECP term, length `term_count`.
 * @param[in] powers Radial power @f$ n_k @f$ of each term (contributes @f$ r^{n_k - 2} @f$), length `term_count`.
 * @param[in] expn Gaussian exponents @f$ \zeta_k @f$ in bohr@f$^{-2}@f$, length `term_count`.
 * @param[in] coeff Expansion coefficients @f$ d_k @f$ in Hartree, length `term_count`.
 * @param[in] term_count Number of Gaussian ECP terms.
 * @param[in] radii Radial grid distances @f$ r @f$ in bohr, length `npts`.
 * @param[in] npts Number of radial points.
 * @param[in] local_angular Angular momentum index designated as the local ECP channel.
 * @param[in] channels Non-local channel angular momenta to evaluate, length `nch`.
 * @param[in] nch Number of non-local channels.
 * @param[out] local Evaluated local potential @f$ U_{\text{loc}}(r) @f$, length `npts`.
 * @param[out] proj Evaluated non-local channel potentials @f$ U_\ell(r) @f$, shape `(nch, npts)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_radial(const int64_t * angular, const int64_t * powers, const double * expn, const double * coeff, int64_t term_count, const double * radii, int64_t npts, int64_t local_angular, const int64_t * channels, int64_t nch, double * local, double * proj, int64_t nthreads);
/**
 * @brief Scatter selected AO basis value/derivative rows into full-basis grid arrays.
 *
 * Copies `values[ord, row, :]` into `output[ord, indices[row], :]` for each derivative order and selected basis function.
 * @param[in] values Compact AO values, shape `(order_count, selected, points)` row-major.
 * @param[in] indices Global AO indices for each selected row, length `selected`.
 * @param[in] order_count Number of derivative components/orders.
 * @param[in] selected Number of selected AO functions.
 * @param[in] n Total number of AO basis functions.
 * @param[in] points Number of quadrature points per function.
 * @param[out] output Zero-initialized full AO value tensor, shape `(order_count, n, points)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_scatter(const double * values, const int64_t * indices, int64_t order_count, int64_t selected, int64_t n, int64_t points, double * output, int64_t nthreads);
/**
 * @brief Accumulate one ECP center's quadrature contribution into the AO core Hamiltonian.
 *
 * Integrates local @f$ w_s U_{\text{loc}}(r_s) \sum_g w_g \chi_\mu \chi_\nu @f$ and projected @f$ w_s U_\ell(r_s) \sum_m (\sum_g w_g \chi_\mu Y_{\ell m})(\sum_{g'} w_{g'} \chi_\nu Y_{\ell m}) @f$ terms into @p matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO basis values at quadrature points, shape `(n, nsh * nang)` row-major.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths @f$ U_{\text{loc}}(r_s) @f$, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics @f$ w_g Y_{\ell m}(\hat{\mathbf{u}}_g) @f$, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] matrix AO ECP potential matrix in Hartree accumulated in place, shape `(n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_ecp_cmat(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * matrix, int64_t nthreads);
/**
 * @brief Symmetrize a square double-precision matrix in place.
 *
 * Replaces @f$ M_{ij} @f$ and @f$ M_{ji} @f$ with @f$ \tfrac{1}{2}(M_{ij} + M_{ji}) @f$ for all @f$ i < j @f$.
 * @param[in,out] matrix Square matrix of shape `(n, n)` row-major.
 * @param[in] n Matrix dimension.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_sym(double * matrix, int64_t n, int64_t nthreads);
/**
 * @brief Accumulate bra-derivative ECP quadrature gradient rows for one center.
 *
 * Computes @f$ \text{rows}_{\mu, x} \mathrel{-}= 2 \sum_{s, g} (\partial_x \chi_\mu) [w_s U_{\text{loc}} w_g (\chi^\top D)_g + \sum_{\ell m} w_s U_\ell (D Y_{\ell m}) Y_{\ell m}] @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO values and first derivatives `(phi, d_x, d_y, d_z)`, shape `(4, n, nsh * nang)`.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] rows Per-AO Cartesian gradient rows accumulated in place, shape `(n, 3)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_cgrad(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * density, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * rows, int64_t nthreads);
/**
 * @brief Evaluate first- and second-derivative AO ECP quadrature intermediates for one center.
 *
 * Computes @f$ \langle \partial_x \chi_\mu | U_{\text{ECP}} | \chi_\nu \rangle @f$ (`first_bra`), @f$ \langle \partial_x \chi_\mu | U_{\text{ECP}} | \partial_y \chi_\nu \rangle @f$ (`bra_ket`), and density-contracted diagonal second derivatives (`bra_bra`).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO values, first derivatives, and second derivatives (10 components), shape `(10, n, nsh * nang)`.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[out] first_bra First-bra ECP derivative matrices, shape `(3, n, n)` row-major.
 * @param[out] bra_ket Mixed bra-ket ECP second-derivative matrices, shape `(3, 3, n, n)` row-major.
 * @param[out] bra_bra Density-contracted bra-bra second-derivative rows, shape `(n, 9)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_chess(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * density, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * first_bra, double * bra_ket, double * bra_bra, int64_t nthreads);
/**
 * @brief Reduce per-AO ECP gradient rows into atomic Cartesian forces using translational invariance.
 *
 * Accumulates `rows[i, :]` onto non-center atoms `ao_atm[i] != center_atom` and assigns the negated total @f$ -\sum_{A \neq C} \mathbf{F}_A @f$ to `center_atom`.
 * @param[in] rows Per-AO gradient contributions from `gdft_ecp_cgrad`, shape `(n, 3)` row-major.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] center_atom Atom index of the ECP center.
 * @param[in,out] grad Nuclear ECP gradient in Hartree/bohr accumulated in place, shape `(natom, 3)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_agrad(const double * rows, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t center_atom, double * grad, int64_t nthreads);
/**
 * @brief Assemble one ECP center's nuclear Hessian and AO first-derivative matrices.
 *
 * Maps off-center `bra_bra` and density-weighted `bra_ket` terms into `hessian` and symmetrized off-center `first_bra` into `derivatives`, recovering the ECP center's rows and columns by translational invariance.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (unused).
 * @param[in] first_bra First-bra ECP derivative matrices from `gdft_ecp_chess`, shape `(3, n, n)`.
 * @param[in] bra_ket Mixed bra-ket second-derivative matrices from `gdft_ecp_chess`, shape `(3, 3, n, n)`.
 * @param[in] bra_bra Density-contracted bra-bra second-derivative rows from `gdft_ecp_chess`, shape `(n, 9)`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] center_atom Atom index of the ECP center.
 * @param[in,out] hessian Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)`.
 * @param[in,out] derivatives AO ECP first-derivative matrices accumulated in place, shape `(natom, 3, n, n)`.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_hprep(const void * blas, const double * first_bra, const double * bra_ket, const double * bra_bra, const double * density, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t center_atom, double * hessian, double * derivatives, int64_t nthreads);

/* integrals/fmm.c */
/**
 * @brief Compute 1D Obara-Saika multipole integral recurrence tables along all three Cartesian axes.
 * @param[in] first_center Bra Gaussian center coordinates in bohr, length 3.
 * @param[in] second_center Ket Gaussian center coordinates in bohr, length 3.
 * @param[in] expnd Multipole expansion center coordinates in bohr, length 3.
 * @param[in] first_exponent Bra primitive Gaussian exponent in bohr@f$^{-2}@f$.
 * @param[in] second_exponent Ket primitive Gaussian exponent in bohr@f$^{-2}@f$.
 * @param[in] first_power Maximum bra Cartesian angular momentum.
 * @param[in] second_power Maximum ket Cartesian angular momentum.
 * @param[in] order Maximum multipole order.
 * @param[out] tables 1D recurrence tables, shape `(3, order + 1, first_power + 1, second_power + 1)`.
 */
void gdft_axis_tbls(const double * first_center, const double * second_center, const double * expnd, double first_exponent, double second_exponent, int64_t first_power, int64_t second_power, int64_t order, double * tables);
/**
 * @brief Evaluate 8-lane SIMD McMurchie-Davidson @f$ 1/r @f$ interaction tensor recurrence levels.
 * @param[in] separation Vectorized 3D separation vectors @f$ \mathbf{R}_{\text{tgt}} - \mathbf{R}_{\text{src}} @f$, shape `(3, 8)`.
 * @param[in] comp Multi-index Cartesian component tuples `(lx, ly, lz)`, shape `(count, 3)`.
 * @param[in] lo Lower-order parent component indices for recurrence, shape `(count, 3)`.
 * @param[in] ld Stride/leading-order indices for recurrence, shape `(count, 3)`.
 * @param[in] count Number of Cartesian multipole components.
 * @param[in] maximum Maximum total multipole order.
 * @param[out] levels Recurrence tensor levels, shape `(maximum + 1, count, 8)`.
 */
void gdft_inter_lvls(const double (*separation)[8], const int64_t * comp, const int64_t * lo, const int64_t * ld, int64_t count, int64_t maximum, double * levels);
/**
 * @brief Find the minimum primitive Gaussian exponent for each AO shell.
 * @param[in] expn Packed primitive exponents across all shells.
 * @param[in] prim0 Starting primitive index per shell, length `nshells`.
 * @param[in] nprim Number of primitives per shell, length `nshells`.
 * @param[in] nshells Number of AO shells.
 * @param[out] out Minimum primitive exponent per shell, length `nshells`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_min_exp(const double * expn, const int64_t * prim0, const int64_t * nprim, int64_t nshells, double * out, int64_t nthreads);
/**
 * @brief Compute exponent-weighted Gaussian product centers for shell pairs.
 *
 * Evaluates @f$ \mathbf{P}_{st} = (\alpha_s \mathbf{R}_s + \alpha_t \mathbf{R}_t) / (\alpha_s + \alpha_t) @f$.
 * @param[in] centers Shell center coordinates in bohr, shape `(nshells, 3)`.
 * @param[in] first First shell index of each pair, length `npairs`.
 * @param[in] second Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] min_val Minimum exponent per shell from `gdft_min_exp`, length `nshells`.
 * @param[out] out Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_ctrs(const double * centers, const int64_t * first, const int64_t * second, int64_t npairs, const double * min_val, double * out, int64_t nthreads);
/**
 * @brief Contract shell-pair multipole moments with the AO density matrix to form pair multipole charges.
 * @param[in] moms Shell-pair AO multipole moments, shape `(npairs, max, max, cnt)`.
 * @param[in] first First shell index of each pair, length `npairs`.
 * @param[in] second Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] offs AO function offset per shell, length `nshells + 1`.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] max Maximum number of functions in a shell.
 * @param[in] cnt Number of multipole components per pair.
 * @param[out] output Contracted pair multipole charges, shape `(npairs, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_chgs(const double * moms, const int64_t * first, const int64_t * second, int64_t npairs, const int64_t * offs, const double * dens, int64_t n, int64_t max, int64_t cnt, double * output, int64_t nthreads);
/**
 * @brief Contract local FMM potentials with shell-pair multipole moments into the AO Coulomb matrix.
 * @param[in] moms Shell-pair AO multipole moments, shape `(npairs, max, max, cnt)`.
 * @param[in] first First shell index of each pair, length `npairs`.
 * @param[in] second Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] offs AO function offset per shell, length `nshells + 1`.
 * @param[in] vpot Local multipole potentials at pair centers, shape `(npairs, cnt)`.
 * @param[in,out] half AO Coulomb matrix accumulated in place, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] max Maximum number of functions in a shell.
 * @param[in] cnt Number of multipole components per pair.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_field(const double * moms, const int64_t * first, const int64_t * second, int64_t npairs, const int64_t * offs, const double * vpot, double * half, int64_t n, int64_t max, int64_t cnt, int64_t nthreads);
/**
 * @brief Project AO density onto near-field auxiliary blocks by shell-pair group.
 * @param[in] blks Precomputed near-field auxiliary 3-center integral blocks.
 * @param[in] blk0 Starting offset of each group in `blks`, length `ngroups`.
 * @param[in] first First shell index per pair.
 * @param[in] second Second shell index per pair.
 * @param[in] aux Auxiliary function count per group.
 * @param[in] order Pair ordering index per group.
 * @param[in] bnds Group pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] offs AO function offset per shell.
 * @param[in] origin Starting auxiliary index offset.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Projected auxiliary coefficients.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_near_proj(const double * blks, const int64_t * blk0, const int64_t * first, const int64_t * second, const int64_t * aux, const int64_t * order, const int64_t * bnds, int64_t ngroups, const int64_t * offs, int64_t origin, const double * dens, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Expand near-field auxiliary fitting coefficients back into the AO Coulomb matrix.
 * @param[in] blks Precomputed near-field auxiliary 3-center integral blocks.
 * @param[in] blk0 Starting offset of each group in `blks`, length `ngroups`.
 * @param[in] first First shell index per pair.
 * @param[in] second Second shell index per pair.
 * @param[in] aux Auxiliary function count per group.
 * @param[in] bnds Group pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] offs AO function offset per shell.
 * @param[in] origin Starting auxiliary index offset.
 * @param[in] coeff Auxiliary fitting coefficients.
 * @param[in,out] half AO Coulomb matrix accumulated in place, shape `(n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_near_field(const double * blks, const int64_t * blk0, const int64_t * first, const int64_t * second, const int64_t * aux, const int64_t * bnds, int64_t ngroups, const int64_t * offs, int64_t origin, const double * coeff, double * half, int64_t n, int64_t nthreads);
/**
 * @brief Traverse dual FMM octrees to build far-field (M2L) and near-field interaction lists.
 *
 * Classifies node pairs `(src, tgt)` by the multipole acceptance criterion @f$ (R_{\text{src}} + R_{\text{tgt}}) / |\mathbf{C}_{\text{src}} - \mathbf{C}_{\text{tgt}}| < \theta @f$.
 * @param[in] src_ctrs Source tree node centers in bohr.
 * @param[in] src_rad Source tree node bounding radii in bohr.
 * @param[in] src_children Source tree child index ranges.
 * @param[in] src_starts Source tree leaf start indices.
 * @param[in] src_stops Source tree leaf stop indices.
 * @param[in] src_ord Source tree leaf ordering.
 * @param[in] tgt_ctrs Target tree node centers in bohr.
 * @param[in] tgt_rad Target tree node bounding radii in bohr.
 * @param[in] tgt_children Target tree child index ranges.
 * @param[in] tgt_starts Target tree leaf start indices.
 * @param[in] tgt_stops Target tree leaf stop indices.
 * @param[in] tgt_ord Target tree leaf ordering.
 * @param[in] opening_ang FMM opening angle threshold @f$ \theta @f$.
 * @param[out] far_srcs Far-field source node indices.
 * @param[out] far_tgts Far-field target node indices.
 * @param[out] near_srcs Near-field source node indices.
 * @param[out] near_tgts Near-field target node indices.
 * @param[out] cnts Two-element array `[n_far, n_near]` giving interaction list lengths.
 */
void gdft_inter_lists(const double * src_ctrs, const double * src_rad, const int64_t * src_children, const int64_t * src_starts, const int64_t * src_stops, const int64_t * src_ord, const double * tgt_ctrs, const double * tgt_rad, const int64_t * tgt_children, const int64_t * tgt_starts, const int64_t * tgt_stops, const int64_t * tgt_ord, double opening_ang, int64_t * far_srcs, int64_t * far_tgts, int64_t * near_srcs, int64_t * near_tgts, int64_t * cnts);
/**
 * @brief Evaluate Cartesian multipole interaction tensors @f$ T^{(n)}(\mathbf{r}) @f$ for a batch of separation vectors.
 * @param[in] seps Separation vectors in bohr, shape `(items, 3)` row-major.
 * @param[in] items Number of separation vectors.
 * @param[in] max Maximum multipole order.
 * @param[in] comp Multi-index Cartesian component tuples, shape `(cnt, 3)`.
 * @param[in] lo Recurrence parent component indices, shape `(cnt, 3)`.
 * @param[in] ld Recurrence stride indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[out] out Evaluated interaction tensors, shape `(items, cnt)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_inter_tensor(const double * seps, int64_t items, int64_t max, const int64_t * comp, const int64_t * lo, const int64_t * ld, int64_t cnt, double * out, int64_t nthreads);
/**
 * @brief Evaluate Cartesian multipole moment integrals for AO Gaussian shell pairs.
 * @param[in] centers Shell center coordinates in bohr, shape `(nshell, 3)`.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] first First shell index per pair, length `npairs`.
 * @param[in] second Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] expnd Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] max Maximum spherical functions per shell.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$ for Taylor normalization.
 * @param[out] output Shell-pair multipole integrals, shape `(npairs, max, max, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_moms(const double * centers, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, const int64_t * first, const int64_t * second, int64_t npairs, const double * expnd, const int64_t * comp, int64_t cnt, int64_t order, int64_t max, const double * inv_fact, double * output, int64_t nthreads);
/**
 * @brief Compute nuclear gradient contributions from shell-pair multipole moments and local FMM fields.
 * @param[in] centers Shell center coordinates in bohr.
 * @param[in] ao_off AO function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] first First shell index per pair.
 * @param[in] second Second shell index per pair.
 * @param[in] npairs Number of shell pairs.
 * @param[in] expnd Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] vpot Local multipole potentials at pair centers, shape `(npairs, cnt)`.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] out Per-AO nuclear gradient rows, shape `(n, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pmom_grad(const double * centers, const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, const int64_t * first, const int64_t * second, int64_t npairs, const double * expnd, const int64_t * comp, int64_t cnt, int64_t order, const double * dens, int64_t n, const double * vpot, const double * inv_fact, double * out, int64_t nthreads);
/**
 * @brief Screen shell pairs by Gaussian overlap extent and compute pair bounding extents.
 * @param[in] centers Shell center coordinates in bohr.
 * @param[in] min_val Minimum exponent per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] first First shell index per pair, length `npairs`.
 * @param[in] second Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] pair_tol Overlap screening threshold.
 * @param[in] logarithm Logarithm of extent threshold.
 * @param[out] keep Per-pair keep flag (`1` or `0`), length `npairs`.
 * @param[out] extents Computed spatial extent per pair in bohr, length `npairs`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_scr(const double * centers, const double * min_val, const int64_t * momenta, const int64_t * first, const int64_t * second, int64_t npairs, double pair_tol, double logarithm, int8_t * keep, double * extents, int64_t nthreads);
/**
 * @brief Compute the maximum Gaussian basis extent per atom.
 * @param[in] min_val Minimum exponent per shell, length `nshells`.
 * @param[in] momenta Angular momentum per shell, length `nshells`.
 * @param[in] sh_atm Atom owner index per shell, length `nshells`.
 * @param[in] nshells Number of AO shells.
 * @param[in] logarithm Logarithm of extent threshold.
 * @param[in] natoms Number of atoms.
 * @param[out] extents Maximum basis extent per atom in bohr, length `natoms`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_atom_extents(const double * min_val, const int64_t * momenta, const int64_t * sh_atm, int64_t nshells, double logarithm, int64_t natoms, double * extents, int64_t nthreads);
/**
 * @brief Compute the inverse Cholesky factor @f$ L^{-\top} @f$ of a symmetric positive-definite metric matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dpotrf`, `dtrtri`).
 * @param[in] metric Symmetric positive-definite metric matrix, shape `(n, n)` row-major.
 * @param[in] n Matrix dimension.
 * @param[out] inv_fac Upper-triangular inverse Cholesky factor @f$ L^{-\top} @f$, shape `(n, n)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_met_ichol(const void * blas, const double * metric, int64_t n, double * inv_fac);
/**
 * @brief Accumulate auxiliary-fitted multipole moments onto atomic centers.
 * @param[in] coeff Auxiliary fitting coefficients, length `cnt`.
 * @param[in] moms Auxiliary multipole moments, shape `(cnt, comp)`.
 * @param[in] atoms Atom owner index per auxiliary function, length `cnt`.
 * @param[in] cnt Number of auxiliary functions.
 * @param[in] comp Number of multipole components.
 * @param[in] natoms Number of atoms.
 * @param[out] out Atomic multipole moments, shape `(natoms, comp)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_atom_srcs(const double * coeff, const double * moms, const int64_t * atoms, int64_t cnt, int64_t comp, int64_t natoms, double * out, int64_t nthreads);
/**
 * @brief Contract auxiliary multipole moments with atomic local potentials.
 * @param[in] moms Auxiliary multipole moments, shape `(cnt, comp)`.
 * @param[in] vpot Atomic local multipole potentials, shape `(natoms, comp)`.
 * @param[in] atoms Atom owner index per auxiliary function, length `cnt`.
 * @param[in] cnt Number of auxiliary functions.
 * @param[in] comp Number of multipole components.
 * @param[out] out Contracted auxiliary potential projections, length `cnt`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_gather_proj(const double * moms, const double * vpot, const int64_t * atoms, int64_t cnt, int64_t comp, double * out, int64_t nthreads);
/**
 * @brief Symmetrize a stack of square matrices in place/out: @f$ M_{\text{out}} = \tfrac{1}{2}(M + M^\top) @f$.
 * @param[in] half Input matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of matrices in the stack.
 * @param[in] n Matrix dimension.
 * @param[out] out Symmetrized output matrices, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sym_stack(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Sum rows `(cnt, wid)` into `(groups, wid)` by owner index in parallel.
 * @param[in] rows Input rows, shape `(cnt, wid)` row-major.
 * @param[in] owners Group owner index per row, length `cnt`.
 * @param[in] cnt Number of input rows.
 * @param[in] wid Row width.
 * @param[in] groups Number of output groups.
 * @param[out] out Group-summed output, shape `(groups, wid)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_group_rows(const double * rows, const int64_t * owners, int64_t cnt, int64_t wid, int64_t groups, double * out, int64_t nthreads);
/**
 * @brief Evaluate Cartesian multipole moments for single auxiliary/AO shells around their own centers.
 * @param[in] ao_off Function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] nshell Number of shells.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] output Shell multipole moments, shape `(nfunc, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_shell_moms(const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t * comp, int64_t cnt, int64_t order, const double * inv_fact, double * output, int64_t nthreads);
/**
 * @brief Compute nuclear gradient contributions from single-shell multipole moments and local potentials.
 * @param[in] ao_off Function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] nshell Number of shells.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] fitting Auxiliary fitting coefficients, length `nfunc`.
 * @param[in] vpot Local multipole potentials at shell centers.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] out Per-shell-function nuclear gradient rows, shape `(nfunc, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_mgrad(const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t * comp, int64_t cnt, int64_t order, const double * fitting, const double * vpot, const double * inv_fact, double * out, int64_t nthreads);
/**
 * @brief Translate multipole moments (M2M) by shift vectors @p sh and accumulate onto parent nodes.
 * @param[in] moms Child multipole moments, shape `(items, cnt)`.
 * @param[in] sh Translation shift vectors @f$ \mathbf{R}_{\text{child}} - \mathbf{R}_{\text{parent}} @f$ in bohr, shape `(items, 3)`.
 * @param[in] owners Parent node index for each child item, length `items`.
 * @param[in] items Number of child items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table for Taylor shift.
 * @param[in] cnt Number of multipole components.
 * @param[in,out] output Parent node multipole moments accumulated in place.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_moms(const double * moms, const double * sh, const int64_t * owners, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, double * output, int64_t nthreads);
/**
 * @brief Translate local multipole expansions (L2L) by shift vectors @p sh.
 * @param[in] locs Parent local expansions, shape `(items, cnt)`.
 * @param[in] sh Translation shift vectors in bohr, shape `(items, 3)`.
 * @param[in] items Number of items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table for Taylor shift.
 * @param[in] cnt Number of multipole components.
 * @param[out] output Translated local expansions, shape `(items, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_locs(const double * locs, const double * sh, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, double * output, int64_t nthreads);
/**
 * @brief Translate local multipole expansions (L2L) indexed by @p owners, optionally accumulating into @p output.
 * @param[in] locs Parent local expansions.
 * @param[in] sh Translation shift vectors in bohr, shape `(items, 3)`.
 * @param[in] owners Source parent node index for each item, length `items`.
 * @param[in] items Number of items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table.
 * @param[in] cnt Number of multipole components.
 * @param[in] acc Non-zero to accumulate (`+=`) into `output`; 0 to overwrite.
 * @param[in,out] output Output local expansions, shape `(items, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_locsi(const double * locs, const double * sh, const int64_t * owners, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, int64_t acc, double * output, int64_t nthreads);
/**
 * @brief Compute pairwise center shift vectors @f$ \mathbf{c}_{\text{first}[i]} - \mathbf{c}_{\text{second}[i]} @f$.
 * @param[in] centers Center coordinates in bohr, shape `(ncenters, 3)`.
 * @param[in] first First center indices, length `cnt`.
 * @param[in] second Second center indices, length `cnt`.
 * @param[in] cnt Number of pairs.
 * @param[out] out Shift vectors in bohr, shape `(cnt, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ctr_sh(const double * centers, const int64_t * first, const int64_t * second, int64_t cnt, double * out, int64_t nthreads);
/**
 * @brief Compute center shift vectors @f$ \mathbf{c}_{\text{first}[i]} - \text{second}_i @f$ against explicit target vectors.
 * @param[in] centers Source center coordinates in bohr, shape `(ncenters, 3)`.
 * @param[in] first Source center indices, length `cnt`.
 * @param[in] second Explicit target coordinates in bohr, shape `(cnt, 3)`.
 * @param[in] cnt Number of pairs.
 * @param[out] out Shift vectors in bohr, shape `(cnt, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ctr_shf(const double * centers, const int64_t * first, const double * second, int64_t cnt, double * out, int64_t nthreads);
/**
 * @brief Perform FMM far-field multipole-to-local (M2L) translations across the interaction list.
 * @param[in] bnds CSR-like interaction list bounds per target node, length `ntargets + 1`.
 * @param[in] ntargets Number of target FMM nodes.
 * @param[in] srcs Source node indices in the interaction list.
 * @param[in] node_moms Source node multipole moments, shape `(nsrc, cnt)`.
 * @param[in] src_ctrs Source node centers in bohr, shape `(nsrc, 3)`.
 * @param[in] tgt_ctrs Target node centers in bohr, shape `(ntargets, 3)`.
 * @param[in] tensor_comps Interaction tensor component multi-indices, shape `(tensor_cnt, 3)`.
 * @param[in] lo Recurrence parent component indices.
 * @param[in] ld Recurrence stride indices.
 * @param[in] tensor_cnt Number of interaction tensor components.
 * @param[in] max Maximum multipole order.
 * @param[in] sum_idx Component sum index table mapping `(alpha, beta) -> alpha + beta`.
 * @param[in] parity Sign parity factors @f$ (-1)^{|\alpha|} @f$.
 * @param[in] cnt Number of multipole components.
 * @param[in,out] node_locs Target node local expansions accumulated in place, shape `(ntargets, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_far(const int64_t * bnds, int64_t ntargets, const int64_t * srcs, const double * node_moms, const double * src_ctrs, const double * tgt_ctrs, const int64_t * tensor_comps, const int64_t * lo, const int64_t * ld, int64_t tensor_cnt, int64_t max, const int64_t * sum_idx, const double * parity, int64_t cnt, double * node_locs, int64_t nthreads);

/* integrals/shells.c */
/**
 * @brief Compute the maximum absolute density-matrix entry per AO shell pair.
 * @param[in] dm Stack of density matrices, shape `(count, n, n)` row-major.
 * @param[in] offsets AO function offset per shell, length `nshell + 1`.
 * @param[in] count Number of density matrices in `dm`.
 * @param[in] nshell Number of AO shells.
 * @param[in] n Total number of AO basis functions.
 * @param[out] output Maximum absolute value per shell pair, shape `(count, nshell, nshell)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_shell_maxima(const double * dm, const int64_t * offsets, int64_t count, int64_t nshell, int64_t n, double * output, int64_t nthreads);
/**
 * @brief Evaluate first nuclear derivatives of Gaussian-charge / point-charge 3-center integrals via libcint.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0` for none).
 * @param[out] elec Nuclear-gradient contributions on point charges, shape `(atoms, 3, tot_points)`.
 * @param[out] operators Nuclear-derivative AO operator matrices, shape `(atoms, 3, n, n)`.
 * @param[in] offs AO function offset per shell, length `nbas + 1`.
 * @param[in] sh_atm Atom owner index per AO shell, length `nbas`.
 * @param[in] point_owners Atom owner index per charge point, length `tot_points`.
 * @param[in] sh0 First shell index of each screened pair, length `npairs`.
 * @param[in] sh1 Second shell index of each screened pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block shell boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint `atm`/`bas`/`env` point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges in elementary charge units, length `tot_points`.
 * @param[in] n Number of AO basis functions.
 * @param[in] tot_points Total number of charge points.
 * @param[in] atoms Number of molecular atoms.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_q_deriv1(int64_t fn, int64_t opt, double * elec, double * operators, const int64_t * offs, const int64_t * sh_atm, const int64_t * point_owners, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t tot_points, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Accumulate second nuclear derivatives of point-charge/PCM-AO interactions into the Hessian via libcint.
 * @param[in] same_fn libcint 3-center second-derivative function ID (same-center).
 * @param[in] cross_fn libcint 3-center second-derivative function ID (cross-center).
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atoms, atoms, 3, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh_atm Atom owner index per AO shell.
 * @param[in] point_owners Atom owner index per charge point.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges, length `tot_points`.
 * @param[in] n Number of AO basis functions.
 * @param[in] atoms Number of molecular atoms.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_chg_hess(int64_t same_fn, int64_t cross_fn, double * hess, const int64_t * offs, const int64_t * sh_atm, const int64_t * point_owners, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate 3-center electrostatic potential integrals on point-charge blocks into a packed float32 matrix.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] out Packed AO-pair vs point-charge integral matrix, shape `(total_rows, cols)` float32.
 * @param[in] first_col Starting column offset in `out`.
 * @param[in] cols Total column stride of `out`.
 * @param[in] row_off Packed row offset per shell pair, length `npairs`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_chg_vpot(int64_t fn, int64_t opt, float * out, int64_t first_col, int64_t cols, const int64_t * row_off, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute AO-function and point-charge gradient rows from 3-center derivative integrals via libcint.
 * @param[in] fn libcint 3-center first-derivative integral function ID.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] fn_rows Per-AO gradient rows, shape `(n, 3)`.
 * @param[out] point_rows Per-point-charge gradient rows, shape `(tot_points, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges, length `tot_points`.
 * @param[in] n Number of AO basis functions.
 * @param[in] tot_points Total number of charge points.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_chg_grad(int64_t fn, int64_t opt, double * fn_rows, double * point_rows, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t tot_points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate integral-direct 4-center Coulomb (@f$ J @f$) and/or exchange (@f$ K @f$) matrices via libcint.
 *
 * Uses Schwarz quartet screening @f$ Q_{ij} Q_{kl} \max(|D|) > \text{tol} @f$ and 8-fold permutation symmetry without storing ERIs.
 * @param[in] fn libcint 4-center ERI function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[in] dj Density matrices for Coulomb builds, shape `(nj, n, n)` (or `NULL` if `nj == 0`).
 * @param[in] nj Number of Coulomb density matrices.
 * @param[in] dk Density (or left transition) matrices for exchange builds, shape `(nk, n, n)`.
 * @param[in] dkt Transposed density matrices for non-symmetric exchange (`general != 0`), shape `(nk, n, n)`, or `NULL`.
 * @param[in] nk Number of exchange density matrices.
 * @param[in] general Non-zero for non-symmetric transition density exchange; 0 for symmetric densities.
 * @param[in] n Number of AO basis functions.
 * @param[in] offs AO function offset per shell, length `nshell + 1`.
 * @param[in] schwarz Shell-pair Schwarz upper bounds @f$ \sqrt{(\mu\nu|\mu\nu)} @f$, shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz integral screening threshold.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[out] half Unsymmetrized output @f$ J @f$ and @f$ K @f$ half-matrices, shape `(nj + nk*(general?2:1), n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_direct_jk(int64_t fn, int64_t opt, int64_t wsize, const double * dj, int64_t nj, const double * dk, const double * dkt, int64_t nk, int64_t general, int64_t n, const int64_t * offs, const double * schwarz, int64_t nshell, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, double * half, int64_t nthreads);
/**
 * @brief Symmetrize a stack of half-contracted Fock matrices: @f$ \text{out} = \text{half} + \text{half}^\top @f$.
 * @param[in] half Unsymmetrized square matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of matrices.
 * @param[in] n Matrix dimension.
 * @param[out] out Symmetrized matrices, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sym_halves(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Sum a stack of square double-precision matrices into a single matrix.
 * @param[in] mats Input matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of matrices to sum.
 * @param[in] n Matrix dimension.
 * @param[out] tot Summed output matrix, shape `(n, n)` row-major.
 */
void gdft_sum_mats(const double * mats, int64_t cnt, int64_t n, double * tot);
/**
 * @brief Form transition density matrices @f$ T_c = L R_c^\top @f$ and their transposes @f$ T_c^\top @f$.
 * @param[in] left Left factor matrix @f$ L @f$, shape `(n, k)` row-major.
 * @param[in] right Stack of right factor matrices @f$ R_c @f$, shape `(cnt, n, k)` row-major.
 * @param[in] cnt Number of right-hand matrices.
 * @param[in] n Number of AO basis functions.
 * @param[in] k Inner contraction dimension.
 * @param[out] transitions Output transition matrices @f$ L R_c^\top @f$, shape `(cnt, n, n)`.
 * @param[out] trans Output transposed transition matrices @f$ R_c L^\top @f$, shape `(cnt, n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_dens(const double * left, const double * right, int64_t cnt, int64_t n, int64_t k, double * transitions, double * trans, int64_t nthreads);
/**
 * @brief Combine direct and transposed exchange halves: @f$ \text{out}_c = \text{half}_c^\top + \text{half}_{\text{cnt}+c} @f$.
 * @param[in] half Stacked direct and transposed exchange halves, shape `(2 * cnt, n, n)`.
 * @param[in] cnt Number of transition exchange matrices.
 * @param[in] n Matrix dimension.
 * @param[out] out Combined transition exchange matrices, shape `(cnt, n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_comb(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
/**
 * @brief Compute integral-direct nuclear derivatives @f$ \partial J / \partial R_{Ax} @f$ and @f$ \partial K / \partial R_{Ax} @f$ via libcint.
 * @param[in] fn libcint 4-center first-derivative ERI function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] coul_out Optional nuclear Coulomb derivative matrices @f$ \partial J / \partial R_{Ax} @f$, shape `(atoms, 3, n, n)`, or `NULL`.
 * @param[out] ex_out Optional nuclear exchange derivative matrices @f$ \partial K / \partial R_{Ax} @f$, shape `(spins, atoms, 3, n, n)`, or `NULL`.
 * @param[in] offs AO function offset per shell.
 * @param[in] dens Total AO density matrix for Coulomb, shape `(n, n)`.
 * @param[in] ex_dens Spin-resolved AO density matrices for exchange, shape `(spins, n, n)`.
 * @param[in] spins Number of spin channels.
 * @param[in] schwarz Shell-pair Schwarz bounds, shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] n Number of AO basis functions.
 * @param[in] atoms Number of atoms.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_eri_dfock(int64_t fn, int64_t opt, int64_t wsize, double * coul_out, double * ex_out, const int64_t * offs, const double * dens, const double * ex_dens, int64_t spins, const double * schwarz, int64_t nshell, double tol, int64_t n, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate 3-center AO-grid electrostatic potential integrals @f$ \langle \mu | |\mathbf{r} - \mathbf{r}_g|^{-1} | \nu \rangle @f$ via libcint.
 * @param[in] fn libcint integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] out Symmetric potential matrices at grid points, shape `(points, n, n)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] n Number of AO basis functions.
 * @param[in] points Number of grid points.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_grid_vpot(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, int64_t n, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Contract 3-center AO-grid integrals with AO density/operator vectors on the fly via libcint.
 * @param[in] fn libcint integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] out Contracted grid values, shape `(items, points)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] vecs AO density/operator matrices, shape `(items, n, n)`.
 * @param[in] items Number of matrices in `vecs`.
 * @param[in] n Number of AO basis functions.
 * @param[in] points Number of grid points.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_grid_ctr(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const double * vecs, int64_t items, int64_t n, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate nuclear gradient contributions from 3-center AO-grid derivative integrals via libcint.
 * @param[in] fn libcint first-derivative integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] out Nuclear gradient contributions, shape `(natm, 3)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] ao_sh AO shell index range.
 * @param[in] left Left density/response matrices.
 * @param[in] right Right density/response matrices.
 * @param[in] wts Grid weights, length `points`.
 * @param[in] mask Active point/shell mask.
 * @param[in] points Number of grid points.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_grid_grad(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * ao_sh, const double * left, const double * right, const double * wts, const int8_t * mask, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Assemble a 2-center 1-electron AO integral matrix (or multi-component tensor) via libcint.
 * @param[in] fn libcint 2-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Assembled integral matrix/tensor, shape `(comp, rows, cols)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] bra_shells Inclusive-exclusive bra shell range `[start, stop)`.
 * @param[in] ket_shells Inclusive-exclusive ket shell range `[start, stop)`.
 * @param[in] hermitian Symmetry flag (`1` for symmetric, `-1` for antisymmetric, `0` for general).
 * @param[in] comp Number of integral tensor components (e.g. `1`, `3`, `9`).
 * @param[in] rows Number of bra AO functions.
 * @param[in] cols Number of ket AO functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_int_mat(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * bra_shells, const int64_t * ket_shells, int64_t hermitian, int64_t comp, int64_t rows, int64_t cols, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Contract auxiliary metric derivative matrices with fitting coefficients for nuclear gradients.
 * @param[in] deriv 2-center auxiliary metric derivative matrices, shape `(3, naux, naux)`.
 * @param[in] coeff Auxiliary fitting coefficients, length `naux`.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[out] out Per-auxiliary-function gradient rows, shape `(naux, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_met_gcoeff(const double * deriv, const double * coeff, int64_t naux, double * out, int64_t nthreads);
/**
 * @brief Contract auxiliary metric derivative matrices with 2-center weight matrices for nuclear gradients.
 * @param[in] deriv 2-center auxiliary metric derivative matrices, shape `(3, naux, naux)`.
 * @param[in] wts Symmetric auxiliary pair weight matrix, shape `(naux, naux)`.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[out] out Per-auxiliary-function gradient rows, shape `(naux, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_metric_grad(const double * deriv, const double * wts, int64_t naux, double * out, int64_t nthreads);
/**
 * @brief Compute the Hellmann-Feynman nuclear-electron attraction gradient contribution via libcint.
 * @param[in] fn libcint nuclear-attraction derivative integral function ID.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Nuclear gradient contributions in Hartree/bohr, shape `(nparameters, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] dens Total AO density matrix, shape `(n, n)`.
 * @param[in] ao_sh AO shell range `[start, stop)`.
 * @param[in] n Number of AO basis functions.
 * @param[in] nparameters Number of nuclear centers.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_nuc_grad(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const float * dens, const int64_t * ao_sh, int64_t n, int64_t nparameters, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute integral-direct 4-center two-electron nuclear gradient via libcint.
 *
 * Contracts 4-center ERI first derivatives with Coulomb and exchange density-matrix pairs using Schwarz screening.
 * @param[in] fn libcint 4-center first-derivative ERI function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Two-electron nuclear gradient in Hartree/bohr, shape `(natm, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] coulomb_first First Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] coulomb_second Second Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] coulomb_weights Scalar prefactors per Coulomb pair, length `ncoulomb`.
 * @param[in] ncoulomb Number of Coulomb density pairs.
 * @param[in] exchange_first First exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] exchange_second Second exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] exchange_weights Scalar prefactors per exchange pair, length `nexchange`.
 * @param[in] nexchange Number of exchange density pairs.
 * @param[in] schwarz Shell-pair Schwarz bounds, shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] n Number of AO basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_rep_grad(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const double * coulomb_first, const double * coulomb_second, const double * coulomb_weights, int64_t ncoulomb, const double * exchange_first, const double * exchange_second, const double * exchange_weights, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute integral-direct 4-center two-electron nuclear Hessian via libcint.
 * @param[in] fn libcint 4-center second-derivative ERI function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Two-electron nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atoms, atoms, 3, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh_atm Atom owner index per AO shell, length `nshell`.
 * @param[in] second_pos Center index of the second derivative operator in the quartet.
 * @param[in] ket_sym Non-zero if ket shell pair symmetry can be exploited.
 * @param[in] coulomb_first First Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] coulomb_second Second Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] coulomb_weights Scalar prefactors per Coulomb pair, length `ncoulomb`.
 * @param[in] ncoulomb Number of Coulomb density pairs.
 * @param[in] exchange_first First exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] exchange_second Second exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] exchange_weights Scalar prefactors per exchange pair, length `nexchange`.
 * @param[in] nexchange Number of exchange density pairs.
 * @param[in] schwarz Shell-pair Schwarz bounds, shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] n Number of AO basis functions.
 * @param[in] atoms Number of molecular atoms.
 * @param[in] family_wt Weight multiplier for this second-derivative integral family.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_rep_hess(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh_atm, int64_t second_pos, int64_t ket_sym, const double * coulomb_first, const double * coulomb_second, const double * coulomb_weights, int64_t ncoulomb, const double * exchange_first, const double * exchange_second, const double * exchange_weights, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int64_t atoms, double family_wt, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute shell-pair Schwarz integral bounds @f$ Q_{ij} = \sqrt{\max_{a \in i, b \in j} (ab|ab)} @f$ via libcint.
 * @param[in] fn libcint 4-center ERI function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Symmetric Schwarz bound matrix @f$ Q_{ij} @f$, shape `(nshell, nshell)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] nshell Number of AO shells.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, int64_t nshell, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Assemble the full 4-center AO ERI tensor @f$ (\mu\nu|\lambda\sigma) @f$ in core via libcint.
 * @param[in] fn libcint 4-center ERI function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Four-center ERI tensor in chemist's notation, shape `(n, n, n, n)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per unique pair, length `npairs`.
 * @param[in] sh1 Second shell index per unique pair, length `npairs`.
 * @param[in] npairs Number of unique shell pairs.
 * @param[in] schwarz Shell-pair Schwarz bounds, shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] n Number of AO basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_eri(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const double * schwarz, int64_t nshell, double tol, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Generate upper-triangular shell-pair index lists `(i <= j)` for a range `[start, stop)`.
 * @param[in] start Inclusive starting shell index.
 * @param[in] stop Exclusive stopping shell index.
 * @param[out] first First shell index @f$ i @f$ of each pair.
 * @param[out] second Second shell index @f$ j @f$ of each pair.
 */
void gdft_shell_pairs(int64_t start, int64_t stop, int64_t * first, int64_t * second);
/**
 * @brief Compute prefix-sum starting offsets for contiguous 3-shell integral blocks.
 * @param[in] offs AO function offset per shell.
 * @param[in] first First shell index per block, length `cnt`.
 * @param[in] second Second shell index per block, length `cnt`.
 * @param[in] third Third shell index per block, length `cnt`.
 * @param[in] cnt Number of 3-shell blocks.
 * @param[out] starts Prefix-sum element offsets, length `cnt + 1`.
 * @return Total number of elements across all `cnt` blocks (`starts[cnt]`).
 */
int64_t gdft_blk_starts(const int64_t * offs, const int64_t * first, const int64_t * second, const int64_t * third, int64_t cnt, int64_t * starts);
/**
 * @brief Populate libcint `atm`/`bas`/`env` entries for blocks of Gaussian-smeared point charges.
 * @param[in] base Base libcint `env` array to copy.
 * @param[in] len Length of `base` in doubles.
 * @param[in] points Charge point coordinates in bohr, shape `(npoints, 3)`.
 * @param[in] npoints Number of charge points.
 * @param[in] expn Gaussian smearing exponents per point, length `npoints`.
 * @param[in] groups Number of point groups.
 * @param[in] cnt_slot libcint `bas` slot index for primitive count.
 * @param[in] pointer_slot libcint `env` slot offset for coordinates.
 * @param[in] expo_slot libcint `env` slot offset for exponents.
 * @param[out] out Populated libcint environment buffer.
 */
void gdft_chg_params(const double * base, int64_t len, const double * points, int64_t npoints, const double * expn, int64_t groups, int64_t cnt_slot, int64_t pointer_slot, int64_t expo_slot, double * out);
/**
 * @brief Screen AO shell pairs by Gaussian overlap exponent criterion and compute packed row offsets.
 * @param[in] offs AO function offset per shell.
 * @param[in] shells Number of AO shells.
 * @param[in] tol Overlap exponent screening cutoff.
 * @param[out] first Surviving first shell indices.
 * @param[out] second Surviving second shell indices.
 * @param[out] row_off Packed AO-pair row offsets, length `npairs`.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @return Number of surviving shell pairs.
 */
int64_t gdft_scr_pairs(const int64_t * offs, int64_t shells, double tol, int64_t * first, int64_t * second, int64_t * row_off, int * atm, int64_t natm, int * bas, int64_t nbas, double * env);
/**
 * @brief Expand surviving shell pairs into flat AO index pairs `(ao0, ao1)` and off-diagonal symmetry multipliers.
 * @param[in] offs AO function offset per shell.
 * @param[in] first First shell index per pair, length `npairs`.
 * @param[in] second Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[out] ao0 First AO index per flat row.
 * @param[out] ao1 Second AO index per flat row.
 * @param[out] off_diag Symmetry factor (`2.0f` if `ao0 != ao1`, `1.0f` on diagonal) per flat row.
 */
void gdft_row_fns(const int64_t * offs, const int64_t * first, const int64_t * second, int64_t npairs, int64_t * ao0, int64_t * ao1, float * off_diag);
/**
 * @brief Filter shell pairs against density-matrix block maxima above @p tol.
 * @param[in] dens AO density matrix, shape `(n, n)` float32.
 * @param[in] offs AO function offset per shell.
 * @param[in] n Number of AO basis functions.
 * @param[in] first Candidate first shell indices, length `npairs`.
 * @param[in] second Candidate second shell indices, length `npairs`.
 * @param[in] npairs Number of candidate shell pairs.
 * @param[in] tol Density-matrix magnitude screening threshold.
 * @param[out] kept_first Surviving first shell indices.
 * @param[out] kept_second Surviving second shell indices.
 * @param[out] row_off Packed AO-pair row offsets for surviving pairs.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return Number of surviving active shell pairs.
 */
int64_t gdft_act_pairs(const float * dens, const int64_t * offs, int64_t n, const int64_t * first, const int64_t * second, int64_t npairs, double tol, int64_t * kept_first, int64_t * kept_second, int64_t * row_off, int64_t nthreads);
/**
 * @brief Pack AO matrices into symmetry-weighted flat pair vectors for surface/grid contraction.
 * @param[in] mats Input square AO matrices, shape `(cnt, n, n)` float32.
 * @param[in] cnt Number of matrices.
 * @param[in] n Number of AO basis functions.
 * @param[in] ao0 First AO index per packed row, length `rows`.
 * @param[in] ao1 Second AO index per packed row, length `rows`.
 * @param[in] off_diag Off-diagonal symmetry multipliers (`1.0f` or `2.0f`), length `rows`.
 * @param[in] rows Number of packed AO pairs.
 * @param[out] pack Packed pair vectors, shape `(cnt, rows)` float32.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pack_rows(const float * mats, int64_t cnt, int64_t n, const int64_t * ao0, const int64_t * ao1, const float * off_diag, int64_t rows, float * pack, int64_t nthreads);
/**
 * @brief Contract packed AO-pair densities with 3-center surface integrals to evaluate electrostatic potentials.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] pack Packed AO-pair densities, shape `(cnt, rows)` float32.
 * @param[in] cnt Number of density matrices.
 * @param[in] ints 3-center AO-pair vs surface-point integrals, shape `(rows, points)` float32.
 * @param[in] rows Number of packed AO pairs.
 * @param[in] points Number of surface points in this block.
 * @param[in] start Starting column offset in `out`.
 * @param[in] tot Total number of surface points (leading stride of `out`).
 * @param[out] out Evaluated potentials at surface points, shape `(cnt, tot)` float32.
 */
void gdft_surf_vpot(const void * blas, const float * pack, int64_t cnt, const float * ints, int64_t rows, int64_t points, int64_t start, int64_t tot, float * out);
/**
 * @brief Contract surface weights/charges with 3-center surface integrals into packed AO-pair rows.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] wts Surface charge/weight vectors, shape `(cnt, tot)` float32.
 * @param[in] cnt Number of charge vectors.
 * @param[in] tot Total number of surface points.
 * @param[in] start Starting point offset for this block.
 * @param[in] ints 3-center AO-pair vs surface-point integrals, shape `(rows, points)` float32.
 * @param[in] rows Number of packed AO pairs.
 * @param[in] points Number of surface points in this block.
 * @param[in] acc Non-zero to accumulate (`+=`) into `pack`; 0 to zero-initialize first.
 * @param[in,out] pack Packed AO-pair Fock/potential rows, shape `(cnt, rows)` float32.
 */
void gdft_surf_rows(const void * blas, const float * wts, int64_t cnt, int64_t tot, int64_t start, const float * ints, int64_t rows, int64_t points, int64_t acc, float * pack);
/**
 * @brief Scatter packed AO-pair rows back into symmetric full square float32 AO matrices.
 * @param[in] pack Packed AO-pair rows, shape `(cnt, rows)` float32.
 * @param[in] cnt Number of matrices.
 * @param[in] rows Number of packed AO pairs.
 * @param[in] ao0 First AO index per packed row, length `rows`.
 * @param[in] ao1 Second AO index per packed row, length `rows`.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Symmetric full AO matrices, shape `(cnt, n, n)` float32.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_scatter_rows(const float * pack, int64_t cnt, int64_t rows, const int64_t * ao0, const int64_t * ao1, int64_t n, float * out, int64_t nthreads);
/**
 * @brief Evaluate near-field 3-center auxiliary integral blocks for grouped shell pairs via libcint.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Packed 3-center integral blocks.
 * @param[in] blk0 Starting offset of each group in `out`, length `ngroups`.
 * @param[in] bnds Group shell-pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] sh0 First AO shell index per pair.
 * @param[in] sh1 Second AO shell index per pair.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)` per group.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_blks(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * blk0, const int64_t * bnds, int64_t ngroups, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute nuclear gradient contributions from near-field 3-center derivative integrals via libcint.
 * @param[in] fn libcint 3-center first-derivative integral function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Per-atom nuclear gradient contributions, shape `(natm, 3)`.
 * @param[in] bnds Group shell-pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] sh0 First AO shell index per pair.
 * @param[in] sh1 Second AO shell index per pair.
 * @param[in] aux_sh Auxiliary shell range per group.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] aux_origin Starting global auxiliary function offset.
 * @param[in] coeff Auxiliary fitting coefficients.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_blk_grad(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * bnds, int64_t ngroups, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, const int64_t * offs, int64_t aux_origin, const double * coeff, const double * dens, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Contract 3-center derivative integrals with 3-center density/fitting weights via libcint.
 * @param[in] fn libcint 3-center first-derivative integral function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Nuclear gradient contributions, shape `(natm, 3)`.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] sh0 First AO shell index per pair, length `npairs`.
 * @param[in] sh1 Second AO shell index per pair, length `npairs`.
 * @param[in] npairs Number of AO shell pairs.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)`.
 * @param[in] wts 3-center contraction weights, shape `(naux, n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_wts(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * aux_sh, const double * wts, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate full unpacked 3-center integrals `(comp, n, n, naux)` in float32 via libcint.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Full 3-center integral tensor, shape `(comp, n, n, naux)` float32.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] sh0 First AO shell index per pair, length `npairs`.
 * @param[in] sh1 Second AO shell index per pair, length `npairs`.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)`.
 * @param[in] npairs Number of AO shell pairs.
 * @param[in] comp Number of integral components.
 * @param[in] n Number of AO basis functions.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_full(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, int64_t npairs, int64_t comp, int64_t n, int64_t naux, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Evaluate screened 3-center derivative integrals into `(comp, n, n, naux)` float32 via libcint.
 * @param[in] fn libcint 3-center derivative integral function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out 3-center derivative integral tensor, shape `(comp, n, n, naux)` float32.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] ao_sh AO shell range `[start, stop)`.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)`.
 * @param[in] comp Number of derivative components.
 * @param[in] n Number of AO basis functions.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[in] pair_symmetry Non-zero to evaluate upper-triangular AO shell pairs only.
 * @param[in] schwarz AO shell-pair Schwarz bounds.
 * @param[in] aux_bounds Auxiliary shell Schwarz bounds.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_deriv(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * ao_sh, const int64_t * aux_sh, int64_t comp, int64_t n, int64_t naux, int64_t pair_symmetry, const float * schwarz, const float * aux_bounds, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Mirror upper-triangular AO indices in a 3-center tensor `(comp, n, n, naux)` to lower-triangular entries.
 * @param[in,out] out 3-center tensor mirrored in place, shape `(comp, n, n, naux)` float32.
 * @param[in] comp Number of components.
 * @param[in] n Number of AO basis functions.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[in] trans_axes Non-zero to transpose 3x3 Hessian axis pairs `(a, b) -> (b, a)` when mirroring.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_mirror(float * out, int64_t comp, int64_t n, int64_t naux, int64_t trans_axes, int64_t nthreads);
/**
 * @brief Evaluate screened 3-center integrals into packed lower-triangular `(naux, stride)` float32 storage via libcint.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Packed lower-triangular 3-center integrals, shape `(naux, stride)` float32.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] sh0 First AO shell index per pair, length `npairs`.
 * @param[in] sh1 Second AO shell index per pair, length `npairs`.
 * @param[in] npairs Number of AO shell pairs.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)`.
 * @param[in] stride Packed orbital-pair row stride (`n * (n + 1) / 2`).
 * @param[in] pair_bounds AO shell-pair Schwarz bounds, length `npairs`.
 * @param[in] aux_bounds Auxiliary shell Schwarz bounds.
 * @param[in] tol Schwarz screening threshold.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * aux_sh, int64_t stride, const float * pair_bounds, const float * aux_bounds, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute orbital and auxiliary nuclear gradient rows from 3-center derivative integrals via libcint.
 * @param[in] fn libcint 3-center first-derivative integral function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[in] offs AO/auxiliary function offset per shell.
 * @param[in] ao_sh AO shell range `[start, stop)`.
 * @param[in] aux_sh Auxiliary shell range `[start, stop)`.
 * @param[in] wts Auxiliary-orbital 3-center contraction weights.
 * @param[in] coeff Coulomb auxiliary fitting coefficients.
 * @param[in] dens AO density matrix, shape `(nao, nao)`.
 * @param[in] nao Number of AO basis functions.
 * @param[in] schwarz AO shell-pair Schwarz bounds.
 * @param[in] tol Schwarz screening threshold.
 * @param[out] orb_rows Per-AO-shell gradient rows, shape `(norb_sh, 3)` float32.
 * @param[out] aux_rows Per-auxiliary-shell gradient rows, shape `(naux_sh, 3)` float32.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_grad(int64_t fn, int64_t opt, int64_t wsize, const int64_t * offs, const int64_t * ao_sh, const int64_t * aux_sh, const float * wts, const float * coeff, const float * dens, int64_t nao, const float * schwarz, double tol, float * orb_rows, float * aux_rows, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Query the maximum per-call libcint scratch buffer size (in doubles) across all basis shells.
 * @param[in] fn libcint integral function identifier.
 * @param[in] ctrs Number of shell centers (2, 3, or 4).
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @return Maximum required work buffer length in doubles.
 */
int64_t gdft_query_work(int64_t fn, int64_t ctrs, int * atm, int64_t natm, int * bas, int64_t nbas, double * env);

/* integrals/x2c.c */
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
void gdft_x2c_ham(const void * blas, const double * ovlp, const double * kin, const double * nuc, const double * rel_vpot, int64_t n, double light_speed, double tol, double * out, int64_t nthreads);

/* nddo.c */
/**
 * @brief Compute the PM7 D3-style pairwise dispersion energy and Cartesian gradient.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] constants Pointer to `DispersionConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[out] gradient Dispersion nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return Dispersion energy in Hartree.
 */
float gdft_disp(const void * atoms, const void * constants, const float * coordinates, float * gradient);
/**
 * @brief Compute the PM7 hydrogen-bond correction energy and numerical Cartesian gradient.
 * @param[in] sites Pointer to the `Sites` hydrogen-bonding site descriptor.
 * @param[in] constants Pointer to `BondConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[out] gradient Hydrogen-bond nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return Hydrogen-bond correction energy in Hartree.
 */
float gdft_hbonds(const void * sites, const void * constants, const float * coordinates, float * gradient);
/**
 * @brief Compute NDDO two-center one-electron core matrix, two-electron repulsion blocks, and monopoles.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] settings Pointer to `PairSettings` integral parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] core_matrix One-electron core Hamiltonian matrix in Hartree, shape `(norb, norb)`.
 * @param[out] repulsion Packed two-center two-electron repulsion integrals.
 * @param[out] monopoles Pairwise core-core monopole values, shape `(natom, natom)`.
 */
void gdft_pair_ints(const void * atoms, const void * settings, const float * coordinates, int nthreads, float * core_matrix, float * repulsion, float * monopoles);
/**
 * @brief Build the NDDO two-electron Fock contribution (Coulomb and exchange) from packed repulsion integrals.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] total Total AO density matrices, shape `(sets, norb, norb)`.
 * @param[in] spin Spin-resolved AO density matrices (or same as `total` for restricted).
 * @param[in] repulsion Packed two-center two-electron repulsion integrals from `gdft_pair_ints`.
 * @param[in] sets Number of density/Fock matrix sets.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Two-electron Fock matrices in Hartree, shape `(sets, norb, norb)`.
 */
void gdft_coul_ex(const void * atoms, const float * total, const float * spin, const float * repulsion, int64_t sets, int nthreads, float * output);
/**
 * @brief Evaluate the PM7 pairwise core-core repulsion energy.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] constants Pointer to `CoreConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] monopoles Pairwise monopole integrals from `gdft_pair_ints`, shape `(natom, natom)`.
 * @return Total core-core repulsion energy in Hartree.
 */
float gdft_core_rep(const void * atoms, const void * constants, const float * coordinates, const float * monopoles);
/**
 * @brief Compute the NDDO electronic + core-repulsion nuclear gradient.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] settings Pointer to `PairSettings` integral parameters.
 * @param[in] constants Pointer to `CoreConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] total Total AO density matrix, shape `(norb, norb)`.
 * @param[in] spin Spin-resolved AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] spins Number of spin channels (1 or 2).
 * @param[in] spin_weight Exchange spin-channel weight factor.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] gradient Nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 */
void gdft_pair_grad(const void * atoms, const void * settings, const void * constants, const float * coordinates, const float * total, const float * spin, int64_t spins, float spin_weight, int nthreads, float * gradient);
/**
 * @brief Run a full PM7 semiempirical SCF single-point calculation (and optional gradient).
 *
 * Builds geometry integrals, runs SCF with DIIS and stability checks, and writes energy, densities, MO coefficients, orbital energies, Fock matrices, dipole, and gradient.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] restart Optional initial AO density matrices for restart, shape `(spins, norb, norb)`, or `NULL`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] summary Scalar summary array (energy in Hartree at index 0, etc.).
 * @param[out] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[out] coefficients Converged MO coefficients, shape `(spins, norb, norb)`.
 * @param[out] orbital_energies MO eigenvalues in Hartree, shape `(spins, norb)`.
 * @param[out] fock Converged AO Fock matrices, shape `(spins, norb, norb)`.
 * @param[out] dip Molecular dipole moment in atomic units, length 3.
 * @param[out] grad Optional nuclear gradient in Hartree/bohr, shape `(natom, 3)`, or `NULL`.
 * @param[out] converged Convergence flag (`1` if converged, `0` otherwise).
 * @param[out] iterations Number of SCF iterations performed.
 */
void gdft_pm7_run(const void * model, const float * coordinates, const float * restart, int nthreads, float * summary, float * densities, float * coefficients, float * orbital_energies, float * fock, float * dip, float * grad, int64_t * converged, int64_t * iterations);
/**
 * @brief Compute the PM7 semi-numerical Cartesian nuclear Hessian.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] hessian Symmetrized Cartesian Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)`.
 */
void gdft_pm7_hess(const void * model, const float * coordinates, const float * densities, int nthreads, float * hessian);
/**
 * @brief Perform a PM7 wavefunction stability-check orbital rotation along the lowest Hessian mode.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] coefficients Current MO coefficients, shape `(spins, norb, norb)`.
 * @param[in] orbital_energies Current MO eigenvalues in Hartree, shape `(spins, norb)`.
 * @param[in] angle Orbital rotation angle in radians.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rotated Rotated MO coefficients, shape `(spins, norb, norb)`.
 * @return Lowest stability Hessian eigenvalue (curvature) in Hartree.
 */
float gdft_pm7_lrot(const void * model, const float * coordinates, const float * coefficients, const float * orbital_energies, float angle, int nthreads, float * rotated);
/**
 * @brief Assemble the PM7 Fock matrix from core, repulsion, and density matrices.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] matrix One-electron core Hamiltonian matrix, shape `(norb, norb)`.
 * @param[in] repulsion Packed two-center repulsion integrals.
 * @param[in] densities AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] fock Assembled AO Fock matrices in Hartree, shape `(spins, norb, norb)`.
 */
void gdft_pm7_fock(const void * model, const float * matrix, const float * repulsion, const float * densities, int nthreads, float * fock);
/**
 * @brief Compute the total PM7 nuclear gradient for a given density matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] grad Total PM7 nuclear gradient in Hartree/bohr, shape `(natom, 3)`.
 */
void gdft_pm7_grad(const void * model, const float * coordinates, const float * densities, int nthreads, float * grad);
/**
 * @brief Add PM7 one-center core energies @f$ U_{ss}, U_{pp}, U_{dd} @f$ to the diagonal of the core matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in,out] matrix Core Hamiltonian matrix updated in place, shape `(norb, norb)`.
 */
void gdft_pm7_1c(const void * model, float * matrix);
/**
 * @brief Transform diatomic NDDO integrals from the local diatomic frame into the molecular Cartesian frame.
 * @param[in] displacement Internuclear displacement vector @f$ \mathbf{R}_B - \mathbf{R}_A @f$, length 3.
 * @param[in] distance Internuclear distance @f$ R_{AB} @f$ in bohr.
 * @param[in] width Orbital block width on the center.
 * @param[in] forms Orbital angular-momentum/form descriptors.
 * @param[out] out Local-to-molecular frame rotation matrix, shape `(width, width)`.
 */
void gdft_loc_frame(const float * displacement, float distance, int64_t width, const float * forms, float * out);

/* pcm.c */
/**
 * @brief Compute per-point PCM single-layer Coulomb forces between surface charges.
 *
 * Evaluates @f$ \mathbf{F}_i = \sum_j (q^{(1)}_i q^{(2)}_j + q^{(2)}_i q^{(1)}_j) \nabla_i G_{ij} @f$ for Gaussian-smeared PCM surface tesserae.
 * @param[in] points Cavity surface tesserae coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_i @f$ in bohr@f$^{-1}@f$, length `n`.
 * @param[in] first First surface charge/potential vector @f$ q^{(1)} @f$, length `n`.
 * @param[in] second Second surface charge/potential vector @f$ q^{(2)} @f$, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Per-point force vectors, shape `(n, 3)` row-major.
 */
void gdft_coul_frc(const float * points, const float * expn, const float * first, const float * second, int64_t n, int nthreads, float * out);
/**
 * @brief Compute per-point PCM double-layer forces between surface charges and dipoles.
 * @param[in] points Cavity surface tesserae coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)` row-major.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] first First surface vector, length `n`.
 * @param[in] second Second surface vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Per-point double-layer force vectors, shape `(n, 3)` row-major.
 */
void gdft_dl_frc(const float * points, const float * normals, const float * expn, const float * first, const float * second, int64_t n, int nthreads, float * out);
/**
 * @brief Accumulate second-derivative PCM Coulomb operator contributions into the nuclear Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each surface point, length `n`.
 * @param[in] first First surface charge vector, length `n`.
 * @param[in] second Second surface charge vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_coul_hess(const float * points, const float * expn, const int64_t * owners, const float * first, const float * second, int64_t n, int64_t natom, int nthreads, float * out);
/**
 * @brief Accumulate second-derivative PCM double-layer operator contributions into the nuclear Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each surface point, length `n`.
 * @param[in] first First surface vector, length `n`.
 * @param[in] second Second surface vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_dl_hess(const float * points, const float * normals, const float * expn, const int64_t * owners, const float * first, const float * second, int64_t n, int64_t natom, int nthreads, float * out);
/**
 * @brief Compute the LU factorization of the PCM system matrix via `sgetrf`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgetrf`).
 * @param[in] n Number of cavity surface points (matrix dimension).
 * @param[in] mat PCM system matrix, shape `(n, n)` row-major.
 * @param[out] facs LU factors overwritten in place, shape `(n, n)`.
 * @param[out] pivots Pivot indices from `sgetrf`, length `n`.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_pcm_fac(const void * blas, int64_t n, const float * mat, float * facs, int64_t * pivots);
/**
 * @brief Solve a linear system using LU factors from `gdft_pcm_fac` via `sgetrs`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgetrs`).
 * @param[in] n Matrix dimension.
 * @param[in] count Number of right-hand side columns.
 * @param[in] facs LU factors from `gdft_pcm_fac`, shape `(n, n)`.
 * @param[in] pivots Pivot indices from `gdft_pcm_fac`, length `n`.
 * @param[in,out] right Right-hand side matrix overwritten with solution, shape `(count, n)` or `(n, count)`.
 * @param[in] trans Non-zero to solve @f$ A x = b @f$ (`N`); 0 to solve transposed @f$ A^\top x = b @f$ (`T`).
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_pcm_solve(const void * blas, int64_t n, int64_t count, const float * facs, const int64_t * pivots, float * right, int64_t trans);
/**
 * @brief Evaluate the Gaussian-smeared nuclear electrostatic potential at PCM cavity points.
 *
 * Computes @f$ V_{\text{nuc}}(\mathbf{r}_p) = \sum_A Z_A \operatorname{erf}(\zeta_p r_{pA}) / r_{pA} @f$ in Hartree/@f$e@f$.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_p @f$, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Nuclear electrostatic potential at each point, length `npoint`.
 */
void gdft_nuc_vpot(const float * points, const float * expn, const float * ctrs, const float * chgs, int64_t npoint, int64_t natom, int nthreads, float * out);
/**
 * @brief Compute nuclear and cavity-point forces from the nuclear-PCM interaction.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] wts Apparent surface charge weights @f$ q_p @f$, length `npoint`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[out] atom_rows Forces on nuclei, shape `(natom, 3)` row-major.
 * @param[out] point_rows Forces on cavity points, shape `(npoint, 3)` row-major.
 */
void gdft_nuc_frc(const float * points, const float * expn, const float * ctrs, const float * chgs, const float * wts, int64_t npoint, int64_t natom, float * atom_rows, float * point_rows);
/**
 * @brief Evaluate first nuclear derivatives of the nuclear electrostatic potential at cavity points.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] owners Parent atom index for each cavity point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges, length `natom`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Nuclear potential derivatives @f$ \partial V_p / \partial R_{Ax} @f$, shape `(3 * natom, npoint)`.
 */
void gdft_nuc_v1(const float * points, const float * expn, const int64_t * owners, const float * ctrs, const float * chgs, int64_t npoint, int64_t natom, int nthreads, float * out);
/**
 * @brief Accumulate second nuclear derivatives of the nuclear-PCM interaction into the Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] owners Parent atom index for each cavity point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges, length `natom`.
 * @param[in] wts Apparent surface charge weights, length `npoint`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_nuc_vh(const float * points, const float * expn, const int64_t * owners, const float * ctrs, const float * chgs, const float * wts, int64_t npoint, int64_t natom, int nthreads, float * out);
/**
 * @brief Build the Gaussian-smeared PCM single-layer Coulomb matrix @f$ S_{ij} @f$.
 *
 * Evaluates @f$ S_{ij} = \operatorname{erf}(\xi_{ij} r_{ij}) / r_{ij} @f$ off-diagonal and @f$ \sqrt{2/\pi}\,\zeta_i / \text{sw}_i @f$ on the diagonal.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_i @f$, length `n`.
 * @param[in] sw Switching function values @f$ F_i @f$ (SWIG/ISWIG), length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Symmetric Coulomb matrix @f$ S @f$, shape `(n, n)` row-major.
 */
void gdft_coul_op(const float * points, const float * expn, const float * sw, int64_t n, int nthreads, float * output);
/**
 * @brief Build the Gaussian-smeared PCM double-layer (normal-derivative) matrix @f$ D_{ij} @f$.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] rad Parent sphere radii in bohr for diagonal self-terms, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Double-layer matrix @f$ D @f$, shape `(n, n)` row-major.
 */
void gdft_dl_op(const float * points, const float * normals, const float * expn, const float * rad, int64_t n, int nthreads, float * output);
/**
 * @brief Evaluate SWIG polynomial switching functions, log-gradients, and curvatures for cavity points.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent sphere/atom index for each point, length `npoint`.
 * @param[in] ctrs Sphere center coordinates in bohr, shape `(natom, 3)`.
 * @param[in] inner_rad Inner switching radii in bohr, length `natom`.
 * @param[in] widths Switching shell widths in bohr, length `natom`.
 * @param[in] cut Switching cutoff threshold below which points are zeroed.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of spheres/atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[out] ratios Log-derivative radial factors @f$ (1/r)\,\partial \ln F_p / \partial r @f$, shape `(npoint, natom)`.
 * @param[out] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 */
void gdft_swig_sw(const float * points, const int64_t * owners, const float * ctrs, const float * inner_rad, const float * widths, float cut, int64_t npoint, int64_t natom, int nthreads, float * sw, float * ratios, float * curv);
/**
 * @brief Evaluate ISWIG error-function switching functions, log-gradients, and curvatures.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent sphere/atom index for each point, length `npoint`.
 * @param[in] ctrs Sphere center coordinates in bohr, shape `(natom, 3)`.
 * @param[in] rad Sphere radii in bohr, length `natom`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] cut Switching cutoff threshold.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of spheres/atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[out] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[out] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 */
void gdft_iswig_sw(const float * points, const int64_t * owners, const float * ctrs, const float * rad, const float * expn, float cut, int64_t npoint, int64_t natom, int nthreads, float * sw, float * ratios, float * curv);
/**
 * @brief Compute nuclear gradient contributions from the PCM cavity switching function.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] weighted Weighted switching sensitivity per point, length `npoint`.
 * @param[in] ratios Log-derivative radial factors from `gdft_swig_sw`/`gdft_iswig_sw`, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[out] out Switching-function nuclear gradient, shape `(natom, 3)` row-major.
 */
void gdft_sw_grad(const float * points, const int64_t * owners, const float * ctrs, const float * weighted, const float * ratios, int64_t npoint, int64_t natom, float * out);
/**
 * @brief Evaluate nuclear derivatives @f$ \partial F_p / \partial R_{Ax} @f$ of the switching function.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[in] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Switching derivatives, shape `(3 * natom, npoint)` row-major.
 */
void gdft_switch_deriv(const float * points, const int64_t * owners, const float * ctrs, const float * sw, const float * ratios, int64_t npoint, int64_t natom, int nthreads, float * out);
/**
 * @brief Accumulate second nuclear derivatives of the PCM switching function into the Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] weighted Weighted switching sensitivity per point, length `npoint`.
 * @param[in] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[in] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_sw_hess(const float * points, const int64_t * owners, const float * ctrs, const float * weighted, const float * ratios, const float * curv, int64_t npoint, int64_t natom, int nthreads, float * out);
/**
 * @brief Assemble the IEF-PCM system matrix @f$ K = S - \text{scl} \cdot D A S @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of cavity surface points.
 * @param[in] coul Single-layer Coulomb matrix @f$ S @f$, shape `(n, n)`.
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas @f$ A_i @f$ in bohr@f$^2@f$, length `n`.
 * @param[in] scl Dielectric factor @f$ (\varepsilon - 1) / (2\pi(\varepsilon + 1)) @f$.
 * @param[out] out IEF-PCM system matrix @f$ K @f$, shape `(n, n)` row-major.
 */
void gdft_pcm_system(const void * blas, int64_t n, const float * coul, const float * dl, const float * areas, float scl, float * out);
/**
 * @brief Assemble the IEF-PCM right-hand-side reaction operator @f$ R_{ij} = \frac{\text{scl}}{2\pi} D_{ij} A_j - \text{scl}\,\delta_{ij} @f$.
 * @param[in] n Number of cavity surface points.
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas @f$ A_j @f$, length `n`.
 * @param[in] scl Dielectric factor @f$ (\varepsilon - 1) / (\varepsilon + 1) @f$.
 * @param[out] out IEF-PCM reaction operator matrix @f$ R @f$, shape `(n, n)` row-major.
 */
void gdft_pcm_rxn(int64_t n, const float * dl, const float * areas, float scl, float * out);
/**
 * @brief Apply the IEF-PCM reaction operator @f$ R @f$ (or @f$ R^\top @f$) in place to surface potential/charge vectors.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of cavity surface points.
 * @param[in] count Number of vectors (rows of `vals`).
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas, length `n`.
 * @param[in] scl Dielectric scaling factor.
 * @param[in] trans Non-zero to apply @f$ R^\top @f$; 0 to apply @f$ R @f$.
 * @param[in,out] vals Vectors transformed in place, shape `(count, n)` row-major.
 */
void gdft_pcm_apply(const void * blas, int64_t n, int64_t count, const float * dl, const float * areas, float scl, int64_t trans, float * vals);
/**
 * @brief Compute matrix-vector product @f$ \text{out} = \alpha \operatorname{op}(\text{mat}) \text{vec} + \beta \text{out} @f$ via `sgemm`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Matrix dimension.
 * @param[in] mat Square matrix, shape `(n, n)` row-major.
 * @param[in] vec Input vector, length `n`.
 * @param[in] alpha Scalar multiplier on the matrix product.
 * @param[in] beta Scalar multiplier on the existing `out` vector.
 * @param[in] trans Non-zero to transpose `mat`.
 * @param[in,out] out Output vector, length `n`.
 */
void gdft_pcm_mul(const void * blas, int64_t n, const float * mat, const float * vec, float alpha, float beta, int64_t trans, float * out);
/**
 * @brief Contract nuclear derivatives of the PCM Coulomb matrix @f$ S @f$ with a surface vector.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each point, length `n`.
 * @param[in] vec Surface vector of length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Derivative contractions @f$ (\partial S / \partial R_{Ax}) v @f$, shape `(3 * natom, n)`.
 */
void gdft_coul_vec(const float * points, const float * expn, const int64_t * owners, const float * vec, int64_t n, int64_t natom, int nthreads, float * out);
/**
 * @brief Contract nuclear derivatives of the PCM double-layer matrix @f$ D @f$ (or @f$ D^\top @f$) with a surface vector.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each point, length `n`.
 * @param[in] vec Surface vector of length `n`.
 * @param[in] trans Non-zero to contract @f$ \partial D^\top / \partial R_{Ax} @f$; 0 for @f$ \partial D / \partial R_{Ax} @f$.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Derivative contractions, shape `(3 * natom, n)`.
 */
void gdft_dl_vec(const float * points, const float * normals, const float * expn, const int64_t * owners, const float * vec, int64_t trans, int64_t n, int64_t natom, int nthreads, float * out);

/* runtime.c */
/**
 * @brief Accumulate per-item rows into per-group output rows by owner index.
 *
 * Zeroes @p out and computes @f$ \text{out}[g, c] = \sum_{i:\,\text{owners}[i]=g} \text{rows}[i, c] @f$ for each group @f$ g \in [0, \text{groups}) @f$ and column @f$ c \in [0, \text{wid}) @f$.
 * @param[out] out Output group-summed matrix of shape `(groups, wid)` in row-major order.
 * @param[in] groups Number of destination groups.
 * @param[in] owners Group index array of length `items`, with entries in `[0, groups)`.
 * @param[in] rows Input row matrix of shape `(items, wid)` in row-major order.
 * @param[in] items Number of input rows.
 * @param[in] wid Row width (number of columns per row).
 */
void gdft_grouped_sum(float * out, int64_t groups, const int64_t * owners, const float * rows, int64_t items, int64_t wid);

/* scf.c */
/**
 * @brief Build the density-fitted Hartree-Fock exchange matrix @f$ K @f$ in single precision with double accumulation.
 *
 * Computes @f$ K_{\mu\nu} = \sum_P (B_P C_{\text{occ}})(B_P C_{\text{occ}})^\top @f$ in auxiliary chunks using `sgemm` and `ssyrk`, accumulating in double precision.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `ssyrk`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] facs Stored float32 fitting factors @f$ B_P @f$, shape `(naux, n, n)` row-major.
 * @param[in] c Occupied MO coefficients @f$ C_{\text{occ}} @f$, shape `(n, o)` row-major.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] ex Output exchange matrix @f$ K @f$ in double precision, shape `(n, n)` row-major.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_df_ex_f(const void * blas, int64_t naux, int64_t n, int64_t o, const float * facs, const float * c, int64_t chunk, int nthreads, double * ex);
/**
 * @brief Apply an upper-triangular transpose @f$ R^\top @f$ in place to a double-precision matrix @f$ X @f$.
 *
 * Overwrites @f$ X \leftarrow R^\top X @f$ in column blocks without extra full-matrix allocation.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] n Number of rows of `r` and `x`.
 * @param[in] m Number of columns of `x`.
 * @param[in] r Upper-triangular matrix @f$ R @f$, shape `(n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] x Matrix updated in place to @f$ R^\top X @f$, shape `(n, m)` row-major.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_tri_tmul(const void * blas, int64_t n, int64_t m, const double * r, int nthreads, double * x);
/**
 * @brief Compute a Pulay DIIS extrapolated vector in single precision.
 *
 * Builds the error-vector Gram matrix @f$ B_{ij} = \mathbf{e}_i \cdot \mathbf{e}_j @f$ in double precision, solves the augmented Pulay equations @f$ \sum_j B_{ij} c_j - \lambda = 0 @f$, @f$ \sum_j c_j = 1 @f$, and returns @f$ \sum_i c_i \mathbf{v}_i @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgesv`).
 * @param[in] cnt Number of DIIS history vectors.
 * @param[in] vec_len Length of each state vector (e.g. `n * n`).
 * @param[in] err_len Length of each error vector.
 * @param[in] vecs Array of `cnt` pointers to float32 state vectors.
 * @param[in] errors Array of `cnt` pointers to float32 error vectors.
 * @param[out] out Extrapolated float32 state vector, length `vec_len`.
 * @return 0 on success, or non-zero LAPACK error code if the Pulay linear system is singular.
 */
int gdft_scf_diis_f(const void * blas, int64_t cnt, int64_t vec_len, int64_t err_len, const float *const * vecs, const float *const * errors, float * out);
/**
 * @brief Compute a Pulay DIIS extrapolated vector in double precision.
 *
 * Builds the error-vector Gram matrix @f$ B_{ij} = \mathbf{e}_i \cdot \mathbf{e}_j @f$, solves the augmented Pulay equations, and returns @f$ \sum_i c_i \mathbf{v}_i @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgesv`).
 * @param[in] cnt Number of DIIS history vectors.
 * @param[in] vec_len Length of each state vector.
 * @param[in] err_len Length of each error vector.
 * @param[in] vecs Array of `cnt` pointers to float64 state vectors.
 * @param[in] errors Array of `cnt` pointers to float64 error vectors.
 * @param[out] out Extrapolated float64 state vector, length `vec_len`.
 * @return 0 on success, or non-zero LAPACK error code if the Pulay linear system is singular.
 */
int gdft_scf_diis_d(const void * blas, int64_t cnt, int64_t vec_len, int64_t err_len, const double *const * vecs, const double *const * errors, double * out);
/**
 * @brief Construct the canonical orthogonalization matrix @f$ X = U s^{-1/2} @f$ in single precision.
 *
 * Diagonalizes the symmetric overlap matrix @p ovlp in double precision, retains eigenvalues @f$ s_k > \text{tol} @f$, and writes @f$ X_{j k} = U_{j k} s_k^{-1/2} @f$ as float32.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dsyevd`).
 * @param[in] n Number of AO basis functions.
 * @param[in] ovlp Symmetric AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] tol Eigenvalue cutoff for dropping linearly dependent canonical orbitals.
 * @param[out] out Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major where `m` is the returned rank.
 * @return Number of retained orthogonal orbitals `m`, or `-1` if eigendecomposition fails.
 */
int64_t gdft_scf_orth_f(const void * blas, int64_t n, const float * ovlp, float tol, float * out);
/**
 * @brief Construct the canonical orthogonalization matrix @f$ X = U s^{-1/2} @f$ in double precision.
 *
 * Diagonalizes @p ovlp, retains eigenvalues @f$ s_k > \text{tol} @f$, and writes @f$ X_{j k} = U_{j k} s_k^{-1/2} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dsyevd`).
 * @param[in] n Number of AO basis functions.
 * @param[in] ovlp Symmetric AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] tol Eigenvalue cutoff for dropping linearly dependent canonical orbitals.
 * @param[out] out Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major where `m` is the returned rank.
 * @return Number of retained orthogonal orbitals `m`, or `-1` if eigendecomposition fails.
 */
int64_t gdft_scf_orth_d(const void * blas, int64_t n, const double * ovlp, double tol, double * out);
/**
 * @brief Solve the generalized Roothaan-Hall eigenvalue problem @f$ F C = S C \varepsilon @f$ via orthogonalizer @f$ X @f$ in float32.
 *
 * Transforms @f$ F' = X^\top F X @f$, diagonalizes @f$ F' @f$ in double precision, and back-transforms @f$ C = X U @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] nspin Number of spin channels (1 for RHF/RKS, 2 for UHF/UKS).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized MO basis functions.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] x Canonical orthogonalization matrix @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] coeff Output MO coefficient matrices @f$ C @f$, shape `(nspin, n, m)` row-major.
 * @param[out] evals Output MO eigenvalues in Hartree, shape `(nspin, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_diag_f(const void * blas, int64_t nspin, int64_t n, int64_t m, const float * fock, const float * x, float * coeff, float * evals);
/**
 * @brief Build a weighted AO density matrix @f$ D = \sum_{k \in \text{occ}} w_k^2 C_{\cdot k} C_{\cdot k}^\top @f$ in float32.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`ssyrk`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs (columns of `c`).
 * @param[in] occ_cnt Number of occupied orbitals listed in `occ_idx`.
 * @param[in] c MO coefficient matrix @f$ C @f$, shape `(n, m)` row-major.
 * @param[in] occ_idx Indices of occupied orbitals, length `occ_cnt`.
 * @param[in] occ_wts Square-root occupation weights @f$ w_k @f$ (e.g. @f$ \sqrt{2} @f$ for closed-shell), length `occ_cnt`.
 * @param[out] fac Scratch buffer for weighted occupied orbitals, shape `(n, occ_cnt)`.
 * @param[out] dens Symmetric AO density matrix @f$ D @f$, shape `(n, n)` row-major.
 */
void gdft_scf_dens_f(const void * blas, int64_t n, int64_t m, int64_t occ_cnt, const float * c, const int64_t * occ_idx, const float * occ_wts, float * fac, float * dens);
/**
 * @brief Compute the orbital gradient / DIIS error matrix @f$ X^\top (F D S - S D F) X @f$ in float32.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized orbitals.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] error Antisymmetric orbital gradient matrices in the orthogonal basis, shape `(nspin, m, m)`.
 */
void gdft_scf_grad_f(const void * blas, int64_t nspin, int64_t n, int64_t m, const float * fock, const float * dm, const float * ovlp, const float * x, float * error);
/**
 * @brief Apply virtual-orbital level shifting to AO Fock matrices in float32.
 *
 * Computes @f$ F_{\text{shifted}} = F + \sigma (S - S D S / \text{occ}) @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nch Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] fock Input AO Fock matrices in Hartree, shape `(nch, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nch, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] sh Level-shift parameter @f$ \sigma @f$ in Hartree.
 * @param[in] occ Orbital occupation factor (2.0 for RHF/RKS, 1.0 for UHF/UKS).
 * @param[out] out Level-shifted AO Fock matrices in Hartree, shape `(nch, n, n)` row-major.
 */
void gdft_scf_lsh_f(const void * blas, int64_t nch, int64_t n, const float * fock, const float * dm, const float * ovlp, float sh, float occ, float * out);
/**
 * @brief Symmetrically orthonormalize the occupied MO block under the AO overlap metric @f$ S @f$.
 *
 * Computes @f$ C_{\text{occ}}' = C_{\text{occ}} (C_{\text{occ}}^\top S C_{\text{occ}})^{-1/2} @f$ and copies virtual orbitals unchanged.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Total number of MOs.
 * @param[in] occ Number of leading occupied orbitals to orthonormalize.
 * @param[in] c Input MO coefficients, shape `(n, m)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[out] out Output MO coefficients with orthonormalized occupied block, shape `(n, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_oocc_f(const void * blas, int64_t n, int64_t m, int64_t occ, const float * c, const float * ovlp, float * out);
/**
 * @brief Construct the Guest-Saunders ROKS effective AO Fock matrix and MO gradient.
 *
 * Assembles the unified MO Fock matrix from @f$ \alpha @f$ and @f$ \beta @f$ Fock matrices across doubly-occupied, singly-occupied, and virtual blocks, transforms back to AO basis, and projects the antisymmetric gradient into the orthogonal basis.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs.
 * @param[in] closed Number of doubly occupied orbitals.
 * @param[in] open_stop Exclusive upper index of singly occupied orbitals (`closed + nopen`).
 * @param[in] fock_a Alpha-spin AO Fock matrix in Hartree, shape `(n, n)`.
 * @param[in] fock_b Beta-spin AO Fock matrix in Hartree, shape `(n, n)`.
 * @param[in] orbs Current MO coefficients, shape `(n, m)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] effective_atomic Symmetrized ROKS effective AO Fock matrix, shape `(n, n)` row-major.
 * @param[out] error ROKS orbital gradient in the orthogonal basis, shape `(m, m)` row-major.
 */
void gdft_scf_roks_f(const void * blas, int64_t n, int64_t m, int64_t closed, int64_t open_stop, const float * fock_a, const float * fock_b, const float * orbs, const float * ovlp, const float * x, float * effective_atomic, float * error);
/**
 * @brief Return the maximum absolute value @f$ \max_i |a_i| @f$ of a float32 array.
 * @param[in] cnt Number of elements.
 * @param[in] a Input float32 array, length `cnt`.
 * @return Maximum absolute element value (`0.0f` if `cnt <= 0`).
 */
float gdft_scf_max_f(int64_t cnt, const float * a);
/**
 * @brief Compute the inner product / matrix trace @f$ \sum_i a_i b_i @f$ of two float32 arrays in double precision.
 * @param[in] cnt Number of elements.
 * @param[in] a First float32 array, length `cnt`.
 * @param[in] b Second float32 array, length `cnt`.
 * @return Double-precision inner product @f$ \sum_{i=0}^{\text{cnt}-1} a_i b_i @f$.
 */
double gdft_scf_tr_f(int64_t cnt, const float * a, const float * b);
/**
 * @brief Sum per-spin matrices into a single total matrix @f$ \text{out} = \sum_s a_s @f$.
 * @param[in] nspin Number of spin channels.
 * @param[in] nn Number of elements per spin channel (e.g. `n * n`).
 * @param[in] a Input per-spin arrays, shape `(nspin, nn)` row-major.
 * @param[out] out Summed output array, length `nn`.
 */
void gdft_scf_sspin_f(int64_t nspin, int64_t nn, const float * a, float * out);
/**
 * @brief Form half-contracted COSX grid vectors @f$ D \phi(g) @f$ and @f$ D B(g) @f$ for one grid batch.
 *
 * Contracts each spin density matrix with active AO grid values @p vals and fitted/exchange basis @p df at @p npts quadrature points.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Total number of AO basis functions.
 * @param[in] act Number of active AO basis functions in this grid batch.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] dm Spin density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] idx Global AO indices of active functions, length `act`.
 * @param[in] vals Active AO values on the grid, shape `(act, npts)` row-major.
 * @param[in] df Auxiliary/COSX basis values on the grid, shape `(n, npts)` row-major.
 * @param[out] vecs Output contracted grid vectors, shape `(2 * nspin, n, npts)` row-major.
 */
void gdft_cosx_vecs(const void * blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const float * dm, const int64_t * idx, const float * vals, const float * df, float * vecs);
/**
 * @brief Accumulate weighted COSX grid contractions into the spin exchange matrices @f$ K_s @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Total number of AO basis functions.
 * @param[in] act Number of active AO basis functions in this grid batch.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] idx Global AO indices of active functions, length `act`.
 * @param[in] vals Active AO values on the grid, shape `(act, npts)` row-major.
 * @param[in] df_basis COSX/DF basis grid values, shape `(n, npts)` row-major.
 * @param[in] wts Quadrature weights for this grid batch, length `npts`.
 * @param[in] ctr Half-contracted grid vectors from `gdft_cosx_vecs`, shape `(2 * nspin, n, npts)`.
 * @param[in,out] out Spin exchange matrices accumulated in place, shape `(nspin, n, n)` row-major.
 */
void gdft_cosx_acc(const void * blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const int64_t * idx, const float * vals, const float * df_basis, const float * wts, const float * ctr, float * out);
/**
 * @brief Symmetrize and halve COSX exchange matrices @f$ K_s \leftarrow \tfrac{1}{4}(K_s + K_s^\top) @f$ (and @f$ \tfrac{1}{2} @f$ on diagonal).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] out Spin exchange matrices symmetrized in place, shape `(nspin, n, n)` row-major.
 */
void gdft_cosx_sym(int64_t nspin, int64_t n, float * out);
/**
 * @brief Screen shell pairs for COSX grid evaluation using Schwarz-like pair bounds and vector maxima.
 *
 * Retains shell pairs @f$ (i, j) @f$ where @f$ \max(|\text{vecs}_i|, |\text{vecs}_j|) \cdot \text{pair\_bounds}[k] > \text{tol} @f$.
 * @param[in] nch Number of vector channels (`2 * nspin`).
 * @param[in] n Number of AO basis functions.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] vecs Half-contracted grid vectors, shape `(nch, n, npts)`.
 * @param[in] nshells Total number of AO shells.
 * @param[in] fn_shells Shell index for each AO function, length `n`.
 * @param[in] npairs Total number of candidate shell pairs.
 * @param[in] sh0 First shell index of each candidate pair, length `npairs`.
 * @param[in] sh1 Second shell index of each candidate pair, length `npairs`.
 * @param[in] pair_bounds Precomputed shell-pair upper bounds, length `npairs`.
 * @param[in] tol Screening cutoff threshold.
 * @param[out] kept_first Surviving first shell indices, length at most `npairs`.
 * @param[out] kept_second Surviving second shell indices, length at most `npairs`.
 * @return Number of surviving shell pairs.
 */
int64_t gdft_cosx_pairs(int64_t nch, int64_t n, int64_t npts, const float * vecs, int64_t nshells, const int64_t * fn_shells, int64_t npairs, const int64_t * sh0, const int64_t * sh1, const float * pair_bounds, float tol, int64_t * kept_first, int64_t * kept_second);
/**
 * @brief Solve the generalized Roothaan-Hall eigenvalue problem @f$ F C = S C \varepsilon @f$ via orthogonalizer @f$ X @f$ in float64.
 *
 * Transforms @f$ F' = X^\top F X @f$, symmetrizes and diagonalizes @f$ F' @f$, and back-transforms @f$ C = X U @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`, `dsyevd`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized MOs.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] coeff Output MO coefficient matrices @f$ C @f$, shape `(nspin, n, m)` row-major.
 * @param[out] evals Output MO eigenvalues in Hartree, shape `(nspin, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_diag_d(const void * blas, int64_t nspin, int64_t n, int64_t m, const double * fock, const double * x, double * coeff, double * evals);
/**
 * @brief Compute the orbital gradient / DIIS error matrix @f$ X^\top (F D S - S D F) X @f$ in float64.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized orbitals.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] error Antisymmetric orbital gradient matrices in the orthogonal basis, shape `(nspin, m, m)`.
 */
void gdft_scf_grad_d(const void * blas, int64_t nspin, int64_t n, int64_t m, const double * fock, const double * dm, const double * ovlp, const double * x, double * error);
/**
 * @brief Build a weighted AO density matrix @f$ D = \sum_{k \in \text{occ}} w_k^2 C_{\cdot k} C_{\cdot k}^\top @f$ in float64.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dsyrk`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs.
 * @param[in] occ_cnt Number of occupied orbitals listed in `occ_idx`.
 * @param[in] c MO coefficient matrix @f$ C @f$, shape `(n, m)` row-major.
 * @param[in] occ_idx Indices of occupied orbitals, length `occ_cnt`.
 * @param[in] occ_wts Square-root occupation weights @f$ w_k @f$, length `occ_cnt`.
 * @param[out] fac Scratch buffer for weighted occupied orbitals, shape `(n, occ_cnt)`.
 * @param[out] dens Symmetric AO density matrix @f$ D @f$, shape `(n, n)` row-major.
 */
void gdft_scf_dens_d(const void * blas, int64_t n, int64_t m, int64_t occ_cnt, const double * c, const int64_t * occ_idx, const double * occ_wts, double * fac, double * dens);

/* xc.c */
/**
 * @brief Form linear combinations of basis derivative components across grid points.
 *
 * Computes @f$ \text{out}[i, f, p] = \sum_{k=0}^{\text{ncomp}-1} \text{vals}[k, f, p]\,\text{weights}[i, k, p] @f$.
 * @param[in] vals Basis values and derivatives, shape `(ncomp, nf, np)` row-major.
 * @param[in] ncomp Number of derivative components.
 * @param[in] nf Number of active basis functions.
 * @param[in] np Number of grid points.
 * @param[in] weights Combination weights, shape `(nitem, ncomp, np)` row-major.
 * @param[in] nitem Number of output linear combinations.
 * @param[out] out Combined function arrays, shape `(nitem, nf, np)` row-major.
 */
void gdft_xc_combine(const float * vals, int64_t ncomp, int64_t nf, int64_t np, const float * weights, int64_t nitem, float * out);
/**
 * @brief Scatter-add active sub-blocks into full square AO matrices.
 *
 * Accumulates `tgt[c, idx[i], idx[j]] += blk[c, i, j]` for each matrix `c` in `[0, count)`.
 * @param[in,out] tgt Target full AO matrices, shape `(count, n, n)` row-major.
 * @param[in] n Total number of AO basis functions.
 * @param[in] idx Global AO indices of the active subset, length `m`.
 * @param[in] m Number of active AO functions in the block.
 * @param[in] blk Active sub-blocks to scatter-add, shape `(count, m, m)` row-major.
 * @param[in] count Number of matrices in the stack.
 */
void gdft_xc_sadd(float * tgt, int64_t n, const int64_t * idx, int64_t m, const float * blk, int64_t count);
/**
 * @brief Evaluate electron density @f$ \rho @f$, gradient @f$ \nabla\rho @f$, and kinetic energy density @f$ \tau @f$ on a DFT grid.
 *
 * Streams over grid blocks in parallel, evaluates active AOs, and contracts with @p density up to derivative @p level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nmat Number of density matrices (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nmat, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Grid density quantities `(rho, gx, gy, gz, tau)`, shape `(nmat, 5, npoint)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_dens(const void * basis, const void * grid, const void * blas, int64_t nmat, int level, const float * density, int nthreads, float * output);
/**
 * @brief Evaluate a given list of active GTO shells and derivatives on a grid-point block.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] points Grid point coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width.
 * @param[in] order Maximum Cartesian derivative order.
 * @param[in] shells Active shell indices, length `nact_sh`.
 * @param[in] nact_sh Number of active shells.
 * @param[in] nactive Total number of active AO functions across `shells`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Evaluated AO values and derivatives, shape `(ncomp, nactive, npoint)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_basis_eval(const void * b, const float * points, int64_t npoint, int64_t width, int order, const int64_t * shells, int64_t nact_sh, int64_t nactive, int nthreads, float * out);
/**
 * @brief Evaluate active GTO derivatives on the fly and project against XC grid targets.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] points Grid point coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width.
 * @param[in] order Maximum Cartesian derivative order.
 * @param[in] second Non-zero to accumulate 6 second-derivative rows; 0 for 3 first-derivative rows.
 * @param[in] shells Active shell indices, length `nact_sh`.
 * @param[in] nact_sh Number of active shells.
 * @param[in] nactive Number of active AO functions.
 * @param[in] axes Component-to-axis/pair mapping table.
 * @param[in] nspin Number of spin channels.
 * @param[in] gradient Orbital-grid first-derivative target array, shape `(nspin, nactive, npoint)`.
 * @param[in] hessian Optional orbital-grid second-derivative target array, or `NULL`.
 * @param[in] weights Grid GGA gradient weights, shape `(nspin, 3, npoint)`.
 * @param[in] axis_targets Optional axis-resolved target array, or `NULL`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Reduced projection output, shape `(3, nactive)` or `(6, nactive)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_basis_proj(const void * b, const float * points, int64_t npoint, int64_t width, int order, int second, const int64_t * shells, int64_t nact_sh, int64_t nactive, const int64_t * axes, int64_t nspin, const float * gradient, const float * hessian, const float * weights, const float * axis_targets, int nthreads, float * out);
/**
 * @brief Evaluate exchange-correlation energy density and functional derivatives via libxc.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] np Number of grid points.
 * @param[in] rho Electron spin densities, shape `(nspin, np)`.
 * @param[in] sigma Contracted density gradients @f$ \nabla\rho_\alpha \cdot \nabla\rho_\beta @f$, shape `(1 or 3, np)` (or `NULL` for LDA).
 * @param[in] tau Kinetic energy density @f$ \tau @f$, shape `(nspin, np)` (or `NULL` for LDA/GGA).
 * @param[out] exc Energy density per electron @f$ \epsilon_{\text{xc}} @f$ in Hartree, length `np`.
 * @param[out] vr First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \rho_\sigma @f$, shape `(nspin, np)`.
 * @param[out] vs First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \sigma @f$, shape `(1 or 3, np)` (or `NULL` for LDA).
 * @param[out] vt First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \tau_\sigma @f$, shape `(nspin, np)` (or `NULL` for LDA/GGA).
 * @param[in] nthreads Number of worker threads.
 */
void gdft_xc_eval(const void * xc, int64_t nspin, int64_t np, const float * rho, const float * sigma, const float * tau, float * exc, float * vr, float * vs, float * vt, int nthreads);
/**
 * @brief Evaluate first and second XC functional derivatives (`vxc`, `fxc`) via libxc in double precision.
 *
 * Widens @p rho and @p sigma to double precision for the libxc call and narrows the resulting derivatives back to float32.
 * @param[in] handle Opaque `xc_func_type` libxc functional handle.
 * @param[in] gga Non-zero for GGA functional; 0 for LDA.
 * @param[in] np Number of grid points.
 * @param[in] rho Spin densities, shape `(2, np)`.
 * @param[in] sigma Contracted density gradients, shape `(3, np)` (or `NULL` for LDA).
 * @param[in] vxc_fn Function pointer to `xc_lda_vxc` or `xc_gga_vxc`.
 * @param[in] fxc_fn Function pointer to `xc_lda_fxc` or `xc_gga_fxc`.
 * @param[out] potential First density derivative @f$ v_\rho @f$, shape `(2, np)`.
 * @param[out] grad_deriv First gradient derivative @f$ v_\sigma @f$, shape `(3, np)` (if `gga != 0`).
 * @param[out] dens_second_deriv Second density derivative @f$ f_{\rho\rho} @f$, shape `(3, np)`.
 * @param[out] dens_grad_deriv Mixed density-gradient derivative @f$ f_{\rho\sigma} @f$, shape `(6, np)` (if `gga != 0`).
 * @param[out] grad_second_deriv Second gradient derivative @f$ f_{\sigma\sigma} @f$, shape `(6, np)` (if `gga != 0`).
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_xc_kernel(const void * handle, int gga, int64_t np, const float * rho, const float * sigma, const void * vxc_fn, const void * fxc_fn, float * potential, float * grad_deriv, float * dens_second_deriv, float * dens_grad_deriv, float * grad_second_deriv);
/**
 * @brief Compute the XC nuclear gradient contribution by integrating on the molecular grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] occupied Array of `nspin` pointers to occupied MO coefficients.
 * @param[in] nocc Occupied MO counts per spin channel, length `nspin`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rows Per-AO XC nuclear gradient rows, shape `(n, 3)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_grad(const void * basis, const void * grid, const void * xc, const void * blas, int64_t nspin, int level, const float * density, const float *const * occupied, const int64_t * nocc, int nthreads, float * rows);
/**
 * @brief Compute the XC nuclear gradient contribution for a given set of grid-integrated scalar/vector fields.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nterm Number of field terms.
 * @param[in] level XC derivative level.
 * @param[in] density AO density matrices.
 * @param[in] fields Pre-evaluated grid fields.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rows Per-AO nuclear gradient rows, shape `(n, 3)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_gfld(const void * basis, const void * grid, const void * blas, int64_t nterm, int level, const float * density, const float * fields, int nthreads, float * rows);
/**
 * @brief Screen AO basis shells per grid block and record active function counts.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] g Pointer to the `Grid` descriptor.
 * @param[in] nthreads Number of worker threads.
 * @param[out] active Active AO function count per grid block, length `nblocks`.
 * @return 0 on success, or non-zero if screening failed.
 */
int gdft_xc_scr(const void * b, const void * g, int nthreads, int64_t * active);
/**
 * @brief Select active AO basis functions per grid block using a magnitude cutoff.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] g Pointer to the `Grid` descriptor.
 * @param[in] nthreads Number of worker threads.
 * @param[in] cutoff Basis value screening cutoff.
 * @param[out] functions Packed active function index list across grid blocks.
 * @param[out] active Active AO function count per grid block, length `nblocks`.
 * @return 0 on success, or non-zero if selection failed.
 */
int gdft_xc_select(const void * b, const void * g, int nthreads, float cutoff, int64_t * functions, int64_t * active);
/**
 * @brief Precompute and cache screened AO basis values across all grid blocks.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in,out] g Pointer to the `Grid` descriptor whose basis cache is populated.
 * @param[in] nthreads Number of worker threads.
 * @return 0 on success, or non-zero if caching failed.
 */
int gdft_xc_cache(const void * b, const void * g, int nthreads);
/**
 * @brief Return the float32 workspace element count required by `gdft_xc_nuc`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] nspin Number of spin channels.
 * @return Total number of float32 elements needed in the `gdft_xc_nuc` reduction buffer.
 */
int64_t gdft_xc_nsz(int64_t n, int64_t natom, int64_t nspin);
/**
 * @brief Evaluate nuclear-displacement XC Hessian and Fock-derivative (`vpot`) contributions on the grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels.
 * @param[in] gga Non-zero for GGA; 0 for LDA.
 * @param[in] natom Number of atoms.
 * @param[in] atoms Atom owner index for each AO function, length `n`.
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] first First-derivative XC potential/density intermediates on the grid.
 * @param[in] map Second-derivative XC kernel mapping table on the grid.
 * @param[in] nthreads Number of worker threads.
 * @param[in,out] hessian Nuclear XC Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)`.
 * @param[out] vpot Nuclear-derivative XC Fock matrices, shape `(nspin, 3 * natom, n, n)`.
 * @return 0 on success, or non-zero if a worker or allocation failed.
 */
int gdft_xc_nuc(const void * basis, const void * grid, const void * blas, int64_t nspin, int gga, int64_t natom, const int64_t * atoms, const float * density, const float * first, const float * map, int nthreads, float * hessian, float * vpot);
/**
 * @brief Integrate the AO exchange-correlation potential matrix @f$ V^{\text{XC}} @f$ and total XC energy.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] occupied Array of `nspin` pointers to occupied MO coefficients.
 * @param[in] nocc Occupied MO counts per spin channel, length `nspin`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] potential AO XC potential matrices @f$ V^{\text{XC}}_s @f$ in Hartree, shape `(nspin, n, n)`.
 * @param[out] tot Two-element array receiving total XC energy in Hartree (`tot[0]`) and integrated electron count (`tot[1]`).
 * @return 0 on success, or non-zero if a worker or allocation failed.
 */
int gdft_xc_vpot(const void * basis, const void * grid, const void * xc, const void * blas, int64_t nspin, int level, const float * density, const float *const * occupied, const int64_t * nocc, int nthreads, float * potential, float * tot);
/**
 * @brief Integrate arbitrary grid-evaluated scalar/gradient fields into symmetric AO matrices.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nmat Number of matrices/fields.
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] fields Grid field values, shape `(nmat, 5, npoint)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Integrated symmetric AO matrices, shape `(nmat, n, n)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_integrate(const void * basis, const void * grid, const void * blas, int64_t nmat, int level, const float * fields, int nthreads, float * out);
/**
 * @brief Compute the TDDFT/CPSCF XC response kernel contraction in MO space on the grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] gga Non-zero for GGA response; 0 for LDA.
 * @param[in] nchannel Number of spin channels.
 * @param[in] occupied Array of `nchannel` pointers to occupied MO coefficients.
 * @param[in] no Occupied MO counts per channel, length `nchannel`.
 * @param[in] count Number of trial/response vectors.
 * @param[in] left Array of `nchannel` pointers to trial MO/AO matrices.
 * @param[in] kernel Pre-evaluated XC second-derivative kernel data on the grid.
 * @param[in] nthreads Number of worker threads.
 * @param[in] batch Trial vector batch size.
 * @param[out] out Array of `nchannel` pointers to output MO-space XC response contractions.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_resp(const void * basis, const void * grid, const void * blas, int gga, int64_t nchannel, const float *const * occupied, const int64_t * no, int64_t count, const float *const * left, const float * kernel, int nthreads, int64_t batch, float *const * out);
/**
 * @brief Evaluate XC response potential and gradient vector on grid points from first-order densities.
 * @param[in] first First-derivative XC potential intermediates on the grid.
 * @param[in] rr Second density derivative @f$ f_{\rho\rho} @f$ on the grid.
 * @param[in] rs Mixed density-gradient derivative @f$ f_{\rho\sigma} @f$ on the grid.
 * @param[in] ss Second gradient derivative @f$ f_{\sigma\sigma} @f$ on the grid.
 * @param[in] ground Ground-state grid density and gradient.
 * @param[in] nin Number of input spin channels.
 * @param[in] count Number of response vectors.
 * @param[in] np Number of grid points.
 * @param[in] sign Spin-symmetry sign factor.
 * @param[in] rho First-order perturbed densities @f$ \delta\rho @f$ on the grid.
 * @param[in] gradient First-order perturbed density gradients @f$ \nabla\delta\rho @f$ on the grid.
 * @param[in] nthreads Number of worker threads.
 * @param[out] potential Output perturbed scalar XC potential @f$ \delta v_\rho @f$ on the grid.
 * @param[out] vector Output perturbed GGA vector potential @f$ \delta \mathbf{v}_{\nabla\rho} @f$ on the grid.
 */
void gdft_xc_rvec(const float * first, const float * rr, const float * rs, const float * ss, const float * ground, int64_t nin, int64_t count, int64_t np, float sign, const float * rho, const float * gradient, int nthreads, float * potential, float * vector);
/**
 * @brief Evaluate the VV10 non-local van der Waals correlation energy on a quadrature grid.
 *
 * Computes the double-grid integral @f$ E_c^{\text{VV10}} = \tfrac{1}{2} \sum_{i,j} w_i \rho_i \Phi(\mathbf{r}_i, \mathbf{r}_j) \rho_j w_j + \beta \sum_i w_i \rho_i @f$.
 * @param[in] x Grid point Cartesian coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] density Weighted electron density @f$ w_i \rho_i @f$ at each grid point, length `n`.
 * @param[in] omega Local VV10 frequency parameter @f$ \omega_0(\mathbf{r}_i) @f$, length `n`.
 * @param[in] kappa Local VV10 @f$ \kappa(\mathbf{r}_i) @f$ parameter, length `n`.
 * @param[in] n Number of grid points.
 * @param[in] nthreads Number of worker threads.
 * @return VV10 non-local correlation energy in Hartree.
 */
float gdft_xc_vv10(const float * x, const float * density, const float * omega, const float * kappa, int64_t n, int nthreads);

/**
 * @brief Compute single-precision row-major general matrix multiplication inside `libgdft`.
 *
 * Evaluates @f$ C \leftarrow \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C @f$ in
 * single precision using SIMD-vectorized loops compiled with native target flags.
 *
 * @param[in] ta Transpose flag for @p a (`0` for @f$ A @f$, nonzero for @f$ A^T @f$).
 * @param[in] tb Transpose flag for @p b (`0` for @f$ B @f$, nonzero for @f$ B^T @f$).
 * @param[in] m Number of rows of @p c and @f$ \mathrm{op}(A) @f$.
 * @param[in] n Number of columns of @p c and @f$ \mathrm{op}(B) @f$.
 * @param[in] k Shared inner contraction dimension.
 * @param[in] alpha Scalar multiplier on @f$ \mathrm{op}(A)\,\mathrm{op}(B) @f$.
 * @param[in] a Input matrix `a` in row-major order.
 * @param[in] lda Leading dimension (row stride) of @p a.
 * @param[in] b Input matrix `b` in row-major order.
 * @param[in] ldb Leading dimension (row stride) of @p b.
 * @param[in] beta Scalar multiplier on existing entries of @p c.
 * @param[in,out] c Output matrix `c` of shape `(m, n)` with row stride @p ldc.
 * @param[in] ldc Leading dimension (row stride) of @p c.
 */
void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc);

/**
 * @brief Compute single-precision row-major symmetric rank-k update inside `libgdft`.
 *
 * Evaluates @f$ C \leftarrow \alpha\,\mathrm{op}(A)\,\mathrm{op}(A)^T + \beta C @f$ updating
 * only the triangle selected by @p upper.
 *
 * @param[in] upper Nonzero to update the upper triangle of @p c; `0` for the lower triangle.
 * @param[in] trans Transpose flag (`0` for @f$ A A^T @f$, nonzero for @f$ A^T A @f$).
 * @param[in] n Dimension of the symmetric matrix @p c.
 * @param[in] k Inner contraction dimension.
 * @param[in] alpha Scalar multiplier on @f$ \mathrm{op}(A)\,\mathrm{op}(A)^T @f$.
 * @param[in] a Input matrix `a` in row-major order.
 * @param[in] lda Leading dimension (row stride) of @p a.
 * @param[in] beta Scalar multiplier on existing entries of @p c.
 * @param[in,out] c Output symmetric matrix `c` of shape `(n, n)` with row stride @p ldc.
 * @param[in] ldc Leading dimension (row stride) of @p c.
 */
void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, float beta, float *c, int64_t ldc);

/**
 * @brief Accumulate two-electron ERI nuclear gradient forces into @p grad.
 *
 * Computes the integral-derivative Coulomb and exact-exchange contribution
 * @f$ \nabla_{R_A} E_{2e} = -2 \sum_{\mu\nu\lambda\sigma} \bigl(\tfrac{1}{2} D_{\mu\nu} D_{\lambda\sigma}
 * - \tfrac{c_x}{4} D_{\mu\lambda} D_{\nu\sigma}\bigr) (\nabla_{\mu} \mu \nu | \lambda \sigma) @f$
 * in parallel with Schwarz and shell-pair density screening.
 *
 * @param[in] fn Opaque pointer to `libcint` gradient kernel (`int2e_ip1_sph`).
 * @param[in] opt Opaque `CINTOpt` handle from `int2e_ip1_optimizer`, or `0`.
 * @param[in] wsize Required `libcint` scratch length in `double` words from `gdft_query_work`.
 * @param[in] dens Symmetrized AO density matrix @f$ D @f$ of shape `(n, n)`.
 * @param[in] hyb_x Exact Hartree-Fock exchange mixing fraction @f$ c_x @f$ (`0.0` for pure DFT).
 * @param[in] n Number of AO basis functions.
 * @param[in] offs Shell-to-AO offset array of length `nbas + 1`.
 * @param[in] sh_atm Shell-to-atom index map of length `nshell`.
 * @param[in] schwarz Symmetric Schwarz upper-bound matrix of shape `(nshell, nshell)`.
 * @param[in] nshell Number of AO shells.
 * @param[in] tol Schwarz-density screening threshold.
 * @param[in] atm `libcint` atom table (`natm * 6` ints).
 * @param[in] natm Number of atoms.
 * @param[in] bas `libcint` basis shell table (`nbas * 8` ints).
 * @param[in] nbas Total number of shells in @p bas.
 * @param[in] env `libcint` environment buffer of `double` parameters.
 * @param[in,out] grad Accumulated nuclear gradient array of shape `(natm, 3)` in Hartree/bohr.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_2e_grad(int64_t fn, int64_t opt, int64_t wsize, const double *dens, double hyb_x, int64_t n,
                  const int64_t *offs, const int64_t *sh_atm, const double *schwarz, int64_t nshell, double tol,
                  const int *atm, int64_t natm, const int *bas, int64_t nbas, const double *env,
                  double *grad, int64_t nthreads);

#ifdef __cplusplus
}
#endif
