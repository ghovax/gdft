/* Kernels of the analysis sources. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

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
 * @param[in] grid_pts Grid coordinates in bohr, shape `(ngrid, 3)` row-major.
 * @param[in] grid_wts Quadrature integration weights, length `ngrid`.
 * @param[in] dens Total AO density matrix, shape `(nao, nao)` row-major.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] zeff Effective nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] decays Per-atom radial decay exponents @f$ \alpha_A @f$ in bohr@f$^{-1}@f$, length `natom`.
 * @param[in] wt_flr Minimum promolecular denominator floor to avoid division by zero.
 * @param[in] elec_tgt Target total electron count for grid-integration normalization.
 * @param[out] q_out Stockholder atomic partial charges in @f$ e @f$, length `natom`.
 */
void gdft_stock_q(const void * blas, int64_t natom, int64_t ngrid, int64_t nidx, int64_t nao, const int64_t * idx, const float * vals, const float * grid_pts, const float * grid_wts, const float * dens, const float * xyz, const float * zeff, const float * decays, float wt_flr, float elec_tgt, float * q_out);
/**
 * @brief Fit CHELPG electrostatic-potential-derived atomic charges with total-charge constraint.
 *
 * Solves the constrained least-squares system @f$ \begin{bmatrix} A^\top A & \mathbf{1} \\ \mathbf{1}^\top & 0 \end{bmatrix} \begin{bmatrix} \mathbf{q} \\ \lambda \end{bmatrix} = \begin{bmatrix} A^\top \mathbf{V} \\ Q_{\text{tot}} \end{bmatrix} @f$ where @f$ A_{p, A} = 1 / |\mathbf{r}_p - \mathbf{R}_A| @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] npts Number of ESP grid points.
 * @param[in] inv_dist Matrix of inverse distances @f$ 1/r_{pA} @f$ in bohr@f$^{-1}@f$, shape `(npts, natom)` row-major.
 * @param[in] tgt_vpot Reference quantum electrostatic potential at grid points in Hartree/@f$e@f$, length `npts`.
 * @param[in] tot_chg Total molecular charge constraint @f$ Q_{\text{tot}} @f$ in @f$ e @f$.
 * @param[out] q_out Fitted CHELPG atomic charges in @f$ e @f$, length `natom`.
 * @return 0 on success, or `1` if the linear system solve (`gdft_solve`) fails.
 */
int gdft_chelpg(const void * blas, int64_t natom, int64_t npts, const float * inv_dist, const float * tgt_vpot, float tot_chg, float * q_out);
/**
 * @brief Construct an orthonormal basis for the rigid-body translation and rotation modes.
 *
 * Builds mass-weighted translation and rotation vectors around the center of mass, diagonalizes their @f$ 6 \times 6 @f$ Gram matrix, and retains modes with eigenvalue exceeding @p rank_tol.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] masses Atomic masses in Daltons, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] rank_tol Eigenvalue threshold for retaining independent rigid-body modes (e.g. 5 for linear, 6 for nonlinear).
 * @param[out] out_bas Orthonormal mass-weighted rigid-body mode vectors as rows, shape `(6, 3 * natom)` (first `out_rank` rows populated).
 * @param[out] out_rank Number of linearly independent rigid-body modes found.
 * @return 0 on success, or `1` if Gram matrix eigendecomposition fails.
 */
int gdft_rigid_modes(const void * blas, int64_t natom, const float * masses, const float * xyz, float rank_tol, float * out_bas, int64_t * out_rank);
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
int gdft_harm(const void * blas, int64_t natom, const float * masses, const float * hess, const float * rigid, int64_t rigid_rank, const float * dip_derivs, float wnum_fac, float wnum_e_val, float ir_fac, float * out_wnums, float * out_modes, float * out_zpe, float * out_ir);
/**
 * @brief Principal moments and axes of inertia about the center of mass.
 *
 * @param[out] moments Ascending principal moments in the units of mass times length squared of the inputs, length 3.
 * @param[out] axes Their unit axes as rows, shape `(3, 3)`.
 * @return 0 on success, or `1` if the eigendecomposition fails.
 */
int gdft_inertia(const void * blas, int64_t natom, const float * masses, const float * xyz, double * moments, double * axes);
/**
 * @brief Compute rigid-rotor rotational thermal energy and entropy contributions.
 *
 * Diagonalizes the molecular inertia tensor in SI units, detects linear vs nonlinear geometry using @p lin_tol, and evaluates @f$ E_{\text{rot}} @f$ and @f$ S_{\text{rot}} @f$ in Hartree and Hartree/K.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] natom Number of atoms.
 * @param[in] masses Atomic masses in Daltons, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] temperature Temperature in Kelvin.
 * @param[in] sym_num Rotational symmetry number @f$ \sigma @f$.
 * @param[in] lin_tol Principal moment of inertia threshold (kg@f$\cdot@f$m@f$^2@f$) below which a molecule is treated as linear.
 * @param[out] out_e Rotational thermal energy in Hartree.
 * @param[out] out_ent Rotational entropy @f$ S_{\text{rot}} @f$ in Hartree/K.
 * @return 0 on success, or `1` if inertia tensor diagonalization fails.
 */
int gdft_rot_terms(const void * blas, int64_t natom, const float * masses, const float * xyz, double temp, int64_t sym_num, double lin_tol, double * out_e, double * out_ent);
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
void gdft_vib_terms(int64_t nmodes, const float * wnums, double temp, double quasi_rrho_cut, double wnum_e_val, double hz_per_eh, double * out_e, double * out_ent);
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
void gdft_bpcg_step(int64_t dim, const float * precond, const float * mat_dir, float denom_flr, float * solution, float * resid, float * dir, float * gamma);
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
void gdft_nmr_dens(const void * blas, int64_t nao, int64_t nocc, int64_t nvirt, float fac, const float * occ, const float * virt, const float * ovlp_mag, const float * amp, float * out_dens_mag);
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

#ifdef __cplusplus
}
#endif
