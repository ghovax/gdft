/* Kernels of src/geom.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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
int gdft_proj_occ(const void *blas, int64_t naux, int64_t n, int64_t o, const double *facs, const double *c, int nthreads, double *out);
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
int gdft_expand_occ(const void *blas, int64_t naux, int64_t n, int64_t o, const double *d, const double *c, double scl, int nthreads, double *wts);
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
int gdft_proj_d(const void *blas, int64_t npert, int64_t n, int64_t o, int64_t v, int nthreads, const double *occ, const double *virt, const double *ovlp, const double *fock, double *ovlp_oo, double *ovlp_ov, double *fock_oo, double *fock_ov);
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
int gdft_krylov_orth(const void *blas, int64_t m, int64_t k, int64_t dim, double dir_flr, double rank_flr, double *cands, const double *basis, double *out, int64_t *out_cnt);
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
int gdft_krylov_res(const void *blas, int64_t cnt, int64_t size, int64_t dim, int nthreads, const double *proj, const double *coeff, const double *prod, const double *wt, double *res, double *norms);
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
int64_t gdft_geom_bonds(int64_t n_atoms, const double *xyz, const double *rad, double bond_scl, int32_t *bond_left, int32_t *bond_right);
/**
 * @brief Evaluate redundant internal coordinates (bonds, angles, dihedrals) from Cartesian geometry.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions `(kind, a, b, c, d)`, shape `(n_int, 5)` (`kind`: 0=bond, 1=angle, 2=torsion).
 * @param[out] vals Evaluated internal coordinates (bohr for bonds, radians for angles/torsions), length `n_int`.
 */
void gdft_geom_q(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, double *vals);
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
void gdft_geom_dq(int64_t n_int, const int32_t *specs, const double *tgt, const double *cur, double *delta);
/**
 * @brief Construct the Wilson @f$ B @f$-matrix @f$ B_{i, 3a+x} = \partial q_i / \partial R_{ax} @f$.
 * @param[in] n_atoms Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(n_atoms, 3)`.
 * @param[in] n_int Number of internal coordinates.
 * @param[in] specs Internal coordinate definitions, shape `(n_int, 5)`.
 * @param[out] B Wilson @f$ B @f$-matrix, shape `(n_int, 3 * n_atoms)` row-major.
 */
void gdft_geom_bmat(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, double *B);
/**
 * @brief Compute the Moore-Penrose pseudoinverse @f$ A^+ @f$ of a float32 matrix using singular-value thresholding.
 * @param[in] m Number of rows of `A`.
 * @param[in] n Number of columns of `A`.
 * @param[in] A Input matrix, shape `(m, n)` row-major.
 * @param[in] rcond Relative singular-value cutoff; singular values @f$ \le \text{rcond} \cdot \sigma_{\max} @f$ are zeroed.
 * @param[out] A_pinv Pseudoinverse matrix @f$ A^+ @f$, shape `(n, m)` row-major.
 * @return 0 on success.
 */
int gdft_geom_pinv(int64_t m, int64_t n, const double *A, double rcond, double *A_pinv);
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
int gdft_geom_bxf(const void *blas, int64_t n_atoms, double *xyz, int64_t n_int, const int32_t *specs, const double *delta_int, int max_iter, double tol, double rcond);

#define GDFT_TRIC_SPARSE_NATM 40
#define GDFT_TRIC_PCG_TOL 1.0e-12
#define GDFT_TRIC_PCG_MAXIT 1000

/**
 * @brief Compressed Sparse Row (CSR) matrix for O(N) TRIC/internal coordinate B-matrices.
 */
typedef struct {
    int64_t nrows;
    int64_t ncols;
    int64_t nnz;
    int64_t *row_ptr;
    int32_t *col_idx;
    double *val;
} gdft_csr;

/* Release index and value arrays owned by sparse CSR matrix `A`. */
void gdft_csr_free(gdft_csr *A);
/* Compute sparse matrix-vector product y = A * x for CSR matrix `A`. */
void gdft_csr_matvec(const gdft_csr *A, const double *x, double *y);
/* Compute transposed sparse matrix-vector product x = A^T * y for CSR matrix `A`. */
void gdft_csr_rmatvec(const gdft_csr *A, const double *y, double *x);
/* Assemble the Wilson B-matrix for `n_int` internal coordinates (`specs`) in sparse CSR format `B_csr`; returns 0 on success. */
int gdft_geom_bmat_csr(int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, gdft_csr *B_csr);
/* Solve the sparse TRIC linear step B * dx = delta_int iteratively to tolerance `tol`; returns 0 on success. */
int gdft_tric_solve_step(const gdft_csr *B, const double *xyz, const double *delta_int, double tol, int max_iter, double *dx);
/* Project Cartesian gradient `g_cart` onto internal coordinates `g_int` using sparse Wilson matrix `B`; returns 0 on success. */
int gdft_tric_project(const gdft_csr *B, const double *xyz, const double *g_cart, double tol, int max_iter, double *g_int);
/* Back-transform an internal-coordinate step `delta_int` onto Cartesian coordinates `xyz` (bohr) via iterative TRIC; returns 0 on success. */
int gdft_tric_backtransform(int64_t n_atoms, double *xyz, int64_t n_int, const int32_t *specs, const double *delta_int, int max_iter, double tol);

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
int gdft_geom_hinv(int64_t n_atoms, const double *xyz, const double *rad, double bond_scl, double k_bond, double k_angle, double shft, double rcond, double *inv_hess);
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
int gdft_geom_cproj(const void *blas, int64_t n_atoms, const double *xyz, int64_t n_int, const int32_t *specs, const double *tgts, double rcond, double *projector, double *res);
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
int gdft_geom_pbfgs(const void *blas, int64_t n_dof, double *inv_hess, const double *projector, const double *pos, const double *proj_grad, const double *prev_pos, const double *prev_grad, int has_prev, double max_step_norm, double *dir);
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
int gdft_geom_prfo(const void *blas, int64_t n, const double *grad, const double *hess, double trust_rad, double *step);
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
void gdft_geom_bofill(int64_t n, const double *hess, const double *step, const double *grad_change, double *upd);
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
int gdft_geom_irc(const void *blas, int64_t n, const double *grad, const double *hess, const double *disp, double rad, double *step);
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
int gdft_geom_ibasis(const void *blas, int64_t n_dof, int64_t n_rigid, const double *rigid, double *basis);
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
int gdft_geom_phess(const void *blas, int64_t n_dof, int64_t n_int, const double *basis, const double *hess, double *int_hess);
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
int gdft_geom_minm(const void *blas, int64_t n_dof, int64_t n_int, const double *basis, const double *sqrt_masses, const double *hess, double *lowest_eval, double *lowest_mode);
/**
 * @brief Compute Nudged Elastic Band (NEB) tangent-projected spring and perpendicular true forces.
 *
 * Evaluates climbing-image force @f$ \mathbf{F}_{\text{CI}} = -\mathbf{g} + 2(\mathbf{g}\cdot\hat{\tau})\hat{\tau} @f$ at @p climb_idx and Henkelman-Jónsson NEB forces on all other interior images.
 * @param[in] n_images Total number of band images (including endpoints).
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in] xyz Image geometries in bohr, shape `(n_images, n_dof)`.
 * @param[in] e Image energies in Hartree, length `n_images`.
 * @param[in] gradients True Cartesian gradients @f$ \nabla E @f$ in Hartree/bohr, shape `(n_images, n_dof)`.
 * @param[in] k_spr NEB spring constant @f$ k @f$ in Hartree/bohr@f$^2@f$.
 * @param[in] climb_idx Index of climbing image (or `< 0` to disable climbing image).
 * @param[out] frc NEB forces on interior images, shape `(n_images - 2, n_dof)`.
 * @param[out] max_frc Maximum absolute NEB force component across all interior images.
 */
void gdft_geom_nebf(int64_t n_images, int64_t n_dof, const double *xyz, const double *e, const double *grads, double k_spr, int64_t climb_idx, double *frc, double *max_frc);
/**
 * @brief Redistribute NEB interior images uniformly by arc length along the piecewise-linear path.
 * @param[in] n_images Total number of band images.
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in,out] xyz Image geometries updated in place (endpoints fixed), shape `(n_images, n_dof)`.
 */
void gdft_geom_reparam(int64_t n_images, int64_t n_dof, double *xyz);
/**
 * @brief Advance NEB interior image coordinates along the NEB force with a step-norm cap.
 * @param[in] n_images Total number of band images.
 * @param[in] n_dof Number of degrees of freedom per image.
 * @param[in,out] xyz Image geometries updated in place, shape `(n_images, n_dof)`.
 * @param[in] frc NEB forces on interior images, shape `(n_images - 2, n_dof)`.
 * @param[in] step_size Steepest-descent step multiplier.
 * @param[in] max_disp Maximum allowed Euclidean displacement per image in bohr.
 */
void gdft_geom_nebs(int64_t n_images, int64_t n_dof, double *xyz, const double *frc, double step_size, double max_disp);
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
void gdft_geom_perp(int64_t n_dof, const double *new_node, const double *dir, const double *grad, double step_size, double max_disp, double *out_node);
/**
 * @brief Compute the TRIC quaternion exponential-map rotation vector and its analytic Cartesian Jacobian.
 *
 * Aligns fragment reference coordinates @p x_ref to current coordinates @p x_cur using the optimal unit
 * quaternion, converts to the scaled exponential-map vector @f$ \mathbf{v} = R_f \theta \hat{\mathbf{u}} @f$,
 * and optionally writes the exact Jacobian @f$ \partial v_k / \partial x_{a,\alpha} @f$ of shape `(3, 3 * n_frag)`.
 * @param[in] n_frag Number of atoms in the fragment (`>= 2`).
 * @param[in] x_ref Reference fragment coordinates in bohr, length `3 * n_frag`.
 * @param[in] x_cur Current fragment coordinates in bohr, length `3 * n_frag`.
 * @param[out] rot_vec Scaled exponential-map rotation vector, length 3.
 * @param[out] jac Optional analytic Jacobian `(3, 3 * n_frag)`, or NULL.
 * @return Characteristic fragment radius @f$ R_f @f$ in bohr.
 */
double gdft_geom_tric_rot(int64_t n_frag, const double *x_ref, const double *x_cur, double *rot_vec, double *jac);
/**
 * @brief Kabsch-align coordinates @p x_mov onto @p x_ref by optimal rigid translation and rotation.
 * @param[in] n_atoms Number of atoms.
 * @param[in] x_ref Reference geometry in bohr, length `3 * n_atoms`.
 * @param[in] x_mov Geometry to align in bohr, length `3 * n_atoms`.
 * @param[out] x_out Aligned geometry in bohr, length `3 * n_atoms`.
 */
void gdft_geom_kabsch(int64_t n_atoms, const double *x_ref, const double *x_mov, double *x_out);

#ifdef __cplusplus
}
#endif
