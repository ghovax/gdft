#pragma once
/* Four-center reference for tests and benchmarks: libgdft only fits J and K; a caller that wants exact integrals
 * links this library and hands gdft_exact_ref to the job. */
#include "gdft.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const gdft_ref gdft_exact_ref;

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
 * @brief Compute integral-direct 4-center two-electron nuclear gradient via libcint.
 *
 * Contracts 4-center ERI first derivatives with Coulomb and exchange density-matrix pairs using Schwarz screening.
 * @param[in] fn libcint 4-center first-derivative ERI function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Two-electron nuclear gradient in Hartree/bohr, shape `(natm, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] jd1 First Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] jd2 Second Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] jcw Scalar prefactors per Coulomb pair, length `ncoulomb`.
 * @param[in] ncoulomb Number of Coulomb density pairs.
 * @param[in] kd1 First exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] kd2 Second exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] kxw Scalar prefactors per exchange pair, length `nexchange`.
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
void gdft_rep_grad(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const double * jd1, const double * jd2, const double * jcw, int64_t ncoulomb, const double * kd1, const double * kd2, const double * kxw, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
/**
 * @brief Compute integral-direct 4-center two-electron nuclear Hessian via libcint.
 * @param[in] fn libcint 4-center second-derivative ERI function ID.
 * @param[in] opt libcint optimizer handle.
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Two-electron nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atoms, atoms, 3, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh_atm Atom owner index per AO shell, length `nshell`.
 * @param[in] pos1 Center index of the second derivative operator in the quartet.
 * @param[in] ket_sym Non-zero if ket shell pair symmetry can be exploited.
 * @param[in] jd1 First Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] jd2 Second Coulomb density matrices, shape `(ncoulomb, n, n)`.
 * @param[in] jcw Scalar prefactors per Coulomb pair, length `ncoulomb`.
 * @param[in] ncoulomb Number of Coulomb density pairs.
 * @param[in] kd1 First exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] kd2 Second exchange density matrices, shape `(nexchange, n, n)`.
 * @param[in] kxw Scalar prefactors per exchange pair, length `nexchange`.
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
void gdft_rep_hess(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh_atm, int64_t pos1, int64_t ket_sym, const double * jd1, const double * jd2, const double * jcw, int64_t ncoulomb, const double * kd1, const double * kd2, const double * kxw, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int64_t atoms, double family_wt, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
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
                  int *atm, int64_t natm, int *bas, int64_t nbas, double *env,
                  double *grad, int64_t nthreads);

#ifdef __cplusplus
}
#endif
