/* Kernels of src/integrals/shells.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Evaluate first nuclear derivatives of Gaussian-charge / point-charge 3-center integrals via libcint.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0` for none).
 * @param[out] elec Nuclear-gradient contributions on point charges, shape `(atoms, 3, tot_pts)`.
 * @param[out] operators Nuclear-derivative AO operator matrices, shape `(atoms, 3, n, n)`.
 * @param[in] offs AO function offset per shell, length `nbas + 1`.
 * @param[in] sh_atm Atom owner index per AO shell, length `nbas`.
 * @param[in] pt_own Atom owner index per charge point, length `tot_pts`.
 * @param[in] sh0 First shell index of each screened pair, length `npairs`.
 * @param[in] sh1 Second shell index of each screened pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block shell boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint `atm`/`bas`/`env` point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges in elementary charge units, length `tot_pts`.
 * @param[in] n Number of AO basis functions.
 * @param[in] tot_pts Total number of charge points.
 * @param[in] atoms Number of molecular atoms.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_q_deriv1(int64_t fn, int64_t opt, double *elec, double *operators, const int64_t *offs, const int64_t *sh_atm, const int64_t *pt_own, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk, double *grp, int64_t len, const double *dens, const double *chgs, int64_t n, int64_t tot_pts, int64_t atoms, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Accumulate second nuclear derivatives of point-charge/PCM-AO interactions into the Hessian via libcint.
 * @param[in] same_fn libcint 3-center second-derivative function ID (same-center).
 * @param[in] cross_fn libcint 3-center second-derivative function ID (cross-center).
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atoms, atoms, 3, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh_atm Atom owner index per AO shell.
 * @param[in] pt_own Atom owner index per charge point.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges, length `tot_pts`.
 * @param[in] n Number of AO basis functions.
 * @param[in] atoms Number of molecular atoms.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_chg_hess(int64_t same_fn, int64_t cross_fn, double *hess, const int64_t *offs, const int64_t *sh_atm, const int64_t *pt_own, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk, double *grp, int64_t len, const double *dens, const double *chgs, int64_t n, int64_t atoms, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Evaluate 3-center electrostatic potential integrals on point-charge blocks into a packed float32 matrix.
 * @param[in] fn libcint 3-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] out Packed AO-pair vs point-charge integral matrix, shape `(total_rows, cols)` float32.
 * @param[in] col_i0 Starting column offset in `out`.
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
void gdft_chg_vpot(int64_t fn, int64_t opt, double *out, int64_t col_i0, int64_t cols, const int64_t *row_off, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk, double *grp, int64_t len, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Compute AO-function and point-charge gradient rows from 3-center derivative integrals via libcint.
 * @param[in] fn libcint 3-center first-derivative integral function ID.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[out] fn_rows Per-AO gradient rows, shape `(n, 3)`.
 * @param[out] pt_rows Per-point-charge gradient rows, shape `(tot_pts, 3)`.
 * @param[in] offs AO function offset per shell.
 * @param[in] sh0 First shell index per pair, length `npairs`.
 * @param[in] sh1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of screened AO shell pairs.
 * @param[in] blks Point-group block boundaries, length `nblocks + 1`.
 * @param[in] nblocks Number of point-charge blocks.
 * @param[in,out] grp Modified libcint point-charge group buffer.
 * @param[in] len Length of `grp` buffer in doubles.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] chgs Point charges, length `tot_pts`.
 * @param[in] n Number of AO basis functions.
 * @param[in] tot_pts Total number of charge points.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_chg_grad(int64_t fn, int64_t opt, double *fn_rows, double *pt_rows, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *blks, int64_t nblk, double *grp, int64_t len, const double *dens, const double *chgs, int64_t n, int64_t tot_pts, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Sum a stack of square double-precision matrices into a single matrix.
 * @param[in] mats Input matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of matrices to sum.
 * @param[in] n Matrix dimension.
 * @param[out] tot Summed output matrix, shape `(n, n)` row-major.
 */
void gdft_sum_mats(const double *mats, int64_t cnt, int64_t n, double *tot);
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
void gdft_trans_dens(const double *left, const double *right, int64_t cnt, int64_t n, int64_t k, double *trns, double *trans, int64_t nthreads);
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
void gdft_grid_vpot(int64_t fn, int64_t opt, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t n, int64_t pts, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_grid_ctr(int64_t fn, int64_t opt, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const double *vecs, int64_t items, int64_t n, int64_t pts, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_grid_grad(int64_t fn, int64_t opt, double *out, const int64_t *offs, const int64_t *ao_sh, const double *left, const double *right, const double *wts, const int8_t *mask, int64_t pts, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Assemble a 2-center 1-electron AO integral matrix (or multi-component tensor) via libcint.
 * @param[in] fn libcint 2-center integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Assembled integral matrix/tensor, shape `(comp, rows, cols)` row-major.
 * @param[in] offs AO function offset per shell.
 * @param[in] bra_shs Inclusive-exclusive bra shell range `[start, stop)`.
 * @param[in] ket_shs Inclusive-exclusive ket shell range `[start, stop)`.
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
void gdft_int_mat(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *bra_shs, const int64_t *ket_shs, int64_t herm, int64_t comp, int64_t rows, int64_t cols, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Evaluate batched symmetric 2-center libcint `int1e_grids` matrices over `ngrids` origin points in parallel.
 * @param[in] fn libcint 2-center `rinv` integral function identifier.
 * @param[in] opt libcint optimizer handle (or `0`).
 * @param[in] wsize Per-thread libcint work buffer size in doubles.
 * @param[out] out Assembled symmetric matrices, shape `(ngrids, nao, nao)` row-major.
 * @param[in] grids Grid point coordinates in bohr, shape `(ngrids, 3)` row-major.
 * @param[in] ngrids Number of grid points.
 * @param[in] offs AO function offset per shell, length `nbas + 1`.
 * @param[in] nao Number of AO basis functions.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer template (at least `env_len` doubles, `env_len >= 7`).
 * @param[in] env_len Number of doubles in `env`.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return 0 on success, or non-zero on invalid arguments or allocation failure.
 */
int gdft_int_mat_grids(int64_t fn, int64_t opt, int64_t wsize, double *out, const double *grids, int64_t ngrids, const int64_t *offs, int64_t nao, int *atm, int64_t natm, int *bas, int64_t nbas, const double *env, int64_t env_len, int64_t nthreads);
/**
 * @brief Contract auxiliary metric derivative matrices with fitting coefficients for nuclear gradients.
 * @param[in] deriv 2-center auxiliary metric derivative matrices, shape `(3, naux, naux)`.
 * @param[in] coeff Auxiliary fitting coefficients, length `naux`.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[out] out Per-auxiliary-function gradient rows, shape `(naux, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_metric_gcoeff(const double *deriv, const double *coeff, int64_t naux, double *out, int64_t nthreads);
/**
 * @brief Contract auxiliary metric derivative matrices with 2-center weight matrices for nuclear gradients.
 * @param[in] deriv 2-center auxiliary metric derivative matrices, shape `(3, naux, naux)`.
 * @param[in] wts Symmetric auxiliary pair weight matrix, shape `(naux, naux)`.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[out] out Per-auxiliary-function gradient rows, shape `(naux, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_metric_grad(const double *deriv, const double *wts, int64_t naux, double *out, int64_t nthreads);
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
void gdft_nuc_grad(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const double *dens, const int64_t *ao_sh, int64_t n, int64_t npar, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, int64_t nshell, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/**
 * @brief Generate upper-triangular shell-pair index lists `(i <= j)` for a range `[start, stop)`.
 * @param[in] start Inclusive starting shell index.
 * @param[in] stop Exclusive stopping shell index.
 * @param[out] h0 First shell index @f$ i @f$ of each pair.
 * @param[out] h1 Second shell index @f$ j @f$ of each pair.
 */
void gdft_sh_pairs(int64_t start, int64_t stop, int64_t *h0, int64_t *h1);
/**
 * @brief Compute prefix-sum starting offsets for contiguous 3-shell integral blocks.
 * @param[in] offs AO function offset per shell.
 * @param[in] h0 First shell index per block, length `cnt`.
 * @param[in] h1 Second shell index per block, length `cnt`.
 * @param[in] h2 Third shell index per block, length `cnt`.
 * @param[in] cnt Number of 3-shell blocks.
 * @param[out] starts Prefix-sum element offsets, length `cnt + 1`.
 * @return Total number of elements across all `cnt` blocks (`starts[cnt]`).
 */
int64_t gdft_blk_starts(const int64_t *offs, const int64_t *h0, const int64_t *h1, const int64_t *h2, int64_t cnt, int64_t *starts);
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
 * @param[in] expn_slot libcint `env` slot offset for exponents.
 * @param[out] out Populated libcint environment buffer.
 */
void gdft_chg_params(const double *base, int64_t len, const double *pts, int64_t npt, const double *expn, int64_t grps, int64_t cnt_slot, int64_t pointer_slot, int64_t expn_slot, double *out);
/**
 * @brief Screen AO shell pairs by Gaussian overlap exponent criterion and compute packed row offsets.
 * @param[in] offs AO function offset per shell.
 * @param[in] shells Number of AO shells.
 * @param[in] tol Overlap exponent screening cutoff.
 * @param[out] h0 Surviving first shell indices.
 * @param[out] h1 Surviving second shell indices.
 * @param[out] row_off Packed AO-pair row offsets, length `npairs`.
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of entries in `atm`.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of entries in `bas`.
 * @param[in] env libcint `env` buffer.
 * @return Number of surviving shell pairs.
 */
int64_t gdft_scr_pairs(const int64_t *offs, int64_t shs, double tol, int64_t *h0, int64_t *h1, int64_t *row_off, int *atm, int64_t natm, int *bas, int64_t nbas, double *env);
/**
 * @brief Expand surviving shell pairs into flat AO index pairs `(ao0, ao1)` and off-diagonal symmetry multipliers.
 * @param[in] offs AO function offset per shell.
 * @param[in] h0 First shell index per pair, length `npairs`.
 * @param[in] h1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[out] ao0 First AO index per flat row.
 * @param[out] ao1 Second AO index per flat row.
 * @param[out] off_diag Symmetry factor (`2.0f` if `ao0 != ao1`, `1.0f` on diagonal) per flat row.
 */
void gdft_row_fns(const int64_t *offs, const int64_t *h0, const int64_t *h1, int64_t npairs, int64_t *ao0, int64_t *ao1, double *off_diag);
/**
 * @brief Filter shell pairs against density-matrix block maxima above @p tol.
 * @param[in] dens AO density matrix, shape `(n, n)` float32.
 * @param[in] offs AO function offset per shell.
 * @param[in] n Number of AO basis functions.
 * @param[in] h0 Candidate first shell indices, length `npairs`.
 * @param[in] h1 Candidate second shell indices, length `npairs`.
 * @param[in] npairs Number of candidate shell pairs.
 * @param[in] tol Density-matrix magnitude screening threshold.
 * @param[out] kp0 Surviving first shell indices.
 * @param[out] kp1 Surviving second shell indices.
 * @param[out] row_off Packed AO-pair row offsets for surviving pairs.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return Number of surviving active shell pairs.
 */
int64_t gdft_act_pairs(const double *dens, const int64_t *offs, int64_t n, const int64_t *h0, const int64_t *h1, int64_t npairs, double tol, int64_t *kp0, int64_t *kp1, int64_t *row_off, int64_t nthreads);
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
void gdft_pack_rows(const double *mats, int64_t cnt, int64_t n, const int64_t *ao0, const int64_t *ao1, const double *off_diag, int64_t rows, double *pack, int64_t nthreads);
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
void gdft_surf_vpot(const void *blas, const double *pack, int64_t cnt, const double *ints, int64_t rows, int64_t pts, int64_t start, int64_t tot, double *out);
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
void gdft_surf_rows(const void *blas, const double *wts, int64_t cnt, int64_t tot, int64_t start, const double *ints, int64_t rows, int64_t pts, int64_t acc, double *pack);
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
void gdft_scatter_rows(const double *pack, int64_t cnt, int64_t rows, const int64_t *ao0, const int64_t *ao1, int64_t n, double *out, int64_t nthreads);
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
void gdft_3c_blks(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *blk0, const int64_t *bnds, int64_t ngrp, const int64_t *sh0, const int64_t *sh1, const int64_t *aux_sh, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_3c_blk_grad(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *bnds, int64_t ngrp, const int64_t *sh0, const int64_t *sh1, const int64_t *aux_sh, const int64_t *offs, int64_t aux_origin, const double *coeff, const double *dens, int64_t n, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_3c_wts(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *aux_sh, const double *wts, int64_t n, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_3c_full(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, const int64_t *aux_sh, int64_t npairs, int64_t comp, int64_t n, int64_t naux, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
 * @param[in] pair_sym Non-zero to evaluate upper-triangular AO shell pairs only.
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
void gdft_3c_deriv(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *ao_sh, const int64_t *aux_sh, int64_t comp, int64_t n, int64_t naux, int64_t pair_sym, const double *schwarz, const double *aux_bounds, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads, int64_t ipmode);
/**
 * @brief Mirror upper-triangular AO indices in a 3-center tensor `(comp, n, n, naux)` to lower-triangular entries.
 * @param[in,out] out 3-center tensor mirrored in place, shape `(comp, n, n, naux)` float32.
 * @param[in] comp Number of components.
 * @param[in] n Number of AO basis functions.
 * @param[in] naux Number of auxiliary basis functions.
 * @param[in] trans_axes Non-zero to transpose 3x3 Hessian axis pairs `(a, b) -> (b, a)` when mirroring.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_3c_mirror(double *out, int64_t comp, int64_t n, int64_t naux, int64_t trans_axes, int64_t nthreads);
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
void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *pair_bounds, const double *aux_bounds, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
/** @brief Double-precision variant of gdft_3c_pack. */
void gdft_3c_pack_d(int64_t fn, int64_t opt, int64_t wsize, double *out, const int64_t *offs, const int64_t *sh0, const int64_t *sh1, int64_t npairs, const int64_t *aux_sh, int64_t stride, const double *pair_bounds, const double *aux_bounds, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
void gdft_3c_grad(int64_t fn, int64_t opt, int64_t wsize, const int64_t *offs, const int64_t *ao_sh, const int64_t *aux_sh, const double *wts, const double *coeff, const double *dens, int64_t nao, const double *schwarz, double tol, double *orb_rows, double *aux_rows, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t nthreads);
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
int64_t gdft_query_work(int64_t fn, int64_t ctrs, int *atm, int64_t natm, int *bas, int64_t nbas, double *env);


/**
 * @brief Compute shell-pair centroids and QQR spatial extents (Maurer-Lambrecht-Flaig-Ochsenfeld 2012).
 * @param[in] atm libcint `atm` table.
 * @param[in] natm Number of atoms.
 * @param[in] bas libcint `bas` table.
 * @param[in] nbas Number of shells.
 * @param[in] env libcint `env` buffer.
 * @param[in] tol Extent cutoff threshold (e.g. `1e-10`).
 * @param[out] ctr Output shell-pair centroids, shape `(nbas, nbas, 3)`.
 * @param[out] ext Output shell-pair spatial extents in bohr, shape `(nbas, nbas)`.
 */
void gdft_shell_extents(const int *atm, int64_t natm, const int *bas, int64_t nbas, const double *env, double tol, double *ctr, double *ext);

/**
 * @brief Distance-extended QQR Schwarz upper bound estimate for two shell pairs.
 */
static inline double gdft_qqr_bound(double q_ij, double q_kl, double dist, double ext_ij, double ext_kl) {
    const double eff = dist - ext_ij - ext_kl;
    return eff > 1.0 ? (q_ij * q_kl / eff) : (q_ij * q_kl);
}


/* LinK integral-direct Schwarz/QQR-screened exchange matrix build K[mu,nu] = sum_{la,si} (mu la|nu si) D[la,si]. */
int gdft_link_k(int64_t n, int64_t nsh, const int64_t *sh_off, const double *schwarz,
    const double *eri_4c, const double *D, double tol, int nthreads, double *K_out, int64_t *n_eval_out);

/**
 * @brief Reconstruct a 4-index ERI tensor block `(ij|kl) = sum_p B[p,i,j] * B[p,k,l]` from DF 3-center factors via BLAS-3 DGEMM.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] facs Density-fitting 3-center factors, shape `(nfit, nao, nao)` row-major.
 * @param[in] nfit Number of auxiliary fitting functions.
 * @param[in] nao Number of AO basis functions.
 * @param[in] i0 Starting AO index for index `i`.
 * @param[in] ni Number of AO indices for index `i`.
 * @param[in] j0 Starting AO index for index `j`.
 * @param[in] nj Number of AO indices for index `j`.
 * @param[in] k0 Starting AO index for index `k`.
 * @param[in] nk Number of AO indices for index `k`.
 * @param[in] l0 Starting AO index for index `l`.
 * @param[in] nl Number of AO indices for index `l`.
 * @param[out] out Output 4-index ERI block, shape `(ni, nj, nk, nl)` row-major.
 * @return 0 on success, or non-zero on invalid arguments or allocation failure.
 */
int gdft_eri_df_reconstruct(const void *blas, const double *facs, int64_t nfit, int64_t nao, int64_t i0, int64_t ni, int64_t j0, int64_t nj, int64_t k0, int64_t nk, int64_t l0, int64_t nl, double *out);

#ifdef __cplusplus
}
#endif
