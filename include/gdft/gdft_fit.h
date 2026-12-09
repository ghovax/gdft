/* Kernels of src/integrals/fit.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Uninitialized buffer for large tensors, 2 MiB-aligned from that size on; release with `gdft_big_free`.
 * @param[in] bytes Requested size.
 * @return The buffer, or NULL when allocation fails.
 */
void *gdft_big_alloc(size_t bytes);
/**
 * @brief Return a `gdft_big_alloc` buffer to the calling thread's cache.
 * @param[in] mem Buffer from `gdft_big_alloc` on the same thread, or NULL.
 */
void gdft_big_free(void *mem);

/**
 * @brief Build the fitted factors of a molecule: metric, three-center integrals, inverse root and transform.
 *
 * Auxiliary shells follow the orbital shells in @p bas, and @p offs continues through them (`nbas + 1` entries).
 * @param[in] fn2 libcint two-center integral; @p w2 its work size.
 * @param[in] fn3 libcint three-center integral; @p opt3 and @p w3 its optimizer and work size.
 * @param[in] norb Number of orbital shells.
 * @param[in] schwarz Orbital shell-pair Schwarz bounds, shape `(norb, norb)`.
 * @param[in] tol Three-center screening threshold.
 * @param[in] metric_tol Relative eigenvalue cutoff of the metric.
 * @param[in] pack Non-zero keeps the packed raw integrals (no exact exchange); 0 builds the factors.
 * @param[out] mf Metric factor; release with `gdft_metfac_free`.
 * @param[out] store Fitting factors `(nfit, n, n)`, or raw integrals `(naux, n*(n+1)/2)` when @p pack is set; release with `gdft_big_free`.
 * @return Number of fitting modes `nfit`, 0 on failure.
 */
int64_t gdft_df_make(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3, const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t pack, gdft_metfac *mf, double **store, int64_t nthreads);

/**
 * @brief Add the fitted Coulomb and exchange nuclear gradient.
 *
 * @param[in] fn3 Three-center first-derivative integral (`int3c2e_ip1_sph`); @p opt3, @p w3 its optimizer and work size.
 * @param[in] fn2 Two-center first-derivative integral (`int2c2e_ip1_sph`); @p w2 its work size.
 * @param[in] store,mf,pack Output and layout of `gdft_df_make`; packed storage requires @p hyb_x zero.
 * @param[in] dens AO density @f$ D @f$, shape `(n, n)`.
 * @param[in] occ Occupied factors @f$ L_s @f$ of @p nset orbital sets, each of shape `(n, no[s])`.
 * @param[in] hyb_x Factor of the exchange energy @f$ -\tfrac14 \sum_s \mathrm{tr}(D_s K[D_s]) @f$ with @f$ D_s = L_s L_s^\top @f$:
 * the exact-exchange fraction for one set with @f$ D_1 = D @f$, twice that for the two spin densities.
 * @param[in] tol Derivative screening threshold.
 * @param[in,out] grad Nuclear gradient, shape `(natm, 3)`, accumulated.
 * @return 0 on success, 1 on allocation failure.
 */
int gdft_df_grad(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2, const double *store, const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb, const double *schwarz, const double *dens, const double *const *occ, const int64_t *no, int64_t nset, double hyb_x, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, double *grad, int64_t nthreads);


/**
 * @brief Two-step pivoted Cholesky decomposition (Folkestad-Kjonstad-Koch 2019) of a symmetric PSD matrix.
 * @param[in] mat Symmetric positive-semidefinite matrix, shape `(n, n)` row-major.
 * @param[in] n Matrix dimension.
 * @param[in] tau Diagonal residual cutoff threshold.
 * @param[in] max_piv Maximum number of Cholesky vectors to retain (`<= n`).
 * @param[out] piv Selected pivot indices, length `max_piv`.
 * @param[out] chol Output Cholesky vectors, shape `(*n_piv, n)` row-major (`chol^T chol ~= mat`).
 * @param[out] n_piv Number of retained Cholesky vectors.
 * @return 0 on success, -1 on invalid input or allocation failure.
 */
int gdft_cd_twostep(const double *mat, int64_t n, double tau, int64_t max_piv, int64_t *piv, double *chol, int64_t *n_piv);

/**
 * @brief Compute DF residual diagonal D_res(mu,nu) = (mu nu | mu nu) - sum_P B(P, mu, nu)^2.
 * @param[in] facs Fitting factors, shape `(nfit, n, n)`.
 * @param[in] nfit Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] eri_diag Exact diagonal ERIs `(mu nu | mu nu)`, shape `(n, n)`.
 * @param[out] res_diag Output residual diagonal, shape `(n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return Maximum absolute residual diagonal entry.
 */
double gdft_df_res_diag(const double *facs, int64_t nfit, int64_t n, const double *eri_diag, double *res_diag, int64_t nthreads);


/* Attenuated short-range Coulomb metric erfc(omega * r) / r factorization for LDF-RI. */
int gdft_metfac_atten_init(const void *blas, int64_t nfit, double omega, const double *metric_sr,
    double tol, gdft_metfac *out);

/* Residual-driven 2-step Cholesky enrichment wrapper calling gdft_cd_twostep. */
int gdft_cd_enrich(const void *blas, int64_t n, int64_t nfit, const double *dfb, const double *diag_eri,
    double tol, int64_t *n_enriched_out, int64_t *piv_out);

/** @brief Runtime configuration for streaming Direct-RI-J and MARIJ far-field screening. */
typedef struct {
    uint64_t cache_bytes; /**< Sparse near-field auxiliary-shell cache budget in bytes (default 128 MiB, 128ULL << 20). */
    double qqr_ext_fac; /**< Gaussian extent multiplier for QQR pair and auxiliary bounds (default 2.0). */
    double dtol_fac; /**< Density-screened QQR threshold factor relative to integral tol (default 1e-1). */
    double marij_cell_h; /**< MARIJ spatial cell edge length in bohr (default 2.0). */
    double marij_ovlp_max; /**< Maximum Gaussian overlap extent factor for MARIJ pair binning (default 4.8). */
    double marij_mp_fac; /**< Multipole radius multiplier on inverse-exponent extent for MARIJ (default 1.45). */
    double marij_ws[5]; /**< Well-separatedness factors ws(l_k) for auxiliary angular momenta l = 0..4 (default {2.50, 3.10, 3.65, 4.20, 4.75}). */
} gdft_stream_cfg;

/** @brief Initialize a streaming Direct-RI-J and MARIJ configuration with centralized defaults.
 *  @param[out] cfg Configuration struct to initialize. */
void gdft_stream_cfg_init(gdft_stream_cfg *cfg);

/** @brief Apply runtime streaming and MARIJ configuration before building the stream cache.
 *  @param[in,out] stream Opaque streaming descriptor returned by `gdft_df_make` with `pack == 2`.
 *  @param[in] cfg Configuration overrides (zero-valued entries retain defaults). */
void gdft_3c_stream_set_cfg(void *stream, const gdft_stream_cfg *cfg);

#ifdef __cplusplus
}
#endif
