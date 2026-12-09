/**
 * @file gdft_mlip.h
 * @brief Linear-scaling O(N) spatial-hash ACE machine-learning interatomic potential
 *        and online O(d^2) Bayesian active-learning AIMD kernels.
 *
 * All coordinates, energies, forces, virial stresses, masses, and timesteps use
 * atomic units (bohr, Hartree, Hartree/bohr, Hartree/bohr^3, m_e, hbar/E_h).
 */
#pragma once

#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default radial cutoff radius in bohr. */
#define GDFT_MLIP_R_CUT 8.0
/** @brief Default number of Chebyshev radial basis functions. */
#define GDFT_MLIP_N_RAD 8
/** @brief Default maximum angular momentum order for 3-body spherical-harmonic invariants. */
#define GDFT_MLIP_L_MAX 2
/** @brief Default number of distinct chemical species. */
#define GDFT_MLIP_N_SPECIES 1
/** @brief Default Bayesian ridge prior precision alpha. */
#define GDFT_MLIP_PRIOR_ALPHA 1e-4
/** @brief Default Bayesian observation noise precision beta. */
#define GDFT_MLIP_NOISE_BETA 1e4
/** @brief Default relative weight for force observations vs energy observations. */
#define GDFT_MLIP_FORCE_WEIGHT 1.0
/** @brief Default per-atom force uncertainty trigger threshold in Hartree/bohr. */
#define GDFT_MLIP_UNC_THRESH 1e-2
/** @brief Default molecular dynamics timestep in atomic units. */
#define GDFT_MLIP_DT_AU 16.0
/** @brief Default diagonal stabilization floor for Cholesky and variance positivity. */
#define GDFT_MLIP_DIAG_JITTER 1e-12
/** @brief Default Langevin friction coefficient in inverse atomic time units (0 = NVE). */
#define GDFT_MLIP_FRICTION_AU 0.0
/** @brief Default target temperature in Kelvin for Langevin dynamics. */
#define GDFT_MLIP_TEMP_K 300.0
/** @brief Default deterministic PRNG seed for Langevin thermostat. */
#define GDFT_MLIP_RNG_SEED 1ULL
/** @brief Default singular-cell determinant tolerance in bohr^3. */
#define GDFT_MLIP_DET_TOL 1e-12
/** @brief Default maximum spatial-hash table capacity (power of two). */
#define GDFT_MLIP_HASH_CAP (1 << 24)
/** @brief Maximum supported angular momentum order l_max. */
#define GDFT_MLIP_MAX_L 3

/**
 * @brief Configuration parameters for ACE MLIP evaluation, Bayesian regression, and MD stepping.
 */
typedef struct gdft_mlip_cfg {
    double r_cut; /**< Radial cutoff radius in bohr (default 8.0). */
    int n_rad; /**< Number of Chebyshev radial basis functions (default 8). */
    int l_max; /**< Maximum angular momentum order in [0, 3] (default 2). */
    int n_species; /**< Number of distinct species indexed in [0, n_species) (default 1). */
    double prior_alpha; /**< Bayesian ridge prior precision alpha > 0 (default 1e-4). */
    double noise_beta; /**< Observation noise precision beta > 0 (default 1e4). */
    double force_weight; /**< Relative precision weight for force components (default 1.0). */
    double unc_thresh; /**< Per-atom force uncertainty trigger in Ha/bohr (default 1e-2). */
    double dt_au; /**< Molecular dynamics timestep in atomic units (default 16.0). */
    double diag_jitter; /**< Diagonal stabilization floor for Cholesky/variance (default 1e-12). */
    double friction_au; /**< Langevin friction in au^-1 (0.0 selects NVE Velocity-Verlet). */
    double temp_k; /**< Target temperature in Kelvin for Langevin thermostat (default 300.0). */
    int nthreads; /**< OpenMP thread count (<= 0 uses runtime default). */
    uint64_t rng_seed; /**< Deterministic PRNG seed for Langevin dynamics (default 1). */
    double det_tol; /**< Minimum |det(cell)| threshold in bohr^3 (default 1e-12). */
    int hash_cap; /**< Maximum spatial-hash table capacity, >= 64 (default 1 << 24). */
} gdft_mlip_cfg;

/**
 * @brief Initialize a gdft_mlip_cfg struct with centralized default values.
 *
 * @param[out] cfg Configuration struct to initialize (ignored if NULL).
 */
void gdft_mlip_cfg_init(gdft_mlip_cfg *cfg);

/**
 * @brief Compute the total ACE linear feature dimension d for a configuration.
 *
 * Returns S * (1 + S * n_rad + (S * (S + 1) / 2) * n_rad * (l_max + 1)) where S = n_species.
 *
 * @param[in] cfg Configuration struct (NULL uses defaults).
 * @return Feature dimension d >= 1, or -1 if @p cfg is invalid.
 */
int gdft_mlip_dim(const gdft_mlip_cfg *cfg);

/**
 * @brief Evaluate linear-scaling O(N) spatial-hash ACE descriptors and force design matrix.
 *
 * Uses a smooth C^2 quintic cutoff envelope, Chebyshev radial basis, and real spherical
 * harmonics to construct rotationally, translationally, and permutation-invariant 1-, 2-,
 * and 3-body atomic cluster descriptors.
 *
 * @param[in]  cfg       Optional configuration (NULL uses defaults).
 * @param[in]  natm      Number of atoms (natm >= 1).
 * @param[in]  species   Species index per atom, shape (natm,), values in [0, n_species).
 * @param[in]  xyz       Atomic Cartesian coordinates in bohr, shape (natm, 3).
 * @param[in]  cell      Optional row-major 3x3 lattice matrix in bohr (NULL for open BC).
 * @param[out] desc_atom Optional per-atom descriptor block, shape (natm, d / n_species).
 * @param[out] phi_e     Optional total energy feature vector sum_i B_i, shape (d,).
 * @param[out] phi_f     Optional force design matrix -d(phi_e)/dR, shape (3 * natm, d).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_desc(const gdft_mlip_cfg *cfg, int natm, const int *species, const double *xyz,
    const double *cell, double *desc_atom, double *phi_e, double *phi_f);

/**
 * @brief Evaluate O(N) ACE potential energy, analytical forces, and virial stress.
 *
 * Uses reverse-mode adjoint differentiation through the atomic base A_{i,s,n,l,m} so
 * energy, exact analytical forces, and periodic Cauchy virial stress scale linearly O(N)
 * without materializing the force design matrix.
 *
 * @param[in]  cfg        Optional configuration (NULL uses defaults).
 * @param[in]  natm       Number of atoms (natm >= 1).
 * @param[in]  species    Species index per atom, shape (natm,), values in [0, n_species).
 * @param[in]  xyz        Atomic Cartesian coordinates in bohr, shape (natm, 3).
 * @param[in]  cell       Optional row-major 3x3 lattice matrix in bohr (NULL for open BC).
 * @param[in]  weights    Linear model weights, shape (d,).
 * @param[out] energy_out Optional total energy output in Hartree (may be NULL).
 * @param[out] forces_out Optional analytical forces -dE/dR in Ha/bohr, shape (natm, 3).
 * @param[out] stress_out Optional Cauchy stress (1/V) dE/d(eps) in Ha/bohr^3 (periodic)
 *                        or raw virial tensor (open BC), shape (3, 3).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_eval(const gdft_mlip_cfg *cfg, int natm, const int *species, const double *xyz,
    const double *cell, const double *weights, double *energy_out, double *forces_out,
    double *stress_out);

/**
 * @brief Initialize Bayesian linear regression posterior mean and covariance.
 *
 * Sets @p weights to zero and @p cov to (1 / prior_alpha) * I_d.
 *
 * @param[in]  cfg     Optional configuration (NULL uses defaults).
 * @param[out] weights Output posterior mean weights, shape (d,).
 * @param[out] cov     Output posterior covariance matrix, shape (d, d).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_bayes_init(const gdft_mlip_cfg *cfg, double *weights, double *cov);

/**
 * @brief Apply online O(n_obs * d^2) Sherman-Morrison Bayesian ridge updates.
 *
 * Sequentially incorporates @p n_obs linear observations y_r = phi_r . w + eps_r with
 * noise precision precisions[r] (or cfg->noise_beta if precisions is NULL).
 *
 * @param[in]     blas       Optional BLAS dispatch table (may be NULL).
 * @param[in]     cfg        Optional configuration (NULL uses defaults).
 * @param[in]     n_obs      Number of scalar observations (n_obs >= 0).
 * @param[in]     phi_rows   Observation feature matrix, shape (n_obs, d).
 * @param[in]     targets    Observation target values, shape (n_obs,).
 * @param[in]     precisions Optional per-observation noise precisions, shape (n_obs,).
 * @param[in,out] weights    Posterior mean weights, shape (d,), updated in place.
 * @param[in,out] cov        Posterior covariance matrix, shape (d, d), updated in place.
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_bayes_update(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int n_obs,
    const double *phi_rows, const double *targets, const double *precisions, double *weights,
    double *cov);

/**
 * @brief Apply an online O((1 + 3*natm) * d^2) Bayesian update from one atomic frame.
 *
 * Evaluates ACE descriptors and force design matrix in thread-local arena memory, then
 * updates @p weights and @p cov with the total energy (precision beta) and optional
 * atomic forces (precision beta * force_weight).
 *
 * @param[in]     blas    Optional BLAS dispatch table (may be NULL).
 * @param[in]     cfg     Optional configuration (NULL uses defaults).
 * @param[in]     natm    Number of atoms (natm >= 1).
 * @param[in]     species Species index per atom, shape (natm,).
 * @param[in]     xyz     Atomic coordinates in bohr, shape (natm, 3).
 * @param[in]     cell    Optional 3x3 lattice matrix in bohr (NULL for open BC).
 * @param[in]     energy  Reference total energy (or delta-ML energy) in Hartree.
 * @param[in]     forces  Optional reference forces in Ha/bohr, shape (natm, 3).
 * @param[in,out] weights Posterior mean weights, shape (d,), updated in place.
 * @param[in,out] cov     Posterior covariance matrix, shape (d, d), updated in place.
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_bayes_frame(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int natm,
    const int *species, const double *xyz, const double *cell, double energy,
    const double *forces, double *weights, double *cov);

/**
 * @brief Solve batch Bayesian ridge regression via Cholesky factorization.
 *
 * Computes A = prior_alpha * I + Phi^T diag(precisions) Phi, factorizes A = L L^T via
 * gdft_chol(), and writes posterior mean weights = A^-1 Phi^T diag(precisions) targets
 * and posterior covariance cov = A^-1.
 *
 * @param[in]  blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]  cfg        Optional configuration (NULL uses defaults).
 * @param[in]  n_obs      Number of scalar observations (n_obs >= 0).
 * @param[in]  phi_rows   Observation feature matrix, shape (n_obs, d).
 * @param[in]  targets    Observation target values, shape (n_obs,).
 * @param[in]  precisions Optional per-observation noise precisions, shape (n_obs,).
 * @param[out] weights    Output posterior mean weights, shape (d,).
 * @param[out] cov        Output posterior covariance matrix, shape (d, d).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_bayes_solve(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int n_obs,
    const double *phi_rows, const double *targets, const double *precisions, double *weights,
    double *cov);

/**
 * @brief Compute Bayesian predictive epistemic energy variance and per-atom force uncertainty.
 *
 * Evaluates sigma_E^2 = phi_E^T cov phi_E and sigma_{F,i} = sqrt(sum_a phi_{F,i,a}^T cov phi_{F,i,a}).
 *
 * @param[in]  blas           Optional BLAS dispatch table (may be NULL).
 * @param[in]  cfg            Optional configuration (NULL uses defaults).
 * @param[in]  natm           Number of atoms (natm >= 1).
 * @param[in]  species        Species index per atom, shape (natm,).
 * @param[in]  xyz            Atomic coordinates in bohr, shape (natm, 3).
 * @param[in]  cell           Optional 3x3 lattice matrix in bohr (NULL for open BC).
 * @param[in]  cov            Posterior covariance matrix, shape (d, d).
 * @param[out] energy_var_out Optional predictive energy variance in Ha^2 (may be NULL).
 * @param[out] force_unc_out  Optional per-atom force std dev in Ha/bohr, shape (natm,).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_bayes_unc(const gdft_blas *blas, const gdft_mlip_cfg *cfg, int natm,
    const int *species, const double *xyz, const double *cell, const double *cov,
    double *energy_var_out, double *force_unc_out);

/**
 * @brief Execute one Velocity-Verlet (NVE) or BAOAB Langevin (NVT) MD half-step.
 *
 * Stage 0 applies the first velocity half-kick, position drift, and (when friction_au > 0)
 * the Ornstein-Uhlenbeck thermostat update. Stage 1 applies the second velocity half-kick
 * after force evaluation at the new coordinates and computes kinetic energy.
 *
 * @param[in]     cfg       Optional configuration (NULL uses defaults).
 * @param[in]     natm      Number of atoms (natm >= 1).
 * @param[in]     masses_au Atomic masses in electron masses (m_e), shape (natm,).
 * @param[in]     forces    Atomic forces in Ha/bohr, shape (natm, 3).
 * @param[in]     stage     0 for first half-step + position drift, 1 for second half-kick.
 * @param[in,out] xyz       Atomic coordinates in bohr, shape (natm, 3).
 * @param[in,out] vel       Atomic velocities in bohr/au, shape (natm, 3).
 * @param[in,out] rng_state Optional 64-bit PRNG state for Langevin thermostat.
 * @param[out]    ekin_out  Optional kinetic energy in Hartree (may be NULL).
 * @return GDFT_OK (0) on success, or a non-zero GDFT_ERR_* status code.
 */
int gdft_mlip_md_step(const gdft_mlip_cfg *cfg, int natm, const double *masses_au,
    const double *forces, int stage, double *xyz, double *vel, uint64_t *rng_state,
    double *ekin_out);

#ifdef __cplusplus
}
#endif
