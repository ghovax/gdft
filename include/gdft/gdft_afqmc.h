/**
 * @file gdft_afqmc.h
 * @brief Native C11 float64 Phaseless Auxiliary-Field Quantum Monte Carlo (AFQMC).
 */
#pragma once

#include "gdft_blas.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default number of Monte Carlo walkers. */
#define GDFT_AFQMC_NWALKERS 128
/** @brief Default number of measurement blocks. */
#define GDFT_AFQMC_NBLOCKS 64
/** @brief Default imaginary-time steps per block. */
#define GDFT_AFQMC_NSTEPS_BLOCK 16
/** @brief Default equilibration blocks discarded before measurement. */
#define GDFT_AFQMC_NEQUIL_BLOCKS 16
/** @brief Default imaginary-time step in Ha^-1 (1 / 128). */
#define GDFT_AFQMC_DT 0.0078125
/** @brief Default steps between walker MGS/QR re-orthogonalizations. */
#define GDFT_AFQMC_REORTH_STEPS 4
/** @brief Default steps between stochastic comb population control. */
#define GDFT_AFQMC_POP_CTRL_STEPS 8
/** @brief Default deterministic PRNG seed. */
#define GDFT_AFQMC_SEED 42
/** @brief Default Taylor expansion order for the HS exponential propagator. */
#define GDFT_AFQMC_TAYLOR_ORDER 8
/** @brief Default multiplier for the sqrt(2/dt) local-energy outlier cap. */
#define GDFT_AFQMC_ENERGY_CAP 1.0
/** @brief Default magnitude cap per auxiliary-field force-bias component. */
#define GDFT_AFQMC_FB_CAP 1.0
/** @brief Default singularity cutoff for overlap determinants and LU pivots. */
#define GDFT_AFQMC_OVLP_CUT 1e-12
/** @brief Default lower walker weight clamp (1 / 1024). */
#define GDFT_AFQMC_W_MIN 0.0009765625
/** @brief Default upper walker weight clamp. */
#define GDFT_AFQMC_W_MAX 16.0
/** @brief Default orthogonality norm cutoff in small complex SVD completion. */
#define GDFT_AFQMC_ORTH_CUT 1e-6
/** @brief Default LU pivot cutoff for determinant phase evaluation in complex SVD. */
#define GDFT_AFQMC_LU_PIVOT_CUT 1e-15

/** @brief Runtime configuration and numerical tolerances for phaseless AFQMC. */
typedef struct {
    int n_walkers;      /**< Number of Monte Carlo walkers (default 128). */
    int n_blocks;       /**< Number of measurement blocks (default 64). */
    int n_steps_block;  /**< Imaginary-time steps per block (default 16). */
    int n_equil_blocks; /**< Equilibration blocks discarded before measurement (default 16). */
    double dt;          /**< Imaginary-time step in Ha^-1 (default 0.0078125). */
    int reorth_steps;   /**< Steps between walker MGS/QR re-orthogonalizations (default 4). */
    int pop_ctrl_steps; /**< Steps between stochastic comb population control (default 8). */
    uint64_t seed;      /**< Deterministic splitmix64/xoshiro256** PRNG seed (default 42). */
    int use_gpu;        /**< Non-zero enables gdft_gpu_ops batched GEMM dispatch when available (default 0). */
    int taylor_order;   /**< Taylor expansion order for exp(V(x)) propagator (default 8). */
    double energy_cap;  /**< Outlier cap multiplier on sqrt(2/dt) local-energy guard (default 1.0). */
    double fb_cap;      /**< Maximum magnitude per force-bias component (default 1.0). */
    double ovlp_cut;    /**< Singularity cutoff for overlap determinants and LU pivots (default 1e-12). */
    double w_min;       /**< Lower weight clamp per walker (default 0.0009765625). */
    double w_max;       /**< Upper weight clamp per walker (default 16.0). */
    double orth_cut;    /**< Orthogonality norm cutoff in complex SVD completion (default 1e-6). */
    double lu_pivot_cut; /**< LU pivot cutoff for determinant phase in complex SVD (default 1e-15). */
    int nthreads;       /**< OpenMP thread count; 0 uses runtime default. */
} gdft_afqmc_cfg;

/** @brief Hamiltonian integrals and single- or multi-determinant trial wavefunction for AFQMC. */
typedef struct {
    int64_t nmo;           /**< Number of orthonormal spatial molecular orbitals M. */
    int64_t nchol;         /**< Number of 3-index Cholesky/DF vectors N_gamma. */
    int64_t na;            /**< Number of alpha electrons. */
    int64_t nb;            /**< Number of beta electrons. */
    double enuc;           /**< Nuclear repulsion plus frozen-core constant energy in Ha. */
    const double *h1;      /**< Real symmetric one-body Hamiltonian in MO basis, row-major (nmo, nmo), in Ha. */
    const double *chol_re; /**< Real part of 3-index Cholesky vectors L^gamma_{pq}, row-major (nchol, nmo, nmo). */
    const double *chol_im; /**< Optional imaginary part of L^gamma_{pq}, row-major (nchol, nmo, nmo), or NULL. */
    const double *psi_a;   /**< Single-det trial alpha orbitals in MO basis, row-major (nmo, na), or NULL. */
    const double *psi_b;   /**< Single-det trial beta orbitals in MO basis, row-major (nmo, nb), or NULL if RHF. */
    int64_t n_det;         /**< Number of trial determinants (1 for single-det, >= 1 for multi-det). */
    const int64_t *det_a;  /**< Multi-det alpha occupied MO indices, row-major (n_det, na), or NULL. */
    const int64_t *det_b;  /**< Multi-det beta occupied MO indices, row-major (n_det, nb), or NULL. */
    const double *det_c;   /**< Multi-det CI expansion coefficients (n_det,), or NULL. */
} gdft_afqmc_in;

/** @brief Block-averaged energy, statistical error bar, and diagnostics from phaseless AFQMC. */
typedef struct {
    double e_tot;      /**< Block-averaged total phaseless AFQMC energy in Ha. */
    double e_err;      /**< Standard error of e_tot across measurement blocks in Ha. */
    double e_trial;    /**< Exact mixed local energy of the initial trial state in Ha. */
    double e_corr;     /**< Correlation energy e_tot - e_trial in Ha. */
    double e_imag;     /**< Mean imaginary component of mixed local energy in Ha. */
    double avg_weight; /**< Mean total walker weight per population-control interval. */
    int64_t n_killed;  /**< Total walker deaths from cos(dtheta) <= 0 phaseless projection. */
    double *e_blocks;  /**< Optional caller-allocated array (n_blocks,) for per-block energies in Ha, or NULL. */
} gdft_afqmc_res;

/**
 * @brief Populate @p cfg with centralized default phaseless AFQMC parameters.
 * @param cfg Configuration struct to initialize (ignored if NULL).
 */
void gdft_afqmc_cfg_init(gdft_afqmc_cfg *cfg);

/**
 * @brief Evaluate exact mixed local energy and overlap for a single walker determinant.
 *
 * Computes @f$ O = \langle \Psi_T | \Phi \rangle @f$ and
 * @f$ E_L(\Phi) = \langle \Psi_T | \hat{H} | \Phi \rangle / \langle \Psi_T | \Phi \rangle @f$
 * for either a single-determinant (RHF/UHF) or multi-determinant (CI/CASSCF) trial state.
 *
 * @param blas CBLAS/LAPACK function pointer table.
 * @param in Hamiltonian integrals and trial wavefunction specification.
 * @param phi_a_re Real part of walker alpha orbitals, row-major (nmo, na).
 * @param phi_a_im Optional imaginary part of walker alpha orbitals, row-major (nmo, na), or NULL.
 * @param phi_b_re Optional real part of walker beta orbitals, row-major (nmo, nb), or NULL when nb == 0.
 * @param phi_b_im Optional imaginary part of walker beta orbitals, row-major (nmo, nb), or NULL.
 * @param e_re Output real part of mixed local energy in Ha.
 * @param e_im Output imaginary part of mixed local energy in Ha (may be NULL).
 * @param ovlp_re Output real part of overlap (may be NULL).
 * @param ovlp_im Output imaginary part of overlap (may be NULL).
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on invalid input or singular overlap.
 */
int gdft_afqmc_local_energy(const gdft_blas *blas, const gdft_afqmc_in *in, const double *phi_a_re,
    const double *phi_a_im, const double *phi_b_re, const double *phi_b_im, double *e_re, double *e_im,
    double *ovlp_re, double *ovlp_im);

/**
 * @brief Run phaseless Auxiliary-Field Quantum Monte Carlo propagation and block averaging.
 *
 * Performs mean-field background subtraction, hybrid importance-sampled Hubbard-Stratonovich
 * propagation with dynamic force bias, Taylor matrix exponential, cos(dtheta) phaseless
 * projection, periodic MGS re-orthogonalization, and stochastic comb population control.
 *
 * @param blas CBLAS/LAPACK function pointer table.
 * @param in Hamiltonian integrals and single- or multi-determinant trial wavefunction.
 * @param cfg Runtime configuration (if NULL, defaults from gdft_afqmc_cfg_init() are used).
 * @param res Output structure receiving block-averaged energy, error bar, and diagnostics.
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on failure.
 */
int gdft_afqmc_run(const gdft_blas *blas, const gdft_afqmc_in *in, const gdft_afqmc_cfg *cfg, gdft_afqmc_res *res);

#ifdef __cplusplus
}
#endif
