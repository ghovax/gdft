/**
 * @file gdft_qmc.h
 * @brief Native C11 float64 Slater-Jastrow Variational and Fixed-Node Diffusion Monte Carlo.
 */
#pragma once
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default number of Monte Carlo walkers in the ensemble. */
#define GDFT_QMC_NWALKERS 128
/** @brief Default number of production statistical blocks. */
#define GDFT_QMC_NBLOCKS 64
/** @brief Default number of Monte Carlo sweeps per block. */
#define GDFT_QMC_NSTEPS_BLOCK 16
/** @brief Default number of equilibration blocks before production. */
#define GDFT_QMC_NEQUIL_BLOCKS 16
/** @brief Default VMC drift-diffusion proposal time step in Ha^-1. */
#define GDFT_QMC_VMC_STEP 0.5
/** @brief Default DMC imaginary-time step in Ha^-1 (1 / 64). */
#define GDFT_QMC_DMC_DT 0.015625
/** @brief Default deterministic PRNG seed. */
#define GDFT_QMC_SEED 42ULL
/** @brief Default flag enabling the Pade Kato-cusp Jastrow factor. */
#define GDFT_QMC_USE_JASTROW 1
/** @brief Default opposite-spin e-e Pade denominator parameter b_ud in bohr^-1. */
#define GDFT_QMC_JASTROW_B_UD 1.0
/** @brief Default same-spin e-e Pade denominator parameter b_uu in bohr^-1. */
#define GDFT_QMC_JASTROW_B_UU 1.0
/** @brief Default electron-nucleus Pade numerator parameter c_en in bohr^-1. */
#define GDFT_QMC_JASTROW_C_EN 0.0
/** @brief Default electron-nucleus Pade denominator parameter d_en in bohr^-1. */
#define GDFT_QMC_JASTROW_D_EN 1.0
/** @brief Default maximum Stochastic Reconfiguration parameter step. */
#define GDFT_QMC_JASTROW_SR_STEP 0.25
/** @brief Default diagonal Tikhonov regularization for the SR overlap matrix. */
#define GDFT_QMC_JASTROW_SR_REG 1e-2
/** @brief Default number of Stochastic Reconfiguration iterations. */
#define GDFT_QMC_JASTROW_SR_ITER 8
/** @brief Default population-control damping factor for DMC trial energy E_T. */
#define GDFT_QMC_DMC_ET_DAMP 0.125
/** @brief Default Gaussian exponent screening cutoff in gdft_xc_bas_eval. */
#define GDFT_QMC_AO_EXP_CUT 64.0
/** @brief Default minimum interparticle distance floor in bohr for Coulomb and Jastrow terms. */
#define GDFT_QMC_R_MIN 1e-12
/** @brief Default minimum determinant and LU pivot magnitude cutoff. */
#define GDFT_QMC_DET_MIN 1e-300
/** @brief Default maximum walker initialization retry attempts. */
#define GDFT_QMC_INIT_RETRIES 64
/** @brief Default lower bound on optimized e-e Jastrow parameters b_ud and b_uu in bohr^-1. */
#define GDFT_QMC_JASTROW_B_MIN 0.125
/** @brief Default upper bound on optimized e-e Jastrow parameters b_ud and b_uu in bohr^-1. */
#define GDFT_QMC_JASTROW_B_MAX 16.0
/** @brief Default symmetric bound on optimized e-n Jastrow parameter |c_en| in bohr^-1. */
#define GDFT_QMC_JASTROW_C_MAX 2.0
/** @brief Default pivot singularity cutoff for the 3x3 Stochastic Reconfiguration linear solve. */
#define GDFT_QMC_SR_PIVOT_CUT 1e-18
/** @brief Default minimum effective sample size fraction for correlated-sampling line search. */
#define GDFT_QMC_SR_ESS_MIN 0.25
/** @brief Default additive diagonal shift factor multiplying jastrow_sr_reg in SR. */
#define GDFT_QMC_SR_DIAG_SHIFT 1e-6
/** @brief Default number of backtracking line-search trial steps in SR. */
#define GDFT_QMC_SR_BT_STEPS 8
/** @brief Default geometric backtracking step scale factor in SR. */
#define GDFT_QMC_SR_BT_SCALE 0.5
/** @brief Default minimum local-energy cutoff floor in Hartree for DMC branching. */
#define GDFT_QMC_DMC_ECUT_MIN 2.0
/** @brief Default coefficient multiplying 1/sqrt(dmc_dt) for DMC local-energy cutoff. */
#define GDFT_QMC_DMC_ECUT_SCALE 2.0
/** @brief Default symmetric clamp on the DMC branching weight exponent. */
#define GDFT_QMC_DMC_EXP_CLAMP 10.0

/**
 * @brief Configurable parameters and tolerances for Slater-Jastrow VMC and Fixed-Node DMC.
 *
 * Initialize with gdft_qmc_cfg_init() before overriding fields. All lengths are in bohr,
 * energies in Hartree, and time steps in inverse Hartree.
 */
typedef struct {
    int n_walkers;            /**< Number of Monte Carlo walkers in the ensemble (default 128). */
    int n_blocks;             /**< Number of production statistical blocks (default 64). */
    int n_steps_block;        /**< Number of Monte Carlo sweeps per block (default 16). */
    int n_equil_blocks;       /**< Number of equilibration blocks before production (default 16). */
    double vmc_step;          /**< VMC drift-diffusion proposal time step in Ha^-1 (default 0.5). */
    double dmc_dt;            /**< DMC imaginary-time step in Ha^-1 (default 0.015625). */
    uint64_t seed;            /**< Deterministic PRNG seed (default 42). */
    int use_jastrow;          /**< Non-zero to enable Pade Kato-cusp Jastrow factor; 0 for pure Slater (default 1). */
    double jastrow_b_ud;      /**< Opposite-spin e-e Pade denominator parameter b_ud in bohr^-1 (default 1.0). */
    double jastrow_b_uu;      /**< Same-spin e-e Pade denominator parameter b_uu in bohr^-1 (default 1.0). */
    double jastrow_c_en;      /**< Electron-nucleus Pade numerator parameter c_en in bohr^-1 (default 0.0). */
    double jastrow_d_en;      /**< Electron-nucleus Pade denominator parameter d_en in bohr^-1 (default 1.0). */
    double jastrow_sr_step;   /**< Maximum Stochastic Reconfiguration parameter step (default 0.25). */
    double jastrow_sr_reg;    /**< Diagonal Tikhonov regularization for SR overlap matrix (default 1e-2). */
    int jastrow_sr_iter;      /**< Number of Stochastic Reconfiguration iterations (default 8). */
    double dmc_et_damp;       /**< Population-control damping factor for DMC trial energy E_T (default 0.125). */
    double ao_exp_cut;        /**< Gaussian exponent screening cutoff in gdft_xc_bas_eval (default 64.0). */
    double r_min;             /**< Interparticle distance floor in bohr for Coulomb and Jastrow terms (default 1e-12). */
    double det_min;           /**< Minimum determinant and LU pivot magnitude cutoff (default 1e-300). */
    int init_retries;         /**< Maximum walker initialization retry attempts (default 64). */
    double jastrow_b_min;     /**< Lower bound on optimized b_ud and b_uu in bohr^-1 (default 0.125). */
    double jastrow_b_max;     /**< Upper bound on optimized b_ud and b_uu in bohr^-1 (default 16.0). */
    double jastrow_c_max;     /**< Symmetric bound on optimized |c_en| in bohr^-1 (default 2.0). */
    double sr_pivot_cut;      /**< Pivot singularity cutoff for the 3x3 SR linear solve (default 1e-18). */
    double sr_ess_min;        /**< Minimum effective sample size fraction for SR correlated sampling (default 0.25). */
    double sr_diag_shift;     /**< Additive diagonal shift factor multiplying jastrow_sr_reg in SR (default 1e-6). */
    int sr_bt_steps;          /**< Number of backtracking line-search trial steps in SR (default 8). */
    double sr_bt_scale;       /**< Geometric backtracking step scale factor in SR (default 0.5). */
    double dmc_ecut_min;      /**< Minimum local-energy cutoff floor in Hartree for DMC branching (default 2.0). */
    double dmc_ecut_scale;    /**< Coefficient multiplying 1/sqrt(dmc_dt) for DMC local-energy cutoff (default 2.0). */
    double dmc_exp_clamp;     /**< Symmetric clamp on the DMC branching weight exponent (default 10.0). */
} gdft_qmc_cfg;

/**
 * @brief Summary statistics returned by VMC, Jastrow optimization, and Fixed-Node DMC kernels.
 *
 * Energies are in Hartree and local-energy variance in Hartree^2.
 */
typedef struct {
    double energy;       /**< Block-averaged total energy in Hartree. */
    double stderr_e;     /**< Standard error of the block mean in Hartree. */
    double var_e;        /**< Local energy variance sigma_E^2 in Hartree^2. */
    double accept_rate;  /**< Metropolis single-electron acceptance ratio in [0, 1]. */
    double e_trial;      /**< Final DMC reference energy E_T (or VMC energy) in Hartree. */
    double jastrow_b_ud; /**< Final opposite-spin Pade parameter b_ud in bohr^-1. */
    double jastrow_b_uu; /**< Final same-spin Pade parameter b_uu in bohr^-1. */
    double jastrow_c_en; /**< Final electron-nucleus Pade parameter c_en in bohr^-1. */
    int n_samples;       /**< Total production walker-step samples accumulated. */
} gdft_qmc_res;

/**
 * @brief Initialize a QMC configuration struct with standard power-of-two/ten defaults.
 *
 * @param[out] cfg Configuration struct to initialize; ignored if NULL.
 */
void gdft_qmc_cfg_init(gdft_qmc_cfg *cfg);

/**
 * @brief Evaluate Slater-Jastrow log wavefunction, sign, drift, Laplacian ratio, and local energy.
 *
 * Evaluates @f$ \ln|\Psi_T(\mathbf{R})| @f$, @f$ \mathrm{sign}(\Psi_T) @f$,
 * @f$ \nabla_i \ln|\Psi_T| @f$, @f$ \nabla_i^2 \Psi_T / \Psi_T @f$, and
 * @f$ E_L(\mathbf{R}) @f$ at a single 3D electron configuration. Supports both RHF
 * (@p c_dn may equal @p c_up or NULL when @p n_up == @p n_dn) and UHF, and both
 * spherical and Cartesian GTO basis sets. Any output pointer may be NULL.
 *
 * @param[in]  job      Initialized molecular job descriptor providing geometry and basis.
 * @param[in]  cfg      QMC configuration, or NULL to use gdft_qmc_cfg_init() defaults.
 * @param[in]  n_up     Number of spin-up electrons (>= 1).
 * @param[in]  n_dn     Number of spin-down electrons (>= 0).
 * @param[in]  c_up     Occupied spin-up MO coefficients, shape (nao, n_up) row-major.
 * @param[in]  c_dn     Occupied spin-down MO coefficients, shape (nao, n_dn) row-major (or NULL if n_dn == 0 or RHF).
 * @param[in]  pos      Electron coordinates in bohr, shape (n_up + n_dn, 3) row-major.
 * @param[out] log_psi  Optional output @f$ \ln|\Psi_T(\mathbf{R})| @f$.
 * @param[out] sign_psi Optional output wavefunction sign (+1, -1, or 0 if singular).
 * @param[out] grad     Optional output drift velocity @f$ \nabla_i \ln|\Psi_T| @f$, shape (n_elec, 3).
 * @param[out] lap      Optional output Laplacian ratio @f$ \nabla_i^2 \Psi_T / \Psi_T @f$, shape (n_elec,).
 * @param[out] e_loc    Optional output local energy @f$ E_L(\mathbf{R}) @f$ in Hartree.
 * @return 0 on success, or non-zero on invalid input or singular determinant.
 */
int gdft_qmc_eval_wfn(const gdft_job *job, const gdft_qmc_cfg *cfg, int n_up, int n_dn,
    const double *c_up, const double *c_dn, const double *pos,
    double *log_psi, int *sign_psi, double *grad, double *lap, double *e_loc);

/**
 * @brief Run drift-diffusion Metropolis-Hastings Variational Monte Carlo (VMC).
 *
 * Propagates an ensemble of walkers using single-electron drift-diffusion proposals
 * with exact Green's-function acceptance ratios and deterministic per-walker PRNG
 * streams, accumulating block-averaged local energy, standard error, and variance.
 *
 * @param[in]  job  Initialized molecular job descriptor providing geometry, basis, and thread count.
 * @param[in]  cfg  QMC configuration, or NULL to use gdft_qmc_cfg_init() defaults.
 * @param[in]  n_up Number of spin-up electrons (>= 1).
 * @param[in]  n_dn Number of spin-down electrons (>= 0).
 * @param[in]  c_up Occupied spin-up MO coefficients, shape (nao, n_up) row-major.
 * @param[in]  c_dn Occupied spin-down MO coefficients, shape (nao, n_dn) row-major (or NULL if n_dn == 0 or RHF).
 * @param[out] res  Output VMC statistics struct.
 * @return 0 on success, or non-zero on error.
 */
int gdft_qmc_vmc(const gdft_job *job, const gdft_qmc_cfg *cfg, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res);

/**
 * @brief Optimize Pade Jastrow parameters via Stochastic Reconfiguration and correlated-sampling line search.
 *
 * Updates @c cfg->jastrow_b_ud, @c cfg->jastrow_b_uu, and @c cfg->jastrow_c_en in place
 * to minimize the variational energy, and writes the final VMC metrics into @p res.
 *
 * @param[in]     job  Initialized molecular job descriptor.
 * @param[in,out] cfg  QMC configuration whose Jastrow parameters are updated in place.
 * @param[in]     n_up Number of spin-up electrons (>= 1).
 * @param[in]     n_dn Number of spin-down electrons (>= 0).
 * @param[in]     c_up Occupied spin-up MO coefficients, shape (nao, n_up) row-major.
 * @param[in]     c_dn Occupied spin-down MO coefficients, shape (nao, n_dn) row-major.
 * @param[out]    res  Optional output VMC statistics at the optimized parameters.
 * @return 0 on success, or non-zero on error.
 */
int gdft_qmc_jastrow_fit(const gdft_job *job, gdft_qmc_cfg *cfg, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res);

/**
 * @brief Run importance-sampled Fixed-Node Diffusion Monte Carlo (DMC).
 *
 * Initializes walkers via VMC equilibration, then propagates with Umrigar-Nightingale-Runge
 * drift cutoff, fixed-node sign rejection, local-energy branching weights, stochastic comb
 * population control, and dynamic trial-energy updates.
 *
 * @param[in]  job  Initialized molecular job descriptor providing geometry, basis, and thread count.
 * @param[in]  cfg  QMC configuration, or NULL to use gdft_qmc_cfg_init() defaults.
 * @param[in]  n_up Number of spin-up electrons (>= 1).
 * @param[in]  n_dn Number of spin-down electrons (>= 0).
 * @param[in]  c_up Occupied spin-up MO coefficients, shape (nao, n_up) row-major.
 * @param[in]  c_dn Occupied spin-down MO coefficients, shape (nao, n_dn) row-major (or NULL if n_dn == 0 or RHF).
 * @param[out] res  Output DMC statistics struct.
 * @return 0 on success, or non-zero on error.
 */
int gdft_qmc_dmc(const gdft_job *job, const gdft_qmc_cfg *cfg, int n_up, int n_dn,
    const double *c_up, const double *c_dn, gdft_qmc_res *res);

#ifdef __cplusplus
}
#endif
