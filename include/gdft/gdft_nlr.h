/**
 * @file gdft_nlr.h
 * @brief Native C11 float64 quadratic and cubic optical response kernels (beta, gamma, TPA, ORD, ECD, MCD).
 */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default maximum simultaneous trial vectors per TD-SCF operator batch. */
#define GDFT_NLR_OPCAP 16

/** @brief Default auxiliary fitting block size for DF transition-exchange contractions. */
#define GDFT_NLR_TK_BLK 64

/** @brief Default grid point block size for XC response contractions. */
#define GDFT_NLR_XC_BLK 64

/** @brief Default minimum non-zero optical frequency magnitude in Hartree for ORD. */
#define GDFT_NLR_FREQ_CUT 1e-12

/** @brief Default frequency deduplication equality tolerance in Hartree for hyperpolarizability. */
#define GDFT_NLR_FREQ_EQ 1e-14

/** @brief Electric-dipole gauge selector for optical rotation and circular dichroism. */
typedef enum {
    GDFT_NLR_LEN = 0,    /**< Length gauge (origin-dependent in finite basis sets). */
    GDFT_NLR_VEL = 1,    /**< Unmodified velocity gauge. */
    GDFT_NLR_MODVEL = 2  /**< Modified-velocity gauge (exact gauge-origin invariance for isotropic ORD). */
} gdft_nlr_gauge;

/** @brief Tunable solver configuration for nonlinear and chiroptical response kernels. */
typedef struct {
    double resp_tol;      /**< TD-CPHF / CPHF Krylov relative residual tolerance (default 1e-10). */
    int resp_max_iter;    /**< Maximum Krylov linear solver iterations (default 64). */
    int resp_subspace;    /**< Maximum Krylov subspace dimension per solve (default 32). */
    int n_states;         /**< Number of lowest singlet TD-SCF states for TPA, ECD, and MCD (default 8). */
    double damping;       /**< Lorentzian damping parameter gamma in Ha for damped response (default 0.0). */
    int gauge;            /**< Gauge selector from gdft_nlr_gauge (default GDFT_NLR_MODVEL). */
    double res_slop;      /**< Krylov acceptance multiplier >= 1.0 (default 10.0). */
    double diag_flr;      /**< Krylov diagonal preconditioner floor in Ha (default 1e-12). */
    double dir_flr;       /**< Krylov candidate direction drop threshold (default 1e-12). */
    double rank_flr;      /**< Krylov Gram eigendecomposition rank cutoff (default 1e-12). */
    double xc_fd_step;    /**< Central finite-difference step for 3rd and 4th XC derivatives (default 1e-5). */
    double mcd_deg_cut;   /**< Near-degeneracy energy denominator cutoff in Ha for MCD B-term (default 1e-6). */
    int op_cap;           /**< Maximum simultaneous trial vectors per TD-SCF operator batch (default 16). */
    int tk_blk;           /**< Auxiliary fitting block size for DF transition-exchange contractions (default 64). */
    int xc_blk;           /**< Grid point block size for XC response contractions (default 64). */
    double freq_cut;      /**< Minimum non-zero optical frequency magnitude in Ha for ORD (default 1e-12). */
    double freq_eq;       /**< Frequency deduplication equality tolerance in Ha for hyperpolarizability (default 1e-14). */
    double origin[3];     /**< Explicit gauge origin (x, y, z) in bohr when use_origin is non-zero. */
    int use_origin;       /**< When 0, center gauge origin at nuclear charge center; otherwise use origin. */
    int nthreads;         /**< OpenMP thread count; 0 inherits job->nthreads. */
} gdft_nlr_cfg;

/** @brief First hyperpolarizability beta(-omega_sigma; omega1, omega2) and dynamic polarizabilities in a.u. */
typedef struct {
    double omega1;        /**< First incident optical frequency in Ha. */
    double omega2;        /**< Second incident optical frequency in Ha. */
    double alpha_w1[9];   /**< Dynamic polarizability alpha(-omega1; omega1), 3x3 row-major in a.u. */
    double alpha_w2[9];   /**< Dynamic polarizability alpha(-omega2; omega2), 3x3 row-major in a.u. */
    double alpha_ws[9];   /**< Dynamic polarizability alpha(-omega_sigma; omega_sigma), 3x3 row-major in a.u. */
    double beta[27];      /**< First hyperpolarizability beta_{ijk}(-omega_sigma; omega1, omega2), 3x3x3 row-major in a.u. */
    double beta_vec[3];   /**< Vector projection beta_i = (1/3) sum_j (beta_{ijj} + beta_{jij} + beta_{jji}) in a.u. */
    double beta_tot;      /**< Euclidean norm ||beta_vec||_2 in a.u. */
} gdft_nlr_beta_res;

/** @brief Static second hyperpolarizability gamma(0; 0, 0, 0) and lower-order response tensors in a.u. */
typedef struct {
    double alpha[9];      /**< Static polarizability alpha_{ij}(0; 0), 3x3 row-major in a.u. */
    double beta[27];      /**< Static first hyperpolarizability beta_{ijk}(0; 0, 0), 3x3x3 row-major in a.u. */
    double gamma[81];     /**< Static second hyperpolarizability gamma_{ijkl}(0; 0, 0, 0), 3x3x3x3 row-major in a.u. */
    double gamma_iso;     /**< Isotropic average (1/15) sum_{i,j} (gamma_{iijj} + gamma_{ijij} + gamma_{ijji}) in a.u. */
} gdft_nlr_gamma_res;

/** @brief Frequency-dependent optical rotation dispersion (ORD) Rosenfeld tensor in a.u. */
typedef struct {
    double omega;         /**< Incident optical frequency in Ha. */
    double g_prime[9];    /**< Electric-dipole magnetic-dipole Rosenfeld tensor G'_{ij}(omega), 3x3 row-major in a.u. */
    double beta_opt;      /**< Isotropic optical rotation parameter -Tr(G') / (3 omega) in a.u. */
    double alpha_iso;     /**< Isotropic dynamic polarizability Tr(alpha(-omega; omega)) / 3 in a.u. */
} gdft_nlr_ord_res;

/** @brief Caller-owned output buffers for TPA, ECD, and MCD excited-state nonlinear properties in a.u. */
typedef struct {
    int n_states;         /**< Actual number of singlet states computed (<= cfg->n_states). */
    double *exc_e;        /**< Singlet excitation energies in Ha, length cfg->n_states (optional). */
    double *osc;          /**< Dipole oscillator strengths (dimensionless), length cfg->n_states (optional). */
    double *rot_len;      /**< ECD rotatory strengths in length gauge in a.u., length cfg->n_states (optional). */
    double *rot_vel;      /**< ECD rotatory strengths in velocity gauge in a.u., length cfg->n_states (optional). */
    double *tpa_tensor;   /**< Symmetric TPA transition tensors S_{ab}^{0->n} in a.u., shape (cfg->n_states, 9) (optional). */
    double *tpa_lin;      /**< Linearly polarized TPA strengths delta_TPA^lin in a.u., length cfg->n_states (optional). */
    double *tpa_circ;     /**< Circularly polarized TPA strengths delta_TPA^circ in a.u., length cfg->n_states (optional). */
    double *mcd_b;        /**< MCD Faraday B-terms in a.u., length cfg->n_states (optional). */
} gdft_nlr_spec_res;

/**
 * @brief Populate @p cfg with standard nonlinear and chiroptical response defaults.
 *
 * Sets resp_tol = 1e-10, resp_max_iter = 64, resp_subspace = 32, n_states = 8,
 * damping = 0.0, gauge = GDFT_NLR_MODVEL, res_slop = 10.0, diag_flr = 1e-12,
 * dir_flr = 1e-12, rank_flr = 1e-12, xc_fd_step = 1e-5, mcd_deg_cut = 1e-6,
 * op_cap = 16, tk_blk = 64, xc_blk = 64, freq_cut = 1e-12, freq_eq = 1e-14,
 * use_origin = 0, and nthreads = 0.
 *
 * @param[out] cfg Configuration struct to initialize; ignored if NULL.
 */
void gdft_nlr_cfg_init(gdft_nlr_cfg *cfg);

/**
 * @brief Compute static or dynamic first hyperpolarizability beta(-omega_sigma; omega1, omega2).
 *
 * Covers static beta(0; 0, 0), electro-optic Pockels effect EOPE beta(-omega; omega, 0),
 * second harmonic generation SHG beta(-2 omega; omega, omega), and general sum-frequency
 * generation via frequency-dependent TD-CPHF and Wigner's 2n+1 rule for RHF and DFT.
 *
 * @param[in]  job    Closed-shell SCF/DFT job descriptor.
 * @param[in]  cfg    Response solver configuration; NULL uses gdft_nlr_cfg_init() defaults.
 * @param[in]  omega1 First incident frequency in Ha.
 * @param[in]  omega2 Second incident frequency in Ha.
 * @param[out] out    Populated first hyperpolarizability and dynamic polarizability tensors in a.u.
 * @return 0 on success, non-zero on invalid input or solver failure.
 */
int gdft_nlr_beta(const gdft_job *job, const gdft_nlr_cfg *cfg, double omega1, double omega2,
    gdft_nlr_beta_res *out);

/**
 * @brief Compute static second hyperpolarizability gamma(0; 0, 0, 0) via 2nd-order CPHF and 2n+1 rule.
 *
 * Evaluates exact static alpha, beta, and gamma tensors in atomic units for closed-shell RHF and DFT.
 *
 * @param[in]  job Closed-shell SCF/DFT job descriptor.
 * @param[in]  cfg Response solver configuration; NULL uses gdft_nlr_cfg_init() defaults.
 * @param[out] out Populated static alpha, beta, and gamma tensors in a.u.
 * @return 0 on success, non-zero on invalid input or solver failure.
 */
int gdft_nlr_gamma(const gdft_job *job, const gdft_nlr_cfg *cfg, gdft_nlr_gamma_res *out);

/**
 * @brief Compute frequency-dependent optical rotation dispersion (ORD) Rosenfeld tensor G'(omega).
 *
 * Supports length, velocity, and gauge-origin invariant modified-velocity gauges selected by cfg->gauge.
 *
 * @param[in]  job   Closed-shell SCF/DFT job descriptor.
 * @param[in]  cfg   Response solver configuration; NULL uses gdft_nlr_cfg_init() defaults.
 * @param[in]  omega Non-zero incident optical frequency in Ha.
 * @param[out] out   Populated Rosenfeld tensor G'_{ij}(omega) and isotropic optical rotation parameter in a.u.
 * @return 0 on success, non-zero on invalid input, zero frequency, or solver failure.
 */
int gdft_nlr_ord(const gdft_job *job, const gdft_nlr_cfg *cfg, double omega, gdft_nlr_ord_res *out);

/**
 * @brief Compute excited-state TPA transition tensors, ECD rotatory strengths, and MCD Faraday B-terms.
 *
 * Solves the lowest cfg->n_states singlet Casida TD-SCF/TD-DFT roots and evaluates symmetric
 * two-photon transition tensors S_{ab}^{0->n} with linear/circular cross-sections, length and
 * velocity ECD rotatory strengths, and MCD Faraday B-terms in atomic units.
 *
 * @param[in]     job Closed-shell SCF/DFT job descriptor.
 * @param[in]     cfg Response solver configuration; NULL uses gdft_nlr_cfg_init() defaults.
 * @param[in,out] out Caller-allocated output buffer struct; NULL array pointers are skipped.
 * @return 0 on success, non-zero on invalid input or solver failure.
 */
int gdft_nlr_tpa_cd(const gdft_job *job, const gdft_nlr_cfg *cfg, gdft_nlr_spec_res *out);

#ifdef __cplusplus
}
#endif
