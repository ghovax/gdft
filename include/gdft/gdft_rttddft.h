/**
 * @file gdft_rttddft.h
 * @brief Native C11 float64 Real-Time TDDFT (RT-TDDFT) and Ehrenfest dynamics.
 *
 * Propagates the complex one-particle density matrix in the Lowdin orthonormal
 * basis under arbitrary time-dependent electric fields using exact unitary
 * matrix exponentials (2nd-order Magnus predictor-corrector or Enforced
 * Time-Reversal Symmetry), computes broadband absorption cross-sections and
 * high-harmonic generation (HHG) spectra via gdft_fft1d, and supports coupled
 * Velocity-Verlet Ehrenfest nuclear dynamics.
 */
#pragma once
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default electronic propagation time step (atomic units of time). */
#define GDFT_RT_DT 0.0625

/** @brief Default number of electronic propagation steps. */
#define GDFT_RT_NSTEPS 256

/** @brief Default predictor-corrector self-consistency tolerance. */
#define GDFT_RT_PC_TOL 1e-10

/** @brief Default maximum predictor-corrector iterations per step. */
#define GDFT_RT_PC_MAX_ITER 8

/** @brief Default external electric field amplitude (atomic units). */
#define GDFT_RT_FIELD_AMP 1e-4

/** @brief Default exponential damping constant for spectral FFT (atomic units). */
#define GDFT_RT_DAMP_GAMMA 0.0

/** @brief Default ground-state SCF convergence tolerance (Hartree). */
#define GDFT_RT_SCF_TOL 1e-10

/** @brief Default auxiliary fitting batch size for complex DF exchange. */
#define GDFT_RT_DF_CHUNK 64

/** @brief Default nuclear Velocity-Verlet update stride in electronic steps. */
#define GDFT_RT_NUC_STRIDE 1

/** @brief Default overlap and natural-orbital eigenvalue floor. */
#define GDFT_RT_EIG_CUT 1e-12

/** @brief Default polarization vector and field amplitude norm floor. */
#define GDFT_RT_NORM_CUT 1e-15

/** @brief Default imaginary density Frobenius norm skip threshold for complex exchange. */
#define GDFT_RT_IM_CUT 1e-18

/** @brief Default XC quadrature density screening threshold. */
#define GDFT_RT_XC_DENS_CUT 1e-12

/** @brief Unitary electronic propagator algorithm. */
typedef enum {
    GDFT_RT_MAGNUS2 = 0, /**< Second-order Magnus predictor-corrector propagator. */
    GDFT_RT_ETRS = 1     /**< Enforced Time-Reversal Symmetry (ETRS) propagator. */
} gdft_rt_prop;

/** @brief External time-dependent electric field envelope type. */
typedef enum {
    GDFT_FIELD_DELTA = 0, /**< Instantaneous Dirac delta kick applied at t = 0+. */
    GDFT_FIELD_GAUSS = 1, /**< Gaussian-enveloped carrier laser pulse with optional chirp. */
    GDFT_FIELD_CW = 2     /**< Continuous-wave sinusoidal electric field. */
} gdft_rt_field;

/**
 * @brief Configuration parameters for RT-TDDFT and Ehrenfest dynamics.
 *
 * All quantities are in atomic units (Hartree, bohr, a.u. time, a.u. electric field).
 */
typedef struct {
    double dt;               /**< Electronic time step (a.u. time). */
    int64_t n_steps;         /**< Number of propagation steps (trajectory has n_steps + 1 points). */
    double pc_tol;           /**< Predictor-corrector Frobenius norm convergence tolerance. */
    int pc_max_iter;         /**< Maximum predictor-corrector iterations per time step. */
    int propagator;          /**< Propagator selector (gdft_rt_prop: GDFT_RT_MAGNUS2 or GDFT_RT_ETRS). */
    int field_type;          /**< Electric field envelope selector (gdft_rt_field). */
    double field_amp;        /**< Electric field amplitude or delta-kick strength (a.u.). */
    double field_pol[3];     /**< Electric field polarization direction vector (normalized internally). */
    double field_omega;      /**< Carrier angular frequency omega_0 for GAUSS/CW fields (Hartree). */
    double field_t0;         /**< Pulse center time t_0 for GAUSS field (a.u. time). */
    double field_sigma;      /**< Gaussian pulse width sigma for GAUSS field (a.u. time). */
    double field_chirp;      /**< Linear chirp rate alpha for GAUSS field (a.u. time^-2). */
    double field_phase;      /**< Carrier-envelope phase phi in radians for GAUSS/CW fields. */
    double damp_gamma;       /**< Exponential damping rate gamma for FFT absorption spectrum (a.u.). */
    int ehrenfest;           /**< Non-zero to enable Velocity-Verlet Ehrenfest nuclear dynamics. */
    int nuc_stride;          /**< Nuclear update stride in electronic steps (default 1). */
    double scf_tol;          /**< Ground-state SCF gradient convergence tolerance (Hartree). */
    int df_chunk;            /**< Auxiliary batch size for complex DF exchange contraction. */
    double eig_cut;          /**< Overlap and natural-orbital eigenvalue floor (default 1e-12). */
    double norm_cut;         /**< Polarization vector and field amplitude norm floor (default 1e-15). */
    double im_cut;           /**< Imaginary density Frobenius norm skip threshold for complex exchange (default 1e-18). */
    double xc_dens_cut;      /**< XC quadrature density screening cutoff (default 1e-12). */
    int nthreads;            /**< OpenMP thread count (0 inherits job->nthreads). */
    const double *vel_init;  /**< Optional initial nuclear velocities (natm, 3) in a.u., or NULL for zero. */
} gdft_rt_cfg;

/**
 * @brief Output diagnostics and caller-allocated trajectory/spectrum buffers for RT-TDDFT.
 *
 * All pointer fields are optional; any pointer set to NULL is skipped without allocation.
 * Trajectory arrays have length (n_steps + 1); spectral arrays have length (n_steps + 1) / 2 + 1.
 */
typedef struct {
    int64_t nao;              /**< Number of atomic orbitals. */
    int64_t nocc;             /**< Number of doubly occupied spatial orbitals. */
    int64_t n_steps;          /**< Number of propagation steps completed. */
    int64_t n_freq;           /**< Number of non-negative frequency bins ((n_steps + 1) / 2 + 1). */
    double e_init;            /**< Initial total energy at t = 0 (Hartree). */
    double e_final;           /**< Final total energy at t = n_steps * dt (Hartree). */
    double max_energy_drift;  /**< Maximum |E_tot(t) - E_tot(0)| across trajectory (Hartree). */
    double max_trace_err;     /**< Maximum |Tr(P(t) S) - N_e| across trajectory (electrons). */
    double max_herm_err;      /**< Maximum ||P'(t) - P'(t)^dagger||_F across trajectory. */
    double max_idemp_err;     /**< Maximum ||(P'(t)/2)^2 - P'(t)/2||_F across trajectory. */
    int pc_unconv_steps;      /**< Count of steps where predictor-corrector reached pc_max_iter. */
    double *time;             /**< Optional time grid (n_steps + 1,) in a.u. time. */
    double *dipole;           /**< Optional total dipole trajectory (n_steps + 1, 3) in a.u. */
    double *energy;           /**< Optional electronic total energy trajectory (n_steps + 1,) in Hartree. */
    double *kin_energy;       /**< Optional nuclear kinetic energy trajectory (n_steps + 1,) in Hartree. */
    double *field;            /**< Optional applied electric field trajectory (n_steps + 1, 3) in a.u. */
    double *freq;             /**< Optional angular frequency grid (n_freq,) in Hartree. */
    double *sigma;            /**< Optional absorption cross-section sigma(omega) (n_freq,) in a.u. */
    double *strength;         /**< Optional dipole strength function S(omega) (n_freq,) in Hartree^-1. */
    double *hhg;              /**< Optional HHG dipole acceleration power spectrum (n_freq,) in a.u. */
    double *dm_re;            /**< Optional final real AO density matrix (nao, nao), row-major. */
    double *dm_im;            /**< Optional final imaginary AO density matrix (nao, nao), row-major. */
    double *xyz_traj;         /**< Optional Ehrenfest nuclear positions (n_steps + 1, natm, 3) in bohr. */
    double *vel_traj;         /**< Optional Ehrenfest nuclear velocities (n_steps + 1, natm, 3) in a.u. */
} gdft_rt_res;

/**
 * @brief Initialize an RT-TDDFT configuration struct with standard defaults.
 *
 * Sets dt = 0.0625, n_steps = 256, pc_tol = 1e-10, pc_max_iter = 8,
 * field_amp = 1e-4, damp_gamma = 0.0, propagator = GDFT_RT_MAGNUS2,
 * field_type = GDFT_FIELD_DELTA, field_pol = {1, 0, 0}, scf_tol = 1e-10,
 * df_chunk = 64, eig_cut = 1e-12, norm_cut = 1e-15, im_cut = 1e-18,
 * xc_dens_cut = 1e-12, nuc_stride = 1, and ehrenfest = 0.
 *
 * @param[out] cfg Configuration struct to initialize.
 */
void gdft_rt_cfg_init(gdft_rt_cfg *cfg);

/**
 * @brief Evaluate the external electric field vector E(t) at time t.
 *
 * Returns zero for GDFT_FIELD_DELTA (which is applied analytically as a
 * unitary kick at t = 0+), a chirped Gaussian-enveloped carrier for
 * GDFT_FIELD_GAUSS, and a sinusoidal carrier for GDFT_FIELD_CW.
 *
 * @param[in]  cfg   RT-TDDFT configuration specifying field parameters.
 * @param[in]  t     Evaluation time in atomic units.
 * @param[out] e_out Output 3-component electric field vector in atomic units.
 * @return Euclidean norm |E(t)| in atomic units.
 */
double gdft_rt_field_eval(const gdft_rt_cfg *cfg, double t, double *e_out);

/**
 * @brief Compute broadband absorption and HHG spectra from a dipole trajectory via gdft_fft1d.
 *
 * Evaluates the one-sided damped Fourier transform of the induced dipole
 * delta_mu(t) = mu(t) - mu(0) projected along the unit polarization pol to
 * obtain the dipole strength function S(omega) and absorption cross-section
 * sigma(omega), and evaluates the Hann-windowed dipole acceleration power
 * spectrum |a(omega)|^2 for high-harmonic generation (HHG).
 *
 * @param[in]  n_pts        Number of trajectory time samples (>= 4).
 * @param[in]  dt           Uniform time step in atomic units (> 0).
 * @param[in]  dipole       Dipole moment trajectory (n_pts, 3), row-major, in atomic units.
 * @param[in]  pol          3-component polarization direction vector (normalized internally).
 * @param[in]  field_amp    Delta-kick amplitude in atomic units (used to normalize sigma/strength).
 * @param[in]  damp_gamma   Exponential damping rate in atomic units (>= 0).
 * @param[out] freq_out     Optional angular frequency grid (n_pts / 2 + 1,) in Hartree.
 * @param[out] sigma_out    Optional absorption cross-section (n_pts / 2 + 1,) in a.u.
 * @param[out] strength_out Optional dipole strength function (n_pts / 2 + 1,) in Hartree^-1.
 * @param[out] hhg_out      Optional HHG dipole acceleration power spectrum (n_pts / 2 + 1,) in a.u.
 * @return 0 on success, or non-zero error code on invalid arguments or arena exhaustion.
 */
int gdft_rt_spectrum(int64_t n_pts, double dt, const double *dipole, const double *pol,
    double field_amp, double damp_gamma, double *freq_out, double *sigma_out,
    double *strength_out, double *hhg_out);

/**
 * @brief Run closed-shell Real-Time TDDFT or Ehrenfest dynamics propagation.
 *
 * Converges the initial ground-state SCF reference via gdft_scf_run, applies
 * an analytical delta kick when cfg->field_type == GDFT_FIELD_DELTA, propagates
 * the complex density matrix in the Lowdin orthonormal basis with exact
 * complex Fock builds and unitary matrix exponentials, optionally updates
 * nuclear coordinates via Velocity-Verlet Ehrenfest dynamics, and computes
 * spectral observables via gdft_rt_spectrum.
 *
 * @param[in]  job Molecular geometry, basis, functional, and backend dispatch table.
 * @param[in]  cfg RT-TDDFT and Ehrenfest configuration (NULL uses gdft_rt_cfg_init defaults).
 * @param[out] res Output diagnostics and caller-allocated trajectory/spectrum buffers.
 * @return 0 on success, or non-zero GDFT error code on invalid input or failure.
 */
int gdft_rt_run(const gdft_job *job, const gdft_rt_cfg *cfg, gdft_rt_res *res);

#ifdef __cplusplus
}
#endif
