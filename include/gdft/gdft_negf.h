/**
 * @file gdft_negf.h
 * @brief Native C11 float64 Non-Equilibrium Green's Functions (NEGF) quantum transport.
 *
 * Implements Sancho-Rubio quadratic decimation for orthogonal and non-orthogonal semi-infinite
 * leads, Landauer-Buttiker ballistic transmission, projected DOS, eigenchannel decomposition,
 * Gauss-Legendre non-equilibrium I-V integration, and Lowest-Order Expansion (LOE) inelastic
 * electron tunneling spectroscopy (IETS). All energies, Hamiltonians, biases, and vibrational
 * frequencies use atomic units (Hartree); temperatures use Kelvin.
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default Sancho-Rubio decimation convergence tolerance. */
#define GDFT_NEGF_SR_TOL 1e-12

/** @brief Default maximum Sancho-Rubio decimation iterations. */
#define GDFT_NEGF_SR_MAX_ITER 64

/** @brief Default retarded Green's function broadening eta in Hartree. */
#define GDFT_NEGF_ETA 1e-6

/** @brief Default device Green's function broadening eta_dev in Hartree. */
#define GDFT_NEGF_ETA_DEV 1e-12

/** @brief Default electronic temperature in Kelvin for Fermi-Dirac smearing. */
#define GDFT_NEGF_TEMP_K 300.0

/** @brief Default number of Gauss-Legendre quadrature nodes for I-V integration. */
#define GDFT_NEGF_N_QUAD 64

/** @brief Default Fermi tail integration cutoff in units of k_B T_e. */
#define GDFT_NEGF_FERMI_CUT 32.0

/** @brief Default spin degeneracy factor g_s (2.0 for spin-degenerate transport). */
#define GDFT_NEGF_SPIN_DEG 2.0

/** @brief Default Newton root tolerance for Gauss-Legendre I-V quadrature nodes. */
#define GDFT_NEGF_GL_TOL 1e-15

/** @brief Default maximum Newton iterations for Gauss-Legendre I-V quadrature nodes. */
#define GDFT_NEGF_GL_MAX_ITER 64

/** @brief Default small-argument Taylor cutoff for LOE Bose derivative h(u) = u / (exp(u) - 1). */
#define GDFT_NEGF_BOSE_TAYLOR 1e-4

/** @brief Default dimensionless exponential clamping threshold for Fermi-Dirac and Bose functions. */
#define GDFT_NEGF_EXP_CLAMP 64.0

/** @brief Semi-infinite lead propagation direction relative to inter-layer hopping H1. */
typedef enum {
    GDFT_NEGF_LEAD_RIGHT = 0, /**< Lead extends along +H1 (surface layer 0 couples to layer +1 via H1, S1). */
    GDFT_NEGF_LEAD_LEFT = 1   /**< Lead extends along -H1 (surface layer 0 couples to layer -1 via H1^H, S1^H). */
} gdft_negf_side;

/**
 * @brief Configurable tolerances and solver limits for NEGF quantum transport kernels.
 *
 * Initialize with gdft_negf_cfg_init() before overriding individual fields.
 */
typedef struct {
    double sr_tol;    /**< Sancho-Rubio coupling norm convergence tolerance (default 1e-12). */
    int sr_max_iter;  /**< Maximum Sancho-Rubio quadratic decimation iterations (default 64). */
    double eta;       /**< Retarded Green's function broadening eta in Hartree (default 1e-6). */
    double eta_dev;   /**< Device Green's function broadening eta_dev in Hartree (default 1e-12). */
    double temp_k;    /**< Electronic temperature in Kelvin for Fermi-Dirac smearing (default 300.0). */
    int n_quad;       /**< Number of Gauss-Legendre quadrature nodes for I-V integration (default 64). */
    double fermi_cut; /**< Fermi-Dirac tail cutoff in units of k_B T_e (default 32.0). */
    double spin_deg;   /**< Spin degeneracy factor g_s (default 2.0). */
    double gl_tol;     /**< Newton root tolerance for Gauss-Legendre I-V quadrature (default 1e-15). */
    int gl_max_iter;   /**< Maximum Newton iterations for Gauss-Legendre quadrature (default 64). */
    double bose_taylor;/**< Small-argument Taylor cutoff for LOE Bose derivatives (default 1e-4). */
    double exp_clamp;  /**< Exponential overflow clamp for Fermi-Dirac and Bose factors (default 64.0). */
    int nthreads;      /**< OpenMP thread count (<= 0 uses 1; default 1). */
} gdft_negf_cfg;

/**
 * @brief Initialize a gdft_negf_cfg structure with default tolerances and limits.
 *
 * @param cfg Configuration struct to populate.
 */
void gdft_negf_cfg_init(gdft_negf_cfg *cfg);

/**
 * @brief Compute the exact semi-infinite lead surface Green's function via Sancho-Rubio decimation.
 *
 * Solves the semi-infinite principal-layer Dyson equation for complex energy z = energy + i*eta.
 * All complex matrices use interleaved [re, im] float64 row-major layout of length 2 * nb * nb.
 * Pass NULL for s0 or s1 to specify an orthogonal lead (S0 = I, S1 = 0).
 *
 * @param blas      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nb        Number of orbitals per lead principal layer (nb >= 1).
 * @param h0        Onsite principal-layer Hamiltonian H0, shape (nb, nb) complex.
 * @param s0        Optional onsite overlap S0, shape (nb, nb) complex (NULL implies identity).
 * @param h1        Inter-layer hopping Hamiltonian H1 (layer i to i+1), shape (nb, nb) complex.
 * @param s1        Optional inter-layer overlap S1, shape (nb, nb) complex (NULL implies zero).
 * @param energy    Real energy E in Hartree.
 * @param side      GDFT_NEGF_LEAD_RIGHT (+H1 bulk) or GDFT_NEGF_LEAD_LEFT (-H1 bulk).
 * @param cfg       Optional solver configuration (NULL uses defaults).
 * @param g_surf    Output retarded surface Green's function g_s^r(E), shape (nb, nb) complex.
 * @param iters_out Optional output receiving Sancho-Rubio iterations performed (may be NULL).
 * @return GDFT_OK (0) on success, GDFT_ERR_NOT_CONVERGED if max iterations reached, or GDFT_ERR_*.
 */
int gdft_negf_surface_gf(const gdft_blas *blas, int nb, const double *h0, const double *s0,
    const double *h1, const double *s1, double energy, int side, const gdft_negf_cfg *cfg,
    double *g_surf, int *iters_out);

/**
 * @brief Compute lead self-energy Sigma^r(E) and optional Hermitian broadening Gamma(E).
 *
 * Evaluates Sigma^r(z) = (z S_DL - V_DL) g_surf(z) (z S_DL^H - V_DL^H) with z = energy + i*eta
 * and Gamma(E) = i (Sigma^r - Sigma^a). Pass NULL for s_dl when device-lead overlap is zero.
 *
 * @param blas   Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd     Number of device orbitals (nd >= 1).
 * @param nb     Number of lead principal-layer orbitals (nb >= 1).
 * @param v_dl   Device-to-lead coupling Hamiltonian V_DL, shape (nd, nb) complex.
 * @param s_dl   Optional device-to-lead overlap S_DL, shape (nd, nb) complex (NULL implies zero).
 * @param g_surf Retarded lead surface Green's function g_s^r(E), shape (nb, nb) complex.
 * @param energy Real energy E in Hartree.
 * @param cfg    Optional solver configuration (NULL uses defaults).
 * @param sigma  Output retarded self-energy Sigma^r(E), shape (nd, nd) complex.
 * @param gamma  Optional output Hermitian broadening Gamma(E), shape (nd, nd) complex (may be NULL).
 * @return GDFT_OK (0) on success, or GDFT_ERR_* on invalid arguments.
 */
int gdft_negf_self_energy(const gdft_blas *blas, int nd, int nb, const double *v_dl,
    const double *s_dl, const double *g_surf, double energy, const gdft_negf_cfg *cfg,
    double *sigma, double *gamma);

/**
 * @brief Compute the retarded device Green's function G^r(E).
 *
 * Evaluates G^r(E) = [(E + i*eta) S_D - H_D - Sigma_L^r - Sigma_R^r]^{-1}.
 * Pass NULL for s_d to specify an orthogonal device basis (S_D = I).
 *
 * @param blas    Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd      Number of device orbitals (nd >= 1).
 * @param h_d     Device Hamiltonian H_D, shape (nd, nd) complex.
 * @param s_d     Optional device overlap S_D, shape (nd, nd) complex (NULL implies identity).
 * @param sigma_l Left lead self-energy Sigma_L^r(E), shape (nd, nd) complex (may be NULL).
 * @param sigma_r Right lead self-energy Sigma_R^r(E), shape (nd, nd) complex (may be NULL).
 * @param energy  Real energy E in Hartree.
 * @param cfg     Optional solver configuration (NULL uses defaults).
 * @param g_r     Output retarded device Green's function G^r(E), shape (nd, nd) complex.
 * @return GDFT_OK (0) on success, or GDFT_ERR_* on invalid arguments or singular matrix.
 */
int gdft_negf_device_gf(const gdft_blas *blas, int nd, const double *h_d, const double *s_d,
    const double *sigma_l, const double *sigma_r, double energy, const gdft_negf_cfg *cfg,
    double *g_r);

/**
 * @brief Compute transmission T(E), projected device DOS(E), and optional eigenchannels at one energy.
 *
 * Evaluates T(E) = Tr[Gamma_L G^r Gamma_R G^a], DOS(E) = -(1/pi) Im Tr[G^r S_D], and the
 * descending eigenvalues of Gamma_L^{1/2} G^r Gamma_R G^a Gamma_L^{1/2} via gdft_zheev_z().
 *
 * @param blas         Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd           Number of device orbitals (nd >= 1).
 * @param g_r          Retarded device Green's function G^r(E), shape (nd, nd) complex.
 * @param s_d          Optional device overlap S_D, shape (nd, nd) complex (NULL implies identity).
 * @param gamma_l      Left lead broadening Gamma_L(E), shape (nd, nd) complex.
 * @param gamma_r      Right lead broadening Gamma_R(E), shape (nd, nd) complex.
 * @param trans_out    Optional output scalar transmission T(E) (may be NULL).
 * @param dos_out      Optional output projected device DOS(E) in Hartree^-1 (may be NULL).
 * @param channels_out Optional output descending eigenchannel transmissions, length nd (may be NULL).
 * @return GDFT_OK (0) on success, or GDFT_ERR_* on error.
 */
int gdft_negf_trans_point(const gdft_blas *blas, int nd, const double *g_r, const double *s_d,
    const double *gamma_l, const double *gamma_r, double *trans_out, double *dos_out,
    double *channels_out);

/**
 * @brief Compute Landauer-Buttiker transmission T(E), DOS(E), and eigenchannels over an energy grid.
 *
 * Runs Sancho-Rubio decimation for both semi-infinite leads, builds self-energies and device
 * Green's functions, and evaluates T(E), DOS(E), and optional eigenchannel transmissions at
 * every point in energies[0..n_e-1] using OpenMP parallelism when cfg->nthreads > 1.
 *
 * @param blas     Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd       Number of device orbitals (nd >= 1).
 * @param nl       Number of left-lead principal-layer orbitals (nl >= 1).
 * @param nr       Number of right-lead principal-layer orbitals (nr >= 1).
 * @param h_d      Device Hamiltonian H_D, shape (nd, nd) complex.
 * @param s_d      Optional device overlap S_D, shape (nd, nd) complex (NULL implies identity).
 * @param hl0      Left lead onsite Hamiltonian H_L0, shape (nl, nl) complex.
 * @param sl0      Optional left lead onsite overlap S_L0, shape (nl, nl) complex.
 * @param hl1      Left lead inter-layer hopping H_L1 (+x direction), shape (nl, nl) complex.
 * @param sl1      Optional left lead inter-layer overlap S_L1, shape (nl, nl) complex.
 * @param v_dl     Device-to-left-lead coupling V_DL, shape (nd, nl) complex.
 * @param s_dl     Optional device-to-left-lead overlap S_DL, shape (nd, nl) complex.
 * @param hr0      Right lead onsite Hamiltonian H_R0, shape (nr, nr) complex.
 * @param sr0      Optional right lead onsite overlap S_R0, shape (nr, nr) complex.
 * @param hr1      Right lead inter-layer hopping H_R1 (+x direction), shape (nr, nr) complex.
 * @param sr1      Optional right lead inter-layer overlap S_R1, shape (nr, nr) complex.
 * @param v_dr     Device-to-right-lead coupling V_DR, shape (nd, nr) complex.
 * @param s_dr     Optional device-to-right-lead overlap S_DR, shape (nd, nr) complex.
 * @param n_e      Number of energy grid points (n_e >= 1).
 * @param energies Energy grid points in Hartree, length n_e.
 * @param cfg      Optional solver configuration (NULL uses defaults).
 * @param trans    Optional output transmission T(E), length n_e (may be NULL).
 * @param dos      Optional output projected DOS(E) in Hartree^-1, length n_e (may be NULL).
 * @param channels Optional output eigenchannels, shape (n_e, nd) row-major (may be NULL).
 * @return GDFT_OK (0) on success, or first non-zero GDFT_ERR_* encountered.
 */
int gdft_negf_spectrum(const gdft_blas *blas, int nd, int nl, int nr, const double *h_d,
    const double *s_d, const double *hl0, const double *sl0, const double *hl1, const double *sl1,
    const double *v_dl, const double *s_dl, const double *hr0, const double *sr0, const double *hr1,
    const double *sr1, const double *v_dr, const double *s_dr, int n_e, const double *energies,
    const gdft_negf_cfg *cfg, double *trans, double *dos, double *channels);

/**
 * @brief Compute non-equilibrium Landauer-Buttiker I-V curve via Gauss-Legendre quadrature.
 *
 * Evaluates I(V) = (g_s / 2pi) integral T(E) [f(E - mu_L) - f(E - mu_R)] dE in atomic units
 * with symmetric bias splitting mu_L = e_fermi + V/2, mu_R = e_fermi - V/2. Biases are in Hartree.
 *
 * @param blas     Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd       Number of device orbitals (nd >= 1).
 * @param nl       Number of left-lead principal-layer orbitals (nl >= 1).
 * @param nr       Number of right-lead principal-layer orbitals (nr >= 1).
 * @param h_d      Device Hamiltonian H_D, shape (nd, nd) complex.
 * @param s_d      Optional device overlap S_D, shape (nd, nd) complex.
 * @param hl0      Left lead onsite Hamiltonian H_L0, shape (nl, nl) complex.
 * @param sl0      Optional left lead onsite overlap S_L0, shape (nl, nl) complex.
 * @param hl1      Left lead inter-layer hopping H_L1 (+x direction), shape (nl, nl) complex.
 * @param sl1      Optional left lead inter-layer overlap S_L1, shape (nl, nl) complex.
 * @param v_dl     Device-to-left-lead coupling V_DL, shape (nd, nl) complex.
 * @param s_dl     Optional device-to-left-lead overlap S_DL, shape (nd, nl) complex.
 * @param hr0      Right lead onsite Hamiltonian H_R0, shape (nr, nr) complex.
 * @param sr0      Optional right lead onsite overlap S_R0, shape (nr, nr) complex.
 * @param hr1      Right lead inter-layer hopping H_R1 (+x direction), shape (nr, nr) complex.
 * @param sr1      Optional right lead inter-layer overlap S_R1, shape (nr, nr) complex.
 * @param v_dr     Device-to-right-lead coupling V_DR, shape (nd, nr) complex.
 * @param s_dr     Optional device-to-right-lead overlap S_DR, shape (nd, nr) complex.
 * @param e_fermi  Fermi energy E_F in Hartree.
 * @param n_bias   Number of bias voltages (n_bias >= 1).
 * @param biases   Bias voltages V in Hartree, length n_bias.
 * @param cfg      Optional solver configuration (NULL uses defaults).
 * @param currents Output currents I(V) in atomic units (e E_h / hbar), length n_bias.
 * @return GDFT_OK (0) on success, or first non-zero GDFT_ERR_* encountered.
 */
int gdft_negf_iv(const gdft_blas *blas, int nd, int nl, int nr, const double *h_d,
    const double *s_d, const double *hl0, const double *sl0, const double *hl1, const double *sl1,
    const double *v_dl, const double *s_dl, const double *hr0, const double *sr0, const double *hr1,
    const double *sr1, const double *v_dr, const double *s_dr, double e_fermi, int n_bias,
    const double *biases, const gdft_negf_cfg *cfg, double *currents);

/**
 * @brief Compute Lowest-Order Expansion (LOE) inelastic conductance steps and IETS signal d^2I/dV^2.
 *
 * Evaluates the Frederiksen-Paulsson-Brandbyge-Jauho LOE symmetric and asymmetric coefficients
 * gamma_sym, gamma_asym at E_F for each vibrational mode, plus the thermally broadened inelastic
 * differential conductance dG_inel(V) and IETS spectrum d^2I_inel/dV^2 across biases (in Hartree).
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param nd         Number of device orbitals (nd >= 1).
 * @param g_r        Retarded device Green's function G^r(E_F), shape (nd, nd) complex.
 * @param gamma_l    Left lead broadening Gamma_L(E_F), shape (nd, nd) complex.
 * @param gamma_r    Right lead broadening Gamma_R(E_F), shape (nd, nd) complex.
 * @param n_modes    Number of vibrational modes (n_modes >= 1).
 * @param omega      Vibrational energies hbar*omega_lambda > 0 in Hartree, length n_modes.
 * @param ep_mats    Electron-phonon coupling matrices M^lambda, shape (n_modes, nd, nd) complex.
 * @param n_bias     Number of bias voltages (n_bias >= 0).
 * @param biases     Bias voltages V in Hartree, length n_bias (may be NULL if n_bias == 0).
 * @param cfg        Optional solver configuration (NULL uses defaults).
 * @param gamma_sym  Optional output symmetric LOE amplitudes, length n_modes (may be NULL).
 * @param gamma_asym Optional output asymmetric LOE amplitudes, length n_modes (may be NULL).
 * @param dg_inel    Optional output inelastic conductance dG_inel(V) in a.u., length n_bias (may be NULL).
 * @param iets       Optional output IETS signal d^2I_inel/dV^2 in a.u., length n_bias (may be NULL).
 * @return GDFT_OK (0) on success, or GDFT_ERR_* on invalid arguments.
 */
int gdft_negf_loe_iets(const gdft_blas *blas, int nd, const double *g_r, const double *gamma_l,
    const double *gamma_r, int n_modes, const double *omega, const double *ep_mats, int n_bias,
    const double *biases, const gdft_negf_cfg *cfg, double *gamma_sym, double *gamma_asym,
    double *dg_inel, double *iets);

#ifdef __cplusplus
}
#endif
