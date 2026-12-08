#pragma once
/**
 * @file gdft_corr.h
 * @brief Correlated multi-reference (XMS-CASPT2) and vibronic spectroscopy / non-radiative rate APIs.
 */
#include "gdft_corr_qed.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Configuration for native C11 XMS-CASPT2 calculation in the MO basis. */
typedef struct {
    int nmo; /**< Total number of molecular orbitals (ncore + ncas + nvirt). */
    int ncore; /**< Number of doubly occupied core orbitals. */
    int ncas; /**< Number of active orbitals. */
    int nelecas; /**< Number of active electrons. */
    int spin; /**< Twice the spin projection (na - nb). */
    int nstates; /**< Number of state-averaged CAS reference states (>= 1). */
    int nfit; /**< Auxiliary DF basis dimension for three-index MO integrals. */
    int nthreads; /**< OpenMP thread count (0 selects runtime default). */
    double e_nuc; /**< Nuclear repulsion energy in Ha. */
    double shift_real; /**< Real level shift in Ha (0.0 disables real shift). */
    double shift_imag; /**< Imaginary level shift in Ha (0.0 disables imaginary shift). */
    double ci_tol; /**< CI eigensolver residual tolerance. */
    const double *h1_mo; /**< One-electron core Hamiltonian in MO basis (nmo * nmo). */
    const double *b_mo; /**< Density-fitted MO integrals B_{P,pq} (nfit * nmo * nmo). */
    const double *ref_rot; /**< Optional orthogonal (nstates * nstates) reference rotation matrix (NULL for identity). */
} gdft_xms_caspt2_cfg;

/** @brief Result bundle from native C11 XMS-CASPT2 calculation. */
typedef struct {
    int nstates; /**< Number of computed electronic states. */
    int ndet; /**< Active-space determinant count. */
    double *e_cas; /**< State-averaged CASCI reference energies (nstates) in Ha. */
    double *e_pt2; /**< Diagonal second-order perturbation corrections (nstates) in Ha. */
    double *e_tot; /**< Final XMS-CASPT2 total state energies (nstates) in Ha. */
    double *h_eff; /**< Symmetrized effective Hamiltonian (nstates * nstates) in Ha. */
    double *xms_rot; /**< XMS rotated-reference transformation matrix U (nstates * nstates). */
    double *f_sa; /**< State-averaged generalized Fock matrix (nmo * nmo) in Ha. */
} gdft_xms_caspt2_res;

/** @brief Initialize XMS-CASPT2 configuration with canonical defaults. */
void gdft_xms_caspt2_cfg_init(gdft_xms_caspt2_cfg *cfg);

/** @brief Run native C11 XMS-CASPT2 in the semi-canonical MO basis. Returns 0 on success. */
int gdft_xms_caspt2_run(const gdft_xms_caspt2_cfg *cfg, gdft_xms_caspt2_res *out);

/** @brief Release heap arrays owned by an XMS-CASPT2 result struct. */
void gdft_xms_caspt2_res_free(gdft_xms_caspt2_res *res);

/** @brief Lineshape kind for vibronic spectra and Fermi Golden Rule rates. */
enum {
    GDFT_VIB_GAUSS = 0, /**< Gaussian broadening with standard deviation sigma. */
    GDFT_VIB_LORENTZ = 1 /**< Lorentzian broadening with HWHM gamma. */
};

/** @brief Configuration for multidimensional Franck-Condon, Herzberg-Teller, and non-radiative rates. */
typedef struct {
    int nmode; /**< Number of vibrational normal modes. */
    int max_quanta; /**< Maximum total vibrational quanta sum_k v_k. */
    int max_exc; /**< Maximum simultaneously excited modes (0 = unrestricted up to max_quanta). */
    int emission; /**< 0 for absorption (E_00 + E_vib), 1 for emission (E_00 - E_vib). */
    int lineshape; /**< Broadening profile (GDFT_VIB_GAUSS or GDFT_VIB_LORENTZ). */
    int ngrid; /**< Number of frequency grid points for broadened spectrum (0 skips spectrum). */
    double de_00; /**< Adiabatic 0-0 electronic transition energy in Ha. */
    double broaden; /**< Broadening parameter (sigma for Gaussian, gamma for Lorentzian) in Ha. */
    double fc_cutoff; /**< Minimum |<v|0>|^2 threshold for retaining stick transitions. */
    const double *w_init; /**< Initial-state harmonic frequencies (nmode) in Ha. */
    const double *w_final; /**< Final-state harmonic frequencies (nmode) in Ha. */
    const double *j_dusch; /**< Duschinsky rotation matrix J = L_f^T L_i (nmode * nmode). */
    const double *k_shift; /**< Mass-weighted shift vector K = L_f^T M^{1/2} (R_i - R_f) (nmode) in a.u. */
    const double *mu_0; /**< Equilibrium electronic transition dipole (3) in a.u. (NULL selects [1, 0, 0]). */
    const double *mu_deriv; /**< Transition dipole derivatives d(mu)/dQ_f (nmode * 3) in a.u. (NULL for pure FC). */
    const double *omega_grid; /**< Frequency grid (ngrid) in Ha for broadened spectrum. */
} gdft_vib_spec_cfg;

/** @brief Result bundle for multidimensional vibronic Franck-Condon / Herzberg-Teller calculation. */
typedef struct {
    int nstates; /**< Number of enumerated final vibrational states. */
    int ngrid; /**< Number of spectral grid points. */
    double fc_00; /**< Exact 0-0 Franck-Condon factor |<0_f|0_i>|^2. */
    double fc_sum; /**< Sum of |<v_f|0_i>|^2 over all enumerated states (completeness check). */
    double *stick_e; /**< Transition energies (nstates) in Ha. */
    double *stick_fc; /**< Pure Franck-Condon factors |<v_f|0_i>|^2 (nstates). */
    double *stick_int; /**< Full FC+HT transition intensities |M_{v,0}|^2 (nstates). */
    double *spec; /**< Broadened spectrum on omega_grid (ngrid) in Ha^-1. */
} gdft_vib_spec_res;

/** @brief Initialize vibronic configuration with canonical default tolerances and limits. */
void gdft_vib_spec_cfg_init(gdft_vib_spec_cfg *cfg);

/** @brief Compute Duschinsky rotation J = L_f^T L_i and mass-weighted shift K = L_f^T M^{1/2} (R_i - R_f). */
int gdft_vib_duschinsky(int natm, int nmode, const double *masses_amu, const double *xyz_init,
    const double *xyz_final, const double *modes_init, const double *modes_final,
    double *j_dusch, double *k_shift);

/** @brief Compute multidimensional Franck-Condon / Herzberg-Teller overlaps and broadened spectrum. */
int gdft_vib_spec_run(const gdft_vib_spec_cfg *cfg, gdft_vib_spec_res *out);

/** @brief Compute Fermi Golden Rule intersystem crossing rate k_ISC (s^-1) from SOC coupling h_so_ha. */
int gdft_vib_isc_rate(const gdft_vib_spec_cfg *cfg, double h_so_ha, double *rate_s_inv);

/** @brief Compute Fermi Golden Rule internal conversion rate k_IC (s^-1) from mode-projected NACV nac_mode. */
int gdft_vib_ic_rate(const gdft_vib_spec_cfg *cfg, const double *nac_mode, double *rate_s_inv);

/** @brief Release heap arrays owned by a vibronic result struct. */
void gdft_vib_spec_res_free(gdft_vib_spec_res *res);

#ifdef __cplusplus
}
#endif
