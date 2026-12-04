/**
 * @file gdft_diel.h
 * @brief Shimazaki plane-wave integrals, RPA static dielectric function, molecular volume, and DDH parameterization.
 */
#pragma once
#include "gdft_blas.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Shimazaki dielectric-dependent hybrid (DDH) / screened-exchange functional variants. */
typedef enum {
    GDFT_DDH_NONE = 0,
    GDFT_DDH_SVWN, /**< Global dielectric-dependent hybrid SVWN: a_x = 1/eps, w_S = 1-1/eps, w_VWN = sqrt(1-1/eps). */
    GDFT_DDH_BLYP, /**< Global dielectric-dependent hybrid BLYP: a_x = 1/eps, w_B88 = 1-1/eps, w_LYP = sqrt(1-1/eps). */
    GDFT_DDH_DS_SVWN, /**< Dielectric-screened Slater+VWN: w_S scaled by screened Slater factor F(k_tf_tilde/k_F). */
    GDFT_DDH_DS_EX_VWN, /**< Range-separated dielectric-screened HF exchange + VWN correlation (b_Bechstedt = 2.5). */
    GDFT_DDH_DS_EX_LYP, /**< Range-separated dielectric-screened HF exchange + LYP correlation (b_Bechstedt = 2.5). */
    GDFT_DDH_DDFT_VWN /**< Dielectric-dependent screened-exchange + Slater + VWN hybrid (Shimazaki DDFT-VWN). */
} gdft_ddh_kind;

/** @brief Computed mixing weights and range-separation parameters for a Shimazaki DDH functional. */
typedef struct {
    double hyb_x; /**< Full Coulomb HF exchange weight (a_0 + a_sr for erfc-screened hybrids). */
    double hyb_lr; /**< Long-range erf(omega r)/r HF exchange weight (-a_sr for erfc-screened hybrids). */
    double omega; /**< Range-separation parameter omega in bohr^-1 (0 for global hybrids). */
    double w_slater; /**< Slater LDA exchange weight. */
    double w_b88; /**< Becke88 GGA exchange weight. */
    double w_vwn; /**< VWN5 LDA correlation weight. */
    double w_lyp; /**< LYP GGA correlation weight. */
    double k_f; /**< Fermi wavevector k_F = (3 pi^2 rho)^(1/3). */
    double k_tf; /**< Thomas-Fermi wavevector k_TF = 2 sqrt(k_F / pi). */
    double k_tf_tilde; /**< Screened Thomas-Fermi wavevector. */
    double f_scr; /**< Screened Slater exchange factor F(k_tf_tilde / k_F). */
} gdft_ddh_param;

/**
 * @brief Evaluate AO plane-wave matrix elements <mu | exp(i q.r) | nu> in spherical GTO basis.
 *
 * Uses 1D-factorized Obara-Saika recurrences and libcint-compatible Cartesian-to-spherical transforms
 * for angular momenta l = 0..4. Outputs are symmetric complex matrices stored as separate real and
 * imaginary float32 arrays of shape (nao, nao).
 *
 * @param[in] atm libcint atom table (natm * 6).
 * @param[in] natm Number of atoms.
 * @param[in] bas libcint shell table (nbas * 8).
 * @param[in] nbas Number of shells.
 * @param[in] env libcint environment array (double by libcint ABI).
 * @param[in] ao_offs Shell-to-AO offset table of length nbas + 1.
 * @param[in] qvec Wavevector q = (qx, qy, qz) in bohr^-1.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out_re Real part of <mu | exp(i q.r) | nu>, shape (nao, nao).
 * @param[out] out_im Imaginary part of <mu | exp(i q.r) | nu>, shape (nao, nao).
 * @return 0 on success, non-zero on invalid input or unsupported angular momentum.
 */
int gdft_diel_iexp(const int *restrict atm, int natm, const int *restrict bas, int nbas,
    const double *restrict env, const int64_t *restrict ao_offs, const double qvec[3], int nthreads,
    double *restrict out_re, double *restrict out_im);

/**
 * @brief Integrate isodensity molecular volume on a DFT quadrature grid.
 *
 * Sums quadrature weights w_p at points where total electron density rho_p > rho_cut (default 1e-3 e/bohr^3).
 *
 * @param[in] rho Electron density on grid: shape (np,) if nspin == 1 (total), or (2, np) if nspin == 2 (alpha, beta).
 * @param[in] wt Quadrature weights of length np.
 * @param[in] pt_atm Optional owning atom index per grid point (length np), or NULL.
 * @param[in] np Number of grid points.
 * @param[in] nspin 1 for total density, 2 for spin-resolved (rho_a, rho_b).
 * @param[in] natm Number of atoms (used when pt_atm and vol_atm are non-NULL).
 * @param[in] rho_cut Isodensity threshold in e/bohr^3 (<= 0 uses default 1e-3).
 * @param[out] vol_atm Optional per-atom volumes of length natm, or NULL.
 * @return Total molecular volume in bohr^3.
 */
double gdft_diel_volume(const double *restrict rho, const double *restrict wt, const int *restrict pt_atm,
    int64_t np, int nspin, int natm, double rho_cut, double *restrict vol_atm);

/**
 * @brief Compute Adler-Wiser independent-particle static dielectric function eps(q) and atom-resolved eps_a(q).
 *
 * Evaluates eps(q) = 1 + (C_s * pi / (volume * |q|^2)) * sum_{v,c} |<c | exp(i q.r) | v>|^2 / (e_c - e_v),
 * with C_s = 16 for closed-shell (nspin == 1) and C_s = 8 per spin channel for open-shell (nspin == 2).
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] nmo Number of molecular orbitals.
 * @param[in] nspin 1 (RHF/RKS) or 2 (UHF/UKS).
 * @param[in] nocc Occupied orbital count per spin channel (length nspin).
 * @param[in] mo MO coefficients, shape (nspin, nao, nmo) row-major (column k is MO k).
 * @param[in] evals Orbital energies in Hartree, shape (nspin, nmo).
 * @param[in] iexp_re Real part of <mu | exp(i q.r) | nu>, shape (nao, nao).
 * @param[in] iexp_im Imaginary part of <mu | exp(i q.r) | nu>, shape (nao, nao).
 * @param[in] q_len Norm |q| in bohr^-1 (must be > 0).
 * @param[in] volume Molecular volume in bohr^3 (must be > 0).
 * @param[in] natm Number of atoms (required if eps_atm != NULL).
 * @param[in] ao_atm Owning atom index per AO of length nao (required if eps_atm != NULL).
 * @param[out] eps_atm Optional atom-decomposed dielectric constants of length natm, or NULL.
 * @return Macroscopic static dielectric constant eps(q), or 0.0 on invalid input.
 */
double gdft_diel_rpa(const gdft_blas *blas, int64_t nao, int64_t nmo, int nspin, const int64_t *restrict nocc,
    const double *restrict mo, const double *restrict evals, const double *restrict iexp_re,
    const double *restrict iexp_im, double q_len, double volume, int natm, const int64_t *restrict ao_atm,
    double *restrict eps_atm);

/**
 * @brief Compute exact q -> 0 dipole Sum-Over-States (SOS) static polarizability tensor and dielectric constant.
 *
 * Evaluates alpha_{ab} = C_s * sum_{v,c} <c|r_a|v><v|r_b|c> / (e_c - e_v) (C_s = 4 for RHF/RKS, 2 per spin
 * for UHF/UKS) and eps_inf_sos = 1 + (4 pi / volume) * Tr(alpha) / 3.
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] nmo Number of molecular orbitals.
 * @param[in] nspin 1 (RHF/RKS) or 2 (UHF/UKS).
 * @param[in] nocc Occupied orbital count per spin channel (length nspin).
 * @param[in] mo MO coefficients, shape (nspin, nao, nmo) row-major.
 * @param[in] evals Orbital energies in Hartree, shape (nspin, nmo).
 * @param[in] dip_ao AO dipole integrals <mu|r_a|nu>, shape (3, nao, nao).
 * @param[in] volume Molecular volume in bohr^3 (must be > 0).
 * @param[out] alpha_out Optional 3x3 static SOS polarizability tensor in bohr^3, or NULL.
 * @return Isotropic SOS dielectric constant eps_inf in the exact q -> 0 limit.
 */
double gdft_diel_sos(const gdft_blas *blas, int64_t nao, int64_t nmo, int nspin, const int64_t *restrict nocc,
    const double *restrict mo, const double *restrict evals, const double *restrict dip_ao, double volume,
    double *restrict alpha_out);

/** @brief Fermi wavevector k_F = (3 pi^2 rho)^(1/3). */
double gdft_ddh_k_f(double rho);
/** @brief Thomas-Fermi wavevector k_TF = (2 / sqrt(pi)) * (3 pi^2 rho)^(1/6). */
double gdft_ddh_k_tf(double rho);
/** @brief Dielectric-screened Thomas-Fermi wavevector k_TF_tilde. */
double gdft_ddh_k_tf_tilde(double rho, double eps_inf, double b_bechstedt);
/** @brief Shimazaki range-separation parameter omega_x = (2/3) * k_TF_tilde. */
double gdft_ddh_omega_x(double rho, double eps_inf, double b_bechstedt);
/** @brief Screened Slater exchange enhancement factor F(x). */
double gdft_ddh_f_screened_slater(double x);
/** @brief Screened Slater potential factor G(x). */
double gdft_ddh_g_screened_slater(double x);
/** @brief Coulomb-hole (COH) potential V_COH(rho, eps, b). */
double gdft_ddh_coh_potential(double rho, double eps_inf, double b_bechstedt);
/** @brief Coulomb-hole (COH) DFT energy density E_COH(rho, eps, b). */
double gdft_ddh_coh_energy(double rho, double eps_inf, double b_bechstedt);
/** @brief Bechstedt COH modification factor. */
double gdft_ddh_coh_mod(double rho, double eps_inf, double b_bechstedt);

/**
 * @brief Compute mixing weights and range-separation parameters for a Shimazaki DDH functional.
 *
 * @param[in] kind DDH functional variant.
 * @param[in] eps_inf Static dielectric constant (clamped to >= 1.0 + 1e-10).
 * @param[in] rho_bar Average electron density N_ele / volume in bohr^-3.
 * @param[in] b_bechstedt Bechstedt screening parameter (<= 0 uses method default: 2.5 for DS_SVWN/DS_EX_*, 1.563 otherwise).
 * @param[out] out Populated parameter descriptor.
 * @return 0 on success, non-zero on invalid kind or NULL out.
 */
int gdft_ddh_params(gdft_ddh_kind kind, double eps_inf, double rho_bar, double b_bechstedt,
    gdft_ddh_param *restrict out);

#ifdef __cplusplus
}
#endif
