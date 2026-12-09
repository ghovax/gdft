/**
 * @file gdft_gipaw.h
 * @brief Native C11 float64 GIPAW solid-state NMR chemical shielding tensors,
 * periodic Ewald Electric Field Gradient (EFG) and NQR tensors, periodic
 * Adler-Wiser / Lindhard RPA EELS spectra, and X-ray / neutron scattering
 * structure factors S(Q) and reduced pair distribution functions G(r).
 *
 * All lengths are in bohr, energies in Hartree, wavevectors in bohr^-1,
 * EFG tensors in atomic units (E_h / (e * a_0^2)), and NMR shielding tensors
 * in parts per million (ppm). Complex arrays use interleaved float64 [re, im]
 * pairs in row-major order.
 */
#pragma once
#include "../gdft_drv.h"
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default finite-difference wavevector step in bohr^-1 for GIPAW response. */
#define GDFT_GIPAW_Q_FD 1e-4

/** @brief Default Lorentzian broadening width in Hartree for EELS polarizability. */
#define GDFT_GIPAW_ETA 1e-2

/** @brief Default Ewald real/reciprocal splitting parameter alpha in bohr^-1. */
#define GDFT_GIPAW_EWALD_ALPHA 0.5

/** @brief Default dimensionless Ewald real-space cutoff (alpha * R_max). */
#define GDFT_GIPAW_EWALD_RMAX 8.0

/** @brief Default dimensionless Ewald reciprocal-space cutoff (G_max / (2 * alpha)). */
#define GDFT_GIPAW_EWALD_GMAX 8.0

/** @brief Default number of EELS frequency grid points. */
#define GDFT_GIPAW_N_OMEGA 128

/** @brief Default number of scattering momentum-transfer Q grid points. */
#define GDFT_GIPAW_N_Q 256

/** @brief Default number of pair distribution function r grid points. */
#define GDFT_GIPAW_N_R 256

/** @brief Default maximum EELS frequency in Hartree. */
#define GDFT_GIPAW_OMEGA_MAX 2.0

/** @brief Default maximum scattering wavevector Q in bohr^-1. */
#define GDFT_GIPAW_Q_MAX 16.0

/** @brief Default maximum pair distribution radius r in bohr. */
#define GDFT_GIPAW_R_MAX 16.0

/** @brief Default energy degeneracy tolerance in Hartree for response denominators. */
#define GDFT_GIPAW_DEG_TOL 1e-10

/** @brief Default numerical zero threshold for traceless, overlap, and isotropy checks. */
#define GDFT_GIPAW_ZERO_TOL 1e-12

/** @brief Default numerical zero guard for cell volumes, distances, and response weights. */
#define GDFT_GIPAW_EPS 1e-14

/** @brief Default fractional-coordinate zone-boundary tolerance for minimum-image convention. */
#define GDFT_GIPAW_MIC_TOL 1e-9

/** @brief Default small-argument Taylor cutoff for sin(qr)/(qr) in scattering S(Q). */
#define GDFT_GIPAW_SINC_CUT_LO 1e-8

/** @brief Default small-argument Taylor cutoff for spherical Bessel term in periodic S(Q). */
#define GDFT_GIPAW_SINC_CUT_HI 1e-4

/** @brief Radiation mode for scattering structure factor S(Q) and PDF G(r). */
typedef enum {
    GDFT_GIPAW_SCAT_XRAY = 0,    /**< X-ray scattering using Cromer-Mann atomic form factors f_Z(Q). */
    GDFT_GIPAW_SCAT_NEUTRON = 1  /**< Neutron scattering using coherent scattering lengths b_Z. */
} gdft_gipaw_scat_mode;

/**
 * @brief Configurable tolerances, cutoffs, and grid sizes for GIPAW, EFG, EELS, and scattering.
 *
 * Initialize with gdft_gipaw_cfg_init() before overriding fields.
 */
typedef struct {
    double q_fd;        /**< Finite-difference wavevector step in bohr^-1 (default 1e-4). */
    double eta;         /**< Lorentzian broadening width in Hartree for EELS (default 1e-2). */
    double ewald_alpha; /**< Ewald splitting parameter alpha in bohr^-1 (default 0.5). */
    double ewald_rmax;  /**< Dimensionless Ewald real-space cutoff alpha * R_max (default 8.0). */
    double ewald_gmax;  /**< Dimensionless Ewald reciprocal-space cutoff G_max / (2 * alpha) (default 8.0). */
    int n_omega;        /**< Number of EELS frequency grid points (default 128). */
    int n_q;            /**< Number of scattering Q grid points (default 256). */
    int n_r;            /**< Number of pair distribution r grid points (default 256). */
    double omega_max;   /**< Maximum EELS frequency in Hartree (default 2.0). */
    double q_max;       /**< Maximum scattering momentum transfer Q in bohr^-1 (default 16.0). */
    double r_max;       /**< Maximum pair distribution radius r in bohr (default 16.0). */
    double sigma_q;     /**< Optional Gaussian thermal damping width in bohr for S(Q) (default 0.0). */
    double deg_tol;     /**< Energy denominator degeneracy cutoff in Hartree (default 1e-10). */
    double zero_tol;    /**< Numerical zero guard for overlap, anisotropy, and asymmetry ratios (default 1e-12). */
    double eps;         /**< Numerical zero guard for cell volumes, distances, and denominators (default 1e-14). */
    double mic_tol;     /**< Fractional zone-boundary tolerance for minimum-image convention (default 1e-9). */
    double sinc_cut_lo; /**< Small-argument Taylor cutoff for sin(qr)/(qr) in S(Q) (default 1e-8). */
    double sinc_cut_hi; /**< Small-argument Taylor cutoff for spherical Bessel term in S(Q) (default 1e-4). */
    int nthreads;       /**< OpenMP thread count (<= 0 uses 1; default 1). */
} gdft_gipaw_cfg;

/**
 * @brief Per-atom Electric Field Gradient (EFG) and NQR tensor result in atomic units.
 *
 * Eigenvalues are ordered by descending magnitude: |v_zz| >= |v_yy| >= |v_xx|.
 */
typedef struct {
    double tensor[9];     /**< Total symmetric traceless 3x3 EFG tensor V_{ab} in au (row-major). */
    double tensor_ion[9]; /**< Ewald-summed ionic point-charge contribution in au (row-major). */
    double tensor_val[9]; /**< Valence electronic density contribution in au (row-major). */
    double tensor_paw[9]; /**< PAW core augmentation contribution in au (row-major). */
    double eigvals[3];    /**< Principal components ordered as {V_xx, V_yy, V_zz} with |V_zz| >= |V_yy| >= |V_xx|. */
    double eigvecs[9];    /**< Principal axis eigenvectors as columns (3, 3) corresponding to {V_xx, V_yy, V_zz}. */
    double v_zz;          /**< Principal EFG component V_zz in au (largest absolute eigenvalue). */
    double eta_q;         /**< EFG asymmetry parameter eta_Q = (V_xx - V_yy) / V_zz in [0, 1]. */
    double cq_au;         /**< Quadrupole coupling constant Q_au * V_zz in atomic units (E_h / h). */
    double trace;         /**< Residual trace Tr(V) in au (guaranteed |trace| < 1e-12). */
} gdft_gipaw_efg_atom;

/**
 * @brief Per-atom GIPAW solid-state NMR chemical shielding tensor result in ppm.
 *
 * Reports the full 3x3 tensor, diamagnetic/paramagnetic/macroscopic decomposition,
 * Haeberlen parameters (delta_sigma, eta), and Herzfeld-Berger parameters (span, skew).
 */
typedef struct {
    double sigma[9];          /**< Total 3x3 chemical shielding tensor in ppm (row-major). */
    double sigma_dia[9];      /**< Diamagnetic shielding contribution (bare + core aug) in ppm (row-major). */
    double sigma_para[9];     /**< Paramagnetic shielding contribution (bare + core aug) in ppm (row-major). */
    double sigma_macro[9];    /**< Macroscopic susceptibility G=0 sphere term (-8*pi/3 * chi_0) in ppm (row-major). */
    double eigvals_hb[3];     /**< Symmetric principal values ordered sigma_11 <= sigma_22 <= sigma_33 (ppm). */
    double sigma_iso;         /**< Isotropic chemical shielding (sigma_11 + sigma_22 + sigma_33) / 3 (ppm). */
    double delta_sigma;       /**< Haeberlen anisotropy Delta_sigma = sigma_zz - 0.5*(sigma_xx + sigma_yy) (ppm). */
    double eta;               /**< Haeberlen asymmetry eta = (sigma_yy - sigma_xx) / (sigma_zz - sigma_iso) in [0, 1]. */
    double span;              /**< Herzfeld-Berger span Omega = sigma_33 - sigma_11 >= 0 (ppm). */
    double skew;              /**< Herzfeld-Berger skew kappa = 3*(sigma_22 - sigma_iso) / Omega in [-1, 1]. */
} gdft_gipaw_nmr_atom;

/**
 * @brief Summary scalars for periodic RPA EELS spectrum and f-sum rule verification.
 */
typedef struct {
    double q_norm;       /**< Momentum transfer magnitude |q| in bohr^-1. */
    double omega_peak;   /**< Frequency of maximum EELS loss L(q, omega) in Hartree. */
    double loss_peak;    /**< Peak value of L(q, omega) = -Im[eps^-1(q, omega)]. */
    double f_sum_loss;   /**< Quadrature integral int_0^{omega_max} omega * L(q, omega) d(omega) in Ha^2. */
    double f_sum_eps;    /**< Quadrature integral int_0^{omega_max} omega * Im[eps(q, omega)] d(omega) in Ha^2. */
    double omega_p_eff;  /**< Effective plasmon frequency sqrt((2 / pi) * f_sum_loss) in Hartree. */
} gdft_gipaw_eels_res;

/**
 * @brief Initialize a GIPAW/EFG/EELS/scattering configuration struct with standard defaults.
 *
 * @param[out] cfg Configuration struct to initialize.
 */
void gdft_gipaw_cfg_init(gdft_gipaw_cfg *cfg);

/**
 * @brief Compute exact periodic Ewald Electric Field Gradient (EFG) and NQR tensors.
 *
 * Evaluates the symmetric traceless EFG tensor at every nuclear site from the
 * Ewald-summed ionic lattice, optional real-space valence electron density grid
 * transformed via gdft_fft3d(), and optional PAW one-center augmentation tensors.
 *
 * @param[in]  cfg       GIPAW configuration (uses ewald_alpha, ewald_rmax, ewald_gmax, zero_tol, nthreads).
 * @param[in]  a_lat     Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  natm      Number of atoms in the unit cell.
 * @param[in]  xyz       Cartesian atomic positions in bohr, shape (natm, 3).
 * @param[in]  z_ion     Ionic charges Z_I in elementary charges, shape (natm,).
 * @param[in]  q_nuc_au  Optional nuclear quadrupole moments in bohr^2, shape (natm,) (NULL sets cq_au = 0).
 * @param[in]  nfft      Optional FFT grid dimensions {nx, ny, nz} for valence density (NULL if rho_val == NULL).
 * @param[in]  rho_val   Optional real-space valence electron density n(r) in e/bohr^3, shape (nx*ny*nz) (may be NULL).
 * @param[in]  v_paw     Optional per-atom PAW core augmentation EFG tensors in au, shape (natm, 9) (may be NULL).
 * @param[out] out       Output per-atom EFG/NQR results, shape (natm,).
 * @return 0 on success, negative error code on invalid input or arena failure.
 */
int gdft_gipaw_efg(const gdft_gipaw_cfg *cfg, const double a_lat[9], int natm,
    const double *xyz, const double *z_ion, const double *q_nuc_au,
    const int nfft[3], const double *rho_val, const double *v_paw,
    gdft_gipaw_efg_atom *out);

/**
 * @brief Compute GIPAW solid-state NMR chemical shielding tensors from Bloch eigenstates.
 *
 * Evaluates the paramagnetic response tensor via sum-over-states coupling of Bloch
 * velocity matrices and local paramagnetic hyperfine operators, combines it with
 * diamagnetic and optional PAW core augmentation tensors plus the G=0 macroscopic
 * susceptibility sphere term (-8*pi/3 * chi_0), and extracts Haeberlen and
 * Herzfeld-Berger tensor invariants.
 *
 * @param[in]  cfg           GIPAW configuration (uses q_fd, deg_tol, zero_tol, nthreads).
 * @param[in]  a_lat         Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  natm          Number of atoms in the unit cell.
 * @param[in]  z             Atomic numbers Z_I, shape (natm,).
 * @param[in]  nk            Number of k-points.
 * @param[in]  nb            Number of Bloch bands per k-point.
 * @param[in]  kpts_wgt      k-point integration weights summing to 1, shape (nk,).
 * @param[in]  eigvals       Bloch eigenvalues in Hartree, shape (nk, nb).
 * @param[in]  occ           Band occupations (including spin degeneracy, e.g. 2.0), shape (nk, nb).
 * @param[in]  v_mat_z       Interleaved complex velocity matrices <n,k|v_a|m,k> in au, shape (nk, 3, nb, nb).
 * @param[in]  h_pso_z       Interleaved complex local paramagnetic operators in au, shape (natm, nk, 3, nb, nb).
 * @param[in]  sigma_dia_in  Optional per-atom bare+valence diamagnetic tensors in ppm, shape (natm, 9) (NULL uses atomic Lamb core).
 * @param[in]  sigma_aug_dia Optional per-atom GIPAW diamagnetic core augmentation in ppm, shape (natm, 9) (may be NULL).
 * @param[in]  sigma_aug_para Optional per-atom GIPAW paramagnetic core augmentation in ppm, shape (natm, 9) (may be NULL).
 * @param[in]  chi0_macro    Optional 3x3 macroscopic magnetic susceptibility tensor chi_0 in cgs-au (NULL computes from Bloch states).
 * @param[out] out           Output per-atom NMR shielding results in ppm, shape (natm,).
 * @param[out] chi0_out      Optional output 3x3 macroscopic susceptibility tensor in au (may be NULL).
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_gipaw_nmr(const gdft_gipaw_cfg *cfg, const double a_lat[9], int natm,
    const int *z, int nk, int nb, const double *kpts_wgt,
    const double *eigvals, const double *occ,
    const double *v_mat_z, const double *h_pso_z,
    const double *sigma_dia_in, const double *sigma_aug_dia,
    const double *sigma_aug_para, const double chi0_macro[9],
    gdft_gipaw_nmr_atom *out, double chi0_out[9]);

/**
 * @brief Compute translation- and gauge-invariant GIPAW NMR shielding tensors directly from a periodic gdft_job.
 *
 * Constructs periodic Bloch Hamiltonians, velocity matrices, and atom-centered local
 * paramagnetic hyperfine operators directly from the periodic GTO job over a uniform
 * k-mesh, combines them with GIPAW atomic Lamb core diamagnetic reconstruction and
 * macroscopic susceptibility, and outputs per-atom shielding tensors in ppm.
 *
 * @param[in]  job       Initialized periodic gdft_job (n_tv in 1..3, valid bl and ci).
 * @param[in]  cfg       GIPAW configuration (uses q_fd, deg_tol, zero_tol, nthreads).
 * @param[in]  nk        Uniform k-mesh dimensions {nk0, nk1, nk2}.
 * @param[out] out       Output per-atom NMR shielding results in ppm, shape (job->natm,).
 * @param[out] chi0_out  Optional output 3x3 macroscopic susceptibility tensor in au (may be NULL).
 * @return 0 on success, negative error code on invalid input or SCF/diagonalization failure.
 */
int gdft_gipaw_nmr_pbc(const gdft_job *job, const gdft_gipaw_cfg *cfg,
    const int nk[3], gdft_gipaw_nmr_atom *out, double chi0_out[9]);

/**
 * @brief Compute periodic Adler-Wiser independent-particle polarizability, RPA dielectric function, and EELS spectrum.
 *
 * Evaluates chi_0(q, omega), eps(q, omega) = 1 - (4*pi / |q|^2) * chi_0(q, omega),
 * and L(q, omega) = -Im[eps^-1(q, omega)] across the caller-provided frequency grid,
 * together with quadrature f-sum rule integrals.
 *
 * @param[in]  cfg       GIPAW configuration (uses eta, deg_tol, nthreads).
 * @param[in]  volume    Unit-cell volume Omega in bohr^3.
 * @param[in]  q_vec     Momentum transfer vector q in bohr^-1, length 3 (|q| > 0).
 * @param[in]  nk        Number of k-points.
 * @param[in]  nb        Number of Bloch bands per k-point.
 * @param[in]  kpts_wgt  k-point integration weights summing to 1, shape (nk,).
 * @param[in]  eig_k     Eigenvalues eps_{n,k} in Hartree, shape (nk, nb).
 * @param[in]  eig_kq    Eigenvalues eps_{m,k+q} in Hartree, shape (nk, nb).
 * @param[in]  occ_k     Occupations f_{n,k} (including spin degeneracy), shape (nk, nb).
 * @param[in]  occ_kq    Occupations f_{m,k+q} (including spin degeneracy), shape (nk, nb).
 * @param[in]  m_kq_z    Interleaved complex matrix elements <u_{n,k}|exp(-i q.r)|u_{m,k+q}>, shape (nk, nb, nb).
 * @param[in]  n_omega   Number of frequency grid points.
 * @param[in]  omega     Frequency grid in Hartree, shape (n_omega,).
 * @param[out] chi0_z    Output interleaved complex chi_0(q, omega) in au, shape (n_omega,).
 * @param[out] eps_z     Output interleaved complex eps(q, omega), shape (n_omega,).
 * @param[out] loss      Output EELS loss function L(q, omega) >= 0, shape (n_omega,).
 * @param[out] summary   Optional EELS peak and f-sum rule summary (may be NULL).
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_gipaw_eels(const gdft_gipaw_cfg *cfg, double volume, const double q_vec[3],
    int nk, int nb, const double *kpts_wgt,
    const double *eig_k, const double *eig_kq,
    const double *occ_k, const double *occ_kq,
    const double *m_kq_z, int n_omega, const double *omega,
    double *chi0_z, double *eps_z, double *loss, gdft_gipaw_eels_res *summary);

/**
 * @brief Compute exact analytic 3D homogeneous electron gas Lindhard RPA EELS spectrum.
 *
 * Evaluates the exact 3D Lindhard polarizability chi_0(q, omega) for electron density n_0,
 * RPA dielectric function eps(q, omega) = 1 - (4*pi/q^2)*chi_0(q, omega), and EELS loss
 * function L(q, omega) = -Im[eps^-1(q, omega)].
 *
 * @param[in]  cfg       GIPAW configuration (uses eta).
 * @param[in]  n_elec_dens Homogeneous electron density n_0 in bohr^-3 (> 0).
 * @param[in]  q_norm    Momentum transfer magnitude |q| in bohr^-1 (> 0).
 * @param[in]  n_omega   Number of frequency grid points.
 * @param[in]  omega     Frequency grid in Hartree, shape (n_omega,).
 * @param[out] chi0_z    Output interleaved complex Lindhard chi_0(q, omega) in au, shape (n_omega,).
 * @param[out] eps_z     Output interleaved complex RPA eps(q, omega), shape (n_omega,).
 * @param[out] loss      Output EELS loss function L(q, omega) >= 0, shape (n_omega,).
 * @param[out] summary   Optional EELS peak and f-sum rule summary (may be NULL).
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_gipaw_eels_lindhard(const gdft_gipaw_cfg *cfg, double n_elec_dens, double q_norm,
    int n_omega, const double *omega,
    double *chi0_z, double *eps_z, double *loss, gdft_gipaw_eels_res *summary);

/**
 * @brief Evaluate X-ray atomic form factor f_Z(Q) via Cromer-Mann parameterization.
 *
 * @param[in] z      Atomic number Z (>= 1).
 * @param[in] q_bohr Momentum transfer magnitude Q in bohr^-1 (>= 0).
 * @return Atomic form factor f_Z(Q) (equals Z at Q = 0).
 */
double gdft_gipaw_xray_ff(int z, double q_bohr);

/**
 * @brief Return NIST coherent neutron scattering length b_Z in femtometers (fm).
 *
 * @param[in] z Atomic number Z (>= 1).
 * @return Coherent neutron scattering length b_Z in fm.
 */
double gdft_gipaw_neutron_b(int z);

/**
 * @brief Compute X-ray or neutron structure factor S(Q) and reduced pair distribution function G(r).
 *
 * Supports both isolated molecules (a_lat == NULL, exact Debye scattering equation)
 * and 3D periodic crystals (a_lat != NULL, periodic supercell pair sum with exact
 * uniform-density baseline subtraction). Computes G(r) via sine Fourier transform
 * G(r) = (2 / pi) * int_0^{Q_max} Q * [S(Q) - 1] * sin(Q * r) dQ.
 *
 * @param[in]  cfg      GIPAW configuration (uses sigma_q, nthreads).
 * @param[in]  mode     Radiation mode (GDFT_GIPAW_SCAT_XRAY or GDFT_GIPAW_SCAT_NEUTRON).
 * @param[in]  a_lat    Optional row-major 3x3 lattice vectors in bohr (NULL for isolated molecule).
 * @param[in]  natm     Number of atoms.
 * @param[in]  z        Atomic numbers Z_I, shape (natm,).
 * @param[in]  xyz      Cartesian atomic coordinates in bohr, shape (natm, 3).
 * @param[in]  n_q      Number of Q grid points (>= 2).
 * @param[in]  q_grid   Uniformly spaced Q grid in bohr^-1, shape (n_q,).
 * @param[in]  n_r      Number of r grid points (>= 1).
 * @param[in]  r_grid   Pair distance grid in bohr, shape (n_r,).
 * @param[out] s_q      Output total scattering structure factor S(Q), shape (n_q,).
 * @param[out] g_r      Output reduced pair distribution function G(r) in bohr^-2, shape (n_r,).
 * @return 0 on success, negative error code on invalid input or arena failure.
 */
int gdft_gipaw_scat(const gdft_gipaw_cfg *cfg, int mode, const double a_lat[9],
    int natm, const int *z, const double *xyz,
    int n_q, const double *q_grid, int n_r, const double *r_grid,
    double *s_q, double *g_r);

#ifdef __cplusplus
}
#endif
