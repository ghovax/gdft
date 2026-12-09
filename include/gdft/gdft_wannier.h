/**
 * @file gdft_wannier.h
 * @brief Native C11 float64 Maximally Localized Wannier Functions (MLWFs), Berry-phase
 * polarization, Born effective charges, piezoelectric tensors, Berry curvature,
 * anomalous Hall conductivity, and Chern / Z2 topological invariants.
 *
 * All lengths are in bohr, energies in Hartree, reciprocal vectors in bohr^-1,
 * polarization in atomic units (e / bohr^2), and conductivity in atomic units
 * (e^2 / (hbar * bohr) in 3D, e^2 / hbar in 2D). Complex matrices use interleaved
 * float64 [re, im] pairs in row-major order.
 */
#pragma once
#include "../gdft_drv.h"
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default Marzari-Vanderbilt spread convergence tolerance (bohr^2). */
#define GDFT_WANN_CONV_TOL 1e-10

/** @brief Default SMV disentanglement invariant-spread tolerance (bohr^2). */
#define GDFT_WANN_DIS_TOL 1e-10

/** @brief Default maximum Marzari-Vanderbilt localization iterations. */
#define GDFT_WANN_MAX_ITER 256

/** @brief Default maximum SMV disentanglement iterations. */
#define GDFT_WANN_DIS_MAX_ITER 128

/** @brief Default initial unitary steepest-descent / CG step factor. */
#define GDFT_WANN_STEP 0.25

/** @brief Default SMV subspace linear mixing parameter. */
#define GDFT_WANN_MIX 0.5

/** @brief Default broadening / smearing width in Hartree. */
#define GDFT_WANN_SMEAR 1e-4

/** @brief Default finite-difference atomic displacement in bohr for Born charges. */
#define GDFT_WANN_FD_DISP 1e-3

/** @brief Default finite-difference strain step for piezoelectric tensors. */
#define GDFT_WANN_FD_STRAIN 1e-3

/** @brief Default numerical zero and singularity epsilon. */
#define GDFT_WANN_EPS 1e-14

/** @brief Default degeneracy grouping tolerance for unitary eigenphases and shell weights. */
#define GDFT_WANN_DEG_TOL 1e-10

/** @brief Default relative |b|^2 shell grouping tolerance for B1 finite-difference stencils. */
#define GDFT_WANN_SHELL_TOL 1e-9

/** @brief Default zero-pivot and CG quadratic-step denominator threshold. */
#define GDFT_WANN_ZERO_TOL 1e-18

/** @brief Default relative singular-value cutoff in the B1 shell-weight pseudoinverse. */
#define GDFT_WANN_SHELL_SV_TOL 1e-12

/** @brief Default B1 completeness tensor residual tolerance. */
#define GDFT_WANN_SHELL_RES_TOL 1e-8

/** @brief Default spread-minimization gradient-norm convergence tolerance (bohr^2). */
#define GDFT_WANN_GRAD_TOL 1e-13

/** @brief Maximum neighbor b-vectors supported in a finite-difference B1 shell. */
enum {
    GDFT_WANN_MAX_NB = 26 /**< Maximum 3D nearest-neighbor shell vectors (3^3 - 1). */
};

/** @brief Bloch-state orbital phase convention for overlap construction. */
typedef enum {
    GDFT_WANN_GAUGE_PERIODIC = 0, /**< Cell-periodic u_{nk}: applies exp(-i G_b . tau) across BZ boundary. */
    GDFT_WANN_GAUGE_LATTICE = 1   /**< Lattice-periodic c_{nk}: applies exp(-i b . tau) on every link. */
} gdft_wann_gauge;

/**
 * @brief Configurable tolerances and solver limits for Wannier and topological kernels.
 *
 * Initialize with gdft_wann_cfg_init() before overriding fields.
 */
typedef struct {
    double conv_tol;     /**< Spread minimization convergence tolerance |dOmega| in bohr^2 (default 1e-10). */
    double dis_tol;      /**< SMV disentanglement convergence tolerance |dOmega_I| in bohr^2 (default 1e-10). */
    int max_iter;        /**< Maximum Marzari-Vanderbilt localization iterations (default 256). */
    int dis_max_iter;    /**< Maximum SMV disentanglement iterations (default 128). */
    double step;         /**< Initial unitary steepest-descent / CG step factor (default 0.25). */
    double mix;          /**< SMV disentanglement subspace mixing parameter in (0, 1] (default 0.5). */
    double smear;        /**< Lorentzian / Fermi broadening width in Hartree (default 1e-4). */
    double fd_disp;      /**< Finite-difference atomic displacement in bohr for Born charges (default 1e-3). */
    double fd_strain;    /**< Finite-difference homogeneous strain step for piezoelectricity (default 1e-3). */
    int use_cg;          /**< 1 for Polak-Ribiere conjugate gradient, 0 for steepest descent (default 1). */
    int nthreads;        /**< OpenMP thread count (<= 0 uses 1; default 1). */
    double dis_win_min;  /**< Outer disentanglement energy window lower bound in Hartree. */
    double dis_win_max;  /**< Outer disentanglement energy window upper bound in Hartree. */
    double dis_froz_min;  /**< Inner frozen energy window lower bound in Hartree (disabled if min > max). */
    double dis_froz_max;  /**< Inner frozen energy window upper bound in Hartree (disabled if min > max). */
    double eps;           /**< Numerical zero and singularity epsilon (default 1e-14). */
    double deg_tol;       /**< Degeneracy grouping tolerance for eigenphases and shell weights (default 1e-10). */
    double shell_tol;     /**< Relative |b|^2 shell grouping tolerance for B1 stencil (default 1e-9). */
    double zero_tol;      /**< Zero-pivot and CG quadratic-step denominator threshold (default 1e-18). */
    double shell_sv_tol;  /**< Relative eigenvalue cutoff in B1 shell solver (default 1e-12). */
    double shell_res_tol; /**< B1 completeness residual tolerance (default 1e-8). */
    double grad_tol;      /**< Spread-minimization gradient-norm convergence tolerance in bohr^2 (default 1e-13). */
} gdft_wann_cfg;

/**
 * @brief Result summary for Marzari-Vanderbilt MLWF spread minimization.
 */
typedef struct {
    double omega_total; /**< Total Wannier spread Omega = Omega_I + Omega_D + Omega_OD (bohr^2). */
    double omega_i;     /**< Gauge-invariant spread Omega_I (bohr^2). */
    double omega_d;     /**< Diagonal spread Omega_D (bohr^2). */
    double omega_od;    /**< Off-diagonal spread Omega_OD (bohr^2). */
    double grad_norm;   /**< Final Frobenius norm of the spread gradient. */
    int iters;          /**< Localization iterations performed. */
    int converged;      /**< 1 if converged within conv_tol, 0 otherwise. */
} gdft_wann_res;

/**
 * @brief Result summary for SMV subspace disentanglement.
 */
typedef struct {
    double omega_i; /**< Final gauge-invariant spread Omega_I (bohr^2). */
    int iters;      /**< Disentanglement iterations performed. */
    int converged;  /**< 1 if converged within dis_tol, 0 otherwise. */
} gdft_wann_dis_res;

/**
 * @brief Result summary for King-Smith-Vanderbilt Berry-phase polarization.
 */
typedef struct {
    double berry_phase[3]; /**< Dimensionless string-averaged Berry phase per lattice axis in (-pi, pi]. */
    double pol_el[3];      /**< Electronic polarization vector P_el in atomic units (e / bohr^2). */
    double pol_ion[3];     /**< Ionic polarization vector P_ion in atomic units (e / bohr^2). */
    double pol_tot[3];     /**< Total polarization P_el + P_ion wrapped modulo polarization quantum. */
    double pol_quant[9];   /**< Polarization quantum vectors P_{q,a} = (g_s / Omega) a_a, row-major (3, 3). */
    double volume;         /**< Unit-cell generalized volume in bohr^d. */
} gdft_wann_pol_res;

/**
 * @brief Result summary for FHS discrete Berry curvature and Chern number.
 */
typedef struct {
    double chern;      /**< Exact FHS Chern number C = (1 / 2pi) sum F_12 (integer up to machine precision). */
    int chern_int;     /**< Nearest integer Chern number. */
    double max_plaq;   /**< Maximum absolute plaquette flux |F_12(k)| in radians. */
    double area_bz;    /**< 2D Brillouin-zone slice area |b_ax1 x b_ax2| in bohr^-2. */
} gdft_wann_chern_res;

/**
 * @brief Result summary for Wilson-loop WCCs and Z2 topological invariant.
 */
typedef struct {
    int z2;          /**< Z2 topological invariant (0 = trivial, 1 = topological) via largest-gap tracking. */
    double winding;  /**< Full-BZ Wilson-loop phase winding number (equals Chern number for 2D insulators). */
    double max_gap;  /**< Minimum over k_perp of the largest circular WCC gap (radians). */
} gdft_wann_z2_res;

/**
 * @brief Result summary for Wannier-interpolated Kubo Anomalous Hall Conductivity.
 */
typedef struct {
    double sigma[9];      /**< 3x3 AHC tensor in atomic units (row-major; e^2/(hbar*bohr) in 3D, e^2/hbar in 2D). */
    double sigma_e2h[9];  /**< 2D Hall conductance in units of e^2/h (row-major; 3D multiplied by c_z). */
    double omega_int[9];  /**< Integrated Berry curvature over BZ (row-major 3x3). */
} gdft_wann_ahc_res;

/**
 * @brief Initialize a Wannier configuration struct with standard defaults.
 *
 * @param[out] cfg Configuration struct to initialize.
 */
void gdft_wann_cfg_init(gdft_wann_cfg *cfg);

/**
 * @brief Construct Marzari-Vanderbilt B1 finite-difference neighbor shells for a k-mesh.
 *
 * Determines neighbor vectors b_s and weights w_s satisfying the completeness
 * relation sum_s w_s b_{s,a} b_{s,b} = delta_{ab} on the active periodic axes.
 *
 * @param[in]  a_lat   Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nk      Monkhorst-Pack / Gamma-centered k-mesh dimensions {nk1, nk2, nk3}.
 * @param[out] b_lat   Optional row-major reciprocal lattice vectors (3, 3) in bohr^-1 (may be NULL).
 * @param[out] nb_out  Number of neighbor vectors in the shell (<= GDFT_WANN_MAX_NB).
 * @param[out] b_cart  Cartesian neighbor vectors, shape (*nb_out, 3) in bohr^-1 (caller allocates 3*GDFT_WANN_MAX_NB).
 * @param[out] wb      Shell weights w_s in bohr^2 (caller allocates GDFT_WANN_MAX_NB).
 * @param[out] nn_k    Wrapped neighbor k-point indices, shape (nk_tot, *nb_out) (caller allocates nk_tot*GDFT_WANN_MAX_NB).
 * @param[out] nn_g    Integer reciprocal-lattice shift vectors G_b, shape (nk_tot, *nb_out, 3) (may be NULL).
 * @return 0 on success, negative error code on invalid lattice or mesh.
 */
int gdft_wann_shells(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], double b_lat[9],
    int *nb_out, double *b_cart, double *wb, int *nn_k, int *nn_g);

/**
 * @brief Compute Bloch overlap matrices M^{(k,b)}_{mn} = <u_{mk} | u_{n,k+b}>.
 *
 * @param[in]  bl      Optional BLAS dispatch table (may be NULL).
 * @param[in]  nk_tot  Total number of k-points on the uniform mesh.
 * @param[in]  nb      Number of neighbor b-vectors per k-point.
 * @param[in]  n_orb   Number of basis orbitals per unit cell.
 * @param[in]  n_bands Number of Bloch bands per k-point.
 * @param[in]  u_z     Interleaved complex Bloch eigenvectors, shape (nk_tot, n_orb, n_bands), columns are bands.
 * @param[in]  s_kb_z  Optional interleaved complex AO overlap metric S(k,b), shape (nk_tot, nb, n_orb, n_orb) (NULL = identity).
 * @param[in]  b_cart  Neighbor vectors in bohr^-1, shape (nb, 3).
 * @param[in]  b_lat   Reciprocal lattice vectors in bohr^-1, row-major (3, 3).
 * @param[in]  nn_k    Wrapped neighbor k-point indices, shape (nk_tot, nb).
 * @param[in]  nn_g    Optional integer G-shift vectors, shape (nk_tot, nb, 3) (may be NULL).
 * @param[in]  orb_pos Optional Cartesian orbital positions in bohr, shape (n_orb, 3) (NULL = origin).
 * @param[in]  gauge   Phase convention (gdft_wann_gauge).
 * @param[in]  nthreads OpenMP thread count (<= 0 uses 1).
 * @param[out] m_kb_z  Output interleaved complex overlap matrices, shape (nk_tot, nb, n_bands, n_bands).
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_overlaps(const gdft_blas *bl, const gdft_wann_cfg *cfg, int nk_tot, int nb, int n_orb, int n_bands,
    const double *u_z, const double *s_kb_z, const double *b_cart, const double b_lat[9],
    const int *nn_k, const int *nn_g, const double *orb_pos, int gauge, int nthreads,
    double *m_kb_z);

/**
 * @brief Run Souza-Marzari-Vanderbilt (SMV) disentanglement for entangled bands.
 *
 * Minimizes the gauge-invariant spread Omega_I over an n_wann-dimensional subspace
 * extracted from n_bands Bloch bands at each k-point.
 *
 * @param[in]  bl      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]  cfg     Wannier configuration (uses dis_tol, dis_max_iter, mix, dis_win_*, dis_froz_*, nthreads).
 * @param[in]  nk_tot  Total number of k-points.
 * @param[in]  nb      Number of neighbor b-vectors per k-point.
 * @param[in]  n_bands Number of input Bloch bands (>= n_wann).
 * @param[in]  n_wann  Number of target Wannier functions.
 * @param[in]  wb      Shell weights, shape (nb,).
 * @param[in]  nn_k    Neighbor k-point indices, shape (nk_tot, nb).
 * @param[in]  m_kb_z  Input overlap matrices, shape (nk_tot, nb, n_bands, n_bands), interleaved complex.
 * @param[in]  eigvals Optional Bloch eigenvalues in Hartree, shape (nk_tot, n_bands) (may be NULL).
 * @param[in]  proj_z  Optional initial trial projection matrices A(k), shape (nk_tot, n_bands, n_wann) (may be NULL).
 * @param[out] u_dis_z Output orthonormal subspace matrices U_dis(k), shape (nk_tot, n_bands, n_wann).
 * @param[out] m_sub_z Output disentangled overlaps, shape (nk_tot, nb, n_wann, n_wann).
 * @param[out] out     Optional disentanglement result summary (may be NULL).
 * @return 0 on success, negative error code on invalid input or failure.
 */
int gdft_wann_disentangle(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    int nk_tot, int nb, int n_bands, int n_wann,
    const double *wb, const int *nn_k, const double *m_kb_z,
    const double *eigvals, const double *proj_z,
    double *u_dis_z, double *m_sub_z, gdft_wann_dis_res *out);

/**
 * @brief Run Marzari-Vanderbilt MLWF gauge optimization minimizing total spread Omega.
 *
 * Applies monotone backtracking unitary steepest descent or Polak-Ribiere CG with
 * exact matrix exponentials via gdft_zheev_z.
 *
 * @param[in]     bl      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]     cfg     Wannier configuration (uses conv_tol, max_iter, step, use_cg, nthreads).
 * @param[in]     nk_tot  Total number of k-points.
 * @param[in]     nb      Number of neighbor b-vectors per k-point.
 * @param[in]     n_wann  Number of Wannier functions.
 * @param[in]     b_cart  Neighbor vectors in bohr^-1, shape (nb, 3).
 * @param[in]     wb      Shell weights in bohr^2, shape (nb,).
 * @param[in]     nn_k    Neighbor k-point indices, shape (nk_tot, nb).
 * @param[in]     m_kb_z  Input overlap matrices, shape (nk_tot, nb, n_wann, n_wann), interleaved complex.
 * @param[in,out] u_z     Unitary gauge matrices U(k), shape (nk_tot, n_wann, n_wann); if identity_init != 0, initialized to I.
 * @param[in]     identity_init Non-zero to initialize u_z to identity; 0 to warm-start from caller u_z.
 * @param[out]    centers Optional output Wannier centers in bohr, shape (n_wann, 3) (may be NULL).
 * @param[out]    spreads Optional output individual Wannier spreads in bohr^2, shape (n_wann,) (may be NULL).
 * @param[out]    out     Optional spread summary (may be NULL).
 * @return 0 on success, negative error code on invalid input or failure.
 */
int gdft_wann_localize(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    int nk_tot, int nb, int n_wann,
    const double *b_cart, const double *wb, const int *nn_k,
    const double *m_kb_z, double *u_z, int identity_init,
    double *centers, double *spreads, gdft_wann_res *out);

/**
 * @brief Construct real-space Wannier Hamiltonian H(R) from Bloch eigenvalues and gauge U(k).
 *
 * Forms H^{(W)}(k) = U(k)^dagger diag(eps(k)) U(k) and discrete Fourier transforms to
 * the centered real-space lattice grid R_r.
 *
 * @param[in]  a_lat   Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nk      Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[in]  n_bands Number of input Bloch bands (>= n_wann).
 * @param[in]  n_wann  Number of Wannier functions.
 * @param[in]  eigvals Bloch eigenvalues in Hartree, shape (nk_tot, n_bands).
 * @param[in]  u_tot_z Combined gauge matrices U_dis(k)*U(k), shape (nk_tot, n_bands, n_wann), interleaved complex.
 * @param[out] r_int   Output integer lattice vectors R, shape (nk_tot, 3).
 * @param[out] r_cart  Output Cartesian lattice vectors R in bohr, shape (nk_tot, 3).
 * @param[out] ham_r_z Output real-space Hamiltonian H(R) in Hartree, shape (nk_tot, n_wann, n_wann), interleaved complex.
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_ham_r(const double a_lat[9], const int nk[3], int n_bands, int n_wann,
    const double *eigvals, const double *u_tot_z,
    int *r_int, double *r_cart, double *ham_r_z);

/**
 * @brief Interpolate Wannier band structure at arbitrary fractional k-points.
 *
 * Evaluates H(k) = sum_R exp(i 2pi k_frac . R_int) H(R) and diagonalizes via gdft_zheev_z.
 *
 * @param[in]  bl       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]  nr       Number of real-space lattice vectors R.
 * @param[in]  n_wann   Number of Wannier functions.
 * @param[in]  r_int    Integer lattice vectors R, shape (nr, 3).
 * @param[in]  ham_r_z  Real-space Wannier Hamiltonian H(R) in Hartree, shape (nr, n_wann, n_wann).
 * @param[in]  nk_q     Number of query k-points.
 * @param[in]  kpts_frac Fractional query k-points, shape (nk_q, 3).
 * @param[in]  nthreads OpenMP thread count (<= 0 uses 1).
 * @param[out] eig_out  Interpolated eigenvalues in Hartree, shape (nk_q, n_wann).
 * @param[out] vec_out  Optional interpolated eigenvectors, shape (nk_q, n_wann, n_wann) (may be NULL).
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_interp(const gdft_blas *bl, int nr, int n_wann,
    const int *r_int, const double *ham_r_z,
    int nk_q, const double *kpts_frac, int nthreads,
    double *eig_out, double *vec_out);

/**
 * @brief Compute King-Smith-Vanderbilt Berry-phase electric polarization.
 *
 * Evaluates string-averaged Im ln det M^{(k, k+b_a)} along each periodic axis with
 * nk[a] > 1, returning electronic, ionic, and modulo-quantum total polarization.
 *
 * @param[in]  a_lat   Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nk      Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[in]  n_orb   Number of basis orbitals per unit cell.
 * @param[in]  n_occ   Number of occupied bands.
 * @param[in]  u_z     Occupied Bloch eigenvectors, shape (nk_tot, n_orb, n_occ), interleaved complex.
 * @param[in]  s_step_z Optional AO overlap metric along +b_0, +b_1, +b_2, shape (3, nk_tot, n_orb, n_orb) (NULL = identity).
 * @param[in]  orb_pos Optional Cartesian orbital positions in bohr, shape (n_orb, 3) (NULL = origin).
 * @param[in]  gauge   Phase convention (gdft_wann_gauge).
 * @param[in]  spin_deg Spin degeneracy factor (2.0 for spin-restricted, 1.0 for spin-polarized).
 * @param[in]  natm    Number of atoms for ionic polarization (0 skips ionic term).
 * @param[in]  z_ion   Optional ionic valence charges, shape (natm,) (may be NULL if natm == 0).
 * @param[in]  xyz     Optional Cartesian atomic coordinates in bohr, shape (natm, 3) (may be NULL if natm == 0).
 * @param[out] out     Output Berry-phase polarization summary.
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_berry_pol(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], int n_orb, int n_occ,
    const double *u_z, const double *s_step_z, const double *orb_pos, int gauge,
    double spin_deg, int natm, const double *z_ion, const double *xyz,
    gdft_wann_pol_res *out);

/**
 * @brief Compute Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature and integer Chern number.
 *
 * @param[in]  a_lat    Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nk       Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[in]  ax1      First periodic plane axis in {0, 1, 2}.
 * @param[in]  ax2      Second periodic plane axis in {0, 1, 2} (ax2 != ax1).
 * @param[in]  slice_idx Index along the remaining third axis (0 for 2D systems).
 * @param[in]  n_orb    Number of basis orbitals.
 * @param[in]  n_occ    Number of occupied bands.
 * @param[in]  u_z      Occupied Bloch eigenvectors, shape (nk_tot, n_orb, n_occ), interleaved complex.
 * @param[in]  orb_pos  Optional Cartesian orbital positions in bohr, shape (n_orb, 3) (NULL = origin).
 * @param[in]  gauge    Phase convention (gdft_wann_gauge).
 * @param[out] curv_out Optional discrete Berry curvature Omega_{12}(k) in bohr^2, shape (nk[ax1], nk[ax2]) (may be NULL).
 * @param[out] out      Output Chern number summary.
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_chern(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], int ax1, int ax2,
    int slice_idx, int n_orb, int n_occ, const double *u_z, const double *orb_pos, int gauge,
    double *curv_out, gdft_wann_chern_res *out);

/**
 * @brief Compute Wilson-loop hybrid Wannier Charge Centers (WCCs) and Z2 invariant.
 *
 * Forms unitary-projected Wilson loops along ax1 as a function of k_perp along ax2,
 * extracts WCC phases theta_n(k_perp) in [-pi, pi), and evaluates the Z2 invariant
 * over the half-BZ [0, pi] via Soluyanov-Vanderbilt largest-gap tracking.
 *
 * @param[in]  bl       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]  a_lat    Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nk       Uniform k-mesh dimensions {nk1, nk2, nk3} (nk[ax2] must be even for Z2).
 * @param[in]  ax1      Wilson-loop integration axis in {0, 1, 2}.
 * @param[in]  ax2      Parameter axis k_perp in {0, 1, 2} (ax2 != ax1).
 * @param[in]  slice_idx Index along the remaining third axis (0 for 2D systems).
 * @param[in]  n_orb    Number of basis orbitals.
 * @param[in]  n_occ    Number of occupied bands.
 * @param[in]  u_z      Occupied Bloch eigenvectors, shape (nk_tot, n_orb, n_occ), interleaved complex.
 * @param[in]  orb_pos  Optional Cartesian orbital positions in bohr, shape (n_orb, 3) (NULL = origin).
 * @param[in]  gauge    Phase convention (gdft_wann_gauge).
 * @param[out] wcc_out  Optional sorted WCC phases in [-pi, pi), shape (nk[ax2], n_occ) (may be NULL).
 * @param[out] out      Output Z2 and winding summary.
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_wilson_z2(const gdft_blas *bl, const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3],
    int ax1, int ax2, int slice_idx, int n_orb, int n_occ,
    const double *u_z, const double *orb_pos, int gauge,
    double *wcc_out, gdft_wann_z2_res *out);

/**
 * @brief Compute Kubo Anomalous Hall Conductivity (AHC) from a real-space Wannier Hamiltonian.
 *
 * Evaluates Berry curvature via exact analytic Wannier velocity operators
 * dH(k)/dk_a = sum_R i R_a exp(i k.R) H(R) on an interpolation k-mesh.
 *
 * @param[in]  bl       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param[in]  cfg      Wannier configuration (uses smear and nthreads).
 * @param[in]  a_lat    Row-major direct lattice vectors (3, 3) in bohr.
 * @param[in]  nr       Number of real-space lattice vectors R.
 * @param[in]  n_wann   Number of Wannier functions.
 * @param[in]  r_int    Integer lattice vectors R, shape (nr, 3).
 * @param[in]  r_cart   Cartesian lattice vectors R in bohr, shape (nr, 3).
 * @param[in]  ham_r_z  Real-space Wannier Hamiltonian H(R) in Hartree, shape (nr, n_wann, n_wann).
 * @param[in]  nk_interp Dense interpolation k-mesh {nk1, nk2, nk3}.
 * @param[in]  e_fermi  Fermi energy in Hartree.
 * @param[in]  temp_ha  Electronic temperature in Hartree (0.0 uses step occupation).
 * @param[out] out      Output AHC tensor summary.
 * @return 0 on success, negative error code on invalid input.
 */
int gdft_wann_ahc(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    const double a_lat[9], int nr, int n_wann,
    const int *r_int, const double *r_cart, const double *ham_r_z,
    const int nk_interp[3], double e_fermi, double temp_ha,
    gdft_wann_ahc_res *out);

/**
 * @brief Extract periodic Bloch eigenstates and translationally invariant overlaps from a gdft_job.
 *
 * Runs periodic supercell SCF on @p job, forms Hermitian F(k) and S(k) on @p nk,
 * solves the generalized Bloch eigenproblem via gdft_zheev_z, and builds exact
 * dipole-phase AO overlap metrics S(k,b) so rigid translations leave total Berry
 * polarization invariant.
 *
 * @param[in]  job      Periodic calculation descriptor (n_tv in 1..3, tv[9], xyz, basis, functional).
 * @param[in]  nk       Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[in]  nb       Number of neighbor vectors from gdft_wann_shells().
 * @param[in]  b_cart   Neighbor vectors in bohr^-1, shape (nb, 3).
 * @param[in]  nn_k     Wrapped neighbor k-point indices, shape (nk_tot, nb).
 * @param[out] nao_out  Number of unit-cell atomic orbitals.
 * @param[out] nocc_out Number of occupied bands per k-point (nelec / 2).
 * @param[out] eig_out  Optional output Bloch eigenvalues in Hartree, shape (nk_tot, nao) (may be NULL).
 * @param[out] u_out    Optional output Bloch eigenvectors C(k), shape (nk_tot, nao, nao), interleaved complex (may be NULL).
 * @param[out] m_kb_out Optional output occupied overlap matrices M(k,b), shape (nk_tot, nb, nocc, nocc) (may be NULL).
 * @param[out] pol_out  Optional output Berry-phase polarization for the equilibrium crystal (may be NULL).
 * @return 0 on success, negative error code on failure.
 */
int gdft_wann_pbc_bloch(const gdft_job *job, const gdft_wann_cfg *cfg, const int nk[3], int nb,
    const double *b_cart, const int *nn_k,
    int *nao_out, int *nocc_out, double *eig_out, double *u_out,
    double *m_kb_out, gdft_wann_pol_res *pol_out);

/**
 * @brief Compute Born effective charge tensors Z*_{k,ab} = (Omega / e) dP_a / du_{k,b} for a periodic gdft_job.
 *
 * Uses central finite atomic displacements (+/- cfg->fd_disp) and Berry-phase
 * polarization differences unwrapped across the polarization quantum lattice.
 *
 * @param[in]  job    Periodic calculation descriptor.
 * @param[in]  cfg    Wannier configuration (uses fd_disp and nthreads).
 * @param[in]  nk     Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[out] z_born Output Born effective charge tensors in elementary charge units, shape (natm, 3, 3).
 * @return 0 on success, negative error code on failure.
 */
int gdft_wann_pbc_born(const gdft_job *job, const gdft_wann_cfg *cfg,
    const int nk[3], double *z_born);

/**
 * @brief Compute the clamped-ion piezoelectric tensor e_{a,bg} = dP_a / deps_{bg} for a periodic gdft_job.
 *
 * Applies symmetric homogeneous strain perturbations (+/- cfg->fd_strain) to lattice
 * vectors and fractional-fixed atomic coordinates and differentiates Berry polarization.
 *
 * @param[in]  job   Periodic calculation descriptor.
 * @param[in]  cfg   Wannier configuration (uses fd_strain and nthreads).
 * @param[in]  nk    Uniform k-mesh dimensions {nk1, nk2, nk3}.
 * @param[out] piezo Output piezoelectric tensor e_{a,v} in atomic units (e / bohr^2), shape (3, 6) in Voigt order (xx, yy, zz, yz, xz, xy).
 * @return 0 on success, negative error code on failure.
 */
int gdft_wann_pbc_piezo(const gdft_job *job, const gdft_wann_cfg *cfg,
    const int nk[3], double *piezo);

#ifdef __cplusplus
}
#endif
