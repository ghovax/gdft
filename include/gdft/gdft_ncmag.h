/**
 * @file gdft_ncmag.h
 * @brief Native C11 float64 periodic non-collinear spin DFT, spin-orbit coupling,
 * Generalized Bloch Theorem spin-spirals, magnetocrystalline anisotropy energy (MAE),
 * and Magnetic Force Theorem (LKAG) exchange tensor and Dzyaloshinskii-Moriya
 * interaction (DMI) kernels.
 *
 * All energies are in Hartree, lengths in bohr, magnetic moments in Bohr magnetons,
 * and k/q wavevectors in fractional reciprocal lattice coordinates. Complex matrices
 * use interleaved float64 [re, im] pairs in row-major order. Spinor matrices use
 * block ordering: indices [0, n_orb) are spin-up and [n_orb, 2*n_orb) are spin-down.
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default SCF density and magnetization residual tolerance. */
#define GDFT_NCMAG_SCF_TOL 1e-10

/** @brief Default maximum non-collinear SCF iterations. */
#define GDFT_NCMAG_MAX_ITER 128

/** @brief Default linear and Anderson mixing step factor. */
#define GDFT_NCMAG_MIX 0.5

/** @brief Default Fermi-Dirac electronic smearing width in Hartree. */
#define GDFT_NCMAG_SMEAR 1e-2

/** @brief Default Gauss-Legendre quadrature nodes per complex contour segment. */
#define GDFT_NCMAG_N_CONTOUR 32

/** @brief Default infinitesimal Green's function broadening in Hartree. */
#define GDFT_NCMAG_ETA 1e-4

/** @brief Default Pulay/Anderson DIIS history depth. */
#define GDFT_NCMAG_DIIS_SPACE 8

/** @brief Default DIIS B-matrix diagonal regularization. */
#define GDFT_NCMAG_DIIS_REG 1e-12

/** @brief Default number of Matsubara poles enclosed by finite-temperature contour. */
#define GDFT_NCMAG_N_MATSUBARA 8

/** @brief Default numerical zero guard for densities, occupations, and norms. */
#define GDFT_NCMAG_EPS 1e-14

/** @brief Default minimum overlap eigenvalue threshold for Lowdin orthogonalization. */
#define GDFT_NCMAG_S_MIN 1e-12

/** @brief Default bisection convergence tolerance for chemical potential mu in Hartree. */
#define GDFT_NCMAG_MU_TOL 1e-13

/** @brief Default maximum bisection iterations for chemical potential mu. */
#define GDFT_NCMAG_MU_MAXIT 128

/** @brief Default dimensionless Fermi-Dirac exponent clipping threshold. */
#define GDFT_NCMAG_FD_CLIP 64.0

/** @brief Default Newton tolerance for Gauss-Legendre contour quadrature nodes. */
#define GDFT_NCMAG_GL_TOL 1e-14

/** @brief Default maximum Newton iterations for Gauss-Legendre contour quadrature nodes. */
#define GDFT_NCMAG_GL_MAXIT 64

/** @brief Default relative magnetization norm cutoff |m|/n for smooth LSDA |m| -> 0 limit. */
#define GDFT_NCMAG_M_NORM_CUT 1e-12

/** @brief Evaluation mode for Generalized Bloch Theorem spin-spiral calculations. */
typedef enum {
    GDFT_NCMAG_SPIRAL_SCF = 0,      /**< Self-consistent spin-spiral SCF at fixed electron count. */
    GDFT_NCMAG_SPIRAL_FORCE_N = 1,  /**< Frozen-potential force-theorem energy at fixed electron count. */
    GDFT_NCMAG_SPIRAL_FORCE_MU = 2  /**< Frozen-potential grand potential at fixed chemical potential mu. */
} gdft_ncmag_spiral_mode;

/**
 * @brief Configurable tolerances and solver limits for non-collinear magnetism kernels.
 *
 * Initialize with gdft_ncmag_cfg_init() before overriding fields.
 */
typedef struct {
    double scf_tol;   /**< SCF density/magnetization L2 residual tolerance (default 1e-10). */
    int max_iter;     /**< Maximum SCF iterations (default 128). */
    double mix;       /**< Linear/Anderson mixing parameter in (0, 1] (default 0.5). */
    double smear;     /**< Fermi-Dirac smearing width in Hartree (default 1e-2). */
    int n_contour;    /**< Gauss-Legendre points per complex contour segment (default 32). */
    double eta;       /**< Green's function broadening in Hartree for T->0 contour (default 1e-4). */
    int diis_space;   /**< Pulay/Anderson DIIS subspace depth (default 8). */
    double diis_reg;  /**< DIIS B-matrix diagonal regularization (default 1e-12). */
    int n_matsubara;  /**< Number of Matsubara poles enclosed by finite-T contour (default 8). */
    double eps;       /**< Numerical zero guard for densities, occupations, and norms (default 1e-14). */
    double s_min;     /**< Minimum overlap eigenvalue for Lowdin orthogonalization (default 1e-12). */
    double mu_tol;    /**< Bisection tolerance for chemical potential mu in Hartree (default 1e-13). */
    int mu_maxit;     /**< Maximum bisection iterations for chemical potential mu (default 128). */
    double fd_clip;   /**< Dimensionless Fermi-Dirac exponent clip threshold (default 64.0). */
    double gl_tol;    /**< Newton tolerance for Gauss-Legendre quadrature nodes (default 1e-14). */
    int gl_maxit;     /**< Maximum Newton iterations for Gauss-Legendre quadrature nodes (default 64). */
    double m_norm_cut;/**< Relative magnetization norm cutoff |m|/n for LSDA B_xc limit (default 1e-12). */
    int nthreads;     /**< OpenMP thread count (<= 0 uses runtime default, default 1). */
} gdft_ncmag_cfg;

/**
 * @brief Summary outputs of a periodic 2-component non-collinear spinor SCF calculation.
 */
typedef struct {
    double e_tot;     /**< Variational total free energy per unit cell in Hartree. */
    double e_band;    /**< Kohn-Sham band energy per unit cell in Hartree. */
    double e_dc;      /**< Double-counting energy correction in Hartree. */
    double e_ent;     /**< Electronic Fermi-Dirac entropy contribution -T*S in Hartree. */
    double mu;        /**< Chemical potential (Fermi level) in Hartree. */
    double m_tot[3];  /**< Total unit-cell magnetic moment vector (mx, my, mz). */
    double residual;  /**< Final L2 norm of (n, m) density residual. */
    int n_iter;       /**< Number of SCF iterations performed. */
    int converged;    /**< Non-zero if converged within cfg->scf_tol. */
} gdft_ncmag_scf_res;

/**
 * @brief Relativistic Magnetic Force Theorem (LKAG) exchange tensor and DMI outputs
 * for a single site pair (i, j) separated by lattice vector R_ij.
 *
 * Follows the Heisenberg convention H = -sum_{i != j} e_i^T J_ij e_j, so J > 0
 * favors ferromagnetic alignment and J < 0 favors antiferromagnetic alignment.
 */
typedef struct {
    double j_iso;       /**< Transverse isotropic exchange 0.5*(J_xx + J_yy) in Hartree. */
    double j_tensor[9]; /**< Full 3x3 relativistic exchange tensor J_ij^{ab} in Hartree (row-major). */
    double j_sym[9];    /**< Traceless symmetric anisotropic exchange tensor in Hartree (row-major). */
    double dmi[3];      /**< Antisymmetric DMI vector (Dx, Dy, Dz) in Hartree. */
} gdft_ncmag_lkag_res;

/**
 * @brief Populate @p cfg with default non-collinear magnetism solver parameters.
 * @param cfg Configuration struct to initialize.
 */
void gdft_ncmag_cfg_init(gdft_ncmag_cfg *cfg);

/**
 * @brief Decompose a 2-component spinor density matrix into orbital charge and magnetization.
 *
 * Computes n_a = Tr(P_a) and m_a = Tr(P_a sigma) for each orbital diagonal 2x2 spin block
 * of the interleaved complex matrix @p p_spinor of shape (2*n_orb, 2*n_orb).
 *
 * @param n_orb     Number of spatial orbitals.
 * @param p_spinor  Interleaved complex spinor density matrix, length 2*(2*n_orb)^2.
 * @param n_out     Output per-orbital electron densities (n_orb,).
 * @param m_out     Output per-orbital magnetization vectors (n_orb, 3).
 * @return 0 on success, or negative error code on invalid input.
 */
int gdft_ncmag_pauli_decomp(int n_orb, const double *p_spinor, double *n_out, double *m_out);

/**
 * @brief Evaluate spin-rotationally invariant non-collinear LSDA XC energy and magnetic field.
 *
 * Evaluates Slater-Dirac exchange plus Perdew-Zunger LSDA correlation on real-space grid
 * points, returning energy density e_xc (Ha/bohr^3), scalar potential v_n = d(e_xc)/dn (Ha),
 * and local XC magnetic field B_xc = (d(e_xc)/d|m|) m_hat (Ha) with smooth |m| -> 0 limit.
 *
 * @param cfg      Optional solver configuration (NULL uses defaults from gdft_ncmag_cfg_init()).
 * @param n_pts    Number of real-space grid points.
 * @param n_in     Total electron density n(r) >= 0 at each grid point (n_pts,).
 * @param m_in     Magnetization vector m(r) at each grid point (n_pts, 3).
 * @param e_xc_out Output XC energy density n*eps_xc in Ha/bohr^3 (n_pts,).
 * @param v_n_out  Output scalar XC potential v_xc in Hartree (n_pts,).
 * @param b_xc_out Output local XC magnetic field vector B_xc in Hartree (n_pts, 3).
 * @return 0 on success, or negative error code on invalid input.
 */
int gdft_ncmag_vxc_grid(const gdft_ncmag_cfg *cfg, int64_t n_pts, const double *n_in,
    const double *m_in, double *e_xc_out, double *v_n_out, double *b_xc_out);

/**
 * @brief Build the Hermitian spin-orbit coupling spinor matrix H_SOC = xi * L . S.
 *
 * Forms H_SOC = 0.5 * xi * (Lx sigma_x + Ly sigma_y + Lz sigma_z) in block spinor layout
 * (2*n_orb, 2*n_orb), using 0.5*(xi[a] + xi[b]) for matrix element (a, b).
 *
 * @param n_orb     Number of spatial orbitals.
 * @param xi        Per-orbital SOC coupling strengths in Hartree (n_orb,).
 * @param lx        Interleaved complex Lx matrix (n_orb, n_orb).
 * @param ly        Interleaved complex Ly matrix (n_orb, n_orb).
 * @param lz        Interleaved complex Lz matrix (n_orb, n_orb).
 * @param h_soc_out Output interleaved complex Hermitian spinor matrix (2*n_orb, 2*n_orb).
 * @return 0 on success, or negative error code on invalid input.
 */
int gdft_ncmag_soc_ls(int n_orb, const double *xi, const double *lx, const double *ly,
    const double *lz, double *h_soc_out);

/**
 * @brief Solve periodic 2-component non-collinear spinor SCF with DIIS mixing.
 *
 * Self-consistently solves H_eff(k) = H0(k) x I_2 + H_SOC(k) + V_Hxc + V_ext across
 * @p nk k-points using Pauli decomposition P_a = 0.5*(n_a I + m_a . sigma), local
 * Hartree potential U_a n_a, spin-rotationally invariant exchange field B_xc,a = -0.5*I_a*m_a,
 * Fermi-Dirac smearing, and Pulay/Anderson DIIS via gdft_diis_extrap().
 *
 * @param blas      Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param cfg       Solver configuration (NULL uses defaults from gdft_ncmag_cfg_init()).
 * @param nk        Number of k-points (>= 1).
 * @param n_orb     Number of spatial orbitals per unit cell (>= 1).
 * @param n_elec    Target electron count per unit cell in (0, 2*n_orb).
 * @param wk        Normalized k-point weights summing to 1 (nk,).
 * @param h0_k      Interleaved complex spin-independent Bloch Hamiltonians (nk, n_orb, n_orb).
 * @param h_soc_k   Optional interleaved complex spinor SOC Hamiltonians (nk, 2*n_orb, 2*n_orb), or NULL.
 * @param s_k       Optional interleaved complex spatial overlap matrices (nk, n_orb, n_orb), or NULL.
 * @param u_hub     Optional per-orbital Hartree parameters U_a in Hartree (n_orb,), or NULL.
 * @param i_stoner  Per-orbital Stoner exchange parameters I_a in Hartree (n_orb,).
 * @param b_ext     Optional external Zeeman field per orbital in Hartree (n_orb, 3), or NULL.
 * @param m_init    Initial orbital magnetization vectors (n_orb, 3).
 * @param n_out     Output converged per-orbital densities (n_orb,).
 * @param m_out     Output converged per-orbital magnetization vectors (n_orb, 3).
 * @param evals_out Optional output spinor eigenvalues (nk, 2*n_orb) in Hartree, or NULL.
 * @param evecs_out Optional output interleaved complex spinor eigenvectors (nk, 2*n_orb, 2*n_orb), or NULL.
 * @param res       Output SCF summary metrics.
 * @return 0 on success, or negative error code on invalid input or failure.
 */
int gdft_ncmag_scf(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    double n_elec, const double *wk, const double *h0_k, const double *h_soc_k,
    const double *s_k, const double *u_hub, const double *i_stoner, const double *b_ext,
    const double *m_init, double *n_out, double *m_out, double *evals_out, double *evecs_out,
    gdft_ncmag_scf_res *res);

/**
 * @brief Evaluate Generalized Bloch Theorem spin-spiral energy E(q, theta) without supercells.
 *
 * Constructs twisted spinor Bloch Hamiltonians H0(k; q) = diag(H0(k - q/2), H0(k + q/2))
 * from real-space lattice blocks H0(R) and evaluates the flat or conical spin-spiral energy
 * at wavevector @p q_vec (fractional) and cone angle @p theta (radians, pi/2 for flat spiral).
 *
 * @param blas     Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param cfg      Solver configuration (NULL uses defaults).
 * @param mode     Spiral evaluation mode (SCF, fixed-N force theorem, or fixed-mu grand potential).
 * @param nk       Number of k-points (>= 1).
 * @param n_r      Number of real-space lattice vectors R (>= 1).
 * @param n_orb    Number of spatial orbitals per unit cell (>= 1).
 * @param n_elec   Target electron count per unit cell (used in SCF and FORCE_N modes).
 * @param kpts     Fractional k-point coordinates (nk, 3).
 * @param wk       Normalized k-point weights summing to 1 (nk,).
 * @param r_vec    Integer real-space lattice vectors R (n_r, 3).
 * @param h0_r     Interleaved complex real-space Hamiltonians H0(R) (n_r, n_orb, n_orb).
 * @param q_vec    Spin-spiral wavevector in fractional reciprocal coordinates (3,).
 * @param theta    Spiral cone angle in radians (pi/2 for flat spiral).
 * @param phi_orb  Optional per-orbital azimuthal phase offsets in radians (n_orb,), or NULL.
 * @param u_hub    Optional per-orbital Hartree parameters U_a in Hartree (n_orb,), or NULL.
 * @param i_stoner Per-orbital Stoner exchange parameters I_a in Hartree (n_orb,).
 * @param m_mag    Initial (SCF) or fixed (FORCE_N/FORCE_MU) orbital moment magnitudes |m_a| (n_orb,).
 * @param mu_io    In/out chemical potential in Hartree (input in FORCE_MU mode, output otherwise).
 * @param e_tot_out  Output total free energy (SCF/FORCE_N) or grand potential Omega (FORCE_MU) in Hartree.
 * @param e_band_out Optional output band energy in Hartree, or NULL.
 * @param m_out      Optional output orbital moment magnitudes |m_a| (n_orb,), or NULL.
 * @return 0 on success, or negative error code on invalid input or failure.
 */
int gdft_ncmag_spiral(const gdft_blas *blas, const gdft_ncmag_cfg *cfg,
    gdft_ncmag_spiral_mode mode, int nk, int n_r, int n_orb, double n_elec,
    const double *kpts, const double *wk, const int *r_vec, const double *h0_r,
    const double q_vec[3], double theta, const double *phi_orb, const double *u_hub,
    const double *i_stoner, const double *m_mag, double *mu_io, double *e_tot_out,
    double *e_band_out, double *m_out);

/**
 * @brief Compute Magnetocrystalline Anisotropy Energy MAE = E(dir1) - E(dir2) via the
 * Magnetic Force Theorem with spin-orbit coupling.
 *
 * Evaluates the frozen-potential band free energy E(n_hat) = E_band(n_hat) - T*S_FD(n_hat)
 * for magnetization directions @p dir1 and @p dir2 (automatically normalized) using the
 * local scalar potential @p v_n and exchange field magnitude @p b_mag along each direction.
 *
 * @param blas    Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param cfg     Solver configuration (NULL uses defaults).
 * @param nk      Number of k-points (>= 1).
 * @param n_orb   Number of spatial orbitals per unit cell (>= 1).
 * @param n_elec  Target electron count per unit cell in (0, 2*n_orb).
 * @param wk      Normalized k-point weights summing to 1 (nk,).
 * @param h0_k    Interleaved complex spin-independent Bloch Hamiltonians (nk, n_orb, n_orb).
 * @param h_soc_k Optional interleaved complex spinor SOC Hamiltonians (nk, 2*n_orb, 2*n_orb), or NULL.
 * @param s_k     Optional interleaved complex spatial overlap matrices (nk, n_orb, n_orb), or NULL.
 * @param v_n     Optional per-orbital scalar potential v_a in Hartree (n_orb,), or NULL.
 * @param b_mag   Per-orbital signed exchange field magnitude B_a = -0.5*I_a*|m_a| in Hartree (n_orb,).
 * @param dir1    First magnetization direction vector (3,).
 * @param dir2    Second magnetization direction vector (3,).
 * @param e1_out  Optional output free energy E(dir1) in Hartree, or NULL.
 * @param e2_out  Optional output free energy E(dir2) in Hartree, or NULL.
 * @param mae_out Output magnetocrystalline anisotropy energy E(dir1) - E(dir2) in Hartree.
 * @return 0 on success, or negative error code on invalid input or failure.
 */
int gdft_ncmag_mae(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    double n_elec, const double *wk, const double *h0_k, const double *h_soc_k,
    const double *s_k, const double *v_n, const double *b_mag, const double dir1[3],
    const double dir2[3], double *e1_out, double *e2_out, double *mae_out);

/**
 * @brief Extract relativistic LKAG exchange tensors J_ij^{ab} and DMI vectors D_ij
 * via complex Matsubara/Gauss-Legendre Green's-function contour integration.
 *
 * Evaluates J_ij^{ab} = (1/(8*pi)) Im int f(E - mu) Tr[Delta_i sigma_a G_ij(E) Delta_j sigma_b G_ji(E)] dE
 * for @p n_pairs magnetic site pairs in a single diagonalization pass over @p nk k-points.
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param cfg        Solver configuration (NULL uses defaults).
 * @param nk         Number of k-points (>= 1).
 * @param n_orb      Number of spatial orbitals per unit cell (>= 1).
 * @param kpts       Fractional k-point coordinates (nk, 3).
 * @param wk         Normalized k-point weights summing to 1 (nk,).
 * @param h_spinor_k Interleaved complex Hermitian spinor Hamiltonians (nk, 2*n_orb, 2*n_orb).
 * @param mu         Chemical potential (Fermi level) in Hartree.
 * @param delta_orb  Per-orbital exchange splitting Delta_a = I_a*|m_a| in Hartree (n_orb,).
 * @param n_sites    Number of magnetic sites (<= 0 treats each orbital as a site).
 * @param site_offs  Optional site orbital offset table of length (n_sites + 1), or NULL.
 * @param n_pairs    Number of site pairs to evaluate (>= 1).
 * @param site_i     First site index for each pair (n_pairs,).
 * @param site_j     Second site index for each pair (n_pairs,).
 * @param r_ij       Integer lattice displacement R_j - R_i for each pair (n_pairs, 3).
 * @param res_out    Output array of @p n_pairs exchange tensor and DMI results.
 * @return 0 on success, or negative error code on invalid input or failure.
 */
int gdft_ncmag_lkag(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    const double *kpts, const double *wk, const double *h_spinor_k, double mu,
    const double *delta_orb, int n_sites, const int *site_offs, int n_pairs,
    const int *site_i, const int *site_j, const int *r_ij, gdft_ncmag_lkag_res *res_out);

#ifdef __cplusplus
}
#endif
