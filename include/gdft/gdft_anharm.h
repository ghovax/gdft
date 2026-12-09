/**
 * @file gdft_anharm.h
 * @brief Native C11 float64 sparse O(N) anharmonic phonons, SSCHA, and Wannier EPW / Migdal-Eliashberg.
 *
 * Implements sparse triplet/quadruplet 3rd/4th-order anharmonic force-constant Acoustic Sum Rule
 * (ASR) projection, mode Gruneisen parameters, 3-phonon scattering linewidths, Relaxation-Time
 * Approximation (RTA) lattice thermal conductivity, Stochastic Self-Consistent Harmonic
 * Approximation (SSCHA) ensemble sampling, variational free energy, analytical gradients, and
 * self-consistent solver, plus sparse double-Fourier Wannier electron-phonon interpolation,
 * Eliashberg spectral function alpha^2 F(omega), Allen-Dynes / McMillan T_c, and isotropic
 * Matsubara Migdal-Eliashberg superconductivity gap solver.
 * All energies, frequencies, forces, and force constants use atomic units (Hartree, bohr, m_e);
 * temperatures use Kelvin.
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default temperature in Kelvin. */
#define GDFT_ANHARM_TEMP_K 300.0

/** @brief Default energy conservation smearing width in Hartree. */
#define GDFT_ANHARM_SMEAR 1e-3

/** @brief Default number of SSCHA stochastic configurations. */
#define GDFT_ANHARM_SSCHA_SAMPLES 256

/** @brief Default maximum SSCHA self-consistent iterations. */
#define GDFT_ANHARM_SSCHA_MAX_ITER 64

/** @brief Default SSCHA frequency convergence tolerance in Hartree. */
#define GDFT_ANHARM_SSCHA_TOL 1e-6

/** @brief Default SSCHA force-constant update step size. */
#define GDFT_ANHARM_SSCHA_STEP 0.25

/** @brief Default Morel-Anderson Coulomb pseudopotential mu*. */
#define GDFT_ANHARM_MU_STAR 0.1

/** @brief Default number of positive fermionic Matsubara frequencies. */
#define GDFT_ANHARM_N_MATSUBARA 64

/** @brief Default Migdal-Eliashberg gap convergence tolerance in Hartree. */
#define GDFT_ANHARM_ME_TOL 1e-8

/** @brief Default maximum Migdal-Eliashberg fixed-point iterations. */
#define GDFT_ANHARM_ME_MAX_ITER 256

/** @brief Default Migdal-Eliashberg linear mixing factor. */
#define GDFT_ANHARM_ME_MIX 0.5

/** @brief Default low-frequency acoustic cutoff in Hartree. */
#define GDFT_ANHARM_FREQ_CUT 1e-6

/** @brief Default ASR projection convergence tolerance. */
#define GDFT_ANHARM_ASR_TOL 1e-12

/** @brief Default maximum iterative ASR projection passes. */
#define GDFT_ANHARM_ASR_MAX_ITER 64

/** @brief Default deterministic xoshiro256** PRNG seed. */
#define GDFT_ANHARM_SEED 42ULL

/** @brief Default exponential argument clamp for Bose-Einstein and Gaussian smearing. */
#define GDFT_ANHARM_EXP_CLAMP 512.0

/** @brief Default initial superconducting gap guess in Hartree for Migdal-Eliashberg. */
#define GDFT_ANHARM_DELTA_INIT 1e-3

/** @brief Default small-argument Taylor switch for mode heat capacity x = omega / (k_B T). */
#define GDFT_ANHARM_TAYLOR_CUT 1e-4

/** @brief Default relative frequency degeneracy cutoff in SSCHA Lambda tensor evaluation. */
#define GDFT_ANHARM_DEG_CUT 1e-10

/** @brief Default diagonal curvature floor in Ha/bohr^2 for SSCHA centroid preconditioner. */
#define GDFT_ANHARM_DIAG_FLOOR 1e-6

/** @brief Smearing kernel for delta-function energy conservation. */
typedef enum {
    GDFT_ANHARM_SMEAR_LORENTZ = 0, /**< Lorentzian delta_sigma(x) = (sigma/pi)/(x^2 + sigma^2). */
    GDFT_ANHARM_SMEAR_GAUSS = 1    /**< Gaussian delta_sigma(x) = exp(-x^2/(2*sigma^2))/(sigma*sqrt(2*pi)). */
} gdft_anharm_smear_kind;

/**
 * @brief Configurable tolerances and solver limits for anharmonic, SSCHA, and EPW kernels.
 *
 * Initialize with gdft_anharm_cfg_init() before overriding individual fields.
 */
typedef struct {
    double temp_k;          /**< Temperature in Kelvin (default 300.0). */
    double smear;           /**< Energy conservation smearing width in Hartree (default 1e-3). */
    int smear_kind;         /**< Smearing kernel (gdft_anharm_smear_kind, default GDFT_ANHARM_SMEAR_GAUSS). */
    int sscha_samples;      /**< Number of SSCHA stochastic configurations (default 256). */
    int sscha_max_iter;     /**< Maximum SSCHA self-consistent iterations (default 64). */
    double sscha_tol;       /**< SSCHA frequency convergence tolerance in Hartree (default 1e-6). */
    double sscha_step;      /**< SSCHA force-constant update step size (default 0.25). */
    double mu_star;         /**< Coulomb pseudopotential mu* (default 0.1). */
    int n_matsubara;        /**< Number of positive Matsubara frequencies (default 64). */
    double me_tol;          /**< Migdal-Eliashberg gap convergence tolerance in Hartree (default 1e-8). */
    int me_max_iter;        /**< Maximum Migdal-Eliashberg iterations (default 256). */
    double me_mix;          /**< Migdal-Eliashberg linear mixing parameter (default 0.5). */
    double freq_cut;        /**< Low-frequency acoustic cutoff in Hartree (default 1e-6). */
    double asr_tol;         /**< ASR iterative projection tolerance (default 1e-12). */
    int asr_max_iter;       /**< Maximum iterative ASR passes when symmetrized (default 64). */
    uint64_t seed;          /**< Deterministic xoshiro256** PRNG seed (default 42). */
    int nthreads;           /**< OpenMP thread count (<= 0 uses 1; default 1). */
    double exp_clamp;       /**< Exponential argument clamp for Bose/Gaussian kernels (default 512.0). */
    double delta_init;      /**< Default initial Migdal-Eliashberg gap guess in Hartree (default 1e-3). */
    double taylor_cut;      /**< Small-argument Taylor cutoff for mode heat capacity (default 1e-4). */
    double deg_cut;         /**< Relative frequency degeneracy cutoff in SSCHA Lambda (default 1e-10). */
    double diag_floor;      /**< Diagonal curvature floor for SSCHA centroid step (default 1e-6). */
} gdft_anharm_cfg;

/**
 * @brief Callback evaluating potential energy and Cartesian forces at a configuration.
 *
 * @param n_dof      Number of Cartesian degrees of freedom.
 * @param pos        Atomic coordinates, length n_dof (bohr).
 * @param energy_out Output potential energy in Hartree.
 * @param force_out  Output forces -dV/dR, length n_dof (Hartree/bohr).
 * @param ctx        Opaque caller context pointer.
 * @return GDFT_OK (0) on success or non-zero error code.
 */
typedef int (*gdft_anharm_force_fn)(int n_dof, const double *pos, double *energy_out,
    double *force_out, void *ctx);

/**
 * @brief Initialize a gdft_anharm_cfg struct with standard default tolerances and limits.
 *
 * @param cfg Configuration struct to populate.
 */
void gdft_anharm_cfg_init(gdft_anharm_cfg *cfg);

/**
 * @brief Project sparse 3rd-order force constants onto the translational Acoustic Sum Rule subspace.
 *
 * Enforces sum_k Phi^(3)_{abc}(i, j, k) = 0 for every (i, j) pair in O(nnz) time and memory.
 * When sym != 0, applies alternating projections across (i,j)->k, (i,k)->j, and (j,k)->i followed
 * by a final k-projection.
 *
 * @param nnz      Number of sparse FC3 triplets (nnz >= 1).
 * @param idx_i    First atom index per triplet, length nnz.
 * @param idx_j    Second atom index per triplet, length nnz.
 * @param idx_k    Third atom index per triplet, length nnz.
 * @param val_in   Input FC3 tensors, shape (nnz, 27) in [a*9 + b*3 + c] layout (Ha/bohr^3).
 * @param sym      Non-zero to apply iterative symmetric ASR across all three atom indices.
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param val_out  Output ASR-projected FC3 tensors, shape (nnz, 27) (may alias val_in).
 * @param max_res  Optional output receiving maximum residual |sum_k Phi^(3)| (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_fc3_asr(int64_t nnz, const int32_t *idx_i, const int32_t *idx_j,
    const int32_t *idx_k, const double *val_in, int sym, const gdft_anharm_cfg *cfg,
    double *val_out, double *max_res);

/**
 * @brief Project sparse 4th-order force constants onto the translational Acoustic Sum Rule subspace.
 *
 * Enforces sum_l Phi^(4)_{abcd}(i, j, k, l) = 0 for every (i, j, k) triple in O(nnz) time and memory.
 *
 * @param nnz      Number of sparse FC4 quadruplets (nnz >= 1).
 * @param idx_i    First atom index per quadruplet, length nnz.
 * @param idx_j    Second atom index per quadruplet, length nnz.
 * @param idx_k    Third atom index per quadruplet, length nnz.
 * @param idx_l    Fourth atom index per quadruplet, length nnz.
 * @param val_in   Input FC4 tensors, shape (nnz, 81) (Ha/bohr^4).
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param val_out  Output ASR-projected FC4 tensors, shape (nnz, 81) (may alias val_in).
 * @param max_res  Optional output receiving maximum residual |sum_l Phi^(4)| (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_fc4_asr(int64_t nnz, const int32_t *idx_i, const int32_t *idx_j,
    const int32_t *idx_k, const int32_t *idx_l, const double *val_in,
    const gdft_anharm_cfg *cfg, double *val_out, double *max_res);

/**
 * @brief Compute mode Gruneisen parameters gamma_{q,nu} from sparse 3rd-order force constants.
 *
 * Evaluates gamma_{q,nu} = -(1 / (6 * omega^2)) sum_{e} [e*_{i,a}(q,nu) e_{j,b}(q,nu) / sqrt(M_i M_j)]
 * * Phi^(3)_{abc}(e) * exp(i * q . r_j(e)) * r_k(e)_c in O(n_q * n_mode * nnz) operations.
 *
 * @param n_atom   Number of primitive-cell atoms (n_atom >= 1).
 * @param masses   Atomic masses in electron masses m_e, length n_atom (all > 0).
 * @param nnz      Number of sparse FC3 triplets (nnz >= 1).
 * @param idx_i    Primitive atom index i (0 <= idx_i < n_atom), length nnz.
 * @param idx_j    Primitive atom index j (0 <= idx_j < n_atom), length nnz.
 * @param r_j      Relative displacement vector R_j - R_i in bohr, shape (nnz, 3).
 * @param r_k      Relative displacement vector r_k - r_i in bohr, shape (nnz, 3).
 * @param fc3      Sparse FC3 tensors, shape (nnz, 27) (Ha/bohr^3).
 * @param n_q      Number of q-points (n_q >= 1).
 * @param qpts     Cartesian q-points in inverse bohr, shape (n_q, 3).
 * @param omega    Phonon frequencies in Hartree, shape (n_q, 3*n_atom).
 * @param evec     Complex phonon eigenvectors, shape (n_q, 3*n_atom, 3*n_atom) interleaved [re, im].
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param gamma    Output mode Gruneisen parameters, shape (n_q, 3*n_atom).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_gruneisen(int n_atom, const double *masses, int64_t nnz, const int32_t *idx_i,
    const int32_t *idx_j, const double *r_j, const double *r_k, const double *fc3, int n_q,
    const double *qpts, const double *omega, const double *evec, const gdft_anharm_cfg *cfg,
    double *gamma);

/**
 * @brief Compute 3-phonon scattering linewidths Gamma_{q,nu}(T) from sparse FC3 tensors.
 *
 * Evaluates the half-width at half-maximum Gamma_{q,nu}(T) in Hartree including decay and
 * coalescence channels with Bose-Einstein occupations and Gaussian or Lorentzian smearing.
 * Phonon lifetime is tau_{q,nu} = 1 / (2 * Gamma_{q,nu}) in atomic time units.
 *
 * @param n_atom   Number of primitive-cell atoms (n_atom >= 1).
 * @param masses   Atomic masses in electron masses m_e, length n_atom (all > 0).
 * @param nnz      Number of sparse FC3 triplets (nnz >= 1).
 * @param idx_i    Primitive atom index i, length nnz.
 * @param idx_j    Primitive atom index j, length nnz.
 * @param idx_k    Primitive atom index k, length nnz.
 * @param r_j      Relative lattice/position vector R_j - R_i in bohr, shape (nnz, 3).
 * @param r_k      Relative lattice/position vector R_k - R_i in bohr, shape (nnz, 3).
 * @param fc3      Sparse FC3 tensors, shape (nnz, 27) (Ha/bohr^3).
 * @param n_q      Number of commensurate q-points (n_q >= 1).
 * @param qpts     Cartesian q-points in inverse bohr, shape (n_q, 3).
 * @param q_sub    Index table for q'' = (q - q') mod G, shape (n_q, n_q), entries in [0, n_q).
 * @param q_add    Index table for q'' = (q + q') mod G, shape (n_q, n_q), entries in [0, n_q).
 * @param omega    Phonon frequencies in Hartree, shape (n_q, 3*n_atom).
 * @param evec     Complex phonon eigenvectors, shape (n_q, 3*n_atom, 3*n_atom) interleaved [re, im].
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param gamma_lw Output 3-phonon linewidths Gamma_{q,nu}(T) in Hartree, shape (n_q, 3*n_atom).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_linewidth(int n_atom, const double *masses, int64_t nnz, const int32_t *idx_i,
    const int32_t *idx_j, const int32_t *idx_k, const double *r_j, const double *r_k,
    const double *fc3, int n_q, const double *qpts, const int32_t *q_sub, const int32_t *q_add,
    const double *omega, const double *evec, const gdft_anharm_cfg *cfg, double *gamma_lw);

/**
 * @brief Compute Relaxation-Time Approximation (RTA) lattice thermal conductivity tensor kappa_L(T).
 *
 * Evaluates kappa_L^{ab}(T) = (1 / (N_q * Omega)) sum_{q,nu} C_{q,nu}(T) v_{q,nu,a} v_{q,nu,b} tau_{q,nu}
 * in atomic units where tau_{q,nu} = 1 / (2 * Gamma_{q,nu}).
 *
 * @param n_q      Number of q-points (n_q >= 1).
 * @param n_mode   Number of phonon modes per q-point (n_mode >= 1).
 * @param cell_vol Primitive cell volume Omega in bohr^3 (cell_vol > 0).
 * @param omega    Phonon frequencies in Hartree, shape (n_q, n_mode).
 * @param vel      Phonon group velocities in atomic units (bohr * Ha / hbar), shape (n_q, n_mode, 3).
 * @param gamma_lw Phonon linewidths Gamma_{q,nu}(T) in Hartree, shape (n_q, n_mode).
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param kappa    Output symmetric 3x3 thermal conductivity tensor in atomic units, length 9.
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_kappa_rta(int n_q, int n_mode, double cell_vol, const double *omega,
    const double *vel, const double *gamma_lw, const gdft_anharm_cfg *cfg, double *kappa);

/**
 * @brief Generate deterministic antithetic Gaussian SSCHA displacement ensemble.
 *
 * Diagonalizes the mass-weighted auxiliary dynamical matrix D = M^{-1/2} Phi_aux M^{-1/2} via
 * gdft_eigh_cols() and samples displacements u_s = M^{-1/2} sum_mu e_mu a_mu z_{s,mu} with
 * quantum-thermal widths a_mu^2 = (1 / (2*omega_mu)) * (1 + 2 * n_B(omega_mu, T)) using
 * xoshiro256** and Box-Muller paired antithetic variates.
 *
 * @param blas       Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_dof      Number of degrees of freedom (n_dof >= 1).
 * @param masses     Masses per degree of freedom in m_e, length n_dof (all > 0).
 * @param centroid   Centroid coordinates R in bohr, length n_dof.
 * @param phi_aux    Symmetric auxiliary force-constant matrix, shape (n_dof, n_dof) (Ha/bohr^2).
 * @param n_samples  Number of configurations to generate (n_samples >= 2, rounded down if odd for pairing).
 * @param cfg        Optional configuration (NULL uses defaults).
 * @param omega_out  Output auxiliary frequencies omega_mu in Hartree, length n_dof.
 * @param disp_out   Output displacements u_s in bohr, shape (n_samples, n_dof).
 * @param pos_out    Optional output absolute positions R + u_s in bohr, shape (n_samples, n_dof) (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_sscha_sample(const gdft_blas *blas, int n_dof, const double *masses,
    const double *centroid, const double *phi_aux, int n_samples, const gdft_anharm_cfg *cfg,
    double *omega_out, double *disp_out, double *pos_out);

/**
 * @brief Evaluate SSCHA variational free energy and analytical stochastic gradients.
 *
 * Computes the variational free energy F = F_harm + <V - V_aux>, centroid gradient
 * dF/dR = -<f>, exact force-constant gradient dF/dPhi_aux, and preconditioned force-constant
 * update dPhi = -0.5 * (<(Upsilon u) df^T> + <df (Upsilon u)^T>).
 *
 * @param blas          Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_dof         Number of degrees of freedom (n_dof >= 1).
 * @param masses        Masses per degree of freedom in m_e, length n_dof (all > 0).
 * @param phi_aux       Symmetric auxiliary force-constant matrix, shape (n_dof, n_dof).
 * @param n_samples     Number of ensemble configurations (n_samples >= 1).
 * @param disp          Ensemble displacements u_s in bohr, shape (n_samples, n_dof).
 * @param energies      True potential energies V(R + u_s) in Hartree, length n_samples.
 * @param forces        True forces f_s = -dV/dR in Ha/bohr, shape (n_samples, n_dof).
 * @param cfg           Optional configuration (NULL uses defaults).
 * @param free_energy   Output SSCHA variational free energy F in Hartree.
 * @param grad_centroid Optional output dF/dR, length n_dof (may be NULL).
 * @param grad_phi      Optional output exact dF/dPhi_aux, shape (n_dof, n_dof) (may be NULL).
 * @param dphi_out      Optional output preconditioned force-constant update dPhi, shape (n_dof, n_dof) (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_sscha_eval(const gdft_blas *blas, int n_dof, const double *masses,
    const double *phi_aux, int n_samples, const double *disp, const double *energies,
    const double *forces, const gdft_anharm_cfg *cfg, double *free_energy,
    double *grad_centroid, double *grad_phi, double *dphi_out);

/**
 * @brief Run self-consistent SSCHA optimization to obtain renormalized anharmonic frequencies.
 *
 * Iteratively samples configurations, evaluates potential energies and forces via force_fn,
 * and updates centroids and auxiliary force constants until convergence within cfg->sscha_tol.
 *
 * @param blas           Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n_dof          Number of degrees of freedom (n_dof >= 1).
 * @param masses         Masses per degree of freedom in m_e, length n_dof (all > 0).
 * @param centroid_io    In/out centroid coordinates in bohr, length n_dof.
 * @param phi_io         In/out symmetric auxiliary force-constant matrix, shape (n_dof, n_dof).
 * @param fix_centroid   Non-zero to hold centroids fixed while optimizing Phi_aux only.
 * @param force_fn       Callback evaluating energy and forces at each sample configuration.
 * @param force_ctx      Opaque context pointer passed to force_fn.
 * @param cfg            Optional configuration (NULL uses defaults).
 * @param omega_out      Output converged renormalized frequencies in Hartree, length n_dof.
 * @param free_energy    Output converged SSCHA free energy in Hartree.
 * @param iters_out      Optional output receiving iterations performed (may be NULL).
 * @param converged_out  Optional output receiving 1 if converged else 0 (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_sscha_solve(const gdft_blas *blas, int n_dof, const double *masses,
    double *centroid_io, double *phi_io, int fix_centroid, gdft_anharm_force_fn force_fn,
    void *force_ctx, const gdft_anharm_cfg *cfg, double *omega_out, double *free_energy,
    int *iters_out, int *converged_out);

/**
 * @brief Perform sparse O(nnz) double-Fourier Wannier interpolation of electron-phonon matrix elements.
 *
 * Evaluates g^(W)_{mnp}(k, q) = sum_e exp(i * 2*pi * (k . R_e + q . R_p)) * g_{mnp}(R_e, R_p)
 * and optionally rotates to the Bloch electron and phonon eigenmode basis via
 * g_{mn,nu}(k, q) = sum_{m'n'p} U^H_{m,m'}(k+q) g^(W)_{m'n'p}(k, q) U_{n',n}(k) e_{p,nu}(q).
 *
 * @param n_w      Number of Wannier / electronic bands (n_w >= 1).
 * @param n_p      Number of phonon modes (n_p >= 1).
 * @param nnz      Number of sparse real-space EPW entries (nnz >= 1).
 * @param re_vec   Electronic lattice vectors R_e (fractional), shape (nnz, 3).
 * @param rp_vec   Phonon lattice vectors R_p (fractional), shape (nnz, 3).
 * @param idx_m    Left Wannier index m (0 <= idx_m < n_w), length nnz.
 * @param idx_n    Right Wannier index n (0 <= idx_n < n_w), length nnz.
 * @param idx_p    Phonon index p (0 <= idx_p < n_p), length nnz.
 * @param g_r      Complex real-space coupling g(R_e, R_p), shape (nnz) interleaved [re, im].
 * @param n_kq     Number of (k, q) pairs to interpolate (n_kq >= 1).
 * @param kpts     Fractional k-points, shape (n_kq, 3).
 * @param qpts     Fractional q-points, shape (n_kq, 3).
 * @param u_k      Optional unitary rotation U(k), shape (n_kq, n_w, n_w) complex (NULL implies I).
 * @param u_kq     Optional unitary rotation U(k+q), shape (n_kq, n_w, n_w) complex (NULL implies I).
 * @param u_q      Optional phonon eigenvector matrix e(q), shape (n_kq, n_p, n_p) complex (NULL implies I).
 * @param cfg      Optional configuration (NULL uses defaults).
 * @param g_out    Output interpolated g_{mn,nu}(k, q), shape (n_kq, n_w, n_w, n_p) interleaved [re, im].
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_epw_interp(int n_w, int n_p, int64_t nnz, const double *re_vec,
    const double *rp_vec, const int32_t *idx_m, const int32_t *idx_n, const int32_t *idx_p,
    const double *g_r, int n_kq, const double *kpts, const double *qpts, const double *u_k,
    const double *u_kq, const double *u_q, const gdft_anharm_cfg *cfg, double *g_out);

/**
 * @brief Compute isotropic Eliashberg spectral function alpha^2 F(omega) from interpolated g_{mn,nu}(k,q).
 *
 * Evaluates alpha^2 F(omega) = (1 / (2 * N(E_F))) sum_{kq,m,n,nu} w_{kq} |g_{mn,nu}(k,q)|^2
 * * delta_el(e_{n,k} - E_F) * delta_el(e_{m,k+q} - E_F) * delta_ph(omega - omega_{q,nu}).
 *
 * @param n_kq     Number of (k, q) pairs (n_kq >= 1).
 * @param n_b      Number of electronic bands (n_b >= 1).
 * @param n_p      Number of phonon modes (n_p >= 1).
 * @param weights  Joint (k, q) integration weights w_{kq}, length n_kq (NULL implies 1/n_kq).
 * @param eig_k    Electronic eigenvalues e_{n,k} in Hartree, shape (n_kq, n_b).
 * @param eig_kq   Electronic eigenvalues e_{m,k+q} in Hartree, shape (n_kq, n_b).
 * @param omega_q  Phonon frequencies omega_{q,nu} in Hartree, shape (n_kq, n_p).
 * @param g_kq     Complex electron-phonon couplings g_{mn,nu}(k,q), shape (n_kq, n_b, n_b, n_p) interleaved.
 * @param e_fermi  Fermi energy E_F in Hartree.
 * @param dos_ef   Electronic DOS at Fermi level per spin N(E_F) in 1/Hartree (dos_ef > 0).
 * @param smear_el Electronic Fermi-surface smearing in Hartree (> 0; <= 0 uses cfg->smear).
 * @param n_w      Number of frequency grid points (n_w >= 2).
 * @param w_grid   Frequency grid omega in Hartree, length n_w (strictly increasing).
 * @param cfg      Optional configuration (NULL uses defaults; cfg->smear is phonon smearing).
 * @param a2f_out  Output Eliashberg spectral function alpha^2 F(omega), length n_w.
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_a2f(int n_kq, int n_b, int n_p, const double *weights, const double *eig_k,
    const double *eig_kq, const double *omega_q, const double *g_kq, double e_fermi,
    double dos_ef, double smear_el, int n_w, const double *w_grid, const gdft_anharm_cfg *cfg,
    double *a2f_out);

/**
 * @brief Compute coupling constant lambda, omega_log, omega_2, and McMillan / Allen-Dynes T_c.
 *
 * Integrates alpha^2 F(omega) over w_grid via trapezoidal quadrature and evaluates both
 * McMillan and strong-coupling Allen-Dynes superconducting critical temperatures in Kelvin.
 *
 * @param n_w          Number of frequency grid points (n_w >= 2).
 * @param w_grid       Frequency grid omega in Hartree, length n_w.
 * @param a2f          Eliashberg spectral function alpha^2 F(omega), length n_w.
 * @param cfg          Optional configuration (NULL uses defaults; uses cfg->mu_star, cfg->freq_cut).
 * @param lambda_out   Output total electron-phonon coupling constant lambda.
 * @param w_log_out    Output logarithmic average frequency omega_log in Hartree.
 * @param w_2_out      Optional output RMS phonon frequency omega_2 in Hartree (may be NULL).
 * @param tc_mcm_k_out Optional output McMillan T_c in Kelvin (may be NULL).
 * @param tc_ad_k_out  Output Allen-Dynes T_c in Kelvin.
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_tc_ad(int n_w, const double *w_grid, const double *a2f, const gdft_anharm_cfg *cfg,
    double *lambda_out, double *w_log_out, double *w_2_out, double *tc_mcm_k_out,
    double *tc_ad_k_out);

/**
 * @brief Solve isotropic Matsubara Migdal-Eliashberg equations for Z(i*omega_n) and Delta(i*omega_n).
 *
 * Solves the coupled nonlinear isotropic Matsubara equations on positive fermionic Matsubara
 * frequencies omega_n = (2n + 1) * pi * k_B * T for n = 0 .. cfg->n_matsubara - 1.
 *
 * @param n_w           Number of spectral frequency grid points (n_w >= 2).
 * @param w_grid        Frequency grid omega in Hartree, length n_w.
 * @param a2f           Eliashberg spectral function alpha^2 F(omega), length n_w.
 * @param delta_init    Initial gap seed in Hartree (> 0; <= 0 uses 1e-3 Ha).
 * @param cfg           Optional configuration (NULL uses defaults).
 * @param omega_n_out   Optional output Matsubara frequencies omega_n in Hartree, length n_matsubara.
 * @param z_out         Output mass renormalization function Z(i*omega_n), length n_matsubara.
 * @param delta_out     Output superconducting gap function Delta(i*omega_n) in Hartree, length n_matsubara.
 * @param iters_out     Optional output receiving iterations performed (may be NULL).
 * @param converged_out Optional output receiving 1 if converged else 0 (may be NULL).
 * @return GDFT_OK on success or error code.
 */
int gdft_anharm_eliashberg(int n_w, const double *w_grid, const double *a2f, double delta_init,
    const gdft_anharm_cfg *cfg, double *omega_n_out, double *z_out, double *delta_out,
    int *iters_out, int *converged_out);

#ifdef __cplusplus
}
#endif
