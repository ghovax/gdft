/**
 * @file gdft_almo.h
 * @brief Native C11 float64 ALMO-EDA (Khaliullin-Head-Gordon) and ETS-NOCV energy decomposition.
 */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default MI-SCF and fragment SCF gradient convergence tolerance (Hartree). */
#define GDFT_ALMO_SCF_TOL 1e-10

/** @brief Default maximum number of MI-SCF iterations. */
#define GDFT_ALMO_MAX_ITER 128

/** @brief Default Pulay DIIS subspace depth for MI-SCF. */
#define GDFT_ALMO_DIIS_SPACE 8

/** @brief Default virtual-orbital level shift for MI-SCF (Hartree). */
#define GDFT_ALMO_LEVEL_SHIFT 0.0

/** @brief Default minimum absolute NOCV eigenvalue reported in pair counts. */
#define GDFT_ALMO_NOCV_THRESH 1e-4

/** @brief Default Gauss-Legendre quadrature points on [0, 1] for transition-state Fock integration. */
#define GDFT_ALMO_TS_QUAD_PTS 4

/** @brief Default density-fitting exchange chunk size for ALMO Fock builds. */
#define GDFT_ALMO_DF_CHUNK 128

/** @brief Default metric eigenvalue threshold for symmetric orthogonalization and inversions. */
#define GDFT_ALMO_EIG_CUT 1e-12

/** @brief Default overlap eigenvalue threshold for projected virtual-orbital canonicalization. */
#define GDFT_ALMO_VIRT_CUT 1e-10

/** @brief Default minimum occupied-virtual orbital gap for COV charge-transfer pairs (Hartree). */
#define GDFT_ALMO_GAP_MIN 1e-6

/** @brief Default Tikhonov regularization for MI-SCF Pulay DIIS extrapolation. */
#define GDFT_ALMO_DIIS_REG 1e-12

/** @brief Default adaptive virtual-orbital level-shift increment on energy rise (Hartree). */
#define GDFT_ALMO_SHIFT_STEP 0.25

/** @brief Default maximum adaptive virtual-orbital level shift (Hartree). */
#define GDFT_ALMO_SHIFT_MAX 2.0

/** @brief Default initial Fock damping fraction when MI-SCF energy oscillates. */
#define GDFT_ALMO_DAMP_INIT 0.25

/** @brief Default incremental Fock damping step on consecutive energy rises. */
#define GDFT_ALMO_DAMP_STEP 0.125

/** @brief Default maximum Fock damping fraction for MI-SCF anti-oscillation. */
#define GDFT_ALMO_DAMP_MAX 0.75

/** @brief Default energy-rise tolerance triggering MI-SCF anti-oscillation safeguards (Hartree). */
#define GDFT_ALMO_OSC_DE_TOL 1e-10

/** @brief Default MI-SCF gradient norm below which adaptive level shift relaxes (Hartree). */
#define GDFT_ALMO_SHIFT_RELAX_GRAD 1e-3

/** @brief Default MI-SCF gradient norm below which Fock damping is cleared (Hartree). */
#define GDFT_ALMO_DAMP_RELAX_GRAD 1e-4

/** @brief Default XC density screening cutoff fallback when job->xc_dens_cut is unset. */
#define GDFT_ALMO_XC_DENS_CUT 1e-12

/** @brief Configuration parameters for ALMO-EDA and ETS-NOCV calculations. */
typedef struct {
    double scf_tol; /**< Convergence tolerance for MI-SCF and fragment SCF gradients (Hartree). */
    int max_iter; /**< Maximum MI-SCF iterations. */
    int diis_space; /**< Pulay DIIS history depth for MI-SCF (0 disables DIIS). */
    double level_shift; /**< Virtual-orbital level shift for MI-SCF (Hartree). */
    double nocv_thresh; /**< Minimum absolute NOCV eigenvalue threshold for reported pairs. */
    int ts_quad_pts; /**< Gauss-Legendre quadrature order on [0, 1] for ETS-NOCV Fock integration. */
    int df_chunk; /**< Density-fitting exchange chunk size for ALMO Fock builds. */
    double eig_cut; /**< Metric eigenvalue cutoff for symmetric orthogonalization and inversions. */
    double virt_cut; /**< Overlap eigenvalue cutoff for projected virtual-orbital canonicalization. */
    double gap_min; /**< Minimum occupied-virtual orbital gap for COV CT pairs (Hartree). */
    double diis_reg; /**< Tikhonov regularization for MI-SCF Pulay DIIS extrapolation. */
    double shift_step; /**< Adaptive level-shift increment on MI-SCF energy rises (Hartree). */
    double shift_max; /**< Maximum adaptive level shift for MI-SCF (Hartree). */
    double damp_init; /**< Initial Fock damping fraction on MI-SCF oscillation. */
    double damp_step; /**< Incremental Fock damping step on consecutive MI-SCF energy rises. */
    double damp_max; /**< Maximum Fock damping fraction for MI-SCF anti-oscillation. */
    double osc_de_tol; /**< Energy-rise tolerance triggering MI-SCF anti-oscillation (Hartree). */
    double shift_relax_grad; /**< MI-SCF gradient norm below which adaptive level shift relaxes (Hartree). */
    double damp_relax_grad; /**< MI-SCF gradient norm below which Fock damping is cleared (Hartree). */
    double xc_dens_cut; /**< XC density screening cutoff when job->xc_dens_cut is unset. */
    int nthreads; /**< OpenMP thread count (0 inherits job->nthreads). */
} gdft_almo_cfg;

/**
 * @brief Results and optional caller-allocated output buffers for ALMO-EDA and ETS-NOCV.
 *
 * All energy outputs are in Hartree and charges are in elementary charge units.
 * Any pointer field left NULL is skipped without allocation.
 */
typedef struct {
    double e_iso; /**< Sum of isolated fragment SCF energies (Hartree). */
    double e_frz_tot; /**< Total energy of the antisymmetrized frozen-orbital state (Hartree). */
    double e_mi_tot; /**< Total energy of the converged MI-SCF polarized state (Hartree). */
    double e_full; /**< Total energy of the full supersystem SCF state (Hartree). */
    double e_int; /**< Total interaction energy e_full - e_iso (Hartree). */
    double e_frz; /**< Frozen-orbital interaction energy e_frz_tot - e_iso (Hartree). */
    double e_pol; /**< Polarization energy e_mi_tot - e_frz_tot (Hartree). */
    double e_ct; /**< Total charge-transfer energy e_full - e_mi_tot (Hartree). */
    double e_ct_ho; /**< Higher-order charge-transfer residual e_ct - sum_{x != y} ct_mat[x, y] (Hartree). */
    double e_orb; /**< ETS-NOCV orbital interaction energy e_full - e_frz_tot (Hartree). */
    double e_orb_sum; /**< Sum of all ETS-NOCV pair interaction energies (Hartree). */
    double nocv_trace; /**< Trace check sum_k nu_k of NOCV eigenvalues (electrons). */
    int nfrag; /**< Number of molecular fragments. */
    int64_t nao; /**< Number of supersystem atomic orbitals. */
    int64_t nocc; /**< Number of supersystem doubly occupied orbitals. */
    int mi_iter; /**< Number of MI-SCF iterations performed. */
    int mi_converged; /**< Non-zero if MI-SCF converged within scf_tol. */
    double mi_grad; /**< Final MI-SCF projected orbital gradient norm (Hartree). */
    int n_nocv_pairs; /**< Number of complementary NOCV pairs with nu >= nocv_thresh. */
    double *frag_e; /**< Optional isolated fragment energies, length nfrag (Hartree). */
    double *ct_mat; /**< Optional directional COV CT energy matrix (nfrag, nfrag), row-major (Hartree). */
    double *ct_q; /**< Optional directional COV CT electron transfer matrix (nfrag, nfrag), row-major. */
    double *nocv_eig; /**< Optional ascending NOCV eigenvalues, length nao (electrons). */
    double *nocv_vec; /**< Optional column-wise NOCV AO eigenvectors (nao, nao), row-major. */
    double *nocv_pair_nu; /**< Optional descending positive NOCV pair eigenvalues, length nao / 2. */
    double *nocv_pair_de; /**< Optional ETS-NOCV pair energies matching nocv_pair_nu, length nao / 2 (Hartree). */
    double *dm_frz; /**< Optional spin-summed frozen AO density matrix (nao, nao), row-major. */
    double *dm_mi; /**< Optional spin-summed MI-SCF AO density matrix (nao, nao), row-major. */
    double *dm_full; /**< Optional spin-summed full SCF AO density matrix (nao, nao), row-major. */
} gdft_almo_res;

/**
 * @brief Initialize an ALMO-EDA and ETS-NOCV configuration struct with standard defaults.
 *
 * @param[out] cfg Configuration struct to populate.
 */
void gdft_almo_cfg_init(gdft_almo_cfg *cfg);

/**
 * @brief Solve the ETS-NOCV generalized eigenproblem and pair energy decomposition.
 *
 * Diagonalizes @f$ S^{1/2} \Delta P S^{1/2} @f$ where @f$ \Delta P = P_{\mathrm{full}} - P_{\mathrm{frz}} @f$,
 * pairs complementary eigenvalues @f$ (\nu_p, -\nu_p) @f$, and evaluates each pair energy
 * @f$ \Delta E_p = \nu_p (\psi_{+p}^T F^{\mathrm{TS}} \psi_{+p} - \psi_{-p}^T F^{\mathrm{TS}} \psi_{-p}) @f$.
 *
 * @param[in]  bl            BLAS and LAPACK dispatch table.
 * @param[in]  nao           Number of atomic orbitals.
 * @param[in]  ovlp          AO overlap matrix (nao, nao), row-major.
 * @param[in]  dm_frz        Spin-summed frozen AO density matrix (nao, nao), row-major.
 * @param[in]  dm_full       Spin-summed full SCF AO density matrix (nao, nao), row-major.
 * @param[in]  fock_ts       Transition-state AO Fock matrix (nao, nao), row-major.
 * @param[in]  nocv_thresh   Minimum positive eigenvalue counted in @p n_pairs_out.
 * @param[out] nocv_eig      Optional ascending NOCV eigenvalues, length nao.
 * @param[out] nocv_vec      Optional column-wise NOCV AO eigenvectors (nao, nao), row-major.
 * @param[out] pair_nu       Optional descending positive pair eigenvalues, length nao / 2.
 * @param[out] pair_de       Optional pair interaction energies (Hartree), length nao / 2.
 * @param[out] n_pairs_out   Optional count of pairs with @c nu >= @p nocv_thresh.
 * @param[out] e_orb_sum_out Optional total sum of all pair energies (Hartree).
 * @param[out] trace_out     Optional trace sum of all NOCV eigenvalues.
 * @return 0 on success, or non-zero error code on failure.
 */
int gdft_ets_nocv(const gdft_blas *bl, int64_t nao, const double *ovlp, const double *dm_frz,
    const double *dm_full, const double *fock_ts, double nocv_thresh, double *nocv_eig, double *nocv_vec,
    double *pair_nu, double *pair_de, int *n_pairs_out, double *e_orb_sum_out, double *trace_out);

/**
 * @brief Run full closed-shell ALMO-EDA, COV directional CT analysis, and ETS-NOCV in C11 float64.
 *
 * Performs isolated fragment SCF, antisymmetrized frozen-orbital evaluation, Stoll/Gianinetti
 * locally projected MI-SCF with DIIS and anti-oscillation safeguards, full supersystem SCF,
 * COV directional charge-transfer decomposition, and Gauss-Legendre ETS-NOCV analysis.
 *
 * @param[in]  job         Supersystem job specification (closed-shell RHF or RKS).
 * @param[in]  nfrag       Number of molecular fragments (>= 2).
 * @param[in]  frag_id     Fragment index per atom in @c [0, nfrag - 1], length @c job->natm.
 * @param[in]  frag_charge Net integer charge per fragment, length @p nfrag (NULL implies all zero).
 * @param[in]  cfg         Optional ALMO-EDA configuration (NULL uses gdft_almo_cfg_init() defaults).
 * @param[out] res         Result struct; scalar fields are populated and non-NULL array pointers are filled.
 * @return 0 on success, or non-zero error code on failure.
 */
int gdft_almo_run(const gdft_job *job, int nfrag, const int *frag_id, const int *frag_charge,
    const gdft_almo_cfg *cfg, gdft_almo_res *res);

#ifdef __cplusplus
}
#endif
