/**
 * @file gdft_sapt.h
 * @brief Native C11 float64 density-fitted SAPT0, SAPT2+(3), and F-SAPT0 kernels.
 */
#pragma once
#include "gdft_blas.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Perturbation order selector for closed-shell density-fitted SAPT. */
typedef enum {
    GDFT_SAPT0 = 0,   /**< Zeroth-order intramonomer SAPT0 (with optional delta_HF). */
    GDFT_SAPT2P3 = 1  /**< SAPT2+(3) including intramonomer MP2 and third-order dispersion terms. */
} gdft_sapt_level;

/** @brief Tunable solver configuration for SAPT0, SAPT2+(3), and F-SAPT0. */
typedef struct {
    double cphf_tol;      /**< CPHF Krylov relative residual tolerance (default 1e-10). */
    double cphf_res_slop; /**< CPHF Krylov acceptance multiplier (default 10.0). */
    double cphf_diag_flr; /**< CPHF diagonal preconditioner floor in Ha (default 1e-12). */
    double cphf_dir_flr;  /**< CPHF Krylov candidate direction drop cutoff (default 1e-14). */
    double cphf_rank_flr; /**< CPHF Krylov Gram rank cutoff (default 1e-12). */
    double denom_flr;     /**< Orbital-energy denominator safety floor in Ha (default 1e-12). */
    int cphf_max_iter;    /**< Maximum CPHF Krylov iterations (default 64). */
    int cphf_subspace;    /**< Maximum CPHF Krylov subspace dimension (default 32). */
    int freeze_core;      /**< Non-zero freezes core occupied orbitals in correlated terms (default 1). */
    int level;            /**< Perturbation level: GDFT_SAPT0 or GDFT_SAPT2P3 (default GDFT_SAPT0). */
    int use_delta_hf;     /**< Non-zero includes delta E^(2)_HF in total induction (default 1). */
    int exch_s2;          /**< 0: exact non-S^2 E^(10)_exch; 1: S^2 approximation (default 0). */
    int nthreads;         /**< OpenMP thread count; 0 uses runtime default. */
} gdft_sapt_cfg;

/** @brief Input integrals, orbitals, and DF factors for closed-shell SAPT (DCBS or MCBS). */
typedef struct {
    int64_t nao;         /**< Dimer atomic-orbital basis dimension. */
    int64_t nfit;        /**< Auxiliary density-fitting basis dimension. */
    int64_t oa;          /**< Number of occupied spatial orbitals on monomer A. */
    int64_t va;          /**< Number of virtual spatial orbitals on monomer A. */
    int64_t ncore_a;     /**< Number of frozen-core occupied orbitals on monomer A. */
    int64_t ob;          /**< Number of occupied spatial orbitals on monomer B. */
    int64_t vb;          /**< Number of virtual spatial orbitals on monomer B. */
    int64_t ncore_b;     /**< Number of frozen-core occupied orbitals on monomer B. */
    const double *ca_o;  /**< Occupied MO coefficients of monomer A, row-major (nao, oa). */
    const double *ca_v;  /**< Virtual MO coefficients of monomer A, row-major (nao, va). */
    const double *ea_o;  /**< Occupied orbital energies of monomer A in Ha (oa,). */
    const double *ea_v;  /**< Virtual orbital energies of monomer A in Ha (va,). */
    const double *cb_o;  /**< Occupied MO coefficients of monomer B, row-major (nao, ob). */
    const double *cb_v;  /**< Virtual MO coefficients of monomer B, row-major (nao, vb). */
    const double *eb_o;  /**< Occupied orbital energies of monomer B in Ha (ob,). */
    const double *eb_v;  /**< Virtual orbital energies of monomer B in Ha (vb,). */
    const double *ovlp;  /**< Dimer AO overlap matrix S, row-major (nao, nao). */
    const double *va_nuc;/**< Nuclear attraction AO matrix of monomer A nuclei, row-major (nao, nao). */
    const double *vb_nuc;/**< Nuclear attraction AO matrix of monomer B nuclei, row-major (nao, nao). */
    const double *df_b;  /**< Symmetric 3-center DF factors B^Q_{mu,nu}, row-major (nfit, nao, nao). */
    double enuc_ab;      /**< Intermolecular nuclear-nuclear repulsion energy in Ha. */
    double e_hf_int;     /**< Counterpoise-matched HF interaction energy E_AB - E_A - E_B in Ha. */
} gdft_sapt_in;

/** @brief Energy decomposition outputs from SAPT0 or SAPT2+(3), all in Hartree. */
typedef struct {
    double e10_elst;      /**< First-order electrostatics E^(10)_elst (Ha). */
    double e10_exch;      /**< Exact non-S^2 first-order exchange E^(10)_exch (Ha). */
    double e10_exch_s2;   /**< S^2 first-order exchange E^(10)_exch(S^2) (Ha). */
    double e20_ind;       /**< Uncoupled second-order induction E^(20)_ind (Ha). */
    double e20_ind_r;     /**< Coupled CPHF second-order induction E^(20)_ind,r (Ha). */
    double e20_exch_ind_r;/**< Coupled second-order exchange-induction E^(20)_exch-ind,r (Ha). */
    double delta_hf;      /**< Higher-order HF induction residual delta E^(2)_HF (Ha). */
    double e20_disp;      /**< Second-order dispersion E^(20)_disp (Ha). */
    double e20_exch_disp; /**< Second-order exchange-dispersion E^(20)_exch-disp (Ha). */
    double e12_elst_r;    /**< Relaxed intramonomer MP2 electrostatics E^(12)_elst,r (Ha). */
    double e11_exch;      /**< First-order intramonomer exchange E^(11)_exch (Ha). */
    double e12_exch;      /**< Second-order intramonomer exchange E^(12)_exch (Ha). */
    double e22_ind;       /**< Intramonomer correlation induction E^(22)_ind (Ha). */
    double e22_exch_ind;  /**< Intramonomer correlation exchange-induction E^(22)_exch-ind (Ha). */
    double e21_disp;      /**< First-order intramonomer dispersion E^(21)_disp (Ha). */
    double e22_disp;      /**< Second-order intramonomer dispersion E^(22)_disp (Ha). */
    double e30_disp;      /**< Third-order intermolecular dispersion E^(30)_disp (Ha). */
    double e_hf_int;      /**< Input HF interaction energy E_AB - E_A - E_B (Ha). */
    double e_elst;        /**< Total electrostatic interaction energy (Ha). */
    double e_exch;        /**< Total exchange interaction energy (Ha). */
    double e_ind;         /**< Total induction interaction energy (Ha). */
    double e_disp;        /**< Total dispersion interaction energy (Ha). */
    double e_tot;         /**< Total SAPT interaction energy (Ha). */
    int cphf_iters_a;     /**< Krylov iterations taken by monomer A CPHF solve. */
    int cphf_iters_b;     /**< Krylov iterations taken by monomer B CPHF solve. */
} gdft_sapt_res;

/** @brief Input bundle for functional-group F-SAPT0 pairwise energy partition. */
typedef struct {
    const gdft_sapt_in *base; /**< Base SAPT dimer integrals, orbitals, and DF factors. */
    int64_t nfrag_a;          /**< Number of fragments on monomer A. */
    int64_t nfrag_b;          /**< Number of fragments on monomer B. */
    const double *wa;         /**< Normalized orbital-fragment weights on A, row-major (oa, nfrag_a). */
    const double *wb;         /**< Normalized orbital-fragment weights on B, row-major (ob, nfrag_b). */
    const double *va_frag;    /**< Per-fragment nuclear attraction AO matrices on A (nfrag_a, nao, nao). */
    const double *vb_frag;    /**< Per-fragment nuclear attraction AO matrices on B (nfrag_b, nao, nao). */
    const double *enuc_frag;  /**< Pairwise fragment nuclear repulsion matrix in Ha (nfrag_a, nfrag_b). */
} gdft_fsapt_in;

/** @brief Output matrices for F-SAPT0 pairwise energy decomposition, all in Hartree. */
typedef struct {
    gdft_sapt_res tot; /**< Full SAPT0 energy summary matching the sum of fragment matrices. */
    double *elst;      /**< Caller-allocated (nfrag_a, nfrag_b) electrostatic partition (Ha). */
    double *exch;      /**< Caller-allocated (nfrag_a, nfrag_b) exchange partition (Ha). */
    double *ind;       /**< Caller-allocated (nfrag_a, nfrag_b) induction partition (Ha). */
    double *disp;      /**< Caller-allocated (nfrag_a, nfrag_b) dispersion partition (Ha). */
    double *total;     /**< Caller-allocated (nfrag_a, nfrag_b) total SAPT0 partition (Ha). */
} gdft_fsapt_res;

/**
 * @brief Initialize a @c gdft_sapt_cfg structure with standard default tolerances and limits.
 * @param[out] cfg Configuration struct to initialize; ignored if NULL.
 */
void gdft_sapt_cfg_init(gdft_sapt_cfg *cfg);

/**
 * @brief Run closed-shell density-fitted SAPT0 or SAPT2+(3) energy decomposition.
 *
 * All arrays are row-major double precision in atomic units (Hartree and bohr).
 * Works identically for dimer-centered (DCBS) and zero-padded monomer-centered (MCBS) orbitals.
 *
 * @param[in]  bl  BLAS/LAPACK dispatch table (dgemm, dsyevd, dgesv).
 * @param[in]  in  Input monomer orbitals, 1e AO integrals, and 3-center DF factors.
 * @param[in]  cfg Solver configuration; NULL uses @c gdft_sapt_cfg_init defaults.
 * @param[out] out Output energy components and iteration counts.
 * @return 0 on success, or a negative status code on invalid arguments or solver failure.
 */
int gdft_sapt_run(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg, gdft_sapt_res *out);

/**
 * @brief Run functional-group F-SAPT0 pairwise fragment energy decomposition.
 *
 * Partitions total SAPT0 electrostatics, exchange, induction, and dispersion into
 * @c nfrag_a x @c nfrag_b matrices whose entries sum to the total SAPT0 components
 * to better than 1e-12 Ha.
 *
 * @param[in]  bl  BLAS/LAPACK dispatch table.
 * @param[in]  in  F-SAPT0 inputs including orbital weights and per-fragment nuclear potentials.
 * @param[in]  cfg Solver configuration; NULL uses @c gdft_sapt_cfg_init defaults.
 * @param[out] out Caller-allocated output matrices and total SAPT0 summary.
 * @return 0 on success, or a negative status code on invalid arguments or solver failure.
 */
int gdft_fsapt_run(const gdft_blas *bl, const gdft_fsapt_in *in, const gdft_sapt_cfg *cfg, gdft_fsapt_res *out);

/**
 * @brief Evaluate closed-shell RHF total energy on a given 3-center DF basis.
 *
 * Ensures exact Hamiltonian consistency between @c e_hf_int and SAPT0 energy components
 * when computing @f$ \delta E^{(2)}_{\text{HF}} @f$.
 *
 * @param[in] bl    BLAS dispatch table.
 * @param[in] nao   Atomic-orbital basis dimension.
 * @param[in] nfit  Auxiliary DF dimension.
 * @param[in] nocc  Number of doubly occupied spatial orbitals.
 * @param[in] c_o   Occupied MO coefficients, row-major (nao, nocc).
 * @param[in] hcore Core Hamiltonian AO matrix T + V_nuc, row-major (nao, nao).
 * @param[in] df_b  Symmetric 3-center DF factors, row-major (nfit, nao, nao).
 * @param[in] enuc  Nuclear-nuclear repulsion energy in Ha.
 * @return Closed-shell RHF total energy in Hartree.
 */
double gdft_sapt_rhf_energy(const gdft_blas *bl, int64_t nao, int64_t nfit, int64_t nocc,
    const double *c_o, const double *hcore, const double *df_b, double enuc);

#ifdef __cplusplus
}
#endif
