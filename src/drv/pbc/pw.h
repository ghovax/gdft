/* Native C11 float64 plane-wave / FFT Kohn-Sham DFT engine for periodic solids, metals, and slabs. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Exchange-correlation functional selector for plane-wave DFT. */
typedef enum {
    GDFT_PW_XC_NONE = 0, /* Hartree-only (zero XC; exact free-electron when natm == 0) */
    GDFT_PW_XC_LDA = 1,  /* Slater exchange + Perdew-Wang 92 LDA correlation */
    GDFT_PW_XC_PBE = 2   /* Perdew-Burke-Ernzerhof (PBE) GGA exchange-correlation */
} gdft_pw_xc;

/** Electronic occupation smearing scheme for metals and slabs. */
typedef enum {
    GDFT_PW_SMEAR_FD = 0,    /* Fermi-Dirac smearing */
    GDFT_PW_SMEAR_GAUSS = 1, /* Gaussian smearing */
    GDFT_PW_SMEAR_MP1 = 2    /* Methfessel-Paxton order-1 smearing */
} gdft_pw_smear;

/** Parsed UPF v2 or PAW-XML pseudopotential / PAW dataset in Hartree atomic units. */
typedef struct {
    char symbol[8];        /* Element symbol (e.g. "Si", "Al", "Cu") */
    int z;                 /* Atomic number inferred from element symbol */
    double z_valence;      /* Valence electron count */
    int l_max;             /* Maximum nonlocal angular momentum channel */
    int is_paw;            /* 1 if parsed from PAW-XML or PAW UPF, 0 otherwise */
    int is_ultrasoft;      /* 1 if ultrasoft pseudopotential, 0 for norm-conserving */
    int nmesh;             /* Number of radial mesh points */
    double *r;             /* Radial grid points in Bohr (length nmesh) */
    double *rab;           /* Radial integration weights dr/di in Bohr (length nmesh) */
    double *v_loc;         /* Local pseudopotential V_loc(r) in Hartree (length nmesh) */
    double *rho_atom;      /* Optional atomic radial density 4*pi*r^2*rho(r) (length nmesh, or NULL) */
    int nproj;             /* Number of radial Kleinman-Bylander beta projectors */
    int *proj_l;           /* Angular momentum l of each projector (length nproj) */
    int *proj_rcut_idx;    /* Radial cutoff point count (<= nmesh) per projector (length nproj) */
    double *beta;          /* Radial projectors r*beta_p(r) on mesh, row-major (nproj, nmesh) */
    double *dij;           /* Kleinman-Bylander coupling matrix D_ij in Hartree, row-major (nproj, nproj) */
} gdft_upf_t;

/**
 * @brief Tabulated reciprocal-space pseudopotential / PAW dataset in Hartree atomic units.
 *
 * Provides uniform-|q| tables for the local ionic potential, multi-channel
 * Kleinman-Bylander / PAW nonlocal projectors beta_{p,l}(q) with bare strength
 * matrix D_ij^0, and optional nonlinear core-correction (NLCC) partial core
 * charge density rho_core(q).
 */
typedef struct {
    double z_valence;         /**< Valence electron count Z_val */
    int nq_loc;               /**< Number of uniform q-grid points for v_loc_q (0 = fallback to GTH) */
    double dq_loc;            /**< Uniform q-grid spacing in Bohr^-1 for v_loc_q (q_k = k * dq_loc) */
    const double *v_loc_q;    /**< Short-range local potential V_loc^{sr}(q) in Ha*bohr^3 (length nq_loc) */
    double r_loc_lr;          /**< Optional Coulomb screening radius r_c in Bohr (<= 0 uses pure -4*pi*Z/q^2) */
    int nq_nl;                /**< Number of uniform q-grid points for nonlocal beta_q (0 = no nonlocal) */
    double dq_nl;             /**< Uniform q-grid spacing in Bohr^-1 for beta_q (q_k = k * dq_nl) */
    int nproj;                /**< Total number of radial nonlocal projectors */
    const int *proj_l;        /**< Angular momentum l of each projector (length nproj) */
    const double *dij0;       /**< Bare nonlocal strength matrix D_ij^0 in Hartree, row-major (nproj, nproj) */
    const double *beta_q;     /**< Reciprocal-space projectors beta_p(q) in Ha*bohr^(3/2), row-major (nproj, nq_nl) */
    int nq_core;              /**< Number of uniform q-grid points for NLCC rho_core_q (0 = no NLCC) */
    double dq_core;           /**< Uniform q-grid spacing in Bohr^-1 for rho_core_q */
    const double *rho_core_q; /**< Tabulated partial core charge density rho_core(q) (length nq_core, or NULL) */
} gdft_pw_tab_pp;

/** Configuration for a plane-wave Kohn-Sham DFT calculation. */
typedef struct {
    double lattice[9];     /* Row-major lattice vectors a0, a1, a2 in Bohr */
    int natm;              /* Number of atoms in the unit cell (0 for free-electron gas) */
    const int *z;          /* Atomic numbers (length natm); may be NULL if natm == 0 */
    const double *xyz;     /* Cartesian atomic coordinates in Bohr (length 3*natm) */
    const double *z_val;   /* Optional valence charges (length natm; NULL uses built-in GTH defaults) */
    const double *r_loc;   /* Optional GTH local radii in Bohr (length natm; NULL uses defaults) */
    const double *c_loc;   /* Optional GTH local coefficients (length 4*natm; NULL uses defaults) */
    double ecut;           /* Plane-wave kinetic energy cutoff in Hartree (default 10.0) */
    int nfft[3];           /* FFT grid dimensions; 0 selects automatic power-of-2 grid from ecut */
    int nk[3];             /* Monkhorst-Pack / Gamma-centered k-point mesh (default {1,1,1}) */
    const double *kpts_frac; /* Optional explicit fractional k-points (length 3*nk_explicit) */
    const double *kpts_wgt;  /* Optional explicit k-point weights summing to 1 (length nk_explicit) */
    int nk_explicit;       /* Number of explicit k-points (0 uses nk[3] uniform mesh) */
    int nbands;            /* Number of bands per k-point (0 auto-selects ceil(nelec/2) + 4) */
    double nelec;          /* Total electrons per unit cell (<= 0 uses sum of valence charges) */
    int xc;                /* gdft_pw_xc functional enum */
    int smear;             /* gdft_pw_smear smearing enum */
    double sigma;          /* Smearing width in Hartree (0 uses cold-limit 1e-4 Ha) */
    int max_iter;          /* Maximum SCF iterations (default 64) */
    double tol_e;          /* SCF total free-energy convergence tolerance in Hartree (default 1e-10) */
    double tol_rho;        /* SCF density residual tolerance (default 1e-8) */
    double mix_beta;       /* Kerker-Pulay mixing step (default 0.5) */
    double kerker_q0;      /* Kerker screening wavevector q0 in Bohr^-1 (default 0.8) */
    int diis_dim;          /* Pulay/DIIS history depth (default 8) */
    int calc_force;        /* 1 = compute analytic Hellmann-Feynman nuclear forces */
    int calc_stress;       /* 1 = compute analytic 3x3 cell Cauchy stress tensor */
    int nthreads;          /* OpenMP thread count (<= 0 uses 1) */
    const gdft_upf_t *const *upf; /* Optional per-atom UPF/PAW pseudopotentials (length natm; NULL uses GTH) */
    int use_sym;           /* 1 = enable space-group + time-reversal IBZ k-point reduction */
    int use_tetra;         /* 1 = use Bloechl linear tetrahedron integration for occupations/Fermi level */
    int n_dos;             /* Number of DOS energy grid points to compute (0 = skip DOS) */
    double dos_emin;       /* Minimum energy for DOS grid in Hartree */
    double dos_emax;       /* Maximum energy for DOS grid in Hartree */
    const gdft_pw_tab_pp *const *tab_pp; /**< Optional per-atom tabulated POTCAR/PAW potentials (length natm; NULL uses UPF/GTH) */
} gdft_pw_cfg;

/** Result container owned by the caller and released via gdft_pw_res_free. */
typedef struct {
    int converged;         /* 1 if SCF converged within tolerances */
    int iters;             /* Number of SCF iterations performed */
    int nfft[3];           /* Real-space FFT grid dimensions used */
    int nk;                /* Number of k-points evaluated (IBZ count if use_sym == 1) */
    int nbands;            /* Number of bands computed per k-point */
    int natm;              /* Number of atoms */
    double volume;         /* Unit cell volume in Bohr^3 */
    double nelec_calc;     /* Integrated electron count from occupations */
    double e_kin;          /* Electronic kinetic energy (Ha) */
    double e_hartree;      /* Hartree electrostatic energy (Ha) */
    double e_xc;           /* Exchange-correlation energy (Ha) */
    double e_loc;          /* Local ion-electron pseudopotential energy (Ha) */
    double e_ewald;        /* Ewald ion-ion electrostatic energy (Ha) */
    double e_ent;          /* Electronic smearing entropy contribution -T*S (Ha) */
    double e_tot;          /* Total Kohn-Sham energy E = E_kin + E_H + E_xc + E_loc + E_nl + E_ewald (Ha) */
    double e_free;         /* Variational free energy F = E_tot + E_ent (Ha) */
    double e_fermi;        /* Chemical potential / Fermi level in Hartree */
    double rho_res;        /* Final L2 density residual */
    double *eigvals;       /* Band eigenvalues in Hartree, shape (nk, nbands) */
    double *occ;           /* Band occupation numbers (including spin degeneracy 2), shape (nk, nbands) */
    double *forces;        /* Analytic Hellmann-Feynman forces -dF/dR in Ha/bohr, shape (natm, 3) */
    double stress[9];      /* Analytic 3x3 symmetric Cauchy stress tensor (1/V) dF/d(eps) in Ha/bohr^3 */
    double e_nl;           /* Nonlocal Kleinman-Bylander pseudopotential energy (Ha) */
    int nk_full;           /* Total unreduced k-points in the Brillouin zone mesh */
    int nsym;              /* Number of space-group symmetry operations detected */
    double *kpts_ibz;      /* Evaluated fractional k-points, shape (nk, 3) */
    double *kpts_wgt;      /* Evaluated k-point weights summing to 1, shape (nk) */
    int n_dos;             /* Number of DOS energy grid points */
    double *dos_e;         /* DOS energy grid in Hartree (length n_dos, or NULL) */
    double *dos;           /* Density of states in states/Ha/cell (length n_dos, or NULL) */
} gdft_pw_res;

/**
 * @brief Parse a UPF v2 or PAW-XML dataset from an in-memory buffer into Hartree atomic units.
 * @param[in]  buf UTF-8/ASCII buffer containing UPF v2 or PAW-XML text.
 * @param[in]  len Length of buffer in bytes (0 uses strlen).
 * @param[out] out Parsed pseudopotential struct (owned by caller; release with gdft_upf_free).
 * @return 0 on success, negative error code on malformed input or allocation failure.
 */
int gdft_upf_parse_buf(const char *buf, size_t len, gdft_upf_t *out);

/**
 * @brief Release heap buffers owned by a parsed UPF/PAW pseudopotential struct.
 * @param[in,out] upf Pseudopotential struct to free.
 */
void gdft_upf_free(gdft_upf_t *upf);

/**
 * @brief Detect crystal space-group symmetries and reduce a uniform k-point mesh to the IBZ.
 * @param[in]  lattice           Row-major lattice vectors a0, a1, a2 in Bohr.
 * @param[in]  natm              Number of atoms in the unit cell.
 * @param[in]  z                 Atomic numbers (length natm; may be NULL if natm == 0).
 * @param[in]  xyz               Cartesian atomic coordinates in Bohr (length 3*natm).
 * @param[in]  nk                Uniform k-point mesh dimensions {nk0, nk1, nk2}.
 * @param[in]  time_reversal     1 to include time-reversal symmetry (k <-> -k), 0 otherwise.
 * @param[out] nsym_out          Optional pointer receiving detected space-group order.
 * @param[out] nk_ibz_out        Output count of irreducible k-points.
 * @param[out] kpts_ibz_frac     Output fractional IBZ k-points (capacity >= 3*nk0*nk1*nk2).
 * @param[out] kpts_wgt          Output normalized IBZ weights summing to 1 (capacity >= nk0*nk1*nk2).
 * @param[out] k_map_full_to_ibz Optional mapping from full-BZ index to IBZ index (length nk0*nk1*nk2).
 * @return 0 on success, negative error code on invalid parameters.
 */
int gdft_pw_ibz_reduce(const double lattice[9], int natm, const int *z, const double *xyz,
    const int nk[3], int time_reversal, int *nsym_out, int *nk_ibz_out,
    double *kpts_ibz_frac, double *kpts_wgt, int *k_map_full_to_ibz);

/**
 * @brief Evaluate Bloechl linear tetrahedron DOS and integrated DOS on an energy grid.
 * @param[in]  nk          Uniform k-point mesh dimensions {nk0, nk1, nk2}.
 * @param[in]  nbands      Number of bands per k-point.
 * @param[in]  k_map       Optional mapping from full-BZ index to IBZ index (NULL = identity).
 * @param[in]  eigvals_ibz Band eigenvalues in Hartree, shape (nk_ibz, nbands).
 * @param[in]  n_dos       Number of energy grid points.
 * @param[in]  e_grid      Energy grid points in Hartree (length n_dos).
 * @param[out] dos_out     Output total DOS in states/Ha/cell including spin-2 (length n_dos).
 * @param[out] idos_out    Optional output integrated electron count at each energy (length n_dos).
 * @return 0 on success, negative error code on invalid parameters.
 */
int gdft_pw_tetra_dos(const int nk[3], int nbands, const int *k_map, const double *eigvals_ibz,
    int n_dos, const double *e_grid, double *dos_out, double *idos_out);

/**
 * @brief Initialize a plane-wave DFT configuration struct with clean defaults.
 * @param[out] cfg Configuration struct to initialize.
 */
void gdft_pw_cfg_init(gdft_pw_cfg *cfg);

/**
 * @brief Run a self-consistent plane-wave / FFT Kohn-Sham DFT calculation.
 * @param[in]  cfg Plane-wave calculation configuration.
 * @param[out] out Output energies, eigenvalues, occupations, forces, and stress.
 * @return 0 on success, negative error code on invalid parameters or failure.
 */
int gdft_pw_run(const gdft_pw_cfg *cfg, gdft_pw_res *out);

/**
 * @brief Release heap buffers owned by a plane-wave DFT result struct.
 * @param[in,out] res Result struct to free.
 */
void gdft_pw_res_free(gdft_pw_res *res);

#ifdef __cplusplus
}
#endif
