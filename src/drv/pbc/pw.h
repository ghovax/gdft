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
} gdft_pw_cfg;

/** Result container owned by the caller and released via gdft_pw_res_free. */
typedef struct {
    int converged;         /* 1 if SCF converged within tolerances */
    int iters;             /* Number of SCF iterations performed */
    int nfft[3];           /* Real-space FFT grid dimensions used */
    int nk;                /* Number of k-points evaluated */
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
    double e_tot;          /* Total Kohn-Sham energy E = E_kin + E_H + E_xc + E_loc + E_ewald (Ha) */
    double e_free;         /* Variational free energy F = E_tot + E_ent (Ha) */
    double e_fermi;        /* Chemical potential / Fermi level in Hartree */
    double rho_res;        /* Final L2 density residual */
    double *eigvals;       /* Band eigenvalues in Hartree, shape (nk, nbands) */
    double *occ;           /* Band occupation numbers (including spin degeneracy 2), shape (nk, nbands) */
    double *forces;        /* Analytic Hellmann-Feynman forces -dF/dR in Ha/bohr, shape (natm, 3) */
    double stress[9];      /* Analytic 3x3 symmetric Cauchy stress tensor (1/V) dF/d(eps) in Ha/bohr^3 */
} gdft_pw_res;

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
