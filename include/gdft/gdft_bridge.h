/**
 * @file gdft_bridge.h
 * @brief Zero-copy O(N) C-ABI frame views, unit-conversion kernels, i-PI codec, PLUMED CV bias, and force-constant ASR.
 *
 * Exposes libgdft electronic-structure primitives (energies, forces, stresses, virials,
 * charges, and force constants) to external molecular-dynamics, enhanced-sampling, and
 * lattice-dynamics ecosystems (OpenMM, LAMMPS, Phono3py, ShengBTE, i-PI, PLUMED) through
 * zero-copy pointer views and pure C11 float64 kernels.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Current C-ABI layout version for gdft_bridge_frame. */
#define GDFT_BRIDGE_ABI_VERSION 1

/** @brief Fixed ASCII header length in bytes for the i-PI socket wire protocol. */
#define GDFT_BRIDGE_IPI_HDR_LEN 12

/** @brief Default minimum unit-cell volume determinant in bohr^3 for virial/stress conversion. */
#define GDFT_BRIDGE_VOL_TOL 1e-12

/** @brief Default minimum interatomic distance in bohr for collective-variable gradients. */
#define GDFT_BRIDGE_DIST_TOL 1e-12

/** @brief Default acoustic sum rule convergence tolerance. */
#define GDFT_BRIDGE_ASR_TOL 1e-12

/** @brief Default maximum alternating-projection iterations for fc2 acoustic sum rule. */
#define GDFT_BRIDGE_ASR_MAX_ITER 64

/** @brief Default sin^2(theta) floor preventing division by zero in bond-angle CV gradients. */
#define GDFT_BRIDGE_ANGLE_FLOOR 1e-30

/** @brief Default |x - 1| Taylor switch cutoff in coordination-number rational switching CV. */
#define GDFT_BRIDGE_RAT_CUT 1e-5

/** @brief Ecosystem unit systems supported by the zero-copy bridge kernels. */
typedef enum {
    GDFT_BRIDGE_UNIT_AU = 0,       /**< Atomic units: Hartree, bohr, Hartree/bohr, Hartree/bohr^3. */
    GDFT_BRIDGE_UNIT_LAMMPS = 1,   /**< LAMMPS metal units: eV, Angstrom, eV/Angstrom, eV/Angstrom^3. */
    GDFT_BRIDGE_UNIT_OPENMM = 2,   /**< OpenMM units: kJ/mol, nm, kJ/(mol*nm), kJ/(mol*nm^3). */
    GDFT_BRIDGE_UNIT_PHONO3PY = 3, /**< Phono3py/ShengBTE units: eV, Angstrom, eV/Angstrom, eV/Angstrom^3. */
    GDFT_BRIDGE_UNIT_IPI = 4,      /**< i-PI wire protocol atomic units: Hartree, bohr, Hartree/bohr, Hartree/bohr^3. */
    GDFT_BRIDGE_UNIT_PLUMED = 5    /**< PLUMED default units: kJ/mol, nm, kJ/(mol*nm), kJ/(mol*nm^3). */
} gdft_bridge_unit_sys;

/** @brief Binary frame message kinds for the i-PI socket protocol codec. */
typedef enum {
    GDFT_BRIDGE_IPI_POSDATA = 0,    /**< Server-to-driver atomic coordinates and cell matrix frame. */
    GDFT_BRIDGE_IPI_FORCEREADY = 1  /**< Driver-to-server energy, forces, virial, and extra payload frame. */
} gdft_bridge_ipi_kind;

/** @brief Analytic collective variable kinds for PLUMED-compatible umbrella bias accumulation. */
typedef enum {
    GDFT_BRIDGE_CV_DIST = 0,  /**< Interatomic distance r_ij between atoms[0] and atoms[1]. */
    GDFT_BRIDGE_CV_ANGLE = 1, /**< Bond angle theta_ijk (radians) at vertex atoms[1] between atoms[0] and atoms[2]. */
    GDFT_BRIDGE_CV_COORD = 2  /**< Rational switching coordination number between atoms[0] and atoms[1]. */
} gdft_bridge_cv_kind;

/**
 * @brief Configurable tolerances and thread settings for bridge kernels.
 *
 * Initialize with gdft_bridge_cfg_init() before overriding individual fields.
 */
typedef struct {
    double vol_tol;   /**< Minimum |det(cell)| threshold for virial/stress conversion (default 1e-12). */
    double dist_tol;  /**< Minimum interatomic distance threshold for CV gradients (default 1e-12). */
    double asr_tol;   /**< Acoustic sum rule convergence tolerance (default 1e-12). */
    int asr_max_iter;   /**< Maximum alternating-projection iterations for fc2/fc3 ASR (default 64). */
    int nthreads;       /**< OpenMP thread count (<= 0 uses 1; default 1). */
    double angle_floor; /**< Minimum sin^2(theta) floor in angle CV gradients (default 1e-30). */
    double rat_cut;     /**< |x - 1| Taylor cutoff in coordination switching CV (default 1e-5). */
} gdft_bridge_cfg;

/**
 * @brief Zero-copy C-ABI view over atomic coordinates, cell, forces, stress, virial, and charges.
 *
 * All pointer members are non-owning views into caller-managed contiguous memory.
 * Optional fields may be NULL when unused by a given workflow.
 */
typedef struct {
    int32_t abi_version; /**< ABI layout version (must equal GDFT_BRIDGE_ABI_VERSION). */
    int32_t natm;        /**< Number of atoms in the frame. */
    int32_t unit_sys;    /**< Active unit system (gdft_bridge_unit_sys). */
    int32_t periodic;    /**< Non-zero when cell defines a 3D periodic lattice, zero for molecular frames. */
    double energy;       /**< Total potential energy in unit_sys energy units. */
    double *coords;      /**< Atomic Cartesian coordinates, row-major shape (natm, 3), or NULL. */
    double *cell;        /**< Row-major lattice vectors, shape (3, 3), or NULL. */
    double *forces;      /**< Atomic Cartesian forces (-dE/dR), row-major shape (natm, 3), or NULL. */
    double *stress;      /**< Cauchy stress tensor (-W / Omega), row-major shape (3, 3), or NULL. */
    double *virial;      /**< Internal virial tensor (-Omega * sigma), row-major shape (3, 3), or NULL. */
    double *charges;     /**< Atomic partial charges in elementary charge units, shape (natm,), or NULL. */
    int32_t *z_nums;     /**< Atomic numbers, shape (natm,), or NULL. */
} gdft_bridge_frame;

/**
 * @brief Return the compiled C-ABI version constant (GDFT_BRIDGE_ABI_VERSION).
 *
 * @return Integer ABI version.
 */
int gdft_bridge_abi_version(void);

/**
 * @brief Initialize a gdft_bridge_cfg struct with standard default tolerances and limits.
 *
 * @param cfg Configuration struct to initialize; ignored if NULL.
 */
void gdft_bridge_cfg_init(gdft_bridge_cfg *cfg);

/**
 * @brief Initialize a gdft_bridge_frame with ABI version, atom count, unit system, and NULL views.
 *
 * @param frame    Frame struct to initialize; ignored if NULL.
 * @param natm     Number of atoms.
 * @param unit_sys Unit system selector (gdft_bridge_unit_sys).
 */
void gdft_bridge_frame_init(gdft_bridge_frame *frame, int32_t natm, int32_t unit_sys);

/**
 * @brief Query exact CODATA 2018 scaling factors from atomic units to @p unit_sys.
 *
 * For any quantity x_au in atomic units, x_unit = x_au * scale.
 *
 * @param unit_sys Target unit system (gdft_bridge_unit_sys).
 * @param e_scale  Optional output for energy scale factor (Hartree -> E_unit).
 * @param l_scale  Optional output for length scale factor (bohr -> L_unit).
 * @param f_scale  Optional output for force scale factor (Hartree/bohr -> E_unit/L_unit).
 * @param s_scale  Optional output for stress scale factor (Hartree/bohr^3 -> E_unit/L_unit^3).
 * @return GDFT_OK on success, or GDFT_ERR_PARAM for an invalid unit system.
 */
int gdft_bridge_unit_factors(int unit_sys, double *e_scale, double *l_scale, double *f_scale, double *s_scale);

/**
 * @brief Convert between 3x3 virial tensor W and Cauchy stress tensor sigma via sigma = -W / Omega.
 *
 * Supports both in-place (in_tensor == out_tensor) and out-of-place operation.
 *
 * @param cell       Row-major 3x3 lattice matrix whose volume is Omega = |det(cell)|.
 * @param in_tensor  Input 3x3 tensor (virial when invert == 0, stress when invert != 0).
 * @param out_tensor Output 3x3 tensor (stress when invert == 0, virial when invert != 0).
 * @param invert     0 to compute stress = -W / Omega; non-zero to compute virial = -Omega * sigma.
 * @param cfg        Optional configuration controlling vol_tol (NULL uses defaults).
 * @return GDFT_OK on success, GDFT_ERR_NULL on NULL pointers, or GDFT_ERR_PARAM on singular cell.
 */
int gdft_bridge_virial_stress(
    const double *cell,
    const double *in_tensor,
    double *out_tensor,
    int invert,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Scale an O(N) atomic vector array (forces or coordinates) and optionally enforce zero net force.
 *
 * Supports both in-place (in_arr == out_arr) and out-of-place operation.
 * When zero_net is non-zero, subtracts the mean 3-vector so sum_a out_arr[a] == 0 (Newton's 3rd law).
 *
 * @param in_arr   Input row-major array of shape (natm, 3).
 * @param out_arr  Output row-major array of shape (natm, 3).
 * @param natm     Number of atoms (must be >= 0).
 * @param scale    Multiplicative scalar factor.
 * @param zero_net Non-zero to project out net translational sum after scaling.
 * @param cfg      Optional configuration controlling nthreads (NULL uses defaults).
 * @return GDFT_OK on success, GDFT_ERR_NULL on NULL pointers, or GDFT_ERR_PARAM on invalid arguments.
 */
int gdft_bridge_scale_forces(
    const double *in_arr,
    double *out_arr,
    int64_t natm,
    double scale,
    int zero_net,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Convert all non-NULL fields of @p src into the unit system of @p dst in O(N) time.
 *
 * Supports in-place conversion when src == dst (converting from src->unit_sys to dst->unit_sys is
 * out-of-place; for in-place scaling pass a frame with matching pointers and distinct unit_sys in a
 * shallow copy of dst). Energy, coords, cell, forces, stress, and virial are scaled according to
 * exact CODATA ratios. Charges and atomic numbers are copied when src != dst and both are non-NULL.
 *
 * @param src      Source zero-copy frame view.
 * @param dst      Destination zero-copy frame view with target unit_sys already set.
 * @param zero_net Non-zero to enforce zero net force on dst->forces after scaling.
 * @param cfg      Optional configuration controlling nthreads (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on invalid ABI version, mismatched natm, or invalid units.
 */
int gdft_bridge_frame_convert(
    const gdft_bridge_frame *src,
    gdft_bridge_frame *dst,
    int zero_net,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Compute the exact byte length of an i-PI binary wire frame.
 *
 * @param msg_kind  Message kind (GDFT_BRIDGE_IPI_POSDATA or GDFT_BRIDGE_IPI_FORCEREADY).
 * @param natm      Number of atoms (must be >= 0).
 * @param extra_len Extra payload length in bytes (used for FORCEREADY; ignored for POSDATA).
 * @return Exact wire byte length, or 0 if arguments are invalid.
 */
size_t gdft_bridge_ipi_bytes(int msg_kind, int32_t natm, int32_t extra_len);

/**
 * @brief Pack an i-PI binary POSDATA or FORCEREADY frame into a caller-provided byte buffer.
 *
 * Uses little-endian IEEE-754 layout matching the i-PI socket protocol: cell and virial matrices
 * are transposed to column-major order on the wire, and POSDATA writes the analytic inverse cell.
 *
 * @param msg_kind  GDFT_BRIDGE_IPI_POSDATA or GDFT_BRIDGE_IPI_FORCEREADY.
 * @param natm      Number of atoms.
 * @param cell      Row-major 3x3 cell matrix in bohr (required for POSDATA, ignored for FORCEREADY).
 * @param coords    Row-major (natm, 3) coordinates in bohr (required for POSDATA when natm > 0).
 * @param energy    Total energy in Hartree (used for FORCEREADY).
 * @param forces    Row-major (natm, 3) forces in Hartree/bohr (required for FORCEREADY when natm > 0).
 * @param virial    Row-major 3x3 virial tensor in Hartree (required for FORCEREADY).
 * @param extra     Optional extra payload bytes for FORCEREADY (may be NULL when extra_len == 0).
 * @param extra_len Number of extra payload bytes for FORCEREADY.
 * @param buf       Output byte buffer of capacity at least gdft_bridge_ipi_bytes().
 * @param buf_cap   Capacity of @p buf in bytes.
 * @param out_len   Optional output receiving exact number of written bytes.
 * @param cfg       Optional configuration controlling vol_tol (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on invalid arguments or insufficient capacity.
 */
int gdft_bridge_ipi_pack(
    int msg_kind,
    int32_t natm,
    const double *cell,
    const double *coords,
    double energy,
    const double *forces,
    const double *virial,
    const uint8_t *extra,
    int32_t extra_len,
    uint8_t *buf,
    size_t buf_cap,
    size_t *out_len,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Unpack an i-PI binary POSDATA or FORCEREADY frame from a byte buffer into caller arrays.
 *
 * Restores row-major cell and virial matrices from i-PI column-major wire layout.
 *
 * @param buf       Input wire buffer.
 * @param buf_len   Length of @p buf in bytes.
 * @param msg_kind  Optional output receiving detected message kind (gdft_bridge_ipi_kind).
 * @param natm      Input/output atom count: when non-NULL, *natm on entry gives coordinate/force
 *                  array capacity (if coords/forces are non-NULL) and receives decoded natm on exit.
 * @param cell      Optional output 3x3 row-major cell matrix (for POSDATA).
 * @param coords    Optional output (natm, 3) row-major coordinates (for POSDATA).
 * @param energy    Optional output total energy in Hartree (for FORCEREADY).
 * @param forces    Optional output (natm, 3) row-major forces (for FORCEREADY).
 * @param virial    Optional output 3x3 row-major virial tensor (for FORCEREADY).
 * @param extra     Optional output buffer for extra payload bytes (for FORCEREADY).
 * @param extra_cap Capacity of @p extra in bytes.
 * @param extra_len Optional output receiving decoded extra payload length in bytes.
 * @param cfg       Optional configuration (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on malformed header, truncated buffer, or capacity overflow.
 */
int gdft_bridge_ipi_unpack(
    const uint8_t *buf,
    size_t buf_len,
    int *msg_kind,
    int32_t *natm,
    double *cell,
    double *coords,
    double *energy,
    double *forces,
    double *virial,
    uint8_t *extra,
    int32_t extra_cap,
    int32_t *extra_len,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Evaluate a collective variable and accumulate harmonic umbrella bias energy and forces.
 *
 * Computes V_bias = 0.5 * kappa * (s(R) - target)^2 and accumulates
 * forces[a] += -kappa * (s(R) - target) * ds/dR_a directly into caller-provided @p forces.
 *
 * @param coords      Row-major atomic coordinates of shape (natm, 3).
 * @param natm        Number of atoms.
 * @param cv_kind     Collective variable type (gdft_bridge_cv_kind).
 * @param atoms       Atom index list (2 indices for DIST/COORD, 3 indices for ANGLE).
 * @param cv_params   Optional CV parameters: for COORD, [r0, nn, mm] (defaults [3.0, 6.0, 12.0]).
 * @param target      Umbrella restraint center s0.
 * @param kappa       Harmonic restraint force constant kappa.
 * @param cv_val      Optional output receiving evaluated CV value s(R).
 * @param bias_energy Optional output receiving harmonic bias energy V_bias.
 * @param forces      Optional in-place force accumulator of shape (natm, 3) (accumulated, not zeroed).
 * @param cfg         Optional configuration controlling dist_tol (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on invalid atom indices or degenerate geometry.
 */
int gdft_bridge_plumed_bias(
    const double *coords,
    int32_t natm,
    int cv_kind,
    const int32_t *atoms,
    const double *cv_params,
    double target,
    double kappa,
    double *cv_val,
    double *bias_energy,
    double *forces,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Enforce translational acoustic sum rule and transpose symmetry on a 2nd-order force-constant tensor.
 *
 * Applies alternating projections in-place on @p fc2 of shape (natm, natm, 3, 3) to satisfy
 * Phi_{ij}^{ab} = Phi_{ji}^{ba} and sum_j Phi_{ij}^{ab} = 0.
 *
 * @param fc2          In-place force-constant array of shape (natm, natm, 3, 3).
 * @param natm         Number of atoms (must be > 0).
 * @param max_residual Optional output receiving maximum post-projection |sum_j Phi_{ij}^{ab}|.
 * @param cfg          Optional configuration controlling asr_tol and asr_max_iter (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on NULL pointer or invalid natm.
 */
int gdft_bridge_fc2_asr(
    double *fc2,
    int32_t natm,
    double *max_residual,
    const gdft_bridge_cfg *cfg);

/**
 * @brief Enforce translational acoustic sum rule on sparse 3rd-order force-constant triplets in O(n_triplets).
 *
 * For each distinct atom pair (i, j) present in @p triplets, projects out the mean over all
 * third atoms k so sum_{k:(i,j,k)} Phi_{ijk}^{abc} = 0 using an arena-backed hash table (zero heap allocation).
 *
 * @param fc3          In-place sparse force-constant blocks of shape (n_triplets, 27) (3x3x3 per triplet).
 * @param triplets     Atom index triplets of shape (n_triplets, 3) containing (i, j, k).
 * @param n_triplets   Number of sparse triplets (must be >= 0).
 * @param natm         Total number of atoms for index bounds validation (must be > 0).
 * @param max_residual Optional output receiving maximum post-projection |sum_k Phi_{ijk}^{abc}|.
 * @param cfg          Optional configuration (NULL uses defaults).
 * @return GDFT_OK on success, or an error code on invalid pointers, out-of-range indices, or arena OOM.
 */
int gdft_bridge_fc3_asr(
    double *fc3,
    const int32_t *triplets,
    int64_t n_triplets,
    int32_t natm,
    double *max_residual,
    const gdft_bridge_cfg *cfg);

#ifdef __cplusplus
}
#endif
