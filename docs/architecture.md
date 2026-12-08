# `gdft` Architecture, Numerics, and Performance

`gdft` compiles into a single shared C11 library (`libgdft`) with one umbrella header (`include/gdft.h`, per-module headers under `include/gdft/`) and zero external runtime dependencies beyond `libm`, OpenMP, and a caller-supplied `gdft_blas` table (`include/gdft/gdft_blas.h`).

## Module Map (`src/`)

| Module | Scope |
| --- | --- |
| `core/runtime.c` | Thread-local arena (`gdft_arena_mark`/`gdft_take`/`gdft_arena_free`), scratch allocator (`gdft_scr`), grouped reductions, and Apple Accelerate `BLASSetThreading` single-threaded default |
| `core/basis.c` | GTO basis plan construction, grid screening, and contracted basis evaluation |
| `core/chem.c` | D3/D4/three-body dispersion, gCP, Lindh model Hessian, and point-group symmetry operations |
| `core/gbs.c` | Reader of Gaussian general basis input (`basis/`) and Stoychev-Auer-Neese `AutoAux` generation |
| `sym/{pgroup,sym_map}.c` | Point group, standard orientation, framework group, irreps, symmetry-adapted function counts, and rotational constants |
| `integrals/shells.c` | `libcint` shell-loop drivers (1e, 2e, 3c, Schwarz-screened 3c derivatives, QQR shell extents, nuclear/charge potentials) |
| `integrals/contract.c` | L1-tiled `gdft_df_coul`, Schwarz-screened DF and 4-center Coulomb/exchange contractions, packed triangle unpacking, and metric inverse factors |
| `integrals/metric.c` | Equilibrated double-precision Cholesky metric factorization, two-step pivoted Cholesky, and triangular solves |
| `integrals/dfhess.c` | Density-fitted analytic second derivatives (2- and 3-center channels, metric response) |
| `integrals/cosx.c` | Seminumerical `RIJCOSX` exchange and batched response exchange (`gdft_cosx_tk_batch`) |
| `integrals/fmm.c` | Fast multipole octree traversal, interaction lists, harmonic translations, and `MARI-J` far-field Coulomb |
| `integrals/ecp.c` | Effective core potential radial/angular integrals, gradients, and Hessians |
| `integrals/x2c.c` | Scalar X2C relativistic decoupling transform |
| `integrals/becke.c` | Compact-support Stratmann-Scuseria-Frisch (SSF) atomic grid partitioning weights and derivatives |
| `xc/xc.c` | Dual-ISA float64 SIMD (ARM64 NEON and x86_64 AVX2/FMA3) molecular grid quadrature, pivoted-Cholesky occupied-orbital localization (`gdft_xc_vpot_cut`), fused PBE and spin-polarized B3LYP kernels, custom XC callback hook, Slater/PW92/VV10 kernels, XC nuclear Hessian, and TD-DFT response contractions |
| `xc/xcfxc.c` | Spin-resolved first and second derivatives of built-in Slater, PBE, and B3LYP kernels, vectorized over grid points |
| `scf/scf.c` | Orthogonalization, diagonalization, density build, orbital gradient, complete-pivoting Cholesky-localized DF-K, `occ-RI-K`, ROKS, and level shifting |
| `scf/krylov.c` | Unified matrix-free Krylov engine (`gdft_krylov_davidson`, `gdft_krylov_bpcg`, `gdft_krylov_lin` declared in `include/gdft/gdft_la.h`) |
| `scf/excited.c` | Block-Davidson TDA/TDDFT solver, batched MO exchange, and excited-state gradients |
| `scf/pcm.c` | PCM cavity switching, single/double-layer operators, linear solve, nuclear forces, and Hessians |
| `scf/nddo.c` | NDDO/PM7 semiempirical integrals, multipoles, Fock assembly, DIIS, SCF, gradients, and stability |
| `geom/geom.c` | Krylov derivative/Hessian projections, internal coordinates, and BFGS/IRC/GSM/NEB optimization steps |
| `analysis/{props,vib,resp,stab}.c` | Moments, Mulliken/Lowdin/stockholder/CHELPG charges, NMR shielding, polarizability, vibrations, thermochemistry, and stability |
| `analysis/{diel,boys,coupling,gmo}.c` | Shimazaki static RPA dielectric function and DDH parameterization, Foster-Boys localization, DIPRO fragment electronic coupling, and GMO fragment kernels |
| `drv/` | Vertically integrated molecular drivers (`gdft_drv.h`, centralized `gdft_job_init` in `drv/job.c`): basis setup, grid, DF cache (`dfit.c`), gradients (`grad.c`), and subsystem trees (`scf/`, `opt/`, `hess/`, `td/`, `mp2/`, `cc/`, `mc/`, `corr/`, `solv/`, `prop/`, `pbc/`, `rel/`, `embed/`, `disp/`, `semi/`); `libcint` and `libxc` arrive as function pointers |
| `gpu/` | Unified GPU backend vtable (`gdft_gpu_ops` and `GPU_BACKENDS[]` in `gpu.c`) supporting Metal, CUDA, HIP, WebGPU, and CPU with adaptive K-blocked Ozaki FP64 (`gdft_gpu_ozaki_dgemm`, `gdft_gpu_dsyrk_ozaki`) and opt-in device registry (`gdft_gpu_default_dev`, `gdft_gpu_set_default_dev`) |
| `trc/` | Opt-in span and counter tracer with Perfetto Chrome trace-event JSON export |
| `ckpt/` | Binary checkpoint and Gaussian formatted checkpoint I/O |
| `pgauss/` | Native arena-backed C11 parsers (`core/`, `chem/`, `ckpt/`, `inp/`, `log/`, `sym/`) for Gaussian logs, formatted checkpoints, cubes, `.npz` archives, `.gjf` inputs, route lines, GIC formulas, Molfiles/SDFs, and symmetry |

## Numerics, Provenance, and Memory Model

- **Double precision (`float64`) everywhere on CPU:** Density, Fock, XC grid, response, post-HF, solvation, and geometry arrays use `double` (`float64`) across all CPU kernels. Intentional `float32` usage is confined to GPU hardware buffers in `src/gpu/`.
- **Strict numerical provenance and centralized defaults:** All algorithmic constants (max iterations, convergence tolerances, screening cutoffs, DIIS depth, damping, level shifts, and grid pruning thresholds) live on public job structs (`include/gdft_drv.h`) initialized in one place (`gdft_job_init` in `src/drv/job.c`) and mirrored by `gdft.defaults()` in Python. Solvers use zero hidden local defaults and zero molecule-size threshold forks.
- **Atomic units:** All internal coordinates, energies, gradients, and Hessians use Bohr and Hartree, converting only at input, output, or external-model boundaries.
- **LAPACK layout:** `gdft_linalg.h` wraps row-major symmetric eigendecomposition (`dsyevd`) using the lower triangle and returning eigenvectors as rows.
- **Zero hot-path `malloc`:** All kernel and driver temporaries come from `gdft_arena.h` or caller-owned buffers (`gdft_scratch.h`), keeping kernels pure, thread-safe, and free of global mutable state.

## Parallelism Architecture

- **Thread primitives (`include/gdft/gdft_parallel.h`):** Provides `gdft_tid()` for thread indexing, `FOR_EACH` dynamic atomic work-stealing and `FOR_EACH_STRIPED` deterministic static loops, `GDFT_CACHELINE` (128-byte) padding macros (`gdft_pad_dbl`, `gdft_pad_i32`) to eliminate false sharing across Apple Silicon and x86_64 cache lines, and `gdft_blas_single_thr()`.
- **BLAS/OpenMP oversubscription guard:** On macOS, a library constructor in `src/core/runtime.c` resolves `BLASSetThreading` dynamically and defaults Apple Accelerate to single-threaded execution so BLAS calls inside OpenMP regions never contend with active worker teams.

## Core Vertically Integrated Algorithms

- **SCF convergence (`src/drv/scf/diis.c`, `src/drv/scf/scf.c`, `src/scf/scf.c`):** Combines Barzilai-Borwein Spectral Projected Gradient Augmented DIIS (SPG-ADIIS) on the probability simplex with symmetrically equilibrated Pulay CDIIS, incremental Fock updates, complete-pivoting Cholesky density localization (`D = L L^T`) for DF-K, and occupied-orbital RI-K (`occ-RI-K`).
- **Vectorized XC and custom ML-XC (`src/xc/xc.c`, `src/integrals/becke.c`, `src/drv/grid.c`):** Evaluates densities and potentials with dual-ISA float64 SIMD (ARM64 NEON 2-wide and x86_64 AVX2/FMA3 4-wide) fused PBE and branchless spin-polarized B3LYP evaluators, pivoted-Cholesky occupied-orbital localization in `gdft_xc_vpot_cut` with active-column run-length compaction, `CHUNK=128` Morton grid blocks, compact-support SSF weights (`a = 0.64`), SG-2 radial pruning, Komornicki-Fitzgerald translational invariance in XC Hessians, and a C callback hook powering Python `gdft.define_xc_` and `gdft.ad.xc_param_grad`.
- **Schwarz-screened integrals and L1-tiled DF (`src/integrals/shells.c`, `src/integrals/contract.c`, `src/integrals/metric.c`, `src/drv/dfit.c`):** Combines Schwarz-screened DF and 4-center shell loops with L1-tiled `gdft_df_coul`, AutoAux basis generation, two-step pivoted Cholesky metric factorization, and a thread-local geometry-keyed 2-slot LRU DF cache.
- **Unified matrix-free Krylov engine (`src/scf/krylov.c`, `include/gdft/gdft_la.h`):** `gdft_krylov_davidson`, `gdft_krylov_bpcg`, and `gdft_krylov_lin` (with subspace recycling and BLAS-3 projections) unify iterative linear and eigenvalue solves across SCF stability (`src/drv/scf/stab.c`), GIAO-NMR (`src/drv/prop/nmr.c`), CPHF (`src/drv/hess/cphf.c`), and TD-DFT (`src/drv/td/`).
- **Pure BLAS-3 correlation and multireference (`src/drv/mp2/`, `src/drv/cc/`, `src/drv/mc/`):** Direct BLAS-3 DF-MP2 energies, analytic gradients, and analytic Hessians (`gdft_exec_mp2_hess`, exposed in Python as `MP2.Hessian()`); direct DF-CCSD(T) and EOM-CCSD with cached symmetric/antisymmetric (`+` and `-`) DF-VVVV integrals, two-DGEMM `W_mbej` factorization, and opt-in GPU Ozaki dispatch via `gdft_gpu_default_dev()`; and Knowles-Handy string CI with BLAS-3 DF-CASSCF.
- **Arena-backed downstream drivers (`src/drv/{opt,solv,prop,pbc,embed}/`):** Redundant and multi-fragment `TRIC`, `GEDIIS`, `P-RFO`, `QST2`/`QST3`, `HPC` IRC, and `XL-BOMD`; spherical-harmonic `ddCOSMO`/`ddPCM` and `IEFPCM`/`CPCM`/`SMD`; GIAO `NMR`, `VCD`/`ROA`, `EPR`, Wigner `2n+1` hyperpolarizabilities, and `GVPT2`; `RSDF`/`IBZ` periodic GTOs; and in-memory `G4`/`CBS-QB3` composite thermochemistry.

## Cycles 8 to 13 Subsystems

- Correlated excited states and spectroscopy: DF-ADC(2) (`src/drv/td/adc.c`), SOMF spin-orbit coupling (`src/drv/rel/soc.c`), XMS-CASPT2 (`src/drv/mc/caspt2.c`), CVS-EOM-CCSD XAS and RIXS (`src/drv/cc/eom.c`), and Sharp-Rosenstock/FFT vibronic spectra (`src/analysis/vibronic.c`).
- Linear-scaling and semi-empirical engines: GFN2-xTB (`src/drv/semi/xtb.c`), RIJCOSX chain-of-spheres exchange (`src/scf/rijcosx.c`), local-domain DLPNO-MP2 and DLPNO-CCSD(T) (`src/drv/mp2/dlpno.c`, `src/drv/cc/dlpno.c`), and unified GPU FP64 dispatch across CUDA, ROCm, and Metal Ozaki emulation (`include/gdft/gdft_gpu.h`, `src/gpu/`).
- Multiscale and periodic solids: polarizable Thole QM/MM and Huzinaga WF-in-DFT embedding (`src/drv/embed/embed.c`), plane-wave DFT with FFT, UPF, Kleinman-Bylander projectors, and arena-backed IBZ symmetry for arbitrary supercells (`src/drv/pbc/pw.c`, `src/drv/pbc/upf.c`), 3D DFPT (`src/drv/pbc/pbc_dfpt.c`), and G=0 wing-corrected periodic GW and BSE (`src/drv/pbc/pbc_posthf.c`).
- Dynamics, MPI, relativistic methods, differentiable ML-XC, and interop: BO-AIMD, TD-NACV, and conical-intersection-safe FSSH (`src/drv/opt/md.c`), 2D block-cyclic MPI (`src/core/parallel.c`), 4c-DCB Fock builds and PCE-free X2C property transforms (`src/drv/rel/`), `e_x^HF` ML-XC hooks and reverse-mode AD (`ffi/python/gdft/ad.py`), and `gdft.units` with TREXIO, Molden, i-PI, and PLUMED interop (`ffi/python/gdft/units.py`, `ffi/python/gdft/interop.py`).

## Verification

- Fast in-memory C tests: `ctest --test-dir build --output-on-failure -j`
- Fast in-memory Python FFI contract tests: `uv run pytest tests/ -q`
- Full 56-molecule, 61-calculation adversarial trace and PySCF oracle matrix: `uv run python -m matrix --out <dir>`
