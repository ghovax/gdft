# `gdft` Architecture, Numerics, and Performance

`gdft` compiles into a single shared C11 library (`libgdft`) with one umbrella header (`include/gdft.h`, per-module headers under `include/gdft/`) and zero external runtime dependencies beyond `libm`, OpenMP, and a caller-supplied `gdft_blas` table (`include/gdft/gdft_blas.h`).

## Module Map (`src/`)

| Module | Scope |
| --- | --- |
| `core/runtime.c` | Thread-local arena (`gdft_arena_mark`/`gdft_take`/`gdft_arena_free`), scratch allocator (`gdft_scr`), grouped reductions, and Apple Accelerate `BLASSetThreading` single-threaded default |
| `core/fft.c` | Unified 1D and 3D radix-2/Bluestein FFT primitives (`include/gdft/gdft_fft.h`) backed by thread-local `gdft_arena` scratch with OpenMP axis parallelism |
| `core/linalg.c` | Row-major dense linear algebra and DIIS primitives (`include/gdft/gdft_linalg.h`: `gdft_eigh`, `gdft_eigh_cols`, `gdft_zheev`, `gdft_zheev_z`, `gdft_chol`, `gdft_inv_lower`, `gdft_solve`, `gdft_diis_extrap`) |
| `core/mpi_comm.c` | 2D block-cyclic MPI communicator abstraction (`gdft_comm_t` in `include/gdft/gdft_parallel.h`) |
| `core/basis.c` | GTO basis plan construction, spherical `5d/7f` and Cartesian `6d/10f` conventions, grid screening, and contracted basis evaluation |
| `core/chem.c` | D3/D4/three-body dispersion, gCP, Lindh model Hessian, and point-group symmetry operations |
| `core/gbs.c` | Reader of Gaussian general basis input (`basis/`, including `Z=1..86` `def2-universal-jkfit.gbs`) and Stoychev-Auer-Neese `AutoAux` generation |
| `sym/{pgroup,sym_map}.c` | Point group, standard orientation, framework group, irreps, symmetry-adapted function counts, and rotational constants |
| `integrals/shells.c` | `libcint` shell-loop drivers (1e, 2e, 3c, Schwarz-screened 3c derivatives, QQR shell extents, nuclear/charge potentials) |
| `integrals/contract.c` | L1-tiled `gdft_df_coul`, Schwarz-screened and QQR-screened streaming RI-J, DF and 4-center Coulomb/exchange contractions, packed triangle unpacking, and metric inverse factors |
| `integrals/metric.c` | Equilibrated double-precision Cholesky metric factorization, two-step pivoted Cholesky, and triangular solves |
| `integrals/dfhess.c` | Density-fitted analytic second derivatives (2- and 3-center channels, metric response) |
| `integrals/cosx.c` | Seminumerical `RIJCOSX` exchange (`gdft_cosx_init`, `gdft_cosx_acc`, `gdft_cosx_pairs`) and batched response exchange |
| `integrals/fmm.c` | Fast multipole octree traversal, interaction lists, harmonic translations, and `MARI-J` far-field Coulomb |
| `integrals/ecp.c` | Effective core potential radial/angular integrals, gradients, and Hessians |
| `integrals/x2c.c` | Scalar X2C relativistic decoupling transform |
| `integrals/becke.c` | Compact-support Stratmann-Scuseria-Frisch (SSF) atomic grid partitioning weights and derivatives |
| `xc/xc.c` | Dual-ISA float64 SIMD (ARM64 NEON and x86_64 AVX2/FMA3) molecular grid quadrature, pivoted-Cholesky occupied-orbital localization (`gdft_xc_vpot`), fused PBE and spin-polarized B3LYP kernels, custom ML-XC callback hook (`gdft_mlxc_cb`), Slater/PW92/VV10 kernels, XC nuclear Hessian, and 4-GEMM TD-DFT/CPHF response contractions |
| `xc/xcfxc.c` | Spin-resolved first and second derivatives of built-in Slater, PBE, and B3LYP kernels, vectorized over grid points |
| `scf/scf.c` | Orthogonalization, diagonalization, density build, orbital gradient, complete-pivoting Cholesky-localized DF-K, `occ-RI-K`, ROKS, and level shifting |
| `scf/krylov.c` | Unified matrix-free Krylov engine (`gdft_krylov_davidson`, `gdft_krylov_bpcg`, `gdft_krylov_lin` declared in `include/gdft/gdft_la.h`) |
| `scf/excited.c` | Block-Davidson TDA/TDDFT solver, batched MO exchange, and excited-state gradients |
| `scf/pcm.c` | PCM cavity switching, single/double-layer operators, linear solve, nuclear forces, and Hessians |
| `scf/nddo.c` | NDDO/PM7 semiempirical integrals, multipoles, Fock assembly, DIIS, SCF, gradients, and stability |
| `geom/geom.c` | Krylov derivative/Hessian projections, internal coordinates, and BFGS/IRC/GSM/NEB optimization steps |
| `analysis/{props,vib,resp,stab}.c` | Moments, Mulliken/Lowdin/stockholder/CHELPG charges, NMR shielding, polarizability, vibrations, thermochemistry, and stability |
| `analysis/{diel,boys,coupling,gmo}.c` | Shimazaki static RPA dielectric function and DDH parameterization, Foster-Boys localization, DIPRO fragment electronic coupling, and GMO fragment kernels |
| `analysis/topology.c` | Real-space electron-density topology (`include/gdft/gdft_topo.h`): QTAIM critical-point search and Bader basin integration, Becke-Edgecombe ELF, and NCI reduced density gradient reusing `src/xc/` AO evaluation and Becke quadrature |
| `drv/` | Vertically integrated molecular drivers (`include/gdft_drv.h`, centralized `gdft_job_init` in `src/drv/job.c`): basis setup, grid, DF cache (`src/drv/dfit.c`), gradients (`src/drv/grad.c`), basis-parameter AD (`src/drv/ad_basis.c`), spinor X2C (`src/drv/rel/x2c_spinor.c`), and subsystem trees (`scf/`, `opt/`, `hess/`, `td/`, `mp2/`, `cc/`, `mc/`, `corr/`, `solv/`, `prop/`, `pbc/`, `rel/`, `embed/`, `eda/`, `disp/`, `semi/`); `libcint` and `libxc` arrive as function pointers |
| `drv/eda/{sapt,almo}.c` | Intermolecular energy decomposition (`include/gdft/gdft_sapt.h`, `include/gdft/gdft_almo.h`): density-fitted SAPT0, SAPT2+(3), and F-SAPT0 over shared DF and CPHF Krylov primitives, plus ALMO-EDA, COV directional charge transfer, and ETS-NOCV |
| `drv/td/{rttddft,nlr}.c` | Real-time TDDFT and nonlinear optical response (`include/gdft/gdft_rttddft.h`, `include/gdft/gdft_nlr.h`): unitary 2nd-order Magnus and ETRS density propagation with Velocity-Verlet Ehrenfest dynamics and `gdft_fft1d` spectra, plus Krylov-backed static and dynamic hyperpolarizabilities, gauge-invariant ORD, TPA, ECD, and MCD |
| `drv/pbc/{wannier,corr_solid}.c` | Wannier functions, topological invariants, and correlated solids (`include/gdft/gdft_wannier.h`, `include/gdft/gdft_corr_solid.h`): Marzari-Vanderbilt MLWFs, SMV disentanglement, Berry-phase polarization, Born charges, piezoelectric tensors, Chern and Z2 invariants, and Kubo AHC, plus Dudarev/Liechtenstein DFT+U/U+V, linear-response U, FCI-backed periodic DMET, and ED-backed Matsubara DMFT |
| `gpu/` | Unified GPU backend vtable (`gdft_gpu_ops` and `GPU_BACKENDS[]` in `src/gpu/gpu.c`) supporting Metal, CUDA, HIP, WebGPU, and CPU with adaptive K-blocked Ozaki FP64 (`gdft_gpu_ozaki_dgemm`, `gdft_gpu_dsyrk_ozaki`) and opt-in device registry (`gdft_gpu_default_dev`, `gdft_gpu_set_default_dev`) |
| `trc/` | Opt-in span and counter tracer with Perfetto Chrome trace-event JSON export |
| `ckpt/` | Binary checkpoint and Gaussian formatted checkpoint I/O |
| `pgauss/` | Native arena-backed C11 parsers (`core/`, `chem/`, `ckpt/`, `inp/`, `log/`, `sym/`) for Gaussian logs, formatted checkpoints, cubes, `.npz` archives, `.gjf` inputs, route lines, GIC formulas, Molfiles/SDFs, and symmetry |

## Numerics, Provenance, and Memory Model

- **Double precision (`float64`) everywhere on CPU:** Density, Fock, XC grid, response, post-HF, solvation, and geometry arrays use `double` (`float64`) across all CPU kernels. Intentional `float32` usage is confined to GPU hardware buffers in `src/gpu/`.
- **Strict numerical provenance and centralized defaults:** All algorithmic constants (max iterations, convergence tolerances, screening cutoffs, DIIS depth, damping, level shifts, and grid pruning thresholds) live on public job structs (`include/gdft_drv.h`) initialized in one place (`gdft_job_init` in `src/drv/job.c`) and mirrored by `gdft.defaults()` in Python. Solvers use zero hidden local defaults and zero molecule-size threshold forks.
- **Basis and ECP provenance:** Full spherical (`5d/7f`) and Cartesian (`6d/10f`) basis conventions are supported consistently across integrals, XC grids, streaming RI-J, and post-HF drivers, with `def2-universal-jkfit.gbs` covering `Z=1..86` (`H..Rn`) alongside dict `basis`/`ecp` (`GenECP`) specifications.
- **Atomic units:** All internal coordinates, energies, gradients, and Hessians use Bohr and Hartree, converting only at input, output, or external-model boundaries via `gdft.units`.
- **Shared core linear algebra and FFTs:** `src/core/linalg.c` (`include/gdft/gdft_linalg.h`) provides row-major real and complex Hermitian eigensolvers (`gdft_eigh`, `gdft_eigh_cols`, `gdft_zheev`, `gdft_zheev_z`), Cholesky/solve wrappers, and unified DIIS extrapolation (`gdft_diis_extrap`); `src/core/fft.c` (`include/gdft/gdft_fft.h`) provides arena-backed 1D and 3D FFTs shared across plane-wave DFT, vibronic spectroscopy, and real-time TDDFT spectra.
- **Zero hot-path `malloc`:** All kernel and driver temporaries come from `gdft_arena.h` or caller-owned buffers (`gdft_scratch.h`), keeping kernels pure, thread-safe, and free of global mutable state.

## Parallelism Architecture

- **Thread primitives (`include/gdft/gdft_parallel.h`):** Provides `gdft_tid()` for thread indexing, `FOR_EACH` dynamic atomic work-stealing and `FOR_EACH_STRIPED` deterministic static loops, `GDFT_CACHELINE` (128-byte) padding macros (`gdft_pad_dbl`, `gdft_pad_i32`) to eliminate false sharing across Apple Silicon and x86_64 cache lines, and `gdft_blas_single_thr()`.
- **BLAS/OpenMP oversubscription guard:** On macOS, a library constructor in `src/core/runtime.c` resolves `BLASSetThreading` dynamically and defaults Apple Accelerate to single-threaded execution so BLAS calls inside OpenMP regions never contend with active worker teams.

## Core Vertically Integrated Algorithms

- **SCF convergence (`src/drv/scf/diis.c`, `src/drv/scf/scf.c`, `src/scf/scf.c`):** Combines Barzilai-Borwein Spectral Projected Gradient Augmented DIIS (SPG-ADIIS) on the probability simplex with symmetrically equilibrated Pulay CDIIS, incremental Fock updates, complete-pivoting Cholesky density localization (`D = L L^T`) for DF-K, and occupied-orbital RI-K (`occ-RI-K`).
- **Vectorized XC and custom ML-XC (`src/xc/xc.c`, `src/integrals/becke.c`, `src/drv/grid.c`):** Evaluates densities and potentials with dual-ISA float64 SIMD (ARM64 NEON 2-wide and x86_64 AVX2/FMA3 4-wide) fused PBE and branchless spin-polarized B3LYP evaluators, pivoted-Cholesky occupied-orbital localization in `gdft_xc_vpot` with active-column run-length compaction, 4-GEMM XC response contractions, `CHUNK=128` Morton grid blocks, compact-support SSF weights (`a = 0.64`), SG-2 radial pruning, Komornicki-Fitzgerald translational invariance in XC Hessians, and `gdft_mlxc_cb` powering Python `gdft.define_xc_` and `gdft.ad.xc_param_grad`.
- **Schwarz-screened integrals, streaming RI-J, and L1-tiled DF (`src/integrals/shells.c`, `src/integrals/contract.c`, `src/integrals/metric.c`, `src/drv/dfit.c`):** Combines Schwarz-screened DF and 4-center shell loops with L1-tiled `gdft_df_coul`, analytical QQR-screened streaming direct-RI-J for both spherical and Cartesian shells, AutoAux basis generation, two-step pivoted Cholesky metric factorization, and a thread-local geometry-keyed 2-slot LRU DF cache.
- **Unified matrix-free Krylov engine (`src/scf/krylov.c`, `include/gdft/gdft_la.h`):** `gdft_krylov_davidson`, `gdft_krylov_bpcg`, and `gdft_krylov_lin` (with subspace recycling and BLAS-3 projections) unify iterative linear and eigenvalue solves across SCF stability (`src/drv/scf/stab.c`), GIAO-NMR (`src/drv/prop/nmr.c`), CPHF (`src/drv/hess/cphf.c`), and TD-DFT (`src/drv/td/`).
- **Pure BLAS-3 correlation and multireference (`src/drv/mp2/`, `src/drv/cc/`, `src/drv/mc/`):** Unified tiled BLAS-3 DF-MP2 energies, analytic gradients, and analytic Hessians (`gdft_exec_mp2_hess`, exposed in Python as `MP2.Hessian()`); direct DF-CCSD(T) and EOM-CCSD with cached symmetric/antisymmetric (`+` and `-`) DF-VVVV integrals, two-DGEMM `W_mbej` factorization, and opt-in GPU Ozaki dispatch via `gdft_gpu_default_dev()`; and Knowles-Handy string CI with BLAS-3 DF-CASSCF.
- **Arena-backed downstream drivers (`src/drv/{opt,solv,prop,pbc,embed}/`):** Redundant and multi-fragment `TRIC`, `GEDIIS`, `P-RFO`, `QST2`/`QST3`, `HPC` IRC, and `XL-BOMD`; spherical-harmonic `ddCOSMO`/`ddPCM` and `IEFPCM`/`CPCM`/`SMD`; GIAO `NMR`, `VCD`/`ROA`, `EPR`, Wigner `2n+1` hyperpolarizabilities, and `GVPT2`; `RSDF`/`IBZ` periodic GTOs; and in-memory `G4`/`CBS-QB3` composite thermochemistry.

## Extended Domain Subsystems

- **Correlated excited states and spectroscopy:** DF-ADC(2) (`src/drv/td/adc.c`), SOMF spin-orbit coupling (`src/drv/td/soc.c`), XMS-CASPT2 (`src/drv/mc/xms_caspt2.c`), CVS-EOM-CCSD XAS and RIXS (`src/drv/cc/eom.c`), and Sharp-Rosenstock/FFT vibronic spectra (`src/analysis/vibronic.c`).
- **Linear-scaling and semi-empirical engines:** GFN2-xTB (`src/drv/semi/xtb.c`), RIJCOSX chain-of-spheres exchange (`src/integrals/cosx.c`), local-domain SparseMap DLPNO-MP2 and DLPNO-CCSD(T) (`src/drv/mp2/mp2.c`, `src/drv/mp2/sparse_map.c`), and unified GPU FP64 dispatch across CUDA, ROCm, and Metal Ozaki emulation (`include/gdft/gdft_gpu.h`, `src/gpu/`).
- **Multiscale and periodic solids:** Polarizable Thole QM/MM and Huzinaga WF-in-DFT embedding (`src/drv/embed/embed.c`), plane-wave DFT with `gdft_fft` 3D FFTs, UPF, Kleinman-Bylander projectors, and arena-backed IBZ symmetry for arbitrary supercells (`src/drv/pbc/pw.c`, `src/drv/pbc/upf.c`), 3D DFPT (`src/drv/pbc/pbc_dfpt.c`), and G=0 wing-corrected periodic GW and BSE (`src/drv/pbc/pbc_posthf.c`).
- **Dynamics, MPI, relativistic methods, differentiable ML-XC, and front ends:** BO-AIMD, TD-NACV, and conical-intersection-safe FSSH (`src/drv/opt/md.c`), 2D block-cyclic MPI (`src/core/mpi_comm.c`), unified 4c-DCB quartet contraction and spinor/PCE-free X2C transforms (`src/drv/rel/`, `src/drv/rel/x2c_spinor.c`), C11 basis-parameter differentiation (`src/drv/ad_basis.c`), `e_x^HF` ML-XC hooks and reverse-mode AD (`ffi/python/gdft/ad.py`), thin pure-Python `gdft.g16` front end wrapping the PySCF-style `gdft` Python package (`ffi/python/gdft/`), and `gdft.units` with TREXIO, Molden, i-PI, and PLUMED interop (`ffi/python/gdft/units.py`, `ffi/python/gdft/interop.py`).
- **Intermolecular energy decomposition and real-space topology:** Density-fitted SAPT0, SAPT2+(3), and F-SAPT0 (`src/drv/eda/sapt.c`, `include/gdft/gdft_sapt.h`, `ffi/python/gdft/sapt.py`), ALMO-EDA, COV directional charge transfer, and ETS-NOCV (`src/drv/eda/almo.c`, `include/gdft/gdft_almo.h`, `ffi/python/gdft/almo.py`), and real-space QTAIM (Bader), ELF, and NCI topology analysis (`src/analysis/topology.c`, `include/gdft/gdft_topo.h`, `ffi/python/gdft/topology.py`).
- **Real-time TDDFT and nonlinear optical response:** Unitary 2nd-order Magnus and ETRS complex density propagation, broadband absorption and HHG spectra via `gdft_fft1d`, and Velocity-Verlet Ehrenfest nuclear dynamics (`src/drv/td/rttddft.c`, `include/gdft/gdft_rttddft.h`, `ffi/python/gdft/rttddft.py`), alongside Krylov-backed static and dynamic quadratic and cubic hyperpolarizabilities (SHG, EOPE, and static gamma), gauge-invariant optical rotation (ORD), two-photon absorption (TPA), ECD, and MCD Faraday B-terms (`src/drv/td/nlr.c`, `include/gdft/gdft_nlr.h`, `ffi/python/gdft/nlr.py`).
- **Wannier functions, topological invariants, and correlated solids:** Marzari-Vanderbilt MLWF disentanglement and spread minimization, Wannier band interpolation, King-Smith-Vanderbilt Berry polarization, Born effective charges, clamped-ion piezoelectric tensors, FHS Berry curvature and Chern numbers, Wilson-loop Z2 invariants, and Kubo anomalous Hall conductivity (`src/drv/pbc/wannier.c`, `include/gdft/gdft_wannier.h`, `ffi/python/gdft/pbc/wannier.py`), alongside rotationally invariant Dudarev and Liechtenstein DFT+U/U+V, linear-response Hubbard U, Schmidt-bath FCI periodic DMET, and DIIS-accelerated ED Matsubara DMFT (`src/drv/pbc/corr_solid.c`, `include/gdft/gdft_corr_solid.h`, `ffi/python/gdft/pbc/corr_solid.py`).

## Verification

- Fast in-memory C tests: `ctest --test-dir build --output-on-failure -j`
- Fast in-memory Python FFI contract tests: `uv run pytest tests/ -q`
- Full adversarial trace and PySCF oracle matrix across core, intermediate, and frontier tiers: `uv run python -m matrix --out <dir>`
