# `gdft` Architecture, Numerics, and Performance

`gdft` compiles into a single shared C11 library (`libgdft`) with one umbrella header (`include/gdft.h`, per-module headers under `include/gdft/`) and zero external runtime dependencies beyond `libm`, OpenMP, and a caller-supplied `gdft_blas` table (`include/gdft/gdft_blas.h`).

## Module Map (`src/`)

| Module | Scope |
| --- | --- |
| `core/runtime.c` | Thread-local arena (`gdft_arena_mark`/`gdft_take`/`gdft_arena_free`), scratch allocator (`gdft_scr`), grouped reductions |
| `core/basis.c` | GTO basis plan construction, grid screening, and contracted basis evaluation |
| `core/chem.c` | D3/D4/three-body dispersion, gCP, Lindh model Hessian, point-group symmetry operations |
| `sym/{pgroup,sym_map}.c` | Point group, standard orientation, framework group, irreps, symmetry adapted function counts, rotational constants |
| `integrals/shells.c` | `libcint` shell-loop drivers (1e, 2e, 3c, Schwarz-screened 3c derivatives, nuclear/charge potentials) |
| `integrals/contract.c` | Coulomb/exchange contractions, packed triangle unpacking, metric inverse factors |
| `integrals/metric.c` | Equilibrated double-precision Cholesky metric factorization and triangular solves |
| `integrals/dfhess.c` | Density-fitted analytic second derivatives (2- and 3-center channels, metric response) |
| `integrals/fmm.c` | Fast multipole octree traversal, interaction lists, harmonic translations, multipole fields |
| `integrals/ecp.c` | Effective core potential radial/angular integrals, gradients, and Hessians |
| `integrals/x2c.c` | Scalar X2C relativistic decoupling transform |
| `integrals/becke.c` | Becke atomic grid partitioning weights |
| `xc/xc.c` | Molecular grid quadrature, Slater/PW92/PBE/VV10 kernels, XC nuclear Hessian, TD-DFT response contractions |
| `xc/xcfxc.c` | Spin-resolved first and second derivatives of the built-in Slater, PBE and B3LYP kernels, vectorized over points |
| `scf/{scf,scf_ctrl,krylov}.c` | Orthogonalization, diagonalization, density build, orbital gradient, Pulay DIIS, ROKS, level shifting |
| `scf/pcm.c` | PCM cavity switching, single/double-layer operators, linear solve, nuclear forces and Hessians |
| `scf/nddo.c` | NDDO/PM7 semiempirical integrals, multipoles, Fock assembly, DIIS, SCF, gradients, stability |
| `analysis/{props,vib,resp,stab}.c` | Moments, Mulliken/Lowdin/stockholder/CHELPG charges, NMR shielding, polarizability, vibrations, thermochemistry, stability |
| `core/gbs.c` | Reader of Gaussian general basis input; the shipped sets live in `basis/` |
| `trc/` | Opt-in span and counter tracer with Perfetto JSON export |
| `ckpt/` | Binary checkpoint and Gaussian formatted checkpoint |
| `pgauss/` | Native arena-backed C11 parsers (`core/`, `chem/`, `ckpt/`, `inp/`, `log/`, `sym/`, `data/pgauss/`) for Gaussian logs, formatted checkpoints, cubes, `.npz` archives, `.gjf` inputs, route lines, GIC formulas, Molfiles/SDFs, and orbital/point-group symmetry |
| `scf/excited.c` | Block-Davidson TDA/RPA solver, batched MO exchange, and excited-state gradients |
| `geom/geom.c` | Block-Krylov CPKS solver, derivative/Hessian projections, internal coordinates, BFGS/IRC/GSM/NEB steps |
| `analysis/{diel,boys,coupling,gmo}.c` | Shimazaki RPA dielectric function and DDH parameterization, Foster-Boys localization, DIPRO fragment electronic coupling, and GMO fragment kernels |
| `drv/` | Molecular drivers (`gdft_drv.h`): basis setup, grid, effective core potential quadrature (`ecpq.c`), SAD guess, SCF, density fitting, gradients, TDA/RPA and excited gradients, subsystem trees (`scf/`, `opt/`, `hess/`, `td/`, `mp2/`, `cc/`, `solv/`, `prop/`, `disp/`), redundant-internal-coordinate optimizer (`opt/ic.c`, `opt/opt.c`), checkpoint state; libcint and libxc arrive as function pointers |

## Numerics and Memory Model

- **Double precision (`float64`) everywhere on CPU**: Density, Fock, XC grid, response, post-HF, solvation, and geometry arrays use `double` (`float64`) across CPU kernels. Intentional `float32` exceptions are confined to the Apple Metal / WebGPU FP32 GPU backend (`src/gpu/`) and the heuristic SCF controller MLP weights (`src/scf/scf_ctrl.c`).
- **Atomic units**: All coordinates, energies, gradients, and Hessians are in Bohr and Hartree.
- **LAPACK layout**: `gdft_linalg.h` wraps row-major symmetric eigendecomposition (`ssyevd`/`dsyevd`) using the lower triangle and returning eigenvectors as rows.
- **Zero hot-path `malloc`**: All kernel temporaries come from `gdft_arena.h` or caller-owned buffers (`gdft_scr`), keeping kernels pure, thread-safe, and free of global mutable state.

## Performance and Validation

- **Batched & screened kernels**: MO exchange (`scf/excited.c`), Krylov/Davidson subspaces (`scf/krylov.c`, `scf/excited.c`), and DF-Hessian channels (`integrals/dfhess.c`) batch contractions for cache locality; Schwarz bounds screen 3-center derivative blocks.
- **Parallel validation & benchmarking**:
  - Run all CTest executables in parallel: `ctest --test-dir build --output-on-failure -j`
  - Run the 155-case molecular suite: `./build/test_mol` (`--threads N`, `--trace-dir dir` on compute nodes).

## Algorithmic Breakthroughs

- **Occupied-orbital RI-K (`occ-RI-K`)**: `gdft_df_occ_rik_d` in `src/scf/scf.c` evaluates exact occupied-occupied and occupied-virtual exchange blocks in `O(N_aux N N_occ^2)` during intermediate SCF cycles and refreshes exact full-AO exchange once at convergence so virtual orbital energies remain exact.
- **AutoAux and Two-Step Pivoted Cholesky**: `gdft_autoaux_build` in `src/core/gbs.c` generates Stoychev-Auer-Neese even-tempered auxiliary bases automatically when curated auxiliary elements are absent, and `gdft_cd_twostep` plus `gdft_df_res_diag` in `src/integrals/metric.c` provide error-controlled pivoted Cholesky factorization and DF residual diagonal auditing.
- **SSF Compact-Support Weights and SG-2 Radial Pruning**: `src/integrals/becke.c` uses the C^2-smooth Stratmann-Scuseria-Frisch polynomial (`a = 0.64`) uniformly across weights, first derivatives, and second derivatives; `src/drv/grid.c` adds an intermediate 50-point Lebedev transition zone.
- **Float64 CPHF with BLAS-3 Projection and Krylov Recycling**: `src/drv/hess/cphf.c` enforces float64 residual tolerances (`1e-9` for SCF Hessians and `1e-11` for correlated Hessians), evaluates reduced-matrix and RHS projections via BLAS-3 `dgemm`, and recycles converged Krylov subspaces across sequential solves.
- **Direct DF-CCSD(T) with OpenMP BLAS-3 Triples**: `src/drv/cc/cc.c` eliminates dense `m^4` ERI and `v^4` ladder tensors during CCSD/CCSD(T) iterations, contracting the particle-particle ladder directly from 3-index MO factors and parallelizing `(T)` via OpenMP BLAS-3 `dgemm`.
- **Incremental Fock Builds and QQR Shell Extents**: `src/drv/scf/scf.c` builds Coulomb and COSX exchange incrementally from `Delta D` with periodic and norm-drop full refreshes; `src/integrals/shells.c` provides `gdft_shell_extents` and `gdft_qqr_bound`.
- **Thread-Local Geometry-Keyed DF Cache**: `src/drv/dfit.c` caches factored metrics and 3-center tensors in a thread-local 2-slot LRU cache keyed by exact geometry, basis, and tolerance hashes, with `atexit` cleanup for zero leaks.
- **Dynamics, Solvation, and Seminumerical Response**: `src/drv/opt/md.c` implements Niklasson `XL-BOMD` dissipative Verlet density propagation (`K = 5`), `src/scf/pcm.c` and `src/drv/solv/solv.c` provide linear-scaling spherical-harmonic `ddCOSMO`/`ddPCM` with smooth `C^2` analytic gradients/Hessians alongside Jacobi-BiCGSTAB PCM (`gdft_pcm_solve_iter`), and `src/integrals/cosx.c` provides batched response exchange (`gdft_cosx_tk_batch`) wired into CPHF, stability, TDDFT, and GIAO-NMR.
- **Abelian `SOAO` Symmetry Blocking and `MARI-J` FMM**: `src/sym/pgroup.c`, `src/scf/scf.c`, `src/drv/hess/cphf.c`, and `src/xc/xc.c` exploit Abelian `SOAO` block-diagonalization and symmetry-reduced XC wedges; `src/integrals/fmm.c` is wired as `MARI-J` far-field Coulomb in SCF, gradients, and Hessians; `src/xc/xc.c` enforces Komornicki-Fitzgerald exact translational invariance in XC Hessians.
- **Second-Order SCF, Post-HF Local/Reduced Scaling, and Excited States**: `src/drv/scf/{guess,qc}.c` add `SAP` initial guesses and `TRAH` second-order SCF; `src/drv/mp2/mp2.c` adds minimax `LT-DF-MP2` and PAO/PNO `DLPNO-MP2`; `src/drv/cc/cc.c` adds `FNO-CCSD(T)`, `ISDF`/`THC-CCSD(T)`, and `DLPNO-CCSD(T0)`; `src/drv/mc/cas.c` uses Knowles-Handy string CI and 2nd-order Augmented Hessian CASSCF; `src/drv/td/` adds `TDDFT-ris` and symmetry-blocked Davidson.
- **Spectroscopy, Optimization, Periodic, and Composite Workflows**: `src/drv/prop/{vcd_roa,field_fd,vib_ext}.c` implement analytic GIAO `VCD`/`ROA`, Wigner `2n+1` analytic hyperpolarizabilities, and symmetry-reduced dual-level `GVPT2`; `src/drv/opt/` and `src/geom/geom.c` implement multi-fragment `TRIC`, `GEDIIS`, `P-RFO` with Bofill TS updates, `QST2`/`QST3`, and Hratchian-Schlegel `HPC` IRC; `src/drv/pbc/pbc.c` implements `RSDF` and `IBZ` k-point folding; `src/drv/embed/comp.c` implements in-memory `G4` and `CBS-QB3` composite thermochemistry.
