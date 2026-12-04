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
| `scf/excited.c` | Block-Davidson TDA/RPA solver, batched MO exchange, and excited-state gradients |
| `geom/geom.c` | Block-Krylov CPKS solver, derivative/Hessian projections, internal coordinates, BFGS/IRC/GSM/NEB steps |
| `analysis/{diel,boys,coupling,gmo}.c` | Shimazaki RPA dielectric function and DDH parameterization, Foster-Boys localization, DIPRO fragment electronic coupling, and GMO fragment kernels |
| `drv/` | Molecular drivers (`gdft_drv.h`): basis setup, grid, effective core potential quadrature (`ecpq.c`), SAD guess, SCF, density fitting, gradients, TDA/RPA and excited gradients, subsystem trees (`scf/`, `opt/`, `hess/`, `td/`, `mp2/`, `cc/`, `solv/`, `prop/`, `disp/`), redundant-internal-coordinate optimizer (`opt/ic.c`, `opt/opt.c`), checkpoint state; libcint and libxc arrive as function pointers |

## Numerics and Memory Model

- **Single precision by default**: Density, Fock, XC grid, response, and geometry arrays use `float` (`float32`). Double precision (`double`) is confined to `libcint` tables, `libxc` evaluations, metric factorizations, and tight SCF (`gdft_scf_*_d`).
- **Atomic units**: All coordinates, energies, gradients, and Hessians are in Bohr and Hartree.
- **LAPACK layout**: `gdft_linalg.h` wraps row-major symmetric eigendecomposition (`ssyevd`/`dsyevd`) using the lower triangle and returning eigenvectors as rows.
- **Zero hot-path `malloc`**: All kernel temporaries come from `gdft_arena.h` or caller-owned buffers (`gdft_scr`), keeping kernels pure, thread-safe, and free of global mutable state.

## Performance and Validation

- **Batched & screened kernels**: MO exchange (`scf/excited.c`), Krylov/Davidson subspaces (`scf/krylov.c`, `scf/excited.c`), and DF-Hessian channels (`integrals/dfhess.c`) batch contractions for cache locality; Schwarz bounds screen 3-center derivative blocks.
- **Parallel validation & benchmarking**:
  - Run all CTest executables in parallel: `ctest --test-dir build --output-on-failure -j`
  - Run the 155-case molecular suite: `./build/test_mol` (`--threads N`, `--trace-dir dir` on compute nodes).
