# `gdft` Architecture, Numerics, and Performance

`gdft` compiles into a single shared C11 library (`libgdft`) with one umbrella header (`include/gdft.h`, per-module headers under `include/gdft/`) and zero external runtime dependencies beyond `libm`, OpenMP, and a caller-supplied `gdft_blas` table (`include/gdft/gdft_blas.h`).

## Module Map (`src/`)

| Module | Scope |
| --- | --- |
| `runtime.c` | Thread-local arena (`gdft_arena_mark`/`gdft_take`/`gdft_arena_free`), scratch allocator (`gdft_scr`), grouped reductions |
| `basis.c` | GTO basis plan construction, grid screening, and contracted basis evaluation |
| `chem.c` | D3/D4/three-body dispersion, gCP, Lindh model Hessian, point-group symmetry operations |
| `pgroup.c` | Point group, standard orientation, framework group, irreps, symmetry adapted function counts, rotational constants |
| `integrals/shells.c` | `libcint` shell-loop drivers (1e, 2e, 3c, Schwarz-screened 3c derivatives, nuclear/charge potentials) |
| `integrals/contract.c` | Coulomb/exchange contractions, packed triangle unpacking, metric inverse factors |
| `integrals/metric.c` | Equilibrated double-precision Cholesky metric factorization and triangular solves |
| `integrals/dfhess.c` | Density-fitted analytic second derivatives (2- and 3-center channels, metric response) |
| `integrals/fmm.c` | Fast multipole octree traversal, interaction lists, harmonic translations, multipole fields |
| `integrals/ecp.c` | Effective core potential radial/angular integrals, gradients, and Hessians |
| `integrals/x2c.c` | Scalar X2C relativistic decoupling transform |
| `integrals/becke.c` | Becke atomic grid partitioning weights |
| `xc.c` | Molecular grid quadrature, Slater/PW92/PBE/VV10 kernels, XC nuclear Hessian, TD-DFT response contractions |
| `xcfxc.c` | Spin-resolved first and second derivatives of the built-in Slater, PBE and B3LYP kernels, vectorized over points |
| `scf.c` | Orthogonalization, diagonalization, density build, orbital gradient, Pulay DIIS, ROKS, level shifting |
| `pcm.c` | PCM cavity switching, single/double-layer operators, linear solve, nuclear forces and Hessians |
| `nddo.c` | NDDO/PM7 semiempirical integrals, multipoles, Fock assembly, DIIS, SCF, gradients, stability |
| `analysis/{props,vib,stab}.c` | Moments, Mulliken/Lowdin/stockholder/CHELPG charges, NMR shielding, polarizability, vibrations, thermochemistry, stability |
| `gbs.c` | Reader of Gaussian general basis input; the shipped sets live in `basis/` |
| `trc/` | Opt-in span and counter tracer with Perfetto JSON export |
| `ckpt/` | Binary checkpoint and Gaussian formatted checkpoint |
| `excited.c` | Block-Davidson TDA/RPA solver, batched MO exchange, excited-state gradients and NACs |
| `geom.c` | Block-Krylov CPKS solver, derivative/Hessian projections, internal coordinates, BFGS/IRC/GSM/NEB steps |
| `drv/` | Molecular drivers (`gdft_drv.h`): basis setup, grid, effective core potential quadrature (`ecpq.c`), SAD guess, SCF, density fitting, gradients, TDA/RPA and excited gradients, redundant-internal-coordinate optimizer (`ic.c`, `opt.c`), checkpoint state; libcint and libxc arrive as function pointers |

## Numerics and Memory Model

- **Single precision by default**: Density, Fock, XC grid, response, and geometry arrays use `float` (`float32`). Double precision (`double`) is confined to `libcint` tables, `libxc` evaluations, metric factorizations, and tight SCF (`gdft_scf_*_d`).
- **Atomic units**: All coordinates, energies, gradients, and Hessians are in Bohr and Hartree.
- **LAPACK layout**: `gdft_linalg.h` wraps row-major symmetric eigendecomposition (`ssyevd`/`dsyevd`) using the lower triangle and returning eigenvectors as rows.
- **Zero hot-path `malloc`**: All kernel temporaries come from `gdft_arena.h` or caller-owned buffers (`gdft_scr`), keeping kernels pure, thread-safe, and free of global mutable state.

## Performance and Validation

- **Batched & screened kernels**: MO exchange (`excited.c`), Krylov/Davidson subspaces (`geom.c`, `excited.c`), and DF-Hessian channels (`integrals/dfhess.c`) batch contractions for cache locality; Schwarz bounds screen 3-center derivative blocks.
- **Parallel validation & benchmarking**:
  - Run all CTest executables in parallel: `ctest --test-dir build --output-on-failure -j`
  - Run the parallel C kernel benchmark: `./build/gdft_bench` (`--quick` default, `--full` on compute nodes).
