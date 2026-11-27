# Architecture

`gdft` compiles into a single shared library (`libgdft`) with one public header (`include/gdft.h`) and zero runtime dependencies outside C11, `libm`, OpenMP, and a caller-supplied `Blas` table (`include/gdft/gdft_blas.h`).

## Source Modules (`src/`)

- `runtime.c`: Thread-local arena, scratch allocator, and grouped reductions
- `basis.c`: GTO basis screening and grid evaluation
- `chem.c`: Dispersion (D3/D4, three-body), gCP, Lindh model Hessian, symmetry
- `integrals/shells.c`: `libcint` shell-loop drivers for 1e, 2e, 3c, and nuclear derivatives
- `integrals/contract.c`: Coulomb/exchange contractions and metric inverse factors
- `integrals/df_hess.c`: Density-fitted analytic second derivatives
- `integrals/fmm.c`: Fast multipole tree traversal and harmonic translations
- `integrals/ecp.c`: Effective core potential integrals and derivatives
- `integrals/x2c.c`: Scalar X2C relativistic transform
- `integrals/becke.c`: Becke atomic grid partitioning
- `xc.c`: Grid quadrature, LDA/GGA/MGGA kernels, VV10, nuclear XC Hessian, and TD-DFT kernel contractions
- `scf.c`: Orthogonalization, diagonalization, density assembly, orbital gradient, DIIS, ROKS, level shift
- `pcm.c`: PCM cavity surface switching, operators, forces, and Hessians
- `nddo.c`: NDDO/PM7 semiempirical integrals, Fock, SCF, DIIS, gradients, and stability
- `analysis.c`: Moments, population charges, NMR shielding, polarizability, vibrations, thermochemistry, stability
- `excited.c`: Block-Davidson TDA/RPA solver, MO exchange, excited-state gradients
- `geom.c`: Krylov CPKS solver, Hessian projection, internal coordinates, IRC/GSM/NEB steps

## Memory and ABI Discipline

- Hot-path temporaries come from `gdft_arena.h` (`gdft_arena_mark`, `gdft_take`, `gdft_arena_release`) and `gdft_scratch.h`.
- Kernels are pure functions taking caller-allocated buffers, dimensions, a `Blas *` table where BLAS/LAPACK is needed, and a thread count, returning `0` on success.
