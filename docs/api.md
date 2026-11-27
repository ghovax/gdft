# `libgdft` Public C API (`include/gdft.h`)

All exported symbols live in `include/gdft.h` with `gdft_` prefixes and standard C11/`<stdint.h>` types (`int64_t`, `float`, `double`, `void *`).

## Identifier Conventions

| Token | Meaning |
| --- | --- |
| `nao`, `naux`, `nocc`, `nvirt` | Atomic orbitals, auxiliary functions, occupied/virtual orbitals |
| `natom`, `nsh`, `npts`, `nspin`, `nch` | Atoms, shells, grid points, spin channels, response channels |
| `nprim`, `prim0`, `nctr`, `c0`, `nfn`, `fn0` | Primitive/contraction counts and offsets |
| `dm`, `mo`, `ovlp`, `fock`, `evals`, `occ` | Density, MO coefficients, overlap, Fock, eigenvalues, occupations |
| `xyz`, `grad`, `hess`, `vpot`, `res`, `sol` | Coordinates, gradient, Hessian, potential, residual, solution |
| `tol`, `flr`, `niter`, `nthreads` | Tolerance, floor, iteration count, OpenMP thread count |
| `_f` / `_d` | Single-precision (`float`) vs double-precision (`double`) kernel variants |

## `gdft_blas` ABI Contract (`include/gdft/gdft_blas.h`)

Functions taking `const void *blas` expect a pointer to `gdft_blas` populated with ILP64 (`int64_t` integer arguments) CBLAS and Fortran LAPACK entry points:

- **CBLAS**: `dgemm`, `sgemm`, `dsyrk`, `ssyrk`, `ssyr2k` (row-major `ROW_MAJOR = 101`, `NO_TRANS = 111`, `TRANS = 112`, `UPPER = 121`, `LOWER = 122`)
- **LAPACK**: `dsyevd`, `ssyevd`, `dpotrf`, `dtrtri`, `dgesv`, `sgetrf`, `sgetrs`
- **Optional threading hooks**: `set_threads`, `get_threads` (may be `NULL` when caller manages BLAS threads externally)
