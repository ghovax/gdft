# Public C API

All public symbols are declared in `include/gdft.h` with `gdft_` prefixes and standard C11/stdint types (`int64_t`, `float`, `double`, `void *`).

## Naming Conventions

- `nao`, `naux`, `nocc`, `nvirt`, `natom`, `nsh`, `npts`, `nspin`, `nch`, `nthreads`: standard dimension and thread counts
- `dm`, `mo`, `ovlp`, `fock`, `grad`, `hess`, `xyz`, `tol`, `evals`, `res`, `occ`: compact physical and linear-algebra quantities
- `_f` / `_d` suffixes denote `float` (FP32) and `double` (FP64) variants where both precisions exist (for example `gdft_scf_diag_f`, `gdft_scf_diag_d`).

## BLAS/LAPACK ABI

Functions accepting `const void *blas` expect a pointer to `Blas` (`include/gdft/gdft_blas.h`) populated with ILP64 CBLAS (`dgemm`, `sgemm`, `dsyrk`, `ssyrk`, `ssyr2k`) and Fortran LAPACK (`dsyevd`, `ssyevd`, `dpotrf`, `dtrtri`, `dgesv`, `sgetrf`, `sgetrs`) entry points.
