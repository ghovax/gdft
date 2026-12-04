# Performance

## Compiler flags

- The kernels build with `-O3`, the native architecture flag, `-fno-math-errno`, `-fno-trapping-math`, `-fno-signed-zeros` and `-fassociative-math`.
- `-ffast-math` is not used: its finite-math part deletes the `isfinite` guards of the metric factorization and the zero guard of the basis kernel, and its reciprocal part breaks the tight rounding the optimizer needs.
- `src/integrals/metric.c`, `src/drv/opt/opt.c`, `src/drv/opt/ic.c`, and `src/drv/opt/hess.c` also keep the written order of operations.
- `libgdft` builds with link-time optimization (`GDFT_LTO`), `-fno-semantic-interposition` and, on Linux, `-Wl,-Bsymbolic-functions`.
- Hidden visibility is not used, because the public functions carry no export annotation.

## Threads

- On a dual-socket node, bind the team to one socket: `OMP_PROC_BIND=close OMP_PLACES=cores`.
- Both variables must be set before the process starts, because the OpenMP runtime reads them when it loads.
- `gdft_job_run` caps the team at 4 threads below 48 orbitals and at 8 below 96, and restores the caller's setting. `GDFT_PGO` defaults to `auto` in `CMakeLists.txt`.

## Profile-guided build

- Configure with `-DGDFT_PGO=generate` and build.
- Train on one thread (`OMP_NUM_THREADS=1`, `test_mol --threads 1`) with the cases `benzene_force_b3lyp`, `benzene_td_rpa_b3lyp` and `benzene_sp_pbe0`; with many threads the shared profile counters contend and the run appears to hang.
- With clang, merge the raw profiles first: `llvm-profdata merge -o build/pgo/default.profdata build/pgo/*.profraw`.
- Reconfigure the same build directory with `-DGDFT_PGO=use` and build again.

## Linux OpenBLAS and NUMA Locality

- `app/g16/main.c` caps OpenBLAS to 1 thread by default on Linux (`openblas_set_num_threads(1)`) so BLAS worker pthreads never oversubscribe active OpenMP teams; large out-of-region LAPACK and BLAS-3 calls (`dpotrf`, `dsyevd`, `dgemm`) temporarily scale BLAS threads and restore them on return.
- Large density-fitting and XC scratch tensors use parallel NUMA first-touch initialization (`gdft_unpack_df` in `src/integrals/contract.c`, per-thread zeroing in `src/scf/scf.c` and `src/xc/xc.c`) and L2/L3-resident block sizes (`TRSM_NB=64` in `src/integrals/metric.c`, `INT_BYTES=16 MB` in `src/drv/hess/hess.c`) to reduce cross-socket traffic and minor page faults on dual-socket EPYC nodes.
