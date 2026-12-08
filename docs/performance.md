# Performance

## Compiler Flags

- Kernels build with `-O3`, the native architecture flag, `-fno-math-errno`, `-fno-trapping-math`, `-fno-signed-zeros`, and `-fassociative-math`.
- `-ffast-math` is not used: its finite-math part deletes the `isfinite` guards of metric factorization and the zero guard of basis evaluation, and its reciprocal approximation breaks optimizer rounding.
- `src/integrals/metric.c`, `src/drv/opt/opt.c`, `src/drv/opt/ic.c`, and `src/drv/opt/hess.c` preserve the written order of floating-point operations.
- `libgdft` builds with link-time optimization (`GDFT_LTO`), `-fno-semantic-interposition`, and, on Linux, `-Wl,-Bsymbolic-functions`.
- Hidden symbol visibility is not used, because public functions carry no export annotation.

## Threading, Cache Locality, and BLAS Dispatch

- **Shared parallelism layer (`include/gdft/gdft_parallel.h`):** Exposes `gdft_tid()` for thread-local slot indexing, `GDFT_CACHELINE` (128 bytes) and `gdft_pad_dbl`/`gdft_pad_i32` to prevent false sharing on Apple Silicon and x86_64 cache lines, `FOR_EACH` dynamic atomic work-stealing, `FOR_EACH_STRIPED` deterministic loops, and `gdft_blas_single_thr()`.
- **Apple Accelerate single-threaded default (`src/core/runtime.c`):** Dynamically resolves `BLASSetThreading` in a library constructor and defaults Accelerate to single-threaded mode so BLAS calls inside OpenMP regions never oversubscribe CPU cores.
- **Linux OpenBLAS and NUMA binding:** On dual-socket compute nodes, bind OpenMP threads to sockets with `OMP_PROC_BIND=close OMP_PLACES=cores` and `OMP_WAIT_POLICY=PASSIVE` alongside `OPENBLAS_NUM_THREADS=1` (set before process launch so the OpenMP runtime reads them at startup).
- **Zero hot-path allocations:** Hot kernels and drivers allocate all scratch buffers from `gdft_arena.h` and `gdft_scratch.h`, using parallel first-touch initialization on large DF and XC scratch tensors to reduce minor page faults and cross-socket traffic.

## Profile-Guided Build

- Configure with `-DGDFT_PGO=generate` and build (`GDFT_PGO` defaults to `auto` in `CMakeLists.txt`).
- Train on one thread (`OMP_NUM_THREADS=1`) against representative CTest or matrix workloads so shared profile counters do not contend.
- With Clang, merge raw profiles first: `llvm-profdata merge -o build/pgo/default.profdata build/pgo/*.profraw`.
- Reconfigure the same build directory with `-DGDFT_PGO=use` and rebuild.

## Hot-Path Algorithmic Design

- **Fused SIMD XC and factored GGA (`src/xc/xc.c`, `src/integrals/becke.c`, `src/drv/grid.c`):** Fused ARM64 NEON and x86_64 AVX2/FMA grid loops paired with factored GGA `blk_dens` contractions, compact-support SSF weights (`a = 0.64`), and SG-2 radial pruning minimize memory bandwidth and grid point counts.
- **L1-tiled DF Coulomb and Schwarz screening (`src/integrals/contract.c`, `src/integrals/shells.c`):** `gdft_df_coul` tiles Coulomb contractions for L1 residency while Schwarz bounds and QQR shell extents screen 3-center and 4-center shell blocks without size-threshold solver forks.
- **SCF Exchange and Acceleration (`src/scf/scf.c`, `src/drv/scf/scf.c`, `src/drv/scf/diis.c`):** `gdft_df_occ_rik_d` evaluates occupied-block exchange in `O(N_aux N N_occ^2)` during SCF cycles, incremental `Delta D` builds avoid redundant full contractions, and SPG-ADIIS blended with equilibrated Pulay CDIIS stabilizes convergence without ad-hoc iteration guards.
- **Unified Matrix-Free Krylov Engine (`src/scf/krylov.c`):** `gdft_krylov_davidson`, `gdft_krylov_bpcg`, and `gdft_krylov_lin` execute BLAS-3 subspace projections and cross-solve subspace recycling across stability, GIAO-NMR, CPHF, and TD-DFT.
- **Pure BLAS-3 Post-HF and Multireference (`src/drv/mp2/`, `src/drv/cc/`, `src/drv/mc/`):** Direct DF-MP2 and DF-CCSD(T) stream 3-index MO factors through OpenMP BLAS-3 `dgemm` without dense `m^4` or `v^4` tensors, and DF-CASSCF runs Knowles-Handy string CI with BLAS-3 orbital transformations.
- **Cross-Stage Reuse and GPU Offload (`src/drv/dfit.c`, `src/gpu/`):** Thread-local geometry-keyed DF caching avoids repeated integral rebuilds across chained stages, while `gdft_gpu_ops` and `GPU_BACKENDS[]` offload dense BLAS-3, XC, DF-J/K, MP2, and response contractions with batched Ozaki FP64 DGEMM on Metal, CUDA, HIP, and WebGPU.

## Profiling and Trace-Driven Diagnostics

- Record full C-level spans across all threads with `gdft.trace` (`gdft_trc_start`, `gdft_trc_file`) or `g16 --trace=out.json`, inspect hotspots via `matrix.hotspots(...)`, and run cluster timings on compute nodes via Slurm rather than thermally constrained laptops.
