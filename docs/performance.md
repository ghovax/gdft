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
- **Zero hot-path allocations and `peak_rss_mb` discipline:** Hot kernels and drivers allocate all scratch buffers from `gdft_arena.h` and `gdft_scratch.h`, using parallel first-touch initialization and streaming tiled contractions to bound `peak_rss_mb` across core, intermediate, and frontier system sizes without size-threshold or cache-vs-direct fallback forks.

## Profile-Guided Build

- Configure with `-DGDFT_PGO=generate` and build (`GDFT_PGO` defaults to `auto` in `CMakeLists.txt`).
- Train on one thread (`OMP_NUM_THREADS=1`) against representative CTest or matrix workloads so shared profile counters do not contend.
- With Clang, merge raw profiles first: `llvm-profdata merge -o build/pgo/default.profdata build/pgo/*.profraw`.
- Reconfigure the same build directory with `-DGDFT_PGO=use` and rebuild.

## Hot-Path Algorithmic Design

- **Dual-ISA SIMD XC and 4-GEMM XC response (`src/xc/xc.c`, `src/integrals/becke.c`, `src/drv/grid.c`):** Dual-ISA float64 SIMD (ARM64 NEON 2-wide and x86_64 AVX2/FMA3 4-wide) fused PBE (`pbe_xc_unpol`, `pbe_xc_spin`) and branchless spin-polarized B3LYP (`b3lyp_spin`) evaluators pair with pivoted-Cholesky occupied-orbital localization in `gdft_xc_vpot`, active-column run-length compaction, fused two-spin potential contractions, 4-GEMM XC response contractions for CPHF and TD-DFT, `CHUNK=128` Morton grid blocks for L2 cache residency, compact-support SSF weights ($a = 0.64$), and SG-2 radial pruning.
- **Streaming QQR RI-J and RIJCOSX (`src/integrals/contract.c`, `src/integrals/shells.c`, `src/integrals/cosx.c`, `src/drv/dfit.c`):** L1-tiled `gdft_df_coul` and streaming direct-RI-J combine Schwarz bounds with exact analytical QQR screening for both spherical (`5d/7f`) and Cartesian (`6d/10f`) shells, avoiding full 3-center tensor materialization on large systems, while seminumerical `RIJCOSX` (`gdft_cosx_init`, `gdft_cosx_acc`) accelerates hybrid exchange with equilibrated DIIS convergence and zero size-threshold solver forks.
- **SCF Exchange and Acceleration (`src/scf/scf.c`, `src/drv/scf/scf.c`, `src/drv/scf/diis.c`):** Exact complete-pivoting Cholesky localization of the density matrix ($D = L L^T$) replaces $O(N^3)$ eigendecomposition in SCF DF-K, paired with hoisted per-block active AO row plans (`gdft_df_ex_f`, `gdft_df_ex_pair`), merged single-spin chunk `dsyrk` calls, occupied-block `gdft_df_occ_rik_d`, incremental $\Delta D$ builds, and SPG-ADIIS blended with equilibrated Pulay CDIIS.
- **Unified Matrix-Free Krylov Engine (`src/scf/krylov.c`):** `gdft_krylov_davidson`, `gdft_krylov_bpcg`, and `gdft_krylov_lin` execute BLAS-3 subspace projections and cross-solve subspace recycling across stability, GIAO-NMR, CPHF, and TD-DFT.
- **Unified 4c-DCB Quartet Contraction (`src/drv/rel/`):** Relativistic 4-component Dirac-Coulomb-Breit Fock assembly runs one unified quartet contraction path across all problem sizes, eliminating direct-evaluation fallback branches and arbitrary memory caps.
- **Unified Tiled DF-MP2 and Pure BLAS-3 Post-HF (`src/drv/mp2/`, `src/drv/cc/`, `src/drv/mc/`):** Unified tiled batching drives DF-MP2 energies, analytic gradients, and analytic Hessians (`gdft_exec_mp2_hess`, `MP2.Hessian()`) through OpenMP BLAS-3 `dgemm` with bounded `peak_rss_mb`; SparseMap DLPNO-MP2 and DLPNO-CCSD(T) exploit local orbital domains; DF-CCSD(T) caches symmetric and antisymmetric (`+` and `-`) DF-VVVV integrals within a bounded scratch budget with fused L1-resident pair packing, factors `W_mbej` into two DGEMMs with low-rank DF Coulomb intermediates, and tiles standalone DGEMMs across OpenMP threads when BLAS is single-threaded; and DF-CASSCF runs Knowles-Handy string CI with BLAS-3 orbital transformations.
- **Cross-Stage Reuse and GPU Offload (`src/drv/dfit.c`, `src/gpu/`):** Thread-local geometry-keyed DF caching avoids repeated integral rebuilds across chained stages, while `gdft_gpu_ops`, `GPU_BACKENDS[]`, and opt-in `gdft_gpu_default_dev` / `gdft_gpu_set_default_dev` dispatch dense BLAS-3, XC, DF-J/K, MP2, response, and DF-CCSD VVVV ladder contractions using adaptive K-blocked Ozaki FP64 `gdft_gpu_ozaki_dgemm` and cache-tiled `gdft_gpu_dsyrk_ozaki` on Metal, CUDA, HIP, and WebGPU.

## Profiling and Trace-Driven Diagnostics

- Record full C-level spans across all threads with `gdft.trace` (`gdft_trc_start`, `gdft_trc_file`) or `g16 --trace=out.json`, inspect hotspots via `matrix.hotspots(...)`, and run cluster timings on compute nodes via Slurm rather than thermally constrained laptops.
