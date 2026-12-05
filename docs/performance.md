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

## Recent Algorithmic Optimizations

- **SCF Exchange (`occ-RI-K` and Incremental Fock)**: Eliminates the `O(N_aux N^2 N_occ)` `dsyrk` bottleneck on large-basis hybrid SCF iterations via `gdft_df_occ_rik_d` and avoids redundant full Coulomb/COSX contractions via incremental `Delta D` updates in `src/drv/scf/scf.c`.
- **DFT Quadrature (`SSF` and `SG-2`)**: Compact-support SSF weights (`a = 0.64`) zero out distant atom pairs identically in `O(1)` neighbor evaluations for both energies and analytic 1st/2nd weight derivatives, while SG-2 50-point radial-zone pruning reduces grid point counts.
- **CPHF/CPKS Response**: BLAS-3 `dgemm` Krylov projections and cross-solve subspace recycling reduce linear-algebra overhead while tightening residuals to `1e-9` (SCF) and `1e-11` (correlated Hessians).
- **Direct DF-CCSD(T)**: Removing dense `m^4` and `v^4` allocations cuts peak CCSD(T) memory from `O(N^4)` to `O(N_aux N^2 + N_occ N_virt^3)`, lifts the active orbital cap from 128 to 512, and accelerates `(T)` triples via OpenMP BLAS-3 `dgemm`.
- **Cross-Stage Reuse and Solvers**: Thread-local geometry-keyed DF caching eliminates redundant integral rebuilds across chained stages; `XL-BOMD` reduces SCF iterations per MD step; linear-scaling spherical-harmonic `ddCOSMO`/`ddPCM` and Jacobi-BiCGSTAB PCM (`gdft_pcm_solve_iter`) eliminate dense `O(N_tess^3)` LU bottlenecks on large cavities.
- **Symmetry, FMM, SIMD, and GPU Residency**: Abelian `SOAO` block-diagonalization and symmetry-reduced XC wedges accelerate symmetric SCF, CPHF, and TDDFT; `MARI-J` wires `fmm.c` for far-field Coulomb; ARM64 NEON 3c2e kernels (`src/integrals/cint3c.c`), NUMA first-touch (`gdft_numa_zero` in `src/core/runtime.c`), `SP2` purification, and GPU-resident SCF/CPHF refinement (`src/gpu/chem.c`) minimize memory traffic.
- **Reduced-Scaling Post-HF, Excited States, and Geometry**: `LT-DF-MP2`, `DLPNO-MP2`, `FNO-CCSD(T)`, `ISDF`/`THC-CCSD(T)`, `DLPNO-CCSD(T0)`, Knowles-Handy string CI + Augmented Hessian `CASSCF`, `TDDFT-ris`, `TRIC`/`GEDIIS`/`P-RFO`/`HPC` IRC, and `RSDF`/`IBZ` periodic DF reduce asymptotic scaling and step counts across every workflow family.
