# GPU Backend Architecture

The `libgdft` GPU layer provides a unified pure-C11 backend-vtable interface (`gdft_gpu_ops` and `GPU_BACKENDS[]`) in `include/gdft/gdft_gpu.h` and `src/gpu/gpu.c` with native implementations for Apple Silicon Metal (`MPSMatrixMultiplication` and MSL compute shaders), NVIDIA CUDA (`cuBLAS`), AMD HIP (`rocBLAS`), WebGPU (`WGSL`), and a deterministic CPU backend (`GDFT_GPU_BACKEND_NONE`), with zero size-threshold forks.

## Module Layout

- `include/gdft/gdft_gpu.h`: Public C11 ABI, opaque device and buffer handles, auxiliary basis roles (`GDFT_GPU_AUX_JKFIT` and `GDFT_GPU_AUX_RIFIT`), vtable `gdft_gpu_ops`, and device-resident quantum chemistry entry points.
- `src/gpu/priv.h`: Internal device state, workspace pool (`GDFT_GPU_WS_SLOTS`), profiling counters, and backend vtable declarations.
- `src/gpu/gpu.c`: Static backend registry (`GPU_BACKENDS[]`), lifecycle (`gdft_gpu_init`, `gdft_gpu_init_hw`, `gdft_gpu_shutdown`, `gdft_gpu_sync`), thread-safe opt-in default device registry (`gdft_gpu_default_dev`, `gdft_gpu_set_default_dev`, automatically cleared on shutdown), telemetry, memory management (`alloc`, `wrap_host`, `copy_offset`), BLAS-3 dispatch (`sgemm`, `sgemm_offset`, `ssyrk`, `sgemm_strided_batched`), adaptive K-blocked Ozaki FP64 contractions (`gdft_gpu_ozaki_dgemm`, `gdft_gpu_dsyrk_ozaki`), and vector math dispatch.
- `src/gpu/cpu.c`: Pure-C11 CPU backend (`GDFT_GPU_BACKEND_NONE`) implementing every `gdft_gpu_ops` entry point for portability and deterministic reference testing.
- `src/gpu/chem.c`: Device-resident quantum chemistry drivers covering DF-J, DF-K, 8x-batched DF-tK (`r_pack` layout), blocked DF-MP2 correlation energy, DF-MP2 pair amplitudes and 1-PDM/2-PDM contractions, `float4`-vectorized XC density and potential evaluation, TD-DFT response (`gdft_gpu_td_apply_f`), and Krylov CPHF (`gdft_gpu_cphf_solve_f`) with per-RHS relative residual scaling and defect-correction restarts.
- `src/gpu/bins.c`: Angular-momentum shell-pair `(la, lb)` binning plan (`gdft_gpu_shell_bins_build` and `gdft_gpu_shell_bins_free`) for GPU 3-center ERI and derivative kernels.
- `src/gpu/metal.m` and `src/gpu/kernels.metal`: Apple Silicon unified-memory Metal backend with command-buffer pipelining, zero-copy host buffer wrapping, `MPSMatrixMultiplication` offset and strided-batched dispatch, tiled transposes, and `float4`-vectorized XC and MP2 reduction kernels.
- `src/gpu/cuda.cu` and `src/gpu/hip.hip`: Feature-parity NVIDIA CUDA and AMD HIP backends implementing the identical `gdft_gpu_ops` vtable.
- `src/gpu/webgpu.c`, `src/gpu/kernels.wgsl`, and `src/gpu/webgpu_pre.js`: WebGPU backend implementing the same `gdft_gpu_ops` vtable for browser and WASM targets.

## Performance Strategies

- **Adaptive K-blocked Ozaki FP64 DGEMM and DSYRK:** `gdft_gpu_ozaki_dgemm` applies adaptive-bit, row/column-scaled, K-blocked wide-batched Ozaki splitting through `gdft_gpu_ops` (`sgemm_offset`) and `gdft_gpu_dsyrk_ozaki` executes cache-tiled symmetric rank-k updates, recovering full FP64 accuracy on FP32 GPU hardware without host-side fallback loops.
- **Opt-in Default Device Registry:** Callers can register an active device with `gdft_gpu_set_default_dev(dev)` and query it via `gdft_gpu_default_dev()` (cleared automatically in `gdft_gpu_shutdown`); core CPU drivers such as `rhf_vvvv_ladder` in `src/drv/cc/rhf.c` dispatch to `gdft_gpu_ozaki_dgemm` when a default device is registered, with zero `#ifdef` guards and zero molecule-size threshold forks.
- **Blocked DF-MP2 contractions:** `gdft_gpu_mp2_e2_f` transposes `B_ov` once to `(nocc * nvirt, naux)` and executes large upper-triangular occupied-block GEMMs paired with a fused SIMD-group denominator reduction kernel, keeping all blocks pipelined in a single command stream with one final synchronization.
- **Batched Split-K TN contractions:** Tall-K, small-square-output products in `gdft_gpu_df_k_f` and `gdft_gpu_xc_vxc_f` transpose into contiguous `(K, n)` layout and dispatch a single `sgemm_strided_batched` followed by a fused `reduce_sum_sym` kernel (combining chunk reduction and GGA symmetrization in one pass).
- **MO-hybrid exchange for CPHF and TD-DFT:** `gdft_gpu_mo_df_build_f` precomputes device-resident `b_oo` and `b_ov` factors once before Krylov or Davidson loops; `gdft_gpu_td_apply_mo_f` evaluates Coulomb J in the MO basis, A-exchange via strided-batched `b_oo` contractions with `reduce_sum_axis0`, B-exchange purely in the MO basis, and final `(A+B)` and `(A-B)` assembly on device via `td_mo_assemble`.
- **Unordered pair-symmetric MP2-PDM:** `gdft_gpu_mp2_pdm_f` computes blocked upper-triangular `(i <= j)` pair integrals and scatters mirrored amplitudes with `mp2_pair_amp_sym`, then evaluates `P_vv` via split-K TN SGEMM, `P_oo` via tiled upper-triangular `sym_dot_rows`, and 3-index `Gamma` via a single batched SGEMM and `transpose_pni`.
- **8x-batched `df_tk` (`r_pack`):** `gdft_gpu_df_tk_f` packs up to 8 response vectors together and blocks over auxiliary functions so `B_full` is streamed once per batch while keeping scratch memory bounded.
- **Dual auxiliary basis roles:** `GDFT_GPU_AUX_JKFIT` serves Coulomb, exchange, CPHF, and TD-DFT contractions while `GDFT_GPU_AUX_RIFIT` serves DF-MP2 energy, amplitude, and PDM contractions.

## Verification

- Unit and parity tests: `tests/gpu/test_gpu.c` exercises every public API, kernel, error branch, and CPU reference path across the active GPU backend and `GDFT_GPU_BACKEND_NONE`, validating adaptive Ozaki `gdft_gpu_ozaki_dgemm` and `gdft_gpu_dsyrk_ozaki`, default-device lifecycle, DF-J, DF-K, dual-auxiliary RI-MP2, MP2-PDM, batched DF-tK, XC, TD-DFT, and CPHF against PySCF.
