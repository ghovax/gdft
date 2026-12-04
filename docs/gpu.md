# GPU Backend Architecture and Performance Guide

`libgdft` provides an optional, pure-C11 GPU acceleration layer with native Apple Silicon Metal (plus Metal Performance Shaders), NVIDIA CUDA (plus cuBLAS), AMD HIP (plus rocBLAS), and a graceful CPU fallback backend.

## Architecture and C11 Vtable ABI

- Public interface lives exclusively in [include/gdft/gdft_gpu.h](include/gdft/gdft_gpu.h) and is re-exported by [include/gdft.h](include/gdft.h).
- Zero C++, Objective-C, Metal, CUDA, or HIP types appear in any public header.
- All device and buffer state is caller-owned through opaque handles (`gdft_gpu_dev` and `gdft_gpu_buf`), with zero global mutable state and zero `stdio` calls in [src/gpu/gpu.c](src/gpu/gpu.c).
- Runtime dispatch flows through `gdft_gpu_ops` in [src/gpu/priv.h](src/gpu/priv.h), selecting Metal on Apple platforms, CUDA on NVIDIA GPUs, HIP on AMD GPUs, or the CPU fallback (`GDFT_GPU_BACKEND_NONE`) when `GDFT_GPU_BACKEND_AUTO` is requested.
- Every entry point returns a `gdft_gpu_status` code (`GDFT_GPU_OK`, `GDFT_GPU_UNAVAILABLE`, `GDFT_GPU_OOM`, `GDFT_GPU_INVALID`, `GDFT_GPU_BACKEND_ERR`), records per-device diagnostics via `gdft_gpu_last_error`, and emits spans through [include/gdft/gdft_trc.h](include/gdft/gdft_trc.h).

## Backends and Kernels

- **Apple Silicon Metal ([src/gpu/metal.m](src/gpu/metal.m) and [src/gpu/kernels.metal](src/gpu/kernels.metal)):**
  - Uses `MTLResourceStorageModeShared` unified memory on Apple Silicon; `gdft_gpu_wrap_host` uses `newBufferWithBytesNoCopy` for page-aligned host buffers to eliminate H2D and D2H copies.
  - Embeds [src/gpu/kernels.metal](src/gpu/kernels.metal) at build time and compiles shaders in memory via `newLibraryWithSource` with fast-math enabled.
  - Batches consecutive compute and `MPSMatrixMultiplication` dispatches into a single `MTLCommandBuffer` and accumulates hardware GPU timestamps (`GPUEndTime` minus `GPUStartTime`) into `gdft_gpu_stats.gpu_time_ns`.
- **NVIDIA CUDA ([src/gpu/cuda.cu](src/gpu/cuda.cu)):**
  - Pairs `cuBLAS` (`cublasSgemm`, `cublasSgemmStridedBatched`) with 1:1 CUDA compute kernels on a dedicated `cudaStream_t`.
- **AMD HIP ([src/gpu/hip.hip](src/gpu/hip.hip)):**
  - Pairs `rocBLAS` (`rocblas_sgemm`, `rocblas_sgemm_strided_batched`) with 1:1 HIP compute kernels on a dedicated `hipStream_t`.
- **Quantum-Chemistry Device-Resident Drivers ([src/gpu/gpu.c](src/gpu/gpu.c)):**
  - `gdft_gpu_df_j_f`: device-resident density-fitted Coulomb contraction over `(naux, n, n)` tensors without host roundtrips across SCF iterations.
  - `gdft_gpu_df_k_f`: device-resident MO-factored density-fitted exchange (`W = B * C_occ`, `transpose_pni` reorder, and single `ssyrk` contraction).
  - `gdft_gpu_mp2_e2_f`: chunked strided-batched GEMM for `(ia|jb)` tiles paired with a fused SIMD-group MP2 denominator reduction kernel returning opposite-spin and same-spin correlation energies.
  - `gdft_gpu_xc_rho_f` and `gdft_gpu_xc_vxc_f`: batched LDA and GGA density, density gradient, and exchange-correlation potential quadrature contractions.
  - `gdft_gpu_shell_bins_build`: groups screened shell pairs into canonical `(la, lb)` angular-momentum bins (`la >= lb`) for SIMD-group-coherent 3-center integral evaluation.

## Build Configuration

- Configure via `-DGDFT_GPU=AUTO|METAL|CUDA|HIP|OFF` in [CMakeLists.txt](CMakeLists.txt) (default `AUTO`).
- On macOS, `AUTO` enables Metal and links Foundation, Metal, and MetalPerformanceShaders automatically.
- WebAssembly and `OFF` builds compile only [src/gpu/gpu.c](src/gpu/gpu.c) with the CPU fallback backend.

## Verification, Profiling, and Performance Analysis

- Unit and hardware integration suite: [tests/gpu/test_gpu.c](tests/gpu/test_gpu.c) (registered as CTest target `test_gpu`).
- PySCF oracle parity suite: [tests/gpu/test_gpu_pyscf.py](tests/gpu/test_gpu_pyscf.py) validating Metal GPU DF-J, DF-K, DF-MP2, and XC LDA/GGA against PySCF on real molecules.
- Per-operation roofline telemetry: `gdft_gpu_get_op_prof` records call counts, FLOPs, memory traffic bytes, host and GPU nanoseconds, achieved GFLOP/s, memory bandwidth (GB/s), and arithmetic intensity (FLOP per byte) per kernel class.
- Standalone GPU performance and roofline harness: [tools/gpu_perf.py](tools/gpu_perf.py) measures memory bandwidth sweeps, SGEMM roofline curves, quantum-chemistry kernel throughput vs CPU, command-buffer batching efficiency, and JSON regression reports.
