# `gdft`

`gdft` is a pure C11 library (`libgdft`) implementing single-precision molecular DFT, HF, TD-DFT/TDA, analytic gradients and Hessians, PCM solvation, and NDDO/PM7 semiempirical kernels.

## Layout

- `CMakeLists.txt`: CMake build for `libgdft`, `ctest` targets, and `gdft_bench`
- `include/gdft.h`: Unified public C API header
- `include/gdft/`: Internal allocator, arena, BLAS/LAPACK ABI, SIMD, and threading headers
- `src/`: Domain-consolidated C11 kernels (`basis.c`, `chem.c`, `scf.c`, `xc.c`, `pcm.c`, `nddo.c`, `analysis.c`, `excited.c`, `geom.c`, `runtime.c`, `integrals/*.c`)
- `tests/`: Pure C test suite (`ctest`)
- `benchmarks/`: Pure C kernel benchmark (`gdft_bench`) and reference geometries

## Build and Test

```sh
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/gdft_bench
```
