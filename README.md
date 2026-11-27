# `gdft`

`gdft` is a pure C11 library (`libgdft`) implementing single-precision molecular DFT, HF, TD-DFT/TDA, analytic gradients and Hessians, PCM solvation, and NDDO/PM7 semiempirical kernels.

## Layout

- [CMakeLists.txt](CMakeLists.txt): CMake build for `libgdft`, `ctest` targets, and `gdft_bench`
- [include/gdft.h](include/gdft.h): Umbrella public C11 API header
- [include/gdft/](include/gdft/): Per-module public headers, and internal arena, scratch, BLAS/LAPACK ABI, SIMD, and threading headers
- [src/](src/): Consolidated C11 domain modules (`basis.c`, `chem.c`, `scf.c`, `xc.c`, `pcm.c`, `nddo.c`, `excited.c`, `geom.c`, `runtime.c`, `analysis/`, `integrals/`, `drv/`, `trc/`, `ckpt/`)
- [tests/](tests/): Pure C test suite (`ctest`)
- [benchmarks/](benchmarks/): Parallel C microbenchmarks (`bench.c`), full-molecule Gaussian 16 comparison driver (`mol_bench.c`), and geometries (`molecules/*.xyz`)
- [docs/architecture.md](docs/architecture.md): Design, numerics, memory model, performance, and validation
- [docs/api.md](docs/api.md): Public C ABI, naming conventions, and `gdft_blas` table contract
- [app/g16/](app/g16/): `g16`, a Gaussian input front end built as `build/g16`
- [app/formchk/](app/formchk/): `formchk`, converting a checkpoint to the Gaussian formatted form
- [docs/g16.md](docs/g16.md): Supported Gaussian input features and differences from Gaussian

## Build, Test, and Benchmark

```sh
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure -j
./build/gdft_bench
```
