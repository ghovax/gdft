# `gdft`

`gdft` is a pure C11 library (`libgdft`) implementing single-precision molecular DFT, HF, TD-DFT/TDA, analytic gradients and Hessians, PCM solvation, X2C/DKH2 relativistic Hamiltonians, seminumeric COSX exchange, and NDDO/PM7 semiempirical kernels, with an IO-free G16 driver (`libgdft_g16`) and an auto-generated Python FFI package (`gdft`).

## Layout

- [CMakeLists.txt](CMakeLists.txt): CMake build for `libgdft`, `libgdft_g16`, `g16`, `formchk`, `gdft_python_ffi`, and `ctest` targets
- [include/gdft.h](include/gdft.h): Umbrella public C11 API header
- [include/gdft/](include/gdft/): Per-module public headers, and internal arena, scratch, BLAS/LAPACK ABI, SIMD, and threading headers
- [src/](src/): Consolidated C11 domain modules (`basis.c`, `chem.c`, `scf.c`, `xc.c`, `xcfxc.c`, `pcm.c`, `nddo.c`, `excited.c`, `geom.c`, `runtime.c`, `analysis/`, `integrals/`, `drv/`, `trc/`, `ckpt/`)
- [tests/](tests/): Pure C test suite (`ctest`), including the 155-case molecular regression suite (`test_mol.c`, inline geometries in `mol_xyz.h`)
- [ffi/python/gdft/](ffi/python/gdft/): Auto-generated `ctypes` FFI package (`_gen.py` generates `_ffi.py` from `include/gdft.h` and `app/g16/g16.h` during CMake builds) with IO-free `gdft.run_raw(...)` and `gdft.eval_gjf_mem(...)`
- [ffi/python/pyproject.toml](ffi/python/pyproject.toml): `uv`-managed Python package configuration for `gdft`
- [app/g16/](app/g16/): `g16` CLI (`build/g16`) and shared library (`libgdft_g16`) exposing `g16_gjf_parse_str`, `g16_step_raw`, `g16_eval_mem`, and `g16_res_free`
- [app/formchk/](app/formchk/): `formchk`, converting a checkpoint to the Gaussian formatted form
- [docs/architecture.md](docs/architecture.md): Design, numerics, memory model, performance, and validation
- [docs/api.md](docs/api.md): Public C ABI, naming conventions, and `gdft_blas` table contract
- [docs/g16.md](docs/g16.md): Supported Gaussian input features and differences from Gaussian
- [docs/performance.md](docs/performance.md): Reasoning behind the hot paths

## Build, Test, and Python FFI

- Configure and build C targets and auto-generate `ffi/python/gdft/_ffi.py`:
  - `cmake -B build && cmake --build build -j`
  - Fetch and build the libcint/libxc kernels first with `tools/fetch_kernels.sh` (installs to `~/.cache/gdft/kernels`; `--dry-run` previews).
- Run the unit test suite (excluding the long cluster molecular suite locally):
  - `ctest --test-dir build -E test_mol --output-on-failure`
- Run the 155-case molecular suite with opt-in per-case Chrome tracing (`<dir>/<case>.json`):
  - `./build/test_mol --threads 32 --trace-dir /path/to/traces`
- Tracing is strictly opt-in (`gdft_trc_start` or `--trace-dir` / `--trace` / `GDFT_TRC_JSON=1` in `test_mol`) with zero overhead when disabled; spans without `/work` measure the full function on the calling thread, while `<fn>/work` spans measure per-worker parallel execution, alongside memory (`arena_bytes`, `scratch_bytes`, `test_rss_mb`, `test_maxrss_mb`), disk I/O (`test_io_in`, `test_io_out`), and BLAS `flops` counters.
- Exercise the Python FFI package via `uv`:
  - `uv pip install -e ffi/python --no-build-isolation --offline`
  - `uv run --no-sync python -c "import gdft; print(gdft.run_raw(['O','H','H'], [[0,0,0.1173],[0,0.7572,-0.4692],[0,-0.7572,-0.4692]]))"`
