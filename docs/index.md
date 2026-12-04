# `gdft` Documentation

`gdft` is a compiled C11 density-functional and wavefunction quantum-chemistry library (`libgdft`) with a Gaussian-compatible CLI front end (`g16`), a Python FFI and ASE calculator (`ffi/python/gdft`), and a multithreaded WebAssembly build (`gdft_g16.wasm`).

## Quickstart

- **Build native library and `g16` CLI:** run `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.
- **Run a Gaussian input file:** run `build/g16 job.gjf` (writes `job.log`) or pipe via stdin/stdout (`build/g16 < job.gjf > job.log`).
- **Record a Perfetto trace:** run `build/g16 --trace=trace.json job.gjf`.
- **Run tests:** run `ctest --test-dir build --output-on-failure -j 4 -LE "slow|per_case"` for the C suite and `ctest --test-dir build --output-on-failure -j 8 -L per_case` for per-case coverage.
- **Verify static quality gates:** run `uv run python tools/audit_gate.py --mode static`.

## Contents

```{toctree}
:maxdepth: 2
:caption: User Guides

g16
custom
```

```{toctree}
:maxdepth: 2
:caption: Reference and Internals

architecture
api
performance
```
