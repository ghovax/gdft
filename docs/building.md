# Building, Checkpoints, and Profiling

This reference page covers compiling `gdft` from source, running the verification suites, managing binary/formatted checkpoints, and capturing Perfetto performance traces.

## Building from Source

`gdft` is written in C11 and builds with CMake. It links against BLAS/LAPACK (Apple Accelerate on macOS, OpenBLAS on Linux), OpenMP for multithreading, and `libcint` plus `libxc` for molecular integrals and exchange-correlation functionals.

From the repository root, configure and compile a Release tree:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If `libcint` and `libxc` are not already present in `~/.cache/gdft/kernels`, CMake automatically invokes `tools/fetch_kernels.sh` to download pinned, hash-verified tarballs and build them into `build/kernels`. To install the kernel dependencies into a reusable prefix yourself:

```bash
bash tools/fetch_kernels.sh --prefix ~/.cache/gdft/kernels
```

Build outputs:

- Shared library: `build/libgdft.*`
- Gaussian 16 CLI front end: `g16` console entry point (`ffi/python/gdft/g16/`, invoked via `uv run g16`)
- Formatted checkpoint converter: `formchk` console entry point (`ffi/python/gdft/g16/formchk.py`, invoked via `uv run formchk`)

## Verifying Your Build

Run the fast C/driver suite and the Python FFI/PySCF compatibility suite (both execute strictly in memory with zero temporary files written to disk):

```bash
ctest --test-dir build --output-on-failure -j
uv run pytest tests/ -q
```

To run the full 249-molecule, 255-calculation adversarial trace and PySCF oracle benchmark suite (writing `benchmarks/<arch>.jsonl` by default, or pass `--out <path>`):

```bash
uv run python -m tests.matrix
```

## Working with Checkpoints (`g16` CLI)

When running the standalone `g16` CLI, specify `%Chk=name.chk` in Link 0 to persist molecular geometries, basis definitions, MO coefficients, and orbital energies across `--Link1--` steps (`Geom=Check Guess=Read`), or convert the binary checkpoint to an ASCII formatted checkpoint:

```bash
uv run formchk water.chk water.fchk
```

To read from an existing checkpoint without overwriting it, specify `%OldChk=prev.chk` alongside `%Chk=next.chk`.

When using the Python API (`import gdft`), wavefunctions, densities, and geometries pass directly in memory (`guess=prev_mf`, `G16Job`, `Optimizer`) with zero `.chk` files needed.

## Profiling with Perfetto

Every major kernel in `gdft` records lightweight timing spans. Pass `--trace=trace.json` to `g16` to export a Chrome trace-event JSON file covering integrals, SCF, XC grid, gradients, CPHF, MP2, and TD-DFT across all OpenMP threads:

```bash
uv run g16 --trace=water_trace.json water.gjf
```

Open `water_trace.json` in [Perfetto UI](https://ui.perfetto.dev/) to inspect per-thread timelines and stage breakdowns. The trace is still written if a calculation fails and does not alter the `.log` file.
