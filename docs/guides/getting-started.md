# Getting Started

This guide walks you through building `gdft`, using its primary **PySCF-compatible Python API**, composing custom zero-waste workflows and scans, and optionally running the `g16` CLI or capturing Perfetto traces.

## Building `gdft`

`gdft` is written in C11 and builds with CMake. It links against BLAS/LAPACK (Apple Accelerate on macOS, OpenBLAS on Linux), OpenMP for multithreading, and `libcint` plus `libxc` for molecular integrals and exchange-correlation functionals.

From the repository root, configure and build a Release tree:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If `libcint` and `libxc` are not already present in `~/.cache/gdft/kernels`, CMake automatically invokes `tools/fetch_kernels.sh` to download pinned, hash-verified tarballs and build them into `build/kernels`. To install the kernel dependencies into a reusable prefix yourself, run:

```bash
bash tools/fetch_kernels.sh --prefix ~/.cache/gdft/kernels
```

Once the build succeeds, the shared libraries live at `build/libgdft.*` and `build/libgdft_g16.*`, the standalone Gaussian front end at `build/g16`, and the formatted checkpoint converter at `build/formchk`.

### Verifying Your Build

Run the fast C and Python FFI test suites (both run strictly in memory without writing temporary checkpoint files to disk):

```bash
ctest --test-dir build --output-on-failure -LE slow -j 4
uv run pytest tests/ffi/ -v
```

## Using the Python API (Primary Interface)

The `gdft` Python package (`ffi/python/gdft/`) mirrors PySCF conventions while executing all numerical kernels in compiled double-precision C11 with upfront validation and zero disk I/O.

- **Drop-in PySCF ergonomics:** Scripts written with `gdft.M(...)`, `mol.RHF().run()`, `mol.RKS(xc="b3lyp").density_fit().run()`, `mol.intor("int1e_ovlp")`, `mf.dip_moment()`, `mf.mulliken_pop()`, `mf.Gradients().kernel()`, `mf.Hessian().kernel()`, `hessian.thermo.harmonic_analysis(mol, hess)`, `hessian.thermo.thermo(mf, freq_au)`, and `lo.Boys(mol, mo_occ).kernel()` run identically against `pyscf` and `gdft` by swapping only the imported module.
- **Upfront validation:** Malformed geometries, spin-parity mismatches, invalid workflow dependencies, or unknown basis sets raise `GDFTValidationError` (a `ValueError` subclass) immediately before any kernel runs.
- **Fluent modifiers and chaining:** Attach solvation (`.PCM()`, `.ddCOSMO()`, `.SMD()`), dispersion (`.D3()`), relativity (`.x2c()`), or Newton-Raphson convergence (`.newton()`) on any mean-field object, then chain `.Gradients()`, `.Hessian()`, `.MP2()`, `.CCSD()`, `.TDDFT()`, `.NMR()`, `.Polarizability()`, `.optimize()`, or `.scan()`.
- **Zero-waste state reuse:** Pass converged mean-field objects (`guess=prev_mf`) across rigid/relaxed PES scans and multi-step `Workflow` DAGs so SCF iterations and integrals are never wasted.
- **ASE and Gaussian interoperability:** Attach `gdft.ase.GDFTCalculator` to any ASE `Atoms` object, or execute `.gjf` inputs strictly in memory via `gdft.g16.run(gjf_text)`.

```python
import gdft
from gdft import dft, workflow

mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
ks = dft.RKS(mol, xc="b3lyp").density_fit().PCM(solvent="water")

# Single point and properties
mf = ks.run()
print("Energy (Ha):", mf.e_tot)
print("Dipole (Debye):", mf.dip_moment())

# Composable Opt + Freq workflow in memory
res = workflow.opt_freq(mol, ks)
print("Harmonic frequencies (cm^-1):", res.steps["freq"].data["freq_cm"])
```

## Secondary Front End: Running `g16`

`g16` accepts standard Gaussian input files (`.gjf` or `.com`) and produces a Gaussian 16 formatted log file. If Gaussian 16 is also installed on your `PATH`, invoke `./build/g16` explicitly by path.

```bash
# Write water.log next to water.gjf
./build/g16 water.gjf

# Write to a custom log path
./build/g16 water.gjf results/water_b3lyp.log

# Stream from standard input to standard output
./build/g16 < water.gjf > water.log
```

`g16` exits with status `0` only when every job step (including multi-step `--Link1--` inputs) terminates normally. If a route requests a method, keyword, or option that would change the physics and is not implemented, `g16` refuses the job loudly with `Error termination` and a nonzero exit code rather than silently dropping the option.

### Controlling Threads and Link 0 Directives

By default, `g16` honors the Link 0 `%NProcShared` (or `%NProc` or `%CPU`) directive in your `.gjf` file. If no Link 0 thread directive is present, it checks `GDFT_NTHREADS`, `OMP_NUM_THREADS`, `SLURM_CPUS_PER_TASK`, and `GAUSS_PDEF`, falling back to available hardware threads.

```gjf
%NProcShared=8
%Chk=water.chk
#P B3LYP/def2-TZVP SP

Single-point energy with 8 OpenMP threads

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

Because `gdft` runs all CPU numerics in double precision (`float64`) and manages memory through internal scratch pools and arenas, `%Mem` is accepted for Gaussian compatibility without requiring manual memory sizing.

### Working with Checkpoints

Specify `%Chk=name.chk` in Link 0 to save molecular geometries, basis definitions, MO coefficients, and orbital energies. You can then chain a second step with `--Link1--` using `Geom=Check Guess=Read`, or convert the binary checkpoint to an ASCII formatted checkpoint for visualization tools:

```bash
./build/formchk water.chk water.fchk
```

To read from an existing checkpoint without overwriting it, specify `%OldChk=prev.chk` alongside `%Chk=next.chk`.

### Profiling a Run with Perfetto

Every major kernel in `gdft` records lightweight timing spans. Pass `--trace=trace.json` to `g16` to export a Chrome trace-event JSON file covering every stage (integrals, SCF, XC grid, gradients, CPHF, MP2, TD-DFT) across all OpenMP threads:

```bash
./build/g16 --trace=water_trace.json water.gjf
```

Open `water_trace.json` in [Perfetto UI](https://ui.perfetto.dev/) to inspect per-thread timelines and stage breakdowns. The trace is still written if a calculation fails, and it does not alter the `.log` file.
