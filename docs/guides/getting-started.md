# Getting Started

This guide walks you through building `gdft` from source, running your first `g16` calculations, controlling CPU threads and checkpoints, and capturing performance traces.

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

Once the build succeeds, the standalone Gaussian front end is located at `build/g16`, the formatted checkpoint converter at `build/formchk`, and the shared library at `build/libgdft_g16.*`.

### Verifying Your Build

Run the unit and integration test suite with CTest:

```bash
ctest --test-dir build --output-on-failure -LE slow -j 4
```

This runs the fast C and driver checks in memory without writing temporary checkpoint files to disk.

## Running `g16`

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

## Controlling Threads and Resources

By default, `g16` honors the Link 0 `%nprocshared` (or `%nproc` or `%cpu`) directive in your `.gjf` file. If no Link 0 thread directive is present, it checks `GDFT_NTHREADS`, `OMP_NUM_THREADS`, `SLURM_CPUS_PER_TASK`, and `GAUSS_PDEF`, falling back to available hardware threads.

```text
%nprocshared=8
%chk=water.chk
#P B3LYP/def2-TZVP SP

Single-point energy with 8 OpenMP threads

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

Because `gdft` runs all CPU numerics in double precision (`float64`) and manages memory through internal scratch pools and arenas, `%mem` is accepted for Gaussian compatibility without requiring manual memory sizing.

## Working with Checkpoints

Specify `%chk=name.chk` in Link 0 to save molecular geometries, basis definitions, MO coefficients, and orbital energies. You can then chain a second step with `--Link1--` using `Geom=Check Guess=Read`, or convert the binary checkpoint to an ASCII formatted checkpoint for visualization tools:

```bash
./build/formchk water.chk water.fchk
```

To read from an existing checkpoint without overwriting it, specify `%oldchk=prev.chk` alongside `%chk=next.chk`.

## Profiling a Run with Perfetto

Every major kernel in `gdft` records lightweight timing spans. Pass `--trace=trace.json` to `g16` to export a Chrome trace-event JSON file covering every stage (integrals, SCF, XC grid, gradients, CPHF, MP2, TD-DFT) across all OpenMP threads:

```bash
./build/g16 --trace=water_trace.json water.gjf
```

Open `water_trace.json` in [Perfetto UI](https://ui.perfetto.dev/) to inspect per-thread timelines and stage breakdowns. The trace is still written if a calculation fails, and it does not alter the `.log` file.

## Using the Python API (`ffi/python/gdft/`)

The Python package mirrors PySCF conventions while executing all numerical kernels in compiled C11 with upfront validation and zero disk I/O.

- Build a validated molecule with `gdft.gto.M(atom=..., basis=..., charge=0, spin=0)` (malformed geometries, spin-parity errors, or unknown basis sets raise `GDFTValidationError` immediately).
- Compose mean-field and post-HF methods with fluent chaining: `scf.RHF(mol).density_fit().run()`, `dft.RKS(mol, xc="b3lyp").PCM(solvent="water").dispersion("d3bj").kernel()`, `mf.nuc_grad_method().kernel()`, `mf.Hessian().run()`, `mf.MP2().run()`, `mf.CCSD().run()`, and `mf.TDDFT(nstates=4).run()`.
- Run Gaussian `.gjf` strings in memory through `gdft.g16.run(gjf_text)` or convert them into a `Mole` via `gdft.g16.to_mol(gjf_text)`.

```python
from gdft import dft, gto, workflow

mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
ks = dft.RKS(mol, xc="b3lyp").density_fit()
res = workflow.opt_freq(mol, ks)
print(res.steps["opt"].e_tot, res.steps["freq"].data["freq_cm"])
```
