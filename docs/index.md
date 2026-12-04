# `gdft` Documentation

`gdft` is a fast, composable C11 density-functional and wavefunction quantum chemistry library with a Gaussian 16 compatible command-line front end (`g16`), a Python/ASE interface, and a multithreaded WebAssembly build for browser-based workflows.

If you are new to `gdft`, start with the 30-second quickstart below or jump straight into the **User Guides** for step-by-step examples. If you need exact route keywords, `IOp` overlays, C signatures, or internals, head to the **Technical Reference**.

## 30-Second Quickstart

Configure and compile `gdft` with CMake. If `libcint` and `libxc` are not already installed in `~/.cache/gdft/kernels`, CMake fetches and builds pinned copies into `build/kernels` automatically:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Save a standard Gaussian input file as `water.gjf`:

```text
#P B3LYP/def2-SVP Opt Freq

Water geometry optimization and harmonic frequencies

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

Run it with `build/g16` to write `water.log` in Gaussian 16 layout:

```bash
./build/g16 water.gjf
```

When the calculation completes, `water.log` ends with `Normal termination of Gaussian 16` and contains the converged SCF energy, optimized Cartesian coordinates, harmonic frequencies, and thermochemistry.

## How This Documentation Is Organized

- **User Guides** walk through installation, running everyday quantum chemistry jobs by example, and using `gdft`'s custom dielectric, localization, and embedding methods.
- **Technical Reference** catalogs every supported `g16` keyword and `IOp`, the public C11 API in `include/gdft.h`, the library architecture, performance tuning, and the GPU backend.

```{toctree}
:maxdepth: 2
:caption: User Guides

guides/getting-started
guides/running-jobs
guides/advanced-methods
```

```{toctree}
:maxdepth: 2
:caption: Technical Reference

g16
custom
api
architecture
performance
gpu
```
