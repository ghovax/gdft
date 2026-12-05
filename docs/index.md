# `gdft` Documentation

`gdft` is a fast, composable C11 density-functional and wavefunction quantum chemistry library with a **PySCF-compatible Python API** as its primary interface, alongside an orthogonal C11 API, a Gaussian 16 compatible front end (`g16`), ASE interoperability, and a WebAssembly/WebGPU browser build.

If you are new to `gdft`, start with the 30-second Python quickstart below or jump straight into the **User Guides**. If you need exact Python and C signatures, `g16` keywords, `IOp` overlays, or internals, head to the **Technical Reference**.

## 30-Second Quickstart (Python API)

Configure and compile the C11 library with CMake. If `libcint` and `libxc` are not already installed in `~/.cache/gdft/kernels`, CMake fetches and builds pinned copies into `build/kernels` automatically:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run an in-memory geometry optimization and analytic frequency calculation directly from Python using the PySCF-compatible interface (all numerics execute in compiled double-precision C11 with zero disk I/O):

```python
import gdft
from gdft import dft, hessian, workflow

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
ks = dft.RKS(mol, xc="b3lyp").density_fit()

# Composable Opt + Freq workflow in memory
res = workflow.opt_freq(mol, ks)
print("Optimized energy (Ha):", res.steps["opt"].e_tot)
print("Harmonic frequencies (cm^-1):", res.steps["freq"].data["freq_cm"])

# Or run standard PySCF-style single-point, gradient, and Hessian calls directly
mf = mol.RKS(xc="b3lyp").density_fit().run()
grad = mf.Gradients().kernel()
hess = mf.Hessian().kernel()
harm = hessian.thermo.harmonic_analysis(mol, hess)
```

### Secondary Front End: Gaussian 16 CLI (`g16`)

`gdft` also ships a standalone `g16` front end (and `gdft.g16` Python module) for standard `.gjf` inputs:

```gjf
%NProcShared=8
%Chk=water.chk
#P B3LYP/def2-SVP Opt Freq

Water geometry optimization and harmonic frequencies

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

```bash
./build/g16 water.gjf
```

## How This Documentation Is Organized

- **User Guides** lead with the Python API (installation, PySCF-compatible workflows, scans, solvation, excited states, post-HF, and ASE) and also cover the `g16` CLI and custom dielectric/localization methods.
- **Technical Reference** catalogs the Python and C11 APIs (`ffi/python/gdft/`, `include/gdft.h`), every supported `g16` keyword and `IOp`, the library architecture, performance tuning, and the GPU backend.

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

api
g16
custom
architecture
performance
gpu
```
