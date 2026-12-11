# `gdft` Documentation

`gdft` is a fast, composable double-precision C11 quantum chemistry library with a PySCF-compatible Python API, a structured Gaussian 16 (`g16`) interface, an orthogonal C11 API, and ASE / MolSSI QCSchema interoperability.

## Installation

- Install pre-built wheels with `uv add gdft` (or `pip install gdft`), bundling `libgdft`, `libcint`, `libxc`, and all 133 Gaussian 16 Rev. C.01 built-in basis and ECP files (127 `.gbs` and 6 `.ecp`).
- Add optional ASE interoperability with `uv add "gdft[ase]"` (or `pip install "gdft[ase]"`).
- Every built-in Gaussian 16 basis set (275 route aliases, dynamic Pople and UGBS composers, and `Gen`/`GenECP`) is available identically from the C11 API, the PySCF-compatible Python API, and the `g16` front end.

## Quickstart: Python API

Every calculation executes in compiled double-precision C11 with upfront input validation and zero disk I/O. Standard PySCF scripts run directly by swapping `pyscf` for `gdft`:

```python
import gdft
from gdft import hessian, qcschema

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)

# Single point, properties, gradient, and analytic Hessian
mf = mol.RKS(xc="b3lyp").density_fit().run()
print("Energy (Ha):", mf.e_tot)
print("Dipole (Debye):", mf.dip_moment())

grad = mf.Gradients().kernel()
hess = mf.Hessian().kernel()
harm = hessian.thermo.harmonic_analysis(mol, hess)
thermo = hessian.thermo.thermo(mf, harm["freq_au"])

# Optimize geometry and reuse the converged structure in plain Python
mol_opt = mf.optimize()
mf_opt = mol_opt.RKS(xc="b3lyp").density_fit().run(guess=mf)

# Or dispatch standard MolSSI QCSchema AtomicInput (for QCEngine, QuAcc, Jobflow)
res = qcschema.compute(
    {
        "driver": "energy",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.qcschema_mol(mol_opt),
    }
)
```

## Gaussian 16 (`g16`) Interface

Parse `.gjf` inputs into a structured, editable `G16Job` (or construct one directly from a `Mole`), modify any option in Python, and execute in memory — or run `.gjf` files directly with the `g16` CLI:

```python
from gdft import g16

job = g16.parse(
    """\
%NProcShared=8
#p b3lyp/def2-svp Opt

Water optimization

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""
)

# Configure structured options before running
job.configure(freq=True, solvent="water", scrf="smd", dispersion="gd3bj")
res = job.run()
print(res.e_tot, res.converged, res.frequencies)
```

```gjf
%NProcShared=8
%Chk=water.chk
#p b3lyp/def2-svp Opt Freq

Water geometry optimization and harmonic frequencies

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

```bash
uv run g16 water.gjf
```

## How This Documentation Is Organized

- **User Guides** cover the Python API (single points, optimizations, frequencies, zero-waste PES scans, composable workflows, post-HF, excited states, solvation, ASE), the structured `g16` interface, and user-defined dielectric/localization methods.
- **Technical Reference** covers [Extensions Beyond PySCF](extensions.md), the Python and C11 APIs, the complete `g16` keyword and `IOp` matrix, building/checkpoints/profiling, library architecture, performance, benchmarks, and GPU backends.

```{toctree}
:maxdepth: 2
:caption: User Guides

guides/getting-started
guides/running-jobs
guides/ecosystem
guides/advanced-methods
```

```{toctree}
:maxdepth: 2
:caption: Technical Reference

extensions
api
reference
g16
vasp
xc_callbacks
building
architecture
performance
benchmarks
gpu
```
