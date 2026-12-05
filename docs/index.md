# `gdft` Documentation

`gdft` is a fast, composable double-precision C11 quantum chemistry library built around a **PySCF-compatible Python API** as its primary interface, with a **Gaussian 16 compatible front end (`g16`)** and orthogonal C11 API as secondary interfaces.

## Quickstart: Python API (Primary Interface)

Every calculation executes in compiled double-precision C11 with upfront input validation and zero disk I/O. Standard PySCF scripts run directly by swapping `pyscf` for `gdft`:

```python
import gdft
from gdft import dft, hessian, workflow

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)

# Standard PySCF-style single point, properties, gradient, and analytic Hessian
mf = mol.RKS(xc="b3lyp").density_fit().run()
print("Energy (Ha):", mf.e_tot)
print("Dipole (Debye):", mf.dip_moment())

grad = mf.Gradients().kernel()
hess = mf.Hessian().kernel()
harm = hessian.thermo.harmonic_analysis(mol, hess)
thermo = hessian.thermo.thermo(mf, harm["freq_au"])

# Composable multi-step Opt + Freq workflow in memory
res = workflow.opt_freq(mol, dft.RKS(mol, xc="b3lyp").density_fit())
print("Optimized frequencies (cm^-1):", res.steps["freq"].data["freq_cm"])
```

## Secondary Interface: Gaussian 16 (`g16`)

`gdft` also runs standard Gaussian 16 `.gjf` inputs — either strictly in memory from Python (`gdft.g16.run(gjf_text)`) or via the standalone `g16` CLI — including `ddCOSMO`/`PCM`/`SMD`, `DF-MP2`/`CCSD(T)`, `TD`/`TDDFT-ris`, `NMR=GIAO`, analytic `VCD`/`ROA`, `G4`/`CBS-QB3`, `DD-SVWN`, `Pop=Dielectric`, and `Pop=Boys`:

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

- **User Guides** focus on running science with the **Python API** first (single points, optimizations, frequencies, zero-waste PES scans, composable workflows, post-HF, excited states, solvation, ASE), followed by the **Gaussian 16 (`g16`)** interface and custom dielectric/localization methods.
- **Technical Reference** covers the Python and C11 APIs, the complete `g16` keyword and `IOp` matrix, building/checkpoints/profiling, library architecture, performance, and GPU backends.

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
building
architecture
performance
gpu
```
