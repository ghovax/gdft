# Getting Started

This guide gets you productive immediately with the **Python API** (primary interface) and the **Gaussian 16 (`g16`)** front end (secondary interface). For compiling from source, CTest verification, binary checkpoints, and Perfetto profiling, see [Building, Checkpoints, and Profiling](../building.md).

## 1. The Python API (Primary Interface)

`gdft` (`ffi/python/gdft/`) mirrors PySCF conventions while executing every numerical kernel in compiled double-precision C11 with strict upfront validation and zero disk I/O.

### Molecules, Integrals, and Mean-Field SCF/DFT

```python
import gdft

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
    charge=0,
    spin=0,
)

# Compiled C11 1-electron integrals
S = mol.intor("int1e_ovlp")
T = mol.intor("int1e_kin")
V = mol.intor("int1e_nuc")

# Fluent mean-field modifiers: density fitting, solvation, dispersion, X2C
mf = mol.RKS(xc="b3lyp").density_fit().ddCOSMO(solvent="water").D3().run()
print("Energy (Ha):", mf.e_tot)
print("Dipole (Debye):", mf.dip_moment())
pop, chg = mf.mulliken_pop()
```

### Gradients, Analytic Hessians, and Thermochemistry

```python
from gdft import hessian

grad = mf.Gradients().kernel()
hess = mf.Hessian().kernel()
harm = hessian.thermo.harmonic_analysis(mol, hess)
thermo = hessian.thermo.thermo(mf, harm["freq_au"], temperature=298.15)
```

### Post-HF, Excited States, Localization, and Properties

```python
from gdft import lo

e_mp2 = mol.RHF().run().MP2().kernel()
e_cc = mol.RHF().run().CCSD().kernel()
ex = mol.RKS(xc="cam-b3lyp").run().TDDFT(nstates=6).kernel()
nmr = mf.NMR().kernel()
boys_mo = lo.Boys(mol, mf.mo_coeff[:, mf.mo_occ > 0]).kernel()
```

### Composable Workflows and Zero-Waste PES Scans

Pass converged mean-field objects (`guess=prev_mf`) across scan points or compose arbitrary branching DAGs in `gdft.workflow.Workflow` with zero redundant recalculation:

```python
import numpy as np
import gdft
from gdft import dft, workflow

# Rigid PES scan with warm wavefunction reuse across geometries
prev_mf = None
energies = []
for r in np.linspace(0.85, 1.25, 9):
    m = gdft.M(atom=f"O 0 0 0; H 0 0 {r}; H 0 {r} 0", basis="def2-svp")
    mf = dft.RKS(m, xc="b3lyp").density_fit().run(guess=prev_mf)
    energies.append(mf.e_tot)
    prev_mf = mf

# Multi-step Opt and Freq workflow in memory
mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
ks = dft.RKS(mol, xc="b3lyp").density_fit()
res = workflow.opt_freq(mol, ks)
```

### Upfront Validation and ASE Integration

- **Strict validation:** Malformed geometries, spin-parity mismatches, unknown bases/functionals, or ill-posed workflows raise `GDFTValidationError` (a `ValueError` subclass) immediately before any kernel runs.
- **ASE calculator:** Attach `gdft.ase.GDFTCalculator` to any ASE `Atoms` object for seamless ASE optimizations, NEB, and MD.

## 2. The Gaussian 16 (`g16`) Interface (Secondary)

Run standard `.gjf` / `.com` inputs directly in memory from Python (`gdft.g16.run`) or via the standalone `g16` CLI:

```python
from gdft import g16

res = g16.run(
    """\
%NProcShared=8
#P B3LYP/def2-SVP Opt Freq

Water optimization and frequencies

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""
)
print(res.e_tot, res.converged)
```

Or from the shell:

```gjf
%NProcShared=8
%Chk=water.chk
#P B3LYP/def2-TZVP EmpiricalDispersion=GD3BJ SCRF=(SMD,Solvent=Water) Opt Freq

Water in aqueous SMD continuum with D3(BJ) dispersion

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

```bash
./build/g16 water.gjf
```

- Link 0 thread directives (`%NProcShared`, `%NProc`, `%CPU`) control OpenMP threads; `%Mem` is accepted for Gaussian compatibility.
- Unsupported keywords that would change the physics are refused loudly (`Error termination`, nonzero exit code) rather than silently ignored.
