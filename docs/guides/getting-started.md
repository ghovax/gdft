# Getting Started

This guide walks through the Python API and the structured Gaussian 16 (`g16`) interface. For compiling from source, CTest verification, binary checkpoints, and Perfetto profiling, see [Building, Checkpoints, and Profiling](../building.md).

## Python API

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

### Zero-Waste PES Scans, Ecosystem Integration, and Dielectric/Fragment Kernels

Compose multi-step calculations in plain Python by passing converged `Mole` and `mf` objects (`guess=prev_mf`), or plug `gdft` into standard ecosystem tools via **ASE** (`gdft.ase.GDFTCalculator`) and **MolSSI QCSchema** (`gdft.qcschema.compute`):

```python
import numpy as np
import gdft
from gdft import dft, diel, qcschema

# Rigid PES scan with warm wavefunction reuse across geometries
prev_mf = None
energies = []
for r in np.linspace(0.85, 1.25, 9):
    m = gdft.M(atom=f"O 0 0 0; H 0 0 {r}; H 0 {r} 0", basis="def2-svp")
    mf = dft.RKS(m, xc="b3lyp").density_fit().run(guess=prev_mf)
    energies.append(mf.e_tot)
    prev_mf = mf

# Shimazaki DD-DFT, static RPA dielectric, DIPRO coupling, and GMO kernels
mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
diel_res = diel.dielectric(mol, method="B3LYP")
dd = diel.dd_dft(mol, method="DD-SVWN")

# MolSSI QCSchema AtomicInput/AtomicResult (JSON-serializable)
qc_res = qcschema.compute(
    {
        "driver": "gradient",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.mol_to_qcschema(mol),
    }
)
```

### Upfront Validation, Serialization, and ASE Integration

- **Strict validation:** Malformed geometries, spin-parity mismatches, or unknown bases/functionals raise `GDFTValidationError` (a `ValueError` subclass) immediately before any kernel runs.
- **Full serialization:** `Mole`, mean-field objects (`RHF`, `RKS`, `UHF`, `UKS`), `G16Job`, `G16Result`, and `diel` results support `.to_dict()`, `.to_json()`, and `pickle`.
- **ASE calculator:** Attach `gdft.ase.GDFTCalculator` to any ASE `Atoms` object for ASE `BFGS`/`LBFGS` optimizations, NEB, vibrations, and MD.

## Gaussian 16 (`g16`) Interface

`gdft.g16` provides a structured, mutable Python interface to Gaussian 16 jobs (`G16Job`) alongside the standalone `g16` CLI.

### Parse, Configure, and Run in Python

Parse an existing `.gjf` string into a `G16Job`, inspect or modify any structured setting (`method`, `basis`, `opt`, `freq`, `solvent`, `scrf`, `dispersion`, `nstates`, `nproc`, `temperature`, `freq_scale`, `extra_keywords`), validate upfront, and execute in memory:

```python
from gdft import g16

job = g16.parse(
    """\
%NProcShared=8
#P B3LYP/def2-SVP Opt

Water optimization

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""
)

# Mutate structured options directly or clone with overrides
job.configure(freq=True, solvent="water", scrf="iefpcm", dispersion="gd3bj")
tz_job = job.copy(basis="def2-tzvp", opt=False)
print(tz_job.to_gjf())

res = job.run()
print(res.e_tot, res.converged, res.frequencies)
```

You can also construct a `G16Job` directly from a `gdft.gto.Mole` without writing any raw `.gjf` text:

```python
import gdft
from gdft import g16

mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
job = g16.G16Job.from_mol(mol, method="B3LYP", opt=True, freq=True, nproc=8)
res = job.run()
```

### Standalone `g16` CLI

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
