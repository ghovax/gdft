# Running Calculations in Python

This guide showcases the full breadth of `gdft`'s Python API across SCF/DFT, analytic derivatives, thermochemistry, geometry optimization, zero-waste PES scans, post-HF correlation, excited states, solvation, spectroscopy, ASE, MolSSI QCSchema, and structured `G16Job` control. Every numerical kernel executes in compiled double-precision C11 strictly in memory.

## Single Points, Functionals, and Mean-Field Modifiers

Switch cleanly across HF, LDA, GGA, meta-GGA, global hybrids, and range-separated hybrids, and chain density fitting, continuum solvation (`ddCOSMO`, `IEFPCM`, `CPCM`, `SMD`), dispersion (`D3`), scalar relativity (`X2C`), or second-order convergence (`newton`):

```python
import gdft
from gdft import dft, scf

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-tzvp",
)

# Closed-shell hybrid DFT with density fitting, linear-scaling ddCOSMO, and D3(BJ)
mf = mol.RKS(xc="wb97xd").density_fit().ddCOSMO(solvent="water").D3().run()
print("Energy (Ha):", mf.e_tot)
print("Dipole (Debye):", mf.dip_moment())
pop, chg = mf.mulliken_pop()

# Open-shell radical (UHF / UKS / ROHF) with spin-contamination check
rad = gdft.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1)
uhf = scf.UHF(rad).density_fit().run()
s2, mult = uhf.spin_square()

# Scalar-relativistic X2C + Newton-Raphson convergence for difficult cases
mf_rel = dft.RKS(mol, xc="pbe0").x2c().newton().run()
```

## Analytic Gradients, Hessians, and Thermochemistry

Compute analytic nuclear gradients, analytic second derivatives (4D `(natm, natm, 3, 3)` Cartesian Hessians matching PySCF), harmonic vibrational modes, and RRHO thermochemistry without writing temporary files:

```python
import gdft
from gdft import hessian

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
mf = mol.RKS(xc="b3lyp").density_fit().run()

grad = mf.Gradients().kernel()  # shape (natm, 3), Ha/bohr
hess = mf.Hessian().kernel()    # shape (natm, natm, 3, 3), Ha/bohr^2

harm = hessian.thermo.harmonic_analysis(mol, hess)
thermo = hessian.thermo.thermo(mf, harm["freq_au"], temperature=298.15, pressure=101325.0)
print("Frequencies (cm^-1):", harm["freq_wavenumber"])
print("Zero-point energy (Ha):", thermo["ZPE"][0])
print("Gibbs free energy (Ha):", thermo["G_tot"][0])
```

## Geometry Optimization, TS/IRC, and Zero-Waste PES Scans

Optimize geometries (redundant internal coordinates / `TRIC`, `GEDIIS`, `P-RFO`), chain downstream calculations directly on the optimized `Mole`, and reuse converged wavefunctions (`guess=prev_mf`) across rigid or relaxed PES scans so zero SCF iterations are wasted:

```python
import numpy as np
import gdft
from gdft import dft, geomopt, hessian

mol = gdft.M(atom="H 0 0 0; H 0 0 0.85", basis="def2-svp")
ks = dft.RKS(mol, xc="b3lyp").density_fit()

# Optimize geometry and immediately evaluate analytic Hessian + MP2 on the relaxed structure
mol_opt = ks.optimize(max_steps=50)
mf_opt = dft.RKS(mol_opt, xc="b3lyp").density_fit().run(guess=ks)
harm = hessian.thermo.harmonic_analysis(mol_opt, mf_opt.Hessian().kernel())
e_mp2_corr, _ = mol_opt.RHF().run().MP2().kernel()

# Custom rigid PES scan with warm wavefunction handoff across geometries
prev_mf = None
scan_energies = []
for r in np.linspace(0.65, 1.40, 10):
    m = gdft.M(atom=f"H 0 0 0; H 0 0 {r}", basis="def2-svp")
    mf = dft.RKS(m, xc="b3lyp").density_fit().run(guess=prev_mf)
    scan_energies.append(mf.e_tot)
    prev_mf = mf

# One-line PySCF-style PES scanner or built-in internal-coordinate relaxed scan
scanner = ks.as_scanner()
e_at_090 = scanner(gdft.M(atom="H 0 0 0; H 0 0 0.90", basis="def2-svp"))
relaxed = ks.scan([geomopt.bond_scan_mod(0, 1, nsteps=5, step_bohr=0.1)], relaxed=True)
```

## Post-HF Correlation and Excited States

Run density-fitted `MP2` (including analytic gradients and Hessians), direct `DF-CCSD` / `DF-CCSD(T)`, `EOM-CCSD`, `CASSCF`, and `TDA`/`TDDFT` from the same converged mean-field object:

```python
import gdft

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
hf = mol.RHF().density_fit().run()

# DF-MP2 energy, analytic gradient, and analytic Hessian
mp2 = hf.MP2().run()
mp2_grad = mp2.nuc_grad_method().kernel()
mp2_hess = mp2.Hessian().kernel()

# Direct DF-CCSD and CCSD(T) triples
mycc = hf.CCSD().run()
e_ccsd_t = mycc.e_tot + mycc.ccsd_t()

# CASSCF active space
cas = hf.CASSCF(ncas=4, nelecas=4).run()

# TD-DFT vertical excitations and oscillator strengths
ks = mol.RKS(xc="cam-b3lyp").density_fit().run()
td = ks.TDDFT(nstates=6).run()
print("Excitation energies (Ha):", td.e)
print("Oscillator strengths:", td.oscillator_strength())
```

## Spectroscopy, Localization, and Semiempirical Screening

```python
import gdft
from gdft import lo, semiempirical, tools

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
mf = mol.RKS(xc="b3lyp").density_fit().run()

# GIAO-NMR shielding, static polarizability, and wavefunction stability
nmr = mf.NMR().kernel()
alpha = mf.Polarizability().kernel()
stable = mf.stability()

# Foster-Boys localized orbitals (compiled C11)
c_occ = mf.mo_coeff[:, mf.mo_occ > 0]
c_boys = lo.Boys(mol, c_occ).kernel()

# Fast in-memory PM7 semiempirical screening + zero-disk Molden/FCHK export
pm7 = semiempirical.PM7(mol).run()
molden_text = tools.molden_string(mol, mf.mo_coeff, mf.mo_energy, mf.mo_occ)
fchk_text = tools.fchk_string(mf)
```

## Ecosystem Integration: ASE, MolSSI QCSchema, Serialization, and `G16Job`

`gdft` plugs directly into the standard Python computational chemistry ecosystem without custom workflow DSLs:

```python
import json
from ase import Atoms
from ase.optimize import BFGS
import gdft
from gdft import ase as gdft_ase, g16, qcschema

# 1. ASE calculator for ASE optimizers, NEB, MD, and Vibrations
atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.85]])
atoms.calc = gdft_ase.GDFTCalculator(xc="b3lyp", basis="def2-svp")
BFGS(atoms, logfile=None).run(fmax=1e-3)

# 2. MolSSI QCSchema AtomicInput / AtomicResult (QCEngine, QCArchive, QuAcc, Jobflow)
mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp")
qc_res = qcschema.compute(
    {
        "driver": "hessian",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.mol_to_qcschema(mol),
    }
)
payload = json.dumps(qc_res)

# 3. Structured, mutable, JSON-serializable G16Job
job = g16.G16Job.from_mol(mol, method="B3LYP", opt=True, freq=True, solvent="water", scrf="smd")
job.configure(dispersion="gd3bj", nproc=8)
res = job.run()
saved_json = res.to_json()
```
