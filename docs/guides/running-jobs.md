# Running `g16` Jobs by Example

This guide shows complete, copy-pasteable `.gjf` inputs for the most common quantum chemistry workflows in `gdft`, along with what to look for in the resulting `.log` file. All examples run directly with `./build/g16 <file>.gjf`.

## Single-Point Energies (HF, DFT, MP2, Coupled Cluster)

A single-point calculation (`SP`, the default when no job type is specified) evaluates the electronic energy at a fixed geometry. Prefix the route with `#P` to print each SCF cycle, `#N` for standard output, or `#T` for terse output.

### Hybrid DFT with Dispersion (`B3LYP` and `wB97XD`)

```text
#P B3LYP/def2-TZVP EmpiricalDispersion=GD3BJ

Water single-point energy with D3(BJ) dispersion

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** `g16` prints the molecular orientation, symmetry group, basis size (`NBasis`), per-cycle SCF energies and density changes (`RMSDP`, `MaxDP`), the converged `SCF Done: E(RB3LYP) = ...` line (including the GD3BJ dispersion energy), orbital energies, Mulliken charges, and the dipole moment.

### Correlated Wavefunction (`MP2/cc-pVTZ` and `CCSD(T)`)

```text
#P MP2/cc-pVTZ

Water RI-MP2 single-point energy

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** After `SCF Done`, `g16` reports the frozen-core orbital count, the MP2 correlation energy `E2 = ...`, and the total correlated energy `EUMP2 = ...`. Replace `MP2` with `CCSD` or `CCSD(T)` for coupled-cluster single points and gradients.

### Open-Shell Systems (`UHF`/`UKS` and `ROHF`/`ROKS`)

Singlets default to restricted (`R`) wavefunctions and higher spin multiplicities default to unrestricted (`U`). Add an explicit `U` or `RO` prefix (for example `UB3LYP/def2-SVP` or `ROHF/6-31G(d)`) to override the default, and use `Guess=Mix` to break alpha/beta symmetry on open-shell singlets.

## Geometry Optimization

Add `Opt` to minimize the nuclear energy in redundant internal coordinates using the Berny optimizer.

```text
#P B3LYP/6-31G(d) Opt

Water equilibrium geometry optimization

0 1
O  0.000000  0.000000  0.100000
H  0.000000  0.800000 -0.450000
H  0.000000 -0.800000 -0.450000
```

**What to expect in the log:** At each optimization step, `g16` prints the forces and the four Berny convergence criteria (`Maximum Force`, `RMS Force`, `Maximum Displacement`, `RMS Displacement`) with `YES`/`NO` flags. When all four reach `YES`, the log prints `Optimization completed` followed by the stationary point geometry.

### Transition States and Constrained Scans

- **Transition-state search:** use `Opt=(TS,CalcFC)` (or `Opt=QST2` / `Opt=QST3` with reactant and product geometries) to converge to a first-order saddle point, followed by `Freq` to verify a single imaginary mode and `IRC` to trace the reaction path.
- **Constrained optimization or relaxed scan:** add `Opt=ModRedundant` and list internal coordinate modifications after a blank line following the geometry (for example `B 1 2 F` to freeze bond 1-2, or `D 1 2 3 4 S 18 10.0` to scan a dihedral in 18 steps of 10 degrees).

## Harmonic Frequencies and Thermochemistry

Combine `Opt Freq` in a single route to optimize the geometry and immediately run an analytic second-derivative calculation at the stationary point. `g16` automatically splits `Opt Freq` into two internal steps.

```text
#P B3LYP/def2-SVP Opt Freq Scale=0.9614

Water optimization, analytic frequencies, and scaled thermochemistry

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** `g16` prints the harmonic frequencies in cm^-1, reduced masses, force constants, IR intensities, normal-mode displacement vectors, and the full thermochemistry block (zero-point vibrational energy, thermal corrections to energy, enthalpy, and Gibbs free energy, plus translational, rotational, and vibrational entropies). When `Scale=0.9614` is given, both unscaled and scaled thermochemistry values are reported.

## Excited States with TD-DFT and TDA

Use `TD` for full linear-response TD-DFT (Casida equations) or `TDA` for the Tamm-Dancoff approximation.

```text
#P CAM-B3LYP/def2-SVP TD=(NStates=6,Singlets)

Formaldehyde vertical singlet excitations

0 1
C   0.000000   0.000000  -0.530000
O   0.000000   0.000000   0.675000
H   0.000000   0.935000  -1.115000
H   0.000000  -0.935000  -1.115000
```

**What to expect in the log:** After ground-state SCF, `g16` prints the Davidson iterations and a block for each excited state containing the excitation energy (eV and nm), oscillator strength (`f=...`), `<S**2>`, and dominant occupied-to-virtual orbital transitions. To optimize an excited state, combine `Opt` with `TD=(NStates=6,Root=1)`.

## Solvation with PCM, SMD, and Custom Solvents

`gdft` supports implicit solvation with `IEFPCM` (default `PCM`), `CPCM`, and `SMD` across more than 190 built-in solvents, including analytic gradients, Hessians, and TD-DFT solvation.

### Built-In Solvent (`SMD`)

```text
#P B3LYP/def2-SVP SCRF=(SMD,Solvent=Water) Opt

Water optimized in SMD aqueous continuum

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

### Custom Generic Solvent (Inline Parameters)

Instead of appending a trailing parameter block, `g16` accepts custom dielectric and cavity parameters directly inline inside `SCRF=(...)`:

```text
#P B3LYP/def2-SVP SCRF=(IEFPCM,Solvent=Generic,Eps=32.613,EpsInf=1.765,RSolv=1.855)

Water in a custom dielectric medium

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

Supported inline parameters include `Eps`, `Dielectric`, `EpsInf`, `RSolv`, `Radii=UFF|Bondi|SMD`, `Alpha`, `A0`, `NSph`, `RMin`, `Surface=SWIG|ISWIG`, `SphereOnH=Yes|No`, and `NonEq`.

## NMR Shielding, Population Analysis, and Wavefunction Exports

### GIAO NMR Chemical Shielding

```text
#P B3LYP/def2-TZVP NMR=GIAO

Water GIAO NMR shielding tensors

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** `g16` reports the isotropic shielding (ppm), anisotropy, full 3x3 shielding tensor, and principal eigenvalues for each atom. Use `NMR=(GIAO,Atoms=(1,2))` to restrict the output to selected atoms.

### Atomic Charges and Wavefunction Files

- **Charge schemes:** request `Pop=(Hirshfeld,CM5,ChelpG,MK,NBO)` to compute stockholder Hirshfeld, CM5, electrostatic-potential fitted (CHELPG and Merz-Kollman), and NBO/NPA charges alongside Mulliken and Lowdin populations.
- **Static polarizability:** add `Polar` to compute the 3x3 analytic CPHF dipole polarizability tensor.
- **Wavefunction and cube exports:** add `Output=WFN`, `Output=WFX`, `Output=MOLDEN`, or `Cube=(Density|Orbitals|Potential)` to write standard wavefunction or volumetric cube files.

## Multi-Fragment Counterpoise BSSE

Compute Boys-Bernardi basis-set superposition error (BSSE) corrected interaction energies by tagging atoms with `Fragment=N` and listing the complex and fragment charge/multiplicity pairs on the charge line:

```text
#P B3LYP/6-31G(d) EmpiricalDispersion=GD3BJ Counterpoise=2

Helium dimer counterpoise interaction energy

0 1 0 1 0 1
He(Fragment=1)  0.0000  0.0000  0.0000
He(Fragment=2)  0.0000  0.0000  RHe

Variables:
RHe 2.97
```

**What to expect in the log:** `g16` evaluates the dimer, each monomer in the dimer ghost basis, and each monomer in its own basis, reporting `Counterpoise corrected energy` and `BSSE energy`.

## Composable Python Workflows and Zero-Waste PES Scans

Every electronic-structure stage can be composed programmatically in C (`gdft_wf_plan`, `gdft_exec_workflow`) or Python (`gdft.workflow.Workflow`) with automatic in-memory geometry and wavefunction handoff.

- Branching DAG workflows: optimize a geometry once and fan out harmonic frequencies, MP2, CCSD(T), TDDFT, and NMR from the converged structure without writing checkpoint files to disk.
- PySCF-style thermochemistry and scanners: compute harmonic modes with `gdft.hessian.thermo.harmonic_analysis(mol, hess)`, RRHO thermochemistry with `gdft.hessian.thermo.thermo(mf, freq_au, temperature=298.15, pressure=101325.0)`, and one-line PES scanners with `mf.as_scanner()`.
- Custom PES scans with zero-waste state reuse: pass `guess=prev_mf` into `mf.kernel(guess=prev_mf)` or `Optimizer.kernel(guess=prev_mf)` to carry the converged density matrix from scan point `k` into point `k + 1`.
- Built-in internal-coordinate scans and semiempirical screening: use `mf.scan([geomopt.bond_scan_mod(0, 1, nsteps=5, step_bohr=0.1)], relaxed=True)` for rigid or relaxed scans, `gdft.semiempirical.PM7(mol).run()` for fast in-memory PM7 energies and gradients, and `gdft.tools.xyz_string` / `molden_string` / `fchk_string` for zero-disk wavefunction formatting.

```python
from gdft import gto, scf, workflow

mol = gto.M(atom="H 0 0 0; H 0 0 0.85", basis="def2-svp")
hf = scf.RHF(mol)
res = (
    workflow.Workflow(mol, default_scf=hf)
    .add_opt("opt")
    .add_hess("freq", depends_on="opt")
    .add_mp2("mp2", depends_on="opt")
    .run()
)

prev = None
for r_ang in (0.72, 0.74, 0.76, 0.78):
    m = gto.M(atom=f"H 0 0 0; H 0 0 {r_ang}", basis="def2-svp")
    mf = scf.RHF(m)
    mf.kernel(guess=prev)
    prev = mf
```
