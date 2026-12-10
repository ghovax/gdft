# `gdft` Examples

Self-contained, runnable Python scripts demonstrating the core workflows of `gdft`. Every script runs strictly in memory without writing files to disk and uses canonical lowercase library names for functionals (`"pbe"`, `"b3lyp"`, `"pbe0"`), basis sets (`"def2-svp"`, `"cc-pvdz"`, `"6-31g"`), and solvents (`"water"`).

## Running the Examples

- Build `libgdft` in `build/` and run any script directly with `uv`:
  ```sh
  uv run python examples/01_dft_and_units.py
  ```
- Every example prints formatted numerical summaries in atomic and chemical units and exits with status 0.

## Workflow Index

- [`01_dft_and_units.py`](01_dft_and_units.py): Restricted (RKS) and unrestricted (UKS) DFT single points plus `gdft.units` and `pint.Quantity` conversions (Hartree, eV, kcal/mol, kJ/mol, bohr, angstrom, Debye, K).
- [`02_opt_freq_ase.py`](02_opt_freq_ase.py): Geometry optimization, analytic nuclear Hessian, harmonic vibrational frequencies and thermochemistry, and ASE calculator interoperability.
- [`03_ts_and_irc.py`](03_ts_and_irc.py): Transition-state optimization on HCN/HNC isomerization, analytic Hessian verification of the single imaginary mode, and intrinsic reaction coordinate (IRC) path following.
- [`04_excited_states_tddft.py`](04_excited_states_tddft.py): TDA and full TD-DFT singlet and triplet excitations, CPCM solvated TD-DFT, and excited-state analytic nuclear gradients.
- [`05_correlated_mp2_ccsd.py`](05_correlated_mp2_ccsd.py): Wavefunction correlation hierarchy covering DF-MP2, canonical CCSD, CCSD(T), local DLPNO-CCSD(T), and excited-state EOM-CCSD.
- [`06_solvation_nmr_eda.py`](06_solvation_nmr_eda.py): Continuum solvation (CPCM and SMD), dipole moment, static polarizability, GIAO NMR shieldings, and intermolecular energy decomposition (ALMO-EDA and DF-SAPT0).
- [`07_biomolecular_xtb_qmmm.py`](07_biomolecular_xtb_qmmm.py): Linear-scaling GFN2-xTB energy and analytic gradients on a solvated dipeptide cluster, combined with continuum solvation and subtractive plus electrostatic QM/MM.
- [`08_periodic_solids_pbc.py`](08_periodic_solids_pbc.py): Periodic plane-wave DFT with forces and stress tensor alongside periodic k-point G0W0 and BSE optical excitations.
- [`09_g16_wrapper.py`](09_g16_wrapper.py): Pure-Python `gdft.g16` workflow for parsing `.gjf` input, configuring `G16Job`, running in memory, and parsing `.log` output.
- [`10_autodiff_interop.py`](10_autodiff_interop.py): Differentiable quantum chemistry (`gdft.ad` gradients, VJPs, field response, and implicit loss differentiation) plus in-memory NumPy, ASE, XYZ, NPZ, Molden, and DLPack interoperability.
