# `gdft` Examples

Self-contained, runnable Python scripts covering the full `gdft` library. Every script runs strictly in memory without writing files to disk and uses canonical lowercase library names for functionals (`"pbe"`, `"b3lyp"`, `"pbe0"`, `"wb97x-d"`), basis sets (`"def2-svp"`, `"cc-pvdz"`, `"sto-3g"`), and solvents (`"water"`, `"ethanol"`).

## Running the Examples

- Build `libgdft` in `build/` and execute any script directly with `uv`:
  ```sh
  uv run python examples/dft_rks_uks.py
  ```
- Each script validates solver convergence and numerical finiteness, prints formatted summaries in atomic and chemical units, and exits with status 0.

## Molecular DFT and Units

- [`dft_rks_uks.py`](dft_rks_uks.py): Restricted and unrestricted DFT (`pbe`, `b3lyp`, `wb97x-d`) with `d3bj` dispersion on formamide and the hydroxyl radical.
- [`units_pint.py`](units_pint.py): CODATA atomic-unit conversions and `pint.Quantity` dimensional analysis across Hartree, eV, kcal/mol, kJ/mol, cm^-1, bohr, Debye, and Kelvin.

## Optimization and Reactivity

- [`opt_freq_ase.py`](opt_freq_ase.py): Geometry optimization, analytic Hessian harmonic frequencies, thermochemistry, and ASE `GDFTCalculator`.
- [`ts_irc.py`](ts_irc.py): Transition-state saddle-point optimization, imaginary-mode Hessian verification, and bidirectional IRC path following on HCN/HNC isomerization.

## Spectroscopy and Excited States

- [`tddft_excited.py`](tddft_excited.py): TDA and TD-DFT singlet/triplet excitations, CPCM aqueous solvatochromism, and excited-state nuclear gradients on formaldehyde.
- [`rttddft_nlr.py`](rttddft_nlr.py): Real-time TD-DFT delta-kick dipole propagation and quadratic/cubic nonlinear optical response (static beta, SHG, gamma, and ECD).

## Correlated and Multireference Methods

- [`mp2_ccsd_t.py`](mp2_ccsd_t.py): Wavefunction correlation hierarchy spanning RHF, DF-MP2, CCSD, and CCSD(T) on water.
- [`dlpno_ccsd_t.py`](dlpno_ccsd_t.py): Linear-scaling local correlation DLPNO-MP2 and DLPNO-CCSD(T) on glycolamide.
- [`eom_adc2.py`](eom_adc2.py): Correlated excited states, ionization potentials, and electron affinities via EOM-EE/IP/EA-CCSD and DF-ADC(2).
- [`casscf_caspt2.py`](casscf_caspt2.py): Multireference CASSCF, DMRG, SHCI, and state-averaged XMS-CASPT2 for bond dissociation and avoided crossings.

## Solvation and Drug-Target Analysis

- [`solvation_cpcm_smd.py`](solvation_cpcm_smd.py): Continuum solvation free energies with CPCM and SMD in water and ethanol.
- [`nmr_epr_props.py`](nmr_epr_props.py): GIAO NMR chemical shieldings, dipole moment, static polarizability, and radical EPR g-tensor and hyperfine coupling.
- [`eda_sapt_almo.py`](eda_sapt_almo.py): Non-covalent hydrogen-bond energy decomposition via ALMO-EDA, ETS-NOCV, and DF-SAPT0.
- [`qtaim_elf_nci.py`](qtaim_elf_nci.py): Real-space QTAIM critical points, Poincare-Hopf relation, ELF, and NCI descriptors on the water dimer.

## Proteins and Biomolecular QM/MM

- [`protein_xtb_qmmm.py`](protein_xtb_qmmm.py): Linear-scaling GFN2-xTB with ASE calculator verification and subtractive CPCM-DFT/GFN2-xTB QM/MM on a 30-atom solvated peptide cluster.

## Relativistic Heavy Elements

- [`relativistic_dcb_x2c.py`](relativistic_dcb_x2c.py): Four-component Dirac-Coulomb, Gaunt, and Breit (4c-DCB) plus scalar spin-free X2C and DLU-X2C on HF and HBr.

## Periodic Materials and Solids

- [`pbc_pw_stress.py`](pbc_pw_stress.py): Periodic plane-wave DFT (`pbe`), atomic forces, and cell stress tensor in GPa on diamond silicon.
- [`pbc_gw_bse.py`](pbc_gw_bse.py): Periodic k-point G0W0 quasiparticle band gaps, MP2, and RPA correlation on crystalline LiH.
- [`pbc_wannier_gipaw.py`](pbc_wannier_gipaw.py): Maximally localized Wannier functions, QWZ Chern topological invariant, and solid-state GIPAW NMR and EFG.
- [`pbc_negf_transport.py`](pbc_negf_transport.py): Ballistic NEGF transmission, Landauer conductance, and I(V) curve alongside Dudarev DFT+U and linear-response U.

## Quantum Monte Carlo and Dynamics

- [`afqmc_vmc.py`](afqmc_vmc.py): Phaseless auxiliary-field QMC (AFQMC) and Slater-Jastrow VMC and DMC with Jastrow optimization.
- [`aimd_mlip.py`](aimd_mlip.py): Active-learning ab initio molecular dynamics with an O(N) ACE delta-ML potential over GFN2-xTB and PBE.

## Gaussian 16 and Autodiff Interop

- [`g16_wrapper.py`](g16_wrapper.py): Pure-Python `gdft.g16` front end for `.gjf` parsing, immutable `G16Job` configuration, in-memory execution, `.log` parsing, and `.fchk` round-trip.
- [`autodiff_interop.py`](autodiff_interop.py): Differentiable quantum chemistry (`gdft.ad` gradients, VJP, electric-field and loss differentiation) plus in-memory ASE, XYZ, NPZ, Molden, FCHK, and DLPack interoperability.
- [`dataframe_interop.py`](dataframe_interop.py): Structured screening pipelines into NumPy structured arrays, DataFrames (`pandas` and `polars`), in-memory CSV, JSON, QCSchema, ASE, Molden, and DLPack.
