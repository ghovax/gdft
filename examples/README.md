# `gdft` Examples

Self-contained, runnable Python scripts covering the full `gdft` library. Every script runs strictly in memory without writing files to disk and uses canonical lowercase library names for functionals (`"pbe"`, `"b3lyp"`, `"pbe0"`, `"r2scan"`, `"wb97x-d"`), basis sets (`"def2-svp"`, `"cc-pvdz"`, `"sto-3g"`), and solvents (`"water"`, `"ethanol"`).

## Running the Examples

- Build `libgdft` in `build/` and execute any script directly with `uv`:
  ```sh
  uv run python examples/dft_rks_uks.py
  ```
- Each script validates solver convergence and numerical finiteness, prints formatted summaries in atomic and chemical units, and exits with status 0.

## Molecular DFT and Units

- [`dft_rks_uks.py`](dft_rks_uks.py): Restricted and unrestricted DFT (`pbe`, `b3lyp`, `wb97x-d`) with `d3bj` dispersion on formamide and the hydroxyl radical.
- [`dft_rsh_dispersion.py`](dft_rsh_dispersion.py): Range-separated hybrid (`wb97x-d`), meta-GGA (`r2scan`), and hybrid (`pbe0`) DFT with `d3bj` dispersion for methylene singlet-triplet spin-state gaps.
- [`units_pint.py`](units_pint.py): Duck-typed `pint.Quantity` inputs (coordinates in angstrom and nm, geometry updates, and Hessian/RRHO temperature and pressure) alongside external `pint.UnitRegistry` output conversions across Hartree, $\mathrm{eV}$, $\mathrm{kcal\,mol}^{-1}$, $\mathrm{kJ\,mol}^{-1}$, $\mathrm{cm}^{-1}$, bohr, Debye, and Kelvin.

## Optimization and Reactivity

- [`opt_freq_ase.py`](opt_freq_ase.py): Geometry optimization, analytic Hessian harmonic frequencies ($\mathrm{cm}^{-1}$), thermochemistry, and ASE `GDFTCalculator`.
- [`ts_irc.py`](ts_irc.py): Transition-state saddle-point optimization, imaginary-mode Hessian verification, and bidirectional IRC path following on $\mathrm{HCN}/\mathrm{HNC}$ isomerization.
- [`pes_scan_conformer.py`](pes_scan_conformer.py): Relaxed potential-energy surface bond scan and RKS wavefunction stability analysis.
- [`instanton_tunneling.py`](instanton_tunneling.py): Reaction barrier energetics, imaginary-mode crossover temperature $T_c$, and Wigner quantum tunneling factors.

## Spectroscopy and Excited States

- [`tddft_excited.py`](tddft_excited.py): TDA and TD-DFT singlet/triplet excitations, CPCM aqueous solvatochromism, and excited-state nuclear gradients on formaldehyde.
- [`rttddft_nlr.py`](rttddft_nlr.py): Real-time TD-DFT delta-kick dipole propagation and quadratic/cubic nonlinear optical response ($\beta$, SHG, $\gamma$, and ECD).
- [`vibronic_chiroptical.py`](vibronic_chiroptical.py): Optical rotation dispersion (length and velocity gauge), ECD rotatory strengths, two-photon absorption (TPA), and MCD $B$-terms on chiral $\mathrm{H}_2\mathrm{O}_2$.

## Correlated and Multireference Methods

- [`mp2_ccsd_t.py`](mp2_ccsd_t.py): Wavefunction correlation hierarchy spanning RHF, DF-MP2, CCSD, and CCSD(T) on water.
- [`dlpno_ccsd_t.py`](dlpno_ccsd_t.py): Linear-scaling local correlation DLPNO-MP2 and DLPNO-CCSD(T) on glycolamide.
- [`eom_adc2.py`](eom_adc2.py): Correlated excited states, ionization potentials, and electron affinities via EOM-EE/IP/EA-CCSD and DF-ADC(2).
- [`uccsd_cc_grad.py`](uccsd_cc_grad.py): Open-shell UCCSD radical correlation on $\mathrm{OH}$ and closed-shell CCSD analytic nuclear gradients on water.
- [`casscf_caspt2.py`](casscf_caspt2.py): Multireference CASSCF, DMRG, SHCI, and state-averaged XMS-CASPT2 for bond dissociation and avoided crossings.
- [`dmrg_shci_active.py`](dmrg_shci_active.py): Active-space $\mathrm{CAS}(6,6)$ DMRG and SHCI strong correlation on stretched $\mathrm{N}_2$ triple-bond dissociation.

## Solvation and Drug-Target Analysis

- [`solvation_cpcm_smd.py`](solvation_cpcm_smd.py): Continuum solvation free energies ($\Delta G_{\mathrm{solv}}$ in $\mathrm{kcal\,mol}^{-1}$ and $\mathrm{kJ\,mol}^{-1}$) with CPCM and SMD in water and ethanol.
- [`nmr_epr_props.py`](nmr_epr_props.py): GIAO NMR chemical shieldings ($\mathrm{ppm}$), dipole moment, static polarizability, and radical EPR $g$-tensor and hyperfine coupling ($\mathrm{MHz}$).
- [`eda_sapt_almo.py`](eda_sapt_almo.py): Non-covalent hydrogen-bond energy decomposition via ALMO-EDA, ETS-NOCV, and DF-SAPT0.
- [`counterpoise_fsapt.py`](counterpoise_fsapt.py): Intermolecular binding energetics and functional-group F-SAPT0 partitioning on $\mathrm{H}_2\mathrm{O}$ and $\mathrm{NH}_3$.
- [`qtaim_elf_nci.py`](qtaim_elf_nci.py): Real-space QTAIM critical points, Poincare-Hopf relation, ELF, and NCI descriptors on the water dimer.

## Proteins and Biomolecular QM/MM

- [`protein_xtb_qmmm.py`](protein_xtb_qmmm.py): Linear-scaling GFN2-xTB with ASE calculator verification and subtractive CPCM-DFT/GFN2-xTB QM/MM on a 30-atom solvated peptide cluster.
- [`protein_ligand_eda.py`](protein_ligand_eda.py): Solvated peptide-ligand carbonyl hydrogen-bond binding decomposition via GFN2-xTB, CPCM DFT, and ALMO-EDA.
- [`enzyme_qmmm_opt.py`](enzyme_qmmm_opt.py): Subtractive CPCM-DFT/GFN2-xTB nuclear gradients and steepest-descent geometry relaxation on an 18-atom solvated active-site cluster.

## Relativistic Heavy Elements

- [`relativistic_dcb_x2c.py`](relativistic_dcb_x2c.py): Four-component Dirac-Coulomb, Gaunt, and Breit (4c-DCB) plus scalar spin-free X2C and DLU-X2C on $\mathrm{HF}$ and $\mathrm{HBr}$.
- [`relativistic_soc_ecp.py`](relativistic_soc_ecp.py): Breit-Pauli and SOMF spin-orbit coupling ($\mathrm{cm}^{-1}$, El-Sayed rule) plus $5d$ heavy-element ECP DFT on $\mathrm{AuH}$.
- [`x2c_epr_zfs.py`](x2c_epr_zfs.py): Scalar-relativistic DKH2 and picture-change-free X2C hyperfine couplings ($\mathrm{MHz}$) on $\mathrm{OH}$ plus zero-field splitting ($D, E$ in $\mathrm{cm}^{-1}$) on triplet $\mathrm{O}_2$.

## Periodic Materials and Solids

- [`pbc_pw_stress.py`](pbc_pw_stress.py): Periodic plane-wave DFT (`pbe`), atomic forces, and cell stress tensor ($\mathrm{GPa}$) on diamond silicon.
- [`vasp_pw_relax.py`](vasp_pw_relax.py): In-memory VASP `INCAR`/`POSCAR`/`KPOINTS` ionic relaxation (`OUTCAR`, `CONTCAR`, `vasprun.xml`) and periodic ASE `GDFTCalculator` verification on diamond silicon.
- [`pbc_gw_bse.py`](pbc_gw_bse.py): Periodic $k$-point $G_0W_0$ quasiparticle band gaps, BSE optical excitons, MP2, and RPA correlation on crystalline $\mathrm{LiH}$.
- [`pbc_wannier_gipaw.py`](pbc_wannier_gipaw.py): Maximally localized Wannier functions, QWZ Chern topological invariant, and solid-state GIPAW NMR ($\mathrm{ppm}$) and EFG.
- [`pbc_negf_transport.py`](pbc_negf_transport.py): Ballistic NEGF transmission $T(E)$, Landauer conductance $G(E_F)$, and $I(V)$ curve alongside Dudarev $\mathrm{DFT}+U$ and linear-response $U$.
- [`pbc_dfpt_phonons.py`](pbc_dfpt_phonons.py): Periodic DFPT phonon modes ($\mathrm{cm}^{-1}$) on crystalline $\mathrm{He}$ and Allen-Dynes electron-phonon superconducting $T_c$.
- [`pbc_ncmag_spin.py`](pbc_ncmag_spin.py): Two-component non-collinear Stoner-Hubbard magnetism and spin-orbit magnetic anisotropy energy (MAE in $\mathrm{meV}$).

## Quantum Monte Carlo, Embedding, and Dynamics

- [`afqmc_vmc.py`](afqmc_vmc.py): Phaseless auxiliary-field QMC (AFQMC) and Slater-Jastrow VMC and DMC with Jastrow optimization.
- [`aimd_mlip.py`](aimd_mlip.py): Active-learning ab initio molecular dynamics with an $O(N)$ ACE delta-ML potential over GFN2-xTB and PBE.
- [`dmet_dmft_embed.py`](dmet_dmft_embed.py): Quantum embedding via 2-site DMET on the 1D Hubbard ring and exact-diagonalization DMFT on the Bethe lattice.

## Gaussian 16, Autodiff, and Data Pipelines

- [`g16_gjf_route.py`](g16_gjf_route.py): Gaussian 16 `.gjf` route parsing, immutable `G16Job` configuration, in-memory execution, `.log` parsing, and `.fchk` round-trip.
- [`g16_link1_formchk.py`](g16_link1_formchk.py): Multi-step `--Link1--` compound Gaussian 16 job with Z-matrix geometry parsing, `Geom=Check` chaining, and in-memory `.log` parsing.
- [`autodiff_interop.py`](autodiff_interop.py): Differentiable quantum chemistry (`gdft.ad` gradients, VJP, electric-field and loss differentiation) plus in-memory ASE, XYZ, NPZ, Molden, FCHK, and DLPack interoperability.
- [`dataframe_interop.py`](dataframe_interop.py): Structured screening pipelines into NumPy structured arrays, DataFrames (`pandas` and `polars`), in-memory CSV, JSON, QCSchema, ASE, Molden, and DLPack.
