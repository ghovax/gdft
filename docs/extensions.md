# Extensions Beyond PySCF

`gdft` mirrors the standard PySCF Python API (`Mole`, `RHF`, `RKS`, `UKS`, `MP2`, `CCSD`, `TDDFT`, `CASSCF`, `Gradients`, `Hessian`, `density_fit`, `ddCOSMO`) so existing PySCF scripts and AI coding agents work immediately, while extending the library with native C11 engines, differentiable physics, Gaussian 16 tooling, and ecosystem bridges beyond PySCF.

## Atomic Units Convention

- **All numerical outputs are returned in atomic units:** energies in Hartree ($\mathrm{E_h}$), nuclear coordinates and lengths in bohr ($a_0$), gradients and forces in $\mathrm{E_h} / a_0$, Hessians in $\mathrm{E_h} / a_0^2$, dipole moments in $e \cdot a_0$, polarizabilities in $e^2 a_0^2 / \mathrm{E_h}$, first hyperpolarizabilities $\beta$ in $e^3 a_0^3 / \mathrm{E_h}^2$, second hyperpolarizabilities $\gamma$ in $e^4 a_0^4 / \mathrm{E_h}^3$, and internal vibrational frequencies in $\mathrm{E_h} / \hbar$.
- **External `pint` interoperability:** `gdft` accepts duck-typed `pint.Quantity` values directly at Python input boundaries and expects callers to perform output unit conversions (such as $\mathrm{kcal\,mol}^{-1}$, $\mathrm{eV}$, $\mathrm{cm}^{-1}$, $\text{\AA}$, or Debye) with their own standard `pint.UnitRegistry()`. Internal CODATA conversion factors stay private in `gdft._units` rather than exposing a separate public units wrapper module.

## Pure-Python Gaussian 16 Front End (`gdft.g16`)

- **Structured, editable job model:** `gdft.g16` (`G16Job`, `G16Result`, `parse`, `parse_gjf`, `run`, `to_mol`) parses `.gjf` route cards, Z-matrices, `Gen`/`GenECP` blocks, and `IOp` overlays into JSON-serializable Python objects executed directly against compiled `libgdft`.
- **Log, checkpoint, and solvent tooling:** `gdft.g16.logparse` parses `.gjf`, `.log`, `.fchk`, `.cube`, and `.sdf` files; `gdft.g16.formchk` converts binary checkpoints to formatted `.fchk`; `gdft.g16.solvents` ships Gaussian 16 SMD/PCM solvent tables; and the `g16` CLI runs standard `.gjf` files from the shell ([Gaussian 16 Reference](g16.md)).

## Automatic Differentiation and Differentiable ML-XC (`gdft.ad`, `gdft.ml`)

- **Analytic and implicit reverse-mode AD:** `gdft.ad` provides `grad`, `scf_vjp`, `mp2_vjp`, `tddft_vjp`, `ddcosmo_vjp`, `ad_dft_vjp`, `ad_implicit_vjp`, `opt_vjp`, `basis_grad`, `field_grad`, `cphf_response`, `loss_grad`, and `revolve_schedule` backed by C11 derivative kernels (`src/drv/ad_basis.c`).
- **PyTorch and JAX VJP primitives:** Lazy-imported `torch_energy`, `torch_forces`, `torch_ad_dft`, `jax_energy`, `jax_grad`, and `jax_ad_dft` plug `libgdft` SCF and response solvers directly into PyTorch autograd and JAX `grad`/`vmap` graphs.
- **Callback and neural XC functionals inside C11 SCF:** `gdft.define_xc_` and `gdft.ml` (`LocalHybridMLXC`, `eval_ex_hf`, `mlxc_eval`, `DeltaMLCommittee`, `ActiveLearningDriver`, `GapGatedDeltaMLDriver`) evaluate user-defined or machine-learned XC functionals and exact-exchange energy densities $e_x^{\mathrm{HF}}$ directly inside C11 quadrature and nuclear gradients.

## Zero-Copy DLPack, Array API, ASE, QCSchema, and C-ABI Bridges

- **Zero-copy tensor exchange and chemistry formats:** `gdft.ad.GDFTDLPackTensor` (re-exported at top level) provides zero-copy DLPack and Python Array API views, `gdft.ml.batch_run` runs batched C11 SCF/force evaluations concurrently, and `gdft.tools` handles in-memory XYZ, Molden, FCHK, Cube, and TREXIO serialization.
- **Unified ASE calculators:** `gdft.GDFTCalculator` and `gdft.GFN2XTBCalculator` (`gdft.calculator`) subclass `ase.calculators.calculator.Calculator` directly for molecular and periodic plane-wave single points, forces, stresses, geometry optimization, NEB, and molecular dynamics.
- **MolSSI QCSchema v1:** `gdft.qcschema` dispatches `AtomicInput` payloads and returns schema-compliant `AtomicResult` objects for workflow engines such as QCEngine, QuAcc, and Jobflow.
- **Tier-2 zero-copy $O(N)$ C-ABI bridges (`gdft.bridge`):** `BridgeConfig`, `BridgeFrame`, `Phono3pyBridge`, `IPIBridge`, and `PLUMEDBridge` (`src/drv/bridge.c`, `include/gdft/gdft_bridge.h`) provide versioned frame views, CODATA unit conversions, virial/stress mapping, i-PI wire codecs, PLUMED collective-variable biases, and FC2/FC3 acoustic sum rules, while `WannierBridge` lives in `gdft.pbc.wannier`.

## Linear-Scaling $O(N)$ Semiempirical, QM/MM, and Embedding

- **Linear-scaling $O(N)$ BCSR SP2 `GFN2-xTB` and `PM7` (`gdft.semiempirical`):** `GFN2XTB` (`XTB`, `GFN2XTBCalculator`) with GBSA implicit solvation and `PM7` (`AM1`, `PM6`, `MNDO`) run native C11 2D-tiled BCSR and Weyl-bounded Rubensson SP2 density-matrix purification (`src/drv/semi/xtb.c`, `src/scf/nddo.c`), supporting large solvated biomolecular systems ($2{,}000+$ atoms).
- **Multiscale QM/MM and wavefunction-in-DFT embedding (`src/drv/embed/embed.c`):** Native C11 polarizable Thole QM/MM and Huzinaga projection-based WF-in-DFT embedding pair directly with DFT, post-HF, and semiempirical drivers.

## Real-Time TDDFT, Ehrenfest Dynamics, and Nonlinear Optical Response

- **Real-time electron and nuclear dynamics (`gdft.rttddft`):** `RTTDDFT` runs native C11 unitary 2nd-order Magnus (`MAGNUS2`) and enforced time-reversal symmetry (`ETRS`) propagation under delta, Gaussian, and continuous-wave fields (`FIELD_DELTA`, `FIELD_GAUSS`, `FIELD_CW`), producing broadband absorption and HHG spectra (`spectrum`, `isotropic_spectrum`) via `gdft_fft1d` and coupled Velocity-Verlet Ehrenfest nuclear dynamics.
- **Quadratic and cubic nonlinear optics (`gdft.nlr`):** `NLR` computes Krylov-backed static and dynamic first hyperpolarizabilities $\beta$ (`hyperpolar_beta`, including SHG and EOPE), static second hyperpolarizabilities $\gamma$ (`hyperpolar_gamma`), gauge-invariant optical rotation $G'(\omega)$ (`ord`), linear and circular two-photon absorption (TPA), length/velocity ECD rotatory strengths, and MCD Faraday $B$-terms (`tpa_cd`).

## Energy Decomposition Analysis and Real-Space Density Topology

- **ALMO-EDA and ETS-NOCV (`gdft.almo`):** `ALMOEDA` decomposes intermolecular interaction energies into frozen, polarization, and charge-transfer components with complementary occupied-virtual (COV) orbitals; `ETSNOCV` computes natural orbitals for chemical valence and deformation densities.
- **Density-fitted SAPT (`gdft.sapt`):** `SAPT` and `FSAPT` implement native C11 DF-SAPT0, SAPT2+(3), and functional-group F-SAPT0 over shared DF and Krylov CPHF primitives.
- **Real-space topology (`gdft.topology`):** `eval_density`, `eval_elf`, `eval_nci`, `find_cps`, `poincare_hopf`, and `bader_charges` deliver native C11 QTAIM critical-point search, Bader basin integration, Becke-Edgecombe ELF, and NCI reduced density gradient analysis reusing `src/xc/` AO evaluation and Becke quadrature.

## Relativistic, Periodic Solids, On-the-Fly MLIP, and Quantum Monte Carlo

- **Relativistic 4c-DCB and spinor X2C (`gdft.x2c`):** `DHF`, `dcb_scf`, `dcb_scf_cint`, `X2C`, `sfx2c1e`, `dlu_sfx2c1e`, `x2c_spinor_decouple`, `x2c_spinor_pce_transform`, `cvs_eom_ccsd`, and relativistic EPR tensors (`epr_gtensor`, `epr_hyperfine`, `epr_zfs`) run unified C11 4-component Dirac-Coulomb-Breit quartet contractions and PCE-free spinor X2C decoupling.
- **Wannier functions, topology, and correlated solids (`gdft.pbc.wannier`, `gdft.pbc.corr_solid`):** Marzari-Vanderbilt `Wannier` localization and SMV disentanglement, Berry-phase polarization, Born effective charges, piezoelectric tensors, FHS Chern numbers, Wilson-loop $\mathbb{Z}_2$ invariants, and Kubo AHC, alongside Dudarev/Liechtenstein $\mathrm{DFT}+U/U+V$, linear-response Hubbard $U$, periodic `DMET`, and ED Matsubara `DMFT`.
- **Non-collinear magnetism, GIPAW, NEGF, and anharmonic/EPW (`gdft.pbc.{ncmag,gipaw,negf,anharm}`):** 2-component non-collinear spin DFT, GBT spin-spirals, MAE, and relativistic LKAG/DMI exchange; solid-state GIPAW NMR, EFG/NQR, RPA/Lindhard EELS, and X-ray/neutron scattering; Sancho-Rubio Landauer-Buttiker `NEGF` transmission $T(E)$, $I\text{--}V$ curves, and LOE IETS; and sparse $O(N)$ 3rd/4th-order anharmonic phonons, RTA lattice thermal conductivity, stochastic SSCHA, and Wannier EPW / Migdal-Eliashberg superconductivity.
- **On-the-fly $O(N)$ ACE MLIP and active-learning AIMD (`gdft.mlip`):** `ACEModel` and `ActiveLearningMD` combine spatial-hash Chebyshev/spherical-harmonic pair and 3-body ACE descriptors with online $O(d^2)$ Bayesian ridge updates, predictive force uncertainty, and Velocity-Verlet or Langevin active-learning AIMD.
- **Quantum Monte Carlo (`gdft.afqmc`, `gdft.qmc`):** Phaseless `AFQMC` over 3-index DF/Cholesky integrals with single- and multi-determinant trials, dynamic force bias, $\cos(\Delta\theta)$ phaseless projection, and optional GPU batched GEMM dispatch, alongside Slater-Jastrow `VMC` (with Stochastic Reconfiguration Pade Jastrow optimization) and Fixed-Node `DMC`.

## Unified Ozaki FP64 GPU Offload

- **Single C11 vtable across four GPU ecosystems:** `gdft_gpu_ops` (`src/gpu/gpu.c`, `include/gdft/gdft_gpu.h`) dispatches Apple Silicon Metal/MPS, NVIDIA CUDA, AMD HIP/ROCm, WebGPU, and CPU reference backends through one ABI ([GPU Reference](gpu.md)).
- **Adaptive K-blocked Ozaki FP64:** `gdft_gpu_ozaki_dgemm` and `gdft_gpu_dsyrk_ozaki` recover full `float64` precision on `float32` GPU hardware without host-side fallback loops, with opt-in global dispatch via `gdft_gpu_set_default_dev` across DF-J/K, XC, DF-MP2, CPHF, TD-DFT, DF-CCSD VVVV ladders, and AFQMC.
