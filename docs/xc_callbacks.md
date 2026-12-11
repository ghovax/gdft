# XC Callbacks and Advanced Features

This guide explains the extended scientific methods, front-end extensions, analysis kernels, and runtime workflows built into `gdft` beyond standard Gaussian route keywords.

## Shimazaki Dielectric-Dependent Hybrid (DDH) DFT

`gdft` implements the full family of Shimazaki dielectric-dependent hybrid and screened-exchange functionals with a self-consistent outer dielectric loop (`include/gdft/gdft_diel.h`, `src/analysis/diel.c`, `src/drv/prop/diel.c`).

- **Supported route keywords:** `DD-SVWN`, `DD-BLYP`, `DS-SVWN`, `DS-EX-VWN`, `DS-EX-LYP`, and `DDFT-VWN` (each supports both restricted and unrestricted spin prefixes).
- **Self-consistent outer loop:** each outer cycle converges Kohn-Sham SCF, computes the Becke isodensity molecular volume $\Omega$ ($\rho > 10^{-3}\text{ e/bohr}^3$) and static RPA dielectric constant $\varepsilon_\infty$, updates the screened-exchange mixing parameters (exact exchange fraction, range-separation $\omega$, screened Slater $F(x)$ and $G(x)$, and Coulomb-hole term), and repeats until $\varepsilon_\infty$ converges.
- **Example `.gjf` input:**

```gjf
#p dd-svwn/def2-svp SP

Water self-consistent Shimazaki DD-SVWN

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

- **User-defined DFT and double-hybrid `IOp` syntax:** `g16` accepts `IOp(3/76, 3/77, 3/78, 3/107, 3/108, 3/119, 3/130, 3/131)` on `SVWN`, `BLYP`, `PBE`, `B3LYP`, `BP86`, `OLYP`, `PW91`, and double-hybrid bases (parsed in `ffi/python/gdft/g16/parser.py` and executed through `ffi/python/gdft/g16/runner.py` and `src/drv/setup.c`) to specify explicit Slater, non-local GGA exchange, local and non-local correlation, $\omega$, short-range or long-range HF exchange, full HF exchange, and double-hybrid MP2 correlation scaling $c_{\text{PT2}}$ directly.

```gjf
#p svwn/6-31g(d) IOp(3/76=0500005000,3/78=1000010000,3/107=0330000000) SP

Screened-exchange SVWN via IOp

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

- **C API:** call `gdft_ddh_params(...)` to evaluate functional weights from $(\varepsilon_\infty, \Omega)$ and `gdft_ddh_run(...)` to run the full self-consistent outer dielectric loop.

## RPA Static Dielectric Function and Atom Decomposition (`Pop=Dielectric`)

`Pop=Dielectric` (or bare `Dielectric`) computes the molecular static dielectric constant $\varepsilon(\mathbf{q})$ and its per-atom decomposition $\varepsilon_a(\mathbf{q})$ on any converged RHF, RKS, UHF, or UKS wavefunction (`include/gdft/gdft_diel.h`, `src/analysis/diel.c`).

- **Plane-wave integrals (`gdft_diel_iexp`):** evaluates $\langle\mu|e^{i\mathbf{q}\cdot\mathbf{r}}|\nu\rangle$ via 1D-factorized Obara-Saika recurrences for angular momentum $l = 0 \dots 4$ in both spherical (`5D`/`7F`) and Cartesian (`6D`/`10F`) conventions.
- **Reported quantities:** Becke isodensity volume $\Omega$, isotropic Adler-Wiser RPA $\varepsilon_\infty$ at small $q$, the exact $q \to 0$ dipole sum-over-states (SOS) limit, and per-atom $\varepsilon_a$ contributions.
- **Example `.gjf` input:**

```gjf
#p b3lyp/def2-svp Pop=Dielectric

Water static RPA dielectric function and atomic decomposition

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

- **C API:** `gdft_diel_iexp`, `gdft_diel_volume`, `gdft_diel_rpa`, and `gdft_diel_sos`.

## Foster-Boys Orbital Localization and Bond Assignment (`Pop=Boys`)

`Pop=Boys` (alias `Pop=LMO`) localizes occupied molecular orbitals via monotone 2x2 Jacobi sweeps and classifies each localized orbital as a core, lone-pair, or multi-center bond (`include/gdft/gdft_boys.h`, `src/analysis/boys.c`).

- **Saddle-point escape:** uses the exact global-maximum Jacobi rotation angle $\theta = \frac{1}{4}\operatorname{atan2}(B_{ij}, -A_{ij})$ so symmetric molecules escape $C_{2v}$ and $D_{2h}$ stationary saddles cleanly.
- **Reported quantities:** total Boys localization functional $L = \sum_i |\langle i|\mathbf{r}|i\rangle|^2$, orbital centroids, Mulliken atomic populations per LMO, and assigned bond or lone-pair centers.
- **Example `.gjf` input:**

```gjf
#p hf/6-31g(d) Pop=Boys

Water Foster-Boys localized orbitals

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

- **C API:** `gdft_boys_localize`, `gdft_boys_mulliken_pop`, and `gdft_boys_assign_bonds`.

## Fragment Electronic Coupling (DIPRO) and Generalized Molecular Orbitals (GMO)

`libgdft` provides compiled C11 kernels for intermolecular charge-transfer couplings and fragment-localized orbital projection, exposed in both C (`include/gdft.h`) and Python (`ffi/python/gdft/_ffi.py`).

- **DIPRO charge-transfer integrals (`include/gdft/gdft_coupling.h`, `src/analysis/coupling.c`):**
  - `gdft_coupling_dipro` projects monomer A and monomer B orbitals onto the dimer Fock and overlap matrices $(F_{AB}, S_{AB})$, with optional hydrogen-cap AO removal and re-normalization, returning both pairwise Valeev-Bredas effective couplings $J_{\text{eff}}$ and full Lowdin-orthogonalized $S^{-1/2} H S^{-1/2}$ couplings.
  - `gdft_coupling_prune` filters or flags high-overlap monomer orbital pairs ($|S_{ij}| > 0.15$).
- **Generalized Molecular Orbitals (`include/gdft/gdft_gmo.h`, `src/analysis/gmo.c`):**
  - `gdft_gmo_overlap` and `gdft_gmo_orthonorm` compute fragment orbital overlaps and Lowdin or canonical orthonormalizations.
  - `gdft_gmo_proj_add` adds a Huzinaga-Cantu level-shift projection operator onto a target Fock matrix for frozen-environment embedding.
  - `gdft_gmo_find_group_lmos`, `gdft_gmo_nn_intra`, and `gdft_gmo_nn_inter` partition localized orbitals into molecular fragments and compute intra-fragment and inter-fragment nuclear repulsion energies.

## Multi-Fragment Counterpoise BSSE and Mixed Input Geometry

`g16` supports Gaussian-style multi-fragment inputs, Boys-Bernardi basis-set superposition error (`Counterpoise=N`), mixed Cartesian and Z-matrix blocks, dummy atoms (`X`), and symbolic `Variables:` / `Constants:` sections (`ffi/python/gdft/g16/parser.py`, `ffi/python/gdft/g16/zmat.py`, `ffi/python/gdft/g16/runner.py`).

- **Example `.gjf` input:**

```gjf
#p b3lyp/6-31g(d) EmpiricalDispersion=GD3BJ Counterpoise=2

Helium dimer counterpoise interaction energy

0 1 0 1 0 1
He(Fragment=1)  0.0000  0.0000  0.0000
He(Fragment=2)  0.0000  0.0000  RHe

Variables:
RHe 2.97
```

- **Log output:** prints each monomer in the dimer basis, monomer in its own basis, `Counterpoise corrected energy`, and `BSSE energy` in Gaussian 16 layout.

## Parameterized Solvation, Thermochemistry, and Wavefunction Exports

- **Generic solvents (`SCRF=(...)` inline parameters):** supply explicit dielectric, cavity, and surface parameters directly inline inside `SCRF=(...)` on the `#` route line (`Eps=`, `Dielectric=`, `EpsInf=`, `RSolv=`, `Radii=UFF|Bondi|SMD`, `Alpha=`, `A0=`, `NSph=`, `RMin=`, `Surface=SWIG|ISWIG`, `SphereOnH=Yes|No`, `NonEq`), without trailing parameter blocks.

```gjf
#p b3lyp/def2-svp SCRF=(IEFPCM,Solvent=Generic,Eps=32.613,EpsInf=1.765,RSolv=1.855)

Water in explicit dielectric medium

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

- **Scaled thermochemistry (`Scale=X`):** `Freq Scale=0.9614` applies the requested harmonic frequency scale factor to zero-point energy, thermal enthalpy, and Gibbs free energy while reporting both unscaled and scaled frequencies.
- **Wavefunction and volumetric cube exports:** `Output=WFN`, `Output=WFX`, `Output=MOLDEN`, and `Cube=(Density|Orbitals|Potential)` write real wavefunction and Gaussian cube files (provide the output filename on the trailing line after the geometry).
- **Atomic charge schemes:** `Pop=(Hirshfeld,CM5,ChelpG,MK,NBO)` computes stockholder Hirshfeld, CM5, grid-fitted ESP (CHELPG and Merz-Kollman), and NBO/NPA charges.

## Automatic Differentiation and Differentiable ML-XC (`gdft.ad`)

`gdft.ad` (`ffi/python/gdft/ad.py`) provides first-class reverse-mode automatic differentiation, implicit CPHF adjoint responses, and parameterized ML-XC gradients backed directly by compiled C11 `libgdft` kernels.

- **`grad` and `vjp`:** Evaluate total energies (Ha) and analytic nuclear gradients or reverse-mode vector-Jacobian products across `rhf`, `uhf`, `rks`, `uks`, `mp2`, `td`, and `casscf`, including user-defined Python or ML-XC callback functionals registered via `xc_cb` (equivalent to `gdft.define_xc_`).
- **`cphf_response(mf, dL_dD, *, dL_dE=0.0, wrt="coords", ...)`:** Solves the exact implicit SCF adjoint CPHF equations for arbitrary density-dependent losses `dL/dD`, supporting differentiation with respect to nuclear coordinates (`wrt="coords"`), core Hamiltonian matrices (`wrt="hcore"`), or external electric fields (`wrt="efield"`).
- **`xc_param_grad(mf, eval_xc, params, *, xctype="LDA", d_eval_xc=None, hyb_param_index=None, ...)`:** Computes exact Hellmann-Feynman parameter gradients `dE_tot/d(params)` for parameterized or neural XC functionals in a single grid pass on a converged density, with optional exact-exchange mixing differentiation via `hyb_param_index`.
- **Lazy `torch_energy` and `jax_energy` primitives:** Wrap `grad` as a `torch.autograd.Function` or `jax.custom_vjp` callable with lazy framework imports so `torch` and `jax` are never required at `import gdft` time.

```python
import numpy as np
import gdft
from gdft import ad

mol = gdft.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="def2-svp")
coords = mol.atom_coords(unit="Bohr")

# Analytic energy, gradient, and reverse-mode VJP
e_tot, grad = ad.grad(mol, coords, method="rks", xc="pbe")
e_val, vjp_fn = ad.vjp(mol, coords, method="rks", xc="pbe")
d_coords = vjp_fn(1.0)

# Exact implicit CPHF adjoint response for a density-dependent observable
mf = mol.RKS(xc="pbe").density_fit().run()
dL_dD = np.eye(mf.mo_coeff.shape[0])
dL_defield = ad.cphf_response(mf, dL_dD, wrt="efield")

# Lazy PyTorch and JAX VJP primitives
torch_fn = ad.torch_energy(mol, method="rks", xc="b3lyp")
jax_fn = ad.jax_energy(mol, method="rks", xc="b3lyp")
```

## Runtime Controls, Tracing, and Python FFI

- **Environment variables:**
  - `GDFT_BASIS_DIR`: override the lookup directory for `.gbs` and `.ecp` basis files (defaults to `basis/`).
  - `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `OMP_PROC_BIND`: control OpenMP and BLAS thread counts and thread affinity (if unset, `gdft` uses available hardware concurrency).
  - `VASP_PP_PATH`: default search directory for pseudopotential files when using `gdft.vasp`.
- **Perfetto span tracing:** pass `--trace=out.json` to `g16` (or call `gdft_trc_start` / `gdft_trc_file` from C) to export per-stage and per-thread Chrome trace-event JSON loadable directly in Perfetto.
- **Python API, AD, QCSchema, and ASE:** `ffi/python/gdft/` provides the PySCF-compatible Python API, `gdft.ad`, `gdft.diel`, `gdft.qcschema`, `gdft.g16`, `gdft.vasp`, and `gdft.GDFTCalculator`.
- **SCF acceleration and ML-XC callbacks:** `src/drv/scf/diis.c` combines Barzilai-Borwein SPG-ADIIS on the probability simplex with symmetrically equilibrated Pulay CDIIS, damping, and level-shifting to converge difficult open-shell and transition-metal systems; in Python, `gdft.define_xc_` attaches user-defined Python or ML-XC callback functionals directly inside C11 SCF and analytic gradient loops.
