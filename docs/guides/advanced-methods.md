# Lotus & Advanced Workflows

Beyond standard Gaussian 16 calculations, `gdft` provides compiled C11 implementations of dielectric-dependent hybrid (DDH) functionals, static RPA dielectric analysis, Foster-Boys orbital localization, intermolecular electronic coupling (DIPRO), Generalized Molecular Orbitals (GMO), Python/ASE integration, and WebAssembly execution.

## Shimazaki Dielectric-Dependent Hybrid (DDH) DFT

In condensed-phase and molecular-crystal electronic structure, the optimal fraction of Hartree-Fock exchange depends on the electronic screening of the medium. `gdft` implements the Shimazaki family of dielectric-dependent hybrid functionals with a fully self-consistent outer dielectric loop.

Supported route keywords are `DD-SVWN`, `DD-BLYP`, `DS-SVWN`, `DS-EX-VWN`, `DS-EX-LYP`, and `DDFT-VWN` (all available in both restricted and unrestricted spin variants).

```text
#P DD-SVWN/def2-SVP SP

Water self-consistent Shimazaki DD-SVWN

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**How the outer loop works:** In each outer iteration, `g16` converges the Kohn-Sham SCF, integrates the Becke isodensity molecular volume ($\rho > 10^{-3}\text{ e/bohr}^3$), evaluates the static RPA dielectric constant $\varepsilon_\infty$, updates the screened-exchange mixing weights and range-separation parameter $\omega$, and repeats until $\varepsilon_\infty$ converges. The log prints a Gaussian-styled `Dielectric-Dependent Hybrid` summary block reporting the outer iteration count, convergence status (`Yes`/`No`), molecular volume in `Bohr**3`, static RPA and SOS dielectric constants, range-separation parameter in `Bohr**-1`, and short-range and long-range Hartree-Fock exchange fractions.

### Custom Hybrid and Double-Hybrid Mixing with `IOp`

To construct a custom global, range-separated, or double-hybrid functional without modifying C code, combine a base DFT keyword (`SVWN`, `BLYP`, `PBE`, `B3LYP`, `BP86`, `OLYP`, `PW91`, `B2PLYP`) with `IOp(3/76, 3/77, 3/78, 3/107, 3/108, 3/119, 3/130, 3/131)`:

```text
#P SVWN/6-31G(d) IOp(3/76=0500005000,3/78=1000010000,3/107=0330000000) SP

Custom screened-exchange SVWN via IOp

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

## Static RPA Dielectric Function (`Pop=Dielectric`)

Add `Pop=Dielectric` (or `Dielectric`) to any converged HF or DFT route to compute the molecular static dielectric constant $\varepsilon(\mathbf{q})$ and its per-atom decomposition $\varepsilon_a$:

```text
#P B3LYP/def2-SVP Pop=Dielectric

Water static RPA dielectric function and atomic decomposition

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** `g16` reports the Becke isodensity molecular volume in bohr^3, the isotropic Adler-Wiser RPA $\varepsilon_\infty$ at small momentum transfer $q$, the exact $q \to 0$ dipole sum-over-states (SOS) limit, and the individual atomic contributions $\varepsilon_a$ that sum to the molecular dielectric response.

## Foster-Boys Orbital Localization (`Pop=Boys`)

Add `Pop=Boys` (alias `Pop=LMO`) to transform canonical occupied orbitals into spatially localized Foster-Boys orbitals via monotone 2x2 Jacobi sweeps with exact saddle-point escape for symmetric molecules ($C_{2v}$, $D_{2h}$, etc.):

```text
#P HF/6-31G(d) Pop=Boys

Water Foster-Boys localized orbitals and bond assignment

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

**What to expect in the log:** `g16` prints the converged Boys localization spread $L$, the 3D centroid of each localized orbital, Mulliken populations per LMO, and automatic classification of each orbital as a core orbital, lone pair, or multi-center bond.

## Fragment Coupling (DIPRO) and Generalized Molecular Orbitals (GMO)

For organic semiconductor charge-transport and fragment-embedding studies, `libgdft` exposes compiled C11 and Python FFI kernels for:

- **DIPRO electronic couplings (`gdft_coupling_dipro`, `gdft_coupling_prune`):** project monomer A and monomer B orbitals onto the dimer Fock and overlap matrices (with optional hydrogen-cap removal) to obtain Valeev-Bredas effective transfer integrals $J_{\text{eff}}$ and Lowdin-orthogonalized couplings.
- **Generalized Molecular Orbitals (`gdft_gmo_overlap`, `gdft_gmo_orthonorm`, `gdft_gmo_proj_add`, `gdft_gmo_find_group_lmos`):** orthonormalize fragment orbitals, apply Huzinaga-Cantu level-shift projection operators for frozen-environment embedding, and partition localized orbitals across fragments.

See the [Custom and Advanced Features Reference](../custom.md) and [C API Reference](../api.md) for full function signatures.

## Python FFI, ASE Calculator, and WebAssembly

- **Python & ASE:** `ffi/python/gdft/` wraps `libgdft_g16` via `ctypes` (`ffi/python/gdft/_ffi.py`, generated automatically during CMake builds) and provides an ASE calculator interface for geometry optimization, nudged elastic band, and molecular dynamics.
- **WebAssembly (`gdft_g16.wasm`):** `gdft` compiles to multithreaded 64-bit WebAssembly (`wasm64` + SIMD128 + pthreads over Web Workers) using Emscripten and `cmake/wasm_deps.py`, allowing full double-precision `g16` jobs to run directly inside browser applications such as `research-workspace`.

- Python modules and ASE calculator: import `gdft.gto`, `gdft.scf`, `gdft.dft`, `gdft.lo` (`Boys` C11 orbital localization), `gdft.solvent` (`PCM`, `ddCOSMO`, `SMD`), `gdft.semiempirical` (`PM7`), `gdft.prop` (`NMR`, `Polarizability`), `gdft.tools` (in-memory XYZ, Molden, and FCHK formatters), `gdft.workflow`, `gdft.g16`, and `gdft.ase.GDFTCalculator` from `ffi/python/gdft/` for drop-in PySCF scripting and ASE interoperability backed directly by `libgdft` C11 kernels.
