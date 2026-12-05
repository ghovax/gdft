# `gdft`

`gdft` is a fast, composable double-precision (`float64`) C11 quantum chemistry library with a PySCF-compatible Python API (`ffi/python/gdft/`), a structured Gaussian 16 (`g16`) interface, an orthogonal C11 API (`include/gdft.h`), ASE interoperability, and MolSSI QCSchema v1 support.

## Quickstart (Python)

```python
import gdft
from gdft import diel, g16, hessian, qcschema

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)

# PySCF-compatible SCF/DFT, modifiers, gradients, analytic Hessian, and RRHO thermo
mf = mol.RKS(xc="b3lyp").density_fit().ddCOSMO(solvent="water").D3().run()
grad = mf.Gradients().kernel()
hess = mf.Hessian().kernel()
harm = hessian.thermo.harmonic_analysis(mol, hess)
thermo = hessian.thermo.thermo(mf, harm["freq_au"])

# Post-HF, excited states, and Shimazaki dielectric/DDH kernels
hf = mol.RHF().density_fit().run()
e_mp2_corr, _ = hf.MP2().kernel()
mycc = hf.CCSD().run()
e_ccsd_t = mycc.e_tot + mycc.ccsd_t()
diel_res = diel.dielectric(mol, method="B3LYP")

# Structured, editable, JSON-serializable G16Job
job = g16.G16Job.from_mol(mol, method="B3LYP", opt=True, freq=True, nproc=8)
res = job.run()

# MolSSI QCSchema v1 AtomicInput / AtomicResult
qc_res = qcschema.compute(
    {
        "driver": "energy",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.mol_to_qcschema(mol),
    }
)
```

## Highlights

- **Double-precision (`float64`) C11 core:** All CPU kernels execute in double precision with zero hot-path heap allocations (`gdft_arena.h`, `gdft_scratch.h`), OpenMP multithreading, AVX2 and ARM64 NEON 3-center integral SIMD, and optional Metal/WebGPU acceleration.
- **SCF, DFT, and Symmetry:** `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS`, `occ-RI-K`, incremental Fock builds, `MARI-J` FMM far-field Coulomb, `RIJCOSX` seminumerical exchange, Abelian `SOAO` symmetry blocking, `SAP` guess, `TRAH` second-order SCF, `SSF` compact-support weights with `SG-2` pruning, Komornicki-Fitzgerald translational invariance in XC Hessians, scalar `X2C`/`DKH2`, `ECP`, and `D3`/`D4` dispersion.
- **Post-HF and Excited States:** `DF-MP2` energy, analytic gradients, and analytic Hessians, minimax `LT-DF-MP2`, `DLPNO-MP2`, direct `DF-CCSD(T)`, `FNO-CCSD(T)`, `ISDF`/`THC-CCSD(T)`, `DLPNO-CCSD(T0)`, `EOM-CCSD`, Knowles-Handy string CI + Augmented Hessian `CASSCF`, `TDA`/`TDDFT`, `TDDFT-ris`, and symmetry-blocked Davidson.
- **Solvation, Spectroscopy, and Geometry:** Linear-scaling spherical-harmonic `ddCOSMO`/`ddPCM` alongside `IEFPCM`/`CPCM`/`SMD`, `GIAO-NMR`, analytic `VCD`/`ROA`, Wigner `2n+1` analytic hyperpolarizabilities, symmetry-reduced dual-level `GVPT2`, `TRIC`/`GEDIIS`/`P-RFO`/`QST2`/`QST3`, Hratchian-Schlegel `HPC` IRC, Niklasson `XL-BOMD`, `RSDF`/`IBZ` periodic systems, in-memory `G4`/`CBS-QB3` composite thermochemistry, and Shimazaki DDH/dielectric, Foster-Boys, DIPRO coupling, and GMO fragment kernels.
- **Strict Validation and Serialization:** Upfront C validation rejects malformed geometries, spin-parity errors, and incompatible options before execution; Python objects (`Mole`, mean-field results, `G16Job`, `G16Result`, `diel` results) support `.to_dict()`, `.to_json()`, and `pickle`.

## Repository Layout

- [CMakeLists.txt](CMakeLists.txt): CMake build for `libgdft`, `libgdft_g16`, `g16`, `pgauss`, `formchk`, and `ctest` targets.
- [include/gdft.h](include/gdft.h), [include/gdft/](include/gdft/), [include/pgauss.h](include/pgauss.h), and [include/pgauss/](include/pgauss/): Public umbrella headers, orthogonal C API (`gdft_api.h`), integrated Gaussian parser API (`pgauss.h`), and per-module kernel headers.
- [src/](src/): Compiled C11 core (`core/`, `integrals/`, `scf/`, `xc/`, `sym/`, `geom/`, `analysis/`, `drv/`, `ckpt/`, `pgauss/`, `trc/`, `gpu/`).
- [ffi/python/gdft/](ffi/python/gdft/): PySCF-compatible Python package (`gto`, `scf`, `dft`, `grad`, `hessian`, `mp`, `cc`, `tdscf`, `mcscf`, `geomopt`, `prop`, `lo`, `diel`, `solvent`, `semiempirical`, `g16`, `pgauss`, `qcschema`, `ase`, `tools`) backed by auto-generated `_ffi.py`.
- [app/g16/](app/g16/), [app/pgauss/](app/pgauss/), and [app/formchk/](app/formchk/): Standalone Gaussian 16 compatible front end (`build/g16`), validated in-memory C API (`libgdft_g16`), integrated Gaussian file parser CLI (`build/pgauss`), and formatted checkpoint converter (`build/formchk`).
- [tests/](tests/): Strictly in-memory C (`ctest`) and Python/PySCF oracle suites (`tests/ffi/`, `tests/drv/`).
- [docs/](docs/): Sphinx User Guides (`docs/guides/`) and Technical Reference (`api.md`, `g16.md`, `custom.md`, `building.md`, `architecture.md`, `performance.md`, `gpu.md`).

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -LE slow -j 6 --output-on-failure
uv run pytest tests/ffi/ -v
uv run python tools/audit_gate.py --mode static
```

## Documentation

- [Getting Started](docs/guides/getting-started.md)
- [Running Calculations in Python](docs/guides/running-jobs.md)
- [Dielectric-Dependent Hybrids, Localization, and Fragment Methods](docs/guides/advanced-methods.md)
- [API Reference](docs/api.md)
- [Gaussian 16 Front End Reference](docs/g16.md)
- [Building, Checkpoints, and Profiling](docs/building.md)
- [Architecture and Numerics](docs/architecture.md)
- [Performance](docs/performance.md)
