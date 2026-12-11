# `gdft`

`gdft` is a composable double-precision (`float64`) C11 electronic-structure library with a PySCF-compatible Python API (`ffi/python/gdft/`), a structured Gaussian 16 (`g16`) interface, an orthogonal C11 API (`include/gdft.h`), ASE interoperability, and MolSSI QCSchema v1 support.

> [!NOTE]
> **PySCF Compatibility for Users and AI Coding Agents:** Because `gdft` mirrors the standard PySCF Python API (`Mole`, `RHF`, `RKS`, `UKS`, `MP2`, `CCSD`, `TDDFT`, `CASSCF`, `Gradients`, `Hessian`, `density_fit`, `ddCOSMO`), existing PySCF workflows and AI coding agents work with `gdft` directly, while also providing compiled C11 extensions beyond PySCF. See [Extensions Beyond PySCF](docs/extensions.md) for the full overview (`gdft.g16`, `gdft.ad`, DLPack and Array API, external `pint` interoperability, `GDFTCalculator`, $O(N)$ BCSR SP2 `GFN2-xTB` and QM/MM, RT-TDDFT, Ehrenfest dynamics, nonlinear optical response, ALMO-EDA/ETS-NOCV, DF-SAPT, QTAIM/ELF/NCI, 4c-DCB/X2C, GIPAW, NEGF, non-collinear magnetism, ACE MLIP, AFQMC/VMC/DMC, and Ozaki FP64 GPU offload).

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
diel_res = diel.dielectric(mol, method="b3lyp")

# Structured, editable, JSON-serializable G16Job
job = g16.G16Job.from_mol(mol, method="b3lyp", opt=True, freq=True, nproc=8)
res = job.run()

# MolSSI QCSchema v1 AtomicInput / AtomicResult
qc_res = qcschema.compute(
    {
        "driver": "energy",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.qcschema_mol(mol),
    }
)
```

## Atomic Units and `pint` Interoperability

All `gdft` numerical outputs are returned in **atomic units** (energies in Hartree $\mathrm{E_h}$, coordinates and lengths in bohr $a_0$, gradients in $\mathrm{E_h} / a_0$, Hessians in $\mathrm{E_h} / a_0^2$, dipole moments in $e \cdot a_0$, polarizabilities in $e^2 a_0^2 / \mathrm{E_h}$, and internal vibrational frequencies in $\mathrm{E_h} / \hbar$). `gdft` accepts duck-typed `pint.Quantity` inputs at Python boundaries and interoperates directly with any user-created `pint.UnitRegistry()` for output conversions ($\mathrm{kcal\,mol}^{-1}$, $\mathrm{eV}$, $\mathrm{cm}^{-1}$, $\text{\AA}$, Debye):

```python
import gdft
import numpy as np
import pint

ureg = pint.UnitRegistry()
ureg.enable_contexts("energy", "spectroscopy", "boltzmann")

# Pass duck-typed pint.Quantity coordinates directly into gdft.M
mol = gdft.M(
    atom=[
        ("O", (0.0, 0.0, 0.1173) * ureg.angstrom),
        ("H", (0.0, 0.7572, -0.4692) * ureg.angstrom),
        ("H", (0.0, -0.7572, -0.4692) * ureg.angstrom),
    ],
    basis="def2-svp",
)
mf = mol.RKS(xc="b3lyp").run()

# Pass duck-typed temperature and pressure quantities directly into Hessian
hess = mf.Hessian(
    temp_k=ureg.Quantity(25.0, "degC"),
    press_atm=1.01325 * ureg.bar,
).run()

# Convert atomic-unit outputs using the same user-owned UnitRegistry
e_kcal = (mf.e_tot * ureg.hartree).to("kcal/mol")
e_ev = (mf.e_tot * ureg.hartree).to("eV")
zpe_kj = (hess.zpe * ureg.hartree).to("kJ/mol")
dip_debye = (
    float(np.linalg.norm(mf.dip_moment(unit="au")))
    * ureg.elementary_charge
    * ureg.bohr
).to("debye")
```

See the 41 self-contained runnable walkthroughs in [`examples/README.md`](examples/README.md) (including `examples/dft_rks_uks.py`, `examples/units_pint.py`, `examples/protein_xtb_qmmm.py`, and 38 additional domain walkthroughs).

## Highlights

- **SCF, XC, and Integrals ([DFT & Units](examples/dft_rks_uks.py), [Architecture](docs/architecture.md), [Performance](docs/performance.md)):** `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS` with SPG-ADIIS and equilibrated Pulay CDIIS (`src/drv/scf/diis.c`), `occ-RI-K` and complete-pivoting Cholesky-localized DF-K (`src/scf/scf.c`), incremental Fock builds, Schwarz-screened DF and 4-center integrals with L1-tiled `gdft_df_coul` (`src/integrals/contract.c`), dual-ISA float64 SIMD (ARM64 NEON and x86_64 AVX2/FMA3) fused `pbe` and spin-polarized `b3lyp` XC quadrature with pivoted-Cholesky occupied-orbital localization (`src/xc/xc.c`, `CHUNK=128` Morton blocks in `src/drv/grid.c`), `SSF` compact-support weights with `SG-2` pruning, `MARI-J` FMM far-field Coulomb, `RIJCOSX` seminumerical exchange, Abelian `SOAO` symmetry blocking, `SAP` guess, scalar `X2C`/`DKH2`, `ECP`, and `D3`/`D4` dispersion.
- **Unified Krylov, Post-HF, and Excited States ([MP2 & CCSD](examples/mp2_ccsd_t.py), [TD-DFT](examples/tddft_excited.py), [API Reference](docs/api.md)):** Shared matrix-free Krylov engine (`gdft_krylov_davidson`, `gdft_krylov_bpcg`, `gdft_krylov_lin`) across stability, [GIAO-NMR](examples/nmr_epr_props.py), CPHF, and [TD-DFT](examples/tddft_excited.py); pure BLAS-3 [DF-MP2](examples/mp2_ccsd_t.py) energy, analytic gradients, and analytic Hessians (`MP2.Hessian()`, `gdft_exec_mp2_hess`); direct BLAS-3 `DF-CCSD(T)`, [`DLPNO-CCSD(T)`](examples/dlpno_ccsd_t.py), and [`EOM-CCSD`](examples/eom_adc2.py); Knowles-Handy string CI and BLAS-3 [DF-CASSCF / CASPT2](examples/casscf_caspt2.py); and `TDA`/`TDDFT` with analytic excited-state gradients and Hessians.
- **Proteins and Biomolecular Workflows ([xTB & QM/MM](examples/protein_xtb_qmmm.py), [Solvation & EDA](examples/eda_sapt_almo.py)):** Linear-scaling $O(N)$ `GFN2-xTB` and `GBSA` on large solvated proteins (up to 2,000+ atoms), subtractive and electrostatic QM/MM (`pbe`, `b3lyp`, `def2-tzvp`) for enzyme active sites, dispersion-corrected [`CPCM`/`SMD`](examples/solvation_cpcm_smd.py) DFT, and protein-ligand interaction analysis (`ALMO-EDA`, `DF-SAPT0`, counterpoise BSSE).
- **Solvation, Spectroscopy, Geometry, Biomolecular, and PBC ([Opt & Freq](examples/opt_freq_ase.py), [TS & IRC](examples/ts_irc.py), [Solvation & EDA](examples/eda_sapt_almo.py), [xTB & QM/MM](examples/protein_xtb_qmmm.py), [PBC Solids](examples/pbc_pw_stress.py)):** Arena-backed `grad`, `hess`, `td`, `opt`, `solv`, `mc`, `prop`, and `pbc` drivers covering `ddCOSMO`/`ddPCM`/`IEFPCM`/`CPCM`/`SMD`, [`GIAO-NMR`](examples/nmr_epr_props.py), `ALMO-EDA`/`SAPT`, analytic `VCD`/`ROA`, Wigner `2n+1` hyperpolarizabilities, `GVPT2`, `TRIC`/`GEDIIS`/`P-RFO`/`QST2`/`QST3`, `HPC` IRC, `XL-BOMD`, linear-scaling `GFN2-xTB` and QM/MM, [`PW-DFT`/stress](examples/pbc_pw_stress.py)/[`GW-BSE`](examples/pbc_gw_bse.py)/`RSDF`/`IBZ` periodic solids, `G4`/`CBS-QB3` composite thermochemistry, and [Shimazaki DDH/dielectric, Foster-Boys, DIPRO, and GMO kernels](docs/guides/advanced-methods.md).
- **Strict Numerical Provenance, Automatic Differentiation, and Composable Python FFI ([Autodiff & Interop](examples/autodiff_interop.py), [DataFrame Pipelines](examples/dataframe_interop.py), [G16 Input & Log Execution](examples/g16_gjf_route.py), [Ecosystem Guide](docs/guides/ecosystem.md)):** Centralized solver defaults in `gdft_job_init` exposed via `gdft.defaults()`, external [`pint`](examples/units_pint.py) unit interoperability with duck-typed `pint.Quantity` boundaries, custom Python and ML-XC callbacks inside C11 SCF and gradients via `gdft.define_xc_`, first-class automatic differentiation in [`gdft.ad`](examples/autodiff_interop.py) (`grad`, `vjp`, `cphf_response`, `xc_param_grad`, and lazy-imported `torch_energy` and `jax_energy` custom-VJP primitives), zero-copy tensor/grid/DLPack/Array-API views (`GDFTDLPackTensor`), [`GDFTCalculator` for ASE](examples/opt_freq_ase.py), pure-Python [`gdft.g16`](docs/g16.md), and `.to_dict()`, `.to_json()`, and `pickle` serialization.
- **Unified GPU Backend Vtable ([GPU Reference](docs/gpu.md)):** `gdft_gpu_ops` and `GPU_BACKENDS[]` in `src/gpu/gpu.c` dispatch Metal, CUDA, HIP, WebGPU, and CPU backends through one C11 ABI with adaptive K-blocked Ozaki FP64 `gdft_gpu_ozaki_dgemm` and `gdft_gpu_dsyrk_ozaki` plus opt-in device registration via `gdft_gpu_default_dev` and `gdft_gpu_set_default_dev`.

## Repository Layout

- [`CMakeLists.txt`](CMakeLists.txt): CMake build for `libgdft` and `ctest` targets.
- [`include/gdft.h`](include/gdft.h) and [`include/gdft/`](include/gdft/): Public umbrella headers, orthogonal C API (`gdft_api.h`), and per-module kernel headers.
- [`src/`](src/): Compiled C11 core (`core/`, `integrals/`, `scf/`, `xc/`, `sym/`, `geom/`, `analysis/`, `drv/`, `ckpt/`, `trc/`, `gpu/`).
- [`ffi/python/gdft/`](ffi/python/gdft/): PySCF-compatible Python package (`gto`, `scf`, `dft`, `df`, `grad`, `hessian`, `mp`, `cc`, `tdscf`, `mcscf`, `geomopt`, `prop`, `lo`, `diel`, `solvent`, `semiempirical`, `symm`, `ad`, `ml`, `mlip`, `almo`, `sapt`, `topology`, `rttddft`, `nlr`, `afqmc`, `qmc`, `pbc`, `x2c`, `bridge`, `calculator`, `g16`, `vasp`, `qcschema`, `tools`, `errors`, `trace`) backed by auto-generated `_ffi.py`.
- [`ffi/python/gdft/g16/`](ffi/python/gdft/g16/): Thin pure-Python Gaussian 16 front end (`g16` and `formchk` CLIs, `.gjf`/`.log`/`.fchk`/`.cube`/`.sdf` parsers in `gdft.g16.logparse`, embedded parser tables, and solvent tables) backed by `libgdft`.
- [`matrix/`](matrix/): 232-molecule, 247-calculation adversarial trace and PySCF oracle verification matrix (`uv run python -m matrix --out <dir>`).
- [`basis/`](basis/): Shipped Gaussian basis sets, auxiliary fitting sets, and ECP definitions (`.gbs`, `.ecp`).
- [`tests/`](tests/): Strictly in-memory C (`ctest`) and Python/PySCF oracle suites (`tests/ffi/`, `tests/drv/`).
- [`examples/`](examples/): 41 self-contained runnable Python examples covering DFT, units, optimization, TS/IRC, TD-DFT, correlated methods, solvation/EDA, biomolecular xTB/QM-MM, PBC, `gdft.g16`, DataFrame pipelines, and autodiff ([`examples/README.md`](examples/README.md)).
- [`docs/`](docs/): Sphinx User Guides (`docs/guides/`) and Technical Reference (`extensions.md`, `api.md`, `reference.md`, `benchmarks.md`, `g16.md`, `custom.md`, `building.md`, `architecture.md`, `performance.md`, `gpu.md`).

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j
uv run pytest tests/ -q
uv run python -m matrix --out /tmp/gdft-matrix
```

## Documentation

- [Extensions Beyond PySCF](docs/extensions.md)
- [Runnable Examples](examples/README.md)
- [Getting Started](docs/guides/getting-started.md)
- [Running Calculations in Python](docs/guides/running-jobs.md)
- [Dielectric-Dependent Hybrids, Localization, and Fragment Methods](docs/guides/advanced-methods.md)
- [API Reference](docs/api.md)
- [Reference Catalog (Basis Sets, ECPs, Functionals, Solvents, Methods)](docs/reference.md)
- [Gaussian 16 Front End Reference](docs/g16.md)
- [VASP Front End Reference](docs/vasp.md)
- [Building, Checkpoints, and Profiling](docs/building.md)
- [Architecture and Numerics](docs/architecture.md)
- [Performance](docs/performance.md)
- [Benchmarks](docs/benchmarks.md)

## License

`gdft` is released under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)) — permissive for commercial and public use with attribution.

> [!IMPORTANT]
> **AI Agents and Contributors:** Before contributing to `gdft`, you must first read [the gdft skill](.claude/skills/gdft/SKILL.md) and [AGENTS.md](AGENTS.md) and inspect the recent commit history (`git log`) to adopt the repository's engineering standards, architectural invariants, and verification discipline. Adhere to those standards strictly and submit all contributions via Pull Requests (PRs).
