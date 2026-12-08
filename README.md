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

- **Unified CPU-first C11 `float64` core:** All CPU kernels execute in double precision with arena-backed scratch memory (`gdft_arena.h`, `gdft_scratch.h`), zero hot-path heap allocations, cache-line-padded parallelism (`gdft_parallel.h`, 128-byte `GDFT_CACHELINE`, `gdft_tid()`), and an Apple Accelerate `BLASSetThreading` single-threaded default to prevent BLAS/OpenMP oversubscription.
- **SCF, XC, and Integrals:** `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS` with SPG-ADIIS and equilibrated Pulay CDIIS (`src/drv/scf/diis.c`), `occ-RI-K` and complete-pivoting Cholesky-localized DF-K (`src/scf/scf.c`), incremental Fock builds, Schwarz-screened DF and 4-center integrals with L1-tiled `gdft_df_coul` (`src/integrals/contract.c`), dual-ISA float64 SIMD (ARM64 NEON and x86_64 AVX2/FMA3) fused PBE and spin-polarized B3LYP XC quadrature with pivoted-Cholesky occupied-orbital localization (`src/xc/xc.c`, `CHUNK=128` Morton blocks in `src/drv/grid.c`), `SSF` compact-support weights with `SG-2` pruning, `MARI-J` FMM far-field Coulomb, `RIJCOSX` seminumerical exchange, Abelian `SOAO` symmetry blocking, `SAP` guess, scalar `X2C`/`DKH2`, `ECP`, and `D3`/`D4` dispersion.
- **Unified Krylov, Post-HF, and Excited States:** Shared matrix-free Krylov engine (`gdft_krylov_davidson`, `gdft_krylov_bpcg`, `gdft_krylov_lin`) across stability, GIAO-NMR, CPHF, and TD-DFT; pure BLAS-3 `DF-MP2` energy, analytic gradients, and analytic Hessians (`MP2.Hessian()`, `gdft_exec_mp2_hess`); direct BLAS-3 `DF-CCSD(T)` with cached symmetric/antisymmetric (`+` and `-`) DF-VVVV integrals and `EOM-CCSD`; Knowles-Handy string CI and BLAS-3 DF-CASSCF; and `TDA`/`TDDFT` with analytic excited-state gradients and Hessians.
- **Solvation, Spectroscopy, Geometry, and PBC:** Arena-backed `grad`, `hess`, `td`, `opt`, `solv`, `mc`, `prop`, and `pbc` drivers covering `ddCOSMO`/`ddPCM`/`IEFPCM`/`CPCM`/`SMD`, `GIAO-NMR`, analytic `VCD`/`ROA`, Wigner `2n+1` hyperpolarizabilities, `GVPT2`, `TRIC`/`GEDIIS`/`P-RFO`/`QST2`/`QST3`, `HPC` IRC, `XL-BOMD`, `RSDF`/`IBZ` periodic GTOs, `G4`/`CBS-QB3` composite thermochemistry, and Shimazaki DDH/dielectric, Foster-Boys, DIPRO coupling, and GMO fragment kernels.
- **Strict Numerical Provenance, Automatic Differentiation, and Composable Python FFI:** Centralized solver defaults in `gdft_job_init` exposed via `gdft.defaults()`, custom Python and ML-XC callbacks inside C11 SCF and gradients via `gdft.define_xc_`, first-class automatic differentiation in `gdft.ad` (`energy_and_grad`, `value_and_vjp`, `cphf_response`, `xc_param_grad`, and lazy-imported `torch_energy` and `jax_energy` custom-VJP primitives), zero-copy tensor/grid/DLPack/Array-API views (`GDFTDLPackTensor`, `as_dlpack`), `GDFTCalculator` for ASE, and `.to_dict()`, `.to_json()`, and `pickle` serialization.
- **Unified GPU Backend Vtable:** `gdft_gpu_ops` and `GPU_BACKENDS[]` in `src/gpu/gpu.c` dispatch Metal, CUDA, HIP, WebGPU, and CPU backends through one C11 ABI with adaptive K-blocked Ozaki FP64 `gdft_gpu_ozaki_dgemm` and `gdft_gpu_dsyrk_ozaki` plus opt-in device registration via `gdft_gpu_default_dev` and `gdft_gpu_set_default_dev`.

## Repository Layout

- [CMakeLists.txt](CMakeLists.txt): CMake build for `libgdft`, `libgdft_g16`, `g16`, `pgauss`, `formchk`, and `ctest` targets.
- [include/gdft.h](include/gdft.h), [include/gdft/](include/gdft/), [include/pgauss.h](include/pgauss.h), and [include/pgauss/](include/pgauss/): Public umbrella headers, orthogonal C API (`gdft_api.h`), integrated Gaussian parser API (`pgauss.h`), and per-module kernel headers.
- [src/](src/): Compiled C11 core (`core/`, `integrals/`, `scf/`, `xc/`, `sym/`, `geom/`, `analysis/`, `drv/`, `ckpt/`, `pgauss/`, `trc/`, `gpu/`).
- [ffi/python/gdft/](ffi/python/gdft/): PySCF-compatible Python package (`gto`, `scf`, `dft`, `grad`, `hessian`, `mp`, `cc`, `tdscf`, `mcscf`, `geomopt`, `prop`, `lo`, `diel`, `solvent`, `semiempirical`, `ad`, `interop`, `ml`, `g16`, `pgauss`, `qcschema`, `ase`, `tools`) backed by auto-generated `_ffi.py`.
- [matrix/](matrix/): 56-molecule, 61-calculation adversarial trace and PySCF oracle verification matrix (`uv run python -m matrix --out <dir>`).
- [app/g16/](app/g16/), [app/pgauss/](app/pgauss/), and [app/formchk/](app/formchk/): Standalone Gaussian 16 compatible front end (`build/g16`), validated in-memory C API (`libgdft_g16`), integrated Gaussian file parser CLI (`build/pgauss_cli`), and formatted checkpoint converter (`build/formchk`).
- [basis/](basis/): Shipped Gaussian basis sets, auxiliary fitting sets, and ECP definitions (`.gbs`, `.ecp`).
- [tests/](tests/): Strictly in-memory C (`ctest`) and Python/PySCF oracle suites (`tests/ffi/`, `tests/drv/`).
- [docs/](docs/): Sphinx User Guides (`docs/guides/`) and Technical Reference (`api.md`, `g16.md`, `custom.md`, `building.md`, `architecture.md`, `performance.md`, `gpu.md`).

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j
uv run pytest tests/ -q
uv run python -m matrix --out /tmp/gdft-matrix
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
