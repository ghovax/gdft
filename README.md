# `gdft`

`gdft` is a fast, composable double-precision (`float64`) electronic-structure library with a PySCF-compatible Python API, Gaussian 16 (`gdft.g16`) and VASP (`gdft.vasp`) front ends, ASE integration (`GDFTCalculator`), and MolSSI QCSchema v1 support.

> [!NOTE]
> `gdft` mirrors the standard PySCF Python API (`Mole`, `RHF`, `RKS`, `UKS`, `MP2`, `CCSD`, `TDDFT`, `CASSCF`, `Gradients`, `Hessian`, `density_fit`, `ddCOSMO`), so existing PySCF scripts and coding agents work out of the box while gaining additional capabilities. See [Extensions Beyond PySCF](docs/extensions.md) for the full list.

## Quickstart

All numerical outputs are returned in atomic units. Python boundaries accept duck-typed `pint.Quantity` inputs and interoperate directly with any user-created `pint.UnitRegistry()`.

```python
import gdft
import numpy as np
import pint
from gdft import diel, g16, hessian, qcschema

# Define the molecule using duck-typed pint.Quantity coordinates
ureg = pint.UnitRegistry()
ureg.enable_contexts("energy", "spectroscopy", "boltzmann")

mol = gdft.M(
    atom=[
        ("O", (0.0, 0.0, 0.1173) * ureg.angstrom),
        ("H", (0.0, 0.7572, -0.4692) * ureg.angstrom),
        ("H", (0.0, -0.7572, -0.4692) * ureg.angstrom),
    ],
    basis="def2-svp",
)

# Run DFT with density fitting, solvation, dispersion, gradients, and analytic Hessian
mf = mol.RKS(xc="b3lyp").density_fit().ddCOSMO(solvent="water").D3().run()
grad = mf.Gradients().kernel()
hess = mf.Hessian(
    temp_k=ureg.Quantity(25.0, "degC"),
    press_atm=1.01325 * ureg.bar,
).run()
harm = hessian.thermo.harmonic_analysis(mol, hess.de)
thermo = hessian.thermo.thermo(mf, harm["freq_au"])

# Convert atomic-unit outputs with the external UnitRegistry
e_kcal = (mf.e_tot * ureg.hartree).to("kcal/mol")
zpe_kj = (hess.zpe * ureg.hartree).to("kJ/mol")
dip_debye = (
    float(np.linalg.norm(mf.dip_moment(unit="au")))
    * ureg.elementary_charge
    * ureg.bohr
).to("debye")

# Run post-HF (MP2, CCSD(T)) and dielectric-dependent hybrid calculations
hf = mol.RHF().density_fit().run()
e_mp2_corr, _ = hf.MP2().kernel()
mycc = hf.CCSD().run()
e_ccsd_t = mycc.e_tot + mycc.ccsd_t()
diel_res = diel.dielectric(mol, method="b3lyp")

# Run a structured Gaussian 16 job
job = g16.G16Job.from_mol(mol, method="b3lyp", opt=True, freq=True, nproc=8)
res = job.run()

# Run a MolSSI QCSchema v1 single-point calculation
qc_res = qcschema.compute(
    {
        "driver": "energy",
        "model": {"method": "b3lyp", "basis": "def2-svp"},
        "molecule": qcschema.qcschema_mol(mol),
    }
)
```

See [`examples/README.md`](examples/README.md) for 41 self-contained runnable Python examples.

## Highlights

- **SCF and DFT ([DFT & Units](examples/dft_rks_uks.py)):** `RHF`, `UHF`, `ROHF`, `RKS`, `UKS`, and `ROKS` with density fitting, `RIJCOSX`, `MARI-J`, Abelian symmetry, `X2C`/`DKH2`, `ECP`, `D3`/`D4` dispersion, and user-defined Python or ML-XC callbacks via `gdft.define_xc_`.
- **Correlated and Excited States ([MP2 & CCSD](examples/mp2_ccsd_t.py), [TD-DFT](examples/tddft_excited.py)):** `MP2` energies, gradients, and Hessians; `CCSD`, `CCSD(T)`, `DLPNO-CCSD(T)`, `EOM-CCSD`, and `ADC(2)`; `CASSCF`, `SHCI`, `DMRG`, and `XMS-CASPT2`; `TDA`, `TDDFT`, `RT-TDDFT`, `NTO`, and excited-state gradients and Hessians.
- **Properties, Solvation, and Biomolecular Workflows ([Opt & Freq](examples/opt_freq_ase.py), [Solvation & EDA](examples/eda_sapt_almo.py), [xTB & QM/MM](examples/protein_xtb_qmmm.py)):** `ddCOSMO`, `ddPCM`, `IEFPCM`, `CPCM`, and `SMD` solvation; `GIAO-NMR`, `EPR`, `VCD`/`ROA`, nonlinear optics, `GVPT2`, `ALMO-EDA`, `DF-SAPT`, `QTAIM`/`ELF`/`NCI`, `GFN2-xTB`, and QM/MM.
- **Periodic Solids and Interoperability ([PBC Solids](examples/pbc_pw_stress.py), [Autodiff & Interop](examples/autodiff_interop.py)):** Plane-wave and GTO periodic DFT, stress, `GW-BSE`, `Wannier`, `GIPAW`, and `NEGF`; `gdft.ad` gradients, VJPs, and `torch`/`jax` integration; `GDFTCalculator` for ASE; and `gdft.g16` and `gdft.vasp` front ends.

## Build and Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j
uv run pytest tests/ -q
uv run python -m tests.matrix
```

## Documentation

- [Getting Started](docs/guides/getting-started.md) and [Running Calculations in Python](docs/guides/running-jobs.md)
- [Extensions Beyond PySCF](docs/extensions.md) and [Runnable Examples](examples/README.md)
- [API Reference](docs/api.md) and [Reference Catalog](docs/reference.md)
- [Gaussian 16 Front End](docs/g16.md) and [VASP Front End](docs/vasp.md)
- [XC Callbacks](docs/xc_callbacks.md), [Architecture](docs/architecture.md), [Performance](docs/performance.md), [GPU](docs/gpu.md), and [Benchmarks](docs/benchmarks.md)

## C11 Core and Native Interface

All numerical kernels are implemented in compiled C11 under [`src/`](src/) with GPU offload (`Metal`, `CUDA`, `HIP`, `WebGPU`) and exposed directly through [`include/gdft.h`](include/gdft.h) for native C/C++ integration. See [Building](docs/building.md) and [API Reference](docs/api.md) for C usage.

## License

`gdft` is released under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

> [!IMPORTANT]
> Before contributing, read [the gdft skill](.claude/skills/gdft/SKILL.md) and [AGENTS.md](AGENTS.md), and check `git log` to match the repository's engineering standards and verification rules. Submit changes via Pull Requests.
