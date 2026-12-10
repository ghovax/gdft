# Ecosystem Interoperability

`gdft` connects compiled C11 `libgdft` kernels directly to the Python scientific computing ecosystem with `numpy` as the sole hard runtime dependency. Optional third-party packages (`ase`, `torch`, `jax`, `h5py`, `pint`, `pandas`, `polars`) are used directly by callers rather than wrapped behind thin adapter layers.

## Native Ecosystem Interfaces

| Domain | Module & Entry Points | Behavior |
|---|---|---|
| ASE | `gdft.calculator` (`gdft.GDFTCalculator`, `gdft.GFN2XTBCalculator`) | Real `ase.calculators.calculator.Calculator` subclasses supporting molecular (`Mole`) and periodic plane-wave (`PWDFT`) `ase.Atoms` with energy in eV, forces in eV per Angstrom, stress in eV per Angstrom cubed, and dipole in e Angstrom. |
| MolSSI QCSchema | `gdft.qcschema` (`compute`, `qcschema_mol`, `qcschema_load_mol`) | Coordinates in bohr; accepts standard QCSchema `AtomicInput` (`energy`, `gradient`, `hessian`) and returns JSON-serializable `AtomicResult` dictionaries. |
| Gaussian 16 | `gdft.g16` (`parse`, `run`, `G16Job`, `logparse`, `formchk`) | Pure-Python `.gjf`, `.log`, `.fchk`, `.cube`, and `.sdf` parsing and in-memory execution backed by `libgdft`. |
| VASP | `gdft.vasp` (`run_vasp`, `VaspJob`, `parse_poscar`, `parse_incar`, `format_outcar`, `format_vasprun_xml`) | Pure-Python `INCAR`/`POSCAR`/`KPOINTS`/`POTCAR` front end backed by C11 `gdft.pbc.pw`. |
| Automatic Differentiation & DLPack | `gdft.ad` (`grad`, `vjp`, `cphf_response`, `xc_param_grad`, `torch_energy`, `jax_energy`, `GDFTDLPackTensor`, `scf_vjp`, `mp2_vjp`, `tddft_vjp`, `opt_vjp`, `ddcosmo_vjp`, `ad_implicit_vjp`, `define_xc_`) | First-class reverse-mode AD, CPHF implicit adjoints, single-pass Hellmann-Feynman ML-XC parameter gradients, lazy PyTorch and JAX custom-VJP primitives, and zero-copy DLPack views (`GDFTDLPackTensor.from_array`). |
| Batched C11 Execution | `gdft.ml` (`batch_run`, `ActiveLearningDriver`, `DeltaMLCommittee`) | Concurrent OpenMP-team SCF and force evaluation via `gdft_api_batch_run`. |
| C-ABI Dynamics & Phonon Bridges | `gdft.bridge` (`BridgeConfig`, `BridgeFrame`, `Phono3pyBridge`, `IPIBridge`, `PLUMEDBridge`, `unit_factors`, `virial_stress`, `scale_forces`) | Thin bindings over `src/drv/bridge.c` (`include/gdft/gdft_bridge.h`) for CODATA 2018 unit conversion, virial/stress mapping, i-PI binary wire codecs, PLUMED CV biases, and FC2/FC3 acoustic sum rules. |
| Chemistry Formats | `gdft.tools` (`xyz_string`, `from_xyz`, `to_molden`, `from_molden`, `fchk_string`, `to_trexio`, `from_trexio`, `to_trexio_hdf5`, `from_trexio_hdf5`, `cubegen`) | Strictly in-memory molecular and wavefunction serialization using vectorized NumPy parsing. |

## Usage Examples

### ASE Molecular and Periodic Calculators

```python
from ase import Atoms
import gdft

atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]])
atoms.calc = gdft.GDFTCalculator(xc="b3lyp", basis="def2-svp")
e_ev = atoms.get_potential_energy()
forces_ev_ang = atoms.get_forces()
```

### MolSSI QCSchema

```python
import gdft
from gdft import qcschema

mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp")
res = qcschema.compute(
    {
        "driver": "energy",
        "model": {"method": "pbe", "basis": "def2-svp"},
        "molecule": qcschema.qcschema_mol(mol),
    }
)
```

### Differentiable Physics and Zero-Copy DLPack

```python
import numpy as np
import gdft
from gdft import ad, dft

mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp")
mf = dft.RKS(mol, xc="pbe").run()
dl_mo = ad.GDFTDLPackTensor.from_array(np.ascontiguousarray(mf.mo_coeff))
mo_view = np.from_dlpack(dl_mo)
```

### In-Memory Chemistry Formats (XYZ, Molden, FCHK, TREXIO)

```python
from gdft import dft, tools

mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp")
mf = dft.RKS(mol, xc="pbe").run()

xyz_text = tools.xyz_string(mol)
mol_roundtrip = tools.from_xyz(xyz_text, basis="def2-svp")
molden_text = tools.to_molden(mf)
parsed_molden = tools.from_molden(molden_text)
trexio_text = tools.to_trexio(mf)
parsed_trexio = tools.from_trexio(trexio_text)
```

## Notes

- Internal calculations run strictly in atomic units (Hartree, bohr, elementary charge times bohr); conversions occur only at explicit external boundaries (ASE, QCSchema, VASP, `gdft.bridge`, and `pint.Quantity` inputs).
- All formatters and parsers in `gdft.tools` operate strictly in memory without writing temporary files to disk.
