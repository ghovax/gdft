# Python Scientific Ecosystem Interoperability

`gdft.interop` connects compiled C11 `libgdft` kernels directly to the wider Python scientific computing ecosystem with `numpy` as the sole hard runtime dependency. Optional libraries are imported lazily or accepted through standard duck-typed protocols.

## Interoperability Matrix

| Ecosystem Package | Entry Points | Units and Notes |
| --- | --- | --- |
| ASE | `from_ase`, `to_ase`, `ase_calculator` | Positions in Angstrom; preserves charges, magnetic moments, cell, and periodic boundary conditions; `GDFTCalculator` returns energy in eV and forces in eV per Angstrom. |
| PySCF | `from_pyscf`, `to_pyscf` | Bidirectional conversion of geometry, basis, charge, spin, unit, Cartesian flag, symmetry, and ECP; unwraps PySCF mean-field objects automatically. |
| MolSSI QCSchema / QCElemental / QCEngine | `from_qcel`, `to_qcel`, `QCEngineHarness` | Coordinates in Bohr; supports `qcelemental.models.Molecule`, dicts, `AtomicInput` (`energy`, `gradient`, `hessian`), and `OptimizationInput` producing strict JSON-serializable QCSchema outputs. |
| RDKit | `from_rdkit`, `to_rdkit` | Extracts 3D conformer coordinates in Angstrom, atomic numbers, total formal charge, and total radical electron spin. |
| Pymatgen | `from_pymatgen`, `to_pymatgen` | Handles `Molecule` and periodic `Structure` objects via `sites`, `species`, Cartesian coordinates, charge, spin multiplicity, and lattice matrices. |
| MDTraj / MDAnalysis / OpenMM | `from_mdtraj`, `from_mdanalysis`, `from_openmm` | Converts MDTraj nanometers and OpenMM `Quantity` units to Angstrom automatically; preserves MDTraj unit cell vectors and MDAnalysis total charge. |
| cclib | `to_cclib` | Produces `cclib.parser.data.ccData` when `cclib` is installed or a JSON-serializable `ccData`-compatible dict from converged SCF objects or `G16Result` (energies in eV, MO coefficients transposed to `(nmo, nbasis)`). |
| SciPy | `scipy_objective` | Returns an energy-and-gradient callable compatible with `scipy.optimize.minimize(..., jac=True)` with warm wavefunction reuse (`guess=prev_mf`). |
| PyTorch, JAX, and DLPack / Array API | `gdft.ad` (`energy_and_grad`, `value_and_vjp`, `cphf_response`, `xc_param_grad`, `torch_energy`, `jax_energy`), `torch_energy_and_forces`, `jax_energy_and_grad`, `as_dlpack`, `GDFTDLPackTensor`, `scf_vjp`, `mp2_vjp`, `tddft_vjp`, `opt_vjp`, `ddcosmo_vjp`, `ad_dft_energy_and_vjp`, `ad_implicit_vjp`, `define_xc_` | First-class reverse-mode AD, CPHF implicit adjoints (`coords`, `hcore`, `efield`), single-pass Hellmann-Feynman ML-XC parameter gradients, lazy-imported PyTorch and JAX custom-VJP primitives, zero-copy DLPack/Array-API views, and custom ML-XC callbacks (`define_xc_`). |
| Tables, Binary, and Chemistry Formats | `to_table`, `to_pandas`, `to_polars`, `to_npz_bytes`, `from_npz_bytes`, `to_hdf5_bytes`, `from_hdf5_bytes`, `from_xyz`, `to_xyz`, `from_sdf`, `from_fchk`, `to_fchk`, `to_molden` | Strictly in-memory serialization (`io.BytesIO` for NPZ and HDF5); SDF and FCHK parsing run through compiled C11 `gdft.pgauss`. |

## Quick Examples

### ASE and PySCF

```python
import gdft
from gdft import interop

mol = gdft.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="def2-svp")

# ASE Atoms and Calculator
atoms = interop.to_ase(mol)
atoms.calc = interop.ase_calculator(xc="b3lyp", basis="def2-svp")
energy_ev = atoms.get_potential_energy()
forces_ev_ang = atoms.get_forces()

# Bidirectional PySCF conversion
pmol = interop.to_pyscf(mol)
mol_back = interop.from_pyscf(pmol)
```

### MolSSI QCSchema and QCEngineHarness

```python
from gdft import interop

harness = interop.QCEngineHarness()
res = harness.compute(
    {
        "schema_name": "qcschema_optimization_input",
        "schema_version": 1,
        "initial_molecule": interop.to_qcel(mol, as_dict=True),
        "input_specification": {
            "schema_name": "qcschema_input",
            "schema_version": 1,
            "driver": "gradient",
            "model": {"method": "b3lyp", "basis": "def2-svp"},
        },
        "keywords": {"maxsteps": 50},
    }
)
```

### SciPy Optimization with Warm Wavefunction Reuse

```python
from scipy.optimize import minimize
from gdft import dft, interop

mf = dft.RKS(mol, xc="pbe").density_fit().run()
obj = interop.scipy_objective(mf, unit="Bohr")
opt = minimize(obj, mol.atom_coords(unit="Bohr").reshape(-1), method="L-BFGS-B", jac=True)
```

### PyTorch, JAX, and First-Class Automatic Differentiation (`gdft.ad`)

```python
from gdft import ad

# Pure NumPy energy, analytic gradient, reverse-mode VJP, and CPHF adjoints
e_tot, grad = ad.energy_and_grad(mol, coords_bohr, method="rks", xc="b3lyp", unit="Bohr")
e_val, vjp_fn = ad.value_and_vjp(mol, coords_bohr, method="rks", xc="b3lyp", unit="Bohr")
grad_coords = vjp_fn(1.0)

# Lazy PyTorch autograd primitive backed by C11 analytic nuclear gradients
torch_fn = ad.torch_energy(mol, method="rks", xc="b3lyp", unit="Bohr")
energy = torch_fn(coords_tensor)
energy.backward()

# Lazy JAX custom_vjp primitive backed by C11 analytic nuclear gradients
jax_fn = ad.jax_energy(mol, method="rks", xc="b3lyp", unit="Bohr")
val, grad = jax.value_and_grad(jax_fn)(coords_array)
```

### Tabular, cclib, and In-Memory Binary/Chemistry Formats

```python
from gdft import interop

# cclib ccData or JSON-safe dict
cc = interop.to_cclib(mf)

# Tabular export (list of dicts, Pandas, or Polars)
orbitals = interop.to_table(mf, kind="orbitals")
mulliken = interop.to_table(mf, kind="mulliken")

# Strictly in-memory NPZ and HDF5 roundtrips
npz_bytes = interop.to_npz_bytes(mf)
restored = interop.from_npz_bytes(npz_bytes)

# Compiled C11 SDF and FCHK parsing in memory
mol_from_fchk = interop.from_fchk(interop.to_fchk(mf))
```

## Design Guarantees

- All electronic-structure numerics, nuclear gradients, geometry optimizations, and SDF/FCHK parsers execute in compiled double-precision C11 kernels.
- All serialization helpers (`to_npz_bytes`, `to_hdf5_bytes`, `to_xyz`, `to_fchk`, `to_molden`) operate strictly in memory without writing temporary files.
- Missing optional packages raise an informative `ImportError` only when an adapter that constructs that package's native object is called.
