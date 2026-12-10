# VASP Front End (`gdft.vasp`)

`gdft.vasp` is a native pure-Python VASP front end backed directly by the C11 plane-wave Kohn-Sham DFT engine (`gdft.pbc.pw`). It parses standard VASP input files (`INCAR`, `POSCAR`, `CONTCAR`, `KPOINTS`, and user-supplied `POTCAR`), executes single-point SCF, ionic and cell relaxation, *ab initio* molecular dynamics (AIMD), and finite-difference phonons in double precision, and emits standard VASP output files (`OUTCAR`, `OSZICAR`, `CONTCAR`, `vasprun.xml`, `EIGENVAL`).

## Pseudopotential Policy and User-Supplied `POTCAR` Support

- `gdft` never ships or embeds proprietary VASP `POTCAR` datasets.
- Pass your own VASP `POTCAR` text via `potcar=...` or point to a local pseudopotential directory via `potcar_dir=...` (or the `$VASP_PP_PATH` environment variable, read without mutating `os.environ`).
- `parse_potcar` parses single- and multi-species concatenated `POTCAR` files separated by `End of Dataset`, extracting all PSCTR metadata (`TITEL`, `VRHFIN`, `LEXCH`, `ZVAL`, `POMASS`, `ENMAX`, `ENMIN`, `EAUG`, `EATOM`, `LPAW`, `LULTRA`, `RCLOC`, `RCORE`, `RWIGS`, `DEXC`, `RMAX`, `RAUG`, `RDEP`, `RDEPT`), `Atomic configuration`, `Description` projector channels, reciprocal-space local potential $v_{\mathrm{loc}}(q)$, partial core charge and kinetic energy densities, non-local projector matrices $D_{ij}^0$ and form factors $\beta(q)$ and $\beta(r)$, and `PAW radial sets`.
- `load_potcar_dir` resolves standard VASP directory layouts (`<dir>/<variant>/POTCAR`, `<dir>/potpaw_PBE/<variant>/POTCAR`, `<dir>/potpaw_LDA/<variant>/POTCAR`, and element variant mappings such as `{"Ba": "Ba_sv"}`).
- When neither `potcar` nor `potcar_dir` is supplied, `gdft.vasp` falls back seamlessly to the built-in open GTH/HGH pseudopotentials in `gdft.pbc.pw` (or user-supplied UPF v2 / PAW-XML datasets via `upf=...`).

## Supported Input Files and Tag Translation

- **`INCAR` (`parse_incar`)**: handles `#` and `!` full-line and inline comments, `;`-separated statements, `.TRUE.`, `.FALSE.`, `T`, and `F` booleans, Fortran `D`-exponent floats, and `N*val` repeat syntax (such as `MAGMOM = 60*0.6`).
- **Energy and SCF tags**: `ENCUT` (eV converted to Hartree via $E_{\mathrm{cut}} / E_h$), `EDIFF` (eV converted to Hartree), `NELM`, `NELMIN`, `NBANDS`, `NELECT`, `ISYM`, `ISMEAR` (`-1` Fermi-Dirac, `0` Gaussian, $\ge 1$ Methfessel-Paxton, `-5` tetrahedron DOS), and `SIGMA` (eV converted to Hartree).
- **Exchange-correlation and beyond-DFT tags**: `GGA` (`PE`, `PBE`, `PS`, `RP`, `91`, `CA`, `PZ`), `METAGGA`, `LHFCALC`, `HFSCREEN`, `AEXX`, `IVDW` (D2, D3, D3BJ, D4, TS), `ISPIN`, `MAGMOM`, `LDAU`, `LDAUL`, `LDAUU`, `LDAUJ`, `LSOL`, `EB_K`, `IDIPOL`, and `LDIPOL`.
- **`POSCAR` and `CONTCAR` (`parse_poscar`, `write_poscar`)**: supports VASP4 and VASP5 headers, positive linear scaling factors, negative target-volume scaling factors ($\Omega = |s|$), `Selective dynamics` (`T` and `F` boolean masks), `Direct` and `Cartesian` coordinates, and optional velocity blocks.
- **`KPOINTS` (`parse_kpoints`)**: supports Automatic (`A` with length $R_k$), Gamma (`G`), Monkhorst-Pack (`M`), Line-mode (`L` band paths), and explicit weighted k-point lists (including pymatgen-generated files with or without a shift line).

## Calculation Modes

- **Single-point SCF (`NSW = 0` or `IBRION = -1`)**: evaluates total and free Kohn-Sham energies, band eigenvalues, occupations, analytic nuclear forces $\mathbf{F}_I = -\nabla_{\mathbf{R}_I} E$, and the analytic Cauchy stress tensor $\sigma_{\alpha\beta} = \Omega^{-1} \partial E / \partial \varepsilon_{\alpha\beta}$ via C11 `gdft.pbc.pw`.
- **Ionic and cell relaxation (`IBRION = 1, 2`, `ISIF = 2, 3`, `NSW > 0`)**: relaxes ionic coordinates (`ISIF = 2`) or both ions and cell vectors (`ISIF = 3`) using trust-radius backtracking until `EDIFFG` is satisfied while strictly honoring `Selective dynamics` frozen coordinates.
- **AIMD (`IBRION = 0`, `NSW > 0`)**: runs velocity-Verlet NVE (`SMASS = -3`) or Nosé-Hoover / velocity-rescaling NVT (`SMASS >= 0` or `SMASS = -1`) dynamics in atomic units with timestep `POTIM` (fs) and temperature ramp from `TEBEG` to `TEEND` (K), using `POTCAR` `POMASS` or IUPAC atomic weights and strictly honoring `Selective dynamics`.
- **Finite-difference phonons (`IBRION = 5, 6`)**: computes the mass-weighted dynamical matrix $D_{i\alpha, j\beta} = (m_i m_j)^{-1/2} \partial^2 E / (\partial R_{i\alpha} \partial R_{j\beta})$ by central (`NFREE = 2`) or forward (`NFREE = 1`) displacements of size `POTIM` ($\text{\AA}$) on free degrees of freedom and returns harmonic frequencies in $\mathrm{cm}^{-1}$ and normal modes.

## Python API and ASE Interoperability

```python
from ase import Atoms
from ase.constraints import FixAtoms
from gdft.vasp import VaspJob, run_vasp

atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.78, 0.0, 0.0]], cell=[3.6, 3.6, 3.6], pbc=True)
atoms.set_constraint(FixAtoms(indices=[0]))

job = VaspJob.from_ase(
    atoms,
    incar={"ENCUT": 300.0, "EDIFF": 1e-7, "IBRION": 2, "ISIF": 2, "NSW": 10, "GGA": "PE"},
)
res = job.run()
relaxed_atoms = res.to_ase()
```

- `VaspJob.from_ase` and `VaspJob.to_ase` use real `ase.Atoms`, `ase.constraints.FixAtoms`, and `ase.constraints.FixScaled` directly (raising `ImportError` if `ase` is not installed).
- `VaspResult.to_ase` attaches an `ase.calculators.singlepoint.SinglePointCalculator` populated with energy (eV), forces ($\mathrm{eV}/\text{\AA}$), and Voigt stress ($\mathrm{eV}/\text{\AA}^3$).
- All output formatters (`format_outcar`, `format_oszicar`, `format_contcar`, `format_vasprun_xml`, `format_eigenval`) operate strictly in memory.

## Command-Line Interface

```bash
uv run gdft-vasp [workdir] [--potcar-dir /path/to/potpaw_PBE] [--nthreads 4]
# or directly as a Python module:
python -m gdft.vasp [workdir] [--potcar-dir /path/to/potpaw_PBE] [--nthreads 4]
```

- Reads `POSCAR`, `INCAR`, `KPOINTS`, and optional `POTCAR` from `workdir` (defaulting to the current directory).
- Writes `OUTCAR`, `OSZICAR`, `CONTCAR`, `vasprun.xml`, and `EIGENVAL` into `workdir`.
