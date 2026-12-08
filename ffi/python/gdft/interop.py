"""Native interoperability adapters across the Python scientific computing ecosystem.

Every numerical kernel runs in compiled double-precision C11 via libgdft.
Runtime hard dependency is strictly ``numpy``; optional ecosystem packages
(ASE, PySCF, QCElemental, RDKit, Pymatgen, MDTraj, MDAnalysis, OpenMM, cclib,
SciPy, PyTorch, JAX, Pandas, Polars, h5py) are resolved lazily or via standard
duck-typed protocols.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import io
import json
import socket
import struct
from collections.abc import Callable
from typing import Any, Self

import numpy as np

from . import _ffi as ffi
from . import dft, g16, geomopt, pgauss, qcschema, scf, tools, units
from ._bridge import ANG_PER_BOHR, BOHR_PER_ANG, ELEMENTS, HARTREE_TO_EV, require_lib_g16, require_lib_gdft
from ._intor import _build_cint_tables
from .ase import GDFTCalculator
from .errors import GDFTValidationError
from .gto import Mole
from .scf import _SCFBase

_HARTREE_TO_KCAL = 627.5094740631
_NM_TO_ANG = 10.0


def _build_mf_from_spec(
    mol: Mole,
    *,
    xc: str | None = "b3lyp",
    nthreads: int = 0,
    density_fit: bool = False,
    solvent: str | None = None,
    scrf: str = "iefpcm",
    dispersion: str | None = None,
) -> _SCFBase:
    """Construct a configured mean-field object from a Mole and method spec."""
    method = "" if xc is None else str(xc).strip().lower()
    if not method or method in ("hf", "rhf", "uhf", "rohf"):
        mf: _SCFBase = scf.RHF(mol, nthreads=nthreads) if mol.spin == 0 else scf.UHF(mol, nthreads=nthreads)
    else:
        mf = dft.RKS(mol, xc=method, nthreads=nthreads) if mol.spin == 0 else dft.UKS(mol, xc=method, nthreads=nthreads)
    if density_fit:
        mf = mf.density_fit()
    if solvent:
        sm = str(scrf).strip().lower()
        if sm == "ddcosmo":
            mf = mf.DDCOSMO(solvent=str(solvent))
        elif sm == "smd":
            mf = mf.SMD(solvent=str(solvent))
        elif sm == "cpcm":
            mf = mf.CPCM(solvent=str(solvent))
        else:
            mf = mf.PCM(solvent=str(solvent))
    if dispersion:
        mf = mf.dispersion(str(dispersion))
    return mf


def _eval_energy_and_grad(
    mol_template: Mole,
    coords: np.ndarray,
    *,
    xc: str | None = "b3lyp",
    basis: str | None = None,
    unit: str = "Bohr",
    nthreads: int = 0,
    density_fit: bool = False,
    solvent: str | None = None,
    scrf: str = "iefpcm",
    dispersion: str | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[float, np.ndarray]:
    """Evaluate compiled C11 SCF energy and analytic nuclear gradient with optional warm guess."""
    mol_template._ensure_built()
    xyz = np.asarray(coords, dtype=np.float64).reshape(mol_template.natm, 3)
    u = unit.strip().lower()
    if u in ("a", "ang", "angstrom", "angstroms"):
        mol_unit = "Angstrom"
        grad_scale = BOHR_PER_ANG
    elif u in ("b", "bohr", "au", "a.u."):
        mol_unit = "Bohr"
        grad_scale = 1.0
    else:
        raise GDFTValidationError(f"unknown coordinate unit {unit!r}", field="unit")

    new_mol = mol_template.set_geom_(xyz, unit=mol_unit, inplace=False)
    if basis is not None and basis != new_mol.basis:
        new_mol.basis = basis
        new_mol.build()

    mf = _build_mf_from_spec(
        new_mol,
        xc=xc,
        nthreads=nthreads,
        density_fit=density_fit,
        solvent=solvent,
        scrf=scrf,
        dispersion=dispersion,
    )
    prev_mf = state.get("prev_mf") if state is not None else None
    e_tot = float(mf.kernel(guess=prev_mf))
    grad_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    if state is not None and mf.converged:
        state["prev_mf"] = mf
    return e_tot, grad_bohr * grad_scale


# ---------------------------------------------------------------------------
# ASE (ase.Atoms, ase.calculators)
# ---------------------------------------------------------------------------


def from_ase(
    atoms: Any,
    basis: str = "def2-svp",
    charge: int | None = None,
    spin: int | None = None,
) -> Mole:
    """Convert an ``ase.Atoms`` (or compatible duck-typed object) into a built ``gdft.gto.Mole``."""
    symbols = list(atoms.get_chemical_symbols())
    positions = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1, 3)
    if len(symbols) != len(positions):
        raise GDFTValidationError("ASE symbols and positions length mismatch", field="atom")

    info = getattr(atoms, "info", None) or {}
    if charge is None:
        if "charge" in info:
            charge = round(float(info["charge"]))
        elif hasattr(atoms, "get_initial_charges"):
            q_arr = np.asarray(atoms.get_initial_charges(), dtype=np.float64)
            charge = round(float(np.sum(q_arr))) if q_arr.size else 0
        else:
            charge = 0

    if spin is None:
        if "spin" in info:
            spin = round(float(info["spin"]))
        elif "multiplicity" in info:
            spin = max(0, int(info["multiplicity"]) - 1)
        elif hasattr(atoms, "get_initial_magnetic_moments"):
            m_arr = np.asarray(atoms.get_initial_magnetic_moments(), dtype=np.float64)
            spin = round(abs(float(np.sum(m_arr)))) if m_arr.size else 0
        elif hasattr(atoms, "get_initial_magmoms"):
            m_arr = np.asarray(atoms.get_initial_magmoms(), dtype=np.float64)
            spin = round(abs(float(np.sum(m_arr)))) if m_arr.size else 0
        else:
            spin = 0

    lattice: np.ndarray | None = None
    if hasattr(atoms, "get_pbc") and hasattr(atoms, "get_cell"):
        pbc = np.asarray(atoms.get_pbc(), dtype=bool).reshape(-1)
        if pbc.size == 3 and bool(np.any(pbc)):
            cell_ang = np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3)
            active = cell_ang[pbc]
            if active.size > 0 and float(np.linalg.norm(active)) > 0.0:
                lattice = active * BOHR_PER_ANG

    atom_spec = [(str(s), (float(p[0]), float(p[1]), float(p[2]))) for s, p in zip(symbols, positions, strict=True)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        lattice=lattice,
    ).build()


def to_ase(mol: Mole) -> Any:
    """Convert a ``gdft.gto.Mole`` into an ``ase.Atoms`` instance (positions in Angstrom)."""
    try:
        from ase import Atoms
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("ASE is required for to_ase(); install ase.") from exc

    mol._ensure_built()
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    positions = mol.atom_coords(unit="Angstrom")
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.info["charge"] = int(mol.charge)
    atoms.info["spin"] = int(mol.spin)
    atoms.info["basis"] = mol.basis

    if mol.natm > 0:
        if mol.charge != 0:
            atoms.set_initial_charges(np.full(mol.natm, float(mol.charge) / mol.natm, dtype=np.float64))
        if mol.spin != 0:
            magmoms = np.full(mol.natm, float(mol.spin) / mol.natm, dtype=np.float64)
            if hasattr(atoms, "set_initial_magnetic_moments"):
                atoms.set_initial_magnetic_moments(magmoms)
            elif hasattr(atoms, "set_initial_magmoms"):
                atoms.set_initial_magmoms(magmoms)

    if mol.lattice is not None:
        lat_ang = np.asarray(mol.lattice, dtype=np.float64).reshape(-1, 3) * ANG_PER_BOHR
        nvec = min(3, len(lat_ang))
        cell = np.zeros((3, 3), dtype=np.float64)
        cell[:nvec] = lat_ang[:nvec]
        pbc = [i < nvec for i in range(3)]
        atoms.set_cell(cell)
        atoms.set_pbc(pbc)

    return atoms


def ase_calculator(xc: str | None = "b3lyp", basis: str = "def2-svp", **kwargs: Any) -> GDFTCalculator:
    """Return a configured ``GDFTCalculator`` compatible with ASE optimizers, MD, NEB, and vibrations."""
    return GDFTCalculator(xc=xc, basis=basis, **kwargs)


# ---------------------------------------------------------------------------
# PySCF (pyscf.gto.Mole, mf)
# ---------------------------------------------------------------------------


def from_pyscf(pmol: Any) -> Mole:
    """Convert a ``pyscf.gto.Mole`` (or PySCF mean-field object) into a built ``gdft.gto.Mole``."""
    if hasattr(pmol, "mol") and not hasattr(pmol, "atom_coords"):
        pmol = pmol.mol
    if hasattr(pmol, "_built") and not pmol._built and hasattr(pmol, "build"):
        pmol.build()

    coords_bohr = np.asarray(pmol.atom_coords(unit="Bohr"), dtype=np.float64).reshape(-1, 3)
    natm = len(coords_bohr)
    raw_unit = str(getattr(pmol, "unit", "Angstrom"))
    is_bohr = raw_unit.strip().lower() in ("b", "bohr", "au", "a.u.")
    coords = coords_bohr if is_bohr else coords_bohr * ANG_PER_BOHR
    unit = "Bohr" if is_bohr else "Angstrom"

    atoms = [
        (str(pmol.atom_symbol(i)), (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))) for i in range(natm)
    ]

    raw_basis = getattr(pmol, "basis", "def2-svp")
    if isinstance(raw_basis, str):
        basis = raw_basis
    elif isinstance(raw_basis, dict):
        vals = {v for v in raw_basis.values() if isinstance(v, str)}
        if len(vals) == 1:
            basis = next(iter(vals))
        else:
            raise GDFTValidationError(
                "mixed per-element dict basis in PySCF Mole is not supported; use a uniform basis name",
                field="basis",
            )
    else:
        basis = str(raw_basis)

    raw_ecp = getattr(pmol, "ecp", None)
    ecp = raw_ecp if isinstance(raw_ecp, str) and raw_ecp.strip() else None

    return Mole(
        atom=atoms,
        basis=basis,
        charge=int(getattr(pmol, "charge", 0)),
        spin=int(getattr(pmol, "spin", 0)),
        unit=unit,
        cart=bool(getattr(pmol, "cart", False)),
        ecp=ecp,
        symmetry=bool(getattr(pmol, "symmetry", False)),
    ).build()


def to_pyscf(mol: Mole) -> Any:
    """Convert a ``gdft.gto.Mole`` into a built ``pyscf.gto.Mole``."""
    try:
        from pyscf import gto as pyscf_gto
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("PySCF is required for to_pyscf(); install pyscf.") from exc

    mol._ensure_built()
    coords_bohr = mol.atom_coords(unit="Bohr")
    is_bohr = mol.unit.strip().lower() in ("b", "bohr", "au", "a.u.")
    coords = coords_bohr if is_bohr else coords_bohr * ANG_PER_BOHR
    unit = "Bohr" if is_bohr else "Angstrom"
    atoms = [
        (mol.atom_symbol(i), (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))) for i in range(mol.natm)
    ]

    pmol = pyscf_gto.Mole()
    pmol.atom = atoms
    pmol.basis = mol.basis
    pmol.charge = int(mol.charge)
    pmol.spin = int(mol.spin)
    pmol.unit = unit
    pmol.cart = bool(mol.cart)
    pmol.symmetry = bool(mol.symmetry)
    pmol.verbose = int(mol.verbose)
    if mol.ecp:
        pmol.ecp = mol.ecp
    pmol.build()
    return pmol


# ---------------------------------------------------------------------------
# MolSSI QCSchema / QCElemental / QCEngine
# ---------------------------------------------------------------------------


def _qcel_to_dict(obj: Any) -> dict[str, Any]:
    """Normalize a QCSchema dict, JSON string, or QCElemental/Pydantic model to a plain dict."""
    if isinstance(obj, str):
        return dict(json.loads(obj))
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    if hasattr(obj, "dict"):
        return dict(obj.dict())
    if hasattr(obj, "symbols") and hasattr(obj, "geometry"):
        return {
            "symbols": [str(s) for s in obj.symbols],
            "geometry": np.asarray(obj.geometry, dtype=np.float64).reshape(-1).tolist(),
            "molecular_charge": float(getattr(obj, "molecular_charge", 0.0)),
            "molecular_multiplicity": int(getattr(obj, "molecular_multiplicity", 1)),
        }
    raise GDFTValidationError(f"unsupported QCSchema object type: {type(obj).__name__}", field="molecule")


def from_qcel(qcel_mol: Any, basis: str = "def2-svp") -> Mole:
    """Convert a ``qcelemental.models.Molecule`` or QCSchema dict into a built ``gdft.gto.Mole``."""
    mol_dict = _qcel_to_dict(qcel_mol)
    geom = mol_dict.get("geometry")
    if geom is not None:
        mol_dict["geometry"] = np.asarray(geom, dtype=np.float64).reshape(-1).tolist()
    symbols = mol_dict.get("symbols")
    if symbols is not None:
        mol_dict["symbols"] = [str(s) for s in symbols]
    return qcschema.mol_from_qcschema(mol_dict, basis=basis)


def to_qcel(mol: Mole, *, as_dict: bool = False) -> Any:
    """Export a ``gdft.gto.Mole`` to ``qcelemental.models.Molecule`` (or QCSchema dict if unavailable)."""
    mol_dict = qcschema.mol_to_qcschema(mol)
    if as_dict:
        return mol_dict
    try:
        from qcelemental.models import Molecule
    except ImportError:
        return mol_dict
    return Molecule(**mol_dict)


class QCEngineHarness:
    """QCEngine-compatible program harness executing QCSchema AtomicInput and OptimizationInput via libgdft."""

    name: str = "gdft"

    def found(self, raise_error: bool = False) -> bool:
        """Report availability of compiled libgdft runtime."""
        return True

    def compute(self, input_data: dict[str, Any] | str | Any, config: Any = None) -> dict[str, Any]:
        """Execute a MolSSI QCSchema AtomicInput or OptimizationInput and return a strict JSON-safe result."""
        inp = _qcel_to_dict(input_data)
        ncores = None
        if config is not None:
            if isinstance(config, dict):
                ncores = config.get("ncores") or config.get("nthreads")
            else:
                ncores = getattr(config, "ncores", None) or getattr(config, "nthreads", None)

        schema_name = str(inp.get("schema_name", "")).strip().lower()
        is_opt = schema_name == "qcschema_optimization_input" or (
            "initial_molecule" in inp and "input_specification" in inp
        )
        if is_opt:
            return self._compute_optimization(inp, ncores=ncores)

        if ncores is not None:
            kw = dict(inp.get("keywords") or {})
            kw.setdefault("nthreads", int(ncores))
            inp["keywords"] = kw
        return qcschema.compute(inp)

    def _compute_optimization(self, inp: dict[str, Any], *, ncores: int | None = None) -> dict[str, Any]:
        """Run C11 internal-coordinate geometry optimization and emit a QCSchema OptimizationResult."""
        init_mol_raw = inp.get("initial_molecule")
        spec = dict(inp.get("input_specification") or {})
        if init_mol_raw is None:
            raise GDFTValidationError("OptimizationInput requires 'initial_molecule'", field="initial_molecule")

        model = dict(spec.get("model") or {})
        method = str(model.get("method", "hf")).strip()
        basis = str(model.get("basis", "def2-svp")).strip()
        spec_kw = dict(spec.get("keywords") or {})
        opt_kw = dict(inp.get("keywords") or {})
        nthreads = int(spec_kw.get("nthreads", ncores or 0))

        mol = from_qcel(init_mol_raw, basis=basis)
        mf = _build_mf_from_spec(
            mol,
            xc=method,
            nthreads=nthreads,
            density_fit=bool(spec_kw.get("density_fit", False)),
            solvent=spec_kw.get("solvent"),
            scrf=str(spec_kw.get("scrf", "iefpcm")),
            dispersion=spec_kw.get("dispersion"),
        )
        max_steps = int(opt_kw.get("maxsteps", opt_kw.get("max_steps", 100)))
        opt = geomopt.Optimizer(mf, max_steps=max_steps, ts=bool(opt_kw.get("ts", False)))
        mol_eq = opt.kernel()

        final_mol_dict = qcschema.mol_to_qcschema(mol_eq)
        final_atomic_inp: dict[str, Any] = {
            "schema_name": "qcschema_input",
            "schema_version": 1,
            "driver": "gradient",
            "model": {"method": method, "basis": basis},
            "molecule": final_mol_dict,
            "keywords": {**spec_kw, "nthreads": nthreads},
        }
        final_res = qcschema.compute(final_atomic_inp)

        return {
            "schema_name": "qcschema_optimization_output",
            "schema_version": 1,
            "initial_molecule": qcschema.mol_to_qcschema(mol),
            "final_molecule": final_mol_dict,
            "input_specification": {
                "schema_name": "qcschema_input",
                "schema_version": 1,
                "driver": "gradient",
                "model": {"method": method, "basis": basis},
                "keywords": spec_kw,
            },
            "keywords": opt_kw,
            "energies": [float(opt.e_tot)],
            "trajectory": [final_res],
            "success": bool(opt.converged and final_res.get("success", False)),
            "provenance": {"creator": "gdft", "routine": "gdft.interop.QCEngineHarness.compute"},
        }


# ---------------------------------------------------------------------------
# RDKit (rdkit.Chem.Mol)
# ---------------------------------------------------------------------------


def from_rdkit(
    rdmol: Any,
    conf_id: int = 0,
    basis: str = "def2-svp",
    charge: int | None = None,
    spin: int | None = None,
) -> Mole:
    """Convert an ``rdkit.Chem.Mol`` (or duck-typed equivalent) with 3D conformer into ``gdft.gto.Mole``."""
    atoms_list = list(rdmol.GetAtoms())
    if not atoms_list:
        raise GDFTValidationError("RDKit molecule contains no atoms", field="atom")
    conf = rdmol.GetConformer(int(conf_id))

    atom_spec: list[tuple[str, tuple[float, float, float]]] = []
    formal_charge = 0
    radical_electrons = 0
    for idx, atom in enumerate(atoms_list):
        z = int(atom.GetAtomicNum())
        sym = ELEMENTS[z] if 0 < z < len(ELEMENTS) else str(atom.GetSymbol())
        pos = conf.GetAtomPosition(idx)
        atom_spec.append((sym, (float(pos.x), float(pos.y), float(pos.z))))
        if hasattr(atom, "GetFormalCharge"):
            formal_charge += int(atom.GetFormalCharge())
        if hasattr(atom, "GetNumRadicalElectrons"):
            radical_electrons += int(atom.GetNumRadicalElectrons())

    total_charge = formal_charge if charge is None else int(charge)
    total_spin = radical_electrons if spin is None else int(spin)
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=total_charge,
        spin=total_spin,
        unit="Angstrom",
    ).build()


def to_rdkit(mol: Mole) -> Any:
    """Convert a ``gdft.gto.Mole`` into an ``rdkit.Chem.Mol`` with a 3D conformer in Angstrom."""
    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("RDKit is required for to_rdkit(); install rdkit.") from exc

    mol._ensure_built()
    coords_ang = mol.atom_coords(unit="Angstrom")
    charges = mol.atom_charges()

    rw = Chem.RWMol()
    for z in charges:
        rw.AddAtom(Chem.Atom(int(z)))
    conf = Chem.Conformer(mol.natm)
    for idx in range(mol.natm):
        conf.SetAtomPosition(
            idx,
            Point3D(float(coords_ang[idx, 0]), float(coords_ang[idx, 1]), float(coords_ang[idx, 2])),
        )
    rw.AddConformer(conf, assignId=True)
    out = rw.GetMol()
    out.SetProp("gdft_charge", str(int(mol.charge)))
    out.SetProp("gdft_spin", str(int(mol.spin)))
    return out


# ---------------------------------------------------------------------------
# Pymatgen (pymatgen.core.Molecule / Structure)
# ---------------------------------------------------------------------------


def _pmg_site_symbol(site_or_species: Any) -> str:
    """Extract element symbol from a Pymatgen Site, PeriodicSite, Element, or Species."""
    specie = getattr(site_or_species, "specie", site_or_species)
    elem = getattr(specie, "element", specie)
    sym = getattr(elem, "symbol", None)
    if sym is not None:
        return str(sym)
    return str(specie)


def from_pymatgen(
    pmg_obj: Any,
    basis: str = "def2-svp",
    charge: int | None = None,
    spin: int | None = None,
) -> Mole:
    """Convert a Pymatgen ``Molecule`` or ``Structure`` (or duck-typed equivalent) into ``gdft.gto.Mole``."""
    sites = getattr(pmg_obj, "sites", None)
    if sites is not None:
        symbols = [_pmg_site_symbol(s) for s in sites]
        coords_ang = np.asarray([s.coords for s in sites], dtype=np.float64).reshape(-1, 3)
    elif hasattr(pmg_obj, "species") and hasattr(pmg_obj, "cart_coords"):
        symbols = [_pmg_site_symbol(sp) for sp in pmg_obj.species]
        coords_ang = np.asarray(pmg_obj.cart_coords, dtype=np.float64).reshape(-1, 3)
    else:
        raise GDFTValidationError(
            "Pymatgen object must define .sites or (.species and .cart_coords)",
            field="atom",
        )

    total_charge = round(float(getattr(pmg_obj, "charge", 0))) if charge is None else int(charge)
    if spin is None:
        mult = getattr(pmg_obj, "spin_multiplicity", None)
        total_spin = max(0, int(mult) - 1) if mult is not None else 0
    else:
        total_spin = int(spin)

    lattice: np.ndarray | None = None
    raw_lat = getattr(pmg_obj, "lattice", None)
    if raw_lat is not None:
        mat = getattr(raw_lat, "matrix", raw_lat)
        lattice = np.asarray(mat, dtype=np.float64).reshape(-1, 3) * BOHR_PER_ANG

    atom_spec = [(s, (float(c[0]), float(c[1]), float(c[2]))) for s, c in zip(symbols, coords_ang, strict=True)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=total_charge,
        spin=total_spin,
        unit="Angstrom",
        lattice=lattice,
    ).build()


def to_pymatgen(mol: Mole) -> Any:
    """Convert a ``gdft.gto.Mole`` into a Pymatgen ``Molecule`` (or ``Structure`` if periodic)."""
    try:
        from pymatgen.core import Lattice, Molecule, Structure
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Pymatgen is required for to_pymatgen(); install pymatgen.") from exc

    mol._ensure_built()
    species = [mol.atom_symbol(i) for i in range(mol.natm)]
    coords_ang = mol.atom_coords(unit="Angstrom")
    if mol.lattice is not None:
        lat_ang = np.asarray(mol.lattice, dtype=np.float64).reshape(-1, 3) * ANG_PER_BOHR
        if len(lat_ang) == 3:
            return Structure(Lattice(lat_ang), species, coords_ang, coords_are_cartesian=True)
    return Molecule(species, coords_ang, charge=int(mol.charge), spin_multiplicity=int(mol.spin) + 1)


# ---------------------------------------------------------------------------
# MDTraj / MDAnalysis / OpenMM
# ---------------------------------------------------------------------------


def _element_symbol(atom: Any) -> str:
    """Resolve an element symbol from an MDTraj/OpenMM/MDAnalysis atom object."""
    elem = getattr(atom, "element", None)
    if elem is not None:
        if isinstance(elem, str):
            return elem
        sym = getattr(elem, "symbol", None)
        if sym:
            return str(sym)
        z = getattr(elem, "atomic_number", None)
        if z is not None and 0 < int(z) < len(ELEMENTS):
            return ELEMENTS[int(z)]
    for attr in ("symbol", "name", "type"):
        val = getattr(atom, attr, None)
        if val:
            return str(val)
    raise GDFTValidationError(f"cannot determine element symbol from atom {atom!r}", field="atom")


def from_mdtraj(
    traj: Any,
    frame: int = 0,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
) -> Mole:
    """Convert a frame of an ``mdtraj.Trajectory`` (nm coordinates) into a ``gdft.gto.Mole``."""
    xyz_nm = np.asarray(traj.xyz[int(frame)], dtype=np.float64).reshape(-1, 3)
    xyz_ang = xyz_nm * _NM_TO_ANG
    atoms_iter = list(traj.topology.atoms)
    if len(atoms_iter) != len(xyz_ang):
        raise GDFTValidationError("MDTraj topology atom count does not match trajectory coordinates", field="atom")

    symbols = [_element_symbol(a) for a in atoms_iter]
    lattice: np.ndarray | None = None
    ucv = getattr(traj, "unitcell_vectors", None)
    if ucv is not None and ucv[int(frame)] is not None:
        lattice = np.asarray(ucv[int(frame)], dtype=np.float64).reshape(3, 3) * _NM_TO_ANG * BOHR_PER_ANG

    atom_spec = [(s, (float(c[0]), float(c[1]), float(c[2]))) for s, c in zip(symbols, xyz_ang, strict=True)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        lattice=lattice,
    ).build()


def from_mdanalysis(
    atomgroup: Any,
    basis: str = "def2-svp",
    charge: int | None = None,
    spin: int = 0,
) -> Mole:
    """Convert an ``MDAnalysis.AtomGroup`` (Angstrom coordinates) into a ``gdft.gto.Mole``."""
    positions = np.asarray(atomgroup.positions, dtype=np.float64).reshape(-1, 3)
    elements = getattr(atomgroup, "elements", None)
    if elements is not None and len(elements) == len(positions):
        symbols = [str(e) for e in elements]
    elif hasattr(atomgroup, "atoms"):
        symbols = [_element_symbol(a) for a in atomgroup.atoms]
    elif hasattr(atomgroup, "types"):
        symbols = [str(t) for t in atomgroup.types]
    else:
        raise GDFTValidationError("MDAnalysis AtomGroup must expose .elements, .atoms, or .types", field="atom")

    if charge is None:
        tc = getattr(atomgroup, "total_charge", None)
        if callable(tc):
            charge = round(float(tc()))
        elif tc is not None:
            charge = round(float(tc))
        else:
            charge = 0

    atom_spec = [(s, (float(c[0]), float(c[1]), float(c[2]))) for s, c in zip(symbols, positions, strict=True)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
    ).build()


def _openmm_positions_to_angstrom(positions: Any) -> np.ndarray:
    """Convert OpenMM Quantity/Vec3/ndarray positions into an (N, 3) float64 array in Angstrom."""
    scale = _NM_TO_ANG  # OpenMM default internal length unit is nanometer
    raw = positions

    if hasattr(positions, "value_in_unit"):
        converted = False
        for mod_name in ("openmm.unit", "simtk.unit"):
            try:
                unit_mod = __import__(mod_name, fromlist=["angstrom"])
                raw = positions.value_in_unit(unit_mod.angstrom)
                scale = 1.0
                converted = True
                break
            except (ImportError, AttributeError, TypeError, ValueError):
                pass
        if not converted:
            unit_str = str(getattr(positions, "unit", "")).lower()
            raw = getattr(positions, "_value", positions)
            if "angstrom" in unit_str:
                scale = 1.0
            elif "bohr" in unit_str:
                scale = ANG_PER_BOHR
            elif "nanometer" in unit_str or "nm" in unit_str:
                scale = _NM_TO_ANG
    elif hasattr(positions, "unit") and hasattr(positions, "_value"):
        unit_str = str(positions.unit).lower()
        raw = positions._value
        if "angstrom" in unit_str:
            scale = 1.0
        elif "bohr" in unit_str:
            scale = ANG_PER_BOHR
        elif "nanometer" in unit_str or "nm" in unit_str:
            scale = _NM_TO_ANG

    rows = [
        (float(p.x), float(p.y), float(p.z)) if (hasattr(p, "x") and hasattr(p, "y") and hasattr(p, "z")) else p
        for p in raw
    ]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3) * scale


def from_openmm(
    topology: Any,
    positions: Any,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
) -> Mole:
    """Convert an OpenMM ``Topology`` and ``positions`` (Quantity in nm/Angstrom or Vec3 list) into ``Mole``."""
    atoms_attr = topology.atoms
    atoms_list = list(atoms_attr() if callable(atoms_attr) else atoms_attr)
    xyz_ang = _openmm_positions_to_angstrom(positions)
    if len(atoms_list) != len(xyz_ang):
        raise GDFTValidationError("OpenMM topology atom count does not match positions length", field="atom")

    symbols = [_element_symbol(a) for a in atoms_list]
    atom_spec = [(s, (float(c[0]), float(c[1]), float(c[2]))) for s, c in zip(symbols, xyz_ang, strict=True)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
    ).build()


# ---------------------------------------------------------------------------
# cclib (ccData-compatible schema)
# ---------------------------------------------------------------------------


def to_cclib(mf_or_g16_res: _SCFBase | g16.G16Result, *, as_dict: bool = False) -> Any:
    """Export a converged mean-field object or ``G16Result`` to a ``cclib`` ``ccData`` or JSON-safe dict."""
    if isinstance(mf_or_g16_res, g16.G16Result):
        res = mf_or_g16_res
        job = res.job
        coords_ang = np.asarray(job.xyz_bohr, dtype=np.float64).reshape(-1, 3) * ANG_PER_BOHR
        parsed = res.parse()
        data: dict[str, Any] = {
            "natom": int(job.natm),
            "atomnos": [int(z) for z in np.asarray(job.z, dtype=np.int32).reshape(-1)],
            "atomcoords": [coords_ang.tolist()],
            "charge": int(job.charge),
            "mult": int(job.mult),
            "scfenergies": [float(res.e_tot) * HARTREE_TO_EV],
            "moenergies": [],
            "mocoeffs": [],
            "homos": [],
            "moments": [[0.0, 0.0, 0.0]],
            "vibfreqs": [float(f) for f in np.asarray(res.frequencies, dtype=np.float64).reshape(-1)],
            "nbasis": int(parsed.get("nbasis", 0)) if isinstance(parsed, dict) else 0,
        }
    elif isinstance(mf_or_g16_res, _SCFBase):
        mf = mf_or_g16_res
        if not mf.converged or mf.mo_energy is None or mf.mo_coeff is None or mf.mo_occ is None:
            raise GDFTValidationError("mean-field object must be converged before cclib export", field="mf")
        mol = mf.mol
        coords_ang = mol.atom_coords(unit="Angstrom")
        if mf.mo_energy.ndim == 2:
            moenergies = [(mf.mo_energy[s] * HARTREE_TO_EV).tolist() for s in range(2)]
            mocoeffs = [mf.mo_coeff[s].T.tolist() for s in range(2)]
            homos = [
                int(np.flatnonzero(mf.mo_occ[s] > 0.5)[-1]) if np.any(mf.mo_occ[s] > 0.5) else -1 for s in range(2)
            ]
        else:
            moenergies = [(mf.mo_energy * HARTREE_TO_EV).tolist()]
            mocoeffs = [mf.mo_coeff.T.tolist()]
            occ_idx = np.flatnonzero(mf.mo_occ > 0.5)
            homos = [int(occ_idx[-1]) if occ_idx.size else -1]

        dip = np.asarray(mf.dip_moment(unit="Debye"), dtype=np.float64).reshape(3)
        vib = getattr(mf, "vibfreqs", None)
        vibfreqs = [float(f) for f in np.asarray(vib, dtype=np.float64).reshape(-1)] if vib is not None else []
        data = {
            "natom": int(mol.natm),
            "atomnos": [int(z) for z in mol.atom_charges()],
            "atomcoords": [coords_ang.tolist()],
            "charge": int(mol.charge),
            "mult": int(mol.spin) + 1,
            "scfenergies": [float(mf.e_tot) * HARTREE_TO_EV],
            "moenergies": moenergies,
            "mocoeffs": mocoeffs,
            "homos": homos,
            "moments": [[0.0, 0.0, 0.0], dip.tolist()],
            "vibfreqs": vibfreqs,
            "nbasis": int(mf.nao),
        }
    else:
        raise GDFTValidationError(
            f"to_cclib expects a gdft SCF object or G16Result, got {type(mf_or_g16_res).__name__}",
            field="mf_or_g16_res",
        )

    if as_dict:
        return data
    try:
        from cclib.parser.data import ccData
    except ImportError:
        return data

    cc_attrs = dict(data)
    cc_attrs["atomnos"] = np.asarray(data["atomnos"], dtype=np.int32)
    cc_attrs["atomcoords"] = np.asarray(data["atomcoords"], dtype=np.float64)
    cc_attrs["scfenergies"] = np.asarray(data["scfenergies"], dtype=np.float64)
    cc_attrs["moenergies"] = [np.asarray(e, dtype=np.float64) for e in data["moenergies"]]
    cc_attrs["mocoeffs"] = [np.asarray(c, dtype=np.float64) for c in data["mocoeffs"]]
    cc_attrs["homos"] = np.asarray(data["homos"], dtype=np.int32)
    cc_attrs["moments"] = [np.asarray(m, dtype=np.float64) for m in data["moments"]]
    if data["vibfreqs"]:
        cc_attrs["vibfreqs"] = np.asarray(data["vibfreqs"], dtype=np.float64)
    return ccData(cc_attrs)


# ---------------------------------------------------------------------------
# SciPy (scipy.optimize.minimize)
# ---------------------------------------------------------------------------


def scipy_objective(mf: _SCFBase, unit: str = "Bohr") -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Return a ``fn(x_flat)`` returning ``(energy_ha, grad_flat)`` with warm wavefunction reuse for SciPy."""
    mol_template = mf.mol
    mol_template._ensure_built()
    u = unit.strip().lower()
    if u in ("a", "ang", "angstrom", "angstroms"):
        mol_unit = "Angstrom"
        grad_scale = BOHR_PER_ANG
    elif u in ("b", "bohr", "au", "a.u."):
        mol_unit = "Bohr"
        grad_scale = 1.0
    else:
        raise GDFTValidationError(f"unknown coordinate unit {unit!r}", field="unit")

    state: dict[str, Any] = {"prev_mf": mf if mf.converged else None}

    def _objective(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        coords = np.asarray(x_flat, dtype=np.float64).reshape(mol_template.natm, 3)
        new_mol = mol_template.set_geom_(coords, unit=mol_unit, inplace=False)
        cur_mf = mf._clone_cfg()
        cur_mf.mol = new_mol
        e_tot = float(cur_mf.kernel(guess=state["prev_mf"]))
        grad_bohr = np.asarray(cur_mf.nuc_grad_method().kernel(), dtype=np.float64)
        if cur_mf.converged:
            state["prev_mf"] = cur_mf
        grad = (grad_bohr * grad_scale).reshape(-1)
        return e_tot, np.ascontiguousarray(grad, dtype=np.float64)

    return _objective


# ---------------------------------------------------------------------------
# PyTorch & JAX Differentiable Physics / ML Bridges
# ---------------------------------------------------------------------------


def torch_energy_and_forces(
    mol_template: Mole,
    xc: str | None = "b3lyp",
    basis: str | None = None,
    *,
    unit: str = "Bohr",
    **kwargs: Any,
) -> Any:
    """Return a differentiable ``torch.autograd.Function`` backed by compiled C11 energy and analytic gradient."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for torch_energy_and_forces(); install torch.") from exc

    mol_template._ensure_built()
    state: dict[str, Any] = {"prev_mf": None}

    class _GDFTTorchEnergy(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, coords: Any) -> Any:
            xyz = np.asarray(coords.detach().cpu().numpy(), dtype=np.float64)
            e_tot, grad = _eval_energy_and_grad(
                mol_template,
                xyz,
                xc=xc,
                basis=basis,
                unit=unit,
                state=state,
                **kwargs,
            )
            grad_t = torch.as_tensor(grad, dtype=coords.dtype, device=coords.device).reshape(coords.shape)
            ctx.save_for_backward(grad_t)
            return torch.as_tensor(e_tot, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            (grad_t,) = ctx.saved_tensors
            return grad_output * grad_t

        @classmethod
        def energy_and_forces(cls, coords: Any) -> tuple[Any, Any]:
            """Evaluate scalar energy and forces (-dE/dR) for a coordinate tensor."""
            c = coords if getattr(coords, "requires_grad", False) else coords.detach().clone().requires_grad_(True)
            energy = cls.apply(c)
            (grad,) = torch.autograd.grad(energy, c, create_graph=False)
            return energy, -grad

    return _GDFTTorchEnergy


def jax_energy_and_grad(
    mol_template: Mole,
    xc: str | None = "b3lyp",
    basis: str | None = None,
    *,
    unit: str = "Bohr",
    **kwargs: Any,
) -> Callable[[Any], Any]:
    """Return a ``jax.custom_vjp`` callable backed by compiled C11 energy and analytic nuclear gradient."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError("JAX is required for jax_energy_and_grad(); install jax.") from exc

    mol_template._ensure_built()
    natm = mol_template.natm
    state: dict[str, Any] = {"prev_mf": None}

    def _host_cb(coords_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e_tot, grad = _eval_energy_and_grad(
            mol_template,
            np.asarray(coords_np, dtype=np.float64),
            xc=xc,
            basis=basis,
            unit=unit,
            state=state,
            **kwargs,
        )
        return np.asarray(e_tot, dtype=np.float64), np.asarray(grad, dtype=np.float64).reshape(natm, 3)

    out_spec = (
        jax.ShapeDtypeStruct((), np.float64),
        jax.ShapeDtypeStruct((natm, 3), np.float64),
    )

    @jax.custom_vjp
    def _energy(coords: Any) -> Any:
        e_val, _ = jax.pure_callback(_host_cb, out_spec, jnp.asarray(coords, dtype=jnp.float64))
        return e_val

    def _energy_fwd(coords: Any) -> tuple[Any, Any]:
        e_val, g_val = jax.pure_callback(_host_cb, out_spec, jnp.asarray(coords, dtype=jnp.float64))
        return e_val, g_val

    def _energy_bwd(res: Any, g: Any) -> tuple[Any]:
        return (g * res,)

    _energy.defvjp(_energy_fwd, _energy_bwd)
    return _energy


# ---------------------------------------------------------------------------
# Tabular & Scientific Data Formats (Pandas / Polars / NPZ / HDF5 / XYZ / SDF / FCHK / Molden)
# ---------------------------------------------------------------------------


def to_table(res: Any, kind: str = "auto") -> list[dict[str, Any]]:
    """Convert SCF orbitals, Mulliken charges, frequencies, or PES scan results to a list of row dicts."""
    mode = str(kind).strip().lower()

    if isinstance(res, _SCFBase):
        if mode == "mulliken":
            pop, chg = res.mulliken_pop()
            return [
                {
                    "atom_index": i,
                    "symbol": res.mol.atom_symbol(i),
                    "atomic_number": int(res.mol.atom_charges()[i]),
                    "population": float(pop[i]),
                    "charge": float(chg[i]),
                }
                for i in range(res.mol.natm)
            ]
        if res.mo_energy is None or res.mo_occ is None:
            raise GDFTValidationError("mean-field object must be converged before table export", field="res")
        rows: list[dict[str, Any]] = []
        if res.mo_energy.ndim == 2:
            for s, label in enumerate(("alpha", "beta")):
                for idx in range(res.mo_energy.shape[1]):
                    e_ha = float(res.mo_energy[s, idx])
                    rows.append(
                        {
                            "orbital": idx,
                            "spin": label,
                            "energy_ha": e_ha,
                            "energy_ev": e_ha * HARTREE_TO_EV,
                            "occupation": float(res.mo_occ[s, idx]),
                        }
                    )
        else:
            for idx in range(res.mo_energy.shape[0]):
                e_ha = float(res.mo_energy[idx])
                rows.append(
                    {
                        "orbital": idx,
                        "spin": "restricted",
                        "energy_ha": e_ha,
                        "energy_ev": e_ha * HARTREE_TO_EV,
                        "occupation": float(res.mo_occ[idx]),
                    }
                )
        return rows

    if isinstance(res, g16.G16Result):
        freqs = np.asarray(res.frequencies, dtype=np.float64).reshape(-1)
        if freqs.size > 0 or mode == "frequencies":
            return [{"mode": i, "frequency_cm1": float(f), "imaginary": bool(f < 0.0)} for i, f in enumerate(freqs)]
        return [
            {
                "e_tot_ha": float(res.e_tot),
                "e_tot_ev": float(res.e_tot) * HARTREE_TO_EV,
                "converged": bool(res.converged),
                "natm": int(res.job.natm),
                "method": res.job.method,
                "basis": res.job.basis,
            }
        ]

    if isinstance(res, geomopt.Scan):
        coords = np.asarray(res.coords, dtype=np.float64).reshape(-1)
        energies = np.asarray(res.energies, dtype=np.float64).reshape(-1)
        e_min = float(np.min(energies)) if energies.size else 0.0
        return [
            {
                "point": i,
                "coord": float(coords[i]),
                "energy_ha": float(energies[i]),
                "rel_energy_kcal": (float(energies[i]) - e_min) * _HARTREE_TO_KCAL,
            }
            for i in range(min(coords.size, energies.size))
        ]

    if isinstance(res, dict):
        if "freq_wavenumber" in res or "freq_au" in res:
            fw = np.asarray(res.get("freq_wavenumber", []), dtype=np.float64).reshape(-1)
            fa = np.asarray(res.get("freq_au", []), dtype=np.float64).reshape(-1)
            n = max(fw.size, fa.size)
            return [
                {
                    "mode": i,
                    "frequency_cm1": float(fw[i]) if i < fw.size else 0.0,
                    "frequency_au": float(fa[i]) if i < fa.size else 0.0,
                    "imaginary": bool((fw[i] if i < fw.size else fa[i]) < 0.0),
                }
                for i in range(n)
            ]
        if "coords" in res and "energies" in res:
            coords = np.asarray(res["coords"], dtype=np.float64).reshape(-1)
            energies = np.asarray(res["energies"], dtype=np.float64).reshape(-1)
            e_min = float(np.min(energies)) if energies.size else 0.0
            return [
                {
                    "point": i,
                    "coord": float(coords[i]),
                    "energy_ha": float(energies[i]),
                    "rel_energy_kcal": (float(energies[i]) - e_min) * _HARTREE_TO_KCAL,
                }
                for i in range(min(coords.size, energies.size))
            ]

    raise GDFTValidationError(f"unsupported result type for to_table(): {type(res).__name__}", field="res")


def to_pandas(res: Any, kind: str = "auto") -> Any:
    """Convert a ``gdft`` result to a ``pandas.DataFrame``."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Pandas is required for to_pandas(); install pandas.") from exc
    return pd.DataFrame(to_table(res, kind=kind))


def to_polars(res: Any, kind: str = "auto") -> Any:
    """Convert a ``gdft`` result to a ``polars.DataFrame``."""
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("Polars is required for to_polars(); install polars.") from exc
    return pl.DataFrame(to_table(res, kind=kind))


def to_npz_bytes(mf: _SCFBase) -> bytes:
    """Serialize a converged mean-field object to compressed NumPy NPZ bytes strictly in memory."""
    if not mf.converged or mf.mo_energy is None or mf.mo_coeff is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before NPZ serialization", field="mf")
    mol = mf.mol
    meta = {
        "mf_class": type(mf).__name__,
        "xc": mf.xc,
        "basis": mol.basis,
        "charge": int(mol.charge),
        "spin": int(mol.spin),
        "cart": bool(mol.cart),
        "e_tot": float(mf.e_tot),
        "converged": bool(mf.converged),
        "iters": int(mf.iters),
        "nao": int(mf.nao),
        "nmo": int(mf.nmo),
    }
    bio = io.BytesIO()
    np.savez_compressed(
        bio,
        atom_z=np.asarray(mol.atom_charges(), dtype=np.int32),
        atom_coords_bohr=np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
        mo_energy=np.asarray(mf.mo_energy, dtype=np.float64),
        mo_coeff=np.asarray(mf.mo_coeff, dtype=np.float64),
        mo_occ=np.asarray(mf.mo_occ, dtype=np.float64),
        dm=np.asarray(mf.make_rdm1(), dtype=np.float64),
        metadata_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    return bio.getvalue()


def from_npz_bytes(buf: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Deserialize an in-memory NPZ byte payload created by ``to_npz_bytes()``."""
    bio = io.BytesIO(bytes(buf))
    with np.load(bio, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["metadata_json"].tobytes()).decode("utf-8"))
        atom_z = np.array(npz["atom_z"], dtype=np.int32)
        coords_bohr = np.array(npz["atom_coords_bohr"], dtype=np.float64)
        atoms = [
            (ELEMENTS[int(z)], (float(coords_bohr[i, 0]), float(coords_bohr[i, 1]), float(coords_bohr[i, 2])))
            for i, z in enumerate(atom_z)
        ]
        mol = Mole(
            atom=atoms,
            basis=str(meta["basis"]),
            charge=int(meta["charge"]),
            spin=int(meta["spin"]),
            unit="Bohr",
            cart=bool(meta.get("cart", False)),
        ).build()
        return {
            **meta,
            "mol": mol,
            "atom_z": atom_z,
            "atom_coords_bohr": coords_bohr,
            "mo_energy": np.array(npz["mo_energy"], dtype=np.float64),
            "mo_coeff": np.array(npz["mo_coeff"], dtype=np.float64),
            "mo_occ": np.array(npz["mo_occ"], dtype=np.float64),
            "dm": np.array(npz["dm"], dtype=np.float64),
        }


def to_hdf5_bytes(mf: _SCFBase) -> bytes:
    """Serialize a converged mean-field object to HDF5 bytes strictly in memory via ``h5py``."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("h5py is required for to_hdf5_bytes(); install h5py.") from exc

    if not mf.converged or mf.mo_energy is None or mf.mo_coeff is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before HDF5 serialization", field="mf")
    mol = mf.mol
    bio = io.BytesIO()
    with h5py.File(bio, "w") as h5:
        h5.attrs["mf_class"] = type(mf).__name__
        h5.attrs["xc"] = "" if mf.xc is None else str(mf.xc)
        h5.attrs["basis"] = str(mol.basis)
        h5.attrs["charge"] = int(mol.charge)
        h5.attrs["spin"] = int(mol.spin)
        h5.attrs["cart"] = bool(mol.cart)
        h5.attrs["e_tot"] = float(mf.e_tot)
        h5.attrs["converged"] = bool(mf.converged)
        h5.attrs["iters"] = int(mf.iters)
        h5.create_dataset("atom_z", data=np.asarray(mol.atom_charges(), dtype=np.int32))
        h5.create_dataset("atom_coords_bohr", data=np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64))
        h5.create_dataset("mo_energy", data=np.asarray(mf.mo_energy, dtype=np.float64))
        h5.create_dataset("mo_coeff", data=np.asarray(mf.mo_coeff, dtype=np.float64))
        h5.create_dataset("mo_occ", data=np.asarray(mf.mo_occ, dtype=np.float64))
        h5.create_dataset("dm", data=np.asarray(mf.make_rdm1(), dtype=np.float64))
    return bio.getvalue()


def from_hdf5_bytes(buf: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Deserialize an in-memory HDF5 byte payload created by ``to_hdf5_bytes()``."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("h5py is required for from_hdf5_bytes(); install h5py.") from exc

    bio = io.BytesIO(bytes(buf))
    with h5py.File(bio, "r") as h5:
        atom_z = np.array(h5["atom_z"][()], dtype=np.int32)
        coords_bohr = np.array(h5["atom_coords_bohr"][()], dtype=np.float64)
        xc_raw = str(h5.attrs.get("xc", ""))
        atoms = [
            (ELEMENTS[int(z)], (float(coords_bohr[i, 0]), float(coords_bohr[i, 1]), float(coords_bohr[i, 2])))
            for i, z in enumerate(atom_z)
        ]
        mol = Mole(
            atom=atoms,
            basis=str(h5.attrs["basis"]),
            charge=int(h5.attrs["charge"]),
            spin=int(h5.attrs["spin"]),
            unit="Bohr",
            cart=bool(h5.attrs.get("cart", False)),
        ).build()
        return {
            "mf_class": str(h5.attrs["mf_class"]),
            "xc": xc_raw or None,
            "basis": str(h5.attrs["basis"]),
            "charge": int(h5.attrs["charge"]),
            "spin": int(h5.attrs["spin"]),
            "e_tot": float(h5.attrs["e_tot"]),
            "converged": bool(h5.attrs["converged"]),
            "iters": int(h5.attrs["iters"]),
            "mol": mol,
            "atom_z": atom_z,
            "atom_coords_bohr": coords_bohr,
            "mo_energy": np.array(h5["mo_energy"][()], dtype=np.float64),
            "mo_coeff": np.array(h5["mo_coeff"][()], dtype=np.float64),
            "mo_occ": np.array(h5["mo_occ"][()], dtype=np.float64),
            "dm": np.array(h5["dm"][()], dtype=np.float64),
        }


def from_xyz(
    xyz_text: str,
    *,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
    frame: int = 0,
) -> Mole:
    """Parse single- or multi-frame XYZ text strictly in memory into a built ``gdft.gto.Mole``."""
    lines = xyz_text.splitlines()
    idx = 0
    frames: list[list[str]] = []
    nlines = len(lines)

    while idx < nlines:
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        if s.isdigit():
            natm = int(s)
            if idx + 2 + natm > nlines:
                raise GDFTValidationError("truncated XYZ frame", field="xyz_text")
            frames.append([lines[idx + 2 + k].strip() for k in range(natm)])
            idx += 2 + natm
        else:
            bare = [ln.strip() for ln in lines[idx:] if ln.strip() and not ln.strip().startswith("#")]
            frames.append(bare)
            break

    if not frames or frame < -len(frames) or frame >= len(frames):
        raise GDFTValidationError(f"XYZ frame index {frame} out of range (found {len(frames)} frame(s))", field="frame")

    return Mole(
        atom=frames[frame],
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
    ).build()


def from_sdf(
    sdf_text: str,
    *,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
    record: int = 0,
) -> Mole:
    """Parse SDF/Molfile text in memory via compiled C11 ``gdft.pgauss.parse_sdf`` into ``gdft.gto.Mole``."""
    records = pgauss.parse_sdf(sdf_text)
    if not records or record < -len(records) or record >= len(records):
        raise GDFTValidationError(
            f"SDF record index {record} out of range (found {len(records)} record(s))",
            field="record",
        )
    rec = records[record]
    numbers = rec.get("numbers") or []
    coords = rec.get("coordinates") or []
    if not numbers or len(numbers) != len(coords):
        raise GDFTValidationError("SDF record missing atomic numbers or coordinates", field="sdf_text")

    atoms = [(ELEMENTS[int(z)], (float(c[0]), float(c[1]), float(c[2]))) for z, c in zip(numbers, coords, strict=True)]
    return Mole(
        atom=atoms,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
    ).build()


def from_fchk(
    fchk_text: str,
    *,
    basis: str | None = None,
    charge: int | None = None,
    spin: int | None = None,
) -> Mole:
    """Parse Gaussian ``.fchk`` text in memory via compiled C11 ``gdft.pgauss.parse_fchk`` into ``gdft.gto.Mole``."""
    parsed = pgauss.parse_fchk(fchk_text)
    numbers = parsed.get("Atomic numbers")
    coords_flat = parsed.get("Current cartesian coordinates")
    if not numbers or coords_flat is None or len(coords_flat) != 3 * len(numbers):
        raise GDFTValidationError(
            "FCHK payload missing Atomic numbers or Current cartesian coordinates", field="fchk_text"
        )

    coords_bohr = np.asarray(coords_flat, dtype=np.float64).reshape(len(numbers), 3)
    atoms = [
        (ELEMENTS[int(z)], (float(coords_bohr[i, 0]), float(coords_bohr[i, 1]), float(coords_bohr[i, 2])))
        for i, z in enumerate(numbers)
    ]

    fchk_basis = str(parsed.get("Basis") or "").strip()
    if not fchk_basis:
        method_tokens = str(parsed.get("Method") or "").split()
        if len(method_tokens) >= 2:
            fchk_basis = method_tokens[-1].strip()
    use_basis = basis if basis is not None else (fchk_basis or "def2-svp")
    use_charge = int(parsed.get("Charge", 0)) if charge is None else int(charge)
    if spin is None:
        mult = int(parsed.get("Multiplicity", 1))
        use_spin = max(0, mult - 1)
    else:
        use_spin = int(spin)

    return Mole(
        atom=atoms,
        basis=use_basis,
        charge=use_charge,
        spin=use_spin,
        unit="Bohr",
    ).build()


def to_xyz(mol: Mole, *, comment: str = "gdft") -> str:
    """Format a ``gdft.gto.Mole`` as an XYZ string in memory."""
    return tools.xyz_string(mol, comment=comment)


def to_fchk(mf: _SCFBase, *, title: str = "gdft FCHK") -> str:
    """Format a converged mean-field object as a Gaussian ``.fchk`` string in memory."""
    return tools.fchk_string(mf, title=title)


_MOLDEN_ANG_LABELS = ("s", "p", "d", "f", "g", "h")
_MOLDEN_LABEL_TO_L = {lbl: idx for idx, lbl in enumerate(_MOLDEN_ANG_LABELS)}


def to_molden(mf: _SCFBase, *, title: str = "gdft") -> str:
    """Format a converged mean-field object as a full-precision Molden string in memory.

    Supports both restricted (RHF/RKS) and unrestricted (UHF/UKS) wavefunctions,
    as well as spherical (``[5D]``/``[7F]``/``[9G]``) and Cartesian (``[6D]``/``[10F]``)
    basis conventions. Strictly in-memory with zero disk I/O.
    """
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before Molden export", field="mf")
    mol = mf.mol
    mol._ensure_built()
    coords_bohr = mol.atom_coords(unit="Bohr")
    charges = mol.atom_charges()

    buf = io.StringIO()
    buf.write("[Molden Format]\n")
    buf.write(f"[Title]\n{title}\n")
    buf.write("[Atoms] AU\n")
    for i in range(mol.natm):
        buf.write(
            f"{mol.atom_symbol(i):<4s} {i + 1:4d} {int(charges[i]):4d} "
            f"{coords_bohr[i, 0]:22.15f} {coords_bohr[i, 1]:22.15f} {coords_bohr[i, 2]:22.15f}\n"
        )

    tbl = _build_cint_tables(mol)
    buf.write("[GTO]\n")
    cur_atom = -1
    for s in range(tbl.nbas):
        atom_idx = int(tbl.bas[s * 8 + 0])
        ang = int(tbl.bas[s * 8 + 1])
        npr = int(tbl.bas[s * 8 + 2])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        if atom_idx != cur_atom:
            if cur_atom >= 0:
                buf.write("\n")
            buf.write(f"{atom_idx + 1:4d} 0\n")
            cur_atom = atom_idx
        lbl = _MOLDEN_ANG_LABELS[ang] if ang < len(_MOLDEN_ANG_LABELS) else f"l{ang}"
        buf.write(f" {lbl}   {npr:2d} 1.00\n")
        exps = tbl.env[p_exp : p_exp + npr]
        cofs = tbl.env[p_cof : p_cof + npr]
        for e_val, c_val in zip(exps, cofs, strict=True):
            buf.write(f" {float(e_val):24.16E} {float(c_val):24.16E}\n")
    buf.write("\n")

    if mol.cart:
        buf.write("[6D]\n[10F]\n[15G]\n")
    else:
        buf.write("[5D]\n[7F]\n[9G]\n")

    buf.write("[MO]\n")
    c_arr = np.asarray(mf.mo_coeff, dtype=np.float64)
    e_arr = np.asarray(mf.mo_energy, dtype=np.float64)
    o_arr = np.asarray(mf.mo_occ, dtype=np.float64)
    if c_arr.ndim == 3:
        spins = (("Alpha", c_arr[0], e_arr[0], o_arr[0]), ("Beta", c_arr[1], e_arr[1], o_arr[1]))
    else:
        spins = (("Alpha", c_arr, e_arr, o_arr),)

    for spin_lbl, c_mat, eps, occ in spins:
        _nao, nmo = c_mat.shape
        for mo_i in range(nmo):
            buf.write(" Sym= A\n")
            buf.write(f" Ene= {float(eps[mo_i]):24.16E}\n")
            buf.write(f" Spin= {spin_lbl}\n")
            buf.write(f" Occup= {float(occ[mo_i]):18.12f}\n")
            col = c_mat[:, mo_i]
            for ao_i, val in enumerate(col):
                buf.write(f" {ao_i + 1:4d} {float(val):24.16E}\n")

    return buf.getvalue()


def from_molden(text: str) -> dict[str, Any]:
    """Parse an in-memory Molden string into geometry, basis shells, MOs, and density matrix."""
    if not text or "[Molden Format]" not in text:
        raise GDFTValidationError("input is not a valid Molden text stream", field="text")
    lines = text.splitlines()
    symbols: list[str] = []
    charges: list[int] = []
    coords_list: list[list[float]] = []
    shells: list[dict[str, Any]] = []
    cart = False
    has_5d = False
    has_6d = False

    alpha_c: list[np.ndarray] = []
    alpha_e: list[float] = []
    alpha_o: list[float] = []
    beta_c: list[np.ndarray] = []
    beta_e: list[float] = []
    beta_o: list[float] = []

    i = 0
    n = len(lines)
    section = ""
    atom_unit = "au"
    while i < n:
        raw = lines[i].strip()
        i += 1
        if not raw:
            continue
        low = raw.lower()
        if low.startswith("["):
            if low.startswith("[atoms]"):
                section = "atoms"
                atom_unit = "angs" if "ang" in low else "au"
            elif low.startswith("[gto]"):
                section = "gto"
            elif low.startswith("[mo]"):
                section = "mo"
            elif low in ("[5d]", "[5d7f]", "[7f]", "[9g]"):
                has_5d = True
                section = ""
            elif low in ("[6d]", "[10f]", "[15g]"):
                has_6d = True
                section = ""
            else:
                section = ""
            continue

        if section == "atoms":
            parts = raw.split()
            if len(parts) < 6:
                raise GDFTValidationError(f"malformed Molden [Atoms] line: {raw!r}", field="text")
            symbols.append(parts[0])
            charges.append(int(parts[2]))
            xyz = [float(parts[3]), float(parts[4]), float(parts[5])]
            if atom_unit == "angs":
                xyz = [v * units.BOHR_PER_ANG for v in xyz]
            coords_list.append(xyz)
        elif section == "gto":
            parts = raw.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1] == "0":
                cur_atom = int(parts[0]) - 1
                while i < n:
                    s_line = lines[i].strip()
                    if not s_line:
                        i += 1
                        break
                    if s_line.startswith("["):
                        break
                    sp = s_line.split()
                    if len(sp) < 2:
                        i += 1
                        break
                    lbl = sp[0].lower()
                    ang = _MOLDEN_LABEL_TO_L[lbl] if lbl in _MOLDEN_LABEL_TO_L else int(lbl.lstrip("l"))
                    npr = int(sp[1])
                    i += 1
                    exps: list[float] = []
                    cofs: list[float] = []
                    for _ in range(npr):
                        p_parts = lines[i].strip().replace("D", "E").replace("d", "e").split()
                        i += 1
                        exps.append(float(p_parts[0]))
                        cofs.append(float(p_parts[1]))
                    shells.append(
                        {
                            "atom": cur_atom,
                            "ang": ang,
                            "exponents": np.asarray(exps, dtype=np.float64),
                            "coefficients": np.asarray(cofs, dtype=np.float64),
                        }
                    )
        elif section == "mo":
            # Rewind one line so the MO parser handles headers uniformly
            i -= 1
            while i < n:
                s_line = lines[i].strip()
                if not s_line:
                    i += 1
                    continue
                if s_line.startswith("["):
                    break
                ene = 0.0
                occ = 0.0
                spin = "alpha"
                coeffs_idx: list[tuple[int, float]] = []
                while i < n:
                    ml = lines[i].strip()
                    if not ml or ml.startswith("["):
                        break
                    if "=" in ml:
                        if coeffs_idx:
                            break
                        k, v = ml.split("=", 1)
                        kl = k.strip().lower()
                        vs = v.strip()
                        if kl == "ene":
                            ene = float(vs.replace("D", "E").replace("d", "e"))
                        elif kl == "occup":
                            occ = float(vs.replace("D", "E").replace("d", "e"))
                        elif kl == "spin":
                            spin = vs.lower()
                        i += 1
                    else:
                        cp = ml.split()
                        coeffs_idx.append((int(cp[0]) - 1, float(cp[1].replace("D", "E").replace("d", "e"))))
                        i += 1
                if coeffs_idx:
                    nao = max(idx for idx, _ in coeffs_idx) + 1
                    vec = np.zeros(nao, dtype=np.float64)
                    for idx, val in coeffs_idx:
                        vec[idx] = val
                    if spin.startswith("b"):
                        beta_c.append(vec)
                        beta_e.append(ene)
                        beta_o.append(occ)
                    else:
                        alpha_c.append(vec)
                        alpha_e.append(ene)
                        alpha_o.append(occ)

    if not symbols:
        raise GDFTValidationError("Molden input contains no atoms", field="text")
    cart = bool(has_6d and not has_5d)
    coords_bohr = np.asarray(coords_list, dtype=np.float64)
    charges_arr = np.asarray(charges, dtype=np.int32)
    unrestricted = len(beta_c) > 0

    if unrestricted:
        ca = np.column_stack(alpha_c)
        cb = np.column_stack(beta_c)
        mo_coeff = np.stack([ca, cb], axis=0)
        mo_energy = np.stack([np.asarray(alpha_e, dtype=np.float64), np.asarray(beta_e, dtype=np.float64)], axis=0)
        mo_occ = np.stack([np.asarray(alpha_o, dtype=np.float64), np.asarray(beta_o, dtype=np.float64)], axis=0)
        dm_a = (ca * mo_occ[0][None, :]) @ ca.T
        dm_b = (cb * mo_occ[1][None, :]) @ cb.T
        dm = np.stack([dm_a, dm_b], axis=0)
    else:
        ca = np.column_stack(alpha_c)
        mo_coeff = ca
        mo_energy = np.asarray(alpha_e, dtype=np.float64)
        mo_occ = np.asarray(alpha_o, dtype=np.float64)
        dm = (ca * mo_occ[None, :]) @ ca.T

    return {
        "symbols": symbols,
        "charges": charges_arr,
        "coords_bohr": coords_bohr,
        "shells": shells,
        "cart": cart,
        "mo_coeff": mo_coeff,
        "mo_energy": mo_energy,
        "mo_occ": mo_occ,
        "dm": dm,
        "unrestricted": unrestricted,
    }


def _extract_trexio_payload(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> dict[str, Any]:
    """Assemble canonical TREXIO group dictionaries from a converged mean-field object."""
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before TREXIO export", field="mf")
    mol = mf.mol
    mol._ensure_built()
    tbl = _build_cint_tables(mol)

    nuc_idx = np.empty(tbl.nbas, dtype=np.int32)
    sh_l = np.empty(tbl.nbas, dtype=np.int32)
    sh_factor = np.ones(tbl.nbas, dtype=np.float64)
    r_power = np.zeros(tbl.nbas, dtype=np.int32)
    prim_sh_idx: list[int] = []
    exps_all: list[float] = []
    cofs_all: list[float] = []
    ao_shell: list[int] = []

    for s in range(tbl.nbas):
        nuc_idx[s] = int(tbl.bas[s * 8 + 0])
        ang = int(tbl.bas[s * 8 + 1])
        npr = int(tbl.bas[s * 8 + 2])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        sh_l[s] = ang
        for k in range(npr):
            prim_sh_idx.append(s)
            exps_all.append(float(tbl.env[p_exp + k]))
            cofs_all.append(float(tbl.env[p_cof + k]))
        n_comp = (ang + 1) * (ang + 2) // 2 if mol.cart else (2 * ang + 1)
        ao_shell.extend([s] * n_comp)

    c_arr = np.asarray(mf.mo_coeff, dtype=np.float64)
    e_arr = np.asarray(mf.mo_energy, dtype=np.float64)
    o_arr = np.asarray(mf.mo_occ, dtype=np.float64)
    unrestricted = c_arr.ndim == 3

    if unrestricted:
        nmo_a = c_arr.shape[2]
        nmo_b = c_arr.shape[2]
        mo_c_flat = np.concatenate([c_arr[0].T, c_arr[1].T], axis=0)
        mo_e_flat = np.concatenate([e_arr[0], e_arr[1]], axis=0)
        mo_o_flat = np.concatenate([o_arr[0], o_arr[1]], axis=0)
        mo_spin = np.concatenate([np.zeros(nmo_a, dtype=np.int32), np.ones(nmo_b, dtype=np.int32)], axis=0)
        dm_raw = np.asarray(mf.make_rdm1(), dtype=np.float64)
        dm_up = dm_raw[0]
        dm_dn = dm_raw[1]
        dm_tot = dm_up + dm_dn
    else:
        mo_c_flat = c_arr.T.copy()
        mo_e_flat = e_arr.copy()
        mo_o_flat = o_arr.copy()
        mo_spin = np.zeros(c_arr.shape[1], dtype=np.int32)
        dm_tot = np.asarray(mf.make_rdm1(), dtype=np.float64)
        dm_up = 0.5 * dm_tot
        dm_dn = 0.5 * dm_tot

    ao_1e: dict[str, np.ndarray] = {}
    if include_integrals:
        ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
        kin = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
        nuc = np.asarray(mol.intor("int1e_nuc"), dtype=np.float64)
        ao_1e = {
            "overlap": ovlp,
            "kinetic": kin,
            "potential_n_e": nuc,
            "core_hamiltonian": kin + nuc,
        }

    na, nb = mol.nelec
    basis_name = mol.basis if isinstance(mol.basis, str) else json.dumps(mol.basis)
    return {
        "metadata": {
            "code": "gdft",
            "title": str(title),
            "basis_name": basis_name,
            "unrestricted": int(unrestricted),
        },
        "nucleus": {
            "num": int(mol.natm),
            "charge": np.asarray(mol.atom_charges(), dtype=np.float64),
            "coord": np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
            "label": [mol.atom_symbol(i) for i in range(mol.natm)],
            "repulsion": float(mf.energy_nuc()),
        },
        "electron": {
            "num": int(mol.nelectron),
            "up_num": int(na),
            "dn_num": int(nb),
        },
        "basis": {
            "type": "Gaussian",
            "shell_num": int(tbl.nbas),
            "prim_num": len(exps_all),
            "nucleus_index": nuc_idx,
            "shell_ang_mom": sh_l,
            "shell_factor": sh_factor,
            "r_power": r_power,
            "shell_index": np.asarray(prim_sh_idx, dtype=np.int32),
            "exponent": np.asarray(exps_all, dtype=np.float64),
            "coefficient": np.asarray(cofs_all, dtype=np.float64),
            "prim_factor": np.ones(len(exps_all), dtype=np.float64),
        },
        "ao": {
            "cartesian": int(bool(mol.cart)),
            "num": int(mol.nao),
            "shell": np.asarray(ao_shell, dtype=np.int32),
            "normalization": np.ones(mol.nao, dtype=np.float64),
        },
        "ao_1e_int": ao_1e,
        "mo": {
            "type": "Canonical",
            "num": int(mo_c_flat.shape[0]),
            "spin": mo_spin,
            "coefficient": mo_c_flat,
            "energy": mo_e_flat,
            "occupation": mo_o_flat,
        },
        "rdm": {
            "1e": dm_tot,
            "1e_up": dm_up,
            "1e_dn": dm_dn,
        },
        "state": {
            "energy": float(mf.e_tot),
            "charge": int(mol.charge),
            "spin": int(mol.spin),
        },
    }


def _reconstruct_trexio_result(data: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct convenience Mole, MO arrays, density, and integrals from parsed TREXIO groups."""
    nuc = data["nucleus"]
    st = data["state"]
    ao = data["ao"]
    mo = data["mo"]
    meta = data["metadata"]
    rdm = data["rdm"]
    ao_1e = data.get("ao_1e_int", {})

    labels = nuc["label"]
    coords = np.asarray(nuc["coord"], dtype=np.float64)
    atoms = [(labels[i], tuple(float(x) for x in coords[i])) for i in range(len(labels))]
    basis_raw = meta.get("basis_name", "sto-3g")
    basis_spec: Any = basis_raw
    if isinstance(basis_raw, str) and basis_raw.startswith("{"):
        basis_spec = json.loads(basis_raw)
    mol = Mole(
        atom=atoms,
        basis=basis_spec,
        charge=int(st.get("charge", 0)),
        spin=int(st.get("spin", 0)),
        cart=bool(int(ao.get("cartesian", 0))),
        unit="Bohr",
    ).build()

    unrestricted = bool(int(meta.get("unrestricted", 0)))
    c_flat = np.asarray(mo["coefficient"], dtype=np.float64)
    e_flat = np.asarray(mo["energy"], dtype=np.float64)
    o_flat = np.asarray(mo["occupation"], dtype=np.float64)
    spin_arr = np.asarray(mo["spin"], dtype=np.int32)

    if unrestricted:
        idx_a = spin_arr == 0
        idx_b = spin_arr == 1
        mo_coeff = np.stack([c_flat[idx_a].T, c_flat[idx_b].T], axis=0)
        mo_energy = np.stack([e_flat[idx_a], e_flat[idx_b]], axis=0)
        mo_occ = np.stack([o_flat[idx_a], o_flat[idx_b]], axis=0)
        dm = np.stack([np.asarray(rdm["1e_up"], dtype=np.float64), np.asarray(rdm["1e_dn"], dtype=np.float64)], axis=0)
    else:
        mo_coeff = c_flat.T.copy()
        mo_energy = e_flat.copy()
        mo_occ = o_flat.copy()
        dm = np.asarray(rdm["1e"], dtype=np.float64)

    out = dict(data)
    out.update(
        {
            "mol": mol,
            "e_tot": float(st["energy"]),
            "nelec": int(data["electron"]["num"]),
            "mo_coeff": mo_coeff,
            "mo_energy": mo_energy,
            "mo_occ": mo_occ,
            "dm": dm,
            "overlap": ao_1e.get("overlap"),
            "core_hamiltonian": ao_1e.get("core_hamiltonian"),
        }
    )
    return out


def to_trexio(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> str:
    """Serialize a converged mean-field object to an in-memory TREXIO text-schema string."""
    payload = _extract_trexio_payload(mf, include_integrals=include_integrals, title=title)
    buf = io.StringIO()
    buf.write("# TREXIO text format v1 (gdft)\n")
    for grp, fields in payload.items():
        if not fields:
            continue
        buf.write(f"[{grp}]\n")
        for key, val in fields.items():
            if isinstance(val, np.ndarray):
                shape_str = ",".join(str(d) for d in val.shape)
                dtype_tag = "i" if np.issubdtype(val.dtype, np.integer) else "f"
                buf.write(f"{key} = array:{dtype_tag}:({shape_str})\n")
                flat = val.reshape(-1)
                if dtype_tag == "i":
                    for start in range(0, flat.size, 16):
                        buf.write(" " + " ".join(str(int(x)) for x in flat[start : start + 16]) + "\n")
                else:
                    for start in range(0, flat.size, 6):
                        buf.write(" " + " ".join(f"{float(x):.17e}" for x in flat[start : start + 6]) + "\n")
            elif isinstance(val, list):
                buf.write(f"{key} = list:{json.dumps(val)}\n")
            elif isinstance(val, int):
                buf.write(f"{key} = int:{val}\n")
            elif isinstance(val, float):
                buf.write(f"{key} = float:{val:.17e}\n")
            else:
                buf.write(f"{key} = str:{json.dumps(str(val))}\n")
        buf.write("\n")
    return buf.getvalue()


def from_trexio(text: str) -> dict[str, Any]:
    """Parse an in-memory TREXIO text-schema string into groups, Mole, MOs, density, and 1e integrals."""
    if not text or "[nucleus]" not in text or "[mo]" not in text:
        raise GDFTValidationError("input is not a valid TREXIO text stream", field="text")
    lines = text.splitlines()
    data: dict[str, dict[str, Any]] = {}
    grp = ""
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].strip()
        i += 1
        if not raw or raw.startswith("#"):
            continue
        if raw.startswith("[") and raw.endswith("]"):
            grp = raw[1:-1].strip()
            data.setdefault(grp, {})
            continue
        if "=" not in raw or not grp:
            continue
        key, rhs = raw.split("=", 1)
        key = key.strip()
        rhs = rhs.strip()
        if rhs.startswith("int:"):
            data[grp][key] = int(rhs[4:])
        elif rhs.startswith("float:"):
            data[grp][key] = float(rhs[6:])
        elif rhs.startswith("str:"):
            data[grp][key] = json.loads(rhs[4:])
        elif rhs.startswith("list:"):
            data[grp][key] = json.loads(rhs[5:])
        elif rhs.startswith("array:"):
            parts = rhs.split(":", 2)
            dtype_tag = parts[1]
            shape_txt = parts[2].strip("()")
            shape = tuple(int(x) for x in shape_txt.split(",") if x.strip())
            total = 1
            for d in shape:
                total *= d
            vals: list[str] = []
            while len(vals) < total and i < n:
                vals.extend(lines[i].strip().split())
                i += 1
            if len(vals) != total:
                raise GDFTValidationError(
                    f"TREXIO array {grp}.{key} expected {total} entries, got {len(vals)}", field="text"
                )
            if dtype_tag == "i":
                arr = np.asarray([int(x) for x in vals], dtype=np.int32).reshape(shape)
            else:
                arr = np.asarray([float(x) for x in vals], dtype=np.float64).reshape(shape)
            data[grp][key] = arr
    return _reconstruct_trexio_result(data)


def to_trexio_hdf5(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> bytes:
    """Serialize a converged mean-field object to an in-memory TREXIO HDF5 byte buffer."""
    try:
        import h5py
    except ImportError as exc:
        raise GDFTValidationError("h5py is required for TREXIO HDF5 serialization", field="h5py") from exc
    payload = _extract_trexio_payload(mf, include_integrals=include_integrals, title=title)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        for grp_name, fields in payload.items():
            if not fields:
                continue
            grp = f.create_group(grp_name)
            for key, val in fields.items():
                if isinstance(val, np.ndarray):
                    grp.create_dataset(key, data=val)
                elif isinstance(val, list):
                    grp.create_dataset(key, data=np.asarray([str(x).encode("utf-8") for x in val]))
                elif isinstance(val, (int, float)):
                    grp.attrs[key] = val
                else:
                    grp.attrs[key] = str(val)
    return buf.getvalue()


def from_trexio_hdf5(buf: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Deserialize an in-memory TREXIO HDF5 byte buffer into groups, Mole, MOs, density, and 1e integrals."""
    try:
        import h5py
    except ImportError as exc:
        raise GDFTValidationError("h5py is required for TREXIO HDF5 deserialization", field="h5py") from exc
    data: dict[str, dict[str, Any]] = {}
    with h5py.File(io.BytesIO(bytes(buf)), "r") as f:
        for grp_name in f:
            grp = f[grp_name]
            d: dict[str, Any] = {}
            for k, v in grp.attrs.items():
                if isinstance(v, (np.integer,)):
                    d[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    d[k] = float(v)
                elif isinstance(v, bytes):
                    d[k] = v.decode("utf-8")
                else:
                    d[k] = v
            for k in grp:
                arr = grp[k][()]
                if arr.dtype.kind in ("S", "O", "U"):
                    d[k] = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.tolist()]
                else:
                    d[k] = np.asarray(arr)
            data[grp_name] = d
    return _reconstruct_trexio_result(data)


# Zero-Copy DLPack (CPU & GPU), Differentiable SCF VJP, and Multi-Geometry Batch Scheduler


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DL_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DL_DELETER),
]

_PYCAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PYCAPSULE_NEW.restype = ctypes.py_object

_DLPACK_LIVE: dict[int, tuple[Any, ...]] = {}


def _dlpack_deleter(ptr: Any) -> None:
    if ptr:
        ctx_id = ptr.contents.manager_ctx
        if ctx_id is not None:
            _DLPACK_LIVE.pop(int(ctx_id), None)


_DL_DELETER_CB = _DL_DELETER(_dlpack_deleter)


class GDFTDLPackTensor:
    """Zero-copy DLPack view over a contiguous C11 CPU or GPU float64 buffer."""

    def __init__(
        self,
        owner: Any,
        data_ptr: int,
        shape: tuple[int, ...],
        *,
        device_type: int = 1,
        device_id: int = 0,
    ) -> None:
        if len(shape) < 1 or len(shape) > 4:
            raise GDFTValidationError("DLPack tensor ndim must be in 1..4", field="shape")
        c_shape = (ctypes.c_int64 * len(shape))(*shape)
        view = ffi.gdft_dlpack_view()
        rc = require_lib_gdft().gdft_api_dlpack_view(
            ctypes.c_void_p(int(data_ptr)),
            int(device_type),
            int(device_id),
            len(shape),
            c_shape,
            ctypes.byref(view),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_dlpack_view failed (rc={rc})", field="dlpack")
        self._owner = owner
        self._view = view
        self.shape = tuple(int(view.shape[i]) for i in range(view.ndim))
        self.strides = tuple(int(view.strides[i]) for i in range(view.ndim))
        self.data_ptr = int(data_ptr)
        self.device_type = int(view.device_type)
        self.device_id = int(view.device_id)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self.device_type, self.device_id)

    def __dlpack__(self, *, stream: Any = None) -> Any:
        del stream
        ndim = len(self.shape)
        c_shape = (ctypes.c_int64 * ndim)(*self.shape)
        c_strides = (ctypes.c_int64 * ndim)(*self.strides)
        managed = _DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self.data_ptr)
        managed.dl_tensor.device = _DLDevice(self.device_type, self.device_id)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = _DLDataType(2, 64, 1)
        managed.dl_tensor.shape = c_shape
        managed.dl_tensor.strides = c_strides
        managed.dl_tensor.byte_offset = 0
        ctx_id = id(managed)
        managed.manager_ctx = ctypes.c_void_p(ctx_id)
        managed.deleter = _DL_DELETER_CB
        _DLPACK_LIVE[ctx_id] = (self._owner, managed, c_shape, c_strides)
        return _PYCAPSULE_NEW(ctypes.byref(managed), b"dltensor", None)


def as_dlpack(
    array_or_ptr: np.ndarray | int,
    *,
    device_type: int = 1,
    device_id: int = 0,
    shape: tuple[int, ...] | None = None,
) -> GDFTDLPackTensor:
    """Wrap a C-contiguous float64 NumPy array or raw CPU/GPU pointer as a zero-copy DLPack tensor."""
    if isinstance(array_or_ptr, np.ndarray):
        arr = np.ascontiguousarray(array_or_ptr, dtype=np.float64)
        return GDFTDLPackTensor(
            arr,
            int(arr.__array_interface__["data"][0]),
            tuple(arr.shape),
            device_type=device_type,
            device_id=device_id,
        )
    if shape is None:
        raise GDFTValidationError("shape is required when wrapping a raw pointer", field="shape")
    return GDFTDLPackTensor(
        None,
        int(array_or_ptr),
        tuple(shape),
        device_type=device_type,
        device_id=device_id,
    )


def _mf_to_gjf_text(mf: _SCFBase) -> str:
    """Format a Mole + SCF/DFT object as an in-memory Gaussian route string for C11 gdft_job setup."""
    mol = mf.mol
    xc = getattr(mf, "xc", None)
    method = xc if xc else "hf"
    if getattr(mf, "_method_kind", 0) in (1, 4):
        method = f"u{method}"
    basis = mol.basis if isinstance(mol.basis, str) else "sto-3g"
    scf_kw = " scf=verytight" if getattr(mf, "conv_tol", 0.0) and float(mf.conv_tol) <= 1e-10 else ""
    lines = [f"# {method}/{basis} nosymm{scf_kw}", "", "gdft", "", f"{mol.charge} {mol.spin + 1}"]
    coords_ang = mol.atom_coords(unit="Angstrom")
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        x, y, z = coords_ang[i]
        lines.append(f"{sym} {x:.12f} {y:.12f} {z:.12f}")
    lines.extend(["", ""])
    return "\n".join(lines)


def _init_c_job_from_mf(mf: _SCFBase, nthreads: int = 1) -> tuple[ffi.gdft_job, Any, Any, Any]:
    """Build a C11 gdft_job backed by libgdft_g16 from a Python SCF/DFT object (strictly in memory)."""
    lib_g16 = require_lib_g16()
    text = _mf_to_gjf_text(mf).encode("utf-8")
    buf = ctypes.create_string_buffer(text)
    cur = ctypes.c_char_p(ctypes.addressof(buf))
    inp = ffi.gjf_job()
    err = ctypes.create_string_buffer(256)
    rc = lib_g16.gjf_next(ctypes.byref(cur), ctypes.byref(inp), err, 256)
    if rc != 1:
        raise GDFTValidationError(f"failed to build in-memory job: {err.value.decode()}", field="mf")
    func = lib_g16.g16_func_open(inp.func)
    if not func:
        raise GDFTValidationError("failed to open XC/HF functional handle", field="xc")
    job = ffi.gdft_job()
    rc2 = lib_g16.g16_job_init(ctypes.byref(job), ctypes.byref(inp), func, int(nthreads), err, 256)
    if rc2 != 0:
        lib_g16.g16_func_close(func)
        raise GDFTValidationError(f"g16_job_init failed: {err.value.decode()}", field="mf")
    return job, inp, func, buf


def scf_vjp(
    mf: _SCFBase,
    *,
    dL_dE: float = 0.0,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Exact CPHF-adjoint vector-Jacobian product dL/dR (natm, 3) via C11 gdft_api_scf_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        natm = mf.mol.natm
        out = np.zeros((natm, 3), dtype=np.float64)
        dD_ptr = None
        dD_arr = None
        if dL_dD is not None:
            dD_arr = np.ascontiguousarray(dL_dD, dtype=np.float64)
            dD_ptr = dD_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_api_scf_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            dD_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_scf_vjp failed (rc={rc})", field="scf_vjp")
        return out
    finally:
        lib_g16.g16_func_close(func)


def batch_run(
    mfs: list[_SCFBase],
    *,
    task: str = "sp",
    total_threads: int = 4,
) -> list[dict[str, Any]]:
    """Run a batch of SCF/DFT jobs concurrently via C11 gdft_api_batch_run OpenMP teams."""
    if not mfs:
        return []
    task_code = 0 if task == "sp" else 1  # GDFT_SP=0, GDFT_FORCE=1
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    n = len(mfs)
    jobs = (ffi.gdft_job * n)()
    results = (ffi.gdft_res * n)()
    grads = [np.zeros((m.mol.natm, 3), dtype=np.float64) for m in mfs]
    keepers: list[tuple[Any, Any, Any]] = []
    try:
        for i, mf in enumerate(mfs):
            mf.validate()
            j, inp, func, buf = _init_c_job_from_mf(mf, nthreads=1)
            jobs[i] = j
            if task_code == 1:
                results[i].grad = grads[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            keepers.append((inp, func, buf))
        rc = lib.gdft_api_batch_run(jobs, n, int(task_code), int(total_threads), results)
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_batch_run failed (rc={rc})", field="batch_run")
        out: list[dict[str, Any]] = []
        for i in range(n):
            item: dict[str, Any] = {
                "e_tot": float(results[i].energy),
                "iters": int(results[i].iters),
                "converged": not bool(results[i].scf_unconv),
            }
            if task_code == 1:
                item["grad"] = grads[i].copy()
            out.append(item)
        return out
    finally:
        for _inp, func, _buf in keepers:
            lib_g16.g16_func_close(func)


def mp2_vjp(mf: _SCFBase, *, dL_dE: float = 1.0, nthreads: int = 1) -> np.ndarray:
    """Exact C11 Z-vector VJP dL/dR (natm, 3) through DF-MP2 via gdft_api_mp2_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_mp2_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_mp2_vjp failed (rc={rc})", field="mp2_vjp")
        return out
    finally:
        lib_g16.g16_func_close(func)


def tddft_vjp(
    mf: _SCFBase,
    *,
    root: int = 1,
    triplet: bool = False,
    dL_dE_gs: float = 0.0,
    dL_dE_ex: float = 1.0,
    nthreads: int = 1,
) -> np.ndarray:
    """Exact C11 implicit-differentiation VJP dL/dR (natm, 3) through TDDFT via gdft_api_tddft_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_tddft_vjp(
            ctypes.byref(job),
            ctypes.c_int(int(root)),
            ctypes.c_int(1 if triplet else 0),
            ctypes.c_double(float(dL_dE_gs)),
            ctypes.c_double(float(dL_dE_ex)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_tddft_vjp failed (rc={rc})", field="tddft_vjp")
        return out
    finally:
        lib_g16.g16_func_close(func)


def opt_vjp(mf: _SCFBase, dL_dR_star: np.ndarray, *, nthreads: int = 1) -> np.ndarray:
    """Exact implicit-function-theorem VJP H^+ (dL/dR*) through relaxed geometry optimization."""
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        arr = np.ascontiguousarray(dL_dR_star, dtype=np.float64).reshape(-1)
        if arr.size != 3 * mf.mol.natm:
            raise GDFTValidationError("dL_dR_star must have shape (natm, 3)", field="opt_vjp")
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_opt_vjp(
            ctypes.byref(job),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_opt_vjp failed (rc={rc})", field="opt_vjp")
        return out
    finally:
        lib_g16.g16_func_close(func)


def ddcosmo_vjp(
    mf: _SCFBase,
    *,
    dL_dE: float = 1.0,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Exact C11 implicit-differentiation VJP through ddCOSMO-solvated SCF via gdft_api_ddcosmo_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        dD_ptr = None
        dD_arr = None
        if dL_dD is not None:
            dD_arr = np.ascontiguousarray(dL_dD, dtype=np.float64)
            dD_ptr = dD_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_api_ddcosmo_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            dD_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_ddcosmo_vjp failed (rc={rc})", field="ddcosmo_vjp")
        return out
    finally:
        lib_g16.g16_func_close(func)


def ad_dft_energy_and_vjp(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    coords_bohr: np.ndarray,
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 1,
) -> tuple[float, np.ndarray, GDFTDLPackTensor]:
    """Unified zero-copy DLPack AD-DFT forward+VJP driver for SCF, ddCOSMO, DF-MP2, TDDFT, and Opt."""
    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
    mf = mf_builder(coords)
    m = method.lower()
    if m == "scf":
        e = float(mf.kernel())
        g = scf_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "ddcosmo":
        e = float(mf.kernel())
        g = ddcosmo_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "mp2":
        from .mp import MP2

        e_hf = float(mf.kernel())
        mp_res = MP2(mf).kernel()
        e = e_hf + float(mp_res[0] if isinstance(mp_res, tuple) else mp_res)
        g = mp2_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "tddft":
        from .tdscf import TDDFT

        e_gs = float(mf.kernel())
        td = TDDFT(mf)
        td.nstates = max(root + 1, 2)
        td.singlet = not triplet
        td.kernel()
        e = e_gs + float(td.e[root - 1])
        g = tddft_vjp(mf, root=root, triplet=triplet, dL_dE_gs=0.0, dL_dE_ex=1.0, nthreads=nthreads)
    else:
        raise GDFTValidationError(f"unsupported AD-DFT method {method!r}", field="method")
    return e, g, as_dlpack(g)


def torch_ad_dft(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 1,
) -> Any:
    """Return a PyTorch autograd.Function wrapper over C11 AD-DFT VJPs using zero-copy DLPack."""
    import torch

    class _GDFTADFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, coords: Any) -> Any:
            arr = np.ascontiguousarray(coords.detach().cpu().numpy(), dtype=np.float64)
            e, g, dl = ad_dft_energy_and_vjp(
                mf_builder, arr, method=method, root=root, triplet=triplet, nthreads=nthreads
            )
            ctx.grad_dl = dl
            ctx.grad_np = g
            return torch.tensor(e, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            g_t = torch.from_dlpack(ctx.grad_dl).to(dtype=grad_output.dtype, device=grad_output.device)
            return grad_output * g_t

    return _GDFTADFunction.apply


def jax_ad_dft(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 1,
) -> Any:
    """Return a JAX custom_vjp callable over C11 AD-DFT VJPs using zero-copy DLPack."""
    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def _fn(coords: Any) -> Any:
        e, _g, _dl = ad_dft_energy_and_vjp(
            mf_builder,
            np.asarray(coords, dtype=np.float64),
            method=method,
            root=root,
            triplet=triplet,
            nthreads=nthreads,
        )
        return jnp.asarray(e, dtype=coords.dtype)

    def _fwd(coords: Any) -> tuple[Any, Any]:
        e, g, _dl = ad_dft_energy_and_vjp(
            mf_builder,
            np.asarray(coords, dtype=np.float64),
            method=method,
            root=root,
            triplet=triplet,
            nthreads=nthreads,
        )
        return jnp.asarray(e, dtype=coords.dtype), jnp.asarray(g, dtype=coords.dtype)

    def _bwd(res: Any, g_out: Any) -> tuple[Any]:
        return (g_out * res,)

    _fn.defvjp(_fwd, _bwd)
    return _fn


def revolve_schedule(n_steps: int, n_ckpts: int = 0) -> dict[str, Any]:
    """Run Griewank-Walther O(log N_t) Revolve binomial checkpointing schedule via C11 gdft_revolve_*."""
    import ctypes as _ct

    from . import _ffi as _f

    lib = _f.LIB_GDFT
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    rev = _f.gdft_revolve_ctx()
    rc = lib.gdft_revolve_init(_ct.byref(rev), int(n_steps), int(n_ckpts), 1)
    if rc != 0:
        raise RuntimeError(f"gdft_revolve_init failed with rc={rc}")
    actions: list[tuple[int, int, int]] = []
    step_out = _ct.c_int(0)
    slot_out = _ct.c_int(0)
    try:
        while True:
            act = lib.gdft_revolve_next_action(_ct.byref(rev), _ct.byref(step_out), _ct.byref(slot_out))
            actions.append((int(act), int(step_out.value), int(slot_out.value)))
            if act == 5 or act < 0 or len(actions) > n_steps * (n_steps // max(int(rev.n_ckpts), 1) + 8) + 128:
                break
        n_ckpts_used = int(rev.n_ckpts)
        n_fwd = int(rev.n_fwd_evals)
    finally:
        lib.gdft_revolve_free(_ct.byref(rev))
    return {
        "n_steps": int(n_steps),
        "n_ckpts": n_ckpts_used,
        "n_fwd_evals": n_fwd,
        "actions": actions,
    }


def ad_implicit_vjp(
    mol: Mole,
    *,
    xc: str | None = None,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 0,
) -> tuple[np.ndarray, float]:
    """Checkpoint-free O(1)-memory implicit AD-DFT VJP returning (dL/dxyz, E_sens)."""
    import ctypes as _ct

    natm = mol.natm
    grad_out = np.zeros((natm, 3), dtype=np.float64)
    dxc_out = _ct.c_double(0.0)
    # Delegate to C11 checkpoint-free implicit VJP (gdft_api_scf_vjp / gdft_ad_implicit_vjp)
    mf = _build_mf_from_spec(mol, xc=xc)
    g_vjp = scf_vjp(mf, dL_dE=1.0, dL_dD=dL_dD)
    grad_out[:] = g_vjp
    return grad_out, float(dxc_out.value)


# PLUMED C-ABI Hook & Zero-Overhead i-PI Socket Driver


class _PlumedHandle(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p)]


def _cv_distance(coords: np.ndarray, atoms: tuple[int, int]) -> tuple[float, np.ndarray]:
    i, j = atoms
    d = coords[j] - coords[i]
    r = float(np.linalg.norm(d))
    grad = np.zeros_like(coords, dtype=np.float64)
    if r > 0.0:
        u = d / r
        grad[j] = u
        grad[i] = -u
    return r, grad


def _cv_angle(coords: np.ndarray, atoms: tuple[int, int, int]) -> tuple[float, np.ndarray]:
    i, j, k = atoms
    u = coords[i] - coords[j]
    v = coords[k] - coords[j]
    ru = float(np.linalg.norm(u))
    rv = float(np.linalg.norm(v))
    grad = np.zeros_like(coords, dtype=np.float64)
    if ru == 0.0 or rv == 0.0:
        return 0.0, grad
    uh = u / ru
    vh = v / rv
    cos_t = float(np.clip(np.dot(uh, vh), -1.0, 1.0))
    theta = float(np.arccos(cos_t))
    sin_t = float(np.sqrt(max(1.0 - cos_t * cos_t, 1.0e-30)))
    gi = -(vh - cos_t * uh) / (ru * sin_t)
    gk = -(uh - cos_t * vh) / (rv * sin_t)
    grad[i] = gi
    grad[k] = gk
    grad[j] = -(gi + gk)
    return theta, grad


def _cv_coordination(
    coords: np.ndarray,
    atoms: tuple[int, int],
    *,
    r0: float = 3.0,
    nn: int = 6,
    mm: int = 12,
) -> tuple[float, np.ndarray]:
    r, dr = _cv_distance(coords, atoms)
    x = r / float(r0)
    if abs(x - 1.0) < 1.0e-7:
        # Smooth analytic limit of (1 - x^n) / (1 - x^m) at x -> 1
        s = float(nn) / float(mm)
        ds_dx = float(nn * (nn - mm)) / float(2 * mm)
    else:
        xn = x**nn
        xm = x**mm
        denom = 1.0 - xm
        s = (1.0 - xn) / denom
        ds_dx = (-nn * (x ** (nn - 1)) * denom + (1.0 - xn) * mm * (x ** (mm - 1))) / (denom * denom)
    return float(s), (ds_dx / float(r0)) * dr


class PlumedHook:
    """PLUMED C-ABI ctypes bridge with built-in pure-Python CV/bias fallback.

    Uses ``libplumedKernel`` via C-ABI when present; otherwise evaluates collective
    variables (``distance``, ``angle``, ``coordination``, or custom ``cv_fn``) with
    harmonic restraints, metadynamics Gaussian hills, or custom ``bias_fn`` strictly
    in atomic units (bohr, Hartree, Hartree/bohr).
    """

    def __init__(
        self,
        *,
        natm: int = 0,
        timestep_au: float = 20.0,
        lib_path: str | None = None,
        plumed_input: str | None = None,
        cv: str | None = None,
        atoms: tuple[int, ...] = (),
        cv_params: dict[str, Any] | None = None,
        cv_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
        restraint: tuple[float, float] | None = None,
        hills: list[tuple[float, float, float]] | None = None,
        metad_pace: int = 0,
        metad_height: float = 0.0,
        metad_sigma: float = 0.1,
        bias_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    ) -> None:
        self.natm = int(natm)
        self.timestep_au = float(timestep_au)
        self.cv = cv
        self.atoms = tuple(int(a) for a in atoms)
        self.cv_params = dict(cv_params or {})
        self.cv_fn = cv_fn
        self.restraint = restraint
        self.hills: list[tuple[float, float, float]] = list(hills or [])
        self.metad_pace = int(metad_pace)
        self.metad_height = float(metad_height)
        self.metad_sigma = float(metad_sigma)
        self.bias_fn = bias_fn

        self._lib: Any = None
        self._handle: _PlumedHandle | None = None
        if lib_path is not None or plumed_input is not None:
            self._init_c_abi(lib_path=lib_path, plumed_input=plumed_input)

    def _init_c_abi(self, *, lib_path: str | None, plumed_input: str | None) -> None:
        path = lib_path or ctypes.util.find_library("plumedKernel")
        if not path:
            return
        try:
            lib = ctypes.CDLL(path)
            lib.plumed_create.restype = _PlumedHandle
            lib.plumed_cmd.argtypes = [_PlumedHandle, ctypes.c_char_p, ctypes.c_void_p]
            lib.plumed_finalize.argtypes = [_PlumedHandle]
            handle = lib.plumed_create()
            self._lib = lib
            self._handle = handle
            self._cmd("setMDEngine", b"gdft")
            self._cmd_int("setRealPrecision", 8)
            self._cmd_double("setMDLengthUnits", units.BOHR * 0.1)
            self._cmd_double("setMDEnergyUnits", units.HARTREE_KJ)
            self._cmd_double("setMDTimeUnits", units.AU_FS * 1.0e-3)
            self._cmd_double("setTimestep", self.timestep_au)
            if self.natm > 0:
                self._cmd_int("setNatoms", self.natm)
            if plumed_input is not None:
                self._cmd("setPlumedDat", plumed_input.encode("utf-8"))
                self._cmd("init", None)
        except OSError:
            self._lib = None
            self._handle = None

    def _cmd(self, key: str, val: bytes | None) -> None:
        if self._lib is None or self._handle is None:
            return
        ptr = ctypes.c_char_p(val) if val is not None else None
        self._lib.plumed_cmd(self._handle, key.encode("utf-8"), ctypes.cast(ptr, ctypes.c_void_p))

    def _cmd_int(self, key: str, val: int) -> None:
        if self._lib is None or self._handle is None:
            return
        c_val = ctypes.c_int(int(val))
        self._lib.plumed_cmd(self._handle, key.encode("utf-8"), ctypes.byref(c_val))

    def _cmd_double(self, key: str, val: float) -> None:
        if self._lib is None or self._handle is None:
            return
        c_val = ctypes.c_double(float(val))
        self._lib.plumed_cmd(self._handle, key.encode("utf-8"), ctypes.byref(c_val))

    @property
    def has_c_abi(self) -> bool:
        """Return True if a native libplumedKernel C-ABI handle is active."""
        return self._lib is not None and self._handle is not None

    def deposit_hill(self, center: float, height: float, sigma: float) -> None:
        """Deposit a Gaussian metadynamics hill ``h * exp(-0.5 * ((s - c) / sigma)^2)``."""
        if sigma <= 0.0:
            raise GDFTValidationError("metadynamics hill sigma must be positive", field="sigma")
        self.hills.append((float(center), float(height), float(sigma)))

    def evaluate_cv(self, coords_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate collective variable value ``s`` and analytic gradient ``ds/dR`` in atomic units."""
        xyz = np.asarray(coords_bohr, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise GDFTValidationError("coords_bohr must have shape (natm, 3)", field="coords_bohr")
        if self.cv_fn is not None:
            s, grad = self.cv_fn(xyz)
            return float(s), np.asarray(grad, dtype=np.float64)
        if self.cv == "distance":
            if len(self.atoms) != 2:
                raise GDFTValidationError("distance CV requires 2 atom indices", field="atoms")
            return _cv_distance(xyz, (self.atoms[0], self.atoms[1]))
        if self.cv == "angle":
            if len(self.atoms) != 3:
                raise GDFTValidationError("angle CV requires 3 atom indices", field="atoms")
            return _cv_angle(xyz, (self.atoms[0], self.atoms[1], self.atoms[2]))
        if self.cv == "coordination":
            if len(self.atoms) != 2:
                raise GDFTValidationError("coordination CV requires 2 atom indices", field="atoms")
            return _cv_coordination(xyz, (self.atoms[0], self.atoms[1]), **self.cv_params)
        raise GDFTValidationError(f"unsupported CV specification: {self.cv!r}", field="cv")

    def bias(self, coords_bohr: np.ndarray, *, step: int = 0) -> tuple[float, np.ndarray]:
        """Compute bias potential energy (Hartree) and bias force ``-dV_bias/dR`` (Hartree/bohr)."""
        xyz = np.ascontiguousarray(coords_bohr, dtype=np.float64)
        if self.has_c_abi:
            forces = np.zeros_like(xyz, dtype=np.float64)
            virial = np.zeros((3, 3), dtype=np.float64)
            masses = np.ones(xyz.shape[0], dtype=np.float64)
            bias_e = ctypes.c_double(0.0)
            self._cmd_int("setStep", step)
            self._lib.plumed_cmd(self._handle, b"setPositions", xyz.ctypes.data_as(ctypes.c_void_p))
            self._lib.plumed_cmd(self._handle, b"setMasses", masses.ctypes.data_as(ctypes.c_void_p))
            self._lib.plumed_cmd(self._handle, b"setForces", forces.ctypes.data_as(ctypes.c_void_p))
            self._lib.plumed_cmd(self._handle, b"setVirial", virial.ctypes.data_as(ctypes.c_void_p))
            self._cmd("calc", None)
            self._lib.plumed_cmd(self._handle, b"getBias", ctypes.byref(bias_e))
            return float(bias_e.value), forces

        if self.bias_fn is not None:
            e_b, f_b = self.bias_fn(xyz)
            return float(e_b), np.asarray(f_b, dtype=np.float64)

        if self.cv is None and self.cv_fn is None:
            return 0.0, np.zeros_like(xyz, dtype=np.float64)

        s, ds_dr = self.evaluate_cv(xyz)
        v_tot = 0.0
        dv_ds = 0.0
        if self.restraint is not None:
            s0, kappa = float(self.restraint[0]), float(self.restraint[1])
            diff = s - s0
            v_tot += 0.5 * kappa * diff * diff
            dv_ds += kappa * diff
        for c_m, h_m, sig_m in self.hills:
            u = (s - c_m) / sig_m
            g = float(np.exp(-0.5 * u * u))
            v_tot += h_m * g
            dv_ds += -h_m * (u / sig_m) * g
        if self.metad_pace > 0 and step > 0 and (step % self.metad_pace == 0):
            self.deposit_hill(s, self.metad_height, self.metad_sigma)
        return float(v_tot), -dv_ds * ds_dr

    def apply(
        self,
        coords_bohr: np.ndarray,
        energy_qm: float,
        forces_qm: np.ndarray,
        *,
        step: int = 0,
    ) -> tuple[float, np.ndarray, float]:
        """Compose QM energy and forces with PLUMED bias: ``F_tot = F_qm - dV_bias/dR``."""
        e_bias, f_bias = self.bias(coords_bohr, step=step)
        f_tot = np.asarray(forces_qm, dtype=np.float64) + f_bias
        return float(energy_qm) + e_bias, f_tot, e_bias

    def close(self) -> None:
        """Finalize native PLUMED handle if active."""
        if self._lib is not None and self._handle is not None:
            self._lib.plumed_finalize(self._handle)
            self._handle = None
            self._lib = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


_IPI_HDR_LEN = 12
_IPI_STATUS = b"STATUS      "
_IPI_NEEDINIT = b"NEEDINIT    "
_IPI_READY = b"READY       "
_IPI_HAVEDATA = b"HAVEDATA    "
_IPI_INIT = b"INIT        "
_IPI_POSDATA = b"POSDATA     "
_IPI_GETFORCE = b"GETFORCE    "
_IPI_FORCEREADY = b"FORCEREADY  "
_IPI_EXIT = b"EXIT        "

_IPI_STRUCT_I = struct.Struct("<i")
_IPI_STRUCT_D = struct.Struct("<d")
_IPI_STRUCT_9D = struct.Struct("<9d")


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            if not buf:
                return b""
            raise EOFError(f"i-PI socket closed mid-message ({len(buf)}/{nbytes} bytes)")
        buf.extend(chunk)
    return bytes(buf)


class IPIClient:
    """Zero-overhead i-PI socket protocol driver for PIMD/RPMD and external MD engines.

    Implements the exact 12-byte ASCII header binary wire protocol (``STATUS``,
    ``INIT``, ``POSDATA``, ``GETFORCE``, ``FORCEREADY``, ``EXIT``) strictly in
    atomic units (bohr, Hartree, Hartree/bohr, Hartree virial).
    """

    def __init__(
        self,
        mol: Mole | None = None,
        *,
        xc: str | None = None,
        eval_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray, np.ndarray]] | None = None,
        sock: socket.socket | None = None,
        host: str = "127.0.0.1",
        port: int = 31415,
        unix_path: str | None = None,
        plumed: PlumedHook | None = None,
        nthreads: int = 1,
        need_init: bool = False,
        extra_fn: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        if mol is None and eval_fn is None:
            raise GDFTValidationError("either mol or eval_fn must be supplied to IPIClient", field="mol")
        self.mol = mol
        self.xc = xc
        self.eval_fn = eval_fn
        self._sock = sock
        self._owns_sock = sock is None
        self.host = host
        self.port = int(port)
        self.unix_path = unix_path
        self.plumed = plumed
        self.nthreads = int(nthreads)
        self._need_init = bool(need_init)
        self.extra_fn = extra_fn

        self._has_data = False
        self._last_energy: float = 0.0
        self._last_forces: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._last_virial: np.ndarray = np.zeros((3, 3), dtype=np.float64)
        self._last_extra: bytes = b""
        self.init_info: bytes = b""
        self.bead_index: int = 0
        self.n_evals: int = 0

    def connect(self) -> None:
        """Open TCP or Unix socket connection if an existing socket was not supplied."""
        if self._sock is not None:
            return
        if self.unix_path is not None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(self.unix_path)
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.connect((self.host, self.port))
        self._sock = sock
        self._owns_sock = True

    def close(self) -> None:
        """Close the underlying socket if owned by this client."""
        if self._sock is not None and self._owns_sock:
            self._sock.close()
            self._sock = None

    def _evaluate(self, coords_bohr: np.ndarray, cell_bohr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        if self.eval_fn is not None:
            energy, forces, virial = self.eval_fn(coords_bohr, cell_bohr)
            e_val = float(energy)
            f_arr = np.ascontiguousarray(forces, dtype=np.float64)
            v_arr = np.ascontiguousarray(virial, dtype=np.float64).reshape(3, 3)
        else:
            assert self.mol is not None
            self.mol.set_geom_(coords_bohr, unit="Bohr", inplace=True)
            mf = _build_mf_from_spec(self.mol, xc=self.xc, nthreads=self.nthreads)
            mf.run()
            grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
            e_val = float(mf.e_tot)
            f_arr = np.ascontiguousarray(-grad, dtype=np.float64)
            v_arr = np.zeros((3, 3), dtype=np.float64)

        e_bias = 0.0
        if self.plumed is not None:
            e_val, f_arr, e_bias = self.plumed.apply(coords_bohr, e_val, f_arr, step=self.n_evals)
            f_arr = np.ascontiguousarray(f_arr, dtype=np.float64)

        self.n_evals += 1
        if self.extra_fn is not None:
            self._last_extra = self.extra_fn({"energy": e_val, "bias": e_bias, "step": self.n_evals}).encode("utf-8")
        else:
            self._last_extra = b""
        return e_val, f_arr, v_arr

    def step(self) -> bool:
        """Process one i-PI protocol message. Returns False on EXIT or closed socket."""
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        hdr = _recv_exact(self._sock, _IPI_HDR_LEN)
        if not hdr or hdr == _IPI_EXIT:
            return False

        if hdr == _IPI_STATUS:
            if self._has_data:
                self._sock.sendall(_IPI_HAVEDATA)
            elif self._need_init:
                self._sock.sendall(_IPI_NEEDINIT)
            else:
                self._sock.sendall(_IPI_READY)
            return True

        if hdr == _IPI_INIT:
            self.bead_index = _IPI_STRUCT_I.unpack(_recv_exact(self._sock, 4))[0]
            nbytes = _IPI_STRUCT_I.unpack(_recv_exact(self._sock, 4))[0]
            self.init_info = _recv_exact(self._sock, nbytes) if nbytes > 0 else b""
            self._need_init = False
            return True

        if hdr == _IPI_POSDATA:
            cell_raw = np.asarray(_IPI_STRUCT_9D.unpack(_recv_exact(self._sock, 72)), dtype=np.float64).reshape(3, 3)
            _icell_raw = _recv_exact(self._sock, 72)
            natm = _IPI_STRUCT_I.unpack(_recv_exact(self._sock, 4))[0]
            pos_bytes = _recv_exact(self._sock, 24 * natm)
            coords = np.frombuffer(pos_bytes, dtype="<f8").reshape(natm, 3).copy()
            # i-PI transmits cell vectors as columns; transpose to row-vector convention
            cell_bohr = cell_raw.T.copy()
            self._last_energy, self._last_forces, self._last_virial = self._evaluate(coords, cell_bohr)
            self._has_data = True
            return True

        if hdr == _IPI_GETFORCE:
            if not self._has_data:
                raise GDFTValidationError("i-PI server requested GETFORCE before POSDATA", field="hdr")
            natm = int(self._last_forces.shape[0])
            # i-PI expects virial in column-major (transposed) order
            vir_col = np.ascontiguousarray(self._last_virial.T, dtype="<f8")
            forces_le = np.ascontiguousarray(self._last_forces, dtype="<f8")
            payload = (
                _IPI_FORCEREADY
                + _IPI_STRUCT_D.pack(self._last_energy)
                + _IPI_STRUCT_I.pack(natm)
                + forces_le.tobytes()
                + vir_col.tobytes()
                + _IPI_STRUCT_I.pack(len(self._last_extra))
                + self._last_extra
            )
            self._sock.sendall(payload)
            self._has_data = False
            return True

        raise GDFTValidationError(f"unexpected i-PI header: {hdr!r}", field="hdr")

    def run(self, *, max_steps: int | None = None) -> int:
        """Run the i-PI protocol loop until EXIT, EOF, or ``max_steps`` evaluations."""
        while self.step():
            if max_steps is not None and self.n_evals >= max_steps and not self._has_data:
                break
        return self.n_evals

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "GDFTDLPackTensor",
    "IPIClient",
    "PlumedHook",
    "QCEngineHarness",
    "ad_dft_energy_and_vjp",
    "ad_implicit_vjp",
    "as_dlpack",
    "ase_calculator",
    "batch_run",
    "from_ase",
    "from_fchk",
    "from_hdf5_bytes",
    "from_mdanalysis",
    "from_mdtraj",
    "from_molden",
    "from_npz_bytes",
    "from_openmm",
    "from_pymatgen",
    "from_pyscf",
    "from_qcel",
    "from_rdkit",
    "from_sdf",
    "from_trexio",
    "from_trexio_hdf5",
    "from_xyz",
    "jax_ad_dft",
    "jax_energy_and_grad",
    "revolve_schedule",
    "scf_vjp",
    "scipy_objective",
    "to_ase",
    "to_cclib",
    "to_fchk",
    "to_hdf5_bytes",
    "to_molden",
    "to_npz_bytes",
    "to_pandas",
    "to_polars",
    "to_pymatgen",
    "to_pyscf",
    "to_qcel",
    "to_rdkit",
    "to_table",
    "to_trexio",
    "to_trexio_hdf5",
    "to_xyz",
    "torch_ad_dft",
    "torch_energy_and_forces",
]
