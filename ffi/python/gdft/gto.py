"""Molecular geometry and basis specification mirroring pyscf.gto.

All internal molecular coordinates, basis exponents, overlap/kinetic/nuclear matrices, and electron integrals use atomic units (bohr, Hartree).
"""

from __future__ import annotations

import copy
import ctypes
import json
import re
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import (
    ANG_PER_BOHR,
    BOHR_PER_ANG,
    ELEMENTS,
    STANDARD_MASSES,
    SYMBOL_TO_Z,
    c_str,
    ptr_double,
    ptr_int,
    require_lib_gdft,
)
from ._units import bohr_value as _bohr_value
from ._units import is_pint_quantity as _is_pint_quantity
from .errors import GDFTError, GDFTValidationError, check_rc


def _parse_symbol(raw: str | int) -> tuple[int, int]:
    """Return (atomic_number, is_ghost)."""
    if isinstance(raw, (int, np.integer)):
        return int(raw), 0
    s = str(raw).strip()
    if not s:
        raise GDFTValidationError("empty atomic symbol", code=ffi.GDFT_ERR_ATOM_Z, field="atom")
    ghost = 0
    low = s.lower()
    if low.startswith(("ghost-", "ghost:")):
        ghost = 1
        s = s[6:].strip()
    elif low.startswith(("x-", "x:")):
        ghost = 1
        s = s[2:].strip()
    elif low == "bq":
        return 1, 1
    # Strip trailing atom labels like C1, O_2
    sym_letters = ""
    for ch in s:
        if ch.isalpha():
            sym_letters += ch
        else:
            break
    z = SYMBOL_TO_Z.get(sym_letters.lower())
    if z is None:
        raise GDFTValidationError(f"unknown element symbol '{raw}'", code=ffi.GDFT_ERR_ATOM_Z, field="atom")
    return z, ghost


def _unit_scale_bohr(unit: Any) -> float:
    """Resolve a coordinate unit string or ``pint.Unit`` into a multiplicative scale to bohr."""
    if not isinstance(unit, str) and hasattr(unit, "dimensionality"):
        return float((1.0 * unit).to("bohr").magnitude)
    u = str(unit).strip().lower()
    if u in ("a", "ang", "angstrom", "angstroms"):
        return BOHR_PER_ANG
    if u in ("b", "bohr", "au", "a.u."):
        return 1.0
    raise GDFTValidationError(f"unknown coordinate unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")


def _parse_atoms(atom: Any, unit: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse PySCF-format atom specification into (z, xyz_bohr, ghost).

    Accepts plain coordinates in ``unit`` (string or ``pint.Unit``) as well as native
    ``pint.Quantity`` coordinate vectors or scalar components.
    """
    scale = _unit_scale_bohr(unit)

    entries: list[tuple[int, float, float, float, int]] = []
    if isinstance(atom, str):
        raw_lines = atom.replace(";", "\n").splitlines()
        for line in raw_lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) != 4:
                raise GDFTValidationError(
                    f"malformed atom line '{s}' (expected 'Symbol x y z')",
                    code=ffi.GDFT_ERR_GEOM_EMPTY,
                    field="atom",
                )
            z, gh = _parse_symbol(parts[0])
            try:
                x, y, zc = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError as exc:
                raise GDFTValidationError(
                    f"non-numeric coordinate in atom line '{s}'",
                    code=ffi.GDFT_ERR_GEOM_NONFINITE,
                    field="atom",
                ) from exc
            entries.append((z, x * scale, y * scale, zc * scale, gh))
    elif isinstance(atom, (list, tuple)):
        for item in atom:
            if isinstance(item, str):
                parts = item.replace(",", " ").split()
                if len(parts) != 4:
                    raise GDFTValidationError(
                        f"malformed atom entry '{item}'",
                        code=ffi.GDFT_ERR_GEOM_EMPTY,
                        field="atom",
                    )
                z, gh = _parse_symbol(parts[0])
                x, y, zc = float(parts[1]), float(parts[2]), float(parts[3])
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                z, gh = _parse_symbol(item[0])
                coords = item[1]
                if _is_pint_quantity(coords):
                    c_bohr = np.asarray(coords.to("bohr").magnitude, dtype=np.float64).reshape(-1)
                    if c_bohr.size != 3:
                        raise GDFTValidationError(
                            "atom coordinate tuple must have length 3",
                            code=ffi.GDFT_ERR_GEOM_NONFINITE,
                            field="atom",
                        )
                    entries.append((z, float(c_bohr[0]), float(c_bohr[1]), float(c_bohr[2]), gh))
                    continue
                if len(coords) != 3:
                    raise GDFTValidationError(
                        "atom coordinate tuple must have length 3",
                        code=ffi.GDFT_ERR_GEOM_NONFINITE,
                        field="atom",
                    )
                entries.append(
                    (
                        z,
                        float(_bohr_value(coords[0], scale)),
                        float(_bohr_value(coords[1], scale)),
                        float(_bohr_value(coords[2], scale)),
                        gh,
                    )
                )
                continue
            elif isinstance(item, (list, tuple)) and len(item) == 4:
                z, gh = _parse_symbol(item[0])
                entries.append(
                    (
                        z,
                        float(_bohr_value(item[1], scale)),
                        float(_bohr_value(item[2], scale)),
                        float(_bohr_value(item[3], scale)),
                        gh,
                    )
                )
                continue
            else:
                raise GDFTValidationError(
                    f"unsupported atom entry format: {item!r}",
                    code=ffi.GDFT_ERR_PARAM,
                    field="atom",
                )
            entries.append((z, x * scale, y * scale, zc * scale, gh))
    else:
        raise GDFTValidationError("atom must be a string or sequence of atoms", code=ffi.GDFT_ERR_PARAM, field="atom")

    natm = len(entries)
    z_arr = np.array([e[0] for e in entries], dtype=np.int32)
    xyz_arr = np.array([[e[1], e[2], e[3]] for e in entries], dtype=np.float64).reshape(natm, 3)
    ghost_arr = np.array([e[4] for e in entries], dtype=np.int32)
    return z_arr, xyz_arr, ghost_arr


def _normalize_elem_map(
    spec: dict[Any, Any],
    field: str,
    *,
    allow_none: bool = False,
) -> tuple[dict[int, str | None], str | None]:
    """Normalize a per-element basis or ECP dict into ``({Z: name}, default_name)``."""
    by_z: dict[int, str | None] = {}
    default_val: str | None = None
    for raw_k, raw_v in spec.items():
        if raw_v is None or (isinstance(raw_v, str) and not raw_v.strip()):
            if not allow_none:
                raise GDFTValidationError(
                    f"empty {field} specification for key {raw_k!r}",
                    code=ffi.GDFT_ERR_BASIS,
                    field=field,
                )
            val: str | None = None
        elif isinstance(raw_v, str):
            val = raw_v.strip()
        else:
            raise GDFTValidationError(
                f"{field} entry for key {raw_k!r} must be a basis set name string",
                code=ffi.GDFT_ERR_BASIS,
                field=field,
            )
        if isinstance(raw_k, str) and raw_k.strip().lower() == "default":
            default_val = val
            continue
        z, _gh = _parse_symbol(raw_k)
        by_z[z] = val
    return by_z, default_val


def _validate_basis_name(name: str, field: str) -> None:
    """Validate that a single named basis or ECP set exists in libgdft."""
    low = name.strip().lower()
    if low in ("gen", "genecp"):
        raise GDFTValidationError(
            f"{field} '{name}' requires general basis blocks via gdft.g16.G16Job",
            code=ffi.GDFT_ERR_BASIS,
            field=field,
        )
    if not require_lib_gdft().gdft_basis_exists(c_str(name)):
        raise GDFTValidationError(
            f"unknown {field} set '{name}'",
            code=ffi.GDFT_ERR_BASIS,
            field=field,
        )


class Mole:
    """Molecular specification mirroring pyscf.gto.Mole."""

    def __init__(
        self,
        atom: Any = "",
        basis: str | dict[str, str] = "sto-3g",
        charge: int = 0,
        spin: int = 0,
        unit: str = "Angstrom",
        cart: bool = False,
        ecp: str | dict[str, str] | None = None,
        symmetry: bool = False,
        verbose: int = 0,
        point_charges: tuple[np.ndarray, np.ndarray] | None = None,
        lattice: np.ndarray | None = None,
        kmesh: int = 0,
    ) -> None:
        """Initialize an unbuilt Mole specification supporting string or per-element dict basis/ecp."""
        self.atom = atom
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.unit = unit
        self.cart = bool(cart)
        self.ecp = ecp
        self.symmetry = bool(symmetry)
        self.verbose = int(verbose)
        self.point_charges = point_charges
        self.lattice = lattice
        self.kmesh = int(kmesh)

        self._z = np.empty(0, dtype=np.int32)
        self._xyz_bohr = np.empty((0, 3), dtype=np.float64)
        self._ghost = np.empty(0, dtype=np.int32)
        self._ncore_total: int | None = None
        self._built = False

    def build(self, **kwargs: Any) -> Mole:
        """Parse and validate molecule specification through C libgdft upfront."""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                raise GDFTValidationError(f"unknown Mole keyword '{k}'", code=ffi.GDFT_ERR_PARAM, field=k)

        self._z, self._xyz_bohr, self._ghost = _parse_atoms(self.atom, self.unit)
        self._validate_basis_ecp()
        spec, _keep = self._c_spec()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_validate_mol(ctypes.byref(spec), ctypes.byref(diag))
        check_rc(rc, diag)
        self._ncore_total = None
        self._built = True
        return self

    def _validate_basis_ecp(self) -> None:
        """Validate string or per-element dict basis and ECP specifications against libgdft."""
        unique_z = list(dict.fromkeys(int(z) for z in self._z))
        if isinstance(self.basis, str):
            _validate_basis_name(self.basis, "basis")
        elif isinstance(self.basis, dict):
            by_z, dflt = _normalize_elem_map(self.basis, "basis", allow_none=False)
            for name in by_z.values():
                if name is not None:
                    _validate_basis_name(name, "basis")
            if dflt is not None:
                _validate_basis_name(dflt, "basis")
            for z in unique_z:
                if z not in by_z and dflt is None:
                    sym = ELEMENTS[z] if 0 <= z < len(ELEMENTS) else str(z)
                    raise GDFTValidationError(
                        f"basis dict has no entry for element '{sym}' (and no 'default' key)",
                        code=ffi.GDFT_ERR_BASIS,
                        field="basis",
                    )
        else:
            raise GDFTValidationError(
                "basis must be a basis set name string or a per-element dict",
                code=ffi.GDFT_ERR_BASIS,
                field="basis",
            )

        if self.ecp is None:
            return
        if isinstance(self.ecp, str):
            if self.ecp.strip():
                _validate_basis_name(self.ecp, "ecp")
        elif isinstance(self.ecp, dict):
            by_z, dflt = _normalize_elem_map(self.ecp, "ecp", allow_none=True)
            for name in by_z.values():
                if name is not None:
                    _validate_basis_name(name, "ecp")
            if dflt is not None:
                _validate_basis_name(dflt, "ecp")
        else:
            raise GDFTValidationError(
                "ecp must be None, an ECP set name string, or a per-element dict",
                code=ffi.GDFT_ERR_BASIS,
                field="ecp",
            )

    def _resolve_basis_ecp(self) -> tuple[str, str | None, str | None]:
        """Resolve basis and ECP into ``(basis_wire, gen_text, ecp_text)`` for C libgdft."""
        if isinstance(self.basis, str):
            b_norm = self.basis.strip()
            if self.ecp is None or (isinstance(self.ecp, str) and not self.ecp.strip()):
                return b_norm, None, None
            if isinstance(self.ecp, str) and self.ecp.strip().lower() == b_norm.lower():
                return b_norm, None, self.ecp.strip()

        unique_z = list(dict.fromkeys(int(z) for z in self._z))
        if isinstance(self.basis, str):
            b_by_z: dict[int, str | None] = {}
            b_dflt: str | None = self.basis.strip()
        elif isinstance(self.basis, dict):
            b_by_z, b_dflt = _normalize_elem_map(self.basis, "basis", allow_none=False)
        else:
            raise GDFTValidationError(
                "basis must be a basis set name string or a per-element dict",
                code=ffi.GDFT_ERR_BASIS,
                field="basis",
            )

        gen_lines: list[str] = []
        for z in unique_z:
            bname = b_by_z.get(z, b_dflt)
            if not bname:
                sym = ELEMENTS[z] if 0 <= z < len(ELEMENTS) else str(z)
                raise GDFTValidationError(
                    f"basis dict has no entry for element '{sym}'",
                    code=ffi.GDFT_ERR_BASIS,
                    field="basis",
                )
            gen_lines.append(f"{ELEMENTS[z]} 0\n{bname}\n****")
        gen_text = "\n".join(gen_lines) + "\n" if gen_lines else ""

        ecp_text: str | None = None
        if self.ecp is not None:
            non_ghost_z = list(dict.fromkeys(int(z) for z, gh in zip(self._z, self._ghost, strict=True) if not int(gh)))
            ecp_lines: list[str] = []
            if isinstance(self.ecp, str):
                ename = self.ecp.strip()
                if ename:
                    for z in non_ghost_z:
                        ecp_lines.append(f"{ELEMENTS[z]} 0\n{ename}\n****")
            elif isinstance(self.ecp, dict):
                e_by_z, e_dflt = _normalize_elem_map(self.ecp, "ecp", allow_none=True)
                for z in non_ghost_z:
                    ename = e_by_z.get(z, e_dflt)
                    if ename:
                        ecp_lines.append(f"{ELEMENTS[z]} 0\n{ename}\n****")
            if ecp_lines:
                ecp_text = "\n".join(ecp_lines) + "\n"

        return "gen\n" + gen_text, gen_text, ecp_text

    def _ensure_built(self) -> None:
        if not self._built:
            self.build()

    def _c_spec(self) -> tuple[ffi.gdft_mol_spec, list[Any]]:
        z_arr = np.ascontiguousarray(self._z, dtype=np.int32)
        xyz_arr = np.ascontiguousarray(self._xyz_bohr, dtype=np.float64)
        ghost_arr = np.ascontiguousarray(self._ghost, dtype=np.int32)
        basis_wire, _gen_text, ecp_wire = self._resolve_basis_ecp()
        basis_b = c_str(basis_wire) if basis_wire else b""
        ecp_b = c_str(ecp_wire)
        keep: list[Any] = [z_arr, xyz_arr, ghost_arr, basis_b, ecp_b]

        spec = ffi.gdft_mol_spec()
        spec.natm = len(z_arr)
        spec.z = ptr_int(z_arr) if len(z_arr) > 0 else None
        spec.xyz = ptr_double(xyz_arr) if len(z_arr) > 0 else None
        spec.charge = int(self.charge)
        spec.spin = int(self.spin)
        spec.cart = 1 if self.cart else 0
        spec.basis = basis_b
        spec.ecp = ecp_b
        spec.ghost = ptr_int(ghost_arr) if np.any(ghost_arr) else None

        if self.point_charges is not None:
            c_xyz, c_q = self.point_charges
            c_xyz_arr = np.ascontiguousarray(_bohr_value(c_xyz, 1.0), dtype=np.float64).reshape(-1, 3)
            c_q_arr = np.ascontiguousarray(c_q, dtype=np.float64).reshape(-1)
            if len(c_xyz_arr) != len(c_q_arr):
                raise GDFTValidationError(
                    "point_charges coordinates and charges length mismatch",
                    code=ffi.GDFT_ERR_PARAM,
                    field="point_charges",
                )
            keep.extend([c_xyz_arr, c_q_arr])
            spec.nchg = len(c_q_arr)
            spec.chg_xyz = ptr_double(c_xyz_arr)
            spec.chg_q = ptr_double(c_q_arr)

        if self.lattice is not None:
            lat = np.ascontiguousarray(_bohr_value(self.lattice, 1.0), dtype=np.float64).reshape(-1, 3)
            spec.n_tv = len(lat)
            spec.pbc_nk = int(self.kmesh)
            for i in range(min(3, len(lat))):
                for j in range(3):
                    spec.tv[3 * i + j] = float(lat[i, j])

        return spec, keep

    def __repr__(self) -> str:
        if not self._built:
            return f"<gdft.gto.Mole unbuilt basis={self.basis!r} charge={self.charge} spin={self.spin}>"
        return f"<gdft.gto.Mole natm={len(self._z)} basis={self.basis!r} charge={self.charge} spin={self.spin}>"

    @property
    def natm(self) -> int:
        """Return the total number of atoms (including ghost centers) in the molecule."""
        self._ensure_built()
        return len(self._z)

    @property
    def nbas(self) -> int:
        """Total number of contracted Gaussian basis shells."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        return _build_cint_tables(self).nbas

    @property
    def nao(self) -> int:
        """Total number of atomic orbital basis functions."""
        from ._intor import mol_nao

        self._ensure_built()
        return mol_nao(self)

    def nao_nr(self, cart: bool | None = None) -> int:
        """Return total number of non-relativistic AO basis functions (PySCF convention)."""
        from ._intor import mol_nao

        self._ensure_built()
        return mol_nao(self, cart=cart)

    def nao_cart(self) -> int:
        """Return total number of Cartesian AO basis functions (PySCF convention)."""
        from ._intor import mol_nao

        self._ensure_built()
        return mol_nao(self, cart=True)

    def atom_nelec_core(self, atm_id: int) -> int:
        """Return number of ECP core electrons on atom atm_id."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        idx = int(atm_id)
        if idx < 0 or idx >= self.natm:
            raise GDFTValidationError(
                f"atom index {idx} out of range [0, {self.natm})",
                code=ffi.GDFT_ERR_PARAM,
                field="atm_id",
            )
        return int(_build_cint_tables(self).ncore[idx])

    def intor(
        self,
        intor: str | None = None,
        comp: int | None = None,
        hermi: int = 0,
        aosym: str = "s1",
        out: np.ndarray | None = None,
        shls_slice: tuple[int, ...] | None = None,
        grids: np.ndarray | None = None,
        *,
        intor_name: str | None = None,
    ) -> np.ndarray:
        """Evaluate AO integrals via compiled C11 kernels (zero Python loops)."""
        from ._intor import eval_intor

        self._ensure_built()
        name = intor if intor is not None else intor_name
        if not name:
            raise GDFTValidationError("intor name must be provided", code=ffi.GDFT_ERR_PARAM, field="intor")
        from ._intor import _parse_intor_name

        base, cart_override = _parse_intor_name(name)
        if base in ("int1e_ecp", "ecpscalar"):
            return self._eval_ecp_mat(cart=cart_override, shls_slice=shls_slice, aosym=aosym, out=out)
        return eval_intor(
            self,
            name,
            comp=comp,
            hermi=hermi,
            aosym=aosym,
            out=out,
            shls_slice=shls_slice,
            grids=grids,
        )

    def intor_symmetric(
        self,
        intor: str | None = None,
        comp: int | None = None,
        *,
        intor_name: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate a symmetric 1-electron AO integral matrix via compiled C11 kernels."""
        return self.intor(intor, comp=comp, hermi=1, intor_name=intor_name, **kwargs)

    def get_ovlp(self) -> np.ndarray:
        """Return contiguous float64 AO overlap matrix S computed on demand by C11 kernels."""
        self._ensure_built()
        return np.ascontiguousarray(self.intor("int1e_ovlp"), dtype=np.float64)

    def _atom_ncore(self) -> np.ndarray:
        """Return per-atom ECP core electron counts ``(natm,)`` as ``int32`` (0 for ghost or all-electron atoms)."""
        self._ensure_built()
        natm = int(self.natm)
        if natm == 0:
            return np.zeros(0, dtype=np.int32)
        real_z_arr = self._z[self._ghost == 0]
        if self.ecp is None and (len(real_z_arr) == 0 or int(np.max(real_z_arr)) <= 10):
            return np.zeros(natm, dtype=np.int32)
        from ._intor import _init_c_job

        job, fn_handle, lib, _keep = _init_c_job(self)
        try:
            basis_name = job.basis
            ncore_by_z: dict[int, int] = {}
            for i in range(int(job.nelem)):
                eb = job.elems[i]
                if eb.basis == basis_name:
                    ncore_by_z[int(eb.z)] = int(eb.ecp.contents.ncore) if bool(eb.ecp) else 0
            return np.array(
                [0 if int(self._ghost[a]) else ncore_by_z.get(int(self._z[a]), 0) for a in range(natm)],
                dtype=np.int32,
            )
        finally:
            lib.gdft_func_close(fn_handle)

    def _eval_ecp_mat(
        self,
        *,
        cart: bool | None = None,
        shls_slice: tuple[int, ...] | None = None,
        aosym: str = "s1",
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate scalar ECP 1-electron AO matrix via compiled C11 ``gdft_ecp_add``."""
        from ._intor import _GdftMol, _init_c_job, _pack_s2
        from .scf import _resolve_nthreads

        job, fn_handle, lib, _keep = _init_c_job(self, cart=cart)
        if not getattr(lib, "_gdft_ecp_add_bound", False):
            lib.gdft_mol_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(ffi.gdft_job)]
            lib.gdft_mol_init.restype = ctypes.c_int
            lib.gdft_mol_free.argtypes = [ctypes.c_void_p]
            lib.gdft_mol_free.restype = None
            lib.gdft_ecp_add.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
            ]
            lib.gdft_ecp_add.restype = ctypes.c_int
            lib._gdft_ecp_add_bound = True
        cm = _GdftMol()
        rc = int(lib.gdft_mol_init(ctypes.byref(cm), ctypes.byref(job)))
        if rc != 0:
            lib.gdft_func_close(fn_handle)
            raise GDFTError(f"gdft_mol_init failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
        try:
            nao = int(cm.nao)
            mat = np.zeros((nao, nao), dtype=np.float64)
            if int(cm.necp) > 0:
                nthreads = _resolve_nthreads(0)
                rc_ecp = int(
                    lib.gdft_ecp_add(
                        ctypes.byref(cm),
                        job.bl,
                        nthreads,
                        mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        float(job.int_ecpacc),
                    )
                )
                if rc_ecp != 0:
                    raise GDFTError(f"gdft_ecp_add failed (rc={rc_ecp})", code=ffi.GDFT_ERR_RUNTIME)
            res = mat
            if shls_slice is not None:
                if len(shls_slice) != 4:
                    raise GDFTValidationError(
                        "1-electron shls_slice must have 4 elements",
                        code=ffi.GDFT_ERR_PARAM,
                        field="shls_slice",
                    )
                nsh_tot = int(cm.nbas)
                ao_offs = np.ctypeslib.as_array(cm.ao_offs, shape=(nsh_tot + 1,))
                i0, i1, j0, j1 = (int(x) for x in shls_slice)
                res = np.ascontiguousarray(
                    res[int(ao_offs[i0]) : int(ao_offs[i1]), int(ao_offs[j0]) : int(ao_offs[j1])],
                    dtype=np.float64,
                )
            sym = aosym.strip().lower()
            if sym in ("s2", "s2ij"):
                res = _pack_s2(res)
            elif sym not in ("s1", "s2kl", "s4", "s8"):
                raise GDFTValidationError(f"unsupported aosym '{aosym}'", code=ffi.GDFT_ERR_PARAM, field="aosym")
            if out is not None:
                out[...] = res
                return out
            return res
        finally:
            lib.gdft_mol_free(ctypes.byref(cm))
            lib.gdft_func_close(fn_handle)

    def get_hcore(self) -> np.ndarray:
        """Return contiguous float64 core Hamiltonian T + V_nuc (+ V_ecp when ECPs are active)."""
        self._ensure_built()
        hcore = np.ascontiguousarray(self.intor("int1e_kin") + self.intor("int1e_nuc"), dtype=np.float64)
        if self.ecp is not None or bool(np.any(self._atom_ncore() > 0)):
            hcore = np.ascontiguousarray(hcore + self._eval_ecp_mat(), dtype=np.float64)
        return hcore

    @property
    def S(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the AO overlap matrix."""
        return self.get_ovlp()

    @property
    def H_core(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the core Hamiltonian T + V_nuc."""
        return self.get_hcore()

    def build_grid(self, level: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Build and cache molecular quadrature grid (coords, weights) via C11 Becke partitioning."""
        from .dft import build_molecular_grid

        return build_molecular_grid(self, level=int(level))

    def ao_values(self, coords: np.ndarray, deriv: int = 0) -> np.ndarray:
        """Evaluate AO basis values (and analytical derivatives up to order 2) at grid coordinates via C11."""
        from ._intor import eval_gto_c11

        self._ensure_built()
        return eval_gto_c11(self, coords, deriv=int(deriv))

    def eval_gto(
        self,
        eval_name: str,
        coords: np.ndarray,
        comp: int | None = None,
        shls_slice: tuple[int, int] | None = None,
        non0tab: Any = None,
        ao_loc: Any = None,
        cutoff: float | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """PySCF-compatible C11 AO evaluator (``GTOval``, ``GTOval_ip``, ``GTOval_sph_deriv1/2``, etc.)."""
        from ._intor import eval_gto_c11

        del comp, non0tab, ao_loc, cutoff
        self._ensure_built()
        low = eval_name.strip().lower()
        cart_override: bool | None = None
        if "_cart" in low:
            cart_override = True
        elif "_sph" in low:
            cart_override = False
        if "deriv2" in low:
            res = eval_gto_c11(self, coords, deriv=2, cart=cart_override, shls_slice=shls_slice)
        elif "deriv1" in low:
            res = eval_gto_c11(self, coords, deriv=1, cart=cart_override, shls_slice=shls_slice)
        elif "_ip" in low:
            res = np.ascontiguousarray(
                eval_gto_c11(self, coords, deriv=1, cart=cart_override, shls_slice=shls_slice)[1:4],
                dtype=np.float64,
            )
        else:
            res = eval_gto_c11(self, coords, deriv=0, cart=cart_override, shls_slice=shls_slice)
        if out is not None:
            out[...] = res
            return out
        return res

    @staticmethod
    def as_dlpack(arr: np.ndarray) -> Any:
        """Wrap a contiguous float64 array as a zero-copy DLPack tensor."""
        from .ad import GDFTDLPackTensor

        return GDFTDLPackTensor.from_array(arr)

    @staticmethod
    def to_array_api(arr: np.ndarray, xp: Any = None) -> Any:
        """Export a tensor to any Python Array API namespace (NumPy, PyTorch, JAX) via zero-copy DLPack."""
        if xp is None:
            return np.asarray(arr, dtype=np.float64)
        from .ad import GDFTDLPackTensor

        return xp.from_dlpack(GDFTDLPackTensor.from_array(arr))

    def intor_by_shell(
        self,
        intor: str | None = None,
        shells: tuple[int, ...] | list[int] = (),
        comp: int | None = None,
        grids: np.ndarray | None = None,
        *,
        intor_name: str | None = None,
    ) -> np.ndarray:
        """Evaluate a shell block of an AO integral via compiled C11 kernels."""
        from ._intor import eval_intor_by_shell

        self._ensure_built()
        name = intor if intor is not None else intor_name
        if not name:
            raise GDFTValidationError("intor name must be provided", code=ffi.GDFT_ERR_PARAM, field="intor")
        return eval_intor_by_shell(self, name, shells, comp=comp, grids=grids)

    def ao_loc_nr(self, cart: bool | None = None) -> np.ndarray:
        """Return ``(nbas + 1,)`` int32 array of AO offsets per shell (PySCF convention)."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        return np.asarray(_build_cint_tables(self, cart=cart).ao_offs, dtype=np.int32).copy()

    def aoslice_by_atom(self, ao_loc: np.ndarray | None = None) -> np.ndarray:
        """Return ``(natm, 4)`` integer array of ``[sh0, sh1, ao0, ao1]`` ranges per atom."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        loc = tbl.ao_offs if ao_loc is None else np.asarray(ao_loc, dtype=np.int64)
        out = np.zeros((self.natm, 4), dtype=np.int64)
        for a in range(self.natm):
            mask = np.nonzero(tbl.sh_atom == a)[0]
            if len(mask) > 0:
                sh0 = int(mask[0])
                sh1 = int(mask[-1]) + 1
                out[a] = [sh0, sh1, int(loc[sh0]), int(loc[sh1])]
        return out

    def offset_ao_by_atom(self, ao_loc: np.ndarray | None = None) -> np.ndarray:
        """Alias for :meth:`aoslice_by_atom` matching ``pyscf.gto.Mole.offset_ao_by_atom``."""
        return self.aoslice_by_atom(ao_loc=ao_loc)

    def _validate_bas_id(self, bas_id: int, nbas: int) -> int:
        idx = int(bas_id)
        if idx < 0:
            idx += nbas
        if idx < 0 or idx >= nbas:
            raise GDFTValidationError(
                f"basis shell index {bas_id} out of range [0, {nbas})",
                code=ffi.GDFT_ERR_PARAM,
                field="bas_id",
            )
        return idx

    def bas_atom(self, bas_id: int) -> int:
        """Return 0-based atom index owning basis shell ``bas_id``."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        return int(tbl.sh_atom[self._validate_bas_id(bas_id, tbl.nbas)])

    def bas_angular(self, bas_id: int) -> int:
        """Return angular momentum quantum number :math:`l` of basis shell ``bas_id``."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        return int(tbl.sh_l[self._validate_bas_id(bas_id, tbl.nbas)])

    def bas_nctr(self, bas_id: int) -> int:
        """Return number of contracted functions in basis shell ``bas_id``."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        return int(tbl.sh_nctr[self._validate_bas_id(bas_id, tbl.nbas)])

    def bas_nprim(self, bas_id: int) -> int:
        """Return number of primitive Gaussians in basis shell ``bas_id``."""
        from ._intor import _BAS_SLOTS, _NPRIM_OF, _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        idx = self._validate_bas_id(bas_id, tbl.nbas)
        return int(tbl.bas[idx * _BAS_SLOTS + _NPRIM_OF])

    def bas_exp(self, bas_id: int) -> np.ndarray:
        """Return 1D float64 array of primitive Gaussian exponents for shell ``bas_id``."""
        from ._intor import _BAS_SLOTS, _NPRIM_OF, _PTR_EXP, _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        idx = self._validate_bas_id(bas_id, tbl.nbas)
        npr = int(tbl.bas[idx * _BAS_SLOTS + _NPRIM_OF])
        p_exp = int(tbl.bas[idx * _BAS_SLOTS + _PTR_EXP])
        return tbl.env[p_exp : p_exp + npr].copy()

    def bas_ctr_coeff(self, bas_id: int) -> np.ndarray:
        r"""Return ``(nprim, nctr)`` float64 contraction coefficients for shell ``bas_id`` matching PySCF."""
        import math

        from ._intor import _BAS_SLOTS, _NCTR_OF, _NPRIM_OF, _PTR_COEFF, _PTR_EXP, _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        idx = self._validate_bas_id(bas_id, tbl.nbas)
        ang = int(tbl.sh_l[idx])
        npr = int(tbl.bas[idx * _BAS_SLOTS + _NPRIM_OF])
        nct = int(tbl.bas[idx * _BAS_SLOTS + _NCTR_OF])
        p_exp = int(tbl.bas[idx * _BAS_SLOTS + _PTR_EXP])
        p_cof = int(tbl.bas[idx * _BAS_SLOTS + _PTR_COEFF])
        exps = tbl.env[p_exp : p_exp + npr]
        c_cint = tbl.env[p_cof : p_cof + npr * nct].reshape(nct, npr).T
        # Remove radial GTO norm matching pyscf.gto.Mole.bas_ctr_coeff
        g_int = math.gamma(ang + 1.5) / (2.0 * (2.0 * exps) ** (ang + 1.5))
        g_norm = 1.0 / np.sqrt(g_int)
        return np.ascontiguousarray(c_cint / g_norm[:, None], dtype=np.float64)

    def _symm_info(self) -> dict[str, Any]:
        """Compute C11 point-group and SOAO symmetry metadata on demand."""
        from .symm import _pg_find_raw, symm_adapted_basis

        self._ensure_built()
        if not self.symmetry:
            nao = self.nao
            info: dict[str, Any] = {
                "topgroup": "C1",
                "groupname": "C1",
                "symm_orb": [np.eye(nao, dtype=np.float64)],
                "irrep_id": [0],
                "irrep_name": ["A"],
            }
            return info

        pg = _pg_find_raw(self)
        topgroup = pg.name.decode("utf-8").strip() or "C1"
        groupname = pg.abel.decode("utf-8").strip() or "C1"
        so_orbs, so_ids = symm_adapted_basis(self)
        id_to_name_map: dict[str, dict[int, str]] = {
            "C1": {0: "A"},
            "Ci": {0: "Ag", 1: "Au"},
            "C2": {0: "A", 1: "B"},
            "Cs": {0: "A'", 1: 'A"'},
            "D2": {0: "A", 1: "B1", 2: "B2", 3: "B3"},
            "C2v": {0: "A1", 1: "A2", 2: "B1", 3: "B2"},
            "C2h": {0: "Ag", 1: "Bg", 2: "Au", 3: "Bu"},
            "D2h": {0: "Ag", 1: "B1g", 2: "B2g", 3: "B3g", 4: "Au", 5: "B1u", 6: "B2u", 7: "B3u"},
        }
        name_tbl = id_to_name_map.get(groupname, {})
        symm_orb: list[np.ndarray] = []
        irrep_id: list[int] = []
        irrep_name: list[str] = []
        for ir_id, blk in zip(so_ids, so_orbs, strict=True):
            if blk.shape[1] > 0:
                iid = int(ir_id)
                symm_orb.append(blk)
                irrep_id.append(iid)
                irrep_name.append(name_tbl.get(iid, str(iid)))
        info = {
            "topgroup": topgroup,
            "groupname": groupname,
            "symm_orb": symm_orb,
            "irrep_id": irrep_id,
            "irrep_name": irrep_name,
        }
        return info

    @property
    def topgroup(self) -> str:
        """Full molecular point-group Schoenflies symbol from C11 ``gdft_pg_find``."""
        return str(self._symm_info()["topgroup"])

    @property
    def groupname(self) -> str:
        """Abelian subgroup Schoenflies symbol from C11 ``gdft_pg_find``."""
        return str(self._symm_info()["groupname"])

    @property
    def symm_orb(self) -> list[np.ndarray]:
        """Symmetry-adapted AO basis blocks per populated irrep from C11 ``gdft_pg_soao_build``."""
        return list(self._symm_info()["symm_orb"])

    @property
    def irrep_id(self) -> list[int]:
        """PySCF-compatible integer irrep identifiers for populated irreps."""
        return list(self._symm_info()["irrep_id"])

    @property
    def irrep_name(self) -> list[str]:
        """Irrep label strings for populated irreps."""
        return list(self._symm_info()["irrep_name"])

    def ao_labels(self, fmt: bool = True, base: int = 0) -> list[Any]:
        """Return AO labels matching pyscf.gto.Mole.ao_labels(fmt=...)."""
        from ._intor import _build_cint_tables

        self._ensure_built()
        tbl = _build_cint_tables(self)
        ang_sym = "spdfghijkl"
        sph_comp: dict[int, tuple[str, ...]] = {
            0: ("",),
            1: ("x", "y", "z"),
            2: ("xy", "yz", "z^2", "xz", "x2-y2"),
            3: ("-3", "-2", "-1", "+0", "+1", "+2", "+3"),
        }
        cart_comp: dict[int, tuple[str, ...]] = {
            0: ("",),
            1: ("x", "y", "z"),
            2: ("xx", "xy", "xz", "yy", "yz", "zz"),
            3: ("xxx", "xxy", "xxz", "xyy", "xyz", "xzz", "yyy", "yyz", "yzz", "zzz"),
        }
        labels: list[Any] = []
        n_count: dict[tuple[int, int], int] = {}
        for sh in range(tbl.nbas):
            a = int(tbl.sh_atom[sh])
            ang = int(tbl.sh_l[sh])
            nctr = int(tbl.sh_nctr[sh])
            sym = self.atom_symbol(a)
            lsym = ang_sym[ang] if ang < len(ang_sym) else f"l{ang}"
            comp_tbl = cart_comp if tbl.use_cart else sph_comp
            comps = comp_tbl.get(ang)
            if comps is None:
                nfn = (ang + 1) * (ang + 2) // 2 if tbl.use_cart else (2 * ang + 1)
                comps = tuple(str(m) for m in range(nfn))
            key = (a, ang)
            base_n = n_count.get(key, ang + 1)
            entries = [(a + int(base), sym, f"{base_n + c}{lsym}", comp) for c in range(nctr) for comp in comps]
            n_count[key] = base_n + nctr
            if fmt:
                labels.extend(f"{ia} {isym} {ish}{ic:<4s}" for ia, isym, ish, ic in entries)
            else:
                labels.extend(entries)
        return labels

    def search_ao_label(self, label: str | list[str]) -> np.ndarray:
        """Return 1D int array of AO indices matching regex pattern(s) (PySCF convention)."""
        labels = self.ao_labels(fmt=True)
        patterns = [label] if isinstance(label, str) else list(label)
        compiled = [re.compile(p) for p in patterns]
        hits = [i for i, lbl in enumerate(labels) if any(rx.search(lbl) for rx in compiled)]
        return np.array(hits, dtype=np.int64)

    def spinor_labels(self, fmt: bool = True) -> list[Any]:
        r"""Return 2-component spinor AO labels (:math:`\alpha/\beta` doubled)."""
        base = self.ao_labels(fmt=False)
        out: list[Any] = []
        for ia, isym, ish, ic in base:
            if fmt:
                out.append(f"{ia} {isym} {ish}{ic} a".strip())
                out.append(f"{ia} {isym} {ish}{ic} b".strip())
            else:
                out.append((ia, isym, ish, ic, "a"))
                out.append((ia, isym, ish, ic, "b"))
        return out

    def tostring(self, format: str = "xyz") -> str:
        """Format molecular geometry in memory as an XYZ or raw string (matching pyscf.gto.Mole.tostring)."""
        self._ensure_built()
        fmt = format.strip().lower()
        coords = self.atom_coords(unit="Angstrom")
        lines = [
            f"{self.atom_symbol(i):<4s} {coords[i, 0]:16.8f} {coords[i, 1]:16.8f} {coords[i, 2]:16.8f}"
            for i in range(self.natm)
        ]
        if fmt == "xyz":
            return f"{self.natm}\nXYZ from gdft\n" + "\n".join(lines)
        if fmt == "raw":
            return "\n".join(lines)
        raise GDFTValidationError(
            f"unsupported tostring format '{format}' (expected 'xyz' or 'raw')",
            code=ffi.GDFT_ERR_PARAM,
            field="format",
        )

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Apply a method/class factory to this Mole (PySCF convention: cls(self, *args, **kwargs))."""
        self._ensure_built()
        return cls(self, *args, **kwargs)

    @property
    def nelectron(self) -> int:
        """Return the total number of electrons (sum of real nuclear charges minus ``charge``)."""
        self._ensure_built()
        real_z_arr = self._z[self._ghost == 0]
        real_z = int(np.sum(real_z_arr))
        if self._ncore_total is None:
            if self.ecp is not None or (len(real_z_arr) > 0 and int(np.max(real_z_arr)) > 10):
                from ._intor import _ecp_ncore_total

                self._ncore_total = _ecp_ncore_total(self)
            else:
                self._ncore_total = 0
        return real_z - self._ncore_total - self.charge

    @property
    def nelec(self) -> tuple[int, int]:
        """Return ``(n_alpha, n_beta)`` electron counts derived from ``nelectron`` and ``spin``."""
        ne = self.nelectron
        na = (ne + self.spin) // 2
        nb = (ne - self.spin) // 2
        return (na, nb)

    def atom_coords(self, unit: Any = "Bohr") -> np.ndarray:
        """Return nuclear coordinates of shape ``(natm, 3)`` in ``unit`` (string or ``pint.Unit``)."""
        self._ensure_built()
        if not isinstance(unit, str) and hasattr(unit, "dimensionality"):
            return self._xyz_bohr / _unit_scale_bohr(unit)
        u = str(unit).strip().lower()
        if u in ("b", "bohr", "au", "a.u."):
            return self._xyz_bohr.copy()
        if u in ("a", "ang", "angstrom", "angstroms"):
            return self._xyz_bohr * ANG_PER_BOHR
        raise GDFTValidationError(f"unknown coordinate unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def atom_charges(self) -> np.ndarray:
        """Return effective nuclear charges ``(natm,)`` as ``int32`` (Z - ncore; 0 for ghost centers)."""
        self._ensure_built()
        eff_z = self._z - self._atom_ncore()
        return np.where(self._ghost == 0, eff_z, 0).astype(np.int32)

    def atom_charge(self, atm_id: int) -> int:
        """Return the effective nuclear charge (Z - ncore; 0 for ghost centers) of atom ``atm_id``."""
        self._ensure_built()
        return int(self.atom_charges()[atm_id])

    def atom_coord(self, atm_id: int, unit: str = "Bohr") -> np.ndarray:
        """Return the 3D coordinate vector of atom ``atm_id`` in ``unit`` (``"Bohr"`` default)."""
        return self.atom_coords(unit=unit)[atm_id]

    @property
    def elements(self) -> list[str]:
        """Return the list of element symbol strings for all atoms in order."""
        self._ensure_built()
        return [self.atom_symbol(i) for i in range(self.natm)]

    def atom_symbol(self, atm_id: int) -> str:
        """Return the element symbol of atom ``atm_id``, prefixed with ``Ghost-`` for ghost centers."""
        self._ensure_built()
        sym = ELEMENTS[int(self._z[atm_id])]
        return f"Ghost-{sym}" if self._ghost[atm_id] else sym

    def atom_pure_symbol(self, atm_id: int) -> str:
        """Return the plain element symbol of atom ``atm_id`` without ghost prefixes."""
        self._ensure_built()
        return ELEMENTS[int(self._z[atm_id])]

    def atom_mass_list(self, isotope_avg: bool = False, mass_table: Any = None) -> np.ndarray:
        """Return array of atomic masses in Daltons (matching ``pyscf.gto.Mole.atom_mass_list``)."""
        del isotope_avg
        self._ensure_built()
        masses: list[float] = []
        for i in range(self.natm):
            if self._ghost[i]:
                masses.append(0.0)
            else:
                zi = int(self._z[i])
                if mass_table is not None:
                    masses.append(float(mass_table[zi]))
                else:
                    masses.append(STANDARD_MASSES[zi] if zi < len(STANDARD_MASSES) else float(2 * zi))
        return np.array(masses, dtype=np.float64)

    def energy_nuc(self, charges: np.ndarray | None = None, coords: Any = None) -> float:
        """Return the classical nuclear repulsion energy in Hartree."""
        self._ensure_built()
        z = self.atom_charges().astype(np.float64) if charges is None else np.asarray(charges, dtype=np.float64)
        xyz = self._xyz_bohr if coords is None else np.asarray(_bohr_value(coords, 1.0), dtype=np.float64)
        if len(z) < 2:
            return 0.0
        diff = xyz[:, None, :] - xyz[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        iu = np.triu_indices(len(z), k=1)
        r = dist[iu]
        mask = r > 0.0
        return float(np.sum((z[iu[0][mask]] * z[iu[1][mask]]) / r[mask]))

    def set_geom_(self, atoms_or_coords: Any, unit: str | None = None, inplace: bool = True) -> Mole:
        """Update nuclear geometry from ``atoms_or_coords`` in ``unit`` (in place if ``inplace=True``) and rebuild."""
        target = self if inplace else self.copy()
        u = unit if unit is not None else target.unit
        if _is_pint_quantity(atoms_or_coords):
            target._xyz_bohr = np.asarray(atoms_or_coords.to("bohr").magnitude, dtype=np.float64).reshape(
                target.natm, 3
            )
            target.atom = [
                (target.atom_symbol(i), tuple(target._xyz_bohr[i] * ANG_PER_BOHR)) for i in range(target.natm)
            ]
            target.unit = "Angstrom"
        elif isinstance(atoms_or_coords, np.ndarray) or (
            isinstance(atoms_or_coords, (list, tuple))
            and len(atoms_or_coords) == target.natm
            and isinstance(atoms_or_coords[0], (list, tuple, np.ndarray))
            and len(atoms_or_coords[0]) == 3
            and isinstance(atoms_or_coords[0][0], (int, float, np.floating, np.integer))
        ):
            arr = np.asarray(atoms_or_coords, dtype=np.float64).reshape(target.natm, 3)
            scale = _unit_scale_bohr(u)
            target._xyz_bohr = arr * scale
            target.atom = [
                (target.atom_symbol(i), tuple(target._xyz_bohr[i] * ANG_PER_BOHR)) for i in range(target.natm)
            ]
            target.unit = "Angstrom"
        else:
            target.atom = atoms_or_coords
            target.unit = u
        target._built = False
        return target.build()

    def copy(self, deep: bool = True) -> Mole:
        """Return a copy of this ``Mole`` instance (deep copy when ``deep=True``)."""
        return copy.deepcopy(self) if deep else copy.copy(self)

    # PySCF-style convenience method constructors on Mole
    def RHF(self, **kwargs: Any) -> Any:
        """Create and return an ``RHF`` solver bound to this molecule."""
        from . import scf

        return scf.RHF(self, **kwargs)

    def UHF(self, **kwargs: Any) -> Any:
        """Create and return a ``UHF`` solver bound to this molecule."""
        from . import scf

        return scf.UHF(self, **kwargs)

    def ROHF(self, **kwargs: Any) -> Any:
        """Create and return an ``ROHF`` solver bound to this molecule."""
        from . import scf

        return scf.ROHF(self, **kwargs)

    def RKS(self, xc: str = "lda,vwn", **kwargs: Any) -> Any:
        """Create and return an ``RKS`` solver for functional ``xc`` bound to this molecule."""
        from . import dft

        return dft.RKS(self, xc=xc, **kwargs)

    def UKS(self, xc: str = "lda,vwn", **kwargs: Any) -> Any:
        """Create and return a ``UKS`` solver for functional ``xc`` bound to this molecule."""
        from . import dft

        return dft.UKS(self, xc=xc, **kwargs)

    def ROKS(self, xc: str = "lda,vwn", **kwargs: Any) -> Any:
        """Create and return an ``ROKS`` solver for functional ``xc`` bound to this molecule."""
        from . import dft

        return dft.ROKS(self, xc=xc, **kwargs)

    def MP2(self, frozen: int = 0) -> Any:
        """Run reference HF and return an ``MP2`` solver with ``frozen`` core orbitals."""
        return self.RHF().run().MP2(frozen=frozen) if self.spin == 0 else self.UHF().run().MP2(frozen=frozen)

    def CCSD(self, frozen: int = 0) -> Any:
        """Run reference HF and return a ``CCSD`` solver with ``frozen`` core orbitals."""
        return self.RHF().run().CCSD(frozen=frozen) if self.spin == 0 else self.UHF().run().CCSD(frozen=frozen)

    def TDDFT(self, xc: str = "b3lyp", nstates: int = 3, **kwargs: Any) -> Any:
        """Create a KS reference for ``xc`` and return a ``TDDFT`` excited-state solver for ``nstates`` roots."""
        mf = self.RKS(xc=xc, **kwargs) if self.spin == 0 else self.UKS(xc=xc, **kwargs)
        return mf.TDDFT(nstates=nstates)

    def TDA(self, xc: str = "b3lyp", nstates: int = 3, **kwargs: Any) -> Any:
        """Create a KS reference for ``xc`` and return a ``TDA`` excited-state solver for ``nstates`` roots."""
        mf = self.RKS(xc=xc, **kwargs) if self.spin == 0 else self.UKS(xc=xc, **kwargs)
        return mf.TDA(nstates=nstates)

    def CASSCF(self, ncas: int, nelecas: int | tuple[int, int], **kwargs: Any) -> Any:
        """Create an HF reference and return a ``CASSCF(ncas, nelecas)`` solver."""
        mf = self.RHF(**kwargs) if self.spin == 0 else self.UHF(**kwargs)
        return mf.CASSCF(ncas, nelecas)

    def Gradients(self, **kwargs: Any) -> Any:
        """Create an HF reference and return its analytic nuclear ``Gradients`` driver."""
        mf = self.RHF(**kwargs) if self.spin == 0 else self.UHF(**kwargs)
        return mf.Gradients()

    def Hessian(self, **kwargs: Any) -> Any:
        """Create an HF reference and return its analytic nuclear ``Hessian`` driver."""
        mf = self.RHF(**kwargs) if self.spin == 0 else self.UHF(**kwargs)
        return mf.Hessian()

    def Opt(self, **kwargs: Any) -> Any:
        """Create an HF reference and return a geometry ``Optimizer`` driver."""
        mf = self.RHF() if self.spin == 0 else self.UHF()
        return mf.Optimizer(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this Mole into a JSON-compatible dictionary."""
        self._ensure_built()
        return {
            "atom": [
                [self.atom_symbol(i), [float(c) for c in self.atom_coords(unit="Angstrom")[i]]]
                for i in range(self.natm)
            ],
            "basis": self.basis,
            "charge": int(self.charge),
            "spin": int(self.spin),
            "unit": "Angstrom",
            "symmetry": bool(self.symmetry),
            "cart": bool(self.cart),
            "ecp": self.ecp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Mole:
        """Reconstruct and build a Mole from a dictionary created by to_dict()."""
        return cls(**d).build()

    def to_json(self) -> str:
        """Serialize this Mole to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> Mole:
        """Deserialize and build a Mole from a JSON string."""
        return cls.from_dict(json.loads(payload))


def M(**kwargs: Any) -> Mole:
    """Build and return a validated Mole object (exact mirror of pyscf.gto.M)."""
    mol = Mole(**kwargs)
    return mol.build()


__all__ = ["M", "Mole"]
