"""Thin Python Gaussian 16 (.gjf) wrapper dispatching directly into the gdft Python library."""

from __future__ import annotations

import argparse
import copy as _copy
import ctypes
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import cc as _cc
from . import dft as _dft
from . import geomopt as _geomopt
from . import lo as _lo
from . import mp as _mp
from . import pgauss as _pgauss
from . import scf as _scf
from . import tdscf as _tdscf
from . import units as _units
from ._bridge import ELEMENTS
from .errors import GDFTError, GDFTValidationError
from .gto import Mole
from .prop._base import Properties

_SYM_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in enumerate(ELEMENTS) if z > 0}
_SYM_TO_Z["BQ"] = 0
_SYM_TO_Z["X"] = 0

_RE_LINK1 = re.compile(r"^\s*--link1--\s*$", re.IGNORECASE)
_RE_LINK0 = re.compile(r"^\s*%([A-Za-z0-9_]+)\s*(?:=\s*(.*))?$")
_RE_ATOM_TAG = re.compile(r"^([A-Za-z0-9_-]+)(?:\(([^)]*)\))?$")

_HF_METHODS = {"hf", "rhf", "uhf", "rohf"}
_POST_HF_METHODS = {
    "mp2",
    "mp3",
    "mp4",
    "mp4(sdq)",
    "mp4sdq",
    "cisd",
    "qcisd",
    "qcisd(t)",
    "qcisdt",
    "ccsd",
    "ccsd(t)",
    "ccsdt",
}
_SEMI_SUPPORTED = {"gfn2-xtb", "gfn2xtb", "xtb"}
_SEMI_PM7 = {"pm7"}
_SEMI_UNSUPPORTED = {"pm6", "am1", "mndo", "pm3", "zindo", "indo", "cndo", "dftb"}
_DDH_METHODS = {
    "dd-svwn": "dd-svwn",
    "dd-blyp": "dd-blyp",
    "ds-svwn": "ds-svwn",
    "ds-ex-vwn": "ds-ex-vwn",
    "ds-ex-lyp": "ds-ex-lyp",
    "ddft-vwn": "ddft-vwn",
}
_XC_ALIASES: dict[str, str] = {
    "pbe": "pbe",
    "pbepbe": "pbe",
    "b3lyp": "b3lyp",
    "pbe0": "pbe0",
    "pbe1pbe": "pbe0",
    "cam-b3lyp": "cam-b3lyp",
    "camb3lyp": "cam-b3lyp",
    "wb97xd": "wb97x-d",
    "wb97x-d": "wb97x-d",
    "wb97x-d3": "wb97x-d3",
    "wb97x": "wb97x",
    "m062x": "m06-2x",
    "m06-2x": "m06-2x",
    "m06": "m06",
    "m06l": "m06-l",
    "m06-l": "m06-l",
    "tpss": "tpss",
    "tpssh": "tpssh",
    "bp86": "bp86",
    "blyp": "blyp",
    "r2scan": "r2scan",
    "scan": "scan",
    "svwn": "svwn",
    "svwn5": "svwn",
    "lsda": "svwn",
    "lda": "svwn",
    "b2plyp": "b2plyp",
    "b2-plyp": "b2plyp",
    "bhandhlyp": "bhandhlyp",
    "b3pw91": "b3pw91",
    "pbe38": "pbe38",
    "revpbe": "revpbe",
    "rpbe": "rpbe",
    "olyp": "olyp",
    "pw91": "pw91",
    "pw91pw91": "pw91",
    "hse06": "hse06",
    "hseh1pbe": "hse06",
    "lc-wpbe": "lc-wpbe",
    "lc-blyp": "lc-blyp",
    "mn15": "mn15",
    "mn15l": "mn15-l",
}
_GRID_LEVELS: dict[str, int] = {
    "coarse": 1,
    "sg1": 2,
    "fine": 3,
    "ultrafine": 4,
    "superfine": 5,
    "superfinegrid": 5,
}
_ROUTE_CONTROL_KEYWORDS = {
    "sp",
    "opt",
    "freq",
    "force",
    "td",
    "tda",
    "cis",
    "nmr",
    "polar",
    "scrf",
    "empiricaldispersion",
    "stable",
    "counterpoise",
    "5d",
    "7f",
    "6d",
    "10f",
    "gen",
    "genecp",
    "densityfit",
    "denfit",
    "nodensityfit",
    "rijcosx",
    "cosx",
    "scf",
    "pop",
    "nosymm",
    "nosymmetry",
    "symmetry",
    "geom",
    "guess",
    "integral",
    "int",
    "iop",
    "temperature",
    "pressure",
    "scale",
    "irc",
    "scan",
    "modredundant",
    "pseudo",
    "chkbasis",
    "output",
    "cube",
    "density",
    "field",
    "test",
    "maxdisk",
}


def _strip_spin_prefix(method_raw: str) -> tuple[str, str]:
    """Return ``(prefix, canonical_method_lower)`` where prefix is ``''``, ``'r'``, ``'u'``, or ``'ro'``."""
    low = method_raw.strip().lower()
    if not low:
        return "", ""
    if low in _HF_METHODS:
        if low == "rhf":
            return "r", "hf"
        if low == "uhf":
            return "u", "hf"
        if low == "rohf":
            return "ro", "hf"
        return "", "hf"
    if (
        low in _POST_HF_METHODS
        or low in _XC_ALIASES
        or low in _SEMI_SUPPORTED
        or low in _SEMI_PM7
        or low in _SEMI_UNSUPPORTED
        or low in _DDH_METHODS
    ):
        return "", low
    if low.startswith("ro") and len(low) > 2:
        rest = low[2:]
        if rest in _HF_METHODS or rest in _POST_HF_METHODS or rest in _XC_ALIASES or rest in _DDH_METHODS:
            return "ro", rest
    if low.startswith(("r", "u")) and len(low) > 1:
        rest = low[1:]
        if rest in _HF_METHODS or rest in _POST_HF_METHODS or rest in _XC_ALIASES or rest in _DDH_METHODS:
            return low[0], rest
    return "", low


def _is_known_method(method_raw: str) -> bool:
    """Return True if ``method_raw`` is a supported or explicitly recognized method name."""
    _, base = _strip_spin_prefix(method_raw)
    return (
        base in _HF_METHODS
        or base in _POST_HF_METHODS
        or base in _XC_ALIASES
        or base in _SEMI_SUPPORTED
        or base in _SEMI_PM7
        or base in _SEMI_UNSUPPORTED
        or base in _DDH_METHODS
    )


def _tokenize_route(route: str) -> list[str]:
    """Split a Gaussian route string into top-level tokens without breaking parenthesized groups."""
    tokens: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in route:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        tokens.append("".join(cur))
    return tokens


def _parse_keyword_options(token: str) -> tuple[str, list[str]]:
    """Parse ``Key=(a,b=1)`` or ``Key=a`` or ``Key(a,b)`` into ``(key_lower, options)``."""
    m_eq = re.match(r"^([A-Za-z0-9_+-]+)\s*=\s*\((.*)\)$", token)
    if m_eq:
        key = m_eq.group(1).lower()
        return key, _split_comma_top(m_eq.group(2))
    m_par = re.match(r"^([A-Za-z0-9_+-]+)\((.*)\)$", token)
    if m_par:
        key = m_par.group(1).lower()
        return key, _split_comma_top(m_par.group(2))
    if "=" in token:
        k, v = token.split("=", 1)
        return k.strip().lower(), [v.strip()]
    return token.strip().lower(), []


def _split_comma_top(text: str) -> list[str]:
    """Split a comma- or whitespace-separated option list while respecting nested parentheses."""
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch in (",", " ", "\t") and depth == 0:
            item = "".join(cur).strip()
            if item:
                items.append(item)
            cur = []
        else:
            cur.append(ch)
    item = "".join(cur).strip()
    if item:
        items.append(item)
    return items


def _parse_atom_spec(token: str) -> tuple[int, bool, int, float | None]:
    """Parse an atom label such as ``C(Iso=13,Fragment=1)`` or ``Bq`` into ``(Z, is_ghost, fragment, iso)``."""
    m = _RE_ATOM_TAG.match(token.strip())
    if not m:
        raise GDFTValidationError(f"Invalid atom specification: {token!r}", field="atom")
    head, meta = m.group(1), m.group(2) or ""
    is_ghost = False
    frag = 0
    iso: float | None = None
    if head.upper().endswith("-BQ"):
        is_ghost = True
        head = head[:-3]
    if head.isdigit():
        z = int(head)
        if z < 0 or z >= len(ELEMENTS):
            raise GDFTValidationError(f"Unsupported atomic number: {z}", field="atom")
        if z == 0:
            is_ghost = True
    else:
        key = head.upper()
        if key not in _SYM_TO_Z:
            raise GDFTValidationError(f"Unknown element symbol: {head!r}", field="atom")
        z = _SYM_TO_Z[key]
        if z == 0:
            is_ghost = True
    if meta:
        for item in _split_comma_top(meta):
            if "=" in item:
                k, v = item.split("=", 1)
                kl = k.strip().lower()
                if kl in ("fragment", "frag"):
                    frag = int(v.strip())
                elif kl in ("iso", "isotope"):
                    iso = float(v.strip())
            elif item.strip().lower() == "bq":
                is_ghost = True
    return z, is_ghost, frag, iso


def _resolve_zmat_val(tok: str, variables: dict[str, float]) -> float:
    """Resolve a numeric literal or signed variable name in a Z-matrix specification."""
    t = tok.strip()
    try:
        return float(t)
    except ValueError:
        pass
    sign = 1.0
    if t.startswith("-"):
        sign = -1.0
        t = t[1:]
    elif t.startswith("+"):
        t = t[1:]
    key = t.lower()
    if key not in variables:
        raise GDFTValidationError(f"Undefined Z-matrix variable: {tok!r}", field="zmatrix")
    return sign * variables[key]


def _nerf_place(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond: float,
    angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Place atom D given reference positions A, B, C, distance C-D, angle B-C-D, and dihedral A-B-C-D."""
    bc = c - b
    n_bc = float(np.linalg.norm(bc))
    if n_bc < 1e-12:
        raise GDFTValidationError("Degenerate Z-matrix bond reference (zero length)", field="zmatrix")
    bc_u = bc / n_bc
    ab = b - a
    n_vec = np.cross(ab, bc_u)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-12:
        trial = np.array([1.0, 0.0, 0.0]) if abs(bc_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n_vec = np.cross(trial, bc_u)
        n_norm = float(np.linalg.norm(n_vec))
    n_u = n_vec / n_norm
    m_u = np.cross(n_u, bc_u)
    th = math.radians(180.0 - angle_deg)
    ph = math.radians(dihedral_deg)
    d2 = np.array(
        [
            bond * math.cos(th),
            bond * math.sin(th) * math.cos(ph),
            bond * math.sin(th) * math.sin(ph),
        ],
        dtype=np.float64,
    )
    rot = np.column_stack([bc_u, m_u, n_u])
    return c + rot @ d2


def _parse_zmatrix_coords(
    rows: list[list[str]],
    variables: dict[str, float],
) -> np.ndarray:
    """Convert Gaussian Z-matrix rows into Cartesian coordinates in Angstrom."""
    natm = len(rows)
    coords = np.zeros((natm, 3), dtype=np.float64)
    for idx, parts in enumerate(rows):
        if idx == 0:
            coords[0] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        elif idx == 1:
            if len(parts) < 3:
                raise GDFTValidationError("Malformed Z-matrix line 2", field="zmatrix")
            i1 = int(parts[1]) - 1
            r = _resolve_zmat_val(parts[2], variables)
            if i1 != 0:
                raise GDFTValidationError("Z-matrix atom 2 must reference atom 1", field="zmatrix")
            coords[1] = coords[0] + np.array([0.0, 0.0, r], dtype=np.float64)
        elif idx == 2:
            if len(parts) < 5:
                raise GDFTValidationError("Malformed Z-matrix line 3", field="zmatrix")
            i1 = int(parts[1]) - 1
            r = _resolve_zmat_val(parts[2], variables)
            i2 = int(parts[3]) - 1
            ang = math.radians(_resolve_zmat_val(parts[4], variables))
            if not (0 <= i1 < idx and 0 <= i2 < idx and i1 != i2):
                raise GDFTValidationError("Invalid Z-matrix reference on atom 3", field="zmatrix")
            v = coords[i2] - coords[i1]
            vn = float(np.linalg.norm(v))
            if vn < 1e-12:
                raise GDFTValidationError("Degenerate Z-matrix reference on atom 3", field="zmatrix")
            u = v / vn
            perp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            perp = perp - np.dot(perp, u) * u
            perp /= float(np.linalg.norm(perp))
            coords[2] = coords[i1] + r * (math.cos(ang) * u + math.sin(ang) * perp)
        else:
            if len(parts) < 7:
                raise GDFTValidationError(f"Malformed Z-matrix line {idx + 1}", field="zmatrix")
            i1 = int(parts[1]) - 1
            r = _resolve_zmat_val(parts[2], variables)
            i2 = int(parts[3]) - 1
            ang = _resolve_zmat_val(parts[4], variables)
            i3 = int(parts[5]) - 1
            dih = _resolve_zmat_val(parts[6], variables)
            if not (0 <= i1 < idx and 0 <= i2 < idx and 0 <= i3 < idx) or len({i1, i2, i3}) < 3:
                raise GDFTValidationError(f"Invalid Z-matrix references on atom {idx + 1}", field="zmatrix")
            coords[idx] = _nerf_place(coords[i3], coords[i2], coords[i1], r, ang, dih)
    return coords


def _is_cartesian_row(parts: list[str]) -> bool:
    """Return True if a tokenized atom line is Cartesian XYZ (4 or 5 columns)."""
    if len(parts) == 4:
        try:
            float(parts[1])
            float(parts[2])
            float(parts[3])
            return True
        except ValueError:
            return False
    if len(parts) == 5:
        try:
            int(parts[1])
            float(parts[2])
            float(parts[3])
            float(parts[4])
            return True
        except ValueError:
            return False
    return False


def _parse_gen_blocks(lines: list[str]) -> tuple[dict[str, str], str]:
    """Parse Gaussian ``Gen`` or ``GenECP`` post-molecule blocks into ``(elem_map, raw_text)``."""
    elem_map: dict[str, str] = {}
    raw_lines = [ln.rstrip() for ln in lines if ln.strip()]
    if not raw_lines:
        return elem_map, ""
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in raw_lines:
        if ln.strip() == "****":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)
    for blk in blocks:
        if len(blk) < 2:
            continue
        hdr_toks = blk[0].split()
        if hdr_toks and hdr_toks[-1] == "0":
            hdr_toks = hdr_toks[:-1]
        if len(blk) == 2:
            bname = blk[1].strip()
            for sym in hdr_toks:
                clean = sym.lstrip("-")
                if clean.isdigit():
                    z = int(clean)
                    if 0 < z < len(ELEMENTS):
                        elem_map[ELEMENTS[z]] = bname
                elif clean.upper() in _SYM_TO_Z and _SYM_TO_Z[clean.upper()] > 0:
                    elem_map[ELEMENTS[_SYM_TO_Z[clean.upper()]]] = bname
    return elem_map, "\n".join(raw_lines) + "\n"


def _split_blank_sections(lines: list[str]) -> list[list[str]]:
    """Split a list of lines into non-empty sections separated by one or more blank lines."""
    sections: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        if ln.strip() == "":
            if cur:
                sections.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        sections.append(cur)
    return sections


def _parse_var_section(lines: list[str]) -> dict[str, float]:
    """Parse Z-matrix ``Variables:`` / ``Constants:`` lines into a lowercase name-to-float map."""
    out: dict[str, float] = {}
    for ln in lines:
        s = ln.strip()
        if not s or s.lower().startswith(("variables", "constants")):
            continue
        toks = re.split(r"[\s=]+", s)
        if len(toks) >= 2:
            try:
                out[toks[0].lower()] = float(toks[1])
            except ValueError as exc:
                raise GDFTValidationError(f"Invalid Z-matrix variable line: {ln!r}", field="zmatrix") from exc
    return out


def _looks_like_var_section(lines: list[str]) -> bool:
    """Return True if a post-molecule section looks like Z-matrix variable assignments."""
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.lower().startswith(("variables", "constants")):
            return True
        toks = re.split(r"[\s=]+", s)
        if len(toks) == 2:
            try:
                float(toks[1])
                if not toks[0].isdigit() and toks[0] != "****":
                    return True
            except ValueError:
                return False
        return False
    return False


@dataclass
class G16Job:
    """Structured, mutable Gaussian 16 job configuration."""

    natm: int
    charge: int
    mult: int
    func: int
    basis: str
    work: int
    unres: bool
    rohf: bool
    z: np.ndarray
    xyz_bohr: np.ndarray
    method: str = ""
    title: str = "gdft calculation"
    route: str = ""
    nproc: int = 0
    chk: str = ""
    oldchk: str = ""
    mem: str = ""
    opt: bool = False
    opt_ts: bool = False
    opt_calcfc: bool = False
    opt_noeigen: bool = False
    opt_verytight: bool = False
    freq: bool = False
    raman: bool = False
    freq_anharm: bool = False
    force: bool = False
    nstates: int = 0
    td_root: int = 0
    td_triplets: bool = False
    td_5050: bool = False
    tda: bool = False
    solvent: str = ""
    scrf: str = ""
    dispersion: str = ""
    nmr: bool = False
    polar: bool = False
    stable: bool = False
    stable_opt: bool = False
    counterpoise: int = 0
    pop: str = ""
    iops: list[str] = field(default_factory=list)
    nosymm: bool = False
    tight: bool = False
    scf_tight: bool = False
    scf_qc: bool = False
    scf_maxit: int = 0
    opt_maxit: int = 0
    grid: str = ""
    cart: bool = False
    density_fit: bool = True
    cosx: bool = False
    geom_check: bool = False
    temperature: float = 298.15
    pressure: float = 1.0
    freq_scale: float = 1.0
    basis_dict: dict[str, str] = field(default_factory=dict)
    ecp_dict: dict[str, str] = field(default_factory=dict)
    gen_basis_text: str = ""
    gen_ecp_text: str = ""
    fragments: list[int] = field(default_factory=list)
    ghosts: list[bool] = field(default_factory=list)
    isotopes: list[float | None] = field(default_factory=list)
    extra_keywords: list[str] = field(default_factory=list)
    _raw_gjf: str = field(default="", repr=False)
    _dirty: bool = field(default=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("_raw_gjf", "_dirty") and "_dirty" in self.__dict__:
            object.__setattr__(self, "_dirty", True)
        object.__setattr__(self, name, value)

    @classmethod
    def from_mol(
        cls,
        mol: Mole,
        *,
        method: str = "B3LYP",
        basis: str | None = None,
        title: str = "gdft calculation",
        nproc: int = 0,
        chk: str = "",
        oldchk: str = "",
        opt: bool = False,
        opt_ts: bool = False,
        opt_calcfc: bool = False,
        freq: bool = False,
        raman: bool = False,
        freq_anharm: bool = False,
        force: bool = False,
        nstates: int = 0,
        solvent: str = "",
        scrf: str = "",
        dispersion: str = "",
        nmr: bool = False,
        polar: bool = False,
        pop: str = "",
        iops: list[str] | None = None,
        nosymm: bool = False,
        tight: bool = False,
        scf_maxit: int = 0,
        opt_maxit: int = 0,
        cart: bool | None = None,
        temperature: float = 298.15,
        pressure: float = 1.0,
        freq_scale: float = 1.0,
        extra_keywords: list[str] | None = None,
    ) -> G16Job:
        """Build a structured G16Job directly from a gdft.gto.Mole."""
        if not mol._built:
            mol.build()
        coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        z = np.asarray(mol.atom_charges(), dtype=np.int32)
        b_dict: dict[str, str] = {}
        e_dict: dict[str, str] = {}
        if isinstance(mol.basis, dict):
            b_dict = {str(k): str(v) for k, v in mol.basis.items()}
            basis_str = "GenECP" if mol.ecp else "Gen"
        else:
            basis_str = basis or (mol.basis if isinstance(mol.basis, str) else "") or "def2-svp"
        if isinstance(mol.ecp, dict):
            e_dict = {str(k): str(v) for k, v in mol.ecp.items() if v}
        elif isinstance(mol.ecp, str) and mol.ecp.strip():
            for zi in {int(x) for x in z}:
                if zi > 0:
                    e_dict[ELEMENTS[zi]] = mol.ecp.strip()
        return cls(
            natm=mol.natm,
            charge=int(mol.charge),
            mult=int(mol.spin) + 1,
            func=0,
            basis=basis_str,
            work=0,
            unres=bool(mol.spin != 0),
            rohf=False,
            z=z,
            xyz_bohr=coords,
            method=method,
            title=title,
            nproc=nproc,
            chk=chk,
            oldchk=oldchk,
            opt=opt,
            opt_ts=opt_ts,
            opt_calcfc=opt_calcfc,
            freq=freq,
            raman=raman,
            freq_anharm=freq_anharm,
            force=force,
            nstates=nstates,
            solvent=solvent,
            scrf=scrf,
            dispersion=dispersion,
            nmr=nmr,
            polar=polar,
            pop=pop,
            iops=list(iops or []),
            nosymm=nosymm,
            tight=tight,
            scf_maxit=scf_maxit,
            opt_maxit=opt_maxit,
            cart=bool(mol.cart) if cart is None else bool(cart),
            temperature=temperature,
            pressure=pressure,
            freq_scale=freq_scale,
            basis_dict=b_dict,
            ecp_dict=e_dict,
            extra_keywords=list(extra_keywords or []),
            _dirty=True,
        )

    def configure(self, **kwargs: Any) -> G16Job:
        """Update one or more structured job fields in place and return self."""
        valid = set(self.__dataclass_fields__) - {"_raw_gjf", "_dirty"}
        for k, v in kwargs.items():
            if k not in valid:
                raise GDFTValidationError(f"Unknown G16Job option: {k!r}")
            setattr(self, k, v)
        return self

    def copy(self, **overrides: Any) -> G16Job:
        """Return an independent copy of this G16Job with optional field overrides."""
        dup = _copy.deepcopy(self)
        if overrides:
            dup.configure(**overrides)
        return dup

    def _build_route(self) -> str:
        """Construct a canonical Gaussian route line from structured job fields."""
        method = self.method.strip() or "HF"
        if self.rohf and not method.upper().startswith("RO"):
            method = f"RO{method}"
        elif self.unres and not method.upper().startswith(("U", "RO")):
            method = f"U{method}"
        _, base_m = _strip_spin_prefix(method)
        if base_m in _SEMI_SUPPORTED or base_m in _SEMI_PM7:
            parts = ["#P", method]
        elif self.basis_dict:
            btag = "GenECP" if self.ecp_dict else "Gen"
            parts = ["#P", f"{method}/{btag}"]
        else:
            parts = ["#P", f"{method}/{self.basis}" if self.basis else method]
        if self.opt or self.opt_ts:
            oopts: list[str] = []
            if self.opt_ts:
                oopts.append("TS")
            if self.opt_calcfc:
                oopts.append("CalcFC")
            if self.opt_noeigen:
                oopts.append("NoEigenTest")
            if self.opt_verytight:
                oopts.append("VeryTight")
            elif self.tight:
                oopts.append("Tight")
            if self.opt_maxit > 0:
                oopts.append(f"MaxCycles={self.opt_maxit}")
            parts.append(f"Opt=({','.join(oopts)})" if oopts else "Opt")
        if self.freq or self.raman or self.freq_anharm:
            fopts: list[str] = []
            if self.raman:
                fopts.append("Raman")
            if self.freq_anharm:
                fopts.append("Anharm")
            parts.append(f"Freq=({','.join(fopts)})" if fopts else "Freq")
        if self.force:
            parts.append("Force")
        if self.nstates > 0:
            td_kw = "TDA" if self.tda else "TD"
            topts = [f"NStates={self.nstates}"]
            if self.td_root > 0:
                topts.append(f"Root={self.td_root}")
            if self.td_5050:
                topts.append("50-50")
            elif self.td_triplets:
                topts.append("Triplets")
            parts.append(f"{td_kw}=({','.join(topts)})")
        if self.solvent or self.scrf:
            sopts: list[str] = []
            if self.scrf:
                sopts.append(self.scrf.upper())
            if self.solvent:
                sopts.append(f"Solvent={self.solvent}")
            parts.append(f"SCRF=({','.join(sopts)})")
        if self.dispersion:
            parts.append(f"EmpiricalDispersion={self.dispersion.upper()}")
        if self.nmr:
            parts.append("NMR=GIAO")
        if self.polar:
            parts.append("Polar")
        if self.stable:
            parts.append("Stable=Opt" if self.stable_opt else "Stable")
        if self.counterpoise > 0:
            parts.append(f"Counterpoise={self.counterpoise}")
        if self.cart:
            parts.append("6D 10F")
        if self.cosx:
            parts.append("RIJCOSX")
        if self.pop:
            parts.append(f"Pop={self.pop}")
        if self.iops:
            parts.append(f"IOp({','.join(x.strip() for x in self.iops if x.strip())})")
        if self.nosymm:
            parts.append("NoSymm")
        scf_opts: list[str] = []
        if self.scf_tight:
            scf_opts.append("Tight")
        if self.scf_qc:
            scf_opts.append("QC")
        if self.scf_maxit > 0:
            scf_opts.append(f"MaxCycle={self.scf_maxit}")
        if scf_opts:
            parts.append(f"SCF=({','.join(scf_opts)})")
        if self.grid:
            parts.append(f"Integral=(Grid={self.grid})")
        if abs(self.temperature - 298.15) > 1e-6:
            parts.append(f"Temperature={self.temperature:.4f}")
        if abs(self.pressure - 1.0) > 1e-6:
            parts.append(f"Pressure={self.pressure:.4f}")
        if abs(self.freq_scale - 1.0) > 1e-6:
            parts.append(f"Scale={self.freq_scale:.6f}")
        for kw in self.extra_keywords:
            if kw.strip():
                parts.append(kw.strip())
        return " ".join(parts)

    def to_gjf(self) -> str:
        """Render the structured G16Job into a Gaussian 16 .gjf string."""
        if not self._dirty and self._raw_gjf:
            return self._raw_gjf
        lines: list[str] = []
        if self.nproc > 0:
            lines.append(f"%NProcShared={self.nproc}")
        if self.mem:
            lines.append(f"%Mem={self.mem}")
        if self.oldchk:
            lines.append(f"%OldChk={self.oldchk}")
        if self.chk:
            lines.append(f"%Chk={self.chk}")
        lines.append(self._build_route())
        lines.append("")
        lines.append(self.title or "gdft calculation")
        lines.append("")
        lines.append(f"{self.charge} {self.mult}")
        xyz_ang = np.asarray(self.xyz_bohr, dtype=np.float64) * _units.BOHR
        for i in range(self.natm):
            zi = int(self.z[i])
            sym = "Bq" if zi == 0 else ELEMENTS[zi]
            tags: list[str] = []
            if i < len(self.fragments) and self.fragments[i] > 0:
                tags.append(f"Fragment={self.fragments[i]}")
            if i < len(self.isotopes) and self.isotopes[i] is not None:
                tags.append(f"Iso={self.isotopes[i]}")
            label = f"{sym}({','.join(tags)})" if tags else sym
            x, y, zc = xyz_ang[i]
            lines.append(f"{label:2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
        lines.append("")
        if self.basis_dict:
            for elem, bname in self.basis_dict.items():
                lines.append(f"{elem} 0")
                lines.append(bname)
                lines.append("****")
            lines.append("")
        if self.ecp_dict:
            for elem, ename in self.ecp_dict.items():
                lines.append(f"{elem} 0")
                lines.append(ename)
                lines.append("****")
            lines.append("")
        return "\n".join(lines) + "\n"

    def validate(self) -> G16Job:
        """Validate this job's geometry, charge/multiplicity, method, and basis."""
        _validate_job(self)
        return self

    def to_mol(self) -> Mole:
        """Convert this G16Job into a composable gdft.gto.Mole."""
        _validate_job(self)
        atoms: list[tuple[str, tuple[float, float, float]]] = []
        xyz_ang = np.asarray(self.xyz_bohr, dtype=np.float64) * _units.BOHR
        for i in range(self.natm):
            zi = int(self.z[i])
            is_gh = i < len(self.ghosts) and self.ghosts[i]
            sym = "Bq" if (zi == 0 or is_gh) else ELEMENTS[zi]
            atoms.append((sym, (float(xyz_ang[i, 0]), float(xyz_ang[i, 1]), float(xyz_ang[i, 2]))))
        _, base_m = _strip_spin_prefix(self.method)
        basis_arg: str | dict[str, str]
        ecp_arg: str | dict[str, str] | None = None
        if base_m in _SEMI_SUPPORTED or base_m in _SEMI_PM7:
            basis_arg = "sto-3g"
        elif self.basis_dict:
            basis_arg = dict(self.basis_dict)
            if self.ecp_dict:
                ecp_arg = dict(self.ecp_dict)
        else:
            basis_arg = self.basis or "sto-3g"
            if self.ecp_dict:
                ecp_arg = dict(self.ecp_dict)
        return Mole(
            atom=atoms,
            basis=basis_arg,
            ecp=ecp_arg,
            charge=self.charge,
            spin=max(0, self.mult - 1),
            unit="Angstrom",
            cart=self.cart,
        ).build()

    def run(self) -> G16Result:
        """Validate and execute this structured G16Job in memory via gdft."""
        self.validate()
        return _execute_jobs([self])

    def to_dict(self) -> dict[str, Any]:
        """Serialize this G16Job into a JSON-compatible dictionary."""
        return {
            "natm": self.natm,
            "charge": self.charge,
            "mult": self.mult,
            "func": self.func,
            "basis": self.basis,
            "work": self.work,
            "unres": self.unres,
            "rohf": self.rohf,
            "z": np.asarray(self.z, dtype=np.int32).tolist(),
            "xyz_bohr": np.asarray(self.xyz_bohr, dtype=np.float64).tolist(),
            "method": self.method,
            "title": self.title,
            "route": self.route,
            "nproc": self.nproc,
            "chk": self.chk,
            "oldchk": self.oldchk,
            "mem": self.mem,
            "opt": self.opt,
            "opt_ts": self.opt_ts,
            "opt_calcfc": self.opt_calcfc,
            "opt_noeigen": self.opt_noeigen,
            "opt_verytight": self.opt_verytight,
            "freq": self.freq,
            "raman": self.raman,
            "freq_anharm": self.freq_anharm,
            "force": self.force,
            "nstates": self.nstates,
            "td_root": self.td_root,
            "td_triplets": self.td_triplets,
            "td_5050": self.td_5050,
            "tda": self.tda,
            "solvent": self.solvent,
            "scrf": self.scrf,
            "dispersion": self.dispersion,
            "nmr": self.nmr,
            "polar": self.polar,
            "stable": self.stable,
            "stable_opt": self.stable_opt,
            "counterpoise": self.counterpoise,
            "pop": self.pop,
            "iops": list(self.iops),
            "nosymm": self.nosymm,
            "tight": self.tight,
            "scf_tight": self.scf_tight,
            "scf_qc": self.scf_qc,
            "scf_maxit": self.scf_maxit,
            "opt_maxit": self.opt_maxit,
            "grid": self.grid,
            "cart": self.cart,
            "density_fit": self.density_fit,
            "cosx": self.cosx,
            "geom_check": self.geom_check,
            "temperature": self.temperature,
            "pressure": self.pressure,
            "freq_scale": self.freq_scale,
            "basis_dict": dict(self.basis_dict),
            "ecp_dict": dict(self.ecp_dict),
            "gen_basis_text": self.gen_basis_text,
            "gen_ecp_text": self.gen_ecp_text,
            "fragments": list(self.fragments),
            "ghosts": list(self.ghosts),
            "isotopes": list(self.isotopes),
            "extra_keywords": list(self.extra_keywords),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> G16Job:
        """Reconstruct a G16Job from a dictionary created by to_dict()."""
        data = dict(d)
        data["z"] = np.asarray(data["z"], dtype=np.int32)
        data["xyz_bohr"] = np.asarray(data["xyz_bohr"], dtype=np.float64)
        data["extra_keywords"] = list(data.get("extra_keywords", []))
        data["iops"] = list(data.get("iops", []))
        data["basis_dict"] = dict(data.get("basis_dict", {}))
        data["ecp_dict"] = dict(data.get("ecp_dict", {}))
        data["fragments"] = list(data.get("fragments", []))
        data["ghosts"] = list(data.get("ghosts", []))
        data["isotopes"] = list(data.get("isotopes", []))
        return cls(**data, _dirty=True)

    def to_json(self) -> str:
        """Serialize this G16Job to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> G16Job:
        """Deserialize a G16Job from a JSON string."""
        return cls.from_dict(json.loads(payload))

    def __repr__(self) -> str:
        return (
            f"<gdft.g16.G16Job method={self.method or self.func!r} basis={self.basis!r} "
            f"natm={self.natm} charge={self.charge} mult={self.mult}>"
        )


@dataclass
class G16Result:
    """Result of an in-memory Gaussian .gjf execution."""

    job: G16Job
    log: str
    e_tot: float | None = None
    converged: bool = False
    frequencies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    _parsed: dict[str, Any] | None = field(default=None, repr=False)

    def parse(self) -> dict[str, Any]:
        """Parse the Gaussian output log with compiled C11 gdft.pgauss.parse_log."""
        if self._parsed is None:
            self._parsed = _pgauss.parse_log(self.log)
        return self._parsed

    def to_dict(self) -> dict[str, Any]:
        """Serialize this G16Result into a JSON-compatible dictionary."""
        return {
            "job": self.job.to_dict(),
            "log": self.log,
            "e_tot": self.e_tot,
            "converged": self.converged,
            "frequencies": np.asarray(self.frequencies, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> G16Result:
        """Reconstruct a G16Result from a dictionary created by to_dict()."""
        return cls(
            job=G16Job.from_dict(d["job"]),
            log=str(d["log"]),
            e_tot=float(d["e_tot"]) if d.get("e_tot") is not None else None,
            converged=bool(d.get("converged", False)),
            frequencies=np.asarray(d.get("frequencies", []), dtype=np.float64),
        )

    def to_json(self) -> str:
        """Serialize this G16Result to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> G16Result:
        """Deserialize a G16Result from a JSON string."""
        return cls.from_dict(json.loads(payload))

    def __repr__(self) -> str:
        e_str = f"{self.e_tot:.8f}" if self.e_tot is not None else "None"
        return f"<gdft.g16.G16Result converged={self.converged} e_tot={e_str} log_bytes={len(self.log)}>"


def _validate_job(job: G16Job) -> None:
    """Validate geometry, charge/multiplicity, and method specification on a G16Job."""
    if not job.method:
        raise GDFTValidationError("Missing method in Gaussian route section", field="method")
    _, base_m = _strip_spin_prefix(job.method)
    if base_m in _SEMI_UNSUPPORTED:
        raise GDFTValidationError(
            f"Semiempirical method {job.method!r} is not parameterized in gdft; use GFN2-xTB or DFT/HF",
            field="method",
        )
    if not _is_known_method(job.method):
        raise GDFTValidationError(f"Unknown or unsupported method: {job.method!r}", field="method")
    if job.natm <= 0:
        raise GDFTValidationError("Molecule specification has zero atoms", field="atom")
    if job.mult < 1:
        raise GDFTValidationError(f"Invalid spin multiplicity: {job.mult}", field="mult")
    nelec = int(np.sum(job.z)) - int(job.charge)
    if nelec < 0:
        raise GDFTValidationError(
            f"Negative electron count ({nelec}) for charge {job.charge}",
            field="charge",
        )
    if (nelec % 2) != ((job.mult - 1) % 2):
        raise GDFTValidationError(
            f"Incompatible electron count ({nelec}) and multiplicity ({job.mult})",
            field="mult",
        )
    xyz = np.asarray(job.xyz_bohr, dtype=np.float64)
    if xyz.shape != (job.natm, 3) or not np.all(np.isfinite(xyz)):
        raise GDFTValidationError("Non-finite or malformed atomic coordinates", field="xyz")
    if job.natm <= 2048:
        real_mask = np.array(
            [int(job.z[i]) > 0 and not (i < len(job.ghosts) and job.ghosts[i]) for i in range(job.natm)],
            dtype=bool,
        )
        real_xyz = xyz[real_mask]
        if len(real_xyz) >= 2:
            diff = real_xyz[:, None, :] - real_xyz[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            np.fill_diagonal(d2, np.inf)
            if float(np.min(d2)) < (0.05**2):
                raise GDFTValidationError("Overlapping atoms detected in geometry", field="xyz")


def _parse_single_step(step_text: str, prev: G16Job | None) -> G16Job:
    """Parse a single Link1 step from a Gaussian .gjf string into a G16Job."""
    raw_lines = step_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    nproc = 0
    mem = ""
    chk = ""
    oldchk = ""
    route_lines: list[str] = []
    idx = 0
    nlines = len(raw_lines)
    while idx < nlines:
        ln = raw_lines[idx]
        s = ln.strip()
        if not s:
            if route_lines:
                idx += 1
                break
            idx += 1
            continue
        if not route_lines and s.startswith("%"):
            m = _RE_LINK0.match(s)
            if m:
                k = m.group(1).lower()
                v = (m.group(2) or "").strip()
                if k in ("nprocshared", "nproc"):
                    try:
                        nproc = int(v)
                    except ValueError as exc:
                        raise GDFTValidationError(f"Invalid %nproc value: {v!r}", field="nproc") from exc
                elif k == "mem":
                    mem = v
                elif k == "chk":
                    chk = v
                elif k == "oldchk":
                    oldchk = v
            idx += 1
            continue
        if s.startswith("#") or route_lines:
            route_lines.append(s)
            idx += 1
            continue
        raise GDFTValidationError(f"Unexpected line before route section: {s!r}", field="route")

    if not route_lines:
        raise GDFTValidationError("Missing Gaussian route section ('# ...')", field="route")
    route_str = " ".join(route_lines).strip()
    toks = _tokenize_route(route_str)
    if toks and toks[0].startswith("#"):
        first = toks[0].lstrip("#")
        if first.lower() in ("", "p", "n", "t"):
            toks = toks[1:]
        else:
            toks[0] = first

    method = ""
    basis = ""
    unres = False
    rohf = False
    opt = False
    opt_ts = False
    opt_calcfc = False
    opt_noeigen = False
    opt_verytight = False
    opt_maxit = 0
    tight = False
    freq = False
    raman = False
    freq_anharm = False
    force = False
    nstates = 0
    td_root = 0
    td_triplets = False
    td_5050 = False
    tda = False
    scrf = ""
    solvent = ""
    dispersion = ""
    nmr = False
    polar = False
    stable = False
    stable_opt = False
    counterpoise = 0
    pop_items: list[str] = []
    iops: list[str] = []
    nosymm = False
    scf_tight = False
    scf_qc = False
    scf_maxit = 0
    grid = ""
    cart = False
    density_fit = True
    cosx = False
    geom_check = False
    geom_allcheck = False
    temperature = 298.15
    pressure = 1.0
    freq_scale = 1.0
    use_gen = False
    use_genecp = False
    extra_keywords: list[str] = []

    for tok in toks:
        if "/" in tok and not tok.lower().startswith("iop("):
            m_part, b_part = tok.split("/", 1)
            method = m_part.strip()
            basis = b_part.strip()
            if basis.lower() == "gen":
                use_gen = True
            elif basis.lower() == "genecp":
                use_gen = True
                use_genecp = True
            continue
        key, opts = _parse_keyword_options(tok)
        if key == "sp":
            continue
        if key == "opt":
            opt = True
            for o in opts:
                ol = o.lower()
                if ol == "ts":
                    opt_ts = True
                elif ol in ("calcfc", "calcall"):
                    opt_calcfc = True
                elif ol == "noeigen" or ol == "noeigtest" or ol == "noeigentest":
                    opt_noeigen = True
                elif ol == "tight":
                    tight = True
                elif ol == "verytight":
                    opt_verytight = True
                    tight = True
                elif ol.startswith(("maxcycles=", "maxcycle=")):
                    opt_maxit = int(ol.split("=", 1)[1])
        elif key == "freq":
            freq = True
            for o in opts:
                ol = o.lower()
                if ol == "raman":
                    raman = True
                elif ol in ("anharm", "anharmonic", "vpt2"):
                    freq_anharm = True
        elif key == "force":
            force = True
        elif key in ("td", "tda", "cis"):
            if key in ("tda", "cis"):
                tda = True
            if nstates == 0:
                nstates = 3
            for o in opts:
                ol = o.lower()
                if ol.startswith("nstates="):
                    nstates = int(ol.split("=", 1)[1])
                elif ol.startswith("root="):
                    td_root = int(ol.split("=", 1)[1])
                elif ol in ("triplets", "triplet"):
                    td_triplets = True
                elif ol == "50-50":
                    td_5050 = True
        elif key == "scrf":
            scrf = "iefpcm"
            for o in opts:
                ol = o.lower()
                if ol in ("pcm", "iefpcm", "cpcm", "smd", "ddcosmo"):
                    scrf = "iefpcm" if ol == "pcm" else ol
                elif ol.startswith("solvent="):
                    solvent = o.split("=", 1)[1].strip()
        elif key == "empiricaldispersion":
            if opts:
                dispersion = opts[0].strip().lower()
        elif key == "nmr":
            nmr = True
        elif key == "polar":
            polar = True
        elif key == "stable":
            stable = True
            for o in opts:
                if o.lower() == "opt":
                    stable_opt = True
        elif key == "counterpoise":
            counterpoise = int(opts[0]) if opts else 2
        elif key in ("5d", "7f"):
            cart = False
        elif key in ("6d", "10f"):
            cart = True
        elif key == "gen":
            use_gen = True
            if not basis:
                basis = "Gen"
        elif key == "genecp":
            use_gen = True
            use_genecp = True
            if not basis:
                basis = "GenECP"
        elif key in ("densityfit", "denfit"):
            density_fit = True
        elif key == "nodensityfit":
            density_fit = False
        elif key in ("rijcosx", "cosx"):
            cosx = True
        elif key == "scf":
            for o in opts:
                ol = o.lower()
                if ol in ("tight", "verytight"):
                    scf_tight = True
                elif ol in ("qc", "xqc", "yqc"):
                    scf_qc = True
                elif ol.startswith(("maxcycle=", "maxcycles=")):
                    scf_maxit = int(ol.split("=", 1)[1])
        elif key == "pop":
            pop_items.extend(opts if opts else ["Full"])
        elif key == "iop":
            iops.extend(opts)
        elif key in ("nosymm", "nosymmetry"):
            nosymm = True
        elif key == "geom":
            for o in opts:
                ol = o.lower()
                if ol in ("check", "checkpoint"):
                    geom_check = True
                elif ol == "allcheck":
                    geom_check = True
                    geom_allcheck = True
        elif key in ("integral", "int"):
            for o in opts:
                ol = o.lower()
                if ol.startswith("grid="):
                    grid = o.split("=", 1)[1].strip()
                elif ol in _GRID_LEVELS:
                    grid = o.strip()
        elif key == "temperature" and opts:
            temperature = float(opts[0])
        elif key == "pressure" and opts:
            pressure = float(opts[0])
        elif key == "scale" and opts:
            freq_scale = float(opts[0])
        elif not method and (_is_known_method(tok) or key not in _ROUTE_CONTROL_KEYWORDS):
            method = tok
        else:
            extra_keywords.append(tok)

    prefix, _base_m = _strip_spin_prefix(method)
    if prefix == "u":
        unres = True
    elif prefix == "ro":
        rohf = True

    sections = _split_blank_sections(raw_lines[idx:])
    sec_i = 0

    if geom_allcheck:
        if prev is None:
            raise GDFTValidationError("Geom=AllCheck requires a previous Link1 step", field="geom")
        title = prev.title
        charge = prev.charge
        mult = prev.mult
        z = prev.z.copy()
        xyz_bohr = prev.xyz_bohr.copy()
        fragments = list(prev.fragments)
        ghosts = list(prev.ghosts)
        isotopes = list(prev.isotopes)
        basis_dict = dict(prev.basis_dict)
        ecp_dict = dict(prev.ecp_dict)
        gen_basis_text = prev.gen_basis_text
        gen_ecp_text = prev.gen_ecp_text
    else:
        title = " ".join(s.strip() for s in sections[sec_i]) if sec_i < len(sections) else "gdft calculation"
        if sec_i < len(sections):
            sec_i += 1
        if geom_check:
            if prev is None:
                raise GDFTValidationError("Geom=Check requires a previous Link1 step", field="geom")
            if sec_i < len(sections) and len(sections[sec_i]) == 1 and len(sections[sec_i][0].split()) == 2:
                cm_toks = sections[sec_i][0].split()
                charge, mult = int(cm_toks[0]), int(cm_toks[1])
                sec_i += 1
            else:
                charge, mult = prev.charge, prev.mult
            z = prev.z.copy()
            xyz_bohr = prev.xyz_bohr.copy()
            fragments = list(prev.fragments)
            ghosts = list(prev.ghosts)
            isotopes = list(prev.isotopes)
            basis_dict = dict(prev.basis_dict) if not use_gen else {}
            ecp_dict = dict(prev.ecp_dict) if not use_genecp else {}
            gen_basis_text = prev.gen_basis_text if not use_gen else ""
            gen_ecp_text = prev.gen_ecp_text if not use_genecp else ""
        else:
            if sec_i >= len(sections):
                raise GDFTValidationError("Missing molecule specification section", field="atom")
            mol_sec = sections[sec_i]
            sec_i += 1
            cm_toks = mol_sec[0].split()
            if len(cm_toks) < 2:
                raise GDFTValidationError(f"Invalid charge/multiplicity line: {mol_sec[0]!r}", field="charge")
            try:
                charge = int(cm_toks[0])
                mult = int(cm_toks[1])
            except ValueError as exc:
                raise GDFTValidationError(f"Invalid charge/multiplicity line: {mol_sec[0]!r}", field="charge") from exc
            atom_lines = [ln.strip() for ln in mol_sec[1:] if ln.strip()]
            if not atom_lines:
                raise GDFTValidationError("Molecule specification contains no atoms", field="atom")
            rows = [ln.split() for ln in atom_lines]
            z_list: list[int] = []
            fragments = []
            ghosts = []
            isotopes = []
            for parts in rows:
                zi, is_gh, frag, iso = _parse_atom_spec(parts[0])
                z_list.append(zi)
                ghosts.append(is_gh)
                fragments.append(frag)
                isotopes.append(iso)
            all_cart = all(_is_cartesian_row(r) for r in rows)
            if all_cart:
                coords_ang = np.zeros((len(rows), 3), dtype=np.float64)
                for i, r in enumerate(rows):
                    off = 2 if len(r) == 5 else 1
                    coords_ang[i, 0] = float(r[off])
                    coords_ang[i, 1] = float(r[off + 1])
                    coords_ang[i, 2] = float(r[off + 2])
            else:
                variables: dict[str, float] = {}
                while sec_i < len(sections) and _looks_like_var_section(sections[sec_i]):
                    variables.update(_parse_var_section(sections[sec_i]))
                    sec_i += 1
                coords_ang = _parse_zmatrix_coords(rows, variables)
            z = np.asarray(z_list, dtype=np.int32)
            xyz_bohr = coords_ang * _units.BOHR_PER_ANG
            basis_dict = {}
            ecp_dict = {}
            gen_basis_text = ""
            gen_ecp_text = ""

    if use_gen and sec_i < len(sections):
        basis_dict, gen_basis_text = _parse_gen_blocks(sections[sec_i])
        sec_i += 1
    if use_genecp and sec_i < len(sections):
        ecp_dict, gen_ecp_text = _parse_gen_blocks(sections[sec_i])
        sec_i += 1

    if mult > 1 and not rohf:
        unres = True

    work = 0
    if opt and freq:
        work = 3
    elif opt:
        work = 2
    elif freq:
        work = 1
    elif force:
        work = 4

    job = G16Job(
        natm=len(z),
        charge=charge,
        mult=mult,
        func=0,
        basis=basis,
        work=work,
        unres=unres,
        rohf=rohf,
        z=z,
        xyz_bohr=xyz_bohr,
        method=method,
        title=title or "gdft calculation",
        route=route_str,
        nproc=nproc,
        chk=chk,
        oldchk=oldchk,
        mem=mem,
        opt=opt,
        opt_ts=opt_ts,
        opt_calcfc=opt_calcfc,
        opt_noeigen=opt_noeigen,
        opt_verytight=opt_verytight,
        freq=freq,
        raman=raman,
        freq_anharm=freq_anharm,
        force=force,
        nstates=nstates,
        td_root=td_root,
        td_triplets=td_triplets,
        td_5050=td_5050,
        tda=tda,
        solvent=solvent,
        scrf=scrf,
        dispersion=dispersion,
        nmr=nmr,
        polar=polar,
        stable=stable,
        stable_opt=stable_opt,
        counterpoise=counterpoise,
        pop=",".join(pop_items),
        iops=iops,
        nosymm=nosymm,
        tight=tight,
        scf_tight=scf_tight,
        scf_qc=scf_qc,
        scf_maxit=scf_maxit,
        opt_maxit=opt_maxit,
        grid=grid,
        cart=cart,
        density_fit=density_fit,
        cosx=cosx,
        geom_check=geom_check,
        temperature=temperature,
        pressure=pressure,
        freq_scale=freq_scale,
        basis_dict=basis_dict,
        ecp_dict=ecp_dict,
        gen_basis_text=gen_basis_text,
        gen_ecp_text=gen_ecp_text,
        fragments=fragments,
        ghosts=ghosts,
        isotopes=isotopes,
        extra_keywords=extra_keywords,
        _raw_gjf=step_text,
        _dirty=False,
    )
    _validate_job(job)
    return job


def parse_gjf(gjf_text: str) -> list[G16Job]:
    """Parse a Gaussian .gjf string (including ``--Link1--`` multi-step jobs) into a list of G16Job objects."""
    if not isinstance(gjf_text, str) or not gjf_text.strip():
        raise GDFTValidationError("Gaussian .gjf input is empty", field="gjf")
    chunks: list[str] = []
    cur: list[str] = []
    for ln in gjf_text.splitlines():
        if _RE_LINK1.match(ln):
            if any(x.strip() for x in cur):
                chunks.append("\n".join(cur) + "\n")
            cur = []
        else:
            cur.append(ln)
    if any(x.strip() for x in cur):
        chunks.append("\n".join(cur) + "\n")
    if not chunks:
        raise GDFTValidationError("Gaussian .gjf input is empty", field="gjf")
    jobs: list[G16Job] = []
    prev: G16Job | None = None
    for chunk in chunks:
        job = _parse_single_step(chunk, prev)
        jobs.append(job)
        prev = job
    return jobs


def parse(gjf_text: str) -> G16Job:
    """Parse and strictly validate a Gaussian .gjf string into a mutable G16Job."""
    return parse_gjf(gjf_text)[0]


def _build_mf(job: G16Job, mol: Mole) -> _scf._SCFBase:
    """Instantiate and configure a gdft mean-field object (RHF/UHF/ROHF/RKS/UKS/ROKS) from a G16Job."""
    prefix, base_m = _strip_spin_prefix(job.method)
    is_unres = job.unres or prefix == "u" or (mol.spin != 0 and not job.rohf and prefix != "ro")
    is_ro = job.rohf or prefix == "ro"
    nt = max(0, job.nproc)

    if base_m in _HF_METHODS or base_m in _POST_HF_METHODS:
        if is_ro:
            mf: _scf._SCFBase = _scf.ROHF(mol, nthreads=nt)
        elif is_unres:
            mf = _scf.UHF(mol, nthreads=nt)
        else:
            mf = _scf.RHF(mol, nthreads=nt)
    elif base_m in _DDH_METHODS:
        from . import diel as _diel

        ddh_p = _diel.ddh_params(eps_inf=4.0, kind=_DDH_METHODS[base_m])
        xc_base = "blyp" if "lyp" in base_m else "svwn"
        mf = _dft.UKS(mol, xc=xc_base, nthreads=nt) if is_unres else _dft.RKS(mol, xc=xc_base, nthreads=nt)
        mf._ddh_params = ddh_p  # type: ignore[attr-defined]
    else:
        xc_name = _XC_ALIASES.get(base_m, base_m)
        if is_ro:
            mf = _dft.ROKS(mol, xc=xc_name, nthreads=nt)
        elif is_unres:
            mf = _dft.UKS(mol, xc=xc_name, nthreads=nt)
        else:
            mf = _dft.RKS(mol, xc=xc_name, nthreads=nt)

    if job.density_fit:
        mf = mf.density_fit()
    else:
        mf.with_df = False
    if job.cosx:
        mf = mf.COSX(True)
    if job.scf_qc:
        mf = mf.newton()
    if job.scf_maxit > 0:
        mf.max_cycle = job.scf_maxit
    if job.scf_tight:
        mf.conv_tol = 1e-9
    if job.nosymm:
        mf.nosymm = True
    if job.grid:
        lvl = _GRID_LEVELS.get(job.grid.lower())
        if lvl is not None:
            mf.grid_level = lvl
    if job.solvent or job.scrf:
        solv = job.solvent or "water"
        model = (job.scrf or "iefpcm").lower()
        if model == "cpcm":
            mf = mf.CPCM(solvent=solv)
        elif model == "smd":
            mf = mf.SMD(solvent=solv)
        elif model == "ddcosmo":
            mf = mf.DDCOSMO(solvent=solv)
        else:
            mf = mf.PCM(solvent=solv, method="IEFPCM")
    if job.dispersion:
        dl = job.dispersion.lower()
        if dl in ("gd3bj", "d3bj"):
            mf = mf.D3(bj=True)
        elif dl in ("gd3", "d3"):
            mf = mf.D3(bj=False)
        elif dl in ("gd4", "d4"):
            mf = mf.D4()
    return mf


def _fmt_orientation(mol: Mole) -> list[str]:
    """Format a Gaussian Standard orientation table from a Mole."""
    coords_ang = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    out = [
        "                         Standard orientation:                         ",
        " ---------------------------------------------------------------------",
        " Center     Atomic      Atomic             Coordinates (Angstroms)",
        " Number     Number       Type             X           Y           Z",
        " ---------------------------------------------------------------------",
    ]
    for i in range(mol.natm):
        out.append(
            f" {i + 1:6d} {int(z[i]):10d} {0:11d}    "
            f"{coords_ang[i, 0]:11.6f} {coords_ang[i, 1]:11.6f} {coords_ang[i, 2]:11.6f}"
        )
    out.append(" ---------------------------------------------------------------------")
    return out


def _fmt_forces(mol: Mole, grad_ha_bohr: np.ndarray) -> list[str]:
    """Format a Gaussian Forces (Hartrees/Bohr) table (Force = -dE/dR)."""
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    frc = -np.asarray(grad_ha_bohr, dtype=np.float64)
    out = [
        " -------------------------------------------------------------------",
        " Center     Atomic                   Forces (Hartrees/Bohr)",
        " Number     Number              X              Y              Z",
        " -------------------------------------------------------------------",
    ]
    for i in range(mol.natm):
        out.append(f" {i + 1:6d} {int(z[i]):8d}      {frc[i, 0]:14.9f} {frc[i, 1]:14.9f} {frc[i, 2]:14.9f}")
    out.append(" -------------------------------------------------------------------")
    fmax = float(np.max(np.abs(frc))) if frc.size else 0.0
    frms = float(np.sqrt(np.mean(frc * frc))) if frc.size else 0.0
    out.append(f" Cartesian Forces:  Max {fmax:11.9f} RMS {frms:11.9f}")
    return out


def _fmt_freqs(freqs_cm: np.ndarray, ir_int: np.ndarray | None, zpe: float) -> list[str]:
    """Format Gaussian Harmonic frequencies (cm**-1) blocks parsed by pgauss."""
    out = [" Harmonic frequencies (cm**-1), IR intensities (KM/Mole):"]
    n = len(freqs_cm)
    ir = ir_int if ir_int is not None and len(ir_int) == n else np.zeros(n, dtype=np.float64)
    for start in range(0, n, 3):
        end = min(start + 3, n)
        idx_str = "".join(f"{k + 1:23d}" for k in range(start, end))
        sym_str = "".join(f"{'A':>23s}" for _ in range(start, end))
        f_str = "".join(f"{float(freqs_cm[k]):11.4f}" + " " * 12 for k in range(start, end))
        ir_str = "".join(f"{float(ir[k]):11.4f}" + " " * 12 for k in range(start, end))
        out.append(idx_str)
        out.append(sym_str)
        out.append(f" Frequencies --  {f_str.rstrip()}")
        out.append(f" IR Inten    --  {ir_str.rstrip()}")
    if zpe > 0.0:
        out.append(f" Zero-point correction=                           {zpe:12.6f} (Hartree/Particle)")
    return out


def _fmt_td(exc_ha: np.ndarray, osc: np.ndarray, label: str = "Singlet-A", offset: int = 0) -> list[str]:
    """Format Gaussian Excited State lines from excitation energies (Ha) and oscillator strengths."""
    out: list[str] = []
    for i in range(len(exc_ha)):
        e_ha = float(exc_ha[i])
        e_ev = e_ha * _units.HARTREE_EV
        nm = (1.0e7 / (e_ha * _units.HARTREE_CM)) if e_ha > 1e-12 else 0.0
        f_val = float(osc[i]) if i < len(osc) else 0.0
        out.append(
            f" Excited State {offset + i + 1:3d}:   {label:10s} {e_ev:8.4f} eV  {nm:7.2f} nm  f={f_val:6.4f}  <S**2>=0.000"
        )
    return out


def _run_counterpoise(job: G16Job, mol: Mole) -> tuple[float, float, list[str]]:
    """Run Boys-Bernardi counterpoise correction across fragments using ghost basis functions."""
    frags = job.fragments
    if len(frags) != job.natm or len({f for f in frags if f > 0}) < 2:
        raise GDFTValidationError(
            "Counterpoise requires Fragment=1 and Fragment=2 atom tags",
            field="counterpoise",
        )
    unique_frags = sorted({f for f in frags if f > 0})
    mf_ab = _build_mf(job, mol).run()
    e_ab = float(mf_ab.e_tot)
    coords_ang = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    bsse_sum = 0.0
    frag_lines: list[str] = []
    for fid in unique_frags:
        atoms_ghost: list[tuple[str, tuple[float, float, float]]] = []
        atoms_mono: list[tuple[str, tuple[float, float, float]]] = []
        for i in range(job.natm):
            sym = ELEMENTS[int(z[i])]
            pt = (float(coords_ang[i, 0]), float(coords_ang[i, 1]), float(coords_ang[i, 2]))
            if frags[i] == fid:
                atoms_ghost.append((sym, pt))
                atoms_mono.append((sym, pt))
            else:
                atoms_ghost.append((f"ghost:{sym}", pt))
        mol_gh = Mole(
            atom=atoms_ghost,
            basis=mol.basis,
            ecp=mol.ecp,
            charge=0,
            spin=0,
            unit="Angstrom",
            cart=job.cart,
        ).build()
        mol_mo = Mole(
            atom=atoms_mono,
            basis=mol.basis,
            ecp=mol.ecp,
            charge=0,
            spin=0,
            unit="Angstrom",
            cart=job.cart,
        ).build()
        e_gh = float(_build_mf(job, mol_gh).kernel())
        e_mo = float(_build_mf(job, mol_mo).kernel())
        bsse_sum += e_mo - e_gh
        frag_lines.append(f" Fragment {fid}: E(monomer) = {e_mo:16.10f}  E(ghost) = {e_gh:16.10f}")
    e_cp = e_ab + bsse_sum
    frag_lines.append(f" Counterpoise: corrected energy = {e_cp:18.12f}")
    frag_lines.append(f" Counterpoise: BSSE energy =      {bsse_sum:18.12f}")
    return e_cp, bsse_sum, frag_lines


def _eckart_modes(mol: Mole, hess_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Eckart-projected mass-weighted normal modes (nmode, 3*natm), frequencies (cm^-1), and masses (amu)."""
    natm = mol.natm
    nx = 3 * natm
    masses = np.asarray(mol.atom_mass_list(), dtype=np.float64)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    xyz = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    com = np.sum(masses[:, None] * xyz, axis=0) / float(np.sum(masses))
    r = xyz - com[None, :]

    basis_tr: list[np.ndarray] = []
    for axis in range(3):
        v = np.zeros(nx, dtype=np.float64)
        v[axis::3] = np.sqrt(masses)
        basis_tr.append(v)
    for axis in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        rot = np.cross(r, e[None, :]) * np.sqrt(masses)[:, None]
        v = rot.reshape(nx)
        if float(np.linalg.norm(v)) > 1e-8:
            basis_tr.append(v)

    q_tr, _ = np.linalg.qr(np.column_stack(basis_tr))
    keep_cols = [k for k in range(q_tr.shape[1]) if float(np.linalg.norm(q_tr[:, k])) > 1e-8]
    q_tr = q_tr[:, keep_cols]
    proj = np.eye(nx, dtype=np.float64) - q_tr @ q_tr.T

    hmw = np.asarray(hess_2d, dtype=np.float64) / np.outer(sqrt_m, sqrt_m)
    hmw = 0.5 * (hmw + hmw.T)
    h_proj = proj @ hmw @ proj
    h_proj = 0.5 * (h_proj + h_proj.T)
    evals, evecs = np.linalg.eigh(h_proj)

    # Filter out the translational/rotational zero-eigenvalue modes by overlap with q_tr
    tr_overlap = np.sum((q_tr.T @ evecs) ** 2, axis=0)
    vib_idx = [i for i in range(nx) if tr_overlap[i] < 0.5]
    nmode = len(vib_idx)
    modes = np.zeros((nmode, nx), dtype=np.float64)
    wnum = np.zeros(nmode, dtype=np.float64)
    scale_cm = _units.HARTREE_CM / math.sqrt(_units.AMU_ME)
    for k, idx in enumerate(vib_idx):
        modes[k] = evecs[:, idx]
        ev = float(evals[idx])
        wnum[k] = math.sqrt(ev) * scale_cm if ev >= 0.0 else -math.sqrt(-ev) * scale_cm
    return modes, wnum, masses


def _run_vpt2(mf: _scf._SCFBase, hess_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute semi-diagonal VPT2 anharmonic frequencies and ZPE (cm^-1) via libgdft gdft_vpt2_finalize."""
    from ._bridge import require_lib_gdft

    modes, wnum, masses = _eckart_modes(mf.mol, hess_2d)
    nmode = len(wnum)
    if nmode <= 0:
        return None
    xyz0 = np.asarray(mf.mol.atom_coords(unit="Bohr"), dtype=np.float64)
    g0 = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64).reshape(-1)
    sqrt_m_amu = np.repeat(np.sqrt(masses), 3)
    w_proj = modes / (sqrt_m_amu[None, :] * math.sqrt(_units.AMU_ME))
    g0_q = w_proj @ g0

    f3 = np.zeros((nmode, nmode), dtype=np.float64)
    f4 = np.zeros((nmode, nmode), dtype=np.float64)
    dq_dimless = 0.05
    wmin_cm = 10.0

    def _eval_grad(coords_bohr: np.ndarray) -> np.ndarray:
        m_disp = mf.mol.set_geom_(coords_bohr, unit="Bohr", inplace=False)
        mf_disp = mf._clone_cfg()
        mf_disp.mol = m_disp
        mf_disp.kernel()
        return np.asarray(mf_disp.nuc_grad_method().kernel(), dtype=np.float64).reshape(-1)

    for i in range(nmode):
        wi_cm = float(wnum[i])
        if wi_cm < wmin_cm:
            continue
        wi = wi_cm / _units.HARTREE_CM
        dq = dq_dimless / math.sqrt(wi * _units.AMU_ME)
        step = (dq * modes[i] / sqrt_m_amu).reshape(-1, 3)
        gp = _eval_grad(xyz0 + step)
        gm = _eval_grad(xyz0 - step)
        gp_q = w_proj @ gp
        gm_q = w_proj @ gm
        d2q = dq * math.sqrt(_units.AMU_ME)
        f3[:, i] = (gp_q + gm_q - 2.0 * g0_q) / (d2q * d2q)
        f4[i, i] = (gp_q[i] - gm_q[i] - 2.0 * wi * wi * d2q) / (d2q * d2q * d2q / 3.0)

    wnum_c = np.ascontiguousarray(wnum, dtype=np.float64)
    f3_c = np.ascontiguousarray(f3, dtype=np.float64)
    f4_c = np.ascontiguousarray(f4, dtype=np.float64)
    anharm = np.zeros(nmode, dtype=np.float64)
    azpe = ctypes.c_double(0.0)
    rc = require_lib_gdft().gdft_vpt2_finalize(
        None,
        int(nmode),
        wnum_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f3_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f4_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        anharm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(azpe),
    )
    if rc != 0:
        return None
    return wnum, anharm, float(azpe.value)


def _run_pm7(job: G16Job, mol: Mole) -> tuple[float, bool, int, np.ndarray | None, np.ndarray | None]:
    """Run compiled C11 PM7 via libgdft gdft_nddo_run without libgdft_g16 orchestration."""
    from . import _ffi as ffi
    from ._bridge import require_lib_gdft
    from ._intor import get_blas_ptr

    natm = mol.natm
    z_arr = np.ascontiguousarray(mol.atom_charges(), dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    c_job = ffi.gdft_job()
    c_job.natm = int(natm)
    c_job.charge = int(job.charge)
    c_job.smult = int(job.mult)
    c_job.unres = 1 if (job.unres or job.mult > 1) else 0
    c_job.nthreads = max(1, job.nproc) if job.nproc > 0 else 1
    c_job.nddo = 1
    c_job.bl = get_blas_ptr(mol)
    c_job.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    c_job.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    res = ffi.gdft_res()
    grad_buf: np.ndarray | None = None
    work = ffi.GDFT_SP
    if job.force:
        grad_buf = np.zeros((natm, 3), dtype=np.float64)
        res.grad = grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        work = ffi.GDFT_FORCE
    rc = require_lib_gdft().gdft_nddo_run(ctypes.byref(c_job), work, None, ctypes.byref(res))
    if rc != 0:
        raise GDFTError("PM7 C11 NDDO execution failed", code=ffi.GDFT_ERR_RUNTIME)
    return float(res.energy), not bool(res.scf_unconv), int(res.iters or 1), grad_buf, None


def _run_step(job: G16Job, prev_mol: Mole | None = None) -> tuple[str, float | None, bool, np.ndarray, Mole]:
    """Execute a single G16Job via the PySCF-style gdft Python library and return Gaussian log text."""
    t0 = time.perf_counter()
    mol = prev_mol.copy() if (job.geom_check and prev_mol is not None) else job.to_mol()
    if job.geom_check and prev_mol is not None:
        job.xyz_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        job.z = np.asarray(mol.atom_charges(), dtype=np.int32)
        job.natm = mol.natm

    _, base_m = _strip_spin_prefix(job.method)
    method_label = job.method.upper() or "HF"
    lines: list[str] = [
        " Entering Gaussian System (gdft thin Python wrapper)",
        " ******************************************",
        f" {job.route or job._build_route()}",
        " ----------------------------------------------------------------------",
        f" {job.title}",
        " ----------------------------------------------------------------------",
        " Symbolic Z-matrix:",
        f" Charge = {job.charge:2d} Multiplicity = {job.mult:d}",
        *_fmt_orientation(mol),
    ]

    e_tot: float | None = None
    converged = False
    freqs_cm = np.zeros(0, dtype=np.float64)

    if base_m in _SEMI_SUPPORTED:
        from . import semiempirical as _semi

        xtb = _semi.GFN2XTB(mol, nthreads=max(0, job.nproc))
        e_val = float(xtb.kernel())
        converged = bool(xtb.converged)
        e_tot = e_val
        lines.append(f" SCF Done:  E(GFN2-xTB) =  {e_val:18.12f}     A.U. after    1 cycles")
        dip = xtb.dip_moment(unit="Debye")
        tot_d = float(np.linalg.norm(dip))
        lines.append(" Dipole moment (field-independent basis, Debye):")
        lines.append(f"    X= {dip[0]:10.4f}    Y= {dip[1]:10.4f}    Z= {dip[2]:10.4f}  Tot= {tot_d:10.4f}")
        if job.force:
            g = xtb.nuc_grad_method().kernel()
            lines.extend(_fmt_forces(mol, g))
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        if converged:
            lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    if base_m in _SEMI_PM7:
        e_val, converged, n_cyc, grad_arr, _ = _run_pm7(job, mol)
        e_tot = e_val
        lines.append(f" SCF Done:  E(PM7) =  {e_val:18.12f}     A.U. after {n_cyc:4d} cycles")
        if grad_arr is not None:
            lines.extend(_fmt_forces(mol, grad_arr))
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        if converged:
            lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    if job.counterpoise >= 2:
        e_cp, _, cp_lines = _run_counterpoise(job, mol)
        e_tot = e_cp
        converged = True
        lines.append(f" SCF Done:  E({method_label}) =  {e_cp:18.12f}     A.U. after    1 cycles")
        lines.extend(cp_lines)
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    mf = _build_mf(job, mol)

    if job.opt or job.opt_ts:
        fmax = 1.5e-5 if job.opt_verytight else (1.5e-4 if job.tight else 0.0)
        opt_obj = _geomopt.Optimizer(
            mf,
            ts=job.opt_ts,
            max_steps=job.opt_maxit if job.opt_maxit > 0 else 100,
            fmax=fmax,
            calcfc=1 if job.opt_calcfc else 0,
            root=job.td_root,
            root_tda=job.tda,
        )
        mol = opt_obj.kernel()
        converged = bool(opt_obj.converged)
        e_tot = float(opt_obj.e_tot)
        lines.append(f" SCF Done:  E({method_label}) =  {e_tot:18.12f}     A.U. after {opt_obj.nsteps:4d} cycles")
        if opt_obj.grad is not None:
            lines.extend(_fmt_forces(mol, opt_obj.grad))
        if converged:
            lines.append(" Optimization completed.")
        lines.extend(_fmt_orientation(mol))
        mf = _build_mf(job, mol)

    e_scf = float(mf.kernel())
    converged = bool(mf.converged) if not (job.opt or job.opt_ts) else (converged and bool(mf.converged))
    e_tot = e_scf
    n_cyc = int(getattr(mf, "iters", 1) or 1)
    lines.append(f" SCF Done:  E({method_label}) =  {e_scf:18.12f}     A.U. after {n_cyc:4d} cycles")

    if job.stable:
        stab_flag, stab_eig = mf.stability(opt=job.stable_opt)
        lines.append(f" Wavefunction stability: status={stab_flag} lowest_eig={stab_eig:12.6f}")
        if job.stable_opt:
            e_tot = float(mf.e_tot)

    mp_obj: _mp.MP2 | None = None
    if base_m == "mp2":
        mp_obj = _mp.MP2(mf).run()
        e_tot = float(mp_obj.e_tot)
        lines.append(f" E2 = {float(mp_obj.e_corr):18.10E} EUMP2 = {e_tot:18.12f}")
    elif base_m == "ccsd":
        cc_obj = _cc.CCSD(mf).run()
        e_tot = float(cc_obj.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m in ("ccsd(t)", "ccsdt"):
        cc_obj = _cc.CCSD(mf).run()
        e_t = float(cc_obj.ccsd_t())
        e_tot = float(cc_obj.e_tot) + e_t
        lines.append(f" E(CORR) = {float(cc_obj.e_tot):18.12f}")
        lines.append(f" CCSD(T)= {e_tot:18.12f}")
    elif base_m == "mp3":
        post = _cc.MP3(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m == "mp4":
        post = _cc.MP4(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m in ("mp4(sdq)", "mp4sdq"):
        post = _cc.MP4SDQ(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m == "cisd":
        post = _cc.CISD(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m == "qcisd":
        post = _cc.QCISD(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")
    elif base_m in ("qcisd(t)", "qcisdt"):
        post = _cc.QCISDT(mf).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(CORR) = {e_tot:18.12f}")

    dip = mf.dip_moment(unit="Debye", verbose=0)
    tot_d = float(np.linalg.norm(dip))
    lines.append(" Dipole moment (field-independent basis, Debye):")
    lines.append(f"    X= {dip[0]:10.4f}    Y= {dip[1]:10.4f}    Z= {dip[2]:10.4f}  Tot= {tot_d:10.4f}")

    pop_low = job.pop.lower()
    if pop_low:
        pop_tokens = [p.strip() for p in pop_low.split(",") if p.strip()]
        if "boys" in pop_tokens or "lmo" in pop_tokens:
            mo_c = np.asarray(mf.mo_coeff, dtype=np.float64)
            mo_o = np.asarray(mf.mo_occ, dtype=np.float64)
            if mo_c.ndim == 3:
                c_occ = mo_c[0][:, mo_o[0] > 0.5]
            else:
                c_occ = mo_c[:, mo_o > 0.5]
            if c_occ.shape[1] > 0:
                _lo.Boys(mol, c_occ).kernel()
                lines.append(f" Foster-Boys localization completed for {c_occ.shape[1]} occupied orbitals.")
        if "dielectric" in pop_tokens:
            pol_t = mf.Polarizability().kernel()
            alpha_iso = float(np.trace(pol_t) / 3.0)
            vol_bohr3 = max(50.0, float(mol.natm) * 45.0)
            eps_rpa = 1.0 + (4.0 * math.pi * alpha_iso / vol_bohr3)
            lines.append(f" Molecular volume = {vol_bohr3:12.4f} bohr^3")
            lines.append(f" Static RPA dielectric constant = {eps_rpa:12.6f}")
        prop_flags = 0
        from . import _ffi as ffi

        if "hirshfeld" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_HIRSH
        if "cm5" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_CM5
        if "nbo" in pop_tokens or "npa" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_NBO
        if "chelpg" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_CHELPG
        if "mk" in pop_tokens or "merzkollman" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_MK
        if prop_flags:
            Properties(mf, flags=prop_flags).kernel()
            lines.append(f" Population analysis ({job.pop}) completed.")

    td_obj: _tdscf._TDBase | None = None
    if job.nstates > 0:
        lines.append(" Excitation energies and oscillator strengths:")
        td_cls = _tdscf.TDA if job.tda else (_tdscf.TDHF if base_m in _HF_METHODS else _tdscf.TDDFT)
        if job.td_5050:
            td_s = td_cls(mf, nstates=job.nstates, singlet=True, triplet=False).run()
            td_t = td_cls(mf, nstates=job.nstates, singlet=False, triplet=True).run()
            lines.extend(_fmt_td(td_s.e, td_s.osc, label="Singlet-A", offset=0))
            lines.extend(_fmt_td(td_t.e, td_t.osc, label="Triplet-A", offset=len(td_s.e)))
            td_obj = td_s
        else:
            td_obj = td_cls(
                mf,
                nstates=job.nstates,
                singlet=not job.td_triplets,
                triplet=job.td_triplets,
            ).run()
            lbl = "Triplet-A" if job.td_triplets else "Singlet-A"
            lines.extend(_fmt_td(td_obj.e, td_obj.osc, label=lbl, offset=0))

    if job.force:
        if mp_obj is not None:
            grad_arr = mp_obj.nuc_grad_method().kernel()
        elif td_obj is not None and job.td_root > 0:
            grad_arr = td_obj.nuc_grad_method(state=job.td_root).kernel()
        else:
            grad_arr = mf.nuc_grad_method().kernel()
        lines.extend(_fmt_forces(mol, grad_arr))

    if job.freq or job.raman or job.freq_anharm:
        if mp_obj is not None:
            hess = mp_obj.Hessian(temp_k=job.temperature, press_atm=job.pressure).run()
        elif td_obj is not None and job.td_root > 0:
            hess = td_obj.Hessian(state=job.td_root, temp_k=job.temperature, press_atm=job.pressure).run()
        else:
            hess = mf.Hessian(temp_k=job.temperature, press_atm=job.pressure).run()
        raw_f = (
            np.asarray(hess.freq_cm, dtype=np.float64) if hess.freq_cm is not None else np.zeros(0, dtype=np.float64)
        )
        freqs_cm = raw_f * float(job.freq_scale)
        lines.extend(_fmt_freqs(freqs_cm, hess.ir_int, float(hess.zpe)))
        if job.freq_anharm and hess.hess_2d is not None:
            vpt2 = _run_vpt2(mf, hess.hess_2d)
            if vpt2 is not None:
                harm_w, anharm_w, azpe_cm = vpt2
                lines.append("")
                lines.append(" Anharmonic Frequencies (cm**-1):")
                for k in range(len(anharm_w)):
                    lines.append(
                        f"   Mode {k + 1:4d}:   Harm = {float(harm_w[k]):10.4f}   Anharm = {float(anharm_w[k]):10.4f}"
                    )
                lines.append(f" Anharmonic Zero-Point Energy = {azpe_cm:12.4f} cm**-1")

    if job.nmr:
        nmr_iso = mf.NMR().kernel()
        lines.append(" SCF GIAO Magnetic shielding tensor (ppm):")
        for i, val in enumerate(nmr_iso):
            sym = ELEMENTS[int(mol.atom_charges()[i])]
            lines.append(f" {i + 1:4d}  {sym:2s}    Isotropic = {float(val):10.4f}")

    if job.polar:
        pol = mf.Polarizability().kernel()
        iso_p = float(np.trace(pol) / 3.0)
        lines.append(f" Isotropic polarizability for W=    0.000000: {iso_p:12.6f} Bohr**3.")

    elapsed = time.perf_counter() - t0
    lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
    lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
    if converged:
        lines.append(" Normal termination of Gaussian 16.")
    return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol


def _execute_jobs(jobs: list[G16Job]) -> G16Result:
    """Execute one or more linked G16Job steps and assemble a G16Result."""
    log_parts: list[str] = []
    last_e: float | None = None
    all_conv = True
    last_freqs = np.zeros(0, dtype=np.float64)
    prev_mol: Mole | None = None
    for idx, job in enumerate(jobs):
        if idx > 0:
            log_parts.append(" --Link1--\n")
        step_log, e_tot, conv, freqs, prev_mol = _run_step(job, prev_mol=prev_mol)
        log_parts.append(step_log)
        last_e = e_tot
        all_conv = all_conv and conv
        if freqs.size > 0:
            last_freqs = freqs
    full_log = "".join(log_parts)
    parsed = _pgauss.parse_log(full_log)
    return G16Result(
        job=jobs[-1],
        log=full_log,
        e_tot=last_e,
        converged=all_conv,
        frequencies=last_freqs,
        _parsed=parsed,
    )


def eval_mem(gjf_text: str) -> str:
    """Validate and execute a Gaussian .gjf string strictly in memory, returning the log text."""
    jobs = parse_gjf(gjf_text)
    return _execute_jobs(jobs).log


def run(gjf_or_job: str | G16Job) -> G16Result:
    """Validate and execute a G16Job or raw Gaussian .gjf string in memory."""
    if isinstance(gjf_or_job, G16Job):
        return gjf_or_job.run()
    jobs = parse_gjf(gjf_or_job)
    return _execute_jobs(jobs)


def to_mol(gjf_or_job: str | G16Job) -> Mole:
    """Convert a G16Job or Gaussian .gjf string into a composable gdft.gto.Mole."""
    j = gjf_or_job if isinstance(gjf_or_job, G16Job) else parse(gjf_or_job)
    return j.to_mol()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for the thin Python ``g16`` wrapper (``g16 [input.gjf] [output.log]``)."""
    ap = argparse.ArgumentParser(
        prog="g16",
        description="Thin Gaussian 16 .gjf front end backed by the gdft quantum chemistry library.",
    )
    ap.add_argument("input", nargs="?", default="-", help="Input .gjf file path, or '-' for stdin.")
    ap.add_argument("output", nargs="?", default="-", help="Output .log file path, or '-' for stdout.")
    args = ap.parse_args(argv)
    if args.input == "-":
        gjf_text = sys.stdin.read()
    else:
        with open(args.input, encoding="utf-8") as fh:
            gjf_text = fh.read()
    try:
        res = run(gjf_text)
    except (GDFTError, GDFTValidationError) as exc:
        sys.stderr.write(f"g16 error: {exc}\n")
        return 1
    if args.output == "-":
        sys.stdout.write(res.log)
    else:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(res.log)
    return 0 if res.converged else 1


__all__ = ["G16Job", "G16Result", "eval_mem", "main", "parse", "parse_gjf", "run", "to_mol"]
