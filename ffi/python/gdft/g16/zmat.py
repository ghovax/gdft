"""Cartesian and Z-matrix geometry parsers for Gaussian 16 inputs."""

from __future__ import annotations

import math
import re

import numpy as np

from .._bridge import ELEMENTS
from ..errors import GDFTValidationError

_SYM_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in enumerate(ELEMENTS) if z > 0}
_SYM_TO_Z["BQ"] = 0
_SYM_TO_Z["X"] = 0

_RE_ATOM_TAG = re.compile(r"^([A-Za-z]{1,2}|\d+)(?:\(([^)]*)\))?$")


def _split_comma_top(text: str) -> list[str]:
    """Split text on commas outside balanced parentheses."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                out.append(item)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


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
            try:
                i1 = int(parts[1]) - 1
            except ValueError as exc:
                raise GDFTValidationError(f"Invalid Z-matrix atom index {parts[1]!r}", field="zmatrix") from exc
            r = _resolve_zmat_val(parts[2], variables)
            if i1 != 0:
                raise GDFTValidationError("Z-matrix atom 2 must reference atom 1", field="zmatrix")
            coords[1] = coords[0] + np.array([0.0, 0.0, r], dtype=np.float64)
        elif idx == 2:
            if len(parts) < 5:
                raise GDFTValidationError("Malformed Z-matrix line 3", field="zmatrix")
            try:
                i1 = int(parts[1]) - 1
                i2 = int(parts[3]) - 1
            except ValueError as exc:
                raise GDFTValidationError("Invalid Z-matrix atom index on line 3", field="zmatrix") from exc
            r = _resolve_zmat_val(parts[2], variables)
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
            try:
                i1 = int(parts[1]) - 1
                i2 = int(parts[3]) - 1
                i3 = int(parts[5]) - 1
            except ValueError as exc:
                raise GDFTValidationError(f"Invalid Z-matrix atom index on line {idx + 1}", field="zmatrix") from exc
            r = _resolve_zmat_val(parts[2], variables)
            ang = _resolve_zmat_val(parts[4], variables)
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
