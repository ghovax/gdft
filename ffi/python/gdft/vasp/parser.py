r"""Pure-Python VASP input and pseudopotential parsers (``INCAR``, ``POSCAR``, ``CONTCAR``, ``KPOINTS``, ``POTCAR``).

All lattice vectors and Cartesian coordinates in :class:`Poscar` are stored in Angstrom (:math:`\text{\AA}`),
reciprocal wavevectors in :math:`\text{\AA}^{-1}`, and ``POTCAR`` energies in electronvolts (:math:`\mathrm{eV}`),
matching native VASP file conventions. Conversion to atomic units (bohr, Hartree) occurs at the
``gdft.pbc.pw`` execution boundary in :mod:`gdft.vasp.runner`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import _ffi as ffi
from ..errors import GDFTValidationError

_REPEAT_RE = re.compile(r"^(\d+)\*(.+)$")
_FORTRAN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_TOKEN_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")

_STRING_INCAR_TAGS = frozenset(
    {
        "SYSTEM",
        "GGA",
        "METAGGA",
        "PREC",
        "ALGO",
        "LREAL",
        "PSTRESS_UNIT",
        "PRECFOCK",
        "AEXX_TYPE",
    }
)

_BOOL_TRUE = frozenset({".TRUE.", "TRUE", "T"})
_BOOL_FALSE = frozenset({".FALSE.", "FALSE", "F"})


@dataclass
class Poscar:
    r"""Parsed VASP ``POSCAR`` / ``CONTCAR`` crystal structure.

    Attributes
    ----------
    comment : str
        Title line from the top of the file.
    scale : float
        Effective positive linear scaling factor applied to raw lattice vectors.
    lattice : np.ndarray
        Lattice matrix of shape ``(3, 3)`` in Angstrom (row vectors :math:`\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3`).
    symbols : list[str]
        Ordered unique species symbols (as listed in the ``POSCAR`` header).
    counts : list[int]
        Number of atoms per species corresponding to ``symbols``.
    atom_symbols : list[str]
        Expanded per-atom element symbols of length ``natm``.
    positions : np.ndarray
        Cartesian atomic positions of shape ``(natm, 3)`` in Angstrom.
    frac_positions : np.ndarray
        Fractional (direct) coordinates of shape ``(natm, 3)``.
    direct : bool
        ``True`` if input coordinates were specified in ``Direct`` mode, ``False`` for ``Cartesian``.
    selective_dynamics : np.ndarray | None
        Optional boolean mask of shape ``(natm, 3)`` where ``True`` denotes a free coordinate
        and ``False`` denotes a frozen coordinate.
    velocities : np.ndarray | None
        Optional atomic velocities of shape ``(natm, 3)`` in :math:`\text{\AA}/\mathrm{fs}`
        (Cartesian) or fractional velocity units.
    velocities_direct : bool
        ``True`` if ``velocities`` were supplied in ``Direct`` units.
    """

    comment: str
    scale: float
    lattice: np.ndarray
    symbols: list[str]
    counts: list[int]
    atom_symbols: list[str]
    positions: np.ndarray
    frac_positions: np.ndarray
    direct: bool = True
    selective_dynamics: np.ndarray | None = None
    velocities: np.ndarray | None = None
    velocities_direct: bool = False

    @property
    def natm(self) -> int:
        """Total number of atoms in the cell."""
        return len(self.atom_symbols)

    @property
    def volume(self) -> float:
        r"""Cell volume :math:`\Omega = |\det(\mathbf{A})|` in :math:`\text{\AA}^3`."""
        return float(abs(np.linalg.det(self.lattice)))


@dataclass
class Kpoints:
    r"""Parsed VASP ``KPOINTS`` Brillouin-zone sampling specification.

    Attributes
    ----------
    comment : str
        Comment line from the ``KPOINTS`` header.
    mode : str
        Canonical mode: ``"automatic"``, ``"gamma"``, ``"monkhorst-pack"``, ``"line"``, or ``"explicit"``.
    mesh : tuple[int, int, int] | None
        Uniform grid divisions :math:`(N_1, N_2, N_3)` for Gamma or Monkhorst-Pack modes.
    shift : tuple[float, float, float]
        Optional grid shift :math:`(s_1, s_2, s_3)`.
    length : float | None
        Subdivision length :math:`R_k` in Angstrom for ``Automatic`` mode.
    kpts : np.ndarray | None
        Explicit or interpolated k-points of shape ``(nk, 3)``.
    weights : np.ndarray | None
        Corresponding k-point weights of shape ``(nk,)``.
    cartesian : bool
        ``True`` if explicit/line k-points are in Cartesian coordinates (:math:`2\pi/a`),
        ``False`` for reciprocal (fractional) coordinates.
    line_segments : list[tuple[np.ndarray, np.ndarray, str, str]] | None
        Start/end endpoints and labels for ``Line-mode`` band paths.
    n_per_segment : int | None
        Number of k-points per segment in ``Line-mode``.
    """

    comment: str
    mode: str
    mesh: tuple[int, int, int] | None = None
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    length: float | None = None
    kpts: np.ndarray | None = None
    weights: np.ndarray | None = None
    cartesian: bool = False
    line_segments: list[tuple[np.ndarray, np.ndarray, str, str]] | None = None
    n_per_segment: int | None = None


@dataclass
class PotcarChannel:
    """Single angular-momentum projector channel from a ``POTCAR`` ``Description`` table."""

    l: int
    e_ref: float
    typ: int
    rcut: float
    typ2: int | None = None
    rcut2: float | None = None


@dataclass
class PotcarNonlocalPart:
    r"""Non-local Kleinman-Bylander / PAW projector block for one angular-momentum channel :math:`l`.

    Attributes
    ----------
    l : int
        Angular momentum quantum number :math:`l`.
    nproj : int
        Number of radial projectors in this channel.
    rmax_proj : float
        Maximum projector radius in Angstrom.
    dij0 : np.ndarray
        Symmetric bare non-local strength matrix :math:`D_{ij}^0` of shape ``(nproj, nproj)``.
    beta_q : np.ndarray
        Reciprocal-space projector form factors :math:`\beta_i(q)` of shape ``(nproj, ngrid_q)``.
    beta_r : np.ndarray
        Real-space projector functions :math:`\beta_i(r)` of shape ``(nproj, ngrid_r)``.
    """

    l: int
    nproj: int
    rmax_proj: float
    dij0: np.ndarray
    beta_q: np.ndarray
    beta_r: np.ndarray


@dataclass
class PotcarPawRadial:
    r"""All-electron and pseudized radial datasets from a ``POTCAR`` ``PAW radial sets`` section.

    Attributes
    ----------
    nmax : int
        Number of logarithmic radial grid points.
    rmax : float
        Maximum radial grid coordinate.
    step_h : float
        Logarithmic grid step parameter :math:`h`.
    aug_charges : np.ndarray
        Non-spherical / spherical augmentation charge multipoles :math:`Q_{ij}`.
    rgrid : np.ndarray
        Radial mesh :math:`r_k` in bohr.
    ae_pot : np.ndarray
        All-electron radial potential :math:`V_{\mathrm{AE}}(r)`.
    core_rho : np.ndarray
        All-electron core charge density :math:`n_c(r)`.
    tau_core : np.ndarray
        Core kinetic energy density :math:`\tau_c(r)`.
    ps_pot_val : np.ndarray
        Valence-only pseudo-potential :math:`\tilde{V}_{\mathrm{val}}(r)`.
    ps_core_rho : np.ndarray
        Pseudized partial core charge density :math:`\tilde{n}_c(r)`.
    ps_waves : list[np.ndarray]
        List of pseudized partial waves :math:`\tilde{\phi}_i(r)`.
    ae_waves : list[np.ndarray]
        List of all-electron partial waves :math:`\phi_i(r)`.
    """

    nmax: int = 0
    rmax: float = 0.0
    step_h: float = 0.0
    aug_charges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    rgrid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    ae_pot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    core_rho: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    tau_core: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    ps_pot_val: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    ps_core_rho: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    ps_waves: list[np.ndarray] = field(default_factory=list)
    ae_waves: list[np.ndarray] = field(default_factory=list)


@dataclass
class PotcarSpecies:
    r"""Complete parsed representation of a single species dataset in a VASP ``POTCAR`` file.

    Stores all metadata, reciprocal-space local potential :math:`v_{\mathrm{loc}}(q)`,
    partial core densities, non-local projectors :math:`\beta(q)` / :math:`D_{ij}^0`, and
    PAW radial datasets in ``float64`` arrays ready for direct consumption by C11 plane-wave solvers.
    """

    header: str
    titel: str = ""
    element: str = ""
    variant: str = ""
    vrhfin: str = ""
    lexch: str = ""
    zval: float = 0.0
    pomass: float = 0.0
    enmax: float = 0.0
    enmin: float = 0.0
    eaug: float = 0.0
    eatom: float = 0.0
    lpaw: bool = False
    lultra: bool = False
    rcloc: float = 0.0
    rcore: float = 0.0
    rwigs: float = 0.0
    dexc: float = 0.0
    rmax: float = 0.0
    raug: float = 0.0
    rdep: float = 0.0
    rdept: float = 0.0
    atomic_config: list[tuple[int, int, float, float]] = field(default_factory=list)
    channels: list[PotcarChannel] = field(default_factory=list)
    v_loc_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    v_loc_qmax: float = 0.0
    core_charge_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    tau_core_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    atomic_ps_rho_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nonlocal_parts: list[PotcarNonlocalPart] = field(default_factory=list)
    paw_radial: PotcarPawRadial | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _strip_incar_comment(line: str) -> str:
    """Strip inline ``#`` or ``!`` comments from an ``INCAR`` line."""
    out: list[str] = []
    in_quote: str | None = None
    for ch in line:
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            out.append(ch)
        elif ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
        elif ch in ("#", "!"):
            break
        else:
            out.append(ch)
    return "".join(out)


def _parse_scalar_token(tok: str, *, key: str = "") -> Any:
    """Parse a single ``INCAR`` value token into bool, int, float, or str."""
    up = tok.upper()
    if up in (".TRUE.", "TRUE"):
        return True
    if up in (".FALSE.", "FALSE"):
        return False
    if key not in _STRING_INCAR_TAGS:
        if up == "T":
            return True
        if up == "F":
            return False
    if _INT_RE.match(tok):
        return int(tok)
    if _FORTRAN_FLOAT_RE.match(tok):
        return float(tok.replace("D", "E").replace("d", "e"))
    return tok


def parse_incar(text: str) -> dict[str, Any]:
    r"""Parse a VASP ``INCAR`` string into a dictionary keyed by uppercase tag names.

    Supports ``#`` and ``!`` full-line or inline comments, ``;``-separated multiple
    statements per line, ``.TRUE.``/``.FALSE.``/``T``/``F`` booleans, Fortran ``D``-exponent
    floats, and ``N*val`` repeat syntax (for example ``MAGMOM = 60*0.6``).

    Parameters
    ----------
    text : str
        Raw ``INCAR`` file text.

    Returns
    -------
    dict[str, Any]
        Mapping of canonical uppercase VASP tags to parsed Python scalars, lists, or strings.
    """
    tags: dict[str, Any] = {}
    for raw_line in text.splitlines():
        cleaned = _strip_incar_comment(raw_line).strip()
        if not cleaned:
            continue
        for stmt in cleaned.split(";"):
            stmt = stmt.strip()
            if not stmt or "=" not in stmt:
                continue
            key_raw, val_raw = stmt.split("=", 1)
            key = key_raw.strip().upper()
            val_str = val_raw.strip()
            if not key or not val_str:
                continue
            if key == "SYSTEM":
                tags[key] = val_str.strip("\"'")
                continue
            tokens = val_str.split()
            expanded: list[Any] = []
            has_repeat = False
            for tok in tokens:
                m = _REPEAT_RE.match(tok)
                if m:
                    has_repeat = True
                    count = int(m.group(1))
                    item = _parse_scalar_token(m.group(2), key=key)
                    expanded.extend([item] * count)
                else:
                    expanded.append(_parse_scalar_token(tok, key=key))
            if not expanded:
                continue
            if len(expanded) == 1 and not has_repeat:
                tags[key] = expanded[0]
            else:
                tags[key] = expanded
    return tags


_NUM_START = frozenset("0123456789+-.")


def _fromstring_fortran(chunk: str) -> np.ndarray:
    """Parse whitespace-separated Fortran/C float block via C-backed ``np.fromstring``."""
    if not chunk:
        return np.zeros(0, dtype=np.float64)
    if "D" in chunk or "d" in chunk:
        chunk = chunk.replace("D", "E").replace("d", "e")
    return np.fromstring(chunk, sep=" ", dtype=np.float64)


def _parse_floats_from_lines(lines: Sequence[str], start: int, count: int) -> tuple[np.ndarray, int]:
    """Read ``count`` float64 numbers across consecutive lines starting at ``start``."""
    if count <= 0:
        return np.zeros(0, dtype=np.float64), start
    idx = start
    nlines = len(lines)
    tok_count = 0
    while idx < nlines and tok_count < count:
        tok_count += len(lines[idx].split())
        idx += 1
    arr = _fromstring_fortran(" ".join(lines[start:idx]))
    if arr.size >= count:
        return np.ascontiguousarray(arr[:count], dtype=np.float64), idx
    vals: list[float] = []
    idx = start
    while idx < nlines and len(vals) < count:
        for tok in _FLOAT_TOKEN_RE.findall(lines[idx]):
            vals.append(float(tok.replace("D", "E").replace("d", "e")))
            if len(vals) == count:
                break
        idx += 1
    return np.asarray(vals, dtype=np.float64), idx


def _canonical_element(token: str) -> str:
    """Extract canonical chemical element symbol from a ``POTCAR`` variant like ``Ba_sv`` or ``H.5``."""
    head = token.strip().split("_", 1)[0]
    head = head.split(".", 1)[0]
    head = re.sub(r"[^A-Za-z]", "", head)
    if not head:
        return ""
    if len(head) == 1:
        return head.upper()
    return head[0].upper() + head[1:].lower()


def parse_poscar(text: str, *, species: Sequence[str] | None = None) -> Poscar:
    r"""Parse a VASP4 or VASP5 ``POSCAR`` / ``CONTCAR`` string into a :class:`Poscar`.

    Handles positive linear scaling factors and negative target-volume scaling factors,
    optional ``Selective dynamics`` flags (``T``/``F``), ``Direct`` and ``Cartesian``
    coordinate blocks, and optional atomic velocity blocks.

    Parameters
    ----------
    text : str
        Raw ``POSCAR`` or ``CONTCAR`` text.
    species : Sequence[str] | None, optional
        Fallback element symbols for VASP4 files lacking a species header line.

    Returns
    -------
    Poscar
        Parsed structure with both Cartesian (Angstrom) and fractional coordinates.
    """
    lines = text.splitlines()
    if len(lines) < 8:
        raise GDFTValidationError("POSCAR has fewer than 8 lines", code=ffi.GDFT_ERR_PARAM, field="poscar")

    comment = lines[0].strip()
    scale_toks = lines[1].split()
    if not scale_toks:
        raise GDFTValidationError("POSCAR missing scaling factor on line 2", code=ffi.GDFT_ERR_PARAM, field="poscar")
    raw_scale = float(scale_toks[0].replace("D", "E").replace("d", "e"))

    lat_raw = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        parts = lines[2 + i].split()
        if len(parts) < 3:
            raise GDFTValidationError(
                f"POSCAR lattice vector {i + 1} has fewer than 3 components",
                code=ffi.GDFT_ERR_PARAM,
                field="poscar",
            )
        lat_raw[i] = [float(p.replace("D", "E").replace("d", "e")) for p in parts[:3]]

    vol_raw = abs(float(np.linalg.det(lat_raw)))
    if vol_raw <= 1.0e-15:
        raise GDFTValidationError(
            "POSCAR lattice vectors are linearly dependent", code=ffi.GDFT_ERR_PARAM, field="poscar"
        )

    if raw_scale < 0.0:
        eff_scale = (abs(raw_scale) / vol_raw) ** (1.0 / 3.0)
    else:
        eff_scale = raw_scale
    lattice = np.ascontiguousarray(lat_raw * eff_scale, dtype=np.float64)

    idx = 5
    toks5 = lines[idx].split()
    if not toks5:
        raise GDFTValidationError("POSCAR missing species/count line", code=ffi.GDFT_ERR_PARAM, field="poscar")

    # Distinguish VASP5 (symbols on line 6, counts on line 7) vs VASP4 (counts on line 6)
    if all(_INT_RE.match(t) for t in toks5):
        counts = [int(t) for t in toks5]
        if species is not None:
            symbols = [str(s) for s in species]
            if len(symbols) != len(counts):
                raise GDFTValidationError(
                    "VASP4 species list length does not match counts",
                    code=ffi.GDFT_ERR_PARAM,
                    field="species",
                )
        else:
            symbols = [f"X{i + 1}" for i in range(len(counts))]
        idx += 1
    else:
        symbols = [_canonical_element(t) or t for t in toks5]
        idx += 1
        if idx >= len(lines):
            raise GDFTValidationError("POSCAR missing atom counts line", code=ffi.GDFT_ERR_PARAM, field="poscar")
        counts = [int(t) for t in lines[idx].split()]
        if len(counts) != len(symbols):
            raise GDFTValidationError(
                "POSCAR species and count lists have different lengths",
                code=ffi.GDFT_ERR_PARAM,
                field="poscar",
            )
        idx += 1

    atom_symbols: list[str] = []
    for sym, cnt in zip(symbols, counts, strict=True):
        atom_symbols.extend([sym] * cnt)
    natm = len(atom_symbols)

    if idx >= len(lines):
        raise GDFTValidationError("POSCAR missing coordinate mode line", code=ffi.GDFT_ERR_PARAM, field="poscar")

    has_sd = False
    mode_line = lines[idx].strip()
    if mode_line and mode_line[0].lower() == "s":
        has_sd = True
        idx += 1
        if idx >= len(lines):
            raise GDFTValidationError(
                "POSCAR missing coordinate mode line after Selective dynamics",
                code=ffi.GDFT_ERR_PARAM,
                field="poscar",
            )
        mode_line = lines[idx].strip()

    if not mode_line:
        raise GDFTValidationError("POSCAR coordinate mode line is empty", code=ffi.GDFT_ERR_PARAM, field="poscar")
    first_ch = mode_line[0].lower()
    if first_ch == "d":
        direct = True
    elif first_ch in ("c", "k"):
        direct = False
    else:
        raise GDFTValidationError(
            f"unrecognized POSCAR coordinate mode '{mode_line}'",
            code=ffi.GDFT_ERR_PARAM,
            field="poscar",
        )
    idx += 1

    if idx + natm > len(lines):
        raise GDFTValidationError(
            f"POSCAR truncated at atom {len(lines) - idx + 1} of {natm}",
            code=ffi.GDFT_ERR_PARAM,
            field="poscar",
        )
    atom_slice = lines[idx : idx + natm]
    sd_mask = np.ones((natm, 3), dtype=bool) if has_sd else None
    coords: np.ndarray | None = None
    if not has_sd and natm > 0:
        cand_flat = _fromstring_fortran(" ".join(atom_slice))
        if cand_flat.size == 3 * natm:
            coords = cand_flat.reshape(natm, 3)
    if coords is None:
        tok_rows: list[list[str]] = []
        for i, ln in enumerate(atom_slice):
            parts = ln.split()
            if len(parts) < 3:
                raise GDFTValidationError(
                    f"POSCAR atom {i + 1} has fewer than 3 coordinates",
                    code=ffi.GDFT_ERR_PARAM,
                    field="poscar",
                )
            tok_rows.append(parts)
            if has_sd and sd_mask is not None:
                if len(parts) >= 6:
                    sd_mask[i] = [parts[3 + d].upper().startswith("T") for d in range(3)]
                else:
                    sd_mask[i] = [True, True, True]
        coords = (
            _fromstring_fortran(" ".join(f"{r[0]} {r[1]} {r[2]}" for r in tok_rows)).reshape(natm, 3)
            if natm > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
    idx += natm

    if direct:
        frac_positions = np.ascontiguousarray(coords, dtype=np.float64)
        positions = np.ascontiguousarray(frac_positions @ lattice, dtype=np.float64)
    else:
        positions = np.ascontiguousarray(coords * eff_scale, dtype=np.float64)
        frac_positions = np.ascontiguousarray(positions @ np.linalg.inv(lattice), dtype=np.float64)

    # Optional velocities block
    velocities: np.ndarray | None = None
    velocities_direct = False
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines):
        vel_header = lines[idx].strip()
        if vel_header and vel_header[0].lower() in ("c", "k", "d"):
            velocities_direct = vel_header[0].lower() == "d"
            idx += 1
        # Check if next natm lines contain 3 floats each
        if idx + natm <= len(lines) and natm > 0:
            vel_slice = lines[idx : idx + natm]
            if all(ln.lstrip() and ln.lstrip()[0] in _NUM_START for ln in vel_slice):
                cand_flat = _fromstring_fortran(" ".join(vel_slice))
                if cand_flat.size == 3 * natm:
                    velocities = cand_flat.reshape(natm, 3)

    return Poscar(
        comment=comment,
        scale=eff_scale,
        lattice=lattice,
        symbols=symbols,
        counts=counts,
        atom_symbols=atom_symbols,
        positions=positions,
        frac_positions=frac_positions,
        direct=direct,
        selective_dynamics=sd_mask,
        velocities=velocities,
        velocities_direct=velocities_direct,
    )


def write_poscar(
    poscar: Poscar | np.ndarray,
    *,
    symbols: Sequence[str] | None = None,
    positions: np.ndarray | None = None,
    selective_dynamics: np.ndarray | None = None,
    velocities: np.ndarray | None = None,
    direct: bool = True,
    vasp5: bool = True,
    comment: str | None = None,
) -> str:
    r"""Serialize a :class:`Poscar` (or lattice/symbols/positions) to VASP ``POSCAR`` / ``CONTCAR`` text.

    Parameters
    ----------
    poscar : Poscar | np.ndarray
        Either a :class:`Poscar` instance or a ``(3, 3)`` lattice array in Angstrom.
    symbols : Sequence[str] | None, optional
        Per-atom element symbols (required when ``poscar`` is a raw lattice array).
    positions : np.ndarray | None, optional
        Cartesian positions of shape ``(natm, 3)`` in Angstrom (required when ``poscar`` is a raw lattice array).
    selective_dynamics : np.ndarray | None, optional
        Optional boolean mask of shape ``(natm, 3)``.
    velocities : np.ndarray | None, optional
        Optional velocities of shape ``(natm, 3)``.
    direct : bool, default=True
        Write ``Direct`` fractional coordinates if ``True``, else ``Cartesian`` coordinates.
    vasp5 : bool, default=True
        Include the VASP5 element-symbol header line.
    comment : str | None, optional
        Override title line.

    Returns
    -------
    str
        Formatted ``POSCAR`` / ``CONTCAR`` text.
    """
    if isinstance(poscar, Poscar):
        lat = np.asarray(poscar.lattice, dtype=np.float64)
        atom_syms = list(poscar.atom_symbols)
        pos_cart = np.asarray(poscar.positions, dtype=np.float64)
        pos_frac = np.asarray(poscar.frac_positions, dtype=np.float64)
        sd = poscar.selective_dynamics if selective_dynamics is None else np.asarray(selective_dynamics, dtype=bool)
        vel = poscar.velocities if velocities is None else np.asarray(velocities, dtype=np.float64)
        vel_dir = poscar.velocities_direct
        title = poscar.comment if comment is None else comment
        spec_syms = list(poscar.symbols)
        spec_cnts = list(poscar.counts)
    else:
        lat = np.asarray(poscar, dtype=np.float64).reshape(3, 3)
        if symbols is None or positions is None:
            raise GDFTValidationError(
                "symbols and positions are required when passing a raw lattice",
                code=ffi.GDFT_ERR_PARAM,
                field="poscar",
            )
        atom_syms = [str(s) for s in symbols]
        pos_cart = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        pos_frac = pos_cart @ np.linalg.inv(lat)
        sd = None if selective_dynamics is None else np.asarray(selective_dynamics, dtype=bool)
        vel = None if velocities is None else np.asarray(velocities, dtype=np.float64)
        vel_dir = False
        title = "gdft.vasp" if comment is None else comment
        # Group contiguous runs of identical symbols
        spec_syms = []
        spec_cnts = []
        for s in atom_syms:
            if spec_syms and spec_syms[-1] == s:
                spec_cnts[-1] += 1
            else:
                spec_syms.append(s)
                spec_cnts.append(1)

    out: list[str] = [
        title or "gdft.vasp",
        "   1.00000000000000",
    ]
    for i in range(3):
        out.append(f"  {lat[i, 0]:20.14f} {lat[i, 1]:20.14f} {lat[i, 2]:20.14f}")
    if vasp5:
        out.append("   " + "  ".join(f"{s:>4s}" for s in spec_syms))
    out.append("   " + "  ".join(f"{c:>4d}" for c in spec_cnts))
    if sd is not None:
        out.append("Selective dynamics")
    out.append("Direct" if direct else "Cartesian")

    coords = pos_frac if direct else pos_cart
    for i in range(len(atom_syms)):
        row = f"  {coords[i, 0]:18.14f} {coords[i, 1]:18.14f} {coords[i, 2]:18.14f}"
        if sd is not None:
            flags = "  ".join("T" if sd[i, d] else "F" for d in range(3))
            row = f"{row}   {flags}"
        out.append(row)

    if vel is not None:
        out.append("Direct" if vel_dir else "Cartesian")
        for i in range(len(atom_syms)):
            out.append(f"  {vel[i, 0]:18.12e} {vel[i, 1]:18.12e} {vel[i, 2]:18.12e}")

    return "\n".join(out) + "\n"


def parse_kpoints(text: str) -> Kpoints:
    r"""Parse a VASP ``KPOINTS`` string into a :class:`Kpoints` specification.

    Supports Automatic (``A``), Gamma-centered (``G``), Monkhorst-Pack (``M``/``Monk``),
    Line-mode (``L``), and explicit weighted k-point lists (including pymatgen-generated
    ``KPOINTS`` files with or without a trailing shift line).

    Parameters
    ----------
    text : str
        Raw ``KPOINTS`` file text.

    Returns
    -------
    Kpoints
        Parsed Brillouin-zone sampling specification.
    """
    raw_lines = text.splitlines()
    if len(raw_lines) < 3:
        raise GDFTValidationError("KPOINTS has fewer than 3 lines", code=ffi.GDFT_ERR_PARAM, field="kpoints")

    comment = raw_lines[0].strip()
    n_tok = raw_lines[1].strip().split()
    if not n_tok:
        raise GDFTValidationError("KPOINTS missing k-point count on line 2", code=ffi.GDFT_ERR_PARAM, field="kpoints")
    nk_header = int(n_tok[0])
    mode_line = raw_lines[2].strip()
    if not mode_line:
        raise GDFTValidationError("KPOINTS missing mode on line 3", code=ffi.GDFT_ERR_PARAM, field="kpoints")
    mch = mode_line[0].lower()

    if mch == "a":
        if len(raw_lines) < 4 or not raw_lines[3].strip():
            raise GDFTValidationError(
                "KPOINTS Automatic mode missing length R_k", code=ffi.GDFT_ERR_PARAM, field="kpoints"
            )
        length = float(raw_lines[3].strip().split()[0])
        return Kpoints(comment=comment, mode="automatic", length=length)

    if mch in ("g", "m") and nk_header == 0:
        if len(raw_lines) < 4:
            raise GDFTValidationError("KPOINTS mesh line missing", code=ffi.GDFT_ERR_PARAM, field="kpoints")
        mparts = raw_lines[3].split()
        if len(mparts) < 3:
            raise GDFTValidationError("KPOINTS mesh must have 3 integers", code=ffi.GDFT_ERR_PARAM, field="kpoints")
        mesh = (int(mparts[0]), int(mparts[1]), int(mparts[2]))
        shift = (0.0, 0.0, 0.0)
        if len(raw_lines) >= 5 and raw_lines[4].strip():
            sparts = raw_lines[4].split()
            if len(sparts) >= 3 and all(_FORTRAN_FLOAT_RE.match(p) for p in sparts[:3]):
                shift = (float(sparts[0]), float(sparts[1]), float(sparts[2]))
        mode_name = "gamma" if mch == "g" else "monkhorst-pack"
        return Kpoints(comment=comment, mode=mode_name, mesh=mesh, shift=shift)

    if mch == "l":
        n_per = max(nk_header, 2)
        if len(raw_lines) < 5:
            raise GDFTValidationError(
                "KPOINTS Line-mode missing coordinate system or endpoints", code=ffi.GDFT_ERR_PARAM, field="kpoints"
            )
        coord_line = raw_lines[3].strip()
        cartesian = bool(coord_line) and coord_line[0].lower() in ("c", "k")
        endpoints: list[tuple[np.ndarray, str]] = []
        for ln in raw_lines[4:]:
            s = ln.strip()
            if not s:
                continue
            label = ""
            if "!" in s:
                s, lbl = s.split("!", 1)
                label = lbl.strip()
            parts = s.split()
            if len(parts) < 3:
                continue
            vec = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
            if not label and len(parts) > 3:
                label = parts[3]
            endpoints.append((vec, label))
        if len(endpoints) < 2 or len(endpoints) % 2 != 0:
            raise GDFTValidationError(
                "KPOINTS Line-mode requires pairs of endpoint k-points",
                code=ffi.GDFT_ERR_PARAM,
                field="kpoints",
            )
        segments: list[tuple[np.ndarray, np.ndarray, str, str]] = []
        k_list: list[np.ndarray] = []
        for i in range(0, len(endpoints), 2):
            k0, l0 = endpoints[i]
            k1, l1 = endpoints[i + 1]
            segments.append((k0, k1, l0, l1))
            for j in range(n_per):
                t = j / float(n_per - 1) if n_per > 1 else 0.0
                k_list.append((1.0 - t) * k0 + t * k1)
        kpts = np.asarray(k_list, dtype=np.float64)
        weights = np.full(len(kpts), 1.0 / max(len(kpts), 1), dtype=np.float64)
        return Kpoints(
            comment=comment,
            mode="line",
            kpts=kpts,
            weights=weights,
            cartesian=cartesian,
            line_segments=segments,
            n_per_segment=n_per,
        )

    # Explicit weighted k-points
    if nk_header <= 0:
        raise GDFTValidationError(
            f"unrecognized KPOINTS header (nk={nk_header}, mode='{mode_line}')",
            code=ffi.GDFT_ERR_PARAM,
            field="kpoints",
        )
    cartesian = mch in ("c", "k")
    kpts_arr = np.zeros((nk_header, 3), dtype=np.float64)
    wgts_arr = np.zeros(nk_header, dtype=np.float64)
    found = 0
    for ln in raw_lines[3:]:
        s = _strip_incar_comment(ln).strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        kpts_arr[found] = [float(parts[0]), float(parts[1]), float(parts[2])]
        wgts_arr[found] = float(parts[3])
        found += 1
        if found == nk_header:
            break
    if found < nk_header:
        raise GDFTValidationError(
            f"KPOINTS explicit mode expected {nk_header} k-points, found {found}",
            code=ffi.GDFT_ERR_PARAM,
            field="kpoints",
        )
    return Kpoints(
        comment=comment,
        mode="explicit",
        kpts=kpts_arr,
        weights=wgts_arr,
        cartesian=cartesian,
    )


def _parse_psctr_params(lines: Sequence[str], sp: PotcarSpecies) -> None:
    """Extract key-value metadata from the ``parameters from PSCTR`` block of a ``POTCAR``."""
    for ln in lines:
        s = ln.strip()
        if not s or "=" not in s:
            continue
        # Split semicolon-separated assignments like "POMASS = 28.085; ZVAL = 4.000 mass and valenz"
        for part in s.split(";"):
            part = part.strip()
            if "=" not in part:
                continue
            k_raw, v_raw = part.split("=", 1)
            key = k_raw.strip().upper()
            val = v_raw.strip()
            sp.params[key] = val
            if key == "TITEL":
                sp.titel = val
                toks = val.split()
                if len(toks) >= 2:
                    sp.variant = toks[1]
                    sp.element = _canonical_element(toks[1])
            elif key == "VRHFIN":
                sp.vrhfin = val
                if not sp.element and ":" in val:
                    sp.element = _canonical_element(val.split(":", 1)[0])
            elif key == "LEXCH":
                sp.lexch = val.split()[0].upper() if val.split() else ""
            elif key == "ZVAL":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.zval = float(m.group(0))
            elif key == "POMASS":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.pomass = float(m.group(0))
            elif key == "ENMAX":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.enmax = float(m.group(0))
            elif key == "ENMIN":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.enmin = float(m.group(0))
            elif key == "EAUG":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.eaug = float(m.group(0))
            elif key == "EATOM":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.eatom = float(m.group(0))
            elif key == "LPAW":
                tok = val.split()[0].upper() if val.split() else "F"
                sp.lpaw = tok in _BOOL_TRUE
            elif key == "LULTRA":
                tok = val.split()[0].upper() if val.split() else "F"
                sp.lultra = tok in _BOOL_TRUE
            elif key == "RCLOC":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rcloc = float(m.group(0))
            elif key == "RCORE":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rcore = float(m.group(0))
            elif key == "RWIGS":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rwigs = float(m.group(0))
            elif key == "DEXC":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.dexc = float(m.group(0))
            elif key == "RMAX":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rmax = float(m.group(0))
            elif key == "RAUG":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.raug = float(m.group(0))
            elif key == "RDEP":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rdep = float(m.group(0))
            elif key == "RDEPT":
                m = _FLOAT_TOKEN_RE.search(val)
                if m:
                    sp.rdept = float(m.group(0))


def _collect_floats_until(lines: Sequence[str], start: int, stop_markers: Sequence[str]) -> tuple[np.ndarray, int]:
    """Collect all float lines from ``lines[start:]`` until a non-numeric line or stop marker."""
    _ = stop_markers
    idx = start
    n = len(lines)
    num_start = _NUM_START
    while idx < n:
        s = lines[idx].lstrip()
        if not s:
            idx += 1
            continue
        if s[0] not in num_start:
            break
        idx += 1
    if idx <= start:
        return np.zeros(0, dtype=np.float64), idx
    arr = _fromstring_fortran(" ".join(lines[start:idx]))
    return arr, idx


_POTCAR_ALPHA_LINE_RE = re.compile(r"^[ \t]*[A-Za-z]", re.MULTILINE)


def _slice_floats_until_alpha(block: str, pos: int) -> tuple[np.ndarray, int]:
    """Parse all consecutive numeric lines starting at byte offset ``pos`` via C-regex + ``np.fromstring``."""
    m = _POTCAR_ALPHA_LINE_RE.search(block, pos)
    end = m.start() if m else len(block)
    chunk = block[pos:end]
    if not chunk or not chunk.strip():
        return np.zeros(0, dtype=np.float64), end
    return _fromstring_fortran(chunk), end


def _next_line(block: str, pos: int) -> tuple[str, int]:
    """Return ``(line, next_pos)`` starting at ``pos`` without splitting the whole document."""
    nl = block.find("\n", pos)
    if nl < 0:
        return block[pos:], len(block)
    return block[pos:nl], nl + 1


def _parse_single_potcar(block: str) -> PotcarSpecies:
    """Parse one species block (between ``End of Dataset`` markers) from a VASP ``POTCAR``."""
    n = len(block)
    pos = 0
    header = ""
    while pos < n:
        ln, pos = _next_line(block, pos)
        st = ln.strip()
        if st:
            header = st
            break
    if not header:
        raise GDFTValidationError("empty POTCAR species block", code=ffi.GDFT_ERR_PARAM, field="potcar")

    sp = PotcarSpecies(header=header)
    htoks = header.split()
    if len(htoks) >= 2:
        sp.variant = htoks[1]
        sp.element = _canonical_element(htoks[1])
    elif htoks:
        sp.variant = htoks[0]
        sp.element = _canonical_element(htoks[0])

    # Line after header is zval in standard VASP POTCAR
    if pos < n:
        ln2, pos2 = _next_line(block, pos)
        m = _FLOAT_TOKEN_RE.search(ln2)
        if m:
            sp.zval = float(m.group(0))
            pos = pos2

    # Parse PSCTR header block (only a few dozen lines at the top of each species)
    low_head_end = block.find("local part", pos)
    if low_head_end < 0:
        low_head_end = block.lower().find("local part", pos)
    head_slice = block[pos:low_head_end] if low_head_end >= 0 else block[pos:]
    head_lines = head_slice.splitlines()
    psctr_start = -1
    psctr_end = -1
    for idx_h, hln in enumerate(head_lines):
        low_h = hln.strip().lower()
        if "parameters from psctr" in low_h:
            psctr_start = idx_h + 1
        elif "end of psctr-controll" in low_h or "end of psctr-control" in low_h:
            psctr_end = idx_h
            break
    if psctr_start >= 0:
        end_i = psctr_end if psctr_end > psctr_start else len(head_lines)
        _parse_psctr_params(head_lines[psctr_start:end_i], sp)

    # Parse Atomic configuration and Description from header lines
    ih = 0
    nh = len(head_lines)
    while ih < nh:
        low_h = head_lines[ih].strip().lower()
        if low_h.startswith("atomic configuration"):
            ih += 1
            if ih < nh and head_lines[ih].split() and _INT_RE.match(head_lines[ih].split()[0]):
                n_cfg = int(head_lines[ih].split()[0])
                ih += 1
                if ih < nh and head_lines[ih].split() and not _INT_RE.match(head_lines[ih].split()[0]):
                    ih += 1
                for _ in range(n_cfg):
                    if ih >= nh:
                        break
                    toks = head_lines[ih].split()
                    if len(toks) >= 5 and _INT_RE.match(toks[0]) and _INT_RE.match(toks[1]):
                        sp.atomic_config.append((int(toks[0]), int(toks[1]), float(toks[4]), float(toks[3])))
                    elif len(toks) >= 4 and _INT_RE.match(toks[0]) and _INT_RE.match(toks[1]):
                        sp.atomic_config.append((int(toks[0]), int(toks[1]), float(toks[3]), float(toks[2])))
                    ih += 1
                continue
        if low_h == "description":
            ih += 1
            if ih < nh and ("rcut" in head_lines[ih].lower() or "typ" in head_lines[ih].lower()):
                ih += 1
            while ih < nh:
                toks = head_lines[ih].split()
                if not toks or not _INT_RE.match(toks[0]):
                    break
                if len(toks) >= 4:
                    l_val = int(toks[0])
                    e_ref = float(toks[1])
                    typ = int(toks[2])
                    rcut = float(toks[3])
                    typ2 = int(toks[4]) if len(toks) >= 6 and _INT_RE.match(toks[4]) else None
                    rcut2 = float(toks[5]) if len(toks) >= 6 else None
                    sp.channels.append(PotcarChannel(l=l_val, e_ref=e_ref, typ=typ, rcut=rcut, typ2=typ2, rcut2=rcut2))
                ih += 1
            continue
        ih += 1

    # Fast C-regex scan of large numeric sections from raw string (zero splitlines on data!)
    pos = low_head_end if low_head_end >= 0 else n
    while pos < n:
        ln, next_p = _next_line(block, pos)
        s = ln.strip()
        if not s:
            pos = next_p
            continue
        low = s.lower()

        if low == "local part":
            pos = next_p
            if pos < n:
                qln, qnext = _next_line(block, pos)
                qs = qln.strip()
                if _FORTRAN_FLOAT_RE.match(qs):
                    sp.v_loc_qmax = float(qs.replace("D", "E").replace("d", "e"))
                    pos = qnext
            sp.v_loc_q, pos = _slice_floats_until_alpha(block, pos)
            continue

        if low.startswith("core charge-density (partial)"):
            sp.core_charge_q, pos = _slice_floats_until_alpha(block, next_p)
            continue

        if low.startswith("kinetic energy density (partial)"):
            sp.tau_core_q, pos = _slice_floats_until_alpha(block, next_p)
            continue

        if low.startswith("atomic pseudo charge-density"):
            sp.atomic_ps_rho_q, pos = _slice_floats_until_alpha(block, next_p)
            continue

        if low == "non local part":
            pos = next_p
            while pos < n:
                nln, nnext = _next_line(block, pos)
                s_nl = nln.strip()
                if not s_nl:
                    pos = nnext
                    continue
                low_nl = s_nl.lower()
                if low_nl.startswith(("paw radial sets", "end of dataset")):
                    break
                if low_nl == "non local part":
                    pos = nnext
                    continue
                toks = s_nl.split()
                if len(toks) >= 3 and _INT_RE.match(toks[0]) and _INT_RE.match(toks[1]):
                    l_ch = int(toks[0])
                    nproj = int(toks[1])
                    rmax_proj = float(toks[2].replace("D", "E").replace("d", "e"))
                    pos = nnext
                    dij_flat, pos = _slice_floats_until_alpha(block, pos)
                    dij0 = (
                        dij_flat[: nproj * nproj].reshape(nproj, nproj)
                        if dij_flat.size >= nproj * nproj
                        else np.zeros((nproj, nproj), dtype=np.float64)
                    )
                    beta_q_list: list[np.ndarray] = []
                    beta_r_list: list[np.ndarray] = []
                    for _ in range(nproj):
                        while pos < n:
                            bln, bnext = _next_line(block, pos)
                            blow = bln.strip().lower()
                            if "reciprocal space part" in blow:
                                bq, pos = _slice_floats_until_alpha(block, bnext)
                                beta_q_list.append(bq)
                                break
                            if blow.startswith(("paw radial sets", "non local part", "end of dataset")):
                                break
                            pos = bnext
                        while pos < n:
                            bln, bnext = _next_line(block, pos)
                            blow = bln.strip().lower()
                            if "real space part" in blow:
                                br, pos = _slice_floats_until_alpha(block, bnext)
                                beta_r_list.append(br)
                                break
                            if blow.startswith(
                                ("reciprocal space part", "non local part", "paw radial sets", "end of dataset")
                            ):
                                break
                            pos = bnext
                    nq_len = max((len(x) for x in beta_q_list), default=0)
                    nr_len = max((len(x) for x in beta_r_list), default=0)
                    beta_q = np.zeros((nproj, nq_len), dtype=np.float64)
                    beta_r = np.zeros((nproj, nr_len), dtype=np.float64)
                    for p_i, arr in enumerate(beta_q_list):
                        beta_q[p_i, : len(arr)] = arr
                    for p_i, arr in enumerate(beta_r_list):
                        beta_r[p_i, : len(arr)] = arr
                    sp.nonlocal_parts.append(
                        PotcarNonlocalPart(
                            l=l_ch,
                            nproj=nproj,
                            rmax_proj=rmax_proj,
                            dij0=dij0,
                            beta_q=beta_q,
                            beta_r=beta_r,
                        )
                    )
                    continue
                pos = nnext
            continue

        if low.startswith("paw radial sets"):
            paw = PotcarPawRadial()
            pos = next_p
            if pos < n:
                pln, pnext = _next_line(block, pos)
                toks = pln.split()
                if len(toks) >= 3 and _INT_RE.match(toks[0]):
                    paw.nmax = int(toks[0])
                    paw.rmax = float(toks[1].replace("D", "E").replace("d", "e"))
                    paw.step_h = float(toks[2].replace("D", "E").replace("d", "e"))
                    pos = pnext
            while pos < n:
                pln, pnext = _next_line(block, pos)
                low_p = pln.strip().lower()
                if low_p.startswith("end of dataset"):
                    pos = pnext
                    break
                if low_p.startswith("augmentation charges"):
                    paw.aug_charges, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p == "grid":
                    paw.rgrid, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith("aepotential"):
                    paw.ae_pot, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith("core charge-density (pseudized)"):
                    paw.ps_core_rho, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith("core charge-density"):
                    paw.core_rho, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith(("kinetic energy-density", "mkinetic energy-density")):
                    paw.tau_core, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith("pspotential valence only"):
                    paw.ps_pot_val, pos = _slice_floats_until_alpha(block, pnext)
                    continue
                if low_p.startswith("pseudo wavefunction"):
                    arr, pos = _slice_floats_until_alpha(block, pnext)
                    paw.ps_waves.append(arr)
                    continue
                if low_p.startswith("ae wavefunction"):
                    arr, pos = _slice_floats_until_alpha(block, pnext)
                    paw.ae_waves.append(arr)
                    continue
                pos = pnext
            sp.paw_radial = paw
            continue

        pos = next_p

    return sp


def parse_potcar(text: str) -> list[PotcarSpecies]:
    r"""Parse a single- or multi-species concatenated VASP ``POTCAR`` file string.

    Splits concatenated datasets on ``End of Dataset`` markers and extracts all metadata,
    reciprocal-space local potentials :math:`v_{\mathrm{loc}}(q)`, non-local projectors
    :math:`\beta(q)` / :math:`D_{ij}^0`, and PAW radial sets.

    Parameters
    ----------
    text : str
        Raw ``POTCAR`` text (single or multi-species).

    Returns
    -------
    list[PotcarSpecies]
        Ordered list of parsed species datasets.
    """
    raw_blocks = re.split(r"^\s*End of Dataset\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    species_list: list[PotcarSpecies] = []
    for blk in raw_blocks:
        if blk.strip():
            species_list.append(_parse_single_potcar(blk))
    if not species_list:
        raise GDFTValidationError(
            "POTCAR text contains no valid species datasets", code=ffi.GDFT_ERR_PARAM, field="potcar"
        )
    return species_list


def load_potcar_dir(
    symbols: Sequence[str],
    potcar_dir: str | Path | None = None,
    variants: Mapping[str, str] | None = None,
    *,
    xc_subdir: str | None = None,
) -> list[PotcarSpecies]:
    r"""Load user-supplied ``POTCAR`` files from a local filesystem directory.

    Resolves standard VASP pseudopotential directory layouts (``<dir>/<variant>/POTCAR``,
    ``<dir>/<xc_subdir>/<variant>/POTCAR``, ``<dir>/potpaw_PBE/<variant>/POTCAR``, etc.).
    Reads ``$VASP_PP_PATH`` if ``potcar_dir`` is ``None`` without mutating ``os.environ``.
    No proprietary VASP ``POTCAR`` data is shipped with ``gdft``.

    Parameters
    ----------
    symbols : Sequence[str]
        Ordered species symbols (for example ``["Si"]`` or ``["Ba", "Ti", "O"]``).
    potcar_dir : str | Path | None, optional
        Root directory containing VASP ``POTCAR`` subdirectories. Defaults to ``$VASP_PP_PATH``.
    variants : Mapping[str, str] | None, optional
        Optional mapping from element symbol to specific VASP variant name (for example ``{"Ba": "Ba_sv"}``).
    xc_subdir : str | None, optional
        Optional functional subdirectory name (for example ``"potpaw_PBE"`` or ``"potpaw_LDA"``).

    Returns
    -------
    list[PotcarSpecies]
        Parsed :class:`PotcarSpecies` entries matching ``symbols`` in order.
    """
    base_raw = potcar_dir if potcar_dir is not None else os.environ.get("VASP_PP_PATH")
    if not base_raw:
        raise FileNotFoundError(
            "No POTCAR directory provided and VASP_PP_PATH is not set; "
            "pass potcar_dir or potcar text, or omit both to use built-in open GTH/HGH pseudopotentials."
        )
    base = Path(base_raw)
    var_map = dict(variants) if variants is not None else {}

    search_roots: list[Path] = [base]
    if xc_subdir:
        search_roots.insert(0, base / xc_subdir)
    else:
        for sub in ("potpaw_PBE", "potpaw_LDA", "potpaw_GGA"):
            search_roots.append(base / sub)

    loaded: list[PotcarSpecies] = []
    for sym in symbols:
        target = var_map.get(sym, sym)
        candidates: list[Path] = []
        for root in search_roots:
            candidates.append(root / target / "POTCAR")
            if target == sym:
                candidates.append(root / f"{sym}_pv" / "POTCAR")
                candidates.append(root / f"{sym}_sv" / "POTCAR")
        chosen: Path | None = None
        for cand in candidates:
            if cand.is_file():
                chosen = cand
                break
        if chosen is None:
            raise FileNotFoundError(f"Could not find POTCAR for species '{sym}' (variant '{target}') under '{base}'")
        parsed = parse_potcar(chosen.read_text(encoding="utf-8", errors="replace"))
        loaded.append(parsed[0])
    return loaded


__all__ = [
    "Kpoints",
    "Poscar",
    "PotcarChannel",
    "PotcarNonlocalPart",
    "PotcarPawRadial",
    "PotcarSpecies",
    "load_potcar_dir",
    "parse_incar",
    "parse_kpoints",
    "parse_poscar",
    "parse_potcar",
    "write_poscar",
]
