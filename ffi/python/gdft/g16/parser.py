"""Gaussian 16 Link0, Route, --Link1--, and Gen/GenECP input parser and data models."""

from __future__ import annotations

import copy as _copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import units as _units
from .._bridge import ELEMENTS, require_lib_gdft
from ..errors import GDFTValidationError
from ..gto import Mole
from . import logparse as _logparse
from . import solvents as _solvents
from .zmat import (
    _SYM_TO_Z,
    _is_cartesian_row,
    _looks_like_var_section,
    _parse_atom_spec,
    _parse_var_section,
    _parse_zmatrix_coords,
    _split_comma_top,
)

_RE_LINK1 = re.compile(r"^\s*--link1--\s*$", re.IGNORECASE)
_RE_LINK0 = re.compile(r"^\s*%([A-Za-z0-9_]+)\s*(?:=\s*(.*))?$")
_RE_MEM = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(gb|mb|kb|gw|mw|kw|b|w)?\s*$", re.IGNORECASE)
_RE_CPU = re.compile(r"^\s*\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*\s*$")
_RE_IOP = re.compile(r"^(\d+)/(\d+)=(-?\d+)$")
_KNOWN_LINK0 = {
    "nprocshared",
    "nproc",
    "mem",
    "chk",
    "oldchk",
    "rwf",
    "nosave",
    "lindaworkers",
    "cpu",
    "gpucpu",
    "kjob",
}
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
            if depth == 0:
                raise GDFTValidationError("Unbalanced closing parenthesis in Gaussian route", field="route")
            depth -= 1
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if depth != 0:
        raise GDFTValidationError("Unclosed parenthesis in Gaussian route", field="route")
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
    scf_vshift: float = 0.0
    scf_diis_mode: int = 0
    cphf_conv: float = 0.0
    td_conv: float = 0.0
    td_print_cut: float = 0.0
    opt_maxtot: int = 0
    opt_maxstep: float = 0.0
    opt_conv: float = 0.0
    eom_maxcyc: int = 0
    eom_conv: float = 0.0
    cas_maxcyc: int = 0
    polar_step: float = 0.0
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
        method: str = "b3lyp",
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
        scf_vshift: float = 0.0,
        scf_diis_mode: int = 0,
        cphf_conv: float = 0.0,
        td_conv: float = 0.0,
        td_print_cut: float = 0.0,
        opt_maxtot: int = 0,
        opt_maxstep: float = 0.0,
        opt_conv: float = 0.0,
        eom_maxcyc: int = 0,
        eom_conv: float = 0.0,
        cas_maxcyc: int = 0,
        polar_step: float = 0.0,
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
            scf_maxit=int(scf_maxit),
            opt_maxit=int(opt_maxit),
            scf_vshift=float(scf_vshift),
            scf_diis_mode=int(scf_diis_mode),
            cphf_conv=float(cphf_conv),
            td_conv=float(td_conv),
            td_print_cut=float(td_print_cut),
            opt_maxtot=int(opt_maxtot),
            opt_maxstep=float(opt_maxstep),
            opt_conv=float(opt_conv),
            eom_maxcyc=int(eom_maxcyc),
            eom_conv=float(eom_conv),
            cas_maxcyc=int(cas_maxcyc),
            polar_step=float(polar_step),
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
        from .runner import _execute_jobs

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
            "scf_maxit": int(self.scf_maxit),
            "opt_maxit": int(self.opt_maxit),
            "scf_vshift": float(self.scf_vshift),
            "scf_diis_mode": int(self.scf_diis_mode),
            "cphf_conv": float(self.cphf_conv),
            "td_conv": float(self.td_conv),
            "td_print_cut": float(self.td_print_cut),
            "opt_maxtot": int(self.opt_maxtot),
            "opt_maxstep": float(self.opt_maxstep),
            "opt_conv": float(self.opt_conv),
            "eom_maxcyc": int(self.eom_maxcyc),
            "eom_conv": float(self.eom_conv),
            "cas_maxcyc": int(self.cas_maxcyc),
            "polar_step": float(self.polar_step),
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
        """Parse the Gaussian output log with pure-Python ``gdft.g16.logparse.parse_log``."""
        if self._parsed is None:
            self._parsed = _logparse.parse_log(self.log)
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
    if job.mult - 1 > nelec:
        raise GDFTValidationError(
            f"Spin multiplicity ({job.mult}) exceeds available electrons ({nelec})",
            field="mult",
        )
    if (nelec % 2) != ((job.mult - 1) % 2):
        raise GDFTValidationError(
            f"Incompatible electron count ({nelec}) and multiplicity ({job.mult})",
            field="mult",
        )
    if (
        job.basis
        and job.basis.lower() not in ("gen", "genecp")
        and not require_lib_gdft().gdft_basis_key(job.basis.encode("utf-8"))
    ):
        raise GDFTValidationError(f"Unknown or unsupported basis set: {job.basis!r}", field="basis")
    if job.solvent and not _solvents.solvent_exists(job.solvent):
        raise GDFTValidationError(f"Unknown SCRF solvent: {job.solvent!r}", field="solvent")
    xyz = np.asarray(job.xyz_bohr, dtype=np.float64)
    if xyz.shape != (job.natm, 3) or not np.all(np.isfinite(xyz)):
        raise GDFTValidationError("Non-finite or malformed atomic coordinates", field="xyz")
    real_mask = np.array(
        [int(job.z[i]) > 0 and not (i < len(job.ghosts) and job.ghosts[i]) for i in range(job.natm)],
        dtype=bool,
    )
    real_xyz = xyz[real_mask]
    n_real = len(real_xyz)
    if n_real >= 2:
        cut2 = 0.1**2
        block = 256
        for i0 in range(0, n_real, block):
            bi = real_xyz[i0 : i0 + block]
            diff = bi[:, None, :] - real_xyz[None, i0:, :]
            d2 = np.sum(diff * diff, axis=-1)
            n_bi = len(bi)
            idx = np.arange(n_bi)
            d2[idx, idx] = np.inf
            if float(np.min(d2)) < cut2:
                raise GDFTValidationError("Overlapping atoms detected in geometry", field="xyz")


def _parse_single_step(step_text: str, prev: G16Job | None) -> G16Job:
    """Parse a single Link1 step from a Gaussian .gjf string into a G16Job."""
    if any(ord(c) < 32 and c not in "\t\n\r" for c in step_text):
        raise GDFTValidationError("Control character in Gaussian input", field="route")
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
            if not m:
                raise GDFTValidationError(f"Malformed Link 0 directive: {s!r}", field="link0")
            k = m.group(1).lower()
            v = (m.group(2) or "").strip()
            if k not in _KNOWN_LINK0:
                raise GDFTValidationError(f"Unknown Link 0 directive: %{m.group(1)}", field="link0")
            if k in ("nprocshared", "nproc"):
                try:
                    nproc = int(v)
                except ValueError as exc:
                    raise GDFTValidationError(f"Invalid %nproc value: {v!r}", field="nproc") from exc
                if nproc <= 0:
                    raise GDFTValidationError(f"%nproc must be positive, got {nproc}", field="nproc")
            elif k == "mem":
                mm = _RE_MEM.match(v)
                if not mm or float(mm.group(1)) <= 0.0:
                    raise GDFTValidationError(f"Invalid %Mem specification: {v!r}", field="mem")
                mem = v
            elif k == "chk":
                if not v:
                    raise GDFTValidationError("Empty %Chk filename", field="chk")
                chk = v
            elif k == "oldchk":
                if not v:
                    raise GDFTValidationError("Empty %OldChk filename", field="oldchk")
                oldchk = v
            elif k == "cpu" and not _RE_CPU.match(v):
                raise GDFTValidationError(f"Invalid %CPU specification: {v!r}", field="cpu")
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
    if len(route_str) > 2048:
        raise GDFTValidationError(f"Gaussian route exceeds 2048 characters ({len(route_str)})", field="route")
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
    explicit_sp = False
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
            if method:
                raise GDFTValidationError(
                    f"Multiple methods specified in route: {method!r} and {tok!r}", field="method"
                )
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
            explicit_sp = True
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
        elif _is_known_method(tok):
            raise GDFTValidationError(f"Multiple methods specified in route: {method!r} and {tok!r}", field="method")
        else:
            extra_keywords.append(tok)
    if opt and explicit_sp:
        raise GDFTValidationError("Conflicting job types: Opt and SP cannot be combined", field="route")
    if opt and force:
        raise GDFTValidationError("Conflicting job types: Opt and Force cannot be combined", field="route")
    for iop_item in iops:
        im = _RE_IOP.match(iop_item.strip())
        if not im or not (1 <= int(im.group(1)) <= 11):
            raise GDFTValidationError(f"Invalid IOp specification: {iop_item!r}", field="iop")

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
