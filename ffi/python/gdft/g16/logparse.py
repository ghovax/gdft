"""Pure-Python Gaussian output/input/checkpoint parser (`.log`, `.gjf`, `.fchk`, `.cube`, `.sdf`, `.npz`) and CLI."""

from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import pathlib as P
import re
import sys
from typing import Any

import numpy as np

from .._bridge import ELEMENTS
from ._tables import CATALOGUE, LINE_REASONS, LINE_RULES

_SYM_TO_Z: dict[str, int] = {sym.lower(): z for z, sym in enumerate(ELEMENTS) if sym}

_RE_SCF = re.compile(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)")
_RE_MP2 = re.compile(r"EUMP2\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)")
_RE_CCSD = re.compile(r"E\(Corr\)\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)", re.IGNORECASE)
_RE_CCSDT = re.compile(r"CCSD\(T\)\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)")
_RE_FREQ = re.compile(r"^\s*Frequencies\s*--\s*(.+)$")
_RE_EXC = re.compile(
    r"Excited State\s+(\d+):\s+(\S+)\s+([-+]?\d+(?:\.\d+)?)\s+eV\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+nm\s+f=([-+]?\d+(?:\.\d+)?)"
)
_RE_DIP = re.compile(r"X=\s*([-+]?\d+\.\d+)\s+Y=\s*([-+]?\d+\.\d+)\s+Z=\s*([-+]?\d+\.\d+)\s+Tot=\s*([-+]?\d+\.\d+)")
_RE_NMR_ISO = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+Isotropic\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)")
_RE_DIEL = re.compile(r"Static RPA dielectric constant\s*=\s*([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)")
_RE_FCHK_SCALAR = re.compile(r"^(.{40,43}?)\s+([IRCL])\s+(.+)$")
_RE_FCHK_ARR = re.compile(r"^(.{40,43}?)\s+([IRCL])\s+N=\s*(\d+)\s*$")


def _parse_float(tok: str) -> float:
    """Parse a Fortran-style floating-point token (allowing D/d exponents)."""
    return float(tok.replace("D", "E").replace("d", "e"))


def load_catalogue() -> dict[str, Any]:
    """Return a fresh copy of the embedded Gaussian log message/section catalogue."""
    return copy.deepcopy(CATALOGUE)


def load_line_rules() -> dict[str, Any]:
    """Return a fresh copy of the embedded Gaussian log line-rule tables and ignore reasons."""
    return {"reasons": dict(LINE_REASONS), "rules": copy.deepcopy(LINE_RULES)}


@functools.lru_cache(maxsize=1)
def _compiled_catalogue() -> tuple[list[tuple[str, re.Pattern[str]]], list[tuple[str, re.Pattern[str]]]]:
    """Compile error and warning regex tables from the embedded catalogue."""
    cat = load_catalogue()

    def _collect(tbl: dict[str, Any]) -> list[tuple[str, re.Pattern[str]]]:
        out: list[tuple[str, re.Pattern[str]]] = []
        for k, v in tbl.items():
            if isinstance(v, str):
                out.append((k, re.compile(v, re.IGNORECASE)))
            elif isinstance(v, dict):
                pat = v.get("pattern") or v.get("regex")
                if isinstance(pat, str):
                    out.append((k, re.compile(pat, re.IGNORECASE)))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        out.append((k, re.compile(item, re.IGNORECASE)))
        return out

    return _collect(cat.get("errors") or {}), _collect(cat.get("warnings") or {})


def _parse_single_log_job(
    lines: list[str], err_pats: list[tuple[str, re.Pattern[str]]], warn_pats: list[tuple[str, re.Pattern[str]]]
) -> dict[str, Any]:
    """Parse one linked-job segment of a Gaussian log file into a structured dictionary."""
    energies: list[dict[str, Any]] = []
    frequencies: list[float] = []
    excitations: list[dict[str, Any]] = []
    forces: list[dict[str, Any]] = []
    populations: list[dict[str, Any]] = []
    nmr: list[dict[str, Any]] | None = None
    dielectric: float | None = None
    errors: list[str] = []
    warnings: list[str] = []
    normal_term = False
    error_term = False

    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        if "Normal termination" in ln:
            normal_term = True
        elif "Error termination" in ln:
            error_term = True

        for code, pat in err_pats:
            if pat.search(ln):
                if code not in errors:
                    errors.append(code)
                break
        for code, pat in warn_pats:
            if pat.search(ln):
                if code not in warnings:
                    warnings.append(code)
                break

        m = _RE_SCF.search(ln)
        if m:
            energies.append({"label": m.group(1).strip(), "energy": _parse_float(m.group(2))})
        m = _RE_MP2.search(ln)
        if m:
            energies.append({"label": "EUMP2", "energy": _parse_float(m.group(1))})
        m = _RE_CCSD.search(ln)
        if m:
            energies.append({"label": "RCCSD", "energy": _parse_float(m.group(1))})
        m = _RE_CCSDT.search(ln)
        if m:
            energies.append({"label": "CCSD(T)", "energy": _parse_float(m.group(1))})

        mf = _RE_FREQ.match(ln)
        if mf:
            raw_f = mf.group(1)
            if "D" in raw_f or "d" in raw_f:
                raw_f = raw_f.replace("D", "E").replace("d", "e")
            f_arr = np.fromstring(raw_f, sep=" ", dtype=np.float64)
            if f_arr.size > 0:
                frequencies.extend(f_arr.tolist())

        me = _RE_EXC.search(ln)
        if me:
            excitations.append(
                {
                    "state": int(me.group(1)),
                    "symmetry": me.group(2),
                    "energy": float(me.group(3)),
                    "wavelength_nm": float(me.group(4)),
                    "f": float(me.group(5)),
                }
            )

        if "Dipole moment (field-independent basis" in ln and i + 1 < n:
            md = _RE_DIP.search(lines[i + 1])
            if md:
                populations.append(
                    {"dipole": [float(md.group(1)), float(md.group(2)), float(md.group(3)), float(md.group(4))]}
                )

        mdiel = _RE_DIEL.search(ln)
        if mdiel:
            dielectric = _parse_float(mdiel.group(1))

        if "SCF GIAO Magnetic shielding tensor (ppm):" in ln:
            nmr_rows: list[dict[str, Any]] = []
            j = i + 1
            while j < n:
                rln = lines[j]
                mn = _RE_NMR_ISO.match(rln)
                if mn:
                    nmr_rows.append(
                        {
                            "atom_index": int(mn.group(1)),
                            "symbol": mn.group(2),
                            "isotropic_ppm": _parse_float(mn.group(3)),
                        }
                    )
                    j += 1
                    continue
                s_rln = rln.strip()
                if s_rln.startswith(("XX=", "YX=", "ZX=", "Eigenvalues:")):
                    j += 1
                    continue
                break
            if nmr_rows:
                nmr = nmr_rows
            i = j
            continue

        if "Forces (Hartrees/Bohr)" in ln:
            j = i + 1
            while j < n and not lines[j].strip().startswith("---"):
                j += 1
            j += 1
            j0 = j
            while j < n:
                row = lines[j].strip()
                if row.startswith("---") or not row:
                    break
                j += 1
            if j > j0:
                chunk = " ".join(lines[j0:j])
                if "D" in chunk or "d" in chunk:
                    chunk = chunk.replace("D", "E").replace("d", "e")
                raw_arr = np.fromstring(chunk, sep=" ", dtype=np.float64)
                if raw_arr.size > 0 and raw_arr.size % 5 == 0:
                    forces.append({"vectors": raw_arr.reshape(-1, 5)[:, 2:5].tolist()})
                else:
                    vecs: list[list[float]] = []
                    for rln in lines[j0:j]:
                        parts = rln.split()
                        if len(parts) >= 5:
                            try:
                                int(parts[0])
                                int(parts[1])
                                vecs.append([_parse_float(parts[2]), _parse_float(parts[3]), _parse_float(parts[4])])
                            except ValueError:
                                break
                    if vecs:
                        forces.append({"vectors": vecs})
            i = j
            continue
        i += 1

    return {
        "normal_termination": normal_term,
        "error_termination": error_term,
        "errors": errors,
        "warnings": warnings,
        "energies": energies,
        "frequencies": frequencies,
        "excitations": excitations,
        "forces": forces,
        "populations": populations,
        "nmr": nmr,
        "dielectric": dielectric,
    }


def parse_log(text: str) -> dict[str, Any]:
    """Parse Gaussian log text held in memory into a structured dictionary.

    Args:
        text: Complete or partial Gaussian `.log` output string.

    Returns:
        Dictionary containing ``status`` and per-link ``jobs`` entries.
    """
    if not isinstance(text, str):
        raise TypeError("log text must be a string")
    err_pats, warn_pats = _compiled_catalogue()
    lines = text.splitlines()
    segments: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        if cur and ("Entering Link 1" in ln or "Proceeding to internal job step" in ln):
            segments.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        segments.append(cur)
    if not segments:
        segments = [[]]

    jobs = [_parse_single_log_job(seg, err_pats, warn_pats) for seg in segments]
    n_norm = sum(1 for j in jobs if j["normal_termination"])
    n_err = sum(1 for j in jobs if j["error_termination"] or j["errors"])
    if n_err > 0:
        state = "failed"
    elif n_norm == len(jobs) and n_norm > 0:
        state = "complete"
    else:
        state = "incomplete"
    return {
        "status": {
            "state": state,
            "normal_terminations": n_norm,
            "error_terminations": n_err,
        },
        "jobs": jobs,
    }


def read_log(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian log file into a structured dictionary."""
    return parse_log(P.Path(path).read_text(encoding="utf-8", errors="replace"))


def _split_route_tokens(route: str) -> list[str]:
    """Split a Gaussian route string into top-level tokens respecting parentheses."""
    toks: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in route:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch.isspace() and depth == 0:
            if buf:
                toks.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        toks.append("".join(buf))
    return toks


def parse_route(route: str) -> dict[str, Any]:
    """Parse a Gaussian route line into keywords, job requests, and extra sections.

    Args:
        route: Gaussian route string beginning with ``#``, ``#P``, ``#N``, or ``#T``.

    Returns:
        Dictionary with ``jobs``, ``keywords`` (list of ``[name, options]``), and ``sections``.
    """
    if not isinstance(route, str):
        raise TypeError("route must be a string")
    raw_toks = _split_route_tokens(route.strip())
    keywords: list[list[Any]] = []
    jobs: list[str] = []
    sections: list[str] = []
    job_kws = {"sp", "opt", "freq", "force", "irc", "scan", "stable", "polar", "nmr", "td", "tda", "cis"}
    sec_kws = {"gen", "genecp", "modredundant", "extra", "charge"}

    for tok in raw_toks:
        if tok.startswith("#"):
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            v = v.strip()
            if v.startswith("(") and v.endswith(")"):
                opts = [o.strip() for o in v[1:-1].split(",") if o.strip()]
            else:
                opts = [v] if v else []
            keywords.append([k, opts])
            kl = k.lower()
            if kl in job_kws and kl not in jobs:
                jobs.append(kl)
            if any(o.lower() in sec_kws for o in opts) and kl not in sections:
                sections.append(kl)
        elif "(" in tok and tok.endswith(")"):
            idx = tok.index("(")
            k = tok[:idx]
            opts = [o.strip() for o in tok[idx + 1 : -1].split(",") if o.strip()]
            keywords.append([k, opts])
            kl = k.lower()
            if kl in job_kws and kl not in jobs:
                jobs.append(kl)
        else:
            keywords.append([tok, []])
            kl = tok.lower()
            if kl in job_kws and kl not in jobs:
                jobs.append(kl)
            if "/" in kl:
                parts = kl.split("/")
                if any(p in sec_kws for p in parts) and "gen" not in sections:
                    sections.append("gen")
    if not jobs:
        jobs.append("sp")
    return {"jobs": jobs, "keywords": keywords, "sections": sections}


def parse_gjf(text: str) -> dict[str, Any]:
    """Parse Gaussian input (``.gjf``) text held in memory into linked jobs.

    Args:
        text: Gaussian input file text (supports ``--Link1--`` multi-step decks).

    Returns:
        Dictionary ``{"jobs": [...]}`` with route, title, charge, multiplicity, and atoms per step.
    """
    if not isinstance(text, str):
        raise TypeError("gjf text must be a string")
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in text.splitlines():
        if ln.strip().lower() == "--link1--":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)

    jobs: list[dict[str, Any]] = []
    for blk in blocks:
        link0: list[str] = []
        route_lines: list[str] = []
        i = 0
        n = len(blk)
        while i < n and (not blk[i].strip() or blk[i].strip().startswith("%")):
            if blk[i].strip().startswith("%"):
                link0.append(blk[i].strip())
            i += 1
        while i < n and blk[i].strip():
            route_lines.append(blk[i].strip())
            i += 1
        while i < n and not blk[i].strip():
            i += 1
        title_lines: list[str] = []
        while i < n and blk[i].strip():
            title_lines.append(blk[i].strip())
            i += 1
        while i < n and not blk[i].strip():
            i += 1
        charge = 0
        mult = 1
        atoms: list[dict[str, Any]] = []
        if i < n:
            cm = blk[i].strip().replace(",", " ").split()
            if len(cm) >= 2:
                try:
                    charge = int(cm[0])
                    mult = int(cm[1])
                except ValueError:
                    pass
            i += 1
            while i < n and blk[i].strip():
                parts = blk[i].strip().replace(",", " ").split()
                if len(parts) >= 4:
                    try:
                        atoms.append(
                            {
                                "symbol": parts[0],
                                "xyz": [float(parts[-3]), float(parts[-2]), float(parts[-1])],
                            }
                        )
                    except ValueError:
                        pass
                i += 1
        if route_lines or atoms:
            jobs.append(
                {
                    "link0": link0,
                    "route": " ".join(route_lines),
                    "title": " ".join(title_lines),
                    "charge": charge,
                    "multiplicity": mult,
                    "atoms": atoms,
                }
            )
    return {"jobs": jobs}


def read_gjf(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian input (``.gjf``) file into linked jobs."""
    return parse_gjf(P.Path(path).read_text(encoding="utf-8", errors="replace"))


def parse_fchk(text: str) -> dict[str, Any]:
    """Parse Gaussian formatted checkpoint (``.fchk``) text held in memory.

    Args:
        text: Contents of a Gaussian ``.fchk`` file.

    Returns:
        Dictionary mapping fchk section headers to Python scalars or lists.
    """
    if not isinstance(text, str):
        raise TypeError("fchk text must be a string")
    lines = text.splitlines()
    if len(lines) < 2:
        raise ValueError("fchk text too short")
    out: dict[str, Any] = {"Title": lines[0].strip()}
    hdr = lines[1]
    parts = hdr.split()
    if len(parts) >= 1:
        out["Type"] = parts[0]
    if len(parts) >= 2:
        out["Method"] = parts[1]
    if len(parts) >= 3:
        out["Basis"] = parts[2]

    i = 2
    n = len(lines)
    while i < n:
        ln = lines[i]
        ma = _RE_FCHK_ARR.match(ln)
        if ma:
            key = ma.group(1).strip()
            kind = ma.group(2)
            count = int(ma.group(3))
            vals: list[Any] = []
            i += 1
            if kind == "C":
                raw = []
                while i < n and sum(len(s) for s in raw) < count * 12:
                    raw.append(lines[i])
                    i += 1
                joined = "".join(raw)
                out[key] = [joined[k : k + 12].strip() for k in range(0, min(len(joined), count * 12), 12)]
            elif kind in ("R", "I"):
                i0 = i
                tok_count = 0
                while i < n and tok_count < count:
                    tok_count += len(lines[i].split())
                    i += 1
                chunk = " ".join(lines[i0:i])
                if kind == "R":
                    if "D" in chunk or "d" in chunk:
                        chunk = chunk.replace("D", "E").replace("d", "e")
                    arr = np.fromstring(chunk, sep=" ", dtype=np.float64)[:count]
                else:
                    arr = np.fromstring(chunk, sep=" ", dtype=np.int64)[:count]
                out[key] = arr.tolist()
            else:
                while i < n and len(vals) < count:
                    for tok in lines[i].split():
                        if len(vals) >= count:
                            break
                        vals.append(tok.upper() == "T")
                    i += 1
                out[key] = vals
            continue

        ms = _RE_FCHK_SCALAR.match(ln)
        if ms:
            key = ms.group(1).strip()
            kind = ms.group(2)
            val_s = ms.group(3).strip()
            try:
                if kind == "I":
                    out[key] = int(val_s)
                elif kind == "R":
                    out[key] = _parse_float(val_s)
                elif kind == "L":
                    out[key] = val_s.upper() == "T"
                else:
                    out[key] = val_s
            except ValueError:
                out[key] = val_s
        i += 1
    return out


def read_fchk(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian formatted checkpoint (``.fchk``) file."""
    return parse_fchk(P.Path(path).read_text(encoding="utf-8", errors="replace"))


def parse_cube(text: str) -> dict[str, Any]:
    """Parse Gaussian cube file text held in memory (header, atoms, and grid statistics).

    Args:
        text: Contents of a Gaussian ``.cube`` file.

    Returns:
        Dictionary with ``title``, ``origin``, ``dimensions``, ``axes``, ``atomic_numbers``,
        ``coordinates``, and ``statistics``.
    """
    if not isinstance(text, str):
        raise TypeError("cube text must be a string")
    lines = text.splitlines()
    if len(lines) < 6:
        raise ValueError("cube text too short")
    title = f"{lines[0].strip()} / {lines[1].strip()}".strip(" /")
    p2 = lines[2].split()
    if len(p2) < 4:
        raise ValueError("invalid cube atom/origin line")
    natm_raw = int(p2[0])
    natm = abs(natm_raw)
    origin = [float(p2[1]), float(p2[2]), float(p2[3])]
    dims: list[int] = []
    axes: list[list[float]] = []
    for k in range(3):
        pk = lines[3 + k].split()
        if len(pk) < 4:
            raise ValueError("invalid cube axis line")
        dims.append(abs(int(pk[0])))
        axes.append([float(pk[1]), float(pk[2]), float(pk[3])])
    if len(lines) < 6 + natm:
        raise ValueError("cube truncated in atom section")
    numbers: list[int] = []
    coords: list[list[float]] = []
    for a in range(natm):
        pa = lines[6 + a].split()
        if len(pa) < 5:
            raise ValueError("invalid cube atom line")
        numbers.append(int(pa[0]))
        coords.append([float(pa[2]), float(pa[3]), float(pa[4])])
    start = 6 + natm + (1 if natm_raw < 0 else 0)
    data = np.fromstring(" ".join(lines[start:]), sep=" ", dtype=np.float64)
    stats = (
        {
            "count": int(data.size),
            "minimum": float(np.min(data)),
            "maximum": float(np.max(data)),
            "mean": float(np.mean(data)),
            "sum": float(np.sum(data)),
        }
        if data.size > 0
        else {"count": 0, "minimum": 0.0, "maximum": 0.0, "mean": 0.0, "sum": 0.0}
    )
    return {
        "title": title,
        "origin": origin,
        "dimensions": dims,
        "axes": axes,
        "atomic_numbers": numbers,
        "coordinates": coords,
        "statistics": stats,
    }


def read_cube(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian cube file (header and grid statistics)."""
    return parse_cube(P.Path(path).read_text(encoding="utf-8", errors="replace"))


def parse_sdf(text: str) -> list[dict[str, Any]]:
    """Parse V2000 SDF/Molfile text held in memory into molecular records.

    Args:
        text: Contents of an ``.sdf`` or ``.mol`` file.

    Returns:
        List of dicts with ``title``, ``numbers`` (atomic numbers), and ``coordinates`` (Angstrom).
    """
    if not isinstance(text, str):
        raise TypeError("sdf text must be a string")
    records: list[dict[str, Any]] = []
    for chunk in text.split("$$$$"):
        lines = chunk.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if len(lines) < 4:
            continue
        title = lines[0].strip()
        counts = lines[3]
        try:
            natm = int(counts[0:3].strip())
        except ValueError:
            parts = counts.split()
            if not parts:
                continue
            natm = int(parts[0])
        numbers: list[int] = []
        coords: list[list[float]] = []
        for a in range(natm):
            if 4 + a >= len(lines):
                break
            pa = lines[4 + a].split()
            if len(pa) < 4:
                continue
            x, y, z = float(pa[0]), float(pa[1]), float(pa[2])
            sym = pa[3].strip().lower()
            atnum = _SYM_TO_Z.get(sym, 0)
            numbers.append(atnum)
            coords.append([x, y, z])
        if numbers:
            records.append({"title": title, "numbers": numbers, "coordinates": coords})
    return records


def read_sdf(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read and parse an SDF or Molfile."""
    return parse_sdf(P.Path(path).read_text(encoding="utf-8", errors="replace"))


def read_npz(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a NumPy ``.npz`` archive into a JSON-friendly dictionary of lists and shapes."""
    with np.load(path, allow_pickle=False) as data:
        return {
            k: {"shape": list(data[k].shape), "dtype": str(data[k].dtype), "data": data[k].tolist()} for k in data.files
        }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for ``python -m gdft.g16.logparse`` (parses `.log`, `.gjf`, `.fchk`, `.cube`, `.sdf`, `.npz`)."""
    ap = argparse.ArgumentParser(prog="gdft.g16.logparse", description="Parse Gaussian 16 files to JSON.")
    ap.add_argument("path", help="Path to .log, .gjf, .com, .fchk, .cube, .sdf, .mol, or .npz file")
    ap.add_argument("--indent", type=int, default=2, help="JSON indentation level (default: 2)")
    args = ap.parse_args(argv)
    p = P.Path(args.path)
    suf = p.suffix.lower()
    if suf in (".gjf", ".com"):
        res: Any = read_gjf(p)
    elif suf == ".fchk":
        res = read_fchk(p)
    elif suf in (".cube", ".cub"):
        res = read_cube(p)
    elif suf in (".sdf", ".mol"):
        res = read_sdf(p)
    elif suf == ".npz":
        res = read_npz(p)
    else:
        res = read_log(p)
    sys.stdout.write(json.dumps(res, indent=args.indent) + "\n")
    return 0


__all__ = [
    "load_catalogue",
    "load_line_rules",
    "main",
    "parse_cube",
    "parse_fchk",
    "parse_gjf",
    "parse_log",
    "parse_route",
    "parse_sdf",
    "read_cube",
    "read_fchk",
    "read_gjf",
    "read_log",
    "read_npz",
    "read_sdf",
]
