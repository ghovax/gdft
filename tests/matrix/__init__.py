"""Automated Molecule x Calculation FFI matrix with C tracing and streaming JSONL output."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import resource
import socket
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import gdft

from .calculations import CALCULATIONS, CalcSpec, register_calc
from .molecules import MOLECULES, MoleculeSpec

_RESULT_PREFIX = "GDFT_CELL_JSON:"


@dataclass(frozen=True)
class MatrixCell:
    """One (molecule, calculation) cell in the execution matrix."""

    row_idx: int
    col_idx: int
    mol: MoleculeSpec
    calc: CalcSpec

    @property
    def cell_id(self) -> str:
        return f"{self.mol.name}__{self.calc.name}"


@dataclass
class CellResult:
    """Execution, resource, and C-trace result for a single matrix cell."""

    molecule: str
    tier: str
    natm: int
    basis: str
    calc: str
    category: str
    status: str
    wall_s: float
    peak_rss_mb: float = 0.0
    returncode: int = 0
    energy_ha: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    dropped_events: int = 0
    spans: list[dict[str, Any]] = field(default_factory=list)
    ref_energy_ha: float | None = None
    err_ha: float | None = None
    ref_wall_s: float | None = None
    speedup: float | None = None
    trace_file: str | None = None
    error: str | None = None
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "molecule": self.molecule,
            "tier": self.tier,
            "natm": self.natm,
            "basis": self.basis,
            "calc": self.calc,
            "category": self.category,
            "status": self.status,
            "wall_s": self.wall_s,
            "peak_rss_mb": self.peak_rss_mb,
            "returncode": self.returncode,
            "energy_ha": self.energy_ha,
            "metrics": self.metrics,
            "dropped_events": self.dropped_events,
            "spans": self.spans,
            "ref_energy_ha": self.ref_energy_ha,
            "err_ha": self.err_ha,
            "ref_wall_s": self.ref_wall_s,
            "speedup": self.speedup,
            "trace_file": self.trace_file,
            "error": self.error,
            "timestamp": self.timestamp,
        }


def default_workers() -> int:
    """Choose default concurrent worker count scaled to host CPU count (8 on 48-core nodes)."""
    cpus = os.cpu_count() or 2
    return max(1, min(8, cpus // 6 if cpus >= 12 else cpus // 2 or 1))


def default_threads(workers: int) -> int:
    """Distribute host CPU cores evenly across concurrent workers."""
    cpus = os.cpu_count() or 1
    return max(1, cpus // max(1, int(workers)))


@dataclass
class RunnerConfig:
    """Configuration for asynchronous benchmark execution."""

    out_dir: Path | None = None
    workers: int = field(default_factory=default_workers)
    timeout_s: float = 180.0
    threads_per_worker: int = 0
    basis: str | None = None
    resume: bool = False
    quiet: bool = False
    user_set_timeout: bool = False
    jsonl_path: Path | None = None

    def __post_init__(self) -> None:
        if self.threads_per_worker <= 0:
            self.threads_per_worker = default_threads(self.workers)

    def resolved_jsonl_path(self, repo_root: Path) -> Path:
        if self.jsonl_path is not None:
            return self.jsonl_path
        if self.out_dir is not None:
            if self.out_dir.suffix == ".jsonl":
                return self.out_dir
            return self.out_dir / f"{arch_slug()}.jsonl"
        return default_jsonl_path(repo_root)

    def resolved_trace_dir(self) -> Path | None:
        if self.out_dir is not None and self.out_dir.suffix != ".jsonl":
            return self.out_dir
        return None


def get_molecule(
    name: str, registry: Sequence[MoleculeSpec] | None = None
) -> MoleculeSpec:
    pool = MOLECULES if registry is None else registry
    for m in pool:
        if m.name == name:
            return m
    raise KeyError(f"Unknown molecule: {name!r}")


def get_calc(name: str, registry: Sequence[CalcSpec] | None = None) -> CalcSpec:
    pool = CALCULATIONS if registry is None else registry
    for c in pool:
        if c.name == name:
            return c
    raise KeyError(f"Unknown calculation: {name!r}")


def _match_molecule(m: MoleculeSpec, pat: str) -> bool:
    if pat.startswith("tier:"):
        return m.tier == pat[5:]
    if pat.startswith("tag:"):
        return pat[4:] in m.tags
    return fnmatch(m.name, pat)


def _match_calc(c: CalcSpec, pat: str) -> bool:
    if pat.startswith("cat:"):
        return c.category == pat[4:]
    if pat.startswith("tag:"):
        return pat[4:] in c.tags
    return fnmatch(c.name, pat)


def select_molecules(
    patterns: Sequence[str] | None = None,
    registry: Sequence[MoleculeSpec] | None = None,
) -> list[MoleculeSpec]:
    """Select molecules matching patterns while preserving user-specified order."""
    pool = list(MOLECULES if registry is None else registry)
    if not patterns:
        return pool
    selected: list[MoleculeSpec] = []
    seen: set[str] = set()
    for pat in patterns:
        for m in pool:
            if m.name not in seen and _match_molecule(m, pat):
                seen.add(m.name)
                selected.append(m)
    return selected


def select_calcs(
    patterns: Sequence[str] | None = None,
    registry: Sequence[CalcSpec] | None = None,
) -> list[CalcSpec]:
    """Select calculations matching patterns while preserving user-specified order."""
    pool = list(CALCULATIONS if registry is None else registry)
    if not patterns:
        return pool
    selected: list[CalcSpec] = []
    seen: set[str] = set()
    for pat in patterns:
        for c in pool:
            if c.name not in seen and _match_calc(c, pat):
                seen.add(c.name)
                selected.append(c)
    return selected


def _is_excluded(mol: MoleculeSpec, calc: CalcSpec, exclude: Sequence[str]) -> bool:
    cid = f"{mol.name}__{calc.name}"
    colon_id = f"{mol.name}:{calc.name}"
    for pat in exclude:
        if ":" in pat and not pat.startswith(("tier:", "cat:", "tag:")):
            mpat, cpat = pat.split(":", 1)
            if _match_molecule(mol, mpat) and _match_calc(calc, cpat):
                return True
        elif (
            fnmatch(cid, pat)
            or fnmatch(colon_id, pat)
            or _match_molecule(mol, pat)
            or _match_calc(calc, pat)
        ):
            return True
    return False


def build_matrix(
    molecules: Sequence[MoleculeSpec] | None = None,
    calcs: Sequence[CalcSpec] | None = None,
    *,
    order: str = "row",
    exclude: Sequence[str] = (),
    custom_pairs: Sequence[str] = (),
) -> list[MatrixCell]:
    """Construct the ordered list of MatrixCell items from molecules x calcs."""
    mols = list(MOLECULES if molecules is None else molecules)
    cls = list(CALCULATIONS if calcs is None else calcs)
    mol_idx = {m.name: i for i, m in enumerate(mols)}
    calc_idx = {c.name: j for j, c in enumerate(cls)}

    if order == "custom":
        if not custom_pairs:
            raise ValueError(
                "order='custom' requires non-empty custom_pairs ('mol:calc')"
            )
        cells: list[MatrixCell] = []
        seen: set[str] = set()
        for pair in custom_pairs:
            if ":" not in pair:
                raise ValueError(f"Invalid custom pair {pair!r} (expected 'mol:calc')")
            mname, cname = pair.split(":", 1)
            m = get_molecule(mname, mols)
            c = get_calc(cname, cls)
            if not c.matches(m) or _is_excluded(m, c, exclude):
                continue
            cell = MatrixCell(
                row_idx=mol_idx[m.name], col_idx=calc_idx[c.name], mol=m, calc=c
            )
            if cell.cell_id not in seen:
                seen.add(cell.cell_id)
                cells.append(cell)
        return cells

    cells = []
    if order == "row":
        for i, m in enumerate(mols):
            for j, c in enumerate(cls):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
    elif order == "col":
        for j, c in enumerate(cls):
            for i, m in enumerate(mols):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
    elif order == "complexity":
        for i, m in enumerate(mols):
            for j, c in enumerate(cls):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
        cells.sort(
            key=lambda cell: (
                cell.mol.complexity,
                cell.calc.cost_rank,
                cell.row_idx,
                cell.col_idx,
            )
        )
    else:
        raise ValueError(
            f"Unsupported matrix order {order!r} (expected row|col|complexity|custom)"
        )
    return cells


def _peak_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def run_cell(
    mol_name: str,
    calc_name: str,
    out_dir: Path | None = None,
    *,
    basis_override: str | None = None,
) -> CellResult:
    """Execute one matrix cell in-process with C tracing and optional trace JSON dump."""
    spec = get_molecule(mol_name)
    calc = get_calc(calc_name)
    basis = basis_override or spec.basis
    cell_id = f"{spec.name}__{calc.name}"
    trace_path = (
        (out_dir / "traces" / f"{cell_id}.json") if out_dir is not None else None
    )

    status = "ok"
    metrics: dict[str, Any] = {}
    energy_ha: float | None = None
    error: str | None = None
    trace_rel: str | None = None

    with gdft.trace.TraceSession(trace_path=trace_path) as ts:
        try:
            mol = gdft.M(
                atom=spec.atoms,
                basis=basis,
                charge=spec.charge,
                spin=spec.spin,
                ecp=spec.extra.get("ecp"),
                unit="Angstrom",
            )
            out = calc.fn(mol, spec) or {}
            if isinstance(out, dict):
                metrics = dict(out)
                raw_e = metrics.get("energy_ha")
                energy_ha = float(raw_e) if raw_e is not None else None
        except Exception as exc:  # noqa: BLE001
            status = "error"
            error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"

    if trace_path is not None and out_dir is not None and trace_path.exists():
        trace_rel = str(trace_path.relative_to(out_dir))

    wall_s = float(ts.wall_s)
    refs = load_pyscf_refs()
    ref = refs.get(f"{spec.name}__{basis}__{calc.name}", {})
    ref_e = float(ref["energy_ha"]) if ref.get("energy_ha") is not None else None
    ref_w = float(ref["wall_s"]) if ref.get("wall_s") is not None else None
    err_ha = (
        abs(energy_ha - ref_e)
        if (energy_ha is not None and ref_e is not None)
        else None
    )
    speedup = (ref_w / wall_s) if (ref_w is not None and wall_s > 0.0) else None
    span_rows = []
    for sp in ts.spans:
        row = sp.to_dict()
        row["pct_of_wall"] = (100.0 * sp.self_s / wall_s) if wall_s > 0.0 else 0.0
        span_rows.append(row)

    return CellResult(
        molecule=spec.name,
        tier=spec.tier,
        natm=spec.natm,
        basis=basis,
        calc=calc.name,
        category=calc.category,
        status=status,
        wall_s=wall_s,
        peak_rss_mb=_peak_rss_mb(),
        returncode=0 if status == "ok" else 1,
        energy_ha=energy_ha,
        metrics=metrics,
        dropped_events=int(ts.dropped_count),
        spans=span_rows,
        ref_energy_ha=ref_e,
        err_ha=err_ha,
        ref_wall_s=ref_w,
        speedup=speedup,
        trace_file=trace_rel,
        error=error,
        timestamp=datetime.now(UTC).isoformat(),
    )


_PYSCF_REFS_PATH = Path(__file__).resolve().parent / "pyscf_refs.json"


def _cpu_brand() -> str:
    if sys.platform == "darwin":
        r = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            check=False,
            text=True,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    val = line.split(":", 1)[1].strip()
                    if val:
                        return val
    return platform.processor().strip()


def _clean_cpu_brand(raw: str) -> str:
    cleaned = re.sub(r"\((?:r|tm|c)\)", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bcpu\s*@.*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b\d+-core\s+processor\b|\bprocessor\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")


def arch_slug(brand: str | None = None, machine: str | None = None) -> str:
    """Return a filesystem-safe architecture slug such as 'apple-m1-pro-arm64'."""
    raw_brand = _cpu_brand() if brand is None else brand
    mach_raw = platform.machine() if machine is None else machine
    mach = re.sub(r"[^a-z0-9_]+", "-", mach_raw.strip().lower()).strip("-")
    slug = _clean_cpu_brand(raw_brand)
    if slug and mach:
        return slug if (slug == mach or slug.endswith(f"-{mach}")) else f"{slug}-{mach}"
    return slug or mach or platform.system().lower()


def default_jsonl_path(
    repo_root: Path | None = None, *, arch: str | None = None
) -> Path:
    """Return the default architecture-named benchmark JSONL path."""
    root = repo_root or Path(__file__).resolve().parents[2]
    return root / "benchmarks" / f"{arch or arch_slug()}.jsonl"


def host_id() -> str:
    """Return a normalized machine identifier separating cluster EPYC nodes from local laptops."""
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("r6525"):
        return "epyc-7443"
    return f"{platform.system().lower()}-{platform.machine().lower()}"


def load_pyscf_refs(
    path: Path | None = None, *, host: str | None = None
) -> dict[str, dict[str, float]]:
    """Load cached PySCF reference energies and wall times for ``host`` (default: current machine)."""
    p = path or _PYSCF_REFS_PATH
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not raw:
        return {}
    hid = host or host_id()
    if hid in raw and isinstance(raw[hid], dict):
        return raw[hid]
    first_val = next(iter(raw.values()))
    if isinstance(first_val, dict) and "energy_ha" in first_val:
        return raw
    return {}


def _eval_pyscf_cell(
    spec: MoleculeSpec, basis: str, cname: str
) -> dict[str, Any] | None:
    """Run one calculation in PySCF via its registered oracle and return metrics + wall_s."""
    calc = get_calc(cname)
    if calc.pyscf_fn is None:
        return None
    from pyscf import gto

    m = gto.M(
        atom=spec.atoms,
        basis=basis,
        charge=spec.charge,
        spin=spec.spin,
        ecp=spec.extra.get("ecp"),
        unit="Angstrom",
        verbose=0,
    )
    t0 = time.perf_counter()
    out = calc.pyscf_fn(m, spec)
    if out is None:
        return None
    rec: dict[str, Any] = {"wall_s": round(time.perf_counter() - t0, 6)}
    rec.update(out)
    return rec


def record_pyscf_refs(
    cells: Sequence[MatrixCell] | None = None,
    *,
    basis: str | None = None,
    threads: int = 0,
    out_path: Path | None = None,
    host: str | None = None,
    merge: bool = True,
) -> dict[str, dict[str, float]]:
    """Regenerate or extend tests/matrix/pyscf_refs.json for ``host`` (default: current machine)."""
    from pyscf import lib as pyscf_lib

    nthreads = int(threads) if threads > 0 else default_threads(default_workers())
    pyscf_lib.num_threads(nthreads)

    hid = host or host_id()
    target_path = out_path or _PYSCF_REFS_PATH
    all_refs: dict[str, dict[str, dict[str, float]]] = {}
    if target_path.exists():
        loaded = json.loads(target_path.read_text(encoding="utf-8"))
        if (
            loaded
            and isinstance(next(iter(loaded.values())), dict)
            and "energy_ha" not in next(iter(loaded.values()))
        ):
            all_refs = loaded
    refs: dict[str, dict[str, float]] = dict(all_refs.get(hid, {})) if merge else {}
    target_cells = list(cells) if cells is not None else build_matrix()

    for cell in target_cells:
        b = basis or cell.mol.basis
        key = f"{cell.mol.name}__{b}__{cell.calc.name}"
        rec = _eval_pyscf_cell(cell.mol, b, cell.calc.name)
        if rec is not None:
            refs[key] = rec

    all_refs[hid] = refs
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp.write_text(json.dumps(all_refs, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target_path)
    return refs


def git_tag(repo_root: Path | None = None) -> str:
    """Return short git commit hash with '-dirty' suffix if tracked files have uncommitted edits."""
    root = repo_root or Path(__file__).resolve().parents[2]
    r = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    sha = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"
    d = subprocess.run(
        ["git", "diff", "--quiet", "HEAD"], cwd=root, capture_output=True, check=False
    )
    return f"{sha}-dirty" if d.returncode == 1 else sha


def _worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    t = str(max(1, int(threads)))
    env["OMP_NUM_THREADS"] = t
    env["OPENBLAS_NUM_THREADS"] = t
    env["VECLIB_MAXIMUM_THREADS"] = t
    env["MKL_NUM_THREADS"] = t
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    return env


def _parse_worker_stdout(stdout_bytes: bytes) -> CellResult | None:
    for raw in reversed(stdout_bytes.decode("utf-8", errors="replace").splitlines()):
        if raw.startswith(_RESULT_PREFIX):
            return CellResult(**json.loads(raw[len(_RESULT_PREFIX) :]))
    return None


def load_results(path: Path) -> list[dict[str, Any]]:
    """Load all benchmark records from a JSONL file or directory."""
    p = Path(path)
    if p.is_dir():
        cand = p / f"{arch_slug()}.jsonl"
        if cand.exists():
            jsonl_path = cand
        elif (p / "results.jsonl").exists():
            jsonl_path = p / "results.jsonl"
        else:
            found = sorted(p.glob("*.jsonl"))
            jsonl_path = found[0] if found else cand
    else:
        jsonl_path = p
    if not jsonl_path.exists():
        return []
    return [
        json.loads(ln)
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def hotspots(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate C-trace span self-time hotspots across cell records."""
    acc_map: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total_self_s": 0.0,
            "total_s": 0.0,
            "total_calls": 0,
            "cells": set(),
            "max_cell_self_s": 0.0,
            "worst_cell": "",
        }
    )
    for rec in records:
        cid = f"{rec['molecule']}__{rec['calc']}"
        for sp in rec.get("spans") or []:
            self_s = float(sp.get("self_s", 0.0))
            acc = acc_map[(sp.get("cat", ""), sp.get("name", ""))]
            acc["total_self_s"] += self_s
            acc["total_s"] += float(sp.get("total_s", 0.0))
            acc["total_calls"] += int(sp.get("count", 0))
            acc["cells"].add(cid)
            if self_s > acc["max_cell_self_s"]:
                acc["max_cell_self_s"] = self_s
                acc["worst_cell"] = cid
    total_self = sum(v["total_self_s"] for v in acc_map.values())
    rows: list[dict[str, Any]] = []
    for (cat, name), acc in sorted(
        acc_map.items(), key=lambda kv: kv[1]["total_self_s"], reverse=True
    ):
        rows.append(
            {
                "cat": cat,
                "name": name,
                "total_self_s": acc["total_self_s"],
                "total_s": acc["total_s"],
                "pct_of_total_self": (100.0 * acc["total_self_s"] / total_self)
                if total_self > 0.0
                else 0.0,
                "total_calls": acc["total_calls"],
                "n_cells": len(acc["cells"]),
                "max_cell_self_s": acc["max_cell_self_s"],
                "worst_cell": acc["worst_cell"],
            }
        )
    return rows


async def _run_one_cell(
    cell: MatrixCell,
    config: RunnerConfig,
    sem: asyncio.Semaphore,
    io_lock: asyncio.Lock,
    repo_root: Path,
    existing: dict[str, CellResult],
) -> CellResult:
    if config.resume and cell.cell_id in existing:
        res = existing[cell.cell_id]
        if not config.quiet:
            async with io_lock:
                print(json.dumps(res.to_dict(), default=str), flush=True)
        return res

    timeout_s = config.timeout_s
    if not config.user_set_timeout and cell.calc.default_timeout is not None:
        timeout_s = float(cell.calc.default_timeout)

    cmd = [
        sys.executable,
        "-m",
        "tests.matrix",
        "--_worker",
        cell.mol.name,
        cell.calc.name,
    ]
    trace_dir = config.resolved_trace_dir()
    if trace_dir is not None:
        cmd.extend(["--out", str(trace_dir)])
    if config.basis:
        cmd.extend(["--_basis", config.basis])

    async with sem:
        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(repo_root),
            env=_worker_env(config.threads_per_worker),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        stdout_bytes = b""
        stderr_bytes = b""
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=5.0
                )
            except TimeoutError:
                await proc.wait()
        wall = time.monotonic() - t0
        rc = proc.returncode if proc.returncode is not None else -9

    if timed_out:
        res = CellResult(
            molecule=cell.mol.name,
            tier=cell.mol.tier,
            natm=cell.mol.natm,
            basis=config.basis or cell.mol.basis,
            calc=cell.calc.name,
            category=cell.calc.category,
            status="timeout",
            wall_s=wall,
            returncode=rc,
            error=f"Timed out after {timeout_s:.1f}s",
            timestamp=datetime.now(UTC).isoformat(),
        )
    else:
        parsed = _parse_worker_stdout(stdout_bytes)
        if parsed is not None:
            res = parsed
        else:
            err_tail = stderr_bytes.decode("utf-8", errors="replace").strip()[-1200:]
            res = CellResult(
                molecule=cell.mol.name,
                tier=cell.mol.tier,
                natm=cell.mol.natm,
                basis=config.basis or cell.mol.basis,
                calc=cell.calc.name,
                category=cell.calc.category,
                status="crash",
                wall_s=wall,
                returncode=rc,
                error=f"Worker exited with rc={rc} without result JSON.\n{err_tail}",
                timestamp=datetime.now(UTC).isoformat(),
            )

    line = json.dumps(res.to_dict(), default=str)
    jsonl_path = config.resolved_jsonl_path(repo_root)
    async with io_lock:
        with jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")
        if not config.quiet:
            print(line, flush=True)
    return res


async def _run_matrix_async(
    cells: list[MatrixCell], config: RunnerConfig, repo_root: Path
) -> list[CellResult]:
    existing: dict[str, CellResult] = {}
    jsonl_path = config.resolved_jsonl_path(repo_root)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = config.resolved_trace_dir()
    if trace_dir is not None:
        (trace_dir / "traces").mkdir(parents=True, exist_ok=True)
    if not config.resume and jsonl_path.exists():
        jsonl_path.unlink()
    if config.resume:
        for rec in load_results(jsonl_path):
            existing[f"{rec['molecule']}__{rec['calc']}"] = CellResult(**rec)

    sem = asyncio.Semaphore(max(1, int(config.workers)))
    io_lock = asyncio.Lock()
    tasks = [
        asyncio.create_task(
            _run_one_cell(cell, config, sem, io_lock, repo_root, existing)
        )
        for cell in cells
    ]
    return list(await asyncio.gather(*tasks))


def run_matrix(
    cells: list[MatrixCell],
    config: RunnerConfig,
    *,
    repo_root: Path | None = None,
) -> list[CellResult]:
    """Run all benchmark cases asynchronously in a bounded bucket and stream JSONL output."""
    root = repo_root or Path(__file__).resolve().parents[2]
    return asyncio.run(_run_matrix_async(cells, config, root))


__all__ = [
    "CALCULATIONS",
    "MOLECULES",
    "CalcSpec",
    "CellResult",
    "MatrixCell",
    "MoleculeSpec",
    "RunnerConfig",
    "arch_slug",
    "build_matrix",
    "default_jsonl_path",
    "default_threads",
    "default_workers",
    "get_calc",
    "get_molecule",
    "git_tag",
    "host_id",
    "hotspots",
    "load_pyscf_refs",
    "load_results",
    "record_pyscf_refs",
    "register_calc",
    "run_cell",
    "run_matrix",
    "select_calcs",
    "select_molecules",
]
