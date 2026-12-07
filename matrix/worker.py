"""Isolated subprocess worker executing one (molecule, calculation) cell with C tracing."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

import gdft

from . import calculations as _calculations  # noqa: F401
from .molecules import MOLECULES  # noqa: F401
from .registry import CellResult, get_calc, get_molecule


def _peak_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run_cell_in_process(
    mol_name: str,
    calc_name: str,
    out_dir: Path,
    *,
    basis_override: str | None = None,
) -> CellResult:
    """Execute one matrix cell in-process with TraceSession and write result + trace JSON."""
    spec = get_molecule(mol_name)
    calc = get_calc(calc_name)
    basis = basis_override or spec.basis
    cell_id = f"{spec.name}__{calc.name}"
    trace_path = out_dir / "traces" / f"{cell_id}.trace.json"
    result_path = out_dir / "results" / f"{cell_id}.json"

    status = "ok"
    metrics: dict = {}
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

    if trace_path.exists():
        trace_rel = str(trace_path.relative_to(out_dir))

    wall_s = float(ts.wall_s)
    span_rows = []
    for sp in ts.spans:
        pct = (100.0 * sp.self_s / wall_s) if wall_s > 0.0 else 0.0
        row = sp.to_dict()
        row["pct_of_wall"] = pct
        span_rows.append(row)

    res = CellResult(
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
        trace_file=trace_rel,
        error=error,
        timestamp=datetime.now(UTC).isoformat(),
    )
    _atomic_write_json(result_path, res.to_dict())
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute one gdft matrix cell.")
    parser.add_argument("--mol", required=True)
    parser.add_argument("--calc", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--basis", default=None)
    args = parser.parse_args(argv)
    res = run_cell_in_process(args.mol, args.calc, args.out, basis_override=args.basis)
    return 0 if res.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
