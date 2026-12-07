"""Command-line interface for running and inspecting the gdft Molecule x Calculation matrix."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from . import calculations as _calculations  # noqa: F401
from .molecules import MOLECULES
from .registry import CALCULATIONS, build_matrix, select_calcs, select_molecules
from .report import load_frames
from .runner import RunnerConfig, run_matrix


def _split_csv(val: str | None) -> list[str]:
    if not val:
        return []
    return [x.strip() for x in val.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m matrix",
        description="Run the gdft Molecule x Calculation FFI matrix with C tracing and hotspot reporting.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: matrix_results/<timestamp>).",
    )
    p.add_argument(
        "--order",
        choices=("row", "col", "complexity", "custom"),
        default="row",
        help="Execution order across the matrix (default: row).",
    )
    p.add_argument(
        "--molecules",
        default=None,
        help="Comma-separated molecule names/globs/tier:<t>/tag:<t>.",
    )
    p.add_argument(
        "--calcs",
        default=None,
        help="Comma-separated calc names/globs/cat:<c>/tag:<t>.",
    )
    p.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated exclusion patterns (mol:calc, glob, tag:...).",
    )
    p.add_argument(
        "--pairs",
        default=None,
        help="Comma-separated mol:calc pairs for --order custom.",
    )
    p.add_argument(
        "--basis", default=None, help="Override basis set for all selected molecules."
    )
    p.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 2),
        help="Async worker bucket concurrency (default: min(4, cpu_count)).",
    )
    p.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="OMP/BLAS threads per worker (default: 1).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-cell timeout in seconds (default: 180.0).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells with existing results in --out.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List registered molecules and calculations and exit.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the ordered matrix cells and exit.",
    )
    p.add_argument(
        "--report-only",
        type=Path,
        default=None,
        help="Regenerate reports from an existing --out dir.",
    )
    p.add_argument(
        "--quiet", action="store_true", help="Suppress per-cell progress output."
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list:
        print(f"Molecules ({len(MOLECULES)}):")
        for m in MOLECULES:
            print(
                f"  {m.name:12s} tier={m.tier:6s} natm={m.natm:2d} chg={m.charge:+d} spin={m.spin} basis={m.basis}"
            )
        print(f"\nCalculations ({len(CALCULATIONS)}):")
        for c in CALCULATIONS:
            print(
                f"  {c.name:14s} cat={c.category:6s} cost={c.cost_rank:2d} {c.description}"
            )
        return 0

    if args.report_only is not None:
        frames = load_frames(args.report_only)
        print(f"Loaded {len(frames['summary'])} cells from {args.report_only}")
        print("\nStatus Matrix:\n" + frames["matrix_status"].to_markdown())
        print("\nTop 15 Hotspots:\n" + frames["hotspots"].to_markdown(max_rows=15))
        return 0

    mols = select_molecules(_split_csv(args.molecules))
    calcs = select_calcs(_split_csv(args.calcs))
    cells = build_matrix(
        mols,
        calcs,
        order=args.order,
        exclude=_split_csv(args.exclude),
        custom_pairs=_split_csv(args.pairs),
    )

    if args.dry_run:
        print(f"Matrix cells ({len(cells)}, order={args.order}):")
        for idx, cell in enumerate(cells, 1):
            print(
                f"  {idx:4d}. {cell.mol.name:12s} x {cell.calc.name:14s} (tier={cell.mol.tier}, cat={cell.calc.category})"
            )
        return 0

    out_dir = args.out or (
        Path("matrix_results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    user_set_timeout = args.timeout is not None
    timeout_s = float(args.timeout) if user_set_timeout else 180.0

    cfg = RunnerConfig(
        out_dir=out_dir,
        workers=args.workers,
        timeout_s=timeout_s,
        threads_per_worker=args.threads_per_worker,
        basis=args.basis,
        resume=args.resume,
        quiet=args.quiet,
        user_set_timeout=user_set_timeout,
    )
    results = run_matrix(cells, cfg)
    n_ok = sum(1 for r in results if r.status == "ok")
    if not args.quiet:
        print(f"Completed {len(results)} cells ({n_ok} ok) -> {out_dir}")
    return 0 if n_ok == len(results) else 1
