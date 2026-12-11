"""Minimal CLI entry point for ``python -m tests.matrix``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import (
    _RESULT_PREFIX,
    RunnerConfig,
    arch_slug,
    build_matrix,
    default_jsonl_path,
    default_workers,
    git_tag,
    run_cell,
    run_matrix,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tests.matrix")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL file or directory (default: benchmarks/<arch>.jsonl).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="Concurrent worker bucket size.",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-case timeout in seconds (default: 180.0).",
    )
    p.add_argument(
        "--_worker",
        nargs=2,
        metavar=("MOL", "CALC"),
        default=None,
        help=argparse.SUPPRESS,
    )
    p.add_argument("--_basis", default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args._worker is not None:
        mol_name, calc_name = args._worker
        res = run_cell(mol_name, calc_name, args.out, basis_override=args._basis)
        print(f"{_RESULT_PREFIX}{json.dumps(res.to_dict(), default=str)}", flush=True)
        return 0 if res.status == "ok" else 1

    user_set_timeout = args.timeout is not None
    if args.out is None:
        out_dir = None
        jsonl_path = default_jsonl_path()
    elif args.out.suffix == ".jsonl":
        out_dir = None
        jsonl_path = args.out
    else:
        out_dir = (
            args.out.with_name(f"gdft-matrix-{git_tag()}")
            if args.out.name == "gdft-matrix"
            else args.out
        )
        jsonl_path = out_dir / f"{arch_slug()}.jsonl"
    cfg = RunnerConfig(
        out_dir=out_dir,
        jsonl_path=jsonl_path,
        workers=args.workers,
        timeout_s=float(args.timeout) if user_set_timeout else 180.0,
        user_set_timeout=user_set_timeout,
    )
    results = run_matrix(build_matrix(), cfg)
    return 0 if all(r.status == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
