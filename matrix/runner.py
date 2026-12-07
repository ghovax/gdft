"""Asynchronous bounded worker-pool ('bucket') matrix runner with per-cell timeouts."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .registry import CellResult, MatrixCell
from .report import generate_reports


@dataclass
class RunnerConfig:
    """Configuration for asynchronous matrix execution."""

    out_dir: Path
    workers: int = 4
    timeout_s: float = 180.0
    threads_per_worker: int = 1
    basis: str | None = None
    resume: bool = False
    quiet: bool = False
    user_set_timeout: bool = False


def _git_head(cwd: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    t = str(max(1, int(threads)))
    env["OMP_NUM_THREADS"] = t
    env["OPENBLAS_NUM_THREADS"] = t
    env["VECLIB_MAXIMUM_THREADS"] = t
    env["MKL_NUM_THREADS"] = t
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    return env


async def _run_one_cell(
    cell: MatrixCell,
    config: RunnerConfig,
    sem: asyncio.Semaphore,
    jsonl_lock: asyncio.Lock,
    progress: dict[str, int],
    total: int,
    repo_root: Path,
) -> CellResult:
    result_path = config.out_dir / "results" / f"{cell.cell_id}.json"
    if config.resume and result_path.exists():
        data = json.loads(result_path.read_text(encoding="utf-8"))
        res = CellResult(**data)
        async with jsonl_lock:
            progress["done"] += 1
            if not config.quiet:
                print(
                    f"[{progress['done']}/{total}] {cell.mol.name} x {cell.calc.name} -> {res.status} (resumed, {res.wall_s:.2f}s)",
                    flush=True,
                )
        return res

    timeout_s = config.timeout_s
    if not config.user_set_timeout and cell.calc.default_timeout is not None:
        timeout_s = float(cell.calc.default_timeout)

    cmd = [
        sys.executable,
        "-m",
        "matrix.worker",
        "--mol",
        cell.mol.name,
        "--calc",
        cell.calc.name,
        "--out",
        str(config.out_dir),
    ]
    if config.basis:
        cmd.extend(["--basis", config.basis])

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
        stderr_bytes = b""
        try:
            _, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            try:
                _, stderr_bytes = await asyncio.wait_for(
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
        _atomic_write_json(result_path, res.to_dict())
    elif result_path.exists():
        res = CellResult(**json.loads(result_path.read_text(encoding="utf-8")))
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
        _atomic_write_json(result_path, res.to_dict())

    summary_line = {k: v for k, v in res.to_dict().items() if k != "spans"}
    async with jsonl_lock:
        with (config.out_dir / "results.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(summary_line, default=str) + "\n")
        progress["done"] += 1
        if not config.quiet:
            top = res.spans[0]["name"] if res.spans else "-"
            print(
                f"[{progress['done']}/{total}] {res.molecule} x {res.calc} -> {res.status} ({res.wall_s:.2f}s, top={top})",
                flush=True,
            )
    return res


async def _run_matrix_async(
    cells: list[MatrixCell], config: RunnerConfig, repo_root: Path
) -> list[CellResult]:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    (config.out_dir / "results").mkdir(parents=True, exist_ok=True)
    (config.out_dir / "traces").mkdir(parents=True, exist_ok=True)
    if not config.resume and (config.out_dir / "results.jsonl").exists():
        (config.out_dir / "results.jsonl").unlink()

    manifest = {
        "git_head": _git_head(repo_root),
        "started_at": datetime.now(UTC).isoformat(),
        "workers": config.workers,
        "threads_per_worker": config.threads_per_worker,
        "timeout_s": config.timeout_s,
        "basis_override": config.basis,
        "total_cells": len(cells),
        "cells": [
            {
                "cell_id": c.cell_id,
                "molecule": c.mol.name,
                "calc": c.calc.name,
                "row_idx": c.row_idx,
                "col_idx": c.col_idx,
            }
            for c in cells
        ],
    }
    _atomic_write_json(config.out_dir / "manifest.json", manifest)

    sem = asyncio.Semaphore(max(1, int(config.workers)))
    jsonl_lock = asyncio.Lock()
    progress = {"done": 0}
    tasks = [
        asyncio.create_task(
            _run_one_cell(
                cell, config, sem, jsonl_lock, progress, len(cells), repo_root
            )
        )
        for cell in cells
    ]
    results = await asyncio.gather(*tasks)
    return list(results)


def run_matrix(
    cells: list[MatrixCell],
    config: RunnerConfig,
    *,
    repo_root: Path | None = None,
) -> list[CellResult]:
    """Run all matrix cells asynchronously in a bounded bucket and generate reports."""
    root = repo_root or Path(__file__).resolve().parent.parent
    results = asyncio.run(_run_matrix_async(cells, config, root))
    generate_reports(config.out_dir)
    return results
