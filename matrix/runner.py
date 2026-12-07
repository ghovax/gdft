"""Asynchronous bounded worker-pool ('bucket') matrix runner streaming to results.jsonl."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .registry import CellResult, MatrixCell

_RESULT_PREFIX = "GDFT_CELL_JSON:"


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
            data = json.loads(raw[len(_RESULT_PREFIX) :])
            return CellResult(**data)
    return None


def _load_existing_jsonl(jsonl_path: Path) -> dict[str, CellResult]:
    existing: dict[str, CellResult] = {}
    if not jsonl_path.exists():
        return existing
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        data = json.loads(raw)
        cid = f"{data['molecule']}__{data['calc']}"
        existing[cid] = CellResult(**data)
    return existing


async def _run_one_cell(
    cell: MatrixCell,
    config: RunnerConfig,
    sem: asyncio.Semaphore,
    jsonl_lock: asyncio.Lock,
    progress: dict[str, int],
    total: int,
    repo_root: Path,
    existing: dict[str, CellResult],
) -> CellResult:
    if config.resume and cell.cell_id in existing:
        res = existing[cell.cell_id]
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

    async with jsonl_lock:
        with (config.out_dir / "results.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(res.to_dict(), default=str) + "\n")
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
    (config.out_dir / "traces").mkdir(parents=True, exist_ok=True)
    jsonl_path = config.out_dir / "results.jsonl"
    if not config.resume and jsonl_path.exists():
        jsonl_path.unlink()
    existing = _load_existing_jsonl(jsonl_path) if config.resume else {}

    sem = asyncio.Semaphore(max(1, int(config.workers)))
    jsonl_lock = asyncio.Lock()
    progress = {"done": 0}
    tasks = [
        asyncio.create_task(
            _run_one_cell(
                cell, config, sem, jsonl_lock, progress, len(cells), repo_root, existing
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
    """Run all matrix cells asynchronously in a bounded bucket and stream to results.jsonl."""
    root = repo_root or Path(__file__).resolve().parent.parent
    return asyncio.run(_run_matrix_async(cells, config, root))
