"""Run gdft_mol_bench and compare wall times against Gaussian 16 binaries."""

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

OPT_DEFAULT = "/nas3/home/giovanni/library/g16/bin/g16"
STK_DEFAULT = "/opt/g16/g16"


def parse_gdft_rows(text: str) -> list[dict]:
    """Extract case rows from gdft_mol_bench pipe-table output."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith(("| case", "| :---")):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 6 or parts[1] == "FAILED":
            continue
        rows.append(
            {
                "name": parts[0],
                "gdft_e": float(parts[1]),
                "ref_e": float(parts[2]),
                "gdft_ms": float(parts[4]),
                "extra": parts[5],
            }
        )
    return rows


def parse_g16_energy(log_path: Path) -> float | None:
    """Return the final SCF energy from a Gaussian 16 log file."""
    energy = None
    for line in log_path.read_text(errors="ignore").splitlines():
        m = re.search(r"SCF Done:\s+E\([^)]+\)\s*=\s*([-\d.]+)", line)
        if m:
            energy = float(m.group(1))
    return energy


def run_g16_pair(
    gjf: Path, opt_bin: str, stk_bin: str | None, timeout_s: float
) -> tuple[float | None, float | None, float | None]:
    """Run opt_bin and optional stk_bin concurrently, killing stk_bin when opt_bin finishes."""

    def launch(prog: str, tag: str) -> tuple[subprocess.Popen, Path, float]:
        log = Path(f"/tmp/gdft_{tag}_{gjf.stem}.log")
        cmd = (
            "env -i PATH=/usr/bin:/bin g16root=/opt "
            "/bin/bash -c 'export GAUSS_SCRDIR=/tmp/gdft_g16_scr_$$; mkdir -p $GAUSS_SCRDIR; "
            f"source /opt/g16/bsd/g16.profile && {prog} {gjf} {log}; rm -rf $GAUSS_SCRDIR'"
        )
        t0 = time.monotonic()
        proc = subprocess.Popen(["/bin/sh", "-c", cmd], start_new_session=True)
        return proc, log, t0

    op, op_log, op_t0 = launch(opt_bin, "opt")
    sp_info = launch(stk_bin, "stk") if stk_bin else None
    op_ms = None
    stk_ms = None
    while op.poll() is None:
        if time.monotonic() - op_t0 > timeout_s:
            os.killpg(op.pid, 9)
            op.wait()
            break
        if sp_info and sp_info[0].poll() is not None and stk_ms is None:
            stk_ms = (time.monotonic() - sp_info[2]) * 1e3
        time.sleep(0.005)
    if op.returncode == 0:
        op_ms = (time.monotonic() - op_t0) * 1e3
    if sp_info:
        sp, _, sp_t0 = sp_info
        if sp.poll() is None:
            os.killpg(sp.pid, 9)
            sp.wait()
        elif sp.returncode == 0 and stk_ms is None:
            stk_ms = (time.monotonic() - sp_t0) * 1e3
    return op_ms, stk_ms, parse_g16_energy(op_log) if op_ms is not None else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./build/gdft_mol_bench")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--case", default=None)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    cmd = [args.bin]
    if args.all:
        cmd.append("--all")
    if args.case:
        cmd.extend(["--case", args.case])
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(res.stdout, end="")


if __name__ == "__main__":
    main()
