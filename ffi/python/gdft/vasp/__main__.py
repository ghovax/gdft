"""Module CLI entry point for ``python -m gdft.vasp``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .runner import run_vasp


def main(argv: Sequence[str] | None = None) -> int:
    """Run a VASP job in ``workdir``, reading ``POSCAR``/``INCAR``/``KPOINTS``/optional ``POTCAR``."""
    parser = argparse.ArgumentParser(
        prog="python -m gdft.vasp",
        description="Run a native VASP plane-wave DFT calculation backed by C11 gdft.pbc.pw.",
    )
    parser.add_argument(
        "workdir",
        nargs="?",
        default=".",
        help="Directory containing POSCAR, INCAR, KPOINTS, and optional POTCAR (default: current directory).",
    )
    parser.add_argument(
        "--potcar-dir",
        default=None,
        help="Optional user-supplied VASP POTCAR directory (overrides VASP_PP_PATH when POTCAR file is absent).",
    )
    parser.add_argument(
        "--nthreads",
        type=int,
        default=0,
        help="Number of C11 worker threads (0 = auto).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    wdir = Path(args.workdir)
    poscar_path = wdir / "POSCAR"
    if not poscar_path.is_file():
        raise FileNotFoundError(f"POSCAR not found in {wdir}")

    poscar_text = poscar_path.read_text(encoding="utf-8")
    incar_path = wdir / "INCAR"
    incar_text = incar_path.read_text(encoding="utf-8") if incar_path.is_file() else ""
    kpoints_path = wdir / "KPOINTS"
    kpoints_text = kpoints_path.read_text(encoding="utf-8") if kpoints_path.is_file() else None
    potcar_path = wdir / "POTCAR"
    potcar_text = potcar_path.read_text(encoding="utf-8", errors="replace") if potcar_path.is_file() else None

    res = run_vasp(
        poscar=poscar_text,
        incar=incar_text,
        kpoints=kpoints_text,
        potcar=potcar_text,
        potcar_dir=None if potcar_text is not None else args.potcar_dir,
        nthreads=int(args.nthreads),
    )

    (wdir / "OUTCAR").write_text(res.outcar(), encoding="utf-8")
    (wdir / "OSZICAR").write_text(res.oszicar(), encoding="utf-8")
    (wdir / "CONTCAR").write_text(res.contcar(), encoding="utf-8")
    (wdir / "vasprun.xml").write_text(res.vasprun_xml(), encoding="utf-8")
    (wdir / "EIGENVAL").write_text(res.eigenval(), encoding="utf-8")
    return 0 if res.converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
