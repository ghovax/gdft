"""Automated Molecule x Calculation matrix runner, tracer, and hotspot reporter for gdft."""

from __future__ import annotations

from . import calculations as _calculations  # noqa: F401
from .molecules import MOLECULES
from .registry import (
    CALCULATIONS,
    CalcSpec,
    CellResult,
    MatrixCell,
    MoleculeSpec,
    build_matrix,
    get_calc,
    get_molecule,
    register_calc,
    select_calcs,
    select_molecules,
)
from .report import generate_reports
from .runner import RunnerConfig, run_matrix

__all__ = [
    "CALCULATIONS",
    "MOLECULES",
    "CalcSpec",
    "CellResult",
    "MatrixCell",
    "MoleculeSpec",
    "RunnerConfig",
    "build_matrix",
    "generate_reports",
    "get_calc",
    "get_molecule",
    "register_calc",
    "run_matrix",
    "select_calcs",
    "select_molecules",
]
