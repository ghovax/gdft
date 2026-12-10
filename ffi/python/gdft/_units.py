"""Internal CODATA physical constants and duck-typed Pint boundary helpers.

This module is strictly private to ``gdft``. External callers should create and manage
their own standard ``pint.UnitRegistry()`` directly; public ``gdft`` API boundaries
accept any user-created ``pint.Quantity`` via duck-typing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Authoritative CODATA 2018 physical constants for internal C-boundary float64 conversions
BOHR: float = 0.529177210903
"""Bohr radius in Angstrom (a_0 / A)."""

BOHR_PER_ANG: float = 1.0 / BOHR
"""Bohr per Angstrom."""

HARTREE_EV: float = 27.211386245988
"""Hartree energy in electronvolts (E_h / eV)."""

HARTREE_KCAL: float = 627.5094740631
"""Hartree energy in kcal/mol."""

HARTREE_KJ: float = 2625.4996394799
"""Hartree energy in kJ/mol."""

HARTREE_CM: float = 219474.6313632
"""Hartree energy in reciprocal centimeters (cm^-1)."""

HARTREE_J: float = 4.3597447222071e-18
"""Hartree energy in Joules (J)."""

SPEED_LIGHT_AU: float = 137.035999084
"""Speed of light in atomic units (1 / alpha)."""

AU_FS: float = 0.024188843265857
"""Atomic unit of time (hbar / E_h) in femtoseconds."""

AU_GPA: float = 29421.015697
"""Atomic unit of stress/pressure (E_h / a_0^3) in GPa."""

AU_DEBYE: float = 2.541746473
"""Atomic unit of electric dipole moment (e * a_0) in Debye."""

AU_KELVIN: float = 315775.02480407
"""Atomic unit of temperature (E_h / k_B) in Kelvin."""

AU_MHZ: float = 6.579683920502e9
"""Atomic unit of frequency (E_h / h) in MHz."""

AMU_ME: float = 1822.888486209
"""Unified atomic mass unit (Da / amu) in electron masses (m_e)."""


def is_pint_quantity(val: Any) -> bool:
    """Return True if ``val`` is a duck-typed ``pint.Quantity`` with ``.to`` and ``.magnitude``."""
    return hasattr(val, "magnitude") and hasattr(val, "to") and hasattr(val, "units")


def bohr_value(val: Any, default_scale: float = 1.0) -> float | np.ndarray:
    """Convert a scalar, array, or user-created ``pint.Quantity`` length into float64 bohr."""
    if is_pint_quantity(val):
        mag = val.to("bohr").magnitude
        if isinstance(mag, np.ndarray):
            return np.asarray(mag, dtype=np.float64)
        return float(mag)
    if isinstance(val, np.ndarray):
        return np.asarray(val, dtype=np.float64) * float(default_scale)
    return float(val) * float(default_scale)


def hartree_value(val: Any, default_scale: float = 1.0) -> float | np.ndarray:
    """Convert a scalar, array, or user-created ``pint.Quantity`` energy into float64 hartree."""
    if is_pint_quantity(val):
        mag = val.to("hartree").magnitude
        if isinstance(mag, np.ndarray):
            return np.asarray(mag, dtype=np.float64)
        return float(mag)
    if isinstance(val, np.ndarray):
        return np.asarray(val, dtype=np.float64) * float(default_scale)
    return float(val) * float(default_scale)


def kelvin_value(val: Any) -> float:
    """Convert a scalar or user-created ``pint.Quantity`` temperature into float64 Kelvin."""
    if is_pint_quantity(val):
        return float(val.to("kelvin").magnitude)
    return float(val)
