"""Internal Pint-backed physical constants and unit conversion helpers.

This module is strictly private to ``gdft``. It owns a single private ``_UREG``
``pint.UnitRegistry`` so all physical constants and unit-string conversions derive
from Pint without exposing a global registry to external callers. Public ``gdft``
API boundaries continue to accept any caller-owned ``pint.Quantity`` or ``pint.Unit``
via duck-typing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pint

_UREG: pint.UnitRegistry = pint.UnitRegistry()

_CONTEXTS: tuple[str, ...] = ("energy", "spectroscopy", "boltzmann", "chemistry")

# Physical constants derived directly from Pint (no hand-coded CODATA literals)
BOHR: float = float(_UREG.Quantity(1.0, "bohr").to("angstrom").magnitude)
"""Bohr radius in Angstrom (a_0 / A)."""

BOHR_PER_ANG: float = float(_UREG.Quantity(1.0, "angstrom").to("bohr").magnitude)
"""Bohr per Angstrom."""

HARTREE_EV: float = float(_UREG.Quantity(1.0, "hartree").to("eV").magnitude)
"""Hartree energy in electronvolts (E_h / eV)."""

HARTREE_KCAL: float = float(_UREG.Quantity(1.0, "hartree").to("kcal/mol", *_CONTEXTS).magnitude)
"""Hartree energy in kcal/mol."""

HARTREE_KJ: float = float(_UREG.Quantity(1.0, "hartree").to("kJ/mol", *_CONTEXTS).magnitude)
"""Hartree energy in kJ/mol."""

HARTREE_CM: float = float(_UREG.Quantity(1.0, "hartree").to("cm^-1", *_CONTEXTS).magnitude)
"""Hartree energy in reciprocal centimeters (cm^-1)."""

HARTREE_J: float = float(_UREG.Quantity(1.0, "hartree").to("J").magnitude)
"""Hartree energy in Joules (J)."""

SPEED_LIGHT_AU: float = float(_UREG.Quantity(1.0, "speed_of_light").to("bohr / atomic_unit_of_time").magnitude)
"""Speed of light in atomic units (1 / alpha)."""

AU_FS: float = float(_UREG.Quantity(1.0, "atomic_unit_of_time").to("fs").magnitude)
"""Atomic unit of time (hbar / E_h) in femtoseconds."""

AU_GPA: float = float(_UREG.Quantity(1.0, "hartree / bohr**3").to("GPa").magnitude)
"""Atomic unit of stress/pressure (E_h / a_0^3) in GPa."""

AU_DEBYE: float = float(_UREG.Quantity(1.0, "elementary_charge * bohr").to("debye").magnitude)
"""Atomic unit of electric dipole moment (e * a_0) in Debye."""

AU_KELVIN: float = float(_UREG.Quantity(1.0, "hartree").to("kelvin", *_CONTEXTS).magnitude)
"""Atomic unit of temperature (E_h / k_B) in Kelvin."""

AU_MHZ: float = float(_UREG.Quantity(1.0, "hartree").to("MHz", *_CONTEXTS).magnitude)
"""Atomic unit of frequency (E_h / h) in MHz."""

AMU_ME: float = float(_UREG.Quantity(1.0, "amu").to("electron_mass").magnitude)
"""Unified atomic mass unit (Da / amu) in electron masses (m_e)."""

AMU_KG: float = float(_UREG.Quantity(1.0, "amu").to("kg").magnitude)
"""Unified atomic mass unit (Da / amu) in kilograms (kg)."""

PLANCK_SI: float = float(_UREG.Quantity(1.0, "planck_constant").to("J * s").magnitude)
"""Planck constant in SI units (J * s)."""

KB_SI: float = float(_UREG.Quantity(1.0, "boltzmann_constant").to("J / K").magnitude)
"""Boltzmann constant in SI units (J / K)."""

SPEED_LIGHT_SI: float = float(_UREG.Quantity(1.0, "speed_of_light").to("m / s").magnitude)
"""Speed of light in vacuum in SI units (m / s)."""

ATM_PA: float = float(_UREG.Quantity(1.0, "atm").to("Pa").magnitude)
"""Standard atmosphere in Pascals (Pa)."""

_LENGTH_ALIASES: dict[str, str] = {
    "a": "angstrom",
    "ang": "angstrom",
    "angstrom": "angstrom",
    "angstroms": "angstrom",
    "b": "bohr",
    "bohr": "bohr",
    "au": "bohr",
    "a.u.": "bohr",
}

_ENERGY_ALIASES: dict[str, str] = {
    "au": "hartree",
    "a.u.": "hartree",
    "ha": "hartree",
    "eh": "hartree",
    "hartree": "hartree",
    "hartrees": "hartree",
    "ev": "eV",
    "mev": "meV",
    "kcal/mol": "kcal / mol",
    "kcal_mol": "kcal / mol",
    "kj/mol": "kJ / mol",
    "kj_mol": "kJ / mol",
    "cm-1": "cm^-1",
    "cm^-1": "cm^-1",
    "cm**-1": "cm^-1",
    "wavenumber": "cm^-1",
    "rcm": "cm^-1",
    "ghz": "GHz",
    "mhz": "MHz",
    "khz": "kHz",
    "thz": "THz",
    "hz": "Hz",
    "j": "J",
    "k": "kelvin",
    "kelvin": "kelvin",
}

_DIPOLE_ALIASES: dict[str, str] = {
    "debye": "debye",
    "d": "debye",
    "au": "elementary_charge * bohr",
    "a.u.": "elementary_charge * bohr",
    "e*bohr": "elementary_charge * bohr",
    "e*a0": "elementary_charge * bohr",
    "ea0": "elementary_charge * bohr",
    "e*ang": "elementary_charge * angstrom",
    "e*angstrom": "elementary_charge * angstrom",
    "e*a": "elementary_charge * angstrom",
}

_QUADRUPOLE_ALIASES: dict[str, str] = {
    "debyeangstrom": "debye * angstrom",
    "debyeang": "debye * angstrom",
    "debyea": "debye * angstrom",
    "debye*a": "debye * angstrom",
    "debye*ang": "debye * angstrom",
    "debye*angstrom": "debye * angstrom",
    "buckingham": "debye * angstrom",
    "au": "elementary_charge * bohr**2",
    "a.u.": "elementary_charge * bohr**2",
    "e*bohr^2": "elementary_charge * bohr**2",
    "e*bohr**2": "elementary_charge * bohr**2",
    "e*a0^2": "elementary_charge * bohr**2",
}

_TEMP_ALIASES: dict[str, str] = {
    "k": "kelvin",
    "kelvin": "kelvin",
    "c": "degC",
    "degc": "degC",
    "celsius": "degC",
    "f": "degF",
    "degf": "degF",
    "fahrenheit": "degF",
}

_PRESS_ALIASES: dict[str, str] = {
    "atm": "atm",
    "atmosphere": "atm",
    "pa": "pascal",
    "pascal": "pascal",
    "kpa": "kPa",
    "mpa": "MPa",
    "gpa": "GPa",
    "bar": "bar",
    "mbar": "mbar",
    "kbar": "kbar",
    "torr": "torr",
    "mmhg": "mmHg",
    "psi": "psi",
    "au": "hartree / bohr**3",
    "a.u.": "hartree / bohr**3",
}


def is_pint_quantity(val: Any) -> bool:
    """Return True if ``val`` is a duck-typed ``pint.Quantity`` with ``.to`` and ``.magnitude``."""
    return hasattr(val, "magnitude") and hasattr(val, "to") and hasattr(val, "units")


def is_pint_unit(unit: Any) -> bool:
    """Return True if ``unit`` is a duck-typed ``pint.Unit`` (not a string or Quantity)."""
    return not isinstance(unit, str) and hasattr(unit, "dimensionality") and not is_pint_quantity(unit)


def _parse_unit_str(unit_str: str, aliases: dict[str, str], kind: str) -> pint.Unit:
    raw = unit_str.strip()
    if not raw:
        raise ValueError(f"empty {kind} unit string")
    mapped = aliases.get(raw.lower())
    if mapped is not None:
        return _UREG.Unit(mapped)
    try:
        return _UREG.Unit(raw)
    except (pint.PintError, ValueError, TypeError):
        try:
            return _UREG.parse_units(raw, case_sensitive=False)
        except (pint.PintError, ValueError, TypeError) as exc:
            raise ValueError(f"unknown {kind} unit {unit_str!r}") from exc


def _convert_quantity(val: Any, target: str, *, use_contexts: bool = False) -> Any:
    """Convert a caller-owned duck-typed ``pint.Quantity`` into ``target``."""
    try:
        return val.to(target).magnitude
    except (pint.PintError, ValueError, TypeError):
        if use_contexts:
            return val.to(target, *_CONTEXTS).magnitude
        raise


def _convert_pint_unit_scale(unit: Any, target: str, kind: str, *, use_contexts: bool = False) -> float:
    """Return multiplicative scale converting 1 ``unit`` (caller ``pint.Unit``) into ``target``."""
    try:
        q = 1.0 * unit
        try:
            return float(q.to(target).magnitude)
        except (pint.PintError, ValueError, TypeError):
            if use_contexts:
                return float(q.to(target, *_CONTEXTS).magnitude)
            raise
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible {kind} unit {unit!r}") from exc


def _coerce_numeric(val: Any, scale: float, *, allow_complex: bool = False) -> float | complex | np.ndarray:
    if isinstance(val, np.ndarray):
        dtype = np.complex128 if (allow_complex and np.iscomplexobj(val)) else np.float64
        arr = np.asarray(val, dtype=dtype)
        return arr.copy() if scale == 1.0 else arr * scale
    if allow_complex and isinstance(val, (complex, np.complexfloating)):
        return complex(val) * scale
    return float(val) * scale


@lru_cache(maxsize=256)
def _bohr_str_scale(unit_str: str) -> float:
    u = _parse_unit_str(unit_str, _LENGTH_ALIASES, "length")
    try:
        return float(_UREG.Quantity(1.0, u).to("bohr").magnitude)
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible length unit {unit_str!r}") from exc


@lru_cache(maxsize=256)
def _hartree_str_scale(unit_str: str) -> float:
    u = _parse_unit_str(unit_str, _ENERGY_ALIASES, "energy")
    try:
        return float(_UREG.Quantity(1.0, u).to("hartree", *_CONTEXTS).magnitude)
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible energy unit {unit_str!r}") from exc


@lru_cache(maxsize=256)
def _dipole_str_scale(unit_str: str) -> float:
    u = _parse_unit_str(unit_str, _DIPOLE_ALIASES, "dipole")
    try:
        return float(_UREG.Quantity(1.0, u).to("elementary_charge * bohr").magnitude)
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible dipole unit {unit_str!r}") from exc


@lru_cache(maxsize=256)
def _quadrupole_str_scale(unit_str: str) -> float:
    u = _parse_unit_str(unit_str, _QUADRUPOLE_ALIASES, "quadrupole")
    try:
        return float(_UREG.Quantity(1.0, u).to("elementary_charge * bohr**2").magnitude)
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible quadrupole unit {unit_str!r}") from exc


@lru_cache(maxsize=256)
def _press_str_scale(unit_str: str, target: str) -> float:
    u = _parse_unit_str(unit_str, _PRESS_ALIASES, "pressure")
    try:
        return float(_UREG.Quantity(1.0, u).to(target).magnitude)
    except (pint.PintError, ValueError, TypeError) as exc:
        raise ValueError(f"incompatible pressure unit {unit_str!r}") from exc


def bohr_scale(unit: Any) -> float:
    """Return multiplicative scale converting ``unit`` (string or ``pint.Unit``) into bohr."""
    if is_pint_unit(unit):
        return _convert_pint_unit_scale(unit, "bohr", "length")
    if isinstance(unit, str):
        return _bohr_str_scale(unit)
    raise ValueError(f"unknown coordinate unit {unit!r}")


def to_bohr(val: Any, unit: Any = None) -> float | np.ndarray:
    """Convert a scalar, array, or ``pint.Quantity`` length into float64 bohr."""
    if is_pint_quantity(val):
        mag = _convert_quantity(val, "bohr")
        if isinstance(mag, np.ndarray):
            return np.asarray(mag, dtype=np.float64)
        return float(mag)
    scale = 1.0 if unit is None else bohr_scale(unit)
    return _coerce_numeric(val, scale)  # type: ignore[return-value]


def from_bohr(val: Any, unit: Any) -> float | np.ndarray:
    """Convert a length in bohr (scalar, array, or ``pint.Quantity``) into ``unit``."""
    bohr_val = to_bohr(val) if is_pint_quantity(val) else val
    scale = 1.0 / bohr_scale(unit)
    return _coerce_numeric(bohr_val, scale)  # type: ignore[return-value]


def hartree_scale(unit: Any) -> float:
    """Return multiplicative scale converting ``unit`` (string or ``pint.Unit``) into Hartree."""
    if is_pint_unit(unit):
        return _convert_pint_unit_scale(unit, "hartree", "energy", use_contexts=True)
    if isinstance(unit, str):
        return _hartree_str_scale(unit)
    raise ValueError(f"unknown energy unit {unit!r}")


def to_hartree(val: Any, unit: Any = None) -> float | complex | np.ndarray:
    """Convert a scalar, array, or ``pint.Quantity`` energy into Hartree."""
    if is_pint_quantity(val):
        mag = _convert_quantity(val, "hartree", use_contexts=True)
        if isinstance(mag, np.ndarray):
            dtype = np.complex128 if np.iscomplexobj(mag) else np.float64
            return np.asarray(mag, dtype=dtype)
        return complex(mag) if isinstance(mag, (complex, np.complexfloating)) else float(mag)
    scale = 1.0 if unit is None else hartree_scale(unit)
    return _coerce_numeric(val, scale, allow_complex=True)


def from_hartree(val: Any, unit: Any) -> float | complex | np.ndarray:
    """Convert an energy/frequency in Hartree (scalar, array, or ``pint.Quantity``) into ``unit``."""
    ha_val = to_hartree(val) if is_pint_quantity(val) else val
    scale = 1.0 / hartree_scale(unit)
    return _coerce_numeric(ha_val, scale, allow_complex=True)


def dipole_au_scale(unit: Any) -> float:
    """Return multiplicative scale converting ``unit`` (string or ``pint.Unit``) into atomic units (e * bohr)."""
    if is_pint_unit(unit):
        return _convert_pint_unit_scale(unit, "elementary_charge * bohr", "dipole")
    if isinstance(unit, str):
        return _dipole_str_scale(unit)
    raise ValueError(f"unknown dipole unit {unit!r}")


def to_au_dipole(val: Any, unit: Any = None) -> float | np.ndarray:
    """Convert a dipole moment from ``unit`` (or ``pint.Quantity``) into atomic units (e * bohr)."""
    if is_pint_quantity(val):
        mag = _convert_quantity(val, "elementary_charge * bohr")
        if isinstance(mag, np.ndarray):
            return np.asarray(mag, dtype=np.float64)
        return float(mag)
    scale = 1.0 if unit is None else dipole_au_scale(unit)
    return _coerce_numeric(val, scale)  # type: ignore[return-value]


def from_au_dipole(val: Any, unit: Any) -> float | np.ndarray:
    """Convert a dipole moment in atomic units (e * bohr) into ``unit``."""
    au_val = to_au_dipole(val) if is_pint_quantity(val) else val
    scale = 1.0 / dipole_au_scale(unit)
    return _coerce_numeric(au_val, scale)  # type: ignore[return-value]


def quadrupole_au_scale(unit: Any) -> float:
    """Return multiplicative scale converting ``unit`` (string or ``pint.Unit``) into atomic units (e * bohr^2)."""
    if is_pint_unit(unit):
        return _convert_pint_unit_scale(unit, "elementary_charge * bohr**2", "quadrupole")
    if isinstance(unit, str):
        return _quadrupole_str_scale(unit)
    raise ValueError(f"unknown quadrupole unit {unit!r}")


def from_au_quadrupole(val: Any, unit: Any) -> float | np.ndarray:
    """Convert a quadrupole moment in atomic units (e * bohr^2) into ``unit``."""
    scale = 1.0 / quadrupole_au_scale(unit)
    return _coerce_numeric(val, scale)  # type: ignore[return-value]


def to_kelvin(val: Any, unit: Any = None) -> float:
    """Convert a scalar or ``pint.Quantity`` temperature into float64 Kelvin."""
    if is_pint_quantity(val):
        return float(_convert_quantity(val, "kelvin"))
    if unit is None:
        return float(val)
    if is_pint_unit(unit):
        reg = getattr(unit, "_REGISTRY", None)
        if reg is not None:
            return float(reg.Quantity(float(val), unit).to("kelvin").magnitude)
        return float((float(val) * unit).to("kelvin").magnitude)
    if isinstance(unit, str):
        u = _parse_unit_str(unit, _TEMP_ALIASES, "temperature")
        try:
            return float(_UREG.Quantity(float(val), u).to("kelvin").magnitude)
        except (pint.PintError, ValueError, TypeError) as exc:
            raise ValueError(f"incompatible temperature unit {unit!r}") from exc
    raise ValueError(f"unknown temperature unit {unit!r}")


def to_atm(val: Any, unit: Any = None) -> float:
    """Convert a scalar or ``pint.Quantity`` pressure into float64 standard atmospheres."""
    if is_pint_quantity(val):
        return float(_convert_quantity(val, "atm"))
    if unit is None:
        return float(val)
    if is_pint_unit(unit):
        return float(val) * _convert_pint_unit_scale(unit, "atm", "pressure")
    if isinstance(unit, str):
        return float(val) * _press_str_scale(unit, "atm")
    raise ValueError(f"unknown pressure unit {unit!r}")


def to_pascal(val: Any, unit: Any = None) -> float:
    """Convert a scalar or ``pint.Quantity`` pressure into float64 Pascals."""
    if is_pint_quantity(val):
        return float(_convert_quantity(val, "pascal"))
    if unit is None:
        return float(val)
    if is_pint_unit(unit):
        return float(val) * _convert_pint_unit_scale(unit, "pascal", "pressure")
    if isinstance(unit, str):
        return float(val) * _press_str_scale(unit, "pascal")
    raise ValueError(f"unknown pressure unit {unit!r}")


# Backwards-compatible boundary helpers
def bohr_value(val: Any, default_scale: float = 1.0) -> float | np.ndarray:
    """Convert a scalar, array, or user-created ``pint.Quantity`` length into float64 bohr."""
    if is_pint_quantity(val):
        return to_bohr(val)
    return _coerce_numeric(val, float(default_scale))  # type: ignore[return-value]


def hartree_value(val: Any, default_scale: float = 1.0) -> float | np.ndarray:
    """Convert a scalar, array, or user-created ``pint.Quantity`` energy into float64 hartree."""
    if is_pint_quantity(val):
        return to_hartree(val)  # type: ignore[return-value]
    return _coerce_numeric(val, float(default_scale))  # type: ignore[return-value]


def kelvin_value(val: Any) -> float:
    """Convert a scalar or user-created ``pint.Quantity`` temperature into float64 Kelvin."""
    return to_kelvin(val)
