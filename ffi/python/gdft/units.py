"""Single-source CODATA physical constants and pint-compatible atomic-unit conversions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Authoritative CODATA 2018 physical constants (consistent with gdft._bridge)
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

# Derived exact SI factors from the authoritative CODATA constants above
_BOHR_M: float = BOHR * 1.0e-10
_AU_FORCE_N: float = HARTREE_J / _BOHR_M
_AU_PRESSURE_PA: float = AU_GPA * 1.0e9
_AU_DIPOLE_CM: float = AU_DEBYE * (1.0e-21 / 299792458.0)

# Map normalized unit name -> (dimension, value_of_1_au_in_this_unit)
# so: val_in_unit = val_au * scale, and val_au = val_in_unit / scale.
_UNIT_TABLE: dict[str, tuple[str, float]] = {
    # Length (au = bohr)
    "bohr": ("length", 1.0),
    "a0": ("length", 1.0),
    "au_length": ("length", 1.0),
    "angstrom": ("length", BOHR),
    "ang": ("length", BOHR),
    "a": ("length", BOHR),
    "nm": ("length", BOHR * 0.1),
    "pm": ("length", BOHR * 100.0),
    "m": ("length", _BOHR_M),
    # Energy (au = hartree)
    "hartree": ("energy", 1.0),
    "eh": ("energy", 1.0),
    "ha": ("energy", 1.0),
    "au_energy": ("energy", 1.0),
    "ev": ("energy", HARTREE_EV),
    "electron_volt": ("energy", HARTREE_EV),
    "kilocalorie/mole": ("energy", HARTREE_KCAL),
    "kilojoule/mole": ("energy", HARTREE_KJ),
    "1/centimeter": ("energy", HARTREE_CM),
    "electron_volt/angstrom": ("force", HARTREE_EV / BOHR),
    "gigapascal": ("pressure", AU_GPA),
    "megahertz": ("frequency", AU_MHZ),
    "femtosecond": ("time", AU_FS),
    "kcal/mol": ("energy", HARTREE_KCAL),
    "kcal_mol": ("energy", HARTREE_KCAL),
    "kj/mol": ("energy", HARTREE_KJ),
    "kj_mol": ("energy", HARTREE_KJ),
    "cm^-1": ("energy", HARTREE_CM),
    "cm-1": ("energy", HARTREE_CM),
    "1/cm": ("energy", HARTREE_CM),
    "wavenumber": ("energy", HARTREE_CM),
    "j": ("energy", HARTREE_J),
    "joule": ("energy", HARTREE_J),
    # Force / gradient (au = hartree / bohr)
    "hartree/bohr": ("force", 1.0),
    "eh/bohr": ("force", 1.0),
    "ha/bohr": ("force", 1.0),
    "au_force": ("force", 1.0),
    "ev/angstrom": ("force", HARTREE_EV / BOHR),
    "ev/ang": ("force", HARTREE_EV / BOHR),
    "kcal/(mol*angstrom)": ("force", HARTREE_KCAL / BOHR),
    "kcal/mol/angstrom": ("force", HARTREE_KCAL / BOHR),
    "kj/(mol*nm)": ("force", HARTREE_KJ / (BOHR * 0.1)),
    "kj/mol/nm": ("force", HARTREE_KJ / (BOHR * 0.1)),
    "kj/(mol*angstrom)": ("force", HARTREE_KJ / BOHR),
    "n": ("force", _AU_FORCE_N),
    "newton": ("force", _AU_FORCE_N),
    "nn": ("force", _AU_FORCE_N * 1.0e9),
    # Stress / pressure (au = hartree / bohr^3)
    "hartree/bohr^3": ("pressure", 1.0),
    "eh/bohr^3": ("pressure", 1.0),
    "ha/bohr^3": ("pressure", 1.0),
    "au_pressure": ("pressure", 1.0),
    "au_stress": ("pressure", 1.0),
    "gpa": ("pressure", AU_GPA),
    "mpa": ("pressure", AU_GPA * 1.0e3),
    "pa": ("pressure", _AU_PRESSURE_PA),
    "bar": ("pressure", _AU_PRESSURE_PA * 1.0e-5),
    "kbar": ("pressure", _AU_PRESSURE_PA * 1.0e-8),
    "atm": ("pressure", _AU_PRESSURE_PA / 101325.0),
    "ev/angstrom^3": ("pressure", HARTREE_EV / (BOHR**3)),
    "ev/ang^3": ("pressure", HARTREE_EV / (BOHR**3)),
    # Frequency / hyperfine (au = E_h / h)
    "au_freq": ("frequency", 1.0),
    "mhz": ("frequency", AU_MHZ),
    "ghz": ("frequency", AU_MHZ * 1.0e-3),
    "thz": ("frequency", AU_MHZ * 1.0e-6),
    "khz": ("frequency", AU_MHZ * 1.0e3),
    "hz": ("frequency", AU_MHZ * 1.0e6),
    # Dipole moment (au = e * bohr)
    "au_dipole": ("dipole", 1.0),
    "e*bohr": ("dipole", 1.0),
    "debye": ("dipole", AU_DEBYE),
    "d": ("dipole", AU_DEBYE),
    "c*m": ("dipole", _AU_DIPOLE_CM),
    # Time (au = hbar / E_h)
    "au_time": ("time", 1.0),
    "fs": ("time", AU_FS),
    "ps": ("time", AU_FS * 1.0e-3),
    "ns": ("time", AU_FS * 1.0e-6),
    "s": ("time", AU_FS * 1.0e-15),
    # Temperature (au = E_h / k_B)
    "au_temp": ("temperature", 1.0),
    "k": ("temperature", AU_KELVIN),
    "kelvin": ("temperature", AU_KELVIN),
    # Mass (au = m_e)
    "au_mass": ("mass", 1.0),
    "me": ("mass", 1.0),
    "m_e": ("mass", 1.0),
    "amu": ("mass", 1.0 / AMU_ME),
    "da": ("mass", 1.0 / AMU_ME),
    "u": ("mass", 1.0 / AMU_ME),
}

_CANONICAL_PINT: dict[str, str] = {
    "bohr": "bohr",
    "a0": "bohr",
    "au_length": "bohr",
    "angstrom": "angstrom",
    "ang": "angstrom",
    "a": "angstrom",
    "hartree": "hartree",
    "eh": "hartree",
    "ha": "hartree",
    "au_energy": "hartree",
    "ev": "eV",
    "kcal/mol": "kcal / mol",
    "kcal_mol": "kcal / mol",
    "kj/mol": "kJ / mol",
    "kj_mol": "kJ / mol",
    "cm^-1": "1 / cm",
    "cm-1": "1 / cm",
    "1/cm": "1 / cm",
    "wavenumber": "1 / cm",
    "hartree/bohr": "hartree / bohr",
    "eh/bohr": "hartree / bohr",
    "ha/bohr": "hartree / bohr",
    "au_force": "hartree / bohr",
    "ev/angstrom": "eV / angstrom",
    "ev/ang": "eV / angstrom",
    "hartree/bohr^3": "hartree / bohr**3",
    "eh/bohr^3": "hartree / bohr**3",
    "ha/bohr^3": "hartree / bohr**3",
    "au_pressure": "hartree / bohr**3",
    "au_stress": "hartree / bohr**3",
    "gpa": "GPa",
    "mpa": "MPa",
    "pa": "Pa",
    "ev/angstrom^3": "eV / angstrom**3",
    "ev/ang^3": "eV / angstrom**3",
    "mhz": "MHz",
    "ghz": "GHz",
    "thz": "THz",
    "khz": "kHz",
    "hz": "Hz",
    "debye": "debye",
    "d": "debye",
    "e*bohr": "e * bohr",
    "au_dipole": "e * bohr",
    "au_time": "au_time",
    "fs": "fs",
    "ps": "ps",
    "ns": "ns",
    "s": "s",
    "k": "kelvin",
    "kelvin": "kelvin",
    "amu": "amu",
    "da": "dalton",
    "me": "electron_mass",
    "m_e": "electron_mass",
}

_DIM_TO_AU_PINT: dict[str, str] = {
    "length": "bohr",
    "energy": "hartree",
    "force": "hartree / bohr",
    "pressure": "hartree / bohr**3",
    "frequency": "hartree / planck_constant",
    "dipole": "e * bohr",
    "time": "au_time",
    "temperature": "hartree / boltzmann_constant",
    "mass": "electron_mass",
}

_PINT_UREG: Any = None
_PINT_CHECKED: bool = False


def _norm_unit(unit: str) -> str:
    return unit.strip().lower().replace(" ", "").replace("**", "^")


def _get_ureg() -> Any:
    """Return a cached pint UnitRegistry when pint is installed, else None."""
    global _PINT_UREG, _PINT_CHECKED
    if not _PINT_CHECKED:
        _PINT_CHECKED = True
        try:
            import pint

            ureg = pint.UnitRegistry()
            if "au_time" not in ureg:
                ureg.define(f"au_time = {AU_FS} * fs")
            _PINT_UREG = ureg
        except ImportError:
            _PINT_UREG = None
    return _PINT_UREG


def has_pint() -> bool:
    """Return True if optional pint dependency is installed and active."""
    return _get_ureg() is not None


@dataclass(frozen=True)
class Quantity:
    """Lightweight CODATA quantity fallback used when pint is unavailable."""

    magnitude: float | np.ndarray
    units: str

    def to(self, target_unit: str) -> Quantity:
        """Convert this quantity to `target_unit` using CODATA factors."""
        au_val = to_au(self.magnitude, self.units)
        return Quantity(from_au(au_val, target_unit), target_unit)

    def to_au(self) -> float | np.ndarray:
        """Convert this quantity to atomic units."""
        return to_au(self.magnitude, self.units)


def _is_quantity_like(val: Any) -> bool:
    return hasattr(val, "magnitude") and hasattr(val, "units")


def _as_numeric(val: Any) -> tuple[float | np.ndarray, bool]:
    if isinstance(val, np.ndarray):
        return np.asarray(val, dtype=np.float64), True
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=np.float64), True
    return float(val), False


def _pint_to_au(val: Any, unit_hint: str | None = None) -> float | np.ndarray:
    """Convert a pint.Quantity to atomic units using exact CODATA table when matched."""
    ureg = _get_ureg()
    mag, is_arr = _as_numeric(val.magnitude)
    for cand in (_norm_unit(str(val.units)), _norm_unit(f"{val.units:~}")):
        if cand in _UNIT_TABLE:
            _, scale = _UNIT_TABLE[cand]
            out = mag / scale
            return np.asarray(out, dtype=np.float64) if is_arr else float(out)
    # Try matching pint unit abbreviations or dimensional conversion via pint
    if ureg is not None:
        if unit_hint is not None:
            hk = _norm_unit(unit_hint)
            if hk in _UNIT_TABLE:
                dim = _UNIT_TABLE[hk][0]
                au_u = _DIM_TO_AU_PINT[dim]
                res = val.to(ureg.Unit(au_u)).magnitude
                return np.asarray(res, dtype=np.float64) if is_arr else float(res)
        # Try exact table lookup via pint dimensionality
        dims = val.dimensionality
        candidates = (
            ("bohr", ureg.bohr.dimensionality, 1.0),
            ("hartree", ureg.hartree.dimensionality, 1.0),
            ("kcal/mol", (ureg.kcal / ureg.mol).dimensionality, HARTREE_KCAL),
            ("cm^-1", (1 / ureg.cm).dimensionality, HARTREE_CM),
            ("hartree/bohr", (ureg.hartree / ureg.bohr).dimensionality, 1.0),
            ("kcal/mol/angstrom", (ureg.kcal / ureg.mol / ureg.angstrom).dimensionality, HARTREE_KCAL / BOHR),
            ("hartree/bohr^3", (ureg.hartree / ureg.bohr**3).dimensionality, 1.0),
            ("mhz", ureg.MHz.dimensionality, AU_MHZ),
            ("debye", ureg.debye.dimensionality, AU_DEBYE),
            ("fs", ureg.fs.dimensionality, AU_FS),
            ("kelvin", ureg.kelvin.dimensionality, AU_KELVIN),
            ("me", ureg.electron_mass.dimensionality, 1.0),
        )
        for name, ref_dim, scale in candidates:
            if dims == ref_dim:
                target = _CANONICAL_PINT[name]
                converted = val.to(target).magnitude / scale
                return np.asarray(converted, dtype=np.float64) if is_arr else float(converted)
    raise ValueError(f"Unsupported quantity unit: {val.units!r}")


def to_au(val: Any, unit: str | None = None) -> float | np.ndarray:
    """Convert a scalar, array, or pint.Quantity into atomic units (float64)."""
    if _is_quantity_like(val):
        if isinstance(val, Quantity):
            return to_au(val.magnitude, val.units)
        return _pint_to_au(val, unit_hint=unit)

    num, is_arr = _as_numeric(val)
    if unit is None:
        return num
    key = _norm_unit(str(unit))
    entry = _UNIT_TABLE.get(key)
    if entry is not None:
        _, scale = entry
        out = num / scale
        return np.asarray(out, dtype=np.float64) if is_arr else float(out)

    ureg = _get_ureg()
    if ureg is not None:
        q = ureg.Quantity(num, str(unit))
        return _pint_to_au(q)
    raise ValueError(f"Unknown unit: {unit!r}")


def from_au(val: Any, unit: str, *, as_quantity: bool = False) -> Any:
    """Convert an atomic-unit scalar or array into `unit` (optionally returning a Quantity)."""
    if _is_quantity_like(val):
        val = to_au(val)
    num, is_arr = _as_numeric(val)
    key = _norm_unit(str(unit))
    entry = _UNIT_TABLE.get(key)
    if entry is not None:
        _, scale = entry
        out = num * scale
        res: float | np.ndarray = np.asarray(out, dtype=np.float64) if is_arr else float(out)
        if as_quantity:
            return quantity(res, unit)
        return res

    ureg = _get_ureg()
    if ureg is not None:
        # Resolve target unit via pint dimensionality against known AU basis
        target_u = ureg.Unit(str(unit))
        dims = target_u.dimensionality
        basis_map = (
            (ureg.bohr, 1.0),
            (ureg.hartree, 1.0),
            (ureg.kcal / ureg.mol, HARTREE_KCAL),
            (1 / ureg.cm, HARTREE_CM),
            (ureg.hartree / ureg.bohr, 1.0),
            (ureg.hartree / ureg.bohr**3, 1.0),
            (ureg.MHz, AU_MHZ),
            (ureg.debye, AU_DEBYE),
            (ureg.fs, AU_FS),
            (ureg.kelvin, AU_KELVIN),
            (ureg.electron_mass, 1.0),
        )
        for ref_u, scale in basis_map:
            if dims == ref_u.dimensionality:
                q = (num * scale * ref_u).to(target_u)
                if as_quantity:
                    return q
                return np.asarray(q.magnitude, dtype=np.float64) if is_arr else float(q.magnitude)
    raise ValueError(f"Unknown unit: {unit!r}")


def quantity(val: Any, unit: str) -> Any:
    """Create a pint.Quantity when pint is installed, or a CODATA Quantity fallback."""
    num, _ = _as_numeric(val)
    ureg = _get_ureg()
    if ureg is not None:
        key = _norm_unit(str(unit))
        p_unit = _CANONICAL_PINT.get(key, str(unit))
        return ureg.Quantity(num, p_unit)
    return Quantity(num, str(unit))


__all__ = [
    "AMU_ME",
    "AU_DEBYE",
    "AU_FS",
    "AU_GPA",
    "AU_KELVIN",
    "AU_MHZ",
    "BOHR",
    "BOHR_PER_ANG",
    "HARTREE_CM",
    "HARTREE_EV",
    "HARTREE_J",
    "HARTREE_KCAL",
    "HARTREE_KJ",
    "SPEED_LIGHT_AU",
    "Quantity",
    "from_au",
    "has_pint",
    "quantity",
    "to_au",
]
