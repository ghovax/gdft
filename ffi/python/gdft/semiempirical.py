"""Semiempirical NDDO methods (PM7 backed by compiled C11 kernels; strict fail-loud for unparameterized NDDO)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import DEBYE_PER_AU
from .errors import GDFTError, GDFTValidationError
from .g16 import eval_mem
from .gto import Mole

_RE_SCF = re.compile(r"SCF Done:\s+E\([^)]+\)\s*=\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)")
_RE_DIP = re.compile(r"X=\s*([+-]?\d+\.\d+)\s+Y=\s*([+-]?\d+\.\d+)\s+Z=\s*([+-]?\d+\.\d+)\s+Tot=")
_RE_FRC_HDR = "Forces (Hartrees/Bohr)"


class _PM7Gradients:
    """Analytic nuclear gradients for PM7 via in-memory C11 libgdft_g16."""

    def __init__(self, base: PM7) -> None:
        self.base = base
        self.mol = base.mol
        self.de: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.semiempirical._PM7Gradients natm={self.mol.natm}>"

    def kernel(self) -> np.ndarray:
        log = eval_mem(self.base._build_gjf("Force"))
        idx = log.find(_RE_FRC_HDR)
        if idx < 0:
            raise GDFTError("PM7 gradient block missing from C11 output", code=ffi.GDFT_ERR_RUNTIME)
        lines = log[idx:].splitlines()
        forces = np.zeros((self.mol.natm, 3), dtype=np.float64)
        found = 0
        for line in lines[3:]:
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit() and parts[1].isdigit():
                atom_idx = int(parts[0]) - 1
                if 0 <= atom_idx < self.mol.natm:
                    # Gaussian prints Force = -dE/dR; gradient dE/dR = -Force
                    forces[atom_idx, 0] = -float(parts[2])
                    forces[atom_idx, 1] = -float(parts[3])
                    forces[atom_idx, 2] = -float(parts[4])
                    found += 1
            elif found >= self.mol.natm:
                break
        if found != self.mol.natm:
            raise GDFTError(f"parsed {found}/{self.mol.natm} PM7 gradient rows", code=ffi.GDFT_ERR_RUNTIME)
        self.de = forces
        return self.de

    def run(self) -> _PM7Gradients:
        self.kernel()
        return self


class PM7:
    """Stewart PM7 semiempirical method backed by compiled C11 NDDO kernels (strictly in-memory)."""

    _method_name = "PM7"

    def __init__(self, mol: Mole, *, nthreads: int = 0) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.nthreads = int(nthreads)
        self.converged: bool = False
        self.e_tot: float = 0.0
        self._dip_debye: np.ndarray | None = None
        self.log: str = ""

    def __repr__(self) -> str:
        return f"<gdft.semiempirical.{self._method_name} natm={self.mol.natm} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def _build_gjf(self, job_kw: str = "SP") -> str:
        prefix = "U" if self.mol.spin != 0 else ""
        coords = self.mol.atom_coords(unit="Angstrom")
        geom_lines = [
            f"{self.mol.atom_symbol(i)} {coords[i, 0]:.10f} {coords[i, 1]:.10f} {coords[i, 2]:.10f}"
            for i in range(self.mol.natm)
        ]
        head = f"%nprocshared={self.nthreads}\n" if self.nthreads > 0 else ""
        return (
            f"{head}#P {prefix}{self._method_name} {job_kw} NoSymm\n\n"
            f"gdft {self._method_name}\n\n"
            f"{self.mol.charge} {self.mol.spin + 1}\n" + "\n".join(geom_lines) + "\n\n"
        )

    def kernel(self) -> float:
        """Run C11 PM7 SCF strictly in memory and return total energy in Hartree."""
        log = eval_mem(self._build_gjf("SP"))
        self.log = log
        m_e = _RE_SCF.search(log)
        if not m_e:
            raise GDFTError("PM7 SCF energy not found in C11 output", code=ffi.GDFT_ERR_RUNTIME)
        self.e_tot = float(m_e.group(1))
        self.converged = True
        m_d = _RE_DIP.search(log)
        if m_d:
            self._dip_debye = np.array(
                [float(m_d.group(1)), float(m_d.group(2)), float(m_d.group(3))], dtype=np.float64
            )
        else:
            unwrapped = log.replace("\n ", "")
            m_arc = re.search(r"Dipole=([+-]?\d[^,\\\s]*),([+-]?\d[^,\\\s]*),([+-]?\d[^,\\\s]*)", unwrapped)
            if m_arc:
                self._dip_debye = (
                    np.array([float(m_arc.group(1)), float(m_arc.group(2)), float(m_arc.group(3))], dtype=np.float64)
                    * DEBYE_PER_AU
                )
            else:
                self._dip_debye = np.zeros(3, dtype=np.float64)
        return self.e_tot

    def run(self) -> PM7:
        self.kernel()
        return self

    def energy_tot(self) -> float:
        return self.e_tot

    def dip_moment(self, unit: str = "Debye") -> np.ndarray:
        if self._dip_debye is None:
            raise GDFTValidationError("PM7 has not been run yet", code=ffi.GDFT_ERR_STATE, field="pm7")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_debye.copy()
        if u in ("au", "a.u."):
            return self._dip_debye / DEBYE_PER_AU
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def nuc_grad_method(self) -> _PM7Gradients:
        return _PM7Gradients(self)

    Gradients = nuc_grad_method


class _UnsupportedNDDO:
    """Fail-loud placeholder for NDDO methods not yet parameterized in libgdft."""

    _method_name = "NDDO"

    def __init__(self, mol: Mole, **kwargs: Any) -> None:
        del mol, kwargs
        raise GDFTValidationError(
            f"unsupported NDDO method {self._method_name} (only PM7 is parameterized in libgdft)",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="method",
        )


class PM6(_UnsupportedNDDO):
    _method_name = "PM6"


class AM1(_UnsupportedNDDO):
    _method_name = "AM1"


class MNDO(_UnsupportedNDDO):
    _method_name = "MNDO"


__all__ = ["AM1", "MNDO", "PM6", "PM7"]
