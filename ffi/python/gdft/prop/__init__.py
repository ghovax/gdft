r"""Molecular properties (NMR, Polarizability, EPR, VCD, ROA, Magnetizability) mirroring pyscf.prop.

All molecular response properties are returned in atomic units (Hartree, bohr, :math:`e\,a_0`) unless a standard spectroscopic unit is explicitly noted (NMR shieldings in ppm, EPR hyperfine couplings in MHz).
"""

from __future__ import annotations

from . import epr, magnetizability, nmr, polarizability, roa, vcd
from ._base import Properties
from .epr import EPR
from .magnetizability import Magnetizability
from .nmr import NMR
from .polarizability import Polarizability
from .roa import ROA
from .vcd import VCD

__all__ = [
    "EPR",
    "NMR",
    "ROA",
    "VCD",
    "Magnetizability",
    "Polarizability",
    "Properties",
    "epr",
    "magnetizability",
    "nmr",
    "polarizability",
    "roa",
    "vcd",
]
