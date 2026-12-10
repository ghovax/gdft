"""Vibrational Circular Dichroism (VCD) property driver mirroring pyscf.prop.vcd.

All vibrational circular dichroism atomic axial tensors and rotational strengths are returned in atomic units.
"""

from __future__ import annotations

from types import SimpleNamespace

from .. import _ffi as ffi
from ..scf import _SCFBase
from ._base import Properties


class VCD(Properties):
    """Vibrational Circular Dichroism (VCD) property driver backed by C11 GDFT_PROP_VCD."""

    def __init__(self, mf: _SCFBase) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_VCD)


RHF = VCD
UHF = VCD
RKS = VCD
UKS = VCD

rhf = SimpleNamespace(VCD=VCD)
uhf = SimpleNamespace(VCD=VCD)
rks = SimpleNamespace(VCD=VCD)
uks = SimpleNamespace(VCD=VCD)

__all__ = ["RHF", "RKS", "UHF", "UKS", "VCD", "rhf", "rks", "uhf", "uks"]
