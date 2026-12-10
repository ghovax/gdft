"""Raman Optical Activity (ROA) property driver mirroring pyscf.prop.roa.

All Raman optical activity invariants and tensors are returned in atomic units.
"""

from __future__ import annotations

from types import SimpleNamespace

from .. import _ffi as ffi
from ..scf import _SCFBase
from ._base import Properties


class ROA(Properties):
    """Raman Optical Activity (ROA) property driver backed by C11 GDFT_PROP_ROA."""

    def __init__(self, mf: _SCFBase) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_ROA)


RHF = ROA
UHF = ROA
RKS = ROA
UKS = ROA

rhf = SimpleNamespace(ROA=ROA)
uhf = SimpleNamespace(ROA=ROA)
rks = SimpleNamespace(ROA=ROA)
uks = SimpleNamespace(ROA=ROA)

__all__ = ["RHF", "RKS", "ROA", "UHF", "UKS", "rhf", "rks", "uhf", "uks"]
