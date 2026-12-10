"""Electron Paramagnetic Resonance (EPR) property driver mirroring pyscf.prop.gtensor / epr.

All g-tensor shifts and zero-field splitting tensors are returned in atomic units (or dimensionless g-shifts); hyperfine coupling tensors are returned in MHz.
"""

from __future__ import annotations

from types import SimpleNamespace

from .. import _ffi as ffi
from ..scf import _SCFBase
from ._base import Properties


class EPR(Properties):
    """Electron Paramagnetic Resonance (EPR) property driver backed by C11 GDFT_PROP_EPR."""

    def __init__(self, mf: _SCFBase) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_EPR)


RHF = EPR
UHF = EPR
RKS = EPR
UKS = EPR

rhf = SimpleNamespace(EPR=EPR)
uhf = SimpleNamespace(EPR=EPR)
rks = SimpleNamespace(EPR=EPR)
uks = SimpleNamespace(EPR=EPR)

__all__ = ["EPR", "RHF", "RKS", "UHF", "UKS", "rhf", "rks", "uhf", "uks"]
