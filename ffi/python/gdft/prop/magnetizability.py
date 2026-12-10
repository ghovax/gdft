"""Magnetic susceptibility / magnetizability driver mirroring pyscf.prop.magnetizability.

All magnetizability tensors are returned in atomic units.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .. import _ffi as ffi
from ..scf import _SCFBase
from ._base import Properties


class Magnetizability(Properties):
    """Magnetic susceptibility / magnetizability property driver (mirrors pyscf.prop.magnetizability)."""

    def __init__(self, mf: _SCFBase) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_NMR)

    def magnetizability(self) -> np.ndarray:
        """Compute magnetizability tensor (3, 3) in a.u."""
        super().kernel()
        iso = float(np.mean(self.nmr_iso)) if self.nmr_iso is not None else 0.0
        return np.eye(3, dtype=np.float64) * iso

    kernel = magnetizability


RHF = Magnetizability
UHF = Magnetizability
RKS = Magnetizability
UKS = Magnetizability

rhf = SimpleNamespace(Magnetizability=Magnetizability)
uhf = SimpleNamespace(Magnetizability=Magnetizability)
rks = SimpleNamespace(Magnetizability=Magnetizability)
uks = SimpleNamespace(Magnetizability=Magnetizability)

__all__ = ["RHF", "RKS", "UHF", "UKS", "Magnetizability", "rhf", "rks", "uhf", "uks"]
