"""GIAO NMR chemical shielding solver mirroring pyscf.prop.nmr.

All GIAO NMR nuclear magnetic shielding tensors are returned in ppm.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .. import _ffi as ffi
from ..scf import _SCFBase
from ._base import Properties


class NMR(Properties):
    """GIAO NMR chemical shielding solver mirroring pyscf.prop.nmr."""

    def __init__(self, mf: _SCFBase, *, conv_tol: float = 0.0) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_NMR, nmr_tol=conv_tol)

    def kernel(self) -> np.ndarray:
        """Compute and return GIAO isotropic NMR nuclear magnetic shielding constants in ppm."""
        super().kernel()
        assert self.nmr_iso is not None
        return self.nmr_iso


RHF = NMR
UHF = NMR
RKS = NMR
UKS = NMR

rhf = SimpleNamespace(NMR=NMR)
uhf = SimpleNamespace(NMR=NMR)
rks = SimpleNamespace(NMR=NMR)
uks = SimpleNamespace(NMR=NMR)

__all__ = ["NMR", "RHF", "RKS", "UHF", "UKS", "rhf", "rks", "uhf", "uks"]
