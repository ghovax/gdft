"""Static electric dipole polarizability tensor mirroring pyscf.prop.polarizability.

All static and dynamic electric dipole polarizability tensors are returned in atomic units (:math:`e^2 a_0^2 / E_h`).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from ..scf import _SCFBase


class Polarizability:
    """Static electric dipole polarizability tensor (3, 3) in a.u. backed by C11 CPHF."""

    def __init__(self, mf: _SCFBase) -> None:
        self.mf = mf
        self._scf = mf
        self.mol = mf.mol
        self.polar: np.ndarray | None = None

    def __repr__(self) -> str:
        iso = float(np.trace(self.polar) / 3.0) if self.polar is not None else 0.0
        return f"<gdft.prop.Polarizability natm={self.mol.natm} iso={iso:.4f}>"

    def polarizability(self) -> np.ndarray:
        """Compute and return the (3, 3) static polarizability tensor in atomic units."""
        from .. import hessian

        h = hessian.Hessian(self.mf)
        h.kernel()
        assert h.polar is not None
        self.polar = h.polar.copy()
        return self.polar

    kernel = polarizability

    def run(self) -> Polarizability:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)


RHF = Polarizability
UHF = Polarizability
RKS = Polarizability
UKS = Polarizability

rhf = SimpleNamespace(Polarizability=Polarizability)
uhf = SimpleNamespace(Polarizability=Polarizability)
rks = SimpleNamespace(Polarizability=Polarizability)
uks = SimpleNamespace(Polarizability=Polarizability)

__all__ = ["RHF", "RKS", "UHF", "UKS", "Polarizability", "rhf", "rks", "uhf", "uks"]
