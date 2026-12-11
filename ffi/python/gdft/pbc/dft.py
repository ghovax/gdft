r"""Periodic DFT drivers (RKS, UKS, KRKS, KUKS, KS, KKS, Grids) mirroring pyscf.pbc.dft.

All periodic Kohn-Sham energies, eigenvalues, and stresses are returned in atomic units (Hartree, :math:`\mathrm{Ha}/\mathrm{bohr}^3`).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from ..dft import ROKS as _MolROKS
from ..dft import UKS as _MolUKS
from ..dft import Grids, NumInt, libxc, numint
from .gto import Cell
from .scf import KRKS, RKS, _infer_nk, _PBCStressMixin


class UKS(_PBCStressMixin, _MolUKS):
    r""":math:`\Gamma`-point periodic UKS mirroring pyscf.pbc.dft.UKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell


class ROKS(_PBCStressMixin, _MolROKS):
    r""":math:`\Gamma`-point periodic ROKS mirroring pyscf.pbc.dft.ROKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell


class KUKS(_PBCStressMixin, _MolUKS):
    """k-point sampled periodic UKS mirroring pyscf.pbc.dft.KUKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


class KROKS(_PBCStressMixin, _MolROKS):
    """k-point sampled periodic ROKS mirroring pyscf.pbc.dft.KROKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


def KS(cell: Cell, xc: str = "pbe", kpt: Any = None, **kwargs: Any) -> RKS | UKS:
    r"""Select :math:`\Gamma`-point periodic RKS (spin==0) or UKS (spin!=0) mirroring pyscf.pbc.dft.KS."""
    cell._ensure_built()
    return RKS(cell, xc=xc, kpt=kpt, **kwargs) if cell.spin == 0 else UKS(cell, xc=xc, kpt=kpt, **kwargs)


def KKS(cell: Cell, xc: str = "pbe", kpts: Any = None, **kwargs: Any) -> KRKS | KUKS:
    """Select k-point periodic KRKS (spin==0) or KUKS (spin!=0) mirroring pyscf.pbc.dft.KKS."""
    cell._ensure_built()
    return KRKS(cell, xc=xc, kpts=kpts, **kwargs) if cell.spin == 0 else KUKS(cell, xc=xc, kpts=kpts, **kwargs)


rks = SimpleNamespace(RKS=RKS)
uks = SimpleNamespace(UKS=UKS)
krks = SimpleNamespace(KRKS=KRKS)
kuks = SimpleNamespace(KUKS=KUKS)

__all__ = [
    "KKS",
    "KRKS",
    "KROKS",
    "KS",
    "KUKS",
    "RKS",
    "ROKS",
    "UKS",
    "Grids",
    "NumInt",
    "krks",
    "kuks",
    "libxc",
    "numint",
    "rks",
    "uks",
]
