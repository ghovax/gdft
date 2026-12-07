"""Periodic SCF drivers (RHF, UHF, RKS, KRHF, KUHF, KRKS) mirroring pyscf.pbc.scf (C11 gdft_pbc_run)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..dft import RKS as _MolRKS
from ..scf import RHF as _MolRHF
from ..scf import UHF as _MolUHF
from .gto import Cell


def _infer_nk(kpts: Any) -> int:
    if kpts is None:
        return 1
    arr = np.asarray(kpts, dtype=np.float64)
    if arr.ndim == 2:
        return max(1, int(arr.shape[0]))
    return 1


class RHF(_MolRHF):
    """Gamma-point periodic RHF mirroring pyscf.pbc.scf.RHF."""

    def __init__(self, cell: Cell, kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, **kwargs)
        self.cell = cell


class UHF(_MolUHF):
    """Gamma-point periodic UHF mirroring pyscf.pbc.scf.UHF."""

    def __init__(self, cell: Cell, kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, **kwargs)
        self.cell = cell


class RKS(_MolRKS):
    """Gamma-point periodic RKS mirroring pyscf.pbc.scf.RKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell


class KRHF(_MolRHF):
    """k-point sampled periodic RHF mirroring pyscf.pbc.scf.KRHF."""

    def __init__(self, cell: Cell, kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


class KUHF(_MolUHF):
    """k-point sampled periodic UHF mirroring pyscf.pbc.scf.KUHF."""

    def __init__(self, cell: Cell, kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


class KRKS(_MolRKS):
    """k-point sampled periodic RKS mirroring pyscf.pbc.scf.KRKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


def HF(cell: Cell, *args: Any, **kwargs: Any) -> RHF | UHF:
    cell._ensure_built()
    return RHF(cell, *args, **kwargs) if cell.spin == 0 else UHF(cell, *args, **kwargs)


def KHF(cell: Cell, *args: Any, **kwargs: Any) -> KRHF | KUHF:
    cell._ensure_built()
    return KRHF(cell, *args, **kwargs) if cell.spin == 0 else KUHF(cell, *args, **kwargs)


SCF = HF
KSCF = KHF

__all__ = ["HF", "KHF", "KRHF", "KRKS", "KSCF", "KUHF", "RHF", "RKS", "SCF", "UHF"]
