"""Kohn-Sham DFT classes mirroring pyscf.dft."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import _ffi as ffi
from .gto import Mole
from .scf import _SCFBase


@dataclass
class Grids:
    """DFT integration grid configuration mirroring pyscf.dft.Grids."""

    level: int = 0
    atom_grid: dict[str, tuple[int, int]] = field(default_factory=dict)


class _KSBase(_SCFBase):
    def __init__(self, mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> None:
        super().__init__(mol, xc=xc, **kwargs)
        self.grids = Grids(level=0)

    def _to_c_cfg(self) -> tuple[ffi.gdft_scf_cfg, list[Any]]:
        if self.grids.level > 0:
            self.grid_level = int(self.grids.level)
        return super()._to_c_cfg()


class RKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_RKS


class UKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_UKS


class ROKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_ROKS


def KS(mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> _KSBase:
    mol._ensure_built()
    return RKS(mol, xc=xc, **kwargs) if mol.spin == 0 else UKS(mol, xc=xc, **kwargs)


__all__ = ["KS", "RKS", "ROKS", "UKS", "Grids"]
