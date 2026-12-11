"""Density fitting (RI / Cholesky) mirroring pyscf.df, backed by compiled C11 gdft_df_make.

All density-fitting three-center and two-center integral tensors are returned in atomic units (Hartree, bohr).
"""

from __future__ import annotations

import ctypes
import json
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import _df_reconstruct_c11, build_df_factors
from .errors import GDFTError, GDFTValidationError
from .gto import Mole


class DF:
    """Density-fitting engine mirroring pyscf.df.DF (C11 AutoAux + gdft_df_make)."""

    def __init__(self, mol: Mole, auxbasis: str | None = None) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.auxbasis = auxbasis
        self._cderi: np.ndarray | None = None

    def __repr__(self) -> str:
        naux = self._cderi.shape[0] if self._cderi is not None else 0
        return f"<gdft.df.DF basis='{self.mol.basis}' auxbasis={self.auxbasis!r} naux={naux}>"

    def build(self) -> DF:
        """Construct the 3-center Cholesky density-fitting tensor (naux, nao, nao) in C11."""
        self._cderi = build_df_factors(self.mol, auxbasis=self.auxbasis)
        return self

    def get_naoaux(self) -> int:
        """Return the number of auxiliary fitting functions."""
        if self._cderi is None:
            self.build()
        assert self._cderi is not None
        return int(self._cderi.shape[0])

    def get_eri(self) -> np.ndarray:
        """Reconstruct the 4-center ERI tensor (nao, nao, nao, nao) from DF factors via compiled C11 BLAS-3."""
        if self._cderi is None:
            self.build()
        assert self._cderi is not None
        facs = np.ascontiguousarray(self._cderi, dtype=np.float64)
        nfit, nao = int(facs.shape[0]), int(facs.shape[1])
        return _df_reconstruct_c11(self.mol, facs, nfit, nao, 0, nao, 0, nao, 0, nao, 0, nao)

    def get_jk(
        self,
        dm: Any,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute Coulomb J and/or exchange K matrices from C11 DF factors via BLAS-3 contractions."""
        del hermi
        if self._cderi is None:
            self.build()
        assert self._cderi is not None
        facs = np.ascontiguousarray(self._cderi, dtype=np.float64)
        naux, nao = int(facs.shape[0]), int(facs.shape[1])
        d = np.ascontiguousarray(dm, dtype=np.float64)
        if d.ndim not in (2, 3):
            raise GDFTValidationError("dm must have 2 or 3 dimensions", code=ffi.GDFT_ERR_PARAM, field="dm")
        if not with_j and not with_k:
            return None, None
        is_2d = d.ndim == 2
        d_batch = np.ascontiguousarray(d[None, :, :] if is_2d else d, dtype=np.float64)
        ndm = int(d_batch.shape[0])
        lib = require_lib_gdft()
        bl = ctypes.cast(lib.gdft_default_blas(), ctypes.c_void_p)
        vj: np.ndarray | None = None
        vk: np.ndarray | None = None
        if with_j:
            mf_c = ffi.gdft_metfac()
            mf_c.naux = naux
            mf_c.nfit = naux
            vj_buf = np.zeros((ndm, nao, nao), dtype=np.float64)
            lib.gdft_df_coul(
                bl,
                facs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(mf_c),
                nao,
                0,
                d_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ndm,
                None,
                vj_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1,
            )
            vj = vj_buf[0] if is_2d else vj_buf
        if with_k:
            eye = np.ascontiguousarray(np.eye(nao, dtype=np.float64))
            d_rhs = np.ascontiguousarray(d_batch.swapaxes(1, 2), dtype=np.float64)
            vk_buf = np.zeros((ndm, nao, nao), dtype=np.float64)
            rc = int(
                lib.gdft_df_tk(
                    bl,
                    facs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    naux,
                    nao,
                    eye.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    nao,
                    d_rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ndm,
                    32,
                    vk_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1,
                )
            )
            if rc != 0:
                raise GDFTError(f"gdft_df_tk failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            vk = vk_buf[0] if is_2d else vk_buf
        return vj, vk

    def to_dict(self) -> dict[str, Any]:
        """Serialize density-fitting configuration and auxiliary dimension to a plain dictionary."""
        return {
            "class": "DF",
            "mol": self.mol.to_dict(),
            "auxbasis": self.auxbasis,
            "naux": self.get_naoaux() if self._cderi is not None else 0,
        }

    def to_json(self) -> str:
        """Serialize this ``DF`` instance to a JSON string."""
        return json.dumps(self.to_dict())


def density_fit(obj: Any, auxbasis: str | None = None, only_dfj: bool = False) -> Any:
    """Attach density fitting to a mean-field, MP2, or CC object (mirrors pyscf.df.density_fit)."""
    del only_dfj
    if hasattr(obj, "density_fit"):
        return obj.density_fit(auxbasis=auxbasis)
    raise GDFTValidationError(
        f"object of type {type(obj).__name__} does not support density_fit",
        code=ffi.GDFT_ERR_PARAM,
        field="obj",
    )


def _cholesky_eri(mol: Mole, auxbasis: str | None = None, compact: bool = False) -> np.ndarray:
    """Compute Cholesky/RI 3-center factors via C11 gdft_df_make."""
    facs = build_df_factors(mol, auxbasis=auxbasis)
    if compact:
        nao = facs.shape[1]
        idx = np.tril_indices(nao)
        return np.ascontiguousarray(facs[:, idx[0], idx[1]])
    return facs


def _make_auxbasis(mol: Mole, mp2fit: bool = False) -> str:
    """Return recommended auxiliary basis name for mol."""
    del mol
    return "autoaux-mp2" if mp2fit else "autoaux"


incore = SimpleNamespace(
    cholesky_eri=_cholesky_eri,
    aux_e2=lambda mol, auxmol=None, intor="int3c2e": build_df_factors(mol),
)

auxbasis = SimpleNamespace(
    make_auxbasis=_make_auxbasis,
    autoaux=lambda mol: _make_auxbasis(mol, mp2fit=False),
)


__all__ = ["DF", "auxbasis", "density_fit", "incore"]
