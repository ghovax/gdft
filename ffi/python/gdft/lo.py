"""Orbital localization (Foster-Boys) backed by compiled C11 gdft_boys_localize, mirroring pyscf.lo."""

from __future__ import annotations

import ctypes

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import eval_intor, get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole


class Boys:
    """Foster-Boys orbital localization mirroring pyscf.lo.Boys."""

    def __init__(
        self,
        mol: Mole,
        mo_coeff: np.ndarray | None = None,
        *,
        max_cycle: int = 200,
        conv_tol: float = 1e-6,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.mo_coeff: np.ndarray | None = np.asarray(mo_coeff, dtype=np.float64) if mo_coeff is not None else None
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.u: np.ndarray | None = None
        self.spread: float = 0.0
        self.iters: int = 0
        self.converged: bool = False

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.Boys norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize orbitals via C11 gdft_boys_localize and return localized MO coefficients (nao, norb)."""
        c_in = np.asarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in is None or c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be a 2D array of shape (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        nao, norb = c_in.shape
        c_in = np.ascontiguousarray(c_in, dtype=np.float64)
        dip_ao = np.ascontiguousarray(eval_intor(self.mol, "int1e_r"), dtype=np.float64)
        if dip_ao.shape != (3, nao, nao):
            raise GDFTValidationError(
                f"mo_coeff nao={nao} does not match mol.nao={dip_ao.shape[1]}",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )

        lmo_out = np.zeros((nao, norb), dtype=np.float64)
        u_out = np.zeros((norb, norb), dtype=np.float64)
        spread_out = ctypes.c_double(0.0)
        iters_out = ctypes.c_int(0)
        bl = get_blas_ptr(self.mol)

        rc = require_lib_gdft().gdft_boys_localize(
            bl,
            nao,
            norb,
            c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dip_ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.max_cycle,
            self.conv_tol,
            lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(spread_out),
            ctypes.byref(iters_out),
        )
        if rc != 0:
            raise GDFTError(f"gdft_boys_localize failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)

        self.mo_coeff = lmo_out
        self.u = u_out
        self.spread = float(spread_out.value)
        self.iters = int(iters_out.value)
        self.converged = True
        return lmo_out

    def run(self, mo_coeff: np.ndarray | None = None) -> Boys:
        self.kernel(mo_coeff=mo_coeff)
        return self


__all__ = ["Boys"]
