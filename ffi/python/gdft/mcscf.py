"""Multiconfigurational SCF (CASSCF, CASCI, MRCI) mirroring pyscf.mcscf."""

from __future__ import annotations

import ctypes
from typing import Any

from . import _ffi as ffi
from ._bridge import require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class CASSCF:
    """CASSCF / MRCI solver mirroring pyscf.mcscf.CASSCF."""

    _mrci: bool = False

    def __init__(
        self,
        mf: _SCFBase,
        ncas: int,
        nelecas: int | tuple[int, int],
        *,
        max_cycle_macro: int = 0,
        conv_tol: float = 0.0,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.ncas = int(ncas)
        if isinstance(nelecas, (tuple, list)):
            self.nelecas = int(nelecas[0]) + int(nelecas[1])
        else:
            self.nelecas = int(nelecas)
        self.max_cycle_macro = int(max_cycle_macro)
        self.conv_tol = float(conv_tol)
        self.e_hf: float = 0.0
        self.e_cas: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def kernel(self) -> tuple[float, float, Any, Any, Any]:
        self._scf.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self._scf._to_c_cfg()
        ccfg = ffi.gdft_cas_cfg()
        ccfg.nelecas = int(self.nelecas)
        ccfg.ncas = int(self.ncas)
        ccfg.mrci = 1 if self._mrci else 0
        ccfg.max_cycle = int(self.max_cycle_macro)
        ccfg.conv_tol = float(self.conv_tol)
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_cas_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_cas(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(ccfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.e_hf = float(out.e_hf)
            self.e_cas = float(out.e_cas)
            self.e_tot = float(out.e_tot)
        finally:
            require_lib_gdft().gdft_cas_res_free(ctypes.byref(out))
        return self.e_tot, self.e_cas, None, None, None

    def __repr__(self) -> str:
        return f"<gdft.mcscf.{type(self).__name__} ncas={self.ncas} nelecas={self.nelecas} e_tot={self.e_tot:.8f}>"

    def run(self) -> CASSCF:
        self.kernel()
        return self


class MRCI(CASSCF):
    _mrci = True


CASCI = CASSCF
UCASSCF = CASSCF

__all__ = ["CASCI", "CASSCF", "MRCI", "UCASSCF"]
