"""Multiconfigurational SCF (CASSCF, CASCI, MRCI) mirroring pyscf.mcscf."""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from . import _ffi as ffi
from ._bridge import require_lib_g16, require_lib_gdft
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase

_CAS_SOLVERS = ("fci", "dmrg", "shci")


def _normalize_fcisolver(solver: str) -> str:
    val = str(solver).strip().lower()
    if val not in _CAS_SOLVERS:
        raise GDFTValidationError(
            f"unsupported fcisolver '{solver}' (expected one of {_CAS_SOLVERS})",
            code=ffi.GDFT_ERR_PARAM,
            field="fcisolver",
        )
    return val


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
        fcisolver: str = "fci",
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
        self.fcisolver = _normalize_fcisolver(fcisolver)
        self.e_hf: float = 0.0
        self.e_cas: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def DMRG(self) -> CASSCF:
        """Select explicit DMRG active-space solver on a cloned CASSCF object."""
        return type(self)(
            self._scf,
            self.ncas,
            self.nelecas,
            max_cycle_macro=self.max_cycle_macro,
            conv_tol=self.conv_tol,
            fcisolver="dmrg",
        )

    def SHCI(self) -> CASSCF:
        """Select explicit SHCI active-space solver on a cloned CASSCF object."""
        return type(self)(
            self._scf,
            self.ncas,
            self.nelecas,
            max_cycle_macro=self.max_cycle_macro,
            conv_tol=self.conv_tol,
            fcisolver="shci",
        )

    @contextmanager
    def _solver_scope(self) -> Any:
        if self.fcisolver == "fci":
            yield
            return
        prev = os.environ.get("GDFT_CAS_SOLVER")
        os.environ["GDFT_CAS_SOLVER"] = self.fcisolver
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("GDFT_CAS_SOLVER", None)
            else:
                os.environ["GDFT_CAS_SOLVER"] = prev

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
        with self._solver_scope():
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

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self) -> Any:
        from . import grad

        return grad.Gradients(self._scf)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            cas_obj = type(self)(
                mf_clone,
                self.ncas,
                self.nelecas,
                max_cycle_macro=self.max_cycle_macro,
                conv_tol=self.conv_tol,
                fcisolver=self.fcisolver,
            )
            cas_obj.kernel()
            self.e_tot = cas_obj.e_tot
            self.e_cas = cas_obj.e_cas
            self.converged = cas_obj.converged
            return cas_obj.e_tot

        return _scanner


class MRCI(CASSCF):
    _mrci = True


CASCI = CASSCF
UCASSCF = CASSCF

casscf = SimpleNamespace(CASSCF=CASSCF)
casci = SimpleNamespace(CASCI=CASCI)

__all__ = ["CASCI", "CASSCF", "MRCI", "UCASSCF", "casci", "casscf"]
