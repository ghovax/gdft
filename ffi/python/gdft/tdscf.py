"""Linear-response excited-state solvers (TDA/CIS, TDHF, TDDFT) mirroring pyscf.tdscf."""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, copy_int_ptr, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .gto import Mole
from .scf import _SCFBase


class _TDBase:
    _is_tda: bool = False

    def __init__(
        self,
        mf: _SCFBase,
        *,
        nstates: int = 3,
        singlet: bool = True,
        triplet: bool = False,
        frozen: int = 0,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
        noneq_solv: bool = True,
        ris: bool = False,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.nstates = int(nstates)
        self.singlet = bool(singlet)
        self.triplet = bool(triplet)
        self.frozen = int(frozen)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.noneq_solv = bool(noneq_solv)
        self.with_ris = bool(ris)

        self.e: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_tot: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_gs: float = 0.0
        self.osc: np.ndarray = np.empty(0, dtype=np.float64)
        self.trans_dip: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.mult: np.ndarray = np.empty(0, dtype=np.int32)
        self.converged: bool = False

    def RIS(self, enabled: bool = True) -> _TDBase:
        """Enable or disable explicit TDDFT-ris semi-empirical RI screening on a cloned TD solver."""
        return type(self)(
            self._scf,
            nstates=self.nstates,
            singlet=self.singlet,
            triplet=self.triplet,
            frozen=self.frozen,
            conv_tol=self.conv_tol,
            max_cycle=self.max_cycle,
            noneq_solv=self.noneq_solv,
            ris=bool(enabled),
        )

    ris = RIS

    @contextmanager
    def _ris_scope(self) -> Any:
        if not self.with_ris:
            yield
            return
        prev = os.environ.get("GDFT_TDDFT_RIS")
        os.environ["GDFT_TDDFT_RIS"] = "1"
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("GDFT_TDDFT_RIS", None)
            else:
                os.environ["GDFT_TDDFT_RIS"] = prev

    def kernel(self, nstates: int | None = None) -> tuple[np.ndarray, None]:
        if nstates is not None:
            self.nstates = int(nstates)
        self._scf.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self._scf._to_c_cfg()
        tcfg = ffi.gdft_td_cfg()
        tcfg.tda = 1 if self._is_tda else 0
        tcfg.nstates = int(self.nstates)
        if self.singlet and self.triplet:
            tcfg.mult = ffi.GDFT_BOTH
        elif self.triplet or not self.singlet:
            tcfg.mult = ffi.GDFT_TRIPLET
        else:
            tcfg.mult = ffi.GDFT_SINGLET
        tcfg.frozen = int(self.frozen)
        tcfg.conv_tol = float(self.conv_tol)
        tcfg.max_cycle = int(self.max_cycle)
        tcfg.noneq_solv = 1 if self.noneq_solv else 0

        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_td_res()
        diag = ffi.gdft_diag()
        with self._ris_scope():
            rc = require_lib_g16().gdft_exec_td(
                ctypes.byref(spec),
                ctypes.byref(scfg),
                mf_ptr,
                ctypes.byref(tcfg),
                ctypes.byref(out),
                ctypes.byref(diag),
            )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.e_gs = float(out.e_gs)
            n = int(out.nstates)
            self.e = copy_double_ptr(out.exc_ha, (n,)) if n > 0 else np.empty(0, dtype=np.float64)
            assert self.e is not None
            self.e_tot = self.e_gs + self.e
            self.osc = copy_double_ptr(out.osc, (n,)) if n > 0 else np.empty(0, dtype=np.float64)
            self.trans_dip = copy_double_ptr(out.trans_dip, (n, 3)) if n > 0 else np.empty((0, 3), dtype=np.float64)
            self.mult = copy_int_ptr(out.mult, (n,)) if n > 0 else np.empty(0, dtype=np.int32)
        finally:
            require_lib_gdft().gdft_td_res_free(ctypes.byref(out))
        return self.e, None

    def __repr__(self) -> str:
        return f"<gdft.tdscf.{type(self).__name__} nstates={self.nstates} converged={self.converged}>"

    def run(self, *args: Any, **kwargs: Any) -> _TDBase:
        self.kernel(*args, **kwargs)
        return self

    def oscillator_strength(self) -> np.ndarray:
        return self.osc.copy()

    def transition_dipole(self) -> np.ndarray:
        return self.trans_dip.copy()

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self, state: int = 1) -> Any:
        from . import grad

        return grad.Gradients(self._scf, root=int(state), root_tda=self._is_tda, td_noneq=self.noneq_solv)

    Gradients = nuc_grad_method

    def Hessian(self, state: int = 1, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        del state
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Mole | Any) -> np.ndarray:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            td_obj = type(self)(
                mf_clone,
                nstates=self.nstates,
                singlet=self.singlet,
                triplet=self.triplet,
                frozen=self.frozen,
                conv_tol=self.conv_tol,
                max_cycle=self.max_cycle,
                noneq_solv=self.noneq_solv,
            )
            td_obj.kernel()
            self.e_gs = td_obj.e_gs
            self.e = td_obj.e
            self.e_tot = td_obj.e_tot
            self.osc = td_obj.osc
            self.trans_dip = td_obj.trans_dip
            self.mult = td_obj.mult
            self.converged = td_obj.converged
            return td_obj.e_tot

        return _scanner


class TDA(_TDBase):
    _is_tda = True


class TDHF(_TDBase):
    _is_tda = False


class TDDFT(_TDBase):
    _is_tda = False


CIS = TDA
RPA = TDDFT
dRPA = TDDFT
dTDA = TDA

rhf = SimpleNamespace(TDA=TDA, TDHF=TDHF, CIS=CIS, RPA=RPA)
uhf = SimpleNamespace(TDA=TDA, TDHF=TDHF, CIS=CIS, RPA=RPA)
rks = SimpleNamespace(TDA=TDA, TDDFT=TDDFT, dRPA=dRPA, dTDA=dTDA)
uks = SimpleNamespace(TDA=TDA, TDDFT=TDDFT, dRPA=dRPA, dTDA=dTDA)

__all__ = ["CIS", "RPA", "TDA", "TDDFT", "TDHF", "dRPA", "dTDA", "rhf", "rks", "uhf", "uks"]
