"""Analytic nuclear gradients mirroring pyscf.grad."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class Gradients:
    """Analytic nuclear gradient solver mirroring pyscf.grad.rhf.Gradients."""

    def __init__(self, base: _SCFBase, *, root: int = 0, root_tda: bool = False, td_noneq: bool = False) -> None:
        self.base = base
        self.mol = base.mol
        self.root = int(root)
        self.root_tda = bool(root_tda)
        self.td_noneq = bool(td_noneq)
        self.de: np.ndarray | None = None
        self.e_tot: float = 0.0
        self.converged: bool = False

    def kernel(self) -> np.ndarray:
        self.base.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self.base._to_c_cfg()
        gcfg = ffi.gdft_grad_cfg()
        gcfg.root = self.root
        gcfg.root_tda = 1 if self.root_tda else 0
        gcfg.td_noneq = 1 if self.td_noneq else 0
        mf_ptr = ctypes.byref(self.base._c_res) if self.base._c_res is not None else None
        out = ffi.gdft_grad_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_grad(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(gcfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.e_tot = float(out.e_tot)
            self.de = copy_double_ptr(out.grad, (out.natm, 3))
        finally:
            require_lib_gdft().gdft_grad_res_free(ctypes.byref(out))
        assert self.de is not None
        return self.de

    def __repr__(self) -> str:
        return f"<gdft.grad.Gradients natm={self.mol.natm} converged={self.converged}>"

    def run(self) -> Gradients:
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Any) -> tuple[float, np.ndarray]:
            m = mol_or_geom if hasattr(mol_or_geom, "_to_c_spec") else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self.base._clone_cfg()
            b.mol = m
            g = Gradients(b, root=self.root, root_tda=self.root_tda, td_noneq=self.td_noneq)
            de = g.kernel()
            return g.e_tot, de

        return _scanner


class MP2Gradients:
    """Analytic DF-MP2 nuclear gradient driver backed by C11 gdft_api_mp2_vjp, mirroring pyscf.grad.mp2.Gradients."""

    def __init__(self, mp_obj: Any) -> None:
        self.base = mp_obj
        self._scf = mp_obj._scf if hasattr(mp_obj, "_scf") else mp_obj
        self.mol = self._scf.mol
        self.de: np.ndarray | None = None
        self.e_tot: float = 0.0
        self.converged: bool = False

    def __repr__(self) -> str:
        gmax = float(np.max(np.abs(self.de))) if self.de is not None and self.de.size else 0.0
        return f"<gdft.grad.MP2Gradients natm={self.mol.natm} gmax={gmax:.3e}>"

    def kernel(self) -> np.ndarray:
        from .interop import mp2_vjp

        if not getattr(self.base, "converged", False) and hasattr(self.base, "kernel"):
            self.base.kernel()
        self.e_tot = float(getattr(self.base, "e_tot", 0.0))
        nth = int(self._scf.nthreads) if getattr(self._scf, "nthreads", 0) > 0 else 1
        self.de = mp2_vjp(self._scf, dL_dE=1.0, nthreads=nth)
        self.converged = True
        return self.de

    grad = kernel

    def run(self) -> MP2Gradients:
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Any) -> tuple[float, np.ndarray]:
            m = mol_or_geom if hasattr(mol_or_geom, "_to_c_spec") else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self._scf._clone_cfg()
            b.mol = m
            from . import mp

            mp_clone = mp.MP2(
                b,
                frozen=getattr(self.base, "frozen", 0),
                density_fit=getattr(self.base, "with_df", True),
                auxbasis=getattr(self.base, "auxbasis", None),
            )
            g = MP2Gradients(mp_clone)
            de = g.kernel()
            return g.e_tot, de

        return _scanner


def _td_grad(td_obj: Any, state: int = 1) -> Gradients:
    if hasattr(td_obj, "nuc_grad_method"):
        return td_obj.nuc_grad_method(state=state)
    return Gradients(td_obj, root=int(state))


RHF = Gradients
UHF = Gradients
RKS = Gradients
UKS = Gradients

rhf = SimpleNamespace(Gradients=Gradients)
uhf = SimpleNamespace(Gradients=Gradients)
rks = SimpleNamespace(Gradients=Gradients)
uks = SimpleNamespace(Gradients=Gradients)
mp2 = SimpleNamespace(
    Gradients=lambda mp_obj: mp_obj.nuc_grad_method() if hasattr(mp_obj, "nuc_grad_method") else MP2Gradients(mp_obj)
)
ccsd = SimpleNamespace(Gradients=lambda cc_obj: Gradients(cc_obj._scf if hasattr(cc_obj, "_scf") else cc_obj))
tdscf = SimpleNamespace(Gradients=_td_grad, TDA=_td_grad, TDHF=_td_grad)
tddft = SimpleNamespace(Gradients=_td_grad, TDA=_td_grad, TDDFT=_td_grad)

__all__ = [
    "RHF",
    "RKS",
    "UHF",
    "UKS",
    "Gradients",
    "MP2Gradients",
    "ccsd",
    "mp2",
    "rhf",
    "rks",
    "tddft",
    "tdscf",
    "uhf",
    "uks",
]
