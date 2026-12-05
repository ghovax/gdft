"""Analytic nuclear gradients mirroring pyscf.grad."""

from __future__ import annotations

import ctypes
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

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Any) -> tuple[float, np.ndarray]:
            m = mol_or_geom if hasattr(mol_or_geom, "_to_c_spec") else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self.base._clone_cfg()
            b.mol = m
            g = Gradients(b, root=self.root, root_tda=self.root_tda, td_noneq=self.td_noneq)
            de = g.kernel()
            return g.e_tot, de

        return _scanner


RHF = Gradients
UHF = Gradients
RKS = Gradients
UKS = Gradients

__all__ = ["RHF", "RKS", "UHF", "UKS", "Gradients"]
