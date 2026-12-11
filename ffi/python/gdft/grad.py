r"""Analytic nuclear gradients mirroring pyscf.grad.

All nuclear gradients are returned in atomic units (:math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_gdft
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
        """Compute and return the analytic nuclear gradient ``(natm, 3)`` in Hartree/Bohr."""
        self.base.validate()
        if getattr(self.base, "_custom_xc", None) is not None and self.root == 0:
            from .dft import _run_custom_xc_grad

            e_tot, conv, de = _run_custom_xc_grad(self.base)
            self.e_tot = e_tot
            self.converged = conv
            self.de = de
            return self.de
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.base._c_cfg()
        gcfg = ffi.gdft_grad_cfg()
        gcfg.root = self.root
        gcfg.root_tda = 1 if self.root_tda else 0
        gcfg.td_noneq = 1 if self.td_noneq else 0
        mf_ptr = ctypes.byref(self.base._c_res) if self.base._c_res is not None else None
        out = ffi.gdft_grad_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_grad(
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
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        """Return a callable scanner mapping a ``Mole`` or coordinates to ``(e_tot_ha, grad_ha_bohr)``."""

        def _scanner(mol_or_geom: Any) -> tuple[float, np.ndarray]:
            m = mol_or_geom if hasattr(mol_or_geom, "_c_spec") else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self.base._clone_cfg()
            b.mol = m
            g = Gradients(b, root=self.root, root_tda=self.root_tda, td_noneq=self.td_noneq)
            de = g.kernel()
            return g.e_tot, de

        return _scanner


def _dlpno_mp2_grad_fn() -> Any:
    lib = require_lib_gdft()
    fn = lib.gdft_exec_dlpno_mp2_grad
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_mol_spec),
        ctypes.POINTER(ffi.gdft_scf_cfg),
        ctypes.POINTER(ffi.gdft_mf_res),
        ctypes.POINTER(ffi.gdft_mp2_cfg),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ffi.gdft_grad_res),
        ctypes.POINTER(ffi.gdft_diag),
    ]
    fn.restype = ctypes.c_int
    return fn


class MP2Gradients:
    """Analytic DF-MP2 / opt-in DLPNO-MP2 nuclear gradient driver mirroring pyscf.grad.mp2.Gradients."""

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
        """Compute and return the analytic MP2 nuclear gradient ``(natm, 3)`` in Hartree/Bohr."""
        if getattr(self.base, "dlpno", False):
            from ._bridge import c_str

            self._scf.validate()
            spec, _k1 = self.mol._c_spec()
            scfg, _k2 = self._scf._c_cfg()
            mcfg = ffi.gdft_mp2_cfg()
            mcfg.frozen = int(getattr(self.base, "frozen", 0))
            mcfg.density_fit = 1
            aux_b = c_str(getattr(self.base, "auxbasis", None))
            mcfg.aux_basis = aux_b
            mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
            out = ffi.gdft_grad_res()
            diag = ffi.gdft_diag()
            rc = _dlpno_mp2_grad_fn()(
                ctypes.byref(spec),
                ctypes.byref(scfg),
                mf_ptr,
                ctypes.byref(mcfg),
                ctypes.c_double(float(getattr(self.base, "tcut_pno", 0.0))),
                ctypes.c_double(float(getattr(self.base, "tcut_pairs", 0.0))),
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

        from .ad import _c_job_mf
        from .errors import GDFTError
        from .scf import _resolve_nthreads

        self._scf.validate()
        lib = require_lib_gdft()
        nth = max(_resolve_nthreads(getattr(self._scf, "nthreads", 0)), 1)
        job, _inp, func, _buf = _c_job_mf(self._scf, nthreads=nth)
        try:
            job.post_hf = 1
            job.ncore = int(getattr(self.base, "frozen", 0))
            if self._scf._c_res is not None and self._scf._c_res.ckpt.dens:
                job.guess = ctypes.pointer(self._scf._c_res.ckpt)
            natm = self.mol.natm
            grad_buf = np.zeros((natm, 3), dtype=np.float64)
            res = ffi.gdft_res()
            res.grad = grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            rc = lib.gdft_job_run(ctypes.byref(job), ctypes.c_int(ffi.GDFT_FORCE), None, ctypes.byref(res))
            if rc != 0:
                raise GDFTError(f"MP2Gradients single-pass evaluation failed (rc={rc})")
            self.e_tot = float(res.energy)
            self.de = grad_buf
            if hasattr(self.base, "e_tot"):
                self.base.e_tot = float(res.energy)
            if hasattr(self.base, "e_corr"):
                self.base.e_corr = float(res.e_corr)
            if hasattr(self.base, "converged"):
                self.base.converged = not bool(res.scf_unconv)
            self.converged = bool(not res.scf_unconv and np.all(np.isfinite(self.de)))
            return self.de
        finally:
            lib.gdft_func_close(func)

    grad = kernel

    def run(self) -> MP2Gradients:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        """Return a callable scanner mapping a ``Mole`` or coordinates to ``(e_tot_ha, grad_ha_bohr)``."""

        def _scanner(mol_or_geom: Any) -> tuple[float, np.ndarray]:
            m = mol_or_geom if hasattr(mol_or_geom, "_c_spec") else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self._scf._clone_cfg()
            b.mol = m
            from . import mp

            mp_clone = mp.MP2(
                b,
                frozen=getattr(self.base, "frozen", 0),
                density_fit=getattr(self.base, "with_df", True),
                auxbasis=getattr(self.base, "auxbasis", None),
                dlpno=getattr(self.base, "dlpno", False),
                tcut_pno=getattr(self.base, "tcut_pno", 0.0),
                tcut_pairs=getattr(self.base, "tcut_pairs", 0.0),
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
