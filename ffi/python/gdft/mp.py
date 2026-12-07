"""MP2 and DF-MP2 classes mirroring pyscf.mp."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import c_str, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .gto import Mole
from .scf import _SCFBase


def _normalize_frozen(frozen: int | list[int] | tuple[int, ...] | np.ndarray | None) -> int:
    if frozen is None:
        return 0
    if isinstance(frozen, (list, tuple, np.ndarray)):
        return len(frozen)
    return int(frozen)


def _dlpno_mp2_fn() -> Any:
    lib = require_lib_g16()
    fn = lib.gdft_exec_dlpno_mp2
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_mol_spec),
        ctypes.POINTER(ffi.gdft_scf_cfg),
        ctypes.POINTER(ffi.gdft_mf_res),
        ctypes.POINTER(ffi.gdft_mp2_cfg),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ffi.gdft_mp2_res),
        ctypes.POINTER(ffi.gdft_diag),
    ]
    fn.restype = ctypes.c_int
    return fn


class MP2:
    """MP2 / DF-MP2 / opt-in DLPNO-MP2 correlation energy solver mirroring pyscf.mp.MP2."""

    def __init__(
        self,
        mf: _SCFBase,
        frozen: int | list[int] | tuple[int, ...] | None = 0,
        *,
        density_fit: bool = True,
        auxbasis: str | None = None,
        dlpno: bool = False,
        tcut_pno: float = 0.0,
        tcut_pairs: float = 0.0,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.frozen = _normalize_frozen(frozen)
        self.with_df = bool(density_fit)
        self.auxbasis = auxbasis
        self.dlpno = bool(dlpno)
        self.tcut_pno = float(tcut_pno)
        self.tcut_pairs = float(tcut_pairs)
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def density_fit(self, auxbasis: str | None = None) -> MP2:
        self.with_df = True
        self.auxbasis = auxbasis
        return self

    def DLPNO(
        self,
        enabled: bool = True,
        *,
        tcut_pno: float | None = None,
        tcut_pairs: float | None = None,
    ) -> MP2:
        """Enable or disable opt-in DLPNO-MP2 on a cloned MP2 object (PySCF-style fluent switch)."""
        return MP2(
            self._scf,
            frozen=self.frozen,
            density_fit=True if enabled else self.with_df,
            auxbasis=self.auxbasis,
            dlpno=bool(enabled),
            tcut_pno=self.tcut_pno if tcut_pno is None else float(tcut_pno),
            tcut_pairs=self.tcut_pairs if tcut_pairs is None else float(tcut_pairs),
        )

    def kernel(self) -> tuple[float, Any]:
        self._scf.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self._scf._to_c_cfg()
        mcfg = ffi.gdft_mp2_cfg()
        mcfg.frozen = int(self.frozen)
        mcfg.density_fit = 1 if self.with_df else 0
        aux_b = c_str(self.auxbasis)
        mcfg.aux_basis = aux_b
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_mp2_res()
        diag = ffi.gdft_diag()
        if self.dlpno:
            rc = _dlpno_mp2_fn()(
                ctypes.byref(spec),
                ctypes.byref(scfg),
                mf_ptr,
                ctypes.byref(mcfg),
                ctypes.c_double(self.tcut_pno),
                ctypes.c_double(self.tcut_pairs),
                ctypes.byref(out),
                ctypes.byref(diag),
            )
        else:
            rc = require_lib_g16().gdft_exec_mp2(
                ctypes.byref(spec),
                ctypes.byref(scfg),
                mf_ptr,
                ctypes.byref(mcfg),
                ctypes.byref(out),
                ctypes.byref(diag),
            )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.e_hf = float(out.e_hf)
            self.e_corr = float(out.e_corr)
            self.e_tot = float(out.e_tot)
        finally:
            require_lib_gdft().gdft_mp2_res_free(ctypes.byref(out))
        return self.e_corr, None

    def __repr__(self) -> str:
        mode = "DLPNO-MP2" if self.dlpno else "MP2"
        return f"<gdft.mp.{mode} frozen={self.frozen} e_corr={self.e_corr:.8f} e_tot={self.e_tot:.8f}>"

    def run(self) -> MP2:
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self) -> Any:
        from . import grad

        return grad.MP2Gradients(self)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            mp_obj = MP2(
                mf_clone,
                frozen=self.frozen,
                density_fit=self.with_df,
                auxbasis=self.auxbasis,
                dlpno=self.dlpno,
                tcut_pno=self.tcut_pno,
                tcut_pairs=self.tcut_pairs,
            )
            mp_obj.kernel()
            self.e_hf = mp_obj.e_hf
            self.e_corr = mp_obj.e_corr
            self.e_tot = mp_obj.e_tot
            self.converged = mp_obj.converged
            return mp_obj.e_tot

        return _scanner


RMP2 = MP2
UMP2 = MP2


def DFMP2(
    mf: _SCFBase,
    frozen: int | list[int] | tuple[int, ...] | None = 0,
    *,
    auxbasis: str | None = None,
    dlpno: bool = False,
    tcut_pno: float = 0.0,
    tcut_pairs: float = 0.0,
) -> MP2:
    return MP2(
        mf,
        frozen=frozen,
        density_fit=True,
        auxbasis=auxbasis,
        dlpno=dlpno,
        tcut_pno=tcut_pno,
        tcut_pairs=tcut_pairs,
    )


def DLPNOMP2(
    mf: _SCFBase,
    frozen: int | list[int] | tuple[int, ...] | None = 0,
    *,
    auxbasis: str | None = None,
    tcut_pno: float = 0.0,
    tcut_pairs: float = 0.0,
) -> MP2:
    """Opt-in DLPNO-MP2 solver mirroring pyscf.mp.DFMP2."""
    return MP2(
        mf,
        frozen=frozen,
        density_fit=True,
        auxbasis=auxbasis,
        dlpno=True,
        tcut_pno=tcut_pno,
        tcut_pairs=tcut_pairs,
    )


DFRMP2 = DFMP2
DFUMP2 = DFMP2

mp2 = SimpleNamespace(MP2=MP2, RMP2=RMP2, DLPNOMP2=DLPNOMP2)
ump2 = SimpleNamespace(UMP2=UMP2)
dfmp2 = SimpleNamespace(DFMP2=DFMP2, DFRMP2=DFRMP2, DFUMP2=DFUMP2, DLPNOMP2=DLPNOMP2)

__all__ = ["DFMP2", "DFRMP2", "DFUMP2", "DLPNOMP2", "MP2", "RMP2", "UMP2", "dfmp2", "mp2", "ump2"]
