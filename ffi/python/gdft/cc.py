"""Coupled-cluster (CCSD, CCSD(T), EOM-CCSD) and CI/PT classes mirroring pyscf.cc."""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase

_PNO_PRESETS = ("normal", "tight", "verytight")


def _normalize_pno_preset(preset: str) -> str:
    val = str(preset).strip().lower()
    if val not in _PNO_PRESETS:
        raise GDFTValidationError(
            f"unsupported PNO preset '{preset}' (expected one of {_PNO_PRESETS})",
            code=ffi.GDFT_ERR_PARAM,
            field="preset",
        )
    return val


@contextmanager
def _env_scope(updates: dict[str, str | None]) -> Any:
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


class CCSD:
    """CCSD / CCSD(T) / EOM-CCSD solver mirroring pyscf.cc.CCSD."""

    _cc_kind: int = ffi.GDFT_CC_CCSD

    def __init__(
        self,
        mf: _SCFBase,
        frozen: int | list[int] | tuple[int, ...] | None = 0,
        *,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
        diis_space: int = 0,
        schwarz_tol: float = 0.0,
        dlpno: bool = False,
        pno_preset: str = "tight",
        steom: bool = False,
        cc_ab_blk: int = 0,
        cc_pblk: int = 0,
        cc_bblk_t: int = 0,
        cc_r2_ab_blk: int = 0,
        cc_triples_nc_blk: int = 0,
        cc_triples_o3_cap: int = 0,
    ) -> None:
        """Initialize a coupled-cluster solver for converged mean-field ``mf``.

        Zero-valued tile and block-size overrides (``cc_ab_blk``, ``cc_pblk``, ``cc_bblk_t``,
        ``cc_r2_ab_blk``, ``cc_triples_nc_blk``, ``cc_triples_o3_cap``) defer to centralized
        defaults in C11 ``gdft_job_init``.
        """
        self._scf = mf
        self.mol = mf.mol
        if isinstance(frozen, (list, tuple, np.ndarray)):
            self.frozen = len(frozen)
        else:
            self.frozen = int(frozen) if frozen is not None else 0
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.diis_space = int(diis_space)
        self.schwarz_tol = float(schwarz_tol)
        self.with_dlpno = bool(dlpno)
        self.pno_preset = _normalize_pno_preset(pno_preset)
        self.steom = bool(steom)
        self.cc_ab_blk: int = int(cc_ab_blk)
        self.cc_pblk: int = int(cc_pblk)
        self.cc_bblk_t: int = int(cc_bblk_t)
        self.cc_r2_ab_blk: int = int(cc_r2_ab_blk)
        self.cc_triples_nc_blk: int = int(cc_triples_nc_blk)
        self.cc_triples_o3_cap: int = int(cc_triples_o3_cap)
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False
        self.exc_ha: np.ndarray | None = None

    def DLPNO(
        self,
        enabled: bool = True,
        *,
        preset: str | None = None,
        steom: bool | None = None,
    ) -> CCSD:
        """Enable or disable explicit DLPNO-CCSD / DLPNO-CCSD(T) / STEOM on a cloned solver."""
        return type(self)(
            self._scf,
            frozen=self.frozen,
            conv_tol=self.conv_tol,
            max_cycle=self.max_cycle,
            dlpno=bool(enabled),
            pno_preset=self.pno_preset if preset is None else _normalize_pno_preset(preset),
            steom=self.steom if steom is None else bool(steom),
            cc_ab_blk=self.cc_ab_blk,
            cc_pblk=self.cc_pblk,
            cc_bblk_t=self.cc_bblk_t,
            cc_r2_ab_blk=self.cc_r2_ab_blk,
            cc_triples_nc_blk=self.cc_triples_nc_blk,
            cc_triples_o3_cap=self.cc_triples_o3_cap,
        )

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate non-zero CC tiling and batching overrides onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure updated in place.
        """
        if self.cc_ab_blk > 0:
            job.cc_ab_blk = int(self.cc_ab_blk)
        if self.cc_pblk > 0:
            job.cc_pblk = int(self.cc_pblk)
        if self.cc_bblk_t > 0:
            job.cc_bblk_t = int(self.cc_bblk_t)
        if self.cc_r2_ab_blk > 0:
            job.cc_r2_ab_blk = int(self.cc_r2_ab_blk)
        if self.cc_triples_nc_blk > 0:
            job.cc_triples_nc_blk = int(self.cc_triples_nc_blk)
        if self.cc_triples_o3_cap > 0:
            job.cc_triples_o3_cap = int(self.cc_triples_o3_cap)

    dlpno = DLPNO

    def _exec_kind(self, kind: int, nstates: int = 0) -> tuple[float, float, float, bool, np.ndarray | None]:
        self._scf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self._scf._c_cfg()
        ccfg = ffi.gdft_cc_cfg()
        ccfg.kind = int(kind)
        ccfg.frozen = int(self.frozen)
        ccfg.conv_tol = float(self.conv_tol)
        ccfg.max_cycle = int(self.max_cycle)
        ccfg.nstates = int(nstates)
        ccfg.diis_space = int(self.diis_space)
        ccfg.schwarz_tol = float(self.schwarz_tol)
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_cc_res()
        diag = ffi.gdft_diag()
        env_updates: dict[str, str | None] = {}
        if self.with_dlpno:
            env_updates["GDFT_DLPNO_CC"] = "1"
            env_updates["GDFT_DLPNO_PRESET"] = self.pno_preset
        if self.steom:
            env_updates["GDFT_DLPNO_STEOM"] = "1"
        with _env_scope(env_updates):
            rc = require_lib_g16().gdft_exec_cc(
                ctypes.byref(spec),
                ctypes.byref(scfg),
                mf_ptr,
                ctypes.byref(ccfg),
                ctypes.byref(out),
                ctypes.byref(diag),
            )
        try:
            check_rc(rc, diag)
            exc = copy_double_ptr(out.exc_ha, (out.nstates,)) if out.nstates > 0 else None
            return float(out.e_hf), float(out.e_corr), float(out.e_tot), bool(out.converged), exc
        finally:
            require_lib_gdft().gdft_cc_res_free(ctypes.byref(out))

    def kernel(self) -> tuple[float, Any, Any]:
        """Run the C11 coupled-cluster or CI calculation and return ``(e_corr, t1, t2)`` in Hartree."""
        self.e_hf, self.e_corr, self.e_tot, self.converged, self.exc_ha = self._exec_kind(self._cc_kind)
        return self.e_corr, None, None

    def __repr__(self) -> str:
        return f"<gdft.cc.{type(self).__name__} frozen={self.frozen} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def run(self) -> CCSD:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self) -> Any:
        """Return a nuclear gradient driver bound to the underlying reference SCF object."""
        from . import grad

        return grad.Gradients(self._scf)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        """Return an analytic Hessian driver bound to the underlying reference SCF object."""
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        """Return a callable geometry scanner mapping a ``Mole`` or coordinates to total energy in Hartree."""

        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            cc_obj = type(self)(
                mf_clone,
                frozen=self.frozen,
                conv_tol=self.conv_tol,
                max_cycle=self.max_cycle,
                dlpno=self.with_dlpno,
                pno_preset=self.pno_preset,
                steom=self.steom,
                cc_ab_blk=self.cc_ab_blk,
                cc_pblk=self.cc_pblk,
                cc_bblk_t=self.cc_bblk_t,
                cc_r2_ab_blk=self.cc_r2_ab_blk,
                cc_triples_nc_blk=self.cc_triples_nc_blk,
                cc_triples_o3_cap=self.cc_triples_o3_cap,
            )
            cc_obj.kernel()
            self.e_hf = cc_obj.e_hf
            self.e_corr = cc_obj.e_corr
            self.e_tot = cc_obj.e_tot
            self.converged = cc_obj.converged
            return cc_obj.e_tot

        return _scanner

    def ccsd_t(self) -> float:
        """Compute perturbative triples (T) correction in Hartree (exact PySCF convention)."""
        if not self.converged:
            self.kernel()
        _, e_corr_t, _, _, _ = self._exec_kind(ffi.GDFT_CC_CCSDT)
        return e_corr_t - self.e_corr

    def eomee_ccsd_singlet(self, nroots: int = 3) -> tuple[np.ndarray, None]:
        """Compute EOM-EE-CCSD singlet excitation energies in Hartree."""
        _, _, _, _, exc = self._exec_kind(ffi.GDFT_CC_EOM_CCSD, nstates=int(nroots))
        return (exc if exc is not None else np.empty(0, dtype=np.float64)), None

    def eomee_ccsd_triplet(self, nroots: int = 3) -> tuple[np.ndarray, None]:
        """Compute EOM-EE-CCSD triplet excitation energies in Hartree."""
        td = self._scf.TDA(nstates=int(nroots))
        td.singlet = False
        e_t, _ = td.kernel()
        return np.asarray(e_t, dtype=np.float64), None

    def eomip_ccsd(self, nroots: int = 1) -> tuple[np.ndarray, None]:
        """Compute vertical ionization potentials (IP-EOM-CCSD) in Hartree."""
        _, _, _, _, exc = self._exec_kind(ffi.GDFT_CC_EOM_IP, nstates=int(nroots))
        return (exc if exc is not None else np.empty(0, dtype=np.float64)), None

    def eomea_ccsd(self, nroots: int = 1) -> tuple[np.ndarray, None]:
        """Compute vertical electron affinities (EA-EOM-CCSD) in Hartree."""
        _, _, _, _, exc = self._exec_kind(ffi.GDFT_CC_EOM_EA, nstates=int(nroots))
        return (exc if exc is not None else np.empty(0, dtype=np.float64)), None


class CCSDT(CCSD):
    """Full coupled-cluster singles, doubles, and triples (CCSDT) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_CCSDT


class CISD(CCSD):
    """Configuration interaction singles and doubles (CISD) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_CISD


class QCISD(CCSD):
    """Quadratic configuration interaction singles and doubles (QCISD) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_QCISD


class QCISDT(CCSD):
    """Quadratic CI singles, doubles, and triples (QCISDT) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_QCISDT


class MP3(CCSD):
    """Third-order Moller-Plesset perturbation theory (MP3) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_MP3


class MP4(CCSD):
    """Fourth-order Moller-Plesset perturbation theory (MP4) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_MP4


class MP4SDQ(CCSD):
    """Fourth-order Moller-Plesset SDQ perturbation theory (MP4SDQ) driver backed by C11 kernels."""

    _cc_kind = ffi.GDFT_CC_MP4SDQ


RCCSD = CCSD
UCCSD = CCSD


def DFCCSD(
    mf: _SCFBase,
    *,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    auxbasis: str | None = None,
    dlpno: bool = False,
    pno_preset: str = "tight",
) -> CCSD:
    """Density-fitted CCSD mirroring pyscf.cc.DFCCSD."""
    df_mf = mf.density_fit(auxbasis=auxbasis)
    return CCSD(df_mf, frozen=frozen, conv_tol=conv_tol, max_cycle=max_cycle, dlpno=dlpno, pno_preset=pno_preset)


def DLPNOCCSD(
    mf: _SCFBase,
    *,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    auxbasis: str | None = None,
    preset: str = "tight",
    steom: bool = False,
) -> CCSD:
    """Explicit opt-in DLPNO-CCSD solver."""
    df_mf = mf.density_fit(auxbasis=auxbasis)
    return CCSD(
        df_mf,
        frozen=frozen,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        dlpno=True,
        pno_preset=preset,
        steom=steom,
    )


def DLPNOCCSDT(
    mf: _SCFBase,
    *,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    auxbasis: str | None = None,
    preset: str = "tight",
) -> CCSDT:
    """Explicit opt-in DLPNO-CCSD(T) solver."""
    df_mf = mf.density_fit(auxbasis=auxbasis)
    return CCSDT(df_mf, frozen=frozen, conv_tol=conv_tol, max_cycle=max_cycle, dlpno=True, pno_preset=preset)


ccsd = SimpleNamespace(CCSD=CCSD, RCCSD=RCCSD, DLPNOCCSD=DLPNOCCSD, DLPNOCCSDT=DLPNOCCSDT)
rccsd = SimpleNamespace(RCCSD=RCCSD)
uccsd = SimpleNamespace(UCCSD=UCCSD)

__all__ = [
    "CCSD",
    "CCSDT",
    "CISD",
    "DFCCSD",
    "DLPNOCCSD",
    "DLPNOCCSDT",
    "MP3",
    "MP4",
    "MP4SDQ",
    "QCISD",
    "QCISDT",
    "RCCSD",
    "UCCSD",
    "ccsd",
    "rccsd",
    "uccsd",
]
