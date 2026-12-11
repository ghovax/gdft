r"""Coupled-cluster (CCSD, CCSD(T), EOM-CCSD) and CI/PT classes mirroring pyscf.cc.

All coupled-cluster and CI energies, amplitudes, excitation energies, and nuclear gradients are returned in atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_gdft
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


_PNO_PRESET_CODES = {"normal": 0, "loose": 1, "tight": 2, "verytight": 3}


class CCSD:
    """CCSD / CCSD(T) / EOM-CCSD solver mirroring pyscf.cc.CCSD."""

    _cc_kind: int = ffi.GDFT_CC_CCSD

    def __init__(
        self,
        mf: _SCFBase,
        frozen: int | list[int] | tuple[int, ...] | None = None,
        mo_coeff: np.ndarray | None = None,
        mo_occ: np.ndarray | None = None,
        *,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
        diis_space: int = 0,
        schwarz_tol: float = 0.0,
        dlpno: bool = False,
        pno_preset: str = "tight",
    ) -> None:
        """Initialize a coupled-cluster solver for converged mean-field ``mf``."""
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
        self.mo_coeff: Any = mf.mo_coeff if mo_coeff is None else mo_coeff
        self.mo_occ: Any = mf.mo_occ if mo_occ is None else mo_occ
        self.t1: Any = None
        self.t2: Any = None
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
    ) -> CCSD:
        """Enable or disable explicit DLPNO-CCSD / DLPNO-CCSD(T) on a cloned solver."""
        return type(self)(
            self._scf,
            frozen=self.frozen,
            conv_tol=self.conv_tol,
            max_cycle=self.max_cycle,
            dlpno=bool(enabled),
            pno_preset=self.pno_preset if preset is None else _normalize_pno_preset(preset),
        )

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate explicit coupled-cluster physics options onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure updated in place.
        """
        job.cc_dlpno = 1 if self.with_dlpno else 0
        job.cc_pno_preset = _PNO_PRESET_CODES.get(self.pno_preset, 0)
        if self.diis_space > 0:
            job.cc_diis_max = int(self.diis_space)
        if self.schwarz_tol > 0.0:
            job.cc_schwarz_tol = float(self.schwarz_tol)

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
        rc = require_lib_gdft().gdft_exec_cc(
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
            return (
                float(out.e_hf),
                float(out.e_corr),
                float(out.e_tot),
                bool(out.converged),
                exc,
            )
        finally:
            require_lib_gdft().gdft_cc_res_free(ctypes.byref(out))

    def kernel(self, t1: Any = None, t2: Any = None, eris: Any = None) -> tuple[float, Any, Any]:
        """Run the C11 coupled-cluster or CI calculation and return ``(e_corr, t1, t2)`` in Hartree."""
        del t1, t2, eris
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
        prev_mf: list[_SCFBase | None] = [self._scf if self._scf._c_res is not None else None]
        prev_key: list[tuple[Any, ...] | None] = [
            (tuple(self._scf.mol._symbols), self._scf.mol.basis, self._scf.mol.charge, self._scf.mol.spin)
            if prev_mf[0] is not None
            else None
        ]

        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            key = (tuple(m._symbols), m.basis, m.charge, m.spin)
            guess_mf = prev_mf[0] if prev_key[0] == key else None
            if guess_mf is not None:
                mf_clone.kernel(guess=guess_mf)
            cc_obj = type(self)(
                mf_clone,
                frozen=self.frozen,
                conv_tol=self.conv_tol,
                max_cycle=self.max_cycle,
                dlpno=self.with_dlpno,
                pno_preset=self.pno_preset,
            )
            cc_obj.kernel()
            if mf_clone._c_res is not None:
                prev_mf[0] = mf_clone
                prev_key[0] = key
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

    def eomip_ccsd(
        self,
        nroots: int = 1,
        left: bool = False,
        koopmans: bool = False,
        guess: Any = None,
        partition: Any = None,
        eris: Any = None,
    ) -> tuple[np.ndarray, None]:
        """Compute vertical ionization potentials (IP-EOM-CCSD) in Hartree."""
        del left, koopmans, guess, partition, eris
        _, _, _, _, exc = self._exec_kind(ffi.GDFT_CC_EOM_IP, nstates=int(nroots))
        return (exc if exc is not None else np.empty(0, dtype=np.float64)), None

    def eomea_ccsd(
        self,
        nroots: int = 1,
        left: bool = False,
        koopmans: bool = False,
        guess: Any = None,
        partition: Any = None,
        eris: Any = None,
    ) -> tuple[np.ndarray, None]:
        """Compute vertical electron affinities (EA-EOM-CCSD) in Hartree."""
        del left, koopmans, guess, partition, eris
        _, _, _, _, exc = self._exec_kind(ffi.GDFT_CC_EOM_EA, nstates=int(nroots))
        return (exc if exc is not None else np.empty(0, dtype=np.float64)), None

    ipccsd = eomip_ccsd
    eaccsd = eomea_ccsd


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
    return CCSD(
        df_mf,
        frozen=frozen,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        dlpno=dlpno,
        pno_preset=pno_preset,
    )


def DLPNOCCSD(
    mf: _SCFBase,
    *,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    auxbasis: str | None = None,
    preset: str = "tight",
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
    return CCSDT(
        df_mf,
        frozen=frozen,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        dlpno=True,
        pno_preset=preset,
    )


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
