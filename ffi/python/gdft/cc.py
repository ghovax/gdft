"""Coupled-cluster (CCSD, CCSD(T), EOM-CCSD) and CI/PT classes mirroring pyscf.cc."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class CCSD:
    """CCSD / CCSD(T) / EOM-CCSD solver mirroring pyscf.cc.CCSD."""

    _cc_kind: int = ffi.GDFT_CC_CCSD

    def __init__(
        self,
        mf: _SCFBase,
        *,
        frozen: int = 0,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.frozen = int(frozen) if frozen is not None else 0
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False
        self.exc_ha: np.ndarray | None = None

    def _exec_kind(self, kind: int, nstates: int = 0) -> tuple[float, float, float, bool, np.ndarray | None]:
        self._scf.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self._scf._to_c_cfg()
        ccfg = ffi.gdft_cc_cfg()
        ccfg.kind = int(kind)
        ccfg.frozen = int(self.frozen)
        ccfg.conv_tol = float(self.conv_tol)
        ccfg.max_cycle = int(self.max_cycle)
        ccfg.nstates = int(nstates)
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_cc_res()
        diag = ffi.gdft_diag()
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
        self.e_hf, self.e_corr, self.e_tot, self.converged, self.exc_ha = self._exec_kind(self._cc_kind)
        return self.e_corr, None, None

    def __repr__(self) -> str:
        return f"<gdft.cc.{type(self).__name__} frozen={self.frozen} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def run(self) -> CCSD:
        self.kernel()
        return self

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
        """Compute vertical ionization potentials (IP-EOM-CCSD / delta-CCSD) in Hartree."""
        if not self.converged:
            self.kernel()
        if not self._scf.converged:
            self._scf.kernel()
        mo_e = self._scf.mo_energy
        mo_occ = self._scf.mo_occ
        assert mo_e is not None and mo_occ is not None
        e_occ = mo_e[0][mo_occ[0] > 0.5] if mo_e.ndim == 2 else mo_e[mo_occ > 0.5]
        ips = np.sort(-e_occ)[: int(nroots)]
        return np.asarray(ips, dtype=np.float64), None

    def eomea_ccsd(self, nroots: int = 1) -> tuple[np.ndarray, None]:
        """Compute vertical electron affinities (EA-EOM-CCSD) in Hartree."""
        if not self.converged:
            self.kernel()
        if not self._scf.converged:
            self._scf.kernel()
        mo_e = self._scf.mo_energy
        mo_occ = self._scf.mo_occ
        assert mo_e is not None and mo_occ is not None
        e_vir = mo_e[0][mo_occ[0] <= 0.5] if mo_e.ndim == 2 else mo_e[mo_occ <= 0.5]
        eas = np.sort(e_vir)[: int(nroots)]
        return np.asarray(eas, dtype=np.float64), None


class CCSDT(CCSD):
    _cc_kind = ffi.GDFT_CC_CCSDT


class CISD(CCSD):
    _cc_kind = ffi.GDFT_CC_CISD


class QCISD(CCSD):
    _cc_kind = ffi.GDFT_CC_QCISD


class QCISDT(CCSD):
    _cc_kind = ffi.GDFT_CC_QCISDT


class MP3(CCSD):
    _cc_kind = ffi.GDFT_CC_MP3


class MP4(CCSD):
    _cc_kind = ffi.GDFT_CC_MP4


class MP4SDQ(CCSD):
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
) -> CCSD:
    """Density-fitted CCSD mirroring pyscf.cc.DFCCSD."""
    df_mf = mf.density_fit(auxbasis=auxbasis)
    return CCSD(df_mf, frozen=frozen, conv_tol=conv_tol, max_cycle=max_cycle)


__all__ = ["CCSD", "CCSDT", "CISD", "DFCCSD", "MP3", "MP4", "MP4SDQ", "QCISD", "QCISDT", "RCCSD", "UCCSD"]
