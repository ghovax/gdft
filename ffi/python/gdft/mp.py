"""MP2 and DF-MP2 classes mirroring pyscf.mp."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import c_str, copy_double_ptr, require_lib_g16, require_lib_gdft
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


def _mp2_hess_fn() -> Any:
    lib = require_lib_g16()
    fn = lib.gdft_exec_mp2_hess
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_mol_spec),
        ctypes.POINTER(ffi.gdft_scf_cfg),
        ctypes.POINTER(ffi.gdft_mf_res),
        ctypes.POINTER(ffi.gdft_mp2_cfg),
        ctypes.POINTER(ffi.gdft_hess_cfg),
        ctypes.POINTER(ffi.gdft_hess_res),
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
        mp2_occ_tile_bytes: int = 0,
        mp2_occ_tile_max: int = 0,
    ) -> None:
        """Initialize an MP2 / DF-MP2 / DLPNO-MP2 solver for converged mean-field ``mf``.

        Args:
            mf: Converged mean-field object providing molecule and orbitals.
            frozen: Number of frozen core orbitals (or orbital index sequence).
            density_fit: Whether to use density-fitted RI-MP2 (default True).
            auxbasis: Optional auxiliary basis name override.
            dlpno: Whether to run opt-in DLPNO-MP2.
            tcut_pno: Optional DLPNO PNO truncation threshold (0 uses default).
            tcut_pairs: Optional DLPNO pair screening threshold (0 uses default).
            mp2_occ_tile_bytes: Target per-thread occupied-pair tile budget in bytes (0 uses ``gdft_job_init`` default 8 MiB).
            mp2_occ_tile_max: Maximum occupied-orbital tile size (0 uses ``gdft_job_init`` default 8).
        """
        self._scf = mf
        self.mol = mf.mol
        self.frozen = _normalize_frozen(frozen)
        self.with_df = bool(density_fit)
        self.auxbasis = auxbasis
        self.dlpno = bool(dlpno)
        self.tcut_pno = float(tcut_pno)
        self.tcut_pairs = float(tcut_pairs)
        self.mp2_occ_tile_bytes: int = int(mp2_occ_tile_bytes)
        self.mp2_occ_tile_max: int = int(mp2_occ_tile_max)
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def density_fit(self, auxbasis: str | None = None) -> MP2:
        """Enable RI/density-fitting MP2 with optional ``auxbasis`` and return ``self``."""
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
            mp2_occ_tile_bytes=self.mp2_occ_tile_bytes,
            mp2_occ_tile_max=self.mp2_occ_tile_max,
        )

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate non-zero MP2 tiling overrides onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure updated in place.
        """
        if self.mp2_occ_tile_bytes > 0:
            job.mp2_occ_tile_bytes = int(self.mp2_occ_tile_bytes)
        if self.mp2_occ_tile_max > 0:
            job.mp2_occ_tile_max = int(self.mp2_occ_tile_max)

    def kernel(self) -> tuple[float, Any]:
        """Run C11 MP2/DF-MP2/DLPNO-MP2 and return ``(e_corr, t2)`` in Hartree."""
        self._scf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self._scf._c_cfg()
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
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self) -> Any:
        """Return an analytic ``MP2Gradients`` nuclear gradient driver bound to this MP2 object."""
        from . import grad

        return grad.MP2Gradients(self)

    Gradients = nuc_grad_method

    def Hessian(
        self,
        *,
        temp_k: float = 298.15,
        press_atm: float = 1.0,
        cphf_maxit: int = 0,
        cphf_tol: float = 0.0,
    ) -> MP2Hessian:
        """Return an analytic DF-MP2 Hessian driver bound to this MP2 object (temperature in K, pressure in atm)."""
        return MP2Hessian(
            self,
            temp_k=temp_k,
            press_atm=press_atm,
            cphf_maxit=cphf_maxit,
            cphf_tol=cphf_tol,
        )

    def as_scanner(self) -> Any:
        """Return a callable scanner mapping a ``Mole`` or coordinates to total MP2 energy in Hartree."""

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
    """Return a density-fitted ``MP2`` solver configured with ``frozen``, ``auxbasis``, and optional DLPNO settings."""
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


class MP2Hessian:
    """Analytic DF-MP2 nuclear Hessian and harmonic frequency solver backed by C11 gdft_exec_mp2_hess."""

    def __init__(
        self,
        mp_obj: MP2,
        *,
        temp_k: float = 298.15,
        press_atm: float = 1.0,
        cphf_maxit: int = 0,
        cphf_tol: float = 0.0,
    ) -> None:
        self.base = mp_obj
        self._scf = mp_obj._scf
        self.mol = mp_obj.mol
        self.temp_k = float(temp_k)
        self.press_atm = float(press_atm)
        self.cphf_maxit = int(cphf_maxit)
        self.cphf_tol = float(cphf_tol)

        self.converged: bool = False
        self.e_tot: float = 0.0
        self.zpe: float = 0.0
        self.e_thermal: float = 0.0
        self.h_thermal: float = 0.0
        self.g_thermal: float = 0.0
        self.s_tot: float = 0.0
        self.nimag: int = 0
        self.grad: np.ndarray | None = None
        self.hess_2d: np.ndarray | None = None
        self.de: np.ndarray | None = None
        self.dipd: np.ndarray | None = None
        self.polar: np.ndarray | None = None
        self.freq_cm: np.ndarray | None = None
        self.ir_int: np.ndarray | None = None
        self.modes: np.ndarray | None = None

    def __repr__(self) -> str:
        nmode = len(self.freq_cm) if self.freq_cm is not None else 0
        return f"<gdft.mp.MP2Hessian natm={self.mol.natm} nmode={nmode} converged={self.converged}>"

    def kernel(self) -> np.ndarray:
        """Evaluate the analytic DF-MP2 nuclear Hessian (natm, natm, 3, 3) in Hartree/bohr^2 and harmonic frequencies."""
        self._scf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self._scf._c_cfg()
        mcfg = ffi.gdft_mp2_cfg()
        mcfg.frozen = int(self.base.frozen)
        mcfg.density_fit = 1 if self.base.with_df else 0
        aux_b = c_str(self.base.auxbasis)
        mcfg.aux_basis = aux_b
        hcfg = ffi.gdft_hess_cfg()
        hcfg.temp_k = self.temp_k
        hcfg.press_atm = self.press_atm
        hcfg.cphf_maxit = int(self.cphf_maxit)
        hcfg.cphf_tol = float(self.cphf_tol)
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_hess_res()
        diag = ffi.gdft_diag()
        rc = _mp2_hess_fn()(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(mcfg),
            ctypes.byref(hcfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            natm = int(out.natm)
            self.converged = bool(out.converged)
            self.e_tot = float(out.e_tot)
            self.zpe = float(out.zpe)
            self.nimag = int(out.nimag)
            self.e_thermal = float(out.e_thermal)
            self.h_thermal = float(out.h_thermal)
            self.g_thermal = float(out.g_thermal)
            self.s_tot = float(out.s_tot)
            self.polar = np.array([out.polar[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
            self.grad = copy_double_ptr(out.grad, (natm, 3))
            self.hess_2d = copy_double_ptr(out.hess, (3 * natm, 3 * natm))
            self.dipd = copy_double_ptr(out.dipd, (3 * natm, 3))
            self.freq_cm = copy_double_ptr(out.freq_cm, (out.nmode,)) if out.nmode > 0 else np.empty(0)
            self.ir_int = copy_double_ptr(out.ir_int, (out.nmode,)) if out.nmode > 0 else np.empty(0)
            self.modes = copy_double_ptr(out.modes, (out.nmode, 3 * natm)) if out.nmode > 0 else np.empty((0, 3 * natm))
            self.de = self.hess_2d.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3).copy()
        finally:
            require_lib_gdft().gdft_hess_res_free(ctypes.byref(out))
        assert self.de is not None
        return self.de

    hess = kernel

    def run(self) -> MP2Hessian:
        """Run the analytic DF-MP2 Hessian calculation and return self."""
        self.kernel()
        return self

    def harmonic_analysis(self, *, imaginary_freq: bool = True) -> dict[str, Any]:
        """Compute mass-weighted harmonic frequencies and normal modes from the MP2 Hessian."""
        from .hessian import harmonic_analysis

        if self.de is None:
            self.kernel()
        assert self.de is not None
        return harmonic_analysis(self.mol, self.de, imaginary_freq=imaginary_freq)

    def thermo(
        self,
        *,
        temperature: float | None = None,
        pressure: float | None = None,
        freq_au: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute ideal-gas rigid-rotor harmonic-oscillator thermochemistry (K, atm) in Hartree."""
        from .hessian import thermo

        if self.de is None:
            self.kernel()
        if freq_au is None:
            freq_au = self.harmonic_analysis()["freq_au"]
        temp = self.temp_k if temperature is None else float(temperature)
        press_pa = (self.press_atm if pressure is None else float(pressure)) * 101325.0
        return thermo(self._scf, freq_au, temp, press_pa)


__all__ = ["DFMP2", "DFRMP2", "DFUMP2", "DLPNOMP2", "MP2", "RMP2", "UMP2", "MP2Hessian", "dfmp2", "mp2", "ump2"]
