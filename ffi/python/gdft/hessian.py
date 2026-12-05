"""Analytic nuclear Hessians, harmonic vibrational analysis, and thermochemistry mirroring pyscf.hessian."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import CM_PER_HARTREE, copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class Hessian:
    """Analytic nuclear Hessian and harmonic analysis mirroring pyscf.hessian."""

    def __init__(self, base: _SCFBase, *, temp_k: float = 298.15, press_atm: float = 1.0) -> None:
        self.base = base
        self.mol = base.mol
        self.temp_k = float(temp_k)
        self.press_atm = float(press_atm)
        self.de: np.ndarray | None = None
        self.hess_2d: np.ndarray | None = None
        self.grad: np.ndarray | None = None
        self.dipd: np.ndarray | None = None
        self.polar: np.ndarray | None = None
        self.freq_cm: np.ndarray | None = None
        self.ir_int: np.ndarray | None = None
        self.modes: np.ndarray | None = None
        self.nmode: int = 0
        self.nimag: int = 0
        self.e_tot: float = 0.0
        self.zpe: float = 0.0
        self.e_thermal: float = 0.0
        self.h_thermal: float = 0.0
        self.g_thermal: float = 0.0
        self.s_tot: float = 0.0
        self.converged: bool = False

    def kernel(self) -> np.ndarray:
        """Return 4D Hessian array of shape (natm, natm, 3, 3) in Hartree/bohr^2 (exact PySCF layout)."""
        self.base.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self.base._to_c_cfg()
        hcfg = ffi.gdft_hess_cfg()
        hcfg.temp_k = self.temp_k
        hcfg.press_atm = self.press_atm
        mf_ptr = ctypes.byref(self.base._c_res) if self.base._c_res is not None else None
        out = ffi.gdft_hess_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_hess(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(hcfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            natm = int(out.natm)
            self.converged = bool(out.converged)
            self.e_tot = float(out.e_tot)
            self.nmode = int(out.nmode)
            self.nimag = int(out.nimag)
            self.zpe = float(out.zpe)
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
            assert self.hess_2d is not None
            # Convert (3*natm, 3*natm) -> PySCF (natm, natm, 3, 3)
            self.de = self.hess_2d.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3).copy()
        finally:
            require_lib_gdft().gdft_hess_res_free(ctypes.byref(out))
        assert self.de is not None
        return self.de

    def run(self) -> Hessian:
        self.kernel()
        return self


def _harmonic_analysis(hess_obj: Hessian) -> dict[str, Any]:
    freq_cm = hess_obj.freq_cm if hess_obj.freq_cm is not None else np.empty(0)
    return {
        "freq_wavenumber": freq_cm,
        "freq_au": freq_cm / CM_PER_HARTREE,
        "ir_intensity": hess_obj.ir_int,
        "norm_mode": hess_obj.modes,
        "zpe": hess_obj.zpe,
        "nimag": hess_obj.nimag,
    }


def _thermo_dict(hess_obj: Hessian) -> dict[str, tuple[float, str]]:
    return {
        "temperature": (hess_obj.temp_k, "K"),
        "pressure": (hess_obj.press_atm * 101325.0, "Pa"),
        "E0": (hess_obj.e_tot, "Eh"),
        "ZPE": (hess_obj.zpe, "Eh"),
        "E_0K": (hess_obj.e_tot + hess_obj.zpe, "Eh"),
        "E_tot": (hess_obj.e_tot + hess_obj.e_thermal, "Eh"),
        "H_tot": (hess_obj.e_tot + hess_obj.h_thermal, "Eh"),
        "G_tot": (hess_obj.e_tot + hess_obj.g_thermal, "Eh"),
        "S_tot": (hess_obj.s_tot, "Eh/K"),
    }


thermo = SimpleNamespace(harmonic_analysis=_harmonic_analysis, thermo=_thermo_dict)

RHF = Hessian
UHF = Hessian
RKS = Hessian
UKS = Hessian

__all__ = ["RHF", "RKS", "UHF", "UKS", "Hessian", "thermo"]
