"""Molecular properties (NMR, Polarizability, EPR, population analysis, dielectric, Boys) mirroring pyscf.prop."""

from __future__ import annotations

import ctypes

import numpy as np

from . import _ffi as ffi
from ._bridge import copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class Properties:
    """Molecular property driver backed by C11 gdft_exec_prop."""

    def __init__(self, mf: _SCFBase, *, flags: int = 0) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.flags = int(flags)
        self.dip: np.ndarray | None = None
        self.mulliken: np.ndarray | None = None
        self.nmr_iso: np.ndarray | None = None
        self.nmr_aniso: np.ndarray | None = None
        self.esp_q: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.prop.{type(self).__name__} natm={self.mol.natm} flags={self.flags}>"

    def kernel(self) -> dict[str, np.ndarray | None]:
        self.mf.validate()
        spec, _k1 = self.mol._to_c_spec()
        scfg, _k2 = self.mf._to_c_cfg()
        pcfg = ffi.gdft_prop_cfg()
        pcfg.flags = self.flags
        mf_ptr = ctypes.byref(self.mf._c_res) if self.mf._c_res is not None else None
        out = ffi.gdft_prop_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_prop(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(pcfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.dip = np.array([out.dip[0], out.dip[1], out.dip[2]], dtype=np.float64)
            self.mulliken = copy_double_ptr(out.mulliken, (out.natm,))
            self.nmr_iso = copy_double_ptr(out.nmr_iso, (out.natm,))
            self.nmr_aniso = copy_double_ptr(out.nmr_aniso, (out.natm,))
            self.esp_q = copy_double_ptr(out.esp_q, (out.natm,))
        finally:
            require_lib_gdft().gdft_prop_res_free(ctypes.byref(out))
        return {
            "dip": self.dip,
            "mulliken": self.mulliken,
            "nmr_iso": self.nmr_iso,
            "nmr_aniso": self.nmr_aniso,
            "esp_q": self.esp_q,
        }


class NMR(Properties):
    """GIAO NMR chemical shielding solver mirroring pyscf.prop.nmr."""

    def __init__(self, mf: _SCFBase) -> None:
        super().__init__(mf, flags=ffi.GDFT_PROP_NMR)

    def kernel(self) -> np.ndarray:
        super().kernel()
        assert self.nmr_iso is not None
        return self.nmr_iso


class Polarizability:
    """Static electric dipole polarizability tensor (3, 3) in a.u. backed by C11 CPHF."""

    def __init__(self, mf: _SCFBase) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.polar: np.ndarray | None = None

    def __repr__(self) -> str:
        iso = float(np.trace(self.polar) / 3.0) if self.polar is not None else 0.0
        return f"<gdft.prop.Polarizability natm={self.mol.natm} iso={iso:.4f}>"

    def polarizability(self) -> np.ndarray:
        """Compute and return the (3, 3) static polarizability tensor in atomic units."""
        from . import hessian

        h = hessian.Hessian(self.mf)
        h.kernel()
        assert h.polar is not None
        self.polar = h.polar.copy()
        return self.polar

    kernel = polarizability

    def run(self) -> Polarizability:
        self.kernel()
        return self


__all__ = ["NMR", "Polarizability", "Properties"]
