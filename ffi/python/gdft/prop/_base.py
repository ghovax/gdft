"""Shared C11 molecular property driver base for gdft.prop submodules."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import copy_double_ptr, require_lib_g16, require_lib_gdft
from ..errors import check_rc
from ..scf import _SCFBase


class Properties:
    """Molecular property driver backed by C11 gdft_exec_prop."""

    def __init__(self, mf: _SCFBase, *, flags: int = 0, nmr_tol: float = 0.0) -> None:
        self.mf = mf
        self._scf = mf
        self.mol = mf.mol
        self.flags = int(flags)
        self.nmr_tol = float(nmr_tol)
        self.dip: np.ndarray | None = None
        self.mulliken: np.ndarray | None = None
        self.nmr_iso: np.ndarray | None = None
        self.nmr_aniso: np.ndarray | None = None
        self.esp_q: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.prop.{type(self).__name__} natm={self.mol.natm} flags={self.flags}>"

    def kernel(self) -> Any:
        """Run the C11 molecular properties kernel and populate dipole, quadrupole, charges, and shielding."""
        self.mf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.mf._c_cfg()
        pcfg = ffi.gdft_prop_cfg()
        pcfg.flags = self.flags
        pcfg.nmr_tol = float(self.nmr_tol)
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

    def run(self) -> Properties:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)
