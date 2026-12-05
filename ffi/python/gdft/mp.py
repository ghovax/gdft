"""MP2 and DF-MP2 classes mirroring pyscf.mp."""

from __future__ import annotations

import ctypes
from typing import Any

from . import _ffi as ffi
from ._bridge import c_str, require_lib_g16, require_lib_gdft
from .errors import check_rc
from .scf import _SCFBase


class MP2:
    """MP2 / DF-MP2 correlation energy solver mirroring pyscf.mp.MP2."""

    def __init__(self, mf: _SCFBase, *, frozen: int = 0, density_fit: bool = True, auxbasis: str | None = None) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.frozen = int(frozen) if frozen is not None else 0
        self.with_df = bool(density_fit)
        self.auxbasis = auxbasis
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def density_fit(self, auxbasis: str | None = None) -> MP2:
        self.with_df = True
        self.auxbasis = auxbasis
        return self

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
        return f"<gdft.mp.MP2 frozen={self.frozen} e_corr={self.e_corr:.8f} e_tot={self.e_tot:.8f}>"

    def run(self) -> MP2:
        self.kernel()
        return self


RMP2 = MP2
UMP2 = MP2


def DFMP2(mf: _SCFBase, *, frozen: int = 0, auxbasis: str | None = None) -> MP2:
    return MP2(mf, frozen=frozen, density_fit=True, auxbasis=auxbasis)


DFRMP2 = DFMP2
DFUMP2 = DFMP2


__all__ = ["DFMP2", "DFRMP2", "DFUMP2", "MP2", "RMP2", "UMP2"]
