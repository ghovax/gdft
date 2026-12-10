"""Periodic k-point :math:`G_0W_0` quasiparticle band gap, dRPA, and BSE optical excitations.

All :math:`G_0W_0` quasiparticle energies, band gaps, dRPA correlation energies, and BSE excitation energies are returned in atomic units (Hartree).
"""

from __future__ import annotations

import ctypes
import math

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from ..errors import GDFTError
from ..scf import _resolve_nthreads
from .gto import Cell
from .mp import _init_pbc_c_job


class KGW:
    """Periodic :math:`k`-point :math:`G_0W_0` / dRPA / BSE solver backed by C11 gdft_pbc_posthf_run."""

    def __init__(
        self,
        cell: Cell,
        *,
        nk: tuple[int, int, int] = (1, 1, 1),
        n_omega: int = 16,
        do_mp2: bool = False,
        do_rpa: bool = True,
        do_gw: bool = True,
        nthreads: int = 0,
    ) -> None:
        """Configure a periodic :math:`G_0W_0` / BSE / dRPA calculation on a built Cell."""
        self.cell = cell
        self.nk_mesh = (int(nk[0]), int(nk[1]), int(nk[2]))
        self.n_omega = int(n_omega)
        self.do_mp2 = bool(do_mp2)
        self.do_rpa = bool(do_rpa)
        self.do_gw = bool(do_gw)
        self.nthreads = _resolve_nthreads(nthreads)

        self.nk: int = 1
        self.e_hf: float = 0.0
        self.e_kmp2: float = 0.0
        self.e_krpa: float = 0.0
        self.qp_homo: float = 0.0
        self.qp_lumo: float = 0.0
        self.gw_gap: float = 0.0
        self.bse_e1: float = 0.0
        self.eps_head: float = 1.0
        self.eps_macro: float = 1.0
        self.eps_inv_00: float = 1.0
        self.exciton_binding: float = 0.0
        self.converged: bool = False

    def kernel(self) -> tuple[float, float]:
        """Run C11 gdft_pbc_posthf_run and return (gw_gap, bse_e1) in Hartree."""
        lib = ffi.LIB_GDFT
        if lib is None or not hasattr(lib, "gdft_pbc_posthf_run"):
            raise GDFTError("libgdft does not export gdft_pbc_posthf_run", code=ffi.GDFT_ERR_RUNTIME)
        job, _in_job, fn_handle = _init_pbc_c_job(self.cell, nthreads=self.nthreads)
        lib = require_lib_gdft()
        try:
            cfg = ffi.gdft_pbc_posthf_cfg()
            cfg.nk[0], cfg.nk[1], cfg.nk[2] = self.nk_mesh
            cfg.n_omega = self.n_omega
            cfg.do_mp2 = 1 if self.do_mp2 else 0
            cfg.do_rpa = 1 if self.do_rpa else 0
            cfg.do_gw = 1 if self.do_gw else 0
            res = ffi.gdft_pbc_posthf_res()
            rc = lib.gdft_pbc_posthf_run(ctypes.byref(job), ctypes.byref(cfg), ctypes.byref(res))
            if rc != 0:
                raise GDFTError(f"gdft_pbc_posthf_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            self.nk = int(res.nk)
            self.e_hf = float(res.e_hf)
            self.e_kmp2 = float(res.e_kmp2)
            self.e_krpa = float(res.e_krpa)
            self.qp_homo = float(res.qp_homo)
            self.qp_lumo = float(res.qp_lumo)
            self.gw_gap = float(res.gw_gap)
            self.bse_e1 = float(res.bse_e1)
            self.eps_head = float(res.eps_head)
            self.eps_macro = self.eps_head
            self.eps_inv_00 = 1.0 / self.eps_macro if self.eps_macro > 0.0 else 1.0
            self.exciton_binding = self.gw_gap - self.bse_e1
            base_conv = bool(getattr(getattr(self, "_scf", None), "converged", True))
            self.converged = bool(
                rc == 0
                and base_conv
                and math.isfinite(self.e_hf)
                and math.isfinite(self.gw_gap)
                and math.isfinite(self.bse_e1)
            )
        finally:
            lib.gdft_func_close(fn_handle)
        return self.gw_gap, self.bse_e1

    def run(self) -> KGW:
        """Run periodic :math:`G_0W_0` / BSE and return self."""
        self.kernel()
        return self


GW = KGW

__all__ = ["GW", "KGW"]
