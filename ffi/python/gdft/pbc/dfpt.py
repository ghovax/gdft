"""Periodic DFPT phonon dispersion, Born effective charges, and LO-TO splitting."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import require_lib_g16
from ..errors import GDFTError
from .gto import Cell
from .mp import _init_pbc_c_job


class DFPT:
    """Periodic DFPT phonon solver backed by C11 gdft_pbc_dfpt_run."""

    def __init__(
        self,
        cell: Cell,
        *,
        disp_bohr: float = 5.0e-4,
        loto_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
        nthreads: int = 1,
    ) -> None:
        """Initialize periodic DFPT phonon solver on a built Cell."""
        self.cell = cell
        self.disp_bohr = float(disp_bohr)
        self.loto_dir = (float(loto_dir[0]), float(loto_dir[1]), float(loto_dir[2]))
        self.nthreads = int(nthreads)
        self.freqs_cm: np.ndarray | None = None
        self.dyn: np.ndarray | None = None
        self.z_born: np.ndarray | None = None
        self.eps_inf: np.ndarray | None = None
        self.loto_freqs_cm: np.ndarray | None = None

    def kernel(self, qpts_frac: Any, masses_amu: Any) -> np.ndarray:
        """Evaluate dynamical matrices and phonon frequencies (cm^-1) at fractional q-points."""
        lib = ffi.LIB_GDFT
        if lib is None or not hasattr(lib, "gdft_pbc_dfpt_run"):
            raise GDFTError("libgdft does not export gdft_pbc_dfpt_run", code=ffi.GDFT_ERR_RUNTIME)
        q_arr = np.ascontiguousarray(qpts_frac, dtype=np.float64).reshape(-1, 3)
        m_arr = np.ascontiguousarray(masses_amu, dtype=np.float64).reshape(-1)
        nq = int(q_arr.shape[0])
        dof = 3 * int(m_arr.shape[0])

        job, _in_job, fn_handle = _init_pbc_c_job(self.cell, nthreads=self.nthreads)
        lib16 = require_lib_g16()
        try:
            cfg = ffi.gdft_pbc_dfpt_cfg()
            cfg.disp_bohr = self.disp_bohr
            cfg.loto_dir[0], cfg.loto_dir[1], cfg.loto_dir[2] = self.loto_dir
            res = ffi.gdft_pbc_dfpt_res()
            rc = lib.gdft_pbc_dfpt_run(
                ctypes.byref(job),
                m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nq,
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
            if rc != 0:
                raise GDFTError(f"gdft_pbc_dfpt_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            try:
                self.freqs_cm = np.ctypeslib.as_array(res.freqs_cm, shape=(nq, dof)).copy()
                dre = np.ctypeslib.as_array(res.dyn_re, shape=(nq, dof, dof)).copy()
                dim = np.ctypeslib.as_array(res.dyn_im, shape=(nq, dof, dof)).copy()
                self.dyn = dre + 1j * dim
                self.z_born = np.ctypeslib.as_array(res.z_born, shape=(res.natm, 3, 3)).copy()
                self.eps_inf = np.array(list(res.eps_inf), dtype=np.float64).reshape(3, 3)
                self.loto_freqs_cm = np.ctypeslib.as_array(res.loto_freqs_cm, shape=(dof,)).copy()
            finally:
                lib.gdft_pbc_dfpt_res_free(ctypes.byref(res))
        finally:
            lib16.g16_func_close(fn_handle)
        assert self.freqs_cm is not None
        return self.freqs_cm

    def run(self, qpts_frac: Any, masses_amu: Any) -> DFPT:
        """Run periodic DFPT phonons and return self."""
        self.kernel(qpts_frac, masses_amu)
        return self


__all__ = ["DFPT"]
