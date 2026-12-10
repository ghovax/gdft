r"""Periodic DFPT phonon dispersion, Born effective charges, and LO-TO splitting.

All force constants and dynamical matrices are computed in atomic units; harmonic phonon frequencies are returned in :math:`\mathrm{cm}^{-1}`.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from ..errors import GDFTError
from ..scf import _resolve_nthreads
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
        nthreads: int = 0,
    ) -> None:
        """Initialize periodic DFPT phonon solver on a built Cell."""
        self.cell = cell
        self.disp_bohr = float(disp_bohr)
        self.loto_dir = (float(loto_dir[0]), float(loto_dir[1]), float(loto_dir[2]))
        self.nthreads = _resolve_nthreads(nthreads)
        self.freqs_cm: np.ndarray | None = None
        self.dyn: np.ndarray | None = None
        self.z_born: np.ndarray | None = None
        self.eps_inf: np.ndarray | None = None
        self.loto_freqs_cm: np.ndarray | None = None

    def kernel(self, qpts_frac: Any, masses_amu: Any) -> np.ndarray:
        r"""Evaluate dynamical matrices and phonon frequencies (:math:`\mathrm{cm}^{-1}`) at fractional q-points."""
        lib = ffi.LIB_GDFT
        if lib is None or not hasattr(lib, "gdft_pbc_dfpt_run"):
            raise GDFTError("libgdft does not export gdft_pbc_dfpt_run", code=ffi.GDFT_ERR_RUNTIME)
        q_arr = np.ascontiguousarray(qpts_frac, dtype=np.float64).reshape(-1, 3)
        m_arr = np.ascontiguousarray(masses_amu, dtype=np.float64).reshape(-1)
        nq = int(q_arr.shape[0])
        dof = 3 * int(m_arr.shape[0])

        job, _in_job, fn_handle = _init_pbc_c_job(self.cell, nthreads=self.nthreads)
        lib = require_lib_gdft()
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
            lib.gdft_func_close(fn_handle)
        assert self.freqs_cm is not None
        return self.freqs_cm

    def run(self, qpts_frac: Any, masses_amu: Any) -> DFPT:
        """Run periodic DFPT phonons and return self."""
        self.kernel(qpts_frac, masses_amu)
        return self

    @staticmethod
    def high_symmetry_path(
        labels: tuple[str, ...] = ("G", "X", "L"),
        n_per_seg: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
        """Generate a 3D Brillouin-zone fractional q-path along high-symmetry labels."""
        return bz_path_3d(labels=labels, n_per_seg=n_per_seg)

    def interpolate_ifc(
        self,
        qpts_coarse: Any,
        fc_coarse: Any,
        grid_shape: tuple[int, int, int],
        masses_amu: Any,
        qpts_eval: Any,
        *,
        tau_ifc: float = 1.0e-9,
        enforce_asr: bool = True,
        z_born: Any | None = None,
        eps_inf: Any | None = None,
    ) -> np.ndarray:
        r"""Interpolate phonon frequencies (:math:`\mathrm{cm}^{-1}`) along arbitrary 3D q-points via C11 Wigner-Seitz IFCs."""
        lib = ffi.LIB_GDFT
        if lib is None or not hasattr(lib, "gdft_pbc_ifc_build"):
            raise GDFTError("libgdft does not export gdft_pbc_ifc_build", code=ffi.GDFT_ERR_RUNTIME)
        q_c = np.ascontiguousarray(qpts_coarse, dtype=np.float64).reshape(-1, 3)
        q_e = np.ascontiguousarray(qpts_eval, dtype=np.float64).reshape(-1, 3)
        m_arr = np.ascontiguousarray(masses_amu, dtype=np.float64).reshape(-1)
        nat = int(m_arr.shape[0])
        dof = 3 * nat
        nq_c = int(q_c.shape[0])
        nq_e = int(q_e.shape[0])
        fc_arr = np.asarray(fc_coarse, dtype=np.complex128).reshape(nq_c, dof, dof)
        fc_re = np.ascontiguousarray(fc_arr.real, dtype=np.float64)
        fc_im = np.ascontiguousarray(fc_arr.imag, dtype=np.float64)

        job, _in_job, fn_handle = _init_pbc_c_job(self.cell, nthreads=self.nthreads)
        lib = require_lib_gdft()
        try:
            coarse = ffi.gdft_pbc_dfpt_coarse()
            coarse.natm_uc = nat
            coarse.nq1, coarse.nq2, coarse.nq3 = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
            coarse.n_q_coarse = nq_c
            tv_arr = np.zeros((3, 3), dtype=np.float64)
            lat = np.asarray(self.cell.lattice_vectors(), dtype=np.float64).reshape(-1, 3)
            tv_arr[: lat.shape[0], :] = lat
            for idx in range(9):
                coarse.tv[idx] = float(tv_arr.ravel()[idx])
            xyz_arr = np.ascontiguousarray(self.cell.atom_coords(unit="Bohr"), dtype=np.float64).reshape(-1)
            coarse.mass_amu = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            coarse.xyz_uc = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            coarse.q_coarse = q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            coarse.dyn_re = fc_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            coarse.dyn_im = fc_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            z_buf = None
            if z_born is not None:
                z_buf = np.ascontiguousarray(z_born, dtype=np.float64).reshape(nat, 9)
                coarse.z_born = z_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if eps_inf is not None:
                eps_arr = np.ascontiguousarray(eps_inf, dtype=np.float64).reshape(9)
                for idx in range(9):
                    coarse.eps_inf[idx] = float(eps_arr[idx])
            else:
                coarse.eps_inf[0] = coarse.eps_inf[4] = coarse.eps_inf[8] = 1.0

            ifc = ffi.gdft_pbc_ifc()
            rc = lib.gdft_pbc_ifc_build(
                ctypes.byref(coarse), float(tau_ifc), 1 if enforce_asr else 0, ctypes.byref(ifc)
            )
            if rc != 0:
                raise GDFTError(f"gdft_pbc_ifc_build failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            try:
                out_w = np.zeros((nq_e, dof), dtype=np.float64)
                rc2 = lib.gdft_pbc_ifc_eval_batch(
                    job.bl,
                    ctypes.byref(ifc),
                    q_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    nq_e,
                    self.nthreads,
                    out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                if rc2 != 0:
                    raise GDFTError(f"gdft_pbc_ifc_eval_batch failed with status {rc2}", code=ffi.GDFT_ERR_RUNTIME)
                return out_w
            finally:
                lib.gdft_pbc_ifc_free(ctypes.byref(ifc))
        finally:
            lib.gdft_func_close(fn_handle)


_BZ_HIGH_SYM_3D: dict[str, tuple[float, float, float]] = {
    "G": (0.0, 0.0, 0.0),
    "X": (0.5, 0.0, 0.0),
    "Y": (0.0, 0.5, 0.0),
    "Z": (0.0, 0.0, 0.5),
    "M": (0.5, 0.5, 0.0),
    "L": (0.5, 0.5, 0.5),
    "R": (0.5, 0.5, 0.5),
    "K": (0.375, 0.375, 0.75),
    "W": (0.5, 0.25, 0.75),
}


def bz_path_3d(
    labels: tuple[str, ...] = ("G", "X", "L"),
    n_per_seg: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
    """Build a piecewise-linear 3D Brillouin-zone fractional q-point path (e.g. G -> X -> L)."""
    if len(labels) < 2:
        raise ValueError("bz_path_3d requires at least two high-symmetry labels")
    pts: list[np.ndarray] = []
    dists: list[float] = [0.0]
    ticks: list[float] = [0.0]
    for seg in range(len(labels) - 1):
        a = np.asarray(_BZ_HIGH_SYM_3D[labels[seg]], dtype=np.float64)
        b = np.asarray(_BZ_HIGH_SYM_3D[labels[seg + 1]], dtype=np.float64)
        n_s = max(1, int(n_per_seg))
        for k in range(n_s if seg < len(labels) - 2 else n_s + 1):
            t = float(k) / float(n_s)
            p = (1.0 - t) * a + t * b
            if pts:
                dists.append(dists[-1] + float(np.linalg.norm(p - pts[-1])))
            pts.append(p)
        ticks.append(dists[-1] if seg == len(labels) - 2 else dists[-1] + float(np.linalg.norm(b - pts[-1])))
    return np.asarray(pts, dtype=np.float64), np.asarray(dists, dtype=np.float64), ticks, list(labels)


__all__ = ["DFPT", "bz_path_3d"]
