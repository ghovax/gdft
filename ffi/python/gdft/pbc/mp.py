"""Periodic MP2 and k-point DF-MP2 (MP2, KMP2) backed by C11 gdft_pbc_posthf_run, mirroring pyscf.pbc.mp."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import c_str, require_lib_g16, require_lib_gdft
from ..errors import GDFTError, GDFTValidationError
from ..scf import _SCFBase
from .gto import Cell


def _get_pbc_posthf_fn() -> Any:
    return require_lib_gdft().gdft_pbc_posthf_run


def _infer_nk_tuple(
    mf: _SCFBase, nk: tuple[int, int, int] | list[int] | None, *, gamma_only: bool
) -> tuple[int, int, int]:
    if nk is not None:
        vals = [max(1, int(x)) for x in nk]
        while len(vals) < 3:
            vals.append(1)
        return (vals[0], vals[1], vals[2])
    if gamma_only:
        return (1, 1, 1)
    kpts = getattr(mf, "kpts", None)
    if kpts is not None:
        arr = np.asarray(kpts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            return (int(arr.shape[0]), 1, 1)
    cell = getattr(mf, "cell", mf.mol)
    pbc_nk = int(getattr(cell, "pbc_nk", 1))
    return (max(1, pbc_nk), 1, 1)


def _init_pbc_c_job(cell: Cell, *, nthreads: int = 0) -> tuple[ffi.gdft_job, Any, Any]:
    cell._ensure_built()
    lib16 = require_lib_g16()
    bkey = lib16.gjf_basis_key(c_str(cell.basis))
    if not bkey:
        raise GDFTValidationError(f"unknown basis set '{cell.basis}'", code=ffi.GDFT_ERR_BASIS, field="basis")

    in_job = ffi.gjf_job()
    in_job.func = 0  # GJF_HF
    in_job.basis = bkey
    in_job.label = bkey
    z_arr = np.ascontiguousarray(cell._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(cell._xyz_bohr, dtype=np.float64).reshape(-1)
    probe_z: list[int] = []
    for z_val in z_arr:
        zi = int(z_val)
        if zi not in probe_z:
            probe_z.append(zi)
    probe_nelec = sum(probe_z)
    probe_z_arr = np.ascontiguousarray(probe_z, dtype=np.int32)
    probe_xyz_arr = np.zeros(3 * len(probe_z), dtype=np.float64)
    for idx in range(len(probe_z)):
        probe_xyz_arr[3 * idx] = 2.0 * float(idx)

    in_job.charge = 0
    in_job.mult = 1 if (probe_nelec % 2 == 0) else 2
    in_job.unres = 1 if in_job.mult != 1 else 0
    in_job.cartd = 1 if cell.cart else 0
    in_job.natm = len(probe_z)
    ctypes.memmove(in_job.z, probe_z_arr.ctypes.data, probe_z_arr.nbytes)
    ctypes.memmove(in_job.xyz, probe_xyz_arr.ctypes.data, probe_xyz_arr.nbytes)

    if isinstance(cell, Cell) and cell._n_tv > 0:
        in_job.n_tv = int(cell._n_tv)
        in_job.pbc_nk = int(max(1, cell.pbc_nk))
        flat_tv = np.ascontiguousarray(cell._a_bohr, dtype=np.float64).reshape(-1)
        for idx in range(min(len(flat_tv), 9)):
            in_job.tv[idx] = float(flat_tv[idx])

    fn_handle = lib16.g16_func_open(0)
    if not fn_handle:
        raise GDFTError("g16_func_open(HF) failed", code=ffi.GDFT_ERR_RUNTIME)

    job = ffi.gdft_job()
    err_buf = ctypes.create_string_buffer(512)
    nth = int(nthreads) if nthreads > 0 else 4
    rc = lib16.g16_job_init(ctypes.byref(job), ctypes.byref(in_job), fn_handle, nth, err_buf, 512)
    if rc != 0:
        lib16.g16_func_close(fn_handle)
        msg = err_buf.value.decode("utf-8", errors="replace") or "g16_job_init failed"
        raise GDFTValidationError(msg, code=ffi.GDFT_ERR_BASIS, field="basis")

    job.natm = int(cell.natm)
    job.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    job.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    job.charge = int(cell.charge)
    job.smult = int(cell.spin) + 1
    job.unres = 1 if cell.spin != 0 else 0
    return job, (in_job, z_arr, xyz_arr, probe_z_arr, probe_xyz_arr), fn_handle


class MP2:
    """Gamma-point periodic DF-MP2 solver backed by C11 gdft_pbc_posthf_run, mirroring pyscf.pbc.mp.MP2."""

    _gamma_only: bool = True

    def __init__(
        self,
        mf: _SCFBase,
        frozen: int | list[int] | None = 0,
        *,
        nk: tuple[int, int, int] | list[int] | None = None,
        n_omega: int = 16,
    ) -> None:
        self._scf = mf
        self.cell = getattr(mf, "cell", mf.mol)
        self.mol = self.cell
        self.frozen = (
            len(frozen) if isinstance(frozen, (list, tuple, np.ndarray)) else (int(frozen) if frozen is not None else 0)
        )
        self.nk_mesh = _infer_nk_tuple(mf, nk, gamma_only=self._gamma_only)
        self.n_omega = int(n_omega)
        self.nk: int = 1
        self.e_hf: float = 0.0
        self.e_corr: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def __repr__(self) -> str:
        return f"<gdft.pbc.mp.{type(self).__name__} nk={self.nk_mesh} e_corr={self.e_corr:.8f} e_tot={self.e_tot:.8f}>"

    def kernel(self) -> tuple[float, None]:
        """Run C11 gdft_pbc_posthf_run (k-DF-MP2) and return (e_corr, None)."""
        self._scf.validate()
        job, _in_job, fn_handle = _init_pbc_c_job(self.cell, nthreads=self._scf.nthreads)
        lib16 = require_lib_g16()
        try:
            cfg = ffi.gdft_pbc_posthf_cfg()
            cfg.nk[0], cfg.nk[1], cfg.nk[2] = self.nk_mesh
            cfg.n_omega = self.n_omega
            cfg.do_mp2 = 1
            cfg.do_rpa = 0
            cfg.do_gw = 0
            res = ffi.gdft_pbc_posthf_res()
            rc = _get_pbc_posthf_fn()(ctypes.byref(job), ctypes.byref(cfg), ctypes.byref(res))
            if rc != 0:
                raise GDFTError(f"gdft_pbc_posthf_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            self.nk = int(res.nk)
            self.e_hf = float(res.e_hf)
            self.e_corr = float(res.e_kmp2)
            self.e_tot = self.e_hf + self.e_corr
            base_conv = bool(getattr(self._scf, "converged", True))
            self.converged = bool(
                rc == 0
                and base_conv
                and np.isfinite(self.e_hf)
                and np.isfinite(self.e_corr)
                and np.isfinite(self.e_tot)
            )
        finally:
            lib16.g16_func_close(fn_handle)
        return self.e_corr, None

    def run(self) -> MP2:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        """Return a callable scanner mapping a ``Cell`` or coordinates to total periodic MP2 energy in Hartree."""

        def _scanner(cell_or_geom: Cell | Any) -> float:
            c = cell_or_geom if isinstance(cell_or_geom, Cell) else self.cell.set_geom_(cell_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = c
            if hasattr(mf_clone, "cell"):
                mf_clone.cell = c
            mp_obj = type(self)(mf_clone, frozen=self.frozen, nk=self.nk_mesh, n_omega=self.n_omega)
            mp_obj.kernel()
            self.e_hf = mp_obj.e_hf
            self.e_corr = mp_obj.e_corr
            self.e_tot = mp_obj.e_tot
            self.converged = mp_obj.converged
            return mp_obj.e_tot

        return _scanner


class KMP2(MP2):
    """k-point sampled periodic DF-MP2 solver backed by C11 gdft_pbc_posthf_run, mirroring pyscf.pbc.mp.KMP2."""

    _gamma_only: bool = False


RMP2 = MP2
KRMP2 = KMP2

mp2 = SimpleNamespace(MP2=MP2, RMP2=RMP2)
kmp2 = SimpleNamespace(KMP2=KMP2, KRMP2=KRMP2)

__all__ = ["KMP2", "KRMP2", "MP2", "RMP2", "kmp2", "mp2"]
