"""Python FFI and IO-free programmatic interface for libgdft and libgdft_g16."""

from __future__ import annotations

import ctypes

import numpy as np

from . import _ffi as ffi

BOHR_PER_ANG = 1.8897261246
_Z_MAP = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Br": 35,
    "I": 53,
}


def run_raw(
    symbols: list[str] | list[int],
    xyz_ang: np.ndarray | list[list[float]],
    *,
    func: int = ffi.GJF_B3LYP,
    basis: str = "def2svp",
    work: int = ffi.GJF_SP,
    charge: int = 0,
    mult: int = 1,
    nthreads: int = 4,
    nosymm: bool = False,
) -> dict:
    """Run an IO-free, log-free G16 calculation directly from raw arrays."""
    if ffi.LIB_G16 is None:
        raise RuntimeError("libgdft_g16 shared library not found in build/")
    z = [_Z_MAP[s] if isinstance(s, str) else int(s) for s in symbols]
    natm = len(z)
    arr = np.asarray(xyz_ang, dtype=np.float64).reshape(natm, 3) * BOHR_PER_ANG
    job = ffi.gjf_job()
    job.natm = natm
    job.charge = charge
    job.mult = mult
    job.func = func
    job.basis = basis.encode()
    job.label = basis.encode()
    job.work = work
    job.nosymm = 1 if nosymm else 0
    job.unres = 1 if mult > 1 else 0
    for i, zi in enumerate(z):
        job.z[i] = zi
        job.xyz[3 * i + 0] = float(arr[i, 0])
        job.xyz[3 * i + 1] = float(arr[i, 1])
        job.xyz[3 * i + 2] = float(arr[i, 2])
    res = ffi.gdft_res()
    out_xyz = (ctypes.c_double * (3 * natm))()
    err = ctypes.create_string_buffer(512)
    rc = ffi.LIB_G16.g16_step_raw(ctypes.byref(job), nthreads, ctypes.byref(res), out_xyz, err, 512)
    try:
        if rc != 0:
            raise RuntimeError(f"g16_step_raw failed (rc={rc}): {err.value.decode()}")
        grad = np.ctypeslib.as_array(res.grad, shape=(natm, 3)).copy() if res.grad else None
        xyz_out_ang = np.ctypeslib.as_array(out_xyz).reshape(natm, 3).copy() / BOHR_PER_ANG
        return {
            "energy": float(res.energy),
            "grad": grad,
            "xyz_ang": xyz_out_ang,
            "iters": int(res.iters),
            "steps": int(res.steps),
            "converged": bool(res.converged),
            "scf_unconv": bool(res.scf_unconv),
        }
    finally:
        ffi.LIB_G16.g16_res_free(ctypes.byref(res))


def eval_gjf_mem(gjf_text: str) -> str:
    """Evaluate a GJF string in memory and return the log text."""
    out_buf = ctypes.c_char_p()
    out_len = ctypes.c_size_t()
    rc = ffi.LIB_G16.g16_eval_mem(gjf_text.encode(), ctypes.byref(out_buf), ctypes.byref(out_len))
    try:
        log = ctypes.string_at(out_buf, out_len.value).decode() if out_buf else ""
        if rc != 0:
            raise RuntimeError(f"g16_eval_mem failed (rc={rc}):\n{log[-500:]}")
        return log
    finally:
        if out_buf:
            ctypes.CDLL(None).free(out_buf)


__all__ = ["eval_gjf_mem", "ffi", "run_raw"]
