"""Gaussian (.gjf) validated in-memory C API and Python interface."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from . import _ffi as ffi
from ._bridge import ANG_PER_BOHR, ELEMENTS, require_lib_g16
from .errors import check_rc
from .gto import Mole


@dataclass
class G16Job:
    """Validated metadata parsed from a Gaussian .gjf input."""

    natm: int
    charge: int
    mult: int
    func: int
    basis: str
    work: int
    unres: bool
    rohf: bool
    z: np.ndarray
    xyz_bohr: np.ndarray


@dataclass
class G16Result:
    """Result of an in-memory Gaussian .gjf execution."""

    job: G16Job
    log: str

    def __repr__(self) -> str:
        return f"<gdft.g16.G16Result natm={self.job.natm} basis={self.job.basis!r} log_bytes={len(self.log)}>"


def parse(gjf_text: str) -> G16Job:
    """Parse and strictly validate a Gaussian .gjf string in memory via C g16_parse_mem."""
    job = ffi.gjf_job()
    diag = ffi.gdft_diag()
    rc = require_lib_g16().g16_parse_mem(gjf_text.encode("utf-8"), ctypes.byref(job), ctypes.byref(diag))
    check_rc(rc, diag)
    natm = int(job.natm)
    z = np.array([int(job.z[i]) for i in range(natm)], dtype=np.int32)
    xyz = np.array([[float(job.xyz[3 * i + c]) for c in range(3)] for i in range(natm)], dtype=np.float64)
    basis_str = (
        job.label.decode("utf-8", errors="replace")
        if job.label
        else (job.basis.decode("utf-8", errors="replace") if job.basis else "")
    )
    return G16Job(
        natm=natm,
        charge=int(job.charge),
        mult=int(job.mult),
        func=int(job.func),
        basis=basis_str,
        work=int(job.work),
        unres=bool(job.unres),
        rohf=bool(job.rohf),
        z=z,
        xyz_bohr=xyz,
    )


def eval_mem(gjf_text: str) -> str:
    """Validate and execute a Gaussian .gjf string strictly in memory, returning the log text."""
    out_buf = ctypes.c_char_p()
    out_len = ctypes.c_size_t()
    diag = ffi.gdft_diag()
    rc = require_lib_g16().g16_run_gjf_mem(
        gjf_text.encode("utf-8"),
        ctypes.byref(out_buf),
        ctypes.byref(out_len),
        ctypes.byref(diag),
    )
    try:
        log = ctypes.string_at(out_buf, out_len.value).decode("utf-8", errors="replace") if out_buf else ""
        check_rc(rc, diag)
        return log
    finally:
        if out_buf:
            ctypes.CDLL(None).free(out_buf)


def run(gjf_text: str) -> G16Result:
    """Parse, validate, and execute a Gaussian .gjf string in memory."""
    parsed = parse(gjf_text)
    log = eval_mem(gjf_text)
    return G16Result(job=parsed, log=log)


def to_mol(gjf_text: str) -> Mole:
    """Convert a validated Gaussian .gjf input into a composable gdft.gto.Mole."""
    j = parse(gjf_text)
    atoms = [(ELEMENTS[int(j.z[i])], tuple(j.xyz_bohr[i] * ANG_PER_BOHR)) for i in range(j.natm)]
    return Mole(
        atom=atoms, basis=j.basis or "sto-3g", charge=j.charge, spin=max(0, j.mult - 1), unit="Angstrom"
    ).build()


__all__ = ["G16Job", "G16Result", "eval_mem", "parse", "run", "to_mol"]
