"""libgdft Python API: PySCF-compatible interface, Shimazaki/Lotus kernels, MolSSI QCSchema, G16, and ASE."""

from __future__ import annotations

from . import _ffi as ffi
from . import (
    ase,
    cc,
    dft,
    errors,
    g16,
    geomopt,
    grad,
    gto,
    hessian,
    lo,
    lotus,
    mcscf,
    mp,
    prop,
    qcschema,
    scf,
    semiempirical,
    solvent,
    tdscf,
    tools,
)
from .errors import GDFTConvergenceError, GDFTError, GDFTValidationError
from .gto import M, Mole

__all__ = [
    "GDFTConvergenceError",
    "GDFTError",
    "GDFTValidationError",
    "M",
    "Mole",
    "ase",
    "cc",
    "dft",
    "errors",
    "ffi",
    "g16",
    "geomopt",
    "grad",
    "gto",
    "hessian",
    "lo",
    "lotus",
    "mcscf",
    "mp",
    "prop",
    "qcschema",
    "scf",
    "semiempirical",
    "solvent",
    "tdscf",
    "tools",
]
