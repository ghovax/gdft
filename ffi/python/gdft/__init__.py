"""libgdft Python API: PySCF-compatible interface, Shimazaki dielectric/DDH and fragment kernels, MolSSI QCSchema, G16, and ASE."""

from __future__ import annotations

from . import _ffi as ffi
from . import (
    ase,
    cc,
    dft,
    diel,
    errors,
    g16,
    geomopt,
    grad,
    gto,
    hessian,
    lo,
    mcscf,
    mp,
    pgauss,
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
    "diel",
    "errors",
    "ffi",
    "g16",
    "geomopt",
    "grad",
    "gto",
    "hessian",
    "lo",
    "mcscf",
    "mp",
    "pgauss",
    "prop",
    "qcschema",
    "scf",
    "semiempirical",
    "solvent",
    "tdscf",
    "tools",
]
