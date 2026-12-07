"""Scalar-relativistic X2C and DKH2 Hamiltonians mirroring pyscf.x2c (C11 gdft_x2c_ham / gdft_dkh2_ham)."""

from __future__ import annotations

import ctypes
import json
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import eval_intor, get_blas_ptr
from .errors import GDFTValidationError
from .gto import Mole

LIGHT_SPEED_AU = 137.035999084


def _bind_rel_fn(name: str) -> Any:
    lib = require_lib_gdft()
    fn = getattr(lib, name)
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
    ]
    return fn


def get_hcore(
    mol: Mole,
    *,
    method: str = "x2c",
    light_speed: float = LIGHT_SPEED_AU,
    tol: float = 1e-12,
) -> np.ndarray:
    """Build scalar-relativistic X2C or DKH2 1-electron core Hamiltonian via compiled C11 kernels."""
    if not isinstance(mol, Mole):
        raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
    mol._ensure_built()
    ovlp = np.ascontiguousarray(eval_intor(mol, "int1e_ovlp"), dtype=np.float64)
    kin = np.ascontiguousarray(eval_intor(mol, "int1e_kin"), dtype=np.float64)
    nuc = np.ascontiguousarray(eval_intor(mol, "int1e_nuc"), dtype=np.float64)
    pnucp = np.ascontiguousarray(eval_intor(mol, "int1e_pnucp"), dtype=np.float64)
    nao = int(ovlp.shape[0])
    out = np.zeros((nao, nao), dtype=np.float64)
    bl = get_blas_ptr(mol)

    m = method.strip().lower()
    if m in ("x2c", "sfx2c", "sfx2c1e"):
        fn = _bind_rel_fn("gdft_x2c_ham")
    elif m == "dkh2":
        fn = _bind_rel_fn("gdft_dkh2_ham")
    else:
        raise GDFTValidationError(
            f"unsupported relativistic method '{method}'", code=ffi.GDFT_ERR_PARAM, field="method"
        )

    fn(
        bl,
        ovlp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nuc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pnucp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nao,
        float(light_speed),
        float(tol),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        0,
    )
    return out


class X2C:
    """Spin-free X2C1e Hamiltonian helper mirroring pyscf.x2c.x2c.X2C, with explicit DLU-X2C opt-in."""

    def __init__(self, mol: Mole, *, light_speed: float = LIGHT_SPEED_AU, dlu: bool = False) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.light_speed = float(light_speed)
        self.with_dlu = bool(dlu)

    def DLU(self, enabled: bool = True) -> X2C:
        """Enable or disable explicit Diagonal Local Approximation to the Unitary decoupling (DLU-X2C)."""
        return X2C(self.mol, light_speed=self.light_speed, dlu=bool(enabled))

    dlu = DLU

    def __repr__(self) -> str:
        mode = "DLU-X2C" if self.with_dlu else "X2C"
        return f"<gdft.x2c.{mode} natm={self.mol.natm} basis='{self.mol.basis}'>"

    def get_hcore(self, mol: Mole | None = None) -> np.ndarray:
        return get_hcore(mol or self.mol, method="x2c", light_speed=self.light_speed)

    def to_dict(self) -> dict[str, Any]:
        return {"class": "X2C", "mol": self.mol.to_dict(), "light_speed": self.light_speed, "dlu": self.with_dlu}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


def sfx2c1e(mf: Any, *, dlu: bool = False) -> Any:
    """Enable spin-free one-electron X2C scalar relativity on a mean-field object (dlu=True selects DLU-X2C)."""
    if hasattr(mf, "x2c"):
        out = mf.x2c()
        out.with_dlu = bool(dlu)
        return out
    raise GDFTValidationError(
        f"object of type {type(mf).__name__} does not support sfx2c1e",
        code=ffi.GDFT_ERR_PARAM,
        field="mf",
    )


def dlu_sfx2c1e(mf: Any) -> Any:
    """Enable explicit Diagonal Local Approximation spin-free X2C1e (DLU-X2C) on a mean-field object."""
    return sfx2c1e(mf, dlu=True)


sfx2c = sfx2c1e


def dkh2(mf: Any) -> Any:
    """Enable spin-free DKH2 scalar relativity on a mean-field object."""
    if hasattr(mf, "dkh2"):
        return mf.dkh2()
    raise GDFTValidationError(
        f"object of type {type(mf).__name__} does not support dkh2",
        code=ffi.GDFT_ERR_PARAM,
        field="mf",
    )


class _X2CNamespace:
    """Submodule-compatible namespace mirroring pyscf.x2c.x2c."""

    X2C = X2C
    SpinFreeX2CHelper = X2C
    get_hcore = staticmethod(get_hcore)
    sfx2c1e = staticmethod(sfx2c1e)
    dlu_sfx2c1e = staticmethod(dlu_sfx2c1e)
    sfx2c = staticmethod(sfx2c)
    dkh2 = staticmethod(dkh2)


x2c = _X2CNamespace()

__all__ = ["LIGHT_SPEED_AU", "X2C", "dkh2", "dlu_sfx2c1e", "get_hcore", "sfx2c", "sfx2c1e", "x2c"]
