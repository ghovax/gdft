r"""Orbital localization (Foster-Boys) backed by compiled C11 gdft_boys_localize, mirroring pyscf.lo.

All orbital localization matrices and spreads are returned in atomic units (bohr, :math:`\mathrm{bohr}^2`).
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import build_df_factors, eval_intor, get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole


class Boys:
    """Foster-Boys orbital localization mirroring pyscf.lo.Boys."""

    def __init__(
        self,
        mol: Mole,
        mo_coeff: np.ndarray | None = None,
        *,
        max_cycle: int = 1000,
        conv_tol: float = 1e-6,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.mo_coeff: np.ndarray | None = np.asarray(mo_coeff, dtype=np.float64) if mo_coeff is not None else None
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.u: np.ndarray | None = None
        self.spread: float = 0.0
        self.iters: int = 0
        self.converged: bool = False

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.Boys norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize orbitals via C11 gdft_boys_localize and return localized MO coefficients (nao, norb)."""
        c_in = np.asarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in is None or c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be a 2D array of shape (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        nao, norb = c_in.shape
        c_in = np.ascontiguousarray(c_in, dtype=np.float64)
        dip_ao = np.ascontiguousarray(eval_intor(self.mol, "int1e_r"), dtype=np.float64)
        if dip_ao.shape != (3, nao, nao):
            raise GDFTValidationError(
                f"mo_coeff nao={nao} does not match mol.nao={dip_ao.shape[1]}",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )

        lmo_out = np.zeros((nao, norb), dtype=np.float64)
        u_out = np.zeros((norb, norb), dtype=np.float64)
        spread_out = ctypes.c_double(0.0)
        iters_out = ctypes.c_int(0)
        bl = get_blas_ptr(self.mol)

        rc = require_lib_gdft().gdft_boys_localize(
            bl,
            nao,
            norb,
            c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dip_ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.max_cycle,
            self.conv_tol,
            lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(spread_out),
            ctypes.byref(iters_out),
        )
        if rc < 0:
            raise GDFTError(f"gdft_boys_localize failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)

        self.mo_coeff = lmo_out
        self.u = u_out
        self.spread = float(spread_out.value)
        self.iters = int(iters_out.value)
        self.converged = rc == 0
        return lmo_out

    def run(self, mo_coeff: np.ndarray | None = None) -> Boys:
        """Execute ``kernel(mo_coeff)`` and return ``self`` for method chaining."""
        self.kernel(mo_coeff=mo_coeff)
        return self


def _lo_orth_c11(
    mode: int,
    s: np.ndarray | None,
    c: np.ndarray | None,
    tol: float,
    adjust_phase: bool = False,
) -> np.ndarray:
    lib = require_lib_gdft()
    s_c = np.ascontiguousarray(s, dtype=np.float64) if s is not None else None
    c_c = np.ascontiguousarray(c, dtype=np.float64) if c is not None else None
    if mode == ffi.GDFT_LO_VEC_LOWDIN:
        assert c_c is not None
        nrow, ncol = int(c_c.shape[0]), int(c_c.shape[1])
    else:
        assert s_c is not None
        nrow, ncol = int(s_c.shape[0]), int(s_c.shape[1])
    out = np.zeros((nrow, ncol), dtype=np.float64)
    out_ncol = ctypes.c_int64(ncol)
    rc = int(
        lib.gdft_lo_orth(
            None,
            mode,
            nrow,
            ncol,
            s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if s_c is not None else None,
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if c_c is not None else None,
            float(tol),
            int(bool(adjust_phase)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(out_ncol),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_lo_orth failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    nkeep = int(out_ncol.value)
    if nkeep == ncol:
        return out
    return np.ascontiguousarray(out.ravel()[: nrow * nkeep].reshape(nrow, nkeep), dtype=np.float64)


def lowdin(s: np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """Symmetric Löwdin orthogonalization :math:`S^{-1/2}` mirroring pyscf.lo.orth.lowdin."""
    return _lo_orth_c11(ffi.GDFT_LO_LOWDIN, s, None, tol, adjust_phase=False)


def vec_lowdin(c: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
    """Löwdin-orthogonalize columns of c under metric s (or identity)."""
    return _lo_orth_c11(ffi.GDFT_LO_VEC_LOWDIN, s, c, 1e-14, adjust_phase=False)


def schmidt(s: np.ndarray) -> np.ndarray:
    """Gram-Schmidt (Cholesky :math:`L^{-T}`) orthogonalization mirroring pyscf.lo.orth.schmidt."""
    return _lo_orth_c11(ffi.GDFT_LO_SCHMIDT, s, None, 0.0, adjust_phase=False)


def canonical(s: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    r"""Canonical orthogonalization :math:`X = U s^{-1/2}` dropping eigenvalues below ``tol``."""
    return _lo_orth_c11(ffi.GDFT_LO_CANONICAL, s, None, tol, adjust_phase=False)


def cholesky_mos(mo_coeff: np.ndarray) -> np.ndarray:
    r"""Localize orbitals via C11 pivoted Cholesky factorization of :math:`D = C C^\dagger` (mirrors ``pyscf.lo.cholesky_mos``)."""
    c = np.ascontiguousarray(mo_coeff, dtype=np.float64)
    if c.ndim != 2:
        raise GDFTValidationError("mo_coeff must be a 2D array (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo_coeff")
    nao, nmo = int(c.shape[0]), int(c.shape[1])
    lmo_out = np.zeros((nao, nmo), dtype=np.float64)
    rc = int(
        require_lib_gdft().gdft_lo_chol_mos(
            None,
            nao,
            nmo,
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_lo_chol_mos failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return lmo_out


def orth_ao(
    mf_or_mol: Any,
    method: str = "meta_lowdin",
    pre_orth_ao: Any = "ANO",
    s: np.ndarray | None = None,
    adjust_phase: bool = True,
    tol: float = 1e-7,
) -> np.ndarray:
    """Construct orthogonalized AO basis transformation matrix mirroring ``pyscf.lo.orth_ao``."""
    del pre_orth_ao
    mol = mf_or_mol if isinstance(mf_or_mol, Mole) else getattr(mf_or_mol, "mol", None)
    if not isinstance(mol, Mole):
        raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
    mol._ensure_built()
    ovlp = np.asarray(s, dtype=np.float64) if s is not None else eval_intor(mol, "int1e_ovlp")
    m = method.strip().lower()
    if m in ("lowdin", "meta_lowdin", "meta-lowdin", "nao"):
        return _lo_orth_c11(ffi.GDFT_LO_LOWDIN, ovlp, None, 1e-14, adjust_phase=adjust_phase)
    if m == "schmidt":
        return _lo_orth_c11(ffi.GDFT_LO_SCHMIDT, ovlp, None, 0.0, adjust_phase=adjust_phase)
    if m in ("canonical", "canon"):
        return _lo_orth_c11(ffi.GDFT_LO_CANONICAL, ovlp, None, tol, adjust_phase=adjust_phase)
    raise GDFTValidationError(
        f"unsupported orth_ao method '{method}'",
        code=ffi.GDFT_ERR_PARAM,
        field="method",
    )


orth = SimpleNamespace(
    orth_ao=orth_ao,
    lowdin=lowdin,
    vec_lowdin=vec_lowdin,
    schmidt=schmidt,
    canonical=canonical,
    pre_orth_ao=orth_ao,
)
cholesky = SimpleNamespace(cholesky_mos=cholesky_mos)


class PipekMezey:
    """Pipek-Mezey orbital localization mirroring pyscf.lo.PipekMezey (compiled C11 gdft_pm_localize)."""

    def __init__(
        self,
        mol: Mole,
        mo_coeff: np.ndarray | None = None,
        *,
        max_cycle: int = 200,
        conv_tol: float = 1e-6,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.mo_coeff: np.ndarray | None = np.asarray(mo_coeff, dtype=np.float64) if mo_coeff is not None else None
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.u: np.ndarray | None = None
        self.spread: float = 0.0
        self.converged: bool = False
        self.iters: int = 0

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.PipekMezey norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize ``mo_coeff`` via C11 gdft_pm_localize and return localized MO coefficients."""
        c_in = np.ascontiguousarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be 2D (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        nao, norb = int(c_in.shape[0]), int(c_in.shape[1])
        ovlp = np.ascontiguousarray(eval_intor(self.mol, "int1e_ovlp"), dtype=np.float64)
        slices = self.mol.aoslice_by_atom()
        counts = np.asarray(slices[:, 3] - slices[:, 2], dtype=np.int64)
        ao_atm = np.ascontiguousarray(np.repeat(np.arange(self.mol.natm, dtype=np.int64), counts), dtype=np.int64)
        lmo_out = np.zeros((nao, norb), dtype=np.float64)
        u_out = np.zeros((norb, norb), dtype=np.float64)
        spread_out = ctypes.c_double(0.0)
        iters_out = ctypes.c_int(0)
        bl = get_blas_ptr(self.mol)
        rc = int(
            require_lib_gdft().gdft_pm_localize(
                bl,
                nao,
                norb,
                int(self.mol.natm),
                ao_atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ovlp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.max_cycle,
                self.conv_tol,
                lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(spread_out),
                ctypes.byref(iters_out),
            )
        )
        if rc < 0:
            raise GDFTError(f"gdft_pm_localize failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        self.mo_coeff = lmo_out
        self.u = u_out
        self.spread = float(spread_out.value)
        self.iters = int(iters_out.value)
        self.converged = rc == 0
        return lmo_out

    def run(self, mo_coeff: np.ndarray | None = None) -> PipekMezey:
        """Execute ``kernel(mo_coeff)`` and return ``self`` for method chaining."""
        self.kernel(mo_coeff=mo_coeff)
        return self


PM = PipekMezey


class ER:
    """Edmiston-Ruedenberg orbital localization mirroring pyscf.lo.ER (compiled C11 gdft_er_localize)."""

    def __init__(
        self,
        mol: Mole,
        mo_coeff: np.ndarray | None = None,
        *,
        max_cycle: int = 200,
        conv_tol: float = 1e-6,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.mo_coeff: np.ndarray | None = np.asarray(mo_coeff, dtype=np.float64) if mo_coeff is not None else None
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.u: np.ndarray | None = None
        self.spread: float = 0.0
        self.converged: bool = False
        self.iters: int = 0

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.ER norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize ``mo_coeff`` via C11 gdft_er_localize and return localized MOs."""
        c_in = np.ascontiguousarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be 2D (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        nao, norb = int(c_in.shape[0]), int(c_in.shape[1])
        facs = np.ascontiguousarray(build_df_factors(self.mol), dtype=np.float64)
        nfit = int(facs.shape[0])
        lmo_out = np.zeros((nao, norb), dtype=np.float64)
        u_out = np.zeros((norb, norb), dtype=np.float64)
        spread_out = ctypes.c_double(0.0)
        iters_out = ctypes.c_int(0)
        bl = get_blas_ptr(self.mol)
        rc = int(
            require_lib_gdft().gdft_er_localize(
                bl,
                nao,
                norb,
                nfit,
                c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                facs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.max_cycle,
                self.conv_tol,
                lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(spread_out),
                ctypes.byref(iters_out),
            )
        )
        if rc < 0:
            raise GDFTError(f"gdft_er_localize failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        self.mo_coeff = lmo_out
        self.u = u_out
        self.spread = float(spread_out.value)
        self.iters = int(iters_out.value)
        self.converged = rc == 0
        return lmo_out

    def run(self, mo_coeff: np.ndarray | None = None) -> ER:
        """Execute ``kernel(mo_coeff)`` and return ``self`` for method chaining."""
        self.kernel(mo_coeff=mo_coeff)
        return self


class IBO:
    """Intrinsic Bond Orbital / Pipek-Mezey localization backed by C11 gdft_ibo_localize, mirroring pyscf.lo.IBO."""

    def __init__(
        self,
        mol: Mole,
        mo_coeff: np.ndarray | None = None,
        *,
        max_cycle: int = 200,
        conv_tol: float = 1e-6,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.mo_coeff: np.ndarray | None = np.asarray(mo_coeff, dtype=np.float64) if mo_coeff is not None else None
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.u: np.ndarray | None = None
        self.spread: float = 0.0
        self.iters: int = 0
        self.converged: bool = False

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.IBO norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize orbitals via C11 gdft_ibo_localize and return localized MO coefficients (nao, norb)."""
        c_in = np.asarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be a 2D array of shape (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        nao, norb = c_in.shape
        c_in = np.ascontiguousarray(c_in, dtype=np.float64)
        ovlp = np.ascontiguousarray(eval_intor(self.mol, "int1e_ovlp"), dtype=np.float64)
        if ovlp.shape != (nao, nao):
            raise GDFTValidationError(
                f"mo_coeff nao={nao} does not match mol.nao={ovlp.shape[0]}",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        slices = self.mol.aoslice_by_atom()
        counts = np.asarray(slices[:, 3] - slices[:, 2], dtype=np.int64)
        ao_atm = np.ascontiguousarray(np.repeat(np.arange(self.mol.natm, dtype=np.int64), counts), dtype=np.int64)

        lmo_out = np.zeros((nao, norb), dtype=np.float64)
        u_out = np.zeros((norb, norb), dtype=np.float64)
        spread_out = ctypes.c_double(0.0)
        iters_out = ctypes.c_int(0)
        bl = get_blas_ptr(self.mol)

        rc = require_lib_gdft().gdft_ibo_localize(
            bl,
            nao,
            norb,
            int(self.mol.natm),
            ao_atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ovlp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.max_cycle,
            self.conv_tol,
            lmo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(spread_out),
            ctypes.byref(iters_out),
        )
        if rc < 0:
            raise GDFTError(f"gdft_ibo_localize failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)

        self.mo_coeff = lmo_out
        self.u = u_out
        self.spread = float(spread_out.value)
        self.iters = int(iters_out.value)
        self.converged = rc == 0
        return lmo_out

    def run(self, mo_coeff: np.ndarray | None = None) -> IBO:
        """Execute ``kernel(mo_coeff)`` and return ``self`` for method chaining."""
        self.kernel(mo_coeff=mo_coeff)
        return self


def _ibo_localize(
    mol: Mole,
    orbocc: np.ndarray,
    *,
    max_cycle: int = 200,
    conv_tol: float = 1e-6,
) -> np.ndarray:
    """Functional PySCF-style entry point mirroring pyscf.lo.ibo.ibo(mol, orbocc)."""
    return IBO(mol, orbocc, max_cycle=max_cycle, conv_tol=conv_tol).kernel()


ibo = SimpleNamespace(ibo=_ibo_localize, IBO=IBO)
boys = SimpleNamespace(Boys=Boys)
pm = SimpleNamespace(PM=PipekMezey, PipekMezey=PipekMezey)
pipek = SimpleNamespace(PM=PipekMezey, Pipek=PipekMezey, PipekMezey=PipekMezey)
edmiston = SimpleNamespace(ER=ER)

__all__ = [
    "ER",
    "IBO",
    "PM",
    "Boys",
    "PipekMezey",
    "boys",
    "canonical",
    "cholesky",
    "cholesky_mos",
    "edmiston",
    "ibo",
    "lowdin",
    "orth",
    "orth_ao",
    "pipek",
    "pm",
    "schmidt",
    "vec_lowdin",
]
