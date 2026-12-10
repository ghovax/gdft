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


def lowdin(s: np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """Symmetric Löwdin orthogonalization :math:`S^{-1/2}` mirroring pyscf.lo.orth.lowdin."""
    s_arr = np.asarray(s, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (s_arr + s_arr.T))
    inv_sqrt = np.where(evals > tol, 1.0 / np.sqrt(np.maximum(evals, tol)), 0.0)
    return (evecs * inv_sqrt) @ evecs.T


def vec_lowdin(c: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
    """Löwdin-orthogonalize columns of c under metric s (or identity)."""
    c_arr = np.asarray(c, dtype=np.float64)
    ovlp = c_arr.T @ c_arr if s is None else c_arr.T @ np.asarray(s, dtype=np.float64) @ c_arr
    return c_arr @ lowdin(ovlp)


def schmidt(s: np.ndarray) -> np.ndarray:
    """Gram-Schmidt (Cholesky :math:`L^{-T}`) orthogonalization mirroring pyscf.lo.orth.schmidt."""
    s_arr = np.asarray(s, dtype=np.float64)
    chol = np.linalg.cholesky(0.5 * (s_arr + s_arr.T))
    return np.linalg.inv(chol).T


def canonical(s: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    r"""Canonical orthogonalization :math:`X = U s^{-1/2}` dropping eigenvalues below ``tol``."""
    s_arr = np.asarray(s, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (s_arr + s_arr.T))
    keep = evals > float(tol)
    return np.ascontiguousarray(evecs[:, keep] / np.sqrt(evals[keep])[None, :], dtype=np.float64)


def cholesky_mos(mo_coeff: np.ndarray) -> np.ndarray:
    r"""Localize orbitals via pivoted Cholesky factorization of :math:`D = C C^\dagger` (mirrors ``pyscf.lo.cholesky_mos``)."""
    from scipy.linalg.lapack import dpstrf

    c = np.asarray(mo_coeff, dtype=np.float64)
    if c.ndim != 2:
        raise GDFTValidationError("mo_coeff must be a 2D array (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo_coeff")
    _nao, nmo = c.shape
    dens = np.asfortranarray(c @ c.T, dtype=np.float64)
    fac, piv, rank, info = dpstrf(dens, lower=1)
    if info < 0:
        raise GDFTError(f"dpstrf failed with info={info}", code=ffi.GDFT_ERR_RUNTIME)
    if int(rank) < nmo:
        raise GDFTError(f"rank {rank} lower than nmo {nmo}", code=ffi.GDFT_ERR_RUNTIME)
    low = np.tril(fac)[:, :nmo]
    inv_piv = np.argsort(piv - 1)
    return np.ascontiguousarray(low[inv_piv, :], dtype=np.float64)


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
        c_orth = lowdin(ovlp)
    elif m == "schmidt":
        c_orth = schmidt(ovlp)
    elif m in ("canonical", "canon"):
        c_orth = canonical(ovlp, tol=tol)
    else:
        raise GDFTValidationError(
            f"unsupported orth_ao method '{method}'",
            code=ffi.GDFT_ERR_PARAM,
            field="method",
        )
    if adjust_phase and c_orth.shape[0] == c_orth.shape[1]:
        diag = np.diag(c_orth)
        signs = np.where(diag < 0.0, -1.0, 1.0)
        c_orth = c_orth * signs[None, :]
    return np.ascontiguousarray(c_orth, dtype=np.float64)


orth = SimpleNamespace(
    orth_ao=orth_ao,
    lowdin=lowdin,
    vec_lowdin=vec_lowdin,
    schmidt=schmidt,
    canonical=canonical,
    pre_orth_ao=orth_ao,
)
cholesky = SimpleNamespace(cholesky_mos=cholesky_mos)


def _cayley_step(u: np.ndarray, g_skew: np.ndarray, step: float) -> np.ndarray:
    n = g_skew.shape[0]
    eye = np.eye(n, dtype=np.float64)
    a = 0.5 * step * g_skew
    rot = np.linalg.solve(eye - a, eye + a)
    return u @ rot


class PipekMezey:
    """Pipek-Mezey orbital localization mirroring pyscf.lo.PipekMezey (vectorized BLAS)."""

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
        self.converged: bool = False
        self.iters: int = 0

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.PipekMezey norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize ``mo_coeff`` by Pipek-Mezey population maximization and return localized MO coefficients."""
        c_in = np.asarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be 2D (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        norb = c_in.shape[1]
        ovlp = eval_intor(self.mol, "int1e_ovlp")
        sc = ovlp @ c_in
        slices = self.mol.aoslice_by_atom()
        # Atomic Mulliken overlap matrices Q_a[a, i, j] = 0.5 * (C_a^T (SC)_a + (SC)_a^T C_a)
        q_atoms = np.stack(
            [
                0.5
                * (
                    c_in[slices[a, 2] : slices[a, 3]].T @ sc[slices[a, 2] : slices[a, 3]]
                    + sc[slices[a, 2] : slices[a, 3]].T @ c_in[slices[a, 2] : slices[a, 3]]
                )
                for a in range(self.mol.natm)
            ],
            axis=0,
        )
        u = np.eye(norb, dtype=np.float64)
        q_cur = q_atoms.copy()
        obj_prev = float(np.sum(np.diagonal(q_cur, axis1=1, axis2=2) ** 2))
        self.converged = False
        for it in range(1, self.max_cycle + 1):
            diag = np.diagonal(q_cur, axis1=1, axis2=2)  # (natm, norb)
            # Gradient G_ij = 2 * sum_a Q_a[i,j] * (Q_a[j,j] - Q_a[i,i])
            grad = 2.0 * np.einsum("aij,aj->ij", q_cur, diag, optimize=True)
            g_skew = grad - grad.T
            gnorm = float(np.linalg.norm(g_skew))
            if gnorm < self.conv_tol:
                self.converged = True
                self.iters = it
                break
            step = min(0.5, 1.0 / (gnorm + 1.0))
            u_new = _cayley_step(u, g_skew, step)
            q_new = np.einsum("ki,akl,lj->aij", u_new, q_atoms, u_new, optimize=True)
            obj_new = float(np.sum(np.diagonal(q_new, axis1=1, axis2=2) ** 2))
            if obj_new >= obj_prev:
                u, q_cur, obj_prev = u_new, q_new, obj_new
            else:
                u = _cayley_step(u, g_skew, 0.25 * step)
                q_cur = np.einsum("ki,akl,lj->aij", u, q_atoms, u, optimize=True)
                obj_prev = float(np.sum(np.diagonal(q_cur, axis1=1, axis2=2) ** 2))
            self.iters = it
        self.u = u
        self.mo_coeff = c_in @ u
        return self.mo_coeff

    def run(self, mo_coeff: np.ndarray | None = None) -> PipekMezey:
        """Execute ``kernel(mo_coeff)`` and return ``self`` for method chaining."""
        self.kernel(mo_coeff=mo_coeff)
        return self


PM = PipekMezey


class ER:
    """Edmiston-Ruedenberg orbital localization mirroring pyscf.lo.ER (C11 DF factors + BLAS)."""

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
        self.converged: bool = False
        self.iters: int = 0

    def __repr__(self) -> str:
        norb = self.mo_coeff.shape[1] if self.mo_coeff is not None and self.mo_coeff.ndim == 2 else 0
        return f"<gdft.lo.ER norb={norb} converged={self.converged} iters={self.iters}>"

    def kernel(self, mo_coeff: np.ndarray | None = None) -> np.ndarray:
        """Localize ``mo_coeff`` by Edmiston-Ruedenberg self-repulsion maximization and return localized MOs."""
        c_in = np.asarray(mo_coeff if mo_coeff is not None else self.mo_coeff, dtype=np.float64)
        if c_in.ndim != 2:
            raise GDFTValidationError(
                "mo_coeff must be 2D (nao, norb)",
                code=ffi.GDFT_ERR_PARAM,
                field="mo_coeff",
            )
        norb = c_in.shape[1]
        facs = build_df_factors(self.mol)
        b_mo = np.einsum("pab,ai,bj->pij", facs, c_in, c_in, optimize=True)
        u = np.eye(norb, dtype=np.float64)
        b_cur = b_mo.copy()
        self.converged = False
        for it in range(1, self.max_cycle + 1):
            diag = np.diagonal(b_cur, axis1=1, axis2=2)  # (nfit, norb)
            grad = 2.0 * np.einsum("pij,pj->ij", b_cur, diag, optimize=True)
            g_skew = grad - grad.T
            gnorm = float(np.linalg.norm(g_skew))
            if gnorm < self.conv_tol:
                self.converged = True
                self.iters = it
                break
            step = min(0.5, 1.0 / (gnorm + 1.0))
            u = _cayley_step(u, g_skew, step)
            b_cur = np.einsum("ki,pkl,lj->pij", u, b_mo, u, optimize=True)
            self.iters = it
        self.u = u
        self.mo_coeff = c_in @ u
        return self.mo_coeff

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
