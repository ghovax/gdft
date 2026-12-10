r"""Periodic SCF drivers (RHF, UHF, RKS, KRHF, KUHF, KRKS) and variable-cell stress tensor.

All periodic HF/KS energies, eigenvalues, and Cauchy stress tensors are returned in atomic units (Hartree, :math:`\mathrm{Ha}/\mathrm{bohr}^3`).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from ..dft import RKS as _MolRKS
from ..errors import GDFTError, GDFTValidationError
from ..interop import _c_job_mf
from ..scf import RHF as _MolRHF
from ..scf import UHF as _MolUHF
from ..scf import _resolve_nthreads
from .gto import Cell


class _PbcStressRes(ctypes.Structure):
    _fields_ = [
        ("stress", ctypes.c_double * 9),
        ("stress_nuc", ctypes.c_double * 9),
        ("stress_elec", ctypes.c_double * 9),
        ("energy", ctypes.c_double),
        ("volume", ctypes.c_double),
        ("pressure", ctypes.c_double),
        ("iters", ctypes.c_int),
        ("converged", ctypes.c_int),
    ]


_PBC_STRESS_FN: Any = None


def _get_pbc_stress_fn() -> Any:
    global _PBC_STRESS_FN
    if _PBC_STRESS_FN is None:
        lib = require_lib_gdft()
        fn = lib.gdft_pbc_stress
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ffi.gdft_job), ctypes.POINTER(_PbcStressRes)]
        _PBC_STRESS_FN = fn
    return _PBC_STRESS_FN


def _infer_nk(kpts: Any) -> int:
    if kpts is None:
        return 1
    arr = np.asarray(kpts, dtype=np.float64)
    if arr.ndim == 2:
        return max(1, int(arr.shape[0]))
    return 1


def pbc_stress(mf: Any, *, nthreads: int | None = None) -> dict[str, Any]:
    r"""Compute the 3x3 symmetric periodic Cauchy stress tensor via C11 gdft_pbc_stress.

    Returns a dictionary containing `stress`, `stress_nuc`, `stress_elec` (3x3 :math:`\mathrm{Ha}/\mathrm{bohr}^3`),
    `voigt` (`[xx, yy, zz, yz, xz, xy]`), `energy` (Ha), `volume` (bohr^d),
    `pressure` (:math:`\mathrm{Ha}/\mathrm{bohr}^3`), `iters`, and `converged`.
    """
    cell = getattr(mf, "cell", getattr(mf, "mol", None))
    if not isinstance(cell, Cell):
        raise GDFTValidationError("mf must be backed by a gdft.pbc.gto.Cell", code=ffi.GDFT_ERR_PARAM, field="mf")
    cell._ensure_built()
    nth = int(nthreads if nthreads is not None else getattr(mf, "nthreads", 1))
    if nth <= 0:
        nth = 1
    fn = _get_pbc_stress_fn()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nth)
    try:
        a_bohr = np.asarray(cell.lattice_vectors(), dtype=np.float64)
        job.n_tv = int(a_bohr.shape[0])
        for d in range(job.n_tv):
            for c in range(3):
                job.tv[3 * d + c] = float(a_bohr[d, c])
        job.pbc_nk = int(getattr(cell, "pbc_nk", 1))
        sres = _PbcStressRes()
        rc = fn(ctypes.byref(job), ctypes.byref(sres))
        if rc != 0:
            raise GDFTError(f"gdft_pbc_stress failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        sig = np.array(list(sres.stress), dtype=np.float64).reshape(3, 3)
        sig_nuc = np.array(list(sres.stress_nuc), dtype=np.float64).reshape(3, 3)
        sig_elec = np.array(list(sres.stress_elec), dtype=np.float64).reshape(3, 3)
        voigt = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]], dtype=np.float64)
        return {
            "stress": sig,
            "stress_nuc": sig_nuc,
            "stress_elec": sig_elec,
            "voigt": voigt,
            "energy": float(sres.energy),
            "volume": float(sres.volume),
            "pressure": float(sres.pressure),
            "iters": int(sres.iters),
            "converged": bool(sres.converged),
        }
    finally:
        lib.gdft_func_close(func)


def relax_cell(
    cell: Cell,
    *,
    xc: str | None = None,
    max_steps: int = 20,
    stress_tol: float = 1e-4,
    step_size: float = 0.5,
    max_strain: float = 0.08,
    nthreads: int = 0,
) -> tuple[Cell, list[dict[str, Any]]]:
    """Relax periodic cell lattice vectors to zero stress via C11 Cauchy stress and Barzilai-Borwein backtracking.

    Returns ``(relaxed_cell, history)`` where each history entry records step, energy, volume, pressure, and max stress.
    """
    cell._ensure_built()
    atoms_sym = [cell.atom_symbol(i) for i in range(cell.natm)]
    a_cur = np.asarray(cell.lattice_vectors(), dtype=np.float64).copy()
    x_cur = np.asarray(cell.atom_coords(unit="Bohr"), dtype=np.float64).copy()
    history: list[dict[str, Any]] = []
    alpha = float(step_size)

    def _make_cell(a_lat: np.ndarray, x_pos: np.ndarray) -> Cell:
        return Cell(
            atom=[(s, tuple(p)) for s, p in zip(atoms_sym, x_pos, strict=True)],
            a=a_lat,
            basis=cell.basis,
            charge=cell.charge,
            spin=cell.spin,
            unit="Bohr",
            pbc_nk=cell.pbc_nk,
        ).build()

    nth = _resolve_nthreads(nthreads)

    def _eval(c_obj: Cell) -> dict[str, Any]:
        mf: Any = RHF(c_obj, nthreads=nth) if xc is None else RKS(c_obj, xc=xc, nthreads=nth)
        return pbc_stress(mf, nthreads=nth)

    c_cur = _make_cell(a_cur, x_cur)
    info = _eval(c_cur)
    history.append(
        {
            "step": 0,
            "energy": info["energy"],
            "volume": info["volume"],
            "max_stress": float(np.max(np.abs(info["stress"]))),
            "stress": info["stress"].copy(),
            "a": a_cur.copy(),
        }
    )
    prev_grad: np.ndarray | None = None
    prev_strain: np.ndarray | None = None

    for step in range(1, max_steps + 1):
        sig = info["stress"]
        if float(np.max(np.abs(sig))) < stress_tol:
            break
        # Gradient wrt strain is V * sigma
        grad_eps = info["volume"] * sig
        if prev_grad is not None and prev_strain is not None:
            dg = grad_eps - prev_grad
            num = float(np.sum(prev_strain * dg))
            den = float(np.sum(dg * dg))
            if den > 1e-20 and num > 1e-20:
                alpha = float(np.clip(num / den, 0.05, 5.0))
        d_eps = -alpha * grad_eps
        mx = float(np.max(np.abs(d_eps)))
        if mx > max_strain:
            d_eps *= max_strain / mx

        accepted = False
        cur_scale = 1.0
        for _ in range(6):
            trial_eps = cur_scale * d_eps
            def_mat = np.eye(3) + trial_eps
            a_try = a_cur @ def_mat.T
            x_try = x_cur @ def_mat.T
            c_try = _make_cell(a_try, x_try)
            info_try = _eval(c_try)
            if info_try["energy"] <= info["energy"] + 1e-10:
                prev_grad = grad_eps
                prev_strain = trial_eps
                a_cur, x_cur, c_cur, info = a_try, x_try, c_try, info_try
                accepted = True
                break
            cur_scale *= 0.5
        if not accepted:
            break
        history.append(
            {
                "step": step,
                "energy": info["energy"],
                "volume": info["volume"],
                "max_stress": float(np.max(np.abs(info["stress"]))),
                "stress": info["stress"].copy(),
                "a": a_cur.copy(),
            }
        )
    return c_cur, history


class _PBCStressMixin:
    def stress(self, *, nthreads: int | None = None) -> np.ndarray:
        r"""Compute and return the 3x3 symmetric periodic Cauchy stress tensor in :math:`\mathrm{Ha}/\mathrm{bohr}^3`."""
        info = pbc_stress(self, nthreads=nthreads)
        self.stress_info = info
        return info["stress"]


class RHF(_PBCStressMixin, _MolRHF):
    r""":math:`\Gamma`-point periodic RHF mirroring pyscf.pbc.scf.RHF."""

    def __init__(self, cell: Cell, kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, **kwargs)
        self.cell = cell


class UHF(_PBCStressMixin, _MolUHF):
    r""":math:`\Gamma`-point periodic UHF mirroring pyscf.pbc.scf.UHF."""

    def __init__(self, cell: Cell, kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, **kwargs)
        self.cell = cell


class RKS(_PBCStressMixin, _MolRKS):
    r""":math:`\Gamma`-point periodic RKS mirroring pyscf.pbc.scf.RKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpt: Any = None, **kwargs: Any) -> None:
        del kpt
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell


class KRHF(_PBCStressMixin, _MolRHF):
    """k-point sampled periodic RHF mirroring pyscf.pbc.scf.KRHF."""

    def __init__(self, cell: Cell, kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


class KUHF(_PBCStressMixin, _MolUHF):
    """k-point sampled periodic UHF mirroring pyscf.pbc.scf.KUHF."""

    def __init__(self, cell: Cell, kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


class KRKS(_PBCStressMixin, _MolRKS):
    """k-point sampled periodic RKS mirroring pyscf.pbc.scf.KRKS."""

    def __init__(self, cell: Cell, xc: str = "pbe", kpts: Any = None, **kwargs: Any) -> None:
        cell.pbc_nk = _infer_nk(kpts) if kpts is not None else max(1, cell.pbc_nk)
        super().__init__(cell, xc=xc, **kwargs)
        self.cell = cell
        self.kpts = np.asarray(kpts, dtype=np.float64) if kpts is not None else np.zeros((1, 3), dtype=np.float64)


def HF(cell: Cell, *args: Any, **kwargs: Any) -> RHF | UHF:
    r"""Return a :math:`\Gamma`-point periodic ``RHF`` (spin == 0) or ``UHF`` (spin != 0) solver for ``cell``."""
    cell._ensure_built()
    return RHF(cell, *args, **kwargs) if cell.spin == 0 else UHF(cell, *args, **kwargs)


def KHF(cell: Cell, *args: Any, **kwargs: Any) -> KRHF | KUHF:
    """Return a k-point periodic ``KRHF`` (spin == 0) or ``KUHF`` (spin != 0) solver for ``cell``."""
    cell._ensure_built()
    return KRHF(cell, *args, **kwargs) if cell.spin == 0 else KUHF(cell, *args, **kwargs)


SCF = HF
KSCF = KHF

__all__ = ["HF", "KHF", "KRHF", "KRKS", "KSCF", "KUHF", "RHF", "RKS", "SCF", "UHF", "pbc_stress", "relax_cell"]
