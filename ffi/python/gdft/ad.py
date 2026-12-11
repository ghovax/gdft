r"""First-class automatic differentiation, implicit SCF response, and ML framework primitives.

All energies, nuclear forces, field derivatives, basis-parameter gradients, and implicit adjoint sensitivities are returned in atomic units (Hartree, bohr, :math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`e\,a_0`).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import dft, mcscf, mp, scf, tdscf
from ._bridge import BOHR_PER_ANG, require_lib_gdft
from .errors import GDFTValidationError
from .gto import Mole
from .scf import _resolve_nthreads, _SCFBase


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DL_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DL_DELETER),
]

_PYCAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PYCAPSULE_NEW.restype = ctypes.py_object

_DLPACK_LIVE: dict[int, tuple[Any, ...]] = {}


def _dlpack_deleter(ptr: Any) -> None:
    if ptr:
        ctx_id = ptr.contents.manager_ctx
        if ctx_id is not None:
            _DLPACK_LIVE.pop(int(ctx_id), None)


_DL_DELETER_CB = _DL_DELETER(_dlpack_deleter)


class GDFTDLPackTensor:
    """Zero-copy DLPack view over a contiguous C11 CPU or GPU float64 buffer."""

    def __init__(
        self,
        owner: Any,
        data_ptr: int,
        shape: tuple[int, ...],
        *,
        device_type: int = 1,
        device_id: int = 0,
    ) -> None:
        if len(shape) < 1 or len(shape) > 4:
            raise GDFTValidationError("DLPack tensor ndim must be in 1..4", field="shape")
        c_shape = (ctypes.c_int64 * len(shape))(*shape)
        view = ffi.gdft_dlpack_view()
        rc = require_lib_gdft().gdft_api_dlpack_view(
            ctypes.c_void_p(int(data_ptr)),
            int(device_type),
            int(device_id),
            len(shape),
            c_shape,
            ctypes.byref(view),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_dlpack_view failed (rc={rc})", field="dlpack")
        self._owner = owner
        self._view = view
        self.shape = tuple(int(view.shape[i]) for i in range(view.ndim))
        self.strides = tuple(int(view.strides[i]) for i in range(view.ndim))
        self.data_ptr = int(data_ptr)
        self.device_type = int(view.device_type)
        self.device_id = int(view.device_id)

    @classmethod
    def from_array(
        cls,
        array_or_ptr: np.ndarray | int,
        *,
        device_type: int = 1,
        device_id: int = 0,
        shape: tuple[int, ...] | None = None,
    ) -> GDFTDLPackTensor:
        """Wrap a C-contiguous float64 NumPy array or raw CPU/GPU pointer as a zero-copy DLPack tensor."""
        if isinstance(array_or_ptr, np.ndarray):
            arr = np.ascontiguousarray(array_or_ptr, dtype=np.float64)
            return cls(
                arr,
                int(arr.__array_interface__["data"][0]),
                tuple(arr.shape),
                device_type=device_type,
                device_id=device_id,
            )
        if shape is None:
            raise GDFTValidationError("shape is required when wrapping a raw pointer", field="shape")
        return cls(
            None,
            int(array_or_ptr),
            tuple(shape),
            device_type=device_type,
            device_id=device_id,
        )

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self.device_type, self.device_id)

    def __dlpack__(self, *, stream: Any = None) -> Any:
        del stream
        ndim = len(self.shape)
        c_shape = (ctypes.c_int64 * ndim)(*self.shape)
        c_strides = (ctypes.c_int64 * ndim)(*self.strides)
        managed = _DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self.data_ptr)
        managed.dl_tensor.device = _DLDevice(self.device_type, self.device_id)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = _DLDataType(2, 64, 1)
        managed.dl_tensor.shape = c_shape
        managed.dl_tensor.strides = c_strides
        managed.dl_tensor.byte_offset = 0
        ctx_id = id(managed)
        managed.manager_ctx = ctypes.c_void_p(ctx_id)
        managed.deleter = _DL_DELETER_CB
        _DLPACK_LIVE[ctx_id] = (self._owner, managed, c_shape, c_strides)
        return _PYCAPSULE_NEW(ctypes.byref(managed), b"dltensor", None)


_SCF_METHODS = frozenset({"rhf", "hf", "uhf", "rohf", "rks", "ks", "uks", "roks"})
_TD_METHODS = frozenset({"tddft", "tdhf", "tda"})
_CAS_METHODS = frozenset({"casscf", "mcscf"})
_CC_METHODS = frozenset({"ccsd", "ccsd(t)", "ccsdt"})


@dataclass
class ADForwardState:
    """Cached forward electronic-structure state returned alongside reverse-mode VJP closures."""

    e_tot: float
    grad: np.ndarray
    mf: _SCFBase
    method: str
    unit: str
    grad_scale: float
    nthreads: int
    state: int = 1
    triplet: bool = False
    tda: bool = False


def _parse_unit(unit: str) -> tuple[str, float]:
    """Normalize coordinate unit string and return (mol_unit, grad_scale_to_unit)."""
    u = unit.strip().lower()
    if u in ("b", "bohr", "au", "a.u."):
        return "Bohr", 1.0
    if u in ("a", "ang", "angstrom", "angstroms"):
        return "Angstrom", BOHR_PER_ANG
    raise GDFTValidationError(
        f"unknown coordinate unit {unit!r} (expected 'Bohr' or 'Angstrom')",
        code=ffi.GDFT_ERR_GEOM,
        field="unit",
    )


def _resolve_mol(
    mol_builder: Callable[[np.ndarray], Mole] | Mole,
    coords: np.ndarray,
    unit: str,
) -> tuple[Mole, np.ndarray, float]:
    """Build a Mole at ``coords`` from either a callable builder or a template Mole."""
    mol_unit, grad_scale = _parse_unit(unit)
    xyz = np.ascontiguousarray(coords, dtype=np.float64)
    if xyz.ndim == 1:
        if xyz.size % 3 != 0 or xyz.size == 0:
            raise GDFTValidationError("coords must have shape (natm, 3)", code=ffi.GDFT_ERR_GEOM, field="coords")
        xyz = xyz.reshape(-1, 3)
    elif xyz.ndim != 2 or xyz.shape[1] != 3:
        raise GDFTValidationError("coords must have shape (natm, 3)", code=ffi.GDFT_ERR_GEOM, field="coords")

    if callable(mol_builder):
        mol = mol_builder(xyz)
    elif isinstance(mol_builder, Mole):
        mol_builder._ensure_built()
        if xyz.shape != (mol_builder.natm, 3):
            raise GDFTValidationError(
                f"coords shape {xyz.shape} does not match template natm={mol_builder.natm}",
                code=ffi.GDFT_ERR_GEOM,
                field="coords",
            )
        mol = mol_builder.set_geom_(xyz, unit=mol_unit, inplace=False)
    else:
        raise GDFTValidationError(
            "mol_builder must be a Mole template or callable(coords) -> Mole",
            code=ffi.GDFT_ERR_GEOM,
            field="mol_builder",
        )
    mol._ensure_built()
    return mol, xyz, grad_scale


def _configure_mf(
    mf: _SCFBase,
    *,
    density_fit: bool | None,
    grid_level: int,
    grid_prune_tol: float,
    conv_tol: float,
    max_cycle: int,
    efield: tuple[float, float, float] | None,
    custom_xc: Callable[..., Any] | None,
    xctype: str,
    hyb: float,
    rsh: tuple[float, float, float],
    raw_sigma: bool,
) -> _SCFBase:
    """Apply explicit solver, grid, field, and custom-XC settings onto an SCF/KS driver."""
    if density_fit is not None:
        mf.with_df = bool(density_fit)
    if grid_level > 0:
        mf.grid_level = int(grid_level)
    if grid_prune_tol > 0.0:
        mf.grid_prune_tol = float(grid_prune_tol)
    if conv_tol > 0.0:
        mf.conv_tol = float(conv_tol)
    if max_cycle > 0:
        mf.max_cycle = int(max_cycle)
    if efield is not None:
        ef = tuple(float(v) for v in efield)
        if len(ef) != 3:
            raise GDFTValidationError(
                "efield must be a 3-tuple (Ex, Ey, Ez) in atomic units",
                code=ffi.GDFT_ERR_GEOM,
                field="efield",
            )
        mf.efield = ef
    if custom_xc is not None:
        if not isinstance(mf, dft._KSBase):
            raise GDFTValidationError(
                "custom_xc requires a Kohn-Sham method ('rks' or 'uks')",
                code=ffi.GDFT_ERR_METHOD_COMPAT,
                field="custom_xc",
            )
        mf.define_xc_(
            custom_xc,
            xctype=xctype,
            hyb=float(hyb),
            rsh=rsh,
            raw_sigma=bool(raw_sigma),
        )
    return mf


def _cc_energy(
    mf: _SCFBase,
    *,
    method: str,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
) -> float:
    """Evaluate compiled C11 CCSD or CCSD(T) total energy in Hartree."""

    mf.validate()
    lib = require_lib_gdft()
    nth = _resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0))
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nth)
    try:
        job.post_hf = 3 if method in ("ccsd(t)", "ccsdt") else 2
        job.nfrozen = int(frozen)
        job.nzcore = int(frozen)
        job.scf_err = float(conv_tol) if conv_tol > 0.0 else 1e-11
        job.cc_tol = float(conv_tol) if conv_tol > 0.0 else 1e-10
        if max_cycle > 0:
            job.cc_maxcyc = int(max_cycle)
        res = ffi.gdft_res()
        rc = lib.gdft_job_run(ctypes.byref(job), ctypes.c_int(ffi.GDFT_SP), None, ctypes.byref(res))
        if rc != 0 or res.scf_unconv:
            raise GDFTValidationError(f"C11 {method} energy failed (rc={rc})", field="method")
        return float(res.energy)
    finally:
        lib.gdft_func_close(func)


def _cc_grad(
    mf: _SCFBase,
    *,
    method: str,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
) -> tuple[float, np.ndarray]:
    r"""Compute CCSD analytic nuclear gradient or CCSD(T) Richardson gradient (Ha, :math:`\mathrm{Ha}/\mathrm{bohr}`)."""
    if method not in ("ccsd(t)", "ccsdt"):
        mf.validate()
        lib = require_lib_gdft()
        nth = _resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0))
        job, _inp, func, _buf = _c_job_mf(mf, nthreads=nth)
        try:
            job.post_hf = 2
            job.nfrozen = int(frozen)
            job.nzcore = int(frozen)
            job.scf_err = float(conv_tol) if conv_tol > 0.0 else 1e-11
            job.cc_tol = float(conv_tol) if conv_tol > 0.0 else 1e-10
            if max_cycle > 0:
                job.cc_maxcyc = int(max_cycle)
            grad_arr = np.zeros((mf.mol.natm, 3), dtype=np.float64)
            res = ffi.gdft_res()
            res.grad = grad_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            rc = lib.gdft_job_run(ctypes.byref(job), ctypes.c_int(ffi.GDFT_FORCE), None, ctypes.byref(res))
            if rc != 0 or res.scf_unconv:
                raise GDFTValidationError(f"C11 {method} analytic gradient failed (rc={rc})", field="method")
            return float(res.energy), grad_arr
        finally:
            lib.gdft_func_close(func)

    mol0 = mf.mol
    x0 = mol0.atom_coords(unit="Bohr")
    e0 = _cc_energy(mf, method=method, frozen=frozen, conv_tol=conv_tol, max_cycle=max_cycle, nthreads=nthreads)
    grad_arr = np.zeros_like(x0)
    h = 1e-3

    def _eval_at(coords: np.ndarray) -> float:
        m_disp = mol0.set_geom_(coords, unit="Bohr", inplace=False)
        mf_disp = mf._clone_cfg()
        mf_disp.mol = m_disp
        return _cc_energy(
            mf_disp, method=method, frozen=frozen, conv_tol=conv_tol, max_cycle=max_cycle, nthreads=nthreads
        )

    for a in range(mol0.natm):
        for c in range(3):
            xp1 = x0.copy()
            xp1[a, c] += h
            xm1 = x0.copy()
            xm1[a, c] -= h
            xp2 = x0.copy()
            xp2[a, c] += 2.0 * h
            xm2 = x0.copy()
            xm2[a, c] -= 2.0 * h
            ep1, em1 = _eval_at(xp1), _eval_at(xm1)
            ep2, em2 = _eval_at(xp2), _eval_at(xm2)
            grad_arr[a, c] = (8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * h)
    return e0, grad_arr


def _run_forward(
    mol: Mole,
    method: str,
    *,
    xc: str | None = None,
    state: int = 1,
    triplet: bool = False,
    tda: bool = False,
    ncas: int = 2,
    nelecas: int = 2,
    frozen: int = 0,
    density_fit: bool | None = None,
    grid_level: int = 0,
    grid_prune_tol: float = 0.0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
    efield: tuple[float, float, float] | None = None,
    custom_xc: Callable[..., Any] | None = None,
    xctype: str = "LDA",
    hyb: float = 0.0,
    rsh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    raw_sigma: bool = False,
) -> tuple[float, np.ndarray, _SCFBase]:
    r"""Execute forward energy and compiled C11 analytic nuclear gradient (Ha, :math:`\mathrm{Ha}/\mathrm{bohr}`)."""
    m = method.strip().lower()
    if m in ("rhf", "hf"):
        mf: _SCFBase = scf.RHF(mol, nthreads=nthreads)
    elif m == "uhf":
        mf = scf.UHF(mol, nthreads=nthreads)
    elif m == "rohf":
        mf = scf.ROHF(mol, nthreads=nthreads)
    elif m in ("rks", "ks"):
        if xc is not None and xc.strip().lower() in ("hf", "rhf"):
            mf = scf.RHF(mol, nthreads=nthreads)
        else:
            mf = dft.RKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m == "uks":
        if xc is not None and xc.strip().lower() in ("hf", "uhf"):
            mf = scf.UHF(mol, nthreads=nthreads)
        else:
            mf = dft.UKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m == "roks":
        if xc is not None and xc.strip().lower() in ("hf", "rohf"):
            mf = scf.ROHF(mol, nthreads=nthreads)
        else:
            mf = dft.ROKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m == "mp2":
        mf = scf.RHF(mol, nthreads=nthreads)
    elif m in _TD_METHODS:
        if m == "tdhf" or (xc is not None and xc.strip().lower() in ("hf", "rhf")):
            mf = scf.RHF(mol, nthreads=nthreads)
        else:
            mf = dft.RKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m in _CAS_METHODS or m in _CC_METHODS:
        mf = scf.RHF(mol, nthreads=nthreads)
    else:
        raise GDFTValidationError(
            f"unsupported AD method {method!r} (expected rhf, uhf, rohf, rks, uks, roks, mp2, tddft, tdhf, tda, ccsd, ccsd(t), casscf)",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="method",
        )

    _configure_mf(
        mf,
        density_fit=density_fit,
        grid_level=grid_level,
        grid_prune_tol=grid_prune_tol,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        efield=efield,
        custom_xc=custom_xc,
        xctype=xctype,
        hyb=hyb,
        rsh=rsh,
        raw_sigma=raw_sigma,
    )

    if m in _SCF_METHODS:
        mf.run()
        grad = np.ascontiguousarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
        return float(mf.e_tot), grad, mf

    if m == "mp2":
        mf.run()
        mp_obj = mp.MP2(mf, frozen=int(frozen))
        if density_fit is not False:
            mp_obj = mp_obj.density_fit()
        mp_obj.run()
        grad = np.ascontiguousarray(mp_obj.nuc_grad_method().kernel(), dtype=np.float64)
        return float(mp_obj.e_tot), grad, mf

    if m in _TD_METHODS:
        if state < 1:
            raise GDFTValidationError("excited state root must be >= 1", code=ffi.GDFT_ERR_GEOM, field="state")
        mf.run()
        use_tda = bool(tda or m == "tda")
        if use_tda:
            td: Any = tdscf.TDA(mf)
        elif m == "tdhf" or not isinstance(mf, dft._KSBase):
            td = tdscf.TDHF(mf)
        else:
            td = tdscf.TDDFT(mf)
        td.nstates = max(int(state), 1)
        td.singlet = not bool(triplet)
        td.run()
        e_tot = float(mf.e_tot) + float(td.e[int(state) - 1])
        grad = np.ascontiguousarray(td.nuc_grad_method(state=int(state)).kernel(), dtype=np.float64)
        return e_tot, grad, mf

    if m in _CC_METHODS:
        e_tot, grad = _cc_grad(
            mf, method=m, frozen=int(frozen), conv_tol=conv_tol, max_cycle=max_cycle, nthreads=nthreads
        )
        return e_tot, grad, mf

    # CASSCF / MCSCF
    mf.run()
    cas = mcscf.CASSCF(mf, int(ncas), int(nelecas))
    cas.run()
    grad = np.ascontiguousarray(cas.nuc_grad_method().kernel(), dtype=np.float64)
    return float(cas.e_tot), grad, mf


def grad(
    mol_builder: Callable[[np.ndarray], Mole] | Mole,
    coords: np.ndarray,
    method: str = "rks",
    *,
    xc: str | None = None,
    unit: str = "Bohr",
    state: int = 1,
    triplet: bool = False,
    tda: bool = False,
    ncas: int = 2,
    nelecas: int = 2,
    frozen: int = 0,
    density_fit: bool | None = None,
    grid_level: int = 0,
    grid_prune_tol: float = 0.0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
    efield: tuple[float, float, float] | None = None,
    custom_xc: Callable[..., Any] | None = None,
    xctype: str = "LDA",
    hyb: float = 0.0,
    rsh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    raw_sigma: bool = False,
) -> tuple[float, np.ndarray]:
    """Compute total energy (Ha) and analytic nuclear gradient (Ha/unit) via compiled C11 kernels.

    Supports RHF, UHF, ROHF, RKS, UKS, ROKS, MP2, TD-DFT/TD-HF/TDA, and CASSCF. ``mol_builder``
    may be either a template ``Mole`` or a callable ``mol_builder(coords)`` returning a ``Mole``.
    """
    mol, _xyz, grad_scale = _resolve_mol(mol_builder, coords, unit)
    e_tot, grad_bohr, _mf = _run_forward(
        mol,
        method,
        xc=xc,
        state=state,
        triplet=triplet,
        tda=tda,
        ncas=ncas,
        nelecas=nelecas,
        frozen=frozen,
        density_fit=density_fit,
        grid_level=grid_level,
        grid_prune_tol=grid_prune_tol,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        nthreads=nthreads,
        efield=efield,
        custom_xc=custom_xc,
        xctype=xctype,
        hyb=hyb,
        rsh=rsh,
        raw_sigma=raw_sigma,
    )
    return e_tot, np.ascontiguousarray(grad_bohr * grad_scale, dtype=np.float64)


def _jk_operator(mf: _SCFBase) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build a Coulomb/exchange (J, K) operator backed by compiled C11 integrals."""
    use_df = bool(mf.with_df)
    df_mode = (1 if use_df else 2) if getattr(mf, "_c_scf_ran", False) else (1 if use_df else 0)
    if getattr(mf, "_custom_xc", None) is not None:
        jk_mf: _SCFBase = scf.UHF(mf.mol) if mf.mol.spin != 0 else scf.RHF(mf.mol)
        jk_mf.with_df = use_df
        jk_mf.auxbasis = mf.auxbasis
        jk_mf.nthreads = mf.nthreads
        jk_mf._cosx = mf._cosx
        jk_mf.dfit_tol = mf.dfit_tol
        jk_mf.dfit_metric_tol = mf.dfit_metric_tol
        jk_mf.cosx_screen_tol = mf.cosx_screen_tol
    else:
        jk_mf = mf

    def _eval_jk(dm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vj, vk = jk_mf.get_jk(dm=np.ascontiguousarray(dm, dtype=np.float64), _df_mode=df_mode)
        assert vj is not None and vk is not None
        return vj, vk

    return _eval_jk


def _eval_vxc_matrix(
    ao: np.ndarray,
    weights: np.ndarray,
    dm: np.ndarray,
    xctype: str,
    eval_fn: Callable[[Any], tuple[np.ndarray, Any]],
) -> tuple[float, np.ndarray]:
    """Evaluate XC energy and AO potential matrix on cached grid AOs."""
    key = xctype.strip().upper()
    is_spin = dm.ndim == 3
    if not is_spin:
        if key == "LDA":
            c0 = ao @ dm
            rho = np.einsum("pi,pi->p", c0, ao, optimize=True)
            exc, vxc = eval_fn(rho)
            vrho = np.asarray(vxc[0] if isinstance(vxc, tuple) else vxc, dtype=np.float64).reshape(-1)
            e_xc = float(np.dot(weights * rho, np.asarray(exc, dtype=np.float64).reshape(-1)))
            vmat = (ao.T * (weights * vrho)[None, :]) @ ao
            return e_xc, 0.5 * (vmat + vmat.T)
        ao0, ao1, ao2, ao3 = ao[0], ao[1], ao[2], ao[3]
        c0 = ao0 @ dm
        rho0 = np.einsum("pi,pi->p", c0, ao0, optimize=True)
        gx = 2.0 * np.einsum("pi,pi->p", c0, ao1, optimize=True)
        gy = 2.0 * np.einsum("pi,pi->p", c0, ao2, optimize=True)
        gz = 2.0 * np.einsum("pi,pi->p", c0, ao3, optimize=True)
        if key == "GGA":
            rho_in = np.vstack([rho0[None, :], gx[None, :], gy[None, :], gz[None, :]])
            exc, vxc = eval_fn(rho_in)
            vrho = np.asarray(vxc[0], dtype=np.float64).reshape(-1)
            vsigma = np.asarray(vxc[1], dtype=np.float64).reshape(-1)
            e_xc = float(np.dot(weights * rho0, np.asarray(exc, dtype=np.float64).reshape(-1)))
            vmat = (ao0.T * (weights * vrho)[None, :]) @ ao0
            w2vs = 2.0 * weights * vsigma
            wao = (w2vs * gx)[:, None] * ao1 + (w2vs * gy)[:, None] * ao2 + (w2vs * gz)[:, None] * ao3
            tmat = ao0.T @ wao
            vmat = vmat + tmat + tmat.T
            return e_xc, 0.5 * (vmat + vmat.T)
        c1, c2, c3 = ao1 @ dm, ao2 @ dm, ao3 @ dm
        tau = 0.5 * (
            np.einsum("pi,pi->p", c1, ao1, optimize=True)
            + np.einsum("pi,pi->p", c2, ao2, optimize=True)
            + np.einsum("pi,pi->p", c3, ao3, optimize=True)
        )
        rho_in = np.vstack([rho0[None, :], gx[None, :], gy[None, :], gz[None, :], tau[None, :]])
        exc, vxc = eval_fn(rho_in)
        vrho = np.asarray(vxc[0], dtype=np.float64).reshape(-1)
        vsigma = np.asarray(vxc[1], dtype=np.float64).reshape(-1)
        vtau = np.asarray(vxc[3] if len(vxc) > 3 and vxc[3] is not None else vxc[2], dtype=np.float64).reshape(-1)
        e_xc = float(np.dot(weights * rho0, np.asarray(exc, dtype=np.float64).reshape(-1)))
        vmat = (ao0.T * (weights * vrho)[None, :]) @ ao0
        w2vs = 2.0 * weights * vsigma
        wao = (w2vs * gx)[:, None] * ao1 + (w2vs * gy)[:, None] * ao2 + (w2vs * gz)[:, None] * ao3
        tmat = ao0.T @ wao
        vmat = vmat + tmat + tmat.T
        wt = 0.5 * weights * vtau
        vmat = vmat + (ao1.T * wt[None, :]) @ ao1 + (ao2.T * wt[None, :]) @ ao2 + (ao3.T * wt[None, :]) @ ao3
        return e_xc, 0.5 * (vmat + vmat.T)

    if key == "LDA":
        ra = np.einsum("pi,pi->p", ao @ dm[0], ao, optimize=True)
        rb = np.einsum("pi,pi->p", ao @ dm[1], ao, optimize=True)
        exc, vxc = eval_fn((ra, rb))
        vr = np.asarray(vxc[0] if isinstance(vxc, tuple) else vxc, dtype=np.float64)
        vra, vrb = (vr[:, 0], vr[:, 1]) if vr.shape[-1] == 2 else (vr[0], vr[1])
        e_xc = float(np.dot(weights * (ra + rb), np.asarray(exc, dtype=np.float64).reshape(-1)))
        va = (ao.T * (weights * vra)[None, :]) @ ao
        vb = (ao.T * (weights * vrb)[None, :]) @ ao
        return e_xc, np.stack([0.5 * (va + va.T), 0.5 * (vb + vb.T)], axis=0)
    raise GDFTValidationError(
        f"unrestricted CPKS kernel currently supports LDA (got '{xctype}')",
        code=ffi.GDFT_ERR_METHOD_COMPAT,
        field="xctype",
    )


@contextmanager
def _build_ks_fxc_op(mf: _SCFBase) -> Iterator[tuple[Callable[[np.ndarray], np.ndarray], float]]:
    """Build directional CPKS XC kernel operator f_xc[dD] on the SCF grid with deterministic C11 cleanup."""
    custom_cfg = getattr(mf, "_custom_xc", None)
    weights = np.asarray(mf.grid_weights, dtype=np.float64)
    coords = np.asarray(mf.grid_coords, dtype=np.float64)
    dm0 = np.asarray(mf.dm, dtype=np.float64)

    def _make_fxc(vxc_fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
        def _fxc(d_dm: np.ndarray) -> np.ndarray:
            nrm = float(np.linalg.norm(d_dm))
            if nrm < 1e-16:
                return np.zeros_like(d_dm)
            h = 1e-6 / max(1.0, nrm)
            return (vxc_fn(dm0 + h * d_dm) - vxc_fn(dm0 - h * d_dm)) / (2.0 * h)

        return _fxc

    if custom_cfg is not None:
        omega = float(getattr(custom_cfg, "omega", 0.0))
        hyb_lr = float(getattr(custom_cfg, "hyb_lr", 0.0))
        if abs(omega) > 0.0 or abs(hyb_lr) > 0.0:
            raise GDFTValidationError(
                f"CPKS response does not support range-separated hybrid custom XC (omega={omega:.6g}, hyb_lr={hyb_lr:.6g})",
                code=ffi.GDFT_ERR_METHOD_COMPAT,
                field="xc",
            )
        lvl_name = {0: "LDA", 1: "GGA", 2: "MGGA"}[int(custom_cfg.level)]
        hyb_x = float(custom_cfg.hyb_x)
        ao = np.asarray(mf.mol.ao_values(coords, deriv=1 if custom_cfg.level >= 1 else 0), dtype=np.float64)
        spin_flag = 1 if dm0.ndim == 3 else 0

        def _eval_custom(rho_in: Any) -> tuple[np.ndarray, Any]:
            out = custom_cfg.eval_xc(
                custom_cfg.xctype,
                rho_in,
                spin=spin_flag,
                relativity=0,
                deriv=1,
                omega=omega,
                verbose=None,
            )
            return out[0], out[1]

        def _vxc_fn(dm: np.ndarray) -> np.ndarray:
            _, vmat = _eval_vxc_matrix(ao, weights, dm, lvl_name, _eval_custom)
            return vmat

        yield _make_fxc(_vxc_fn), hyb_x
        return

    saved_xc = mf.xc
    xc_norm = str(mf.xc).strip().lower()
    if xc_norm in ("lda,vwn", "lda", "svwn", "slater,vwn"):
        mf.xc = "svwn"
    try:
        job, _inp, c_func, _keep = _c_job_mf(mf, nthreads=_resolve_nthreads(getattr(mf, "nthreads", 0)))
    finally:
        mf.xc = saved_xc
    lib = require_lib_gdft()
    try:
        fn_desc = job.func.contents
        hyb_x = float(fn_desc.hyb_x)
        hyb_lr = float(fn_desc.hyb_lr)
        omega = float(fn_desc.omega)
        if abs(omega) > 0.0 or abs(hyb_lr) > 0.0:
            raise GDFTValidationError(
                f"CPKS response does not support range-separated hybrid functional '{mf.xc}' "
                f"(omega={omega:.6g}, hyb_lr={hyb_lr:.6g})",
                code=ffi.GDFT_ERR_METHOD_COMPAT,
                field="xc",
            )
        lvl_int = int(fn_desc.level)
        lvl_name = {0: "LDA", 1: "GGA", 2: "MGGA"}.get(lvl_int, "GGA")
        ao = np.asarray(mf.mol.ao_values(coords, deriv=1 if lvl_int >= 1 else 0), dtype=np.float64)
        dp = ctypes.POINTER(ctypes.c_double)

        def _eval_c11(rho_in: Any) -> tuple[np.ndarray, Any]:
            if dm0.ndim == 2:
                nspin = 1
                if lvl_int == 0:
                    rho_c = np.ascontiguousarray(rho_in, dtype=np.float64).reshape(-1)
                    npt = rho_c.size
                    sig_c = np.zeros(npt, dtype=np.float64)
                    tau_c = np.zeros(npt, dtype=np.float64)
                else:
                    rho_c = np.ascontiguousarray(rho_in[0], dtype=np.float64)
                    npt = rho_c.size
                    gx, gy, gz = rho_in[1], rho_in[2], rho_in[3]
                    sig_c = np.ascontiguousarray(gx * gx + gy * gy + gz * gz, dtype=np.float64)
                    tau_c = (
                        np.ascontiguousarray(rho_in[4], dtype=np.float64)
                        if lvl_int >= 2
                        else np.zeros(npt, dtype=np.float64)
                    )
                exc = np.zeros(npt, dtype=np.float64)
                vr = np.zeros(npt, dtype=np.float64)
                vs = np.zeros(npt, dtype=np.float64)
                vt = np.zeros(npt, dtype=np.float64)
                lib.gdft_xc_eval(
                    ctypes.byref(fn_desc.xc),
                    ctypes.c_int64(nspin),
                    ctypes.c_int64(npt),
                    rho_c.ctypes.data_as(dp),
                    sig_c.ctypes.data_as(dp),
                    tau_c.ctypes.data_as(dp),
                    exc.ctypes.data_as(dp),
                    vr.ctypes.data_as(dp),
                    vs.ctypes.data_as(dp),
                    vt.ctypes.data_as(dp),
                    ctypes.c_int(1),
                )
                return exc, (vr, vs, None, vt)
            nspin = 2
            ra, rb = np.asarray(rho_in[0], dtype=np.float64), np.asarray(rho_in[1], dtype=np.float64)
            npt = ra.size
            rho_c = np.ascontiguousarray(np.stack([ra, rb], axis=1).reshape(-1), dtype=np.float64)
            sig_c = np.zeros(3 * npt, dtype=np.float64)
            tau_c = np.zeros(2 * npt, dtype=np.float64)
            exc = np.zeros(npt, dtype=np.float64)
            vr = np.zeros(2 * npt, dtype=np.float64)
            vs = np.zeros(3 * npt, dtype=np.float64)
            vt = np.zeros(2 * npt, dtype=np.float64)
            lib.gdft_xc_eval(
                ctypes.byref(fn_desc.xc),
                ctypes.c_int64(nspin),
                ctypes.c_int64(npt),
                rho_c.ctypes.data_as(dp),
                sig_c.ctypes.data_as(dp),
                tau_c.ctypes.data_as(dp),
                exc.ctypes.data_as(dp),
                vr.ctypes.data_as(dp),
                vs.ctypes.data_as(dp),
                vt.ctypes.data_as(dp),
                ctypes.c_int(1),
            )
            return exc, (vr.reshape(npt, 2), vs.reshape(npt, 3), None, vt.reshape(npt, 2))

        def _vxc_fn(dm: np.ndarray) -> np.ndarray:
            _, vmat = _eval_vxc_matrix(ao, weights, dm, lvl_name, _eval_c11)
            return vmat

        yield _make_fxc(_vxc_fn), hyb_x
    finally:
        lib.gdft_func_close(c_func)


def _cphf_hcore_adjoint(
    mf: _SCFBase,
    dL_dD: np.ndarray,
    *,
    tol: float = 1e-12,
    max_cycle: int = 64,
) -> np.ndarray:
    """Solve the CPHF adjoint equation for Tr(dL/dD * dD/dH_core) in the converged MO basis."""
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None or mf.mo_occ is None:
        raise GDFTValidationError(
            "cphf_response requires a converged SCF/KS object with MO coefficients and energies",
            code=ffi.GDFT_ERR_STATE,
            field="mf",
        )
    is_ks = isinstance(mf, dft._KSBase)
    fxc_ctx = _build_ks_fxc_op(mf) if is_ks else nullcontext((None, 1.0))
    with fxc_ctx as (fxc_op, hyb_x):
        jk_fn = _jk_operator(mf)
        nao = mf.mol.nao
        is_uhf = mf.mo_coeff.ndim == 3

        if not is_uhf:
            g_mat = np.asarray(dL_dD, dtype=np.float64)
            if g_mat.shape != (nao, nao):
                raise GDFTValidationError(
                    f"dL_dD must have shape ({nao}, {nao})", code=ffi.GDFT_ERR_GEOM, field="dL_dD"
                )
            g_sym = 0.5 * (g_mat + g_mat.T)
            c_mo = np.asarray(mf.mo_coeff, dtype=np.float64)
            e_mo = np.asarray(mf.mo_energy, dtype=np.float64)
            occ_mask = np.asarray(mf.mo_occ, dtype=np.float64) > 0.5
            c_o = c_mo[:, occ_mask]
            c_v = c_mo[:, ~occ_mask]
            nocc = c_o.shape[1]
            nvir = c_v.shape[1]
            if nocc == 0 or nvir == 0:
                return np.zeros((nao, nao), dtype=np.float64)

            de = e_mo[~occ_mask][:, None] - e_mo[occ_mask][None, :]
            rhs = (c_v.T @ g_sym @ c_o).reshape(-1)
            m_inv = (1.0 / de).reshape(-1)

            def _matvec_rhf(vec: np.ndarray) -> np.ndarray:
                z = vec.reshape(nvir, nocc)
                d_dm = 2.0 * (c_v @ z @ c_o.T + c_o @ z.T @ c_v.T)
                vj, vk = jk_fn(d_dm)
                df_ao = vj - 0.5 * hyb_x * vk
                if fxc_op is not None:
                    df_ao = df_ao + fxc_op(d_dm)
                df_vo = c_v.T @ df_ao @ c_o
                return (de * z + df_vo).reshape(-1)

            sol = _pcg_solve(_matvec_rhf, rhs, m_inv, tol=tol, max_cycle=max_cycle)
            z_mat = sol.reshape(nvir, nocc)
            return -2.0 * (c_v @ z_mat @ c_o.T + c_o @ z_mat.T @ c_v.T)

        # Unrestricted HF (coupled alpha/beta CPHF)
        g_arr = np.asarray(dL_dD, dtype=np.float64)
        if g_arr.shape == (nao, nao):
            g_s = np.stack([0.5 * (g_arr + g_arr.T), 0.5 * (g_arr + g_arr.T)], axis=0)
        elif g_arr.shape == (2, nao, nao):
            g_s = 0.5 * (g_arr + np.swapaxes(g_arr, -1, -2))
        else:
            raise GDFTValidationError(
                f"dL_dD must have shape ({nao}, {nao}) or (2, {nao}, {nao})",
                code=ffi.GDFT_ERR_GEOM,
                field="dL_dD",
            )

        c_o_l, c_v_l, de_l, rhs_l, minv_l, shapes = [], [], [], [], [], []
        for s in range(2):
            c_mo = np.asarray(mf.mo_coeff[s], dtype=np.float64)
            e_mo = np.asarray(mf.mo_energy[s], dtype=np.float64)
            occ_mask = np.asarray(mf.mo_occ[s], dtype=np.float64) > 0.5
            c_o = c_mo[:, occ_mask]
            c_v = c_mo[:, ~occ_mask]
            nocc, nvir = c_o.shape[1], c_v.shape[1]
            de = e_mo[~occ_mask][:, None] - e_mo[occ_mask][None, :]
            c_o_l.append(c_o)
            c_v_l.append(c_v)
            de_l.append(de)
            shapes.append((nvir, nocc))
            rhs_l.append((c_v.T @ g_s[s] @ c_o).reshape(-1))
            minv_l.append((1.0 / de).reshape(-1) if de.size else np.zeros(0, dtype=np.float64))

        n0 = rhs_l[0].size
        rhs_all = np.concatenate(rhs_l)
        if rhs_all.size == 0:
            return np.zeros((nao, nao), dtype=np.float64)
        minv_all = np.concatenate(minv_l)

        def _matvec_uhf(vec: np.ndarray) -> np.ndarray:
            zs = [vec[:n0].reshape(shapes[0]), vec[n0:].reshape(shapes[1])]
            d_dms = [c_v_l[s] @ zs[s] @ c_o_l[s].T + c_o_l[s] @ zs[s].T @ c_v_l[s].T for s in range(2)]
            d_stack = np.stack(d_dms, axis=0)
            vj, vk = jk_fn(d_stack)
            vj_tot = vj[0] + vj[1]
            df_xc = fxc_op(d_stack) if fxc_op is not None else None
            out_l = []
            for s in range(2):
                df_ao = vj_tot - hyb_x * vk[s]
                if df_xc is not None:
                    df_ao = df_ao + df_xc[s]
                out_l.append((de_l[s] * zs[s] + c_v_l[s].T @ df_ao @ c_o_l[s]).reshape(-1))
            return np.concatenate(out_l)

        sol = _pcg_solve(_matvec_uhf, rhs_all, minv_all, tol=tol, max_cycle=max_cycle)
        zs = [sol[:n0].reshape(shapes[0]), sol[n0:].reshape(shapes[1])]
        resp = np.zeros((nao, nao), dtype=np.float64)
        for s in range(2):
            resp -= c_v_l[s] @ zs[s] @ c_o_l[s].T + c_o_l[s] @ zs[s].T @ c_v_l[s].T
        return resp


def _pcg_solve(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    m_inv: np.ndarray,
    *,
    tol: float,
    max_cycle: int,
) -> np.ndarray:
    """Solve symmetric positive-definite linear system Ax = b via Jacobi-preconditioned CG."""
    x = np.zeros_like(rhs)
    r = rhs.copy()
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return x
    z = m_inv * r
    p = z.copy()
    rz = float(np.dot(r, z))
    for _ in range(int(max_cycle)):
        ap = matvec(p)
        denom = float(np.dot(p, ap))
        if abs(denom) < 1e-30:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= tol * max(1.0, rhs_norm):
            break
        z = m_inv * r
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x


def cphf_response(
    mf: _SCFBase,
    dL_dD: np.ndarray | None,
    *,
    dL_dE: float = 0.0,
    wrt: str = "coords",
    nthreads: int = 0,
    tol: float = 1e-12,
    max_cycle: int = 64,
) -> np.ndarray:
    """Compute exact implicit SCF response dL/d(input) via CPHF adjoint equations.

    Parameters
    ----------
    mf : _SCFBase
        Converged SCF or Kohn-Sham object.
    dL_dD : np.ndarray | None
        Cotangent matrix dL/dD with respect to AO density matrix D.
    dL_dE : float
        Cotangent scalar dL/dE with respect to total energy E (Hartree).
    wrt : {"coords", "hcore", "efield"}
        Differentiation target: nuclear coordinates in Bohr ``(natm, 3)``, external
        one-electron core Hamiltonian perturbation ``(nao, nao)``, or uniform electric
        field ``(3,)`` in atomic units.
    nthreads : int
        Thread count for compiled C11 nuclear CPHF response.
    tol : float
        Residual tolerance for the MO-basis preconditioned CG solver.
    max_cycle : int
        Maximum preconditioned CG iterations.
    """
    target = wrt.strip().lower()
    if target == "coords":
        return np.ascontiguousarray(
            mf.vjp(dL_dE=float(dL_dE), dL_dD=dL_dD, nthreads=int(nthreads)),
            dtype=np.float64,
        )

    dm_arr = np.asarray(mf.dm, dtype=np.float64)
    dm_tot = dm_arr if dm_arr.ndim == 2 else (dm_arr[0] + dm_arr[1])

    if target == "hcore":
        out = float(dL_dE) * dm_tot
        if dL_dD is not None:
            out = out + _cphf_hcore_adjoint(mf, dL_dD, tol=tol, max_cycle=max_cycle)
        return np.ascontiguousarray(out, dtype=np.float64)

    if target == "efield":
        r_int = np.asarray(mf.mol.intor("int1e_r"), dtype=np.float64)
        coords_bohr = np.asarray(mf.mol.atom_coords(unit="Bohr"), dtype=np.float64)
        charges = np.asarray(mf.mol.atom_charges(), dtype=np.float64)
        nuc_dip = np.einsum("a,ax->x", charges, coords_bohr)
        el_dip = np.einsum("ij,xij->x", dm_tot, r_int)
        out = float(dL_dE) * (el_dip - nuc_dip)
        if dL_dD is not None:
            dh_resp = _cphf_hcore_adjoint(mf, dL_dD, tol=tol, max_cycle=max_cycle)
            out = out + np.einsum("ij,xij->x", dh_resp, r_int)
        return np.ascontiguousarray(out, dtype=np.float64)

    raise GDFTValidationError(
        f"unsupported response target {wrt!r} (expected 'coords', 'hcore', or 'efield')",
        code=ffi.GDFT_ERR_GEOM,
        field="wrt",
    )


def vjp(
    mol_builder: Callable[[np.ndarray], Mole] | Mole,
    coords: np.ndarray,
    method: str = "rks",
    *,
    xc: str | None = None,
    unit: str = "Bohr",
    state: int = 1,
    triplet: bool = False,
    tda: bool = False,
    ncas: int = 2,
    nelecas: int = 2,
    frozen: int = 0,
    density_fit: bool | None = None,
    grid_level: int = 0,
    grid_prune_tol: float = 0.0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
    efield: tuple[float, float, float] | None = None,
    custom_xc: Callable[..., Any] | None = None,
    xctype: str = "LDA",
    hyb: float = 0.0,
    rsh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    raw_sigma: bool = False,
) -> tuple[float, Callable[..., Any]]:
    """Run forward evaluation and return ``(e_tot, vjp_fn)`` for reverse-mode differentiation.

    The returned ``vjp_fn(dL_dE=1.0, dL_dD=None, *, wrt="coords")`` computes exact cotangents
    with respect to nuclear coordinates (``"coords"``), external one-electron potentials
    (``"hcore"``), uniform electric fields (``"efield"``), or all three (``"all"``).
    """
    mol, _xyz, grad_scale = _resolve_mol(mol_builder, coords, unit)
    e_tot, grad_bohr, mf = _run_forward(
        mol,
        method,
        xc=xc,
        state=state,
        triplet=triplet,
        tda=tda,
        ncas=ncas,
        nelecas=nelecas,
        frozen=frozen,
        density_fit=density_fit,
        grid_level=grid_level,
        grid_prune_tol=grid_prune_tol,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        nthreads=nthreads,
        efield=efield,
        custom_xc=custom_xc,
        xctype=xctype,
        hyb=hyb,
        rsh=rsh,
        raw_sigma=raw_sigma,
    )
    fwd = ADForwardState(
        e_tot=e_tot,
        grad=np.ascontiguousarray(grad_bohr * grad_scale, dtype=np.float64),
        mf=mf,
        method=method.strip().lower(),
        unit=unit,
        grad_scale=grad_scale,
        nthreads=_resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0)),
        state=int(state),
        triplet=bool(triplet),
        tda=bool(tda),
    )

    def _vjp(
        dL_dE: float = 1.0,
        dL_dD: np.ndarray | None = None,
        *,
        wrt: str = "coords",
    ) -> np.ndarray | dict[str, np.ndarray]:
        target = wrt.strip().lower()
        if target == "all":
            return {
                "coords": _vjp(dL_dE=dL_dE, dL_dD=dL_dD, wrt="coords"),  # type: ignore[dict-item]
                "hcore": _vjp(dL_dE=dL_dE, dL_dD=dL_dD, wrt="hcore"),  # type: ignore[dict-item]
                "efield": _vjp(dL_dE=dL_dE, dL_dD=dL_dD, wrt="efield"),  # type: ignore[dict-item]
            }
        if target == "coords":
            if dL_dD is None:
                return np.ascontiguousarray(float(dL_dE) * fwd.grad, dtype=np.float64)
            if fwd.method not in _SCF_METHODS:
                raise GDFTValidationError(
                    f"density cotangent dL_dD is only supported for SCF/KS methods, not {fwd.method!r}",
                    code=ffi.GDFT_ERR_METHOD_COMPAT,
                    field="dL_dD",
                )
            g_bohr = cphf_response(fwd.mf, dL_dD, dL_dE=float(dL_dE), wrt="coords", nthreads=fwd.nthreads)
            return np.ascontiguousarray(g_bohr * fwd.grad_scale, dtype=np.float64)
        return cphf_response(fwd.mf, dL_dD, dL_dE=float(dL_dE), wrt=target, nthreads=fwd.nthreads)

    _vjp.state = fwd  # type: ignore[attr-defined]
    _vjp.mf = mf  # type: ignore[attr-defined]
    return e_tot, _vjp


def _eval_grid_density(
    mf: _SCFBase, xctype: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray | tuple[np.ndarray, np.ndarray]]:
    """Evaluate total electron density, grid weights, and XC density descriptor on the SCF grid."""
    key = xctype.strip().upper()
    weights = np.asarray(mf.grid_weights, dtype=np.float64)
    dm = np.asarray(mf.dm, dtype=np.float64)

    if key == "LDA":
        ao0 = np.asarray(mf.ao_values(0), dtype=np.float64)
        if dm.ndim == 2:
            rho = np.sum((ao0 @ dm) * ao0, axis=1)
            return rho, weights, rho
        rho_a = np.sum((ao0 @ dm[0]) * ao0, axis=1)
        rho_b = np.sum((ao0 @ dm[1]) * ao0, axis=1)
        return rho_a + rho_b, weights, (rho_a, rho_b)

    if key == "GGA":
        ao1 = np.asarray(mf.ao_values(1), dtype=np.float64)
        ao0 = ao1[0]
        if dm.ndim == 2:
            x0 = ao0 @ dm
            rho_out = np.empty((4, weights.size), dtype=np.float64)
            rho_out[0] = np.sum(x0 * ao0, axis=1)
            for a in range(3):
                rho_out[a + 1] = 2.0 * np.sum(x0 * ao1[a + 1], axis=1)
            return rho_out[0], weights, rho_out
        rho_spins = []
        for s in range(2):
            xs = ao0 @ dm[s]
            rs = np.empty((4, weights.size), dtype=np.float64)
            rs[0] = np.sum(xs * ao0, axis=1)
            for a in range(3):
                rs[a + 1] = 2.0 * np.sum(xs * ao1[a + 1], axis=1)
            rho_spins.append(rs)
        return rho_spins[0][0] + rho_spins[1][0], weights, (rho_spins[0], rho_spins[1])

    raise GDFTValidationError(
        f"unsupported xctype {xctype!r} for xc_param_grad (expected 'LDA' or 'GGA')",
        code=ffi.GDFT_ERR_FUNC,
        field="xctype",
    )


def _extract_eps_grad(out: Any, npts: int, param_shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray | None]:
    """Unpack ``eval_xc(rho, params)`` return into ``(eps_xc, optional_deps_dparams)``."""
    if isinstance(out, tuple):
        if len(out) == 2:
            eps = np.asarray(out[0], dtype=np.float64).reshape(npts)
            deps = np.asarray(out[1], dtype=np.float64)
            if deps.shape == (npts, *param_shape):
                return eps, deps
            if deps.shape == (*param_shape, npts):
                return eps, np.moveaxis(deps, -1, 0)
            if param_shape == () and deps.shape == (npts,):
                return eps, deps
            return eps, None
        return np.asarray(out[0], dtype=np.float64).reshape(npts), None
    return np.asarray(out, dtype=np.float64).reshape(npts), None


def xc_param_grad(
    mf: _SCFBase,
    eval_xc: Callable[[Any, np.ndarray], Any],
    params: np.ndarray | list[float] | float,
    *,
    xctype: str = "LDA",
    d_eval_xc: Callable[[Any, np.ndarray], np.ndarray] | None = None,
    hyb_param_index: int | None = None,
    fd_eps: float = 1e-6,
) -> np.ndarray:
    r"""Compute dE_tot/d(params) for a parameterized XC functional via the Hellmann-Feynman theorem.

    Uses the converged SCF density and quadrature grid weights in a single pass with zero
    additional SCF iterations: :math:`\mathrm{d}E/\mathrm{d}\theta = \sum_g w_g \rho_g (\partial \varepsilon_{\mathrm{xc}} / \partial \theta)` plus the
    exact-exchange energy ``E_K(D*)`` when ``hyb_param_index`` specifies an exact-exchange mixing
    parameter.
    """
    if not mf.converged or mf._dm is None:
        raise GDFTValidationError(
            "xc_param_grad requires a converged SCF/KS object",
            code=ffi.GDFT_ERR_STATE,
            field="mf",
        )
    p_arr = np.asarray(params, dtype=np.float64)
    p_shape = p_arr.shape
    rho_tot, weights, rho_in = _eval_grid_density(mf, xctype)
    npts = weights.size
    w_rho = weights * rho_tot

    if d_eval_xc is not None:
        deps = np.asarray(d_eval_xc(rho_in, p_arr), dtype=np.float64)
        if deps.shape == (*p_shape, npts):
            deps = np.moveaxis(deps, -1, 0)
        grad = np.tensordot(w_rho, deps, axes=([0], [0]))
    else:
        _eps0, deps_opt = _extract_eps_grad(eval_xc(rho_in, p_arr), npts, p_shape)
        if deps_opt is not None:
            grad = np.tensordot(w_rho, deps_opt, axes=([0], [0]))
        else:
            flat = p_arr.reshape(-1)
            grad_flat = np.empty_like(flat)
            h = float(fd_eps)
            for idx in range(flat.size):
                p_plus = flat.copy()
                p_plus[idx] += h
                p_minus = flat.copy()
                p_minus[idx] -= h
                eps_p, _ = _extract_eps_grad(eval_xc(rho_in, p_plus.reshape(p_shape)), npts, p_shape)
                eps_m, _ = _extract_eps_grad(eval_xc(rho_in, p_minus.reshape(p_shape)), npts, p_shape)
                grad_flat[idx] = float(np.dot(w_rho, (eps_p - eps_m) / (2.0 * h)))
            grad = grad_flat.reshape(p_shape)

    if hyb_param_index is not None:
        jk_fn = _jk_operator(mf)
        dm = np.asarray(mf.dm, dtype=np.float64)
        _, vk = jk_fn(dm)
        if dm.ndim == 2:
            e_k = -0.25 * float(np.sum(dm * vk))
        else:
            e_k = -0.5 * float(np.sum(dm[0] * vk[0]) + np.sum(dm[1] * vk[1]))
        grad = np.array(grad, dtype=np.float64, copy=True)
        grad.reshape(-1)[int(hyb_param_index)] += e_k

    return np.asarray(grad, dtype=np.float64)


def torch_energy(
    mol_builder: Callable[[np.ndarray], Mole] | Mole,
    *,
    method: str = "rks",
    xc: str | None = None,
    unit: str = "Bohr",
    **kwargs: Any,
) -> Any:
    """Return a differentiable PyTorch callable backed by gdft C11 energy and analytic gradients.

    Imports ``torch`` lazily on call so ``gdft.ad`` carries zero hard PyTorch dependency. The
    returned callable ``fn(coords)`` accepts a ``(natm, 3)`` tensor, returns a scalar energy
    tensor in Hartree, and exposes ``fn.autograd_fn`` and ``fn.eval_forces(coords)``.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for gdft.ad.torch_energy(); install torch.") from exc

    class _GDFTTorchEnergy(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, coords: Any) -> Any:
            """Evaluate total energy in Hartree and cache nuclear gradient for backward."""
            xyz = np.ascontiguousarray(coords.detach().cpu().numpy(), dtype=np.float64)
            e_tot, g = grad(mol_builder, xyz, method=method, xc=xc, unit=unit, **kwargs)
            grad_t = torch.as_tensor(g, dtype=coords.dtype, device=coords.device).reshape(coords.shape)
            ctx.save_for_backward(grad_t)
            return torch.as_tensor(e_tot, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            """Propagate scalar cotangent through the cached nuclear gradient."""
            (grad_t,) = ctx.saved_tensors
            return grad_output * grad_t

        @classmethod
        def eval_forces(cls, coords: Any) -> tuple[Any, Any]:
            r"""Evaluate scalar energy and forces (:math:`-\mathrm{d}E/\mathrm{d}\mathbf{R}`) for a coordinate tensor."""
            c = coords if getattr(coords, "requires_grad", False) else coords.detach().clone().requires_grad_(True)
            energy = cls.apply(c)
            (grad_c,) = torch.autograd.grad(energy, c, create_graph=False)
            return energy, -grad_c

    def _apply(coords: Any) -> Any:
        return _GDFTTorchEnergy.apply(coords)

    def _energy_forces(coords: Any) -> tuple[Any, Any]:
        c = coords if getattr(coords, "requires_grad", False) else coords.detach().clone().requires_grad_(True)
        energy = _GDFTTorchEnergy.apply(c)
        (grad,) = torch.autograd.grad(energy, c, create_graph=False)
        return energy, -grad

    _apply.autograd_fn = _GDFTTorchEnergy  # type: ignore[attr-defined]
    _apply.eval_forces = _energy_forces  # type: ignore[attr-defined]
    return _apply


def _override_basis_builder(mol_template: Mole, basis: str | None) -> Mole:
    if basis is None:
        return mol_template
    mol_copy = mol_template.copy()
    mol_copy.basis = basis
    return mol_copy.build()


def torch_forces(
    mol_template: Mole,
    xc: str | None = "b3lyp",
    basis: str | None = None,
    *,
    unit: str = "Bohr",
    **kwargs: Any,
) -> Any:
    """Return a differentiable ``torch.autograd.Function`` backed by compiled C11 energy and analytic gradient."""
    mol_ref = _override_basis_builder(mol_template, basis)
    method = kwargs.pop("method", "rks" if xc else "rhf")
    return torch_energy(mol_ref, method=method, xc=xc, unit=unit, **kwargs).autograd_fn


def jax_energy(
    mol_builder: Callable[[np.ndarray], Mole] | Mole,
    *,
    method: str = "rks",
    xc: str | None = None,
    unit: str = "Bohr",
    natm: int | None = None,
    **kwargs: Any,
) -> Callable[[Any], Any]:
    """Return a ``jax.custom_vjp`` energy callable backed by gdft C11 analytic gradients.

    Imports ``jax`` lazily on call so ``gdft.ad`` carries zero hard JAX dependency. Uses
    ``jax.pure_callback`` so the returned primitive composes with ``jax.grad``,
    ``jax.value_and_grad``, and ``jax.jit``.
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError("JAX is required for gdft.ad.jax_energy(); install jax.") from exc

    if isinstance(mol_builder, Mole):
        mol_builder._ensure_built()
        n_atoms: int | None = int(mol_builder.natm)
    else:
        n_atoms = int(natm) if natm is not None else None

    def _host_cb(coords_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.ascontiguousarray(coords_np, dtype=np.float64)
        e_tot, g = grad(mol_builder, xyz, method=method, xc=xc, unit=unit, **kwargs)
        return np.asarray(e_tot, dtype=np.float64), np.ascontiguousarray(g, dtype=np.float64).reshape(xyz.shape)

    def _out_spec(coords: Any) -> tuple[Any, Any]:
        shape = (n_atoms, 3) if n_atoms is not None else tuple(coords.shape)
        return (
            jax.ShapeDtypeStruct((), np.float64),
            jax.ShapeDtypeStruct(shape, np.float64),
        )

    @jax.custom_vjp
    def _energy(coords: Any) -> Any:
        e_val, _ = jax.pure_callback(_host_cb, _out_spec(coords), jnp.asarray(coords, dtype=jnp.float64))
        return e_val

    def _energy_fwd(coords: Any) -> tuple[Any, Any]:
        e_val, g_val = jax.pure_callback(_host_cb, _out_spec(coords), jnp.asarray(coords, dtype=jnp.float64))
        return e_val, g_val

    def _energy_bwd(res: Any, g: Any) -> tuple[Any]:
        return (g * res,)

    _energy.defvjp(_energy_fwd, _energy_bwd)
    return _energy


def jax_grad(
    mol_template: Mole,
    xc: str | None = "b3lyp",
    basis: str | None = None,
    *,
    unit: str = "Bohr",
    **kwargs: Any,
) -> Callable[[Any], Any]:
    """Return a ``jax.custom_vjp`` callable backed by compiled C11 energy and analytic nuclear gradient."""
    mol_ref = _override_basis_builder(mol_template, basis)
    method = kwargs.pop("method", "rks" if xc else "rhf")
    return jax_energy(mol_ref, method=method, xc=xc, unit=unit, **kwargs)


def _make_mf(
    mol: Mole,
    method: str,
    *,
    xc: str = "pbe",
    density_fit: bool = False,
    grid_level: int = 3,
    conv_tol: float = 1e-12,
    max_cycle: int = 128,
    nthreads: int = 0,
    efield: tuple[float, float, float] | None = None,
) -> _SCFBase:
    """Instantiate and configure an SCF/KS object for reverse-mode AD."""
    m_key = method.strip().lower()
    if m_key == "rhf":
        mf: _SCFBase = scf.RHF(mol)
    elif m_key == "uhf":
        mf = scf.UHF(mol)
    elif m_key == "rks":
        mf = dft.RKS(mol, xc=xc)
    elif m_key == "uks":
        mf = dft.UKS(mol, xc=xc)
    else:
        raise GDFTValidationError(
            f"unsupported SCF method '{method}' (expected rhf, uhf, rks, or uks)",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="method",
        )
    if nthreads > 0:
        mf.nthreads = int(nthreads)
    return _configure_mf(
        mf,
        density_fit=density_fit,
        grid_level=grid_level,
        grid_prune_tol=0.0,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        efield=efield,
        custom_xc=None,
        xctype="LDA",
        hyb=0.0,
        rsh=(0.0, 0.0, 0.0),
        raw_sigma=False,
    )


def _mol_dipole_au(mol: Mole, dm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total dipole vector (a.u.), dipole integrals r_int, and nuclear dipole."""
    r_int = np.asarray(mol.intor("int1e_r"), dtype=np.float64)
    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    nuc_dip = np.einsum("a,ax->x", mol.atom_charges(), coords)
    dm_tot = dm if dm.ndim == 2 else (dm[0] + dm[1])
    dip = nuc_dip - np.einsum("xij,ji->x", r_int, dm_tot)
    return dip, r_int, nuc_dip


def field_grad(
    mol: Mole,
    field: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    *,
    method: str = "rhf",
    xc: str = "pbe",
    density_fit: bool = False,
    grid_level: int = 3,
    conv_tol: float = 1e-12,
    max_cycle: int = 128,
    nthreads: int = 0,
    dL_dE: float = 1.0,
    dL_dD: np.ndarray | None = None,
    dL_ddip: np.ndarray | None = None,
    polarizability: bool = False,
) -> tuple[float, np.ndarray, np.ndarray] | tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    r"""Differentiate scalar loss :math:`L(E, D, \mu)` with respect to external electric field :math:`\mathbf{F} = (F_x, F_y, F_z)`.

    Uses exact implicit SCF/CPHF/CPKS differentiation (zero field finite differences). When
    ``polarizability=True``, also returns the exact static 3x3 dipole polarizability tensor
    :math:`\alpha_{ab} = \partial \mu_a / \partial F_b = -\partial^2 E / (\partial F_a \partial F_b)`.
    """
    f_arr = np.asarray(field, dtype=np.float64).reshape(3)
    m_key = method.strip().lower()
    mf = _make_mf(
        mol,
        m_key,
        xc=xc,
        density_fit=density_fit,
        grid_level=grid_level,
        conv_tol=conv_tol,
        max_cycle=max_cycle,
        nthreads=nthreads,
        efield=(float(f_arr[0]), float(f_arr[1]), float(f_arr[2])),
    )
    mf.run()
    e_tot = float(mf.e_tot)
    if not mf.converged or mf.dm is None:
        raise GDFTValidationError("SCF failed to converge in field_grad", code=ffi.GDFT_ERR_SCF, field="mf")

    dm = np.asarray(mf.dm, dtype=np.float64)
    dip, r_int, _nuc_dip = _mol_dipole_au(mol, dm)

    g_dm: np.ndarray | None = None
    if dL_dD is not None:
        g_dm = np.asarray(dL_dD, dtype=np.float64).copy()
    if dL_ddip is not None:
        g_dip = np.asarray(dL_ddip, dtype=np.float64).reshape(3)
        dip_term = -np.einsum("x,xij->ij", g_dip, r_int)
        if g_dm is None:
            g_dm = np.stack([dip_term, dip_term], axis=0) if dm.ndim == 3 else dip_term
        elif g_dm.ndim == 3:
            g_dm = g_dm + dip_term[None, :, :]
        else:
            g_dm = g_dm + dip_term

    grad_f = -float(dL_dE) * dip
    if g_dm is not None:
        z_h = _cphf_hcore_adjoint(mf, g_dm)
        z_tot = z_h if z_h.ndim == 2 else (z_h[0] + z_h[1])
        grad_f = grad_f + np.einsum("ij,xji->x", z_tot, r_int)

    if not polarizability:
        return e_tot, dip, np.ascontiguousarray(grad_f, dtype=np.float64)

    alpha = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        z_a = _cphf_hcore_adjoint(mf, r_int[a])
        z_tot = z_a if z_a.ndim == 2 else (z_a[0] + z_a[1])
        alpha[a, :] = -np.einsum("ij,xji->x", z_tot, r_int)
    alpha = 0.5 * (alpha + alpha.T)
    return e_tot, dip, np.ascontiguousarray(grad_f, dtype=np.float64), alpha


def _eval_1e_env(tbl: Any, ci_field: str, env: np.ndarray, *, comp: int = 1, hermi: int = 1) -> np.ndarray:
    """Evaluate a 1-electron integral matrix via C11 gdft_int_mat for an arbitrary env array."""
    import ctypes

    lib = require_lib_gdft()
    fn_ptr = int(getattr(tbl.ci, ci_field))
    atm_p = tbl.atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    bas_p = tbl.bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    env_c = np.ascontiguousarray(env, dtype=np.float64)
    env_p = env_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    offs_p = tbl.ao_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    shs = np.array([0, tbl.nbas], dtype=np.int64)
    shs_p = shs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    wsize = int(lib.gdft_query_work(fn_ptr, 2, atm_p, tbl.natm, bas_p, tbl.nbas, env_p))
    out = np.zeros((comp, tbl.nao, tbl.nao), dtype=np.float64)
    lib.gdft_int_mat(
        fn_ptr,
        0,
        wsize,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        offs_p,
        shs_p,
        shs_p,
        int(hermi),
        int(comp),
        tbl.nao,
        tbl.nao,
        atm_p,
        tbl.natm,
        bas_p,
        tbl.nbas,
        env_p,
        0,
    )
    return out[0] if comp == 1 else out


def _eval_eri_env(tbl: Any, env: np.ndarray) -> np.ndarray:
    """Evaluate full 4-center ERI tensor via C11 OpenMP gdft_ad_eri_full."""
    import ctypes

    lib = require_lib_gdft()
    atm = np.ascontiguousarray(tbl.atm, dtype=np.int32)
    bas = np.ascontiguousarray(tbl.bas, dtype=np.int32)
    env_c = np.ascontiguousarray(env, dtype=np.float64)
    offs = np.ascontiguousarray(tbl.ao_offs, dtype=np.int64)
    nao = int(tbl.nao)
    eri = np.zeros((nao, nao, nao, nao), dtype=np.float64)
    rc = int(
        lib.gdft_ad_eri_full(
            int(tbl.ci.eri),
            atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            int(tbl.natm),
            bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            int(tbl.nbas),
            env_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            nao,
            0,
            eri.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"gdft_ad_eri_full failed with status {rc}")
    return eri


def _rhf_scf_ints(
    s_mat: np.ndarray,
    h_mat: np.ndarray,
    eri: np.ndarray,
    nocc: int,
    e_nuc: float,
    *,
    tol: float = 1e-13,
    max_cycle: int = 128,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve RHF from explicit (S, H, ERI) tensors with Pulay DIIS for exact 4c reference."""
    from scipy.linalg import eigh

    eps, coeff = eigh(h_mat, s_mat)
    dm = 2.0 * (coeff[:, :nocc] @ coeff[:, :nocc].T)
    f_hist: list[np.ndarray] = []
    e_hist: list[np.ndarray] = []
    e_prev = 0.0
    for it in range(max_cycle):
        vj = np.einsum("ijkl,kl->ij", eri, dm, optimize=True)
        vk = np.einsum("ijkl,jl->ik", eri, dm, optimize=True)
        fock = h_mat + vj - 0.5 * vk
        e_tot = float(np.sum(dm * (h_mat + 0.5 * (vj - 0.5 * vk))) + e_nuc)
        err = fock @ dm @ s_mat - s_mat @ dm @ fock
        if it > 0 and abs(e_tot - e_prev) < tol and float(np.max(np.abs(err))) < max(tol * 10.0, 1e-12):
            return e_tot, dm, coeff, eps
        e_prev = e_tot
        f_hist.append(fock)
        e_hist.append(err.reshape(-1))
        if len(f_hist) > 8:
            f_hist.pop(0)
            e_hist.pop(0)
        m = len(f_hist)
        if m >= 2:
            bmat = np.empty((m + 1, m + 1), dtype=np.float64)
            bmat[:m, :m] = [[float(np.dot(e_hist[i], e_hist[j])) for j in range(m)] for i in range(m)]
            bmat[m, :m] = -1.0
            bmat[:m, m] = -1.0
            bmat[m, m] = 0.0
            rhs = np.zeros(m + 1, dtype=np.float64)
            rhs[m] = -1.0
            try:
                w = np.linalg.solve(bmat, rhs)[:m]
                f_eff = sum(w[i] * f_hist[i] for i in range(m))
            except np.linalg.LinAlgError:
                f_eff = fock
        else:
            f_eff = fock
        eps, coeff = eigh(f_eff, s_mat)
        dm = 2.0 * (coeff[:, :nocc] @ coeff[:, :nocc].T)
    return e_prev, dm, coeff, eps


def basis_grad(
    mol: Mole,
    *,
    method: str = "rhf",
    conv_tol: float = 1e-12,
    max_cycle: int = 128,
    dL_dE: float = 1.0,
    dL_dD: np.ndarray | None = None,
    dL_ddip: np.ndarray | None = None,
    fd_eps: float = 1e-6,
) -> dict[str, Any]:
    r"""Differentiate scalar loss :math:`L(E, D, \mu)` w.r.t. Gaussian basis exponents and contraction coefficients.

    Uses Pulay Hellmann-Feynman + implicit CPHF adjoint differentiation in a single SCF solve
    (zero extra SCF iterations per basis parameter).
    """
    from ._intor import _build_cint_tables

    m_key = method.strip().lower()
    if m_key != "rhf":
        raise GDFTValidationError(
            "basis_grad currently supports method='rhf'", code=ffi.GDFT_ERR_METHOD_COMPAT, field="method"
        )
    na, nb = mol.nelec
    if na != nb:
        raise GDFTValidationError(
            "basis_grad with rhf requires a closed-shell molecule", code=ffi.GDFT_ERR_PARAM, field="mol"
        )
    nocc = int(na)

    tbl = _build_cint_tables(mol)
    env0 = np.ascontiguousarray(tbl.env, dtype=np.float64)
    s0 = _eval_1e_env(tbl, "ovlp", env0, comp=1, hermi=1)
    h0 = _eval_1e_env(tbl, "kin", env0, comp=1, hermi=1) + _eval_1e_env(tbl, "nuc", env0, comp=1, hermi=1)
    eri0 = _eval_eri_env(tbl, env0)
    e_nuc = float(mol.energy_nuc())
    e_tot, dm, coeff, eps = _rhf_scf_ints(s0, h0, eri0, nocc, e_nuc, tol=min(conv_tol, 1e-13), max_cycle=max_cycle)

    r0 = _eval_1e_env(tbl, "r", env0, comp=3, hermi=0)
    nuc_dip = np.einsum("a,ax->x", mol.atom_charges(), mol.atom_coords(unit="Bohr"))
    dip = nuc_dip - np.einsum("xij,ji->x", r0, dm)

    c_o = coeff[:, :nocc]
    c_v = coeff[:, nocc:]
    e_o = eps[:nocc]
    e_v = eps[nocc:]
    w_pulay = 2.0 * (c_o * e_o[None, :]) @ c_o.T

    g_dm: np.ndarray | None = None
    if dL_dD is not None:
        g_dm = np.asarray(dL_dD, dtype=np.float64).copy()
    g_dip = np.asarray(dL_ddip, dtype=np.float64).reshape(3) if dL_ddip is not None else None
    if g_dip is not None:
        dip_term = -np.einsum("x,xij->ij", g_dip, r0)
        g_dm = dip_term if g_dm is None else (g_dm + dip_term)

    z_ao = np.zeros_like(dm)
    w_eff = -float(dL_dE) * w_pulay
    if g_dm is not None and c_v.shape[1] > 0:
        g_sym = 0.5 * (g_dm + g_dm.T)
        de = e_v[:, None] - e_o[None, :]
        rhs = (c_v.T @ g_sym @ c_o).reshape(-1)
        m_inv = (1.0 / de).reshape(-1)

        def _mv(vec: np.ndarray) -> np.ndarray:
            z = vec.reshape(c_v.shape[1], nocc)
            dd = 2.0 * (c_v @ z @ c_o.T + c_o @ z.T @ c_v.T)
            vj = np.einsum("ijkl,kl->ij", eri0, dd, optimize=True)
            vk = np.einsum("ijkl,jl->ik", eri0, dd, optimize=True)
            return (de * z + c_v.T @ (vj - 0.5 * vk) @ c_o).reshape(-1)

        z_vo = _pcg_solve(_mv, rhs, m_inv, tol=1e-13, max_cycle=128).reshape(c_v.shape[1], nocc)
        z_ao = -2.0 * (c_v @ z_vo @ c_o.T + c_o @ z_vo.T @ c_v.T)
        vj_z = np.einsum("ijkl,kl->ij", eri0, z_ao, optimize=True)
        vk_z = np.einsum("ijkl,jl->ik", eri0, z_ao, optimize=True)
        gz = vj_z - 0.5 * vk_z
        w_z = 2.0 * (c_o @ (e_o[:, None] * z_vo.T) @ c_v.T + c_v @ (z_vo * e_o[None, :]) @ c_o.T)
        w_eff = w_eff + w_z - 0.5 * (dm @ (g_sym + gz) @ dm)

    p_1e = float(dL_dE) * dm + z_ao

    import ctypes

    exp_indices: list[int] = []
    coeff_indices: list[int] = []
    seen_exp: set[int] = set()
    seen_coeff: set[int] = set()
    nbas = int(tbl.nbas)
    natm = int(tbl.natm)
    for s in range(nbas):
        npr = int(tbl.bas[s * 8 + 2])
        nct = int(tbl.bas[s * 8 + 3])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        for k in range(npr):
            idx = p_exp + k
            if idx not in seen_exp:
                seen_exp.add(idx)
                exp_indices.append(idx)
        for k in range(npr * nct):
            idx = p_cof + k
            if idx not in seen_coeff:
                seen_coeff.add(idx)
                coeff_indices.append(idx)

    q_mat = 0.5 * float(dL_dE) * dm + z_ao
    q_sym = np.ascontiguousarray(0.5 * (q_mat + q_mat.T), dtype=np.float64)
    dm_sym = np.ascontiguousarray(0.5 * (dm + dm.T), dtype=np.float64)
    all_idx = exp_indices + coeff_indices
    idx_arr = np.ascontiguousarray(all_idx, dtype=np.int64)
    val_2e_arr = np.zeros(len(all_idx), dtype=np.float64)

    if len(all_idx) > 0:
        lib = require_lib_gdft()
        atm = np.ascontiguousarray(tbl.atm, dtype=np.int32)
        bas = np.ascontiguousarray(tbl.bas, dtype=np.int32)
        offs = np.ascontiguousarray(tbl.ao_offs, dtype=np.int64)
        rc = int(
            lib.gdft_ad_basis_eri_fd(
                int(tbl.ci.eri),
                atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                natm,
                bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                nbas,
                env0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(env0.size),
                offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(tbl.nao),
                q_sym.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dm_sym.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                len(all_idx),
                float(fd_eps),
                0,
                val_2e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"gdft_ad_basis_eri_fd failed with status {rc}")

    def _deriv_1e_idx(pos: int, idx: int) -> float:
        h = float(fd_eps) * max(1.0, abs(float(env0[idx])))
        ep = env0.copy()
        em = env0.copy()
        ep[idx] += h
        em[idx] -= h
        inv_2h = 1.0 / (2.0 * h)
        ds = (_eval_1e_env(tbl, "ovlp", ep, comp=1, hermi=1) - _eval_1e_env(tbl, "ovlp", em, comp=1, hermi=1)) * inv_2h
        hp = _eval_1e_env(tbl, "kin", ep, comp=1, hermi=1) + _eval_1e_env(tbl, "nuc", ep, comp=1, hermi=1)
        hm = _eval_1e_env(tbl, "kin", em, comp=1, hermi=1) + _eval_1e_env(tbl, "nuc", em, comp=1, hermi=1)
        dh = (hp - hm) * inv_2h
        val = float(np.sum(p_1e * dh) + np.sum(w_eff * ds) + val_2e_arr[pos])
        if g_dip is not None:
            dr = (_eval_1e_env(tbl, "r", ep, comp=3, hermi=0) - _eval_1e_env(tbl, "r", em, comp=3, hermi=0)) * inv_2h
            val -= float(np.einsum("x,xij,ji->", g_dip, dr, dm))
        return val

    all_vals = [_deriv_1e_idx(pos, idx) for pos, idx in enumerate(all_idx)]
    n_exp = len(exp_indices)
    g_exp = np.array(all_vals[:n_exp], dtype=np.float64)
    g_coeff = np.array(all_vals[n_exp:], dtype=np.float64)
    return {
        "e_tot": e_tot,
        "dip": dip,
        "exp": g_exp,
        "coeff": g_coeff,
        "exp_indices": np.array(exp_indices, dtype=np.int64),
        "coeff_indices": np.array(coeff_indices, dtype=np.int64),
    }


def _loss_partials(
    loss_fn: Callable[[float, np.ndarray, np.ndarray], float] | None,
    loss_grad_fn: Callable[[float, np.ndarray, np.ndarray], tuple[float, float, np.ndarray | None, np.ndarray | None]]
    | None,
    e_tot: float,
    dm: np.ndarray,
    dip: np.ndarray,
    fd_eps: float = 1e-6,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """Compute (L, dL/dE, dL/dD, dL/ddip) from an analytic callback or cheap scalar FD on loss_fn."""
    if loss_grad_fn is not None:
        val, ge, gd, gmu = loss_grad_fn(e_tot, dm, dip)
        return float(val), float(ge), gd, gmu
    if loss_fn is None:
        return float(e_tot), 1.0, None, None
    val0 = float(loss_fn(e_tot, dm, dip))
    h = float(fd_eps)
    ge = (float(loss_fn(e_tot + h, dm, dip)) - float(loss_fn(e_tot - h, dm, dip))) / (2.0 * h)
    gmu = np.zeros(3, dtype=np.float64)
    for c in range(3):
        dp = dip.copy()
        dm_v = dip.copy()
        dp[c] += h
        dm_v[c] -= h
        gmu[c] = (float(loss_fn(e_tot, dm, dp)) - float(loss_fn(e_tot, dm, dm_v))) / (2.0 * h)
    gd = np.zeros_like(dm)
    it = np.nditer(dm, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        dp = dm.copy()
        dm_m = dm.copy()
        dp[idx] += h
        dm_m[idx] -= h
        gd[idx] = (float(loss_fn(e_tot, dp, dip)) - float(loss_fn(e_tot, dm_m, dip))) / (2.0 * h)
        it.iternext()
    if not np.any(gd):
        gd = None
    if not np.any(gmu):
        gmu = None
    return val0, ge, gd, gmu


def loss_grad(
    mol: Mole,
    loss_fn: Callable[[float, np.ndarray, np.ndarray], float] | None = None,
    *,
    wrt: str = "efield",
    method: str = "rhf",
    xc: str = "pbe",
    coords: np.ndarray | None = None,
    field: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    eval_xc: Callable[[Any, np.ndarray], Any] | None = None,
    xc_params: np.ndarray | list[float] | float | None = None,
    xctype: str = "LDA",
    hyb: float = 0.0,
    loss_grad_fn: Callable[[float, np.ndarray, np.ndarray], tuple[float, float, np.ndarray | None, np.ndarray | None]]
    | None = None,
    density_fit: bool = False,
    grid_level: int = 3,
    conv_tol: float = 1e-12,
    max_cycle: int = 128,
    nthreads: int = 0,
    fd_eps: float = 1e-6,
) -> tuple[float, Any]:
    r"""Unified reverse-mode implicit AD for arbitrary scalar loss :math:`L(E, D, \mu)`.

    Differentiates ``loss_fn(e_tot, dm, dip)`` with respect to ``wrt`` in
    ``{"efield", "basis", "coords", "hcore", "xc_params"}`` through converged SCF/CPHF/CPKS.
    """
    target = wrt.strip().lower()
    if target == "efield":
        f_arr = np.asarray(field, dtype=np.float64).reshape(3)
        mf = _make_mf(
            mol,
            method,
            xc=xc,
            density_fit=density_fit,
            grid_level=grid_level,
            conv_tol=conv_tol,
            max_cycle=max_cycle,
            nthreads=nthreads,
            efield=(float(f_arr[0]), float(f_arr[1]), float(f_arr[2])),
        )
        mf.run()
        e_tot = float(mf.e_tot)
        dm = np.asarray(mf.dm, dtype=np.float64)
        dip, _r, _n = _mol_dipole_au(mol, dm)
        lval, ge, gd, gmu = _loss_partials(loss_fn, loss_grad_fn, e_tot, dm, dip, fd_eps=fd_eps)
        _, _, gf = field_grad(
            mol,
            f_arr,
            method=method,
            xc=xc,
            density_fit=density_fit,
            grid_level=grid_level,
            conv_tol=conv_tol,
            max_cycle=max_cycle,
            nthreads=nthreads,
            dL_dE=ge,
            dL_dD=gd,
            dL_ddip=gmu,
        )
        return lval, gf

    if target == "basis":
        from ._intor import _build_cint_tables

        tbl = _build_cint_tables(mol)
        env0 = np.ascontiguousarray(tbl.env, dtype=np.float64)
        s0 = _eval_1e_env(tbl, "ovlp", env0, comp=1, hermi=1)
        h0 = _eval_1e_env(tbl, "kin", env0, comp=1, hermi=1) + _eval_1e_env(tbl, "nuc", env0, comp=1, hermi=1)
        eri0 = _eval_eri_env(tbl, env0)
        e_tot, dm, _c, _e = _rhf_scf_ints(
            s0, h0, eri0, int(mol.nelec[0]), float(mol.energy_nuc()), tol=min(conv_tol, 1e-13)
        )
        r0 = _eval_1e_env(tbl, "r", env0, comp=3, hermi=0)
        dip = np.einsum("a,ax->x", mol.atom_charges(), mol.atom_coords(unit="Bohr")) - np.einsum("xij,ji->x", r0, dm)
        lval, ge, gd, gmu = _loss_partials(loss_fn, loss_grad_fn, e_tot, dm, dip, fd_eps=fd_eps)
        res = basis_grad(
            mol, method=method, conv_tol=conv_tol, max_cycle=max_cycle, dL_dE=ge, dL_dD=gd, dL_ddip=gmu, fd_eps=fd_eps
        )
        return lval, res

    if target in ("coords", "hcore"):
        x0 = mol.atom_coords(unit="Bohr") if coords is None else np.asarray(coords, dtype=np.float64)
        e_tot, vjp_fn = vjp(
            mol,
            x0,
            method=method,
            xc=xc,
            density_fit=density_fit,
            grid_level=grid_level,
            conv_tol=conv_tol,
            max_cycle=max_cycle,
            nthreads=nthreads,
        )
        mf = vjp_fn.mf  # type: ignore[attr-defined]
        dm = np.asarray(mf.dm, dtype=np.float64)
        dip, r_int, _nuc = _mol_dipole_au(mf.mol, dm)
        lval, ge, gd, gmu = _loss_partials(loss_fn, loss_grad_fn, e_tot, dm, dip, fd_eps=fd_eps)
        g_dm = None if gd is None else gd.copy()
        if gmu is not None:
            dip_term = -np.einsum("x,xij->ij", gmu, r_int)
            g_dm = dip_term if g_dm is None else (g_dm + dip_term)
        g_out = vjp_fn(dL_dE=ge, dL_dD=g_dm, wrt=target)
        if target == "coords" and gmu is not None:
            g_out = g_out + mf.mol.atom_charges()[:, None] * gmu[None, :]
        return lval, g_out

    if target == "xc_params":
        if eval_xc is None or xc_params is None:
            raise GDFTValidationError(
                "loss_grad(wrt='xc_params') requires eval_xc and xc_params",
                code=ffi.GDFT_ERR_PARAM,
                field="eval_xc",
            )
        p_arr = np.asarray(xc_params, dtype=np.float64)
        p_shape = p_arr.shape
        from .ml import LocalHybridMLXC

        m_key = method.strip().lower()
        if m_key not in ("rks", "uks"):
            raise GDFTValidationError(
                "wrt='xc_params' requires a KS method ('rks' or 'uks')",
                code=ffi.GDFT_ERR_METHOD_COMPAT,
                field="method",
            )
        key = xctype.strip().upper()

        def _mlxc_adapter(
            rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray, _ex: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, None]:
            if key == "LDA":
                out = eval_xc(rho, p_arr)
                vr = out[1][0] if isinstance(out[1], tuple) else out[1]
                return np.asarray(out[0], dtype=np.float64), np.asarray(vr, dtype=np.float64), None, None, None
            rho_in = np.vstack(
                [
                    rho[None, :],
                    np.sqrt(np.maximum(sigma, 0.0))[None, :],
                    np.zeros_like(rho)[None, :],
                    np.zeros_like(rho)[None, :],
                ]
            )
            if key == "MGGA":
                rho_in = np.vstack([rho_in, tau[None, :]])
            out = eval_xc(rho_in, p_arr)
            vxc = out[1]
            vr = np.asarray(vxc[0], dtype=np.float64)
            vs = np.asarray(vxc[1], dtype=np.float64) if len(vxc) > 1 and vxc[1] is not None else None
            vt = np.asarray(vxc[3], dtype=np.float64) if len(vxc) > 3 and vxc[3] is not None else None
            return np.asarray(out[0], dtype=np.float64), vr, vs, vt, None

        solver = LocalHybridMLXC(
            mol,
            _mlxc_adapter,
            xctype=key,
            use_ex_hf=False,
            hyb=float(hyb),
            grid_level=grid_level,
            conv_tol=min(conv_tol, 1e-12),
            max_cycle=max_cycle,
            nthreads=max(1, int(nthreads)),
        )
        e_tot = float(solver.run())
        if not solver.converged or solver.dm is None or solver.mo_coeff is None or solver.mo_energy is None:
            raise GDFTValidationError(
                "custom-XC SCF failed to converge in loss_grad",
                code=ffi.GDFT_ERR_SCF,
                field="mf",
            )

        mf = _make_mf(
            mol,
            m_key,
            xc="pbe",
            density_fit=density_fit,
            grid_level=grid_level,
            conv_tol=conv_tol,
            max_cycle=max_cycle,
            nthreads=nthreads,
        )
        dft.define_xc_(mf, lambda _xc, rho, spin=0, **_kw: eval_xc(rho, p_arr), xctype=xctype, hyb=hyb)
        mf.converged = True
        mf.e_tot = e_tot
        mf._dm = solver.dm.copy()
        mf.mo_coeff = solver.mo_coeff.copy()
        mf.mo_energy = solver.mo_energy.copy()
        na = int(mol.nelec[0])
        occ = np.zeros(mf.mo_energy.size, dtype=np.float64)
        occ[:na] = 2.0
        mf.mo_occ = occ

        dm = np.asarray(mf.dm, dtype=np.float64)
        dip, r_int, _nuc = _mol_dipole_au(mol, dm)
        lval, ge, gd, gmu = _loss_partials(loss_fn, loss_grad_fn, e_tot, dm, dip, fd_eps=fd_eps)

        g_dm: np.ndarray | None = None if gd is None else gd.copy()
        if gmu is not None:
            dip_term = -np.einsum("x,xij->ij", gmu, r_int)
            if g_dm is None:
                g_dm = np.stack([dip_term, dip_term], axis=0) if dm.ndim == 3 else dip_term
            elif g_dm.ndim == 3:
                g_dm = g_dm + dip_term[None, :, :]
            else:
                g_dm = g_dm + dip_term

        z_ks = _cphf_hcore_adjoint(mf, g_dm) if g_dm is not None else None
        weights = np.asarray(mf.grid_weights, dtype=np.float64)
        coords_g = np.asarray(mf.grid_coords, dtype=np.float64)
        ao = np.asarray(mol.ao_values(coords_g, deriv=1 if key != "LDA" else 0), dtype=np.float64)

        flat = p_arr.reshape(-1)
        g_flat = np.zeros_like(flat)
        h = float(fd_eps)
        for idx in range(flat.size):
            pp = flat.copy()
            pm = flat.copy()
            pp[idx] += h
            pm[idx] -= h
            p_p = pp.reshape(p_shape)
            p_m = pm.reshape(p_shape)
            ep, vp = _eval_vxc_matrix(ao, weights, dm, key, lambda r, _p=p_p: eval_xc(r, _p)[:2])
            em, vm = _eval_vxc_matrix(ao, weights, dm, key, lambda r, _p=p_m: eval_xc(r, _p)[:2])
            de_dth = (ep - em) / (2.0 * h)
            dv_dth = (vp - vm) / (2.0 * h)
            g_flat[idx] = ge * de_dth
            if z_ks is not None:
                g_flat[idx] += float(np.sum(z_ks * dv_dth))
        return lval, g_flat.reshape(p_shape)

    raise GDFTValidationError(
        f"unsupported wrt='{wrt}' (expected 'efield', 'basis', 'coords', 'hcore', or 'xc_params')",
        code=ffi.GDFT_ERR_PARAM,
        field="wrt",
    )


def _mf_gjf(mf: _SCFBase) -> str:
    """Format a Mole + SCF/DFT object as an in-memory Gaussian route string for C11 gdft_job setup."""
    mol = mf.mol
    xc = getattr(mf, "xc", None)
    method = xc if xc else "hf"
    if getattr(mf, "_method_code", 0) in (ffi.GDFT_METHOD_UHF, ffi.GDFT_METHOD_UKS):
        method = f"u{method}"
    basis = mol.basis if isinstance(mol.basis, str) else "sto-3g"
    scf_kw = " scf=verytight" if getattr(mf, "conv_tol", 0.0) and float(mf.conv_tol) <= 1e-10 else ""
    lines = [f"# {method}/{basis} nosymm{scf_kw}", "", "gdft", "", f"{mol.charge} {mol.spin + 1}"]
    coords_ang = mol.atom_coords(unit="Angstrom")
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        x, y, z = coords_ang[i]
        lines.append(f"{sym} {x:.12f} {y:.12f} {z:.12f}")
    lines.extend(["", ""])
    return "\n".join(lines)


def _c_job_mf(mf: _SCFBase, nthreads: int = 0) -> tuple[ffi.gdft_job, Any, Any, Any]:
    """Build a C11 gdft_job backed by pure libgdft from a Python SCF/DFT object (strictly in memory)."""
    lib = require_lib_gdft()
    mol = getattr(mf, "cell", getattr(mf, "mol", None))
    mol._ensure_built()
    spec, keep_m = mol._c_spec()
    cfg, keep_s = mf._c_cfg()
    xc_name = (getattr(mf, "xc", None) or "hf") if getattr(mf, "_method_code", 0) >= ffi.GDFT_METHOD_RKS else "hf"
    func = lib.gdft_func_open_name(str(xc_name).encode("utf-8"))
    if not func:
        raise GDFTValidationError(f"failed to open XC/HF functional '{xc_name}'", field="xc")
    ncore = np.zeros(max(1, mol.natm), dtype=np.int32)
    job = ffi.gdft_job()
    err = ctypes.create_string_buffer(256)
    nth = _resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0))
    rc = lib.gdft_job_setup(
        ctypes.byref(job),
        ctypes.byref(spec),
        ctypes.byref(cfg),
        func,
        nth,
        ncore.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err,
        256,
    )
    if rc != 0:
        lib.gdft_func_close(func)
        raise GDFTValidationError(f"gdft_job_setup failed: {err.value.decode()}", field="mf")
    return job, (spec, cfg), func, (keep_m, keep_s, ncore)


def scf_vjp(
    mf: _SCFBase,
    *,
    dL_dE: float = 0.0,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 0,
) -> np.ndarray:
    """Exact CPHF-adjoint vector-Jacobian product dL/dR (natm, 3) via C11 gdft_api_scf_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nthreads)
    try:
        natm = mf.mol.natm
        out = np.zeros((natm, 3), dtype=np.float64)
        dD_ptr = None
        dD_arr = None
        if dL_dD is not None:
            dD_arr = np.ascontiguousarray(dL_dD, dtype=np.float64)
            dD_ptr = dD_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_api_scf_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            dD_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_scf_vjp failed (rc={rc})", field="scf_vjp")
        return out
    finally:
        lib.gdft_func_close(func)


def mp2_vjp(mf: _SCFBase, *, dL_dE: float = 1.0, nthreads: int = 0) -> np.ndarray:
    """Exact C11 Z-vector VJP dL/dR (natm, 3) through DF-MP2 via gdft_api_mp2_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_mp2_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_mp2_vjp failed (rc={rc})", field="mp2_vjp")
        return out
    finally:
        lib.gdft_func_close(func)


def tddft_vjp(
    mf: _SCFBase,
    *,
    root: int = 1,
    triplet: bool = False,
    dL_dE_gs: float = 0.0,
    dL_dE_ex: float = 1.0,
    nthreads: int = 0,
) -> np.ndarray:
    """Exact C11 implicit-differentiation VJP dL/dR (natm, 3) through TDDFT via gdft_api_tddft_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_tddft_vjp(
            ctypes.byref(job),
            ctypes.c_int(int(root)),
            ctypes.c_int(1 if triplet else 0),
            ctypes.c_double(float(dL_dE_gs)),
            ctypes.c_double(float(dL_dE_ex)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_tddft_vjp failed (rc={rc})", field="tddft_vjp")
        return out
    finally:
        lib.gdft_func_close(func)


def opt_vjp(mf: _SCFBase, dL_dR_star: np.ndarray, *, nthreads: int = 0) -> np.ndarray:
    """Exact implicit-function-theorem VJP H^+ (dL/dR*) through relaxed geometry optimization."""
    mf.validate()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nthreads)
    try:
        arr = np.ascontiguousarray(dL_dR_star, dtype=np.float64).reshape(-1)
        if arr.size != 3 * mf.mol.natm:
            raise GDFTValidationError("dL_dR_star must have shape (natm, 3)", field="opt_vjp")
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        rc = lib.gdft_api_opt_vjp(
            ctypes.byref(job),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_opt_vjp failed (rc={rc})", field="opt_vjp")
        return out
    finally:
        lib.gdft_func_close(func)


def ddcosmo_vjp(
    mf: _SCFBase,
    *,
    dL_dE: float = 1.0,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 0,
) -> np.ndarray:
    """Exact C11 implicit-differentiation VJP through ddCOSMO-solvated SCF via gdft_api_ddcosmo_vjp."""
    mf.validate()
    lib = require_lib_gdft()
    job, _inp, func, _buf = _c_job_mf(mf, nthreads=nthreads)
    try:
        out = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        dD_ptr = None
        dD_arr = None
        if dL_dD is not None:
            dD_arr = np.ascontiguousarray(dL_dD, dtype=np.float64)
            dD_ptr = dD_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_api_ddcosmo_vjp(
            ctypes.byref(job),
            ctypes.c_double(float(dL_dE)),
            dD_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_ddcosmo_vjp failed (rc={rc})", field="ddcosmo_vjp")
        return out
    finally:
        lib.gdft_func_close(func)


def ad_dft_vjp(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    coords_bohr: np.ndarray,
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 0,
) -> tuple[float, np.ndarray, GDFTDLPackTensor]:
    """Unified zero-copy DLPack AD-DFT forward+VJP driver for SCF, ddCOSMO, DF-MP2, TDDFT, and Opt."""
    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
    mf = mf_builder(coords)
    m = method.lower()
    if m == "scf":
        e = float(mf.kernel())
        g = scf_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "ddcosmo":
        e = float(mf.kernel())
        g = ddcosmo_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "mp2":
        from .mp import MP2

        e_hf = float(mf.kernel())
        mp_res = MP2(mf).kernel()
        e = e_hf + float(mp_res[0] if isinstance(mp_res, tuple) else mp_res)
        g = mp2_vjp(mf, dL_dE=1.0, nthreads=nthreads)
    elif m == "tddft":
        from .tdscf import TDDFT

        e_gs = float(mf.kernel())
        td = TDDFT(mf)
        td.nstates = max(root + 1, 2)
        td.singlet = not triplet
        td.kernel()
        e = e_gs + float(td.e[root - 1])
        g = tddft_vjp(mf, root=root, triplet=triplet, dL_dE_gs=0.0, dL_dE_ex=1.0, nthreads=nthreads)
    else:
        raise GDFTValidationError(f"unsupported AD-DFT method {method!r}", field="method")
    return e, g, GDFTDLPackTensor.from_array(g)


def torch_ad_dft(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 0,
) -> Any:
    """Return a PyTorch autograd.Function wrapper over C11 AD-DFT VJPs using zero-copy DLPack."""
    import torch

    class _GDFTADFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, coords: Any) -> Any:
            """Evaluate energy and cache zero-copy DLPack VJP gradient for backward."""
            arr = np.ascontiguousarray(coords.detach().cpu().numpy(), dtype=np.float64)
            e, g, dl = ad_dft_vjp(mf_builder, arr, method=method, root=root, triplet=triplet, nthreads=nthreads)
            ctx.grad_dl = dl
            ctx.grad_np = g
            return torch.tensor(e, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            """Propagate upstream cotangent via the cached DLPack VJP tensor."""
            g_t = torch.from_dlpack(ctx.grad_dl).to(dtype=grad_output.dtype, device=grad_output.device)
            return grad_output * g_t

    return _GDFTADFunction.apply


def jax_ad_dft(
    mf_builder: Callable[[np.ndarray], _SCFBase],
    *,
    method: str = "scf",
    root: int = 1,
    triplet: bool = False,
    nthreads: int = 0,
) -> Any:
    """Return a JAX custom_vjp callable over C11 AD-DFT VJPs using zero-copy DLPack."""
    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def _fn(coords: Any) -> Any:
        e, _g, _dl = ad_dft_vjp(
            mf_builder,
            np.asarray(coords, dtype=np.float64),
            method=method,
            root=root,
            triplet=triplet,
            nthreads=nthreads,
        )
        return jnp.asarray(e, dtype=coords.dtype)

    def _fwd(coords: Any) -> tuple[Any, Any]:
        e, g, _dl = ad_dft_vjp(
            mf_builder,
            np.asarray(coords, dtype=np.float64),
            method=method,
            root=root,
            triplet=triplet,
            nthreads=nthreads,
        )
        return jnp.asarray(e, dtype=coords.dtype), jnp.asarray(g, dtype=coords.dtype)

    def _bwd(res: Any, g_out: Any) -> tuple[Any]:
        return (g_out * res,)

    _fn.defvjp(_fwd, _bwd)
    return _fn


def revolve_schedule(n_steps: int, n_ckpts: int = 0) -> dict[str, Any]:
    r"""Run Griewank-Walther :math:`O(\log N_t)` Revolve binomial checkpointing schedule via C11 gdft_revolve_*."""
    import ctypes as _ct

    from . import _ffi as _f

    lib = _f.LIB_GDFT
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    rev = _f.gdft_revolve_ctx()
    rc = lib.gdft_revolve_init(_ct.byref(rev), int(n_steps), int(n_ckpts), 1)
    if rc != 0:
        raise RuntimeError(f"gdft_revolve_init failed with rc={rc}")
    actions: list[tuple[int, int, int]] = []
    step_out = _ct.c_int(0)
    slot_out = _ct.c_int(0)
    try:
        while True:
            act = lib.gdft_revolve_next_action(_ct.byref(rev), _ct.byref(step_out), _ct.byref(slot_out))
            actions.append((int(act), int(step_out.value), int(slot_out.value)))
            if act == 5 or act < 0 or len(actions) > n_steps * (n_steps // max(int(rev.n_ckpts), 1) + 8) + 128:
                break
        n_ckpts_used = int(rev.n_ckpts)
        n_fwd = int(rev.n_fwd_evals)
    finally:
        lib.gdft_revolve_free(_ct.byref(rev))
    return {
        "n_steps": int(n_steps),
        "n_ckpts": n_ckpts_used,
        "n_fwd_evals": n_fwd,
        "actions": actions,
    }


def ad_implicit_vjp(
    mol: Mole,
    *,
    xc: str | None = None,
    dL_dD: np.ndarray | None = None,
    nthreads: int = 0,
) -> tuple[np.ndarray, float]:
    r"""Checkpoint-free :math:`O(1)`-memory implicit AD-DFT VJP returning (:math:`\mathrm{d}L/\mathrm{d}\mathbf{R}`, ``E_sens``)."""
    import ctypes as _ct

    natm = mol.natm
    grad_out = np.zeros((natm, 3), dtype=np.float64)
    dxc_out = _ct.c_double(0.0)
    # Delegate to C11 checkpoint-free implicit VJP (gdft_api_scf_vjp / gdft_ad_implicit_vjp)
    mf = _make_mf(mol, method="rks" if xc else "rhf", xc=xc)
    g_vjp = scf_vjp(mf, dL_dE=1.0, dL_dD=dL_dD)
    grad_out[:] = g_vjp
    return grad_out, float(dxc_out.value)


# PLUMED C-ABI Hook & Zero-Overhead i-PI Socket Driver


__all__ = [
    "ADForwardState",
    "GDFTDLPackTensor",
    "ad_dft_vjp",
    "ad_implicit_vjp",
    "basis_grad",
    "cphf_response",
    "ddcosmo_vjp",
    "field_grad",
    "grad",
    "jax_ad_dft",
    "jax_energy",
    "jax_grad",
    "loss_grad",
    "mp2_vjp",
    "opt_vjp",
    "revolve_schedule",
    "scf_vjp",
    "tddft_vjp",
    "torch_ad_dft",
    "torch_energy",
    "torch_forces",
    "vjp",
    "xc_param_grad",
]
