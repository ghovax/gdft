"""First-class automatic differentiation, implicit SCF response, and ML framework primitives."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import dft, mcscf, mp, scf, tdscf
from ._bridge import BOHR_PER_ANG
from .errors import GDFTValidationError
from .gto import Mole
from .scf import _SCFBase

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
    from ._bridge import require_lib_g16, require_lib_gdft
    from .interop import _init_c_job_from_mf

    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    nth = max(int(nthreads), 1)
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nth)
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
        lib_g16.g16_func_close(func)


def _cc_grad(
    mf: _SCFBase,
    *,
    method: str,
    frozen: int = 0,
    conv_tol: float = 0.0,
    max_cycle: int = 0,
    nthreads: int = 0,
) -> tuple[float, np.ndarray]:
    """Compute CCSD analytic nuclear gradient or CCSD(T) Richardson gradient (Ha, Ha/bohr)."""
    if method not in ("ccsd(t)", "ccsdt"):
        from ._bridge import require_lib_g16, require_lib_gdft
        from .interop import _init_c_job_from_mf

        mf.validate()
        lib = require_lib_gdft()
        lib_g16 = require_lib_g16()
        nth = max(int(nthreads), 1)
        job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nth)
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
            lib_g16.g16_func_close(func)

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


def _build_and_run_forward(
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
    """Execute forward energy and compiled C11 analytic nuclear gradient (Ha, Ha/bohr)."""
    m = method.strip().lower()
    if m in ("rhf", "hf"):
        mf: _SCFBase = scf.RHF(mol, nthreads=nthreads)
    elif m == "uhf":
        mf = scf.UHF(mol, nthreads=nthreads)
    elif m == "rohf":
        mf = scf.ROHF(mol, nthreads=nthreads)
    elif m in ("rks", "ks"):
        mf = dft.RKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m == "uks":
        mf = dft.UKS(mol, xc=xc or "pbe", nthreads=nthreads)
    elif m == "roks":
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
    may be either a template ``Mole`` or a callable ``mol_builder(coords) -> Mole``.
    """
    mol, _xyz, grad_scale = _resolve_mol(mol_builder, coords, unit)
    e_tot, grad_bohr, _mf = _build_and_run_forward(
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
    """Build an exact four-center Coulomb/exchange (J, K) operator backed by compiled C11 integrals."""

    def _exact_jk(dm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vj, vk = mf.get_jk(dm=np.ascontiguousarray(dm, dtype=np.float64))
        assert vj is not None and vk is not None
        return vj, vk

    return _exact_jk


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
    if isinstance(mf, dft._KSBase):
        raise GDFTValidationError(
            "analytic H_core density response dL_dD is supported for HF references (use wrt='coords' for DFT CPHF)",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="wrt",
        )

    jk_fn = _jk_operator(mf)
    nao = mf.mol.nao
    is_uhf = mf.mo_coeff.ndim == 3

    if not is_uhf:
        g_mat = np.asarray(dL_dD, dtype=np.float64)
        if g_mat.shape != (nao, nao):
            raise GDFTValidationError(f"dL_dD must have shape ({nao}, {nao})", code=ffi.GDFT_ERR_GEOM, field="dL_dD")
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
            df_vo = c_v.T @ (vj - 0.5 * vk) @ c_o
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
        vj, vk = jk_fn(np.stack(d_dms, axis=0))
        vj_tot = vj[0] + vj[1]
        out_l = [(de_l[s] * zs[s] + c_v_l[s].T @ (vj_tot - vk[s]) @ c_o_l[s]).reshape(-1) for s in range(2)]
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
    nthreads: int = 1,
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
    e_tot, grad_bohr, mf = _build_and_run_forward(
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
        nthreads=max(int(nthreads), 1),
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


def _extract_eps_and_grad(out: Any, npts: int, param_shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray | None]:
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
    """Compute dE_tot/d(params) for a parameterized XC functional via the Hellmann-Feynman theorem.

    Uses the converged SCF density and quadrature grid weights in a single pass with zero
    additional SCF iterations: ``dE/dtheta = sum_g w_g rho_g (d eps_xc / d theta)`` plus the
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
        _eps0, deps_opt = _extract_eps_and_grad(eval_xc(rho_in, p_arr), npts, p_shape)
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
                eps_p, _ = _extract_eps_and_grad(eval_xc(rho_in, p_plus.reshape(p_shape)), npts, p_shape)
                eps_m, _ = _extract_eps_and_grad(eval_xc(rho_in, p_minus.reshape(p_shape)), npts, p_shape)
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
    tensor in Hartree, and exposes ``fn.autograd_fn`` and ``fn.energy_and_forces(coords)``.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for gdft.ad.torch_energy(); install torch.") from exc

    class _GDFTTorchEnergy(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, coords: Any) -> Any:
            xyz = np.ascontiguousarray(coords.detach().cpu().numpy(), dtype=np.float64)
            e_tot, g = grad(mol_builder, xyz, method=method, xc=xc, unit=unit, **kwargs)
            grad_t = torch.as_tensor(g, dtype=coords.dtype, device=coords.device).reshape(coords.shape)
            ctx.save_for_backward(grad_t)
            return torch.as_tensor(e_tot, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            (grad_t,) = ctx.saved_tensors
            return grad_output * grad_t

    def _apply(coords: Any) -> Any:
        return _GDFTTorchEnergy.apply(coords)

    def _energy_and_forces(coords: Any) -> tuple[Any, Any]:
        c = coords if getattr(coords, "requires_grad", False) else coords.detach().clone().requires_grad_(True)
        energy = _GDFTTorchEnergy.apply(c)
        (grad,) = torch.autograd.grad(energy, c, create_graph=False)
        return energy, -grad

    _apply.autograd_fn = _GDFTTorchEnergy  # type: ignore[attr-defined]
    _apply.energy_and_forces = _energy_and_forces  # type: ignore[attr-defined]
    return _apply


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


__all__ = [
    "ADForwardState",
    "cphf_response",
    "grad",
    "jax_energy",
    "torch_energy",
    "vjp",
    "xc_param_grad",
]
