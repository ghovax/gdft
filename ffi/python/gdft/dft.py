r"""Kohn-Sham DFT classes, numerical integration, and libxc metadata mirroring pyscf.dft.

All numerical outputs (total energies, XC energies, orbital eigenvalues, and grid potentials) are returned in atomic units (Hartree, bohr, :math:`\mathrm{bohr}^{-3}`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from .errors import GDFTError, GDFTValidationError
from .gto import Mole
from .scf import _SCFBase


def _resolve_xc_info(xc_code: str) -> dict[str, Any]:
    """Query libgdft / libxc for exact functional metadata (level, hyb_x, hyb_lr, omega)."""
    raw = str(xc_code).strip()
    low = raw.lower()
    if low in ("hf", "rhf", "uhf"):
        return {"is_dft": False, "level": -1, "hyb_x": 1.0, "hyb_lr": 0.0, "omega": 0.0, "xc": raw}
    # Normalize common PySCF comma aliases like 'lda,vwn' -> 'svwn5'
    alias = {
        "lda,vwn": "svwn5",
        "lda,vwn5": "svwn5",
        "lda": "svwn5",
        "slater,vwn": "svwn5",
        "pbe,pbe": "pbe",
        "b88,lyp": "blyp",
        "b3lypg": "b3lyp",
    }.get(low, raw)
    lib = require_lib_gdft()
    fn_handle = lib.gdft_func_open_name(alias.encode("utf-8"))
    if not fn_handle:
        raise GDFTValidationError(f"unknown XC functional '{xc_code}'", code=ffi.GDFT_ERR_FUNC, field="xc")
    try:
        fp = lib.gdft_func_get(fn_handle, 0)
        if not fp:
            raise GDFTError(f"gdft_func_get failed for '{xc_code}'", code=ffi.GDFT_ERR_RUNTIME)
        f = fp.contents
        return {
            "is_dft": bool(f.is_dft),
            "level": int(f.level),
            "hyb_x": float(f.hyb_x),
            "hyb_lr": float(f.hyb_lr),
            "omega": float(f.omega),
            "xc": raw,
        }
    finally:
        lib.gdft_func_close(fn_handle)


def _xc_type(xc_code: str) -> str:
    info = _resolve_xc_info(xc_code)
    if not info["is_dft"]:
        return "HF"
    lvl = info["level"]
    if lvl == 0:
        return "LDA"
    if lvl == 1:
        return "GGA"
    return "MGGA"


def _hybrid_coeff(xc_code: str, spin: int = 0) -> float:
    del spin
    return float(_resolve_xc_info(xc_code)["hyb_x"])


def _rsh_coeff(xc_code: str) -> tuple[float, float, float]:
    info = _resolve_xc_info(xc_code)
    omega = float(info["omega"])
    alpha = float(info["hyb_x"]) + float(info["hyb_lr"])
    beta = -float(info["hyb_lr"])
    return (omega, alpha, beta)


def _is_hybrid_xc(xc_code: str) -> bool:
    info = _resolve_xc_info(xc_code)
    return bool(info["hyb_x"] > 0.0 or info["hyb_lr"] > 0.0)


def _is_lda(xc_code: str) -> bool:
    return _xc_type(xc_code) == "LDA"


def _is_gga(xc_code: str) -> bool:
    return _xc_type(xc_code) == "GGA"


def _is_meta_gga(xc_code: str) -> bool:
    return _xc_type(xc_code) == "MGGA"


def _parse_xc(xc_code: str) -> tuple[tuple[float, float, float], list[tuple[str, float]]]:
    info = _resolve_xc_info(xc_code)
    hyb = (info["hyb_x"], info["hyb_lr"], info["omega"])
    return hyb, [(info["xc"], 1.0)]


def _normalize_xc_alias(xc_code: str) -> str:
    raw = str(xc_code).strip()
    low = raw.lower()
    return {
        "lda,vwn": "svwn5",
        "lda,vwn5": "svwn5",
        "lda": "svwn5",
        "slater,vwn": "svwn5",
        "pbe,pbe": "pbe",
        "b88,lyp": "blyp",
        "b3lypg": "b3lyp",
    }.get(low, raw)


def _bind_xc_eval_fn(lib: Any) -> Any:
    fn = lib.gdft_xc_eval
    if not getattr(lib, "_gdft_xc_eval_bound", False):
        fn.argtypes = [
            ctypes.POINTER(ffi.gdft_xcfun),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        fn.restype = None
        lib._gdft_xc_eval_bound = True
    return fn


def _bind_xc_sigma_grid_fn(lib: Any) -> Any:
    fn = lib.gdft_xc_sigma_grid
    if not getattr(lib, "_gdft_xc_sigma_grid_bound", False):
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        lib._gdft_xc_sigma_grid_bound = True
    return fn


def _bind_xc_rho_grid_fn(lib: Any) -> Any:
    fn = lib.gdft_xc_rho_grid
    if not getattr(lib, "_gdft_xc_rho_grid_bound", False):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        lib._gdft_xc_rho_grid_bound = True
    return fn


def _bind_xc_vxc_grid_fn(lib: Any) -> Any:
    fn = lib.gdft_xc_vxc_grid
    if not getattr(lib, "_gdft_xc_vxc_grid_bound", False):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        lib._gdft_xc_vxc_grid_bound = True
    return fn


_DFT_BLAS_CACHE: Any = None


def _dft_blas_ptr(mol: Mole | None) -> Any:
    global _DFT_BLAS_CACHE
    from ._intor import get_blas_ptr

    if mol is not None:
        return get_blas_ptr(mol)
    if _DFT_BLAS_CACHE is None:
        _DFT_BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return _DFT_BLAS_CACHE


def _eval_xc_c11(
    xc_code: str,
    rho: np.ndarray | tuple[np.ndarray, np.ndarray],
    spin: int = 0,
    relativity: int = 0,
    deriv: int = 1,
    omega: float | None = None,
    verbose: Any = None,
) -> tuple[np.ndarray, tuple[np.ndarray | None, ...], None, None]:
    """Evaluate XC energy density and first derivatives via C11 ``gdft_xc_eval``."""
    del relativity, deriv, omega, verbose
    alias = _normalize_xc_alias(xc_code)
    lib = require_lib_gdft()
    fn_handle = lib.gdft_func_open_name(alias.encode("utf-8"))
    if not fn_handle:
        raise GDFTValidationError(f"unknown XC functional '{xc_code}'", code=ffi.GDFT_ERR_FUNC, field="xc")
    try:
        fp = lib.gdft_func_get(fn_handle, 1 if int(spin) else 0)
        if not fp:
            raise GDFTError(f"gdft_func_get failed for '{xc_code}'", code=ffi.GDFT_ERR_RUNTIME)
        f = fp.contents
        lvl = int(f.level)
        xc_fn = _bind_xc_eval_fn(lib)

        if int(spin) == 0:
            arr = np.asarray(rho, dtype=np.float64)
            if arr.ndim == 1:
                npt = arr.shape[0]
                rho_c = np.ascontiguousarray(arr, dtype=np.float64)
                sig_c = np.zeros(npt, dtype=np.float64)
                tau_c = np.zeros(npt, dtype=np.float64)
            else:
                npt = arr.shape[1]
                rho_c = np.ascontiguousarray(arr[0], dtype=np.float64)
                if lvl >= 1:
                    g = np.ascontiguousarray(arr[1:4], dtype=np.float64)
                    sig_c = np.zeros(npt, dtype=np.float64)
                    rc = int(
                        _bind_xc_sigma_grid_fn(lib)(
                            npt,
                            1,
                            g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            None,
                            0,
                            sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        )
                    )
                    if rc != 0:
                        raise GDFTError(f"gdft_xc_sigma_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
                else:
                    sig_c = np.zeros(npt, dtype=np.float64)
                if lvl >= 2:
                    tau_c = np.ascontiguousarray(arr[-1], dtype=np.float64)
                else:
                    tau_c = np.zeros(npt, dtype=np.float64)
            exc_c = np.zeros(npt, dtype=np.float64)
            vr_c = np.zeros(npt, dtype=np.float64)
            vs_c = np.zeros(npt, dtype=np.float64)
            vt_c = np.zeros(npt, dtype=np.float64)
            xc_fn(
                ctypes.byref(f.xc),
                1,
                npt,
                rho_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sig_c is not None else None,
                tau_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if tau_c is not None else None,
                exc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vs_c is not None else None,
                vt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vt_c is not None else None,
                0,
            )
            return exc_c, (vr_c, vs_c if lvl >= 1 else None, None, vt_c if lvl >= 2 else None), None, None

        # Spin-polarized (spin != 0)
        ra = np.asarray(rho[0], dtype=np.float64)
        rb = np.asarray(rho[1], dtype=np.float64)
        if ra.ndim == 1:
            npt = ra.shape[0]
            rho_c = np.ascontiguousarray(np.stack([ra, rb], axis=1), dtype=np.float64)
            sig_c = np.zeros((npt, 3), dtype=np.float64)
            tau_c = np.zeros((npt, 2), dtype=np.float64)
        else:
            npt = ra.shape[1]
            rho_c = np.ascontiguousarray(np.stack([ra[0], rb[0]], axis=1), dtype=np.float64)
            if lvl >= 1:
                ga = np.ascontiguousarray(ra[1:4], dtype=np.float64)
                gb = np.ascontiguousarray(rb[1:4], dtype=np.float64)
                sig_c = np.zeros((npt, 3), dtype=np.float64)
                rc = int(
                    _bind_xc_sigma_grid_fn(lib)(
                        npt,
                        2,
                        ga.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        gb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        0,
                        sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
                if rc != 0:
                    raise GDFTError(f"gdft_xc_sigma_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            else:
                sig_c = np.zeros((npt, 3), dtype=np.float64)
            if lvl >= 2:
                tau_c = np.ascontiguousarray(np.stack([ra[-1], rb[-1]], axis=1), dtype=np.float64)
            else:
                tau_c = np.zeros((npt, 2), dtype=np.float64)
        exc_c = np.zeros(npt, dtype=np.float64)
        vr_c = np.zeros((npt, 2), dtype=np.float64)
        vs_c = np.zeros((npt, 3), dtype=np.float64)
        vt_c = np.zeros((npt, 2), dtype=np.float64)
        xc_fn(
            ctypes.byref(f.xc),
            2,
            npt,
            rho_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sig_c is not None else None,
            tau_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if tau_c is not None else None,
            exc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vs_c is not None else None,
            vt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vt_c is not None else None,
            0,
        )
        return exc_c, (vr_c, vs_c if lvl >= 1 else None, None, vt_c if lvl >= 2 else None), None, None
    finally:
        lib.gdft_func_close(fn_handle)


libxc = SimpleNamespace(
    xc_type=_xc_type,
    hybrid_coeff=_hybrid_coeff,
    rsh_coeff=_rsh_coeff,
    is_hybrid_xc=_is_hybrid_xc,
    is_lda=_is_lda,
    is_gga=_is_gga,
    is_meta_gga=_is_meta_gga,
    parse_xc=_parse_xc,
    eval_xc=_eval_xc_c11,
)


def _solid_harmonics(ang: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, cart: bool) -> np.ndarray:
    """Evaluate exact real solid harmonics (or Cartesian monomials) for angular momentum ang, shape (nfn, npts)."""
    npts = len(dx)
    if ang == 0:
        return np.full((1, npts), 1.0 / np.sqrt(4.0 * np.pi), dtype=np.float64)
    if cart:
        if ang == 1:
            c1 = np.sqrt(3.0 / (4.0 * np.pi))
            return c1 * np.stack([dx, dy, dz], axis=0)
        px = [np.ones(npts, dtype=np.float64)]
        py = [np.ones(npts, dtype=np.float64)]
        pz = [np.ones(npts, dtype=np.float64)]
        for _ in range(ang):
            px.append(px[-1] * dx)
            py.append(py[-1] * dy)
            pz.append(pz[-1] * dz)
        terms = [px[ix] * py[iy] * pz[ang - ix - iy] for ix in range(ang, -1, -1) for iy in range(ang - ix, -1, -1)]
        return np.stack(terms, axis=0)
    if ang == 1:
        c1 = np.sqrt(3.0 / (4.0 * np.pi))
        return c1 * np.stack([dx, dy, dz], axis=0)
    r2 = dx * dx + dy * dy + dz * dz
    r_prev: dict[int, np.ndarray] = {}
    r_curr: dict[int, np.ndarray] = {0: np.ones(npts, dtype=np.float64)}
    for l_cur in range(1, ang + 1):
        r_next: dict[int, np.ndarray] = {}
        fac_s = np.sqrt((2.0 * l_cur - 1.0) / (2.0 * l_cur))
        if l_cur == 1:
            r_next[1] = dx
            r_next[-1] = dy
            r_next[0] = dz
        else:
            r_next[l_cur] = fac_s * (dx * r_curr[l_cur - 1] - dy * r_curr[-(l_cur - 1)])
            r_next[-l_cur] = fac_s * (dy * r_curr[l_cur - 1] + dx * r_curr[-(l_cur - 1)])
            for m in range(-(l_cur - 1), l_cur):
                am = abs(m)
                denom = np.sqrt(float((l_cur + am) * (l_cur - am)))
                term = (2.0 * l_cur - 1.0) * dz * r_curr[m]
                if am <= l_cur - 2:
                    c_prev = np.sqrt(float((l_cur - 1 + am) * (l_cur - 1 - am)))
                    term = term - c_prev * r2 * r_prev[m]
                r_next[m] = term / denom
        r_prev = r_curr
        r_curr = r_next
    norm = np.sqrt((2.0 * ang + 1.0) / (4.0 * np.pi))
    return norm * np.stack([r_curr[m] for m in range(-ang, ang + 1)], axis=0)


class NumInt:
    """Numerical integration driver mirroring ``pyscf.dft.numint.NumInt`` (C11-backed)."""

    def eval_ao(
        self,
        mol: Mole,
        coords: np.ndarray,
        deriv: int = 0,
        shls_slice: tuple[int, int] | None = None,
        non0tab: Any = None,
        cutoff: float | None = None,
        out: np.ndarray | None = None,
        verbose: Any = None,
    ) -> np.ndarray:
        """Evaluate AO basis functions and analytical derivatives up to order 2 via C11 ``gdft_xc_bas_eval``."""
        from ._intor import eval_gto_c11

        del non0tab, cutoff, verbose
        mol._ensure_built()
        res = eval_gto_c11(mol, coords, deriv=int(deriv), shls_slice=shls_slice)
        if out is not None:
            out[...] = res
            return out
        return res

    def eval_rho(
        self,
        mol: Mole,
        ao: np.ndarray,
        dm: np.ndarray,
        non0tab: Any = None,
        xctype: str = "LDA",
        hermi: int = 0,
        with_lapl: bool = True,
        verbose: Any = None,
    ) -> np.ndarray:
        r"""Evaluate electron density :math:`\rho(\mathbf{r})` (and gradient / kinetic energy density) via C11."""
        del non0tab, hermi, verbose
        ao_arr = np.ascontiguousarray(ao, dtype=np.float64)
        dm_arr = np.ascontiguousarray(dm, dtype=np.float64)
        xct = xctype.strip().upper()
        if ao_arr.ndim == 2:
            ncomp, npt, nao = 1, int(ao_arr.shape[0]), int(ao_arr.shape[1])
            level = 0
        else:
            ncomp, npt, nao = int(ao_arr.shape[0]), int(ao_arr.shape[1]), int(ao_arr.shape[2])
            level = 0 if xct == "LDA" else (1 if xct == "GGA" else 2)
        out_shape: tuple[int, ...] = (
            (npt,) if level == 0 else ((4, npt) if level == 1 else (6 if with_lapl else 5, npt))
        )
        rho_out = np.zeros(out_shape, dtype=np.float64)
        lib = require_lib_gdft()
        rc = int(
            _bind_xc_rho_grid_fn(lib)(
                _dft_blas_ptr(mol),
                npt,
                nao,
                ncomp,
                level,
                1 if with_lapl else 0,
                ao_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                None,
                0,
                0,
                rho_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc != 0:
            raise GDFTError(f"gdft_xc_rho_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        return rho_out

    def eval_rho2(
        self,
        mol: Mole,
        ao: np.ndarray,
        mo_coeff: np.ndarray,
        mo_occ: np.ndarray,
        non0tab: Any = None,
        xctype: str = "LDA",
        with_lapl: bool = True,
        verbose: Any = None,
    ) -> np.ndarray:
        r"""Evaluate electron density :math:`\rho(\mathbf{r})` from MO coefficients and occupations via C11."""
        del non0tab, verbose
        ao_arr = np.ascontiguousarray(ao, dtype=np.float64)
        mo_c = np.asarray(mo_coeff, dtype=np.float64)
        occ = np.asarray(mo_occ, dtype=np.float64)
        pos = occ > 0.0
        xct = xctype.strip().upper()
        if ao_arr.ndim == 2:
            ncomp, npt, nao = 1, int(ao_arr.shape[0]), int(ao_arr.shape[1])
            level = 0
        else:
            ncomp, npt, nao = int(ao_arr.shape[0]), int(ao_arr.shape[1]), int(ao_arr.shape[2])
            level = 0 if xct == "LDA" else (1 if xct == "GGA" else 2)
        out_shape: tuple[int, ...] = (
            (npt,) if level == 0 else ((4, npt) if level == 1 else (6 if with_lapl else 5, npt))
        )
        if not np.any(pos):
            return np.zeros(out_shape, dtype=np.float64)
        cpos = np.ascontiguousarray(mo_c[:, pos] * np.sqrt(occ[pos])[None, :], dtype=np.float64)
        rho_out = np.zeros(out_shape, dtype=np.float64)
        lib = require_lib_gdft()
        rc = int(
            _bind_xc_rho_grid_fn(lib)(
                _dft_blas_ptr(mol),
                npt,
                nao,
                ncomp,
                level,
                1 if with_lapl else 0,
                ao_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                None,
                cpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(cpos.shape[1]),
                0,
                rho_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc != 0:
            raise GDFTError(f"gdft_xc_rho_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        return rho_out

    def get_rho(self, mol: Mole, dm: np.ndarray, grids: Any) -> np.ndarray:
        """Evaluate electron density on grid coordinates."""
        coords = grids.coords if hasattr(grids, "coords") else np.asarray(grids, dtype=np.float64)
        ao = self.eval_ao(mol, coords, deriv=0)
        return self.eval_rho(mol, ao, dm, xctype="LDA")

    def eval_xc(self, xc_code: str, rho: np.ndarray, spin: int = 0, **kwargs: Any) -> Any:
        """Evaluate XC energy density and potential derivatives for ``xc_code`` and ``rho`` via C11 ``gdft_xc_eval``."""
        return libxc.eval_xc(xc_code, rho, spin=spin, **kwargs)

    def nr_rks(
        self,
        mol: Mole,
        grids: Any,
        xc_code: str,
        dms: np.ndarray,
        relativity: int = 0,
        hermi: int = 1,
        max_memory: int = 2000,
        verbose: Any = None,
    ) -> tuple[float | np.ndarray, float | np.ndarray, np.ndarray]:
        """Integrate restricted Kohn-Sham XC energy and potential matrix via C11 ``gdft_xc_bas_eval`` and ``gdft_xc_eval``."""
        del relativity, max_memory, verbose
        mol._ensure_built()
        if getattr(grids, "coords", None) is None or getattr(grids, "weights", None) is None:
            grids.build(mol)
        coords = np.asarray(grids.coords, dtype=np.float64)
        weights = np.asarray(grids.weights, dtype=np.float64)
        dm_arr = np.asarray(dms, dtype=np.float64)
        single = dm_arr.ndim == 2
        dm_list = dm_arr[None, :, :] if single else dm_arr
        nset, nao, _ = dm_list.shape

        xct = _xc_type(xc_code)
        level = 0 if xct == "LDA" else (1 if xct == "GGA" else 2)
        deriv = 0 if level == 0 else 1
        ao = np.ascontiguousarray(self.eval_ao(mol, coords, deriv=deriv), dtype=np.float64)
        ncomp = 1 if ao.ndim == 2 else int(ao.shape[0])
        npt = int(coords.shape[0])
        wts_c = np.ascontiguousarray(weights, dtype=np.float64)
        lib = require_lib_gdft()
        vxc_fn = _bind_xc_vxc_grid_fn(lib)
        blas_p = _dft_blas_ptr(mol)

        nelec = np.zeros(nset, dtype=np.float64)
        excsum = np.zeros(nset, dtype=np.float64)
        vmat = np.zeros((nset, nao, nao), dtype=np.float64)

        for i in range(nset):
            rho = np.ascontiguousarray(
                self.eval_rho(mol, ao, dm_list[i], xctype=xct, hermi=hermi, with_lapl=False), dtype=np.float64
            )
            exc, vxc, _, _ = self.eval_xc(xc_code, rho, spin=0)
            vrho, vsigma, _, vtau = vxc
            exc_c = np.ascontiguousarray(exc, dtype=np.float64)
            vrho_c = np.ascontiguousarray(vrho, dtype=np.float64)
            vsig_c = np.ascontiguousarray(vsigma, dtype=np.float64) if vsigma is not None else None
            vtau_c = np.ascontiguousarray(vtau, dtype=np.float64) if vtau is not None else None
            ne_i = np.zeros(1, dtype=np.float64)
            ex_i = np.zeros(1, dtype=np.float64)
            vm_i = np.zeros((nao, nao), dtype=np.float64)
            rc = int(
                vxc_fn(
                    blas_p,
                    npt,
                    nao,
                    ncomp,
                    1,
                    level,
                    ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    wts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    None,
                    exc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vrho_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vsig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vsig_c is not None else None,
                    vtau_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vtau_c is not None else None,
                    0,
                    ne_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ex_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vm_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            if rc != 0:
                raise GDFTError(f"gdft_xc_vxc_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            nelec[i] = float(ne_i[0])
            excsum[i] = float(ex_i[0])
            vmat[i] = vm_i

        if single:
            return float(nelec[0]), float(excsum[0]), vmat[0]
        return nelec, excsum, vmat

    def nr_uks(
        self,
        mol: Mole,
        grids: Any,
        xc_code: str,
        dms: Any,
        relativity: int = 0,
        hermi: int = 1,
        max_memory: int = 2000,
        verbose: Any = None,
    ) -> tuple[np.ndarray, float | np.ndarray, np.ndarray]:
        """Integrate unrestricted Kohn-Sham XC energy and spin-resolved potential matrices via C11 kernels."""
        del relativity, max_memory, verbose
        mol._ensure_built()
        if getattr(grids, "coords", None) is None or getattr(grids, "weights", None) is None:
            grids.build(mol)
        coords = np.asarray(grids.coords, dtype=np.float64)
        weights = np.asarray(grids.weights, dtype=np.float64)
        dm_arr = np.asarray(dms, dtype=np.float64)
        single = dm_arr.ndim == 3
        if single:
            dma_list = dm_arr[0:1]
            dmb_list = dm_arr[1:2]
        else:
            dma_list = dm_arr[0]
            dmb_list = dm_arr[1]
        nset, nao, _ = dma_list.shape

        xct = _xc_type(xc_code)
        level = 0 if xct == "LDA" else (1 if xct == "GGA" else 2)
        deriv = 0 if level == 0 else 1
        ao = np.ascontiguousarray(self.eval_ao(mol, coords, deriv=deriv), dtype=np.float64)
        ncomp = 1 if ao.ndim == 2 else int(ao.shape[0])
        npt = int(coords.shape[0])
        wts_c = np.ascontiguousarray(weights, dtype=np.float64)
        lib = require_lib_gdft()
        vxc_fn = _bind_xc_vxc_grid_fn(lib)
        blas_p = _dft_blas_ptr(mol)

        nelec = np.zeros((2, nset), dtype=np.float64)
        excsum = np.zeros(nset, dtype=np.float64)
        vmat = np.zeros((2, nset, nao, nao), dtype=np.float64)

        for i in range(nset):
            rhoa = np.ascontiguousarray(
                self.eval_rho(mol, ao, dma_list[i], xctype=xct, hermi=hermi, with_lapl=False), dtype=np.float64
            )
            rhob = np.ascontiguousarray(
                self.eval_rho(mol, ao, dmb_list[i], xctype=xct, hermi=hermi, with_lapl=False), dtype=np.float64
            )
            exc, vxc, _, _ = self.eval_xc(xc_code, (rhoa, rhob), spin=1)
            vrho, vsigma, _, vtau = vxc
            exc_c = np.ascontiguousarray(exc, dtype=np.float64)
            vrho_c = np.ascontiguousarray(vrho, dtype=np.float64)
            vsig_c = np.ascontiguousarray(vsigma, dtype=np.float64) if vsigma is not None else None
            vtau_c = np.ascontiguousarray(vtau, dtype=np.float64) if vtau is not None else None
            ne_i = np.zeros(2, dtype=np.float64)
            ex_i = np.zeros(1, dtype=np.float64)
            vm_i = np.zeros((2, nao, nao), dtype=np.float64)
            rc = int(
                vxc_fn(
                    blas_p,
                    npt,
                    nao,
                    ncomp,
                    2,
                    level,
                    ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    wts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    rhoa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    rhob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    exc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vrho_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vsig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vsig_c is not None else None,
                    vtau_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if vtau_c is not None else None,
                    0,
                    ne_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ex_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vm_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            if rc != 0:
                raise GDFTError(f"gdft_xc_vxc_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
            nelec[0, i] = float(ne_i[0])
            nelec[1, i] = float(ne_i[1])
            excsum[i] = float(ex_i[0])
            vmat[0, i] = vm_i[0]
            vmat[1, i] = vm_i[1]

        if single:
            return nelec[:, 0], float(excsum[0]), vmat[:, 0]
        return nelec, excsum, vmat


_default_ni = NumInt()
numint = SimpleNamespace(
    NumInt=NumInt,
    eval_ao=_default_ni.eval_ao,
    eval_rho=_default_ni.eval_rho,
    eval_rho2=_default_ni.eval_rho2,
    get_rho=_default_ni.get_rho,
    eval_xc=_default_ni.eval_xc,
    nr_rks=_default_ni.nr_rks,
    nr_uks=_default_ni.nr_uks,
)


@dataclass
class Grids:
    """DFT integration grid configuration mirroring ``pyscf.dft.Grids``.

    Attributes:
        level: Quadrature grid level (0 uses C11 default fine grid).
        atom_grid: Optional per-element ``(nrad, nang)`` overrides.
        coarse_rad_h: Two-grid coarse radial shells for H/He (0 defers to ``gdft_job_init`` default 32).
        coarse_rad_x: Two-grid coarse radial shells for heavy atoms (0 defers to ``gdft_job_init`` default 32).
        coarse_nang: Two-grid coarse Lebedev angular order: 50, 74, 110, 194, 302, or 590 (0 defers to 110).
        coarse_unpruned: Two-grid coarse pruning mode: 0 Bragg-Slater pruned, nonzero unpruned.
        prune_tol: Quadrature weight pruning cutoff (0.0 defers to ``gdft_job_init`` default 1e-12).
        ao_cut: AO basis block screening cutoff (0.0 defers to ``gdft_job_init`` default 1e-10).
        becke_cut: Becke atomic partitioning weight cutoff (0.0 defers to ``gdft_job_init`` default 1e-14).
        coords: Materialized grid coordinates in bohr after :meth:`build`.
        weights: Materialized quadrature weights after :meth:`build`.
    """

    level: int = 0
    atom_grid: dict[str, tuple[int, int]] = field(default_factory=dict)
    coarse_rad_h: int = 0
    coarse_rad_x: int = 0
    coarse_nang: int = 0
    coarse_unpruned: int = 0
    prune_tol: float = 0.0
    ao_cut: float = 0.0
    becke_cut: float = 0.0
    radi_method: Any = "treutler_ahlrichs"
    becke_scheme: Any = "original_becke"
    coords: np.ndarray | None = None
    weights: np.ndarray | None = None

    def build(
        self,
        mol: Mole | None = None,
        with_non0tab: bool = False,
        sort_grids: bool = True,
        **kwargs: Any,
    ) -> Grids:
        """Populate grid coordinates and Becke weights in memory (PySCF ``Grids.build`` compatible)."""
        del with_non0tab, sort_grids, kwargs
        if mol is not None:
            self.coords, self.weights = build_molecular_grid(mol, level=self.level or 3)
        return self


class _KSBase(_SCFBase):
    def __init__(self, mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> None:
        super().__init__(mol, xc=xc, **kwargs)
        self.grids = Grids(level=0)
        self._numint = NumInt()

    def define_xc_(
        self,
        eval_xc: Any,
        xctype: str = "LDA",
        hyb: float = 0.0,
        rsh: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        raw_sigma: bool = False,
    ) -> _KSBase:
        """Attach a custom Python/ML-XC functional callback (PySCF-compatible)."""
        return define_xc_(self, eval_xc, xctype=xctype, hyb=hyb, rsh=rsh, raw_sigma=raw_sigma)

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate SCF and DFT quadrature grid configuration onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure whose fields will be updated in place.
        """
        super().apply_job_config(job)
        if self.grids.level > 0:
            job.grid_lvl = int(self.grids.level)
        elif self.grid_level > 0:
            job.grid_lvl = int(self.grid_level)
        if self.grids.coarse_rad_h > 0:
            job.grid_coarse_rad_h = int(self.grids.coarse_rad_h)
        if self.grids.coarse_rad_x > 0:
            job.grid_coarse_rad_x = int(self.grids.coarse_rad_x)
        if self.grids.coarse_nang > 0:
            job.grid_coarse_nang = int(self.grids.coarse_nang)
        if self.grids.coarse_unpruned != 0:
            job.grid_coarse_unpruned = int(self.grids.coarse_unpruned)
        if self.grids.prune_tol > 0.0:
            job.grid_prune_tol = float(self.grids.prune_tol)
        if self.grids.ao_cut > 0.0:
            job.xc_ao_cut = float(self.grids.ao_cut)
        if self.grids.becke_cut > 0.0:
            job.becke_cut = float(self.grids.becke_cut)

    def _c_cfg(self) -> tuple[ffi.gdft_scf_cfg, list[Any]]:
        if self.grids.level > 0:
            self.grid_level = int(self.grids.level)
        if self.grids.prune_tol > 0.0 and self.grid_prune_tol == 0.0:
            self.grid_prune_tol = float(self.grids.prune_tol)
        if self.grids.ao_cut > 0.0 and self.xc_ao_cut == 0.0:
            self.xc_ao_cut = float(self.grids.ao_cut)
        if self.grids.becke_cut > 0.0 and self.becke_cut == 0.0:
            self.becke_cut = float(self.grids.becke_cut)
        return super()._c_cfg()


class RKS(_KSBase):
    """Restricted closed-shell Kohn-Sham DFT driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_RKS


class UKS(_KSBase):
    """Unrestricted open-shell Kohn-Sham DFT driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_UKS


class ROKS(_KSBase):
    """Restricted open-shell Kohn-Sham DFT driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_ROKS


def KS(mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> _KSBase:
    """Return an ``RKS`` (spin == 0) or ``UKS`` (spin != 0) Kohn-Sham driver for ``mol`` and ``xc``."""
    mol._ensure_built()
    return RKS(mol, xc=xc, **kwargs) if mol.spin == 0 else UKS(mol, xc=xc, **kwargs)


rks = SimpleNamespace(RKS=RKS)
uks = SimpleNamespace(UKS=UKS)
roks = SimpleNamespace(ROKS=ROKS)
grids = SimpleNamespace(Grids=Grids)


# C11 custom XC callback signature matching src/xc/xc.c custom_fn
_CUSTOM_XC_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
)

_XCTYPE_LEVEL: dict[str, int] = {
    "LDA": 0,
    "GGA": 1,
    "MGGA": 2,
    "META-GGA": 2,
    "META_GGA": 2,
}

# Bragg-Slater atomic radii in bohr for radial grid scaling and Becke partitioning
_BRAGG_RADII_BOHR: dict[int, float] = {
    1: 0.6614,
    2: 0.9449,
    3: 2.7401,
    4: 1.9842,
    5: 1.6063,
    6: 1.3228,
    7: 1.2283,
    8: 1.1338,
    9: 0.9449,
    10: 1.0960,
    11: 3.4015,
    12: 2.8346,
    13: 2.3622,
    14: 2.0787,
    15: 1.8897,
    16: 1.8897,
    17: 1.8897,
    18: 1.8519,
}


def build_molecular_grid(mol: Mole, level: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Build molecular quadrature grid (coords, weights) using C11 Becke partitioning."""
    mol._ensure_built()
    lvl = max(1, min(int(level), 9))
    nrad_map = {1: 20, 2: 30, 3: 40, 4: 50, 5: 65, 6: 75, 7: 85, 8: 95, 9: 110}
    nang_map = {1: 6, 2: 8, 3: 11, 4: 14, 5: 17, 6: 20, 7: 23, 8: 26, 9: 30}
    nrad = nrad_map[lvl]
    nl = nang_map[lvl]
    nphi = 2 * nl

    # Angular quadrature on unit sphere: Gauss-Legendre in cos(theta) x uniform in phi
    mu, w_mu = np.polynomial.legendre.leggauss(nl)
    sin_t = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    phi = (2.0 * np.pi / nphi) * np.arange(nphi, dtype=np.float64)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    ux = (sin_t[:, None] * c_phi[None, :]).ravel()
    uy = (sin_t[:, None] * s_phi[None, :]).ravel()
    uz = np.broadcast_to(mu[:, None], (nl, nphi)).ravel()
    ang_xyz = np.column_stack([ux, uy, uz])  # (nang, 3)
    ang_w = np.broadcast_to(w_mu[:, None] * (2.0 * np.pi / nphi), (nl, nphi)).ravel()

    # Radial Gauss-Chebyshev (second kind) with Becke mapping r = R * (1 + x) / (1 - x)
    i = np.arange(1, nrad + 1, dtype=np.float64)
    theta = i * (np.pi / (nrad + 1.0))
    x = np.cos(theta)
    sin_th = np.sin(theta)
    one_m_x = 1.0 - x
    r_unit = (1.0 + x) / one_m_x
    dr_dx = 2.0 / (one_m_x * one_m_x)
    w_unit = (np.pi / (nrad + 1.0)) * sin_th * dr_dx * (r_unit * r_unit)

    coords_atm = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    zs = [int(z) for z in mol.atom_charges()]
    natm = mol.natm

    pts_list: list[np.ndarray] = []
    rw_list: list[np.ndarray] = []
    own_list: list[np.ndarray] = []
    for a in range(natm):
        rad_scale = 0.5 * _BRAGG_RADII_BOHR.get(zs[a], 2.0)
        r = rad_scale * r_unit
        wr = (rad_scale**3) * w_unit
        p = coords_atm[a][None, None, :] + r[:, None, None] * ang_xyz[None, :, :]
        pts_list.append(p.reshape(-1, 3))
        rw_list.append((wr[:, None] * ang_w[None, :]).ravel())
        own_list.append(np.full(r.size * ang_w.size, a, dtype=np.int64))

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    rad_w = np.ascontiguousarray(np.concatenate(rw_list), dtype=np.float64)
    own = np.ascontiguousarray(np.concatenate(own_list), dtype=np.int64)
    npt = int(pts.shape[0])

    if natm == 1:
        becke_w = np.ones(npt, dtype=np.float64)
    else:
        diff = coords_atm[:, None, :] - coords_atm[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        inv_dist = np.ascontiguousarray(
            np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0), dtype=np.float64
        )
        radii = np.array([_BRAGG_RADII_BOHR.get(z, 2.0) for z in zs], dtype=np.float64)
        chi = radii[:, None] / radii[None, :]
        u_ab = (chi - 1.0) / (chi + 1.0)
        adj = np.ascontiguousarray(np.clip(u_ab / (u_ab * u_ab - 1.0), -0.5, 0.5), dtype=np.float64)
        np.fill_diagonal(adj, 0.0)
        becke_w = np.empty(npt, dtype=np.float64)
        require_lib_gdft().gdft_becke(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            own.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int64(npt),
            coords_atm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(natm),
            inv_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(3),
            becke_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(1),
        )
    weights = rad_w * becke_w
    keep = weights > 1e-15
    return np.ascontiguousarray(pts[keep], dtype=np.float64), np.ascontiguousarray(weights[keep], dtype=np.float64)


@dataclass
class _CustomXCConfig:
    """Configuration for a user-supplied Python/ML-XC functional callback inside C11 SCF."""

    eval_xc: Any
    xctype: str = "LDA"
    level: int = 0
    hyb_x: float = 0.0
    hyb_lr: float = 0.0
    omega: float = 0.0
    raw_sigma: bool = False


def _make_custom_xc_c_callback(cfg: _CustomXCConfig, err_box: list[BaseException | None]) -> Any:
    """Create a ctypes CFUNCTYPE adapter bridging C11 blk_xcfun to a Python/ML eval_xc callback."""
    level = int(cfg.level)
    eval_fn = cfg.eval_xc
    raw_sigma = bool(cfg.raw_sigma)
    omega = float(cfg.omega) if cfg.omega != 0.0 else None

    def _cb(
        np_pts: int,
        nspin: int,
        rho_p: Any,
        sigma_p: Any,
        tau_p: Any,
        exc_p: Any,
        vr_p: Any,
        vs_p: Any,
        vt_p: Any,
    ) -> None:
        if err_box[0] is not None:
            return
        n = int(np_pts)
        if n <= 0:
            return
        ns = int(nspin)
        try:
            rho = np.ctypeslib.as_array(rho_p, shape=(n,) if ns == 1 else (n, 2))
            sigma = (
                np.ctypeslib.as_array(sigma_p, shape=(n,) if ns == 1 else (n, 3)) if (level >= 1 and sigma_p) else None
            )
            tau = np.ctypeslib.as_array(tau_p, shape=(n,) if ns == 1 else (n, 2)) if (level >= 2 and tau_p) else None
            exc = np.ctypeslib.as_array(exc_p, shape=(n,))
            vr = np.ctypeslib.as_array(vr_p, shape=(n,) if ns == 1 else (n, 2))
            vs = np.ctypeslib.as_array(vs_p, shape=(n,) if ns == 1 else (n, 3)) if vs_p else None
            vt = np.ctypeslib.as_array(vt_p, shape=(n,) if ns == 1 else (n, 2)) if vt_p else None

            if raw_sigma:
                out = eval_fn(rho, sigma, tau, ns - 1)
                e_val = out[0]
                v_r = out[1]
                v_s = out[2] if len(out) > 2 else None
                v_t = out[3] if len(out) > 3 else None
            else:
                if ns == 1:
                    if level == 0:
                        rho_in: Any = rho
                    elif level == 1:
                        rho_in = np.zeros((4, n), dtype=np.float64)
                        rho_in[0] = rho
                        if sigma is not None:
                            rho_in[1] = np.sqrt(np.maximum(sigma, 0.0))
                    else:
                        rho_in = np.zeros((5, n), dtype=np.float64)
                        rho_in[0] = rho
                        if sigma is not None:
                            rho_in[1] = np.sqrt(np.maximum(sigma, 0.0))
                        if tau is not None:
                            rho_in[4] = tau
                else:
                    if level == 0:
                        rho_in = (rho[:, 0], rho[:, 1])
                    else:
                        nrows = 4 if level == 1 else 5
                        ra = np.zeros((nrows, n), dtype=np.float64)
                        rb = np.zeros((nrows, n), dtype=np.float64)
                        ra[0] = rho[:, 0]
                        rb[0] = rho[:, 1]
                        if sigma is not None:
                            s_aa = sigma[:, 0]
                            s_ab = sigma[:, 1]
                            s_bb = sigma[:, 2]
                            g_ax = np.sqrt(np.maximum(s_aa, 0.0))
                            g_bx = np.where(g_ax > 0.0, s_ab / np.where(g_ax > 0.0, g_ax, 1.0), 0.0)
                            g_by = np.sqrt(np.maximum(s_bb - g_bx * g_bx, 0.0))
                            ra[1] = g_ax
                            rb[1] = g_bx
                            rb[2] = g_by
                        if level >= 2 and tau is not None:
                            ra[4] = tau[:, 0]
                            rb[4] = tau[:, 1]
                        rho_in = (ra, rb)

                res = eval_fn(cfg.xctype, rho_in, spin=ns - 1, relativity=0, deriv=1, omega=omega, verbose=None)
                e_val = res[0]
                vxc = res[1]
                if isinstance(vxc, (tuple, list)):
                    v_r = vxc[0] if len(vxc) > 0 else None
                    v_s = vxc[1] if len(vxc) > 1 else None
                    v_t = vxc[3] if len(vxc) > 3 else (vxc[2] if len(vxc) == 3 and level >= 2 else None)
                else:
                    v_r, v_s, v_t = vxc, None, None

            exc[:] = np.asarray(e_val, dtype=np.float64).reshape(n)
            if v_r is not None:
                vr[:] = np.asarray(v_r, dtype=np.float64).reshape(vr.shape)
            if level >= 1 and vs is not None and v_s is not None:
                vs[:] = np.asarray(v_s, dtype=np.float64).reshape(vs.shape)
            if level >= 2 and vt is not None and v_t is not None:
                vt[:] = np.asarray(v_t, dtype=np.float64).reshape(vt.shape)
        except BaseException as exc_err:  # noqa: BLE001
            err_box[0] = exc_err

    return _CUSTOM_XC_CB_TYPE(_cb)


def _run_custom_xc_job(
    mf: _SCFBase, *, work: int = ffi.GDFT_SP
) -> tuple[ffi.gdft_res, np.ndarray | None, ffi.gdft_ckpt]:
    """Execute C11 gdft_job_run with a Python/ML custom XC functional callback (strictly in memory)."""
    from ._bridge import require_lib_gdft
    from .ad import _c_job_mf

    cfg: _CustomXCConfig = mf._custom_xc  # type: ignore[assignment]
    # Build a template C11 job using built-in PBE route, then swap in GDFT_XC_CUSTOM
    saved_xc = mf.xc
    mf.xc = "pbe"
    try:
        # Custom Python CFUNCTYPE XC callbacks execute serialized on the main thread when invoked from C.
        job, _inp, func, _buf = _c_job_mf(mf, nthreads=1)
    finally:
        mf.xc = saved_xc

    mf.apply_job_config(job)
    if not mf.with_df:
        job.aux = None
        job.naux = 0

    err_box: list[BaseException | None] = [None]
    cb = _make_custom_xc_c_callback(cfg, err_box)
    kind_arr = (ctypes.c_int64 * 1)(ffi.GDFT_XC_CUSTOM)
    wt_arr = (ctypes.c_double * 1)(1.0)
    hdl_arr = (ctypes.c_void_p * 1)(None)
    fn_arr = (ctypes.c_void_p * 1)(ctypes.cast(cb, ctypes.c_void_p).value)

    cfunc = ffi.gdft_func()
    cfunc.is_dft = 1
    cfunc.level = int(cfg.level)
    cfunc.hyb_x = float(cfg.hyb_x)
    cfunc.hyb_lr = float(cfg.hyb_lr)
    cfunc.omega = float(cfg.omega)
    cfunc.xc.cnt = 1
    cfunc.xc.kind = kind_arr
    cfunc.xc.wt = wt_arr
    cfunc.xc.handle = hdl_arr
    cfunc.xc.fn = fn_arr
    job.func = ctypes.pointer(cfunc)

    ck = ffi.gdft_ckpt()
    job.ck = ctypes.pointer(ck)
    job.ck_path = None

    res = ffi.gdft_res()
    grad_buf: np.ndarray | None = None
    if work == ffi.GDFT_FORCE:
        grad_buf = np.zeros((mf.mol.natm, 3), dtype=np.float64)
        res.grad = grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    try:
        rc = require_lib_gdft().gdft_job_run(ctypes.byref(job), int(work), None, ctypes.byref(res))
    finally:
        require_lib_gdft().gdft_func_close(func)

    if err_box[0] is not None:
        require_lib_gdft().gdft_ckpt_free(ctypes.byref(ck))
        raise err_box[0]
    if rc != 0:
        require_lib_gdft().gdft_ckpt_free(ctypes.byref(ck))
        raise GDFTValidationError(f"custom XC gdft_job_run failed (rc={rc})", code=ffi.GDFT_ERR_FUNC, field="xc")
    return res, grad_buf, ck


def _run_custom_xc_scf(mf: _SCFBase) -> float:
    """Run C11 SCF with custom XC callback and populate mf wavefunction arrays in memory."""
    from ._bridge import copy_double_ptr

    res, _grad, ck = _run_custom_xc_job(mf, work=ffi.GDFT_SP)
    try:
        mf.converged = res.scf_unconv == 0
        mf.iters = int(res.iters)
        mf.e_tot = float(res.energy)
        mf.e_nuc = float(mf.mol.energy_nuc())
        mf.e_elec = mf.e_tot - mf.e_nuc
        mf.s2 = float(res.s2)
        nao = int(ck.nao)
        nmo = int(ck.nmo)
        na, nb = mf.mol.nelec
        if mf._method_code == ffi.GDFT_METHOD_UKS and ck.mo_b:
            mo_a = copy_double_ptr(ck.mo, (nao, nmo))
            mo_b = copy_double_ptr(ck.mo_b, (nao, nmo))
            eps_a = copy_double_ptr(ck.eps, (nmo,))
            eps_b = copy_double_ptr(ck.eps_b, (nmo,))
            occ_a = np.zeros(nmo, dtype=np.float64)
            occ_b = np.zeros(nmo, dtype=np.float64)
            occ_a[:na] = 1.0
            occ_b[:nb] = 1.0
            mf.mo_coeff = np.stack([mo_a, mo_b], axis=0)
            mf.mo_energy = np.stack([eps_a, eps_b], axis=0)
            mf.mo_occ = np.stack([occ_a, occ_b], axis=0)
            d_tot = copy_double_ptr(ck.dens, (nao, nao))
            d_spin = (
                copy_double_ptr(ck.spin_dens, (nao, nao)) if ck.spin_dens else np.zeros((nao, nao), dtype=np.float64)
            )
            mf._dm = np.stack([0.5 * (d_tot + d_spin), 0.5 * (d_tot - d_spin)], axis=0)
        else:
            mf.mo_coeff = copy_double_ptr(ck.mo, (nao, nmo))
            mf.mo_energy = copy_double_ptr(ck.eps, (nmo,))
            occ = np.zeros(nmo, dtype=np.float64)
            occ[:na] = 2.0 if mf._method_code == ffi.GDFT_METHOD_RKS else 1.0
            if mf._method_code == ffi.GDFT_METHOD_ROKS:
                occ[:nb] = 2.0
                occ[nb:na] = 1.0
            mf.mo_occ = occ
            mf._dm = copy_double_ptr(ck.dens, (nao, nao))
        mf._c_res = None
    finally:
        require_lib_gdft().gdft_ckpt_free(ctypes.byref(ck))
    return mf.e_tot


def _run_custom_xc_grad(mf: _SCFBase) -> tuple[float, bool, np.ndarray]:
    """Run C11 analytic nuclear gradient with custom XC callback."""
    res, grad_buf, ck = _run_custom_xc_job(mf, work=ffi.GDFT_FORCE)
    require_lib_gdft().gdft_ckpt_free(ctypes.byref(ck))
    assert grad_buf is not None
    return float(res.energy), (res.scf_unconv == 0), grad_buf


def define_xc_(
    mf: _KSBase,
    eval_xc: Any,
    xctype: str = "LDA",
    hyb: float = 0.0,
    rsh: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    raw_sigma: bool = False,
) -> _KSBase:
    """Attach a custom Python / NumPy / PyTorch / JAX ML-XC functional callback to a KS object.

    Mirrors PySCF's ``dft.numint.define_xc_(mf, eval_xc, xctype, hyb, rsh)`` and executes
    directly inside gdft's compiled C11 SCF and analytic gradient kernels via ``GDFT_XC_CUSTOM``.
    """
    key = xctype.strip().upper()
    if key not in _XCTYPE_LEVEL:
        raise GDFTValidationError(
            f"unsupported xctype '{xctype}' (expected 'LDA', 'GGA', or 'MGGA')",
            code=ffi.GDFT_ERR_FUNC,
            field="xctype",
        )
    if not callable(eval_xc):
        raise GDFTValidationError("eval_xc must be callable", code=ffi.GDFT_ERR_FUNC, field="eval_xc")
    omega, alpha, beta = float(rsh[0]), float(rsh[1]), float(rsh[2])
    hyb_x = float(hyb) if hyb != 0.0 else (alpha if omega != 0.0 else 0.0)
    hyb_lr = beta if omega != 0.0 else 0.0
    mf._custom_xc = _CustomXCConfig(
        eval_xc=eval_xc,
        xctype=key,
        level=_XCTYPE_LEVEL[key],
        hyb_x=hyb_x,
        hyb_lr=hyb_lr,
        omega=omega,
        raw_sigma=bool(raw_sigma),
    )
    mf.xc = f"custom:{key.lower()}"
    return mf


numint.define_xc_ = define_xc_

__all__ = [
    "KS",
    "RKS",
    "ROKS",
    "UKS",
    "Grids",
    "NumInt",
    "build_molecular_grid",
    "define_xc_",
    "grids",
    "libxc",
    "numint",
    "rks",
    "roks",
    "uks",
]
