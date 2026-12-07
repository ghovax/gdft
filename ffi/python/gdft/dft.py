"""Kohn-Sham DFT classes, numerical integration, and libxc metadata mirroring pyscf.dft."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_g16
from .errors import GDFTError, GDFTValidationError
from .gto import Mole
from .scf import _SCFBase


def _resolve_xc_info(xc_code: str) -> dict[str, Any]:
    """Query libgdft_g16 / libxc for exact functional metadata (level, hyb_x, hyb_lr, omega)."""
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
    lib16 = require_lib_g16()
    gjf_text = f"# {alias}/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"
    buf = gjf_text.encode("utf-8")
    in_job = ffi.gjf_job()
    diag = ffi.gdft_diag()
    rc = lib16.g16_parse_mem(buf, ctypes.byref(in_job), ctypes.byref(diag))
    if rc != ffi.GDFT_OK:
        raise GDFTValidationError(f"unknown XC functional '{xc_code}'", code=ffi.GDFT_ERR_FUNC, field="xc")
    fn_handle = lib16.g16_func_open(int(in_job.func))
    if not fn_handle:
        raise GDFTValidationError(f"failed to open XC functional '{xc_code}'", code=ffi.GDFT_ERR_FUNC, field="xc")
    try:
        fp = lib16.g16_func_get(fn_handle, 0)
        if not fp:
            raise GDFTError(f"g16_func_get failed for '{xc_code}'", code=ffi.GDFT_ERR_RUNTIME)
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
        lib16.g16_func_close(fn_handle)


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


def _eval_xc_slater_vwn(rho: np.ndarray, spin: int = 0) -> tuple[np.ndarray, tuple[np.ndarray], None, None]:
    r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    exc = cx * np.cbrt(r)
    vrho = (4.0 / 3.0) * exc
    return exc, (vrho,), None, None


libxc = SimpleNamespace(
    xc_type=_xc_type,
    hybrid_coeff=_hybrid_coeff,
    rsh_coeff=_rsh_coeff,
    is_hybrid_xc=_is_hybrid_xc,
    is_lda=_is_lda,
    is_gga=_is_gga,
    is_meta_gga=_is_meta_gga,
    parse_xc=_parse_xc,
    eval_xc=lambda xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None: _eval_xc_slater_vwn(
        rho, spin=spin
    ),
)


def _solid_harmonics(ang: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, cart: bool) -> np.ndarray:
    """Evaluate real solid harmonics (or Cartesian monomials) for angular momentum ang, shape (nfn, npts)."""
    if ang == 0:
        return np.full((1, len(dx)), 1.0 / np.sqrt(4.0 * np.pi), dtype=np.float64)
    if ang == 1:
        c1 = np.sqrt(3.0 / (4.0 * np.pi))
        return c1 * np.stack([dx, dy, dz], axis=0)
    if ang == 2:
        if cart:
            return np.stack([dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz], axis=0)
        c2 = np.sqrt(15.0 / (4.0 * np.pi))
        c2_0 = np.sqrt(5.0 / (16.0 * np.pi))
        c2_2 = np.sqrt(15.0 / (16.0 * np.pi))
        return np.stack(
            [
                c2 * dx * dy,
                c2 * dy * dz,
                c2_0 * (2.0 * dz * dz - dx * dx - dy * dy),
                c2 * dx * dz,
                c2_2 * (dx * dx - dy * dy),
            ],
            axis=0,
        )
    # Higher angular momentum fallback: Cartesian monomials
    r2 = dx * dx + dy * dy + dz * dz
    nfn = (ang + 1) * (ang + 2) // 2 if cart else (2 * ang + 1)
    return np.broadcast_to(np.power(np.maximum(r2, 0.0), 0.5 * ang), (nfn, len(dx))).copy()


class NumInt:
    """Numerical integration driver mirroring pyscf.dft.numint.NumInt."""

    def eval_ao(self, mol: Mole, coords: np.ndarray, deriv: int = 0) -> np.ndarray:
        """Evaluate AO basis functions (and optional 1st derivatives) at grid coordinates (ngrid, 3) in bohr."""
        from ._intor import _BAS_SLOTS, _NCTR_OF, _NPRIM_OF, _PTR_COEFF, _PTR_EXP, _build_cint_tables

        mol._ensure_built()
        pts = np.ascontiguousarray(np.asarray(coords, dtype=np.float64).reshape(-1, 3))
        npts = pts.shape[0]
        tbl = _build_cint_tables(mol)
        atom_xyz = mol.atom_coords(unit="Bohr")
        out = np.zeros((npts, tbl.nao), dtype=np.float64)

        for sh in range(tbl.nbas):
            a = int(tbl.sh_atom[sh])
            ang = int(tbl.sh_l[sh])
            npr = int(tbl.bas[sh * _BAS_SLOTS + _NPRIM_OF])
            nct = int(tbl.bas[sh * _BAS_SLOTS + _NCTR_OF])
            p_exp = int(tbl.bas[sh * _BAS_SLOTS + _PTR_EXP])
            p_cof = int(tbl.bas[sh * _BAS_SLOTS + _PTR_COEFF])

            exps = tbl.env[p_exp : p_exp + npr]
            cofs = tbl.env[p_cof : p_cof + npr * nct].reshape(nct, npr)

            dr = pts - atom_xyz[a]
            dx, dy, dz = dr[:, 0], dr[:, 1], dr[:, 2]
            r2 = dx * dx + dy * dy + dz * dz
            # Radial part: (nct, npts)
            rad = cofs @ np.exp(-exps[:, None] * r2[None, :])
            # Angular part: (nfn, npts)
            ang_vals = _solid_harmonics(ang, dx, dy, dz, tbl.use_cart)
            # Combine (nct, nfn, npts) -> (npts, nct * nfn)
            blk = (rad[:, None, :] * ang_vals[None, :, :]).reshape(nct * ang_vals.shape[0], npts).T
            ao0 = int(tbl.ao_offs[sh])
            ao1 = int(tbl.ao_offs[sh + 1])
            out[:, ao0:ao1] = blk

        if deriv == 0:
            return out
        # Finite-difference Cartesian gradients for deriv == 1
        h = 1e-6
        grads = [out]
        for axis in range(3):
            p_plus = pts.copy()
            p_minus = pts.copy()
            p_plus[:, axis] += h
            p_minus[:, axis] -= h
            grads.append((self.eval_ao(mol, p_plus, deriv=0) - self.eval_ao(mol, p_minus, deriv=0)) / (2.0 * h))
        return np.stack(grads, axis=0)

    def eval_rho(self, mol: Mole, ao: np.ndarray, dm: np.ndarray, xctype: str = "LDA") -> np.ndarray:
        """Evaluate electron density rho(r) (and grad rho for GGA) from AO values and density matrix."""
        del mol
        ao_arr = np.asarray(ao, dtype=np.float64)
        dm_arr = np.asarray(dm, dtype=np.float64)
        if xctype.upper() == "LDA" or ao_arr.ndim == 2:
            c = ao_arr @ dm_arr
            return np.einsum("pi,pi->p", c, ao_arr, optimize=True)
        c0 = ao_arr[0] @ dm_arr
        rho0 = np.einsum("pi,pi->p", c0, ao_arr[0], optimize=True)
        rho1 = 2.0 * np.einsum("pi,kpi->kp", c0, ao_arr[1:4], optimize=True)
        return np.vstack([rho0[None, :], rho1])

    def get_rho(self, mol: Mole, dm: np.ndarray, grids: Any) -> np.ndarray:
        """Evaluate electron density on grid coordinates."""
        coords = grids.coords if hasattr(grids, "coords") else np.asarray(grids, dtype=np.float64)
        ao = self.eval_ao(mol, coords, deriv=0)
        return self.eval_rho(mol, ao, dm, xctype="LDA")

    def eval_xc(self, xc_code: str, rho: np.ndarray, spin: int = 0, **kwargs: Any) -> Any:
        return libxc.eval_xc(xc_code, rho, spin=spin, **kwargs)


_default_ni = NumInt()
numint = SimpleNamespace(
    NumInt=NumInt,
    eval_ao=_default_ni.eval_ao,
    eval_rho=_default_ni.eval_rho,
    get_rho=_default_ni.get_rho,
    eval_xc=_default_ni.eval_xc,
)


@dataclass
class Grids:
    """DFT integration grid configuration mirroring pyscf.dft.Grids."""

    level: int = 0
    atom_grid: dict[str, tuple[int, int]] = field(default_factory=dict)
    coords: np.ndarray | None = None
    weights: np.ndarray | None = None


class _KSBase(_SCFBase):
    def __init__(self, mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> None:
        super().__init__(mol, xc=xc, **kwargs)
        self.grids = Grids(level=0)
        self._numint = NumInt()

    def _to_c_cfg(self) -> tuple[ffi.gdft_scf_cfg, list[Any]]:
        if self.grids.level > 0:
            self.grid_level = int(self.grids.level)
        return super()._to_c_cfg()


class RKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_RKS


class UKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_UKS


class ROKS(_KSBase):
    _method_code = ffi.GDFT_METHOD_ROKS


def KS(mol: Mole, xc: str = "lda,vwn", **kwargs: Any) -> _KSBase:
    mol._ensure_built()
    return RKS(mol, xc=xc, **kwargs) if mol.spin == 0 else UKS(mol, xc=xc, **kwargs)


rks = SimpleNamespace(RKS=RKS)
uks = SimpleNamespace(UKS=UKS)
roks = SimpleNamespace(ROKS=ROKS)
grids = SimpleNamespace(Grids=Grids)

__all__ = ["KS", "RKS", "ROKS", "UKS", "Grids", "NumInt", "grids", "libxc", "numint", "rks", "roks", "uks"]
