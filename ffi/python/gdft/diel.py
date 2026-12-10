"""Shimazaki dielectric-dependent hybrids (DDH/DD-DFT), RPA dielectric, DIPRO coupling, and GMO kernels.

All energies, dielectric-dependent hybrid parameters, electronic couplings, and response quantities are returned in atomic units (Hartree, bohr) unless noted otherwise.
"""

from __future__ import annotations

import ctypes
import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import g16
from ._bridge import require_lib_gdft
from ._intor import get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole

_DDH_KINDS: dict[str, int] = {
    "dd-svwn": ffi.GDFT_DDH_SVWN,
    "svwn": ffi.GDFT_DDH_SVWN,
    "dd-blyp": ffi.GDFT_DDH_BLYP,
    "blyp": ffi.GDFT_DDH_BLYP,
    "ds-svwn": ffi.GDFT_DDH_DS_SVWN,
    "ds-ex-vwn": ffi.GDFT_DDH_DS_EX_VWN,
    "ds-ex-lyp": ffi.GDFT_DDH_DS_EX_LYP,
    "ddft-vwn": ffi.GDFT_DDH_DDFT_VWN,
}

_RE_EPS_RPA = re.compile(r"Static RPA dielectric constant\s*=\s*([+-]?\d+\.\d+)")
_RE_MOL_VOL = re.compile(r"Molecular volume\s*=\s*([+-]?\d+\.\d+)")


@dataclass
class DDHParams:
    """Shimazaki dielectric-dependent hybrid mixing weights and screening parameters."""

    kind: str
    eps_inf: float
    rho_bar: float
    b_bechstedt: float
    hyb_x: float
    hyb_lr: float
    omega: float
    w_slater: float
    w_b88: float
    w_vwn: float
    w_lyp: float
    k_f: float
    k_tf: float
    k_tf_tilde: float
    f_scr: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize dielectric-dependent hybrid parameters to a plain dictionary."""
        return {
            "kind": self.kind,
            "eps_inf": self.eps_inf,
            "rho_bar": self.rho_bar,
            "b_bechstedt": self.b_bechstedt,
            "hyb_x": self.hyb_x,
            "hyb_lr": self.hyb_lr,
            "omega": self.omega,
            "w_slater": self.w_slater,
            "w_b88": self.w_b88,
            "w_vwn": self.w_vwn,
            "w_lyp": self.w_lyp,
            "k_f": self.k_f,
            "k_tf": self.k_tf,
            "k_tf_tilde": self.k_tf_tilde,
            "f_scr": self.f_scr,
        }

    def to_json(self) -> str:
        """Serialize dielectric-dependent hybrid parameters to a JSON string."""
        return json.dumps(self.to_dict())


@dataclass
class DielectricResult:
    """Result of a Shimazaki static RPA dielectric calculation."""

    e_tot: float | None
    eps_rpa: float | None
    volume_bohr3: float | None
    converged: bool
    log: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize dielectric screening results and total energy to a plain dictionary."""
        return {
            "e_tot": self.e_tot,
            "eps_rpa": self.eps_rpa,
            "volume_bohr3": self.volume_bohr3,
            "converged": self.converged,
            "log": self.log,
        }

    def to_json(self) -> str:
        """Serialize dielectric screening results to a JSON string."""
        return json.dumps(self.to_dict())


@dataclass
class CouplingResult:
    """Fragment electronic coupling matrices from compiled C11 DIPRO."""

    h_proj: np.ndarray
    s_mo: np.ndarray
    j_eff: np.ndarray
    h_eff: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Serialize projected Hamiltonian and MO overlap coupling matrices to a plain dictionary."""
        return {
            "h_proj": self.h_proj.tolist(),
            "s_mo": self.s_mo.tolist(),
            "j_eff": self.j_eff.tolist(),
            "h_eff": self.h_eff.tolist(),
        }

    def to_json(self) -> str:
        """Serialize diabatic coupling results to a JSON string."""
        return json.dumps(self.to_dict())


def ddh_params(
    eps_inf: float,
    kind: str = "dd-svwn",
    *,
    rho_bar: float = 0.03,
    b_bechstedt: float = 2.5,
) -> DDHParams:
    """Compute Shimazaki DDH/screened-exchange parameters via compiled C11 gdft_ddh_params."""
    key = kind.strip().lower()
    if key not in _DDH_KINDS:
        raise GDFTValidationError(
            f"Unknown DDH functional kind {kind!r}; expected one of {sorted(_DDH_KINDS)}",
            field="kind",
        )
    if not (eps_inf >= 1.0):
        raise GDFTValidationError(f"eps_inf must be >= 1.0, got {eps_inf}", field="eps_inf")
    out = ffi.gdft_ddh_param()
    rc = require_lib_gdft().gdft_ddh_params(
        _DDH_KINDS[key],
        float(eps_inf),
        float(rho_bar),
        float(b_bechstedt),
        ctypes.byref(out),
    )
    if rc != 0:
        raise GDFTError(f"gdft_ddh_params failed with rc={rc}", code=rc)
    return DDHParams(
        kind=key,
        eps_inf=float(eps_inf),
        rho_bar=float(rho_bar),
        b_bechstedt=float(b_bechstedt),
        hyb_x=float(out.hyb_x),
        hyb_lr=float(out.hyb_lr),
        omega=float(out.omega),
        w_slater=float(out.w_slater),
        w_b88=float(out.w_b88),
        w_vwn=float(out.w_vwn),
        w_lyp=float(out.w_lyp),
        k_f=float(out.k_f),
        k_tf=float(out.k_tf),
        k_tf_tilde=float(out.k_tf_tilde),
        f_scr=float(out.f_scr),
    )


def dielectric(
    mol: Mole,
    *,
    method: str = "b3lyp",
    basis: str | None = None,
    nproc: int = 0,
) -> DielectricResult:
    """Run an in-memory Shimazaki static RPA dielectric calculation (`Pop=Dielectric`)."""
    job = g16.G16Job.from_mol(mol, method=method, basis=basis, pop="dielectric", nproc=nproc)
    res = job.run()
    m_eps = _RE_EPS_RPA.search(res.log)
    m_vol = _RE_MOL_VOL.search(res.log)
    return DielectricResult(
        e_tot=res.e_tot,
        eps_rpa=float(m_eps.group(1)) if m_eps else None,
        volume_bohr3=float(m_vol.group(1)) if m_vol else None,
        converged=res.converged,
        log=res.log,
    )


def dd_dft(
    mol: Mole,
    *,
    method: str = "DD-SVWN",
    basis: str | None = None,
    opt: bool = False,
    freq: bool = False,
    nproc: int = 0,
) -> g16.G16Result:
    """Run a self-consistent Shimazaki dielectric-dependent hybrid (e.g. DD-SVWN, DD-BLYP) in memory."""
    job = g16.G16Job.from_mol(mol, method=method, basis=basis, opt=opt, freq=freq, nproc=nproc)
    return job.run()


_BLAS_PTR: Any = None


def _blas_ptr() -> Any:
    global _BLAS_PTR
    if _BLAS_PTR is None:
        _BLAS_PTR = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return _BLAS_PTR


def dipro_coupling(
    ca: np.ndarray,
    cb: np.ndarray,
    f_ab: np.ndarray,
    s_ab: np.ndarray,
    *,
    ea: np.ndarray | None = None,
    eb: np.ndarray | None = None,
    sa: np.ndarray | None = None,
    sb: np.ndarray | None = None,
    cap_mask_a: np.ndarray | None = None,
    cap_mask_b: np.ndarray | None = None,
) -> CouplingResult:
    """Compute fragment electronic couplings via compiled C11 gdft_coupling_dipro."""
    ca_c = np.ascontiguousarray(ca, dtype=np.float64)
    cb_c = np.ascontiguousarray(cb, dtype=np.float64)
    f_c = np.ascontiguousarray(f_ab, dtype=np.float64)
    s_c = np.ascontiguousarray(s_ab, dtype=np.float64)
    if ca_c.ndim != 2 or cb_c.ndim != 2 or f_c.ndim != 2 or s_c.ndim != 2:
        raise GDFTValidationError("ca, cb, f_ab, s_ab must be 2D matrices")
    na, ma = ca_c.shape
    nb, mb = cb_c.shape
    nab = f_c.shape[0]
    if f_c.shape != (nab, nab) or s_c.shape != (nab, nab):
        raise GDFTValidationError("f_ab and s_ab must be square matrices of identical dimension")
    mtot = ma + mb
    h_out = np.zeros((mtot, mtot), dtype=np.float64)
    s_out = np.zeros((mtot, mtot), dtype=np.float64)
    j_out = np.zeros((ma, mb), dtype=np.float64)
    heff_out = np.zeros((mtot, mtot), dtype=np.float64)

    def _opt_d(arr: np.ndarray | None) -> Any:
        if arr is None:
            return None
        c = np.ascontiguousarray(arr, dtype=np.float64)
        return c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def _opt_i8(arr: np.ndarray | None) -> Any:
        if arr is None:
            return None
        c = np.ascontiguousarray(arr, dtype=np.int8)
        return c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

    rc = require_lib_gdft().gdft_coupling_dipro(
        _blas_ptr(),
        na,
        ma,
        ca_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _opt_d(ea),
        _opt_d(sa),
        _opt_i8(cap_mask_a),
        nb,
        mb,
        cb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _opt_d(eb),
        _opt_d(sb),
        _opt_i8(cap_mask_b),
        nab,
        f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        j_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        heff_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise GDFTError(f"gdft_coupling_dipro failed with rc={rc}", code=rc)
    return CouplingResult(h_proj=h_out, s_mo=s_out, j_eff=j_out, h_eff=heff_out)


def gmo_overlap(gmo: np.ndarray, ovlp: np.ndarray) -> np.ndarray:
    """Compute group MO overlap S_gmo = C^T S C via compiled C11 gdft_gmo_overlap."""
    g_c = np.ascontiguousarray(gmo, dtype=np.float64)
    s_c = np.ascontiguousarray(ovlp, dtype=np.float64)
    nao, norb = g_c.shape
    out = np.zeros((norb, norb), dtype=np.float64)
    rc = require_lib_gdft().gdft_gmo_overlap(
        _blas_ptr(),
        nao,
        norb,
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise GDFTError(f"gdft_gmo_overlap failed with rc={rc}", code=rc)
    return out


def gmo_orthonorm(gmo: np.ndarray, ovlp: np.ndarray, *, lowdin: bool = True) -> np.ndarray:
    """Orthonormalize group MOs via compiled C11 gdft_gmo_orthonorm."""
    g_c = np.ascontiguousarray(gmo, dtype=np.float64)
    s_c = np.ascontiguousarray(ovlp, dtype=np.float64)
    nao, norb = g_c.shape
    out = np.zeros((nao, norb), dtype=np.float64)
    rc = require_lib_gdft().gdft_gmo_orthonorm(
        _blas_ptr(),
        nao,
        norb,
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1 if lowdin else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise GDFTError(f"gdft_gmo_orthonorm failed with rc={rc}", code=rc)
    return out


def gmo_nn_intra(mol: Mole) -> float:
    """Intra-fragment nuclear repulsion energy via compiled C11 gdft_gmo_nn_intra."""
    mol._ensure_built()
    z = np.ascontiguousarray(mol.atom_charges(), dtype=np.float64)
    xyz = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    return float(
        require_lib_gdft().gdft_gmo_nn_intra(
            mol.natm,
            z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )


def gmo_nn_inter(mol_a: Mole, mol_b: Mole) -> float:
    """Inter-fragment nuclear repulsion energy via compiled C11 gdft_gmo_nn_inter."""
    mol_a._ensure_built()
    mol_b._ensure_built()
    za = np.ascontiguousarray(mol_a.atom_charges(), dtype=np.float64)
    xyza = np.ascontiguousarray(mol_a.atom_coords(unit="Bohr"), dtype=np.float64)
    zb = np.ascontiguousarray(mol_b.atom_charges(), dtype=np.float64)
    xyzb = np.ascontiguousarray(mol_b.atom_coords(unit="Bohr"), dtype=np.float64)
    return float(
        require_lib_gdft().gdft_gmo_nn_inter(
            mol_a.natm,
            za.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xyza.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mol_b.natm,
            zb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xyzb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )


__all__ = [
    "CouplingResult",
    "DDHParams",
    "DielectricResult",
    "dd_dft",
    "ddh_params",
    "dielectric",
    "dipro_coupling",
    "gmo_nn_inter",
    "gmo_nn_intra",
    "gmo_orthonorm",
    "gmo_overlap",
]
