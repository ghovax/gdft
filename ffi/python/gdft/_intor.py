"""Compiled C11 one-electron integral and libcint table bridge (zero Python hot loops)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ffi as ffi
from ._bridge import c_str, require_lib_g16, require_lib_gdft
from .errors import GDFTError, GDFTValidationError

if TYPE_CHECKING:
    from .gto import Mole

_ATM_SLOTS = 6
_BAS_SLOTS = 8
_PTR_ENV_START = 20
_CHARGE_OF = 0
_PTR_COORD = 1
_ATOM_OF = 0
_ANG_OF = 1
_NPRIM_OF = 2
_NCTR_OF = 3
_PTR_EXP = 5
_PTR_COEFF = 6


def _nfn(ang: int, cart: bool) -> int:
    return (ang + 1) * (ang + 2) // 2 if cart else (2 * ang + 1)


@dataclass
class _CintTables:
    natm: int
    nbas: int
    nao: int
    atm: np.ndarray
    bas: np.ndarray
    env: np.ndarray
    ao_offs: np.ndarray
    ci: ffi.gdft_cint
    bl: Any


def _init_c_job(mol: Mole, *, cart: bool | None = None) -> tuple[ffi.gdft_job, Any, Any, list[Any]]:
    """Initialize a C gdft_job via g16_job_init to obtain basis tables, libcint pointers, and BLAS table."""
    mol._ensure_built()
    lib16 = require_lib_g16()
    bkey = lib16.gjf_basis_key(c_str(mol.basis))
    if not bkey:
        raise GDFTValidationError(f"unknown basis set '{mol.basis}'", code=ffi.GDFT_ERR_BASIS, field="basis")

    use_cart = mol.cart if cart is None else bool(cart)
    in_job = ffi.gjf_job()
    in_job.func = 0  # GJF_HF
    in_job.basis = bkey
    in_job.label = bkey
    in_job.charge = int(mol.charge)
    in_job.mult = int(mol.spin) + 1
    in_job.unres = 1 if mol.spin != 0 else 0
    in_job.cartd = 1 if use_cart else 0
    in_job.natm = int(mol.natm)

    z_arr = np.ascontiguousarray(mol._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol._xyz_bohr, dtype=np.float64).reshape(-1)
    ghost_arr = np.ascontiguousarray(mol._ghost, dtype=np.int32)
    if len(z_arr) > 512:
        raise GDFTValidationError("molecule exceeds 512 atoms", code=ffi.GDFT_ERR_PARAM, field="atom")
    ctypes.memmove(in_job.z, z_arr.ctypes.data, z_arr.nbytes)
    ctypes.memmove(in_job.xyz, xyz_arr.ctypes.data, xyz_arr.nbytes)

    fn_handle = lib16.g16_func_open(0)
    if not fn_handle:
        raise GDFTError("g16_func_open(HF) failed", code=ffi.GDFT_ERR_RUNTIME)

    job = ffi.gdft_job()
    err_buf = ctypes.create_string_buffer(512)
    rc = lib16.g16_job_init(ctypes.byref(job), ctypes.byref(in_job), fn_handle, 0, err_buf, 512)
    if rc != 0:
        lib16.g16_func_close(fn_handle)
        msg = err_buf.value.decode("utf-8", errors="replace") or "g16_job_init failed"
        raise GDFTValidationError(msg, code=ffi.GDFT_ERR_BASIS, field="basis")

    keep: list[Any] = [in_job, z_arr, xyz_arr, ghost_arr, bkey]
    return job, fn_handle, lib16, keep


def _build_cint_tables(mol: Mole, *, cart: bool | None = None) -> _CintTables:
    """Construct libcint atm/bas/env/ao_offs tables matching src/drv/mol.c."""
    job, fn_handle, lib16, _keep = _init_c_job(mol, cart=cart)
    try:
        use_cart = bool(job.cartd)
        elem_map: dict[int, ffi.gdft_elem] = {}
        basis_name = job.basis
        for i in range(int(job.nelem)):
            eb = job.elems[i]
            if eb.basis == basis_name:
                elem_map[int(eb.z)] = eb

        natm = int(mol.natm)
        z_arr = mol._z
        xyz_arr = mol._xyz_bohr
        ghost_arr = mol._ghost

        nbas = 0
        nprim_tot = 0
        ncoeff_tot = 0
        nao = 0
        for a in range(natm):
            eb = elem_map.get(int(z_arr[a]))
            if eb is None:
                raise GDFTValidationError(
                    f"basis '{mol.basis}' has no definition for Z={int(z_arr[a])}",
                    code=ffi.GDFT_ERR_BASIS,
                    field="basis",
                )
            nbas += int(eb.nshell)
            for s in range(int(eb.nshell)):
                sh = eb.shs[s]
                nprim_tot += int(sh.nprim)
                ncoeff_tot += int(sh.nprim) * int(sh.nctr)
                nao += int(sh.nctr) * _nfn(int(sh.l), use_cart)

        atm = np.zeros(natm * _ATM_SLOTS, dtype=np.int32)
        bas = np.zeros(nbas * _BAS_SLOTS, dtype=np.int32)
        env = np.zeros(_PTR_ENV_START + 3 * natm + nprim_tot + ncoeff_tot + 64, dtype=np.float64)
        ao_offs = np.zeros(nbas + 1, dtype=np.int64)

        off = _PTR_ENV_START
        for a in range(natm):
            eb = elem_map[int(z_arr[a])]
            ncore = int(eb.ecp.contents.ncore) if bool(eb.ecp) else 0
            zval = 0 if int(ghost_arr[a]) else (int(z_arr[a]) - ncore)
            atm[a * _ATM_SLOTS + _CHARGE_OF] = zval
            atm[a * _ATM_SLOTS + _PTR_COORD] = off
            env[off : off + 3] = xyz_arr[a]
            off += 3

        sh_idx = 0
        ao_cur = 0
        for a in range(natm):
            eb = elem_map[int(z_arr[a])]
            for s in range(int(eb.nshell)):
                sh = eb.shs[s]
                npr = int(sh.nprim)
                nct = int(sh.nctr)
                ang = int(sh.l)
                bas[sh_idx * _BAS_SLOTS + _ATOM_OF] = a
                bas[sh_idx * _BAS_SLOTS + _ANG_OF] = ang
                bas[sh_idx * _BAS_SLOTS + _NPRIM_OF] = npr
                bas[sh_idx * _BAS_SLOTS + _NCTR_OF] = nct
                bas[sh_idx * _BAS_SLOTS + _PTR_EXP] = off
                env[off : off + npr] = np.ctypeslib.as_array(sh.expn, shape=(npr,))
                off += npr
                bas[sh_idx * _BAS_SLOTS + _PTR_COEFF] = off
                nc = npr * nct
                env[off : off + nc] = np.ctypeslib.as_array(sh.coeffs, shape=(nc,))
                off += nc
                ao_offs[sh_idx] = ao_cur
                ao_cur += nct * _nfn(ang, use_cart)
                sh_idx += 1
        ao_offs[nbas] = ao_cur

        ci_copy = ffi.gdft_cint()
        ctypes.memmove(ctypes.byref(ci_copy), job.ci, ctypes.sizeof(ffi.gdft_cint))
        bl_ptr = job.bl
        return _CintTables(
            natm=natm,
            nbas=nbas,
            nao=nao,
            atm=atm,
            bas=bas,
            env=env,
            ao_offs=ao_offs,
            ci=ci_copy,
            bl=bl_ptr,
        )
    finally:
        lib16.g16_func_close(fn_handle)


def mol_nao(mol: Mole, *, cart: bool | None = None) -> int:
    """Return total number of atomic orbitals (AO basis functions) for mol."""
    return _build_cint_tables(mol, cart=cart).nao


def get_blas_ptr(mol: Mole) -> Any:
    """Return the static C gdft_blas* table pointer initialized by libgdft_g16."""
    return _build_cint_tables(mol).bl


_INTOR_MAP: dict[str, tuple[str, int, int]] = {
    "int1e_ovlp": ("ovlp", 1, 1),
    "int1e_kin": ("kin", 1, 1),
    "int1e_nuc": ("nuc", 1, 1),
    "int1e_r": ("r", 3, 0),
    "int1e_rr": ("rr", 9, 0),
    "int1e_rinv": ("rinv", 1, 1),
}


def eval_intor(mol: Mole, intor_name: str, *, comp: int | None = None, hermi: int = 0) -> np.ndarray:
    """Evaluate a 1-electron AO integral matrix via compiled C11 gdft_int_mat."""
    raw = intor_name.strip().lower()
    cart_override: bool | None = None
    if raw.endswith("_cart"):
        cart_override = True
        base = raw[:-5]
    elif raw.endswith("_sph"):
        cart_override = False
        base = raw[:-4]
    else:
        base = raw

    spec = _INTOR_MAP.get(base)
    if spec is None:
        supported = ", ".join(sorted(_INTOR_MAP))
        raise GDFTValidationError(
            f"unsupported integral '{intor_name}' (supported: {supported})",
            code=ffi.GDFT_ERR_PARAM,
            field="intor",
        )

    ci_field, default_comp, default_herm = spec
    ncomp = default_comp if comp is None else int(comp)
    use_herm = int(hermi) if hermi else default_herm

    tbl = _build_cint_tables(mol, cart=cart_override)
    fn_ptr = int(getattr(tbl.ci, ci_field))
    if fn_ptr == 0:
        raise GDFTError(f"integral kernel '{intor_name}' unavailable", code=ffi.GDFT_ERR_RUNTIME)

    lib = require_lib_gdft()
    atm_p = tbl.atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    bas_p = tbl.bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    env_p = tbl.env.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    offs_p = tbl.ao_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    shs = np.array([0, tbl.nbas], dtype=np.int64)
    shs_p = shs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    wsize = int(lib.gdft_query_work(fn_ptr, 2, atm_p, tbl.natm, bas_p, tbl.nbas, env_p))
    out = np.zeros((ncomp, tbl.nao, tbl.nao), dtype=np.float64)
    out_p = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    lib.gdft_int_mat(
        fn_ptr,
        0,
        wsize,
        out_p,
        offs_p,
        shs_p,
        shs_p,
        use_herm,
        ncomp,
        tbl.nao,
        tbl.nao,
        atm_p,
        tbl.natm,
        bas_p,
        tbl.nbas,
        env_p,
        0,
    )
    return out[0] if ncomp == 1 else out


__all__ = ["eval_intor", "get_blas_ptr", "mol_nao"]
