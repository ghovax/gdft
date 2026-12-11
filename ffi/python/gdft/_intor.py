"""Compiled C11 one-electron integral and libcint table bridge (zero Python hot loops)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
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
    ncore: np.ndarray
    sh_atom: np.ndarray
    sh_l: np.ndarray
    sh_nctr: np.ndarray
    use_cart: bool
    ci: ffi.gdft_cint
    bl: Any


def _init_c_job(mol: Mole, *, cart: bool | None = None) -> tuple[ffi.gdft_job, Any, Any, list[Any]]:
    """Initialize a C gdft_job via gdft_job_setup to obtain basis tables, libcint pointers, and BLAS table."""
    mol._ensure_built()
    lib = require_lib_gdft()
    spec, keep = mol._c_spec()
    use_cart = mol.cart if cart is None else bool(cart)
    spec.cart = 1 if use_cart else 0
    fn_handle = lib.gdft_func_open(0)
    if not fn_handle:
        raise GDFTError("gdft_func_open(HF) failed", code=ffi.GDFT_ERR_RUNTIME)
    scf_cfg = ffi.gdft_scf_cfg()
    scf_cfg.method = ffi.GDFT_METHOD_UHF if mol.spin != 0 else ffi.GDFT_METHOD_RHF
    scf_cfg.density_fit = 1
    ncore = np.zeros(max(1, mol.natm), dtype=np.int32)
    job = ffi.gdft_job()
    err_buf = ctypes.create_string_buffer(512)
    rc = lib.gdft_job_setup(
        ctypes.byref(job),
        ctypes.byref(spec),
        ctypes.byref(scf_cfg),
        fn_handle,
        1,
        ncore.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err_buf,
        512,
    )
    if rc != 0:
        lib.gdft_func_close(fn_handle)
        msg = err_buf.value.decode("utf-8", errors="replace") or "gdft_job_setup failed"
        raise GDFTValidationError(msg, code=ffi.GDFT_ERR_BASIS, field="basis")
    return job, fn_handle, lib, [spec, scf_cfg, keep, ncore]


def _ecp_ncore_total(mol: Mole) -> int:
    """Return total ECP core electrons replaced across non-ghost atoms."""
    job, fn_handle, lib, _keep = _init_c_job(mol)
    try:
        basis_name = job.basis
        ncore_by_z: dict[int, int] = {}
        for i in range(int(job.nelem)):
            eb = job.elems[i]
            if eb.basis == basis_name:
                ncore_by_z[int(eb.z)] = int(eb.ecp.contents.ncore) if bool(eb.ecp) else 0
        return sum(ncore_by_z.get(int(mol._z[a]), 0) for a in range(int(mol.natm)) if not mol._ghost[a])
    finally:
        lib.gdft_func_close(fn_handle)


def _build_cint_tables(mol: Mole, *, cart: bool | None = None) -> _CintTables:
    """Construct libcint atm/bas/env/ao_offs tables matching src/drv/mol.c."""
    job, fn_handle, _lib, _keep = _init_c_job(mol, cart=cart)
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
        ncore_arr = np.zeros(natm, dtype=np.int32)
        sh_atom = np.zeros(nbas, dtype=np.int32)
        sh_l = np.zeros(nbas, dtype=np.int32)
        sh_nctr = np.zeros(nbas, dtype=np.int32)

        off = _PTR_ENV_START
        for a in range(natm):
            eb = elem_map[int(z_arr[a])]
            ncore = int(eb.ecp.contents.ncore) if bool(eb.ecp) else 0
            ncore_arr[a] = ncore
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
                sh_atom[sh_idx] = a
                sh_l[sh_idx] = ang
                sh_nctr[sh_idx] = nct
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
            ncore=ncore_arr,
            sh_atom=sh_atom,
            sh_l=sh_l,
            sh_nctr=sh_nctr,
            use_cart=use_cart,
            ci=ci_copy,
            bl=bl_ptr,
        )
    finally:
        require_lib_gdft().gdft_func_close(fn_handle)


def mol_nao(mol: Mole, *, cart: bool | None = None) -> int:
    """Return total number of atomic orbitals (AO basis functions) for mol."""
    return _build_cint_tables(mol, cart=cart).nao


_DEFAULT_BLAS_PTR: Any = None


def get_blas_ptr(mol: Mole) -> Any:
    """Return the static C gdft_blas* table pointer initialized by libgdft."""
    global _DEFAULT_BLAS_PTR
    bl = _build_cint_tables(mol).bl
    if _DEFAULT_BLAS_PTR is None and bl:
        _DEFAULT_BLAS_PTR = ctypes.cast(bl, ctypes.POINTER(ffi.gdft_blas))
    return bl


def default_blas_ptr() -> ctypes.POINTER(ffi.gdft_blas):
    """Return the shared static C gdft_blas* table pointer without per-module dummy Mole builds."""
    global _DEFAULT_BLAS_PTR
    if _DEFAULT_BLAS_PTR is not None:
        return _DEFAULT_BLAS_PTR
    lib = require_lib_gdft()
    if hasattr(lib, "gdft_default_blas"):
        fn = lib.gdft_default_blas
        fn.argtypes = []
        fn.restype = ctypes.POINTER(ffi.gdft_blas)
        ptr = fn()
        if ptr:
            _DEFAULT_BLAS_PTR = ptr
            return _DEFAULT_BLAS_PTR
    from .gto import Mole

    job, fn_handle, lib, _keep = _init_c_job(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    try:
        _DEFAULT_BLAS_PTR = ctypes.cast(job.bl, ctypes.POINTER(ffi.gdft_blas))
    finally:
        lib.gdft_func_close(fn_handle)
    return _DEFAULT_BLAS_PTR


_INTOR_MAP: dict[str, tuple[str, int, int]] = {
    "int1e_ovlp": ("ovlp", 1, 1),
    "int1e_kin": ("kin", 1, 1),
    "int1e_nuc": ("nuc", 1, 1),
    "int1e_r": ("r", 3, 0),
    "int1e_rr": ("rr", 9, 0),
    "int1e_rinv": ("rinv", 1, 1),
    "int1e_pnucp": ("pnucp", 1, 1),
    "int1e_ipovlp": ("ipovlp", 3, 0),
    "int1e_ipkin": ("ipkin", 3, 0),
    "int1e_ipnuc": ("ipnuc", 3, 0),
    "int1e_iprinv": ("iprinv", 3, 0),
    "int1e_rxp": ("rxp", 3, 0),
    "int1e_giao_irjxp": ("giao_irjxp", 3, 0),
}


def _parse_intor_name(intor_name: str) -> tuple[str, bool | None]:
    raw = intor_name.strip().lower()
    if raw.endswith("_cart"):
        return raw[:-5], True
    if raw.endswith("_sph"):
        return raw[:-4], False
    return raw, None


class _GdftMol(ctypes.Structure):
    """Exact mirror of internal C ``gdft_mol`` (``src/drv/priv.h``) for C11 basis/XC kernels."""

    _fields_ = [
        ("natm", ctypes.c_int),
        ("nbas", ctypes.c_int),
        ("nao", ctypes.c_int),
        ("nelec", ctypes.c_int),
        ("nocc", ctypes.c_int),
        ("nspin", ctypes.c_int),
        ("nel", ctypes.c_int * 2),
        ("atm", ctypes.POINTER(ctypes.c_int)),
        ("bas", ctypes.POINTER(ctypes.c_int)),
        ("z", ctypes.POINTER(ctypes.c_int)),
        ("env", ctypes.POINTER(ctypes.c_double)),
        ("xyz_d", ctypes.POINTER(ctypes.c_double)),
        ("xyz_f", ctypes.POINTER(ctypes.c_double)),
        ("env_len", ctypes.c_int),
        ("ao_offs", ctypes.POINTER(ctypes.c_int64)),
        ("ao_sh", ctypes.POINTER(ctypes.c_int64)),
        ("sh_atm", ctypes.POINTER(ctypes.c_int64)),
        ("ctrs", ctypes.POINTER(ctypes.c_double)),
        ("expn", ctypes.POINTER(ctypes.c_double)),
        ("coeffs", ctypes.POINTER(ctypes.c_double)),
        ("min_exp", ctypes.POINTER(ctypes.c_double)),
        ("zval", ctypes.POINTER(ctypes.c_int)),
        ("sym_z", ctypes.POINTER(ctypes.c_int)),
        ("ecp", ctypes.c_void_p),
        ("necp", ctypes.c_int),
        ("atoms", ctypes.POINTER(ctypes.c_int64)),
        ("lmom", ctypes.POINTER(ctypes.c_int64)),
        ("prim0", ctypes.POINTER(ctypes.c_int64)),
        ("nprim", ctypes.POINTER(ctypes.c_int64)),
        ("c0", ctypes.POINTER(ctypes.c_int64)),
        ("nctr", ctypes.POINTER(ctypes.c_int64)),
        ("fn0", ctypes.POINTER(ctypes.c_int64)),
        ("nfn", ctypes.POINTER(ctypes.c_int64)),
        ("xc_basis", ffi.gdft_xcbas),
    ]


def _bind_mol_xc_fns(lib: Any) -> None:
    if getattr(lib, "_gdft_mol_xc_bound", False):
        return
    lib.gdft_mol_init.argtypes = [ctypes.POINTER(_GdftMol), ctypes.POINTER(ffi.gdft_job)]
    lib.gdft_mol_init.restype = ctypes.c_int
    lib.gdft_mol_free.argtypes = [ctypes.POINTER(_GdftMol)]
    lib.gdft_mol_free.restype = None
    lib.gdft_xc_bas_eval.argtypes = [
        ctypes.POINTER(ffi.gdft_xcbas),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gdft_xc_bas_eval.restype = ctypes.c_int
    lib._gdft_mol_xc_bound = True


def eval_gto_c11(
    mol: Mole,
    coords: np.ndarray,
    *,
    deriv: int = 0,
    cart: bool | None = None,
    shls_slice: tuple[int, int] | None = None,
) -> np.ndarray:
    """Evaluate AO values and analytical Cartesian derivatives up to order 2 via C11 ``gdft_xc_bas_eval``."""
    order = int(deriv)
    if order < 0 or order > 2:
        raise GDFTValidationError(
            f"deriv={order} not supported (expected 0, 1, or 2)",
            code=ffi.GDFT_ERR_PARAM,
            field="deriv",
        )
    pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    npt = int(pts.shape[0])
    ncomp = (order + 1) * (order + 2) * (order + 3) // 6
    job, fn_handle, _lib, _keep = _init_c_job(mol, cart=cart)
    lib = require_lib_gdft()
    _bind_mol_xc_fns(lib)
    cm = _GdftMol()
    rc = int(lib.gdft_mol_init(ctypes.byref(cm), ctypes.byref(job)))
    if rc != 0:
        lib.gdft_func_close(fn_handle)
        raise GDFTError(f"gdft_mol_init failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    try:
        nsh_tot = int(cm.xc_basis.nshell)
        ao_offs = np.ctypeslib.as_array(cm.ao_offs, shape=(nsh_tot + 1,))
        if shls_slice is not None:
            sh0, sh1 = int(shls_slice[0]), int(shls_slice[1])
            if sh0 < 0 or sh1 > nsh_tot or sh0 > sh1:
                raise GDFTValidationError(
                    f"shls_slice ({sh0}, {sh1}) out of range [0, {nsh_tot}]",
                    code=ffi.GDFT_ERR_PARAM,
                    field="shls_slice",
                )
        else:
            sh0, sh1 = 0, nsh_tot
        nact_sh = sh1 - sh0
        nact = int(ao_offs[sh1] - ao_offs[sh0])
        if npt == 0 or nact == 0:
            shape = (npt, nact) if order == 0 else (ncomp, npt, nact)
            return np.zeros(shape, dtype=np.float64)
        shs = np.arange(sh0, sh1, dtype=np.int64)
        pts_soa = np.ascontiguousarray(pts.T, dtype=np.float64)
        buf = np.zeros((ncomp, nact, npt), dtype=np.float64)
        rc2 = int(
            lib.gdft_xc_bas_eval(
                ctypes.byref(cm.xc_basis),
                pts_soa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                npt,
                min(npt, 256),
                order,
                shs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                nact_sh,
                nact,
                0,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc2 != 0:
            raise GDFTError(f"gdft_xc_bas_eval failed (rc={rc2})", code=ffi.GDFT_ERR_RUNTIME)
        if order == 0:
            return np.ascontiguousarray(buf[0].T, dtype=np.float64)
        return np.ascontiguousarray(np.transpose(buf, (0, 2, 1)), dtype=np.float64)
    finally:
        lib.gdft_mol_free(ctypes.byref(cm))
        lib.gdft_func_close(fn_handle)


def _pack_s2(mat: np.ndarray) -> np.ndarray:
    """Pack the lower triangle of ``(..., n, n)`` into ``(..., n*(n+1)//2)`` (PySCF ``s2`` convention)."""
    n = mat.shape[-1]
    tril = np.tril_indices(n)
    return np.ascontiguousarray(mat[..., tril[0], tril[1]], dtype=np.float64)


def _df_reconstruct_c11(
    mol: Mole,
    facs: np.ndarray,
    nfit: int,
    nao: int,
    i0: int,
    ni: int,
    j0: int,
    nj: int,
    k0: int,
    nk: int,
    l0: int,
    nl: int,
) -> np.ndarray:
    """Reconstruct a 4-index ERI tensor block from DF factors via compiled C11 BLAS-3 ``gdft_eri_df_reconstruct``."""
    lib = require_lib_gdft()
    fn = lib.gdft_eri_df_reconstruct
    if not getattr(lib, "_gdft_eri_df_reconstruct_bound", False):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        lib._gdft_eri_df_reconstruct_bound = True
    out = np.empty((ni, nj, nk, nl), dtype=np.float64)
    rc = int(
        fn(
            get_blas_ptr(mol),
            facs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nfit,
            nao,
            i0,
            ni,
            j0,
            nj,
            k0,
            nk,
            l0,
            nl,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_eri_df_reconstruct failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return out


def eval_intor(
    mol: Mole,
    intor_name: str,
    *,
    comp: int | None = None,
    hermi: int = 0,
    aosym: str = "s1",
    out: np.ndarray | None = None,
    shls_slice: tuple[int, ...] | None = None,
    grids: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a 1-electron AO integral matrix (or int2e ERI tensor) via compiled C11 kernels."""
    base, cart_override = _parse_intor_name(intor_name)
    tbl = _build_cint_tables(mol, cart=cart_override)

    if base == "int2e":
        facs = np.ascontiguousarray(build_df_factors(mol, cart=cart_override), dtype=np.float64)
        nfit, nao = int(facs.shape[0]), int(facs.shape[1])
        if shls_slice is not None:
            if len(shls_slice) != 8:
                raise GDFTValidationError(
                    "int2e shls_slice must have 8 elements", code=ffi.GDFT_ERR_PARAM, field="shls_slice"
                )
            i0, i1, j0, j1, k0, k1, l0, l1 = (int(x) for x in shls_slice)
            ai0, ani = int(tbl.ao_offs[i0]), int(tbl.ao_offs[i1] - tbl.ao_offs[i0])
            aj0, anj = int(tbl.ao_offs[j0]), int(tbl.ao_offs[j1] - tbl.ao_offs[j0])
            ak0, ank = int(tbl.ao_offs[k0]), int(tbl.ao_offs[k1] - tbl.ao_offs[k0])
            al0, anl = int(tbl.ao_offs[l0]), int(tbl.ao_offs[l1] - tbl.ao_offs[l0])
        else:
            ai0, ani, aj0, anj, ak0, ank, al0, anl = 0, nao, 0, nao, 0, nao, 0, nao
        res = _df_reconstruct_c11(mol, facs, nfit, nao, ai0, ani, aj0, anj, ak0, ank, al0, anl)
        if out is not None:
            out[...] = res
            return out
        return res

    if base == "int1e_grids" or (base == "int1e_rinv" and grids is not None):
        if grids is None:
            raise GDFTValidationError("grids is required for int1e_grids", code=ffi.GDFT_ERR_PARAM, field="grids")
        pts = np.ascontiguousarray(grids, dtype=np.float64).reshape(-1, 3)
        fn_ptr = int(tbl.ci.rinv)
        if fn_ptr == 0:
            raise GDFTError(f"integral kernel '{intor_name}' unavailable", code=ffi.GDFT_ERR_RUNTIME)
        lib = require_lib_gdft()
        if not getattr(lib, "_gdft_int_mat_grids_bound", False):
            lib.gdft_int_mat_grids.argtypes = [
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.c_int64,
            ]
            lib.gdft_int_mat_grids.restype = ctypes.c_int
            lib._gdft_int_mat_grids_bound = True
        atm_p = tbl.atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        bas_p = tbl.bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        env_work = np.ascontiguousarray(tbl.env, dtype=np.float64)
        env_p = env_work.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        offs_p = tbl.ao_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        wsize = int(lib.gdft_query_work(fn_ptr, 2, atm_p, tbl.natm, bas_p, tbl.nbas, env_p))
        res_g = np.zeros((pts.shape[0], tbl.nao, tbl.nao), dtype=np.float64)
        if pts.shape[0] > 0:
            rc = int(
                lib.gdft_int_mat_grids(
                    fn_ptr,
                    0,
                    wsize,
                    res_g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    int(pts.shape[0]),
                    offs_p,
                    tbl.nao,
                    atm_p,
                    tbl.natm,
                    bas_p,
                    tbl.nbas,
                    env_p,
                    int(env_work.size),
                    0,
                )
            )
            if rc != 0:
                raise GDFTError(f"gdft_int_mat_grids failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        if shls_slice is not None and len(shls_slice) == 4:
            i0, i1, j0, j1 = (int(x) for x in shls_slice)
            res_g = np.ascontiguousarray(
                res_g[:, int(tbl.ao_offs[i0]) : int(tbl.ao_offs[i1]), int(tbl.ao_offs[j0]) : int(tbl.ao_offs[j1])]
            )
        if aosym.lower() in ("s2", "s2ij"):
            res_g = _pack_s2(res_g)
        if out is not None:
            out[...] = res_g
            return out
        return res_g

    spec = _INTOR_MAP.get(base)
    if spec is None:
        supported = ", ".join(sorted([*_INTOR_MAP, "int1e_grids", "int2e"]))
        raise GDFTValidationError(
            f"unsupported integral '{intor_name}' (supported: {supported})",
            code=ffi.GDFT_ERR_PARAM,
            field="intor",
        )

    ci_field, default_comp, default_herm = spec
    ncomp = default_comp if comp is None else int(comp)
    use_herm = int(hermi) if hermi else default_herm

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
    buf = np.zeros((ncomp, tbl.nao, tbl.nao), dtype=np.float64)
    buf_p = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    lib.gdft_int_mat(
        fn_ptr,
        0,
        wsize,
        buf_p,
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
    res = buf[0] if ncomp == 1 else buf
    if shls_slice is not None:
        if len(shls_slice) != 4:
            raise GDFTValidationError(
                "1-electron shls_slice must have 4 elements", code=ffi.GDFT_ERR_PARAM, field="shls_slice"
            )
        i0, i1, j0, j1 = (int(x) for x in shls_slice)
        bi = slice(int(tbl.ao_offs[i0]), int(tbl.ao_offs[i1]))
        bj = slice(int(tbl.ao_offs[j0]), int(tbl.ao_offs[j1]))
        res = np.ascontiguousarray(res[..., bi, bj], dtype=np.float64)
    sym = aosym.strip().lower()
    if sym not in ("s1", "s2", "s2ij", "s2kl", "s4", "s8"):
        raise GDFTValidationError(f"unsupported aosym '{aosym}'", code=ffi.GDFT_ERR_PARAM, field="aosym")
    if out is not None:
        out[...] = res
        return out
    return res


def eval_intor_by_shell(
    mol: Mole,
    intor_name: str,
    shells: tuple[int, ...] | list[int],
    *,
    comp: int | None = None,
    grids: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a single shell block of a 1-electron or 2-electron integral via C11."""
    base, cart_override = _parse_intor_name(intor_name)
    tbl = _build_cint_tables(mol, cart=cart_override)
    sh_list = [int(s) for s in shells]
    for s in sh_list:
        if s < 0 or s >= tbl.nbas:
            raise GDFTValidationError(
                f"shell index {s} out of range [0, {tbl.nbas})",
                code=ffi.GDFT_ERR_PARAM,
                field="shells",
            )
    if base == "int2e":
        if len(sh_list) != 4:
            raise GDFTValidationError("int2e requires 4 shell indices", code=ffi.GDFT_ERR_PARAM, field="shells")
        i, j, k, l_idx = sh_list
        facs = np.ascontiguousarray(build_df_factors(mol, cart=cart_override), dtype=np.float64)
        nfit, nao = int(facs.shape[0]), int(facs.shape[1])
        ai0, ani = int(tbl.ao_offs[i]), int(tbl.ao_offs[i + 1] - tbl.ao_offs[i])
        aj0, anj = int(tbl.ao_offs[j]), int(tbl.ao_offs[j + 1] - tbl.ao_offs[j])
        ak0, ank = int(tbl.ao_offs[k]), int(tbl.ao_offs[k + 1] - tbl.ao_offs[k])
        al0, anl = int(tbl.ao_offs[l_idx]), int(tbl.ao_offs[l_idx + 1] - tbl.ao_offs[l_idx])
        return _df_reconstruct_c11(mol, facs, nfit, nao, ai0, ani, aj0, anj, ak0, ank, al0, anl)

    if len(sh_list) != 2:
        raise GDFTValidationError(
            "1-electron integral requires 2 shell indices", code=ffi.GDFT_ERR_PARAM, field="shells"
        )
    i, j = sh_list
    full = eval_intor(mol, intor_name, comp=comp, grids=grids)
    bi = slice(int(tbl.ao_offs[i]), int(tbl.ao_offs[i + 1]))
    bj = slice(int(tbl.ao_offs[j]), int(tbl.ao_offs[j + 1]))
    return np.ascontiguousarray(full[..., bi, bj])


def build_df_factors(
    mol: Mole,
    *,
    auxbasis: str | None = None,
    cart: bool | None = None,
    tol: float = 1e-12,
    metric_tol: float = 1e-10,
) -> np.ndarray:
    """Build Cholesky density-fitting 3-center factors (nfit, nao, nao) via C11 gdft_df_make."""
    job, fn_handle, _lib, _keep = _init_c_job(mol, cart=cart)
    lib = require_lib_gdft()
    auto_elems: list[ffi.gdft_elem] = []
    try:
        use_cart = bool(job.cartd)
        basis_name = job.basis
        elem_map: dict[int, ffi.gdft_elem] = {}
        for idx in range(int(job.nelem)):
            eb = job.elems[idx]
            if eb.basis == basis_name:
                elem_map[int(eb.z)] = eb

        # Build AutoAux fitting shells per unique element via C11 gdft_autoaux_build
        aux_map: dict[int, ffi.gdft_elem] = {}
        for z_val in sorted({int(z) for z in mol._z}):
            eb = elem_map.get(z_val)
            if eb is None:
                raise GDFTValidationError(
                    f"basis '{mol.basis}' has no definition for Z={z_val}",
                    code=ffi.GDFT_ERR_BASIS,
                    field="basis",
                )
            aux_eb = ffi.gdft_elem()
            rc = lib.gdft_autoaux_build(ctypes.byref(eb), ctypes.byref(aux_eb))
            if rc != 0:
                raise GDFTError(f"gdft_autoaux_build failed for Z={z_val} (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
            auto_elems.append(aux_eb)
            aux_map[z_val] = aux_eb

        natm = int(mol.natm)
        z_arr = mol._z
        xyz_arr = mol._xyz_bohr
        ghost_arr = mol._ghost

        norb_sh = 0
        naux_sh = 0
        nprim_tot = 0
        ncoeff_tot = 0
        for a in range(natm):
            eb = elem_map[int(z_arr[a])]
            aeb = aux_map[int(z_arr[a])]
            norb_sh += int(eb.nshell)
            naux_sh += int(aeb.nshell)
            for s in range(int(eb.nshell)):
                sh = eb.shs[s]
                nprim_tot += int(sh.nprim)
                ncoeff_tot += int(sh.nprim) * int(sh.nctr)
            for s in range(int(aeb.nshell)):
                sh = aeb.shs[s]
                nprim_tot += int(sh.nprim)
                ncoeff_tot += int(sh.nprim) * int(sh.nctr)

        nbas_tot = norb_sh + naux_sh
        atm = np.zeros(natm * _ATM_SLOTS, dtype=np.int32)
        bas = np.zeros(nbas_tot * _BAS_SLOTS, dtype=np.int32)
        env = np.zeros(_PTR_ENV_START + 3 * natm + nprim_tot + ncoeff_tot + 64, dtype=np.float64)
        offs = np.zeros(nbas_tot + 1, dtype=np.int64)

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
                npr, nct, ang = int(sh.nprim), int(sh.nctr), int(sh.l)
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
                offs[sh_idx] = ao_cur
                ao_cur += nct * _nfn(ang, use_cart)
                sh_idx += 1
        nao = ao_cur
        for a in range(natm):
            aeb = aux_map[int(z_arr[a])]
            for s in range(int(aeb.nshell)):
                sh = aeb.shs[s]
                npr, nct, ang = int(sh.nprim), int(sh.nctr), int(sh.l)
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
                offs[sh_idx] = ao_cur
                ao_cur += nct * _nfn(ang, use_cart)
                sh_idx += 1
        offs[nbas_tot] = ao_cur

        ci = job.ci.contents
        atm_p = atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        bas_p = bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        env_p = env.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        offs_p = offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        w4 = int(lib.gdft_query_work(int(ci.eri), 4, atm_p, natm, bas_p, norb_sh, env_p))
        w2 = int(lib.gdft_query_work(int(ci.eri2c), 2, atm_p, natm, bas_p, nbas_tot, env_p))
        w3 = int(lib.gdft_query_work(int(ci.eri3c), 3, atm_p, natm, bas_p, nbas_tot, env_p))

        sh0_idx, sh1_idx = np.triu_indices(norb_sh)
        sh0 = np.ascontiguousarray(sh0_idx, dtype=np.int64)
        sh1 = np.ascontiguousarray(sh1_idx, dtype=np.int64)
        npairs = len(sh0)
        schwarz = np.zeros((norb_sh, norb_sh), dtype=np.float64)
        lib.gdft_schwarz(
            int(ci.eri),
            0,
            w4,
            schwarz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            offs_p,
            sh0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sh1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            npairs,
            norb_sh,
            atm_p,
            natm,
            bas_p,
            norb_sh,
            env_p,
            0,
        )

        mf_c = ffi.gdft_metfac()
        store_p = ctypes.POINTER(ctypes.c_double)()
        nfit = int(
            lib.gdft_df_make(
                job.bl,
                int(ci.eri2c),
                w2,
                int(ci.eri3c),
                0,
                w3,
                offs_p,
                norb_sh,
                schwarz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                float(tol),
                float(metric_tol),
                atm_p,
                natm,
                bas_p,
                nbas_tot,
                env_p,
                0,
                ctypes.byref(mf_c),
                ctypes.byref(store_p),
                0,
            )
        )
        if nfit <= 0 or not store_p:
            raise GDFTError("gdft_df_make failed to construct density-fitting factors", code=ffi.GDFT_ERR_RUNTIME)
        try:
            arr = np.ctypeslib.as_array(store_p, shape=(nfit, nao, nao)).copy()
        finally:
            lib.gdft_big_free(store_p)
            lib.gdft_metfac_free(ctypes.byref(mf_c))
        return arr
    finally:
        for aeb in auto_elems:
            lib.gdft_autoaux_free(ctypes.byref(aeb))
        require_lib_gdft().gdft_func_close(fn_handle)


__all__ = [
    "_GdftMol",
    "build_df_factors",
    "default_blas_ptr",
    "eval_gto_c11",
    "eval_intor",
    "eval_intor_by_shell",
    "get_blas_ptr",
    "mol_nao",
]


_CINT_SYM_CACHE: dict[str, int] = {}


def lookup_cint_symbol(sym: str) -> int:
    """Resolve a libcint symbol address through libgdft or bundled libcint."""
    if sym in _CINT_SYM_CACHE:
        return _CINT_SYM_CACHE[sym]
    addr = 0
    try:
        lib = require_lib_gdft()
        if hasattr(lib, sym):
            addr = int(ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value or 0)
    except (AttributeError, OSError):
        addr = 0
    if not addr:
        import pathlib
        import sys

        ext = ".dylib" if sys.platform == "darwin" else ".so"
        pkg = pathlib.Path(__file__).resolve().parent
        cands = [
            pathlib.Path.home() / ".cache/gdft/kernels/lib" / f"libcint{ext}",
            pkg / "_libs" / f"libcint{ext}",
        ]
        if len(pkg.parents) > 2:
            cands.append(pkg.parents[2] / "build" / f"libcint{ext}")
        for cand in cands:
            if cand.is_file():
                try:
                    cl = ctypes.CDLL(str(cand))
                    if hasattr(cl, sym):
                        addr = int(ctypes.cast(getattr(cl, sym), ctypes.c_void_p).value or 0)
                        if addr:
                            break
                except OSError:
                    pass
    _CINT_SYM_CACHE[sym] = addr
    return addr
