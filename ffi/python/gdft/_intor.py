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
    ncore: np.ndarray
    sh_atom: np.ndarray
    sh_l: np.ndarray
    sh_nctr: np.ndarray
    use_cart: bool
    ci: ffi.gdft_cint
    bl: Any


def _init_c_job(mol: Mole, *, cart: bool | None = None) -> tuple[ffi.gdft_job, Any, Any, list[Any]]:
    """Initialize a C gdft_job via g16_job_init to obtain basis tables, libcint pointers, and BLAS table."""
    mol._ensure_built()
    lib16 = require_lib_g16()
    basis_wire, gen_text, ecp_text = mol._resolve_basis_ecp()
    keep_extra: list[Any] = []
    use_cart = mol.cart if cart is None else bool(cart)
    in_job = ffi.gjf_job()
    in_job.func = 0  # GJF_HF
    if gen_text is not None:
        bkey = b"gen"
        lbl = b"GenECP" if ecp_text else b"Gen"
        gen_b = c_str(gen_text)
        in_job.basis = bkey
        in_job.label = lbl
        in_job.gen = gen_b
        keep_extra.extend([bkey, lbl, gen_b])
        if ecp_text:
            ecp_b = c_str(ecp_text)
            in_job.ecp = ecp_b
            in_job.pseudo = 1
            keep_extra.append(ecp_b)
    else:
        bkey = lib16.gjf_basis_key(c_str(basis_wire))
        if not bkey:
            raise GDFTValidationError(f"unknown basis set '{mol.basis}'", code=ffi.GDFT_ERR_BASIS, field="basis")
        in_job.basis = bkey
        in_job.label = bkey
        keep_extra.append(bkey)
    z_arr = np.ascontiguousarray(mol._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol._xyz_bohr, dtype=np.float64).reshape(-1)
    ghost_arr = np.ascontiguousarray(mol._ghost, dtype=np.int32)

    seen_pairs: dict[tuple[int, int], int] = {}
    probe_z: list[int] = []
    probe_ghost: list[int] = []
    for idx in range(len(z_arr)):
        pair = (int(z_arr[idx]), int(ghost_arr[idx]))
        if pair not in seen_pairs:
            seen_pairs[pair] = len(probe_z)
            probe_z.append(pair[0])
            probe_ghost.append(pair[1])
    probe_nelec = sum(z for z, g in zip(probe_z, probe_ghost, strict=True) if not g)
    probe_z_arr = np.ascontiguousarray(probe_z, dtype=np.int32)
    probe_ghost_arr = np.ascontiguousarray(probe_ghost, dtype=np.int32)
    probe_xyz_arr = np.zeros(3 * len(probe_z), dtype=np.float64)
    for idx in range(len(probe_z)):
        probe_xyz_arr[3 * idx] = 2.0 * float(idx)

    in_job.charge = 0
    in_job.mult = 1 if (probe_nelec % 2 == 0) else 2
    in_job.unres = 1 if in_job.mult != 1 else 0
    in_job.cartd = 1 if use_cart else 0
    in_job.natm = len(probe_z)
    ctypes.memmove(in_job.z, probe_z_arr.ctypes.data, probe_z_arr.nbytes)
    ctypes.memmove(in_job.xyz, probe_xyz_arr.ctypes.data, probe_xyz_arr.nbytes)
    ctypes.memmove(in_job.ghost, probe_ghost_arr.ctypes.data, probe_ghost_arr.nbytes)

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

    job.natm = int(mol.natm)
    job.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    job.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    job.ghost = ghost_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    job.charge = int(mol.charge)
    job.smult = int(mol.spin) + 1
    job.unres = 1 if mol.spin != 0 else 0

    keep: list[Any] = [in_job, z_arr, xyz_arr, ghost_arr, probe_z_arr, probe_xyz_arr, probe_ghost_arr, *keep_extra]
    return job, fn_handle, lib16, keep


def _ecp_ncore_total(mol: Mole) -> int:
    """Return total ECP core electrons replaced across non-ghost atoms."""
    job, fn_handle, lib16, _keep = _init_c_job(mol)
    try:
        basis_name = job.basis
        ncore_by_z: dict[int, int] = {}
        for i in range(int(job.nelem)):
            eb = job.elems[i]
            if eb.basis == basis_name:
                ncore_by_z[int(eb.z)] = int(eb.ecp.contents.ncore) if bool(eb.ecp) else 0
        return sum(ncore_by_z.get(int(mol._z[a]), 0) for a in range(int(mol.natm)) if not mol._ghost[a])
    finally:
        lib16.g16_func_close(fn_handle)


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


def eval_intor(mol: Mole, intor_name: str, *, comp: int | None = None, hermi: int = 0) -> np.ndarray:
    """Evaluate a 1-electron AO integral matrix (or int2e ERI tensor) via compiled C11 kernels."""
    base, cart_override = _parse_intor_name(intor_name)
    if base == "int2e":
        facs = build_df_factors(mol, cart=cart_override)
        return np.einsum("pij,pkl->ijkl", facs, facs, optimize=True)

    spec = _INTOR_MAP.get(base)
    if spec is None:
        supported = ", ".join(sorted([*_INTOR_MAP, "int2e"]))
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


def eval_intor_by_shell(
    mol: Mole,
    intor_name: str,
    shells: tuple[int, ...] | list[int],
    *,
    comp: int | None = None,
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
        facs = build_df_factors(mol, cart=cart_override)
        bi = slice(int(tbl.ao_offs[i]), int(tbl.ao_offs[i + 1]))
        bj = slice(int(tbl.ao_offs[j]), int(tbl.ao_offs[j + 1]))
        bk = slice(int(tbl.ao_offs[k]), int(tbl.ao_offs[k + 1]))
        bl = slice(int(tbl.ao_offs[l_idx]), int(tbl.ao_offs[l_idx + 1]))
        return np.einsum("pij,pkl->ijkl", facs[:, bi, bj], facs[:, bk, bl], optimize=True)

    if len(sh_list) != 2:
        raise GDFTValidationError(
            "1-electron integral requires 2 shell indices", code=ffi.GDFT_ERR_PARAM, field="shells"
        )
    i, j = sh_list
    full = eval_intor(mol, intor_name, comp=comp)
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
    job, fn_handle, lib16, _keep = _init_c_job(mol, cart=cart)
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
        lib16.g16_func_close(fn_handle)


__all__ = ["build_df_factors", "eval_intor", "eval_intor_by_shell", "get_blas_ptr", "mol_nao"]


_CINT_SYM_CACHE: dict[str, int] = {}


def lookup_cint_symbol(sym: str) -> int:
    """Resolve a libcint symbol address through libgdft_g16, libgdft, or bundled libcint."""
    if sym in _CINT_SYM_CACHE:
        return _CINT_SYM_CACHE[sym]
    addr = 0
    for loader in (require_lib_g16, require_lib_gdft):
        try:
            lib = loader()
            if hasattr(lib, sym):
                addr = int(ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value or 0)
                if addr:
                    break
        except (AttributeError, OSError):
            continue
    if not addr:
        import os
        import pathlib
        import sys

        ext = ".dylib" if sys.platform == "darwin" else ".so"
        cands = [
            pathlib.Path.home() / ".cache/gdft/kernels/lib" / f"libcint{ext}",
            pathlib.Path(os.environ.get("GDFT_LIB_DIR", "")) / f"libcint{ext}",
            pathlib.Path(__file__).resolve().parent / "_libs" / f"libcint{ext}",
        ]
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
