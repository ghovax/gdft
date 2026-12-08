"""In-memory cross-domain multi-physics stress suite spanning Cycles 8-13."""

from __future__ import annotations

import ctypes
import math
import socket
import struct
import threading
from typing import Any

import gdft
import numpy as np
import pytest
import scipy.linalg as la
from gdft import _ffi as ffi
from gdft import ad, dft, gto, interop, mp, scf, units
from gdft._bridge import (
    HARTREE_TO_EV,
    c_str,
    require_lib_g16,
    require_lib_gdft,
)
from gdft._intor import _build_cint_tables, _init_c_job
from gdft.ml import LocalHybridMLXC
from gdft.pbc.dfpt import DFPT, bz_path_3d
from gdft.pbc.gto import Cell
from gdft.pbc.gw import KGW
from gdft.pbc.pw import PWDFT
from gdft.semiempirical import GFN2XTB, GFN2XTBCalculator
from gdft.tdscf import soc_matrix, td_xy
from gdft.x2c import (
    _eval_spinor_1e,
    cvs_eom_ccsd,
    dcb_scf,
    x2c_spinor_decouple,
    x2c_spinor_pce_transform,
)
from pyscf import gto as pyscf_gto

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_INT_P = ctypes.POINTER(ctypes.c_int)
from gdft.units import AMU_ME, AU_FS, SPEED_LIGHT_AU

_FS_AU = 1.0 / AU_FS
_C_LIGHT = SPEED_LIGHT_AU
_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2_ATOM = "H 0 0 0; H 0 0 0.74"
_LIH_ATOM = "Li 0 0 0; H 0 0 1.6"


class _ProjEmbedCfg(ctypes.Structure):
    _fields_ = [
        ("proj_mode", ctypes.c_int),
        ("high_method", ctypes.c_int),
        ("nocc_a", ctypes.c_int),
        ("frozen", ctypes.c_int),
        ("level_shift", ctypes.c_double),
        ("scf_tol", ctypes.c_double),
        ("max_scf_iter", ctypes.c_int),
        ("diis_space", ctypes.c_int),
        ("loc_max_iter", ctypes.c_int),
        ("loc_tol", ctypes.c_double),
    ]


class _ProjEmbedRes(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int),
        ("scf_iters", ctypes.c_int),
        ("nocc_a", ctypes.c_int),
        ("nocc_b", ctypes.c_int),
        ("e_sup", ctypes.c_double),
        ("e_sub_low", ctypes.c_double),
        ("e_sub_high", ctypes.c_double),
        ("e_corr", ctypes.c_double),
        ("e_emb", ctypes.c_double),
        ("orth_err", ctypes.c_double),
    ]


_MD_TRACE_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ffi.gdft_md_pt))
_FSSH_EVAL_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    _C_DBL_P,
    ctypes.c_int,
    _C_DBL_P,
    _C_DBL_P,
    _C_DBL_P,
    ctypes.c_void_p,
)


def _rot_matrix(a: float, b: float, c: float) -> np.ndarray:
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


def _rot_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]], rmat: np.ndarray
) -> str:
    parts = []
    for sym, xyz in atoms:
        v = rmat @ np.asarray(xyz, dtype=np.float64)
        parts.append(f"{sym} {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}")
    return "; ".join(parts)


def _water_dimer(basis: str = "def2-svp") -> tuple[gdft.Mole, np.ndarray]:
    atom = (
        "O 0.0000 0.0000 0.0000; "
        "H 0.7570 0.5860 0.0000; "
        "H -0.7570 0.5860 0.0000; "
        "O 0.0000 0.0000 3.0000; "
        "H 0.7570 -0.5860 3.0000; "
        "H -0.7570 -0.5860 3.0000"
    )
    mol = gdft.M(atom=atom, basis=basis)
    part = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    return mol, part


def _proj_embed_fn() -> Any:
    fn = require_lib_gdft().gdft_proj_embed_run
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        _C_INT_P,
        ctypes.POINTER(_ProjEmbedCfg),
        ctypes.POINTER(_ProjEmbedRes),
    ]
    fn.restype = ctypes.c_int
    return fn


def _call_rixs(
    mol: gto.Mole,
    *,
    cvs_ncore: int,
    n_core: int,
    n_val: int,
    omega_in: np.ndarray,
    omega_loss: np.ndarray,
    gamma_core: float = 0.005,
    gamma_final: float = 0.005,
    conv_tol: float = 1e-12,
    nthreads: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mf = scf.RHF(mol, nthreads=nthreads).density_fit()
    mf.conv_tol = conv_tol
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    fn = lib.gdft_cvs_eomcc_rixs
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        ctypes.c_double,
        ctypes.c_double,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    fn.restype = ctypes.c_int
    job, _inp, func, _buf = interop._c_job_mf(mf, nthreads=nthreads)
    try:
        job.scf_err = conv_tol
        job.cc_tol = conv_tol
        job.eom_conv = 1e-10
        win = np.ascontiguousarray(omega_in, dtype=np.float64)
        wloss = np.ascontiguousarray(omega_loss, dtype=np.float64)
        core_exc = np.zeros(n_core, dtype=np.float64)
        core_osc = np.zeros(n_core, dtype=np.float64)
        val_exc = np.zeros(max(n_val, 1), dtype=np.float64)
        f_re = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        f_im = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        sigma = np.zeros((len(win), len(wloss)), dtype=np.float64)
        rc = fn(
            ctypes.byref(job),
            ctypes.c_int(cvs_ncore),
            ctypes.c_int(n_core),
            ctypes.c_int(n_val),
            ctypes.c_int(len(win)),
            win.ctypes.data_as(_C_DBL_P),
            ctypes.c_int(len(wloss)),
            wloss.ctypes.data_as(_C_DBL_P),
            ctypes.c_double(gamma_core),
            ctypes.c_double(gamma_final),
            core_exc.ctypes.data_as(_C_DBL_P),
            core_osc.ctypes.data_as(_C_DBL_P),
            val_exc.ctypes.data_as(_C_DBL_P),
            f_re.ctypes.data_as(_C_DBL_P),
            f_im.ctypes.data_as(_C_DBL_P),
            sigma.ctypes.data_as(_C_DBL_P),
        )
        assert rc == 0
        return core_exc, core_osc, val_exc[:n_val], f_re, f_im, sigma
    finally:
        lib_g16.g16_func_close(func)


def _tully_eval(
    x: float, e_offset: float = -75.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_p, b_p, c_p, d_p = 0.01, 1.6, 0.005, 1.0
    v11 = (
        a_p * (1.0 - math.exp(-b_p * x))
        if x >= 0.0
        else -a_p * (1.0 - math.exp(b_p * x))
    )
    dv11 = a_p * b_p * math.exp(-b_p * abs(x))
    v22 = -v11
    dv22 = -dv11
    v12 = c_p * math.exp(-d_p * x * x)
    dv12 = -2.0 * d_p * x * v12
    diff = 0.5 * (v11 - v22)
    ddiff = 0.5 * (dv11 - dv22)
    rad = math.sqrt(diff * diff + v12 * v12)
    e = np.array([e_offset - rad, e_offset + rad], dtype=np.float64)
    drad = (diff * ddiff + v12 * dv12) / rad
    g = np.array([-drad, drad], dtype=np.float64)
    d01 = 0.5 * (diff * dv12 - v12 * ddiff) / (rad * rad)
    return e, g, np.array([[0.0, d01], [-d01, 0.0]], dtype=np.float64)


def _md_run(
    atom_str: str,
    *,
    basis: str = "sto-3g",
    nsteps: int = 30,
    dt_au: float = 10.0,
    vel_in: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[int, list[dict[str, float]]]:
    lib = require_lib_gdft()
    lib16 = require_lib_g16()
    lib.gdft_md_run.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        _C_DBL_P,
        _MD_TRACE_CB,
        ctypes.c_void_p,
        _C_DBL_P,
        ctypes.POINTER(ffi.gdft_res),
    ]
    lib.gdft_md_run.restype = ctypes.c_int
    mol = gdft.M(atom=atom_str, basis=basis)
    mol._ensure_built()
    bkey = lib16.gjf_basis_key(c_str(mol.basis))
    in_job = ffi.gjf_job()
    in_job.func = 0
    in_job.basis = bkey
    in_job.label = bkey
    in_job.charge = int(mol.charge)
    in_job.mult = int(mol.spin) + 1
    in_job.unres = 1 if mol.spin != 0 else 0
    in_job.natm = int(mol.natm)
    z_arr = np.ascontiguousarray(mol._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol._xyz_bohr, dtype=np.float64).reshape(-1)
    ghost_arr = np.ascontiguousarray(mol._ghost, dtype=np.int32)
    ctypes.memmove(in_job.z, z_arr.ctypes.data, z_arr.nbytes)
    ctypes.memmove(in_job.xyz, xyz_arr.ctypes.data, xyz_arr.nbytes)
    ctypes.memmove(in_job.ghost, ghost_arr.ctypes.data, ghost_arr.nbytes)
    fn_handle = lib16.g16_func_open(0)
    job = ffi.gdft_job()
    err_buf = ctypes.create_string_buffer(512)
    assert (
        lib16.g16_job_init(
            ctypes.byref(job), ctypes.byref(in_job), fn_handle, 1, err_buf, 512
        )
        == 0
    )
    job.tol_e = 1e-11
    job.tol_g = 1e-9
    job.md_seed = seed
    pts: list[dict[str, float]] = []

    @_MD_TRACE_CB
    def _cb(_ctx: Any, mp_p: Any) -> None:
        mp_pt = mp_p.contents
        pts.append({"e_tot": float(mp_pt.e_tot), "step": float(mp_pt.step)})

    xyz_out = np.zeros(3 * mol.natm, dtype=np.float64)
    res = ffi.gdft_res()
    vel_arr = (
        np.ascontiguousarray(vel_in, dtype=np.float64) if vel_in is not None else None
    )
    vel_p = (
        vel_arr.ctypes.data_as(_C_DBL_P)
        if vel_arr is not None
        else ctypes.cast(0, _C_DBL_P)
    )
    try:
        rc = lib.gdft_md_run(
            ctypes.byref(job),
            0,
            0,
            nsteps,
            dt_au / _FS_AU,
            100.0,
            vel_p,
            _cb,
            None,
            xyz_out.ctypes.data_as(_C_DBL_P),
            ctypes.byref(res),
        )
    finally:
        lib16.g16_func_close(fn_handle)
    return int(rc), pts


def _nacv_fd(
    atom_str: str, basis: str, si: int, sj: int, step: float = 1e-4
) -> np.ndarray:
    m0 = gdft.M(atom=atom_str, basis=basis)
    syms = [m0.atom_symbol(i) for i in range(m0.natm)]
    r0 = m0.atom_coords(unit="Bohr").copy()

    def _run_at(coords: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
        mol = gdft.M(
            atom=[(s, tuple(c)) for s, c in zip(syms, coords)], basis=basis, unit="Bohr"
        )
        mf = mol.RHF()
        mf.conv_tol = 1e-12
        mf.kernel()
        _e, x, _y, cmo = td_xy(mf, nstates=max(si, sj) + 1, tda=True)
        pm = pyscf_gto.M(
            atom=[(s, tuple(c)) for s, c in zip(syms, coords)],
            basis=basis,
            unit="Bohr",
            verbose=0,
        )
        return pm, cmo, x

    pm0, c0, x0 = _run_at(r0)
    nocc = pm0.nelectron // 2
    nvir = c0.shape[1] - nocc

    def _ovlp(pm_b: Any, cb: np.ndarray, xb: np.ndarray) -> float:
        s_ao = pyscf_gto.intor_cross("int1e_ovlp", pm0, pm_b)
        s_mo = c0.T @ s_ao @ cb
        s_oo = s_mo[:nocc, :nocc]
        det0 = float(np.linalg.det(s_oo))
        if si == 0 and sj > 0:
            t_j = xb[sj - 1].reshape(nocc, nvir)
            val = 0.0
            for i in range(nocc):
                for a in range(nvir):
                    if abs(t_j[i, a]) < 1e-14:
                        continue
                    mat = s_oo.copy()
                    mat[:, i] = s_mo[:nocc, nocc + a]
                    val += math.sqrt(2.0) * t_j[i, a] * float(np.linalg.det(mat)) * det0
            return val
        raise ValueError("unsupported state pair")

    nac = np.zeros_like(r0)
    for a in range(m0.natm):
        for c in range(3):
            rp = r0.copy()
            rm = r0.copy()
            rp[a, c] += step
            rm[a, c] -= step
            pm_p, cp, xp = _run_at(rp)
            pm_m, cm, xm = _run_at(rm)
            s_mo_p = c0.T @ pyscf_gto.intor_cross("int1e_ovlp", pm0, pm_p) @ cp
            s_mo_m = c0.T @ pyscf_gto.intor_cross("int1e_ovlp", pm0, pm_m) @ cm
            for col in range(c0.shape[1]):
                if s_mo_p[col, col] < 0.0:
                    cp[:, col] *= -1.0
                    if col < nocc:
                        xp[:, col, :] *= -1.0
                    else:
                        xp[:, :, col - nocc] *= -1.0
                if s_mo_m[col, col] < 0.0:
                    cm[:, col] *= -1.0
                    if col < nocc:
                        xm[:, col, :] *= -1.0
                    else:
                        xm[:, :, col - nocc] *= -1.0
            if sj > 0:
                if float(np.sum(x0[sj - 1] * xp[sj - 1])) < 0.0:
                    xp[sj - 1] *= -1.0
                if float(np.sum(x0[sj - 1] * xm[sj - 1])) < 0.0:
                    xm[sj - 1] *= -1.0
            nac[a, c] = (_ovlp(pm_p, cp, xp) - _ovlp(pm_m, cm, xm)) / (2.0 * step)
    return nac


def _make_upf_xml(
    symbol: str,
    z_val: float,
    r_loc: float,
    c1: float,
    rs_beta: float,
    d00_ry: float,
    rp_beta: float,
    d11_ry: float,
    nmesh: int = 251,
    rmax: float = 5.0,
) -> str:
    r = np.linspace(0.0, rmax, nmesh)
    rab = np.full(nmesh, rmax / (nmesh - 1))
    v_loc_ha = np.empty(nmesh, dtype=np.float64)
    for i, rv in enumerate(r):
        erf_ov_r = (
            math.erf(rv / (math.sqrt(2.0) * r_loc)) / rv
            if rv > 1.0e-12
            else 2.0 / (math.sqrt(math.pi) * math.sqrt(2.0) * r_loc)
        )
        v_loc_ha[i] = -z_val * erf_ov_r + c1 * math.exp(-0.5 * (rv / r_loc) ** 2)
    v_loc_ry = 2.0 * v_loc_ha
    beta_s = r * np.exp(-0.5 * (r / rs_beta) ** 2)
    beta_s /= math.sqrt(float(np.trapezoid(beta_s**2, r)))
    beta_p = (r**2) * np.exp(-0.5 * (r / rp_beta) ** 2)
    beta_p /= math.sqrt(float(np.trapezoid(beta_p**2, r)))
    rho_at = (
        4.0
        * math.pi
        * (r**2)
        * (z_val / (math.pi**1.5 * r_loc**3))
        * np.exp(-((r / r_loc) ** 2))
    )
    fmt = lambda arr: " ".join(f"{x:.14e}" for x in arr)
    return (
        '<UPF version="2.0.1">\n'
        f'  <PP_HEADER element="{symbol}" z_valence="{z_val:.6f}" l_max="1" '
        f'mesh_size="{nmesh}" number_of_proj="2" is_paw="F" is_ultrasoft="F"/>\n'
        "  <PP_MESH>\n"
        f"    <PP_R>{fmt(r)}</PP_R>\n"
        f"    <PP_RAB>{fmt(rab)}</PP_RAB>\n"
        "  </PP_MESH>\n"
        f"  <PP_LOCAL>{fmt(v_loc_ry)}</PP_LOCAL>\n"
        "  <PP_NONLOCAL>\n"
        f'    <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius_index="{nmesh}">{fmt(beta_s)}</PP_BETA.1>\n'
        f'    <PP_BETA.2 index="2" angular_momentum="1" cutoff_radius_index="{nmesh}">{fmt(beta_p)}</PP_BETA.2>\n'
        f"    <PP_DIJ>{d00_ry:.14e} 0.0 0.0 {d11_ry:.14e}</PP_DIJ>\n"
        "  </PP_NONLOCAL>\n"
        f"  <PP_RHOATOM>{fmt(rho_at)}</PP_RHOATOM>\n"
        "</UPF>\n"
    )


def _si_diamond_cell(
    a: float = 10.26,
) -> tuple[np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    lat = (
        0.5
        * a
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    tau = 0.25 * (lat[0] + lat[1] + lat[2])
    atoms = [
        ("Si", (0.0, 0.0, 0.0)),
        ("Si", (float(tau[0]), float(tau[1]), float(tau[2]))),
    ]
    return lat, atoms


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        data = sock.recv(n - got)
        assert data
        chunks.append(data)
        got += len(data)
    return b"".join(chunks)


def t_embed_dlpno_corr() -> None:
    """Verify Manby-Miller/Huzinaga WF-in-DFT embedding combined with DLPNO-MP2 on (H2O)2."""
    mol, part = _water_dimer("def2-svp")
    lib_g16 = require_lib_g16()
    mf_dft = dft.RKS(mol, xc="pbe").density_fit()
    job, _inp, func, _buf = interop._c_job_mf(mf_dft, nthreads=2)
    try:
        for proj_mode in (0, 1):
            cfg = _ProjEmbedCfg(proj_mode, 0, 0, 0, 1e4, 1e-11, 64, 8, 128, 1e-11)
            res = _ProjEmbedRes()
            rc = _proj_embed_fn()(
                ctypes.byref(job),
                part.ctypes.data_as(_C_INT_P),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
            assert rc == 0 and res.converged == 1
            assert (res.nocc_a, res.nocc_b) == (5, 5)
            assert res.orth_err < 1e-12
            assert abs(res.e_emb - res.e_sup) < 1e-6

        embs: dict[int, float] = {}
        corrs: dict[int, float] = {}
        for high_method in (1, 2, 3):
            cfg = _ProjEmbedCfg(0, high_method, 0, 0, 1e4, 1e-11, 64, 8, 128, 1e-11)
            res = _ProjEmbedRes()
            rc = _proj_embed_fn()(
                ctypes.byref(job),
                part.ctypes.data_as(_C_INT_P),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
            assert rc == 0 and res.converged == 1
            assert res.orth_err < 1e-12
            assert np.isfinite(res.e_emb)
            embs[high_method] = float(res.e_emb)
            corrs[high_method] = float(res.e_corr)
        assert corrs[1] == 0.0
        assert corrs[2] < -0.15
        assert corrs[3] < -0.15
        assert abs((embs[2] - embs[1]) - corrs[2]) < 1e-10
        assert abs((embs[3] - embs[1]) - corrs[3]) < 1e-10
    finally:
        lib_g16.g16_func_close(func)

    mf_rhf = scf.RHF(mol, nthreads=2).density_fit().run()
    assert mf_rhf.converged
    e_can = mp.MP2(mf_rhf).run().e_corr
    m_dlpno = mp.MP2(mf_rhf).DLPNO(True, tcut_pno=3.33e-7).run()
    assert m_dlpno.converged
    assert np.isfinite(m_dlpno.e_corr) and m_dlpno.e_corr < -0.3
    assert abs(m_dlpno.e_corr - e_can) < 2e-3


def t_rel_x2c_dcb_xas_rixs() -> None:
    """Verify PCE-free X2C vs 4c Dirac-Coulomb on HBr and CVS-EOM-CCSD XAS/RIXS on H2O."""
    hbr = gdft.M(atom="H 0 0 0; Br 0 0 1.414", basis="sto-3g")
    dec = x2c_spinor_decouple(hbr, light_speed=_C_LIGHT)
    x_mat, r_mat, hx, s_m = dec["X"], dec["R"], dec["hcore"], dec["ovlp"]
    n2c = s_m.shape[0]
    ne = hbr.nelectron

    t_m = 0.5 * _eval_spinor_1e(hbr, "int1e_spsp_spinor")
    v_m = _eval_spinor_1e(hbr, "int1e_nuc_spinor")
    w_m = _eval_spinor_1e(hbr, "int1e_spnucsp_spinor")
    h4 = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    s4 = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    h4[:n2c, :n2c] = v_m
    h4[:n2c, n2c:] = t_m
    h4[n2c:, :n2c] = t_m
    h4[n2c:, n2c:] = w_m / (4.0 * _C_LIGHT**2) - t_m
    s4[:n2c, :n2c] = s_m
    s4[n2c:, n2c:] = t_m / (2.0 * _C_LIGHT**2)

    ev4, c4 = la.eigh(h4, s4)
    evx, cx = la.eigh(hx, s_m)
    assert np.max(np.abs(evx - ev4[n2c:])) < 1e-8

    dm4 = c4[:, n2c : n2c + ne] @ c4[:, n2c : n2c + ne].conj().T
    dmx = cx[:, :ne] @ cx[:, :ne].conj().T

    r_ll = _eval_spinor_1e(hbr, "int1e_r_spinor", comp=3)[2]
    r_ss = _eval_spinor_1e(hbr, "int1e_sprsp_spinor", comp=3)[2] / (4.0 * _C_LIGHT**2)
    o4_dip = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    o4_dip[:n2c, :n2c] = r_ll
    o4_dip[n2c:, n2c:] = r_ss
    ox_dip = x2c_spinor_pce_transform(
        hbr, o_ll=r_ll, o_ss=r_ss, x_mat=x_mat, r_mat=r_mat
    )
    assert abs(np.trace(dm4 @ o4_dip).real - np.trace(dmx @ ox_dip).real) < 1e-6

    orig = np.array(hbr.atom_coords()[1], dtype=np.float64)
    v_ll = _eval_spinor_1e(hbr, "int1e_rinv_spinor", rinv_origin=orig)
    v_ss = _eval_spinor_1e(hbr, "int1e_sprinvsp_spinor", rinv_origin=orig) / (
        4.0 * _C_LIGHT**2
    )
    o4_v = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    o4_v[:n2c, :n2c] = v_ll
    o4_v[n2c:, n2c:] = v_ss
    ox_v = x2c_spinor_pce_transform(hbr, o_ll=v_ll, o_ss=v_ss, x_mat=x_mat, r_mat=r_mat)
    assert abs(np.trace(dm4 @ o4_v).real - np.trace(dmx @ ox_v).real) < 1e-6

    dcb = dcb_scf(hbr, conv_tol=1e-9)
    e_dcb = dcb["e_tot"] if isinstance(dcb, dict) else dcb.e_tot
    assert np.isfinite(e_dcb)

    h2o = gto.M(atom=_H2O_ATOM, basis="def2-svp")
    exc_xas, osc_xas = cvs_eom_ccsd(h2o, cvs_ncore=1, nroots=4)
    gamma_c = 0.005
    gamma_f = 0.005
    win = np.concatenate([exc_xas[:2], [exc_xas[0] - 0.5]])
    wloss = np.array([0.0], dtype=np.float64)
    ce, co, ve, _f_re, f_im, sig0 = _call_rixs(
        h2o,
        cvs_ncore=1,
        n_core=4,
        n_val=3,
        omega_in=win,
        omega_loss=wloss,
        gamma_core=gamma_c,
        gamma_final=gamma_f,
    )
    assert np.max(np.abs(ce - exc_xas)) < 1e-6
    assert np.max(np.abs(co - osc_xas)) < 1e-6
    assert np.all(ve > 0.1)
    for iw, w0 in enumerate(win):
        im_tr = float(np.trace(f_im[iw, 0]))
        xas_lor = float(
            np.sum((1.5 * co / ce) * (gamma_c / ((ce - w0) ** 2 + gamma_c**2)))
        )
        assert abs(im_tr - xas_lor) < 1e-12

    h2o_atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.757, 0.587)),
        ("H", (0.0, -0.757, 0.587)),
    ]
    h2o_rot = gto.M(
        atom=_rot_atoms(h2o_atoms, _rot_matrix(0.61, 1.13, -0.37)), basis="def2-svp"
    )
    _, _, _, _, _, sig1 = _call_rixs(
        h2o_rot,
        cvs_ncore=1,
        n_core=4,
        n_val=3,
        omega_in=win,
        omega_loss=wloss,
        gamma_core=gamma_c,
        gamma_final=gamma_f,
    )
    assert np.max(np.abs(sig0 - sig1)) / np.max(np.abs(sig0)) < 1e-11


def t_ad_mlxc_corr_chain() -> None:
    """Verify reverse-mode AD through LocalHybridMLXC, field_grad, basis_grad, loss_grad, and CCSD grad."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

    def _lh_model(
        rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray, ex_hf: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = np.maximum(rho, 1e-14)
        e_dens = 0.75 * c_x * r ** (4.0 / 3.0) + 0.25 * ex_hf
        exc = np.where(rho > 1e-14, e_dens / r, 0.0)
        vr = 0.75 * (4.0 / 3.0) * c_x * r ** (1.0 / 3.0)
        z = np.zeros_like(rho)
        vex = np.full_like(rho, 0.25)
        return exc, vr, z, z, vex

    lh_solver = LocalHybridMLXC(
        h2o,
        _lh_model,
        xctype="LDA",
        use_ex_hf=True,
        grid_level=3,
        conv_tol=1e-9,
        nthreads=2,
    )
    e_lh = lh_solver.run()
    assert lh_solver.converged and np.isfinite(e_lh) and lh_solver.dm is not None
    assert abs(float(np.sum(lh_solver.dm * h2o.get_ovlp())) - 10.0) < 1e-8

    f0 = np.array([0.002, -0.001, 0.003], dtype=np.float64)
    eps = 1e-5
    e0, dip0, gf, alpha = ad.field_grad(
        h2o, f0, method="rhf", polarizability=True, conv_tol=1e-12
    )
    assert np.isfinite(e0) and dip0.shape == (3,)
    gf_fd = np.zeros(3, dtype=np.float64)
    alpha_fd = np.zeros((3, 3), dtype=np.float64)
    for c in range(3):
        fp, fm = f0.copy(), f0.copy()
        fp[c] += eps
        fm[c] -= eps
        ep, dp, _ = ad.field_grad(h2o, fp, method="rhf", conv_tol=1e-12)
        em, dm_, _ = ad.field_grad(h2o, fm, method="rhf", conv_tol=1e-12)
        gf_fd[c] = (ep - em) / (2.0 * eps)
        alpha_fd[:, c] = (dp - dm_) / (2.0 * eps)
    assert np.max(np.abs(gf - gf_fd)) < 1e-7
    assert np.max(np.abs(alpha - alpha_fd)) < 1e-7

    h2 = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    g_mat = np.array([[0.3, -0.15], [-0.15, 0.7]], dtype=np.float64)
    g_dip = np.array([0.1, -0.2, 0.4], dtype=np.float64)
    res_bg = ad.basis_grad(
        h2, method="rhf", dL_dE=1.0, dL_dD=g_mat, dL_ddip=g_dip, conv_tol=1e-13
    )
    tbl = _build_cint_tables(h2)
    env0 = tbl.env.copy()
    nuc_dip = np.einsum("a,ax->x", h2.atom_charges(), h2.atom_coords(unit="Bohr"))

    def _eval_loss(ev: np.ndarray) -> float:
        s_m = ad._eval_1e_env(tbl, "ovlp", ev, comp=1, hermi=1)
        h_m = ad._eval_1e_env(tbl, "kin", ev, comp=1, hermi=1) + ad._eval_1e_env(
            tbl, "nuc", ev, comp=1, hermi=1
        )
        eri = ad._eval_eri_env(tbl, ev)
        e_t, dm, _, _ = ad._rhf_scf_ints(
            s_m, h_m, eri, 1, float(h2.energy_nuc()), tol=1e-13
        )
        r_m = ad._eval_1e_env(tbl, "r", ev, comp=3, hermi=0)
        dip = nuc_dip - np.einsum("xij,ji->x", r_m, dm)
        return float(e_t + np.sum(g_mat * dm) + np.dot(g_dip, dip))

    h_fd = 1e-5
    exp_fd = np.array(
        [
            (
                _eval_loss(np.where(np.arange(env0.size) == i, env0 + h_fd, env0))
                - _eval_loss(np.where(np.arange(env0.size) == i, env0 - h_fd, env0))
            )
            / (2.0 * h_fd)
            for i in res_bg["exp_indices"]
        ],
        dtype=np.float64,
    )
    cof_fd = np.array(
        [
            (
                _eval_loss(np.where(np.arange(env0.size) == i, env0 + h_fd, env0))
                - _eval_loss(np.where(np.arange(env0.size) == i, env0 - h_fd, env0))
            )
            / (2.0 * h_fd)
            for i in res_bg["coeff_indices"]
        ],
        dtype=np.float64,
    )
    assert np.max(np.abs(res_bg["exp"] - exp_fd)) < 1e-6
    assert np.max(np.abs(res_bg["coeff"] - cof_fd)) < 1e-6

    def _ml_lda(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray], None, None]:
        r = np.maximum(rho, 1e-15)
        a, b = float(params[0]), float(params[1])
        exc = a * c_x * r ** (1.0 / 3.0) + b * (r / (1.0 + r))
        vrho = (4.0 / 3.0) * a * c_x * r ** (1.0 / 3.0) + b * (
            r * (2.0 + r) / ((1.0 + r) ** 2)
        )
        return exc, (vrho,), None, None

    def _loss(e: float, _dm: np.ndarray, dip: np.ndarray) -> float:
        return float(e + 2.5 * np.dot(dip, dip))

    theta0 = np.array([0.95, -0.05], dtype=np.float64)
    l0, g_th = ad.loss_grad(
        h2o,
        _loss,
        wrt="xc_params",
        method="rks",
        eval_xc=_ml_lda,
        xc_params=theta0,
        xctype="LDA",
        grid_level=3,
        conv_tol=1e-12,
    )
    assert np.isfinite(l0)
    g_th_fd = np.zeros_like(theta0)
    for k in range(2):
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += eps
        tm[k] -= eps

        def _mk_cb(p: np.ndarray) -> Any:
            def _cb(
                r: np.ndarray, _s: np.ndarray, _t: np.ndarray, _e: np.ndarray
            ) -> Any:
                exc, (vr,), _, _ = _ml_lda(r, p)
                return exc, vr, None, None, None

            return _cb

        sp = LocalHybridMLXC(
            h2o, _mk_cb(tp), xctype="LDA", use_ex_hf=False, grid_level=3, conv_tol=1e-12
        )
        ep = sp.run()
        assert sp.converged and sp.dm is not None
        dip_p, _, _ = ad._mol_dipole_au(h2o, sp.dm)

        sm = LocalHybridMLXC(
            h2o, _mk_cb(tm), xctype="LDA", use_ex_hf=False, grid_level=3, conv_tol=1e-12
        )
        em = sm.run()
        assert sm.converged and sm.dm is not None
        dip_m, _, _ = ad._mol_dipole_au(h2o, sm.dm)
        g_th_fd[k] = (_loss(ep, sp.dm, dip_p) - _loss(em, sm.dm, dip_m)) / (2.0 * eps)
    assert np.max(np.abs(g_th - g_th_fd)) < 1e-7

    lih = gto.M(atom=_LIH_ATOM, basis="def2-svp")
    x0 = lih.atom_coords(unit="Bohr")
    _, g_cc = ad.grad(lih, x0, method="ccsd", frozen=0, conv_tol=1e-12, nthreads=2)
    h_cc = 1e-4
    g_cc_fd = np.zeros_like(x0)
    mf0 = scf.RHF(lih, nthreads=2).density_fit()
    mf0.conv_tol = 1e-12
    for a in range(lih.natm):
        for c in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[a, c] += h_cc
            xm[a, c] -= h_cc
            mfp = mf0._clone_cfg()
            mfp.mol = lih.set_geom_(xp, unit="Bohr", inplace=False)
            mfm = mf0._clone_cfg()
            mfm.mol = lih.set_geom_(xm, unit="Bohr", inplace=False)
            ep = ad._cc_energy(mfp, method="ccsd", frozen=0, conv_tol=1e-12, nthreads=2)
            em = ad._cc_energy(mfm, method="ccsd", frozen=0, conv_tol=1e-12, nthreads=2)
            g_cc_fd[a, c] = (ep - em) / (2.0 * h_cc)
    assert np.max(np.abs(g_cc - g_cc_fd)) < 1e-6


def t_soc_nacv_fssh_chain() -> None:
    """Verify SOMF SOC rotational invariance, analytic TD-NACV vs FD, Tully FSSH norm, and BO-AIMD NVE."""
    h2o_atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.757, 0.587)),
        ("H", (0.0, -0.757, 0.587)),
    ]
    rmat = _rot_matrix(0.73, 1.19, -0.42)
    gm0 = gdft.gto.M(atom=_H2O_ATOM, basis="def2-svp")
    gmf0 = gdft.scf.RHF(gm0).run()
    _, rms0 = soc_matrix(gmf0, mode="somf", nstates=3, tda=True)
    gm1 = gdft.gto.M(atom=_rot_atoms(h2o_atoms, rmat), basis="def2-svp")
    gmf1 = gdft.scf.RHF(gm1).run()
    _, rms1 = soc_matrix(gmf1, mode="somf", nstates=3, tda=True)
    assert float(np.max(np.abs(rms0 - rms1))) < 1e-10

    lib = require_lib_gdft()
    lib.gdft_td_nacv.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.gdft_td_nacv.restype = ctypes.c_int
    lih = gdft.M(atom=_LIH_ATOM, basis="sto-3g")
    job, _kj, _kb, _ka = _init_c_job(lih)
    job.tol_e = 1e-12
    job.tol_g = 1e-10
    nac_ij = np.zeros(3 * lih.natm, dtype=np.float64)
    nac_ji = np.zeros(3 * lih.natm, dtype=np.float64)
    de_ij = ctypes.c_double(0.0)
    de_ji = ctypes.c_double(0.0)
    assert (
        lib.gdft_td_nacv(
            ctypes.byref(job),
            0,
            1,
            0,
            nac_ij.ctypes.data_as(_C_DBL_P),
            ctypes.byref(de_ij),
        )
        == 0
    )
    assert (
        lib.gdft_td_nacv(
            ctypes.byref(job),
            1,
            0,
            0,
            nac_ji.ctypes.data_as(_C_DBL_P),
            ctypes.byref(de_ji),
        )
        == 0
    )
    assert float(np.max(np.abs(nac_ij + nac_ji))) < 1e-10
    nac_fd = _nacv_fd(_LIH_ATOM, "sto-3g", 0, 1).ravel()
    nac_err = min(
        float(np.max(np.abs(nac_ij - nac_fd))), float(np.max(np.abs(nac_ij + nac_fd)))
    )
    assert nac_err < 1e-5

    lib.gdft_fssh_run.argtypes = [
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.POINTER(ffi.gdft_fssh_cfg),
        _C_DBL_P,
        _C_DBL_P,
        ctypes.POINTER(ffi.gdft_fssh_res),
    ]
    lib.gdft_fssh_run.restype = ctypes.c_int

    @_FSSH_EVAL_CB
    def _eval_cb(
        natm: int, xyz_p: Any, nst: int, e_p: Any, g_p: Any, nac_p: Any, _ctx: Any
    ) -> int:
        dof = 3 * natm
        x = float(xyz_p[0])
        e, g, d = _tully_eval(x, e_offset=-75.0)
        for s in range(nst):
            e_p[s] = e[s]
            for k in range(dof):
                g_p[s * dof + k] = g[s] if k == 0 else 0.0
        for i in range(nst):
            for j in range(nst):
                for k in range(dof):
                    nac_p[(i * nst + j) * dof + k] = d[i, j] if k == 0 else 0.0
        return 0

    mass_amu = np.array([2000.0 / AMU_ME], dtype=np.float64)
    xyz0 = np.array([-5.0, 0.0, 0.0], dtype=np.float64)
    vel_hi = np.array([15.0 / 2000.0, 0.0, 0.0], dtype=np.float64)
    pops = np.zeros(2, dtype=np.float64)
    cfg = ffi.gdft_fssh_cfg(
        nstates=2,
        init_state=0,
        nsteps=300,
        elec_substeps=40,
        dt_fs=5.0 / _FS_AU,
        edc_c=-1.0,
        rng_seed=101,
        eval=ctypes.cast(_eval_cb, ctypes.c_void_p),
        eval_ctx=None,
    )
    xyz_out = np.zeros(3, dtype=np.float64)
    vel_out = np.zeros(3, dtype=np.float64)
    fssh_res = ffi.gdft_fssh_res(pops=pops.ctypes.data_as(_C_DBL_P))
    rc_fssh = lib.gdft_fssh_run(
        1,
        mass_amu.ctypes.data_as(_C_DBL_P),
        xyz0.ctypes.data_as(_C_DBL_P),
        vel_hi.ctypes.data_as(_C_DBL_P),
        ctypes.byref(cfg),
        xyz_out.ctypes.data_as(_C_DBL_P),
        vel_out.ctypes.data_as(_C_DBL_P),
        ctypes.byref(fssh_res),
    )
    assert rc_fssh == 0
    assert abs(float(np.sum(pops)) - 1.0) < 1e-12
    assert fssh_res.max_edrift < 1e-5

    rc_md, pts_md = _md_run(
        "H 0 0 0; H 0 0 0.73",
        nsteps=30,
        dt_au=10.0,
        vel_in=np.zeros(6, dtype=np.float64),
    )
    assert rc_md == 0 and len(pts_md) == 31
    e_tot = np.array([p["e_tot"] for p in pts_md])
    assert float(np.max(np.abs(e_tot - e_tot[0]))) < 1e-5


def t_pbc_pw_dfpt_gw_chain() -> None:
    """Verify diamond Si UPF/KB IBZ parity, 3D DFPT acoustic sum rule, and G=0 head/wing G0W0/BSE."""
    si_upf = _make_upf_xml("Si", 4.0, 0.50, -4.5, 0.60, 18.0, 0.55, 2.0)
    lat, atoms = _si_diamond_cell()
    pw_full = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(3, 3, 3),
        nbands=8,
        xc="lda",
        sigma=1.0e-3,
        upf={"Si": si_upf},
        use_sym=False,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        nthreads=2,
    ).run()
    pw_ibz = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(3, 3, 3),
        nbands=8,
        xc="lda",
        sigma=1.0e-3,
        upf={"Si": si_upf},
        use_sym=True,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        nthreads=2,
    ).run()
    assert pw_full.converged and pw_ibz.converged
    assert abs(pw_ibz.e_nl) > 1.0e-3
    assert abs(pw_ibz.e_tot - pw_full.e_tot) < 1e-10

    a_h2 = 6.0
    cell_h2 = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
        a=[[a_h2, 0.0, 0.0], [0.0, a_h2, 0.0], [0.0, 0.0, a_h2]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    masses = np.array([1.00784, 1.00784], dtype=np.float64)
    q_path, _dists, _ticks, _labels = bz_path_3d(("G", "X", "L"), n_per_seg=3)
    q_all = np.vstack([q_path, -q_path])
    nq = q_path.shape[0]
    dfpt = DFPT(cell_h2, disp_bohr=5.0e-4, nthreads=2).run(q_all, masses)
    assert dfpt.freqs_cm is not None and dfpt.dyn is not None
    for iq in range(q_all.shape[0]):
        assert float(np.max(np.abs(dfpt.dyn[iq] - dfpt.dyn[iq].conj().T))) < 1e-12
    assert float(np.max(np.abs(dfpt.freqs_cm[:nq] - dfpt.freqs_cm[nq:]))) < 1e-12
    d0 = dfpt.dyn[0].real
    asr_err = 0.0
    for ax in range(3):
        for bx in range(3):
            s = sum(d0[3 * i + ax, 3 * j + bx] for i in range(2) for j in range(2))
            asr_err = max(asr_err, abs(float(s)))
    assert asr_err < 1e-12

    cell_he = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]],
        basis="cc-pvdz",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gw_he = KGW(
        cell_he, nk=(2, 2, 2), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    assert gw_he.converged
    assert gw_he.eps_macro > 1.0
    assert gw_he.eps_inv_00 == pytest.approx(1.0 / gw_he.eps_macro, rel=1e-12)
    assert 0.0 < gw_he.bse_e1 < gw_he.gw_gap
    assert gw_he.exciton_binding > 0.0
    assert gw_he.e_krpa < 0.0


def t_interop_units_gpu_mpi_chain() -> None:
    """Verify TREXIO/Molden, units, i-PI+PLUMED, GFN2-xTB ASE, MPI 2D parity, and Metal Ozaki FP64."""
    mol = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()
    assert mf.converged
    ovlp = mol.intor("int1e_ovlp")
    nelec = float(mol.nelectron)

    trex = interop.from_trexio(interop.to_trexio(mf, include_integrals=True))
    assert abs(float(np.einsum("ij,ji->", trex["dm"], trex["overlap"])) - nelec) < 1e-12
    assert abs(float(np.einsum("ij,ji->", trex["dm"], ovlp)) - nelec) < 1e-12

    mf_ks = dft.RKS(mol, xc="pbe", nthreads=2).run()
    mld = interop.from_molden(interop.to_molden(mf_ks))
    dm_mld = (mld["mo_coeff"] * mld["mo_occ"]) @ mld["mo_coeff"].T
    assert abs(float(np.einsum("ij,ji->", dm_mld, ovlp)) - nelec) < 1e-12

    x_val = 1.7320508075688772
    for u in ("eV", "kcal/mol", "angstrom", "GPa", "debye", "fs", "K", "amu"):
        y_val = units.to_au(units.from_au(x_val, u), u)
        assert abs(y_val - x_val) / abs(x_val) < 1e-14
    try:
        import pint  # noqa: F401

        q_ev = units.from_au(x_val, "eV", as_pint=True)
        assert abs(units.to_au(q_ev) - x_val) / abs(x_val) < 1e-14
    except (ImportError, TypeError):
        pass

    plumed = interop.PlumedHook(
        natm=3, cv="distance", atoms=(0, 1), restraint=(1.85, 0.15)
    )
    srv_sock, cli_sock = socket.socketpair()
    client = interop.IPIClient(
        mol=mol, xc=None, sock=cli_sock, plumed=plumed, nthreads=2, need_init=True
    )
    client_err: list[BaseException] = []

    def _run_client() -> None:
        try:
            client.run()
        except (RuntimeError, ValueError, OSError, EOFError, AssertionError) as exc:
            client_err.append(exc)

    th = threading.Thread(target=_run_client, daemon=True)
    th.start()
    try:
        srv_sock.sendall(b"STATUS      ")
        assert _recv_exact(srv_sock, 12) == b"NEEDINIT    "
        init_msg = b"gdft-cross"
        srv_sock.sendall(
            b"INIT        " + struct.pack("<ii", 0, len(init_msg)) + init_msg
        )
        srv_sock.sendall(b"STATUS      ")
        assert _recv_exact(srv_sock, 12) == b"READY       "
        cell = np.diag([20.0, 20.0, 20.0]).astype(np.float64)
        inv_cell = np.linalg.inv(cell)
        xyz = mol.atom_coords(unit="Bohr").copy()
        srv_sock.sendall(
            b"POSDATA     "
            + np.ascontiguousarray(cell.T, dtype="<f8").tobytes()
            + np.ascontiguousarray(inv_cell.T, dtype="<f8").tobytes()
            + struct.pack("<i", 3)
            + np.ascontiguousarray(xyz, dtype="<f8").tobytes()
        )
        srv_sock.sendall(b"STATUS      ")
        assert _recv_exact(srv_sock, 12) == b"HAVEDATA    "
        srv_sock.sendall(b"GETFORCE    ")
        assert _recv_exact(srv_sock, 12) == b"FORCEREADY  "
        e_recv = struct.unpack("<d", _recv_exact(srv_sock, 8))[0]
        natm_recv = struct.unpack("<i", _recv_exact(srv_sock, 4))[0]
        assert natm_recv == 3
        f_recv = np.frombuffer(
            _recv_exact(srv_sock, 24 * natm_recv), dtype="<f8"
        ).reshape(natm_recv, 3)
        _ = _recv_exact(srv_sock, 72)
        n_extra = struct.unpack("<i", _recv_exact(srv_sock, 4))[0]
        if n_extra > 0:
            _ = _recv_exact(srv_sock, n_extra)
        e_bias, f_bias = plumed.bias(xyz)
        g_ref = mf.nuc_grad_method().kernel()
        assert abs(e_recv - (mf.e_tot + e_bias)) < 1e-10
        assert np.max(np.abs(f_recv - (-g_ref + f_bias))) < 1e-10
        srv_sock.sendall(b"EXIT        ")
    finally:
        srv_sock.close()
        th.join(timeout=5.0)
        cli_sock.close()
    assert not client_err

    ase = pytest.importorskip("ase")
    pos = np.array(
        [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64
    )
    atoms_ase = ase.Atoms("OH2", positions=pos)
    atoms_ase.calc = GFN2XTBCalculator()
    e_ev = atoms_ase.get_potential_energy()
    f_ev_ang = atoms_ase.get_forces()
    assert np.isfinite(e_ev)
    h_xtb = 1e-4
    f_fd = np.zeros_like(pos)
    for a in range(3):
        for c in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[a, c] += h_xtb
            pm[a, c] -= h_xtb
            ap = ase.Atoms("OH2", positions=pp)
            am = ase.Atoms("OH2", positions=pm)
            ap.calc = GFN2XTBCalculator()
            am.calc = GFN2XTBCalculator()
            f_fd[a, c] = -(ap.get_potential_energy() - am.get_potential_energy()) / (
                2.0 * h_xtb
            )
    assert np.max(np.abs(f_ev_ang - f_fd)) < 1e-6
    xtb_ref = GFN2XTB(
        gto.Mole(
            atom=[("O", tuple(pos[0])), ("H", tuple(pos[1])), ("H", tuple(pos[2]))],
            basis="sto-3g",
            unit="Angstrom",
        ).build()
    )
    xtb_ref.kernel()
    assert abs(e_ev - xtb_ref.e_tot * HARTREE_TO_EV) < 1e-10

    lib = require_lib_gdft()
    lib.gdft_comm_grid2d_kernel.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.gdft_comm_grid2d_kernel.restype = ctypes.c_int
    rng = np.random.default_rng(2026)
    a_m = np.ascontiguousarray(rng.standard_normal((17, 23)), dtype=np.float64)
    b_m = np.ascontiguousarray(rng.standard_normal((23, 19)), dtype=np.float64)
    c1 = np.zeros((17, 19), dtype=np.float64)
    c2 = np.zeros((17, 19), dtype=np.float64)
    assert (
        lib.gdft_comm_grid2d_kernel(
            1,
            1,
            0,
            17,
            23,
            19,
            a_m.ctypes.data_as(_C_DBL_P),
            b_m.ctypes.data_as(_C_DBL_P),
            c1.ctypes.data_as(_C_DBL_P),
        )
        == 0
    )
    assert (
        lib.gdft_comm_grid2d_kernel(
            2,
            2,
            0,
            17,
            23,
            19,
            a_m.ctypes.data_as(_C_DBL_P),
            b_m.ctypes.data_as(_C_DBL_P),
            c2.ctypes.data_as(_C_DBL_P),
        )
        == 0
    )
    assert float(np.max(np.abs(c1 - c2))) < 1e-12
    assert float(np.max(np.abs(c2 - (a_m @ b_m)))) < 1e-12

    lib.gdft_gpu_available.argtypes = [ctypes.c_int]
    lib.gdft_gpu_available.restype = ctypes.c_int
    if lib.gdft_gpu_available(ffi.GDFT_GPU_BACKEND_METAL) == 1:
        lib.gdft_gpu_init.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.gdft_gpu_init.restype = ctypes.c_int
        lib.gdft_gpu_shutdown.argtypes = [ctypes.c_void_p]
        lib.gdft_gpu_shutdown.restype = None
        lib.gdft_gpu_ozaki_dgemm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_int,
            _C_INT_P,
        ]
        lib.gdft_gpu_ozaki_dgemm.restype = ctypes.c_int
        dev = ctypes.c_void_p()
        assert (
            lib.gdft_gpu_init(ffi.GDFT_GPU_BACKEND_METAL, 0, ctypes.byref(dev))
            == ffi.GDFT_GPU_OK
        )
        try:
            m_g, n_g, k_g = 64, 64, 64
            ag = np.ascontiguousarray(rng.standard_normal((m_g, k_g)), dtype=np.float64)
            bg = np.ascontiguousarray(rng.standard_normal((k_g, n_g)), dtype=np.float64)
            cg = np.ascontiguousarray(rng.standard_normal((m_g, n_g)), dtype=np.float64)
            ref_g = 1.0 * (ag @ bg) + 0.5 * cg
            calls = ctypes.c_int()
            rc_g = lib.gdft_gpu_ozaki_dgemm(
                dev,
                0,
                0,
                m_g,
                n_g,
                k_g,
                1.0,
                ag.ctypes.data,
                k_g,
                bg.ctypes.data,
                n_g,
                0.5,
                cg.ctypes.data,
                n_g,
                ctypes.byref(calls),
            )
            assert rc_g == ffi.GDFT_GPU_OK and calls.value > 0
            assert float(np.linalg.norm(cg - ref_g) / np.linalg.norm(ref_g)) < 1e-12
        finally:
            lib.gdft_gpu_shutdown(dev)


test_embed_dlpno_corr = t_embed_dlpno_corr
test_rel_x2c_dcb_xas_rixs = t_rel_x2c_dcb_xas_rixs
test_ad_mlxc_corr_chain = t_ad_mlxc_corr_chain
test_soc_nacv_fssh_chain = t_soc_nacv_fssh_chain
test_pbc_pw_dfpt_gw_chain = t_pbc_pw_dfpt_gw_chain
test_interop_units_gpu_mpi_chain = t_interop_units_gpu_mpi_chain
