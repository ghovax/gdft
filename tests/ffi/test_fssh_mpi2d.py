"""In-memory verification for 2D block-cyclic MPI slabs, conical-intersection FSSH/EDC, AIMS, and DLPNO-MP2."""

from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import gto, mp, scf
from gdft._bridge import c_str, require_lib_g16
from gdft.units import AMU_ME, BOHR

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_INT_P = ctypes.POINTER(ctypes.c_int)
_FS_AU = 41.341374575751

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

_NA_PES_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    _C_DBL_P,
    _C_DBL_P,
    _C_DBL_P,
    _C_DBL_P,
    ctypes.c_void_p,
)


class _CommT(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_int),
        ("size", ctypes.c_int),
        ("is_mpi", ctypes.c_int),
        ("impl", ctypes.c_void_p),
    ]


class _Grid2dT(ctypes.Structure):
    _fields_ = [
        ("prow", ctypes.c_int),
        ("pcol", ctypes.c_int),
        ("my_row", ctypes.c_int),
        ("my_col", ctypes.c_int),
        ("world", _CommT),
        ("row_comm", _CommT),
        ("col_comm", _CommT),
    ]


class _DfSlabT(ctypes.Structure):
    _fields_ = [
        ("p_start", ctypes.c_int64),
        ("p_count", ctypes.c_int64),
        ("naux_glob", ctypes.c_int64),
        ("row_start", ctypes.c_int64),
        ("row_count", ctypes.c_int64),
        ("col_start", ctypes.c_int64),
        ("col_count", ctypes.c_int64),
    ]


def _lib() -> Any:
    lib = ffi.LIB_GDFT
    if not getattr(lib, "_c13_fssh_mpi2d_bound", False):
        lib.gdft_comm_owner2d.argtypes = [
            ctypes.POINTER(_Grid2dT),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _C_INT_P,
            _C_INT_P,
        ]
        lib.gdft_comm_owner2d.restype = ctypes.c_int
        lib.gdft_comm_df_slab.argtypes = [
            ctypes.POINTER(_Grid2dT),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(_DfSlabT),
        ]
        lib.gdft_comm_df_slab.restype = ctypes.c_int
        lib.gdft_comm_grid2d_kernel.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
        ]
        lib.gdft_comm_grid2d_kernel.restype = ctypes.c_int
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
        lib.gdft_td_nacv.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_DBL_P,
            _C_DBL_P,
        ]
        lib.gdft_td_nacv.restype = ctypes.c_int
        lib.gdft_aims_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.gdft_aims_run.restype = ctypes.c_int
        lib.gdft_aims_res_free.argtypes = [ctypes.c_void_p]
        lib.gdft_aims_res_free.restype = None
        lib._c13_fssh_mpi2d_bound = True
    return lib


def test_mpi2d_owner_slab() -> None:
    """Verify 2D block-cyclic ownership and disjoint 3-index auxiliary-slab partitioning."""
    lib = _lib()
    g = _Grid2dT(prow=2, pcol=3, my_row=0, my_col=0)
    orow = ctypes.c_int(-1)
    ocol = ctypes.c_int(-1)
    for r in range(12):
        for c in range(12):
            rk = lib.gdft_comm_owner2d(
                ctypes.byref(g), r, c, 2, 3, ctypes.byref(orow), ctypes.byref(ocol)
            )
            exp_r = (r // 2) % 2
            exp_c = (c // 3) % 3
            assert orow.value == exp_r and ocol.value == exp_c
            assert rk == exp_r * 3 + exp_c

    # Verify exact disjoint cover of (naux, ncol) across 2x2 grid
    naux, nrow, ncol = 37, 19, 13
    covered = np.zeros((naux, ncol), dtype=np.int32)
    for pr in range(2):
        for pc in range(2):
            g2 = _Grid2dT(
                prow=2,
                pcol=2,
                my_row=pr,
                my_col=pc,
                world=_CommT(rank=pr * 2 + pc, size=4),
                row_comm=_CommT(rank=pc, size=2),
                col_comm=_CommT(rank=pr, size=2),
            )
            sl = _DfSlabT()
            assert (
                lib.gdft_comm_df_slab(
                    ctypes.byref(g2), naux, nrow, ncol, ctypes.byref(sl)
                )
                == 0
            )
            assert sl.naux_glob == naux
            covered[
                sl.p_start : sl.p_start + sl.p_count,
                sl.col_start : sl.col_start + sl.col_count,
            ] += 1
    assert np.all(covered == 1)


@pytest.mark.parametrize(("prow", "pcol"), [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_mpi2d_summa_dfk_dfmp2_bit_identical(prow: int, pcol: int) -> None:
    """Verify SUMMA dgemm, 2D DF-K slab, and 2D DF-MP2 slab match exact references to < 1e-13."""
    lib = _lib()
    rng = np.random.default_rng(2026)

    # Mode 0: SUMMA 2D dgemm C(17, 19) = A(17, 23) @ B(23, 19)
    m, k, n = 17, 23, 19
    a = np.ascontiguousarray(rng.standard_normal((m, k)), dtype=np.float64)
    b = np.ascontiguousarray(rng.standard_normal((k, n)), dtype=np.float64)
    c_out = np.zeros((m, n), dtype=np.float64)
    rc = lib.gdft_comm_grid2d_kernel(
        prow,
        pcol,
        0,
        m,
        k,
        n,
        a.ctypes.data_as(_C_DBL_P),
        b.ctypes.data_as(_C_DBL_P),
        c_out.ctypes.data_as(_C_DBL_P),
    )
    assert rc == 0
    assert float(np.max(np.abs(c_out - (a @ b)))) < 1e-13

    # Mode 1: Distributed 3-index auxiliary-slab DF-K
    naux, nao, nocc = 29, 11, 7
    b_dfk = np.ascontiguousarray(
        rng.standard_normal((naux, nao, nocc)) / math.sqrt(naux), dtype=np.float64
    )
    k_ref = np.einsum("pmk,pnk->mn", b_dfk, b_dfk, optimize=True)
    k_out = np.zeros((nao, nao), dtype=np.float64)
    rc = lib.gdft_comm_grid2d_kernel(
        prow,
        pcol,
        1,
        naux,
        nao,
        nocc,
        b_dfk.ctypes.data_as(_C_DBL_P),
        ctypes.cast(0, _C_DBL_P),
        k_out.ctypes.data_as(_C_DBL_P),
    )
    assert rc == 0
    assert float(np.max(np.abs(k_out - k_ref))) < 1e-13

    # Mode 2: Distributed 3-index auxiliary-slab DF-MP2
    o, v = 5, 9
    b_mp2 = np.ascontiguousarray(
        rng.standard_normal((naux, o, v)) / math.sqrt(naux), dtype=np.float64
    )
    eps = np.ascontiguousarray(
        np.concatenate([-1.5 + 0.2 * np.arange(o), 0.4 + 0.15 * np.arange(v)]),
        dtype=np.float64,
    )
    eri = np.einsum("pia,pjb->iajb", b_mp2, b_mp2, optimize=True)
    denom = (
        eps[:o, None, None, None]
        + eps[None, None, :o, None]
        - eps[None, o:, None, None]
        - eps[None, None, None, o:]
    )
    e_ref = float(np.sum(eri * (2.0 * eri - eri.transpose(0, 3, 2, 1)) / denom))
    e_out = np.zeros(1, dtype=np.float64)
    rc = lib.gdft_comm_grid2d_kernel(
        prow,
        pcol,
        2,
        naux,
        o,
        v,
        b_mp2.ctypes.data_as(_C_DBL_P),
        eps.ctypes.data_as(_C_DBL_P),
        e_out.ctypes.data_as(_C_DBL_P),
    )
    assert rc == 0
    assert abs(float(e_out[0]) - e_ref) < 1e-13


def _ci2d_eval(x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D linear-vibronic conical intersection H = [[a*x, c*y], [c*y, -a*x]] + 0.5*k*(x^2+y^2)*I."""
    a_c, c_c, k_h = 0.02, 0.015, 0.002
    v0 = 0.5 * k_h * (x * x + y * y)
    u = a_c * x
    w = c_c * y
    rad = math.sqrt(u * u + w * w + 1e-16)
    e = np.array([v0 - rad, v0 + rad], dtype=np.float64)
    dr_dx = (a_c * a_c * x) / rad
    dr_dy = (c_c * c_c * y) / rad
    g = np.array(
        [
            [k_h * x - dr_dx, k_h * y - dr_dy, 0.0],
            [k_h * x + dr_dx, k_h * y + dr_dy, 0.0],
        ],
        dtype=np.float64,
    )
    d01_x = -0.5 * a_c * w / (rad * rad)
    d01_y = 0.5 * c_c * u / (rad * rad)
    nac = np.zeros((2, 2, 3), dtype=np.float64)
    nac[0, 1, 0] = d01_x
    nac[0, 1, 1] = d01_y
    nac[1, 0, 0] = -d01_x
    nac[1, 0, 1] = -d01_y
    return e, g, nac


def test_fssh_conical_intersection_2d_edc() -> None:
    """Verify S1->S0 FSSH across a 2D conical intersection with EDC decoherence, norm < 1e-12, drift < 1e-5 Ha."""
    lib = _lib()

    @_FSSH_EVAL_CB
    def _eval_cb(
        natm: int,
        xyz_p: Any,
        nst: int,
        e_p: Any,
        g_p: Any,
        nac_p: Any,
        _ctx: Any,
    ) -> int:
        e, g, nac = _ci2d_eval(float(xyz_p[0]), float(xyz_p[1]))
        for s in range(nst):
            e_p[s] = e[s]
            for k in range(3):
                g_p[s * 3 + k] = g[s, k]
        for i in range(nst):
            for j in range(nst):
                for k in range(3):
                    nac_p[(i * nst + j) * 3 + k] = nac[i, j, k]
        return 0

    mass_amu = np.array([2000.0 / AMU_ME], dtype=np.float64)
    xyz0 = np.array([-3.0, 0.15, 0.0], dtype=np.float64)
    vel0 = np.array([18.0 / 2000.0, 0.0, 0.0], dtype=np.float64)

    hops_s0 = 0
    for seed in range(1, 21):
        pops = np.zeros(2, dtype=np.float64)
        cfg = ffi.gdft_fssh_cfg(
            nstates=2,
            init_state=1,
            nsteps=850,
            elec_substeps=40,
            dt_fs=1.0 / _FS_AU,
            edc_c=0.1,
            rng_seed=seed * 7919,
            eval=ctypes.cast(_eval_cb, ctypes.c_void_p),
            eval_ctx=None,
        )
        xyz_out = np.zeros(3, dtype=np.float64)
        vel_out = np.zeros(3, dtype=np.float64)
        res = ffi.gdft_fssh_res(pops=pops.ctypes.data_as(_C_DBL_P))
        rc = lib.gdft_fssh_run(
            1,
            mass_amu.ctypes.data_as(_C_DBL_P),
            xyz0.ctypes.data_as(_C_DBL_P),
            vel0.ctypes.data_as(_C_DBL_P),
            ctypes.byref(cfg),
            xyz_out.ctypes.data_as(_C_DBL_P),
            vel_out.ctypes.data_as(_C_DBL_P),
            ctypes.byref(res),
        )
        assert rc == 0
        assert abs(float(np.sum(pops)) - 1.0) < 1e-12
        assert res.max_edrift < 1e-5, f"CI FSSH drift {res.max_edrift:.3e}"
        if res.final_state == 0:
            hops_s0 += 1
        # EDC collapses inactive population cleanly after exiting the CI seam
        assert pops[res.final_state] > 0.9
    assert hops_s0 >= 3, f"Expected S1->S0 CI hops, got {hops_s0}/20"


def test_fssh_ab_initio_lih_tddft_avoided_crossing() -> None:
    """Verify ab-initio LiH TD-DFT FSSH trajectory near stretched avoided crossing."""
    lib = _lib()
    lib16 = require_lib_g16()
    bkey = lib16.gjf_basis_key(c_str("sto-3g"))
    fn_handle = lib16.g16_func_open(0)

    def _lih_td_eval(z_li: float, z_h: float) -> tuple[np.ndarray, np.ndarray]:
        in_job = ffi.gjf_job()
        in_job.func = 0
        in_job.basis = bkey
        in_job.label = bkey
        in_job.charge = 0
        in_job.mult = 1
        in_job.unres = 0
        in_job.natm = 2
        z_arr = np.array([3, 1], dtype=np.int32)
        xyz_arr = np.array([0.0, 0.0, z_li, 0.0, 0.0, z_h], dtype=np.float64)
        ghost_arr = np.zeros(2, dtype=np.int32)
        ctypes.memmove(in_job.z, z_arr.ctypes.data, z_arr.nbytes)
        ctypes.memmove(in_job.xyz, xyz_arr.ctypes.data, xyz_arr.nbytes)
        ctypes.memmove(in_job.ghost, ghost_arr.ctypes.data, ghost_arr.nbytes)
        job = ffi.gdft_job()
        err_buf = ctypes.create_string_buffer(512)
        assert (
            lib16.g16_job_init(
                ctypes.byref(job), ctypes.byref(in_job), fn_handle, 1, err_buf, 512
            )
            == 0
        )
        job.tol_e = 1e-10
        job.tol_g = 1e-8
        nac = np.zeros(6, dtype=np.float64)
        de = ctypes.c_double(0.0)
        rc = lib.gdft_td_nacv(
            ctypes.byref(job), 0, 1, 0, nac.ctypes.data_as(_C_DBL_P), ctypes.byref(de)
        )
        assert rc == 0
        mol = gto.M(
            atom=f"Li 0 0 {z_li * BOHR}; H 0 0 {z_h * BOHR}",
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).run()
        e_gs = float(mf.e_tot)
        return np.array([e_gs, e_gs + float(de.value)], dtype=np.float64), nac

    @_FSSH_EVAL_CB
    def _eval_cb(
        natm: int,
        xyz_p: Any,
        nst: int,
        e_p: Any,
        g_p: Any,
        nac_p: Any,
        _ctx: Any,
    ) -> int:
        z_li, z_h = float(xyz_p[2]), float(xyz_p[5])
        e0, nac = _lih_td_eval(z_li, z_h)
        h_fd = 2.0e-4
        ep, _ = _lih_td_eval(z_li, z_h + h_fd)
        em, _ = _lih_td_eval(z_li, z_h - h_fd)
        gz = (ep - em) / (2.0 * h_fd)
        for s in range(nst):
            e_p[s] = e0[s]
            for k in range(6):
                g_p[s * 6 + k] = 0.0
            g_p[s * 6 + 2] = -gz[s]
            g_p[s * 6 + 5] = gz[s]
        for i in range(nst * nst * 6):
            nac_p[i] = 0.0
        for k in range(6):
            nac_p[(0 * nst + 1) * 6 + k] = nac[k]
            nac_p[(1 * nst + 0) * 6 + k] = -nac[k]
        return 0

    try:
        mass_amu = np.array([7.016, 1.007825], dtype=np.float64)
        xyz0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 4.2], dtype=np.float64)
        vel0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.002], dtype=np.float64)
        pops = np.zeros(2, dtype=np.float64)
        cfg = ffi.gdft_fssh_cfg(
            nstates=2,
            init_state=1,
            nsteps=8,
            elec_substeps=40,
            dt_fs=0.1,
            edc_c=0.1,
            rng_seed=42,
            eval=ctypes.cast(_eval_cb, ctypes.c_void_p),
            eval_ctx=None,
        )
        xyz_out = np.zeros(6, dtype=np.float64)
        vel_out = np.zeros(6, dtype=np.float64)
        res = ffi.gdft_fssh_res(pops=pops.ctypes.data_as(_C_DBL_P))
        rc = lib.gdft_fssh_run(
            2,
            mass_amu.ctypes.data_as(_C_DBL_P),
            xyz0.ctypes.data_as(_C_DBL_P),
            vel0.ctypes.data_as(_C_DBL_P),
            ctypes.byref(cfg),
            xyz_out.ctypes.data_as(_C_DBL_P),
            vel_out.ctypes.data_as(_C_DBL_P),
            ctypes.byref(res),
        )
        assert rc == 0
        assert abs(float(np.sum(pops)) - 1.0) < 1e-12
        assert res.max_edrift < 1e-5, f"LiH FSSH drift {res.max_edrift:.3e}"
    finally:
        lib16.g16_func_close(fn_handle)


def test_aims_conical_intersection_spawning() -> None:
    """Verify modularized AIMS spawns child TBFs across the 2D CI seam and preserves norm."""
    lib = _lib()

    @_NA_PES_CB
    def _pes_cb(
        dof: int,
        nst: int,
        x_p: Any,
        e_p: Any,
        g_p: Any,
        nac_p: Any,
        _ctx: Any,
    ) -> int:
        e, g, nac = _ci2d_eval(float(x_p[0]), float(x_p[1]))
        for s in range(nst):
            e_p[s] = e[s]
            g_p[s * dof + 0] = g[s, 0]
            g_p[s * dof + 1] = g[s, 1]
        for i in range(nst):
            for j in range(nst):
                nac_p[(i * nst + j) * dof + 0] = nac[i, j, 0]
                nac_p[(i * nst + j) * dof + 1] = nac[i, j, 1]
        return 0

    mass = np.array([2000.0, 2000.0], dtype=np.float64)
    alpha = np.array([4.0, 4.0], dtype=np.float64)
    x0 = np.array([-2.0, 0.15], dtype=np.float64)
    p0 = np.array([20.0, 0.0], dtype=np.float64)
    cfg = ffi.gdft_aims_cfg(
        dof=2,
        nstates=2,
        init_state=1,
        nsteps=220,
        max_tbf=8,
        nthreads=1,
        dt=2.0,
        spawn_thresh=0.005,
        min_overlap=0.5,
        mass=mass.ctypes.data_as(_C_DBL_P),
        alpha=alpha.ctypes.data_as(_C_DBL_P),
        x0=x0.ctypes.data_as(_C_DBL_P),
        p0=p0.ctypes.data_as(_C_DBL_P),
    )
    res = ffi.gdft_aims_res()
    rc = lib.gdft_aims_run(
        ctypes.byref(cfg),
        ctypes.cast(_pes_cb, ctypes.c_void_p),
        None,
        ctypes.byref(res),
    )
    try:
        assert rc == 0
        assert res.n_spawns >= 1
        assert res.n_tbf_final >= 2
        assert abs(res.norm_final - 1.0) < 0.05
    finally:
        lib.gdft_aims_res_free(ctypes.byref(res))


def test_dlpno_mp2_local_domain() -> None:
    """Verify optimized local-domain DLPNO-MP2 achieves >99.6% recovery and monotonic convergence on aspirin."""
    asp = (
        "C -1.031 -0.105 0.000; C -0.354 1.116 0.000; C 1.040 1.132 0.000;"
        "C 1.751 -0.068 0.000; C 1.073 -1.288 0.000; C -0.320 -1.304 0.000;"
        "C -2.522 -0.119 0.000; O -3.144 0.925 0.000; O -3.092 -1.352 0.000;"
        "O 1.737 2.345 0.000; C 1.045 3.532 0.000; O -0.155 3.605 0.000;"
        "C 1.925 4.749 0.000; H -0.897 2.054 0.000; H 2.836 -0.056 0.000;"
        "H 1.628 -2.221 0.000; H -0.849 -2.252 0.000; H -4.054 -1.318 0.000;"
        "H 1.320 5.654 0.000; H 2.556 4.703 0.889; H 2.556 4.703 -0.889"
    )
    mol = gto.M(atom=asp, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    e_can = mp.MP2(mf).run().e_corr
    t0 = time.perf_counter()
    m_loose = mp.MP2(mf).DLPNO(True, tcut_pno=1e-6).run()
    m_norm = mp.MP2(mf).DLPNO(True, tcut_pno=3.33e-7).run()
    dt = time.perf_counter() - t0
    assert m_loose.converged and m_norm.converged
    assert abs(m_norm.e_corr - e_can) < abs(m_loose.e_corr - e_can)
    rec = m_norm.e_corr / e_can
    assert 0.996 < rec < 1.002, (
        f"aspirin recovery {rec:.5f} out of range (dt={dt:.2f}s)"
    )
