"""In-memory verification of BO-AIMD, analytic TD-NACVs, Tully FSSH, AIMS, and distributed MPI partitioning."""

from __future__ import annotations

import ctypes
import math
from typing import Any

import gdft
import numpy as np
from gdft import _ffi as ffi
from gdft._bridge import c_str, require_lib_g16, require_lib_gdft
from gdft._intor import _init_c_job
from gdft.tdscf import td_xy
from gdft.units import AMU_ME, BOHR
from pyscf import gto

_FS_AU = 41.341373335
_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)


class _GdftComm(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_int),
        ("size", ctypes.c_int),
        ("is_mpi", ctypes.c_int),
        ("impl", ctypes.c_void_p),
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
_COMM_TASK_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_GdftComm), ctypes.c_void_p
)


def _lib() -> Any:
    lib = require_lib_gdft()
    if not getattr(lib, "_c10_dyn_mpi_bound", False):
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

        lib.gdft_td_nacv.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_DBL_P,
            _C_DBL_P,
        ]
        lib.gdft_td_nacv.restype = ctypes.c_int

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

        lib.gdft_comm_world.argtypes = []
        lib.gdft_comm_world.restype = _GdftComm
        lib.gdft_comm_rank.argtypes = [ctypes.POINTER(_GdftComm)]
        lib.gdft_comm_rank.restype = ctypes.c_int
        lib.gdft_comm_size.argtypes = [ctypes.POINTER(_GdftComm)]
        lib.gdft_comm_size.restype = ctypes.c_int
        lib.gdft_comm_barrier.argtypes = [ctypes.POINTER(_GdftComm)]
        lib.gdft_comm_barrier.restype = ctypes.c_int
        lib.gdft_comm_allreduce_sum.argtypes = [
            ctypes.POINTER(_GdftComm),
            _C_DBL_P,
            _C_DBL_P,
            ctypes.c_int64,
        ]
        lib.gdft_comm_allreduce_sum.restype = ctypes.c_int
        lib.gdft_comm_bcast.argtypes = [
            ctypes.POINTER(_GdftComm),
            _C_DBL_P,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.gdft_comm_bcast.restype = ctypes.c_int
        lib.gdft_comm_partition_range.argtypes = [
            ctypes.POINTER(_GdftComm),
            ctypes.c_int64,
            _C_I64_P,
            _C_I64_P,
        ]
        lib.gdft_comm_partition_range.restype = None
        lib.gdft_comm_sim_run.argtypes = [ctypes.c_int, _COMM_TASK_CB, ctypes.c_void_p]
        lib.gdft_comm_sim_run.restype = ctypes.c_int
        lib.gdft_comm_sharded_kernel.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
        ]
        lib.gdft_comm_sharded_kernel.restype = ctypes.c_int
        lib._c10_dyn_mpi_bound = True
    return lib


def _run_md(
    atom_str: str,
    *,
    basis: str = "sto-3g",
    nvt: int = 0,
    nsteps: int = 30,
    dt_au: float = 10.0,
    temp_k: float = 300.0,
    vel_in: np.ndarray | None = None,
    seed: int = 12345,
) -> tuple[int, list[dict[str, float]], np.ndarray]:
    lib = _lib()
    mol = gdft.M(atom=atom_str, basis=basis)
    mol._ensure_built()
    lib16 = require_lib_g16()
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
        mp = mp_p.contents
        pts.append(
            {
                "step": float(mp.step),
                "time_fs": float(mp.time_fs),
                "e_pot": float(mp.e_pot),
                "e_kin": float(mp.e_kin),
                "e_tot": float(mp.e_tot),
                "temp_k": float(mp.temp_k),
            }
        )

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
    rc = lib.gdft_md_run(
        ctypes.byref(job),
        0,
        nvt,
        nsteps,
        dt_au / _FS_AU,
        temp_k,
        vel_p,
        _cb,
        None,
        xyz_out.ctypes.data_as(_C_DBL_P),
        ctypes.byref(res),
    )
    lib16.g16_func_close(fn_handle)
    return int(rc), pts, xyz_out.reshape(-1, 3)


def test_bomd_nve_conservation() -> None:
    """NVE Velocity-Verlet BO-AIMD conserves total energy to < 1e-5 Ha over 30+ steps at dt = 10 au."""
    # H2 stretched slightly from equilibrium with zero initial velocity (pure vibrational NVE)
    rc_h2, pts_h2, xyz_h2 = _run_md(
        "H 0 0 0; H 0 0 0.73",
        nvt=0,
        nsteps=35,
        dt_au=10.0,
        vel_in=np.zeros(6, dtype=np.float64),
    )
    assert rc_h2 == 0
    assert len(pts_h2) == 36
    e_tot_h2 = np.array([p["e_tot"] for p in pts_h2])
    drift_h2 = float(np.max(np.abs(e_tot_h2 - e_tot_h2[0])))
    assert drift_h2 < 1e-5, f"H2 NVE drift {drift_h2:.3e} >= 1e-5 Ha"
    # COM must remain stationary
    com0 = np.array([0.0, 0.0, 0.73 / BOHR * 0.5])
    assert np.max(np.abs(np.mean(xyz_h2, axis=0) - com0)) < 1e-10

    # H2O NVE over 30 steps at dt = 10 au
    rc_w, pts_w, _ = _run_md(
        "O 0 0 0; H 0 0.757 0.635; H 0 -0.757 0.635",
        nvt=0,
        nsteps=30,
        dt_au=10.0,
        temp_k=100.0,
        seed=42,
    )
    assert rc_w == 0
    assert len(pts_w) == 31
    e_tot_w = np.array([p["e_tot"] for p in pts_w])
    drift_w = float(np.max(np.abs(e_tot_w - e_tot_w[0])))
    assert drift_w < 1e-5, f"H2O NVE drift {drift_w:.3e} >= 1e-5 Ha"


def test_bomd_nvt_csvr_langevin() -> None:
    """Bussi CSVR (nvt=1) and BAOAB Langevin (nvt=2) thermostats equilibrate temperature without COM drift."""
    for nvt_mode in (1, 2):
        rc, pts, xyz_out = _run_md(
            "H 0 0 0; H 0 0 0.74",
            nvt=nvt_mode,
            nsteps=40,
            dt_au=10.0,
            temp_k=300.0,
            vel_in=np.array([0.0, 0.0, 1e-4, 0.0, 0.0, -1e-4], dtype=np.float64),
            seed=777 + nvt_mode,
        )
        assert rc == 0
        assert len(pts) == 41
        temps = np.array([p["temp_k"] for p in pts[10:]])
        assert np.all(np.isfinite(temps))
        # Starting from near-zero T (~1.5 K), thermostat must heat the system substantially toward 300 K
        assert float(np.mean(temps)) > 50.0
        assert float(np.mean(temps)) < 1200.0
        # Zero COM drift preserved
        com0 = np.array([0.0, 0.0, 0.74 / BOHR * 0.5])
        assert np.max(np.abs(np.mean(xyz_out, axis=0) - com0)) < 1e-10


def _fd_state_overlap_nacv(
    atom_str: str,
    basis: str,
    si: int,
    sj: int,
    *,
    tda: bool = True,
    step: float = 1e-4,
) -> np.ndarray:
    m0 = gdft.M(atom=atom_str, basis=basis)
    syms = [m0.atom_symbol(i) for i in range(m0.natm)]
    r0 = m0.atom_coords(unit="Bohr").copy()

    def _run_at(
        coords: np.ndarray,
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray | None]:
        mol = gdft.M(
            atom=[(s, tuple(c)) for s, c in zip(syms, coords)], basis=basis, unit="Bohr"
        )
        mf = mol.RHF()
        mf.conv_tol = 1e-12
        mf.kernel()
        _e, x, y, cmo = td_xy(mf, nstates=max(si, sj) + 1, tda=tda)
        pm = gto.M(
            atom=[(s, tuple(c)) for s, c in zip(syms, coords)],
            basis=basis,
            unit="Bohr",
            verbose=0,
        )
        return pm, cmo, x, y

    pm0, c0, x0, _y0 = _run_at(r0)
    nocc = pm0.nelectron // 2

    def _ovlp(
        pm_b: Any, c_b: np.ndarray, x_b: np.ndarray, y_b: np.ndarray | None
    ) -> float:
        s_ao = gto.intor_cross("int1e_ovlp", pm0, pm_b)
        s_mo = c0.T @ s_ao @ c_b
        s_oo = s_mo[:nocc, :nocc]
        det0 = float(np.linalg.det(s_oo))
        s_inv = np.linalg.inv(s_oo)
        m_ov = s_inv @ s_mo[:nocc, nocc:]
        m_vo = s_mo[nocc:, :nocc] @ s_inv
        m_vv = s_mo[nocc:, nocc:] - s_mo[nocc:, :nocc] @ m_ov
        xj = x_b[sj - 1]
        xj0 = x0[sj - 1]
        ov_jj = (det0**2) * (
            float(np.einsum("ia,jb,ji,ab->", xj0, xj, s_inv, m_vv))
            + 2.0 * float(np.einsum("ia,jb,ai,jb->", xj0, xj, m_vo, m_ov))
        )
        sgn = 1.0 if ov_jj >= 0.0 else -1.0
        xj = sgn * xj
        yj = sgn * (y_b[sj - 1] if y_b is not None else np.zeros_like(xj))
        if si == 0:
            return float(math.sqrt(2.0) * (det0**2) * np.sum((xj + yj) * m_ov))
        xi = x0[si - 1]
        return float(
            (det0**2)
            * (
                np.einsum("ia,jb,ji,ab->", xi, xj, s_inv, m_vv)
                + 2.0 * np.einsum("ia,jb,ai,jb->", xi, xj, m_vo, m_ov)
            )
        )

    nac = np.zeros((m0.natm, 3), dtype=np.float64)
    for a in range(m0.natm):
        for c in range(3):
            rp = r0.copy()
            rm = r0.copy()
            rp[a, c] += step
            rm[a, c] -= step
            nac[a, c] = (_ovlp(*_run_at(rp)) - _ovlp(*_run_at(rm))) / (2.0 * step)
    return nac


def test_nacv_cis_fd_lih_h2o() -> None:
    """Analytic gdft_td_nacv matches FD state overlap <I(R)|J(R+dR)>/dR to < 1e-5 bohr^-1."""
    lib = _lib()
    cases = [
        ("Li 0 0 0; H 0 0 1.6", "sto-3g", 0, 1),
        ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "sto-3g", 0, 1),
        ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "sto-3g", 1, 2),
    ]
    for atom_str, basis, si, sj in cases:
        mol = gdft.M(atom=atom_str, basis=basis)
        job, _kj, _kb, _ka = _init_c_job(mol)
        job.tol_e = 1e-12
        job.tol_g = 1e-10
        nac_ij = np.zeros(3 * mol.natm, dtype=np.float64)
        nac_ji = np.zeros(3 * mol.natm, dtype=np.float64)
        de_ij = ctypes.c_double(0.0)
        de_ji = ctypes.c_double(0.0)
        rc1 = lib.gdft_td_nacv(
            ctypes.byref(job),
            si,
            sj,
            0,
            nac_ij.ctypes.data_as(_C_DBL_P),
            ctypes.byref(de_ij),
        )
        rc2 = lib.gdft_td_nacv(
            ctypes.byref(job),
            sj,
            si,
            0,
            nac_ji.ctypes.data_as(_C_DBL_P),
            ctypes.byref(de_ji),
        )
        assert rc1 == 0 and rc2 == 0
        assert abs(de_ij.value + de_ji.value) < 1e-12
        # Antisymmetry d_{IJ} = -d_{JI}
        assert float(np.max(np.abs(nac_ij + nac_ji))) < 1e-10
        nac_fd = _fd_state_overlap_nacv(atom_str, basis, si, sj, tda=True).ravel()
        err = min(
            float(np.max(np.abs(nac_ij - nac_fd))),
            float(np.max(np.abs(nac_ij + nac_fd))),
        )
        assert err < 1e-5, f"NACV ({si},{sj}) err={err:.3e} >= 1e-5 bohr^-1"


def _tully1_eval(
    x: float, e_offset: float = -75.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tully Model 1 single avoided crossing with realistic molecular energy offset."""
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


def test_fssh_rk4_norm_hops() -> None:
    """Tully FSSH preserves RK4 norm |sum|c_k|^2 - 1| < 1e-12, conserves energy across hops and frustrated hops."""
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
        dof = 3 * natm
        x = float(xyz_p[0])
        e, g, d = _tully1_eval(x, e_offset=-75.0)
        for s in range(nst):
            e_p[s] = e[s]
            for k in range(dof):
                g_p[s * dof + k] = g[s] if k == 0 else 0.0
        for i in range(nst):
            for j in range(nst):
                for k in range(dof):
                    nac_p[(i * nst + j) * dof + k] = d[i, j] if k == 0 else 0.0
        return 0

    mass_amu = np.array([2000.0 / AMU_ME], dtype=np.float64)  # 2000 a.u.
    xyz0 = np.array([-5.0, 0.0, 0.0], dtype=np.float64)

    # Pure RK4 norm conservation (edc_c = -1.0 disables decoherence) with -75 Ha energy offset
    vel_hi = np.array([15.0 / 2000.0, 0.0, 0.0], dtype=np.float64)
    pops = np.zeros(2, dtype=np.float64)
    cfg = ffi.gdft_fssh_cfg(
        nstates=2,
        init_state=0,
        nsteps=400,
        elec_substeps=40,
        dt_fs=5.0 / _FS_AU,
        edc_c=-1.0,
        rng_seed=101,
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
        vel_hi.ctypes.data_as(_C_DBL_P),
        ctypes.byref(cfg),
        xyz_out.ctypes.data_as(_C_DBL_P),
        vel_out.ctypes.data_as(_C_DBL_P),
        ctypes.byref(res),
    )
    assert rc == 0
    assert abs(float(np.sum(pops)) - 1.0) < 1e-12, (
        f"RK4 norm drift {abs(np.sum(pops) - 1.0):.3e}"
    )
    assert res.max_edrift < 1e-5, f"FSSH energy drift {res.max_edrift:.3e}"

    # Frustrated-hop reflection: sub-gap kinetic energy (E_kin = 0.00625 Ha > 0.005 Ha barrier, < 0.01 Ha gap)
    vel_lo = np.array([5.0 / 2000.0, 0.0, 0.0], dtype=np.float64)
    frust_total = 0
    for seed in range(1, 25):
        cfg_lo = ffi.gdft_fssh_cfg(
            nstates=2,
            init_state=0,
            nsteps=250,
            elec_substeps=40,
            dt_fs=15.0 / _FS_AU,
            edc_c=0.1,
            rng_seed=seed,
            eval=ctypes.cast(_eval_cb, ctypes.c_void_p),
            eval_ctx=None,
        )
        res_lo = ffi.gdft_fssh_res(pops=pops.ctypes.data_as(_C_DBL_P))
        rc_lo = lib.gdft_fssh_run(
            1,
            mass_amu.ctypes.data_as(_C_DBL_P),
            xyz0.ctypes.data_as(_C_DBL_P),
            vel_lo.ctypes.data_as(_C_DBL_P),
            ctypes.byref(cfg_lo),
            xyz_out.ctypes.data_as(_C_DBL_P),
            vel_out.ctypes.data_as(_C_DBL_P),
            ctypes.byref(res_lo),
        )
        assert rc_lo == 0
        assert abs(float(np.sum(pops)) - 1.0) < 1e-12
        assert res_lo.max_edrift < 1e-5
        frust_total += int(res_lo.n_frustrated)
    assert frust_total > 0, "Expected frustrated hops at sub-barrier momentum"


def test_aims_spawning() -> None:
    """AIMS spawns child TBFs across avoided crossing and maintains normalized populations."""
    lib = _lib()

    @_NA_PES_CB
    def _pes_cb(
        dof: int,
        nst: int,
        x_p: Any,
        e_p: Any,
        g_p: Any,
        d_p: Any,
        _ctx: Any,
    ) -> int:
        e, g, d = _tully1_eval(float(x_p[0]), e_offset=0.0)
        for s in range(nst):
            e_p[s] = e[s]
            g_p[s * dof] = g[s]
        for i in range(nst):
            for j in range(nst):
                d_p[(i * nst + j) * dof] = d[i, j]
        return 0

    mass = np.array([2000.0], dtype=np.float64)
    alpha = np.array([1.0], dtype=np.float64)
    x0 = np.array([-3.0], dtype=np.float64)
    p0 = np.array([15.0], dtype=np.float64)
    cfg = ffi.gdft_aims_cfg(
        dof=1,
        nstates=2,
        init_state=0,
        nsteps=80,
        max_tbf=8,
        nthreads=1,
        dt=10.0,
        spawn_thresh=0.002,
        min_overlap=0.6,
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
    assert rc == 0
    assert res.n_spawns >= 1
    assert res.n_tbf_final >= 2
    pops = np.ctypeslib.as_array(res.pop_final, shape=(2,)).copy()
    lib.gdft_aims_res_free(ctypes.byref(res))
    assert abs(float(np.sum(pops)) - 1.0) < 1e-10
    assert np.all(pops >= -1e-12)


def test_mpi_comm_collectives() -> None:
    """gdft_comm_t world, partition_range, bcast, barrier, and allreduce_sum match exact semantics."""
    lib = _lib()
    world = lib.gdft_comm_world()
    assert lib.gdft_comm_rank(ctypes.byref(world)) == 0
    assert lib.gdft_comm_size(ctypes.byref(world)) >= 1
    assert lib.gdft_comm_barrier(ctypes.byref(world)) == 0

    def _check_ranks(n_ranks: int) -> None:
        ranges = np.full((n_ranks, 2), -1, dtype=np.int64)
        bcast_out = np.zeros((n_ranks, 4), dtype=np.float64)
        ar_out = np.zeros((n_ranks, 4), dtype=np.float64)
        src_vals = np.array([1.25, -3.5, 7.75, 0.125], dtype=np.float64)

        @_COMM_TASK_CB
        def _task(comm_p: Any, _ctx: Any) -> int:
            rk = lib.gdft_comm_rank(comm_p)
            sz = lib.gdft_comm_size(comm_p)
            if sz != n_ranks:
                return -1
            s0 = ctypes.c_int64(0)
            s1 = ctypes.c_int64(0)
            lib.gdft_comm_partition_range(
                comm_p, 19, ctypes.byref(s0), ctypes.byref(s1)
            )
            ranges[rk, 0] = s0.value
            ranges[rk, 1] = s1.value
            buf = src_vals.copy() if rk == 0 else np.zeros(4, dtype=np.float64)
            if lib.gdft_comm_bcast(comm_p, buf.ctypes.data_as(_C_DBL_P), 4, 0) != 0:
                return -2
            bcast_out[rk] = buf
            loc = buf * float(rk + 1)
            glob = np.zeros(4, dtype=np.float64)
            if (
                lib.gdft_comm_allreduce_sum(
                    comm_p,
                    loc.ctypes.data_as(_C_DBL_P),
                    glob.ctypes.data_as(_C_DBL_P),
                    4,
                )
                != 0
            ):
                return -3
            ar_out[rk] = glob
            return lib.gdft_comm_barrier(comm_p)

        rc = lib.gdft_comm_sim_run(n_ranks, _task, None)
        assert rc == 0
        assert ranges[0, 0] == 0 and ranges[-1, 1] == 19
        for r in range(n_ranks - 1):
            assert ranges[r, 1] == ranges[r + 1, 0]
        expected_ar = src_vals * float(n_ranks * (n_ranks + 1) // 2)
        for r in range(n_ranks):
            assert np.allclose(bcast_out[r], src_vals, atol=0.0, rtol=0.0)
            assert np.max(np.abs(ar_out[r] - expected_ar)) < 1e-14

    for nr in (1, 2, 4):
        _check_ranks(nr)


def test_mpi_sharded_xc_dfk_mp2() -> None:
    """Distributed XC-grid, DF-K, and MP2 sharded contractions are bit-identical (< 1e-13) across 1, 2, 4 ranks."""
    lib = _lib()
    rng = np.random.default_rng(2026)

    # Mode 0: XC-grid Fock contraction V = phi^T diag(w) phi
    ngrid, nao = 137, 11
    phi = np.ascontiguousarray(rng.standard_normal((ngrid, nao)), dtype=np.float64)
    wts = np.ascontiguousarray(rng.uniform(0.01, 1.0, size=ngrid), dtype=np.float64)
    v_ref = (phi * wts[:, None]).T @ phi
    v_runs = {}
    for nr in (1, 2, 4):
        out = np.zeros((nao, nao), dtype=np.float64)
        rc = lib.gdft_comm_sharded_kernel(
            nr,
            0,
            ngrid,
            nao,
            phi.ctypes.data_as(_C_DBL_P),
            wts.ctypes.data_as(_C_DBL_P),
            out.ctypes.data_as(_C_DBL_P),
        )
        assert rc == 0
        assert float(np.max(np.abs(out - v_ref))) < 1e-13
        v_runs[nr] = out
    assert float(np.max(np.abs(v_runs[2] - v_runs[1]))) < 1e-13
    assert float(np.max(np.abs(v_runs[4] - v_runs[1]))) < 1e-13

    # Mode 1: DF-K exchange contraction K_{mu,nu} = sum_P sum_k B_{P,mu,k} B_{P,nu,k}
    naux = 29
    bten = np.ascontiguousarray(
        rng.standard_normal((naux, nao, nao)) * 0.1, dtype=np.float64
    )
    k_ref = np.einsum("pmk,pnk->mn", bten, bten)
    k_runs = {}
    for nr in (1, 2, 4):
        out = np.zeros((nao, nao), dtype=np.float64)
        rc = lib.gdft_comm_sharded_kernel(
            nr,
            1,
            naux,
            nao,
            bten.ctypes.data_as(_C_DBL_P),
            ctypes.cast(0, _C_DBL_P),
            out.ctypes.data_as(_C_DBL_P),
        )
        assert rc == 0
        assert np.allclose(out, k_ref, rtol=1e-13, atol=1e-13)
        k_runs[nr] = out
    assert float(np.max(np.abs(k_runs[2] - k_runs[1]))) < 1e-13
    assert float(np.max(np.abs(k_runs[4] - k_runs[1]))) < 1e-13

    # Mode 2: MP2 correlation energy sharded over occupied pairs
    nocc, nvir = 5, 7
    ov = nocc * nvir
    eri = np.ascontiguousarray(rng.standard_normal((ov, ov)) * 0.1, dtype=np.float64)
    eps = np.ascontiguousarray(
        np.concatenate([np.linspace(-2.0, -0.4, nocc), np.linspace(0.3, 1.8, nvir)]),
        dtype=np.float64,
    )
    eri4 = eri.reshape(nocc, nvir, nocc, nvir)
    denom = (
        eps[:nocc, None, None, None]
        + eps[None, None, :nocc, None]
        - eps[None, nocc:, None, None]
        - eps[None, None, None, nocc:]
    )
    e_ref = float(np.sum(eri4 * (2.0 * eri4 - eri4.transpose(0, 3, 2, 1)) / denom))
    e_runs = {}
    for nr in (1, 2, 4):
        out = np.zeros(1, dtype=np.float64)
        rc = lib.gdft_comm_sharded_kernel(
            nr,
            2,
            nocc,
            nvir,
            eri.ctypes.data_as(_C_DBL_P),
            eps.ctypes.data_as(_C_DBL_P),
            out.ctypes.data_as(_C_DBL_P),
        )
        assert rc == 0
        assert abs(float(out[0]) - e_ref) < 1e-13
        e_runs[nr] = float(out[0])
    assert abs(e_runs[2] - e_runs[1]) < 1e-13
    assert abs(e_runs[4] - e_runs[1]) < 1e-13
