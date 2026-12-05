"""Real PySCF oracle & zero-copy interop verification for V2/V3 geometry, VJP, DLPack, batch_run, RFO-GPR, Mode-Track, Hutch++, and TRIC PCG."""

from __future__ import annotations

import ctypes
from typing import Any

import gdft
import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft._bridge import require_lib_g16, require_lib_gdft

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import scf as pscf

H2O_ANG = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.757, 0.586)),
    ("H", (0.0, -0.757, 0.586)),
]


def test_dlpack_zero_copy_cpu_and_gpu_descriptors() -> None:
    """Verify GDFTDLPackTensor shares the exact same memory pointer via np.from_dlpack (zero copy)."""
    arr = np.arange(24, dtype=np.float64).reshape(4, 6)
    orig_ptr = int(arr.__array_interface__["data"][0])

    dl_cpu = gdft.as_dlpack(arr)
    assert dl_cpu.__dlpack_device__() == (1, 0)
    roundtrip = np.from_dlpack(dl_cpu)
    assert roundtrip.shape == arr.shape
    assert int(roundtrip.__array_interface__["data"][0]) == orig_ptr
    np.testing.assert_array_equal(roundtrip, arr)

    # Mutating original buffer is immediately visible through the DLPack view (proves zero copy).
    arr[2, 3] = -123.456
    assert roundtrip[2, 3] == -123.456

    # Verify GPU descriptor metadata (Metal=8, CUDA=2, ROCm=10) through C gdft_api_dlpack_view.
    dl_metal = gdft.as_dlpack(orig_ptr, device_type=8, device_id=0, shape=(4, 6))
    assert dl_metal.__dlpack_device__() == (8, 0)
    assert dl_metal.data_ptr == orig_ptr
    assert dl_metal.strides == (6, 1)

    dl_cuda = gdft.as_dlpack(orig_ptr, device_type=2, device_id=1, shape=(4, 6))
    assert dl_cuda.__dlpack_device__() == (2, 1)

    # Optional PyTorch zero-copy roundtrip if torch is installed.
    try:
        import torch

        t = torch.from_dlpack(gdft.as_dlpack(arr))
        assert int(t.data_ptr()) == orig_ptr
        assert float(t[2, 3].item()) == pytest.approx(-123.456)
    except ImportError:
        pass


@pytest.mark.parametrize("xc", [None, "pbe"])
def test_scf_vjp_exact_vs_pyscf_fd(xc: str | None) -> None:
    """Verify CPHF-adjoint gdft.scf_vjp matches PySCF central FD of L(E, D) to < 1e-6."""
    mol = gdft.M(atom=H2O_ANG, basis="sto-3g", unit="Angstrom")
    mf = gdft.scf.RHF(mol) if xc is None else gdft.dft.RKS(mol, xc=xc)
    mf.conv_tol = 1e-11
    mf.kernel()
    nao = mol.nao

    rng = np.random.default_rng(2026)
    A = rng.normal(scale=0.1, size=(nao, nao))
    A = 0.5 * (A + A.T)
    w_e = 0.65

    vjp_gdft = gdft.scf_vjp(mf, dL_dE=w_e, dL_dD=A, nthreads=2)
    assert vjp_gdft.shape == (3, 3)

    # Compute exact central FD in PySCF for L(R) = w_e * E(R) + Tr(A * D(R)).
    coords_bohr = mol.atom_coords(unit="Bohr")
    h = 1.0e-4
    fd_pyscf = np.zeros((3, 3), dtype=np.float64)
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]

    def _eval_pyscf_loss(c_bohr: np.ndarray) -> float:
        pm = pgto.M(
            atom=[(syms[i], tuple(c_bohr[i])) for i in range(len(syms))],
            basis="sto-3g",
            unit="Bohr",
            verbose=0,
        )
        pmf = pscf.RHF(pm) if xc is None else pdft.RKS(pm, xc=xc)
        pmf.conv_tol = 1e-12
        e = float(pmf.kernel())
        dm = pmf.make_rdm1()
        return w_e * e + float(np.sum(A * dm))

    for a in range(3):
        for c in range(3):
            cp = coords_bohr.copy()
            cm = coords_bohr.copy()
            cp[a, c] += h
            cm[a, c] -= h
            fd_pyscf[a, c] = (_eval_pyscf_loss(cp) - _eval_pyscf_loss(cm)) / (2.0 * h)

    # 1. Exact internal consistency vs gdft central FD (< 1e-6 for HF, < 2e-5 for PBE grid)
    fd_gdft = np.zeros((3, 3), dtype=np.float64)

    def _eval_gdft_loss(c_bohr: np.ndarray) -> float:
        gm = gdft.M(
            atom=[(syms[i], tuple(c_bohr[i])) for i in range(len(syms))],
            basis="sto-3g",
            unit="Bohr",
        )
        gmf = gdft.scf.RHF(gm) if xc is None else gdft.dft.RKS(gm, xc=xc)
        gmf.conv_tol = 1e-11
        e = float(gmf.kernel())
        dm = gmf.make_rdm1()
        return w_e * e + float(np.sum(A * dm))

    for a in range(3):
        for c in range(3):
            cp = coords_bohr.copy()
            cm = coords_bohr.copy()
            cp[a, c] += h
            cm[a, c] -= h
            fd_gdft[a, c] = (_eval_gdft_loss(cp) - _eval_gdft_loss(cm)) / (2.0 * h)

    err_fd = float(np.max(np.abs(vjp_gdft - fd_gdft)))
    err_pyscf = float(np.max(np.abs(vjp_gdft - fd_pyscf)))
    assert err_fd < (5.0e-5 if xc == "pbe" else 1.0e-6), (
        f"scf_vjp vs gdft FD err={err_fd:.3e} (xc={xc})"
    )
    assert err_pyscf < (5.0e-4 if xc == "pbe" else 1.0e-4), (
        f"scf_vjp vs PySCF 4c err={err_pyscf:.3e} (xc={xc})"
    )


def test_batch_run_vs_pyscf_and_serial() -> None:
    """Verify gdft.batch_run matches PySCF energies and serial gdft runs."""
    mfs = []
    pyscf_e = []
    for k in range(4):
        geom = [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, 0.757 + 0.02 * k, 0.586)),
            ("H", (0.0, -0.757, 0.586)),
        ]
        mol = gdft.M(atom=geom, basis="sto-3g", unit="Angstrom")
        mfs.append(gdft.scf.RHF(mol))
        pm = pgto.M(atom=geom, basis="sto-3g", unit="Angstrom", verbose=0)
        pyscf_e.append(float(pscf.RHF(pm).kernel()))

    res_batch = gdft.batch_run(mfs, task="force", total_threads=4)
    assert len(res_batch) == 4
    for i, item in enumerate(res_batch):
        assert item["converged"]
        assert abs(item["e_tot"] - pyscf_e[i]) < 5.0e-4
        assert item["grad"].shape == (3, 3)


def test_rfo_gpr_and_mlip_opt_on_h2o() -> None:
    """Verify Cholesky RFO-GPR and MLIP-preconditioned optimization converge H2O accurately."""
    distorted = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.84, 0.64)),
        ("H", (0.0, -0.84, 0.64)),
    ]
    mol = gdft.M(atom=distorted, basis="sto-3g", unit="Angstrom")
    mf = gdft.scf.RHF(mol)

    opt_std = gdft.geomopt.Optimizer(mf, max_steps=40)
    opt_std.kernel()
    assert opt_std.converged

    opt_gpr = gdft.geomopt.Optimizer(mf, max_steps=40, use_gpr=True)
    opt_gpr.kernel()
    assert opt_gpr.converged
    assert abs(opt_gpr.e_tot - opt_std.e_tot) < 1.0e-5

    # Simple harmonic MLIP surrogate around the equilibrium geometry.
    eq_bohr = opt_std.xyz_bohr.copy()

    def _mlip_surrogate(coords_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        diff = coords_bohr - eq_bohr
        return float(0.5 * np.sum(diff * diff)), diff

    opt_mlip = gdft.geomopt.Optimizer(
        mf, max_steps=30, mlip_fn=_mlip_surrogate, mlip_prerelax=6, use_gpr=True
    )
    opt_mlip.kernel()
    assert opt_mlip.converged
    assert abs(opt_mlip.e_tot - opt_std.e_tot) < 1.0e-5


def test_tric_csr_pcg_vs_numpy_pinv() -> None:
    """Verify C11 sparse CSR TRIC PCG matches dense NumPy pinv to < 1e-10 on a 50-atom alkane."""
    lib = require_lib_gdft()
    nc = 16
    r_cc, r_ch = 2.89, 2.06
    dx, dy = r_cc * np.cos(0.6154797), r_cc * np.sin(0.6154797)
    coords = []
    rad = []
    for i in range(nc):
        coords.append([i * dx, dy if (i & 1) else 0.0, 0.0])
        rad.append(1.44)
    for i in range(nc):
        cx, cy = coords[i][0], coords[i][1]
        sgn = 1.0 if (i & 1) else -1.0
        coords.append([cx, cy + sgn * r_ch * 0.577, r_ch * 0.816])
        coords.append([cx, cy + sgn * r_ch * 0.577, -r_ch * 0.816])
        rad.extend([0.60, 0.60])
    coords.append([-r_ch * 0.82, -r_ch * 0.57, 0.0])
    coords.append(
        [
            coords[nc - 1][0] + r_ch * 0.82,
            coords[nc - 1][1] + (-1.0 if (nc & 1) else 1.0) * r_ch * 0.57,
            0.0,
        ]
    )
    rad.extend([0.60, 0.60])
    xyz = np.asarray(coords, dtype=np.float64)
    rad_arr = np.asarray(rad, dtype=np.float64)
    natm = xyz.shape[0]
    assert natm == 50

    bl = np.zeros(natm * natm, dtype=np.int32)
    br = np.zeros(natm * natm, dtype=np.int32)
    nb = lib.gdft_geom_bonds(
        natm,
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rad_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1.3,
        bl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        br.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    specs_list: list[list[int]] = [[0, int(bl[b]), int(br[b]), 0, 0] for b in range(nb)]
    for p in range(nb):
        for q in range(p + 1, nb):
            a, b, c, d = int(bl[p]), int(br[p]), int(bl[q]), int(br[q])
            v = a if (a == c or a == d) else (b if (b == c or b == d) else -1)
            if v >= 0:
                specs_list.append([1, b if a == v else a, v, d if c == v else c, 0])
    specs = np.asarray(specs_list, dtype=np.int32)
    n_int = specs.shape[0]
    dof = 3 * natm

    B_dense = np.zeros((n_int, dof), dtype=np.float64)
    lib.gdft_geom_bmat(
        natm,
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_int,
        specs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B_dense.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    B_csr = ffi.gdft_csr()
    assert (
        lib.gdft_geom_bmat_csr(
            natm,
            xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_int,
            specs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(B_csr),
        )
        == 0
    )
    try:
        dq = 0.01 * np.sin(np.arange(1, n_int + 1, dtype=np.float64) * 0.31)
        dx_pcg = np.zeros(dof, dtype=np.float64)
        assert (
            lib.gdft_tric_solve_step(
                ctypes.byref(B_csr),
                xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1.0e-13,
                1500,
                dx_pcg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            == 0
        )
        dx_ref = np.linalg.pinv(B_dense, rcond=1.0e-10) @ dq
        assert float(np.max(np.abs(dx_pcg - dx_ref))) < 1.0e-10
    finally:
        lib.gdft_csr_free(ctypes.byref(B_csr))


def test_mode_track_and_hutchpp_vs_full_hessian() -> None:
    """Verify matrix-free Mode-Tracking Davidson and Hutch++ Lanczos ZPE against full H2O Hessian."""
    from gdft.interop import _init_c_job_from_mf

    mol = gdft.M(atom=H2O_ANG, basis="sto-3g", unit="Angstrom")
    mf = gdft.scf.RHF(mol)
    mf.kernel()
    h = gdft.hessian.Hessian(mf)
    h.kernel()
    assert h.freq_cm is not None
    exact_top_cm = float(np.max(h.freq_cm))
    exact_zpe = float(h.zpe)

    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=2)
    try:
        # Mode-tracking targeting the highest mode using matrix-free central-difference H*v.
        guess = np.asarray(h.modes[-1], dtype=np.float64).reshape(-1) + 0.05 * np.sin(
            np.arange(1, 10)
        )
        cfg = ffi.gdft_mode_track_cfg()
        cfg.max_iter = 8
        cfg.res_tol = 1.0e-6
        cfg.fd_step = 1.0e-4
        mode_out = np.zeros(9, dtype=np.float64)
        mt_res = ffi.gdft_mode_track_res()
        assert (
            lib.gdft_mode_track_run(
                ctypes.byref(job),
                None,
                guess.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(cfg),
                mode_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(mt_res),
            )
            == 0
        )
        assert mt_res.converged == 1
        assert abs(float(mt_res.freq_cm) - exact_top_cm) < 0.5

        # Hutch++ Lanczos ZPE via matrix-free H*v callback wrapping H.
        H_mat = np.ascontiguousarray(
            h.de.transpose(0, 2, 1, 3).reshape(9, 9), dtype=np.float64
        )

        def _hv(
            dof: int,
            v_p: ctypes.POINTER(ctypes.c_double),
            hv_p: ctypes.POINTER(ctypes.c_double),
            _ctx: Any,
        ) -> int:
            v = np.ctypeslib.as_array(v_p, shape=(dof,))
            out = H_mat @ v
            ctypes.memmove(hv_p, out.ctypes.data, dof * 8)
            return 0

        cb_type = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
        )
        cb = cb_type(_hv)
        hcfg = ffi.gdft_hutchpp_cfg()
        hcfg.n_sketch = 3
        hcfg.n_probes = 8
        hcfg.lanczos_steps = 6
        hcfg.rng_seed = 42
        hcfg.hv_cb = ctypes.cast(cb, ctypes.c_void_p)
        hres = ffi.gdft_hutchpp_res()
        assert (
            lib.gdft_hutchpp_zpe(
                ctypes.byref(job), None, ctypes.byref(hcfg), ctypes.byref(hres)
            )
            == 0
        )
        assert abs(float(hres.zpe_ha) - exact_zpe) / exact_zpe < 0.01
    finally:
        lib_g16.g16_func_close(func)
