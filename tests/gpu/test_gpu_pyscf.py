"""PySCF oracle parity tests for libgdft GPU backend (DF-J, DF-K, DF-MP2, XC LDA/GGA)."""

from __future__ import annotations

import ctypes
import pathlib as P
import sys

import numpy as np
import pytest

ROOT = P.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ffi" / "python"))

from gdft import _ffi

pyscf = pytest.importorskip("pyscf")
from pyscf import df, dft, gto, mp, scf


def _load_lib():
    if _ffi.LIB_GDFT is not None:
        return _ffi.LIB_GDFT
    pytest.skip("libgdft shared library not built")


def _gpu_buf_from_f32(lib, dev, arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    buf = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    assert lib.gdft_gpu_alloc(dev, arr.nbytes, ctypes.byref(buf)) == 0
    assert (
        lib.gdft_gpu_upload(dev, buf, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes)
        == 0
    )
    return buf


def _gpu_download_f32(lib, dev, buf, shape):
    out = np.empty(shape, dtype=np.float32)
    assert (
        lib.gdft_gpu_download(dev, out.ctypes.data_as(ctypes.c_void_p), buf, out.nbytes)
        == 0
    )
    return out


def _build_df_3c_full(mol, auxbasis="cc-pVDZ-jkfit"):
    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    j2c = auxmol.intor("int2c2e")
    low = np.linalg.cholesky(j2c)
    int3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")  # (n, n, naux)
    n = mol.nao
    naux = auxmol.nao
    # Solve L * B = int3c^T -> B has shape (naux, n, n)
    rhs = int3c.reshape(n * n, naux).T
    b_full = np.linalg.solve(low, rhs).reshape(naux, n, n)
    return b_full, auxmol


@pytest.mark.parametrize(
    "name,atom,basis",
    [
        ("H2O", "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "cc-pVDZ"),
        (
            "benzene",
            "; ".join(
                [
                    f"C {1.395 * np.cos(k * np.pi / 3):.6f} {1.395 * np.sin(k * np.pi / 3):.6f} 0.0"
                    for k in range(6)
                ]
                + [
                    f"H {2.482 * np.cos(k * np.pi / 3):.6f} {2.482 * np.sin(k * np.pi / 3):.6f} 0.0"
                    for k in range(6)
                ]
            ),
            "cc-pVDZ",
        ),
    ],
)
def test_gpu_df_jk_mp2_xc_vs_pyscf(name, atom, basis):
    lib = _load_lib()
    dev = ctypes.POINTER(_ffi.gdft_gpu_dev)()
    assert lib.gdft_gpu_init(0, 0, ctypes.byref(dev)) == 0
    try:
        mol = gto.M(atom=atom, basis=basis, verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="cc-pVDZ-jkfit")
        mf.kernel()
        dm = mf.make_rdm1()
        n = mol.nao
        nocc = mol.nelectron // 2
        nvirt = n - nocc
        c_occ = mf.mo_coeff[:, :nocc]
        c_virt = mf.mo_coeff[:, nocc:]

        b_full, _ = _build_df_3c_full(mol, "cc-pVDZ-jkfit")
        naux = b_full.shape[0]

        # 1. DF-J and DF-K vs PySCF density_fit get_jk
        j_ref, k_ref = mf.get_jk(mol, dm)
        gb = _gpu_buf_from_f32(lib, dev, b_full)
        gd = _gpu_buf_from_f32(lib, dev, dm)
        gc = _gpu_buf_from_f32(lib, dev, c_occ)
        gj = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        gk = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        assert lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gj)) == 0
        assert lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gk)) == 0
        assert lib.gdft_gpu_df_j_f(dev, naux, n, gb, gd, gj, None) == 0
        assert lib.gdft_gpu_df_k_f(dev, naux, n, nocc, gb, gc, gk, None) == 0
        j_gpu = _gpu_download_f32(lib, dev, gj, (n, n))
        k_gpu = _gpu_download_f32(lib, dev, gk, (n, n))
        # Note: RHF D = 2 * C_occ * C_occ^T, so K_pyscf = 2 * sum_{P,i} W_{P,i} W_{P,i}^T
        k_gpu_rhf = 2.0 * k_gpu
        ej_ref = 0.5 * float(np.sum(dm * j_ref))
        ej_gpu = 0.5 * float(np.sum(dm * j_gpu))
        ek_ref = -0.25 * float(np.sum(dm * k_ref))
        ek_gpu = -0.25 * float(np.sum(dm * k_gpu_rhf))
        assert abs(ej_gpu - ej_ref) / (abs(ej_ref) + 1.0) < 5e-6, (
            f"{name} DF-J energy diff: {abs(ej_gpu - ej_ref)}"
        )
        assert abs(ek_gpu - ek_ref) / (abs(ek_ref) + 1.0) < 5e-6, (
            f"{name} DF-K energy diff: {abs(ek_gpu - ek_ref)}"
        )
        assert np.allclose(j_gpu, j_ref, rtol=1e-5, atol=5e-5)
        assert np.allclose(k_gpu_rhf, k_ref, rtol=1e-5, atol=5e-5)

        # 2. DF-MP2 vs PySCF DFMP2 (using same JKFIT auxbasis)
        b_ri, _ = _build_df_3c_full(mol, "cc-pVDZ-ri")
        naux_ri = b_ri.shape[0]
        b_ov = np.einsum("pmn,mi,na->ipa", b_ri, c_occ, c_virt, optimize=True)
        mp2 = mp.MP2(mf).density_fit(auxbasis="cc-pVDZ-ri").run()
        gbov = _gpu_buf_from_f32(lib, dev, b_ov)
        geo = _gpu_buf_from_f32(lib, dev, mf.mo_energy[:nocc])
        gev = _gpu_buf_from_f32(lib, dev, mf.mo_energy[nocc:])
        e_os = ctypes.c_double()
        e_ss = ctypes.c_double()
        assert (
            lib.gdft_gpu_mp2_e2_f(
                dev,
                naux_ri,
                nocc,
                nvirt,
                gbov,
                geo,
                gev,
                None,
                ctypes.byref(e_os),
                ctypes.byref(e_ss),
            )
            == 0
        )
        e_mp2_gpu = e_os.value + e_ss.value
        assert abs(e_mp2_gpu - mp2.e_corr) < 2e-5, (
            f"{name} MP2 diff: {abs(e_mp2_gpu - mp2.e_corr)}"
        )

        # 3. XC GGA rho, grad_rho, and Vxc vs PySCF NumInt (PBE)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 1
        grids.build()
        ni = dft.numint.NumInt()
        ao = ni.eval_ao(mol, grids.coords, deriv=1)  # (4, np, n)
        np_pts = grids.coords.shape[0]
        phi = np.ascontiguousarray(ao[0].T, dtype=np.float32)
        dx = np.ascontiguousarray(ao[1].T, dtype=np.float32)
        dy = np.ascontiguousarray(ao[2].T, dtype=np.float32)
        dz = np.ascontiguousarray(ao[3].T, dtype=np.float32)
        rho_ref = ni.eval_rho(mol, ao, dm, xctype="GGA")  # (4, np)
        _exc, vxc_pt = ni.eval_xc("PBE", rho_ref, spin=0)[:2]
        vrho, vsigma = vxc_pt[0], vxc_pt[1]
        w_rho = np.ascontiguousarray(grids.weights * vrho, dtype=np.float32)
        w_gx = np.ascontiguousarray(
            2.0 * grids.weights * vsigma * rho_ref[1], dtype=np.float32
        )
        w_gy = np.ascontiguousarray(
            2.0 * grids.weights * vsigma * rho_ref[2], dtype=np.float32
        )
        w_gz = np.ascontiguousarray(
            2.0 * grids.weights * vsigma * rho_ref[3], dtype=np.float32
        )
        _, _, vxc_ref = ni.nr_rks(mol, grids, "PBE", dm)

        gphi = _gpu_buf_from_f32(lib, dev, phi)
        gdx = _gpu_buf_from_f32(lib, dev, dx)
        gdy = _gpu_buf_from_f32(lib, dev, dy)
        gdz = _gpu_buf_from_f32(lib, dev, dz)
        gwr = _gpu_buf_from_f32(lib, dev, w_rho)
        gwx = _gpu_buf_from_f32(lib, dev, w_gx)
        gwy = _gpu_buf_from_f32(lib, dev, w_gy)
        gwz = _gpu_buf_from_f32(lib, dev, w_gz)
        grho = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        ggrad = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        gvxc = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        assert lib.gdft_gpu_alloc(dev, np_pts * 4, ctypes.byref(grho)) == 0
        assert lib.gdft_gpu_alloc(dev, 3 * np_pts * 4, ctypes.byref(ggrad)) == 0
        assert lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gvxc)) == 0
        assert (
            lib.gdft_gpu_xc_rho_f(
                dev, n, np_pts, 1, gphi, gdx, gdy, gdz, gd, grho, ggrad, None
            )
            == 0
        )
        assert (
            lib.gdft_gpu_xc_vxc_f(
                dev, n, np_pts, 1, gphi, gdx, gdy, gdz, gwr, gwx, gwy, gwz, gvxc, None
            )
            == 0
        )
        rho_gpu = _gpu_download_f32(lib, dev, grho, (np_pts,))
        grad_gpu = _gpu_download_f32(lib, dev, ggrad, (3, np_pts))
        vxc_gpu = _gpu_download_f32(lib, dev, gvxc, (n, n))
        assert np.allclose(rho_gpu, rho_ref[0], rtol=1e-5, atol=5e-5)
        assert np.allclose(grad_gpu, rho_ref[1:4], rtol=2e-5, atol=2e-4)
        assert np.allclose(vxc_gpu, vxc_ref, rtol=1e-5, atol=5e-5)

        for b in (
            gb,
            gd,
            gc,
            gj,
            gk,
            gbov,
            geo,
            gev,
            gphi,
            gdx,
            gdy,
            gdz,
            gwr,
            gwx,
            gwy,
            gwz,
            grho,
            ggrad,
            gvxc,
        ):
            lib.gdft_gpu_free(dev, b)
    finally:
        lib.gdft_gpu_shutdown(dev)
