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
from pyscf import df, dft, gto, mp, scf, tdscf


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


@pytest.mark.parametrize(
    "name,atom,basis,jk_aux,ri_aux",
    [
        (
            "H2O",
            "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
            "cc-pVDZ",
            "cc-pVDZ-jkfit",
            "cc-pVDZ-ri",
        ),
        (
            "benzene",
            (
                "C 1.39 0 0; C 0.695 1.2038 0; C -0.695 1.2038 0; "
                "C -1.39 0 0; C -0.695 -1.2038 0; C 0.695 -1.2038 0; "
                "H 2.47 0 0; H 1.235 2.1391 0; H -1.235 2.1391 0; "
                "H -2.47 0 0; H -1.235 -2.1391 0; H 1.235 -2.1391 0"
            ),
            "sto-3g",
            "cc-pVDZ-jkfit",
            "cc-pVDZ-ri",
        ),
        (
            "anthracene",
            (
                "C 0.0000 1.4041 0; C 0.0000 -1.4041 0; "
                "C 1.2244 0.7153 0; C 1.2244 -0.7153 0; "
                "C -1.2244 0.7153 0; C -1.2244 -0.7153 0; "
                "C 2.4785 1.4024 0; C 2.4785 -1.4024 0; "
                "C -2.4785 1.4024 0; C -2.4785 -1.4024 0; "
                "C 3.6584 0.7128 0; C 3.6584 -0.7128 0; "
                "C -3.6584 0.7128 0; C -3.6584 -0.7128 0; "
                "H 0.0000 2.4900 0; H 0.0000 -2.4900 0; "
                "H 2.4762 2.4876 0; H 2.4762 -2.4876 0; "
                "H -2.4762 2.4876 0; H -2.4762 -2.4876 0; "
                "H 4.6054 1.2423 0; H 4.6054 -1.2423 0; "
                "H -4.6054 1.2423 0; H -4.6054 -1.2423 0"
            ),
            "sto-3g",
            "cc-pVDZ-jkfit",
            "cc-pVDZ-ri",
        ),
    ],
)
def test_gpu_dbb8623_subsystems_vs_pyscf(name, atom, basis, jk_aux, ri_aux):
    """Verify dual jkfit/rifit MP2, MP2-PDM, batched DF-tK, TD-DFT, and CPHF against PySCF."""
    lib = _load_lib()
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=jk_aux).run()
    nao = mol.nao_nr()
    mo_c = np.asarray(mf.mo_coeff, dtype=np.float32)
    mo_e = np.asarray(mf.mo_energy, dtype=np.float32)
    nocc = int(np.sum(mf.mo_occ > 0))
    nvirt = nao - nocc
    c_occ = np.ascontiguousarray(mo_c[:, :nocc], dtype=np.float32)
    c_virt = np.ascontiguousarray(mo_c[:, nocc:], dtype=np.float32)
    eps_occ = np.ascontiguousarray(mo_e[:nocc], dtype=np.float32)
    eps_virt = np.ascontiguousarray(mo_e[nocc:], dtype=np.float32)

    b_jk, _ = _build_df_3c_full(mol, auxbasis=jk_aux)
    b_ri, _ = _build_df_3c_full(mol, auxbasis=ri_aux)
    naux_jk = b_jk.shape[0]
    naux_ri = b_ri.shape[0]

    dev = ctypes.POINTER(_ffi.gdft_gpu_dev)()
    assert lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_AUTO, 0, ctypes.byref(dev)) == 0
    try:
        # 1. Dual rifit MP2 E2 + MP2 1-PDM (P_oo, P_vv) and 3-index Gamma
        b_ov_ri = np.einsum(
            "pmn,mi,na->ipa", b_ri, c_occ, c_virt, optimize=True
        ).astype(np.float32)
        gbov = _gpu_buf_from_f32(lib, dev, b_ov_ri)
        geo = _gpu_buf_from_f32(lib, dev, eps_occ)
        gev = _gpu_buf_from_f32(lib, dev, eps_virt)
        eos, ess = ctypes.c_double(), ctypes.c_double()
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
                ctypes.byref(eos),
                ctypes.byref(ess),
            )
            == 0
        )
        e_mp2_gpu = float(eos.value + ess.value)
        pt = mp.MP2(mf).density_fit(auxbasis=ri_aux)
        e_mp2_ref, _ = pt.kernel()
        assert abs(e_mp2_gpu - e_mp2_ref) < 2e-4, (
            f"{name} RI-MP2: gpu={e_mp2_gpu} ref={e_mp2_ref}"
        )

        gpoo = _gpu_buf_from_f32(lib, dev, np.zeros((nocc, nocc), dtype=np.float32))
        gpvv = _gpu_buf_from_f32(lib, dev, np.zeros((nvirt, nvirt), dtype=np.float32))
        ggam = _gpu_buf_from_f32(
            lib, dev, np.zeros((nocc, naux_ri, nvirt), dtype=np.float32)
        )
        assert (
            lib.gdft_gpu_mp2_pdm_f(
                dev, naux_ri, nocc, nvirt, gbov, geo, gev, gpoo, gpvv, ggam, None
            )
            == 0
        )
        poo = _gpu_download_f32(lib, dev, gpoo, (nocc, nocc))
        pvv = _gpu_download_f32(lib, dev, gpvv, (nvirt, nvirt))
        # Trace neutrality of MP2 unrelaxed 1-PDM: Tr(P_oo) + Tr(P_vv) == 0
        assert abs(float(np.trace(poo) + np.trace(pvv))) < 1e-4

        # 2. Batched DF-tK (cnt=4) vs exact contraction
        rng = np.random.default_rng(7)
        cnt = 4
        r_vecs = rng.standard_normal((cnt, nao, nocc)).astype(np.float32) * 0.2
        gbjk = _gpu_buf_from_f32(lib, dev, b_jk)
        gco = _gpu_buf_from_f32(lib, dev, c_occ)
        gcv = _gpu_buf_from_f32(lib, dev, c_virt)
        gr = _gpu_buf_from_f32(lib, dev, r_vecs)
        gtk = _gpu_buf_from_f32(lib, dev, np.zeros((cnt, nao, nao), dtype=np.float32))
        assert (
            lib.gdft_gpu_df_tk_f(dev, naux_jk, nao, nocc, cnt, gbjk, gco, gr, gtk, None)
            == 0
        )
        tk_gpu = _gpu_download_f32(lib, dev, gtk, (cnt, nao, nao))
        wl = np.einsum("pmn,ni->pmi", b_jk, c_occ, optimize=True)
        for c_idx in range(cnt):
            wr = np.einsum("pmn,ni->pmi", b_jk, r_vecs[c_idx], optimize=True)
            tk_ref = np.einsum("pmi,pni->mn", wl, wr, optimize=True)
            assert np.max(np.abs(tk_gpu[c_idx] - tk_ref)) < 1e-3

        # 3. GPU TD-DFT td_apply (TDA A, RPA A+B, RPA A-B) vs PySCF tdscf.rhf.get_ab
        a_ref, b_ref = tdscf.rhf.get_ab(mf)
        a_mat = a_ref.reshape(nocc * nvirt, nocc * nvirt)
        b_mat = b_ref.reshape(nocc * nvirt, nocc * nvirt)
        dim = nocc * nvirt
        x_trial = rng.standard_normal((2, dim)).astype(np.float32) * 0.1
        gx = _gpu_buf_from_f32(lib, dev, x_trial)
        gtda = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        grpa_p = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        grpa_m = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        assert (
            lib.gdft_gpu_td_apply_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                2,
                1.0,
                0,
                0,
                gbjk,
                gco,
                gcv,
                geo,
                gev,
                gx,
                gtda,
                None,
                None,
            )
            == 0
        )
        assert (
            lib.gdft_gpu_td_apply_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                2,
                1.0,
                0,
                1,
                gbjk,
                gco,
                gcv,
                geo,
                gev,
                gx,
                grpa_p,
                grpa_m,
                None,
            )
            == 0
        )
        tda_gpu = _gpu_download_f32(lib, dev, gtda, (2, dim))
        apb_gpu = _gpu_download_f32(lib, dev, grpa_p, (2, dim))
        amb_gpu = _gpu_download_f32(lib, dev, grpa_m, (2, dim))
        for vec_i in range(2):
            xv = x_trial[vec_i]
            assert np.max(np.abs(tda_gpu[vec_i] - a_mat @ xv)) < 1e-3, (
                f"{name} TDA A mismatch"
            )
            assert np.max(np.abs(apb_gpu[vec_i] - (a_mat + b_mat) @ xv)) < 1e-3, (
                f"{name} RPA A+B mismatch"
            )
            assert np.max(np.abs(amb_gpu[vec_i] - (a_mat - b_mat) @ xv)) < 1e-3, (
                f"{name} RPA A-B mismatch"
            )
        for buf in (gx, gtda, grpa_p, grpa_m):
            lib.gdft_gpu_free(dev, buf)

        # 4. GPU CPHF solver self-consistent residual check
        rhs = rng.standard_normal((2, dim)).astype(np.float32) * 0.1
        grhs = _gpu_buf_from_f32(lib, dev, rhs)
        gsol = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        gapb = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        gamb = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        iters = ctypes.c_int()
        max_rel = ctypes.c_float()
        assert (
            lib.gdft_gpu_cphf_solve_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                2,
                1.0,
                gbjk,
                gco,
                gcv,
                geo,
                gev,
                grhs,
                1e-4,
                32,
                gsol,
                ctypes.byref(iters),
                ctypes.byref(max_rel),
            )
            == 0
        )
        assert iters.value >= 1 and max_rel.value < 5e-4
        assert (
            lib.gdft_gpu_td_apply_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                2,
                1.0,
                0,
                1,
                gbjk,
                gco,
                gcv,
                geo,
                gev,
                gsol,
                gapb,
                gamb,
                None,
            )
            == 0
        )
        ax = _gpu_download_f32(lib, dev, gapb, (2, dim))
        assert np.max(np.abs(ax - rhs)) < 1e-3

        for buf in (
            gbov,
            geo,
            gev,
            gpoo,
            gpvv,
            ggam,
            gbjk,
            gco,
            gcv,
            gr,
            gtk,
            grhs,
            gsol,
            gapb,
            gamb,
        ):
            lib.gdft_gpu_free(dev, buf)
    finally:
        lib.gdft_gpu_shutdown(dev)


@pytest.mark.parametrize(
    "backend_id", [_ffi.GDFT_GPU_BACKEND_AUTO, _ffi.GDFT_GPU_BACKEND_NONE]
)
def test_gpu_mo_hybrid_and_sym_mp2_pdm_vs_pyscf(backend_id):
    """Exact PySCF parity for MO-hybrid TD-DFT/CPHF (TDA A, RPA A+B, RPA A-B, triplet) and symmetric MP2-PDM."""
    lib = _load_lib()
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="cc-pVDZ",
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis="cc-pVDZ-jkfit").run()
    nao = mol.nao_nr()
    mo_c = np.asarray(mf.mo_coeff, dtype=np.float32)
    mo_e = np.asarray(mf.mo_energy, dtype=np.float32)
    nocc = int(np.sum(mf.mo_occ > 0))
    nvirt = nao - nocc
    dim = nocc * nvirt
    c_occ = np.ascontiguousarray(mo_c[:, :nocc], dtype=np.float32)
    c_virt = np.ascontiguousarray(mo_c[:, nocc:], dtype=np.float32)
    eps_occ = np.ascontiguousarray(mo_e[:nocc], dtype=np.float32)
    eps_virt = np.ascontiguousarray(mo_e[nocc:], dtype=np.float32)
    b_jk, _ = _build_df_3c_full(mol, auxbasis="cc-pVDZ-jkfit")
    b_ri, _ = _build_df_3c_full(mol, auxbasis="cc-pVDZ-ri")
    naux_jk, naux_ri = b_jk.shape[0], b_ri.shape[0]

    dev = ctypes.POINTER(_ffi.gdft_gpu_dev)()
    assert lib.gdft_gpu_init(backend_id, 0, ctypes.byref(dev)) == 0
    try:
        # 1. Exact MP2-PDM (P_oo, P_vv, Gamma) vs reference RI-MP2 equations
        b_ov_ri = np.einsum(
            "pmn,mi,na->ipa", b_ri, c_occ, c_virt, optimize=True
        ).astype(np.float32)
        gbov_ri = _gpu_buf_from_f32(lib, dev, b_ov_ri)
        geo = _gpu_buf_from_f32(lib, dev, eps_occ)
        gev = _gpu_buf_from_f32(lib, dev, eps_virt)
        gpoo = _gpu_buf_from_f32(lib, dev, np.zeros((nocc, nocc), dtype=np.float32))
        gpvv = _gpu_buf_from_f32(lib, dev, np.zeros((nvirt, nvirt), dtype=np.float32))
        ggam = _gpu_buf_from_f32(
            lib, dev, np.zeros((nocc, naux_ri, nvirt), dtype=np.float32)
        )
        assert (
            lib.gdft_gpu_mp2_pdm_f(
                dev, naux_ri, nocc, nvirt, gbov_ri, geo, gev, gpoo, gpvv, ggam, None
            )
            == 0
        )
        poo_g = _gpu_download_f32(lib, dev, gpoo, (nocc, nocc))
        pvv_g = _gpu_download_f32(lib, dev, gpvv, (nvirt, nvirt))
        gam_g = _gpu_download_f32(lib, dev, ggam, (nocc, naux_ri, nvirt))

        eri_ovov = np.einsum(
            "ipa,jpb->iajb",
            b_ov_ri.astype(np.float64),
            b_ov_ri.astype(np.float64),
            optimize=True,
        )
        e_denom = (
            eps_occ.astype(np.float64)[:, None, None, None]
            + eps_occ.astype(np.float64)[None, None, :, None]
            - eps_virt.astype(np.float64)[None, :, None, None]
            - eps_virt.astype(np.float64)[None, None, None, :]
        )
        t2 = eri_ovov / e_denom
        tt2 = 2.0 * t2 - np.transpose(t2, (0, 3, 2, 1))
        poo_ref = -2.0 * np.einsum("iajb,kajb->ik", tt2, t2, optimize=True)
        pvv_ref = 2.0 * np.einsum("icja,icjb->ab", tt2, t2, optimize=True)
        gam_ref = np.einsum(
            "jpa,jaib->ipb", b_ov_ri.astype(np.float64), tt2, optimize=True
        )
        assert np.max(np.abs(poo_g - poo_ref)) < 1e-6
        assert np.max(np.abs(pvv_g - pvv_ref)) < 1e-6
        assert np.max(np.abs(gam_g - gam_ref)) < 1e-5

        # 2. Reusable MO-DF build + MO-hybrid TD-DFT apply vs PySCF tdscf.rhf.get_ab
        gbjk = _gpu_buf_from_f32(lib, dev, b_jk)
        gco = _gpu_buf_from_f32(lib, dev, c_occ)
        gcv = _gpu_buf_from_f32(lib, dev, c_virt)
        gboo = _gpu_buf_from_f32(
            lib, dev, np.zeros((naux_jk, nocc, nocc), dtype=np.float32)
        )
        gbov = _gpu_buf_from_f32(
            lib, dev, np.zeros((naux_jk, nocc, nvirt), dtype=np.float32)
        )
        assert (
            lib.gdft_gpu_mo_df_build_f(
                dev, naux_jk, nao, nocc, nvirt, gbjk, gco, gcv, gboo, gbov, None
            )
            == 0
        )

        a_ref, b_ref = tdscf.rhf.get_ab(mf)
        a_mat = a_ref.reshape(dim, dim)
        b_mat = b_ref.reshape(dim, dim)
        rng = np.random.default_rng(19)
        x_trial = rng.standard_normal((3, dim)).astype(np.float32) * 0.1
        gx = _gpu_buf_from_f32(lib, dev, x_trial)
        gtda = _gpu_buf_from_f32(lib, dev, np.zeros((3, dim), dtype=np.float32))
        gapb = _gpu_buf_from_f32(lib, dev, np.zeros((3, dim), dtype=np.float32))
        gamb = _gpu_buf_from_f32(lib, dev, np.zeros((3, dim), dtype=np.float32))
        assert (
            lib.gdft_gpu_td_apply_mo_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                3,
                1.0,
                0,
                0,
                gbjk,
                gboo,
                gbov,
                gcv,
                geo,
                gev,
                gx,
                gtda,
                None,
                None,
            )
            == 0
        )
        assert (
            lib.gdft_gpu_td_apply_mo_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                3,
                1.0,
                0,
                1,
                gbjk,
                gboo,
                gbov,
                gcv,
                geo,
                gev,
                gx,
                gapb,
                gamb,
                None,
            )
            == 0
        )
        tda_g = _gpu_download_f32(lib, dev, gtda, (3, dim))
        apb_g = _gpu_download_f32(lib, dev, gapb, (3, dim))
        amb_g = _gpu_download_f32(lib, dev, gamb, (3, dim))
        b64 = b_jk.astype(np.float64)
        co64, cv64 = c_occ.astype(np.float64), c_virt.astype(np.float64)
        boo64 = np.einsum("pmn,mi,nj->pij", b64, co64, co64, optimize=True)
        bov64 = np.einsum("pmn,mi,na->pia", b64, co64, cv64, optimize=True)
        bvv64 = np.einsum("pmn,ma,nb->pab", b64, cv64, cv64, optimize=True)
        iajb = np.einsum("pia,pjb->iajb", bov64, bov64, optimize=True).reshape(dim, dim)
        ijab = np.einsum("pij,pab->iajb", boo64, bvv64, optimize=True).reshape(dim, dim)
        ibja = np.einsum("pib,pja->iajb", bov64, bov64, optimize=True).reshape(dim, dim)
        diag = np.diag(
            (
                eps_virt.astype(np.float64)[None, :]
                - eps_occ.astype(np.float64)[:, None]
            ).reshape(dim)
        )
        a_df = diag + 2.0 * iajb - ijab
        b_df = 2.0 * iajb - ibja
        for k in range(3):
            xv = x_trial[k].astype(np.float64)
            assert (
                np.linalg.norm(tda_g[k] - a_df @ xv) / np.linalg.norm(a_df @ xv) < 1e-6
            )
            assert (
                np.linalg.norm(apb_g[k] - (a_df + b_df) @ xv)
                / np.linalg.norm((a_df + b_df) @ xv)
                < 1e-6
            )
            assert (
                np.linalg.norm(amb_g[k] - (a_df - b_df) @ xv)
                / np.linalg.norm((a_df - b_df) @ xv)
                < 1e-6
            )
            assert (
                np.linalg.norm(tda_g[k] - a_mat @ xv) / np.linalg.norm(a_mat @ xv)
                < 2e-4
            )
            assert (
                np.linalg.norm(apb_g[k] - (a_mat + b_mat) @ xv)
                / np.linalg.norm((a_mat + b_mat) @ xv)
                < 2e-4
            )
            assert (
                np.linalg.norm(amb_g[k] - (a_mat - b_mat) @ xv)
                / np.linalg.norm((a_mat - b_mat) @ xv)
                < 2e-4
            )

        # 3. CPHF solution vs exact linear solve (A+B)^-1 rhs
        rhs = rng.standard_normal((2, dim)).astype(np.float32) * 0.1
        grhs = _gpu_buf_from_f32(lib, dev, rhs)
        gsol = _gpu_buf_from_f32(lib, dev, np.zeros((2, dim), dtype=np.float32))
        iters, max_rel = ctypes.c_int(), ctypes.c_float()
        assert (
            lib.gdft_gpu_cphf_solve_f(
                dev,
                naux_jk,
                nao,
                nocc,
                nvirt,
                2,
                1.0,
                gbjk,
                gco,
                gcv,
                geo,
                gev,
                grhs,
                1e-5,
                32,
                gsol,
                ctypes.byref(iters),
                ctypes.byref(max_rel),
            )
            == 0
        )
        sol_g = _gpu_download_f32(lib, dev, gsol, (2, dim))
        sol_df = np.linalg.solve(a_df + b_df, rhs.T.astype(np.float64)).T
        sol_ref = np.linalg.solve(a_mat + b_mat, rhs.T.astype(np.float64)).T
        assert np.linalg.norm(sol_g - sol_df) / np.linalg.norm(sol_df) < 1e-4
        assert np.linalg.norm(sol_g - sol_ref) / np.linalg.norm(sol_ref) < 5e-4

        for buf in (
            gbov_ri,
            geo,
            gev,
            gpoo,
            gpvv,
            ggam,
            gbjk,
            gco,
            gcv,
            gboo,
            gbov,
            gx,
            gtda,
            gapb,
            gamb,
            grhs,
            gsol,
        ):
            lib.gdft_gpu_free(dev, buf)
    finally:
        lib.gdft_gpu_shutdown(dev)
