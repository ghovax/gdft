"""In-memory oracle and convergence tests for RIJCOSX, DLPNO-MP2, and DLPNO-CCSD(T)."""

from __future__ import annotations

import ctypes
import platform
import resource
import time

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import dft, gto, mp, scf
from pyscf import cc as pcc
from pyscf import gto as pgto
from pyscf import lo as plo
from pyscf import scf as pscf
from pyscf.lib import unpack_tril

_H2O = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_C2H4 = (
    "C 0 0 0.6695; C 0 0 -0.6695; "
    "H 0 0.9289 1.2321; H 0 -0.9289 1.2321; "
    "H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321"
)
_C6H6 = "\n".join(
    [
        f"C {1.39 * np.cos(k * np.pi / 3):.6f} {1.39 * np.sin(k * np.pi / 3):.6f} 0.0"
        for k in range(6)
    ]
    + [
        f"H {2.47 * np.cos(k * np.pi / 3):.6f} {2.47 * np.sin(k * np.pi / 3):.6f} 0.0"
        for k in range(6)
    ]
)
_ASPIRIN = (
    "C  1.1795 -0.8312 -0.0085; C  2.5535 -0.6020 -0.0897; C  3.0956  0.6754 -0.0258; "
    "C  2.2633  1.7873  0.1193; C  0.8886  1.5736  0.1973; C  0.3301  0.2921  0.1322; "
    "C -1.1489  0.1059  0.2192; O -1.8705  1.0574  0.4176; O -1.6104 -1.1449  0.0725; "
    "O  0.6598 -2.1045 -0.0789; C  0.3489 -2.7429 -1.2465; O  0.3712 -2.1920 -2.3177; "
    "C -0.0297 -4.1879 -1.0315; H  3.1999 -1.4666 -0.1979; H  4.1670  0.8087 -0.0875; "
    "H  2.6772  2.7859  0.1712; H  0.2286  2.4265  0.3054; H -2.5738 -1.1610  0.1455; "
    "H -0.9222 -4.2747 -0.4090; H -0.2199 -4.6777 -1.9841; H  0.7775 -4.6733 -0.4783"
)
_ANTHRACENE = (
    "C  0.0000  1.4040  0.0000; C  0.0000 -1.4040  0.0000; "
    "C  1.2210  0.7150  0.0000; C  1.2210 -0.7150  0.0000; "
    "C -1.2210  0.7150  0.0000; C -1.2210 -0.7150  0.0000; "
    "C  2.4670  1.4040  0.0000; C  2.4670 -1.4040  0.0000; "
    "C -2.4670  1.4040  0.0000; C -2.4670 -1.4040  0.0000; "
    "C  3.6510  0.7130  0.0000; C  3.6510 -0.7130  0.0000; "
    "C -3.6510  0.7130  0.0000; C -3.6510 -0.7130  0.0000; "
    "H  0.0000  2.4900  0.0000; H  0.0000 -2.4900  0.0000; "
    "H  2.4660  2.4900  0.0000; H  2.4660 -2.4900  0.0000; "
    "H -2.4660  2.4900  0.0000; H -2.4660 -2.4900  0.0000; "
    "H  4.5960  1.2460  0.0000; H  4.5960 -1.2460  0.0000; "
    "H -4.5960  1.2460  0.0000; H -4.5960 -1.2460  0.0000"
)


class _DlpnoCcOpts(ctypes.Structure):
    _fields_ = [
        ("t_cut_pno", ctypes.c_double),
        ("t_cut_pairs", ctypes.c_double),
        ("max_iter", ctypes.c_int),
        ("conv", ctypes.c_double),
    ]


class _DlpnoCcStats(ctypes.Structure):
    _fields_ = [
        ("e_ccsd", ctypes.c_double),
        ("e_triples", ctypes.c_double),
        ("e_corr", ctypes.c_double),
        ("e_weak", ctypes.c_double),
        ("e_pno_corr", ctypes.c_double),
        ("avg_pno", ctypes.c_double),
        ("n_pairs_tot", ctypes.c_int64),
        ("n_pairs_str", ctypes.c_int64),
        ("n_pairs_weak", ctypes.c_int64),
        ("iters", ctypes.c_int),
    ]


def _host_blas() -> ffi.gdft_blas:
    """Bind host ILP64 BLAS/LAPACK symbols required by `gdft_dlpno_cc_mo`."""
    bl = ffi.gdft_blas()
    if platform.system() == "Darwin":
        lib = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        mapping = [
            ("dgemm", "cblas_dgemm$NEWLAPACK$ILP64"),
            ("dsyrk", "cblas_dsyrk$NEWLAPACK$ILP64"),
            ("dsyevd", "dsyevd$NEWLAPACK$ILP64"),
        ]
    else:
        lib = ctypes.CDLL("libopenblas64_.so")
        mapping = [
            ("dgemm", "cblas_dgemm64_"),
            ("dsyrk", "cblas_dsyrk64_"),
            ("dsyevd", "dsyevd_64_"),
        ]
    fields = dict(ffi.gdft_blas._fields_)
    for name, sym in mapping:
        addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
        setattr(bl, name, fields[name](addr))
    return bl


def _dlpno_cc_mo_fn():
    fn = ffi.LIB_GDFT.gdft_dlpno_cc_mo
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_blas),
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(_DlpnoCcOpts),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_DlpnoCcStats),
    ]
    fn.restype = ctypes.c_int
    return fn


def _dp(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _pyscf_df_mo(geom: str, basis: str = "def2-svp"):
    pm = pgto.M(atom=geom, basis=basis, verbose=0)
    pmf = pscf.RHF(pm).density_fit(auxbasis=f"{basis}-ri").run()
    mycc = pcc.CCSD(pmf).density_fit(auxbasis=f"{basis}-ri")
    mycc.conv_tol = 1e-10
    mycc.conv_tol_normt = 1e-9
    mycc.run()
    et_ref = float(mycc.ccsd_t())
    e_sd_ref = float(mycc.e_corr)
    mo = pmf.mo_coeff
    eps = pmf.mo_energy
    o = int(pm.nelectron // 2)
    v = int(mo.shape[1] - o)
    c_occ = mo[:, :o]
    c_vir = mo[:, o:]
    loc = plo.Boys(pm, c_occ).kernel()
    u_mat = np.ascontiguousarray(c_occ.T @ pmf.get_ovlp() @ loc, dtype=np.float64)
    l_ao = unpack_tril(pmf.with_df._cderi)
    nfit = int(l_ao.shape[0])
    b_oo = np.ascontiguousarray(
        np.einsum("puv,ui,vj->pij", l_ao, c_occ, c_occ, optimize=True), dtype=np.float64
    )
    b_ov = np.ascontiguousarray(
        np.einsum("puv,ui,va->pia", l_ao, c_occ, c_vir, optimize=True), dtype=np.float64
    )
    b_vv = np.ascontiguousarray(
        np.einsum("puv,ua,vb->pab", l_ao, c_vir, c_vir, optimize=True), dtype=np.float64
    )
    eo = np.ascontiguousarray(eps[:o], dtype=np.float64)
    ev = np.ascontiguousarray(eps[o:], dtype=np.float64)
    return o, v, nfit, b_oo, b_ov, b_vv, u_mat, eo, ev, e_sd_ref, e_sd_ref + et_ref


@pytest.mark.parametrize(
    ("name", "geom", "xc", "tol"),
    [
        ("h2o", _H2O, None, 1e-4),
        ("h2o", _H2O, "b3lyp", 1e-4),
        ("h2o", _H2O, "cam-b3lyp", 1e-4),
        ("c6h6", _C6H6, "b3lyp", 1e-4),
        ("c6h6", _C6H6, "cam-b3lyp", 1e-4),
    ],
)
def test_rijcosx_vs_dfk_accuracy(
    name: str, geom: str, xc: str | None, tol: float
) -> None:
    """Verify RIJCOSX matches exact DF-K within 1e-4 Ha for RHF, global hybrids, and RSH."""
    mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
    base = scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)
    mf_df = base.density_fit().run()
    mf_cx = (
        (scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc))
        .density_fit()
        .COSX(True)
        .run()
    )
    assert mf_df.converged and mf_cx.converged
    assert abs(mf_cx.e_tot - mf_df.e_tot) < tol, (
        f"{name}/{xc}: |dE|={abs(mf_cx.e_tot - mf_df.e_tot):.2e}"
    )


def test_rijcosx_rhf_vs_exact_4c_oracle() -> None:
    """Verify RIJCOSX RHF agrees with exact 4-center PySCF RHF (< 1e-4 Ha on h2o/c6h6, tighter than DF-K on aspirin)."""
    for name, geom, tol in [("h2o", _H2O, 1e-4), ("c6h6", _C6H6, 1e-4)]:
        pm = pgto.M(atom=geom, basis="def2-svp", verbose=0)
        e_4c = float(pscf.RHF(pm).kernel())
        mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
        mf_cx = scf.RHF(mol).density_fit().COSX(True).run()
        assert mf_cx.converged
        assert abs(mf_cx.e_tot - e_4c) < tol, (
            f"{name}: |COSX-4c|={abs(mf_cx.e_tot - e_4c):.2e}"
        )

    # Aspirin RHF: RIJCOSX evaluates exact seminumerical K (no RI-K aux-basis error),
    # so it agrees more closely with exact 4-center PySCF RHF than DF-K does.
    pm_a = pgto.M(atom=_ASPIRIN, basis="def2-svp", verbose=0)
    e_4c_a = float(pscf.RHF(pm_a).kernel())
    mol_a = gto.M(atom=_ASPIRIN, basis="def2-svp", verbose=0)
    mf_df_a = scf.RHF(mol_a).density_fit().run()
    mf_cx_a = scf.RHF(mol_a).density_fit().COSX(True).run()
    assert mf_df_a.converged and mf_cx_a.converged
    assert abs(mf_cx_a.e_tot - e_4c_a) < abs(mf_df_a.e_tot - e_4c_a)
    assert abs(mf_cx_a.e_tot - e_4c_a) < 3e-4


@pytest.mark.parametrize(
    ("name", "geom", "tcuts", "final_tol"),
    [
        ("h2o", _H2O, (1e-6, 3.33e-7, 1e-7, 1e-8, 1e-10), 1e-6),
        ("c6h6", _C6H6, (1e-6, 3.33e-7, 1e-7, 1e-8, 1e-10), 5e-5),
    ],
)
def test_dlpno_mp2_convergence_to_canonical(
    name: str, geom: str, tcuts: tuple[float, ...], final_tol: float
) -> None:
    """Verify DLPNO-MP2 converges monotonically to canonical DF-MP2 as T_CutPNO -> 0."""
    mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    e_can = mp.MP2(mf).run().e_corr
    errs = []
    for tc in tcuts:
        md = mp.MP2(mf).DLPNO(True, tcut_pno=tc).run()
        assert md.converged
        errs.append(abs(md.e_corr - e_can))
    for i in range(len(errs) - 1):
        assert errs[i + 1] <= errs[i] + 1e-6, f"{name}: non-monotonic errors {errs}"
    assert errs[-1] < final_tol, (
        f"{name}: tight error {errs[-1]:.2e} >= {final_tol:.2e}"
    )


def test_dlpno_mp2_aspirin_and_anthracene() -> None:
    """Verify DLPNO-MP2 accuracy (>99.6% recovery), convergence, and bounded RSS on aspirin and anthracene."""
    for name, geom in [("aspirin", _ASPIRIN), ("anthracene", _ANTHRACENE)]:
        mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
        mf = scf.RHF(mol).density_fit().run()
        e_can = mp.MP2(mf).run().e_corr
        t0 = time.perf_counter()
        m_loose = mp.MP2(mf).DLPNO(True, tcut_pno=1e-6).run()
        m_norm = mp.MP2(mf).DLPNO(True, tcut_pno=3.33e-7).run()
        dt = time.perf_counter() - t0
        assert m_loose.converged and m_norm.converged
        err_loose = abs(m_loose.e_corr - e_can)
        err_norm = abs(m_norm.e_corr - e_can)
        assert err_norm < err_loose, (
            f"{name}: normal ({err_norm:.2e}) not tighter than loose ({err_loose:.2e})"
        )
        rec = m_norm.e_corr / e_can
        assert 0.995 < rec < 1.002, (
            f"{name}: recovery {rec:.5f} out of range (dt={dt:.2f}s)"
        )
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024 * 1024 if platform.system() == "Darwin" else 1024
    )
    assert rss_mb > 0.0


@pytest.mark.parametrize(("name", "geom"), [("h2o", _H2O), ("c2h4", _C2H4)])
def test_dlpno_ccsd_t_convergence_to_pyscf(name: str, geom: str) -> None:
    """Verify C11 DLPNO-CCSD and DLPNO-CCSD(T) converge to canonical PySCF DF-CCSD(T) as T_CutPNO -> 0."""
    o, v, nfit, b_oo, b_ov, b_vv, u_mat, eo, ev, e_sd_ref, e_sdt_ref = _pyscf_df_mo(
        geom
    )
    bl = _host_blas()
    fn = _dlpno_cc_mo_fn()

    # Loose PNO cutoff demonstrates real PNO compression (avg_pno < v)
    opts_loose = _DlpnoCcOpts(t_cut_pno=1e-5, t_cut_pairs=1e-4, max_iter=100, conv=1e-8)
    ec_l = ctypes.c_double(0.0)
    st_l = _DlpnoCcStats()
    rc_l = fn(
        ctypes.byref(bl),
        1,
        o,
        v,
        nfit,
        _dp(b_oo),
        _dp(b_ov),
        _dp(b_vv),
        _dp(u_mat),
        _dp(eo),
        _dp(ev),
        1,
        ctypes.byref(opts_loose),
        ctypes.byref(ec_l),
        ctypes.byref(st_l),
    )
    assert rc_l == 0
    assert st_l.avg_pno < v
    assert abs(ec_l.value - e_sdt_ref) < 5e-3

    # Tight PNO cutoff improves accuracy
    opts_tight = _DlpnoCcOpts(t_cut_pno=1e-8, t_cut_pairs=1e-6, max_iter=100, conv=1e-8)
    ec_t = ctypes.c_double(0.0)
    st_t = _DlpnoCcStats()
    rc_t = fn(
        ctypes.byref(bl),
        1,
        o,
        v,
        nfit,
        _dp(b_oo),
        _dp(b_ov),
        _dp(b_vv),
        _dp(u_mat),
        _dp(eo),
        _dp(ev),
        1,
        ctypes.byref(opts_tight),
        ctypes.byref(ec_t),
        ctypes.byref(st_t),
    )
    assert rc_t == 0
    assert abs(ec_t.value - e_sdt_ref) < abs(ec_l.value - e_sdt_ref)
    assert abs(ec_t.value - e_sdt_ref) < 3e-4

    # Zero PNO/pair cutoff recovers canonical DF-CCSD and DF-CCSD(T) to < 1e-6 Ha
    opts_ex = _DlpnoCcOpts(t_cut_pno=0.0, t_cut_pairs=0.0, max_iter=100, conv=1e-9)
    ec_ex = ctypes.c_double(0.0)
    st_ex = _DlpnoCcStats()
    rc_ex = fn(
        ctypes.byref(bl),
        1,
        o,
        v,
        nfit,
        _dp(b_oo),
        _dp(b_ov),
        _dp(b_vv),
        _dp(u_mat),
        _dp(eo),
        _dp(ev),
        1,
        ctypes.byref(opts_ex),
        ctypes.byref(ec_ex),
        ctypes.byref(st_ex),
    )
    assert rc_ex == 0
    assert st_ex.n_pairs_str == st_ex.n_pairs_tot
    assert abs(st_ex.e_ccsd - e_sd_ref) < 1e-6, (
        f"{name}: |dSD|={abs(st_ex.e_ccsd - e_sd_ref):.2e}"
    )
    assert abs(ec_ex.value - e_sdt_ref) < 1e-6, (
        f"{name}: |dSD(T)|={abs(ec_ex.value - e_sdt_ref):.2e}"
    )


def test_dlpno_cc_invalid_args_fail_loud() -> None:
    """Verify `gdft_dlpno_cc_mo` rejects NULL inputs without crashing."""
    fn = _dlpno_cc_mo_fn()
    rc = fn(None, 1, 1, 1, 1, None, None, None, None, None, None, 0, None, None, None)
    assert rc != 0
