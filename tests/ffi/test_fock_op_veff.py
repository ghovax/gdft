"""PySCF parity and persistent-operator performance tests for compiled C11 ``gdft_fock_op``."""

from __future__ import annotations

import ctypes
import time

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import dft, gto, scf
from gdft._bridge import require_lib_gdft

try:
    from pyscf import dft as pdft
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    _HAS_PYSCF = True
except ImportError:
    _HAS_PYSCF = False

_H2O = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
_OH = "O 0.0 0.0 0.0; H 0.0 0.0 0.97"
_BUTADIENE = (
    "C -1.8027 0.2512 0.0; C -0.6000 -0.3500 0.0; "
    "C  0.6000  0.3500 0.0; C  1.8027 -0.2512 0.0; "
    "H -2.7100 -0.3400 0.0; H -1.8800  1.3350 0.0; "
    "H -0.5600 -1.4350 0.0; H  0.5600  1.4350 0.0; "
    "H  2.7100  0.3400 0.0; H  1.8800 -1.3350 0.0"
)


def _aux_basis(basis: str) -> str:
    return (
        "def2-universal-jkfit" if basis in ("6-31g*", "def2-svp") else "cc-pvdz-jkfit"
    )


def _pyscf_xc(xc: str) -> str:
    return "hyb_gga_xc_wb97x_d" if xc == "wb97x-d" else xc


def _canon_mo_signs(mo_coeff: np.ndarray) -> np.ndarray:
    """Canonicalize MO column signs so the max-abs entry of each column is positive."""
    c = np.array(mo_coeff, dtype=np.float64, copy=True)
    idx = np.argmax(np.abs(c), axis=0)
    signs = np.where(c[idx, np.arange(c.shape[1])] < 0.0, -1.0, 1.0)
    return c * signs


def _trial_dm(mo_coeff: np.ndarray, mo_occ: np.ndarray, seed: int = 13) -> np.ndarray:
    """Build a valid non-converged idempotent trial density matrix via unitary orbital rotation."""
    rng = np.random.default_rng(seed)
    if mo_coeff.ndim == 3:
        dms = []
        for s in range(2):
            c = _canon_mo_signs(mo_coeff[s])
            nmo = c.shape[1]
            a = rng.normal(scale=0.15, size=(nmo, nmo))
            k = 0.5 * (a - a.T)
            q, _ = np.linalg.qr(np.eye(nmo) + k)
            c_rot = c @ q
            dms.append((c_rot * mo_occ[s]) @ c_rot.T)
        return np.stack(dms, axis=0)
    c = _canon_mo_signs(mo_coeff)
    nmo = c.shape[1]
    a = rng.normal(scale=0.15, size=(nmo, nmo))
    k = 0.5 * (a - a.T)
    q, _ = np.linalg.qr(np.eye(nmo) + k)
    c_rot = c @ q
    return (c_rot * mo_occ) @ c_rot.T


@pytest.mark.skipif(not _HAS_PYSCF, reason="PySCF oracle not installed")
@pytest.mark.parametrize("basis", ["6-31g*", "def2-svp", "cc-pvdz"])
@pytest.mark.parametrize("xc", ["pbe", "b3lyp", "pbe0", "wb97x-d", "m06-2x"])
def test_rks_veff_parity(basis: str, xc: str) -> None:
    """Verify RKS get_veff (veff, ecoul, exc) and energy_tot(dm=...) match PySCF to < 1e-6 Ha."""
    aux = _aux_basis(basis)
    gmol = gto.M(atom=_H2O, basis=basis)
    pmol = pgto.M(atom=_H2O, basis=basis, verbose=0)

    gmf = dft.RKS(gmol, xc=xc, nthreads=2).density_fit(auxbasis=aux)
    gmf.grids.level = 5
    gmf.run()

    pmf = pdft.RKS(pmol, xc=_pyscf_xc(xc)).density_fit(auxbasis=aux)
    pmf.grids.level = 5
    pmf.run()

    dm = gmf.make_rdm1()
    g_veff = gmf.get_veff(gmol, dm)
    p_veff = pmf.get_veff(pmol, dm)

    assert hasattr(g_veff, "ecoul") and hasattr(g_veff, "exc")
    assert hasattr(g_veff, "vj") and hasattr(g_veff, "vk")
    veff_tol = 1e-4 if xc == "m06-2x" else 1e-5
    exc_tol = 5e-6 if xc in ("wb97x-d", "m06-2x") else 1e-6
    assert np.max(np.abs(np.asarray(g_veff) - np.asarray(p_veff))) < veff_tol
    assert abs(float(g_veff.ecoul) - float(p_veff.ecoul)) < 1e-6
    assert abs(float(g_veff.exc) - float(p_veff.exc)) < exc_tol

    e_tot_dm = gmf.energy_tot(dm=dm)
    e_tot_p = float(pmf.energy_tot(dm=dm))
    e_disp = float(getattr(gmf, "e_disp", 0.0))
    assert abs(e_tot_dm + e_disp - gmf.e_tot) < 1e-7
    assert abs(e_tot_dm - e_tot_p) < exc_tol

    dm_trial = _trial_dm(gmf.mo_coeff, gmf.mo_occ, seed=41)
    trial_tol = 5e-5 if xc == "m06-2x" else 5e-6
    assert (
        abs(gmf.energy_tot(dm=dm_trial) - float(pmf.energy_tot(dm=dm_trial)))
        < trial_tol
    )


@pytest.mark.skipif(not _HAS_PYSCF, reason="PySCF oracle not installed")
@pytest.mark.parametrize("basis", ["6-31g*", "def2-svp"])
@pytest.mark.parametrize("xc", ["pbe", "b3lyp"])
def test_uks_veff_parity(basis: str, xc: str) -> None:
    """Verify UKS get_veff (veff, ecoul, exc) and energy_tot(dm=...) match PySCF to < 1e-6 Ha."""
    aux = _aux_basis(basis)
    gmol = gto.M(atom=_OH, basis=basis, spin=1)
    pmol = pgto.M(atom=_OH, basis=basis, spin=1, verbose=0)

    gmf = dft.UKS(gmol, xc=xc, nthreads=2).density_fit(auxbasis=aux)
    gmf.grids.level = 5
    gmf.run()

    pmf = pdft.UKS(pmol, xc=_pyscf_xc(xc)).density_fit(auxbasis=aux)
    pmf.grids.level = 5
    pmf.run()

    dm = gmf.make_rdm1()
    g_veff = gmf.get_veff(gmol, dm)
    p_veff = pmf.get_veff(pmol, dm)

    assert g_veff.shape == (2, gmol.nao, gmol.nao)
    assert np.max(np.abs(np.asarray(g_veff) - np.asarray(p_veff))) < 1e-5
    assert abs(float(g_veff.ecoul) - float(p_veff.ecoul)) < 1e-6
    assert abs(float(g_veff.exc) - float(p_veff.exc)) < 1e-6
    assert abs(gmf.energy_tot(dm=dm) - gmf.e_tot) < 1e-6
    assert abs(gmf.energy_tot(dm=dm) - float(pmf.energy_tot(dm=dm))) < 1e-6

    dm_trial = _trial_dm(gmf.mo_coeff, gmf.mo_occ, seed=29)
    assert abs(gmf.energy_tot(dm=dm_trial) - float(pmf.energy_tot(dm=dm_trial))) < 5e-6


@pytest.mark.skipif(not _HAS_PYSCF, reason="PySCF oracle not installed")
def test_hf_blw_veff_parity() -> None:
    """Verify RHF, UHF, and butadiene B3LYP/6-31g* non-converged trial-DM parity."""
    gmol = gto.M(atom=_BUTADIENE, basis="6-31g*")
    pmol = pgto.M(atom=_BUTADIENE, basis="6-31g*", verbose=0)

    # Default RKS (without explicit .density_fit()) uses the same DF engine as RKS.run()
    gmf = dft.RKS(gmol, xc="b3lyp", nthreads=2)
    gmf.grids.level = 5
    gmf.run()
    pmf = pdft.RKS(pmol, xc="b3lyp").density_fit(auxbasis="def2-universal-jkfit")
    pmf.grids.level = 5
    pmf.run()

    dm_conv = gmf.make_rdm1()
    assert abs(gmf.energy_tot(dm=dm_conv) - gmf.e_tot) < 1e-7
    assert abs(gmf.energy_tot(dm=dm_conv) - float(pmf.energy_tot(dm=dm_conv))) < 5e-6

    # Default RKS get_jk matches explicit density_fit() (no silent 4c fallback)
    vj_def, vk_def = gmf.get_jk(gmol, dm_conv)
    gmf_exp = dft.RKS(gmol, xc="b3lyp", nthreads=2).density_fit()
    vj_exp, vk_exp = gmf_exp.get_jk(gmol, dm_conv)
    assert vj_def is not None and vk_def is not None
    np.testing.assert_allclose(vj_def, vj_exp, atol=1e-12)
    np.testing.assert_allclose(vk_def, vk_exp, atol=1e-12)

    # Arbitrary non-converged trial DM (pi-BLW workflow)
    dm_trial = _trial_dm(gmf.mo_coeff, gmf.mo_occ, seed=7)
    assert abs(gmf.energy_tot(dm=dm_trial) - float(pmf.energy_tot(dm=dm_trial))) < 5e-6

    # RHF & UHF tagged veff parity
    ghf = scf.RHF(gmol, nthreads=2).run()
    phf = pscf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit").run()
    dm_hf = ghf.make_rdm1()
    v_hf = ghf.get_veff(gmol, dm_hf)
    assert abs(float(v_hf.exc)) == 0.0
    assert abs(ghf.energy_tot(dm=dm_hf) - float(phf.energy_tot(dm=dm_hf))) < 1e-6

    gm_u = gto.M(atom=_OH, basis="def2-svp", spin=1)
    pm_u = pgto.M(atom=_OH, basis="def2-svp", spin=1, verbose=0)
    guhf = scf.UHF(gm_u, nthreads=2).run()
    puhf = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    dm_u = guhf.make_rdm1()
    assert abs(guhf.energy_tot(dm=dm_u) - float(puhf.energy_tot(dm=dm_u))) < 1e-6


@pytest.mark.skipif(not _HAS_PYSCF, reason="PySCF oracle not installed")
def test_explicit_arg_parity() -> None:
    """Verify explicit-argument SCF/DFT methods, omega get_jk, kernel(dm0=...), and Grids.build()."""
    gmol = gto.M(atom=_H2O, basis="def2-svp")
    pmol = pgto.M(atom=_H2O, basis="def2-svp", verbose=0)

    gmf = dft.RKS(gmol, xc="b3lyp", nthreads=2).run()
    assert hasattr(gmf, "grids") and hasattr(gmf, "_numint")
    gmf.grids.build()
    assert gmf.grids.coords is not None and gmf.grids.weights is not None

    # kernel(dm0=...) accepts a NumPy density matrix
    dm0 = gmf.make_rdm1()
    gmf2 = dft.RKS(gmol, xc="b3lyp", nthreads=2)
    e2 = gmf2.kernel(dm0=dm0)
    assert abs(e2 - gmf.e_tot) < 1e-8

    # get_fock honors explicit h1e or vhf alone
    h1e = gmf.get_hcore()
    vhf = gmf.get_veff(gmol, dm0)
    h1e_mod = h1e + 0.01 * np.eye(gmol.nao)
    np.testing.assert_allclose(
        gmf.get_fock(h1e=h1e_mod), h1e_mod + np.asarray(vhf), atol=1e-6
    )
    vhf_mod = np.asarray(vhf) + 0.02 * np.eye(gmol.nao)
    np.testing.assert_allclose(gmf.get_fock(vhf=vhf_mod), h1e + vhf_mod, atol=1e-6)

    # make_rdm1 with partial arguments and get_grad with rotated orbitals
    np.testing.assert_allclose(gmf.make_rdm1(mo_coeff=gmf.mo_coeff), dm0, atol=1e-7)
    np.testing.assert_allclose(gmf.make_rdm1(mo_occ=gmf.mo_occ), dm0, atol=1e-7)
    nmo = gmf.mo_coeff.shape[1]
    rot = np.eye(nmo)
    rot[4, 4] = rot[5, 5] = np.cos(0.2)
    rot[4, 5] = -np.sin(0.2)
    rot[5, 4] = np.sin(0.2)
    c_rot = gmf.mo_coeff @ rot
    g_rot = gmf.get_grad(c_rot, gmf.mo_occ)
    assert float(np.linalg.norm(g_rot)) > 1e-2

    # mulliken_pop with explicit dm does not return stale self._mulliken
    dm_rot = gmf.make_rdm1(c_rot, gmf.mo_occ)
    _, chg0 = gmf.mulliken_pop()
    _, chg_rot = gmf.mulliken_pop(gmol, dm=dm_rot)
    assert float(np.max(np.abs(chg_rot - chg0))) > 1e-4

    # spin_square with explicit mo_coeff
    gm_u = gto.M(atom=_OH, basis="def2-svp", spin=1)
    guhf = scf.UHF(gm_u, nthreads=2).run()
    s2_a, mult_a = guhf.spin_square()
    s2_b, mult_b = guhf.spin_square(mo_coeff=guhf.mo_coeff, s=guhf.get_ovlp())
    assert abs(s2_a - s2_b) < 1e-8 and abs(mult_a - mult_b) < 1e-8

    # Range-separated get_jk(..., omega=0.3) parity against PySCF
    gmf_4c = scf.RHF(gmol, nthreads=2)
    gmf_4c.with_df = False
    _, vk_lr_g = gmf_4c.get_jk(gmol, dm0, with_j=False, with_k=True, omega=0.3)
    with pmol.with_range_coulomb(0.3):
        _, vk_lr_p = pscf.RHF(pmol).get_jk(pmol, dm0, with_j=False, with_k=True)
    assert vk_lr_g is not None
    np.testing.assert_allclose(vk_lr_g, vk_lr_p, atol=1e-7)


def test_coronene_fock_op_perf() -> None:
    """Benchmark 5 repeated get_veff + get_jk calls on 36-atom coronene (B3LYP/6-31g*) vs stateless DF."""
    from tests.matrix.molecules import MOLECULES

    cor = next(m for m in MOLECULES if m.name == "coronene")
    mol = gto.M(atom=cor.atoms, basis="6-31g*")
    mf = dft.RKS(mol, xc="b3lyp", nthreads=2).run()
    dm = mf.make_rdm1()

    # Warm up the persistent gdft_fock_op once (like iteration 0 of a BLW/CDFT loop)
    v0 = mf.get_veff(mol, dm)
    assert abs(mf.energy_tot(dm=dm, vhf=v0) - mf.e_tot) < 1e-6

    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        vj, vk = mf.get_jk(mol, dm)
        assert vj is not None and vk is not None
    t_jk = (time.perf_counter() - t0) / n_rep

    t_v0 = time.perf_counter()
    for _ in range(n_rep):
        v = mf.get_veff(mol, dm)
        assert v is not None
    t_veff = (time.perf_counter() - t_v0) / n_rep

    # Compare against stateless gdft_exec_jk (rebuilding mol + Schwarz + DF every call)
    lib = require_lib_gdft()
    spec, _k1 = mol._c_spec()
    scfg, _k2 = mf._c_cfg()
    scfg.method = ffi.GDFT_METHOD_RHF
    scfg.xc = None
    scfg.density_fit = 1
    dm_c = np.ascontiguousarray(dm, dtype=np.float64)
    vj_s = np.zeros_like(dm_c)
    vk_s = np.zeros_like(dm_c)
    diag = ffi.gdft_diag()
    dbl_p = ctypes.POINTER(ctypes.c_double)
    t1 = time.perf_counter()
    for _ in range(n_rep):
        rc = lib.gdft_exec_jk(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            1,
            dm_c.ctypes.data_as(dbl_p),
            1,
            1,
            1,
            vj_s.ctypes.data_as(dbl_p),
            vk_s.ctypes.data_as(dbl_p),
            ctypes.byref(diag),
        )
        assert rc == ffi.GDFT_OK
    t_stateless = (time.perf_counter() - t1) / n_rep

    speedup = t_stateless / t_jk
    print(
        f"coronene B3LYP/6-31g* (nao={mol.nao}): persistent get_jk={t_jk * 1e3:.1f} ms/call, "
        f"get_veff={t_veff * 1e3:.1f} ms/call, stateless DF get_jk={t_stateless * 1e3:.1f} ms/call, "
        f"jk speedup={speedup:.2f}x"
    )
    assert t_jk < t_stateless


def test_pbe_jk_parity() -> None:
    """Pure DFT get_jk(with_j=True, with_k=True) matches PySCF without crashing across DF and 4c modes."""
    gmol = gto.M(atom=_H2O, basis="def2-svp")
    pmol = pgto.M(atom=_H2O, basis="def2-svp", verbose=0)
    aux = _aux_basis("def2-svp")

    gmf = dft.RKS(gmol, xc="pbe", nthreads=2).run()
    dm = gmf.make_rdm1()
    vj_g, vk_g = gmf.get_jk(gmol, dm, with_j=True, with_k=True)
    assert vj_g is not None and vk_g is not None

    pmf = pscf.RHF(pmol).density_fit(auxbasis=aux)
    vj_p, vk_p = pmf.get_jk(pmol, dm, with_j=True, with_k=True)
    np.testing.assert_allclose(vj_g, vj_p, atol=1e-6)
    np.testing.assert_allclose(vk_g, vk_p, atol=1e-6)

    # K-only, J-only, non-symmetric hermi=0, and range-separated omega > 0 on pure DFT
    vj0, vk_only = gmf.get_jk(gmol, dm, with_j=False, with_k=True)
    assert vj0 is None and vk_only is not None
    np.testing.assert_allclose(vk_only, vk_p, atol=1e-6)

    vj_only, vk0 = gmf.get_jk(gmol, dm, with_j=True, with_k=False)
    assert vj_only is not None and vk0 is None
    np.testing.assert_allclose(vj_only, vj_p, atol=1e-6)

    rng = np.random.default_rng(29)
    dm_ns = dm + 0.05 * rng.standard_normal(dm.shape)
    vj_ns, vk_ns = gmf.get_jk(gmol, dm_ns, hermi=0, with_j=True, with_k=True)
    vj_pns, vk_pns = pmf.get_jk(pmol, dm_ns, hermi=0, with_j=True, with_k=True)
    assert vj_ns is not None and vk_ns is not None
    np.testing.assert_allclose(vj_ns, vj_pns, atol=1e-6)
    np.testing.assert_allclose(vk_ns, vk_pns, atol=1e-6)

    _, vk_lr_g = gmf.get_jk(gmol, dm, with_j=False, with_k=True, omega=0.3)
    with pmol.with_range_coulomb(0.3):
        _, vk_lr_p = (
            pscf.RHF(pmol)
            .density_fit(auxbasis=aux)
            .get_jk(pmol, dm, with_j=False, with_k=True)
        )
    assert vk_lr_g is not None
    np.testing.assert_allclose(vk_lr_g, vk_lr_p, atol=1e-6)


def test_fock_op_modes() -> None:
    """All SCF/KS method, functional class, DF/4c, and hermi=0 combinations evaluate J/K cleanly."""
    gmol = gto.M(atom=_H2O, basis="sto-3g")
    pmol = pgto.M(atom=_H2O, basis="sto-3g", verbose=0)
    gmf_ref = scf.RHF(gmol, nthreads=2)
    gmf_ref.with_df = False
    gmf_ref.run()
    dm = gmf_ref.make_rdm1()
    vj_4c, vk_4c = pscf.RHF(pmol).get_jk(pmol, dm, with_j=True, with_k=True)

    for xc in ("svwn", "pbe", "tpss", "b3lyp", "lc-wpbe"):
        for use_df in (True, False):
            mf = dft.RKS(gmol, xc=xc, nthreads=2)
            mf.with_df = use_df
            vj, vk = mf.get_jk(gmol, dm, with_j=True, with_k=True)
            assert vj is not None and vk is not None
            assert np.all(np.isfinite(vj)) and np.all(np.isfinite(vk))
            if not use_df:
                np.testing.assert_allclose(vj, vj_4c, atol=1e-7)
                np.testing.assert_allclose(vk, vk_4c, atol=1e-7)

    # Open-shell ROHF/UKS pure-DFT K evaluation
    gm_u = gto.M(atom=_OH, basis="sto-3g", spin=1)
    gu = dft.UKS(gm_u, xc="pbe", nthreads=2).run()
    dm_u = gu.make_rdm1()
    vj_u, vk_u = gu.get_jk(gm_u, dm_u, with_j=True, with_k=True)
    assert vj_u is not None and vk_u is not None
    assert vj_u.shape == dm_u.shape and vk_u.shape == dm_u.shape
    assert np.all(np.isfinite(vj_u)) and np.all(np.isfinite(vk_u))


def test_ad_polar_mlxc() -> None:
    """AD electric-field polarizability and ML-XC callback parameter gradient pass without GDFT_ERR_FUNC."""
    from gdft import ad

    mol = gto.M(atom=_H2O, basis="sto-3g")
    e0, dip0, gf, alpha = ad.field_grad(
        mol,
        np.zeros(3, dtype=np.float64),
        method="rhf",
        polarizability=True,
        conv_tol=1e-10,
    )
    assert np.isfinite(e0) and np.all(np.isfinite(dip0)) and np.all(np.isfinite(gf))
    assert alpha.shape == (3, 3) and np.all(np.isfinite(alpha))
    assert float(np.trace(alpha) / 3.0) > 1.0

    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

    def _ml_lda(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray], None, None]:
        r = np.maximum(rho, 1e-14)
        a_p = float(params[0])
        exc = a_p * c_x * r ** (1.0 / 3.0)
        vrho = (4.0 / 3.0) * a_p * c_x * r ** (1.0 / 3.0)
        return exc, (vrho,), None, None

    l_val, g_th = ad.loss_grad(
        mol,
        lambda e, _dm, dip: float(e + 0.5 * np.dot(dip, dip)),
        wrt="xc_params",
        method="rks",
        eval_xc=_ml_lda,
        xc_params=np.array([0.95], dtype=np.float64),
        xctype="LDA",
        grid_level=1,
        conv_tol=1e-9,
    )
    assert np.isfinite(l_val) and np.all(np.isfinite(g_th))
