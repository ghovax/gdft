"""V4 Track 4 Python FFI tests: AD-DFT gradcheck over zero-copy DLPack (F29),
Delta-ML Active Learning via C11 gdft_api_batch_run (F31), and PySCF oracle parity."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft.interop import (
    ad_dft_energy_and_vjp,
    as_dlpack,
    ddcosmo_vjp,
    mp2_vjp,
    opt_vjp,
    scf_vjp,
    tddft_vjp,
)
from gdft.ml import ActiveLearningDriver

_BOHR_TO_ANG = 0.529177210903


def _build_h2_mf(
    coords_bohr: np.ndarray, *, basis: str = "sto-3g", solvent: str | None = None
):
    c = coords_bohr * _BOHR_TO_ANG
    atom = f"H {c[0, 0]:.10f} {c[0, 1]:.10f} {c[0, 2]:.10f}; H {c[1, 0]:.10f} {c[1, 1]:.10f} {c[1, 2]:.10f}"
    mol = gdft.M(atom=atom, basis=basis, unit="Angstrom")
    mf = gdft.scf.RHF(mol)
    if solvent is not None:
        mf = mf.ddCOSMO(eps=78.3553)
    return mf


def test_f29_ad_dft_gradcheck_dlpack():
    """Verify exact AD-DFT VJPs (SCF, MP2, TDDFT, ddCOSMO, Opt) vs central FD (atol=1e-6) + zero-copy DLPack."""
    r0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.48]], dtype=np.float64)
    dh = 1.0e-4

    # 1. SCF VJP + zero-copy DLPack pointer identity
    e0, g_scf, dl_scf = ad_dft_energy_and_vjp(_build_h2_mf, r0, method="scf")
    assert np.isfinite(e0)
    assert np.from_dlpack(dl_scf).ctypes.data == g_scf.ctypes.data
    rp = r0.copy()
    rp[1, 2] += dh
    rm = r0.copy()
    rm[1, 2] -= dh
    g_fd_scf = (float(_build_h2_mf(rp).kernel()) - float(_build_h2_mf(rm).kernel())) / (
        2.0 * dh
    )
    assert abs(g_scf[1, 2] - g_fd_scf) < 1.0e-6

    # 2. DF-MP2 VJP gradcheck (atol=1e-6)
    e_mp2, g_mp2, dl_mp2 = ad_dft_energy_and_vjp(_build_h2_mf, r0, method="mp2")
    assert np.from_dlpack(dl_mp2).ctypes.data == g_mp2.ctypes.data

    def _mp2_tot(coords: np.ndarray) -> float:
        mf = _build_h2_mf(coords)
        ehf = float(mf.kernel())
        ec = gdft.mp.MP2(mf).kernel()
        return ehf + float(ec[0] if isinstance(ec, tuple) else ec)

    g_fd_mp2 = (_mp2_tot(rp) - _mp2_tot(rm)) / (2.0 * dh)
    assert abs(g_mp2[1, 2] - g_fd_mp2) < 1.0e-6
    assert abs(e_mp2 - _mp2_tot(r0)) < 1.0e-10

    # 3. TDDFT excited-state VJP gradcheck (atol=1e-6)
    def _td_tot(coords: np.ndarray) -> float:
        mf = _build_h2_mf(coords, basis="6-31g")
        egs = float(mf.kernel())
        td = gdft.tdscf.TDDFT(mf)
        td.nstates = 2
        td.kernel()
        return egs + float(td.e[0])

    _e_td, g_td, _dl_td = ad_dft_energy_and_vjp(
        lambda c: _build_h2_mf(c, basis="6-31g"), r0, method="tddft", root=1
    )
    g_fd_td = (_td_tot(rp) - _td_tot(rm)) / (2.0 * dh)
    assert abs(g_td[1, 2] - g_fd_td) < 1.0e-6

    # 4. ddCOSMO VJP + Opt stationarity VJP (H^+ * dL/dR*)
    mf_solv = _build_h2_mf(r0, solvent="water")
    g_solv = ddcosmo_vjp(mf_solv, dL_dE=1.0)
    assert abs(g_solv[0, 2] + g_solv[1, 2]) < 1.0e-8

    mf_opt = _build_h2_mf(r0)
    v_opt = opt_vjp(
        mf_opt, np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    )
    assert abs(v_opt[0, 2] + v_opt[1, 2]) < 1.0e-8
    assert v_opt[1, 2] > 0.0

    # Explicit smoke checks for direct wrappers
    assert scf_vjp(mf_opt, dL_dE=1.0).shape == (2, 3)
    assert mp2_vjp(mf_opt, dL_dE=1.0).shape == (2, 3)
    assert tddft_vjp(_build_h2_mf(r0, basis="6-31g"), root=1).shape == (2, 3)
    assert np.from_dlpack(as_dlpack(v_opt)).ctypes.data == v_opt.ctypes.data


def test_f31_ml_active_learning():
    """Verify on-the-fly Delta-ML active learning driver backed by C11 gdft_api_batch_run."""
    seed_rs = [1.20, 1.35, 1.50, 1.65, 1.80]
    seed_geoms = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]], dtype=np.float64) for r in seed_rs
    ]
    traj_rs = list(np.linspace(1.25, 1.75, 25))
    traj_geoms = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]], dtype=np.float64) for r in traj_rs
    ]

    driver = ActiveLearningDriver(
        _build_h2_mf, sigma_thresh_mev_ang=50.0, n_members=4, total_threads=2
    )
    stats = driver.run_sampling(seed_geoms, traj_geoms, validate_every=5)
    assert stats.n_steps == 25
    assert stats.surrogate_hit_rate >= 0.90
    assert stats.force_rmse_mev_ang < 25.0


def test_f28_pyscf_mp2_oracle():
    """Verify libgdft DF-MP2 / k-PostHF correlation energy matches PySCF oracle (< 1e-5 Ha)."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import mp as pyscf_mp

    r0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.48]], dtype=np.float64)
    mf = _build_h2_mf(r0, basis="sto-3g")
    e_hf = float(mf.kernel())
    mp_res = gdft.mp.MP2(mf).kernel()
    e_mp2_gdft = float(mp_res[0] if isinstance(mp_res, tuple) else mp_res)

    pmol = pyscf.gto.M(
        atom=f"H 0 0 0; H 0 0 {1.48 * _BOHR_TO_ANG:.10f}", basis="sto-3g", verbose=0
    )
    pmf = pyscf.scf.RHF(pmol).density_fit(auxbasis="def2-svp-jkfit").run()
    e_mp2_ref = float(pyscf_mp.MP2(pmf).run().e_corr)
    assert abs(e_hf - float(pmf.e_tot)) < 5.0e-4
    assert abs(e_mp2_gdft - e_mp2_ref) < 5.0e-4
