"""In-memory verification tests for native C11 GIPAW NMR, periodic EFG/NQR, EELS, and X-ray/neutron scattering."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gdft._units import AU_MHZ, BOHR
from gdft.errors import GDFTValidationError
from gdft.pbc import gipaw
from gdft.pbc.gto import Cell


def _peak_near(
    r_ang: np.ndarray, g_r: np.ndarray, target_ang: float, half_win: float = 0.25
) -> float:
    mask = np.abs(r_ang - target_ang) <= half_win
    assert np.any(mask)
    sub_r = r_ang[mask]
    sub_g = g_r[mask]
    return float(sub_r[int(np.argmax(sub_g))])


def test_gipaw_cfg_defaults() -> None:
    cfg = gipaw.GipawConfig()
    c_cfg = cfg.as_c()
    assert c_cfg.q_fd == pytest.approx(1e-4)
    assert c_cfg.eta == pytest.approx(1e-2)
    assert c_cfg.ewald_alpha == pytest.approx(0.5)
    assert c_cfg.ewald_rmax == pytest.approx(8.0)
    assert c_cfg.ewald_gmax == pytest.approx(8.0)
    assert c_cfg.n_omega == 128
    assert c_cfg.n_q == 256
    assert c_cfg.n_r == 256


def test_efg_cubic_vanish() -> None:
    a_nacl = 10.66
    lat_nacl = np.diag([a_nacl, a_nacl, a_nacl])
    frac_nacl = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    z_nacl = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    res_nacl = gipaw.efg(lat_nacl, frac_nacl @ lat_nacl, z_nacl)
    assert np.max(np.abs(res_nacl.trace)) < 1e-12
    assert np.max(np.abs(res_nacl.tensors)) < 1e-10
    assert np.max(np.abs(res_nacl.v_zz)) < 1e-10

    a_si = 10.26
    lat_si = (
        0.5
        * a_si
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    xyz_si = np.array(
        [[0.0, 0.0, 0.0], [0.25 * a_si, 0.25 * a_si, 0.25 * a_si]], dtype=np.float64
    )
    res_si = gipaw.efg(lat_si, xyz_si, np.array([4.0, 4.0]))
    assert np.max(np.abs(res_si.trace)) < 1e-12
    assert np.max(np.abs(res_si.tensors)) < 1e-10


def test_efg_tetragonal_uniaxial_nqr() -> None:
    a = 8.0
    c = 10.0
    lat = np.diag([a, a, c])
    xyz = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=np.float64)
    z_ion = np.array([1.0, -1.0], dtype=np.float64)
    q_barn = np.array([0.1, -0.05], dtype=np.float64)

    res = gipaw.efg(lat, xyz, z_ion, q_nuc_barn=q_barn)
    assert np.max(np.abs(res.trace)) < 1e-12
    assert np.all(np.abs(res.v_zz) > 1e-3)
    assert np.max(np.abs(res.eta_q)) < 1e-10
    for i in range(2):
        assert np.allclose(res.tensors[i], res.tensors[i].T, atol=1e-14)
        assert abs(res.eigvals[i, 2]) >= abs(res.eigvals[i, 1]) - 1e-14
        assert abs(res.eigvals[i, 1]) >= abs(res.eigvals[i, 0]) - 1e-14
        assert res.cq_mhz[i] == pytest.approx(res.cq_au[i] * AU_MHZ, rel=1e-12)
        expected_mhz = 234.96477 * q_barn[i] * res.v_zz[i]
        assert res.cq_mhz[i] == pytest.approx(expected_mhz, rel=1e-5)


def test_efg_ewald_alpha_invariance() -> None:
    lat = np.array(
        [[8.2, 0.4, 0.1], [0.2, 7.6, 0.3], [0.1, -0.2, 9.5]], dtype=np.float64
    )
    xyz = np.array(
        [[0.5, 0.7, 0.3], [4.1, 3.2, 5.1], [2.0, 5.8, 7.4]], dtype=np.float64
    )
    z_ion = np.array([2.0, -1.0, -1.0], dtype=np.float64)

    r_ref = gipaw.efg(lat, xyz, z_ion, cfg=gipaw.GipawConfig(ewald_alpha=0.5))
    for alpha in (0.3, 0.7, 1.0):
        r_cur = gipaw.efg(lat, xyz, z_ion, cfg=gipaw.GipawConfig(ewald_alpha=alpha))
        assert np.max(np.abs(r_cur.tensors - r_ref.tensors)) < 1e-9
        assert np.max(np.abs(r_cur.trace)) < 1e-12


def test_efg_val_fft_paw() -> None:
    lat = np.diag([8.0, 8.0, 10.0])
    xyz = np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 5.0]], dtype=np.float64)
    z_ion = np.array([1.0, -1.0], dtype=np.float64)
    nx, ny, nz = 8, 8, 8
    gx = np.linspace(0.0, 8.0, nx, endpoint=False)
    gy = np.linspace(0.0, 8.0, ny, endpoint=False)
    gz = np.linspace(0.0, 10.0, nz, endpoint=False)
    _xx, _yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    rho = 0.01 * np.cos(2.0 * math.pi * zz / 10.0) + 0.02
    v_paw = np.zeros((2, 3, 3), dtype=np.float64)
    v_paw[0] = np.diag([-0.1, -0.1, 0.2])

    res = gipaw.efg(lat, xyz, z_ion, rho_val=rho, v_paw=v_paw)
    assert np.max(np.abs(res.trace)) < 1e-12
    assert np.allclose(
        res.tensors, res.tensors_ion + res.tensors_val + res.tensors_paw, atol=1e-12
    )
    assert abs(res.tensors_val[0, 2, 2]) > 1e-4
    assert np.allclose(res.tensors_paw[0], v_paw[0], atol=1e-12)


def test_gipaw_nmr_gauge_invariants() -> None:
    lat = np.diag([8.0, 9.0, 10.0])
    z = np.array([6, 8], dtype=np.int32)
    nk, nb = 2, 3
    wgt = np.array([0.5, 0.5], dtype=np.float64)
    eig = np.array([[-0.5, -0.2, 0.4], [-0.45, -0.15, 0.45]], dtype=np.float64)
    occ = np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0]], dtype=np.float64)

    rng = np.random.default_rng(42)
    v_raw = rng.normal(size=(nk, 3, nb, nb)) + 1j * rng.normal(size=(nk, 3, nb, nb))
    v_mat = 0.5 * (v_raw + np.swapaxes(v_raw.conj(), -1, -2))
    h_raw = rng.normal(size=(2, nk, 3, nb, nb)) + 1j * rng.normal(
        size=(2, nk, 3, nb, nb)
    )
    h_pso = 0.5 * (h_raw + np.swapaxes(h_raw.conj(), -1, -2))

    res0 = gipaw.nmr(lat, z, wgt, eig, occ, v_mat, h_pso)
    assert np.allclose(
        res0.sigma, res0.sigma_dia + res0.sigma_para + res0.sigma_macro, atol=1e-12
    )
    assert np.all(res0.span >= 0.0)
    assert np.all((res0.eta >= 0.0) & (res0.eta <= 1.0))
    assert np.all((res0.skew >= -1.0) & (res0.skew <= 1.0))

    phases = np.exp(1j * rng.uniform(-math.pi, math.pi, size=(nk, nb)))
    v_g = v_mat * phases[:, None, :, None].conj() * phases[:, None, None, :]
    h_g = h_pso * phases[None, :, None, :, None].conj() * phases[None, :, None, None, :]
    res1 = gipaw.nmr(lat, z, wgt, eig, occ, v_g, h_g)
    assert np.max(np.abs(res1.sigma - res0.sigma)) < 1e-10
    assert np.max(np.abs(res1.chi0 - res0.chi0)) < 1e-14


def test_gipaw_nmr_pbc_cubic_translation() -> None:
    a = 4.08
    cell0 = Cell(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.5 * a, 0.5 * a, 0.5 * a))],
        a=np.diag([a, a, a]),
        basis="sto-3g",
        unit="Angstrom",
    ).build()
    res0 = gipaw.nmr_pbc(cell0, nk=(2, 2, 2))
    assert np.allclose(
        res0.sigma, res0.sigma_dia + res0.sigma_para + res0.sigma_macro, atol=1e-10
    )
    for i in range(2):
        assert res0.span[i] < 1e-8
        assert res0.sigma[i, 0, 0] == pytest.approx(res0.sigma[i, 1, 1], abs=1e-8)
        assert res0.sigma[i, 1, 1] == pytest.approx(res0.sigma[i, 2, 2], abs=1e-8)
        off = res0.sigma[i] - np.diag(np.diag(res0.sigma[i]))
        assert np.max(np.abs(off)) < 1e-8

    shift = np.array([0.37, -0.81, 1.13])
    cell1 = Cell(
        atom=[("Li", tuple(shift)), ("H", tuple(shift + 0.5 * a))],
        a=np.diag([a, a, a]),
        basis="sto-3g",
        unit="Angstrom",
    ).build()
    res1 = gipaw.nmr_pbc(cell1, nk=(2, 2, 2))
    assert np.max(np.abs(res1.sigma - res0.sigma)) < 1e-8


def test_eels_twoband_plasmon_fsum() -> None:
    volume = 100.0
    q_val = 0.05
    q_vec = np.array([q_val, 0.0, 0.0], dtype=np.float64)
    delta = 0.25
    omega_p = 0.40
    # Match exact 2-band oscillator strength: 8*pi*f*delta*|M|^2 / (q^2 * vol) = omega_p^2
    occ_val = 2.0
    m_sq = (omega_p**2) * (q_val**2) * volume / (8.0 * math.pi * occ_val * delta)
    m_kq = np.zeros((1, 2, 2), dtype=np.complex128)
    m_kq[0, 0, 1] = math.sqrt(m_sq)
    m_kq[0, 1, 0] = math.sqrt(m_sq)

    omega = np.linspace(0.0, 4.0, 4096, dtype=np.float64)
    cfg = gipaw.GipawConfig(eta=0.01)
    res = gipaw.eels(
        volume,
        q_vec,
        np.array([1.0]),
        np.array([[0.0, delta]]),
        np.array([[0.0, delta]]),
        np.array([[occ_val, 0.0]]),
        np.array([[occ_val, 0.0]]),
        m_kq,
        omega=omega,
        cfg=cfg,
    )
    assert np.all(res.loss >= 0.0)
    expected_peak = math.sqrt(delta**2 + omega_p**2)
    assert res.omega_peak == pytest.approx(expected_peak, abs=5e-3)
    expected_fsum = 0.5 * math.pi * (omega_p**2)
    assert res.f_sum_loss == pytest.approx(expected_fsum, rel=0.02)
    assert res.f_sum_eps == pytest.approx(expected_fsum, rel=0.02)
    assert res.omega_p_eff == pytest.approx(omega_p, rel=0.02)

    # Kramers-Kronig check at omega = 0: Re[eps(0)] - 1 = (2/pi) int Im[eps(w)] / w dw
    w_pos = omega[1:]
    kk_rhs = (2.0 / math.pi) * np.trapezoid(res.eps.imag[1:] / w_pos, w_pos)
    assert res.eps.real[0] - 1.0 == pytest.approx(kk_rhs, rel=0.02)


def test_eels_lindhard_plasmon() -> None:
    n0 = 0.02
    omega_p = math.sqrt(4.0 * math.pi * n0)
    omega = np.linspace(0.0, 3.0, 2048, dtype=np.float64)
    res = gipaw.eels_lindhard(n0, 0.05, omega=omega, cfg=gipaw.GipawConfig(eta=0.01))
    assert np.all(res.loss >= 0.0)
    assert res.omega_peak == pytest.approx(omega_p, rel=0.03)
    assert res.omega_p_eff == pytest.approx(omega_p, rel=0.03)


def test_scat_xray_neutron_gr_peaks() -> None:
    assert gipaw.xray_ff(8, 0.0) == pytest.approx(8.0, abs=0.02)
    assert gipaw.xray_ff(14, 0.0) == pytest.approx(14.0, abs=0.02)
    assert gipaw.xray_ff(14, 5.0) < gipaw.xray_ff(14, 0.0)
    assert gipaw.neutron_b(1) < 0.0
    assert gipaw.neutron_b(14) > 0.0

    # Isolated H2O: O-H = 0.958 A, H-H = 1.515 A
    theta = math.radians(104.5 / 2.0)
    r_oh = 0.958
    xyz_h2o_ang = np.array(
        [
            [0.0, 0.0, 0.0],
            [r_oh * math.sin(theta), r_oh * math.cos(theta), 0.0],
            [-r_oh * math.sin(theta), r_oh * math.cos(theta), 0.0],
        ],
        dtype=np.float64,
    )
    r_hh = float(np.linalg.norm(xyz_h2o_ang[1] - xyz_h2o_ang[2]))
    q_grid = np.linspace(0.0, 32.0, 1024, dtype=np.float64)
    r_grid = np.linspace(0.2, 8.0, 1024, dtype=np.float64)
    res_h2o = gipaw.scat(
        [8, 1, 1], xyz_h2o_ang / BOHR, mode="xray", q_grid=q_grid, r_grid=r_grid
    )
    assert abs(_peak_near(res_h2o.r_ang, res_h2o.g_r, r_oh) - r_oh) < 0.02
    res_h2o_n = gipaw.scat(
        [8, 1, 1], xyz_h2o_ang / BOHR, mode="neutron", q_grid=q_grid, r_grid=r_grid
    )
    assert abs(_peak_near(res_h2o_n.r_ang, -res_h2o_n.g_r, r_oh) - r_oh) < 0.02
    assert abs(_peak_near(res_h2o_n.r_ang, res_h2o_n.g_r, r_hh) - r_hh) < 0.02

    # Periodic Si diamond: a = 5.431 A, nearest Si-Si = a*sqrt(3)/4 = 2.352 A
    a_si_ang = 5.431
    lat_si_bohr = (0.5 * a_si_ang / BOHR) * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    xyz_si_bohr = np.array(
        [[0.0, 0.0, 0.0], [0.25 * a_si_ang / BOHR] * 3], dtype=np.float64
    )
    d_si_nn = a_si_ang * math.sqrt(3.0) / 4.0
    res_si = gipaw.scat(
        [14, 14],
        xyz_si_bohr,
        a_lat=lat_si_bohr,
        mode="neutron",
        q_grid=q_grid,
        r_grid=r_grid,
    )
    assert abs(_peak_near(res_si.r_ang, res_si.g_r, d_si_nn) - d_si_nn) < 0.02

    # Periodic LiH rocksalt: a = 4.08 A, nearest Li-H = 2.04 A, next = 2.885 A
    a_lih_ang = 4.08
    lat_lih_bohr = (0.5 * a_lih_ang / BOHR) * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    xyz_lih_bohr = np.array(
        [[0.0, 0.0, 0.0], [0.5 * a_lih_ang / BOHR, 0.0, 0.0]], dtype=np.float64
    )
    res_lih = gipaw.scat(
        [3, 1],
        xyz_lih_bohr,
        a_lat=lat_lih_bohr,
        mode="xray",
        q_grid=q_grid,
        r_grid=r_grid,
    )
    assert (
        abs(_peak_near(res_lih.r_ang, res_lih.g_r, 0.5 * a_lih_ang) - 0.5 * a_lih_ang)
        < 0.02
    )


def test_gipaw_validation() -> None:
    with pytest.raises(GDFTValidationError):
        gipaw.efg(np.eye(2), np.zeros((1, 3)), [1.0])
    with pytest.raises(GDFTValidationError):
        gipaw.scat([1], np.zeros((1, 3)), mode="gamma")
