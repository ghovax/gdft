"""In-memory verification tests for native C11 anharmonic phonons, SSCHA, and EPW / Migdal-Eliashberg."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gdft import _units as units
from gdft.errors import GDFTValidationError
from gdft.pbc import anharm


def test_cfg_defaults() -> None:
    cfg = anharm.AnharmConfig()
    assert cfg.temp_k == 300.0
    assert cfg.smear == 1e-3
    assert cfg.sscha_samples == 256
    assert cfg.sscha_max_iter == 64
    assert cfg.sscha_tol == 1e-6
    assert cfg.sscha_step == 0.25
    assert cfg.mu_star == 0.1
    assert cfg.n_matsubara == 64
    assert cfg.me_tol == 1e-8
    assert cfg.seed == 42
    assert cfg.nthreads == 0
    assert cfg.exp_clamp == 512.0
    assert cfg.delta_init == 1e-3
    assert cfg.taylor_cut == 1e-4
    assert cfg.deg_cut == 1e-10
    assert cfg.diag_floor == 1e-6


def test_fc3_asr() -> None:
    rng = np.random.default_rng(7)
    n_atom = 4
    ii, ij, ik = [], [], []
    for a in range(n_atom):
        for b in range(n_atom):
            for c in range(n_atom):
                ii.append(a)
                ij.append(b)
                ik.append(c)
    ii_a = np.array(ii, dtype=np.int32)
    ij_a = np.array(ij, dtype=np.int32)
    ik_a = np.array(ik, dtype=np.int32)
    raw = rng.normal(size=(ii_a.size, 3, 3, 3))

    proj, res = anharm.fc3_asr(ii_a, ij_a, ik_a, raw, sym=False)
    assert proj.shape == raw.shape
    assert res < 1e-12
    for a in range(n_atom):
        for b in range(n_atom):
            mask = (ii_a == a) & (ij_a == b)
            assert np.max(np.abs(proj[mask].sum(axis=0))) < 1e-12

    proj_s, res_s = anharm.fc3_asr(ii_a, ij_a, ik_a, raw, sym=True)
    assert res_s < 1e-12
    for a in range(n_atom):
        for b in range(n_atom):
            assert np.max(np.abs(proj_s[(ii_a == a) & (ij_a == b)].sum(axis=0))) < 1e-12
            assert np.max(np.abs(proj_s[(ii_a == a) & (ik_a == b)].sum(axis=0))) < 1e-11
            assert np.max(np.abs(proj_s[(ij_a == a) & (ik_a == b)].sum(axis=0))) < 1e-11


def test_fc3_asr_sparse_sym() -> None:
    rng = np.random.default_rng(23)
    n_atom = 6
    ii, ij, ik = [], [], []
    for a in range(n_atom):
        for b in range(n_atom):
            if abs(a - b) > 2:
                continue
            for c in range(n_atom):
                if abs(a - c) <= 2 and abs(b - c) <= 2:
                    ii.append(a)
                    ij.append(b)
                    ik.append(c)
    ii_a = np.array(ii, dtype=np.int32)
    ij_a = np.array(ij, dtype=np.int32)
    ik_a = np.array(ik, dtype=np.int32)
    raw = rng.normal(size=(ii_a.size, 3, 3, 3))

    proj, res = anharm.fc3_asr(ii_a, ij_a, ik_a, raw, sym=True)
    assert res < 1e-10
    max_ij = 0.0
    max_ik = 0.0
    max_jk = 0.0
    for a in range(n_atom):
        for b in range(n_atom):
            m_ij = (ii_a == a) & (ij_a == b)
            if np.any(m_ij):
                max_ij = max(max_ij, float(np.max(np.abs(proj[m_ij].sum(axis=0)))))
            m_ik = (ii_a == a) & (ik_a == b)
            if np.any(m_ik):
                max_ik = max(max_ik, float(np.max(np.abs(proj[m_ik].sum(axis=0)))))
            m_jk = (ij_a == a) & (ik_a == b)
            if np.any(m_jk):
                max_jk = max(max_jk, float(np.max(np.abs(proj[m_jk].sum(axis=0)))))
    assert max_ij < 1e-10
    assert max_ik < 1e-10
    assert max_jk < 1e-10
    assert abs(res - max(max_ij, max_ik, max_jk)) < 1e-14


def test_fc4_asr() -> None:
    rng = np.random.default_rng(11)
    n_atom = 3
    ii, ij, ik, il = [], [], [], []
    for a in range(n_atom):
        for b in range(n_atom):
            for c in range(n_atom):
                for d in range(n_atom):
                    ii.append(a)
                    ij.append(b)
                    ik.append(c)
                    il.append(d)
    ii_a = np.array(ii, dtype=np.int32)
    ij_a = np.array(ij, dtype=np.int32)
    ik_a = np.array(ik, dtype=np.int32)
    il_a = np.array(il, dtype=np.int32)
    raw = rng.normal(size=(ii_a.size, 3, 3, 3, 3))

    proj, res = anharm.fc4_asr(ii_a, ij_a, ik_a, il_a, raw)
    assert proj.shape == raw.shape
    assert res < 1e-12
    for a in range(n_atom):
        for b in range(n_atom):
            for c in range(n_atom):
                mask = (ii_a == a) & (ij_a == b) & (ik_a == c)
                assert np.max(np.abs(proj[mask].sum(axis=0))) < 1e-12


def test_gruneisen_asr_invariance() -> None:
    masses = np.array([28.0 * units.AMU_ME], dtype=np.float64)
    ii = np.array([0, 0, 0], dtype=np.int32)
    ij = np.array([0, 0, 0], dtype=np.int32)
    ik = np.array([0, 0, 0], dtype=np.int32)
    a0 = 5.0
    r_j = np.array([[0.0, 0.0, 0.0], [a0, 0.0, 0.0], [-a0, 0.0, 0.0]])
    r_k = np.array([[0.0, 0.0, 0.0], [a0, 0.0, 0.0], [-a0, 0.0, 0.0]])
    fc3_raw = np.zeros((3, 3, 3, 3), dtype=np.float64)
    fc3_raw[1, 0, 0, 0] = -0.05
    fc3_raw[2, 0, 0, 0] = 0.05
    fc3, res = anharm.fc3_asr(ii, ij, ik, fc3_raw)
    assert res < 1e-12

    qpts = np.array([[0.1, 0.0, 0.0], [0.25, 0.0, 0.0]])
    omega = np.array([[0.002, 0.002, 0.002], [0.004, 0.004, 0.004]])
    evec = np.broadcast_to(np.eye(3, dtype=np.complex128), (2, 3, 3)).copy()

    gam = anharm.gruneisen(masses, ii, ij, r_j, r_k, fc3, qpts, omega, evec)
    # Verify exact analytical value for mode 0 (x-polarized)
    for iq in range(2):
        q = qpts[iq, 0]
        num = (-0.05) * np.cos(q * a0) * a0 + (0.05) * np.cos(-q * a0) * (-a0)
        ref = -num / (6.0 * omega[iq, 0] ** 2 * masses[0])
        assert abs(gam[iq, 0] - ref) < 1e-12

    # Shift r_k by an arbitrary constant vector; ASR guarantees invariance
    gam_shift = anharm.gruneisen(
        masses, ii, ij, r_j, r_k + np.array([3.7, -2.1, 4.4]), fc3, qpts, omega, evec
    )
    assert np.max(np.abs(gam - gam_shift)) < 1e-12


def test_linewidth_kappa_high_t() -> None:
    masses = np.array([12.0 * units.AMU_ME], dtype=np.float64)
    a0 = 4.5
    ii = np.array([0, 0, 0], dtype=np.int32)
    ij = np.array([0, 0, 0], dtype=np.int32)
    ik = np.array([0, 0, 0], dtype=np.int32)
    r_j = np.array([[0.0, 0.0, 0.0], [a0, 0.0, 0.0], [-a0, 0.0, 0.0]])
    r_k = np.array([[0.0, 0.0, 0.0], [-a0, 0.0, 0.0], [a0, 0.0, 0.0]])
    fc3_raw = np.zeros((3, 3, 3, 3), dtype=np.float64)
    rng = np.random.default_rng(19)
    fc3_raw[:] = rng.normal(scale=0.04, size=(3, 3, 3, 3))
    fc3, _ = anharm.fc3_asr(ii, ij, ik, fc3_raw)

    nq = 6
    q_idx = np.arange(nq)
    qpts = np.zeros((nq, 3), dtype=np.float64)
    qpts[:, 0] = (2.0 * np.pi / (nq * a0)) * q_idx
    q_sub = (q_idx[:, None] - q_idx[None, :]) % nq
    q_add = (q_idx[:, None] + q_idx[None, :]) % nq

    # Acoustic-like dispersion with non-zero velocities
    om_base = 0.0012 * np.abs(np.sin(0.5 * qpts[:, 0] * a0)) + 0.0004
    omega = np.stack([om_base, 1.3 * om_base, 1.7 * om_base], axis=1)
    evec = np.broadcast_to(np.eye(3, dtype=np.complex128), (nq, 3, 3)).copy()
    vel = np.zeros((nq, 3, 3), dtype=np.float64)
    for iq in range(nq):
        vel[iq, 0] = [0.003, 0.0005, 0.0]
        vel[iq, 1] = [0.0005, 0.0025, 0.0003]
        vel[iq, 2] = [0.0, 0.0003, 0.002]

    cfg_lo = anharm.AnharmConfig(temp_k=2000.0, smear=4e-4)
    cfg_hi = anharm.AnharmConfig(temp_k=4000.0, smear=4e-4)
    lw_lo = anharm.linewidth(
        masses, ii, ij, ik, r_j, r_k, fc3, qpts, q_sub, q_add, omega, evec, cfg=cfg_lo
    )
    lw_hi = anharm.linewidth(
        masses, ii, ij, ik, r_j, r_k, fc3, qpts, q_sub, q_add, omega, evec, cfg=cfg_hi
    )
    assert np.all(lw_lo > 0.0)
    assert np.all(lw_hi > lw_lo)

    kap_lo = anharm.kappa_rta(100.0, omega, vel, lw_lo, cfg=cfg_lo)
    kap_hi = anharm.kappa_rta(100.0, omega, vel, lw_hi, cfg=cfg_hi)
    assert np.allclose(kap_lo, kap_lo.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(kap_lo) > 0.0)

    # High-T 1/T scaling: kappa(2T) / kappa(T) -> 0.5
    ratio = np.trace(kap_hi) / np.trace(kap_lo)
    assert abs(ratio - 0.5) < 0.02

    kap_si = anharm.kappa_rta(100.0, omega, vel, lw_lo, cfg=cfg_lo, si=True)
    assert np.allclose(kap_si, kap_lo * anharm.AU_KAPPA_WMK, rtol=1e-12)


def test_linewidth_coalescence_interference() -> None:
    masses = np.array([1.0], dtype=np.float64)
    q_idx = np.arange(3)
    qpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0 * np.pi / 3.0, 0.0, 0.0],
            [-2.0 * np.pi / 3.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q_sub = (q_idx[:, None] - q_idx[None, :]) % 3
    q_add = (q_idx[:, None] + q_idx[None, :]) % 3
    omega = np.array(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float64
    )
    cfg = anharm.AnharmConfig(temp_k=1000.0, smear=1e-4, smear_kind=anharm.SMEAR_GAUSS)

    ii = np.zeros(3, dtype=np.int32)
    ij = np.zeros(3, dtype=np.int32)
    ik = np.zeros(3, dtype=np.int32)
    r_j = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64
    )
    r_k = r_j.copy()
    fc3_phase = np.zeros((3, 3, 3, 3), dtype=np.float64)
    fc3_phase[:, 0, 0, 0] = 0.1
    evec_id = np.broadcast_to(np.eye(3, dtype=np.complex128), (3, 3, 3)).copy()
    lw_phase = anharm.linewidth(
        masses,
        ii,
        ij,
        ik,
        r_j,
        r_k,
        fc3_phase,
        qpts,
        q_sub,
        q_add,
        omega,
        evec_id,
        cfg=cfg,
    )
    assert lw_phase[1, 0] < 1e-12

    ii1 = np.zeros(1, dtype=np.int32)
    r0 = np.zeros((1, 3), dtype=np.float64)
    fc3_conj = np.zeros((1, 3, 3, 3), dtype=np.float64)
    fc3_conj[0, 0, 0, 0] = 0.1
    fc3_conj[0, 0, 1, 1] = -0.1
    evec_c = np.broadcast_to(np.eye(3, dtype=np.complex128), (3, 3, 3)).copy()
    inv_s2 = 1.0 / math.sqrt(2.0)
    evec_c[1, 0] = [inv_s2, 1j * inv_s2, 0.0]
    evec_c[2, 0] = [inv_s2, 1j * inv_s2, 0.0]
    lw_conj = anharm.linewidth(
        masses,
        ii1,
        ii1,
        ii1,
        r0,
        r0,
        fc3_conj,
        qpts,
        q_sub,
        q_add,
        omega,
        evec_c,
        cfg=cfg,
    )
    assert lw_conj[1, 0] < 1e-12


def test_sscha_harmonic_exact() -> None:
    mass = np.array([1.0], dtype=np.float64)
    w0 = 0.01
    k0 = mass[0] * w0 * w0

    def harmonic_fn(pos: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(pos[0])
        return 0.5 * k0 * x * x, np.array([-k0 * x], dtype=np.float64)

    cfg = anharm.AnharmConfig(
        temp_k=0.0,
        sscha_samples=64,
        sscha_max_iter=64,
        sscha_tol=1e-13,
        sscha_step=0.5,
        seed=7,
    )
    res = anharm.sscha_solve(
        mass,
        np.array([0.0]),
        np.array([[1.4 * k0]]),
        harmonic_fn,
        fix_centroid=True,
        cfg=cfg,
    )
    assert res.converged
    assert abs(res.omega[0] - w0) < 1e-12
    assert abs(res.free_energy - 0.5 * w0) < 1e-12


def _exact_quartic_omega(m: float, w0: float, lam: float, temp_k: float) -> float:
    kbt = temp_k / units.AU_KELVIN
    w = w0
    for _ in range(200):
        nb = 0.0 if kbt <= 0.0 else 1.0 / math.expm1(w / kbt)
        x2 = (0.5 / (m * w)) * (1.0 + 2.0 * nb)
        w = math.sqrt(w0 * w0 + (3.0 * lam / m) * x2)
    return w


@pytest.mark.parametrize("temp_k", [0.0, 3000.0])
def test_sscha_quartic_oracle(temp_k: float) -> None:
    m = 1.0
    w0 = 0.005
    lam = 1e-6
    w_ref = _exact_quartic_omega(m, w0, lam, temp_k)

    def quartic_3d(pos: np.ndarray) -> tuple[float, np.ndarray]:
        e = float(np.sum(0.5 * m * w0 * w0 * pos * pos + 0.25 * lam * pos**4))
        f = -(m * w0 * w0 * pos + lam * pos**3)
        return e, f

    masses = np.array([m, m, m], dtype=np.float64)
    cent = np.zeros(3, dtype=np.float64)
    phi0 = np.diag([m * w0 * w0] * 3)
    cfg = anharm.AnharmConfig(
        temp_k=temp_k,
        sscha_samples=4096,
        sscha_max_iter=64,
        sscha_tol=1e-8,
        sscha_step=0.5,
        seed=123,
    )
    res = anharm.sscha_solve(masses, cent, phi0, quartic_3d, fix_centroid=True, cfg=cfg)
    assert res.converged
    assert np.all(res.omega > w0)
    assert np.max(np.abs(res.omega - w_ref) / w_ref) < 0.025
    assert abs(float(np.mean(res.omega)) - w_ref) / w_ref < 0.01


def test_sscha_grad() -> None:
    masses = np.array([2.0, 3.0], dtype=np.float64)
    cent = np.array([0.1, -0.2], dtype=np.float64)
    phi = np.array([[0.04, 0.005], [0.005, 0.09]], dtype=np.float64)
    cfg = anharm.AnharmConfig(temp_k=300.0, sscha_samples=128, seed=99)
    om1, u1, p1 = anharm.sscha_sample(masses, cent, phi, cfg=cfg)
    om2, u2, p2 = anharm.sscha_sample(masses, cent, phi, cfg=cfg)
    assert np.array_equal(om1, om2)
    assert np.array_equal(u1, u2)
    assert np.array_equal(p1, p2)
    # Antithetic pairing guarantees zero sample mean
    assert np.max(np.abs(u1.mean(axis=0))) < 1e-15

    # Exact zero residual when true potential equals auxiliary harmonic potential
    energies = 0.5 * np.einsum("si,ij,sj->s", u1, phi, u1)
    forces = -(u1 @ phi.T)
    fe, g_cent, g_phi, dphi = anharm.sscha_eval(
        masses, phi, u1, energies, forces, cfg=cfg
    )
    assert np.isfinite(fe)
    assert np.max(np.abs(g_cent)) < 1e-14
    assert np.max(np.abs(g_phi)) < 1e-14
    assert np.max(np.abs(dphi)) < 1e-14


def test_epw_interp_coarse_exact() -> None:
    rng = np.random.default_rng(23)
    nk, nq = 2, 2
    n_w, n_p = 2, 3
    grid_k = np.array([[ix / nk, iy / nk, 0.0] for ix in range(nk) for iy in range(nk)])
    grid_q = np.array([[ix / nq, iy / nq, 0.0] for ix in range(nq) for iy in range(nq)])

    # Build sparse real-space g(R_e, R_p) on 2x2x1 lattice
    re_list, rp_list, im_l, in_l, ip_l, gr_l = [], [], [], [], [], []
    for rex in range(nk):
        for rey in range(nk):
            for rpx in range(nq):
                for rpy in range(nq):
                    for m in range(n_w):
                        for n in range(n_w):
                            for p in range(n_p):
                                re_list.append([float(rex), float(rey), 0.0])
                                rp_list.append([float(rpx), float(rpy), 0.0])
                                im_l.append(m)
                                in_l.append(n)
                                ip_l.append(p)
                                gr_l.append(complex(rng.normal(), rng.normal()))
    re_vec = np.array(re_list)
    rp_vec = np.array(rp_list)
    im_a = np.array(im_l, dtype=np.int32)
    in_a = np.array(in_l, dtype=np.int32)
    ip_a = np.array(ip_l, dtype=np.int32)
    g_r = np.array(gr_l, dtype=np.complex128)

    k_pairs = np.repeat(grid_k, grid_q.shape[0], axis=0)
    q_pairs = np.tile(grid_q, (grid_k.shape[0], 1))
    n_kq = k_pairs.shape[0]

    # Exact direct Fourier reference at all coarse (k, q)
    g_ref = np.zeros((n_kq, n_w, n_w, n_p), dtype=np.complex128)
    for ikq in range(n_kq):
        phase = np.exp(
            1j * 2.0 * np.pi * (re_vec @ k_pairs[ikq] + rp_vec @ q_pairs[ikq])
        )
        for e in range(g_r.size):
            g_ref[ikq, im_a[e], in_a[e], ip_a[e]] += phase[e] * g_r[e]

    g_int = anharm.epw_interp(
        n_w, n_p, re_vec, rp_vec, im_a, in_a, ip_a, g_r, k_pairs, q_pairs
    )
    assert np.max(np.abs(g_int - g_ref)) < 1e-12

    # Verify unitary gauge rotation matches direct contraction
    u_k = np.empty((n_kq, n_w, n_w), dtype=np.complex128)
    u_kq = np.empty((n_kq, n_w, n_w), dtype=np.complex128)
    u_q = np.empty((n_kq, n_p, n_p), dtype=np.complex128)
    for ikq in range(n_kq):
        q1, _ = np.linalg.qr(
            rng.normal(size=(n_w, n_w)) + 1j * rng.normal(size=(n_w, n_w))
        )
        q2, _ = np.linalg.qr(
            rng.normal(size=(n_w, n_w)) + 1j * rng.normal(size=(n_w, n_w))
        )
        q3, _ = np.linalg.qr(
            rng.normal(size=(n_p, n_p)) + 1j * rng.normal(size=(n_p, n_p))
        )
        u_k[ikq], u_kq[ikq], u_q[ikq] = q1, q2, q3

    g_rot = anharm.epw_interp(
        n_w,
        n_p,
        re_vec,
        rp_vec,
        im_a,
        in_a,
        ip_a,
        g_r,
        k_pairs,
        q_pairs,
        u_k=u_k,
        u_kq=u_kq,
        u_q=u_q,
    )
    g_rot_ref = np.einsum("sij,sikp,skl,spq->sjlq", u_kq.conj(), g_ref, u_k, u_q)
    assert np.max(np.abs(g_rot - g_rot_ref)) < 1e-12


def test_a2f_tc() -> None:
    lam_ref = 1.2
    w_e = 0.001  # ~315.8 K
    mu_star = 0.1
    sig = 5e-6
    w_grid = np.linspace(1e-5, 0.003, 16001)
    a2f = (0.5 * lam_ref * w_e) * (
        np.exp(-0.5 * ((w_grid - w_e) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
    )

    cfg = anharm.AnharmConfig(mu_star=mu_star)
    res = anharm.tc_allen_dynes(w_grid, a2f, cfg=cfg)
    assert abs(res.lam - lam_ref) / lam_ref < 1e-4
    assert abs(res.omega_log - w_e) / w_e < 1e-4
    assert abs(res.omega_2 - w_e) / w_e < 1e-4

    # Exact Allen-Dynes / McMillan formulas evaluated at computed moments
    tc_mcm_ref = (res.omega_log / 1.20) * math.exp(
        -1.04 * (1.0 + res.lam) / (res.lam - mu_star * (1.0 + 0.62 * res.lam))
    )
    l1 = 2.46 * (1.0 + 3.8 * mu_star)
    l2 = 1.82 * (1.0 + 6.3 * mu_star) * (res.omega_2 / res.omega_log)
    f1 = (1.0 + (res.lam / l1) ** 1.5) ** (1.0 / 3.0)
    f2 = 1.0 + ((res.omega_2 / res.omega_log - 1.0) * res.lam**2) / (res.lam**2 + l2**2)
    tc_ad_ref = f1 * f2 * tc_mcm_ref * units.AU_KELVIN
    assert abs(res.tc_mcmillan_k - tc_mcm_ref * units.AU_KELVIN) < 1e-10
    assert abs(res.tc_ad_k - tc_ad_ref) < 1e-10

    # Also verify eliashberg_a2f kernel produces expected lambda on a single-mode Fermi-surface sample
    eig_k = np.array([[0.0]])
    eig_kq = np.array([[0.0]])
    omega_q = np.array([[w_e]])
    dos_ef = 1.0
    sig_el = 1e-3
    d0 = 1.0 / (sig_el * math.sqrt(2.0 * math.pi))
    g_val = math.sqrt((lam_ref * w_e * dos_ef) / (d0 * d0))
    g_kq = np.array([[[[g_val + 0j]]]], dtype=np.complex128)
    cfg_a2f = anharm.AnharmConfig(smear=sig, mu_star=mu_star)
    a2f_k = anharm.eliashberg_a2f(
        eig_k, eig_kq, omega_q, g_kq, 0.0, dos_ef, w_grid, smear_el=sig_el, cfg=cfg_a2f
    )
    res_k = anharm.tc_allen_dynes(w_grid, a2f_k, cfg=cfg_a2f)
    assert abs(res_k.lam - lam_ref) / lam_ref < 1e-4


def test_eliashberg_gap_transition() -> None:
    lam_ref = 1.2
    w_e = 0.001
    sig = 2e-5
    w_grid = np.linspace(1e-5, 0.003, 2001)
    a2f = (0.5 * lam_ref * w_e) * (
        np.exp(-0.5 * ((w_grid - w_e) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
    )

    tc_info = anharm.tc_allen_dynes(w_grid, a2f, cfg=anharm.AnharmConfig(mu_star=0.1))
    assert tc_info.tc_ad_k > 15.0

    # Well below T_c: finite positive gap Delta(i*omega_0) > 0 and Z(i*omega_0) > 1
    cfg_below = anharm.AnharmConfig(
        temp_k=0.3 * tc_info.tc_ad_k, mu_star=0.1, n_matsubara=64, me_tol=1e-10
    )
    sol_below = anharm.eliashberg_solve(w_grid, a2f, delta_init=2e-4, cfg=cfg_below)
    assert sol_below.converged
    assert sol_below.z_n[0] > 1.5
    assert sol_below.delta_n[0] > 1e-5
    assert sol_below.delta_n[0] > sol_below.delta_n[-1]

    # Well above T_c: gap vanishes
    cfg_above = anharm.AnharmConfig(
        temp_k=2.0 * tc_info.tc_ad_k,
        mu_star=0.1,
        n_matsubara=64,
        me_tol=1e-10,
        me_max_iter=512,
    )
    sol_above = anharm.eliashberg_solve(w_grid, a2f, delta_init=2e-4, cfg=cfg_above)
    assert sol_above.converged
    assert abs(sol_above.delta_n[0]) < 1e-7


def test_validation_errors() -> None:
    with pytest.raises(GDFTValidationError):
        anharm.kappa_rta(
            10.0, np.array([1.0, 2.0]), np.zeros((2, 1, 3)), np.ones((2, 1))
        )
    with pytest.raises(GDFTValidationError):
        anharm.kappa_rta(-1.0, np.ones((1, 1)), np.ones((1, 1, 3)), np.ones((1, 1)))
    with pytest.raises(GDFTValidationError):
        anharm.eliashberg_solve(
            np.array([0.001, 0.002]),
            np.array([0.1, 0.1]),
            cfg=anharm.AnharmConfig(temp_k=0.0),
        )
