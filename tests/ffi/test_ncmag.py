"""In-memory physics tests for native C11 periodic non-collinear magnetism kernels."""

from __future__ import annotations

import numpy as np
import pytest
from gdft.pbc import ncmag

_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _p_shell_ang_mom() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return real-harmonic (px, py, pz) angular momentum matrices (Lx, Ly, Lz)."""
    lx = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0j], [0.0, 1.0j, 0.0]], dtype=np.complex128
    )
    ly = np.array(
        [[0.0, 0.0, 1.0j], [0.0, 0.0, 0.0], [-1.0j, 0.0, 0.0]], dtype=np.complex128
    )
    lz = np.array(
        [[0.0, -1.0j, 0.0], [1.0j, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.complex128
    )
    return lx, ly, lz


def _rot_mat(theta: float, phi: float) -> np.ndarray:
    """Return 3x3 SO(3) rotation mapping +z to (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))."""
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
    return rz @ ry


def _chain_h0_r(t_hop: float, eps0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D nearest-neighbor tight-binding H0(R) and R vectors."""
    r_vec = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int32)
    h0_r = np.zeros((3, 1, 1), dtype=np.complex128)
    h0_r[0, 0, 0] = eps0
    h0_r[1, 0, 0] = t_hop
    h0_r[2, 0, 0] = t_hop
    return h0_r, r_vec


def test_pauli_decomp() -> None:
    """Pauli decomposition recovers exact (n_a, m_a) from arbitrary spinor density matrices."""
    n_ref = np.array([1.25, 0.85, 1.60], dtype=np.float64)
    m_ref = np.array(
        [[0.31, -0.42, 0.53], [-0.15, 0.22, -0.48], [0.10, 0.05, 0.35]],
        dtype=np.float64,
    )
    n_orb = len(n_ref)
    p = np.zeros((2 * n_orb, 2 * n_orb), dtype=np.complex128)
    for a in range(n_orb):
        blk = 0.5 * (
            n_ref[a] * np.eye(2)
            + m_ref[a, 0] * _SIGMA_X
            + m_ref[a, 1] * _SIGMA_Y
            + m_ref[a, 2] * _SIGMA_Z
        )
        p[a, a] = blk[0, 0]
        p[a, a + n_orb] = blk[0, 1]
        p[a + n_orb, a] = blk[1, 0]
        p[a + n_orb, a + n_orb] = blk[1, 1]

    n_out, m_out = ncmag.pauli_decomp(p)
    assert np.max(np.abs(n_out - n_ref)) < 1e-14
    assert np.max(np.abs(m_out - m_ref)) < 1e-14


def test_vxc_grid_su2() -> None:
    """Non-collinear LSDA grid kernel is SU(2) equivariant and matches finite-difference derivatives."""
    n_pts = np.array([0.05, 0.4, 2.5, 0.3, 0.3], dtype=np.float64)
    m_pts = np.array(
        [
            [0.01, -0.02, 0.015],
            [0.12, 0.08, -0.15],
            [0.0, 0.0, 1.2],
            [0.0, 0.0, 0.0],
            [1e-16, -2e-16, 1e-16],
        ],
        dtype=np.float64,
    )
    e_xc, v_n, b_xc = ncmag.vxc_grid(n_pts, m_pts)
    assert (
        np.all(np.isfinite(e_xc))
        and np.all(np.isfinite(v_n))
        and np.all(np.isfinite(b_xc))
    )
    assert np.linalg.norm(b_xc[3]) == 0.0

    rot = _rot_mat(1.13, 2.41)
    m_rot = m_pts @ rot.T
    e_rot, vn_rot, b_rot = ncmag.vxc_grid(n_pts, m_rot)
    assert np.max(np.abs(e_rot - e_xc)) < 1e-14
    assert np.max(np.abs(vn_rot - v_n)) < 1e-14
    assert np.max(np.abs(b_rot - b_xc @ rot.T)) < 1e-14

    h = 1e-6
    n0 = np.array([0.45], dtype=np.float64)
    m0 = np.array([[0.11, -0.07, 0.14]], dtype=np.float64)
    _, vn0, b0 = ncmag.vxc_grid(n0, m0)
    ep, _, _ = ncmag.vxc_grid(n0 + h, m0)
    em, _, _ = ncmag.vxc_grid(n0 - h, m0)
    assert abs(vn0[0] - (ep[0] - em[0]) / (2.0 * h)) < 1e-9
    for d in range(3):
        mp = m0.copy()
        mm = m0.copy()
        mp[0, d] += h
        mm[0, d] -= h
        ep, _, _ = ncmag.vxc_grid(n0, mp)
        em, _, _ = ncmag.vxc_grid(n0, mm)
        assert abs(b0[0, d] - (ep[0] - em[0]) / (2.0 * h)) < 1e-9


def test_soc_ls_p_shell() -> None:
    """On-site p-shell xi L.S reproduces exact j=1/2 (-xi) and j=3/2 (+xi/2) multiplets."""
    lx, ly, lz = _p_shell_ang_mom()
    xi_val = 0.06
    h_soc = ncmag.soc_ls(np.full(3, xi_val), lx, ly, lz)
    assert np.max(np.abs(h_soc - h_soc.conj().T)) < 1e-15
    ev = np.linalg.eigvalsh(h_soc)
    expected = np.array(
        [-xi_val, -xi_val, 0.5 * xi_val, 0.5 * xi_val, 0.5 * xi_val, 0.5 * xi_val]
    )
    assert np.max(np.abs(ev - expected)) < 1e-14


def test_scf_su2_invariance() -> None:
    """Total energy without SOC is SU(2)-invariant to < 1e-12 Ha and MAE vanishes to < 1e-12 Ha."""
    nk = 16
    ks = np.arange(nk, dtype=np.float64) / nk
    h0_k = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(ks):
        c1 = np.cos(2.0 * np.pi * k)
        h0_k[ik, 0, 0] = -0.18 * c1 - 0.03
        h0_k[ik, 1, 1] = -0.14 * c1 + 0.03
        h0_k[ik, 0, 1] = -0.05 * (1.0 + np.exp(-2.0j * np.pi * k))
        h0_k[ik, 1, 0] = h0_k[ik, 0, 1].conj()

    i_stoner = np.array([0.85, 0.80], dtype=np.float64)
    u_hub = np.array([0.12, 0.10], dtype=np.float64)
    m_base = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 0.7]], dtype=np.float64)
    cfg = ncmag.NcmagConfig(scf_tol=1e-13, max_iter=128, smear=0.01)

    res0 = ncmag.ncmag_scf(h0_k, 1.8, i_stoner, m_base, u_hub=u_hub, cfg=cfg)
    assert res0.converged
    m_norm0 = float(np.linalg.norm(res0.m_tot))
    assert m_norm0 > 0.3

    for theta, phi in (
        (0.5 * np.pi, 0.0),
        (0.5 * np.pi, 0.5 * np.pi),
        (0.93, 1.77),
        (2.21, 4.15),
    ):
        rot = _rot_mat(theta, phi)
        res_r = ncmag.ncmag_scf(
            h0_k, 1.8, i_stoner, m_base @ rot.T, u_hub=u_hub, cfg=cfg
        )
        assert res_r.converged
        assert abs(res_r.e_tot - res0.e_tot) < 1e-12
        assert abs(float(np.linalg.norm(res_r.m_tot)) - m_norm0) < 1e-12
        assert np.max(np.abs(res_r.m_tot - rot @ res0.m_tot)) < 1e-10

    b_mag = -0.5 * i_stoner * np.linalg.norm(res0.m_orb, axis=1)
    v_n = u_hub * res0.n_orb_dens
    mae_nosoc = ncmag.mae(
        h0_k, 1.8, b_mag, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], v_n=v_n, cfg=cfg
    )
    assert abs(mae_nosoc.mae) < 1e-12

    s_k = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(ks):
        s_k[ik] = np.array(
            [
                [1.0, 0.12 * np.exp(-1.0j * np.pi * k)],
                [0.12 * np.exp(1.0j * np.pi * k), 1.0],
            ]
        )
    res_ov = ncmag.ncmag_scf(h0_k, 1.8, i_stoner, m_base, s_k=s_k, u_hub=u_hub, cfg=cfg)
    assert res_ov.converged
    h0_orth = np.empty_like(h0_k)
    for ik in range(nk):
        w, u = np.linalg.eigh(s_k[ik])
        x = (u * (1.0 / np.sqrt(w))) @ u.conj().T
        h0_orth[ik] = x.conj().T @ h0_k[ik] @ x
    res_ref = ncmag.ncmag_scf(h0_orth, 1.8, i_stoner, m_base, u_hub=u_hub, cfg=cfg)
    assert abs(res_ov.e_tot - res_ref.e_tot) < 1e-12


def test_mae_soc_time_reversal() -> None:
    """Tetragonal p-band SOC model exhibits non-zero uniaxial MAE and exact E(n) == E(-n)."""
    nk1 = 8
    grid = np.arange(nk1, dtype=np.float64) / nk1
    kpts = np.array([[kx, ky, 0.0] for kx in grid for ky in grid], dtype=np.float64)
    nk = kpts.shape[0]
    h0_k = np.zeros((nk, 3, 3), dtype=np.complex128)
    for ik, (kx, ky, _) in enumerate(kpts):
        cx, cy = np.cos(2.0 * np.pi * kx), np.cos(2.0 * np.pi * ky)
        h0_k[ik, 0, 0] = -0.18 * cx - 0.05 * cy
        h0_k[ik, 1, 1] = -0.05 * cx - 0.18 * cy
        h0_k[ik, 2, 2] = -0.09 * (cx + cy) + 0.14

    lx, ly, lz = _p_shell_ang_mom()
    h_soc_site = ncmag.soc_ls(np.full(3, 0.045), lx, ly, lz)
    h_soc_k = np.broadcast_to(h_soc_site[None, :, :], (nk, 6, 6)).copy()
    b_mag = np.full(3, -0.18, dtype=np.float64)
    cfg = ncmag.NcmagConfig(smear=0.01)

    res_zx = ncmag.mae(
        h0_k, 2.5, b_mag, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], h_soc_k=h_soc_k, cfg=cfg
    )
    assert abs(res_zx.mae) > 1e-4

    res_xy = ncmag.mae(
        h0_k, 2.5, b_mag, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], h_soc_k=h_soc_k, cfg=cfg
    )
    assert abs(res_xy.mae) < 1e-12

    for vec in ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.3, -0.7, 0.65]):
        neg = [-x for x in vec]
        res_tr = ncmag.mae(h0_k, 2.5, b_mag, vec, neg, h_soc_k=h_soc_k, cfg=cfg)
        assert abs(res_tr.mae) < 1e-12


@pytest.mark.parametrize(
    ("delta", "mu", "expect_sign", "rel_tol"),
    [
        (0.35, -0.22, +1, 3e-3),
        (0.35, 0.00, -1, 1e-3),
        (1.00, 0.00, -1, 1e-6),
    ],
)
def test_lkag_spiral_fm_afm(
    delta: float, mu: float, expect_sign: int, rel_tol: float
) -> None:
    """LKAG J_ij matches spin-spiral curvature 0.5*d2E/dq2 and FM/AFM sign."""
    t_hop = -0.10
    nk = 64
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk, dtype=np.float64) / nk
    h0_r, r_vec = _chain_h0_r(t_hop)
    i_stoner = np.array([delta], dtype=np.float64)
    m_mag = np.array([1.0], dtype=np.float64)
    cfg = ncmag.NcmagConfig(smear=0.01, n_contour=32, n_matsubara=8)

    dq = 1e-4
    e0 = ncmag.spin_spiral(
        h0_r,
        r_vec,
        kpts,
        [0.0, 0.0, 0.0],
        i_stoner,
        m_mag,
        mu=mu,
        mode=ncmag.SPIRAL_FORCE_MU,
        cfg=cfg,
    ).e_tot
    ep = ncmag.spin_spiral(
        h0_r,
        r_vec,
        kpts,
        [dq, 0.0, 0.0],
        i_stoner,
        m_mag,
        mu=mu,
        mode=ncmag.SPIRAL_FORCE_MU,
        cfg=cfg,
    ).e_tot
    em = ncmag.spin_spiral(
        h0_r,
        r_vec,
        kpts,
        [-dq, 0.0, 0.0],
        i_stoner,
        m_mag,
        mu=mu,
        mode=ncmag.SPIRAL_FORCE_MU,
        cfg=cfg,
    ).e_tot
    curv = 0.5 * (ep - 2.0 * e0 + em) / ((2.0 * np.pi * dq) ** 2)

    h_spinor_k = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(kpts[:, 0]):
        ek = 2.0 * t_hop * np.cos(2.0 * np.pi * k)
        h_spinor_k[ik, 0, 0] = ek - 0.5 * delta
        h_spinor_k[ik, 1, 1] = ek + 0.5 * delta

    r_max = nk // 2
    pairs = [(0, 0, [r, 0, 0]) for r in range(1, r_max + 1)]
    lkag_res = ncmag.lkag(h_spinor_k, kpts, mu, np.array([delta]), pairs, cfg=cfg)

    j1 = lkag_res[0].j_iso
    assert j1 * expect_sign > 0.0
    assert curv * expect_sign > 0.0
    sum_jr2 = sum(
        (0.5 if r == r_max else 1.0) * res.j_iso * r * r
        for r, res in enumerate(lkag_res, start=1)
    )
    assert abs(curv - sum_jr2) / abs(curv) < rel_tol


def test_spiral_scf_q0_parity() -> None:
    """Self-consistent spin-spiral at q=0 matches non-collinear SCF to < 1e-12 Ha."""
    nk = 32
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk, dtype=np.float64) / nk
    h0_r, r_vec = _chain_h0_r(-0.12)
    h0_k = np.zeros((nk, 1, 1), dtype=np.complex128)
    for ik, k in enumerate(kpts[:, 0]):
        h0_k[ik, 0, 0] = -0.24 * np.cos(2.0 * np.pi * k)
    i_stoner = np.array([0.45], dtype=np.float64)
    cfg = ncmag.NcmagConfig(scf_tol=1e-13, max_iter=128, smear=0.01)

    scf_res = ncmag.ncmag_scf(
        h0_k, 0.75, i_stoner, np.array([[0.6, 0.0, 0.0]]), cfg=cfg
    )
    sp_res = ncmag.spin_spiral(
        h0_r,
        r_vec,
        kpts,
        [0.0, 0.0, 0.0],
        i_stoner,
        np.array([0.6]),
        n_elec=0.75,
        theta=0.5 * np.pi,
        mode=ncmag.SPIRAL_SCF,
        cfg=cfg,
    )
    assert scf_res.converged
    assert abs(sp_res.e_tot - scf_res.e_tot) < 1e-12


def test_dmi_moriya_symmetry() -> None:
    """DMI satisfies D_ij = -D_ji, vanishes in centrosymmetric lattices, and obeys Moriya's rule."""
    nk = 64
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk, dtype=np.float64) / nk
    t_hop = -0.10
    delta = 0.35
    mu = -0.15
    cfg = ncmag.NcmagConfig(smear=0.01, n_contour=32, n_matsubara=8)

    # Centrosymmetric chain: H(-k) = H(k) => D_ij = 0 identically.
    h_centro = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(kpts[:, 0]):
        ek = 2.0 * t_hop * np.cos(2.0 * np.pi * k)
        h_centro[ik] = ek * np.eye(2) - 0.5 * delta * _SIGMA_Z
    res_c = ncmag.lkag(
        h_centro,
        kpts,
        mu,
        np.array([delta]),
        [(0, 0, [1, 0, 0]), (0, 0, [-1, 0, 0])],
        cfg=cfg,
    )
    assert np.linalg.norm(res_c[0].dmi) < 1e-12
    assert np.linalg.norm(res_c[1].dmi) < 1e-12

    # Broken-inversion Rashba chain along x with field along z: H_R = 2*alpha*sin(2*pi*k)*sigma_y.
    # Moriya rule: D_ij || z x x = y.
    alpha_r = 0.03
    h_rashba_y = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(kpts[:, 0]):
        ek = 2.0 * t_hop * np.cos(2.0 * np.pi * k)
        sk = 2.0 * alpha_r * np.sin(2.0 * np.pi * k)
        h_rashba_y[ik] = ek * np.eye(2) + sk * _SIGMA_Y - 0.5 * delta * _SIGMA_Z
    res_ry = ncmag.lkag(
        h_rashba_y,
        kpts,
        mu,
        np.array([delta]),
        [(0, 0, [1, 0, 0]), (0, 0, [-1, 0, 0])],
        cfg=cfg,
    )
    d_pos, d_neg = res_ry[0].dmi, res_ry[1].dmi
    assert np.linalg.norm(d_pos + d_neg) < 1e-12
    assert abs(d_pos[1]) > 1e-4
    assert abs(d_pos[0]) < 1e-12 and abs(d_pos[2]) < 1e-12

    # Broken-inversion chiral SOC along z: H_R = 2*alpha*sin(2*pi*k)*sigma_z => D_z = 0.5*(J_xy - J_yx) != 0.
    h_rashba_z = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(kpts[:, 0]):
        ek = 2.0 * t_hop * np.cos(2.0 * np.pi * k)
        sk = 2.0 * alpha_r * np.sin(2.0 * np.pi * k)
        h_rashba_z[ik] = ek * np.eye(2) + sk * _SIGMA_Z - 0.5 * delta * _SIGMA_Z
    res_rz = ncmag.lkag(
        h_rashba_z,
        kpts,
        mu,
        np.array([delta]),
        [(0, 0, [1, 0, 0]), (0, 0, [-1, 0, 0])],
        cfg=cfg,
    )
    dz_pos, dz_neg = res_rz[0].dmi, res_rz[1].dmi
    assert np.linalg.norm(dz_pos + dz_neg) < 1e-12
    assert abs(dz_pos[2]) > 1e-4
    assert abs(dz_pos[0]) < 1e-12 and abs(dz_pos[1]) < 1e-12
    assert (
        abs(dz_pos[2] - 0.5 * (res_rz[0].j_tensor[0, 1] - res_rz[0].j_tensor[1, 0]))
        < 1e-15
    )
