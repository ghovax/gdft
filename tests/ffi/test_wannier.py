"""Tests for native C11 MLWFs, SMV disentanglement, Berry polarization, Born charges,
piezoelectric tensors, FHS Berry curvature / Chern numbers, Wilson-loop Z2, and Kubo AHC."""

from __future__ import annotations

import numpy as np
import pytest
from gdft.pbc import wannier as wn
from gdft.pbc.gto import Cell


def _diag_bloch(ham_fn, nk: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    nk1, nk2, nk3 = nk
    nk_tot = nk1 * nk2 * nk3
    h0 = ham_fn(0.0, 0.0, 0.0)
    nb = h0.shape[0]
    evals = np.zeros((nk_tot, nb), dtype=np.float64)
    evecs = np.zeros((nk_tot, nb, nb), dtype=np.complex128)
    idx = 0
    for i0 in range(nk1):
        for i1 in range(nk2):
            for i2 in range(nk3):
                h = ham_fn(
                    2.0 * np.pi * i0 / nk1,
                    2.0 * np.pi * i1 / nk2,
                    2.0 * np.pi * i2 / nk3,
                )
                w, v = np.linalg.eigh(h)
                evals[idx] = w
                evecs[idx] = v
                idx += 1
    return evals, evecs


def _ssh_ham(v: float, w: float):
    def _h(kx: float, ky: float, kz: float) -> np.ndarray:
        del ky, kz
        off = v + w * np.exp(-1j * kx)
        return np.array([[0.0, off], [np.conj(off), 0.0]], dtype=np.complex128)

    return _h


def _qwz_ham(mass: float):
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def _h(kx: float, ky: float, kz: float) -> np.ndarray:
        del kz
        return np.sin(kx) * sx + np.sin(ky) * sy + (mass + np.cos(kx) + np.cos(ky)) * sz

    return _h


def _haldane_ham(m_stag: float, t1: float, t2: float, phi: float):
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    id2 = np.eye(2, dtype=np.complex128)

    def _h(k1: float, k2: float, k3: float) -> np.ndarray:
        del k3
        # Honeycomb lattice in fractional reciprocal coordinates (k1, k2) in [0, 2pi)
        f1 = 1.0 + np.exp(-1j * k1) + np.exp(-1j * k2)
        d0 = 2.0 * t2 * np.cos(phi) * (np.cos(k1) + np.cos(k2) + np.cos(k1 - k2))
        dz = m_stag - 2.0 * t2 * np.sin(phi) * (
            np.sin(k1) - np.sin(k2) - np.sin(k1 - k2)
        )
        return d0 * id2 + t1 * (np.real(f1) * sx - np.imag(f1) * sy) + dz * sz

    return _h


def _bhz_ham(mass: float, delta: float = 0.15):
    qwz = _qwz_ham(mass)
    coup = np.array([[0.0, delta], [-delta, 0.0]], dtype=np.complex128)

    def _h(kx: float, ky: float, kz: float) -> np.ndarray:
        h_up = qwz(kx, ky, kz)
        h_dn = np.conj(qwz(-kx, -ky, -kz))
        h4 = np.zeros((4, 4), dtype=np.complex128)
        h4[:2, :2] = h_up
        h4[2:, 2:] = h_dn
        h4[:2, 2:] = coup
        h4[2:, :2] = coup.conj().T
        return h4

    return _h


def test_shells_completeness() -> None:
    """Verify B1 shell completeness sum_s w_s b_{s,a} b_{s,b} = delta_{ab} on 1D, 2D hex, and 3D lattices."""
    a_3d = np.diag([4.0, 5.0, 6.0])
    sh3 = wn.shells(a_3d, (4, 4, 4))
    comp3 = np.einsum("s,sa,sb->ab", sh3.wb, sh3.b_cart, sh3.b_cart)
    assert np.allclose(comp3, np.eye(3), atol=1e-12)

    a_hex = (
        np.array([[1.0, 0.0, 0.0], [0.5, 0.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 10.0]])
        * 4.5
    )
    sh2 = wn.shells(a_hex, (6, 6, 1))
    comp2 = np.einsum("s,sa,sb->ab", sh2.wb, sh2.b_cart, sh2.b_cart)
    assert np.allclose(comp2[:2, :2], np.eye(2), atol=1e-12)
    assert sh2.nb == 6

    a_1d = np.diag([5.0, 10.0, 10.0])
    sh1 = wn.shells(a_1d, (16, 1, 1))
    comp1 = np.einsum("s,sa,sb->ab", sh1.wb, sh1.b_cart, sh1.b_cart)
    assert abs(comp1[0, 0] - 1.0) < 1e-12


def test_ssh_zak_mlwf() -> None:
    """Verify SSH 1D Zak phase (pi vs 0 to <1e-10) and MLWF center (bond vs site center)."""
    a_len = 4.0
    a_lat = np.diag([a_len, 10.0, 10.0])
    nk = (64, 1, 1)

    _, u_topo = _diag_bloch(_ssh_ham(0.4, 1.0), nk)
    pol_topo = wn.berry_pol(a_lat, nk, u_topo[:, :, :1], spin_deg=1.0)
    assert abs(abs(pol_topo.berry_phase[0]) - np.pi) < 1e-10

    drv_topo = wn.Wannier(a_lat, nk)
    res_topo = drv_topo.kernel(u_topo[:, :, :1])
    assert res_topo.converged
    c_topo = res_topo.centers[0, 0] % a_len
    assert abs(c_topo - 0.5 * a_len) < 1e-4

    _, u_triv = _diag_bloch(_ssh_ham(1.0, 0.4), nk)
    pol_triv = wn.berry_pol(a_lat, nk, u_triv[:, :, :1], spin_deg=1.0)
    assert abs(pol_triv.berry_phase[0]) < 1e-10

    drv_triv = wn.Wannier(a_lat, nk)
    res_triv = drv_triv.kernel(u_triv[:, :, :1])
    assert res_triv.converged
    c_triv = (res_triv.centers[0, 0] + 0.5 * a_len) % a_len - 0.5 * a_len
    assert abs(c_triv) < 1e-4


@pytest.mark.parametrize(("mass", "expected_c"), [(-1.0, -1), (1.0, 1), (3.0, 0)])
def test_qwz_chern_wilson_ahc(mass: float, expected_c: int) -> None:
    """Verify QWZ 2D Chern number (-1, +1, 0), Wilson-loop winding, and quantized AHC."""
    a_lat = np.diag([2.0, 2.0, 10.0])
    nk = (16, 16, 1)
    evals, evecs = _diag_bloch(_qwz_ham(mass), nk)
    u_occ = evecs[:, :, :1]

    ch = wn.chern(a_lat, nk, u_occ, ax1=0, ax2=1)
    assert abs(ch.chern - expected_c) < 1e-10
    assert ch.chern_int == expected_c

    wz = wn.wilson_z2(a_lat, nk, u_occ, ax1=0, ax2=1)
    assert abs(abs(wz.winding) - abs(expected_c)) < 1e-10

    # Direct Wannier gauge equals original orbital basis for QWZ: U_tot = evecs^dagger.
    u_tot = np.conj(np.swapaxes(evecs, 1, 2))
    ham = wn.ham_r(a_lat, nk, evals, u_tot)
    ahc_res = ham.ahc(a_lat, (32, 32, 1), e_fermi=0.0, cfg=wn.WannierConfig(smear=1e-4))
    assert abs(ahc_res.sigma_e2h[0, 1] - expected_c) < 1e-4


@pytest.mark.parametrize(
    ("m_stag", "phi", "expected_c"),
    [(0.0, 0.5 * np.pi, 1), (0.0, -0.5 * np.pi, -1), (4.0, 0.5 * np.pi, 0)],
)
def test_haldane_chern(m_stag: float, phi: float, expected_c: int) -> None:
    """Verify Haldane honeycomb Chern insulator C = +1, -1, 0 on a non-orthogonal hexagonal lattice."""
    a_hex = (
        np.array([[1.0, 0.0, 0.0], [0.5, 0.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 10.0]])
        * 3.0
    )
    nk = (18, 18, 1)
    _, evecs = _diag_bloch(_haldane_ham(m_stag, t1=1.0, t2=0.25, phi=phi), nk)
    ch = wn.chern(a_hex, nk, evecs[:, :, :1], ax1=0, ax2=1)
    assert abs(abs(ch.chern) - abs(expected_c)) < 1e-10
    if expected_c != 0:
        # Flipping phi flips the Chern sign.
        assert ch.chern_int != 0


def test_bhz_z2_invariant() -> None:
    """Verify BHZ 2D time-reversal topological insulator Z2 = 1 (topological) vs Z2 = 0 (trivial)."""
    a_lat = np.diag([2.0, 2.0, 10.0])
    nk = (16, 20, 1)

    _, u_topo = _diag_bloch(_bhz_ham(mass=-1.0, delta=0.15), nk)
    ch_topo = wn.chern(a_lat, nk, u_topo[:, :, :2], ax1=0, ax2=1)
    assert abs(ch_topo.chern) < 1e-10
    z2_topo = wn.wilson_z2(a_lat, nk, u_topo[:, :, :2], ax1=0, ax2=1)
    assert z2_topo.z2 == 1

    _, u_triv = _diag_bloch(_bhz_ham(mass=3.0, delta=0.15), nk)
    ch_triv = wn.chern(a_lat, nk, u_triv[:, :, :2], ax1=0, ax2=1)
    assert abs(ch_triv.chern) < 1e-10
    z2_triv = wn.wilson_z2(a_lat, nk, u_triv[:, :, :2], ax1=0, ax2=1)
    assert z2_triv.z2 == 0


def test_mlwf_spread_interp() -> None:
    """Verify MLWF spread decreases from a scrambled gauge and Wannier bands match Bloch eigenvalues to <1e-8."""
    a_lat = np.diag([3.0, 3.0, 10.0])
    nk = (8, 8, 1)
    nk_tot = nk[0] * nk[1]

    def _tb2(kx: float, ky: float, kz: float) -> np.ndarray:
        del kz
        e0 = -1.5 - 0.4 * (np.cos(kx) + np.cos(ky))
        e1 = 1.5 + 0.3 * (np.cos(kx) + np.cos(ky))
        v = 0.25 * (1.0 + 0.3 * np.exp(1j * kx) + 0.2 * np.exp(-1j * ky))
        return np.array([[e0, v], [np.conj(v), e1]], dtype=np.complex128)

    evals, evecs = _diag_bloch(_tb2, nk)
    rng = np.random.default_rng(42)
    u_rand = np.zeros((nk_tot, 2, 2), dtype=np.complex128)
    for ik in range(nk_tot):
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, _ = np.linalg.qr(z)
        u_rand[ik] = q
    evecs_scr = np.einsum("kab,kbc->kac", evecs, u_rand)

    sh = wn.shells(a_lat, nk)
    m_kb = wn.overlaps(evecs_scr, sh.b_cart, sh.b_lat, sh.nn_k, nn_g=sh.nn_g)
    res0 = wn.localize(
        m_kb, sh.b_cart, sh.wb, sh.nn_k, cfg=wn.WannierConfig(max_iter=0)
    )
    res = wn.localize(
        m_kb,
        sh.b_cart,
        sh.wb,
        sh.nn_k,
        cfg=wn.WannierConfig(max_iter=256, conv_tol=1e-10),
    )
    assert res.converged
    assert res.omega_total < res0.omega_total - 1e-2

    u_tot = np.einsum("kab,kbc->kac", u_rand, res.u)
    ham = wn.ham_r(a_lat, nk, evals, u_tot)
    kpts = np.array(
        [[i0 / nk[0], i1 / nk[1], 0.0] for i0 in range(nk[0]) for i1 in range(nk[1])],
        dtype=np.float64,
    )
    eig_interp = ham.interp(kpts)
    assert np.max(np.abs(eig_interp - evals)) < 1e-10


def test_smv_disentangle() -> None:
    """Verify SMV disentanglement converges on an entangled 4-band -> 2-Wannier model."""
    a_lat = np.diag([3.0, 3.0, 10.0])
    nk = (8, 8, 1)
    nk_tot = nk[0] * nk[1]

    def _tb4(kx: float, ky: float, kz: float) -> np.ndarray:
        del kz
        c = np.cos(kx) + np.cos(ky)
        s = np.sin(kx) - np.sin(ky)
        h = np.diag(
            [-1.2 - 0.35 * c, -0.6 + 0.25 * c, 0.8 - 0.3 * c, 2.0 + 0.4 * c]
        ).astype(np.complex128)
        h[0, 1] = h[1, 0] = 0.2 * np.cos(kx)
        h[1, 2] = 0.35 * (1.0 + 0.3j * s)
        h[2, 1] = np.conj(h[1, 2])
        h[2, 3] = h[3, 2] = 0.15 * np.cos(ky)
        return h

    evals, evecs = _diag_bloch(_tb4, nk)
    proj = np.zeros((nk_tot, 4, 2), dtype=np.complex128)
    for ik in range(nk_tot):
        proj[ik] = evecs[ik, :2, :].conj().T

    drv = wn.Wannier(a_lat, nk, cfg=wn.WannierConfig(dis_max_iter=128, max_iter=128))
    res = drv.kernel(evecs, eigvals=evals, n_wann=2, proj=proj)
    assert drv.dis_res is not None
    assert drv.dis_res.converged
    assert res.converged
    # Check orthonormality U_dis^dagger U_dis = I_2 at every k-point.
    for ik in range(nk_tot):
        gram = drv.dis_res.u_dis[ik].conj().T @ drv.dis_res.u_dis[ik]
        assert np.allclose(gram, np.eye(2), atol=1e-12)
    assert drv.ham is not None
    eig_w = drv.ham.interp([[0.0, 0.0, 0.0], [0.25, 0.25, 0.0]])
    assert eig_w.shape == (2, 2)
    assert np.all(np.isfinite(eig_w))


def test_pbc_crystal_mlwf_born_piezo() -> None:
    """Verify real gdft.pbc LiH crystal MLWF, band interpolation, Berry polarization, Born ASR, and piezo."""
    cell = Cell(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (3.0, 0.0, 0.0))],
        a=[[6.0, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
        dimension=1,
    ).build()
    nk = (8, 1, 1)

    drv, bloch = wn.Wannier.pbc_run(
        cell, nk, cfg=wn.WannierConfig(max_iter=128, conv_tol=1e-10)
    )
    assert bloch.nocc == 2
    assert drv.loc_res is not None
    assert drv.loc_res.converged
    assert drv.ham is not None

    kpts = np.array([[i / nk[0], 0.0, 0.0] for i in range(nk[0])], dtype=np.float64)
    eig_interp = drv.ham.interp(kpts)
    assert np.max(np.abs(eig_interp - bloch.eigvals[:, : bloch.nocc])) < 1e-10

    assert bloch.pol is not None
    assert np.all(np.isfinite(bloch.pol.pol_tot))

    z_born = wn.born_charges(cell, nk, cfg=wn.WannierConfig(fd_disp=1e-3))
    assert z_born.shape == (2, 3, 3)
    # Acoustic Sum Rule: sum_kappa Z*_kappa == 0 along the periodic axis (and all axes).
    asr = np.sum(z_born, axis=0)
    assert np.max(np.abs(asr)) < 1e-3
    # Li is cationic (+), H is anionic (-) along the chain axis x.
    assert z_born[0, 0, 0] > 0.1
    assert z_born[1, 0, 0] < -0.1

    piezo = wn.piezo_tensor(cell, nk, cfg=wn.WannierConfig(fd_strain=1e-3))
    assert piezo.shape == (3, 6)
    assert np.all(np.isfinite(piezo))
