"""In-memory verification suite for native C11 float64 NEGF quantum transport."""

from __future__ import annotations

import numpy as np
import pytest
from gdft import gto, scf
from gdft.pbc import negf


def _chain_1d(
    t: float = -1.0, eps: float = 0.0, nd: int = 2, eta: float = 1e-6
) -> negf.NEGF:
    h0 = np.array([[eps]], dtype=np.complex128)
    h1 = np.array([[t]], dtype=np.complex128)
    h_d = np.diag(np.full(nd, eps, dtype=np.complex128))
    for i in range(nd - 1):
        h_d[i, i + 1] = t
        h_d[i + 1, i] = t
    v_dl = np.zeros((nd, 1), dtype=np.complex128)
    v_dl[0, 0] = t
    v_dr = np.zeros((nd, 1), dtype=np.complex128)
    v_dr[-1, 0] = t
    cfg = negf.NEGFConfig(sr_tol=1e-13, sr_max_iter=64, eta=eta)
    return negf.NEGF(
        h_d=h_d, hl0=h0, hl1=h1, v_dl=v_dl, hr0=h0, hr1=h1, v_dr=v_dr, cfg=cfg
    )


def test_chain_1d_trans_dos() -> None:
    t = -1.0
    calc = _chain_1d(t=t, eps=0.0, nd=3, eta=1e-6)
    e_in = np.linspace(-1.8, 1.8, 19)
    e_out = np.array([-3.0, -2.5, 2.5, 3.0])

    spec_in = calc.spectrum(e_in, return_channels=True)
    assert np.max(np.abs(spec_in.trans - 1.0)) < 1e-10
    assert spec_in.channels is not None
    assert np.max(np.abs(spec_in.channels[:, 0] - 1.0)) < 1e-10
    assert np.max(np.abs(spec_in.channels[:, 1:])) < 1e-10
    assert np.all(spec_in.dos > 0.0)

    spec_out = calc.spectrum(e_out, return_channels=False)
    assert np.max(np.abs(spec_out.trans)) < 1e-10

    cfg_s = negf.NEGFConfig(sr_tol=1e-13, eta=1e-6)
    h0 = np.array([[0.0]])
    h1 = np.array([[t]])
    for e in e_in:
        g_s, iters = negf.surface_gf(h0, h1, float(e), side=negf.LEAD_RIGHT, cfg=cfg_s)
        assert iters > 0
        z = complex(float(e), cfg_s.eta)
        root = np.sqrt(z * z - 4.0 * t * t)
        if np.imag(z - root) > 0.0:
            root = -root
        g_exact = (z - root) / (2.0 * t * t)
        assert abs(g_s[0, 0] - g_exact) < 1e-12
        dos_num = -float(np.imag(g_s[0, 0])) / np.pi
        dos_exact = np.sqrt(4.0 * t * t - e * e) / (2.0 * np.pi * t * t)
        assert abs(dos_num - dos_exact) < 1e-6

    g_ef = calc.conductance(0.0)
    assert abs(g_ef - negf.G0_AU) < 1e-10


@pytest.mark.parametrize(("gam_l", "gam_r"), [(0.2, 0.2), (0.15, 0.45), (0.5, 0.05)])
def test_breit_wigner_resonance(gam_l: float, gam_r: float) -> None:
    eps0 = 0.25
    h_d = np.array([[eps0]], dtype=np.complex128)
    sig_l = np.array([[-0.5j * gam_l]], dtype=np.complex128)
    sig_r = np.array([[-0.5j * gam_r]], dtype=np.complex128)
    gl_mat = np.array([[gam_l]], dtype=np.complex128)
    gr_mat = np.array([[gam_r]], dtype=np.complex128)
    cfg = negf.NEGFConfig(eta=1e-14)

    energies = np.linspace(-1.0, 1.5, 41)
    for e in energies:
        g_r = negf.device_gf(h_d, float(e), sigma_l=sig_l, sigma_r=sig_r, cfg=cfg)
        pt = negf.trans_point(g_r, gl_mat, gr_mat, return_channels=True)
        t_exact = (gam_l * gam_r) / ((e - eps0) ** 2 + 0.25 * (gam_l + gam_r) ** 2)
        dos_exact = (0.5 * (gam_l + gam_r)) / (
            np.pi * ((e - eps0) ** 2 + 0.25 * (gam_l + gam_r) ** 2)
        )
        assert abs(pt.trans - t_exact) < 1e-10
        assert abs(pt.dos - dos_exact) < 1e-10
        assert pt.channels is not None
        assert abs(pt.channels[0] - t_exact) < 1e-10


def test_time_reversal_iv_channels() -> None:
    t = -0.8
    h0 = np.array([[0.0, -0.15], [-0.15, 0.1]], dtype=np.complex128)
    h1 = np.array([[t, -0.05], [-0.08, 0.9 * t]], dtype=np.complex128)
    h_d = np.array([[0.2, -0.3], [-0.3, -0.1]], dtype=np.complex128)
    v_dl = np.array([[t, -0.04], [-0.02, 0.7 * t]], dtype=np.complex128)
    v_dr = np.array([[0.8 * t, -0.03], [-0.06, 0.9 * t]], dtype=np.complex128)
    cfg = negf.NEGFConfig(sr_tol=1e-12, eta=1e-6, temp_k=300.0, n_quad=64, nthreads=2)

    fwd = negf.NEGF(
        h_d=h_d, hl0=h0, hl1=h1, v_dl=v_dl, hr0=h0, hr1=h1, v_dr=v_dr, cfg=cfg
    )
    rev = negf.NEGF(
        h_d=h_d,
        hl0=h0,
        hl1=h1.conj().T,
        v_dl=v_dr,
        hr0=h0,
        hr1=h1.conj().T,
        v_dr=v_dl,
        cfg=cfg,
    )

    energies = np.linspace(-1.2, 1.2, 25)
    sp_fwd = fwd.spectrum(energies, return_channels=True)
    sp_rev = rev.spectrum(energies, return_channels=False)
    assert np.max(np.abs(sp_fwd.trans - sp_rev.trans)) < 1e-11
    assert np.all(sp_fwd.trans >= -1e-12)
    assert np.all(sp_fwd.trans <= 2.0 + 1e-10)
    assert np.all(sp_fwd.dos >= -1e-12)
    assert sp_fwd.channels is not None
    assert np.max(np.abs(np.sum(sp_fwd.channels, axis=1) - sp_fwd.trans)) < 1e-10

    biases = np.array([-0.4, -0.2, -0.05, 0.0, 0.05, 0.2, 0.4])
    iv = fwd.iv(0.0, biases)
    assert iv[3] == 0.0
    assert np.max(np.abs(iv + iv[::-1])) < 1e-12
    assert np.all(np.diff(iv) > 0.0)


def test_rhf_nonorthogonal_h6_wire() -> None:
    d_h = 1.4
    atom = [("H", (i * d_h, 0.0, 0.0)) for i in range(6)]
    mol = gto.M(atom=atom, basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol)
    mf.kernel()
    assert mf.converged

    cfg = negf.NEGFConfig(sr_tol=1e-12, eta=1e-5, temp_k=300.0, n_quad=64)
    junc = negf.NEGF.partition_scf(
        mf,
        left_ao=[1],
        dev_ao=[2, 3],
        right_ao=[4],
        left_bulk_ao=[0],
        right_bulk_ao=[5],
        cfg=cfg,
    )
    assert junc.s_d is not None
    assert abs(junc.s_d[0, 1]) > 0.1

    e_homo = float(mf.mo_energy[2])
    e_lumo = float(mf.mo_energy[3])
    e_fermi = 0.5 * (e_homo + e_lumo)
    energies = np.linspace(e_homo - 0.5, e_lumo + 0.5, 31)
    sp = junc.spectrum(energies, return_channels=True)
    assert np.all(np.isfinite(sp.trans))
    assert np.all(sp.trans >= -1e-10)
    assert np.all(sp.trans <= 2.0 + 1e-10)
    assert np.all(sp.dos >= -1e-10)
    assert np.max(sp.trans) > 0.2
    assert sp.channels is not None
    assert np.max(np.abs(np.sum(sp.channels, axis=1) - sp.trans)) < 1e-10

    rev = negf.NEGF(
        h_d=junc.h_d,
        s_d=junc.s_d,
        hl0=junc.hr0,
        sl0=junc.sr0,
        hl1=junc.hr1.conj().T,
        sl1=junc.sr1.conj().T,
        v_dl=junc.v_dr,
        s_dl=junc.s_dr,
        hr0=junc.hl0,
        sr0=junc.sl0,
        hr1=junc.hl1.conj().T,
        sr1=junc.sl1.conj().T,
        v_dr=junc.v_dl,
        s_dr=junc.s_dl,
        cfg=cfg,
    )
    sp_rev = rev.spectrum(energies, return_channels=False)
    assert np.max(np.abs(sp.trans - sp_rev.trans)) < 1e-11

    biases = np.array([-0.15, -0.05, 0.0, 0.05, 0.15])
    iv = junc.iv(e_fermi, biases)
    assert iv[2] == 0.0
    assert np.max(np.abs(iv + iv[::-1])) < 1e-12


def test_loe_iets_crossover_peak() -> None:
    gam = 0.2
    m_ep = 0.02
    omega_ph = 0.01
    sig = np.array([[-0.5j * gam]], dtype=np.complex128)
    gmat = np.array([[gam]], dtype=np.complex128)
    ep = np.array([[[m_ep]]], dtype=np.complex128)
    cfg_loe = negf.NEGFConfig(eta=1e-14, eta_dev=1e-14, temp_k=10.0)

    for eps0 in (0.0, gam, 2.0 * gam):
        h_d = np.array([[eps0]], dtype=np.complex128)
        g_r = negf.device_gf(h_d, 0.0, sigma_l=sig, sigma_r=sig, cfg=cfg_loe)
        pt = negf.trans_point(g_r, gmat, gmat)
        biases = np.linspace(-0.02, 0.02, 81)
        res = negf.loe_iets(g_r, gmat, gmat, [omega_ph], ep, biases=biases, cfg=cfg_loe)
        expected_gs = (
            (m_ep**2) * (abs(g_r[0, 0]) ** 2) * pt.trans * (1.0 - 2.0 * pt.trans)
        )
        assert abs(res.gamma_sym[0] - expected_gs) < 1e-12
        assert abs(res.gamma_asym[0]) < 1e-14
        assert res.dg_inel is not None and res.iets is not None
        assert np.max(np.abs(res.dg_inel - res.dg_inel[::-1])) < 1e-12
        assert np.max(np.abs(res.iets + res.iets[::-1])) < 1e-12

        if eps0 == 0.0:
            assert res.gamma_sym[0] < 0.0
            i_min = int(np.argmin(res.iets[biases > 0.0]))
            v_peak = biases[biases > 0.0][i_min]
            assert abs(v_peak - omega_ph) < 1e-3
        elif eps0 == gam:
            assert abs(pt.trans - 0.5) < 1e-12
            assert abs(res.gamma_sym[0]) < 1e-12
        else:
            assert res.gamma_sym[0] > 0.0
            i_max = int(np.argmax(res.iets[biases > 0.0]))
            v_peak = biases[biases > 0.0][i_max]
            assert abs(v_peak - omega_ph) < 1e-3
            step_hi = res.dg_inel[-1]
            assert abs(step_hi - negf.G0_AU * res.gamma_sym[0]) < 1e-8
