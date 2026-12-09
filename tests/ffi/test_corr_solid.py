"""In-memory verification tests for C11 DFT+U/DFT+U+V, linear-response U, DMET, and DMFT."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft.pbc import corr_solid as cs
from gdft.pbc import dft as pbc_dft
from gdft.pbc import gto as pbc_gto


def _hubbard_ring_h1(
    n_site: int, t: float = 1.0, antiperiodic: bool = True
) -> np.ndarray:
    """Build 1D tight-binding ring Hamiltonian (antiperiodic avoids Fermi-level degeneracy for 4m sites)."""
    h1 = np.zeros((n_site, n_site), dtype=np.float64)
    for i in range(n_site - 1):
        h1[i, i + 1] = -t
        h1[i + 1, i] = -t
    bc = t if antiperiodic else -t
    h1[0, n_site - 1] = bc
    h1[n_site - 1, 0] = bc
    return h1


def _fd_grad_sym(fn, occ: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference derivative dE/d(occ) matching element-wise gradient."""
    grad = np.zeros_like(occ)
    it = np.nditer(occ, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        o_p = occ.copy()
        o_m = occ.copy()
        o_p[idx] += eps
        o_m[idx] -= eps
        grad[idx] = (fn(o_p) - fn(o_m)) / (2.0 * eps)
        it.iternext()
    return grad


def t_dftu_dudarev_hf_deriv() -> None:
    """Verify Dudarev Hellmann-Feynman derivative dE_U/dn = V_U to < 1e-10."""
    rng = np.random.default_rng(7)
    a = rng.uniform(0.05, 0.35, size=(5, 5))
    occ_r = 0.5 * (a + a.T)
    e_r, v_r = cs.dftu_dudarev(occ_r, u_eff=0.18)
    # Restricted E_U has factor 2 (both spins); single-spin derivative is 2 * V_r.
    fd_r = _fd_grad_sym(lambda o: cs.dftu_dudarev(o, u_eff=0.18)[0], occ_r)
    assert np.isfinite(e_r)
    assert np.max(np.abs(fd_r - 2.0 * v_r)) < 1e-10

    b = rng.uniform(0.05, 0.35, size=(5, 5))
    occ_u = np.stack([occ_r, 0.5 * (b + b.T)], axis=0)
    e_u, v_u = cs.dftu_dudarev(occ_u, u_eff=0.22)
    fd_u = _fd_grad_sym(lambda o: cs.dftu_dudarev(o, u_eff=0.22)[0], occ_u)
    assert np.isfinite(e_u)
    assert np.max(np.abs(fd_u - v_u)) < 1e-10


def t_dftu_liechtenstein_dudarev_equiv() -> None:
    """Verify Dudarev == Liechtenstein FLL at J = 0 to < 1e-12 and exact FLL/AMF derivatives."""
    rng = np.random.default_rng(13)
    a = rng.uniform(0.05, 0.3, size=(5, 5))
    b = rng.uniform(0.05, 0.3, size=(5, 5))
    occ_u = np.stack([0.5 * (a + a.T), 0.5 * (b + b.T)], axis=0)

    u_val = 0.25
    e_dud, v_dud = cs.dftu_dudarev(occ_u, u_eff=u_val)
    e_lie, e_dc, v_lie = cs.dftu_liechtenstein(occ_u, u=u_val, j=0.0, dc="fll")
    assert abs(e_dud - e_lie) < 1e-12
    assert np.max(np.abs(v_dud - v_lie)) < 1e-12
    assert np.isfinite(e_dc)

    for dc_mode in ("fll", "amf"):
        _, _, v_an = cs.dftu_liechtenstein(occ_u, u=0.25, j=0.04, dc=dc_mode)
        v_fd = _fd_grad_sym(
            lambda o, mode=dc_mode: cs.dftu_liechtenstein(o, u=0.25, j=0.04, dc=mode)[
                0
            ],
            occ_u,
        )
        assert np.max(np.abs(v_fd - v_an)) < 1e-10


def t_dftuv_intersite_hf_deriv() -> None:
    """Verify inter-site DFT+U+V derivative dE_V/dn_IJ = V_IJ and AO adjointness."""
    rng = np.random.default_rng(19)
    occ_ij = rng.uniform(-0.2, 0.2, size=(2, 5, 3))
    e_v, v_ij = cs.dftuv_intersite(occ_ij, v_ij=0.08)
    fd_v = _fd_grad_sym(lambda o: cs.dftuv_intersite(o, v_ij=0.08)[0], occ_ij)
    assert e_v < 0.0
    assert np.max(np.abs(fd_v - v_ij)) < 1e-10

    # Verify AO projection/unprojection duality.
    nao = 12
    p_i = rng.normal(size=(nao, 5))
    p_j = rng.normal(size=(nao, 3))
    dm = rng.normal(size=(nao, nao))
    dm = 0.5 * (dm + dm.T)
    occ_local = cs.dftu_project(p_i, dm)
    _, v_loc = cs.dftu_dudarev(occ_local, u_eff=0.15)
    v_ao = cs.dftu_unproject(p_i, v_loc)
    assert abs(float(np.sum(v_ao * dm)) - float(np.sum(v_loc * occ_local))) < 1e-12

    v_ao_uv = cs.dftuv_unproject(p_i, p_j, v_ij[0])
    occ_cross = p_i.T @ dm @ p_j
    assert abs(float(np.sum(v_ao_uv * dm)) - float(np.sum(v_ij[0] * occ_cross))) < 1e-12


def t_lr_u_hubbard_exact() -> None:
    """Verify linear-response U recovers exact U on Hubbard dimer and 6-site chain to < 1e-6."""
    cfg = cs.CorrSolidConfig(lr_alpha=1e-4, scf_tol=1e-12, max_iter=128)
    # 2-site Hubbard dimer
    h_dimer = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    u_exact = 0.75
    out_d = cs.lr_hubbard(h_dimer, u_in=u_exact, n_occ=1, cfg=cfg)
    assert np.max(np.abs(out_d["u_site"] - u_exact)) < 1e-6

    # 6-site periodic Hubbard ring
    h_ring = _hubbard_ring_h1(6, t=1.0, antiperiodic=False)
    u_chain = 0.5
    out_c = cs.lr_hubbard(h_ring, u_in=u_chain, n_occ=3, cfg=cfg)
    assert np.max(np.abs(out_c["u_site"] - u_chain)) < 1e-6


def t_lr_u_dft_pbc() -> None:
    """Verify linear-response U runs cleanly on real gdft.dft and gdft.pbc.dft systems."""
    mol = gdft.Mole(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis="sto-3g"
    ).build()
    mf = gdft.dft.RKS(mol, xc="pbe")
    mf.kernel()
    cfg = cs.CorrSolidConfig(lr_alpha=1e-2, scf_tol=1e-8, max_iter=64)
    res_mol = cs.lr_dft(mf, sites=[0], cfg=cfg)
    assert np.isfinite(res_mol["u_site"][0])
    assert res_mol["u_site"][0] > 0.0

    # Periodic 1D chain: lattice images must actively screen U relative to the isolated unit cell.
    mol_h2 = gdft.Mole(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.6, 0.0, 0.0))],
        basis="sto-3g",
        unit="Bohr",
    ).build()
    res_h2_mol = cs.lr_dft(gdft.dft.RKS(mol_h2, xc="pbe"), sites=[0], cfg=cfg)
    cell_h2 = pbc_gto.Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.6, 0.0, 0.0))],
        a=[[4.0, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
    ).build()
    res_h2_pbc = cs.lr_dft(pbc_dft.RKS(cell_h2, xc="pbe"), sites=[0], cfg=cfg)
    assert np.isfinite(res_h2_pbc["u_site"][0])
    assert res_h2_pbc["u_site"][0] > 0.0
    assert abs(res_h2_pbc["u_site"][0] - res_h2_mol["u_site"][0]) > 1e-3

    cell = pbc_gto.Cell(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        a=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]],
        basis="sto-3g",
    ).build()
    kmf = pbc_dft.RKS(cell, xc="pbe")
    kmf.kernel()
    res_pbc = cs.lr_dft(kmf, sites=[0], cfg=cfg)
    assert np.isfinite(res_pbc["u_site"][0])
    assert res_pbc["u_site"][0] > 0.0
    assert abs(res_pbc["u_site"][0] - res_mol["u_site"][0]) > 1e-5


def t_lr_u_open_shell_cart() -> None:
    """Verify periodic open-shell smult scaling (1D triplet O2) and Cartesian cc-pvdz basis."""
    cfg = cs.CorrSolidConfig(lr_alpha=1e-2, scf_tol=1e-8, max_iter=64)
    o2_atom = [("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.28))]
    mol_o2 = gdft.Mole(atom=o2_atom, basis="sto-3g", spin=2, unit="Bohr").build()
    res_o2_mol = cs.lr_dft(gdft.dft.UKS(mol_o2, xc="pbe"), sites=[0], cfg=cfg)
    cell_o2 = pbc_gto.Cell(
        atom=o2_atom,
        a=[[20.0, 0.0, 0.0]],
        basis="sto-3g",
        spin=2,
        unit="Bohr",
    ).build()
    res_o2_pbc = cs.lr_dft(pbc_dft.UKS(cell_o2, xc="pbe"), sites=[0], cfg=cfg)
    assert np.isfinite(res_o2_mol["u_site"][0])
    assert np.isfinite(res_o2_pbc["u_site"][0])
    assert abs(res_o2_pbc["u_site"][0] - res_o2_mol["u_site"][0]) < 1e-5

    mol_cart = gdft.Mole(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="cc-pvdz",
        cart=True,
    ).build()
    res_cart = cs.lr_dft(gdft.dft.RKS(mol_cart, xc="pbe"), sites=[0], cfg=cfg)
    assert np.isfinite(res_cart["u_site"][0])
    assert res_cart["u_site"][0] > 0.0


def t_dmet_kspace_bath() -> None:
    """Verify k-space 1-RDM idempotency and exact Schmidt bath orthonormality."""
    nk = 16
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = (np.arange(nk, dtype=np.float64) + 0.5) / nk
    rvecs = np.zeros((nk, 3), dtype=np.float64)
    rvecs[:, 0] = np.arange(nk, dtype=np.float64)
    hk = (
        (-2.0 * np.cos(2.0 * np.pi * kpts[:, 0]))
        .astype(np.complex128)
        .reshape(nk, 1, 1)
    )
    rdm1 = cs.dmet_kspace_rdm1(hk, kpts, rvecs, n_occ_tot=nk // 2)
    assert np.max(np.abs(rdm1 @ rdm1 - rdm1)) < 1e-11

    nb, t_mat = cs.dmet_bath(rdm1, n_imp=2)
    assert nb == 2
    assert np.max(np.abs(t_mat.T @ t_mat - np.eye(4))) < 1e-12


def t_dmet_hubbard_1d_chain() -> None:
    """Verify 1D Hubbard DMET exact U=0 tight-binding limit and Bethe-ansatz accuracy at U=2, 4."""
    n_site = 32
    h1 = _hubbard_ring_h1(n_site, t=1.0, antiperiodic=True)
    evals = np.linalg.eigvalsh(h1)
    e_tb_exact = 2.0 * float(np.sum(evals[: n_site // 2])) / n_site

    res0 = cs.DMET(h1, n_imp=2, n_occ_spin=n_site // 2, u=0.0).kernel()
    assert res0.converged
    assert abs(res0.n_imp_elec - 2.0) < 1e-8
    assert abs(res0.e_site - e_tb_exact) < 1e-10

    # Exact Lieb-Wu Bethe ansatz thermodynamic limit for 1D Hubbard at half-filling (t = 1).
    # Single-shot 2-site NIB DMET improves strictly over 1-site and agrees within < 3e-3 (U=2) / < 2e-2 (U=4).
    res1_u2 = cs.dmet_hubbard(h1, n_imp=1, n_occ_spin=n_site // 2, u=2.0)
    res2_u2 = cs.dmet_hubbard(h1, n_imp=2, n_occ_spin=n_site // 2, u=2.0)
    assert res2_u2.converged
    assert abs(res2_u2.n_imp_elec - 2.0) < 1e-8
    assert abs(res2_u2.e_site - (-0.844374)) < 3e-3
    assert abs(res2_u2.e_site - (-0.844374)) < abs(res1_u2.e_site - (-0.844374))

    res1_u4 = cs.dmet_hubbard(h1, n_imp=1, n_occ_spin=n_site // 2, u=4.0)
    res2_u4 = cs.dmet_hubbard(h1, n_imp=2, n_occ_spin=n_site // 2, u=4.0)
    assert res2_u4.converged
    assert abs(res2_u4.n_imp_elec - 2.0) < 1e-8
    assert abs(res2_u4.e_site - (-0.573729)) < 2e-2
    assert abs(res2_u4.e_site - (-0.573729)) < abs(res1_u4.e_site - (-0.573729))

    # Doped (non-half-filled) electron-count conservation test.
    res_doped = cs.dmet_hubbard(h1, n_imp=2, n_occ_spin=12, u=2.0)
    assert res_doped.converged
    assert abs(res_doped.n_imp_elec - 2.0 * 12 * 2 / n_site) < 1e-8


def t_dmft_exact_limits() -> None:
    """Verify exact DMFT U=0 limit (Sigma=0, Z=1) and t=0 atomic limit (Sigma = U/2 + U^2/(4 i w))."""
    ek, wk = cs.bethe_dispersion(t=1.0, nk=64)
    cfg0 = cs.CorrSolidConfig(beta=32.0, n_matsubara=64, n_bath=4, scf_tol=1e-10)
    res0 = cs.DMFT(ek, wk, mu=0.0, u=0.0, cfg=cfg0).kernel()
    assert res0.converged
    assert np.max(np.abs(res0.sigma)) < 1e-12
    assert abs(res0.z_qp - 1.0) < 1e-12

    # Atomic limit: t = 0 (all eps_k = 0), half-filling mu = U / 2.
    u_atom = 4.0
    ek_atom = np.zeros(1, dtype=np.float64)
    wk_atom = np.ones(1, dtype=np.float64)
    res_atom = cs.dmft_solve(ek_atom, wk_atom, mu=0.5 * u_atom, u=u_atom, cfg=cfg0)
    assert res_atom.converged
    sigma_exact = 0.5 * u_atom + (u_atom**2) / (4.0j * res_atom.omega)
    assert np.max(np.abs(res_atom.sigma - sigma_exact)) < 1e-10
    assert abs(res_atom.n_imp - 1.0) < 1e-10


def t_dmft_bethe_mott_crossover() -> None:
    """Verify Bethe-lattice DMFT Z decreases monotonically from 1.0 toward 0 across Mott crossover."""
    ek, wk = cs.bethe_dispersion(t=1.0, nk=64)
    cfg = cs.CorrSolidConfig(
        beta=32.0, n_matsubara=64, n_bath=4, scf_tol=1e-7, max_iter=128
    )
    z_vals = []
    for u_val in (0.0, 1.0, 2.0, 4.0, 8.0):
        res = cs.dmft_solve(ek, wk, mu=0.5 * u_val, u=u_val, cfg=cfg)
        assert res.converged
        assert np.all(res.sigma.imag <= 1e-10)
        assert abs(res.n_imp - 1.0) < 1e-3
        z_vals.append(res.z_qp)

    assert abs(z_vals[0] - 1.0) < 1e-12
    for i in range(len(z_vals) - 1):
        assert z_vals[i] > z_vals[i + 1]
    assert z_vals[-1] < 0.15


def t_dmft_chain_self_consistency() -> None:
    """Verify 1D Hubbard chain DMFT converges cleanly with causal self-energy."""
    ek, wk = cs.chain_dispersion(t=1.0, nk=64)
    cfg = cs.CorrSolidConfig(
        beta=32.0, n_matsubara=64, n_bath=4, scf_tol=1e-7, max_iter=128
    )
    res = cs.dmft_solve(ek, wk, mu=1.5, u=3.0, cfg=cfg)
    assert res.converged
    assert 0.0 < res.z_qp < 1.0
    assert np.all(res.sigma.imag <= 1e-10)


@pytest.mark.parametrize(
    "test_fn",
    [
        t_dftu_dudarev_hf_deriv,
        t_dftu_liechtenstein_dudarev_equiv,
        t_dftuv_intersite_hf_deriv,
        t_lr_u_hubbard_exact,
        t_lr_u_dft_pbc,
        t_lr_u_open_shell_cart,
        t_dmet_kspace_bath,
        t_dmet_hubbard_1d_chain,
        t_dmft_exact_limits,
        t_dmft_bethe_mott_crossover,
        t_dmft_chain_self_consistency,
    ],
)
def test_corr_solid(test_fn) -> None:
    """Run all correlated-solid verification checks."""
    test_fn()
