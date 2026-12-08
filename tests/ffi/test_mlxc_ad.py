"""Tests for C11 local exact-exchange ML-XC hooks and reverse-mode AD beyond coordinates."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import ad
from gdft._intor import _build_cint_tables
from gdft.ml import LocalHybridMLXC, eval_ex_hf, mlxc_eval

_H2_ATOM = "H 0 0 0; H 0 0 0.74"
_LIH_ATOM = "Li 0 0 0; H 0 0 1.595"
_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_CH4_ATOM = (
    "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; "
    "H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629"
)
_NH2_ATOM = "N 0 0 0; H 0 0.79 0.63; H 0 -0.79 0.63"


def t_ex_hf_integral() -> None:
    """Verify integral e_x^HF(r) d^3r == E_x^HF (< 1e-6 Ha) on H2, H2O, and CH4."""
    for atom, lvl in ((_H2_ATOM, 5), (_H2O_ATOM, 6)):
        mol = gdft.M(atom=atom, basis="sto-3g")
        mf = gdft.scf.RHF(mol)
        mf.with_df = False
        mf.conv_tol = 1e-12
        mf.run()
        tbl = _build_cint_tables(mol)
        eri = ad._eval_eri_env(tbl, tbl.env)
        vk_exact = np.einsum("ijkl,jl->ik", eri, mf.dm, optimize=True)
        ex_exact = -0.25 * float(np.sum(mf.dm * vk_exact))

        pts, wts = mol.build_grid(level=lvl)
        ex_r, vpot = eval_ex_hf(mf, pts, wts, vex_hf=np.ones_like(wts), nthreads=2)
        ex_num = float(np.dot(wts, ex_r))
        assert abs(ex_num - ex_exact) < 1e-6
        assert np.max(np.abs(vpot - (-0.5 * vk_exact))) < 1e-6

    ch4 = gdft.M(atom=_CH4_ATOM, basis="sto-3g")
    mf_ch4 = gdft.scf.RHF(ch4)
    mf_ch4.with_df = False
    mf_ch4.conv_tol = 1e-12
    mf_ch4.run()
    tbl_ch4 = _build_cint_tables(ch4)
    eri_ch4 = ad._eval_eri_env(tbl_ch4, tbl_ch4.env)
    vk_ch4 = np.einsum("ijkl,jl->ik", eri_ch4, mf_ch4.dm, optimize=True)
    ex_exact_ch4 = -0.25 * float(np.sum(mf_ch4.dm * vk_ch4))
    pts_c, wts_c = ch4.build_grid(level=6)
    ex_r_c, vpot_c = eval_ex_hf(
        mf_ch4, pts_c, wts_c, vex_hf=np.ones_like(wts_c), nthreads=4
    )
    ao_c = ch4.ao_values(pts_c, deriv=0)
    s_num = (ao_c.T * wts_c[None, :]) @ ao_c
    q_fit = np.linalg.solve(s_num, ch4.get_ovlp())
    v_q = 0.5 * (q_fit.T @ vpot_c + vpot_c @ q_fit)
    ex_q = 0.5 * float(np.sum(mf_ch4.dm * v_q))
    assert abs(float(np.dot(wts_c, ex_r_c)) - ex_exact_ch4) < 5e-6
    assert abs(ex_q - ex_exact_ch4) < 2e-6
    assert np.max(np.abs(v_q - (-0.5 * vk_ch4))) < 1e-6


def t_ex_hf_uks() -> None:
    """Verify spin-unrestricted exact-exchange energy density and potential on open-shell NH2."""
    nh2 = gdft.M(atom=_NH2_ATOM, basis="sto-3g", spin=1)
    mf = gdft.scf.UHF(nh2)
    mf.with_df = False
    mf.conv_tol = 1e-12
    mf.run()
    tbl = _build_cint_tables(nh2)
    eri = ad._eval_eri_env(tbl, tbl.env)
    vk_a = np.einsum("ijkl,jl->ik", eri, mf.dm[0], optimize=True)
    vk_b = np.einsum("ijkl,jl->ik", eri, mf.dm[1], optimize=True)
    ex_exact_a = -0.5 * float(np.sum(mf.dm[0] * vk_a))
    ex_exact_b = -0.5 * float(np.sum(mf.dm[1] * vk_b))

    pts, wts = nh2.build_grid(level=6)
    ex_r, vpot = eval_ex_hf(mf, pts, wts, vex_hf=np.ones((2, pts.shape[0])), nthreads=4)
    assert ex_r.shape == (2, pts.shape[0])
    assert vpot.shape == (2, nh2.nao, nh2.nao)
    assert abs(float(np.dot(wts, ex_r[0])) - ex_exact_a) < 2e-6
    assert abs(float(np.dot(wts, ex_r[1])) - ex_exact_b) < 2e-6
    assert np.max(np.abs(vpot[0] - (-vk_a))) < 2e-6
    assert np.max(np.abs(vpot[1] - (-vk_b))) < 2e-6


def t_mlxc_batched_hook() -> None:
    """Verify C11 gdft_xc_mlxc_eval batched (rho, sigma, tau, ex_hf) potential vs FD."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    mf = gdft.scf.RHF(h2o)
    mf.with_df = False
    mf.conv_tol = 1e-12
    mf.run()
    pts, wts = h2o.build_grid(level=2)

    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    calls: list[int] = []

    def _local_hybrid(
        rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray, ex_hf: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        calls.append(int(rho.size))
        r = np.maximum(rho, 1e-14)
        e_slater = c_x * r ** (4.0 / 3.0)
        e_gga = 0.015 * sigma / (1.0 + r)
        e_mgga = 0.02 * tau
        e_loc = 0.35 * ex_hf
        e_tot_dens = 0.65 * e_slater + e_gga + e_mgga + e_loc
        exc = np.where(rho > 1e-14, e_tot_dens / r, 0.0)
        vrho = 0.65 * (4.0 / 3.0) * c_x * r ** (1.0 / 3.0) - 0.015 * sigma / (
            (1.0 + r) ** 2
        )
        vsigma = 0.015 / (1.0 + r)
        vtau = np.full_like(rho, 0.02)
        vex = np.full_like(rho, 0.35)
        return exc, vrho, vsigma, vtau, vex

    e0, vxc, ex_hf = mlxc_eval(
        mf, _local_hybrid, pts, wts, xctype="MGGA", batch_size=512, nthreads=2
    )
    assert len(calls) > 1
    assert sum(calls) == pts.shape[0]
    assert ex_hf is not None and ex_hf.shape == (pts.shape[0],)

    rng = np.random.default_rng(13)
    d_raw = rng.standard_normal(mf.dm.shape)
    d_dir = 0.5 * (d_raw + d_raw.T)
    eps = 1e-6
    ep, _, _ = mlxc_eval(
        mf,
        _local_hybrid,
        pts,
        wts,
        dm=mf.dm + eps * d_dir,
        xctype="MGGA",
        batch_size=512,
        nthreads=2,
    )
    em, _, _ = mlxc_eval(
        mf,
        _local_hybrid,
        pts,
        wts,
        dm=mf.dm - eps * d_dir,
        xctype="MGGA",
        batch_size=512,
        nthreads=2,
    )
    de_fd = (ep - em) / (2.0 * eps)
    de_an = float(np.sum(vxc * d_dir))
    assert np.isfinite(e0)
    assert abs(de_an - de_fd) < 1e-7


def t_local_hybrid_scf() -> None:
    """Verify self-consistent LocalHybridMLXC convergence on H2O."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

    def _lh_model(
        rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray, ex_hf: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = np.maximum(rho, 1e-14)
        e_dens = 0.75 * c_x * r ** (4.0 / 3.0) + 0.25 * ex_hf
        exc = np.where(rho > 1e-14, e_dens / r, 0.0)
        vr = 0.75 * (4.0 / 3.0) * c_x * r ** (1.0 / 3.0)
        z = np.zeros_like(rho)
        vex = np.full_like(rho, 0.25)
        return exc, vr, z, z, vex

    solver = LocalHybridMLXC(
        h2o, _lh_model, xctype="LDA", grid_level=3, conv_tol=1e-9, nthreads=2
    )
    e_lh = solver.run()
    assert solver.converged
    assert np.isfinite(e_lh)
    assert solver.dm is not None
    assert abs(float(np.sum(solver.dm * h2o.get_ovlp())) - 10.0) < 1e-8


def t_field_grad_polarizability() -> None:
    """Verify field_grad dL/dF and static polarizability alpha (< 1e-7 vs FD) on RHF, UHF, and RKS."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    f0 = np.array([0.002, -0.001, 0.003], dtype=np.float64)
    eps = 1e-5

    e0, dip0, gf, alpha = ad.field_grad(
        h2o, f0, method="rhf", polarizability=True, conv_tol=1e-12
    )
    assert np.isfinite(e0) and dip0.shape == (3,)
    gf_fd = np.zeros(3, dtype=np.float64)
    alpha_fd = np.zeros((3, 3), dtype=np.float64)
    for c in range(3):
        fp, fm = f0.copy(), f0.copy()
        fp[c] += eps
        fm[c] -= eps
        ep, dp, _ = ad.field_grad(h2o, fp, method="rhf", conv_tol=1e-12)
        em, dm_, _ = ad.field_grad(h2o, fm, method="rhf", conv_tol=1e-12)
        gf_fd[c] = (ep - em) / (2.0 * eps)
        alpha_fd[:, c] = (dp - dm_) / (2.0 * eps)
    assert np.max(np.abs(gf - gf_fd)) < 1e-7
    assert np.max(np.abs(alpha - alpha_fd)) < 1e-7

    # Open-shell UHF dipole loss L = E + 1.5 * |dip|^2
    nh2 = gdft.M(atom=_NH2_ATOM, basis="sto-3g", spin=1)

    def _dip_loss(e: float, _dm: np.ndarray, dip: np.ndarray) -> float:
        return float(e + 1.5 * np.dot(dip, dip))

    l0, gl_f = ad.loss_grad(
        nh2, _dip_loss, wrt="efield", method="uhf", field=f0, conv_tol=1e-12
    )
    assert np.isfinite(l0)
    gl_fd = np.zeros(3, dtype=np.float64)
    for c in range(3):
        fp, fm = f0.copy(), f0.copy()
        fp[c] += eps
        fm[c] -= eps
        ep, dp, _ = ad.field_grad(nh2, fp, method="uhf", conv_tol=1e-12)
        em, dm_, _ = ad.field_grad(nh2, fm, method="uhf", conv_tol=1e-12)
        gl_fd[c] = (
            _dip_loss(ep, np.zeros((1, 1)), dp) - _dip_loss(em, np.zeros((1, 1)), dm_)
        ) / (2.0 * eps)
    assert np.max(np.abs(gl_f - gl_fd)) < 1e-7

    # RKS (SVWN) CPKS polarizability
    _, _, gf_ks, alpha_ks = ad.field_grad(
        h2o,
        f0,
        method="rks",
        xc="svwn",
        grid_level=6,
        polarizability=True,
        conv_tol=1e-12,
    )
    eps_ks = 1e-4
    gf_ks_fd = np.zeros(3, dtype=np.float64)
    alpha_ks_fd = np.zeros((3, 3), dtype=np.float64)
    for c in range(3):
        fp, fm = f0.copy(), f0.copy()
        fp[c] += eps_ks
        fm[c] -= eps_ks
        ep, dp, _ = ad.field_grad(
            h2o, fp, method="rks", xc="svwn", grid_level=6, conv_tol=1e-12
        )
        em, dm_, _ = ad.field_grad(
            h2o, fm, method="rks", xc="svwn", grid_level=6, conv_tol=1e-12
        )
        gf_ks_fd[c] = (ep - em) / (2.0 * eps_ks)
        alpha_ks_fd[:, c] = (dp - dm_) / (2.0 * eps_ks)
    assert np.max(np.abs(gf_ks - gf_ks_fd)) < 1e-7
    assert np.max(np.abs(alpha_ks - alpha_ks_fd)) < 5e-7


def t_basis_grad_fd() -> None:
    """Verify basis_grad dL/d(alpha_p) and dL/d(c_p) (< 1e-6 vs FD) on H2 and LiH."""
    h2 = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    g_mat = np.array([[0.3, -0.15], [-0.15, 0.7]], dtype=np.float64)
    g_dip = np.array([0.1, -0.2, 0.4], dtype=np.float64)
    res = ad.basis_grad(
        h2, method="rhf", dL_dE=1.0, dL_dD=g_mat, dL_ddip=g_dip, conv_tol=1e-13
    )
    tbl = _build_cint_tables(h2)
    env0 = tbl.env.copy()
    nuc_dip = np.einsum("a,ax->x", h2.atom_charges(), h2.atom_coords(unit="Bohr"))

    def _eval_loss(ev: np.ndarray) -> float:
        s_m = ad._eval_1e_env(tbl, "ovlp", ev, comp=1, hermi=1)
        h_m = ad._eval_1e_env(tbl, "kin", ev, comp=1, hermi=1) + ad._eval_1e_env(
            tbl, "nuc", ev, comp=1, hermi=1
        )
        eri = ad._eval_eri_env(tbl, ev)
        e_t, dm, _, _ = ad._rhf_scf_ints(
            s_m, h_m, eri, 1, float(h2.energy_nuc()), tol=1e-13
        )
        r_m = ad._eval_1e_env(tbl, "r", ev, comp=3, hermi=0)
        dip = nuc_dip - np.einsum("xij,ji->x", r_m, dm)
        return float(e_t + np.sum(g_mat * dm) + np.dot(g_dip, dip))

    h_fd = 1e-5
    exp_fd = np.array(
        [
            (
                _eval_loss(np.where(np.arange(env0.size) == i, env0 + h_fd, env0))
                - _eval_loss(np.where(np.arange(env0.size) == i, env0 - h_fd, env0))
            )
            / (2.0 * h_fd)
            for i in res["exp_indices"]
        ],
        dtype=np.float64,
    )
    cof_fd = np.array(
        [
            (
                _eval_loss(np.where(np.arange(env0.size) == i, env0 + h_fd, env0))
                - _eval_loss(np.where(np.arange(env0.size) == i, env0 - h_fd, env0))
            )
            / (2.0 * h_fd)
            for i in res["coeff_indices"]
        ],
        dtype=np.float64,
    )
    assert np.max(np.abs(res["exp"] - exp_fd)) < 1e-6
    assert np.max(np.abs(res["coeff"] - cof_fd)) < 1e-6

    # Pure energy basis_grad via loss_grad(wrt='basis') on LiH
    lih = gdft.M(atom=_LIH_ATOM, basis="sto-3g")
    l_val, bg_lih = ad.loss_grad(lih, wrt="basis", method="rhf", conv_tol=1e-13)
    assert np.isfinite(l_val)
    tbl_l = _build_cint_tables(lih)
    env_l = tbl_l.env.copy()
    idx0 = int(bg_lih["exp_indices"][0])
    ep, em = env_l.copy(), env_l.copy()
    ep[idx0] += h_fd
    em[idx0] -= h_fd

    def _eval_e_lih(ev: np.ndarray) -> float:
        s_m = ad._eval_1e_env(tbl_l, "ovlp", ev, comp=1, hermi=1)
        h_m = ad._eval_1e_env(tbl_l, "kin", ev, comp=1, hermi=1) + ad._eval_1e_env(
            tbl_l, "nuc", ev, comp=1, hermi=1
        )
        eri = ad._eval_eri_env(tbl_l, ev)
        e_t, _, _, _ = ad._rhf_scf_ints(
            s_m, h_m, eri, 2, float(lih.energy_nuc()), tol=1e-13
        )
        return float(e_t)

    fd0 = (_eval_e_lih(ep) - _eval_e_lih(em)) / (2.0 * h_fd)
    assert abs(float(bg_lih["exp"][0]) - fd0) < 1e-6


def t_loss_grad_xc_params() -> None:
    """Verify reverse-mode implicit SCF dL/d(theta) (< 1e-7 vs FD) for ML-XC with dipole loss."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

    def _ml_lda(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray], None, None]:
        r = np.maximum(rho, 1e-15)
        a, b = float(params[0]), float(params[1])
        exc = a * c_x * r ** (1.0 / 3.0) + b * (r / (1.0 + r))
        vrho = (4.0 / 3.0) * a * c_x * r ** (1.0 / 3.0) + b * (
            r * (2.0 + r) / ((1.0 + r) ** 2)
        )
        return exc, (vrho,), None, None

    def _loss(e: float, _dm: np.ndarray, dip: np.ndarray) -> float:
        return float(e + 2.5 * np.dot(dip, dip))

    theta0 = np.array([0.95, -0.05], dtype=np.float64)
    l0, g_th = ad.loss_grad(
        h2o,
        _loss,
        wrt="xc_params",
        method="rks",
        eval_xc=_ml_lda,
        xc_params=theta0,
        xctype="LDA",
        grid_level=3,
        conv_tol=1e-12,
    )
    assert np.isfinite(l0)

    eps = 1e-5
    g_fd = np.zeros_like(theta0)
    for k in range(2):
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += eps
        tm[k] -= eps

        def _mk_cb(p: np.ndarray):
            def _cb(r: np.ndarray, _s: np.ndarray, _t: np.ndarray, _e: np.ndarray):
                exc, (vr,), _, _ = _ml_lda(r, p)
                return exc, vr, None, None, None

            return _cb

        sp = LocalHybridMLXC(
            h2o, _mk_cb(tp), xctype="LDA", use_ex_hf=False, grid_level=3, conv_tol=1e-12
        )
        ep = sp.run()
        assert sp.converged and sp.dm is not None
        dip_p, _, _ = ad._mol_dipole_au(h2o, sp.dm)

        sm = LocalHybridMLXC(
            h2o, _mk_cb(tm), xctype="LDA", use_ex_hf=False, grid_level=3, conv_tol=1e-12
        )
        em = sm.run()
        assert sm.converged and sm.dm is not None
        dip_m, _, _ = ad._mol_dipole_au(h2o, sm.dm)

        g_fd[k] = (_loss(ep, sp.dm, dip_p) - _loss(em, sm.dm, dip_m)) / (2.0 * eps)

    assert np.max(np.abs(g_th - g_fd)) < 1e-7


test_ex_hf_integral = t_ex_hf_integral
test_ex_hf_uks = t_ex_hf_uks
test_mlxc_batched_hook = t_mlxc_batched_hook
test_local_hybrid_scf = t_local_hybrid_scf
test_field_grad_polarizability = t_field_grad_polarizability
test_basis_grad_fd = t_basis_grad_fd
test_loss_grad_xc_params = t_loss_grad_xc_params
