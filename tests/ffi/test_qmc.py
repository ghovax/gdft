"""Tests for native C11 Slater-Jastrow VMC and Fixed-Node DMC."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import gto, qmc, scf


def _build_mf(atom: str, basis: str, *, spin: int = 0, cart: bool = False):
    mol = gto.Mole()
    mol.atom = atom
    mol.basis = basis
    mol.spin = spin
    mol.cart = cart
    mol.verbose = 0
    mol.build()
    mf = scf.UHF(mol) if spin != 0 else scf.RHF(mol)
    mf.kernel()
    assert mf.converged
    return mf


def _fd_check(mf, pos: np.ndarray, cfg: qmc.QMCConfig) -> tuple[float, float]:
    w0 = qmc.eval_wfn(mf, pos, cfg=cfg)
    h_g = 1e-5
    h_l = 1e-3
    ne = pos.shape[0]
    grad_fd = np.zeros_like(w0.grad)
    lap_fd = np.zeros_like(w0.lap)
    for i in range(ne):
        for c in range(3):
            p_p = pos.copy()
            p_m = pos.copy()
            p_p[i, c] += h_g
            p_m[i, c] -= h_g
            wp = qmc.eval_wfn(mf, p_p, cfg=cfg)
            wm = qmc.eval_wfn(mf, p_m, cfg=cfg)
            grad_fd[i, c] = (wp.log_psi - wm.log_psi) / (2.0 * h_g)

            pts = []
            for k in (-2, -1, 1, 2):
                pk = pos.copy()
                pk[i, c] += k * h_l
                wk = qmc.eval_wfn(mf, pk, cfg=cfg)
                pts.append(
                    (wk.sign_psi * w0.sign_psi) * np.exp(wk.log_psi - w0.log_psi)
                )
            r_m2, r_m1, r_p1, r_p2 = pts
            lap_fd[i] += (-r_p2 + 16.0 * r_p1 - 30.0 + 16.0 * r_m1 - r_m2) / (
                12.0 * h_l * h_l
            )

    max_g = float(np.max(np.abs(w0.grad - grad_fd)))
    max_l = float(np.max(np.abs(w0.lap - lap_fd)))
    return max_g, max_l


@pytest.mark.parametrize(
    ("atom", "basis", "spin", "cart", "pos"),
    [
        ("He 0 0 0", "cc-pvdz", 0, False, [[0.35, -0.22, 0.41], [-0.28, 0.51, -0.19]]),
        (
            "H 0 0 -0.37; H 0 0 0.37",
            "cc-pvdz",
            0,
            False,
            [[0.21, -0.34, -0.52], [-0.31, 0.27, 0.63]],
        ),
        (
            "Li 0 0 0; H 0 0 1.595",
            "6-31g*",
            0,
            True,
            [
                [0.18, -0.24, 0.15],
                [-0.22, 0.19, 2.81],
                [0.43, 0.31, -0.29],
                [-0.37, -0.16, 2.45],
            ],
        ),
        (
            "Li 0 0 0",
            "cc-pvdz",
            1,
            False,
            [[0.21, -0.18, 0.25], [-0.62, 0.55, -0.44], [0.19, 0.27, -0.21]],
        ),
    ],
)
@pytest.mark.parametrize("use_jastrow", [False, True])
def test_qmc_wfn_fd(
    atom: str,
    basis: str,
    spin: int,
    cart: bool,
    pos: list[list[float]],
    use_jastrow: bool,
) -> None:
    mf = _build_mf(atom, basis, spin=spin, cart=cart)
    cfg = qmc.default_config()
    cfg.use_jastrow = use_jastrow
    cfg.jastrow_b_ud = 0.85
    cfg.jastrow_b_uu = 1.25
    cfg.jastrow_c_en = -0.15 if use_jastrow else 0.0
    cfg.jastrow_d_en = 1.2
    max_g, max_l = _fd_check(mf, np.asarray(pos, dtype=np.float64), cfg)
    assert max_g < 1e-7, f"gradient mismatch {max_g:.3e}"
    assert max_l < 1e-7, f"laplacian mismatch {max_l:.3e}"


def test_qmc_vmc_he_h2() -> None:
    for atom, basis in [
        ("He 0 0 0", "cc-pvtz"),
        ("H 0 0 -0.37042; H 0 0 0.37042", "cc-pvtz"),
    ]:
        mf = _build_mf(atom, basis)
        vmc_slater = qmc.VMC(
            mf,
            n_walkers=256,
            n_blocks=64,
            n_steps_block=16,
            n_equil_blocks=16,
            vmc_step=0.5,
            seed=42,
            use_jastrow=False,
        )
        e_slater = vmc_slater.kernel()
        assert 0.2 < vmc_slater.accept_rate < 0.98
        assert abs(e_slater - mf.e_tot) < max(3.5 * vmc_slater.stderr, 0.015), (
            f"Slater VMC {e_slater:.6f} +/- {vmc_slater.stderr:.6f} vs HF {mf.e_tot:.6f}"
        )

        vmc_sj = qmc.VMC(
            mf,
            n_walkers=256,
            n_blocks=64,
            n_steps_block=16,
            n_equil_blocks=16,
            vmc_step=0.5,
            seed=42,
            use_jastrow=True,
            jastrow_b_ud=0.5,
        )
        e_sj = vmc_sj.kernel()
        assert e_sj < mf.e_tot - 0.01, f"SJ VMC {e_sj:.6f} not below HF {mf.e_tot:.6f}"
        assert vmc_sj.var_e < vmc_slater.var_e, (
            f"Jastrow variance {vmc_sj.var_e:.4f} not lower than Slater {vmc_slater.var_e:.4f}"
        )


def test_qmc_jastrow_fit() -> None:
    mf = _build_mf("He 0 0 0", "cc-pvtz")
    vmc_init = qmc.VMC(
        mf,
        n_walkers=256,
        n_blocks=48,
        n_steps_block=16,
        n_equil_blocks=8,
        vmc_step=0.5,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=2.5,
    )
    e_init = vmc_init.kernel()
    vmc_fit = qmc.VMC(
        mf,
        n_walkers=256,
        n_blocks=48,
        n_steps_block=16,
        n_equil_blocks=8,
        vmc_step=0.5,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=2.5,
        jastrow_sr_iter=8,
    )
    res = vmc_fit.fit_jastrow()
    assert res.jastrow_b_ud < 2.25
    assert res.energy < e_init
    assert res.energy < mf.e_tot
    assert res.var_e < vmc_init.var_e
    assert 0.125 <= res.jastrow_b_ud <= 16.0
    assert res.stderr > 0.0


def test_qmc_dmc_he_h2() -> None:
    cases = [
        ("He 0 0 0", "cc-pvtz", -2.903724),
        ("H 0 0 -0.37042; H 0 0 0.37042", "cc-pvtz", -1.174475),
    ]
    for atom, basis, e_exact in cases:
        mf = _build_mf(atom, basis)
        dmc = qmc.DMC(
            mf,
            n_walkers=256,
            n_blocks=64,
            n_steps_block=16,
            n_equil_blocks=16,
            dmc_dt=0.015625,
            seed=42,
            use_jastrow=True,
            jastrow_b_ud=0.5,
        )
        e_dmc = dmc.kernel()
        assert e_dmc < mf.e_tot - 0.025, (
            f"DMC {e_dmc:.6f} did not recover correlation below HF {mf.e_tot:.6f}"
        )
        assert abs(e_dmc - e_exact) < max(3.5 * dmc.stderr, 0.008), (
            f"DMC {e_dmc:.6f} +/- {dmc.stderr:.6f} vs exact {e_exact:.6f}"
        )


def test_qmc_deterministic_threads() -> None:
    mf = _build_mf("He 0 0 0", "cc-pvdz")
    v1 = qmc.VMC(
        mf,
        n_walkers=64,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=123,
        nthreads=1,
    )
    v4 = qmc.VMC(
        mf,
        n_walkers=64,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=123,
        nthreads=4,
    )
    assert v1.kernel() == v4.kernel()
    assert v1.stderr == v4.stderr
    assert v1.var_e == v4.var_e
    assert v1.accept_rate == v4.accept_rate

    d1 = qmc.DMC(
        mf,
        n_walkers=64,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=123,
        nthreads=1,
    )
    d4 = qmc.DMC(
        mf,
        n_walkers=64,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=123,
        nthreads=4,
    )
    assert d1.kernel() == d4.kernel()
    assert d1.stderr == d4.stderr
    assert d1.var_e == d4.var_e
    assert d1.e_trial == d4.e_trial


def test_qmc_uhf_li() -> None:
    mf = _build_mf("Li 0 0 0", "cc-pvdz", spin=1)
    vmc = qmc.VMC(
        mf,
        n_walkers=128,
        n_blocks=32,
        n_steps_block=16,
        n_equil_blocks=12,
        vmc_step=0.25,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=0.5,
        jastrow_b_uu=0.5,
    )
    e_vmc = vmc.kernel()
    assert e_vmc < mf.e_tot
    dmc = qmc.DMC(
        mf,
        n_walkers=128,
        n_blocks=32,
        n_steps_block=16,
        n_equil_blocks=12,
        dmc_dt=0.015625,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=0.5,
        jastrow_b_uu=0.5,
    )
    e_dmc = dmc.kernel()
    assert e_dmc < mf.e_tot - 0.015
    assert abs(e_dmc - (-7.4781)) < max(4.0 * dmc.stderr, 0.025)


def test_qmc_config_defaults() -> None:
    cfg = qmc.default_config()
    assert cfg.n_walkers == 128
    assert cfg.n_blocks == 64
    assert cfg.n_steps_block == 16
    assert cfg.n_equil_blocks == 16
    assert cfg.vmc_step == 0.5
    assert cfg.dmc_dt == 0.015625
    assert cfg.seed == 42
    assert cfg.use_jastrow is True
    assert cfg.jastrow_b_ud == 1.0
    assert cfg.jastrow_b_uu == 1.0
    assert cfg.jastrow_c_en == 0.0
    assert cfg.jastrow_d_en == 1.0
    assert cfg.r_min == 1e-12
    assert cfg.det_min == 1e-300
    assert cfg.init_retries == 64
    assert cfg.jastrow_b_min == 0.125
    assert cfg.jastrow_b_max == 16.0
    assert cfg.jastrow_c_max == 2.0
    assert cfg.sr_pivot_cut == 1e-18
    assert cfg.sr_ess_min == 0.25
    assert cfg.sr_diag_shift == 1e-6
    assert cfg.sr_bt_steps == 8
    assert cfg.sr_bt_scale == 0.5
    assert cfg.dmc_ecut_min == 2.0
    assert cfg.dmc_ecut_scale == 2.0
    assert cfg.dmc_exp_clamp == 10.0
    assert gdft.qmc is qmc
