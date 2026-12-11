"""Strict ctypes parity tests for all 16 Python config dataclasses and CASSCF cloning."""

from __future__ import annotations

import numpy as np
import pytest
from gdft import gto, scf
from gdft.dynamics import AIMSConfig, FSSHConfig, MASHConfig, WTMetaDConfig
from gdft.geomopt import MECIConfig, SellaConfig
from gdft.hessian import HutchPPConfig, ModeTrackConfig, TTVibConfig
from gdft.mcscf import CASSCF, DMRGOptions, SHCIOptions
from gdft.solvent import GCDFTConfig
from gdft.tdscf import BPCGConfig, CVSConfig, DavidsonConfig, VibronicConfig


def _check_fields(c_obj: object, expected: dict[str, object]) -> None:
    assert set(c_obj.__dict__.keys()) == set(), (
        f"Dropped attributes in {type(c_obj).__name__}: {sorted(c_obj.__dict__.keys())}"
    )
    field_names = {name for name, _ in type(c_obj)._fields_}
    for key, val in expected.items():
        assert key in field_names, (
            f"{key!r} missing from {type(c_obj).__name__}._fields_"
        )
        got = getattr(c_obj, key)
        if isinstance(val, float):
            assert got == pytest.approx(val, rel=0.0, abs=1e-15)
        else:
            assert got == val


def _check_ptr(c_obj: object, name: str, expected: list[float]) -> None:
    ptr = getattr(c_obj, name)
    assert bool(ptr), f"Null pointer for {type(c_obj).__name__}.{name}"
    got = [ptr[i] for i in range(len(expected))]
    assert got == pytest.approx(expected, rel=0.0, abs=1e-15)


def test_fssh_cfg() -> None:
    cfg = FSSHConfig(
        nstates=4,
        init_state=2,
        nsteps=250,
        elec_substeps=35,
        dt_fs=0.125,
        edc_c=0.25,
        rng_seed=987654321,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "nstates": 4,
            "init_state": 2,
            "nsteps": 250,
            "elec_substeps": 35,
            "dt_fs": 0.125,
            "edc_c": 0.25,
            "rng_seed": 987654321,
        },
    )


def test_mash_cfg() -> None:
    cfg = MASHConfig(
        dof=3,
        nstates=4,
        init_state=2,
        nsteps=150,
        elec_substeps=15,
        n_traj=8,
        nthreads=2,
        seed=4242,
        dt=5.5,
    )
    c, keep = cfg.to_c(
        mass=[1836.1, 1836.2, 1836.3],
        x0=[0.1, -0.2, 0.3],
        v0=[0.01, 0.02, -0.03],
    )
    assert len(keep) == 3
    _check_fields(
        c,
        {
            "dof": 3,
            "nstates": 4,
            "init_state": 2,
            "nsteps": 150,
            "elec_substeps": 15,
            "n_traj": 8,
            "nthreads": 2,
            "seed": 4242,
            "dt": 5.5,
        },
    )
    _check_ptr(c, "mass", [1836.1, 1836.2, 1836.3])
    _check_ptr(c, "x0", [0.1, -0.2, 0.3])
    _check_ptr(c, "v0", [0.01, 0.02, -0.03])


def test_aims_cfg() -> None:
    cfg = AIMSConfig(
        dof=2,
        nstates=3,
        init_state=2,
        nsteps=75,
        max_tbf=48,
        nthreads=2,
        dt=4.25,
        spawn_thresh=0.05,
        min_overlap=0.75,
    )
    c, keep = cfg.to_c(
        mass=[1836.0, 29150.0],
        alpha=[4.7, 12.5],
        x0=[0.2, -0.4],
        p0=[1.5, -2.5],
    )
    assert len(keep) == 4
    _check_fields(
        c,
        {
            "dof": 2,
            "nstates": 3,
            "init_state": 2,
            "nsteps": 75,
            "max_tbf": 48,
            "nthreads": 2,
            "dt": 4.25,
            "spawn_thresh": 0.05,
            "min_overlap": 0.75,
        },
    )
    _check_ptr(c, "mass", [1836.0, 29150.0])
    _check_ptr(c, "alpha", [4.7, 12.5])
    _check_ptr(c, "x0", [0.2, -0.4])
    _check_ptr(c, "p0", [1.5, -2.5])


def test_wtmetad_cfg() -> None:
    cfg = WTMetaDConfig(
        dof=2,
        n_cv=2,
        nsteps=500,
        deposit_stride=15,
        nthreads=2,
        dt=12.5,
        temp_k=350.0,
        delta_t_k=1200.0,
        hill_h0=2.5e-3,
        hill_sigma=[0.15, 0.25],
        gamma_langevin=0.02,
        seed=777,
    )
    c, keep = cfg.to_c(
        mass=[1836.0, 1836.0],
        x0=[0.5, -0.5],
        v0=[0.04, -0.04],
    )
    assert len(keep) == 4
    _check_fields(
        c,
        {
            "dof": 2,
            "n_cv": 2,
            "nsteps": 500,
            "deposit_stride": 15,
            "nthreads": 2,
            "dt": 12.5,
            "temp_k": 350.0,
            "delta_t_k": 1200.0,
            "hill_h0": 2.5e-3,
            "gamma_langevin": 0.02,
            "seed": 777,
        },
    )
    _check_ptr(c, "hill_sigma", [0.15, 0.25])
    _check_ptr(c, "mass", [1836.0, 1836.0])
    _check_ptr(c, "x0", [0.5, -0.5])
    _check_ptr(c, "v0", [0.04, -0.04])


def test_modetrack_cfg() -> None:
    cfg = ModeTrackConfig(
        max_iter=35,
        track_lowest=False,
        res_tol=5e-7,
        fd_step=2e-4,
        use_analytic_hv=False,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "max_iter": 35,
            "track_lowest": 0,
            "res_tol": 5e-7,
            "fd_step": 2e-4,
            "use_analytic_hv": 0,
        },
    )


def test_hutchpp_cfg() -> None:
    cfg = HutchPPConfig(
        n_sketch=18,
        n_probes=24,
        lanczos_steps=20,
        rng_seed=123456,
        fd_step=5e-5,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "n_sketch": 18,
            "n_probes": 24,
            "lanczos_steps": 20,
            "rng_seed": 123456,
            "fd_step": 5e-5,
        },
    )


def test_ttvib_cfg() -> None:
    cfg = TTVibConfig(
        d_modal=10,
        max_rank=24,
        n_sweeps=6,
        n_states=4,
        target_cm=1650.5,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "d_modal": 10,
            "max_rank": 24,
            "n_sweeps": 6,
            "n_states": 4,
            "target_cm": 1650.5,
        },
    )


def test_meci_cfg() -> None:
    cfg = MECIConfig(
        state_i=1,
        state_j=2,
        nstates=4,
        max_steps=120,
        gap_tol=5e-5,
        gmax_tol=2e-4,
        max_step=0.08,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "state_i": 1,
            "state_j": 2,
            "nstates": 4,
            "max_steps": 120,
            "gap_tol": 5e-5,
            "gmax_tol": 2e-4,
            "max_step": 0.08,
        },
    )


def test_sella_cfg() -> None:
    cfg = SellaConfig(
        dof=9,
        max_iter=65,
        diag_iter=16,
        nthreads=2,
        tol_gmax=2e-5,
        tol_grms=5e-6,
        trust_r=0.22,
        fd_step=3e-4,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "dof": 9,
            "max_iter": 65,
            "diag_iter": 16,
            "nthreads": 2,
            "tol_gmax": 2e-5,
            "tol_grms": 5e-6,
            "trust_r": 0.22,
            "fd_step": 3e-4,
        },
    )


def test_gcdft_cfg() -> None:
    cfg = GCDFTConfig(
        mu_e_ha=-0.185,
        u_she_v=0.45,
        use_u_she=True,
        temp_k=298.15,
        smear_ha=1e-3,
        eps_solv=36.6,
        kappa_bohr=0.08,
        max_iter=90,
        tol=1e-9,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "mu_e_ha": -0.185,
            "u_she_v": 0.45,
            "use_u_she": 1,
            "temp_k": 298.15,
            "smear_ha": 1e-3,
            "eps_solv": 36.6,
            "kappa_bohr": 0.08,
            "max_iter": 90,
            "tol": 1e-9,
        },
    )


def test_davidson_cfg() -> None:
    cfg = DavidsonConfig(
        nroots=5,
        ntrack=7,
        maxsub=96,
        maxit=80,
        tol=1e-7,
        precond_flr=2e-4,
        orth_tol=1e-11,
        probe_tol=1e-3,
        use_max_norm=True,
        nthreads=2,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "nroots": 5,
            "ntrack": 7,
            "maxsub": 96,
            "maxit": 80,
            "tol": 1e-7,
            "precond_flr": 2e-4,
            "orth_tol": 1e-11,
            "probe_tol": 1e-3,
            "use_max_norm": 1,
            "nthreads": 2,
        },
    )


def test_bpcg_cfg() -> None:
    cfg = BPCGConfig(
        maxit=75,
        tol=1e-9,
        denom_flr=1e-24,
        use_max_norm=True,
        rel_tol=False,
        nthreads=2,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "maxit": 75,
            "tol": 1e-9,
            "denom_flr": 1e-24,
            "use_max_norm": 1,
            "rel_tol": 0,
            "nthreads": 2,
        },
    )


def test_vibronic_cfg() -> None:
    cfg = VibronicConfig(
        nmodes=2,
        spec_type=1,
        n_fft=2048,
        nthreads=2,
        use_ht=True,
        temp_k=150.0,
        e_00=0.125,
        gamma_hwhm=5e-4,
        sigma_gauss=1e-3,
        dt=2.5,
        K_shift=np.array([0.3, -0.4], dtype=np.float64),
    )
    c, keep = cfg.to_c(
        w_init=[0.004, 0.008],
        w_final=[0.0045, 0.0075],
        J_dusch=[[0.98, 0.2], [-0.2, 0.98]],
        mu_0=[0.5, -0.25, 0.75],
        m_0=[0.01, 0.02, -0.03],
        dmu_dq=[[0.1, 0.2, 0.3], [-0.1, 0.0, 0.4]],
    )
    assert len(keep) == 5
    _check_fields(
        c,
        {
            "nmodes": 2,
            "spec_type": 1,
            "n_fft": 2048,
            "nthreads": 2,
            "use_ht": 1,
            "temp_k": 150.0,
            "e_00": 0.125,
            "gamma_hwhm": 5e-4,
            "sigma_gauss": 1e-3,
            "dt": 2.5,
        },
    )
    _check_ptr(c, "w_init", [0.004, 0.008])
    _check_ptr(c, "w_final", [0.0045, 0.0075])
    _check_ptr(c, "J_dusch", [0.98, 0.2, -0.2, 0.98])
    _check_ptr(c, "K_shift", [0.3, -0.4])
    _check_ptr(c, "dmu_dq", [0.1, 0.2, 0.3, -0.1, 0.0, 0.4])
    assert list(c.mu_0) == pytest.approx([0.5, -0.25, 0.75], rel=0.0, abs=1e-15)
    assert list(c.m_0) == pytest.approx([0.01, 0.02, -0.03], rel=0.0, abs=1e-15)


def test_cvs_cfg() -> None:
    cfg = CVSConfig(
        core_lo=0,
        core_hi=2,
        atom_idx=1,
        shell_l=1,
        nstates=8,
        paired=True,
        triplet=True,
        use_rel_shift=True,
        n_rixs_out=64,
        rixs_w_in=19.5,
        rixs_w_min=18.0,
        rixs_w_max=20.0,
        rixs_gamma=0.008,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "core_lo": 0,
            "core_hi": 2,
            "atom_idx": 1,
            "shell_l": 1,
            "nstates": 8,
            "paired": 1,
            "triplet": 1,
            "use_rel_shift": 1,
            "n_rixs_out": 64,
            "rixs_w_in": 19.5,
            "rixs_w_min": 18.0,
            "rixs_w_max": 20.0,
            "rixs_gamma": 0.008,
        },
    )


def test_shci_opts() -> None:
    cfg = SHCIOptions(
        n_act_e=6,
        n_act_o=6,
        eps1=2e-4,
        eps2=5e-8,
        max_dets=32768,
        max_iter=16,
        n_roots=3,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "n_act_e": 6,
            "n_act_o": 6,
            "eps1": 2e-4,
            "eps2": 5e-8,
            "max_dets": 32768,
            "max_iter": 16,
            "n_roots": 3,
        },
    )


def test_dmrg_opts() -> None:
    cfg = DMRGOptions(
        n_act_e=8,
        n_act_o=8,
        max_bond=128,
        max_sweeps=20,
        tol=1e-9,
        svd_cut=1e-11,
    )
    c = cfg.to_c()
    _check_fields(
        c,
        {
            "n_act_e": 8,
            "n_act_o": 8,
            "max_bond": 128,
            "max_sweeps": 20,
            "tol": 1e-9,
            "svd_cut": 1e-11,
        },
    )


def test_casscf_sa_opts() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    mc = CASSCF(
        mf,
        2,
        2,
        fcisolver="shci",
        eps1=3e-4,
        eps2=4e-8,
        max_sweeps=19,
    )
    sa = mc.state_average((0.5, 0.5))
    assert sa is not mc
    assert sa.fcisolver == "shci"
    assert sa.eps1 == pytest.approx(3e-4, rel=0.0, abs=1e-15)
    assert sa.eps2 == pytest.approx(4e-8, rel=0.0, abs=1e-15)
    assert sa.max_sweeps == 19
    assert sa.weights == (0.5, 0.5)
