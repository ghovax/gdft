"""In-memory verification suite for C11 O(N) ACE MLIP and Bayesian active-learning AIMD."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from gdft import gto
from gdft._intor import get_blas_ptr
from gdft.errors import GDFTValidationError
from gdft.mlip import (
    ACEModel,
    ActiveLearningMD,
    MLIPConfig,
    make_dft_oracle,
    make_xtb_baseline,
)


def _h2o_dimer_geom() -> tuple[np.ndarray, np.ndarray]:
    species = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    xyz = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.43, 1.11, 0.08],
            [-1.41, 1.13, -0.05],
            [5.20, 0.45, 0.30],
            [6.15, -0.95, 0.90],
            [4.35, -0.20, -1.05],
        ],
        dtype=np.float64,
    )
    return species, xyz


def _water_cluster(n_mol: int) -> tuple[np.ndarray, np.ndarray]:
    side = int(np.ceil(n_mol ** (1.0 / 3.0)))
    spacing = 5.9
    species = np.empty(3 * n_mol, dtype=np.int32)
    xyz = np.empty((3 * n_mol, 3), dtype=np.float64)
    rng = np.random.default_rng(12345)
    idx = 0
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                if idx >= n_mol:
                    break
                ox = ix * spacing + 0.15 * rng.uniform(-1.0, 1.0)
                oy = iy * spacing + 0.15 * rng.uniform(-1.0, 1.0)
                oz = iz * spacing + 0.15 * rng.uniform(-1.0, 1.0)
                species[3 * idx + 0] = 0
                species[3 * idx + 1] = 1
                species[3 * idx + 2] = 1
                xyz[3 * idx + 0] = [ox, oy, oz]
                xyz[3 * idx + 1] = [ox + 1.43, oy + 1.11, oz + 0.05]
                xyz[3 * idx + 2] = [ox - 1.43, oy + 1.11, oz - 0.05]
                idx += 1
    return species, xyz


def test_mlip_defaults_dim_validation() -> None:
    cfg = MLIPConfig.c_defaults()
    assert cfg.r_cut == 8.0
    assert cfg.n_rad == 8
    assert cfg.l_max == 2
    assert cfg.prior_alpha == 1e-4
    assert cfg.noise_beta == 1e4
    assert cfg.force_weight == 1.0
    assert cfg.unc_thresh == 1e-2
    assert cfg.dt_au == 16.0
    assert cfg.det_tol == 1e-12
    assert cfg.hash_cap == 1 << 24

    for n_sp in (1, 2, 3):
        for l_max in (0, 1, 2, 3):
            c = MLIPConfig(n_species=n_sp, n_rad=8, l_max=l_max)
            m = ACEModel(c)
            n_pair = n_sp * (n_sp + 1) // 2
            expected = n_sp * (1 + n_sp * 8 + n_pair * 8 * (l_max + 1))
            assert m.dim == expected

    bad = MLIPConfig(r_cut=-1.0)
    with pytest.raises(GDFTValidationError):
        ACEModel(bad)


@pytest.mark.parametrize("l_max", [2, 3])
def test_mlip_invariance_rot_trans_perm(l_max: int) -> None:
    species, xyz = _h2o_dimer_geom()
    cfg = MLIPConfig(r_cut=8.0, n_rad=8, l_max=l_max)
    model = ACEModel(cfg, species_z=(1, 8))
    rng = np.random.default_rng(77 + l_max)
    model.weights = rng.normal(0.0, 0.25, size=model.dim)

    e0, f0, v0 = model.eval(species, xyz, want_forces=True, want_stress=True)
    assert f0 is not None and v0 is not None

    shift = np.array([12.3, -4.7, 8.1])
    et, ft, vt = model.eval(species, xyz + shift, want_forces=True, want_stress=True)
    assert ft is not None and vt is not None
    assert abs(et - e0) < 1e-12
    assert np.max(np.abs(ft - f0)) < 1e-12
    assert np.max(np.abs(vt - v0)) < 1e-12

    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    er, fr, vr = model.eval(species, xyz @ q_mat.T, want_forces=True, want_stress=True)
    assert fr is not None and vr is not None
    assert abs(er - e0) < 1e-12
    assert np.max(np.abs(fr - (f0 @ q_mat.T))) < 1e-12
    assert np.max(np.abs(vr - (q_mat @ v0 @ q_mat.T))) < 1e-12

    perm = np.array([3, 5, 1, 0, 4, 2])
    ep, fp, vp = model.eval(
        species[perm], xyz[perm], want_forces=True, want_stress=True
    )
    assert fp is not None and vp is not None
    assert abs(ep - e0) < 1e-12
    assert np.max(np.abs(fp - f0[perm])) < 1e-12
    assert np.max(np.abs(vp - v0)) < 1e-12


@pytest.mark.parametrize("l_max", [2, 3])
def test_mlip_forces_fd_h2o_dimer(l_max: int) -> None:
    species, xyz = _h2o_dimer_geom()
    cfg = MLIPConfig(r_cut=8.0, n_rad=8, l_max=l_max)
    model = ACEModel(cfg, species_z=(1, 8))
    rng = np.random.default_rng(101 + l_max)
    model.weights = rng.normal(0.0, 0.2, size=model.dim)

    e0, f_ana, _ = model.eval(species, xyz, want_forces=True, want_stress=False)
    assert f_ana is not None

    _, phi_e, phi_f = model.descriptors(species, xyz, want_phi_e=True, want_phi_f=True)
    assert phi_e is not None and phi_f is not None
    assert abs(float(phi_e @ model.weights) - e0) < 1e-12
    assert np.max(np.abs((phi_f @ model.weights).reshape(-1, 3) - f_ana)) < 1e-12

    eps = 1e-6
    f_fd = np.zeros_like(xyz)
    for i in range(xyz.shape[0]):
        for a in range(3):
            xp = xyz.copy()
            xm = xyz.copy()
            xp[i, a] += eps
            xm[i, a] -= eps
            ep, _, _ = model.eval(species, xp, want_forces=False)
            em, _, _ = model.eval(species, xm, want_forces=False)
            f_fd[i, a] = -(ep - em) / (2.0 * eps)

    assert np.max(np.abs(f_ana - f_fd)) < 1e-8


def test_mlip_periodic_lih_forces_stress_fd() -> None:
    cell = np.array(
        [
            [7.40, 0.25, 0.00],
            [0.10, 7.60, 0.15],
            [0.05, 0.00, 7.50],
        ],
        dtype=np.float64,
    )
    species = np.array([3, 1, 3, 1], dtype=np.int32)
    frac = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.50, 0.50, 0.50],
            [0.52, 0.03, 0.48],
            [0.02, 0.49, 0.04],
        ],
        dtype=np.float64,
    )
    xyz = frac @ cell

    cfg = MLIPConfig(r_cut=8.0, n_rad=8, l_max=2)
    model = ACEModel(cfg, species_z=(1, 3))
    rng = np.random.default_rng(2025)
    model.weights = rng.normal(0.0, 0.15, size=model.dim)

    e0, f_ana, s_ana = model.eval(
        species, xyz, cell=cell, want_forces=True, want_stress=True
    )
    assert f_ana is not None and s_ana is not None
    assert np.max(np.abs(s_ana - s_ana.T)) < 1e-12

    _, phi_e, phi_f = model.descriptors(
        species, xyz, cell=cell, want_phi_e=True, want_phi_f=True
    )
    assert phi_e is not None and phi_f is not None
    assert abs(float(phi_e @ model.weights) - e0) < 1e-12
    assert np.max(np.abs((phi_f @ model.weights).reshape(-1, 3) - f_ana)) < 1e-12

    eps = 1e-6
    f_fd = np.zeros_like(xyz)
    for i in range(xyz.shape[0]):
        for a in range(3):
            xp = xyz.copy()
            xm = xyz.copy()
            xp[i, a] += eps
            xm[i, a] -= eps
            ep, _, _ = model.eval(species, xp, cell=cell, want_forces=False)
            em, _, _ = model.eval(species, xm, cell=cell, want_forces=False)
            f_fd[i, a] = -(ep - em) / (2.0 * eps)
    assert np.max(np.abs(f_ana - f_fd)) < 1e-8

    vol = abs(float(np.linalg.det(cell)))
    s_fd = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            dp = np.eye(3)
            dm = np.eye(3)
            dp[a, b] += eps
            dm[a, b] -= eps
            ep, _, _ = model.eval(
                species, xyz @ dp.T, cell=cell @ dp.T, want_forces=False
            )
            em, _, _ = model.eval(
                species, xyz @ dm.T, cell=cell @ dm.T, want_forces=False
            )
            s_fd[a, b] = (ep - em) / (2.0 * eps * vol)
    assert np.max(np.abs(s_ana - s_fd)) < 1e-8


def test_mlip_linear_scaling_water_clusters() -> None:
    sp_small, xyz_small = _water_cluster(36)
    sp_large, xyz_large = _water_cluster(334)
    assert sp_small.size == 108
    assert sp_large.size == 1002

    cfg = MLIPConfig(r_cut=8.0, n_rad=8, l_max=2, n_species=2, nthreads=1)
    model = ACEModel(cfg)
    rng = np.random.default_rng(9)
    model.weights = rng.normal(0.0, 0.1, size=model.dim)

    model.eval(sp_small, xyz_small, want_forces=True)
    model.eval(sp_large, xyz_large, want_forces=True)

    t0 = time.perf_counter()
    for _ in range(5):
        e_s, f_s, _ = model.eval(sp_small, xyz_small, want_forces=True)
    dt_small = (time.perf_counter() - t0) / 5.0

    t1 = time.perf_counter()
    for _ in range(5):
        e_l, f_l, _ = model.eval(sp_large, xyz_large, want_forces=True)
    dt_large = (time.perf_counter() - t1) / 5.0

    assert np.isfinite(e_s) and np.isfinite(e_l)
    assert f_s is not None and f_l is not None
    assert dt_large < 0.050, (
        f"1002-atom eval took {dt_large * 1e3:.2f} ms (limit 50 ms)"
    )
    assert (dt_large / max(dt_small, 1e-6)) < 15.0


def test_mlip_bayes_online_matches_batch_monotonic_unc() -> None:
    species, xyz0 = _h2o_dimer_geom()
    cfg = MLIPConfig(
        r_cut=8.0, n_rad=4, l_max=2, prior_alpha=1e-1, noise_beta=1e2, force_weight=1.0
    )
    online = ACEModel(cfg, species_z=(1, 8))
    batch = ACEModel(cfg, species_z=(1, 8))

    rng = np.random.default_rng(314)
    w_true = rng.normal(0.0, 0.1, size=online.dim)
    ref = ACEModel(cfg, species_z=(1, 8))
    ref.weights = w_true

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    blas_ptr = get_blas_ptr(mol)

    probe_xyz = xyz0 + rng.normal(0.0, 0.04, size=xyz0.shape)
    phi_list: list[np.ndarray] = []
    tgt_list: list[float] = []
    prec_list: list[float] = []
    unc_hist: list[float] = []

    ev0, fu0 = online.uncertainty(species, probe_xyz, blas_ptr=blas_ptr)
    assert ev0 is not None and fu0 is not None
    unc_hist.append(float(np.max(fu0)))

    for k in range(6):
        xk = xyz0 + rng.normal(0.0, 0.05, size=xyz0.shape)
        ek, fk, _ = ref.eval(species, xk, want_forces=True)
        assert fk is not None
        _, phi_e, phi_f = online.descriptors(
            species, xk, want_phi_e=True, want_phi_f=True
        )
        assert phi_e is not None and phi_f is not None

        phi_list.append(phi_e[None, :])
        tgt_list.append(ek)
        prec_list.append(cfg.noise_beta)

        phi_list.append(phi_f)
        tgt_list.extend(fk.ravel().tolist())
        prec_list.extend([cfg.noise_beta * cfg.force_weight] * fk.size)

        online.update_frame(species, xk, ek, fk, blas_ptr=blas_ptr)
        evk, fuk = online.uncertainty(species, probe_xyz, blas_ptr=blas_ptr)
        assert evk is not None and fuk is not None
        assert evk <= ev0 + 1e-12
        unc_hist.append(float(np.max(fuk)))

    for prev, curr in itertools.pairwise(unc_hist):
        assert curr <= prev + 1e-12
    assert unc_hist[-1] < unc_hist[0]

    phi_all = np.vstack(phi_list)
    tgt_all = np.asarray(tgt_list, dtype=np.float64)
    prec_all = np.asarray(prec_list, dtype=np.float64)

    w_batch, cov_batch = batch.solve_batch(
        phi_all, tgt_all, prec_all, blas_ptr=blas_ptr
    )
    assert np.max(np.abs(online.weights - w_batch)) < 1e-9
    assert np.max(np.abs(online.cov - cov_batch)) < 1e-9

    batch_auto = ACEModel(cfg, species_z=(1, 8))
    w_nb, cov_nb = batch_auto.solve_batch(phi_all, tgt_all, prec_all, blas_ptr=None)
    assert np.max(np.abs(w_nb - w_batch)) < 1e-9
    assert np.max(np.abs(cov_nb - cov_batch)) < 1e-9

    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    lib = require_lib_gdft()
    raw = cfg.c_struct()
    w_tmp = np.zeros(online.dim, dtype=np.float64)
    c_tmp = np.eye(online.dim, dtype=np.float64)
    rc_solve = lib.gdft_mlip_bayes_solve(
        None,
        ctypes.byref(raw),
        phi_all.shape[0],
        phi_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prec_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_solve == ffi.GDFT_ERR_PARAM
    rc_upd = lib.gdft_mlip_bayes_update(
        None,
        ctypes.byref(raw),
        phi_all.shape[0],
        phi_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tgt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prec_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_upd == ffi.GDFT_ERR_PARAM


def test_mlip_active_learning_aimd_h2o_pbe() -> None:
    mol = gto.M(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (1.46, 1.12, 0.0)),
            ("H", (-1.42, 1.10, 0.0)),
        ],
        basis="sto-3g",
        unit="Bohr",
    )
    species = np.array([8, 1, 1], dtype=np.int32)
    xyz0 = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    masses_amu = np.array([15.999, 1.008, 1.008], dtype=np.float64)

    cfg = MLIPConfig(
        r_cut=8.0,
        n_rad=4,
        l_max=2,
        prior_alpha=1e-2,
        noise_beta=1e6,
        force_weight=1.0,
        unc_thresh=1e-2,
        dt_au=16.0,
        friction_au=0.0,
    )
    model = ACEModel(cfg, species_z=(1, 8))
    oracle = make_dft_oracle(mol, xc="PBE", nthreads=2)
    driver = ActiveLearningMD(model, oracle, mol_blas=mol)

    n_steps = 24
    res = driver.run(
        species,
        xyz0,
        masses_amu,
        n_steps=n_steps,
        vel0=np.zeros_like(xyz0),
        init_frames=2,
    )

    assert res.positions.shape == (n_steps + 1, 3, 3)
    assert res.mlip_calls > 0
    assert res.dft_calls < (n_steps + 1)
    first_half = int(np.sum(res.dft_mask[: (n_steps // 2) + 1]))
    second_half = int(np.sum(res.dft_mask[(n_steps // 2) + 1 :]))
    assert second_half < first_half

    e_drift = float(np.max(np.abs(res.energies_tot - res.energies_tot[0])))
    assert e_drift < 5e-3, f"NVE energy drift too large: {e_drift:.3e} Ha"


def test_mlip_delta_ml_xtb_langevin() -> None:
    mol = gto.M(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (1.44, 1.11, 0.0)),
            ("H", (-1.44, 1.11, 0.0)),
        ],
        basis="sto-3g",
        unit="Bohr",
    )
    species = np.array([8, 1, 1], dtype=np.int32)
    xyz0 = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    masses_amu = np.array([15.999, 1.008, 1.008], dtype=np.float64)

    cfg = MLIPConfig(
        r_cut=8.0,
        n_rad=4,
        l_max=2,
        prior_alpha=1e-2,
        noise_beta=1e6,
        unc_thresh=5e-2,
        dt_au=16.0,
        friction_au=1e-3,
        temp_k=300.0,
        rng_seed=7,
    )
    model = ACEModel(cfg, species_z=(1, 8))
    oracle = make_dft_oracle(mol, xc="PBE", nthreads=2)
    baseline = make_xtb_baseline(mol, nthreads=2)
    driver = ActiveLearningMD(model, oracle, baseline=baseline, mol_blas=mol)

    res = driver.run(species, xyz0, masses_amu, n_steps=12, temp_k=300.0, init_frames=1)
    assert np.all(np.isfinite(res.energies_tot))
    assert np.all(np.isfinite(res.positions))
    assert res.dft_calls >= 1
    assert res.mlip_calls >= 1
