"""Pytest suite for ML SCF controller v2 C parity, 16-feature lockstep, OOD disjointness, and smoke test."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scf_ctrl.data import (
    ID_CASES,
    ID_MOLS,
    OOD_CASES,
    OOD_CASES_V1,
    OOD_MOLS,
    assert_disjoint_splits,
    augment_full_state_space,
)
from tools.scf_ctrl.export import (
    parse_c_arrays,
    patch_c_weights,
    verify_c_parity,
)
from tools.scf_ctrl.features import FEAT_DIM, FEAT_NAMES, make_feat
from tools.scf_ctrl.model import train_distilled_mlp
from tools.scf_ctrl.wsp_lp import wsp_mine_weak_spots, wsp_refine_lp


def test_scf_ctrl_disjoint_ood_splits() -> None:
    """Verify strict chemical disjointness between ID and expanded OOD suites."""
    assert_disjoint_splits()
    assert len(ID_MOLS) >= 20 and len(OOD_MOLS) >= 30
    assert len(ID_CASES) >= 30 and len(OOD_CASES_V1) >= 25 and len(OOD_CASES) >= 40
    assert set(ID_MOLS).isdisjoint(set(OOD_MOLS))


def test_scf_ctrl_feat_lockstep_v2() -> None:
    """Verify 16-feature C/Python lockstep for stall_ratio, de_flip_rate, err_accel, gap_delta, regime."""
    assert FEAT_DIM == 16
    assert FEAT_NAMES[6] == "stall_ratio"
    assert FEAT_NAMES[12:] == (
        "de_flip_rate",
        "err_accel",
        "gap_delta",
        "regime_dft_rsh",
    )
    f_fast = make_feat(
        5,
        1e-4,
        1e-3,
        -0.01,
        0.0,
        0.25,
        0.0,
        4,
        0,
        0,
        stall_ratio=-3.0,
        de_flip_rate=0.0,
        err_accel=-3.0,
        gap_delta=0.10,
        regime_dft_rsh=0.0,
    )
    f_osc = make_feat(
        10,
        1.0,
        0.5,
        0.2,
        0.5,
        0.01,
        1.0,
        8,
        3,
        0,
        stall_ratio=4.0,
        de_flip_rate=0.75,
        err_accel=3.0,
        gap_delta=-0.10,
        regime_dft_rsh=1.0,
    )
    f_crs = make_feat(
        5,
        1e-2,
        1e-2,
        0.0,
        0.0,
        0.05,
        0.0,
        4,
        0,
        1,
        stall_ratio=1.5,
        de_flip_rate=0.8,
        err_accel=0.5,
        gap_delta=0.0,
        regime_dft_rsh=0.5,
    )
    assert f_fast.shape == (FEAT_DIM,) and f_fast.dtype == np.float32
    assert (
        float(f_fast[6]) == -1.0 and float(f_osc[6]) == 1.0 and float(f_crs[6]) == 0.0
    )
    assert (
        float(f_fast[12]) == 0.0
        and float(f_osc[12]) == 0.75
        and float(f_crs[12]) == 0.0
    )
    assert float(f_fast[13]) == -1.0 and float(f_osc[13]) == 1.0
    assert float(f_fast[14]) == 1.0 and float(f_osc[14]) == -1.0
    assert (
        float(f_fast[15]) == 0.0 and float(f_crs[15]) == 0.5 and float(f_osc[15]) == 1.0
    )


def test_scf_ctrl_c_parity() -> None:
    """Verify compiled libgdft gdft_scf_ctrl_v2_f and gdft_scf_ctrl_f match Python float32."""
    c_weights = parse_c_arrays(ROOT / "src/scf/scf_ctrl.c")
    parity = verify_c_parity(c_weights, build_dir=ROOT / "build", tol=1e-6)
    assert parity["overall"]["max_abs_err"] < 1e-6
    for suite in ("random", "boundary", "saturation", "legacy_v1"):
        assert int(parity[suite]["n"]) > 0
        assert float(parity[suite]["max_abs_err"]) < 1e-6


def test_scf_ctrl_train_smoke(tmp_path: Path) -> None:
    """Smoke test 16->32->32->4 distilled Pre-LN Residual MLP, sparse WSP-LP, Platt, and C export."""
    seed = 42
    rng = np.random.default_rng(seed)
    x_tr_r, y_tr_r = augment_full_state_space(rng, 320, ood=False)
    x_va_r, y_va_r = augment_full_state_space(rng, 140, ood=False)
    x_te_r, y_te_r = augment_full_state_space(rng, 140, ood=False)
    x_oo_r, y_oo_r = augment_full_state_space(rng, 140, ood=True)
    x_aug, y_aug = augment_full_state_space(rng, 320, ood=False)

    x_tr = np.concatenate([x_tr_r, x_aug], axis=0)
    y_tr = np.concatenate([y_tr_r, y_aug], axis=0)
    sw_tr = np.concatenate(
        [
            np.full(len(x_tr_r), 4.0, dtype=np.float32),
            np.ones(len(x_aug), dtype=np.float32),
        ]
    )

    w_mlp = train_distilled_mlp(
        x_tr,
        y_tr,
        x_va_r,
        y_va_r,
        x_te_r,
        y_te_r,
        sample_w=sw_tr,
        x_va_real=x_va_r,
        y_va_real=y_va_r,
        n_teachers=2,
        tag="SMOKE",
        seed=seed,
        max_ep=18,
        patience=8,
        batch_size=128,
        verbose=False,
    )
    w_lp, margins = wsp_refine_lp(
        w_mlp,
        x_tr,
        y_tr,
        x_va_r,
        y_va_r,
        x_te_r,
        y_te_r,
        x_oo_r,
        y_oo_r,
        sample_w=sw_tr,
        x_va_cal=x_va_r,
        y_va_cal=y_va_r,
        calibrate=True,
        tag="SMOKE",
        verbose=False,
    )
    xw, yw = wsp_mine_weak_spots(x_tr, margins, rng, count=128, verbose=False)
    assert xw.shape == (128, FEAT_DIM) and xw.dtype == np.float32
    assert yw.shape == (128, 4) and yw.dtype == np.float32

    tmp_c = tmp_path / "scf_ctrl.c"
    shutil.copy2(ROOT / "src/scf/scf_ctrl.c", tmp_c)
    patch_c_weights(tmp_c, w_lp)
    reloaded = parse_c_arrays(tmp_c)
    for k, arr in w_lp.items():
        max_rt = float(np.max(np.abs(arr - reloaded[k])))
        assert max_rt == 0.0, f"float32 round-trip drift on {k}: {max_rt}"
