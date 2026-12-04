"""Pytest suite for ML SCF controller C parity, OOD disjointness, and training smoke test."""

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
from tools.scf_ctrl.model import train_mlp
from tools.scf_ctrl.wsp_lp import wsp_mine_weak_spots, wsp_refine_lp


def test_scf_ctrl_disjoint_ood_splits() -> None:
    """Verify strict chemical disjointness between ID and OOD suites."""
    assert_disjoint_splits()
    assert len(ID_MOLS) >= 20 and len(OOD_MOLS) >= 20
    assert len(ID_CASES) >= 30 and len(OOD_CASES) >= 25
    assert set(ID_MOLS).isdisjoint(set(OOD_MOLS))


def test_scf_ctrl_feat6_stall_ratio_lockstep() -> None:
    """Verify feat[6] encodes clamped stall_ratio * 0.5 matching src/drv/scf/scf.c."""
    assert FEAT_NAMES[6] == "stall_ratio"
    f_fast = make_feat(5, 1e-4, 1e-3, -0.01, 0.0, 0.25, 0.0, 4, 0, 0, stall_ratio=-3.0)
    f_flat = make_feat(10, 1e-2, 1e-2, 0.0, 0.0, 0.02, 0.0, 8, 2, 0, stall_ratio=0.0)
    f_div = make_feat(10, 1.0, 0.5, 0.2, 0.5, 0.01, 1.0, 8, 3, 0, stall_ratio=4.0)
    f_crs = make_feat(5, 1e-2, 1e-2, 0.0, 0.0, 0.05, 0.0, 4, 0, 1, stall_ratio=1.5)
    assert f_fast.shape == (FEAT_DIM,) and f_fast.dtype == np.float32
    assert float(f_fast[6]) == -1.0
    assert float(f_flat[6]) == 0.0
    assert float(f_div[6]) == 1.0
    assert float(f_crs[6]) == 0.0


def test_scf_ctrl_c_parity() -> None:
    """Verify compiled libgdft gdft_scf_ctrl_f matches Python float32 forward pass."""
    c_weights = parse_c_arrays(ROOT / "src/scf/scf_ctrl.c")
    parity = verify_c_parity(c_weights, build_dir=ROOT / "build", tol=1e-6)
    assert parity["overall"]["max_abs_err"] < 1e-6
    for suite in ("random", "boundary", "saturation"):
        assert int(parity[suite]["n"]) > 0
        assert float(parity[suite]["max_abs_err"]) < 1e-6


def test_scf_ctrl_train_smoke(tmp_path: Path) -> None:
    """Smoke test Pre-LN Residual MLP, Focal-BCE AdamW, sparse WSP-LP, and C export."""
    seed = 42
    rng = np.random.default_rng(seed)
    x_tr_r, y_tr_r = augment_full_state_space(rng, 400, ood=False)
    x_va_r, y_va_r = augment_full_state_space(rng, 160, ood=False)
    x_te_r, y_te_r = augment_full_state_space(rng, 160, ood=False)
    x_oo_r, y_oo_r = augment_full_state_space(rng, 160, ood=True)
    x_aug, y_aug = augment_full_state_space(rng, 400, ood=False)

    x_tr = np.concatenate([x_tr_r, x_aug], axis=0)
    y_tr = np.concatenate([y_tr_r, y_aug], axis=0)
    sw_tr = np.concatenate(
        [
            np.full(len(x_tr_r), 3.0, dtype=np.float32),
            np.ones(len(x_aug), dtype=np.float32),
        ]
    )

    w_mlp = train_mlp(
        x_tr,
        y_tr,
        x_va_r,
        y_va_r,
        x_te_r,
        y_te_r,
        sample_w=sw_tr,
        x_va_real=x_va_r,
        y_va_real=y_va_r,
        tag="SMOKE",
        seed=seed,
        max_ep=25,
        patience=10,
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
    assert xw.shape == (128, 12) and xw.dtype == np.float32
    assert yw.shape == (128, 4) and yw.dtype == np.float32

    tmp_c = tmp_path / "scf_ctrl.c"
    shutil.copy2(ROOT / "src/scf/scf_ctrl.c", tmp_c)
    patch_c_weights(tmp_c, w_lp)
    reloaded = parse_c_arrays(tmp_c)
    for k, arr in w_lp.items():
        max_rt = float(np.max(np.abs(arr - reloaded[k])))
        assert max_rt == 0.0, f"float32 round-trip drift on {k}: {max_rt}"
