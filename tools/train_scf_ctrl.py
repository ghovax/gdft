"""ML SCF convergence controller training, sparse WSP-LP refinement, and C parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scf_ctrl.data import (
    OOD_CASES,
    assert_disjoint_splits,
    augment_full_state_space,
    collect_traces,
    stratified_split,
)
from tools.scf_ctrl.export import (
    format_c_arrays,
    parse_c_arrays,
    patch_c_weights,
    verify_c_parity,
)
from tools.scf_ctrl.model import (
    compute_metrics,
    forward_f32,
    train_mlp,
)
from tools.scf_ctrl.wsp_lp import wsp_mine_weak_spots, wsp_refine_lp

__all__ = [
    "format_c_arrays",
    "parse_c_arrays",
    "patch_c_weights",
    "train",
    "verify_c_parity",
]


def train(
    binary: Path = ROOT / "build/g16",
    *,
    rounds: int = 3,
    seed: int = 42,
    calibrate: bool = True,
    write_c: bool = False,
) -> dict[str, np.ndarray]:
    """Full multi-round training, sparse WSP-LP refinement, and optional C export."""
    assert_disjoint_splits()
    results, ood_results = collect_traces(binary)
    split = stratified_split(results, ood_results, seed=123)
    n_tr_m, n_va_m, n_te_m, n_oo_s = split["counts"]  # type: ignore[misc]
    print(
        f"Molecule-disjoint split: {n_tr_m} train / {n_va_m} val / {n_te_m} ID-test "
        f"+ {len(OOD_CASES)} OOD cases ({n_oo_s} live OOD steps)"
    )

    x_tr_r = split["x_tr"]
    y_tr_r = split["y_tr"]
    x_va_r = split["x_va"]
    y_va_r = split["y_va"]
    x_te_r = split["x_te"]
    y_te_r = split["y_te"]
    x_oo_r = split["x_oo"]
    y_oo_r = split["y_oo"]
    assert isinstance(x_tr_r, np.ndarray) and isinstance(y_tr_r, np.ndarray)
    assert isinstance(x_va_r, np.ndarray) and isinstance(y_va_r, np.ndarray)
    assert isinstance(x_te_r, np.ndarray) and isinstance(y_te_r, np.ndarray)
    assert isinstance(x_oo_r, np.ndarray) and isinstance(y_oo_r, np.ndarray)

    aug_rng = np.random.default_rng(seed)
    x_aug_tr, y_aug_tr = augment_full_state_space(aug_rng, 7000, ood=False)
    x_aug_va, y_aug_va = augment_full_state_space(aug_rng, 1200, ood=False)
    x_aug_te, y_aug_te = augment_full_state_space(aug_rng, 2000, ood=False)
    x_aug_oo, y_aug_oo = augment_full_state_space(aug_rng, 3000, ood=True)

    x_tr = np.concatenate([x_tr_r, x_aug_tr], axis=0)
    y_tr = np.concatenate([y_tr_r, y_aug_tr], axis=0)
    sw_tr = np.concatenate(
        [
            np.full(len(x_tr_r), 3.0, dtype=np.float32),
            np.ones(len(x_aug_tr), dtype=np.float32),
        ]
    )
    x_va = np.concatenate([x_va_r, x_aug_va], axis=0)
    y_va = np.concatenate([y_va_r, y_aug_va], axis=0)
    x_te = np.concatenate([x_te_r, x_aug_te], axis=0)
    y_te = np.concatenate([y_te_r, y_aug_te], axis=0)
    x_oo = np.concatenate([x_oo_r, x_aug_oo], axis=0)
    y_oo = np.concatenate([y_oo_r, y_aug_oo], axis=0)

    best_w: dict[str, np.ndarray] | None = None
    best_score = -1.0
    for rnd in range(1, rounds + 1):
        tag = f"R{rnd}"
        w_cur = train_mlp(
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            sample_w=sw_tr,
            x_va_real=x_va_r if len(x_va_r) >= 200 else None,
            y_va_real=y_va_r if len(y_va_r) >= 200 else None,
            tag=tag,
            seed=seed + rnd,
        )
        w_lp, margins = wsp_refine_lp(
            w_cur,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            x_oo,
            y_oo,
            sample_w=sw_tr,
            x_va_cal=x_va,
            y_va_cal=y_va,
            calibrate=calibrate,
            tag=tag,
        )
        va_m = compute_metrics(forward_f32(x_va, w_lp), y_va)
        if float(va_m["selection_score"]) >= best_score:
            best_score = float(va_m["selection_score"])
            best_w = w_lp
        if rnd < rounds:
            xw, yw = wsp_mine_weak_spots(x_tr, margins, aug_rng, count=2500)
            x_tr = np.concatenate([x_tr, xw], axis=0)
            y_tr = np.concatenate([y_tr, yw], axis=0)
            sw_tr = np.concatenate([sw_tr, np.ones(len(xw), dtype=np.float32)])

    assert best_w is not None
    if len(x_oo_r) > 0:
        m_oo_live = compute_metrics(forward_f32(x_oo_r, best_w), y_oo_r)
        print(
            f"[FINAL] Live OOD (n={len(x_oo_r)}): macroF1={m_oo_live['macro_f1']:.3f} "
            f"minRec={m_oo_live['worst_recall']:.3f} ECE={m_oo_live['ece']:.4f} "
            f"Brier={m_oo_live['brier']:.4f}"
        )
    m_oo_all = compute_metrics(forward_f32(x_oo, best_w), y_oo)
    print(
        f"[FINAL] Full OOD (n={len(x_oo)}): macroF1={m_oo_all['macro_f1']:.3f} "
        f"minRec={m_oo_all['worst_recall']:.3f} ECE={m_oo_all['ece']:.4f} "
        f"Brier={m_oo_all['brier']:.4f}"
    )

    if write_c:
        sc = ROOT / "src/scf/scf_ctrl.c"
        patch_c_weights(sc, best_w)
        print(f"Patched {sc} (all 8 float32 weight arrays verified count==1)")
    return best_w
