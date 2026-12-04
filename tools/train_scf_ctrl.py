"""Thin CLI entrypoint for ML SCF convergence controller training, WSP-LP, and parity check."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scf_ctrl.data import (
    OOD_CASES,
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


def run_smoke(build_dir: Path, seed: int, calibrate: bool) -> None:
    """Fast end-to-end synthetic smoke test of training, sparse WSP-LP, export, and C parity."""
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
        calibrate=calibrate,
        tag="SMOKE",
    )
    xw, yw = wsp_mine_weak_spots(x_tr, margins, rng, count=128)
    assert xw.shape == (128, 12) and yw.shape == (128, 4)

    # Validate round-trip C formatting and count==1 patching on a temporary copy.
    sc = ROOT / "src/scf/scf_ctrl.c"
    with tempfile.TemporaryDirectory() as td:
        tmp_c = Path(td) / "scf_ctrl.c"
        shutil.copy2(sc, tmp_c)
        patch_c_weights(tmp_c, w_lp)
        reloaded = parse_c_arrays(tmp_c)
        for k, arr in w_lp.items():
            max_rt = float(np.max(np.abs(arr - reloaded[k])))
            assert max_rt == 0.0, f"float32 round-trip drift on {k}: {max_rt}"

    # Verify C-vs-Python parity on the live compiled src/scf/scf_ctrl.c weights.
    c_weights = parse_c_arrays(sc)
    parity = verify_c_parity(c_weights, build_dir=build_dir)
    print(f"[SMOKE] Round-trip patch check passed; live C parity={parity}")


def run_train(
    binary: Path,
    build_dir: Path,
    *,
    rounds: int,
    seed: int,
    calibrate: bool,
    write_c: bool,
) -> None:
    """Full multi-round training, sparse WSP-LP refinement, and optional C export."""
    results, ood_results = collect_traces(binary, root=ROOT)
    split = stratified_split(results, ood_results, seed=123)
    n_tr_m, n_va_m, n_te_m, n_oo_s = split["counts"]  # type: ignore[misc]
    print(
        f"Stratified split: {n_tr_m} train / {n_va_m} val / {n_te_m} test "
        f"+ {len(OOD_CASES)} OOD molecules ({n_oo_s} OOD steps)"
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

    # Weight real trajectory rows 3x via sample_w instead of duplicating LP constraints.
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
            x_va_real=x_va_r,
            y_va_real=y_va_r,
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
            x_va_cal=x_va_r,
            y_va_cal=y_va_r,
            calibrate=calibrate,
            tag=tag,
        )
        va_m = compute_metrics(forward_f32(x_va_r, w_lp), y_va_r)
        score = float(va_m["selection_score"])
        print(
            f"[{tag}] Real-Val selection_score={score:.4f} "
            f"(macroF1={va_m['macro_f1']:.4f}, minRec={va_m['worst_recall']:.4f})"
        )
        if score >= best_score:
            best_score = score
            best_w = w_lp
        if rnd < rounds:
            xw, yw = wsp_mine_weak_spots(x_tr, margins, aug_rng, count=2500)
            x_tr = np.concatenate([x_tr, xw], axis=0)
            y_tr = np.concatenate([y_tr, yw], axis=0)
            sw_tr = np.concatenate([sw_tr, np.ones(len(xw), dtype=np.float32)])

    assert best_w is not None
    if write_c:
        sc = ROOT / "src/scf/scf_ctrl.c"
        patch_c_weights(sc, best_w)
        print(
            f"Updated {sc} with best WSP-LP float32 weights "
            f"(Real-Val selection_score={best_score:.4f})."
        )
        print("Rebuild libgdft and run --verify-parity to verify C parity.")
    else:
        print("\n--- C11 float32 weights ---")
        print(format_c_arrays(best_w))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train, refine (sparse WSP-LP), and verify the ML SCF controller."
    )
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(ROOT / "build/g16"),
        help="Path to compiled g16 binary for trace collection.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=ROOT / "build",
        help="CMake build directory containing libgdft.",
    )
    parser.add_argument(
        "--write-c",
        action="store_true",
        help="Patch src/scf/scf_ctrl.c with trained weights.",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Verify C vs Python float32 parity on existing src/scf/scf_ctrl.c weights.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast synthetic smoke test of training, sparse WSP-LP, export, and parity.",
    )
    parser.add_argument("--rounds", type=int, default=3, help="WSP-LP mining rounds.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Disable post-LP validation temperature scaling.",
    )
    args = parser.parse_args(argv)

    if args.verify_parity:
        sc = ROOT / "src/scf/scf_ctrl.c"
        weights = parse_c_arrays(sc)
        parity = verify_c_parity(weights, build_dir=args.build_dir)
        print(f"C-vs-Python float32 parity PASSED: {parity}")
        return

    if args.smoke:
        run_smoke(args.build_dir, seed=args.seed, calibrate=not args.no_calibrate)
        return

    run_train(
        Path(args.binary),
        args.build_dir,
        rounds=args.rounds,
        seed=args.seed,
        calibrate=not args.no_calibrate,
        write_c=args.write_c,
    )


if __name__ == "__main__":
    main()
