"""Sparse HiGHS WSP-LP output-layer refinement, temperature scaling, and weak-spot mining."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar

from .data import augment_full_state_space
from .features import HEAD_NAMES, OUT_DIM, label_state, make_feat
from .model import compute_metrics, hidden_f32, sigmoid_f32


def fit_temperature_f32(
    h_cal: np.ndarray,
    y_cal: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-head scalar temperature T_j > 0 minimizing validation NLL and fold into (w3, b3)."""
    if len(h_cal) == 0:
        return w3, b3, np.ones(OUT_DIM, dtype=np.float32)

    w3_cal = np.asarray(w3, dtype=np.float32).copy()
    b3_cal = np.asarray(b3, dtype=np.float32).copy()
    temps = np.ones(OUT_DIM, dtype=np.float32)
    z_all = (np.asarray(h_cal, dtype=np.float32) @ w3_cal + b3_cal).astype(np.float32)

    for j in range(OUT_DIM):
        zj = z_all[:, j]
        yj = (np.asarray(y_cal[:, j], dtype=np.float32) > np.float32(0.5)).astype(
            np.float32
        )
        if float(yj.mean()) in (0.0, 1.0):
            continue

        def nll(
            temp: float,
            z_vec: np.ndarray = zj,
            y_vec: np.ndarray = yj,
        ) -> float:
            p = sigmoid_f32(z_vec / np.float32(temp))
            loss = -(
                y_vec * np.log(p + np.float32(1e-7))
                + (np.float32(1.0) - y_vec)
                * np.log(np.float32(1.0) - p + np.float32(1e-7))
            )
            return float(np.mean(loss))

        res = minimize_scalar(nll, bounds=(0.15, 25.0), method="bounded")
        t_opt = float(res.x) if res.success else 1.0
        t_f32 = np.float32(t_opt)
        temps[j] = t_f32
        w3_cal[:, j] = (w3_cal[:, j] / t_f32).astype(np.float32)
        b3_cal[j] = np.float32(b3_cal[j] / t_f32)

    return w3_cal, b3_cal, temps


def wsp_refine_lp(
    weights: dict[str, np.ndarray],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    x_ood: np.ndarray,
    y_ood: np.ndarray,
    *,
    sample_w: np.ndarray | None = None,
    x_va_cal: np.ndarray | None = None,
    y_va_cal: np.ndarray | None = None,
    margin: float = 1.0,
    calibrate: bool = True,
    tag: str = "R1",
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Solve sparse HiGHS max-margin L1-regularized LP for (w3, b3) with optional temp scaling."""
    h_tr = hidden_f32(x_tr, weights)
    h_va = hidden_f32(x_va, weights)
    h_te = hidden_f32(x_te, weights)
    h_oo = (
        hidden_f32(x_ood, weights)
        if len(x_ood) > 0
        else np.zeros((0, h_tr.shape[1]), dtype=np.float32)
    )

    n, d = h_tr.shape
    w3_new = np.asarray(weights["w3"], dtype=np.float32).copy()
    b3_new = np.asarray(weights["b3"], dtype=np.float32).copy()

    # Critical SCF states: small gap (feat[5]), energy excess (feat[4]), stalled (feat[6]), or ups (feat[9]).
    is_crit = (
        (x_tr[:, 5] < 0.3)
        | (x_tr[:, 4] > 0.2)
        | (x_tr[:, 6] > -0.15)
        | (x_tr[:, 9] > 0.4)
    )
    base_slack_w = np.where(is_crit, 8.0, 2.0)
    if sample_w is not None:
        base_slack_w = base_slack_w * np.asarray(sample_w, dtype=np.float32)

    margins = np.zeros((n, OUT_DIM), dtype=np.float32)
    h_tr_lp = np.asarray(h_tr, dtype=float)
    neg_eye = -sparse.eye(n, format="csc", dtype=float)
    b_ub = np.full(n, -margin, dtype=float)
    bounds = [(0.0, 12.0)] * (2 * d + 2) + [(0.0, None)] * n

    for j in range(OUT_DIM):
        sgn = np.where(y_tr[:, j] > 0.5, 1.0, -1.0)
        c = np.concatenate(
            [np.ones(2 * d + 2, dtype=float), base_slack_w.astype(float)]
        )
        a_wb = np.empty((n, 2 * d + 2), dtype=float)
        a_wb[:, :d] = -sgn[:, None] * h_tr_lp
        a_wb[:, d : 2 * d] = sgn[:, None] * h_tr_lp
        a_wb[:, 2 * d] = -sgn
        a_wb[:, 2 * d + 1] = sgn
        a_ub = sparse.hstack([sparse.csc_matrix(a_wb), neg_eye], format="csc")
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            sol = res.x
            w3_new[:, j] = (sol[:d] - sol[d : 2 * d]).astype(np.float32)
            b3_new[j] = np.float32(sol[2 * d] - sol[2 * d + 1])
        margins[:, j] = (
            sgn.astype(np.float32) * (h_tr @ w3_new[:, j] + b3_new[j])
        ).astype(np.float32)

    temps = np.ones(OUT_DIM, dtype=np.float32)
    if calibrate:
        h_cal = (
            hidden_f32(x_va_cal, weights)
            if x_va_cal is not None and len(x_va_cal) > 0
            else h_va
        )
        y_cal = y_va_cal if y_va_cal is not None and len(y_va_cal) > 0 else y_va
        w3_new, b3_new, temps = fit_temperature_f32(h_cal, y_cal, w3_new, b3_new)

    out = dict(weights)
    out["w3"] = w3_new
    out["b3"] = b3_new
    if verbose:
        if calibrate:
            print(f"[{tag}] WSP-LP temperature scaling T={np.round(temps, 3)}")
        for nm, h, y in (
            ("Train", h_tr, y_tr),
            ("Val  ", h_va, y_va),
            ("Test ", h_te, y_te),
            ("OOD  ", h_oo, y_ood),
        ):
            if len(h) == 0:
                continue
            p = sigmoid_f32(h @ w3_new + b3_new)
            m = compute_metrics(p, y)
            print(
                f"[{tag}] WSP-LP {nm} acc={np.round(m['acc'], 3)} "
                f"macroF1={m['macro_f1']:.3f} minRec={m['worst_recall']:.3f} "
                f"ECE={m['ece']:.4f} Brier={m['brier']:.4f}"
            )
    return out, margins


def wsp_mine_weak_spots(
    x_tr: np.ndarray,
    margins: np.ndarray,
    rng: np.random.Generator,
    count: int = 2500,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify low-margin states via WSP-LP slacks and synthesize targeted edge cases."""
    min_m = margins.min(axis=1)
    weak_idx = np.where(min_m < 0.40)[0]
    counts = [int(np.sum(margins[:, j] < 0.40)) for j in range(OUT_DIM)]
    if verbose:
        print(
            f"WSP Weak-Spot Mining: {len(weak_idx)} low-margin points (<0.40), "
            f"per-head={dict(zip(HEAD_NAMES, counts))}"
        )
    if len(weak_idx) == 0:
        return augment_full_state_space(rng, count)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    picks = rng.choice(weak_idx, size=count, replace=True)
    for idx in picks:
        f = x_tr[idx]
        err = (10.0 ** (float(f[0]) * 4.0)) * (10.0 ** rng.uniform(-0.35, 0.35))
        prev = err / (10.0 ** max(-2.0, min(2.0, float(f[2]) + rng.uniform(-0.3, 0.3))))
        de = float(f[3]) + rng.uniform(-0.15, 0.15)
        excess = max(0.0, float(f[4]) * 5.0 + rng.uniform(-0.2, 0.2))
        gap = float(f[5]) / 10.0 + rng.uniform(-0.015, 0.015)
        stall_ratio = float(f[6]) * 2.0 + rng.uniform(-0.35, 0.35)
        is_uhf = float(f[7] > 0.5)
        dim = int(np.clip(round(float(f[8]) * 8.0 + rng.integers(-1, 2)), 1, 8))
        ups = int(np.clip(round(float(f[9]) * 4.0 + rng.integers(-1, 2)), 0, 4))
        crs = int(f[10] > 0.5)
        it = int(np.clip(round(float(f[11]) * 30.0 + rng.integers(-3, 4)), 0, 60))
        xs.append(
            make_feat(
                it, err, prev, de, excess, gap, is_uhf, dim, ups, crs, stall_ratio
            )
        )
        ys.append(
            label_state(it, err, prev, de, excess, gap, is_uhf, ups, crs, stall_ratio)
        )
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)
