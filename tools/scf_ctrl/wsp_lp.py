"""Sparse HiGHS WSP-LP margin refinement, Platt calibration, and weak-spot mining."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from .data import augment_full_state_space
from .features import HEAD_NAMES, OUT_DIM, label_state, make_feat
from .model import compute_metrics, hidden_f32, sigmoid_f32


def fit_platt_f32(
    h_cal: np.ndarray,
    y_cal: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-head temperature T_j and bias shift db_j on NLL, folded into w3/b3."""
    logits = (
        np.asarray(h_cal, dtype=np.float32) @ np.asarray(w3, dtype=np.float32)
        + np.asarray(b3, dtype=np.float32)
    ).astype(np.float32)
    yf = (np.asarray(y_cal, dtype=np.float32) > np.float32(0.5)).astype(np.float32)
    w3_cal = np.asarray(w3, dtype=np.float32).copy()
    b3_cal = np.asarray(b3, dtype=np.float32).copy()
    temps = np.ones(OUT_DIM, dtype=np.float32)
    shifts = np.zeros(OUT_DIM, dtype=np.float32)

    for j in range(OUT_DIM):
        zj = logits[:, j].astype(float)
        yj = yf[:, j].astype(float)

        def nll(
            params: np.ndarray,
            z_cur: np.ndarray = zj,
            y_cur: np.ndarray = yj,
        ) -> float:
            inv_t, db = float(params[0]), float(params[1])
            s = np.clip(z_cur * inv_t + db, -20.0, 20.0)
            loss = float(np.mean(np.logaddexp(0.0, s) - y_cur * s))
            reg = 1e-4 * ((inv_t - 1.0) ** 2 + db**2)
            return loss + reg

        res = minimize(
            nll,
            x0=np.array([1.0, 0.0], dtype=float),
            bounds=[(0.25, 4.0), (-0.25, 0.25)],
            method="L-BFGS-B",
        )
        inv_t = float(res.x[0]) if res.success else 1.0
        db = float(res.x[1]) if res.success else 0.0
        temps[j] = np.float32(1.0 / inv_t)
        shifts[j] = np.float32(db)
        w3_cal[:, j] = (w3_cal[:, j] * np.float32(inv_t)).astype(np.float32)
        b3_cal[j] = np.float32(float(b3_cal[j]) * inv_t + db)
    return w3_cal, b3_cal, temps, shifts


def fit_temperature_f32(
    h_cal: np.ndarray,
    y_cal: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility wrapper returning Platt-calibrated (w3, b3, temps)."""
    w3_c, b3_c, temps, _ = fit_platt_f32(h_cal, y_cal, w3, b3)
    return w3_c, b3_c, temps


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
    tag: str = "",
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Solve class-balanced sparse HiGHS WSP-LP on h2, blend with student head, and Platt-calibrate."""
    h_tr = hidden_f32(x_tr, weights)
    h_va = hidden_f32(x_va, weights)
    h_te = hidden_f32(x_te, weights)
    h_oo = (
        hidden_f32(x_ood, weights)
        if len(x_ood) > 0
        else np.zeros((0, h_tr.shape[1]), dtype=np.float32)
    )

    n, d = h_tr.shape
    w3_base = np.asarray(weights["w3"], dtype=np.float32).copy()
    b3_base = np.asarray(weights["b3"], dtype=np.float32).copy()
    w3_lp = w3_base.copy()
    b3_lp = b3_base.copy()

    # Critical SCF states: small gap (feat[5]), energy excess (feat[4]), stalled (feat[6]),
    # error ups (feat[9]), energy flips (feat[12]), or gap collapse (feat[14]).
    is_crit = (
        (x_tr[:, 5] < 0.3)
        | (x_tr[:, 4] > 0.2)
        | (x_tr[:, 6] > -0.15)
        | (x_tr[:, 9] > 0.4)
        | (x_tr[:, 12] > 0.35)
        | (x_tr[:, 14] < -0.3)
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
        pos_mask = y_tr[:, j] > 0.5
        n_pos = max(1, int(np.sum(pos_mask)))
        n_neg = max(1, n - n_pos)
        pos_boost = min(4.0, max(1.0, float(np.sqrt(n_neg / n_pos))))
        head_sw = np.where(pos_mask, base_slack_w * pos_boost, base_slack_w)
        sgn = np.where(pos_mask, 1.0, -1.0)
        c = np.concatenate([np.ones(2 * d + 2, dtype=float), head_sw.astype(float)])
        a_wb = np.empty((n, 2 * d + 2), dtype=float)
        a_wb[:, :d] = -sgn[:, None] * h_tr_lp
        a_wb[:, d : 2 * d] = sgn[:, None] * h_tr_lp
        a_wb[:, 2 * d] = -sgn
        a_wb[:, 2 * d + 1] = sgn
        a_ub = sparse.hstack([sparse.csc_matrix(a_wb), neg_eye], format="csc")
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            sol = res.x
            w3_lp[:, j] = (sol[:d] - sol[d : 2 * d]).astype(np.float32)
            b3_lp[j] = np.float32(sol[2 * d] - sol[2 * d + 1])
        margins[:, j] = (
            sgn.astype(np.float32) * (h_tr @ w3_lp[:, j] + b3_lp[j])
        ).astype(np.float32)

    h_cal = (
        hidden_f32(x_va_cal, weights)
        if x_va_cal is not None and len(x_va_cal) > 0
        else h_va
    )
    y_cal = y_va_cal if y_va_cal is not None and len(y_va_cal) > 0 else y_va

    # Per-head validation-selected blend between distilled student head and WSP-LP head + Platt calibration.
    best_w3 = w3_base.copy()
    best_b3 = b3_base.copy()
    best_temps = np.ones(OUT_DIM, dtype=np.float32)
    best_shifts = np.zeros(OUT_DIM, dtype=np.float32)
    for j in range(OUT_DIM):
        best_j = -1.0
        for lam in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            w_cand = w3_base.copy()
            b_cand = b3_base.copy()
            w_cand[:, j] = ((1.0 - lam) * w3_base[:, j] + lam * w3_lp[:, j]).astype(
                np.float32
            )
            b_cand[j] = np.float32(
                (1.0 - lam) * float(b3_base[j]) + lam * float(b3_lp[j])
            )
            if calibrate and len(h_cal) > 0:
                w_cand, b_cand, t_try, s_try = fit_platt_f32(
                    h_cal, y_cal, w_cand, b_cand
                )
            else:
                t_try = np.ones(OUT_DIM, dtype=np.float32)
                s_try = np.zeros(OUT_DIM, dtype=np.float32)
            pj = sigmoid_f32(h_va @ w_cand[:, j] + b_cand[j])
            yj = (y_va[:, j] > 0.5).astype(np.float32)
            pred_j = pj > 0.5
            truth_j = yj > 0.5
            tp = int(np.sum(pred_j & truth_j))
            fp = int(np.sum(pred_j & ~truth_j))
            fn = int(np.sum(~pred_j & truth_j))
            rec_j = tp / max(1, tp + fn)
            prec_j = tp / max(1, tp + fp)
            f1_j = 2.0 * prec_j * rec_j / max(1e-8, prec_j + rec_j)
            brier_j = float(np.mean((pj - yj) ** 2))
            sc_j = 0.55 * f1_j + 0.25 * rec_j + 0.20 * max(0.0, 1.0 - 5.0 * brier_j)
            if sc_j > best_j:
                best_j = sc_j
                best_w3[:, j] = w_cand[:, j]
                best_b3[j] = b_cand[j]
                best_temps[j] = t_try[j]
                best_shifts[j] = s_try[j]

    out = dict(weights)
    out["w3"] = best_w3
    out["b3"] = best_b3
    if verbose:
        if calibrate:
            print(
                f"[{tag}] WSP-LP Platt T={np.round(best_temps, 3)} "
                f"db={np.round(best_shifts, 3)}"
            )
        for nm, h, y in (
            ("Train", h_tr, y_tr),
            ("Val  ", h_va, y_va),
            ("Test ", h_te, y_te),
            ("OOD  ", h_oo, y_ood),
        ):
            if len(h) == 0:
                continue
            p = sigmoid_f32(h @ best_w3 + best_b3)
            m = compute_metrics(p, y)
            print(
                f"[{tag}] WSP-LP {nm} macroF1={m['macro_f1']:.4f} "
                f"minRec={m['worst_recall']:.4f} AUROC={m['macro_auroc']:.4f} "
                f"PRAUC={m['macro_pr_auc']:.4f} ECE={m['ece']:.4f} Brier={m['brier']:.4f}"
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
        de_flip = float(np.clip(float(f[12]) + rng.uniform(-0.2, 0.2), 0.0, 1.0))
        err_accel = float(
            np.clip(float(f[13]) * 2.0 + rng.uniform(-0.4, 0.4), -2.0, 2.0)
        )
        gap_delta = float(
            np.clip(float(f[14]) / 20.0 + rng.uniform(-0.015, 0.015), -0.08, 0.08)
        )
        reg = float(rng.choice([0.0, 0.5, 1.0]))
        xs.append(
            make_feat(
                it,
                err,
                prev,
                de,
                excess,
                gap,
                is_uhf,
                dim,
                ups,
                crs,
                stall_ratio,
                de_flip,
                err_accel,
                gap_delta,
                reg,
            )
        )
        ys.append(
            label_state(
                it,
                err,
                prev,
                de,
                excess,
                gap,
                is_uhf,
                ups,
                crs,
                stall_ratio,
                de_flip,
                err_accel,
                gap_delta,
                reg,
            )
        )
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)
