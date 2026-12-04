"""Float32 MLP forward pass matching src/scf/scf_ctrl.c, AdamW trainer, and metrics."""

from __future__ import annotations

import math

import numpy as np

from .features import FEAT_DIM, HIDDEN_DIM, OUT_DIM

_SAT_LIMIT = np.float32(20.0)


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    """Exact float32 clamped sigmoid matching src/scf/scf_ctrl.c:30-34."""
    s = np.clip(np.asarray(x, dtype=np.float32), -_SAT_LIMIT, _SAT_LIMIT)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-s, dtype=np.float32))).astype(
        np.float32
    )


def _linear_c_order_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Float32 affine layer accumulated in exact C loop order (b + sum_i x_i * w_ij)."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(w, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    s = np.broadcast_to(bf, (*xf.shape[:-1], wf.shape[1])).copy()
    for i in range(wf.shape[0]):
        s = (s + xf[..., i : i + 1] * wf[i : i + 1, :]).astype(np.float32)
    return s


def hidden_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Compute second hidden layer activations h2 in float32 matching C."""
    h1 = np.maximum(
        np.float32(0.0), _linear_c_order_f32(x, weights["w1"], weights["b1"])
    )
    h2 = np.maximum(
        np.float32(0.0), _linear_c_order_f32(h1, weights["w2"], weights["b2"])
    )
    return h2.astype(np.float32)


def logits_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Compute output logits in float32 matching C before saturation and sigmoid."""
    h2 = hidden_f32(x, weights)
    return _linear_c_order_f32(h2, weights["w3"], weights["b3"])


def forward_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Exact float32 MLP forward pass matching gdft_scf_ctrl_f in src/scf/scf_ctrl.c."""
    return sigmoid_f32(logits_f32(x, weights))


def compute_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict[str, object]:
    """Compute per-head accuracy, precision, recall, F1, macro-F1, and worst-head recall."""
    pred = np.asarray(probs, dtype=np.float32) > np.float32(0.5)
    truth = np.asarray(y_true, dtype=np.float32) > np.float32(0.5)
    acc = np.mean(pred == truth, axis=0).astype(np.float32)
    prec = np.zeros(OUT_DIM, dtype=np.float32)
    rec = np.zeros(OUT_DIM, dtype=np.float32)
    f1 = np.zeros(OUT_DIM, dtype=np.float32)
    active_heads: list[int] = []
    for j in range(OUT_DIM):
        tp = int(np.sum(pred[:, j] & truth[:, j]))
        fp = int(np.sum(pred[:, j] & ~truth[:, j]))
        fn = int(np.sum(~pred[:, j] & truth[:, j]))
        if tp + fn > 0:
            active_heads.append(j)
            rec[j] = np.float32(tp / (tp + fn))
        else:
            rec[j] = np.float32(1.0)
        prec[j] = np.float32(tp / (tp + fp)) if (tp + fp) > 0 else np.float32(1.0)
        denom = float(prec[j] + rec[j])
        f1[j] = (
            np.float32(2.0 * float(prec[j] * rec[j]) / denom)
            if denom > 0.0
            else np.float32(0.0)
        )

    if active_heads:
        macro_f1 = float(np.mean(f1[active_heads]))
        worst_recall = float(np.min(rec[active_heads]))
    else:
        macro_f1 = float(np.mean(acc))
        worst_recall = float(np.min(acc))
    selection_score = 0.5 * macro_f1 + 0.5 * worst_recall
    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "worst_recall": worst_recall,
        "selection_score": selection_score,
    }


def train_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    sample_w: np.ndarray | None = None,
    x_va_real: np.ndarray | None = None,
    y_va_real: np.ndarray | None = None,
    tag: str = "R1",
    seed: int = 42,
    max_ep: int = 450,
    patience: int = 50,
    batch_size: int = 256,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Train float32 12->16->16->4 MLP with step-corrected AdamW, dropout, and Z-score folding."""
    rng = np.random.default_rng(seed)
    x_tr_f = np.asarray(x_tr, dtype=np.float32)
    y_tr_f = np.asarray(y_tr, dtype=np.float32)
    x_va_f = np.asarray(x_va, dtype=np.float32)
    y_va_f = np.asarray(y_va, dtype=np.float32)
    x_te_f = np.asarray(x_te, dtype=np.float32)
    y_te_f = np.asarray(y_te, dtype=np.float32)
    sw = (
        np.ones(len(x_tr_f), dtype=np.float32)
        if sample_w is None
        else np.asarray(sample_w, dtype=np.float32)
    )
    sw = sw / np.float32(max(float(np.mean(sw)), 1e-8))

    mu = x_tr_f.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(x_tr_f.std(axis=0, keepdims=True), np.float32(0.1)).astype(
        np.float32
    )
    xn_tr = ((x_tr_f - mu) / sd).astype(np.float32)
    xn_va = ((x_va_f - mu) / sd).astype(np.float32)
    xn_te = ((x_te_f - mu) / sd).astype(np.float32)

    use_real_va = x_va_real is not None and y_va_real is not None and len(x_va_real) > 0
    xn_va_sel = (
        ((np.asarray(x_va_real, dtype=np.float32) - mu) / sd).astype(np.float32)
        if use_real_va
        else xn_va
    )
    y_va_sel = np.asarray(y_va_real, dtype=np.float32) if use_real_va else y_va_f

    w1 = (rng.standard_normal((FEAT_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / FEAT_DIM)).astype(
        np.float32
    )
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    w2 = (
        rng.standard_normal((HIDDEN_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / HIDDEN_DIM)
    ).astype(np.float32)
    b2 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    w3 = (
        rng.standard_normal((HIDDEN_DIM, OUT_DIM)) * np.sqrt(1.0 / HIDDEN_DIM)
    ).astype(np.float32)
    b3 = np.zeros(OUT_DIM, dtype=np.float32)
    params = [w1, b1, w2, b2, w3, b3]
    m_buf = [np.zeros_like(p, dtype=np.float32) for p in params]
    v_buf = [np.zeros_like(p, dtype=np.float32) for p in params]

    pos_rate = np.clip(np.mean(y_tr_f > 0.5, axis=0), 0.05, 0.95)
    pos_w = np.clip((1.0 - pos_rate) / pos_rate, 1.0, 3.0).astype(np.float32)

    lr_max, lr_min, wd, p_drop = 6e-3, 2e-4, 3e-4, 0.15
    beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    n = len(xn_tr)
    best_score = -1.0
    best_val = 1e30
    best_params = [p.copy() for p in params]
    bad_ep = 0
    step = 0

    def eval_split(x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, object]]:
        h1 = np.maximum(np.float32(0.0), x @ w1 + b1)
        h2 = np.maximum(np.float32(0.0), h1 @ w2 + b2)
        p = sigmoid_f32(h2 @ w3 + b3)
        yb = (y > 0.5).astype(np.float32)
        bce = -(
            pos_w * yb * np.log(p + np.float32(1e-7))
            + (np.float32(1.0) - yb) * np.log(np.float32(1.0) - p + np.float32(1e-7))
        )
        return float(np.mean(bce)), compute_metrics(p, y)

    for ep in range(1, max_ep + 1):
        lr = np.float32(
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * ep / max_ep))
        )
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            step += 1
            idx = perm[i : i + batch_size]
            xb = xn_tr[idx] + rng.normal(0.0, 0.03, size=xn_tr[idx].shape).astype(
                np.float32
            )
            yb = (y_tr_f[idx] > 0.5).astype(np.float32)
            wb = sw[idx, None]
            z1 = xb @ w1 + b1
            h1 = np.maximum(np.float32(0.0), z1)
            m1 = (rng.random(h1.shape) >= p_drop).astype(np.float32) / np.float32(
                1.0 - p_drop
            )
            h1d = h1 * m1
            z2 = h1d @ w2 + b2
            h2 = np.maximum(np.float32(0.0), z2)
            m2 = (rng.random(h2.shape) >= p_drop).astype(np.float32) / np.float32(
                1.0 - p_drop
            )
            h2d = h2 * m2
            p = sigmoid_f32(h2d @ w3 + b3)
            wt = np.where(yb > 0.5, pos_w, np.float32(1.0)) * wb
            dz3 = (wt * (p - yb) / np.float32(len(idx))).astype(np.float32)
            dw3 = (h2d.T @ dz3).astype(np.float32)
            db3 = dz3.sum(axis=0).astype(np.float32)
            dh2 = ((dz3 @ w3.T) * m2 * (z2 > 0)).astype(np.float32)
            dw2 = (h1d.T @ dh2).astype(np.float32)
            db2 = dh2.sum(axis=0).astype(np.float32)
            dh1 = ((dh2 @ w2.T) * m1 * (z1 > 0)).astype(np.float32)
            dw1 = (xb.T @ dh1).astype(np.float32)
            db1 = dh1.sum(axis=0).astype(np.float32)
            grads = [dw1, db1, dw2, db2, dw3, db3]
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
            scale = np.float32(min(1.0, 2.0 / (gnorm + 1e-8)))
            bc1 = np.float32(1.0 - float(beta1) ** step)
            bc2 = np.float32(1.0 - float(beta2) ** step)
            for k, (pa, g) in enumerate(zip(params, grads)):
                g = (g * scale).astype(np.float32)
                if k % 2 == 0:
                    pa *= np.float32(1.0 - float(lr) * wd)
                m_buf[k] = (beta1 * m_buf[k] + (np.float32(1.0) - beta1) * g).astype(
                    np.float32
                )
                v_buf[k] = (
                    beta2 * v_buf[k] + (np.float32(1.0) - beta2) * (g * g)
                ).astype(np.float32)
                mh = m_buf[k] / bc1
                vh = v_buf[k] / bc2
                pa -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)

        va_loss, va_m = eval_split(xn_va_sel, y_va_sel)
        cur_score = float(va_m["selection_score"])
        improved = (cur_score > best_score + 1e-4) or (
            abs(cur_score - best_score) <= 1e-4 and va_loss < best_val - 1e-5
        )
        if improved:
            best_score = cur_score
            best_val = va_loss
            best_params = [p.copy() for p in params]
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= patience:
                break

    for pa, bp in zip(params, best_params):
        pa[...] = bp

    if verbose:
        tr_loss, tr_m = eval_split(xn_tr, y_tr_f)
        va_loss, va_m = eval_split(xn_va_sel, y_va_sel)
        te_loss, te_m = eval_split(xn_te, y_te_f)
        print(
            f"[{tag}] AdamW(steps={step}) Train BCE={tr_loss:.4f} "
            f"macroF1={tr_m['macro_f1']:.3f} minRec={tr_m['worst_recall']:.3f} (n={len(x_tr_f)})"
        )
        print(
            f"[{tag}] AdamW(steps={step}) Val   BCE={va_loss:.4f} "
            f"macroF1={va_m['macro_f1']:.3f} minRec={va_m['worst_recall']:.3f} (n={len(xn_va_sel)})"
        )
        print(
            f"[{tag}] AdamW(steps={step}) Test  BCE={te_loss:.4f} "
            f"macroF1={te_m['macro_f1']:.3f} minRec={te_m['worst_recall']:.3f} (n={len(x_te_f)})"
        )

    w1_eff = (w1 / sd.T).astype(np.float32)
    b1_eff = (b1 - ((mu / sd) @ w1).ravel()).astype(np.float32)
    return {
        "w1": w1_eff,
        "b1": b1_eff,
        "w2": w2.astype(np.float32),
        "b2": b2.astype(np.float32),
        "w3": w3.astype(np.float32),
        "b3": b3.astype(np.float32),
    }
