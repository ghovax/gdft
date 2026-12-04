"""Float32 Pre-LN Residual SiLU MLP matching src/scf/scf_ctrl.c, Focal-BCE AdamW trainer, and metrics."""

from __future__ import annotations

import math

import numpy as np

from .features import FEAT_DIM, HIDDEN_DIM, OUT_DIM

_LN_EPS = np.float32(1e-5)


def sigmoid_f32(s: np.ndarray) -> np.ndarray:
    """Exact float32 clamped sigmoid matching src/scf/scf_ctrl.c."""
    sf = np.asarray(s, dtype=np.float32)
    sc = np.clip(sf, np.float32(-20.0), np.float32(20.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-sc))).astype(np.float32)


def silu_f32(x: np.ndarray) -> np.ndarray:
    """Exact float32 clamped SiLU matching scf_silu_f in src/scf/scf_ctrl.c."""
    xf = np.asarray(x, dtype=np.float32)
    xc = np.clip(xf, np.float32(-20.0), np.float32(20.0))
    return (xf / (np.float32(1.0) + np.exp(-xc))).astype(np.float32)


def _linear_c_order_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Accumulate s = b + sum_i x[i] * w[i, j] in exact C loop order using float32."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(w, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    s = np.broadcast_to(bf, (*xf.shape[:-1], wf.shape[1])).copy()
    for i in range(wf.shape[0]):
        s = (s + xf[..., i : i + 1] * wf[i : i + 1, :]).astype(np.float32)
    return s


def layernorm_c_order_f32(h: np.ndarray) -> np.ndarray:
    """Parameter-free LayerNorm over the last axis in exact C float32 accumulation order."""
    hf = np.asarray(h, dtype=np.float32)
    dim = hf.shape[-1]
    inv_d = np.float32(1.0 / float(dim))
    mean = np.zeros((*hf.shape[:-1], 1), dtype=np.float32)
    for j in range(dim):
        mean = (mean + hf[..., j : j + 1]).astype(np.float32)
    mean = (mean * inv_d).astype(np.float32)
    var = np.zeros((*hf.shape[:-1], 1), dtype=np.float32)
    for j in range(dim):
        diff = (hf[..., j : j + 1] - mean).astype(np.float32)
        var = (var + diff * diff).astype(np.float32)
    inv_std = (
        np.float32(1.0) / np.sqrt((var * inv_d + _LN_EPS).astype(np.float32))
    ).astype(np.float32)
    return ((hf - mean) * inv_std).astype(np.float32)


def hidden_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Compute Pre-LN Residual SiLU representation h2 in float32 matching C."""
    xf = np.asarray(x, dtype=np.float32)
    mu = np.asarray(weights["mu"], dtype=np.float32)
    inv_sd = np.asarray(weights["inv_sd"], dtype=np.float32)
    xn = ((xf - mu) * inv_sd).astype(np.float32)
    h1 = silu_f32(_linear_c_order_f32(xn, weights["w1"], weights["b1"]))
    h1n = layernorm_c_order_f32(h1)
    h2 = (h1 + silu_f32(_linear_c_order_f32(h1n, weights["w2"], weights["b2"]))).astype(
        np.float32
    )
    return h2


def logits_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Compute output logits in float32 matching C before saturation and sigmoid."""
    h2 = hidden_f32(x, weights)
    return _linear_c_order_f32(h2, weights["w3"], weights["b3"])


def forward_f32(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Exact float32 forward pass matching gdft_scf_ctrl_f in src/scf/scf_ctrl.c."""
    return sigmoid_f32(logits_f32(x, weights))


def compute_metrics(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> dict[str, object]:
    """Compute per-head accuracy, precision, recall, F1, macro-F1, worst recall, ECE, and Brier."""
    pf = np.asarray(probs, dtype=np.float32)
    yf = (np.asarray(y_true, dtype=np.float32) > np.float32(0.5)).astype(np.float32)
    pred = pf > np.float32(0.5)
    truth = yf > np.float32(0.5)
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

    brier = float(np.mean((pf - yf) ** 2))
    p_flat = pf.ravel()
    y_flat = yf.ravel()
    ece = 0.0
    total = max(1, len(p_flat))
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (p_flat >= lo) & (p_flat < hi if b + 1 < n_bins else p_flat <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / total) * abs(
                float(np.mean(p_flat[mask])) - float(np.mean(y_flat[mask]))
            )

    selection_score = 0.5 * macro_f1 + 0.5 * worst_recall
    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "worst_recall": worst_recall,
        "ece": float(ece),
        "brier": brier,
        "selection_score": selection_score,
    }


def _silu_and_grad(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (silu(z), d_silu/dz) in float32."""
    zc = np.clip(z, np.float32(-20.0), np.float32(20.0))
    sig = (np.float32(1.0) / (np.float32(1.0) + np.exp(-zc))).astype(np.float32)
    out = (z * sig).astype(np.float32)
    grad = (sig * (np.float32(1.0) + z * (np.float32(1.0) - sig))).astype(np.float32)
    return out, grad


def _ln_forward_train(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized float32 LayerNorm for training, returning (h_norm, inv_std)."""
    mean = h.mean(axis=1, keepdims=True).astype(np.float32)
    diff = (h - mean).astype(np.float32)
    var = (diff * diff).mean(axis=1, keepdims=True).astype(np.float32)
    inv_std = (np.float32(1.0) / np.sqrt(var + _LN_EPS)).astype(np.float32)
    return (diff * inv_std).astype(np.float32), inv_std


def _ln_backward(dy: np.ndarray, y: np.ndarray, inv_std: np.ndarray) -> np.ndarray:
    """Analytical LayerNorm gradient w.r.t. input h."""
    mean_dy = dy.mean(axis=1, keepdims=True).astype(np.float32)
    mean_dy_y = (dy * y).mean(axis=1, keepdims=True).astype(np.float32)
    return (inv_std * (dy - mean_dy - y * mean_dy_y)).astype(np.float32)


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
    max_ep: int = 400,
    patience: int = 50,
    batch_size: int = 256,
    focal_gamma: float = 1.5,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Train float32 12->24->24->4 Pre-LN Residual SiLU MLP with Focal-BCE, warmup+cosine LR, and AdamW."""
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

    mu = x_tr_f.mean(axis=0).astype(np.float32)
    sd = np.maximum(x_tr_f.std(axis=0), np.float32(0.1)).astype(np.float32)
    inv_sd = (np.float32(1.0) / sd).astype(np.float32)

    xn_tr = ((x_tr_f - mu) * inv_sd).astype(np.float32)
    xn_va = ((x_va_f - mu) * inv_sd).astype(np.float32)
    xn_te = ((x_te_f - mu) * inv_sd).astype(np.float32)

    use_real_va = x_va_real is not None and y_va_real is not None and len(x_va_real) > 0
    xn_va_sel = (
        ((np.asarray(x_va_real, dtype=np.float32) - mu) * inv_sd).astype(np.float32)
        if use_real_va
        else xn_va
    )
    y_va_sel = np.asarray(y_va_real, dtype=np.float32) if use_real_va else y_va_f

    hdim = HIDDEN_DIM
    w1 = (rng.standard_normal((FEAT_DIM, hdim)) * math.sqrt(2.0 / FEAT_DIM)).astype(
        np.float32
    )
    b1 = np.zeros(hdim, dtype=np.float32)
    w2 = (rng.standard_normal((hdim, hdim)) * math.sqrt(1.0 / hdim)).astype(np.float32)
    b2 = np.zeros(hdim, dtype=np.float32)
    w3 = (rng.standard_normal((hdim, OUT_DIM)) * math.sqrt(1.0 / hdim)).astype(
        np.float32
    )
    b3 = np.zeros(OUT_DIM, dtype=np.float32)

    pos_rate = np.clip(y_tr_f.mean(axis=0), 0.02, 0.98)
    pos_w = np.clip((1.0 - pos_rate) / pos_rate, 1.0, 6.0).astype(np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    best_params = [p.copy() for p in params]
    best_score = -1.0
    best_val = 1e9
    bad_ep = 0

    n = len(xn_tr)
    lr_max, lr_min, wd = 0.006, 0.0002, 0.002
    warmup_ep = max(4, min(15, max_ep // 10))
    p_drop = np.float32(0.08)
    beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    gamma = np.float32(focal_gamma)
    step = 0

    def eval_split(xn: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, object]]:
        h1, _ = _silu_and_grad(xn @ w1 + b1)
        h1n, _ = _ln_forward_train(h1)
        res, _ = _silu_and_grad(h1n @ w2 + b2)
        h2 = (h1 + res).astype(np.float32)
        p = sigmoid_f32(h2 @ w3 + b3)
        yb = (y > 0.5).astype(np.float32)
        pt = np.where(yb > 0.5, p, np.float32(1.0) - p)
        wt = np.where(yb > 0.5, pos_w, np.float32(1.0))
        fl = -wt * ((np.float32(1.0) - pt) ** gamma) * np.log(pt + np.float32(1e-7))
        return float(np.mean(fl)), compute_metrics(p, y)

    for ep in range(1, max_ep + 1):
        if ep <= warmup_ep:
            lr_val = lr_min + (lr_max - lr_min) * (ep / warmup_ep)
        else:
            prog = (ep - warmup_ep) / max(1, max_ep - warmup_ep)
            lr_val = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        lr = np.float32(lr_val)

        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            step += 1
            idx = perm[i : i + batch_size]
            xb = xn_tr[idx] + rng.normal(0.0, 0.025, size=xn_tr[idx].shape).astype(
                np.float32
            )
            yb = (y_tr_f[idx] > 0.5).astype(np.float32)
            wb = sw[idx, None]

            z1 = (xb @ w1 + b1).astype(np.float32)
            h1, g_silu1 = _silu_and_grad(z1)
            h1n, inv_std1 = _ln_forward_train(h1)
            z2 = (h1n @ w2 + b2).astype(np.float32)
            r2, g_silu2 = _silu_and_grad(z2)
            m2 = (rng.random(r2.shape) >= p_drop).astype(np.float32) / np.float32(
                1.0 - p_drop
            )
            h2 = (h1 + r2 * m2).astype(np.float32)
            p = sigmoid_f32(h2 @ w3 + b3)

            wt = np.where(yb > 0.5, pos_w, np.float32(1.0)) * wb
            pt = np.where(yb > 0.5, p, np.float32(1.0) - p)
            qt = (np.float32(1.0) - pt).astype(np.float32)
            sgn = (np.float32(2.0) * yb - np.float32(1.0)).astype(np.float32)
            d_focal = (
                sgn * (qt**gamma) * (gamma * pt * np.log(pt + np.float32(1e-7)) - qt)
            ).astype(np.float32)
            dz3 = (wt * d_focal / np.float32(len(idx))).astype(np.float32)

            dw3 = (h2.T @ dz3).astype(np.float32)
            db3 = dz3.sum(axis=0).astype(np.float32)

            dh2 = (dz3 @ w3.T).astype(np.float32)
            dz2 = (dh2 * m2 * g_silu2).astype(np.float32)
            dw2 = (h1n.T @ dz2).astype(np.float32)
            db2 = dz2.sum(axis=0).astype(np.float32)

            dh1n = (dz2 @ w2.T).astype(np.float32)
            dh1 = (dh2 + _ln_backward(dh1n, h1n, inv_std1)).astype(np.float32)
            dz1 = (dh1 * g_silu1).astype(np.float32)
            dw1 = (xb.T @ dz1).astype(np.float32)
            db1 = dz1.sum(axis=0).astype(np.float32)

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
            f"[{tag}] AdamW(steps={step}) Train FL={tr_loss:.4f} "
            f"macroF1={tr_m['macro_f1']:.3f} minRec={tr_m['worst_recall']:.3f} "
            f"ECE={tr_m['ece']:.4f} (n={len(x_tr_f)})"
        )
        print(
            f"[{tag}] AdamW(steps={step}) Val   FL={va_loss:.4f} "
            f"macroF1={va_m['macro_f1']:.3f} minRec={va_m['worst_recall']:.3f} "
            f"ECE={va_m['ece']:.4f} (n={len(xn_va_sel)})"
        )
        print(
            f"[{tag}] AdamW(steps={step}) Test  FL={te_loss:.4f} "
            f"macroF1={te_m['macro_f1']:.3f} minRec={te_m['worst_recall']:.3f} "
            f"ECE={te_m['ece']:.4f} (n={len(x_te_f)})"
        )

    return {
        "mu": mu.astype(np.float32),
        "inv_sd": inv_sd.astype(np.float32),
        "w1": w1.astype(np.float32),
        "b1": b1.astype(np.float32),
        "w2": w2.astype(np.float32),
        "b2": b2.astype(np.float32),
        "w3": w3.astype(np.float32),
        "b3": b3.astype(np.float32),
    }
