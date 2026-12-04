"""Float32 Pre-LN Residual SiLU MLP (16->32->32->4), ensemble distillation, and metrics."""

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
    """Exact float32 forward pass matching gdft_scf_ctrl_v2_f in src/scf/scf_ctrl.c."""
    return sigmoid_f32(logits_f32(x, weights))


def _auroc_prauc_f32(
    probs: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-head AUROC and PR-AUC (average precision)."""
    auroc = np.ones(OUT_DIM, dtype=np.float32)
    prauc = np.ones(OUT_DIM, dtype=np.float32)
    for j in range(OUT_DIM):
        yj = truth[:, j].astype(np.int32)
        pj = probs[:, j].astype(np.float32)
        n1 = int(np.sum(yj))
        n0 = len(yj) - n1
        if n1 == 0 or n0 == 0:
            continue
        order = np.argsort(-pj, kind="mergesort")
        yo = yj[order]
        tps = np.cumsum(yo, dtype=np.float32)
        fps = np.cumsum(1 - yo, dtype=np.float32)
        tpr = tps / np.float32(n1)
        fpr = fps / np.float32(n0)
        auroc[j] = np.float32(
            np.trapezoid(
                np.concatenate([np.zeros(1, dtype=np.float32), tpr]),
                np.concatenate([np.zeros(1, dtype=np.float32), fpr]),
            )
        )
        prec = tps / np.maximum(tps + fps, np.float32(1.0))
        prauc[j] = np.float32(np.sum(prec[yo == 1], dtype=np.float32) / np.float32(n1))
    return auroc, prauc


def compute_metrics(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> dict[str, object]:
    """Compute per-head accuracy, precision, recall, F1, AUROC, PR-AUC, ECE, and Brier."""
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

    auroc, prauc = _auroc_prauc_f32(pf, truth)
    if active_heads:
        macro_f1 = float(np.mean(f1[active_heads]))
        worst_recall = float(np.min(rec[active_heads]))
        macro_auroc = float(np.mean(auroc[active_heads]))
        macro_prauc = float(np.mean(prauc[active_heads]))
    else:
        macro_f1 = float(np.mean(acc))
        worst_recall = float(np.min(acc))
        macro_auroc = 1.0
        macro_prauc = 1.0

    brier = float(np.mean((pf - yf) ** 2))
    p_flat = pf.reshape(-1)
    y_flat = yf.reshape(-1)
    ece = 0.0
    n_tot = max(1, len(p_flat))
    for b in range(n_bins):
        lo = np.float32(b / n_bins)
        hi = np.float32((b + 1) / n_bins)
        mask = (p_flat >= lo) & (p_flat <= hi if b == n_bins - 1 else p_flat < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(
                float(np.mean(p_flat[mask])) - float(np.mean(y_flat[mask]))
            )

    selection_score = (
        0.45 * macro_f1
        + 0.25 * worst_recall
        + 0.15 * macro_prauc
        + 0.15 * max(0.0, 1.0 - 4.0 * brier - 2.0 * ece)
    )
    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auroc": auroc,
        "pr_auc": prauc,
        "macro_f1": macro_f1,
        "worst_recall": worst_recall,
        "macro_auroc": macro_auroc,
        "macro_pr_auc": macro_prauc,
        "ece": ece,
        "brier": brier,
        "selection_score": selection_score,
    }


def _focal_bce_grad(
    z: np.ndarray,
    y: np.ndarray,
    pos_w: np.ndarray,
    sample_w: np.ndarray,
    gamma: float,
    label_smooth: float,
    soft_target: np.ndarray | None = None,
    kd_alpha: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Label-smoothed Focal-BCE plus optional soft-target distillation gradient wrt logits."""
    p = sigmoid_f32(z)
    p_safe = np.clip(p, np.float32(1e-6), np.float32(1.0 - 1e-6))
    y_sm = y * np.float32(1.0 - label_smooth) + np.float32(0.5 * label_smooth)
    pt = y_sm * p_safe + (np.float32(1.0) - y_sm) * (np.float32(1.0) - p_safe)
    ompt = np.clip(np.float32(1.0) - pt, np.float32(0.0), np.float32(1.0))
    mod = np.power(ompt, np.float32(gamma)).astype(np.float32)
    cls_w = np.where(y > np.float32(0.5), pos_w, np.float32(1.0)).astype(np.float32)
    w = (sample_w[:, None] * cls_w).astype(np.float32)

    bce = -(
        y_sm * np.log(p_safe)
        + (np.float32(1.0) - y_sm) * np.log(np.float32(1.0) - p_safe)
    ).astype(np.float32)
    fl = (w * mod * bce).astype(np.float32)

    # Exact derivative d(mod * bce)/dz
    dpt_dz = (
        (y_sm - np.float32(0.5)) * np.float32(2.0) * p_safe * (np.float32(1.0) - p_safe)
    ).astype(np.float32)
    dmod_dz = (
        -np.float32(gamma)
        * np.power(
            np.maximum(ompt, np.float32(1e-6)), np.float32(max(0.0, gamma - 1.0))
        )
        * dpt_dz
    ).astype(np.float32)
    dbce_dz = (p_safe - y_sm).astype(np.float32)
    dz_hard = (w * (dmod_dz * bce + mod * dbce_dz)).astype(np.float32)

    loss_hard = float(np.sum(fl)) / max(1.0, float(np.sum(sample_w)) * OUT_DIM)
    if soft_target is not None and kd_alpha > 0.0:
        st = np.clip(soft_target, np.float32(1e-5), np.float32(1.0 - 1e-5))
        kd_bce = -(
            st * np.log(p_safe)
            + (np.float32(1.0) - st) * np.log(np.float32(1.0) - p_safe)
        ).astype(np.float32)
        loss_kd = float(np.sum(sample_w[:, None] * kd_bce)) / max(
            1.0, float(np.sum(sample_w)) * OUT_DIM
        )
        dz_kd = (sample_w[:, None] * (p_safe - st)).astype(np.float32)
        ka = np.float32(kd_alpha)
        dz = ((np.float32(1.0) - ka) * dz_hard + ka * dz_kd) / np.float32(
            max(1.0, float(np.sum(sample_w)))
        )
        return (1.0 - kd_alpha) * loss_hard + kd_alpha * loss_kd, dz.astype(np.float32)

    dz = (dz_hard / np.float32(max(1.0, float(np.sum(sample_w))))).astype(np.float32)
    return loss_hard, dz


def _silu_fwd_bwd(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zc = np.clip(z, np.float32(-20.0), np.float32(20.0))
    s = (np.float32(1.0) / (np.float32(1.0) + np.exp(-zc))).astype(np.float32)
    y = (z * s).astype(np.float32)
    dy = (s * (np.float32(1.0) + z * (np.float32(1.0) - s))).astype(np.float32)
    return y, dy


def _ln_fwd_bwd(h: np.ndarray, dh_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward and exact backward pass for parameter-free LayerNorm over last axis."""
    inv_d = np.float32(1.0 / float(h.shape[-1]))
    mean = np.mean(h, axis=-1, keepdims=True, dtype=np.float32)
    xc = (h - mean).astype(np.float32)
    var = np.mean(xc * xc, axis=-1, keepdims=True, dtype=np.float32)
    inv_std = (np.float32(1.0) / np.sqrt(var + _LN_EPS)).astype(np.float32)
    xn = (xc * inv_std).astype(np.float32)
    sum_dh = np.sum(dh_out, axis=-1, keepdims=True, dtype=np.float32)
    sum_dh_xn = np.sum(dh_out * xn, axis=-1, keepdims=True, dtype=np.float32)
    dh_in = (inv_std * (dh_out - inv_d * sum_dh - inv_d * xn * sum_dh_xn)).astype(
        np.float32
    )
    return xn, dh_in


def train_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    sample_w: np.ndarray | None = None,
    soft_tr: np.ndarray | None = None,
    kd_alpha: float = 0.0,
    x_va_real: np.ndarray | None = None,
    y_va_real: np.ndarray | None = None,
    tag: str = "",
    seed: int = 42,
    max_ep: int = 180,
    patience: int = 36,
    batch_size: int = 256,
    lr_max: float = 8e-3,
    weight_decay: float = 3e-5,
    gamma: float = 1.0,
    label_smooth: float = 0.002,
    noise_std: float = 0.004,
    mixup_prob: float = 0.0,
    ema_decay: float = 0.990,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Train 16->32->32->4 Pre-LN Residual SiLU MLP with cosine warmup, AdamW, EMA, and optional KD."""
    rng = np.random.default_rng(seed)
    x_tr_f = np.asarray(x_tr, dtype=np.float32)
    y_tr_f = np.asarray(y_tr, dtype=np.float32)
    x_va_f = np.asarray(x_va, dtype=np.float32)
    y_va_f = np.asarray(y_va, dtype=np.float32)
    x_te_f = np.asarray(x_te, dtype=np.float32)
    y_te_f = np.asarray(y_te, dtype=np.float32)
    sw_f = (
        np.ones(len(x_tr_f), dtype=np.float32)
        if sample_w is None
        else np.asarray(sample_w, dtype=np.float32)
    )
    st_f = None if soft_tr is None else np.asarray(soft_tr, dtype=np.float32)

    mu = np.mean(x_tr_f, axis=0, dtype=np.float32)
    sd = np.maximum(np.std(x_tr_f, axis=0, dtype=np.float32), np.float32(1e-2))
    inv_sd = (np.float32(1.0) / sd).astype(np.float32)

    xn_tr = ((x_tr_f - mu) * inv_sd).astype(np.float32)
    pos_rate = np.clip(
        np.mean(y_tr_f, axis=0, dtype=np.float32),
        np.float32(0.02),
        np.float32(0.98),
    )
    pos_w = np.clip(
        np.sqrt((np.float32(1.0) - pos_rate) / pos_rate),
        np.float32(1.0),
        np.float32(3.5),
    ).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "w1": (
            rng.standard_normal((FEAT_DIM, HIDDEN_DIM)) * math.sqrt(2.0 / FEAT_DIM)
        ).astype(np.float32),
        "b1": np.zeros(HIDDEN_DIM, dtype=np.float32),
        "w2": (
            rng.standard_normal((HIDDEN_DIM, HIDDEN_DIM)) * math.sqrt(1.0 / HIDDEN_DIM)
        ).astype(np.float32),
        "b2": np.zeros(HIDDEN_DIM, dtype=np.float32),
        "w3": (
            rng.standard_normal((HIDDEN_DIM, OUT_DIM)) * math.sqrt(1.0 / HIDDEN_DIM)
        ).astype(np.float32),
        "b3": np.log(pos_rate / (np.float32(1.0) - pos_rate)).astype(np.float32),
    }
    ema = {k: v.copy() for k, v in params.items()}
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}

    n_tr = len(xn_tr)
    steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = max(1, max_ep * steps_per_ep)
    warmup_steps = max(1, int(0.08 * total_steps))
    lr_min = lr_max * 0.03
    b1_a, b2_a, eps_a = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

    best_score = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    stale = 0
    step = 0

    for ep in range(1, max_ep + 1):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = xn_tr[idx].copy()
            yb = y_tr_f[idx].copy()
            swb = sw_f[idx].copy()
            stb = st_f[idx].copy() if st_f is not None else None

            if noise_std > 0.0:
                xb += (rng.standard_normal(xb.shape) * noise_std).astype(np.float32)
            if mixup_prob > 0.0 and len(idx) >= 8 and rng.random() < mixup_prob:
                lam = np.float32(rng.beta(0.4, 0.4))
                if lam < np.float32(0.5):
                    lam = np.float32(1.0) - lam
                shuf = rng.permutation(len(idx))
                xb = (lam * xb + (np.float32(1.0) - lam) * xb[shuf]).astype(np.float32)
                yb = (lam * yb + (np.float32(1.0) - lam) * yb[shuf]).astype(np.float32)
                swb = (lam * swb + (np.float32(1.0) - lam) * swb[shuf]).astype(
                    np.float32
                )
                if stb is not None:
                    stb = (lam * stb + (np.float32(1.0) - lam) * stb[shuf]).astype(
                        np.float32
                    )

            z1 = (xb @ params["w1"] + params["b1"]).astype(np.float32)
            h1, dh1_z1 = _silu_fwd_bwd(z1)
            mean1 = np.mean(h1, axis=-1, keepdims=True, dtype=np.float32)
            xc1 = (h1 - mean1).astype(np.float32)
            var1 = np.mean(xc1 * xc1, axis=-1, keepdims=True, dtype=np.float32)
            inv_std1 = (np.float32(1.0) / np.sqrt(var1 + _LN_EPS)).astype(np.float32)
            h1n = (xc1 * inv_std1).astype(np.float32)

            z2 = (h1n @ params["w2"] + params["b2"]).astype(np.float32)
            a2, da2_z2 = _silu_fwd_bwd(z2)
            h2 = (h1 + a2).astype(np.float32)
            z3 = (h2 @ params["w3"] + params["b3"]).astype(np.float32)

            _, dz3 = _focal_bce_grad(
                z3,
                yb,
                pos_w,
                swb,
                gamma=gamma,
                label_smooth=label_smooth,
                soft_target=stb,
                kd_alpha=kd_alpha,
            )

            gw3 = (h2.T @ dz3).astype(np.float32)
            gb3 = np.sum(dz3, axis=0, dtype=np.float32)
            dh2 = (dz3 @ params["w3"].T).astype(np.float32)
            dz2 = (dh2 * da2_z2).astype(np.float32)
            gw2 = (h1n.T @ dz2).astype(np.float32)
            gb2 = np.sum(dz2, axis=0, dtype=np.float32)
            dh1n = (dz2 @ params["w2"].T).astype(np.float32)
            _, dh1_ln = _ln_fwd_bwd(h1, dh1n)
            dh1 = (dh2 + dh1_ln).astype(np.float32)
            dz1 = (dh1 * dh1_z1).astype(np.float32)
            gw1 = (xb.T @ dz1).astype(np.float32)
            gb1 = np.sum(dz1, axis=0, dtype=np.float32)

            grads = {
                "w1": gw1,
                "b1": gb1,
                "w2": gw2,
                "b2": gb2,
                "w3": gw3,
                "b3": gb3,
            }
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if gnorm > 5.0:
                sc = np.float32(5.0 / gnorm)
                for k, gval in grads.items():
                    grads[k] = (gval * sc).astype(np.float32)

            step += 1
            if step <= warmup_steps:
                lr = lr_max * (step / warmup_steps)
            else:
                prog = min(
                    1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)
                )
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))

            lr_f = np.float32(lr)
            wd_f = np.float32(weight_decay)
            bc1 = np.float32(1.0 - float(b1_a) ** step)
            bc2 = np.float32(1.0 - float(b2_a) ** step)
            ed = np.float32(min(ema_decay, 1.0 - 1.0 / (step + 10.0)))
            omed = np.float32(1.0) - ed
            for k, g in grads.items():
                m_adam[k] = (b1_a * m_adam[k] + (np.float32(1.0) - b1_a) * g).astype(
                    np.float32
                )
                v_adam[k] = (
                    b2_a * v_adam[k] + (np.float32(1.0) - b2_a) * (g * g)
                ).astype(np.float32)
                mh = (m_adam[k] / bc1).astype(np.float32)
                vh = (v_adam[k] / bc2).astype(np.float32)
                if k.startswith("w"):
                    params[k] = (params[k] * (np.float32(1.0) - lr_f * wd_f)).astype(
                        np.float32
                    )
                params[k] = (params[k] - lr_f * mh / (np.sqrt(vh) + eps_a)).astype(
                    np.float32
                )
                ema[k] = (ed * ema[k] + omed * params[k]).astype(np.float32)

        if ep % 3 == 0 or ep == max_ep:
            cand_w = {"mu": mu, "inv_sd": inv_sd, **ema}
            va_m = compute_metrics(forward_f32(x_va_f, cand_w), y_va_f)
            score = float(va_m["selection_score"])
            if x_va_real is not None and y_va_real is not None and len(x_va_real) > 0:
                vr_m = compute_metrics(forward_f32(x_va_real, cand_w), y_va_real)
                score = 0.55 * score + 0.45 * float(vr_m["selection_score"])
            if score > best_score + 1e-4:
                best_score = score
                best_params = {k: v.copy() for k, v in ema.items()}
                stale = 0
            else:
                stale += 3
                if stale >= patience and ep >= 24:
                    break

    out = {"mu": mu.astype(np.float32), "inv_sd": inv_sd.astype(np.float32)}
    for k, v in best_params.items():
        out[k] = v.astype(np.float32)
    if verbose:
        te_m = compute_metrics(forward_f32(x_te_f, out), y_te_f)
        print(
            f"[{tag}] AdamW-EMA(steps={step}) Test macroF1={te_m['macro_f1']:.4f} "
            f"minRec={te_m['worst_recall']:.4f} AUROC={te_m['macro_auroc']:.4f} "
            f"PRAUC={te_m['macro_pr_auc']:.4f} ECE={te_m['ece']:.4f} "
            f"Brier={te_m['brier']:.4f} (n={len(x_te_f)})"
        )
    return out


def train_distilled_mlp(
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
    n_teachers: int = 5,
    kd_alpha: float = 0.35,
    tag: str = "",
    seed: int = 42,
    max_ep: int = 180,
    patience: int = 36,
    batch_size: int = 256,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Train a diverse multi-seed teacher ensemble and distill into one compact float32 student."""
    teachers: list[dict[str, np.ndarray]] = []
    p_ens_tr = np.zeros((len(x_tr), OUT_DIM), dtype=np.float32)
    p_ens_te = np.zeros((len(x_te), OUT_DIM), dtype=np.float32)

    cfgs = (
        (8.0e-3, 1.0, 0.002, 0.004, 0.0),
        (7.0e-3, 1.2, 0.003, 0.006, 0.0),
        (9.0e-3, 0.8, 0.001, 0.003, 0.0),
        (7.5e-3, 1.0, 0.002, 0.005, 0.0),
        (8.5e-3, 1.1, 0.002, 0.004, 0.0),
    )
    for t in range(n_teachers):
        lr_t, gam_t, ls_t, ns_t, mx_t = cfgs[t % len(cfgs)]
        wt = train_mlp(
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            sample_w=sample_w,
            x_va_real=x_va_real,
            y_va_real=y_va_real,
            tag=f"{tag}-T{t + 1}",
            seed=seed + 101 * (t + 1),
            max_ep=max_ep,
            patience=patience,
            batch_size=batch_size,
            lr_max=lr_t,
            gamma=gam_t,
            label_smooth=ls_t,
            noise_std=ns_t,
            mixup_prob=mx_t,
            verbose=False,
        )
        teachers.append(wt)
        p_ens_tr += forward_f32(x_tr, wt)
        p_ens_te += forward_f32(x_te, wt)

    p_ens_tr = (p_ens_tr / np.float32(n_teachers)).astype(np.float32)
    p_ens_te = (p_ens_te / np.float32(n_teachers)).astype(np.float32)
    if verbose:
        em = compute_metrics(p_ens_te, y_te)
        print(
            f"[{tag}] Ensemble({n_teachers}) Test macroF1={em['macro_f1']:.4f} "
            f"minRec={em['worst_recall']:.4f} AUROC={em['macro_auroc']:.4f} "
            f"PRAUC={em['macro_pr_auc']:.4f} ECE={em['ece']:.4f} Brier={em['brier']:.4f}"
        )

    student = train_mlp(
        x_tr,
        y_tr,
        x_va,
        y_va,
        x_te,
        y_te,
        sample_w=sample_w,
        soft_tr=p_ens_tr,
        kd_alpha=kd_alpha,
        x_va_real=x_va_real,
        y_va_real=y_va_real,
        tag=f"{tag}-KD",
        seed=seed + 777,
        max_ep=max_ep + 20,
        patience=patience + 6,
        batch_size=batch_size,
        lr_max=7.5e-3,
        gamma=1.0,
        label_smooth=0.001,
        noise_std=0.002,
        mixup_prob=0.0,
        verbose=verbose,
    )
    return student
