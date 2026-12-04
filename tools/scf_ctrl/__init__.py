"""Modular ML SCF convergence controller training, WSP-LP refinement, and C export."""

from __future__ import annotations

from .export import (
    find_libgdft,
    format_c_arrays,
    parse_c_arrays,
    patch_c_weights,
    verify_c_parity,
)
from .features import (
    FEAT_DIM,
    FEAT_NAMES,
    HEAD_NAMES,
    HIDDEN_DIM,
    OUT_DIM,
    label_state,
    make_feat,
)
from .model import (
    compute_metrics,
    forward_f32,
    hidden_f32,
    logits_f32,
    sigmoid_f32,
    train_mlp,
)
from .wsp_lp import fit_temperature_f32, wsp_mine_weak_spots, wsp_refine_lp

__all__ = [
    "FEAT_DIM",
    "FEAT_NAMES",
    "HEAD_NAMES",
    "HIDDEN_DIM",
    "OUT_DIM",
    "compute_metrics",
    "find_libgdft",
    "fit_temperature_f32",
    "format_c_arrays",
    "forward_f32",
    "hidden_f32",
    "label_state",
    "logits_f32",
    "make_feat",
    "parse_c_arrays",
    "patch_c_weights",
    "sigmoid_f32",
    "train_mlp",
    "verify_c_parity",
    "wsp_mine_weak_spots",
    "wsp_refine_lp",
]
