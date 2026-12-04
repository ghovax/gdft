"""SCF ML controller v2 package."""

from .data import (
    ID_CASES,
    ID_MOLS,
    OOD_CASES,
    OOD_CASES_V1,
    OOD_MOLS,
    assert_disjoint_splits,
    augment_full_state_space,
    collect_traces,
    stratified_split,
)
from .export import (
    format_c_weights,
    parse_c_arrays,
    patch_c_weights,
    verify_c_parity,
)
from .features import (
    FEAT_DIM,
    FEAT_DIM_V1,
    FEAT_NAMES,
    HEAD_NAMES,
    HIDDEN_DIM,
    OUT_DIM,
    STALL_WIN,
    label_state,
    make_feat,
)
from .model import (
    compute_metrics,
    forward_f32,
    hidden_f32,
    logits_f32,
    train_distilled_mlp,
    train_mlp,
)
from .wsp_lp import (
    fit_platt_f32,
    fit_temperature_f32,
    wsp_mine_weak_spots,
    wsp_refine_lp,
)

__all__ = [
    "FEAT_DIM",
    "FEAT_DIM_V1",
    "FEAT_NAMES",
    "HEAD_NAMES",
    "HIDDEN_DIM",
    "ID_CASES",
    "ID_MOLS",
    "OOD_CASES",
    "OOD_CASES_V1",
    "OOD_MOLS",
    "OUT_DIM",
    "STALL_WIN",
    "assert_disjoint_splits",
    "augment_full_state_space",
    "collect_traces",
    "compute_metrics",
    "fit_platt_f32",
    "fit_temperature_f32",
    "format_c_weights",
    "forward_f32",
    "hidden_f32",
    "label_state",
    "logits_f32",
    "make_feat",
    "parse_c_arrays",
    "patch_c_weights",
    "stratified_split",
    "train_distilled_mlp",
    "train_mlp",
    "verify_c_parity",
    "wsp_mine_weak_spots",
    "wsp_refine_lp",
]
