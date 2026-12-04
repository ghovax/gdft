"""Single source of truth for SCF controller v2 features, labels, and C ABI schema.

C ABI contract (`src/scf/scf_ctrl.c` and `src/drv/scf/scf.c`):
  Input `feat[16]` (float32):
    0: log10(max(err, 1e-12)) * 0.25
    1: log10(max(prev, 1e-12)) * 0.25
    2: clamp(log10(max(err, 1e-12) / max(prev, 1e-12)), -2.0, 2.0)
    3: clamp(de, -2.0, 2.0)
    4: clamp(excess, 0.0, 5.0) * 0.2
    5: clamp(gap * 10.0, -1.0, 3.0)
    6: clamp(stall_ratio, -2.0, 2.0) * 0.5
       where stall_ratio = log10(max(err, 1e-12) / max(oldest_err, 1e-12)) over STALL_WIN=10
       when !crs and window has >= 2 steps, else 0.0
    7: is_uhf (1.0f if ns > 1 else 0.0f)
    8: clamp(diis_cnt / 8.0, 0.0, 1.0)
    9: clamp(ups / 4.0, 0.0, 1.0)
   10: crs (1.0f if coarse-grid phase else 0.0f)
   11: clamp(it / 30.0, 0.0, 2.0)
   12: de_flip_rate in [0.0, 1.0] (energy-change sign-flip fraction over STALL_WIN when !crs)
   13: clamp(ratio_cur - ratio_prev, -2.0, 2.0) * 0.5 (commutator-error log acceleration)
   14: clamp((gap - gap_prev) * 20.0, -1.0, 1.0) (HOMO-LUMO gap compression/change)
   15: regime_dft_rsh (0.0 HF, 0.5 LDA/GGA/hybrid DFT, 1.0 RSH/meta-GGA DFT)

  Output `ctrl_out[4]` (float32 probabilities in (0, 1)):
    0: mix   - ADIIS trigger (read in src/drv/scf/scf.c, threshold > 0.5f)
    1: damp  - density damping trigger (read in src/drv/scf/scf.c, thresholds > 0.5f / > 0.65f)
    2: shift - dynamic level-shift trigger (read in src/drv/scf/scf.c, threshold > 0.5f)
    3: qc    - SOSCF/QC trigger (read in src/drv/scf/scf.c need_qc, threshold > 0.65f)
"""

from __future__ import annotations

import math

import numpy as np

FEAT_DIM_V1 = 12
FEAT_DIM = 16
HIDDEN_DIM = 32
OUT_DIM = 4
STALL_WIN = 10

FEAT_NAMES: tuple[str, ...] = (
    "log10_err_q",
    "log10_prev_q",
    "log10_err_ratio",
    "de_clamped",
    "excess_scaled",
    "gap_scaled",
    "stall_ratio",
    "is_uhf",
    "diis_cnt_scaled",
    "ups_scaled",
    "crs",
    "it_scaled",
    "de_flip_rate",
    "err_accel",
    "gap_delta",
    "regime_dft_rsh",
)

HEAD_NAMES: tuple[str, ...] = ("mix", "damp", "shift", "qc")


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(val, hi))


def make_feat(
    it: int,
    err: float,
    prev: float,
    de: float,
    excess: float,
    gap: float,
    is_uhf: float,
    dim: int,
    ups: int,
    crs: int,
    stall_ratio: float = 0.0,
    de_flip_rate: float = 0.0,
    err_accel: float = 0.0,
    gap_delta: float = 0.0,
    regime_dft_rsh: float = 0.5,
) -> np.ndarray:
    """Build the 16-element float32 feature vector with exact C clamp parity."""
    err_f = max(1e-12, err)
    prev_f = max(1e-12, prev)
    ratio = math.log10(err_f / prev_f)
    stall_f = _clamp(stall_ratio, -2.0, 2.0) * 0.5 if not crs else 0.0
    flip_f = _clamp(de_flip_rate, 0.0, 1.0) if not crs else 0.0
    accel_f = _clamp(err_accel, -2.0, 2.0) * 0.5
    gdelta_f = _clamp(gap_delta * 20.0, -1.0, 1.0)
    reg_f = _clamp(regime_dft_rsh, 0.0, 1.0)
    return np.array(
        [
            math.log10(err_f) * 0.25,
            math.log10(prev_f) * 0.25,
            _clamp(ratio, -2.0, 2.0),
            _clamp(de, -2.0, 2.0),
            _clamp(excess, 0.0, 5.0) * 0.2,
            _clamp(gap * 10.0, -1.0, 3.0),
            stall_f,
            1.0 if is_uhf > 0.5 else 0.0,
            _clamp(dim / 8.0, 0.0, 1.0),
            _clamp(ups / 4.0, 0.0, 1.0),
            1.0 if crs else 0.0,
            _clamp(it / 30.0, 0.0, 2.0),
            flip_f,
            accel_f,
            gdelta_f,
            reg_f,
        ],
        dtype=np.float32,
    )


def label_state(
    it: int,
    err: float,
    prev: float,
    de: float,
    excess: float,
    gap: float,
    is_uhf: float,
    ups: int,
    crs: int,
    stall_ratio: float = 0.0,
    de_flip_rate: float = 0.0,
    err_accel: float = 0.0,
    gap_delta: float = 0.0,
    regime_dft_rsh: float = 0.5,
) -> np.ndarray:
    """Compute binary float32 control targets [mix, damp, shift, qc]."""
    del is_uhf, de_flip_rate, err_accel, gap_delta, regime_dft_rsh
    e_jump = it >= 1 and not crs and de > 0.1
    osc = it >= 3 and ((err > 2.0 and err > 1.5 * prev) or (not crs and excess > 2.0))
    big_stall = (
        not crs and err > 0.5 and it >= 1 and (excess > 1e-3 or err > 1.05 * prev)
    )
    want_mix = float(e_jump or osc or big_stall)
    want_damp = float(
        big_stall or (it >= 2 and (e_jump or osc or (gap < 0.015 and err > 1e-2)))
    )
    stalled_like = (
        not crs
        and err > 1e-3
        and (
            (ups >= 2 and err > 0.8 * prev)
            or (it >= 5 and stall_ratio > -0.30 and err > 0.9 * prev)
        )
    )
    need_shift = not crs and (
        osc
        or (stalled_like and gap < 0.08)
        or (gap < 0.025 and err > 2e-4 and err > 0.5 * prev)
    )
    want_shift = float(need_shift)
    want_qc = float(
        not crs and it >= 3 and stalled_like and err > (2e-4 if gap <= 0.005 else 1e-2)
    )
    return np.array([want_mix, want_damp, want_shift, want_qc], dtype=np.float32)
