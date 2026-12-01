"""Automated 70/15/15 + OOD pipeline with multi-round WSP-LP weak-spot mining, AdamW, Dropout, and Z-score folding."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import scf_pyscf as sp

TRACE_RE = re.compile(
    r"it=(\d+)\s+e=([-\d.]+)\s+err=([\deE.+-]+)\s+dmix=(\d+)\s+cap=(\d+)\s+"
    r"sosc=(\d+)\s+veto=(\d+)\s+dead=(\d+)\s+damp=(\d+)\s+shift=([-\d.]+)\s+"
    r"smear=(\d+)\s+gap=([-\deE.+-]+)\s+dim=(\d+)\s+crs=(\d+)"
)

EXTRA_MOLS: dict[str, tuple[str, int, int, str]] = {
    "benzene": (
        (
            "C 0.000 1.396 0.000\nC 1.209 0.698 0.000\nC 1.209 -0.698 0.000\n"
            "C 0.000 -1.396 0.000\nC -1.209 -0.698 0.000\nC -1.209 0.698 0.000\n"
            "H 0.000 2.479 0.000\nH 2.147 1.240 0.000\nH 2.147 -1.240 0.000\n"
            "H 0.000 -2.479 0.000\nH -2.147 -1.240 0.000\nH -2.147 1.240 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "pyridine": (
        (
            "N 0.000 1.339 0.000\nC 1.142 0.694 0.000\nC 1.196 -0.694 0.000\n"
            "C 0.000 -1.385 0.000\nC -1.196 -0.694 0.000\nC -1.142 0.694 0.000\n"
            "H 2.060 1.270 0.000\nH 2.150 -1.210 0.000\nH 0.000 -2.470 0.000\n"
            "H -2.150 -1.210 0.000\nH -2.060 1.270 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "pyrrole": (
        (
            "N 0.000 1.120 0.000\nC 1.120 0.350 0.000\nC 0.710 -0.960 0.000\n"
            "C -0.710 -0.960 0.000\nC -1.120 0.350 0.000\nH 0.000 2.120 0.000\n"
            "H 2.100 0.800 0.000\nH 1.350 -1.830 0.000\nH -1.350 -1.830 0.000\n"
            "H -2.100 0.800 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "furan": (
        (
            "O 0.000 1.100 0.000\nC 1.090 0.340 0.000\nC 0.710 -0.950 0.000\n"
            "C -0.710 -0.950 0.000\nC -1.090 0.340 0.000\nH 2.080 0.780 0.000\n"
            "H 1.340 -1.820 0.000\nH -1.340 -1.820 0.000\nH -2.080 0.780 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "glycine_zwit": (
        (
            "N -1.340 0.140 0.000\nC -0.020 -0.520 0.000\nC 1.120 0.480 0.000\n"
            "O 0.900 1.700 0.000\nO 2.260 -0.040 0.000\nH -1.400 0.720 0.840\n"
            "H -1.400 0.720 -0.840\nH -2.100 -0.550 0.000\nH 0.040 -1.160 0.880\n"
            "H 0.040 -1.160 -0.880"
        ),
        0,
        0,
        "def2-svp",
    ),
    "formic_dimer": (
        (
            "C -1.900 0.000 0.000\nO -1.250 1.070 0.000\nO -1.250 -1.070 0.000\n"
            "H -3.000 0.000 0.000\nH -0.250 -1.020 0.000\n"
            "C 1.900 0.000 0.000\nO 1.250 -1.070 0.000\nO 1.250 1.070 0.000\n"
            "H 3.000 0.000 0.000\nH 0.250 1.020 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "zn_oh2": (
        (
            "Zn 0.000 0.000 0.000\nO 0.000 0.000 2.050\nH 0.000 0.760 2.650\n"
            "H 0.000 -0.760 2.650\nO 0.000 0.000 -2.050\nH 0.000 0.760 -2.650\n"
            "H 0.000 -0.760 -2.650"
        ),
        2,
        0,
        "def2-svp",
    ),
    "fe_t": ("Fe 0.000 0.000 0.000", 0, 4, "def2-svp"),
    "fe_co": (
        "Fe 0.000 0.000 0.000\nC 0.000 0.000 1.800\nO 0.000 0.000 2.950",
        0,
        2,
        "def2-svp",
    ),
    "cu_nh3": (
        (
            "Cu 0.000 0.000 0.000\nN 0.000 0.000 2.020\nH 0.940 0.000 2.400\n"
            "H -0.470 0.810 2.400\nH -0.470 -0.810 2.400"
        ),
        2,
        1,
        "def2-svp",
    ),
    "cr_h2o": (
        "Cr 0.000 0.000 0.000\nO 0.000 0.000 2.050\nH 0.000 0.760 2.650\nH 0.000 -0.760 2.650",
        3,
        3,
        "def2-svp",
    ),
    "ti_cl2": (
        "Ti 0.000 0.000 0.000\nCl 0.000 0.000 2.250\nCl 0.000 0.000 -2.250",
        0,
        2,
        "def2-svp",
    ),
    "n2_25": ("N 0.000 0.000 0.000\nN 0.000 0.000 2.500", 0, 0, "def2-svp"),
    "co_str": ("C 0.000 0.000 0.000\nO 0.000 0.000 2.200", 0, 0, "def2-svp"),
    "o2_str": ("O 0.000 0.000 0.000\nO 0.000 0.000 2.300", 0, 2, "def2-svp"),
    "f2_str": ("F 0.000 0.000 0.000\nF 0.000 0.000 2.400", 0, 0, "def2-svp"),
    "ho2": (
        "H 0.000 0.880 -0.600\nO 0.000 0.000 0.000\nO 0.000 0.000 1.330",
        0,
        1,
        "def2-svp",
    ),
    "o2_minus": ("O 0.000 0.000 0.000\nO 0.000 0.000 1.350", -1, 1, "def2-svp"),
    "h3o_plus": (
        "O 0.000 0.000 0.000\nH 0.940 0.000 0.280\nH -0.470 0.810 0.280\nH -0.470 -0.810 0.280",
        1,
        0,
        "def2-svp",
    ),
}

# Strictly held-out out-of-distribution (OOD) chemical systems never seen during training or validation
OOD_MOLS: dict[str, tuple[str, int, int, str]] = {
    "so2": (
        "S 0.000 0.000 0.360\nO 0.000 1.240 -0.360\nO 0.000 -1.240 -0.360",
        0,
        0,
        "def2-svp",
    ),
    "s2_t": ("S 0.000 0.000 0.000\nS 0.000 0.000 1.900", 0, 2, "def2-svp"),
    "cl2_str": ("Cl 0.000 0.000 0.000\nCl 0.000 0.000 2.800", 0, 0, "def2-svp"),
    "b2h6": (
        (
            "B 0.000 0.000 0.880\nB 0.000 0.000 -0.880\nH 0.000 0.970 0.000\n"
            "H 0.000 -0.970 0.000\nH 1.030 0.000 1.460\nH -1.030 0.000 1.460\n"
            "H 1.030 0.000 -1.460\nH -1.030 0.000 -1.460"
        ),
        0,
        0,
        "def2-svp",
    ),
    "c2h2_str": (
        "C 0.000 0.000 -1.100\nC 0.000 0.000 1.100\nH 0.000 0.000 -2.160\nH 0.000 0.000 2.160",
        0,
        0,
        "def2-svp",
    ),
    "mno_q": ("Mn 0.000 0.000 0.000\nO 0.000 0.000 1.750", 0, 3, "def2-svp"),
    "feh_q": ("Fe 0.000 0.000 0.000\nH 0.000 0.000 1.650", 0, 3, "def2-svp"),
    "cuh": ("Cu 0.000 0.000 0.000\nH 0.000 0.000 1.500", 0, 0, "def2-svp"),
    "pf3": (
        "P 0.000 0.000 0.450\nF 0.000 1.380 -0.350\nF 1.195 -0.690 -0.350\nF -1.195 -0.690 -0.350",
        0,
        0,
        "def2-svp",
    ),
    "thiophene": (
        (
            "S 0.000 1.190 0.000\nC 1.240 0.050 0.000\nC 0.710 -1.220 0.000\n"
            "C -0.710 -1.220 0.000\nC -1.240 0.050 0.000\nH 2.290 0.300 0.000\n"
            "H 1.320 -2.110 0.000\nH -1.320 -2.110 0.000\nH -2.290 0.300 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
}

EXTRA_CASES: list[tuple[str, str, str]] = [
    ("water", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("water", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("ohminus", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("ohminus", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("ammonium", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("h3o_plus", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("o2", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("o2", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("o2_minus", "pbepbe", ""),
    ("o2_minus", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("oh", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("ho2", "pbepbe", ""),
    ("ho2", "b3lyp", ""),
    ("co", "pbepbe", "Grid=Ultrafine"),
    ("co", "wb97xd", "Grid=Ultrafine"),
    ("n2str", "pbepbe", ""),
    ("n2str", "b3lyp", ""),
    ("n2mid", "pbepbe", ""),
    ("n2_25", "pbepbe", ""),
    ("n2_25", "b3lyp", ""),
    ("co_str", "pbepbe", ""),
    ("co_str", "b3lyp", ""),
    ("o2_str", "pbepbe", ""),
    ("f2_str", "pbepbe", ""),
    ("f2_str", "b3lyp", ""),
    ("h2ostr3x", "pbepbe", ""),
    ("h2ostr3x", "tpsstpss", ""),
    ("o3", "pbepbe", "Grid=Ultrafine"),
    ("o3", "tpsstpss", ""),
    ("wstr", "pbepbe", ""),
    ("fe_t", "pbepbe", ""),
    ("fe_t", "b3lyp", ""),
    ("ni_t", "pbepbe", ""),
    ("ni_t", "b3lyp", ""),
    ("cu_nh3", "pbepbe", ""),
    ("cu_nh3", "b3lyp", ""),
    ("cr_h2o", "pbepbe", ""),
    ("cr_h2o", "b3lyp", ""),
    ("ti_cl2", "pbepbe", ""),
    ("ti_cl2", "b3lyp", ""),
    ("benzene", "pbepbe", "Grid=Ultrafine"),
    ("benzene", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("pyridine", "pbepbe", "Grid=Ultrafine"),
    ("pyridine", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("pyrrole", "pbepbe", ""),
    ("furan", "pbepbe", ""),
    ("glycine_zwit", "pbepbe", "Grid=Ultrafine"),
    ("glycine_zwit", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("glycine_zwit", "pbepbe", "SCRF=(SMD,Solvent=Water)"),
    ("formic_dimer", "pbepbe", "Grid=Ultrafine"),
    ("formic_dimer", "b3lyp", ""),
    ("zn_oh2", "pbepbe", "Grid=Ultrafine"),
    ("zn_oh2", "b3lyp", ""),
    ("fe_co", "pbepbe", ""),
    ("fe_co", "b3lyp", ""),
]

OOD_CASES: list[tuple[str, str, str]] = [
    ("so2", "pbepbe", "Grid=Ultrafine"),
    ("so2", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("s2_t", "pbepbe", ""),
    ("s2_t", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("cl2_str", "pbepbe", ""),
    ("cl2_str", "b3lyp", ""),
    ("b2h6", "pbepbe", "Grid=Ultrafine"),
    ("c2h2_str", "pbepbe", ""),
    ("c2h2_str", "b3lyp", ""),
    ("mno_q", "pbepbe", ""),
    ("mno_q", "b3lyp", ""),
    ("feh_q", "pbepbe", ""),
    ("cuh", "pbepbe", "Grid=Ultrafine"),
    ("cuh", "b3lyp", ""),
    ("pf3", "pbepbe", "SCRF=(SMD,Solvent=Water)"),
    ("thiophene", "pbepbe", "Grid=Ultrafine"),
    ("thiophene", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
]


def label_state(
    it: int,
    err: float,
    prev: float,
    de: float,
    excess: float,
    gap: float,
    has_tm: float,
    is_uhf: float,
    ups: int,
    crs: int,
) -> np.ndarray:
    e_jump = it >= 2 and not crs and de > 0.1
    osc = it >= 3 and ((err > 2.0 and err > 1.5 * prev) or (not crs and excess > 2.0))
    tm_uhf = bool(has_tm) and bool(is_uhf)
    tm_wild = (
        bool(has_tm)
        and err > 0.25
        and it >= 1
        and (it < (10 if is_uhf else 6) or de > 0.05)
    )
    want_mix = float(e_jump or osc or tm_wild)
    want_damp = float(
        tm_wild or (it >= 2 and (e_jump or osc or (gap < 0.015 and err > 1e-2)))
    )
    tail_ok = it >= 12 and not osc and err < 0.02
    gap_thr = 0.014 if tail_ok else 0.025
    need_shift = not crs and (
        osc
        or (not tm_uhf and gap < gap_thr and it >= 6 and (err > 2e-4 or gap < 0.05))
        or (it >= 12 and err > 0.5)
    )
    want_shift = 0.80 if need_shift else 0.0
    want_qc = float(
        not crs
        and not is_uhf
        and it >= 5
        and err > 0.05
        and ((bool(has_tm) and gap > 0.02) or (err < 0.4 and gap > 0.15))
    )
    return np.array([want_mix, want_damp, want_shift, want_qc], dtype=np.float32)


def make_feat(
    it: int,
    err: float,
    prev: float,
    de: float,
    excess: float,
    gap: float,
    has_tm: float,
    is_uhf: float,
    dim: int,
    ups: int,
    crs: int,
) -> np.ndarray:
    return np.array(
        [
            math.log10(max(err, 1e-12)) / 4.0,
            math.log10(max(prev, 1e-12)) / 4.0,
            max(-2.0, min(2.0, math.log10(max(err, 1e-12) / max(prev, 1e-12)))),
            max(-2.0, min(2.0, de)),
            min(5.0, excess) / 5.0,
            max(-1.0, min(3.0, gap * 10.0)),
            has_tm,
            is_uhf,
            min(1.0, dim / 8.0),
            min(1.0, ups / 4.0),
            float(crs),
            min(2.0, it / 30.0),
        ],
        dtype=np.float32,
    )


def _run_one_case(
    binary: Path, item: tuple[str, str, str]
) -> tuple[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray]]]:
    name, func, extra = item
    mols = {**sp.MOLECULES, **EXTRA_MOLS, **OOD_MOLS}
    atoms, charge, spin, basis = mols[name]
    has_tm = float(
        any(el in atoms for el in ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"))
    )
    is_uhf = float(spin > 0)
    route = f"{'u' if spin else ''}{func}/{basis} NoSymm SCF=Tight {extra}".strip()
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    env = dict(os.environ, GDFT_SCF_TRACE="1")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gjf = d / "job.gjf"
        log = d / "job.log"
        gjf.write_text(f"# {route}\n\n{name}\n\n{charge} {spin + 1}\n{atoms}\n")
        res = subprocess.run(
            [str(binary), str(gjf), str(log)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        e_best, e_last, prev_err = 1e30, 0.0, 1.0
        hist_err: list[float] = []
        for line in res.stderr.splitlines():
            m = TRACE_RE.search(line)
            if not m:
                continue
            it = int(m.group(1)) - 1
            e_tot, err = float(m.group(2)), float(m.group(3))
            gap, dim, crs = float(m.group(12)), int(m.group(13)), int(m.group(14))
            if it > 0 and not crs and e_tot < e_best:
                e_best = e_tot
            hist_err.append(err)
            ups = sum(
                1
                for k in range(1, min(len(hist_err), 8))
                if hist_err[-k] > 1.2 * hist_err[-k - 1]
            )
            de = (e_tot - e_last) if (it > 0 and e_last != 0.0 and not crs) else 0.0
            excess = max(0.0, e_tot - e_best) if (it > 0 and not crs) else 0.0
            rows.append(
                (
                    make_feat(
                        it,
                        err,
                        prev_err,
                        de,
                        excess,
                        gap,
                        has_tm,
                        is_uhf,
                        dim,
                        ups,
                        crs,
                    ),
                    label_state(
                        it, err, prev_err, de, excess, gap, has_tm, is_uhf, ups, crs
                    ),
                )
            )
            if not crs:
                e_last = e_tot
            prev_err = err
    return (int(has_tm), int(is_uhf), int(bool(extra))), rows


def augment_full_state_space(
    rng: np.random.Generator, count: int, ood: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified space-filling coverage over the entire SCF state space (and extreme OOD regimes)."""
    xs, ys = [], []
    for k in range(count):
        # Mix Halton/quasi-stratified uniform bins with boundary-focused samples
        u = (k + rng.random()) / count
        if ood:
            err = 10.0 ** rng.uniform(-6.5, 1.3)
            prev = err * (10.0 ** rng.uniform(-1.5, 1.5))
            de = (
                rng.uniform(-1.5, 4.0)
                if rng.random() < 0.35
                else rng.uniform(-0.1, 0.1)
            )
            excess = (
                rng.uniform(0.0, 7.0) if rng.random() < 0.3 else rng.uniform(0.0, 0.05)
            )
            gap = (
                rng.uniform(-0.20, 0.08)
                if rng.random() < 0.6
                else rng.uniform(0.08, 0.6)
            )
            it = int(rng.integers(0, 100))
        else:
            err = 10.0 ** (-5.5 + 6.2 * u)
            prev = err * (10.0 ** rng.uniform(-1.0, 1.0))
            de = (
                rng.uniform(-0.8, 2.5)
                if rng.random() < 0.28
                else rng.uniform(-0.05, 0.05)
            )
            excess = (
                rng.uniform(0.0, 3.5) if rng.random() < 0.25 else rng.uniform(0.0, 0.02)
            )
            gap = (
                rng.uniform(-0.08, 0.05)
                if rng.random() < 0.55
                else rng.uniform(0.05, 0.4)
            )
            it = int(rng.integers(0, 60))
        has_tm = float(rng.random() < 0.35)
        is_uhf = float(rng.random() < 0.40)
        dim = int(rng.integers(1, 9))
        ups = int(rng.integers(0, 5))
        crs = int(rng.random() < 0.15)
        xs.append(
            make_feat(it, err, prev, de, excess, gap, has_tm, is_uhf, dim, ups, crs)
        )
        ys.append(label_state(it, err, prev, de, excess, gap, has_tm, is_uhf, ups, crs))
    return np.stack(xs), np.stack(ys)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def train_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    tag: str = "R1",
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    mu = x_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 0.1).astype(np.float32)
    xn_tr = (x_tr - mu) / sd
    xn_va = (x_va - mu) / sd
    xn_te = (x_te - mu) / sd

    w1 = (rng.standard_normal((12, 16)) * np.sqrt(2.0 / 12)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = (rng.standard_normal((16, 16)) * np.sqrt(2.0 / 16)).astype(np.float32)
    b2 = np.zeros(16, dtype=np.float32)
    w3 = (rng.standard_normal((16, 4)) * np.sqrt(1.0 / 16)).astype(np.float32)
    b3 = np.zeros(4, dtype=np.float32)
    params = [w1, b1, w2, b2, w3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    pos_rate = np.clip(np.mean(y_tr > 0.5, axis=0), 0.05, 0.95)
    pos_w = np.clip((1.0 - pos_rate) / pos_rate, 1.0, 3.0).astype(np.float32)

    lr_max, lr_min, wd, p_drop = 6e-3, 2e-4, 3e-4, 0.15
    n, max_ep = len(xn_tr), 450
    best_val, best_params, bad_ep = 1e30, [p.copy() for p in params], 0

    def eval_split(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        h1 = np.maximum(0.0, x @ w1 + b1)
        h2 = np.maximum(0.0, h1 @ w2 + b2)
        p = sigmoid(h2 @ w3 + b3)
        yb = (y > 0.5).astype(np.float32)
        bce = -(pos_w * yb * np.log(p + 1e-7) + (1.0 - yb) * np.log(1.0 - p + 1e-7))
        return float(np.mean(bce)), np.mean((p > 0.5) == (y > 0.5), axis=0)

    for ep in range(1, max_ep + 1):
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * ep / max_ep))
        perm = rng.permutation(n)
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            xb = xn_tr[idx] + rng.normal(0.0, 0.03, size=xn_tr[idx].shape).astype(
                np.float32
            )
            yb = (y_tr[idx] > 0.5).astype(np.float32)
            z1 = xb @ w1 + b1
            h1 = np.maximum(0.0, z1)
            m1 = (rng.random(h1.shape) >= p_drop).astype(np.float32) / (1.0 - p_drop)
            h1d = h1 * m1
            z2 = h1d @ w2 + b2
            h2 = np.maximum(0.0, z2)
            m2 = (rng.random(h2.shape) >= p_drop).astype(np.float32) / (1.0 - p_drop)
            h2d = h2 * m2
            p = sigmoid(h2d @ w3 + b3)
            wt = np.where(yb > 0.5, pos_w, 1.0)
            dz3 = wt * (p - yb) / len(idx)
            dw3 = h2d.T @ dz3
            db3 = dz3.sum(axis=0)
            dh2 = (dz3 @ w3.T) * m2 * (z2 > 0)
            dw2 = h1d.T @ dh2
            db2 = dh2.sum(axis=0)
            dh1 = (dh2 @ w2.T) * m1 * (z1 > 0)
            dw1 = xb.T @ dh1
            db1 = dh1.sum(axis=0)
            grads = [dw1, db1, dw2, db2, dw3, db3]
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
            scale = min(1.0, 2.0 / (gnorm + 1e-8))
            for k, (pa, g) in enumerate(zip(params, grads)):
                g = g * scale
                if k % 2 == 0:
                    pa *= 1.0 - lr * wd
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                mh = m[k] / (1.0 - 0.9**ep)
                vh = v[k] / (1.0 - 0.999**ep)
                pa -= lr * mh / (np.sqrt(vh) + 1e-8)
        va_loss, _ = eval_split(xn_va, y_va)
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_params = [p.copy() for p in params]
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= 50:
                break

    for p, bp in zip(params, best_params):
        p[...] = bp
    tr_loss, tr_acc = eval_split(xn_tr, y_tr)
    va_loss, va_acc = eval_split(xn_va, y_va)
    te_loss, te_acc = eval_split(xn_te, y_te)
    print(
        f"[{tag}] AdamW+Drop Train BCE={tr_loss:.4f} acc={np.round(tr_acc, 3)} (n={len(x_tr)})"
    )
    print(
        f"[{tag}] AdamW+Drop Val   BCE={va_loss:.4f} acc={np.round(va_acc, 3)} (n={len(x_va)})"
    )
    print(
        f"[{tag}] AdamW+Drop Test  BCE={te_loss:.4f} acc={np.round(te_acc, 3)} (n={len(x_te)})"
    )
    w1_eff = (w1 / sd.T).astype(np.float32)
    b1_eff = (b1 - ((mu / sd) @ w1).ravel()).astype(np.float32)
    return {"w1": w1_eff, "b1": b1_eff, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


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
    tag: str = "R1",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    w1, b1, w2, b2 = weights["w1"], weights["b1"], weights["w2"], weights["b2"]
    h_tr = np.maximum(0.0, np.maximum(0.0, x_tr @ w1 + b1) @ w2 + b2).astype(np.float64)
    h_va = np.maximum(0.0, np.maximum(0.0, x_va @ w1 + b1) @ w2 + b2).astype(np.float64)
    h_te = np.maximum(0.0, np.maximum(0.0, x_te @ w1 + b1) @ w2 + b2).astype(np.float64)
    h_oo = np.maximum(0.0, np.maximum(0.0, x_ood @ w1 + b1) @ w2 + b2).astype(
        np.float64
    )
    w3_new = weights["w3"].copy()
    b3_new = weights["b3"].copy()
    n, d = h_tr.shape
    margin = 1.0
    is_crit = (x_tr[:, 5] < 0.3) | (x_tr[:, 6] > 0.5) | (x_tr[:, 9] > 0.4)
    slack_w = np.where(is_crit, 8.0, 2.0)
    margins = np.zeros((n, 4), dtype=np.float64)

    for j in range(4):
        sgn = np.where(y_tr[:, j] > 0.5, 1.0, -1.0)
        c = np.concatenate([np.ones(2 * d + 2), slack_w])
        a_ub = np.zeros((n, 2 * d + 2 + n), dtype=np.float64)
        a_ub[:, :d] = -sgn[:, None] * h_tr
        a_ub[:, d : 2 * d] = sgn[:, None] * h_tr
        a_ub[:, 2 * d] = -sgn
        a_ub[:, 2 * d + 1] = sgn
        a_ub[np.arange(n), 2 * d + 2 + np.arange(n)] = -1.0
        b_ub = np.full(n, -margin, dtype=np.float64)
        bounds = [(0.0, 12.0)] * (2 * d + 2) + [(0.0, None)] * n
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success:
            sol = res.x
            w3_new[:, j] = (sol[:d] - sol[d : 2 * d]).astype(np.float32)
            b3_new[j] = np.float32(sol[2 * d] - sol[2 * d + 1])
        margins[:, j] = sgn * (
            h_tr @ w3_new[:, j].astype(np.float64) + float(b3_new[j])
        )

    out = {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3_new, "b3": b3_new}
    for nm, h, y in (
        ("Train", h_tr, y_tr),
        ("Val  ", h_va, y_va),
        ("Test ", h_te, y_te),
        ("OOD  ", h_oo, y_ood),
    ):
        p = sigmoid(h @ w3_new + b3_new)
        print(
            f"[{tag}] WSP-LP {nm} acc={np.round(np.mean((p > 0.5) == (y > 0.5), axis=0), 3)}"
        )
    return out, margins


def wsp_mine_weak_spots(
    x_tr: np.ndarray, margins: np.ndarray, rng: np.random.Generator, count: int = 2500
) -> tuple[np.ndarray, np.ndarray]:
    """Identify low-margin / violated states via WSP-LP slacks and synthesize targeted edge-cases."""
    min_m = margins.min(axis=1)
    weak_idx = np.where(min_m < 0.40)[0]
    heads = ["mix", "damp", "shift", "qc"]
    counts = [int(np.sum(margins[:, j] < 0.40)) for j in range(4)]
    print(
        f"WSP Weak-Spot Mining: {len(weak_idx)} low-margin points (<0.40), per-head={dict(zip(heads, counts))}"
    )
    if len(weak_idx) == 0:
        return augment_full_state_space(rng, count)

    xs, ys = [], []
    picks = rng.choice(weak_idx, size=count, replace=True)
    for idx in picks:
        f = x_tr[idx]
        err = (10.0 ** (float(f[0]) * 4.0)) * (10.0 ** rng.uniform(-0.35, 0.35))
        prev = err / (10.0 ** max(-2.0, min(2.0, float(f[2]) + rng.uniform(-0.3, 0.3))))
        de = float(f[3]) + rng.uniform(-0.15, 0.15)
        excess = max(0.0, float(f[4]) * 5.0 + rng.uniform(-0.2, 0.2))
        gap = float(f[5]) / 10.0 + rng.uniform(-0.015, 0.015)
        has_tm = float(f[6] > 0.5)
        is_uhf = float(f[7] > 0.5)
        dim = int(np.clip(round(float(f[8]) * 8.0 + rng.integers(-1, 2)), 1, 8))
        ups = int(np.clip(round(float(f[9]) * 4.0 + rng.integers(-1, 2)), 0, 4))
        crs = int(f[10] > 0.5)
        it = int(np.clip(round(float(f[11]) * 30.0 + rng.integers(-3, 4)), 0, 60))
        xs.append(
            make_feat(it, err, prev, de, excess, gap, has_tm, is_uhf, dim, ups, crs)
        )
        ys.append(label_state(it, err, prev, de, excess, gap, has_tm, is_uhf, ups, crs))
    return np.stack(xs), np.stack(ys)


def format_c_arrays(weights: dict[str, np.ndarray]) -> str:
    return "\n".join(
        f"static const float _SCF_{k.upper()}[{arr.size}] = {{ {', '.join(f'{float(v):.6f}f' for v in arr.ravel())} }};"
        for k, arr in weights.items()
    )


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    binary = Path(args[0]) if args else ROOT / "build/g16"
    all_items: list[tuple[str, str, str]] = [
        (n, f, "") for (n, f) in sp.CASES if (n, f) not in sp.EXPECT_UNCONV
    ] + EXTRA_CASES
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda it: _run_one_case(binary, it), all_items))
        ood_results = list(ex.map(lambda it: _run_one_case(binary, it), OOD_CASES))

    buckets: dict[tuple[int, int, int], list[list[tuple[np.ndarray, np.ndarray]]]] = {}
    for key, rows in results:
        if rows:
            buckets.setdefault(key, []).append(rows)
    rng = np.random.default_rng(123)
    tr_rows, va_rows, te_rows = [], [], []
    n_tr_m, n_va_m, n_te_m = 0, 0, 0
    for grp in buckets.values():
        perm = rng.permutation(len(grp))
        c1 = max(1, int(0.70 * len(grp)))
        c2 = max(c1 + 1, int(0.85 * len(grp))) if len(grp) >= 3 else len(grp)
        for i in perm[:c1]:
            tr_rows.extend(grp[i])
            n_tr_m += 1
        for i in perm[c1:c2]:
            va_rows.extend(grp[i])
            n_va_m += 1
        for i in perm[c2:]:
            te_rows.extend(grp[i])
            n_te_m += 1
    ood_rows = [r for _, rows in ood_results for r in rows]
    print(
        f"Stratified split: {n_tr_m} train / {n_va_m} val / {n_te_m} test + {len(OOD_CASES)} OOD molecules ({len(ood_rows)} OOD steps)"
    )

    x_tr_r = np.stack([r[0] for r in tr_rows])
    y_tr_r = np.stack([r[1] for r in tr_rows])
    x_va_r = np.stack([r[0] for r in va_rows])
    y_va_r = np.stack([r[1] for r in va_rows])
    x_te_r = np.stack([r[0] for r in te_rows])
    y_te_r = np.stack([r[1] for r in te_rows])
    x_oo_r = np.stack([r[0] for r in ood_rows])
    y_oo_r = np.stack([r[1] for r in ood_rows])

    aug_rng = np.random.default_rng(7)
    x_aug_tr, y_aug_tr = augment_full_state_space(aug_rng, 7000, ood=False)
    x_aug_va, y_aug_va = augment_full_state_space(aug_rng, 1200, ood=False)
    x_aug_te, y_aug_te = augment_full_state_space(aug_rng, 2000, ood=False)
    x_aug_oo, y_aug_oo = augment_full_state_space(aug_rng, 3000, ood=True)

    x_tr = np.concatenate([x_tr_r, x_tr_r, x_tr_r, x_aug_tr], axis=0)
    y_tr = np.concatenate([y_tr_r, y_tr_r, y_tr_r, y_aug_tr], axis=0)
    x_va = np.concatenate([x_va_r, x_aug_va], axis=0)
    y_va = np.concatenate([y_va_r, y_aug_va], axis=0)
    x_te = np.concatenate([x_te_r, x_aug_te], axis=0)
    y_te = np.concatenate([y_te_r, y_aug_te], axis=0)
    x_oo = np.concatenate([x_oo_r, x_aug_oo], axis=0)
    y_oo = np.concatenate([y_oo_r, y_aug_oo], axis=0)

    best_w = None
    best_score = -1.0
    for rnd in range(1, 4):
        tag = f"R{rnd}"
        w_cur = train_mlp(x_tr, y_tr, x_va, y_va, x_te, y_te, tag=tag)
        w_lp, margins = wsp_refine_lp(
            w_cur, x_tr, y_tr, x_va, y_va, x_te, y_te, x_oo, y_oo, tag=tag
        )
        h_va = np.maximum(
            0.0,
            np.maximum(0.0, x_va @ w_lp["w1"] + w_lp["b1"]) @ w_lp["w2"] + w_lp["b2"],
        )
        va_acc = float(
            np.mean((sigmoid(h_va @ w_lp["w3"] + w_lp["b3"]) > 0.5) == (y_va > 0.5))
        )
        if va_acc >= best_score:
            best_score = va_acc
            best_w = w_lp
        if rnd < 3:
            xw, yw = wsp_mine_weak_spots(x_tr, margins, aug_rng, count=2500)
            x_tr = np.concatenate([x_tr, xw], axis=0)
            y_tr = np.concatenate([y_tr, yw], axis=0)

    assert best_w is not None
    c_block = format_c_arrays(best_w)
    if "--write-c" in sys.argv:
        sc = ROOT / "src/scf.c"
        sct = sc.read_text()
        sct_new = re.sub(
            r"static const float _SCF_W1\[192\].*?static const float _SCF_B3\[4\] = \{[^}]+\};",
            c_block,
            sct,
            flags=re.DOTALL,
        )
        sc.write_text(sct_new)
        print(
            f"Updated {sc} with best WSP-LP float32 weights (Val mean acc={best_score:.4f})."
        )
    else:
        print("\n--- C11 float32 weights ---")
        print(c_block)


if __name__ == "__main__":
    main()
