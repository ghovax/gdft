"""Molecule suites, g16 SCF trace runner, stratified split, and synthetic OOD augmentation."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import numpy as np

from .features import label_state, make_feat

ROOT = Path(__file__).resolve().parents[2]

TRACE_RE = re.compile(
    r"it=(\d+)\s+e=([-\d.]+)\s+err=([\deE.+-]+)\s+qc=\d+\s+dmix=\d+\s+alpha=[-\d.]+\s+"
    r"cap=\d+\s+sosc=\d+\s+veto=\d+\s+dead=\d+\s+damp=\d+\s+lam=[-\d.]+\s+"
    r"shift=[-\d.]+\s+sig=[-\deE.+-]+\s+gap=([-\deE.+-]+)\s+dim=(\d+)\s+tr=[-\d.]+\s+crs=(\d+)"
)

EXTRA_MOLS: dict[str, tuple[str, int, int, str]] = {
    "benzene": (
        (
            "C 0.000 1.396 0.000\nC 1.209 0.698 0.000\nC 1.209 -0.698 0.000\n"
            "C 0.000 -1.396 0.000\nC -1.209 -0.698 0.000\nC -1.209 0.698 0.000\n"
            "H 0.000 2.479 0.000\nH 2.147 1.240 0.000\nH 2.147 -1.240 0.000\n"
            "H 0.000 -2.479 0.000\nH -2.147 -1.240 0.000\nH -2.147 0.698 0.000"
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


def load_scf_pyscf(root: Path = ROOT) -> ModuleType:
    """Locate and load scf_pyscf.py from tests/ or tests/oracle/ cleanly."""
    candidates = (
        root / "tests" / "drv" / "scf" / "test_scf_pyscf.py",
        root / "tests" / "oracle" / "scf_pyscf.py",
        root / "tests" / "scf_pyscf.py",
    )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("scf_pyscf", path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"scf_pyscf.py not found in any expected path: {checked}")


def run_one_case(
    binary: Path,
    item: tuple[str, str, str],
    mols: dict[str, tuple[str, int, int, str]],
) -> tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]:
    """Run one g16 SCF trace case and extract (feature, label) rows."""
    name, func, extra = item
    atoms, charge, spin, basis = mols[name]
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
            gap, dim, crs = float(m.group(4)), int(m.group(5)), int(m.group(6))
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
                        it, err, prev_err, de, excess, gap, is_uhf, dim, ups, crs
                    ),
                    label_state(it, err, prev_err, de, excess, gap, is_uhf, ups, crs),
                )
            )
            if not crs:
                e_last = e_tot
            prev_err = err
    return (int(is_uhf), int(bool(extra))), rows


def collect_traces(
    binary: Path,
    root: Path = ROOT,
    max_workers: int = 8,
) -> tuple[
    list[tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]],
    list[tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]],
]:
    """Run all standard + OOD g16 trace suites in parallel."""
    sp = load_scf_pyscf(root)
    mols = {**sp.MOLECULES, **EXTRA_MOLS, **OOD_MOLS}
    all_items: list[tuple[str, str, str]] = [
        (n, f, "") for (n, f) in sp.CASES if (n, f) not in sp.EXPECT_UNCONV
    ] + EXTRA_CASES
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(lambda it: run_one_case(binary, it, mols), all_items))
        ood_results = list(ex.map(lambda it: run_one_case(binary, it, mols), OOD_CASES))
    return results, ood_results


def stratified_split(
    results: list[tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]],
    ood_results: list[tuple[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]]],
    seed: int = 123,
) -> dict[str, np.ndarray | tuple[int, int, int, int]]:
    """Molecule-stratified 70/15/15 split plus held-out OOD trajectories."""
    buckets: dict[tuple[int, int], list[list[tuple[np.ndarray, np.ndarray]]]] = {}
    for key, rows in results:
        if rows:
            buckets.setdefault(key, []).append(rows)
    rng = np.random.default_rng(seed)
    tr_rows: list[tuple[np.ndarray, np.ndarray]] = []
    va_rows: list[tuple[np.ndarray, np.ndarray]] = []
    te_rows: list[tuple[np.ndarray, np.ndarray]] = []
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

    def _stack(
        rows: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not rows:
            return (
                np.zeros((0, 12), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
            )
        return (
            np.stack([r[0] for r in rows]).astype(np.float32),
            np.stack([r[1] for r in rows]).astype(np.float32),
        )

    x_tr, y_tr = _stack(tr_rows)
    x_va, y_va = _stack(va_rows)
    x_te, y_te = _stack(te_rows)
    x_oo, y_oo = _stack(ood_rows)
    return {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
        "x_te": x_te,
        "y_te": y_te,
        "x_oo": x_oo,
        "y_oo": y_oo,
        "counts": (n_tr_m, n_va_m, n_te_m, len(ood_rows)),
    }


def augment_full_state_space(
    rng: np.random.Generator, count: int, ood: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified space-filling coverage over SCF state space (and extreme OOD regimes)."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k in range(count):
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
        is_uhf = float(rng.random() < 0.40)
        dim = int(rng.integers(1, 9))
        ups = int(rng.integers(0, 5))
        crs = int(rng.random() < 0.15)
        xs.append(make_feat(it, err, prev, de, excess, gap, is_uhf, dim, ups, crs))
        ys.append(label_state(it, err, prev, de, excess, gap, is_uhf, ups, crs))
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)
