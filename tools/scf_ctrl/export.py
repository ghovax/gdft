"""Float32 C weight formatting, count==1 patching of src/scf/scf_ctrl.c, and ctypes parity check."""

from __future__ import annotations

import ctypes
import re
from pathlib import Path

import numpy as np

from .data import augment_full_state_space
from .features import FEAT_DIM, HIDDEN_DIM, OUT_DIM
from .model import forward_f32, logits_f32

ROOT = Path(__file__).resolve().parents[2]

WEIGHT_SPECS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("mu", "_SCF_MU", (FEAT_DIM,)),
    ("inv_sd", "_SCF_INV_SD", (FEAT_DIM,)),
    ("w1", "_SCF_W1", (FEAT_DIM, HIDDEN_DIM)),
    ("b1", "_SCF_B1", (HIDDEN_DIM,)),
    ("w2", "_SCF_W2", (HIDDEN_DIM, HIDDEN_DIM)),
    ("b2", "_SCF_B2", (HIDDEN_DIM,)),
    ("w3", "_SCF_W3", (HIDDEN_DIM, OUT_DIM)),
    ("b3", "_SCF_B3", (OUT_DIM,)),
)


def _fmt_f32(val: float) -> str:
    """Format a float32 scalar with round-trip exact %.9g and valid C float literal syntax."""
    s = f"{float(np.float32(val)):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def format_c_array(c_name: str, arr: np.ndarray) -> str:
    """Format a single static const float C array declaration."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    vals = ", ".join(_fmt_f32(float(v)) for v in flat)
    return f"static const float {c_name}[{flat.size}] = {{ {vals} }};"


def format_c_arrays(weights: dict[str, np.ndarray]) -> str:
    """Format all float32 Pre-LN Residual MLP weight arrays for src/scf/scf_ctrl.c."""
    lines: list[str] = []
    for key, c_name, shape in WEIGHT_SPECS:
        arr = np.asarray(weights[key], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(f"{key} shape {arr.shape} != expected {shape}")
        lines.append(format_c_array(c_name, arr))
    return "\n".join(lines)


def parse_c_arrays(c_path: Path) -> dict[str, np.ndarray]:
    """Parse _SCF_{MU,INV_SD,W1,B1,W2,B2,W3,B3} float32 arrays from src/scf/scf_ctrl.c."""
    text = c_path.read_text()
    weights: dict[str, np.ndarray] = {}
    for key, c_name, shape in WEIGHT_SPECS:
        size = int(np.prod(shape))
        pat = rf"static const float {c_name}\[{size}\]\s*=\s*\{{([^}}]+)\}};"
        matches = re.findall(pat, text, flags=re.DOTALL)
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly 1 match for {c_name}[{size}] in {c_path}, found {len(matches)}"
            )
        vals = [
            np.float32(float(tok.strip().rstrip("fF")))
            for tok in matches[0].split(",")
            if tok.strip()
        ]
        if len(vals) != size:
            raise ValueError(
                f"Parsed {len(vals)} values for {c_name}[{size}] in {c_path}"
            )
        weights[key] = np.array(vals, dtype=np.float32).reshape(shape)
    return weights


def patch_c_weights(c_path: Path, weights: dict[str, np.ndarray]) -> None:
    """Atomically patch every weight array in src/scf/scf_ctrl.c, asserting count == 1 per array."""
    text = c_path.read_text()
    for key, c_name, shape in WEIGHT_SPECS:
        arr = np.asarray(weights[key], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(f"{key} shape {arr.shape} != expected {shape}")
        size = int(np.prod(shape))
        pat = rf"static const float {c_name}\[{size}\]\s*=\s*\{{[^}}]+\}};"
        repl = format_c_array(c_name, arr)
        text, count = re.subn(pat, repl, text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(
                f"Expected count == 1 when patching {c_name}[{size}] in {c_path}, got {count}"
            )
    c_path.write_text(text)


def find_libgdft(build_dir: Path | None = None) -> Path:
    """Locate the compiled shared libgdft library in build/."""
    bdir = build_dir if build_dir is not None else ROOT / "build"
    for name in (
        "libgdft.dylib",
        "libgdft.so",
        "libgdft.dll",
        "libgdft_g16.dylib",
        "libgdft_g16.so",
    ):
        cand = bdir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No compiled shared libgdft library found in {bdir} "
        "(expected libgdft.dylib or libgdft.so)"
    )


def _build_parity_inputs(
    weights: dict[str, np.ndarray], seed: int, n_random: int
) -> dict[str, np.ndarray]:
    """Generate random, activation/LN-boundary, and |s|>20 saturation float32 test matrices."""
    rng = np.random.default_rng(seed)
    x_rand, _ = augment_full_state_space(rng, n_random, ood=True)

    # Boundary states: zeros, unit vectors, and near-zero perturbations around mu.
    mu = np.asarray(weights["mu"], dtype=np.float32)
    b_rows: list[np.ndarray] = [
        np.zeros(FEAT_DIM, dtype=np.float32),
        mu.copy(),
        np.full(FEAT_DIM, 1.0, dtype=np.float32),
        np.full(FEAT_DIM, -1.0, dtype=np.float32),
    ]
    for k in range(FEAT_DIM):
        for eps in (-1e-5, 0.0, 1e-5):
            v = mu.copy()
            v[k] = np.float32(v[k] + eps)
            b_rows.append(v)
    x_bound = np.stack(b_rows).astype(np.float32)

    # Extreme saturation states exercising both s > 20 and s < -20.
    w1 = np.asarray(weights["w1"], dtype=np.float32)
    inv_sd = np.asarray(weights["inv_sd"], dtype=np.float32)
    sat_rows: list[np.ndarray] = []
    for scale in (25.0, 60.0, 150.0, 400.0):
        for sign in (-1.0, 1.0):
            sat_rows.append(
                (sign * scale * np.ones(FEAT_DIM, dtype=np.float32)).astype(np.float32)
            )
            sat_rows.append(
                (sign * scale * rng.standard_normal(FEAT_DIM)).astype(np.float32)
            )
    for j in range(HIDDEN_DIM):
        d = w1[:, j]
        nrm = float(np.linalg.norm(d))
        if nrm > 1e-8:
            unit = (d / np.float32(nrm)) / np.maximum(inv_sd, np.float32(1e-3))
            sat_rows.append((mu + np.float32(80.0) * unit).astype(np.float32))
            sat_rows.append((mu - np.float32(80.0) * unit).astype(np.float32))
    x_sat = np.stack(sat_rows).astype(np.float32)
    return {
        "random": x_rand.astype(np.float32),
        "boundary": x_bound,
        "saturation": x_sat,
    }


def verify_c_parity(
    weights: dict[str, np.ndarray],
    build_dir: Path | None = None,
    *,
    tol: float = 1e-6,
    seed: int = 2025,
    n_random: int = 256,
) -> dict[str, dict[str, float | int]]:
    """Verify gdft_scf_ctrl_f in libgdft matches Python forward_f32 within tol."""
    lib_path = find_libgdft(build_dir)
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.gdft_scf_ctrl_f
    fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    fn.restype = None

    suites = _build_parity_inputs(weights, seed=seed, n_random=n_random)
    sat_logits = logits_f32(suites["saturation"], weights)
    if not (bool(np.any(sat_logits > 20.0)) and bool(np.any(sat_logits < -20.0))):
        raise AssertionError(
            "Saturation suite did not exercise both >20 and <-20 logits"
        )
    report: dict[str, dict[str, float | int]] = {}
    overall_max = 0.0
    out_buf = (ctypes.c_float * OUT_DIM)()

    for name, x_mat in suites.items():
        py_out = forward_f32(x_mat, weights)
        c_out = np.empty_like(py_out, dtype=np.float32)
        for i in range(len(x_mat)):
            in_buf = (ctypes.c_float * FEAT_DIM)(*x_mat[i].tolist())
            fn(in_buf, out_buf)
            for j in range(OUT_DIM):
                c_out[i, j] = np.float32(out_buf[j])
        max_err = float(np.max(np.abs(py_out - c_out)))
        overall_max = max(overall_max, max_err)
        report[name] = {"n": len(x_mat), "max_abs_err": max_err}

    report["overall"] = {
        "n": int(sum(int(v["n"]) for k, v in report.items() if k != "overall")),
        "max_abs_err": overall_max,
    }
    if overall_max >= tol:
        raise AssertionError(
            f"C-vs-Python parity failed: max_abs_err={overall_max:.3e} >= tol={tol:.1e} "
            f"(details={report})"
        )
    return report
