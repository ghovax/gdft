"""Geometry optimization (Opt/TS/IRC) oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM, parse_scf, run_g16


def test_h2o_opt_hf_sto3g(g16_bin: str) -> None:
    rc, log = run_g16(g16_bin, "#p opt hf/sto-3g", GEOM["h2o_dist"])
    e_g = parse_scf(log)
    assert rc == 0 and "Optimization completed" in log and e_g is not None
    assert abs(e_g - (-74.9659)) < 5e-4, f"E_opt={e_g:.6f} vs -74.965900"


def test_h2_xl_bomd_hf_631gs(g16_bin: str) -> None:
    rc, log = run_g16(
        g16_bin, "#p hf/6-31g* bomd=(maxpoints=5,stepsize=2000)", "H 0 0 0\nH 0 0 0.78"
    )
    assert rc == 0 and "Normal termination" in log
