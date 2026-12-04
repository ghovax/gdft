"""Periodic boundary condition (PBC) PySCF oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

_COMMON = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import assert_pbc_matches_pyscf


def test_h2_1d_pbc_hf(g16_bin: str) -> None:
    assert_pbc_matches_pyscf(
        g16_bin,
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nTV 0.0 0.0 2.0",
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 2.0]],
        tol=5e-2,
    )
