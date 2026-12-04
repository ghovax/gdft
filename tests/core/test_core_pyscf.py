"""Core 1e/2e/DF, RHF, d/f shells, ions/diffuse, ECP, and X2C PySCF oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_COMMON = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM, assert_sp_matches_pyscf

CORE_RHF_CASES = [
    ("h2_rhf_sto3g", "#p hf/sto-3g", "h2", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("lih_rhf_sto3g", "#p hf/sto-3g", "lih", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("h2o_rhf_sto3g", "#p hf/sto-3g", "h2o", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("h2o_rhf_631g", "#p hf/6-31g", "h2o", "6-31g", "hf", 0, 1, 1e-4, None, False),
    (
        "h2o_rhf_def2svp",
        "#p hf/def2svp",
        "h2o",
        "def2-svp",
        "hf",
        0,
        1,
        5e-4,
        None,
        False,
    ),
    (
        "hf_rhf_ccpvtz_df",
        "#p hf/cc-pvtz",
        "hf",
        "cc-pvtz",
        "hf",
        0,
        1,
        1e-3,
        None,
        False,
    ),
    ("nh3_rhf_sto3g", "#p hf/sto-3g", "nh3", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("ch4_rhf_sto3g", "#p hf/sto-3g", "ch4", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("co_rhf_sto3g", "#p hf/sto-3g", "co", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("n2_rhf_sto3g", "#p hf/sto-3g", "n2", "sto-3g", "hf", 0, 1, 1e-4, None, False),
    ("nacl_rhf_sto3g", "#p hf/sto-3g", "nacl", "sto-3g", "hf", 0, 1, 2e-4, None, False),
    (
        "sch_rhf_sto3g_3d",
        "#p hf/sto-3g",
        "sch",
        "sto-3g",
        "hf",
        0,
        1,
        1e-3,
        None,
        False,
    ),
    (
        "oh_anion_augpvdz",
        "#p hf/aug-cc-pvdz",
        "oh",
        "aug-cc-pvdz",
        "hf",
        -1,
        1,
        1e-3,
        None,
        False,
    ),
    (
        "f_anion_631pgs",
        "#p hf/6-31+g(d)",
        "f_atom",
        "6-31+g*",
        "hf",
        -1,
        1,
        1e-3,
        None,
        False,
    ),
    ("nh4_cation_631g", "#p hf/6-31g", "nh4", "6-31g", "hf", 1, 1, 1e-4, None, False),
    (
        "hcl_ecp_lanl2dz",
        "#p hf/lanl2dz",
        "hcl",
        "lanl2dz",
        "hf",
        0,
        1,
        2e-3,
        "lanl2dz",
        False,
    ),
    (
        "hcl_x2c_sto3g",
        "#p hf/sto-3g int=x2c",
        "hcl",
        "sto-3g",
        "hf",
        0,
        1,
        5e-3,
        None,
        True,
    ),
]


@pytest.mark.parametrize(
    (
        "name",
        "route",
        "geom_key",
        "basis",
        "method",
        "charge",
        "mult",
        "tol",
        "ecp",
        "x2c",
    ),
    CORE_RHF_CASES,
    ids=[c[0] for c in CORE_RHF_CASES],
)
def test_core_rhf_ecp_x2c(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    charge: int,
    mult: int,
    tol: float,
    ecp: str | None,
    x2c: bool,
) -> None:
    assert_sp_matches_pyscf(
        g16_bin,
        route,
        GEOM[geom_key],
        basis,
        method,
        charge,
        mult,
        tol=tol,
        ecp=ecp,
        x2c=x2c,
    )


@pytest.mark.slow
def test_anthracene_rhf_ccpvdz(g16_bin: str) -> None:
    assert_sp_matches_pyscf(
        g16_bin,
        "#p hf/cc-pvdz",
        GEOM["anthracene"],
        "cc-pvdz",
        "hf",
        tol=1e-4,
        timeout=180,
    )
