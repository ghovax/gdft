"""DFT XC (LDA/PBE/PBE0/B3LYP/TPSS/UKS), RSH (CAM-B3LYP/wB97X-D), and D3BJ PySCF oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_COMMON = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM, assert_sp_matches_pyscf, parse_scf, run_g16

XC_FAST_CASES = [
    ("h2o_svwn_631g", "#p svwn/6-31g", "h2o", "6-31g", "svwn", 0, 1, 1e-3),
    ("h2o_pbe_631g", "#p pbepbe/6-31g", "h2o", "6-31g", "pbe", 0, 1, 1e-3),
    ("h2o_pbe_def2tzvp_f", "#p pbepbe/def2tzvp", "h2o", "def2-tzvp", "pbe", 0, 1, 2e-3),
    ("h2o_pbe0_631g", "#p pbe1pbe/6-31g", "h2o", "6-31g", "pbe0", 0, 1, 1e-3),
    ("h2o_b3lyp_631g", "#p b3lyp/6-31g", "h2o", "6-31g", "b3lyp", 0, 1, 1e-3),
    ("h2o_tpss_631g", "#p tpss/6-31g", "h2o", "6-31g", "tpss", 0, 1, 2e-3),
    ("oh_upbe_631g", "#p upbepbe/6-31g", "oh", "6-31g", "upbe", 0, 2, 1e-3),
    ("oh_upbe0_631g", "#p upbe1pbe/6-31g", "oh", "6-31g", "upbe0", 0, 2, 1e-3),
    ("oh_ub3lyp_631g", "#p ub3lyp/6-31g", "oh", "6-31g", "ub3lyp", 0, 2, 1e-3),
    (
        "h2o_camb3lyp_631g",
        "#p cam-b3lyp/6-31g",
        "h2o",
        "6-31g",
        "cam-b3lyp",
        0,
        1,
        2e-3,
    ),
    ("hf_wb97xd_631g", "#p wb97xd/6-31g", "hf", "6-31g", "wb97xd", 0, 1, 2e-3),
]

ANTHRACENE_XC_CASES = [
    ("anthracene_pbe_ccpvdz", "#p pbepbe/cc-pvdz", "pbe", 0, 1, 3e-3),
    ("anthracene_b3lyp_ccpvdz", "#p b3lyp/cc-pvdz", "b3lyp", 0, 1, 3e-3),
    ("anthracene_cat_ub3lyp_ccpvdz", "#p ub3lyp/cc-pvdz", "ub3lyp", 1, 2, 3e-3),
    ("anthracene_tpss_ccpvdz", "#p tpss/cc-pvdz", "tpss", 0, 1, 5e-3),
    ("anthracene_camb3lyp_ccpvdz", "#p cam-b3lyp/cc-pvdz", "cam-b3lyp", 0, 1, 5e-3),
    ("anthracene_wb97xd_ccpvdz", "#p wb97xd/cc-pvdz", "wb97xd", 0, 1, 5e-3),
]


@pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "method", "charge", "mult", "tol"),
    XC_FAST_CASES,
    ids=[c[0] for c in XC_FAST_CASES],
)
def test_xc_and_rsh(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    charge: int,
    mult: int,
    tol: float,
) -> None:
    assert_sp_matches_pyscf(
        g16_bin, route, GEOM[geom_key], basis, method, charge, mult, tol=tol
    )


def test_h2o_dimer_d3bj(g16_bin: str) -> None:
    rc0, log0 = run_g16(g16_bin, "#p pbepbe/sto-3g", GEOM["h2o_dimer"])
    rc1, log1 = run_g16(
        g16_bin, "#p pbepbe/sto-3g empiricaldispersion=gd3bj", GEOM["h2o_dimer"]
    )
    assert rc0 == 0 and rc1 == 0
    e0, e1 = parse_scf(log0), parse_scf(log1)
    assert e0 is not None and e1 is not None
    de = e1 - e0
    assert -0.02 < de < -1e-4, f"D3BJ shift dE={de:.6f} Ha outside (-0.02, -1e-4)"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "route", "method", "charge", "mult", "tol"),
    ANTHRACENE_XC_CASES,
    ids=[c[0] for c in ANTHRACENE_XC_CASES],
)
def test_anthracene_xc_ccpvdz(
    g16_bin: str, name: str, route: str, method: str, charge: int, mult: int, tol: float
) -> None:
    assert_sp_matches_pyscf(
        g16_bin,
        route,
        GEOM["anthracene"],
        "cc-pvdz",
        method,
        charge,
        mult,
        tol=tol,
        timeout=180,
    )
