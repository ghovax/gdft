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


def test_x2c_nonrelativistic_c_inf_limit() -> None:
    """X2C and DKH2 1e core Hamiltonians converge to non-relativistic T+V as c -> inf."""
    import gdft
    import numpy as np
    from gdft import x2c as gx2c

    gm = gdft.M(atom="H 0 0 0; Br 0 0 1.414", basis="def2-svp")
    h_nr = gm.intor("int1e_kin") + gm.intor("int1e_nuc")
    h_x2c_inf = gx2c.get_hcore(gm, method="x2c", light_speed=1e6)
    h_dkh_inf = gx2c.get_hcore(gm, method="dkh2", light_speed=1e6)
    assert float(np.max(np.abs(h_x2c_inf - h_nr))) < 1e-6
    assert float(np.max(np.abs(h_dkh_inf - h_nr))) < 1e-6


def test_x2c_dkh2_heavy_hbr_vs_pyscf() -> None:
    """Scalar-relativistic sfx2c1e on heavy HBr (def2-svp) and HF (def2-tzvp) matches PySCF."""
    import gdft
    from gdft import scf as gscf
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    for geom, basis in [
        ("H 0 0 0; Br 0 0 1.414", "def2-svp"),
        ("H 0 0 0; F 0 0 0.917", "def2-tzvp"),
    ]:
        pm = pgto.M(atom=geom, basis=basis, verbose=0)
        gm = gdft.M(atom=geom, basis=basis)
        mp = pscf.RHF(pm).density_fit().sfx2c1e().run()
        mg = gscf.RHF(gm).x2c().run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 5e-4


def test_ecp_lanl2dz_hi_i2_vs_pyscf() -> None:
    """ECP (lanl2dz) on HI and I2 RHF energy and analytic gradient match PySCF."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    for geom in ["H 0 0 0; I 0 0 1.609", "I 0 0 0; I 0 0 2.666"]:
        pm = pgto.M(atom=geom, basis="lanl2dz", ecp="lanl2dz", verbose=0)
        gm = gdft.M(atom=geom, basis="lanl2dz", ecp="lanl2dz")
        mp = pscf.RHF(pm).run()
        mg = gscf.RHF(gm).run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 5e-4
        gp = mp.nuc_grad_method().kernel()
        gg = mg.nuc_grad_method().kernel()
        assert float(np.max(np.abs(gg - gp))) < 5e-4


def test_x2c_1e_grad_hess_fd_pyscf() -> None:
    """X2C-1e energy, analytic gradient, and analytic Hessian on HBr match central FD and PySCF sfx2c1e."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    r0 = 1.414
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    geom = f"H 0 0 0; Br 0 0 {r0}"

    pm = pgto.M(atom=geom, basis="def2-svp", verbose=0)
    mp = pscf.RHF(pm).density_fit().sfx2c1e().run()
    gm = gdft.M(atom=geom, basis="def2-svp")
    mg = gscf.RHF(gm).x2c().run()
    assert mg.converged
    assert abs(float(mg.e_tot) - float(mp.e_tot)) < 5e-4

    g_an = np.asarray(mg.nuc_grad_method().kernel(), dtype=float)
    ep = float(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; Br 0 0 {r0 + h}", basis="def2-svp"))
        .x2c()
        .run()
        .e_tot
    )
    em = float(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; Br 0 0 {r0 - h}", basis="def2-svp"))
        .x2c()
        .run()
        .e_tot
    )
    g_fd = (ep - em) / (2.0 * h * bohr_per_ang)
    assert abs(float(g_an[1, 2]) - g_fd) < 5e-4

    h_an = np.asarray(mg.Hessian().kernel(), dtype=float)
    assert float(np.max(np.abs(h_an - h_an.transpose(1, 0, 3, 2)))) < 1e-7
    gp = np.asarray(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; Br 0 0 {r0 + h}", basis="def2-svp"))
        .x2c()
        .run()
        .nuc_grad_method()
        .kernel(),
        dtype=float,
    )
    gm_grad = np.asarray(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; Br 0 0 {r0 - h}", basis="def2-svp"))
        .x2c()
        .run()
        .nuc_grad_method()
        .kernel(),
        dtype=float,
    )
    h_fd_zz = float(gp[1, 2] - gm_grad[1, 2]) / (2.0 * h * bohr_per_ang)
    assert abs(float(h_an[1, 1, 2, 2]) - h_fd_zz) < 2e-3


def test_pexsi_bcsr_small_gap_scf_parity_pyscf(monkeypatch) -> None:
    """GDFT_PEXSI=1 BCSR Fermi-Dirac SCF on near-zero-gap square H4/aug-cc-pVTZ (nao >= 64) matches default SCF."""
    import gdft
    from gdft import dft as gdft_dft

    # Square H4 (r = 1.8 A) in aug-cc-pVTZ has nao = 92 >= 64 and near-zero HOMO-LUMO gap
    h4 = "H 0.0 0.0 0.0; H 1.8 0.0 0.0; H 1.8 1.8 0.0; H 0.0 1.8 0.0"
    gm = gdft.M(atom=h4, basis="aug-cc-pvtz")

    monkeypatch.delenv("GDFT_PEXSI", raising=False)
    mf_def = gdft_dft.RKS(gm, xc="pbe").run()

    monkeypatch.setenv("GDFT_PEXSI", "1")
    mf_px = gdft_dft.RKS(gm, xc="pbe").run()

    assert mf_px.converged
    assert abs(float(mf_px.e_tot) - float(mf_def.e_tot)) < 1e-4, (
        f"PEXSI={mf_px.e_tot:.6f} vs default={mf_def.e_tot:.6f}"
    )
