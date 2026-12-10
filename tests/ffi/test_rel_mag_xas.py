"""In-memory verification of 4-component DCB-SCF, EPR g-tensor/ZFS/hyperfine, and CVS-EOM-CCSD XAS."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft._units import HARTREE_EV
from gdft.x2c import DHF, cvs_eom_ccsd, dcb_scf, epr_gtensor, epr_hyperfine, epr_zfs

pyscf = pytest.importorskip("pyscf")
from pyscf import gto as pyscf_gto
from pyscf import scf as pyscf_scf

HA_TO_EV = HARTREE_EV


def _rot_matrix(theta: float = 0.73, phi: float = 1.19) -> np.ndarray:
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(phi), -np.sin(phi)],
            [0.0, np.sin(phi), np.cos(phi)],
        ]
    )
    return rz @ rx


@pytest.mark.parametrize(
    ("atom", "basis"),
    [
        ("He 0 0 0", "cc-pvdz"),
        ("H 0 0 0; H 0 0 0.74", "sto-3g"),
        ("Li 0 0 0; H 0 0 1.595", "sto-3g"),
        ("H 0 0 0; F 0 0 0.917", "sto-3g"),
    ],
)
def test_dcb_coulomb_gaunt_breit_vs_pyscf(atom: str, basis: str) -> None:
    """Verify 4c Dirac-Coulomb, Gaunt, and Breit energies against PySCF scf.DHF to < 1e-6 Ha."""
    pmol = pyscf_gto.M(atom=atom, basis=basis, verbose=0)
    gmol = gdft.M(atom=atom, basis=basis)

    ref_dc = pyscf_scf.DHF(pmol)
    ref_dc.conv_tol = 1e-11
    e_dc_ref = float(ref_dc.run().e_tot)
    out_dc = DHF(gmol).run()
    assert out_dc.converged
    assert abs(out_dc.e_tot - e_dc_ref) < 1e-6

    ref_g = pyscf_scf.DHF(pmol)
    ref_g.with_gaunt = True
    ref_g.conv_tol = 1e-11
    e_g_ref = float(ref_g.run().e_tot)
    out_g = DHF(gmol, with_gaunt=True).run()
    assert out_g.converged
    assert abs(out_g.e_tot - e_g_ref) < 1e-6

    ref_b = pyscf_scf.DHF(pmol)
    ref_b.with_breit = True
    ref_b.conv_tol = 1e-11
    e_b_ref = float(ref_b.run().e_tot)
    out_b = DHF(gmol, with_breit=True).run()
    assert out_b.converged
    assert abs(out_b.e_tot - e_b_ref) < 1e-6


@pytest.mark.parametrize(
    ("atom", "basis"),
    [
        ("He 0 0 0", "cc-pvdz"),
        ("H 0 0 0; H 0 0 0.74", "sto-3g"),
        ("Li 0 0 0; H 0 0 1.595", "sto-3g"),
    ],
)
def test_dcb_nonrelativistic_limit_matches_rhf(atom: str, basis: str) -> None:
    """Verify 4c-DCB at c = 1e5 converges to non-relativistic RHF within < 1e-7 Ha."""
    pmol = pyscf_gto.M(atom=atom, basis=basis, verbose=0)
    e_rhf = float(pyscf_scf.RHF(pmol).run().e_tot)
    gmol = gdft.M(atom=atom, basis=basis)
    out = dcb_scf(gmol, light_speed=1e5, conv_tol=1e-10)
    assert out["converged"]
    assert abs(out["e_tot"] - e_rhf) < 1e-7


def test_epr_gtensor_oh_rotational_invariance() -> None:
    """Verify relativistic EPR g-tensor principal values on OH doublet are rotationally invariant (< 1e-10)."""
    rmat = _rot_matrix()
    oh1 = gdft.M(
        atom=[("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97))], basis="def2-svp", spin=1
    )
    oh2 = gdft.M(
        atom=[
            ("O", tuple(rmat @ np.array([0.0, 0.0, 0.0]))),
            ("H", tuple(rmat @ np.array([0.0, 0.0, 0.97]))),
        ],
        basis="def2-svp",
        spin=1,
    )
    g1 = epr_gtensor(oh1)
    g2 = epr_gtensor(oh2)
    assert np.all(np.isfinite(g1["g_princ"]))
    assert np.max(np.abs(g1["g_princ"] - g2["g_princ"])) < 1e-10
    assert abs(g1["dg_iso_ppm"] - g2["dg_iso_ppm"]) < 1e-6
    assert g1["g_princ"][0] > 1.99 and g1["g_princ"][2] < 2.10


def test_epr_zfs_o2_triplet_rotational_invariance() -> None:
    """Verify Pederson-Khanna and coupled-perturbed Neese ZFS D-tensors on O2 triplet are axial and rotationally invariant."""
    rmat = _rot_matrix()
    o2_1 = gdft.M(
        atom=[("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.208))],
        basis="def2-svp",
        spin=2,
    )
    o2_2 = gdft.M(
        atom=[
            ("O", tuple(rmat @ np.array([0.0, 0.0, 0.0]))),
            ("O", tuple(rmat @ np.array([0.0, 0.0, 1.208]))),
        ],
        basis="def2-svp",
        spin=2,
    )
    for use_cp in (False, True):
        z1 = epr_zfs(o2_1, use_cp_neese=use_cp)
        z2 = epr_zfs(o2_2, use_cp_neese=use_cp)
        assert abs(np.trace(z1["d_tot"])) < 1e-10
        assert abs(z1["E_cm"]) < 1e-8
        assert abs(z1["D_cm"]) > 0.1
        assert np.max(np.abs(z1["d_princ"] - z2["d_princ"])) < 1e-10


def test_epr_hyperfine_oh_iso_dip() -> None:
    """Verify Fermi-contact A_iso and traceless spin-dipole A_dip hyperfine tensors on OH/def2-svp."""
    rmat = _rot_matrix()
    oh1 = gdft.M(
        atom=[("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97))], basis="def2-svp", spin=1
    )
    oh2 = gdft.M(
        atom=[
            ("O", tuple(rmat @ np.array([0.0, 0.0, 0.0]))),
            ("H", tuple(rmat @ np.array([0.0, 0.0, 0.97]))),
        ],
        basis="def2-svp",
        spin=1,
    )
    h1 = epr_hyperfine(oh1)
    h2 = epr_hyperfine(oh2)
    assert np.max(np.abs(h1["a_iso_mhz"] - h2["a_iso_mhz"])) < 1e-8
    assert np.max(np.abs(h1["a_princ_mhz"] - h2["a_princ_mhz"])) < 1e-10
    for ia in range(2):
        assert abs(np.trace(h1["a_dip_mhz"][ia])) < 1e-10
        assert np.allclose(h1["a_dip_mhz"][ia], h1["a_dip_mhz"][ia].T, atol=1e-10)
    # Physical sign and magnitude checks for OH radical (17O g_N < 0, 1H g_N > 0).
    assert h1["a_iso_mhz"][0] < -1000.0
    assert h1["a_iso_mhz"][1] < -200.0


def test_cvs_eom_ccsd_k_edge_xas() -> None:
    """Verify CVS-EOM-CCSD O 1s K-edge on H2O and C 1s K-edge on CH4 (symmetry + energy window)."""
    h2o = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
    exc_h2o, osc_h2o = cvs_eom_ccsd(h2o, cvs_ncore=1, nroots=4)
    ev_h2o = exc_h2o * HA_TO_EV
    assert 535.0 < ev_h2o[0] < 545.0
    assert 535.0 < ev_h2o[1] < 545.0
    assert np.all(np.diff(ev_h2o) >= -1e-6)
    assert osc_h2o[0] > 1e-3 and osc_h2o[1] > 1e-3

    ch4 = gdft.M(
        atom="C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
        basis="def2-svp",
    )
    exc_ch4, osc_ch4 = cvs_eom_ccsd(ch4, cvs_ncore=1, nroots=4)
    ev_ch4 = exc_ch4 * HA_TO_EV
    assert 285.0 < ev_ch4[0] < 296.0
    # Td symmetry: lowest C 1s -> a1* is dipole-forbidden (f ~ 0), next three t2* are triply degenerate.
    assert osc_ch4[0] < 1e-6
    assert abs(ev_ch4[1] - ev_ch4[2]) < 1e-4 and abs(ev_ch4[2] - ev_ch4[3]) < 1e-4
    assert osc_ch4[1] > 1e-2
