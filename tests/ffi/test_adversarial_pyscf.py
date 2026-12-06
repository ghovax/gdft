"""Adversarial PySCF-oracle regression suite across SCF, ghosts/Counterpoise, open-shell, RSH/meta-GGA, and TD-DFT."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import cc as gcc
from gdft import dft as gdft_dft
from gdft import mp as gmp
from gdft import scf as gscf
from gdft import tdscf as gtdscf

pyscf = pytest.importorskip("pyscf")
from pyscf import cc as pcc
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import mp as pmp
from pyscf import scf as pscf
from pyscf import tdscf as ptdscf


def _pmol(atom: str, basis: str, charge: int = 0, spin: int = 0) -> pgto.Mole:
    return pgto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)


@pytest.mark.parametrize(
    "xc_g,xc_p", [("b3lyp", "b3lypg"), ("pbe0", "pbe0"), ("blyp", "blyp")]
)
def test_ghost_atom_order_and_bsse_dft_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Ghost-first vs ghost-last SAD/SAP initial guess and DFT BSSE must match PySCF."""
    dimer = "N 0 0 -2.0; N 0 0 -0.9; N 0 0 0.9; N 0 0 2.0"
    ghost_last = "N 0 0 -2.0; N 0 0 -0.9; ghost:N 0 0 0.9; ghost:N 0 0 2.0"
    ghost_first = "ghost:N 0 0 -2.0; ghost:N 0 0 -0.9; N 0 0 0.9; N 0 0 2.0"
    mono = "N 0 0 -2.0; N 0 0 -0.9"

    def _run_gdft(atom: str) -> float:
        return float(
            gdft_dft.RKS(gdft.M(atom=atom, basis="def2-svp"), xc=xc_g).kernel()
        )

    def _run_pyscf(atom: str) -> float:
        mf = pdft.RKS(_pmol(atom, "def2-svp")).density_fit()
        mf.xc = xc_p
        mf.grids.level = 4
        return float(mf.kernel())

    e_gl = _run_gdft(ghost_last)
    e_gf = _run_gdft(ghost_first)
    assert abs(e_gl - e_gf) < 1e-8

    bsse_g = 2.0 * (_run_gdft(mono) - e_gl)
    bsse_p = 2.0 * (_run_pyscf(mono) - _run_pyscf(ghost_last))
    assert abs(bsse_g - bsse_p) < 1e-4
    assert abs(_run_gdft(dimer) - _run_pyscf(dimer)) < 1e-4


def test_ghost_atom_rhf_grad_vs_pyscf() -> None:
    """Analytic RHF gradient on a symmetric dimer with ghost fragment matches PySCF (no SOAO corruption)."""
    atom = "N 0 0 -2.0; N 0 0 -0.9; ghost:N 0 0 0.9; ghost:N 0 0 2.0"
    mf_p = pscf.RHF(_pmol(atom, "def2-svp")).density_fit().run()
    gp = mf_p.nuc_grad_method().kernel()
    mf_g = gscf.RHF(gdft.M(atom=atom, basis="def2-svp")).run()
    gg = mf_g.nuc_grad_method().kernel()
    assert abs(mf_g.e_tot - mf_p.e_tot) < 1e-6
    assert float(np.max(np.abs(gg - gp))) < 1e-5


@pytest.mark.parametrize(
    "atom,charge,spin",
    [
        ("O 0 0 0; H 0 0 0.97", 0, 1),
        ("O 0 0 0; O 0 0 1.208", 0, 2),
        ("O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", 1, 1),
    ],
)
def test_open_shell_uhf_uks_rohf_vs_pyscf(atom: str, charge: int, spin: int) -> None:
    """Open-shell UHF/UB3LYP energy, analytic gradient, analytic Hessian, and ROHF energy match PySCF."""
    pm = _pmol(atom, "def2-svp", charge=charge, spin=spin)
    gm = gdft.M(atom=atom, basis="def2-svp", charge=charge, spin=spin)

    mp_u = pscf.UHF(pm).density_fit().run()
    mg_u = gscf.UHF(gm).run()
    assert abs(mg_u.e_tot - mp_u.e_tot) < 1e-6
    assert (
        float(
            np.max(
                np.abs(
                    mg_u.nuc_grad_method().kernel() - mp_u.nuc_grad_method().kernel()
                )
            )
        )
        < 1e-5
    )
    assert (
        float(np.max(np.abs(mg_u.Hessian().kernel() - mp_u.Hessian().kernel()))) < 1e-4
    )

    mp_k = pdft.UKS(pm).density_fit()
    mp_k.xc = "b3lypg"
    mp_k.grids.level = 4
    mp_k.kernel()
    mg_k = gdft_dft.UKS(gm, xc="b3lyp").run()
    assert abs(mg_k.e_tot - mp_k.e_tot) < 1e-4
    assert (
        float(
            np.max(
                np.abs(
                    mg_k.nuc_grad_method().kernel() - mp_k.nuc_grad_method().kernel()
                )
            )
        )
        < 2e-4
    )
    assert (
        float(np.max(np.abs(mg_k.Hessian().kernel() - mp_k.Hessian().kernel()))) < 1e-3
    )

    mp_r = pscf.ROHF(pm).density_fit().run()
    mg_r = gscf.ROHF(gm).run()
    assert abs(mg_r.e_tot - mp_r.e_tot) < 1e-6


@pytest.mark.parametrize(
    "xc_g,xc_p",
    [
        ("cam-b3lyp", "cam_b3lyp"),
        ("wb97x", "wb97x"),
        ("m06-2x", "m062x"),
        ("tpss", "tpss"),
    ],
)
def test_rsh_and_metagga_e_grad_hess_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Range-separated hybrids and meta-GGAs match PySCF on energy, analytic gradient, and analytic Hessian."""
    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = _pmol(h2o, "def2-svp")
    gm = gdft.M(atom=h2o, basis="def2-svp")

    mp_k = pdft.RKS(pm).density_fit()
    mp_k.xc = xc_p
    mp_k.grids.level = 4
    mp_k.kernel()
    mg_k = gdft_dft.RKS(gm, xc=xc_g).run()
    assert abs(mg_k.e_tot - mp_k.e_tot) < 1e-4
    assert (
        float(
            np.max(
                np.abs(
                    mg_k.nuc_grad_method().kernel() - mp_k.nuc_grad_method().kernel()
                )
            )
        )
        < 5e-4
    )
    assert (
        float(np.max(np.abs(mg_k.Hessian().kernel() - mp_k.Hessian().kernel()))) < 2e-3
    )


def test_heavy_br2_pbe0_e_grad_hess_vs_pyscf() -> None:
    """Heavy all-electron Br2 PBE0/def2-SVP energy, analytic gradient, and Hessian match PySCF."""
    atom = "Br 0 0 0; Br 0 0 2.28"
    pm = _pmol(atom, "def2-svp")
    gm = gdft.M(atom=atom, basis="def2-svp")
    mp_k = pdft.RKS(pm).density_fit()
    mp_k.xc = "pbe0"
    mp_k.grids.level = 4
    mp_k.kernel()
    mg_k = gdft_dft.RKS(gm, xc="pbe0").run()
    assert abs(mg_k.e_tot - mp_k.e_tot) < 5e-4
    assert (
        float(
            np.max(
                np.abs(
                    mg_k.nuc_grad_method().kernel() - mp_k.nuc_grad_method().kernel()
                )
            )
        )
        < 1e-4
    )
    assert (
        float(np.max(np.abs(mg_k.Hessian().kernel() - mp_k.Hessian().kernel()))) < 3e-3
    )


def test_large_basis_diffuse_benzene_vs_pyscf() -> None:
    """Large-basis (nao=192 >= 150) diffuse benzene/aug-cc-pVDZ RHF, B3LYP, and CAM-B3LYP match PySCF."""
    bz = (
        "C 0.0000 1.3960 0.0000; C 1.2090 0.6980 0.0000; C 1.2090 -0.6980 0.0000; "
        "C 0.0000 -1.3960 0.0000; C -1.2090 -0.6980 0.0000; C -1.2090 0.6980 0.0000; "
        "H 0.0000 2.4820 0.0000; H 2.1495 1.2410 0.0000; H 2.1495 -1.2410 0.0000; "
        "H 0.0000 -2.4820 0.0000; H -2.1495 -1.2410 0.0000; H -2.1495 1.2410 0.0000"
    )
    pm = _pmol(bz, "aug-cc-pvdz")
    gm = gdft.M(atom=bz, basis="aug-cc-pvdz")
    assert pm.nao >= 150

    ep_hf = pscf.RHF(pm).density_fit().kernel()
    eg_hf = gscf.RHF(gm).kernel()
    assert abs(eg_hf - ep_hf) < 5e-4

    mp_b3 = pdft.RKS(pm).density_fit()
    mp_b3.xc = "b3lypg"
    mp_b3.grids.level = 4
    assert abs(gdft_dft.RKS(gm, xc="b3lyp").kernel() - mp_b3.kernel()) < 2e-4

    mp_cam = pdft.RKS(pm).density_fit()
    mp_cam.xc = "cam_b3lyp"
    mp_cam.grids.level = 4
    assert abs(gdft_dft.RKS(gm, xc="cam-b3lyp").kernel() - mp_cam.kernel()) < 2e-4


def test_tddft_singlet_and_triplet_rsh_vs_pyscf() -> None:
    """B3LYP and CAM-B3LYP singlet TD-DFT and triplet TDA excitations match PySCF."""
    h2co = "C 0 0 0; O 0 0 1.205; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _pmol(h2co, "def2-svp")
    gm = gdft.M(atom=h2co, basis="def2-svp")
    for xc_g, xc_p in (("b3lyp", "b3lypg"), ("cam-b3lyp", "cam_b3lyp")):
        mp_k = pdft.RKS(pm).density_fit()
        mp_k.xc = xc_p
        mp_k.grids.level = 4
        mp_k.kernel()
        mg_k = gdft_dft.RKS(gm, xc=xc_g).run()

        tdp = ptdscf.TDDFT(mp_k).run(nstates=4)
        tdg = gtdscf.TDDFT(mg_k).run(nstates=4)
        assert float(np.max(np.abs(np.sort(tdg.e) - np.sort(tdp.e)))) < 2e-3

        tdp_t = ptdscf.TDA(mp_k)
        tdp_t.singlet = False
        tdp_t.run(nstates=3)
        tdg_t = gtdscf.TDA(mg_k)
        tdg_t.singlet = False
        tdg_t.run(nstates=3)
        assert float(np.max(np.abs(np.sort(tdg_t.e) - np.sort(tdp_t.e)))) < 2e-3


def test_close_contact_diffuse_he4_posthf_vs_pyscf() -> None:
    """Near-ill-conditioned diffuse He4/aug-cc-pVTZ RHF, grad, Hessian, MP2, CCSD, CCSD(T) match PySCF."""
    he4 = "He 0 0 0; He 0 0 0.65; He 0 0.65 0; He 0 0.65 0.65"
    pm = _pmol(he4, "aug-cc-pvtz")
    gm = gdft.M(atom=he4, basis="aug-cc-pvtz")
    mf_p = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    mf_g = gscf.RHF(gm).run()
    assert abs(mf_g.e_tot - mf_p.e_tot) < 1e-6
    assert (
        float(
            np.max(
                np.abs(
                    mf_g.nuc_grad_method().kernel() - mf_p.nuc_grad_method().kernel()
                )
            )
        )
        < 1e-5
    )
    assert (
        float(np.max(np.abs(mf_g.Hessian().kernel() - mf_p.Hessian().kernel()))) < 1e-4
    )

    assert abs(gmp.MP2(mf_g).run().e_tot - pmp.MP2(mf_p).run().e_tot) < 1e-5
    cc_p = pcc.CCSD(mf_p).run()
    cc_g = gcc.CCSD(mf_g).run()
    # Default VeryTightPNO DLPNO-CCSD(T1) activates for v=88 > 28 (>99.85% recovery on 0.65 A crushed He4)
    assert abs(cc_g.e_tot - cc_p.e_tot) < 3e-4
    assert abs((cc_g.e_tot + cc_g.ccsd_t()) - (cc_p.e_tot + cc_p.ccsd_t())) < 3e-4


def test_third_row_diffuse_avtz_scf_parity() -> None:
    """Third-row diffuse aug-cc-pVTZ (P/S/Cl with f-shells) RHF and B3LYP match PySCF with zero variational collapse."""
    cases = [
        ("P 0 0 0; H 0 1.189 0.770; H 1.0297 -0.5945 0.770; H -1.0297 -0.5945 0.770",),
        ("S 0 0 0; H 0 0.96 0.92; H 0 -0.96 0.92",),
        ("Cl 0 0 0; H 0 0 1.275",),
    ]
    for (geom,) in cases:
        pm = _pmol(geom, "aug-cc-pvtz")
        gm = gdft.M(atom=geom, basis="aug-cc-pvtz")
        mf_p = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
        mf_g = gscf.RHF(gm).run()
        assert mf_g.converged
        assert abs(mf_g.e_tot - mf_p.e_tot) < 5e-5

        ks_p = pdft.RKS(pm).density_fit(auxbasis="def2-universal-jkfit")
        ks_p.xc = "b3lypg"
        ks_p.grids.level = 4
        ks_p.kernel()
        ks_g = gdft_dft.RKS(gm, xc="b3lyp").run()
        assert ks_g.converged
        assert abs(ks_g.e_tot - ks_p.e_tot) < 5e-4
