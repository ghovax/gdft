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
def test_ghost_atom_order_bsse_dft_vs_pyscf(xc_g: str, xc_p: str) -> None:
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
def test_rsh_metagga_e_grad_hess_vs_pyscf(xc_g: str, xc_p: str) -> None:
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


def test_tddft_singlet_triplet_rsh_vs_pyscf() -> None:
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

        tdp = ptdscf.TDDFT(mp_k).run(nstates=8)
        tdg = gtdscf.TDDFT(mg_k).run(nstates=4)
        assert float(np.max(np.abs(np.sort(tdg.e) - np.sort(tdp.e)[:4]))) < 2e-3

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

    mp_p = pmp.MP2(mf_p).density_fit(auxbasis="cc-pvqz-ri").run()
    assert abs(gmp.MP2(mf_g).run().e_tot - mp_p.e_tot) < 1e-5
    cc_p = pcc.CCSD(mf_p).run()
    cc_g = gcc.CCSD(mf_g).run()
    # Default VeryTightPNO DLPNO-CCSD(T1) activates for v=88 > 28 (>99.85% recovery on 0.65 A crushed He4)
    assert abs(cc_g.e_tot - cc_p.e_tot) < 3e-4
    assert abs((cc_g.e_tot + cc_g.ccsd_t()) - (cc_p.e_tot + cc_p.ccsd_t())) < 4e-4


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


def test_nld_h2_avtz_rhf_rks_grad() -> None:
    """Near-linear dependence (nmo < nao) on crushed H2 aug-cc-pVTZ in RHF, B3LYP, and grad vs PySCF."""
    geom = "H 0 0 0; H 0 0 0.55"
    pm = _pmol(geom, "aug-cc-pvtz")
    gm = gdft.M(atom=geom, basis="aug-cc-pvtz")

    # Exact 4-center PySCF reference (non-augmented def2-universal-jkfit has >0.6 mHa DF error on aug-cc-pVTZ H).
    mp_hf = pscf.RHF(pm).run()
    mg_hf = gscf.RHF(gm).run()
    assert mg_hf.converged
    assert abs(mg_hf.e_tot - mp_hf.e_tot) < 1e-5
    gp_hf = mp_hf.nuc_grad_method().kernel()
    gg_hf = mg_hf.nuc_grad_method().kernel()
    assert float(np.max(np.abs(gg_hf - gp_hf))) < 1e-4

    mp_ks = pdft.RKS(pm)
    mp_ks.xc = "b3lypg"
    mp_ks.grids.level = 4
    mp_ks.kernel()
    mg_ks = gdft_dft.RKS(gm, xc="b3lyp").run()
    assert mg_ks.converged
    assert abs(mg_ks.e_tot - mp_ks.e_tot) < 2e-4


def test_nld_h4_linear_avdz_scf() -> None:
    """Linear H4 chain with aug-cc-pVDZ near-singular overlap in RHF and PBE vs PySCF."""
    geom = "H 0 0 0; H 0 0 0.70; H 0 0 1.40; H 0 0 2.10"
    pm = _pmol(geom, "aug-cc-pvdz")
    gm = gdft.M(atom=geom, basis="aug-cc-pvdz")

    # Exact 4-center PySCF reference (non-augmented def2-universal-jkfit has >1 mHa DF error on aug-cc-pVDZ H).
    mp_hf = pscf.RHF(pm).run()
    mg_hf = gscf.RHF(gm).run()
    assert mg_hf.converged
    assert abs(mg_hf.e_tot - mp_hf.e_tot) < 1e-5

    mp_ks = pdft.RKS(pm)
    mp_ks.xc = "pbe"
    mp_ks.grids.level = 4
    mp_ks.kernel()
    mg_ks = gdft_dft.RKS(gm, xc="pbe").run()
    assert mg_ks.converged
    assert abs(mg_ks.e_tot - mp_ks.e_tot) < 2e-4


@pytest.mark.parametrize("geom,charge", [("F 0 0 0", -1), ("H 0 0 0", -1)])
@pytest.mark.parametrize(
    "xc_g,xc_p,tol",
    [
        (None, None, 5e-5),
        ("b3lyp", "b3lypg", 3e-4),
        ("scan", "scan", 5e-4),
        ("r2scan", "r2scan", 5e-4),
    ],
)
def test_diffuse_anions_f_h_mgga(
    geom: str, charge: int, xc_g: str | None, xc_p: str | None, tol: float
) -> None:
    """Diffuse anions F- and H- in aug-cc-pVDZ across RHF, B3LYP, SCAN, and r2SCAN vs PySCF."""
    pm = _pmol(geom, "aug-cc-pvdz", charge=charge, spin=0)
    gm = gdft.M(atom=geom, basis="aug-cc-pvdz", charge=charge, spin=0)
    # Matching augmented JKFIT basis (non-augmented def2-universal-jkfit has 6.3 mHa DF error on diffuse H-).
    if xc_g is None:
        mp = pscf.RHF(pm).density_fit(auxbasis="aug-cc-pvdz-jkfit").run()
        mg = gscf.RHF(gm).run()
    else:
        mp = pdft.RKS(pm).density_fit(auxbasis="aug-cc-pvdz-jkfit")
        mp.xc = xc_p
        mp.grids.level = 4
        mp.kernel()
        mg = gdft_dft.RKS(gm, xc=xc_g).run()
    assert mg.converged
    assert abs(mg.e_tot - mp.e_tot) < tol


@pytest.mark.parametrize(
    "geom,spin",
    [("O 0 0 0; H 0 0 0.97", 1), ("O 0 0 0; O 0 0 1.208", 2)],
)
@pytest.mark.parametrize(
    "xc_g,xc_p",
    [("scan", "scan"), ("r2scan", "r2scan"), ("m06-2x", "m062x"), ("tpss", "tpss")],
)
def test_metagga_open_shell_tau_limit(
    geom: str, spin: int, xc_g: str, xc_p: str
) -> None:
    """Open-shell meta-GGA tau -> tau_W stability on OH and triplet O2 vs PySCF."""
    pm = _pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    mp = pdft.UKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.UKS(gm, xc=xc_g).run()
    assert mg.converged
    assert abs(mg.e_tot - mp.e_tot) < 5e-4


@pytest.mark.parametrize(
    "xc_g,xc_p",
    [
        (None, None),
        ("pbe", "pbe"),
        ("b3lyp", "b3lypg"),
        ("scan", "scan"),
        ("m06-2x", "m062x"),
    ],
)
def test_one_electron_h_atom_uks_roks(xc_g: str | None, xc_p: str | None) -> None:
    """One-electron H atom (rho_beta = 0) in UHF/UKS vs PySCF without NaN or spin breakdown."""
    pm = _pmol("H 0 0 0", "def2-tzvp", spin=1)
    gm = gdft.M(atom="H 0 0 0", basis="def2-tzvp", spin=1)
    if xc_g is None:
        mp = pscf.UHF(pm).density_fit().run()
        mg = gscf.UHF(gm).run()
        tol = 5e-5
    else:
        mp = pdft.UKS(pm).density_fit()
        mp.xc = xc_p
        mp.grids.level = 4
        mp.kernel()
        mg = gdft_dft.UKS(gm, xc=xc_g).run()
        tol = 3e-4
    assert mg.converged
    assert np.isfinite(mg.e_tot)
    assert abs(mg.e_tot - mp.e_tot) < tol


@pytest.mark.parametrize(
    "xc_g,xc_p",
    [("pbe", "pbe"), ("b3lyp", "b3lypg"), ("scan", "scan"), ("m06-2x", "m062x")],
)
def test_near_zero_density_tail_he2(xc_g: str, xc_p: str) -> None:
    """Near-zero density tail on He2 at 5.0 A in GGA/hybrid/meta-GGA vs PySCF."""
    geom = "He 0 0 0; He 0 0 5.0"
    pm = _pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()
    assert mg.converged
    assert abs(mg.e_tot - mp.e_tot) < 3e-4


@pytest.mark.parametrize(
    "geom,spin,xc_g,xc_p",
    [
        ("C 0 0 0; C 0 0 1.80", 0, None, None),
        ("Be 0 0 0; Be 0 0 2.45", 0, "pbe", "pbe"),
        ("H 0 0 0; H 0 0 2.50", 0, "b3lyp", "b3lypg"),
    ],
)
def test_stretched_bond_small_gap_c2_be2(
    geom: str, spin: int, xc_g: str | None, xc_p: str | None
) -> None:
    """Small HOMO-LUMO gap and stretched-bond SCF convergence vs PySCF."""
    pm = _pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    if xc_g is None:
        mp = pscf.RHF(pm).density_fit().run()
        mg = gscf.RHF(gm).run()
        tol = 5e-5
    else:
        mp = pdft.RKS(pm).density_fit()
        mp.xc = xc_p
        mp.grids.level = 4
        mp.kernel()
        mg = gdft_dft.RKS(gm, xc=xc_g).run()
        tol = 3e-4
    assert mg.converged
    assert abs(mg.e_tot - mp.e_tot) < tol


@pytest.mark.parametrize(
    "geom,spin",
    [
        ("N 0 0 0; O 0 0 1.151", 1),
        ("C 0 0 0; H 0 0.99 0.42; H 0 -0.99 0.42", 2),
        ("O 0 0 0; O 0 0 1.208", 2),
    ],
)
def test_rohf_roks_open_shell_molecules(geom: str, spin: int) -> None:
    """ROHF and ROKS (PBE, B3LYP) on open-shell NO, triplet CH2, and triplet O2 vs PySCF."""
    pm = _pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)

    mp_r = pscf.ROHF(pm).density_fit().run()
    mg_r = gscf.ROHF(gm).run()
    assert mg_r.converged
    assert abs(mg_r.e_tot - mp_r.e_tot) < 1e-5

    for xc_g, xc_p in [("pbe", "pbe"), ("b3lyp", "b3lypg")]:
        mp_k = pdft.ROKS(pm).density_fit()
        mp_k.xc = xc_p
        mp_k.grids.level = 4
        mp_k.kernel()
        mg_k = gdft_dft.ROKS(gm, xc=xc_g).run()
        assert mg_k.converged
        assert abs(mg_k.e_tot - mp_k.e_tot) < 3e-4


def test_high_angular_momentum_ccpvqz() -> None:
    """High angular momentum (f/g shells in cc-pVQZ) on HF in RHF and B3LYP vs PySCF."""
    geom = "H 0 0 0; F 0 0 0.917"
    pm = _pmol(geom, "cc-pvqz")
    gm = gdft.M(atom=geom, basis="cc-pvqz")
    mp_hf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    mg_hf = gscf.RHF(gm).run()
    assert mg_hf.converged
    assert abs(mg_hf.e_tot - mp_hf.e_tot) < 5e-5

    mp_ks = pdft.RKS(pm).density_fit(auxbasis="def2-universal-jkfit")
    mp_ks.xc = "b3lypg"
    mp_ks.grids.level = 4
    mp_ks.kernel()
    mg_ks = gdft_dft.RKS(gm, xc="b3lyp").run()
    assert mg_ks.converged
    assert abs(mg_ks.e_tot - mp_ks.e_tot) < 3e-4


def test_ghost_atom_rsh_mgga_open_shell() -> None:
    """Ghost atoms with CAM-B3LYP, M06-2X, SCAN, and open-shell OH + ghost:H vs PySCF."""
    geom_cl = "H 0 0 0; F 0 0 0.92; ghost:F 0 0 2.5"
    pm = _pmol(geom_cl, "def2-svp")
    gm = gdft.M(atom=geom_cl, basis="def2-svp")
    for xc_g, xc_p in [
        ("cam-b3lyp", "cam_b3lyp"),
        ("m06-2x", "m062x"),
        ("scan", "scan"),
    ]:
        mp = pdft.RKS(pm).density_fit()
        mp.xc = xc_p
        mp.grids.level = 4
        mp.kernel()
        mg = gdft_dft.RKS(gm, xc=xc_g).run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 5e-4

    geom_op = "O 0 0 0; H 0 0 0.97; ghost:H 0 0 2.4"
    pm_o = _pmol(geom_op, "def2-svp", spin=1)
    gm_o = gdft.M(atom=geom_op, basis="def2-svp", spin=1)
    mp_o = pdft.UKS(pm_o).density_fit()
    mp_o.xc = "b3lypg"
    mp_o.grids.level = 4
    mp_o.kernel()
    mg_o = gdft_dft.UKS(gm_o, xc="b3lyp").run()
    assert mg_o.converged
    assert abs(mg_o.e_tot - mp_o.e_tot) < 3e-4


@pytest.mark.parametrize(
    "geom",
    [
        "C 0 0 0; O 0 0 1.16; O 0 0 -1.16",
        "C 0 0 -0.665; C 0 0 0.665; H 0 0.924 -1.23; H 0 -0.924 -1.23; H 0 0.924 1.23; H 0 -0.924 1.23",
    ],
)
def test_collinear_coplanar_becke_grid(geom: str) -> None:
    """Collinear CO2 and coplanar C2H4 Becke quadrature stability across PBE, SCAN, M06-2X vs PySCF."""
    pm = _pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")
    for xc_g, xc_p in [("pbe", "pbe"), ("scan", "scan"), ("m06-2x", "m062x")]:
        mp = pdft.RKS(pm).density_fit()
        mp.xc = xc_p
        mp.grids.level = 4
        mp.kernel()
        mg = gdft_dft.RKS(gm, xc=xc_g).run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 5e-4


def test_cosx_diffuse_ghost_rsh(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSX seminumerical exchange on diffuse H2O, F-, ghost N2, and CAM-B3LYP vs PySCF."""
    monkeypatch.setenv("GDFT_COSX", "1")
    cases = [
        (
            "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            "aug-cc-pvdz",
            0,
            None,
            None,
            5e-4,
        ),
        ("F 0 0 0", "aug-cc-pvdz", -1, None, None, 5e-4),
        (
            "N 0 0 -2.0; N 0 0 -0.9; ghost:N 0 0 0.9; ghost:N 0 0 2.0",
            "def2-svp",
            0,
            None,
            None,
            5e-4,
        ),
        (
            "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            "def2-svp",
            0,
            "cam-b3lyp",
            "cam_b3lyp",
            5e-4,
        ),
    ]
    for geom, basis, charge, xc_g, xc_p, tol in cases:
        pm = _pmol(geom, basis, charge=charge)
        gm = gdft.M(atom=geom, basis=basis, charge=charge)
        if xc_g is None:
            mp = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
            mg = gscf.RHF(gm).run()
        else:
            mp = pdft.RKS(pm).density_fit(auxbasis="def2-universal-jkfit")
            mp.xc = xc_p
            mp.grids.level = 4
            mp.kernel()
            mg = gdft_dft.RKS(gm, xc=xc_g).run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < tol


def test_daug_diffuse_metric_conditioning() -> None:
    """Doubly augmented d-aug-cc-pVDZ metric Cholesky conditioning on H2O and He2 vs PySCF."""
    for geom in [
        "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        "He 0 0 0; He 0 0 2.5",
    ]:
        pm = _pmol(geom, "d-aug-cc-pvdz")
        gm = gdft.M(atom=geom, basis="d-aug-cc-pvdz")
        mp = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
        mg = gscf.RHF(gm).run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 2e-4


def test_newton_qc_scf_oscillating_c2_n2() -> None:
    """Second-order QC-SCF (newton) on small-gap C2 (1.8 A) and stretched N2 (2.2 A) vs PySCF."""
    for geom in ["C 0 0 0; C 0 0 1.80", "N 0 0 0; N 0 0 2.20"]:
        pm = _pmol(geom, "def2-svp")
        gm = gdft.M(atom=geom, basis="def2-svp")
        mp = pscf.RHF(pm).density_fit().newton().run()
        mg = gscf.RHF(gm).newton().run()
        assert mg.converged
        assert abs(mg.e_tot - mp.e_tot) < 1e-4


@pytest.mark.parametrize("xc_g,xc_p", [("cam-b3lyp", "cam-b3lyp"), ("wb97x", "wb97x")])
def test_rsh_cosx_cam_b3lyp_wb97x_vs_pyscf(
    monkeypatch: pytest.MonkeyPatch, xc_g: str, xc_p: str
) -> None:
    """Range-separated hybrid COSX exchange (GDFT_COSX=1) matches default DF and PySCF on H2O/cc-pVTZ."""
    h2o = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="cc-pvtz")

    monkeypatch.setenv("GDFT_COSX", "0")
    e_df = float(gdft_dft.RKS(gm, xc=xc_g).run().e_tot)

    monkeypatch.setenv("GDFT_COSX", "1")
    mf_cosx = gdft_dft.RKS(gm, xc=xc_g).run()
    assert mf_cosx.converged
    e_cosx = float(mf_cosx.e_tot)

    pm = _pmol(h2o, "cc-pvtz")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    e_py = float(mp.kernel())

    assert abs(e_cosx - e_df) < 5e-4, f"{xc_g} COSX={e_cosx:.6f} vs DF={e_df:.6f}"
    assert abs(e_cosx - e_py) < 5e-4, f"{xc_g} COSX={e_cosx:.6f} vs PySCF={e_py:.6f}"


@pytest.mark.parametrize("xc", [None, "pbe"], ids=["rhf", "pbe"])
def test_metric_h2_ulv_hf_pbe_vs_pyscf(
    monkeypatch: pytest.MonkeyPatch, xc: str | None
) -> None:
    """H2-ULV DF metric factorization (GDFT_METRIC_H2=1) matches dense Cholesky DF and PySCF on H2O/cc-pVDZ."""
    h2o = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="cc-pvdz")

    def _run_gdft():
        return gscf.RHF(gm).run() if xc is None else gdft_dft.RKS(gm, xc=xc).run()

    monkeypatch.setenv("GDFT_METRIC_H2", "0")
    e_chol = float(_run_gdft().e_tot)

    monkeypatch.setenv("GDFT_METRIC_H2", "1")
    mf_h2 = _run_gdft()
    assert mf_h2.converged
    e_h2 = float(mf_h2.e_tot)

    pm = _pmol(h2o, "cc-pvdz")
    if xc is None:
        e_py = float(pscf.RHF(pm).density_fit().kernel())
    else:
        mp = pdft.RKS(pm).density_fit()
        mp.xc = xc
        mp.grids.level = 4
        e_py = float(mp.kernel())

    assert abs(e_h2 - e_chol) < 1e-4, f"H2-ULV={e_h2:.6f} vs Chol={e_chol:.6f}"
    assert abs(e_h2 - e_py) < 5e-4, f"H2-ULV={e_h2:.6f} vs PySCF={e_py:.6f}"
