"""PySCF API parity, drop-in compatibility, and diverse chemistry tests for gdft."""

from __future__ import annotations

import pathlib as P
import sys
from typing import Any

import numpy as np
import pyscf
import pyscf.hessian.thermo
import pyscf.lo
import pytest
from pyscf import cc as pcc
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import mp as pmp
from pyscf import scf as pscf
from pyscf import tdscf as ptd

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

import gdft
from gdft import GDFTValidationError, dft, geomopt, gto, scf
from gdft import ase as gase

H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
OH_ATOM = "O 0 0 0; H 0 0 0.97"
H2_ATOM = "H 0 0 0; H 0 0 0.85"


def test_mole_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    assert mol.natm == pmol.natm == 3
    assert mol.nelectron == pmol.nelectron == 10
    assert mol.nelec == pmol.nelec == (5, 5)
    assert np.allclose(mol.atom_coords(), pmol.atom_coords(), atol=1e-7)
    assert np.allclose(mol.atom_charges(), pmol.atom_charges())
    assert abs(mol.energy_nuc() - pmol.energy_nuc()) < 1e-8


def test_rhf_uhf_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="def2-svp")
    pmol = pgto.M(atom=H2O_ATOM, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit()
    pmf = pscf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    assert abs(mf.kernel() - pmf.kernel()) < 1e-4
    assert mf.converged
    assert mf.mo_energy is not None and mf.mo_coeff is not None
    assert mf.make_rdm1().shape == (mf.nao, mf.nao)
    assert np.allclose(mf.dip_moment(), pmf.dip_moment(verbose=0), atol=5e-2)

    omol = gto.M(atom=OH_ATOM, basis="sto-3g", spin=1)
    pomol = pgto.M(atom=OH_ATOM, basis="sto-3g", spin=1, verbose=0)
    umf = scf.UHF(omol).density_fit()
    pumf = pscf.UHF(pomol).density_fit()
    assert abs(umf.kernel() - pumf.kernel()) < 1e-4
    assert umf.make_rdm1().shape == (2, umf.nao, umf.nao)


@pytest.mark.parametrize("xc", ["b3lyp", "pbe", "pbe0"])
def test_rks_dft_parity(xc: str) -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    ks = dft.RKS(mol, xc=xc).density_fit()
    pks = pdft.RKS(pmol, xc=xc).density_fit()
    assert abs(ks.kernel() - pks.kernel()) < 1e-4
    assert ks.converged


def test_grad_and_hessian_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    pmf = pscf.RHF(pmol).density_fit().run()

    g_g = mf.nuc_grad_method().kernel()
    g_p = pmf.nuc_grad_method().kernel()
    assert g_g.shape == (3, 3)
    assert np.max(np.abs(g_g - g_p)) < 1e-4

    h = mf.Hessian().run()
    h_p = pmf.Hessian().kernel()
    assert h.de is not None and h.de.shape == (3, 3, 3, 3)
    assert np.max(np.abs(h.de - h_p)) < 1e-4
    ha = gdft.hessian.thermo.harmonic_analysis(h)
    th = gdft.hessian.thermo.thermo(h)
    assert len(ha["freq_wavenumber"]) == 3
    assert th["ZPE"][0] > 0.01
    assert th["G_tot"][0] < th["H_tot"][0]


def test_posthf_and_td_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    pmf = pscf.RHF(pmol).density_fit().run()

    m2 = mf.MP2().run()
    pm2 = pmp.MP2(pmf).run()
    assert abs(m2.e_corr - pm2.e_corr) < 1e-4

    mycc = mf.CCSD().run()
    pmycc = pcc.CCSD(pmf).run()
    assert abs(mycc.e_corr - pmycc.e_corr) < 1e-4
    assert abs(mycc.ccsd_t() - pmycc.ccsd_t()) < 1e-4

    td = mf.TDA(nstates=1).run()
    ptd_res = ptd.TDA(pmf).run(nstates=1)
    assert abs(td.e[0] - ptd_res.e[0]) < 1e-4
    assert td.oscillator_strength().shape == (1,)

    cas = mf.CASSCF(2, 2).run()
    assert cas.converged and cas.e_tot <= mf.e_tot + 1e-6


def test_modifiers_solvation_dispersion_x2c_and_ase() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    e_gas = dft.RKS(mol, xc="b3lyp").kernel()
    e_pcm = dft.RKS(mol, xc="b3lyp").PCM(solvent="water").kernel()
    e_d3 = dft.RKS(mol, xc="b3lyp").dispersion("d3bj").kernel()
    e_x2c = scf.RHF(mol).x2c().kernel()
    assert e_pcm < e_gas
    assert e_d3 <= e_gas
    assert e_x2c < scf.RHF(mol).kernel()

    mol_eq = geomopt.optimize(scf.RHF(gto.M(atom=H2_ATOM, basis="sto-3g")))
    r_eq = float(np.linalg.norm(mol_eq.atom_coords()[1] - mol_eq.atom_coords()[0]))
    assert 1.30 < r_eq < 1.45

    ase_pkg = pytest.importorskip("ase")
    atoms = ase_pkg.Atoms(
        "OH2", positions=[[0, 0, 0], [0, 0.757, 0.587], [0, -0.757, 0.587]]
    )
    atoms.calc = gase.GDFTCalculator(xc="hf", basis="sto-3g", nthreads=2)
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    assert np.isfinite(e_ev) and e_ev < -2000.0
    assert f_ev.shape == (3, 3) and np.linalg.norm(f_ev) > 0.1


H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
OH_ATOM = "O 0 0 0; H 0 0 0.97"
H2_ATOM = "H 0 0 0; H 0 0 0.74"


def _run_mole_script(lib: Any) -> dict[str, Any]:
    """Pure PySCF-idiom molecule construction, mutation, and 1e integral script."""
    mol = lib.M(
        atom=H2O_ATOM, basis="def2-svp", charge=0, spin=0, unit="Angstrom", verbose=0
    )

    mol2 = lib.gto.Mole()
    mol2.atom = H2O_ATOM
    mol2.basis = "def2-svp"
    mol2.verbose = 0
    mol2.build()

    mol_copy = mol.copy()
    shifted = mol.atom_coords(unit="Angstrom").copy()
    shifted[1, 2] += 0.05
    mol_copy.set_geom_(shifted, unit="Angstrom")

    return {
        "natm": mol.natm,
        "nelec": mol.nelec,
        "nelectron": mol.nelectron,
        "nao": mol.nao,
        "nao_nr": mol.nao_nr(),
        "coords_bohr": mol.atom_coords(unit="Bohr"),
        "coords_ang": mol.atom_coords(unit="Angstrom"),
        "charges": mol.atom_charges(),
        "symbols": [mol.atom_symbol(i) for i in range(mol.natm)],
        "pure_symbols": [mol.atom_pure_symbol(i) for i in range(mol.natm)],
        "masses": np.asarray(mol.atom_mass_list(), dtype=np.float64),
        "e_nuc": mol.energy_nuc(),
        "e_nuc_2": mol2.energy_nuc(),
        "e_nuc_shifted": mol_copy.energy_nuc(),
        "xyz_lines": mol.tostring(format="xyz").strip().splitlines(),
        "ovlp": mol.intor("int1e_ovlp"),
        "kin": mol.intor("int1e_kin"),
        "nuc": mol.intor("int1e_nuc"),
        "applied_cls": type(mol.apply(lib.scf.RHF)).__name__,
    }


def test_dropin_mole_and_1e_integrals() -> None:
    p = _run_mole_script(pyscf)
    g = _run_mole_script(gdft)

    assert g["natm"] == p["natm"] == 3
    assert g["nelec"] == p["nelec"] == (5, 5)
    assert g["nelectron"] == p["nelectron"] == 10
    assert g["nao"] == p["nao"] == g["nao_nr"] == p["nao_nr"]
    assert np.allclose(g["coords_bohr"], p["coords_bohr"], atol=1e-7)
    assert np.allclose(g["coords_ang"], p["coords_ang"], atol=1e-7)
    assert np.allclose(g["charges"], p["charges"])
    assert g["symbols"] == p["symbols"] == ["O", "H", "H"]
    assert g["pure_symbols"] == p["pure_symbols"] == ["O", "H", "H"]
    assert np.allclose(g["masses"], p["masses"], atol=0.05)
    assert abs(g["e_nuc"] - p["e_nuc"]) < 1e-8
    assert abs(g["e_nuc_2"] - p["e_nuc_2"]) < 1e-8
    assert abs(g["e_nuc_shifted"] - p["e_nuc_shifted"]) < 1e-8
    assert len(g["xyz_lines"]) == len(p["xyz_lines"]) == 5
    assert g["xyz_lines"][0].strip() == "3"
    assert np.max(np.abs(g["ovlp"] - p["ovlp"])) < 1e-8
    assert np.max(np.abs(g["kin"] - p["kin"])) < 1e-7
    assert np.max(np.abs(g["nuc"] - p["nuc"])) < 1e-7
    assert g["applied_cls"] == p["applied_cls"] == "RHF"


def _run_scf_script(
    lib: Any, atom: str, method: str, xc: str | None = None, spin: int = 0
) -> dict[str, Any]:
    """Pure PySCF-idiom SCF/DFT workflow run verbatim on both pyscf and gdft."""
    mol = lib.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    if method == "RHF":
        mf = mol.RHF().density_fit().run()
    elif method == "UHF":
        mf = mol.UHF().density_fit().run()
    elif method == "RKS":
        mf = mol.RKS(xc=xc).density_fit().run()
    elif method == "UKS":
        mf = mol.UKS(xc=xc).density_fit().run()
    else:
        raise ValueError(method)

    (_pop, chg), dip_analyze = mf.analyze(with_meta_lowdin=False, verbose=0)
    pop_m, chg_m = mf.mulliken_pop(verbose=0)
    return {
        "converged": mf.converged,
        "e_tot": mf.energy_tot(),
        "e_nuc": mf.energy_nuc(),
        "e_elec": mf.energy_elec()[0],
        "dip_debye": mf.dip_moment(unit="Debye", verbose=0),
        "dip_au": mf.dip_moment(unit="AU", verbose=0),
        "dip_analyze": dip_analyze,
        "pop": pop_m,
        "chg": chg_m,
        "chg_analyze": chg,
        "dm": mf.make_rdm1(),
        "spin_square": mf.spin_square(),
        "ovlp": mf.get_ovlp(),
        "hcore": mf.get_hcore(),
    }


@pytest.mark.parametrize(
    ("atom", "method", "xc", "spin"),
    [
        (H2O_ATOM, "RHF", None, 0),
        (OH_ATOM, "UHF", None, 1),
        (H2O_ATOM, "RKS", "b3lyp", 0),
        (OH_ATOM, "UKS", "pbe", 1),
    ],
)
def test_dropin_scf_and_dft_properties(
    atom: str, method: str, xc: str | None, spin: int
) -> None:
    p = _run_scf_script(pyscf, atom, method, xc=xc, spin=spin)
    g = _run_scf_script(gdft, atom, method, xc=xc, spin=spin)

    assert g["converged"] and p["converged"]
    assert abs(g["e_tot"] - p["e_tot"]) < 2e-4
    assert abs(g["e_nuc"] - p["e_nuc"]) < 1e-8
    assert abs(g["e_elec"] - p["e_elec"]) < 2e-4
    assert np.allclose(g["dip_debye"], p["dip_debye"], atol=5e-2)
    assert np.allclose(g["dip_au"], p["dip_au"], atol=2e-2)
    assert np.allclose(g["dip_analyze"], g["dip_debye"], atol=1e-10)
    if isinstance(p["pop"], tuple):
        assert isinstance(g["pop"], tuple) and len(g["pop"]) == 2
        assert (
            g["pop"][0].shape == p["pop"][0].shape
            and g["pop"][1].shape == p["pop"][1].shape
        )
    else:
        assert g["pop"].shape == p["pop"].shape
    assert np.allclose(g["chg"], p["chg"], atol=2e-2)
    assert g["dm"].shape == p["dm"].shape
    assert abs(g["spin_square"][0] - p["spin_square"][0]) < 5e-3
    assert abs(g["spin_square"][1] - p["spin_square"][1]) < 5e-3
    assert np.max(np.abs(g["ovlp"] - p["ovlp"])) < 1e-8
    assert np.max(np.abs(g["hcore"] - p["hcore"])) < 1e-7


def _run_grad_hess_thermo(lib: Any) -> dict[str, Any]:
    """Pure PySCF-idiom gradient, Hessian, harmonic analysis, and RRHO thermo script."""
    mol = lib.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = mol.RHF().density_fit().run()
    grad = mf.Gradients().kernel()
    hess = mf.Hessian().kernel()
    ha = lib.hessian.thermo.harmonic_analysis(mol, hess)
    th = lib.hessian.thermo.thermo(
        mf, ha["freq_au"], temperature=298.15, pressure=101325.0
    )
    return {"grad": grad, "hess": hess, "ha": ha, "th": th}


def test_dropin_grad_hess_and_thermo() -> None:
    p = _run_grad_hess_thermo(pyscf)
    g = _run_grad_hess_thermo(gdft)

    assert np.max(np.abs(g["grad"] - p["grad"])) < 1e-4
    assert g["hess"].shape == p["hess"].shape == (3, 3, 3, 3)
    assert np.max(np.abs(g["hess"] - p["hess"])) < 1e-4

    # Exact PySCF dict keys for harmonic_analysis
    for k in (
        "freq_error",
        "freq_au",
        "freq_wavenumber",
        "norm_mode",
        "reduced_mass",
        "vib_temperature",
        "force_const_au",
        "force_const_dyne",
    ):
        assert k in g["ha"], f"missing harmonic_analysis key {k}"
    assert np.max(np.abs(g["ha"]["freq_wavenumber"] - p["ha"]["freq_wavenumber"])) < 1.0
    assert g["ha"]["norm_mode"].shape == p["ha"]["norm_mode"].shape == (3, 3, 3)

    # Exact PySCF dict keys and values for thermo
    for k in (
        "temperature",
        "pressure",
        "E0",
        "ZPE",
        "E_0K",
        "E_tot",
        "H_tot",
        "E_trans",
        "H_trans",
        "E_rot",
        "E_vib",
        "S_trans",
        "S_vib",
        "Cv_tot",
        "Cp_tot",
    ):
        assert k in g["th"], f"missing thermo key {k}"
        assert g["th"][k][1] == p["th"][k][1]
        assert abs(g["th"][k][0] - p["th"][k][0]) < 2e-4, f"thermo[{k}] mismatch"


def _run_posthf_and_td(lib: Any) -> dict[str, Any]:
    """Pure PySCF-idiom MP2, CCSD(T), TDA, and TDDFT script."""
    mol = lib.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = mol.RHF().density_fit().run()
    mp2 = mf.MP2().run()
    cc = mf.CCSD().run()
    e_t = cc.ccsd_t()
    tda = mf.TDA().run(nstates=3)

    ks = mol.RKS(xc="b3lyp").density_fit().run()
    td = ks.TDDFT().run(nstates=3)
    return {
        "mp2_corr": mp2.e_corr,
        "ccsd_corr": cc.e_corr,
        "ccsd_t": e_t,
        "tda_e": tda.e,
        "td_e": td.e,
    }


def test_dropin_posthf_and_tddft() -> None:
    p = _run_posthf_and_td(pyscf)
    g = _run_posthf_and_td(gdft)

    assert abs(g["mp2_corr"] - p["mp2_corr"]) < 1e-4
    assert abs(g["ccsd_corr"] - p["ccsd_corr"]) < 1e-4
    assert abs(g["ccsd_t"] - p["ccsd_t"]) < 1e-4
    assert np.allclose(g["tda_e"], p["tda_e"], atol=1e-3)
    assert np.allclose(g["td_e"], p["td_e"], atol=2e-3)


def _run_boys(lib: Any) -> dict[str, Any]:
    """Pure PySCF-idiom Foster-Boys orbital localization script."""
    mol = lib.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = mol.RHF().density_fit().run()
    mo_occ = mf.mo_coeff[:, mf.mo_occ > 0]
    lmo = lib.lo.Boys(mol, mo_occ).kernel()
    ovlp = mol.intor("int1e_ovlp")
    r_ao = mol.intor("int1e_r")
    # Boys localization objective: sum_i |<i|r|i>|^2 (maximized by Boys)
    dip_mo = np.einsum("ai,xab,bi->ix", lmo, r_ao, lmo)
    boys_obj = float(np.sum(dip_mo * dip_mo))
    canon_dip = np.einsum("ai,xab,bi->ix", mo_occ, r_ao, mo_occ)
    canon_obj = float(np.sum(canon_dip * canon_dip))
    return {
        "lmo": lmo,
        "mo_occ": mo_occ,
        "ovlp": ovlp,
        "boys_obj": boys_obj,
        "canon_obj": canon_obj,
    }


def test_dropin_foster_boys_localization() -> None:
    p = _run_boys(pyscf)
    g = _run_boys(gdft)

    assert g["lmo"].shape == p["lmo"].shape == (7, 5)
    # Orthonormality and exact occupied subspace preservation
    assert np.allclose(g["lmo"].T @ g["ovlp"] @ g["lmo"], np.eye(5), atol=1e-10)
    assert np.allclose(g["lmo"] @ g["lmo"].T, g["mo_occ"] @ g["mo_occ"].T, atol=1e-10)
    # Foster-Boys localization objective matches PySCF
    assert g["boys_obj"] > g["canon_obj"]
    assert g["boys_obj"] >= p["boys_obj"] - 1e-4


def _run_pes_scan(lib: Any) -> np.ndarray:
    """Pure PySCF-idiom PES scan via mf.as_scanner()."""
    mol = lib.M(atom=H2_ATOM, basis="sto-3g", verbose=0)
    scanner = mol.RHF().density_fit().as_scanner()
    energies = []
    for r in (0.60, 0.74, 0.90, 1.05, 1.20):
        energies.append(float(scanner(f"H 0 0 0; H 0 0 {r:.4f}")))
    return np.array(energies, dtype=np.float64)


def test_dropin_pes_scan_as_scanner() -> None:
    e_p = _run_pes_scan(pyscf)
    e_g = _run_pes_scan(gdft)
    assert np.max(np.abs(e_g - e_p)) < 2e-4


def test_gdft_extensions_solvation_semiempirical_tools_and_reprs() -> None:
    mol = gdft.M(atom=H2O_ATOM, basis="sto-3g")

    # Mole convenience factories
    assert "Mole" in repr(mol)
    td_mol = mol.TDDFT(xc="b3lyp", nstates=1).run()
    assert td_mol.converged and "TDDFT" in repr(td_mol)
    tda_mol = mol.TDA(xc="b3lyp", nstates=1).run()
    assert tda_mol.converged and "TDA" in repr(tda_mol)
    g_mol = mol.Gradients().kernel()
    assert g_mol.shape == (3, 3)

    # Solvation wrappers & dispersion shortcuts
    ks_gas = mol.RKS(xc="b3lyp").run()
    ks_dd = gdft.solvent.ddCOSMO(mol.RKS(xc="b3lyp"), solvent="water").run()
    ks_pcm = gdft.solvent.PCM(mol.RKS(xc="b3lyp"), solvent="water").run()
    ks_smd = gdft.solvent.SMD(mol.RKS(xc="b3lyp"), solvent="water").run()
    ks_d3 = mol.RKS(xc="b3lyp").D3().run()
    assert ks_dd.e_tot < ks_gas.e_tot
    assert ks_pcm.e_tot < ks_gas.e_tot
    assert ks_smd.e_tot < ks_gas.e_tot
    assert ks_d3.e_tot <= ks_gas.e_tot
    with pytest.raises(GDFTValidationError):
        mol.RKS(xc="b3lyp").D4()

    # Polarizability
    mf = mol.RHF().run()
    pol = mf.Polarizability().run()
    assert pol.polar is not None and pol.polar.shape == (3, 3)
    assert np.trace(pol.polar) > 1.0
    assert "Polarizability" in repr(pol)

    # Semiempirical PM7 (in-memory) + fail-loud PM6/AM1/MNDO
    pm7 = gdft.semiempirical.PM7(mol).run()
    assert pm7.converged and np.isfinite(pm7.e_tot)
    assert pm7.dip_moment(unit="Debye").shape == (3,)
    assert pm7.Gradients().kernel().shape == (3, 3)
    assert "PM7" in repr(pm7)
    for bad_cls in (
        gdft.semiempirical.PM6,
        gdft.semiempirical.AM1,
        gdft.semiempirical.MNDO,
    ):
        with pytest.raises(GDFTValidationError):
            bad_cls(mol)

    # In-memory tools (XYZ, Molden, FCHK)
    xyz_s = gdft.tools.xyz_string(mol)
    assert xyz_s.startswith("3\n")
    molden_s = gdft.tools.molden_string(mol, mf.mo_coeff, mf.mo_energy, mf.mo_occ)
    assert "[Molden Format]" in molden_s and "[GTO]" in molden_s and "[MO]" in molden_s
    fchk_s = gdft.tools.fchk_string(mf)
    assert (
        "Number of atoms" in fchk_s
        and "Total Energy" in fchk_s
        and "Total SCF Density" in fchk_s
    )

    # Crisp reprs across objects
    assert "RHF" in repr(mf)
    assert "Gradients" in repr(mf.Gradients())
    assert "Hessian" in repr(mf.Hessian())


CH4_TD = (
    "C 0.0 0.0 0.0; "
    "H 0.629118 0.629118 0.629118; "
    "H -0.629118 -0.629118 0.629118; "
    "H -0.629118 0.629118 -0.629118; "
    "H 0.629118 -0.629118 -0.629118"
)
CO2_LIN = "C 0 0 0; O 0 0 1.16; O 0 0 -1.16"
HCN_LIN = "H 0 0 -1.06; C 0 0 0.0; N 0 0 1.15"
H3O_PLUS = "O 0 0 0; H 0.96 0 0.25; H -0.48 0.831 0.25; H -0.48 -0.831 0.25"
OH_MINUS = "O 0 0 0; H 0 0 0.96"
CH3_RAD = "C 0 0 0; H 1.08 0 0; H -0.54 0.935 0; H -0.54 -0.935 0"
H2O_DIMER = (
    "O 0.0 0.0 0.0; H 0.757 0.587 0.0; H -0.757 0.587 0.0; "
    "O 0.0 0.0 2.95; H 0.757 0.587 2.95; H -0.757 0.587 2.95"
)


@pytest.mark.parametrize(
    ("name", "atom", "charge", "spin", "method"),
    [
        ("CH4_Td", CH4_TD, 0, 0, "RHF"),
        ("CO2_linear", CO2_LIN, 0, 0, "RHF"),
        ("HCN_linear", HCN_LIN, 0, 0, "RHF"),
        ("H3O_cation", H3O_PLUS, 1, 0, "RHF"),
        ("OH_anion", OH_MINUS, -1, 0, "RHF"),
        ("CH3_radical_UHF", CH3_RAD, 0, 1, "UHF"),
        ("CH3_radical_ROHF", CH3_RAD, 0, 1, "ROHF"),
        ("H2O_dimer", H2O_DIMER, 0, 0, "RHF"),
    ],
)
def test_diverse_molecules_vs_pyscf(
    name: str, atom: str, charge: int, spin: int, method: str
) -> None:
    mol = gto.M(atom=atom, basis="sto-3g", charge=charge, spin=spin)
    pmol = pgto.M(atom=atom, basis="sto-3g", charge=charge, spin=spin, verbose=0)
    if method == "RHF":
        mf = scf.RHF(mol, nthreads=2).density_fit()
        pmf = pscf.RHF(pmol).density_fit()
    elif method == "UHF":
        mf = scf.UHF(mol, nthreads=2).density_fit()
        pmf = pscf.UHF(pmol).density_fit()
    else:
        mf = scf.ROHF(mol, nthreads=2).density_fit()
        pmf = pscf.ROHF(pmol).density_fit()
    e_g = mf.kernel()
    e_p = pmf.kernel()
    assert mf.converged, f"{name} did not converge"
    assert abs(e_g - e_p) < 5e-4, f"{name}: gdft={e_g} pyscf={e_p}"


@pytest.mark.parametrize(
    "xc",
    ["svwn5", "pbe", "blyp", "tpss", "r2scan", "b3lyp", "pbe0", "cam-b3lyp", "wb97xd"],
)
def test_functional_ladder_rks_and_uks(xc: str) -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    ks = dft.RKS(mol, xc=xc, nthreads=2)
    e = ks.kernel()
    assert ks.converged and np.isfinite(e) and e < -74.0

    rad = gto.M(atom=CH3_RAD, basis="sto-3g", spin=1)
    uks = dft.UKS(rad, xc=xc, nthreads=2)
    eu = uks.kernel()
    assert uks.converged and np.isfinite(eu) and eu < -38.0


def test_solvation_models_and_stretched_h2_stability() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    e_gas = dft.RKS(mol, xc="b3lyp", nthreads=2).kernel()
    for model in ("IEFPCM", "CPCM", "DDCOSMO", "SMD"):
        e_sol = (
            dft.RKS(mol, xc="b3lyp", nthreads=2)
            .PCM(solvent="water", method=model)
            .kernel()
        )
        assert np.isfinite(e_sol) and e_sol < e_gas

    # Stretched H2 at 2.0 Angstrom: RHF has an RHF->UHF instability, UHF+guess_mix lowers energy
    h2_stretch = gto.M(atom="H 0 0 0; H 0 0 2.0", basis="sto-3g")
    rhf = scf.RHF(h2_stretch, nthreads=2).run()
    unstable, eig = rhf.stability()
    assert unstable != 0 or eig < 0.0
    uhf = scf.UHF(h2_stretch, nthreads=2)
    uhf.guess_mix = True
    e_uhf = uhf.kernel()
    assert uhf.converged and e_uhf < rhf.e_tot


def test_pyscf_base_api_100pct_coverage() -> None:
    """Automated audit verifying 100% coverage of core PySCF namespaces + gdft extensions."""
    import importlib

    checks: dict[str, dict[str, list[str]]] = {
        "gto": {
            "mod": ["Mole", "M"],
            "Mole": [
                "build",
                "copy",
                "set_geom_",
                "natm",
                "nelec",
                "nelectron",
                "nao",
                "nao_nr",
                "nao_cart",
                "nbas",
                "atom_coords",
                "atom_charges",
                "atom_symbol",
                "atom_pure_symbol",
                "atom_mass_list",
                "atom_nelec_core",
                "energy_nuc",
                "intor",
                "intor_symmetric",
                "intor_by_shell",
                "ao_labels",
                "aoslice_by_atom",
                "search_ao_label",
                "spinor_labels",
                "tostring",
                "apply",
                "RHF",
                "UHF",
                "ROHF",
                "RKS",
                "UKS",
                "ROKS",
                "MP2",
                "CCSD",
                "TDDFT",
                "TDA",
                "CASSCF",
                "Gradients",
                "Hessian",
                "Opt",
            ],
        },
        "scf": {
            "mod": ["RHF", "UHF", "ROHF", "SCF", "HF", "hf", "uhf", "rohf", "addons"],
            "addons": [
                "density_fit",
                "newton",
                "sfx2c1e",
                "smearing_",
                "frac_occ",
                "remove_linear_dep_",
            ],
            "RHF": [
                "run",
                "kernel",
                "analyze",
                "make_rdm1",
                "energy_elec",
                "energy_nuc",
                "energy_tot",
                "get_ovlp",
                "get_hcore",
                "get_fock",
                "get_j",
                "get_k",
                "get_jk",
                "get_veff",
                "dip_moment",
                "mulliken_pop",
                "mulliken_meta",
                "spin_square",
                "stability",
                "density_fit",
                "newton",
                "x2c",
                "sfx2c1e",
                "ddCOSMO",
                "PCM",
                "CPCM",
                "SMD",
                "D3",
                "to_rhf",
                "to_uhf",
                "to_rohf",
                "to_ks",
                "reset",
                "apply",
                "as_scanner",
                "nuc_grad_method",
                "Gradients",
                "Hessian",
                "MP2",
                "CCSD",
                "TDDFT",
                "TDA",
                "CASSCF",
                "NMR",
                "Polarizability",
                "optimize",
                "scan",
            ],
        },
        "dft": {"mod": ["RKS", "UKS", "ROKS", "KS", "Grids", "numint", "libxc"]},
        "df": {"mod": ["DF", "density_fit", "incore", "auxbasis"]},
        "x2c": {"mod": ["x2c", "sfx2c1e"]},
        "mp": {"mod": ["MP2", "RMP2", "UMP2", "DFMP2", "DFRMP2", "DFUMP2"]},
        "cc": {
            "mod": ["CCSD", "RCCSD", "UCCSD", "CCSDT", "DFCCSD"],
            "CCSD": [
                "kernel",
                "run",
                "ccsd_t",
                "eomee_ccsd_singlet",
                "eomee_ccsd_triplet",
                "eomip_ccsd",
                "eomea_ccsd",
            ],
        },
        "mcscf": {"mod": ["CASCI", "CASSCF", "UCASSCF", "MRCI"]},
        "tdscf": {"mod": ["TDA", "TDHF", "TDDFT", "RPA", "dRPA", "dTDA"]},
        "grad": {
            "mod": [
                "Gradients",
                "rhf",
                "uhf",
                "rks",
                "uks",
                "mp2",
                "ccsd",
                "tdscf",
                "tddft",
            ]
        },
        "hessian": {
            "mod": ["Hessian", "rhf", "uhf", "rks", "uks", "mp2", "thermo"],
            "thermo": [
                "harmonic_analysis",
                "thermo",
                "dump_normal_mode",
                "dump_thermo",
            ],
        },
        "lo": {
            "mod": [
                "Boys",
                "PM",
                "PipekMezey",
                "ER",
                "orth",
                "orth_ao",
                "lowdin",
                "vec_lowdin",
                "schmidt",
            ]
        },
        "solvent": {"mod": ["PCM", "ddCOSMO", "DDCOSMO", "ddPCM", "CPCM", "SMD"]},
        "geomopt": {"mod": ["optimize", "as_pyscf_solver", "Optimizer", "IRC", "Scan"]},
        "prop": {
            "mod": [
                "nmr",
                "polarizability",
                "magnetizability",
                "Properties",
                "NMR",
                "Polarizability",
                "VCD",
                "ROA",
                "EPR",
            ]
        },
        "symm": {"mod": ["detect_symm", "label_orb_symm", "symmetrize_orb", "param"]},
        "pbc": {
            "mod": ["gto", "scf"],
            "gto": ["Cell", "M"],
            "scf": ["KRHF", "KRKS", "RHF", "RKS"],
        },
        "tools": {
            "mod": [
                "molden",
                "cubegen",
                "fchk",
                "xyz_string",
                "molden_string",
                "fchk_string",
            ]
        },
        "semiempirical": {"mod": ["PM7", "PM6", "AM1", "MNDO"]},
    }
    missing: list[str] = []
    for mod_name, spec in checks.items():
        gm = importlib.import_module("gdft." + mod_name)
        for attr in spec.get("mod", []):
            if not hasattr(gm, attr):
                missing.append(f"{mod_name}.{attr}")
        for sub_name, sub_attrs in spec.items():
            if sub_name == "mod":
                continue
            sub_obj = getattr(gm, sub_name, None)
            for attr in sub_attrs:
                if sub_obj is None or not hasattr(sub_obj, attr):
                    missing.append(f"{mod_name}.{sub_name}.{attr}")
    assert not missing, f"Missing PySCF base API items: {missing}"

    # Verify gdft-specific extensions remain present
    for ext in ("diel", "g16", "pgauss", "qcschema", "ase"):
        assert hasattr(gdft, ext)


def test_gto_ao_labels_slices_and_intor_parity() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g")
    pmol = pyscf.gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0
    )

    assert mol.nbas == pmol.nbas
    assert mol.nao == pmol.nao
    assert mol.nao_cart() == pmol.nao_cart()
    assert mol.atom_nelec_core(0) == pmol.atom_nelec_core(0) == 0

    np.testing.assert_array_equal(mol.aoslice_by_atom(), pmol.aoslice_by_atom())

    g_labels = mol.ao_labels(fmt=True)
    p_labels = pmol.ao_labels(fmt=True)
    assert len(g_labels) == len(p_labels) == mol.nao
    assert len(mol.spinor_labels(fmt=True)) == 2 * mol.nao

    # search_ao_label finds all O 2p functions
    hits = mol.search_ao_label("O 2p")
    assert len(hits) == 3

    # intor_symmetric and intor_by_shell match PySCF
    s_sym = mol.intor_symmetric("int1e_ovlp")
    np.testing.assert_allclose(s_sym, pmol.intor_symmetric("int1e_ovlp"), atol=1e-12)
    s01_g = mol.intor_by_shell("int1e_ovlp", (0, 1))
    s01_p = pmol.intor_by_shell("int1e_ovlp", (0, 1))
    np.testing.assert_allclose(s01_g, s01_p, atol=1e-12)

    # int2e via C11 DF factors agrees with PySCF ERI tensor within RI-AutoAux tolerance
    h2 = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    ph2 = pyscf.gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    np.testing.assert_allclose(h2.intor("int2e"), ph2.intor("int2e"), atol=5e-3)


def test_scf_fock_jk_veff_conversions_and_addons() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    pmol = pyscf.gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g", verbose=0
    )

    mf = scf.RHF(mol, nthreads=2).run()
    pmf = pyscf.scf.RHF(pmol).run()

    s = mf.get_ovlp()
    f = mf.get_fock()
    # F C = S C diag(e) holds to machine precision
    np.testing.assert_allclose(
        f @ mf.mo_coeff, s @ mf.mo_coeff * mf.mo_energy, atol=1e-10
    )
    np.testing.assert_allclose(f, pmf.get_fock(), atol=5e-4)

    dm = mf.make_rdm1()
    vj, vk = mf.get_jk(dm=dm)
    assert vj is not None and vk is not None
    np.testing.assert_allclose(vj, mf.get_j(dm=dm), atol=1e-12)
    np.testing.assert_allclose(vk, mf.get_k(dm=dm), atol=1e-12)
    pj, pk = pmf.get_jk(dm=dm)
    np.testing.assert_allclose(vj, pj, atol=5e-3)
    np.testing.assert_allclose(vk, pk, atol=5e-3)

    vhf = mf.get_veff()
    np.testing.assert_allclose(mf.get_hcore() + vhf, f, atol=1e-10)

    pop, chg = mf.mulliken_meta()
    assert pop.shape == (mol.nao,)
    assert abs(float(np.sum(chg))) < 1e-10

    # Method conversions and reset
    umf = mf.to_uhf().run()
    assert umf.converged and abs(umf.e_tot - mf.e_tot) < 1e-6
    rmf = umf.to_rhf().run()
    assert rmf.converged and abs(rmf.e_tot - mf.e_tot) < 1e-6
    ks = mf.to_ks("b3lyp").run()
    assert ks.converged and ks.e_tot < mf.e_tot
    mf.reset()
    assert not mf.converged and mf.mo_coeff is None

    # scf.addons and scf.hf/uhf/rohf namespaces
    mf_sm = scf.addons.smearing_(scf.HF(mol, nthreads=2), sigma=0.001).run()
    assert mf_sm.converged
    mf_fr = scf.addons.frac_occ(scf.hf.RHF(mol, nthreads=2)).run()
    assert mf_fr.converged
    mf_ld = scf.addons.remove_linear_dep_(scf.RHF(mol, nthreads=2)).run()
    assert mf_ld.converged


def test_df_and_x2c_parity() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    pmol = pyscf.gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g", verbose=0
    )

    with_df = gdft.df.DF(mol).build()
    assert with_df.get_naoaux() > mol.nao
    cderi = gdft.df.incore.cholesky_eri(mol)
    assert cderi.shape == (with_df.get_naoaux(), mol.nao, mol.nao)
    assert isinstance(gdft.df.auxbasis.make_auxbasis(mol), str)

    mf = gdft.df.density_fit(scf.RHF(mol, nthreads=2)).run()
    vj, vk = with_df.get_jk(mf.make_rdm1())
    assert vj is not None and vk is not None and vj.shape == (mol.nao, mol.nao)

    # Spin-free X2C1e 1e core Hamiltonian parity vs PySCF
    h_x2c_g = gdft.x2c.X2C(mol).get_hcore()
    h_x2c_p = pyscf.scf.RHF(pmol).sfx2c1e().get_hcore()
    np.testing.assert_allclose(h_x2c_g, h_x2c_p, atol=5e-3)

    e_x2c_g = gdft.x2c.sfx2c1e(scf.RHF(mol, nthreads=2)).kernel()
    e_x2c_p = pyscf.scf.RHF(pmol).sfx2c1e().kernel()
    assert abs(e_x2c_g - e_x2c_p) < 5e-4


def test_dft_libxc_and_numint_parity() -> None:
    assert dft.libxc.xc_type("svwn5") == "LDA"
    assert dft.libxc.is_lda("svwn5")
    assert dft.libxc.xc_type("pbe") == "GGA"
    assert dft.libxc.is_gga("pbe")
    assert dft.libxc.xc_type("tpss") == "MGGA"
    assert dft.libxc.is_meta_gga("tpss")
    assert dft.libxc.is_hybrid_xc("b3lyp")
    assert abs(dft.libxc.hybrid_coeff("b3lyp") - 0.20) < 1e-6
    assert abs(dft.libxc.hybrid_coeff("pbe0") - 0.25) < 1e-6
    omega, alpha, beta = dft.libxc.rsh_coeff("cam-b3lyp")
    assert omega > 0.0 and alpha > 0.0 and beta < 0.0

    # NumInt AO and density evaluation parity vs PySCF
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    pmol = pyscf.gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    pts = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7], [0.5, 0.2, 0.3]], dtype=np.float64
    )
    ao_g = dft.numint.eval_ao(mol, pts, deriv=0)
    ao_p = pyscf.dft.numint.eval_ao(pmol, pts, deriv=0)
    np.testing.assert_allclose(ao_g, ao_p, atol=1e-10)

    mf = scf.RHF(mol, nthreads=2).run()
    rho_g = dft.numint.eval_rho(mol, ao_g, mf.make_rdm1(), xctype="LDA")
    rho_p = pyscf.dft.numint.eval_rho(pmol, ao_p, mf.make_rdm1(), xctype="LDA")
    np.testing.assert_allclose(rho_g, rho_p, atol=1e-10)


def test_symm_detect_and_orb_symm_parity() -> None:
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    gp, orig, axes = gdft.symm.detect_symm(h2o)
    assert gp.lower() == "c2v"
    assert orig.shape == (3,) and axes.shape == (3, 3)

    mf = scf.RHF(h2o, nthreads=2).run()
    assert mf.mo_coeff is not None
    labels = gdft.symm.label_orb_symm(h2o, None, None, mf.mo_coeff)
    assert len(labels) == h2o.nao
    sym_mo = gdft.symm.symmetrize_orb(h2o, mf.mo_coeff)
    assert sym_mo.shape == mf.mo_coeff.shape
    assert "C2v" in gdft.symm.param.IRREP_ID_TABLE


def test_pbc_cell_and_krhf_krks() -> None:
    cell = gdft.pbc.gto.M(
        atom="H 0 0 0; H 0 0 0.74",
        a=[[0.0, 0.0, 3.0]],
        basis="sto-3g",
        dimension=1,
    )
    assert cell.lattice_vectors().shape == (1, 3)
    assert cell.vol > 0.0
    assert cell.reciprocal_vectors().shape == (1, 3)
    kpts = cell.make_kpts([2])
    assert kpts.shape == (2, 3)

    kmf = gdft.pbc.scf.KRHF(cell, kpts=kpts, nthreads=2).run()
    assert kmf.converged and np.isfinite(kmf.e_tot) and kmf.e_tot < -0.5

    kks = gdft.pbc.scf.KRKS(cell, xc="pbe", kpts=kpts, nthreads=2).run()
    assert kks.converged and np.isfinite(kks.e_tot) and kks.e_tot < -0.5


def test_lo_orth_pm_er_parity() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    s = mol.intor("int1e_ovlp")

    c_low = gdft.lo.lowdin(s)
    np.testing.assert_allclose(c_low.T @ s @ c_low, np.eye(mol.nao), atol=1e-12)
    c_sch = gdft.lo.schmidt(s)
    np.testing.assert_allclose(c_sch.T @ s @ c_sch, np.eye(mol.nao), atol=1e-12)
    c_ao = gdft.lo.orth_ao(mol, "meta_lowdin")
    np.testing.assert_allclose(c_ao.T @ s @ c_ao, np.eye(mol.nao), atol=1e-12)

    mf = scf.RHF(mol, nthreads=2).run()
    assert mf.mo_coeff is not None
    c_occ = mf.mo_coeff[:, :5]
    c_vl = gdft.lo.vec_lowdin(c_occ, s=s)
    np.testing.assert_allclose(c_vl.T @ s @ c_vl, np.eye(5), atol=1e-12)

    pm = gdft.lo.PM(mol, c_occ).run()
    assert pm.u is not None and pm.mo_coeff is not None
    np.testing.assert_allclose(pm.u.T @ pm.u, np.eye(5), atol=1e-10)

    er = gdft.lo.ER(mol, c_occ).run()
    assert er.u is not None and er.mo_coeff is not None
    np.testing.assert_allclose(er.u.T @ er.u, np.eye(5), atol=1e-10)


def test_grad_hessian_prop_geomopt_tools_and_posthf_extensions() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()

    # Submodule namespaces for grad and hessian
    de = gdft.grad.rhf.Gradients(mf).kernel()
    assert de.shape == (2, 3)
    h_obj = gdft.hessian.rhf.Hessian(mf).run()
    assert h_obj.de is not None
    ha = gdft.hessian.thermo.harmonic_analysis(mol, h_obj.de)
    th = gdft.hessian.thermo.thermo(mf, ha["freq_au"], 298.15, 101325.0)
    assert "Mode" in gdft.hessian.thermo.dump_normal_mode(mol, ha)
    assert "Thermochemistry" in gdft.hessian.thermo.dump_thermo(mol, th)

    # Post-HF extensions
    e_mp2, _ = gdft.mp.DFRMP2(mf).kernel()
    assert e_mp2 < 0.0
    mycc = gdft.cc.DFCCSD(mf).run()
    assert mycc.converged and mycc.e_corr < 0.0
    e_trip, _ = mycc.eomee_ccsd_triplet(nroots=1)
    e_ip, _ = mycc.eomip_ccsd(nroots=1)
    e_ea, _ = mycc.eomea_ccsd(nroots=1)
    assert len(e_trip) == 1 and len(e_ip) == 1 and len(e_ea) == 1

    # geomopt.as_pyscf_solver
    solver = gdft.geomopt.as_pyscf_solver(mf)
    e_s, g_s = solver(mol)
    assert abs(e_s - mf.e_tot) < 1e-6 and g_s.shape == (2, 3)

    # solvent.ddPCM and tdscf.RPA/dRPA/dTDA
    e_pcm = gdft.solvent.ddPCM(scf.RHF(mol, nthreads=2), solvent="water").kernel()
    assert np.isfinite(e_pcm)
    e_rpa, _ = gdft.tdscf.RPA(mf, nstates=1).kernel()
    assert len(e_rpa) == 1 and e_rpa[0] > 0.0

    # prop namespaces
    nmr_iso = gdft.prop.nmr.RHF(mf).kernel()
    assert nmr_iso.shape == (2,)
    pol = gdft.prop.polarizability.RHF(mf).kernel()
    assert pol.shape == (3, 3)
    mag = gdft.prop.magnetizability.RHF(mf).kernel()
    assert mag.shape == (3, 3)

    # tools namespaces strictly in memory (outfile=None)
    assert "[Molden Format]" in gdft.tools.molden.dumps(mf)
    assert "Total Energy" in gdft.tools.fchk.dumps(mf)
    rho_cube = gdft.tools.cubegen.density(mol, None, mf.make_rdm1(), nx=4, ny=4, nz=4)
    orb_cube = gdft.tools.cubegen.orbital(
        mol, None, mf.mo_coeff[:, 0], nx=4, ny=4, nz=4
    )
    assert rho_cube.shape == (4, 4, 4) and orb_cube.shape == (4, 4, 4)
    assert float(np.max(rho_cube)) > 0.0
