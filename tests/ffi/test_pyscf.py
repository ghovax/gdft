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
